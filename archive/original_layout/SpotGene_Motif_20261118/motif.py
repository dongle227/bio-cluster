"""Fixed candidate support, sparse butterfly scores, and undirected graph edits."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy import sparse as sp
from sklearn.neighbors import NearestNeighbors


def adjacency(n, pairs, weights=None):
    i, j = pairs.T
    if weights is None:
        weights = np.ones(len(i), dtype=np.float32)
    matrix = sp.csr_matrix((np.tile(weights, 2), (np.r_[i, j], np.r_[j, i])), shape=(n, n))
    matrix.eliminate_zeros()
    return matrix


def upper(matrix):
    row, col = sp.triu(matrix, k=1, format='csr').nonzero()
    return np.column_stack((row, col))


@dataclass
class Spatial:
    pairs: np.ndarray
    hops: np.ndarray
    distance: np.ndarray
    base: sp.csr_matrix
    median: float
    radius: float
    rescued: int


def spatial_candidates(coords, max_hops):
    n = len(coords)
    if n < 2 or max_hops not in (1, 2, 3):
        raise ValueError('Spatial graph needs two spots and one to three hops')
    k = min(6, n - 1)
    distances, neighbors = NearestNeighbors(n_neighbors=k + 1).fit(coords).kneighbors(coords)
    # Remove the query itself explicitly, including searches with tied coordinates.
    own = np.arange(n)[:, None]
    order = np.argsort(neighbors == own, axis=1, kind='stable')[:, :k]
    neighbors = np.take_along_axis(neighbors, order, axis=1)
    distances = np.take_along_axis(distances, order, axis=1)
    guard = 1.6 * np.median(distances[:, 0])
    row, slot = np.nonzero(distances <= guard)
    base = sp.csr_matrix((np.ones(len(row), np.float32), (row, neighbors[row, slot])), shape=(n, n))
    base = base.maximum(base.T)
    isolated = np.flatnonzero(base.getnnz(axis=1) == 0)
    if len(isolated):
        rescue = np.unique(np.sort(np.column_stack((isolated, neighbors[isolated, 0])), axis=1), axis=0)
        base = base.maximum(adjacency(n, rescue))
    pairs = upper(base)
    first_dist = np.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], axis=1)
    median = float(np.median(first_dist))
    radius = max_hops * max(median, 1e-12)

    reachable = base.astype(bool)
    frontier = reachable
    pair_blocks = [pairs]
    hop_blocks = [np.ones(len(pairs), dtype=np.int8)]
    distance_blocks = [first_dist]
    for hop in range(2, max_hops + 1):
        frontier = (frontier @ base.astype(bool)).tocsr()
        frontier.setdiag(False)
        frontier.eliminate_zeros()
        frontier = frontier.astype(np.int8) - frontier.multiply(reachable).astype(np.int8)
        frontier = frontier.astype(bool)
        reachable = reachable.maximum(frontier)
        candidates = upper(frontier)
        distance = np.linalg.norm(coords[candidates[:, 0]] - coords[candidates[:, 1]], axis=1)
        nearby = distance <= radius + max(radius, 1.0) * 1e-9
        pair_blocks.append(candidates[nearby])
        hop_blocks.append(np.full(nearby.sum(), hop, dtype=np.int8))
        distance_blocks.append(distance[nearby])
    return Spatial(np.concatenate(pair_blocks), np.concatenate(hop_blocks),
                   np.concatenate(distance_blocks), base, median, radius, len(isolated))


def binary(graph):
    result = graph.tocsr(copy=True).astype(np.float64)
    result.sum_duplicates()
    result.eliminate_zeros()
    result.data.fill(1)
    return result


def divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float), where=denominator > 0)


def motif_scores(graph, pairs, batch=4096):
    """Evaluate entries of B B.T, B diag(w) B.T and B diag(w²) B.T."""
    start = perf_counter()
    b = binary(graph)
    spot_degree = b.getnnz(axis=1)
    gene_degree = b.getnnz(axis=0)
    omega = np.log((b.shape[0] + 1) / (gene_degree + 1))
    omega2 = omega**2
    weighted_degree = b @ omega
    # Evaluate the diagonal before normalization and keep it out of edge support.
    diagonal = np.maximum((weighted_degree**2 - b @ omega2) / 2, 0)
    shared = np.empty(len(pairs), dtype=np.int32)
    r1, r2 = np.empty((2, len(pairs)))
    for offset in range(0, len(pairs), batch):
        block = slice(offset, offset + batch)
        i, j = pairs[block].T
        common = b[i].multiply(b[j]).tocsr()
        shared[block] = common.getnnz(axis=1)
        r1[block] = common @ omega
        r2[block] = common @ omega2
    i, j = pairs.T
    weighted = np.where(shared >= 2, np.maximum((r1**2 - r2) / 2, 0), 0)
    denominator = np.sqrt(diagonal[i] * diagonal[j])
    normalized = divide(weighted, np.where(denominator > 0, denominator + 1e-12, 0))
    if not np.isfinite(normalized).all() or np.any(normalized > 1 + 1e-10):
        raise ValueError('Invalid normalized motif score')
    scores = dict(A2=shared, A3=divide(shared, spot_degree[i] + spot_degree[j] - shared),
                  A4=shared * (shared - 1) // 2,
                  A5=divide(r1, np.sqrt(weighted_degree[i] * weighted_degree[j])),
                  A6=np.minimum(normalized, 1))
    return scores, dict(gene_degree=gene_degree, spot_degree=spot_degree, omega=omega,
                        weighted_diagonal=diagonal, corrected_motif=weighted), perf_counter() - start


def expression_cosine(x, pairs, batch=1024):
    norms = np.linalg.norm(x, axis=1)
    scores = np.empty(len(pairs))
    for offset in range(0, len(pairs), batch):
        block = slice(offset, offset + batch)
        i, j = pairs[block].T
        dots = np.einsum('ij,ij->i', x[i], x[j], dtype=np.float64)
        scores[block] = divide(dots, norms[i].astype(float) * norms[j])
    return np.clip(scores, 0, 1)


def distance_kernel(spatial, scale):
    sigma = max(spatial.median * scale, 1e-12)
    return np.exp(-0.5 * (spatial.distance / sigma)**2)


def plan_edits(spatial, score, budget):
    """Greedy paired swaps, with each endpoint capped for additions and deletions."""
    n = spatial.base.shape[0]
    i, j = spatial.pairs.T
    original = [[] for _ in range(n)]
    extra = [[] for _ in range(n)]
    for edge, (a, b) in enumerate(spatial.pairs):
        incident = original if spatial.hops[edge] == 1 else extra
        incident[a].append(edge)
        incident[b].append(edge)
    for node in range(n):
        original[node].sort(key=lambda edge: (score[edge], edge))
        extra[node].sort(key=lambda edge: (-score[edge], edge))
    best_gain = np.array([score[c[0]] - score[o[0]] if c and o else -np.inf
                          for o, c in zip(original, extra)])
    order = np.argsort(-best_gain, kind='stable')
    removed = np.zeros(n, dtype=int)
    inserted = np.zeros(n, dtype=int)
    degree = spatial.base.getnnz(axis=1)
    added = set()
    deleted = set()
    swaps = []
    for _ in range(budget):
        for node in order:
            if best_gain[node] <= 0 or min(degree[node] - removed[node] - 1,
                                          budget - removed[node], budget - inserted[node]) <= 0:
                continue
            new = next((e for e in extra[node] if e not in added
                        and inserted[i[e]] < budget and inserted[j[e]] < budget), None)
            old = next((e for e in original[node] if e not in deleted
                        and removed[i[e]] < min(budget, degree[i[e]] - 1)
                        and removed[j[e]] < min(budget, degree[j[e]] - 1)), None)
            if new is None or old is None or score[new] <= score[old]:
                continue
            added.add(new)
            deleted.add(old)
            swaps.append((int(node), old, new))
            inserted[[i[new], j[new]]] += 1
            removed[[i[old], j[old]]] += 1
    return np.asarray(swaps, dtype=int).reshape(-1, 3)


def shuffled_support(graph, seed, swaps_per_edge=5):
    """Simple bipartite double-edge switches; both node degree sequences are invariant."""
    b = binary(graph)
    row, col = b.nonzero()
    links = [set(b.indices[b.indptr[i]:b.indptr[i + 1]].tolist()) for i in range(b.shape[0])]
    rng = np.random.default_rng(seed)
    target = swaps_per_edge * len(row)
    accepted = attempted = 0
    while accepted < target and attempted < 20 * target:
        batch = rng.integers(len(row), size=(min(32768, target - accepted), 2))
        for first, second in batch:
            attempted += 1
            i, j = row[first], row[second]
            g, h = int(col[first]), int(col[second])
            if i == j or h in links[i] or g in links[j]:
                continue
            links[i].remove(g)
            links[j].remove(h)
            links[i].add(h)
            links[j].add(g)
            col[first], col[second] = h, g
            accepted += 1
    shuffled = sp.csr_matrix((np.ones(len(row)), (row, col)), shape=b.shape)
    for axis in (0, 1):
        if not np.array_equal(b.getnnz(axis=axis), shuffled.getnnz(axis=axis)):
            raise AssertionError('Degree sequence changed during bipartite switches')
    return shuffled, dict(shuffle_accepted=accepted, shuffle_attempted=attempted,
                          shuffle_retained_fraction=shuffled.multiply(b).nnz / max(b.nnz, 1))
