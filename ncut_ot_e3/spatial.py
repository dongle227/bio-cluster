"""Original first-hop spatial candidate and Gaussian distance functions."""
from dataclasses import dataclass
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


def distance_kernel(spatial, scale):
    sigma = max(spatial.median * scale, 1e-12)
    return np.exp(-0.5 * (spatial.distance / sigma)**2)
