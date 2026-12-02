"""Label-free input preparation and loading for the archived SVG2000 protocol."""
import json
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse as sp

from .spatial import spatial_candidates, adjacency, distance_kernel


def read_index(group):
    return group[group.attrs.get('_index', '_index')].asstr()[:].astype(str)


def row_normalize(matrix):
    mass = np.asarray(matrix.sum(axis=1)).ravel()
    inverse = np.divide(1., mass, out=np.zeros_like(mass), where=mass > 0)
    return (sp.diags(inverse) @ matrix).tocsr()


def spatial_graph(coords):
    spatial = spatial_candidates(coords, max_hops=1)
    graph = adjacency(len(coords), spatial.pairs, distance_kernel(spatial, 1.)).tocsr()
    graph.eliminate_zeros()
    graph.sort_indices()
    return graph


def load_inputs(folder):
    folder = Path(folder)
    raw = np.load(folder / 'X.npy', allow_pickle=False)
    b = sp.load_npz(folder / 'B.npz').tocsr()
    coords = np.load(folder / 'coords.npy', allow_pickle=False)
    barcodes = np.load(folder / 'barcodes.npy', allow_pickle=False).astype(str)
    if raw.shape != b.shape or raw.shape != (len(barcodes), 2000) or len(coords) != len(barcodes):
        raise ValueError('Expected aligned SVG2000 expression, bipartite matrix, coordinates and barcodes')
    if not np.isfinite(raw).all() or (raw < 0).any() or not np.isfinite(coords).all():
        raise ValueError('Expected finite coordinates and nonnegative log-normalized expression')
    if len(np.unique(barcodes)) != len(barcodes) or b.nnz == 0:
        raise ValueError('Expected unique barcodes and a nonempty bipartite matrix')
    if not np.isfinite(b.data).all() or (b.data < 0).any():
        raise ValueError('Expected finite nonnegative bipartite weights')
    x = raw - raw.mean(axis=0)
    x /= np.maximum(raw.std(axis=0), .1)**.5
    x = np.clip(x, -10, 10).astype(np.float32)
    for start, stop in zip(b.indptr[:-1], b.indptr[1:]):
        if stop - start > 64:
            b.data[start + np.argpartition(b.data[start:stop], -64)[:-64]] = 0
    b.eliminate_zeros()
    return x, b, coords, barcodes


def prepare_h5ad(source, destination):
    """Prepare raw-count DLPFC H5AD using the original SVG scoring arithmetic."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    with h5py.File(source, 'r') as handle:
        group = handle['X']
        counts = sp.csr_matrix((group['data'][:].astype(np.float32), group['indices'][:],
                                group['indptr'][:]), shape=tuple(group.attrs['shape']))
        coords = handle['obsm/spatial'][:]
        barcodes, genes = read_index(handle['obs']), read_index(handle['var'])
        library = np.asarray(counts.sum(1)).ravel()
        in_tissue = handle['obs/in_tissue'][:].astype(bool) if 'in_tissue' in handle['obs'] else np.ones(len(barcodes), bool)
    if (counts.data < 0).any() or not np.isfinite(counts.data).all() or not np.allclose(counts.data, np.rint(counts.data)):
        raise ValueError('Input X must contain finite raw counts')
    keep = in_tissue & (library > 0)
    counts, coords, barcodes, library = counts[keep], coords[keep], barcodes[keep], library[keep]
    logx = (sp.diags(1e4 / library) @ counts).tocsr()
    logx.data = np.log1p(logx.data)
    # This is the upstream SVG graph, which precedes the encoder's spatial graph.
    from sklearn.neighbors import NearestNeighbors
    distances, neighbors = NearestNeighbors(n_neighbors=7).fit(coords).kneighbors(coords)
    rows = np.repeat(np.arange(len(coords)), 6)
    cols = neighbors[:, 1:].ravel()
    near = distances[:, 1:].ravel() <= 1.6 * np.median(distances[:, 1])
    graph = sp.csr_matrix((np.ones(near.sum(), np.float32), (rows[near], cols[near])),
                          shape=(len(coords), len(coords)))
    graph = graph.maximum(graph.T)
    graph.setdiag(0)
    graph.eliminate_zeros()
    total = float(np.asarray(graph.sum(1)).sum())
    if total <= 0 or counts.shape[1] < 2000:
        raise ValueError('Need a nonempty spatial graph and at least 2000 input genes')
    detected = np.asarray((counts > 0).sum(0)).ravel()
    scores = np.full(logx.shape[1], -np.inf)
    for start in range(0, logx.shape[1], 512):
        block_slice = slice(start, start + 512)
        block = logx[:, block_slice].toarray()
        block -= block.mean(0)
        denominator = np.sum(block * block, 0)
        value = len(coords) / total * np.sum(block * (graph @ block), 0) / np.maximum(denominator, 1e-8)
        value[(detected[block_slice] < 100) | (denominator < 1e-6)] = -np.inf
        scores[block_slice] = value
    selected = np.sort(np.argsort(scores, kind='stable')[-2000:])
    b = logx[:, selected].tocsr()
    for name, value in [('X', b.toarray()), ('coords', coords), ('barcodes', barcodes), ('genes', genes[selected])]:
        np.save(destination / f'{name}.npy', value)
    sp.save_npz(destination / 'B.npz', b)
    (destination / 'preparation.json').write_text(json.dumps(dict(
        preprocessing='raw counts; normalize_total 10000; log1p; Moran SVG2000',
        spots=len(coords), genes=2000, labels_read=False), indent=2), encoding='utf-8')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--h5ad', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare_h5ad(args.h5ad, args.output)
