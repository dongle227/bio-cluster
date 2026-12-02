"""Offline, fixed-graph reconstruction and mclust EEE experiments."""
import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import sparse as sp

from motif import adjacency, distance_kernel, expression_cosine, motif_scores, plan_edits, shuffled_support, spatial_candidates

ROOT = Path(__file__).resolve().parent
CACHE = ROOT.parent / 'BIPHY_20261108' / 'cache'
DEV = ('151507', '151670', '151673')
SLICES = ('151507', '151508', '151509', '151510', '151669', '151670', '151671', '151672',
          '151673', '151674', '151675', '151676')
VARIANTS = {
    'B0': ('unit', 'keep', False),
    'B1': ('A1', 'swap', False),
    'B2': ('A5', 'swap', False),
    'B3': ('A4', 'swap', False),
    'B4': ('A6', 'keep', False),
    'B5': ('A6', 'delete', False),
    'B6': ('A6', 'add', False),
    'B7': ('A6', 'swap', False),
    'B8': ('A6', 'swap', True),
    'B9': ('unit', 'keep', True),
}


@dataclass(frozen=True)
class Parameters:
    topk: int = 64
    budget: int = 2
    hops: int = 2
    sigma: float = 1.


def write_json(path, payload):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def load_inputs(sid, topk):
    folder = CACHE / f'{sid}_svg2000'
    raw = np.load(folder / 'X.npy')
    x = raw - raw.mean(axis=0)
    x /= np.maximum(raw.std(axis=0), .1)**.5
    x = np.clip(x, -10, 10).astype(np.float32)
    b = sp.load_npz(folder / 'B.npz').tocsr()
    for start, stop in zip(b.indptr[:-1], b.indptr[1:]):
        if stop - start > topk:
            b.data[start + np.argpartition(b.data[start:stop], -topk)[:-topk]] = 0
    b.eliminate_zeros()
    coords = np.load(folder / 'coords.npy')
    barcodes = np.load(folder / 'barcodes.npy')
    if raw.shape != b.shape or raw.shape != (len(coords), 2000) or np.any(raw < 0):
        raise ValueError(f'Invalid SVG cache for {sid}')
    return raw, x, b, coords, barcodes


def prepare(sid, params, shuffle_seed=None):
    raw, x, b, coords, barcodes = load_inputs(sid, params.topk)
    spatial = spatial_candidates(coords, params.hops)
    shuffled, shuffle = (b, {}) if shuffle_seed is None else shuffled_support(b, shuffle_seed)
    scores, detail, motif_seconds = motif_scores(shuffled, spatial.pairs)
    scores['A1'] = expression_cosine(raw, spatial.pairs)
    scores['A7'] = scores['A6'] * distance_kernel(spatial, params.sigma)
    return x, b, coords, barcodes, spatial, scores, detail, motif_seconds, shuffle


def row_sum(matrix):
    return np.asarray(matrix.sum(axis=1)).ravel()


def row_normalize(matrix):
    mass = row_sum(matrix)
    inverse = np.divide(1., mass, out=np.zeros_like(mass), where=mass > 0)
    return (sp.diags(inverse) @ matrix).tocsr()


def make_positive(spatial, scores, params, variant):
    key, edit, _ = VARIANTS[variant]
    joint = np.ones_like(spatial.distance) if key == 'unit' else scores[key] * distance_kernel(spatial, params.sigma)
    swaps = plan_edits(spatial, joint, params.budget) if edit != 'keep' else np.empty((0, 3), dtype=int)
    active = spatial.hops == 1
    if edit in ('swap', 'delete'):
        active[swaps[:, 1]] = False
    if edit in ('swap', 'add'):
        active[swaps[:, 2]] = True
    # B5/B6 isolate topology using the deletion/addition half of the same B7 plan.
    weights = joint[active] if edit not in ('delete', 'add') else None
    topology = adjacency(spatial.base.shape[0], spatial.pairs[active])
    positive = adjacency(spatial.base.shape[0], spatial.pairs[active], weights)
    if np.any(topology.getnnz(axis=1) == 0) or (positive - positive.T).nnz:
        raise AssertionError('Invalid undirected reconstructed graph')
    return active, positive, joint, swaps


def heterophily_operator(spatial, scores):
    first = spatial.hops == 1
    different = adjacency(spatial.base.shape[0], spatial.pairs[first], 1 - scores['A1'][first])
    mass = row_sum(different)
    difference = sp.diags(mass) - different
    confidence = sp.diags(1 / row_sum(spatial.base)) @ difference
    normalized = sp.eye(len(mass)) - row_normalize(different)
    return different, (0.5 * (normalized + confidence)).tocsr()


def cluster_count(sid):
    return 5 if sid in ('151669', '151670', '151671', '151672') else 7


def r_command():
    spec = os.environ.get('MOTIF_RSCRIPT') or (r'E:\PathCLAST_R\bin\Rscript.exe' if os.name == 'nt' and
                                             Path(r'E:\PathCLAST_R\bin\Rscript.exe').exists() else 'Rscript')
    executable = shutil.which(spec)
    if executable is None:
        raise FileNotFoundError(f'Rscript unavailable: {spec}')
    return executable


def fit_eee(out, embedding, sid, seed):
    start = perf_counter()
    temporary_embedding = out / 'embedding_for_r.csv'
    np.savetxt(temporary_embedding, embedding, delimiter=',', fmt='%.17g')
    shutil.copyfile(ROOT / 'cluster.R', out / 'cluster.R')
    executable = r_command()
    with (out / 'mclust.log').open('w', encoding='utf-8') as log:
        subprocess.run([executable, '--vanilla', 'cluster.R', str(cluster_count(sid)), str(seed)],
                       cwd=out, stdout=log, stderr=subprocess.STDOUT, timeout=300, check=True)
    pred = np.loadtxt(out / 'assignments.csv', dtype=int, ndmin=1)
    if len(pred) != len(embedding) or np.any((pred < 1) | (pred > cluster_count(sid))):
        raise ValueError('Invalid mclust assignments')
    temporary_embedding.unlink()
    return pred, perf_counter() - start


def fit_embedding(x, b, positive, negative, seed, epochs, threads, device):
    import torch
    from torch.nn import functional as F
    from model import Autoencoder

    def tensor(matrix):
        matrix = matrix.tocsr().astype(np.float32)
        matrix.sort_indices()
        return torch.sparse_csr_tensor(matrix.indptr.astype(np.int64), matrix.indices.astype(np.int64),
                                       matrix.data, size=matrix.shape, device=device)

    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    use_cuda = str(device).startswith('cuda')
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    model = Autoencoder(x.shape[1], negative is not None).to(device)
    xt = torch.from_numpy(x).to(device)
    args = (xt, tensor(row_normalize(b)), tensor(row_normalize(b.T)), tensor(row_normalize(positive)),
            torch.from_numpy((row_sum(positive) == 0)[:, None]).to(device),
            tensor(negative) if negative is not None else None)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=1e-5)
    history = []
    start = perf_counter()
    for epoch in range(1, epochs + 1):
        if epoch == 151:
            optimizer.param_groups[0]['lr'] = .0003
        optimizer.zero_grad(set_to_none=True)
        _, reconstruction = model(*args)
        loss = F.mse_loss(reconstruction, xt)
        scalar = float(loss.detach())
        if not np.isfinite(scalar):
            raise ValueError(f'Nonfinite loss at epoch {epoch}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        history.append((epoch, scalar, optimizer.param_groups[0]['lr'], perf_counter() - start))
        if epoch in (1, epochs) or epoch % 50 == 0:
            print(f'  epoch {epoch:3d}  Rec={scalar:.6f}  {history[-1][-1]:.1f}s', flush=True)
    if use_cuda:
        torch.cuda.synchronize(device)
    training_time = perf_counter() - start
    with torch.no_grad():
        embedding, reconstruction = model(*args)
        final_loss = float(F.mse_loss(reconstruction, xt))
    peak = torch.cuda.max_memory_allocated(device) if use_cuda else 0
    return embedding.cpu().numpy(), history, training_time, peak, final_loss


def run_fit(out, sid, variant, params, prepared, seed, args, shuffle_seed):
    config = dict(slice=sid, variant=variant, **asdict(params), seed=seed, shuffle_seed=shuffle_seed,
                  epochs=args.epochs, threads=args.threads, device=args.device, n_genes=2000, k=6,
                  n_clusters=cluster_count(sid), score=VARIANTS[variant][0], edit=VARIANTS[variant][1],
                  heterophily=VARIANTS[variant][2], hidden=128, latent=30, bipartite=.2, spatial_mix=.95,
                  heterophily_mix=.1, heterophily_confidence_fraction=.5, optimizer='Adam',
                  lr=.001, lr_epoch151=.0003, weight_decay=1e-5, gradient_clip=5., loss='MSE',
                  cluster_backend='mclust EEE', mclust_seed=seed, source_sha256=source_hashes())
    if (out / 'fit.json').exists():
        if json.loads((out / 'config.json').read_text(encoding='utf-8')) != config:
            raise RuntimeError(f'Existing results use another configuration: {out}')
        return
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'config.json', config)
    x, b, coords, barcodes, spatial, scores, _, motif_time, shuffle = prepared
    active, positive, joint, swaps = make_positive(spatial, scores, params, variant)
    negative = None
    if VARIANTS[variant][2]:
        different, negative = heterophily_operator(spatial, scores)
        sp.save_npz(out / 'heterophily_graph.npz', different)
    print(f'FIT {out.relative_to(ROOT)}  swaps={len(swaps)}', flush=True)
    if not (out / 'training_complete.json').exists():
        embedding, history, seconds, peak, final_loss = fit_embedding(
            x, b, positive, negative, seed, args.epochs, args.threads, args.device)
        np.save(out / 'embedding.npy', embedding)
        pd.DataFrame(history, columns=['epoch', 'Rec', 'lr', 'seconds']).to_csv(out / 'training.csv', index=False)
        write_json(out / 'training_complete.json', dict(training_seconds=seconds, cuda_peak_bytes=peak,
                                                        final_Rec=final_loss))
    training = json.loads((out / 'training_complete.json').read_text(encoding='utf-8'))
    embedding = np.load(out / 'embedding.npy')
    pred, cluster_seconds = fit_eee(out, embedding, sid, seed)
    pd.DataFrame(dict(barcode=barcodes, cluster=pred)).to_csv(out / 'predictions.csv', index=False)
    np.savez_compressed(out / 'edges.npz', pairs=spatial.pairs, hops=spatial.hops, distance=spatial.distance,
                        active=active, joint=joint, swaps=swaps, positive_degree=positive.getnnz(axis=1))
    np.save(out / 'coords.npy', coords)
    sp.save_npz(out / 'weighted_positive.npz', positive)
    write_json(out / 'fit.json', dict(**training, **shuffle, mclust_seconds=cluster_seconds,
                                     motif_seconds=motif_time if VARIANTS[variant][0] in ('A4', 'A6') else 0.,
                                     sigma=spatial.median * params.sigma, locality_radius=spatial.radius,
                                     initial_knn_isolates=spatial.rescued, effective_positive_edges=positive.nnz // 2,
                                     zero_positive_rows=int(np.count_nonzero(row_sum(positive) == 0))))
    print(f'DONE {variant} {sid} seed {seed}  R={cluster_seconds:.1f}s', flush=True)


def source_hashes():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in ('motif.py', 'model.py', 'experiment.py', 'cluster.R')}


def relationship(out, sid, params):
    from evaluate import relation_metrics, reference_truth, motif_diagnostics

    _, _, _, barcodes, spatial, scores, detail, seconds, _ = prepare(sid, params)
    truth, known = reference_truth(sid, barcodes)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'relation_scores.npz', pairs=spatial.pairs, hops=spatial.hops,
                        distance=spatial.distance, barcodes=barcodes, **scores, **detail)
    metrics = relation_metrics(spatial, scores, truth, known, sid)
    metrics.to_csv(out / 'relationships.csv', index=False)
    write_json(out / 'diagnostics.json', dict(**asdict(params), **motif_diagnostics(spatial, scores, detail),
                                              motif_seconds=seconds, slice=sid))
    print(f'RELATIONS {sid}  {len(spatial.pairs)} candidates  {seconds:.3f}s motif', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('phase1', 'phase2', 'phase3', 'stability', 'dlpfc12', 'evaluate'))
    parser.add_argument('--batch', default='main')
    parser.add_argument('--slice', choices=SLICES, action='append', dest='slices')
    parser.add_argument('--variant', choices=VARIANTS, nargs='+')
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--topk', type=int, choices=(32, 64, 128), default=64)
    parser.add_argument('--budget', type=int, choices=(1, 2, 3), default=2)
    parser.add_argument('--hops', type=int, choices=(1, 2, 3), default=2)
    parser.add_argument('--sigma', type=float, choices=(.5, 1., 2.), default=1.)
    parser.add_argument('--setting', action='append', help='Select one or more Phase 3 setting names')
    parser.add_argument('--plots', action='store_true')
    args = parser.parse_args()
    if Path(args.batch).name != args.batch or args.batch in ('', '.', '..') or args.epochs < 1 or args.threads < 1:
        parser.error('Invalid batch, epoch count or thread count')
    os.environ['OMP_NUM_THREADS'] = os.environ['OPENBLAS_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = str(args.threads)
    from threadpoolctl import threadpool_limits
    limits = threadpool_limits(limits=args.threads)
    base = ROOT / 'runs' / args.batch
    params = Parameters(args.topk, args.budget, args.hops, args.sigma)
    slices = args.slices or (SLICES if args.stage == 'dlpfc12' else DEV)
    if args.stage == 'evaluate':
        from evaluate import collect
        collect(base, args.plots)
        return
    if args.stage == 'phase1':
        for sid in slices:
            relationship(base / 'phase1' / sid, sid, params)
        from evaluate import collect_relationships
        collect_relationships(base)
        return
    seeds = args.seeds or (list(range(5)) if args.stage == 'stability' else [0])
    variants = args.variant or (list(VARIANTS) if args.stage == 'phase2' else ['B7'])
    settings = {'default': (params, None)}
    if args.stage == 'phase3':
        settings = {'default': (Parameters(), None), 'top32': (Parameters(topk=32), None),
                    'top128': (Parameters(topk=128), None), 'budget1': (Parameters(budget=1), None),
                    'budget3': (Parameters(budget=3), None), 'hops1': (Parameters(hops=1), None),
                    'hops3': (Parameters(hops=3), None), 'sigma05': (Parameters(sigma=.5), None),
                    'sigma2': (Parameters(sigma=2.), None), 'shuffle': (Parameters(), 9187)}
        if args.setting:
            settings = {key: settings[key] for key in args.setting}
    for sid in slices:
        for name, (setting, shuffle_seed) in settings.items():
            prepared = prepare(sid, setting, shuffle_seed)
            if args.stage == 'phase3':
                from evaluate import motif_diagnostics
                _, _, _, _, spatial, scores, detail, seconds, shuffle = prepared
                path = base / args.stage / name / sid
                path.mkdir(parents=True, exist_ok=True)
                write_json(path / 'diagnostics.json', dict(**motif_diagnostics(spatial, scores, detail),
                                                           **shuffle, motif_seconds=seconds, slice=sid, setting=name))
            for variant in variants:
                for seed in seeds:
                    out = base / args.stage / name / sid / variant / f'seed{seed}'
                    run_fit(out, sid, variant, setting, prepared, seed, args, shuffle_seed)
    from evaluate import collect
    collect(base, args.plots)


if __name__ == '__main__':
    main()
