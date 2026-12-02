"""Train the archived 200+100 epoch ncut-OT E3 variant on one prepared slice."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F

from .data import load_inputs, row_normalize, spatial_graph
from .initialization import initial_state
from .model import Autoencoder
from .objectives import EEEHead, objective, transport_cost, sinkhorn, target_ce, soft_ncut


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def as_tensor(matrix):
    matrix = matrix.tocsr().astype(np.float32)
    matrix.sort_indices()
    return torch.sparse_csr_tensor(matrix.indptr.astype(np.int64), matrix.indices.astype(np.int64),
                                   matrix.data, size=matrix.shape)


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def train(args):
    rscript = shutil.which(args.rscript)
    if rscript is None:
        raise FileNotFoundError('Rscript unavailable. Install R and mclust, then pass --rscript.')
    subprocess.run([rscript, '--vanilla', '-e', 'stopifnot(requireNamespace("mclust", quietly=TRUE))'], check=True)
    x, b, coords, barcodes = load_inputs(args.input)
    graph = sparse.load_npz(args.graph).tocsr() if args.graph else spatial_graph(coords)
    if graph.shape != (len(x), len(x)) or (graph != graph.T).nnz or graph.diagonal().any():
        raise ValueError('Expected an aligned, symmetric, loop-free spatial graph')
    if not np.isfinite(graph.data).all() or (graph.data < 0).any():
        raise ValueError('Spatial weights must be finite and nonnegative')
    # Exclusive directory creation prevents mixing optimizer states or overwriting a prior run.
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    save_json(directory / 'config.json', dict(
        name='ncut-OT E3', seed=args.seed, intermediate_EEE_seed=args.seed, clusters=args.clusters,
        pretrain_epochs=200, joint_epochs=100, lambda_max=.005, warmup=20, eta=.5, tau=1.,
        heterophily=False, graph_fixed=True, final_predictor='Q.argmax', threads=args.threads,
        input_sha256={name: digest(args.input / name) for name in ('X.npy', 'B.npz', 'coords.npy', 'barcodes.npy')}))
    sparse.save_npz(directory / 'weighted_positive.npz', graph)
    np.save(directory / 'barcodes.npy', barcodes)
    mass = np.asarray(graph.sum(1)).ravel()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = Autoencoder(2000, heterophily=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=1e-5)
    operands = (torch.from_numpy(x), as_tensor(row_normalize(b)), as_tensor(row_normalize(b.T)),
                as_tensor(row_normalize(graph)), torch.from_numpy((mass == 0)[:, None]), None)
    w = as_tensor(graph)
    degree = torch.sparse.mm(w, torch.ones(len(barcodes), 1)).squeeze(1)
    trace = []
    for epoch in range(1, 201):
        if epoch == 151:
            optimizer.param_groups[0]['lr'] = .0003
        optimizer.zero_grad(set_to_none=True)
        _, prediction = model(*operands)
        loss = F.mse_loss(prediction, operands[0])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        trace.append(dict(epoch=epoch, MSE=float(loss.detach())))
    with torch.no_grad():
        z, _ = model(*operands)
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict()), directory / 'pretrain.pt')
    np.save(directory / 'pretrain_embedding.npy', z.numpy())
    pd.DataFrame(trace).to_csv(directory / 'pretrain_trace.csv', index=False)
    np.savetxt(directory / 'embedding_for_r.csv', z.numpy(), delimiter=',', fmt='%.17g')
    attempt = dict(seed=args.seed, calls=1, embedding_sha256=digest(directory / 'pretrain_embedding.npy'))
    save_json(directory / 'initialization_attempt.json', dict(attempt, status='started'))
    initializer = Path(__file__).with_name('initialize_once.R')
    try:
        with (directory / 'initialization.log').open('w', encoding='utf-8') as log:
            subprocess.run([rscript, '--vanilla', str(initializer), str(args.clusters), str(args.seed)],
                           cwd=directory, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
        head_state, capacity, head_audit = initial_state(directory, z)
    except Exception as error:
        save_json(directory / 'initialization_attempt.json', dict(attempt, status='failed', error=str(error)))
        raise
    save_json(directory / 'initialization_attempt.json', dict(attempt, status='completed'))
    (directory / 'embedding_for_r.csv').unlink()
    centers = torch.from_numpy(np.loadtxt(directory / 'centers.csv', delimiter=',', ndmin=2))
    covariance = torch.from_numpy(np.loadtxt(directory / 'covariance.csv', delimiter=',', ndmin=2))
    covariance = (covariance + covariance.T) / 2
    prior = torch.from_numpy(np.loadtxt(directory / 'proportions.csv', ndmin=1))
    head = EEEHead(centers, covariance, prior, head_audit['covariance_ridge']).float()
    head.load_state_dict(head_state)
    optimizer.add_param_group(dict(params=[head.centers], lr=.0003, weight_decay=0.))
    trace = []
    for epoch in range(1, 101):
        optimizer.zero_grad(set_to_none=True)
        z, prediction = model(*operands)
        rec = F.mse_loss(prediction, operands[0])
        logq = head(z)
        costs, _ = transport_cost(logq, w, degree, .5)
        target, solver = sinkhorn(costs, capacity, tau=1.)
        ce = target_ce(logq, target)
        strength = 0. if solver['solver_failed'] else .005 * min(epoch / 20, 1.)
        loss = objective(rec, ce, strength)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite joint objective')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        trace.append(dict(epoch=epoch, MSE=float(rec.detach()), CE=float(ce.detach()), **solver))
    with torch.no_grad():
        z, prediction = model(*operands)
        q = head(z).exp()
        rec = float(F.mse_loss(prediction, operands[0]))
        cut = float(soft_ncut(q, w, degree))
    np.save(directory / 'embedding.npy', z.numpy())
    np.save(directory / 'final_Q.npy', q.numpy())
    torch.save(dict(model=model.state_dict(), head=head.state_dict(), capacity=capacity), directory / 'final.pt')
    pd.DataFrame(dict(barcode=barcodes, pred_Q=q.argmax(1).numpy() + 1)).to_csv(directory / 'predictions.csv', index=False)
    pd.DataFrame(trace).to_csv(directory / 'training.csv', index=False)
    save_json(directory / 'complete.json', dict(
        status='completed', MSE=rec, NCut=cut, seed=args.seed, intermediate_EEE_calls=1, final_EEE_calls=0,
        solver_failures=sum(t['solver_failed'] for t in trace), **head_audit))
    print(f'Completed ncut-OT E3 at {directory}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Prepared SVG2000 cache folder')
    parser.add_argument('--output', type=Path, required=True, help='A new output folder')
    parser.add_argument('--clusters', type=int, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--graph', type=Path, help='Optional archived weighted_positive.npz aligned with cache barcodes')
    parser.add_argument('--rscript', default=os.environ.get('NCUT_OT_RSCRIPT', 'Rscript'))
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1 or args.clusters < 2 or args.seed < 0:
        parser.error('Expected threads >= 1, clusters >= 2 and seed >= 0')
    torch.set_num_threads(args.threads)
    with threadpool_limits(args.threads):
        train(args)


if __name__ == '__main__':
    main()
