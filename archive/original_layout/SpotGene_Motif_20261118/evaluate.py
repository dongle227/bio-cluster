"""Reference labels are loaded only by this offline evaluator."""
from pathlib import Path
import json
import os

import h5py
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_rand_score, average_precision_score, f1_score, normalized_mutual_info_score, roc_auc_score
from sklearn.metrics.cluster import contingency_matrix

from motif import adjacency

DATA = Path(__file__).resolve().parent.parent / 'DLPFC' / 'DLPFC'


def write_csv(frame, path, **options):
    temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    frame.to_csv(temporary, **options)
    temporary.replace(path)


def reference_truth(sid, barcodes):
    with h5py.File(DATA / f'DLPFC_{sid}.h5ad', 'r') as handle:
        obs = handle['obs']
        ids = obs[obs.attrs.get('_index', '_index')].asstr()[:]
        label = obs['cluster']
        if isinstance(label, h5py.Group):
            categories = label['categories'].asstr()[:]
            codes = label['codes'][:]
            truth = np.full(len(ids), '', dtype=object)
            truth[codes >= 0] = categories[codes[codes >= 0]]
        else:
            truth = label.asstr()[:]
    index = pd.Index(ids).get_indexer(barcodes)
    if np.any(index < 0) or len(np.unique(index)) != len(index):
        raise ValueError('Unmatched or duplicated reference barcodes')
    truth = truth[index].astype(str)
    known = ~np.isin(np.char.lower(np.char.strip(truth)), ['', 'nan', 'na', 'none', 'unknown', 'unassigned'])
    return truth, known


def tail_rate(target, score, count):
    """Expected precision when the cutoff splits a group of tied scores."""
    cutoff = np.partition(score, len(score) - count)[-count]
    past = score > cutoff
    tied = score == cutoff
    return (target[past].sum() + (count - past.sum()) * target[tied].mean()) / count


def relation_metrics(spatial, scores, truth, known, sid):
    i, j = spatial.pairs.T
    valid = known[i] & known[j]
    same = truth[i] == truth[j]
    first = spatial.hops == 1
    crossing = first & valid & ~same
    boundary = np.zeros(len(truth), dtype=bool)
    boundary[i[crossing]] = boundary[j[crossing]] = True
    near_boundary = boundary[i] | boundary[j]
    strata = {'all': valid, 'hop1': valid & first, 'hop2plus': valid & ~first,
              'boundary': valid & near_boundary, 'boundary_hop1': valid & near_boundary & first}
    rows = []
    for name, mask in strata.items():
        y = same[mask]
        for method, values in sorted(scores.items()):
            p = values[mask]
            count = len(y)
            two_classes = np.unique(y).size == 2
            top = max(1, int(np.ceil(.1 * count)))
            rows.append(dict(slice=sid, stratum=name, method=method, n_edges=count,
                             homophily=float(y.mean()) if count else np.nan,
                             boundary_spots=int(boundary.sum()),
                             AUROC=roc_auc_score(y, p) if two_classes else np.nan,
                             AUPRC=average_precision_score(y, p) if count and y.any() else np.nan,
                             cross_AUPRC=average_precision_score(~y, -p) if count and (~y).any() else np.nan,
                             top_k=top if count else 0,
                             top10pct_same=tail_rate(y, p, top) if count else np.nan,
                             bottom10pct_cross=tail_rate(~y, -p, top) if count else np.nan))
    return pd.DataFrame(rows)


def motif_diagnostics(spatial, scores, detail):
    def quantiles(values):
        return np.quantile(values, [0, .1, .5, .9, .99, 1]).tolist()

    first = spatial.hops == 1
    valid_range = scores['A6']
    return dict(spots=spatial.base.shape[0], candidate_edges=len(first), base_edges=int(first.sum()),
                median_edge_distance=spatial.median, locality_radius=spatial.radius,
                initial_knn_isolates=spatial.rescued, gene_degree_quantiles=quantiles(detail['gene_degree']),
                spot_degree_quantiles=quantiles(detail['spot_degree']), gene_weight_quantiles=quantiles(detail['omega']),
                common_genes_quantiles=quantiles(scores['A2']), motif_score_quantiles=quantiles(valid_range),
                zero_weighted_diagonal=int(np.count_nonzero(detail['weighted_diagonal'] == 0)),
                zero_motif=float(np.mean(valid_range == 0)), zero_motif_hop1=float(np.mean(valid_range[first] == 0)),
                zero_motif_hop2plus=float(np.mean(valid_range[~first] == 0)) if (~first).any() else None,
                joined_score_quantiles=quantiles(scores['A7']), edges_by_hop=np.bincount(spatial.hops)[1:].tolist())


def collect_relationships(base):
    paths = sorted(base.glob('phase1/*/relationships.csv'))
    if not paths:
        return
    table = pd.concat([pd.read_csv(path, dtype={'slice': str}) for path in paths], ignore_index=True)
    table.to_csv(base / 'phase1_summary.csv', index=False)
    mean = table.groupby(['stratum', 'method'], as_index=False).agg(
        n_slices=('slice', 'nunique'), AUROC=('AUROC', 'mean'), AUPRC=('AUPRC', 'mean'),
        cross_AUPRC=('cross_AUPRC', 'mean'), top10pct_same=('top10pct_same', 'mean'),
        bottom10pct_cross=('bottom10pct_cross', 'mean'))
    mean.to_csv(base / 'phase1_means.csv', index=False)


def match_clusters(truth, pred, known):
    classes, labels = np.unique(truth[known]), np.unique(pred[known])
    row, col = linear_sum_assignment(contingency_matrix(truth[known], pred[known]), maximize=True)
    mapping = dict(zip(labels[col], classes[row]))
    mapped = np.array([mapping.get(value, f'unmatched_{value}') for value in pred])
    return mapped, mapping, dict(ARI=adjusted_rand_score(truth[known], pred[known]),
                                NMI=normalized_mutual_info_score(truth[known], pred[known]),
                                Macro_F1=f1_score(truth[known], mapped[known], labels=classes, average='macro', zero_division=0),
                                n_labeled=int(known.sum()), fitted_clusters=len(np.unique(pred)))


def graph_metrics(path, coords, edge, truth, known, config):
    pairs, active = edge['pairs'], edge['active']
    base = edge['hops'] == 1
    added, removed = active & ~base, base & ~active
    swaps, joint = edge['swaps'], edge['joint']
    i, j = pairs.T
    valid = known[i] & known[j]
    same = truth[i] == truth[j]
    out = {}
    for name, mask in [('original', base), ('final', active), ('added', added), ('deleted', removed)]:
        subset = mask & valid
        out[f'{name}_edges'] = int(mask.sum())
        out[f'{name}_labeled_edges'] = int(subset.sum())
        out[f'{name}_homophily'] = float(same[subset].mean()) if subset.any() else None
        out[f'{name}_heterophily'] = float((~same[subset]).mean()) if subset.any() else None
        out[f'{name}_mean_distance'] = float(edge['distance'][mask].mean()) if mask.any() else None
    n = len(coords)
    weights = joint[active] if config['edit'] in ('keep', 'swap') else np.ones(active.sum())
    weighted = adjacency(n, pairs[active], weights)
    row_mass = np.asarray(weighted.sum(axis=1)).ravel()
    inverse = np.divide(1., row_mass, out=np.zeros_like(row_mass), where=row_mass > 0)
    pair_flow = weights * (inverse[i[active]] + inverse[j[active]])
    valid_flow = pair_flow[valid[active]].sum()
    same_flow = pair_flow[(valid & same)[active]].sum()
    out['final_same_propagation_mass'] = float(same_flow / valid_flow) if valid_flow > 0 else None
    degree = {}
    for name, mask in [('original', base), ('final', active), ('added', added), ('deleted', removed)]:
        graph = adjacency(n, pairs[mask])
        values = graph.getnnz(axis=1)
        degree[name] = values
        out[f'{name}_degree_min'] = int(values.min())
        out[f'{name}_degree_mean'] = float(values.mean())
        out[f'{name}_degree_max'] = int(values.max())
        if name in ('original', 'final'):
            components, indexes = connected_components(graph, directed=False)
            out[f'{name}_components'] = int(components)
            out[f'{name}_largest_component'] = int(np.bincount(indexes).max())
    if (degree['final'].min() <= 0 or max(degree['deleted'].max(), degree['added'].max()) > config['budget']
            or np.any(joint[swaps[:, 2]] <= joint[swaps[:, 1]])
            or np.any(edge['distance'][added] > config['hops'] * np.median(edge['distance'][base]) + 1e-6)):
        raise AssertionError(f'Invalid topology or edit plan at {path}')
    out['components_change'] = out['final_components'] - out['original_components']
    degree_table = pd.DataFrame(degree)
    degree_table['positive_weight_degree'] = edge['positive_degree']
    write_csv(degree_table, path / 'node_degrees.csv', index_label='spot_index')
    hist = {name: np.bincount(values).tolist() for name, values in degree.items()}
    (path / 'degree_distributions.json').write_text(json.dumps(hist, indent=2), encoding='utf-8')
    return out


def collect(base, plots):
    rows = []
    references = {}
    for fit in sorted(base.glob('*/*/*/*/seed*/fit.json')):
        path = fit.parent
        stage, setting = path.relative_to(base).parts[:2]
        config = json.loads((path / 'config.json').read_text(encoding='utf-8'))
        result = json.loads(fit.read_text(encoding='utf-8'))
        result['sigma_distance'] = result.pop('sigma')
        pred = pd.read_csv(path / 'predictions.csv')
        sid = config['slice']
        key = sid, tuple(pred.barcode)
        if key not in references:
            references[key] = reference_truth(sid, pred.barcode)
        truth, known = references[key]
        mapped, mapping, metrics = match_clusters(truth, pred.cluster.to_numpy(), known)
        coords = np.load(path / 'coords.npy')
        with np.load(path / 'edges.npz') as edges:
            row = dict(stage=stage, setting=setting, **{k: v for k, v in config.items() if k != 'source_sha256'},
                       **result, **metrics, **graph_metrics(path, coords, edges, truth, known, config))
            if plots and not (path / 'figures_complete.json').exists():
                from figures import save_figures
                save_figures(path, config, row, coords, edges, truth, known, mapped)
        evaluated = pred.assign(reference=np.where(known, truth, ''), mapped_cluster=mapped,
                                spatial_x=coords[:, 0], spatial_y=coords[:, 1])
        write_csv(evaluated, path / 'evaluated_predictions.csv', index=False)
        (path / 'metrics.json').write_text(json.dumps(dict(**row, label_matching={int(k): v for k, v in mapping.items()}),
                                                     indent=2, ensure_ascii=False), encoding='utf-8')
        rows.append(row)
    if not rows:
        return
    table = pd.DataFrame(rows).sort_values(['stage', 'setting', 'variant', 'slice', 'seed'])
    write_csv(table, base / 'clustering_summary.csv', index=False)
    keys = ['stage', 'setting', 'variant']
    metrics = ['ARI', 'NMI', 'Macro_F1', 'added_edges', 'deleted_edges', 'final_homophily',
               'added_homophily', 'deleted_heterophily', 'training_seconds', 'motif_seconds']
    mean = table.groupby(keys, as_index=False)[metrics].mean()
    mean['fits'] = table.groupby(keys).size().to_numpy()
    write_csv(mean, base / 'clustering_means.csv', index=False)
    keep = table[table.stage == 'stability']
    if len(keep):
        write_csv(keep.groupby(['variant', 'slice'])[['ARI', 'NMI', 'Macro_F1']].agg(['mean', 'std', 'count']),
                  base / 'stability_by_slice.csv')
