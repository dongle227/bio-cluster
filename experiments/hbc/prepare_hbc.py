"""Adapt the existing HBC 10x input to the unchanged ncut-OT E3 pipeline."""
import hashlib
import json
import os
from pathlib import Path
import sys

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

REPOSITORY = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get('NCUT_OT_HBC_HOME', REPOSITORY / 'data/hbc'))
sys.path.insert(0, str(REPOSITORY))
from ncut_ot_e3.data import prepare_h5ad


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    raw = ROOT / 'raw'
    positions = pd.read_csv(raw / 'spatial/tissue_positions_list.csv', header=None,
                            names=['barcode', 'in_tissue', 'array_row', 'array_col', 'pixel_row', 'pixel_col'])
    with h5py.File(raw / 'filtered_feature_bc_matrix.h5', 'r') as f:
        matrix = f['matrix']
        counts = sparse.csc_matrix((matrix['data'][:], matrix['indices'][:], matrix['indptr'][:]),
                                    shape=tuple(matrix['shape'][:])).T.tocsr()
        barcodes = matrix['barcodes'].asstr()[:].astype(str)
        genes = matrix['features/name'].asstr()[:].astype(str)
    positions = positions.set_index('barcode').loc[barcodes]
    coords = positions[['pixel_col', 'pixel_row']].to_numpy()
    converted = ROOT / 'HBC_raw.h5ad'
    with h5py.File(converted, 'w') as f:
        group = f.create_group('X')
        group.attrs['shape'] = counts.shape
        for name, array in [('data', counts.data), ('indices', counts.indices), ('indptr', counts.indptr)]:
            group.create_dataset(name, data=array, compression='gzip')
        strings = h5py.string_dtype('utf-8')
        obs = f.create_group('obs')
        obs.attrs['_index'] = '_index'
        obs.create_dataset('_index', data=barcodes.astype(object), dtype=strings)
        obs.create_dataset('in_tissue', data=positions.in_tissue.to_numpy())
        var = f.create_group('var')
        var.attrs['_index'] = '_index'
        var.create_dataset('_index', data=genes.astype(object), dtype=strings)
        f.create_group('obsm').create_dataset('spatial', data=coords)
    cache = ROOT / 'cache/HBC_svg2000'
    prepare_h5ad(converted, cache)
    # Labels are exported only after all expression-only preprocessing has completed.
    labels = pd.read_csv(raw / 'metadata.tsv', sep='\t').set_index('ID')
    retained = np.load(cache / 'barcodes.npy').astype(str)
    evaluation = pd.DataFrame(dict(barcode=retained, reference=labels.loc[retained, 'ground_truth'].fillna('').to_numpy()))
    evaluation.to_csv(ROOT / 'reference.csv', index=False)
    source_paths = [raw / 'filtered_feature_bc_matrix.h5', raw / 'spatial/tissue_positions_list.csv', raw / 'metadata.tsv']
    protocol = dict(
        dataset='Human_Breast_Cancer', source_archive='hbc-data-v1 Release, original raw inputs',
        source_member_prefix='data/raw/Human_Breast_Cancer/',
        raw_spots=counts.shape[0], raw_genes=counts.shape[1], retained_spots=len(retained),
        clusters=20, clustering_count_policy='20 annotated fine tissue domains; standard known-K evaluation',
        seeds=[0, 1, 2, 3], intermediate_EEE_seed='matches training seed; one call per run',
        pretrain_epochs=200, joint_epochs=100, lambda_max=.005, eta=.5, tau=1., warmup_epochs=20,
        graph='fixed first-hop KNN6, 1.6 nearest-distance cutoff, Gaussian distance kernel',
        heterophily=False, external_knowledge=False, final_readout='Q.argmax',
        parameters='unchanged from selected DLPFC ncut-OT E3',
        training_label_access=False, source_sha256={p.relative_to(ROOT).as_posix():digest(p) for p in source_paths})
    (ROOT / 'protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(spots=len(retained), genes=2000, clusters=20,
                          known_labels=int(evaluation.reference.ne('').sum())), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
