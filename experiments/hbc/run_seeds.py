"""Run the fixed ncut-OT E3 protocol on HBC seeds 0 through 3."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd

REPOSITORY = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get('NCUT_OT_HBC_HOME', REPOSITORY / 'data/hbc'))
OUT = Path(os.environ.get('NCUT_OT_HBC_OUTPUT', REPOSITORY / 'outputs/hbc'))


def run(seed):
    output = OUT / f'seed{seed}'
    log_dir = OUT / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONIOENCODING='utf-8')
    command = [sys.executable, '-B', '-u', '-m', 'ncut_ot_e3.train',
               '--input', str(ROOT / 'cache/HBC_svg2000'), '--output', str(output),
               '--clusters', '20', '--seed', str(seed), '--threads', '2',
               '--rscript', os.environ.get('NCUT_OT_RSCRIPT', 'Rscript')]
    if not (output / 'complete.json').exists():
        with (log_dir / f'seed{seed}.log').open('w', encoding='utf-8') as stream:
            result = subprocess.run(command, cwd=REPOSITORY, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            print(f'FAILED seed {seed}; see logs/seed{seed}.log', flush=True)
            return dict(seed=seed, status='failed')
    with (log_dir / f'seed{seed}_evaluation.log').open('w', encoding='utf-8') as stream:
        subprocess.run([sys.executable, '-B', '-m', 'ncut_ot_e3.evaluate',
                        '--predictions', str(output / 'predictions.csv'), '--labels', str(ROOT / 'reference.csv'),
                        '--output', str(output / 'evaluation.json')], cwd=REPOSITORY, env=env,
                       stdout=stream, stderr=subprocess.STDOUT, check=True)
    scores = json.loads((output / 'evaluation.json').read_text(encoding='utf-8'))
    complete = json.loads((output / 'complete.json').read_text(encoding='utf-8'))
    counts = pd.read_csv(output / 'predictions.csv').pred_Q.value_counts().sort_index()
    counts.rename_axis('cluster').rename('spots').to_csv(output / 'cluster_sizes.csv')
    row = dict(seed=seed, status='completed', **scores, hard_clusters=len(counts),
               solver_failures=complete['solver_failures'], MSE=complete['MSE'], NCut=complete['NCut'])
    print(json.dumps(row), flush=True)
    return row


def main():
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run, [0, 1, 2, 3]))
    pd.DataFrame(results).to_csv(OUT / 'metrics.csv', index=False)
    complete = pd.DataFrame([row for row in results if row['status'] == 'completed'])
    if len(complete):
        complete[['ARI', 'NMI']].agg(['mean', 'std', 'min', 'max']).to_csv(OUT / 'summary.csv')
        print(complete[['seed', 'ARI', 'NMI', 'hard_clusters']].to_string(index=False), flush=True)
    if len(complete) != 4:
        raise SystemExit('One or more HBC runs did not complete; failed runs were retained.')


if __name__ == '__main__':
    main()
