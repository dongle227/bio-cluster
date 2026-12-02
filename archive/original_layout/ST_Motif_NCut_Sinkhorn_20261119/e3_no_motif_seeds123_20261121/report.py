
"""Verify the independent-seed archive and write a self-contained results report."""
from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd
from scipy import sparse

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs'
PROJECT=ROOT.parent
ORIGINAL=PROJECT/'e3_motif_factorial_20261121'
SEEDS=(1,2,3)


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    value=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            value.update(chunk)
    return value.hexdigest()


def main():
    protocol=read(OUT/'protocol.json')
    for path,value in protocol['code'].items():
        assert digest(Path(path))==value
    records=[]
    for sid in protocol['slices']:
        original=ORIGINAL/'runs'/sid/'spatial_distance'
        anchor=sparse.load_npz(original/'weighted_positive.npz')
        original_ids=np.load(original.parent/'barcodes.npy')
        for seed in SEEDS:
            home=OUT/sid/f'seed{seed}'
            folder=home/'spatial_distance'
            np.testing.assert_array_equal(np.load(home/'barcodes.npy'),original_ids)
            graph=sparse.load_npz(folder/'weighted_positive.npz')
            assert (graph!=anchor).nnz==0
            metrics=read(folder/'metrics.json')
            attempt=read(folder/'initialization_attempt.json')
            assert metrics['seed']==metrics['EEE_seed']==attempt['seed']==seed
            assert attempt['calls']==1
            assert attempt['embedding_sha256']==digest(folder/'pretrain_embedding.npy')
            row=dict(slice=sid,training_seed=seed,EEE_seed=attempt['seed'],EEE_calls=1,
                     initialization_status=attempt['status'],training_status=metrics['status'],
                     final_EEE_calls=metrics['final_EEE_calls_new'])
            if metrics['status']=='completed':
                log=(folder/'initialization.log').read_text(encoding='utf8',errors='replace')
                assert 'calls 1' in log and f'seed {seed}' in log
                q=np.load(folder/'final_Q.npy')
                assert q.shape==(len(original_ids),5 if sid in ('151669','151670','151671','151672') else 7)
                assert np.isfinite(q).all() and np.allclose(q.sum(1),1,atol=1e-5)
                assert len(pd.read_csv(folder/'pretrain_trace.csv'))==200
                assert len(pd.read_csv(folder/'training.csv'))==100
                assert len(np.unique(q.argmax(1)))==q.shape[1]
                initial=__import__('torch').load(folder/'pretrain.pt',weights_only=True,map_location='cpu')
                assert {int(x['step']) for x in initial['optimizer']['state'].values()}=={200}
                row['solver_failures']=metrics['solver_failures']
            records.append(row)
    audit=pd.DataFrame(records)
    audit.to_csv(OUT/'run_audit.csv',index=False)
    metrics=pd.read_csv(OUT/'metrics.csv',dtype={'slice':str})
    assert len(metrics)==48 and len(audit)==36
    means=pd.read_csv(OUT/'per_seed_means.csv').set_index('seed')
    seed0=means.loc[0,['ARI','NMI']]
    later=means.loc[[1,2,3],['ARI','NMI']]
    all_means=means[['ARI','NMI']]
    completion=dict(completed=int((audit.training_status=='completed').sum()),
                    failed=int((audit.training_status!='completed').sum()),training_seeds=list(SEEDS),
                    intermediate_EEE_calls=int(audit.EEE_calls.sum()),final_EEE_calls=int(audit.final_EEE_calls.sum()),
                    solver_failures=int(audit.solver_failures.fillna(0).sum()),graph_matches_seed0=True,
                    seed_means_std_ddof=1,stage='complete')
    (OUT/'validation.json').write_text(json.dumps(completion,indent=2),encoding='utf8')
    lines=['# ncut-OT E3 的种子 1、2、3 稳定性实验','',
           '本次对 12 片分别补跑网络训练种子 1、2、3，共 36 个独立运行。'
           '每个运行只有一个 seed 值，分别为 1、2、3。该值同时用于 PyTorch 网络初始化与 R/mclust 的随机状态。'
           '每个预训练 embedding 只拟合一次 EEE。最后取训练头 Q.argmax。'
           '输入、无 motif 空间图、200+100 轮长度和全部超参数与已有 seed 0 一致。'
           '图数值与 barcode 行序均逐片复核，所有运行结果保留。','',
           '## 每个 seed 的 12 片等权均值','',
           '| 运行 seed | ARI | NMI |','|---|---:|---:|']
    for seed,row in means.iterrows():
        lines.append(f'| {seed} | {row.ARI:.6f} | {row.NMI:.6f} |')
    for label,frame in [('新增 seeds 1–3',later),('全部 seeds 0–3',all_means)]:
        values=frame.mean()
        std=frame.std(ddof=1)
        lines+=['',f'{label} 的 seed 均值之均值±样本标准差为 '
                 f'ARI {values.ARI:.6f} ± {std.ARI:.6f}，NMI {values.NMI:.6f} ± {std.NMI:.6f}。']
    lines+=['','以上标准差在各 seed 的 12 片平均分数之间计算。'
            '逐片跨 seed 的标准差另存 per_slice_summary.csv，不能把 48 个切片与种子组合当作独立生物重复。'
            'seed 0 已用于选择无 motif 方案，新增种子结果用于检查其稳定性。','',
            '## 逐片平均结果','',
            '| 切片 | seed 0 ARI/NMI | seeds 1–3 平均 ARI/NMI | seeds 0–3 ARI 标准差 | seeds 0–3 NMI 标准差 |',
            '|---|---:|---:|---:|---:|']
    for sid,section in metrics.groupby('slice'):
        old=section[section.seed==0].iloc[0]
        selected=section[section.seed.isin(SEEDS)]
        lines.append(f'| {sid} | {old.ARI:.4f} / {old.NMI:.4f} | {selected.ARI.mean():.4f} / {selected.NMI.mean():.4f} | '
                     f'{section.ARI.std():.4f} | {section.NMI.std():.4f} |')
    lines+=['','## 检查与范围','',
            f"完成 {completion['completed']} 次新训练，初始化或训练失败 {completion['failed']} 次，"
            f"新增中间 EEE 调用 {completion['intermediate_EEE_calls']} 次，最终 EEE 调用 {completion['final_EEE_calls']} 次，"
            f"Sinkhorn 失败轮数 {completion['solver_failures']}。"
            '模型参数随各 seed 独立初始化，复用了相同原始图和输入。'
            '单次 EEE 的内部 EM 迭代属于同一次拟合。'
            '真实标签仅用于训练结束后的评分。'
            '本实验只检验无 motif 方案的种子稳定性，完整 motif 在新 seeds 上尚未配对运行，'
            '不能用这份结果单独判断多种子 motif 差异。','',
            '[完整方案](FULL_METHOD.md) · [逐片逐 seed 指标](runs/metrics.csv) · '
            '[每 seed 均值](runs/per_seed_means.csv) · [逐片汇总](runs/per_slice_summary.csv) · '
            '[初始化与运行审计](runs/run_audit.csv) · [冻结协议](runs/protocol.json)','']
    (ROOT/'REPORT.md').write_text('\n'.join(lines),encoding='utf8')
    baseline=read(PROJECT/'current_baseline.json')
    baseline['initialization']='one intermediate EEE at epoch 200, using the run seed'
    baseline['run_seed_policy']='one run seed sets both PyTorch and R/mclust random state'
    baseline['multiseed_result']=dict(directory=str(ROOT),seeds=[0,1,2,3],
                  seed_policy='intermediate EEE seed matches network training seed',
                  mean_ARI=float(all_means.ARI.mean()),mean_NMI=float(all_means.NMI.mean()),
                  std_over_seed_means_ARI=float(all_means.ARI.std()),std_over_seed_means_NMI=float(all_means.NMI.std()))
    (PROJECT/'current_baseline.json').write_text(json.dumps(baseline,indent=2,ensure_ascii=False),encoding='utf8')
    paths=sorted(p for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in str(p) and p.name!='SHA256SUMS')
    (ROOT/'SHA256SUMS').write_text(''.join(digest(p)+'  '+p.relative_to(ROOT).as_posix()+'\n' for p in paths),encoding='utf8')
    print(means.to_string(),flush=True)
    print('Seeds1-3:',later.mean().to_dict(),later.std().to_dict(),flush=True)
    print('Seeds0-3:',all_means.mean().to_dict(),all_means.std().to_dict(),flush=True)
    print(completion,flush=True)


if __name__=='__main__':
    main()

