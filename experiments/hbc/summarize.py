"""Summarize completed HBC runs and their saved intermediate EEE partitions."""
from pathlib import Path
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

REPOSITORY = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get('NCUT_OT_HBC_OUTPUT', REPOSITORY / 'outputs/hbc'))
DATA = Path(os.environ.get('NCUT_OT_HBC_HOME', REPOSITORY / 'data/hbc'))


def main():
    result = pd.read_csv(ROOT / 'metrics.csv')
    labels = pd.read_csv(DATA / 'reference.csv', keep_default_na=False)
    rows = []
    for item in result.to_dict(orient='records'):
        if item['status'] != 'completed':
            rows.append(item)
            continue
        posterior = np.loadtxt(ROOT / f'seed{item["seed"]}/posterior.csv', delimiter=',', ndmin=2)
        initial = posterior.argmax(1)
        item['initial_EEE_ARI'] = adjusted_rand_score(labels.reference, initial)
        item['initial_EEE_NMI'] = normalized_mutual_info_score(labels.reference, initial)
        item['delta_ARI'] = item['ARI'] - item['initial_EEE_ARI']
        item['delta_NMI'] = item['NMI'] - item['initial_EEE_NMI']
        rows.append(item)
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / 'phase_metrics.csv', index=False)
    complete = table[table.status == 'completed']
    means = complete[['initial_EEE_ARI', 'initial_EEE_NMI', 'ARI', 'NMI', 'delta_ARI', 'delta_NMI']].mean()
    lines = ['# HBC上的ncut-OT E3固定协议实验', '', '2026-12-02。数据来自hbc-data-v1 Release中保存的Human_Breast_Cancer原始输入。', '',
             '共3798个spots、36601个原始基因。按原模型流程选择SVG2000，以原始计数归一化到10000并log1p，构建Spot–Gene Top64及固定一阶空间距离图。模型保留200轮MSE预训练、一次同seed中间EEE、100轮NCut–OT联合训练。lambda=0.005，eta=0.5，tau=1，20轮预热，异配关闭，最终Q.argmax。', '',
             '主评价采用metadata.tsv中的ground_truth，即20个细分组织域，K固定为20。参考标签仅在预处理之后导出给离线评价。四个seed使用相同参数与数据。', '',
             '| Seed | 初始EEE ARI | 最终Q ARI | ΔARI | 初始EEE NMI | 最终Q NMI | ΔNMI | 最终硬簇数 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in complete.itertuples():
        lines.append(f'| {row.seed} | {row.initial_EEE_ARI:.6f} | {row.ARI:.6f} | {row.delta_ARI:+.6f} | {row.initial_EEE_NMI:.6f} | {row.NMI:.6f} | {row.delta_NMI:+.6f} | {row.hard_clusters} |')
    lines += [f'| **均值** | **{means.initial_EEE_ARI:.6f}** | **{means.ARI:.6f}** | **{means.delta_ARI:+.6f}** | **{means.initial_EEE_NMI:.6f}** | **{means.NMI:.6f}** | **{means.delta_NMI:+.6f}** | — |', '',
              f'完成{len(complete)}/4个seed。最终ARI的seed间样本标准差为{complete.ARI.std():.6f}，NMI为{complete.NMI.std():.6f}。', '',
              '初始EEE与最终Q之间的变化来自完整100轮联合训练，其中包含MSE与聚类目标共同更新。该前后比较不单独估计NCut的因果增益。HBC与DLPFC的标签语义和K不同，各数据集的绝对分数分别报告。', '',
              '[数据协议](../../data/hbc/protocol.json) · [最终逐seed结果](metrics.csv) · [初始与最终对照](phase_metrics.csv) · [种子统计](summary.csv)', '',
              '每个seed目录保留pretrain.pt、final.pt、pretrain_embedding.npy、embedding.npy、final_Q.npy、predictions.csv、EEE参数、单次初始化记录和训练日志。']
    (ROOT / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(table.to_string(index=False))
    print('MEANS', json.dumps(means.to_dict()), flush=True)


if __name__ == '__main__':
    main()
