# HBC 固定协议实验

本实验将当前ncut-OT E3直接应用于已有Human Breast Cancer数据，采用3798个spots、SVG2000及20个细分组织域，K固定为20。训练seed与中间EEE seed配对为0、1、2、3。预训练200轮，联合训练100轮，最终Q.argmax。

## 下载已完成实验

```bash
python scripts/download_data.py --manifest datasets/hbc-manifest.json
```

默认解压到 `data/hbc/`，包含

| 路径 | 内容 |
|---|---|
| `raw/` | 原始10x计数、metadata.tsv、空间坐标与原始图像 |
| `HBC_raw.h5ad` | 由10x输入转换的原始计数H5AD |
| `cache/HBC_svg2000/` | 当前模型使用的冻结SVG2000缓存 |
| `reference.csv` | barcode对齐的20域评价标签 |
| `runs/seed0/` 至 `runs/seed3/` | 四次完整运行，包含预训练与最终模型、概率、embedding、预测、EEE参数和训练日志 |
| `metrics.csv`、`phase_metrics.csv`、`summary.csv` | 最终分数、初始化对照与seed统计 |
| 原始实验脚本 | 本地实验实际使用的prepare_hbc.py、run_seeds.py、summarize.py |

完整资产位于 [hbc-data-v1 Release](https://github.com/dongle227/bio-cluster/releases/tag/hbc-data-v1)。逐文件清单见 [hbc-manifest.json](../../datasets/hbc-manifest.json)。

## 重新训练

安装根目录依赖和R/mclust后，使用已下载的冻结输入运行

```bash
python experiments/hbc/run_seeds.py
python experiments/hbc/summarize.py
```

新运行默认保存到 `outputs/hbc/seed0` 至 `outputs/hbc/seed3`，采用两个并行进程，每次训练两个CPU线程。可通过 `NCUT_OT_RSCRIPT` 指定Rscript路径，通过 `NCUT_OT_HBC_HOME` 指定已解压数据目录，通过 `NCUT_OT_HBC_OUTPUT` 指定新的运行输出目录。

也可只运行一个seed

```bash
python -m ncut_ot_e3.train --input data/hbc/cache/HBC_svg2000 --output outputs/hbc/single_seed0 --clusters 20 --seed 0
python -m ncut_ot_e3.evaluate --predictions outputs/hbc/single_seed0/predictions.csv --labels data/hbc/reference.csv --output outputs/hbc/single_seed0/evaluation.json
```

从10x重新预处理时，将Release中的 `raw/` 放到一个新的数据目录，再设置 `NCUT_OT_HBC_HOME` 并运行 `python experiments/hbc/prepare_hbc.py`。脚本按原训练流程生成新的缓存和评价标签。

## 已完成结果

| Seed | ARI | NMI | 最终硬簇数 |
|---|---:|---:|---:|
| 0 | 0.495661 | 0.669833 | 20 |
| 1 | 0.500732 | 0.691399 | 20 |
| 2 | 0.481611 | 0.665626 | 20 |
| 3 | 0.425580 | 0.664749 | 20 |
| **均值** | **0.475896** | **0.672902** | **20** |

初始EEE的平均ARI/NMI为0.474735/0.670555，联合训练后的平均增量为+0.001161/+0.002347。详细报告见 [results/hbc/REPORT.md](../../results/hbc/REPORT.md)。
