# ncut-OT E3

基于 Spot–Gene 二部传播、固定空间图和 NCut 引导最优传输的空间转录组聚类模型。

当前整理版本对应已完成的 DLPFC 12 片实验，原名“无 motif E3”，采用 200 轮表达重构预训练、一次中间 EEE 初始化和 100 轮联合训练。最终标签来自训练头 `Q.argmax`。本仓库将实验代码整理为独立 Python 模块，保留原模型和优化目标的数值实现。

完整输入数据已打包到同仓库的 [DLPFC12 数据 Release](https://github.com/dongle227/bio-cluster/releases/tag/dlpfc12-data-v1)，包含12片原始H5AD、冻结SVG2000缓存、评价标签与固定空间图。[数据说明与下载](datasets/README.md)提供校验清单和自动下载命令。

HBC乳腺癌的四seed实验也已归档，包括 [实验结果](results/hbc/REPORT.md)、[运行入口](experiments/hbc/README.md) 和 [完整数据与模型Release](https://github.com/dongle227/bio-cluster/releases/tag/hbc-data-v1)。

## 从输入到输出

```mermaid
flowchart TD
    A[原始计数与空间坐标] --> B[归一化、log1p、Moran SVG2000]
    B --> C[表达 X 与 Top64 Spot–Gene 图]
    B --> D[空间 KNN6 与高斯距离权重]
    C --> E[二部传播与空间聚合编码器]
    D --> E
    E --> F[200轮 MSE 预训练]
    F --> G[一次 EEE 初始化中心、协方差、先验和容量]
    G --> H[100轮联合训练]
    D --> I[NCut 结构梯度]
    H --> Q[当前预测 Q]
    Q --> I
    I --> J[容量约束 Sinkhorn OT 目标 Y]
    Q --> J
    J --> K[MSE + 预热聚类交叉熵]
    K --> H
    H --> O[最终重新前向，Q.argmax 标签]
```

编码器维度为 `2000 → 128 → 30`，解码器为 `30 → 128 → 2000`。二部图聚合系数为 0.2，空间分支采用 0.05 自身信息与 0.95 邻域聚合。空间图与二部图在训练中固定，异配分支关闭。

联合目标为

\[
L(t)=L_{\mathrm{MSE}}+0.005\min(t/20,1)\operatorname{CE}(Y,Q).
\]

NCut 梯度以系数 0.5 修正 `-log Q` 的 OT 代价，Sinkhorn 温度为 1.0。目标 Y 停止梯度，交叉熵更新编码器、解码器和聚类中心。共享协方差、先验和 OT 容量在联合训练中固定。完整公式见 [模型说明](docs/METHOD.zh-CN.md)。

当前基线利用本切片的表达与空间信息。Reactome、KEGG、STRING 的历史探索单独列在结果说明中。

## 安装

需要 Python、R 和 R 包 `mclust`。Python 依赖安装命令为

```bash
python -m pip install -r requirements.txt
```

R 中安装依赖

```r
install.packages("mclust")
```

本次独立入口验证使用 CPU PyTorch 2.14.1、NumPy 2.2.6、SciPy 1.15.3、pandas 2.3.3、scikit-learn 1.7.2、h5py 3.16.0，R 4.6.2 与 mclust 6.1.3。其他依赖版本的数值一致性需要另行核验。

## 数据准备

下载全部12片已上传数据

```bash
python scripts/download_data.py
```

先下载一片进行复现

```bash
python scripts/download_data.py --slices 151507
```

脚本支持仓库的私有访问权限，可使用已保存的Git凭据或 `GH_TOKEN` / `GITHUB_TOKEN` 环境变量。解压后可以直接使用 `data/cache/151507_svg2000` 训练，评价标签位于 `data/labels/151507.csv`。

需要从原始数据重新处理时，数据准备入口支持项目使用的 DLPFC 原始计数 H5AD 格式，包含 CSR 编码的 `X`、`obsm/spatial` 和 obs/var 索引。存在 `obs/in_tissue` 时按其过滤组织内 spots。下载后的原始H5AD位于 `data/raw/`。以下命令写入新的缓存目录

```bash
python -m ncut_ot_e3.data --h5ad data/raw/DLPFC_151507.h5ad --output data/rebuilt/151507_svg2000
```

也可以直接使用已有 SVG2000 缓存。每片缓存需要

```text
151507_svg2000/
    X.npy          # N×2000，log归一化表达，尚未做编码器缩放
    B.npz          # N×2000，表达加权二部矩阵，入口再取每行Top64
    coords.npy     # N×2 空间坐标
    barcodes.npy   # N个唯一字符串，行顺序与矩阵相同
    genes.npy      # 数据准备入口保存的2000个基因名
```

编码器入口的缩放采用 `sqrt(max(std, 0.1))` 作分母，随后截断至 `[-10,10]`，与归档代码一致。

## 训练

每次运行给出一个 seed，同时用于网络和中间 EEE 初始化。使用新的输出目录，便于保留各次运行。

```bash
python -m ncut_ot_e3.train --input data/cache/151507_svg2000 --output outputs/151507/seed1 --clusters 7 --seed 1
```

如果 `Rscript` 不在 PATH 中，可传入可执行文件路径

```powershell
python -m ncut_ot_e3.train --input data/cache/151507_svg2000 --output outputs/151507/seed1 --clusters 7 --seed 1 --rscript "C:/Program Files/R/R-4.6.2/bin/Rscript.exe"
```

训练默认使用 2 个 CPU 线程。对于 DLPFC，151669、151670、151671、151672 的预设 K 为 5，其余八片为 7。K 是实验输入。模型为每个预训练 embedding 拟合一次 EEE，最终输出阶段使用训练头。

训练脚本默认从坐标重建空间图。使用已上传归档图时传入 `--graph data/graphs/151507/weighted_positive.npz`，该图与上传缓存的条码顺序一致。

## 输出与离线评价

每次训练保存 `pretrain.pt`、`final.pt`、`embedding.npy`、`final_Q.npy`、`predictions.csv`、逐轮日志和单次初始化记录。预测表的 `pred_Q` 使用从 1 开始的簇编号。

评价标签 CSV 使用 `barcode,reference` 两列，未标注 spot 的 reference 留空。训练完成后执行

```bash
python -m ncut_ot_e3.evaluate --predictions outputs/151507/seed1/predictions.csv --labels data/labels/151507.csv --output outputs/151507/seed1/evaluation.json
```

训练入口只读取表达、坐标与缓存条码，参考标签由评价入口读取。

## 已完成结果

每个 seed 都覆盖相同的 12 片 DLPFC，各片等权。

| 运行 seed | ARI | NMI |
|---|---:|---:|
| 0 | 0.538036 | 0.663189 |
| 1 | 0.515731 | 0.655958 |
| 2 | 0.542675 | 0.672061 |
| 3 | 0.517519 | 0.657316 |
| **0–3 均值** | **0.528490** | **0.662131** |

seeds 1–3 的均值为 ARI 0.525308、NMI 0.661778。逐片逐 seed 的已完成分数保存在 [results/ncut_ot_e3_per_run.csv](results/ncut_ot_e3_per_run.csv)。比较口径与其他方法结果见 [结果说明](docs/RESULTS.zh-CN.md)。

HBC采用20个细分组织域、K=20，3798个spots，沿用200+100轮固定协议。seeds0–3的平均ARI为0.475896、NMI为0.672902。初始EEE的平均ARI/NMI为0.474735/0.670555。逐seed结果与预测见 [results/hbc](results/hbc)。

## 代码与验证

| 文件 | 用途 |
|---|---|
| `ncut_ot_e3/data.py` | 原始计数准备、SVG2000 缓存读取、固定图构建 |
| `ncut_ot_e3/model.py` | 原编码器与解码器 |
| `ncut_ot_e3/spatial.py` | 原空间邻接与距离核函数 |
| `ncut_ot_e3/objectives.py` | 原 EEE 头、soft NCut、OT 和损失 |
| `ncut_ot_e3/initialization.py` | 原初始化参数校验与容量计算 |
| `ncut_ot_e3/initialize_once.R` | 单次中间 EEE |
| `ncut_ot_e3/train.py` | 独立的 200+100 轮训练入口 |
| `ncut_ot_e3/evaluate.py` | 按 barcode 对齐的离线评价 |
| `protocol.json` | 已选基线的固定协议 |
| `provenance.json` | 原代码与归档结果的来源和 SHA-256 |
| `verification.json` | 本次独立入口与历史归档的核验记录 |
| `scripts/download_data.py` | 下载已上传的12片数据并逐文件核验SHA-256 |
| `datasets/dlpfc12-manifest.json` | 数据包和内部每个文件的大小、SHA-256与条码统计 |
| `archive/original_layout/` | 13个原始代码文件，2274行，保留原目录关系与原文件字节 |
| `archive/source-manifest.json` | 原始代码快照的逐文件来源、行数与SHA-256 |

整理时核对了全部 12 片重建空间图，并用 151507 seed1 完整训练 200+100 轮。该片的预训练 embedding、最终 embedding、Q 概率、硬分组和逐轮联合训练数值与历史归档完全一致。核验范围见 `verification.json`。

当前独立Python核心约600行。原始实现分布在训练入口、模型、目标函数、构图、评价和上游数据处理等多个文件中，原始快照共2274行。两者的对应关系见 [代码来源说明](archive/README.md)。训练日志、缓存、模型权重和重复版本会占用原工作区的大部分体积，文件大小与核心算法代码行数分别记录。

## 已知局限

当前结果对中间初始化较敏感。seeds 1–3 中，联合训练前的平均 ARI/NMI 为 0.521369/0.655398，联合训练后为 0.525308/0.661778。初始化阶段审计见 [初始化分析](docs/INITIALIZATION_AUDIT.zh-CN.md)。

12 片均曾参与方法开发。跨组织泛化与 NCut 单独贡献仍需相应对照支持。历史 200+200 延长训练在 24/36 组完成后停止，当前仓库采用已完成的 200+100 轮基线。
