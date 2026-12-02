# DLPFC12 实验数据

完整数据位于本仓库的 [dlpfc12-data-v1 Release](https://github.com/dongle227/bio-cluster/releases/tag/dlpfc12-data-v1)。每张切片单独一个ZIP，共12个，压缩后合计约464 MB。原始H5AD约1.33 GB，SVG2000缓存约442 MB，解压还包含标签和空间图。

每个数据包使用以下目录结构

```text
raw/DLPFC_151507.h5ad
cache/151507_svg2000/X.npy
cache/151507_svg2000/B.npz
cache/151507_svg2000/coords.npy
cache/151507_svg2000/barcodes.npy
cache/151507_svg2000/genes.npy
labels/151507.csv
graphs/151507/weighted_positive.npz
```

缓存中的X为log归一化表达，B为相同基因顺序的表达加权二部矩阵，训练入口再取每spot的Top64。标签表使用 `barcode,reference` 两列，未标注spot的reference留空。空间图与缓存条码顺序一致。原始H5AD同时保留其原有观测信息，训练入口的数据准备过程只读取计数、坐标、组织掩码与基因/条码索引。

## 下载与核验

在仓库根目录下载所有切片

```bash
python scripts/download_data.py
```

只下载指定切片

```bash
python scripts/download_data.py --slices 151507 151670
```

校验已解压文件

```bash
python scripts/download_data.py --verify-local
```

可用 `--destination` 指定本地数据目录。默认解压到仓库的 `data/`，下载的ZIP保存在 `data/downloads/`。脚本先校验ZIP的SHA-256，再核验每个解压文件的大小与SHA-256。已有数据通过核验后可复用。

仓库为私有仓库时，脚本使用 `GH_TOKEN` 或 `GITHUB_TOKEN` 环境变量，也可以复用本机已保存的GitHub Git凭据。下载令牌只在请求时使用。

## 数据来源与一致性

本次上传使用原实验的本地DLPFC原始H5AD及冻结SVG2000缓存。上传前逐片核验原始H5AD与缓存元数据的输入SHA-256，并核验缓存与motif消融归档中冻结的输入指纹。每个ZIP的全部成员均完成解压校验和SHA-256比对。

数据清单见 [dlpfc12-manifest.json](dlpfc12-manifest.json)，含每片spot数、有效标签数、预设K、数据包大小和所有文件的校验值。

## HBC乳腺癌数据与完成模型

另有 [hbc-data-v1 Release](https://github.com/dongle227/bio-cluster/releases/tag/hbc-data-v1)，包含HBC的原始输入、冻结缓存、评价标签和seeds0–3全部完成产物。使用下列命令下载到 `data/hbc/`

```bash
python scripts/download_data.py --manifest datasets/hbc-manifest.json
```

数据清单见 [hbc-manifest.json](hbc-manifest.json)，运行说明见 [HBC实验入口](../experiments/hbc/README.md)。

## 使用上传数据训练与评价

```bash
python -m ncut_ot_e3.train --input data/cache/151507_svg2000 --graph data/graphs/151507/weighted_positive.npz --output outputs/151507/seed1 --clusters 7 --seed 1
python -m ncut_ot_e3.evaluate --predictions outputs/151507/seed1/predictions.csv --labels data/labels/151507.csv --output outputs/151507/seed1/evaluation.json
```
