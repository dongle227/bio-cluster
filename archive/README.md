# 原始代码快照

`original_layout/` 保留当前ncut-OT E3所涉及的13个原始代码文件与原目录关系，共2274行。逐文件原位置、行数和SHA-256记录在 [source-manifest.json](source-manifest.json)。快照文件按原字节保存。

| 原目录 | 对应内容 |
|---|---|
| `ST_Motif_NCut_Sinkhorn_20261119/e3_no_motif_seeds123_20261121/` | 当前seeds1–3的原训练入口、单次中间EEE及原汇总脚本 |
| `ST_Motif_NCut_Sinkhorn_20261119/e3_motif_factorial_20261121/` | seed0来源的空间图/motif消融入口与初始化脚本 |
| `ST_Motif_NCut_Sinkhorn_20261119/` | 原公共训练辅助、NCut/OT目标与R聚类接口 |
| `SpotGene_Motif_20261118/` | 原编码器、表达变换、空间构图、评价实现 |
| `BIPHY_20261108/` | 原上游缓存处理与SVG选择实现 |

独立运行入口为仓库根目录下的 `ncut_ot_e3` 模块。该入口把当前版本用到的功能收拢到独立文件，因而Python核心约600行。原始快照保留了多个实验分支、通用汇总及其他模型的辅助逻辑，部分函数与独立模块重复。

原快照中的相对目录、历史归档指纹和本地路径按原实现保留，适合核对代码来源。复现当前已选版本时使用README中的独立入口与上传数据。

| 独立文件 | 原实现来源 |
|---|---|
| `ncut_ot_e3/model.py` | `SpotGene_Motif_20261118/model.py` |
| `ncut_ot_e3/objectives.py` | `ST_Motif_NCut_Sinkhorn_20261119/objectives.py` |
| `ncut_ot_e3/spatial.py` | `SpotGene_Motif_20261118/motif.py` 的空间候选和距离核函数 |
| `ncut_ot_e3/initialization.py` | 原 `run.py` 中的 `initial_state` |
| `ncut_ot_e3/initialize_once.R` | 当前seeds1–3使用的同seed单次EEE脚本 |
| `ncut_ot_e3/train.py` | 当前 `study.py` 的200+100轮训练流程，改为可配置输入输出路径 |
| `ncut_ot_e3/data.py` | 原缓存读取、SVG选择与当前空间图构建路径 |
