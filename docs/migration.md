# 数据集命名迁移记录

本次迁移把数据集 ID 统一为“对象名 + 仪器名（仅多仪器时）”，并新增 `data/interim` 层。

## 旧 ID → 新 ID

| 旧 ID | 新 ID | 说明 |
|---|---|---|
| `cgl_nir` | `cgl` | 去掉不可读缩写和冗余 `_nir` |
| `corn_m5` | `corn_m5` | 保留；新增 `corn_mp5`、`corn_mp6` |
| `milk` | `milk` | 保留；原始文件移动到 `data/raw/milk/table.csv` |
| `sensAIfood_5000` | `cereal_foss5000` | 用对象 + 仪器命名；新增 `cereal_foss6500` |
| — | `marzipan_nirs1` | NIR setup |
| — | `marzipan_nirs2` | NIR setup |
| — | `marzipan_infraprover` | NIR setup |
| — | `marzipan_bomem` | NIR setup |
| — | `marzipan_ia260` | NIR setup（仅 15 样本） |
| — | `mango` | 芒果果实；不再使用 `mango_dm` |

## 原始数据路径

| 旧路径 | 新路径 |
|---|---|
| `data/raw/CGL_NIR/CGL_nir.mat` | `data/raw/cgl/CGL_nir.mat` |
| `data/raw/Corn/corn.mat` | `data/raw/corn/corn.mat` |
| `data/raw/table.csv` | `data/raw/milk/table.csv` |
| `data/raw/sensAIfood_UnivCordoba/*.csv` | `data/raw/cereal/foss5000/` 或 `data/raw/cereal/foss6500/` |
| — | `data/raw/marzipan/marzipanWEBdata.mat` |
| — | `data/raw/mango/NAnderson2020MendeleyMangoNIRData.csv` |

## 代码布局

代码已迁移到 `src/ir_quant/`：

- `src/ir_quant/config/`、`src/ir_quant/data/`、`src/ir_quant/models/` 等；
- `data/` 只保留 `raw/`、`interim/`、`processed/`；
- 根目录 `main.py / train.py / test.py / infer.py` 是薄入口；
- 预处理入口改为 `scripts/preprocess.py`。

## 模型命名

所有模型统一放在 `models/`，通过 `-m` 指定：

- `cnn1d`
- `transformer1d`
- `plsr`
- `pcr`
- `svr`

一维模型统一采用 `<name>1d` 命名，后续占位模型是 `unet1d`、`mamba1d`，不再使用 `1d<name>`。

`cnn1d`、`transformer1d` 默认使用 CUDA；`plsr/pcr/svr` 使用 sklearn CPU 后端。

例如：`python main.py -m plsr -d cgl`。

## 数据层

- `data/raw/<object>/`：原始文件，只读；
- `data/interim/<dataset_id>/`：按仪器拆分，保存 `X.npy / y.npy / meta.npy / split.json / dataset_config.yaml`；
- `data/processed/<dataset_id>/`：应用 split 并执行 SNV / SG / 标准化，保存 `X_train/val/test.npy`、`y_*.npy`、`preprocess_params.npy`、`meta.npy`、`split.json`、`dataset_config.yaml`。

## 历史 experiment

`outputs/exp_*` 目录名保留旧名，但其中的 `dataset_config.yaml` 已改为指向新 dataset_id 和新 raw 路径。旧 PLSR/PCR/SVR 实验已补充 `model_config.yaml`，并将 `best.pkl` 重新保存为 `ir_quant.models.*` 模块路径，因此旧实验仍可用：

```bash
python test.py -m plsr -d cgl
python infer.py -m plsr -d cgl
```

## 重新构建

```bash
python scripts/preprocess.py -d cgl
```

或批量：

```bash
python scripts/batch_runner.py -m cnn1d --stage preprocess
```

## 注意：milk 的旧结果

迁移审计时修正了 `val_type=group` 的索引映射 bug（相对索引没有映射回原始样本索引，导致 milk 的 train/val 与 test 重叠）。`data/interim/milk` 和 `data/processed/milk` 已用修复后的代码重建；旧 `outputs/exp_*_plsr_milk` 是基于有泄漏的 split 训练的，不能作为新 split 的结果使用，需要重跑。
