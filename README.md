# Spectral Quant Project

光谱组分定量预测项目。当前实现了 `cnn1d`、`plsr`、`pcr`、`svr` 等模型的统一流程：

- 原始数据读取与按仪器拆分；
- interim（未预处理）与 processed（预处理后）两层数据；
- 统一模型训练 / 评估 / 推理；
- `cnn1d` 的训练 / 验证 / 早停 / 学习率调度；
- 官方测试集评估；
- 单条光谱推理；
- 指标、检查点和可视化输出。

> 模型通过 `-m` 指定，例如 `cnn1d`、`plsr`、`pcr`、`svr`；`unet1d`、`mamba1d` 仍是占位模型。

## 项目结构

```text
ir-quant/
├── src/
│   └── ir_quant/
│       ├── __init__.py
│       ├── main.py              # 统一训练入口
│       ├── test.py              # 统一评估入口
│       ├── infer.py             # 统一推理入口
│       ├── config/              # 路径、YAML 加载、配置校验
│       ├── data/
│       │   ├── readers/
│       │   ├── build.py
│       │   ├── dataset.py
│       │   ├── dataloader.py
│       │   ├── paths.py
│       │   ├── pipeline.py
│       │   ├── preprocess.py
│       │   ├── splits.py
│       │   └── transforms.py
│       ├── models/
│       │   ├── cnn1d.py         # cnn1d 模型
│       │   ├── plsr.py
│       │   ├── pcr.py
│       │   ├── svr.py
│       │   ├── registry.py      # 模型名 → 后端/checkpoint
│       │   ├── build_model.py
│       │   ├── backbone/
│       │   └── head/
│       ├── training/
│       │   ├── trainer.py       # 统一训练入口
│       │   ├── torch_trainer.py
│       │   ├── sklearn_trainer.py
│       │   ├── checkpoint.py
│       │   ├── logger.py
│       │   └── seed.py
│       ├── evaluation/
│       │   ├── evaluator.py     # 统一评估入口
│       │   ├── torch_evaluator.py
│       │   ├── sklearn_evaluator.py
│       │   ├── metrics.py
│       │   └── plots.py
│       ├── inference/
│       │   ├── predictor.py     # 统一推理入口
│       │   ├── torch_predictor.py
│       │   ├── sklearn_predictor.py
│       │   ├── spectrum_io.py
│       │   ├── true_values.py
│       │   └── report.py
│       ├── experiment/
│       ├── batch/
│       └── utils/
├── main.py / train.py / test.py / infer.py   # 薄入口，委托给 ir_quant
├── configs/
│   ├── base.yaml
│   ├── dataset/
│   ├── model/                   # cnn1d / plsr / pcr / svr
│   └── train/
│       ├── default.yaml
│       └── <dataset>.yaml
├── data/
│   ├── raw/
│   ├── interim/
│   │   └── _cross_instrument/
│   └── processed/
├── scripts/
│   ├── preprocess.py
│   ├── batch_runner.py
│   ├── smoke_dataloaders.py
│   ├── audit_cross_instrument.py
│   └── ablation.sh
├── tests/
├── docs/
│   ├── datasets.md
│   ├── cross_instrument.md
│   └── migration.md
├── outputs/
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```

## 环境

```bash
pip install -r requirements.txt
pip install -e .
```

开发测试环境：

```bash
pip install -r requirements-dev.txt
pip install -e .
```

`requirements.txt` 固定了当前开发环境的主要版本。CUDA 版 PyTorch 请按官方安装命令安装。

## 数据

数据分三层：

```text
data/raw/<object>/                 原始文件，只读
data/interim/<dataset_id>/         按仪器拆分，未做光谱预处理
data/processed/<dataset_id>/       划分 + SNV / SG / 标准化
```

- `raw` 保留原始文件名和说明文件，不做抽取、不改写；
- `interim` 保存 `X.npy / y.npy / meta.npy / split.json / dataset_config.yaml`，用于跨仪器研究；
- `processed` 保存 `X_train/val/test.npy`、`y_*.npy`、`preprocess_params.npy`、`meta.npy`、`split.json`、`dataset_config.yaml`。

完整数据集清单、仪器和划分见 [`docs/datasets.md`](docs/datasets.md)；跨仪器对齐规则见 [`docs/cross_instrument.md`](docs/cross_instrument.md)。

跨仪器对齐审计：

```bash
python scripts/audit_cross_instrument.py --write
```

会检查 sample ID、split 和 y 的一致性，并在 `data/interim/_cross_instrument/` 生成 manifest。

当前可用的数据集：

| dataset_id | 对象 | 仪器/条件 |
|---|---|---|
| `cgl` | CGL 蛋白混合体系 | 单一 NIR |
| `corn_m5` | 玉米 | m5 |
| `corn_mp5` | 玉米 | mp5 |
| `corn_mp6` | 玉米 | mp6 |
| `cereal_foss5000` | 谷物 | FOSS NIRSystem5000 |
| `cereal_foss6500` | 谷物（研磨样） | FOSS NIRSystem6500 |
| `marzipan_nirs1` | 杏仁蛋白软糖 | NIRS1 |
| `marzipan_nirs2` | 杏仁蛋白软糖 | NIRS2 |
| `marzipan_infraprover` | 杏仁蛋白软糖 | Infraprover |
| `marzipan_bomem` | 杏仁蛋白软糖 | Bomem |
| `marzipan_ia260` | 杏仁蛋白软糖 | IA260 |
| `mango` | 芒果 | 单一 NIR |
| `milk` | 牛奶 | 单一 NIR |

多仪器数据集按仪器拆成独立 `dataset_id`；单仪器数据集不加后缀。`marzipan_nit` 和 `marzipan_ir` 不进入 interim/processed，原始 `marzipanWEBdata.mat` 仍保留全部 setup。

## 1. 预处理

构建单个数据集（interim + processed）：

```bash
python scripts/preprocess.py -d cgl
```

只构建 interim（按仪器拆分、不做 SNV/SG/标准化）：

```bash
python scripts/preprocess.py -d corn_mp5 --stage interim
```

只构建 processed（读取已有 interim）：

```bash
python scripts/preprocess.py -d corn_mp5 --stage processed
```

自定义配置路径：

```bash
python scripts/preprocess.py --config path/to/custom.yaml
```

修改 `raw_path`、`split`、`instrument`、`file_list` 等 interim 相关配置后，请使用 `--stage all` 重建 interim；`--stage processed` 会校验这些字段与 interim 备份是否一致，不一致会直接报错。

当前所有数据集默认使用：

```text
snv -> sg_deriv -> standardize
```

- `snv`：逐条光谱做标准正态变量变换；
- `sg_deriv`：Savitzky–Golay 平滑 + 一阶导数；
- `standardize`：用训练集每一列的 mean/std 做 z-score，val/test 复用训练集统计量。

`MSC` 和 `minmax` 代码已实现但当前配置未使用。`y_*.npy` 保持原始量纲；训练时的 target normalization 只在 loss 内临时执行。

## 2. 训练

`main.py` 只负责训练；测试和推理分别使用 `test.py`、`infer.py`。

```bash
python main.py -m cnn1d -d cgl
```

模型 `-m` 和数据集 `-d` 都必须指定。`cnn1d` 默认使用 `cuda`；如果当前环境没有 CUDA，会直接报错。只有显式传 `--device auto` 才允许自动回退，或显式传 `--device cpu` 走 CPU。`plsr/pcr/svr` 使用 sklearn 后端，本身在 CPU 上计算。

每次训练自动创建：

```text
outputs/exp_<timestamp>_<model>_<dataset>/
├── checkpoints/
│   ├── best.pt / best.pkl
│   └── last.pt          # cnn1d
├── logs/train.log
├── figures/training_curves.png
├── base_config.yaml
├── dataset_config.yaml
├── model_config.yaml
└── train_config.yaml
```

训练配置位于 `configs/train/default.yaml`。每个数据集可以在 `configs/train/<dataset>.yaml` 中只写需要覆盖的字段：

```yaml
# configs/train/cgl.yaml
batch_size: 16
```

加载时先读取 `default.yaml`，再深合并该文件；没有对应数据集文件时自动回退到 `default.yaml`。实验目录会保存合并后的最终训练配置。

配置在加载时会校验必填字段、类型和取值范围，错误会在训练启动前直接报出。

批量训练使用 `scripts/batch_runner.py`：

```bash
python scripts/batch_runner.py -m cnn1d --stage train
```

模型 `-m` 必填；`cnn1d` 默认 `cuda`。默认对全部 13 个数据集训练，每个数据集的结果保存在同一个批次目录下，并记录到 `manifest.json`，方便后续统一测试和推理。

指定数据集：

```bash
python scripts/batch_runner.py -m cnn1d --stage train --datasets cgl corn_m5
```

### 其他模型：PLSR / PCR / SVR

这些模型和 `cnn1d` 使用同一个训练入口，只是 `-m` 不同：

```bash
python main.py -m plsr -d cgl
python main.py -m pcr  -d corn_mp5
python main.py -m svr  -d milk
```

`plsr/pcr/svr` 目前由 sklearn 实现，模型本身没有 GPU 后端；`--device` 只对 `cnn1d` 等 torch 模型生效。

配置位于 `configs/model/`：

```text
cnn1d.yaml
plsr.yaml
pcr.yaml
svr.yaml
```

实验目录统一为：

```text
outputs/exp_<timestamp>_plsr_cgl/
├── checkpoints/best.pkl
├── results/
├── dataset_config.yaml
├── model_config.yaml
└── train_config.yaml
```

训练完成后，测试和推理同样使用 `test.py` / `infer.py`：

```bash
python test.py -m plsr -d cgl
python infer.py -m plsr -d cgl
```

批量训练也不区分模型类型：

```bash
python scripts/batch_runner.py -m plsr --stage all --datasets cgl milk
```

## 3. 测试

默认自动使用该模型 + 数据集的最新实验：

```bash
python test.py -m cnn1d -d cgl
```

程序会打印实际使用的实验目录。需要固定某个旧实验时：

```bash
python test.py -m cnn1d -d cgl -e exp_20261210_225325_cnn1d_cgl_nir
```

`cnn1d` 默认使用 `cuda`；`plsr/pcr/svr` 使用 sklearn CPU 后端。仅在没有 GPU 的调试环境才需要显式加 `--device cpu`。

测试结果写入实验目录：

```text
outputs/exp_.../results/
├── y_true.npy
├── y_pred.npy
└── test_metrics.yaml
outputs/exp_.../figures/pred_vs_true.png
```

`test.py` 会自动加载 `checkpoints/best.pt`（`cnn1d`）或 `checkpoints/best.pkl`（`plsr/pcr/svr`）。

历史实验目录仍保留旧名（如 `outputs/exp_20261210_225325_cnn1d_cgl_nir`）；新实验会使用新的 `dataset_id`（如 `cgl`）。

## 4. 推理

```bash
python infer.py -m cnn1d -d cgl
```

默认自动使用该模型 + 数据集的最新实验，并自动使用：

```text
data/infer_samples/<dataset>.csv
data/infer_samples/<dataset>.npy
```

例如 `cgl` 会自动找 `data/infer_samples/cgl.csv`。如果光谱文件不在默认位置：

```bash
python infer.py -m cnn1d -d cgl -s path/to/spectrum.csv
```

需要固定某个旧实验时：

```bash
python infer.py -m cnn1d -d cgl -e exp_20261210_225325_cnn1d_cgl_nir
```

输入必须是**原始光谱**，`infer.py` 会复用训练时的预处理参数。

> 当前 `data/infer_samples/` 下的 4 条样本已逐条与 raw 数据比对：它们分别对应 cgl / corn_m5 / milk / cereal_foss5000 的 **test set**，不在 train/val 中。

默认会自动查找同目录下的真实值文件：

```text
<光谱文件同名>_true.json
<光谱文件同名>_true.npy
<光谱文件同名>_true.csv
```

找到后会打印“真实值 vs 预测值”的对比表，包含 `Error% = (Pred - True) / True * 100`；真实值为 0 时显示 `N/A`。也可以显式指定：

```bash
python infer.py -m cnn1d -d cgl -s path/to/spectrum.csv -t path/to/true.json
```

如果需要查看输入光谱本身的原始值，加 `--print-spectrum`。

支持：

- `.npy`：`(L,)`、`(1, L)`、`(L, 1)`；
- `.csv`：单行或单列光谱，可带表头；
- CSV 自动判断数字表头、字符串表头、无表头、索引列；
- 分号 / Tab 分隔。

如果表头判断有歧义，可显式指定：

```bash
python infer.py -m cnn1d -d cgl -s path/to/spectrum.csv --has-header
python infer.py -m cnn1d -d cgl -s path/to/spectrum.csv --no-header
```

> `--has-header` / `--has_header` 只表示“CSV 第一行是列名表头”，不指定时由读取器自动判断。它不是模型里的 regression head；模型 head 是 `RegressionHead`，与这个参数无关。

## 批量流水线（一个模型 × 多个数据集）

`scripts/batch_runner.py` 可以对任意模型执行批量任务，通过 `-m` 选择模型，不再区分流水线类型。

### 全部执行

```bash
python scripts/batch_runner.py -m cnn1d --stage all
```

模型 `-m` 必填；`cnn1d` 默认 `cuda` 且不会静默回退，`plsr/pcr/svr` 使用 sklearn CPU 后端。

默认数据集：

```text
cgl
corn_m5
corn_mp5
corn_mp6
cereal_foss5000
cereal_foss6500
marzipan_nirs1
marzipan_nirs2
marzipan_infraprover
marzipan_bomem
marzipan_ia260
mango
milk
```

指定数据集：

```bash
python scripts/batch_runner.py -m cnn1d --stage all --datasets cgl corn_m5
```

### 分阶段执行

```bash
python scripts/batch_runner.py -m cnn1d --stage preprocess --datasets cgl corn_m5
python scripts/batch_runner.py -m cnn1d --stage train
python scripts/batch_runner.py -m cnn1d --stage test
python scripts/batch_runner.py -m cnn1d --stage infer --spectrum_dir data/infer_samples
```

训练阶段会创建：

```text
outputs/batch_<timestamp>_<model>/
├── manifest.json
├── cgl/
├── corn_m5/
├── corn_mp5/
└── ...
```

`manifest.json` 记录每个数据集对应的实验目录和各阶段状态，后续 `test` / `infer` 会自动读取。

### 其他模型批量

```bash
python scripts/batch_runner.py -m plsr --stage all
python scripts/batch_runner.py -m pcr --stage train --datasets cgl milk
```

批次目录对所有模型一致：

```text
outputs/batch_<timestamp>_<model>/
├── manifest.json
├── cgl/
├── corn_m5/
└── ...
```

`manifest.json` 记录 `model` 名称和每个数据集的各阶段状态。`test` / `infer` 阶段同样适用于 PLSR/PCR/SVR。

### 批量推理文件

`--spectrum_dir` 下按数据集名放置光谱文件：

```text
data/infer_samples/
├── cgl.csv
├── corn_m5.csv
├── milk.csv
└── cereal_foss5000.csv
```

也可以显式指定：

```bash
python scripts/batch_runner.py -m cnn1d --stage infer --spectrum_files cgl=data/cgl.csv corn_m5=data/corn.csv
```

推理结果会保存到对应实验目录的 `results/infer_<dataset>.txt`，其中包含真实值、预测值和误差对比（如果存在 `<dataset>_true.json`）。

`--stage all` 如果没有提供光谱文件，会跳过推理阶段，但仍完成预处理、训练和测试。

## 测试

运行自动化测试：

```bash
python -m pytest -q tests
```

DataLoader 冒烟检查：

```bash
python scripts/smoke_dataloaders.py
```

## 当前 CGL 测试结果

历史实验 `outputs/exp_20261210_225325_cnn1d_cgl_nir`（旧数据集名 `cgl_nir`）使用 `cnn1d` + 官方 78 条 test：

| 指标 | 数值 |
|---|---:|
| RMSEP（pooled） | 2.5579 |
| RMSE（macro） | 2.1853 |
| MAE（macro） | 1.5684 |
| R²（macro） | 0.9777 |
| RPD（macro） | 8.9118 |

逐目标：

| 目标 | RMSEP | R² | RPD |
|---|---:|---:|---:|
| Casein | 3.2651 | 0.9721 | 6.0240 |
| Glucose | 3.6512 | 0.9521 | 4.5967 |
| Lactate | 1.4197 | 0.9946 | 13.6973 |
| Moisture | 0.4051 | 0.9921 | 11.3291 |

新管线使用 `cgl` 作为 dataset_id；划分集合与旧 `cgl_nir` 一致，只是索引按升序保存。PLSR 等不依赖 batch 顺序的模型结果与旧结果一致；`cnn1d` 因 DataLoader shuffle 与索引顺序相关，重新训练可能有小幅波动。

## 复现

- 所有随机过程使用训练配置（`default.yaml` 与数据集覆盖合并后）中的 `seed`；
- 每次实验备份完整配置到 `outputs/exp_.../`；
- interim 保存 `split.json`，processed 复用同一套索引；
- 预处理参数保存到 `data/processed/<name>/preprocess_params.npy`；
- 测试集只用于最终评估，不参与训练和早停。

## 说明

- `configs/model/unet1d.yaml`、`mamba1d.yaml` 目前为空；
- `src/ir_quant/models/backbone/unet1d.py`、`mamba1d.py`、`spectral_transformer.py` 目前为空；
- `scripts/ablation.sh` 仍为消融实验占位；
- `data/raw` 中的原始数据集来自公开光谱数据集，具体来源见 `docs/datasets.md`。
