# Spectral Quant Project

光谱组分定量预测项目。当前实现了 `cnn1d`、`transformer1d`、`plsr`、`pcr`、`svr` 等模型的统一流程：

- 原始数据读取与按仪器拆分；
- interim（未预处理）与 processed（预处理后）两层数据；
- 统一模型训练 / 评估 / 推理；
- `cnn1d` 的训练 / 验证 / 早停 / 学习率调度；
- `transformer1d` 的 patch embedding + TransformerEncoder 训练；
- 官方测试集评估；
- 单条光谱推理；
- 指标、检查点和可视化输出。

> 模型通过 `-m` 指定，例如 `cnn1d`、`transformer1d`、`plsr`、`pcr`、`svr`；`unet1d`、`mamba1d` 仍是占位模型。

## 项目结构

### 目录总览

```text
ir-quant/
├── src/ir_quant/              # 核心 Python 包
│   ├── config/                # 配置加载、路径、字段校验
│   ├── data/                  # 数据读取、划分、预处理、Dataset/DataLoader
│   ├── models/                # cnn1d / transformer1d / plsr / pcr / svr 及 backbone/head
│   ├── training/              # 统一训练入口 + torch/sklearn 训练实现
│   ├── evaluation/            # 统一评估入口 + 指标/绘图
│   ├── inference/             # 统一推理入口 + 光谱读取/报表
│   ├── experiment/            # 实验目录、配置备份、实验查找
│   ├── batch/                 # 批量流水线
│   ├── utils/                 # 设备解析 + 旧路径兼容
│   ├── main.py                # 统一训练 CLI
│   ├── test.py                # 统一评估 CLI
│   └── infer.py               # 统一推理 CLI
├── configs/                   # YAML 配置
│   ├── dataset/               # 13 个数据集配置
│   ├── model/                 # 模型超参
│   ├── train/                 # 训练超参（default + 数据集覆盖）
│   └── base.yaml              # 全局基础配置
├── data/                      # 数据目录
│   ├── raw/                   # 原始数据（本地，不提交）
│   ├── interim/               # 按仪器拆分后的中间数据（本地，不提交）
│   ├── processed/             # 划分+预处理后的数组（本地，不提交）
│   └── infer_samples/         # 4 个数据集的推理样例（提交）
├── scripts/                   # 预处理、批量、审计、冒烟脚本
├── tests/                     # pytest 测试
├── docs/                      # 数据集/跨仪器/迁移文档
├── outputs/                   # 实验输出（本地生成，不提交）
├── main.py                    # 根目录训练薄入口
├── train.py                   # 训练兼容入口
├── test.py                    # 根目录评估薄入口
├── infer.py                   # 根目录推理薄入口
├── pyproject.toml             # 包安装与 pytest 配置
├── requirements.txt           # 运行依赖
├── requirements-dev.txt       # 开发依赖
└── README.md                  # 本文件
```

> `data/raw/`、`data/interim/`、`data/processed/`、`outputs/` 已加入 `.gitignore`；仓库中只保留 `data/infer_samples/` 的少量推理样例。

### 根目录文件

| 文件 | 作用 |
|---|---|
| `.gitignore` | 忽略原始/中间/处理后数据、`outputs/`、缓存和虚拟环境。 |
| `README.md` | 项目说明、安装、数据、训练/测试/推理命令、目录结构和结果记录。 |
| `main.py` | 训练薄入口，把命令行参数交给 `src/ir_quant/main.py`。 |
| `train.py` | 兼容入口，导出 `TorchTrainer`、`DeepModelTrainer`、`Trainer`。 |
| `test.py` | 评估薄入口，把命令行参数交给 `src/ir_quant/test.py`。 |
| `infer.py` | 推理薄入口，把命令行参数交给 `src/ir_quant/infer.py`。 |
| `pyproject.toml` | setuptools 包配置、包发现路径和 pytest 的 `pythonpath=src`。 |
| `requirements.txt` | 运行依赖完整清单：Python 3.12 + CUDA 12.6 版 torch、numpy、pandas、scipy、scikit-learn、joblib、PyYAML、matplotlib、openpyxl 及其运行时依赖。 |
| `requirements-dev.txt` | 开发/测试依赖：pytest、pyflakes 及其运行时依赖。 |

### `configs/`

| 文件 | 作用 |
|---|---|
| `configs/base.yaml` | 全局基础配置；当前为空配置，作为 `dataset / model / train` 深度合并的起点。 |
| `configs/dataset/cgl.yaml` | CGL 蛋白混合体系：读取 `CGL_nir.mat`，官方 test + 随机 val。 |
| `configs/dataset/corn_m5.yaml` | 玉米 `corn.mat` 的 m5 仪器视图，随机 train/val/test。 |
| `configs/dataset/corn_mp5.yaml` | 玉米 `corn.mat` 的 mp5 仪器视图。 |
| `configs/dataset/corn_mp6.yaml` | 玉米 `corn.mat` 的 mp6 仪器视图。 |
| `configs/dataset/cereal_foss5000.yaml` | 谷物 FOSS5000 的 3 个 CSV 文件列表；分层 test + 随机 val。 |
| `configs/dataset/cereal_foss6500.yaml` | 谷物 FOSS6500 的 3 个 CSV 文件列表；随机 test/val。 |
| `configs/dataset/marzipan_nirs1.yaml` | 杏仁蛋白软糖 `marzipanWEBdata.mat` 的 NIRS1 视图。 |
| `configs/dataset/marzipan_nirs2.yaml` | 杏仁蛋白软糖的 NIRS2 视图。 |
| `configs/dataset/marzipan_infraprover.yaml` | 杏仁蛋白软糖的 Infraprover 视图。 |
| `configs/dataset/marzipan_bomem.yaml` | 杏仁蛋白软糖的 Bomem 视图。 |
| `configs/dataset/marzipan_ia260.yaml` | 杏仁蛋白软糖的 IA260 视图（样本较少）。 |
| `configs/dataset/mango.yaml` | 芒果 CSV；使用官方 `Cal / Tuning / Val Ext` 三段。 |
| `configs/dataset/milk.yaml` | 牛奶 CSV；按 `Cow_ID` 分组划分，避免同一头牛跨 train/test。 |
| `configs/model/cnn1d.yaml` | `cnn1d` 超参：通道数、层数、卷积核、dropout、head dropout。 |
| `configs/model/transformer1d.yaml` | `transformer1d` 超参：patch 大小、d_model、注意力头数、层数、FFN 维度、dropout。 |
| `configs/model/plsr.yaml` | PLSR 潜变量数和是否在模型内部做 scale。 |
| `configs/model/pcr.yaml` | PCR 的 PCA 主成分数。 |
| `configs/model/svr.yaml` | SVR 的 kernel、C、gamma、epsilon。 |
| `configs/model/unet1d.yaml` | `unet1d` 占位配置，backbone 尚未实现。 |
| `configs/model/mamba1d.yaml` | `mamba1d` 占位配置，backbone 尚未实现。 |
| `configs/train/default.yaml` | 通用训练超参：batch、epoch、seed、loss、优化器、学习率、调度器、早停、target normalization。 |
| `configs/train/cgl.yaml` | CGL 数据集覆盖：`batch_size: 16`。 |
| `configs/train/corn_m5.yaml` | corn m5 数据集覆盖：`batch_size: 8`。 |
| `configs/train/corn_mp5.yaml` | corn mp5 数据集覆盖：`batch_size: 8`。 |
| `configs/train/corn_mp6.yaml` | corn mp6 数据集覆盖：`batch_size: 8`。 |
| `configs/train/cereal_foss5000.yaml` | cereal FOSS5000 数据集覆盖：`batch_size: 64`。 |
| `configs/train/cereal_foss6500.yaml` | cereal FOSS6500 数据集覆盖：`batch_size: 8`。 |
| `configs/train/marzipan_nirs1.yaml` | marzipan NIRS1 数据集覆盖：`batch_size: 8`。 |
| `configs/train/marzipan_nirs2.yaml` | marzipan NIRS2 数据集覆盖：`batch_size: 8`。 |
| `configs/train/marzipan_infraprover.yaml` | marzipan Infraprover 数据集覆盖：`batch_size: 8`。 |
| `configs/train/marzipan_bomem.yaml` | marzipan Bomem 数据集覆盖：`batch_size: 8`。 |
| `configs/train/marzipan_ia260.yaml` | marzipan IA260 数据集覆盖：`batch_size: 8`。 |
| `configs/train/mango.yaml` | mango 数据集覆盖：`batch_size: 64`。 |
| `configs/train/milk.yaml` | milk 数据集覆盖：`batch_size: 64`。 |

### `data/`

| 路径/文件 | 作用 |
|---|---|
| `data/raw/` | 原始数据，只读；本地保留，不提交。 |
| `data/interim/` | 按仪器拆分后的未预处理数据，以及 `split.json`、`meta.npy`、`dataset_config.yaml`；不提交。 |
| `data/processed/` | 应用 split 和预处理后的 `X_train/val/test.npy`、`y_*.npy`、`preprocess_params.npy` 等；不提交。 |
| `data/infer_samples/cgl.csv` / `cgl.npy` / `cgl_true.json` | CGL 推理样例的 CSV、NumPy 数组和真实值。 |
| `data/infer_samples/corn_m5.csv` / `corn_m5.npy` / `corn_m5_true.json` | 玉米 m5 推理样例及真实值。 |
| `data/infer_samples/milk.csv` / `milk.npy` / `milk_true.json` | 牛奶推理样例及真实值。 |
| `data/infer_samples/cereal_foss5000.csv` / `cereal_foss5000.npy` / `cereal_foss5000_true.json` | 谷物 FOSS5000 推理样例及真实值。 |

### `docs/`

| 文件 | 作用 |
|---|---|
| `docs/datasets.md` | 数据集清单、来源、仪器和划分说明。 |
| `docs/cross_instrument.md` | 同一对象多仪器数据的对齐规则和样本 ID 约定。 |
| `docs/migration.md` | 数据集 ID、模型命名、代码布局和旧实验的迁移记录。 |

### `scripts/`

| 文件 | 作用 |
|---|---|
| `scripts/preprocess.py` | 预处理 CLI 薄入口，委托 `ir_quant.data.preprocess`。 |
| `scripts/batch_runner.py` | 一个模型 × 多个数据集的批量预处理/训练/测试/推理入口。 |
| `scripts/audit_cross_instrument.py` | 审计 interim 数据中跨仪器样本 ID、split、标签是否一致，可写 manifest。 |
| `scripts/smoke_dataloaders.py` | DataLoader 冒烟检查：打印各 split 样本数、batch 形状和数值范围。 |
| `scripts/ablation.sh` | 消融实验脚本占位，目前为空。 |

### `src/ir_quant/` 顶层

| 文件 | 作用 |
|---|---|
| `src/ir_quant/__init__.py` | 包版本号。 |
| `src/ir_quant/main.py` | 统一训练 CLI：加载配置、创建实验目录、按后端构建设备/模型并训练。 |
| `src/ir_quant/test.py` | 统一评估 CLI：按 `-m` + `-d` 查找实验并调用 evaluator。 |
| `src/ir_quant/infer.py` | 统一推理 CLI：查找实验和默认光谱文件，调用 predictor。 |

### `src/ir_quant/config/`

| 文件 | 作用 |
|---|---|
| `config/__init__.py` | 统一导出配置加载、路径常量和配置校验函数。 |
| `config/loader.py` | `load_yaml`、`deep_merge`、`load_train_config`、`load_training_config`。 |
| `config/paths.py` | `PROJECT_ROOT`、`CONFIGS_DIR`、raw/interim/processed/outputs 路径及路径解析。 |
| `config/schema.py` | 校验 dataset/model/train 配置的必填字段、类型和取值范围。 |

### `src/ir_quant/data/`

| 文件 | 作用 |
|---|---|
| `data/__init__.py` | 导出数据构建、`SpectralDataset` 和 `get_dataloaders`。 |
| `data/build.py` | 从 raw 构建 interim 和 processed 数据，保存 split、meta 和配置备份。 |
| `data/dataset.py` | `SpectralDataset`：读取 processed 的 npy，输出 `[1, 波长数]` 光谱和标签。 |
| `data/dataloader.py` | 根据 dataset/train 配置构建 train/val/test DataLoader。 |
| `data/paths.py` | 兼容入口，转发 `config.paths` 的路径常量，避免旧代码失效。 |
| `data/pipeline.py` | 预处理流水线：训练集拟合 SNV/SG/标准化参数，val/test 复用。 |
| `data/preprocess.py` | 预处理 CLI 主逻辑，支持 `-d` 和 `--stage interim/processed/all`。 |
| `data/splits.py` | official、random、group、stratified、official_three_way 划分及索引映射。 |
| `data/transforms.py` | SNV、MSC、Savitzky–Golay、standardize、minmax 和单条推理预处理。 |

### `src/ir_quant/data/readers/`

| 文件 | 作用 |
|---|---|
| `readers/__init__.py` | 导出各数据集读取器。 |
| `readers/cereal.py` | 读取并合并谷物 FOSS 的多个 CSV 文件。 |
| `readers/cgl.py` | 读取 CGL 的 `CGL_nir.mat`，拆出 cal/test 和元数据。 |
| `readers/corn.py` | 读取 `corn.mat`，按 `m5/mp5/mp6` 选择仪器光谱。 |
| `readers/mango.py` | 读取芒果 CSV，保留官方 split 标签和样本元数据。 |
| `readers/marzipan.py` | 读取 `marzipanWEBdata.mat` 的多个仪器 setup。 |
| `readers/matlab.py` | MATLAB 结构解析工具和 `MatlabReadError`。 |
| `readers/milk.py` | 读取牛奶 CSV，返回光谱、标签和 `Cow_ID` 分组信息。 |

### `src/ir_quant/models/`

| 文件 | 作用 |
|---|---|
| `models/__init__.py` | 导出 `build_model`、registry 和 `ModelSpec`。 |
| `models/build_model.py` | 按 `model.name` 统一构建模型。 |
| `models/cnn1d.py` | 组装 `CNN1DBackbone` 和 `RegressionHead`。 |
| `models/transformer1d.py` | 组装 `Transformer1DBackbone` 和 `RegressionHead`。 |
| `models/plsr.py` | PLSR 的 sklearn 包装器（CPU）。 |
| `models/pcr.py` | PCR 的 sklearn 包装器：PCA + 线性回归（CPU）。 |
| `models/svr.py` | 多输出 SVR 的 sklearn 包装器（CPU）。 |
| `models/model_io.py` | sklearn 模型的 joblib 保存/加载。 |
| `models/registry.py` | 模型名到 backend、构建函数和 checkpoint 文件名的映射。 |

### `src/ir_quant/models/backbone/` 与 `head/`

| 文件 | 作用 |
|---|---|
| `backbone/__init__.py` | 导出 `CNN1DBackbone` 和 `Transformer1DBackbone`。 |
| `backbone/cnn1d.py` | 1D 卷积 + BatchNorm + ReLU + MaxPool + Dropout 主干。 |
| `backbone/transformer1d.py` | patch embedding + 正弦位置编码 + TransformerEncoder 主干。 |
| `backbone/unet1d.py` | `unet1d` 占位文件，尚未实现。 |
| `backbone/mamba1d.py` | `mamba1d` 占位文件，尚未实现。 |
| `head/__init__.py` | 导出 `RegressionHead`。 |
| `head/regression_head.py` | 全局平均池化 + Dropout + Linear 回归头。 |

### `src/ir_quant/training/`

| 文件 | 作用 |
|---|---|
| `training/__init__.py` | 导出 trainer、checkpoint、logger、seed。 |
| `training/trainer.py` | 按模型 backend 分派 torch/sklearn 训练。 |
| `training/torch_trainer.py` | torch 训练循环、验证、早停、学习率调度、checkpoint 和曲线。 |
| `training/sklearn_trainer.py` | sklearn CPU 训练：`fit` 后保存 `best.pkl`。 |
| `training/checkpoint.py` | torch checkpoint 的保存/加载。 |
| `training/logger.py` | 训练日志：控制台 + 文件。 |
| `training/seed.py` | Python/NumPy/PyTorch 随机种子和 cuDNN 确定性设置。 |

### `src/ir_quant/evaluation/`

| 文件 | 作用 |
|---|---|
| `evaluation/__init__.py` | 导出指标和绘图函数。 |
| `evaluation/evaluator.py` | 按实验的 `model_config.yaml` 分派 torch/sklearn evaluator。 |
| `evaluation/torch_evaluator.py` | torch 模型测试评估；兼容 `DeepModelEvaluator`/`Tester`。 |
| `evaluation/sklearn_evaluator.py` | sklearn 模型测试评估。 |
| `evaluation/metrics.py` | RMSEP、RMSE、MAE、R²、RPD，以及 pooled/macro/per-target 计算。 |
| `evaluation/plots.py` | 训练曲线、预测-真实散点和光谱图。 |

### `src/ir_quant/inference/`

| 文件 | 作用 |
|---|---|
| `inference/__init__.py` | 导出 `build_predictor`、torch/sklearn predictor 和兼容别名。 |
| `inference/predictor.py` | 按实验模型配置分派 torch/sklearn 推理实现。 |
| `inference/torch_predictor.py` | torch 模型单条光谱推理；兼容 `SpectrumPredictor`/`SpectralInferencer`。 |
| `inference/sklearn_predictor.py` | sklearn 模型单条光谱推理。 |
| `inference/spectrum_io.py` | 读取 `.csv`/`.npy` 光谱，处理分隔符、表头、索引列和形状。 |
| `inference/true_values.py` | 查找/读取 `<光谱名>_true.json/.npy/.csv` 真实值。 |
| `inference/report.py` | 终端预测表、真实值对比和中文宽度对齐。 |

### `src/ir_quant/experiment/`

| 文件 | 作用 |
|---|---|
| `experiment/__init__.py` | 导出实验目录、查找和报告函数。 |
| `experiment/workspace.py` | 创建实验目录、备份配置、保存 YAML。 |
| `experiment/finder.py` | 按 model + dataset 查找最新或指定实验，兼容 `best.pt`/`best.pkl`。 |
| `experiment/report.py` | 保存 `y_true.npy`、`y_pred.npy`、`test_metrics.yaml` 并画散点图。 |

### `src/ir_quant/batch/`

| 文件 | 作用 |
|---|---|
| `batch/__init__.py` | 导出 `run_batch`。 |
| `batch/commands.py` | 拼接并执行 preprocess/main/test/infer 子进程，检查 checkpoint 和推理光谱。 |
| `batch/manifest.py` | `manifest.json` 读写、批次目录创建/查找和汇总打印。 |
| `batch/runner.py` | 批量流水线状态机：按 backend 解析设备并更新各数据集阶段状态。 |

### `src/ir_quant/utils/`

| 文件 | 作用 |
|---|---|
| `utils/__init__.py` | 兼容入口，导出评估指标。 |
| `utils/device.py` | `resolve_device`：CUDA 强制检查、`auto` 回退、`cpu` 显式选择。 |
| `utils/checkpoint.py` | 兼容入口，转发 `training.checkpoint`。 |
| `utils/logger.py` | 兼容入口，转发 `training.logger`。 |
| `utils/metrics.py` | 兼容入口，转发 `evaluation.metrics`。 |
| `utils/seed.py` | 兼容入口，转发 `training.seed`。 |
| `utils/visualization.py` | 兼容入口，转发 `evaluation.plots`。 |

### `tests/`

| 文件 | 作用 |
|---|---|
| `tests/test_batch.py` | manifest、光谱文件映射和批量 runner 状态记录。 |
| `tests/test_config.py` | YAML 读取、深度合并、训练配置覆盖和数据路径解析。 |
| `tests/test_cross_instrument.py` | 跨仪器样本 ID、split 和光谱块一致性。 |
| `tests/test_dataloaders.py` | DataLoader 的 `drop_last`、一维标签、缺失目录和空配置。 |
| `tests/test_device.py` | `resolve_device` 的 cpu/cuda/auto 和非法设备行为。 |
| `tests/test_end_to_end.py` | 合成牛奶数据走完 preprocess → train → test → infer。 |
| `tests/test_experiment.py` | 实验目录创建、配置备份、预测结果和绘图保存。 |
| `tests/test_experiment_finder.py` | 最新实验查找、路径解析、`best.pt`/`best.pkl` 和 model/dataset 匹配。 |
| `tests/test_inference_io.py` | CSV/NPY 光谱读取、真实值读取、预处理校验和对比表输出。 |
| `tests/test_metrics.py` | RMSEP/RMSE/MAE/R²/RPD 和 accumulator 一致性。 |
| `tests/test_models.py` | `transformer1d` 前向、PLSR/PCR/SVR 构建、预测和未知模型报错。 |
| `tests/test_new_datasets.py` | corn/marzipan/mango/cereal 新数据集读取和 split。 |
| `tests/test_preprocess.py` | SNV/标准化/minmax/SG、split 无泄漏和单条推理预处理。 |
| `tests/test_readers_matlab.py` | MATLAB 结构解包、类型校验、meta/axis 提取。 |
| `tests/test_schema.py` | dataset/model/train 配置字段和取值范围校验。 |
| `tests/test_trainer_helpers.py` | trainer 指标 key、早停状态和 evaluator 指标拆分。 |

## 环境

当前开发/验证环境：

| 项目 | 版本 |
|---|---|
| Python | 3.12.7 |
| 系统 | Windows 11 x64 |
| GPU | NVIDIA GeForce RTX 4070 |
| CUDA | 12.6（PyTorch 自带 CUDA 运行时） |
| PyTorch | 2.7.1+cu126 |

`requirements.txt` 已固定全部运行时依赖及其版本，并包含 CUDA 12.6 版 PyTorch 的官方 index。`requirements-dev.txt` 在此基础上增加 pytest 和 pyflakes。

### 新建 conda 环境（推荐）

```bash
conda create -n ir-quant python=3.12.7 -y
conda activate ir-quant
conda env config vars set PYTHONNOUSERSITE=1
conda activate ir-quant
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

> Windows 上 conda 环境默认可能把用户级 `%APPDATA%\Python\Python312\site-packages` 加进 `sys.path`，导致 base 环境里的 `openai`、`selenium` 等包泄漏进来，`pip check` 报一堆“缺少依赖”。设置 `PYTHONNOUSERSITE=1` 可以隔离用户级包；如果已经装过，重新激活环境后再执行一次安装即可。

### 或使用 venv

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

开发测试环境：

```bash
pip install -r requirements-dev.txt
pip install -e .
```

> `requirements.txt` 会从 `https://download.pytorch.org/whl/cu126` 下载 `torch==2.7.1+cu126`（约 2.7 GB）。如果使用其他 CUDA 版本，需要同时替换文件顶部的 cu126 index 和 torch 版本。PLSR/PCR/SVR 是 sklearn CPU 实现，不需要 CUDA。

国内网络下载慢时，可以显式使用清华镜像（`requirements.txt` 里的 PyTorch extra index 仍然有效）：

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

安装后自检：

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m pip check
python -m pytest -q tests
```

预期输出中 `torch.cuda.is_available()` 为 `True`，`pip check` 无冲突。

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

### Transformer1D

`transformer1d` 和 `cnn1d` 使用同一个训练入口：

```bash
python main.py -m transformer1d -d cgl
python test.py -m transformer1d -d cgl
python infer.py -m transformer1d -d cgl
```

输入仍然是 `[batch, 1, 波长数]`。模型先用 `patch_size` 做一维 patch embedding，再经过正弦位置编码和 TransformerEncoder，最后复用回归头输出各组分。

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
transformer1d.yaml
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
- `src/ir_quant/models/backbone/unet1d.py`、`mamba1d.py` 目前为空；
- `scripts/ablation.sh` 仍为消融实验占位；
- `data/raw` 中的原始数据集来自公开光谱数据集，具体来源见 `docs/datasets.md`。
