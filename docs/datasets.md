# 数据集目录

项目统一使用三层数据目录：

- `data/raw/<object>/`：原始文件，只读，不做任何光谱处理；
- `data/interim/<dataset_id>/`：按仪器/条件拆分后、未做光谱预处理的数据；
- `data/processed/<dataset_id>/`：应用 train/val/test 划分并执行 SNV / SG / 标准化后的数据。

## 数据集清单

| dataset_id | 对象 | 仪器/条件 | 原始文件 | 样本数 | 光谱长度 | 目标 | 划分 |
|---|---|---|---|---:|---:|---|---|
| `cgl` | CGL 蛋白混合体系 | 单一 NIR | `data/raw/cgl/CGL_nir.mat` | 231 | 117 | Casein / Glucose / Lactate / Moisture | 官方 153 校正（130/23）+ 78 测试 |
| `corn_m5` | 玉米籽粒 | m5 | `data/raw/corn/corn.mat` | 80 | 700 | Moisture / Oil / Protein / Starch | random 54/10/16 |
| `corn_mp5` | 玉米籽粒 | mp5 | `data/raw/corn/corn.mat` | 80 | 700 | Moisture / Oil / Protein / Starch | random 54/10/16 |
| `corn_mp6` | 玉米籽粒 | mp6 | `data/raw/corn/corn.mat` | 80 | 700 | Moisture / Oil / Protein / Starch | random 54/10/16 |
| `cereal_foss5000` | 谷物籽粒 | FOSS NIRSystem5000 | `data/raw/cereal/foss5000/*.csv` | 468 | 700 | Moisture / Protein | stratified 317/57/94 |
| `cereal_foss6500` | 谷物籽粒（研磨样） | FOSS NIRSystem6500 | `data/raw/cereal/foss6500/*.csv` | 21 | 1050 | Moisture / Protein | random 12/4/5 |
| `marzipan_nirs1` | 杏仁蛋白软糖 | NIRS1 | `data/raw/marzipan/marzipanWEBdata.mat` | 32 | 1000 | Sugar / Moisture | random 20/5/7 |
| `marzipan_nirs2` | 杏仁蛋白软糖 | NIRS2 | `data/raw/marzipan/marzipanWEBdata.mat` | 32 | 600 | Sugar / Moisture | random 20/5/7 |
| `marzipan_infraprover` | 杏仁蛋白软糖 | Infraprover | `data/raw/marzipan/marzipanWEBdata.mat` | 32 | 406 | Sugar / Moisture | random 20/5/7 |
| `marzipan_bomem` | 杏仁蛋白软糖 | Bomem | `data/raw/marzipan/marzipanWEBdata.mat` | 32 | 664 | Sugar / Moisture | random 20/5/7 |
| `marzipan_ia260` | 杏仁蛋白软糖 | IA260 | `data/raw/marzipan/marzipanWEBdata.mat` | 15 | 19 | Sugar / Moisture | random 9/3/3 |
| `mango` | 芒果果实 | 单一 NIR | `data/raw/mango/NAnderson2020MendeleyMangoNIRData.csv` | 11691 | 306 | DM | 官方 Cal/Tuning/Val Ext 7413/2830/1448 |
| `milk` | 牛奶 | 单一 NIR | `data/raw/milk/table.csv` | 1224 | 256 | Fat / Prot / Lact / SCC / Urea / Milk_yield | group 864/106/254 |

## 说明

- `cgl`、`mango`、`milk` 都只有一台仪器/一个来源，因此不加仪器后缀。
- `corn_*`、`cereal_*`、`marzipan_*` 是多仪器数据集，每个仪器一个 `dataset_id`。
- `marzipan_nit` 和 `marzipan_ir` 不进入 interim/processed；原始 `marzipanWEBdata.mat` 仍保留全部 setup。
- `cereal_foss6500` 只有 21 个样本，`marzipan_ia260` 只有 15 个样本，划分结果波动会较大，适合作为跨仪器/小样本实验，不建议单独作为主基准。
- `mango` 的官方 `Set` 为 Cal / Tuning / Val Ext，且 `Pop` 在三组间不重叠；代码使用 `official_three_way` 直接按 `Set` 划分。
- `milk` 的 `table.csv` 包含 `Trans_Dark / Trans_White / Trans_Sample / Trans_Tot` 四个光谱块；当前配置使用 `Trans_Tot`，波长轴为通道号 1–256。
- `cereal_foss5000` 与 `cereal_foss6500` 的 sample ID 完全不重叠（468 vs 21，0 个交集），它们是不同样本集，不是同一样品的配对测量；跨仪器迁移要按“不同样本集”处理。
- `marzipan_ia260` 的 15 个样本在原 MAT 中没有独立 sample ID；interim 里使用 0–14 行号，不能直接和 NIRS1/NIRS2 等 32 个 sample ID 对齐。
- `mango` 光谱在 285–330 nm 和 1152–1200 nm 有全零列（共 25 列）；当前按原样保留，预处理后这些列仍为 0。

## 已排除的数据集

| 数据集 | 原因 |
|---|---|
| 小麦 `NITSingleSeed.mat` | 不再使用 |
| API 颗粒 `Granules_NIR_data_*` | 不再使用 |
| `marzipan_nit` / `marzipan_ir` | 按当前 NIR 范围排除；原始数据仍在 marzipan 源文件中 |
