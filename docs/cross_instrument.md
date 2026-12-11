# 跨仪器对齐说明

项目把“哪些数据集可以跨仪器配对”显式记录在：

```text
data/interim/_cross_instrument/<object>.json
```

这些 manifest 由脚本生成：

```bash
python scripts/audit_cross_instrument.py --write
```

## 样本 ID 状态

| 状态 | 含义 |
|---|---|
| `shared` | sample ID 可与其他仪器数据集对齐 |
| `disjoint` | sample ID 有效，但与其他仪器数据集没有交集 |
| `unmapped` | 源数据没有可靠的 sample ID，不能直接配对 |
| `single` | 该对象只有一套仪器/测量模式 |

## 当前分组

### corn

```text
corn_m5 / corn_mp5 / corn_mp6
```

- 同一批 80 个玉米样品；
- sample ID、train/val/test split、y 完全一致；
- 可以直接做跨仪器配对。

### marzipan

```text
marzipan_nirs1
marzipan_nirs2
marzipan_infraprover
marzipan_bomem
marzipan_ia260   # unmapped
```

- NIRS1/NIRS2/Infraprover/Bomem 是同一批 32 个样品，split 和 y 一致；
- `marzipan_ia260` 只有 15 个样本，原 MAT 没有独立 sample ID，标记为 `unmapped`；
- 跨仪器实验默认只使用前 4 个 setup；IA260 需要先拿到样本 ID 映射。

### cereal

```text
cereal_foss5000
cereal_foss6500
```

- FOSS 5000 与 FOSS 6500 的 sample ID **0 交集**；
- 它们是不同样本集，不是同一样品的配对测量；
- 只能作为 external validation / domain shift 使用，不能按 sample ID 配对。

### milk

```text
milk
```

- 单仪器；
- `table.csv` 有 4 个光谱块：`Trans_Dark / Trans_White / Trans_Sample / Trans_Tot`；
- 当前只用 `Trans_Tot`；
- manifest 记录 `spectral_blocks` 和 `active_spectral_block`；
- 如以后要做跨模式研究，可新增 `milk_trans_sample`，共享同一行 sample ID/Cow_ID。

### cgl / mango

单仪器/单来源，manifest 只记录 `single_instrument`。

## 使用规则

1. **只有 `paired: true` 且 `split_consistency: identical` 的分组**才能做严格的跨仪器对照；
2. `partially_paired` 只能使用 `shared` 的子集，`unmapped` 数据集必须排除；
3. `disjoint_sample_sets` 只能做外部验证/迁移，不要按行号强行配对；
4. 新增仪器或新数据集后，先运行 `python scripts/audit_cross_instrument.py`，确认 manifest 再开始实验。
