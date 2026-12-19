# Lesson 06 Task 03｜Raw + STFT 配对 Dataset 与 DataLoader 验收

**DATASET_LOADER_PASS** · 三个集合首轮共 **10,299 个窗口、163 批**。逐行核对未发现错配、遗漏或重复。另对 384 个窗口直接随机访问；重建训练加载器后，全部 6,037 个索引、ID 和批次边界均一致。

本阶段只读取数据和验证批次，未构造或训练网络，未运行七组融合实验。测试集仅用于数据合同检查，不产生模型指标。

## 1. Dataset 设计

输入为 `data/processed/day01_data_20261026_run02_stft_v1/`。前置 `build.py --version v1 --verify` 已返回 `VERIFY_PASS`。见 [Task 02 构建报告](lesson06_stft_build_report.md) 与 [数据协议](../docs/data_protocol.md)。

原 CNN、GRU 基线使用单视图 `TensorDataset`，Transformer 复用 GRU 加载器。原接口没有 STFT 和完整身份，且 CNN 入口会转置 Raw。新增 [PairedHARDataset](../src/har_lab/paired_data.py) 按 split 一次载入对应 NPZ，`allow_pickle=False`，关闭文件后在内存按同一个 `i` 返回两路及元数据。不重新计算 STFT、不重新标准化、不重划分、不转置。直接索引返回的张量是内存视图，调用方如需原地增强应先复制。

| 字段 | 单样本 | 批次 | 来源 |
|---|---|---|---|
| `raw` | float32 `[128,9]` | `[B,128,9]` | 缓存 `raw[i]`，时间在前 |
| `stft` | float32 `[9,17,17]` | `[B,9,17,17]` | 缓存 `stft[i]`，通道、频率、帧 |
| `original_label` / `target` | 各为 int64 标量 | 各 `[B]` | `y[i]` 与项目映射结果 |
| `sample_id` | str | 长度 B 的字符串列表 | v1 存储的真实 ID |
| `subject_id` / `official_row_1based` / `split_index_0based` | 各为 int64 标量 | 各 `[B]` | 同一行，保留原基数 |

## 2. DataLoader 设计

`make_loader(split, *, seed=42, data_dir=DATA_DIR)` 每次创建独立的 CPU `torch.Generator`，沿用 GRU 基线的采样方式。三组均 `batch_size=64`、`drop_last=False`、`num_workers=0`，采用 PyTorch 默认字典拼批。仅训练组 `shuffle=True`。

在项目根目录、`src` 已加入模块搜索路径时：

```python
from har_lab.paired_data import make_loader
train = make_loader("train")
validation = make_loader("validation")
test = make_loader("test")
batch = next(iter(validation))
```

## 3. 实测批次与张量维度

| 集合 | 窗口 | 批数 | 普通批 Raw / STFT / target | 尾批 Raw / STFT / target |
|---|---:|---:|---|---|
| train | 6,037 | 95 | `[64,128,9]` / `[64,9,17,17]` / `[64]` | `[21,128,9]` / `[21,9,17,17]` / `[21]` |
| validation | 1,315 | 21 | `[64,128,9]` / `[64,9,17,17]` / `[64]` | `[35,128,9]` / `[35,9,17,17]` / `[35]` |
| test | 2,947 | 47 | `[64,128,9]` / `[64,9,17,17]` / `[64]` | `[3,128,9]` / `[3,9,17,17]` / `[3]` |

全部批次逐张量检查形状、CPU 类型与有限性，NaN / Inf 为 0。所有数值字段的首维和 ID 数量均等于本批 B。将来如接 Conv1d，在模型侧将 Raw 转为 `[B,9,128]`；STFT 无需调整。

## 4. 标签映射核验

只调用 [har_lab.cnn.targets_from_official](../src/har_lab/cnn.py#L36)，对每份一维 int64 官方标签整列转换一次。单测监测真实函数调用，检查六个值与越界拒绝。全量验收先比较清单 `activity_id` 与 NPZ `y`，再按批次索引比对原始标签和独立调用原函数得到的目标。

| 集合 | 1→0 | 2→1 | 3→2 | 4→3 | 5→4 | 6→5 | 错配 |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 960 | 863 | 793 | 1088 | 1147 | 1186 | 0 |
| validation | 266 | 210 | 193 | 198 | 227 | 221 | 0 |
| test | 496 | 471 | 420 | 491 | 532 | 537 | 0 |

## 5. 样本配对核验

复用 Task 02 `read_manifest` 检查分块、ID 唯一性、官方行号、受试者与类别；另用 `load_npz` 独立读取磁盘数组，核对清单八字段、通道顺序。对每批使用返回的 `split_index_0based` 查独立副本，Raw 与 STFT 均逐元素精确比较，不用近似容差。ID、受试者、官方行号和标签同步校验。

例：验证集第 0 行是 `train:000001`。前缀表示官方来源，不是当前分组，不能把 validation 和本地索引拼成样本 ID。

另用独立 NumPy `default_rng` 无放回抽样，每组 128 行，直接调用 `dataset[i]` 跟 CSV 和磁盘两路比较，合计 384 行全部通过。

| 集合 | 抽样种子 | 条数 | 抽取顺序索引 SHA-256 |
|---|---:|---:|---|
| train | 6003 | 128 | `094cf70c8736d132086bfef88dff57f848feb191572f2589f4fdcea04935eb1c` |
| validation | 6004 | 128 | `0c42930f3886839a6583895201f7533730600e70d8a010ccfd3f9a59eb2ff0d4` |
| test | 6005 | 128 | `ba0fe47b068f410238772c617d6de704f6777f8708cccd76e30cdcbbc6e95bec` |

## 6. 采样顺序与复现

| 集合 | 采样器 | 与顺序读取位置不同的行数 | 前 8 个 split_index_0based |
|---|---|---:|---|
| train | RandomSampler | 6,036 | `[4964, 3551, 5058, 4052, 2288, 2729, 2608, 4590]` |
| validation | SequentialSampler | 0 | `[0, 1, 2, 3, 4, 5, 6, 7]` |
| test | SequentialSampler | 0 | `[0, 1, 2, 3, 4, 5, 6, 7]` |

训练组是无放回的完整排列；验证和测试从索引 0 起逐行递增。以种子 42 重建新的训练加载器并完整遍历，逐项比较索引、ID 与分批大小，而非仅比对摘要。加载和迭代前后全局 CPU 随机状态相同。复现指重建后的第一轮；持续复用同一加载器会推进生成器状态。

索引指纹按实际顺序将零基索引编码为小端 int64 连续字节后计算 SHA-256；抽样指纹同理。

- train：`436cb832365e1be6adf2507a69cf9cde1f81f1ebf556a3e89fcc2465b86dae7a`
- validation：`98733728243f603661f430c13585bc1c6ca691ff82fb54a690859e06d49e31c7`
- test：`5d41e804975fb7c8da25fbc245de2dd49d5a8d132c660a7b81ee3606bf49326d`
- train 重建：`436cb832365e1be6adf2507a69cf9cde1f81f1ebf556a3e89fcc2465b86dae7a`

## 7. 尾批检查

- train：94 × 64 + **21** = 6,037；尾批实际读取，索引完整覆盖，漏样 0。
- validation：20 × 64 + **35** = 1,315；尾批实际读取，索引完整覆盖，漏样 0。
- test：46 × 64 + **3** = 2,947；尾批实际读取，索引完整覆盖，漏样 0。

## 8. 新增文件与校验和

| 项目相对路径 | SHA-256 |
|---|---|
| [src/har_lab/paired_data.py](../src/har_lab/paired_data.py) | `779275ea42ff61aa4d33abdd8b117218cff2dc0b66158b3a1b0023ce5e347ee9` |
| [tests_torch/test_paired_data.py](../tests_torch/test_paired_data.py) | `3f9a778fb04092d0f97fffa65b7a206125a4c443e57b310e62acf8a52a9c04b7` |
| [scripts/verify_lesson06_dataloader.py](../scripts/verify_lesson06_dataloader.py) | `51d0aafd54af98dcf57e1e8f2e3008333870f1390bced4c008697f1bbcdae298` |
| `reports/lesson06_dataloader_report.md` | 见下方独立校验清单 |
| [reports/lesson06_dataloader.SHA256SUMS](lesson06_dataloader.SHA256SUMS) | 清单自身摘要由发布命令单独输出 |

为避免自引用，清单覆盖三个新增代码文件及本报告，清单自身 SHA-256 在发布回执中记录。未改写历史基线、权重、已有报告或缓存。

### 输入指纹（非新增文件）

- v1 `SHA256SUMS`：`5b9dd290a40c21aaa2b0a0d65a5c22b252b18adc749299f1bd20d89a35d83172`
- 原 scaler（来源记录）：`5efe9f855f6a14a19704d5700f60c71e7ea70c28e6ca7c1528f70abbcdd22d89`
- 原 `src/har_lab/cnn.py`：`f855f4e2d7f3d7541a74bcc1b36463898002eab9937fbf8d4d259bb7efbc1fc4`
- `sample_manifest.csv`：`6f7828b88bd8f0cefdb022f61304f55ffe75615566d3e70a22110d170bb369a4`
- `source_provenance.json`：`f164538169c9a7b26075c62d42973d3b582fc0b062797ebd571299763f069854`
- `train_raw_stft.npz`：`46b7c48e32327dde86ae1f43c84d9b6dd986af85f29fc354eddde3d147fd71d5`
- `validation_raw_stft.npz`：`86d093c6442c9517188b723a7917cf987fa89e99de671e80538dd438cb0f5246`
- `test_raw_stft.npz`：`dd39feacb6b0ad8a71336383d9deca836054bacc2d0391a3ccfe142ead05d59b`

## 9. 验收结果与复核命令

项目 HEAD `7774dc0414cfe989b23c5835850131d4298aeafd`（新增文件以脚本摘要为准，未提交）。Python 3.9.13、PyTorch 2.0.1+cpu、NumPy 1.24.4，CPU。

| 验收项 | 实测 | 结论 |
|---|---|---|
| 1. 三个集合可读 | train / validation / test | PASS |
| 2. 数量 | 10,299，分组数量见第 3 节 | PASS |
| 3. 批内数量和形状 | 163 批，八字段齐全 | PASS |
| 4. 随机 ID 和标签 | 384 行，0 错配 | PASS |
| 5. 两视图同索引 | 全量 10,299 对与归档精确一致 | PASS |
| 6. 标签 | 1–6 保留，0–5 全覆盖 | PASS |
| 7. 打乱和顺序 | 训练打乱，验证和测试顺序不变 | PASS |
| 8. 尾批 | 三组完整保留，见第 7 节 | PASS |
| 9. 有限性 | 所有数值张量均有限 | PASS |
| 10. 同种子重建 | 首轮与重建共 95 对批次一致 | PASS |
| 补充单测 | 6 项通过；含非法标签、非有限值、形状、身份及 RNG 隔离 | PASS |
| 完整性 | v1 清单与所用五个文件在验收前后摘要一致 | PASS |

在仓库根目录执行下列只读命令。最后一个命令也会执行配对单测。本次发布运行增加 `--publish`，仅可在两个交付路径均不存在时使用。

```powershell
python -B -X utf8 scripts/lesson06_stft/build.py --version v1 --verify
python -B -X utf8 -m unittest discover -s tests_torch -p test_paired_data.py -v
python -B -X utf8 scripts/verify_lesson06_dataloader.py
```

## 10. 尚未解决的问题与边界

本阶段无未通过项。只验证当前 CPU 环境、v1 数据和单进程加载；未验证其他 PyTorch 版本的排列是否逐位一致，也未验证多进程、分布式采样、断点续训或模型效果。加载器按集合常驻内存，更大版本需另行评估内存。
