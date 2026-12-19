# Lesson 06 · Task 02｜UCI HAR Raw + STFT 双视图构建报告

**BUILD_PASS** · 10,299 对窗口全部通过落盘回读。Raw 与冻结 `X` 逐字节相同，STFT 为每窗 `9 × 17 × 17` 的实数对数幅值。身份、标签、顺序与通道错配均为 0；构建前后 6 个冻结文件的 SHA-256 均与上次审计一致。

输出目录：`data/processed/day01_data_20261026_run02_stft_v1/`　｜　[运行日志](../data/processed/day01_data_20261026_run02_stft_v1/build.log) · [核验明细](../data/processed/day01_data_20261026_run02_stft_v1/data_audit.json) · [来源证据](../data/processed/day01_data_20261026_run02_stft_v1/source_provenance.json) · [SHA256SUMS](../data/processed/day01_data_20261026_run02_stft_v1/SHA256SUMS)

## 1. 实际数据来源与边界

- 项目：`D:\SequenceModel-HAR-Lab`，Git HEAD `7774dc0414cfe989b23c5835850131d4298aeafd`。构建开始于 `2026-12-15T10:01:09.377+00:00`，完成数据检查于 `2026-12-15T10:01:17.757+00:00`（UTC）。
- 唯一信号来源：`data/processed/day01_data_20261026_run02_audit02/` 中的三份 `*_standardized.npz`，以 `allow_pickle=False` 读取。身份取自该目录的 `splits/sample_manifest.csv`。另外两个 JSON 仅做字节摘要核验。
- Raw 是已标准化的时域窗口，不是物理单位原始记录。未重分组、重排、重拟合或二次标准化。测试集只执行同一固定变换和数据完整性检查，不用于选参或选图。未训练、评估或修改任何网络。
- 环境：Python 3.9.13，PyTorch 2.0.1+cpu，NumPy 1.24.4，Matplotlib 3.7.5，Pillow 9.5.0；CPU，4 线程，批大小 128。

## 2. 固定 STFT 配置

[stft_config.json](../data/processed/day01_data_20261026_run02_stft_v1/stft_config.json) 是运行参数来源，其副本与脚本目录中的文件字节一致。

| 参数 | 实际值 |
|---|---|
| `sampling_rate` | `50` |
| `n_fft` | `32` |
| `win_length` | `32` |
| `hop_length` | `8` |
| `window` | `Hann` |
| `periodic` | `True` |
| `center` | `True` |
| `pad_mode` | `reflect` |
| `normalized` | `False` |
| `onesided` | `True` |
| `return_complex` | `True` |
| `epsilon` | `1e-06` |
| `output` | `ln(abs(STFT) + epsilon)` |

每批先由 `[B,128,9]` 转为连续的 `[B,9,128]`，再合并批与通道为 `[B×9,128]`；只沿最后一维逐信号调用 `torch.stft`。每批都检查复谱 `[B×9,17,17]` 和复原后的 `[B,9,17,17]`，包括不足整批的尾批。

原始 float32 数值无损提升为 float64 后计算，使用周期 Hann 和 complex128 复谱。先取模，再加 `1e-6`，再取自然对数，最后存为 float32。没有使用 `log1p`、平方功率、分贝、额外裁剪或谱域标准化。

## 3. 落盘回读的维度与数量

| 集合 | 窗口 | Raw `[N,T,C]` | STFT `[N,C,F,帧]` | y | 受试者数 |
|---|---:|---|---|---|---:|
| [train](../data/processed/day01_data_20261026_run02_stft_v1/train_raw_stft.npz) | 6,037 | 6037 × 128 × 9 | 6037 × 9 × 17 × 17 | [6037] | 17 |
| [validation](../data/processed/day01_data_20261026_run02_stft_v1/validation_raw_stft.npz) | 1,315 | 1315 × 128 × 9 | 1315 × 9 × 17 × 17 | [1315] | 4 |
| [test](../data/processed/day01_data_20261026_run02_stft_v1/test_raw_stft.npz) | 2,947 | 2947 × 128 × 9 | 2947 × 9 × 17 × 17 | [2947] | 9 |
| **总计** | **10,299** | 每窗 128 × 9 | 每窗 9 × 17 × 17 | 每窗 1 个 | 30 |

缓存中的 `raw` 和 `stft` 为 float32；`y` 为 int64，仍是 1–6。每份 NPZ 另有 `sample_id`、`split`、`split_index_0based`、`subject_id`、`official_split`、`official_row_1based`、`activity_name` 和一份 `channels`。读取同一行即可取得成对视图；本次不提供训练接口，不做零基标签映射。

## 4. 身份配对与划分

原 [sample_manifest.csv](../data/processed/day01_data_20261026_run02_stft_v1/sample_manifest.csv) 按原字节复制。以 `split` 定位源文件，以 `split_index_0based` 索引 `X/y/subject/official_row_1based`。保存后对照清单逐行回查八列，其中 `activity_id` 对应 `y`。`sample_id` 直接取自清单，不由 split 和下标拼接。

核对 10,299 行，唯一 sample_id 和唯一 `(official_split, official_row_1based)` 各 10,299 个。缺失、重复、错序、错配均为 0。官方 train 的 7,352 个行号由 train 与 validation 共同覆盖，官方 test 的 2,947 个行号完整保留。三组受试者两两交集均为空。

| 集合 | 逐行通过 | 受试者 ID | 标签 1 到 6 的窗口数（依次） |
|---|---:|---|---|
| train | 6,037 | 7, 8, 11, 14, 15, 16, 17, 19, 21, 22, 23, 25, 26, 27, 28, 29, 30 | 960 / 863 / 793 / 1088 / 1147 / 1186 |
| validation | 1,315 | 1, 3, 5, 6 | 266 / 210 / 193 / 198 / 227 / 221 |
| test | 2,947 | 2, 4, 9, 10, 12, 13, 18, 20, 24 | 496 / 471 / 420 / 491 / 532 / 537 |

九通道顺序（索引 0–8）：`body_acc_x`、`body_acc_y`、`body_acc_z`、`body_gyro_x`、`body_gyro_y`、`body_gyro_z`、`total_acc_x`、`total_acc_y`、`total_acc_z`。三份源文件、三份缓存及独立复算均逐通道核对。

## 5. 数值验收

Raw 和 STFT 的 NaN/Inf 计数均为 0，STFT 为实数。比较对象是从磁盘重新读入的缓存，参考输入来自冻结 X。相对容差为 0，绝对容差在构建前固定。

1. **全量独立 FFT**：NumPy 直接在 `[N,128,9]` 的时间轴反射填充，用滑窗、`np.hanning(33)[:-1]` 与 `np.fft.rfft` 复算。共检查 26,787,699 个谱值，最大绝对误差 `4.775304099e-07`，上限 `1e-06`。
2. **随机直接 DFT**：各集合无放回随机抽取 32 窗，共 96 窗，覆盖 249,696 个值。独立计算反射索引、周期 Hann 解析式和复指数求和，不调用 FFT 或 torch.stft。最大绝对误差 `4.767806061e-07`，上限 `2e-06`。各窗口 ID、索引和误差见 `data_audit.json` 的 `splits.*.random_samples`。

| 集合 | 谱值数 | Log 幅值范围 | FFT 最大绝差 | FFT 平均绝差 | DFT 种子 / 数量 | DFT 最大绝差 |
|---|---:|---|---:|---:|---|---:|
| train | 15,702,237 | -13.815088 至 5.064868 | 4.7748435e-07 | 6.637979e-08 | 6002 / 32 | 4.7678061e-07 |
| validation | 3,420,315 | -13.810738 至 4.639870 | 4.7683323e-07 | 5.9506463e-08 | 6003 / 32 | 4.7670085e-07 |
| test | 7,665,147 | -13.812605 至 4.773359 | 4.7753041e-07 | 6.2814269e-08 | 6004 / 32 | 4.766743e-07 |

## 6. 冻结输入保护

基准来自 [Lesson 06 只读审计](lesson06_project_audit.md)，基准报告 SHA-256 为 `66699026705a4606dba0530116f7fe1fc07c25b1fde46da8db9dcedc24be9658`。下列每个文件在构建前与构建后均重新计算，与报告中同路径的唯一摘要匹配。

| 冻结目录内路径 | 审计基准 = 构建前 = 构建后（SHA-256） |
|---|---|
| `train_standardized.npz` | `f94e39898c8dc26367f7bc97f293e74e7543cccf3b1e1ed62b05f33bb30a36f7` |
| `validation_standardized.npz` | `aac8b1bd08ae09f96b3d4aba753e2d36b12faed5ecb6f8e8f96d81de226738dc` |
| `test_standardized.npz` | `b569c56999ffa3a89147361768f94eccb7441ffd794ac84f07caa06eb23b2e4c` |
| `scaler_train_only.json` | `5efe9f855f6a14a19704d5700f60c71e7ea70c28e6ca7c1528f70abbcdd22d89` |
| `splits/sample_manifest.csv` | `6f7828b88bd8f0cefdb022f61304f55ffe75615566d3e70a22110d170bb369a4` |
| `splits/split_metadata.json` | `6150ae803d2d3bc84913a217a0a24fe81d5b5299fe5e5f4eb7cda605f71503fc` |

## 7. 真实数据可视化

从回读后的训练缓存中，固定取活动 1、3、5 各自第一次出现的窗口。下表每行两图使用完全相同的样本与通道顺序。六张九通道图和一张对比图均为 PNG，已解码检查。

| 活动 | sample_id | 训练下标 | 受试者 | 官方行号 | Raw | Log Magnitude |
|---|---|---:|---:|---:|---|---|
| WALKING | `train:001397` | 81 | 7 | 1397 | [9 通道](../data/processed/day01_data_20261026_run02_stft_v1/figures/walking_raw_9ch.png) | [9 通道](../data/processed/day01_data_20261026_run02_stft_v1/figures/walking_stft_9ch.png) |
| WALKING_DOWNSTAIRS | `train:001426` | 110 | 7 | 1426 | [9 通道](../data/processed/day01_data_20261026_run02_stft_v1/figures/walking_downstairs_raw_9ch.png) | [9 通道](../data/processed/day01_data_20261026_run02_stft_v1/figures/walking_downstairs_stft_9ch.png) |
| STANDING | `train:001316` | 0 | 7 | 1316 | [9 通道](../data/processed/day01_data_20261026_run02_stft_v1/figures/standing_raw_9ch.png) | [9 通道](../data/processed/day01_data_20261026_run02_stft_v1/figures/standing_stft_9ch.png) |

### 三类活动对照 · body_acc_z

![训练集三类活动时域与谱域对照](../data/processed/day01_data_20261026_run02_stft_v1/figures/compare_activities.png)

对照图左侧共用时域纵轴，所有谱图共用色标，未逐图拉伸。时域采样点为 0–2.54 s；单边频率范围 0–25 Hz，频点间隔 1.5625 Hz。帧中心间隔 0.16 s，最后一帧中心位于 2.56 s，来自居中反射填充，不是额外采集的样本。

### 同窗九通道 · WALKING · `train:001397`

![九通道 Raw](../data/processed/day01_data_20261026_run02_stft_v1/figures/walking_raw_9ch.png)

![九通道时频图](../data/processed/day01_data_20261026_run02_stft_v1/figures/walking_stft_9ch.png)

## 8. 生成文件清单与哈希

以下路径相对于本版本目录。`SHA256SUMS` 覆盖除其自身外的全部缓存、配置、清单、证据、日志与图像。该清单的摘要在此单列，报告位于目录外，不做自引用哈希。

| 文件 | 字节数 | SHA-256 |
|---|---:|---|
| [build.log](../data/processed/day01_data_20261026_run02_stft_v1/build.log) | 16,507 | `6088d22028bb9baaa648054600338ac20a3f904f9aae4398112ac7dd5efadcd8` |
| [data_audit.json](../data/processed/day01_data_20261026_run02_stft_v1/data_audit.json) | 22,469 | `8531e58b6dc4985c415990cc327a0c086acc16350ffa520c87d5ba3e14a69be2` |
| [figures/compare_activities.png](../data/processed/day01_data_20261026_run02_stft_v1/figures/compare_activities.png) | 219,582 | `4bd96eef6289383c81808c2499974d1c085172ae24dd4bcc737d4176e557bff5` |
| [figures/standing_raw_9ch.png](../data/processed/day01_data_20261026_run02_stft_v1/figures/standing_raw_9ch.png) | 280,417 | `cf45158548b4ef2ad3fc66e8d99fe4f1573a97c55f0bd97d99ec3526e4c9c19c` |
| [figures/standing_stft_9ch.png](../data/processed/day01_data_20261026_run02_stft_v1/figures/standing_stft_9ch.png) | 117,895 | `1c3254f853b3acc7b48370802f7b1db248e5b3c6c6945ac48655648e9f1b95af` |
| [figures/walking_downstairs_raw_9ch.png](../data/processed/day01_data_20261026_run02_stft_v1/figures/walking_downstairs_raw_9ch.png) | 291,533 | `dc5efc1de027c3adcc685e49d28e810bbee4c696d064143b075e829991185119` |
| [figures/walking_downstairs_stft_9ch.png](../data/processed/day01_data_20261026_run02_stft_v1/figures/walking_downstairs_stft_9ch.png) | 124,401 | `1b826c8d25fc6b7f139c906f3a24371493265636317cb1736cec4155ca2352c9` |
| [figures/walking_raw_9ch.png](../data/processed/day01_data_20261026_run02_stft_v1/figures/walking_raw_9ch.png) | 316,827 | `ccd9e883762d74cc1b7ae8c4a19481e32c991576f731c54be4bf13fe204feb86` |
| [figures/walking_stft_9ch.png](../data/processed/day01_data_20261026_run02_stft_v1/figures/walking_stft_9ch.png) | 118,222 | `3a98b14060de343f5d7c80f7b4c6bf04b3ccb2905192b2d11a8963a2df0cbf71` |
| [sample_manifest.csv](../data/processed/day01_data_20261026_run02_stft_v1/sample_manifest.csv) | 523,462 | `6f7828b88bd8f0cefdb022f61304f55ffe75615566d3e70a22110d170bb369a4` |
| [source_provenance.json](../data/processed/day01_data_20261026_run02_stft_v1/source_provenance.json) | 2,570 | `f164538169c9a7b26075c62d42973d3b582fc0b062797ebd571299763f069854` |
| [stft_config.json](../data/processed/day01_data_20261026_run02_stft_v1/stft_config.json) | 290 | `fbd31523bf9783e7ddf8331c894ea7fc6ce8f110b9464948adcff27f8dc99aea` |
| [test_raw_stft.npz](../data/processed/day01_data_20261026_run02_stft_v1/test_raw_stft.npz) | 44,762,214 | `dd39feacb6b0ad8a71336383d9deca836054bacc2d0391a3ccfe142ead05d59b` |
| [train_raw_stft.npz](../data/processed/day01_data_20261026_run02_stft_v1/train_raw_stft.npz) | 91,765,578 | `46b7c48e32327dde86ae1f43c84d9b6dd986af85f29fc354eddde3d147fd71d5` |
| [validation_raw_stft.npz](../data/processed/day01_data_20261026_run02_stft_v1/validation_raw_stft.npz) | 20,017,478 | `86d093c6442c9517188b723a7917cf987fa89e99de671e80538dd438cb0f5246` |
| [SHA256SUMS](../data/processed/day01_data_20261026_run02_stft_v1/SHA256SUMS) | 1,363 | `5b9dd290a40c21aaa2b0a0d65a5c22b252b18adc749299f1bd20d89a35d83172` |

### 代码与复验

| 相对路径 | SHA-256 |
|---|---|
| [scripts/lesson06_stft/build.py](../scripts/lesson06_stft/build.py) | `0e4de12545b1e1171d46d9599b17f6f04f5764c83297e9cdfea41281ee993785` |
| [scripts/lesson06_stft/figures.py](../scripts/lesson06_stft/figures.py) | `9271c0823748e2faa5956bfef38a129955f2e0715c5a807ce84c166c9bae3223` |
| [scripts/lesson06_stft/frozen.py](../scripts/lesson06_stft/frozen.py) | `92fc4fff5eb18538401defd8b6aa836c46a6b20fbdbd6cdac71fa543cd690bca` |
| [scripts/lesson06_stft/report.py](../scripts/lesson06_stft/report.py) | `3c23d7e7fdbcfe5b65cca8b4fbff874f7e62e3f590cd4f6c436855d094b27d69` |
| [scripts/lesson06_stft/spectrum.py](../scripts/lesson06_stft/spectrum.py) | `ab7b63df9443015ca93949d64bec1be48a853ecf64224c54a0b5ddb22d91d77f` |
| [scripts/lesson06_stft/stft_config.json](../scripts/lesson06_stft/stft_config.json) | `fbd31523bf9783e7ddf8331c894ea7fc6ce8f110b9464948adcff27f8dc99aea` |

在项目根目录使用相同环境。已有版本请只运行以下只读命令，复查全量谱值、抽样、图像、清单和报告。

```powershell
python -B -X utf8 scripts/lesson06_stft/build.py --version v1 --verify
```

本次构建命令：`python -B -X utf8 scripts/lesson06_stft/build.py --version v1`。只要目标目录或报告已存在，程序就会拒绝写入。

如另行授权复建，指定一个尚未使用的 `--version v2` 等版本号；版本目录和报告均独占新建。运行时间和路径等元数据会随运行改变，不要求不同运行的日志摘要相同。

## 9. 实现问题与处理

- PyTorch 不能直接把三维批次作为二维信号批传给 STFT。先显式转成 `[B,9,128]`，再只合并前两维。频率和帧数恰好都为 17，形状检查不足以排除转置错误，因此另用保持通道在末轴的 NumPy 路径逐值验证。
- 清单中的官方行号与集合内下标并不等价。只按清单给出的下标取信号，保持真实标识与官方划分，并将八列和原始标签回读核对。
- 低幅度处对数会放大浮点误差；以双精度完成 STFT 和自然对数，再仅在缓存时转为 float32。未改变 epsilon 或采用动态容差。

## 10. 尚未解决的问题与范围

本次构建未发现未通过的验收项。该缓存表达标准化信号的对数幅值，不包含相位，不能据此无损恢复原时域序列；时域分支应直接读取 `raw`。跨软硬件平台的逐位一致性未验证。双视图对分类性能的影响尚未评估，本阶段没有开展模型或七组实验。
