# Lesson 06｜UCI HAR 项目只读审计：Raw + STFT 双视图准备

**结论：现有时域输入可复用，无需重新划分或拟合。** 冻结来源为 `data/processed/day01_data_20261026_run02_audit02/`（下称 `P`）。三份 NPZ 均为 `N×128×9`。训练、验证、官方测试分别有 **6,037、1,315、2,947** 个窗口，受试者两两互斥。10,299 条样本身份与官方原文逐行相符；只应用已存参数，11,864,448 个标准化值与磁盘数组逐位一致。

**双视图最关键的约束是样本配对。** 验证集首窗是 `train:000001`，不是 `validation:000001`；训练集首窗是 `train:001316`。应以同一索引同时取出两种视图，不要让两个加载器各自打乱。历史模型的指标有据可查，但部分服务器原件无法在本机独立复核。

## 1. 项目结构与审计范围

- 项目：`D:/SequenceModel-HAR-Lab`，Git HEAD `7774dc0414cfe989b23c5835850131d4298aeafd`。审计开始时工作树干净。同名内层目录为空，不是项目根。下文路径相对外层仓库，行号取自该版本。
- 依据：[README](../README.md)、[英文说明](../README.en.md)、[项目 Skill](../.agents/skills/uci-har-experiment-workflow/SKILL.md)、[数据协议](../docs/data_protocol.md)、[实验注册表](../docs/experiment_registry.md)、[报告索引](README.md)、[脚本索引](../scripts/README.md)。注册表中以 `../` 开头的 128 处本地链接目标均存在，含 15 份不同的测试指标。
- `data/raw/`、`data/processed/` 存本地数据；`scripts/` 是流程入口；`src/har_lab/` 含前三种模型及消融实现；`configs/gru_task03/` 存扩展配置；`experiments/` 含独立 Mamba 工程。`reports/`、`learning_notes/` 存证据与学习记录；`checkpoints/`、`logs/`、`outputs/figures/` 存权重、日志与图形。`models/` 为空。测试位于 `tests/`、`tests_torch/`。
- 方法：Python 3.9.13、NumPy 1.24.4，只读解析文本、数组、压缩包、Git 对象与摘要。**实查**指本机直接核验；**历史记录**指原运行留存结果；**UNKNOWN** 指证据不足。仅新增本报告，未下载、解压落盘、重新划分、改序、重新拟合、加载权重、训练、推理或执行 STFT。测试数据只用于完整性与旧记录核验。

## 2. 数据文件清单与来源

**原始主目录** `data/raw/day01_data_20261026_run02/`。外层 `human_activity_recognition_using_smartphones.zip`（61,005,872 字节），内层 `official_bundle/UCI HAR Dataset.zip`（60,999,314 字节），另有 `official_bundle/UCI HAR Dataset.names`。两层 ZIP 均通过 CRC 检查，SHA-256 分别匹配[来源清单](day01_data_20261026_run02/download_provenance.json)。

`extracted/UCI HAR Dataset/` 实查 29 个文件，全部匹配 `reports/day01_data_20261026_run02/audit02/` 的 `original_files_before.json` 和 `original_files_after.json`：

- 根层 `README.txt`、`activity_labels.txt`、`features.txt`、`features_info.txt`、`.DS_Store`。隐藏文件和数据集根外的 `__MACOSX` 不作输入。
- 以 `S` 代表 `train` 或 `test`，各有 `S/y_S.txt`、`S/subject_S.txt`、`S/X_S.txt` 及九份 `S/Inertial Signals/{通道名}_S.txt`，例如 `train/Inertial Signals/body_acc_x_train.txt`。`X_train.txt`、`X_test.txt` 实为 7,352×561、2,947×561 的工程特征，**不是**模型的时域输入。

**冻结处理目录 P** 内六个关键文件的完整摘要如下，可供后续只读检查。

| P 内相对路径 | SHA-256 |
|---|---|
|`train_standardized.npz`|`f94e39898c8dc26367f7bc97f293e74e7543cccf3b1e1ed62b05f33bb30a36f7`|
|`validation_standardized.npz`|`aac8b1bd08ae09f96b3d4aba753e2d36b12faed5ecb6f8e8f96d81de226738dc`|
|`test_standardized.npz`|`b569c56999ffa3a89147361768f94eccb7441ffd794ac84f07caa06eb23b2e4c`|
|`scaler_train_only.json`|`5efe9f855f6a14a19704d5700f60c71e7ea70c28e6ca7c1528f70abbcdd22d89`|
|`splits/sample_manifest.csv`|`6f7828b88bd8f0cefdb022f61304f55ffe75615566d3e70a22110d170bb369a4`|
|`splits/split_metadata.json`|`6150ae803d2d3bc84913a217a0a24fe81d5b5299fe5e5f4eb7cda605f71503fc`|

另有 `examples/example_metadata.json`、`examples/walking_window.csv`、`examples/standing_window.csv`，只作绘图示例。`docs/day01/split_metadata.json` 及 `docs/day01/standardization_train_only.json` 与 P 中对应文件逐字节一致。

**同名目录辨别：**

- `data/raw/day01_data_20261026_run01/` 为空，下载记录为 FAILED。`data/processed/day01_data_20261026_run02/` 无 `_audit02` 后缀，带 `FAILED_ATTEMPT_DO_NOT_USE.txt`。首次审计因 int64 序列化失败，留下不完整参数和划分文件，未生成标准化 NPZ。禁止从此取参。
- `data/raw/day01_repro_20261031_run01/` 是独立复现件，两层包及 29 个原文件均匹配对应历史清单。`data/processed/day01_repro_20261031_run01_audit02/` 的九件产物中八件与 P 同哈希，仅示例元数据的两处 `source_csv` 路径不同。不是额外样本，不能与 P 拼接。

## 3. 张量、通道与数量

官方信号已滤波、分窗，50 Hz、每窗 128 点、2.56 秒、相邻窗重叠 50%。按通道顺序读取全部 18 个信号文本并在内存沿末轴堆叠，官方训练为 `7352×128×9`，官方测试为 `2947×128×9`，全部有限。完整窗口的 float64 内容摘要共 10,299 个不同值；没有完全重复窗口，不代表相邻窗统计独立。

| P 中 NPZ | X 形状（N、时间、通道） | 人数 | 按标签 1 至 6 的窗口数 |
|---|---|---:|---|
| `train_standardized.npz` | 6037×128×9 | 17 | 960、863、793、1088、1147、1186 |
| `validation_standardized.npz` | 1315×128×9 | 4 | 266、210、193、198、227、221 |
| `test_standardized.npz` | 2947×128×9 | 9 | 496、471、420、491、532、537 |

三份均用 `allow_pickle=False` 实读。`X` 为有限 float32；`y`、`subject` 为 int64，`official_row_1based` 为 int32，三者形状均为 `(N,)`；`channels` 为 `(9,)` Unicode 字符串。零基通道 0–2 为 `body_acc_x/y/z`（g），3–5 为 `body_gyro_x/y/z`（rad/s），6–8 为 `total_acc_x/y/z`（g）；单位指标准化前。六类依次为 WALKING、WALKING_UPSTAIRS、WALKING_DOWNSTAIRS、SITTING、STANDING、LAYING。

## 4. 划分、索引和顺序

[划分实现](../scripts/day01_audit_uci.py) 138–160 行与 [har_contracts.py](../scripts/har_contracts.py) 55–69 行：官方训练集 21 人按编号升序取前四人作验证，余下作最终训练。布尔掩码同时选择信号、标签、人员和行号，保留源内顺序。官方测试整组保留。以下是读取已有产物得到的结果，不是重新生成的划分。

| 集合 | 实测受试者 ID | 官方源及连续行号（1 基，含两端） | 集合内索引（0 基） |
|---|---|---|---|
| train | 7, 8, 11, 14, 15, 16, 17, 19, 21, 22, 23, 25, 26, 27, 28, 29, 30 | train 1316–7352 | 0–6036 |
| validation | 1, 3, 5, 6 | train 1–1315 | 0–1314 |
| test | 2, 4, 9, 10, 12, 13, 18, 20, 24 | test 1–2947 | 0–2946 |

三对人员交集均为 0，并集 30 人。训练和验证的官方行号无交集，合并恰好覆盖 1–7352；测试逐行保持 1–2947。连续范围只是本版实测值，不应替代清单做硬编码切片。

**逐行对应契约：** `P/splits/sample_manifest.csv` 按 train、validation、test 分块，10,299 行、10,299 个唯一 `sample_id`。八列已全量核对：

1. 以 `split` 选取 NPZ，用 `split_index_0based=i` 取 `X[i]`、`y[i]`、`subject[i]` 及 `official_row_1based[i]=r`。
2. 回查 `official_split` 下九个信号、标签、人员文件的第 `r` 行，数组索引为 `r-1`。`sample_id` 是官方分区名、冒号和补齐六位的行号。行号单独不唯一。
3. `subject_id`、`activity_id`、`activity_name` 逐行与官方文本及类别字典一致。训练 `i=0` 对应 `train:001316`、受试者 7、活动 5 STANDING，模型目标为 4；测试 `i=0` 对应 `test:000001`、受试者 2、活动 5。

清单的块顺序不是官方训练文件的全局顺序。磁盘标签保留 1–6，只在加载时由 [targets_from_official](../src/har_lab/cnn.py) 36–41 行减一，映射为 0–5。已核对的预测 CSV 真实标签和预测标签已为零基，不能再减一。

## 5. 标准化是否只使用最终训练集

**是。** 证据分三层：

1. **源码。** `scripts/day01_audit_uci.py:98–122,200–230` 读入 float64 信号，唯一拟合变量是 `split_data['train']['x']`，不是全部 7,352 窗。按窗口和时间轴 `(0,1)` 逐通道计算 float64 均值、总体标准差（`ddof=0`），每通道 6037×128=772,736 个等权值，重叠点不去重。要求标准差大于 `1e-12`，无补偿项、裁剪或逐窗拟合。写出参数后才计算各集合的诊断统计，不回写参数。
2. **来源。** `P/scaler_train_only.json` 中 `fit_split=train`、拟合人员恰为上述 17 人，排除人员恰为验证与测试共 13 人。来源外层包哈希、清单哈希、通道序与元数据一致。[历史独立核验](day01_data_20261026_run02/independent_verification.json)记录均值、标准差最大绝对误差分别约 2.76e-14、1.66e-14；这是原记录，不是本次重算。
3. **逐值实查。** 只读已有九对参数，按每行官方键验证 `float32((原信号−mean[c])/std[c])`。训练 6,954,624、验证 1,514,880、测试 3,394,944 个值均与 `X` 字节相等，差异为零。这验证参数应用一致；拟合范围由前两层证明。本次未计算新均值或标准差。

## 6. 原有训练入口与数据路径

下表中 `M` 指 [experiments/mamba_baseline_d_seed42_20261122](../experiments/mamba_baseline_d_seed42_20261122/README.md)。以下为静态追踪结果，未调用训练入口。

| 模型 | 读取与训练入口 | 模型实际输入及实现 |
|---|---|---|
| CNN A | [train_cnn_baseline_a.py](../scripts/train_cnn_baseline_a.py) 29–41、81–91、222–283、304–312；按 audit、preflight、train 分阶段，另传 run_id | `artifact` 从 P 复制 X/y，`permute(0,2,1)` 转为 `B×9×128`。`src/har_lab/cnn_baseline_a.py` 的 CNNBaselineA 在最小网络上增加最大池化。 |
| GRU B | [train_gru_baseline.py](../scripts/train_gru_baseline.py) 29、53–65、134–285；`main(run)` 集成预检 | `loader` 检查形状、通道、类型和标签，保留 `B×128×9`。`src/har_lab/gru_baseline_b.py` 取末层隐藏状态。 |
| Transformer C | [train_transformer_baseline.py](../scripts/train_transformer_baseline.py) 36、131–279；`main(run)` 导入 GRU 的 loader 和 optimizer | `B×128×9`；`src/har_lab/transformer_baseline_c.py` 做 9→64 投影、固定位置编码、单层编码和时间均值。 |
| Mamba D | [run_mamba.py](../experiments/mamba_baseline_d_seed42_20261122/scripts/run_mamba.py) 15–75、163–234、244–250；参数 `--project`、`--data`、`--run-dir` | 从传入目录校验冻结哈希、人员、类别、行序；`B×128×9`。`M/src/mamba_baseline_d.py` 用官方 Mamba 块和时间均值，依赖 CUDA。 |

四者都只在训练时打乱；验证与测试顺序读取。基线加载器交付 `(X,y)`，不携带完整身份键。CNN、GRU、Transformer、Mamba 分别在训练入口的 280、280、279、223 行使用最佳模型评价测试集。预检核对测试元数据或摘要不同于使用测试指标选模。

## 7. 实验记录与应复用的代码、配置

### 7.1 四个 Seed42 基线

各行均为原运行记录。最佳轮次只依据验证集核对；Accuracy、Macro-F1、Loss 为官方测试结果，不用于选择新方案。

| 模型和设备 | 参数量 | 最佳轮／总轮 | Accuracy | Macro-F1 | Loss | 最佳权重 SHA-256 前 16 位 |
|---|---:|---:|---:|---:|---:|---|
| CNN A CPU | 27,270 | 7／15 | 89.7523% | 89.8202% | 0.290570 | `55b03a82d8075ab1` |
| GRU B CPU | 14,790 | 23／30 | 91.8222% | 91.9444% | 0.255319 | `3c21fc23bd9bb985` |
| Transformer C CPU | 34,502 | 7／15 | 88.0896% | 88.0326% | 0.425905 | `cf73d0a7d3a724bd` |
| Mamba D RTX 3090 | 33,670 | 3／11 | 88.7004% | 88.8610% | 0.379041 | `3c93057a3ecad07e`（记录） |

前三者的运行 ID 及配置分别是 [cnn_baseline_seed42_20261119_run01](cnn_baseline_seed42_20261119_run01/config.json)、[gru_baseline_seed42_20261121_run01](gru_baseline_seed42_20261121_run01/config.json)、[transformer_baseline_seed42_20261122_run01](transformer_baseline_seed42_20261122_run01/config.json)。每项的 `reports/{运行ID}/` 含 `config.json`、`source_provenance.json`、`model_summary.json`、`training_history.csv`、`training_result.json`、`test_metrics.json`、`test_predictions.csv`、`checkpoint_reload_verification.json`、`local_log_manifest.json`。三个配置哈希均与其来源记录一致。

- 权重在 `checkpoints/{运行ID}/`。CNN A 最佳为 `epoch_007.pt`，不是 `best_checkpoint.pt`，未见 Last。GRU B 与 Transformer C 最佳分别为 `epoch_023.pt`、`epoch_007.pt`，都有同哈希的 `best_checkpoint.pt` 及单独的 `last_checkpoint.pt`。`day02_cnn_20261111_run01/untrained_state_dict.pt` 仅为未训练原型，不能替代正式权重。
- 日志在 `logs/{运行ID}/`，CNN 为 `04_training.log`，另两组为 `02_training.log`。三个日志清单分别列出 12、8、7 项，本机字节数及哈希全部吻合。
- Mamba 使用 [独立配置](../experiments/mamba_baseline_d_seed42_20261122/configs/seed42.json)和 `M/reports/` 内的历史、结果、指标、重载记录。`M/audit/checkpoints.json` 与 `M/reports/checkpoint_reload.json` 的 Best/Last 摘要一致，Best 也匹配测试记录。当前只见摘要，未见训练权重、完整训练标准输出及逐样本预测。`logs/mamba_l0_20261122/torch_tests.log` 是检查日志，不是正式训练日志。

### 7.2 扩展实验与实查覆盖

- [CNN 消融](cnn_ablation_20261122/README.md)：`scripts/train_cnn_ablation.py` 复用 CNN 加载器。A 原型、B 加 SE、C 加等参数残差 MLP，各有 42/43/44 三个种子；A42 复用正式基线，只新增八次训练。九项命令记录退出码均为 0。分组配置、逐轮记录和预测在 `reports/cnn_ablation_20261122/` 各运行子目录，日志在 `logs/cnn_ablation_20261122/`。
- [GRU Task03](../docs/gru_task03_protocol.md)：`scripts/train_gru_task03.py` 复用 GRU 加载器；`configs/gru_task03/cpu_seed42_archived.json` 与 `gpu_base.yaml` 区分旧 CPU 和新 GPU。`reports/gru_multiseed_task03_20261123/seed42`、`seed43`、`seed44` 分别有实际 `config.yaml`、逐轮历史、测试指标和 `SHA256SUMS`。GPU Seed42 不是 CPU Seed42 的同一次运行。
- **15 次独立运行、299 轮。** 按验证 Macro-F1 最大、完全同分时验证 Loss 最小复核历史，15 个最佳轮次及停止轮数均与记录相符。各 `test_metrics.json` 均记载 `selection_used_test=false`、`test_model_evaluation_passes=1`。这是每次运行一次，不是全项目只看过一次测试集。
- 从 15 份六类混淆矩阵按对角和除以 2,947 复算 Accuracy，按每类 `2TP/(行和+列和)` 取算术平均复算 Macro-F1，结果全部一致。与[四模型表](fourth_plan_final_archive_20261123/four_models.csv)、[消融表](fourth_plan_final_archive_20261123/cnn_ablation.csv)、[Task03 表](fourth_plan_final_archive_20261123/gru_task03.csv)的对应记录一致。交叉熵不能由混淆矩阵恢复，表中 Loss 只引用原值。
- **11 次本地 CPU 运行。** 逐项验证最佳权重哈希和其余十组的末轮权重哈希。11 份预测共 32,417 行，官方测试行号和真实标签逐一吻合，重建矩阵与记录一致。实际日志的 221 轮轮号、验证 Loss 和 Macro-F1 均匹配 CSV，每轮 6,037 样本、95 批。以上为字节和记录核验，不是本次执行重载。
- **4 次 GPU 运行。** Mamba 与 Task03 三种子只有历史逐样本复算证据可用。本次可核对已存矩阵和摘要，不能独立重做预测级核验。比较其原指标与原复算文件，Loss 绝对差最大约 2.41e-8。Task03 的 Best/Last 指纹均能与各自清单互证；[60 项状态表](repository_organization_20261123/task03_evidence_status.csv)中 18 件公开副本的 Git HEAD 字节全部匹配，工作树文本仅在内存将 CRLF 转 LF 后也全部匹配。其余 42 件未在种子目录取得，包括权重、预测、训练日志等。

### 7.3 保持可比性的复用项

1. 以 P 内三份 NPZ、scaler、manifest、split_metadata 为输入。复用 `scripts/har_contracts.py` 的形状、通道、标签、人员和参数来源校验，以及 `targets_from_official` 映射。无需运行下载、重建数据或可能写回旧目录的验证脚本。
2. 复用 `train_cnn_baseline_a.py` 的 `seed_all` 和评价口径、`train_gru_baseline.py` 的 Adam 构造，以及 [cnn_metrics.py](../scripts/cnn_metrics.py) 的 `classification_metrics`、`improves`。双视图批次需专用解包和前向接口，不能原样把多输入批次交给单输入评价循环。
3. 原四模型共同条件：Seed42、batch 64、不丢尾批、Adam、学习率 0.001、权重衰减 0、交叉熵、最多 30 轮、连续 8 轮验证未改善即停。对照实验应预先固定可比条件，记录硬件、精度、种子、参数量和顺序。不同设备下耗时不可直接比较。

## 8. 协议与实验记录：发现的问题

**未发现冻结输入、标签、受试者划分或正式指标的实质冲突。** 按文件名核对三份 NPZ 和 scaler 的四个摘要，以下七处均与 P 一致：CNN 的 `data_audit.json`；GRU、Transformer 各自的 `source_provenance.json`；`M/reports/data_hashes.json`；`reports/cnn_ablation_audit_20261122/evidence.json`；Task03 的 `input_audit.json`；[第四次归档证据清单](fourth_plan_final_archive_20261123/evidence_manifest.json)。以下差异会影响复用或证据解读：

| 问题 | 核验结论与处理 |
|---|---|
| 旧文档时态 | `docs/data_protocol.md:17,58` 仍说“未来接入”“模型未训练”，只适用于 Day 01。当前四入口均做零基映射且已有训练结果。不要据此更改磁盘标签。 |
| 原件范围因环境而异 | `docs/gru_task03_protocol.md:3` 说历史 CPU 标准输出未取回；本机实际有对应 `02_training.log`，哈希及 30 轮记录一致。这不能补齐 GPU 服务器日志。A42 缺同期初始化、顺序指纹与 Last，不能证明原训练轨迹可逐步重放。 |
| 代码快照与发布版 | CNN 执行快照 `logs/cnn_baseline_seed42_20261119_run01/executed_train_source.py.txt` 比当前入口多一字节，两者各自匹配登记哈希，实查 Python 语法树相同。来源记录说明发布前去掉一处行尾空格。 |
| 清单绑定特定版本 | 第四次归档 `SHA256SUMS` 的 15 项中，6 项当前字节匹配、7 项按 LF 匹配，`README.md` 和 `PROGRESS.md` 在归档提交 `95f0047` 匹配。证据清单 92 个输入中 89 项当前匹配；Skill、Task03 协议及 `acceptance.md` 可在 `7a3dc52` 核回，后两项需按历史 CRLF 计。文档后续更新不等于数据漂移。 |
| 发布边界与旧档不同 | Git 仍跟踪 11 份历史 CPU 预测 CSV，[仓库审计](../docs/repository_audit_20261123.md)明确按旧档保留。新运行应按 [贡献规范](../CONTRIBUTING.md)将明细、日志与权重留在受控环境，不能照搬旧发布范围。 |

## 9. 后续 STFT 数据构建建议（未执行）

1. **先固定信号来源。** 为与旧基线可比，建议 Raw 直接沿用 P 中的标准化时域 `X`，STFT 优先从同一 `X[i]` 派生，明确标记为标准化信号的频谱。若问题要求物理单位谱，应按官方键回查九路文本，单列实验；不能把两者当作同一频谱，尤其直流分量会受去均值影响。
2. **一窗一对。** 仅沿单窗 128 点时间轴逐通道处理，保留九通道顺序，不跨窗拼接、补邻窗或沿通道轴变换。推荐显式定义时域 `[N,128,9]`、谱域 `[N,9,F,T]`；后者仅为建议布局。先构造联合样本，再按具体模型需要转置时域输入。
3. **只打乱一次。** 参考 [train_gru_task03.py](../scripts/train_gru_task03.py) 51–59 行将行号放入同一数据集的做法。返回两视图、同一个标签和身份键，训练共享同一采样器；验证和测试原序。缓存逐行保存 `sample_id`、split、行号、subject、原标签，写入前核对第 2 节摘要。缺键、重复、错序、标签不等或非有限值时停止，不靠重新排序补救。
4. **事前固定参数与对照。** 记录 50 Hz、窗函数及长度、帧移、FFT 长度、居中与填充、单边谱、幅度或功率、对数下限、轴序和库版本。只用训练数据开发、验证集选择，保留 Raw-only 对照。不得重拟合原时域参数；若另行批准谱域归一化，只能在最终训练集估计并另存，验证与测试只应用冻结值。
5. **新产物隔离。** 授权后使用新的版本标识和空输出目录，不写入 P 或旧运行。先验收样本数、成对键、逐行标签、受试者、通道及顺序，再核对批次。模型、处理参数和评价计划锁定后，才做预定的最终测试；不利用旧测试成绩筛选频谱或融合参数。

## 10. 尚未确认的信息

- **UNKNOWN｜外部完整性。** 来源记录中发布者 SHA-256 与 HTTP Content-Length 为空。可证本地 CRC、历史摘要及两次下载一致，不能代替发布者独立校验。
- **UNKNOWN｜服务器当前状态。** 未访问服务器，Mamba 与 Task03 未公开原件的现存路径、当前字节、可重载性及完整逐样本输出无法确认。没有把历史 PASS 当作本次重新执行。
- **UNKNOWN｜未记录行为。** 正式代码和档案支持验证选模、一次正式测试；不能从留存记录证明所有未归档尝试或人工决策均不存在。
- **UNKNOWN｜新分支规范。** 所查 `src/`、`scripts/`、`configs/`、`experiments/`、`docs/` 未见已冻结的 STFT 实现或配置。信号口径、具体参数、频点数与帧数、融合方案、缓存路径和实际效果均未确认。第 9 节为建议，不是既有事实或实验结果。
