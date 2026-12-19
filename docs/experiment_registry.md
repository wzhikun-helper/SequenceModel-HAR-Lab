# 实验注册表

本表登记历史 15 个独立训练运行，并在第五次学习节追加 18 次训练和三组决策融合，共 33 个独立训练运行及三组派生融合结果。历史运行结果以所链接的原始 `test_metrics.json` 为准。四个 Seed42 基线与 CNN 九组消融合并时共用 A42。Task03 GPU Seed42 和历史 CPU GRU B 分别计入。公开归档核对与私有原件覆盖分别记录，项目当前验收状态见 [PROGRESS](../PROGRESS.md)。

## 第五次学习多视图实验

本节登记 18 次独立训练和三组复用单分支权重的决策融合。配置与流程图冻结于 `eaaeb86`，训练身份由配置、模型和训练源码 SHA-256 关联。公开指标、检查点指纹与历史位于同源表中，本机原件通过 `scripts/verify_fifth.py --local` 核对。公开字节与统计通过 `scripts/verify_fifth.py` 核对。[完整归档与环境](../reports/fifth_v1/README.md) · [配置](../configs/fifth_v1.json) · [运行与权重指纹](../reports/fifth_v1/tables/runs.csv) · [历史](../reports/fifth_v1/tables/history.csv) · [分析检查](../reports/fifth_v1/tables/checks.json)

| 模型 | Seed | Run ID | 验证 Macro-F1（%） | 测试 Macro-F1（%） | 部署参数量 |
| --- | ---: | --- | ---: | ---: | ---: |
| R | 42 | `R_seed42` | 96.703 | 93.955 | 95,558 |
| I | 42 | `I_seed42` | 91.211 | 94.183 | 95,974 |
| C | 42 | `C_seed42` | 97.731 | 97.382 | 191,526 |
| D | 42 | `D_seed42` | 96.126 | 98.313 | 191,532 |
| Gpost | 42 | `Gpost_seed42` | 97.957 | 97.293 | 223,654 |
| Gpre | 42 | `Gpre_seed42` | 97.391 | 97.166 | 223,654 |
| X | 42 | `X_seed42` | 97.719 | 96.979 | 257,830 |
| R | 43 | `R_seed43` | 96.481 | 94.335 | 95,558 |
| I | 43 | `I_seed43` | 91.868 | 94.983 | 95,974 |
| C | 43 | `C_seed43` | 97.402 | 97.894 | 191,526 |
| D | 43 | `D_seed43` | 96.549 | 98.344 | 191,532 |
| Gpost | 43 | `Gpost_seed43` | 96.567 | 97.558 | 223,654 |
| Gpre | 43 | `Gpre_seed43` | 97.720 | 96.663 | 223,654 |
| X | 43 | `X_seed43` | 97.301 | 96.528 | 257,830 |
| R | 44 | `R_seed44` | 96.728 | 94.282 | 95,558 |
| I | 44 | `I_seed44` | 89.857 | 95.054 | 95,974 |
| C | 44 | `C_seed44` | 96.711 | 96.692 | 191,526 |
| D | 44 | `D_seed44` | 95.509 | 97.806 | 191,532 |
| Gpost | 44 | `Gpost_seed44` | 96.918 | 96.797 | 223,654 |
| Gpre | 44 | `Gpre_seed44` | 97.089 | 98.110 | 223,654 |
| X | 44 | `X_seed44` | 97.124 | 96.684 | 257,830 |

Run ID 对应本地 `outputs/fifth_v1/formal/<Run ID>`。R、I、C、Gpost、Gpre、X 各含 Best/Last 权重，D 关联同种子 R/I 的 Best。指标、历史和清单的公开核验与本机逐预测核验均由归档入口提供。

### 第五次学习讲义核对（沿用上述 Run ID）

[交付版](../reports/fifth_delivery/README.md)沿用 `3951d67` 全部结果，没有新增训练、选模或测试。讲义要求的 STFT 为 `9×9×29`，实际为 `9×17×17`；两侧编码器、Gpre 的局部配对与 X 的分类路径也存在差异。严格复现记为 **PARTIAL**。[要求与证据对照](../reports/fifth_delivery/CHECKLIST.md) · [七组结果和案例](../reports/fifth_delivery/report.pdf)

### 提交与核验范围

- `eaaeb86` 冻结配置与流程图；`3951d67` 归档实验；`9a041ffd` 增补[讲义桌面版](../reports/fifth_delivery/report.pdf)和[手机阅读版](../reports/fifth_delivery/mobile.pdf)。本轮整理沿用以上 21 个 Run ID，不按报告版本重复计数。
- 以验证 Macro-F1 选模。三种子共用同一受试者划分，官方测试集已有历史使用记录。[配对差值](../reports/fifth_v1/tables/paired.csv)描述固定划分的结果，不用于反选模型。
- [公开检查](verification.md)分别核验[实验清单](../reports/fifth_v1/SHA256SUMS)和[讲义交付清单](../reports/fifth_delivery/SHA256SUMS)。模型权重、缓存和逐样本预测只在本机复核。教学状态与下一版建议见[项目进度](../PROGRESS.md)。

## 四模型 Seed42

| 模型 | Accuracy | Macro-F1 | Loss | 参数量 | 设备 |
| --- | ---: | ---: | ---: | ---: | --- |
| CNN A | 89.7523% | 89.8202% | 0.290570 | 27,270 | CPU |
| GRU B | 91.8222% | 91.9444% | 0.255319 | 14,790 | CPU |
| Transformer C | 88.0896% | 88.0326% | 0.425905 | 34,502 | CPU |
| Mamba D | 88.7004% | 88.8610% | 0.379041 | 33,670 | RTX 3090 |

相同的 2,947 个官方测试窗口，训练和验证受试者与测试集隔离，标准化只在训练集拟合。前三组使用 CPU，Mamba 使用 RTX 3090。GRU 在本次四个具体运行中 Macro-F1 最高。设备与计时口径不同，无法直接比较架构速度；一个种子不足以建立模型家族的一般排名。[四模型原档案](../experiments/mamba_baseline_d_seed42_20261122/reports/four_model_comparison.md)

## CNN 三种子消融

Macro-F1 用百分比，样本标准差和配对差值用百分点（pp）。

| 组别 | Seed42 | Seed43 | Seed44 | 均值 | 样本 SD |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 89.8202 | 88.5241 | 90.0424 | 89.4623 | 0.8200 |
| B | 89.7161 | 91.1212 | 89.5221 | 90.1198 | 0.8726 |
| C | 89.6185 | 92.1449 | 88.6817 | 90.1484 | 1.7914 |

A 为原 CNN，B 为 CNN+SE，C 为等参数量残差 MLP。B−A 按 Seed42、43、44 为 −0.1041、+2.5970、−0.5204 pp，平均 +0.6575 pp。B−C 为 +0.0976、−1.0238、+0.8404 pp，平均 −0.0286 pp。SE 的稳定独立收益证据不足。A42 复用历史指标，其初始权重和顺序指纹为事后重建；B42 和 C42 存有同期记录。[九组结果](../reports/cnn_ablation_20261122/results.csv) · [配对 CSV](../reports/cnn_ablation_20261122/paired.csv) · [Seed42 复算与重建](../reports/cnn_ablation_20261122/independent_seed42.json)

## GRU Task03 GPU 三种子

| Seed | Accuracy | Macro-F1 | Loss |
| --- | ---: | ---: | ---: |
| 42 | 91.2793% | 91.3919% | 0.362237 |
| 43 | 89.7523% | 89.8447% | 0.313432 |
| 44 | 90.7024% | 90.7504% | 0.352929 |
| 均值 | 90.5780% | 90.6623% | 0.342866 |

样本标准差为 Accuracy 0.7711 pp、Macro-F1 0.7774 pp、Loss 0.025912。SITTING 在三组中均为最低 F1。三个种子使用相同受试者划分，结果衡量该划分下的训练波动；历史 CPU GRU 与本组的环境和软件不同。[Task03 汇总](../reports/gru_multiseed_task03_20261123/summary.json) · [实际环境](../reports/gru_multiseed_task03_20261123/input_audit.json)

Task03 公开副本与服务器原件的差别逐项列于 [60 项证据状态表](../reports/repository_organization_20261123/task03_evidence_status.csv)。公开副本 18 项匹配，服务器原件 42 项仍为 PARTIAL。

## 逐运行证据

Git 列固定的是归档提交。运行时源码或预备提交以该行 SHA-256／报告所记录的实际来源为准。Task03 的 `task03/seedNN` 是按公开种子目录和原运行布局登记的定位名。权重均保留在受控本地环境。**PARTIAL** 表示本次公开仓库核验缺少未公开原件，不否定各行的指标核对或历史重载／复算记录。Mamba 与 Task03 的逐样本服务器原件当前未重新获取；Task03 清单 60 项中 18 项可由公开副本复核，42 项仍据服务器历史记录。A42 的历史训练缺少同期初始化与顺序指纹及 Last 权重。

| 实验 | Run ID | Seed | Git | 配置 | 训练历史 | 测试指标 | 独立复算 | Checkpoint | 哈希 | 报告 | 设备／环境 | 完整性 |
| --- | --- | ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CNN A | `cnn_baseline_seed42_20261119_run01` | 42 | [8989ed4](https://github.com/wzhikun-helper/SequenceModel-HAR-Lab/commit/8989ed46dda08e4c83c9088151eb1e6f547fbaf4) | [配置](../reports/cnn_baseline_seed42_20261119_run01/config.json) | [历史](../reports/cnn_baseline_seed42_20261119_run01/training_history.csv) | [指标](../reports/cnn_baseline_seed42_20261119_run01/test_metrics.json) | [复算](../reports/cnn_baseline_seed42_20261119_run01/independent_result_verification.json) | [重载](../reports/cnn_baseline_seed42_20261119_run01/checkpoint_reload_verification.json) | [SHA-256](../reports/cnn_baseline_seed42_20261119_run01/source_provenance.json) | [报告](../reports/cnn_baseline_seed42_20261119_run01/execution_report.md) | [CPU](../reports/cnn_baseline_seed42_20261119_run01/environment.json) | PARTIAL |
| GRU B | `gru_baseline_seed42_20261121_run01` | 42 | [d2fbdfc](https://github.com/wzhikun-helper/SequenceModel-HAR-Lab/commit/d2fbdfc5d9f07fd3a382de7a5ad45235c73b6020) | [配置](../reports/gru_baseline_seed42_20261121_run01/config.json) | [历史](../reports/gru_baseline_seed42_20261121_run01/training_history.csv) | [指标](../reports/gru_baseline_seed42_20261121_run01/test_metrics.json) | [复算](../reports/gru_baseline_seed42_20261121_run01/independent_verification.json) | [重载](../reports/gru_baseline_seed42_20261121_run01/checkpoint_reload_verification.json) | [SHA-256](../reports/gru_baseline_seed42_20261121_run01/source_provenance.json) | [报告](../reports/gru_baseline_seed42_20261121_run01/execution_report.md) | [CPU](../reports/gru_baseline_seed42_20261121_run01/environment.json) | PARTIAL |
| Transformer C | `transformer_baseline_seed42_20261122_run01` | 42 | [705cb6d](https://github.com/wzhikun-helper/SequenceModel-HAR-Lab/commit/705cb6dbc18fe77ef5ee0d34089b529590e25461) | [配置](../reports/transformer_baseline_seed42_20261122_run01/config.json) | [历史](../reports/transformer_baseline_seed42_20261122_run01/training_history.csv) | [指标](../reports/transformer_baseline_seed42_20261122_run01/test_metrics.json) | [复算](../reports/transformer_baseline_seed42_20261122_run01/independent_verification.json) | [重载](../reports/transformer_baseline_seed42_20261122_run01/checkpoint_reload_verification.json) | [SHA-256](../reports/transformer_baseline_seed42_20261122_run01/source_provenance.json) | [报告](../reports/transformer_baseline_seed42_20261122_run01/execution_report.md) | [CPU](../reports/transformer_baseline_seed42_20261122_run01/environment.json) | PARTIAL |
| Mamba D | `mamba_baseline_d_seed42_20261122` | 42 | [982db1f](https://github.com/wzhikun-helper/SequenceModel-HAR-Lab/commit/982db1f050074549916fe0509339c5b57f5c22db) | [配置](../experiments/mamba_baseline_d_seed42_20261122/configs/seed42.json) | [历史](../experiments/mamba_baseline_d_seed42_20261122/reports/training_history.csv) | [指标](../experiments/mamba_baseline_d_seed42_20261122/reports/test_metrics.json) | [复算](../experiments/mamba_baseline_d_seed42_20261122/reports/independent_verification.json) | [重载](../experiments/mamba_baseline_d_seed42_20261122/reports/checkpoint_reload.json) | [SHA-256](../experiments/mamba_baseline_d_seed42_20261122/audit/checkpoints.json) | [报告](../experiments/mamba_baseline_d_seed42_20261122/README.md) | [RTX 3090](../experiments/mamba_baseline_d_seed42_20261122/reports/runtime.json) | PARTIAL |
| CNN 消融 B | `cnn_ablation_B_seed42_20261122_run01` | 42 | [8c08911](https://github.com/wzhikun-helper/SequenceModel-HAR-Lab/commit/8c08911e326466391777539f1ee54cd507b8a3aa) | [配置](../reports/cnn_ablation_20261122/cnn_ablation_B_seed42_20261122_run01/config.json) | [历史](../reports/cnn_ablation_20261122/cnn_ablation_B_seed42_20261122_run01/training_history.csv) | [指标](../reports/cnn_ablation_20261122/cnn_ablation_B_seed42_20261122_run01/test_metrics.json) | [复算](../reports/cnn_ablation_20261122/independent_seed42.json) | [重载](../reports/cnn_ablation_20261122/cnn_ablation_B_seed42_20261122_run01/checkpoint_reload_verification.json) | [SHA-256](../reports/cnn_ablation_20261122/cnn_ablation_B_seed42_20261122_run01/provenance.json) | [报告](../reports/cnn_ablation_20261122/README.md) | [CPU](../reports/cnn_ablation_20261122/reproducibility.md) | PARTIAL |
| CNN 消融 C | `cnn_ablation_C_seed42_20261122_run01` | 42 | [8c08911](https://github.com/wzhikun-helper/SequenceModel-HAR-Lab/commit/8c08911e326466391777539f1ee54cd507b8a3aa) | [配置](../reports/cnn_ablation_20261122/cnn_ablation_C_seed42_20261122_run01/config.json) | [历史](../reports/cnn_ablation_20261122/cnn_ablation_C_seed42_20261122_run01/training_history.csv) | [指标](../reports/cnn_ablation_20261122/cnn_ablation_C_seed42_20261122_run01/test_metrics.json) | [复算](../reports/cnn_ablation_20261122/independent_seed42.json) | [重载](../reports/cnn_ablation_20261122/cnn_ablation_C_seed42_20261122_run01/checkpoint_reload_verification.json) | [SHA-256](../reports/cnn_ablation_20261122/cnn_ablation_C_seed42_20261122_run01/provenance.json) | [报告](../reports/cnn_ablation_20261122/README.md) | [CPU](../reports/cnn_ablation_20261122/reproducibility.md) | PARTIAL |
| CNN 消融 A | `cnn_ablation_A_seed43_20261122_run01` | 43 | [8c08911](https://github.com/wzhikun-helper/SequenceModel-HAR-Lab/commit/8c08911e326466391777539f1ee54cd507b8a3aa) | [配置](../reports/cnn_ablation_20261122/cnn_ablation_A_seed43_20261122_run01/config.json) | [历史](../reports/cnn_ablation_20261122/cnn_ablation_A_seed43_20261122_run01/training_history.csv) | [指标](../reports/cnn_ablation_20261122/cnn_ablation_A_seed43_20261122_run01/test_metrics.json) | [复算](../reports/cnn_ablation_20261122/independent_seed43.json) | [重载](../reports/cnn_ablation_20261122/cnn_ablation_A_seed43_20261122_run01/checkpoint_reload_verification.json) | [SHA-256](../reports/cnn_ablation_20261122/cnn_ablation_A_seed43_20261122_run01/provenance.json) | [报告](../reports/cnn_ablation_20261122/README.md) | [CPU](../reports/cnn_ablation_20261122/reproducibility.md) | PARTIAL |
| CNN 消融 B | `cnn_ablation_B_seed43_20261122_run01` | 43 | [8c08911](https://github.com/wzhikun-helper/SequenceModel-HAR-Lab/commit/8c08911e326466391777539f1ee54cd507b8a3aa) | [配置](../reports/cnn_ablation_20261122/cnn_ablation_B_seed43_20261122_run01/config.json) | [历史](../reports/cnn_ablation_20261122/cnn_ablation_B_seed43_20261122_run01/training_history.csv) | [指标](../reports/cnn_ablation_20261122/cnn_ablation_B_seed43_20261122_run01/test_metrics.json) | [复算](../reports/cnn_ablation_20261122/independent_seed43.json) | [重载](../reports/cnn_ablation_20261122/cnn_ablation_B_seed43_20261122_run01/checkpoint_reload_verification.json) | [SHA-256](../reports/cnn_ablation_20261122/cnn_ablation_B_seed43_20261122_run01/provenance.json) | [报告](../reports/cnn_ablation_20261122/README.md) | [CPU](../reports/cnn_ablation_20261122/reproducibility.md) | PARTIAL |
| CNN 消融 C | `cnn_ablation_C_seed43_20261122_run01` | 43 | [8c08911](https://github.com/wzhikun-helper/SequenceModel-HAR-Lab/commit/8c08911e326466391777539f1ee54cd507b8a3aa) | [配置](../reports/cnn_ablation_20261122/cnn_ablation_C_seed43_20261122_run01/config.json) | [历史](../reports/cnn_ablation_20261122/cnn_ablation_C_seed43_20261122_run01/training_history.csv) | [指标](../reports/cnn_ablation_20261122/cnn_ablation_C_seed43_20261122_run01/test_metrics.json) | [复算](../reports/cnn_ablation_20261122/independent_seed43.json) | [重载](../reports/cnn_ablation_20261122/cnn_ablation_C_seed43_20261122_run01/checkpoint_reload_verification.json) | [SHA-256](../reports/cnn_ablation_20261122/cnn_ablation_C_seed43_20261122_run01/provenance.json) | [报告](../reports/cnn_ablation_20261122/README.md) | [CPU](../reports/cnn_ablation_20261122/reproducibility.md) | PARTIAL |
| CNN 消融 A | `cnn_ablation_A_seed44_20261122_run01` | 44 | [8c08911](https://github.com/wzhikun-helper/SequenceModel-HAR-Lab/commit/8c08911e326466391777539f1ee54cd507b8a3aa) | [配置](../reports/cnn_ablation_20261122/cnn_ablation_A_seed44_20261122_run01/config.json) | [历史](../reports/cnn_ablation_20261122/cnn_ablation_A_seed44_20261122_run01/training_history.csv) | [指标](../reports/cnn_ablation_20261122/cnn_ablation_A_seed44_20261122_run01/test_metrics.json) | [复算](../reports/cnn_ablation_20261122/independent_seed44.json) | [重载](../reports/cnn_ablation_20261122/cnn_ablation_A_seed44_20261122_run01/checkpoint_reload_verification.json) | [SHA-256](../reports/cnn_ablation_20261122/cnn_ablation_A_seed44_20261122_run01/provenance.json) | [报告](../reports/cnn_ablation_20261122/README.md) | [CPU](../reports/cnn_ablation_20261122/reproducibility.md) | PARTIAL |
| CNN 消融 B | `cnn_ablation_B_seed44_20261122_run01` | 44 | [8c08911](https://github.com/wzhikun-helper/SequenceModel-HAR-Lab/commit/8c08911e326466391777539f1ee54cd507b8a3aa) | [配置](../reports/cnn_ablation_20261122/cnn_ablation_B_seed44_20261122_run01/config.json) | [历史](../reports/cnn_ablation_20261122/cnn_ablation_B_seed44_20261122_run01/training_history.csv) | [指标](../reports/cnn_ablation_20261122/cnn_ablation_B_seed44_20261122_run01/test_metrics.json) | [复算](../reports/cnn_ablation_20261122/independent_seed44.json) | [重载](../reports/cnn_ablation_20261122/cnn_ablation_B_seed44_20261122_run01/checkpoint_reload_verification.json) | [SHA-256](../reports/cnn_ablation_20261122/cnn_ablation_B_seed44_20261122_run01/provenance.json) | [报告](../reports/cnn_ablation_20261122/README.md) | [CPU](../reports/cnn_ablation_20261122/reproducibility.md) | PARTIAL |
| CNN 消融 C | `cnn_ablation_C_seed44_20261122_run01` | 44 | [8c08911](https://github.com/wzhikun-helper/SequenceModel-HAR-Lab/commit/8c08911e326466391777539f1ee54cd507b8a3aa) | [配置](../reports/cnn_ablation_20261122/cnn_ablation_C_seed44_20261122_run01/config.json) | [历史](../reports/cnn_ablation_20261122/cnn_ablation_C_seed44_20261122_run01/training_history.csv) | [指标](../reports/cnn_ablation_20261122/cnn_ablation_C_seed44_20261122_run01/test_metrics.json) | [复算](../reports/cnn_ablation_20261122/independent_seed44.json) | [重载](../reports/cnn_ablation_20261122/cnn_ablation_C_seed44_20261122_run01/checkpoint_reload_verification.json) | [SHA-256](../reports/cnn_ablation_20261122/cnn_ablation_C_seed44_20261122_run01/provenance.json) | [报告](../reports/cnn_ablation_20261122/README.md) | [CPU](../reports/cnn_ablation_20261122/reproducibility.md) | PARTIAL |
| GRU Task03 | `task03/seed42` | 42 | [7a3dc52](https://github.com/wzhikun-helper/SequenceModel-HAR-Lab/commit/7a3dc521cbe31011be89e215177c135cebe410ce) | [配置](../reports/gru_multiseed_task03_20261123/seed42/config.yaml) | [历史](../reports/gru_multiseed_task03_20261123/seed42/training_history.csv) | [指标](../reports/gru_multiseed_task03_20261123/seed42/test_metrics.json) | [复算](../reports/gru_multiseed_task03_20261123/seed42/independent_verification.json) | [Best/Last](../reports/gru_multiseed_task03_20261123/seed42/training_result.json) | [SHA-256](../reports/gru_multiseed_task03_20261123/seed42/SHA256SUMS) | [报告](../reports/gru_multiseed_task03_20261123/README.md) | [RTX 3090](../reports/gru_multiseed_task03_20261123/input_audit.json) | PARTIAL |
| GRU Task03 | `task03/seed43` | 43 | [7a3dc52](https://github.com/wzhikun-helper/SequenceModel-HAR-Lab/commit/7a3dc521cbe31011be89e215177c135cebe410ce) | [配置](../reports/gru_multiseed_task03_20261123/seed43/config.yaml) | [历史](../reports/gru_multiseed_task03_20261123/seed43/training_history.csv) | [指标](../reports/gru_multiseed_task03_20261123/seed43/test_metrics.json) | [复算](../reports/gru_multiseed_task03_20261123/seed43/independent_verification.json) | [Best/Last](../reports/gru_multiseed_task03_20261123/seed43/training_result.json) | [SHA-256](../reports/gru_multiseed_task03_20261123/seed43/SHA256SUMS) | [报告](../reports/gru_multiseed_task03_20261123/README.md) | [RTX 3090](../reports/gru_multiseed_task03_20261123/input_audit.json) | PARTIAL |
| GRU Task03 | `task03/seed44` | 44 | [7a3dc52](https://github.com/wzhikun-helper/SequenceModel-HAR-Lab/commit/7a3dc521cbe31011be89e215177c135cebe410ce) | [配置](../reports/gru_multiseed_task03_20261123/seed44/config.yaml) | [历史](../reports/gru_multiseed_task03_20261123/seed44/training_history.csv) | [指标](../reports/gru_multiseed_task03_20261123/seed44/test_metrics.json) | [复算](../reports/gru_multiseed_task03_20261123/seed44/independent_verification.json) | [Best/Last](../reports/gru_multiseed_task03_20261123/seed44/training_result.json) | [SHA-256](../reports/gru_multiseed_task03_20261123/seed44/SHA256SUMS) | [报告](../reports/gru_multiseed_task03_20261123/README.md) | [RTX 3090](../reports/gru_multiseed_task03_20261123/input_audit.json) | PARTIAL |
