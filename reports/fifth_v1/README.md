# 第五次学习实验归档

本实验在固定受试者划分上比较同一惯性窗口的标准化时序与 STFT 对数幅值。R、I、C、Gpost、Gpre、X 各训练种子 42、43、44，共 18 次训练。D 复用对应种子的 R 和 I 最优检查点，完成三组等权概率平均。

## 报告与结果

[16 页中文 PDF](report.pdf) · [LaTeX 源码](report.tex) · [冻结实验流程](fifth_flow.drawio) · [60 项文件校验清单](SHA256SUMS) · [学习记录](../../learning_notes/fifth_v1.md)

Macro-F1 用百分比表示，标准差采用三个种子的样本标准差，`ddof=1`。

| 模型 | 方法 | 部署参数量 | 测试 Macro-F1 均值 ± 样本标准差（%） |
| --- | --- | ---: | ---: |
| R | 标准化时序单分支 | 95,558 | 94.191 ± 0.206 |
| I | STFT 单分支 | 95,974 | 94.740 ± 0.484 |
| C | 两分支 GAP 特征拼接 | 191,526 | 97.322 ± 0.603 |
| D | 独立单分支概率平均 | 191,532 | 98.154 ± 0.302 |
| Gpost | 全局汇聚后门控 | 223,654 | 97.216 ± 0.386 |
| Gpre | 四个粗粒度位置门控后汇聚 | 223,654 | 97.313 ± 0.735 |
| X | Raw 查询 STFT 的单向四头注意力 | 257,830 | 96.730 ± 0.229 |

C 相对 R、I 的平均差分别为 +3.132、+2.582 个百分点。D 相对 C 平均高 0.832 个百分点，验证集平均低 1.220 个百分点。Gpost、Gpre 相对 C 平均差分别为 −0.106、−0.010 个百分点。X 比 C 多 66,304 个参数，三个种子的测试 Macro-F1 均低于 C，平均差为 −0.592 个百分点。全部数值可从逐种子表和配对表复算。[逐种子结果](tables/runs.csv) · [三种子汇总](tables/summary.csv) · [14 组配对比较](tables/paired.csv)

三个种子共用一套受试者划分，官方测试集已有历史使用记录。STFT 由同一惯性信号确定性生成。结果适用于当前划分和训练条件。报告保留融合引入错误的案例，并说明注意力、门控及参数量变化的解释边界。[逐类指标](tables/classes.csv) · [混淆矩阵](tables/confusions.csv) · [纠错与引错统计](tables/events.csv)

## 数据与运行条件

训练、验证、官方测试分别包含 6037、1315、2947 个窗口，受试者互斥。复用既有训练集拟合的标准化参数。Raw 单窗形状为 `[128,9]`。STFT 使用 50 Hz、`n_fft=32`、窗长 32、步长 8、周期 Hann、中心反射填充、单边输出及无归一化，计算 `ln(abs(STFT)+1e-6)`，缓存为 float32 的 `[9,17,17]`。[数据协议](../../docs/data_protocol.md) · [STFT 配置](../../scripts/lesson06_stft/stft_config.json) · [Lesson 06 构建记录](../lesson06_stft_build_report.md) · [配对加载器验收](../lesson06_dataloader_report.md)

本次环境为 Windows、AMD Ryzen 7 5800H、Python 3.9.13、CPU PyTorch 2.0.1、NumPy 1.24.4，使用六线程。训练配置固定 Adam、学习率 0.001、批量 64、最多 30 轮和耐心 8。以验证 Macro-F1 最大、验证损失最小、较早轮次的顺序选模。全部 18 次选模锁定后执行预定测试。测试推理时间包括前向及 Softmax，以五个验证批预热，覆盖 2947 个测试窗口，读取和评分在计时区间外。D 的增量训练时间为零，两路基础模型的历史训练时间按种子相加后平均为 112.19 秒。[冻结配置](../../configs/fifth_v1.json)

Gpre Seed42 保存第 24 轮检查点后，在状态文件写入环节中断。恢复从该检查点继续至第 30 轮。439 条训练历史包含已保存的第 24 轮，控制台有 438 条轮次输出。公开历史表保留实际记录，当前本地核验同时检查检查点与恢复日志。[439 条历史](tables/history.csv)

## 来源与核验范围

提交 `eaaeb86` 冻结实验配置和流程图。18 份运行身份记录通过 SHA-256 关联实际配置、模型及训练入口，字节指纹如下。

| 文件 | SHA-256 |
| --- | --- |
| `configs/fifth_v1.json` | `020a6f0a79a67b5b9cd04167189ccdb9953589f16b0e52e73164beaadbb9606a` |
| `src/har_lab/fusion.py` | `c3c746ae9c720f0b2ab4925493e09f05da25a81a5ec740a8b5a973ca4e514cea` |
| `scripts/fifth.py` | `219551557ad4d7712603560ff973dd4b44da717a55cad980110ea66960c80b26` |
| 本地 STFT v1 的 `SHA256SUMS` | `5b9dd290a40c21aaa2b0a0d65a5c22b252b18adc749299f1bd20d89a35d83172` |

公开归档包含 60 项清单文件，覆盖 PDF、TeX、流程图、8 份汇总表与核验记录、15 组三格式图以及 3 张教学 SVG。公开检查复算混淆矩阵、逐类指标、三种子均值与样本标准差、配对差值、最佳轮和早停条件，同时逐项核对清单字节。本地检查另核对 18 对 Best/Last 权重、21 组测试结果、61,887 条预测、3 组 D 的精确概率平均、439 条历史及 8 类真实案例。[分析检查记录](tables/checks.json) · [复核脚本](../../scripts/verify_fifth.py)

原始数据、冻结数组、标准化参数、STFT 缓存、权重、逐窗口预测和机器日志保存在本地 `data/` 与 `outputs/fifth_v1/`。Lesson 06 的历史构建报告保留当时的本地相对路径。真实示例图使用数据集的标准化窗口及其派生时频表示。数据集采用 CC BY 4.0，数据来源与作者引用随报告提供。[UCI HAR 数据来源及许可](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) · [数据论文 DOI](https://doi.org/10.24432/C54S4K)

## 复核与复现

以下命令均从包含本归档的仓库根目录执行。仅使用标准库即可核对公开材料。

```sh
python -B -X utf8 scripts/verify_fifth.py
python -B scripts/check_public_docs.py
python -I -S -B -m unittest discover -s tests -v
```

具备本机可信历史原件及原 CPU 环境时，可执行本地核验。`--local` 读取已保存的权重、日志和预测，完成结果复算。

```sh
python -B -X utf8 scripts/verify_fifth.py --local
python -B -X utf8 scripts/lesson06_stft/build.py --version v1 --verify
python -B -X utf8 scripts/verify_lesson06_dataloader.py
python -B -X utf8 -m unittest discover -s tests_torch -v
```

完整模型测试使用合成数据，配对加载器的全量真实数据验收由 `verify_lesson06_dataloader.py` 执行。历史工程验收还记录了实际训练批的前向、梯度、参数更新和恢复检查。环境依赖包括 [CPU PyTorch 与 NumPy](../../requirements-cnn.txt)、[数据与绘图依赖](../../requirements-data.txt)，以及 pandas。当前复核依赖的精确版本由本地 closeout 回执保存。

重建数据先按 [Day 01 指南](../../docs/reproducing_day01.md) 获取官方数据并准备冻结 audit02 产物，再运行 `python -B -X utf8 scripts/lesson06_stft/build.py --version v1`，随后运行 `python -B -X utf8 scripts/verify_lesson06_dataloader.py --publish`。构建入口要求目标版本目录和报告路径均为新路径，`--version v2` 等参数可建立独立缓存。第五次实验入口固定引用历史 v1 的清单指纹，新构建会记录本次环境、时间和 Git 状态，其指纹需随新实验配置重新登记。

历史训练入口为 `scripts/fifth_audit.py`、`scripts/fifth_supplement.py`、`scripts/fifth.py smoke`、`scripts/fifth_resume_check.py` 和 `scripts/fifth_pipeline.py`。这些入口依次生成审计、真实训练批检查、拟合与重载、恢复检查、工程准入和正式运行。它们固定使用 `outputs/fifth_v1`。重新实验应在独立仓库副本中准备新的配置、输出目录和数据指纹，并保留新的运行身份。

重新分析已有可信预测时可指定全新输出目录。此命令中的分析过程会为固定示例执行一次模型前向。

```sh
python -B -X utf8 scripts/fifth_analyze.py --out outputs/fifth_v1_analysis_review
```

`fifth_figures.py` 固定从历史 `outputs/fifth_v1/analysis` 读取，并要求 `reports/fifth_v1/figures` 为新目录。`fifth_report.py` 通过输入摘要核对本次历史结果，支持 `--out` 写入含有 `figures/` 的新报告目录。已发布图表可复制到新目录后重新生成 TeX。

```sh
python -B -X utf8 scripts/fifth_report.py --out reports/fifth_v1_review
cd reports/fifth_v1_review
xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error report.tex
xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error report.tex
xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error report.tex
```

报告模板使用 Windows 宋体和微软雅黑。终稿三遍编译通过，16 页全部完成文本边界、页图渲染和字体嵌入检查，日志中缺字、未定义引用和溢出项均为零。PDF 编译时间等元数据可能使重编译字节变化，交付字节以本目录 `SHA256SUMS` 为准。
