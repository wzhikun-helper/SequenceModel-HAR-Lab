# 脚本索引

从项目根目录运行；完整命令和输出约定见[复现指南](../docs/reproducing_day01.md)。

## 数据流程

| 顺序 | 脚本 | 作用 |
| ---: | --- | --- |
| 1 | [day01_download_uci.py](day01_download_uci.py) | 官方下载、SHA-256、ZIP CRC与安全解压 |
| 2 | [day01_audit_uci.py](day01_audit_uci.py) | 信号/标签核验、受试者划分、训练集标准化、样本导出 |
| 3 | [fig01_day01_signals.py](fig01_day01_signals.py) | 读取实际窗口CSV，导出PNG/PDF/SVG |
| 4 | [verify_day01_data.py](verify_day01_data.py) | 从磁盘独立检查划分、参数和全部保存值 |

[day01_figure_style.py](day01_figure_style.py) 是绘图辅助模块，不是独立实验入口。[check_day01.ps1](check_day01.ps1) 是历史Windows环境检查脚本，其检查范围比数据流程依赖更广。

## 文档检查

```powershell
python -B scripts/check_public_docs.py
```

仅检查公开入口的本地链接、图片、元数据一致性和Python源码语法，不访问网络、不导入实验脚本、不读取原始数据、不写文件。

## 共享契约与轻量测试

[har_contracts.py](har_contracts.py)定义真实审计、磁盘验证和公开文档共用的形状、通道、人员、标签与标准化来源约束；仅使用标准库。

```sh
python -I -S -B -m unittest discover -s tests -v
```

合成测试不代表真实数据复现。[两层验证的范围与最新证据](../docs/verification.md)。

[compare_day01_runs.py](compare_day01_runs.py)读取两个已完成的真实运行，比较压缩包、划分、参数、三集合数组与图形，向全新报告目录写结果；不修改两个输入运行。

## Day 02 CNN最小工程

[day02_cnn_smoke.py](day02_cnn_smoke.py)复用Day 01有效训练产物，检查真实前向、一次反向和未训练checkpoint重载；不执行优化器更新。[模型](../src/har_lab/cnn.py) · [运行说明](../docs/day02_cnn.md)。需要CPU PyTorch，独立合成测试位于`tests_torch/`，未接入不含第三方依赖的轻量CI。

## CNN Baseline A正式训练

[train_cnn_baseline_a.py](train_cnn_baseline_a.py)分audit/preflight/train阶段，固定Day 01有效来源。[verify_cnn_baseline_a.py](verify_cnn_baseline_a.py)从预测独立复算；[fig02_cnn_baseline_a.py](fig02_cnn_baseline_a.py)读CSV绘图。[运行说明](../reports/cnn_baseline_seed42_20261119_run01/reproducibility.md)。

## GRU Baseline B

[train_gru_baseline.py](train_gru_baseline.py)集成预检查及正式训练，复用审计后的CNN种子/评价/选模逻辑；[verify_gru_baseline.py](verify_gru_baseline.py)复算保存预测，[fig03_gru_baseline.py](fig03_gru_baseline.py)读CSV生成图。[复现与审计前置条件](../reports/gru_baseline_seed42_20261121_run01/reproducibility.md)。

## Transformer Baseline C

[train_transformer_baseline.py](train_transformer_baseline.py)复用GRU loader/Adam和CNN评价/seed/选模函数；[verify_transformer_baseline.py](verify_transformer_baseline.py)复用保存预测复算并加固定buffer核验；[fig04_transformer_baseline.py](fig04_transformer_baseline.py)读CSV生成三图。[复现说明](../reports/transformer_baseline_seed42_20261122_run01/reproducibility.md)。不改旧基线入口。

## GRU Task03 GPU 三种子

[训练入口](train_gru_task03.py)执行已批准的三种子实验；[汇总与独立复算入口](report_gru_task03.py)读取已完成的运行、核验逐样本 logits 和指标，并生成比较图。执行前必须满足[Task03 协议](../docs/gru_task03_protocol.md)中的环境、冻结输入、干净 Git 工作区和准入记录要求。不要伪造或复用旧的 `admission.json`。

在已审核的完整克隆和 Linux CUDA 环境中，先按协议准备 `RUNS`、`FROZEN_DATA` 与本次准入记录：

```sh
python -B -u scripts/train_gru_task03.py --preflight "$RUNS/audit/gpu_preflight"
for seed in 42 43 44; do
  python -B -u scripts/train_gru_task03.py --seed "$seed" \
    --out "$RUNS/seed$seed" --admission "$RUNS/audit/admission.json"
done
python -B scripts/report_gru_task03.py "$RUNS" "$FROZEN_DATA" "$NEW_REPORT"
```

每次正式运行必须保存实际命令、stdout、起止时间、退出码、配置、训练历史、Best/Last 权重、测试预测和文件哈希。公开仓库只发布经审查的汇总与证据副本；原始权重和受控运行文件按协议留在实验环境。脚本的具体输入结构、输出清单和历史环境差异见 Task03 协议与[公开报告](../reports/gru_multiseed_task03_20261123/README.md)。

报告入口适用于已完成且原件可访问的运行。先校验全部种子，再把独立复算、图和新清单写入 `NEW_REPORT`；输入目录与旧报告保持只读。无服务器原件时可查 [60 项状态表](../reports/repository_organization_20261123/task03_evidence_status.csv) 了解公开核验范围。

## 历史归档工具

[archive_day01_20261028.py](archive_day01_20261028.py) 与 [prepare_day01_git_sync.py](prepare_day01_git_sync.py) 保留当日归档操作，使用固定日期、快照及独占输出目录，不属于可反复执行的通用数据API。阅读历史实现即可，不要为重新运行它们而删除已有成果。

## 第五次学习多视图实验

[公开复核](verify_fifth.py) 使用标准库核对 60 项字节和汇总统计，增加 `--local` 可核对可信原件中的 18 对权重、21 组测试及逐窗口预测。[STFT 构建与只读验证](lesson06_stft/build.py) · [配对加载器验证](verify_lesson06_dataloader.py)

[正式流水线](fifth_pipeline.py) · [历史训练入口](fifth.py) · [指标复算](fifth_analyze.py) · [图表](fifth_figures.py) · [报告生成](fifth_report.py)。训练与绘图入口固定使用历史路径，重新实验使用独立副本和新的配置及输出。分析支持 `--out` 写入新目录，报告生成支持 `--out`，其输入摘要对应当前归档结果。[数据、依赖、命令与输出约定](../reports/fifth_v1/README.md)
