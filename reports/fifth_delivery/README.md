# 第五次学习｜讲义对照交付版

[中文 PDF](report.pdf) · [窄屏 PDF](mobile.pdf) · [完成清单](CHECKLIST.md) · [项目 Skill 实录](skill_usage.md) · [排版核验](layout.json) · [SHA-256](SHA256SUMS)

这是 [3951d67 原实验](../fifth_v1/README.md) 的增量交付。**没有按老师指定结构重新训练。** 已有七行实际实验完成，但 STFT、两侧编码器、G前和 X 不等同于讲义版本。第 01–02 节列明差异，不补造调整依据。第 03 节看两个训练样本；第 05–06 节查结果；第 07–08 节核对坐站误判；第 09–12 节逐项回答八题。两种 PDF 正文共用一份源码。

## 证据入口

- [数据协议](../../docs/data_protocol.md) · [UCI 数据集与许可](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) · [下载记录](../day01_data_20261026_run02/download_provenance.json) · [STFT 参数](../../scripts/lesson06_stft/stft_config.json) · [频谱实现](../../scripts/lesson06_stft/spectrum.py) · [配对验收](../lesson06_dataloader_report.md)
- [实验注册表](../../docs/experiment_registry.md) · [配置](../../configs/fifth_v1.json) · [模型](../../src/har_lab/fusion.py) · [历史运行入口](../../scripts/fifth_pipeline.py) · [原实验的依赖、执行命令和 60 项清单](../fifth_v1/README.md)
- [三种子汇总](../fifth_v1/tables/summary.csv) · [逐运行指标和指纹](../fifth_v1/tables/runs.csv) · [逐轮记录](../fifth_v1/tables/history.csv) · [配对差](../fifth_v1/tables/paired.csv) · [原始 16 页研究报告](../fifth_v1/report.pdf)
- [学习记录](../../learning_notes/fifth_v1.md) · [项目工作流](../../.agents/skills/uci-har-experiment-workflow/SKILL.md) · [项目组织借鉴](../../docs/project_organization_references.md)

## 不执行训练的核验

在仓库根目录执行。第一条检查原归档，第二条检查本次独立交付包，第三条检查项目公开文档。无需训练数据。

```sh
python -B -X utf8 scripts/verify_fifth.py
python -B -X utf8 reports/fifth_delivery/verify.py
python -B scripts/check_public_docs.py
```

可信原件环境另执行 `python -B -X utf8 scripts/verify_fifth.py --local`，不对窗口做模型前向。项目实际训练保留 `outputs/fifth_v1/formal/<Run ID>/`，如 `C_seed42`。`predictions.csv` 含身份、标签、预测、正确标记和六类概率，`test.json` 含测试指标；`data/` 只保存输入、缓存与清单。原始数据、权重、完整预测和原始日志按原约定本地留存，不随公开仓库发布。

**权重重载：** 先按 `runs.csv`、`complete.json` 和 `test.json` 核实来源与 SHA-256，绝不加载不可信检查点。对每个可训练模型调用 `build_model(kind, seed)`，在 CPU 读取 `best.pt` 的 `model` 字段，以 `strict=True` 加载，再设为 `eval()`。逐张量比较 `last.pt` 中的 `best_model`，核查轮次与有限值。恢复训练才涉及 Last 的优化器与随机状态，本次不恢复。D 用同种子的 R、I 两份 Best，按 R 后 I 的顺序交给 `build_model('D', seed, parents)`，复用同类概率的等权平均。参见 [run_check](../../scripts/fifth_analyze.py) 及[原评价入口](../../scripts/fifth.py)；不要为复核直接运行整条训练或测试流程。

## 可编辑源文件与重建

[主源](report.tex) · [窄屏入口](mobile.tex) · [汇总](overview.tex) · [结果表](results.tex) · [案例](cases.tex) · [八题](answers.tex) · [归档说明](audit.tex) · [调用说明](codex_status.tex) · [样本图源](render_views.py)。Windows 下需 XeLaTeX、ctex、宋体及黑体。将本目录的 `.tex` 与 `views/` 复制到空目录，在副本中分别将两条命令各运行三遍，勿在归档目录原地编译：

```sh
xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error report.tex
xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error mobile.tex
```

公开 PDF 图可以直接编译。仅有可信缓存时，才可在仓库根目录用 `python -B reports/fifth_delivery/render_views.py outputs/fifth_delivery_new_views` 绘图至不存在的新目录。该脚本校验输入、身份和同通道谱值，原始信号不导出为表。编译时间等元数据会影响重建 PDF 字节，发布物请以清单校验。

下一步仅为学生核对结论、提供已有笔记或确认观看情况；不启动新实验或下一阶段。
