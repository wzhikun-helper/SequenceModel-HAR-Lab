# 第五次学习｜项目 Skill 的一次真实使用

**本轮只读核查 PASS；训练当日原始提示留存 PARTIAL。** 这是交付阶段的复核，不是对历史对话的重建。项目留存的材料不能证明训练当日完整的 Codex 输入、答复和 Skill 自动加载情况。没有把讲义第 8.1 节示例、截取的历史请求或第四次学习记录充作原始训练提示。

## 可核查的实录

- [本次原始输入（UTF-8，含末尾换行）](codex_prompt.txt) · [Codex 最终原答](codex_answer.txt) · [三次调用与摘要](codex_receipt.json)
- 执行对象：[仅含 Git 公开文件的独立副本，3951d67](https://github.com/wzhikun-helper/SequenceModel-HAR-Lab/tree/3951d6769a5ddacb1d9f5a201653d5f11830708d)。成功调用开始时间 2026-12-19 05:20:18 UTC，Codex CLI 0.145.0。
- 命令为 `codex exec --ephemeral --sandbox read-only --json -m gpt-5.6-luna -`。最后一个 `-` 从标准输入读入所附提示。前两次对同一输入的调用因 `model_not_found` 返回 1，没有完成核查。第三次使用 CLI 目录所列模型，返回 0。
- 成功会话先读取[当时的 Skill](https://github.com/wzhikun-helper/SequenceModel-HAR-Lab/blob/3951d6769a5ddacb1d9f5a201653d5f11830708d/.agents/skills/uci-har-experiment-workflow/SKILL.md)，再读取[数据协议](../../docs/data_protocol.md)、[实验注册表](../../docs/experiment_registry.md)和[实验说明](../fifth_v1/README.md)。实际命令事件中只调用一次 `python -B -X utf8 scripts/verify_fifth.py`，结果如下。

```text
PUBLIC_PASS: 60 files, 15 chart sets, 21 runs, 439 epochs, 126 class rows, 14 paired comparisons
```

**核查者订正（不改原答）：** 原答把本地 `data/` 和 `outputs/fifth_v1/` 笼统并列。准确地说，前者保存原始输入、清单和缓存；测试预测文件是 `outputs/fifth_v1/formal/<Run ID>/predictions.csv`。该副本没有私人原件，Codex 的公开核查不等于逐样本复核。D 复用两份 Best，不另行训练。

## 与原项目衔接

- [现行项目 Skill](../../.agents/skills/uci-har-experiment-workflow/SKILL.md)沿用配对数据 → 单路 → 融合比较 → 报告 → 公开/本地分层核验的顺序。该会话按提示主动读 Skill，不证明宿主已自动注入完整指令。
- [第四次使用实录](../fourth_plan_final_archive_20261123/skill_usage.md)和[独立会话复核](../repository_organization_20261123/skill_verification.md)仅作历史索引，未改写旧记录。
- 另由本轮主会话在可信原件环境运行 `python -B -X utf8 scripts/verify_fifth.py --local`，核实 18 对 Best/Last、21 份结果、61,887 条预测、三组决策平均、439 条历史和八类事件。未执行训练或模型前向。未将包含本机环境信息的会话事件流、标准错误、权重或完整预测推到 GitHub。
