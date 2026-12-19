# 项目进度

当前提交范围：第五次学习的教师审阅材料与公开复核。运行编号及来源见[注册表](docs/experiment_registry.md#第五次学习多视图实验)，变更沿革见[更新记录](CHANGELOG.md)。

## 第五次学习多视图实验

| 项目 | 状态与范围 | 查阅 |
| --- | --- | --- |
| 七组结果 | 已归档。六种结构 × 三个种子，共 18 次独立训练；D 复用同种子 R/I 的最佳检查点，另有三组派生结果 | [原实验](reports/fifth_v1/README.md) · [逐运行表](reports/fifth_v1/tables/runs.csv) |
| 结果解读 | D 相对 C 的测试 Macro-F1 平均高 0.832 个百分点，验证均值低 1.220 个百分点。种子共享划分，官方测试集有历史使用记录 | [配对表](reports/fifth_v1/tables/paired.csv) |
| 讲义严格复现 | **PARTIAL**。实际 STFT 为 `9×17×17`，讲义为 `9×9×29`，编码器、Gpre 与 X 也有差异。没有据此重新训练 | [完成清单](reports/fifth_delivery/CHECKLIST.md) |
| 提交材料 | 14 页桌面版和 28 页手机阅读版共用正文，保留 16 页实验原版。八题已有材料覆盖，个人结论待学生核对 | [桌面版](reports/fifth_delivery/report.pdf) · [手机版](reports/fifth_delivery/mobile.pdf) · [原版](reports/fifth_v1/report.pdf) |
| 公开核验 | 分开检查 60 项实验归档与 30 项讲义交付文件。只复算公开数据，不验证私人权重或重新渲染 PDF | [核验范围](docs/verification.md) · [工作流](.github/workflows/fifth-public.yml) |
| 本地原件 | 已有核验记录覆盖 18 对 Best/Last、61,887 条预测、439 条训练历史和 8 类案例。原件不随仓库分发 | [实验复核说明](reports/fifth_v1/README.md) |
| 项目 Skill | 交付期只读核查有实录。训练当日完整输入、输出及自动加载证据为 **PARTIAL** | [核查实录](reports/fifth_delivery/skill_usage.md) |

### 学习记录的边界

- 科研专题 17–20：学生仅确认已预习，详细笔记待归档。[现有记录](learning_notes/fifth_v1.md)
- 多模态专题 05、06、07：观看情况分别待确认。第六次 AutoResearch 未启动。

### 下一版本建议（未实施）

1. **固定路径**：将历史流水线和绘图脚本使用的固定输入、输出路径改为新版本的显式参数。目标目录已存在时拒绝覆盖。
2. **缓存文件**：将归档复核阶段的逐文件校验前移到新运行准入和恢复时，同时核对清单指纹与缓存实际字节，不能只检查清单文件本身。
3. **准入身份**：新版本将准入证据与配置、数据清单、加载器、模型和训练入口的联合身份绑定；任一项变化应重新验收。
4. **新实验配置**：为不同划分、表示和架构使用独立版本配置与 Run ID，分离配置解析和执行。以上均不修改 v1 源码、配置、缓存或运行记录。

## 历史学习与证据缺口

| 维度 | 当前状态 | 依据 |
| --- | --- | --- |
| 实验执行 | 数据实践、四模型 Seed42、CNN 九组配对（复用 A42）、Task03 GRU GPU 三种子已完成 | [数据审计与全部运行](reports/README.md) |
| 工程验收 | 原始运行中的阶段检查、历史测试及独立复算有档案。轻量 CI 的覆盖范围单列 | [轻量和真实数据复现](docs/verification.md) · [Task03 工程验收](reports/gru_multiseed_task03_20261123/acceptance.md) |
| 学习验收 | Day 01 12/12、Day 02 Lesson 01–02 理论通过；第四次规划 48/48 与 Task03 结果理解通过据教师反馈登记 | [Day 01 问答](learning_notes/day01/questions_01_12.md) · [Day 02 记录](learning_notes/day02/README.md) · [最终学习记录](learning_notes/fourth_plan_final_archive.md) |
| 逐题证据 | PARTIAL。原题与答案 48/48 已映射；历史逐题对话、原始批改及复测覆盖不全 | [台账](reports/fourth_plan_final_archive_20261123/question_mapping.csv) · [勘误](docs/fourth_plan_archive_errata.md) |
| 第四次报告归档 | 已发布 13 页中文 LaTeX/PDF，归档时逐页检查并校验 SHA-256 | [最终归档](reports/fourth_plan_final_archive_20261123/README.md) |
| Task03 服务器原件 | PARTIAL。60 项中 18 项公开副本可复核，42 项未独立重算；权重哈希与公开清单已交叉核对 | [证据清单](reports/fourth_plan_final_archive_20261123/evidence_manifest.json) |
| Skill | 显式读取、真实报告生成和 Task03 训练使用有记录。全新会话自动加载完整指令仍未证实（PARTIAL） | [报告调用](reports/fourth_plan_final_archive_20261123/skill_usage.md) · [Task03 使用记录](reports/gru_multiseed_task03_20261123/skill.md) |

## 后续研究备选（未启动）

1. 预先固定新受试者划分、种子和评价准则，再检验跨划分稳定性。
2. 按受试者整理坐站错分并追踪错误来源。
3. 用共同硬件、精度、框架和计时边界比较成本，另行记录模型容量。

## 历史原件复核

[项目治理核验](reports/repository_organization_20261123/acceptance.md) · [PR #1 交付清单](reports/repository_organization_20261123/final_release_checklist.md)

Task03 清单已逐项登记，18 个公开 Git 文件的哈希均匹配，42 个服务器原件仍为 PARTIAL。[60 项状态表](reports/repository_organization_20261123/task03_evidence_status.csv)

48 题历史原件重新分级为 0 FULL、9 PARTIAL、39 MISSING。总评 48/48 维持历史登记。[逐题状态表](reports/repository_organization_20261123/question_mapping.csv)

独立新会话已验证 Skill 元数据自动发现，并执行只读核验。全文由会话主动读取，完整指令自动注入仍为 PARTIAL。[实际会话复核](reports/repository_organization_20261123/skill_verification.md)
