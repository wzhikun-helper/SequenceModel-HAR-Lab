# 核验范围与环境

## 第五次学习：公开文件与统计

按[首页命令](../README.md#三分钟快速复核)克隆 `experiment/fifth-har-v1`。在仓库根目录执行以下两条命令，只使用 Python 标准库，无需安装依赖或提供 `data/`、`outputs/`。

```sh
python -I -S -B -X utf8 scripts/verify_fifth.py
python -I -S -B -X utf8 reports/fifth_delivery/verify.py
```

[第五次公开核验工作流](../.github/workflows/fifth-public.yml)在向实验分支或 `main` 推送时以及 PR 检查时运行。工作流进入默认分支后，还可手动触发。两个作业独立检出，使用只读权限、Python 3.11 和禁用第三方包的模式，结束时检查工作树。

| 成功标记 | 核验对象 | 不包含 |
| --- | --- | --- |
| `PUBLIC_PASS` | [60 项清单](../reports/fifth_v1/SHA256SUMS)、21 组结果、439 条历史、126 行逐类数据、14 组配对比较和 15 组图 | 原始窗口、缓存、权重、逐样本推理 |
| `DELIVERY_PASS` | [30 项清单](../reports/fifth_delivery/SHA256SUMS)、53 行数值、八题、五对样本图、既有排版和 Skill 核查记录 | 重编译 PDF、重新渲染、判断学生掌握程度或确认严格复现 |

公开核验成功不代表讲义结构复现通过。差异以[讲义清单](../reports/fifth_delivery/CHECKLIST.md)为准。只有在可信本机原件环境中才可使用 `scripts/verify_fifth.py --local`，不可对不可信的检查点执行该命令。

### 依赖边界

- 第五次两个公开作业与标准库契约测试均不使用 PyTorch。文档检查还需要 Git 和完整工作树。
- 本机合成测试与原件核验使用 Windows、Python 3.9.13、CPU PyTorch 2.0.1+cpu、NumPy 1.24.4、Matplotlib 3.7.5、Pillow 9.5.0、pandas 2.0.3、PyYAML 6.0.2。参见 [CPU 快照](../requirements-cnn.txt)与[数据依赖快照](../requirements-data.txt)。两份历史清单不是完整锁文件，均未列 pandas 和 PyYAML；这些版本描述本次验收环境，不改写训练时的依赖记录。
- 下文 `tests_torch` 全套测试使用合成输入，另含 Task03 报告测试。单独运行 Task03 报告作业不需要 PyTorch。

## 历史检查：轻量 CI 与真实数据复现

CI 通过不代表重新下载、处理或完整验证了 UCI HAR 数据。

| 验证层 | 实际执行内容 | 不覆盖的范围 |
| --- | --- | --- |
| 轻量CI | 公开文档链接、图片与元数据校验、注册表字段、双语首页指标与原始 JSON 对照、跟踪边界、源码语法及 25 个合成契约单元测试 | 不下载数据、不拟合真实参数、不验证真实数组、不训练模型 |
| 独立环境完整复现 | 新venv安装文档依赖、新ID官方下载、真实数据审计/标准化、绘图、逐值复核、与旧结果比较 | 不等于跨Python版本/跨操作系统复现，也不是模型性能实验 |

## 轻量测试

```sh
python -B scripts/check_public_docs.py
python -I -S -B -m unittest discover -s tests -v
```

第二条命令禁用用户与系统site packages，仅用标准库；不需要NumPy、PyTorch、数据文件或GPU。CI沿用[既有工作流](../.github/workflows/docs.yml)，保持只读权限和禁止目录追踪检查。

Task03 的报告行为测试使用合成预测和字节夹具，覆盖正常报告、坏权重／日志／指标／配置、类别 CSV 与曲线字段，以及失败时输入和输出边界。独立 GitHub Actions 作业在 Python 3.11 环境安装 NumPy 1.24.4、Matplotlib 3.7.5 和 PyYAML 6.0.2，执行下面第二条命令。原轻量作业继续执行文档和标准库检查。两个作业均无需真实数据、PyTorch、GPU 或服务器。

```sh
python -B -m unittest discover -s tests_torch
python -O -B -m unittest discover -s tests_torch -p test_task03_report.py
```

[共享契约](../scripts/har_contracts.py)被真实审计、磁盘验证和文档检查共同调用；[合成测试](../tests/test_har_contracts.py)包含正确输入与错误反例：

- 形状只能是正数窗口数×128时间点×9通道，窗口数与标签/清单一致。
- 通道顺序为body_acc_xyz、body_gyro_xyz、total_acc_xyz，不能交换或重复。
- 标签保留官方1—6和名称，拒绝0基、未知、非整数及错误映射。
- 受试者按固定排序规则选择，三集合不能交叉或为空。
- 标准化声明的拟合人员、窗口数、归约轴、总体标准差、参数精度及清单哈希必须对应最终训练集；拒绝混入验证/测试人员、零方差与非有限参数。

这些测试核查行为和声明的来源约束，不能单凭元数据证明真实数值确实来自训练集；数值证据由完整复现中的独立逐值核验提供。

## 2026-10-31 独立环境完整复现

已在新的`.venv/day01_repro_20261031_run01/`环境中执行；`include-system-site-packages=false`，用户级包被禁用，未安装PyTorch。Python 3.9.13，NumPy 1.24.4，Matplotlib 3.7.5，Pillow 9.5.0；直接依赖来自[文档版本清单](../requirements-data.txt)，传递依赖的实际解析结果另行保存。

新运行ID：`day01_repro_20261031_run01`；处理产物ID：`day01_repro_20261031_run01_audit02`。

下载、真实审计、绘图、独立逐值验证均退出0。与原有效运行比较：官方ZIP及内层ZIP哈希、样本清单、划分/标准化元数据一致，三集合NPZ所有字段逐值相同；两张PNG像素相同。PDF/SVG字节不同，生成时间不同；SVG路径几何与文本相同，未声称矢量文件逐字节相同。

[第一轮整改报告](../reports/remediation_round1_20261031/README.md) · [逐项对比结果](../reports/remediation_round1_20261031/comparison/comparison.json)

## 复现过程中的验证器修正

旧验证脚本要求`.git`不存在，会在已初始化仓库中误失败。现改成检查数据、输出、权重与日志目录未被Git追踪；这是执行环境检查修正，数据协议不变。

可使用新的验证ID保存额外的验证报告，不覆盖之前结果：

```powershell
python -B scripts/verify_day01_data.py <Run> <Artifacts> --verification-id review01
```

验证脚本仍会检查下载时记录的工作区文件基线；这项“运行期间未改动”检查有时间边界。后续README等正常演进后重验旧运行，可能因基线变化失败，不能直接改写旧基线。额外验证ID只解决报告路径冲突，不豁免基线检查。
