# SequenceModel-HAR-Lab

简体中文 · [English](README.en.md) · [实验注册表](docs/experiment_registry.md#第五次学习多视图实验) · [项目进度](PROGRESS.md)

## 第五次学习：同一段动作，时域和时频域能否互补？

[桌面报告 · 14 页](reports/fifth_delivery/report.pdf) · [手机阅读版 · 28 页](reports/fifth_delivery/mobile.pdf) · [讲义对照清单](reports/fifth_delivery/CHECKLIST.md) · [原实验报告 · 16 页](reports/fifth_v1/report.pdf)

在 UCI HAR 六分类任务上，**特征拼接 C 的测试 Macro-F1 在三个种子下都高于两个单分支**。直接平均两个单分支的预测概率（D），测试 Macro-F1 又比 C 平均高 0.832 个百分点，但验证集平均低 1.220 个百分点。两者在验证集和测试集上的排序相反，不能根据测试成绩反选方案。

![同一标准化窗口经一维时序卷积和二维时频卷积编码；中间四组在特征层融合，D 仅平均 R 与 I 的输出概率。](docs/fifth-views.svg)

Raw 是标准化后的时序。STFT 是从同一窗口计算的短时傅里叶变换对数幅值，不是新增传感器。图中两侧是编码器结构；各组分别训练，不共享训练好的权重。只有 D 复用同种子 R 和 I 的最佳检查点。X 用 32 个时序位置查询 16 个时频位置。[实际模型](src/har_lab/fusion.py) · [冻结配置](configs/fifth_v1.json)

### 七组结果，三个随机种子

表内为六类 Macro-F1（%）。42、43、44 是种子，SD 是三个测试分数的样本标准差（百分点）。六组各训练三次，另有三次 D 的派生评价，共 21 组结果。

| 组别 | 方法 | 测试 42 | 测试 43 | 测试 44 | 测试均值 ± SD | 验证均值 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| R | 时序 | 93.955 | 94.335 | 94.282 | 94.191 ± 0.206 | 96.637 |
| I | 时频图 | 94.183 | 94.983 | 95.054 | 94.740 ± 0.484 | 90.979 |
| C | 池化后拼接 | 97.382 | 97.894 | 96.692 | 97.322 ± 0.603 | 97.282 |
| D | 等权概率平均 | 98.313 | 98.344 | 97.806 | 98.154 ± 0.302 | 96.061 |
| Gpost | 全局池化后门控 | 97.293 | 97.558 | 96.797 | 97.216 ± 0.386 | 97.147 |
| Gpre | 四位置门控后池化 | 97.166 | 96.663 | 98.110 | 97.313 ± 0.735 | 97.400 |
| X | Raw 查询 STFT | 96.979 | 96.528 | 96.684 | 96.730 ± 0.229 | 97.381 |

X 比 C 多 66,304 个参数，测试分数却三次都低，平均低 0.592 个百分点。Gpre 在种子 44 超过 C，但另外两次都较低。报告第 07–08 节展示同样的融合方法怎样纠正、又怎样引入坐站错分。

[逐运行表](reports/fifth_v1/tables/runs.csv) · [均值与标准差](reports/fifth_v1/tables/summary.csv) · [按种子配对的差值](reports/fifth_v1/tables/paired.csv) · [混淆矩阵](reports/fifth_v1/tables/confusions.csv)

### 评价范围与讲义差异

- [UCI HAR 数据协议](docs/data_protocol.md)：30 人、10,299 窗，50 Hz，每窗 128 点、9 通道。训练、验证、官方测试各 17、4、9 人，分别 6,037、1,315、2,947 窗；受试者互斥，标准化参数只用训练集拟合。
- 按验证 Macro-F1 选检查点，同分时比较验证损失，再取较早轮次。18 次选模锁定后才做预定测试。**官方测试集已在历史研究中使用**；三个种子共享同一划分，只衡量该划分下的训练波动，不能代表跨划分泛化。
- **讲义指定结构的严格复现：PARTIAL。** 实际 STFT 为 `9×17×17`，讲义为 `9×9×29`；两侧编码器、Gpre 与 X 的路径也有差异。两版报告来自同一份 [LaTeX 源码](reports/fifth_delivery/report.tex)，第 01–02 节说明差异，第 09–12 节收录八道理解题。

## 三分钟快速复核

在空的父目录中运行。需要 Git 和 Python 3（例如 3.11），不计网络下载时间。已有此分支的读者可在仓库根目录从第一条 Python 命令开始。

```sh
git clone --branch experiment/fifth-har-v1 --single-branch https://github.com/wzhikun-helper/SequenceModel-HAR-Lab.git
cd SequenceModel-HAR-Lab
python -I -S -B -X utf8 scripts/verify_fifth.py
python -I -S -B -X utf8 reports/fifth_delivery/verify.py
python -B -X utf8 scripts/check_public_docs.py
python -I -S -B -m unittest discover -s tests -v
```

依次查看 `PUBLIC_PASS`（60 项实验清单及统计）、`DELIVERY_PASS`（30 项交付清单及报告数据）、文档 `PASS` 和单元测试 `OK`。只用标准库，不下载数据、不加载模型、不重新渲染 PDF。公开检查不验证私人权重或逐窗口预测。[核验范围与依赖](docs/verification.md) · [第五次 CI](.github/workflows/fifth-public.yml)

## 历史学习与实验导航

[数据与信号图](docs/day01/README.md) · [CNN 工程实践](docs/day02_cnn.md) · [第四次学习与 48 题](reports/fourth_plan_final_archive_20261123/README.md) · [第五次学习记录](learning_notes/fifth_v1.md) · [报告总索引](reports/README.md)

<details>
<summary>历史基线与消融结果（下列字母沿用各自实验的命名）</summary>

### 四模型 Seed42

CNN 使用局部卷积，GRU 使用门控状态，Transformer 使用自注意力与位置编码，Mamba 使用选择性状态空间。

| 模型 | Accuracy | Macro-F1 | Loss | 参数量 | 设备 |
| --- | --- | --- | --- | --- | --- |
| CNN A | 89.7523% | 89.8202% | 0.290570 | 27,270 | CPU |
| GRU B | 91.8222% | 91.9444% | 0.255319 | 14,790 | CPU |
| Transformer C | 88.0896% | 88.0326% | 0.425905 | 34,502 | CPU |
| Mamba D | 88.7004% | 88.8610% | 0.379041 | 33,670 | RTX 3090 |

四组共用官方测试集。GRU 在本次四个运行中 Macro-F1 最高。单种子无法确定架构的一般排名，CPU 与 GPU 的训练时间缺少同硬件可比性。[逐运行配置与证据](docs/experiment_registry.md)

### CNN 三种子消融

Macro-F1 单位为百分比。残差 MLP 与 SE 有相同的新增参数量。

| 组别 | Seed42 | Seed43 | Seed44 | 均值 |
| --- | --- | --- | --- | --- |
| A · 原 CNN | 89.8202 | 88.5241 | 90.0424 | 89.4623 |
| B · CNN + SE | 89.7161 | 91.1212 | 89.5221 | 90.1198 |
| C · CNN + 残差 MLP | 89.6185 | 92.1449 | 88.6817 | 90.1484 |

SE 相对原 CNN 平均 **+0.6575 pp**，只有 Seed43 改善；相对等参数残差 MLP 平均 **−0.0286 pp**。当前缺少稳定独立增益的证据。[配对、样本标准差和原始报告](docs/experiment_registry.md#cnn-三种子消融)

### GRU Task03 GPU 三种子

| 种子 | Accuracy | Macro-F1 | Loss |
| --- | --- | --- | --- |
| 42 | 91.2793% | 91.3919% | 0.362237 |
| 43 | 89.7523% | 89.8447% | 0.313432 |
| 44 | 90.7024% | 90.7504% | 0.352929 |
| 均值 | 90.5780% | 90.6623% | 0.342866 |

本组为 RTX 3090 上的独立实验。历史 CPU GRU Seed42 保持独立；硬件和软件同时变化，无法单独归因。三种子共享受试者划分，只反映该划分下的训练随机性；SITTING 始终是 F1 最低类别。[Task03 逐类结果](reports/gru_multiseed_task03_20261123/comparison.md)

</details>

[文档导航](docs/README.md) · [脚本索引](scripts/README.md) · [第五次实验归档](reports/fifth_v1/README.md) · [项目 Skill](.agents/skills/uci-har-experiment-workflow/SKILL.md) · [贡献说明](CONTRIBUTING.md) · [更新记录](CHANGELOG.md)

数据来源：[Human Activity Recognition Using Smartphones · UCI · CC BY 4.0](https://doi.org/10.24432/C54S4K)。
