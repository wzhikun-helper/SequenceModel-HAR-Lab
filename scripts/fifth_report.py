# -*- coding: utf-8 -*-
"""Build the Chinese fifth-study report after all prediction checks have passed."""
import argparse
from pathlib import Path
import json
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
AN=ROOT/'outputs/fifth_v1/analysis'
OUT=ROOT/'reports/fifth_v1'


def esc(x):
    return str(x).replace('\\',r'\textbackslash{}').replace('_',r'\_').replace('%',r'\%').replace('&',r'\&').replace('#',r'\#')


def figure(name,caption):
    return '\\begin{figure}[htbp]\n\\centering\n\\includegraphics[width=.94\\linewidth]{figures/'+name+'.pdf}\n\\caption{'+caption+'}\n\\end{figure}\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT, help='Directory containing figures/; report.tex must not exist')
    dest = parser.parse_args().out
    if json.loads((AN/'tables/checks.json').read_text(encoding='utf8'))['status']!='ANALYSIS_PASS':raise ValueError('analysis not passed')
    if not (dest/'figures/test_f1.pdf').exists():raise ValueError('missing figures')
    # Study-specific interpretations must never be attached to a different run.
    for name in ('runs.csv', 'summary.csv', 'paired.csv', 'events.csv'):
        if (AN/'tables'/name).read_bytes() != (OUT/'tables'/name).read_bytes():
            raise ValueError('Not the archived fifth_v1 results: ' + name)
    from hashlib import sha256
    for name, digest in {'examples.json': 'd659e7f970e495b52d393649fd131f181613ca05094fd51120b9fe5129969873', 'trace.json': '1eb5130a5be99b0334dc710bf74b1e19b64794bb546cc25b0c6e2f0e4b3a1aab', 'tables/runs.csv': 'afcba8e09776e41c6527deacdd810575dc848b905e6f4ba37ad10d401a704340', 'tables/paired.csv': 'b2c3e4793a98b56ffb7d2960680500c8a8e1fd2116b72d1876920e3d6a6442ec', 'tables/summary.csv': 'd01f9574ee3bdddafa97b7593c7bfacc178208fc703c4f1eacb5cdd6582c5807', 'tables/events.csv': 'ebbc9f0b1cffe8db193935f6d9e1078d0cde9fa05a3b401c1309a17d19e32cdf'}.items():
        if sha256((AN/name).read_bytes()).hexdigest() != digest:
            raise ValueError('Historical report requires the original analysis: ' + name)
    path=dest/'report.tex'
    if path.exists():raise FileExistsError(path)
    summary=pd.read_csv(AN/'tables/summary.csv');pairs=pd.read_csv(AN/'tables/paired.csv');runs=pd.read_csv(AN/'tables/runs.csv');classes=pd.read_csv(AN/'tables/classes.csv');events=pd.read_csv(AN/'tables/events.csv');trace=json.loads((AN/'trace.json').read_text(encoding='utf8'));examples=json.loads((AN/'examples.json').read_text(encoding='utf8'))
    lines=[r'''\documentclass[UTF8,a4paper,11pt,fontset=none]{ctexart}
\setCJKmainfont[Path=C:/Windows/Fonts/,FontIndex=0,AutoFakeBold=2]{simsun.ttc}
\setCJKsansfont[Path=C:/Windows/Fonts/,AutoFakeBold=2]{simhei.ttf}
\setCJKmonofont[Path=C:/Windows/Fonts/,FontIndex=0]{simsun.ttc}
\usepackage[a4paper,margin=2.1cm]{geometry}
\usepackage{amsmath,booktabs,longtable,graphicx,hyperref,array,float}
\hypersetup{hidelinks,pdftitle={第五次学习：原始时序与 STFT 双视图融合},pdfauthor={SequenceModel-HAR-Lab}}
\setcounter{tocdepth}{1}
\renewcommand{\topfraction}{.9}
\renewcommand{\bottomfraction}{.8}
\renewcommand{\textfraction}{.08}
\renewcommand{\floatpagefraction}{.62}
\emergencystretch=3em
\title{基于原始时序与 STFT 时频表示的 HAR 双视图融合实验研究\\\large 第五次学习：多视图、分支与融合}
\author{SequenceModel-HAR-Lab}\date{实验日期：2026 年 12 月 18 日}
\begin{document}\maketitle
\begin{abstract}
本报告在固定受试者划分上比较标准化时序、STFT 对数幅值和五种组合方法。六种结构各训练三个种子，决策融合复用对应种子的两个单分支最优检查点。验证集用于选模，历史已使用过的官方测试集用于冻结协议后的评价。决策融合的测试 Macro-F1 为 $98.154\%$，比特征拼接平均高 $0.832$ 个百分点。跨注意力在三个种子上均低于拼接。结果限于当前划分和本机环境，不能据此推断统计显著性。
\end{abstract}\tableofcontents\clearpage
\section{研究背景与目标}
第四次学习研究了单视图时序分类及消融。本轮研究同一惯性信号的两种表示是否有可利用的表示互补性，并比较特征拼接、决策平均、门控位置及单向跨注意力。STFT 由同一序列确定性生成，实验属于单源多视图，不引入新的独立传感器信息。
\section{理论基础}
Raw 保留采样序列的幅值、局部时序和通道关系。STFT 使用短时窗口表达局部频率强度及其随时间变化。幅值不显式保留完整复数相位。GAP 对每个通道的位置求平均，得到固定长度特征。拼接改变维度，逐元素相加和门控要求对应维度相同。
早期融合在编码前结合输入，中期融合在编码特征上结合，晚期融合组合预测。C 的线性头对两路特征形成线性贡献之和，不能声称其本身实现显式非线性跨视图交互。
\section{数据与配对}
使用 UCI HAR 官方窗口，训练、验证、测试分别为 6037、1315、2947，受试者互斥。输入为既有标准化序列，标准化参数仅由训练集拟合。单窗口 Raw 维度为 $128\times9$，采样率 50 Hz，名义长度 2.56 秒。复用 Lesson 06 的清单和配对加载器，同一索引读取 Raw、STFT、标签及身份。标签保留官方 1--6，并在原有映射函数中转换为 0--5。
STFT 参数为 $n_{\rm fft}=32$、窗长 32、步长 8、周期 Hann、中心反射填充、单边输出、无归一化。采用 $\ln(|\mathrm{STFT}(X)|+10^{-6})$，缓存为 float32，单窗形状 $9\times17\times17$。实际数据的身份、顺序、有限性和频谱复算通过 Lesson 06 只读验收。
''',figure('real_examples','真实窗口的标准化时域序列与同通道对数幅值。展示固定样本和前三类事件的首例，均为标准化后的同一通道。'),r'''
\section{模型设计}
Raw 编码器三层一维卷积通道为 64、128、128，卷积核为 7、5、3，两次池化后位置特征 $[B,128,32]$。STFT 编码器三层二维卷积通道为 32、64、128，两次池化后为 $[B,128,4,4]$。卷积均无偏置，后接批归一化和 ReLU。
R 和 I 各自使用一个编码器与线性头。C 将两个 128 维 GAP 特征拼为 256 维。D 对相同种子独立训练的 R 和 I 的 Softmax 概率等权平均，融合阶段没有新增训练。Gpost（G后）对全局向量生成 128 维门控。Gpre（G前）先将 Raw 汇聚为 4 个位置，将 STFT 沿频率平均得到 4 个位置，使用共享门控再汇聚。位置对应为粗粒度对应，不能视作严格物理对齐。两者均由 $g=\sigma(W[r;i]+b)$ 生成门值，再按 $g\odot r+(1-g)\odot i$ 混合。G前的门值形状是 $[B,4,128]$，G后为 $[B,128]$。
X 采用单向四头注意力，Raw 作为 Q，STFT 作为 K 和 V。Q、K、V 分别有 32、16、16 个位置，注意力权重为 $[B,4,32,16]$，单头维度 32。输出经 Raw 残差和 LayerNorm，与 STFT 平均特征拼接。X 相对 C 同时改变投影、残差、归一化和参数量，性能差不能全部归因于注意力。
''',figure('encoders','公共编码器维度。'),figure('fusion','特征拼接与决策融合位置。'),figure('attention','单向跨注意力张量维度。'),r'''
\section{实验协议与工程验收}
每种可训练结构使用种子 42、43、44，批量 64，Adam 学习率 0.001，权重衰减 0，交叉熵损失，最多 30 轮，早停耐心 8。验证 Macro-F1 最大时选择检查点，同分选择较低验证损失，再同分保留较早轮。锁定全部 18 次选模后，每个结果组按官方顺序完成一次预定测试。测试损失由正确类别概率计算负对数似然，概率下限为 $10^{-30}$。训练集打乱，验证和测试保持顺序，保留尾批。独立生成器控制采样，公共编码器同种子采用相同初始状态；不同结构的全部随机过程不保证一致。
实际环境为 Windows、AMD Ryzen 7 5800H、CPU PyTorch 2.0.1、Python 3.9.13、NumPy 1.24.4。六线程；测试推理以五个验证批预热后计时，时间包括前向及 Softmax，不含数据读取和评分。各轮耗时包含训练与验证，不含检查点写盘。时间受到其他进程和硬件状态影响。
工程验收检查合成张量和训练数据的前向、Batch Size 1、尾批、门控范围、注意力形状、六种可训练模型梯度、参数更新、小样本拟合、检查点及中断恢复。D 的部署参数为两个独立模型之和，增量训练参数和时间为零。R 与 I 的训练时间按种子相加后，平均为 112.19 秒。D 的推理计时包含两路。

Gpre 的种子 42 在保存第 24 轮检查点后，更新状态文件时中断。恢复日志记录从第 24 轮状态继续，第 25 至 30 轮正常结束。控制台共 438 条轮次输出，第 24 轮来自检查点；历史表共 439 条，没有补写日志。
\section{实验结果}
表中 F1 与准确率单位为百分比，均值及样本标准差基于三个种子。训练时间单位秒，D 的零值仅指增量训练；推理时间单位毫秒，统计 2947 个窗口的前向总时间。
\begin{center}\small\setlength{\tabcolsep}{3.5pt}\begin{tabular}{lrrrrrr}\toprule
模型 & 验证 F1 & 测试 F1 & 测试准确率 & 参数 & 训练秒 & 推理毫秒\\\midrule''']
    for _,r in summary.iterrows():
        lines.append(f"{esc(r.model)} & {r.val_f1:.2f} $\\pm$ {r.val_f1_sd:.2f} & {r.test_f1:.2f} $\\pm$ {r.test_f1_sd:.2f} & {r.test_acc:.2f} $\\pm$ {r.test_acc_sd:.2f} & {int(r.params)} & {r.train_s:.1f} & {r.infer_ms:.1f} " + r"\\")
    lines += [r'\bottomrule\end{tabular}\end{center}',figure('val_f1','验证 Macro-F1，误差棒为三个种子的样本标准差。'),figure('test_f1','测试 Macro-F1，误差棒为三个种子的样本标准差。'),figure('seeds','三个种子的测试结果。'),figure('cost','性能与部署参数量、增量训练成本。'),figure('inference','统一计时条件下测试前向总耗时。'),figure('loss','Seed 42 训练损失。'),figure('class_f1','各类别 F1。'),figure('confusion','Seed 42 混淆矩阵，行是真实类别，列为预测类别。'),figure('subjects','各受试者窗口准确率，不能替代更多受试者划分。'),r'\clearpage\section{融合效果及消融}\begin{longtable}{llrrrrr}\toprule 比较 & 参数差 & Seed42 & Seed43 & Seed44 & 均值 & 样本标准差\\\midrule\endhead']
    for _,r in pairs.iterrows():lines.append(f"{esc(r.left)} $-$ {esc(r.right)} & {int(r.params):+d} & {r.s42:+.2f} & {r.s43:+.2f} & {r.s44:+.2f} & {r['mean']:+.2f} & {r.sd:.2f} " + r"\\")
    lines += [r'\bottomrule\end{longtable}参数差按个数计，其余各列为相同种子下测试 Macro-F1 的配对差（百分点），方向为左减右。双分支容量和优化路径的变化也是可能原因。G前和 G后的门控结构和参数量相同，但独立训练。G前在四个位置共享同一门控。对位置对齐、局部噪声及优化的讨论均为待验证解释。需要容量匹配等额外实验才能对机制作更严格的因果判断。',figure('gating','G前、G后同种子配对。'),r'\clearpage\section{逐样本预测及案例}'+'\n'+'不同模型预测按真实 sample ID、受试者、官方行号和标签核验对齐。下表给出每类事件跨模型及种子的记录总数，同一窗口可在不同实验中重复计数。']
    lines.append(r'\begin{longtable}{lr}\toprule 事件 & 记录数\\\midrule\endhead')
    for name,z in events.groupby('event'):lines.append(f'{esc(name)} & {int(z["count"].sum())} \\\\')
    lines += [r'\bottomrule\end{longtable}R/I 表示单分支，F 表示对应融合模型，正负号表示预测正确与错误。以 C 开头的事件仅比较 Gpost、Gpre、X 与 C；其余事件覆盖五种融合。不同事件可能重叠。如果 R 和 I 的唯一最大概率类别都是真实类别，那么 D 的平均概率也以该类最大，程序逐样本检查该条件。对案例的波形只能提供输入证据，不能据此推断模型的内部因果机制。',figure('cases_count','Seed 42 的融合纠错和引入错误数量。'),r'\subsection{真实案例}同一事件按种子、官方窗口顺序取首例，若并列则按 C、D、Gpost、Gpre、X 的适用顺序取例。八个事件共涉及六个不同的窗口。类别 0 至 5 依次为步行、上楼、下楼、坐、站、躺。以下各行给出模型、预测及六类概率；预测来自未舍入的概率。']
    for key,item in examples.items():
        lines.append(r'\par\medskip\noindent\begin{minipage}{\linewidth}\centering\small')
        lines.append(esc(key)+'，样本 '+esc(item['sample_id'])+'，种子 '+str(item['seed'])+'，比较模型 '+esc(item['model'])+'，真实零基标签 '+str(item['target'])+r'。\par')
        lines.append(r'\begin{tabular}{lrrrrrrr}\toprule 模型 & 预测 & 步行 & 上楼 & 下楼 & 坐 & 站 & 躺\\\midrule')
        for k,v in item.items():
            if isinstance(v,dict):
                lines.append(' & '.join([esc(k),str(v['prediction'])]+[f'{x:.4f}' for x in v['probs']])+r' \\')
        lines.append(r'\bottomrule\end{tabular}\end{minipage}\par')
    lines += [r'''\section{结论与边界}
特征拼接 C 相对 R 和 I 分别平均提高 3.132 和 2.582 个百分点。D 相对 C 在三个种子上分别提高 0.932、0.450 和 1.114 个百分点，但验证集平均低 1.220 个百分点。因此测试均值的排序不是事前选模规则。Gpre 和 Gpost 相对 C 的平均差分别为 $-0.010$ 和 $-0.106$ 个百分点，两者都只在种子 44 上超过 C。与 C 相比，X 增加 66304 个参数，测试均值反而低 0.592 个百分点。

模型复杂度、参数量和性能并不构成必然关系。测试集曾在项目历史研究中使用，不能称为全项目从未查看的独立测试集。固定受试者划分、三个种子、CPU 单机计时和未做容量匹配限制了推广范围。门控权重不是可靠性校准，注意力权重不构成因果解释。后续可考虑更多受试者划分及事先注册的容量对照，本轮不自动新增实验。
\section{八道综合理解题}
以下题干按已有学习材料归纳，未对照教师逐字原题。回答区分已有学习记录与工程补充。原始课堂对话未完整归档，以下推导和结果复核不作为学生原话。
\subsection{Raw 和 STFT 分别保留什么？为什么是单源多视图？}
学生已有理解是 FFT 描述整个窗口的频率，STFT 描述频率随时间变化，Raw 保留可能在幅值变换中丢失的信息。这里进一步说明 Log Magnitude 没有显式保留完整相位。雷达和相机有不同测量机制，还需场景身份、时间、坐标、空间标定及帧关系；本轮不构成这种多模态融合。
\subsection{一个真实窗口如何经过双分支得到六类概率？}
以拼接模型 C 为例，预先固定测试索引 0、seed 42。Raw 从 $[1,128,9]$ 转为 $[1,9,128]$，编码为 $[1,128,32]$ 再 GAP 为 $[1,128]$；STFT 从 $[1,9,17,17]$ 编码为 $[1,128,4,4]$ 再 GAP 为 $[1,128]$。拼接为 $[1,256]$，线性头输出 $[1,6]$ logits，Softmax 才得到概率。''']
    lines.append('固定样本 '+esc(trace['id'])+'，受试者 '+str(trace['subject'])+'，官方标签 '+str(trace['label'])+'。实际 logits 为 '+esc(', '.join(f'{x:.5f}' for x in trace['logits']))+'，概率为 '+esc(', '.join(f'{x:.5f}' for x in trace['probability']))+'，预测零基类别 '+str(trace['prediction'])+'。')
    lines += [r'''\subsection{C 与 D 在哪里融合，梯度如何传递？}
学生已区分特征拼接和预测概率组合。C 两路由最终分类损失端到端共同监督，D 先独立训练两个单分支，再冻结其最佳权重并等权平均概率。D 在融合阶段没有梯度更新。以第八节的种子 42 为例，窗口 test:000467 的两个单分支都把站判为坐，C 预测正确；在 test:000309 上两者都预测正确，C 反而把站判为坐。
\subsection{门控放在汇聚前后有什么差别？}
学生理解门控在汇聚前后改变位置结构，G前共享门控在四个位置重复使用。两种模型参数量相同，运行时间和结果见表与门控图。不能预设局部位置必然更有效。
\subsection{Cross-Attention 如何计算张量维度？}
学生理解一个分支可查询另一分支，但矩阵维度仍需巩固。以下为工程推导。为看清相乘时消去的维度，先忽略分头；令 $A$ 为缩放后对键位置做 Softmax 得到的权重：
\[
\begin{aligned}
 QK^T &: [B,32,128] \times [B,128,16] \longrightarrow [B,32,16],\\
 AV &: [B,32,16] \times [B,16,128] \longrightarrow [B,32,128].
\end{aligned}
\]
实际计算分成四头，每头特征维为 32。单头查询有 32 个位置，键和值各有 16 个位置。每头在这 16 个键上归一化：
\[
 A_h=\mathrm{softmax}(Q_h K_h^T/\sqrt{32}),\quad
 A_h V_h : [B,32,16]\times[B,16,32]\longrightarrow[B,32,32].
\]
四头权重为 $[B,4,32,16]$。各头输出拼接并投影回 $[B,32,128]$。Q 决定输出位置数，K 决定可查询位置数。若只有一个 K/V 位置，Softmax 为 1，失去多位置选择，投影和残差仍可变换特征。
\subsection{时间片段、时间尺度与融合阶段有何不同？}
不同时间片段可分别编码前后半窗，时间尺度可用核宽 3、5、7 的并行卷积观察不同局部范围，融合阶段则决定输入、特征或预测何时组合。这些是教学示意，并非对缺失讲义原图或页码的复述。本轮 C 属于特征阶段，D 属于预测阶段。
\subsection{怎样同时解释改善、下降和计算成本？}
以 X 与 C 为例，X 虽高于两个单分支，但对 C 的三个差值都为负。相对 C，其平均训练时间多 59.78 秒，测试前向总时间多 222.96 毫秒。一个种子的改善或下降是该运行的观察，不能单独证明稳定的机制收益；表中符号保留负结果。
\subsection{对配对的认识发生了什么变化？还有哪些卡点？}
学生先前把 Shuffle 当成数据增强并担心打乱视图。配对验收说明 Shuffle 只改变样本读取顺序，Dataset 用同一索引读取两路数据、标签和 ID，不创建新样本。Cross-Attention 的 $QK^T$ 和 $AV$ 输出位置数仍是明确需要巩固的具体问题，不能声称学生已完全独立掌握。工程补充：第一次相乘消去的是单头特征维，第二次消去的是 16 个键的位置维，两个结果都保留 32 个查询位置。
\clearpage\section{附录：逐种子与复现}
\begingroup\small\setlength{\tabcolsep}{3pt}
\begin{longtable}{lrrrrrrrrr}\toprule 模型 & 种子 & 最佳轮 & 验证 F1 & 测试 F1 & 准确率 & 损失 & 参数量 & 训练秒 & 推理毫秒\\\midrule\endhead''']
    for _,r in runs.iterrows():lines.append(f"{esc(r.model)} & {int(r.seed)} & {int(r.epoch) if pd.notna(r.epoch) else '--'} & {r.val_f1:.3f} & {r.test_f1:.3f} & {r.test_acc:.3f} & {r.test_loss:.4f} & {int(r.params)} & {r.train_s:.1f} & {r.infer_ms:.1f} " + r"\\")
    lines += [r'''\bottomrule\end{longtable}
\endgroup
\begingroup\raggedright
配置：\path{configs/fifth_v1.json}。提交 \texttt{eaaeb86} 只冻结配置和流程图，模型、训练脚本及配置另由 18 份运行记录的 SHA-256 核对。\par
模型和训练入口：\path{src/har_lab/fusion.py}、\path{scripts/fifth.py}。\par
权重、日志和逐窗口预测留在本地：\path{outputs/fifth_v1/formal/}。\par
公开复核：\path{scripts/verify_fifth.py}；复算和绘图：\path{scripts/fifth_analyze.py}、\path{scripts/fifth_figures.py}。复现前置条件详见归档说明。\par
\medskip
数据来源：UCI HAR，\url{https://doi.org/10.24432/C54S4K}。报告展示了标准化与时频变换后的部分示例，不随仓库发布原始数据。\par
Davide Anguita, Alessandro Ghio, Luca Oneto, Xavier Parra and Jorge L. Reyes-Ortiz. A Public Domain Dataset for Human Activity Recognition Using Smartphones. ESANN, 2013.\par
注意力原理：Vaswani et al., Attention Is All You Need, 2017. \url{https://doi.org/10.48550/arXiv.1706.03762}。\par
\endgroup
\end{document}''']
    with path.open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(lines))
    print('REPORT_SOURCE',path)

if __name__=='__main__':main()
