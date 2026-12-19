"""Create a local, self-describing Chinese report from the checked on-disk results."""
from pathlib import Path

from frozen import CHANNELS, ROOT, SIZES


def dims(shape: list) -> str:
    return ' × '.join(map(str, shape))


def make_report(out: Path, prov: dict, audit: dict, cfg: dict, sums: dict) -> str:
    rel = out.relative_to(ROOT).as_posix()
    base = '../' + rel
    split = audit['splits']
    total = audit['rows']
    nft = sum(d['elements_checked'] for d in split.values())
    ndft = sum(d['random_dft_n'] for d in split.values())
    max_fft = max(d['fft_max_abs_error'] for d in split.values())
    max_dft = max(d['dft_max_abs_error'] for d in split.values())
    lines = [
        '# Lesson 06 · Task 02｜UCI HAR Raw + STFT 双视图构建报告', '',
        f'**BUILD_PASS** · {total:,} 对窗口全部通过落盘回读。Raw 与冻结 `X` 逐字节相同，STFT 为每窗 `9 × 17 × 17` 的实数对数幅值。身份、标签、顺序与通道错配均为 0；构建前后 6 个冻结文件的 SHA-256 均与上次审计一致。', '',
        f'输出目录：`{rel}/`　｜　[运行日志]({base}/build.log) · [核验明细]({base}/data_audit.json) · [来源证据]({base}/source_provenance.json) · [SHA256SUMS]({base}/SHA256SUMS)', '',
        '## 1. 实际数据来源与边界', '',
        f'- 项目：`{prov["root"]}`，Git HEAD `{prov["git_head"]}`。构建开始于 `{prov["started_utc"]}`，完成数据检查于 `{audit["completed_checks_utc"]}`（UTC）。',
        f'- 唯一信号来源：`{prov["source"]}/` 中的三份 `*_standardized.npz`，以 `allow_pickle=False` 读取。身份取自该目录的 `splits/sample_manifest.csv`。另外两个 JSON 仅做字节摘要核验。',
        '- Raw 是已标准化的时域窗口，不是物理单位原始记录。未重分组、重排、重拟合或二次标准化。测试集只执行同一固定变换和数据完整性检查，不用于选参或选图。未训练、评估或修改任何网络。',
        f'- 环境：Python {prov["python"]}，PyTorch {prov["torch"]}，NumPy {prov["numpy"]}，Matplotlib {prov["matplotlib"]}，Pillow {prov["pillow"]}；CPU，{prov["threads"]} 线程，批大小 {prov["batch_size"]}。', '',
        '## 2. 固定 STFT 配置', '',
        f'[stft_config.json]({base}/stft_config.json) 是运行参数来源，其副本与脚本目录中的文件字节一致。', '',
        '| 参数 | 实际值 |', '|---|---|']
    for key, value in cfg.items():
        lines.append(f'| `{key}` | `{value}` |')
    lines += ['',
        '每批先由 `[B,128,9]` 转为连续的 `[B,9,128]`，再合并批与通道为 `[B×9,128]`；只沿最后一维逐信号调用 `torch.stft`。每批都检查复谱 `[B×9,17,17]` 和复原后的 `[B,9,17,17]`，包括不足整批的尾批。', '',
        '原始 float32 数值无损提升为 float64 后计算，使用周期 Hann 和 complex128 复谱。先取模，再加 `1e-6`，再取自然对数，最后存为 float32。没有使用 `log1p`、平方功率、分贝、额外裁剪或谱域标准化。', '',
        '## 3. 落盘回读的维度与数量', '',
        '| 集合 | 窗口 | Raw `[N,T,C]` | STFT `[N,C,F,帧]` | y | 受试者数 |', '|---|---:|---|---|---|---:|']
    for name in SIZES:
        d = split[name]
        lines.append(f'| [{name}]({base}/{name}_raw_stft.npz) | {d["n"]:,} | {dims(d["raw_shape"])} | {dims(d["stft_shape"])} | [{dims(d["y_shape"])}] | {len(d["subjects"])} |')
    lines += [f'| **总计** | **{total:,}** | 每窗 128 × 9 | 每窗 9 × 17 × 17 | 每窗 1 个 | 30 |', '',
        '缓存中的 `raw` 和 `stft` 为 float32；`y` 为 int64，仍是 1–6。每份 NPZ 另有 `sample_id`、`split`、`split_index_0based`、`subject_id`、`official_split`、`official_row_1based`、`activity_name` 和一份 `channels`。读取同一行即可取得成对视图；本次不提供训练接口，不做零基标签映射。', '',
        '## 4. 身份配对与划分', '',
        f'原 [sample_manifest.csv]({base}/sample_manifest.csv) 按原字节复制。以 `split` 定位源文件，以 `split_index_0based` 索引 `X/y/subject/official_row_1based`。保存后对照清单逐行回查八列，其中 `activity_id` 对应 `y`。`sample_id` 直接取自清单，不由 split 和下标拼接。', '',
        f'核对 {total:,} 行，唯一 sample_id 和唯一 `(official_split, official_row_1based)` 各 {total:,} 个。缺失、重复、错序、错配均为 0。官方 train 的 7,352 个行号由 train 与 validation 共同覆盖，官方 test 的 2,947 个行号完整保留。三组受试者两两交集均为空。', '',
        '| 集合 | 逐行通过 | 受试者 ID | 标签 1 到 6 的窗口数（依次） |', '|---|---:|---|---|']
    for name, d in split.items():
        people = ', '.join(map(str, d['subjects']))
        counts = ' / '.join(map(str, d['label_counts_1_to_6']))
        lines.append(f'| {name} | {d["matched_rows"]:,} | {people} | {counts} |')
    lines += ['', '九通道顺序（索引 0–8）：' + '、'.join(f'`{x}`' for x in CHANNELS) + '。三份源文件、三份缓存及独立复算均逐通道核对。', '',
        '## 5. 数值验收', '',
        f'Raw 和 STFT 的 NaN/Inf 计数均为 0，STFT 为实数。比较对象是从磁盘重新读入的缓存，参考输入来自冻结 X。相对容差为 0，绝对容差在构建前固定。', '',
        f'1. **全量独立 FFT**：NumPy 直接在 `[N,128,9]` 的时间轴反射填充，用滑窗、`np.hanning(33)[:-1]` 与 `np.fft.rfft` 复算。共检查 {nft:,} 个谱值，最大绝对误差 `{max_fft:.10g}`，上限 `{audit["fft_atol"]:g}`。',
        f'2. **随机直接 DFT**：各集合无放回随机抽取 32 窗，共 {ndft} 窗，覆盖 {ndft*9*17*17:,} 个值。独立计算反射索引、周期 Hann 解析式和复指数求和，不调用 FFT 或 torch.stft。最大绝对误差 `{max_dft:.10g}`，上限 `{audit["dft_atol"]:g}`。各窗口 ID、索引和误差见 `data_audit.json` 的 `splits.*.random_samples`。', '',
        '| 集合 | 谱值数 | Log 幅值范围 | FFT 最大绝差 | FFT 平均绝差 | DFT 种子 / 数量 | DFT 最大绝差 |', '|---|---:|---|---:|---:|---|---:|']
    for name, d in split.items():
        lines.append(f'| {name} | {d["elements_checked"]:,} | {d["log_min"]:.6f} 至 {d["log_max"]:.6f} | {d["fft_max_abs_error"]:.8g} | {d["fft_mean_abs_error"]:.8g} | {d["random_seed"]} / {d["random_dft_n"]} | {d["dft_max_abs_error"]:.8g} |')
    lines += ['', '## 6. 冻结输入保护', '',
        f'基准来自 [Lesson 06 只读审计](lesson06_project_audit.md)，基准报告 SHA-256 为 `{prov["audit_sha256"]}`。下列每个文件在构建前与构建后均重新计算，与报告中同路径的唯一摘要匹配。', '',
        '| 冻结目录内路径 | 审计基准 = 构建前 = 构建后（SHA-256） |', '|---|---|']
    for name, digest in prov['source_sha256'].items():
        lines.append(f'| `{name}` | `{digest}` |')
    lines += ['', '## 7. 真实数据可视化', '',
        '从回读后的训练缓存中，固定取活动 1、3、5 各自第一次出现的窗口。下表每行两图使用完全相同的样本与通道顺序。六张九通道图和一张对比图均为 PNG，已解码检查。', '',
        '| 活动 | sample_id | 训练下标 | 受试者 | 官方行号 | Raw | Log Magnitude |', '|---|---|---:|---:|---:|---|---|']
    for item in audit['figures']['selected']:
        lines.append(f'| {item["activity_name"]} | `{item["sample_id"]}` | {item["split_index_0based"]} | {item["subject_id"]} | {item["official_row_1based"]} | [9 通道]({base}/figures/{item["raw"]}) | [9 通道]({base}/figures/{item["stft"]}) |')
    first = audit['figures']['selected'][0]
    lines += ['', '### 三类活动对照 · body_acc_z', '',
        f'![训练集三类活动时域与谱域对照]({base}/figures/compare_activities.png)', '',
        '对照图左侧共用时域纵轴，所有谱图共用色标，未逐图拉伸。时域采样点为 0–2.54 s；单边频率范围 0–25 Hz，频点间隔 1.5625 Hz。帧中心间隔 0.16 s，最后一帧中心位于 2.56 s，来自居中反射填充，不是额外采集的样本。', '',
        f'### 同窗九通道 · {first["activity_name"]} · `{first["sample_id"]}`', '',
        f'![九通道 Raw]({base}/figures/{first["raw"]})', '', f'![九通道时频图]({base}/figures/{first["stft"]})', '',
        '## 8. 生成文件清单与哈希', '',
        '以下路径相对于本版本目录。`SHA256SUMS` 覆盖除其自身外的全部缓存、配置、清单、证据、日志与图像。该清单的摘要在此单列，报告位于目录外，不做自引用哈希。', '',
        '| 文件 | 字节数 | SHA-256 |', '|---|---:|---|']
    for name, digest in sums.items():
        lines.append(f'| [{name}]({base}/{name}) | {(out/name).stat().st_size:,} | `{digest}` |')
    lines += ['', '### 代码与复验', '', '| 相对路径 | SHA-256 |', '|---|---|']
    for name, digest in prov['code_sha256'].items():
        lines.append(f'| [{name}](../{name}) | `{digest}` |')
    lines += ['', '在项目根目录使用相同环境。已有版本请只运行以下只读命令，复查全量谱值、抽样、图像、清单和报告。', '',
        '```powershell', prov['command'] + ' --verify', '```', '',
        f'本次构建命令：`{prov["command"]}`。只要目标目录或报告已存在，程序就会拒绝写入。', '',
        '如另行授权复建，指定一个尚未使用的 `--version v2` 等版本号；版本目录和报告均独占新建。运行时间和路径等元数据会随运行改变，不要求不同运行的日志摘要相同。', '',
        '## 9. 实现问题与处理', '',
        '- PyTorch 不能直接把三维批次作为二维信号批传给 STFT。先显式转成 `[B,9,128]`，再只合并前两维。频率和帧数恰好都为 17，形状检查不足以排除转置错误，因此另用保持通道在末轴的 NumPy 路径逐值验证。',
        '- 清单中的官方行号与集合内下标并不等价。只按清单给出的下标取信号，保持真实标识与官方划分，并将八列和原始标签回读核对。',
        '- 低幅度处对数会放大浮点误差；以双精度完成 STFT 和自然对数，再仅在缓存时转为 float32。未改变 epsilon 或采用动态容差。', '',
        '## 10. 尚未解决的问题与范围', '',
        '本次构建未发现未通过的验收项。该缓存表达标准化信号的对数幅值，不包含相位，不能据此无损恢复原时域序列；时域分支应直接读取 `raw`。跨软硬件平台的逐位一致性未验证。双视图对分类性能的影响尚未评估，本阶段没有开展模型或七组实验。', '']
    return '\n'.join(lines)
