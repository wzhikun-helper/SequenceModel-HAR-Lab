"""Read-only full pass over Lesson 06 v1. With --publish only, create new evidence files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import unittest

import numpy as np
import torch
from torch.utils.data import RandomSampler, SequentialSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from har_lab.cnn import targets_from_official
from har_lab.paired_data import DATA_DIR, make_loader
from lesson06_stft.frozen import CHANNELS, SIZES, load_npz, read_manifest, require, sha

REPORT = ROOT / 'reports/lesson06_dataloader_report.md'
RECEIPT = ROOT / 'reports/lesson06_dataloader.SHA256SUMS'
CODE = ['src/har_lab/paired_data.py', 'tests_torch/test_paired_data.py',
        'scripts/verify_lesson06_dataloader.py']
V1_SUMS = '5b9dd290a40c21aaa2b0a0d65a5c22b252b18adc749299f1bd20d89a35d83172'
INDEX = 'split_index_0based'
META = ('subject_id', 'official_row_1based', INDEX)
FIELDS = {'raw', 'stft', 'sample_id', 'target', 'original_label', *META}
SAMPLE_COUNT = 128
SAMPLE_SEED = 6003


def digest(indices):
    return hashlib.sha256(np.asarray(indices, dtype='<i8').tobytes()).hexdigest()


def check_inputs():
    sums = DATA_DIR / 'SHA256SUMS'
    require(sha(sums) == V1_SUMS, 'Changed v1 checksum list; verify the source first')
    known = {line[66:]: line[:64] for line in sums.read_text(encoding='utf-8').splitlines()}
    names = ['sample_manifest.csv', 'source_provenance.json'] + [f'{s}_raw_stft.npz' for s in SIZES]
    for name in names:
        require(sha(DATA_DIR / name) == known[name], f'v1 hash mismatch: {name}')
    return {name: known[name] for name in names}


def check_batch(batch, size, disk, targets, where):
    require(set(batch) == FIELDS, f'{where}: wrong keys')
    shapes = {'raw': (size, 128, 9), 'stft': (size, 9, 17, 17)}
    for key in FIELDS - {'sample_id'}:
        value = batch[key]
        dtype = torch.float32 if key in shapes else torch.int64
        require(torch.is_tensor(value) and value.dtype == dtype and value.device.type == 'cpu'
                and tuple(value.shape) == shapes.get(key, (size,)), f'{where}: {key} type or shape')
        require(torch.isfinite(value).all().item(), f'{where}: nonfinite {key}')
    ids = batch['sample_id']
    idx = batch[INDEX].numpy()
    require(np.all((idx >= 0) & (idx < len(targets))), f'{where}: invalid indices')
    require(len(ids) == size and all(isinstance(v, str) for v in ids)
            and ids == disk['sample_id'][idx].tolist(), f'{where}: sample_id')
    for key in ('raw', 'stft', 'original_label', *META):
        source = 'y' if key == 'original_label' else key
        require(np.array_equal(batch[key].numpy(), disk[source][idx]), f'{where}: mismatched {key}')
    require(torch.equal(batch['target'], targets.index_select(0, batch[INDEX])), f'{where}: target')
    return idx.tolist()


def inspect_split(split, rows, seed):
    n = SIZES[split]
    # Independent archive read. Neither the dataset's private storage nor the emitted order is the oracle.
    disk = load_npz(DATA_DIR / f'{split}_raw_stft.npz')
    require(disk['channels'].tolist() == CHANNELS, f'{split}: channel order')
    require(len(rows) == n and disk['raw'].shape == (n, 128, 9)
            and disk['stft'].shape == (n, 9, 17, 17), f'{split}: source shape')
    for key in ('sample_id', 'split', 'official_split', 'activity_name', *META, 'y'):
        field = 'activity_id' if key == 'y' else key
        expected = [int(r[field]) if key in META or key == 'y' else r[field] for r in rows]
        require(disk[key].tolist() == expected, f'{split}: CSV vs NPZ {key}')
    targets = targets_from_official(torch.from_numpy(disk['y']))
    require(torch.unique(targets).tolist() == list(range(6)), f'{split}: target domain')
    loader = make_loader(split)
    ds = loader.dataset
    sampler_type = RandomSampler if split == 'train' else SequentialSampler
    require(isinstance(loader.sampler, sampler_type) and loader.generator.initial_seed() == 42,
            f'{split}: sampler or seed')
    if split == 'train':
        require(loader.sampler.generator is loader.generator and not loader.sampler.replacement,
                'Training sampler must use its own generator without replacement')
    require(len(ds) == n and (loader.batch_size, loader.num_workers, loader.drop_last) == (64, 0, False),
            f'{split}: dataset length or loader options')

    order, ids, sizes = [], [], []
    for b, batch in enumerate(loader):
        size = min(64, n - 64 * b)
        require(size > 0, f'{split}: unexpected extra batch')
        order.extend(check_batch(batch, size, disk, targets, f'{split} batch {b}'))
        ids.extend(batch['sample_id'])
        sizes.append(len(batch['target']))
    canonical = list(range(n))
    require(sorted(order) == canonical and len(set(ids)) == n, f'{split}: missing or repeated row')
    require(len(sizes) == len(loader) == (n + 63) // 64 and sizes[-1] == (n % 64 or 64),
            f'{split}: batch count or tail')
    require((order == canonical) == (split != 'train'), f'{split}: ordering failure')
    require(ids == [rows[i]['sample_id'] for i in order], f'{split}: CSV order mismatch')

    # Random access is tested separately from the loader, with an unrelated NumPy generator.
    picks = np.random.default_rng(seed).choice(n, size=SAMPLE_COUNT, replace=False).tolist()
    require(len(set(picks)) == SAMPLE_COUNT, f'{split}: sample draw')
    for i in picks:
        item, row = ds[i], rows[i]
        where = f'{split}[{i}]'
        require(set(item) == FIELDS and item['sample_id'] == row['sample_id'], f'{where}: ID')
        require(int(item['original_label']) == int(row['activity_id'])
                and torch.equal(item['target'], targets[i]), f'{where}: labels')
        for key in META:
            require(int(item[key]) == int(row[key]), f'{where}: {key}')
        for key in ('raw', 'stft'):
            require(np.array_equal(item[key].numpy(), disk[key][i]), f'{where}: {key}')

    replay = None
    if split == 'train':
        second = make_loader('train', seed=42)
        require(second.generator is not loader.generator, 'Rebuilt loader shares generator')
        replay, replay_ids, replay_sizes = [], [], []
        for b, batch in enumerate(second):
            replay.extend(check_batch(batch, sizes[b], disk, targets, f'replay batch {b}'))
            replay_ids.extend(batch['sample_id'])
            replay_sizes.append(len(batch['target']))
        require((replay, replay_ids, replay_sizes) == (order, ids, sizes), 'Seed 42 replay mismatch')
    return dict(n=len(order), batches=len(sizes), tail=sizes[-1], sampler=type(loader.sampler).__name__,
                displaced=sum(a != b for a, b in enumerate(order)), first=order[:8], first_id=ids[0],
                order_sha=digest(order), replay_sha=digest(replay) if replay is not None else None,
                counts=np.bincount(disk['y'], minlength=7)[1:].tolist(), sample_seed=seed,
                picked=len(picks), sample_sha=digest(picks))


def report(results, inputs, unit_count):
    train = results['train']
    count = sum(x['n'] for x in results.values())
    batches = sum(x['batches'] for x in results.values())
    picked = sum(x['picked'] for x in results.values())
    head = subprocess.check_output(['git', '--no-optional-locks', 'rev-parse', 'HEAD'], cwd=ROOT,
                                   text=True).strip()
    provenance = json.loads((DATA_DIR / 'source_provenance.json').read_bytes())
    lines = [
        '# Lesson 06 Task 03｜Raw + STFT 配对 Dataset 与 DataLoader 验收', '',
        f'**DATASET_LOADER_PASS** · 三个集合首轮共 **{count:,} 个窗口、{batches} 批**。逐行核对未发现错配、遗漏或重复。'
        f'另对 {picked} 个窗口直接随机访问；重建训练加载器后，全部 {train["n"]:,} 个索引、ID 和批次边界均一致。', '',
        '本阶段只读取数据和验证批次，未构造或训练网络，未运行七组融合实验。测试集仅用于数据合同检查，不产生模型指标。', '',
        '## 1. Dataset 设计', '',
        f'输入为 `{DATA_DIR.relative_to(ROOT).as_posix()}/`。前置 `build.py --version v1 --verify` 已返回 `VERIFY_PASS`。'
        '见 [Task 02 构建报告](lesson06_stft_build_report.md) 与 [数据协议](../docs/data_protocol.md)。', '',
        '原 CNN、GRU 基线使用单视图 `TensorDataset`，Transformer 复用 GRU 加载器。原接口没有 STFT 和完整身份，且 CNN 入口会转置 Raw。'
        '新增 [PairedHARDataset](../src/har_lab/paired_data.py) 按 split 一次载入对应 NPZ，`allow_pickle=False`，关闭文件后在内存按同一个 `i` 返回两路及元数据。'
        '不重新计算 STFT、不重新标准化、不重划分、不转置。直接索引返回的张量是内存视图，调用方如需原地增强应先复制。', '',
        '| 字段 | 单样本 | 批次 | 来源 |', '|---|---|---|---|',
        '| `raw` | float32 `[128,9]` | `[B,128,9]` | 缓存 `raw[i]`，时间在前 |',
        '| `stft` | float32 `[9,17,17]` | `[B,9,17,17]` | 缓存 `stft[i]`，通道、频率、帧 |',
        '| `original_label` / `target` | 各为 int64 标量 | 各 `[B]` | `y[i]` 与项目映射结果 |',
        '| `sample_id` | str | 长度 B 的字符串列表 | v1 存储的真实 ID |',
        '| `subject_id` / `official_row_1based` / `split_index_0based` | 各为 int64 标量 | 各 `[B]` | 同一行，保留原基数 |', '',
        '## 2. DataLoader 设计', '',
        '`make_loader(split, *, seed=42, data_dir=DATA_DIR)` 每次创建独立的 CPU `torch.Generator`，沿用 GRU 基线的采样方式。'
        '三组均 `batch_size=64`、`drop_last=False`、`num_workers=0`，采用 PyTorch 默认字典拼批。仅训练组 `shuffle=True`。', '',
        '在项目根目录、`src` 已加入模块搜索路径时：', '', '```python',
        'from har_lab.paired_data import make_loader', 'train = make_loader("train")',
        'validation = make_loader("validation")', 'test = make_loader("test")',
        'batch = next(iter(validation))', '```', '',
        '## 3. 实测批次与张量维度', '',
        '| 集合 | 窗口 | 批数 | 普通批 Raw / STFT / target | 尾批 Raw / STFT / target |', '|---|---:|---:|---|---|']
    for key, x in results.items():
        b = x['tail']
        lines.append(f'| {key} | {x["n"]:,} | {x["batches"]} | `[64,128,9]` / `[64,9,17,17]` / `[64]` '
                     f'| `[{b},128,9]` / `[{b},9,17,17]` / `[{b}]` |')
    lines += ['', '全部批次逐张量检查形状、CPU 类型与有限性，NaN / Inf 为 0。所有数值字段的首维和 ID 数量均等于本批 B。'
              '将来如接 Conv1d，在模型侧将 Raw 转为 `[B,9,128]`；STFT 无需调整。', '',
              '## 4. 标签映射核验', '',
              '只调用 [har_lab.cnn.targets_from_official](../src/har_lab/cnn.py#L36)，对每份一维 int64 官方标签整列转换一次。'
              '单测监测真实函数调用，检查六个值与越界拒绝。全量验收先比较清单 `activity_id` 与 NPZ `y`，再按批次索引比对原始标签和独立调用原函数得到的目标。', '',
              '| 集合 | 1→0 | 2→1 | 3→2 | 4→3 | 5→4 | 6→5 | 错配 |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key, x in results.items():
        lines.append('| ' + key + ' | ' + ' | '.join(map(str, x['counts'])) + ' | 0 |')
    lines += ['', '## 5. 样本配对核验', '',
              '复用 Task 02 `read_manifest` 检查分块、ID 唯一性、官方行号、受试者与类别；另用 `load_npz` 独立读取磁盘数组，核对清单八字段、通道顺序。'
              '对每批使用返回的 `split_index_0based` 查独立副本，Raw 与 STFT 均逐元素精确比较，不用近似容差。ID、受试者、官方行号和标签同步校验。', '',
              f'例：验证集第 0 行是 `{results["validation"]["first_id"]}`。前缀表示官方来源，不是当前分组，不能把 validation 和本地索引拼成样本 ID。', '',
              f'另用独立 NumPy `default_rng` 无放回抽样，每组 {SAMPLE_COUNT} 行，直接调用 `dataset[i]` 跟 CSV 和磁盘两路比较，合计 {picked} 行全部通过。', '',
              '| 集合 | 抽样种子 | 条数 | 抽取顺序索引 SHA-256 |', '|---|---:|---:|---|']
    for key, x in results.items():
        lines.append(f'| {key} | {x["sample_seed"]} | {x["picked"]} | `{x["sample_sha"]}` |')
    lines += ['', '## 6. 采样顺序与复现', '',
              '| 集合 | 采样器 | 与顺序读取位置不同的行数 | 前 8 个 split_index_0based |', '|---|---|---:|---|']
    for key, x in results.items():
        lines.append(f'| {key} | {x["sampler"]} | {x["displaced"]:,} | `{x["first"]}` |')
    lines += ['', '训练组是无放回的完整排列；验证和测试从索引 0 起逐行递增。以种子 42 重建新的训练加载器并完整遍历，'
              '逐项比较索引、ID 与分批大小，而非仅比对摘要。加载和迭代前后全局 CPU 随机状态相同。复现指重建后的第一轮；持续复用同一加载器会推进生成器状态。', '',
              '索引指纹按实际顺序将零基索引编码为小端 int64 连续字节后计算 SHA-256；抽样指纹同理。', '']
    for key, x in results.items():
        lines.append(f'- {key}：`{x["order_sha"]}`')
    lines += [f'- train 重建：`{train["replay_sha"]}`', '', '## 7. 尾批检查', '']
    for key, x in results.items():
        lines.append(f'- {key}：{x["batches"] - 1} × 64 + **{x["tail"]}** = {x["n"]:,}；尾批实际读取，索引完整覆盖，漏样 0。')
    lines += ['', '## 8. 新增文件与校验和', '', '| 项目相对路径 | SHA-256 |', '|---|---|']
    for name in CODE:
        lines.append(f'| [{name}](../{name}) | `{sha(ROOT / name)}` |')
    lines += ['| `reports/lesson06_dataloader_report.md` | 见下方独立校验清单 |',
              '| [reports/lesson06_dataloader.SHA256SUMS](lesson06_dataloader.SHA256SUMS) | 清单自身摘要由发布命令单独输出 |', '',
              '为避免自引用，清单覆盖三个新增代码文件及本报告，清单自身 SHA-256 在发布回执中记录。未改写历史基线、权重、已有报告或缓存。', '',
              '### 输入指纹（非新增文件）', '', f'- v1 `SHA256SUMS`：`{V1_SUMS}`',
              f'- 原 scaler（来源记录）：`{provenance["source_sha256"]["scaler_train_only.json"]}`',
              f'- 原 `src/har_lab/cnn.py`：`{sha(ROOT / "src/har_lab/cnn.py")}`']
    lines.extend(f'- `{name}`：`{value}`' for name, value in inputs.items())
    lines += ['', '## 9. 验收结果与复核命令', '',
              f'项目 HEAD `{head}`（新增文件以脚本摘要为准，未提交）。Python {platform.python_version()}、'
              f'PyTorch {torch.__version__}、NumPy {np.__version__}，CPU。', '',
              '| 验收项 | 实测 | 结论 |', '|---|---|---|',
              '| 1. 三个集合可读 | train / validation / test | PASS |',
              f'| 2. 数量 | {count:,}，分组数量见第 3 节 | PASS |',
              f'| 3. 批内数量和形状 | {batches} 批，八字段齐全 | PASS |',
              f'| 4. 随机 ID 和标签 | {picked} 行，0 错配 | PASS |',
              f'| 5. 两视图同索引 | 全量 {count:,} 对与归档精确一致 | PASS |',
              '| 6. 标签 | 1–6 保留，0–5 全覆盖 | PASS |',
              '| 7. 打乱和顺序 | 训练打乱，验证和测试顺序不变 | PASS |',
              '| 8. 尾批 | 三组完整保留，见第 7 节 | PASS |',
              '| 9. 有限性 | 所有数值张量均有限 | PASS |',
              f'| 10. 同种子重建 | 首轮与重建共 {train["batches"]} 对批次一致 | PASS |',
              f'| 补充单测 | {unit_count} 项通过；含非法标签、非有限值、形状、身份及 RNG 隔离 | PASS |',
              '| 完整性 | v1 清单与所用五个文件在验收前后摘要一致 | PASS |', '',
              '在仓库根目录执行下列只读命令。最后一个命令也会执行配对单测。本次发布运行增加 `--publish`，仅可在两个交付路径均不存在时使用。', '',
              '```powershell', 'python -B -X utf8 scripts/lesson06_stft/build.py --version v1 --verify',
              'python -B -X utf8 -m unittest discover -s tests_torch -p test_paired_data.py -v',
              'python -B -X utf8 scripts/verify_lesson06_dataloader.py', '```', '',
              '## 10. 尚未解决的问题与边界', '',
              '本阶段无未通过项。只验证当前 CPU 环境、v1 数据和单进程加载；未验证其他 PyTorch 版本的排列是否逐位一致，'
              '也未验证多进程、分布式采样、断点续训或模型效果。加载器按集合常驻内存，更大版本需另行评估内存。', '']
    return '\n'.join(lines)


def publish(text):
    with REPORT.open('x', encoding='utf-8', newline='\n') as f:
        f.write(text)
    require(REPORT.read_text(encoding='utf-8') == text, 'Report readback mismatch')
    with RECEIPT.open('x', encoding='utf-8', newline='\n') as f:
        for name in [*CODE, REPORT.relative_to(ROOT).as_posix()]:
            f.write(f'{sha(ROOT / name)}  {name}\n')
    for line in RECEIPT.read_text(encoding='utf-8').splitlines():
        require(sha(ROOT / line[66:]) == line[:64], f'Published checksum mismatch: {line}')
    print('REPORT', REPORT, sha(REPORT))
    print('RECEIPT', RECEIPT, sha(RECEIPT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publish', action='store_true', help='Exclusively create report and SHA256SUMS')
    args = parser.parse_args()
    if args.publish:
        for dest in [REPORT, RECEIPT]:
            require(dest.resolve() == dest and not os.path.lexists(dest), f'Unsafe or occupied: {dest}')
    torch.set_num_threads(1)
    inputs = check_inputs()
    suite = unittest.defaultTestLoader.discover(str(ROOT / 'tests_torch'), pattern='test_paired_data.py')
    tests = unittest.TextTestRunner(verbosity=2).run(suite)
    require(tests.wasSuccessful() and not tests.skipped and tests.testsRun >= 6, 'Unit checks incomplete')
    rows = read_manifest(DATA_DIR / 'sample_manifest.csv')
    state = torch.random.get_rng_state()
    result = {}
    for i, name in enumerate(SIZES):
        result[name] = inspect_split(name, rows[name], SAMPLE_SEED + i)
        print(name, json.dumps(result[name]), flush=True)
    require(torch.equal(state, torch.random.get_rng_state()), 'Data loading changed global CPU RNG')
    require(sum(r['n'] for r in result.values()) == 10299, 'Incomplete split coverage')
    require(check_inputs() == inputs, 'Input drift during acceptance')
    if args.publish:
        publish(report(result, inputs, tests.testsRun))
    print('DATASET_LOADER_PASS')


if __name__ == '__main__':
    main()
