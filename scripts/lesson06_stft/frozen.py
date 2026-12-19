"""Frozen UCI HAR source and paired NPZ contract. No fitting or split creation."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]
SOURCE = ROOT / 'data/processed/day01_data_20261026_run02_audit02'
AUDIT = ROOT / 'reports/lesson06_project_audit.md'
MANIFEST = 'splits/sample_manifest.csv'
SIZES = {'train': 6037, 'validation': 1315, 'test': 2947}
SUBJECTS = {'train': [7, 8, 11, 14, 15, 16, 17, 19, 21, 22, 23, 25, 26, 27, 28, 29, 30],
            'validation': [1, 3, 5, 6], 'test': [2, 4, 9, 10, 12, 13, 18, 20, 24]}
CHANNELS = [f'{sensor}_{axis}' for sensor in ('body_acc', 'body_gyro', 'total_acc') for axis in 'xyz']
ACTIVITIES = ['WALKING', 'WALKING_UPSTAIRS', 'WALKING_DOWNSTAIRS', 'SITTING', 'STANDING', 'LAYING']
COLUMNS = ['sample_id', 'split', 'split_index_0based', 'official_split', 'official_row_1based',
           'subject_id', 'activity_id', 'activity_name']
FILES = [f'{s}_standardized.npz' for s in SIZES] + ['scaler_train_only.json', MANIFEST, 'splits/split_metadata.json']
Arrays = Dict[str, np.ndarray]
Rows = List[Dict[str, str]]


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def sha(file: Path) -> str:
    digest = hashlib.sha256()
    with file.open('rb') as src:
        for part in iter(lambda: src.read(1024 * 1024), b''):
            digest.update(part)
    return digest.hexdigest()


def save_json(file: Path, value: Any) -> None:
    with file.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def verify_frozen() -> Dict[str, str]:
    text = AUDIT.read_text(encoding='utf-8-sig')
    records = re.findall(r'^\|\s*`([^`]+)`\s*\|\s*`([0-9a-f]{64})`\s*\|\s*$', text, re.M)
    result = {}
    for name in FILES:
        expected = [digest for key, digest in records if key == name]
        require(len(expected) == 1, f'Audit hash absent or ambiguous: {name}')
        actual = sha(SOURCE / name)
        require(actual == expected[0], f'Frozen SHA-256 mismatch {name}: {actual} != {expected[0]}')
        result[name] = actual
    return result


def read_manifest(path: Path) -> Dict[str, Rows]:
    """Require the recorded order. Never sort, repair IDs or regenerate a split."""
    with path.open(encoding='utf-8-sig', newline='') as src:
        reader = csv.DictReader(src, strict=True)
        require(reader.fieldnames == COLUMNS, f'Unexpected manifest header: {reader.fieldnames}')
        items = list(reader)
    require(len(items) == 10299, f'Manifest count: {len(items)}')
    ids, keys = set(), set()
    offset = 0
    result = {}
    for split, n in SIZES.items():
        part = items[offset:offset + n]
        official = 'test' if split == 'test' else 'train'
        last = 0
        for i, row in enumerate(part):
            where = f'{split}[{i}] CSV line {offset+i+2}'
            require(set(row) == set(COLUMNS) and all(v and v.strip() == v for v in row.values()),
                    f'{where}: missing/extra field or whitespace')
            require(row['split'] == split and row['split_index_0based'] == str(i), f'{where}: split/order')
            require(row['official_split'] == official, f'{where}: official split')
            num = int(row['official_row_1based'])
            key = (official, num)
            require(last < num <= (2947 if official == 'test' else 7352) and key not in keys,
                    f'{where}: duplicated or out-of-order official row {key}')
            last = num
            require(row['sample_id'] not in ids, f'{where}: duplicate sample_id {row["sample_id"]}')
            require(int(row['subject_id']) in SUBJECTS[split], f'{where}: subject leakage')
            y = int(row['activity_id'])
            require(1 <= y <= 6 and ACTIVITIES[y-1] == row['activity_name'], f'{where}: label/name')
            ids.add(row['sample_id'])
            keys.add(key)
        offset += n
        result[split] = part
    require(len(keys) == len(ids) == offset == 10299, 'Identity coverage incomplete')
    return result


def load_npz(file: Path) -> Arrays:
    with np.load(file, allow_pickle=False) as z:
        require(len(set(z.files)) == len(z.files), f'Duplicate key: {file.name}')
        return {key: z[key] for key in z.files}


def read_source(split: str, rows: Rows) -> Arrays:
    z = load_npz(SOURCE / f'{split}_standardized.npz')
    n = SIZES[split]
    require(len(rows) == n, f'{split}: wrong row count')
    require(set(z) == {'X', 'y', 'subject', 'official_row_1based', 'channels'}, f'{split}: NPZ keys')
    for key, dtype, shape in [('X', np.float32, (n, 128, 9)), ('y', np.int64, (n,)),
                              ('subject', np.int64, (n,)), ('official_row_1based', np.int32, (n,))]:
        a = z[key]
        require(a.shape == shape and a.dtype == dtype and np.isfinite(a).all(),
                f'{split}/{key}: invalid shape, dtype or values: {a.shape}, {a.dtype}')
    require(z['channels'].tolist() == CHANNELS, f'{split}: channel order')
    require(np.unique(z['subject']).tolist() == SUBJECTS[split], f'{split}: subject set')
    require(np.unique(z['y']).tolist() == list(range(1, 7)), f'{split}: labels')
    # Look up the real official row, person and class at each manifest index.
    idx = np.array([int(r['split_index_0based']) for r in rows], dtype=np.int64)
    require(np.array_equal(idx, np.arange(n)), f'{split}: index coverage/order')
    for source, field in [('subject', 'subject_id'), ('y', 'activity_id'), ('official_row_1based', 'official_row_1based')]:
        bad = np.flatnonzero(z[source][idx] != np.array([int(r[field]) for r in rows]))
        require(not bad.size, f'{split}/{field}: mismatched indices {bad[:5].tolist()}')
    pair = {'raw': z['X'][idx], 'y': z['y'][idx], 'subject_id': z['subject'][idx],
            'official_row_1based': z['official_row_1based'][idx], 'channels': z['channels'],
            'split_index_0based': idx}
    for field in ('sample_id', 'split', 'official_split', 'activity_name'):
        pair[field] = np.asarray([r[field] for r in rows], dtype=np.str_)
    require(pair['raw'].tobytes() == z['X'].tobytes(), f'{split}: Raw bytes changed')
    return pair


def save_cache(file: Path, pair: Arrays, stft: np.ndarray) -> None:
    with file.open('xb') as stream:
        np.savez(stream, **pair, stft=stft)


def compare_cache(split: str, pair: Arrays, disk: Arrays, rows: Rows) -> dict:
    n = SIZES[split]
    require(set(disk) == set(pair) | {'stft'}, f'{split}: output keys')
    for k, src in pair.items():
        dst = disk[k]
        require(dst.shape == src.shape and dst.dtype == src.dtype and dst.tobytes() == src.tobytes(),
                f'{split}: cached {k} differs in shape, dtype, order or bytes')
    require(disk['channels'].tolist() == CHANNELS, f'{split}: cached channel order')
    require(np.isfinite(disk['raw']).all(), f'{split}: nonfinite Raw')
    for i, r in enumerate(rows):
        # Direct comparison against the copied eight-field manifest, including the true ID.
        for col in COLUMNS:
            key = 'y' if col == 'activity_id' else col
            require(str(disk[key][i]) == r[col], f'{split}[{i}]: {col} mismatch on readback')
    require(len(set(disk['sample_id'].tolist())) == n, f'{split}: duplicate output IDs')
    return {'n': n, 'raw_shape': list(disk['raw'].shape), 'y_shape': list(disk['y'].shape),
            'raw_dtype': str(disk['raw'].dtype), 'y_dtype': str(disk['y'].dtype),
            'raw_byte_equal': True, 'raw_finite': True, 'matched_rows': n, 'identity_errors': 0,
            'subjects': np.unique(disk['subject_id']).tolist(), 'channels': disk['channels'].tolist(),
            'label_counts_1_to_6': np.bincount(disk['y'], minlength=7)[1:].tolist()}
