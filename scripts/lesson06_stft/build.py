"""Build a new paired cache, or independently verify one in read-only mode."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from itertools import combinations

import matplotlib
import numpy as np
import PIL
import torch

from frozen import (AUDIT, CHANNELS, CODE, MANIFEST, ROOT, SIZES, SOURCE, compare_cache,
                    load_npz, read_manifest, read_source, require, save_cache, save_json, sha, verify_frozen)
from figures import check_png, plot_identity, render
from spectrum import BATCH, DFT_ATOL, FFT_ATOL, config, transform, verify_spectrum
from report import make_report

CONFIG = CODE / 'stft_config.json'
CACHE_NAME = 'day01_data_20261026_run02_stft_'


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def git(*args: str) -> str:
    output = subprocess.check_output(['git', '--no-optional-locks', '-c', 'core.quotepath=false', *args], cwd=ROOT)
    return output.decode('utf-8').rstrip()


def sources() -> dict:
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted([*CODE.glob('*.py'), CONFIG])}


def copy_new(src: Path, target: Path) -> None:
    with src.open('rb') as inp, target.open('xb') as out:
        shutil.copyfileobj(inp, out)
    require(sha(src) == sha(target), f'Byte copy failed: {src} -> {target}')


def check_sources() -> tuple:
    c = config(CONFIG)
    frozen = verify_frozen()
    rows = read_manifest(SOURCE / MANIFEST)
    print('Frozen SHA-256 vs audit: 6/6', json.dumps(frozen))
    print('Fixed parameters:', json.dumps(c))
    print('Manifest: 10299 distinct sample IDs and official (split, row) keys, original order')
    for split in SIZES:
        data = read_source(split, rows[split])
        print(split, 'source', data['raw'].shape, data['raw'].dtype, data['y'].shape,
              'IDs', data['sample_id'][0], data['sample_id'][-1], 'channel order', data['channels'].tolist())
    return c, frozen, rows


def check_disjoint(details: dict) -> dict:
    overlap = {f'{a}/{b}': sorted(set(details[a]['subjects']) & set(details[b]['subjects']))
               for a, b in combinations(SIZES, 2)}
    require(not any(overlap.values()), f'Subject leakage: {overlap}')
    require(sum(v['matched_rows'] for v in details.values()) == 10299, 'Incomplete row coverage')
    require(sum(v['elements_checked'] for v in details.values()) == 10299 * 9 * 17 * 17, 'Incomplete spectral coverage')
    return overlap


def audit_npz(file: Path, split: str, rows: list, c: dict) -> tuple:
    source = read_source(split, rows)
    disk = load_npz(file)
    stats = compare_cache(split, source, disk, rows)
    stats.update(verify_spectrum(split, source, disk, c))
    print(now(), 'Readback + NumPy FFT + random direct DFT:', split,
          json.dumps({key: val for key, val in stats.items() if key != 'random_samples'}))
    return stats, disk


def inventory(out: Path, *, include_log: bool = True) -> dict:
    excluded = {out / 'SHA256SUMS'}
    if not include_log:
        excluded.add(out / 'build.log')
    return {path.relative_to(out).as_posix(): sha(path) for path in sorted(out.rglob('*'))
            if path.is_file() and path not in excluded}


def check_sums(out: Path) -> dict:
    recorded = {}
    for line in (out / 'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        digest, rel = line.split('  ', 1)
        require(rel not in recorded and re.fullmatch('[a-f0-9]{64}', digest) is not None, f'Bad checksum line: {line}')
        recorded[rel] = digest
    actual = inventory(out)
    bad = [k for k in sorted(set(actual) | set(recorded)) if recorded.get(k) != actual.get(k)]
    require(not bad, f'SHA256SUMS mismatch or missing file: {bad}')
    return recorded


def build_payload(out: Path, version: str) -> dict:
    started = now()
    print(started, sys.executable, sys.argv, 'cwd:', Path.cwd(), 'target:', out)
    c, frozen, rows = check_sources()
    prov = {'version': version, 'started_utc': started, 'root': str(ROOT), 'git_head': git('rev-parse', 'HEAD'),
            'git_status_at_start': git('status', '--porcelain=v1', '--untracked-files=all').splitlines(),
            'source': SOURCE.relative_to(ROOT).as_posix(), 'source_sha256': frozen,
            'audit': AUDIT.relative_to(ROOT).as_posix(), 'audit_sha256': sha(AUDIT),
            'code_sha256': sources(), 'python': platform.python_version(), 'torch': str(torch.__version__),
            'numpy': np.__version__, 'matplotlib': matplotlib.__version__, 'pillow': PIL.__version__,
            'device': 'cpu', 'threads': torch.get_num_threads(), 'batch_size': BATCH,
            'calculation': 'float64 / complex128', 'storage': 'float32', 'axis_order': ['N', 'channel', 'frequency', 'frame'],
            'raw': 'X[split_index_0based], original float32, no fitting or rescaling',
            'identity': 'sample_id from frozen manifest only; same row for both views; y = activity_id in 1..6',
            'command': f'python -B -X utf8 {CODE.relative_to(ROOT).as_posix()}/build.py --version {version}'}
    print('Provenance:', json.dumps(prov, ensure_ascii=False))
    save_json(out / 'source_provenance.json', prov)
    copy_new(CONFIG, out / 'stft_config.json')
    copy_new(SOURCE / MANIFEST, out / 'sample_manifest.csv')
    copied = read_manifest(out / 'sample_manifest.csv')
    require(rows == copied, 'Manifest contents changed during copy')
    details = {}
    for split in SIZES:
        inp = read_source(split, rows[split])
        spectrum = transform(inp['raw'], c, split)
        cache = out / f'{split}_raw_stft.npz'
        save_cache(cache, inp, spectrum)
        del inp
        details[split], disk = audit_npz(cache, split, copied[split], c)
        require(np.array_equal(spectrum, disk['stft']), f'{split}: spectrum changed after serialization')
        if split == 'train':
            plots = render(out / 'figures', disk, c)
            print(now(), 'Figures verified:', json.dumps(plots))
        del disk, spectrum
    overlap = check_disjoint(details)
    after = verify_frozen()
    require(frozen == after and sha(AUDIT) == prov['audit_sha256'], 'Frozen source or audit changed')
    require(sources() == prov['code_sha256'], 'Code changed while building')
    require(sha(out / 'sample_manifest.csv') == after[MANIFEST], 'Manifest digest changed')
    require(config(out / 'stft_config.json') == c, 'Output configuration changed')
    # The log is still open; hash it only after its final flush and close.
    hashes = inventory(out, include_log=False)
    require(all(sha(out / name) == digest for name, digest in hashes.items()), 'Unstable payload hash')
    stats = {'status': 'PASS', 'splits': details, 'rows': sum(x['matched_rows'] for x in details.values()),
             'sample_id_unique': 10299, 'official_keys_unique': 10299, 'manifest_byte_equal': True,
             'subject_intersections': overlap, 'channel_order': CHANNELS, 'fft_atol': FFT_ATOL, 'dft_atol': DFT_ATOL,
             'rtol': 0, 'figures': plots, 'frozen_sha256_after': after, 'payload_sha256': hashes,
             'completed_checks_utc': now()}
    save_json(out / 'data_audit.json', stats)
    require(json.loads((out / 'data_audit.json').read_text(encoding='utf-8')) == stats, 'Audit readback failed')
    print(now(), 'PASS: all numerical, identity, shape, plot, and input digest checks; overlap:', overlap)
    print('Payload digests:', json.dumps(hashes))
    return stats


def check_package(out: Path, deep: bool) -> tuple:
    sums = check_sums(out)
    audit = json.loads((out / 'data_audit.json').read_text(encoding='utf-8'))
    prov = json.loads((out / 'source_provenance.json').read_text(encoding='utf-8'))
    require(audit['status'] == 'PASS' and audit['rows'] == 10299, 'Incomplete data audit')
    require(audit['payload_sha256'] == {k: v for k, v in sums.items() if k not in ('build.log', 'data_audit.json')},
            'Payload differs from audited checksums')
    require(sha(AUDIT) == prov['audit_sha256'] and sources() == prov['code_sha256'], 'Audit or code drift')
    require(verify_frozen() == prov['source_sha256'] == audit['frozen_sha256_after'], 'Frozen hash mismatch')
    require(sums['sample_manifest.csv'] == prov['source_sha256'][MANIFEST], 'Wrong cached manifest')
    c = config(out / 'stft_config.json')
    require(sha(CONFIG) == sums['stft_config.json'], 'Config byte mismatch')
    images = audit['figures']['png_size_px']
    require(len(images) == 7 and len(audit['figures']['selected']) == 3, 'Missing views')
    for filename, shape in images.items():
        require(check_png(out / 'figures' / filename) == shape, 'Figure dimensions changed')
    if deep:
        rows = read_manifest(SOURCE / MANIFEST)
        require(rows == read_manifest(out / 'sample_manifest.csv'), 'Manifest drift')
        details = {}
        for split in SIZES:
            details[split], disk = audit_npz(out / f'{split}_raw_stft.npz', split, rows[split], c)
            if split == 'train':
                for selected, actual in zip(audit['figures']['selected'], plot_identity(disk)):
                    require(all(selected[k] == value for k, value in actual.items()), 'Figure identity mismatch')
            del disk
        require(details == audit['splits'] and check_disjoint(details) == audit['subject_intersections'],
                'Independent audit disagrees with data_audit.json')
    return prov, audit, c, sums


def report_text(out: Path, deep: bool) -> str:
    prov, stats, c, sums = check_package(out, deep)
    text = make_report(out, prov, stats, c, dict(sums, SHA256SUMS=sha(out / 'SHA256SUMS')))
    for href in re.findall(r'\]\(([^)]+)\)', text):
        require((ROOT / 'reports' / href).is_file(), f'Missing report target {href}')
    return text


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--verify', action='store_true', help='read-only full cache and report verification')
    mode.add_argument('--preflight', action='store_true', help='read-only contract check before first build')
    parser.add_argument('--version', default='v1', help='fresh version e.g. v1 or v2, no paths')
    args = parser.parse_args()
    require(re.fullmatch('v[1-9][0-9]*', args.version) is not None, 'Invalid version')
    out = SOURCE.parent / (CACHE_NAME + args.version)
    suffix = '' if args.version == 'v1' else '_' + args.version
    report = ROOT / 'reports' / f'lesson06_stft_build_report{suffix}.md'
    require(out.resolve() == out and report.resolve() == report and SOURCE.resolve() == SOURCE, 'Unexpected symlink')
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.verify:
        text = report_text(out, deep=True)
        require(report.read_bytes() == text.encode('utf-8'), 'Report does not match package')
        print('VERIFY_PASS', out, 'report_sha256:', sha(report))
        return
    for item in (out, report):
        if os.path.lexists(item):
            raise FileExistsError(f'No overwrite: {item}. Use --verify or a new --version.')
    require(shutil.disk_usage(out.parent).free > 350 * 1024**2, 'Insufficient free space')
    if args.preflight:
        check_sources()
        print('PREFLIGHT_PASS', out, report)
        return
    out.mkdir(exist_ok=False)
    try:
        with (out / 'build.log').open('x', encoding='utf-8', newline='\n', buffering=1) as log:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                try:
                    build_payload(out, args.version)
                except BaseException:
                    traceback.print_exc()
                    raise
        with (out / 'SHA256SUMS').open('x', encoding='utf-8', newline='\n') as stream:
            for name, digest in inventory(out).items():
                stream.write(f'{digest}  {name}\n')
        text = report_text(out, deep=False)
        with report.open('xb') as stream:
            stream.write(text.encode('utf-8'))
        require(report.read_bytes() == text.encode('utf-8'), 'Report readback failed')
    except BaseException:
        with (out / 'BUILD_FAILED.log').open('x', encoding='utf-8') as f:
            traceback.print_exc(file=f)
        raise
    print('BUILD_PASS', out, 'report:', report, 'report_sha256:', sha(report))


if __name__ == '__main__':
    run()
