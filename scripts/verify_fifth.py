"""Check fifth_v1 without training or forwarding any window.

Default: stdlib only, published aggregates and exact artifact bytes.
--local: also inspect trusted original checkpoints, logs and predictions.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
PUB = ROOT / 'reports/fifth_v1'
OUT = ROOT / 'outputs/fifth_v1'
CFG_PATH = ROOT / 'configs/fifth_v1.json'
MODELS = ('R', 'I', 'C', 'D', 'Gpost', 'Gpre', 'X')
SEEDS = (42, 43, 44)


def require(ok, label):
    if not ok:
        raise ValueError(str(label))


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def table(name):
    with (PUB / 'tables' / (name + '.csv')).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def close(a, b, label):
    require(math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-10), (label, a, b))


def manifest(path, base):
    seen = set()
    for line in path.read_text(encoding='utf8').splitlines():
        digest, name = line.split('  ', 1)
        f = (base / name).resolve()
        require(base.resolve() in f.parents and name not in seen and sha(f) == digest, name)
        seen.add(name)
    return seen


def public():
    cfg = read(CFG_PATH)
    checks = read(PUB / 'tables/checks.json')
    require(checks['status'] == 'ANALYSIS_PASS' and checks['config_sha'] == sha(CFG_PATH)
            and cfg['manifest_sha256'] == checks['cache_seal'], 'config')
    require([checks[x] for x in ('trained', 'decision', 'predictions', 'epoch_records')] ==
            [18, 3, 61887, 439], 'counts')
    files = manifest(PUB / 'SHA256SUMS', PUB)
    tex = (PUB / 'report.tex').read_text(encoding='utf8')
    charts = re.findall(r'\\includegraphics(?:\[[^]]*\])?\{figures/([^{}]+)\.pdf\}', tex)
    require(len(charts) == len(set(charts)) == 15, 'figure references')
    expected = {'README.md', 'report.pdf', 'report.tex', 'fifth_flow.drawio'}
    expected.update('tables/' + name + '.csv' for name in ('history', 'classes', 'confusions', 'events', 'paired', 'runs', 'summary'))
    expected.add('tables/checks.json')
    expected.update('teaching/' + name + '.svg' for name in ('fft_stft', 'gate_order', 'teaching_scales'))
    expected.update('figures/' + name + '.' + ext for name in charts for ext in ('svg', 'pdf', 'png'))
    require(files == expected, files ^ expected)
    for name in files:
        if name.endswith(('.svg', '.drawio')):
            ET.parse(PUB / name)
    run_list = table('runs')
    runs = {(r['model'], int(r['seed'])): r for r in run_list}
    require(len(run_list) == 21 and set(runs) == {(m, s) for m in MODELS for s in SEEDS}, 'run grid')
    history, classes, matrices = table('history'), table('classes'), table('confusions')
    require((len(history), len(classes), len(matrices)) == (439, 126, 126), 'table sizes')
    for (model, seed), r in runs.items():
        def select(rows):
            return [x for x in rows if x['model'] == model and int(x['seed']) == seed]
        key = r['id']
        require(key == f'{model}_seed{seed}' and int(r['params']) == cfg['params'][model], key)
        require(re.fullmatch('[0-9a-f]{64}', r['pred_sha']) and float(r['infer_ms']) > 0, key)
        cm = select(matrices)
        require([int(a['true']) for a in cm] == list(range(6)), key)
        c = [[int(a['pred' + str(j)]) for j in range(6)] for a in cm]
        require([sum(a) for a in c] == [496, 471, 420, 491, 532, 537] and min(map(min, c)) >= 0, key)
        values = []
        cr = select(classes)
        require([x['label'] for x in cr] == cfg['labels'], key)
        for j, x in enumerate(cr):
            t, p, a = sum(c[j]), sum(z[j] for z in c), c[j][j]
            values.append(200 * a / (t + p))
            for k, v in [('support', t), ('precision', 100 * a / max(1, p)), ('recall', 100 * a / t), ('f1', values[-1])]:
                close(x[k], v, key + k)
        close(r['test_f1'], statistics.mean(values), key)
        close(r['test_acc'], 100 * sum(c[j][j] for j in range(6)) / 2947, key)
        h = select(history)
        require(len(h) == int(r['epochs']) and [int(x['epoch']) for x in h] == list(range(1, len(h) + 1)), key)
        close(sum(float(x['seconds']) for x in h), r['train_s'], key)
        if model == 'D':
            parents = [runs[m, seed] for m in ('R', 'I')]
            require(not h and not r['epoch'] and int(r['trainable']) == 0 and
                    r['best_sha'] == ';'.join(x['best_sha'] for x in parents), key)
            close(r['reuse_s'], sum(float(x['train_s']) for x in parents), key)
        else:
            require(re.fullmatch('[0-9a-f]{64}', r['best_sha']) and 1 <= len(h) <= 30, key)
            best = max(h, key=lambda x: (float(x['validation_macro_f1']), -float(x['validation_loss'])))
            close(r['epoch'], best['epoch'], key)
            require(len(h) == 30 or len(h) - int(best['epoch']) == 8, key)
            close(r['val_f1'], 100 * float(best['validation_macro_f1']), key)
            close(r['val_loss'], best['validation_loss'], key)
    summary = table('summary')
    require([x['model'] for x in summary] == list(MODELS), 'summary order')
    for x in summary:
        m = x['model']
        require(int(x['params']) == cfg['params'][m], m)
        for f in ('val_f1', 'test_f1', 'test_acc', 'train_s', 'reuse_s', 'infer_ms'):
            values = [float(runs[m, s][f]) for s in SEEDS]
            close(x[f], statistics.mean(values), (m, f))
            close(x[f + '_sd'], statistics.stdev(values), (m, f, 'sample SD'))
    pairs = table('paired')
    require(len(pairs) == len({(x['left'], x['right']) for x in pairs}) == 14, 'pairs')
    for x in pairs:
        a, b = x['left'], x['right']
        def diff(k):
            return [float(runs[a, s][k]) - float(runs[b, s][k]) for s in SEEDS]
        ds = diff('test_f1')
        for s, d in zip(SEEDS, ds):
            close(x['s' + str(s)], d, (a, b, s))
        for field, val in [('mean', statistics.mean(ds)), ('sd', statistics.stdev(ds)), ('wins', sum(d > 0 for d in ds)),
                           ('params', diff('params')[0]), ('val_mean', statistics.mean(diff('val_f1'))),
                           ('train_s', statistics.mean(diff('train_s'))), ('infer_ms', statistics.mean(diff('infer_ms')))]:
            close(x[field], val, (a, b, field))
    print('PUBLIC_PASS: 60 files, 15 chart sets, 21 runs, 439 epochs, 126 class rows, 14 paired comparisons')


def local():
    # Use only the model/metric checks, never analyze() or inspect_fixed().
    import numpy as np
    import pandas as pd
    import torch
    import fifth_analyze as audit
    torch.set_num_threads(6)
    cfg = read(CFG_PATH)
    data = ROOT / cfg['data']
    gate = read(OUT / 'engineering_pass.json')
    record = read(OUT / 'audit/audit.json')
    require(gate['status'] == 'ENGINEERING_PASS' and record['status'] == 'AUDIT_PASS', 'gates')
    for i, ev in enumerate(gate['evidence']):
        require(sha(OUT / ev.get('evidence', f'audit/engineering_test_{i}.log')) == ev['sha256'], ev.get('evidence', i))
    for i, ev in enumerate(record['checks']):
        require(ev['code'] == 0 and sha(OUT / f'audit/gate{i}.log') == ev['sha256'], i)
    for key, path in [('trainer', 'scripts/fifth.py'), ('model', 'src/har_lab/fusion.py'), ('config', 'configs/fifth_v1.json')]:
        require(gate[key + '_sha256'] == sha(ROOT / path), key)
    require(sha(data / 'SHA256SUMS') == cfg['manifest_sha256'], 'cache seal')
    manifest(data / 'SHA256SUMS', data)
    for name, digest in record['input'].items():
        require(sha(data / name) == digest, name)
    require(sha(ROOT / 'src/har_lab/paired_data.py') == record['reviewed']['src/har_lab/paired_data.py'], 'loader')
    for p in (PUB / 'tables').iterdir():
        require(sha(p) == sha(OUT / 'analysis/tables' / p.name), p)
    meta = pd.read_csv(data / 'sample_manifest.csv').query("split == 'test'").reset_index(drop=True)
    require(len(meta) == meta.sample_id.nunique() == 2947 and meta.subject_id.nunique() == 9, 'meta')
    meta['target'] = meta.activity_id - 1
    grid = [f'{m}_seed{s}' for m in cfg['order'] for s in SEEDS]
    require(sorted(p.name for p in (OUT / 'formal').iterdir() if p.is_dir()) == sorted(grid), 'formal')
    test_log = (OUT / 'test_process.log').read_text(encoding='utf8').splitlines()
    expected = []
    for m in cfg['order']:
        for s in SEEDS:
            f1 = read(audit.run_dir(m, s) / 'test.json')['macro_f1']
            expected.append(f'TEST {m} {s} {f1}')
    require(test_log == expected + ['EXIT 0'], 'test log or order')
    rows, history, cases, missing, members = [], [], {}, [], []
    events = table('events')
    require(len(events) == 108, 'event grid')
    examples = read(OUT / 'analysis/examples.json')
    for seed in SEEDS:
        preds = {}
        for m in MODELS:
            p, t = audit.run_check(m, seed, meta, rows, history)
            preds[m] = p
            if m == 'D':
                require(t['incremental_training_seconds'] == 0, 'D train cost')
                continue
            folder = audit.run_dir(m, seed)
            status, done = read(folder / 'status.json'), read(folder / 'complete.json')
            require(status['identity'] == done['identity'] and status['epoch'] == done['epochs']
                    and status['best'] == done['best'], folder)
            log = (folder / 'process.log').read_text(encoding='utf8')
            require(log.strip().endswith('EXIT 0'), folder)
            found = re.findall(rf'^{m} {seed} epoch (\d+) val_f1 ([\d.]+) sec ([\d.]+)', log, re.M)
            h = history[-done['epochs']:]
            indices = [int(a) for a, _, _ in found]
            require(indices == sorted(set(indices)), folder)
            for j, score, elapsed in found:
                item = h[int(j) - 1]
                close(round(item['validation_macro_f1'], 6), score, folder)
                close(round(item['seconds'], 2), elapsed, folder)
            for j in range(1, len(h) + 1):
                if j not in indices:
                    require(f'RESUME {m} {seed} {j}' in log and 'PermissionError' in log, folder)
                    missing.append((m, seed, j))
        avg = (preds['R'][audit.PROBS].to_numpy(dtype='float32') + preds['I'][audit.PROBS].to_numpy(dtype='float32')) / 2
        np.testing.assert_array_equal(avg, preds['D'][audit.PROBS].to_numpy())
        r, i, c = [preds[k].correct.to_numpy(dtype=bool) for k in ('R', 'I', 'C')]
        for m in MODELS[2:]:
            f = preds[m].correct.to_numpy(dtype=bool)
            for event, mask in zip(audit.EVENTS, (~r&i&f, r&~i&f, ~r&~i&f, r&~f, i&~f, r&i&~f, ~c&f, c&~f)):
                if event.startswith('C') and m not in ('Gpost', 'Gpre', 'X'):
                    continue
                indices = np.flatnonzero(mask)
                rec, = [e for e in events if (int(e['seed']), e['model'], e['event']) == (seed, m, event)]
                close(rec['count'], len(indices), event)
                close(rec['percent'], 100 * len(indices) / len(meta), event)
                for j in indices:
                    members.append((seed, m, event, int(j), meta.sample_id[j]))
                if len(indices):
                    j = int(indices[0])
                    if event not in cases or (seed, j) < cases[event][:2]:
                        cases[event] = (seed, j, m)
        for event, e in examples.items():
            if e['seed'] != seed:
                continue
            j = e['index']
            require((e['sample_id'], e['subject'], e['target']) == (meta.sample_id[j], meta.subject_id[j], meta.target[j]), event)
            for m, p in preds.items():
                require(e[m]['prediction'] == p.prediction[j], event)
                np.testing.assert_array_equal(e[m]['probs'], p.loc[j, audit.PROBS].to_numpy(dtype=float))
        if seed == 42:
            tr = read(OUT / 'analysis/trace.json')
            require((tr['seed'], tr['index'], tr['id'], tr['subject'], tr['label'], tr['prediction']) ==
                    (seed, 0, meta.sample_id[0], meta.subject_id[0], meta.activity_id[0], preds['C'].prediction[0]), 'trace')
            z = np.exp(np.array(tr['logits']) - max(tr['logits']))
            np.testing.assert_allclose(z / z.sum(), tr['probability'], atol=3e-7)
            np.testing.assert_allclose(tr['probability'], preds['C'].loc[0, audit.PROBS].to_numpy(dtype=float), atol=3e-6)
    require(len(cases) == len(examples) == 8 and cases == {k:(v['seed'], v['index'], v['model']) for k,v in examples.items()}, 'cases')
    require(members == list(pd.read_csv(OUT / 'analysis/event_ids.csv').itertuples(index=False, name=None)), 'event membership')
    for name, records in [('runs', rows), ('history', history)]:
        pd.testing.assert_frame_equal(pd.DataFrame(records), pd.read_csv(PUB / 'tables' / (name + '.csv'), float_precision='round_trip'), check_exact=True)
    print('LOCAL_PASS: 18 best/last pairs, 21 tests, 61887 predictions, 3 exact D averages, 439 histories, 8 cases')
    print('Epochs saved before interruption without a console row (checkpoint verified):', missing)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--local', action='store_true', help='Only for the trusted, private run directory')
    args = cli.parse_args()
    public()
    if args.local:
        local()
