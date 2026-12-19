"""Verify the standalone fifth-study delivery, using only the standard library."""
import csv
import hashlib
import json
from pathlib import Path
import re
from statistics import mean, stdev
from urllib.parse import unquote, urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ORIGINAL = HERE.parent / 'fifth_v1'
MODELS = ['R', 'I', 'C', 'D', 'Gpost', 'Gpre', 'X']
SEEDS = (42, 43, 44)
SAMPLES = ('train_001397', 'train_001344', 'test_000032', 'test_000309', 'test_000467')


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def text(name):
    return (HERE / name).read_text(encoding='utf-8')


def table(name):
    with (ORIGINAL / 'tables' / (name + '.csv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def label(model):
    return {'Gpost': 'G后', 'Gpre': 'G前'}.get(model, model)


def check_files():
    names = set()
    for line in text('SHA256SUMS').splitlines():
        h, name = line.split('  ', 1)
        p = (HERE / name).resolve()
        require(HERE in p.parents and name not in names and digest(p) == h, name)
        names.add(name)
    expected = set(('.gitattributes README.md CHECKLIST.md skill_usage.md codex_prompt.txt '
                    'codex_answer.txt codex_receipt.json report.pdf mobile.pdf layout.json '
                    'report.tex mobile.tex answers.tex cases.tex results.tex overview.tex '
                    'audit.tex codex_status.tex render_views.py verify.py').split())
    expected.update('views/' + sample + '_' + view + '.pdf' for sample in SAMPLES for view in ('raw', 'stft'))
    require(names == expected, sorted(expected ^ names))
    for name in names:
        if name.endswith('.pdf'):
            data = (HERE / name).read_bytes()
            require(data.startswith(b'%PDF-') and b'%%EOF' in data[-1024:], name)
        if name.endswith('.md'):
            for href in re.findall(r'\]\(([^)\s]+)\)', text(name)):
                ref = urlsplit(href)
                if not ref.scheme and ref.path:
                    p = (HERE / unquote(ref.path)).resolve()
                    require(ROOT in p.parents and p.exists(), href)
    require(digest(ORIGINAL / 'report.pdf') == 'acabd2ba9d0769b1e261ae45662bea6ccb885647378dce5a3dad02bef573fd9c', 'original PDF')
    for name in ('report', 'mobile'):
        record = json.loads(text('layout.json'))['documents'][name]
        require(record['sha256'] == digest(HERE / (name + '.pdf')), name)
        mobile = name == 'mobile'
        require(record['pages'] == (28 if mobile else 14) and not record['issues'], name)
        require(record['render_width_px'] == (390 if mobile else 1440), 'viewport: ' + name)
        require(record['question_pages'] == (list(range(19, 27)) if mobile else list(range(10, 14))), 'question pages')
        require(record['paired_view_pages'] == ([7, 8, 16, 17, 18] if mobile else [4, 8, 9]), 'paired figures')
        require(record['min_edge_margin_px'] >= 4 and record['fonts_embedded_unicode'] > 0, 'render: ' + name)
    require(re.findall(r'\\question\{(\d+)\}', text('answers.tex')) == list('12345678'), 'eight questions')
    samples = re.findall(r'\\panel\{([^}]+)\}', text('report.tex') + text('cases.tex'))
    require(samples == list(SAMPLES), samples)
    receipt = json.loads(text('codex_receipt.json'))
    attempts = receipt['attempts']
    require([a['exit'] for a in attempts] == [1, 1, 0], 'Codex execution sequence')
    require(all(a['head'] == '3951d6769a5ddacb1d9f5a201653d5f11830708d' and
                a['input_sha'] == digest(HERE / 'codex_prompt.txt') for a in attempts), 'base and prompt')
    last = attempts[-1]
    require(receipt['answer_sha256'] == digest(HERE / 'codex_answer.txt'), 'answer')
    require(last['steps'][0]['docs'] == ['SKILL.md'] and all(i['exit'] == 0 for i in last['steps']), 'skill')
    output = last['steps'][-1]['public_pass']
    require(output.startswith('PUBLIC_PASS:') and output in text('codex_answer.txt'), 'actual output')
    return len(names)


def check_numbers():
    runs = {(r['model'], int(r['seed'])): r for r in table('runs')}
    summary = {r['model']: r for r in table('summary')}
    confusion = {(r['model'], int(r['seed']), int(r['true'])): r for r in table('confusions')}
    require(len(runs) == 21 and len(summary) == 7 and len(confusion) == 126, 'coverage')
    rows = []

    def check(file, values):
        line = ' & '.join(values) + r'\\'
        require(line in text(file + '.tex').splitlines(), line)
        rows.append(line)

    for m in MODELS:
        a = summary[m]
        s = runs[m, 42]
        l = label(m)
        check('overview', [l] + [format(float(a[k]), '.3f') for k in ('val_f1', 'test_f1', 'test_f1_sd')])
        check('results', [l] + [format(float(s[k]), '.3f') for k in ('val_f1', 'test_acc', 'test_f1')])
        epochs = ['R/I' if m == 'D' else str(int(float(runs[m, j]['epoch']))) + '/' + runs[m, j]['epochs'] for j in SEEDS]
        check('results', [l, format(int(a['params']), ',')] + epochs)
        check('results', [l, format(float(a['train_s']), '.2f'), format(float(a['infer_ms']), '.2f'), format(float(a['test_acc']), '.3f')])
        check('cases', [l] + [confusion[m, j, 3]['pred4'] + ' / ' + confusion[m, j, 4]['pred3'] for j in SEEDS])
    for a, b in [('C','R'), ('C','I'), ('D','C'), ('Gpost','C'), ('Gpre','C'), ('Gpre','Gpost'), ('X','C'), ('X','Gpre'), ('X','Gpost')]:
        d = [float(runs[a, j]['test_f1']) - float(runs[b, j]['test_f1']) for j in SEEDS]
        l = label(a) + '$-$' + label(b)
        check('results', [l] + [format(x, '+.3f') for x in d])
        check('results', [l, format(mean(d), '+.3f'), format(stdev(d), '.3f'), str(sum(v > 0 for v in d)) + '/3'])
    return len(rows)


if __name__ == '__main__':
    print('DELIVERY_PASS:', check_files(), 'files,', check_numbers(), 'numeric rows, 8 questions, 5 paired figures, Codex receipt')
