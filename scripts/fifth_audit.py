"""Read-only project and v1 gate. Outputs go solely to outputs/fifth_v1/audit."""
import hashlib
import json
from pathlib import Path
import platform
import subprocess as sp
import sys
import os
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'outputs/fifth_v1'
DATA = ROOT / 'data/processed/day01_data_20261026_run02_stft_v1'


def sha(f):
    h = hashlib.sha256()
    with f.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def sources():
    for sub in ['data', 'experiments', 'models', 'checkpoints', 'logs', 'outputs', 'configs', 'reports', 'scripts', 'src', 'tests_torch']:
        for f in (ROOT / sub).rglob('*'):
            if f.is_file() and RUN not in f.parents and '__pycache__' not in f.parts:
                yield f


def audit():
    os.chdir(ROOT)
    d = RUN / 'audit'
    d.mkdir(parents=True, exist_ok=False)
    history = {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(sources())}
    (d / 'protected.json').write_text(json.dumps(history, indent=2), encoding='utf8')
    docs = ['README.md', '.agents/skills/uci-har-experiment-workflow/SKILL.md', 'docs/data_protocol.md',
            'docs/experiment_registry.md', 'reports/README.md', 'reports/fourth_plan_final_archive_20261123/README.md',
            'reports/lesson06_stft_build_report.md', 'reports/lesson06_dataloader_report.md', 'src/har_lab/paired_data.py',
            'src/har_lab/cnn.py','scripts/train_cnn_ablation.py','scripts/train_gru_baseline.py','.gitignore']
    v = {p.name: sha(p) for p in DATA.iterdir() if p.is_file()}
    if v['SHA256SUMS'] != '5b9dd290a40c21aaa2b0a0d65a5c22b252b18adc749299f1bd20d89a35d83172':
        raise ValueError('v1 seal mismatch')
    info = dict(root=str(ROOT), agents=(ROOT/'AGENTS.md').exists(), input=v, reviewed={s:sha(ROOT/s) for s in docs},
                env=dict(python=platform.python_version(), system=platform.platform(), cpu=platform.processor(),
                         torch=torch.__version__, numpy=np.__version__, cuda=torch.cuda.is_available(), logical=os.cpu_count()),
                git=sp.check_output(['git','--no-optional-locks','status','-sb','-uall'], encoding='utf8'),
                revision=sp.check_output(['git','rev-parse','HEAD'],encoding='ascii').strip(), checks=[])
    for i, args in enumerate(['scripts/lesson06_stft/build.py --version v1 --verify',
                              '-m unittest discover -s tests_torch -p test_paired_data.py -v',
                              'scripts/verify_lesson06_dataloader.py']):
        start = time.perf_counter()
        p = sp.run([sys.executable,'-B','-X','utf8', *args.split()], stdout=sp.PIPE, stderr=sp.STDOUT)
        f = d / ('gate%d.log' % i)
        f.write_bytes(p.stdout)
        text = p.stdout.decode('utf8', errors='replace')
        print(args, p.returncode, text.strip()[-230:], flush=True)
        info['checks'].append(dict(cmd='python -B -X utf8 '+args, code=p.returncode, seconds=time.perf_counter()-start, sha256=sha(f)))
        if p.returncode or ['VERIFY_PASS','OK','DATASET_LOADER_PASS'][i] not in text:
            raise RuntimeError(f)
    info['protected_count'] = len(history)
    info['protected_digest'] = sha(d/'protected.json')
    info['status'] = 'AUDIT_PASS'
    (d/'audit.json').write_text(json.dumps(info, indent=2),encoding='utf8')
    print(info['env'], info['protected_count'], info['status'])


if __name__ == '__main__':
    audit()
