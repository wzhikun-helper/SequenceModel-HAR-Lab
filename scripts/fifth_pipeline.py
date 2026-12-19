"""Record engineering acceptance and run the frozen sequence with durable logs."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/fifth_v1'
sys.path.insert(0, str(ROOT / 'scripts'))
import fifth


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    gate = OUT / 'engineering_pass.json'
    if not gate.exists():
        logs = OUT / 'audit'
        commands = [
            [sys.executable, '-B', '-X', 'utf8', '-m', 'unittest', 'discover', '-s', 'tests_torch', '-p', 'test_fusion.py', '-v'],
            [sys.executable, '-B', '-X', 'utf8', '-m', 'unittest', 'discover', '-s', 'tests_torch', '-p', 'test_fifth_resume.py', '-v'],
        ]
        results = []
        for idx, command in enumerate(commands):
            r = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            path = logs / ('engineering_test_%d.log' % idx)
            with path.open('xb') as f:
                f.write(r.stdout)
            print(r.stdout.decode('utf8', errors='replace'), flush=True)
            if r.returncode:
                raise RuntimeError('engineering test failed')
            results.append({'command': command, 'sha256': digest(path), 'exit_code': r.returncode})
        for name in ['audit/audit.json', 'audit/real_batch.json', 'smoke/result.json', 'smoke/resume_check.json']:
            p = OUT/name
            result = json.loads(p.read_text(encoding='utf8'))
            if name != 'audit/real_batch.json' and result['status'] not in ('PASS','AUDIT_PASS'):
                raise RuntimeError('acceptance missing '+name)
            results.append({'evidence': name, 'sha256': digest(p)})
        record = {'status': 'ENGINEERING_PASS', 'evidence': results,
                  'config_sha256': digest(ROOT/'configs/fifth_v1.json'),
                  'model_sha256': digest(ROOT/'src/har_lab/fusion.py'),
                  'trainer_sha256': digest(ROOT/'scripts/fifth.py')}
        with gate.open('x',encoding='utf8') as f:
            json.dump(record,f,indent=2)
    else:
        record = json.loads(gate.read_text(encoding='utf8'))
        for key, p in [('config_sha256', ROOT/'configs/fifth_v1.json'), ('model_sha256', ROOT/'src/har_lab/fusion.py'), ('trainer_sha256', ROOT/'scripts/fifth.py')]:
            if record[key] != digest(p):
                raise RuntimeError('engineering gate changed '+key)
    print('ENGINEERING_PASS', flush=True)
    for kind in fifth.KINDS:
        for seed in fifth.CFG['seeds']:
            d = fifth.run_dir(kind,seed)
            d.mkdir(parents=True,exist_ok=True)
            log = d/'process.log'
            command = [sys.executable,'-B','-X','utf8','scripts/fifth.py','train','--kind',kind,'--seed',str(seed)]
            with log.open('a',encoding='utf8') as f:
                f.write('\nSTART '+time.strftime('%Y-%m-%d %H:%M:%S')+' '+repr(command)+'\n'); f.flush()
                p = subprocess.Popen(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace')
                for line in p.stdout:
                    f.write(line);f.flush();print(line,end='',flush=True)
                code=p.wait()
                f.write('EXIT %d\n' % code)
            if code: raise RuntimeError('training failed %s %d' % (kind, seed))
    print('ALL_TRAINING_COMPLETE', flush=True)
    command=[sys.executable,'-B','-X','utf8','scripts/fifth.py','test']
    with (OUT/'test_process.log').open('a',encoding='utf8') as f:
        p=subprocess.Popen(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace')
        for line in p.stdout:
            f.write(line);f.flush();print(line,end='',flush=True)
        code=p.wait();f.write('EXIT %d\n'%code)
    if code: raise RuntimeError('testing failed')
    print('FORMAL_PASS',flush=True)

if __name__=='__main__':
    main()
