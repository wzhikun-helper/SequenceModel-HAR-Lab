"""Fifth v1 training, resumable at epoch boundary; testing requires all 18 locked."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from har_lab.fusion import build_model, counts
from har_lab.paired_data import make_loader

CFG_PATH = ROOT / 'configs/fifth_v1.json'
CFG = json.loads(CFG_PATH.read_text(encoding='utf8'))
OUT = ROOT / 'outputs/fifth_v1'
KINDS = ['R', 'I', 'C', 'Gpost', 'Gpre', 'X']

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''): h.update(chunk)
    return h.hexdigest()

def atomic_torch(obj, path):
    temp = path.with_suffix('.tmp')
    torch.save(obj, temp)
    os.replace(temp, path)

def atomic_json(obj, path):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf8')
    os.replace(temp, path)

def metrics(conf, loss, n):
    tp = np.diag(conf).astype(float)
    support = conf.sum(1)
    pred = conf.sum(0)
    precision = np.divide(tp, pred, out=np.zeros(6), where=pred != 0)
    recall = np.divide(tp, support, out=np.zeros(6), where=support != 0)
    f1 = np.divide(2*precision*recall, precision+recall, out=np.zeros(6), where=(precision+recall)!=0)
    return dict(loss=loss/n, accuracy=float(tp.sum()/n), macro_f1=float(f1.mean()),
                precision=precision.tolist(), recall=recall.tolist(), f1=f1.tolist(), confusion=conf.tolist(), n=n)

def epoch(model, loader, opt=None):
    train = opt is not None
    model.train(train)
    conf = np.zeros((6,6), dtype=np.int64)
    loss_sum = n = 0
    with torch.set_grad_enabled(train):
        for b in loader:
            if train: opt.zero_grad(set_to_none=True)
            z = model(b['raw'], b['stft'])
            loss = F.cross_entropy(z, b['target'])
            if not torch.isfinite(loss): raise ValueError('nonfinite loss')
            if train:
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()): raise ValueError('nonfinite gradient')
                opt.step()
            y = b['target'].numpy(); pred = z.detach().argmax(1).numpy()
            np.add.at(conf, (y,pred), 1)
            n += len(y); loss_sum += float(loss.item())*len(y)
    return metrics(conf, loss_sum, n)

def run_dir(kind, seed): return OUT/'formal'/f'{kind}_seed{seed}'

def train(kind, seed):
    path = run_dir(kind,seed)
    path.mkdir(parents=True, exist_ok=True)
    expected = dict(kind=kind, seed=seed, config_sha=sha(CFG_PATH), model_code_sha=sha(ROOT/'src/har_lab/fusion.py'), trainer_sha=sha(Path(__file__)))
    done = path/'complete.json'
    if done.exists():
        d=json.loads(done.read_text(encoding='utf8'))
        if d['identity'] != expected or d['best_sha256'] != sha(path/'best.pt') or d['last_sha256'] != sha(path/'last.pt'): raise ValueError('completed run integrity')
        print('SKIP verified',kind,seed,flush=True); return
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    trainloader=make_loader('train',seed=seed); val=make_loader('validation',seed=seed)
    m=build_model(kind,seed); opt=torch.optim.Adam(m.parameters(),lr=CFG['lr'],weight_decay=0)
    last=path/'last.pt'; best=None; stale=0; history=[]; start_epoch=0; best_model=None
    if last.exists():
        state=torch.load(last,map_location='cpu')
        if state['identity']!=expected: raise ValueError('resume identity mismatch')
        m.load_state_dict(state['model']); opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['torch_rng']); trainloader.generator.set_state(state['loader_rng'])
        random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng'])
        start_epoch=state['epoch']; best=state['best']; stale=state['stale']; history=state['history']; best_model=state['best_model']
        atomic_torch(dict(state, model=best_model), path/'best.pt')
        print('RESUME',kind,seed,start_epoch,flush=True)
    for e in range(start_epoch, CFG['max_epochs'] if stale < CFG['patience'] else start_epoch):
        started=time.perf_counter(); tr=epoch(m,trainloader,opt); va=epoch(m,val); seconds=time.perf_counter()-started
        score=(va['macro_f1'],-va['loss'])
        improved=best is None or score > (best['val']['macro_f1'],-best['val']['loss'])
        if improved:
            best=dict(epoch=e+1,val=va,train=tr); stale=0
        else: stale+=1
        if improved: best_model={k:v.detach().clone() for k,v in m.state_dict().items()}
        history.append(dict(epoch=e+1,train=tr,validation=va,seconds=seconds))
        state=dict(identity=expected,epoch=e+1,model=m.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),
                   loader_rng=trainloader.generator.get_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),
                   best=best,stale=stale,history=history,params=counts(m),best_model=best_model)
        atomic_torch(state,last)
        if improved: atomic_torch(dict(state,model=best_model),path/'best.pt')
        atomic_json(dict(identity=expected,epoch=e+1,best=best,stale=stale),path/'status.json')
        print(kind,seed,'epoch',e+1,'val_f1',round(va['macro_f1'],6),'sec',round(seconds,2),'stale',stale,flush=True)
        if stale >= CFG['patience']: break
    if start_epoch >= CFG['max_epochs'] or stale >= CFG['patience'] or len(history)==CFG['max_epochs']:
        atomic_json(dict(identity=expected,best=best,epochs=len(history),train_seconds=sum(x['seconds'] for x in history),
                         best_sha256=sha(path/'best.pt'),last_sha256=sha(last),params=counts(m)),done)

def smoke():
    path=OUT/'smoke'; path.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(42)
    data=make_loader('train',seed=42)
    b=next(iter(data)); raw=b['raw'][:16]; stft=b['stft'][:16]; y=b['target'][:16]
    m=build_model('C',42); opt=torch.optim.Adam(m.parameters(),lr=CFG['lr'])
    losses=[]
    for i in range(16):
        m.train(); opt.zero_grad(); loss=F.cross_entropy(m(raw,stft),y); loss.backward(); opt.step(); losses.append(float(loss))
    if not losses[-1] < losses[0]: raise AssertionError(losses)
    m.eval(); before=m(raw,stft).detach(); checkpoint=path/'checkpoint.pt'
    atomic_torch(dict(model=m.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state()),checkpoint)
    copy=build_model('C',42); state=torch.load(checkpoint,map_location='cpu');copy.load_state_dict(state['model']);copy.eval()
    torch.testing.assert_close(before,copy(raw,stft))
    with (path/'train_predictions.csv').open('x',encoding='utf8',newline='') as f:
        w=csv.writer(f);w.writerow(['sample_id','target','prediction']);w.writerows(zip(b['sample_id'][:16],y.tolist(),before.argmax(1).tolist()))
    atomic_json(dict(losses=losses,checkpoint_sha256=sha(checkpoint),predictions_sha256=sha(path/'train_predictions.csv'),status='PASS'),path/'result.json')
    print('SMOKE_PASS',losses[0],losses[-1],flush=True)

def assess(kind,seed):
    path=run_dir(kind,seed); path.mkdir(parents=True,exist_ok=True)
    result=path/'test.json'
    if result.exists():
        d=json.loads(result.read_text(encoding='utf8'))
        if sha(path/'predictions.csv') != d['prediction_sha256']: raise ValueError('test prediction altered')
        print('SKIP test',kind,seed,flush=True); return
    if kind=='D':
        models=[]
        for k in ('R','I'):
            model=build_model(k,seed);model.load_state_dict(torch.load(run_dir(k,seed)/'best.pt',map_location='cpu')['model']);model.eval();models.append(model)
        m=build_model('D',seed,models)
    else:
        m=build_model(kind,seed);m.load_state_dict(torch.load(path/'best.pt',map_location='cpu')['model']);m.eval()
    val=make_loader('validation',seed=seed);test=make_loader('test',seed=seed)
    with torch.no_grad():
        validation = None
        if kind == 'D':
            vc=np.zeros((6,6),dtype=np.int64); vl=0.; vn=0
            for b in val:
                vp=m(b['raw'],b['stft']); vy=b['target']; vpred=vp.argmax(1)
                vl+=float(F.nll_loss(vp.clamp_min(1e-30).log(),vy,reduction='sum'))
                np.add.at(vc,(vy.numpy(),vpred.numpy()),1); vn+=len(vy)
            validation=metrics(vc,vl,vn)
            if vn != 1315: raise ValueError('D validation count')
        for j,b in enumerate(val):
            p=m(b['raw'],b['stft']); p = p if kind=='D' else p.softmax(-1)
            if j==4: break
        conf=np.zeros((6,6),dtype=np.int64); loss=0.;n=0;duration=0.;rows=[]
        for b in test:
            t=time.perf_counter();z=m(b['raw'],b['stft']);p=z if kind=='D' else z.softmax(-1);duration+=time.perf_counter()-t
            y=b['target']; pred=p.argmax(1); loss+=float(F.nll_loss(p.clamp_min(1e-30).log(),y,reduction='sum'))
            np.add.at(conf,(y.numpy(),pred.numpy()),1);n+=len(y)
            for j in range(len(y)):
                rows.append([b['sample_id'][j],int(b['subject_id'][j]),int(b['official_row_1based'][j]),int(b['split_index_0based'][j]),int(y[j]),int(pred[j]),int(y[j]==pred[j]),*p[j].tolist()])
    if n!=2947 or len({r[0] for r in rows})!=n or [r[3] for r in rows]!=list(range(n)): raise ValueError('test identities')
    file=path/'predictions.csv'
    with file.open('x',encoding='utf8',newline='') as f:
        w=csv.writer(f);w.writerow(['sample_id','subject_id','official_row_1based','split_index_0based','target','prediction','correct']+[f'probability_{i}' for i in range(6)]);w.writerows(rows)
    d=metrics(conf,loss,n);d.update(kind=kind,seed=seed,inference_seconds=duration,params=counts(m),prediction_sha256=sha(file),warmup_batches=5)
    if kind=='D':
        d['source_best_sha256']={k:sha(run_dir(k,seed)/'best.pt') for k in ('R','I')};d['incremental_training_seconds']=0;d['validation']=validation
    else: d['best_sha256']=sha(path/'best.pt')
    atomic_json(d,result);print('TEST',kind,seed,d['macro_f1'],flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['smoke','train','test']);parser.add_argument('--kind',choices=KINDS);parser.add_argument('--seed',type=int,choices=CFG['seeds']);args=parser.parse_args()
    torch.set_num_threads(CFG['threads']);torch.use_deterministic_algorithms(True)
    if sha(ROOT/CFG['data']/'SHA256SUMS')!=CFG['manifest_sha256']:raise ValueError('input seal mismatch')
    if args.mode=='smoke': smoke()
    elif args.mode=='train':
        if not (OUT/'engineering_pass.json').exists():raise ValueError('engineering gate missing')
        if args.kind is None or args.seed is None:raise ValueError('kind and seed required')
        train(args.kind,args.seed)
    else:
        for k in KINDS:
            for s in CFG['seeds']:
                path=run_dir(k,s); complete=path/'complete.json'
                if not complete.exists():raise ValueError('18 training runs must be complete')
                record=json.loads(complete.read_text(encoding='utf8'))
                expected=dict(kind=k,seed=s,config_sha=sha(CFG_PATH),model_code_sha=sha(ROOT/'src/har_lab/fusion.py'),trainer_sha=sha(Path(__file__)))
                if record['identity']!=expected or record['best_sha256']!=sha(path/'best.pt') or record['last_sha256']!=sha(path/'last.pt'):
                    raise ValueError('training artifact integrity: '+str(path))
        for k in CFG['order']:
            for s in CFG['seeds']:assess(k,s)

if __name__=='__main__':main()
