"""Post-lock audit. Read the stored predictions; do not score a second test epoch."""
import argparse
import csv
import itertools
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from fifth import CFG, CFG_PATH, ROOT, OUT, run_dir, sha, build_model, counts
from har_lab.cnn import targets_from_official

K = ['R','I','C','D','Gpost','Gpre','X']
S = CFG['seeds']
PROBS = ['probability_%d' % i for i in range(6)]
PAIRS = [('R','I'),('C','R'),('C','I'),('D','R'),('D','I'),('C','D'),('Gpost','C'),('Gpre','Gpost'),('Gpre','C'),('X','R'),('X','I'),('X','C'),('X','Gpost'),('X','Gpre')]
EVENTS = ['R-I+F+','R+I-F+','R-I-F+','R+F-','I+F-','R+I+F-','C-F+','C+F-']


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(f):
    return json.loads(f.read_bytes())


def dump(f, data):
    with f.open('x',encoding='utf8') as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)


def frame(rows, file):
    df = pd.DataFrame(rows)
    df.to_csv(file, mode='x', index=False, encoding='utf-8-sig', lineterminator='\n')
    return df


def verify_metric(rec, n):
    c = np.array(rec['confusion'])
    require(c.shape==(6,6) and (c>=0).all() and c.sum()==rec['n']==n, 'support')
    true, pred = c.sum(1), c.sum(0)
    f = 2*np.diag(c)/np.maximum(1,true+pred)
    for key,v in [('precision',np.diag(c)/np.maximum(1,pred)), ('recall',np.diag(c)/np.maximum(1,true)), ('f1',f),('accuracy',c.trace()/n), ('macro_f1',f.mean())]:
        np.testing.assert_allclose(v,rec[key],rtol=0,atol=1e-12,err_msg=key)
    require(np.isfinite(rec['loss']) and rec['loss']>=0, 'loss')


def run_check(k,s,meta,summary,history):
    d=run_dir(k,s); t=read(d/'test.json'); name=d.name
    require((t['kind'],t['seed'],t['warmup_batches'])==(k,s,5) and t['inference_seconds']>0,name)
    require(t['params']['deployed']==CFG['params'][k] and sha(d/'predictions.csv')==t['prediction_sha256'],name)
    p=pd.read_csv(d/'predictions.csv',float_precision='round_trip')
    for field in ['sample_id','subject_id','official_row_1based','split_index_0based','target']:
        np.testing.assert_array_equal(p[field].values,meta[field].values,err_msg=name+':'+field)
    y=p.target.to_numpy(); prob=p[PROBS].to_numpy(); pred=prob.argmax(1)
    require(np.isfinite(prob).all() and prob.min()>=0 and prob.max()<=1, name+' probability')
    np.testing.assert_allclose(prob.sum(1),1.,atol=3e-7,rtol=0)
    np.testing.assert_array_equal(pred,p.prediction); np.testing.assert_array_equal(y==pred,p.correct)
    np.testing.assert_array_equal(np.bincount(y*6+pred,minlength=36).reshape(6,6),t['confusion'])
    nll=-np.log(np.maximum(prob[np.arange(len(y)),y],1e-30)).mean()
    np.testing.assert_allclose(nll,t['loss'],atol=2e-6,rtol=0)
    verify_metric(t,2947)
    r=dict(id=name,model=k,seed=s,params=t['params']['deployed'],trainable=t['params']['trainable'],fusion=t['params']['fusion_excluding_head'],test_loss=t['loss'],test_acc=100*t['accuracy'],test_f1=100*t['macro_f1'],infer_ms=1000*t['inference_seconds'],pred_sha=t['prediction_sha256'])
    if k=='D':
        v=t['validation']; parents=[run_dir(a,s) for a in ('R','I')]
        for a,path in zip(('R','I'),parents):
            require(sha(path/'best.pt')==t['source_best_sha256'][a],name+' source')
        cost=sum(read(x/'complete.json')['train_seconds'] for x in parents)
        r.update(train_s=0.,reuse_s=cost,epoch=None,epochs=0,epoch_s=None,train_loss=None,train_acc=None,train_f1=None,best_sha=';'.join(sha(x/'best.pt') for x in parents))
    else:
        done=read(d/'complete.json'); identity=done['identity']
        require(identity==dict(kind=k,seed=s,config_sha=sha(CFG_PATH),model_code_sha=sha(ROOT/'src/har_lab/fusion.py'),trainer_sha=sha(ROOT/'scripts/fifth.py')),name+' identity')
        require(done['best_sha256']==sha(d/'best.pt')==t['best_sha256'] and done['last_sha256']==sha(d/'last.pt'),name+' checkpoint')
        last=torch.load(d/'last.pt',map_location='cpu'); best=torch.load(d/'best.pt',map_location='cpu')
        model=build_model(k,s); model.load_state_dict(best['model'],strict=True); model.eval()
        require(counts(model)==t['params'] and best['identity']==last['identity']==identity,name+' structure')
        for key,z in model.state_dict().items():
            require(torch.isfinite(z).all() and torch.equal(z,last['best_model'][key]),name+' weights')
        h=last['history']; require(len(h)==done['epochs']<=30 and (len(h)==30 or last['stale']==8),name+' stopping')
        win=max(h,key=lambda e:(e['validation']['macro_f1'],-e['validation']['loss']))
        require(win['epoch']==done['best']['epoch'] and win['validation']==done['best']['val'] and win['train']==done['best']['train'],name+' selection')
        require(abs(sum(e['seconds'] for e in h)-done['train_seconds'])<1e-6,name+' time')
        for j,e in enumerate(h,1):
            require(e['epoch']==j and e['seconds']>0,name+' epoch')
            row=dict(model=k,seed=s,epoch=j,seconds=e['seconds'])
            for field,n in [('train',6037),('validation',1315)]:
                verify_metric(e[field],n)
                for key in ['loss','accuracy','macro_f1']: row[field+'_'+key]=e[field][key]
            history.append(row)
        tr=win['train']; v=win['validation']
        r.update(train_s=done['train_seconds'],reuse_s=0.,epoch=win['epoch'],epochs=len(h),epoch_s=done['train_seconds']/len(h),train_loss=tr['loss'],train_acc=100*tr['accuracy'],train_f1=100*tr['macro_f1'],best_sha=done['best_sha256'])
    verify_metric(v,1315)
    r.update(val_loss=v['loss'],val_acc=100*v['accuracy'],val_f1=100*v['macro_f1'])
    summary.append(r)
    return p,t


def inspect_fixed(cache, prob):
    # Single predeclared explanatory trace, not another test-set evaluation.
    seed=CFG['example']['seed']; j=CFG['example']['test_index']
    model=build_model('C',seed); model.load_state_dict(torch.load(run_dir('C',seed)/'best.pt',map_location='cpu')['model']); model.eval()
    x=torch.from_numpy(cache['raw'][j:j+1]); y=torch.from_numpy(cache['stft'][j:j+1])
    with torch.no_grad():
        a,b=model.raw(x),model.image(y); u,v=model.raw.gap(a),model.image.gap(b)
        cat=torch.cat((u,v),dim=1); z=model.head(cat); sm=z.softmax(1)
        np.testing.assert_allclose(sm[0].numpy(),prob,atol=3e-6,rtol=1e-5)
    return dict(seed=seed,index=j,id=str(cache['sample_id'][j]),subject=int(cache['subject_id'][j]),label=int(cache['y'][j]),shapes=[list(t.shape) for t in (x,x.transpose(1,2),a,u,y,b,v,cat,z)],logits=z[0].tolist(),probability=sm[0].tolist(),prediction=int(sm.argmax()))


def analyze(out):
    torch.set_num_threads(CFG['threads']); torch.use_deterministic_algorithms(True)
    require(not out.exists(),str(out)+' exists; choose a fresh directory')
    d=ROOT/CFG['data']; gate=read(OUT/'engineering_pass.json')
    require(gate['status']=='ENGINEERING_PASS' and sha(d/'SHA256SUMS')==CFG['manifest_sha256'],'gates')
    for line in (d/'SHA256SUMS').read_text(encoding='utf8').splitlines():
        require(sha(d/line[66:])==line[:64],line[66:])
    require(all((run_dir(k,s)/'test.json').is_file() for k in K for s in S),'no partial tables')
    meta=pd.read_csv(d/'sample_manifest.csv').query("split == 'test'").reset_index(drop=True)
    require(meta.sample_id.nunique()==len(meta)==2947 and meta.subject_id.nunique()==9,'manifest')
    meta['target']=targets_from_official(torch.tensor(meta.activity_id.to_numpy(),dtype=torch.int64)).numpy()
    rows=[]; history=[]; preds={}; clazz=[]; subjects=[]; matrices=[]; events=[]; members=[]; cases={}; audits=[]
    for s in S:
        for k in K:
            p,t=run_check(k,s,meta,rows,history); preds[s,k]=p
            for i,label in enumerate(CFG['labels']):
                clazz.append(dict(model=k,seed=s,label=label,support=sum(t['confusion'][i]),**{key:100*t[key][i] for key in ['precision','recall','f1']}))
                matrices.append(dict(model=k,seed=s,true=i,**{'pred%d'%j:v for j,v in enumerate(t['confusion'][i])}))
            for sid,block in p.groupby('subject_id'):
                subjects.append(dict(model=k,seed=s,subject=int(sid),n=len(block),accuracy=100*block.correct.mean()))
        r,i,c=[preds[s,k].correct.to_numpy().astype(bool) for k in ('R','I','C')]
        pr,pi,pd0=[preds[s,k][PROBS].to_numpy() for k in ('R','I','D')]
        avg=(pr.astype('float32')+pi.astype('float32'))*.5
        np.testing.assert_allclose(avg,pd0,rtol=0,atol=1e-7)
        require(np.array_equal(avg.argmax(1),preds[s,'D'].prediction.to_numpy()),'D argmax')
        strict=lambda p: (p==p.max(1,keepdims=True)).sum(1)==1
        violation=r&i&strict(pr)&strict(pi)&~preds[s,'D'].correct.to_numpy().astype(bool)
        require(not violation.any(),'D strict agreement violated')
        audits.append(dict(seed=s,max_error=float(np.abs(avg-pd0).max()),both_correct=int((r&i).sum()),violations=int(violation.sum()),ties=int((~strict(pd0)).sum())))
        for k in K[2:]:
            f=preds[s,k].correct.to_numpy().astype(bool)
            masks=[~r&i&f,r&~i&f,~r&~i&f,r&~f,i&~f,r&i&~f,~c&f,c&~f]
            for typ,mask in zip(EVENTS,masks):
                if typ.startswith('C') and k not in ('Gpost','Gpre','X'): continue
                indices=np.flatnonzero(mask); n=len(indices)
                events.append(dict(seed=s,model=k,event=typ,count=n,percent=n/2947*100))
                for j in indices: members.append(dict(seed=s,model=k,event=typ,index=int(j),sample_id=meta.sample_id[j]))
                if n:
                    j=int(indices[0]);item=dict(seed=s,model=k,event=typ,index=j,sample_id=meta.sample_id[j],subject=int(meta.subject_id[j]),target=int(meta.target[j]))
                    for key in K: item[key]=dict(prediction=int(preds[s,key].prediction[j]),probs=preds[s,key].loc[j,PROBS].to_numpy(dtype=float).tolist())
                    if typ not in cases or (s,j)<(cases[typ]['seed'],cases[typ]['index']):cases[typ]=item
    with np.load(d/'test_raw_stft.npz',allow_pickle=False) as cache:
        tr=inspect_fixed(cache,preds[42,'C'].loc[0,PROBS].to_numpy(dtype=float))
    out.mkdir(parents=True); public=out/'tables';public.mkdir()
    df=frame(rows,public/'runs.csv');frame(history,public/'history.csv');frame(clazz,public/'classes.csv');frame(matrices,public/'confusions.csv');frame(subjects,out/'subjects.csv');frame(events,public/'events.csv');frame(members,out/'event_ids.csv');dump(out/'examples.json',cases);dump(out/'trace.json',tr)
    summary=[]; pairs=[]
    for k in K:
        z=df[df.model==k].sort_values('seed');row=dict(model=k,params=int(z.params.iloc[0]))
        for field in ['val_f1','test_f1','test_acc','train_s','reuse_s','infer_ms']:
            row[field]=z[field].mean();row[field+'_sd']=z[field].std(ddof=1)
        summary.append(row)
    for a,b in PAIRS:
        x=df[df.model==a].set_index('seed');y=df[df.model==b].set_index('seed')
        diff=x.test_f1-y.test_f1
        pairs.append(dict(left=a,right=b,**{'s%d'%s:diff[s] for s in S},mean=diff.mean(),sd=diff.std(ddof=1),wins=int((diff>0).sum()),val_mean=(x.val_f1-y.val_f1).mean(),params=int((x.params-y.params).iloc[0]),train_s=(x.train_s-y.train_s).mean(),infer_ms=(x.infer_ms-y.infer_ms).mean()))
    print(frame(summary,public/'summary.csv').round(5).to_string(index=False));print(frame(pairs,public/'paired.csv').round(4).to_string(index=False))
    dump(public/'checks.json',dict(status='ANALYSIS_PASS',trained=18,decision=3,predictions=21*2947,epoch_records=len(history),D=audits,config_sha=sha(CFG_PATH),cache_seal=CFG['manifest_sha256']))
    print('ANALYSIS_PASS',len(history),tr,[(k,v['sample_id'],v['model']) for k,v in cases.items()])


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=OUT/'analysis');analyze(ap.parse_args().out)
