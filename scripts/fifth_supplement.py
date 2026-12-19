"""Checks beyond the frozen run: actual train batches, sampler identity and metric fixture."""
import sys
import torch
import numpy as np
from fifth import ROOT, OUT, CFG, metrics, make_loader, atomic_json, build_model
sys.path.insert(0,str(ROOT/'tests_torch'))
from test_fusion import exercise
import hashlib


def main():
    torch.set_num_threads(CFG['threads'])
    dest=OUT/'audit/supplement.json'
    if dest.exists():raise FileExistsError(dest)
    result={}
    for s in CFG['seeds']:
        loader=make_loader('train',seed=s);first=next(iter(loader));again=make_loader('train',seed=s)
        check=next(iter(again));assert first['sample_id']==check['sample_id']
        result[str(s)]=hashlib.sha256('\n'.join(first['sample_id']).encode()).hexdigest()
    train=make_loader('train',seed=42)
    for j,batch in enumerate(train):
        if j==0 or j+1==len(train):
            with torch.no_grad():
                for n in ([1,64] if j==0 else [len(batch['target'])]):
                    result['real%d'%n]=exercise(batch['raw'][:n],batch['stft'][:n])
                m=build_model('Gpre',42).eval(); r=m.raw(batch['raw']);i=m.image(batch['stft']);p,q=m.positions(r,i)
                torch.testing.assert_close(p.mean(1),m.raw.gap(r));torch.testing.assert_close(q.mean(1),m.image.gap(i))
    cm=np.diag([2,1,1,1,1,0]);cm[0,1]=1;cm[5,0]=1
    met=metrics(cm,4.,8)
    np.testing.assert_allclose([met['accuracy'],met['loss'],met['macro_f1']],[.75,.5,(2/3+2/3+3)/6])
    result['fixture']=met;result['status']='PASS';atomic_json(result,dest);print('REAL_BATCH_PASS',list(result))


if __name__=='__main__':main()
