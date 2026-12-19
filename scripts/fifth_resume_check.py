"""Verify interrupted training replay at a batch boundary using training data only."""
from pathlib import Path
import json, sys, random
import numpy as np
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from har_lab.fusion import build_model
from har_lab.paired_data import make_loader

def step(model,opt,b):
    opt.zero_grad(set_to_none=True)
    loss=F.cross_entropy(model(b['raw'],b['stft']),b['target'])
    loss.backward();opt.step()
    return float(loss)

def main():
    torch.set_num_threads(6);torch.use_deterministic_algorithms(True)
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    loader=make_loader('train',seed=42);model=build_model('C',42);opt=torch.optim.Adam(model.parameters(),lr=.001)
    model.train()
    for b in loader: step(model,opt,b)
    path=ROOT/'outputs/fifth_v1/smoke/resume_check.pt'
    if path.exists():raise FileExistsError(path)
    torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),loader_rng=loader.generator.get_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state()),path)
    next_a=next(iter(loader));loss_a=step(model,opt,next_a)
    restored=build_model('C',42);optim2=torch.optim.Adam(restored.parameters(),lr=.001)
    saved=torch.load(path,map_location='cpu');restored.load_state_dict(saved['model']);optim2.load_state_dict(saved['optimizer'])
    torch.set_rng_state(saved['torch_rng']);random.setstate(saved['python_rng']);np.random.set_state(saved['numpy_rng'])
    loader2=make_loader('train',seed=42);loader2.generator.set_state(saved['loader_rng'])
    next_b=next(iter(loader2));loss_b=step(restored,optim2,next_b)
    assert next_a['sample_id']==next_b['sample_id'] and loss_a==loss_b
    for a,b in zip(model.state_dict().values(),restored.state_dict().values()):torch.testing.assert_close(a,b,rtol=0,atol=0)
    print('RESUME_PASS',loss_a,len(next_a['sample_id']))
    out=path.parent/'resume_check.json'
    with out.open('x',encoding='utf8') as f: json.dump({'status':'PASS','epoch_boundary':True,'loss':loss_a,'batch':len(next_a['sample_id']),'optimizer_restored':True,'all_model_state_bitwise_equal':True},f,indent=2)
if __name__=='__main__':main()
