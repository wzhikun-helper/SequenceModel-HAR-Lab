"""Fifth study: synthetic and real-batch contract checks. No test-set model calls."""
import json
from pathlib import Path
import sys
import unittest
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from har_lab.fusion import build_model, counts, PreGAPGating

CFG = json.loads((ROOT / 'configs/fifth_v1.json').read_bytes())


def check(ok, reason):
    if not ok:
        raise AssertionError(reason)


def exercise(raw, stft, target=None):
    b = raw.shape[0]
    report = {}
    for k in CFG['order']:
        parents = [build_model(x, 42) for x in ('R', 'I')] if k == 'D' else None
        m = build_model(k, 42, parents)
        params = counts(m)
        check(params['total'] == CFG['params'][k], (k, params))
        m.train(target is not None and k != 'D')
        shapes, grad = {}, {}
        handles = []

        def hook(name):
            def collect(mod, args, value):
                if name == 'attn':
                    for key, x in zip(['Q', 'K', 'V', 'A', 'AV'], [*args, value[1], value[0]]):
                        shapes[key] = list(x.shape)
                        check(torch.isfinite(x).all(), key)
                    check(shapes['Q'] == shapes['AV'] == [b, 32, 128], 'Q/AV')
                    check(shapes['K'] == shapes['V'] == [b, 16, 128], 'K/V')
                    check(shapes['A'] == [b, 4, 32, 16], 'A')
                    torch.testing.assert_close(value[1].sum(-1), torch.ones(b, 4, 32))
                else:
                    shapes[name] = list(value.shape)
                    check(torch.isfinite(value).all(), name)
                    if name == 'gate':
                        check(((value >= 0) & (value <= 1)).all(), 'sigmoid')
                        check(shapes[name] == ([b, 128] if k == 'Gpost' else [b, 4, 128]), name)
                    if name in ('raw', 'image'):
                        check(shapes[name] == ([b, 128, 32] if name == 'raw' else [b, 128, 4, 4]), name)
                        check(mod.gap(value).shape == (b, 128), 'GAP')
            return collect

        for name in ('raw', 'image', 'attn', 'gate', 'head'):
            if hasattr(m, name):
                handles.append(getattr(m, name).register_forward_hook(hook(name)))
        y = m(raw, stft)
        for h in handles:
            h.remove()
        check(y.shape == (b, 6) and torch.isfinite(y).all(), k)
        if k == 'D':
            torch.testing.assert_close(y.sum(1), torch.ones(b))
            check(not params['trainable'] and y.min() >= 0, 'D')
        elif target is not None:
            opt = torch.optim.Adam(m.parameters(), lr=CFG['lr'])
            before = {n: p.detach().clone() for n, p in m.named_parameters()}
            F.cross_entropy(y, target).backward()
            for name, p in m.named_parameters():
                check(p.grad is not None and torch.isfinite(p.grad).all(), (name, 'gradient'))
                part = name.split('.')[0]
                grad[part] = grad.get(part, 0.) + float(p.grad.abs().sum())
                if name == 'attn.in_proj_weight':
                    for key, g in zip('QKV', p.grad.chunk(3)):
                        grad[key] = float(g.norm())
            check(all(v > 0 for v in grad.values()), (k, grad))
            opt.step()
            for part in set(n.split('.')[0] for n in before):
                check(any(not torch.equal(p, before[n]) for n, p in m.named_parameters()
                          if n.startswith(part + '.')), part)
        report[k] = dict(params=params, shapes=shapes, grads=grad)
    return report


class FusionTests(unittest.TestCase):
    def test_batch(self):
        with torch.no_grad():
            for n in [1, 3, 21, 35, 64]:
                exercise(torch.randn(n, 128, 9), torch.randn(n, 9, 17, 17))

    def test_seed_and_pool(self):
        for seed in CFG['seeds']:
            r, i = build_model('R', seed), build_model('I', seed)
            for k in ['C', 'Gpost', 'Gpre', 'X']:
                pair = build_model(k, seed)
                for a, b in [(r.raw, pair.raw), (i.image, pair.image)]:
                    for key, val in a.state_dict().items():
                        self.assertTrue(torch.equal(val, b.state_dict()[key]))
            a, b = torch.randn(3, 128, 32), torch.randn(3, 128, 4, 4)
            p, q = PreGAPGating.positions(a, b)
            self.assertEqual(p.shape, q.shape)
            self.assertEqual(p.shape, (3, 4, 128))
            torch.testing.assert_close(p.mean(1), r.raw.gap(a))
            torch.testing.assert_close(q.mean(1), i.image.gap(b))

    def test_backward(self):
        exercise(torch.randn(6, 128, 9), torch.randn(6, 9, 17, 17), torch.arange(6))


if __name__ == '__main__':
    unittest.main()
