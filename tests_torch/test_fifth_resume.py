"""Check trainer recovery after interrupted checkpoint publication and early stop."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import fifth

class Loader:
    def __init__(self):
        self.generator = torch.Generator().manual_seed(42)

class ResumeTests(unittest.TestCase):
    def test_checkpoint_write_interruption_and_early_stop(self):
        fake = dict(loss=1.0, accuracy=0.1, macro_f1=0.1, precision=[0]*6,
                    recall=[0]*6, f1=[0]*6, confusion=[[0]*6 for _ in range(6)], n=6)
        original_save = fifth.atomic_torch
        failure = {'once': True}
        def interrupted(state, path):
            if path.name == 'best.pt' and failure['once']:
                failure['once'] = False
                raise RuntimeError('simulated interruption after last checkpoint')
            return original_save(state, path)
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(fifth, 'OUT', Path(temp)), patch.object(fifth, 'make_loader', side_effect=lambda *a, **kw: Loader()), patch.object(fifth, 'epoch', return_value=fake), patch.object(fifth, 'atomic_torch', side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                    fifth.train('R', 42)
                d = Path(temp)/'formal/R_seed42'
                self.assertTrue((d/'last.pt').exists())
                self.assertFalse((d/'best.pt').exists())
                fifth.train('R', 42)
                self.assertTrue((d/'complete.json').exists())
                last = torch.load(d/'last.pt', map_location='cpu')
                best = torch.load(d/'best.pt', map_location='cpu')
                self.assertEqual(last['epoch'], 9)
                self.assertEqual(last['stale'], 8)
                self.assertEqual(best['best']['epoch'], 1)
                for k, v in last['best_model'].items():
                    torch.testing.assert_close(v, best['model'][k], rtol=0, atol=0)
                (d/'complete.json').unlink()
                fifth.train('R',42)
                again = torch.load(d/'last.pt', map_location='cpu')
                self.assertEqual(again['epoch'],9)
                self.assertTrue((d/'complete.json').exists())

if __name__ == '__main__':
    unittest.main()
