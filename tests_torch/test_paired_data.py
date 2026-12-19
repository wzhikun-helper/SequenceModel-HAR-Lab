"""Small in-memory contract tests; real v1 acceptance lives in scripts/verify_lesson06_dataloader.py."""
from contextlib import nullcontext
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import RandomSampler, SequentialSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from har_lab.cnn import targets_from_official
from har_lab.paired_data import PairedHARDataset, make_loader


def rows(split='train', n=65):
    # Different offsets expose accidental reconstruction of the IDs from local indices.
    index = np.arange(n, dtype=np.int64)
    return dict(raw=np.broadcast_to(index[:, None, None], (n, 128, 9)).astype(np.float32),
                stft=np.broadcast_to(index[:, None, None, None], (n, 9, 17, 17)).astype(np.float32),
                y=index % 6 + 1, subject_id=np.full(n, 7, dtype=np.int64),
                official_row_1based=(index + 1316).astype(np.int32), split_index_0based=index,
                split=np.full(n, split), sample_id=np.array([f'opaque-{i + 503}' for i in index]))


class PairedDataTests(unittest.TestCase):
    def load(self, columns, split='train'):
        with patch('har_lab.paired_data.np.load', return_value=nullcontext(columns)) as read:
            dataset = PairedHARDataset(split, Path('fixture'))
            read.assert_called_once_with(Path('fixture') / f'{split}_raw_stft.npz', allow_pickle=False)
        return dataset

    def test_one_index_and_original_id(self):
        ds = self.load(rows())
        self.assertEqual(len(ds), 65)
        sample = ds[7]
        self.assertEqual(set(sample), {'raw', 'stft', 'target', 'original_label', 'sample_id',
                                       'subject_id', 'official_row_1based', 'split_index_0based'})
        self.assertEqual(sample['sample_id'], 'opaque-510')
        self.assertEqual(sample['official_row_1based'].item(), 1323)
        self.assertEqual(sample['subject_id'].item(), 7)
        self.assertEqual(sample['split_index_0based'].item(), 7)
        for key, shape in [('raw', (128, 9)), ('stft', (9, 17, 17))]:
            self.assertEqual(tuple(sample[key].shape), shape)
            self.assertTrue(torch.all(sample[key] == 7))
        with self.assertRaises(IndexError):
            ds[len(ds)]

    def test_reuses_project_mapper_once_and_keeps_official_labels(self):
        columns = rows()
        with patch('har_lab.paired_data.targets_from_official', wraps=targets_from_official) as mapper:
            ds = self.load(columns)
            self.assertEqual([int(ds[i]['original_label']) for i in range(6)], list(range(1, 7)))
            self.assertEqual([int(ds[i]['target']) for i in range(6)], list(range(6)))
            mapper.assert_called_once()
        np.testing.assert_array_equal(columns['y'], rows()['y'])

    def test_rejects_bad_labels(self):
        for bad in [0, 7]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                columns = rows()
                columns['y'][0] = bad
                self.load(columns)
        with self.assertRaises(ValueError):
            self.load(dict(rows(), y=rows()['y'].astype(np.float32)))

    def test_rejects_nonfinite_or_malformed_view(self):
        for key in ['raw', 'stft']:
            for invalid in [np.nan, np.inf, -np.inf]:
                with self.subTest(key=key, invalid=invalid), self.assertRaises(ValueError):
                    columns = rows()
                    columns[key].flat[0] = invalid
                    self.load(columns)
            with self.subTest(key=key), self.assertRaises(ValueError):
                columns = rows()
                columns[key] = columns[key][:-1]
                self.load(columns)

    def test_rejects_invalid_identity_or_order(self):
        for key in ['sample_id', 'split_index_0based', 'subject_id', 'official_row_1based']:
            with self.subTest(key=key), self.assertRaises(ValueError):
                columns = rows()
                columns[key][1] = columns[key][0] if key == 'sample_id' else 0
                self.load(columns)
        with self.assertRaises(ValueError):
            self.load(rows('validation'), 'train')
        with self.assertRaises(ValueError):
            PairedHARDataset('val')

    def test_loader_policy_and_private_rng(self):
        def build(split):
            with patch('har_lab.paired_data.np.load', return_value=nullcontext(rows(split))):
                return make_loader(split)

        state = torch.random.get_rng_state()
        for split in ('train', 'validation', 'test'):
            loader = build(split)
            self.assertIsInstance(loader.sampler, RandomSampler if split == 'train' else SequentialSampler)
            self.assertEqual((loader.batch_size, loader.num_workers, loader.drop_last), (64, 0, False))
            batches = list(loader)
            self.assertEqual([len(x['target']) for x in batches], [64, 1])
            observed = torch.cat([x['split_index_0based'] for x in batches])
            self.assertEqual(torch.equal(observed, torch.arange(65)), split != 'train')
            second = build(split)
            self.assertIsNot(second.generator, loader.generator)
            self.assertTrue(torch.equal(observed, torch.cat([x['split_index_0based'] for x in second])))
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))


if __name__ == '__main__':
    unittest.main()
