"""Map-style PyTorch access to verified Lesson 06 Raw + STFT v1 pairs."""
from pathlib import Path
from typing import Dict, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .cnn import targets_from_official


DATA_DIR = Path(__file__).resolve().parents[2] / 'data/processed/day01_data_20261026_run02_stft_v1'
SPLITS = ('train', 'validation', 'test')
Sample = Dict[str, Union[torch.Tensor, str]]


class PairedHARDataset(Dataset):
    """Load one verified split once; the two views and metadata share one row index."""

    def __init__(self, split: str, data_dir: Path = DATA_DIR) -> None:
        if split not in SPLITS:
            raise ValueError(f'Unknown HAR split: {split!r}')
        self.split = split
        path = Path(data_dir) / f'{split}_raw_stft.npz'
        with np.load(path, allow_pickle=False) as data:
            labels = data['y']
            if labels.ndim != 1 or labels.dtype != np.int64:
                raise ValueError(f'{split}: expected int64 y with shape [N]')
            original = torch.from_numpy(labels)
            # This function owns both the official label range check and the mapping.
            self._fields = {'original_label': original, 'target': targets_from_official(original)}
            n = len(labels)
            for key, shape in [('raw', (n, 128, 9)), ('stft', (n, 9, 17, 17))]:
                view = data[key]
                if view.shape != shape or view.dtype != np.float32 or not np.isfinite(view).all():
                    raise ValueError(f'{split}: expected finite float32 {key} of shape {shape}')
                self._fields[key] = torch.from_numpy(view)

            for key in ('subject_id', 'official_row_1based', 'split_index_0based'):
                column = data[key]
                if column.shape != (n,) or column.dtype not in (np.dtype('int32'), np.dtype('int64')):
                    raise ValueError(f'{split}: invalid integer column {key}')
                self._fields[key] = torch.from_numpy(column).long()
            if not torch.equal(self._fields['split_index_0based'], torch.arange(n)):
                raise ValueError(f'{split}: split indices must match disk order')
            if (self._fields['subject_id'] < 1).any() or (self._fields['official_row_1based'] < 1).any():
                raise ValueError(f'{split}: nonpositive subject ID or official row')
            stored_split, ids = data['split'], data['sample_id']
            if stored_split.shape != (n,) or not np.all(stored_split == split):
                raise ValueError(f'{split}: split metadata mismatch')
            if ids.shape != (n,) or ids.dtype.kind != 'U':
                raise ValueError(f'{split}: expected Unicode sample_id column')
            self._ids = ids.tolist()
            if len(set(self._ids)) != n or any(not s.strip() for s in self._ids):
                raise ValueError(f'{split}: duplicate or empty sample_id')

    def __len__(self) -> int:
        return len(self._ids)

    def __getitem__(self, index: int) -> Sample:
        # No transpose, transform, independently shuffled view, or recomputed ID.
        item: Sample = {key: values[index] for key, values in self._fields.items()}
        item['sample_id'] = self._ids[index]
        return item


def make_loader(split: str, *, seed: int = 42, data_dir: Path = DATA_DIR) -> DataLoader:
    """One independent generator per loader; rebuild to replay the first epoch."""
    dataset = PairedHARDataset(split, data_dir)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=64, shuffle=split == 'train', drop_last=False,
                      num_workers=0, generator=generator)
