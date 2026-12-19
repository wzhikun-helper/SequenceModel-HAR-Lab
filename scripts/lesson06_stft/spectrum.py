"""Time-only torch STFT and two independent numerical checks of the saved cache."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator, Tuple

import numpy as np
import torch

from frozen import Arrays, SIZES, require

BATCH = 128
RANDOM_PER_SPLIT = 32
SEED = 6002
FFT_ATOL = 1e-6
DFT_ATOL = 2e-6


def config(path: Path) -> dict:
    c = json.loads(path.read_text(encoding='utf-8-sig'))
    # The JSON is the sole runtime parameter source. Reject protocol drift, including bool/int swaps.
    expected = dict(sampling_rate=50, n_fft=32, win_length=32, hop_length=8, window='Hann',
                    periodic=True, center=True, pad_mode='reflect', normalized=False, onesided=True,
                    return_complex=True, epsilon=1e-6, output='ln(abs(STFT) + epsilon)')
    require(json.dumps(c, sort_keys=True) == json.dumps(expected, sort_keys=True), 'Not the frozen Lesson 06 STFT contract')
    return c


def batches(n: int) -> Iterator[Tuple[int, int]]:
    for start in range(0, n, BATCH):
        yield start, min(start + BATCH, n)


@torch.no_grad()
def transform(raw: np.ndarray, c: dict, split: str) -> np.ndarray:
    n = len(raw)
    require(raw.shape == (n, 128, 9) and raw.dtype == np.float32 and np.isfinite(raw).all(), 'Raw contract')
    window = torch.hann_window(c['win_length'], periodic=c['periodic'], dtype=torch.float64, device='cpu')
    result = np.empty((n, 9, 17, 17), dtype=np.float32)
    for lo, hi in batches(n):
        size = hi - lo
        x = torch.from_numpy(raw[lo:hi]).transpose(1, 2).contiguous().to(torch.float64)
        require(tuple(x.shape) == (size, 9, 128), f'{split}[{lo}:{hi}]: layout')
        # torch.stft accepts at most two signal dimensions. Flatten B and C, never T.
        z = torch.stft(x.reshape(size * 9, 128), n_fft=c['n_fft'], hop_length=c['hop_length'],
                       win_length=c['win_length'], window=window, center=c['center'],
                       pad_mode=c['pad_mode'], normalized=c['normalized'], onesided=c['onesided'],
                       return_complex=c['return_complex'])
        require(z.is_complex() and tuple(z.shape) == (size * 9, 17, 17),
                f'{split}[{lo}:{hi}]: actual complex output {tuple(z.shape)}')
        logmag = torch.log(z.abs() + c['epsilon']).reshape(size, 9, 17, 17)
        require(tuple(logmag.shape) == (size, 9, 17, 17) and torch.isfinite(logmag).all().item(),
                f'{split}[{lo}:{hi}]: invalid real log magnitude')
        result[lo:hi] = logmag.to(torch.float32).numpy()
        print(f'{split} [{lo}:{hi}] input={tuple(x.shape)} fft={tuple(z.shape)} stored={tuple(logmag.shape)}')
    return result


def numpy_reference(raw: np.ndarray, c: dict) -> np.ndarray:
    """Separate implementation: pad T, create strided frames and use numpy.fft, no torch."""
    n = c['n_fft']
    radius = n // 2
    # Keep channel last, unlike the production path. np.hanning(n+1)[:-1] is periodic.
    buf = np.pad(raw.astype(np.float64), ((0, 0), (radius, radius), (0, 0)), mode='reflect')
    frames = np.lib.stride_tricks.sliding_window_view(buf, n, axis=1)[:, ::c['hop_length'], :, :]
    z = np.fft.rfft(frames * np.hanning(n + 1)[:-1], axis=-1)
    return np.log(np.abs(z) + c['epsilon']).transpose(0, 2, 3, 1)


def direct_dft(raw: np.ndarray, c: dict) -> np.ndarray:
    """Explicit reflected indices and Fourier sum for one [128,9] sample, without FFT routines."""
    n = c['n_fft']
    t = np.arange(n)
    centers = np.arange(0, len(raw) + 1, c['hop_length'])
    positions = centers[:, None] + t - n // 2
    indices = np.where(positions < 0, -positions, positions)
    indices = np.where(indices >= len(raw), 2 * (len(raw) - 1) - indices, indices)
    hann = 0.5 - 0.5 * np.cos(2 * np.pi * t / n)
    kernel = np.exp((-2j * np.pi / n) * np.outer(np.arange(n // 2 + 1), t)) * hann
    z = np.einsum('fk,tkc->cft', kernel, raw[indices].astype(np.float64), optimize=False)
    return np.log(np.hypot(z.real, z.imag) + c['epsilon'])


def check_error(actual: np.ndarray, ref: np.ndarray, tolerance: float, where: str) -> np.ndarray:
    require(actual.shape == ref.shape and np.isfinite(ref).all(), f'{where}: reference invalid')
    delta = np.abs(actual - ref)
    worst = float(delta.max())
    if not np.isfinite(worst) or worst > tolerance:
        pos = np.unravel_index(delta.argmax(), delta.shape)
        raise ValueError(f'{where} {pos}: cached={actual[pos]}, reference={ref[pos]}, error={worst}, limit={tolerance}')
    return delta


def verify_spectrum(split: str, original: Arrays, disk: Arrays, c: dict) -> dict:
    raw, spec = original['raw'], disk['stft']
    require(spec.shape == (SIZES[split], 9, 17, 17) and spec.dtype == np.float32,
            f'{split}: wrong cached STFT shape/dtype {spec.shape}, {spec.dtype}')
    require(np.isrealobj(spec) and np.isfinite(spec).all(), f'{split}: STFT non-real or NaN/Inf')
    maximum, total, count = 0., 0., 0
    for lo, hi in batches(len(raw)):
        diff = check_error(spec[lo:hi], numpy_reference(raw[lo:hi], c), FFT_ATOL, f'{split}/{lo}:{hi} NumPy')
        total += float(diff.sum())
        count += diff.size
        maximum = max(maximum, float(diff.max()))
    require(count == spec.size, f'{split}: FFT coverage')
    seed = SEED + list(SIZES).index(split)
    chosen = np.random.default_rng(seed).choice(len(raw), size=RANDOM_PER_SPLIT, replace=False)
    sampled = []
    for k in chosen.tolist():
        diff = check_error(spec[k], direct_dft(raw[k], c), DFT_ATOL, f'{split}[{k}] direct DFT')
        sampled.append({'split_index_0based': k, 'sample_id': str(original['sample_id'][k]),
                        'max_abs_error': float(diff.max())})
    return {'stft_shape': list(spec.shape), 'stft_dtype': str(spec.dtype), 'stft_real_finite': True,
            'log_min': float(spec.min()), 'log_max': float(spec.max()), 'elements_checked': count,
            'fft_max_abs_error': maximum, 'fft_mean_abs_error': total / count,
            'random_seed': seed, 'random_dft_n': len(sampled), 'random_samples': sampled,
            'dft_max_abs_error': max(x['max_abs_error'] for x in sampled)}
