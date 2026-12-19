"""Render the five selected window pairs from the already frozen cache, without training or inference.
Run from the repository root: python -B reports/fifth_delivery/render_views.py NEW_DIRECTORY
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def render(root, dest):
    if not __debug__:
        raise RuntimeError('Run without -O or -OO: cache and identity checks must be active.')
    cfg = json.loads((root / 'configs/fifth_v1.json').read_bytes())
    data = root / cfg['data']
    manifest = data / 'SHA256SUMS'
    assert digest(manifest) == cfg['manifest_sha256']
    sums = {n.lstrip('./'): h for h, n in (s.split('  ', 1) for s in manifest.read_text('utf-8-sig').splitlines())}
    dest.mkdir(exist_ok=False, parents=True)
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42, 'axes.edgecolor': '#446478',
                         'axes.spines.top': False, 'axes.spines.right': False, 'text.color': '#143752'})
    selected = []
    for split, samples in [('train', [('train:001397', 1, 7), ('train:001344', 4, 7)]),
                           ('test', [('test:000032', 4, 2), ('test:000309', 5, 4), ('test:000467', 5, 4)])]:
        src = data / (split + '_raw_stft.npz')
        assert digest(src) == sums[src.name]
        with np.load(src, allow_pickle=False) as cache:
            arrays = {k: cache[k] for k in cache.files}
        assert str(arrays['channels'][0]) == 'body_acc_x'
        for sample, label, person in samples:
            idx, = np.flatnonzero(arrays['sample_id'] == sample)
            assert int(arrays['official_row_1based'][idx]) == int(sample.split(':')[1])
            assert str(arrays['split'][idx]) == split and int(arrays['y'][idx]) == label
            assert int(arrays['subject_id'][idx]) == person
            assert str(arrays['activity_name'][idx]) == cfg['labels'][label-1]
            if split == 'train':
                assert idx == np.flatnonzero(arrays['y'] == label)[0]
            raw = arrays['raw'][idx, :, 0]
            spec = arrays['stft'][idx, 0]
            assert raw.shape == (128,) and spec.shape == (17, 17)
            padded = np.pad(raw.astype('float64'), (16, 16), mode='reflect')
            frames = np.lib.stride_tricks.sliding_window_view(padded, 32)[::8]
            ref = np.log(np.abs(np.fft.rfft(frames * np.hanning(33)[:-1], axis=-1)) + 1e-6).T
            np.testing.assert_allclose(spec, ref, rtol=0, atol=1e-6)
            selected.append((sample, cfg['labels'][label-1], person, raw, spec))
    # Identical colour limits for all windows, no per-window spectral rescaling.
    low = np.floor(min(s.min() for *_, s in selected))
    high = np.ceil(max(s.max() for *_, s in selected))
    print('log limits', low, high)
    for sample, label, person, raw, spec in selected:
        key = sample.replace(':', '_')
        print(key, label, person, 'raw sd', round(float(raw.std()), 5))
        for mode in ('raw', 'stft'):
            fig = plt.figure(figsize=(4.2, 2.23))
            ax = fig.add_axes([.18, .255, .70, .60])
            ax.set_title('body_acc_x  /  ' + ('Raw' if mode == 'raw' else 'STFT'), fontsize=11, loc='left', weight='bold', pad=6)
            if mode == 'raw':
                ax.plot(np.arange(128) / 50, raw, color='#006966', lw=1.5)
                ax.grid(True, color='#cadde1', lw=.5)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
                ax.set_ylabel('z score')
                ax.set_xlabel('Time (s)')
                ax.set_xlim(0, 2.56)
            else:
                img = ax.imshow(spec, origin='lower', interpolation='nearest', aspect='auto',
                                extent=(-.08, 2.64, -25/32, 25+25/32), cmap='viridis', vmin=low, vmax=high)
                ax.set_yticks([0, 6.25, 12.5, 18.75, 25])
                ax.set_ylabel('Hz')
                ax.set_xlabel('Frame centre (s)')
                cb = fig.colorbar(img, cax=fig.add_axes([.9, .255, .022, .60]))
                cb.ax.tick_params(labelsize=8, length=2, pad=2)
            ax.set_xticks([0, .64, 1.28, 1.92, 2.56]); ax.tick_params(labelsize=9)
            fig.savefig(dest / (key + '_' + mode + '.pdf'), dpi=300, metadata={'Creator':'SequenceModel-HAR-Lab', 'CreationDate': None, 'Title': sample+' / '+label+' / body_acc_x'})
            plt.close(fig)
    assert len(list(dest.glob('*.pdf'))) == 10


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('destination', type=Path)
    render(Path(__file__).resolve().parents[2], ap.parse_args().destination)
