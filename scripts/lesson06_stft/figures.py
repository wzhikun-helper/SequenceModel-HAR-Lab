"""Render only real, read-back training pairs. No class or sample selection by results."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from PIL import Image

from frozen import Arrays, CHANNELS, require

NAVY = '#142d48'
TEAL = '#007b78'
STEEL = '#48657c'
PALETTE = [TEAL, '#6153a0', '#b34b28']
LABELS = (1, 3, 5)
DISPLAY_CH = 'body_acc_z'


def plot_identity(data: Arrays) -> list:
    result = []
    for label in LABELS:
        i = int(np.flatnonzero(data['y'] == label)[0])
        require(str(data['split'][i]) == 'train', 'Figure is not a training sample')
        result.append({key: data[key][i].item() for key in ('sample_id', 'split', 'split_index_0based',
                       'official_row_1based', 'subject_id', 'y', 'activity_name')})
    return result


def check_png(path: Path) -> list:
    with Image.open(path) as im:
        require(im.format == 'PNG' and im.width >= 1500 and im.height >= 900, f'Invalid PNG {path}')
        im.load()
        require(im.convert('L').getextrema()[1] - im.convert('L').getextrema()[0] > 100, f'Blank PNG {path}')
        return list(im.size)


def save(fig, path: Path) -> list:
    try:
        with path.open('xb') as stream:
            fig.savefig(stream, format='png', facecolor='white', dpi=155, metadata={'Software': 'Lesson 06 | UCI HAR'})
    finally:
        plt.close(fig)
    return check_png(path)


def header(fig, title: str, subtitle: str) -> None:
    fig.text(.065, .954, title, weight='bold', color=NAVY, size=19, va='top')
    fig.text(.065, .902, subtitle, size=11, color=STEEL, va='top')


def decorate(ax, title: str) -> None:
    ax.set_title(title, loc='left', color=NAVY, size=10.5, weight='bold', pad=6)
    ax.tick_params(colors=STEEL, labelsize=8, length=2)
    for spine in ax.spines.values():
        spine.set_visible(False)


def waveform(ax, values, fs, color):
    time = np.arange(len(values)) / fs
    ax.set_facecolor('#f1f6f9')
    ax.set_axisbelow(True)
    ax.grid(color='white', linewidth=1.0)
    ax.plot(time, values, linewidth=1.25, color=color)
    ax.set_xticks([0, .5, 1, 1.5, 2, 2.5])
    ax.set_xlim(time[0], time[-1])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))


def heat(ax, values, c, scale):
    dt, df = c['hop_length'] / c['sampling_rate'], c['sampling_rate'] / c['n_fft']
    nf, nt = values.shape
    image = ax.imshow(values, cmap='magma', origin='lower', interpolation='nearest', aspect='auto',
                      extent=(-dt/2, (nt-.5)*dt, -df/2, (nf-.5)*df), vmin=scale[0], vmax=scale[1])
    ax.set_xticks(np.arange(0, nt, 4) * dt)
    ax.set_yticks(np.arange(0, nf, 4) * df)
    return image


def colorbar(fig, image) -> None:
    bar = fig.colorbar(image, cax=fig.add_axes([.915, .164, .014, .608]))
    bar.ax.tick_params(labelsize=8, colors=STEEL)
    bar.set_label('ln(|STFT| + 1e-6)', color=NAVY, size=10)
    bar.outline.set_visible(False)


def render(directory: Path, data: Arrays, c: dict) -> dict:
    directory.mkdir(exist_ok=False)
    selected = plot_identity(data)
    indices = [item['split_index_0based'] for item in selected]
    subset = data['stft'][indices]
    scale = [float(subset.min()), float(subset.max())]
    png = {}
    for entry in selected:
        i = entry['split_index_0based']
        name, sid = entry['activity_name'], entry['sample_id']
        for view in ('raw', 'stft'):
            is_raw = view == 'raw'
            fig, axes = plt.subplots(3, 3, figsize=(13.6, 8.9))
            fig.subplots_adjust(left=.085, bottom=.097, top=.817, right=.965 if is_raw else .884, wspace=.265, hspace=.465)
            title = 'Raw  /  standardized time series' if is_raw else 'STFT  /  log magnitude'
            header(fig, f'{title}     •     {name}', f'sample_id: {sid}     |     subject: {entry["subject_id"]}     |     50 Hz     |     9 channels     |     training split')
            for j, ax in enumerate(axes.flat):
                decorate(ax, CHANNELS[j])
                if is_raw:
                    waveform(ax, data['raw'][i, :, j], c['sampling_rate'], PALETTE[j//3])
                else:
                    image = heat(ax, data['stft'][i, j], c, scale)
            if not is_raw:
                colorbar(fig, image)
            fig.text(.018, .455, 'Standardized value' if is_raw else 'Frequency (Hz)', color=NAVY, rotation=90, ha='center', va='center')
            fig.text(.48, .029, 'Sample time (s)' if is_raw else 'Frame center (s)', color=NAVY, ha='center')
            file = f'{name.lower()}_{view}_9ch.png'
            entry[view] = file
            png[file] = save(fig, directory / file)
    j = CHANNELS.index(DISPLAY_CH)
    fig, axes = plt.subplots(3, 2, figsize=(14, 9.6))
    fig.subplots_adjust(left=.085, right=.875, top=.809, bottom=.09, hspace=.52, wspace=.23)
    header(fig, f'Raw and STFT  /  {DISPLAY_CH}', 'Three training windows     |     identical sample IDs across each row     |     common y-range and color scale')
    vals = data['raw'][indices, :, j]
    lo, hi = float(vals.min()), float(vals.max())
    for row, entry in enumerate(selected):
        i = entry['split_index_0based']
        left, right = axes[row]
        sid, name = entry['sample_id'], entry['activity_name']
        decorate(left, f'{name}   •   {sid}   /   Raw')
        decorate(right, f'{name}   •   {sid}   /   STFT')
        waveform(left, data['raw'][i, :, j], c['sampling_rate'], PALETTE[row])
        left.set_ylim(lo-.05*(hi-lo), hi+.05*(hi-lo))
        left.set_ylabel('Standardized value', color=STEEL, fontsize=9)
        image = heat(right, data['stft'][i, j], c, scale)
        right.set_ylabel('Frequency (Hz)', color=STEEL, fontsize=9)
    axes[-1, 0].set_xlabel('Sample time (s)', color=NAVY)
    axes[-1, 1].set_xlabel('Frame center (s)', color=NAVY)
    colorbar(fig, image)
    png['compare_activities.png'] = save(fig, directory / 'compare_activities.png')
    return {'selected': selected, 'selection': 'first train index per activity ID 1, 3, 5',
            'channels': CHANNELS, 'comparison_channel': DISPLAY_CH, 'color_limits': scale,
            'png_size_px': png, 'source': 'train_raw_stft.npz'}
