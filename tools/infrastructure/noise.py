"""Template SNR of 10 s ECG windows, and a viewer for the noisier / cleaner windows of a dataset and class.

Template SNR (one number per window, in dB):
  1. R peaks with nk.ecg_peaks on the window the model sees (250 Hz, z-scored), once on x and once on -x (for a
     QRS whose main deflection is negative); the polarity giving the higher SNR is kept. Fewer than MIN_BEATS
     peaks, or an RR interval outside RR_RANGE, means no reliable beats: SNR = NaN, ranked as the noisiest.
  2. A +-HALF_QRS_MS window around each R peak, aligned to the median beat by shifting up to +-MAX_SHIFT samples.
     Only the QRS is used: in AF the QRS keeps its shape, while f-waves and the RR-dependent T wave vary from beat to
     beat. A full-beat window would score AF as noise.
  3. Template T = median beat. Beats with correlation < ECTOPIC_CORR to T are dropped as ectopic, but only if at most
     MAX_ECTOPIC_FRAC of the beats are dropped (more than that is noise, not ectopy, so every beat is kept).
  4. Each beat is fitted as gain * T + offset, so beat-to-beat amplitude changes (respiration, AF) and local
     baseline shifts (f-waves, slow wander) are not counted: only differences in QRS shape are noise.
     SNR = 10 log10(mean(gain^2) var(T) / var(beat - fit)), the residual variance multiplied by K/(K-1).

'Noisier' / 'cleaner' are not labels: they are the lowest / highest fraction q of template SNR within the sampled
windows of one dataset and class (or below / above a threshold in dB). Every window keeps its N / AF / AFL label.
SNR is scale-free, so z-scoring does not change it. The stored windows are already nk.ecg_clean-filtered, so the
SNR measures the in-band noise the model sees, not baseline wander or mains hum removed before.
"""
import sys
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT = Path('/Users/tristanmartin/Desktop/IIB PROJECT')
sys.path.insert(0, str(PROJECT / 'trials'))
from data.dataset import AFDataset      # noqa: E402
from data.ecg_augment import ECGAugment  # noqa: E402

FS = 250
SOURCES = {
    'AFDB':     {'data': PROJECT / 'BGM_GitHub/afdb_dataset/data',
                 'afl': PROJECT / 'BGM_GitHub/afdb_dataset/data_afl', 'fs': 250},
    'CPSC2021': {'data': PROJECT / 'BGM_GitHub/cpsc2021_dataset/data',
                 'afl': PROJECT / 'BGM_GitHub/cpsc2021_dataset/data_afl', 'fs': 200},
}
CLASSES = {'N': 'N', 'AF': 'AFIB', 'AFL': 'AFL'}          # name shown -> label stored in the npz
COLOURS = {'N': 'tab:blue', 'AF': 'tab:red', 'AFL': 'tab:purple'}
CACHE = PROJECT / 'tools/cache'                          # SNR tables, so a selection is computed once

HALF_QRS_MS = 60
MAX_SHIFT = 3            # samples (12 ms)
MIN_BEATS = 5
RR_RANGE = (0.25, 2.5)   # s: 240 bpm to 24 bpm
ECTOPIC_CORR = 0.8
MAX_ECTOPIC_FRAC = 0.3
VERSION = 'v2'           # in the cache file names: change it whenever window_snr changes


# ----------------------------------------------------------------------------------------------- template SNR
def window_snr(x, fs=FS):
    """Template SNR of one window (1-D, any scale). R peaks are detected on x and on -x (nk.ecg_peaks marks the
    most positive point, which misses a QRS whose main deflection is negative); the polarity with the higher SNR
    is kept. Returns a dict: snr_db (NaN = no reliable beats), n_beats, n_used, reason, polarity, and for
    plotting: peaks, used (bool per peak, False also for edge beats), beats (after the gain/offset fit), template."""
    results = [_snr_one_polarity(pol * x, fs) | {'polarity': pol} for pol in (1, -1)]
    finite = [r for r in results if np.isfinite(r['snr_db'])]
    return max(finite, key=lambda r: r['snr_db']) if finite else results[0]


def _snr_one_polarity(x, fs):
    import neurokit2 as nk
    out = {'snr_db': np.nan, 'n_beats': 0, 'n_used': 0, 'reason': '', 'peaks': np.array([], int),
           'used': np.array([], bool), 'beats': None, 'template': None}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            _, info = nk.ecg_peaks(x, sampling_rate=fs)
        peaks = np.asarray(info['ECG_R_Peaks'], dtype=int)
    except Exception:
        out['reason'] = 'R-peak detection failed'
        return out
    out['peaks'], out['n_beats'] = peaks, len(peaks)
    out['used'] = np.zeros(len(peaks), bool)
    rr = np.diff(peaks) / fs
    if len(peaks) < MIN_BEATS:
        out['reason'] = f'{len(peaks)} R peaks'
        return out
    if rr.min() < RR_RANGE[0] or rr.max() > RR_RANGE[1]:
        out['reason'] = f'RR {rr.min():.2f}-{rr.max():.2f} s'
        return out

    h, m = int(round(HALF_QRS_MS / 1000 * fs)), MAX_SHIFT
    inside = (peaks - h - m >= 0) & (peaks + h + m < len(x))
    if inside.sum() < MIN_BEATS:
        out['reason'] = 'too few beats away from the edges'
        return out
    wide = np.stack([x[p - h - m:p + h + m + 1] for p in peaks[inside]])
    template = np.median(wide[:, m:m + 2 * h + 1], axis=0)
    shifts = range(-m, m + 1)
    beats = np.stack([b[m + max(shifts, key=lambda s: b[m + s:m + s + 2 * h + 1] @ template):][:2 * h + 1]
                      for b in wide])
    template = np.median(beats, axis=0)

    with np.errstate(invalid='ignore', divide='ignore'):
        corr = np.array([np.corrcoef(b, template)[0, 1] for b in beats])
    keep = np.nan_to_num(corr, nan=-1) >= ECTOPIC_CORR
    if keep.sum() < MIN_BEATS or keep.mean() < 1 - MAX_ECTOPIC_FRAC:
        keep[:] = True                                   # too many outliers to be ectopy: noise, keep every beat
    beats = beats[keep]
    template = np.median(beats, axis=0)
    # each beat ~ gain * template + offset: beat-to-beat amplitude changes (respiration, AF) and local baseline
    # shifts (f-waves, slow wander) are physiology or out-of-band, so only shape differences count as noise
    design = np.column_stack([template, np.ones_like(template)])
    coef, *_ = np.linalg.lstsq(design, beats.T, rcond=None)        # (2, k)
    fitted = (design @ coef).T
    k = len(beats)
    residual = ((beats - fitted) ** 2).mean() * k / (k - 1)
    signal = (coef[0] ** 2).mean() * template.var()
    out['snr_db'] = 10 * np.log10(signal / residual) if residual > 0 and signal > 0 else np.nan
    out['n_used'] = k
    used = np.zeros(len(peaks), bool)
    used[np.flatnonzero(inside)[keep]] = True
    gain = np.where(np.abs(coef[0]) > 0.05, coef[0], np.nan)[:, None]  # for the plot: beats on the template's scale
    out.update(used=used, beats=(beats - coef[1][:, None]) / gain, template=template)
    return out


# ----------------------------------------------------------------------------------------------- data
def _normaliser(fs):
    """250 Hz and z-score, exactly as test.py (prob=0: no augmentation)."""
    return ECGAugment(target_fs=FS, original_fs=fs, prob=0.0, norm_type='zscore')


def _files(dataset, cls):
    folder = SOURCES[dataset]['afl' if cls == 'AFL' else 'data']
    return sorted(folder.glob('*.npz'))


def _patient(dataset, stem):
    return stem if dataset == 'AFDB' else stem.split('_')[1]         # CPSC2021 data_<case>_<n>


def _index(dataset, cls):
    """(file, window, minute) of every stored window of a class."""
    rows = []
    for f in _files(dataset, cls):
        with np.load(f) as d:
            labels = d['labels']
            if labels.size == 0:
                continue
            starts = d['starts'] if 'starts' in d else None
        for i in np.flatnonzero(labels == CLASSES[cls]):
            rows.append({'file': f.stem, 'window': int(i),
                         'minute': np.nan if starts is None else starts[i] / SOURCES[dataset]['fs'] / 60})
    return pd.DataFrame(rows)


def load_window(dataset, cls, file, window):
    """One window as the model sees it: (2500, 2) at 250 Hz, z-scored."""
    folder = SOURCES[dataset]['afl' if cls == 'AFL' else 'data']
    with np.load(folder / f'{file}.npz') as d:
        seg = d['segments'][window]
    return _normaliser(SOURCES[dataset]['fs'])(seg)


def _compute(dataset, cls, n_sample, seed):
    idx = _index(dataset, cls)
    if n_sample is not None and len(idx) > n_sample:
        idx = idx.sample(n_sample, random_state=seed)
    idx = idx.sort_values(['file', 'window']).reset_index(drop=True)
    normalise = _normaliser(SOURCES[dataset]['fs'])
    folder = SOURCES[dataset]['afl' if cls == 'AFL' else 'data']
    rows = []
    for file, grp in idx.groupby('file', sort=False):
        with np.load(folder / f'{file}.npz') as d:
            segs = d['segments'][grp['window'].to_numpy()]
        for (_, r), seg in zip(grp.iterrows(), segs):
            s = window_snr(normalise(seg)[:, 0])
            rows.append({**r.to_dict(), 'snr_db': s['snr_db'], 'n_beats': s['n_beats'], 'n_used': s['n_used'],
                         'reason': s['reason']})
    table = pd.DataFrame(rows)
    table.insert(0, 'patient', [_patient(dataset, f) for f in table['file']])
    table.insert(0, 'class', cls)
    table.insert(0, 'dataset', dataset)
    return table


@lru_cache(maxsize=None)
def snr_table(dataset, cls, n_sample=3000, seed=0, refresh=False):
    """Template SNR of a random sample of n_sample windows of one dataset and class (n_sample=None: every window).
    Saved in tools/cache, so later calls (and kernels) reuse it; refresh=True recomputes."""
    if dataset not in SOURCES:
        raise ValueError(f'dataset must be one of {list(SOURCES)}')
    if cls not in CLASSES:
        raise ValueError(f'cls must be one of {list(CLASSES)}')
    path = CACHE / f"snr_{VERSION}_{dataset}_{cls}_{'all' if n_sample is None else n_sample}_seed{seed}.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, dtype={'patient': str, 'file': str}, keep_default_na=False,
                           na_values={'snr_db': ['', 'nan'], 'minute': ['', 'nan']})
    table = _compute(dataset, cls, n_sample, seed)
    CACHE.mkdir(exist_ok=True)
    table.to_csv(path, index=False)
    return table


def select(table, noise='noisier', q=0.1, threshold_db=None):
    """Windows of a table by template SNR. noise: 'noisier', 'cleaner' or 'all'.
    Default: the lowest / highest fraction q of the table (windows with no reliable beats rank lowest).
    threshold_db: instead, SNR below (noisier, including no reliable beats) or at/above (cleaner) this value.
    Returns (rows, description)."""
    snr = table['snr_db'].fillna(-np.inf)
    if noise == 'all':
        return table, 'all windows'
    if threshold_db is not None:
        if noise == 'noisier':
            return table[snr < threshold_db], f'SNR < {threshold_db:g} dB or no reliable beats'
        return table[snr >= threshold_db], f'SNR >= {threshold_db:g} dB'
    k = max(1, int(np.ceil(q * len(table))))
    order = snr.sort_values(kind='stable')
    if noise == 'noisier':
        rows = table.loc[order.index[:k]]
        cut = order.iloc[k - 1]
        return rows, f'lowest {q:.0%} of SNR (<= {cut:.1f} dB)' if np.isfinite(cut) else \
            f'lowest {q:.0%} of SNR (no reliable beats)'
    if noise == 'cleaner':
        rows = table.loc[order.index[-k:]]
        return rows, f'highest {q:.0%} of SNR (>= {order.iloc[-k]:.1f} dB)'
    raise ValueError("noise must be 'noisier', 'cleaner' or 'all'")


# ----------------------------------------------------------------------------------------------- plots
def _row_title(r, s):
    snr = 'no reliable beats' + (f" ({r['reason']})" if r['reason'] else '') if not np.isfinite(r['snr_db']) \
        else f"SNR {r['snr_db']:.1f} dB ({s['n_used']}/{s['n_beats']} beats)"
    where = f"{r['file']} seg {int(r['window'])}" + (f" @ {r['minute']:.1f} min" if np.isfinite(r['minute']) else '')
    parts = [r['dataset'], f"patient {r['patient']}", where, r['class'], snr]
    # wrap at the ' | ' separators so the title fits over the (narrow) ECG panel
    max_chars, lines = int(120 * ECG_WIDTH), ['']
    for p in parts:
        if lines[-1] and len(lines[-1]) + 3 + len(p) > max_chars:
            lines.append(p)
        else:
            lines[-1] += (' | ' if lines[-1] else '') + p
    return '\n'.join(lines)


def time_span(seconds, length, fs=FS):
    """Sample range (start, stop) of a fixed `seconds`-long stretch centred on the middle of the window, so every
    plotted row shows the same time scale. seconds=None, 0 or >= the window length: the whole window."""
    n = int(round((seconds or 0) * fs))
    if n <= 0 or n >= length:
        return 0, length
    start = (length - n) // 2
    return start, start + n


ECG_WIDTH = 1 / 3   # ECG panel width relative to the original layout
SPEC_WIDTH = 1 / 3  # spectrogram panel width relative to the original layout; the beat panel keeps its size


def _layout(template):
    """Panel width ratios: ECG | QRS beats | spectrogram, or ECG | spectrogram without the template panel."""
    return [5 * ECG_WIDTH, 1.2, 1.6 * SPEC_WIDTH] if template else [5 * ECG_WIDTH, 2.2 * SPEC_WIDTH]


def _fig_width(template):
    """Figure width (inches) that keeps every panel at its original size (16 in figure with ratios
    [5, 1.2, 1.6] or [5, 2.2]) times its ECG_WIDTH / SPEC_WIDTH scale."""
    full = [5, 1.2, 1.6] if template else [5, 2.2]
    return 16 * sum(_layout(template)) / sum(full)


def plot_window(dataset, cls, file, window, row=None, axes=None, template=True, peaks=True, seconds=None):
    """ECG with R peaks (green = used in the template, orange = ectopic / near an edge), the aligned QRS beats with
    their template, and the spectrogram the model gets. peaks=False drops the R-peak marks on the ECG;
    template=False drops the QRS beat panel (ECG and spectrogram side by side). seconds zooms the ECG to that many
    seconds from the middle of the window (see time_span; dashed lines on the spectrogram mark the span); the
    spectrogram, the template and the SNR still use the full 10 s. The title still gives the SNR."""
    x2 = load_window(dataset, cls, file, window)
    x = x2[:, 0]
    s = window_snr(x)
    if row is None:
        row = {'dataset': dataset, 'class': cls, 'file': file, 'window': window, 'minute': np.nan,
               'patient': _patient(dataset, file), 'snr_db': s['snr_db'], 'reason': s['reason']}
    if axes is None:
        _, axes = plt.subplots(1, 3 if template else 2, figsize=(_fig_width(template), 2.6),
                               gridspec_kw={'width_ratios': _layout(template)})
    ax_ecg, ax_beat, ax_spec = axes if template else (axes[0], None, axes[1])
    t = np.arange(len(x)) / FS
    ax_ecg.plot(t, x, lw=0.6, color='k')
    h = HALF_QRS_MS / 1000
    for p, u in zip(s['peaks'] if peaks else [], s['used'] if peaks else []):
        ax_ecg.axvspan(p / FS - h, p / FS + h, color='tab:green' if u else 'tab:orange', alpha=0.15, lw=0)
        ax_ecg.plot(p / FS, x[p], 'o', ms=3, color='tab:green' if u else 'tab:orange')
    a, b = time_span(seconds, len(x))
    zoomed = (a, b) != (0, len(x))
    ax_ecg.set_xlim(a / FS, b / FS)  # exactly `seconds` wide, the same on every row
    if zoomed:  # y range from the stretch shown, not the whole window
        lo, hi = x[a:b].min(), x[a:b].max()
        pad = 0.08 * (hi - lo or 1)
        ax_ecg.set_ylim(lo - pad, hi + pad)
    ax_ecg.set_title(_row_title(row, s), fontsize=9, loc='left', color=COLOURS[cls])
    ax_ecg.set_xlabel('s')
    if ax_beat is None:
        pass
    elif s['beats'] is not None:
        tb = (np.arange(s['beats'].shape[1]) - s['beats'].shape[1] // 2) / FS * 1000
        ax_beat.plot(tb, s['beats'].T, color='grey', lw=0.6, alpha=0.6)
        ax_beat.plot(tb, s['template'], color='k', lw=1.5)
        ax_beat.set_xlabel('ms from R')
    else:
        ax_beat.text(0.5, 0.5, 'no template', ha='center', va='center', transform=ax_beat.transAxes)
    if ax_beat is not None:
        ax_beat.set_title('QRS beats + template' + (' (inverted)' if s.get('polarity') == -1 else ''), fontsize=9)
        ax_beat.set_yticks([])
    img = AFDataset._generate_image(None, x2)
    ax_spec.imshow(img, origin='lower', aspect='auto', extent=[0, 10, 0, 40])
    if zoomed:
        for v in (a / FS, b / FS):
            ax_spec.axvline(v, color='w', ls='--', lw=1)
    ax_spec.set_title('spectrogram\n(model input)', fontsize=9)
    ax_spec.set_xticks([0, 5, 10])  # the narrow panel has room for few ticks
    ax_spec.set_xlabel('s')
    ax_spec.set_ylabel('Hz')
    return s


def show(dataset='AFDB', cls='AF', noise='noisier', n=6, q=0.1, threshold_db=None, n_sample=3000, seed=0,
         pick_seed=0, template=True, peaks=True, seconds=None):
    """Plot n random windows of one dataset and class from the noisier / cleaner / all subset (see select).
    pick_seed changes which windows of the subset are drawn. peaks=False drops the R-peak marks on the ECG;
    template=False drops the QRS beat panel (ECG and spectrogram side by side). seconds zooms each ECG to that many
    seconds from the middle of the window (None / 0: all 10 s; the spectrogram stays 10 s). Returns the rows."""
    table = snr_table(dataset, cls, n_sample, seed)
    rows, desc = select(table, noise, q, threshold_db)
    if rows.empty:
        print(f'No {noise} windows ({desc})')
        return rows
    rows = rows.sample(min(n, len(rows)), random_state=pick_seed)
    rows = rows.sort_values('snr_db', na_position='first')
    fig, axes = plt.subplots(len(rows), 3 if template else 2, figsize=(_fig_width(template), 2.6 * len(rows)),
                             squeeze=False,
                             gridspec_kw={'width_ratios': _layout(template)})
    for ax_row, (_, r) in zip(axes, rows.iterrows()):
        plot_window(r['dataset'], r['class'], r['file'], int(r['window']), r, ax_row, template, peaks, seconds)
    fig.suptitle(f'{dataset} {cls}, {noise}: {desc}. {len(rows)} of {len(select(table, noise, q, threshold_db)[0])} '
                 f'such windows, from {len(table)} sampled', fontsize=11)
    fig.tight_layout()
    plt.show()
    return rows


def snr_summary(datasets=tuple(SOURCES), classes=tuple(CLASSES), n_sample=3000, seed=0):
    """Median and quantiles of template SNR per dataset and class, and the share with no reliable beats."""
    out = []
    for ds in datasets:
        for cls in classes:
            t = snr_table(ds, cls, n_sample, seed)
            if t.empty:
                continue
            s = t['snr_db']
            out.append({'dataset': ds, 'class': cls, 'windows': len(t),
                        'no reliable beats': f"{s.isna().mean():.1%}",
                        'q10 dB': s.quantile(0.1), 'median dB': s.median(), 'q90 dB': s.quantile(0.9),
                        '< 5 dB': f"{(s < 5).mean():.1%}", '< 10 dB': f"{(s < 10).mean():.1%}"})
    return pd.DataFrame(out).set_index(['dataset', 'class']).round(1)


def plot_snr_distributions(datasets=tuple(SOURCES), classes=tuple(CLASSES), n_sample=3000, seed=0,
                           lines=(5, 10)):
    """Histogram of template SNR per class, one panel per dataset. The legend gives the share with no reliable
    beats (not drawn). Dashed lines at `lines` dB."""
    fig, axes = plt.subplots(1, len(datasets), figsize=(7 * len(datasets), 3.6), squeeze=False, sharey=True)
    bins = np.linspace(-10, 40, 76)
    for ax, ds in zip(axes[0], datasets):
        for cls in classes:
            t = snr_table(ds, cls, n_sample, seed)
            if t.empty:
                continue
            s = t['snr_db']
            ax.hist(s.dropna().clip(bins[0], bins[-1]), bins=bins, density=True, histtype='step', lw=1.5,
                    color=COLOURS[cls],
                    label=f"{cls} (n={len(t)}, median {s.median():.1f} dB, no beats {s.isna().mean():.1%})")
        for v in lines:
            ax.axvline(v, color='grey', ls='--', lw=1)
        ax.set_title(ds)
        ax.set_xlabel('template SNR (dB)')
        ax.legend(fontsize=8)
    axes[0][0].set_ylabel('density')
    fig.tight_layout()
    plt.show()


def explorer(n_sample=3000, seed=0):
    """Widgets: dataset, class, noisier / cleaner / all, how many windows, the fraction q (or a dB threshold)."""
    import ipywidgets as w
    from IPython.display import display, clear_output
    dataset = w.Dropdown(options=list(SOURCES), description='Dataset')
    cls = w.Dropdown(options=list(CLASSES), value='AF', description='Class')
    noise = w.ToggleButtons(options=['noisier', 'cleaner', 'all'], description='Windows')
    n = w.IntSlider(value=6, min=1, max=12, description='How many')
    q = w.FloatSlider(value=0.1, min=0.01, max=0.5, step=0.01, description='Fraction q', readout_format='.0%')
    use_thr = w.Checkbox(value=False, description='Use dB threshold instead of q')
    thr = w.FloatText(value=5.0, description='Threshold dB')
    pick = w.IntText(value=0, description='Draw seed')
    pks = w.Checkbox(value=True, description='Show R peaks')
    tmpl = w.Checkbox(value=True, description='Show QRS template')
    secs = w.FloatSlider(value=0, min=0, max=10, step=0.5, description='Seconds (0=all)', readout_format='.1f')
    button = w.Button(description='Show', button_style='primary')
    status = w.HTML()
    out = w.Output()

    def run(_=None):
        with out:
            clear_output(wait=True)
            status.value = (f'Computing template SNR for {dataset.value} {cls.value} '
                            f'(first time for a dataset and class: up to a few minutes)...')
            show(dataset.value, cls.value, noise.value, n.value, q.value, thr.value if use_thr.value else None,
                 n_sample, seed, pick.value, tmpl.value, pks.value, secs.value)
            status.value = ''

    button.on_click(run)
    display(w.VBox([w.HBox([dataset, cls]), noise, w.HBox([n, q]), w.HBox([use_thr, thr]), w.HBox([pks, tmpl, secs]),
                    w.HBox([pick, button]), status, out]))
