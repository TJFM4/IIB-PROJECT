"""Window viewer for the three-class Icentia11k runs: the test windows of one fold, each with its ECG, the spectrogram
the model saw and the three predicted probabilities. Filter by outcome (correct / wrong), true class, predicted class,
patient and a probability range, and sort by that probability. Used from segment_viewer.ipynb:

    from segment_viewer import board
    board()

Predictions come from runs/<run>/fold_<k>/test_predictions.csv (copied from the Volume by results_viewer). The ECG
comes from windows/, filled once per set of test windows by fetch_windows.py (the folds of run 3 share the same
60,000 windows):
    ~/venvs/iib/bin/python understanding/fetch_windows.py --run "run 3 - no changes"
Without it the board still filters, counts and lists the windows, without the traces.

After each change of filter, `segment_viewer.selection` holds the matching windows as a DataFrame, in the board's order.
"""
import math
import os
import sys

import numpy as np
import pandas as pd

from results_viewer import (AXIS, CLASS_COLOURS, CLASSES, GRID, INK, INK2, RUNS, _table, _title, load, run_dir,
                            same_test_windows)

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)                       # icentia_investigation: configs/ and data/
WINDOW_DIR = os.path.join(HERE, 'windows')
FS = 250
# Correct = neutral gray, wrong = categorical slot 7 (violet): neither is one of the three class colours.
CORRECT_COLOUR, WRONG_COLOUR, SHADE = '#9c9c9c', '#6a4ce2', '#f3f3f3'
PROB_OF = ('Predicted class', 'True class')       # then the run's classes
SORTS = ('Highest probability first', 'Lowest probability first', 'Patient, then position in the recording',
         'Random')

selection = None
_tables, _store, _transforms = {}, {}, {}


# ------------------------------------------------------------------------------------------------------ windows/
def _key(patient, row):
    return np.asarray(patient, dtype=np.int64) * 10_000_000 + np.asarray(row, dtype=np.int64)


def window_store():
    """The copied windows: {'key', 'signals' (memory-mapped float16 [n, 2500]), 'patient', 'row', 'label',
    'seg_idx', 'start_sample'}, or None before the first fetch. Re-read when fetch_windows.py has added windows."""
    meta_path, sig_path = os.path.join(WINDOW_DIR, 'meta.npz'), os.path.join(WINDOW_DIR, 'signals.npy')
    if not (os.path.exists(meta_path) and os.path.exists(sig_path)):
        return None
    stamp = (os.path.getmtime(meta_path), os.path.getmtime(sig_path))
    if _store.get('stamp') != stamp:
        with np.load(meta_path) as m:
            meta = {k: m[k] for k in m.files}
        signals = np.load(sig_path, mmap_mode='r')
        if len(signals) != len(meta['patient']):
            raise RuntimeError(f'{WINDOW_DIR} is incomplete (meta.npz and signals.npy differ): delete the folder and '
                               'run fetch_windows.py again')
        _store.clear()
        _store.update(meta, key=_key(meta['patient'], meta['row']), signals=signals, stamp=stamp)
    return _store


def add_windows(patient, row, signals, label, seg_idx, start_sample):
    """Merge windows read by fetch_windows.py into windows/, kept sorted by (patient, row). Returns how many it holds."""
    new = {'patient': patient, 'row': row, 'label': label, 'seg_idx': seg_idx, 'start_sample': start_sample}
    old = window_store()
    if old is not None:
        keep = ~np.isin(old['key'], _key(patient, row))
        new = {k: np.concatenate([old[k][keep], v]) for k, v in new.items()}
        signals = np.concatenate([np.asarray(old['signals'])[keep], signals])
    order = np.lexsort((new['row'], new['patient']))
    os.makedirs(WINDOW_DIR, exist_ok=True)
    with open(os.path.join(WINDOW_DIR, '.gitignore'), 'w') as f:
        f.write('*\n')                                   # ~300 MB: kept out of git
    tmp_sig, tmp_meta = os.path.join(WINDOW_DIR, 'signals.tmp.npy'), os.path.join(WINDOW_DIR, 'meta.tmp.npz')
    np.save(tmp_sig, signals[order])
    np.savez(tmp_meta, **{k: v[order] for k, v in new.items()})
    os.replace(tmp_sig, os.path.join(WINDOW_DIR, 'signals.npy'))
    os.replace(tmp_meta, os.path.join(WINDOW_DIR, 'meta.npz'))
    _store.clear()
    return len(order)


def missing_windows(run):
    """The run's test windows (patient number, row, label 0 N / 1 AFIB / 2 AFL) that are not in windows/ yet."""
    ids = np.array([CLASSES.index(c) for c in RUNS[run]['classes']])        # the run's labels -> index labels
    t = pd.concat([pd.DataFrame({'patient': pd.Series(f['patient']).str[1:].astype(int), 'row': f['row'],
                                 'label': ids[f['y']]}) for f in load(run).values()])
    return not_in_store(t.drop_duplicates(['patient', 'row']))


def not_in_store(t):
    """The rows of a (patient, row, label) table whose windows are not in windows/ yet."""
    store = window_store()
    if store is not None:
        t = t[~np.isin(_key(t['patient'], t['row']), store['key'])]
    return t.reset_index(drop=True)


def signal(patient, row):
    """(float32 ECG [2500], segment number, start sample) of one window, or None if it has not been copied."""
    store = window_store()
    if store is None:
        return None
    k = _key(int(patient[1:]), row)
    i = np.searchsorted(store['key'], k)
    if i == len(store['key']) or store['key'][i] != k:
        return None
    return np.asarray(store['signals'][i], dtype=np.float32), int(store['seg_idx'][i]), int(store['start_sample'][i])


def model_input(run, fold, sig):
    """The z-scored ECG and the 128x128 spectrogram that test.py gives the model for this window: the fold config's
    test transform (ECGAugment, no augmentation) and the author's _generate_image, imported from data/."""
    title = RUNS[run]['folds'][fold]
    if title not in _transforms:
        import yaml
        if PARENT not in sys.path:
            sys.path.insert(0, PARENT)
        from data.dataset import IcentiaDataset
        from data.ecg_augment import ECGAugment
        with open(os.path.join(PARENT, RUNS[run].get('config_dir', 'configs'), f'{title}.yaml')) as f:
            aug = yaml.safe_load(f)['augmentation']['test']
        _transforms[title] = (ECGAugment(**aug), IcentiaDataset._generate_image)
    transform, image = _transforms[title]
    x = transform(sig[:, None])
    return x[:, 0], image(None, x)


# ------------------------------------------------------------------------------------------------------ table
def _classes(t):
    """The classes of a window table (or one row of it), from its probability columns."""
    cols = t.columns if hasattr(t, 'columns') else t.index
    return tuple(c for c in CLASSES if f'P({c})' in cols)


def windows_table(run, fold):
    """One row per test window of a fold: patient, row, true and predicted class, correct, P(N), P(AFIB), P(AFL),
    quality grade and, when every fold was tested on the same windows, in how many folds it was misclassified."""
    if (run, fold) not in _tables:
        folds = load(run)
        p = pd.read_csv(os.path.join(run_dir(run), f'fold_{fold}', 'test_predictions.csv'))
        names = np.array(RUNS[run]['classes'])
        t = pd.DataFrame({'patient': p['patient'], 'row': p['row'], 'true': names[p['label']],
                          'predicted': names[p['prediction']], 'correct': p['label'] == p['prediction']})
        for i, c in enumerate(names):
            t[f'P({c})'] = p[f'prob_class_{i}']
        t['quality'] = p['quality']
        if same_test_windows(folds):
            t['wrong in folds'] = sum((f['prob'].argmax(1) != f['y']).astype(int) for f in folds.values())
        _tables[(run, fold)] = t
    return _tables[(run, fold)]


def prob_value(t, prob_of):
    """Each window's probability of its predicted class, of its true class, or of one class."""
    classes = _classes(t)
    P = t[[f'P({c})' for c in classes]].to_numpy()
    if prob_of == 'Predicted class':
        return P.max(axis=1)
    if prob_of == 'True class':
        return P[np.arange(len(t)), pd.Categorical(t['true'], categories=classes).codes]
    return P[:, classes.index(prob_of)]


def filter_windows(t, outcome='All', true='All', predicted='All', patient='All', prob_of='Predicted class',
                   prob_range=(0.0, 1.0)):
    """(mask without the probability range, mask with it, the probability used)."""
    m = np.ones(len(t), dtype=bool)
    if outcome != 'All':
        m &= t['correct'].to_numpy() == (outcome == 'Correct')
    if true != 'All':
        m &= t['true'].to_numpy() == true
    if predicted != 'All':
        m &= t['predicted'].to_numpy() == predicted
    if patient != 'All':
        m &= t['patient'].to_numpy() == patient
    v = prob_value(t, prob_of)
    lo, hi = prob_range
    return m, m & (v >= lo - 1e-9) & (v <= hi + 1e-9), v


def order_windows(t, idx, v, sort):
    """Positions idx in the chosen order (Random is the same order each time for the same filters)."""
    if sort == SORTS[0]:
        return idx[np.argsort(-v[idx], kind='stable')]
    if sort == SORTS[1]:
        return idx[np.argsort(v[idx], kind='stable')]
    if sort == SORTS[2]:
        return idx[np.lexsort((t['row'].to_numpy()[idx], t['patient'].to_numpy()[idx]))]
    return idx[np.random.default_rng(0).permutation(len(idx))]


def patient_options(t):
    """Dropdown options: all patients, then each patient, most misclassified windows first."""
    g = t.assign(wrong=~t['correct']).groupby('patient').agg(n=('row', 'size'), wrong=('wrong', 'sum'))
    classes = _classes(t)
    by_class = t.groupby(['patient', 'true']).size().unstack(fill_value=0).reindex(columns=list(classes), fill_value=0)
    g = g.join(by_class).sort_values(['wrong', 'n'], ascending=[False, False])
    return [(f'All patients ({len(g):,})', 'All')] + [
        (f"{p}: {r.wrong:,} wrong of {r.n:,}   ({', '.join(f'{c} {r[c]:,}' for c in classes if r[c])})", p)
        for p, r in g.iterrows()]


# ------------------------------------------------------------------------------------------------------ charts
def _clean(ax, left=True):
    for side in ('top', 'right') + (() if left else ('left',)):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8.5)


def plot_probability(ax, v, correct, prob_range, prob_of):
    """Histogram (log scale) of the probability used, correct and wrong windows apart; outside the range shaded."""
    bins = np.linspace(0, 1, 51)
    lo, hi = prob_range
    ax.axvspan(0, lo, color=SHADE, zorder=0, linewidth=0)
    ax.axvspan(hi, 1, color=SHADE, zorder=0, linewidth=0)
    for mask, colour, name in ((correct, CORRECT_COLOUR, 'Correct'), (~correct, WRONG_COLOUR, 'Wrong')):
        if mask.any():
            ax.stairs(np.histogram(v[mask], bins)[0], bins, color=colour, linewidth=2, label=f'{name} ({mask.sum():,})')
    ax.set_yscale('symlog', linthresh=1, linscale=0.4)
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(f'Probability of the {prob_of.lower() if "class" in prob_of else prob_of + " class"}',
                  color=INK2, fontsize=9)
    ax.set_ylabel('Windows (log)', color=INK2, fontsize=9)
    ax.yaxis.set_major_formatter(lambda y, _: f'{y:,.0f}')
    _clean(ax)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if ax.get_legend_handles_labels()[0]:
        leg = ax.legend(loc='upper left', frameon=False, fontsize=9)
        for txt in leg.get_texts():
            txt.set_color(INK)
    _title(ax, 'How sure the model was, for the windows matching the other filters',
           'Bins of 0.02. Shaded: outside the chosen range')


def _strip(ax, t0, x):
    """5 s of ECG with an ECG-paper grid: lines every 0.2 s, darker every second."""
    ax.plot(t0 + np.arange(len(x)) / FS, x, color=INK, linewidth=0.8)
    ax.set_xlim(t0, t0 + len(x) / FS)
    ax.set_xticks(np.arange(t0, t0 + 5.01, 1))
    ax.set_xticks(np.arange(t0, t0 + 5.01, 0.2), minor=True)
    ax.grid(axis='x', which='major', color='#d9d9d9', linewidth=0.8)
    ax.grid(axis='x', which='minor', color=SHADE, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_ylabel('z-score', color=INK2, fontsize=8.5)
    _clean(ax)


# Page layout in inches: each window is a block of BLOCK_H; columns: ECG strips, spectrogram, probabilities.
FIG_W, BLOCK_H = 15.0, 3.35
TITLE_H, STRIP_H, STRIP_GAP, BOTTOM_H = 0.55, 0.95, 0.3, 0.45
COLS = {'ecg': (0.7, 10.1), 'spec': (11.35, 1.5), 'prob': (13.75, 1.0)}      # (left, width)


def plot_window(fig, top, run, fold, r, n_folds):
    """One window, its block starting `top` inches below the figure's top: the ECG in two 5 s strips, the model's
    spectrogram and the three probabilities."""
    H = fig.get_figheight()

    def axes(col, y_top, h):                         # y_top: inches below the block's top
        left, width = COLS[col]
        return fig.add_axes([left / FIG_W, (H - top - y_top - h) / H, width / FIG_W, h / H])

    a1 = axes('ecg', TITLE_H, STRIP_H)
    a2 = axes('ecg', TITLE_H + STRIP_H + STRIP_GAP, STRIP_H)
    sp = axes('spec', TITLE_H, 2 * STRIP_H + STRIP_GAP)
    pb = axes('prob', TITLE_H, 2 * STRIP_H + STRIP_GAP)
    got = signal(r['patient'], r['row'])
    verdict = 'correct' if r['correct'] else 'wrong'
    sub = [f"quality {r['quality']}"]
    if 'wrong in folds' in r:
        sub.append(f"wrong in {r['wrong in folds']} of {n_folds} folds")
    if got is None:
        for ax in (a1, a2, sp):
            ax.axis('off')
        a1.text(0, 0.5, 'ECG not copied yet: run fetch_windows.py (see the note above the board)', color=INK2,
                fontsize=9, transform=a1.transAxes)
    else:
        sig, seg, start = got
        x, img = model_input(run, fold, sig)
        sub.insert(0, f"{r['patient']}_s{seg:02d}, {int(start / FS) // 60}:{int(start / FS) % 60:02d} into the segment")
        _strip(a1, 0, x[:5 * FS])
        _strip(a2, 5, x[5 * FS:])
        lo, hi = x.min(), x.max()
        for ax in (a1, a2):                          # same scale on both strips
            ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
        a2.set_xlabel('Seconds', color=INK2, fontsize=8.5, labelpad=2)
        sp.imshow(img, origin='lower', aspect='auto', extent=(0, 10, 0, 40))
        sp.set_yticks([0, 10, 20, 30, 40])
        sp.set_xticks([0, 5, 10])
        sp.set_ylabel('Hz', color=INK2, fontsize=8.5, labelpad=1)
        sp.set_xlabel('Seconds', color=INK2, fontsize=8.5, labelpad=2)
        sp.tick_params(colors=INK2, labelsize=8)
        for s in sp.spines.values():
            s.set_visible(False)
        sp.set_title('Model input', loc='left', color=INK2, fontsize=9)
    _title(a1, f"{r['patient']}, window {r['row']}:  true {r['true']},  predicted {r['predicted']}  ({verdict})",
           '  ·  '.join(sub))
    classes = _classes(r)
    probs = [r[f'P({c})'] for c in classes]
    y = np.arange(len(classes))[::-1]
    pb.barh(y, probs, color=[CLASS_COLOURS[c] for c in classes], height=0.55)
    for yi, p in zip(y, probs):
        pb.text(p + 0.04, yi, f'{p:.3f}', va='center', color=INK, fontsize=9)
    pb.set_yticks(y, [f'{c} (true)' if c == r['true'] else c for c in classes])
    for lab, c in zip(pb.get_yticklabels(), classes):
        lab.set_fontweight('bold' if c == r['true'] else 'normal')
        lab.set_color(INK)
    pb.set_xlim(0, 1.45)
    pb.set_ylim(-0.6, len(classes) - 0.4)
    pb.set_xticks([])
    _clean(pb, left=False)
    pb.spines['bottom'].set_visible(False)
    pb.tick_params(length=0, labelsize=9)
    pb.set_title('Probability', loc='left', color=INK2, fontsize=9)


def show_windows(run, fold, t, idx):
    """Draw the windows at positions idx of the fold's table, then list them in a table."""
    import matplotlib.pyplot as plt
    from IPython.display import HTML, display
    n_folds = len(RUNS[run]['folds'])
    fig = plt.figure(figsize=(FIG_W, BLOCK_H * len(idx)))
    for k, i in enumerate(idx):
        plot_window(fig, k * BLOCK_H, run, fold, t.iloc[i], n_folds)
    plt.show()
    classes = _classes(t)
    cols = ['patient', 'row', 'true', 'predicted'] + [f'P({c})' for c in classes] + ['quality'] + \
        (['wrong in folds'] if 'wrong in folds' in t else [])
    rows = [[r['patient'], r['row'], r['true'], r['predicted']] + [f"{r[f'P({c})']:.4f}" for c in classes]
            + [r['quality']] + ([f"{r['wrong in folds']} of {n_folds}"] if 'wrong in folds' in t else [])
            for _, r in t.iloc[idx].iterrows()]
    display(HTML(_table([c.capitalize() if not c.startswith('P(') else c for c in cols], rows,
                        'The windows above, top to bottom')))


# ------------------------------------------------------------------------------------------------------ board
def board():
    """Filters, a probability histogram and pages of windows for one training run and fold."""
    import ipywidgets as w
    import matplotlib.pyplot as plt
    from IPython.display import clear_output, display

    lab = {'description_width': '105px'}
    run = w.Dropdown(options=list(RUNS), description='Training run', style=lab, layout=w.Layout(width='430px'))
    fold = w.ToggleButtons(description='Fold', style={**lab, 'button_width': '64px'})
    outcome = w.ToggleButtons(options=['All', 'Correct', 'Wrong'], value='Wrong', description='Outcome',
                              style={**lab, 'button_width': '76px'})
    true_c = w.ToggleButtons(options=('All',), description='True class', style={**lab, 'button_width': '64px'})
    pred_c = w.ToggleButtons(options=('All',), description='Predicted', style={**lab, 'button_width': '64px'})
    patient = w.Dropdown(description='Patient', style=lab, layout=w.Layout(width='560px'))
    prob_of = w.Dropdown(options=PROB_OF, description='Probability of', style=lab, layout=w.Layout(width='300px'))
    prob_range = w.FloatRangeSlider(value=(0.0, 1.0), min=0, max=1, step=0.01, description='Range', style=lab,
                                    continuous_update=False, readout_format='.2f', layout=w.Layout(width='560px'))
    sort = w.Dropdown(options=SORTS, description='Order', style=lab, layout=w.Layout(width='430px'))
    per_page = w.Dropdown(options=[2, 4, 6, 8, 12], value=6, description='Per page', layout=w.Layout(width='170px'))
    page = w.BoundedIntText(value=1, min=1, max=1, description='Page', layout=w.Layout(width='150px'),
                            style={'description_width': '40px'})
    buttons = [(w.Button(description='◀ Previous', layout=w.Layout(width='110px')),
                w.Button(description='Next ▶', layout=w.Layout(width='110px'))) for _ in range(2)]
    page_info = [w.HTML(), w.HTML()]
    status, summary, hist_out, page_out = w.HTML(), w.HTML(), w.Output(), w.Output()
    state = {'busy': False, 't': None, 'order': np.zeros(0, dtype=int)}

    def draw_page(*_):
        if state['busy'] or state['t'] is None:
            return
        idx, n = state['order'], per_page.value
        start = (page.value - 1) * n
        part = idx[start:start + n]
        info = (f'Windows {start + 1:,}–{start + len(part):,} of {len(idx):,}, page {page.value} of {page.max}'
                if len(part) else 'No windows match.')
        for h in page_info:
            h.value = info
        with page_out:
            clear_output(wait=True)
            if len(part):
                show_windows(run.value, int(fold.value.split()[1]), state['t'], part)

    def paginate(*_):
        state['busy'] = True
        page.max = max(1, math.ceil(len(state['order']) / per_page.value))
        page.value = 1
        state['busy'] = False
        draw_page()

    def refilter(*_):
        global selection
        if state['busy'] or state['t'] is None:
            return
        t = state['t']
        before, m, v = filter_windows(t, outcome.value, true_c.value, pred_c.value, patient.value, prob_of.value,
                                      prob_range.value)
        state['order'] = order_windows(t, np.flatnonzero(m), v, sort.value)
        selection = t.iloc[state['order']]
        sel, ok = selection, selection['correct']
        n_pat = sel['patient'].nunique()
        counts = ' · '.join(f'{c} {(sel["true"] == c).sum():,}' for c in _classes(t))
        summary.value = (f'<b>{len(sel):,}</b> windows match ({ok.sum():,} correct, {(~ok).sum():,} wrong) from '
                         f'{n_pat:,} patient{"s" if n_pat != 1 else ""}. True class: {counts}.')
        with hist_out:
            clear_output(wait=True)
            fig, ax = plt.subplots(figsize=(15, 2.6), layout='constrained')
            plot_probability(ax, v[before], t['correct'].to_numpy()[before], prob_range.value, prob_of.value)
            plt.show()
        paginate()

    def switch_fold(*_):
        if state['busy'] or fold.value is None:
            return
        status.value = f'Loading {run.value}, {fold.value}...'
        try:
            t = windows_table(run.value, int(fold.value.split()[1]))
        except Exception as e:                      # e.g. no Modal access for a run not copied yet
            status.value = f'<b>Could not load {run.value}:</b> {e}'
            return
        state['busy'] = True
        keep = patient.value
        patient.options = patient_options(t)
        patient.value = keep if keep in set(t['patient']) else 'All'
        state['busy'] = False
        state['t'] = t
        missing = len(missing_windows(run.value))
        status.value = '' if not missing else (
            f'<b>ECG not copied for {missing:,} of these windows.</b> Filters and counts work; for the traces run, '
            f'once, in a terminal in icentia_investigation (a few minutes on Modal, about 300 MB for 60,000 windows): '
            f'<code>~/venvs/iib/bin/python understanding/fetch_windows.py --run "{run.value}"</code>, '
            f'then pick the fold again.')
        refilter()

    def switch_run(*_):
        state['busy'] = True
        classes = RUNS[run.value]['classes']
        for c in (true_c, pred_c):
            keep = c.value
            c.options = ('All',) + classes
            c.value = keep if keep in c.options else 'All'
        keep = prob_of.value
        prob_of.options = PROB_OF + classes
        prob_of.value = keep if keep in prob_of.options else PROB_OF[0]
        fold.options = [f'Fold {k}' for k in RUNS[run.value]['folds']]
        fold.value = fold.options[0]
        state['busy'] = False
        switch_fold()

    def step(d):
        def go(_):
            page.value = min(max(page.value + d, 1), page.max)
        return go

    run.observe(switch_run, 'value')
    fold.observe(switch_fold, 'value')
    for c in (outcome, true_c, pred_c, patient, prob_of, prob_range, sort):
        c.observe(refilter, 'value')
    per_page.observe(paginate, 'value')
    page.observe(draw_page, 'value')
    for prev_b, next_b in buttons:
        prev_b.on_click(step(-1))
        next_b.on_click(step(1))
    nav = [w.HBox([b[0], b[1], h]) for b, h in zip(buttons, page_info)]
    nav[0].children = nav[0].children + (page, per_page)
    display(w.VBox([w.HBox([run, fold]), outcome, true_c, pred_c, patient, w.HBox([prob_of, prob_range]), sort,
                    status, summary, hist_out, nav[0], page_out, nav[1]]))
    switch_run()
