"""Results viewer for the three-class Icentia11k runs: accuracy, AUC, sensitivity, specificity and confusion matrices
for each fold and over all folds, for each training run in RUNS. Used from results_viewer.ipynb:

    from results_viewer import viewer
    viewer()

or directly: show_fold('run 3 - no changes', 2), show_overall('run 3 - no changes').

A run's test outputs (metrics.json and test_predictions.csv of each fold, written by test.py) are copied from the
local mirror (vol_local/, where test.py --local writes since 8 Dec 2026) or else the Modal Volume into runs/<run>/fold_<k>/ the first time the run is opened and read from there afterwards. The Volume
keeps only the latest results of a config title, so the local copy keeps each run as it was.

To add a run: add an entry to RUNS (its name, a note on what changed, its classes, and the config title of each
fold; optionally 'results', the Volume folder of its results, and 'config_dir', the folder of its configs, when they
are not /icentia_runs/results and configs).
"""
import json
import os
import re
import shutil
import subprocess

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODAL = os.path.expanduser('~/venvs/iib/bin/modal')
LOCAL_RESULTS = os.path.join(os.path.dirname(HERE), 'vol_local')   # local mirror of the Volume (local_mirror.py)
CLASSES = ('N', 'AFIB', 'AFL')            # all classes; a run may use some of them (RUNS[run]['classes'])
FILES = ('metrics.json', 'test_predictions.csv')

RUNS = {    # in the order of the report: test 1, run 2, run 3
    # Test 1 (called test 3 until 11 Dec 2026): the original MGCNet (author's code) trained on AFDB or CPSC2021, best
    # fold by Spec (N) (AFDB set as in trials/icentia_runs/documentation.md), tested without retraining on run 2's N
    # and AFIB test windows.
    'test 1 - original on icentia (AFDB models)': {
        'note': "MGCNet trained on AFDB (BGM_GitHub/new_runs), best checkpoint of each fold by Spec (N): folds 1, 2, 5 "
                "_afdb_only, folds 3, 4 _authcopy. Tested on run 2's 20,000 N + 20,000 AFIB Icentia11k test windows. "
                "8 Dec 2026.",
        'classes': ('N', 'AFIB'),
        'results': '/icentia_runs/results/test1_original_on_icentia',
        'config_dir': 'configs/test1_original_on_icentia',
        'folds': {1: 'bgm_afdb_1_afdb_only', 2: 'bgm_afdb_2_afdb_only', 3: 'bgm_afdb_3_authcopy',
                  4: 'bgm_afdb_4_authcopy', 5: 'bgm_afdb_5_afdb_only'},
    },
    'test 1 - original on icentia (CPSC models)': {
        'note': "MGCNet trained on CPSC2021 (BGM_GitHub/new_runs), best checkpoint of each fold by Spec (N): folds "
                "1-3 _authcopy, fold 4 seed 143249, fold 5 seed 320601. Tested on run 2's 20,000 N + 20,000 AFIB "
                "Icentia11k test windows. 8 Dec 2026.",
        'classes': ('N', 'AFIB'),
        'results': '/icentia_runs/results/test1_original_on_icentia',
        'config_dir': 'configs/test1_original_on_icentia',
        'folds': {1: 'bgm_cpsc_1_authcopy', 2: 'bgm_cpsc_2_authcopy', 3: 'bgm_cpsc_3_authcopy',
                  4: 'bgm_cpsc_4_authcopy_seed143249', 5: 'bgm_cpsc_5_authcopy_seed320601'},
    },
    'run 2 - binary': {
        'note': "N vs AFIB, otherwise as run 3: the same settings and the same N and AFIB windows in every split "
                "(run 3's draw with AFL dropped), so 40,000 / 10,000 / 20,000 windows per class. A10 GPU, 8 Dec 2026.",
        'classes': ('N', 'AFIB'),
        'folds': {k: f'bgm_icentia2_fold{k}' for k in (1, 2, 3, 4)},
    },
    'run 3 - no changes': {
        'note': "The author's _authcopy settings with vertical flip off. 40,000 / 10,000 / 20,000 windows per class "
                "(train / val / test), at most 300 per patient per class. A10 GPU, 7 Dec 2026 "
                "(called run 1 until 11 Dec 2026).",
        'classes': ('N', 'AFIB', 'AFL'),
        'folds': {k: f'bgm_icentia3_fold{k}' for k in (1, 2, 3, 4)},
    },
}

# Colours: the dataviz reference palette (light). Classes keep categorical slots 1-3 in every chart. The confusion
# matrix shades correct cells (diagonal) green and errors red, each light to dark with the share of the true class,
# around the palette's green (slot 6) and red (slot 8); text stays in the ink colours.
CLASS_COLOURS = {'N': '#257de0', 'AFIB': '#f47230', 'AFL': '#00b894'}
CORRECT_RAMP = ['#e6f5e9', '#008a17', '#00420b']
ERROR_RAMP = ['#fde6e6', '#ec4647', '#8a1718']
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'

_loaded = {}


# ------------------------------------------------------------------------------------------------------ data
def run_dir(run):
    return os.path.join(HERE, 'runs', re.sub(r'[^A-Za-z0-9]+', '_', run).strip('_'))   # run 3 -> run_3_no_changes


def fetch(run, refresh=False):
    """Copy the run's fold results from the Volume: only missing files, or all of them with refresh=True."""
    for k, title in RUNS[run]['folds'].items():
        d = os.path.join(run_dir(run), f'fold_{k}')
        os.makedirs(d, exist_ok=True)
        for name in FILES:
            path = os.path.join(d, name)
            if refresh or not os.path.exists(path):
                src = f"{RUNS[run].get('results', '/icentia_runs/results')}/{title}/{name}"
                local = os.path.join(LOCAL_RESULTS, src.lstrip('/'))   # tests run on the Mac (test.py --local)
                if os.path.exists(local):
                    shutil.copyfile(local, path)
                    continue
                r = subprocess.run([MODAL, 'volume', 'get', '--force', 'icentia', src, path],
                                   capture_output=True, text=True)
                if r.returncode != 0 or not os.path.exists(path):
                    raise RuntimeError(f'Could not copy {title}/{name} from the Volume: {r.stderr.strip()[-300:]}')
    _loaded.pop(run, None)


def load(run):
    """{fold: {'metrics', 'y', 'prob', 'patient', 'row'}} for a run, fetched from the Volume if not yet copied."""
    if run not in _loaded:
        fetch(run)
        folds = {}
        for k in RUNS[run]['folds']:
            d = os.path.join(run_dir(run), f'fold_{k}')
            with open(os.path.join(d, 'metrics.json')) as f:
                metrics = json.load(f)
            p = pd.read_csv(os.path.join(d, 'test_predictions.csv'))
            folds[k] = {'metrics': metrics, 'y': p['label'].to_numpy(), 'patient': p['patient'].to_numpy(),
                        'row': p['row'].to_numpy(),
                        'prob': p[[f'prob_class_{i}' for i in range(len(RUNS[run]['classes']))]].to_numpy()}
        _loaded[run] = folds
    return _loaded[run]


def same_test_windows(folds):
    """Whether every fold was tested on the same windows (the folds of data_split/icentia_3class share a test set)."""
    first = next(iter(folds.values()))
    return all(np.array_equal(f['patient'], first['patient']) and np.array_equal(f['row'], first['row'])
               for f in folds.values())


def summary(m):
    """{metric: value} from one fold's metrics.json, in display order."""
    s = {'Accuracy': m['accuracy'], 'Balanced accuracy': m['balanced_accuracy'],
         'AUC (macro, one-vs-rest)': m['auc'], 'F1 (macro)': m['f1_score']}
    for key, name in (('sensitivity', 'Sensitivity'), ('specificity', 'Specificity'), ('auc_ovr', 'AUC')):
        for c in m['classes']:
            s[f'{name} {c}'] = m['per_class'][c][key]
    return s


# ------------------------------------------------------------------------------------------------------ HTML parts
# No fixed text colours: the tables follow the notebook's light or dark theme.
_CELL = 'padding:4px 12px;border-bottom:1px solid rgba(128,128,128,0.25);'


def _tiles(items):
    """Stat tiles: [(label, value, small print)]."""
    tiles = ''.join(
        f'<div style="border:1px solid rgba(128,128,128,0.35);border-radius:8px;padding:8px 16px;min-width:150px">'
        f'<div style="font-size:12px;opacity:0.7">{label}</div>'
        f'<div style="font-size:24px;line-height:1.3">{value}</div>'
        f'<div style="font-size:11px;opacity:0.7">{small}</div></div>' for label, value, small in items)
    return f'<div style="display:flex;gap:12px;flex-wrap:wrap;margin:8px 0">{tiles}</div>'


def _table(header, rows, caption=''):
    head = ''.join(f'<th style="{_CELL}text-align:{"left" if i == 0 else "right"};font-weight:600">{h}</th>'
                   for i, h in enumerate(header))
    body = ''.join('<tr>' + ''.join(
        f'<td style="{_CELL}text-align:{"left" if i == 0 else "right"};font-variant-numeric:tabular-nums">{v}</td>'
        for i, v in enumerate(r)) + '</tr>' for r in rows)
    cap = f'<caption style="caption-side:top;text-align:left;opacity:0.7;padding:4px 0">{caption}</caption>' if caption else ''
    return f'<table style="border-collapse:collapse;margin:8px 0">{cap}<tr>{head}</tr>{body}</table>'


# ------------------------------------------------------------------------------------------------------ charts
def _style(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _title(ax, title, subtitle=''):
    ax.set_title(title, loc='left', color=INK, fontsize=11, pad=22 if subtitle else 8)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=INK2, fontsize=8.5, va='bottom')


def _text_on(rgb):
    """White or the primary ink, whichever contrasts more with a fill colour (WCAG relative luminance)."""
    c = np.asarray(rgb[:3], dtype=float)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    lum = float(lin @ [0.2126, 0.7152, 0.0722])
    return 'white' if 1.05 / (lum + 0.05) > (lum + 0.05) / 0.0597 else INK     # 0.0597: INK's luminance + 0.05


def plot_confusion(ax, cm, classes, title, subtitle=''):
    """Rows = true class, columns = predicted. Diagonal (correct) green, the rest (errors) red, darker for a larger
    share of the true class (same 0-1 scale for both); first line = that share, second = the number of windows."""
    from matplotlib.colors import LinearSegmentedColormap
    cm = np.asarray(cm)
    share = cm / cm.sum(axis=1, keepdims=True)
    correct = LinearSegmentedColormap.from_list('correct', CORRECT_RAMP)
    error = LinearSegmentedColormap.from_list('error', ERROR_RAMP)
    n = len(classes)
    rgb = np.array([[(correct if i == j else error)(share[i, j]) for j in range(n)] for i in range(n)])
    ax.imshow(rgb)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f'{share[i, j]:.1%}\n{cm[i, j]:,}', ha='center', va='center', fontsize=9,
                    color=_text_on(rgb[i, j]))
    for b in np.arange(n + 1) - 0.5:                       # 2 px surface gaps between cells
        ax.axhline(b, color='white', linewidth=2)
        ax.axvline(b, color='white', linewidth=2)
    ax.set_xticks(range(n), classes)
    ax.set_yticks(range(n), classes)
    ax.set_xlabel('Predicted', color=INK2, fontsize=9)
    ax.set_ylabel('True', color=INK2, fontsize=9)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    _title(ax, title, subtitle)


def plot_roc(ax, y, prob, metrics):
    """One-vs-rest ROC curve per class, with the model's operating point (predicted class = highest probability).
    With two classes the two curves mirror each other, so only the second class's (AFIB against N) is drawn."""
    from sklearn.metrics import roc_curve
    classes = metrics['classes']
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1)
    for i, c in enumerate(classes):
        if len(classes) == 2 and i == 0:
            continue
        fpr, tpr, _ = roc_curve(y == i, prob[:, i])
        pc = metrics['per_class'][c]
        ax.plot(fpr, tpr, color=CLASS_COLOURS[c], linewidth=2, label=f"{c}   AUC {pc['auc_ovr']:.3f}")
        ax.plot(1 - pc['specificity'], pc['sensitivity'], 'o', markersize=8, color=CLASS_COLOURS[c],
                markeredgecolor='white', markeredgewidth=2, zorder=3)
    ax.set_xlim(-0.01, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel('False positive rate (1 - specificity)', color=INK2, fontsize=9)
    ax.set_ylabel('True positive rate (sensitivity)', color=INK2, fontsize=9)
    _style(ax)
    ax.grid(axis='x', color=GRID, linewidth=0.8)
    leg = ax.legend(loc='lower right', frameon=False, fontsize=9)
    for t in leg.get_texts():
        t.set_color(INK)
    _title(ax, f'ROC curve, {classes[1]} against {classes[0]}' if len(classes) == 2 else
           'ROC curves, one class against the other two',
           'Dot: where the model operates (it predicts the class with the highest probability)')


def plot_by_fold(ax, table, metric, classes, title, subtitle=''):
    """One dot per fold and class for `metric` ('Sensitivity', 'Specificity' or 'AUC'); thin line = mean of folds."""
    folds = list(table)
    x = np.arange(len(folds))
    for i, c in enumerate(classes):
        vals = np.array([table[k][f'{metric} {c}'] for k in folds])
        ax.hlines(vals.mean(), -0.4, len(folds) - 0.6, color=CLASS_COLOURS[c], linewidth=1, alpha=0.6)
        ax.plot(x + (i - (len(classes) - 1) / 2) * 0.14, vals, 'o', linestyle='none', markersize=8, color=CLASS_COLOURS[c],
                markeredgecolor='white', markeredgewidth=1.5, label=c, zorder=3)
    ax.set_xticks(x, [f'Fold {k}' for k in folds])
    ax.set_xlim(-0.5, len(folds) - 0.5)
    _style(ax)
    ax.tick_params(axis='x', length=0)
    _title(ax, title, subtitle)


# ------------------------------------------------------------------------------------------------------ views
def _fmt(v):
    return f'{v:.4f}' if v is not None else '-'


def show_fold(run, fold):
    """Headline numbers, per-class table, confusion matrix and ROC curves of one fold."""
    import matplotlib.pyplot as plt
    from IPython.display import HTML, display
    f = load(run)[fold]
    m = f['metrics']
    classes = m['classes']
    n = int(np.sum(m['confusion_matrix']))
    display(HTML(_tiles([
        ('Accuracy', f"{m['accuracy']:.3f}", 'equals balanced accuracy: equal classes'),
        ('AUC (macro, one-vs-rest)', f"{m['auc']:.3f}", f'{classes[1]} against {classes[0]}' if len(classes) == 2
         else f'mean of the {len(classes)} class AUCs'),
        ('F1 (macro)', f"{m['f1_score']:.3f}", ''),
        ('Test windows', f'{n:,}', f'{n // len(classes):,} per class'),
    ]) + _table(['Class', 'Sensitivity', 'Specificity', 'Precision', 'F1', 'AUC (one-vs-rest)', 'Windows'],
                [[c] + [_fmt(m['per_class'][c][k]) for k in ('sensitivity', 'specificity', 'precision', 'f1', 'auc_ovr')]
                 + [f"{m['per_class'][c]['support']:,}"] for c in classes],
                f'{run}, fold {fold} ({RUNS[run]["folds"][fold]}). Precision and F1 hold for equal classes only.')))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={'width_ratios': [1, 1.15]})
    plot_confusion(axes[0], m['confusion_matrix'], classes, f'Confusion matrix, fold {fold}',
                   'Green: correct, red: errors. Share of each true class (row), then the number of windows')
    plot_roc(axes[1], f['y'], f['prob'], m)
    fig.tight_layout()
    plt.show()


def show_overall(run):
    """Each metric per fold with mean and SD, the summed confusion matrix, and sensitivity and AUC by fold."""
    import matplotlib.pyplot as plt
    from IPython.display import HTML, display
    folds = load(run)
    table = {k: summary(f['metrics']) for k, f in folds.items()}
    names = list(next(iter(table.values())))
    stats = {s: (np.mean([table[k][s] for k in folds]), np.std([table[k][s] for k in folds], ddof=1)) for s in names}
    shared = same_test_windows(folds)
    classes = RUNS[run]['classes']
    auc_classes = classes[1:] if len(classes) == 2 else classes     # two classes: both AUCs are the same number
    display(HTML(_tiles([
        ('Accuracy', f"{stats['Accuracy'][0]:.3f} ± {stats['Accuracy'][1]:.3f}", f'mean ± SD over {len(folds)} folds'),
        ('AUC (macro, one-vs-rest)', f"{stats['AUC (macro, one-vs-rest)'][0]:.3f} ± {stats['AUC (macro, one-vs-rest)'][1]:.3f}", ''),
        ('F1 (macro)', f"{stats['F1 (macro)'][0]:.3f} ± {stats['F1 (macro)'][1]:.3f}", ''),
        ('Test set', 'shared' if shared else 'differs', 'the same windows in every fold' if shared
         else 'folds tested on different windows'),
    ]) + _table(['Metric'] + [f'Fold {k}' for k in folds] + ['Mean ± SD'],
                [[s] + [_fmt(table[k][s]) for k in folds] + [f'{stats[s][0]:.4f} ± {stats[s][1]:.4f}'] for s in names],
                f'{run}: {RUNS[run]["note"]} SD across folds (n-1).')))
    cm = sum(np.asarray(f['metrics']['confusion_matrix']) for f in folds.values())
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={'width_ratios': [1, 1.1, 1.1]})
    plot_confusion(axes[0], cm, classes, f'Confusion matrix, {len(folds)} folds summed',
                   'Green: correct, red: errors. ' + ('Each fold scored the same test windows' if shared
                                                      else 'Folds scored different windows'))
    plot_by_fold(axes[1], table, 'Sensitivity', classes, 'Sensitivity by fold', 'Line: mean over folds')
    plot_by_fold(axes[2], table, 'AUC', auc_classes, f'AUC by fold, {classes[1]} against {classes[0]}'
                 if len(classes) == 2 else 'AUC by fold, one class against the other two', 'Line: mean over folds')
    lo = min(min(table[k][f'{s} {c}'] for k in folds for c in classes) for s in ('Sensitivity', 'AUC'))
    for ax in axes[1:]:
        ax.set_ylim(np.floor(lo * 20) / 20 - 0.025, 1.005)      # same scale on both panels
    handles, labels = axes[1].get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.68, 1.0), ncol=len(classes), frameon=False,
                     fontsize=9)
    for t in leg.get_texts():
        t.set_color(INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    plt.show()


def viewer():
    """Pick a training run, then a fold or Overall."""
    import ipywidgets as w
    from IPython.display import clear_output, display
    run = w.Dropdown(options=list(RUNS), description='Training run', style={'description_width': 'initial'},
                     layout=w.Layout(width='420px'))
    view = w.ToggleButtons(description='Show', style={'button_width': '90px'})
    status = w.HTML()
    out = w.Output()
    busy = {'switching': False}

    def draw(*_):
        if busy['switching'] or view.value is None:
            return
        with out:
            clear_output(wait=True)
            status.value = f'Loading {run.value} (copied from the Modal Volume the first time)...'
            try:
                if view.value == 'Overall':
                    show_overall(run.value)
                else:
                    show_fold(run.value, int(view.value.split()[1]))
                status.value = ''
            except Exception as e:                   # e.g. no Modal access for a run not copied yet
                status.value = f'<b>Could not show {run.value}:</b> {e}'

    def switch_run(*_):
        busy['switching'] = True
        view.options = ['Overall'] + [f'Fold {k}' for k in RUNS[run.value]['folds']]
        view.value = 'Overall'
        busy['switching'] = False
        draw()

    run.observe(switch_run, 'value')
    view.observe(draw, 'value')
    display(w.VBox([run, view, status, out]))
    switch_run()
