"""Grad-CAM and t-SNE for the Icentia11k runs (built 11 Dec 2026 for run 3; works for any run in results_viewer.RUNS).

The methods are those of tools/infrastructure/visual.py (the AFDB / CPSC2021 plots), adapted to three classes and the
Icentia test windows:
  Grad-CAM  the BatchNorm before the last ReLU of each branch (expand3_time[-2], expand3_freq[-2]), as in the author's
            interpretability.py; model in eval() mode; gradient of the explained class's logit. Each map is ReLU'd and
            min-max scaled to [0, 1] within its window, so compare where attention falls, not its strength.
            Resolution: time map 313 steps (0.032 s); spectrogram map 16 x 16 cells (2.5 Hz x 0.625 s).
  t-SNE     the 128-d penultimate features (output of the classifier's ReLU) of a stratified random sample of test
            windows, standardised, PCA-initialised t-SNE; drawn as in visual.ipynb (N red, AFIB blue, AFL purple,
            KDE contours of the densest 50% / 90%, 2-sigma covariance ellipses, misclassified windows ringed; with
            interactive=True plotly, hover and click-to-view with optional Grad-CAM). Class separation is measured in
            the 128-d space (silhouette), not on the picture.

Inputs: the cached test windows (windows/, filled by fetch_windows.py) through the fold config's test transform
(segment_viewer.model_input), the checkpoint from the Volume via local_mirror (downloaded once into vol_local/). The
recomputed probabilities are checked against the fold's test_predictions.csv (tested on float32 data on Modal; the
cache is float16, which moved probabilities by at most ~0.002 in earlier checks).

    import explain
    explain.plot_gradcam('run 3 - no changes', 4, true='AFL', predicted='AFIB')
    explain.plot_cam_spectrum('run 3 - no changes', 4)
    explain.plot_tsne('run 3 - no changes', 4, interactive=True)   # or plot_tsne_folds('run 3 - no changes')

Figures are saved in figures/<run>/ when save=True.
"""
import os
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)                        # icentia_investigation: configs/, data/, model/
for p in (HERE, PARENT):
    if p not in sys.path:
        sys.path.insert(0, p)

import local_mirror                                    # noqa: E402
import segment_viewer as sv                            # noqa: E402
from model.bgm import GMCNet                           # noqa: E402
from results_viewer import CLASS_COLOURS, INK, INK2, RUNS, run_dir   # noqa: E402

FS = 250
F_MAX = 40                                             # the spectrogram's top frequency (Hz)
CAM_CMAP = 'jet'                                       # as in the paper: red = high attention
WRONG = '#6a4ce2'                                      # the window viewer's colour for errors
FIG_DIR = os.path.join(HERE, 'figures')
RUNS_CLASSES_ORDER = ('N', 'AFIB', 'AFL')
_models = {}


# ------------------------------------------------------------------------------------------------------ model
def config(run, fold):
    title = RUNS[run]['folds'][fold]
    with open(os.path.join(PARENT, RUNS[run].get('config_dir', 'configs'), f'{title}.yaml')) as f:
        return yaml.safe_load(f)


def load_model(run, fold):
    """The fold's checkpoint in eval() mode on the CPU (copied from the Volume the first time)."""
    if (run, fold) not in _models:
        cfg = config(run, fold)
        path = local_mirror.ensure(f"{cfg['logging']['checkpoint_dir']}/{cfg['title']}.pth")
        model = GMCNet(num_classes=cfg['model']['num_classes'])
        model.load_state_dict(torch.load(path, map_location='cpu'))
        _models[(run, fold)] = model.eval()
    return _models[(run, fold)]


def model_inputs(run, fold, rows):
    """z-scored ECG [n, 2500] and spectrograms [n, 128, 128, 3] of these windows, as test.py gave them to the model."""
    xs, imgs = [], []
    for patient, row in zip(rows['patient'], rows['row']):
        s = sv.signal(patient, row)
        if s is None:
            raise FileNotFoundError(f'{patient} row {row} is not in windows/: run understanding/fetch_windows.py '
                                    f'--run "{run}" first')
        x, img = sv.model_input(run, fold, s[0])
        xs.append(x)
        imgs.append(img)
    return np.stack(xs).astype(np.float32), np.stack(imgs).astype(np.float32)


def _tensors(xs, imgs):
    return (torch.from_numpy(xs[:, :, None]),                      # [B, 2500, 1]
            torch.from_numpy(imgs).permute(0, 3, 1, 2).contiguous())  # [B, 3, 128, 128]


def check_probs(rows, probs, tol=0.01):
    """Recomputed probabilities against test_predictions.csv: raises if they differ by more than tol (then this
    checkpoint or preprocessing is not the one that produced the predictions)."""
    classes = list(sv._classes(rows))
    saved = rows[[f'P({c})' for c in classes]].to_numpy()
    gap = np.abs(probs - saved).max(axis=1)
    if gap.max() > tol:
        i = rows.index[int(gap.argmax())]
        raise RuntimeError(f'Recomputed probabilities differ from test_predictions.csv by {gap.max():.4f} '
                           f'(window {i}): not the checkpoint or preprocessing that produced the predictions')
    return gap


# ------------------------------------------------------------------------------------------------------ windows
def choose_windows(run, fold, true=None, predicted=None, n=4, seed=0, windows=None):
    """Rows of segment_viewer.windows_table: the given windows (index labels), or n at random among those with this
    true and predicted class (None = any), in patient order."""
    t = sv.windows_table(run, fold)
    if windows is not None:
        return t.loc[list(windows)]
    sel = t
    if true is not None:
        sel = sel[sel['true'] == true]
    if predicted is not None:
        sel = sel[sel['predicted'] == predicted]
    if sel.empty:
        raise ValueError(f'No test windows with true {true} and predicted {predicted} in fold {fold}')
    pick = np.random.default_rng(seed).choice(sel.index, size=min(n, len(sel)), replace=False)
    return t.loc[np.sort(pick)]


# ------------------------------------------------------------------------------------------------------ Grad-CAM
def _scale(cam):
    """Min-max scale each window's map to [0, 1]; all-zero maps stay zero. Returns (scaled, max before scaling)."""
    flat = cam.flatten(1)
    lo, hi = flat.min(1).values, flat.max(1).values
    shape = (-1,) + (1,) * (cam.dim() - 1)
    return ((cam - lo.view(shape)) / (hi - lo).clamp_min(1e-12).view(shape)).numpy(), hi.numpy()


def _gradcam(model, xs, imgs, target=None):
    """Grad-CAM on both branches for a batch (see the module docstring). target: class index per window, or None
    for the model's prediction. The last ReLU of each branch is in-place, so the stored activations end up
    post-ReLU and a full backward hook would fail; the older register_backward_hook is used, as in visual.py."""
    x_t, x_f = _tensors(xs, imgs)
    layers = {'time': model.expand3_time[-2], 'freq': model.expand3_freq[-2]}
    acts, grads, handles = {}, {}, []
    for name, layer in layers.items():
        handles.append(layer.register_forward_hook(lambda m, i, o, name=name: acts.__setitem__(name, o.detach())))
        handles.append(layer.register_backward_hook(
            lambda m, gi, go, name=name: grads.__setitem__(name, go[0].detach())))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            logits, _, _ = model(x_t, x_f)
            cls = logits.argmax(1) if target is None else torch.as_tensor(target, dtype=torch.long)
            # eval(): each window's logits depend only on that window, so one backward pass over the summed
            # scores gives every window its own gradients
            logits.gather(1, cls[:, None]).sum().backward()
    finally:
        for h in handles:
            h.remove()
        model.zero_grad(set_to_none=True)

    with torch.no_grad():
        w_t = grads['time'].mean(dim=2, keepdim=True)                              # [B, 256, 1]
        cam_t = torch.relu((w_t * acts['time']).sum(1))                            # [B, 313]
        cam_t = F.interpolate(cam_t[:, None], size=xs.shape[1], mode='linear', align_corners=True)[:, 0]
        w_f = grads['freq'].mean(dim=(2, 3), keepdim=True)                         # [B, 256, 1, 1]
        cam_f = torch.relu((w_f * acts['freq']).sum(1))                            # [B, 16, 16]
        cam_f = F.interpolate(cam_f[:, None], size=imgs.shape[1:3], mode='bilinear', align_corners=False)[:, 0]
        cam_t, max_t = _scale(cam_t)
        cam_f, max_f = _scale(cam_f)
        probs = torch.softmax(logits, 1).numpy()
    return {'cam_t': cam_t, 'cam_f': cam_f, 'max_t': max_t, 'max_f': max_f, 'probs': probs, 'cls': cls.numpy()}


def gradcam_windows(run, fold, rows, target='pred', batch_size=32, tol=0.01):
    """Grad-CAM maps for these windows (rows of choose_windows).

    target: 'pred' (the model's prediction, as in the paper), 'true', or a class name ('N', 'AFIB', 'AFL').
    Returns (rows plus 'cam for' / 'empty time map' / 'empty spectrogram map', maps): maps holds 'x' [n, 2500],
    'img' [n, 128, 128, 3], 'cam_t' [n, 2500] and 'cam_f' [n, 128, 128], each scaled to [0, 1] per window."""
    classes = list(RUNS[run]['classes'])
    model = load_model(run, fold)
    xs, imgs = model_inputs(run, fold, rows)
    if target == 'pred':
        targets = None
    elif target == 'true':
        targets = np.array([classes.index(c) for c in rows['true']])
    else:
        targets = np.full(len(rows), classes.index(target))
    outs = [_gradcam(model, xs[s:s + batch_size], imgs[s:s + batch_size],
                     None if targets is None else targets[s:s + batch_size])
            for s in range(0, len(rows), batch_size)]
    out = {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}
    check_probs(rows, out['probs'], tol)
    rows = rows.assign(**{'cam for': [classes[c] for c in out['cls']], 'empty time map': out['max_t'] == 0,
                          'empty spectrogram map': out['max_f'] == 0})
    return rows, {'x': xs, 'img': imgs, 'cam_t': out['cam_t'], 'cam_f': out['cam_f']}


def _save(fig, run, name):
    d = os.path.join(FIG_DIR, os.path.basename(run_dir(run)))
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, name)
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    return path


def plot_gradcam(run, fold, true=None, predicted=None, n=4, seed=0, windows=None, target='pred', alpha=0.5,
                 save=False, show=True):
    """Grad-CAM on the ECG (as in the paper's Figure 6) and on the spectrogram, one row per window.
    Windows: n at random with this true / predicted class (None = any), or the given window indices.
    Returns the windows' rows (see gradcam_windows) and, with save=True, the saved file's path."""
    rows = choose_windows(run, fold, true, predicted, n, seed, windows)
    rows, maps = gradcam_windows(run, fold, rows, target)
    classes = sv._classes(rows)

    fig, axes = plt.subplots(len(rows), 2, figsize=(15, 2.5 * len(rows)), squeeze=False,
                             gridspec_kw={'width_ratios': [3, 1]}, layout='constrained')
    t = np.arange(maps['x'].shape[1]) / FS
    for k, ((ax_ecg, ax_spec), (i, row)) in enumerate(zip(axes, rows.iterrows())):
        x = maps['x'][k]
        pad = 0.05 * (x.max() - x.min())
        ylim = (x.min() - pad, x.max() + pad)
        ok = row['true'] == row['predicted']
        probs = '  '.join(f"P({c}) {row[f'P({c})']:.2f}" for c in classes)
        note = ' (map empty: no evidence for this class)' if row['empty time map'] else ''
        ax_ecg.imshow(maps['cam_t'][k][None, :], cmap=CAM_CMAP, vmin=0, vmax=1, alpha=alpha, aspect='auto',
                      extent=[0, t[-1], *ylim])
        ax_ecg.plot(t, x, lw=0.7, color=INK)
        ax_ecg.set_xlim(0, t[-1])
        ax_ecg.set_ylim(*ylim)
        ax_ecg.set_ylabel('z-score', color=INK2)
        ax_ecg.set_title(f"{'✓' if ok else '✗'} {row['patient']} row {row['row']} | true {row['true']} → "
                         f"predicted {row['predicted']} | {probs} | CAM for {row['cam for']}{note}",
                         fontsize=10, loc='left', color=INK)
        for spine in ax_ecg.spines.values():
            spine.set_edgecolor(INK2 if ok else WRONG)
            spine.set_linewidth(1 if ok else 2)
        # spectrogram in grey so the heatmap reads clearly (as the author's script and visual.py)
        ax_spec.imshow(maps['img'][k].mean(-1), cmap='gray', origin='lower', aspect='auto',
                       extent=[0, t[-1], 0, F_MAX])
        ax_spec.imshow(maps['cam_f'][k], cmap=CAM_CMAP, vmin=0, vmax=1, alpha=alpha * 0.8, origin='lower',
                       aspect='auto', extent=[0, t[-1], 0, F_MAX])
        ax_spec.set_ylabel('Hz', color=INK2)
    axes[-1, 0].set_xlabel('time (s)', color=INK2)
    axes[-1, 1].set_xlabel('time (s)', color=INK2)
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap=CAM_CMAP), ax=axes, shrink=0.6,
                 label='Grad-CAM (scaled per window)')
    which = f"true {true or 'any'} → predicted {predicted or 'any'}" if windows is None else 'chosen windows'
    fig.suptitle(f"{run} | fold {fold} ({RUNS[run]['folds'][fold]}) | {which} | Grad-CAM for the "
                 f"{'prediction' if target == 'pred' else target + ' class' if target != 'true' else 'true class'}",
                 fontsize=12, color=INK)
    path = _save(fig, run, f"gradcam_fold{fold}_{true or 'any'}_to_{predicted or 'any'}_{target}.png") if save else None
    plt.show() if show else plt.close(fig)
    return (rows, path) if save else rows


def cam_spectrum(run, fold, groups=None, n=200, seed=0, target='pred'):
    """Average attention over frequency: for each (true, predicted) group, n random windows' spectrogram Grad-CAM
    (scaled per window) averaged over time and windows, and the windows' mean power spectrum (Welch, z-scored ECG).
    Returns {group: (cam profile [128] over 0-40 Hz, mean PSD, PSD frequencies, number of windows)}."""
    from scipy.signal import welch
    classes = RUNS[run]['classes']
    groups = groups or [(c, c) for c in classes] + [(a, b) for a in classes for b in classes
                                                     if a != b and {a, b} <= {'AFIB', 'AFL'}]
    out = {}
    for k, (true, pred) in enumerate(groups):
        rows = choose_windows(run, fold, true, pred, n, seed + k)
        _, maps = gradcam_windows(run, fold, rows, target)
        f, psd = welch(maps['x'], fs=FS, nperseg=2 * FS, axis=1)
        out[(true, pred)] = (maps['cam_f'].mean(axis=(0, 2)), psd.mean(0), f, len(rows))
    return out


def plot_cam_spectrum(run, fold, groups=None, n=200, seed=0, target='pred', save=False, show=True):
    """Two panels: mean spectrogram Grad-CAM by frequency, and mean power spectrum, for each (true, predicted)
    group (default: the correct windows of each class, then AFIB ↔ AFL errors). Correct groups are solid in their
    class colour; errors are dashed in the true class's colour."""
    res = cam_spectrum(run, fold, groups, n, seed, target)
    hz = np.linspace(0, F_MAX, 128)
    fig, (ax_c, ax_p) = plt.subplots(1, 2, figsize=(13, 4.2), layout='constrained')
    for (true, pred), (cam, psd, f, m) in res.items():
        style = dict(color=CLASS_COLOURS[true], lw=2 if true == pred else 1.6, ls='-' if true == pred else '--',
                     label=f'true {true} → predicted {pred} (n={m})')
        ax_c.plot(hz, cam, **style)
        keep = f <= F_MAX
        ax_p.semilogy(f[keep], psd[keep], **style)
    ax_c.set_xlabel('frequency (Hz)', color=INK2)
    ax_c.set_ylabel('mean Grad-CAM (scaled per window)', color=INK2)
    ax_c.set_title('Where the spectrogram branch looks (averaged over time)', fontsize=10, loc='left', color=INK)
    ax_p.set_xlabel('frequency (Hz)', color=INK2)
    ax_p.set_ylabel('mean power (z-scored ECG)', color=INK2)
    ax_p.set_title('Mean power spectrum of the same windows (Welch, 2 s)', fontsize=10, loc='left', color=INK)
    for ax in (ax_c, ax_p):
        ax.set_xlim(0, F_MAX)
        ax.grid(color='#e7e7e7', lw=0.6)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    ax_c.legend(fontsize=8, frameon=False)
    fig.suptitle(f"{run} | fold {fold} ({RUNS[run]['folds'][fold]}) | spectrogram Grad-CAM for the "
                 f"{'prediction' if target == 'pred' else target}", fontsize=12, color=INK)
    path = _save(fig, run, f'cam_spectrum_fold{fold}_{target}.png') if save else None
    plt.show() if show else plt.close(fig)
    return (res, path) if save else res


# ------------------------------------------------------------------------------------------------------ t-SNE
def features(run, fold, n_per_class=500, seed=0, batch_size=64, tol=0.01):
    """128-d penultimate features of n_per_class random test windows of each class.
    Returns (features [n, 128], rows of windows_table)."""
    t = sv.windows_table(run, fold)
    rng = np.random.default_rng(seed)
    pick = np.concatenate([rng.choice(g.index, size=min(n_per_class, len(g)), replace=False)
                           for _, g in t.groupby('true')])
    rows = t.loc[np.sort(pick)]
    model = load_model(run, fold)
    store = {}
    hook = model.classifier[1].register_forward_hook(lambda m, i, o: store.__setitem__('h', o.detach()))
    feats, probs = [], []
    try:
        with torch.no_grad(), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for s in range(0, len(rows), batch_size):
                xs, imgs = model_inputs(run, fold, rows.iloc[s:s + batch_size])
                logits, _, _ = model(*_tensors(xs, imgs))
                feats.append(store['h'].numpy().copy())
                probs.append(torch.softmax(logits, 1).numpy())
    finally:
        hook.remove()
    check_probs(rows, np.concatenate(probs), tol)
    return np.concatenate(feats), rows


def separation(feats, rows):
    """Silhouette (-1..1, higher = better separated) of each pair of classes and of all classes, computed on the
    standardised 128-d features (t-SNE distorts distances)."""
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler
    z = StandardScaler().fit_transform(feats)
    lab = rows['true'].to_numpy()
    classes = [c for c in RUNS_CLASSES_ORDER if c in set(lab)]
    out = [{'classes': ' / '.join(classes), 'silhouette': silhouette_score(z, lab)}]
    for i, a in enumerate(classes):
        for b in classes[i + 1:]:
            m = np.isin(lab, [a, b])
            out.append({'classes': f'{a} / {b}', 'silhouette': silhouette_score(z[m], lab[m])})
    return pd.DataFrame(out).round(3)



def _ellipse(pts, n_std=2.0, n=100):
    vals, vecs = np.linalg.eigh(np.cov(pts.T))
    a = np.linspace(0, 2 * np.pi, n)
    circle = np.stack([np.cos(a), np.sin(a)]) * (n_std * np.sqrt(np.maximum(vals, 0)))[:, None]
    return (vecs @ circle).T + pts.mean(0)


def _kde_lines(pts, levels=(0.5, 0.9)):
    """Contours enclosing roughly the densest 50% and 90% of a group's points."""
    import contourpy
    from scipy.stats import gaussian_kde
    kde = gaussian_kde(pts.T)
    dens = kde(pts.T)
    lo, hi = pts.min(0), pts.max(0)
    pad = 0.1 * (hi - lo)
    gx, gy = np.meshgrid(np.linspace(lo[0] - pad[0], hi[0] + pad[0], 120),
                         np.linspace(lo[1] - pad[1], hi[1] + pad[1], 120))
    gz = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    gen = contourpy.contour_generator(gx, gy, gz)
    return [line for th in np.quantile(dens, 1 - np.array(levels)) for line in gen.lines(th)]


def tsne(run, fold, n_per_class=500, seed=0, perplexity=30):
    """(embedding [n, 2], rows, separation table) for one fold."""
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler
    feats, rows = features(run, fold, n_per_class, seed)
    z = StandardScaler().fit_transform(feats)
    keep = z.std(0) > 0                                   # dead ReLU units are constant: drop them
    emb = TSNE(n_components=2, perplexity=perplexity, init='pca', learning_rate='auto',
               random_state=seed).fit_transform(z[:, keep])
    rows = rows.assign(active_dims=int(keep.sum()))
    return emb, rows, separation(feats, rows)


# Appearance as tools/infrastructure/visual.py (the t-SNE of visual.ipynb, MGCNet v2 Figure 7 colours): in-domain
# Normal red, AF blue, flutter purple; the set name (here the test data, Icentia) leads each legend entry.
TSNE_COLOURS = {'N': 'tab:red', 'AFIB': 'tab:blue', 'AFL': 'tab:purple'}
TSNE_SET = 'Icentia'


def _tsne_title(run, fold, rows):
    return (f"{RUNS[run]['folds'][fold]}: t-SNE of penultimate features "
            f"({rows['active_dims'].iloc[0]}/128 active dims)")


def _draw_tsne_matplotlib(emb, rows, title, contours=True, ellipses=True, mark_errors=True, ax=None):
    """visual.py's _draw_tsne_matplotlib, with the run's three classes."""
    show = ax is None
    if show:
        fig, ax = plt.subplots(figsize=(8, 7))
    for cls, colour in TSNE_COLOURS.items():
        sel = (rows['true'] == cls).to_numpy()
        if not sel.any():
            continue
        ax.scatter(*emb[sel].T, s=6, alpha=0.5, color=colour, label=f'{TSNE_SET} {cls} (n={sel.sum()})')
        for line in (_kde_lines(emb[sel]) if contours else []):
            ax.plot(*line.T, color=colour, lw=1.0, alpha=0.8)
        if ellipses:
            ax.plot(*_ellipse(emb[sel]).T, color=colour, lw=1.8, ls='--')
    if mark_errors:
        wrong = (~rows['correct']).to_numpy()
        ax.scatter(*emb[wrong].T, s=40, facecolors='none', edgecolors='k', linewidths=1,
                   label=f'misclassified (n={wrong.sum()})')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(fontsize=8, markerscale=1.5, loc='best')
    ax.set_title(title, fontsize=10)
    if show:
        plt.tight_layout()
    return ax.figure


def _probs_text(row, sep='  '):
    return sep.join(f"P({c}) = {row[f'P({c})']:.3f}" for c in sv._classes(row))


def _hover_text(rows):
    return np.array([f"<b>{TSNE_SET} {r['true']}</b><br>patient: {r['patient']}<br>row (in npz): {r['row']}"
                     f"<br>quality: {r['quality']}<br>pred: {r['predicted']}  {_probs_text(r)}"
                     for _, r in rows.iterrows()])


def plot_window(run, fold, i, gradcam=False, target='pred', alpha=0.5):
    """ECG and spectrogram of window i (index of windows_table) as the model saw it, optionally with Grad-CAM
    (target: 'pred', 'true' or a class). visual.py's plot_tsne_window: green title = correct, red = misclassified.
    Called when a point of the interactive t-SNE is clicked."""
    rows = choose_windows(run, fold, windows=[i])
    row = rows.iloc[0]
    if gradcam:
        rows, maps = gradcam_windows(run, fold, rows, target)
        row = rows.iloc[0]
    else:
        xs, imgs = model_inputs(run, fold, rows)
        maps = {'x': xs, 'img': imgs}
    x, img = maps['x'][0], maps['img'][0]
    t = np.arange(len(x)) / FS
    ok = row['true'] == row['predicted']
    colour = 'tab:green' if ok else 'tab:red'
    title = (f"{TSNE_SET} | patient {row['patient']} | row {row['row']} | true {row['true']} → pred "
             f"{row['predicted']} ({_probs_text(row, ', ')}) {'✓' if ok else '✗'}")
    fig, (ax_ecg, ax_spec) = plt.subplots(1, 2, figsize=(15, 3), gridspec_kw={'width_ratios': [3, 1]},
                                          layout='constrained')
    pad = 0.05 * (x.max() - x.min())
    ylim = (x.min() - pad, x.max() + pad)
    if gradcam:
        title += f" | CAM for {row['cam for']}" + (' (map empty)' if row['empty time map'] else '')
        ax_ecg.imshow(maps['cam_t'][0][None, :], cmap=CAM_CMAP, vmin=0, vmax=1, alpha=alpha, aspect='auto',
                      extent=[0, t[-1], *ylim])
        ax_spec.imshow(img.mean(-1), cmap='gray', origin='lower', aspect='auto', extent=[0, t[-1], 0, F_MAX])
        ax_spec.imshow(maps['cam_f'][0], cmap=CAM_CMAP, vmin=0, vmax=1, alpha=alpha * 0.8, origin='lower',
                       aspect='auto', extent=[0, t[-1], 0, F_MAX])
    else:
        ax_spec.imshow(img, origin='lower', aspect='auto', extent=[0, t[-1], 0, F_MAX])
    ax_ecg.plot(t, x, lw=0.7, color='k')
    ax_ecg.set_xlim(0, t[-1])
    ax_ecg.set_ylim(*ylim)
    ax_ecg.set_ylabel('z-score')
    ax_ecg.set_xlabel('time (s)')
    ax_ecg.set_title(title, color=colour, fontsize=9, loc='left')
    for spine in ax_ecg.spines.values():
        spine.set_edgecolor(colour)
    ax_spec.set_ylabel('Hz')
    ax_spec.set_xlabel('time (s)')
    plt.show()


def _draw_tsne_plotly(emb, rows, title, run, fold, contours=True, ellipses=True, mark_errors=True):
    """visual.py's _draw_tsne_plotly: hover a point for its patient, row and probabilities; click legend entries to
    hide a group (its contours and ellipse go with it); click a point to show its ECG and spectrogram below the
    plot, with optional Grad-CAM (needs a notebook with ipywidgets and anywidget)."""
    import ipywidgets as w
    import plotly.graph_objects as go
    from IPython.display import display
    from matplotlib.colors import to_hex
    hover = _hover_text(rows)
    traces, rows_of = [], []                      # rows_of[k] = windows behind trace k (None for lines)
    for cls, colour in TSNE_COLOURS.items():
        sel = (rows['true'] == cls).to_numpy()
        if not sel.any():
            continue
        colour = to_hex(colour)
        name = f'{TSNE_SET} {cls} (n={sel.sum()})'
        traces.append(go.Scattergl(x=emb[sel, 0], y=emb[sel, 1], mode='markers', name=name, legendgroup=name,
                                   marker=dict(size=5, color=colour, opacity=0.6),
                                   hovertext=hover[sel], hoverinfo='text'))
        rows_of.append(rows.index[sel])
        lines = _kde_lines(emb[sel]) if contours else []
        outline = _ellipse(emb[sel]) if ellipses else None
        for line, dash in [(l, 'solid') for l in lines] + ([(outline, 'dash')] if outline is not None else []):
            traces.append(go.Scatter(x=line[:, 0], y=line[:, 1], mode='lines', legendgroup=name, showlegend=False,
                                     line=dict(color=colour, width=1.8 if dash == 'dash' else 1, dash=dash),
                                     hoverinfo='skip'))
            rows_of.append(None)
    if mark_errors:
        wrong = (~rows['correct']).to_numpy()
        traces.append(go.Scattergl(x=emb[wrong, 0], y=emb[wrong, 1], mode='markers',
                                   name=f'misclassified (n={wrong.sum()})',
                                   marker=dict(size=11, symbol='circle-open', color='black', line=dict(width=1.5)),
                                   hovertext=hover[wrong], hoverinfo='text'))
        rows_of.append(rows.index[wrong])
    layout = dict(title=dict(text=title, font=dict(size=13)), width=850, height=720, template='plotly_white',
                  legend=dict(font=dict(size=10)), hoverlabel=dict(font_size=11))
    axes = dict(showticklabels=False, showgrid=False, zeroline=False)

    fig = go.FigureWidget(traces, layout)
    fig.update_xaxes(**axes)
    fig.update_yaxes(**axes, scaleanchor='x')
    gradcam = w.Checkbox(value=False, description='Grad-CAM', indent=False)
    target = w.Dropdown(options=[('explain prediction', 'pred'), ('explain true class', 'true')]
                        + [(f'explain {c}', c) for c in RUNS[run]['classes']],
                        value='pred', layout=w.Layout(width='190px'))
    status = w.HTML('<i>Click a point (e.g. a ringed misclassified one) to show its ECG and spectrogram.</i>')
    out = w.Output()
    state = {'row': None}

    def show(i):
        state['row'] = i
        with out:
            out.clear_output(wait=True)
            try:
                plot_window(run, fold, i, gradcam.value, target.value)
            except Exception as e:                      # keep the widget alive if one window fails
                print(f'Could not show window {i}: {type(e).__name__}: {e}')

    def on_click(trace, points, _):
        if not points.point_inds:                       # the callback fires for every trace; skip the others
            return
        idx = rows_of[fig.data.index(trace)]
        if idx is None:
            return
        i = idx[points.point_inds[0]]
        if i != state['row']:
            show(i)

    for trace, idx in zip(fig.data, rows_of):
        if idx is not None:
            trace.on_click(on_click)

    def redraw(_):
        if state['row'] is not None:
            show(state['row'])
    gradcam.observe(redraw, names='value')
    target.observe(redraw, names='value')

    panel = w.VBox([fig, w.HBox([gradcam, target]), status, out])
    panel.show_row = show                               # also callable by hand: panel.show_row(window index)
    display(panel)
    return panel


def plot_tsne(run, fold, n_per_class=500, seed=0, perplexity=30, contours=True, ellipses=True, mark_errors=True,
              interactive=False, save=False, show=True, ax=None):
    """t-SNE of one fold's penultimate features in the style of visual.ipynb (MGCNet v2 Figure 7): coloured by
    true class, KDE contours (densest 50% / 90%), 2-sigma ellipses (dashed), misclassified windows ringed.
    interactive: plotly with hover and click-to-view (see _draw_tsne_plotly); otherwise matplotlib.
    save: also write the matplotlib figure to figures/<run>/tsne_fold<k>.png. ax: matplotlib axes to draw into.
    Returns (embedding, rows, separation) (+ path when saved); separation = silhouettes in the 128-d space."""
    emb, rows, sep = tsne(run, fold, n_per_class, seed, perplexity)
    title = _tsne_title(run, fold, rows)
    path = None
    if save or (not interactive and ax is None):
        fig = _draw_tsne_matplotlib(emb, rows, title, contours, ellipses, mark_errors)
        path = _save(fig, run, f'tsne_fold{fold}.png') if save else None
        plt.show() if (show and not interactive) else plt.close(fig)
    if ax is not None:
        _draw_tsne_matplotlib(emb, rows, title, contours, ellipses, mark_errors, ax=ax)
    if interactive and show:
        _draw_tsne_plotly(emb, rows, title, run, fold, contours, ellipses, mark_errors)
    return (emb, rows, sep, path) if save else (emb, rows, sep)


def plot_tsne_folds(run, n_per_class=500, seed=0, perplexity=30, save=False, show=True, **kw):
    """plot_tsne (matplotlib) for every fold of the run, 2 x 2 for four folds. Returns the silhouettes per fold
    (+ path when saved)."""
    folds = list(RUNS[run]['folds'])
    cols = 2 if len(folds) == 4 else min(len(folds), 3)
    nrows = -(-len(folds) // cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(8 * cols, 7 * nrows), squeeze=False)
    seps = {}
    for ax, fold in zip(axes.flat, folds):
        emb, rows, sep = tsne(run, fold, n_per_class, seed, perplexity)
        _draw_tsne_matplotlib(emb, rows, _tsne_title(run, fold, rows), ax=ax, **kw)
        seps[fold] = sep.set_index('classes')['silhouette']
    for ax in list(axes.flat)[len(folds):]:
        ax.axis('off')
    plt.tight_layout()
    seps = pd.DataFrame(seps)
    path = _save(fig, run, 'tsne_folds.png') if save else None
    plt.show() if show else plt.close(fig)
    return (seps, path) if save else seps
