"""Patient-level train / val / test folds for the three-class task: BGM_GitHub/preprocess/split_dataset.py (the
author's split with a held-out test set) with three classes.

As the author's script:
  1. 20% of patients go to a test set shared by all folds, stratified by KMeans clusters of the patients' label
     counts, with seeds tried from 0 until the class shares of the test set and of the rest are within --tol of the
     overall shares.
  2. The other 80% are split into --n_splits (4) folds with StratifiedKFold, stratified by the patient's class mix,
     with seeds tried from 0 until every fold's train and val class shares are within --tol of the overall shares.
Changes for three classes: the counts are (N, AFIB, AFL) and both the AFIB and the AFL shares are checked (the
author checked the AFIB share). The patient's class mix is binned per class as the author binned the AFIB ratio
(< 0.3, < 0.7, >= 0.7). If no seed among --max_seeds meets --tol, the seed with the smallest largest deviation is
used and reported (the author's loop would run on).

Input: label_counts.json from build_index.py (counts after the quality filter). Output: fold_1.json ... fold_4.json
with 'train', 'val' and 'test' patient lists, next to label_counts.json.

Usage:
  ~/venvs/iib/bin/python split_dataset.py --split_dir data_split/icentia_3class
"""
import argparse
import json
import os
import warnings

import numpy as np
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedKFold, train_test_split

CLASSES = ('N', 'AFIB', 'AFL')


def shares(patient_data, pids):
    """Share of each class among the windows of these patients."""
    tot = np.array([[patient_data[p][c] for c in CLASSES] for p in pids]).sum(axis=0)
    return tot / max(tot.sum(), 1)


def deviation(patient_data, overall, groups):
    """Largest deviation of the AFIB and AFL shares of any group from the overall shares."""
    return max(np.abs(shares(patient_data, g)[1:] - overall[1:]).max() for g in groups)


def print_split_stats(patient_data, pids, title):
    tot = np.array([[patient_data[p][c] for c in CLASSES] for p in pids]).sum(axis=0)
    with_c = [sum(1 for p in pids if patient_data[p][c] > 0) for c in CLASSES]
    s = tot / max(tot.sum(), 1)
    print(f'{title:<6} {len(pids):>6} patients (with N {with_c[0]:>5}, AFIB {with_c[1]:>4}, AFL {with_c[2]:>4}) | '
          + ' | '.join(f'{c}: {n:>9,} ({x:.1%})' for c, n, x in zip(CLASSES, tot, s)))


def test_split(patient_data, pids, overall, test_size, tol, max_seeds):
    """The author's create_stratified_test_split with a seed search: (train_val, test, seed, deviation)."""
    features = np.array([[patient_data[p][c] for c in CLASSES] for p in pids])
    best = None
    for seed in range(max_seeds):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                clusters = KMeans(n_clusters=min(5, len(pids) // 2), random_state=seed, n_init=10).fit_predict(features)
            tv, te = train_test_split(np.arange(len(pids)), test_size=test_size, stratify=clusters, random_state=seed)
        except ValueError:                       # a cluster too small to stratify: next seed, as the author's loop
            continue
        tv, te = [pids[i] for i in tv], [pids[i] for i in te]
        dev = deviation(patient_data, overall, [tv, te])
        if best is None or dev < best[3]:
            best = (tv, te, seed, dev)
        if dev < tol:
            break
    return best


def strata(patient_data, pids):
    """The author's AFIB-ratio bins (< 0.3, < 0.7, >= 0.7), for the AFIB and the AFL ratio of each patient."""
    def bin_(x):
        return 0 if x < 0.3 else 1 if x < 0.7 else 2
    out = []
    for p in pids:
        n = np.array([patient_data[p][c] for c in CLASSES], dtype=float)
        r = n / max(n.sum(), 1)
        out.append(3 * bin_(r[1]) + bin_(r[2]))
    return np.array(out)


def cv_split(patient_data, pids, test, overall, n_splits, tol, max_seeds):
    """The author's StratifiedKFold over the non-test patients with a seed search: (folds, seed, deviation)."""
    y = strata(patient_data, pids)
    best = None
    for seed in range(max_seeds):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')      # a stratum smaller than n_splits only gives a warning
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            folds = [([pids[i] for i in tr], [pids[i] for i in va]) for tr, va in skf.split(pids, y)]
        dev = max(deviation(patient_data, overall, [tr, va, test]) for tr, va in folds)
        if best is None or dev < best[2]:
            best = (folds, seed, dev)
        if dev < tol:
            break
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split_dir', required=True, help='Folder with label_counts.json; fold JSONs written here')
    parser.add_argument('--n_splits', type=int, default=4, help='Cross-validation folds (author: 4)')
    parser.add_argument('--test_size', type=float, default=0.2, help='Share of patients in the test set (author: 0.2)')
    parser.add_argument('--tol', type=float, default=0.01, help='Allowed deviation of class shares (author: 0.01)')
    parser.add_argument('--max_seeds', type=int, default=500)
    args = parser.parse_args()

    with open(os.path.join(args.split_dir, 'label_counts.json')) as f:
        patient_data = json.load(f)
    pids = sorted(p for p, d in patient_data.items() if sum(d.values()) > 0)
    overall = shares(patient_data, pids)
    print(f'{len(pids)} patients with windows after the quality filter')
    print_split_stats(patient_data, pids, 'All')

    train_val, test, seed, dev = test_split(patient_data, pids, overall, args.test_size, args.tol, args.max_seeds)
    print(f'Test split: seed {seed}, largest AFIB / AFL share deviation {dev:.2%}'
          + ('' if dev < args.tol else f' (no seed below {args.tol:.0%} in {args.max_seeds}; best used)'))
    print_split_stats(patient_data, train_val, 'TrVal')
    print_split_stats(patient_data, test, 'Test')

    folds, seed, dev = cv_split(patient_data, train_val, test, overall, args.n_splits, args.tol, args.max_seeds)
    print(f'Folds: seed {seed}, largest AFIB / AFL share deviation {dev:.2%}'
          + ('' if dev < args.tol else f' (no seed below {args.tol:.0%} in {args.max_seeds}; best used)'))
    for k, (tr, va) in enumerate(folds, 1):
        print(f'Fold {k}')
        print_split_stats(patient_data, tr, 'Train')
        print_split_stats(patient_data, va, 'Val')
        path = os.path.join(args.split_dir, f'fold_{k}.json')
        with open(path, 'w') as f:
            json.dump({'train': sorted(tr), 'val': sorted(va), 'test': sorted(test)}, f, indent=1)
        print(f'Saved {path}')


if __name__ == '__main__':
    main()
