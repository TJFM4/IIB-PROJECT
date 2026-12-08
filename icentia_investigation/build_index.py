"""Index of every window in the per-patient npz files, and the per-patient label counts used for the splits.

The npz files (convert_npz.py) keep every window with its zhao2018 grade. The author's preprocessing
(BGM_GitHub/preprocess/segment_*.py) drops windows graded 'Unacceptable' and windows whose grading fails; here that
filter is applied when the data is loaded (data/dataset.py), so the index keeps every window with its grade.

Outputs:
  index file (npz): one entry per window, in file order
    patient  int32  patient number (p00123 -> 123)
    row      int32  row of the window in pXXXXX.npz
    label    int8   0 = N, 1 = AFIB, 2 = AFL (LABELS)
    quality  int8   0 = Excellent, 1 = Barely acceptable, 2 = Unacceptable, 3 = Failed (QUALITY)
  label_counts.json: {patient: {'N': n, 'AFIB': n, 'AFL': n}} after dropping Unacceptable / Failed windows (as the
    author's stastic.py counts the saved segments), the input of split_dataset.py.

On Modal: `modal run modal_train.py::index` (reads the Volume). Locally, for a folder of npz files:
  ~/venvs/iib/bin/python build_index.py --npz_dir <folder> --index <index.npz> --counts <label_counts.json>
"""
import argparse
import json
import os

import numpy as np

LABELS = ('N', 'AFIB', 'AFL')                                       # class id = position
QUALITY = ('Excellent', 'Barely acceptable', 'Unacceptable', 'Failed')
KEEP_QUALITY = (0, 1)                                               # grades kept by the author's preprocessing


def patient_id(name):
    """'p00123.npz' or 'p00123' -> 123."""
    return int(os.path.basename(name).split('.')[0][1:])


def patient_name(pid):
    return f'p{int(pid):05d}'


def index_files(npz_dir, names):
    """Index arrays (patient, row, label, quality) for these npz files."""
    lab_id = {c: i for i, c in enumerate(LABELS)}
    q_id = {q: i for i, q in enumerate(QUALITY)}
    parts = {k: [] for k in ('patient', 'row', 'label', 'quality')}
    for name in names:
        with np.load(os.path.join(npz_dir, name)) as d:         # reads only the members asked for
            labels, quality = d['labels'], d['quality']
        n = len(labels)
        parts['patient'].append(np.full(n, patient_id(name), dtype=np.int32))
        parts['row'].append(np.arange(n, dtype=np.int32))
        parts['label'].append(np.array([lab_id[x] for x in labels.tolist()], dtype=np.int8))
        parts['quality'].append(np.array([q_id[x] for x in quality.tolist()], dtype=np.int8))
    return {k: np.concatenate(v) if v else np.zeros(0, dtype=np.int32) for k, v in parts.items()}


def label_counts(index):
    """{patient name: {'N', 'AFIB', 'AFL'}} counting only the windows the author's quality filter keeps."""
    keep = np.isin(index['quality'], KEEP_QUALITY)
    pids = np.unique(index['patient'])
    counts = np.zeros((len(pids), len(LABELS)), dtype=np.int64)
    np.add.at(counts, (np.searchsorted(pids, index['patient'][keep]), index['label'][keep]), 1)
    return {patient_name(p): {c: int(n) for c, n in zip(LABELS, row)} for p, row in zip(pids, counts)}


def save(index, index_path, counts, counts_path):
    np.savez(index_path, **index)
    with open(counts_path, 'w') as f:
        json.dump(counts, f, indent=1)


def summary(index):
    keep = np.isin(index['quality'], KEEP_QUALITY)
    lines = [f'{len(index["label"]):,} windows in {len(np.unique(index["patient"])):,} patients; '
             f'kept by the quality filter: {keep.sum():,}']
    for i, c in enumerate(LABELS):
        m = index['label'] == i
        lines.append(f'  {c:<4} {m.sum():>10,} windows, {(m & keep).sum():>10,} kept '
                     f'({(m & keep).sum() / max(m.sum(), 1):.1%}), '
                     f'{len(np.unique(index["patient"][m & keep])):,} patients')
    return '\n'.join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--npz_dir', required=True)
    parser.add_argument('--index', required=True, help='Output index .npz')
    parser.add_argument('--counts', required=True, help='Output label_counts.json')
    args = parser.parse_args()
    names = sorted(f for f in os.listdir(args.npz_dir) if f.startswith('p') and f.endswith('.npz')
                   and not f.endswith('.tmp.npz'))
    index = index_files(args.npz_dir, names)
    save(index, args.index, label_counts(index), args.counts)
    print(summary(index))
