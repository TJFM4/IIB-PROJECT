"""Copy the ECG of test windows from the Modal Volume into windows/ here, for segment_viewer.py and for tests on the
Mac (test.py --local reads its windows from here):

    ~/venvs/iib/bin/python understanding/fetch_windows.py --run "run 3 - no changes"
    ~/venvs/iib/bin/python understanding/fetch_windows.py --config configs/bgm_icentia2_fold1.yaml

--run takes the (patient, row) of every window in the run's test_predictions.csv files (copied by results_viewer
first); --config takes the windows the config's test split draws (the same draw as IcentiaDataset, from a local copy
of the index). Windows already in windows/ are skipped (folds that share a test set need one fetch); the rest are
read on Modal: from
each patient's npz on the Volume only the rows needed, seeking to their bytes as data/dataset.py's npz_rows does, in
parallel CPU containers. 60,000 windows take a few minutes and cents of CPU, about 300 MB here. This is an ordinary
`app.run`: keep the laptop awake until it ends (if it is cancelled, run it again; it starts over).

windows/ (git-ignored), sorted by (patient, row):
  signals.npy   float16 (n, 2500)   the filtered ECG as stored in the npz, before the test transform's z-score
  meta.npz      patient int32, row int32, label int8 (0 N, 1 AFIB, 2 AFL), seg_idx int16, start_sample int64
"""
import argparse
import os
import struct
import sys
import zipfile

import modal
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LABELS = ('N', 'AFIB', 'AFL')

app = modal.App('icentia-windows')
vol = modal.Volume.from_name('icentia')
image = modal.Image.debian_slim(python_version='3.13').uv_pip_install('numpy==2.5.5')


def npz_rows(path, key, rows):
    """data/dataset.py's npz_rows (copied: that module needs torch): rows of an uncompressed npz member, reading only
    their bytes."""
    with zipfile.ZipFile(path) as z:
        info = z.getinfo(key + '.npy')
    if info.compress_type != zipfile.ZIP_STORED:
        with np.load(path) as d:
            return d[key][rows]
    with open(path, 'rb', buffering=0) as f:
        f.seek(info.header_offset)
        header = f.read(30)
        name_len, extra_len = struct.unpack('<HH', header[26:30])
        f.seek(info.header_offset + 30 + name_len + extra_len)
        version = np.lib.format.read_magic(f)
        read_header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = read_header(f)
        if fortran:
            raise ValueError(f'{path}: Fortran-ordered {key} not supported')
        offset = f.tell()
        row_bytes = int(np.prod(shape[1:])) * dtype.itemsize
        out = np.empty((len(rows),) + tuple(shape[1:]), dtype=dtype)
        for i, r in enumerate(rows):
            f.seek(offset + int(r) * row_bytes)
            out[i] = np.frombuffer(f.read(row_bytes), dtype=dtype).reshape(shape[1:])
    return out


@app.function(image=image, volumes={'/vol': vol}, cpu=2.0, memory=4096, timeout=3600)
def read_patients(jobs):
    """[(patient, rows)] -> [(patient, rows, signals float16 (k, 2500), label, seg_idx, start_sample)]."""
    from concurrent.futures import ThreadPoolExecutor
    lab_id = {c: i for i, c in enumerate(LABELS)}

    def one(job):
        pid, rows = job
        rows = np.asarray(rows)
        path = f'/vol/npz_3class/p{pid:05d}.npz'
        sig = npz_rows(path, 'segments', rows)[:, :, 0].astype(np.float16)
        with np.load(path) as d:                  # small members, read whole
            label = np.array([lab_id[x] for x in d['labels'][rows].tolist()], dtype=np.int8)
            seg_idx, start = d['seg_idx'][rows], d['start_sample'][rows]
        return pid, rows, sig, label, seg_idx, start

    with ThreadPoolExecutor(32) as pool:          # reads from the network volume mostly wait
        return list(pool.map(one, jobs))


def need_for_config(config_path):
    """The (patient, row, label) of the windows a config's test split draws that are not in windows/ yet."""
    import pandas as pd
    import yaml
    parent = os.path.dirname(HERE)
    sys.path[:0] = [HERE, parent]
    import local_mirror
    import segment_viewer as sv
    from data.dataset import IcentiaDataset
    with open(config_path if os.path.isabs(config_path) else os.path.join(parent, config_path)) as f:
        d = yaml.safe_load(f)['dataset']['test']
    ds = IcentiaDataset(split_dir=os.path.join(parent, d['split_dir']), data_dir='',
                        index_path=local_mirror.ensure(d['index_path']), split=d['split'], fold=d['fold'],
                        per_class=d.get('per_class'), max_per_patient=d.get('max_per_patient'),
                        drop_unacceptable=d.get('drop_unacceptable', True), sample_seed=d.get('sample_seed', 0),
                        classes=d.get('classes'), load_windows=False)
    return sv.not_in_store(pd.DataFrame({'patient': ds.patient.astype(int), 'row': ds.row, 'label': ds.label_id}))


def main(run=None, config=None, patients_per_container=100):
    sys.path.insert(0, HERE)
    import segment_viewer as sv
    need = sv.missing_windows(run) if run else need_for_config(config)     # patient (int), row, label
    if need.empty:
        print(f'All test windows of {run or config} are already in {sv.WINDOW_DIR}.')
        return
    jobs = [(int(p), g['row'].sort_values().tolist()) for p, g in need.groupby('patient')]
    chunks = [jobs[i:i + patients_per_container] for i in range(0, len(jobs), patients_per_container)]
    print(f'Reading {len(need):,} windows of {len(jobs):,} patients on Modal ({len(chunks)} containers)...')
    with modal.enable_output(), app.run():
        parts = [r for chunk in read_patients.map(chunks) for r in chunk]
    cols = list(zip(*parts))
    got = {'patient': np.concatenate([np.full(len(r), p, dtype=np.int32) for p, r in zip(cols[0], cols[1])]),
           'row': np.concatenate(cols[1]).astype(np.int32), 'signals': np.concatenate(cols[2]),
           'label': np.concatenate(cols[3]), 'seg_idx': np.concatenate(cols[4]).astype(np.int16),
           'start_sample': np.concatenate(cols[5]).astype(np.int64)}
    expected = need.set_index(['patient', 'row'])['label'].loc[list(zip(got['patient'], got['row']))].to_numpy()
    if not np.array_equal(expected, got['label']):
        bad = int((expected != got['label']).sum())
        raise ValueError(f'{bad} windows have a different label in the npz than expected (test_predictions.csv or '
                         'the index): the index or the npz changed. Nothing was saved.')
    n = sv.add_windows(**got)
    print(f'Saved {len(need):,} windows; windows/ now holds {n:,}.')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Copy the ECG of test windows from the Volume (see the docstring).')
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument('--run', help='a run name from RUNS in results_viewer.py')
    which.add_argument('--config', help='a config (path from icentia_investigation): its test split')
    a = ap.parse_args()
    main(a.run, a.config)
