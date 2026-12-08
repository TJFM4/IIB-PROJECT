"""Pass 1: count the 10 s windows of each rhythm class in Icentia11k, from the annotation files alone.

For every patient segment the rhythm annotations become one label per sample, and the non-overlapping 10 s windows
lying entirely inside one rhythm are counted per class (N, AFIB, AFL), as convert_npz.py will cut them. Only .atr
(and .hea for the length) are read, so this needs no signal files and runs quickly on all 11k patients.

Output CSV, one row per patient segment: patient, segment, n_samples, N, AFIB, AFL.

--root is the extracted Icentia11k folder or the PhysioNet zip (read in place, see icentia_io.py).

Rows are appended to <out>.partial as patients finish, so an interrupted run (e.g. the USB drive dropping out)
resumes where it stopped when re-run with the same command. Patients that still fail after the read retries are
listed at the end; <out> is written only once every patient is done.

Usage:
  ~/venvs/iib/bin/python icentia_investigation/count_windows.py --root <Icentia11k folder or .zip> --out counts.csv
"""
import argparse
import os
from multiprocessing import Pool

import pandas as pd
from tqdm import tqdm

from icentia_io import (CLASSES, build_rhythm_labels, get_segments, list_patients, patient_dir, read_annotation,
                        segment_index, signal_length, window_starts)

COLUMNS = ['patient', 'segment', 'n_samples', *CLASSES]


def count_patient(job):
    """(patient, rows, error): rows of window counts per segment, or the error if the patient could not be read."""
    pid, source = job
    rows = []
    try:
        with patient_dir(source, ('hea', 'atr')) as folder:
            for base in get_segments(folder):
                ann = read_annotation(base)
                n = signal_length(base, ann)
                starts = window_starts(build_rhythm_labels(ann, n))
                rows.append([pid, segment_index(base), n, *(len(starts[c]) for c in CLASSES)])
    except Exception as e:
        return pid, None, repr(e)
    return pid, rows, None


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True, help='Icentia11k folder containing p00/, p01/, ..., or the .zip')
    parser.add_argument('--out', required=True, help='CSV of window counts per patient segment')
    parser.add_argument('--workers', type=int, default=max(1, os.cpu_count() - 1))
    args = parser.parse_args()

    patients = list_patients(args.root)
    partial = args.out + '.partial'
    done = set()
    if os.path.exists(partial):
        done = set(pd.read_csv(partial, dtype={'patient': str}, usecols=['patient'])['patient'])
    todo = [job for job in patients if job[0] not in done]
    print(f'Patients found: {len(patients)}; already counted: {len(done)}; to count: {len(todo)}')

    failed = {}
    with open(partial, 'a') as f, Pool(args.workers) as pool:
        if not done:
            f.write(','.join(COLUMNS) + '\n')
        for pid, rows, error in tqdm(pool.imap_unordered(count_patient, todo, chunksize=4), total=len(todo),
                                     mininterval=30):
            if error:
                failed[pid] = error
                continue
            f.writelines(','.join(map(str, r)) + '\n' for r in rows)
            f.flush()

    if failed:
        print(f'{len(failed)} patients failed (re-run the same command to retry them): '
              + '; '.join(f'{p}: {e}' for p, e in sorted(failed.items())[:10]))
        raise SystemExit(1)

    df = pd.read_csv(partial, dtype={'patient': str})
    df = df.sort_values(['patient', 'segment']).reset_index(drop=True)
    df.to_csv(args.out, index=False)
    os.remove(partial)

    per_patient = df.groupby('patient')[list(CLASSES)].sum()
    total = per_patient.sum()
    print(f'Patients: {len(per_patient)}. Segments: {len(df)}. Windows: '
          + ', '.join(f'{c} {total[c]:,} ({total[c] / total.sum():.2%})' for c in CLASSES))
    print('Patients with any window: ' + ', '.join(f'{c} {(per_patient[c] > 0).sum()}' for c in CLASSES))
    print(f'Saved {args.out}')
