"""Pass 2: cut the selected 10 s windows of Icentia11k into one .npz per patient (three classes: N, AFIB, AFL).

Selection (from the counts CSV of count_windows.py, decided here before any signal is read):
  - AFIB and AFL: every window, or at most --cap_af / --cap_afl per patient so that a few patients do not dominate.
  - N: --n_ratio x the number of AFIB windows selected, spread evenly over patients with at most --cap_n per patient.
    A fraction --n_from_arrhythmia of it comes from the sinus-rhythm stretches of patients with AFIB or AFL, the
    rest from patients without (otherwise N vs AF could partly be learnt as 'which patient'). A shortfall in one
    group is taken from the other.
  The balanced three-class sets are not made here: they are sampled from this pool when the splits are made.

Windows: non-overlapping 10 s grid from the start of each ~70 min segment, entirely inside one rhythm (as in
count_windows.py), cut from the segment after nk.ecg_clean on the whole segment (as trials/preprocess/segment_icentia.py).
No quality check removes windows: the zhao2018 grade is saved for each window instead, so results can be reported
with and without it.

Per patient pXXXXX.npz:
  segments      float32 (n, 2500, 1)   filtered ECG
  labels        <U4     (n,)           'N', 'AFIB' or 'AFL'
  seg_idx       int16   (n,)           segment number (pXXXXX_sYY)
  start_sample  int64   (n,)           window start within the segment
  quality       <U17    (n,)           zhao2018 grade: 'Excellent', 'Barely acceptable', 'Unacceptable' or 'Failed'
  n_q_beats     int16   (n,)           beats annotated 'Q' (unclassified) in the window
  nk_version    str     ()             neurokit2 version that made the quality grades
In the output folder: selection.csv (quota per patient and class, and its group), selection.json (the settings and
the neurokit2 version), summary.json (windows written) and, if any, missing_segments.csv (segments with selected
windows but no signal file) and failed.csv (patients to retry). Re-running with the same settings skips patients
already written (each npz is written under a temporary name and renamed when complete); different settings need a
new --out. The neurokit2 version only changes the quality grades: 0.2.12 grades far more AF / AFL Unacceptable than
0.2.13, and 0.3.0 grades exactly as 0.2.13 (checked on 3,746 Icentia windows); ecg_clean is the same in all three.

--root: the extracted Icentia11k folder, the PhysioNet zip, or a URL (icentia_io.S3_URL, PhysioNet's public S3 copy).
On Modal, modal_convert.py runs the same functions with the S3 copy.

Usage:
  ~/venvs/iib/bin/python icentia_investigation/convert_npz.py --root <folder, .zip or URL> --counts counts.csv \
      --out <npz folder> [--n_ratio 1 --n_from_arrhythmia 0.5 --cap_n 50 --cap_af N --cap_afl N --seed 0]
"""
import argparse
import json
import os
import warnings
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import pandas as pd
import wfdb
from tqdm import tqdm

from icentia_io import (CLASSES, FS, WIN_SEC, build_rhythm_labels, fetch_signal, get_segments, list_patients,
                        patient_dir, prefetch_signals, read_annotation, segment_index, signal_length, window_starts)

WIN_LEN = FS * WIN_SEC
SETTINGS = ('n_ratio', 'n_from_arrhythmia', 'cap_n', 'cap_af', 'cap_afl', 'seed')


# ------------------------------------------------------------------------------------------------- selection
def spread(available, target, cap, rng):
    """Quota per patient summing to at most target, as even as possible over patients (in random order), never
    more than min(available, cap) for a patient. available: Series indexed by patient."""
    limit = available.clip(upper=cap) if cap else available.copy()
    quota = pd.Series(0, index=available.index, dtype=np.int64)
    order = rng.permutation(available.index.to_numpy())
    remaining = int(target)
    while remaining > 0:
        room = (limit - quota)[order]
        room = room[room > 0]
        if room.empty:
            break
        share = max(1, remaining // len(room))
        for pid, r in room.items():
            add = min(share, r, remaining)
            quota[pid] += add
            remaining -= add
            if remaining == 0:
                break
    return quota


def select(counts, n_ratio, n_from_arrhythmia, cap_n, cap_af, cap_afl, seed):
    """Quota table: one row per patient with quotas for N, AFIB, AFL and the patient's group."""
    rng = np.random.default_rng(seed)
    per = counts.groupby('patient')[list(CLASSES)].sum()
    arr = (per['AFIB'] > 0) | (per['AFL'] > 0)
    q = pd.DataFrame(0, index=per.index, columns=list(CLASSES), dtype=np.int64)
    q['AFIB'] = per['AFIB'].clip(upper=cap_af) if cap_af else per['AFIB']
    q['AFL'] = per['AFL'].clip(upper=cap_afl) if cap_afl else per['AFL']

    target = int(round(n_ratio * q['AFIB'].sum()))
    n_arr, n_other = per.loc[arr, 'N'], per.loc[~arr, 'N']
    q_arr = spread(n_arr, round(n_from_arrhythmia * target), cap_n, rng)
    q_other = spread(n_other, target - q_arr.sum(), cap_n, rng)  # a shortfall in the arrhythmia group moves here
    short = target - q_arr.sum() - q_other.sum()
    if short > 0:                                                  # and the other way round
        room = (n_arr.clip(upper=cap_n) if cap_n else n_arr) - q_arr
        q_arr += spread(room, short, 0, rng)
    q.loc[q_arr.index, 'N'] = q_arr
    q.loc[q_other.index, 'N'] = q_other
    if q['N'].sum() < target:
        print(f'Only {q["N"].sum():,} N windows available under the cap, of {target:,} wanted')

    q['group'] = np.where(arr, 'arrhythmia', 'n_only')
    q = q[(q[list(CLASSES)].sum(axis=1) > 0)]
    return q


def prepare(out, counts, settings, nk_version):
    """Check / write selection.json, make and save the quota table; return it. One folder never mixes settings or
    neurokit2 versions."""
    os.makedirs(out, exist_ok=True)
    settings = {k: settings[k] for k in SETTINGS} | {'neurokit2': nk_version}
    path = os.path.join(out, 'selection.json')
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        if old != settings:
            raise SystemExit(f'{out} was made with different settings ({old}); use a new --out')
    with open(path, 'w') as f:
        json.dump(settings, f, indent=2)
    quota = select(counts, **{k: settings[k] for k in SETTINGS})
    quota.to_csv(os.path.join(out, 'selection.csv'), index_label='patient')
    print(f'Selected from {len(quota)} patients: ' + ', '.join(f'{c} {quota[c].sum():,} '
          f'({(quota[c] > 0).sum()} patients)' for c in CLASSES)
          + f'. N from arrhythmia patients: {quota.loc[quota.group == "arrhythmia", "N"].sum():,}')
    return quota


def make_jobs(quota, sources, out, seed):
    """One job per selected patient, largest first (so a long AF / AFL patient does not start last)."""
    absent = [pid for pid in quota.index if pid not in sources]
    if absent:
        print(f'{len(absent)} selected patients are not in the data and are skipped: {absent[:10]}...')
    order = quota.drop(index=absent)[list(CLASSES)].sum(axis=1).sort_values(ascending=False).index
    return [(pid, sources[pid], {c: int(quota.loc[pid, c]) for c in CLASSES}, out, seed) for pid in order]


def segments_by_patient(counts):
    """{patient: [segment names]} from counts.csv, for a URL source (which cannot be listed)."""
    return {pid: [f'{pid}_s{s:02d}' for s in g] for pid, g in counts.groupby('patient')['segment']}


# ------------------------------------------------------------------------------------------------- extraction
def quality_grade(window):
    """zhao2018 grade of a filtered window (lead 0), as in the segment_*.py scripts; 'Failed' if it cannot run.
    The R peaks are found as nk.ecg_process finds them (ecg_clean, then ecg_peaks with correct_artifacts=True),
    without the rest of ecg_process: identical grades, ~9x faster."""
    import neurokit2 as nk
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            _, info = nk.ecg_peaks(nk.ecg_clean(window[:, 0], sampling_rate=FS), sampling_rate=FS,
                                   correct_artifacts=True)
            return nk.ecg_quality(window[:, 0], rpeaks=info['ECG_R_Peaks'], sampling_rate=FS, method='zhao2018')
    except Exception:
        return 'Failed'


def safe_process_patient(job):
    """process_patient, returning the error instead of stopping the whole run (the patient is retried on re-run)."""
    try:
        return process_patient(job)
    except Exception as e:
        return job[0], {'error': repr(e)}


def process_patient(job):
    """Pick the patient's windows for its quotas, read only the segments holding them, and save the npz."""
    import neurokit2 as nk
    pid, source, quota, out_dir, seed = job
    out_path = os.path.join(out_dir, pid + '.npz')
    if os.path.exists(out_path):
        return pid, None
    rng = np.random.default_rng([seed, int(pid[1:])])

    X, y, seg, start, qual, nq, missing = [], [], [], [], [], [], []
    with patient_dir(source, ('hea', 'atr')) as folder:
        # candidate windows per class across all segments: (segment base path, start)
        cands, beats = {c: [] for c in CLASSES}, {}
        for base in get_segments(folder):
            ann = read_annotation(base)
            starts = window_starts(build_rhythm_labels(ann, signal_length(base, ann)))
            for c in CLASSES:
                cands[c] += [(base, int(s)) for s in starts[c]]
            beats[base] = np.asarray(ann.sample)[np.asarray(ann.symbol) == 'Q']

        by_segment = defaultdict(list)                            # segment -> [(start, class)]
        for c in CLASSES:
            k = min(int(quota[c]), len(cands[c]))
            idx = np.sort(rng.choice(len(cands[c]), k, replace=False)) if k < len(cands[c]) else np.arange(k)
            for i in idx:
                base, s = cands[c][i]
                by_segment[base].append((s, c))
        bases = sorted(by_segment, key=segment_index)
        prefetch_signals(source, bases)

        for base in bases:                                        # segments in order, each read once
            tmp_dat = None
            try:
                tmp_dat = fetch_signal(source, base)
                raw = wfdb.rdrecord(base).p_signal
            except FileNotFoundError:
                missing.append(os.path.basename(base))
                continue
            finally:
                if tmp_dat and os.path.exists(tmp_dat):
                    os.remove(tmp_dat)
            sig = np.zeros_like(raw)
            for i in range(raw.shape[1]):
                sig[:, i] = nk.ecg_clean(raw[:, i], sampling_rate=FS)
            q_beats = beats[base]
            for s, c in sorted(by_segment[base]):
                w = sig[s:s + WIN_LEN].astype(np.float32)
                X.append(w)
                y.append(c)
                seg.append(segment_index(base))
                start.append(s)
                qual.append(quality_grade(w))
                nq.append(int(((q_beats >= s) & (q_beats < s + WIN_LEN)).sum()))

    if not X:
        return pid, {'missing_segments': missing}
    labels = np.array(y, dtype='<U4')
    tmp_path = os.path.join(out_dir, pid + '.tmp.npz')            # renamed when complete, so a crash mid-write
    np.savez(tmp_path, segments=np.stack(X), labels=labels,       # never leaves a file that looks done
             seg_idx=np.array(seg, dtype=np.int16), start_sample=np.array(start, dtype=np.int64),
             quality=np.array(qual, dtype='<U17'), n_q_beats=np.array(nq, dtype=np.int16),
             nk_version=np.array(nk.__version__))
    os.replace(tmp_path, out_path)
    return pid, {'counts': {c: int((labels == c).sum()) for c in CLASSES},
                 'unacceptable': int((np.array(qual) == 'Unacceptable').sum()), 'missing_segments': missing}


def summarise(results, out):
    """Print and save what a run wrote: summary.json, missing_segments.csv, failed.csv. Returns the failures."""
    done, skipped, missing, unacceptable, failed = {c: 0 for c in CLASSES}, 0, {}, 0, {}
    for pid, res in results:
        if res is None:
            skipped += 1
        elif 'error' in res:
            failed[pid] = res['error']
        else:
            for c, n in res.get('counts', {}).items():
                done[c] += n
            unacceptable += res.get('unacceptable', 0)
            if res['missing_segments']:
                missing[pid] = res['missing_segments']
    print(f'Already done (skipped): {skipped}')
    print('Windows written this run: ' + ', '.join(f'{c} {n:,}' for c, n in done.items())
          + f'; zhao2018 Unacceptable: {unacceptable:,} (kept, flagged in quality)')
    with open(os.path.join(out, 'summary.json'), 'a') as f:
        f.write(json.dumps({'written': done, 'unacceptable': unacceptable, 'skipped': skipped,
                            'failed': len(failed), 'patients_with_missing_segments': len(missing)}) + '\n')
    if missing:
        path = os.path.join(out, 'missing_segments.csv')
        new = pd.DataFrame([(p, s) for p, segs in sorted(missing.items()) for s in segs],
                           columns=['patient', 'segment'])
        if os.path.exists(path):  # keep the segments found missing by earlier (interrupted) runs
            new = pd.concat([pd.read_csv(path, dtype=str), new]).drop_duplicates()
        new.sort_values(['patient', 'segment']).to_csv(path, index=False)
        print(f'{sum(map(len, missing.values()))} segments in {len(missing)} patients had selected windows but no '
              f'signal file (.dat/.hea); their windows were skipped. List: {path}')
    if failed:
        pd.DataFrame(sorted(failed.items()), columns=['patient', 'error']).to_csv(
            os.path.join(out, 'failed.csv'), index=False)
        print(f'{len(failed)} patients failed (re-run the same command to retry them): '
              + '; '.join(f'{p}: {e}' for p, e in sorted(failed.items())[:10]))
    return failed


# ------------------------------------------------------------------------------------------------- main
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True, help='Icentia11k folder (p00/, p01/, ...), the .zip, or a URL')
    parser.add_argument('--counts', required=True, help='CSV from count_windows.py')
    parser.add_argument('--out', required=True, help='Folder for the per-patient .npz files')
    parser.add_argument('--n_ratio', type=float, default=1.0, help='N windows = n_ratio x AFIB windows selected')
    parser.add_argument('--n_from_arrhythmia', type=float, default=0.5,
                        help='Fraction of the N windows taken from patients with AFIB or AFL')
    parser.add_argument('--cap_n', type=int, default=50, help='Max N windows per patient (0: no cap)')
    parser.add_argument('--cap_af', type=int, default=0, help='Max AFIB windows per patient (0: no cap)')
    parser.add_argument('--cap_afl', type=int, default=0, help='Max AFL windows per patient (0: no cap)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--workers', type=int, default=max(1, os.cpu_count() - 1))
    args = parser.parse_args()

    import neurokit2 as nk
    counts = pd.read_csv(args.counts, dtype={'patient': str})
    quota = prepare(args.out, counts, vars(args), nk.__version__)
    sources = dict(list_patients(args.root, segments_by_patient(counts)))
    jobs = make_jobs(quota, sources, args.out, args.seed)
    with Pool(args.workers) as pool:
        results = list(tqdm(pool.imap_unordered(safe_process_patient, jobs), total=len(jobs), mininterval=30))
    if summarise(results, args.out):
        raise SystemExit(1)
