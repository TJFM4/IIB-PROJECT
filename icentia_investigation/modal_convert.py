"""Run convert_npz.py on Modal: one container per patient, reading PhysioNet's public S3 copy of Icentia11k and
writing the per-patient .npz files to the Modal Volume 'icentia' (under /<out>).

The selection, the window cutting and the outputs are those of convert_npz.py (same functions), with neurokit2 0.3.0
for the quality grades. counts.csv (from count_windows.py) is uploaded to the Volume first. An orchestrating function
inside Modal sends out the patients and writes summary.json / missing_segments.csv / failed.csv at the end, so with
--detach the run carries on if this laptop sleeps or disconnects. Re-running skips patients already written.

Usage (from icentia_investigation/):
  ~/venvs/iib/bin/modal run --detach modal_convert.py --cap-n 1000              # everything
  ~/venvs/iib/bin/modal run modal_convert.py --cap-n 1000 --pilot 40            # 40 patients first, to time it
Results:
  ~/venvs/iib/bin/modal volume ls icentia /npz_3class
  ~/venvs/iib/bin/modal volume get icentia /npz_3class/summary.json .
"""
import os
import time
from pathlib import Path

import modal

HERE = Path(__file__).parent
app = modal.App('icentia-convert')
image = (modal.Image.debian_slim(python_version='3.13')
         .uv_pip_install('neurokit2==0.3.0', 'numpy==2.5.5', 'scipy==1.18.1', 'wfdb==6.1.0', 'pandas==3.1.2',
                         'tqdm')
         .add_local_file(HERE / 'icentia_io.py', '/root/icentia_io.py')
         .add_local_file(HERE / 'convert_npz.py', '/root/convert_npz.py'))
vol = modal.Volume.from_name('icentia', create_if_missing=True, version=2)
VOL = '/vol'


@app.function(image=image, volumes={VOL: vol}, cpu=1.0, memory=2048, timeout=3600, max_containers=100,
              retries=modal.Retries(max_retries=2, initial_delay=10.0))
def convert_one(pid, segments, quota, out, seed):
    """One patient: convert_npz.process_patient with the S3 copy as the source; the npz goes to the Volume."""
    import warnings
    warnings.simplefilter('ignore')
    from convert_npz import safe_process_patient
    from icentia_io import S3_URL
    t = time.time()
    result = safe_process_patient((pid, ('url', S3_URL, pid, segments), quota, f'{VOL}/{out}', seed))
    vol.commit()
    return result[0], result[1], time.time() - t


@app.function(image=image, volumes={VOL: vol}, cpu=1.0, memory=4096, timeout=24 * 3600)
def run_all(settings, out, pilot):
    """Select the windows, send out one convert_one call per patient not yet written, and summarise."""
    import neurokit2 as nk
    import numpy as np
    import pandas as pd
    from convert_npz import make_jobs, prepare, segments_by_patient, summarise
    out_dir = f'{VOL}/{out}'
    counts = pd.read_csv(f'{VOL}/counts.csv', dtype={'patient': str})
    quota = prepare(out_dir, counts, settings, nk.__version__)
    segments = segments_by_patient(counts)
    done = {f[:-4] for f in os.listdir(out_dir) if f.endswith('.npz') and not f.endswith('.tmp.npz')}
    jobs = [j for j in make_jobs(quota, {pid: pid for pid in quota.index}, out, settings['seed'])
            if j[0] not in done]
    if pilot:  # half from patients with AF / AFL, half without, at random
        rng = np.random.default_rng(0)
        groups = quota.loc[[j[0] for j in jobs], 'group']
        pick = set()
        for g in ('arrhythmia', 'n_only'):
            ids = groups.index[groups == g].to_numpy()
            pick |= set(rng.choice(ids, min(len(ids), pilot // 2), replace=False))
        jobs = [j for j in jobs if j[0] in pick]
    print(f'Already written: {len(done)}; patients to convert now: {len(jobs)}', flush=True)

    results, seconds, t0 = [], [], time.time()
    calls = convert_one.map([j[0] for j in jobs], [segments[j[0]] for j in jobs], [j[2] for j in jobs],
                            [out] * len(jobs), [j[4] for j in jobs], return_exceptions=True)
    for i, r in enumerate(calls):                 # outputs come in job order; read the stream to its end
        job = jobs[i]
        if isinstance(r, BaseException):
            results.append((job[0], {'error': repr(r)}))
        else:
            results.append((r[0], r[1]))
            seconds.append(r[2])
        if len(results) % 250 == 0 or len(results) == len(jobs):
            print(f'{len(results)}/{len(jobs)} patients, {(time.time() - t0) / 60:.0f} min', flush=True)
    vol.reload()
    failed = summarise(results, out_dir)
    if seconds:
        w = sum(sum(r[1].get('counts', {}).values()) for r in results if r[1] and 'counts' in r[1])
        print(f'Container time: {sum(seconds) / 3600:.2f} h for {w:,} windows '
              f'({sum(seconds) / max(w, 1) * 1000:.1f} ms per window); wall {(time.time() - t0) / 60:.0f} min')
    vol.commit()
    return len(failed)


@app.local_entrypoint()
def main(out: str = 'npz_3class', n_ratio: float = 1.0, n_from_arrhythmia: float = 0.5, cap_n: int = 1000,
         cap_af: int = 0, cap_afl: int = 0, seed: int = 0, pilot: int = 0, counts: str = 'counts.csv'):
    with vol.batch_upload(force=True) as batch:
        batch.put_file(str(HERE / counts), '/counts.csv')
    settings = dict(n_ratio=n_ratio, n_from_arrhythmia=n_from_arrhythmia, cap_n=cap_n, cap_af=cap_af,
                    cap_afl=cap_afl, seed=seed)
    n_failed = run_all.remote(settings, out, pilot)
    print(f'Done; {n_failed} patients failed' + (' (re-run the same command to retry them)' if n_failed else ''))
