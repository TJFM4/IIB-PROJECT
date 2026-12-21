"""One-off (8 Dec 2026): store the ECG windows of the Volume's npz pool as float16 instead of float32, halving its
storage (~168 GiB -> ~84 GiB; ~$15 -> ~$7.6 a month at $0.09 per GiB-month).

Each /npz_3class/pXXXXX.npz is rewritten uncompressed (np.savez, so data/dataset.py's npz_rows can still read single
rows) with `segments` as float16 and every other array unchanged. Before the new file replaces the original it is read
back and checked: every other array identical, segments exactly the float16 values, all finite, and within float16
rounding of the float32 values (relative error <= 2^-11). Files already float16 are skipped, so the job can be rerun.
The index (/index_3class.npz) is unaffected: rows and labels do not change.

    ~/venvs/iib/bin/modal run modal_float16.py --limit 20     # trial on the first 20 files
    ~/venvs/iib/bin/modal run modal_float16.py                # all files
"""
import os

import modal

app = modal.App('icentia-float16')
vol = modal.Volume.from_name('icentia')
image = modal.Image.debian_slim(python_version='3.13').uv_pip_install('numpy==2.5.5')
DIR = '/vol/npz_3class'


@app.function(image=image, volumes={'/vol': vol}, cpu=1.0, memory=3072, timeout=3600)
def convert(names):
    """Convert these files; returns [(name, status, bytes before, bytes after, max relative error)]."""
    import numpy as np
    out = []
    for name in names:
        path = f'{DIR}/{name}'
        before = os.path.getsize(path)
        with np.load(path) as d:
            arrays = {k: d[k] for k in d.files}
        seg = arrays['segments']
        if seg.dtype == np.float16:
            out.append((name, 'already float16', before, before, 0.0))
            continue
        s16 = seg.astype(np.float16)
        back = s16.astype(np.float32)
        if not np.isfinite(back).all():
            out.append((name, 'FAILED: non-finite after conversion', before, before, float('nan')))
            continue
        err = np.abs(back - seg)
        if not (err <= np.abs(seg) * 2.0 ** -11 + 2.0 ** -25).all():
            out.append((name, 'FAILED: error beyond float16 rounding', before, before, float(err.max())))
            continue
        tmp = f'{DIR}/{name[:-4]}.f16.tmp.npz'                 # *.tmp.npz: never taken for a patient file
        np.savez(tmp, **{**arrays, 'segments': s16})
        with np.load(tmp) as d:
            ok = (set(d.files) == set(arrays) and d['segments'].dtype == np.float16
                  and np.array_equal(d['segments'], s16)
                  and all(np.array_equal(d[k], arrays[k]) for k in arrays if k != 'segments'))
        if not ok:
            os.remove(tmp)
            out.append((name, 'FAILED: read-back mismatch', before, before, float('nan')))
            continue
        os.replace(tmp, path)
        normal = np.abs(seg) >= 2.0 ** -14                     # float16's normal range (below: absolute error)
        rel = float((err[normal] / np.abs(seg[normal])).max()) if normal.any() else 0.0
        out.append((name, 'converted', before, os.path.getsize(path), rel))
    vol.commit()
    return out


@app.local_entrypoint()
def main(limit: int = 0, per_container: int = 200):
    names = sorted(e.path.split('/')[-1] for e in vol.listdir('/npz_3class')
                   if e.path.endswith('.npz') and not e.path.endswith('.tmp.npz') and e.path.split('/')[-1][0] == 'p')
    if limit:
        names = names[:limit]
    chunks = [names[i:i + per_container] for i in range(0, len(names), per_container)]
    print(f'{len(names):,} files in {len(chunks)} containers')
    rows = [r for part in convert.map(chunks) for r in part]
    status = {}
    for r in rows:
        status[r[1]] = status.get(r[1], 0) + 1
    before, after = sum(r[2] for r in rows), sum(r[3] for r in rows)
    print('status:', status)
    print(f'size {before / 2**30:.2f} GiB -> {after / 2**30:.2f} GiB')
    finite = [r[4] for r in rows if r[1] == 'converted']
    if finite:
        print(f'largest relative error {max(finite):.2e} (float16 unit roundoff {2.0 ** -11:.2e})')
    for r in rows:
        if r[1].startswith('FAILED'):
            print(r)
