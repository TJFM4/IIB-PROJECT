"""Shared helpers for reading Icentia11k WFDB records (count_windows.py and convert_npz.py).

Icentia11k layout: root/pXX/pXXXXX/pXXXXX_sYY.{hea,dat,atr}, up to 50 segments of 1,048,577 samples (~70 min) per
patient, one ECG lead at 250 Hz. Rhythm stretches are '+' annotations whose aux_note opens with '(N', '(AFIB' or
'(AFL' and closes with ')'. Beat annotations are 'N', 'S', 'V' and 'Q' (unclassified).

The data can be an extracted folder, the PhysioNet zip itself (icentia11k-continuous-ecg-1.0.zip, 188 GB; 1.1 TB
extracted) or a URL to the files (PhysioNet's public S3 copy, S3_URL; used on Modal). For the zip, the main process
indexes it once (zip_index) and each worker gets its patient's member positions. For the zip and a URL,
patient_dir() writes the needed files into a temporary folder, so nothing is kept on disk.
"""
import glob
import os
import shutil
import struct
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import numpy as np
import wfdb

FS = 250
WIN_SEC = 10
CLASSES = ('N', 'AFIB', 'AFL')
S3_URL = 'https://physionet-open.s3.amazonaws.com/icentia11k-continuous-ecg/1.0'  # public copy, no sign-in


def get_patients(root):
    """Patient folders, nested as root/pXX/pXXXXX/."""
    return sorted(glob.glob(os.path.join(root, 'p[0-9][0-9]', 'p[0-9]*')))


# ------------------------------------------------------------------------------------------------- zip access
def zip_index(zip_path):
    """{patient: {segment name: {ext: (header offset, compressed size, size, method)}}} for every .hea / .atr / .dat
    in the zip. Takes ~10 s and ~1.3 GB while the zip directory is read; the result is much smaller."""
    import zipfile
    index = {}
    with zipfile.ZipFile(zip_path) as z:
        for i in z.infolist():
            base, _, ext = i.filename.rsplit('/', 1)[-1].rpartition('.')
            if ext in ('hea', 'atr', 'dat') and base.startswith('p') and '_s' in base:
                index.setdefault(base.split('_s')[0], {}).setdefault(base, {})[ext] = (
                    i.header_offset, i.compress_size, i.file_size, i.compress_type)
    return index


RETRY_WAITS = (5, 10, 20, 40, 80)  # s between attempts when the drive does not answer (~2.5 min in all)


def read_member(zip_path, entry):
    """Bytes of one zip member from its (header offset, compressed size, size, method), without the zip directory.
    An OSError (e.g. 'Device not configured' when a USB drive drops out for a moment) is retried after RETRY_WAITS."""
    offset, csize, size, method = entry
    for wait in (*RETRY_WAITS, None):
        try:
            with open(zip_path, 'rb') as f:
                f.seek(offset)
                header = f.read(30)
                if header[:4] != b'PK\x03\x04':
                    raise ValueError(f'No local file header at {offset} in {zip_path}')
                name_len, extra_len = struct.unpack('<HH', header[26:30])
                f.seek(offset + 30 + name_len + extra_len)
                data = f.read(csize)
            break
        except OSError:
            if wait is None:
                raise
            time.sleep(wait)
    if method == 8:
        data = zlib.decompress(data, -15)
    elif method != 0:
        raise ValueError(f'Unsupported zip compression {method}')
    if len(data) != size:
        raise ValueError(f'Member at {offset}: {len(data)} bytes, expected {size}')
    return data


def list_patients(root, segments=None):
    """[(patient, source)] for the three kinds of data:
      - an extracted folder: source is the patient folder (a str);
      - the PhysioNet zip: ('zip', zip path, {segment: {ext: member position}});
      - a URL to the files, e.g. PhysioNet's public S3 copy S3_URL: ('url', root, patient, [segment names]). A URL
        cannot be listed, so `segments` gives {patient: [segment names]} (convert_npz.py takes it from counts.csv)."""
    if root.startswith(('http://', 'https://')):
        return [(pid, ('url', root.rstrip('/'), pid, list(segs))) for pid, segs in sorted(segments.items())]
    if root.endswith('.zip'):
        return [(pid, ('zip', root, segs)) for pid, segs in sorted(zip_index(root).items())]
    return [(os.path.basename(p), p) for p in get_patients(root)]


def _url(source, base, ext):
    _, root, pid, _ = source
    return f'{root}/{pid[:3]}/{pid}/{base}.{ext}'


def download(url, path):
    """url -> path. False if the file does not exist (404); network errors are retried after RETRY_WAITS."""
    for wait in (*RETRY_WAITS, None):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(path, 'wb') as f:
                shutil.copyfileobj(r, f)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            if wait is None:
                raise
        except OSError:
            if wait is None:
                raise
        if os.path.exists(path):
            os.remove(path)
        time.sleep(wait)


def _download_many(pairs, threads=16):
    """[(url, path)] downloaded concurrently; files that do not exist are skipped."""
    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(lambda up: download(*up), pairs))


@contextmanager
def patient_dir(source, exts=('hea', 'atr')):
    """Folder holding the patient's files: the folder itself, or for the zip / a URL a temporary folder with the
    files of these extensions written into it (removed afterwards). Add signal files with fetch_signal."""
    if isinstance(source, str):
        yield source
        return
    tmp = tempfile.mkdtemp(prefix='icentia_')
    try:
        if source[0] == 'zip':
            _, zip_path, segs = source
            for base, members in segs.items():
                for ext in exts:
                    if ext in members:
                        with open(os.path.join(tmp, f'{base}.{ext}'), 'wb') as f:
                            f.write(read_member(zip_path, members[ext]))
        else:
            _download_many([(_url(source, base, ext), os.path.join(tmp, f'{base}.{ext}'))
                            for base in source[3] for ext in exts])
        yield tmp
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def prefetch_signals(source, base_paths):
    """For a URL, download the .dat of these segments concurrently (next to their .hea) before they are read; for a
    folder or the zip there is nothing to do (the zip is read one segment at a time by fetch_signal)."""
    if not isinstance(source, str) and source[0] == 'url':
        _download_many([(_url(source, os.path.basename(b), 'dat'), b + '.dat') for b in base_paths
                        if not os.path.exists(b + '.dat')])


def fetch_signal(source, base_path):
    """Make base_path.dat readable: nothing to do for a folder; for the zip, write the member next to the .hea; for
    a URL, download it unless prefetch_signals already did. Returns the path to delete afterwards (None for a
    folder). FileNotFoundError if the segment has no .dat or .hea."""
    if isinstance(source, str):
        return None
    base, path = os.path.basename(base_path), base_path + '.dat'
    if source[0] == 'zip':
        segs = source[2]
        if 'dat' not in segs.get(base, {}) or 'hea' not in segs[base]:
            raise FileNotFoundError(base)
        with open(path, 'wb') as f:
            f.write(read_member(source[1], segs[base]['dat']))
        return path
    if not os.path.exists(base_path + '.hea') or not (os.path.exists(path) or download(_url(source, base, 'dat'), path)):
        raise FileNotFoundError(base)
    return path


def get_segments(patient_dir):
    """Base paths (no extension) of the patient's segments that have an annotation file."""
    return sorted(os.path.splitext(f)[0] for f in glob.glob(os.path.join(patient_dir, '*.atr')))


def segment_index(base_path):
    """pXXXXX_s07 -> 7."""
    return int(base_path.rsplit('_s', 1)[1])


def read_annotation(base_path):
    return wfdb.rdann(base_path, 'atr')


def signal_length(base_path, annotation):
    """Samples in the segment from the header; the last annotation + 1 if there is no header."""
    try:
        return wfdb.rdheader(base_path).sig_len
    except FileNotFoundError:
        return int(annotation.sample[-1]) + 1 if len(annotation.sample) else 0


def build_rhythm_labels(annotation, sig_len):
    """One rhythm label per sample ('' where none is open). Same rule as trials/preprocess/segment_icentia.py: a
    stretch runs from its '(X' note to the next ')'; a stretch still open at the end runs to the end."""
    rhythm_labels = np.full(sig_len, '', dtype='<U4')
    open_label, open_start = None, None
    for sample, symbol, note in zip(annotation.sample, annotation.symbol, annotation.aux_note):
        if symbol != '+':
            continue
        if note.startswith('(') and not note.endswith(')'):
            open_label, open_start = note[1:], sample
        elif note == ')' and open_label is not None:
            rhythm_labels[open_start:sample] = open_label
            open_label = None
    if open_label is not None:
        rhythm_labels[open_start:] = open_label
    return rhythm_labels


def window_starts(rhythm_labels, win_len=FS * WIN_SEC):
    """Start samples of the non-overlapping win_len windows (grid from sample 0) lying entirely inside one rhythm,
    per class in CLASSES: {'N': array, 'AFIB': array, 'AFL': array}."""
    k = len(rhythm_labels) // win_len
    grid = rhythm_labels[:k * win_len].reshape(k, win_len)
    pure = (grid == grid[:, :1]).all(axis=1)
    first = grid[:, 0]
    starts = np.arange(k, dtype=np.int64) * win_len
    return {c: starts[pure & (first == c)] for c in CLASSES}
