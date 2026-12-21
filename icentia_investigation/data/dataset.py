"""Three-class Icentia11k dataset: the author's AFDataset (BGM_GitHub/data/dataset.py) for N / AFIB / AFL.

Kept from the author: one 10 s window per item, the augmentation / normalisation transform (ECGAugment), the
128x128 'jet' STFT image of lead 0 (_generate_image, unchanged) and the (ecg [2500, 1], image [3, 128, 128], label)
items (__getitem__, unchanged). The author's quality filter is applied here: windows graded 'Unacceptable' by
zhao2018, or whose grading failed, are dropped (the author's segment_*.py did this before saving).

Changed for Icentia11k:
  - Labels: 0 = N, 1 = AFIB, 2 = AFL (the author's 1 = AFIB, 0 = everything else).
  - The data is 10,862 per-patient npz files (~178 GB) too large to load whole, so the windows of a split are
    chosen from the index (build_index.py) and only those rows are read, from the uncompressed npz files by
    memory-mapping (npz_rows), then kept in memory as the author's dataset keeps everything.
  - Balanced classes: per_class windows of each class are drawn at random (seed sample_seed) from the split's
    patients; per_class = None takes as many as the smallest class has. max_per_patient optionally caps the windows
    a patient gives to one class before the draw. The author's oversampling option is not used.
  - classes (e.g. ['N', 'AFIB'] for the binary task) keeps only those classes, numbered in that order. The draw is
    made for all three classes first and the other classes are dropped afterwards, so the kept classes get exactly
    the windows the three-class configs draw with the same settings (same patients, same random draws).
Beat annotations (n_q_beats in the npz) are not used.
"""
import json
import os
import struct
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import matplotlib
import numpy as np
import torch
from scipy.signal import stft
from skimage.transform import resize
from torch.utils.data import Dataset

LABELS = ('N', 'AFIB', 'AFL')
KEEP_QUALITY = (0, 1)        # build_index.py codes: Excellent, Barely acceptable (Unacceptable = 2, Failed = 3)


def npz_rows(path, key, rows):
    """Rows of array `key` of an uncompressed npz (np.savez), reading only their bytes (seek + read: on the Modal
    Volume ~30% faster than memory-mapping, which fetches larger blocks), not the whole array."""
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


class IcentiaDataset(Dataset):
    def __init__(self, split_dir, data_dir, index_path, split='train', fold=1, per_class=None, max_per_patient=None,
                 drop_unacceptable=True, sample_seed=0, transform=None, classes=None, load_windows=True):
        with open(os.path.join(split_dir, f'fold_{fold}.json'), encoding='utf-8') as f:
            self.file_names = json.load(f)[split]
        self.data_dir = data_dir
        self.transform = transform
        # seeded by split, not fold: the test set (shared by all folds) gets the same windows in every fold
        rng = np.random.default_rng([sample_seed, ['train', 'val', 'test'].index(split)])

        idx = np.load(index_path)
        patient, row, label, quality = idx['patient'], idx['row'], idx['label'], idx['quality']
        mask = np.isin(patient, [int(p[1:]) for p in self.file_names])
        if drop_unacceptable:
            mask &= np.isin(quality, KEEP_QUALITY)
        cand = {c: np.flatnonzero(mask & (label == c)) for c in range(len(LABELS))}
        if max_per_patient:
            cand = {c: self._cap_per_patient(v, patient, max_per_patient, rng) for c, v in cand.items()}
        n = per_class or min(len(v) for v in cand.values())
        chosen = []
        for c, v in cand.items():
            if len(v) < n:
                print(f'[IcentiaDataset] {split}: only {len(v):,} {LABELS[c]} windows for {n:,} per class')
            chosen.append(rng.choice(v, min(n, len(v)), replace=False))
        chosen = np.sort(np.concatenate(chosen))                 # file order: each patient file read once

        self.class_names = tuple(classes) if classes else LABELS
        keep = [LABELS.index(c) for c in self.class_names]
        chosen = chosen[np.isin(label[chosen], keep)]           # after the draw: see `classes` above
        new_id = np.full(len(LABELS), -1)
        new_id[keep] = np.arange(len(keep))
        self.patient, self.row = patient[chosen], row[chosen]
        self.y = new_id[label[chosen]].astype(np.int64)
        self.quality = quality[chosen]
        self.label_id = np.array(keep)[self.y]                    # 0 N, 1 AFIB, 2 AFL, as in the index and npz
        if not load_windows:                                     # only the selection (fetch_windows.py --config)
            self.X = None
            return
        t0 = time.time()
        self.X = self._load_windows()
        print(f'[IcentiaDataset] {split} fold {fold}: {len(self.y):,} windows from '
              f'{len(np.unique(self.patient)):,} patients | '
              + ', '.join(f'{c} {(self.y == i).sum():,}' for i, c in enumerate(self.class_names))
              + f' | read in {time.time() - t0:.0f} s')

    @staticmethod
    def _cap_per_patient(v, patient, cap, rng):
        """At most `cap` of the windows v (index positions, in file order) per patient, drawn at random."""
        if len(v) == 0:
            return v
        p = patient[v]                                           # sorted: the index is in patient file order
        starts = np.r_[0, np.flatnonzero(np.diff(p)) + 1]
        ends = np.r_[starts[1:], len(v)]
        keep = [v[s:e] if e - s <= cap else rng.choice(v[s:e], cap, replace=False) for s, e in zip(starts, ends)]
        return np.sort(np.concatenate(keep))

    def _load_windows(self, threads=64):
        """The chosen windows as float32 [n, 2500, 1], read patient by patient (in parallel threads: reading a file
        on a network volume mostly waits); labels checked against the npz. If data_dir is the local window cache
        (signals.npy, meta.npz: tests on the Mac, see local_mirror.py), they are read from there instead."""
        if os.path.exists(os.path.join(self.data_dir, 'signals.npy')):
            return self._load_cached()
        X = np.empty((len(self.y), 2500, 1), dtype=np.float32)
        bounds = np.flatnonzero(np.diff(self.patient)) + 1
        spans = list(zip(np.r_[0, bounds], np.r_[bounds, len(self.patient)])) if len(self.patient) else []

        def read(span):
            s, e = span
            path = os.path.join(self.data_dir, f'p{self.patient[s]:05d}.npz')
            rows = self.row[s:e]
            seg = npz_rows(path, 'segments', rows)
            with np.load(path) as d:
                lab = d['labels'][rows]
            if not np.array_equal(lab, np.array(self.class_names)[self.y[s:e]]):
                raise ValueError(f'Index and {path} disagree on labels: rebuild the index')
            X[s:e] = seg

        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(read, spans))
        return X

    def _load_cached(self):
        """The chosen windows from the local cache (understanding/windows: float16, sorted by patient and row)."""
        with np.load(os.path.join(self.data_dir, 'meta.npz')) as m:
            key = m['patient'].astype(np.int64) * 10_000_000 + m['row']
            label = m['label']
        want = self.patient.astype(np.int64) * 10_000_000 + self.row
        i = np.minimum(np.searchsorted(key, want), len(key) - 1)
        missing = int((key[i] != want).sum())
        if missing:
            raise FileNotFoundError(f'{missing:,} of the {len(want):,} windows are not in {self.data_dir}: copy them '
                                    'with  ~/venvs/iib/bin/python understanding/fetch_windows.py --config <config>')
        if not np.array_equal(label[i], self.label_id):
            raise ValueError(f'The index and {self.data_dir} disagree on labels: rebuild the cache')
        signals = np.load(os.path.join(self.data_dir, 'signals.npy'), mmap_mode='r')
        return np.asarray(signals[i], dtype=np.float32)[:, :, None]

    def _generate_image(self, seg):
        """The author's spectrogram, unchanged: |STFT| of lead 0 (1 s Hann window, 50% overlap), 0-40 Hz, dB
        clipped at -80, scaled to [0, 1], resized to 128 x 128 and coloured with 'jet'."""
        fs = 250
        signal = seg[:, 0].astype(np.float32)
        win_sec = 1
        nperseg = int(win_sec * fs)
        noverlap = nperseg // 2
        f, t, Zxx = stft(signal, fs=fs, nperseg=nperseg, noverlap=noverlap)
        mag = np.abs(Zxx)

        f_max_plot = 40.0
        freq_mask = f <= f_max_plot
        mag = mag[freq_mask, :]

        mag = 20 * np.log10(mag + 1e-8)
        mag = np.clip(mag, -80, mag.max())

        mag = (mag + 80) / 100.0

        mag_resized = resize(mag, (128, 128), anti_aliasing=True, preserve_range=True)

        cmap = matplotlib.colormaps.get_cmap('jet')
        rgb = cmap(mag_resized)[:, :, :3]

        return rgb

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.y[idx]
        if self.transform:
            x = self.transform(x)
        img = self._generate_image(x)
        img = torch.from_numpy(img).permute(2, 0, 1).float()
        x = torch.tensor(x, dtype=torch.float32)[:, 0:1]  # lead 0
        y = torch.tensor(y, dtype=torch.long)
        return x, img, y
