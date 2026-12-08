# Training report

Settings and results of every training run, newest first. Built by `training_report.py` from `training_records/`; the summary table is in `runs.md`.

Fixed in the code for every run (see README.md; a change shows in the code hashes of a run):
- Model: GMCNet (`model/bgm.py`, the author's), supervised-contrastive temperature 0.1.
- Loss: cross-entropy + `scl_weight` x (intra-time + intra-frequency + inter-modal supervised contrastive losses).
- Checkpoint: the epoch with the best validation accuracy; early stopping after `patience` epochs without improvement.
- Input: 10 s at 250 Hz, lead 0; spectrogram |STFT| (1 s Hann window, 50% overlap), 0-40 Hz, dB clipped at -80,
  128x128, 'jet' colours. Augmentation order: amplitude scaling, vertical flip, time zoom in/out, time warp, time mask,
  Gaussian noise, each with probability `prob`, then z-score.
- Data: zhao2018 'Unacceptable' and failed windows dropped; labels 0 = N, 1 = AFIB, 2 = AFL; balanced draw of
  `per_class` windows per class with at most `max_per_patient` per patient per class. With `classes` (e.g. N, AFIB),
  the draw is the three-class one and the other classes are dropped after it; labels follow the order of `classes`.

## `bgm_icentia2_fold4` (2026-12-08 11:57, finished)

Config `configs/bgm_icentia2_fold4.yaml`; A10 GPU, 4 CPU cores, 16 GiB on Modal. Code: `train.py` c0202bd543, `test.py` c6a2c7fcb2, `data/dataset.py` 0d51367d19, `data/ecg_augment.py` 0e581c05e4, `model/bgm.py` ead7fa487b, `modal_train.py` a672197919. Modal call `fc-01M9B9G6DAXSC00ZBNTJNMPCG2`.

**Data**

| Split | Classes | Fold | Per class | Max per patient | Quality filter | Sample seed | Windows | Patients | Read (s) |
|---|---|---|---|---|---|---|---|---|---|
| train | N, AFIB | 4 | 40000 | 300 | yes | 0 | 80,000 | 6,429 | 103 |
| val | N, AFIB | 4 | 10000 | 300 | yes | 0 | 20,000 | 2,136 | 8 |
| test | N, AFIB | 4 | 20000 | 300 | yes | 0 | 40,000 | 2,145 | 16 |

**Augmentation** (values applied, code defaults included)

| Parameter | train | val | test |
|---|---|---|---|
| target_fs | 250 | 250 | 250 |
| original_fs | 250 | 250 | 250 |
| prob | 0.5 | 0.0 | 0.0 |
| noise_std | 0.2 | - | - |
| time_warp_sigma | 5 | - | - |
| time_mask_ratio | 0.1 | - | - |
| amp_scale_range | 0.5 | - | - |
| zoom_in_ratio_range | 0.2 | - | - |
| zoom_out_expand_range | 0.2 | - | - |
| norm_type | zscore | zscore | zscore |
| vertical_flip | False | - | - |

**Model and training**

| Setting | Value |
|---|---|
| Model | bgm (GMCNet), 2 classes, 1 input channel |
| Epochs / early-stopping patience | 25 / 10 |
| Batch size | 128 |
| Seed | 3407 |
| SCL weight | 0.01 |
| Checkpoint | best validation accuracy |
| Optimiser | Adam lr 0.001, weight_decay 0.0001 |
| Scheduler | InverseTimeLR decay_rate 0.0001 |
| Device / DataLoader workers | cuda / 8 |

**Outcome**

torch 2.14.1+cu130, CUDA 13.0, NVIDIA A10.
25 epochs; best validation accuracy 99.17% at epoch 24.
Validation accuracy by epoch: 1: 85.17, 2: 93.62, 3: 98.36, 4: 97.8, 5: 98.08, 6: 95.81, 7: 96.55, 8: 98.68, 9: 98.22, 10: 97.0, 11: 98.84, 12: 98.88, 13: 98.52, 14: 98.63, 15: 99.12, 16: 98.93, 17: 98.62, 18: 99.0, 19: 99.0, 20: 99.0, 21: 98.85, 22: 99.03, 23: 98.97, 24: 99.17, 25: 99.01.
Duration 0.67 h; estimated cost $0.87 at list prices.

| Test accuracy | Balanced accuracy | AUC (OvR macro) | F1 (macro) |
|---|---|---|---|
| 0.9901 | 0.9901 | 0.9994 | 0.9901 |

| Class | Sensitivity | Specificity | Precision | F1 | AUC (OvR) | Windows |
|---|---|---|---|---|---|---|
| N | 0.9890 | 0.9912 | 0.9912 | 0.9901 | 0.9994 | 20,000 |
| AFIB | 0.9912 | 0.9890 | 0.9890 | 0.9901 | 0.9994 | 20,000 |

Confusion matrix (rows true, columns predicted, order N, AFIB): [19780, 220]; [175, 19825].

## `bgm_icentia2_fold3` (2026-12-08 11:57, finished)

Config `configs/bgm_icentia2_fold3.yaml`; A10 GPU, 4 CPU cores, 16 GiB on Modal. Code: `train.py` c0202bd543, `test.py` c6a2c7fcb2, `data/dataset.py` 0d51367d19, `data/ecg_augment.py` 0e581c05e4, `model/bgm.py` ead7fa487b, `modal_train.py` a672197919. Modal call `fc-01M9B9G4GA6VN8C0JVZ6TQQR5A`.

**Data**

| Split | Classes | Fold | Per class | Max per patient | Quality filter | Sample seed | Windows | Patients | Read (s) |
|---|---|---|---|---|---|---|---|---|---|
| train | N, AFIB | 3 | 40000 | 300 | yes | 0 | 80,000 | 6,433 | 103 |
| val | N, AFIB | 3 | 10000 | 300 | yes | 0 | 20,000 | 2,128 | 8 |
| test | N, AFIB | 3 | 20000 | 300 | yes | 0 | 40,000 | 2,145 | 25 |

**Augmentation** (values applied, code defaults included)

| Parameter | train | val | test |
|---|---|---|---|
| target_fs | 250 | 250 | 250 |
| original_fs | 250 | 250 | 250 |
| prob | 0.5 | 0.0 | 0.0 |
| noise_std | 0.2 | - | - |
| time_warp_sigma | 5 | - | - |
| time_mask_ratio | 0.1 | - | - |
| amp_scale_range | 0.5 | - | - |
| zoom_in_ratio_range | 0.2 | - | - |
| zoom_out_expand_range | 0.2 | - | - |
| norm_type | zscore | zscore | zscore |
| vertical_flip | False | - | - |

**Model and training**

| Setting | Value |
|---|---|
| Model | bgm (GMCNet), 2 classes, 1 input channel |
| Epochs / early-stopping patience | 25 / 10 |
| Batch size | 128 |
| Seed | 3407 |
| SCL weight | 0.01 |
| Checkpoint | best validation accuracy |
| Optimiser | Adam lr 0.001, weight_decay 0.0001 |
| Scheduler | InverseTimeLR decay_rate 0.0001 |
| Device / DataLoader workers | cuda / 8 |

**Outcome**

torch 2.14.1+cu130, CUDA 13.0, NVIDIA A10.
25 epochs; best validation accuracy 99.22% at epoch 20.
Validation accuracy by epoch: 1: 60.08, 2: 95.34, 3: 97.56, 4: 97.6, 5: 96.2, 6: 97.37, 7: 98.25, 8: 98.27, 9: 98.64, 10: 98.77, 11: 98.84, 12: 99.0, 13: 98.67, 14: 98.42, 15: 99.15, 16: 98.61, 17: 98.97, 18: 99.03, 19: 98.98, 20: 99.22, 21: 99.0, 22: 98.83, 23: 98.92, 24: 99.14, 25: 99.19.
Duration 0.67 h; estimated cost $0.87 at list prices.

| Test accuracy | Balanced accuracy | AUC (OvR macro) | F1 (macro) |
|---|---|---|---|
| 0.9902 | 0.9902 | 0.9994 | 0.9902 |

| Class | Sensitivity | Specificity | Precision | F1 | AUC (OvR) | Windows |
|---|---|---|---|---|---|---|
| N | 0.9859 | 0.9946 | 0.9946 | 0.9902 | 0.9994 | 20,000 |
| AFIB | 0.9946 | 0.9859 | 0.9860 | 0.9903 | 0.9994 | 20,000 |

Confusion matrix (rows true, columns predicted, order N, AFIB): [19717, 283]; [108, 19892].

## `bgm_icentia2_fold2` (2026-12-08 11:57, finished)

Config `configs/bgm_icentia2_fold2.yaml`; A10 GPU, 4 CPU cores, 16 GiB on Modal. Code: `train.py` c0202bd543, `test.py` c6a2c7fcb2, `data/dataset.py` 0d51367d19, `data/ecg_augment.py` 0e581c05e4, `model/bgm.py` ead7fa487b, `modal_train.py` a672197919. Modal call `fc-01M9B9G2BBFQXBPSFRY4MNNHFX`.

**Data**

| Split | Classes | Fold | Per class | Max per patient | Quality filter | Sample seed | Windows | Patients | Read (s) |
|---|---|---|---|---|---|---|---|---|---|
| train | N, AFIB | 2 | 40000 | 300 | yes | 0 | 80,000 | 6,431 | 94 |
| val | N, AFIB | 2 | 10000 | 300 | yes | 0 | 20,000 | 2,127 | 19 |
| test | N, AFIB | 2 | 20000 | 300 | yes | 0 | 40,000 | 2,145 | 40 |

**Augmentation** (values applied, code defaults included)

| Parameter | train | val | test |
|---|---|---|---|
| target_fs | 250 | 250 | 250 |
| original_fs | 250 | 250 | 250 |
| prob | 0.5 | 0.0 | 0.0 |
| noise_std | 0.2 | - | - |
| time_warp_sigma | 5 | - | - |
| time_mask_ratio | 0.1 | - | - |
| amp_scale_range | 0.5 | - | - |
| zoom_in_ratio_range | 0.2 | - | - |
| zoom_out_expand_range | 0.2 | - | - |
| norm_type | zscore | zscore | zscore |
| vertical_flip | False | - | - |

**Model and training**

| Setting | Value |
|---|---|
| Model | bgm (GMCNet), 2 classes, 1 input channel |
| Epochs / early-stopping patience | 25 / 10 |
| Batch size | 128 |
| Seed | 3407 |
| SCL weight | 0.01 |
| Checkpoint | best validation accuracy |
| Optimiser | Adam lr 0.001, weight_decay 0.0001 |
| Scheduler | InverseTimeLR decay_rate 0.0001 |
| Device / DataLoader workers | cuda / 8 |

**Outcome**

torch 2.14.1+cu130, CUDA 13.0, NVIDIA A10.
25 epochs; best validation accuracy 98.59% at epoch 21.
Validation accuracy by epoch: 1: 91.52, 2: 96.53, 3: 93.11, 4: 97.33, 5: 97.58, 6: 97.74, 7: 98.14, 8: 98.04, 9: 98.25, 10: 98.16, 11: 98.31, 12: 98.16, 13: 98.5, 14: 98.36, 15: 98.5, 16: 98.57, 17: 98.44, 18: 98.33, 19: 98.44, 20: 98.42, 21: 98.59, 22: 98.23, 23: 98.59, 24: 98.17, 25: 98.39.
Duration 0.68 h; estimated cost $0.89 at list prices.

| Test accuracy | Balanced accuracy | AUC (OvR macro) | F1 (macro) |
|---|---|---|---|
| 0.9885 | 0.9885 | 0.9993 | 0.9884 |

| Class | Sensitivity | Specificity | Precision | F1 | AUC (OvR) | Windows |
|---|---|---|---|---|---|---|
| N | 0.9911 | 0.9858 | 0.9859 | 0.9885 | 0.9993 | 20,000 |
| AFIB | 0.9858 | 0.9911 | 0.9911 | 0.9884 | 0.9993 | 20,000 |

Confusion matrix (rows true, columns predicted, order N, AFIB): [19822, 178]; [284, 19716].

## `bgm_icentia2_fold1` (2026-12-08 11:57, finished)

Config `configs/bgm_icentia2_fold1.yaml`; A10 GPU, 4 CPU cores, 16 GiB on Modal. Code: `train.py` c0202bd543, `test.py` c6a2c7fcb2, `data/dataset.py` 0d51367d19, `data/ecg_augment.py` 0e581c05e4, `model/bgm.py` ead7fa487b, `modal_train.py` a672197919. Modal call `fc-01M9B9G07NGKYHFE824EER3CV7`.

**Data**

| Split | Classes | Fold | Per class | Max per patient | Quality filter | Sample seed | Windows | Patients | Read (s) |
|---|---|---|---|---|---|---|---|---|---|
| train | N, AFIB | 1 | 40000 | 300 | yes | 0 | 80,000 | 6,421 | 107 |
| val | N, AFIB | 1 | 10000 | 300 | yes | 0 | 20,000 | 2,130 | 10 |
| test | N, AFIB | 1 | 20000 | 300 | yes | 0 | 40,000 | 2,145 | 58 |

**Augmentation** (values applied, code defaults included)

| Parameter | train | val | test |
|---|---|---|---|
| target_fs | 250 | 250 | 250 |
| original_fs | 250 | 250 | 250 |
| prob | 0.5 | 0.0 | 0.0 |
| noise_std | 0.2 | - | - |
| time_warp_sigma | 5 | - | - |
| time_mask_ratio | 0.1 | - | - |
| amp_scale_range | 0.5 | - | - |
| zoom_in_ratio_range | 0.2 | - | - |
| zoom_out_expand_range | 0.2 | - | - |
| norm_type | zscore | zscore | zscore |
| vertical_flip | False | - | - |

**Model and training**

| Setting | Value |
|---|---|
| Model | bgm (GMCNet), 2 classes, 1 input channel |
| Epochs / early-stopping patience | 25 / 10 |
| Batch size | 128 |
| Seed | 3407 |
| SCL weight | 0.01 |
| Checkpoint | best validation accuracy |
| Optimiser | Adam lr 0.001, weight_decay 0.0001 |
| Scheduler | InverseTimeLR decay_rate 0.0001 |
| Device / DataLoader workers | cuda / 8 |

**Outcome**

torch 2.14.1+cu130, CUDA 13.0, NVIDIA A10.
23 epochs, early stopping at epoch 23; best validation accuracy 99.05% at epoch 13.
Validation accuracy by epoch: 1: 84.14, 2: 94.53, 3: 97.75, 4: 98.09, 5: 98.69, 6: 93.25, 7: 98.12, 8: 98.95, 9: 98.41, 10: 98.86, 11: 98.61, 12: 98.67, 13: 99.05, 14: 98.79, 15: 98.77, 16: 98.8, 17: 98.91, 18: 98.74, 19: 98.98, 20: 99.0, 21: 98.81, 22: 98.97, 23: 99.03.
Duration 0.63 h; estimated cost $0.82 at list prices.

| Test accuracy | Balanced accuracy | AUC (OvR macro) | F1 (macro) |
|---|---|---|---|
| 0.9898 | 0.9898 | 0.9985 | 0.9898 |

| Class | Sensitivity | Specificity | Precision | F1 | AUC (OvR) | Windows |
|---|---|---|---|---|---|---|
| N | 0.9908 | 0.9889 | 0.9889 | 0.9898 | 0.9985 | 20,000 |
| AFIB | 0.9889 | 0.9908 | 0.9907 | 0.9898 | 0.9985 | 20,000 |

Confusion matrix (rows true, columns predicted, order N, AFIB): [19815, 185]; [222, 19778].

## `bgm_icentia2_smoketest` (2026-12-08 11:51, finished)

Config `configs/bgm_icentia2_smoketest.yaml`; A10 GPU, 4 CPU cores, 16 GiB on Modal. Code: `train.py` c0202bd543, `test.py` c6a2c7fcb2, `data/dataset.py` 0d51367d19, `data/ecg_augment.py` 0e581c05e4, `model/bgm.py` ead7fa487b, `modal_train.py` a672197919. Modal call `fc-01M9B94MWQ4EJGYSAM6GFYYYSK`.

**Data**

| Split | Classes | Fold | Per class | Max per patient | Quality filter | Sample seed | Windows | Patients | Read (s) |
|---|---|---|---|---|---|---|---|---|---|
| train | N, AFIB | 1 | 4000 | 300 | yes | 0 | 8,000 | 3,293 | 26 |
| val | N, AFIB | 1 | 1000 | 300 | yes | 0 | 2,000 | 918 | 2 |
| test | N, AFIB | 1 | 1000 | 300 | yes | 0 | 2,000 | 897 | 3 |

**Augmentation** (values applied, code defaults included)

| Parameter | train | val | test |
|---|---|---|---|
| target_fs | 250 | 250 | 250 |
| original_fs | 250 | 250 | 250 |
| prob | 0.5 | 0.0 | 0.0 |
| noise_std | 0.2 | - | - |
| time_warp_sigma | 5 | - | - |
| time_mask_ratio | 0.1 | - | - |
| amp_scale_range | 0.5 | - | - |
| zoom_in_ratio_range | 0.2 | - | - |
| zoom_out_expand_range | 0.2 | - | - |
| norm_type | zscore | zscore | zscore |
| vertical_flip | False | - | - |

**Model and training**

| Setting | Value |
|---|---|
| Model | bgm (GMCNet), 2 classes, 1 input channel |
| Epochs / early-stopping patience | 1 / 10 |
| Batch size | 128 |
| Seed | 3407 |
| SCL weight | 0.01 |
| Checkpoint | best validation accuracy |
| Optimiser | Adam lr 0.001, weight_decay 0.0001 |
| Scheduler | InverseTimeLR decay_rate 0.0001 |
| Device / DataLoader workers | cuda / 8 |

**Outcome**

torch 2.14.1+cu130, CUDA 13.0, NVIDIA A10.
1 epoch; best validation accuracy 51.25% at epoch 1.
Validation accuracy by epoch: 1: 51.25.
Duration 0.02 h; estimated cost $0.02 at list prices.

| Test accuracy | Balanced accuracy | AUC (OvR macro) | F1 (macro) |
|---|---|---|---|
| 0.5095 | 0.5095 | 0.8012 | 0.3541 |

| Class | Sensitivity | Specificity | Precision | F1 | AUC (OvR) | Windows |
|---|---|---|---|---|---|---|
| N | 0.0190 | 1.0000 | 1.0000 | 0.0373 | 0.8012 | 1,000 |
| AFIB | 1.0000 | 0.0190 | 0.5048 | 0.6709 | 0.8012 | 1,000 |

Confusion matrix (rows true, columns predicted, order N, AFIB): [19, 981]; [0, 1000].

## `bgm_icentia3_fold4` (2026-12-07 19:41, finished)

Config `configs/bgm_icentia3_fold4.yaml`; A10 GPU, 4 CPU cores, 16 GiB on Modal. Code: `train.py` 75c32b5b01, `test.py` 5628d4e3af, `data/dataset.py` 4cd69de83f, `data/ecg_augment.py` 0e581c05e4, `model/bgm.py` ead7fa487b, `modal_train.py` 2e513ec781. Modal call `fc-01M99HNPEYBD1XJYWA3VSFWRR8`.

**Data**

| Split | Classes | Fold | Per class | Max per patient | Quality filter | Sample seed | Windows | Patients | Read (s) |
|---|---|---|---|---|---|---|---|---|---|
| train | N, AFIB, AFL | 4 | 40000 | 300 | yes | 0 | 120,000 | 6,501 | 181 |
| val | N, AFIB, AFL | 4 | 10000 | 300 | yes | 0 | 30,000 | 2,158 | 37 |
| test | N, AFIB, AFL | 4 | 20000 | 300 | yes | 0 | 60,000 | 2,170 | 68 |

**Augmentation** (values applied, code defaults included)

| Parameter | train | val | test |
|---|---|---|---|
| target_fs | 250 | 250 | 250 |
| original_fs | 250 | 250 | 250 |
| prob | 0.5 | 0.0 | 0.0 |
| noise_std | 0.2 | - | - |
| time_warp_sigma | 5 | - | - |
| time_mask_ratio | 0.1 | - | - |
| amp_scale_range | 0.5 | - | - |
| zoom_in_ratio_range | 0.2 | - | - |
| zoom_out_expand_range | 0.2 | - | - |
| norm_type | zscore | zscore | zscore |
| vertical_flip | False | - | - |

**Model and training**

| Setting | Value |
|---|---|
| Model | bgm (GMCNet), 3 classes, 1 input channel |
| Epochs / early-stopping patience | 25 / 10 |
| Batch size | 128 |
| Seed | 3407 |
| SCL weight | 0.01 |
| Checkpoint | best validation accuracy |
| Optimiser | Adam lr 0.001, weight_decay 0.0001 |
| Scheduler | InverseTimeLR decay_rate 0.0001 |
| Device / DataLoader workers | cuda / 8 |

**Outcome**

torch 2.14.1+cu130, CUDA 13.0, NVIDIA A10.
25 epochs, early stopping at epoch 25; best validation accuracy 77.64% at epoch 15.
Validation accuracy by epoch: 1: 56.73, 2: 68.89, 3: 71.78, 4: 75.11, 5: 72.46, 6: 75.89, 7: 76.58, 8: 74.7, 9: 75.76, 10: 76.43, 11: 77.23, 12: 76.66, 13: 76.97, 14: 76.8, 15: 77.64, 16: 75.74, 17: 77.07, 18: 75.02, 19: 77.44, 20: 77.01, 21: 75.12, 22: 75.48, 23: 75.85, 24: 74.66, 25: 74.46.
Duration 1.02 h; estimated cost $1.33 at list prices.

| Test accuracy | Balanced accuracy | AUC (OvR macro) | F1 (macro) |
|---|---|---|---|
| 0.8073 | 0.8073 | 0.9297 | 0.8065 |

| Class | Sensitivity | Specificity | Precision | F1 | AUC (OvR) | Windows |
|---|---|---|---|---|---|---|
| N | 0.9769 | 0.9812 | 0.9629 | 0.9699 | 0.9974 | 20,000 |
| AFIB | 0.7500 | 0.8589 | 0.7267 | 0.7381 | 0.9047 | 20,000 |
| AFL | 0.6950 | 0.8709 | 0.7291 | 0.7116 | 0.8870 | 20,000 |

Confusion matrix (rows true, columns predicted, order N, AFIB, AFL): [19539, 245, 216]; [51, 14999, 4950]; [702, 5397, 13901].

## `bgm_icentia3_fold3` (2026-12-07 19:41, finished)

Config `configs/bgm_icentia3_fold3.yaml`; A10 GPU, 4 CPU cores, 16 GiB on Modal. Code: `train.py` 75c32b5b01, `test.py` 5628d4e3af, `data/dataset.py` 4cd69de83f, `data/ecg_augment.py` 0e581c05e4, `model/bgm.py` ead7fa487b, `modal_train.py` 2e513ec781. Modal call `fc-01M99HNM5M9DGH84XS2STWSMP8`.

**Data**

| Split | Classes | Fold | Per class | Max per patient | Quality filter | Sample seed | Windows | Patients | Read (s) |
|---|---|---|---|---|---|---|---|---|---|
| train | N, AFIB, AFL | 3 | 40000 | 300 | yes | 0 | 120,000 | 6,501 | 60 |
| val | N, AFIB, AFL | 3 | 10000 | 300 | yes | 0 | 30,000 | 2,153 | 17 |
| test | N, AFIB, AFL | 3 | 20000 | 300 | yes | 0 | 60,000 | 2,170 | 22 |

**Augmentation** (values applied, code defaults included)

| Parameter | train | val | test |
|---|---|---|---|
| target_fs | 250 | 250 | 250 |
| original_fs | 250 | 250 | 250 |
| prob | 0.5 | 0.0 | 0.0 |
| noise_std | 0.2 | - | - |
| time_warp_sigma | 5 | - | - |
| time_mask_ratio | 0.1 | - | - |
| amp_scale_range | 0.5 | - | - |
| zoom_in_ratio_range | 0.2 | - | - |
| zoom_out_expand_range | 0.2 | - | - |
| norm_type | zscore | zscore | zscore |
| vertical_flip | False | - | - |

**Model and training**

| Setting | Value |
|---|---|
| Model | bgm (GMCNet), 3 classes, 1 input channel |
| Epochs / early-stopping patience | 25 / 10 |
| Batch size | 128 |
| Seed | 3407 |
| SCL weight | 0.01 |
| Checkpoint | best validation accuracy |
| Optimiser | Adam lr 0.001, weight_decay 0.0001 |
| Scheduler | InverseTimeLR decay_rate 0.0001 |
| Device / DataLoader workers | cuda / 8 |

**Outcome**

torch 2.14.1+cu130, CUDA 13.0, NVIDIA A10.
25 epochs; best validation accuracy 76.94% at epoch 17.
Validation accuracy by epoch: 1: 64.76, 2: 71.99, 3: 70.05, 4: 73.42, 5: 73.22, 6: 73.88, 7: 75.66, 8: 74.14, 9: 75.04, 10: 75.71, 11: 76.5, 12: 76.14, 13: 74.79, 14: 75.99, 15: 75.62, 16: 75.97, 17: 76.94, 18: 76.84, 19: 76.44, 20: 75.79, 21: 74.79, 22: 75.46, 23: 76.43, 24: 75.54, 25: 75.68.
Duration 0.97 h; estimated cost $1.27 at list prices.

| Test accuracy | Balanced accuracy | AUC (OvR macro) | F1 (macro) |
|---|---|---|---|
| 0.7984 | 0.7984 | 0.9271 | 0.7983 |

| Class | Sensitivity | Specificity | Precision | F1 | AUC (OvR) | Windows |
|---|---|---|---|---|---|---|
| N | 0.9735 | 0.9848 | 0.9697 | 0.9716 | 0.9978 | 20,000 |
| AFIB | 0.7054 | 0.8688 | 0.7289 | 0.7169 | 0.8993 | 20,000 |
| AFL | 0.7164 | 0.8440 | 0.6967 | 0.7064 | 0.8842 | 20,000 |

Confusion matrix (rows true, columns predicted, order N, AFIB, AFL): [19469, 116, 415]; [69, 14108, 5823]; [540, 5132, 14328].

## `bgm_icentia3_fold2` (2026-12-07 19:41, finished)

Config `configs/bgm_icentia3_fold2.yaml`; A10 GPU, 4 CPU cores, 16 GiB on Modal. Code: `train.py` 75c32b5b01, `test.py` 5628d4e3af, `data/dataset.py` 4cd69de83f, `data/ecg_augment.py` 0e581c05e4, `model/bgm.py` ead7fa487b, `modal_train.py` 2e513ec781. Modal call `fc-01M99HNHFJV0QJW2DFTPJPF7X3`.

**Data**

| Split | Classes | Fold | Per class | Max per patient | Quality filter | Sample seed | Windows | Patients | Read (s) |
|---|---|---|---|---|---|---|---|---|---|
| train | N, AFIB, AFL | 2 | 40000 | 300 | yes | 0 | 120,000 | 6,500 | 360 |
| val | N, AFIB, AFL | 2 | 10000 | 300 | yes | 0 | 30,000 | 2,154 | 75 |
| test | N, AFIB, AFL | 2 | 20000 | 300 | yes | 0 | 60,000 | 2,170 | 124 |

**Augmentation** (values applied, code defaults included)

| Parameter | train | val | test |
|---|---|---|---|
| target_fs | 250 | 250 | 250 |
| original_fs | 250 | 250 | 250 |
| prob | 0.5 | 0.0 | 0.0 |
| noise_std | 0.2 | - | - |
| time_warp_sigma | 5 | - | - |
| time_mask_ratio | 0.1 | - | - |
| amp_scale_range | 0.5 | - | - |
| zoom_in_ratio_range | 0.2 | - | - |
| zoom_out_expand_range | 0.2 | - | - |
| norm_type | zscore | zscore | zscore |
| vertical_flip | False | - | - |

**Model and training**

| Setting | Value |
|---|---|
| Model | bgm (GMCNet), 3 classes, 1 input channel |
| Epochs / early-stopping patience | 25 / 10 |
| Batch size | 128 |
| Seed | 3407 |
| SCL weight | 0.01 |
| Checkpoint | best validation accuracy |
| Optimiser | Adam lr 0.001, weight_decay 0.0001 |
| Scheduler | InverseTimeLR decay_rate 0.0001 |
| Device / DataLoader workers | cuda / 8 |

**Outcome**

torch 2.14.1+cu130, CUDA 13.0, NVIDIA A10.
25 epochs; best validation accuracy 79.99% at epoch 25.
Validation accuracy by epoch: 1: 66.83, 2: 76.6, 3: 70.22, 4: 77.69, 5: 74.89, 6: 77.81, 7: 76.87, 8: 77.91, 9: 77.39, 10: 71.58, 11: 79.5, 12: 79.69, 13: 77.83, 14: 79.36, 15: 78.76, 16: 76.56, 17: 79.38, 18: 79.77, 19: 77.4, 20: 79.05, 21: 78.97, 22: 78.65, 23: 79.56, 24: 78.7, 25: 79.99.
Duration 1.1 h; estimated cost $1.44 at list prices.

| Test accuracy | Balanced accuracy | AUC (OvR macro) | F1 (macro) |
|---|---|---|---|
| 0.8014 | 0.8014 | 0.9279 | 0.8007 |

| Class | Sensitivity | Specificity | Precision | F1 | AUC (OvR) | Windows |
|---|---|---|---|---|---|---|
| N | 0.9675 | 0.9870 | 0.9738 | 0.9706 | 0.9982 | 20,000 |
| AFIB | 0.7859 | 0.8329 | 0.7016 | 0.7414 | 0.9006 | 20,000 |
| AFL | 0.6510 | 0.8822 | 0.7343 | 0.6901 | 0.8850 | 20,000 |

Confusion matrix (rows true, columns predicted, order N, AFIB, AFL): [19349, 183, 468]; [40, 15717, 4243]; [480, 6501, 13019].

## `bgm_icentia3_fold2` (2026-12-07 15:42, cancelled)

Config `configs/bgm_icentia3_fold2.yaml`; A10 GPU, 4 CPU cores, 16 GiB on Modal. Code: `train.py` 75c32b5b01, `test.py` 5628d4e3af, `data/dataset.py` 4cd69de83f, `data/ecg_augment.py` 0e581c05e4, `model/bgm.py` ead7fa487b, `modal_train.py` 87bd646375.

**Data**

| Split | Classes | Fold | Per class | Max per patient | Quality filter | Sample seed | Windows | Patients | Read (s) |
|---|---|---|---|---|---|---|---|---|---|
| train | N, AFIB, AFL | 2 | 40000 | 300 | yes | 0 | 120,000 | 6,500 | 45 |
| val | N, AFIB, AFL | 2 | 10000 | 300 | yes | 0 | 30,000 | 2,154 | 5 |
| test | N, AFIB, AFL | 2 | 20000 | 300 | yes | 0 |  |  |  |

**Augmentation** (values applied, code defaults included)

| Parameter | train | val | test |
|---|---|---|---|
| target_fs | 250 | 250 | 250 |
| original_fs | 250 | 250 | 250 |
| prob | 0.5 | 0.0 | 0.0 |
| noise_std | 0.2 | - | - |
| time_warp_sigma | 5 | - | - |
| time_mask_ratio | 0.1 | - | - |
| amp_scale_range | 0.5 | - | - |
| zoom_in_ratio_range | 0.2 | - | - |
| zoom_out_expand_range | 0.2 | - | - |
| norm_type | zscore | zscore | zscore |
| vertical_flip | False | - | - |

**Model and training**

| Setting | Value |
|---|---|
| Model | bgm (GMCNet), 3 classes, 1 input channel |
| Epochs / early-stopping patience | 25 / 10 |
| Batch size | 128 |
| Seed | 3407 |
| SCL weight | 0.01 |
| Checkpoint | best validation accuracy |
| Optimiser | Adam lr 0.001, weight_decay 0.0001 |
| Scheduler | InverseTimeLR decay_rate 0.0001 |
| Device / DataLoader workers | cuda / 8 |

**Outcome**

torch 2.14.1+cu130, CUDA 13.0, NVIDIA A10.
2 epochs; best validation accuracy 76.60% at epoch 2.
Validation accuracy by epoch: 1: 66.83, 2: 76.6.
Cancelled: Modal cancelled the function call at 15:53:34 EST, in epoch 3 (446/937 batches), after 2 epochs (val acc 76.60% at epoch 2). Not an error in the code: the container received a cancellation signal (app stopped from the dashboard or CLI, or a Modal-side failure). No test run.

## `bgm_icentia3_fold1` (2026-12-07 12:40, finished)

Config `configs/bgm_icentia3_fold1.yaml`; A10 GPU, 4 CPU cores, 16 GiB on Modal. Code: `train.py` 75c32b5b01, `test.py` 5628d4e3af, `data/dataset.py` 4cd69de83f, `data/ecg_augment.py` 0e581c05e4, `model/bgm.py` ead7fa487b, `modal_train.py` 87bd646375.

**Data**

| Split | Classes | Fold | Per class | Max per patient | Quality filter | Sample seed | Windows | Patients | Read (s) |
|---|---|---|---|---|---|---|---|---|---|
| train | N, AFIB, AFL | 1 | 40000 | 300 | yes | 0 | 120,000 | 6,494 | 88 |
| val | N, AFIB, AFL | 1 | 10000 | 300 | yes | 0 | 30,000 | 2,152 | 35 |
| test | N, AFIB, AFL | 1 | 20000 | 300 | yes | 0 | 60,000 | 2,170 | 72 |

**Augmentation** (values applied, code defaults included)

| Parameter | train | val | test |
|---|---|---|---|
| target_fs | 250 | 250 | 250 |
| original_fs | 250 | 250 | 250 |
| prob | 0.5 | 0.0 | 0.0 |
| noise_std | 0.2 | - | - |
| time_warp_sigma | 5 | - | - |
| time_mask_ratio | 0.1 | - | - |
| amp_scale_range | 0.5 | - | - |
| zoom_in_ratio_range | 0.2 | - | - |
| zoom_out_expand_range | 0.2 | - | - |
| norm_type | zscore | zscore | zscore |
| vertical_flip | False | - | - |

**Model and training**

| Setting | Value |
|---|---|
| Model | bgm (GMCNet), 3 classes, 1 input channel |
| Epochs / early-stopping patience | 25 / 10 |
| Batch size | 128 |
| Seed | 3407 |
| SCL weight | 0.01 |
| Checkpoint | best validation accuracy |
| Optimiser | Adam lr 0.001, weight_decay 0.0001 |
| Scheduler | InverseTimeLR decay_rate 0.0001 |
| Device / DataLoader workers | cuda / 8 |

**Outcome**

torch 2.14.1+cu130, CUDA 13.0, NVIDIA A10G.
19 epochs, early stopping at epoch 19; best validation accuracy 79.20% at epoch 9.
Validation accuracy by epoch: 1: 73.32, 2: 74.22, 3: 78.55, 4: 78.45, 5: 78.81, 6: 78.82, 7: 78.46, 8: 78.06, 9: 79.2, 10: 79.08, 11: 77.93, 12: 78.42, 13: 78.46, 14: 78.36, 15: 77.29, 16: 77.33, 17: 75.97, 18: 76.4, 19: 77.25.
Duration 0.78 h; estimated cost $1.03 at list prices.

| Test accuracy | Balanced accuracy | AUC (OvR macro) | F1 (macro) |
|---|---|---|---|
| 0.7880 | 0.7880 | 0.9304 | 0.7807 |

| Class | Sensitivity | Specificity | Precision | F1 | AUC (OvR) | Windows |
|---|---|---|---|---|---|---|
| N | 0.9798 | 0.9785 | 0.9579 | 0.9688 | 0.9980 | 20,000 |
| AFIB | 0.8588 | 0.7764 | 0.6576 | 0.7448 | 0.9047 | 20,000 |
| AFL | 0.5253 | 0.9271 | 0.7826 | 0.6287 | 0.8885 | 20,000 |

Confusion matrix (rows true, columns predicted, order N, AFIB, AFL): [19597, 218, 185]; [92, 17175, 2733]; [769, 8725, 10506].
