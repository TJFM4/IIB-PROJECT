# Run log: icentia_investigation

Every data-preparation step, training run and test for the three-class Icentia11k task. Full settings and
results of each training run: `training_report.md`. Outputs are on the Modal
Volume `icentia` (`/icentia_runs/{checkpoint,runs,results,logs}`) unless stated.

Names (renamed 11 Dec 2026 to match the report): **test 1** = the original MGCNet models tested on Icentia11k (was
test 3), **run 2** = binary N vs AFIB (unchanged), **run 3** = three classes, no changes (was run 1). Folders were
renamed with them: `configs/test1_original_on_icentia/`, Volume `/icentia_runs/results/test1_original_on_icentia/`,
`understanding/runs/{test_1_*,run_3_no_changes}/`. Config titles and checkpoints keep their names (`bgm_icentia3_*`:
3 = three classes, `bgm_icentia2_*`: 2 = two classes).

## Data preparation

| Step | Date | Result |
|---|---|---|
| `count_windows.py` on the PhysioNet zip | 6 Dec | `counts.csv`: 541,794 segments, 11,000 patients; N 148,313,208, AFIB 7,619,664, AFL 2,600,002 windows |
| `modal_convert.py` (cap_n 1000, seed 0, neurokit2 0.3.0) | 6–7 Dec | `/npz_3class`: 10,862 patients, N 7,619,664 / AFIB 7,619,664 / AFL 2,600,002; verified against the selection; ~$7 |
| `modal_train.py::index` | 7 Dec | `/index_3class.npz`, `label_counts.json`: 16,354,785 windows kept by the quality filter |
| `split_dataset.py` | 7 Dec | 4 folds + shared test set (2,173 patients); test split seed 0 (0.36% max share deviation), folds seed 9 (0.67%) |
| `modal_float16.py` (ECG stored as float16) | 8 Dec | All 10,862 `/npz_3class` files rewritten with `segments` as float16, each checked before replacing the float32 original (other arrays identical, error within float16 rounding: max relative 4.88e-4); 167.6 -> 84.7 GiB, Volume total 86.3 GiB (~$7.8/month at $0.09/GiB-month, was ~$15.3). 55 CPU containers, 3.3 min. Check: 8,278 cached test windows from 300 random patients read back bit-identical to `understanding/windows/` |

## Training runs

| Title | Date | per_class train / val / test | Epochs | Best val | Acc | Bal. acc | AUC | Notes |
|---|---|---|---|---|---|---|---|---|
| `bgm_icentia3_smoketest` (1) | 7 Dec | 4,000 / 1,000 / 1,000 | 1 | 49.03% | 0.4940 | 0.4940 | 0.7749 | Pipeline check; reads one patient at a time. Train epoch 93 batches in 13 s on A10 |
| `bgm_icentia3_smoketest` (2) | 7 Dec | 4,000 / 1,000 / 1,000 | 1 | 42.50% | 0.4133 | 0.4133 | 0.7251 | Threaded memory-mapped reads: train sample read in 146 s (3,369 patients) |
| `bgm_icentia3_smoketest` (3) | 7 Dec | 4,000 / 1,000 / 1,000 | 1 | 42.50% | 0.4133 | 0.4133 | 0.7251 | Final code (seek + read, 64 threads): train sample read in 25 s. Identical to smoke run 2 |
| `bgm_icentia3_benchmark` (A10) | 7 Dec | 20,000 / 2,000 / 2,000, cap 300 | 1 | 57.30% | 0.5428 | 0.5428 | 0.8140 | 4 cores, 16 GiB: 7.43 batches/s; cold reads: train 497 s (6,273 patients), test 204 s |
| `bgm_icentia3_benchmark` (L4) | 7 Dec | 20,000 / 2,000 / 2,000, cap 300 | 1 | 68.70% | 0.6553 | 0.6553 | 0.8435 | 4 cores, 16 GiB: 4.15 batches/s; warm reads: train 67 s. Overwrote the A10 run's checkpoint and results |
| `bgm_icentia3_fold1` | 7 Dec | 40,000 / 10,000 / 20,000, cap 300 | 19 (early stop) | 79.20%@9 | 0.7880 | 0.7880 | 0.9304 | Run 3. A10, 0.78 h, ~$1.03. Sensitivity N 0.980, AFIB 0.859, AFL 0.525 (44% of AFL predicted AFIB). Train acc 85.6% at epoch 19; val CE rising after epoch 6 |
| `bgm_icentia3_fold2` (1) | 7 Dec | 40,000 / 10,000 / 20,000, cap 300 | 2 (cancelled) | 76.60%@2 | | | Run 3. | Cancelled by Modal at 15:53 during epoch 3 (cancellation signal, not a code error); ~11 min, ~$0.24. Reads: train 45 s, val 5 s |
| `bgm_icentia3_smoketest` (test only) | 7 Dec | - / - / 1,000, cap 300 | - | - | 0.4320 | 0.4320 | 0.7408 | Check of the new launcher (deploy + spawn): launcher exited at once, run finished on Modal (~1 min A10, ~$0.03). Differs from smoke run 3 (0.4133) because the config's test sample now has the 300 cap (964 vs 922 patients) |
| `bgm_icentia3_fold2` (2) | 7 Dec | 40,000 / 10,000 / 20,000, cap 300 | 25 | 79.99%@25 | 0.8014 | 0.8014 | 0.9279 | Run 3. A10, 1.10 h, ~$1.44 (deploy + spawn). Sensitivity N 0.968, AFIB 0.786, AFL 0.651. Best val at the last epoch: stopped by the 25-epoch limit. Epochs 1-2 identical to the cancelled run. Train read 360 s (cold) |
| `bgm_icentia3_fold3` | 7 Dec | 40,000 / 10,000 / 20,000, cap 300 | 25 | 76.94%@17 | 0.7984 | 0.7984 | 0.9271 | Run 3. A10, 0.97 h, ~$1.27. Sensitivity N 0.973, AFIB 0.705, AFL 0.716. Train acc 86.4% at epoch 25 |
| `bgm_icentia3_fold4` | 7 Dec | 40,000 / 10,000 / 20,000, cap 300 | 25 (early stop) | 77.64%@15 | 0.8073 | 0.8073 | 0.9297 | Run 3. A10, 1.02 h, ~$1.33. Sensitivity N 0.977, AFIB 0.750, AFL 0.695. Train acc 85.5% at epoch 25 |
| `bgm_icentia2_smoketest` | 8 Dec | 4,000 / 1,000 / 1,000, cap 300, N and AFIB only | 1 | 51.25% | 0.5095 | 0.5095 | 0.8012 | Binary (run 2) pipeline check: A10, 1.5 min, ~$0.03. Test windows identical (patient, row, label) to the N and AFIB windows of `bgm_icentia3_smoketest`; binary AUC and metrics.json (classes N, AFIB) written by test.py |
| `bgm_icentia2_fold1` | 8 Dec | 40,000 / 10,000 / 20,000, cap 300, N and AFIB only | 23 (early stop) | 99.05%@13 | 0.9898 | 0.9898 | 0.9985 | Run 2 (binary). A10, 0.63 h, ~$0.82. Sensitivity N 0.991, AFIB 0.989 |
| `bgm_icentia2_fold2` | 8 Dec | 40,000 / 10,000 / 20,000, cap 300, N and AFIB only | 25 | 98.59%@21 | 0.9885 | 0.9885 | 0.9993 | Run 2 (binary). A10, 0.68 h, ~$0.89. Sensitivity N 0.991, AFIB 0.986 |
| `bgm_icentia2_fold3` | 8 Dec | 40,000 / 10,000 / 20,000, cap 300, N and AFIB only | 25 | 99.22%@20 | 0.9902 | 0.9902 | 0.9994 | Run 2 (binary). A10, 0.67 h, ~$0.87. Sensitivity N 0.986, AFIB 0.995 |
| `bgm_icentia2_fold4` | 8 Dec | 40,000 / 10,000 / 20,000, cap 300, N and AFIB only | 25 | 99.17%@24 | 0.9901 | 0.9901 | 0.9994 | Run 2 (binary). A10, 0.67 h, ~$0.87. Sensitivity N 0.989, AFIB 0.991 |


### Run 3 - no changes (three classes; called run 1 until 11 Dec): folds 1-4 (configs `bgm_icentia3_fold{1..4}.yaml`, same 20,000-per-class test windows)

| | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean ± SD |
|---|---|---|---|---|---|
| Best val acc | 79.20% | 79.99% | 76.94% | 77.64% | 78.44 ± 1.40% |
| Test acc = balanced acc | 0.7880 | 0.8014 | 0.7984 | 0.8073 | 0.7988 ± 0.0081 |
| AUC (OvR macro) | 0.9304 | 0.9279 | 0.9271 | 0.9297 | 0.9288 ± 0.0015 |
| F1 (macro) | 0.7807 | 0.8007 | 0.7983 | 0.8065 | 0.7966 ± 0.0111 |
| Sensitivity N / AFIB / AFL | 0.980 / 0.859 / 0.525 | 0.968 / 0.786 / 0.651 | 0.973 / 0.705 / 0.716 | 0.977 / 0.750 / 0.695 | 0.974 / 0.775 / 0.647 (SD 0.005 / 0.065 / 0.086) |
| Specificity N / AFIB / AFL | 0.979 / 0.776 / 0.927 | 0.987 / 0.833 / 0.882 | 0.985 / 0.869 / 0.844 | 0.981 / 0.859 / 0.871 | 0.983 / 0.834 / 0.881 |
| AUC N / AFIB / AFL | 0.998 / 0.905 / 0.889 | 0.998 / 0.901 / 0.885 | 0.998 / 0.899 / 0.884 | 0.997 / 0.905 / 0.887 | 0.998 / 0.902 / 0.886 |
| Cost | ~$1.03 | ~$1.44 | ~$1.27 | ~$1.33 | ~$5.07 total |

Summed confusion matrix (rows true N / AFIB / AFL, columns predicted): [77954, 762, 1284]; [252, 61999, 17749];
[2491, 25755, 51754]. N is separated from AF and AFL almost perfectly; the errors are AFIB <-> AFL. The per-class AUCs
are nearly identical across folds (SD 0.002-0.003) while AFIB and AFL sensitivity trade off (AFL predicted as AFIB:
44%, 33%, 26%, 27% of AFL windows): the folds rank windows alike and differ mainly in where the AFIB/AFL boundary
falls. Best validation accuracy did not predict test accuracy (fold 1 had the second-highest validation and the
lowest test score). Training accuracy reached 83-86% against 76-80% validation.

Each smoke run overwrote the previous run's checkpoint and results. Smoke runs 2 and 3 are identical; smoke run 1 differs with the
same training code and the same windows (only the reading code changed), possibly because it ran on a different GPU
host. Not checked: smoke run 1's outputs were overwritten.

### Run 2 - binary (N vs AFIB) against run 3 on the same windows

All 4 binary folds were tested on the same 40,000 windows (20,000 N, 20,000 AFIB): exactly run 3's N and AFIB test
windows (checked: patient, row and label). Run 3 is scored on them two ways: *renormalised* (AFL probability removed,
N vs AFIB by P(AFIB) / (P(N) + P(AFIB)) > 0.5) and *raw* (its three-class prediction).

| | Run 2 binary | Run 3 renormalised | Run 3 raw (AFL counted as AF) |
|---|---|---|---|
| Accuracy | 0.9897 ± 0.0008 | 0.9900 ± 0.0006 | |
| AUC | 0.9992 ± 0.0004 | 0.9993 ± 0.0001 | |
| Sensitivity N | 0.9892 ± 0.0024 | 0.9864 ± 0.0019 | 0.9744 ± 0.0053 |
| Sensitivity AFIB | 0.9901 ± 0.0037 | 0.9936 ± 0.0014 | 0.9969 ± 0.0011 |

Mean ± SD over folds. Per fold, windows right only in the binary run vs only in run 3 (renormalised): 230/219, 156/236,
167/181, 205/178 (McNemar p 0.64, 0.0001, 0.49, 0.18; window-level, so optimistic: windows of one patient are not
independent).

- Removing AFL does not improve N vs AFIB: the three-class model separates them as well as the binary one (AUC 0.9993
  vs 0.9992); the two differ only in where the boundary falls (run 3 slightly more AFIB-leaning).
- What the three-class task costs is all AFIB <-> AFL: run 3 calls 22% of these AFIB windows AFL (13.7-29.1% by fold)
  and 1.6% of N windows AFL. Counting AFL predictions as AF, run 3 flags 99.7% of AFIB windows at 97.4% N specificity.
- 159 windows are wrong in all 4 binary folds (80 N, 79 AFIB) from 56 patients; 88 of them are also wrong in all 4
  run 3 folds (renormalised). p10112 alone gives 52 (true AFIB, predicted N): candidates for a label check in
  `understanding/segment_viewer.ipynb`.
- Cost: 4 folds 2.65 h of A10, ~$3.45 at list prices; 0.63-0.68 h per fold vs 0.78-1.10 h for run 3 (two thirds of
  the windows per epoch).

## Evaluations without training

### Test 1 - original on Icentia (8 Dec; called test 3 until 11 Dec)

The original MGCNet (author's code; the user's runs in `BGM_GitHub/new_runs`) trained on AFDB or CPSC2021, tested
without retraining on run 2's Icentia11k test windows (20,000 N + 20,000 AFIB from the shared test patients; checked
identical to run 2's). Best checkpoint of each fold by Spec (N) on its own test fold: AFDB as in
`trials/icentia_runs/documentation.md` (folds 1, 2, 5 `_afdb_only`, folds 3, 4 `_authcopy`); CPSC by the same rule
(folds 1-3 `_authcopy`, fold 4 seed 143249, fold 5 seed 320601). Checkpoints copied to the Volume
`/icentia_runs/checkpoint_original`; configs `configs/test1_original_on_icentia/<checkpoint>.yaml` (test transform as
in training: 250 Hz, z-score; the CPSC models were trained on 200 Hz resampled to 250); results
`/icentia_runs/results/test1_original_on_icentia/<checkpoint>/`. Model code and spectrogram checked identical to
`BGM_GitHub` (all 10 checkpoints load strictly; images equal on 50 windows). Fully zero-shot: no checkpoint was
selected on Icentia data. 10 A10 containers of ~2-3 min, ~$0.5.

| Checkpoint | Acc | AUC | Spec (N) | Recall (AFIB) | F1 |
|---|---|---|---|---|---|
| `bgm_afdb_1_afdb_only` | 0.9098 | 0.9603 | 0.8404 | 0.9792 | 0.9094 |
| `bgm_afdb_2_afdb_only` | 0.8724 | 0.9204 | 0.8127 | 0.9321 | 0.8720 |
| `bgm_afdb_3_authcopy` | 0.8509 | 0.9308 | 0.8923 | 0.8095 | 0.8507 |
| `bgm_afdb_4_authcopy` | 0.8925 | 0.9523 | 0.8423 | 0.9427 | 0.8922 |
| `bgm_afdb_5_afdb_only` | 0.8718 | 0.9442 | 0.8722 | 0.8713 | 0.8718 |
| AFDB mean ± SD | 0.8795 ± 0.0224 | 0.9416 ± 0.0161 | 0.8520 ± 0.0309 | 0.9070 ± 0.0669 | 0.8792 ± 0.0224 |
| AFDB soft vote (mean P(AF), 0.5) | 0.9220 | 0.9704 | 0.8787 | 0.9654 | |
| `bgm_cpsc_1_authcopy` | 0.9368 | 0.9794 | 0.9365 | 0.9372 | 0.9368 |
| `bgm_cpsc_2_authcopy` | 0.8850 | 0.9487 | 0.9284 | 0.8417 | 0.8848 |
| `bgm_cpsc_3_authcopy` | 0.8636 | 0.9411 | 0.7824 | 0.9447 | 0.8627 |
| `bgm_cpsc_4_authcopy_seed143249` | 0.8988 | 0.9692 | 0.9375 | 0.8601 | 0.8987 |
| `bgm_cpsc_5_authcopy_seed320601` | 0.8625 | 0.9440 | 0.9370 | 0.7879 | 0.8617 |
| CPSC mean ± SD | 0.8893 ± 0.0306 | 0.9565 ± 0.0169 | 0.9044 ± 0.0683 | 0.8743 ± 0.0664 | 0.8889 ± 0.0310 |
| CPSC soft vote | 0.9224 | 0.9764 | 0.9336 | 0.9113 | |
| Run 2 (trained on Icentia), mean of 4 folds | 0.9897 | 0.9992 | 0.9892 | 0.9901 | |

- Trained elsewhere, the models lose ~10 points of accuracy on Icentia (soft votes ~7) and AUC falls from 0.999 to
  0.94-0.96. The loss is mostly in the ranking, not the threshold: even the best threshold per model (chosen on this
  test set, so optimistic) gives balanced accuracy 0.887 ± 0.018 (AFDB) and 0.902 ± 0.028 (CPSC). The best
  thresholds vary from 0.04 to 0.89 between models.
- CPSC models are more specific (Spec (N) 0.904 vs 0.852); AFDB models catch more AFIB (0.907 vs 0.874).
- False AF calls are spread over many patients (AFDB vote: 2,426 N windows from 792 of 2,048 patients, top 5
  patients 3%), so they reflect a general shift on Icentia sinus rhythm rather than a few bad recordings. Missed
  AFIB is concentrated: the top 5 of 141 AFIB patients give 31-35% of misses (p10573 in both sets).
- N windows of AF patients are harder for the CPSC vote (Spec 0.870 vs 0.935 for other patients; 424 such windows).
- Spec (N) per AFDB fold is 0.01-0.06 above the 97-patient pilot (`trials/icentia_runs`, 15,015 windows): 0.840 /
  0.813 / 0.892 / 0.842 / 0.872 vs 0.831 / 0.757 / 0.874 / 0.807 / 0.857.
- In the viewers: *test 1 - original on icentia (AFDB models)* and *(CPSC models)*.

### Soft votes (8 Dec)

Soft vote = mean of the fold models' probabilities on the shared test windows (binary: P(AF) > 0.5; three-class:
argmax). No leak: no fold model saw the test patients.

| | Models | Acc | AUC | F1 (AF) | Prec (AF) | Recall (AF) | Spec (N) |
|---|---|---|---|---|---|---|---|
| Test 1, AFDB-trained | 5 | 0.9220 | 0.9704 | 0.9253 | 0.8884 | 0.9654 | 0.8787 |
| Test 1, CPSC-trained | 5 | 0.9224 | 0.9764 | 0.9216 | 0.9321 | 0.9113 | 0.9336 |
| Run 2 (binary) | 4 | 0.9913 | 0.9993 | 0.9914 | 0.9907 | 0.9920 | 0.9907 |
| Run 3, N and AFIB windows, AFL probability removed | 4 | 0.9923 | 0.9996 | 0.9923 | 0.9894 | 0.9952 | 0.9893 |

Run 3 on its AFIB and AFL test windows (20,000 + 20,000), N probability removed, AFL positive (P(AFL) / (P(AFIB) +
P(AFL)) > 0.5; Spec = AFIB kept as AFIB, Recall = AFL sensitivity). Added 11 Dec:

| | Acc | AUC | Spec (AFIB) | Recall (AFL) |
|---|---|---|---|---|
| Folds 1 / 2 / 3 / 4 | 0.7106 / 0.7301 / 0.7244 / 0.7390 | 0.8122 / 0.8053 / 0.8022 / 0.8118 | 0.8614 / 0.7867 / 0.7068 / 0.7512 | 0.5599 / 0.6735 / 0.7418 / 0.7268 |
| Mean ± SD | 0.7260 ± 0.0119 | 0.8079 ± 0.0049 | 0.7765 ± 0.0653 | 0.6755 ± 0.0825 |
| Soft vote | 0.7489 | 0.8330 | 0.8051 | 0.6926 |

The AUC (0.81) is low next to N vs AFIB (0.999): the folds cannot rank AFIB and AFL windows well, so no threshold
fixes it. 1.5-2.2% of these windows were called N by the three-class argmax.

Run 3 (three classes, 60,000 windows), soft vote of 4 folds: accuracy 0.8170 (fold mean 0.7988 ± 0.0081), AUC (OvR
macro) 0.9389 (0.9288), F1 (macro) 0.8157 (0.7966); sensitivity N 0.9802, AFIB 0.8042, AFL 0.6667 (fold means 0.974 /
0.775 / 0.647); confusion matrix (rows true N, AFIB, AFL): [[19605, 155, 240], [37, 16083, 3880], [552, 6114, 13334]].

### Explainability for run 3 (11 Dec)

`understanding/explain.py` / `explain.ipynb`: Grad-CAM (method as `tools/infrastructure/visual.py`: BatchNorm before the
last ReLU of each branch, eval mode, per-window scaling) and t-SNE of the 128-d penultimate features, for any run in
the viewers. Run on the Mac (CPU) from the cached test windows; recomputed probabilities match
`test_predictions.csv` within 0.01. Figures in `understanding/figures/run_3_no_changes/`: Grad-CAM examples of fold 4
(4 random windows each of N→N, AFIB→AFIB, AFL→AFL, AFL→AFIB, AFIB→AFL), the spectrogram Grad-CAM by frequency (200
windows per group, fold 4) and t-SNE of all 4 folds (500 test windows per class). ~6 min.

| Silhouette (128-d, standardised) | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|
| N / AFIB / AFL | 0.332 | 0.273 | 0.301 | 0.290 |
| N / AFIB | 0.636 | 0.588 | 0.583 | 0.573 |
| N / AFL | 0.575 | 0.532 | 0.555 | 0.531 |
| AFIB / AFL | 0.156 | 0.131 | 0.139 | 0.136 |

- N forms its own cluster in every fold; AFIB and AFL overlap, with a cleaner AFL sub-cluster and a shared region
  where most errors sit. A small AFL group sits next to the N cluster in folds 2-4 (the ~2% of AFL called N).
- Spectrogram attention (fold 4): correct AFIB windows are explained by 0-7 Hz (peak ~3.5 Hz, nothing above 10 Hz);
  AFL→AFIB errors have the same profile. Correct AFL and AFIB→AFL windows draw on a broad 3-10 Hz band (the
  flutter-wave range) plus 15-40 Hz. The mean power spectra of all five groups are nearly identical, so the model
  separates them by local time-frequency patterns, not by the average spectrum.

### Tests on the Mac (8 Dec)

From 8 Dec every test runs on the Mac (`test.py --local`, `local_mirror.py`); Modal only trains. Check against the Modal
tests (float32 data, A10) with the cached float16 windows on MPS, same 40,000 windows:

| Checkpoint | Acc Mac / Modal | AUC Mac / Modal | Predictions changed | Max \|P(AF) difference\| | Time on the Mac |
|---|---|---|---|---|---|
| `bgm_icentia2_fold1` (run 2) | 0.9898 / 0.9898 | 0.9985 / 0.9985 | 0 | 0.0016 | ~5 min |
| `bgm_cpsc_1_authcopy` (test 1) | 0.9369 / 0.9368 | 0.9794 / 0.9794 | 3 | 0.020 | ~5 min |

