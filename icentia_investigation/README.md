# icentia_investigation: three-class Icentia11k (N / AFIB / AFL)

MGCNet (the author's GMCNet) trained and tested on Icentia11k with three classes: normal sinus rhythm (N), atrial
fibrillation (AFIB) and atrial flutter (AFL). Everything needed is in this folder. The author's preprocessing,
architecture and training are kept, following the `_authcopy` setup in `BGM_GitHub/new_runs/runs.md`. Only what the
third class and Icentia11k's size require is changed. Vertical flip augmentation is off. Icentia11k beat
annotations are not used: only the N, AFIB and AFL rhythm labels.

Data and outputs live on the Modal Volume `icentia`. Training runs on Modal (`modal_train.py`). Since 8 Dec 2026
every test runs on the Mac (`test.py --local`), to keep Modal costs down.

## Pipeline

| Step | File | Where | Output |
|---|---|---|---|
| 1. Count 10 s windows per class from the rhythm annotations | `count_windows.py` | Mac (zip on the Seagate) | `counts.csv` |
| 2. Cut the windows: every AFIB and AFL window plus as many N, with the zhao2018 grade of each | `convert_npz.py`, `modal_convert.py` | Modal, from PhysioNet's S3 copy | Volume `/npz_3class/pXXXXX.npz` (10,862 files; ECG stored as float16 since 8 Dec 2026, ~84 GiB, see below) |
| 3. Index every window (patient, row, label, grade) and count labels after the quality filter | `build_index.py`, `modal_train.py::index` | Modal | Volume `/index_3class.npz`; `data_split/icentia_3class/label_counts.json` |
| 4. Patient-level folds: 20% test patients shared by all folds, 4-fold CV on the rest | `split_dataset.py` | Mac | `data_split/icentia_3class/fold_{1..4}.json` |
| 5. Train | `train.py`, `modal_train.py` | Modal GPU | Volume `/icentia_runs/{checkpoint,runs,logs}` |
| 6. Test | `test.py --local`, `local_mirror.py` | Mac | `vol_local/icentia_runs/results/<title>/` |

Steps 1–4 are done. Runs are listed in `runs.md`.

Every training run's settings (augmentation with code defaults filled in, sampling, model, optimiser, scheduler,
training settings, GPU and resources, code hashes, Modal call id) and outcome (data sizes, validation accuracy per
epoch, best epoch, test metrics, duration, cost, peak container memory) are kept in `training_report.md`, built from
one record per run in `training_records/`. `modal_train.py` writes the record at launch; `training_report.py` adds the
outcome: training from the Volume log, test metrics from `vol_local/` (or from the Volume for runs tested there
before 8 Dec).

`modal_train.py` deploys the app and starts the run without waiting for it, so the laptop can be closed or switched
off while it runs. The first fold 2 run was launched with `modal run --detach`, which keeps a local process attached
to the run; Modal cancelled the run when that process woke briefly from sleep.

```bash
cd icentia_investigation
~/venvs/iib/bin/python modal_train.py --config configs/bgm_icentia3_fold1.yaml           # train on Modal
~/venvs/iib/bin/modal app logs icentia-train                                              # follow runs live
~/venvs/iib/bin/python test.py --local --config configs/bgm_icentia3_fold1.yaml          # test on the Mac when it ends
~/venvs/iib/bin/python training_report.py                                                 # add outcomes to the report
~/venvs/iib/bin/python understanding/fetch_windows.py --config <config>                   # test windows not cached yet
~/venvs/iib/bin/modal volume get icentia /icentia_runs/logs/bgm_icentia3_fold1.log .       # terminal output
```

**Tests on the Mac.** `test.py --local` maps the config's Volume paths onto this Mac (`local_mirror.py`): the test
windows come from the cache in `understanding/windows/` (all 60,000 test windows of the current configs are there;
`fetch_windows.py --config` copies any others from the Volume on CPU), the index and checkpoint are copied from the
Volume once into `vol_local/` (git-ignored, left out of the Modal image), the device is MPS, and the results go to
`vol_local/icentia_runs/results/<title>/`. A test of 40,000 windows takes about 5 minutes. Checked against the Modal
tests: run 2 fold 1 gives the same accuracy and AUC (0.9898, 0.9985) with no prediction changed (P(AF) within
0.0016); `bgm_cpsc_1_authcopy` changes 3 of 40,000 predictions (accuracy 0.9369 vs 0.9368, P(AF) within 0.02).

**float16 storage.** On 8 Dec 2026 the ECG in every `/npz_3class` file was rewritten as float16 (`modal_float16.py`)
to halve the Volume's storage cost. Every file was checked before it replaced the float32 original (other arrays
identical, error within float16 rounding, relative <= 4.9e-4). `IcentiaDataset` converts the windows to float32 when
it loads them, as before. Runs 2 and 3 and test 1 used the float32 data; runs after 8 Dec use float16, so they are not
bit-for-bit comparable (testing run 2 fold 1 on float16 windows on the Mac moved P(AF) by at most 0.0016 in
all, from the float16 data and MPS together).

Don't run `modal app stop icentia-train` while a run is going: it cancels the run. The deployed app costs nothing
while idle.

Results of the test sets can be explored in `understanding/results_viewer.ipynb` (kernel *Python (iib)*): pick a
training run (e.g. *run 3 - no changes* = folds 1-4 of `configs/bgm_icentia3_fold{1..4}.yaml`), then Overall or a fold,
to see accuracy, AUC, F1, per-class sensitivity / specificity / precision, confusion matrices and ROC curves. The
viewer copies each run's `metrics.json` and `test_predictions.csv` into `understanding/runs/<run>/` the first time,
from `vol_local/` (local tests) or else the Volume, since both keep only a title's latest results. New runs are added to `RUNS` in
`understanding/results_viewer.py`.

Grad-CAM and t-SNE plots for any run: `understanding/explain.ipynb` (functions in `explain.py`; figures saved in
`understanding/figures/<run>/`).

Individual test windows can be browsed in `understanding/segment_viewer.ipynb`. Filter them by correct / wrong, true
class, predicted class, patient and a probability range, and sort by that probability. Each window shows its ECG
(as the model got it, z-scored), the model's spectrogram, the three probabilities, its quality grade and in how many
folds it was misclassified. The ECG of the test windows is copied once from the Volume into
`understanding/windows/` (~300 MB, git-ignored, and left out of the training image like the rest of `understanding/`)
with `~/venvs/iib/bin/python understanding/fetch_windows.py --run "run 3 - no changes"`.

## What is the author's, what changed

| Part | File | Kept from the author | Changed for three classes / Icentia11k |
|---|---|---|---|
| Windows | `convert_npz.py` | 10 s non-overlapping windows, `nk.ecg_clean` on the whole record, labels only for windows entirely inside one rhythm, 250 Hz | Icentia's single lead; AFL kept as a third class |
| Quality filter | `data/dataset.py` | zhao2018 on each window; drop 'Unacceptable' and failed grades | Applied when loading (the npz keep every window and its grade, from neurokit2 0.3.0, which grades as 0.2.13) |
| Augmentation | `data/ecg_augment.py` | Unchanged copy; same settings as the author's configs | `vertical_flip: false` in the configs (the code's default is on) |
| Spectrogram and items | `data/dataset.py` | `_generate_image` and `__getitem__` unchanged: lead 0, 1 s STFT, 0–40 Hz, 128×128 jet | |
| Labels | `data/dataset.py` | | 0 = N, 1 = AFIB, 2 = AFL (author: 1 = AFIB, 0 = rest); binary runs keep N and AFIB (`classes`) |
| Sampling | `data/dataset.py` | | Balanced: `per_class` windows of each class drawn at random per split, at most `max_per_patient` (300) from one patient per class, so a few long recordings do not dominate a class (without the cap, 10% of AFL patients would give 37% of AFL windows). Only the drawn windows are read from the Volume |
| Model | `model/bgm.py` | Unchanged copy | Built with `num_classes: 3` |
| Training | `train.py` | `set_seed`, `load_config`, optimiser, scheduler and `train_model` identical to the author's code: CE + 0.01 × three SupCon losses, best-val-accuracy checkpoint, early stopping | IcentiaDataset; DataLoader workers; device `auto` = cuda/mps/cpu |
| Testing | `test.py` | Author's metrics and output files | Plus balanced accuracy, per-class precision / sensitivity / specificity / F1 / AUC, confusion matrix, and each window's patient, row and grade in `test_predictions.csv` |
| Splits | `split_dataset.py` | Author's `split_dataset.py`: 20% test (KMeans strata), 4-fold StratifiedKFold, seed search until class shares are within 1% | Checks both the AFIB and AFL shares; strata from both ratios |

Settings in `configs/bgm_icentia3_fold{1..4}.yaml`: Adam lr 1e-3, weight decay 1e-4, InverseTimeLR (1e-4), batch
128, 25 epochs, patience 10, SCL weight 0.01, seed 3407, z-score normalisation, augmentation probability 0.5.

Binary runs (N vs AFIB, *run 2 - binary* in the viewers) use `configs/bgm_icentia2_fold{1..4}.yaml`. These are the
same settings with `classes: ["N", "AFIB"]` in each split and `num_classes: 2`. `IcentiaDataset` makes the
three-class draw and drops AFL after it, so every split has exactly the N and AFIB windows of the three-class run
(40,000 / 10,000 / 20,000 per class). Only the AFL class and the output head differ, so the two runs can be compared
window by window. A binary fold trains on 80,000 windows per epoch instead of 120,000.

Test 1 (*test 1 - original on icentia* in the viewers; called test 3 until 11 Dec 2026, when run 1 also
became run 3) tests the original MGCNet checkpoints trained on AFDB and
CPSC2021 (`BGM_GitHub/new_runs/checkpoint`, copied to the Volume `/icentia_runs/checkpoint_original`) on the binary
runs' N and AFIB test windows, without retraining. Configs are in `configs/test1_original_on_icentia/`, one per
checkpoint. It ran on Modal on 8 Dec; a rerun would use `test.py --local --config <config>`.

## Data after the quality filter

| | Windows kept | Patients | Kept of converted |
|---|---|---|---|
| N | 6,764,695 | 10,259 | 88.8% |
| AFIB | 7,198,534 | 733 | 94.5% |
| AFL | 2,391,556 | 505 | 92.0% |

Folds: 2,173 test patients (476k AFL windows); each fold trains on ~6,516 patients (~1.42M AFL) and validates on
~2,172 (~470k AFL). Class shares in every split are within 0.7% of the overall shares.

## Size and cost per fold (A10 on Modal, $1.31/h with 4 CPU cores and 16 GiB)

Configs: 40,000 windows per class for training, 10,000 for validation and 20,000 for testing (the same test windows
in every fold), at most 300 per patient per class. Every AFL and AF patient in a split still contributes.

Benchmark (one epoch of 60,000 windows, fold 1, `configs/bgm_icentia3_benchmark.yaml`):

| GPU | Training | Testing | $/hour | Cost per training epoch (120k windows) |
|---|---|---|---|---|
| A10 (default) | 7.4 batches/s | 17 batches/s | 1.31 | ~$0.05 |
| L4 (`--gpu L4`) | 4.2 batches/s | 11 batches/s | 1.06 | ~$0.07 |

4 cores keep the A10 busy (it ran faster than with 8). Reading the sampled windows the first time a file is read on the
Volume is slow (500 s for 60,000 windows from 6,273 patients); reads of the same files soon after took 67 s.

| `per_class` train / val | Windows per epoch | Time for 25 epochs + reading + test | Cost |
|---|---|---|---|
| **40,000 / 10,000, cap 300 (configs)** | 120k + 30k | ~1.3 h | **~$1.7** |
| 100,000 / 20,000, no cap (first version) | 300k + 60k | ~3 h | ~$4.9 (at the old $1.62/h) |
| All AFL (≈1.42M / 470k) | 4.25M + 1.4M | ~45 h | ~$60+ (needs more memory) |

Early stopping can end a run sooner. Use one GPU type for all runs you compare: the A10 and L4 benchmarks used the same
windows and settings and still ended the epoch with different weights (validation 57.3% vs 68.7%).

## Metrics on a balanced test set

Sensitivity, specificity, balanced accuracy and AUC per class do not depend on the class mix. Precision and F1 do: on
Icentia11k's real mix (93.5% N, 4.8% AFIB, 1.6% AFL) AFL precision would be much lower. Recompute them from the
confusion matrix with the rows reweighted to the real prevalences. A model trained on equal classes also assumes each
class is a third of the data; scale its probabilities to the real class frequencies before using it on real
recordings. `test_predictions.csv` has each window's patient for per-patient results (e.g. the share of AFL patients
with most windows detected), and only ~8% of N windows come from AF / AFL patients, so check N specificity on those
patients separately.
