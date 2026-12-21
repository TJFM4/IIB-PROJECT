# Run log

Every training run, test and evaluation I have done. All future runs write here as well.

The author's downloaded outputs (`bgm_afdb_N`, `bgm_cpsc_*`, ablations, TensorBoard logs from `dsserver` and `model`) stay in `BGM_GitHub/runs`, `BGM_GitHub/checkpoint` and `BGM_GitHub/results` and are not listed here.

## Layout

| Folder | Contents |
|---|---|
| `runs/<title>/` | TensorBoard event files (`tensorboard --logdir new_runs/runs`) |
| `checkpoint/<title>.pth` | Best-validation-accuracy weights saved by `train.py` |
| `results/<title>/` | `test.py` output: `metrics.json`, `classification_report.txt`, `test_predictions.csv`, `predictions.npz` |
| `logs/` | Terminal output of batch runs |

Configs write here via `logging` paths: `./new_runs/...` in `BGM_GitHub/config/bgm/bgm_afdb_N.yaml` (run from `BGM_GitHub/`), and absolute `.../BGM_GitHub/new_runs/...` in `MGCNet-Research/config/`.

## Conventions

- **Title suffixes:** `_authcopy` = author's January code and config (only data paths, device and SCL weight edited). `_oldcpsc` = validated on the neurokit2 0.2.13 CPSC2021 set. `_authexact` = author's December 2025 code and configs. No suffix = my MGCNet-Research pipeline ("Mine").
- **Metrics:** class 1 = AF. Spec (N) = recall on N = true specificity with AF positive. `test.py`'s "specificity_avg" is balanced accuracy and is not reported here.
- **Best val** = best CPSC2021 validation accuracy (%) @ epoch; this is the checkpoint that is tested.
- **Hardware:** all runs on MacBook Pro, MPS, seed 3407, batch 128, 25 epochs max, early stopping patience 10.

## Data versions

| Data | Version | Used by |
|---|---|---|
| AFDB (`BGM_GitHub/afdb_dataset/data`) | Author's segments (download, Dec 2025). 9 records have ECG1/ECG2 swapped. | All runs |
| CPSC2021 old (`cpsc2021_dataset/data_nk0213`) | Author's `segment_CPSC2021.py` under neurokit2 0.2.13: 140,312 segments | Runs before 29 Oct 22:48 |
| CPSC2021 corrected (`cpsc2021_dataset/data`) | Same script under neurokit2 0.2.12 + numpy 1.26: 137,010 segments, matches author's `label_counts.json` per case | Runs after 29 Oct 22:48 |

Details: `MGCNet-Research/MDs/AFDB_data_audit.md`.

## Training runs (AFDB five-fold, tested on the AFDB fold)

| Title | Finished | Code / config | CPSC | lr | SCL λ | Epochs | Best val | Acc | AUC | F1 | Prec | Recall | Spec (N) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `bgm_afdb_1` | 24 Oct | Mine | old | 1e-3 | 0.01 | 19 | 91.86@9 | 0.9866 | 0.9990 | 0.9821 | 0.9891 | 0.9751 | 0.9936 |
| `bgm_afdb_2` | 24 Oct | Mine | old | 1e-3 | 0.01 | 25 | 93.72@25 | 0.8644 | 0.8956 | 0.8443 | 0.7367 | 0.9887 | 0.7908 |
| `bgm_afdb_2_ce` | 25 Oct | Mine | old | 1e-3 | 0 | 20 | 86.07@10 | 0.8590 | 0.9411 | 0.8323 | 0.7462 | 0.9408 | 0.8105 |
| `bgm_afdb_3` | 24 Oct | Mine | old | 1e-3 | 0.01 | 25 | 91.45@21 | 0.8662 | 0.9811 | 0.7941 | 0.9775 | 0.6686 | 0.9903 |
| `bgm_afdb_4` | 26 Oct | Mine | old | 1e-4 | 0.01 | 25 | 89.61@18 | 0.8748 | 0.9740 | 0.8156 | 0.9497 | 0.7147 | 0.9761 |
| `bgm_afdb_5` | 26 Oct | Mine | old | 1e-4 | 0.01 | 25 | 94.72@19 | 0.9359 | 0.9897 | 0.9083 | 0.9369 | 0.8813 | 0.9666 |
| `bgm_afdb_1_authcopy_oldcpsc` | 28 Oct | authcopy | old | 1e-3 | 0.01 | 19 | 91.86@9 | 0.9866 | 0.9990 | 0.9821 | 0.9891 | 0.9751 | 0.9936 |
| `bgm_afdb_2_authcopy_oldcpsc` | 29 Oct | authcopy | old | 1e-3 | 0.01 | 25 | 93.72@25 | 0.8644 | 0.8956 | 0.8443 | 0.7367 | 0.9887 | 0.7908 |
| `bgm_afdb_3_authcopy_oldcpsc` | 29 Oct | authcopy | old | 1e-3 | 0.01 | 25 | 91.45@21 | 0.8662 | 0.9811 | 0.7941 | 0.9775 | 0.6686 | 0.9903 |
| `bgm_afdb_4_authcopy_oldcpsc` | 29 Oct | authcopy | old | 1e-3 | 0.01 | 17 | 86.93@7 | 0.9335 | 0.9862 | 0.9099 | 0.9577 | 0.8665 | 0.9758 |
| `bgm_afdb_5_authcopy_oldcpsc` | 29 Oct | authcopy | old | 1e-3 | 0.01 | 20 | 94.86@10 | 0.8737 | 0.9988 | 0.7875 | 1.0000 | 0.6494 | 1.0000 |
| `bgm_afdb_2_authcopy` | 30 Oct | authcopy | corrected | 1e-3 | 0.01 | 25 | 91.56@19 | 0.8153 | 0.8890 | 0.7623 | 0.7309 | 0.7965 | 0.8264 |
| `bgm_afdb_3_authcopy` | 30 Oct | authcopy | corrected | 1e-3 | 0.01 | 21 | 87.48@11 | 0.8278 | 0.9704 | 0.7161 | 0.9833 | 0.5631 | 0.9940 |
| `bgm_afdb_4_authcopy` | 30 Oct | authcopy | corrected | 1e-3 | 0.01 | 25 | 88.27@21 | 0.9161 | 0.9805 | 0.8825 | 0.9639 | 0.8138 | 0.9808 |
| `bgm_afdb_1_authcopy` | 2 Nov | authcopy | corrected | 1e-3 | 0.01 | 18 | 91.74@8 | 0.9928 | 0.9998 | 0.9904 | 0.9898 | 0.9910 | 0.9938 |
| `bgm_afdb_5_authcopy` | 2 Nov | authcopy | corrected | 1e-3 | 0.01 | 22 | 94.74@12 | 0.8993 | 0.9993 | 0.8378 | 0.9994 | 0.7212 | 0.9997 |

Author's saved results, for reference (`BGM_GitHub/results/bgm_afdb_N`): accuracy 0.9989, 0.9817, 0.9858, 0.9748, 0.9980.

Notes:
- Mine and authcopy are bit-identical where the settings match (folds 1–3, old CPSC): MPS training is deterministic and the code paths are equivalent.
- Folds 4–5 "Mine" used lr 1e-4, the value in the author's last logged fold-4/5 runs. Authcopy uses 1e-3 for all folds, as in the paper.
- `_authcopy_oldcpsc` folds 2–4 checkpoints were overwritten by the corrected-CPSC reruns. Only their results and TensorBoard logs survive.
- Old fold 1 and 5 authcopy checkpoints are kept as `bgm_afdb_{1,5}_authcopy_oldcpsc.pth`.
- `bgm_afdb_1_authcopy` vs the author's 17 Dec 03:25 run (the one that produced `bgm_afdb_1.pth`), same corrected CPSC fold-1 val set (21,320): mine peaks at 91.74% @ epoch 8 and stops at 18 epochs; the author's peaks at 93.05% @ epoch 12 and stops at 22. The curves differ from epoch 1 (77.28% vs 79.25%), so the gap comes from MPS-vs-CUDA dropout RNG / floating point and library versions, not from data. Test accuracy 0.9928 vs the author's 0.9989.
- `bgm_afdb_5_authcopy`: AUC 0.9993 but recall 0.72. The ranking is near-perfect and the default 0.5 threshold is too conservative for AF on this fold (same pattern as `_oldcpsc` fold 5).

## Training runs (CPSC2021 five-fold, tested on the CPSC fold)

Configs: `replication_trials/authcopy_cpsc/bgm_cpsc_N.yaml`. Train on the CPSC2021 (corrected) fold-N train cases, validate on the AFDB fold-N val records, test on the CPSC2021 fold-N val cases. Here **Best val** = best AFDB validation accuracy (%) @ epoch. `vertical_flip` is not set, so it defaults to on.

| Title | Finished | Code / config | lr | SCL λ | Epochs | Best val | Acc | AUC | F1 | Prec | Recall | Spec (N) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `bgm_cpsc_1_authcopy` | 18 Nov | authcopy | 1e-3 | 0.01 | 25 | 99.70@16 | 0.9718 | 0.9971 | 0.9617 | 0.9673 | 0.9562 | 0.9810 |
| `bgm_cpsc_2_authcopy` | 19 Nov | authcopy | 1e-3 | 0.01 | 25 | 93.99@23 | 0.9617 | 0.9948 | 0.9438 | 0.9243 | 0.9641 | 0.9605 |
| `bgm_cpsc_3_authcopy` | 20 Nov | authcopy | 1e-3 | 0.01 | 25 | 97.60@17 | 0.9114 | 0.9828 | 0.8826 | 0.8057 | 0.9759 | 0.8780 |
| `bgm_cpsc_4_authcopy` (attempt 1, seed 3407) | 21 Nov | authcopy | 1e-3 | 0.01 | 12 (early stop) | 96.59@2 | 0.7807 | 0.8880 | 0.6686 | 0.7236 | 0.6213 | 0.8688 |
| `bgm_cpsc_5_authcopy` | 21 Nov | authcopy | 1e-3 | 0.01 | 21 (early stop) | 97.65@11 | 0.8747 | 0.9476 | 0.8139 | 0.8200 | 0.8079 | 0.9090 |
| `bgm_cpsc_4_authcopy` (attempt 2, seed 2) | 22 Nov | authcopy, `authcopy_seeds/bgm_cpsc_4_authcopy_seed2.yaml` | 1e-3 | 0.01 | 19 (early stop) | 95.41@9 | 0.8939 | 0.9132 | 0.8601 | 0.8105 | 0.9163 | 0.8815 |
| `bgm_cpsc_4_authcopy_seed963198` | 23 Nov | authcopy, `authcopy_seeds/bgm_cpsc_4_authcopy_seed963198.yaml` (random seed) | 1e-3 | 0.01 | 17 (early stop) | 94.64@7 | 0.8788 | 0.9265 | 0.8535 | 0.7491 | 0.9917 | 0.8164 |
| `bgm_cpsc_5_authcopy_seed320601` | 23 Nov | authcopy, `authcopy_seeds/bgm_cpsc_5_authcopy_seed320601.yaml` (random seed) | 1e-3 | 0.01 | 18 (early stop) | 96.87@8 | 0.8978 | 0.9535 | 0.8346 | 0.9250 | 0.7603 | 0.9684 |
| `bgm_cpsc_4_authcopy_seed291501` | 24 Nov | authcopy, `authcopy_seeds/bgm_cpsc_4_authcopy_seed291501.yaml` (random seed) | 1e-3 | 0.01 | 18 (early stop) | 92.97@8 | 0.8978 | 0.9179 | 0.8705 | 0.7928 | 0.9651 | 0.8605 |
| `bgm_cpsc_4_authcopy_seed143249` | 25 Nov | authcopy, `authcopy_seeds/bgm_cpsc_4_authcopy_seed143249.yaml` (random seed) | 1e-3 | 0.01 | 24 (early stop) | 95.86@14 | 0.8983 | 0.9349 | 0.8646 | 0.8219 | 0.9120 | 0.8907 |

**Random-seed reruns (22 Nov 21:56 – 23 Nov 07:31, log `logs/authcopy_cpsc_folds45_random.log`):** fold 4 at seed 963198 scores below seed 2 on accuracy and Spec (N), so seed 2 (`bgm_cpsc_4_authcopy`) stays fold 4's best on both. Fold 5 at seed 320601 scores above seed 3407 on accuracy (0.8978 vs 0.8747) and Spec (N) (0.9684 vs 0.9090), but its recall falls to 0.76. Fold 4 is worse at every seed tried: the best AFDB validation accuracy is reached by epoch 2–9 and does not pick a checkpoint that transfers to the CPSC test cases.

**Fold 4, seed 291501 (24 Nov 00:24 – 05:11, log `logs/authcopy_cpsc_fold4_seed291501.log`):** accuracy 0.8978, the best fold-4 accuracy so far (seed 2: 0.8939), but its Spec (N) of 0.8605 is below seed 2's 0.8815. AUC 0.9179 is in line with the other fold-4 seeds (0.89–0.93). Its first ~3 minutes were spent waiting for iCloud to download 164 offloaded data files.

**Fold 4, seed 143249 (24 Nov 21:23 – 25 Nov 03:50, log `logs/authcopy_cpsc_fold4_seed143249.log`):** the best fold-4 seed on every CPSC test metric except recall: accuracy 0.8983, AUC 0.9349, Spec (N) 0.8907. Its best AFDB validation epoch (14) is the latest of any fold-4 seed. Across the five fold-4 seeds, accuracy ranges from 0.7807 to 0.8983 and none comes near the other folds (0.91–0.97), so fold 4's gap does not come from the seed.

**Fold 4 rerun (21 Nov 22:54 – 22 Nov 04:02):** the seed-2 config kept the title `bgm_cpsc_4_authcopy`, so it overwrote attempt 1's checkpoint (`checkpoint/bgm_cpsc_4_authcopy.pth`, now attempt 2's, saved 22 Nov 01:19) and results (`results/bgm_cpsc_4_authcopy/`, now attempt 2's). Attempt 1 survives only as the row above and its TensorBoard file (both event files are in `runs/bgm_cpsc_4_authcopy/`). Attempt 2 is the first run with CE / SCL / SCL-part losses in TensorBoard. Its AFDB validation loss swings between 0.32 and 0.84 from epoch to epoch while the training loss falls smoothly.

Five-fold mean ± std (mine): Acc 0.9001 ± 0.0774, AUC 0.9621 ± 0.0459, F1 0.8541 ± 0.1188, Spec (N) 0.9195 ± 0.0497. Author: Acc 0.9801 ± 0.0047, AUC 0.9979 ± 0.0011. Fold 4's checkpoint is from epoch 2 (AFDB val peaked early, then early stopping after 10 more epochs), which likely explains its low CPSC scores. Folds 4–5 ran from `~/venvs/iib` before the CE/SCL loss logging was added, so their TensorBoard files only have the total loss.

Author's saved results, for reference (`BGM_GitHub/results/bgm_cpsc_N`): accuracy 0.9813, 0.9824, 0.9816, 0.9836, 0.9718. Fold 1 in full: AUC 0.9984, F1 0.9748, Prec 0.9719, Recall 0.9777, Spec (N) 0.9834.

## Evaluations without training

| Results folder | Date | Checkpoint | Test set | Acc | AUC | F1 | Prec | Recall | Spec (N) | Purpose |
|---|---|---|---|---|---|---|---|---|---|---|
| `author1_on_physionet/bgm_afdb_1` | 25 Oct | Author's `bgm_afdb_1.pth` | PhysioNet 2017 N + A, 10 s windows (18,244: 15,851 N / 2,393 AF) | 0.8670 | 0.9411 | 0.6339 | 0.4960 | 0.8780 | 0.8653 | Generalisation to an unseen dataset |
| `check_author1_on_afdb1` | 31 Oct | Author's `bgm_afdb_1.pth` | AFDB fold 1 (12,186) | 0.9989 | 1.0000 | 0.9985 | 0.9978 | 0.9991 | 0.9987 | Local inference reproduces the author's saved fold-1 result exactly |
| `check_author1_on_cpsc1` | 31 Oct | Author's `bgm_afdb_1.pth` | Corrected CPSC2021 fold-1 val (21,320) | 0.9305 | 0.9819 | 0.9070 | 0.8987 | 0.9153 | 0.9394 | Identify the run that made the checkpoint |

`check_author1_on_cpsc1` equals the author's 17 Dec 03:25 log at its best epoch (12, 93.049%). The checkpoint therefore came from the January pipeline (CPSC validation, InverseTimeLR, lr 1e-3, SCL 0.01, 128×128 spectrograms).

### Zero-shot AFDB → CPSC2021 (17 Nov)

AFDB-trained checkpoints tested with `test.py` on all 105 corrected CPSC2021 cases (137,010 windows: 89,570 N / 47,440 AF), the same test set as the author's `test_ga.py` cross-dataset results (`BGM_GitHub/results/bgm_afdb_cpsc_N`). Split: `preprocess/data_split/cpsc2021_zeroshot/fold_1.json` (all cases under `val`). Results: `results/afdb_zeroshot_cpsc/<checkpoint>/`, each with the `config.yaml` used; `summary.csv` holds the table below. Log: `logs/afdb_zeroshot_cpsc.log`.

"CPSC val fold" = the CPSC fold used to pick the checkpoint's best epoch during training. Those 21 cases are part of this test set, so only the `_afdb_only` checkpoints (no validation set) are fully zero-shot. "Acc (84)" excludes those 21 cases.

| Checkpoint | CPSC val fold | Acc | AUC | Spec (N) | Recall | Prec | Acc (84) | Author `bgm_afdb_cpsc_N` acc |
|---|---|---|---|---|---|---|---|---|
| `bgm_afdb_1_afdb_only` | none | 0.9253 | 0.9693 | 0.9176 | 0.9399 | 0.8580 | | 0.9107 |
| `bgm_afdb_2_afdb_only` | none | 0.8719 | 0.9400 | 0.8621 | 0.8906 | 0.7737 | | 0.6951 |
| `bgm_afdb_3_afdb_only` | none | 0.8933 | 0.9399 | 0.8887 | 0.9020 | 0.8111 | | 0.9148 |
| `bgm_afdb_4_afdb_only` | none | 0.9250 | 0.9716 | 0.8968 | 0.9782 | 0.8339 | | 0.9072 |
| `bgm_afdb_5_afdb_only` | none | 0.8805 | 0.9459 | 0.9182 | 0.8093 | 0.8397 | | 0.9190 |
| `bgm_afdb_3_authcopy` | 3 | 0.8936 | 0.9567 | 0.9210 | 0.8419 | 0.8495 | 0.8982 | 0.9148 |
| `bgm_afdb_4_authcopy` | 4 | 0.9297 | 0.9748 | 0.9359 | 0.9181 | 0.8835 | 0.9411 | 0.9072 |
| `bgm_afdb_5_authcopy_oldcpsc` | 5 (old CPSC) | 0.9141 | 0.9676 | 0.9466 | 0.8526 | 0.8943 | 0.9057 | 0.9190 |
| `bgm_afdb_4_authcopy_seed2` | 4 | 0.9016 | 0.9567 | 0.8997 | 0.9051 | 0.8270 | 0.9077 | 0.9072 |
| `bgm_afdb_5` | 5 (old CPSC) | 0.8969 | 0.9595 | 0.8821 | 0.9250 | 0.8060 | 0.8856 | 0.9190 |
| `author/bgm_afdb_1` (author's checkpoint) | 1 | 0.9107 | 0.9664 | 0.9010 | 0.9290 | 0.8325 | 0.9070 | 0.9107 |

- The author's `bgm_afdb_1.pth` gives 0.9107, equal to the author's saved `bgm_afdb_cpsc_1`, so this setup reproduces theirs.
- Mean accuracy of the five `_afdb_only` checkpoints: 0.8992 (author: 0.8694, or 0.9129 without fold 2).
- Removing the validation cases changes accuracy by −0.011 to +0.011, so the leak is small.
- Six cases account for 43–57% of all errors in every `_afdb_only` run: 46 (2,749 N), 100 (1,738 N, misclassified as AF by all five models), 71 (3,155 AF), 43 (4,819 N), 91 (2,619 AF), 2 (1,792 N).

### Zero-shot CPSC2021 → AFDB (23 Nov)

CPSC-trained checkpoints tested with `test.py` on all 23 AFDB records of the author's segments (`afdb_dataset/data`, 58,771 windows: 36,718 N / 22,053 AF). This is the same test set as the author's `BGM_GitHub/results/bgm_cpsc_afdb_N` (same support in their classification reports). Split: `preprocess/data_split/bihaf_zeroshot/fold_1.json` (all records under `val`, sorted). Results: `results/cpsc_zeroshot_afdb/<checkpoint>/`, each with its `config.yaml`. `per_checkpoint.csv` and `summary.csv` hold the tables below. The soft-vote probabilities are in `ensemble_authcopy.npz` and `ensemble_best_seed.npz`. Log: `logs/cpsc_zeroshot_afdb.log`.

Each CPSC model picked its best epoch on the AFDB fold-k val records, which are part of this test set. "Acc (18)" excludes those 5 records.

| Checkpoint | Acc | AUC | F1 | Prec | Recall | Spec (N) | Acc (18) | Author `bgm_cpsc_afdb_N` acc |
|---|---|---|---|---|---|---|---|---|
| `bgm_cpsc_1_authcopy` | 0.9601 | 0.9940 | 0.9454 | 0.9729 | 0.9194 | 0.9846 | 0.9505 | 0.9695 |
| `bgm_cpsc_2_authcopy` | 0.9410 | 0.9881 | 0.9188 | 0.9507 | 0.8889 | 0.9723 | 0.9414 | 0.9620 |
| `bgm_cpsc_3_authcopy` | 0.9478 | 0.9875 | 0.9325 | 0.9070 | 0.9594 | 0.9409 | 0.9400 | 0.9434 |
| `bgm_cpsc_4_authcopy` (seed 2) | 0.8995 | 0.9711 | 0.8648 | 0.8731 | 0.8567 | 0.9252 | 0.8918 | 0.9403 |
| `bgm_cpsc_5_authcopy` | 0.9097 | 0.9747 | 0.8767 | 0.8990 | 0.8554 | 0.9423 | 0.8920 | 0.9507 (`_5_origin`) |
| `bgm_cpsc_4_authcopy_seed963198` | 0.8943 | 0.9686 | 0.8734 | 0.7933 | 0.9715 | 0.8479 | 0.8869 | |
| `bgm_cpsc_5_authcopy_seed320601` | 0.8687 | 0.9543 | 0.8131 | 0.8724 | 0.7613 | 0.9331 | 0.8422 | |
| `bgm_cpsc_4_authcopy_seed291501` (25 Nov) | 0.8903 | 0.9590 | 0.8570 | 0.8389 | 0.8759 | 0.8990 | 0.8847 | |
| `bgm_cpsc_4_authcopy_seed143249` (25 Nov) | 0.8983 | 0.9657 | 0.8566 | 0.9090 | 0.8100 | 0.9513 | 0.8897 | |

Five-fold mean ± std and soft-voting ensembles (soft vote = mean P(AF) of the five fold models, threshold 0.5; "leave-out" = each record averaged only over the 4 models that did not validate on it, so it is fully zero-shot):

| | Acc | AUC | F1 | Prec | Recall | Spec (N) |
|---|---|---|---|---|---|---|
| Mine, folds 1–5 `_authcopy`, mean | 0.9316 ± 0.0259 | 0.9831 ± 0.0097 | 0.9076 ± 0.0352 | 0.9205 ± 0.0405 | 0.8960 ± 0.0442 | 0.9531 ± 0.0245 |
| Mine, best CPSC seed (fold 5 = seed 320601), mean | 0.9234 ± 0.0382 | 0.9790 ± 0.0162 | 0.8949 ± 0.0551 | 0.9152 ± 0.0454 | 0.8772 ± 0.0750 | 0.9512 ± 0.0258 |
| Author (`bgm_cpsc_afdb_{1–4}`, `_5_origin`), mean | 0.9532 ± 0.0123 | 0.9891 ± 0.0055 | 0.9367 ± 0.0169 | 0.9493 ± 0.0164 | 0.9248 ± 0.0246 | 0.9703 ± 0.0097 |
| Soft vote, `_authcopy` | 0.9580 | 0.9920 | 0.9432 | 0.9569 | 0.9299 | 0.9749 |
| Soft vote, `_authcopy`, leave-out | 0.9466 | 0.9884 | 0.9277 | 0.9438 | 0.9120 | 0.9674 |
| Soft vote, best seed | 0.9500 | 0.9901 | 0.9320 | 0.9523 | 0.9125 | 0.9725 |
| Soft vote, best seed, leave-out | 0.9345 | 0.9849 | 0.9104 | 0.9359 | 0.8862 | 0.9635 |

- The soft vote (0.9580) beats every single model and the author's five-fold mean (0.9532). Fully zero-shot (leave-out) it gives 0.9466, about 0.015 above my mean.
- Fold 5 seed 320601 is the best fold-5 model on CPSC (0.8978) but the worst here (0.8687), so the "best seed" set chosen on CPSC test scores does worse on AFDB.
- Three records give 65% of the soft-vote errors: 06995 (589 of 3,664), 08215 (567 of 3,652, mostly AF; one of the flutter records), and 07859 (446 of 3,506, all AF; one of the 9 records with swapped leads in the author's files).

### Zero-shot AFDB / CPSC2021 → Icentia11k N vs AFIB (8 Dec)

The best checkpoint of each fold by Spec (N) (AFDB: folds 1, 2, 5 `_afdb_only`, 3, 4 `_authcopy`; CPSC: folds 1-3
`_authcopy`, fold 4 seed 143249, fold 5 seed 320601) tested on Icentia11k's 20,000 N + 20,000 AFIB test windows of
`icentia_investigation` (run on Modal; details and per-checkpoint table in `icentia_investigation/runs.md`, *Test 1*; called test 3 until 11 Dec).
Mean ± SD: AFDB acc 0.8795 ± 0.0224, AUC 0.9416 ± 0.0161, Spec (N) 0.8520; CPSC acc 0.8893 ± 0.0306, AUC 0.9565 ±
0.0169, Spec (N) 0.9044. Soft votes: 0.9220 (AFDB), 0.9224 (CPSC). A model trained on Icentia gets 0.9897.

## Error analysis

2 Nov: errors per record for the corrected-CPSC `_authcopy` folds. Rows of `test_predictions.csv` are mapped to records by concatenating `fold_N.json["val"]` in order, which is the loader's order with `shuffle=False`. Worst record per fold:

| Fold | Record | Errors (share of fold) | Error rate | Type | Notes |
|---|---|---|---|---|---|
| 1 | 08378 | 42 / 88 (48%) | 2.6% | 32 FN, 10 FP | Scattered, borderline (median P(AF) 0.41) |
| 2 | 06995 | 1,437 / 2,626 (55%) | 39% | 1,413 FP | Long confident runs (median P(AF) 0.96). 07859 adds 1,036 FN (39%) |
| 3 | 08215 | 2,104 / 2,200 (96%) | 58% | all FN | Long confident runs (median P(AF) 0.03). ECG channels swapped |
| 4 | 04936 | 529 / 612 (86%) | 16% | 522 FN | Shorter runs (≤20 windows) |
| 5 | 07162 | 1,218 / 1,238 (98%) | 54% | all FN | 100% AF record, errors spread in short runs |

Records with swapped channels (ch0 = ECG2): 07859, 08215.

## Polarity (flip) test

16 Nov: each checkpoint re-run on its own AFDB test fold with every window multiplied by −1 (the spectrogram is unchanged by this). No training. Original-polarity accuracy reproduces the saved `metrics.json` for all 11 checkpoints. Output: `results/flip_test/` (`afdb_flip_fold{1..5}.csv` = P(AF) per window for both polarities, `afdb_flip_summary.csv`, `afdb_flip_per_record.csv`).

Flip in training: `_authcopy` and no-suffix runs used the author's `ecg_augment.py`, which flips each training window with probability 0.5. `_afdb_only` runs (3–4 Nov) were trained with `vertical_flip: false` (switch added in commit `e6ff752`), no validation set and `selection: "last"`.

| Checkpoint | Flip in training | Acc | Acc flipped | Spec (N) | Spec flipped | Recall | Recall flipped |
|---|---|---|---|---|---|---|---|
| `bgm_afdb_1_afdb_only` | off | 0.9989 | 0.9080 | 0.9989 | 0.8530 | 0.9987 | 0.9993 |
| `bgm_afdb_1_authcopy` | on | 0.9928 | 0.9932 | 0.9938 | 0.9946 | 0.9910 | 0.9908 |
| `bgm_afdb_2_afdb_only` | off | 0.9475 | 0.6675 | 0.9231 | 0.4738 | 0.9888 | 0.9945 |
| `bgm_afdb_2_authcopy` | on | 0.8153 | 0.8538 | 0.8264 | 0.8202 | 0.7965 | 0.9105 |
| `bgm_afdb_3_afdb_only` | off | 0.9458 | 0.5287 | 0.9216 | 0.6067 | 0.9844 | 0.4044 |
| `bgm_afdb_3_authcopy` | on | 0.8278 | 0.8439 | 0.9940 | 0.9921 | 0.5631 | 0.6080 |
| `bgm_afdb_4_afdb_only` | off | 0.8833 | 0.7567 | 0.9680 | 0.7356 | 0.7494 | 0.7901 |
| `bgm_afdb_4_authcopy` | on | 0.9161 | 0.9279 | 0.9808 | 0.9774 | 0.8138 | 0.8496 |
| `bgm_afdb_5` | on | 0.9359 | 0.9407 | 0.9666 | 0.9770 | 0.8813 | 0.8764 |
| `bgm_afdb_5_afdb_only` | off | 0.8441 | 0.7007 | 1.0000 | 0.7788 | 0.5673 | 0.5621 |
| `bgm_afdb_5_authcopy` | on | 0.8993 | 0.9150 | 0.9997 | 0.9997 | 0.7212 | 0.7645 |

- Checkpoints trained without flipping depend on polarity: accuracy falls by 9 to 42 points when the test windows are flipped. Checkpoints trained with flipping change by at most 4 points.
- Largest per-record gains from flipping in the flip-trained checkpoints: 07859 (fold 2, recall 0.705 → 0.878), 07162 (fold 5 authcopy, 0.460 → 0.546), 08215 (fold 3, 0.285 → 0.360). The low recall on folds 3 and 5 is therefore not mainly a polarity effect.
- Same test on Icentia11k for the five zero-shot checkpoints, on a sample of 15,015 windows (up to 150 per class per patient; `results/flip_test/icentia_zeroshot_flip.csv`): flipping does not improve any of them overall. Spec (N) original → flipped: fold 1 `_afdb_only` 0.831 → 0.650, fold 2 `_afdb_only` 0.757 → 0.579, fold 3 `_authcopy` 0.874 → 0.869, fold 4 `_authcopy` 0.807 → 0.851, fold 5 `_afdb_only` 0.857 → 0.742.

## Aborted runs

| Title | Date | Reason |
|---|---|---|
| `bgm_afdb_1_authexact` | 30–31 Oct | Author's December 2025 code and configs (validation = AFDB test fold, CosineAnnealing, 256×256 spectrograms). Needs about 18 GB per step at batch 128, more than the Mac's 16 GB, so it swapped at about 108 s per batch. Stopped partway through epoch 1. No checkpoint or results; `runs/` holds an empty event file. |
| `bgm_cpsc_2_authcopy` | 18 Nov | Stopped by hand during epoch 8, about 1 h 50 min in (best AFDB val so far 73.43% @ 6). Not tested. Checkpoint and TensorBoard folder deleted, and its output removed from the log. |

## Logs

| File | Contents |
|---|---|
| `logs/authcopy_nk0212_folds234.log` | Authcopy folds 2–4, corrected CPSC (30 Oct) |
| `logs/authexact_folds12345.log` | Aborted authexact fold 1 (30–31 Oct) |
| `logs/authcopy_nk0212_folds15.log` | Authcopy folds 1 and 5, corrected CPSC (1 Nov 22:43 – 2 Nov 03:59) |
| `logs/authcopy_cpsc_folds1.log` | CPSC-trained authcopy fold 1 (17 Nov evening – 18 Nov 06:52) |
| `logs/authcopy_cpsc_fold2.log` | CPSC-trained authcopy fold 2, rerun (18 Nov 23:38 – 19 Nov 06:17) |
| `logs/authcopy_cpsc_folds45.log` | CPSC-trained authcopy folds 4 and 5 (20 Nov 20:34 – 21 Nov 05:45) |
| `logs/authcopy_cpsc_fold3.log` | CPSC-trained authcopy fold 3 (20 Nov 00:20 – 07:14), run from `~/venvs/iib` after `.venv` imports hung on iCloud |
| `logs/authcopy_cpsc_fold4_seed2.log` | CPSC-trained authcopy fold 4 rerun, seed 2, written as `bgm_cpsc_4_authcopy` (21 Nov 22:54 – 22 Nov 04:02) |
| `logs/authcopy_cpsc_fold4_seed143249.log` | CPSC-trained authcopy fold 4, random seed 143249 (24 Nov 21:23 – 25 Nov 03:50) |
| `logs/authcopy_cpsc_fold4_seed291501.log` | CPSC-trained authcopy fold 4, random seed 291501 (24 Nov 00:24 – 05:11) |
| `logs/cpsc_zeroshot_afdb.log` | Zero-shot CPSC2021 → AFDB tests of the seven CPSC checkpoints (23 Nov 13:10 – 13:31) |
| `logs/authcopy_cpsc_folds45_random.log` | CPSC-trained authcopy folds 4 and 5, random seeds 963198 and 320601 (22 Nov 21:56 – 23 Nov 07:31) |
