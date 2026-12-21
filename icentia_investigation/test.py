"""Testing for the three-class Icentia11k task: the author's test.py (BGM_GitHub/test.py) for N / AFIB / AFL.

As the author's: loads <checkpoint_dir>/<title>.pth, runs the test split without augmentation, and saves
metrics.json, classification_report.txt, test_predictions.csv and predictions.npz (labels and the time / frequency
features) under <result_dir>/<title>/. The author's multi-class metrics are kept: accuracy, macro F1 / precision /
recall, one-vs-rest macro AUC, specificity per class and averaged.
Added for three classes: balanced accuracy, per-class precision, sensitivity, specificity, F1 and one-vs-rest AUC,
and the confusion matrix (rows = true, columns = predicted); test_predictions.csv also gives each window's patient,
row in the patient's npz and zhao2018 grade, for per-patient analysis.

Usage (since 8 Dec 2026 tests run on the Mac, not on Modal):
  ~/venvs/iib/bin/python test.py --local --config configs/bgm_icentia3_fold1.yaml
--local maps the config's Volume paths onto this Mac (local_mirror.py): the test windows come from the cache in
understanding/windows (fetch_windows.py --config adds missing ones), the checkpoint and index are copied from the
Volume once, and the results go to vol_local/icentia_runs/results/<title>/.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from torch.utils.data import DataLoader
from tqdm import tqdm

from train import get_dataset, get_model, load_config, pick_device, resolve

QUALITY = ('Excellent', 'Barely acceptable', 'Unacceptable', 'Failed')


def main():
    parser = argparse.ArgumentParser(description="ECG Classification Testing")
    parser.add_argument('--config', type=str, required=True, help='Path to the config file (YAML)')
    parser.add_argument('--local', action='store_true',
                        help='run on this Mac: Volume paths mapped by local_mirror.py (cached windows, checkpoint '
                             'downloaded once, results written to vol_local/)')
    args = parser.parse_args()
    config = load_config(args.config)
    print(f"Loaded config from: {args.config}")
    if args.local:
        import local_mirror
        volume_config = config
        config = local_mirror.localize(config)
        local_mirror.ensure(volume_config['dataset']['test']['index_path'])
        local_mirror.ensure(f"{volume_config['logging']['checkpoint_dir']}/{config['title']}.pth")

    device = pick_device(config['training']['device'])
    print(f'Using device: {device}')

    test_dataset = get_dataset(config, 'test')
    workers = config['training'].get('num_workers', 0)
    test_loader = DataLoader(test_dataset, batch_size=config['training']['batch_size'], shuffle=False,
                             drop_last=False, num_workers=workers, pin_memory=torch.cuda.is_available())
    print(f"Test set size: {len(test_dataset)}")

    model = get_model(config).to(device)
    checkpoint_path = os.path.join(resolve(config['logging']['checkpoint_dir']), f"{config['title']}.pth")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    print(f"Model weights loaded from {checkpoint_path}")

    all_labels, all_probs, all_t, all_f = [], [], [], []
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    with torch.no_grad():
        for ecgs, imgs, labels in tqdm(test_loader, desc="Testing", unit="batch", mininterval=60):
            ecgs, imgs, labels = ecgs.to(device), imgs.to(device), labels.to(device)
            outputs, t, f = model(ecgs, imgs)
            total_loss += criterion(outputs, labels).item()
            all_probs.append(torch.softmax(outputs, dim=1).cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_t.append(t.cpu().numpy())
            all_f.append(f.cpu().numpy())

    avg_loss = total_loss / len(test_loader)
    y_true = np.concatenate(all_labels)
    y_prob = np.concatenate(all_probs)
    y_pred = y_prob.argmax(axis=1)
    names = list(test_dataset.class_names)
    classes = list(range(len(names)))
    if config['model']['num_classes'] != len(names):
        raise ValueError(f"model.num_classes is {config['model']['num_classes']} but the test set has {names}")

    accuracy = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='macro', labels=classes, zero_division=0)
    precision = precision_score(y_true, y_pred, average='macro', labels=classes, zero_division=0)
    recall = recall_score(y_true, y_pred, average='macro', labels=classes, zero_division=0)
    balanced = balanced_accuracy_score(y_true, y_pred)
    if len(classes) == 2:                       # sklearn wants one score column for two classes; same value as ovr
        auc = roc_auc_score(y_true, y_prob[:, 1])
    else:
        auc = roc_auc_score(y_true, y_prob, multi_class='ovr', labels=classes)
    cm = confusion_matrix(y_true, y_pred, labels=classes)

    per_class = {}
    for c, name in zip(classes, names):
        tp = cm[c, c]
        fn = cm[c].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = cm.sum() - tp - fn - fp
        prec = tp / (tp + fp) if tp + fp else 0.0
        sens = tp / (tp + fn) if tp + fn else 0.0
        per_class[name] = {
            'precision': float(prec),
            'sensitivity': float(sens),
            'specificity': float(tn / (tn + fp)) if tn + fp else 0.0,
            'f1': float(2 * prec * sens / (prec + sens)) if prec + sens else 0.0,
            'auc_ovr': float(roc_auc_score(y_true == c, y_prob[:, c])) if 0 < (y_true == c).sum() < len(y_true) else None,
            'support': int(cm[c].sum()),
        }
    specificity_list = [per_class[n]['specificity'] for n in names]
    avg_specificity = float(np.mean(specificity_list))
    report = classification_report(y_true, y_pred, labels=classes, target_names=names, digits=4, zero_division=0)
    cm_text = pd.DataFrame(cm, index=[f'true {n}' for n in names], columns=[f'pred {n}' for n in names]).to_string()
    per_class_text = pd.DataFrame(per_class).T.to_string(float_format=lambda x: f'{x:.4f}')

    summary = (f"Loss: {avg_loss:.4f}\nAccuracy: {accuracy:.4f}\nBalanced accuracy: {balanced:.4f}\n"
               f"AUC (one-vs-rest, macro): {auc:.4f}\nF1 Score (macro): {f1:.4f}\nPrecision (macro): {precision:.4f}\n"
               f"Recall / Sensitivity (macro): {recall:.4f}\nSpecificity (avg): {avg_specificity:.4f}\n")
    print("\n" + "=" * 50 + "\nTEST RESULTS\n" + "=" * 50)
    print(summary + "-" * 50)
    print("Per class:\n" + per_class_text + "\n")
    print("Confusion matrix (rows = true, columns = predicted):\n" + cm_text + "\n")
    print("Classification Report:\n" + report + "=" * 50)

    result_dir = os.path.join(resolve(config['logging']['result_dir']), config['title'])
    os.makedirs(result_dir, exist_ok=True)

    results_df = pd.DataFrame({
        'label': y_true,
        'prediction': y_pred,
        'patient': [f'p{p:05d}' for p in test_dataset.patient],
        'row': test_dataset.row,
        'quality': np.array(QUALITY)[test_dataset.quality],
    })
    for i in range(y_prob.shape[1]):
        results_df[f'prob_class_{i}'] = y_prob[:, i]
    results_df.to_csv(os.path.join(result_dir, 'test_predictions.csv'), index=False)
    print(f"Predictions saved to {os.path.join(result_dir, 'test_predictions.csv')}")

    metrics = {
        'classes': names,
        'loss': float(avg_loss),
        'accuracy': float(accuracy),
        'balanced_accuracy': float(balanced),
        'auc': float(auc),
        'f1_score': float(f1),
        'precision': float(precision),
        'recall': float(recall),
        'sensitivity': float(recall),
        'specificity_avg': avg_specificity,
        'specificity_per_class': specificity_list,
        'per_class': per_class,
        'confusion_matrix': cm.tolist(),
    }
    with open(os.path.join(result_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=4)

    with open(os.path.join(result_dir, 'classification_report.txt'), 'w') as f:
        f.write("Test Results\n" + summary + "\nPer class:\n" + per_class_text + "\n\nConfusion matrix "
                "(rows = true, columns = predicted):\n" + cm_text + "\n\nClassification Report:\n" + report)
    print(f"Metrics and report saved to {result_dir}")

    np.savez_compressed(os.path.join(result_dir, 'predictions.npz'), labels=y_true,
                        t=np.concatenate(all_t), f=np.concatenate(all_f))


if __name__ == '__main__':
    main()
