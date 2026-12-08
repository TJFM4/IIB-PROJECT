"""Training for the three-class Icentia11k task (N / AFIB / AFL): the author's train.py (BGM_GitHub/train.py).

Unchanged from the author: set_seed, load_config, the optimiser and scheduler (Adam, InverseTimeLR, ...), and
train_model (cross-entropy + scl_weight x the three supervised contrastive losses, validation every epoch, the
best-validation-accuracy checkpoint, early stopping after `patience` epochs without improvement, TensorBoard logs).
Changed: the dataset is IcentiaDataset (data/dataset.py) with labels 0 = N, 1 = AFIB, 2 = AFL (or only the config's
dataset.<split>.classes, e.g. N and AFIB for the binary runs); GMCNet is built with model.num_classes; relative paths in the config are taken from this folder; device 'auto' picks cuda, then mps,
then cpu; the DataLoader can use worker processes (training.num_workers) to make the spectrograms in parallel;
tqdm updates every 60 s when the output is not a terminal (Modal logs).

Usage: python train.py --config configs/bgm_icentia3_fold1.yaml
"""
import argparse
import os
import sys
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm as _tqdm
import random
import numpy as np
import time

from data.dataset import IcentiaDataset
from data.ecg_augment import ECGAugment

HERE = os.path.dirname(os.path.abspath(__file__))
class tqdm(_tqdm):
    """tqdm (with tqdm.write), updating every 60 s when the output is not a terminal (Modal logs)."""
    def __init__(self, *args, **kwargs):
        if not sys.stdout.isatty():
            kwargs.setdefault('mininterval', 60)
        super().__init__(*args, **kwargs)


def resolve(path):
    """Config paths: absolute as given, relative ones from this folder."""
    return path if os.path.isabs(path) else os.path.join(HERE, path)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(config_path="config.yaml"):
    """加载 YAML 配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def get_model(config):
    """GMCNet (model/bgm.py, the author's model, unchanged) with model.num_classes outputs."""
    model_name = config['model']['name']
    if model_name != 'bgm':
        raise ValueError(f"Unsupported model: {model_name}")
    from model.bgm import GMCNet
    return GMCNet(num_classes=config['model']['num_classes'])


def get_optimizer(model, config):
    """根据配置创建优化器"""
    optim_type = config['optimizer']['type']
    params = config['optimizer']['params']

    if optim_type == 'Adam':
        return optim.Adam(model.parameters(), **params)
    elif optim_type == 'SGD':
        return optim.SGD(model.parameters(), **params)
    elif optim_type == 'AdamW':
        return optim.AdamW(model.parameters(), **params)
    else:
        raise ValueError(f"Unsupported optimizer: {optim_type}")


def get_scheduler(optimizer, config):
    """根据配置创建学习率调度器"""
    sched_type = config['scheduler']['type']
    params = config['scheduler']['params']

    if sched_type == 'StepLR':
        return optim.lr_scheduler.StepLR(optimizer, **params)
    elif sched_type == 'ReduceLROnPlateau':
        return optim.lr_scheduler.ReduceLROnPlateau(optimizer, **params)
    elif sched_type == 'CosineAnnealingLR':
        T_max = params.get('T_max', 25)  # 默认 0.0001
        eta_min = params.get('eta_min', 0.000001)
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max, eta_min)
    elif sched_type == 'InverseTimeLR':
        # 实现: lr = initial_lr / (1 + decay_rate * epoch)
        # 注意：initial_lr 来自 optimizer，decay_rate 从 params 传入
        decay_rate = params.get('decay_rate', 0.0001)  # 默认 0.0001
        last_epoch = params.get('last_epoch', -1)

        def lr_lambda(epoch):
            return 1.0 / (1 + decay_rate * epoch)  # 缩放因子

        return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda, last_epoch)
    else:
        raise ValueError(f"Unsupported scheduler: {sched_type}")


def get_dataset(config, part):
    """IcentiaDataset for config['dataset'][part] ('train', 'val' or 'test'), with config['augmentation'][part]."""
    data_cfg = config['dataset'][part]
    transform = ECGAugment(**config['augmentation'][part])
    return IcentiaDataset(
        split_dir=resolve(data_cfg['split_dir']),
        data_dir=resolve(data_cfg['data_dir']),
        index_path=resolve(data_cfg['index_path']),
        split=data_cfg['split'],
        fold=data_cfg['fold'],
        per_class=data_cfg.get('per_class'),
        max_per_patient=data_cfg.get('max_per_patient'),
        drop_unacceptable=data_cfg.get('drop_unacceptable', True),
        sample_seed=data_cfg.get('sample_seed', 0),
        transform=transform,
        classes=data_cfg.get('classes'),
    )


def get_dataloader(config, is_train=True, part=None):
    """DataLoader as the author's (shuffle and drop_last for training only), with optional worker processes."""
    part = part or ('train' if is_train else 'val')
    dataset = get_dataset(config, part)
    workers = config['training'].get('num_workers', 0)
    return DataLoader(
        dataset,
        batch_size=config['training']['batch_size'],
        shuffle=is_train,
        drop_last=is_train,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )


def _fmt_parts(parts):
    """'intra_time 1.23, intra_freq 4.56, inter_modal 7.89' for the epoch log line."""
    return ', '.join(f'{k} {v:.4f}' for k, v in parts.items())


def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, writer, config):
    """训练主循环"""
    best_accuracy = 0.0
    num_epochs = config['training']['num_epochs']
    save_dir = config['logging']['checkpoint_dir']
    save_path = os.path.join(save_dir, f"{config['title']}.pth")
    os.makedirs(save_dir, exist_ok=True)

    patience = config['training'].get('patience', 10)  # 等待多少个 epoch 没提升就停止
    early_stop_counter = 0
    early_stopping = False

    lam = config['training'].get('scl_weight', 0.0)

    selection = config['training'].get('selection')

    # 无验证集时的配置检查
    if val_loader is None and selection != "last":
        raise ValueError("Best-epoch selection needs a validation set: add dataset.val or set training.selection: 'last'")
    if val_loader is None and isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
        raise ValueError("ReduceLROnPlateau needs a validation loss: add dataset.val or use another scheduler")

    for epoch in range(num_epochs):

        if early_stopping:
            break

        model.train()
        running_ce = 0.0
        running_scl = 0.0
        running_parts = {}      # unweighted SCL parts: intra_time, intra_freq, inter_modal
        running_loss = 0.0
        correct_preds = 0
        total_preds = 0

        with tqdm(train_loader, desc=f'Epoch {epoch + 1}/{num_epochs}', unit='batch') as t:
            for ecgs,imgs, labels in t:
                ecgs,imgs, labels = ecgs.to(device), imgs.to(device), labels.to(device)

                optimizer.zero_grad()
                outputs,total_scl,scl_losses = model(ecgs,imgs,labels,True,True,True)
                ce = criterion(outputs, labels)
                loss = ce + lam*total_scl
                # loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                running_ce += ce.item()
                running_scl += float(total_scl)
                for k, v in scl_losses.items():
                    running_parts[k] = running_parts.get(k, 0.0) + float(v)
                _, predicted = torch.max(outputs, 1)
                correct_preds += (predicted == labels).sum().item()
                total_preds += labels.size(0)

                accuracy = 100 * correct_preds / total_preds
                t.set_postfix(loss=running_loss / (t.n + 1), ce=running_ce / (t.n + 1),
                              scl=running_scl / (t.n + 1), accuracy=accuracy)

        # 训练指标
        epoch_loss = running_loss / len(train_loader)
        epoch_ce = running_ce / len(train_loader)
        epoch_scl = running_scl / len(train_loader)
        epoch_parts = {k: v / len(train_loader) for k, v in running_parts.items()}
        epoch_accuracy = 100 * correct_preds / total_preds

        # 验证
        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            val_ce = 0.0
            val_scl = 0.0
            val_parts = {}
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for ecgs,imgs, labels in val_loader:
                    ecgs,imgs, labels = ecgs.to(device), imgs.to(device), labels.to(device)
                    outputs,total_scl,scl_losses = model(ecgs,imgs,labels,True,True,True)
                    ce = criterion(outputs, labels)
                    loss = ce + lam*total_scl
                    # loss = criterion(outputs, labels)
                    val_loss += loss.item()
                    val_ce += ce.item()
                    val_scl += float(total_scl)
                    for k, v in scl_losses.items():
                        val_parts[k] = val_parts.get(k, 0.0) + float(v)
                    _, predicted = torch.max(outputs, 1)
                    val_correct += (predicted == labels).sum().item()
                    val_total += labels.size(0)

            val_accuracy = 100 * val_correct / val_total
            val_loss = val_loss / len(val_loader)
            val_ce = val_ce / len(val_loader)
            val_scl = val_scl / len(val_loader)
            val_parts = {k: v / len(val_loader) for k, v in val_parts.items()}

        # 更新学习率
        if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_loss)
        else:
            scheduler.step()

        # 打印日志
        tqdm.write(f'Epoch [{epoch+1}/{num_epochs}] Train: total {epoch_loss:.4f} = CE {epoch_ce:.4f} '
           f'+ {lam} x SCL {epoch_scl:.4f} ({_fmt_parts(epoch_parts)}), acc {epoch_accuracy:.2f}%')
        if val_loader is not None:
            tqdm.write(f'Epoch [{epoch+1}/{num_epochs}] Valid: total {val_loss:.4f} = CE {val_ce:.4f} '
           f'+ {lam} x SCL {val_scl:.4f} ({_fmt_parts(val_parts)}), acc {val_accuracy:.2f}%')

        # TensorBoard 记录
        writer.add_scalar('Loss/train', epoch_loss, epoch + 1)
        writer.add_scalar('LossCE/train', epoch_ce, epoch + 1)
        writer.add_scalar('LossSCL/train', epoch_scl, epoch + 1)
        for k, v in epoch_parts.items():
            writer.add_scalar(f'SCL_{k}/train', v, epoch + 1)
        writer.add_scalar('Accuracy/train', epoch_accuracy, epoch + 1)
        if val_loader is not None: 
            writer.add_scalar('Loss/valid', val_loss, epoch + 1)
            writer.add_scalar('LossCE/valid', val_ce, epoch + 1)
            writer.add_scalar('LossSCL/valid', val_scl, epoch + 1)
            for k, v in val_parts.items():
                writer.add_scalar(f'SCL_{k}/valid', v, epoch + 1)
            writer.add_scalar('Accuracy/valid', val_accuracy, epoch + 1)
        writer.add_scalar('Learning Rate', optimizer.param_groups[0]['lr'], epoch + 1)

        # 保存最优模型
        if selection != "last":
            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy
                torch.save(model.state_dict(), save_path)
                tqdm.write(f"Best model saved: {save_path}, Accuracy: {best_accuracy:.2f}%")
                early_stop_counter = 0  # 重置计数器
            else:
                early_stop_counter += 1
                tqdm.write(f"Early stopping counter: {early_stop_counter}/{patience}")

                # if early_stop_counter >= patience and epoch+1 >= 20:
                if early_stop_counter >= patience:
                    tqdm.write(f"Early stopping triggered after {epoch + 1} epochs.")
                    early_stopping = True

    if selection == 'last':
        torch.save(model.state_dict(), save_path)
        print("Training completed.")

    else:
        print(f"Training completed. Best validation accuracy: {best_accuracy:.2f}%")


def parse_args():
    parser = argparse.ArgumentParser(description="ECG Classification Training")
    parser.add_argument('--config', type=str, required=True, help='Path to the config file (YAML)')
    return parser.parse_args()


def pick_device(device_config):
    if device_config != 'auto':
        return torch.device(device_config)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


if __name__ == '__main__':
    args = parse_args()

    config = load_config(args.config)
    print(f"Loaded config from: {args.config}")
    for k in ('tensorboard_dir', 'checkpoint_dir', 'result_dir'):
        config['logging'][k] = resolve(config['logging'][k])

    seed = config['training']['seed']
    set_seed(seed)
    print(f'Random seed set to {seed}')

    device = pick_device(config['training']['device'])
    print(f'Using device: {device}')
    print(f"torch {torch.__version__} | CUDA {torch.version.cuda} | GPU "
          f"{torch.cuda.get_device_name(0) if device.type == 'cuda' else device.type}")

    train_loader = get_dataloader(config, is_train=True)
    if 'val' in config['dataset']:
        val_loader = get_dataloader(config, is_train=False)
        print(f'Validation set size: {len(val_loader.dataset)}')
    else:
        val_loader = None

    print(f'Train set size: {len(train_loader.dataset)}')

    model = get_model(config)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = get_optimizer(model, config)
    scheduler = get_scheduler(optimizer, config)

    log_dir = os.path.join(config['logging']['tensorboard_dir'], config['title'])
    writer = SummaryWriter(log_dir)

    train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, writer, config)

    writer.close()
