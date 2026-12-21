"""Report of the settings and results of every training run: training_report.md, rebuilt from one JSON record per
run in training_records/.

A record is written when a run is launched (modal_train.py's launch calls new_record): the config as given, the
augmentation actually applied (ECGAugment's code defaults filled in where the config does not set a value), sampling,
model, optimiser, scheduler, training settings, GPU and resources, a hash of each code file and the Modal call id.
Running this script adds the outcome from the run's log and metrics.json on the Modal Volume: data sizes, versions and
GPU, validation accuracy per epoch, best epoch, early stopping, test metrics, duration and estimated cost. A run that
Modal cancelled or that failed without a traceback (e.g. its time limit) is found from its call id.

Usage (from icentia_investigation/):
  ~/venvs/iib/bin/python training_report.py            # fill in finished runs from the Volume, rebuild the report
  ~/venvs/iib/bin/python training_report.py --render   # rebuild the report from the records only
"""
import argparse
import datetime as dt
import glob
import hashlib
import inspect
import json
import os
import re
import subprocess
import sys
import tempfile

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
RECORDS = os.path.join(HERE, 'training_records')
REPORT = os.path.join(HERE, 'training_report.md')
MODAL = os.path.expanduser('~/venvs/iib/bin/modal')
CODE = ['train.py', 'test.py', 'data/dataset.py', 'data/ecg_augment.py', 'model/bgm.py', 'modal_train.py']
# Modal list prices on 7 Dec 2026 (modal billing rates), $ per hour
RATES = {'gpu': {'A10': 0.99, 'A10G': 0.99, 'L4': 0.74, 'T4': 0.54, 'A100': 2.19, 'A100-40GB': 2.19,
                 'A100-80GB': 2.69, 'L40S': 1.99}, 'cpu_core': 0.0473, 'mem_gib': 0.008}
FIXED = """Fixed in the code for every run (see README.md; a change shows in the code hashes of a run):
- Model: GMCNet (`model/bgm.py`, the author's), supervised-contrastive temperature 0.1.
- Loss: cross-entropy + `scl_weight` x (intra-time + intra-frequency + inter-modal supervised contrastive losses).
- Checkpoint: the epoch with the best validation accuracy; early stopping after `patience` epochs without improvement.
- Input: 10 s at 250 Hz, lead 0; spectrogram |STFT| (1 s Hann window, 50% overlap), 0-40 Hz, dB clipped at -80,
  128x128, 'jet' colours. Augmentation order: amplitude scaling, vertical flip, time zoom in/out, time warp, time mask,
  Gaussian noise, each with probability `prob`, then z-score.
- Data: zhao2018 'Unacceptable' and failed windows dropped; labels 0 = N, 1 = AFIB, 2 = AFL; balanced draw of
  `per_class` windows per class with at most `max_per_patient` per patient per class. With `classes` (e.g. N, AFIB),
  the draw is the three-class one and the other classes are dropped after it; labels follow the order of `classes`."""


def _now():
    return dt.datetime.now().astimezone().isoformat(timespec='seconds')


def code_hashes():
    return {f: hashlib.sha1(open(os.path.join(HERE, f), 'rb').read()).hexdigest()[:10] for f in CODE
            if os.path.exists(os.path.join(HERE, f))}


def effective_augmentation(aug):
    """ECGAugment's defaults with the config's values on top: what each split actually used."""
    sys.path.insert(0, HERE)
    from data.ecg_augment import ECGAugment
    defaults = {k: v.default for k, v in inspect.signature(ECGAugment.__init__).parameters.items() if k != 'self'}
    out = {}
    for split, cfg in aug.items():
        eff = {**defaults, **cfg}
        if eff['prob'] == 0:   # no augmentation is applied: only resampling and normalisation matter
            eff = {k: eff[k] for k in ('target_fs', 'original_fs', 'prob', 'norm_type')}
        out[split] = eff
    return out


def new_record(config_path, gpu, cpu, memory_mb):
    """Record of a run being launched; saved to training_records/<title>_<time>.json. Returns its path."""
    with open(os.path.join(HERE, config_path)) as f:
        cfg = yaml.safe_load(f)
    launched = _now()
    rec = {'title': cfg['title'], 'config_path': config_path, 'launched': launched, 'status': 'launched',
           'resources': {'gpu': gpu, 'cpu_cores': cpu, 'memory_gib': memory_mb / 1024},
           'code': code_hashes(), 'config': cfg, 'augmentation_effective': effective_augmentation(cfg['augmentation']),
           'outcome': {}}
    os.makedirs(RECORDS, exist_ok=True)
    path = os.path.join(RECORDS, f"{cfg['title']}_{launched[:19].replace(':', '').replace('-', '')}.json")
    with open(path, 'w') as f:
        json.dump(rec, f, indent=1)
    return path


def set_fields(path, **fields):
    """Set fields of a record (e.g. call_id, status, note)."""
    with open(path) as f:
        rec = json.load(f)
    rec.update(fields)
    with open(path, 'w') as f:
        json.dump(rec, f, indent=1)


def call_state(call_id):
    """State of a run started with spawn, from Modal: ('running' | 'done' | 'cancelled' | 'failed' | 'unknown', message)."""
    import modal
    try:
        modal.FunctionCall.from_id(call_id).get(timeout=0)
        return 'done', ''
    except TimeoutError:                         # built-in TimeoutError: no output yet, queued or running
        return 'running', ''
    except modal.exception.OutputExpiredError:   # Modal keeps results for a limited time
        return 'unknown', ''
    except Exception as e:                       # the run's exception: cancelled, failed, time limit, ...
        msg = f'{type(e).__name__}: {e}'
        return ('cancelled' if 'cancel' in msg.lower() else 'failed'), msg


def _started_after(out, launched):
    """Whether a parsed log section began after the record's launch (log times are UTC). The Volume log of a title
    is appended to by every run of it, so until a rerun writes its own section the latest one is an earlier run's."""
    if 'started' not in out:
        return False
    started = dt.datetime.fromisoformat(out['started']).replace(tzinfo=dt.timezone.utc)
    return started >= dt.datetime.fromisoformat(launched)


def _volume_get(remote, local):
    r = subprocess.run([MODAL, 'volume', 'get', '--force', 'icentia', remote, local], capture_output=True, text=True)
    return r.returncode == 0 and os.path.exists(local)


def parse_log(text):
    """Outcome of the most recent run in a log (the Volume log of a title is appended to by every rerun)."""
    start = text.rfind('=== train.py')
    text = text[start:] if start >= 0 else text
    lines = text.replace('\r', '\n').split('\n')
    out = {'epochs': [], 'data': {}}
    for ln in lines:
        if m := re.match(r'=== (train|test)\.py .*  (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)', ln):
            out.setdefault('started', m.group(2))
        elif m := re.match(r'=== done  (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)', ln):
            out['ended'] = m.group(1)
        elif m := re.match(r'\[IcentiaDataset\] (\w+) fold \d+: ([\d,]+) windows from ([\d,]+) patients \| (.*?)( \| read in (\d+) s)?$', ln):
            out['data'][m.group(1)] = {'windows': int(m.group(2).replace(',', '')), 'patients': int(m.group(3).replace(',', '')),
                                       'classes': m.group(4), 'read_s': int(m.group(6)) if m.group(6) else None}
        elif m := re.match(r'Epoch \[(\d+)/\d+\] Train: .*acc ([\d.]+)%', ln):
            out['epochs'].append({'epoch': int(m.group(1)), 'train_acc': float(m.group(2))})
        elif (m := re.match(r'Epoch \[(\d+)/\d+\] Valid: total ([\d.]+) .*acc ([\d.]+)%', ln)) and out['epochs']:
            out['epochs'][-1].update(val_loss=float(m.group(2)), val_acc=float(m.group(3)))
        elif m := re.match(r'Best model saved: .*Accuracy: ([\d.]+)%', ln):
            out['best_val_acc'] = float(m.group(1))
            out['best_epoch'] = out['epochs'][-1]['epoch'] if out['epochs'] else None
        elif m := re.match(r'Early stopping triggered after (\d+) epochs', ln):
            out['early_stopped_at'] = int(m.group(1))
        elif m := re.match(r'=== peak container memory: ([\d.]+) GiB.*?(?:, ([\d.]+) GiB resident)?; requested', ln):
            out['peak_memory_gib'] = float(m.group(1))
            if m.group(2):
                out['peak_rss_gib'] = float(m.group(2))
        elif m := re.match(r'torch (\S+) \| CUDA (\S+) \| GPU (.+)$', ln):
            out['versions'] = {'torch': m.group(1), 'cuda': m.group(2), 'gpu_name': m.group(3)}
        elif 'Traceback' in ln or re.search(r'\.py failed \(exit', ln):
            out['error'] = True
    return out


def update(path):
    """Fill in a record's outcome from the run's log and metrics.json on the Volume."""
    with open(path) as f:
        rec = json.load(f)
    if rec['status'] in ('finished', 'failed', 'cancelled'):      # cancelled: set by hand, with a note
        return rec
    title = rec['title']
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        if _volume_get(f'/icentia_runs/logs/{title}.log', os.path.join(tmp, 'run.log')):
            out = parse_log(open(os.path.join(tmp, 'run.log'), errors='replace').read())
            if not _started_after(out, rec['launched']):
                out = {}                             # an earlier run's section: this run has not written yet
            elif 'ended' in out:
                local = os.path.join(HERE, 'vol_local', 'icentia_runs', 'results', title, 'metrics.json')
                if os.path.exists(local) and os.path.getmtime(local) > dt.datetime.fromisoformat(out['ended']).replace(
                        tzinfo=dt.timezone.utc).timestamp():         # tested on the Mac after this training run
                    with open(local) as f:
                        out['test'] = json.load(f)
                elif _volume_get(f'/icentia_runs/results/{title}/metrics.json', os.path.join(tmp, 'm.json')):
                    with open(os.path.join(tmp, 'm.json')) as f:  # runs before 8 Dec 2026: tested on Modal
                        out['test'] = json.load(f)
    if 'started' in out and 'ended' in out:
        t = (dt.datetime.fromisoformat(out['ended']) - dt.datetime.fromisoformat(out['started'])).total_seconds() / 3600
        res = rec['resources']
        rate = RATES['gpu'].get(res['gpu'], 0) + RATES['cpu_core'] * res['cpu_cores'] + RATES['mem_gib'] * res['memory_gib']
        if t > 0:
            out['hours'], out['est_cost_usd'] = round(t, 2), round(t * rate, 2)
    rec['outcome'] = out
    rec['status'] = ('finished' if 'test' in out else 'failed' if out.get('error') else
                     'trained (test it on the Mac)' if 'ended' in out else 'running')
    if rec['status'] == 'running' and rec.get('call_id'):
        state, msg = call_state(rec['call_id'])
        if state in ('cancelled', 'failed'):
            rec['status'], rec['note'] = state, msg
    with open(path, 'w') as f:
        json.dump(rec, f, indent=1)
    return rec


def _table(rows, header):
    return '\n'.join(['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
                     + ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows])


def render_record(rec):
    cfg, out, res = rec['config'], rec['outcome'], rec['resources']
    tr = cfg['training']
    s = [f"## `{rec['title']}` ({rec['launched'][:16].replace('T', ' ')}, {rec['status']})", '',
         f"Config `{rec['config_path']}`; {res['gpu']} GPU, {res['cpu_cores']:g} CPU cores, {res['memory_gib']:g} GiB on Modal. "
         f"Code: " + ', '.join(f'`{k}` {v}' for k, v in rec['code'].items()) + '.'
         + (f" Modal call `{rec['call_id']}`." if rec.get('call_id') else ''), '']
    data_rows = []
    for split in ('train', 'val', 'test'):
        d = cfg['dataset'].get(split)
        if d:
            got = out.get('data', {}).get(split, {})
            data_rows.append([split, ', '.join(d.get('classes') or ('N', 'AFIB', 'AFL')), d['fold'],
                              f"{d.get('per_class') or 'all (smallest class)'}", d.get('max_per_patient') or '-',
                              'yes' if d.get('drop_unacceptable', True) else 'no', d.get('sample_seed', 0),
                              f"{got['windows']:,}" if got else '', f"{got['patients']:,}" if got else '',
                              f"{got['read_s']}" if got.get('read_s') is not None else ''])
    s += ['**Data**', '', _table(data_rows, ['Split', 'Classes', 'Fold', 'Per class', 'Max per patient', 'Quality filter',
                                            'Sample seed', 'Windows', 'Patients', 'Read (s)']), '']
    aug = rec['augmentation_effective']
    keys = list(aug['train'])
    s += ['**Augmentation** (values applied, code defaults included)', '',
          _table([[k] + [aug[sp].get(k, '-') for sp in ('train', 'val', 'test') if sp in aug] for k in keys],
                 ['Parameter'] + [sp for sp in ('train', 'val', 'test') if sp in aug]), '']
    opt, sch = cfg['optimizer'], cfg['scheduler']
    s += ['**Model and training**', '', _table([
        ['Model', f"{cfg['model']['name']} (GMCNet), {cfg['model']['num_classes']} classes, {cfg['model'].get('in_channels', 1)} input channel"],
        ['Epochs / early-stopping patience', f"{tr['num_epochs']} / {tr.get('patience', 10)}"],
        ['Batch size', tr['batch_size']], ['Seed', tr['seed']], ['SCL weight', tr.get('scl_weight', 0.0)],
        ['Checkpoint', 'last epoch' if tr.get('selection') == 'last' else 'best validation accuracy'],
        ['Optimiser', f"{opt['type']} " + ', '.join(f'{k} {v}' for k, v in opt['params'].items())],
        ['Scheduler', f"{sch['type']} " + ', '.join(f'{k} {v}' for k, v in (sch.get('params') or {}).items())],
        ['Device / DataLoader workers', f"{tr['device']} / {tr.get('num_workers', 0)}"],
    ], ['Setting', 'Value']), '']
    if out or rec.get('note'):
        o = ['**Outcome**', '']
        if v := out.get('versions'):
            o.append(f"torch {v['torch']}, CUDA {v['cuda']}, {v['gpu_name']}.")
        if out.get('epochs'):
            o.append(f"{len(out['epochs'])} epoch{'s' if len(out['epochs']) != 1 else ''}" + (f", early stopping at epoch {out['early_stopped_at']}" if out.get('early_stopped_at') else '')
                     + (f"; best validation accuracy {out['best_val_acc']:.2f}% at epoch {out['best_epoch']}" if 'best_val_acc' in out else '') + '.')
            o.append('Validation accuracy by epoch: ' + ', '.join(f"{e['epoch']}: {e.get('val_acc', '-')}" for e in out['epochs']) + '.')
        if 'hours' in out:
            o.append(f"Duration {out['hours']} h; estimated cost ${out['est_cost_usd']} at list prices.")
        if 'peak_memory_gib' in out:
            o.append(f"Peak container memory {out['peak_memory_gib']} GiB"
                     + (f" ({out['peak_rss_gib']} GiB resident)" if 'peak_rss_gib' in out else '')
                     + f" of {res['memory_gib']:g} GiB requested.")
        if t := out.get('test'):
            o += ['', _table([[f"{t['accuracy']:.4f}", f"{t['balanced_accuracy']:.4f}", f"{t['auc']:.4f}", f"{t['f1_score']:.4f}"]],
                             ['Test accuracy', 'Balanced accuracy', 'AUC (OvR macro)', 'F1 (macro)']), '',
                  _table([[c, f"{m['sensitivity']:.4f}", f"{m['specificity']:.4f}", f"{m['precision']:.4f}", f"{m['f1']:.4f}",
                           f"{m['auc_ovr']:.4f}" if m['auc_ovr'] is not None else '-', f"{m['support']:,}"] for c, m in t['per_class'].items()],
                         ['Class', 'Sensitivity', 'Specificity', 'Precision', 'F1', 'AUC (OvR)', 'Windows']), '',
                  'Confusion matrix (rows true, columns predicted, order ' + ', '.join(t['classes']) + '): '
                  + '; '.join(str(r) for r in t['confusion_matrix']) + '.']
        if rec['status'] == 'failed':
            o.append('The run failed' + (f": {rec['note']}" if rec.get('note') else '') + '. See the log on the Volume.')
        elif rec['status'] == 'cancelled':
            o.append(f"Cancelled: {rec.get('note', 'no note')}")
        s += o + ['']
    return '\n'.join(s)


def render():
    recs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(RECORDS, '*.json')))]
    recs.sort(key=lambda r: r['launched'], reverse=True)
    text = ['# Training report', '', 'Settings and results of every training run, newest first. Built by '
            '`training_report.py` from `training_records/`; the summary table is in `runs.md`.', '', FIXED, '']
    text += [render_record(r) for r in recs]
    with open(REPORT, 'w') as f:
        f.write('\n'.join(text))
    return REPORT


def update_all():
    for p in glob.glob(os.path.join(RECORDS, '*.json')):
        update(p)
    return render()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--render', action='store_true', help='Rebuild the report without reading the Volume')
    a = ap.parse_args()
    print(render() if a.render else update_all())
