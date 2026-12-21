"""Modal runner for the three-class Icentia11k task. The data (per-patient npz from modal_convert.py) is on the Modal
Volume 'icentia' under /npz_3class; this folder's code and configs are copied into the container at /root/icentia.

1. Window index and label counts (CPU, once; ~$0.10):
     ~/venvs/iib/bin/modal run modal_train.py::index
   writes /index_3class.npz on the Volume (build_index.py) and data_split/icentia_3class/label_counts.json here.
   Then make the folds locally (they are copied into the container with the code):
     ~/venvs/iib/bin/python split_dataset.py --split_dir data_split/icentia_3class

2. Train one config (GPU):
     ~/venvs/iib/bin/python modal_train.py --config configs/bgm_icentia3_fold1.yaml [--gpu L4]
   deploys this app (with this folder's code as it is now) and starts train.py on Modal, on an A10 by
   default (--gpu: any Modal GPU type), with 4 CPU cores for the spectrogram workers and 16 GiB of memory. It returns
   as soon as the run has started: the run belongs to the deployed app, not to this process, so the laptop can be
   closed. (The earlier `modal run --detach` launch kept a local process attached to the run, and fold 2 was
   cancelled when that process woke from sleep.) Redeploying for the next run lets runs already going finish.
   Follow a run:   ~/venvs/iib/bin/modal app logs icentia-train
   Checkpoints, TensorBoard logs and results go to the Volume under /icentia_runs/{checkpoint,runs,results}, the
   terminal output to /icentia_runs/logs/<title>.log (written to the Volume at the end of each step). Download e.g.
     ~/venvs/iib/bin/modal volume get icentia /icentia_runs/results/<title> .
   Each launch records its settings and Modal call id in training_records/ and training_report.md.

3. Test on the Mac (since 8 Dec 2026 tests no longer run on Modal), when training has ended:
     ~/venvs/iib/bin/python test.py --local --config configs/bgm_icentia3_fold1.yaml
   then add the outcome (training from the Volume log, test from vol_local/) with
     ~/venvs/iib/bin/python training_report.py
   Do not stop the deployed app (modal app stop icentia-train) while a run is going: that cancels it.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
VOL = '/vol'
GPU = 'A10'           # default; --gpu chooses another type per run
CPU, MEMORY = 4.0, 16384

app = modal.App('icentia-train')
vol = modal.Volume.from_name('icentia')

index_image = (modal.Image.debian_slim(python_version='3.13')
               .uv_pip_install('numpy==2.5.5')
               .add_local_file(HERE / 'build_index.py', '/root/build_index.py'))

train_image = (modal.Image.debian_slim(python_version='3.13')
               .uv_pip_install('torch==2.14.1', 'numpy==2.5.5', 'scipy==1.18.1', 'scikit-image==0.26.0',
                               'scikit-learn==1.9.1', 'pandas==3.1.2', 'matplotlib==3.11.2', 'pyyaml', 'tqdm',
                               'tensorboard', 'thop')
               .add_local_dir(HERE, '/root/icentia',
                              ignore=['**/__pycache__', 'logs', 'understanding', 'vol_local', 'counts.csv',
                                      '*.log', '.DS_Store']))


# ------------------------------------------------------------------------------------------------- index
@app.function(image=index_image, volumes={VOL: vol}, cpu=1.0, memory=2048, timeout=3600)
def index_chunk(names):
    from build_index import index_files
    return index_files(f'{VOL}/npz_3class', names)


@app.function(image=index_image, volumes={VOL: vol}, cpu=2.0, memory=8192, timeout=3600)
def build_index():
    import numpy as np
    from build_index import label_counts, save, summary
    names = sorted(e.path.split('/')[-1] for e in vol.listdir('/npz_3class')
                   if e.path.endswith('.npz') and not e.path.endswith('.tmp.npz'))
    parts = list(index_chunk.map([names[i:i + 250] for i in range(0, len(names), 250)]))
    index = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    counts = label_counts(index)
    save(index, f'{VOL}/index_3class.npz', counts, f'{VOL}/label_counts_3class.json')
    vol.commit()
    print(summary(index))
    return counts


@app.local_entrypoint()
def index():
    import json
    counts = build_index.remote()
    out = HERE / 'data_split' / 'icentia_3class' / 'label_counts.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as f:
        json.dump(counts, f, indent=1)
    print(f'Saved {out} ({len(counts)} patients). Next: python split_dataset.py --split_dir {out.parent}')


# ------------------------------------------------------------------------------------------------- training
@app.function(image=train_image, volumes={VOL: vol}, gpu=GPU, cpu=CPU, memory=MEMORY, timeout=24 * 3600)
def train_and_test(config, steps=('train',)):
    """train.py (and test.py if asked: tests run on the Mac since 8 Dec 2026) for one config (path relative to this
    folder), logging to the Volume."""
    import yaml
    with open(f'/root/icentia/{config}') as f:
        title = yaml.safe_load(f)['title']
    os.makedirs(f'{VOL}/icentia_runs/logs', exist_ok=True)
    log_path = f'{VOL}/icentia_runs/logs/{title}.log'
    def mark(line):                        # in the Volume log and in `modal app logs`; times in UTC
        print(line, flush=True)
        log.write(line + '\n')

    peak = _memory_sampler()
    with open(log_path, 'a') as log:
        for step in steps:
            mark(f'=== {step}.py --config {config}  {time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}')
            proc = subprocess.Popen([sys.executable, '-u', f'{step}.py', '--config', config], cwd='/root/icentia',
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                print(line, end='')
                log.write(line)
                log.flush()
            if proc.wait() != 0:
                vol.commit()
                raise RuntimeError(f'{step}.py failed (exit {proc.returncode}); see {log_path} on the Volume')
            vol.commit()
        if peak:
            mark(f'=== peak container memory: {peak["usage"] / 2**30:.2f} GiB (cgroup usage, includes file cache)'
                 + (f', {peak["rss"] / 2**30:.2f} GiB resident' if peak.get('rss') else '')
                 + f'; requested {MEMORY / 1024:g} GiB')
        mark(f'=== done  {time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}')
    vol.commit()
    return title


def _memory_sampler(every=5.0):
    """Peak container memory, sampled every few seconds in a background thread (Modal containers expose the cgroup's
    current usage but not its peak). Returns a dict updated in place, or {} where the cgroup files are missing."""
    import threading
    usage_file, stat_file = '/sys/fs/cgroup/memory/memory.usage_in_bytes', '/sys/fs/cgroup/memory/memory.stat'
    if not os.path.exists(usage_file):
        return {}
    peak = {'usage': 0, 'rss': 0}

    def sample():
        while True:
            try:
                peak['usage'] = max(peak['usage'], int(open(usage_file).read()))
                if os.path.exists(stat_file):
                    stat = dict(ln.split() for ln in open(stat_file) if len(ln.split()) == 2)
                    peak['rss'] = max(peak['rss'], int(stat.get('total_rss', stat.get('rss', 0))))
            except (OSError, ValueError):
                pass
            time.sleep(every)

    threading.Thread(target=sample, daemon=True).start()
    return peak


# ------------------------------------------------------------------------------------------------- launch
def launch(config, gpu=GPU):
    """Deploy the app, start training one config with spawn (no waiting) and record its settings and call id."""
    import training_report
    with modal.enable_output():
        app.deploy()
    fn = modal.Function.from_name(app.name, 'train_and_test').with_options(gpu=gpu)
    record = training_report.new_record(config, gpu, CPU, MEMORY)
    try:
        call = fn.spawn(config, ('train',))
    except Exception as e:
        training_report.set_fields(record, status='failed', note=f'Launch failed: {type(e).__name__}: {e}')
        training_report.render()
        raise
    training_report.set_fields(record, call_id=call.object_id)
    training_report.render()
    print(f'Settings recorded in {record} and training_report.md')
    print(f'Started {config} on {gpu}: Modal call {call.object_id}. The laptop can be closed.\n'
          f'Follow:   ~/venvs/iib/bin/modal app logs {app.name}\n'
          f'Then:     ~/venvs/iib/bin/python test.py --local --config {config}   (on the Mac, when it has ended)\n'
          f'          ~/venvs/iib/bin/python training_report.py')
    return call.object_id


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Start one training config on Modal (see the module docstring).')
    ap.add_argument('--config', required=True, help='config path relative to this folder')
    ap.add_argument('--gpu', default=GPU, help=f'Modal GPU type (default {GPU})')
    a = ap.parse_args()
    os.chdir(HERE)                         # config paths are relative to this folder
    launch(a.config, a.gpu)
