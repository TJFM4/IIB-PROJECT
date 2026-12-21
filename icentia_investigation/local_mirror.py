"""Running tests on the Mac (since 8 Dec 2026 every test runs locally; Modal only trains).

A config's Volume paths (/vol/...) are mapped onto vol_local/ here (git-ignored, left out of the Modal image):
  /vol/npz_3class            -> understanding/windows/   (the cached test windows, float16; fetch_windows.py adds any
                                                           that are missing)
  /vol/index_3class.npz      -> vol_local/index_3class.npz           (downloaded from the Volume once)
  /vol/icentia_runs/<...>    -> vol_local/icentia_runs/<...>         (checkpoints downloaded when first needed;
                                                                      results and logs written here)
The device becomes 'auto' (MPS on the Mac). Used by test.py --local and fetch_windows.py --config.
"""
import copy
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
LOCAL = os.path.join(HERE, 'vol_local')
WINDOW_DIR = os.path.join(HERE, 'understanding', 'windows')
MODAL = os.path.expanduser('~/venvs/iib/bin/modal')


def local_path(path):
    """The local counterpart of a /vol/... path (other paths unchanged)."""
    if path.rstrip('/') == '/vol/npz_3class':
        return WINDOW_DIR
    if path.startswith('/vol/'):
        return os.path.join(LOCAL, path[len('/vol/'):])
    return path


def ensure(path):
    """A local mirror file, downloaded from the Volume if it is not here yet. Returns its local path."""
    local = local_path(path)
    if not os.path.exists(local):
        os.makedirs(os.path.dirname(local), exist_ok=True)
        _gitignore()
        remote = path[len('/vol'):]
        r = subprocess.run([MODAL, 'volume', 'get', '--force', 'icentia', remote, local], capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(local):
            raise FileNotFoundError(f'Could not copy {remote} from the Volume: {r.stderr.strip()[-300:]}')
        print(f'Copied {remote} from the Volume to {local}')
    return local


def localize(config):
    """A copy of a config with its Volume paths mapped to the Mac and the device set to 'auto'."""
    cfg = copy.deepcopy(config)
    for part in cfg.get('dataset', {}).values():
        for key in ('data_dir', 'index_path'):
            if key in part:
                part[key] = local_path(part[key])
    for key, value in cfg.get('logging', {}).items():
        cfg['logging'][key] = local_path(value)
    cfg['training']['device'] = 'auto'
    cfg['training']['num_workers'] = min(cfg['training'].get('num_workers', 0), 4)
    return cfg


def _gitignore():
    os.makedirs(LOCAL, exist_ok=True)
    path = os.path.join(LOCAL, '.gitignore')
    if not os.path.exists(path):
        with open(path, 'w') as f:
            f.write('*\n')
