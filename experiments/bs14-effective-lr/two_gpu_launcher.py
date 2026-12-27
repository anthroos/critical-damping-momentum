"""Build one Kaggle script that runs the unchanged BS-14 script for two seeds at once, one per GPU of a T4 x2 machine."""
LAUNCH='''import subprocess, sys, os, time
import torch
SRC = __SRC__
LINE = 'SEED = 42  # <-- overridden per kernel push'
SEEDS = __SEEDS__
ROOT = os.environ.get('BS14_ROOT', '/kaggle/working')
n = torch.cuda.device_count(); smoke = os.environ.get('BS14_SMOKE') == '1'
print('GPUs:', [torch.cuda.get_device_name(i) for i in range(n)], flush=True)
if not smoke and n < 1: raise SystemExit('No GPU attached - refusing to run')
def start(i, seed):
    p = f'{ROOT}/worker_seed{seed}.py'
    assert SRC.count(LINE) == 1
    open(p, 'w').write(SRC.replace(LINE, f'SEED = {seed}'))
    e = dict(os.environ)
    e.setdefault('BS14_DATA', f'/tmp/bs14_data_seed{seed}')
    if n: e['CUDA_VISIBLE_DEVICES'] = str(i % n)
    return subprocess.Popen([sys.executable, '-u', p], env=e)
if n >= 2 or smoke:
    rc = [p.wait() for p in [start(i, s) for i, s in enumerate(SEEDS)]]
else:
    rc = [start(0, s).wait() for s in SEEDS]
print('exit codes', dict(zip(SEEDS, rc)), flush=True)
sys.exit(1 if any(rc) else 0)
'''
def build(src,seeds): return LAUNCH.replace('__SEEDS__',repr(list(seeds))).replace('__SRC__',repr(src))
