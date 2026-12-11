"""
Launch MSST training (code/msst/train.py) and keep the disk safe while it runs.

MSST writes a new "best" checkpoint every time the held-out SDR improves, each with the optimizer
state (~2.7 GB for the 228 M-parameter RoFormer), and never deletes old ones.  This wrapper:
  - keeps only the newest best checkpoint (by epoch) plus last_*.ckpt,
  - stops training (terminate) if free space on C: falls under --min-free-gb (default 30),
  - writes everything MSST prints to <results>/train.log as well as the console.

  # separation teacher: fine-tune Kim's Mel-Band RoFormer
  venv-msst/Scripts/python.exe pipeline/sepmodel/train_ft.py --preset teacher
  # fast student (after the teacher, or in parallel on another day)
  venv-msst/Scripts/python.exe pipeline/sepmodel/train_ft.py --preset student
  # anything after "--" goes to MSST train.py unchanged (e.g. -- --do_max_batch --max_batch_limit 4)
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
W = Path('C:/Users/AFA/urktv-work')
MSST = W / 'code' / 'msst'
PY = W / 'venv-msst' / 'Scripts' / 'python.exe'
DATA = W / 'data' / 'msst-cmn-v1'

PRESETS = {
    'teacher': ['--model_type', 'mel_band_roformer',
                '--config_path', str(HERE / 'configs' / 'ft_kim_melroformer_cmn_v1.yaml'),
                '--start_check_point', str(W / 'models' / 'sep' / 'vocals_mel_band_roformer.ckpt'),
                '--load_only_compatible_weights',  # = strict load: fail loudly on any key mismatch
                '--results_path', str(W / 'exp' / 'sep' / 'ft_kim_v1'),
                '--pre_valid'],  # held-out SDR of the untouched checkpoint first = the baseline line in the log
    'student': ['--model_type', 'mdx23c',
                '--config_path', str(HERE / 'configs' / 'student_mdx23c_fast.yaml'),
                '--results_path', str(W / 'exp' / 'sep' / 'student_fast_v1')],
    # v2 (12/11): the same student continued on 8 remixes per song (more_mixes.py); a new results folder so
    # MSST lists the training folders again (it reuses metadata_6.pkl from the results folder if it is there)
    'student-v2': ['--model_type', 'mdx23c',
                   '--config_path', str(HERE / 'configs' / 'student_mdx23c_fast_v2.yaml'),
                   '--start_check_point', str(W / 'exp' / 'sep' / 'student_fast_v1' / 'model_mdx23c_ep_27_sdr_12.7560.ckpt'),
                   '--results_path', str(W / 'exp' / 'sep' / 'student_fast_v2'),
                   '--pre_valid'],
}
COMMON = ['--data_path', str(DATA / 'train_mix'), '--dataset_type', '6', '--valid_path', str(DATA / 'valid'),
          '--num_workers', '4', '--pin_memory', '--persistent_workers', '--device_ids', '0', '--metrics', 'sdr', 'si_sdr']
EP = re.compile(r'_ep_(\d+)_')


def prune(results: Path) -> None:
    best = sorted(results.glob('model_*_ep_*.ckpt'), key=lambda p: int(EP.search(p.name).group(1)) if EP.search(p.name) else -1)
    for p in best[:-1]:
        try:
            p.unlink()
            print(f'[train_ft] removed older best checkpoint {p.name}', flush=True)
        except OSError:
            pass  # still being written / open: next round


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--preset', choices=sorted(PRESETS), required=True)
    ap.add_argument('--min-free-gb', type=float, default=30.0)
    ap.add_argument('rest', nargs=argparse.REMAINDER, help='after "--": extra MSST train.py arguments')
    args = ap.parse_args()
    extra = args.rest[1:] if args.rest[:1] == ['--'] else args.rest
    cmd = [str(PY), 'train.py', *PRESETS[args.preset], *COMMON, *extra]
    results = Path(cmd[len(cmd) - 1 - cmd[::-1].index('--results_path') + 1])  # the last one wins, as in MSST's argparse
    results.mkdir(parents=True, exist_ok=True)
    print('[train_ft] ' + ' '.join(cmd), flush=True)

    log = open(results / 'train.log', 'a', encoding='utf-8')
    proc = subprocess.Popen(cmd, cwd=MSST, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding='utf-8', errors='replace', bufsize=1)

    def pump():
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
            log.flush()

    threading.Thread(target=pump, daemon=True).start()
    try:
        while proc.poll() is None:
            time.sleep(60)
            prune(results)
            free = shutil.disk_usage('C:/').free / 1e9
            if free < args.min_free_gb:
                print(f'[train_ft] only {free:.1f} GB free (< {args.min_free_gb}), stopping training', flush=True)
                proc.terminate()
    except KeyboardInterrupt:
        proc.terminate()
    proc.wait()
    prune(results)
    sys.exit(proc.returncode)


if __name__ == '__main__':
    main()
