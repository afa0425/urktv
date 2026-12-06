"""
Vocal and accompaniment SDR of an MSST checkpoint on a folder of songs (MSST validation layout:
<song>/mixture.*, vocals.*, and other.* or not).

  estimate vocals         = model output (MSST demix, the config's inference chunk/overlap)
  estimate accompaniment  = mixture - estimated vocals (what the site plays)
  reference accompaniment = other.* (--acc-ref other, our remix answers), or mixture - vocals
                            (--acc-ref mix_minus_vocals, for MUSDB18-HQ where other.wav is "other instruments")
SDR = MSST's utils.metrics.sdr (10 log10 |ref|^2 / |ref - est|^2 over the whole song), per song;
the report gives mean and median.

  # held-out 50 (mix1), baseline = the original checkpoint
  venv-msst/Scripts/python.exe pipeline/sepmodel/eval_sdr.py --ckpt C:/Users/AFA/urktv-work/models/sep/vocals_mel_band_roformer.ckpt \
      --valid C:/Users/AFA/urktv-work/data/msst-cmn-v1/valid --out C:/Users/AFA/urktv-work/exp/sep/eval_baseline.json
  # after fine-tuning
  venv-msst/Scripts/python.exe pipeline/sepmodel/eval_sdr.py --ckpt <results>/model_mel_band_roformer_ep_X_sdr_Y.ckpt \
      --valid ... --out .../eval_ft.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

MSST = Path('C:/Users/AFA/urktv-work/code/msst')
HERE = Path(__file__).resolve().parent


def read(path: Path, start: int = 0, frames: int = -1) -> np.ndarray:
    y, _ = sf.read(str(path), dtype='float32', always_2d=True, start=start, frames=frames)
    if y.shape[1] == 1:
        y = np.repeat(y, 2, axis=1)
    return y[:, :2].T.copy()  # (2, n)


def find(folder: Path, stem: str) -> Path | None:
    for ext in ('flac', 'wav'):
        if (folder / f'{stem}.{ext}').exists():
            return folder / f'{stem}.{ext}'
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--config', default=str(HERE / 'configs' / 'ft_kim_melroformer_cmn_v1.yaml'))
    ap.add_argument('--model-type', default='mel_band_roformer')
    ap.add_argument('--valid', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--acc-ref', choices=['other', 'mix_minus_vocals'], default='other')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--limit', type=int, default=0, help='first N songs only')
    ap.add_argument('--start-s', type=float, default=0.0, help='CPU smoke tests: start of the excerpt')
    ap.add_argument('--seconds', type=float, default=0.0, help='CPU smoke tests: only this many seconds per song')
    args = ap.parse_args()

    sys.path.insert(0, str(MSST))
    cwd = os.getcwd()
    os.chdir(MSST)
    from utils.metrics import sdr
    from utils.model_utils import demix
    from utils.settings import get_model_from_config

    model, config = get_model_from_config(args.model_type, args.config)
    sd = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    for key in ('model_state_dict', 'state_dict'):  # MSST training checkpoints keep the weights under a key
        if isinstance(sd, dict) and key in sd:
            sd = sd[key]
            break
    sd = {k.removeprefix('_orig_mod.').removeprefix('module.'): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    model = model.to(args.device).eval()
    if args.device == 'cpu':
        config.training.use_amp = False
    os.chdir(cwd)

    songs = sorted(d for d in args.valid.iterdir() if d.is_dir() and find(d, 'mixture'))
    if args.limit:
        songs = songs[: args.limit]
    rows = {}
    t_all = time.time()
    for k, d in enumerate(songs):
        sr = sf.info(str(find(d, 'mixture'))).samplerate
        start = int(args.start_s * sr)
        frames = int(args.seconds * sr) if args.seconds else -1
        mix = read(find(d, 'mixture'), start, frames)
        voc = read(find(d, 'vocals'), start, frames)
        if args.acc_ref == 'other' and find(d, 'other'):
            acc = read(find(d, 'other'), start, frames)
        else:
            acc = mix - voc
        t0 = time.time()
        est = demix(config, model, mix, torch.device(args.device), model_type=args.model_type)['vocals']
        n = min(est.shape[-1], voc.shape[-1], acc.shape[-1])
        sv = float(sdr(voc[None, :, :n], est[None, :, :n])[0])
        sa = float(sdr(acc[None, :, :n], (mix[:, :n] - est[:, :n])[None])[0])
        rows[d.name] = {'vocals_sdr': round(sv, 3), 'acc_sdr': round(sa, 3), 'seconds': round(n / sr, 1),
                        'compute_s': round(time.time() - t0, 1)}
        print(f'[{k + 1}/{len(songs)}] {d.name}: {rows[d.name]}', flush=True)

    def stat(key):
        v = np.array([r[key] for r in rows.values()])
        return {'mean': round(float(v.mean()), 3), 'median': round(float(np.median(v)), 3)}

    report = {'ckpt': args.ckpt, 'config': args.config, 'valid': str(args.valid), 'acc_ref': args.acc_ref,
              'device': args.device, 'songs': len(rows), 'excerpt_s': args.seconds or None,
              'vocals_sdr': stat('vocals_sdr'), 'acc_sdr': stat('acc_sdr'),
              'wall_s': round(time.time() - t_all), 'per_song': rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'per_song'}, indent=1))


if __name__ == '__main__':
    main()
