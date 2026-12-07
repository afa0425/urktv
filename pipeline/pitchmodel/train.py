"""
Fine-tune RMVPE to read the singing pitch straight from the FULL MIX.

  input   random 2.56 s crops (256 frames) of mixN.flac of the 453 training songs (all 3 remixes)
  target  the label from label.py (teacher = original RMVPE on the clean vocals.wav), same 10 ms grid
  loss    RMVPE's: binary cross-entropy over the 360 bins with the positive (true-pitch) bin weighted
          by --alpha (RMVPE's train.py: FL(alpha, gamma=0), one-hot target at the nearest 20-cent bin,
          all-zero target on unvoiced frames); frames the label does not trust are left out
  start   the MIT weights rmvpe.pt; low LR (Adam 5e-5, x0.98 every 1000 steps) so it keeps what it knew
  valid   every --val-every steps: the 50 held-out songs' mix1.flac, metrics as in eval.py; step 0 is
          the untouched model = the baseline on the same mixes.  best.pt = best RPA, last.pt = latest.

The upstream RMVPE repos have no training loop for these weights (RVC ships inference only; the
paper's repo trains a 256-mel variant on MIR-1K), so this is our own small loop (~200 lines).

  python pipeline/pitchmodel/train.py --device cuda                     # the real run
  python pipeline/pitchmodel/train.py --device cpu --steps 4 --batch 2 --val-every 2 --val-songs 2 --val-seconds 20 \
      --workers 2 --smoke-train-on-heldout --out C:/Users/AFA/urktv-work/exp/pitch/cpu_smoke   # plumbing check only
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'sepmodel'))
from eval import LABELS, evaluate  # noqa: E402
from rmvpe_model import HOP, N_BINS, SR, Mel, hz_to_bin, load_net  # noqa: E402
from split import SONGS, W, load_split  # noqa: E402


class Crops(torch.utils.data.Dataset):
    """Random (song, remix, start) crops; length = steps * batch so an epoch is the whole run."""

    def __init__(self, ids, songs: Path, labels: Path, frames: int, mixes: int, n: int, gain_db: float):
        self.items = []
        for sid in ids:
            use = np.load(labels / f'{sid}.use.npy', mmap_mode='r')
            for m in range(1, mixes + 1):
                p = songs / sid / f'mix{m}.flac'
                if p.exists():
                    self.items.append((sid, p, len(use)))
        self.songs, self.labels, self.frames, self.n, self.gain_db = songs, labels, frames, n, gain_db

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = random.Random()  # each worker / call its own randomness
        sid, path, n_lab = self.items[rng.randrange(len(self.items))]
        f0 = np.load(self.labels / f'{sid}.f0.npy', mmap_mode='r')
        use = np.load(self.labels / f'{sid}.use.npy', mmap_mode='r')
        info = sf.info(str(path))
        sr = info.samplerate
        n_frames_audio = int(info.frames * SR / sr) // HOP + 1
        last = max(0, min(n_lab, n_frames_audio) - self.frames - 1)
        for _ in range(10):  # prefer crops with something to learn
            s = rng.randint(0, last)
            if use[s:s + self.frames].mean() > 0.5:
                break
        # audio for frames s .. s+frames-1 (centred frames): samples s*HOP .. (s+frames-1)*HOP at 16 kHz
        n16 = (self.frames - 1) * HOP
        g = gcd(SR, sr)
        up, down = SR // g, sr // g
        a = int(s * HOP * sr / SR)
        margin = 64 * down
        lo = max(0, a - margin)
        y, _ = sf.read(str(path), dtype='float32', start=lo, frames=int(n16 * sr / SR) + 2 * margin, always_2d=True)
        y = resample_poly(y.mean(1), up, down).astype(np.float32)
        off = (a - lo) * up // down
        y = y[off:off + n16]
        if len(y) < n16:
            y = np.pad(y, (0, n16 - len(y)))
        y = y * 10 ** (rng.uniform(-self.gain_db, self.gain_db) / 20)
        y = np.clip(y, -1, 1)
        t_f0 = np.zeros(self.frames, np.float32)
        t_use = np.zeros(self.frames, np.float32)
        k = min(self.frames, n_lab - s)
        t_f0[:k], t_use[:k] = f0[s:s + k], use[s:s + k]
        return torch.from_numpy(y), torch.from_numpy(t_f0), torch.from_numpy(t_use)


def targets(f0: torch.Tensor, sigma_bins: float) -> torch.Tensor:
    """(B, T) Hz -> (B, T, 360): one-hot at the nearest bin (sigma 0, as RMVPE) or a Gaussian; zeros if unvoiced."""
    b = torch.from_numpy(hz_to_bin(np.maximum(f0.cpu().numpy(), 1e-3))).clamp(0, N_BINS - 1).to(f0.device)
    voiced = (f0 > 0).float()
    if sigma_bins <= 0:
        t = F.one_hot(b, N_BINS).float()
    else:
        k = torch.arange(N_BINS, device=f0.device).float()
        t = torch.exp(-0.5 * ((k[None, None] - b[..., None].float()) / sigma_bins) ** 2)
    return t * voiced[..., None]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=str(W / 'models' / 'pitch' / 'rmvpe.pt'))
    ap.add_argument('--out', type=Path, default=W / 'exp' / 'pitch' / 'rmvpe_ft_v1')
    ap.add_argument('--labels', type=Path, default=LABELS)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--steps', type=int, default=20000)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--frames', type=int, default=256, help='crop length in 10 ms frames (multiple of 32)')
    ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--lr-decay', type=float, default=0.98, help='per 1000 steps')
    ap.add_argument('--alpha', type=float, default=8.0, help='weight of the true-pitch bin (RMVPE swept 6..10)')
    ap.add_argument('--sigma-bins', type=float, default=0.0, help='0 = one-hot target as RMVPE')
    ap.add_argument('--gain-db', type=float, default=6.0, help='random input gain +-dB')
    ap.add_argument('--mixes', type=int, default=3)
    ap.add_argument('--clip', type=float, default=3.0)
    ap.add_argument('--voicing-weight', type=float, default=2.0,
                    help='extra loss on the peak salience of each frame: 1 if sung, 0 if not (0 = off, as RMVPE). '
                         'Without it the fine-tune learns pitch but calls almost every music-only frame sung')
    ap.add_argument('--select', default='OA', choices=['OA', 'RPA'], help='held-out score that picks best.pt')
    ap.add_argument('--val-every', type=int, default=1000)
    ap.add_argument('--val-songs', type=int, default=0, help='0 = all 50 held-out songs')
    ap.add_argument('--val-seconds', type=float, default=0.0, help='CPU smoke tests only')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--smoke-train-on-heldout', action='store_true', help='CPU plumbing test before train labels exist')
    args = ap.parse_args()
    assert args.frames % 32 == 0

    torch.manual_seed(args.seed)
    split = load_split()
    train_ids = [s for s in split['train'] if (args.labels / f'{s}.use.npy').exists()]
    val_ids = [s for s in split['heldout'] if (args.labels / f'{s}.use.npy').exists()]
    if args.val_songs:
        val_ids = val_ids[: args.val_songs]
    if args.smoke_train_on_heldout:
        train_ids = val_ids  # plumbing check only: never for a real run
        print('SMOKE TEST: training on held-out songs; the numbers mean nothing', flush=True)
    if not train_ids:
        raise SystemExit('no labelled training songs: run label.py first')
    print(f'{len(train_ids)} train songs (x{args.mixes} remixes), {len(val_ids)} held-out songs', flush=True)
    args.out.mkdir(parents=True, exist_ok=True)

    dev = torch.device(args.device)
    cuda = dev.type == 'cuda'
    net = load_net(args.ckpt, 'cpu').to(dev)
    mel = Mel().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1000, gamma=args.lr_decay)
    ds = Crops(train_ids, SONGS, args.labels, args.frames, args.mixes, args.steps * args.batch, args.gain_db)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, num_workers=args.workers, pin_memory=cuda,
                                     persistent_workers=args.workers > 0, drop_last=True)
    log = open(args.out / 'log.jsonl', 'a', encoding='utf-8')

    def validate(step):
        net.eval()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=cuda):
            r = evaluate(net, val_ids, args.device, labels=args.labels, seconds=args.val_seconds)
        net.train()
        rec = {'step': step, 'valid_mix1': r['total'], 'time': time.strftime('%Y-%m-%d %H:%M:%S')}
        log.write(json.dumps(rec) + '\n')
        log.flush()
        print(f'[valid] step {step}: {r["total"]}', flush=True)
        return r['total'][args.select]

    best = validate(0)  # = baseline: the original weights on the held-out mixes
    torch.save({'model': net.state_dict(), 'step': 0, args.select: best}, args.out / 'best.pt')
    net.train()
    t0, run = time.time(), 0.0
    for step, (audio, f0, use) in enumerate(dl, start=1):
        audio, f0, use = audio.to(dev, non_blocking=True), f0.to(dev), use.to(dev)
        with torch.no_grad(), torch.autocast('cuda', enabled=False):
            m = mel(audio)  # (B, 128, frames)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cuda):
            logits = net.logits(m)
        logits = logits.float()
        t = targets(f0, args.sigma_bins)
        w = 1 + (args.alpha - 1) * (t > 0.5).float()
        bce = F.binary_cross_entropy_with_logits(logits, t, weight=w, reduction='none').mean(-1)  # (B, T)
        loss = (bce * use).sum() / use.sum().clamp(min=1)
        if args.voicing_weight:
            sung = (f0 > 0).float()
            bce_v = F.binary_cross_entropy_with_logits(logits.max(-1).values, sung, reduction='none')  # (B, T)
            loss = loss + args.voicing_weight * (bce_v * use).sum() / use.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.clip:
            torch.nn.utils.clip_grad_norm_(net.parameters(), args.clip)
        opt.step()
        sched.step()
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 50 == 0 or step == args.steps:
            print(f'step {step}/{args.steps} loss {run:.5f} lr {sched.get_last_lr()[0]:.2e} '
                  f'{(time.time() - t0) / step:.3f} s/step', flush=True)
        if step % args.val_every == 0 or step == args.steps:
            score = validate(step)
            torch.save({'model': net.state_dict(), 'step': step, args.select: score}, args.out / 'last.pt')
            if score > best:
                best = score
                torch.save({'model': net.state_dict(), 'step': step, args.select: score}, args.out / 'best.pt')
                print(f'[valid] new best {args.select} {score:.4f} at step {step}', flush=True)
        if step >= args.steps:
            break
    print(f'done: best held-out {args.select} {best:.4f}; {args.out / "best.pt"}')


if __name__ == '__main__':
    main()
