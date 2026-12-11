"""
URKTV's FAST pitch model: the site's own FCPE file (models.json "pitch", MIT, torchfcpe fcpe_c_v001 as
exported by Scicom-intl/fcpe-onnx) fine-tuned to read the singing pitch straight from the FULL MIX.

Nothing is rebuilt by hand: the ONNX graph itself runs in PyTorch (alignmodel/onnx_init.OnnxNet), its
weights train, and they are written back into the very same graph, so the result has exactly the
site's FCPE inputs, outputs, frame timing and bins ("audio" [1, N] 16 kHz -> "salience" [1, N//160+1, 360],
frame i centred at i*10 ms + 5 ms, bins evenly spaced in cents 32.7 .. 1975.5 Hz) - a models.json swap.
The mel front end inside the graph (stft.wr, stft.wi, mel_basis) stays frozen.

  input   random 2.56 s crops of the 453 training songs: mix1..mix8 (all remixes, more_mixes.py), turned to
          16 kHz exactly the way the site does it (offscreen.ts down(): 44.1 kHz stereo -> 22.05 kHz mono by
          averaging pairs; alignFeed(): linear interpolation to 16 kHz); --sep-share of the crops are the
          separated vocal (mix1.sep16k.wav) instead, so the model also still works on a separated vocal
  target  the label from label.py (original RMVPE on the clean vocals.wav, 10 ms grid); the crop starts
          80 samples before a label frame, so FCPE frame j sits exactly on label frame s + j
  loss    FCPE's own: binary cross-entropy over the 360 bins against a Gaussian of 25 cents around the true
          pitch (exp(-d^2 / 1250), torchfcpe), all zeros where nobody sings; plus --voicing-weight x BCE of
          each frame's peak (the site calls a frame sung when the peak salience > 0.33); frames the label
          does not trust, and --edge frames at each end of a crop, are left out
  valid   every --val-every steps: the 50 held-out songs' mix1, run the site's way (2 s pieces with 0.3 s
          of context, 9-bin weighted mean, 80..1050 Hz gates, 0.1-semitone rounding: eval_site_pitch.py),
          scored on the labels' 10 ms grid; best.pt = best OA at the site's threshold 0.33.  Step 0 is the
          untouched model on the same mixes = the baseline (eval_site_pitch.py --input mix1: OA 0.645).

  venv-eval/Scripts/python.exe pipeline/pitchmodel/fcpe_ft.py --device cuda
  venv-eval/Scripts/python.exe pipeline/pitchmodel/fcpe_ft.py --export C:/Users/AFA/urktv-work/exp/pitch/fcpe_ft_v1/best.pt \
      --out C:/Users/AFA/urktv-work/models/pitch/urktv-pitch-fast-v1/model.onnx
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'sepmodel'))
sys.path.insert(0, str(HERE.parent / 'alignmodel'))
from eval_site_pitch import (AR, FCPE_CENTS, LABELS, SITE_THRED, counts, down, fcpe_frames, rates,  # noqa: E402
                             site_f0, to16k)
from onnx_init import OnnxNet  # noqa: E402
from split import SONGS, W, load_split  # noqa: E402

SITE_FCPE = W / 'models' / 'site' / 'fcpe.onnx'
LOGITS = '/net/output_proj/Add_output_0'  # the input of the graph's last node, Sigmoid -> "salience"
FROZEN = ('stft.wr', 'stft.wi', 'mel_basis')
HOP = 160
R22 = 22050 / AR  # alignFeed(): 16 kHz sample m sits at 22.05 kHz position m * R22
THREDS = [0.1, 0.2, 0.25, 0.3, 0.33, 0.4, 0.5]


class Fcpe(OnnxNet):
    def __init__(self, path=SITE_FCPE):
        super().__init__(path)
        for name in FROZEN:
            getattr(self.w, self._key[name]).requires_grad_(False)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """audio (B, N) 16 kHz -> logits (B, N // 160 + 1, 360); salience = sigmoid(logits)."""
        return self.run({'audio': audio}, [LOGITS])[0]


def site16k(path: Path, a: int, n: int) -> np.ndarray:
    """16 kHz samples a .. a+n-1 of a 44.1 kHz file, computed exactly as the site's down() + alignFeed()
    would compute them for the whole song (samples before the start are 0)."""
    i22_lo = max(0, math.floor(a * R22) - 2)
    i22_hi = math.ceil((a + n) * R22) + 3
    info = sf.info(str(path))
    lo44, hi44 = 2 * i22_lo, min(info.frames, 2 * i22_hi)
    x, _ = sf.read(str(path), dtype='float32', start=lo44, frames=max(0, hi44 - lo44), always_2d=True)
    x = x.T if x.shape[1] >= 2 else np.repeat(x.T, 2, 0)
    v22 = down(x[:2])
    m = np.arange(a, a + n)
    pos = m * R22 - i22_lo
    i0 = np.floor(pos).astype(np.int64)
    frac = (pos - i0).astype(np.float32)
    out = np.zeros(n, np.float32)
    ok = (m >= 0) & (i0 >= 0) & (i0 < len(v22))
    i1 = np.minimum(i0 + 1, len(v22) - 1)
    out[ok] = v22[i0[ok]] + (v22[i1[ok]] - v22[i0[ok]]) * frac[ok]
    return out


class Crops(torch.utils.data.Dataset):
    def __init__(self, ids, labels: Path, frames: int, mixes: int, n: int, gain_db: float, sep_share: float):
        self.items, self.sep = [], []
        for sid in ids:
            n_lab = len(np.load(labels / f'{sid}.use.npy', mmap_mode='r'))
            for m in range(1, mixes + 1):
                if (SONGS / sid / f'mix{m}.flac').exists() and (SONGS / sid / f'mix{m}.json').exists():
                    self.items.append((sid, SONGS / sid / f'mix{m}.flac', n_lab))
            if (SONGS / sid / 'mix1.sep16k.wav').exists():
                self.sep.append((sid, SONGS / sid / 'mix1.sep16k.wav', n_lab))
        self.labels, self.frames, self.n, self.gain_db, self.sep_share = labels, frames, n, gain_db, sep_share

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = random.Random()
        use_sep = self.sep and rng.random() < self.sep_share
        sid, path, n_lab = (self.sep if use_sep else self.items)[rng.randrange(len(self.sep if use_sep else self.items))]
        f0 = np.load(self.labels / f'{sid}.f0.npy', mmap_mode='r')
        use = np.load(self.labels / f'{sid}.use.npy', mmap_mode='r')
        info = sf.info(str(path))
        n_frames_audio = int(info.frames * AR / info.samplerate) // HOP
        last = max(1, min(n_lab, n_frames_audio) - self.frames - 1)
        for _ in range(10):  # prefer crops with something to learn
            s = rng.randint(1, last)
            if use[s:s + self.frames].mean() > 0.5:
                break
        a, n = s * HOP - HOP // 2, self.frames * HOP  # FCPE frame j is centred on sample a + 80 + 160 j = label frame s + j
        if use_sep:
            y, _ = sf.read(str(path), dtype='float32', start=a, frames=n)
            if y.ndim > 1:
                y = y.mean(1)
            y = np.pad(y, (0, n - len(y))) if len(y) < n else y
        else:
            y = site16k(path, a, n)
        y = np.clip(y * 10 ** (rng.uniform(-self.gain_db, self.gain_db) / 20), -1, 1).astype(np.float32)
        t_f0 = np.zeros(self.frames, np.float32)
        t_use = np.zeros(self.frames, np.float32)
        k = min(self.frames, n_lab - s)
        t_f0[:k], t_use[:k] = f0[s:s + k], use[s:s + k]
        return torch.from_numpy(y), torch.from_numpy(t_f0), torch.from_numpy(t_use)


def gaussian_targets(f0: torch.Tensor, cents_table: torch.Tensor) -> torch.Tensor:
    """(B, T) Hz -> (B, T, 360): torchfcpe's exp(-(cent - c)^2 / 1250), zeros where f0 == 0."""
    voiced = f0 > 0
    c = 1200 * torch.log2(f0.clamp(min=1e-3) / 10)
    t = torch.exp(-torch.square(cents_table[None, None, :] - c[..., None]) / 1250)
    return t * voiced[..., None].float()


class TorchSess:
    """eval_site_pitch.fcpe_frames() calls sess.run(['salience'], {'audio': (1, N)}); this runs the torch model."""

    def __init__(self, net: Fcpe, dev):
        self.net, self.dev = net, dev

    def run(self, names, feeds):
        x = torch.from_numpy(np.ascontiguousarray(feeds['audio'])).to(self.dev)
        with torch.no_grad():
            return [torch.sigmoid(self.net(x)).float().cpu().numpy()]


def site_mix16k(sid: str, cache: Path) -> np.ndarray:
    p = cache / f'{sid}.npy'
    if p.exists():
        return np.load(p)
    x, sr = sf.read(str(SONGS / sid / 'mix1.flac'), dtype='float32', always_2d=True)
    assert sr == 44100
    x = x.T if x.shape[1] >= 2 else np.repeat(x.T, 2, 0)
    y = to16k(down(x[:2]))
    cache.mkdir(parents=True, exist_ok=True)
    np.save(p, y)
    return y


def evaluate(sess, ids, labels: Path, cache: Path) -> dict:
    tot = {t: {} for t in THREDS}
    for sid in ids:
        ref, use = np.load(labels / f'{sid}.f0.npy'), np.load(labels / f'{sid}.use.npy')
        y16 = site_mix16k(sid, cache)
        n_out = min(len(ref), len(use), len(y16) // 160 + 1)
        pk, f0 = fcpe_frames(sess, y16, n_out)
        for t in THREDS:
            c = counts(site_f0(pk, f0, t, None, True), ref[:n_out], use[:n_out])
            for k, v in c.items():
                tot[t][k] = tot[t].get(k, 0) + v
    return {f't{t}': rates(c) for t, c in tot.items()}


def export(ckpt: Path, out: Path) -> None:
    import onnxruntime as ort

    net = Fcpe()
    state = torch.load(str(ckpt), map_location='cpu', weights_only=False)
    missing, unexpected = net.load_state_dict(state['model'], strict=False)
    if missing or unexpected:
        raise SystemExit(f'checkpoint does not fit: missing {missing[:5]} unexpected {unexpected[:5]}')
    net.save_onnx(out, template=SITE_FCPE, one_piece=False)
    sess = ort.InferenceSession(str(out), providers=['CPUExecutionProvider'])
    for n in (41600, 16000 * 3 + 37, 16000 * 2 + 9600):
        a = (torch.randn(1, n) * 0.1).clamp(-1, 1)
        with torch.no_grad():
            ref = torch.sigmoid(net(a)).numpy()
        got = sess.run(['salience'], {'audio': a.numpy()})[0]
        print(f'N={n}: onnx {list(got.shape)} max |onnx - torch| {float(np.abs(got - ref).max()):.2e}')
    print(f'{out}: {out.stat().st_size / 1e6:.1f} MB (step {state.get("step")}, OA {state.get("OA")})')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=W / 'exp' / 'pitch' / 'fcpe_ft_v1')
    ap.add_argument('--labels', type=Path, default=LABELS)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--steps', type=int, default=8000)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--frames', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--warmup', type=int, default=300)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--gain-db', type=float, default=6.0)
    ap.add_argument('--mixes', type=int, default=8)
    ap.add_argument('--sep-share', type=float, default=0.2)
    ap.add_argument('--voicing-weight', type=float, default=1.0)
    ap.add_argument('--edge', type=int, default=5, help='frames at each end of a crop left out of the loss')
    ap.add_argument('--clip', type=float, default=1.0)
    ap.add_argument('--val-every', type=int, default=1000)
    ap.add_argument('--val-songs', type=int, default=0)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--export', type=Path, help='only export this checkpoint to --onnx-out')
    ap.add_argument('--onnx-out', type=Path, default=W / 'models' / 'pitch' / 'urktv-pitch-fast-v1' / 'model.onnx')
    args = ap.parse_args()
    if args.export:
        export(args.export, args.onnx_out)
        return

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    split = load_split()
    train_ids = [s for s in split['train'] if (args.labels / f'{s}.use.npy').exists()]
    val_ids = [s for s in split['heldout'] if (args.labels / f'{s}.use.npy').exists()]
    if args.val_songs:
        val_ids = val_ids[: args.val_songs]
    args.out.mkdir(parents=True, exist_ok=True)
    cache = W / 'exp' / 'pitch' / 'site_mix1_16k'
    dev = torch.device(args.device)
    net = Fcpe().to(dev)
    params = [p for p in net.parameters() if p.requires_grad]
    print(f'{len(train_ids)} train songs (mix1..mix{args.mixes}, {args.sep_share:.0%} separated vocal), {len(val_ids)} held-out; '
          f'{sum(p.numel() for p in params) / 1e6:.2f} M trainable parameters', flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))))
    ds = Crops(train_ids, args.labels, args.frames, args.mixes, args.steps * args.batch, args.gain_db, args.sep_share)
    print(f'{len(ds.items)} remixes, {len(ds.sep)} separated vocals', flush=True)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, num_workers=args.workers, pin_memory=True,
                                     persistent_workers=args.workers > 0, drop_last=True)
    cents = torch.tensor(FCPE_CENTS, dtype=torch.float32, device=dev)
    log = open(args.out / 'log.jsonl', 'a', encoding='utf-8')
    sess = TorchSess(net, dev)

    def validate(step):
        net.eval()
        r = evaluate(sess, val_ids, args.labels, cache)
        net.train()
        log.write(json.dumps({'step': step, 'valid_mix1_site': r, 'time': time.strftime('%Y-%m-%d %H:%M:%S')}) + '\n')
        log.flush()
        print(f'[valid] step {step}: t0.33 {r[f"t{SITE_THRED}"]} | best t: '
              f'{max(r, key=lambda k: r[k]["OA"])} {max(v["OA"] for v in r.values())}', flush=True)
        return r[f't{SITE_THRED}']['OA']

    t0 = time.time()
    best = validate(0)
    print(f'[valid] baseline took {time.time() - t0:.0f} s', flush=True)
    torch.save({'model': net.state_dict(), 'step': 0, 'OA': best}, args.out / 'best.pt')
    net.train()
    t0, run = time.time(), 0.0
    edge = torch.ones(args.frames, device=dev)
    if args.edge:
        edge[: args.edge] = 0
        edge[-args.edge:] = 0
    for step, (audio, f0, use) in enumerate(dl, start=1):
        audio, f0, use = audio.to(dev, non_blocking=True), f0.to(dev), use.to(dev) * edge
        logits = net(audio)[:, : args.frames]  # (B, frames, 360); the graph's extra last frame is a copy
        t = gaussian_targets(f0, cents)
        bce = F.binary_cross_entropy_with_logits(logits, t, reduction='none').mean(-1)
        den = use.sum().clamp(min=1)
        loss = (bce * use).sum() / den
        if args.voicing_weight:
            bce_v = F.binary_cross_entropy_with_logits(logits.max(-1).values, (f0 > 0).float(), reduction='none')
            loss = loss + args.voicing_weight * (bce_v * use).sum() / den
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.clip:
            torch.nn.utils.clip_grad_norm_(params, args.clip)
        opt.step()
        sched.step()
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 50 == 0:
            print(f'step {step}/{args.steps} loss {run:.5f} lr {sched.get_last_lr()[0]:.2e} '
                  f'{(time.time() - t0) / step:.3f} s/step', flush=True)
        if step % args.val_every == 0 or step == args.steps:
            score = validate(step)
            torch.save({'model': net.state_dict(), 'step': step, 'OA': score}, args.out / 'last.pt')
            if score > best:
                best = score
                torch.save({'model': net.state_dict(), 'step': step, 'OA': score}, args.out / 'best.pt')
                print(f'[valid] new best OA {score:.4f} at step {step}', flush=True)
        if step >= args.steps:
            break
    print(f'done: best held-out OA (site threshold {SITE_THRED}) {best:.4f}; {args.out / "best.pt"}', flush=True)


if __name__ == '__main__':
    main()
