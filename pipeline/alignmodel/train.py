"""
Train the lyric-alignment model on pieces of singing (cut by prep.py), starting from a published
checkpoint.  Plain PyTorch on one GPU, Windows included.

  python train.py --icefall C:/Users/AFA/urktv-work/code/icefall \
      --data C:/Users/AFA/urktv-work/data/align-cmnA \
      --init C:/Users/AFA/urktv-work/models/align/ckpt-small-0401/pretrained.pt \
      --out C:/Users/AFA/urktv-work/exp/align-r1

What it does:
  - pieces whose teacher score is below --min-conf are left out (the song did not sing its lyrics there)
  - some whole songs are held back for validation (--valid-pct), never trained on
  - each piece: random speed (0.9 / 1 / 1.1), random level, Kaldi fbank at the correct scale
    (samples in [-1, 1], as the model was trained), light masking in time and frequency
  - loss: CTC against the piece's lyric tokens; optimizer and schedule as in icefall's fine-tuning
    recipe (ScaledAdam, base lr 0.0045, slow decay)
  - after every epoch: validation loss and character error rate, a checkpoint, and a running average
    of the epochs from --avg-from on (OUT/averaged.pt is what export.py should be given)

Several audio versions of the same pieces (prep.py --add-audio: the clean vocal, the processed vocal
inside a remix, the vocal separated from the remix) are given with --audio-sets; every epoch each
piece is heard in --versions-per-epoch of its versions, picked at random.  --split keeps the
held-out test songs of split.py out (the run stops if one shows up); validation songs are a
--valid-pct share of the training songs, scored on the --valid-sets versions (the first one picks
the epoch).  --average A-B --out DIR (no training) averages saved epochs A..B and scores the average.

Starting from one of the site's own models (published only as ONNX) instead of an icefall checkpoint:

  python train.py --init-onnx C:/Users/AFA/urktv-work/models/align/small-fp32/model.onnx \
      --data C:/Users/AFA/urktv-work/data/align-cmnv1 --out C:/Users/AFA/urktv-work/exp/align-site-small ...

--init-onnx takes the FLOAT file (not int8); onnx_init.py runs its graph in PyTorch with every weight
trainable.  That graph is the network in inference form (no dropout, none of icefall's Balancer /
Whiten helpers that ScaledAdam's large steps rely on), so it is trained the usual way for a
converted network: AdamW with a small peak learning rate (--lr, default 2e-5), a linear warm-up
(--warmup steps), a cosine decay to a tenth of the peak, and gradients clipped at twice their recent
median size.  --accum N adds up N batches per step (for the large model on a 16 GB card: a smaller
--max-duration with --accum 2..4).  export.py --init-onnx writes the result back as ONNX.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import warnings
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'aisongs'))
from zipctc import build, load_checkpoint, use_icefall  # noqa: E402

SR = 16000


def log(msg: str, file=None) -> None:
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    if file:
        with open(file, 'a', encoding='utf-8') as f:
            f.write(line + '\n')


def set_batch_count(model, count: float) -> None:
    for name, module in model.named_modules():
        if hasattr(module, 'batch_count'):
            module.batch_count = count
        if hasattr(module, 'name'):
            module.name = name


class Pieces:
    def __init__(self, dirs: list[Path], min_conf: float, valid_pct: float, max_s: float,
                 audio_sets: list[str] = ('audio',), valid_sets: list[str] = ('audio',), split: Path | None = None):
        self.audio: dict[str, np.ndarray] = {}
        self.train, self.valid = [], []
        self.valid_by_set: dict[str, list[dict]] = {v: [] for v in valid_sets}
        allowed = test = None
        if split:
            sp = json.loads(Path(split).read_text(encoding='utf-8'))
            allowed, test = set(sp['train']), set(sp['test'])
        dropped = 0
        for d in dirs:
            for line in (d / 'pieces.jsonl').read_text(encoding='utf-8').splitlines():
                r = json.loads(line)
                if test is not None and (r['song'] in test or r['song'] not in allowed):
                    sys.exit(f'{r["song"]} is not a training song of {split}: stopping')
                dur = r['end'] - r['start']
                if dur > max_s or len(r['tokens']) > 0.8 * dur * 25:  # too long, or sung faster than the model's frame rate allows
                    dropped += 1
                    continue
                r['dir'] = d
                r['sets'] = [a for a in audio_sets if (d / a / f'{r["song"]}.npy').exists()]
                held = zlib.crc32(r['song'].encode()) % 1000 < valid_pct * 10
                if held:
                    if r['conf'] >= min_conf:
                        self.valid.append(r)
                        for v in valid_sets:
                            if (d / v / f'{r["song"]}.npy').exists():
                                self.valid_by_set[v].append({**r, 'set': v})
                elif r['conf'] >= min_conf and r['sets']:
                    self.train.append(r)
                else:
                    dropped += 1
        self.dropped = dropped

    def epoch_rows(self, k: int, rng: random.Random) -> list[dict]:
        """Every training piece in k of its audio versions, picked at random."""
        return [{**r, 'set': a} for r in self.train for a in rng.sample(r['sets'], min(k, len(r['sets'])))]

    def wave(self, r: dict) -> torch.Tensor:
        sub = r.get('set', 'audio')
        key = f'{r["dir"]}|{sub}|{r["song"]}'
        if key not in self.audio:
            self.audio[key] = np.load(r['dir'] / sub / f'{r["song"]}.npy', mmap_mode='r')
        y = self.audio[key][int(r['start'] * SR): int(r['end'] * SR)]
        return torch.from_numpy(np.asarray(y, dtype=np.float32) / 32768.0)

    @staticmethod
    def batches(rows: list[dict], max_duration: float, rng: random.Random | None) -> list[list[dict]]:
        """Pieces of similar length together, at most max_duration seconds of padded audio per batch."""
        rows = sorted(rows, key=lambda r: (r['end'] - r['start']) * (rng.uniform(0.9, 1.1) if rng else 1.0))
        out, cur, longest = [], [], 0.0
        for r in rows:
            dur = r['end'] - r['start']
            if cur and max(longest, dur) * (len(cur) + 1) > max_duration:
                out.append(cur)
                cur, longest = [], 0.0
            cur.append(r)
            longest = max(longest, dur)
        if cur:
            out.append(cur)
        if rng:
            rng.shuffle(out)
        return out


def features(waves: list[torch.Tensor], device, train: bool, rng: random.Random) -> tuple[torch.Tensor, torch.Tensor]:
    import torchaudio

    feats = []
    for y in waves:
        y = y.to(device)
        if train:
            speed = rng.choice([0.9, 1.0, 1.0, 1.1])
            if speed != 1.0:
                y = torchaudio.functional.resample(y, int(SR * speed), SR)
            y = y * 10 ** (rng.uniform(-18.0, 6.0) / 20)
        f = torchaudio.compliance.kaldi.fbank(y[None], num_mel_bins=80, sample_frequency=SR, frame_length=25,
                                              frame_shift=10, dither=0.0, snip_edges=False, low_freq=20,
                                              high_freq=-400, energy_floor=0.0, window_type='povey')
        if train:
            fill = f.mean()
            for _ in range(2):
                w = rng.randint(0, 10)
                a = rng.randint(0, 80 - w)
                f[:, a:a + w] = fill
            for _ in range(max(1, len(f) // 250)):
                w = rng.randint(0, 20)
                a = rng.randint(0, max(0, len(f) - w))
                f[a:a + w] = fill
        feats.append(f)
    lens = torch.tensor([len(f) for f in feats], device=device)
    x = torch.nn.utils.rnn.pad_sequence(feats, batch_first=True, padding_value=math.log(1e-10))
    return x, lens


def ctc_loss(model, x, lens, rows, device):
    log_probs, out_lens = model(x, lens)
    targets = torch.tensor([t for r in rows for t in r['tokens']], dtype=torch.long, device=device)
    target_lens = torch.tensor([len(r['tokens']) for r in rows], dtype=torch.long, device=device)
    loss = F.ctc_loss(log_probs.permute(1, 0, 2).float(), targets, out_lens, target_lens, blank=0,
                      reduction='sum', zero_infinity=True)
    return loss, log_probs, out_lens


@torch.no_grad()
def validate(model, data: Pieces, device, max_duration: float) -> dict:
    """Validation loss / token error on every --valid-sets version; the first one is reported at the top level."""
    out = {}
    for k, (name, rows) in enumerate(data.valid_by_set.items()):
        v = validate_rows(model, data, rows, device, max_duration)
        if k == 0:
            out.update(v)
        out[name] = v
    return out


@torch.no_grad()
def validate_rows(model, data: Pieces, valid: list[dict], device, max_duration: float) -> dict:
    from rapidfuzz.distance import Levenshtein

    model.eval()
    rng = random.Random(0)
    loss_sum = frames = errs = chars = 0
    for rows in Pieces.batches(valid, max_duration, None):
        x, lens = features([data.wave(r) for r in rows], device, False, rng)
        loss, log_probs, out_lens = ctc_loss(model, x, lens, rows, device)
        loss_sum += float(loss)
        frames += int(out_lens.sum())
        best = log_probs.argmax(-1).cpu().numpy()
        for k, r in enumerate(rows):
            ids = best[k, : int(out_lens[k])]
            heard = [int(i) for j, i in enumerate(ids) if i != 0 and (j == 0 or i != ids[j - 1])]
            errs += Levenshtein.distance(heard, r['tokens'])
            chars += len(r['tokens'])
    model.train()
    return {'loss_per_frame': loss_sum / max(frames, 1), 'token_err': errs / max(chars, 1)}


def make_model(args):
    if args.init_onnx:
        from onnx_init import OnnxNet
        return OnnxNet(args.init_onnx)
    return build()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--icefall', type=Path, help='icefall checkout (needed with --init)')
    ap.add_argument('--data', required=True, help='one or more prep.py output folders, comma-separated')
    ap.add_argument('--init', type=Path, help='icefall checkpoint to start from')
    ap.add_argument('--init-onnx', type=Path, help="float ONNX file of one of the site's models to start from (see onnx_init.py)")
    ap.add_argument('--lr', type=float, default=2e-5, help='--init-onnx: peak learning rate of AdamW')
    ap.add_argument('--warmup', type=int, default=200, help='--init-onnx: steps of linear warm-up')
    ap.add_argument('--accum', type=int, default=1, help='--init-onnx: batches added up per optimizer step')
    ap.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--min-conf', type=float, default=-4.0)
    ap.add_argument('--valid-pct', type=float, default=5.0)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--avg-from', type=int, default=0, help='first epoch in the average (default: the second half)')
    ap.add_argument('--max-duration', type=float, default=240.0, help='seconds of padded audio per batch')
    ap.add_argument('--max-piece', type=float, default=20.0)
    ap.add_argument('--base-lr', type=float, default=0.0045)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--max-steps', type=int, default=0, help='stop early (for a quick try)')
    ap.add_argument('--split', type=Path, help='split.py file: only its training songs may appear')
    ap.add_argument('--audio-sets', default='audio', help='audio versions to train on (sub-folders of each data folder)')
    ap.add_argument('--valid-sets', default='', help='versions to validate on (default: the first audio set)')
    ap.add_argument('--versions-per-epoch', type=int, default=1)
    ap.add_argument('--average', default='', help='A-B: average saved epochs A..B in --out and score it (no training)')
    args = ap.parse_args()

    warnings.filterwarnings('ignore')
    if bool(args.init) == bool(args.init_onnx):
        sys.exit('give either --init (icefall checkpoint, with --icefall) or --init-onnx (float ONNX file)')
    if args.init:
        if not args.icefall:
            sys.exit('--init needs --icefall')
        use_icefall(args.icefall)

    args.out.mkdir(parents=True, exist_ok=True)
    logfile = args.out / 'train.log'
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)

    audio_sets = args.audio_sets.split(',')
    valid_sets = args.valid_sets.split(',') if args.valid_sets else audio_sets[:1]
    data = Pieces([Path(p) for p in args.data.split(',')], args.min_conf, args.valid_pct, args.max_piece,
                  audio_sets, valid_sets, args.split)
    hours = sum(r['end'] - r['start'] for r in data.train) / 3600
    log(f'train {len(data.train)} pieces ({hours:.1f} h) from {len({r["song"] for r in data.train})} songs, '
        f'valid {len(data.valid)} pieces from {len({r["song"] for r in data.valid})} songs, '
        f'{data.dropped} pieces left out', logfile)
    for a in audio_sets:
        n = [r for r in data.train if a in r['sets']]
        log(f'  version {a}: {len(n)} pieces, {sum(r["end"] - r["start"] for r in n) / 3600:.1f} h', logfile)
    log(f'  valid pieces per version: { {k: len(v) for k, v in data.valid_by_set.items()} }', logfile)

    if args.average:
        a, b = (int(x) for x in args.average.split('-'))
        avg = None
        for e in range(a, b + 1):
            st = torch.load(str(args.out / f'epoch-{e}.pt'), map_location='cpu', weights_only=False)['model']
            if avg is None:
                avg = {k: t.clone().double() if t.is_floating_point() else t.clone() for k, t in st.items()}
            else:
                for k, t in st.items():
                    if t.is_floating_point():
                        avg[k] += t.double()
        avg = {k: (t / (b - a + 1)).float() if t.is_floating_point() else t for k, t in avg.items()}
        path = args.out / f'avg-{a}-{b}.pt'
        torch.save({'model': avg, 'epochs': [a, b]}, path)
        model = make_model(args)
        model.load_state_dict(avg)
        model.to(device)
        v = validate(model, data, device, args.max_duration)
        log(f'average of epochs {a}-{b} -> {path.name}: valid loss/frame {v["loss_per_frame"]:.3f}, '
            f'token error {v["token_err"]:.3f}; {json.dumps({k: x for k, x in v.items() if isinstance(x, dict)})}', logfile)
        return

    model = make_model(args)
    if args.init_onnx:
        log(f'start: {args.init_onnx} run in PyTorch, {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M weights, all trainable'
            + (f'; graph repaired: {model.repaired}' if model.repaired else '')
            + ('; padding masks added (the file has none)' if model.pad_masks else ''), logfile)
        model.to(device).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.0)
        scheduler = None
        per_epoch = len(Pieces.batches(data.epoch_rows(args.versions_per_epoch, random.Random(0)), args.max_duration, None))
        total_steps = max(1, (args.max_steps or args.epochs * per_epoch) // args.accum)
        recent_norms: list[float] = []
    else:
        from optim import Eden, ScaledAdam

        left = load_checkpoint(model, args.init)
        if left['missing'] or left['unexpected']:
            sys.exit(f'checkpoint does not fit the model: {left}')
        model.to(device).train()
        optimizer = ScaledAdam(model.parameters(), lr=args.base_lr, clipping_scale=2.0)
        scheduler = Eden(optimizer, lr_batches=100000, lr_epochs=100)
    lr_now, updates = args.base_lr, 0

    start_avg = args.avg_from or args.epochs // 2 + 1
    avg, n_avg, step = None, 0, 0
    v = validate(model, data, device, args.max_duration)
    log(f'before training: valid loss/frame {v["loss_per_frame"]:.3f}, token error {v["token_err"]:.3f}', logfile)
    history = [{'epoch': 0, **v}]

    for epoch in range(1, args.epochs + 1):
        if scheduler:
            scheduler.step_epoch(epoch - 1)
        t0, loss_sum, frames = time.time(), 0.0, 0
        batches = Pieces.batches(data.epoch_rows(args.versions_per_epoch, rng), args.max_duration, rng)
        for k, rows in enumerate(batches, 1):
            step += 1
            set_batch_count(model, 100000 + step)
            x, lens = features([data.wave(r) for r in rows], device, True, rng)
            loss, _, out_lens = ctc_loss(model, x, lens, rows, device)
            if not torch.isfinite(loss):
                log(f'epoch {epoch} batch {k}: loss is not a number, batch skipped', logfile)
                optimizer.zero_grad()
                continue
            loss.backward()
            if scheduler:
                scheduler.step_batch(step)
                optimizer.step()
                optimizer.zero_grad()
                lr_now = scheduler.get_last_lr()[0]
            elif step % args.accum == 0 or k == len(batches):
                updates += 1
                if updates <= args.warmup:
                    lr_now = args.lr * updates / args.warmup
                else:
                    done = min(1.0, (updates - args.warmup) / max(1, total_steps - args.warmup))
                    lr_now = args.lr * (0.1 + 0.45 * (1 + math.cos(math.pi * done)))
                for group in optimizer.param_groups:
                    group['lr'] = lr_now
                limit = 2.0 * float(np.median(recent_norms)) if len(recent_norms) >= 20 else float('inf')
                norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), limit))
                if math.isfinite(norm):
                    recent_norms = (recent_norms + [norm])[-200:]
                    optimizer.step()
                else:
                    log(f'epoch {epoch} batch {k}: gradient is not a number, step skipped', logfile)
                optimizer.zero_grad()
            loss_sum += float(loss)
            frames += int(out_lens.sum())
            if k % 50 == 0 or k == len(batches):
                vram = f', VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GB' if device.type == 'cuda' else ''
                log(f'epoch {epoch} batch {k}/{len(batches)}: loss/frame {loss_sum / frames:.3f}, '
                    f'lr {lr_now:.3g}, {time.time() - t0:.0f} s{vram}', logfile)
            if args.max_steps and step >= args.max_steps:
                break
        v = validate(model, data, device, args.max_duration)
        history.append({'epoch': epoch, 'train_loss_per_frame': loss_sum / max(frames, 1), **v})
        log(f'epoch {epoch} done in {time.time() - t0:.0f} s: train loss/frame {loss_sum / max(frames, 1):.3f}, '
            f'valid loss/frame {v["loss_per_frame"]:.3f}, token error {v["token_err"]:.3f}; '
            + ', '.join(f'{k} {x["loss_per_frame"]:.3f}/{x["token_err"]:.3f}' for k, x in v.items() if isinstance(x, dict)), logfile)
        state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        torch.save({'model': state, 'epoch': epoch, 'args': {k: str(x) for k, x in vars(args).items()}},
                   args.out / f'epoch-{epoch}.pt')
        if epoch >= start_avg:
            n_avg += 1
            if avg is None:
                avg = {k: t.clone().double() if t.is_floating_point() else t.clone() for k, t in state.items()}
            else:
                for k, t in state.items():
                    if t.is_floating_point():
                        avg[k] += (t.double() - avg[k]) / n_avg
            torch.save({'model': {k: t.float() if t.is_floating_point() else t for k, t in avg.items()},
                        'epochs': [start_avg, epoch]}, args.out / 'averaged.pt')
        (args.out / 'history.json').write_text(json.dumps(history, indent=1), encoding='utf-8')
        if args.max_steps and step >= args.max_steps:
            break
    log('training done', logfile)


if __name__ == '__main__':
    main()
