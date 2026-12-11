"""
Export an RMVPE checkpoint to ONNX in the shape the site's pitch worker runs (extension/src/alignworker.ts):
  input  "audio"     float32 [1, N]          16 kHz mono (the worker sends ~2.6 s pieces)
  output "salience"  float32 [1, T, 360]     T = N // 160 + 1, frame i at i * 10 ms
The mel front end is inside the graph (conv1d STFT, no ONNX STFT op), so wasm and WebGPU both run it.

What the worker must know about this model (put it in public/models.json next to the url):
  bins     cents = 1997.38 + 20 k (31.7 .. 1976 Hz); FCPE's are spread 32.7 .. 1975.5 Hz, so the worker's
           FCPE_CENTS table must come from the model entry instead of being fixed
  frame    i * 10 ms (FCPE: i * 10 ms + 5 ms)
  voiced   peak salience > 0.03 (RVC's default; FCPE uses 0.33)
  input    the full mix works (that is what we train it for); the separated vocal still works too

  python pipeline/pitchmodel/export_onnx.py --ckpt C:/Users/AFA/urktv-work/models/pitch/rmvpe.pt --out rmvpe.onnx
  python pipeline/pitchmodel/export_onnx.py --ckpt .../rmvpe_ft_v1/best.pt --out urktv-pitch-v1.onnx [--fp16]
--fp16 also writes <out>.fp16.onnx: float16 weights, float32 compute (fp16w.py), half the download.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rmvpe_model import Waveform2Salience, load_net  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--opset', type=int, default=17)
    ap.add_argument('--fp16', action='store_true', help='also write <out>.fp16.onnx (float16 weights, float32 compute)')
    args = ap.parse_args()

    model = Waveform2Salience(load_net(args.ckpt)).eval()
    x = (torch.randn(1, 41600) * 0.1).clamp(-1, 1)
    torch.onnx.export(model, (x,), args.out, input_names=['audio'], output_names=['salience'],
                      dynamic_axes={'audio': {1: 'samples'}, 'salience': {1: 'frames'}},
                      opset_version=args.opset, dynamo=False)
    import onnxruntime as ort

    sess = ort.InferenceSession(args.out, providers=['CPUExecutionProvider'])
    for n in (41600, 16000 * 3 + 50, 16000 * 7 + 123):  # other lengths than the traced one
        a = (torch.randn(1, n) * 0.1).clamp(-1, 1)
        with torch.no_grad():
            ref = model(a).numpy()
        got = sess.run(None, {'audio': a.numpy()})[0]
        print(f'N={n}: out {list(got.shape)} (expect T={n // 160 + 1}), max |onnx - torch| {float(np.abs(got - ref).max()):.2e}')
    print(f'{args.out}: {os.path.getsize(args.out) / 1e6:.1f} MB')
    if args.fp16:
        from fp16w import fp16_storage

        p16 = str(Path(args.out).with_suffix('')) + '.fp16.onnx'
        fp16_storage(args.out, p16)
        got = ort.InferenceSession(p16, providers=['CPUExecutionProvider']).run(None, {'audio': a.numpy()})[0]
        print(f'{p16}: {os.path.getsize(p16) / 1e6:.1f} MB, max |fp16 - torch| {float(np.abs(got - ref).max()):.2e}')


if __name__ == '__main__':
    main()
