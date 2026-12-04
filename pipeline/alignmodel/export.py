"""
Turn a checkpoint into the file the site loads: model.onnx and model.int8.onnx with inputs
x (N, T, 80) and x_lens, output log_probs at 25 frames per second, the same shape as the
online models, so it drops into public/models.json together with its tokens.txt.

  python export.py --icefall C:/Users/AFA/urktv-work/code/icefall \
      --ckpt C:/Users/AFA/urktv-work/models/align/ckpt-small-0401/pretrained.pt \
      --out C:/Users/AFA/urktv-work/models/align/base-0401
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from zipctc import build, load_checkpoint, use_icefall  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--icefall', required=True, type=Path)
    ap.add_argument('--ckpt', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    args = ap.parse_args()

    warnings.filterwarnings('ignore')
    use_icefall(args.icefall)
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from scaling_converter import convert_scaled_to_non_scaled

    model = build()
    left = load_checkpoint(model, args.ckpt)
    if left['missing'] or left['unexpected']:
        sys.exit(f'checkpoint does not fit the model: {left}')
    model.eval()

    x = torch.randn(1, 700, 80)
    x_lens = torch.tensor([700], dtype=torch.int64)
    with torch.no_grad():
        want = model(x, x_lens)[0].numpy()

    convert_scaled_to_non_scaled(model, inplace=True, is_onnx=True)
    args.out.mkdir(parents=True, exist_ok=True)
    f32, i8 = args.out / 'model.onnx', args.out / 'model.int8.onnx'
    with torch.no_grad():
        traced = torch.jit.trace(model, (torch.zeros(1, 100, 80), torch.tensor([100], dtype=torch.int64)))
        torch.onnx.export(traced, (torch.zeros(1, 100, 80), torch.tensor([100], dtype=torch.int64)), str(f32),
                          opset_version=13, input_names=['x', 'x_lens'], output_names=['log_probs', 'log_probs_len'],
                          dynamic_axes={'x': {0: 'N', 1: 'T'}, 'x_lens': {0: 'N'},
                                        'log_probs': {0: 'N', 1: 'T'}, 'log_probs_len': {0: 'N'}}, dynamo=False)
    quantize_dynamic(model_input=str(f32), model_output=str(i8), op_types_to_quantize=['MatMul'],
                     weight_type=QuantType.QInt8)

    import onnxruntime as ort
    for path in (f32, i8):
        sess = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
        got = sess.run(['log_probs'], {'x': x.numpy(), 'x_lens': x_lens.numpy()})[0]
        same = float(np.mean(got.argmax(-1) == want.argmax(-1)))
        print(f'{path.name}: {path.stat().st_size / 2**20:.1f} MB, shape {got.shape}, '
              f'max |diff| vs PyTorch {np.abs(got - want).max():.3f}, same best token on {100 * same:.1f}% of frames')


if __name__ == '__main__':
    main()
