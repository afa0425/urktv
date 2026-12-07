"""
Turn a checkpoint into the file the site loads: model.onnx and model.int8.onnx with inputs
x (N, T, 80) and x_lens, output log_probs at 25 frames per second, the same shape as the
online models, so it drops into public/models.json together with its tokens.txt.

  python export.py --icefall C:/Users/AFA/urktv-work/code/icefall \
      --ckpt C:/Users/AFA/urktv-work/models/align/ckpt-small-0401/pretrained.pt \
      --out C:/Users/AFA/urktv-work/models/align/base-0401

A model trained with train.py --init-onnx (one of the site's own models, see onnx_init.py) goes back
into the graph it came from:

  python export.py --init-onnx C:/Users/AFA/urktv-work/models/align/small-fp32/model.onnx       --ckpt C:/Users/AFA/urktv-work/exp/align-site-small/averaged.pt       --out C:/Users/AFA/urktv-work/models/align/urktv-site-small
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


def export_onnx_init(args) -> None:
    """Weights trained from a site ONNX model, written back into that model's graph (float and int8)."""
    import shutil

    import onnxruntime as ort
    from onnx_init import OnnxNet, load_weights, quantize_int8

    model = OnnxNet(args.init_onnx)
    left = load_weights(model, args.ckpt)
    if left['missing'] or left['unexpected']:
        sys.exit(f'checkpoint does not fit the model: {left}')
    model.eval()
    args.out.mkdir(parents=True, exist_ok=True)
    f32, i8 = args.out / 'model.onnx', args.out / 'model.int8.onnx'
    model.save_onnx(f32)
    quantize_int8(f32, i8)
    tokens = args.init_onnx.parent / 'tokens.txt'
    if tokens.exists():
        shutil.copyfile(tokens, args.out / 'tokens.txt')
    for frames in (700, 437):      # the site's 7 s window, and an odd length
        x = torch.randn(1, frames, 80)
        x_lens = torch.tensor([frames], dtype=torch.int64)
        with torch.no_grad():
            want = model(x, x_lens)[0].numpy()
        for path in (f32, i8):
            sess = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
            got = sess.run(['log_probs'], {'x': x.numpy(), 'x_lens': x_lens.numpy()})[0]
            same = float(np.mean(got.argmax(-1) == want.argmax(-1)))
            print(f'{path.name}: {path.stat().st_size / 2**20:.1f} MB, {frames} frames -> shape {got.shape}, '
                  f'max |diff| vs PyTorch {np.abs(got - want).max():.3f}, same best token on {100 * same:.1f}% of frames')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--icefall', type=Path)
    ap.add_argument('--init-onnx', type=Path, help='the float ONNX file training started from (train.py --init-onnx)')
    ap.add_argument('--ckpt', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    args = ap.parse_args()

    warnings.filterwarnings('ignore')
    if args.init_onnx:
        return export_onnx_init(args)
    if not args.icefall:
        sys.exit('--icefall is needed for an icefall checkpoint')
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
