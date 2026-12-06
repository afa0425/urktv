"""
Export the fast student (MSST mdx23c) to ONNX with the same input/output as UVR-MDX-NET 9703:
  input  "input"  [1, 4, dim_f, dim_t] float32  complex STFT of the stereo mix (L re, L im, R re, R im)
  output "output" [1, 4, dim_f, dim_t] float32  complex STFT of the vocal
i.e. the network without its STFT / iSTFT, which the site does itself (src/separate/mdx.ts).

Without --ckpt it exports randomly initialised weights: that is the CPU check that the graph exports,
that onnxruntime gives the same numbers as PyTorch, and how big the file is.

  venv-msst/Scripts/python.exe pipeline/sepmodel/student_onnx.py --out C:/Users/AFA/urktv-work/exp/student_check.onnx
  venv-msst/Scripts/python.exe pipeline/sepmodel/student_onnx.py --ckpt <best.ckpt> --out student_fast.onnx
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

MSST = Path('C:/Users/AFA/urktv-work/code/msst')
HERE = Path(__file__).resolve().parent


class Core(torch.nn.Module):
    """TFC_TDF_net.forward between self.stft(x) and self.stft.inverse(x)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        n = self.net
        mix = x = n.cac2cws(x)
        first = x = n.first_conv(x)
        x = x.transpose(-1, -2)
        skips = []
        for block in n.encoder_blocks:
            x = block.tfc_tdf(x)
            skips.append(x)
            x = block.downscale(x)
        x = n.bottleneck_block(x)
        for block in n.decoder_blocks:
            x = block.upscale(x)
            x = torch.cat([x, skips.pop()], 1)
            x = block.tfc_tdf(x)
        x = x.transpose(-1, -2) * first
        x = n.final_conv(torch.cat([mix, x], 1))
        return n.cws2cac(x)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=str(HERE / 'configs' / 'student_mdx23c_fast.yaml'))
    ap.add_argument('--ckpt', default='')
    ap.add_argument('--out', required=True)
    ap.add_argument('--opset', type=int, default=17)
    args = ap.parse_args()

    sys.path.insert(0, str(MSST))
    os.chdir(MSST)
    from utils.settings import get_model_from_config

    net, config = get_model_from_config('mdx23c', args.config)
    if args.ckpt:
        sd = torch.load(args.ckpt, map_location='cpu', weights_only=False)
        for key in ('model_state_dict', 'state_dict'):
            if key in sd:
                sd = sd[key]
                break
        sd = {k.removeprefix('_orig_mod.').removeprefix('module.'): v for k, v in sd.items()}
        net.load_state_dict(sd, strict=True)
    net.eval()
    core = Core(net).eval()
    n_params = sum(p.numel() for p in net.parameters())
    shape = (1, 4, config.audio.dim_f, config.audio.dim_t)
    x = torch.randn(shape)

    # the core must give exactly what the full model gives (STFT -> core -> iSTFT)
    wave = torch.randn(1, 2, config.audio.chunk_size) * 0.1
    with torch.no_grad():
        full = net(wave)
        spec = core(net.stft(wave))
        via_core = net.stft.inverse(spec.reshape(1, 1, -1, *spec.shape[-2:]))
    print(f'params {n_params / 1e6:.2f} M; core vs full model max diff {float((full - via_core).abs().max()):.2e}')

    torch.onnx.export(core, (x,), args.out, input_names=['input'], output_names=['output'],
                      opset_version=args.opset, dynamo=False)
    size = os.path.getsize(args.out)
    import onnxruntime as ort

    sess = ort.InferenceSession(args.out, providers=['CPUExecutionProvider'])
    with torch.no_grad():
        ref = core(x).numpy()
    got = sess.run(None, {'input': x.numpy()})[0]
    print(f'ONNX {args.out}: {size / 1e6:.1f} MB, in {list(shape)} out {list(got.shape)}, '
          f'max |onnx - torch| {float(np.abs(got - ref).max()):.2e}')


if __name__ == '__main__':
    main()
