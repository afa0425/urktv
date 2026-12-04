"""
The lyric-alignment model in plain PyTorch, so it can be trained on Windows.

The network is icefall's Zipformer2 with a CTC head (Apache-2.0, code used unchanged from an
icefall checkout).  icefall normally needs k2, which has no GPU build for Windows; the model
itself only uses six small activation functions from k2, so they are written here in plain
PyTorch and offered under the same names.  Nothing else of k2, lhotse or the icefall package
is needed.

  from zipctc import build, load_checkpoint
  model = build()                               # the 2025-04-01 small config
  load_checkpoint(model, 'pretrained.pt')
  log_probs, lens = model(features, feature_lens)   # features: (N, T, 80) Kaldi fbank of [-1, 1] audio
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import torch
import torch.nn as nn


def _install_stubs() -> None:
    if 'k2' not in sys.modules:
        k2 = types.ModuleType('k2')

        def swoosh_l(x):
            return torch.logaddexp(torch.zeros((), dtype=x.dtype, device=x.device), x - 4.0) - 0.08 * x - 0.035

        def swoosh_r(x):
            return torch.logaddexp(torch.zeros((), dtype=x.dtype, device=x.device), x - 1.0) - 0.08 * x - 0.313261687

        k2.swoosh_l = k2.swoosh_l_forward = swoosh_l
        k2.swoosh_r = k2.swoosh_r_forward = swoosh_r
        k2.swoosh_l_forward_and_deriv = lambda x: (swoosh_l(x), torch.sigmoid(x - 4.0) - 0.08)
        k2.swoosh_r_forward_and_deriv = lambda x: (swoosh_r(x), torch.sigmoid(x - 1.0) - 0.08)
        sys.modules['k2'] = k2
    if 'icefall' not in sys.modules:
        pkg, utils = types.ModuleType('icefall'), types.ModuleType('icefall.utils')

        def torch_autocast(device_type='cuda', **kwargs):
            return torch.amp.autocast(device_type=device_type, **kwargs)

        utils.torch_autocast = torch_autocast
        pkg.utils = utils
        sys.modules['icefall'], sys.modules['icefall.utils'] = pkg, utils
    if 'encoder_interface' not in sys.modules:  # a symlink in the checkout, which Windows gets as a text file
        mod = types.ModuleType('encoder_interface')

        class EncoderInterface(nn.Module):
            pass

        mod.EncoderInterface = EncoderInterface
        sys.modules['encoder_interface'] = mod
    if 'lhotse' not in sys.modules:  # optim.py only wants fix_random_seed
        pkg, utils = types.ModuleType('lhotse'), types.ModuleType('lhotse.utils')

        def fix_random_seed(seed: int) -> None:
            import random

            import numpy as np
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)

        utils.fix_random_seed = fix_random_seed
        pkg.utils = utils
        sys.modules['lhotse'], sys.modules['lhotse.utils'] = pkg, utils


def use_icefall(checkout: str | Path) -> None:
    """Make icefall's zipformer recipe importable (zipformer.py, scaling.py, subsampling.py, optim.py)."""
    _install_stubs()
    recipe = str(Path(checkout) / 'egs' / 'librispeech' / 'ASR' / 'zipformer')
    if recipe not in sys.path:
        sys.path.insert(0, recipe)


# csukuangfj/icefall-streaming-zipformer-small-ctc-zh-2025-04-01 (its export.sh)
SMALL_0401 = dict(num_encoder_layers=(2, 2, 2, 2, 2, 2), feedforward_dim=(512, 768, 768, 768, 768, 768),
                  encoder_dim=(192, 256, 256, 256, 256, 256), encoder_unmasked_dim=(192, 192, 192, 192, 192, 192),
                  causal=True)


def make_pad_mask(lengths: torch.Tensor, max_len: int = 0) -> torch.Tensor:
    max_len = max(max_len, int(lengths.max()))
    return torch.arange(max_len, device=lengths.device)[None, :] >= lengths[:, None]


class CtcModel(nn.Module):
    """encoder_embed + Zipformer2 + CTC head, with the same parameter names as icefall's AsrModel."""

    def __init__(self, encoder_embed: nn.Module, encoder: nn.Module, encoder_dim: int, vocab_size: int):
        super().__init__()
        self.encoder_embed = encoder_embed
        self.encoder = encoder
        self.ctc_output = nn.Sequential(nn.Dropout(p=0.1), nn.Linear(encoder_dim, vocab_size), nn.LogSoftmax(dim=-1))

    def forward(self, x: torch.Tensor, x_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, x_lens = self.encoder_embed(x, x_lens)
        mask = make_pad_mask(x_lens, x.shape[1])
        out, out_lens = self.encoder(x.permute(1, 0, 2), x_lens, mask)
        return self.ctc_output(out.permute(1, 0, 2)), out_lens


def build(config: dict = SMALL_0401, vocab_size: int = 1000) -> CtcModel:
    """The site feeds whole 7-second windows, never a live stream, so the model always looks at the
    whole window (chunk size -1); the streaming checkpoint was also trained with that setting in its mix."""
    from scaling import ScheduledFloat
    from subsampling import Conv2dSubsampling
    from zipformer import Zipformer2

    c = config
    embed = Conv2dSubsampling(in_channels=80, out_channels=c['encoder_dim'][0],
                              dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)))
    encoder = Zipformer2(
        output_downsampling_factor=2, downsampling_factor=(1, 2, 4, 8, 4, 2),
        num_encoder_layers=c['num_encoder_layers'], encoder_dim=c['encoder_dim'],
        encoder_unmasked_dim=c['encoder_unmasked_dim'], query_head_dim=32, pos_head_dim=4, value_head_dim=12,
        pos_dim=48, num_heads=(4, 4, 4, 8, 4, 4), feedforward_dim=c['feedforward_dim'],
        cnn_module_kernel=(31, 31, 15, 15, 15, 31), dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)),
        warmup_batches=4000.0, causal=c['causal'], chunk_size=(-1,), left_context_frames=(-1,))
    return CtcModel(embed, encoder, max(c['encoder_dim']), vocab_size)


def load_checkpoint(model: CtcModel, path: str | Path) -> dict:
    """Loads an icefall checkpoint (or one saved by train.py here).  Returns what did not match."""
    ckpt = torch.load(str(path), map_location='cpu', weights_only=False)
    state = ckpt['model'] if 'model' in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    return {'missing': list(missing), 'unexpected': list(unexpected)}
