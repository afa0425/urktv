"""
RMVPE network, mel front end and decoding, in one small file so it can be trained and exported.

The network (E2E: deep U-Net + BiGRU + 360 sigmoid bins) and the mel settings are taken from
RVC-Project/Retrieval-based-Voice-Conversion-WebUI infer/rmvpe.py (MIT License,
Copyright (c) 2023 liujing04, 源文雨, Ftps), which matches the MIT weights rmvpe.pt from
huggingface.co/lj1995/VoiceConversionWebUI.  The paper's own code (github.com/Dream-High/RMVPE,
Apache-2.0) uses 256 mel bins, so those weights do not load into it.

Frames: 16 kHz mono, hop 160 (10 ms), window 1024, 128 mel bins 30..8000 Hz, centred
(frame i is at i * 10 ms).  Bin k = 1997.38 + 20 k cents above 10 Hz (31.7 .. 1976 Hz).

The mel is computed with a fixed conv1d (the Fourier basis times a Hann window) instead of
torch.stft, so the same module exports to ONNX with waveform input (what the site's pitch worker
feeds).  It gives the same numbers as torch.stft(center=True, reflect) up to float rounding.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SR = 16000
HOP = 160
WIN = 1024
N_MELS = 128
N_BINS = 360
CENTS0 = 1997.3794084376191
CENTS_STEP = 20.0


# ---------- network (as in RVC infer/rmvpe.py) ----------

class BiGRU(nn.Module):
    def __init__(self, input_features, hidden_features, num_layers):
        super().__init__()
        self.gru = nn.GRU(input_features, hidden_features, num_layers=num_layers, batch_first=True, bidirectional=True)

    def forward(self, x):
        return self.gru(x)[0]


class ConvBlockRes(nn.Module):
    def __init__(self, in_channels, out_channels, momentum=0.01):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, (3, 3), (1, 1), (1, 1), bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum), nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, (3, 3), (1, 1), (1, 1), bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum), nn.ReLU())
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, (1, 1))

    def forward(self, x):
        return self.conv(x) + (self.shortcut(x) if hasattr(self, 'shortcut') else x)


class ResEncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, n_blocks=1, momentum=0.01):
        super().__init__()
        self.conv = nn.ModuleList([ConvBlockRes(in_channels, out_channels, momentum)]
                                  + [ConvBlockRes(out_channels, out_channels, momentum) for _ in range(n_blocks - 1)])
        self.kernel_size = kernel_size
        if kernel_size is not None:
            self.pool = nn.AvgPool2d(kernel_size=kernel_size)

    def forward(self, x):
        for conv in self.conv:
            x = conv(x)
        return (x, self.pool(x)) if self.kernel_size is not None else x


class Encoder(nn.Module):
    def __init__(self, in_channels, in_size, n_encoders, kernel_size, n_blocks, out_channels=16, momentum=0.01):
        super().__init__()
        self.bn = nn.BatchNorm2d(in_channels, momentum=momentum)
        self.layers = nn.ModuleList()
        for _ in range(n_encoders):
            self.layers.append(ResEncoderBlock(in_channels, out_channels, kernel_size, n_blocks, momentum=momentum))
            in_channels, out_channels, in_size = out_channels, out_channels * 2, in_size // 2
        self.out_size, self.out_channel = in_size, out_channels

    def forward(self, x):
        skips = []
        x = self.bn(x)
        for layer in self.layers:
            t, x = layer(x)
            skips.append(t)
        return x, skips


class Intermediate(nn.Module):
    def __init__(self, in_channels, out_channels, n_inters, n_blocks, momentum=0.01):
        super().__init__()
        self.layers = nn.ModuleList([ResEncoderBlock(in_channels, out_channels, None, n_blocks, momentum)]
                                    + [ResEncoderBlock(out_channels, out_channels, None, n_blocks, momentum)
                                       for _ in range(n_inters - 1)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class ResDecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride, n_blocks=1, momentum=0.01):
        super().__init__()
        out_padding = (0, 1) if stride == (1, 2) else (1, 1)
        self.conv1 = nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, (3, 3), stride, (1, 1), output_padding=out_padding, bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum), nn.ReLU())
        self.conv2 = nn.ModuleList([ConvBlockRes(out_channels * 2, out_channels, momentum)]
                                   + [ConvBlockRes(out_channels, out_channels, momentum) for _ in range(n_blocks - 1)])

    def forward(self, x, skip):
        x = torch.cat((self.conv1(x), skip), dim=1)
        for conv in self.conv2:
            x = conv(x)
        return x


class Decoder(nn.Module):
    def __init__(self, in_channels, n_decoders, stride, n_blocks, momentum=0.01):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(n_decoders):
            self.layers.append(ResDecoderBlock(in_channels, in_channels // 2, stride, n_blocks, momentum))
            in_channels //= 2

    def forward(self, x, skips):
        for i, layer in enumerate(self.layers):
            x = layer(x, skips[-1 - i])
        return x


class DeepUnet(nn.Module):
    def __init__(self, kernel_size, n_blocks, en_de_layers=5, inter_layers=4, in_channels=1, en_out_channels=16):
        super().__init__()
        self.encoder = Encoder(in_channels, 128, en_de_layers, kernel_size, n_blocks, en_out_channels)
        self.intermediate = Intermediate(self.encoder.out_channel // 2, self.encoder.out_channel, inter_layers, n_blocks)
        self.decoder = Decoder(self.encoder.out_channel, en_de_layers, kernel_size, n_blocks)

    def forward(self, x):
        x, skips = self.encoder(x)
        return self.decoder(self.intermediate(x), skips)


class E2E(nn.Module):
    """mel (B, 128, T) with T a multiple of 32  ->  salience (B, T, 360) in 0..1"""

    def __init__(self, n_blocks=4, n_gru=1, kernel_size=(2, 2), en_de_layers=5, inter_layers=4, in_channels=1,
                 en_out_channels=16):
        super().__init__()
        self.unet = DeepUnet(kernel_size, n_blocks, en_de_layers, inter_layers, in_channels, en_out_channels)
        self.cnn = nn.Conv2d(en_out_channels, 3, (3, 3), padding=(1, 1))
        self.fc = nn.Sequential(BiGRU(3 * N_MELS, 256, n_gru), nn.Linear(512, N_BINS), nn.Dropout(0.25), nn.Sigmoid())

    def logits(self, mel):
        """Pre-sigmoid output, for a numerically safe loss under mixed precision."""
        x = self.cnn(self.unet(mel.transpose(-1, -2).unsqueeze(1))).transpose(1, 2).flatten(-2)
        return self.fc[2](self.fc[1](self.fc[0](x)))

    def forward(self, mel):
        return torch.sigmoid(self.logits(mel))


# ---------- mel front end ----------

class Mel(nn.Module):
    """waveform (B, N) at 16 kHz  ->  log mel (B, 128, N // 160 + 1), as RVC's MelSpectrogram (center=True)."""

    def __init__(self):
        super().__init__()
        from librosa.filters import mel as mel_filters
        from scipy.signal import get_window

        n_freq = WIN // 2 + 1
        basis = np.fft.fft(np.eye(WIN))[:n_freq]
        win = get_window('hann', WIN, fftbins=True)
        kernel = np.concatenate([basis.real, basis.imag], 0) * win[None, :]  # (2 * 513, 1024)
        self.register_buffer('kernel', torch.from_numpy(kernel).float().unsqueeze(1))
        fb = mel_filters(sr=SR, n_fft=WIN, n_mels=N_MELS, fmin=30, fmax=8000, htk=True)
        self.register_buffer('fb', torch.from_numpy(fb).float())

    def forward(self, audio):
        x = F.pad(audio.unsqueeze(1), (WIN // 2, WIN // 2), mode='reflect')
        spec = F.conv1d(x, self.kernel, stride=HOP)  # (B, 1026, T)
        n = WIN // 2 + 1
        mag = torch.sqrt(spec[:, :n] ** 2 + spec[:, n:] ** 2)
        return torch.log(torch.clamp(torch.matmul(self.fb, mag), min=1e-5))


def pad32(mel: torch.Tensor) -> torch.Tensor:
    n = mel.shape[-1]
    return F.pad(mel, (0, (-n) % 32)) if n % 32 else mel


class Waveform2Salience(nn.Module):
    """What gets exported: audio (1, N) float32 16 kHz  ->  salience (1, N // 160 + 1, 360)."""

    def __init__(self, net: E2E):
        super().__init__()
        self.mel, self.net = Mel(), net

    def forward(self, audio):
        mel = self.mel(audio)
        n = mel.shape[-1]
        mel = F.pad(mel, (0, 32 - 1 - (n - 1) % 32))  # always pad up to a multiple of 32 (export-friendly)
        return self.net(mel)[:, :n]


# ---------- loading and decoding ----------

def load_net(path: str, device='cpu') -> E2E:
    net = E2E()
    sd = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(sd, dict) and 'model' in sd and isinstance(sd['model'], dict):
        sd = sd['model']  # our own fine-tune checkpoints
    net.load_state_dict(sd, strict=True)  # raises on any missing / unexpected key
    return net.to(device).eval()


CENTS = CENTS0 + CENTS_STEP * np.arange(N_BINS)


def decode(sal: np.ndarray, thred: float = 0.03) -> np.ndarray:
    """salience (T, 360) -> f0 in Hz (0 = unvoiced); salience-weighted mean of the 9 bins around the peak."""
    t = sal.shape[0]
    pk = sal.argmax(1)
    pad = np.pad(sal, ((0, 0), (4, 4)))
    cents = np.pad(CENTS, (4, 4))
    idx = pk[:, None] + np.arange(9)[None, :]
    w = pad[np.arange(t)[:, None], idx]
    c = (w * cents[idx]).sum(1) / np.maximum(w.sum(1), 1e-9)
    f0 = 10 * 2 ** (c / 1200)
    f0[sal.max(1) <= thred] = 0
    return f0.astype(np.float32)


def hz_to_bin(f0: np.ndarray) -> np.ndarray:
    """Nearest bin (int, may be out of 0..359 for out-of-range pitches); f0 must be > 0."""
    return np.round((1200 * np.log2(f0 / 10) - CENTS0) / CENTS_STEP).astype(np.int64)


@torch.no_grad()
def salience_of(net: E2E, audio16k: np.ndarray, device='cpu', mel: Mel | None = None, chunk_frames: int = 3200) -> np.ndarray:
    """Whole-song salience (T, 360), in chunks of chunk_frames (32 s) with 64 frames of context each side."""
    mel = mel or Mel().to(device)
    with torch.autocast('cuda', enabled=False):  # the mel stays float32 even when the net runs in bf16
        m = mel(torch.from_numpy(np.ascontiguousarray(audio16k, dtype=np.float32))[None].to(device))[0]  # (128, T)
    n = m.shape[-1]
    out = np.zeros((n, N_BINS), np.float32)
    ctx = 64
    for s in range(0, n, chunk_frames):
        a, b = max(0, s - ctx), min(n, s + chunk_frames + ctx)
        y = net(pad32(m[:, a:b][None]))[0, : b - a].float().cpu().numpy()
        out[s: min(n, s + chunk_frames)] = y[s - a: s - a + min(chunk_frames, n - s)]
    return out


def load_audio16k(path: str, start_s: float = 0.0, dur_s: float | None = None) -> np.ndarray:
    """Mono float32 at 16 kHz (any input rate; polyphase resampling)."""
    import soundfile as sf
    from math import gcd
    from scipy.signal import resample_poly

    info = sf.info(path)
    sr = info.samplerate
    start = int(round(start_s * sr))
    frames = -1 if dur_s is None else int(round(dur_s * sr))
    y, _ = sf.read(path, dtype='float32', start=start, frames=frames, always_2d=True)
    y = y.mean(1)
    if sr != SR:
        g = gcd(SR, sr)
        y = resample_poly(y, SR // g, sr // g).astype(np.float32)
    return y
