"""
Our Mel-Band RoFormer vocal separator as an ONNX file that drops in for the site's "backing.best"
(src/separate/mdx.ts MODELS.roformer, the same contract as audiojs/mel-roformer.fp16.onnx):

  input  mix_spec    float32 [1, 4, 1025, 801]  complex STFT of 8 s of the stereo mix, (L re, L im, R re, R im),
                                                n_fft 2048, hop 441, periodic Hann, centred (reflect), unnormalised
  output stems_spec  float32 [1, 4, 1025, 801]  complex STFT of the VOCALS (not a mask); the site iSTFTs it and
                                                plays accompaniment = mix - vocals

Core computes exactly what MSST's MelBandRoformer.forward computes between torch.stft and torch.istft: the
'b s f t c -> b (f s) t c' reorder and freq_indices gather, band split, the (time, freq) transformers, the mask
estimator, the complex masks averaged over overlapping mel bands, the complex product with the mix, DC bin zeroed.
It is written for onnxruntime-web on WebGPU: opset 17, static shapes, no complex ops, no scatter (the band
averaging is a Gather per overlap with precomputed indices and 1/n weights), rotary cos/sin precomputed, and every
tensor <= 100 MB in float32: time attention runs over groups of 4 bands (scores [4, 8, 801, 801] = 82 MB), the
freq transformer over 4 chunks of <= 201 frames (qkv [201, 60, 1536] = 74 MB), the mask MLPs per band; weights
stay per band / per layer (largest 1536 x 1536 = 9.4 MB); no node has more than 8 inputs + outputs (MAX_FANIN).
Checked in Chromium with onnxruntime-web 1.31.1 on WebGPU (RTX 5070 Ti, 12/11): 0.39 s per run, SNR 123 dB vs CPU.

  venv-msst/Scripts/python.exe pipeline/sepmodel/roformer_onnx.py \
      --ckpt C:/Users/AFA/urktv-work/exp/sep/ft_kim_v1/model_mel_band_roformer_ep_14_sdr_14.6260.ckpt \
      --out C:/Users/AFA/urktv-work/models/sep/urktv-sep-best-v1 \
      --check --report C:/Users/AFA/urktv-work/exp/sep/roformer_onnx_urktv_best_v1.json

writes OUT/model.onnx (float32) and OUT/model.fp16.onnx (weights stored float16 + Cast to float32 by
pipeline/pitchmodel/fp16w.py; the rotary cos/sin tables are Constant nodes, so they stay float32).
--check: on 3 held-out 8 s chunks, Core vs MSST (STFT domain and after iSTFT), ONNX fp32 (CPU onnxruntime) vs
Core, fp16 file vs fp32 file; the 10 largest tensors (ONNX shape inference) and the op list against the WebGPU EP
operator table of onnxruntime-web 1.31.1 (the site's version).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

MSST = Path('C:/Users/AFA/urktv-work/code/msst')
HERE = Path(__file__).resolve().parent
CONFIG = HERE / 'configs' / 'ft_kim_melroformer_cmn_v1.yaml'
LIMIT_BYTES = 100_000_000  # per tensor, float32 bytes (WebGPU storage-binding limits)
FP16_MIN_ELEMS = 4096  # fp16w.py's default: float32 initializers with at least this many elements become float16
# A WebGPU shader binds every input and output of a node as a storage buffer, and a GPU only has to allow 8 per
# shader stage. onnxruntime-web 1.31.1 refused the first export (a 60-way Split) with "Too many storage buffers in
# shader. Current: 17, Max is 16" on an RTX 5070 Ti (12/11). So: no Split with many outputs (Core slices instead),
# and every wider Concat is rebuilt after export as a tree of Concats with at most MAX_FANIN inputs (limit_fanin; a
# tree built in torch does not survive: the TorchScript exporter merges nested Concats back into one). export()
# asserts every node has <= MAX_FANIN + 1 inputs + outputs.
MAX_FANIN = 7

# js/web/docs/webgpu-operators.md at tag v1.31.1 of microsoft/onnxruntime (ai.onnx domain), op = opset ranges.
# "a-b" matches schema versions a..b, "a+" (and "a") only schema version a (ORT KernelRegistry::VerifyVersion).
WEBGPU_OPS_1_31_1 = (
    'Abs=6-12,13+;Acos=7+;Acosh=9+;Add=7-12,13,14+;ArgMax=1-10,11-12,13+;ArgMin=1-10,11-12,13+;Asin=7+;Asinh=9+;'
    'Atan=7+;Atanh=9+;AveragePool=7-9,10,11-18,19+;BatchNormalization=7-8,9-13,14,15+;Cast=6-8,9-12,13-18,19-20,21+;'
    'Ceil=6-12,13+;Clip=6-10,11,12,13+;Concat=1-3,4-10,11-12,13+;Conv=1-10,11+;ConvTranspose=1-10,11+;Cos=7+;Cosh=9+;'
    'CumSum=11-13,14+;DFT=17-19,20+;DepthToSpace=11-12,13+;DequantizeLinear=10-12,13-18,19-20,21+;Div=7-12,13,14+;'
    'Einsum=12+;Elu=6+;Equal=7-10,11-12,13-18,19+;Erf=9-12,13+;Exp=6-12,13+;Expand=8-12,13+;'
    'Flatten=1-8,9-10,11-12,13-20,21+;Floor=6-12,13+;Gather=1-10,11-12,13+;GatherElements=11-12,13+;GatherND=11,12,13+;'
    'Gelu=20+;Gemm=7-8,9-10,11-12,13+;GlobalAveragePool=1+;GlobalMaxPool=1+;Greater=7-8,9-12,13+;'
    'GreaterOrEqual=12-15,16+;GridSample=16-19;HardSigmoid=6+;HardSwish=14+;If=1-10,11-12,13-18,19-20,21+;'
    'InstanceNormalization=6+;LayerNormalization=1-16,17+;LeakyRelu=6-15,16+;Less=7-8,9-12,13+;LessOrEqual=12-15,16+;'
    'Log=6-12,13+;MatMul=1-12,13+;MaxPool=1-7,8-9,10,11,12+;MemcpyFromHost=1+;MemcpyToHost=1+;Mul=7-12,13,14+;'
    'Neg=6-12,13+;Not=1+;Pad=2-10,11-12,13-17,18,19-20,21+;Pow=7-11,12,13-14,15+;Range=11+;Reciprocal=6-12,13+;'
    'ReduceL1=1-10,11-12,13-17,18+;ReduceL2=1-10,11-12,13-17,18+;ReduceLogSum=1-10,11-12,13-17,18+;'
    'ReduceLogSumExp=1-10,11-12,13-17,18+;ReduceMax=1-10,11,12,13-17,18-19,20+;ReduceMean=1-10,11-12,13-17,18+;'
    'ReduceMin=1-10,11,12,13-17,18-19,20+;ReduceProd=1-10,11-12,13-17,18+;ReduceSum=1-10,11-12,13+;'
    'ReduceSumSquare=1-10,11-12,13-17,18+;Relu=6-12,13,14+;Reshape=5-12,13,14-18,19-20,21+;'
    'Resize=10,11-12,13-17,18,19+;ScatterND=11-12,13-15,16-17,18+;Shape=1-12,13-14,15-18,19-20,21+;Sigmoid=6-12,13+;'
    'SimplifiedLayerNormalization=1+;Sin=7+;Sinh=9+;Slice=1-9,10,11-12,13+;Softmax=1-10,11-12,13+;'
    'Split=1,2-10,11-12,13-17,18+;Sqrt=6-12,13+;Squeeze=1-10,11-12,13-20,21+;Sub=7-12,13,14+;Tan=7+;Tanh=6-12,13+;'
    'ThresholdedRelu=10+;Tile=6-12,13+;Transpose=1-12,13-20,21+;Unsqueeze=1-10,11-12,13-20,21+;Where=9-15,16+')


def load_msst(ckpt: str, config: str = str(CONFIG)):
    """MSST MelBandRoformer with a checkpoint loaded the way eval_sdr.py loads it (strict)."""
    sys.path.insert(0, str(MSST))
    cwd = os.getcwd()
    os.chdir(MSST)
    try:
        from utils.settings import get_model_from_config
        model, cfg = get_model_from_config('mel_band_roformer', config)
    finally:
        os.chdir(cwd)
    sd = torch.load(ckpt, map_location='cpu', weights_only=False)
    for key in ('model_state_dict', 'state_dict'):  # MSST training checkpoints keep the weights under a key
        if isinstance(sd, dict) and key in sd:
            sd = sd[key]
            break
    sd = {k.removeprefix('_orig_mod.').removeprefix('module.'): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    del sd
    model.use_torch_checkpoint = False  # (inference: same numbers, no checkpoint warnings)
    return model.eval(), cfg


class _Weights(nn.Module):
    """Constant tensors kept as buffers, so they export as ONNX initializers under these names."""

    def __init__(self, **tensors):
        super().__init__()
        for k, v in tensors.items():
            self.register_buffer(k, v.detach().clone().contiguous())


def _rms(x, g):
    """MSST RMSNorm, F.normalize(x, dim=-1) * sqrt(dim) * gamma, with g = sqrt(dim) * gamma."""
    return x / torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(1e-12) * g


def limit_fanin(graph, k: int = MAX_FANIN) -> int:
    """Rebuild every ONNX Concat with more than k inputs as a tree of Concats with at most k inputs each, in place
    (the same values: concatenation only moves data). Returns how many Concats were rebuilt."""
    from onnx import helper

    nodes, rebuilt = [], 0
    for n in graph.node:
        ins = [s for s in n.input if s]
        if n.op_type != 'Concat' or len(ins) <= k:
            nodes.append(n)
            continue
        axis = next(a.i for a in n.attribute if a.name == 'axis')
        level = 0
        while len(ins) > k:
            nxt = []
            for j in range(0, len(ins), k):
                group = ins[j:j + k]
                if len(group) == 1:
                    nxt.append(group[0])
                    continue
                out = f'{n.output[0]}__fanin{level}_{j // k}'
                nodes.append(helper.make_node('Concat', group, [out], axis=axis, name=f'{n.name}__fanin{level}_{j // k}'))
                nxt.append(out)
            ins, level = nxt, level + 1
        nodes.append(helper.make_node('Concat', ins, list(n.output), axis=axis, name=n.name))
        rebuilt += 1
    del graph.node[:]
    graph.node.extend(nodes)
    return rebuilt


def node_buffers(node) -> int:
    """Inputs + outputs of an ONNX node: the storage buffers its WebGPU shader binds (an upper bound: onnxruntime
    reads some small int64 inputs, such as Slice's starts / ends, on the CPU)."""
    return len([s for s in node.input if s]) + len([s for s in node.output if s])


def _transformer_weights(tr) -> nn.Module:
    """One MSST Transformer (layers of gated Attention + FeedForward, then an output RMSNorm)."""
    layers = nn.ModuleList()
    for attn, ff in tr.layers:
        assert attn.rotary_embed is not None and getattr(attn, 'pope_embed', None) is None
        assert isinstance(ff.net[2], nn.GELU) and ff.net[2].approximate == 'none'
        layers.append(_Weights(
            g_attn=attn.norm.gamma * attn.norm.scale,
            wqkv=attn.to_qkv.weight.t(),  # [d, 3 h dh], (qkv h d) order as MSST's rearrange
            wg=attn.to_gates.weight.t(), bg=attn.to_gates.bias,
            wo=attn.to_out[0].weight.t(),
            g_ff=ff.net[0].gamma * ff.net[0].scale,
            w1=ff.net[1].weight.t(), b1=ff.net[1].bias,
            w2=ff.net[4].weight.t(), b2=ff.net[4].bias))
    mod = nn.Module()
    mod.layers = layers
    mod.register_buffer('g_out', (tr.norm.gamma * tr.norm.scale).detach().clone())
    return mod


def _mlp_weights(seq) -> nn.Module:
    """One band of MSST's MaskEstimator: MLP (Linear, Tanh, ..., Linear) then GLU(dim=-1)."""
    mlp, glu = seq[0], seq[1]
    assert isinstance(glu, nn.GLU) and glu.dim == -1
    mods = list(mlp)
    lin = [mods[i] for i in range(0, len(mods), 2)]
    assert all(isinstance(m, nn.Linear) for m in lin) and all(isinstance(m, nn.Tanh) for m in mods[1::2])
    mod = _Weights(**{f'w{i}': m.weight.t() for i, m in enumerate(lin)}, **{f'b{i}': m.bias for i, m in enumerate(lin)})
    mod.n = len(lin)
    return mod


class Core(nn.Module):
    """MelBandRoformer.forward between torch.stft and torch.istft, in the site's layout:
    [1, 4, F, T] (L re, L im, R re, R im) mix STFT -> [1, 4, F, T] vocal STFT.  See the module docstring."""

    def __init__(self, m, n_frames: int, time_group: int = 4, freq_chunks: int = 4):
        super().__init__()
        assert m.stereo and m.num_stems == 1 and m.zero_dc and not m.skip_connection
        assert all(len(block) == 2 for block in m.layers), 'linear-attention layers are not supported'
        attn0 = m.layers[0][0].layers[0][0]
        self.F, self.T, self.NB = int(m.freqs_per_band.shape[1]), int(n_frames), int(m.freqs_per_band.shape[0])
        self.H, self.D = attn0.heads, attn0.to_qkv.in_features
        self.DH = attn0.to_qkv.out_features // (3 * self.H)
        assert self.NB % time_group == 0
        self.time_group = time_group
        self.freq_sizes = [len(a) for a in np.array_split(np.arange(self.T), freq_chunks)]

        # band split input: stft_repr[freq_indices] in 'b t (f c)' order, read from x laid out [t, (f s c)]
        fi = m.freq_indices.cpu().long()  # band-ordered positions p -> f * 2 + s
        self.register_buffer('idx_in', torch.stack([fi * 2, fi * 2 + 1], 1).reshape(-1))
        self.dims = [int(d) for d in m.band_split.dim_inputs]
        assert sum(self.dims) == self.idx_in.numel()
        self.offs = [int(a) for a in np.cumsum([0] + self.dims[:-1])]  # each band's first column in xb
        self.band = nn.ModuleList(_Weights(g=net[0].gamma * net[0].scale, w=net[1].weight.t(), b=net[1].bias)
                                  for net in m.band_split.to_features)
        self.time = nn.ModuleList(_transformer_weights(block[0]) for block in m.layers)
        self.freq = nn.ModuleList(_transformer_weights(block[1]) for block in m.layers)
        self.mask = nn.ModuleList(_mlp_weights(seq) for seq in m.mask_estimators[0].to_freqs)

        # scatter_add(masks) / num_bands_per_freq  ==  sum_k mask[pos_k(f, s)] * (k < n(f)) / n(f)
        occ = defaultdict(list)
        for p, v in enumerate(fi.tolist()):
            occ[v].append(p)  # ascending p = band order, the order scatter_add sums in
        nbf = m.num_bands_per_freq.cpu().long()
        self.K = max(len(v) for v in occ.values())
        idx = torch.zeros(self.K, 2, 2, self.F, dtype=torch.long)
        w = torch.zeros(self.K, self.F)
        for f in range(self.F):
            n = int(nbf[f])
            for s in range(2):
                ps = occ[f * 2 + s]
                assert len(ps) == n >= 1
                for k in range(self.K):
                    p = ps[min(k, n - 1)]  # k >= n: any real entry, weight 0
                    idx[k, s, 0, f], idx[k, s, 1, f] = 2 * p, 2 * p + 1
            w[:n, f] = 1.0 / n
        w[:, 0] = 0.0  # zero_dc: MSST zeroes the DC bin of the result
        for k in range(self.K):
            self.register_buffer(f'avg_idx{k}', idx[k].reshape(-1))  # rows of the mask [(p c), t], in (s, c, f) order
            self.register_buffer(f'avg_w{k}', w[k].reshape(self.F, 1))

        # rotary: MSST builds one RotaryEmbedding for all time transformers and one for all freq transformers
        rot = {'time': attn0.rotary_embed, 'freq': m.layers[0][1].layers[0][0].rotary_embed}
        for block in m.layers:
            for kind, tr in (('time', block[0]), ('freq', block[1])):
                for attn, _ in tr.layers:
                    assert torch.equal(attn.rotary_embed.freqs, rot[kind].freqs)
        scale = 1.0 / math.sqrt(self.DH)  # SDPA's default; 1/8 is a power of two, so folding it into q is exact
        sign = torch.tensor([-1.0, 1.0]).repeat(self.DH // 2)
        for kind, n in (('time', self.T), ('freq', self.NB)):
            r = rot[kind]
            assert not r.use_xpos and r.default_seq_dim == -2
            with torch.no_grad():  # the same float32 computation as rotate_queries_or_keys
                fr = r.forward(r.get_seq_pos(n, device=torch.device('cpu'), dtype=torch.float32))
            cos, sin = fr.cos(), fr.sin() * sign  # rotate_half(t) == t[pair_swap] * sign
            self.register_buffer(f'rot_{kind}_cos_q', cos * scale)
            self.register_buffer(f'rot_{kind}_sin_q', sin * scale)
            self.register_buffer(f'rot_{kind}_cos_k', cos.clone())
            self.register_buffer(f'rot_{kind}_sin_k', sin.clone())
        self.register_buffer('pair_swap', torch.arange(self.DH).reshape(-1, 2).flip(1).reshape(-1))

    def _transformer(self, x, B: int, N: int, tw, kind: str):
        """MSST Transformer on [B, N, D] (B sequences of N tokens); shapes passed in so they export static."""
        H, DH = self.H, self.DH
        cq, sq = getattr(self, f'rot_{kind}_cos_q'), getattr(self, f'rot_{kind}_sin_q')
        ck, sk = getattr(self, f'rot_{kind}_cos_k'), getattr(self, f'rot_{kind}_sin_k')
        for lw in tw.layers:
            xn = _rms(x, lw.g_attn)
            q, k, v = torch.matmul(xn, lw.wqkv).reshape(B, N, 3, H, DH).permute(2, 0, 3, 1, 4).unbind(0)
            q = q * cq + torch.index_select(q, 3, self.pair_swap) * sq  # rotary, times 1/sqrt(dh)
            k = k * ck + torch.index_select(k, 3, self.pair_swap) * sk
            o = torch.matmul(torch.softmax(torch.matmul(q, k.transpose(2, 3)), dim=-1), v)  # [B, H, N, DH]
            o = o * torch.sigmoid(torch.matmul(xn, lw.wg) + lw.bg).transpose(1, 2).unsqueeze(3)  # head gates
            x = x + torch.matmul(o.permute(0, 2, 1, 3).reshape(B, N, H * DH), lw.wo)
            x = x + (torch.matmul(F.gelu(torch.matmul(_rms(x, lw.g_ff), lw.w1) + lw.b1), lw.w2) + lw.b2)
        return _rms(x, tw.g_out)

    @staticmethod
    def _mlp(x, mw):
        for i in range(mw.n):
            x = torch.matmul(x, getattr(mw, f'w{i}')) + getattr(mw, f'b{i}')
            if i < mw.n - 1:
                x = torch.tanh(x)
        return F.glu(x, dim=-1)

    def forward(self, x):
        Fq, T, NB, D = self.F, self.T, self.NB, self.D
        xt = x.reshape(2, 2, Fq, T).permute(3, 2, 0, 1).reshape(T, Fq * 4)  # [t, (f s c)]
        xb = torch.index_select(xt, 1, self.idx_in)
        # (slices, not torch.split / unbind into 60 or 15 pieces: see MAX_FANIN; export() splits the wide Concats)
        h = torch.cat([torch.matmul(_rms(xb[:, a:a + d], bw.g), bw.w) + bw.b
                       for a, d, bw in zip(self.offs, self.dims, self.band)], 1).reshape(T, NB, D)
        G = self.time_group
        for tt, ft in zip(self.time, self.freq):
            hb = h.transpose(0, 1)  # [band, t, d]: time attention within each band, G bands at a time
            hb = torch.cat([self._transformer(hb[i:i + G], G, T, tt, 'time') for i in range(0, NB, G)], 0)
            h = hb.transpose(0, 1)  # [t, band, d]: freq attention within each frame, in chunks of frames
            h = torch.cat([self._transformer(p, n, NB, ft, 'freq')
                           for p, n in zip(torch.split(h, self.freq_sizes, 0), self.freq_sizes)], 0)
        m = torch.cat([self._mlp(h[:, i], mw) for i, mw in enumerate(self.mask)], 1).transpose(0, 1)  # [(p c), t]
        mk = None
        for k in range(self.K):
            g = torch.index_select(m, 0, getattr(self, f'avg_idx{k}')).reshape(2, 2, Fq, T) * getattr(self, f'avg_w{k}')
            mk = g if mk is None else mk + g  # [s, c, f, t]
        xs = x.reshape(2, 2, Fq, T)
        xr, xi, mr, mi = xs[:, 0], xs[:, 1], mk[:, 0], mk[:, 1]
        return torch.stack([xr * mr - xi * mi, xr * mi + xi * mr], 1).reshape(1, 4, Fq, T)

    def fp16_weights_(self) -> int:
        """Round, in place, every tensor fp16w.py stores as float16 (float32, >= 4096 elements; the rotary tables
        are Constant nodes in the file and stay float32), so this module computes what model.fp16.onnx computes."""
        n = 0
        with torch.no_grad():
            for name, b in self.named_buffers():
                if b.dtype == torch.float32 and b.numel() >= FP16_MIN_ELEMS and not name.startswith('rot_'):
                    b.copy_(b.half().float())
                    n += 1
        return n


def build_core(ckpt: str, config: str = str(CONFIG), **kw):
    model, cfg = load_msst(ckpt, config)
    n_frames = cfg.audio.chunk_size // cfg.model.stft_hop_length + 1
    with torch.no_grad():
        core = Core(model, n_frames, **kw).eval()
    return core, model, cfg


# --- STFT in the site's layout (what MSST does inside forward, and what the site does in mdx.ts) ---

def stft_site(audio: torch.Tensor, n_fft: int = 2048, hop: int = 441) -> torch.Tensor:
    """audio [2, n] -> [1, 4, n_fft/2+1, frames] (L re, L im, R re, R im); MSST's torch.stft call."""
    z = torch.stft(audio, n_fft, hop, n_fft, torch.hann_window(n_fft, device=audio.device), normalized=False,
                   return_complex=True)
    return torch.stack([z.real, z.imag], 1).reshape(1, 4, *z.shape[-2:])


def istft_site(spec: torch.Tensor, n_fft: int = 2048, hop: int = 441) -> torch.Tensor:
    """[1, 4, F, T] -> audio [2, hop * (T - 1)]; MSST's torch.istft call."""
    z = torch.complex(spec[0, 0::2], spec[0, 1::2])
    return torch.istft(z, n_fft, hop, n_fft, torch.hann_window(n_fft, device=spec.device), normalized=False)


# --- export ---

def export(core: Core, out_dir: Path, opset: int = 17) -> dict:
    import onnx
    from onnx import TensorProto, helper

    sys.path.insert(0, str(HERE.parent / 'pitchmodel'))
    from fp16w import fp16_storage

    out_dir.mkdir(parents=True, exist_ok=True)
    p32, p16 = out_dir / 'model.onnx', out_dir / 'model.fp16.onnx'
    x = torch.randn(1, 4, core.F, core.T)
    t0 = time.time()
    with torch.no_grad():
        torch.onnx.export(core, (x,), str(p32), input_names=['mix_spec'], output_names=['stems_spec'],
                          opset_version=opset, dynamo=False, do_constant_folding=True)
    t_export = time.time() - t0
    m = onnx.load(str(p32))
    g = m.graph
    # rotary tables -> Constant nodes: fp16w.py converts initializers only, so they stay float32
    inits, consts = [], []
    for init in g.initializer:
        if init.name.startswith('rot_') and init.data_type == TensorProto.FLOAT:
            consts.append(helper.make_node('Constant', [], [init.name], value=init, name=init.name + '__const'))
        else:
            inits.append(init)
    del g.initializer[:]
    g.initializer.extend(inits)
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(consts + nodes)
    bad = [n.op_type for n in g.node if n.op_type in ('Identity', 'Shape', 'If', 'Loop', 'ScatterElements', 'ScatterND')]
    assert not bad, f'unexpected ops in the graph: {Counter(bad)}'
    n_rebuilt = limit_fanin(g)
    wide = [(n.op_type, n.name, node_buffers(n)) for n in g.node if node_buffers(n) > MAX_FANIN + 1]
    assert not wide, f'nodes with more than {MAX_FANIN + 1} inputs + outputs (WebGPU storage buffers): {wide[:5]}'
    m.producer_name = 'urktv pipeline/sepmodel/roformer_onnx.py'
    onnx.checker.check_model(m)
    onnx.save(m, str(p32))
    n16, n32 = fp16_storage(str(p32), str(p16), FP16_MIN_ELEMS)
    return {'fp32': str(p32), 'fp32_bytes': os.path.getsize(p32), 'fp16': str(p16), 'fp16_bytes': os.path.getsize(p16),
            'fp16_sha256': hashlib.sha256(p16.read_bytes()).hexdigest(), 'fp16_weights': n16, 'fp32_kept': n32,
            'rotary_constants': len(consts), 'concats_rebuilt': n_rebuilt, 'nodes': len(g.node),
            'export_s': round(t_export, 1)}


# --- checks ---

def _webgpu_table() -> dict[str, list[str]]:
    return {k: v.split(',') for k, v in (e.split('=') for e in WEBGPU_OPS_1_31_1.split(';'))}


def webgpu_supported(op: str, opset: int, table=None) -> tuple[bool, int | None]:
    import onnx.defs

    table = table or _webgpu_table()
    if op not in table:
        return False, None
    v = onnx.defs.get_schema(op, opset, '').since_version
    for r in table[op]:
        if r.endswith('+'):
            ok = v == int(r[:-1])
        elif '-' in r:
            a, b = (int(s) for s in r.split('-'))
            ok = a <= v <= b
        else:
            ok = v == int(r)
        if ok:
            return True, v
    return False, v


def graph_report(path: str, top: int = 10) -> dict:
    """Shapes of every tensor from ONNX shape inference (static input), the largest ones in float32 bytes, op types
    and whether each is in the WebGPU EP table for the model's opset."""
    import onnx
    from onnx import numpy_helper, shape_inference

    m = shape_inference.infer_shapes(onnx.load(path), data_prop=True)
    g = m.graph
    opset = next(o.version for o in m.opset_import if o.domain in ('', 'ai.onnx'))
    shapes = {}
    for vi in list(g.value_info) + list(g.input) + list(g.output):
        dims = vi.type.tensor_type.shape.dim
        if all(d.HasField('dim_value') for d in dims):
            shapes[vi.name] = [d.dim_value for d in dims]
    for init in g.initializer:
        shapes[init.name] = list(init.dims)
    for n in g.node:
        if n.op_type == 'Constant':
            shapes[n.output[0]] = list(numpy_helper.to_array(n.attribute[0].t).shape)
    outs = [o for n in g.node for o in n.output if o]
    missing = [o for o in outs if o not in shapes]
    sized = sorted(((int(np.prod(s, dtype=np.int64)) * 4, k, s) for k, s in shapes.items()), reverse=True)
    by_shape = {}  # the largest distinct shapes (the top of `sized` is one shape many times over)
    for b, k, s in sized:
        e = by_shape.setdefault(tuple(s), {'shape': s, 'fp32_bytes': b, 'count': 0, 'example': k})
        e['count'] += 1
    ops = Counter(n.op_type for n in g.node)
    table = _webgpu_table()
    support = {}
    for op in sorted(ops):
        if op == 'Constant':
            support[op] = 'folded into an initializer when onnxruntime loads the graph'
            continue
        ok, v = webgpu_supported(op, opset, table)
        support[op] = f'schema {v}: {"yes" if ok else "NO"} ({",".join(table.get(op, ["missing"]))})'
    return {'path': path, 'opset': opset, 'nodes': len(g.node), 'tensors': len(shapes), 'without_shape': len(missing),
            'largest': [{'name': k, 'shape': s, 'fp32_bytes': b} for b, k, s in sized[:top]],
            'largest_by_shape': list(by_shape.values())[:top],
            'max_fp32_bytes': sized[0][0], 'all_within_limit': sized[0][0] <= LIMIT_BYTES and not missing,
            'largest_initializer_fp32_bytes': max(int(np.prod(i.dims, dtype=np.int64)) * 4 for i in g.initializer),
            'max_node_buffers': max(node_buffers(n) for n in g.node),
            'op_counts': dict(sorted(ops.items())), 'webgpu': support,
            'all_ops_webgpu': all(s.startswith('folded') or ': yes' in s for s in support.values())}


def _cmp(ref: np.ndarray, est: np.ndarray) -> dict:
    ref, est = ref.astype(np.float64), est.astype(np.float64)
    err = ref - est
    snr = 10 * np.log10(np.sum(ref ** 2) / max(np.sum(err ** 2), 1e-300))
    return {'max_abs': float(np.abs(err).max()), 'ref_max_abs': float(np.abs(ref).max()), 'snr_db': round(float(snr), 2)}


def pick_chunks(valid: Path, n: int, chunk: int, start_s: float = 60.0) -> list[tuple[str, int, np.ndarray]]:
    import soundfile as sf

    songs = sorted(d for d in valid.iterdir() if (d / 'mixture.flac').exists() or (d / 'mixture.wav').exists())
    picks = [songs[i] for i in np.linspace(0, len(songs) - 1, n).round().astype(int)]
    res = []
    for d in picks:
        f = d / 'mixture.flac' if (d / 'mixture.flac').exists() else d / 'mixture.wav'
        info = sf.info(str(f))
        assert info.samplerate == 44100
        start = int(start_s * 44100) if info.frames >= int(start_s * 44100) + chunk else max(0, (info.frames - chunk) // 2)
        y, _ = sf.read(str(f), dtype='float32', always_2d=True, start=start, frames=chunk)
        if y.shape[1] == 1:
            y = np.repeat(y, 2, axis=1)
        assert y.shape[0] == chunk
        res.append((d.name, start, y[:, :2].T.copy()))
    return res


def check(core: Core, model, paths: dict, valid: Path, chunk: int, threads: int) -> dict:
    import onnxruntime as ort

    sys.path.insert(0, str(HERE))
    from eval_site_fast import Spectral

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rep = {'chunks': [], 'a_core_vs_msst': [], 'a_core_vs_msst_cuda': [], 'b_onnx_fp32_vs_core': [],
           'c_fp16_vs_fp32': [], 'c_fp16_vs_core_fp16_weights': []}
    core16 = copy.deepcopy(core)
    core16.fp16_weights_()
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    t0 = time.time()
    s32 = ort.InferenceSession(paths['fp32'], so, providers=['CPUExecutionProvider'])
    s16 = ort.InferenceSession(paths['fp16'], so, providers=['CPUExecutionProvider'])
    rep['ort'] = {'version': ort.__version__, 'session_s': round(time.time() - t0, 1)}
    sp = Spectral(n_fft=2048, dim_f=core.F, dim_t=core.T, hop=441)
    cuda = torch.cuda.is_available()
    if cuda:
        model_c = copy.deepcopy(model).cuda()
        core_c = copy.deepcopy(core).cuda()
    orig_istft = torch.istft
    for name, start, audio in pick_chunks(valid, 3, chunk):
        rep['chunks'].append({'song': name, 'start_sample': start})
        a = torch.from_numpy(audio)
        with torch.no_grad():
            # (a) MSST's own forward on the audio (its STFT-domain result caught at torch.istft) vs Core
            cap = {}

            def spy(z, *args, **kw):
                cap['z'] = z.detach().clone()
                return orig_istft(z, *args, **kw)

            torch.istft = spy
            try:
                t0 = time.time()
                y_msst = model(a[None])[0]
                t_msst = time.time() - t0
            finally:
                torch.istft = orig_istft
            z = cap['z']  # [(b n s), f, t] complex, DC zeroed
            spec_msst = torch.stack([z.real, z.imag], 1).reshape(1, 4, *z.shape[-2:])
            x = stft_site(a)
            t0 = time.time()
            spec_core = core(x)
            t_core = time.time() - t0
            y_core = istft_site(spec_core)
            site_x = sp.stft(audio)  # the site's own STFT (mdx.ts port, float64 FFT) of the same audio
            rep['a_core_vs_msst'].append({'stft': _cmp(spec_msst.numpy(), spec_core.numpy()),
                                          'wave': _cmp(y_msst.numpy(), y_core.numpy()),
                                          'site_stft_vs_torch_stft': _cmp(x.numpy(), site_x),
                                          'msst_s': round(t_msst, 1), 'core_s': round(t_core, 1)})
            if cuda:
                torch.istft = spy
                try:
                    y_msst_c = model_c(a[None].cuda())[0].cpu()
                finally:
                    torch.istft = orig_istft
                zc = cap['z'].cpu()
                spec_msst_c = torch.stack([zc.real, zc.imag], 1).reshape(1, 4, *zc.shape[-2:])
                spec_core_c = core_c(x.cuda()).cpu()
                rep['a_core_vs_msst_cuda'].append({'stft': _cmp(spec_msst_c.numpy(), spec_core_c.numpy()),
                                                   'wave': _cmp(y_msst_c.numpy(), istft_site(spec_core_c).numpy()),
                                                   'core_cuda_vs_core_cpu': _cmp(spec_core.numpy(), spec_core_c.numpy())})
            spec_core16 = core16(x)
        # (b) ONNX float32 on CPU onnxruntime vs Core;  (c) the fp16-weight file vs the float32 file
        xn = x.numpy()
        t0 = time.time()
        o32 = s32.run(None, {'mix_spec': xn})[0]
        t32 = time.time() - t0
        t0 = time.time()
        o16 = s16.run(None, {'mix_spec': xn})[0]
        t16 = time.time() - t0
        w32 = istft_site(torch.from_numpy(o32)).numpy()
        w16 = istft_site(torch.from_numpy(o16)).numpy()
        rep['b_onnx_fp32_vs_core'].append({'stft': _cmp(spec_core.numpy(), o32), 'wave': _cmp(y_core.numpy(), w32),
                                           'onnx_cpu_s': round(t32, 1)})
        rep['c_fp16_vs_fp32'].append({'stft': _cmp(o32, o16), 'wave': _cmp(w32, w16), 'onnx_cpu_s': round(t16, 1)})
        rep['c_fp16_vs_core_fp16_weights'].append({'stft': _cmp(spec_core16.numpy(), o16)})
        print(name, json.dumps({k: v[-1] for k, v in rep.items() if isinstance(v, list) and v and k != 'chunks'}),
              flush=True)
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--config', default=str(CONFIG))
    ap.add_argument('--out', required=True, type=Path, help='folder: writes model.onnx (fp32) and model.fp16.onnx')
    ap.add_argument('--time-group', type=int, default=4, help='bands per time-attention group')
    ap.add_argument('--freq-chunks', type=int, default=4, help='frame chunks for the freq transformer')
    ap.add_argument('--opset', type=int, default=17)
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--valid', type=Path, default=Path('C:/Users/AFA/urktv-work/data/msst-cmn-v1/valid'))
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--report', type=Path, default=None)
    ap.add_argument('--skip-export', action='store_true', help='check files already in --out')
    ap.add_argument('--no-parity', action='store_true', help='--check: graph reports only')
    args = ap.parse_args()

    t_all = time.time()
    core, model, cfg = build_core(args.ckpt, args.config, time_group=args.time_group, freq_chunks=args.freq_chunks)
    print(f'core: F {core.F} T {core.T} bands {core.NB} dims {min(core.dims)}..{max(core.dims)} (sum {sum(core.dims)}), '
          f'overlap K {core.K}, freq chunks {core.freq_sizes}', flush=True)
    rep = {'ckpt': args.ckpt, 'config': args.config, 'time_group': args.time_group, 'freq_sizes': core.freq_sizes,
           'params': sum(p.numel() for p in model.parameters())}
    if args.skip_export:
        p16 = args.out / 'model.fp16.onnx'
        rep['files'] = {'fp32': str(args.out / 'model.onnx'), 'fp32_bytes': os.path.getsize(args.out / 'model.onnx'),
                        'fp16': str(p16), 'fp16_bytes': os.path.getsize(p16),
                        'fp16_sha256': hashlib.sha256(p16.read_bytes()).hexdigest()}
    else:
        rep['files'] = export(core, args.out, args.opset)
    print(json.dumps(rep['files'], indent=1), flush=True)
    if args.check:
        rep['graph_fp32'] = graph_report(rep['files']['fp32'])
        rep['graph_fp16'] = graph_report(rep['files']['fp16'])
        for k in ('graph_fp32', 'graph_fp16'):
            print(k, json.dumps({kk: v for kk, v in rep[k].items() if kk not in ('op_counts',)}, indent=1), flush=True)
        if not args.no_parity:
            rep['parity'] = check(core, model, rep['files'], args.valid, cfg.audio.chunk_size, args.threads)
    rep['wall_s'] = round(time.time() - t_all)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(rep, indent=1), encoding='utf-8')
        print('report:', args.report)


if __name__ == '__main__':
    main()
