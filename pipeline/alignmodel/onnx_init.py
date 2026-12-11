"""
Load one of the site's lyric-alignment ONNX files as a PyTorch module whose weights can be trained.

The two models the site uses (sherpa-onnx zipformer CTC zh, small 2025-07-16 and large 2025-07-03)
are published only as ONNX; their training code and PyTorch checkpoints are not public and the
network is not the public icefall recipe.  So nothing is rebuilt by hand here: the ONNX graph itself
is run, node by node, with PyTorch operations.  Every floating-point weight stored in the file
becomes an nn.Parameter, gradients flow through the whole graph, and after training the weights are
written back into the very same graph, so the exported file has the same inputs, outputs and
operations as the original.

  from onnx_init import OnnxNet
  model = OnnxNet('C:/Users/AFA/urktv-work/models/align/small-fp32/model.onnx')   # the float file, not int8
  log_probs, lens = model(features, feature_lens)   # features: (N, T, 80) Kaldi fbank of [-1, 1] audio
  ...train...
  model.save_onnx('out/model.onnx')                 # same graph, new weights
  quantize_int8('out/model.onnx', 'out/model.int8.onnx')

What is and is not there: the published graph is the network in inference form, so there is no
dropout and none of icefall's training-only helpers (Balancer, Whiten, layer skipping).  Fine-tune
with a small learning rate (see train.py --init-onnx).

Shapes: sizes that depend on the input (batch, time) are computed from the input at every call, as
in the ONNX file; values that never change are computed once when the file is loaded.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_DTYPE = {1: torch.float32, 2: torch.uint8, 3: torch.int8, 6: torch.int32, 7: torch.int64, 9: torch.bool,
          10: torch.float16, 11: torch.float64}

# inputs that are sizes / positions, read as Python numbers (they stay on the CPU)
_SHAPE_ARGS = {'Reshape': (1,), 'Expand': (1,), 'Slice': (1, 2, 3, 4), 'Tile': (1,), 'ConstantOfShape': (0,),
               'Range': (0, 1, 2), 'Unsqueeze': (1,), 'Squeeze': (1,), 'Pad': (1, 2, 3), 'ReduceSum': (1,),
               'Split': (1,)}


def _ints(t) -> list[int]:
    return [int(v) for v in t.reshape(-1).tolist()]


def _both_int(a, b) -> bool:
    return not (a.is_floating_point() or b.is_floating_point())


def _gather(attrs):
    axis = attrs.get('axis', 0)

    def fn(v):
        data, idx = v
        size = data.shape[axis]
        if idx.ndim == 0 and not idx.is_cuda:
            return data.select(axis, int(idx) % size)
        idx = torch.where(idx < 0, idx + size, idx)
        out = data.index_select(axis, idx.reshape(-1))
        ax = axis % data.ndim
        return out.reshape(*data.shape[:ax], *idx.shape, *data.shape[ax + 1:])
    return fn


def _gather_elements(attrs):
    axis = attrs.get('axis', 0)

    def fn(v):
        data, idx = v
        return torch.gather(data, axis, torch.where(idx < 0, idx + data.shape[axis], idx))
    return fn


def _unsqueeze(attrs):
    def fn(v):
        x = v[0]
        axes = _ints(v[1]) if len(v) > 1 else list(attrs['axes'])
        rank = x.ndim + len(axes)
        for a in sorted(a % rank for a in axes):
            x = x.unsqueeze(a)
        return x
    return fn


def _squeeze(attrs):
    def fn(v):
        x = v[0]
        axes = _ints(v[1]) if len(v) > 1 and v[1] is not None else attrs.get('axes')
        if axes is None:
            return x.squeeze()
        for a in sorted((a % x.ndim for a in axes), reverse=True):
            x = x.squeeze(a)
        return x
    return fn


def _reshape(attrs):
    def fn(v):
        x, shape = v[0], _ints(v[1])
        if not attrs.get('allowzero', 0):
            shape = [x.shape[k] if s == 0 else s for k, s in enumerate(shape)]
        return x.reshape(shape)
    return fn


def _slice(attrs):
    def fn(v):
        x = v[0]
        starts, ends = _ints(v[1]), _ints(v[2])
        axes = _ints(v[3]) if len(v) > 3 and v[3] is not None else list(range(len(starts)))
        steps = _ints(v[4]) if len(v) > 4 and v[4] is not None else [1] * len(starts)
        for a, b, axis, step in zip(starts, ends, axes, steps):
            axis %= x.ndim
            if step > 0:
                x = x[(slice(None),) * axis + (slice(a, b, step),)]
            else:
                picks = list(range(x.shape[axis]))[slice(a, b, step)]
                x = x.index_select(axis, torch.tensor(picks, dtype=torch.long, device=x.device))
        return x
    return fn


def _conv(attrs):
    if attrs.get('auto_pad', b'NOTSET') not in (b'NOTSET', 'NOTSET'):
        raise NotImplementedError('Conv auto_pad')
    group = attrs.get('group', 1)

    def fn(v):
        x, w = v[0], v[1]
        b = v[2] if len(v) > 2 else None
        nd = w.ndim - 2
        pads = list(attrs.get('pads') or [0] * (2 * nd))
        stride, dil = list(attrs.get('strides') or [1] * nd), list(attrs.get('dilations') or [1] * nd)
        if pads[:nd] != pads[nd:]:
            x = F.pad(x, [q for k in reversed(range(nd)) for q in (pads[k], pads[k + nd])])
            pads = [0] * (2 * nd)
        conv = F.conv1d if nd == 1 else F.conv2d
        return conv(x, w, b, stride=stride, padding=pads[:nd], dilation=dil, groups=group)
    return fn


def _pad(attrs):
    mode = attrs.get('mode', b'constant')
    mode = mode.decode() if isinstance(mode, bytes) else mode

    def fn(v):
        x, pads = v[0], _ints(v[1])
        value = float(v[2]) if len(v) > 2 and v[2] is not None and v[2].numel() else 0.0
        nd = x.ndim
        flat = [q for k in reversed(range(nd)) for q in (pads[k], pads[k + nd])]
        if mode == 'constant':
            return F.pad(x, flat, mode=mode, value=value)
        while len(flat) > 2 and flat[-2:] == [0, 0]:   # reflect / edge pad only the trailing dims PyTorch allows
            flat = flat[:-2]
        return F.pad(x, flat, mode=mode)
    return fn


def _constant_of_shape(attrs):
    from onnx import numpy_helper
    value = numpy_helper.to_array(attrs['value']) if 'value' in attrs else np.zeros(1, np.float32)
    fill, dtype = value.reshape(-1)[0].item(), torch.from_numpy(value.copy()).dtype
    return lambda v: torch.full(_ints(v[0]), fill, dtype=dtype)


def _range(attrs):
    def fn(v):
        return torch.arange(v[0].item(), v[1].item(), v[2].item(), dtype=v[0].dtype)
    return fn


def _reduce(kind):
    def make(attrs):
        keep = bool(attrs.get('keepdims', 1))

        def fn(v):
            x = v[0]
            axes = attrs.get('axes')
            if axes is None and len(v) > 1 and v[1] is not None:
                axes = _ints(v[1])
            if kind == 'mean':
                return x.mean(dim=list(axes), keepdim=keep) if axes else x.mean()
            if kind == 'sum':
                return x.sum(dim=list(axes), keepdim=keep) if axes else x.sum()
            if axes:
                return x.amax(dim=list(axes), keepdim=keep)
            return x.amax().reshape([1] * x.ndim) if keep else x.amax()
        return fn
    return make


def _split(attrs):
    """Several outputs: returns a tuple (OnnxNet stores one value per output)."""
    axis, n_out = attrs.get('axis', 0), attrs['_n_out']

    def fn(v):
        x = v[0]
        if len(v) > 1 and v[1] is not None:
            sizes = _ints(v[1])
        elif attrs.get('split'):
            sizes = list(attrs['split'])
        else:
            size = x.shape[axis]
            sizes = [-(-size // n_out)] * (n_out - 1)
            sizes.append(size - sum(sizes))
        return tuple(torch.split(x, sizes, dim=axis))
    return fn


def _layer_norm(attrs):
    axis, eps = attrs.get('axis', -1), attrs.get('epsilon', 1e-5)

    def fn(v):
        x = v[0]
        ax = axis % x.ndim
        return F.layer_norm(x, x.shape[ax:], v[1], v[2] if len(v) > 2 else None, eps)
    return fn


def _instance_norm(attrs):
    eps = attrs.get('epsilon', 1e-5)
    return lambda v: F.instance_norm(v[0], weight=v[1], bias=v[2], eps=eps)


def _clip(attrs):
    def fn(v):
        lo = v[1] if len(v) > 1 and v[1] is not None else attrs.get('min')
        hi = v[2] if len(v) > 2 and v[2] is not None else attrs.get('max')
        return torch.clamp(v[0], min=lo, max=hi)
    return fn


def _nary(op):
    def make(attrs):
        def fn(v):
            out = v[0]
            for t in v[1:]:
                out = op(out, t)
            return out
        return fn
    return make


def _simple(f):
    return lambda attrs: f


_OPS = {
    'Add': _simple(lambda v: v[0] + v[1]),
    'Sub': _simple(lambda v: v[0] - v[1]),
    'Mul': _simple(lambda v: v[0] * v[1]),
    'Div': _simple(lambda v: torch.div(v[0], v[1], rounding_mode='trunc') if _both_int(v[0], v[1]) else v[0] / v[1]),
    'Mod': lambda attrs: (lambda v: torch.fmod(v[0], v[1])) if attrs.get('fmod', 0) else (lambda v: torch.remainder(v[0], v[1])),
    'Pow': _simple(lambda v: torch.pow(v[0], v[1]).to(v[0].dtype)),
    'Neg': _simple(lambda v: -v[0]),
    'Abs': _simple(lambda v: v[0].abs()),
    'Exp': _simple(lambda v: v[0].exp()),
    'Log': _simple(lambda v: v[0].log()),
    'Sqrt': _simple(lambda v: v[0].sqrt()),
    'Sigmoid': _simple(lambda v: torch.sigmoid(v[0])),
    'Tanh': _simple(lambda v: torch.tanh(v[0])),
    'Sin': _simple(lambda v: torch.sin(v[0])),
    'Cos': _simple(lambda v: torch.cos(v[0])),
    'Atan': _simple(lambda v: torch.atan(v[0])),
    'Sign': _simple(lambda v: torch.sign(v[0])),
    'ScatterND': _simple(lambda v: v[0].index_put(tuple(v[1].unbind(-1)), v[2])),
    'Relu': _simple(lambda v: torch.relu(v[0])),
    'Max': _nary(torch.maximum),
    'Min': _nary(torch.minimum),
    'MatMul': _simple(lambda v: torch.matmul(v[0], v[1])),
    'Identity': _simple(lambda v: v[0]),
    'Equal': _simple(lambda v: v[0] == v[1]),
    'Less': _simple(lambda v: v[0] < v[1]),
    'LessOrEqual': _simple(lambda v: v[0] <= v[1]),
    'Greater': _simple(lambda v: v[0] > v[1]),
    'GreaterOrEqual': _simple(lambda v: v[0] >= v[1]),
    'Not': _simple(lambda v: ~v[0]),
    'And': _simple(lambda v: v[0] & v[1]),
    'Or': _simple(lambda v: v[0] | v[1]),
    'Where': _simple(lambda v: torch.where(v[0], v[1], v[2])),
    'Shape': _simple(lambda v: torch.tensor(list(v[0].shape), dtype=torch.int64)),
    'Cast': lambda attrs: (lambda v, dt=_DTYPE[attrs['to']]: v[0].to(dt)),
    'Concat': lambda attrs: (lambda v, axis=attrs['axis']: torch.cat(v, dim=axis)),
    'Transpose': lambda attrs: (lambda v, perm=attrs.get('perm'): v[0].permute(perm) if perm else v[0].permute(*reversed(range(v[0].ndim)))),
    'Softmax': lambda attrs: (lambda v, axis=attrs.get('axis', -1): torch.softmax(v[0], dim=axis)),
    'LogSoftmax': lambda attrs: (lambda v, axis=attrs.get('axis', -1): torch.log_softmax(v[0], dim=axis)),
    'Expand': _simple(lambda v: v[0].expand(torch.broadcast_shapes(v[0].shape, tuple(_ints(v[1]))))),
    'Tile': _simple(lambda v: v[0].repeat(_ints(v[1]))),
    'Gather': _gather,
    'GatherElements': _gather_elements,
    'Unsqueeze': _unsqueeze,
    'Squeeze': _squeeze,
    'Reshape': _reshape,
    'Slice': _slice,
    'Conv': _conv,
    'Pad': _pad,
    'ConstantOfShape': _constant_of_shape,
    'Range': _range,
    'ReduceMean': _reduce('mean'),
    'ReduceSum': _reduce('sum'),
    'ReduceMax': _reduce('max'),
    # for the pitch model FCPE (pitchmodel/fcpe_ft.py)
    'Split': _split,
    'LayerNormalization': _layer_norm,
    'InstanceNormalization': _instance_norm,
    'Clip': _clip,
    'LeakyRelu': lambda attrs: (lambda v, a=attrs.get('alpha', 0.01): F.leaky_relu(v[0], a)),
}


class OnnxNet(nn.Module):
    """An ONNX model run with PyTorch operations; its floating-point weights are trainable parameters.

    Parameter names: the weight's name in the ONNX file with '.' written as '|' (PyTorch does not
    allow dots), under 'w.' — e.g. w.encoder_embed|conv|0|weight, w.onnx::MatMul_12345.
    """

    def __init__(self, path: str | Path, pad_masks: bool | None = None):
        """pad_masks: when a batch holds pieces of different lengths, keep the padding out of the real
        frames the way icefall does (padded frames are hidden from attention and zeroed before the
        depthwise convolutions).  The large model's graph does this itself; the small model's graph
        does not (it was published for one piece at a time), so by default it is added here for
        graphs that have no masks of their own.  With a single piece, or pieces of equal length,
        nothing is added and the module computes exactly what the ONNX file computes."""
        super().__init__()
        import onnx
        from onnx import numpy_helper

        self.onnx_path = str(path)
        graph = onnx.load(self.onnx_path).graph
        self.repaired = _repair(graph)
        self.own_masks = any(n.op_type == 'Where' for n in graph.node)
        self.pad_masks = (not self.own_masks) if pad_masks is None else pad_masks
        self.w = nn.Module()
        self._key: dict[str, str] = {}             # ONNX weight name -> parameter name under self.w
        self._const: dict[str, torch.Tensor] = {}  # values that never change (CPU)
        self._moved: dict[str, dict[str, torch.Tensor]] = {}  # the same, copied to the model's device when first needed
        for init in graph.initializer:
            t = torch.from_numpy(numpy_helper.to_array(init).copy())
            if t.is_floating_point():
                if '|' in init.name:
                    raise ValueError(f'weight name with "|": {init.name}')
                key = init.name.replace('.', '|')
                self.w.register_parameter(key, nn.Parameter(t))
                self._key[init.name] = key
            else:
                self._const[init.name] = t
        self.input_names = [i.name for i in graph.input if i.name not in self._key and i.name not in self._const]
        self.output_names = [o.name for o in graph.output]
        self.folded = 0
        unknown = sorted(self._unknown_ops(graph))
        if unknown:
            raise NotImplementedError(f'ONNX operations not handled here: {unknown}')
        self._nodes = self._compile(graph)
        # values no later node needs are dropped as soon as possible (matters for memory without gradients)
        last: dict[str, int] = {}
        for k, node in enumerate(self._nodes):
            for name in self._needs(node):
                last[name] = k
        keep = set(self.output_names)
        self._free = [[] for _ in self._nodes]
        for name, k in last.items():
            if name not in keep and name not in self._key and name not in self._const:
                self._free[k].append(name)

    @staticmethod
    def _unknown_ops(graph) -> set[str]:
        out = set()
        for n in graph.node:
            if n.op_type == 'If':
                for a in n.attribute:
                    out |= OnnxNet._unknown_ops(a.g)
            elif n.op_type != 'Constant' and n.op_type not in _OPS:
                out.add(n.op_type)
        return out

    def _needs(self, node) -> set[str]:
        op, _, ins, _, extra, _ = node
        names = {i for i in ins if i}
        if op == 'If':
            for sub, outs in extra.values():
                names |= set(outs)
                for n in sub:
                    names |= self._needs(n)
        return names

    def _compile(self, graph) -> list:
        from onnx import AttributeProto, helper, numpy_helper

        nodes = []
        for n in graph.node:
            if n.op_type == 'Constant':
                a = n.attribute[0]
                value = numpy_helper.to_array(a.t) if a.name == 'value' else np.asarray(helper.get_attribute_value(a))
                self._const[n.output[0]] = torch.from_numpy(np.array(value))
                continue
            ins, outs = list(n.input), list(n.output)
            if n.op_type == 'If':
                branches = {a.name: (self._compile(a.g), [o.name for o in a.g.output]) for a in n.attribute
                            if a.type == AttributeProto.GRAPH}
                nodes.append(('If', None, ins, outs, branches, None))
                continue
            attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
            attrs['_n_out'] = len(outs)
            fn = _OPS[n.op_type](attrs)
            if all(i in self._const for i in ins if i):     # depends on nothing: work it out once
                got = fn([self._const[i] if i else None for i in ins])
                for o, t in zip(outs, got if isinstance(got, tuple) else (got,)):
                    self._const[o] = t.detach()
                self.folded += 1
                continue
            hook = None
            if n.op_type == 'Softmax':
                hook = 'attn'
            elif n.op_type == 'Conv' and attrs.get('group', 1) > 1 and ins[1] in self._key:
                if getattr(self.w, self._key[ins[1]]).ndim == 3:
                    hook = 'conv'
            nodes.append((n.op_type, fn, ins, outs, _SHAPE_ARGS.get(n.op_type, ()), hook))
        return nodes

    @staticmethod
    def _hide_padding(hook: str, x: torch.Tensor, pad: dict) -> torch.Tensor:
        """pad['mask']: (N, T0) True on padded frames at the encoder's input rate; every stack works on
        every 1st, 2nd, 4th or 8th frame of it."""
        t = x.shape[-1]
        if t not in pad:
            fits = [m for m in (pad['mask'][:, ::step] for step in (1, 2, 4, 8)) if m.shape[1] == t]
            if not fits:
                raise RuntimeError(f'no padding mask for {t} frames (input has {pad["mask"].shape[1]})')
            pad[t] = fits[0]
        m = pad[t]
        if hook == 'attn':      # scores (heads, N, T, T): padded frames cannot be looked at
            if x.ndim != 4 or x.shape[1] != m.shape[0]:
                raise RuntimeError(f'unexpected attention shape {tuple(x.shape)}')
            return x.masked_fill(m[None, :, None, :], -1000.0)
        if x.ndim != 3 or x.shape[0] != m.shape[0]:
            raise RuntimeError(f'unexpected convolution input shape {tuple(x.shape)}')
        return x.masked_fill(m[:, None, :], 0.0)   # (N, C, T) before a depthwise convolution

    def _run(self, nodes: list, env: dict, cuda: bool, moved: dict, pad: dict | None, free: list | None = None) -> None:
        const = self._const
        for k, (op, fn, ins, outs, extra, hook) in enumerate(nodes):
            if op == 'If':
                cond = env[ins[0]] if ins[0] in env else const[ins[0]]
                sub, sub_outs = extra['then_branch' if bool(cond) else 'else_branch']
                self._run(sub, env, cuda, moved, pad)
                for o, s in zip(outs, sub_outs):
                    env[o] = env[s] if s in env else const[s]
            else:
                vals = [None if not i else env[i] if i in env else const[i] for i in ins]
                if cuda and any(v is not None and v.is_cuda for v in vals):
                    for j, v in enumerate(vals):
                        if v is None or v.is_cuda or j in extra:
                            continue
                        name = ins[j]
                        if name in const:
                            if name not in moved:
                                moved[name] = v.to(self._device)
                            vals[j] = moved[name]
                        else:
                            vals[j] = v.to(self._device)
                if hook and pad is not None:
                    vals[0] = self._hide_padding(hook, vals[0], pad)
                got = fn(vals)
                if isinstance(got, tuple):
                    for o, t in zip(outs, got):
                        env[o] = t
                else:
                    env[outs[0]] = got
            if free is not None:
                for name in free[k]:
                    env.pop(name, None)

    def forward(self, x: torch.Tensor, x_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self._device = x.device
        env = {name: getattr(self.w, key) for name, key in self._key.items()}
        env[self.input_names[0]] = x
        env[self.input_names[1]] = x_lens.to(torch.int64)
        pad = None
        if self.pad_masks and x.shape[0] > 1 and int(x_lens.min()) < x.shape[1]:
            # frames left after the first (2x) reduction, as in icefall's Conv2dSubsampling
            t0, lens0 = (x.shape[1] - 7) // 2, (x_lens.to(x.device) - 7) // 2
            pad = {'mask': torch.arange(t0, device=x.device)[None, :] >= lens0[:, None]}
        self._run(self._nodes, env, x.is_cuda, self._moved.setdefault(str(x.device), {}), pad, self._free)
        out = [env[o] if o in env else self._const[o] for o in self.output_names]
        return out[0], out[1].to(x.device)

    def run(self, feeds: dict[str, torch.Tensor], outputs: list[str] | None = None) -> list[torch.Tensor]:
        """Any graph: inputs by name, any computed values back by name (default: the graph's outputs).
        No padding masks (one piece, or pieces of equal length)."""
        x = next(iter(feeds.values()))
        self._device = x.device
        env = {name: getattr(self.w, key) for name, key in self._key.items()}
        env.update(feeds)
        want = outputs or self.output_names
        free = [[n for n in names if n not in want] for names in self._free]
        self._run(self._nodes, env, x.is_cuda, self._moved.setdefault(str(x.device), {}), None, free)
        return [env[o] if o in env else self._const[o] for o in want]

    @torch.no_grad()
    def save_onnx(self, out_path: str | Path, template: str | Path | None = None,
                  one_piece: bool | None = None) -> None:
        """The original graph with this module's weights in place of the original ones.

        one_piece (default: yes for a graph with padding masks, i.e. the large model): write the file
        for one piece at a time, as the site uses it and as the publisher's own int8 file of the large
        model is: batch fixed to 1 and the padding masks (which then do nothing) taken out.
        The repair of the large model's float graph (see _repair) is always written."""
        import onnx
        from onnx import numpy_helper

        proto = onnx.load(str(template or self.onnx_path))
        _repair(proto.graph)
        if self.own_masks if one_piece is None else one_piece:
            _one_piece(proto.graph)
        for init in proto.graph.initializer:
            if init.name in self._key:
                new = getattr(self.w, self._key[init.name]).detach().cpu().numpy().astype(np.float32)
                if list(new.shape) != list(init.dims):
                    raise ValueError(f'{init.name}: shape {list(new.shape)} does not fit {list(init.dims)}')
                init.CopyFrom(numpy_helper.from_array(new, init.name))
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        onnx.save(proto, str(out_path))


def _repair(graph) -> list[str]:
    """The published float file of the large model (2025-07-03) lost one step when it was exported: the
    sequence that comes back up from the 8x-reduced stack must be cut to ceil(T / 4) frames before the
    next stack (the small model's file and the publisher's int8 file of the large model both do it).
    Without the cut the stack sees one frame too many for half of all input lengths, its padding masks
    no longer fit, and onnxruntime stops with a broadcast error - at 700 frames, the site's window,
    among others.  The cut is put back here, both for training and in what save_onnx writes."""
    from onnx import TensorProto, helper, numpy_helper

    up, frames = '/encoder/8/Reshape_output_0', '/encoder/Gather_output_0'
    made = {o for n in graph.node for o in n.output}
    readers = [n for n in graph.node if up in n.input]
    if up not in made or frames not in made or not readers:
        return []
    by_out = {o: n for n in graph.node for o in n.output}

    def is_cut(n) -> bool:      # a Slice along the time axis (0) with an end that is worked out from the input
        if n.op_type != 'Slice' or len(n.input) < 4:
            return False
        end, axes = by_out.get(n.input[2]), by_out.get(n.input[3])
        if end is None or end.op_type == 'Constant' or axes is None or axes.op_type != 'Constant':
            return False
        return numpy_helper.to_array(axes.attribute[0].t).tolist() == [0]

    if any(is_cut(n) for n in readers):
        return []
    pre, cut = 'urktv/encoder/8/cut', 'urktv/encoder/8/cut_output_0'

    def const(name: str, value: list[int] | int):
        dims = [len(value)] if isinstance(value, list) else []
        vals = value if isinstance(value, list) else [value]
        return helper.make_node('Constant', [], [name], value=helper.make_tensor(name, TensorProto.INT64, dims, vals))

    new = [const(f'{pre}/three', 3), const(f'{pre}/four', 4), const(f'{pre}/zero', [0]), const(f'{pre}/one', [1]),
           helper.make_node('Add', [frames, f'{pre}/three'], [f'{pre}/add'], name=f'{pre}/Add'),
           helper.make_node('Div', [f'{pre}/add', f'{pre}/four'], [f'{pre}/div'], name=f'{pre}/Div'),
           helper.make_node('Unsqueeze', [f'{pre}/div', f'{pre}/zero'], [f'{pre}/end'], name=f'{pre}/Unsqueeze'),
           helper.make_node('Slice', [up, f'{pre}/zero', f'{pre}/end', f'{pre}/zero', f'{pre}/one'], [cut], name=f'{pre}/Slice')]
    for n in readers:
        for k, i in enumerate(n.input):
            if i == up:
                n.input[k] = cut
    nodes = list(graph.node)
    at = next(k for k, n in enumerate(nodes) if up in n.output) + 1
    del graph.node[:]
    graph.node.extend(nodes[:at] + new + nodes[at:])
    return [f'cut to ceil(T/4) frames put back after {up}']


def _outer_inputs(node) -> set[str]:
    names = {i for i in node.input if i}
    for a in node.attribute:
        if a.type == 5:   # a sub-graph (If): it may read values of the graph around it
            for n in a.g.node:
                names |= _outer_inputs(n)
            names |= {o.name for o in a.g.output}
    return names


def _one_piece(graph) -> None:
    """Take the padding masks out (Where(mask, constant, x) becomes x), drop what is then unused, fix the batch to 1."""
    from onnx import numpy_helper

    scalars = {n.output[0] for n in graph.node if n.op_type == 'Constant' and n.attribute[0].name == 'value'
               and numpy_helper.to_array(n.attribute[0].t).size == 1}
    rename = {n.output[0]: n.input[2] for n in graph.node
              if n.op_type == 'Where' and n.input[1] in scalars and n.input[2] not in scalars}

    def rewire(g) -> None:
        for n in g.node:
            for k, i in enumerate(n.input):
                if i in rename:
                    n.input[k] = rename[i]
            for a in n.attribute:
                if a.type == 5:
                    rewire(a.g)

    rewire(graph)
    live, kept = {o.name for o in graph.output}, []
    for n in reversed(graph.node):
        if any(o in live for o in n.output):
            kept.append(n)
            live |= _outer_inputs(n)
    kept.reverse()
    del graph.node[:]
    graph.node.extend(kept)
    del graph.value_info[:]
    for t in list(graph.input) + list(graph.output):
        dim = t.type.tensor_type.shape.dim[0]
        dim.ClearField('dim_param')
        dim.dim_value = 1


def quantize_int8(f32: str | Path, i8: str | Path) -> None:
    """The small file the site downloads: MatMul weights as 8-bit, as export.py and the publisher do."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(model_input=str(f32), model_output=str(i8), op_types_to_quantize=['MatMul'],
                     weight_type=QuantType.QInt8)


def load_weights(model: OnnxNet, path: str | Path) -> dict:
    """Loads a checkpoint saved by train.py --init-onnx.  Returns what did not match."""
    ckpt = torch.load(str(path), map_location='cpu', weights_only=False)
    state = ckpt['model'] if 'model' in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    return {'missing': list(missing), 'unexpected': list(unexpected)}
