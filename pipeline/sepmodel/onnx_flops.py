"""
Work per run of an ONNX model (GFLOP, multiply-add = 2), for models.json "work" (the site's speed test
divides it by the seconds of song one run covers).  Counts Conv, ConvTranspose, MatMul and Gemm (where
nearly all the work is) on shapes inferred for a concrete input size; everything else is ignored.

  python pipeline/sepmodel/onnx_flops.py MODEL.onnx --shape input=1,4,2048,256
  python pipeline/sepmodel/onnx_flops.py C:/Users/AFA/urktv-work/models/site/UVR_MDXNET_1_9703.onnx --shape input=1,4,2048,256
      (12/4 figure for 9703: 219.9 GFLOP per run)
"""
from __future__ import annotations

import argparse

import numpy as np
import onnx
from onnx import shape_inference


def flops(path: str, shapes: dict[str, list[int]]) -> tuple[float, dict]:
    m = onnx.load(path)
    for i in m.graph.input:
        if i.name in shapes:
            dims = i.type.tensor_type.shape.dim
            for d, v in zip(dims, shapes[i.name]):
                d.ClearField('dim_param')
                d.dim_value = v
    m = shape_inference.infer_shapes(m, data_prop=True)
    g = m.graph
    shape = {}
    for vi in list(g.value_info) + list(g.input) + list(g.output):
        dims = vi.type.tensor_type.shape.dim
        if dims and all(d.HasField('dim_value') for d in dims):
            shape[vi.name] = [d.dim_value for d in dims]
    for init in g.initializer:
        shape[init.name] = list(init.dims)
    total, by_op, missing = 0.0, {}, 0
    for n in g.node:
        f = None
        if n.op_type in ('Conv', 'ConvTranspose'):
            w, x = shape.get(n.input[1]), shape.get(n.input[0])
            out = shape.get(n.output[0])
            if w and out and x:
                group = next((a.i for a in n.attribute if a.name == 'group'), 1)
                k = int(np.prod(w[2:]))
                if n.op_type == 'Conv':
                    f = 2 * int(np.prod(out)) * (w[1] * k)              # each output: Cin/group * k MACs
                else:
                    f = 2 * int(np.prod(x)) * (w[1] * k)                 # each input element feeds Cout/group * k
                _ = group
        elif n.op_type in ('MatMul', 'Gemm'):
            a, b = shape.get(n.input[0]), shape.get(n.input[1])
            out = shape.get(n.output[0])
            if a and b and out:
                kdim = a[-1] if not (n.op_type == 'Gemm' and any(x.name == 'transA' and x.i for x in n.attribute)) else a[0]
                f = 2 * int(np.prod(out)) * kdim
        else:
            continue
        if f is None:
            missing += 1
            continue
        total += f
        by_op[n.op_type] = by_op.get(n.op_type, 0) + f
    return total / 1e9, {'by_op_gflop': {k: round(v / 1e9, 2) for k, v in by_op.items()}, 'nodes_without_shape': missing}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('--shape', action='append', default=[], help='name=d0,d1,...')
    args = ap.parse_args()
    shapes = {s.split('=')[0]: [int(v) for v in s.split('=')[1].split(',')] for s in args.shape}
    g, info = flops(args.model, shapes)
    print(f'{args.model}: {g:.1f} GFLOP per run {info}')


if __name__ == '__main__':
    main()
