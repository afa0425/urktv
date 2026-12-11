"""
fp16 storage, fp32 compute: every large float32 weight of an ONNX file is stored as float16 and Cast back
to float32 at the start of the graph.  The download halves, every kernel still runs in float32, so the
file runs anywhere the float32 one does (onnxruntime wasm and WebGPU).  A true float16 graph
(onnxconverter_common.float16) crashes onnxruntime's CPU provider on this model (segfault, 12/11).

  python pipeline/pitchmodel/fp16w.py IN.onnx OUT.onnx [--min-elems 4096]

Checked on the pitch model (urktv-pitch-v1): 366 -> 183 MB, max |salience diff| 0.004 on 3 held-out songs,
voiced/unvoiced agree on 99.97-100% of frames, same pitch bin (+-1) on 100% of voiced frames.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def fp16_storage(src: str, dst: str, min_elems: int = 4096) -> tuple[int, int]:
    m = onnx.load(src)
    g = m.graph
    inits, casts, n16, n32 = [], [], 0, 0
    for init in g.initializer:
        if init.data_type == TensorProto.FLOAT and int(np.prod(init.dims, dtype=np.int64)) >= min_elems:
            h = numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), init.name + '__fp16')
            inits.append(h)
            casts.append(helper.make_node('Cast', [h.name], [init.name], to=TensorProto.FLOAT, name=init.name + '__cast'))
            n16 += 1
        else:
            inits.append(init)
            n32 += 1
    del g.initializer[:]
    g.initializer.extend(inits)
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(casts + nodes)
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    return n16, n32


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('dst')
    ap.add_argument('--min-elems', type=int, default=4096, help='smaller tensors stay float32')
    args = ap.parse_args()
    n16, n32 = fp16_storage(args.src, args.dst, args.min_elems)
    print(f'{n16} weights stored as fp16, {n32} kept; '
          f'{os.path.getsize(args.src) / 1e6:.1f} MB -> {os.path.getsize(args.dst) / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
