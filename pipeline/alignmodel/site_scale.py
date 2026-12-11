"""
Bake the site's sample scale into a lyric-alignment ONNX file, so the model can be swapped in through
public/models.json alone (every installed extension, no code change).

The site (src/core/fbank.ts) computes Kaldi fbank on samples multiplied by 32768. Our models were trained
and scored on samples in [-1, 1] (train.py: torchaudio kaldi.fbank of int16 / 32768). Multiplying the
samples by s multiplies every mel energy by s^2, so each log-mel feature moves up by 2 ln s = 20.794415,
except where the energy floor log(1.1920929e-7) = -15.942385 applies. Hence, exactly:

    feature_at_x1 = max(feature_at_site_scale - 20.794415, -15.942385)

This script puts those two nodes (Sub, Max) in front of every consumer of the input 'x' and leaves the
inputs, outputs and the rest of the graph as they are. It then checks on real audio windows that

    adapted model(features at x32768) == original model(features at x1)

!! The adapted files assume the site keeps '* 32768' in fbank.ts. If fbank.ts ever drops it, the
   models.json align entries must go back to the plain files in the same deploy.

  venv-eval/Scripts/python.exe pipeline/alignmodel/site_scale.py \
      --model C:/Users/AFA/urktv-work/models/align/urktv-cmn-v2-small/model.int8.onnx \
      --out   C:/Users/AFA/urktv-work/models/align/urktv-cmn-v2-small/model.site.int8.onnx \
      --check-songs C:/Users/AFA/urktv-work/songs/cmn-v1 --check-split pipeline/alignmodel/split-cmn-v1.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

SITE_SCALE = 32768.0
SHIFT = 2.0 * math.log(SITE_SCALE)          # 20.794415...
FLOOR = math.log(1.1920928955078125e-07)   # -15.942385...; kaldi fbank's log floor (float32 eps)
INPUT = 'x'


def _rewire(graph, old: str, new: str) -> int:
    """Point every use of `old` in `graph` (and in its subgraphs) at `new`; return how many were changed."""
    n = 0
    for node in graph.node:
        for k, name in enumerate(node.input):
            if name == old:
                node.input[k] = new
                n += 1
        for att in node.attribute:
            if att.g is not None and len(att.g.node):
                n += _rewire(att.g, old, new)
            for sub in att.graphs:
                n += _rewire(sub, old, new)
    return n


def adapt(src: Path, dst: Path) -> None:
    import onnx
    from onnx import helper, numpy_helper

    m = onnx.load(str(src))
    try:
        onnx.checker.check_model(m)
        strict = True
    except onnx.checker.ValidationError as e:
        # k2-fsa's Zipformer exports (the published ones too) have If subgraphs that onnx's checker rejects
        # although onnxruntime runs them; then the numeric check below is the test.
        strict = False
        print(f'note: onnx.checker rejects the original as well ({str(e).splitlines()[0][:120]}); '
              'relying on the onnxruntime check', flush=True)
    g = m.graph
    if not any(i.name == INPUT for i in g.input):
        sys.exit(f'{src}: no graph input named {INPUT!r}')
    if any(n.name.startswith('urktv_site_scale') for n in g.node):
        sys.exit(f'{src}: already adapted')
    if any(o.name == INPUT for o in g.output):
        sys.exit(f'{src}: {INPUT!r} is also a graph output')
    out = 'x__urktv_x1'
    uses = _rewire(g, INPUT, out)
    g.initializer.extend([numpy_helper.from_array(np.array(SHIFT, np.float32), 'urktv_site_shift'),
                          numpy_helper.from_array(np.array(FLOOR, np.float32), 'urktv_site_floor')])
    new = [helper.make_node('Sub', [INPUT, 'urktv_site_shift'], ['x__urktv_shifted'], name='urktv_site_scale_sub'),
           helper.make_node('Max', ['x__urktv_shifted', 'urktv_site_floor'], [out], name='urktv_site_scale_max')]
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(new + nodes)
    meta = {p.key: p for p in m.metadata_props}
    note = ('URKTV: expects the site fbank of samples x32768 (src/core/fbank.ts); '
            f'input adapter max(x - {SHIFT:.6f}, {FLOOR:.6f}) built in')
    if 'urktv_input' in meta:
        meta['urktv_input'].value = note
    else:
        p = m.metadata_props.add()
        p.key, p.value = 'urktv_input', note
    if strict:
        onnx.checker.check_model(m)
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(dst))
    print(f'{dst}: adapter in front of {uses} use(s) of {INPUT!r}, {dst.stat().st_size} bytes', flush=True)


def check(plain: Path, adapted: Path, songs: Path, split: Path | None, n_songs: int, audio: str) -> dict:
    """Run the site's 7 s windows of a few songs through both files.

    feature_diff    max |adapter(features at x32768) - features at x1|: the adapter's arithmetic
    graph_diff      max |adapted(features at x32768) - plain(adapter applied in numpy)|: the graph edit;
                    both runs see bit-identical model inputs, so this must be ~0
    model_jitter    max |plain(features at x1) - plain(adapter applied in numpy)|: how far the plain
                    model itself moves for an input change of feature_diff (int8 files move a lot,
                    float32 files do not); for information
    without_adapter max |plain(features at x1) - plain(features at x32768)|: the error being fixed
    """
    import onnxruntime as ort
    import soundfile as sf

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'aisongs'))
    from align_eval import CONTEXT, WINDOW, fbank

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    a = ort.InferenceSession(str(plain), opts, providers=['CPUExecutionProvider'])
    b = ort.InferenceSession(str(adapted), opts, providers=['CPUExecutionProvider'])
    ids = json.loads(split.read_text(encoding='utf-8'))['test'] if split else sorted(p.name for p in songs.iterdir())
    folders = [songs / i for i in ids if (songs / i / audio).exists()][:n_songs]
    worst = dict.fromkeys(('feature_diff', 'graph_diff', 'model_jitter', 'without_adapter'), 0.0)
    agree, frames, windows = 0, 0, 0
    sr = 16000
    for f in folders:
        y, r = sf.read(str(f / audio), dtype='float32', always_2d=True)
        assert r == sr, (f, r)
        y = y.mean(axis=1)
        y = np.clip(np.round(y * 32767), -32768, 32767) / 32767  # the tap's int16 step
        y = y.astype(np.float32)
        for start in range(0, len(y), WINDOW * sr):
            lo, hi = max(0, start - CONTEXT * sr), min(len(y), start + (WINDOW + CONTEXT) * sr)
            if hi - lo < sr // 2:
                break
            x1 = fbank(y[lo:hi], 1.0)[None]
            xs = fbank(y[lo:hi], SITE_SCALE)[None]
            xa = np.maximum(xs - np.float32(SHIFT), np.float32(FLOOR))
            lens = np.array([x1.shape[1]], np.int64)
            ref = a.run(['log_probs'], {'x': x1, 'x_lens': lens})[0]
            via = a.run(['log_probs'], {'x': xa, 'x_lens': lens})[0]
            got = b.run(['log_probs'], {'x': xs, 'x_lens': lens})[0]
            bug = a.run(['log_probs'], {'x': xs, 'x_lens': lens})[0]
            for k, v in (('feature_diff', xa - x1), ('graph_diff', got - via), ('model_jitter', ref - via),
                         ('without_adapter', ref - bug)):
                worst[k] = max(worst[k], float(np.abs(v).max()))
            agree += int((ref.argmax(-1) == got.argmax(-1)).sum())
            frames += ref.shape[1]
            windows += 1
    worst['argmax_agree_with_x1'] = agree / max(1, frames)
    worst.update(songs=len(folders), windows=windows, frames=frames)
    return worst


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True, type=Path, help='plain ONNX file (features of samples in [-1, 1])')
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--check-songs', type=Path, help='song folders to check on (each with --audio)')
    ap.add_argument('--check-split', type=Path, help="split file: check on its 'test' songs")
    ap.add_argument('--check-n', type=int, default=5)
    ap.add_argument('--audio', default='mix1.sep16k.wav')
    args = ap.parse_args()
    adapt(args.model, args.out)
    if args.check_songs:
        res = check(args.model, args.out, args.check_songs, args.check_split, args.check_n, args.audio)
        print(json.dumps(res, indent=1), flush=True)
        ok = res['feature_diff'] < 1e-4 and res['graph_diff'] < 1e-4
        print('PASS' if ok else 'FAIL', flush=True)
        if not ok:
            sys.exit(1)


if __name__ == '__main__':
    main()
