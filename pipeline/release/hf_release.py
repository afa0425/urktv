"""
Publish URKTV's own models on Hugging Face and write the public/models.json entries for them.

Why this shape (see docs/HANDOFF-2026-11-27.md, section on our own models):
  - The extension downloads each model once and caches it under its exact URL forever (offscreen.ts
    fetchModel), so a published file is never replaced: every version gets a new file name, and models.json
    points at commit-pinned URLs  https://huggingface.co/<ns>/<repo>/resolve/<commit>/<file>.
  - Hugging Face, not GitHub releases: it sends Access-Control-Allow-Origin on every redirect (bench.html's
    worker fetch needs it) and huggingface.co / *.hf.co are in the extension's host_permissions.
  - Single-file ONNX only (the site creates sessions from one buffer).

  1. stage   build C:/Users/AFA/urktv-work/release/<repo>/ (card, licence, hard links to the model files),
             check every file against the site's contract for its models.json key, refuse cards with "TBD"
       venv-eval/Scripts/python.exe pipeline/release/hf_release.py stage
  2. upload  needs `hf auth login` once on this PC (by the owner, in a terminal; never paste the token in chat)
             and the owner's OK to publish. Creates the public repos, uploads, checks each URL the way the
             browser will fetch it, writes release/models.entries.json
       venv-eval/Scripts/python.exe pipeline/release/hf_release.py upload --namespace urktv
  3. the cloud 'hq' session copies models.entries.json into public/models.json (keys as listed) and deploys.

--only KEY[,KEY] limits both steps to some models (e.g. while backing.best is still being checked).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
W = Path('C:/Users/AFA/urktv-work')
REL = W / 'release'
M = W / 'models'

# models.json key -> what to publish. 'file' is the name in the repo: it carries the version and is never reused.
ENTRIES = [
    dict(key='backing.fast', repo='urktv-separation', file='urktv-sep-fast-v2.onnx',
         src=M / 'sep/urktv-sep-fast-v2/model.onnx',
         name='URKTV vocal separator, fast v2 (MDX23C, trained by URKTV)', version='sep-fast-v2 (2026-12-11)',
         license='MIT', contract=('spec', [1, 4, 2048, 256]),
         work={'gflop': 93.2, 'seconds': 5.782, 'note': 'per run: 2 x 2048 x 256 STFT frames, 254976 new samples'}),
    dict(key='backing.best', repo='urktv-separation', file='urktv-sep-best-v1.fp16.onnx',
         src=M / 'sep/urktv-sep-best-v1/model.fp16.onnx',
         name='URKTV vocal separator, best v1 (Mel-Band RoFormer fine-tuned by URKTV), float16 weights for the GPU',
         version='sep-best-v1 (2026-12-11)', license='MIT', needs='webgpu', contract=('spec', [1, 4, 1025, 801]),
         work={'gflop': 3107.1, 'seconds': 7.953, 'note': 'per run: 8 s segment, 350752 new samples'}),
    dict(key='align.fast', repo='urktv-align-cmn', file='urktv-align-cmn-small-v2.site.int8.onnx',
         src=M / 'align/urktv-cmn-v2-small/model.site.int8.onnx', tokens=M / 'align/urktv-cmn-v2-small/tokens.txt',
         name='URKTV lyric aligner, Mandarin singing, small v2, int8 (Zipformer CTC fine-tuned by URKTV)',
         version='align-cmn-small-v2 (2026-12-07; site input step 2026-12-11)', license='Apache-2.0',
         contract=('align', None)),
    dict(key='align.best', repo='urktv-align-cmn', file='urktv-align-cmn-large-v2.site.int8.onnx',
         src=M / 'align/urktv-cmn-v2-large/model.site.int8.onnx', tokens=M / 'align/urktv-cmn-v2-large/tokens.txt',
         name='URKTV lyric aligner, Mandarin singing, large v2, int8 (Zipformer CTC fine-tuned by URKTV)',
         version='align-cmn-large-v2 (2026-12-07; site input step 2026-12-11)', license='Apache-2.0',
         contract=('align', None)),
    dict(key='pitch', repo='urktv-pitch', file='urktv-pitch-fast-v1.onnx',
         src=M / 'pitch/urktv-pitch-fast-v1/model.onnx',
         name='URKTV pitch, fast v1 (FCPE fine-tuned by URKTV)', version='pitch-fast-v1 (2026-12-11)',
         license='MIT', contract=('pitch', None)),
    # Not read by the site until the extension decodes pitch from models.json (see the integration notes);
    # an older extension only ever reads "pitch" and must never get this file (its bins differ from FCPE's).
    dict(key='pitch.best', repo='urktv-pitch', file='urktv-pitch-best-v1.fp16.onnx',
         src=M / 'pitch/urktv-pitch-v1/model.fp16.onnx',
         name='URKTV pitch, best v1 (RMVPE fine-tuned by URKTV), float16 weights', version='pitch-best-v1 (2026-12-11)',
         license='MIT', contract=('pitch', None),
         decode={'bins': 360, 'cents0': 1997.3794084376191, 'centsStep': 20.0, 'frame0': 0.0, 'hop': 0.01}),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def check_contract(e: dict) -> str:
    """Open the file the way the site will (one buffer, CPU here) and check its inputs/outputs for the key."""
    import onnx
    import onnxruntime as ort

    m = onnx.load(str(e['src']), load_external_data=False)
    ext = [t.name for t in m.graph.initializer if t.data_location == onnx.TensorProto.EXTERNAL]
    if ext:
        raise SystemExit(f"{e['key']}: {len(ext)} external tensors; the site needs a single file")
    del m
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    s = ort.InferenceSession(str(e['src']), opts, providers=['CPUExecutionProvider'])
    ins, outs = s.get_inputs(), s.get_outputs()
    kind, shape = e['contract']
    sig = f"{[(i.name, i.type, i.shape) for i in ins]} -> {[(o.name, o.type, o.shape) for o in outs]}"
    bad = None
    if kind == 'spec':  # site feeds inputNames[0], reads outputNames[0], float32, batch 1
        if len(ins) != 1 or ins[0].type != 'tensor(float)' or outs[0].type != 'tensor(float)':
            bad = 'needs one float32 input and a float32 first output'
        elif [d if isinstance(d, int) else -1 for d in ins[0].shape] not in (shape, [-1] + shape[1:]):
            bad = f'input shape must be {shape}'
        elif [d if isinstance(d, int) else -1 for d in outs[0].shape] not in (shape, [-1] + shape[1:]):
            bad = f'output shape must be {shape}'
    elif kind == 'align':  # alignworker.ts: x float32 [1,T,80], x_lens int64 [1] -> log_probs
        names = {i.name: i for i in ins}
        if set(names) != {'x', 'x_lens'} or names['x'].type != 'tensor(float)' or names['x_lens'].type != 'tensor(int64)':
            bad = "inputs must be x (float32) and x_lens (int64)"
        elif names['x'].shape[-1] != 80:
            bad = 'x must have 80 features'
        elif 'log_probs' not in [o.name for o in outs]:
            bad = 'needs output log_probs'
    elif kind == 'pitch':  # alignworker.ts: audio float32 [1,N] -> salience [1,T,360]
        if [i.name for i in ins] != ['audio'] or ins[0].type != 'tensor(float)':
            bad = 'input must be audio (float32)'
        elif outs[0].name != 'salience' or outs[0].type != 'tensor(float)' or outs[0].shape[-1] != 360:
            bad = 'first output must be salience float32 [..., 360]'
    if bad:
        raise SystemExit(f"{e['key']} ({e['src']}): {bad}; found {sig}")
    return sig


def stage(entries: list[dict], allow_tbd: bool = False) -> dict:
    out = {}
    for repo in sorted({e['repo'] for e in entries}):
        cards = HERE / 'cards' / repo
        text = (cards / 'README.md').read_text(encoding='utf-8')
        if 'TBD' in text and not allow_tbd:
            raise SystemExit(f'{cards / "README.md"} still has TBD numbers; fill them before publishing')
        dst = REL / repo
        dst.mkdir(parents=True, exist_ok=True)
        for f in cards.iterdir():
            shutil.copyfile(f, dst / f.name)
    for e in entries:
        if not e['src'].exists():
            raise SystemExit(f"{e['key']}: missing {e['src']}")
        sig = check_contract(e)
        dst = REL / e['repo'] / e['file']
        if dst.exists() and (dst.stat().st_size != e['src'].stat().st_size or sha256(dst) != sha256(e['src'])):
            dst.unlink()
        if not dst.exists():
            try:
                os.link(e['src'], dst)
            except OSError:
                shutil.copyfile(e['src'], dst)
        if e.get('tokens'):
            shutil.copyfile(e['tokens'], REL / e['repo'] / 'tokens.txt')
        out[e['key']] = {'repo': e['repo'], 'file': e['file'], 'size': dst.stat().st_size, 'sha256': sha256(dst), 'io': sig}
        print(f"staged {e['key']}: {e['repo']}/{e['file']} {out[e['key']]['size']} bytes  {sig}", flush=True)
    (REL / 'staged.json').write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8')
    return out


def head_check(url: str, size: int) -> dict:
    """Follow redirects like the browser and check the final size and the CORS header on every hop."""
    hops, acao_all = [], True

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None

    opener = urllib.request.build_opener(NoRedirect)
    cur = url
    for _ in range(6):
        req = urllib.request.Request(cur, method='HEAD', headers={'Origin': 'https://urktv.afa0425.workers.dev'})
        try:
            r = opener.open(req, timeout=30)
            code, headers = r.status, r.headers
        except urllib.error.HTTPError as err:
            code, headers = err.code, err.headers
        acao = headers.get('Access-Control-Allow-Origin')
        acao_all &= bool(acao)
        hops.append({'status': code, 'acao': acao})
        if code in (301, 302, 303, 307, 308):
            cur = urllib.parse.urljoin(cur, headers['Location'])
            continue
        length = int(headers.get('Content-Length') or -1)
        if code != 200:  # some CDNs refuse HEAD on signed URLs: ask for one byte instead
            req = urllib.request.Request(cur, headers={'Origin': 'https://urktv.afa0425.workers.dev', 'Range': 'bytes=0-0'})
            try:
                r = opener.open(req, timeout=30)
                code, headers = r.status, r.headers
            except urllib.error.HTTPError as err:
                code, headers = err.code, err.headers
            acao_all &= bool(headers.get('Access-Control-Allow-Origin'))
            hops.append({'status': code, 'acao': headers.get('Access-Control-Allow-Origin'), 'range': True})
            total = (headers.get('Content-Range') or '/-1').rsplit('/', 1)[-1]
            length = int(total) if total.isdigit() else -1
            code = 200 if code == 206 else code
        return {'ok': code == 200 and length == size and acao_all, 'status': code, 'length': length,
                'cors_every_hop': acao_all, 'hops': hops}
    return {'ok': False, 'hops': hops, 'error': 'too many redirects'}


def upload(entries: list[dict], ns: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    who = api.whoami()  # fails clearly when nobody has run `hf auth login`
    print(f"logged in to Hugging Face as {who.get('name')}", flush=True)
    staged = stage(entries)
    commits = {}
    for repo in sorted({e['repo'] for e in entries}):
        rid = f'{ns}/{repo}'
        api.create_repo(rid, repo_type='model', private=False, exist_ok=True)
        have = {}
        try:
            for info in api.get_paths_info(rid, [e['file'] for e in entries if e['repo'] == repo]):
                if getattr(info, 'lfs', None):
                    have[info.path] = info.lfs.sha256
        except Exception:  # new repo
            pass
        for e in entries:
            if e['repo'] == repo and e['file'] in have and have[e['file']] != staged[e['key']]['sha256']:
                raise SystemExit(f"{rid}/{e['file']} already exists with other bytes; publish a new file name")
        files = [e['file'] for e in entries if e['repo'] == repo]
        info = api.upload_folder(folder_path=str(REL / repo), repo_id=rid, repo_type='model',
                                 allow_patterns=files + ['README.md', 'LICENSE', 'NOTICE', 'tokens.txt'],
                                 commit_message='URKTV models: ' + ', '.join(e['file'] for e in entries if e['repo'] == repo))
        commits[repo] = info.oid
        print(f'{rid}: commit {info.oid}', flush=True)
    result = {}
    for e in entries:
        url = f"https://huggingface.co/{ns}/{e['repo']}/resolve/{commits[e['repo']]}/{e['file']}"
        chk = head_check(url, staged[e['key']]['size'])
        if not chk['ok']:
            raise SystemExit(f"{e['key']}: {url} failed the download check: {chk}")
        entry = {'name': e['name'], 'version': e['version'], 'url': url, 'size': staged[e['key']]['size'],
                 'sha256': staged[e['key']]['sha256'], 'license': e['license'],
                 'source': f"https://huggingface.co/{ns}/{e['repo']}"}
        if e.get('tokens'):
            entry['tokens'] = f"https://huggingface.co/{ns}/{e['repo']}/resolve/{commits[e['repo']]}/tokens.txt"
        for k in ('needs', 'work', 'decode'):
            if e.get(k):
                entry[k] = e[k]
        result[e['key']] = entry
        print(f"{e['key']}: {url} ok ({chk['length']} bytes, CORS on every hop)", flush=True)
    (REL / 'models.entries.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f"wrote {REL / 'models.entries.json'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['stage', 'upload'])
    ap.add_argument('--namespace', default='urktv', help='Hugging Face user or organisation')
    ap.add_argument('--only', default='', help='comma-separated models.json keys')
    ap.add_argument('--allow-tbd', action='store_true', help='stage only: test with unfinished cards (never uploads)')
    args = ap.parse_args()
    keys = [k for k in args.only.split(',') if k]
    entries = [e for e in ENTRIES if not keys or e['key'] in keys]
    if keys and len(entries) != len(keys):
        sys.exit(f'unknown key in --only; known: {[e["key"] for e in ENTRIES]}')
    if any(e['key'] == 'backing.best' and not e['work']['gflop'] for e in entries):
        sys.exit('backing.best: fill work.gflop (pipeline/sepmodel/onnx_flops.py) first')
    if args.step == 'stage':
        stage(entries, args.allow_tbd)
    else:
        upload(entries, args.namespace)


if __name__ == '__main__':
    main()
