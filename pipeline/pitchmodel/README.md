# pitchmodel: URKTV's own singing-pitch model (reads the full mix)

RMVPE weights `rmvpe.pt` (MIT, HF lj1995/VoiceConversionWebUI, sha256 6d62215f...) in
urktv-work/models/pitch. Network code from RVC infer/rmvpe.py (MIT); the paper repo Dream-High/RMVPE
(Apache-2.0, cloned at code/rmvpe) uses 256 mels and does not fit these weights.

Files
- `rmvpe_model.py` net + conv-STFT mel (= torch.stft within 6e-5) + decode; strict load checked on CPU
- `label.py` answer from the clean vocals.wav (teacher = original RMVPE): f0 + use mask per 10 ms -> data/pitch-cmn-v1/<id>.f0.npy, .use.npy, manifest.json
- `eval.py` RPA / RCA / VR / VFA / OA on held-out mix1 (baseline = --ckpt rmvpe.pt)
- `train.py` own small fine-tune loop (upstream has none for these weights): weighted BCE as RMVPE, Adam 5e-5
- `export_onnx.py` audio [1,N] 16 kHz -> salience [1,T,360] (site pitch worker contract; bins/frame offset differ from FCPE, see file)

Uses venv-eval. Commands:
```
python pipeline/pitchmodel/label.py --device cuda          # all 503 (CPU also works, ~10 s/song)
python pipeline/pitchmodel/eval.py --ckpt C:/Users/AFA/urktv-work/models/pitch/rmvpe.pt --out C:/Users/AFA/urktv-work/exp/pitch/eval_baseline_mix1.json --device cuda
python pipeline/pitchmodel/train.py --device cuda
python pipeline/pitchmodel/eval.py --ckpt C:/Users/AFA/urktv-work/exp/pitch/rmvpe_ft_v1/best.pt --out C:/Users/AFA/urktv-work/exp/pitch/eval_ft_mix1.json --device cuda
python pipeline/pitchmodel/export_onnx.py --ckpt C:/Users/AFA/urktv-work/exp/pitch/rmvpe_ft_v1/best.pt --out urktv-pitch-v1.onnx
```
SwiftF0 (lars76/swift-f0, MIT): inference package with model.onnx; training code is in a separate repo
lars76/swift-f0-training (GitHub licence field: MIT), so it can be trained / distilled from our RMVPE.

Split: pipeline/alignmodel/split-cmn-v1.json (shared with the align model), read by ../sepmodel/split.py.
CPU-measured baseline (original RMVPE, 5 held-out songs, whole mix1, vs labels from the clean vocal):
RPA 0.928, RCA 0.960, VR 0.987, VFA 0.252, OA 0.861 (exp/pitch/cpu_baseline_5songs_mix1.json).
The labels come from the same teacher, so pitch scores favour it; the big gap is VFA (voice "heard" in music).

Fast pitch model (12/11): `fcpe_ft.py` fine-tunes the site's own FCPE ONNX file (models.json "pitch", MIT) in
place, through `alignmodel/onnx_init.OnnxNet` (the graph runs in PyTorch; weights are written back into the same
graph), on the FULL MIX turned to 16 kHz exactly as the site does (down() + linear interpolation), 20% separated
vocals. Same inputs/outputs/bins/frame timing as the site's FCPE, so it is a models.json swap (feed the mix).
Validation = the site's own decode (eval_site_pitch.py) on the 50 held-out songs' mix1; step 0 reproduces
eval_site_pitch.py --input mix1 (OA 0.645).
```
python pipeline/pitchmodel/fcpe_ft.py --device cuda
python pipeline/pitchmodel/fcpe_ft.py --export C:/Users/AFA/urktv-work/exp/pitch/fcpe_ft_v1/best.pt --onnx-out C:/Users/AFA/urktv-work/models/pitch/urktv-pitch-fast-v1/model.onnx
```
Smaller download of the big (RMVPE) model: `fp16w.py` stores weights as float16 and computes in float32
(366 -> 183 MB; a true float16 graph segfaults onnxruntime's CPU provider).
