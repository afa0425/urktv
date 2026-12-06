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
lars76/swift-f0-training (its licence not checked yet).
