# sepmodel: URKTV's own vocal / accompaniment separation

Fine-tune Kim's Mel-Band RoFormer (weights MIT, HF KimberleyJSN/melbandroformer, sha256 87201f4d...,
identical to models/sep/vocals_mel_band_roformer.ckpt) on the cmn-v1 remixes with ZFTurbo's
Music-Source-Separation-Training (MIT, cloned at code/msst, commit a939b38). Then train a small fast
student with the same I/O as UVR-MDX-NET 9703.

Env: `C:/Users/AFA/urktv-work/venv-msst` (torch 2.11.0+cu128). MSST requirements minus pyaudio, wxpython,
keyboard, sageattention (GUI / Linux only); demucs and asteroid installed with --no-deps (diffq, pesq need
MSVC); protobuf 6.x (onnx needs >= 6.31). Freeze: urktv-work/logs/venv-msst-freeze.txt.

Files
- `split.py` fixed split (data/cmn-v1-split.json: sorted ids, every 10th held out -> 453 / 50)
- `layout.py` hard links into data/msst-cmn-v1/{train_mix (1359 = 453 x mix1..3, type 6), valid (50, mix1)}
- `configs/ft_kim_melroformer_cmn_v1.yaml` teacher fine-tune (8 s chunks, grad checkpointing, bs 2 x accum 4, bf16, lr 5e-6, EMA)
- `configs/student_mdx23c_fast.yaml` student (mdx23c, 5.96 M params, n_fft 6144 / hop 1024 / dim_f 2048 / dim_t 256 = 9703's STFT)
- `train_ft.py` launches MSST train.py, keeps only the newest best checkpoint, stops if C: < 30 GB free
- `eval_sdr.py` vocal + accompaniment SDR per song (mean / median)
- `student_onnx.py` export student core to ONNX: [1,4,2048,256] -> same (9703's contract in src/separate/mdx.ts)
- `roformer_onnx.py` export a fine-tuned Mel-Band RoFormer for "backing.best" (mdx.ts MODELS.roformer: [1,4,1025,801]
  mix STFT -> vocal STFT): WebGPU-friendly Core (time attention per 4 bands, freq transformer per <=201 frames, band
  averaging by Gather, every tensor <= 100 MB fp32, every node <= 8 inputs + outputs = WebGPU storage buffers,
  opset 17), model.onnx + model.fp16.onnx (pitchmodel/fp16w.py);
  `--check` = parity vs MSST / ONNX / fp16, tensor sizes, ops vs the onnxruntime-web 1.31.1 WebGPU table
- `eval_site_fast.py` SDR the way the site runs a separator (mdx.ts chunks, no overlap): `--preset mid` (backing.fast)
  or `roformer` (backing.best); an ONNX file on the CPU, or (`--ckpt`, roformer) our Core on CUDA; `--baseline` = per-song wins

Why the pre-made remixes (type 6) and not MSST's on-the-fly mixing: remix.py masters mix and answers with
one limiter curve and puts the codec on the mix only, like a YouTube master; MSST only sums stems (mp3 at
most) and with type 6 its augmentations would desync mix and stems, so augmentations are off.
The clean vocals.wav / accompaniment.wav are 48 kHz (MSST does not resample), the remixes are 44.1 kHz.

Commands (GPU, not run yet)
```
venv-msst/Scripts/python.exe pipeline/sepmodel/train_ft.py --preset teacher -- --do_max_batch --max_batch_limit 4
venv-msst/Scripts/python.exe pipeline/sepmodel/eval_sdr.py --ckpt C:/Users/AFA/urktv-work/models/sep/vocals_mel_band_roformer.ckpt --valid C:/Users/AFA/urktv-work/data/msst-cmn-v1/valid --out C:/Users/AFA/urktv-work/exp/sep/eval_baseline.json
venv-msst/Scripts/python.exe pipeline/sepmodel/eval_sdr.py --ckpt <exp/sep/ft_kim_v1/model_mel_band_roformer_ep_*.ckpt> --valid ... --out C:/Users/AFA/urktv-work/exp/sep/eval_ft.json
venv-msst/Scripts/python.exe pipeline/sepmodel/train_ft.py --preset student
venv-msst/Scripts/python.exe pipeline/sepmodel/student_onnx.py --ckpt <best student ckpt> --out student_fast.onnx
```
MUSDB18-HQ (zenodo 3338373): licence "Other (Non-Commercial)", "provided for educational purposes only",
no commercial use without the copyright holders' permission -> not MIT/Apache/BSD/CC-BY, so NOT used, not
downloaded. (eval_sdr.py `--acc-ref mix_minus_vocals` exists for any cleared multitrack set.)

Split: pipeline/alignmodel/split-cmn-v1.json (shared with the align model; split.py reads it first).
