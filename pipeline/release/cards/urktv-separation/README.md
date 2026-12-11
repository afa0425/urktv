---
license: mit
library_name: onnx
pipeline_tag: audio-to-audio
tags:
- music-source-separation
- vocal-removal
- karaoke
- onnx
- webgpu
base_model: KimberleyJSN/melbandroformer
---

# URKTV vocal separators

Two ONNX models that split a song into vocals and accompaniment for the URKTV karaoke site. They run in the
singer's own browser (onnxruntime-web); the site never uploads, stores or re-broadcasts the music.

| file | tier | network | runs on |
|---|---|---|---|
| `urktv-sep-fast-v2.onnx` | fast | MDX23C (TFC-TDF v3), 5.96 M parameters, trained by URKTV | CPU (wasm) or GPU (WebGPU) |
| `urktv-sep-best-v1.fp16.onnx` | best | Mel-Band RoFormer, fine-tuned from Kimberley Jensen's vocal model; float16 weights, float32 compute | GPU (WebGPU) |

## Interface

Both files take and return a complex spectrogram; the STFT and inverse STFT are done outside the model.
44.1 kHz stereo, periodic Hann window, centred with reflect padding, unnormalised; channel order L re, L im,
R re, R im. The output is the vocals' complex spectrogram (not a mask); accompaniment = mix - vocals.

- fast: float32 `[1, 4, 2048, 256]` -> float32 `[1, 4, 2048, 256]`. n_fft 6144, hop 1024, the first 2048 bins,
  256 frames = 261,120 samples per run. Same interface as UVR-MDX-NET 9703 (the site multiplies the vocals by 1.03).
- best: float32 `[1, 4, 1025, 801]` -> float32 `[1, 4, 1025, 801]`. n_fft 2048, hop 441, all 1025 bins,
  801 frames = 8 s per run. Same interface as `audiojs/mel-roformer`.

## Training data

URKTV's own AI-generated Mandarin songs (ACE-Step 1.5, MIT), each with separate vocal and accompaniment
tracks: 453 training songs and 50 held-out test songs. Each training song is remixed several ways (levels,
effects, mastering and a lossy codec on the mix, like a streaming master): 3 remixes per song for best-v1,
8 for fast-v2, where some remixes put the vocal over another training song's accompaniment.
No commercial recordings were used.

## Results

50 held-out songs, run exactly the way the site runs the models (same STFT, chunking and joins), SDR in dB
(mean over songs, higher is better):

| model | vocals | accompaniment | work per run |
|---|---|---|---|
| UVR-MDX-NET 9703 (the site's previous fast model) | 12.40 | 12.46 | 224.9 GFLOP |
| **urktv-sep-fast-v2** | **12.92** (better on 39/50 songs) | **12.71** (30/50) | 93.2 GFLOP |
| Mel-Band RoFormer, original weights (the site's previous best model) | TBD | TBD | TBD |
| **urktv-sep-best-v1** | TBD | TBD | TBD |

## Licence

MIT (see LICENSE). `urktv-sep-best-v1` is a fine-tune of Kimberley Jensen's Mel-Band RoFormer vocal model
(https://huggingface.co/KimberleyJSN/melbandroformer, MIT); her copyright notice is kept in LICENSE.
Training used ZFTurbo's Music-Source-Separation-Training (MIT).
