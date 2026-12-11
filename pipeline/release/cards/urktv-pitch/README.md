---
license: mit
library_name: onnx
tags:
- pitch-estimation
- f0
- singing-voice
- karaoke
- onnx
---

# URKTV pitch models (singing, Mandarin first)

Two ONNX models that track the sung melody for the URKTV karaoke site's pitch bar. They run in the singer's
own browser (onnxruntime-web).

| file | tier | network | notes |
|---|---|---|---|
| `urktv-pitch-fast-v1.onnx` | fast | FCPE, fine-tuned | same file format and decoding as FCPE (`Scicom-intl/fcpe-onnx`) |
| `urktv-pitch-best-v1.fp16.onnx` | best | RMVPE, fine-tuned; float16 weights, float32 compute | RMVPE's bins and frame timing (below) |

## Interface

Both: input `audio` float32 `[1, N]`, 16 kHz mono waveform (the mel front end is inside the graph);
output `salience` float32 `[1, N // 160 + 1, 360]`, one row per 10 ms, values 0..1.

- fast: FCPE's bins, cents above 10 Hz = linspace(1200 log2(3.27), 1200 log2(197.55), 360), i.e. 32.7 to 1975.5 Hz;
  frame i centred at i x 10 ms + 5 ms.
- best: RMVPE's bins, cents above 10 Hz = 1997.3794084376191 + 20 k, i.e. 31.7 to 2005.5 Hz; frame i centred at i x 10 ms.

Decode: take the peak bin, average the cents of the 9 bins around it weighted by salience, f0 = 10 x 2^(cents/1200);
unvoiced when the peak is below the threshold.

## Training data

URKTV's own AI-generated Mandarin songs (ACE-Step 1.5, MIT): 453 training songs (several remixes each, full
mixes and separated vocals) and 50 held-out test songs. The reference pitch is measured with RMVPE on each
song's isolated vocal track, so the scores below may favour the RMVPE-based model. No commercial recordings.

## Results

50 held-out songs, the audio prepared exactly as the site prepares it (44.1 kHz stereo -> 22.05 kHz mono ->
16 kHz, 2 s pieces with 0.3 s context). Overall accuracy (share of 10 ms frames with the right voicing and,
when voiced, a pitch within 50 cents; higher is better):

| input | FCPE (original) | urktv-pitch-fast-v1 | urktv-pitch-best-v1 |
|---|---|---|---|
| vocal separated by UVR-MDX-NET 9703, the site's previous decode (threshold 0.33, leak gate) | 0.922 | 0.939 | 0.944 |
| same vocal, each model's own setting (no leak gate; threshold 0.6 fast / 0.25 best) | 0.922 (its best is with the gate) | 0.969 | 0.975 |
| vocal separated by urktv-sep-fast-v2 | TBD | TBD | TBD |
| full mix | 0.645 | 0.906 | 0.952 |

## Licence

MIT (see LICENSE). `urktv-pitch-fast-v1` is a fine-tune of FCPE (torchfcpe `fcpe_c_v001`, MIT, Copyright (c) 2023
CN_ChiTu; ONNX conversion by Scicom-intl). `urktv-pitch-best-v1` is a fine-tune of RMVPE weights `rmvpe.pt` as
distributed by the RVC project (`lj1995/VoiceConversionWebUI`, MIT, Copyright (c) 2023 liujing04, 源文雨, Ftps).
