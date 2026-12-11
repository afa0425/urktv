---
license: apache-2.0
library_name: onnx
language:
- zh
tags:
- forced-alignment
- lyrics-alignment
- ctc
- singing-voice
- karaoke
- onnx
base_model:
- csukuangfj/sherpa-onnx-zipformer-ctc-small-zh-int8-2025-07-16
- csukuangfj/sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03
---

# URKTV lyric aligners (Mandarin singing)

Two CTC models that hear sung Mandarin, so the URKTV karaoke site can place each lyric line and character on
the song's timeline. They run in the singer's own browser (onnxruntime-web, wasm).

| file | tier | network |
|---|---|---|
| `urktv-align-cmn-small-v2.site.int8.onnx` | fast | Zipformer CTC (k2-fsa small, Chinese), fine-tuned on singing, int8 |
| `urktv-align-cmn-large-v2.site.int8.onnx` | best | Zipformer CTC (k2-fsa large, Chinese), fine-tuned on singing, int8 |

`tokens.txt`: the 1000 byte-level BPE tokens (identical to the base models' file); id 0 = blank.

## Interface

Inputs `x` float32 `[1, T, 80]` and `x_lens` int64 `[1]`; output `log_probs` float32 `[1, T', V]`
(log-softmax, 25 frames per second, T' = ((T - 7) // 2 + 1) // 2).

`x` is 80-bin Kaldi fbank of 16 kHz mono audio (25 ms / 10 ms, Povey window, no dither, snip_edges false,
20 to 7600 Hz) computed on samples scaled to [-32768, 32768], which is what the URKTV site computes.
**The `.site` files have a fixed input step built in**, `x -> max(x - 20.794415, -15.942385)`, which turns those
features into the features of samples in [-1, 1] that the models were trained on (exact; Kaldi's log-mel
features move by 2 ln 32768 when the samples are scaled by 32768, except at the energy floor). To use the
models on features of [-1, 1] samples, remove the two `urktv_site_scale_*` nodes at the input.

## Training data

URKTV's own AI-generated Mandarin songs (ACE-Step 1.5, MIT) with known lyrics and line timings: 453 training
songs (several remixes each, vocals separated with Mel-Band RoFormer) and 50 held-out test songs.
No commercial recordings.

## Results

50 held-out songs, 5 s windows with 1 s of context as on the site, separated vocal input, each model fed the way
the site feeds it today. CER = what the model writes when it listens freely, against the lyrics (lower is better);
lines placed = share of lyric lines the site accepts (CTC confidence >= -4.5):

| model | CER | lines placed | confidence, right lyrics (median) | confidence, wrong lyrics (median) |
|---|---|---|---|---|
| k2-fsa small (the site's previous fast model) | TBD | TBD | TBD | TBD |
| **urktv-align-cmn-small-v2** | TBD | TBD | TBD | TBD |
| k2-fsa large (the site's previous best model) | TBD | TBD | TBD | TBD |
| **urktv-align-cmn-large-v2** | TBD | TBD | TBD | TBD |

## Licence

Apache-2.0 (see LICENSE and NOTICE). These are fine-tuned derivatives of k2-fsa's Zipformer CTC Chinese models
(Apache-2.0); NOTICE lists the changes.
