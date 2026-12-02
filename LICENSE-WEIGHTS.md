# License of the model files, figures and documentation

The Teveration 1 model files (`backbone.safetensors`, `adapter.safetensors`, `head.safetensors`, `vision.safetensors`,
`codec.safetensors`, `manifest.json`), the figures in `assets/` and `benchmarks/results/`, and the documentation are
Copyright 2026 DmitrofNET and licensed under the
[Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/legalcode) (CC BY 4.0).

You may copy, redistribute, convert, quantize, fine-tune and build on them, also commercially, as long as you give
credit, link to the license and say what you changed. A sufficient credit line is:

> Teveration 1 by DmitrofNET, https://github.com/DmitrofNETDev/Teveration-1

In a paper, cite it as given in `CITATION.cff`.

## What the model files are derived from

The model files are a compressed derivative of the works below. Each is licensed under the Apache License, Version 2.0,
which permits derivative works under other terms provided its own conditions are met; this section and `NOTICE` are the
required statement of origin and of changes.

| Part of Teveration 1 | Derived from | Change |
|---|---|---|
| `backbone.safetensors`, ternary matrices and embedding | Ternary Bonsai 2 4B (Prism ML), itself built from Qwen3.5-4B (Alibaba Cloud) | repacked from 2 bits to 1.6 bits per weight, values unchanged |
| `backbone.safetensors`, small tensors | Qwen3.5-4B (Alibaba Cloud) | stored in half precision |
| `adapter.safetensors` | Jeveration LoRA (The Jeveration Authors), Qwen3.5-4B, Ternary Bonsai 2 4B | re-fitted in closed form to the ternary base at rank 512, factors rounded to 4 bits |
| `head.safetensors` | Jeveration checkpoint `jeveration.pt` | large matrices rounded to 4 bits, the rest in half precision |
| `vision.safetensors` | Qwen3.5-4B vision tower | rounded to 8 bits |
| `codec.safetensors` | Jeveration `source_decoder512.pt`, CLIP ViT-L/14-336 text tower (OpenAI), TA-TiTok VQ-128 codebook (Bytedance) | decoder rounded to 8 bits, CLIP text tower to 4 bits, vision tower of CLIP removed |
| `model/qwen/*`, `model/tatitok/config.json` | Qwen3.5-4B, TA-TiTok | unchanged tokenizer and configuration files, under their original Apache 2.0 license |

The example inputs in `assets/inputs/` are from the Jeveration repository (Apache 2.0).

The source code of this repository is not covered by this file: it is licensed under the Apache License, Version 2.0
(`LICENSE`), with the attribution notice in `NOTICE`.
