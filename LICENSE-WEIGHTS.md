# License of the model files, figures and documentation

The Teveration 1 model files (the `Teveration-1-*.gguf` files), the figures in `assets/` and `benchmarks/results/`, and
the documentation are Copyright 2026 DmitrofNET and licensed under the
[Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/legalcode) (CC BY 4.0).

You may copy, redistribute, convert, quantize, fine-tune and build on them, also commercially, as long as you give
credit, link to the license and say what you changed. A sufficient credit line is:

> Teveration 1 by DmitrofNET, https://github.com/DmitrofNETDev/Teveration-1

In a paper, cite it as given in `CITATION.cff`.

## What the model files are derived from

The model files are a compressed derivative of the works below. Each is licensed under the Apache License, Version 2.0,
which permits derivative works under other terms provided its own conditions are met; this section and `NOTICE` are the
required statement of origin and of changes.

| File | Derived from | Change |
|---|---|---|
| `Teveration-1-backbone-PTQ1_0.gguf`, ternary matrices and token embedding | Ternary Bonsai 2 4B (Prism ML), itself built from Qwen3.5-4B (Alibaba Cloud) | none: copied bit for bit from `Ternary-Bonsai-2-4B-PTQ1_0.gguf` |
| `Teveration-1-backbone-PTQ1_0.gguf`, 225 small tensors | Qwen3.5-4B (Alibaba Cloud) | Bonsai's retrained norm gains and linear-attention state tensors replaced by Qwen's originals, reordered to the GGUF layout |
| `Teveration-1-adapter-Q4_0.gguf`, `-Q6_mix.gguf`, `-Q8_0.gguf` | Jeveration LoRA (The Jeveration Authors), Qwen3.5-4B, Ternary Bonsai 2 4B | re-fitted in closed form to the ternary base at rank 512; factors rounded to 4 bits, 8 and 4 bits, or 8 bits |
| `Teveration-1-image-Q4_0.gguf`, head and dense heads | Jeveration checkpoint `jeveration.pt` | matrices rounded to 4 or 8 bits; everything that depends only on the masked share folded into tables |
| `Teveration-1-image-Q4_0.gguf`, decoder | Jeveration `source_decoder512.pt` | matrices rounded to 8 bits |
| `Teveration-1-image-Q4_0.gguf`, text tower and codebook | CLIP ViT-L/14-336 text tower (OpenAI), TA-TiTok VQ-128 codebook (Bytedance) | text tower rounded to 4 bits, CLIP's vision tower removed, codebook unchanged |
| `Teveration-1-mmproj-Q8_0.gguf` | Ternary Bonsai 2 4B (`Ternary-Bonsai-2-4B-mmproj-Q8_0.gguf`), the Qwen3.5-4B vision tower | none: renamed |

The example inputs in `assets/inputs/` are from the Jeveration repository (Apache 2.0).

The source code of this repository is not covered by this file: it is licensed under the Apache License, Version 2.0
(`LICENSE`), with the attribution notice in `NOTICE`.
