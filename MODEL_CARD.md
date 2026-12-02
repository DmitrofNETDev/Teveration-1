---
license: cc-by-4.0
base_model: linlinlinlinsdada/Jeveration
base_model_relation: quantized
pipeline_tag: text-to-image
library_name: diffusers
language:
- en
tags:
- text-to-image
- image-to-image
- depth-estimation
- image-segmentation
- gguf
- ternary
- quantized
- jeveration
- qwen3.5
- bonsai
- comfyui
---

# Teveration 1

**The Jeveration image model in 2.8 GB of GGUF instead of 19 GB, with its own engine.** A ternary-backbone
quantization of [Jeveration](https://huggingface.co/linlinlinlinsdada/Jeveration) that keeps every feature of the
original: text-to-image, image-to-image (edge map or depth map to image, colorization, anime / Ghibli / watercolor
styles) and dense prediction (13-class segmentation, depth, surface normals). Built without any retraining.

- Engine, bindings, ComfyUI nodes, build scripts, tests and benchmarks: https://github.com/DmitrofNETDev/Teveration-1
- Original model: [linlinlinlinsdada/Jeveration](https://huggingface.co/linlinlinlinsdada/Jeveration), paper https://arxiv.org/abs/2611.24738

![Text-to-image, original next to Teveration 1](images/t2i_1.jpg)

Left of each pair: the original Jeveration. Right: Teveration 1 balanced, same prompt, same random state, same sampling
draw. These are the first 8 of the 32 benchmark pictures, not a selection.

## Files

A complete model is the backbone, the image file, **one** adapter and, for image-to-image and dense prediction, the
mmproj file.

| File | Size | Needed for | Content |
|---|---|---|---|
| [Teveration-1-backbone-PTQ1_0.gguf](https://huggingface.co/DmitrofNET/Teveration-1/resolve/main/Teveration-1-backbone-PTQ1_0.gguf?download=true) | 0.95 GB | everything | the ternary language model (1.75 bits per weight) |
| [Teveration-1-image-Q4_0.gguf](https://huggingface.co/DmitrofNET/Teveration-1/resolve/main/Teveration-1-image-Q4_0.gguf?download=true) | 0.72 GB | everything | image head, dense heads, decoder, CLIP text tower |
| [Teveration-1-adapter-Q6_mix.gguf](https://huggingface.co/DmitrofNET/Teveration-1/resolve/main/Teveration-1-adapter-Q6_mix.gguf?download=true) | 0.75 GB | **balanced** (default) | the low-rank path, 8-bit and 4-bit factors |
| [Teveration-1-adapter-Q4_0.gguf](https://huggingface.co/DmitrofNET/Teveration-1/resolve/main/Teveration-1-adapter-Q4_0.gguf?download=true) | 0.55 GB | small | the low-rank path, 4-bit factors |
| [Teveration-1-adapter-Q8_0.gguf](https://huggingface.co/DmitrofNET/Teveration-1/resolve/main/Teveration-1-adapter-Q8_0.gguf?download=true) | 1.04 GB | high | the low-rank path, 8-bit factors |
| [Teveration-1-mmproj-Q8_0.gguf](https://huggingface.co/DmitrofNET/Teveration-1/resolve/main/Teveration-1-mmproj-Q8_0.gguf?download=true) | 0.37 GB | image-to-image, dense prediction | the vision tower |

Totals with the vision tower: **2.59 GB** small, **2.79 GB** balanced, **3.08 GB** high. The original stack (Qwen3.5-4B,
`jeveration.pt`, two decoders, CLIP, TA-TiTok) is 19.08 GB.

You do not have to pick files by hand: every route below downloads what it needs.

These GGUF files need the **Teveration engine**. The backbone uses PrismML's ternary tensor type and the image file is
an architecture of its own, so stock llama.cpp, Ollama and LM Studio cannot load them (and, being text-chat runtimes,
could not return a picture from any model). For a chat front end, run `teveration serve` and use it as the image
backend (OpenAI images API).

## Use

The model runs in the Teveration engine, which keeps the weights packed in memory. No PyTorch is needed to run it. The
engine build for your machine (Windows, Linux, macOS; CUDA, Vulkan, Metal or CPU) is downloaded on first use.

### diffusers

```python
from diffusers import DiffusionPipeline

pipe = DiffusionPipeline.from_pretrained("DmitrofNET/Teveration-1", custom_pipeline="DmitrofNET/Teveration-1", trust_remote_code=True)
image = pipe("A lighthouse on a rocky cliff under a stormy sky.", seed=0).images[0]
image = pipe(image=photo, task="ghibli").images[0]        # hed, depth, colorize, anime, ghibli, watercolor
maps = pipe.dense_predict(photo)                          # {"seg", "depth", "normal"}
```

### transformers

```python
from transformers import AutoModel

model = AutoModel.from_pretrained("DmitrofNET/Teveration-1", trust_remote_code=True)
images = model.text_to_image(["A lighthouse on a rocky cliff under a stormy sky."], seed=0)     # uint8 [B, 512, 512, 3]
images = model.image_to_image(photos, task="colorize")
maps = model.dense_predict(photos)
```

### Python, without either

```bash
pip install git+https://github.com/DmitrofNETDev/Teveration-1
python -m teveration t2i "A lighthouse on a rocky cliff under a stormy sky." --seed 0
```

```python
from teveration import Teveration

tev = Teveration()                    # device="auto" | "cuda" | "vulkan" | "cpu", quality="small" | "balanced" | "high"
images = tev.text_to_image(["An oil painting of sunflowers in a blue ceramic vase."], seed=0)
```

### ComfyUI

Four nodes (loader, text to image, image to image, dense prediction):
[comfyui/](https://github.com/DmitrofNETDev/Teveration-1/tree/main/comfyui).

### Command line and server

Engine archives are on the [GitHub release](https://github.com/DmitrofNETDev/Teveration-1/releases).

```bash
hf download DmitrofNET/Teveration-1 --include "*.gguf" --local-dir models
teveration t2i --model models --prompt "A lighthouse on a rocky cliff under a stormy sky."
teveration serve --model models --port 8188        # OpenAI images API and the AUTOMATIC1111 txt2img call
```

## Where it runs

| | Status |
|---|---|
| NVIDIA GPUs (CUDA 12), Windows and Linux | measured on an RTX 4070, every feature |
| CPU only | measured on Windows; the Linux and macOS builds run a self-test in CI |
| AMD and Intel GPUs (Vulkan) | built in CI and self-tested there on a software Vulkan driver. Not yet run on an AMD card |
| Apple Silicon (Metal) | built in CI, not yet run on a Mac GPU |

## Evaluation

Measured from these files on an RTX 4070 with
[benchmarks/run.py](https://github.com/DmitrofNETDev/Teveration-1/blob/main/benchmarks/run.py). Both models answer the
same requests with the same random states and sampling draws; each number compares Teveration's output with the
original's output for the same request.

| | Jeveration (original) | small | **balanced** | high |
|---|---|---|---|---|
| Download and disk size | 19.08 GB | 2.59 GB | **2.79 GB** | 3.08 GB |
| GPU memory in use, every feature loaded | 11.4 GB (generator alone) | 4.8 GB | **4.7 GB** | 4.7 GB |
| Text-to-image, CLIP text score (32 pictures) | 0.321 | 0.316 | **0.323** | 0.322 |
| Text-to-image, similarity to the original's picture (worst case) | 1 | 0.961 (0.892) | **0.965 (0.851)** | 0.969 (0.920) |
| Image-to-image, similarity to the original's picture (worst case), 8 pictures | 1 | 0.973 (0.928) | **0.969 (0.934)** | 0.968 (0.943) |
| Segmentation, pixels agreeing with the original (4 rooms) | 100% | 96.1% | **96.6%** | 97.1% |
| Depth, difference from the original | 0% | 3.7% | **2.4%** | 2.0% |
| Surface normals, difference from the original | 0° | 8.8° | **7.7°** | 6.5° |
| One 512 px picture, RTX 4070 | | 0.18 s | **0.18 s** | 0.17 s |

Balanced also: load 5 s, image-to-image 0.30 s, dense prediction 0.92 s, process RAM 2.3 GB;
text-to-image only needs 4.0 GB of GPU memory. On the CPU alone: 9 s per picture, 4.2 GB of RAM.

The pictures match their prompts as well as the original's do, but they are not the same pictures: compositions and
colours shift. This is a small-sample fidelity check against the original. The public benchmarks follow.

![Image-to-image: input, original, Teveration 1](images/i2i.jpg)

![Segmentation, depth and surface normals: original and Teveration 1](images/dense.jpg)

More comparison sheets: `images/t2i_2.jpg` to `images/t2i_4.jpg`.

## Standard benchmarks

<!-- standard-benchmarks:begin -->
GenEval, DPG-Bench, HPSv2.1, NYUv2 and image-to-image structure fidelity are being measured for Teveration and for the
original with `benchmarks/standard.py`. The results appear here when the run ends.
<!-- standard-benchmarks:end -->

## How it was made

1. Dead weight removed (4.3 GB): one of the two decoder files is a bit-identical subset of the other, CLIP's vision tower
   is never used, and only the codebook of the 1.6 GB tokenizer is used.
2. The frozen Qwen3.5-4B backbone (9.3 GB) is replaced by PrismML's ternary version of the same model (0.95 GB), with
   Qwen's own norm gains and linear-attention state tensors put back.
3. Jeveration's LoRA cannot be merged and rounded: its update is 2.5 to 4.8 times larger than the base weights. Each
   matrix instead keeps a separate low-rank path, `W = T + U A`, re-fitted in closed form so that it carries both the LoRA
   and what ternarization removed, weighted by the inputs the matrix sees on calibration prompts. No gradient step. It is
   stored as a standard llama.cpp LoRA adapter.
4. The head and the CLIP text tower are rounded to 4 bits, the vision tower and the decoder to 8 bits. Each choice is
   the lowest precision that component tolerated when rounded on its own.
5. A C++ engine on PrismML's llama.cpp fork runs the result without unpacking it to float weights.

The full analysis and every measurement:
[docs/analysis.md](https://github.com/DmitrofNETDev/Teveration-1/blob/main/docs/analysis.md). The files in detail:
[docs/FORMAT.md](https://github.com/DmitrofNETDev/Teveration-1/blob/main/docs/FORMAT.md).

## Limits

- GPU memory is about 4.7 GB, more than the files: on a GPU the low-rank path is held in half precision, because the
  quantized kernels of the CUDA backend did not give repeatable results on these matrices. On the CPU nothing is unpacked.
- On CUDA, between 1 in 1,000 and 1 in 100 runs differ from a repeat of themselves, at rounding level (correlation
  0.99999 or higher). The CPU path is bit-exact.
- Outputs drift from the original's; dense maps differ by a few percent. Public benchmark scores are under Standard benchmarks.
- AMD, Intel and Apple GPUs are built and self-tested in CI but not measured on hardware.
- No training was done. A distilled successor at about 1.5 GB is planned.
- Inherits Jeveration's limits: 512 px output, English prompts, 13 indoor classes for segmentation.

## License and credit

Model files and figures: CC BY 4.0. Code: Apache 2.0. **Credit is required** when you use, redistribute or build on
this model:

> Teveration 1 by DmitrofNET, https://github.com/DmitrofNETDev/Teveration-1

Teveration 1 is a derivative of [Jeveration](https://huggingface.co/linlinlinlinsdada/Jeveration) (The Jeveration
Authors), [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Alibaba Cloud),
[Ternary Bonsai 2 4B](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf) (created using Bonsai by Prism ML),
[TA-TiTok](https://huggingface.co/turkeyju/tokenizer_tatitok_bl128_vq) (Bytedance) and CLIP ViT-L/14-336 (OpenAI), all
under Apache 2.0. Their notices are in `NOTICE` and `THIRD_PARTY_NOTICES.md`; what was changed is listed in
`LICENSE-WEIGHTS.md`.

```bibtex
@software{teveration1,
  title  = {Teveration 1: a ternary-backbone GGUF build of the Jeveration image model},
  author = {DmitrofNET},
  year   = {2026},
  url    = {https://github.com/DmitrofNETDev/Teveration-1}
}
```
