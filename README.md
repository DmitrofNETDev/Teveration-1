# Teveration 1

**The Jeveration image model in 2.8 GB of GGUF instead of 19 GB, with its own engine.** A ternary-backbone build of
[Jeveration](https://github.com/Carol-lyh/Jeveration) that keeps every feature: text-to-image, image-to-image (edges,
depth, colorization, three styles) and dense prediction (segmentation, depth, surface normals). Built without any
retraining.

- Model: one GGUF file, on [Hugging Face, DmitrofNET/Teveration-1](https://huggingface.co/DmitrofNET/Teveration-1). Start at [Quick start](#quick-start)
- Engine builds for Windows, Linux and macOS: [Releases](https://github.com/DmitrofNETDev/Teveration-1/releases)
- Original model: [linlinlinlinsdada/Jeveration](https://huggingface.co/linlinlinlinsdada/Jeveration), [paper](https://arxiv.org/abs/2611.24738)

![Text-to-image, original next to Teveration 1](benchmarks/results/t2i_1.jpg)

Left of each pair: the original Jeveration (19.1 GB, PyTorch). Right: Teveration 1 balanced (2.79 GB, its own engine),
same prompt, same random state, same sampling draw. These are the first 8 of the 32 benchmark pictures, not a
selection; the rest are in [`benchmarks/results/`](benchmarks/results).

## Quick start

The whole model is **one GGUF file**. There are three sizes; each one does everything (text-to-image, image-to-image,
segmentation, depth, normals). Bigger is slightly closer to the original.

| File | Download | GPU memory in use |
|---|---|---|
| [Teveration-1-small.gguf](https://huggingface.co/DmitrofNET/Teveration-1/resolve/main/Teveration-1-small.gguf?download=true) | 2.59 GB | 3.6 GB |
| [**Teveration-1-balanced.gguf**](https://huggingface.co/DmitrofNET/Teveration-1/resolve/main/Teveration-1-balanced.gguf?download=true) (default) | 2.79 GB | 3.7 GB |
| [Teveration-1-high.gguf](https://huggingface.co/DmitrofNET/Teveration-1/resolve/main/Teveration-1-high.gguf?download=true) | 3.08 GB | 4.0 GB |

**With Python** (the file and the engine for your machine are downloaded on first use; no PyTorch needed):

```bash
pip install git+https://github.com/DmitrofNETDev/Teveration-1
python -m teveration t2i "A lighthouse on a rocky cliff under a stormy sky."     # writes out/t2i_000.png
python -m teveration webui                                                         # a web page for every task: http://127.0.0.1:7860
python -m teveration serve                                                         # keeps the model loaded, see below
```

**Without Python:** take the engine archive for your machine from the
[release](https://github.com/DmitrofNETDev/Teveration-1/releases), download one file from the table, then:

```bash
teveration t2i --model Teveration-1-balanced.gguf --prompt "A lighthouse on a rocky cliff under a stormy sky."
teveration serve --model Teveration-1-balanced.gguf
```

What to expect:

- **Loading.** The file is read straight into GPU memory once, in about 3 seconds. Nothing is unpacked or converted,
  and the weights take the same space on the GPU as on disk. The rest of the GPU memory in the table is working memory.
- **It stays loaded** for as long as the program runs: `serve`, a `Teveration()` object in Python, a ComfyUI session.
  A one-shot command such as `t2i` loads, writes its pictures and frees the GPU again.
- **Speed.** About 0.2 s per 512 px picture on an RTX 4070.
- **No GPU?** Add `--device cpu` (Python) or `--cpu` (executable): about 9 s per picture and 4.2 GB of RAM.
- **Another size?** `--quality small` or `--quality high` with Python; with the executable, give that file to `--model`.
- **A picture server?** `serve` speaks the OpenAI images API on `http://127.0.0.1:8188`, so Open WebUI and similar front
  ends can use it. Ollama and LM Studio cannot run this model: they are text-chat programs.

More ways to run it (diffusers, transformers, ComfyUI, C) are under [Use it](#use-it).

## Numbers

Measured with [`benchmarks/run.py`](benchmarks/run.py) on an RTX 4070, from the released files. Full tables:
[`benchmarks/results/RESULTS.md`](benchmarks/results/RESULTS.md).

| | Jeveration (original) | Teveration 1 small | **balanced** | high |
|---|---|---|---|---|
| Download and disk size | 19.08 GB | 2.59 GB | **2.79 GB** | 3.08 GB |
| GPU memory in use, every feature loaded | 11.4 GB (generator alone) | 3.6 GB | **3.7 GB** | 4.0 GB |
| Text-to-image, CLIP text score (32 pictures) | 0.321 | 0.316 | **0.323** | 0.322 |
| Text-to-image, similarity to the original's picture (worst case) | 1 | 0.961 (0.892) | **0.965 (0.851)** | 0.969 (0.920) |
| Image-to-image, similarity to the original's picture (worst case) | 1 | 0.973 (0.928) | **0.969 (0.934)** | 0.968 (0.943) |
| Segmentation, pixels agreeing with the original | 100% | 96.1% | **96.6%** | 97.1% |
| Depth, difference from the original | 0% | 3.7% | **2.4%** | 2.0% |
| Surface normals, difference from the original | 0° | 8.8° | **7.7°** | 6.5° |
| One 512 px picture, RTX 4070 | | 0.18 s | **0.20 s** | 0.20 s |

Balanced also: load 3 s, image-to-image 0.32 s, dense prediction (three maps) 0.95 s, process RAM 1.0 GB.
Text-to-image only (no vision tower): 2.9 GB of GPU memory. Memory, load and speed are from engine 1.0.1. On the CPU alone
(no GPU, 6 threads): 9 s per picture and 4.2 GB of RAM.

How to read this:

- The pictures match their prompts as well as the original's do (same CLIP text score). They are not the same
  pictures: compositions and colours shift, as the sheet above shows. Similarity is the CLIP image similarity between
  the two models' pictures for the same request.
- This is a fidelity check against the original on a small set (32 + 8 pictures, 4 rooms). The public benchmarks are in
  [Standard benchmarks](#standard-benchmarks).
- The three variants differ only in the precision of one file (the low-rank path). Balanced is the default.
- The weights sit in GPU memory once, packed as they are in the file (2.6 GB for balanced). The rest of the GPU memory
  is working memory: the CUDA context and the buffers of the four networks (see [Limits](#limits)).

### Image-to-image

![Image-to-image: input, original, Teveration 1](benchmarks/results/i2i.jpg)

### Dense prediction

![Segmentation, depth and surface normals](benchmarks/results/dense.jpg)

## Standard benchmarks

<!-- standard-benchmarks:begin -->
Measured on one RTX 4070 with [`benchmarks/standard.py`](benchmarks/standard.py). Teveration and the original
answer every request with the same random state and sampling draw and are scored by the same harness; the paper's
own numbers are shown as a check of the harness.

**Text-to-image** (GenEval: 553 prompts, 4 pictures each; DPG-Bench: 1,065 prompts, 4 pictures each; HPSv2.1: 3,200 prompts)

| | GenEval ↑ | DPG-Bench ↑ | HPSv2.1 ↑ |
|---|---|---|---|
| Jeveration, as published | 0.740 | 78.24 | 28.06 |
| Jeveration (original), this harness | 0.733 | 77.76 | 28.05 |
| Teveration 1 small | 0.706 | 77.08 | 27.68 |
| **Teveration 1 balanced** | 0.715 | 77.71 | 27.91 |
| Teveration 1 high | 0.721 | 77.85 | 27.97 |

**Dense prediction**, the 654 NYUv2 test pictures against ground truth

| | Segmentation mIoU ↑ | Depth abs. error (m) ↓ | Depth δ1 ↑ | Normals mean error (°) ↓ |
|---|---|---|---|---|
| Jeveration, as published | 67.7 | 0.267 | 0.898 | 24.2 |
| Jeveration (original), this harness | 67.6 | 0.267 | 0.898 | 24.2 |
| Teveration 1 small | 65.9 | 0.283 | 0.881 | 25.4 |
| **Teveration 1 balanced** | 66.8 | 0.278 | 0.888 | 25.0 |
| Teveration 1 high | 67.0 | 0.275 | 0.890 | 24.9 |

**Image-to-image**, structure kept from the input, 341 COCO val2017 photos. The paper's own test set is not published, so
its numbers (0.880, 0.802, 0.937) are from other pictures and are not comparable; compare the rows with each other.

| | Edges to image, HED F1 ↑ | Depth to image, δ1 ↑ | Colorize, Canny F1 ↑ |
|---|---|---|---|
| Jeveration (original), this harness | 0.758 | 0.769 | 0.749 |
| Teveration 1 small | 0.743 | 0.751 | 0.741 |
| **Teveration 1 balanced** | 0.746 | 0.764 | 0.745 |
| Teveration 1 high | 0.750 | 0.755 | 0.746 |

What differs from the papers' protocols: the GenEval detector is the Mask2Former Swin-S COCO checkpoint of its authors
(run through transformers) instead of mmdet's retraining of the same network, and the image-to-image set is described above.
Full protocol, per-task scores and request-by-request differences: [STANDARD.md](benchmarks/results/standard/STANDARD.md).

![geneval benchmark pictures, one row per model](benchmarks/results/standard/standard_geneval.jpg)

![hps benchmark pictures, one row per model](benchmarks/results/standard/standard_hps.jpg)

Rows from the top: original, small, balanced, high. Columns are requests spread evenly over the benchmark, not chosen.
<!-- standard-benchmarks:end -->

## Where it runs

| | Status |
|---|---|
| NVIDIA GPUs (CUDA 12), Windows and Linux | measured here on an RTX 4070, every feature |
| CPU only, Windows, Linux, macOS | measured here on Windows; the Linux and macOS builds run the self-test in CI |
| AMD and Intel GPUs (Vulkan), Windows and Linux | built in CI; the Vulkan code path runs the self-test in CI on a software driver. **Not yet run on an AMD card**: reports welcome |
| Apple Silicon (Metal) | self-test passes in CI on a virtual Metal GPU; not yet run on a real Mac |
| Python, `diffusers`, `transformers`, ComfyUI, HTTP (OpenAI images API) | tested here, see [Use it](#use-it) |
| Ollama, LM Studio | **no.** They are text-chat runtimes: they cannot return a picture from any model, and they cannot load the ternary tensor type. Point their front ends, or Open WebUI, at `teveration serve` instead |
| Stock llama.cpp | no: the backbone uses PrismML's ternary tensor type. The engine here is built on PrismML's fork |

## Use it

The model does not run in PyTorch. It runs in the Teveration engine (C++, in [`cpp/`](cpp)), which keeps the weights
packed in memory. Every route below drives the same engine, and each one downloads the model files (2.8 GB) and the
engine build for the machine on first use.

### Python

```bash
pip install git+https://github.com/DmitrofNETDev/Teveration-1
```

The object below keeps the model on the GPU until `tev.close()` or the end of the program.

```python
from teveration import Teveration

tev = Teveration()                    # device="auto" | "cuda" | "vulkan" | "cpu", quality="small" | "balanced" | "high"
images = tev.text_to_image(["An oil painting of sunflowers in a blue ceramic vase."], seed=0)   # uint8 [B, 512, 512, 3]
images = tev.image_to_image(pictures, "colorize", seed=0)     # tasks: hed, depth, colorize, anime, ghibli, watercolor
maps = tev.dense_predict(pictures)                            # {"seg", "depth", "normal"}
```

```bash
python -m teveration t2i "A lighthouse on a rocky cliff under a stormy sky." "Two cats sitting on a green sofa." --seed 0
python -m teveration i2i depth assets/inputs/depth_pancakes.png --caption "A stack of fluffy pancakes with blueberries."
python -m teveration i2i colorize assets/inputs/gray_burger.jpg
python -m teveration dense assets/inputs/room_1.png
```

<img src="assets/sample_lighthouse.png" width="256"> <img src="assets/sample_cats.png" width="256">

Only NumPy and Pillow are needed. No PyTorch.

### diffusers

```python
from diffusers import DiffusionPipeline

pipe = DiffusionPipeline.from_pretrained("DmitrofNET/Teveration-1", custom_pipeline="DmitrofNET/Teveration-1", trust_remote_code=True)
image = pipe("A lighthouse on a rocky cliff under a stormy sky.", seed=0).images[0]
image = pipe(image=photo, task="ghibli").images[0]
```

### transformers

```python
from transformers import AutoModel

model = AutoModel.from_pretrained("DmitrofNET/Teveration-1", trust_remote_code=True)
images = model.text_to_image(["A lighthouse on a rocky cliff under a stormy sky."], seed=0)
```

Both wrappers hold no PyTorch weights; they pass arrays to the engine.

### ComfyUI

Four nodes (loader, text to image, image to image, dense prediction). Install and example workflow:
[`comfyui/`](comfyui).

### Command line and server, without Python

Download the engine archive for your machine from the
[release](https://github.com/DmitrofNETDev/Teveration-1/releases) and one model file from
[Hugging Face](https://huggingface.co/DmitrofNET/Teveration-1): `Teveration-1-small.gguf` (2.59 GB),
`Teveration-1-balanced.gguf` (2.79 GB) or `Teveration-1-high.gguf` (3.08 GB). GitHub limits release files to 2 GiB, so the
model files are on Hugging Face only.

```bash
teveration t2i --model Teveration-1-balanced.gguf --prompt "A lighthouse on a rocky cliff under a stormy sky." --seed 0
teveration i2i --model Teveration-1-balanced.gguf --task ghibli --source photo.jpg
teveration dense --model Teveration-1-balanced.gguf --image room.png
teveration serve --model Teveration-1-balanced.gguf --port 8188
```

Engine 1.0.1 reads the file in place: every loader takes its own part of the one file and puts it on the GPU, nothing is
unpacked or copied. The 1.0.0 archives cannot do that; with them the Python package writes the file's four parts to its
cache first (`~/.cache/teveration/parts`).

`teveration serve` speaks the OpenAI images API (`POST /v1/images/generations`, `/v1/images/edits`) and the
AUTOMATIC1111 `txt2img` call, so Open WebUI and other front ends can use it as their image backend.
`--model` also takes a folder that holds the files; there `--quality small|balanced|high` picks one. `--cpu` keeps it off the GPU.

### From C or any other language

`libteveration` has a plain C interface, [`cpp/teveration.h`](cpp/teveration.h): load, text to image, image to
image, dense prediction.

## What is inside

The model is one GGUF file per quality: `Teveration-1-small.gguf`, `Teveration-1-balanced.gguf`, `Teveration-1-high.gguf`.
Each holds four parts, which `build/gguf_single.py` packs and the engine reads in place ([docs/FORMAT.md](docs/FORMAT.md)):

| Part | Size | Content |
|---|---|---|
| `Teveration-1-backbone-PTQ1_0.gguf` | 0.95 GB | the language model: 200 ternary matrices and the ternary token embedding (PrismML's Ternary Bonsai 2 4B, 1.75 bits per weight), with Qwen3.5-4B's own small full-precision tensors |
| `Teveration-1-adapter-Q6_mix.gguf` | 0.75 GB | a rank-512 low-rank path for each of the 200 matrices, re-fitted to the ternary base. Also as `Q4_0` (0.55 GB, small) and `Q8_0` (1.04 GB, high) |
| `Teveration-1-image-Q4_0.gguf` | 0.72 GB | image head, dense heads, 512-px decoder, CLIP text tower, codebook |
| `Teveration-1-mmproj-Q8_0.gguf` | 0.37 GB | Qwen's vision tower; only image-to-image and dense prediction need it |

How it was made, in order of how much each step saves:

1. **Dead weight removed (4.3 GB).** One of the two decoder files is a bit-identical subset of the other, CLIP's vision
   tower is never used, and only the codebook of the 1.6 GB tokenizer is used.
2. **Ternary backbone (9.3 GB to 0.95 GB).** The frozen Qwen3.5-4B is replaced by PrismML's ternary version of the same
   model.
3. **Adapters re-fitted, not reused (2.0 GB to 0.75 GB).** Jeveration's LoRA was trained against the original weights,
   and its update is 2.5 to 4.8 times larger than the base weight itself, so merging and rounding destroys the model. Instead
   each matrix keeps a separate low-rank path `W = T + U A` that is re-fitted in closed form to carry both the LoRA and what
   ternarization removed, weighted by the inputs the matrix really sees ([`build/refit.py`](build/refit.py)). No
   gradient step is taken.
4. **Everything else rounded as far as it tolerates**, measured component by component: head and CLIP text tower to
   4 bits, vision tower and decoder to 8 bits.
5. **An engine that keeps it packed.** The original stack unpacks to 19 GB of float weights in PyTorch. The engine
   computes on the ternary and 4-bit weights directly.

The full analysis with every measurement is in [`docs/analysis.md`](docs/analysis.md), the files in
[`docs/FORMAT.md`](docs/FORMAT.md).

## Repository

| Path | |
|---|---|
| [`cpp/`](cpp) | the engine: backbone on llama.cpp (PrismML fork), image head, decoder, CLIP text tower and dense heads as ggml graphs, command line, HTTP server, C interface |
| [`teveration/`](teveration) | the Python binding and command line, the `diffusers` pipeline and the `transformers` model class |
| [`comfyui/`](comfyui) | the ComfyUI nodes and an example workflow |
| [`build/`](build) | rebuild every file from the public sources: download, re-fit, GGUF export, Hugging Face layout |
| [`benchmarks/`](benchmarks) | `run.py`, `system.py` and their results: tables, metrics, comparison sheets |
| [`tests/`](tests) | export tests, engine tests for every feature, the integration run (command line, server, Python, diffusers, transformers) and the ComfyUI run |
| [`research/`](research), [`docs/`](docs) | the scripts the analysis was done with; analysis, file format, roadmap |
| [`third_party/Jeveration`](third_party/Jeveration) | the original inference code, unmodified; the benchmark runs the original with it |

### Build the engine

```bash
git clone https://github.com/PrismML-Eng/llama.cpp
git -C llama.cpp checkout 43f31f400c66dd44ce52a044119db77c271fed06
cmake -S cpp -B build -DLLAMA_DIR=$PWD/llama.cpp -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON     # or -DGGML_VULKAN=ON, -DGGML_METAL=ON, or nothing for CPU
cmake --build build --target teveration teveration_shared
build/teveration selftest --model models --expect tests/selftest_codes.txt
```

CMake applies the changes in [`cpp/patches`](cpp/patches) to the llama.cpp checkout. CI
([`engine.yml`](.github/workflows/engine.yml)) builds all seven variants and attaches them to each release.

### Rebuild the model

```bash
python build/fastdl.py build/sources.txt --conns 16          # about 18 GB of public models into sources/
git clone https://github.com/Carol-lyh/Jeveration sources/src/Jeveration
python build/refit.py --sources sources                      # the re-fit bases, original model on the GPU
python build/gguf_export.py backbone --sources sources --out gguf
python build/gguf_export.py adapter  --sources sources --out gguf --type Q4_0 --a-type Q8_0 --tag Q6_mix
python build/gguf_export.py image    --sources sources --out gguf
```

### Test and benchmark

```bash
pip install -e .[dev]
TEVERATION_MODEL=gguf TEVERATION_LIB=build/libteveration.so pytest          # 15 tests; the engine ones skip without the files
python tests/integrations_run.py --hf-repo hf_repo --exe build/teveration
python benchmarks/run.py --sources sources --model gguf                     # needs the original models too
```

## Limits

- **GPU memory is the file plus about 1.1 GB of working memory.** The weights are in GPU memory once, packed as in the
  file; 0.13 GB of it (the token embedding) stays in the mapped file on the host. On top come the CUDA context and the
  compute buffers of the backbone, the vision tower, the head and the decoder: 3.7 GB in all for balanced with every
  feature, 2.9 GB for text-to-image alone. The process keeps about 1 GB of RAM (the CUDA runtime and the tokenizer).
- **Repeat runs on CUDA are not always bit-identical.** A repeated request is: 0 of 200 runs differed in each
  variant. When requests of different lengths alternate, 3 of 1,797 runs differed, at rounding level (correlation
  0.99999). Quantized weights take the dequantize + cuBLAS route on CUDA, because the fork's faster kernels for them
  gave different results in 29 to 61 of 100 repeats; that costs about 0.02 s per picture. The CPU path is bit-exact on 1, 4 and all threads. Numbers: [`benchmarks/results/RESULTS.md`](benchmarks/results/RESULTS.md).
- **The benchmark scores were measured with engine 1.0.0.** Engine 1.0.1 runs the same model on a different route
  through the GPU kernels, so its pictures for a given seed are not the 1.0.0 pictures. The scores were not all measured
  again; NYUv2 was, for balanced: mIoU 66.76 (66.78 before), depth δ1 0.8876 (0.8875).
- **Not the same pictures as the original.** Quality holds on the small benchmark, but outputs drift, and dense maps
  differ by a few percent. Public benchmark scores: [Standard benchmarks](#standard-benchmarks).
- **AMD, Intel and Apple GPUs are built but not measured on hardware.** See [Where it runs](#where-it-runs).
- **No training was done.** This is the best build that needs none. The trained successor is planned at about 1.5 GB
  ([`docs/roadmap.md`](docs/roadmap.md)).
- Inherits the limits of Jeveration itself: 512 px output, English prompts, 13 indoor classes for segmentation.

## License and credit

- Code: [Apache 2.0](LICENSE). Model files, figures and documentation: [CC BY 4.0](LICENSE-WEIGHTS.md).
- **Credit is required** when you use, redistribute or build on Teveration 1:
  `Teveration 1 by DmitrofNET, https://github.com/DmitrofNETDev/Teveration-1`. Keep [`NOTICE`](NOTICE) with every copy.
  For papers see [`CITATION.cff`](CITATION.cff).
- Built on [Jeveration](https://github.com/Carol-lyh/Jeveration) (The Jeveration Authors),
  [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Alibaba Cloud),
  [Ternary Bonsai 2 4B](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf) (created using Bonsai by Prism ML),
  [TA-TiTok](https://github.com/bytedance/1d-tokenizer) (Bytedance) and CLIP (OpenAI), all Apache 2.0, and on
  [llama.cpp](https://github.com/PrismML-Eng/llama.cpp) (MIT). Details: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
