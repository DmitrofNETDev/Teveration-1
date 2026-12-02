# Teveration 1

**Jeveration in 2.6 GB instead of 19 GB.** A ternary-backbone build of the
[Jeveration](https://github.com/Carol-lyh/Jeveration) image model that keeps every feature: text-to-image, image-to-image
(edges, depth, colorization, three styles) and dense prediction (segmentation, depth, surface normals). Built without
any retraining.

- Model files: [Hugging Face](https://huggingface.co/DmitrofNET/Teveration-1) (and the [`weights` branch](https://github.com/DmitrofNETDev/Teveration-1/tree/weights) of this repository, via Git LFS)
- Original model: [linlinlinlinsdada/Jeveration](https://huggingface.co/linlinlinlinsdada/Jeveration), [paper](https://arxiv.org/abs/2611.24738)

![Text-to-image, original next to Teveration 1](benchmarks/results/t2i_1.jpg)

Left of each pair: the original Jeveration (19.1 GB). Right: Teveration 1 (2.64 GB), same prompt, same random state, same
sampling draw. These are the first 8 of the 32 benchmark pictures, not a selection; the rest are in
[`benchmarks/results/`](benchmarks/results).

## Numbers

Measured with [`benchmarks/run.py`](benchmarks/run.py) on an RTX 4070, from the released files. Full tables:
[`benchmarks/results/RESULTS.md`](benchmarks/results/RESULTS.md).

| | Jeveration (original) | Teveration 1 |
|---|---|---|
| Download and disk size | 19.08 GB | **2.64 GB** (7.2x smaller) |
| Text-to-image, CLIP text score (32 pictures) | 0.321 | 0.322 |
| Text-to-image, similarity to the original's picture (worst case) | 1 | 0.964 (0.888) |
| Image-to-image, similarity to the original's picture (worst case) | 1 | 0.973 (0.945) |
| Segmentation, pixels agreeing with the original | 100% | 95.0% |
| Depth, difference from the original | 0% | 3.6% |
| Surface normals, difference from the original | 0° | 11.2° |
| Decoders alone (original codes, Teveration decoders), PSNR | | 41.3 dB text-to-image, 45.5 dB image-to-image |
| Load time | 54 s | 11 s |
| Seconds per forward pass, peak GPU memory | 0.51 s, 11.4 GB | 0.46 s, 11.2 GB |

How to read this:

- The pictures match their prompts as well as the original's do (same CLIP text score). They are not the same pictures:
  compositions and colours shift, as the sheet above shows. Similarity is the CLIP image similarity between the two
  models' pictures for the same request.
- This is a fidelity check against the original on a small set (32 + 8 pictures, 4 rooms). GenEval, DPG-Bench, HPS and
  NYUv2 ground-truth scores have not been run.
- The saving is in download and disk size. At run time the weights are unpacked into the same dense network the original
  uses, so speed and GPU memory are the original's. See [Limits](#limits).

### Image-to-image

![Image-to-image: input, original, Teveration 1](benchmarks/results/i2i.jpg)

### Dense prediction

![Segmentation, depth and surface normals](benchmarks/results/dense.jpg)

## Install and run

Needs Python 3.10+, a CUDA GPU with 12 GB, and about 3 GB of disk.

```bash
git clone https://github.com/DmitrofNETDev/Teveration-1
cd Teveration-1
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -e .
python -m teveration download        # fetches the five packs (2.6 GB) into model/ and verifies them
```

```bash
python -m teveration t2i "A lighthouse on a rocky cliff under a stormy sky." "Two cats sitting on a green sofa." --seed 0
python -m teveration i2i depth assets/inputs/depth_pancakes.png --caption "A stack of fluffy pancakes with blueberries."
python -m teveration i2i colorize assets/inputs/gray_burger.jpg
python -m teveration i2i ghibli assets/inputs/photo_pine.jpg
python -m teveration dense assets/inputs/room_1.png
```

<img src="assets/sample_lighthouse.png" width="256"> <img src="assets/sample_cats.png" width="256">

The two commands on the first line, seed 0, straight from the released files.

```python
from teveration import Teveration

tev = Teveration("model")
images = tev.text_to_image(["An oil painting of sunflowers in a blue ceramic vase."], seed=0)   # uint8 [B, 512, 512, 3]
images = tev.image_to_image(sources, "colorize", seed=0)      # tasks: hed, depth, colorize, anime, ghibli, watercolor
maps = tev.dense_predict(pictures)                            # {"seg", "depth", "normal"}
```

On a card below 15 GB the generator and the decoders are held one at a time, so pass all prompts of a job in one call:
the codes for all of them are made first, then all are decoded.

## What is inside

| File | Size | Content | Bits per weight |
|---|---|---|---|
| `backbone.safetensors` | 0.92 GB | 200 ternary matrices and the ternary token embedding of the language model (4.2 billion weights), from PrismML's Ternary Bonsai 2 4B, plus Qwen's small full-precision tensors | 1.73 |
| `adapter.safetensors` | 0.50 GB | a rank-512 low-rank path for each of the 200 matrices, re-fitted to the ternary base | 4.12 |
| `head.safetensors` | 0.43 GB | image head, decision-token inputs, dense heads | 4.13 and 16 |
| `vision.safetensors` | 0.37 GB | Qwen's vision tower | 8.12 |
| `codec.safetensors` | 0.40 GB | 512-px decoder, CLIP text tower, codebook | 8.12 and 4.13 |
| `qwen/`, `tatitok/` | 0.02 GB | tokenizer and configuration files | |

How it was made, in order of how much each step saves:

1. **Dead weight removed (4.3 GB).** One of the two decoder files is a bit-identical subset of the other, CLIP's vision
   tower is deleted at load, and only the codebook of the 1.6 GB tokenizer is used.
2. **Ternary backbone (9.3 GB to 0.9 GB).** The frozen Qwen3.5-4B is replaced by PrismML's ternary version of the same
   model, repacked from 2 to 1.6 bits per weight.
3. **Adapters re-fitted, not reused (2.0 GB to 0.5 GB).** Jeveration's LoRA was trained against the original weights,
   and its update is 2.5 to 4.8 times larger than the base weight itself, so merging and rounding destroys the model. Instead
   each matrix keeps a separate low-rank path `W = T + U A` that is re-fitted in closed form to carry both the LoRA and what
   ternarization removed, weighted by the inputs the matrix really sees ([`build/refit.py`](build/refit.py)). No
   gradient step is taken.
4. **Everything else rounded as far as it tolerates**, measured component by component: head and CLIP text tower to
   4 bits in a Hadamard-rotated basis, vision tower and decoder to 8 bits.

The full analysis with every measurement is in [`docs/analysis.md`](docs/analysis.md), the file format in
[`docs/FORMAT.md`](docs/FORMAT.md).

## Repository

| Path | |
|---|---|
| [`teveration/`](teveration) | the package: `codec.py` (pack format), `runtime.py` (loader and the three tasks), `evalkit.py` (evaluation harness), command line; the original Jeveration inference code is vendored unmodified in `third_party/` |
| [`build/`](build) | rebuild the model from the public sources: `fastdl.py` + `sources.txt` (download), `refit.py` (re-fit bases), `build.py` (packs) |
| [`benchmarks/`](benchmarks) | `run.py` and its results: tables, metrics, comparison sheets |
| [`tests/`](tests) | pack-format tests (CPU) and end-to-end tests of every feature (GPU) |
| [`research/`](research) | the scripts the analysis was done with |
| [`docs/`](docs) | analysis, file format, roadmap, earlier comparison sheets |
| [`model/`](model) | tokenizer, configuration and manifest; the five packs are downloaded here |

### Rebuild it yourself

```bash
python build/fastdl.py build/sources.txt --conns 16          # about 17 GB of public models into sources/
git clone https://github.com/Carol-lyh/Jeveration sources/src/Jeveration
python build/refit.py --sources sources                      # the re-fit bases, original model on the GPU
python build/build.py --sources sources --out model          # about 2 minutes
python -m teveration verify
```

### Test and benchmark

```bash
pip install -e .[dev]
pytest                                                       # 20 tests; the GPU ones skip without the model or a GPU
python benchmarks/run.py --sources sources --model model     # needs the original models too
```

## Limits

- **Run-time memory is not reduced.** The packs are unpacked to dense bfloat16 weights; the generator needs about 10 GB
  of GPU memory, like the original with its LoRA merged. A run time that keeps the ternary and low-rank structure in
  memory is the next step.
- **Not the same pictures as the original.** Quality holds on the small benchmark, but outputs drift (worst text-to-image
  similarity 0.888), and dense maps differ by a few percent. No public benchmark has been run yet.
- **No training was done.** This is the best build that needs none. The trained successor, with distilled adapters and a
  ternary head, is planned at about 1.5 GB ([`docs/roadmap.md`](docs/roadmap.md)).
- Inherits the limits of Jeveration itself: 512 px output, English prompts, 13 indoor classes for segmentation.

## License and credit

- Code: [Apache 2.0](LICENSE). Model files, figures and documentation: [CC BY 4.0](LICENSE-WEIGHTS.md).
- **Credit is required** when you use, redistribute or build on Teveration 1:
  `Teveration 1 by DmitrofNET, https://github.com/DmitrofNETDev/Teveration-1`. Keep [`NOTICE`](NOTICE) with every copy.
  For papers see [`CITATION.cff`](CITATION.cff).
- Built on [Jeveration](https://github.com/Carol-lyh/Jeveration) (The Jeveration Authors),
  [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Alibaba Cloud),
  [Ternary Bonsai 2 4B](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-mlx-2bit) (created using Bonsai by Prism ML),
  [TA-TiTok](https://github.com/bytedance/1d-tokenizer) (Bytedance) and CLIP (OpenAI), all Apache 2.0. Details:
  [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
