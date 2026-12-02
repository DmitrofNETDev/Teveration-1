# Roadmap: from Teveration 1 (2.8 GB, no training) to about 1.5 GB with training

Teveration 1 is the build that needs no training. This is the plan for the trained successor; none of its training stages has been run. The analysis and measurements behind it are in [analysis.md](analysis.md).

## Target

| Build | Size | Against the official 19.13 GB |
|---|---|---|
| Lossless repack (stage 1, no training) | 11.97 GB | 1.6x smaller |
| Everything ternary, every feature | about 1.45 GB | 13x smaller |
| Expected outcome: decoder and vision tower end at 4 bits, adapters at rank 384 | about 1.7 GB | 11x smaller |
| Every fallback needed | about 2.1 GB | 9x smaller |
| Text-to-image only, everything ternary | about 1.35 GB | 14x smaller |

The smallest complete build that exists today is 4.43 GB (4-bit, no retraining).

"Expected" is my honest reading of the probes: the backbone, image head and CLIP text tower should reach ternary; the decoder and the vision tower collapsed when simply rounded to ternary and may only reach 4 bits even with training.

## Design

Keep the model in the shape it was trained in: a base matrix plus a separate low-rank path, `y = W·x + B·(A·x)`.

- `W` is PrismML's existing ternary Qwen3.5-4B, used as published and frozen. It is the one component that already exists in ternary form and it is 70% of the model. Measured: with it, every feature still produces intact pictures and maps before any training.
- The norms and linear-attention state-path tensors stay Qwen's originals in full precision (about 5M parameters, 10 MB). Measured: Bonsai's retrained versions are worse under Jeveration's LoRA.
- `B` and `A` (the LoRA) are re-fitted to the ternary base, first in closed form, then by distillation from the original model, then quantized. Rank is allocated by sensitivity: more for the first four layers and the linear-attention projections, where the base swap costs most.
- The token embedding gets a small low-rank correction (about 16 MB), because the ternary embedding costs quality on its own.
- The image head, decoder, CLIP text tower and vision tower are quantized here with the quantizer in the training loop, each distilled from its own full-precision original.

Merging the LoRA into the base and rounding the result is ruled out by measurement: at ternary it destroys every feature, because the LoRA update is several times larger than the base weight.

Why distillation is enough without the authors' training pipeline: Jeveration is a one-step generator, so for a fixed input and a fixed random state the teacher's output is deterministic (128 code distributions, or the dense maps). The student is trained to reproduce it. The phase-1 model, the auxiliary model and the training images are not needed.

## Per-component plan

| Component | Now (fp16) | Method | Target | Evidence from the probes | Fallback |
|---|---|---|---|---|---|
| Backbone matrices and embedding, 4.12B | 8.41 GB | Use `Ternary-Bonsai-2-4B` (PTQ1_0 packing) as is | 950 MB | pictures intact on every feature untrained | own 3-bit base, 1.6 GB |
| Qwen norms and state-path tensors, 5M | 10 MB | keep, fp16 | 10 MB | better than Bonsai's | |
| LoRA, 487.6M at rank 256 | 975 MB | closed-form re-fit, distillation, then ternary factors trained with the quantizer in the loop | 107 MB (rank 256) to 213 MB (rank 512) | re-fit alone closes most of the gap; factors survive 4 bits untrained but not ternary | 4-bit factors, 244 MB |
| Embedding correction | new | low rank, 8-bit | 16 MB | ternary embedding alone costs 0.21 code KL | |
| Image head blocks, 402.7M | 805 MB | ternary, trained with the quantizer in the loop | 88 MB | coherent pictures even rounded untrained | 4-bit, 201 MB |
| adaLN projections and time/condition MLPs, 67.7M | 136 MB | exact table over the 129 possible values of `t`, stored low rank | 1 to 2 MB | table has rank 1 to 2 | full table, 27 MB |
| Final classifiers and head input, 22M | 44 MB | 8-bit | 22 MB | | |
| Decoder transformer, 302M | 604 MB | ternary training against the full-precision decoder's pixels | 66 MB | collapses rounded to ternary; 28.7 dB at 4 bits untrained | 4-bit with training, 151 MB |
| Decoder small tensors and source branch, 10.9M | 22 MB | fp16 and 8-bit | 14 MB | | |
| CLIP text tower and token embedding, 123M | 246 MB | ternary, trained on text only | 28 MB | mostly intact rounded untrained | 4-bit, 62 MB |
| Vision tower, 333M (image-to-image and dense only) | 666 MB | ternary training on features, then on the image tasks | 80 MB | collapses rounded to ternary; fine at 4 bits, near lossless at 8 | 4-bit 167 MB, 8-bit 333 MB |
| Dense heads and queries, 20M | 40 MB | 8-bit | 20 MB | | |
| Codebook, tokenizers | 15 MB | as is | 15 MB | | |
| Duplicate decoder, CLIP vision tower, TA-TiTok encoder/decoder, MTP head | 4.3 GB in the download | drop | 0 | bit-identical or never loaded | |

## Quality gates

Jeveration is an image model, so the gates are on its outputs: the pictures and the maps. Every build is run through the complete pipeline on the same prompts, sources and random draws as the full-precision reference, for every feature.

| Feature | What is measured | Gate |
|---|---|---|
| Text-to-image | GenEval (553 prompts x 4), HPSv2.1 (3,200 prompts), DPG-Bench (1,064 prompts): the paper's three benchmarks, run on the reference and on the build in the same harness | within 0.02 GenEval, 0.3 HPS, 1.0 DPG of the reference |
| Text-to-image | Same-seed pictures against the reference pictures: CLIP image similarity, and a side-by-side grid of 64 prompts that I look at | similarity 0.97 or higher on average, no prompt below 0.90, no artifact class the reference does not have |
| Edges to image, depth to image | Structure fidelity as in the paper (HED edge F1, depth accuracy after alignment) on held-out inputs | within 0.02 of the reference |
| Colorization | Canny edge F1 against the grey input, plus colour plausibility on the grid | within 0.02 of the reference |
| Anime, Ghibli, watercolor | Style PSNR against the reference outputs, plus the grid | within 0.5 dB of the reference's own seed-to-seed spread |
| Segmentation, depth, normals | NYUv2 test set (654 images): mIoU, mean depth error, mean normal angle against ground truth | within 1 point, 0.01 m, 1 degree of the reference |
| Decoder alone | PSNR and LPIPS against the full-precision decoder on identical codes | 35 dB or higher |
| Speed and memory | Time per image and peak VRAM on the RTX 4070 | reported, not gated |

The untrained ternary backbone already scores 0.96 to 0.97 on the similarity measure with intact pictures, so the similarity gate is set above that. Code-level numbers (KL between code distributions, top-1 agreement) are used only as the training signal and as a fast check between runs. They do not decide whether a build passes.

A component that misses its gate at ternary moves to its fallback; the others stay ternary.

## Stages

| # | Stage | Where | Estimate |
|---|---|---|---|
| 0 | Reference and evaluation harness for every feature: the picture and map gates above, automated. Fixed evaluation sets: 64 text-to-image prompts, held-out edge/depth/grey/photo inputs for the six image-to-image tasks, the 654 NYUv2 test images. GenEval, HPS and DPG as Kaggle GPU jobs. The reference's own scores are measured first, so every later number has its bar. | RTX 4070, Kaggle | 1 to 2 days |
| 1 | Lossless repack: single container, fp16, duplicates and unused towers dropped, `t` table. Must reproduce the reference exactly. Also serves as the teacher. | RTX 4070 | half a day |
| 2 | Teacher data: 150k (prompt, seed) pairs through the teacher, storing the top-64 logits per code position (about 5 GB) and the decision tokens' hidden states for a 40k subset (about 26 GB). Prompts are the captions of the two sets the authors trained on. Those sets are 423 GB and 882 GB with the images, far too much for this connection, so Kaggle CPU jobs stream them and send back only the caption text (a few hundred MB). Image-to-image sources (edge maps, depth maps, grey pictures, photos to restyle) are made from the teacher's own pictures plus a few thousand real photos; dense uses the NYUv2 training split (3 GB). | Kaggle CPU for captions, RTX 4070 for the teacher | 1 to 2 days |
| 3a | Adapter warm start in closed form (already prototyped: 33 minutes for all 200 modules), now on all three task families and with rank chosen per module by sensitivity. | RTX 4070 | half a day |
| 3b | Adapter and embedding-correction distillation end to end on the frozen ternary base, on all three task families at once (about 60% text-to-image, 25% image-to-image, 15% dense), so no feature is tuned at the cost of another: KL on the code distributions, the teacher's dense maps, and hidden-state matching. Picture and map gates are run on a checkpoint every few thousand steps. | RTX 4070 | 2 to 4 days |
| 3c | Adapter factors to ternary with the quantizer in the loop (progressive, learnable group scales); 4-bit if the gates say so | RTX 4070 | 1 day |
| 4 | Image head to ternary, trained on cached backbone outputs | RTX 4070 | 1 day |
| 5 | Decoder and CLIP text tower. Independent of stages 3 and 4, so it runs in parallel. Ternary first; 4-bit decoder if PSNR stays under 35 dB. | Kaggle T4 x2 | 2 to 3 days |
| 6 | Vision tower, then a joint pass on the image-to-image and dense tasks. Ternary first; 4-bit if the dense gates fail. | Kaggle T4 x2 | 1 to 2 days |
| 7 | Joint polish with every quantized part in place, low learning rate, then the full gate run on every feature | RTX 4070, Kaggle for the benchmarks | 1 day |
| 8 | Packaging and runtime: one file, PyTorch runtime that keeps weights packed on the GPU (about 2 GB VRAM) or unpacks once for speed; optional llama.cpp backend that loads the unmodified Bonsai GGUF | RTX 4070 | 2 days |

About two and a half weeks of wall-clock time, with the 4070 busy most nights. The TPU is not used: the linear-attention layers and the ternary training path are PyTorch/CUDA code, and porting them is more work than it saves.

## Optional, after the gates pass

- Prune the token embedding to the tokens English prompts can produce: about 100 MB less, some risk for unusual words.
- Rebuild on `Ternary-Bonsai-2-2B` (0.43 GB) by distilling the whole generator into the smaller backbone: total about 0.9 GB. This is a real quality trade, not a free saving.

## Risks

| Risk | What I do about it |
|---|---|
| The adapters cannot close the remaining gap on the ternary base | The untrained swap already gives intact pictures on every feature and the closed-form re-fit closes most of the code-level gap, so the starting point is good. If training stalls: more rank where it matters, then an own 3-bit base with the LoRA kept separate (about 2.1 GB total). |
| Surface normals, the most sensitive output, stay off | They get their own weight in the distillation loss; dense prediction has its own gate, so it cannot be traded away silently |
| Ternary LoRA factors lose too much | 4-bit factors: measured usable even without training |
| Ternary decoder shows artifacts | 4-bit decoder: 28.7 dB untrained, plus 85 MB |
| Ternary vision tower hurts image-to-image or dense | 4-bit (plus 87 MB) or 8-bit (near lossless untrained, plus 253 MB) |
| 12 GB VRAM during adapter training | Base kept packed on the GPU (about 1 GB), gradient checkpointing, a one-state optimizer, half the layers per step if needed |
| Training speed with the pure-PyTorch linear-attention kernel | Triton for Windows is installed and the fast kernels import; untested in a forward pass so far. If they misbehave I write a triangular-solve version of the kernel. |

