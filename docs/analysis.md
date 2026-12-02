# Jeveration: full analysis behind Teveration 1 (2026-12-02)

Everything here was measured on the downloaded files unless marked as an estimate. The plan that follows from it is in [roadmap.md](roadmap.md); Teveration 1 is the no-training build of section 5.

## 1. What Jeveration is

One forward pass of a vision-language model returns a whole 512 x 512 image, or a segmentation, depth and normal map.

| Stage | What runs | Parameters |
|---|---|---|
| Prompt in | Qwen3.5-4B tokenizer and token embedding (248,320 x 2560) | 636M |
| Backbone | Qwen3.5-4B language model, 32 layers (24 Gated DeltaNet linear-attention, 8 full-attention), hidden 2560, MLP 9216. Frozen. | 3.48B + embedding |
| Adapters | Rank-256 LoRA on every linear of every layer (200 modules) | 487.6M |
| Decision tokens | 128 tokens appended to the prompt, initialised from one shared random state (60% masked, the rest random codes, plus noise). They attend to each other in both directions in the 8 full-attention layers. | 0.5M |
| Image head | 8-block bidirectional transformer, width 2048, conditioned on the masked share `t`; two classifier branches summed | 478.4M |
| Codes | 128 codes from an 8192-entry TA-TiTok codebook, all sampled at once | 0.5M (codebook) |
| Decoder | TA-TiTok text-aware decoder (ViT-L, 24 layers, 1230 tokens), fine-tuned to 512 px; reads CLIP text tokens | 305.2M |
| Decoder text | CLIP ViT-L/14-336 text tower | 123.7M |
| Image input | Qwen3.5 vision tower, 24 blocks | 333.5M |
| Source branch | 4 gated injections of the source image into the decoder | 7.7M |
| Dense heads | 432 spatial queries, three small MLP heads | 20.0M |

Which parts each feature uses, which is also what its quality depends on:

| Feature | Backbone + LoRA | Image head | Decoder + CLIP text | Vision tower | Source branch | Dense heads |
|---|---|---|---|---|---|---|
| Text-to-image | yes | yes | yes | | | |
| Edges to image, depth to image, colorization, anime / Ghibli / watercolor | yes | yes | yes | yes | yes | |
| Segmentation, depth, surface normals | yes | | | yes | | yes |

Training (paper, not released): phase 1 masked-code prediction, 92k steps at batch 256; phase 2 distribution matching against the frozen phase-1 model plus a confidence-guided correction, 6.7k steps at batch 64. Four days on 4x RTX PRO 6000. Only inference code is public.

Versions: one weights revision on Hugging Face (`linlinlinlinsdada/Jeveration`); arXiv v1 (18 Nov) and v2 (20 Nov), where v2 only adds the project and code links.

## 2. Where the storage goes

To run every feature with the official code you download 19.13 GB:

| File | Size | What is actually used |
|---|---|---|
| Qwen3.5-4B (two shards, bf16) | 9.34 GB | Language model 8.41 GB and vision tower 0.67 GB. The 0.27 GB MTP draft head is never loaded. |
| `jeveration.pt` (fp32) | 4.01 GB | All of it: 1,001.8M parameters. LoRA 487.6M, image head 478.4M, dense heads and queries 20.0M, time/condition MLPs 15.3M. |
| `source_decoder512.pt` (fp32) | 1.25 GB | All of it (312.9M). |
| `decoder512.pt` (fp32) | 1.22 GB | Nothing new: its 305 tensors are bit-identical to the same tensors in `source_decoder512.pt`. |
| CLIP ViT-L/14-336 (`open_clip_model.safetensors`, fp32) | 1.71 GB | Only the text side, 123.7M of 427.9M parameters. The 304.3M vision tower is deleted right after loading. |
| TA-TiTok VQ-128 (`model.safetensors`, fp32) | 1.56 GB | Only the codebook, 0.52M of 391M values. |

So 4.3 GB of the download is dead weight (duplicate decoder 1.22, CLIP vision tower 1.22, TA-TiTok encoder and decoder 1.56, MTP head 0.27), and another 2.9 GB is fp32 where fp16 would do. Removing both without touching quality gives 11.97 GB.

Of what remains, the backbone language model is 70% (8.41 GB), the LoRA 8%, the image head 8%, the vision tower 6%, the decoder 5%.

Three structural facts matter for compression:

1. **The LoRA is not a small correction.** Its update `B·A` has 2.5 to 4.8 times the Frobenius norm of the base weight it is added to (0.8 to 7.3 across all module types). It is also genuinely high rank: keeping rank 64 / 128 / 192 retains 71% / 92% / 98% of its energy on average, and the MLP adapters need the most. Merged weights are therefore a low-rank spike on top of a dense bulk, which is the worst case for low-bit rounding: the quantization step is set by the spike and the bulk drowns in the noise.
2. **The masked share `t` can only take 129 values** (it is the mean of 128 masked flags). The two time MLPs, the condition MLP and all nine adaLN projections of the head, 67.7M parameters together, are functions of `t` alone. Measured: the table of all adaLN outputs over the 129 values has rank 1 to 2, so it stores in about a megabyte with no loss.
3. **The trits of a ternary pack cannot be squeezed further.** In PrismML's pack the three values are used almost equally (entropy 1.584 bit of a possible 1.585), so about 1.71 bit per weight is the floor for that format.

## 3. Smaller versions that already exist

All five community builds are post-training quantizations of the LoRA-merged model. None is ternary and none was retrained.

| Build | Size | What it is | Quality reported by its author |
|---|---|---|---|
| NidAll/Jeveration-ComfyUI `int8_convrot` | 6.09 GB, every feature | int8 with a rotation, vision tower left in bf16 because int8 there hurt the image-conditioned tasks | Text-to-image code KL 0.0056 against fp32 |
| messerschmit666/Jeveration_ComfyUI | 6.70 GB, text-to-image only | int8 backbone, rest bf16 | not measured |
| linoyts/Jeveration-int8-ONNX | 6.26 GB, text-to-image only | int8 backbone, fp16 rest, for WebGPU | 92 to 96% of codes identical |
| Bharath0209/jeveration-gguf | 4.43 GB (Q4_K_M) or 6.48 GB (Q8_0), image generation | stable-diffusion.cpp format | "Q4_K_M is further from the original, most of all in the style edits" |
| Meshwa/Jeveration-GGUF | backbone only: 1.97 GB (Q2_K) to 8.42 GB (F16); the head, decoder and CLIP stay fp32 (about 5.5 GB more) | llama.cpp helper | Code KL against F16: Q8_0 0.014, Q4_K_M 0.085, Q3_K_M 0.44, Q2_K 1.08 ("composition changes") |

The smallest complete build is 4.43 GB. Meshwa's table shows the cliff: at 4 bits the pictures are near copies of the original, at 3 bits they drift, at about 2.6 bits the composition changes. Rounding alone does not get this model below roughly 4 bits per weight, which is what fact 1 predicts.

## 4. The ternary backbone that already exists

PrismML's **Ternary Bonsai 2 4B** is Qwen3.5-4B with the architecture unchanged and every language-model matrix (attention, linear attention, MLP, embedding) retrained to ternary values {-1, 0, +1} with one FP16 scale per group of 128 weights.

| File | Size |
|---|---|
| `Ternary-Bonsai-2-4B-PTQ1_0.gguf` (dense trits, 1.75 bit per weight) | 0.95 GB |
| `Ternary-Bonsai-2-4B-PQ2_0.gguf` (2-bit slots) | 1.15 GB |
| `Ternary-Bonsai-2-4B-Q2_0.gguf` (runs on stock llama.cpp) | 1.21 GB |
| Vision tower, `mmproj-Q8_0` / `mmproj-BF16` (the original Qwen tower, not ternary) | 0.37 / 0.68 GB |
| MLX pack (2-bit language model + FP16 vision tower) | 1.87 GB |

No ternary version exists of anything else in the stack: the LoRA, the image head, the decoder, the CLIP text tower, the vision tower.

How it is stored (reverse-engineered from the MLX pack and PrismML's reference loader, then checked numerically):

- A linear layer computes `y = Wq · FWHT512(x · signs) / sqrt(512)`: the input is sign-flipped and Walsh-Hadamard transformed in blocks of 512, then multiplied by the ternary matrix. The token embedding is rotated the opposite way. In the original basis the effective weight is dense.
- Norm gains and the linear-attention state path (`in_proj_a`, `in_proj_b`, `conv1d`, `A_log`, `dt_bias`) stay in full precision.
- The pack stores each RMSNorm gain as the gain itself, while the Hugging Face model stores gain minus one. Loaded without that correction the model is silently wrong.
- The MLX pack is otherwise in the same tensor layout as the Hugging Face model (the linear-attention value-head order matches: weight cosine 0.86 as stored, 0.05 if permuted), so it maps one to one onto the model Jeveration uses.

How close it is to the weights Jeveration was trained on: the cosine between Bonsai's effective weight and the original Qwen weight is 0.80 to 0.87 for every module type and depth, with equal norms (0.88 for the embedding). A plain round-to-ternary of Qwen in the same rotated basis would give 0.89, so Bonsai started from Qwen's weights and moved a little further in its own training. The base mismatch is 8 to 32% of the size of Jeveration's LoRA update on the same module.

## 5. Measured before any training: the ternary backbone inside Jeveration

Every feature was run through the full pipeline on the RTX 4070 with identical prompts, input images and random draws, once with the original backbone and once with the ternary one. Nothing was trained. Pictures: [text-to-image](grids/grid_t2i.jpg), [image-to-image](grids/grid_i2i.jpg), [dense prediction](grids/grid_dense.jpg).

The sample is small (16 prompts, 8 image-to-image inputs, 4 rooms), so these are indications, not benchmark scores.

| Backbone | Text-to-image: CLIP text score | Text-to-image: similarity to the reference picture | Image-to-image: similarity to the reference picture | Segmentation agreement | Depth difference | Normal difference |
|---|---|---|---|---|---|---|
| Original (reference) | 0.323 | 1.000 | 1.000 | 100% | 0% | 0° |
| Ternary base + the original LoRA, unchanged | 0.317 | 0.963 | 0.967 | 95.5% | 3.8% | 12.0° |
| Ternary base + LoRA re-fitted in closed form, rank 256 | 0.318 | 0.964 | 0.977 | 96.6% | 2.7% | 8.5° |
| Same, rank 512 | 0.320 | 0.969 | 0.972 | 97.2% | 1.9% | 6.2° |
| Rank 256, ternary token embedding too | 0.319 | 0.961 | 0.978 | 96.4% | 2.8% | 8.7° |
| No LoRA at all | 0.166 | 0.607 | 0.789 | 41.2% | 36.1% | 59.6° |

What the pictures show:

- **Text-to-image holds.** With the ternary base every prompt still gives a coherent picture of the right subject, style and layout. It is a different sample of the same scene rather than a copy (pixel PSNR against the reference is 16 to 17 dB, and 22 to 37% of the 128 codes are identical), and prompt alignment by CLIP is within 0.006 of the reference.
- **Image-to-image holds for all six tasks.** Edges and depth are followed, colorization is plausible, the three styles come out as styles. One visible defect: with the original LoRA unchanged, the anime picture has a small blue block in the sky. The re-fitted variants do not show it.
- **Dense prediction is close but not equal.** Segmentation agrees on 95 to 97% of pixels and depth differs by 2 to 4%. Surface normals move the most (6 to 12 degrees), which matches the paper's remark that normals are the most sensitive output.
- **Re-fitting the LoRA to the new base helps without training.** For each module the low-rank path was replaced by the best rank-r approximation of "original LoRA plus the difference between the two bases", weighted by the inputs the module actually sees. Text-to-image code KL against the reference falls from 0.52 (original LoRA) to 0.38 at rank 256, 0.21 at rank 384 and 0.14 at rank 512; dense prediction improves in step. Rank is the main lever: rank 512 costs about 213 MB as ternary factors instead of 107 MB.
- **Two details of the base matter.** Qwen's own full-precision state-path tensors and norms (about 5M parameters) work better under Jeveration's LoRA than Bonsai's retrained ones (code KL 0.52 against 1.02). And the ternary token embedding costs quality on its own (0.21 code KL with everything else original), so it needs a small correction of its own.

### What plain rounding does to each component

One component at a time was rounded with no retraining, everything else left at full precision, and every feature that uses it was rendered and scored. This shows which parts need real training to reach ternary and which nearly get there for free. Pictures: [backbone and LoRA](grids/parts/grid_t2i_backbone.jpg), [head, decoder, CLIP](grids/parts/grid_t2i_head_decoder.jpg), [vision tower on image-to-image](grids/parts/grid_i2i_vision.jpg), [vision tower on dense](grids/parts/grid_dense_vision.jpg).

"Similarity" is CLIP similarity between the rendered picture and the reference picture (1.0 is identical; the ternary-backbone runs above sit at 0.96 to 0.97 with intact pictures).

| Component rounded | To | Text-to-image similarity | Image-to-image similarity | Dense (segmentation agreement / depth / normals) | Verdict |
|---|---|---|---|---|---|
| Merged backbone (LoRA folded in) | ternary | 0.64 | 0.81 | 52% / 10.9% / 28.8° | destroyed |
| | 4-bit | 0.96 | 0.97 | 97.4% / 2.2% / 5.9° | usable |
| LoRA factors | ternary | 0.74 | 0.87 | 70% / 14.2% / 25.9° | destroyed |
| | 4-bit | 0.97 | 0.97 | 96.2% / 2.4% / 6.0° | usable |
| LoRA cut to rank 128 | | 0.92 | 0.95 | 92.8% / 3.9% / 12.8° | clearly worse |
| Image head | ternary | 0.96 | 0.97 | not used | coherent pictures already |
| | 4-bit | 0.97 | 0.98 | | near lossless (code KL 0.004) |
| Vision tower | ternary | not used | 0.82 | 39.8% / 22.5% / 44.2° | destroyed |
| | 4-bit | | 0.97 | 96.6% / 2.5% / 5.8° | usable |
| | 8-bit | | 0.98 | 99.5% / 0.4% / 0.8° | near lossless |
| Decoder (same codes, so this is pure rendering) | ternary | 0.54 (12 dB) | 0.78 (13 dB) | not used | destroyed: grey texture |
| | 4-bit | 0.994 (28.7 dB) | 0.994 (32.1 dB) | | near lossless |
| | 8-bit | 1.000 (49 dB) | 1.000 (53 dB) | | lossless |
| CLIP text tower | ternary | 0.97 (25 dB) | 0.99 (33 dB) | not used | mostly intact, occasional artifact |
| | 4-bit | 0.999 (42 dB) | 0.999 (46 dB) | | lossless |

Readings:

- **Rounding the merged backbone to ternary fails completely, while the existing ternary base plus a separate LoRA gives intact pictures.** At the same bit width the difference is entirely where the LoRA lives. This confirms the design choice in the plan.
- **The LoRA cannot be shrunk by cutting rank** (rank 128 is clearly worse on every feature) and its factors cannot simply be rounded to ternary. They do survive 4 bits untrained, so ternary factors are a training problem with a safe 4-bit fallback.
- **The image head is the easy part.** Rounded to ternary with no training it still produces coherent pictures.
- **The decoder and the vision tower are the hard parts for ternary.** Both collapse when rounded to ternary and both are fine at 4 bits (decoder) or 8 bits (vision tower) with no training. These are the two components most likely to end at 4 bits.
- **Where the ternary base hurts most** (code-level probe, swapping it into one group of layers at a time): the first four layers cost as much as any twenty of the others together (0.35 against 0.04 to 0.08 per four-layer group), and the linear-attention projections cost more than the MLPs or the full-attention layers (0.39, 0.16, 0.12). Adapter capacity should go there first.

### What can be built today with no training

Two whole-model builds were assembled with every component compressed at once and scored on every feature. Pictures: [text-to-image](grids/now/grid_t2i_now.jpg), [image-to-image](grids/now/grid_i2i_now.jpg), [dense](grids/now/grid_dense_now.jpg).

- **A, 2.4 GB:** ternary base and embedding, LoRA re-fitted at rank 512 with 4-bit factors, head 4-bit, vision tower 8-bit, decoder 8-bit, CLIP text 4-bit.
- **B, 1.9 GB:** as A but LoRA rank 256, vision tower 4-bit, decoder 4-bit.

| | Original | A, 2.4 GB | B, 1.9 GB |
|---|---|---|---|
| Text-to-image prompt alignment (CLIP score) | 0.323 | 0.320 (99%) | 0.315 (98%) |
| Text-to-image similarity to the original's picture | 1.000 | 0.959 (worst prompt 0.90) | 0.952 (worst 0.87) |
| Image-to-image similarity to the original's picture | 1.000 | 0.973 | 0.968 |
| Segmentation agreement | 100% | 94.9% | 94.1% |
| Depth difference | 0% | 3.6% | 4.4% |
| Surface-normal difference | 0° | 11.1° | 14.9° |

Both builds still give coherent, good-looking pictures on every prompt and every image-to-image task. They drift further from the original than the backbone swap alone: compositions change more, colours shift in the style tasks, and the dense maps are visibly noisier in the normals. Most of the extra drift comes from rounding the re-fitted LoRA factors to 4 bits (code KL 0.35 before rounding, 1.19 after), which is exactly what stage 3c of the plan trains instead of rounding.

