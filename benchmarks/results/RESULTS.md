# Benchmark results

Measured on NVIDIA GeForce RTX 4070, torch 2.7.1+cu126, with `benchmarks/run.py`. 32 text-to-image pictures, 8 image-to-image pictures, 4 rooms for dense prediction. Every number compares against the original model's own output for the same request, random state and sampling draw; this is a small-sample fidelity check, not GenEval, DPG or NYUv2 ground truth.

## Quality

| | CLIP text score | T2I similarity to original (worst) | I2I similarity to original (worst) | Segmentation agreement | Depth difference | Normal difference |
|---|---|---|---|---|---|---|
| Jeveration (original) | 0.3213 | 1.000 (1.000) | 1.000 (1.000) | 100.0% | 0.0% | 0.0 deg |
| Teveration 1 | 0.3220 | 0.964 (0.888) | 0.973 (0.945) | 95.0% | 3.6% | 11.2 deg |
| original codes, Teveration decoders | 0.3220 | 0.999 (0.996) | 0.999 (0.999) | - | - | - |

Pixel-level and code-level detail:

| | T2I PSNR to original | I2I PSNR to original | T2I code KL | I2I code KL | T2I same codes | I2I same codes |
|---|---|---|---|---|---|---|
| Jeveration (original) | 138.1 dB | 138.1 dB | 0.000 | 0.000 | 100% | 100% |
| Teveration 1 | 15.5 dB | 17.6 dB | 1.069 | 4.073 | 15% | 14% |
| original codes, Teveration decoders | 41.3 dB | 45.5 dB | - | - | - | - |

Image-to-image per input (similarity to original, PSNR):

| Input | Similarity | PSNR |
|---|---|---|
| hed:hed_puppy | 0.974 | 15.4 dB |
| hed:hed_tulips | 0.984 | 19.1 dB |
| depth:depth_pancakes | 0.992 | 11.8 dB |
| colorize:gray_burger | 0.945 | 22.2 dB |
| colorize:gray_pancakes | 0.990 | 23.0 dB |
| anime:photo_boathouse | 0.960 | 16.4 dB |
| ghibli:photo_pine | 0.963 | 15.9 dB |
| watercolor:photo_snowcabin | 0.974 | 16.6 dB |

## Size

| Original stack | GB | | Teveration 1 | GB |
|---|---|---|---|---|
| Qwen3.5-4B | 9.32 | | adapter.safetensors | 0.50 |
| jeveration.pt | 4.01 | | backbone.safetensors | 0.92 |
| decoder512.pt | 1.22 | | codec.safetensors | 0.40 |
| source_decoder512.pt | 1.25 | | head.safetensors | 0.43 |
| CLIP ViT-L/14-336 | 1.71 | | vision.safetensors | 0.37 |
| TA-TiTok VQ-128 | 1.56 | | tokenizer and configuration files | 0.02 |
| **total** | **19.08** | | **total** | **2.64** |

Teveration 1 is 7.2x smaller on disk.

## Speed and memory

| | Load time | Seconds per forward pass (batch 1) | Peak GPU memory, generator |
|---|---|---|---|
| Jeveration (original) | 54 s | 0.51 | 11.4 GB |
| Teveration 1 | 11 s | 0.46 | 11.2 GB |

Both run the same dense bfloat16 network at run time (PyTorch linear-attention path), so speed and memory match; the original is loaded here with its LoRA merged, which is what lets it fit a 12 GB card at all.
