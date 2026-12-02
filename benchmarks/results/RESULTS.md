# Benchmark results

Measured on NVIDIA GeForce RTX 4070 with `benchmarks/run.py`: 32 text-to-image pictures, 8 image-to-image pictures, 4 rooms for dense prediction. Teveration runs in its engine from the released GGUF files; the original runs in PyTorch. Every number compares against the original model's own output for the same request, random state and sampling draw. This is a small-sample fidelity check, not GenEval, DPG or NYUv2 ground truth.

## Quality

| | Size | CLIP text score | T2I similarity to original (worst) | I2I similarity to original (worst) | Segmentation agreement | Depth difference | Normal difference |
|---|---|---|---|---|---|---|---|
| Jeveration (original) | 19.08 GB | 0.3213 | 1.000 (1.000) | 1.000 (1.000) | 100.0% | 0.0% | 0.0 deg |
| Teveration 1 small | 2.59 GB | 0.3160 | 0.961 (0.892) | 0.973 (0.928) | 96.1% | 3.7% | 8.8 deg |
| Teveration 1 balanced | 2.79 GB | 0.3232 | 0.965 (0.851) | 0.969 (0.934) | 96.6% | 2.4% | 7.7 deg |
| original codes, Teveration decoder |  | 0.3217 | 0.999 (0.996) | 0.999 (0.999) | - | - | - |
| Teveration 1 high | 3.08 GB | 0.3222 | 0.969 (0.920) | 0.968 (0.943) | 97.1% | 2.0% | 6.5 deg |

Pixel-level and code-level detail:

| | T2I PSNR to original | I2I PSNR to original | T2I code KL | I2I code KL | T2I same codes | I2I same codes |
|---|---|---|---|---|---|---|
| Jeveration (original) | 138.1 dB | 138.1 dB | 0.000 | 0.000 | 100% | 100% |
| Teveration 1 small | 16.0 dB | 19.8 dB | 0.794 | 2.561 | 20% | 21% |
| Teveration 1 balanced | 16.5 dB | 18.9 dB | 0.558 | 1.998 | 26% | 28% |
| original codes, Teveration decoder | 42.0 dB | 45.9 dB | - | - | - | - |
| Teveration 1 high | 16.7 dB | 20.2 dB | 0.420 | 1.245 | 30% | 32% |

## Speed and memory

| | Runs on | Load | Text-to-image | Image-to-image | Dense prediction | GPU memory | Process RAM |
|---|---|---|---|---|---|---|---|
| Jeveration (original) | PyTorch, CUDA | 62 s | 0.42 s (generator only) | | | 11.4 GB (generator only) | |
| Teveration 1 small | engine, CUDA0 | 5.8 s | 0.18 s per picture | 0.30 s | 0.91 s | 4.8 GB | 2.3 GB |
| Teveration 1 balanced | engine, CUDA0 | 5.0 s | 0.18 s per picture | 0.30 s | 0.92 s | 4.7 GB | 2.3 GB |
| Teveration 1 high | engine, CUDA0 | 5.0 s | 0.17 s per picture | 0.30 s | 0.91 s | 4.7 GB | 2.3 GB |
| Teveration 1 balanced, text-to-image only | engine, CUDA0 | 4.7 s | 0.17 s per picture |  |  | 4.0 GB | 2.1 GB |
| Teveration 1 balanced, CPU only | engine, CPU | 1.8 s | 8.56 s per picture | 13.60 s | 16.55 s |  | 4.2 GB |

Teveration's times are complete pictures (backbone, head and decoder), measured in a process without PyTorch (`benchmarks/system.py`). GPU memory is the growth of the card's used memory from before loading to after every task has run, read from nvidia-smi. Dense prediction is three backbone passes (segmentation, depth, normals). The CPU row used half the logical cores.

## Size

| Original stack | GB | | Teveration 1 file | GB |
|---|---|---|---|---|
| Qwen3.5-4B | 9.32 | | Teveration-1-backbone-PTQ1_0.gguf | 0.95 |
| jeveration.pt | 4.01 | | Teveration-1-image-Q4_0.gguf | 0.72 |
| decoder512.pt | 1.22 | | Teveration-1-mmproj-Q8_0.gguf | 0.37 |
| source_decoder512.pt | 1.25 | | Teveration-1-adapter-Q4_0.gguf | 0.55 |
| CLIP ViT-L/14-336 | 1.71 | | Teveration-1-adapter-Q6_mix.gguf | 0.75 |
| TA-TiTok VQ-128 | 1.56 | | Teveration-1-adapter-Q8_0.gguf | 1.04 |
| **total** | **19.08** | | **backbone + image + mmproj + one adapter** | **2.59** / **2.79** / **3.08** |
