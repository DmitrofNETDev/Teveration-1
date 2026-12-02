# Benchmark results

Measured on NVIDIA GeForce RTX 4070 with `benchmarks/run.py`: 32 text-to-image pictures, 8 image-to-image pictures, 4 rooms for dense prediction. Teveration runs in its engine from the released GGUF files; the original runs in PyTorch. Every number compares against the original model's own output for the same request, random state and sampling draw. This is a small-sample fidelity check, not GenEval, DPG or NYUv2 ground truth.

## Quality

| | Size | CLIP text score | T2I similarity to original (worst) | I2I similarity to original (worst) | Segmentation agreement | Depth difference | Normal difference |
|---|---|---|---|---|---|---|---|
| Jeveration (original) | 19.08 GB | 0.3213 | 1.000 (1.000) | 1.000 (1.000) | 100.0% | 0.0% | 0.0 deg |
| Teveration 1 small | 2.59 GB | 0.3173 | 0.964 (0.898) | 0.969 (0.916) | 96.1% | 3.7% | 8.8 deg |
| Teveration 1 balanced | 2.79 GB | 0.3214 | 0.968 (0.892) | 0.967 (0.909) | 96.5% | 2.4% | 7.9 deg |
| original codes, Teveration decoder |  | 0.3217 | 0.999 (0.996) | 0.999 (0.999) | - | - | - |
| Teveration 1 high | 3.08 GB | 0.3209 | 0.968 (0.910) | 0.972 (0.940) | 97.1% | 2.0% | 6.4 deg |

Pixel-level and code-level detail:

| | T2I PSNR to original | I2I PSNR to original | T2I code KL | I2I code KL | T2I same codes | I2I same codes |
|---|---|---|---|---|---|---|
| Jeveration (original) | 138.1 dB | 138.1 dB | 0.000 | 0.000 | 100% | 100% |
| Teveration 1 small | 15.9 dB | 19.8 dB | 0.794 | 2.603 | 20% | 19% |
| Teveration 1 balanced | 16.4 dB | 19.4 dB | 0.556 | 2.013 | 27% | 27% |
| original codes, Teveration decoder | 42.0 dB | 45.9 dB | - | - | - | - |
| Teveration 1 high | 16.8 dB | 20.3 dB | 0.419 | 1.269 | 30% | 32% |

## Speed and memory

| | Runs on | Load | Text-to-image | Image-to-image | Dense prediction | GPU memory | Process RAM |
|---|---|---|---|---|---|---|---|
| Jeveration (original) | PyTorch, CUDA | 63 s | 0.36 s (generator only) | | | 11.4 GB (generator only) | |
| Teveration 1 small | engine, CUDA0 | 5.6 s | 0.18 s per picture | 0.30 s | 0.96 s | 6.7 GB | 4.4 GB |
| Teveration 1 balanced | engine, CUDA0 | 5.2 s | 0.18 s per picture | 0.30 s | 0.95 s | 6.7 GB | 4.6 GB |
| Teveration 1 high | engine, CUDA0 | 5.4 s | 0.18 s per picture | 0.30 s | 0.96 s | 6.7 GB | 4.9 GB |
| Teveration 1 balanced, CPU only | engine, CPU | 1.3 s | 7.45 s per picture |  |  |  | 5.6 GB |

Teveration's times are complete pictures (backbone, head and decoder). GPU memory is the growth of the card's used memory while the model is loaded and has generated, read from nvidia-smi. Dense prediction is three backbone passes (segmentation, depth, normals).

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
