# Changelog

## 1.0.0 (2026-12-02)

First release.

- Model: ternary Bonsai 2 4B backbone and token embedding, Jeveration's adapters re-fitted in closed form to the ternary
  base at rank 512 with 4-bit factors, image head 4-bit, vision tower and decoder 8-bit, CLIP text tower 4-bit. No
  training. 2.64 GB against 19.1 GB for the original stack.
- Pack format (`docs/FORMAT.md`) with a reference codec, a runtime for text-to-image, image-to-image and dense prediction,
  a command line, the build scripts, the evaluation harness, tests and benchmarks.
