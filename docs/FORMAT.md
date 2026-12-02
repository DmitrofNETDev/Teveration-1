# The Teveration 1 file format

A model folder holds five packs, the tokenizer and configuration files of the public models, and a manifest:

```
model/
  backbone.safetensors   ternary matrices + ternary token embedding + Qwen's small full-precision tensors
  adapter.safetensors    the low-rank path of every ternary matrix: U and A, 4-bit
  head.safetensors       image head, decision-token inputs, dense heads, code statistics
  vision.safetensors     vision tower (image-to-image and dense prediction)
  codec.safetensors      512-px decoder, CLIP text tower, codebook
  qwen/                  tokenizer and model configuration of Qwen3.5-4B (unchanged)
  tatitok/config.json    decoder configuration of TA-TiTok VQ-128 (unchanged)
  manifest.json          size and SHA-256 of every file
```

## A pack

A pack is an ordinary [safetensors](https://github.com/huggingface/safetensors) file, so it is memory-mappable and holds
no code. Each logical tensor `name` is stored as up to three arrays, `name::codes`, `name::scale`, `name::signs`. The
file's metadata has three string fields: `teveration` (format version, `"1"`), `table` (JSON: `{name: entry}`) and `info`
(JSON: where the pack's content comes from). An entry is `{"enc", "shape", "group", "block"}`.

| `enc` | Arrays | Decoded value | Bits per weight |
|---|---|---|---|
| `f16` | `codes` float16 | the tensor | 16 |
| `raw` | `codes` any dtype | the tensor | as stored |
| `u8` | `codes` int8 `[rows, cols']`, `scale` float16 `[rows, cols'/group]` | `codes * scale` | 8.13 |
| `u4` | `codes` uint8, two 4-bit values per byte (value + 8, low nibble first), `scale` | `codes * scale`, levels -7..7 | 4.13 |
| `u8r`, `u4r` | as above + `signs`, one bit per input column | `((codes * scale) @ H_b) * signs` | + 0 |
| `t` | `codes` uint8, five trits per byte in base 3 (trit + 1, least significant first), `scale`, `signs` | `(((trit) * scale) @ H_b) * signs`, trit in {-1, 0, 1} | 1.73 |

- A tensor is viewed as `[rows, cols]` (first axis, everything else flattened). `cols'` is `cols` padded to a multiple of
  `group` (128). There is one float16 scale per group of 128 consecutive weights of a row.
- `H_b` is the orthonormal Walsh-Hadamard matrix of size `block` (512 wherever the row length allows), applied to each
  block of a row. `signs` is a fixed plus/minus one pattern per input column. Rotating before rounding spreads outliers
  over a block, which is what makes 4-bit and ternary rounding of these matrices workable.
- `t` is the layout of PrismML's ternary Bonsai models: a linear layer is `y = Wq FWHT_512(x * signs) / sqrt(512)` with
  `Wq = trit * scale`. Teveration stores the same trits, scales and signs, with the 2-bit codes of the MLX pack repacked
  to base 3 (5 trits in 8 bits, 1.6 bits per weight; the theoretical minimum is 1.585).

`teveration/codec.py` is the complete reference implementation (about 200 lines); `python -m teveration info` prints what
each pack holds.

## How the language model is assembled

For each of the 200 adapted matrices (10 kinds, 32 layers; `layers.<L>.<kind>.weight`):

```
W = decode(backbone, name)                       # the ternary base T, back in the original basis
  + decode(adapter, stem + ".U") @ decode(adapter, stem + ".A")      # rank 512
```

`W` is then cast to bfloat16 and placed in the standard `transformers` Qwen3.5 module. Every other tensor of the language
model (normalization gains, the gate and state parameters of the linear-attention layers, the 1-d convolutions) is Qwen's
own, in half precision. The token embedding is ternary and has no low-rank path.

The run-time network is therefore the original dense network with different weight values: the format changes the
download and the disk footprint, not the arithmetic. A run time that keeps the ternary and low-rank structure (and with
it the memory saving) is future work.
