# The Teveration 1 files

Teveration 1 is published as one GGUF file per quality: `Teveration-1-small.gguf` (2.59 GB), `Teveration-1-balanced.gguf`
(2.79 GB) and `Teveration-1-high.gguf` (3.08 GB). Each holds four parts: three that every task needs and one more for
the tasks that read a picture.

## One file

`build/gguf_single.py` packs the four parts into one GGUF:

- The backbone's metadata and tensors keep their names, so the file's header reads as the backbone's.
- The other parts follow under a prefix. Metadata: `part.image.`, `part.adapter.`, `part.mmproj.` in front of the part's
  own key. Tensors: `img.`, `adp.`, `mmp.` in front of the part's own tensor name.
- `single.version` (1), `single.quality`, and for each part `single.<part>.offset`, `single.<part>.size` (where its tensor
  data is, relative to the start of the data section) and `single.<part>.file` (the part's file name).

The loaders (llama.cpp, its LoRA loader, its multimodal library, the image loader) each expect one model per file. A
patch to the fork's GGUF reader (`cpp/patches/0002`) adds `gguf_set_part(name)`: the next file that is opened presents
only that part, with the prefixes removed and the tensor offsets still pointing into the one data section. The engine
names the part before each loader runs, so all four read the same file in place and nothing is unpacked.

Engines before 1.0.1 do not have the patch. For them `unpack_single` in `teveration/engine.py` writes the parts to the
cache (`$TEVERATION_HOME` or `~/.cache/teveration`, folder `parts`); they are byte-identical to the files below
(`gguf_single.py --check` compares them).

## The parts

| File | Size | Loaded by | Content |
|---|---|---|---|
| `Teveration-1-backbone-PTQ1_0.gguf` | 0.95 GB | llama.cpp (PrismML fork), architecture `qwen35` | the language model: 200 ternary matrices and the ternary token embedding (type `PTQ1_0`, 1.75 bits per weight) and 225 small full-precision tensors |
| `Teveration-1-adapter-*.gguf` | 0.55 / 0.75 / 1.04 GB | llama.cpp, as a LoRA adapter | the low-rank path of the 200 matrices, rank 512. Three precisions: `Q4_0` (small), `Q6_mix` (balanced: `A` in Q8_0, `U` in Q4_0), `Q8_0` (high) |
| `Teveration-1-image-Q4_0.gguf` | 0.72 GB | the Teveration engine (ggml), architecture `teveration` | decision-token inputs, image head, dense heads, 512-px decoder, CLIP text tower and its tokenizer, codebook, prompt templates |
| `Teveration-1-mmproj-Q8_0.gguf` | 0.37 GB | llama.cpp's multimodal library | the Qwen3.5 vision tower (image-to-image and dense prediction only) |

A complete model is the backbone, the image file, one adapter and (optionally) the mmproj: 2.59, 2.79 or 3.08 GB.

## Backbone

PrismML's `Ternary-Bonsai-2-4B-PTQ1_0.gguf` with one change: its 225 full-precision tensors (RMSNorm gains and the state
path of the linear-attention layers: `ssm_a`, `ssm_dt.bias`, `ssm_alpha`, `ssm_beta`, `ssm_conv1d`, `ssm_norm`) are replaced
by the original Qwen3.5-4B ones. Jeveration's adapters were trained against the original values, and measured, Bonsai's
retrained versions cost quality. The 201 ternary tensors are copied bit for bit, with the `prism.hadamard.*` metadata that
tells the runtime to rotate each layer's input (blockwise Walsh-Hadamard, block 512, with a fixed sign pattern).

`PTQ1_0` is a tensor type of the PrismML fork: stock llama.cpp, Ollama and LM Studio cannot load it.

## Adapter

A standard llama.cpp LoRA adapter (`general.type = adapter`, `adapter.type = lora`, `adapter.lora.alpha = 512`, so the
scale is 1). For every adapted matrix `W` of the backbone, named as in the backbone file:

```
<name>.lora_a   A  [rank, in]      <name>.lora_b   U  [out, rank]        y = T x~ + U (A x)
```

`T x~` is the ternary matrix on the rotated input; the low-rank path reads the unrotated input, which is how the fork
applies LoRA to rotated weights. `U A` is not Jeveration's LoRA. It is the closed-form best rank-512 fit of
`B A + (Wq - T)`: the original LoRA plus what ternarization removed, weighted by the inputs the matrix sees on calibration
prompts (`build/refit.py`). When a factor is quantized, `U` is rounded first and `A` is solved again for the rounded `U`.

The factors are used as stored, on the CPU and on a GPU. On CUDA their products take the dequantize + cuBLAS route
(`cpp/backbone.cpp` says why).

Linear attention stores its 32 value heads grouped by key head in the checkpoint and tiled in GGUF; the rows of `U`
(`attn_qkv`, `attn_gate`) and the columns of `A` (`ssm_out`) are reordered accordingly (`v_tiled` in `build/gguf_export.py`).

## Image file

Tensor names are the PyTorch names of the Jeveration checkpoint (`head.*`, `code_head.*`, `code_wide.*`, `dense_*`),
`decoder.*` for the 512-px source decoder (it also serves text-to-image) and `clip.*` for the CLIP text tower. Matrices of
the image head blocks and of CLIP are `Q4_0`, the other large matrices `Q8_0`, everything else `F32`.

Folded at export, because they are constants of the released checkpoint:

- The masked share `t` of the random state takes 129 values (`k / 128`). Everything that depends only on `t` is a table
  over `k`: `gen.tc` (the vector added to every decision token) and `head.ada`, `head.ada_f` (the adaLN shifts, scales and
  gates of the image head). The time MLPs, the condition MLP and the adaLN linears are not stored.
- `gen.codebook_std`: the standardized codebook the random state is drawn from.
- 1 x 1 convolutions are stored as linears.

Metadata (`teveration.*`, `clip.*`): the sizes, the chat-template pieces as token ids (`teveration.t2i.head/tail`,
`teveration.src.head/mid/tail`), the instruction of every image-to-image and dense task, the decoder's task ids, the 13
class names, and CLIP's BPE vocabulary and merges.

## One forward pass

```
prompt -> tokens ------------------------------.
random state (128 x 64) -> decision inputs -----+-> backbone: prefix causal, then the 128 decision tokens in one batch
                                                |   without the causal mask (they see the prefix and each other)
                                                v
        final hidden states -> image head -> logits [128, 8192] -> one code per position
        codes + CLIP text features (+ source picture) -> decoder -> 512 x 512 picture
```

With a picture in the prompt, its visual tokens sit between the chat head and the instruction, with rotary positions
`(s, s + row, s + col)`; the decision tokens continue after the last text position. Dense prediction replaces the 128
decision tokens by 18 x 24 spatial queries at positions `(last + 1, s + row, s + col)` and runs once per task.

The backbone context is an embeddings context with plain attention: the engine reads the final hidden states, and
`cpp/patches` removes the vocabulary projection that llama.cpp would otherwise compute for every output token.

`cpp/` is the complete implementation; `teveration probe` and `probe-vision` compare each stage with tensors dumped from
the PyTorch model, and `teveration selftest` checks one fixed request against `tests/selftest_codes.txt`.
