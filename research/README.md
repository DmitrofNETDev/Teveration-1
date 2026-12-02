# Research tools

The scripts the analysis behind Teveration 1 was done with, as they were run. They are kept for the record and for
reproducing the numbers in `docs/analysis.md`; the release itself only needs `teveration/` and `build/`.

All of them read the source models from the folder in `TEVERATION_SOURCES` (default `sources`, laid out as in
`build/sources.txt`, plus a checkout of the Jeveration repository at `sources/src/Jeveration`).

| File | What it does |
|---|---|
| `jevlab.py` | The original Jeveration on a 12 GB card (LoRA merged into a bfloat16 backbone), with a backbone whose matrices can be swapped in place: Qwen or ternary Bonsai, with or without the LoRA, per layer and per kind. |
| `jevfull.py` | First version of the all-features evaluation (now `teveration/evalkit.py`). |
| `jevquant.py` | Plain post-training rounding: ternary and uniform, with and without the Hadamard rotation. |
| `bonsai_np.py`, `ptnp.py` | Torch-free readers of the Bonsai pack and of PyTorch checkpoints. |
| `pt_inventory.py`, `st_inventory.py` | Where the bytes are: parameter inventories of checkpoints and safetensors files. |
| `analyze_lora_rank.py` | Singular-value spectrum of the LoRA updates (how much energy a lower rank keeps). |
| `compare_decoders.py` | Shows `decoder512.pt` is bit-identical to the shared tensors of `source_decoder512.pt`. |
| `compare_bonsai_qwen.py`, `compare_norms.py` | Bonsai against Qwen, matrix by matrix; the RMSNorm gain convention. |
| `exp_swap.py` | Code-KL probes: which layers and kinds of matrices tolerate the ternary base. |
| `exp_warm.py` | The closed-form re-fit of the low-rank path at ranks 256 to 512 (now `build/refit.py`). |
| `exp_parts.py` | Each component rounded on its own (backbone, LoRA factors, head, vision tower, decoder, CLIP). |
| `exp_full.py`, `exp_now.py` | Whole-model builds without training, every feature rendered and scored. |
| `smoke.py` | First end-to-end check of the original pipeline. |
