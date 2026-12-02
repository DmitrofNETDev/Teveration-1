"""No-training probes: how much does each compression shortcut cost, measured as the shift of the 128 code distributions?

Every variant is compared with the reference (Qwen3.5-4B + Jeveration LoRA, bf16) on the same prompts and random states:
code KL (mean over positions of KL(ref || variant)) and top-1 agreement. For scale (Meshwa's GGUF table): Q8_0 0.014,
Q4_K_M 0.085, Q3_K_M 0.44, Q2_K 1.08.

    python exp_swap.py [group ...]      groups: base bonsai layers kinds ptq lora head      (default: all)
Results are appended to work/exp_swap.json.
"""
import json
import os
import sys
import time

import torch

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from jevlab import KINDS, PROMPTS, JevLab, compare  # noqa: E402

OUT = __import__("os").environ.get("TEVERATION_SOURCES", "sources") + "/work/exp_swap.json"
groups = sys.argv[1:] or ["base", "bonsai", "layers", "kinds", "ptq", "lora", "head"]
results = json.load(open(OUT)) if os.path.exists(OUT) else {}
lab = JevLab()
prompts = PROMPTS * 2
seeds = list(range(len(PROMPTS))) + [1000 + i for i in range(len(PROMPTS))]
ref = lab.logits(prompts, seeds)
H512 = None


def run(name, **kw):
    t0 = time.time()
    lab.set_base(verbose=False, **kw)
    kl, top1 = compare(ref, lab.logits(prompts, seeds))
    results[name] = {"kl": float(kl.mean()), "kl_max": float(kl.max()), "top1": float(top1.mean())}
    print(f"{name:58s} KL {kl.mean():8.4f} (max {kl.max():7.3f})  top-1 {100 * top1.mean():5.1f}%   {time.time() - t0:.0f}s", flush=True)
    json.dump(results, open(OUT, "w"), indent=1)


def ternary_rot(w, signs=None, group=128, block=512):
    """round a weight [out, in] to ternary with a per-group scale, in a Hadamard-rotated basis (random signs when none given)"""
    global H512
    if H512 is None:
        from bonsai_np import hadamard
        import numpy as np
        H512 = torch.from_numpy(hadamard(block) / np.sqrt(block)).to(w.device)
    if w.shape[1] % block:
        return ternary_plain(w, group)
    if signs is None:
        g = torch.Generator(device="cpu").manual_seed(w.shape[1])
        signs = (torch.randint(0, 2, (w.shape[1],), generator=g).float() * 2 - 1).to(w.device)
    r = ((w * signs).view(w.shape[0], -1, block) @ H512).reshape(w.shape[0], -1, group)
    s = r.abs().mean(-1, keepdim=True)
    t = (r / s.clamp_min(1e-12)).round().clamp(-1, 1)
    s2 = (r * t).sum(-1, keepdim=True) / (t * t).sum(-1, keepdim=True).clamp_min(1)
    q = (t * s2).view(w.shape[0], -1, block) @ H512
    return q.reshape(w.shape) * signs


def ternary_plain(w, group=128):
    shp = w.shape
    pad = (-shp[1]) % group
    r = torch.nn.functional.pad(w, (0, pad)).view(shp[0], -1, group)
    s = r.abs().mean(-1, keepdim=True)
    t = (r / s.clamp_min(1e-12)).round().clamp(-1, 1)
    s2 = (r * t).sum(-1, keepdim=True) / (t * t).sum(-1, keepdim=True).clamp_min(1)
    return (t * s2).view(shp[0], -1)[:, :shp[1]]


def uniform_q(w, bits, group=128):
    """symmetric per-group uniform quantizer with `bits` bits (for the 2-bit / 4-bit fallbacks)"""
    shp = w.shape
    pad = (-shp[1]) % group
    r = torch.nn.functional.pad(w, (0, pad)).view(shp[0], -1, group)
    n = 2 ** (bits - 1) - 1
    s = r.abs().amax(-1, keepdim=True).clamp_min(1e-12) / n
    return ((r / s).round().clamp(-n, n) * s).view(shp[0], -1)[:, :shp[1]]


if "base" in groups:
    run("reference again (noise floor)")
    run("qwen WITHOUT the LoRA", lora=False)

if "bonsai" in groups:
    # value-head order of out_proj: the pack is in the transformers layout (weight cosine 0.86 as stored, 0.05 permuted)
    run("bonsai matrices + LoRA (qwen norms, state path, embedding)", base="bonsai")
    run("bonsai matrices + its small tensors + LoRA", base="bonsai", small=True)
    run("bonsai matrices + small + its embedding + LoRA (full Bonsai)", base="bonsai", small=True, embed=True)
    run("bonsai embedding only (qwen matrices) + LoRA", base="bonsai", layers=[], embed=True)
    run("full Bonsai WITHOUT the LoRA", base="bonsai", small=True, embed=True, lora=False)

if "layers" in groups:
    for a in range(0, 32, 4):
        run(f"bonsai only in layers {a}-{a + 3} + LoRA", base="bonsai", layers=range(a, a + 4))
    run("bonsai only in layers 0-15 + LoRA", base="bonsai", layers=range(0, 16))
    run("bonsai only in layers 16-31 + LoRA", base="bonsai", layers=range(16, 32))

if "kinds" in groups:
    run("bonsai only in MLPs + LoRA", base="bonsai", kinds=[k for k in KINDS if k.startswith("mlp")])
    run("bonsai only in linear attention + LoRA", base="bonsai", kinds=[k for k in KINDS if k.startswith("linear_attn")])
    run("bonsai only in full attention + LoRA", base="bonsai", kinds=[k for k in KINDS if k.startswith("self_attn")])

if "ptq" in groups:      # "just round the merged weights": no retraining
    run("PTQ ternary of merged (qwen+LoRA), rotated basis", custom=lambda L, k, w: ternary_rot(w))
    run("PTQ ternary of merged (qwen+LoRA), plain basis", custom=lambda L, k, w: ternary_plain(w))
    run("PTQ 2-bit of merged (qwen+LoRA)", custom=lambda L, k, w: uniform_q(w, 2))
    run("PTQ 4-bit of merged (qwen+LoRA)", custom=lambda L, k, w: uniform_q(w, 4))

if "lora" in groups:     # the adapter itself, on the original base
    for r in (192, 128, 64, 32):
        lab.lora_rank = r
        run(f"LoRA truncated to rank {r}")
    lab.lora_rank = None
    lab.lora_fn = lambda A, B: (ternary_plain(A), ternary_plain(B))
    run("LoRA factors rounded to ternary (PTQ)")
    lab.lora_fn = lambda A, B: (uniform_q(A, 4), uniform_q(B, 4))
    run("LoRA factors rounded to 4-bit (PTQ)")
    lab.lora_fn = lambda A, B: (uniform_q(A, 8), uniform_q(B, 8))
    run("LoRA factors rounded to 8-bit (PTQ)")
    lab.lora_fn = None

if "head" in groups:     # the image head, with the reference backbone
    lab.set_base(verbose=False)
    head = lab.model.head
    saved = {n: p.detach().clone() for n, p in head.named_parameters()}
    big = [n for n, p in head.named_parameters() if p.dim() == 2 and p.numel() > 3e6 and ".ada" not in n and n.startswith("blocks.")]

    def head_variant(name, fn):
        with torch.no_grad():
            for n, p in head.named_parameters():
                p.copy_(fn(saved[n].float()).to(p.dtype) if n in big else saved[n])
        kl, top1 = compare(ref, lab.logits(prompts, seeds))
        results[name] = {"kl": float(kl.mean()), "kl_max": float(kl.max()), "top1": float(top1.mean())}
        print(f"{name:58s} KL {kl.mean():8.4f} (max {kl.max():7.3f})  top-1 {100 * top1.mean():5.1f}%", flush=True)
        json.dump(results, open(OUT, "w"), indent=1)

    head_variant("image head blocks: PTQ ternary, rotated", lambda w: ternary_rot(w))
    head_variant("image head blocks: PTQ ternary, plain", lambda w: ternary_plain(w))
    head_variant("image head blocks: PTQ 2-bit", lambda w: uniform_q(w, 2))
    head_variant("image head blocks: PTQ 4-bit", lambda w: uniform_q(w, 4))
    head_variant("image head blocks: PTQ 8-bit", lambda w: uniform_q(w, 8))
    with torch.no_grad():
        for n, p in head.named_parameters():
            p.copy_(saved[n])
print("done")
