"""What can be built TODAY with no training at all? Whole-model builds, every component compressed at once, every feature
rendered and scored against the full-precision reference.

    A  "safe"       ternary base + embedding, LoRA re-fitted at rank 512 with 4-bit factors, head 4-bit, vision tower 8-bit,
                    decoder 8-bit, CLIP text 4-bit
    B  "small"      as A but LoRA rank 256, vision tower 4-bit, decoder 4-bit
    C  attribution  ternary base + embedding + rank-512 re-fit with unrounded factors, everything else full precision

    python exp_now.py     ->  work/now/metrics.json, grid_*_now.jpg
"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from jevfull import FullEval, save_metrics  # noqa: E402
from jevlab import ROOT, JevLab  # noqa: E402
from jevquant import round_module, uniform_q, uniform_rot  # noqa: E402

OUT = ROOT + "/work/now"
os.makedirs(OUT, exist_ok=True)
lab = JevLab(visual=True)
lab.model.head.to(torch.bfloat16)
torch.cuda.empty_cache()
ev = FullEval(lab)
res, t00 = {}, time.time()
head, vis, sd = lab.model.head, lab.model.visual, lab.ck["ema"]


def refit(rank, bits=None):
    """Bonsai weight + (U_r)(U_r^T D), the closed-form re-fit of exp_warm.py, with both factors rounded to `bits` bits"""
    def f(L, kind, wb):
        wq = torch.from_numpy(np.ascontiguousarray(lab.qw[f"model.language_model.layers.{L}.{kind}.weight"])).to(lab.dev, torch.float32)
        D = lab.lora_delta(L, kind) + wq - wb
        U = torch.from_numpy(np.load(f"{ROOT}/work/warm_U/{L}.{kind}.npy")[:, :rank].astype(np.float32)).to(lab.dev)
        A = U.T @ D
        if bits:
            U, A = uniform_q(U, bits), uniform_q(A, bits)
        return wb + U @ A
    return f


@torch.no_grad()
def set_head(fn=None):
    for n, p in head.named_parameters():
        w = sd["head." + n].to(p.device, torch.float32)
        if fn is not None and p.dim() == 2 and p.numel() > 3e6 and n.startswith("blocks.") and ".ada" not in n:
            w = fn(w)
        p.copy_(w.to(p.dtype))


@torch.no_grad()
def set_vision(fn=None):
    for n, p in vis.named_parameters():
        p.copy_(torch.from_numpy(np.ascontiguousarray(lab.qw["model.visual." + n])).to(p.device, p.dtype))
    if fn is not None:
        round_module(vis, fn, name_filter=lambda n: n.startswith("blocks."))


def collect(name):
    t0 = time.time()
    res[name] = ev.collect()
    print(f"[{time.time() - t00:5.0f}s] {name}: collected in {time.time() - t0:.0f}s", flush=True)


collect("reference")
lab.set_base(verbose=False, base="bonsai", lora=False, embed=True, custom=refit(512))
collect("C: ternary base, re-fit r512, rest full precision")
lab.set_base(verbose=False, base="bonsai", lora=False, embed=True, custom=refit(512, 4))
set_head(lambda w: uniform_rot(w, 4))
set_vision(lambda w: uniform_q(w, 8))
collect("A: no-training build, safe (2.4 GB)")
lab.set_base(verbose=False, base="bonsai", lora=False, embed=True, custom=refit(256, 4))
set_vision(lambda w: uniform_rot(w, 4))
collect("B: no-training build, small (1.9 GB)")

ev.release_backbone()
codec = ev.codec()
ev.render(codec, res["reference"])
ev.render(codec, res["C: ternary base, re-fit r512, rest full precision"])
tr = lambda n: n.startswith("transformer.")  # noqa: E731
for name, dec_fn in (("A: no-training build, safe (2.4 GB)", lambda w: uniform_q(w, 8)), ("B: no-training build, small (1.9 GB)", lambda w: uniform_rot(w, 4))):
    del codec
    torch.cuda.empty_cache()
    codec = ev.codec()
    round_module(codec.decoder, dec_fn, name_filter=tr)
    round_module(codec.source_decoder, dec_fn, name_filter=tr)
    round_module(codec.clip.transformer, lambda w: uniform_rot(w, 4), min_numel=400_000)
    with torch.no_grad():
        codec.clip.token_embedding.weight.copy_(uniform_rot(codec.clip.token_embedding.weight.float(), 4))
    ev.render(codec, res[name])
    print(name, "rendered", flush=True)
del codec
torch.cuda.empty_cache()
metrics = ev.score(res)
save_metrics(metrics, OUT + "/metrics.json")
ev.grids(res, OUT, "_now")
print("saved", OUT)
