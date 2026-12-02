"""What does rounding each component WITHOUT retraining do to the pictures and maps? One component at a time, every feature.

Generator side (backbone, LoRA, image head, vision tower): each variant produces its own codes and dense maps.
Decoder side (decoder, CLIP text tower): the reference codes are rendered through the modified decoder.
Everything is scored against the full-precision reference on identical inputs and random draws.

    python exp_parts.py            ->  work/parts/metrics.json, grid_*.jpg
"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from jevfull import FullEval, save_metrics  # noqa: E402
from jevlab import ROOT, JevLab  # noqa: E402
from jevquant import round_module, ternary_plain, ternary_rot, uniform_q, uniform_rot  # noqa: E402

OUT = ROOT + "/work/parts"
os.makedirs(OUT, exist_ok=True)
lab = JevLab(visual=True)
lab.model.head.to(torch.bfloat16)
torch.cuda.empty_cache()
ev = FullEval(lab)
res, t00 = {}, time.time()


def collect(name, **kw):
    t0 = time.time()
    res[name] = ev.collect(**kw)
    print(f"[{time.time() - t00:5.0f}s] {name}: collected in {time.time() - t0:.0f}s", flush=True)


# ---- backbone and LoRA ----------------------------------------------------------------------------------------------------------
collect("reference")
lab.set_base(verbose=False, custom=lambda L, k, w: ternary_rot(w))
collect("merged backbone rounded to ternary")
lab.set_base(verbose=False, custom=lambda L, k, w: uniform_rot(w, 4))
collect("merged backbone rounded to 4-bit")
lab.lora_fn = lambda A, B: (ternary_plain(A), ternary_plain(B))
lab.set_base(verbose=False)
collect("LoRA factors rounded to ternary")
lab.lora_fn = lambda A, B: (uniform_q(A, 4), uniform_q(B, 4))
lab.set_base(verbose=False)
collect("LoRA factors rounded to 4-bit")
lab.lora_fn = None
lab.lora_rank = 128
lab.set_base(verbose=False)
collect("LoRA cut to rank 128")
lab.lora_rank = None
lab.set_base(verbose=False)

# ---- image head (text-to-image and image-to-image) ------------------------------------------------------------------------------
head, sd = lab.model.head, lab.ck["ema"]


@torch.no_grad()
def restore_head():
    for n, p in head.named_parameters():
        p.copy_(sd["head." + n].to(p.device, p.dtype))


blocks_only = lambda n: n.startswith("blocks.") and ".ada" not in n  # noqa: E731
for label, fn in (("ternary", ternary_rot), ("4-bit", lambda w: uniform_rot(w, 4))):
    restore_head()
    with torch.no_grad():
        for n, p in head.named_parameters():
            if p.dim() == 2 and p.numel() > 3e6 and blocks_only(n):
                p.copy_(fn(sd["head." + n].to(p.device, torch.float32)).to(p.dtype))
    collect(f"image head rounded to {label}", dense=False)
restore_head()

# ---- vision tower (image-to-image and dense) ------------------------------------------------------------------------------------
vis = lab.model.visual


@torch.no_grad()
def restore_vision():
    for n, p in vis.named_parameters():
        p.copy_(torch.from_numpy(np.ascontiguousarray(lab.qw["model.visual." + n])).to(p.device, p.dtype))


for label, fn in (("ternary", ternary_rot), ("4-bit", lambda w: uniform_rot(w, 4)), ("8-bit", lambda w: uniform_q(w, 8))):
    restore_vision()
    round_module(vis, fn, name_filter=lambda n: n.startswith("blocks."))
    collect(f"vision tower rounded to {label}", t2i=False)
restore_vision()

# ---- render ---------------------------------------------------------------------------------------------------------------------
ev.release_backbone()
codec = ev.codec()
for r in res.values():
    ev.render(codec, r)
ref = res["reference"]
tr = lambda n: n.startswith("transformer.")  # noqa: E731
for label, fn in (("ternary", ternary_rot), ("4-bit", lambda w: uniform_rot(w, 4)), ("8-bit", lambda w: uniform_q(w, 8))):
    codec.load_decoder(ROOT + "/models/official/source_decoder512.pt")
    codec.load_source_decoder(ROOT + "/models/official/source_decoder512.pt")
    round_module(codec.decoder, fn, name_filter=tr)
    round_module(codec.source_decoder, fn, name_filter=tr)
    res[f"decoder rounded to {label}"] = ev.render(codec, {"t2i_codes": ref["t2i_codes"], "i2i_codes": ref["i2i_codes"]})
    print("decoder", label, "rendered", flush=True)
for label, fn in (("ternary", ternary_rot), ("4-bit", lambda w: uniform_rot(w, 4))):
    del codec
    torch.cuda.empty_cache()
    codec = ev.codec()
    round_module(codec.clip.transformer, fn, min_numel=400_000)
    with torch.no_grad():
        codec.clip.token_embedding.weight.copy_(fn(codec.clip.token_embedding.weight.float()))
    res[f"CLIP text tower rounded to {label}"] = ev.render(codec, {"t2i_codes": ref["t2i_codes"], "i2i_codes": ref["i2i_codes"]})
    print("clip", label, "rendered", flush=True)
del codec
torch.cuda.empty_cache()

metrics = ev.score(res)
save_metrics(metrics, OUT + "/metrics.json")
pick = lambda keys: {k: res[k] for k in keys if k in res}  # noqa: E731
ev.grids(pick(["reference", "merged backbone rounded to ternary", "merged backbone rounded to 4-bit", "LoRA factors rounded to ternary",
               "LoRA factors rounded to 4-bit", "LoRA cut to rank 128"]), OUT, "_backbone")
ev.grids(pick(["reference", "image head rounded to ternary", "image head rounded to 4-bit", "decoder rounded to ternary",
               "decoder rounded to 4-bit", "CLIP text tower rounded to ternary"]), OUT, "_head_decoder")
ev.grids(pick(["reference", "vision tower rounded to ternary", "vision tower rounded to 4-bit", "vision tower rounded to 8-bit"]), OUT, "_vision")
print("saved", OUT)
