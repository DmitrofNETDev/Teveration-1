"""Preview of the adapter warm start (plan stage 3a): re-fit the low-rank path to the ternary base WITHOUT gradient descent.

The reference module is  y = (Wq + B A) x.  On the ternary base the same output needs  y = Wb x + D x  with
D = B A + (Wq - Wb), which is full rank. The best rank-r D' for the inputs the module really sees minimises
|| (D - D') C^(1/2) ||_F  with C = E[x x^T] measured on calibration prompts, and has the closed form
D' = U_r U_r^T D,  U_r = top-r left singular vectors of D C^(1/2).

    python exp_warm.py            ->  work/exp_warm.json
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from jevlab import KINDS, PROMPTS, ROOT, JevLab, compare  # noqa: E402

OUT = ROOT + "/work/exp_warm.json"
CACHE = ROOT + "/work/warm_U"
os.makedirs(CACHE, exist_ok=True)
RMAX = 512

# calibration prompts: disjoint from the evaluation prompts
SUBJ = ["a red fox", "an old fisherman", "a steam locomotive", "a bowl of fruit", "a medieval castle", "a hummingbird", "a city street",
        "a mountain lake", "a ballerina", "a vintage motorcycle", "a field of lavender", "a robot gardener", "a sleeping cat",
        "a wooden sailboat", "a desert canyon", "a plate of sushi"]
STYLE = ["a detailed photograph of {} in soft morning light", "an oil painting of {}, thick brush strokes", "a watercolor of {} with bleeding edges",
         "{} at night under neon lights, cinematic", "a minimalist flat illustration of {}", "{} in heavy snow, wide shot"]
CAL = [st.format(su) + "." for i, su in enumerate(SUBJ) for j, st in enumerate(STYLE)]          # 96 prompts
CAL = [p[0].upper() + p[1:] for p in CAL]

lab = JevLab()
lab.model.head.to(torch.bfloat16)                     # frees about 1 GB for the statistics
torch.cuda.empty_cache()
lm = lab.model.lm
prompts = PROMPTS * 2
seeds = list(range(len(PROMPTS))) + [1000 + i for i in range(len(PROMPTS))]
ref = lab.logits(prompts, seeds)
results = json.load(open(OUT)) if os.path.exists(OUT) else {}


def record(name, t0):
    kl, top1 = compare(ref, lab.logits(prompts, seeds))
    results[name] = {"kl": float(kl.mean()), "kl_max": float(kl.max()), "top1": float(top1.mean())}
    print(f"{name:62s} KL {kl.mean():8.4f} (max {kl.max():7.3f})  top-1 {100 * top1.mean():5.1f}%   {time.time() - t0:.0f}s", flush=True)
    json.dump(results, open(OUT, "w"), indent=1)


# ---- inputs of every adapted module, by the module that sees them first --------------------------------------------------------
def taps(layer):
    """{name of the shared input: (module to hook, kinds reading that input)}"""
    if hasattr(layer, "linear_attn"):
        return {"attn_in": (layer.linear_attn.in_proj_qkv, ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"]),
                "attn_out": (layer.linear_attn.out_proj, ["linear_attn.out_proj"]),
                "mlp_in": (layer.mlp.gate_proj, ["mlp.gate_proj", "mlp.up_proj"]),
                "mlp_down": (layer.mlp.down_proj, ["mlp.down_proj"])}
    return {"attn_in": (layer.self_attn.q_proj, ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]),
            "attn_out": (layer.self_attn.o_proj, ["self_attn.o_proj"]),
            "mlp_in": (layer.mlp.gate_proj, ["mlp.gate_proj", "mlp.up_proj"]),
            "mlp_down": (layer.mlp.down_proj, ["mlp.down_proj"])}


@torch.no_grad()
def fit_layer(L):
    """collect C for the four inputs of layer L on the reference model, then U_r for each of its modules -> files"""
    layer, cov, hooks = lm.layers[L], {}, []
    for name, (mod, _) in taps(layer).items():
        def pre(m, args, name=name):
            x = args[0].detach().float().reshape(-1, args[0].shape[-1])
            cov[name] = cov.get(name, 0) + x.T @ x
        hooks.append(mod.register_forward_pre_hook(pre))
    for i, p in enumerate(CAL):                        # batch 1: no padding positions in the statistics
        lab.logits([p], [5000 + i], batch=1)
    for h in hooks:
        h.remove()
    for name, (_, kinds) in taps(layer).items():
        C = cov.pop(name).double()
        C = C / C.diagonal().mean()
        S = None
        for kind in kinds:
            wq = torch.from_numpy(np.ascontiguousarray(lab.qw[f"model.language_model.layers.{L}.{kind}.weight"])).to(lab.dev, torch.float32)
            D = (lab.lora_delta(L, kind) + wq - lab.bonsai_dense(L, kind)).double()
            del wq
            out_f, in_f = D.shape
            if out_f > in_f and S is None:
                lam, V = torch.linalg.eigh(C)
                S = (V * lam.clamp_min(0).sqrt()) @ V.T
                del V
            for suffix, weighted in (("", True), (".free", False)):      # data-aware, and the data-free choice (C = I)
                if out_f <= in_f:
                    G = ((D @ C) @ D.T) if weighted else (D @ D.T)
                    U = torch.linalg.eigh(G)[1][:, -RMAX:].flip(1)
                    del G
                else:
                    N = (D @ S) if weighted else D
                    ev, V2 = torch.linalg.eigh(N.T @ N)
                    V2, sig = V2[:, -RMAX:].flip(1), ev[-RMAX:].flip(0).clamp_min(1e-20).sqrt()
                    U = (N @ V2) / sig
                    del N, V2
                np.save(f"{CACHE}/{L}.{kind}{suffix}.npy", U.float().cpu().numpy().astype(np.float16))
                del U
            del D
        del C, S
        torch.cuda.empty_cache()


t0 = time.time()
todo = [L for L in range(len(lm.layers)) if not os.path.exists(f"{CACHE}/{L}.mlp.down_proj.npy")]
for L in todo:                                         # the reference model stays loaded while the statistics are taken
    fit_layer(L)
    print(f"layer {L} fitted  ({time.time() - t0:.0f}s, GPU peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB)", flush=True)


def warm(rank, suffix=""):
    def f(L, kind, wb):                                # wb: the Bonsai weight (no LoRA added)
        wq = torch.from_numpy(np.ascontiguousarray(lab.qw[f"model.language_model.layers.{L}.{kind}.weight"])).to(lab.dev, torch.float32)
        D = lab.lora_delta(L, kind) + wq - wb
        U = torch.from_numpy(np.load(f"{CACHE}/{L}.{kind}{suffix}.npy")[:, :rank].astype(np.float32)).to(lab.dev)
        return wb + U @ (U.T @ D)
    return f


for name, kw in [
    ("bonsai + original LoRA (no re-fit)", dict(base="bonsai")),
    ("bonsai + data-free re-fit, rank 256", dict(base="bonsai", lora=False, custom=warm(256, ".free"))),
    ("bonsai + data-aware re-fit, rank 256", dict(base="bonsai", lora=False, custom=warm(256))),
    ("bonsai + data-aware re-fit, rank 384", dict(base="bonsai", lora=False, custom=warm(384))),
    ("bonsai + data-aware re-fit, rank 512", dict(base="bonsai", lora=False, custom=warm(512))),
    ("bonsai + data-aware re-fit, rank 256, bonsai embedding too", dict(base="bonsai", lora=False, embed=True, custom=warm(256))),
]:
    t1 = time.time()
    lab.set_base(verbose=False, **kw)
    record(name, t1)
print("done")
