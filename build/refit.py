"""Step 1 of the build: the re-fit bases U of the low-rank path, one per adapted matrix. Closed form, no gradient descent.

The original module is  y = (Wq + B A) x  (Qwen weight + Jeveration's rank-256 LoRA). On the ternary base T the same
output needs  y = T x + D x  with  D = B A + (Wq - T),  which is full rank: it now also carries what ternarization removed.
The best rank-r D' for the inputs the module really sees minimises  || (D - D') C^(1/2) ||_F  with  C = E[x x^T]  measured
on calibration prompts, and has the closed form

    D' = U_r U_r^T D,     U_r = top-r left singular vectors of  D C^(1/2).

This script measures C on 96 calibration prompts (disjoint from every evaluation prompt) with the ORIGINAL model and
writes U (rank 512, float16) per matrix. build/build.py then stores U and A = U^T D with 4-bit factors.

    python build/refit.py --sources sources        ->  <sources>/work/warm_U/<layer>.<kind>.npy"""
import argparse
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RMAX = 512
SUBJ = ["a red fox", "an old fisherman", "a steam locomotive", "a bowl of fruit", "a medieval castle", "a hummingbird", "a city street",
        "a mountain lake", "a ballerina", "a vintage motorcycle", "a field of lavender", "a robot gardener", "a sleeping cat",
        "a wooden sailboat", "a desert canyon", "a plate of sushi"]
STYLE = ["a detailed photograph of {} in soft morning light", "an oil painting of {}, thick brush strokes", "a watercolor of {} with bleeding edges",
         "{} at night under neon lights, cinematic", "a minimalist flat illustration of {}", "{} in heavy snow, wide shot"]
CAL = [st.format(su) + "." for su in SUBJ for st in STYLE]          # 96 prompts
CAL = [p[0].upper() + p[1:] for p in CAL]


def taps(layer):
    """{name of a shared input: (module to hook, the kinds of matrices that read this input)}"""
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
def fit_layer(lab, L, cache):
    """collect C for the four inputs of layer L on the original model, then U for each of its matrices -> files"""
    layer, cov, hooks = lab.model.lm.layers[L], {}, []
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
            if out_f <= in_f:                          # eigenvectors of D C D^T
                U = torch.linalg.eigh((D @ C) @ D.T)[1][:, -RMAX:].flip(1)
            else:                                      # the same through the smaller Gram matrix
                if S is None:
                    lam, V = torch.linalg.eigh(C)
                    S = (V * lam.clamp_min(0).sqrt()) @ V.T
                N = D @ S
                ev, V2 = torch.linalg.eigh(N.T @ N)
                V2, sig = V2[:, -RMAX:].flip(1), ev[-RMAX:].flip(0).clamp_min(1e-20).sqrt()
                U = (N @ V2) / sig
            np.save(f"{cache}/{L}.{kind}.npy", U.float().cpu().numpy().astype(np.float16))
            del U, D
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", default=os.environ.get("TEVERATION_SOURCES", "sources"))
    a = ap.parse_args()
    os.environ["TEVERATION_SOURCES"] = a.sources
    sys.path.insert(0, os.path.join(REPO, "research"))
    from jevlab import JevLab                           # the original model on a 12 GB card, LoRA merged
    cache = a.sources + "/work/warm_U"
    os.makedirs(cache, exist_ok=True)
    lab = JevLab()
    lab.model.head.to(torch.bfloat16)                   # frees about 1 GB for the statistics
    torch.cuda.empty_cache()
    for L in range(len(lab.model.lm.layers)):
        if not os.path.exists(f"{cache}/{L}.mlp.down_proj.npy"):
            fit_layer(lab, L, cache)
            print(f"layer {L} fitted", flush=True)


if __name__ == "__main__":
    main()
