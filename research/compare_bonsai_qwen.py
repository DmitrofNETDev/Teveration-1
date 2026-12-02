"""How far is the ternary Bonsai 2 4B backbone from the Qwen3.5-4B weights Jeveration's LoRA was trained on? (torch-free)

For sampled modules it reports, in the ORIGINAL basis:
  cos(Wb, Wq)            cosine between the Bonsai effective weight and the Qwen weight
  rel|Wb-Wq|             relative Frobenius distance
  rel|ptq-Wq|            the same for a plain round-to-ternary of Qwen in Bonsai's rotated basis (group 128, absmean scale)
  |BA| / |Wq|            size of Jeveration's LoRA update next to the base weight
  |Wb-Wq| / |BA|         base mismatch next to the LoRA update: >1 means the swap perturbs more than the whole adapter does
Also checks the linear-attention value-head order (out_proj input) by trying the grouped permutation.
"""
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from bonsai_np import BonsaiPack, SafeTensors, hadamard
from ptnp import open_pt

Q = __import__("os").environ.get("TEVERATION_SOURCES", "sources") + "/models/Qwen3.5-4B"
idx = json.load(open(Q + "/model.safetensors.index.json"))["weight_map"]
shards = {}


def qwen(name):
    f = idx[name]
    if f not in shards:
        shards[f] = SafeTensors(Q + "/" + f)
    return np.asarray(shards[f][name], dtype=np.float32)


pack = BonsaiPack(__import__("os").environ.get("TEVERATION_SOURCES", "sources") + "/models/bonsai2-4b/mlx-2bit")
ck = open_pt(__import__("os").environ.get("TEVERATION_SOURCES", "sources") + "/models/official/jeveration.pt")
H = hadamard(512) / np.sqrt(512)


def ptq_ternary(wq, signs):
    """round Qwen's weight to ternary in the rotated basis: W R^T, per-group-of-128 absmean scale, threshold 0.5*scale... """
    r = ((wq * signs[None, :]).reshape(wq.shape[0], -1, 512) @ H).reshape(wq.shape)        # W S H  (H symmetric, orthonormal)
    g = r.reshape(r.shape[0], -1, 128)
    s = np.abs(g).mean(-1, keepdims=True)
    t = np.clip(np.round(g / np.maximum(s, 1e-12)), -1, 1)
    # least-squares scale for the chosen trits
    s2 = (g * t).sum(-1, keepdims=True) / np.maximum((t * t).sum(-1, keepdims=True), 1)
    q = (t * s2).reshape(r.shape)
    return ((q.reshape(q.shape[0], -1, 512) @ H).reshape(q.shape)) * signs[None, :]


def fro(x):
    return float(np.sqrt((x.astype(np.float64) ** 2).sum()))


names = sorted(k for k in idx if k.startswith("model.language_model.layers."))
print("qwen tensors:", len(idx), "| example keys:", [k for k in idx if "layers.0." in k and "language_model" in k][:4])
rows = []
layers = [0, 3, 8, 15, 16, 19, 24, 31]
kinds = ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj",
         "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]
print(f"{'module':36s} {'cos(Wb,Wq)':>10s} {'rel|Wb-Wq|':>11s} {'rel|ptq-Wq|':>12s} {'|BA|/|Wq|':>10s} {'|Wb-Wq|/|BA|':>13s}")
for L in layers:
    for k in kinds:
        qn = f"model.language_model.layers.{L}.{k}.weight"
        if qn not in idx or os.path.exists(Q + "/" + idx[qn] + ".fastdl"):
            continue
        wq = qwen(qn)
        mod = f"language_model.model.layers.{L}.{k}"
        wb = pack.dense(mod)
        signs = np.asarray(pack.st[mod + ".signs"], dtype=np.float32)
        A, B = ck[f"ema/lm.layers.{L}.{k}.lora_A"], ck[f"ema/lm.layers.{L}.{k}.lora_B"]
        ba = B @ A
        nq, nd, nba = fro(wq), fro(wb - wq), fro(ba)
        cos = float((wb.astype(np.float64) * wq).sum() / (fro(wb) * nq))
        ptq = fro(ptq_ternary(wq, signs) - wq) / nq
        extra = ""
        if k == "linear_attn.out_proj":                       # value-head order check: 32 value heads in 16 key groups
            nv, nk, hd = 32, 16, 128
            perm = np.arange(nv * hd).reshape(nv // nk, nk, hd).transpose(1, 0, 2).reshape(-1)
            inv = np.argsort(perm)
            c1 = float((wb[:, perm].astype(np.float64) * wq).sum() / (fro(wb) * nq))
            c2 = float((wb[:, inv].astype(np.float64) * wq).sum() / (fro(wb) * nq))
            extra = f"   [value-head order: as stored {cos:.3f}, perm {c1:.3f}, inverse perm {c2:.3f}]"
        print(f"L{L:<2d} {k:32s} {cos:10.4f} {nd / nq:11.4f} {ptq:12.4f} {nba / nq:10.4f} {nd / nba:13.3f}{extra}", flush=True)
        rows.append({"layer": L, "kind": k, "cos": cos, "rel_diff": nd / nq, "rel_ptq": ptq, "ba_over_w": nba / nq, "diff_over_ba": nd / nba})
# the embedding: E = FWHT(Eq) * signs
eq_name = [k for k in idx if k.endswith("embed_tokens.weight")][0]
if os.path.exists(Q + "/" + idx[eq_name] + ".fastdl"):
    json.dump(rows, open(__import__("os").environ.get("TEVERATION_SOURCES", "sources") + "/work/bonsai_vs_qwen.json", "w"), indent=1)
    sys.exit("embedding shard not downloaded yet")
E = qwen(eq_name)[:20000]
t, s = pack.ternary("language_model.model.embed_tokens")
t, s = t[:20000], s[:20000]
eb = (t.reshape(t.shape[0], -1, 128).astype(np.float32) * s[..., None]).reshape(t.shape[0], -1)
eb = (eb.reshape(eb.shape[0], -1, 512) @ H).reshape(eb.shape) * np.asarray(pack.st["language_model.model.embed_tokens.signs"], dtype=np.float32)[None]
print(f"embed_tokens (first 20k rows): cos {float((eb.astype(np.float64) * E).sum() / (fro(eb) * fro(E))):.4f}  rel diff {fro(eb - E) / fro(E):.4f}")
# the tensors Bonsai keeps in full precision: are they Qwen's, untouched?
for k in ("linear_attn.in_proj_a.weight", "linear_attn.conv1d.weight", "linear_attn.A_log", "linear_attn.norm.weight", "input_layernorm.weight"):
    qn = f"model.language_model.layers.0.{k}"
    if qn in idx:
        a, b = qwen(qn), np.asarray(pack.st[f"language_model.model.layers.0.{k}"], dtype=np.float32)
        b = b.reshape(a.shape) if b.size == a.size else b
        print(f"full-precision L0 {k}: shapes {a.shape} {b.shape}  rel diff {fro(a - b) / max(fro(a), 1e-9):.4f}" if a.shape == b.shape else f"L0 {k}: shape differs {a.shape} {b.shape}")
json.dump(rows, open(__import__("os").environ.get("TEVERATION_SOURCES", "sources") + "/work/bonsai_vs_qwen.json", "w"), indent=1)
