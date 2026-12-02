"""Normalisation gains and state-path tensors: Bonsai 2 4B against Qwen3.5-4B (torch-free)."""
import json
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from bonsai_np import BonsaiPack, SafeTensors

Q = __import__("os").environ.get("TEVERATION_SOURCES", "sources") + "/models/Qwen3.5-4B"
idx = json.load(open(Q + "/model.safetensors.index.json"))["weight_map"]
sh = {}


def qwen(n):
    f = idx[n]
    if f not in sh:
        sh[f] = SafeTensors(Q + "/" + f)
    return np.asarray(sh[f][n], dtype=np.float32)


p = BonsaiPack(__import__("os").environ.get("TEVERATION_SOURCES", "sources") + "/models/bonsai2-4b/mlx-2bit")
print("layer norm                              qwen mean/std     bonsai mean/std   corr   ratio b/q: median (p5..p95)   rel diff")
for L in (0, 1, 3, 8, 15, 16, 24, 31):
    for nm in ("input_layernorm.weight", "post_attention_layernorm.weight"):
        a = qwen(f"model.language_model.layers.{L}.{nm}")
        b = np.asarray(p.st[f"language_model.model.layers.{L}.{nm}"], dtype=np.float32)
        r = b / a
        print(f"L{L:<3d} {nm:32s} {a.mean():7.3f}/{a.std():6.3f}  {b.mean():7.3f}/{b.std():6.3f}  {np.corrcoef(a, b)[0, 1]:5.2f}   "
              f"{np.median(r):6.3f} ({np.percentile(r, 5):.2f}..{np.percentile(r, 95):.2f})   {np.linalg.norm(a - b) / np.linalg.norm(a):.3f}")
a = qwen("model.language_model.norm.weight")
b = np.asarray(p.st["language_model.model.norm.weight"], dtype=np.float32)
print(f"final norm: qwen {a.mean():.3f}/{a.std():.3f}  bonsai {b.mean():.3f}/{b.std():.3f}  corr {np.corrcoef(a, b)[0, 1]:.2f}  rel diff {np.linalg.norm(a - b) / np.linalg.norm(a):.3f}")
for L in (0, 8, 16, 24):
    for nm in ("linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight", "linear_attn.conv1d.weight", "linear_attn.A_log", "linear_attn.dt_bias", "linear_attn.norm.weight"):
        a = qwen(f"model.language_model.layers.{L}.{nm}")
        b = np.asarray(p.st[f"language_model.model.layers.{L}.{nm}"], dtype=np.float32).reshape(a.shape)
        print(f"L{L:<3d} {nm:32s} rel diff {np.linalg.norm(a - b) / np.linalg.norm(a):.3f}   cos {float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b))):.3f}")
for L in (3, 15, 31):
    for nm in ("self_attn.q_norm.weight", "self_attn.k_norm.weight"):
        a = qwen(f"model.language_model.layers.{L}.{nm}")
        b = np.asarray(p.st[f"language_model.model.layers.{L}.{nm}"], dtype=np.float32)
        print(f"L{L:<3d} {nm:32s} rel diff {np.linalg.norm(a - b) / np.linalg.norm(a):.3f}")
