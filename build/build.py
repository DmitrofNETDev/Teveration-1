"""Build the Teveration 1 model folder from the public source models. No training: every step is a closed-form computation.

    python build/build.py --sources D:/AI/jeveration --out model

Sources (build/SOURCES.md lists the repositories and revisions; build/fastdl.py downloads them):

    <sources>/models/Qwen3.5-4B            the original backbone: small full-precision tensors, vision tower, reference weights
    <sources>/models/bonsai2-4b/mlx-2bit   PrismML Ternary Bonsai 2 4B: the ternary matrices and the ternary embedding
    <sources>/models/official              jeveration.pt, source_decoder512.pt
    <sources>/models/tatitok, clip         codebook + decoder configuration, CLIP text tower
    <sources>/work/warm_U                  the re-fit bases written by build/refit.py

What is written (see docs/FORMAT.md):

    backbone.safetensors   200 ternary matrices and the ternary token embedding (1.6 bits per weight) + Qwen's small tensors (f16)
    adapter.safetensors    per matrix a rank-512 low-rank path U A, both factors 4-bit:  W = T + U A
    head.safetensors       the image head (large matrices 4-bit rotated), decision-token inputs, dense heads (f16)
    vision.safetensors     Qwen's vision tower, 8-bit
    codec.safetensors      source decoder 8-bit (it also serves as the plain decoder), CLIP text tower 4-bit rotated, codebook
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sources import KINDS, BonsaiSource, QwenSource  # noqa: E402

from teveration.codec import PackWriter, decode, encode_f16, encode_raw, encode_uniform, ternary_arrays  # noqa: E402

LM = "model.language_model."
QWEN_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja",
              "preprocessor_config.json", "video_preprocessor_config.json")


def small(w):
    """a tensor kept in floating point: half precision when it fits, otherwise as it is"""
    if not w.is_floating_point() or not torch.isfinite(w).all() or float(w.abs().max()) > 6.0e4:
        return encode_raw(w if not w.is_floating_point() else w.float())
    return encode_f16(w)


def save(writer, out, name, t0):
    path = writer.save(os.path.join(out, name))
    print(f"  {name:24s} {os.path.getsize(path) / 1e9:6.3f} GB   ({time.time() - t0:.0f}s)", flush=True)


def build_backbone(a, dev):
    qw, bonsai, t0 = QwenSource(a.qwen), BonsaiSource(a.bonsai), time.time()
    base = PackWriter({"ternary": "prism-ml/Ternary-Bonsai-2-4B (MLX 2-bit pack)", "small": "Qwen/Qwen3.5-4B"})
    adapter = PackWriter({"rank": a.rank, "fit": "closed form, D' = U U^T (B A + Wq - T), U from build/refit.py", "bits": 4})
    ck = torch.load(a.ckpt, map_location="cpu", mmap=True, weights_only=True)["ema"]
    names = [n[len(LM):] for n in qw.names() if n.startswith(LM)]
    matrices = {f"layers.{L}.{k}.weight" for L in range(64) for k in KINDS}
    for i, rel in enumerate(names):
        if rel == "embed_tokens.weight" or rel in matrices:
            stem = rel[:-len(".weight")]
            enc = ternary_arrays(*bonsai.ternary("language_model.model." + stem, dev))
            base.add(rel, enc)
            if rel in matrices:
                L, kind = stem.split(".", 2)[1:]
                wb = decode({k: v.to(dev) for k, v in enc[0].items()}, enc[1], dev)
                D = ck[f"lm.{stem}.lora_B"].to(dev, torch.float32) @ ck[f"lm.{stem}.lora_A"].to(dev, torch.float32)
                D += qw.get(LM + rel).to(dev, torch.float32) - wb
                U = torch.from_numpy(np.load(f"{a.refit}/{L}.{kind}.npy")[:, :a.rank].astype(np.float32)).to(dev)
                adapter.add(stem + ".U", encode_uniform(U, 4))
                adapter.add(stem + ".A", encode_uniform(U.T @ D, 4))
                del wb, D, U
        else:
            base.add(rel, small(qw.get(LM + rel)))
        if i % 100 == 0:
            print(f"  backbone {i}/{len(names)}  ({time.time() - t0:.0f}s)", flush=True)
    save(base, a.out, "backbone.safetensors", t0)
    save(adapter, a.out, "adapter.safetensors", t0)
    # the vision tower
    t0, vis = time.time(), PackWriter({"source": "Qwen/Qwen3.5-4B vision tower", "bits": 8})
    for n in qw.names():
        if n.startswith("model.visual."):
            w, rel = qw.get(n), n[len("model.visual."):]
            vis.add(rel, encode_uniform(w.to(dev), 8) if rel.startswith("blocks.") and w.dim() == 2 and w.numel() >= 500_000 else small(w))
    save(vis, a.out, "vision.safetensors", t0)
    return ck


def build_head(a, dev, ck):
    t0, head = time.time(), PackWriter({"source": "Jeveration jeveration.pt (ema), without the LoRA factors"})
    full = torch.load(a.ckpt, map_location="cpu", mmap=True, weights_only=True)
    for n, w in ck.items():
        if n.endswith((".lora_A", ".lora_B")):
            continue
        big = n.startswith("head.blocks.") and ".ada" not in n and w.dim() == 2 and w.numel() > 3e6
        head.add(n, encode_uniform(w.to(dev), 4, rotate=True) if big else small(w))
    head.add("lat_mean", encode_raw(full["lat_mean"].float()))
    head.add("lat_std", encode_raw(full["lat_std"].float()))
    save(head, a.out, "head.safetensors", t0)


def build_codec(a, dev):
    import open_clip
    from safetensors import safe_open
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "teveration", "third_party", "Jeveration"))
    from jeveration import config
    t0, pack = time.time(), PackWriter({"decoder": "Jeveration source_decoder512.pt", "clip": "CLIP ViT-L/14-336 text tower",
                                        "codebook": "TA-TiTok VQ-128"})
    sd = torch.load(a.decoder, map_location="cpu", mmap=True, weights_only=True)
    sd = sd.get("ema_plain", sd)
    for k, w in sd.items():
        big = k.startswith("transformer.") and w.dim() == 2 and w.numel() >= 500_000
        pack.add("decoder." + k, encode_uniform(w.to(dev), 8) if big else small(w))
    clip = open_clip.create_model(config.CLIP_ARCH, force_quick_gelu=True, pretrained=os.path.join(a.clip, "open_clip_model.safetensors"))
    del clip.visual
    for k, w in clip.state_dict().items():
        big = (k.startswith("transformer.") and w.dim() == 2 and w.numel() >= 400_000) or k == "token_embedding.weight"
        pack.add("clip." + k, encode_uniform(w.to(dev), 4, rotate=True) if big else small(w))
    with safe_open(os.path.join(a.tatitok, "model.safetensors"), "pt") as f:
        pack.add("codebook", encode_raw(f.get_tensor("quantize.embedding.weight").float()))
    save(pack, a.out, "codec.safetensors", t0)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sources", default=os.environ.get("TEVERATION_SOURCES", "sources"))
    p.add_argument("--out", default="model")
    p.add_argument("--rank", type=int, default=512)
    p.add_argument("--only", default="", help="comma list of backbone,head,codec (default: all)")
    a = p.parse_args()
    m = a.sources + "/models/"
    a.qwen, a.bonsai, a.ckpt = m + "Qwen3.5-4B", m + "bonsai2-4b/mlx-2bit", m + "official/jeveration.pt"
    a.decoder, a.tatitok, a.clip, a.refit = m + "official/source_decoder512.pt", m + "tatitok", m + "clip", a.sources + "/work/warm_U"
    os.makedirs(a.out + "/qwen", exist_ok=True)
    os.makedirs(a.out + "/tatitok", exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    only = set(filter(None, a.only.split(",")))
    with torch.no_grad():
        if not only or "backbone" in only:
            ck = build_backbone(a, dev)
        else:
            ck = torch.load(a.ckpt, map_location="cpu", mmap=True, weights_only=True)["ema"]
        if not only or "head" in only:
            build_head(a, dev, ck)
        if not only or "codec" in only:
            build_codec(a, dev)
    for f in QWEN_FILES:
        shutil.copyfile(os.path.join(a.qwen, f), os.path.join(a.out, "qwen", f))
    shutil.copyfile(os.path.join(a.tatitok, "config.json"), os.path.join(a.out, "tatitok", "config.json"))
    files = {}
    for root, _, fs in os.walk(a.out):
        for f in sorted(fs):
            if f != "manifest.json":
                path = os.path.join(root, f)
                files[os.path.relpath(path, a.out).replace("\\", "/")] = {"bytes": os.path.getsize(path), "sha256": sha256(path)}
    total = sum(v["bytes"] for v in files.values())
    json.dump({"name": "Teveration 1", "version": "1.0", "total_bytes": total, "rank": a.rank, "files": files},
              open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    print(f"total {total / 1e9:.3f} GB -> {a.out}")


if __name__ == "__main__":
    main()
