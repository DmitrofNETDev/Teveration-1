"""Benchmark Teveration 1 against the original Jeveration on every feature, from the released files.

    python benchmarks/run.py --sources D:/AI/jeveration --model model --out benchmarks/results

The original model is loaded from the source files (Qwen3.5-4B + jeveration.pt, LoRA merged), Teveration 1 from its packs
with the release runtime. Both answer the same requests with the same random states and sampling draws (see
teveration/evalkit.py); the pictures are rendered by each model's own decoders and scored against the original's.
A third row renders the ORIGINAL codes with Teveration's decoders: what the decoder and CLIP compression alone costs.

Writes metrics.json, RESULTS.md and the comparison sheets (t2i_*.jpg, i2i.jpg, dense.jpg).
"""
import argparse
import gc
import json
import os
import sys
import time

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "research"))

ORIG, TEV, DEC = "Jeveration (original)", "Teveration 1", "original codes, Teveration decoders"


def free():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def timed_forward(lab, n=8):
    """seconds per text-to-image forward pass at batch 1 (generator only), after one warm-up"""
    from teveration.evalkit import PROMPTS
    lab.logits(PROMPTS[:1], [0], batch=1)
    torch.cuda.synchronize()
    t0 = time.time()
    lab.logits(PROMPTS[:n], list(range(n)), batch=1)
    torch.cuda.synchronize()
    return (time.time() - t0) / n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", default=os.environ.get("TEVERATION_SOURCES", "sources"))
    ap.add_argument("--model", default="model")
    ap.add_argument("--out", default=os.path.join(REPO, "benchmarks", "results"))
    ap.add_argument("--seeds", type=int, default=2, help="seeds per text-to-image prompt")
    a = ap.parse_args()
    os.environ["TEVERATION_SOURCES"] = a.sources
    os.makedirs(a.out, exist_ok=True)
    from teveration.evalkit import FullEval, save_metrics
    from teveration.runtime import Generator, build_codec
    res, sysm = {}, {}

    # ---- the original --------------------------------------------------------------------------------------------------------
    from jevlab import JevLab
    t0 = time.time()
    lab = JevLab(visual=True)
    lab.model.head.to(torch.bfloat16)                    # as in the release runtime: the head runs inside autocast
    sysm[ORIG] = {"load_s": time.time() - t0}
    ev = FullEval(lab, os.path.join(REPO, "assets", "inputs"), clip=a.sources + "/models/clip", seeds=a.seeds)
    res[ORIG] = ev.collect()
    sysm[ORIG].update(s_per_forward=timed_forward(lab), vram_peak_gb=torch.cuda.max_memory_allocated() / 1e9)
    del lab.model, lab
    ev.lab = None
    free()

    # ---- Teveration 1 --------------------------------------------------------------------------------------------------------
    t0 = time.time()
    gen = Generator(a.model, "cuda")
    sysm[TEV] = {"load_s": time.time() - t0}
    ev.lab = gen
    res[TEV] = ev.collect()
    sysm[TEV].update(s_per_forward=timed_forward(gen), vram_peak_gb=torch.cuda.max_memory_allocated() / 1e9)
    del gen
    ev.lab = None
    free()

    # ---- rendering: each model with its own decoders ---------------------------------------------------------------------------
    from jeveration.tokenizer import ImageCodec
    m = a.sources + "/models/"
    codec = ImageCodec(m + "tatitok", m + "clip").to("cuda")
    codec.load_decoder(m + "official/source_decoder512.pt")
    codec.load_source_decoder(m + "official/source_decoder512.pt")
    ev.render(codec, res[ORIG])
    del codec
    free()
    codec = build_codec(a.model, "cuda")
    ev.render(codec, res[TEV])
    res[DEC] = ev.render(codec, {k: v for k, v in res[ORIG].items() if k.endswith("_codes")})
    del codec
    free()

    metrics = ev.score(res)
    man = json.load(open(os.path.join(a.model, "manifest.json")))
    orig_files = {"Qwen3.5-4B": m + "Qwen3.5-4B", "jeveration.pt": m + "official/jeveration.pt", "decoder512.pt": m + "official/decoder512.pt",
                  "source_decoder512.pt": m + "official/source_decoder512.pt", "CLIP ViT-L/14-336": m + "clip/open_clip_model.safetensors",
                  "TA-TiTok VQ-128": m + "tatitok/model.safetensors"}

    def size(p):
        if os.path.isdir(p):
            return sum(os.path.getsize(os.path.join(p, f)) for f in os.listdir(p) if f.endswith(".safetensors"))
        return os.path.getsize(p)
    sizes = {"original": {k: size(p) for k, p in orig_files.items()}, "teveration": {k: v["bytes"] for k, v in man["files"].items()}}
    sizes["original_total"], sizes["teveration_total"] = sum(sizes["original"].values()), man["total_bytes"]
    out = {"protocol": {"t2i_images": len(ev.t2i), "i2i_images": 8, "dense_images": 4, "gpu": torch.cuda.get_device_name(0),
                        "torch": torch.__version__}, "quality": metrics, "system": sysm, "sizes": sizes}
    save_metrics(out, os.path.join(a.out, "metrics.json"))
    ev.grids({ORIG: res[ORIG], TEV: res[TEV]}, a.out)
    torch.save({k: {kk: vv for kk, vv in v.items() if kk.endswith(("_codes", "_img"))} for k, v in res.items()}, os.path.join(a.out, "raw.pt"))
    write_report(out, os.path.join(a.out, "RESULTS.md"))
    print("saved", a.out)


def write_report(o, path):
    q, s, z = o["quality"], o["system"], o["sizes"]
    L = ["# Benchmark results", "",
         f"Measured on {o['protocol']['gpu']}, torch {o['protocol']['torch']}, with `benchmarks/run.py`. "
         f"{o['protocol']['t2i_images']} text-to-image pictures, {o['protocol']['i2i_images']} image-to-image pictures, "
         f"{o['protocol']['dense_images']} rooms for dense prediction. Every number compares against the original model's own output "
         "for the same request, random state and sampling draw; this is a small-sample fidelity check, not GenEval, DPG or NYUv2 ground truth.", "",
         "## Quality", "",
         "| | CLIP text score | T2I similarity to original (worst) | I2I similarity to original (worst) | Segmentation agreement | Depth difference | Normal difference |",
         "|---|---|---|---|---|---|---|"]
    for n, m in q.items():
        L.append(f"| {n} | {m.get('t2i_clip_text', float('nan')):.4f} | {m.get('t2i_clip_to_ref', float('nan')):.3f} ({m.get('t2i_clip_to_ref_min', float('nan')):.3f}) | "
                 f"{m.get('i2i_clip_to_ref', float('nan')):.3f} ({m.get('i2i_clip_to_ref_min', float('nan')):.3f}) | "
                 + (f"{100 * m['seg_agreement']:.1f}% | {100 * m['depth_rel_diff']:.1f}% | {m['normal_angle_deg']:.1f} deg |" if "seg_agreement" in m else "- | - | - |"))
    L += ["", "Pixel-level and code-level detail:", "", "| | T2I PSNR to original | I2I PSNR to original | T2I code KL | I2I code KL | T2I same codes | I2I same codes |", "|---|---|---|---|---|---|---|"]
    for n, m in q.items():
        f = lambda k, fmt, sc=1: (fmt.format(sc * m[k]) if k in m else "-")  # noqa: E731
        L.append(f"| {n} | {f('t2i_psnr_to_ref', '{:.1f} dB')} | {f('i2i_psnr_to_ref', '{:.1f} dB')} | {f('t2i_code_kl', '{:.3f}')} | {f('i2i_code_kl', '{:.3f}')} | "
                 f"{f('t2i_same_codes', '{:.0f}%', 100)} | {f('i2i_same_codes', '{:.0f}%', 100)} |")
    tev = q.get(TEV, {})
    if "i2i_per_task" in tev:
        L += ["", "Image-to-image per input (similarity to original, PSNR):", "", "| Input | Similarity | PSNR |", "|---|---|---|"]
        L += [f"| {k} | {v[0]:.3f} | {v[1]:.1f} dB |" for k, v in tev["i2i_per_task"].items()]
    L += ["", "## Size", "", "| Original stack | GB | | Teveration 1 | GB |", "|---|---|---|---|---|"]
    a, b = list(z["original"].items()), [(k, v) for k, v in z["teveration"].items() if v > 50e6]
    b.append(("tokenizer and configuration files", sum(v for v in z["teveration"].values() if v <= 50e6)))
    for i in range(max(len(a), len(b))):
        x, y = (a[i] if i < len(a) else ("", None)), (b[i] if i < len(b) else ("", None))
        L.append(f"| {x[0]} | {'' if x[1] is None else f'{x[1] / 1e9:.2f}'} | | {y[0]} | {'' if y[1] is None else f'{y[1] / 1e9:.2f}'} |")
    L.append(f"| **total** | **{z['original_total'] / 1e9:.2f}** | | **total** | **{z['teveration_total'] / 1e9:.2f}** |")
    L += ["", f"Teveration 1 is {z['original_total'] / z['teveration_total']:.1f}x smaller on disk.", "", "## Speed and memory", "",
          "| | Load time | Seconds per forward pass (batch 1) | Peak GPU memory, generator |", "|---|---|---|---|"]
    for n, m in s.items():
        L.append(f"| {n} | {m['load_s']:.0f} s | {m['s_per_forward']:.2f} | {m['vram_peak_gb']:.1f} GB |")
    L += ["", "Both run the same dense bfloat16 network at run time (PyTorch linear-attention path), so speed and memory match; the "
          "original is loaded here with its LoRA merged, which is what lets it fit a 12 GB card at all.", ""]
    open(path, "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
