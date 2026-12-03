"""Benchmark Teveration 1 (the GGUF files, run by the engine) against the original Jeveration on every feature.

    python benchmarks/run.py --sources D:/AI/jeveration --model gguf --out benchmarks/results

The original model is loaded in PyTorch from the source files (Qwen3.5-4B + jeveration.pt, LoRA merged). Teveration runs
in its engine through the Python binding. Both answer the same requests with the SAME random state and the same sampling
draw per code position (benchmarks/evalkit.py), so two models differ only where their code distributions differ; every
picture is rendered by its own model's decoder and scored against the original's picture.

Rows: the three adapter precisions (small, balanced, high), and "original codes, Teveration decoder" (what the decoder
and CLIP quantization alone costs). Also measured: load time, seconds per picture, GPU memory, and the same on the CPU.

Writes metrics.json, RESULTS.md and the comparison sheets (t2i_*.jpg, i2i.jpg, dense.jpg).
"""
import argparse
import gc
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "research"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ORIG, DEC = "Jeveration (original)", "original codes, Teveration decoder"
NAMES = {"small": "Teveration 1 small", "balanced": "Teveration 1 balanced", "high": "Teveration 1 high"}


def gpu_used_mb():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return float(out.strip().splitlines()[0])


def rss_gb():
    import psutil
    return psutil.Process().memory_info().rss / 1e9


def free():
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", default=os.environ.get("TEVERATION_SOURCES", "sources"))
    ap.add_argument("--model", default=None, help="folder with the GGUF files (default: download)")
    ap.add_argument("--out", default=os.path.join(REPO, "benchmarks", "results"))
    ap.add_argument("--seeds", type=int, default=2, help="seeds per text-to-image prompt")
    ap.add_argument("--qualities", default="small,balanced,high")
    a = ap.parse_args()
    os.environ["TEVERATION_SOURCES"] = a.sources
    os.makedirs(a.out, exist_ok=True)
    from evalkit import I2I, FullEval, draw, save_metrics
    from teveration import ADAPTERS, GGUF, Teveration
    res, sysm = {}, {}
    m = a.sources + "/models/"

    # ---- the original: codes, maps, and the random states both models will share ---------------------------------------------
    from jevlab import JevLab
    from jeveration.pipeline import i2i_texts
    from jeveration.random_state import sample_random_state
    base_gpu = gpu_used_mb()
    t0 = time.time()
    lab = JevLab(visual=True)
    lab.model.head.to(torch.bfloat16)
    sysm[ORIG] = {"load_s": time.time() - t0}
    ev = FullEval(lab, os.path.join(REPO, "assets", "inputs"), clip=a.sources + "/models/clip", seeds=a.seeds)
    res[ORIG] = ev.collect()

    def states(seeds):
        st, ks = [], []
        for s in seeds:
            g = torch.Generator(device=lab.dev).manual_seed(int(s))
            x, t = sample_random_state(lab.model.mask_emb, lab.model.codebook_std, 1, g)
            st.append(x[0].float().cpu().numpy())
            ks.append(int(round(float(t) * 128)))
        return np.stack(st), np.array(ks)
    t2i_state, t2i_k = states([s for _, s in ev.t2i])
    i2i_state, i2i_k = states([200 + i for i in range(len(I2I))])
    torch.cuda.synchronize()
    t0 = time.time()
    lab.logits([p for p, _ in ev.t2i[:8]], list(range(8)), batch=1)
    torch.cuda.synchronize()
    sysm[ORIG].update(s_per_forward=(time.time() - t0) / 8, gpu_gb=(torch.cuda.max_memory_allocated()) / 1e9, note="generator only, PyTorch, LoRA merged")
    del lab.model, lab
    ev.lab = None
    free()
    from jeveration.tokenizer import ImageCodec
    codec = ImageCodec(m + "tatitok", m + "clip").to("cuda")
    codec.load_decoder(m + "official/source_decoder512.pt")
    codec.load_source_decoder(m + "official/source_decoder512.pt")
    ev.render(codec, res[ORIG])
    del codec
    free()
    time.sleep(2)
    base_gpu = gpu_used_mb()

    # ---- Teveration, through the engine ------------------------------------------------------------------------------------
    prompts = [p for p, _ in ev.t2i]
    dec_texts = [i2i_texts(task, cap, 0)[1] for _, task, cap in I2I]

    def run_engine(quality, device="auto"):
        t0 = time.time()
        tev = Teveration(model=a.model, device=device, quality=quality)
        stats = {}
        r = {}
        _, lg = tev.text_to_image(prompts, state=t2i_state, k_masked=t2i_k, return_logits=True, decode=False)
        r["t2i_logits"] = torch.from_numpy(lg)
        r["t2i_codes"] = torch.stack([draw(l, s) for l, (_, s) in zip(r["t2i_logits"], ev.t2i)])
        r["t2i_img"] = tev.decode(r["t2i_codes"].numpy(), prompts)
        il, ic, ii = [], [], []
        for i, (_, task, cap) in enumerate(I2I):
            _, lg = tev.image_to_image(ev.sources[i][None], task, captions=[cap], state=i2i_state[i:i + 1], k_masked=i2i_k[i:i + 1], return_logits=True, decode=False)
            l = torch.from_numpy(lg[0])
            c = draw(l, 500 + i)
            il.append(l)
            ic.append(c)
            ii.append(tev.decode(c[None].numpy(), [dec_texts[i]], sources=ev.sources[i][None], task=task, captions=[cap])[0])
        r["i2i_logits"], r["i2i_codes"], r["i2i_img"] = torch.stack(il), torch.stack(ic), np.stack(ii)
        r["dense"] = []
        for room in ev.rooms:
            d = tev.dense_predict(room)
            r["dense"].append({"seg": torch.from_numpy(d["seg"][0].astype(np.int64)), "depth": torch.from_numpy(d["depth"][0]), "normal": torch.from_numpy(d["normal"][0])})
        return tev, r, stats

    for q in a.qualities.split(","):
        tev, res[NAMES[q]], _ = run_engine(q)
        if q == a.qualities.split(",")[-1] or q == "balanced":
            res[DEC] = {"t2i_codes": res[ORIG]["t2i_codes"], "i2i_codes": res[ORIG]["i2i_codes"],
                        "t2i_img": tev.decode(res[ORIG]["t2i_codes"].numpy(), prompts),
                        "i2i_img": np.stack([tev.decode(res[ORIG]["i2i_codes"][i:i + 1].numpy(), [dec_texts[i]], sources=ev.sources[i][None], task=I2I[i][1], captions=[I2I[i][2]])[0]
                                             for i in range(len(I2I))])}
        tev.close()
        del tev
        time.sleep(2)

    # speed and memory: each configuration in a process of its own, without PyTorch in it (benchmarks/system.py)
    def system(*extra):
        cmd = [sys.executable, os.path.join(REPO, "benchmarks", "system.py")] + (["--model", a.model] if a.model else []) + list(extra)
        for attempt in range(2):
            p = subprocess.run(cmd, capture_output=True, text=True)
            line = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
            if line:
                return json.loads(line[-1][7:])
            print(f"benchmarks/system.py {' '.join(extra)} failed (exit {p.returncode}): {p.stderr[-600:]}", flush=True)
        return {}
    for q in a.qualities.split(","):
        sysm[NAMES[q]] = system("--quality", q)
        print(NAMES[q], sysm[NAMES[q]], flush=True)
    sysm["Teveration 1 balanced, text-to-image only"] = system("--no-vision")
    sysm["Teveration 1 balanced, CPU only"] = system("--device", "cpu", "--n", "2")
    print("CPU", sysm["Teveration 1 balanced, CPU only"], flush=True)

    ev.dev = torch.device("cuda")
    metrics = ev.score(res)
    from teveration.engine import find_model
    folders = {q: find_model(a.model, True, q) for q in ADAPTERS}          # the parts of each quality (unpacked one-file models)
    size = lambda f: next(os.path.getsize(os.path.join(d, f)) for d in folders.values() if os.path.exists(os.path.join(d, f)))  # noqa: E731
    common = sum(size(f) for f in GGUF.values())
    orig_files = {"Qwen3.5-4B": m + "Qwen3.5-4B", "jeveration.pt": m + "official/jeveration.pt", "decoder512.pt": m + "official/decoder512.pt",
                  "source_decoder512.pt": m + "official/source_decoder512.pt", "CLIP ViT-L/14-336": m + "clip/open_clip_model.safetensors",
                  "TA-TiTok VQ-128": m + "tatitok/model.safetensors"}

    def osize(p):
        return sum(os.path.getsize(os.path.join(p, f)) for f in os.listdir(p) if f.endswith(".safetensors")) if os.path.isdir(p) else os.path.getsize(p)
    sizes = {"original": {k: osize(p) for k, p in orig_files.items()}, "files": {f: size(f) for f in list(GGUF.values()) + list(ADAPTERS.values())},
             "totals": {NAMES[q]: common + size(ADAPTERS[q]) for q in ADAPTERS}}
    sizes["original_total"] = sum(sizes["original"].values())
    out = {"protocol": {"t2i_images": len(ev.t2i), "i2i_images": len(I2I), "dense_images": len(ev.rooms), "gpu": torch.cuda.get_device_name(0)},
           "quality": metrics, "system": sysm, "sizes": sizes}
    save_metrics(out, os.path.join(a.out, "metrics.json"))
    show = {ORIG: res[ORIG]}
    show.update({NAMES[q]: res[NAMES[q]] for q in a.qualities.split(",") if q in ("balanced",)} or {NAMES[a.qualities.split(",")[0]]: res[NAMES[a.qualities.split(",")[0]]]})
    ev.grids(show, a.out)
    ev.grids({k: v for k, v in res.items() if k != DEC}, os.path.join(a.out, "all_variants"))
    write_report(out, os.path.join(a.out, "RESULTS.md"))
    print("saved", a.out)


def write_report(o, path):
    q, s, z = o["quality"], o["system"], o["sizes"]
    P = o["protocol"]
    L = ["# Benchmark results", "",
         f"Measured on {P['gpu']} with `benchmarks/run.py`: {P['t2i_images']} text-to-image pictures, {P['i2i_images']} image-to-image pictures, "
         f"{P['dense_images']} rooms for dense prediction. Teveration runs in its engine from the released GGUF files; the original runs in PyTorch. "
         "Every number compares against the original model's own output for the same request, random state and sampling draw. "
         "This is a small-sample fidelity check, not GenEval, DPG or NYUv2 ground truth.", "",
         "## Quality", "",
         "| | Size | CLIP text score | T2I similarity to original (worst) | I2I similarity to original (worst) | Segmentation agreement | Depth difference | Normal difference |",
         "|---|---|---|---|---|---|---|---|"]
    for n, m in q.items():
        size = z["original_total"] if n.startswith("Jeveration") else z["totals"].get(n)
        L.append(f"| {n} | {f'{size / 1e9:.2f} GB' if size else ''} | {m.get('t2i_clip_text', float('nan')):.4f} | {m.get('t2i_clip_to_ref', float('nan')):.3f} ({m.get('t2i_clip_to_ref_min', float('nan')):.3f}) | "
                 f"{m.get('i2i_clip_to_ref', float('nan')):.3f} ({m.get('i2i_clip_to_ref_min', float('nan')):.3f}) | "
                 + (f"{100 * m['seg_agreement']:.1f}% | {100 * m['depth_rel_diff']:.1f}% | {m['normal_angle_deg']:.1f} deg |" if "seg_agreement" in m else "- | - | - |"))
    L += ["", "Pixel-level and code-level detail:", "", "| | T2I PSNR to original | I2I PSNR to original | T2I code KL | I2I code KL | T2I same codes | I2I same codes |", "|---|---|---|---|---|---|---|"]
    for n, m in q.items():
        f = lambda k, fmt, sc=1: (fmt.format(sc * m[k]) if k in m else "-")  # noqa: E731
        L.append(f"| {n} | {f('t2i_psnr_to_ref', '{:.1f} dB')} | {f('i2i_psnr_to_ref', '{:.1f} dB')} | {f('t2i_code_kl', '{:.3f}')} | {f('i2i_code_kl', '{:.3f}')} | "
                 f"{f('t2i_same_codes', '{:.0f}%', 100)} | {f('i2i_same_codes', '{:.0f}%', 100)} |")
    L += ["", "## Speed and memory", "", "| | Runs on | Load | Text-to-image | Image-to-image | Dense prediction | GPU memory | Process RAM |", "|---|---|---|---|---|---|---|---|"]
    for n, m in s.items():
        if n.startswith("Jeveration"):
            L.append(f"| {n} | PyTorch, CUDA | {m['load_s']:.0f} s | {m['s_per_forward']:.2f} s (generator only) | | | {m['gpu_gb']:.1f} GB (generator only) | |")
        elif not m:
            L.append(f"| {n} | not measured | | | | | | |")
        else:
            g = lambda k, fmt: (fmt.format(m[k]) if k in m else "")  # noqa: E731
            gpu = "" if m.get("backend") == "CPU" else g("gpu_gb", "{:.1f} GB")
            L.append(f"| {n} | engine, {m.get('backend', '')} | {g('load_s', '{:.1f} s')} | {g('s_per_image', '{:.2f} s per picture')} | {g('s_per_i2i', '{:.2f} s')} | {g('s_per_dense', '{:.2f} s')} | "
                     f"{gpu} | {g('ram_gb', '{:.1f} GB')} |")
    L += ["", "Teveration's times are complete pictures (backbone, head and decoder), measured in a process without PyTorch (`benchmarks/system.py`). "
          "GPU memory is the growth of the card's used memory from before loading to after every task has run, read from nvidia-smi. "
          "Dense prediction is three backbone passes (segmentation, depth, normals). The CPU row used half the logical cores.", "",
          "## Size", "", "| Original stack | GB | | Teveration 1 file | GB |", "|---|---|---|---|---|"]
    a, b = list(z["original"].items()), list(z["files"].items())
    for i in range(max(len(a), len(b))):
        x, y = (a[i] if i < len(a) else ("", None)), (b[i] if i < len(b) else ("", None))
        L.append(f"| {x[0]} | {'' if x[1] is None else f'{x[1] / 1e9:.2f}'} | | {y[0]} | {'' if y[1] is None else f'{y[1] / 1e9:.2f}'} |")
    L.append(f"| **total** | **{z['original_total'] / 1e9:.2f}** | | **backbone + image + mmproj + one adapter** | " + " / ".join(f"**{v / 1e9:.2f}**" for v in z["totals"].values()) + " |")
    L.append("")
    open(path, "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
