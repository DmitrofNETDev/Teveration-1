"""Load time, speed and memory of the engine in a clean process (no PyTorch loaded). Prints one JSON object.

    python benchmarks/system.py --model gguf [--quality balanced] [--device auto|cpu] [--no-vision]

GPU memory is the growth of the card's used memory (nvidia-smi) from before the model is loaded to after every task has
run once; process RAM is the resident set at that point.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from teveration import Teveration  # noqa: E402

INPUTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "inputs")
PROMPTS = ["A lighthouse on a rocky cliff under a stormy sky.", "Two cats sitting on a green sofa.", "A bowl of ramen with a soft-boiled egg, top view.",
           "An oil painting of sunflowers in a blue ceramic vase, thick brush strokes."]


def gpu_mb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        return float(out.strip().splitlines()[0])
    except Exception:  # noqa: BLE001
        return float("nan")


def rss_gb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e9
    except ImportError:
        return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--quality", default="balanced")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    from PIL import Image
    g0 = gpu_mb()
    t0 = time.time()
    tev = Teveration(model=a.model, device=a.device, quality=a.quality, vision=not a.no_vision)
    r = {"quality": a.quality, "backend": tev.backend, "load_s": time.time() - t0}
    tev.text_to_image(PROMPTS[:1], seed=1)                       # the first call sets up the compute buffers
    r["gpu_gb_text_to_image"] = (gpu_mb() - g0) / 1024
    t0 = time.time()
    tev.text_to_image([PROMPTS[i % 4] for i in range(a.n)], seed=2)
    r["s_per_image"] = (time.time() - t0) / a.n
    if not a.no_vision:
        src = np.asarray(Image.open(os.path.join(INPUTS, "photo_boathouse.jpg")).convert("RGB"))
        tev.image_to_image(src, "anime", seed=3)
        t0 = time.time()
        tev.image_to_image(src, "anime", seed=4)
        r["s_per_i2i"] = time.time() - t0
        room = np.asarray(Image.open(os.path.join(INPUTS, "room_1.png")).convert("RGB"))
        tev.dense_predict(room)
        t0 = time.time()
        tev.dense_predict(room)
        r["s_per_dense"] = time.time() - t0
    r["gpu_gb"] = (gpu_mb() - g0) / 1024
    r["ram_gb"] = rss_gb()
    r["threads"] = (os.cpu_count() or 2) // 2
    print("RESULT " + json.dumps(r))


if __name__ == "__main__":
    main()
