"""Command line of Teveration 1.

    python -m teveration download                                     fetch the model files of the release into model/
    python -m teveration verify                                       check every model file against manifest.json
    python -m teveration info                                         what is in the packs, bits per weight
    python -m teveration t2i "A lighthouse under a stormy sky." --seed 0 --out out
    python -m teveration i2i depth map.png --caption "A stack of pancakes." --out out
    python -m teveration i2i colorize photo.jpg --out out             (tasks: hed, depth, colorize, anime, ghibli, watercolor)
    python -m teveration dense room.png --out out                     segmentation, depth and surface normals
"""
import argparse
import hashlib
import json
import os
import sys
import urllib.request

MIRRORS = ("https://huggingface.co/DmitrofNET/Teveration-1/resolve/main/",
           "https://github.com/DmitrofNETDev/Teveration-1/releases/download/v1.0/")


def _fetch(name, path):
    """download one file, resuming a partial one; the mirrors are tried in order"""
    tmp, last = path + ".part", None
    for base in MIRRORS:
        try:
            have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
            req = urllib.request.Request(base + name, headers={"Range": f"bytes={have}-"} if have else {})
            with urllib.request.urlopen(req) as r, open(tmp, "ab" if have and r.status == 206 else "wb") as f:
                while True:
                    chunk = r.read(1 << 22)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(tmp, path)
            return
        except OSError as e:                          # includes HTTP errors: try the next mirror
            last = e
    sys.exit(f"could not download {name}: {last}")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _manifest(folder):
    return json.load(open(os.path.join(folder, "manifest.json")))


def download(a):
    """the five packs come from Hugging Face (or the GitHub release); the small files are in the repository's model/"""
    man = _manifest(a.model)
    for name, meta in man["files"].items():
        path = os.path.join(a.model, name)
        if os.path.exists(path) and os.path.getsize(path) == meta["bytes"]:
            continue
        if "/" in name:
            sys.exit(f"{path} is missing: it is part of the repository (model/{name})")
        print(f"{name}: {meta['bytes'] / 1e6:.0f} MB", flush=True)
        _fetch(name, path)
    verify(a)


def verify(a):
    man, bad = _manifest(a.model), 0
    for name, meta in man["files"].items():
        path = os.path.join(a.model, name)
        ok = os.path.exists(path) and os.path.getsize(path) == meta["bytes"] and _sha256(path) == meta["sha256"]
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {name}")
    print(f"{len(man['files']) - bad}/{len(man['files'])} files verified, {man['total_bytes'] / 1e9:.3f} GB")
    if bad:
        sys.exit(1)


def info(a):
    from .codec import PackReader
    from .runtime import FILES
    for f in FILES:
        pr = PackReader(os.path.join(a.model, f))
        by = {}
        for n in pr.names():
            e = pr.table[n]
            k = 1
            for d in e["shape"]:
                k *= d
            stored = sum(v.numel() * v.element_size() for v in pr.arrays(n).values())
            c = by.setdefault(e["enc"], [0, 0, 0])
            c[0] += 1
            c[1] += k
            c[2] += stored
        print(f"{f}  {os.path.getsize(pr.path) / 1e6:.0f} MB")
        for enc, (cnt, k, stored) in sorted(by.items(), key=lambda x: -x[1][2]):
            print(f"    {enc:4s} {cnt:5d} tensors {k / 1e6:9.1f} M weights {stored / 1e6:8.1f} MB  {8 * stored / max(k, 1):5.2f} bits/weight")


def _save(images, out, stem):
    from PIL import Image
    os.makedirs(out, exist_ok=True)
    for i, im in enumerate(images):
        path = os.path.join(out, f"{stem}_{i:03d}.png")
        Image.fromarray(im).save(path)
        print(path)


def t2i(a):
    from . import Teveration
    prompts = list(a.prompt)
    if a.prompts_file:
        prompts += [line.strip() for line in open(a.prompts_file, encoding="utf-8") if line.strip()]
    _save(Teveration(a.model, a.device).text_to_image(prompts, seed=a.seed), a.out, "t2i")


def i2i(a):
    import numpy as np

    from . import Teveration
    from .runtime import _HERE  # noqa: F401
    from jeveration.images import load_square, to_gray
    src = [load_square(f) for f in a.source]
    if a.task == "colorize":
        src = [to_gray(s) for s in src]
    tev = Teveration(a.model, a.device)
    _save(tev.image_to_image(np.stack(src), a.task, captions=[a.caption] * len(src), seed=a.seed), a.out, a.task)


def dense(a):
    import numpy as np
    from PIL import Image

    from . import Teveration
    from jeveration.dense import depth_view, normal_view, seg_view
    tev = Teveration(a.model, a.device)
    os.makedirs(a.out, exist_ok=True)
    for f in a.image:
        im = np.asarray(Image.open(f).convert("RGB"), dtype=np.uint8)
        p = tev.dense_predict(im[None])
        stem = os.path.join(a.out, os.path.splitext(os.path.basename(f))[0])
        Image.fromarray(seg_view(p["seg"][0].numpy().astype(np.uint8), im)).save(stem + "_seg.png")
        Image.fromarray(depth_view(p["depth"][0].numpy().astype(np.float32))).save(stem + "_depth.png")
        Image.fromarray(normal_view(p["normal"][0].numpy().astype(np.float32))).save(stem + "_normal.png")
        np.savez_compressed(stem + "_dense.npz", **{k: v[0].numpy() for k, v in p.items()})
        print(stem + "_{seg,depth,normal}.png")


def main():
    ap = argparse.ArgumentParser(prog="teveration", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="model", help="the model folder (default: model)")
    ap.add_argument("--device", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("download", "verify", "info"):
        sub.add_parser(name)
    p = sub.add_parser("t2i")
    p.add_argument("prompt", nargs="*")
    p.add_argument("--prompts-file", default="")
    p = sub.add_parser("i2i")
    p.add_argument("task", choices=("hed", "depth", "colorize", "anime", "ghibli", "watercolor"))
    p.add_argument("source", nargs="+")
    p.add_argument("--caption", default="")
    p = sub.add_parser("dense")
    p.add_argument("image", nargs="+")
    for name in ("t2i", "i2i", "dense"):
        sub.choices[name].add_argument("--seed", type=int, default=0)
        sub.choices[name].add_argument("--out", default="out")
    a = ap.parse_args()
    {"download": download, "verify": verify, "info": info, "t2i": t2i, "i2i": i2i, "dense": dense}[a.cmd](a)


if __name__ == "__main__":
    main()
