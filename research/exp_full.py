"""Image-level comparison of backbone variants on EVERY task: text-to-image, image-to-image (edges, depth, colorize, three
styles) and dense prediction (segmentation, depth, normals). The same prompts, sources and random draws go through each
variant; the released decoders render the pictures; each variant is scored against the reference pictures and maps.

Outputs (work/full/): grid_t2i.jpg, grid_i2i.jpg, grid_dense.jpg, metrics.json
Picture metrics: PSNR to the reference picture, CLIP ViT-L/14-336 image-image similarity to the reference picture,
CLIP text-image score (text-to-image; the reference's own score is the bar).
Dense metrics against the reference maps: segmentation agreement, relative depth difference, normal angle.

    python exp_full.py [variant ...]        (default: all that can be built)
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
sys.path.insert(0, __import__("os").environ.get("TEVERATION_SOURCES", "sources") + "/src/Jeveration")
from jevlab import PROMPTS, ROOT, JevLab, compare, warm_refit  # noqa: E402

OUT = ROOT + "/work/full"
os.makedirs(OUT, exist_ok=True)
EX = ROOT + "/src/Jeveration/examples/"
lab = JevLab(visual=True)
lab.model.head.to(torch.bfloat16)
torch.cuda.empty_cache()
from jeveration import config  # noqa: E402
from jeveration.dense import depth_view, normal_view, resize_for_vision, seg_view, to_predictions  # noqa: E402
from jeveration.images import load_square, to_gray, to_uint8  # noqa: E402
from jeveration.pipeline import i2i_texts  # noqa: E402
from jeveration.prompts import build_prefix, vision_tokens  # noqa: E402
from jeveration.random_state import sample_random_state  # noqa: E402

dev = lab.dev
T2I = [(p, i) for i, p in enumerate(PROMPTS)]
CAP = {"puppy": "A fluffy white Samoyed puppy smiling in a field of yellow flowers on a sunny afternoon.",
       "tulips": "A bouquet of tulips in a glass vase on a windowsill, soft morning light.",
       "pancakes": "A stack of fluffy pancakes with blueberries and maple syrup dripping down, butter on top, morning light."}
I2I = [("hed_puppy.png", "hed", CAP["puppy"]), ("hed_tulips.png", "hed", CAP["tulips"]), ("depth_pancakes.png", "depth", CAP["pancakes"]),
       ("gray_burger.jpg", "colorize", ""), ("gray_pancakes.jpg", "colorize", ""), ("photo_boathouse.jpg", "anime", ""),
       ("photo_pine.jpg", "ghibli", ""), ("photo_snowcabin.jpg", "watercolor", "")]
ROOMS = ["room_1.png", "room_2.png", "room_3.png", "room_4.png"]
sources = []
for f, task, cap in I2I:
    s = load_square(EX + f, config.IMAGE_SIZE)
    sources.append(to_gray(s) if task == "colorize" else s)
rooms = [np.asarray(Image.open(EX + f).convert("RGB"), dtype=np.uint8) for f in ROOMS]


def draw(logits, seed):
    """codes [128] with one fixed uniform draw per position: two variants differ only where their distributions do"""
    g = torch.Generator().manual_seed(10_000 + int(seed))
    u = torch.rand(logits.shape[0], 1, generator=g, dtype=torch.float64)
    return (torch.softmax(logits.double(), -1).cumsum(-1) < u).sum(-1).clamp_max(logits.shape[-1] - 1)


@torch.no_grad()
def i2i_logits(i):
    f, task, cap = I2I[i]
    instr, _ = i2i_texts(task, cap, 0)
    src = torch.from_numpy(sources[i])[None].to(dev)
    vis, grid = vision_tokens(lab.model.visual, src)
    prefix = build_prefix(lab.model.lm, lab.sptok, vis, grid, [lab.sptok.encode(instr)])
    g = torch.Generator(device=dev).manual_seed(200 + i)
    state, t = sample_random_state(lab.model.mask_emb, lab.model.codebook_std, 1, g)
    return lab.model.code_logits(None, None, state, t, prefix)[0].float().cpu()


@torch.no_grad()
def dense(image):
    im = torch.from_numpy(image)[None].to(dev)
    size, tasks = tuple(im.shape[1:3]), config.DENSE_TASKS
    x = resize_for_vision(im).repeat(len(tasks), 1, 1, 1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        vis, grid = vision_tokens(lab.model.visual, x)
        prefix = build_prefix(lab.model.lm, lab.sptok, vis, grid, [lab.sptok.encode(config.DENSE_INSTRUCTIONS[t], cut=False) for t in tasks])
        hq = lab.model.dense_states(prefix, vis, grid, len(lab.sptok.head_ids))
        raw = {t: F.interpolate(lab.model.dense_readout(t, hq[j:j + 1]).float(), size=size, mode="bilinear", align_corners=False) for j, t in enumerate(tasks)}
    return {t: to_predictions(t, o)[0].cpu() for t, o in raw.items()}


have_warm = os.path.exists(ROOT + "/work/warm_U/31.mlp.down_proj.npy")
VARIANTS = [("reference (full precision)", dict())]
VARIANTS.append(("ternary base + original LoRA", dict(base="bonsai")))
if have_warm:
    VARIANTS.append(("ternary base + re-fitted LoRA r256", dict(base="bonsai", lora=False, custom=warm_refit(lab, 256))))
    VARIANTS.append(("ternary base + re-fitted LoRA r512", dict(base="bonsai", lora=False, custom=warm_refit(lab, 512))))
    VARIANTS.append(("ternary base and embedding + re-fit r256", dict(base="bonsai", lora=False, embed=True, custom=warm_refit(lab, 256))))
VARIANTS.append(("no LoRA at all", dict(lora=False)))
if len(sys.argv) > 1:
    VARIANTS = [v for v in VARIANTS if v[0].startswith("reference") or any(a in v[0] for a in sys.argv[1:])]

res = {}
for name, kw in VARIANTS:
    t0 = time.time()
    lab.set_base(verbose=False, **kw)
    lg = lab.logits([p for p, _ in T2I], [s for _, s in T2I])
    r = {"t2i_logits": lg, "t2i_codes": torch.stack([draw(l, s) for l, (_, s) in zip(lg, T2I)])}
    il = [i2i_logits(i) for i in range(len(I2I))]
    r["i2i_logits"], r["i2i_codes"] = torch.stack(il), torch.stack([draw(l, 500 + i) for i, l in enumerate(il)])
    r["dense"] = [dense(im) for im in rooms]
    res[name] = r
    print(f"{name}: codes and maps in {time.time() - t0:.0f}s", flush=True)

# ---- render: free the backbone, load the decoders -------------------------------------------------------------------------------
del lab.model.lm, lab.model.visual
torch.cuda.empty_cache()
from jeveration.tokenizer import ImageCodec  # noqa: E402

codec = ImageCodec(ROOT + "/models/tatitok", ROOT + "/models/clip").to(dev)
codec.load_decoder(ROOT + "/models/official/source_decoder512.pt")
codec.load_source_decoder(ROOT + "/models/official/source_decoder512.pt")
for name, r in res.items():
    ims = [to_uint8(codec.decode(r["t2i_codes"][a:a + 4].to(dev), [p for p, _ in T2I[a:a + 4]])) for a in range(0, len(T2I), 4)]
    r["t2i_img"] = np.concatenate(ims)
    out = []
    for i, (f, task, cap) in enumerate(I2I):
        cond = torch.from_numpy(sources[i])[None].permute(0, 3, 1, 2).float().div(255).to(dev)
        tid = torch.tensor([config.DECODER_TASK_ID[task]], dtype=torch.long, device=dev)
        out.append(to_uint8(codec.decode(r["i2i_codes"][i:i + 1].to(dev), [i2i_texts(task, cap, 0)[1]], cond, tid)))
    r["i2i_img"] = np.concatenate(out)
del codec
torch.cuda.empty_cache()

# ---- score ----------------------------------------------------------------------------------------------------------------------
import open_clip  # noqa: E402

clip, _, _ = open_clip.create_model_and_transforms(config.CLIP_ARCH, force_quick_gelu=True, pretrained=ROOT + "/models/clip/open_clip_model.safetensors")
clip = clip.to(dev).eval()
ctok = open_clip.get_tokenizer(config.CLIP_ARCH)
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1)


@torch.no_grad()
def clip_img(u8):
    x = torch.from_numpy(u8).to(dev).permute(0, 3, 1, 2).float().div(255)
    x = F.interpolate(x, size=336, mode="bicubic", align_corners=False)
    return F.normalize(clip.encode_image((x - MEAN) / STD).float(), dim=-1)


@torch.no_grad()
def clip_txt(texts):
    return F.normalize(clip.encode_text(ctok(texts).to(dev)).float(), dim=-1)


def psnr(a, b):
    mse = ((a.astype(np.float64) - b.astype(np.float64)) ** 2).reshape(len(a), -1).mean(1)
    return 10 * np.log10(255 ** 2 / np.maximum(mse, 1e-9))


ref_name = VARIANTS[0][0]
R = res[ref_name]
txt = clip_txt([p for p, _ in T2I])
ref_t2i, ref_i2i = clip_img(R["t2i_img"]), clip_img(R["i2i_img"])
metrics = {}
for name, r in res.items():
    e_t, e_i = clip_img(r["t2i_img"]), clip_img(r["i2i_img"])
    kl_t, top_t = compare(R["t2i_logits"], r["t2i_logits"])
    kl_i, top_i = compare(R["i2i_logits"], r["i2i_logits"])
    seg = [float((d["seg"] == rd["seg"]).float().mean()) for d, rd in zip(r["dense"], R["dense"])]
    dep = [float(((d["depth"] - rd["depth"]).abs() / rd["depth"]).mean()) for d, rd in zip(r["dense"], R["dense"])]
    ang = [float(torch.rad2deg(torch.acos((d["normal"] * rd["normal"]).sum(-1).clamp(-1, 1))).mean()) for d, rd in zip(r["dense"], R["dense"])]
    m = {"t2i_clip_text": float((e_t * txt).sum(-1).mean()), "t2i_clip_to_ref": float((e_t * ref_t2i).sum(-1).mean()),
         "t2i_psnr_to_ref": float(psnr(r["t2i_img"], R["t2i_img"]).mean()), "t2i_code_kl": float(kl_t.mean()), "t2i_same_codes": float((r["t2i_codes"] == R["t2i_codes"]).float().mean()),
         "i2i_clip_to_ref": float((e_i * ref_i2i).sum(-1).mean()), "i2i_psnr_to_ref": float(psnr(r["i2i_img"], R["i2i_img"]).mean()),
         "i2i_code_kl": float(kl_i.mean()), "i2i_same_codes": float((r["i2i_codes"] == R["i2i_codes"]).float().mean()),
         "i2i_per_task_psnr": {I2I[i][1] + ":" + I2I[i][0]: float(psnr(r["i2i_img"][i:i + 1], R["i2i_img"][i:i + 1])[0]) for i in range(len(I2I))},
         "seg_agreement": float(np.mean(seg)), "depth_rel_diff": float(np.mean(dep)), "normal_angle_deg": float(np.mean(ang))}
    metrics[name] = m
    print(f"\n{name}\n  text-to-image : CLIP text score {m['t2i_clip_text']:.4f} | similarity to reference picture {m['t2i_clip_to_ref']:.3f} | PSNR {m['t2i_psnr_to_ref']:.1f} dB | same codes {100 * m['t2i_same_codes']:.0f}% | code KL {m['t2i_code_kl']:.3f}"
          f"\n  image-to-image: similarity to reference picture {m['i2i_clip_to_ref']:.3f} | PSNR {m['i2i_psnr_to_ref']:.1f} dB | same codes {100 * m['i2i_same_codes']:.0f}% | code KL {m['i2i_code_kl']:.3f}"
          f"\n  dense         : segmentation agreement {100 * m['seg_agreement']:.1f}% | depth differs {100 * m['depth_rel_diff']:.1f}% | normals differ {m['normal_angle_deg']:.1f} deg", flush=True)
json.dump(metrics, open(OUT + "/metrics.json", "w"), indent=1)

# ---- picture grids --------------------------------------------------------------------------------------------------------------
S, HDR = 224, 30
names = list(res)


def header(d, j, text, x0=0):
    d.text((x0 + j * S + 4, 8), text[:36], fill="black")


g = Image.new("RGB", (S * len(names), HDR + S * 8), "white")
d = ImageDraw.Draw(g)
for j, n in enumerate(names):
    header(d, j, n)
    for i in range(8):
        g.paste(Image.fromarray(res[n]["t2i_img"][i]).resize((S, S), Image.LANCZOS), (j * S, HDR + i * S))
g.save(OUT + "/grid_t2i.jpg", quality=90)

g = Image.new("RGB", (S * (len(names) + 1), HDR + S * len(I2I)), "white")
d = ImageDraw.Draw(g)
d.text((4, 8), "input", fill="black")
for i in range(len(I2I)):
    g.paste(Image.fromarray(sources[i]).resize((S, S), Image.LANCZOS), (0, HDR + i * S))
    d.text((4, HDR + i * S + 4), I2I[i][1], fill="red")
for j, n in enumerate(names):
    header(d, j, n, S)
    for i in range(len(I2I)):
        g.paste(Image.fromarray(res[n]["i2i_img"][i]).resize((S, S), Image.LANCZOS), ((j + 1) * S, HDR + i * S))
g.save(OUT + "/grid_i2i.jpg", quality=90)

W, Hh = 200, 150
show = names[:4]
g = Image.new("RGB", (W * (1 + 3 * len(show)), HDR + Hh * len(rooms)), "white")
d = ImageDraw.Draw(g)
d.text((4, 8), "input", fill="black")
for j, n in enumerate(show):
    d.text((W * (1 + 3 * j) + 4, 8), (n + ": seg, depth, normals")[:90], fill="black")
for i, im in enumerate(rooms):
    g.paste(Image.fromarray(im).resize((W, Hh), Image.LANCZOS), (0, HDR + i * Hh))
    for j, n in enumerate(show):
        dd = res[n]["dense"][i]
        tiles = [seg_view(dd["seg"].numpy().astype(np.uint8), im), depth_view(dd["depth"].numpy().astype(np.float32)), normal_view(dd["normal"].numpy().astype(np.float32))]
        for k, tl in enumerate(tiles):
            g.paste(Image.fromarray(tl).resize((W, Hh), Image.LANCZOS), (W * (1 + 3 * j + k), HDR + i * Hh))
g.save(OUT + "/grid_dense.jpg", quality=90)
print("saved grids and metrics in", OUT)
