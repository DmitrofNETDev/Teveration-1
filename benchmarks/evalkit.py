"""Evaluation harness: run EVERY feature of the model through two model states and score the rendered results.

    ev = FullEval(reference, inputs="assets/inputs", clip="<folder with open_clip_model.safetensors>")
    R = ev.collect()                     # reference: codes for text-to-image and image-to-image, maps for dense prediction
    ev.lab = candidate
    T = ev.collect()                     # the same requests, the same random states, the same sampling draws
    ev.render(reference_codec, R); ev.render(candidate_codec, T)
    metrics = ev.score({"original": R, "Teveration 1": T})        # the first entry is the reference
    ev.grids({"original": R, "Teveration 1": T}, "out")

A "lab" is a PyTorch model state with .model (a jeveration.model.Jeveration), .dev, .sptok and .logits(prompts, seeds):
the original model as loaded by research/jevlab.py. Results of the GGUF engine are put in the same dictionaries by
benchmarks/run.py (it feeds the engine the same random states and applies the same `draw`).

Both models get the same random state per request and the codes are drawn with one fixed uniform number per position, so
two models differ only where their code distributions differ. Features: text-to-image (16 prompts x seeds),
image-to-image (edges x2, depth, colorize x2, anime, ghibli, watercolor), dense prediction (4 rooms: segmentation, depth,
surface normals).
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party", "Jeveration"))

PROMPTS = [
    "An oil painting of sunflowers in a blue ceramic vase, thick brush strokes.",
    "An owl with bright yellow eyes perched on a mossy branch at twilight, warm golden backlight, detailed feathers.",
    "A stone cottage with a thatched roof and a flower garden in the countryside.",
    "A lone pine tree on a small island in a calm lake at dawn.",
    "A burger with melted cheese, lettuce and tomato on a wooden board, close-up.",
    "A spirit fox made of glowing blue flames sitting in a dark forest, magical atmosphere.",
    "A lion's face with a golden mane at sunset, savanna grass, cinematic lighting.",
    "A Chinese ink wash painting of misty mountains and a lone boat on a river.",
    "A close-up portrait of a woman wearing a flower crown in a meadow, dreamy pastel tones.",
    "A photo of a red car parked next to a blue bicycle.",
    "Two cats sitting on a green sofa.",
    "A neon-lit futuristic city at night with rain reflections.",
    "A bowl of ramen with a soft-boiled egg, top view.",
    "A lighthouse on a rocky cliff under a stormy sky.",
    "A glass terrarium with succulents and moss on a sunny shelf.",
    "A snowy mountain cabin with warm glowing windows at blue hour, surrounded by pine trees.",
]
CAP = {"puppy": "A fluffy white Samoyed puppy smiling in a field of yellow flowers on a sunny afternoon.",
       "tulips": "A bouquet of tulips in a glass vase on a windowsill, soft morning light.",
       "pancakes": "A stack of fluffy pancakes with blueberries and maple syrup dripping down, butter on top, morning light."}
I2I = [("hed_puppy.png", "hed", CAP["puppy"]), ("hed_tulips.png", "hed", CAP["tulips"]), ("depth_pancakes.png", "depth", CAP["pancakes"]),
       ("gray_burger.jpg", "colorize", ""), ("gray_pancakes.jpg", "colorize", ""), ("photo_boathouse.jpg", "anime", ""),
       ("photo_pine.jpg", "ghibli", ""), ("photo_snowcabin.jpg", "watercolor", "")]
ROOMS = ["room_1.png", "room_2.png", "room_3.png", "room_4.png"]


def draw(logits, seed):
    """codes [128] with one fixed uniform draw per position: two models differ only where their distributions do"""
    g = torch.Generator().manual_seed(10_000 + int(seed))
    u = torch.rand(logits.shape[0], 1, generator=g, dtype=torch.float64)
    return (torch.softmax(logits.double(), -1).cumsum(-1) < u).sum(-1).clamp_max(logits.shape[-1] - 1)


def psnr(a, b):
    mse = ((a.astype(np.float64) - b.astype(np.float64)) ** 2).reshape(len(a), -1).mean(1)
    return 10 * np.log10(255 ** 2 / np.maximum(mse, 1e-9))


def code_kl(ref, x):
    """per sample: mean over the 128 positions of KL(ref || x), and the share of positions with the same top code"""
    lr, lx = torch.log_softmax(ref.double(), -1), torch.log_softmax(x.double(), -1)
    return (lr.exp() * (lr - lx)).sum(-1).mean(-1), (ref.argmax(-1) == x.argmax(-1)).float().mean(-1)


class FullEval:
    def __init__(self, lab, inputs, clip=None, seeds=2, prompts=PROMPTS):
        from jeveration import config
        from jeveration.images import load_square, to_gray
        self.lab, self.config, self.dev, self.clip_path = lab, config, lab.dev, clip
        self.t2i = [(p, i + 1000 * k) for k in range(seeds) for i, p in enumerate(prompts)]
        self.sources = []
        for f, task, _ in I2I:
            s = load_square(os.path.join(inputs, f), config.IMAGE_SIZE)
            self.sources.append(to_gray(s) if task == "colorize" else s)
        self.rooms = [np.asarray(Image.open(os.path.join(inputs, f)).convert("RGB"), dtype=np.uint8) for f in ROOMS]
        self._clip = None

    # ---- generator side ------------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def i2i_logits(self, i):
        from jeveration.pipeline import i2i_texts
        from jeveration.prompts import build_prefix, vision_tokens
        from jeveration.random_state import sample_random_state
        lab = self.lab
        _, task, cap = I2I[i]
        instr, _ = i2i_texts(task, cap, 0)
        src = torch.from_numpy(self.sources[i])[None].to(self.dev)
        vis, grid = vision_tokens(lab.model.visual, src)
        prefix = build_prefix(lab.model.lm, lab.sptok, vis, grid, [lab.sptok.encode(instr)])
        g = torch.Generator(device=self.dev).manual_seed(200 + i)
        state, t = sample_random_state(lab.model.mask_emb, lab.model.codebook_std, 1, g)
        return lab.model.code_logits(None, None, state, t, prefix)[0].float().cpu()

    @torch.no_grad()
    def dense(self, image):
        from jeveration.dense import resize_for_vision, to_predictions
        from jeveration.prompts import build_prefix, vision_tokens
        lab, config = self.lab, self.config
        im = torch.from_numpy(image)[None].to(self.dev)
        size, tasks = tuple(im.shape[1:3]), config.DENSE_TASKS
        x = resize_for_vision(im).repeat(len(tasks), 1, 1, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.dev.type == "cuda"):
            vis, grid = vision_tokens(lab.model.visual, x)
            prefix = build_prefix(lab.model.lm, lab.sptok, vis, grid, [lab.sptok.encode(config.DENSE_INSTRUCTIONS[t], cut=False) for t in tasks])
            hq = lab.model.dense_states(prefix, vis, grid, len(lab.sptok.head_ids))
            raw = {t: F.interpolate(lab.model.dense_readout(t, hq[j:j + 1]).float(), size=size, mode="bilinear", align_corners=False) for j, t in enumerate(tasks)}
        return {t: to_predictions(t, o)[0].cpu() for t, o in raw.items()}

    def collect(self, t2i=True, i2i=True, dense=True):
        r = {}
        if t2i:
            lg = self.lab.logits([p for p, _ in self.t2i], [s for _, s in self.t2i])
            r["t2i_logits"], r["t2i_codes"] = lg, torch.stack([draw(l, s) for l, (_, s) in zip(lg, self.t2i)])
        if i2i:
            il = [self.i2i_logits(i) for i in range(len(I2I))]
            r["i2i_logits"], r["i2i_codes"] = torch.stack(il), torch.stack([draw(l, 500 + i) for i, l in enumerate(il)])
        if dense:
            r["dense"] = [self.dense(im) for im in self.rooms]
        return r

    # ---- rendering -----------------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def render(self, codec, r):
        """codes -> pictures with the original decoders (jeveration.tokenizer.ImageCodec)"""
        from jeveration.images import to_uint8
        from jeveration.pipeline import i2i_texts
        if "t2i_codes" in r:
            r["t2i_img"] = np.concatenate([to_uint8(codec.decode(r["t2i_codes"][a:a + 4].to(self.dev), [p for p, _ in self.t2i[a:a + 4]]))
                                           for a in range(0, len(self.t2i), 4)])
        if "i2i_codes" in r:
            out = []
            for i, (_, task, cap) in enumerate(I2I):
                cond = torch.from_numpy(self.sources[i])[None].permute(0, 3, 1, 2).float().div(255).to(self.dev)
                tid = torch.tensor([self.config.DECODER_TASK_ID[task]], dtype=torch.long, device=self.dev)
                out.append(to_uint8(codec.decode(r["i2i_codes"][i:i + 1].to(self.dev), [i2i_texts(task, cap, 0)[1]], cond, tid)))
            r["i2i_img"] = np.concatenate(out)
        return r

    # ---- scoring -------------------------------------------------------------------------------------------------------------
    def _clip_model(self):
        """the full CLIP ViT-L/14-336 (with its vision tower): the judge, not part of the model"""
        if self._clip is None:
            import open_clip
            m = open_clip.create_model(self.config.CLIP_ARCH, force_quick_gelu=True,
                                       pretrained=os.path.join(self.clip_path, "open_clip_model.safetensors"))
            self._clip = (m.to(self.dev).eval(), open_clip.get_tokenizer(self.config.CLIP_ARCH))
        return self._clip

    @torch.no_grad()
    def clip_img(self, u8):
        m, _ = self._clip_model()
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=self.dev).view(1, 3, 1, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=self.dev).view(1, 3, 1, 1)
        out = []
        for a in range(0, len(u8), 8):
            x = torch.from_numpy(u8[a:a + 8]).to(self.dev).permute(0, 3, 1, 2).float().div(255)
            x = F.interpolate(x, size=336, mode="bicubic", align_corners=False)
            out.append(F.normalize(m.encode_image((x - mean) / std).float(), dim=-1))
        return torch.cat(out)

    @torch.no_grad()
    def clip_txt(self, texts):
        m, tok = self._clip_model()
        return F.normalize(m.encode_text(tok(texts).to(self.dev)).float(), dim=-1)

    def score(self, results, verbose=True):
        names = list(results)
        R = results[names[0]]
        txt = self.clip_txt([p for p, _ in self.t2i])
        out = {}
        for n in names:
            r, m = results[n], {}
            if "t2i_img" in r and "t2i_img" in R:
                e = self.clip_img(r["t2i_img"])
                sim = (e * self.clip_img(R["t2i_img"])).sum(-1)
                m.update(t2i_images=len(r["t2i_img"]), t2i_clip_text=float((e * txt).sum(-1).mean()), t2i_clip_to_ref=float(sim.mean()),
                         t2i_clip_to_ref_min=float(sim.min()), t2i_psnr_to_ref=float(psnr(r["t2i_img"], R["t2i_img"]).mean()))
                if "t2i_logits" in r and "t2i_logits" in R:
                    m.update(t2i_code_kl=float(code_kl(R["t2i_logits"], r["t2i_logits"])[0].mean()), t2i_same_codes=float((r["t2i_codes"] == R["t2i_codes"]).float().mean()))
            if "i2i_img" in r and "i2i_img" in R:
                sim = (self.clip_img(r["i2i_img"]) * self.clip_img(R["i2i_img"])).sum(-1)
                ps = psnr(r["i2i_img"], R["i2i_img"])
                m.update(i2i_images=len(r["i2i_img"]), i2i_clip_to_ref=float(sim.mean()), i2i_clip_to_ref_min=float(sim.min()), i2i_psnr_to_ref=float(ps.mean()),
                         i2i_per_task={I2I[i][1] + ":" + I2I[i][0].split(".")[0]: [round(float(sim[i]), 3), round(float(ps[i]), 1)] for i in range(len(I2I))})
                if "i2i_logits" in r and "i2i_logits" in R:
                    m.update(i2i_code_kl=float(code_kl(R["i2i_logits"], r["i2i_logits"])[0].mean()), i2i_same_codes=float((r["i2i_codes"] == R["i2i_codes"]).float().mean()))
            if "dense" in r and "dense" in R:
                m.update(dense_images=len(r["dense"]),
                         seg_agreement=float(np.mean([float((d["seg"] == rd["seg"]).float().mean()) for d, rd in zip(r["dense"], R["dense"])])),
                         depth_rel_diff=float(np.mean([float(((d["depth"] - rd["depth"]).abs() / rd["depth"]).mean()) for d, rd in zip(r["dense"], R["dense"])])),
                         normal_angle_deg=float(np.mean([float(torch.rad2deg(torch.acos((d["normal"] * rd["normal"]).sum(-1).clamp(-1, 1))).mean()) for d, rd in zip(r["dense"], R["dense"])])))
            out[n] = m
            if verbose:
                line = f"\n{n}"
                if "t2i_clip_text" in m:
                    line += (f"\n  text-to-image : CLIP text score {m['t2i_clip_text']:.4f} | similarity to reference picture {m['t2i_clip_to_ref']:.3f} (worst {m['t2i_clip_to_ref_min']:.3f})"
                             f" | PSNR {m['t2i_psnr_to_ref']:.1f} dB" + (f" | same codes {100 * m['t2i_same_codes']:.0f}% | code KL {m['t2i_code_kl']:.3f}" if "t2i_code_kl" in m else ""))
                if "i2i_clip_to_ref" in m:
                    line += (f"\n  image-to-image: similarity to reference picture {m['i2i_clip_to_ref']:.3f} (worst {m['i2i_clip_to_ref_min']:.3f}) | PSNR {m['i2i_psnr_to_ref']:.1f} dB"
                             + (f" | same codes {100 * m['i2i_same_codes']:.0f}% | code KL {m['i2i_code_kl']:.3f}" if "i2i_code_kl" in m else ""))
                if "seg_agreement" in m:
                    line += f"\n  dense         : segmentation agreement {100 * m['seg_agreement']:.1f}% | depth differs {100 * m['depth_rel_diff']:.1f}% | normals differ {m['normal_angle_deg']:.1f} deg"
                print(line, flush=True)
        return out

    # ---- pictures ------------------------------------------------------------------------------------------------------------
    def grids(self, results, folder, size=256, rows=None):
        """comparison sheets: one column per model, one row per request"""
        from jeveration.dense import depth_view, normal_view, seg_view
        os.makedirs(folder, exist_ok=True)
        S, HDR = size, 28
        names = [n for n in results if "t2i_img" in results[n]]
        if names:
            k = min(rows or len(self.t2i), len(self.t2i))
            for part, a in enumerate(range(0, k, 8)):
                b = min(k, a + 8)
                g = Image.new("RGB", (S * len(names) * 2, HDR + S * -(-(b - a) // 2)), "white")
                d = ImageDraw.Draw(g)
                for half in range(2):
                    for j, n in enumerate(names):
                        d.text(((half * len(names) + j) * S + 4, 8), n[:40], fill="black")
                for i in range(a, b):
                    half, row = (i - a) % 2, (i - a) // 2
                    for j, n in enumerate(names):
                        g.paste(Image.fromarray(results[n]["t2i_img"][i]).resize((S, S), Image.LANCZOS), ((half * len(names) + j) * S, HDR + row * S))
                g.save(f"{folder}/t2i_{part + 1}.jpg", quality=90)
        names = [n for n in results if "i2i_img" in results[n]]
        if names:
            g = Image.new("RGB", (S * (len(names) + 1) * 2, HDR + S * -(-len(I2I) // 2)), "white")
            d = ImageDraw.Draw(g)
            for half in range(2):
                x0 = half * (len(names) + 1) * S
                d.text((x0 + 4, 8), "input", fill="black")
                for j, n in enumerate(names):
                    d.text((x0 + (j + 1) * S + 4, 8), n[:40], fill="black")
            for i in range(len(I2I)):
                x0, y0 = (i % 2) * (len(names) + 1) * S, HDR + (i // 2) * S
                g.paste(Image.fromarray(self.sources[i]).resize((S, S), Image.LANCZOS), (x0, y0))
                for j, n in enumerate(names):
                    g.paste(Image.fromarray(results[n]["i2i_img"][i]).resize((S, S), Image.LANCZOS), (x0 + (j + 1) * S, y0))
                d.rectangle((x0 + 2, y0 + 2, x0 + 10 + 7 * len(I2I[i][1]), y0 + 18), fill="white")
                d.text((x0 + 5, y0 + 4), I2I[i][1], fill="black")
            g.save(f"{folder}/i2i.jpg", quality=90)
        names = [n for n in results if "dense" in results[n]]
        if names:
            W, Hh = 224, 168
            g = Image.new("RGB", (W * (1 + 3 * len(names)), HDR + Hh * len(self.rooms)), "white")
            d = ImageDraw.Draw(g)
            d.text((4, 8), "input", fill="black")
            for j, n in enumerate(names):
                d.text((W * (1 + 3 * j) + 4, 8), (n + ": segmentation, depth, surface normals")[:100], fill="black")
            for i, im in enumerate(self.rooms):
                g.paste(Image.fromarray(im).resize((W, Hh), Image.LANCZOS), (0, HDR + i * Hh))
                for j, n in enumerate(names):
                    dd = results[n]["dense"][i]
                    tiles = [seg_view(dd["seg"].numpy().astype(np.uint8), im), depth_view(dd["depth"].numpy().astype(np.float32)),
                             normal_view(dd["normal"].numpy().astype(np.float32))]
                    for k, tl in enumerate(tiles):
                        g.paste(Image.fromarray(tl).resize((W, Hh), Image.LANCZOS), (W * (1 + 3 * j + k), HDR + i * Hh))
            g.save(f"{folder}/dense.jpg", quality=90)


def save_metrics(metrics, path):
    json.dump(metrics, open(path, "w"), indent=1)
