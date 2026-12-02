"""jevfull: run EVERY Jeveration feature through a model state and score the rendered results against a reference.

    ev = FullEval(lab)                       # lab = JevLab(visual=True)
    r = ev.collect()                         # codes for text-to-image and image-to-image, maps for dense, on fixed draws
    ... change the model, r2 = ev.collect() ...
    ev.release_backbone()                    # frees the language model and the vision tower
    codec = ev.codec()                       # decoders + CLIP text tower
    ev.render(codec, r); ev.render(codec, r2)
    m = ev.score({"reference": r, "variant": r2})      # first entry is the reference
    ev.grids(results, folder)

Features: text-to-image (16 prompts), image-to-image (edges x2, depth, colorize x2, anime, ghibli, watercolor), dense
prediction (4 rooms: segmentation, depth, normals).
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
sys.path.insert(0, __import__("os").environ.get("TEVERATION_SOURCES", "sources") + "/src/Jeveration")
from jevlab import PROMPTS, ROOT, compare  # noqa: E402

EX = ROOT + "/src/Jeveration/examples/"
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


class FullEval:
    def __init__(self, lab, n_t2i=16):
        from jeveration import config
        from jeveration.images import load_square, to_gray
        self.lab, self.config, self.dev = lab, config, lab.dev
        self.t2i = [(p, i) for i, p in enumerate(PROMPTS[:n_t2i])]
        self.sources = []
        for f, task, cap in I2I:
            s = load_square(EX + f, config.IMAGE_SIZE)
            self.sources.append(to_gray(s) if task == "colorize" else s)
        self.rooms = [np.asarray(Image.open(EX + f).convert("RGB"), dtype=np.uint8) for f in ROOMS]
        self._clip = None

    # ---- generator side ------------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def i2i_logits(self, i):
        from jeveration.pipeline import i2i_texts
        from jeveration.prompts import build_prefix, vision_tokens
        from jeveration.random_state import sample_random_state
        lab = self.lab
        f, task, cap = I2I[i]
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
        with torch.autocast("cuda", dtype=torch.bfloat16):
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

    def release_backbone(self):
        m = self.lab.model
        for n in ("lm", "visual"):
            if hasattr(m, n):
                delattr(m, n)
        torch.cuda.empty_cache()

    # ---- rendering -----------------------------------------------------------------------------------------------------------
    def codec(self):
        from jeveration.tokenizer import ImageCodec
        c = ImageCodec(ROOT + "/models/tatitok", ROOT + "/models/clip").to(self.dev)
        c.load_decoder(ROOT + "/models/official/source_decoder512.pt")
        c.load_source_decoder(ROOT + "/models/official/source_decoder512.pt")
        return c

    @torch.no_grad()
    def render(self, codec, r):
        from jeveration.images import to_uint8
        from jeveration.pipeline import i2i_texts
        if "t2i_codes" in r:
            r["t2i_img"] = np.concatenate([to_uint8(codec.decode(r["t2i_codes"][a:a + 4].to(self.dev), [p for p, _ in self.t2i[a:a + 4]]))
                                           for a in range(0, len(self.t2i), 4)])
        if "i2i_codes" in r:
            out = []
            for i, (f, task, cap) in enumerate(I2I):
                cond = torch.from_numpy(self.sources[i])[None].permute(0, 3, 1, 2).float().div(255).to(self.dev)
                tid = torch.tensor([self.config.DECODER_TASK_ID[task]], dtype=torch.long, device=self.dev)
                out.append(to_uint8(codec.decode(r["i2i_codes"][i:i + 1].to(self.dev), [i2i_texts(task, cap, 0)[1]], cond, tid)))
            r["i2i_img"] = np.concatenate(out)
        return r

    # ---- scoring -------------------------------------------------------------------------------------------------------------
    def _clip_model(self):
        if self._clip is None:
            import open_clip
            m, _, _ = open_clip.create_model_and_transforms(self.config.CLIP_ARCH, force_quick_gelu=True,
                                                            pretrained=ROOT + "/models/clip/open_clip_model.safetensors")
            self._clip = (m.to(self.dev).eval(), open_clip.get_tokenizer(self.config.CLIP_ARCH))
        return self._clip

    @torch.no_grad()
    def clip_img(self, u8):
        m, _ = self._clip_model()
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=self.dev).view(1, 3, 1, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=self.dev).view(1, 3, 1, 1)
        x = torch.from_numpy(u8).to(self.dev).permute(0, 3, 1, 2).float().div(255)
        x = F.interpolate(x, size=336, mode="bicubic", align_corners=False)
        return F.normalize(m.encode_image((x - mean) / std).float(), dim=-1)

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
                m.update(t2i_clip_text=float((e * txt).sum(-1).mean()), t2i_clip_to_ref=float(sim.mean()), t2i_clip_to_ref_min=float(sim.min()),
                         t2i_psnr_to_ref=float(psnr(r["t2i_img"], R["t2i_img"]).mean()))
                if "t2i_logits" in r and "t2i_logits" in R:
                    m.update(t2i_code_kl=float(compare(R["t2i_logits"], r["t2i_logits"])[0].mean()), t2i_same_codes=float((r["t2i_codes"] == R["t2i_codes"]).float().mean()))
            if "i2i_img" in r and "i2i_img" in R:
                sim = (self.clip_img(r["i2i_img"]) * self.clip_img(R["i2i_img"])).sum(-1)
                ps = psnr(r["i2i_img"], R["i2i_img"])
                m.update(i2i_clip_to_ref=float(sim.mean()), i2i_clip_to_ref_min=float(sim.min()), i2i_psnr_to_ref=float(ps.mean()),
                         i2i_per_task={I2I[i][1] + ":" + I2I[i][0].split(".")[0]: [round(float(sim[i]), 3), round(float(ps[i]), 1)] for i in range(len(I2I))})
                if "i2i_logits" in r and "i2i_logits" in R:
                    m.update(i2i_code_kl=float(compare(R["i2i_logits"], r["i2i_logits"])[0].mean()), i2i_same_codes=float((r["i2i_codes"] == R["i2i_codes"]).float().mean()))
            if "dense" in r and "dense" in R:
                m.update(seg_agreement=float(np.mean([float((d["seg"] == rd["seg"]).float().mean()) for d, rd in zip(r["dense"], R["dense"])])),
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
    def grids(self, results, folder, tag="", size=224, max_cols=6):
        from jeveration.dense import depth_view, normal_view, seg_view
        os.makedirs(folder, exist_ok=True)
        S, HDR = size, 30
        names = [n for n in results if "t2i_img" in results[n]][:max_cols]
        if names:
            g = Image.new("RGB", (S * len(names), HDR + S * 8), "white")
            d = ImageDraw.Draw(g)
            for j, n in enumerate(names):
                d.text((j * S + 4, 8), n[:36], fill="black")
                for i in range(8):
                    g.paste(Image.fromarray(results[n]["t2i_img"][i]).resize((S, S), Image.LANCZOS), (j * S, HDR + i * S))
            g.save(f"{folder}/grid_t2i{tag}.jpg", quality=90)
        names = [n for n in results if "i2i_img" in results[n]][:max_cols]
        if names:
            g = Image.new("RGB", (S * (len(names) + 1), HDR + S * len(I2I)), "white")
            d = ImageDraw.Draw(g)
            d.text((4, 8), "input", fill="black")
            for i in range(len(I2I)):
                g.paste(Image.fromarray(self.sources[i]).resize((S, S), Image.LANCZOS), (0, HDR + i * S))
            for j, n in enumerate(names):
                d.text(((j + 1) * S + 4, 8), n[:36], fill="black")
                for i in range(len(I2I)):
                    g.paste(Image.fromarray(results[n]["i2i_img"][i]).resize((S, S), Image.LANCZOS), ((j + 1) * S, HDR + i * S))
            for i in range(len(I2I)):
                d.text((4, HDR + i * S + 4), I2I[i][1], fill="red")
            g.save(f"{folder}/grid_i2i{tag}.jpg", quality=90)
        names = [n for n in results if "dense" in results[n]][:4]
        if names:
            W, Hh = 200, 150
            g = Image.new("RGB", (W * (1 + 3 * len(names)), HDR + Hh * len(self.rooms)), "white")
            d = ImageDraw.Draw(g)
            d.text((4, 8), "input", fill="black")
            for j, n in enumerate(names):
                d.text((W * (1 + 3 * j) + 4, 8), (n + ": segmentation, depth, normals")[:95], fill="black")
            for i, im in enumerate(self.rooms):
                g.paste(Image.fromarray(im).resize((W, Hh), Image.LANCZOS), (0, HDR + i * Hh))
                for j, n in enumerate(names):
                    dd = results[n]["dense"][i]
                    tiles = [seg_view(dd["seg"].numpy().astype(np.uint8), im), depth_view(dd["depth"].numpy().astype(np.float32)),
                             normal_view(dd["normal"].numpy().astype(np.float32))]
                    for k, tl in enumerate(tiles):
                        g.paste(Image.fromarray(tl).resize((W, Hh), Image.LANCZOS), (W * (1 + 3 * j + k), HDR + i * Hh))
            g.save(f"{folder}/grid_dense{tag}.jpg", quality=90)


def save_metrics(metrics, path):
    json.dump(metrics, open(path, "w"), indent=1)
