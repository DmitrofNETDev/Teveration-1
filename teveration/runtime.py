"""Teveration 1 runtime: load the packs, run every task of the model.

    from teveration import Teveration
    tev = Teveration("model")
    images = tev.text_to_image(["A lighthouse on a rocky cliff under a stormy sky."], seed=0)      # uint8 [B, 512, 512, 3]
    images = tev.image_to_image(sources, "depth", captions=["A stack of pancakes."], seed=0)
    maps = tev.dense_predict(pictures)                                                             # seg / depth / normal

The packs shrink the download and the disk footprint. At run time the weights are unpacked to the same dense bfloat16
model the original uses, so the speed and the memory in use are the original's (about 10 GB for the generator). On cards
below 15 GB the generator and the decoders are therefore held one at a time: a call makes all its codes first, swaps, then
decodes all images. Pass several prompts per call.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from .codec import PackReader

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "third_party", "Jeveration"))

FILES = ("backbone.safetensors", "adapter.safetensors", "head.safetensors", "vision.safetensors", "codec.safetensors")


def _use_torch_linear_attention():
    """The gated delta rule of the backbone has a Triton kernel (flash-linear-attention) and a pure PyTorch version with the
    same maths in transformers. The PyTorch one runs everywhere (stock Windows has no Triton) and is what the release was
    measured with; TEVERATION_FLA=1 keeps the kernel."""
    if os.environ.get("TEVERATION_FLA", "0") != "1":
        import transformers.utils.import_utils as iu
        iu.is_flash_linear_attention_available = lambda: False


class Generator(nn.Module):
    """the generator half: language model (ternary base + low-rank path, merged at load), vision tower, heads"""

    def __init__(self, folder, device, vision=True, head_dtype=torch.bfloat16, verbose=True):
        super().__init__()
        _use_torch_linear_attention()
        import jeveration.model as jm
        from accelerate import init_empty_weights
        from accelerate.utils import set_module_tensor_to_device
        from jeveration.backbone import load_text_tokenizer
        from jeveration.prompts import PromptTokenizer, SourcePromptTokenizer
        from transformers import AutoConfig, AutoModelForImageTextToText
        t0 = time.time()
        self.dev = torch.device(device)
        dt = torch.bfloat16 if self.dev.type == "cuda" else torch.float32
        if self.dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        qwen = os.path.join(folder, "qwen")
        with init_empty_weights():
            full = AutoModelForImageTextToText.from_config(AutoConfig.from_pretrained(qwen))
        lm, vis = full.model.language_model, (full.model.visual if vision else None)
        del full
        base, adapter = PackReader(os.path.join(folder, FILES[0])), PackReader(os.path.join(folder, FILES[1]))
        with torch.no_grad():
            for name, _ in list(lm.named_parameters()):
                if name == "embed_tokens.weight":
                    w = base.get(name, self.dev, dt)                                  # decoded in chunks, straight to dt
                else:
                    w = base.get(name, self.dev)
                    stem = name[:-len(".weight")]
                    if stem + ".U" in adapter:                                      # the low-rank path, merged: W = T + U A
                        w = w + adapter.get(stem + ".U", self.dev) @ adapter.get(stem + ".A", self.dev)
                set_module_tensor_to_device(lm, name, self.dev, value=w.to(dt), dtype=dt)
                del w
            if vis is not None:
                vp = PackReader(os.path.join(folder, FILES[3]))
                for name, _ in list(vis.named_parameters()):
                    set_module_tensor_to_device(vis, name, self.dev, value=vp.get(name, self.dev, dt), dtype=dt)
        lm.to(self.dev)                                                             # the buffers
        if vis is not None:
            vis.to(self.dev)
        jm.inject_lora = lambda lm_: 0                                              # already merged
        self.model = jm.Jeveration(lm, vis if vis is not None else nn.Identity())
        hp = PackReader(os.path.join(folder, FILES[2]))
        own = {n: p for n, p in self.model.named_parameters() if not n.startswith(("lm.", "visual."))}
        missing = sorted(set(own) - set(hp.names()))
        assert not missing, f"head pack lacks {missing[:3]}"
        with torch.no_grad():
            for n, p in own.items():
                p.copy_(hp.get(n))
        self.model.to(self.dev).eval()
        if head_dtype is not None and self.dev.type == "cuda":
            self.model.head.to(head_dtype)                                          # it runs inside autocast
        cp = PackReader(os.path.join(folder, FILES[4]))
        self.model.set_codebook(cp.get("codebook").to(self.dev), hp.get("lat_mean"), hp.get("lat_std"))
        tok = load_text_tokenizer(qwen)
        self.ptok, self.sptok = PromptTokenizer(tok), SourcePromptTokenizer(tok)
        if verbose:
            mem = f", GPU {torch.cuda.memory_allocated() / 1e9:.2f} GB" if self.dev.type == "cuda" else ""
            print(f"generator ready in {time.time() - t0:.0f}s{mem}", flush=True)

    @torch.no_grad()
    def logits(self, prompts, seeds, batch=4):
        """text-to-image code logits [n, 128, 8192] (CPU float32), the random state of row i drawn from seeds[i] alone"""
        from jeveration.random_state import sample_random_state
        out = []
        for a in range(0, len(prompts), batch):
            ids, mask = self.ptok(prompts[a:a + batch])
            states, ts = [], []
            for s in seeds[a:a + batch]:
                g = torch.Generator(device=self.dev).manual_seed(int(s))
                st, t = sample_random_state(self.model.mask_emb, self.model.codebook_std, 1, g)
                states.append(st)
                ts.append(t)
            lg = self.model.code_logits(ids.to(self.dev), mask.to(self.dev), torch.cat(states), torch.cat(ts), heads_in_autocast=True)
            out.append(lg.float().cpu())
        return torch.cat(out)


def build_codec(folder, device, plain=True, source=True):
    """the decoder half: codebook, CLIP text tower, the 512-px decoders, from codec.safetensors"""
    import open_clip
    from jeveration import config
    from jeveration.tokenizer import ImageCodec, SourceDecoder, TATiTokDecoder
    from omegaconf import OmegaConf
    cp = PackReader(os.path.join(folder, FILES[4]))
    codec = ImageCodec.__new__(ImageCodec)
    nn.Module.__init__(codec)
    cfg = OmegaConf.create(json.load(open(os.path.join(folder, "tatitok", "config.json"))))
    cfg.dataset.preprocessing.crop_size = config.IMAGE_SIZE
    codec.cfg = cfg
    codec.register_buffer("codebook", cp.get("codebook").float(), persistent=False)
    clip = open_clip.create_model(config.CLIP_ARCH, force_quick_gelu=True, pretrained=None)
    del clip.visual
    clip.transformer.batch_first = False
    names = [n for n in cp.names() if n.startswith("clip.")]
    clip.load_state_dict({n[5:]: cp.get(n) for n in names}, strict=True)
    codec.clip, codec.clip_tokenizer = clip, open_clip.get_tokenizer(config.CLIP_ARCH)
    codec.decoder = codec.source_decoder = None
    sd = {n[8:]: cp.get(n) for n in cp.names() if n.startswith("decoder.")}
    if plain:
        codec.decoder = TATiTokDecoder(cfg)
        codec.decoder.load_state_dict({k: v for k, v in sd.items() if not k.startswith("cond_")}, strict=True)
    if source:
        codec.source_decoder = SourceDecoder(cfg)
        codec.source_decoder.load_state_dict(sd, strict=True)
    return codec.eval().requires_grad_(False).to(device)


class Teveration:
    def __init__(self, folder="model", device=None, swap=None, verbose=True):
        """folder: the model folder (the five packs, qwen/, tatitok/); swap: hold the generator and the decoders one at a
        time (None: decide from the card's memory)"""
        self.folder = folder
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        missing = [f for f in FILES if not os.path.exists(os.path.join(folder, f))]
        assert not missing, f"{folder} lacks {missing}: run  python -m teveration download"
        if swap is None:
            swap = self.device.type == "cuda" and torch.cuda.get_device_properties(self.device).total_memory < 15e9
        self.swap, self.verbose = swap, verbose
        self.gen = self.codec = None

    # ---- the two halves -------------------------------------------------------------------------------------------------------
    def _free(self):
        import gc
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def generator(self):
        if self.gen is None:
            if self.swap and self.codec is not None:
                self.codec = None
                self._free()
            self.gen = Generator(self.folder, self.device, verbose=self.verbose)
        return self.gen

    def decoders(self):
        if self.codec is None:
            if self.swap and self.gen is not None:
                self.gen = None
                self._free()
            self.codec = build_codec(self.folder, self.device)
        return self.codec

    def _rng(self, seed):
        return None if seed is None else torch.Generator(device=self.device).manual_seed(int(seed))

    # ---- tasks ----------------------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def text_to_image(self, prompts, seed=None, batch=4, return_codes=False):
        """list of prompts -> images uint8 [B, 512, 512, 3]"""
        from jeveration.images import to_uint8
        prompts = [prompts] if isinstance(prompts, str) else list(prompts)
        gen, g, codes = self.generator(), self._rng(seed), []
        for a in range(0, len(prompts), batch):
            ids, mask = gen.ptok(prompts[a:a + batch])
            codes.append(gen.model.sample_codes(ids.to(self.device), mask.to(self.device), g, heads_in_autocast=True).cpu())
        codes = torch.cat(codes)
        codec = self.decoders()
        images = np.concatenate([to_uint8(codec.decode(codes[a:a + batch].to(self.device), prompts[a:a + batch]))
                                 for a in range(0, len(prompts), batch)])
        return (images, codes) if return_codes else images

    @torch.no_grad()
    def image_to_image(self, sources, task, captions=None, wording=0, seed=None, return_codes=False):
        """sources uint8 [B, 512, 512, 3] (an edge map, a depth map, a grey picture or a photo); task: hed, depth, colorize,
        anime, ghibli or watercolor; captions: of the wanted images (hed / depth) -> images uint8 [B, 512, 512, 3]"""
        from jeveration import config
        from jeveration.images import to_uint8
        from jeveration.pipeline import i2i_texts, source_to_unit
        from jeveration.prompts import build_prefix, vision_tokens
        src_cpu = torch.from_numpy(np.asarray(sources, dtype=np.uint8))
        assert src_cpu.dim() == 4 and tuple(src_cpu.shape[1:]) == (config.IMAGE_SIZE, config.IMAGE_SIZE, 3), tuple(src_cpu.shape)
        captions = captions if captions is not None else [""] * len(src_cpu)
        texts = [i2i_texts(task, c, wording) for c in captions]
        gen, g, codes = self.generator(), self._rng(seed), []
        for i in range(len(src_cpu)):
            vis, grid = vision_tokens(gen.model.visual, src_cpu[i:i + 1].to(self.device))
            prefix = build_prefix(gen.model.lm, gen.sptok, vis, grid, [gen.sptok.encode(texts[i][0])])
            codes.append(gen.model.sample_codes(None, None, g, prefix=prefix).cpu())
        codes = torch.cat(codes)
        codec = self.decoders()
        tid = torch.tensor([config.DECODER_TASK_ID[task]], dtype=torch.long, device=self.device)
        images = np.concatenate([to_uint8(codec.decode(codes[i:i + 1].to(self.device), [texts[i][1]],
                                                       source_to_unit(src_cpu[i:i + 1]).to(self.device), tid))
                                 for i in range(len(src_cpu))])
        return (images, codes) if return_codes else images

    @torch.no_grad()
    def dense_predict(self, images, tasks=None):
        """images uint8 [B, H, W, 3] -> {"seg": class indices [B, H, W], "depth": meters [B, H, W], "normal": unit vectors
        [B, H, W, 3]} (the 13 NYUv2 classes are in jeveration.config.NYU13)"""
        import torch.nn.functional as F
        from jeveration import config
        from jeveration.dense import resize_for_vision, to_predictions
        from jeveration.prompts import build_prefix, vision_tokens
        tasks = tasks or config.DENSE_TASKS
        gen = self.generator()
        m, out = gen.model, {t: [] for t in tasks}
        for image in np.asarray(images, dtype=np.uint8):
            im = torch.from_numpy(image)[None].to(self.device)
            x = resize_for_vision(im).repeat(len(tasks), 1, 1, 1)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                vis, grid = vision_tokens(m.visual, x)
                prefix = build_prefix(m.lm, gen.sptok, vis, grid, [gen.sptok.encode(config.DENSE_INSTRUCTIONS[t], cut=False) for t in tasks])
                hq = m.dense_states(prefix, vis, grid, len(gen.sptok.head_ids))
                for j, t in enumerate(tasks):
                    o = F.interpolate(m.dense_readout(t, hq[j:j + 1]).float(), size=tuple(im.shape[1:3]), mode="bilinear", align_corners=False)
                    out[t].append(to_predictions(t, o).cpu())
        return {t: torch.cat(v) for t, v in out.items()}
