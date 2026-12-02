"""jevlab: a memory-lean Jeveration text-to-image harness for a 12 GB GPU, with a swappable backbone.

The official pipeline keeps the LoRA as separate fp32 tensors (about 14.7 GB in total, too much for a 12 GB card). Here the
language model is loaded straight to the GPU in bf16 and the LoRA is merged into it module by module, so the whole
generator is about 9.4 GB. The backbone's weights can then be replaced in place:

    lab = JevLab()                          # Qwen3.5-4B + Jeveration LoRA merged  (the reference)
    ref = lab.logits(prompts, seeds)        # [n, 128, 8192] code logits, fp32 on the CPU
    lab.set_base("bonsai")                  # ternary Bonsai 2 4B weights + the same LoRA
    kl, top1 = compare(ref, lab.logits(prompts, seeds))
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.environ.get("TEVERATION_SOURCES", "sources")
sys.path.insert(0, ROOT + "/src/Jeveration")
sys.path.insert(0, ROOT + "/tools")

from bonsai_np import BonsaiPack, SafeTensors  # noqa: E402

QWEN = ROOT + "/models/Qwen3.5-4B"
CKPT = ROOT + "/models/official/jeveration.pt"
BONSAI = ROOT + "/models/bonsai2-4b/mlx-2bit"
KINDS = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj",
         "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
SMALL = ("linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight", "linear_attn.conv1d.weight", "linear_attn.A_log",
         "linear_attn.dt_bias", "linear_attn.norm.weight", "input_layernorm.weight", "post_attention_layernorm.weight",
         "self_attn.q_norm.weight", "self_attn.k_norm.weight")


def vperm(nv=32, nk=16, unit=128):
    return np.arange(nv * unit).reshape(nv // nk, nk, unit).transpose(1, 0, 2).reshape(-1)


class QwenWeights:
    """the original Qwen3.5-4B tensors, read lazily from the safetensors shards"""

    def __init__(self, folder=QWEN):
        self.idx = json.load(open(folder + "/model.safetensors.index.json"))["weight_map"]
        self.folder, self.sh = folder, {}

    def __getitem__(self, name):
        f = self.idx[name]
        if f not in self.sh:
            self.sh[f] = SafeTensors(self.folder + "/" + f)
        return np.asarray(self.sh[f][name], dtype=np.float32)


class JevLab:
    def __init__(self, device="cuda", out_proj_perm=None, visual=False):
        import jeveration.model as jm
        from jeveration import config
        from jeveration.backbone import load_text_tokenizer
        from jeveration.prompts import PromptTokenizer
        if os.environ.get("JEV_NO_FLA", "1") == "1":
            # Without Triton (stock Windows) the flash-linear-attention package cannot load and transformers' check for it
            # raises; use transformers' own pure-PyTorch gated delta rule instead (same maths).
            import transformers.utils.import_utils as iu
            iu.is_flash_linear_attention_available = lambda: False
        from transformers import AutoModelForImageTextToText
        self.config, self.dev = config, torch.device(device)
        self.out_proj_perm = out_proj_perm                       # None | "perm" | "inv": value-head order of Bonsai's out_proj input
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        t0 = time.time()
        full = AutoModelForImageTextToText.from_pretrained(QWEN, dtype=torch.bfloat16, device_map={"": device})
        lm = full.model.language_model
        vis = full.model.visual if visual else None            # the vision tower: only image-to-image and dense need it
        full.model.visual = None
        del full
        torch.cuda.empty_cache()
        jm.inject_lora = lambda lm_: 0                           # the LoRA is merged below instead of wrapped
        self.model = jm.Jeveration(lm, vis if vis is not None else nn.Identity())
        self.ck = torch.load(CKPT, map_location="cpu", mmap=True, weights_only=True)
        sd = self.ck["ema"]
        own = {n: p for n, p in self.model.named_parameters() if not n.startswith(("lm.", "visual."))}
        with torch.no_grad():
            for n, p in own.items():
                p.copy_(sd[n])
        self.model.to(self.dev).eval()
        self.qw, self.pack = QwenWeights(), None
        self.set_base("qwen")
        # the codebook, standardised as in training
        from safetensors import safe_open
        with safe_open(ROOT + "/models/tatitok/model.safetensors", "pt") as f:
            self.codebook = f.get_tensor("quantize.embedding.weight").float()
        self.model.set_codebook(self.codebook.to(self.dev), self.ck["lat_mean"], self.ck["lat_std"])
        from jeveration.prompts import SourcePromptTokenizer
        tok = load_text_tokenizer(QWEN)
        self.ptok, self.sptok = PromptTokenizer(tok), SourcePromptTokenizer(tok)
        print(f"JevLab ready in {time.time() - t0:.0f}s, GPU {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)

    # ---- backbone weights ----------------------------------------------------------------------------------------------------
    def bonsai_dense(self, L, kind):
        """the Bonsai effective weight in the original basis, computed on the GPU: (trit * scale) @ H_512 * signs -> fp32"""
        if self.pack is None:
            self.pack = BonsaiPack(BONSAI)
            self.H = torch.from_numpy(self.pack.H).to(self.dev)
        st, mod = self.pack.st, f"language_model.model.layers.{L}.{kind}"
        w = torch.from_numpy(np.ascontiguousarray(st[mod + ".weight"]).view(np.int32)).to(self.dev)        # [out, in/16] packed
        sc = torch.from_numpy(np.ascontiguousarray(st[mod + ".scales"]).astype(np.float32)).to(self.dev)   # [out, in/128]
        signs = torch.from_numpy(np.ascontiguousarray(st[mod + ".signs"]).astype(np.float32)).to(self.dev)
        lanes = torch.arange(16, device=self.dev, dtype=torch.int32) * 2
        t = ((w.unsqueeze(-1) >> lanes) & 3).reshape(w.shape[0], -1).float() - 1.0                          # trits
        wq = (t.view(t.shape[0], -1, 128) * sc.unsqueeze(-1)).view(t.shape[0], -1, 512)
        out = (wq @ self.H).reshape(t.shape[0], -1) * signs
        if kind == "linear_attn.out_proj" and self.out_proj_perm:
            p = torch.from_numpy(vperm()).to(self.dev)
            out = out[:, p] if self.out_proj_perm == "perm" else out[:, torch.argsort(p)]
        return out

    def lora_delta(self, L, kind):
        """Jeveration's update B @ A (alpha / rank = 1); self.lora_rank truncates it to its best rank-r approximation,
        self.lora_fn(A, B) -> (A, B) rewrites the factors first (quantization experiments)"""
        sd = self.ck["ema"]
        A = sd[f"lm.layers.{L}.{kind}.lora_A"].to(self.dev, torch.float32)
        B = sd[f"lm.layers.{L}.{kind}.lora_B"].to(self.dev, torch.float32)
        if getattr(self, "lora_fn", None) is not None:
            A, B = self.lora_fn(A, B)
        r = getattr(self, "lora_rank", None)
        if r is not None and r < A.shape[0]:
            Qb, Rb = torch.linalg.qr(B)
            Qa, Ra = torch.linalg.qr(A.T)
            U, S, Vh = torch.linalg.svd(Rb @ Ra.T)
            return (Qb @ (U[:, :r] * S[:r])) @ (Vh[:r] @ Qa.T)
        return B @ A

    @torch.no_grad()
    def set_base(self, base="qwen", lora=True, layers=None, kinds=None, small=False, embed=False, custom=None, verbose=True):
        """Rewrite the language model's matrices in place.
        base: "qwen" | "bonsai" for the layers / kinds selected (the others get Qwen's); lora: add Jeveration's update;
        small: also take Bonsai's full-precision tensors (norms, state path); embed: also Bonsai's token embedding;
        custom: f(L, kind, w_qwen_plus_lora [torch fp32]) -> torch fp32, applied last (for quantization experiments)."""
        lm, t0 = self.model.lm, time.time()
        layers = set(range(len(lm.layers))) if layers is None else set(layers)
        kinds = set(KINDS) if kinds is None else set(kinds)
        for L, layer in enumerate(lm.layers):
            for kind in KINDS:
                sub, attr = kind.split(".")
                if not hasattr(layer, sub):
                    continue
                lin = getattr(getattr(layer, sub), attr)
                use_b = base == "bonsai" and L in layers and kind in kinds
                if use_b:
                    w = self.bonsai_dense(L, kind)
                else:
                    w = torch.from_numpy(np.ascontiguousarray(self.qw[f"model.language_model.layers.{L}.{kind}.weight"])).to(self.dev, torch.float32)
                if lora:
                    w = w + self.lora_delta(L, kind)
                if custom is not None and L in layers and kind in kinds:
                    w = custom(L, kind, w)
                lin.weight.copy_(w.to(lin.weight.dtype))
            for name in SMALL:
                sub = name.split(".")[0]
                if not hasattr(layer, sub) and "layernorm" not in name:
                    continue
                qn = f"model.language_model.layers.{L}.{name}"
                if qn not in self.qw.idx:
                    continue
                p = layer.get_parameter(name)
                if small and base == "bonsai" and L in layers and ("layernorm" in name or sub in {k.split(".")[0] for k in kinds}):
                    if self.pack is None:
                        self.bonsai_dense(0, "mlp.gate_proj")
                    a = np.asarray(self.pack.st[f"language_model.model.layers.{L}.{name}"], dtype=np.float32).reshape(-1)
                    a = a.reshape(p.shape) if name != "linear_attn.conv1d.weight" else a.reshape(p.shape[0], p.shape[2], p.shape[1]).transpose(0, 2, 1)
                    if name.endswith(("layernorm.weight", "q_norm.weight", "k_norm.weight")):
                        a = a - 1.0          # the pack stores the gain; transformers' RMSNorm stores gain - 1
                else:
                    a = self.qw[qn]
                p.copy_(torch.from_numpy(np.ascontiguousarray(a)).to(p.device, p.dtype))
        if small and base == "bonsai" and len(layers) == len(lm.layers):
            g = np.asarray(self.pack.st["language_model.model.norm.weight"], dtype=np.float32) - 1.0
        else:
            g = self.qw["model.language_model.norm.weight"]
        lm.norm.weight.copy_(torch.from_numpy(np.ascontiguousarray(g)).to(lm.norm.weight.device, lm.norm.weight.dtype))
        emb = lm.embed_tokens.weight
        if embed and base == "bonsai":
            if self.pack is None:
                self.bonsai_dense(0, "mlp.gate_proj")
            t, s = self.pack.ternary("language_model.model.embed_tokens")
            signs = torch.from_numpy(np.asarray(self.pack.st["language_model.model.embed_tokens.signs"], dtype=np.float32)).to(self.dev)
            H = self.H
            for a in range(0, t.shape[0], 16384):
                tt = torch.from_numpy(t[a:a + 16384]).to(self.dev, torch.float32)
                ss = torch.from_numpy(s[a:a + 16384]).to(self.dev)
                e = (tt.view(tt.shape[0], -1, 128) * ss[..., None]).view(tt.shape[0], -1, 512) @ H
                emb[a:a + 16384].copy_((e.reshape(tt.shape[0], -1) * signs).to(emb.dtype))
        else:
            q = self.qw["model.language_model.embed_tokens.weight"]
            for a in range(0, q.shape[0], 32768):
                emb[a:a + 32768].copy_(torch.from_numpy(np.ascontiguousarray(q[a:a + 32768])).to(emb.device, emb.dtype))
        if verbose:
            print(f"  base={base} lora={lora} layers={len(layers)} kinds={len(kinds)} small={small} embed={embed} custom={custom is not None}  ({time.time() - t0:.0f}s)", flush=True)

    # ---- forward -------------------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def logits(self, prompts, seeds, batch=4, hidden=False):
        """one forward pass per (prompt, seed) with the random state drawn from the seed -> code logits [n, 128, 8192] (CPU fp32)"""
        from jeveration.random_state import sample_random_state
        out, hs = [], []
        for a in range(0, len(prompts), batch):
            ps, sds = prompts[a:a + batch], seeds[a:a + batch]
            ids, mask = self.ptok(ps)
            states, ts = [], []
            for s in sds:                                         # one generator per row: a row does not depend on its batch
                g = torch.Generator(device=self.dev).manual_seed(int(s))
                st, t = sample_random_state(self.model.mask_emb, self.model.codebook_std, 1, g)
                states.append(st); ts.append(t)
            state, t = torch.cat(states), torch.cat(ts)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                proj, u = self.model.decide(ids.to(self.dev), mask.to(self.dev), state, t)
                lg = self.model.code_head(proj.float()) + self.model.code_wide(u.float())
            out.append(lg.float().cpu())
            if hidden:
                hs.append(u.float().cpu())
        return (torch.cat(out), torch.cat(hs)) if hidden else torch.cat(out)


def compare(ref, x):
    """mean over positions of KL(ref || x) per sample, and the share of positions with the same top code"""
    lr, lx = torch.log_softmax(ref.double(), -1), torch.log_softmax(x.double(), -1)
    kl = (lr.exp() * (lr - lx)).sum(-1).mean(-1)
    top1 = (ref.argmax(-1) == x.argmax(-1)).float().mean(-1)
    return kl, top1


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


def warm_refit(lab, rank, suffix="", cache=ROOT + "/work/warm_U"):
    """set_base(custom=...) for the closed-form adapter re-fit of exp_warm.py: Bonsai weight + U_r U_r^T (B A + Wq - Wb)"""
    def f(L, kind, wb):
        wq = torch.from_numpy(np.ascontiguousarray(lab.qw[f"model.language_model.layers.{L}.{kind}.weight"])).to(lab.dev, torch.float32)
        D = lab.lora_delta(L, kind) + wq - wb
        U = torch.from_numpy(np.load(f"{cache}/{L}.{kind}{suffix}.npy")[:, :rank].astype(np.float32)).to(lab.dev)
        return wb + U @ (U.T @ D)
    return f
