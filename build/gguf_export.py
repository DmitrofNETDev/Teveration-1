"""Build the GGUF files of Teveration 1 (for the C++ runtime in cpp/, on PrismML's llama.cpp fork).

    python build/gguf_export.py backbone --sources sources --out gguf
    python build/gguf_export.py adapter  --sources sources --out gguf [--type Q4_0|F16]
    python build/gguf_export.py image    --sources sources --out gguf [--type Q|F32]

    backbone   PrismML's Ternary-Bonsai-2-4B-PTQ1_0.gguf with its 225 full-precision tensors (norm gains, linear-attention
               state path) replaced by the original Qwen3.5-4B ones: Jeveration's adapters were trained against those, and
               measured, Bonsai's own retrained versions cost quality. The 201 ternary tensors are copied bit for bit.
    adapter    the rank-512 low-rank path as a standard llama.cpp LoRA adapter (lora_a = A, lora_b = U, alpha = rank)
    image      everything that is not the language model: decision-token inputs, image head, dense heads, the 512-px
               decoder, the CLIP text tower with its tokenizer, the codebook, the prompt templates

Needs gguf-py of the fork (it knows the PTQ1_0 tensor type): --llama <checkout of PrismML-Eng/llama.cpp>.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sources import KINDS, BonsaiSource, QwenSource  # noqa: E402

LM = "model.language_model."
GGUF_KIND = {"mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down", "linear_attn.in_proj_qkv": "attn_qkv",
             "linear_attn.in_proj_z": "attn_gate", "linear_attn.out_proj": "ssm_out", "self_attn.q_proj": "attn_q",
             "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output"}
NK, NV_PER_K, HEAD_V = 16, 2, 128            # linear attention: 16 key heads, 32 value heads of 128


def v_tiled(n, head_dim):
    """index that takes the value heads from the checkpoint's grouped order to llama.cpp's tiled order (see the fork's
    conversion/qwen.py, _reorder_v_heads)"""
    return torch.arange(n).reshape(NK, NV_PER_K, head_dim).permute(1, 0, 2).reshape(n)


# ---- ggml block quantizers (bit-compatible with ggml's reference quantizers) ---------------------------------------------------
def q4_0(w):
    """float [rows, cols] (cols % 32 == 0) -> uint8 [rows, cols / 32 * 18]: per block of 32 a float16 scale and 32 nibbles"""
    r = w.float().reshape(-1, 32)
    idx = r.abs().argmax(1, keepdim=True)
    d = r.gather(1, idx) / -8.0
    d16 = d.to(torch.float16)
    inv = torch.where(d == 0, torch.zeros_like(d), 1.0 / d)
    q = (r * inv + 8.5).to(torch.int8).clamp(0, 15).to(torch.uint8)
    qs = q[:, :16] | (q[:, 16:] << 4)
    out = torch.cat([d16.view(torch.uint8).reshape(-1, 2), qs], 1)
    return out.reshape(w.shape[0], -1).cpu().numpy()


def q4_0_values(w):
    """what q4_0(w) decodes to (float32, same shape)"""
    r = w.float().reshape(-1, 32)
    d = r.gather(1, r.abs().argmax(1, keepdim=True)) / -8.0
    inv = torch.where(d == 0, torch.zeros_like(d), 1.0 / d)
    q = (r * inv + 8.5).to(torch.int8).clamp(0, 15).float()
    return ((q - 8.0) * d.to(torch.float16).float()).reshape(w.shape)


def q8_0_values(w):
    r = w.float().reshape(-1, 32)
    d = r.abs().amax(1, keepdim=True) / 127.0
    inv = torch.where(d == 0, torch.zeros_like(d), 1.0 / d)
    return (torch.round(r * inv).clamp(-127, 127) * d.to(torch.float16).float()).reshape(w.shape)


def q8_0(w):
    """float [rows, cols] -> uint8 [rows, cols / 32 * 34]: per block of 32 a float16 scale and 32 int8"""
    r = w.float().reshape(-1, 32)
    d = r.abs().amax(1, keepdim=True) / 127.0
    inv = torch.where(d == 0, torch.zeros_like(d), 1.0 / d)
    q = torch.round(r * inv).clamp(-127, 127).to(torch.int8)
    out = torch.cat([d.to(torch.float16).view(torch.uint8).reshape(-1, 2), q.view(torch.uint8)], 1)
    return out.reshape(w.shape[0], -1).cpu().numpy()


def add(writer, gguf, name, w, qtype="F32", dev="cpu"):
    """add a tensor; qtype F32 | F16 | Q4_0 | Q8_0 (the quantized types need a 2-d tensor whose row length is a multiple of 32)"""
    w = w.detach()
    if qtype in ("Q4_0", "Q8_0") and (w.dim() != 2 or w.shape[1] % 32):
        qtype = "F32"
    if qtype == "F32":
        writer.add_tensor(name, w.float().cpu().numpy())
    elif qtype == "F16":
        writer.add_tensor(name, w.to(torch.float16).cpu().numpy())
    else:
        data = (q4_0 if qtype == "Q4_0" else q8_0)(w.to(dev))
        writer.add_tensor(name, data, raw_dtype=getattr(gguf.GGMLQuantizationType, qtype))


# ---- backbone --------------------------------------------------------------------------------------------------------------
def qwen_small(qw, name):
    """the Qwen3.5-4B tensor that belongs under a full-precision GGUF tensor name, converted as the fork's converter does"""
    if name == "output_norm.weight":
        return qw.get(LM + "norm.weight") + 1
    _, L, rest = name.split(".", 2)
    p = f"{LM}layers.{L}."
    if rest == "attn_norm.weight":
        return qw.get(p + "input_layernorm.weight") + 1
    if rest == "post_attention_norm.weight":
        return qw.get(p + "post_attention_layernorm.weight") + 1
    if rest in ("attn_q_norm.weight", "attn_k_norm.weight"):
        return qw.get(p + f"self_attn.{rest[5]}_norm.weight") + 1
    if rest == "ssm_norm.weight":
        return qw.get(p + "linear_attn.norm.weight")
    if rest == "ssm_a":
        return (-torch.exp(qw.get(p + "linear_attn.A_log")))[v_tiled(NK * NV_PER_K, 1)]
    if rest == "ssm_dt.bias":
        return qw.get(p + "linear_attn.dt_bias")[v_tiled(NK * NV_PER_K, 1)]
    if rest in ("ssm_alpha.weight", "ssm_beta.weight"):
        return qw.get(p + f"linear_attn.in_proj_{'a' if 'alpha' in rest else 'b'}.weight")[v_tiled(NK * NV_PER_K, 1)]
    if rest == "ssm_conv1d.weight":
        w = qw.get(p + "linear_attn.conv1d.weight").squeeze()
        qk = w.shape[0] - NK * NV_PER_K * HEAD_V
        return torch.cat([w[:qk], w[qk:][v_tiled(NK * NV_PER_K * HEAD_V, HEAD_V)]])
    raise KeyError(name)


def export_backbone(a, gguf):
    src = a.sources + "/models/bonsai2-4b/gguf/Ternary-Bonsai-2-4B-PTQ1_0.gguf"
    reader, qw = gguf.GGUFReader(src), QwenSource(a.sources + "/models/Qwen3.5-4B")
    path = f"{a.out}/Teveration-1-backbone-PTQ1_0.gguf"
    writer = gguf.GGUFWriter(path, arch="qwen35")
    for f in reader.fields.values():
        if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."):
            continue
        vt = f.types[0]
        val = "Teveration-1 backbone" if f.name == "general.name" else f.contents()
        writer.add_key_value(f.name, val, vt, sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)
    writer.add_string("teveration.backbone.ternary", "prism-ml/Ternary-Bonsai-2-4B-gguf, PTQ1_0, unchanged")
    writer.add_string("teveration.backbone.full_precision", "Qwen/Qwen3.5-4B, norm gains and linear-attention state path")
    data, worst = {}, (1.0, "")
    for t in reader.tensors:
        if t.tensor_type.name == "PTQ1_0":
            data[t.name] = t.data
            continue
        new = qwen_small(qw, t.name).float().numpy()
        old = np.asarray(t.data, dtype=np.float32)
        assert new.shape == old.shape, (t.name, new.shape, old.shape)
        c = float(np.corrcoef(new.ravel(), old.ravel())[0, 1])       # Bonsai retrained these a little: close, never equal
        worst = min(worst, (c, t.name))
        data[t.name] = new
    print(f"  full-precision tensors replaced; lowest correlation with Bonsai's own: {worst[0]:.4f} ({worst[1]})")
    assert worst[0] > 0.8, "a converted Qwen tensor does not line up with the GGUF layout"
    for t in reader.tensors:
        writer.add_tensor_info(t.name, t.data.shape, data[t.name].dtype, data[t.name].nbytes, t.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for t in reader.tensors:
        writer.write_tensor_data(data[t.name])
    writer.close()
    return path


# ---- adapter ---------------------------------------------------------------------------------------------------------------
def export_adapter(a, gguf):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = a.sources + "/models/"
    qw, bonsai = QwenSource(m + "Qwen3.5-4B"), BonsaiSource(m + "bonsai2-4b/mlx-2bit")
    ck = torch.load(m + "official/jeveration.pt", map_location="cpu", mmap=True, weights_only=True)["ema"]
    path = f"{a.out}/Teveration-1-adapter-{a.tag or a.type}.gguf"
    writer = gguf.GGUFWriter(path, arch="qwen35")
    writer.add_string("general.type", "adapter")
    writer.add_string("general.name", "Teveration-1 adapter")
    writer.add_string("adapter.type", "lora")
    writer.add_float32("adapter.lora.alpha", float(a.rank))                    # scale = alpha / rank = 1
    writer.add_string("teveration.adapter.fit", "closed form: U U^T (B A + Wq - T), see build/refit.py")
    t0, n = time.time(), 0
    for L in range(32):
        for kind in KINDS:
            stem = f"layers.{L}.{kind}"
            if LM + stem + ".weight" not in qw.idx:
                continue
            wb = bonsai.dense("language_model.model." + stem, dev)
            D = ck[f"lm.{stem}.lora_B"].to(dev, torch.float32) @ ck[f"lm.{stem}.lora_A"].to(dev, torch.float32)
            D += qw.get(LM + stem + ".weight").to(dev, torch.float32) - wb
            U = torch.from_numpy(np.load(f"{a.sources}/work/warm_U/{L}.{kind}.npy")[:, :a.rank].astype(np.float32)).to(dev)
            A = U.T @ D
            ta = tb = a.type
            if L < a.hi_layers:
                ta = tb = "Q8_0"
            ta, tb = a.a_type or ta, a.b_type or tb
            if tb in ("Q4_0", "Q8_0") and not a.plain:
                # the factors are rounded one after the other: U first, then A is solved again for the rounded U
                # (least squares, A = (Uq^T Uq)^-1 Uq^T D), so A absorbs what rounding U lost
                Uq = (q4_0_values if tb == "Q4_0" else q8_0_values)(U).double()
                A = torch.linalg.solve(Uq.T @ Uq, Uq.T @ D.double()).float()
            # the value heads of the linear-attention layers are stored grouped in the checkpoint and tiled in llama.cpp
            if kind == "linear_attn.in_proj_qkv":
                qk = U.shape[0] - NK * NV_PER_K * HEAD_V
                U = torch.cat([U[:qk], U[qk:][v_tiled(NK * NV_PER_K * HEAD_V, HEAD_V).to(dev)]])
            elif kind == "linear_attn.in_proj_z":
                U = U[v_tiled(U.shape[0], HEAD_V).to(dev)]
            elif kind == "linear_attn.out_proj":
                A = A[:, v_tiled(A.shape[1], HEAD_V).to(dev)]
            name = f"blk.{L}.{GGUF_KIND[kind]}.weight"
            add(writer, gguf, name + ".lora_a", A, ta, dev)
            add(writer, gguf, name + ".lora_b", U, tb, dev)
            n += 1
            del wb, D, U, A
        print(f"  adapter layer {L}  ({time.time() - t0:.0f}s)", flush=True)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"  {n} matrices")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("backbone", "adapter", "image"))
    ap.add_argument("--sources", default=os.environ.get("TEVERATION_SOURCES", "sources"))
    ap.add_argument("--llama", default=None, help="checkout of the PrismML llama.cpp fork (default: <sources>/src/llama.cpp-prism)")
    ap.add_argument("--out", default="gguf")
    ap.add_argument("--type", default=None)
    ap.add_argument("--rank", type=int, default=512)
    ap.add_argument("--a-type", default=None, help="adapter: type of the A factors (default: --type)")
    ap.add_argument("--b-type", default=None, help="adapter: type of the U factors (default: --type)")
    ap.add_argument("--hi-layers", type=int, default=0, help="adapter: the first N layers get Q8_0 factors")
    ap.add_argument("--tag", default=None, help="adapter: label in the file name (default: --type)")
    ap.add_argument("--plain", action="store_true", help="adapter: round both factors independently (no re-solve of A)")
    a = ap.parse_args()
    sys.path.insert(0, (a.llama or a.sources + "/src/llama.cpp-prism") + "/gguf-py")
    import gguf
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    with torch.no_grad():
        if a.what == "backbone":
            path = export_backbone(a, gguf)
        elif a.what == "adapter":
            a.type = a.type or "Q4_0"
            path = export_adapter(a, gguf)
        else:
            from gguf_image import export_image
            a.type = a.type or "Q"
            path = export_image(a, gguf, add)
    print(f"{path}  {os.path.getsize(path) / 1e9:.3f} GB  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
