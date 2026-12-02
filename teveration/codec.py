"""Weight encodings of a Teveration pack, and the pack file itself.

A pack is a plain safetensors file. Every logical tensor `name` is stored as one or more arrays `name::codes`,
`name::scale`, `name::signs`, and the file's metadata holds one JSON table {name: {"enc": ..., "shape": ..., ...}}.

    enc     stored arrays                              meaning
    f16     codes (float16)                            the tensor in half precision
    raw     codes (any dtype)                          the tensor as it is
    u8      codes int8 [rows, cols'], scale f16        w = codes * scale, one scale per group of 128 weights of a row
    u4      codes nibbles (2 per byte), scale f16      the same with 4 bits (levels -7 .. 7)
    u4r/u8r + signs (1 bit per input column)           the same in a rotated input basis:  w = (q @ H_b) * signs
    t       codes base 3 (5 trits per byte), scale     w = ((trit * scale) @ H_b) * signs,  trit in {-1, 0, 1}:
            f16, signs                                 1.6 bits per weight; the layout of PrismML's ternary Bonsai

H_b is the orthonormal Walsh-Hadamard matrix of size b (b = 512 where the row length allows it), applied blockwise along a
row; cols' is the row length padded to a multiple of the group size. All decoders run on any device.
"""
import json

import torch

GROUP = 128
_H, _LUT = {}, {}


# ---- small tools -----------------------------------------------------------------------------------------------------------------
def hadamard(n, device="cpu"):
    """the orthonormal Walsh-Hadamard matrix of size n (a power of two)"""
    key = (n, str(device))
    if key not in _H:
        h = torch.ones(1, 1, dtype=torch.float32)
        while h.shape[0] < n:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        _H[key] = (h / n ** 0.5).to(device)
    return _H[key]


def block_for(width, limit=512):
    """the rotation block of a row of `width` weights: the largest power of two <= limit that divides it, 0 if below 64"""
    b = limit
    while b >= 64 and width % b:
        b //= 2
    return b if b >= 64 else 0


def default_signs(width):
    """the fixed pseudo-random sign pattern of a rotated basis (stored in the pack, so the generator is not part of the format)"""
    g = torch.Generator(device="cpu").manual_seed(width)
    return torch.randint(0, 2, (width,), generator=g).float() * 2 - 1


def pack_bits(positive):
    """bool [n] -> uint8 [ceil(n / 8)], bit i of byte j = element 8 j + i"""
    b = positive.flatten().to(torch.uint8)
    b = torch.nn.functional.pad(b, (0, (-b.numel()) % 8)).view(-1, 8)
    return (b * (2 ** torch.arange(8, dtype=torch.uint8, device=b.device))).sum(1).to(torch.uint8)


def unpack_bits(data, n):
    bits = (data.to(torch.int16).unsqueeze(1) >> torch.arange(8, device=data.device, dtype=torch.int16)) & 1
    return bits.flatten()[:n].bool()


def pack_nibbles(v):
    """integers 0 .. 15, flat with an even count -> uint8, low nibble first"""
    v = v.flatten().to(torch.uint8).view(-1, 2)
    return v[:, 0] | (v[:, 1] << 4)


def unpack_nibbles(data):
    return torch.stack([data & 15, data >> 4], 1).flatten()


def pack_trits(v):
    """integers 0 .. 2, flat -> uint8 with 5 values per byte (base 3, least significant first), zero padded"""
    v = v.flatten().to(torch.uint8)
    v = torch.nn.functional.pad(v, (0, (-v.numel()) % 5)).view(-1, 5)
    return (v * torch.tensor([1, 3, 9, 27, 81], dtype=torch.uint8, device=v.device)).sum(1).to(torch.uint8)


def unpack_trits(data):
    """uint8 -> integers 0 .. 2 (int8), 5 per byte"""
    dev = str(data.device)
    if dev not in _LUT:
        b = torch.arange(243, dtype=torch.int16)
        _LUT[dev] = torch.stack([(b // 3 ** i) % 3 for i in range(5)], 1).to(torch.int8).to(data.device)
    return _LUT[dev][data.long()].flatten()


def _rotate(w2, signs, block):
    return ((w2 * signs).view(w2.shape[0], -1, block) @ hadamard(block, w2.device)).reshape(w2.shape)


def _unrotate(q, signs, block):
    return (q.view(q.shape[0], -1, block) @ hadamard(block, q.device)).reshape(q.shape) * signs


def _safe_scale(s):
    """a scale as it will be stored: float16, never zero, never infinite"""
    return s.clamp(1e-7, 6.0e4).to(torch.float16)


# ---- encoders: tensor -> ({suffix: array}, entry) -----------------------------------------------------------------------------------
def encode_f16(w):
    h = w.detach().to(torch.float16)
    assert torch.isfinite(h).all(), "a value does not fit half precision"
    return {"codes": h.cpu()}, {"enc": "f16", "shape": list(w.shape)}


def encode_raw(w):
    return {"codes": w.detach().cpu()}, {"enc": "raw", "shape": list(w.shape)}


def encode_uniform(w, bits, rotate=False, group=GROUP):
    """symmetric uniform quantizer, 4 or 8 bits, one scale per group of a row; rotate: in the Hadamard-rotated input basis"""
    assert bits in (4, 8)
    shape = list(w.shape)
    w2 = w.detach().reshape(shape[0], -1).float()
    cols = w2.shape[1]
    entry = {"enc": f"u{bits}", "shape": shape, "group": group}
    arrays = {}
    block = block_for(cols) if rotate and w.dim() == 2 else 0
    if block:
        signs = default_signs(cols).to(w2.device)
        w2 = _rotate(w2, signs, block)
        entry.update(enc=f"u{bits}r", block=block)
        arrays["signs"] = pack_bits(signs > 0).cpu()
    r = torch.nn.functional.pad(w2, (0, (-cols) % group)).view(shape[0], -1, group)
    n = 2 ** (bits - 1) - 1
    s16 = _safe_scale(r.abs().amax(-1) / n)
    q = (r / s16.float().unsqueeze(-1)).round().clamp(-n, n).to(torch.int8).view(shape[0], -1)
    arrays["codes"] = (q if bits == 8 else pack_nibbles(q + 8)).cpu()
    arrays["scale"] = s16.cpu()
    return arrays, entry


def ternary_arrays(codes, scale, signs, block=512, group=GROUP):
    """An existing ternary matrix -> pack arrays. codes [rows, cols] in {0, 1, 2} (trit + 1), scale [rows, cols / group],
    signs [cols] in {-1, 1}."""
    rows, cols = codes.shape
    assert cols % block == 0 and cols % group == 0 and int(codes.max()) <= 2
    return ({"codes": pack_trits(codes).cpu(), "scale": scale.to(torch.float16).cpu(), "signs": pack_bits(signs > 0).cpu()},
            {"enc": "t", "shape": [rows, cols], "group": group, "block": block})


def encode_ternary(w, group=GROUP):
    """Round a float matrix to ternary in the rotated basis, one least-squares scale per group. (The released backbone is
    not made this way: its trits are PrismML's trained ones. This is the plain quantizer, for other matrices and tests.)"""
    assert w.dim() == 2
    block = block_for(w.shape[1])
    assert block and w.shape[1] % group == 0, "row length must be a multiple of 128"
    signs = default_signs(w.shape[1]).to(w.device)
    r = _rotate(w.detach().float(), signs, block).view(w.shape[0], -1, group)
    s = r.abs().mean(-1, keepdim=True).clamp_min(1e-12)
    t = (r / s).round().clamp(-1, 1)
    s2 = _safe_scale((r * t).sum(-1) / (t * t).sum(-1).clamp_min(1))
    return ternary_arrays((t + 1).to(torch.uint8).view(w.shape[0], -1), s2, signs, block, group)


# ---- decoder ---------------------------------------------------------------------------------------------------------------------
def decode(arrays, entry, device="cpu", dtype=torch.float32, chunk_rows=16380):
    """pack arrays (on any device) + their entry -> the tensor on `device` in `dtype`"""
    enc, shape = entry["enc"], entry["shape"]
    if enc in ("f16", "raw"):
        x = arrays["codes"].to(device)
        return x.to(dtype) if x.is_floating_point() else x
    rows, cols = shape[0], 1
    for d in shape[1:]:
        cols *= d
    group = entry["group"]
    padded = cols + (-cols) % group
    block = entry.get("block", 0)
    signs = (unpack_bits(arrays["signs"].to(device), cols).float() * 2 - 1) if block else None
    codes, scale = arrays["codes"].to(device), arrays["scale"].to(device)
    out = torch.empty(rows, cols, dtype=dtype, device=device)
    step = max(5, chunk_rows - chunk_rows % 5)                      # a multiple of 5 rows starts on a byte in every packing
    for a in range(0, rows, step):
        b = min(rows, a + step)
        if enc == "t":
            lo, hi = a * cols // 5, -(-b * cols // 5)
            q = unpack_trits(codes[lo:hi])[:(b - a) * cols].float() - 1
        elif enc.startswith("u4"):
            q = unpack_nibbles(codes[a * padded // 2:b * padded // 2]).float() - 8
        else:
            q = codes[a:b].float()
        q = (q.view(b - a, -1, group) * scale[a:b].float().unsqueeze(-1)).view(b - a, -1)[:, :cols]
        if block:
            q = _unrotate(q, signs, block)
        out[a:b] = q.to(dtype)
    return out.view(shape)


# ---- the pack file ---------------------------------------------------------------------------------------------------------------
class PackWriter:
    def __init__(self, info=None):
        self.arrays, self.table, self.info = {}, {}, dict(info or {})

    def add(self, name, encoded):
        arrays, entry = encoded
        assert name not in self.table, name
        for k, v in arrays.items():
            self.arrays[f"{name}::{k}"] = v.contiguous()
        self.table[name] = entry

    def nbytes(self):
        return sum(v.numel() * v.element_size() for v in self.arrays.values())

    def save(self, path):
        from safetensors.torch import save_file
        save_file(self.arrays, path, metadata={"teveration": "1", "table": json.dumps(self.table), "info": json.dumps(self.info)})
        return path


class PackReader:
    def __init__(self, path):
        from safetensors import safe_open
        self.path = path
        self.f = safe_open(path, framework="pt", device="cpu")
        meta = self.f.metadata() or {}
        assert meta.get("teveration") == "1", f"{path} is not a Teveration 1 pack"
        self.table, self.info = json.loads(meta["table"]), json.loads(meta.get("info", "{}"))
        self._keys = set(self.f.keys())

    def names(self):
        return list(self.table)

    def __contains__(self, name):
        return name in self.table

    def arrays(self, name):
        return {k: self.f.get_tensor(f"{name}::{k}") for k in ("codes", "scale", "signs") if f"{name}::{k}" in self._keys}

    def get(self, name, device="cpu", dtype=torch.float32):
        return decode(self.arrays(name), self.table[name], device, dtype)

    def bits_per_weight(self, name):
        n = 1
        for d in self.table[name]["shape"]:
            n *= d
        return 8 * sum(v.numel() * v.element_size() for v in self.arrays(name).values()) / max(n, 1)
