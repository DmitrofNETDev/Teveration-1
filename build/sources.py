"""Readers of the two source backbones: the original Qwen3.5-4B shards and PrismML's ternary Bonsai 2 4B pack."""
import json
import mmap
import struct

import numpy as np
import torch

# the ten kinds of matrices Jeveration adapts (and Bonsai stores as ternary), by their module path inside a layer
KINDS = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj",
         "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
NP = {"F32": np.float32, "F16": np.float16, "U32": np.uint32, "BF16": np.uint16, "I64": np.int64, "U8": np.uint8}


class SafeTensors:
    """a memory-mapped safetensors file -> numpy (torch has no loader for every dtype used here)"""

    def __init__(self, path):
        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.h = json.loads(self.f.read(n))
        self.h.pop("__metadata__", None)
        self.base = 8 + n
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)

    def keys(self):
        return self.h.keys()

    def __getitem__(self, k):
        v = self.h[k]
        a, b = v["data_offsets"]
        x = np.frombuffer(self.mm, dtype=NP[v["dtype"]], count=(b - a) // np.dtype(NP[v["dtype"]]).itemsize, offset=self.base + a)
        x = x.reshape(v["shape"])
        if v["dtype"] == "BF16":                      # bfloat16 -> float32: the 16 bits are the top half of a float32
            x = (x.astype(np.uint32) << 16).view(np.float32)
        return x


class QwenSource:
    def __init__(self, folder):
        self.idx = json.load(open(folder + "/model.safetensors.index.json"))["weight_map"]
        self.folder, self.sh = folder, {}

    def names(self):
        return list(self.idx)

    def get(self, name):
        f = self.idx[name]
        if f not in self.sh:
            self.sh[f] = SafeTensors(self.folder + "/" + f)
        return torch.from_numpy(np.array(self.sh[f][name], dtype=np.float32))


class BonsaiSource:
    """Ternary Bonsai 2 (MLX 2-bit pack). A linear is  y = Wq FWHT_512(x * signs) / sqrt(512)  with  Wq = trit * group scale;
    the pack stores 2-bit codes (trit + 1), 16 per uint32, the scales (float16, one per 128 weights) and the signs."""

    def __init__(self, folder):
        self.st = SafeTensors(folder + "/model.safetensors")

    def ternary(self, mod, dev="cpu", chunk=32768):
        """-> (codes uint8 [rows, cols] in {0, 1, 2}, scales [rows, cols / 128], signs [cols] in {-1, 1})"""
        w = self.st[mod + ".weight"]
        lanes = torch.arange(16, device=dev, dtype=torch.int32) * 2
        parts = []
        for a in range(0, w.shape[0], chunk):
            x = torch.from_numpy(np.ascontiguousarray(w[a:a + chunk]).view(np.int32)).to(dev)
            parts.append(((x.unsqueeze(-1) >> lanes) & 3).reshape(x.shape[0], -1).to(torch.uint8))
        codes = torch.cat(parts)
        assert int(codes.max()) <= 2, "a 2-bit code of 3: not a ternary matrix"
        scale = torch.from_numpy(np.array(self.st[mod + ".scales"], dtype=np.float32))
        signs = torch.from_numpy(np.array(self.st[mod + ".signs"], dtype=np.float32))
        return codes, scale, signs

    def dense(self, mod, dev="cpu", block=512, group=128):
        """the effective weight in the original basis, float32 [rows, cols]:  ((trit * scale) @ H_block) * signs"""
        codes, scale, signs = self.ternary(mod, dev)
        rows = codes.shape[0]
        h = torch.ones(1, 1)
        while h.shape[0] < block:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        h = (h / block ** 0.5).to(dev)
        q = (codes.float() - 1).view(rows, -1, group) * scale.to(dev).unsqueeze(-1)
        return (q.view(rows, -1, block) @ h).reshape(rows, -1) * signs.to(dev)
