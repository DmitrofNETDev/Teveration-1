"""Ternary Bonsai 2 (MLX 2-bit pack) -> numpy. Torch-free reader of the packed language model.

    pack = BonsaiPack("sources/models/bonsai2-4b/mlx-2bit")
    t, s = pack.ternary("language_model.model.layers.0.mlp.gate_proj")   # trits int8 [out, in] in {-1,0,1}, scales f32 [out, in/128]
    W = pack.dense("language_model.model.layers.0.mlp.gate_proj")        # effective weight in the ORIGINAL basis, f32 [out, in]

Semantics (runtime/runtime.py of the pack): a linear is  y = Wq @ FWHT_512(x * signs) / sqrt(512),  Wq = trit * group_scale,
so the effective weight is  W = (Wq @ H_blk) / sqrt(512) * signs.  The embedding is rotated the other way:
E = FWHT_512(Eq[idx]) / sqrt(512) * signs.
"""
import json, mmap, struct
import numpy as np

NP = {"F32": np.float32, "F16": np.float16, "U32": np.uint32, "BF16": np.uint16, "I64": np.int64, "U8": np.uint8}


class SafeTensors:
    def __init__(self, path):
        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.h = json.loads(self.f.read(n)); self.h.pop("__metadata__", None)
        self.base = 8 + n
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)

    def keys(self):
        return self.h.keys()

    def __getitem__(self, k):
        v = self.h[k]; a, b = v["data_offsets"]
        x = np.frombuffer(self.mm, dtype=NP[v["dtype"]], count=(b - a) // np.dtype(NP[v["dtype"]]).itemsize, offset=self.base + a)
        x = x.reshape(v["shape"])
        if v["dtype"] == "BF16":                      # bfloat16 -> float32: the 16 bits are the top half of a float32
            x = (x.astype(np.uint32) << 16).view(np.float32)
        return x


def hadamard(n):
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


class BonsaiPack:
    def __init__(self, folder, block=512):
        self.st = SafeTensors(folder + "/model.safetensors")
        self.block, self.H = block, hadamard(block) / np.sqrt(block)

    def ternary(self, mod):
        w, s, b = self.st[mod + ".weight"], self.st[mod + ".scales"].astype(np.float32), self.st[mod + ".biases"].astype(np.float32)
        rows, words = w.shape
        codes = np.empty((rows, words * 16), dtype=np.int8)
        for lane in range(16):
            codes[:, lane::16] = (w >> np.uint32(2 * lane)) & np.uint32(3)
        assert codes.max() <= 2, "a 2-bit code of 3: not ternary"
        assert np.array_equal(b, -s), "bias != -scale: not the ternary layout"
        return codes - 1, s

    def rotated(self, mod):
        """the stored weight Wq = trit * scale, in the rotated basis"""
        t, s = self.ternary(mod)
        return (t.reshape(t.shape[0], -1, 128).astype(np.float32) * s[..., None]).reshape(t.shape[0], -1)

    def dense(self, mod):
        wq, signs = self.rotated(mod), self.st[mod + ".signs"].astype(np.float32)
        w = (wq.reshape(wq.shape[0], -1, self.block) @ self.H).reshape(wq.shape)
        return w * signs[None, :]
