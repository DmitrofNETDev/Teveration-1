"""Post-training rounding of a weight matrix, for the "what does no-retraining cost" probes. Not the final quantizers:
the plan trains with the quantizer in the loop."""
import numpy as np
import torch

_H = {}


def _hadamard(n, device):
    if (n, device) not in _H:
        h = torch.ones(1, 1, dtype=torch.float32)
        while h.shape[0] < n:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        _H[(n, device)] = (h / np.sqrt(n)).to(device)
    return _H[(n, device)]


def _block(width, limit=512):
    b = limit
    while b >= 64 and width % b:
        b //= 2
    return b if b >= 64 else 0


def ternary_plain(w, group=128):
    """round to {-1, 0, 1} * scale with one least-squares scale per group of `group` weights along the input axis"""
    shp = w.shape
    w2 = w.reshape(shp[0], -1).float()
    pad = (-w2.shape[1]) % group
    r = torch.nn.functional.pad(w2, (0, pad)).view(shp[0], -1, group)
    s = r.abs().mean(-1, keepdim=True)
    t = (r / s.clamp_min(1e-12)).round().clamp(-1, 1)
    s2 = (r * t).sum(-1, keepdim=True) / (t * t).sum(-1, keepdim=True).clamp_min(1)
    return (t * s2).view(shp[0], -1)[:, :w2.shape[1]].reshape(shp)


def ternary_rot(w, group=128):
    """the same in a sign-flipped, blockwise Walsh-Hadamard rotated input basis (PrismML's layout), rotated back"""
    if w.dim() != 2:
        return ternary_plain(w, group)
    b = _block(w.shape[1])
    if not b:
        return ternary_plain(w, group)
    H = _hadamard(b, w.device)
    g = torch.Generator(device="cpu").manual_seed(w.shape[1])
    signs = (torch.randint(0, 2, (w.shape[1],), generator=g).float() * 2 - 1).to(w.device)
    r = ((w.float() * signs).view(w.shape[0], -1, b) @ H).reshape(w.shape)
    q = ternary_plain(r, group)
    return (q.view(w.shape[0], -1, b) @ H).reshape(w.shape) * signs


def uniform_q(w, bits, group=128):
    """symmetric uniform quantizer with `bits` bits and one scale per group"""
    shp = w.shape
    w2 = w.reshape(shp[0], -1).float()
    pad = (-w2.shape[1]) % group
    r = torch.nn.functional.pad(w2, (0, pad)).view(shp[0], -1, group)
    n = 2 ** (bits - 1) - 1
    s = r.abs().amax(-1, keepdim=True).clamp_min(1e-12) / n
    return ((r / s).round().clamp(-n, n) * s).view(shp[0], -1)[:, :w2.shape[1]].reshape(shp)


def uniform_rot(w, bits, group=128):
    if w.dim() != 2:
        return uniform_q(w, bits, group)
    b = _block(w.shape[1])
    if not b:
        return uniform_q(w, bits, group)
    H = _hadamard(b, w.device)
    g = torch.Generator(device="cpu").manual_seed(w.shape[1])
    signs = (torch.randint(0, 2, (w.shape[1],), generator=g).float() * 2 - 1).to(w.device)
    r = ((w.float() * signs).view(w.shape[0], -1, b) @ H).reshape(w.shape)
    q = uniform_q(r, bits, group)
    return (q.view(w.shape[0], -1, b) @ H).reshape(w.shape) * signs


@torch.no_grad()
def round_module(module, fn, min_numel=500_000, name_filter=None):
    """apply fn to every weight matrix of the module with at least min_numel entries; returns how many parameters it touched"""
    n = 0
    for name, p in module.named_parameters():
        if p.dim() == 2 and p.numel() >= min_numel and (name_filter is None or name_filter(name)):
            p.copy_(fn(p.detach().float()).to(p.dtype))
            n += p.numel()
    return n
