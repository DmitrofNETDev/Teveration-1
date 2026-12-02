"""The export helpers that need no model files: the block quantizers and the value-head reordering. CPU only."""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build"))
import gguf_export as G  # noqa: E402

gguf = pytest.importorskip("gguf")


@pytest.mark.parametrize("name,fn,values", [("Q4_0", G.q4_0, G.q4_0_values), ("Q8_0", G.q8_0, G.q8_0_values)])
def test_quantizers_match_ggml(name, fn, values):
    """the torch quantizers write the same bytes as gguf-py's reference ones, and *_values is what those bytes decode to"""
    torch.manual_seed(0)
    w = torch.randn(48, 1024) * 0.05
    w[3] = 0                                                       # an all-zero block
    qt = getattr(gguf.GGMLQuantizationType, name)
    mine = fn(w)
    assert np.array_equal(mine, gguf.quants.quantize(w.numpy(), qt))
    back = gguf.quants.dequantize(mine, qt)
    assert np.allclose(back, values(w).numpy(), atol=1e-7)
    rel = float(np.linalg.norm(back - w.numpy()) / np.linalg.norm(w.numpy()))
    assert rel < (0.12 if name == "Q4_0" else 0.01), rel


def test_sizes():
    w = torch.randn(4, 64)
    assert G.q4_0(w).shape == (4, 2 * 18) and G.q8_0(w).shape == (4, 2 * 34)


def test_value_head_reordering():
    """grouped (by key head) -> tiled: [k0v0, k0v1, k1v0, k1v1, ...] -> [k0v0, k1v0, ..., k0v1, k1v1, ...]"""
    idx = G.v_tiled(32, 1)
    assert sorted(idx.tolist()) == list(range(32))
    assert idx[:4].tolist() == [0, 2, 4, 6] and idx[16:20].tolist() == [1, 3, 5, 7]
    big = G.v_tiled(32 * 128, 128)
    assert big[:128].tolist() == list(range(128)) and int(big[128]) == 256      # whole heads move, not single channels
