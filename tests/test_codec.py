"""The pack encodings: bit packing, quantizers, the file. CPU only, no model needed."""
import torch

from teveration import codec as C


def test_hadamard_is_orthonormal():
    h = C.hadamard(512)
    assert torch.allclose(h @ h.T, torch.eye(512), atol=1e-5)


def test_block_for():
    assert C.block_for(2560) == 512 and C.block_for(9216) == 512 and C.block_for(768) == 256 and C.block_for(100) == 0


def test_bits_roundtrip():
    x = torch.rand(1003) > 0.5
    assert torch.equal(C.unpack_bits(C.pack_bits(x), 1003), x)


def test_nibbles_roundtrip():
    v = torch.randint(0, 16, (4096,))
    assert torch.equal(C.unpack_nibbles(C.pack_nibbles(v)).long(), v)


def test_trits_roundtrip_and_density():
    v = torch.randint(0, 3, (12347,))
    p = C.pack_trits(v)
    assert p.numel() == -(-12347 // 5) and p.dtype == torch.uint8
    assert torch.equal(C.unpack_trits(p)[:12347].long(), v)


def test_f16_and_raw():
    w = torch.randn(7, 5)
    a, e = C.encode_f16(w)
    assert torch.allclose(C.decode(a, e), w, atol=2e-3)
    i = torch.arange(10)
    a, e = C.encode_raw(i)
    assert torch.equal(C.decode(a, e), i)


def _rel(w, q):
    return float((w - q).norm() / w.norm())


def test_uniform_error_bounds():
    torch.manual_seed(0)
    w = torch.randn(64, 1024) * 0.02
    for bits, rot, bound in ((8, False, 0.02), (8, True, 0.02), (4, False, 0.25), (4, True, 0.25)):
        a, e = C.encode_uniform(w, bits, rotate=rot)
        q = C.decode(a, e)
        assert q.shape == w.shape and _rel(w, q) < bound, (bits, rot, _rel(w, q))
        assert e["enc"] == f"u{bits}" + ("r" if rot else "")


def test_uniform_is_idempotent():
    """a decoded matrix encodes to the same codes again: what is measured is what the file holds"""
    torch.manual_seed(1)
    w = torch.randn(16, 256)
    a, e = C.encode_uniform(w, 4)
    q = C.decode(a, e)
    a2, _ = C.encode_uniform(q, 4)
    assert torch.equal(a["codes"], a2["codes"])


def test_uniform_odd_shapes():
    torch.manual_seed(2)
    for shape in ((10, 300), (6, 3, 7, 7), (5, 128)):
        w = torch.randn(*shape)
        a, e = C.encode_uniform(w, 8, rotate=True)
        assert C.decode(a, e).shape == w.shape and _rel(w, C.decode(a, e)) < 0.03


def test_uniform_size():
    w = torch.randn(32, 1024)
    a, _ = C.encode_uniform(w, 4)
    assert a["codes"].numel() == 32 * 1024 // 2 and a["scale"].shape == (32, 8) and a["scale"].dtype == torch.float16


def test_zero_matrix():
    a, e = C.encode_uniform(torch.zeros(4, 256), 4)
    assert float(C.decode(a, e).abs().max()) == 0.0


def test_ternary_existing_matrix_is_exact():
    """ternary_arrays stores a given ternary matrix without loss: decode == ((trit * scale) @ H) * signs"""
    torch.manual_seed(3)
    rows, cols = 12, 1024
    codes = torch.randint(0, 3, (rows, cols), dtype=torch.uint8)
    scale = (torch.rand(rows, cols // 128) + 0.1).half()
    signs = C.default_signs(cols)
    a, e = C.ternary_arrays(codes, scale, signs)
    want = ((codes.float() - 1).view(rows, -1, 128) * scale.float().unsqueeze(-1)).view(rows, -1, 512) @ C.hadamard(512)
    want = want.reshape(rows, cols) * signs
    assert torch.allclose(C.decode(a, e), want, atol=1e-6)
    assert torch.allclose(C.decode(a, e, chunk_rows=5), want, atol=1e-6)          # chunked decoding gives the same


def test_ternary_quantizer():
    torch.manual_seed(4)
    w = torch.randn(20, 2560) * 0.02
    a, e = C.encode_ternary(w)
    q = C.decode(a, e)
    assert e["enc"] == "t" and 0.3 < _rel(w, q) < 0.6                              # ternary keeps the bulk, not the detail
    bits = 8 * sum(v.numel() * v.element_size() for v in a.values()) / w.numel()
    assert bits < 1.8, bits


def test_pack_file(tmp_path):
    torch.manual_seed(5)
    w1, w2, w3 = torch.randn(8, 512), torch.randn(3, 5), torch.randn(10, 2560)
    pw = C.PackWriter({"note": "test"})
    pw.add("a.weight", C.encode_uniform(w1, 4, rotate=True))
    pw.add("b", C.encode_f16(w2))
    pw.add("c.weight", C.encode_ternary(w3))
    path = pw.save(str(tmp_path / "t.safetensors"))
    pr = C.PackReader(path)
    assert set(pr.names()) == {"a.weight", "b", "c.weight"} and pr.info["note"] == "test" and "b" in pr
    assert _rel(w1, pr.get("a.weight")) < 0.25 and torch.allclose(pr.get("b"), w2, atol=2e-3)
    assert pr.get("c.weight", dtype=torch.float16).dtype == torch.float16
    assert pr.bits_per_weight("c.weight") < 1.9 and 4.0 < pr.bits_per_weight("a.weight") < 5.0
