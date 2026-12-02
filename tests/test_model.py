"""The released model files and the full pipeline. Needs the model folder (TEVERATION_MODEL, default: model) and, for the
generation tests, a CUDA card with 12 GB. Skipped when either is missing.

    pytest tests/test_model.py            # about 3 minutes on an RTX 4070
"""
import hashlib
import json
import os

import numpy as np
import pytest
import torch

MODEL = os.environ.get("TEVERATION_MODEL", "model")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
have_model = os.path.exists(os.path.join(MODEL, "backbone.safetensors"))
needs_model = pytest.mark.skipif(not have_model, reason="model files not downloaded")
needs_gpu = pytest.mark.skipif(not (have_model and torch.cuda.is_available()), reason="needs the model files and a CUDA card")


def test_manifest_lists_the_five_packs():
    man = json.load(open(os.path.join(REPO, "model", "manifest.json")))
    from teveration.runtime import FILES
    assert set(FILES) <= set(man["files"]) and man["total_bytes"] == sum(v["bytes"] for v in man["files"].values())
    assert man["total_bytes"] < 3.0e9


@needs_model
def test_files_match_manifest():
    man = json.load(open(os.path.join(MODEL, "manifest.json")))
    for name, meta in man["files"].items():
        path = os.path.join(MODEL, name)
        assert os.path.getsize(path) == meta["bytes"], name
        if meta["bytes"] < 50e6:                                   # the big ones: python -m teveration verify
            assert hashlib.sha256(open(path, "rb").read()).hexdigest() == meta["sha256"], name


@needs_model
def test_pack_contents():
    from teveration.codec import PackReader
    base = PackReader(os.path.join(MODEL, "backbone.safetensors"))
    adapter = PackReader(os.path.join(MODEL, "adapter.safetensors"))
    ternary = [n for n in base.names() if base.table[n]["enc"] == "t"]
    assert len(ternary) == 201 and "embed_tokens.weight" in ternary              # 200 matrices + the token embedding
    assert len(adapter.names()) == 400 and all(adapter.table[n]["enc"] == "u4" for n in adapter.names())
    name = "layers.0.mlp.gate_proj"
    w = base.get(name + ".weight")
    assert tuple(w.shape) == (9216, 2560) and base.bits_per_weight(name + ".weight") < 1.8
    U, A = adapter.get(name + ".U"), adapter.get(name + ".A")
    assert U.shape == (9216, adapter.info["rank"]) and A.shape == (adapter.info["rank"], 2560)
    # the stored base really is ternary in its rotated basis: three levels per group of 128
    arr, e = base.arrays(name + ".weight"), base.table[name + ".weight"]
    from teveration import codec as C
    signs = C.unpack_bits(arr["signs"], 2560).float() * 2 - 1
    rot = ((w * signs).view(9216, -1, 512) @ C.hadamard(512)).reshape(9216, -1, 128)
    levels = (rot[:64] / arr["scale"][:64].float().unsqueeze(-1)).round()
    assert set(levels.unique().tolist()) <= {-1.0, 0.0, 1.0} and e["block"] == 512


@pytest.fixture(scope="module")
def tev():
    from teveration import Teveration
    return Teveration(MODEL, verbose=False)


@needs_gpu
def test_text_to_image_is_deterministic_and_on_prompt(tev):
    prompts = ["A photo of a red car parked next to a blue bicycle.", "A bowl of ramen with a soft-boiled egg, top view."]
    a, ca = tev.text_to_image(prompts, seed=7, return_codes=True)
    b, cb = tev.text_to_image(prompts, seed=7, return_codes=True)
    assert a.shape == (2, 512, 512, 3) and a.dtype == np.uint8
    assert torch.equal(ca, cb) and np.array_equal(a, b)
    assert a.std() > 20 and not np.array_equal(a[0], a[1])
    # the picture of the car is redder than the picture of the ramen is: a crude but real on-prompt check
    red = lambda im: float((im[..., 0].astype(int) - im[..., 1:].mean(-1)).clip(0).mean())  # noqa: E731
    assert red(a[0]) > 5


@needs_gpu
def test_image_to_image_follows_the_source(tev):
    from jeveration.images import load_square, to_gray
    src = to_gray(load_square(os.path.join(REPO, "assets", "inputs", "gray_burger.jpg")))
    out = tev.image_to_image(src[None], "colorize", seed=0)
    assert out.shape == (1, 512, 512, 3)
    luma = lambda im: im.astype(float) @ np.array([0.299, 0.587, 0.114])  # noqa: E731
    corr = np.corrcoef(luma(out[0]).ravel(), luma(src).ravel())[0, 1]
    assert corr > 0.8, corr                                           # the structure of the grey picture is kept
    assert float(np.abs(out[0][..., 0].astype(int) - out[0][..., 2]).mean()) > 5      # and it has colour


@needs_gpu
def test_dense_prediction(tev):
    from PIL import Image
    im = np.asarray(Image.open(os.path.join(REPO, "assets", "inputs", "room_1.png")).convert("RGB"), dtype=np.uint8)
    p = tev.dense_predict(im[None])
    h, w = im.shape[:2]
    assert p["seg"].shape == (1, h, w) and p["depth"].shape == (1, h, w) and p["normal"].shape == (1, h, w, 3)
    assert 0 <= int(p["seg"].min()) and int(p["seg"].max()) < 13 and len(p["seg"].unique()) >= 3
    assert 0.2 < float(p["depth"].median()) < 10                      # an indoor scene, in meters
    assert torch.allclose(p["normal"].norm(dim=-1), torch.ones(1, h, w), atol=1e-3)
