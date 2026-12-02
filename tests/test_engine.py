"""The engine through its Python binding. Needs the GGUF files and the engine library; skipped when they are not there.

    TEVERATION_MODEL=<folder with the GGUF files>  TEVERATION_LIB=<libteveration>  pytest tests/test_engine.py

TEVERATION_TEST_DEVICE=cpu runs the same tests without a GPU.
"""
import os

import numpy as np
import pytest

from teveration import engine

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUTS = os.path.join(REPO, "assets", "inputs")
MODEL = engine.local_model(os.environ.get("TEVERATION_MODEL"))
pytestmark = pytest.mark.skipif(MODEL is None or not os.environ.get("TEVERATION_LIB"), reason="set TEVERATION_MODEL and TEVERATION_LIB")


@pytest.fixture(scope="module")
def tev():
    t = engine.Teveration(model=MODEL, device=os.environ.get("TEVERATION_TEST_DEVICE", "auto"), quality=os.environ.get("TEVERATION_TEST_QUALITY", "balanced"))
    yield t
    t.close()


def test_text_to_image_is_deterministic_and_seeded(tev):
    prompts = ["A photo of a red car parked next to a blue bicycle.", "A bowl of ramen with a soft-boiled egg, top view."]
    a, ca = tev.text_to_image(prompts, seed=7, return_codes=True)
    b, cb = tev.text_to_image(prompts, seed=7, return_codes=True)
    c = tev.text_to_image(prompts[:1], seed=8)
    assert a.shape == (2, 512, 512, 3) and a.dtype == np.uint8
    assert np.array_equal(a, b) and np.array_equal(ca, cb)
    assert not np.array_equal(a[0], c[0]) and not np.array_equal(a[0], a[1])
    assert a.std() > 20 and 0 <= ca.min() and ca.max() < 8192


def test_logits_and_external_draws(tev):
    """the evaluation path: a given random state and given uniform draws decide the codes"""
    rng = np.random.default_rng(0)
    state = rng.standard_normal((1, 128, 64)).astype(np.float32)
    u = rng.random((1, 128)).astype(np.float32)
    _, codes, logits = tev.text_to_image(["Two cats sitting on a green sofa."], state=state, k_masked=[77], u=u, return_codes=True, return_logits=True, decode=False)
    assert logits.shape == (1, 128, 8192) and np.isfinite(logits).all()
    p = np.exp(logits[0].astype(np.float64) - logits[0].max(-1, keepdims=True))
    want = (np.cumsum(p, -1) < u[0][:, None] * p.sum(-1, keepdims=True)).sum(-1).clip(max=8191)
    assert (want == codes[0]).mean() > 0.98                        # the same inverse-CDF rule, up to float rounding at a boundary
    assert np.array_equal(tev.decode(codes, ["Two cats sitting on a green sofa."]).shape, (1, 512, 512, 3))


def test_image_to_image_follows_the_source(tev):
    from PIL import Image
    src = np.asarray(Image.open(os.path.join(INPUTS, "gray_burger.jpg")).convert("RGB"))
    out = tev.image_to_image(src, "colorize", seed=0)[0]
    luma = lambda im: im.astype(float) @ np.array([0.299, 0.587, 0.114])  # noqa: E731
    small = np.asarray(Image.fromarray(src).resize((512, 512)))
    assert np.corrcoef(luma(out).ravel(), luma(small).ravel())[0, 1] > 0.8          # the structure of the grey picture is kept
    assert float(np.abs(out[..., 0].astype(int) - out[..., 2]).mean()) > 5         # and it has colour


@pytest.mark.parametrize("task", engine.I2I_TASKS)
def test_every_image_to_image_task_runs(tev, task):
    from PIL import Image
    out = tev.image_to_image(Image.open(os.path.join(INPUTS, "photo_pine.jpg")), task, captions="A pine tree on an island in a lake.", seed=1)
    assert out.shape == (1, 512, 512, 3) and out.std() > 10


def test_dense_prediction(tev):
    from PIL import Image
    im = np.asarray(Image.open(os.path.join(INPUTS, "room_1.png")).convert("RGB"))
    p = tev.dense_predict(im)
    h, w = im.shape[:2]
    assert p["seg"].shape == (1, h, w) and p["depth"].shape == (1, h, w) and p["normal"].shape == (1, h, w, 3)
    assert p["seg"].max() < 13 and len(np.unique(p["seg"])) >= 3
    assert 0.2 < float(np.median(p["depth"])) < 10                 # an indoor scene, in meters
    assert np.allclose(np.linalg.norm(p["normal"], axis=-1), 1, atol=1e-3)


def test_unknown_task_is_an_error_not_a_crash(tev):
    with pytest.raises(AssertionError):
        tev.image_to_image(np.zeros((64, 64, 3), np.uint8), "oil")
