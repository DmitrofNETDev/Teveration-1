"""Every way in, once, on this machine: the engine's command line, its HTTP server, the Python binding, the diffusers
pipeline and the transformers model class. Prints one PASS / FAIL line per route and exits non-zero on any failure.

    python tests/integrations_run.py --hf-repo <folder made by build/hf_repo.py> --exe <teveration executable> [--out out]

The engine library is taken from $TEVERATION_LIB (or downloaded); --device cpu forces the CPU everywhere.
"""
import argparse
import base64
import io
import json
import os
import subprocess
import sys
import time
import traceback
import urllib.request

import numpy as np
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
PROMPT = "A lighthouse on a rocky cliff under a stormy sky."
results = []


def check(name, fn):
    t0 = time.time()
    try:
        note = fn() or ""
        results.append((name, True))
        print(f"PASS  {name:34s} {time.time() - t0:6.1f}s  {note}", flush=True)
    except Exception as e:  # noqa: BLE001
        results.append((name, False))
        print(f"FAIL  {name:34s} {type(e).__name__}: {e}", flush=True)
        traceback.print_exc()


def looks_like_a_picture(a):
    a = np.asarray(a)
    assert a.shape[-3:] == (512, 512, 3) or a.shape == (512, 512, 3), a.shape
    assert a.std() > 0.05 * (255 if a.dtype == np.uint8 else 1), "the picture is flat"
    return a


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=300).read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-repo", required=True)
    ap.add_argument("--exe", required=True)
    ap.add_argument("--out", default="integration_out")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--port", type=int, default=8197)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cpu = ["--cpu"] if a.device == "cpu" else []
    inputs = os.path.join(REPO, "assets", "inputs")

    def cli():
        d = os.path.join(a.out, "cli")
        subprocess.run([a.exe, "t2i", "--model", a.hf_repo, "--prompt", PROMPT, "--seed", "0", "--out", d] + cpu, check=True, capture_output=True)
        subprocess.run([a.exe, "i2i", "--model", a.hf_repo, "--task", "colorize", "--source", os.path.join(inputs, "gray_burger.jpg"), "--out", d] + cpu, check=True, capture_output=True)
        subprocess.run([a.exe, "dense", "--model", a.hf_repo, "--image", os.path.join(inputs, "room_1.png"), "--out", d] + cpu, check=True, capture_output=True)
        looks_like_a_picture(Image.open(os.path.join(d, "t2i_000.png")))
        looks_like_a_picture(Image.open(os.path.join(d, "colorize_gray_burger.png")))
        assert os.path.exists(os.path.join(d, "room_1_depth.png")) and os.path.exists(os.path.join(d, "room_1_seg.npy"))
        return "t2i, i2i, dense"
    check("GGUF engine, command line", cli)

    def server():
        log = open(os.path.join(a.out, "server.log"), "w")
        srv = subprocess.Popen([a.exe, "serve", "--model", a.hf_repo, "--port", str(a.port)] + cpu, stdout=log, stderr=subprocess.STDOUT)
        base = f"http://127.0.0.1:{a.port}"
        try:
            for _ in range(120):
                try:
                    urllib.request.urlopen(base + "/health", timeout=2)
                    break
                except Exception:  # noqa: BLE001
                    time.sleep(0.5)
            r = post(base + "/v1/images/generations", {"prompt": PROMPT, "n": 2, "seed": 0})
            ims = [looks_like_a_picture(Image.open(io.BytesIO(base64.b64decode(d["b64_json"])))) for d in r["data"]]
            assert len(ims) == 2 and not np.array_equal(ims[0], ims[1])
            Image.fromarray(ims[0]).save(os.path.join(a.out, "server_openai.png"))
            r = post(base + "/sdapi/v1/txt2img", {"prompt": PROMPT, "seed": 0})
            assert np.array_equal(looks_like_a_picture(Image.open(io.BytesIO(base64.b64decode(r["images"][0])))), ims[0]), "the two APIs disagree for one seed"
            src = base64.b64encode(open(os.path.join(inputs, "photo_pine.jpg"), "rb").read()).decode()
            r = post(base + "/v1/images/edits", {"image": src, "task": "watercolor", "seed": 0})
            Image.fromarray(looks_like_a_picture(Image.open(io.BytesIO(base64.b64decode(r["data"][0]["b64_json"]))))).save(os.path.join(a.out, "server_edit.png"))
            src = base64.b64encode(open(os.path.join(inputs, "room_2.png"), "rb").read()).decode()
            r = post(base + "/v1/images/dense", {"image": src})
            assert len(base64.b64decode(r["segmentation"])) == r["width"] * r["height"] and r["depth_max_m"] > r["depth_min_m"] > 0
            assert json.loads(urllib.request.urlopen(base + "/v1/models").read())["data"][0]["id"] == "teveration-1"
        finally:
            srv.terminate()
            srv.wait()
            log.close()
        return "OpenAI images API, A1111 txt2img, edits, dense"
    check("HTTP server (OpenAI images API)", server)

    def binding():
        from teveration import Teveration
        tev = Teveration(model=a.hf_repo, device=a.device)
        x = looks_like_a_picture(tev.text_to_image([PROMPT], seed=0))
        y = tev.text_to_image([PROMPT], seed=0)
        assert np.array_equal(x, y), "not deterministic"
        looks_like_a_picture(tev.image_to_image(Image.open(os.path.join(inputs, "hed_tulips.png")), "hed", captions="A bouquet of tulips in a glass vase."))
        d = tev.dense_predict(Image.open(os.path.join(inputs, "room_3.png")))
        assert d["seg"].max() < 13 and d["depth"].min() > 0
        backend = tev.backend
        tev.close()
        return "backend " + backend
    check("Python binding", binding)

    def diffusers_route():
        from diffusers import DiffusionPipeline
        pipe = DiffusionPipeline.from_pretrained(a.hf_repo, custom_pipeline=a.hf_repo, trust_remote_code=True)
        pipe.set_device(a.device)
        out = pipe(PROMPT, seed=0, num_images_per_prompt=2)
        assert len(out.images) == 2
        looks_like_a_picture(out.images[0])
        out.images[0].save(os.path.join(a.out, "diffusers_t2i.png"))
        im = pipe(image=Image.open(os.path.join(inputs, "photo_snowcabin.jpg")), task="anime", seed=0).images[0]
        looks_like_a_picture(im)
        im.save(os.path.join(a.out, "diffusers_anime.png"))
        assert set(pipe.dense_predict(Image.open(os.path.join(inputs, "room_4.png")))) == {"seg", "depth", "normal"}
        pipe.engine.close()
        import diffusers
        return f"diffusers {diffusers.__version__}, class {type(pipe).__name__}"
    check("diffusers pipeline", diffusers_route)

    def transformers_route():
        import transformers
        from transformers import AutoConfig, AutoModel
        cfg = AutoConfig.from_pretrained(a.hf_repo, trust_remote_code=True)
        cfg.engine_device = a.device
        model = AutoModel.from_pretrained(a.hf_repo, config=cfg, trust_remote_code=True)
        x = looks_like_a_picture(model.text_to_image([PROMPT], seed=0))
        Image.fromarray(x[0]).save(os.path.join(a.out, "transformers_t2i.png"))
        t = model([PROMPT], seed=0)
        assert tuple(t.shape) == (1, 3, 512, 512) and 0 <= float(t.min()) and float(t.max()) <= 1
        looks_like_a_picture(model.image_to_image(Image.open(os.path.join(inputs, "gray_pancakes.jpg")), task="colorize"))
        assert model.dense_predict(Image.open(os.path.join(inputs, "room_1.png")))["normal"].shape[-1] == 3
        model.engine.close()
        return f"transformers {transformers.__version__}, class {type(model).__name__}"
    check("transformers AutoModel", transformers_route)

    bad = [n for n, ok in results if not ok]
    print(f"\n{len(results) - len(bad)}/{len(results)} routes passed" + (f"; failed: {', '.join(bad)}" if bad else ""))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
