"""Run the Teveration nodes in a real ComfyUI, headless: start the server, queue one workflow that uses every node,
wait for it, list the pictures it saved.

    python tests/comfyui_run.py --comfyui D:/AI/ComfyUI [--python <ComfyUI's python>] [--port 8199]

The node pack must be installed in <comfyui>/custom_nodes/ComfyUI-Teveration (see comfyui/README.md) and the test
pictures are copied to <comfyui>/input. Exit code 0 only if every expected output file was written.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

WORKFLOW = {
    "1": {"class_type": "TeverationLoader", "inputs": {"device": "auto", "vision": True}},
    "2": {"class_type": "TeverationTextToImage", "inputs": {"model": ["1", 0], "prompt": "A lighthouse on a rocky cliff under a stormy sky.", "seed": 0, "batch_size": 2}},
    "3": {"class_type": "SaveImage", "inputs": {"images": ["2", 0], "filename_prefix": "teveration_t2i"}},
    "4": {"class_type": "LoadImage", "inputs": {"image": "teveration_gray_burger.jpg"}},
    "5": {"class_type": "TeverationImageToImage", "inputs": {"model": ["1", 0], "image": ["4", 0], "task": "colorize", "seed": 0, "caption": ""}},
    "6": {"class_type": "SaveImage", "inputs": {"images": ["5", 0], "filename_prefix": "teveration_colorize"}},
    "7": {"class_type": "LoadImage", "inputs": {"image": "teveration_photo_pine.jpg"}},
    "8": {"class_type": "TeverationImageToImage", "inputs": {"model": ["1", 0], "image": ["7", 0], "task": "ghibli", "seed": 0, "caption": ""}},
    "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "teveration_ghibli"}},
    "10": {"class_type": "LoadImage", "inputs": {"image": "teveration_room_1.png"}},
    "11": {"class_type": "TeverationDense", "inputs": {"model": ["1", 0], "image": ["10", 0]}},
    "12": {"class_type": "SaveImage", "inputs": {"images": ["11", 0], "filename_prefix": "teveration_seg"}},
    "13": {"class_type": "SaveImage", "inputs": {"images": ["11", 1], "filename_prefix": "teveration_depth"}},
    "14": {"class_type": "SaveImage", "inputs": {"images": ["11", 2], "filename_prefix": "teveration_normals"}},
}
EXPECT = {"teveration_t2i": 2, "teveration_colorize": 1, "teveration_ghibli": 1, "teveration_seg": 1, "teveration_depth": 1, "teveration_normals": 1}


def get(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfyui", required=True)
    ap.add_argument("--python", default=None)
    ap.add_argument("--port", type=int, default=8199)
    a = ap.parse_args()
    py = a.python or os.path.join(a.comfyui, ".venv", "Scripts" if os.name == "nt" else "bin", "python")
    for f in ("gray_burger.jpg", "photo_pine.jpg", "room_1.png"):
        shutil.copyfile(os.path.join(REPO, "assets", "inputs", f), os.path.join(a.comfyui, "input", "teveration_" + f))
    out_dir = os.path.join(a.comfyui, "output")
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        if f.startswith("teveration_"):
            os.remove(os.path.join(out_dir, f))
    log = open(os.path.join(a.comfyui, "teveration_test.log"), "w")
    srv = subprocess.Popen([py, "main.py", "--port", str(a.port), "--disable-auto-launch"], cwd=a.comfyui, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{a.port}"
    try:
        for _ in range(180):
            try:
                info = get(base + "/object_info/TeverationLoader")
                break
            except Exception:  # noqa: BLE001
                if srv.poll() is not None:
                    sys.exit("ComfyUI exited; see teveration_test.log")
                time.sleep(1)
        else:
            sys.exit("ComfyUI did not start")
        assert "TeverationLoader" in info, "the Teveration nodes are not registered"
        print("ComfyUI is up, nodes registered:", sorted(k for k in get(base + "/object_info") if k.startswith("Teveration")))
        req = urllib.request.Request(base + "/prompt", data=json.dumps({"prompt": WORKFLOW}).encode(), headers={"Content-Type": "application/json"})
        t0 = time.time()
        pid = json.loads(urllib.request.urlopen(req, timeout=30).read())["prompt_id"]
        while True:
            h = get(f"{base}/history/{pid}")
            if pid in h:
                break
            if srv.poll() is not None:
                sys.exit("ComfyUI exited during the workflow; see teveration_test.log")
            time.sleep(0.5)
        status = h[pid].get("status", {})
        print(f"workflow finished in {time.time() - t0:.1f}s: {status.get('status_str')}")
        files = sorted(f for f in os.listdir(out_dir) if f.startswith("teveration_"))
        print("\n".join("  " + f for f in files))
        ok = status.get("status_str") == "success" and all(sum(f.startswith(p) for f in files) == n for p, n in EXPECT.items())
        print("PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)
    finally:
        srv.terminate()
        log.close()


if __name__ == "__main__":
    main()
