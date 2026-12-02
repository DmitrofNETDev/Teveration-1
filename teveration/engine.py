"""Teveration 1 in Python: a thin binding of the C++ engine (libteveration), which runs the GGUF files.

    from teveration import Teveration
    tev = Teveration()                                   # downloads the model and the engine on first use
    images = tev.text_to_image(["A lighthouse on a rocky cliff under a stormy sky."], seed=0)      # uint8 [B, 512, 512, 3]
    images = tev.image_to_image(pictures, "colorize")    # tasks: hed, depth, colorize, anime, ghibli, watercolor
    maps = tev.dense_predict(pictures)                   # {"seg", "depth", "normal"}

The weights stay packed in memory (ternary backbone, 4-bit adapter and head), so the model needs about its file size in
RAM or VRAM, on any GPU the engine has a backend for (CUDA, Vulkan, Metal) or on the CPU.
"""
import ctypes
import json
import os
import platform
import sys
import urllib.request
import zipfile

import numpy as np

VERSION = "1.0.0"
HF_REPO = "DmitrofNET/Teveration-1"
GH_RELEASE = f"https://github.com/DmitrofNETDev/Teveration-1/releases/download/v{VERSION}/"
GGUF = {"backbone": "Teveration-1-backbone-PTQ1_0.gguf", "image": "Teveration-1-image-Q4_0.gguf", "mmproj": "Teveration-1-mmproj-Q8_0.gguf"}
# the low-rank path comes in three precisions; the rest of the model is the same
ADAPTERS = {"small": "Teveration-1-adapter-Q4_0.gguf", "balanced": "Teveration-1-adapter-Q6_mix.gguf", "high": "Teveration-1-adapter-Q8_0.gguf"}
I2I_TASKS = ("hed", "depth", "colorize", "anime", "ghibli", "watercolor")
NYU13 = ("bed", "books", "ceiling", "chair", "floor", "furniture", "objects", "picture", "sofa", "table", "tv", "wall", "window")


def cache_dir():
    return os.environ.get("TEVERATION_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "teveration")


def _download(url, path, what):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-", "User-Agent": "teveration"} if have else {"User-Agent": "teveration"})
    print(f"teveration: downloading {what}", file=sys.stderr, flush=True)
    with urllib.request.urlopen(req) as r, open(tmp, "ab" if have and r.status == 206 else "wb") as f:
        while True:
            chunk = r.read(1 << 22)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, path)


def find_model(folder=None, vision=True, quality="balanced"):
    """the folder that holds the GGUF files; missing files are downloaded from Hugging Face"""
    names = [n for k, n in list(GGUF.items()) + [("adapter", ADAPTERS[quality])] if vision or k != "mmproj"]
    folder = folder or os.environ.get("TEVERATION_MODEL")
    if folder is None:
        try:                                   # the standard Hugging Face cache, shared with every other tool
            from huggingface_hub import hf_hub_download
            return os.path.dirname([hf_hub_download(HF_REPO, n) for n in names][0])
        except ImportError:
            folder = os.path.join(cache_dir(), "model")
    for name in names:
        path = os.path.join(folder, name)
        if not os.path.exists(path):
            _download(f"https://huggingface.co/{HF_REPO}/resolve/main/{name}", path, name)
    return folder


def local_model(path):
    """path if it is a folder that already holds the GGUF files (a clone or snapshot of the repository), else None"""
    return path if path and os.path.isdir(path) and os.path.exists(os.path.join(path, GGUF["backbone"])) else None


def _lib_name():
    return {"Windows": "libteveration.dll", "Darwin": "libteveration.dylib"}.get(platform.system(), "libteveration.so")


def _has_nvidia():
    if platform.system() == "Windows":
        return os.path.exists(os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvcuda.dll"))
    return os.path.exists("/proc/driver/nvidia/version")


def engine_variant(device="auto"):
    """which prebuilt engine fits this machine: <os>-<arch>-<backend>"""
    system, machine = platform.system(), platform.machine().lower()
    arch = "arm64" if machine in ("arm64", "aarch64") else "x64"
    if system == "Darwin":
        return f"macos-{arch}-metal"
    name = "win" if system == "Windows" else "linux"
    if device == "auto":
        device = "cuda" if _has_nvidia() else "vulkan"
    return f"{name}-{arch}-{ {'cuda': 'cuda', 'vulkan': 'vulkan', 'cpu': 'cpu'}[device] }"


def find_library(device="auto"):
    """libteveration: $TEVERATION_LIB, next to this package (teveration/bin), the cache, or the release of this version"""
    env = os.environ.get("TEVERATION_LIB")
    if env:
        return env
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin", _lib_name())
    if os.path.exists(here):
        return here
    variant = engine_variant(device)
    folder = os.path.join(cache_dir(), "engine", f"{VERSION}-{variant}")
    path = os.path.join(folder, _lib_name())
    if not os.path.exists(path):
        archive = os.path.join(folder, "engine.zip")
        _download(f"{GH_RELEASE}teveration-{VERSION}-{variant}.zip", archive, f"the engine ({variant})")
        with zipfile.ZipFile(archive) as z:
            z.extractall(folder)
        os.remove(archive)
    return path


def _cuda_runtime(lib):
    """The CUDA build needs NVIDIA's runtime libraries (cudart, cublas). They are found next to the engine, in a CUDA
    Toolkit, or in a PyTorch / nvidia-* pip install; on Windows, when they are nowhere, the release's copy is fetched."""
    folder = os.path.dirname(os.path.abspath(lib))
    if platform.system() == "Windows":
        if any(os.path.exists(os.path.join(d, "cublas64_12.dll")) for d in _dll_dirs(lib)):
            return
        if os.path.dirname(folder).startswith(os.path.join(cache_dir(), "engine")) or folder.startswith(os.path.join(cache_dir(), "engine")):
            archive = os.path.join(folder, "cudart.zip")
            _download(GH_RELEASE + "cudart-win-x64-cuda12.zip", archive, "the CUDA runtime libraries")
            with zipfile.ZipFile(archive) as z:
                z.extractall(folder)
            os.remove(archive)
    elif platform.system() == "Linux":
        for p in sys.path:                               # pip's nvidia-cublas-cu12 / nvidia-cuda-runtime-cu12, as PyTorch installs them
            for sub, name in (("cuda_runtime", "libcudart.so.12"), ("cublas", "libcublasLt.so.12"), ("cublas", "libcublas.so.12")):
                f = os.path.join(p, "nvidia", sub, "lib", name)
                if os.path.exists(f):
                    try:
                        ctypes.CDLL(f, mode=ctypes.RTLD_GLOBAL)
                    except OSError:
                        pass


def _dll_dirs(lib):
    """Windows: where the engine's dependencies may live (its own folder, CUDA, the CUDA runtime that ships with PyTorch)"""
    dirs = [os.path.dirname(os.path.abspath(lib))]
    for var in ("CUDA_PATH",):
        if os.environ.get(var):
            dirs.append(os.path.join(os.environ[var], "bin"))
    for p in sys.path:
        d = os.path.join(p, "torch", "lib")
        if os.path.isdir(d):
            dirs.append(d)
    return [d for d in dirs if os.path.isdir(d)]


def _as_images(x, size=None):
    """a picture or a batch of pictures (numpy uint8, PIL, torch) -> list of contiguous uint8 [H, W, 3]"""
    if hasattr(x, "convert"):
        x = [x]
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    if isinstance(x, np.ndarray) and x.ndim == 3:
        x = x[None]
    out = []
    for im in x:
        if hasattr(im, "convert"):
            im = np.asarray(im.convert("RGB"))
        im = np.asarray(im)
        if im.dtype != np.uint8:
            im = (np.clip(im.astype(np.float32), 0, 1) * 255).round().astype(np.uint8)
        out.append(np.ascontiguousarray(im[..., :3]))
    return out


class Teveration:
    def __init__(self, model=None, device="auto", threads=0, vision=True, quality="balanced", lib=None):
        """model: folder with the GGUF files (default: download to the cache); device: auto, cuda, vulkan or cpu;
        vision: load the vision tower too (needed for image_to_image and dense_predict, about 0.4 GB);
        quality: small (2.6 GB in total), balanced (2.8 GB) or high (3.1 GB): the precision of the low-rank path"""
        assert quality in ADAPTERS, f"quality must be one of {tuple(ADAPTERS)}"
        self.folder = find_model(model, vision, quality)
        self.quality = quality
        self.lib = L = self._open(lib, device)
        c, u8p, i32p, f32p = ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float)
        L.tev_load.restype = ctypes.c_void_p
        L.tev_load.argtypes = [c, c, c, c, ctypes.c_int, ctypes.c_int]
        L.tev_free.argtypes = [ctypes.c_void_p]
        for name in ("tev_last_error", "tev_version"):
            getattr(L, name).restype = c
        for name in ("tev_backend", "tev_dense_classes"):
            getattr(L, name).restype = c
            getattr(L, name).argtypes = [ctypes.c_void_p]
        L.tev_text_to_image_ex.argtypes = [ctypes.c_void_p, c, ctypes.c_uint64, f32p, ctypes.c_int, f32p, u8p, i32p, f32p]
        L.tev_image_to_image_ex.argtypes = [ctypes.c_void_p, u8p, ctypes.c_int, ctypes.c_int, c, c, ctypes.c_uint64, f32p, ctypes.c_int, f32p, u8p, i32p, f32p]
        L.tev_dense_predict.argtypes = [ctypes.c_void_p, u8p, ctypes.c_int, ctypes.c_int, u8p, f32p, f32p]
        L.tev_decode.argtypes = [ctypes.c_void_p, i32p, c, u8p]
        L.tev_decode_source.argtypes = [ctypes.c_void_p, i32p, u8p, c, c, u8p]
        p = lambda key: os.path.join(self.folder, ADAPTERS[quality] if key == "adapter" else GGUF[key]).encode()  # noqa: E731
        self.h = L.tev_load(p("backbone"), p("adapter"), p("image"), p("mmproj") if vision else None, 0 if device == "cpu" else 1, int(threads))
        if not self.h:
            raise RuntimeError("teveration: " + L.tev_last_error().decode(errors="replace"))
        self.backend = L.tev_backend(self.h).decode()
        self.vision = vision

    def _open(self, lib, device):
        """load the engine library; with device="auto" a backend whose runtime is missing falls back to the next one"""
        fixed = lib or os.environ.get("TEVERATION_LIB")
        order = [device] if (fixed or device != "auto" or platform.system() == "Darwin") else (["cuda"] if _has_nvidia() else []) + ["vulkan", "cpu"]
        last = None
        for d in order:
            try:
                path = fixed or find_library(d)
                if "cuda" in engine_variant(d) or fixed:
                    _cuda_runtime(path)
                if platform.system() == "Windows":
                    self._dirs = [os.add_dll_directory(x) for x in _dll_dirs(path)]
                return ctypes.CDLL(path)
            except OSError as err:                       # also urllib's errors: the archive of this backend is not there
                last = err
                print(f"teveration: the {d} engine could not be loaded ({err}); trying the next backend", file=sys.stderr)
        raise RuntimeError(f"teveration: no engine could be loaded: {last}")

    def close(self):
        if getattr(self, "h", None):
            self.lib.tev_free(self.h)
            self.h = None

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    def _check(self, rc):
        if rc != 0:
            raise RuntimeError("teveration: " + self.lib.tev_last_error().decode(errors="replace"))

    @staticmethod
    def _ptr(a, t):
        return None if a is None else a.ctypes.data_as(ctypes.POINTER(t))

    # ---- tasks ----------------------------------------------------------------------------------------------------------------
    def text_to_image(self, prompts, seed=0, state=None, k_masked=0, u=None, return_codes=False, return_logits=False, decode=True):
        """prompt or list of prompts -> uint8 [B, 512, 512, 3]; picture i uses seed + i.
        state [B, 128, 64], k_masked [B], u [B, 128]: the random draws from outside (evaluation)."""
        prompts = [prompts] if isinstance(prompts, str) else list(prompts)
        n = len(prompts)
        images = np.zeros((n, 512, 512, 3), np.uint8)
        codes = np.zeros((n, 128), np.int32)
        logits = np.zeros((n, 128, 8192), np.float32) if return_logits else None
        for i, prompt in enumerate(prompts):
            st = None if state is None else np.ascontiguousarray(state[i], np.float32)
            uu = None if u is None else np.ascontiguousarray(u[i], np.float32)
            self._check(self.lib.tev_text_to_image_ex(
                self.h, prompt.encode(), int(seed) + i, self._ptr(st, ctypes.c_float), int(np.atleast_1d(k_masked)[i if np.ndim(k_masked) else 0]),
                self._ptr(uu, ctypes.c_float), self._ptr(images[i], ctypes.c_uint8) if decode else None, self._ptr(codes[i], ctypes.c_int32),
                self._ptr(logits[i], ctypes.c_float) if return_logits else None))
        out = (images,) + ((codes,) if return_codes else ()) + ((logits,) if return_logits else ())
        return out[0] if len(out) == 1 else out

    def image_to_image(self, sources, task, captions=None, seed=0, state=None, k_masked=0, u=None, return_codes=False, return_logits=False, decode=True):
        """pictures of any size (resized and centre-cropped to 512) -> uint8 [B, 512, 512, 3]; captions for hed / depth"""
        assert task in I2I_TASKS, f"task must be one of {I2I_TASKS}"
        sources = _as_images(sources)
        n = len(sources)
        captions = [captions] * n if isinstance(captions, str) else (list(captions) if captions is not None else [""] * n)
        images = np.zeros((n, 512, 512, 3), np.uint8)
        codes = np.zeros((n, 128), np.int32)
        logits = np.zeros((n, 128, 8192), np.float32) if return_logits else None
        for i, src in enumerate(sources):
            st = None if state is None else np.ascontiguousarray(state[i], np.float32)
            uu = None if u is None else np.ascontiguousarray(u[i], np.float32)
            self._check(self.lib.tev_image_to_image_ex(
                self.h, self._ptr(src, ctypes.c_uint8), src.shape[1], src.shape[0], task.encode(), captions[i].encode(), int(seed) + i,
                self._ptr(st, ctypes.c_float), int(np.atleast_1d(k_masked)[i if np.ndim(k_masked) else 0]), self._ptr(uu, ctypes.c_float),
                self._ptr(images[i], ctypes.c_uint8) if decode else None, self._ptr(codes[i], ctypes.c_int32),
                self._ptr(logits[i], ctypes.c_float) if return_logits else None))
        out = (images,) + ((codes,) if return_codes else ()) + ((logits,) if return_logits else ())
        return out[0] if len(out) == 1 else out

    def dense_predict(self, pictures):
        """pictures of one size [B, H, W, 3] -> {"seg": class indices uint8 [B, H, W] (see NYU13), "depth": meters float32
        [B, H, W], "normal": unit vectors float32 [B, H, W, 3]}"""
        pictures = _as_images(pictures)
        segs, depths, normals = [], [], []
        for pic in pictures:
            h, w = pic.shape[:2]
            seg, depth, normal = np.zeros((h, w), np.uint8), np.zeros((h, w), np.float32), np.zeros((h, w, 3), np.float32)
            self._check(self.lib.tev_dense_predict(self.h, self._ptr(pic, ctypes.c_uint8), w, h, self._ptr(seg, ctypes.c_uint8),
                                                   self._ptr(depth, ctypes.c_float), self._ptr(normal, ctypes.c_float)))
            segs.append(seg)
            depths.append(depth)
            normals.append(normal)
        return {"seg": np.stack(segs), "depth": np.stack(depths), "normal": np.stack(normals)}

    def decode(self, codes, texts, sources=None, task=None, captions=None):
        """the decoder half: codes [B, 128] + the texts the decoder reads -> uint8 [B, 512, 512, 3]; with sources (512 x 512,
        grey for colorize) and a task it is the image-to-image decoder"""
        codes = np.ascontiguousarray(codes, np.int32)
        images = np.zeros((len(codes), 512, 512, 3), np.uint8)
        for i in range(len(codes)):
            if sources is None:
                self._check(self.lib.tev_decode(self.h, self._ptr(codes[i], ctypes.c_int32), texts[i].encode(), self._ptr(images[i], ctypes.c_uint8)))
            else:
                src = np.ascontiguousarray(sources[i], np.uint8)
                self._check(self.lib.tev_decode_source(self.h, self._ptr(codes[i], ctypes.c_int32), self._ptr(src, ctypes.c_uint8), task.encode(),
                                                       (captions[i] if captions else "").encode(), self._ptr(images[i], ctypes.c_uint8)))
        return images


def info():
    return json.dumps({"version": VERSION, "engine": engine_variant(), "cache": cache_dir(), "files": GGUF, "adapters": ADAPTERS}, indent=1)
