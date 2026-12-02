"""Singular-value spectrum of every LoRA update B@A in jeveration.pt (torch-free). Writes work/lora_spectrum.json."""
import json, re, sys, time
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from ptnp import open_pt

ck = open_pt(__import__("os").environ.get("TEVERATION_SOURCES", "sources") + "/models/official/jeveration.pt")
mods = sorted({n[:-7] for n in ck.names() if n.endswith(".lora_A")})
out = []
t0 = time.time()
for i, m in enumerate(mods):
    A = ck[m + ".lora_A"].astype(np.float64)   # [r, in]
    B = ck[m + ".lora_B"].astype(np.float64)   # [out, r]
    Qb, Rb = np.linalg.qr(B)                   # B = Qb Rb
    Qa, Ra = np.linalg.qr(A.T)                 # A = Ra^T Qa^T
    s = np.linalg.svd(Rb @ Ra.T, compute_uv=False)
    e = np.cumsum(s ** 2) / np.sum(s ** 2)
    out.append({"module": m.split("/", 1)[1], "out": B.shape[0], "in": A.shape[1], "fro": float(np.sqrt(np.sum(s ** 2))),
                "s_max": float(s[0]), "s": [float(x) for x in s],
                "rank_for": {str(q): int(np.searchsorted(e, q) + 1) for q in (0.9, 0.95, 0.99, 0.999)},
                "stable_rank": float(np.sum(s ** 2) / s[0] ** 2),
                "A_absmean": float(np.abs(A).mean()), "B_absmean": float(np.abs(B).mean())})
    if i % 20 == 0:
        print(i, len(mods), m, out[-1]["rank_for"], f"{time.time() - t0:.0f}s", flush=True)
json.dump(out, open(__import__("os").environ.get("TEVERATION_SOURCES", "sources") + "/work/lora_spectrum.json", "w"))
print("done", len(out), f"{time.time() - t0:.0f}s")
