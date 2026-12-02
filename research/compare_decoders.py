"""Are the plain and source decoders the same network? Compare every shared tensor (torch-free)."""
import sys
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from ptnp import open_pt
a = open_pt(__import__("os").environ.get("TEVERATION_SOURCES", "sources") + "/models/official/decoder512.pt")
b = open_pt(__import__("os").environ.get("TEVERATION_SOURCES", "sources") + "/models/official/source_decoder512.pt")
na, nb = set(a.names()), set(b.names())
print("only plain:", sorted(na - nb)[:5], "| only source:", len(nb - na), sorted(nb - na)[:6])
tot_d = tot_n = 0.0; same = 0; rows = []
for n in sorted(na & nb):
    x, y = a[n].astype(np.float64), b[n].astype(np.float64)
    d = float(np.sqrt(((x - y) ** 2).sum())); nx = float(np.sqrt((x ** 2).sum()))
    tot_d += d * d; tot_n += nx * nx; same += int(d == 0)
    rows.append((d / max(nx, 1e-12), n, x.shape))
print(f"shared tensors {len(rows)}, bit-identical {same}, global relative diff {np.sqrt(tot_d / tot_n):.4f}")
rows.sort(reverse=True)
for r in rows[:8]: print(f"  rel diff {r[0]:.4f}  {r[1]}  {r[2]}")
print("  ...")
for r in rows[-4:]: print(f"  rel diff {r[0]:.4f}  {r[1]}  {r[2]}")
# is the difference low rank? (a LoRA-style delta would make one file a cheap patch of the other)
for n in ("ema_plain/transformer.11.mlp.c_fc.weight", "ema_plain/transformer.11.attn.in_proj_weight", "ema_plain/transformer.23.mlp.c_proj.weight"):
    x, y = a[n].astype(np.float64), b[n].astype(np.float64)
    s = np.linalg.svd(x - y, compute_uv=False); e = np.cumsum(s ** 2) / (s ** 2).sum()
    print(n, "delta rank for 90/99% energy:", int(np.searchsorted(e, .9) + 1), int(np.searchsorted(e, .99) + 1), "of", len(s))
