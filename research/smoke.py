"""Environment smoke test: CUDA, the Qwen3.5 implementation, whether the linear-attention fast path (fla + Triton) loads on
this machine, and the exactness of the t-lookup-table idea (the masked share t can only be k/128)."""
import sys
import time

import torch

print("torch", torch.__version__, "| cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
if torch.cuda.is_available():
    free, total = torch.cuda.mem_get_info()
    print(f"VRAM free {free / 1e9:.2f} / {total / 1e9:.2f} GB | bf16 matmul ok:", (torch.randn(4, 4, device="cuda", dtype=torch.bfloat16) @ torch.randn(4, 4, device="cuda", dtype=torch.bfloat16)).dtype)
try:
    import triton
    print("triton", triton.__version__)
except Exception as e:
    print("triton: NOT importable:", type(e).__name__, str(e)[:100])
try:
    import fla
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # noqa: F401
    print("fla fast path importable", getattr(fla, "__version__", ""))
except Exception as e:
    print("fla fast path NOT importable:", type(e).__name__, str(e)[:160])
t0 = time.time()
try:
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m
    print(f"transformers qwen3_5 imports in {time.time() - t0:.1f}s | fast path available: {m.is_fast_path_available} | fla kernel: {m.chunk_gated_delta_rule is not None}")
except Exception as e:
    print("transformers qwen3_5 import FAILED:", type(e).__name__, str(e)[:300])

# ---- the t table: t = mean of 128 masked flags, so t is one of 129 values; t_mlp, h_mlp, cond and every adaLN projection are
# functions of t alone and can be replaced by a 129-row table with no loss.
sys.path.insert(0, __import__("os").environ.get("TEVERATION_SOURCES", "sources") + "/src/Jeveration")
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from jeveration.heads import CondEmbed, TimeMLP  # noqa: E402
from ptnp import open_pt  # noqa: E402

ck = open_pt(__import__("os").environ.get("TEVERATION_SOURCES", "sources") + "/models/official/jeveration.pt")
hidden = 2560
tm, hm, cond = TimeMLP(hidden), TimeMLP(hidden), CondEmbed()
for mod, pre in ((tm, "t_mlp"), (hm, "h_mlp"), (cond, "cond")):
    mod.load_state_dict({k: torch.from_numpy(ck[f"ema/{pre}.{k}"].copy()) for k in mod.state_dict()})
ts = torch.arange(129, dtype=torch.float32) / 128
with torch.no_grad():
    tc = tm(ts) + hm(torch.zeros_like(ts))          # [129, 2560]  added to every decision token
    c = cond(ts)                                     # [129, 512]   the head's condition
    ada = torch.cat([torch.nn.functional.linear(torch.nn.functional.silu(c), torch.from_numpy(ck[f"ema/head.blocks.{i}.ada.weight"].copy()),
                                                torch.from_numpy(ck[f"ema/head.blocks.{i}.ada.bias"].copy())) for i in range(8)], 1)
print(f"t table: tc {tuple(tc.shape)}, adaLN outputs {tuple(ada.shape)} = {(tc.numel() + ada.numel()) / 1e6:.1f}M values, replacing 67.7M parameters")
# how compressible is the table across t? (rank of the adaLN table)
s = torch.linalg.svdvals(ada - ada.mean(0))
e = torch.cumsum(s ** 2, 0) / (s ** 2).sum()
print("adaLN table rank for 99.9% / 99.999% energy:", int((e < 0.999).sum()) + 1, int((e < 0.99999).sum()) + 1, "of 129")
import math
p = [math.comb(128, k) * 0.6 ** k * 0.4 ** (128 - k) for k in range(129)]
cum = 0
lo = next(k for k in range(129) if (cum := cum + p[k]) > 1e-9)
cum = 0
hi = next(k for k in range(128, -1, -1) if (cum := cum + p[k]) > 1e-9)
print(f"t = k/128 with k ~ Binomial(128, 0.6): all but 1e-9 of the draws fall in k = {lo}..{hi} ({hi - lo + 1} rows)")
