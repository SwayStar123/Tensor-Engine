"""Plug-in harness for a second-order functional: E Z2, sqrt(E Z2^2) and their standard errors at a saved state, next to
E Z1 (zmoments) and the true remainder (remainder_*.pt), on all entries or a subset.
Usage: python3 .../z2_harness.py <module.py> <state file> <n groups> [u,v u,v ...]
The module defines Z2(q, k, C, e, r) in zsampler's layout (q (n,4,64,64), k (n,64,64)); r = rho = max e. If Z2 accepts
a keyword `uv` (LongTensor (m, 2)) it is called with the subset and returns (n, m); otherwise it returns (n, 64, 64).
It may also accept `w` (zsampler.weights(q, k)) to reuse A, q~, k~, norms."""
import importlib.util
import inspect
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import zsampler as zs  # noqa: E402

torch.set_num_threads(1)
spec = importlib.util.spec_from_file_location("z2mod", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
st = torch.load(sys.argv[2])
n = int(sys.argv[3])
uv = torch.tensor([[int(x) for x in a.split(",")] for a in sys.argv[4:]], dtype=torch.long) if len(sys.argv) > 4 else None
C, e, rho = st["C"], st["e"], st["rho"]
params = inspect.signature(mod.Z2).parameters
gen = torch.Generator().manual_seed(2024)
s1 = s2 = 0
t0 = time.time()
for _ in range(n):
    q, k = zs.sample_X(C, 1, gen)
    kw = {}
    if "w" in params:
        kw["w"] = zs.weights(q, k)
    if uv is not None and "uv" in params:
        kw["uv"] = uv
    z = mod.Z2(q, k, C, e, rho, **kw)[0]
    if uv is not None and "uv" not in params:
        z = z[uv[:, 0], uv[:, 1]]
    s1 = s1 + z
    s2 = s2 + z * z
dt = (time.time() - t0) / n
m = s1 / n
se = ((s2 / n - m * m).clamp_min(0) / (n - 1)).sqrt()
base = os.path.basename(sys.argv[2])
z1 = torch.load(os.path.join(HERE, f"zmoments_{base}"))["mean"]["Z1"]
rem = torch.load(os.path.join(HERE, f"remainder_{base}"))
rmax = torch.stack([v["R"].abs() for key, v in rem.items() if key != "S2"]).amax(0)
pick = (lambda x: x[uv[:, 0], uv[:, 1]]) if uv is not None else (lambda x: x.flatten())
m2 = s2 / n
if uv is None:
    m, se, m2 = m.flatten(), se.flatten(), m2.flatten()
print(f"{sys.argv[1]} at {base}: n = {n}, {dt:.3f} s per group; rho = {rho:.4e}")
for i, (a, b, c, d) in enumerate(zip(m, se, pick(z1), pick(rmax))):
    if uv is None and i >= 8:
        break
    print(f"  entry {i if uv is None else tuple(uv[i].tolist())}: E Z2 = {a:.4e} +- {b:.1e}, E Z2 / rho^2 = {a / rho ** 2:.3f};"
          f" (1/2) E Z2 / E Z1 = {0.5 * a / c:.3e}; max over tested Delta |R| = {d:.3e} -> (1/2) E Z2 / |R| = {0.5 * a / d:.2e}")
print(f"  all printed entries: sqrt(E Z2^2) / E Z2 mean = {(m2.sqrt() / m.clamp_min(1e-300)).mean():.4f};"
      f" min of (1/2) E Z2 - max|R| = {(0.5 * m - pick(rmax)).min():.3e} (must be >= 0 for a valid bound)")
