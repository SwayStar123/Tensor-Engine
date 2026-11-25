"""Independent rerun of a whole-proxy validation point: the real `Llama` (experiments/models/llama.py, the whole model,
vocab cut to the batch's distinct ids: rows are i.i.d., so the law is unchanged), own init from law.json at the
rules' width exponents, readout input = the final RMSNorm's output; against a saved recursion limit.
    python indep_proxy.py gdn|kda n seeds limit.pt"""
import json, math, sys
from fractions import Fraction
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "engine"))
import torch
from experiments.models.llama import Llama
torch.set_num_threads(2)
variant, n, seeds, path = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
raw = json.loads((Path(__file__).resolve().parent / "law.json").read_text())[variant]
found = torch.load(path)
ids, lim = found["ids"], found["runs"]
limit, limit_se = lim.mean(0), lim.std(0) / math.sqrt(len(lim))
uniq, inv = torch.unique(ids, return_inverse=True)
B, P = ids.shape
mask = torch.ones(B * P, B * P, dtype=torch.bool).triu(1)
errs = []
for s in range(seeds):
    g = torch.Generator().manual_seed(777000 + 100 * n + s)
    m = Llama(n, len(raw["mixers"]), len(uniq), P, mixers=tuple(raw["mixers"])).double()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name == "out.weight":
                continue
            base = raw["base_init"][name]
            e = raw["init_width_exponent"][name]
            if name.endswith(("norm.weight", "decay_bias")):
                p.fill_(base)
                continue
            ex = 0.0 if e == "1" else float(Fraction(e.split("^")[1].strip("()")))
            p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float64) * base * (n / 256) ** ex)
    got = {}
    m.norm.register_forward_hook(lambda mod, i, o: got.setdefault("x", o))
    with torch.no_grad():
        m(inv)
    x = got["x"].reshape(B * P, n)
    errs.append((x @ x.T / n - limit)[mask])
    del m
e = torch.stack(errs)
bias, fl = e.mean(0), e - e.mean(0)
bse = (fl.pow(2).sum(0) / (seeds - 1) / seeds + limit_se[mask] ** 2).sqrt()
z = bias / bse
print(f"{variant} n={n} {seeds} seeds (whole Llama, own init): rms error {e.pow(2).mean().sqrt():.3e}, fluct x sqrt(n) "
      f"{fl.pow(2).mean().sqrt() * math.sqrt(n):.3f}, bias rms {bias.pow(2).mean().sqrt():.2e} (se rms {bse.pow(2).mean().sqrt():.2e}),"
      f" mean bias {bias.mean():+.2e} (se {bse.pow(2).mean().sqrt() / math.sqrt(len(bias)):.1e} if indep.), mean z^2 {z.pow(2).mean():.2f}, max |z| {z.abs().max():.2f} over {len(z)} entries")
