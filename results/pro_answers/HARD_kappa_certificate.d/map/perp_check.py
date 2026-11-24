"""Which matched groups read b_perp (`tp.kappa._radial`) and its per-unit factor at the full proxy vocabulary's K
(the readout's weight_std and fan-in at the model's shape), for the dense graph (vocab reduced for the trace only)."""
import sys
from dataclasses import replace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import torch
from experiments.demos import architecture_part as ap
from tensor_engine.tp import kappa
cfg = replace(ap.proxy("dense"), vocab=512)
model = ap.graph_model(cfg)
op = kappa._readout(model.graph)
fan_in = op.param.in_dims
print("readout", op.param.name, "fan-in", [d.name for d in fan_in], "weight_std at model shape", model.weight_std(op))
for g in ("out.weight", "norm.weight", "tok.weight"):
    try:
        print(g, "radial (b_perp read):", kappa._radial(model, g, op))
    except kappa.LimitRefusal as e:
        print(g, "refused:", e)
K = 50304
law = torch.tensor([1 / (i + 1) for i in range(K)], dtype=torch.float64)
law /= law.sum()
gen = torch.Generator().manual_seed(0)
ds = [len(torch.unique(torch.multinomial(law, 32, True, generator=gen))) for _ in range(2000)]
print(f"K={K}: Zipf ||pi||^2 = {float(law @ law):.5f}; distinct step targets D over 2000 draws of 32: mean "
      f"{sum(ds) / len(ds):.2f} min {min(ds)} max {max(ds)}")
print("b_perp per unit radial at K, D=mean:", (K - 1 - sum(ds) / len(ds)) / (2 * K) * model.weight_std(op) ** 2 * 256)
