"""Controls for `assumptions.OFFSET_MEAN_KEPT`: an offset x + c read attaining both terms (`offset_lower`) needs
c E[x] >= 0.

Three graphs, x -> relu(W_in x) -> z = W_z h (a readout-like use: the engine's init makes z ~ n^-1/2) -> y -> norm ->
W_out, differing only in y:
* exp_one: exp(tanh z) - 1. E[exp(tanh z)] is not derived, so the premise is stated; it fails (c = -1 against a mean
  near 1) and y falls like n^-1/2 while the offset rows read Theta(1) attained.
* sigmoid_half: sigmoid(z) - 1/2. E[sigmoid(z)] = 1/2 is derived (`conditional_mean`) and cancelled exactly: decided
  failed, the rows read unattained (the norm then states its divisor's attainment).
* symmetric: z + 1, a centred input: decided kept, nothing stated; y stays Theta(1).
Measured at init (the reading's point): rms of y and of the norm's output over widths and seeds.

    python experiments/premises/offset_mean.py
"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install

from tensor_engine import ADAM, Graph, derive_for, parameterize
from tensor_engine.graph import DENSE
from tensor_engine.torch_model import GraphModel, Shape

BASE = {"in": 16, "d": 64, "out": 8}
WIDTHS, SEEDS, PREMISE = (1, 4, 16, 64), (0, 1, 2), "offset mean not cancelled"
OFFSETS = {"exp_one": lambda g, z: g.offset(g.act(g.act(z, "tanh", name="t"), "exp", name="s"), "y", value=-1.0),
           "sigmoid_half": lambda g, z: g.offset(g.act(z, "sigmoid", name="s"), "y", value=-0.5),
           "symmetric": lambda g, z: g.offset(z, "y", value=1.0)}


def graph(kind: str) -> Graph:
    g = Graph()
    i, d, o = g.dim("in"), g.dim("d", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", i, encoding=DENSE), d, "W_in"), "relu", name="h")
    g.loss(g.linear(g.norm(OFFSETS[kind](g, g.linear(h, o, "W_z")), "n"), o, "W_out"))
    return g


def measure(g: Graph, d, rules, width: float, seed: int) -> dict[str, float]:
    torch.manual_seed(seed)
    model = GraphModel(g, d, rules, Shape(BASE, {"width": width}, {})).double()
    x = torch.randn(256, 1, BASE["in"], dtype=torch.float64, generator=torch.Generator().manual_seed(100 + seed))
    with torch.no_grad():
        _, rec = model(None, record=True, inputs={"x": x})
    return {name: rec[name][0].pow(2).mean().sqrt().item() for name in ("y", "n")}


def main():
    for kind in OFFSETS:
        g = graph(kind)
        d = derive_for(g, ADAM)
        rules = parameterize(d, ADAM)
        stated = sorted(s.name for s in d.stated if s.name == PREMISE or s.name.startswith("attained divisors"))
        decided = [f"{x.name}: {x.outcome}" for x in d.decided if x.name == PREMISE]
        print(f"== {kind}: forward y {d.forward['y']}, n {d.forward['n']}; stated {stated}; decided {decided}")
        rows = {w: [measure(g, d, rules, w, s) for s in SEEDS] for w in WIDTHS}
        for w, runs in rows.items():
            print(f"  width x{w:<3d} " + "  ".join(
                f"rms {q} " + " ".join(f"{r[q]:.4f}" for r in runs) for q in ("y", "n")))
        for q in ("y", "n"):
            lo, hi = (sum(math.log(r[q]) for r in rows[w]) / len(SEEDS) for w in (WIDTHS[0], WIDTHS[-1]))
            print(f"  slope of log rms {q} in log width: {(hi - lo) / math.log(WIDTHS[-1] / WIDTHS[0]):+.3f}")


if __name__ == "__main__":
    main()
