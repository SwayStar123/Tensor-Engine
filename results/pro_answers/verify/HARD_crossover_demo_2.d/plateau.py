"""Focus 5: does the lr optimum stop drifting once every sign read is on its hard-uses plateau (PR #418's "none" rule)?
Embedding (V = 128, Zipf) -> read, rendered and stepped by the engine (trace, derive_for, parameterize,
EngineOptimizer(ADAM)), float64, quadratic loss, `uses` tokens per step. The read's hard-uses crossover is
h = (pi/2) uses - 1 and its slope onset at tau is `SignAction.onsets(TAU).slope` (PR #418). Every width run is past it.
BASE_WIDTH is the trace's base build (8; 256 gives the demo arm's convention, hidden lr = base lr * 256 / n).
PR #418's `predictions.plateau` is printed for the toy's derivation: "off" empty is its condition for "none".
Run on a checkout of PR #418 (ENGINE_ROOT). Usage: plateau.py uses widths(comma) [seeds]"""
import os
import sys

sys.path.insert(0, os.environ["ENGINE_ROOT"])
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from tensor_engine import ADAM, EngineOptimizer, derive_for, parameterize, trace  # noqa: E402
from tensor_engine.effective_positions import declared  # noqa: E402
from tensor_engine.finite_width import SignAction  # noqa: E402
from experiments.demos import predictions  # noqa: E402

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
V, M, T, TAU_NOISE, TOLERANCE = 128, 8, 128, 1.0, 1 / 12
p = 1.0 / (np.arange(V) + 3.7)
p /= p.sum()


class Toy(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.tok = nn.Embedding(V, width)
        self.out = nn.Linear(width, M, bias=False)

    def forward(self, idx):
        return self.out(self.tok(idx))


BASE = int(os.environ.get("BASE_WIDTH", 8))        # the trace's base build: the read's lr is base lr * BASE / n
TRACE_TOKENS = 24
traced = trace(Toy, lambda model: (torch.randint(0, V, (4, 6)),), widths=(BASE, 2 * BASE), layouts={"idx": "BS"})
derivation = derive_for(traced.graph, ADAM)
rules = parameterize(derivation, ADAM)
a = torch.from_numpy(np.random.default_rng(20_000).standard_normal((M, V)))
t = np.arange(1, T + 1)
warm = max(1, round(0.02 * T))
SCHEDULE = np.where(t <= warm, t / warm, 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * (t - warm) / max(1, T - warm))))


def final_loss(width, seed, octave, uses):
    torch.manual_seed(seed)
    model = Toy(width)
    traced.init_(model, rules, {"width": width})
    traced.apply_multipliers(model, rules, {"width": width}, factors=derivation.factors)
    groups = traced.param_groups(model, rules, {"width": width}, base_lr=2.0**octave, base_eps=1e-30,
                                 base_betas=(0.9, 0.95), optimizer=ADAM)
    base = [g["lr"] for g in groups]
    opt = EngineOptimizer(groups)
    rng = np.random.default_rng(10_000 + seed)
    for s in SCHEDULE:
        ids = torch.from_numpy(rng.choice(V, size=uses, p=p))
        y = a[:, ids].T + TAU_NOISE * torch.from_numpy(rng.standard_normal((uses, M)))
        for g, lr in zip(opt.param_groups, base):
            g["lr"] = lr * s
        opt.zero_grad()
        (0.5 * (model(ids) - y).square().sum()).backward()
        opt.step()
    with torch.no_grad():
        return float(((model.out.weight @ model.tok.weight.T - a).square().sum(0) * torch.from_numpy(p)).sum() / (2 * M))


def optimum(width, seed, centre, uses):
    grid = centre + np.arange(-1.5, 1.5001, 0.25)
    with np.errstate(all="ignore"):
        ll = np.log([final_loss(width, seed, o, uses) for o in grid])
    ll = np.where(np.isfinite(ll), ll, 1e9)
    k = int(np.argmin(ll))
    j = slice(max(0, k - 2), min(len(grid), k + 3))
    c2, c1, _ = np.polyfit(grid[j], ll[j], 2)
    edge = k in (0, len(grid) - 1) or c2 <= 0
    return (grid[k] if edge else -c1 / (2 * c2)), edge


if __name__ == "__main__":
    uses = int(sys.argv[1])
    widths = [int(x) for x in sys.argv[2].split(",")]
    seeds = range(int(sys.argv[3]) if len(sys.argv) > 3 else 5)
    law = SignAction(declared(uses, "the read's hard uses per step"))
    print(f"base width {BASE}, uses per step {uses}: hard-uses meeting h {law.meeting:.1f}, slope onset at tau = 1/12: {law.onsets(TOLERANCE).slope:.0f}; "
          f"widths {widths} (the embedding is a lookup: no sign read)", flush=True)
    print(f"  PR #418 predictions.plateau at the base build: {predictions.plateau(derivation, 'width', uses / TRACE_TOKENS, TRACE_TOKENS)}",
          flush=True)
    opts, edges = np.zeros((len(seeds), len(widths))), []
    for i, width in enumerate(widths):
        coarse = np.arange(-14.0, 2.01, 1.0)
        with np.errstate(all="ignore"):
            lc = np.array([final_loss(width, 0, o, uses) for o in coarse])
        centre = coarse[int(np.nanargmin(np.where(np.isfinite(lc), lc, np.inf)))]
        for j, seed in enumerate(seeds):
            opts[j, i], edge = optimum(width, seed, centre, uses)
            if edge:
                edges.append((width, seed))
    d = np.diff(opts, axis=1)
    se = d.std(0, ddof=1) / np.sqrt(len(d))
    print(f"  log2 base lr* " + " ".join(f"{v:+.3f}" for v in opts.mean(0)) + " | drift per doubling "
          + " ".join(f"{m:+.3f}({s:.3f})" for m, s in zip(d.mean(0), se)) + f" | tau {TOLERANCE:.3f}" + (f" EDGE {edges}" if edges else ""),
          flush=True)
