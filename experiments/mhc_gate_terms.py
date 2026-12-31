"""The DeepSeek-V4.1 replica's mHC gate uses u = alpha m (m = fn(RMSNorm(vec X)) restricted to a gate's rows) after one
engine-parameterised Adam step, split exactly into du = alpha0 dm + m dalpha + dalpha dm per width (todo O21).

dm is split again into fn's own step on the gate's rows (`dm_own`, the input held) and the rest (the input's change).
Slopes are fitted over every ratio given (seed mean and its standard error); the base build's value in brackets.
``--steps T`` splits the T-th step, after T - 1 on the same batch (``--fresh``: fresh ones). ``--alpha0`` rescales
every alpha's start (the replica's 0.01); ``--plant`` steps every alpha at width^(1/2) times its
derived lr (the planted fault). Every run, clean and planted, executes the open lr envelopes by an intervention
(`W_DOWN_MEETING`), not by an engine path.

    PYTHONPATH=. python experiments/mhc_gate_terms.py --alpha0 0.01 --seeds 4 --ratios 1 2 4 8
"""
from __future__ import annotations

import argparse
import sys
import pickle
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.models.deepseek import HyperConnection
from experiments.models.frontier import REPLICAS
from tensor_engine import ADAM
from tensor_engine.crossover import FLOORED_DIVISOR
from tensor_engine.exponents import Envelope
from tensor_engine.init_law import InitLaw
from tensor_engine.torch_optim import DEFAULT_BETAS, EngineOptimizer
from tensor_engine.validate import BASE_EPS, _initialised
from tests.coverage_replica import _example_of, derived

# an intervention, not the engine's application: master leaves an open lr envelope unapplied (OpenBranchConstants) and
# PR #501's `finite_width.branch` leaves a straddling transfer unresolved; this executes each envelope on the branch
# #501's derived meeting (P_eff = 64, 3.11x the base width) selects, so the routed W_down lr jumps ~1.76x between the
# ratios 2 and 4. The router measures the same with the coherent branch at every ratio (findings 2026-12-01).
W_DOWN_MEETING = 3.11
ALPHAS = ("alpha_pre", "alpha_post", "alpha_res")
DAMPED = ("hc.base_res", "hc.alpha_res", "hc.base_pre", "hc.fn.weight", "collapse.fn.weight")   # #501's eps rows
# a readout's change: own step against the input's
ROUTERS = tuple(f"{s}.{b}.moe.body.router" for s in ("enc", "dec") for b in (0, 1))


def _executed(rules, ratio, meeting: float = W_DOWN_MEETING):
    """Each open lr envelope on the branch ``meeting`` selects at ``ratio`` (the routed W_down's, PR #501)."""
    def branch(lr):
        pick = max if ratio < meeting else min
        return pick(lr.terms, key=lambda m: m.get("width"))
    return {n: replace(r, lr=branch(r.lr)) if isinstance(r.lr, Envelope) else r for n, r in rules.items()}


def _rms(t) -> float:
    return t.pow(2).mean().sqrt().item()


def _terms(mod, x0, x1, w0, a0, a1):
    """The RMS of each term of du per gate (pre, post, res)."""
    def mixes(x, w):
        return F.linear(F.rms_norm(x.flatten(-2), (mod.nd,)), w)
    m0, m1, own = mixes(x0, w0), mixes(x1, mod.fn.weight), mixes(x0, mod.fn.weight)
    n, out = mod.n, {}
    for gate, rows in (("pre", slice(0, n)), ("post", slice(n, 2 * n)), ("res", slice(2 * n, None))):
        m, dm, da = m0[..., rows], m1[..., rows] - m0[..., rows], a1[gate] - a0[gate]
        out[gate] = {"m": _rms(m), "dm": _rms(dm), "dm_own": _rms(own[..., rows] - m), "dalpha": abs(da.item()),
                     "alpha0_dm": _rms(a0[gate] * dm), "m_dalpha": _rms(m * da), "dalpha_dm": _rms(da * dm),
                     "total": _rms(a1[gate] * m1[..., rows] - a0[gate] * m), "u": _rms(a1[gate] * m1[..., rows])}
    return out


def measure(alpha0: float, seeds: int, ratios, plant: bool, steps: int = 1, fresh: bool = False,
            meeting: float = W_DOWN_MEETING) -> dict:
    traced, d, rules = derived("deepseek_v41")
    rules = {n: replace(r, past_crossover=()) for n, r in rules.items()}    # run past crossovers, as conformance does
    d = replace(d, crossovers={k: tuple(c for c in cs if c.claim != FLOORED_DIVISOR) for k, cs in d.crossovers.items()})
    replica = REPLICAS["deepseek_v41"]
    base = {name: traced.bases[name] for name in traced.build_axes}
    fixed = {name: v for name, v in traced.bases.items() if name not in traced.build_axes}
    found = {}
    for ratio in ratios:
        values = {**base, "width": round(base["width"] * ratio), "depth": 2}
        scale = {**fixed, **values}
        for seed in range(seeds):
            torch.manual_seed(seed)
            model, inputs = _initialised(replica.build(**values), _example_of("deepseek_v41"), traced, d, rules, scale, "cpu",
                                         InitLaw.GAUSSIAN)
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name.endswith(ALPHAS):
                        p.mul_(alpha0 / 0.01)
            groups = traced.param_groups(model, _executed(rules, ratio, meeting), scale, 1e-3, BASE_EPS / replica.seq,
                                         optimizer=ADAM, base_betas=DEFAULT_BETAS, reference=traced.bases)
            if plant:
                for group in groups:
                    if group["name"].endswith(ALPHAS):
                        group["lr"] *= ratio ** 0.5
            opt = EngineOptimizer(groups)
            modules = dict(model.named_modules())
            hcs = {k: m for k, m in modules.items() if isinstance(m, HyperConnection)}
            seen = {}
            hooks = [modules[k].register_forward_pre_hook(lambda _, a, k=k: seen.__setitem__(k, a[0].detach().clone()))
                     for k in (*hcs, *ROUTERS)]
            (idx,) = inputs
            targets = torch.randint(0, 256, idx.shape, generator=torch.Generator().manual_seed(1000 + seed))
            model.train()
            initial = {k: {g: getattr(m, f"alpha_{g}").detach().clone() for g in ("pre", "post", "res")}
                       for k, m in hcs.items()}
            draws = torch.Generator().manual_seed(2000 + seed)
            for _ in range(steps - 1):      # earlier steps (on fresh batches with ``fresh``); the last one is split
                if fresh:
                    idx, targets = (torch.randint(0, 256, idx.shape, generator=draws) for _ in range(2))
                opt.zero_grad()
                F.cross_entropy(model(idx).reshape(-1, 256), targets.reshape(-1)).backward()
                opt.step()
            if fresh and steps > 1:         # the split step on a batch of its own too
                idx, targets = (torch.randint(0, 256, idx.shape, generator=draws) for _ in range(2))
            logits = model(idx)
            before = dict(seen)
            params0 = {n: p.detach().clone() for n, p in model.named_parameters()}
            routers = {k: modules[k].weight.detach().clone() for k in ROUTERS}
            start = {k: (m.fn.weight.detach().clone(), {g: getattr(m, f"alpha_{g}").detach().clone()
                                                        for g in ("pre", "post", "res")}) for k, m in hcs.items()}
            opt.zero_grad()
            F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)).backward()
            opt.step()
            eps = {p: g["eps"] for g in groups for p in g["params"]}
            for name, p in model.named_parameters():
                if name.endswith(DAMPED) and name.startswith(("dec.", "enc.", "enc_collapse")):
                    g = _rms(p.grad)      # RMS gradient against the group's eps, not per entry
                    found.setdefault((name, "param"), {}).setdefault(ratio, []).append(
                        {"grad": g, "grad/eps": g / eps[p], "update": _rms(p.detach() - params0[name])})
            with torch.no_grad():
                model(idx)
                for k, m in hcs.items():
                    after = {g: getattr(m, f"alpha_{g}") for g in ("pre", "post", "res")}
                    for gate, row in _terms(m, before[k], seen[k], *start[k], after).items():
                        lr = next(g["lr"] for g in groups if g["name"] == f"{k}.alpha_{gate}")
                        moved = abs((after[gate] - initial[k][gate]).item())    # cumulative, and the step's regime
                        found.setdefault((k, gate), {}).setdefault(ratio, []).append(
                            {**row, "alpha_moved": moved, "u": row["u"], "dalpha/lr": row["dalpha"] / lr})
                for k, w0 in routers.items():
                    w1, x0, x1 = modules[k].weight, before[k], seen[k]
                    found.setdefault((k, "logits"), {}).setdefault(ratio, []).append(
                        {"own": _rms(F.linear(x0, w1 - w0)), "input": _rms(F.linear(x1 - x0, w0)),
                         "total": _rms(F.linear(x1, w1) - F.linear(x0, w0))})
            for h in hooks:
                h.remove()
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha0", type=float, default=0.01)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--ratios", type=float, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--plant", action="store_true")
    parser.add_argument("--steps", type=int, default=1, help="the split step's index")
    parser.add_argument("--fresh", action="store_true", help="the earlier steps on fresh batches (else the same one)")
    parser.add_argument("--meeting", type=float, default=W_DOWN_MEETING,
                        help="the ratio the open envelopes switch branch at (0: the coherent one everywhere)")
    parser.add_argument("--out")
    args = parser.parse_args()
    found = measure(args.alpha0, args.seeds, args.ratios, args.plant, args.steps, args.fresh, args.meeting)
    if args.out:
        with open(args.out, "wb") as f:
            pickle.dump(found, f)
    ratios = np.log(sorted(args.ratios))
    for (k, kind), by_ratio in found.items():        # per quantity: the seeds' mean slope over every ratio, its SE
        line = []
        for q in by_ratio[min(by_ratio)][0]:
            values = np.array([[row[q] for row in by_ratio[r]] for r in sorted(by_ratio)])
            if values.min() > 0:
                slopes = [np.polyfit(ratios, np.log(values[:, i]), 1)[0] for i in range(values.shape[1])]
                line.append(f"{q} {np.mean(slopes):+.2f}±{np.std(slopes, ddof=1) / len(slopes) ** 0.5:.2f} "
                            f"({values[0].mean():.2e})")
        print(f"{k} {kind}: " + " | ".join(line))

if __name__ == "__main__":
    main()
