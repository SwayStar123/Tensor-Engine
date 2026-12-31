"""The DeepSeek-V4.1 replica's mHC mixing-logit and collapse gradients at init, per width (todo O21(b), PR #501's
base_res and enc_collapse rows). Engine init and rules; one backward on random tokens.

Sinkhorn sublayers: the matrix cotangent G_t = dL/dM_t (G_jk = <g_k, X_j>, checked against autograd), formed in
float64 from the executed values, is split into its doubly centred part cc(G_t) = <dg_k, D_j> (D_j = X_j - mean X,
dg_k = g_k - mean g) and the row / column constant rest; each, and the executed float32 cotangent's rounding (its value
minus G), is pulled back in float64 through the executed Sinkhorn's Jacobian at token t (J_t^T, autograd) and summed
over tokens. The executed base_res gradient minus J^T cc ("remainder") is exactly the constant part's, the G
rounding's and the float32 pull-back's own rounding ("pull-back"), each reported relative to the executed gradient.
Collapse: the weight gradient <g_y, X_k> split into <g_y, mean X> and <g_y, D_k>, each carried to fn.weight's gradient
(their sum checked against autograd).

    PYTHONPATH=. python experiments/mhc_mixing_gradient.py --seeds 3 --ratios 1 2 4 8
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.mhc_gate_terms import ALPHAS
from experiments.models.deepseek import Collapse, HyperConnection, Sublayer
from experiments.models.frontier import REPLICAS
from tensor_engine.crossover import FLOORED_DIVISOR
from tensor_engine.init_law import InitLaw
from tensor_engine.torch_ops import sinkhorn
from tensor_engine.validate import _initialised
from tests.coverage_replica import _example_of, derived


def _rms(t) -> float:
    return t.pow(2).mean().sqrt().item()


def _spread(t):
    return t - t.mean(2, keepdim=True)


def _cos(a, b) -> float:
    return float((a * b).sum() / (a.norm() * b.norm()))


def _sinkhorn_row(hc: HyperConnection, x, g, gm) -> dict:
    """x, g: the sublayer's input stream and output gradient (B, T, n, d); gm: dL/dM (B, T, n, n), as executed."""
    assert _rms(torch.einsum("btjd,btkd->btjk", x, g) - gm) < 1e-3 * _rms(gm), "G_jk = <g_k, X_j>"
    x64, g64 = x.double(), g.double()
    G = torch.einsum("btjd,btkd->btjk", x64, g64)       # the cotangent of the executed values, in float64
    cc = torch.einsum("btjd,btkd->btjk", _spread(x64), _spread(g64))
    n = hc.n
    with torch.no_grad():
        z = hc.fn(F.rms_norm(x.flatten(-2), (hc.nd,)))[..., 2 * n:].reshape(*x.shape[:2], n, n) * hc.alpha_res
        z = (z + hc.base_res).double().requires_grad_(True)
    out = sinkhorn(z, 20, hc.eps)
    pulled = {k: torch.autograd.grad(out, z, v, retain_graph=True)[0].sum((0, 1))
              for k, v in (("cc", cc), ("constant", G - cc), ("G rounding", gm.double() - G))}
    executed = hc.base_res.grad.double()
    remainder = executed - pulled["cc"]         # = constant + G rounding + the float32 pull-back's own rounding
    pullback = remainder - pulled["constant"] - pulled["G rounding"]
    return {"base_res grad": _rms(executed), "J^T cc": _rms(pulled["cc"]), "remainder/exec": _rms(remainder) /
            _rms(executed), "G rounding/exec": _rms(pulled["G rounding"]) / _rms(executed), "pull-back rounding/exec":
            _rms(pullback) / _rms(executed), "constant/exec": _rms(pulled["constant"]) / _rms(executed),
            "cos(exec, J^T cc)": _cos(executed, pulled["cc"]), "sum cc(G)": _rms(cc.sum((0, 1))),
            "D/X": _rms(_spread(x)) / _rms(x), "dg/g": _rms(_spread(g)) / _rms(g)}


def _collapse_row(c: Collapse, x, gy) -> dict:
    """x: the collapse's input (B, T, n, d); gy: its output gradient (B, T, d)."""
    h = F.rms_norm(x.flatten(-2), (c.nd,))
    with torch.no_grad():
        s = torch.sigmoid(c.fn(h) * c.alpha + c.base)
    common = (gy * x.mean(2)).sum(-1, keepdim=True).expand(-1, -1, x.shape[2])
    spread = torch.einsum("btd,btkd->btk", gy, _spread(x))
    to_fn = {k: torch.einsum("btk,bti->ki", s * (1 - s) * c.alpha * v, h) for k, v in (("mean", common),
                                                                                        ("spread", spread))}
    assert _rms(to_fn["mean"] + to_fn["spread"] - c.fn.weight.grad) < 1e-3 * _rms(c.fn.weight.grad)
    return {"fn grad": _rms(c.fn.weight.grad), "from <g,mean X>": _rms(to_fn["mean"]),
            "from <g,D_k>": _rms(to_fn["spread"]), "<g,mean X>": _rms(common), "<g,D_k>": _rms(spread)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--ratios", type=float, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--alpha0", type=float, default=0.01)
    parser.add_argument("--float64", action="store_true", help="build and run the model in float64")
    args = parser.parse_args()
    if args.float64:
        torch.set_default_dtype(torch.float64)
    traced, d, rules = derived("deepseek_v41")
    for name in ("dec.0.attn.hc.base_res", "dec.0.moe.hc.base_res", "enc_collapse.fn.weight"):
        print("engine grad", name, d.params[name].grad)
    rules = {n: replace(r, past_crossover=()) for n, r in rules.items()}
    d = replace(d, crossovers={k: tuple(c for c in cs if c.claim != FLOORED_DIVISOR) for k, cs in d.crossovers.items()})
    replica = REPLICAS["deepseek_v41"]
    base = {name: traced.bases[name] for name in traced.build_axes}
    fixed = {name: v for name, v in traced.bases.items() if name not in traced.build_axes}
    rows: dict = {}
    for ratio in args.ratios:
        values = {**base, "width": round(base["width"] * ratio), "depth": 2}
        for seed in range(args.seeds):
            torch.manual_seed(seed)
            model, (idx,) = _initialised(replica.build(**values), _example_of("deepseek_v41"), traced, d, rules, {**fixed, **values},
                                         "cpu", InitLaw.GAUSSIAN)
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name.endswith(ALPHAS):
                        p.mul_(args.alpha0 / 0.01)
            seen: dict = {}

            def keep(key, tensor, given=None):          # returns None: a forward hook's value replaces the output
                if given is not None:
                    seen[key[0], "x"] = given.detach()
                tensor.register_hook(lambda grad: seen.__setitem__(key, grad.detach()))
            for k, m in model.named_modules():
                if isinstance(m, (Sublayer, Collapse)):
                    m.register_forward_hook(lambda mod, i, o, k=k: keep((k, "g"), o, i[0]))
                if isinstance(m, HyperConnection):
                    m.register_forward_hook(lambda mod, i, o, k=k: keep((k, "gm"), o[2]))
            targets = torch.randint(0, 256, idx.shape, generator=torch.Generator().manual_seed(1000 + seed))
            F.cross_entropy(model(idx).reshape(-1, 256), targets.reshape(-1)).backward()
            for k, m in model.named_modules():
                if isinstance(m, Sublayer):
                    row = _sinkhorn_row(m.hc, seen[k, "x"], seen[k, "g"], seen[f"{k}.hc", "gm"])
                elif isinstance(m, Collapse):
                    row = _collapse_row(m, seen[k, "x"], seen[k, "g"])
                else:
                    continue
                rows.setdefault(k, {}).setdefault(ratio, []).append(row)
    ratios = np.log(sorted(args.ratios))
    for k, by_ratio in rows.items():        # per quantity: the seeds' mean slope over every ratio and its SE
        line = []
        for q in by_ratio[min(by_ratio)][0]:
            v = np.array([[s[q] for s in by_ratio[r]] for r in sorted(by_ratio)])
            if q.startswith("cos") or v.min() <= 0:
                line.append(f"{q} " + " ".join(f"{x:+.2f}" for x in v.mean(1)))
            else:
                slopes = [np.polyfit(ratios, np.log(v[:, i]), 1)[0] for i in range(v.shape[1])]
                se = np.std(slopes, ddof=1) / len(slopes) ** 0.5
                line.append(f"{q} {np.mean(slopes):+.2f}±{se:.2f} ({v[0].mean():.2e})")
        print(k, " | ".join(line))


if __name__ == "__main__":
    main()
