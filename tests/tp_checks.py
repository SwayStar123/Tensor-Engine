"""Shared by the Tensor Programs limit tests of the frontier primitives (`tests/test_tp_primitives.py`): a graph trained
in the infinite-width limit (`tensor_engine.tp`) against the same graph at finite widths (`tp.finite`).

For every tensor and step the RMS of the limit's series evaluated at the width ratio r (all kept orders) is compared
with the RMS of the finite-width tensor (key-masked entries left out, as `validate.rms`), averaged over seeds. A
tensor is compared only where the series has converged at r (each lower order small against the leading one: the
expansion in r^-1/2 is an asymptotic series, and a tensor whose leading order is small against its fluctuation, e.g. a
normalised readout-like input, is only reached at larger r), and with a tolerance from the number of independent
entries (a Gaussian's sample RMS fluctuates by 1/sqrt(2 N), which dominates for fixed-size tensors such as logits).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from tensor_engine import derive_for, parameterize
from tensor_engine.tp.finite import finite_trace
from tensor_engine.tp.program import LimitModel

CONVERGED = 0.25          # each lower order's share of the leading one at the compared width


def series_at(series, r: float) -> torch.Tensor | None:
    total = None
    for e, t in series.terms.items():
        x = t.coef.double() * float(r) ** float(e)
        total = x if total is None else total + x
    return total


def converged(series, r: float) -> bool:
    if series.is_zero:
        return False
    lead = series.lead
    top = series.terms[lead].coef.double().pow(2).mean().sqrt().item()
    return all(t.coef.double().pow(2).mean().sqrt().item() * float(r) ** float(e - lead) <= CONVERGED * top
               for e, t in series.terms.items() if e != lead)


def visible_rms(x: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[float, int]:
    """(RMS, number of entries) over the entries that are not masked or -inf."""
    x = x.double()
    if mask is not None:
        x = x[~mask.expand(x.shape)]
    x = x[torch.isfinite(x)]
    return (x.pow(2).mean().sqrt().item() if x.numel() else 0.0), x.numel()


@dataclass
class Comparison:
    """limit RMS and finite RMS per width, per (step, tensor key)."""
    rows: dict = field(default_factory=dict)       # (t, key) -> {"lim": {r: rms}, "n": entries, "fin": {r: rms}, "ok": ...}
    issues: list = field(default_factory=list)
    ratios: tuple = ()
    seeds: tuple = (1, 1)
    saturated: int | None = None                 # first forward step outside the limit's bounded-map regime

    def tolerance(self, key) -> float:
        n = max(self.rows[key]["n"], 1)
        return 3 * math.sqrt(1 / (2 * n * self.seeds[0]) + 1 / (2 * n * self.seeds[1])) + 0.04

    def errors(self, r: float, names=None, floor: float = 1e-3):
        """[(key, relative error fin / lim - 1, tolerance)] at width ratio r over the converged tensors."""
        out = []
        for key, row in self.rows.items():
            if names is not None and key[1][0] not in names:
                continue
            if row["lim"].get(r, 0) > floor and row["ok"].get(r) and row["fin"].get(r) is not None:
                out.append((key, row["fin"][r] / row["lim"][r] - 1, self.tolerance(key)))
        return out

    def failures(self, r: float, names=None):
        return [(key, err, tol) for key, err, tol in self.errors(r, names) if abs(err) > tol]


def limit_vs_finite(graph, optimizer, base: dict, tokens, targets, steps: int, *, ratios=(8, 32), inputs=None,
                    base_depth=None, other=None, lr: float = 0.02, virtual: int = 32, sample: int = 256,
                    limit_seeds: int = 2, finite_seeds: int = 3, eps: float | None = None, derivation=None,
                    gradients: bool = False, **limit_kwargs) -> Comparison:
    """Train ``graph`` under the engine's rules for ``optimizer`` in the limit (``limit_seeds`` samples of
    ``virtual`` particles per base unit) and at the widths ``ratios`` (``finite_seeds`` each); ``other``: ratios of the
    other axes (depth, ...) in both. ``eps``: Adam's base damping in both (default none: with the engine's eps an
    exponent where eps dominates the gradient makes the limit asymptotic only beyond any width a finite run reaches).
    ``gradients``: also compare each tensor's loss gradient (rows named ``"grad <tensor>"``)."""
    d = derivation or derive_for(graph, optimizer, init_independent_of=("depth",))
    rules = parameterize(d, optimizer)
    traces = [LimitModel(graph, d, rules, optimizer, base, base_depth, other, base_lr=lr, virtual=virtual,
                         sample=sample, seed=s, base_eps=eps, **limit_kwargs).train(tokens, targets, steps, inputs)
              for s in range(limit_seeds)]
    saturations = {trace.saturated for trace in traces}
    if len(saturations) != 1:
        ordered = sorted(saturations, key=lambda x: -1 if x is None else x)
        raise RuntimeError(f"limit saturation differs across seeds: {ordered}")
    out = Comparison(issues=traces[0].issues, ratios=tuple(ratios), seeds=(limit_seeds, finite_seeds),
                     saturated=traces[0].saturated)
    for r in ratios:
        fins = [finite_trace(graph, d, rules, optimizer, base, {"width": float(r), **(other or {})}, tokens, targets,
                             steps, base_depth=base_depth, base_lr=lr, base_eps=eps, seed=s, inputs=inputs)
                for s in range(finite_seeds)]
        for t in range(min(len(trace.values) for trace in traces)):
            for key in fins[0]["values"][t]:
                if key not in traces[0].values[t]:
                    continue
                series = [tr.values[t][key] for tr in traces]
                masks = [tr.masks[t].get(key) for tr in traces]
                lims = [visible_rms(series_at(s, r), m) if not s.is_zero else (0.0, 0) for s, m in zip(series, masks)]
                row = out.rows.setdefault((t, key), {"lim": {}, "fin": {}, "ok": {}})
                row["lim"][r] = math.sqrt(sum(rms ** 2 for rms, _ in lims) / limit_seeds)
                row["n"] = lims[0][1]
                row["fin"][r] = math.sqrt(sum(visible_rms(f["values"][t][key])[0] ** 2 for f in fins) / finite_seeds)
                row["ok"][r] = all(converged(s, r) for s in series if not s.is_zero) and any(
                    not s.is_zero for s in series)
        for t in range(min(len(trace.grads) for trace in traces) if gradients else 0):
            for key in fins[0]["grads"][t]:
                if key not in traces[0].grads[t]:
                    continue
                series = [tr.grads[t][key] for tr in traces]
                lims = [visible_rms(series_at(s, r)) if not s.is_zero else (0.0, 0) for s in series]
                row = out.rows.setdefault((t, (f"grad {key[0]}", key[1])), {"lim": {}, "fin": {}, "ok": {}})
                row["lim"][r] = math.sqrt(sum(rms ** 2 for rms, _ in lims) / limit_seeds)
                row["n"] = lims[0][1]
                row["fin"][r] = math.sqrt(sum(visible_rms(f["grads"][t][key])[0] ** 2 for f in fins) / finite_seeds)
                row["ok"][r] = all(converged(s, r) for s in series if not s.is_zero) and any(
                    not s.is_zero for s in series)
    return out
