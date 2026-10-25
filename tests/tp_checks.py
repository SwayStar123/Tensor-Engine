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
from tensor_engine.newton_schulz import NEWTON_SCHULZ, NEWTON_SCHULZ_STEPS, spectrum_status
from tensor_engine.tp import limits, updates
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
    out = Comparison(issues=traces[0].issues, ratios=tuple(ratios), seeds=(limit_seeds, finite_seeds))
    for r in ratios:
        fins = [finite_trace(graph, d, rules, optimizer, base, {"width": float(r), **(other or {})}, tokens, targets,
                             steps, base_depth=base_depth, base_lr=lr, base_eps=eps, seed=s, inputs=inputs)
                for s in range(finite_seeds)]
        for t in range(steps + 1):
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
        for t in range(steps if gradients else 0):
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


# ----- Muon's executed limit spectrum ---------------------------------------------------------------------------------

GAIN = NEWTON_SCHULZ[0] ** NEWTON_SCHULZ_STEPS       # p_K'(0) = a^K
POLAR_BAND = (17 / 25, 121 / 100)      # claims.muon_rank_cap: every normalised value >= 7/2500 is mapped into it
BAND_EDGE = 7 / 2500


def span_spectra(k: torch.Tensor, out: torch.Tensor, a: torch.Tensor, b: torch.Tensor):
    """(the gradient's normalised singular values, the update on each of their directions) for D K X^T -> D K' X^T
    from A = D^T D, B = X^T X, through A^1/2 K B^1/2: Gram eigenvalues put values below sqrt(eps) relative at roundoff,
    so they are numerically zero and left out."""
    def root(m):
        e, v = torch.linalg.eigh(m)
        return v @ torch.diag(e.clamp_min(0).sqrt()) @ v.T
    ra, rb = root(a), root(b)
    u, s, vh = torch.linalg.svd(ra @ k @ rb)
    r = int((s > s[0] * math.sqrt(max(k.shape) * torch.finfo(s.dtype).eps)).sum())
    return s[:r] / s[:r].norm(), torch.diagonal(u[:, :r].T @ ra @ out @ rb @ vh[:r].T)


@dataclass
class MuonCall:
    """One Newton-Schulz call of the limit at update ``step``: the gradient's normalised singular values and the update
    on their directions, the core's size (the live history's outer-product terms) and its matrix: "grown" (both fans
    grow), "member" (a growing group's member block with fixed rows, `per_member`) or "explicit" (one growing side)."""
    step: int
    gradient: torch.Tensor
    update: torch.Tensor
    terms: int
    kind: str

    @property
    def polar(self) -> bool:
        return spectrum_status(self.gradient.numpy()).polar_like

    @property
    def lifted(self) -> torch.Tensor:
        return (self.update >= POLAR_BAND[0]) & (self.update <= POLAR_BAND[1])


def record_muon(monkeypatch) -> list[MuonCall]:
    """Record every Newton-Schulz call of `LimitModel` (`tp.updates.newton_schulz_core`, Muon's update in the limit)."""
    calls: list[MuonCall] = []
    state = {"step": 0, "kind": "explicit"}
    core, limit_step = updates.newton_schulz_core, LimitModel.step
    grown_step, per_member = limits.Orthogonal.grown_step, limits.Orthogonal.per_member

    def spied_core(k, a, b, eps=0.0):
        out = core(k, a, b, eps)
        calls.append(MuonCall(state["step"], *span_spectra(k, out, a, b), k.shape[0], state["kind"]))
        return out

    def spied_step(self, t):
        state["step"] = t
        return limit_step(self, t)

    def within(kind, method):
        def spied(*args):
            state["kind"] = kind
            try:
                return method(*args)
            finally:
                state["kind"] = "explicit"
        return spied
    monkeypatch.setattr(updates, "newton_schulz_core", spied_core)
    monkeypatch.setattr(LimitModel, "step", spied_step)
    monkeypatch.setattr(limits.Orthogonal, "grown_step", within("grown", grown_step))
    monkeypatch.setattr(limits.Orthogonal, "per_member", staticmethod(within("member", per_member)))
    return calls


def assert_muon_spectra(calls: list[MuonCall], steps: int) -> set[str]:
    """Every limit Muon update is flat over its counted directions (`Structure.FLAT`, claims.muon_rank_cap): each
    value >= 7/2500 is lifted into the polar band, the rest map at most linearly (p_K(s) <= a^K s). A later step adds
    the momentum history's weak new directions below a^-K, on the linear branch, which the per-direction polar check
    (`calculus.ORTHOGONAL_SATURATED_BRANCH`) detects. Returns the kinds of matrix whose first-step gradient is not
    polar."""
    assert {c.step for c in calls} == set(range(1, steps + 1))
    for c in calls:
        roundoff = math.sqrt(c.terms * torch.finfo(c.update.dtype).eps) * float(c.update.abs().max())
        assert bool(c.lifted[c.gradient >= BAND_EDGE].all()), c
        assert bool((c.update <= GAIN * c.gradient + roundoff).all()), c
    assert any(not c.polar for c in calls if c.step > 1)
    return {c.kind for c in calls if c.step == 1 and not c.polar}


def assert_engine_polar(derivation):
    """Every trained matrix's rule states the polar branch the limit runs at step 1."""
    from tensor_engine.calculus import ORTHOGONAL_SATURATED_BRANCH
    matrices = [name for name, r in derivation.params.items() if r.param.is_matrix and r.param.trainable]
    assert matrices and all(ORTHOGONAL_SATURATED_BRANCH in derivation.param_stated[name] for name in matrices)
