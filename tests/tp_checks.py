"""Shared by the Tensor Programs limit tests (`tests/test_tp_*.py`): their cases and assertions, and a graph trained
in the infinite-width limit (`tensor_engine.tp`) against the same graph at finite widths (`tp.finite`).

For every tensor and step the RMS of the limit's series evaluated at the width ratio r (all kept orders) is compared
with the RMS of the finite-width tensor (key-masked entries left out, as `validate.rms`), averaged over seeds. A
tensor is compared only where the series has converged at r (each lower order small against the leading one: the
expansion in r^-1/2 is an asymptotic series, and a tensor whose leading order is small against its fluctuation, e.g. a
normalised readout-like input, is only reached at larger r), within the band of the seeds' own scatter
(`Comparison.deviation`), with no allowance for finite-width bias: a bias the band resolves fails.
"""
from __future__ import annotations

import gc
import math
import statistics
from dataclasses import dataclass, field, replace
from fractions import Fraction

import numpy as np
import torch
from scipy import optimize

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.assumptions import Structure
from tensor_engine.calculus import FLAT_SPECTRUM, Orthogonal, counted_rank
from tensor_engine.claims import NEWTON_SCHULZ_BAND
from tensor_engine.newton_schulz import (NEWTON_SCHULZ, NEWTON_SCHULZ_LINEAR_GAIN as GAIN, NEWTON_SCHULZ_STEPS,
                                         newton_schulz_polynomial, orthogonal_saturated_branch, spectrum_status)
from tensor_engine import newton_schulz
from tensor_engine.param_geometry import param_geometry
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.tp import finite, limits, updates
from tensor_engine.model_zoo.models import dropout_mlp
from tensor_engine.tp.program import LimitModel
from tests import bands


# ----- shared cases and assertions ------------------------------------------------------------------------------------

def data(batch=2, positions=8, vocab=16, dense=None, seed=0):
    gen = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, vocab, (batch, positions), generator=gen)
    targets = torch.randint(0, vocab if dense is None else dense, (batch, positions), generator=gen)
    inputs = None if dense is None else {"x": torch.randn(batch, positions, 16, generator=gen)}
    return tokens, targets, inputs


def smooth_block(graph, name: str = "act", fn: str = "gelu"):
    """``graph`` with its block's activation ``name`` a smooth one: through a kinked one every gradient is unknown a
    quarter order below its lead (`tp.series.kink_order`), above the r^-1/2 the gates' gradients are read at."""
    graph.tensors[name].producer.attrs["fn"] = fn
    return graph


def assert_decided(rows) -> None:
    """Some row is decided and none refused (a refused run would pass "no real rows" vacuously). ``rows``: `Row`s, or a
    {key: kind} dict. A decided row is agree, real or onset."""
    kinds = set(rows.values()) if isinstance(rows, dict) else {r.kind for r in rows}
    assert kinds & {"agree", "real", "onset"} and "refused" not in kinds, kinds


class Family:
    """One test's limit-vs-finite bands at one Bonferroni count, the distinct (comparison, row, ratio) bands it reads,
    so the test fails by chance at most LEVEL; its planted faults and growth checks read the same bands. Checked when
    its ``with`` block exits."""

    def __init__(self):
        self.bands, self.matched, self.missed, self.faults, self.growth = {}, set(), set(), {}, []

    def __enter__(self) -> Family:
        return self

    def __exit__(self, kind, *_) -> None:
        if kind is None:
            self.check()

    def _band(self, cmp, key, r: float) -> tuple:
        return self.bands.setdefault((id(cmp), key, r), (cmp, key, r))

    def match(self, cmp, r: float, names=None, *, keys=None, at_least: int = 1, floor: float = 1e-3, faults=(),
              stated=(), refusals=(), misses=()) -> list:
        """The converged rows of ``names`` above ``floor`` (a row selection, never a band width), or the rows ``keys``,
        match finite width, and leave their band planted an exponent off by 1/2 or ``faults`` times off; listed
        ``misses`` stay outside it. Statements outside ``stated`` and refusals outside ``refusals`` fail."""
        if keys is None:
            keys = cmp.compared(r, names, floor)
        assert all(cmp.rows[key]["lim"][r] > 0 for key in keys), keys
        assert len(keys) >= at_least, f"{len(keys)} tensors compared, {at_least} needed"
        assert set(misses) <= set(keys), f"listed misses not compared at {r}: {set(misses) - set(keys)}"
        for key in keys:
            self._band(cmp, key, r)
            if key in misses:
                self.missed.add((id(cmp), key, r))
                continue
            self.matched.add((id(cmp), key, r))
            self.faults |= {(id(cmp), key, r, f): (cmp, key, r, f) for f in (*half_order(r), *faults)}
        assert [s for _, s in cmp.stated if s not in stated] == []
        assert [i for i in cmp.refusals if not any(s in i for s in refusals)] == []
        return keys

    def converges(self, cmp, names=None, floor: float = 1e-3) -> None:
        """No row converged at the smallest and largest ratio has an error growing with the width (`bands.grows`)."""
        small, large = cmp.ratios[0], cmp.ratios[-1]
        keys = set(cmp.compared(small, names, floor)) & set(cmp.compared(large, names, floor))
        assert keys, "no tensor converged at both ratios"
        self.growth += [(self._band(cmp, key, small), self._band(cmp, key, large)) for key in sorted(keys, key=str)]

    def check(self) -> None:
        sizing = self._sized(len(self.bands))
        tests = sizing.tests
        sizes = {tuple(map(len, cmp.rows[key]["squares"][r])) for cmp, key, r in self.bands.values()}
        uncalibrated = [(n, m, tests, sizing.sd) for n, m in sizes
                        if n != m or (n, tests, sizing.sd) not in bands.OPERATING]
        assert uncalibrated == [], f"`log_ratio` is not calibrated at {uncalibrated}: `bands.OPERATING`"
        at = {band: cmp.deviation(key, r, tests) for band, (cmp, key, r) in self.bands.items()}
        failures = [(key, r, round(float(e), 3), round(float(h), 3)) for (i, key, r), (e, h) in at.items()
                    if (i, key, r) in self.matched and abs(e) > h]
        assert failures == [], f"outside the band at {tests} bands: {failures}"
        closed = [(key, r) for i, key, r in self.missed if bands.within(at[(i, key, r)])]
        assert closed == [], f"listed misses inside their band: remove them from tests/known_misses.py: {closed}"
        held = [(key, r, f) for cmp, key, r, f in self.faults.values()
                if bands.within(cmp.planted(key, r, f).deviation(key, r, tests))]
        assert held == [], f"planted faults stay in the band at {tests} bands: {held}"
        grown = [(small[1], small[2], large[2]) for small, large in self.growth
                 if bands.grows(at[(id(small[0]), *small[1:])], at[(id(large[0]), *large[1:])])]
        assert grown == [], f"errors growing with the width: {grown}"

    def _sized(self, bands_read: int) -> "Sizing":
        """The family's sizing: at least the bands it reads, no planted shift smaller than it sized for (its realised
        power is `held`'s)."""
        (sizing,) = {cmp.sizing for cmp, _, _ in self.bands.values()}
        assert bands_read <= sizing.tests, f"{bands_read} bands, sized for {sizing.tests}"
        sized = min([math.log(sizing.r), *(2 * abs(math.log(f)) for f in sizing.faults)])
        assert all(2 * abs(math.log(f)) >= sized * (1 - 1e-12) for _, _, _, f in self.faults.values()), sizing
        return sizing


@dataclass(frozen=True)
class Sizing:
    """A family's seeds (`bands.seeds`), for every fault it plants to fire together (power POWER^(1/F), F = tests
    (2 + len(faults)) bounding its plants): an exponent off by 1/2 at its smallest matched ratio r and each finite-RMS
    factor of ``faults``. ``sd``: the worst per-seed scatter of its rows' log mean squares (a pilot run's); ``tests``:
    its declared band count (the Bonferroni count its bands are read at); ``least``: seeds another check of the test
    needs. `Family.check` guards the count; ``sd`` sizes only (`held` checks the realised power)."""
    r: float
    sd: float
    tests: int
    faults: tuple = ()
    least: int = 0

    @property
    def seeds(self) -> int:
        planted = self.tests * (2 + len(self.faults))
        shift = min([math.log(self.r), *(2 * abs(math.log(f)) for f in self.faults)])
        return max(self.least, bands.seeds(shift, self.sd, self.tests, power=bands.POWER ** (1 / planted)))


def half_order(r: float) -> tuple[float, float]:
    """The factors of an exponent off by 1/2 either way at width ratio r."""
    return r ** 0.5, r ** -0.5


def dropout_case(seed: int):
    """The dropout MLP of the particle-noise tests under Adam: (limit arguments, inputs) with data drawn at ``seed``."""
    g = dropout_mlp(p=0.2)
    d = derive_for(g, ADAM)
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(4, 1, 8, generator=gen)
    return (g, d, parameterize(d, ADAM), ADAM, {"in": 8, "hidden": 16, "out": 4}, torch.zeros(4, 1, dtype=torch.long),
            torch.randint(0, 4, (4, 1), generator=gen), 2), {"x": x}


CONVERGED = 0.25          # each lower order's share of the leading one at the compared width


def series_at(series, r: float) -> torch.Tensor | None:
    total = None
    for e, t in series.terms.items():
        x = t.coef.double() * float(r) ** float(e)
        total = x if total is None else total + x
    return total


def norm_on_tape(graph, base, value, shape, *, virtual=1, weight=None, resolution=None):
    """Execute the norm primitive on supplied coordinate series, with the real tape and model helpers."""
    from functools import partial
    from types import SimpleNamespace
    from tensor_engine.primitives import of
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Layout, Node, Tape

    op = graph.ops[-1]
    layout = Layout(graph, base, virtual)
    model = SimpleNamespace(layout=layout, tape=Tape(layout, resolution=resolution), dtype=torch.float64,
                            ctx=SimpleNamespace(dtype=torch.float64), eps_moments={}, held=set(), _symmetry={},
                            at_init=True, _init_inputs={}, _degenerate={}, stated=[], hyper={})
    model.refuse = model.tape.refuse
    for method in ("init_input", "degenerate_at_init", "record_reach", "rests_on"):
        setattr(model, method, partial(getattr(LimitModel, method), model))
    model.act_axes = partial(LimitModel.act_axes, model)
    model.smooth = partial(LimitModel.smooth, model)
    axes = model.act_axes(op.output)
    x = Node.leaf(value, axes, shape, "x")
    gain = None if weight is None else Node(Series.of(weight), op.param.shape, tuple(weight.shape), "gain")
    model.param = lambda op, layer: gain
    out = of(op).limit(op, model, [x], 0, op.output.name)
    return x, out, gain, model.tape


def converged(series, r: float) -> bool:
    """Every kept lower order, and the unknown part (`Series.floor`), is at most `CONVERGED` of the leading term at
    ``r``; the unknown part's coefficient is assumed of the leading term's size (a convergence heuristic, not
    derived)."""
    if series.is_zero:
        return False
    lead = series.lead
    top = series.terms[lead].coef.double().pow(2).mean().sqrt().item()
    floor = [] if series.floor is None else [(series.floor.order, top)]
    return all(rms * float(r) ** float(e - lead) <= CONVERGED * top
               for e, rms in [(e, t.coef.double().pow(2).mean().sqrt().item()) for e, t in series.terms.items()
                              if e != lead] + floor)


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
    # (t, key) -> {"lim": {r: rms}, "fin": {r: rms}, "ok": ..., "squares": {r: (limit's, finite's)}}: "squares" holds
    # each seed's mean square
    rows: dict = field(default_factory=dict)
    stated: list = field(default_factory=list)
    refusals: list = field(default_factory=list)
    ratios: tuple = ()
    refused_in: dict = field(default_factory=dict)     # refusal -> the limit draws that gave it
    # (t, key) -> {r: (each draw's limit mean square, None where it refused; finite's)}: rows some draws refuse
    partial: dict = field(default_factory=dict)
    sizing: Sizing | None = None

    def compared(self, r: float, names=None, floor: float = 1e-3) -> list:
        """The keys of the converged tensors above ``floor`` at width ratio r."""
        return [key for key, row in self.rows.items() if (names is None or key[1][0] in names)
                and row["lim"].get(r, 0) > floor and row["ok"].get(r) and row["fin"].get(r) is not None]

    def deviation(self, key, r: float, tests: int) -> tuple[float, float]:
        """(log(fin / lim) of ``key``'s RMS at r, its band's half-width): half `bands.log_ratio` of the seeds' mean
        squares, Bonferroni over ``tests``."""
        lim, fin = self.rows[key]["squares"][r]
        estimate, half = bands.log_ratio(fin, lim, tests)
        return estimate / 2, half / 2

    def planted(self, key, r: float, factor: float) -> Comparison:
        """A copy whose finite RMS of ``key`` at r is ``factor`` times the measured: a planted fault."""
        row = self.rows[key]
        lim, fin = row["squares"][r]
        out = replace(self, rows=dict(self.rows))
        out.rows[key] = {**row, "fin": {**row["fin"], r: factor * row["fin"][r]},
                         "squares": {**row["squares"], r: (lim, [factor ** 2 * s for s in fin])}}
        return out


def limit_vs_finite(graph, optimizer, base: dict, tokens, targets, steps: int, *, ratios=(8, 32), inputs=None,
                    base_depth=None, other=None, lr: float = 0.02, virtual: int = 32, sample: int = 256,
                    seeds: Sizing, eps: float | None = None, derivation=None,
                    gradients: bool = False, gradient_row: tuple[int, tuple[str, int]] | None = None,
                    **limit_kwargs) -> Comparison:
    """Train ``graph`` under the engine's rules for ``optimizer`` in the limit (``seeds`` samples of ``virtual``
    particles per base unit) and at the widths ``ratios`` (``seeds.seeds`` each); ``other``: ratios of the
    other axes (depth, ...) in both. ``eps``: Adam's base damping in both (default none: with the engine's eps an
    exponent where eps dominates the gradient makes the limit asymptotic only beyond any width a finite run reaches).
    ``gradients``: also compare each tensor's loss gradient (rows named ``"grad <tensor>"``). A value or gradient some
    limit seed refuses (`Trace.refused`) is not compared but kept per draw in ``partial``; every seed's statements and
    refusals are kept. Finite traces
    are reduced to per-row mean squares one seed at a time. ``gradient_row=(step, (tensor, layer))`` takes precedence
    over ``gradients`` and compares only the specified gradient, omitting all value rows. Limit traces in this mode
    discard other recorded rows before the next seed."""
    d = derivation or derive_for(graph, optimizer, init_independent_of=("depth",))
    rules = parameterize(d, optimizer)
    sizing, seeds = seeds, seeds.seeds
    traces = []
    for seed in range(seeds):
        trace = LimitModel(graph, d, rules, optimizer, base, base_depth, other, base_lr=lr, virtual=virtual,
                           sample=sample, seed=seed, base_eps=eps, **limit_kwargs).train(tokens, targets, steps, inputs)
        if gradient_row is not None:
            step, key = gradient_row
            grads = [{key: row[key]} if t == step and key in row else {} for t, row in enumerate(trace.grads)]
            trace = replace(trace, grads=grads, values=[], masks=[], updates=[], fluctuations={},
                            zdot_raw_moment_standard_errors={})
            gc.collect()  # release cyclic model and tape objects before the next run
        traces.append(trace)
    out = Comparison(stated=list(dict.fromkeys(s for tr in traces for s in tr.stated)),
                     refusals=list(dict.fromkeys(i for tr in traces for i in tr.refusals)), ratios=tuple(ratios),
                     refused_in={i: tuple(k for k, tr in enumerate(traces) if i in tr.refusals)
                                 for tr in traces for i in tr.refusals}, sizing=sizing)
    refused = {(what, t, key) for tr in traces for what, t, key in tr.refused}      # undetermined: not compared
    for r in ratios:
        finite_squares = {}
        for seed in range(seeds):
            fin = finite.finite_trace(graph, d, rules, optimizer, base, {"width": float(r), **(other or {})}, tokens,
                                      targets, steps, base_depth=base_depth, base_lr=lr, base_eps=eps, seed=seed,
                                      inputs=inputs)
            if seed == 0:
                row_sources = (("value", steps + 1 if gradient_row is None else 0, traces[0].values),
                               ("grad", steps if gradients or gradient_row is not None else 0, traces[0].grads))
                finite_squares = {(what, t, key): [] for what, count, limit_rows in row_sources for t in range(count)
                                  for key in fin[what + "s"][t]
                                  if key in limit_rows[t]}
            for (what, t, key), squares in finite_squares.items():
                squares.append(visible_rms(fin[what + "s"][t][key])[0] ** 2)
            del fin
        for (what, t, key), measured in finite_squares.items():
            series = [getattr(tr, what + "s")[t][key] for tr in traces]
            row_key = key if what == "value" else (f"grad {key[0]}", key[1])
            masks = [tr.masks[t].get(key) for tr in traces] if what == "value" else [None] * seeds
            lims = [None if (what, t, key) in tr.refused else 0.0 if s.is_zero
                    else visible_rms(series_at(s, r), m)[0] ** 2 for s, m, tr in zip(series, masks, traces)]
            if (what, t, key) in refused:
                out.partial.setdefault((t, row_key), {})[r] = (lims, measured)
                continue
            row = out.rows.setdefault((t, row_key), {"lim": {}, "fin": {}, "ok": {}})
            squares = (lims, measured)
            row.setdefault("squares", {})[r] = squares
            row["lim"][r], row["fin"][r] = (math.sqrt(statistics.fmean(v)) for v in squares)
            row["ok"][r] = all(converged(s, r) for s in series if not s.is_zero) and any(not s.is_zero for s in series)
    return out


# ----- Muon's executed limit spectrum ---------------------------------------------------------------------------------

DELTA, LO, HI = (float(NEWTON_SCHULZ_BAND.value(k)) for k in ("delta", "lo", "hi"))  # s >= DELTA maps into [LO, HI]


def linear_cubic() -> float:
    """c in p_K(s) = a^K s (1 + c s^2 + O(s^4)): composing a s + b s^3 K times gives b a^(K-1) (a^(2K) - 1) / (a^2 - 1)
    for the cubic coefficient."""
    a, b, _ = NEWTON_SCHULZ
    return b / a * (GAIN ** 2 - 1) / (a * a - 1)


def linear_quintic() -> float:
    """e in p_K(s) = a^K s (1 + c s^2 + e s^4 + O(s^6)): the s^5 coefficient over a^K of the K-fold composition of
    a s + b s^3 + c' s^5, by its series recurrence (s^3: B' = a B + b A^3; s^5: C' = a C + 3 b A^2 B + c' A^5): exact
    algebra on the shipped polynomial, test-side like `linear_cubic` (no claim states it)."""
    a, b, c = NEWTON_SCHULZ
    A, B, C = 1.0, 0.0, 0.0
    for _ in range(NEWTON_SCHULZ_STEPS):
        A, B, C = a * A, a * B + b * A ** 3, a * C + 3 * b * A * A * B + c * A ** 5
    return C / A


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


def dense_spectra(g: torch.Tensor, out: torch.Tensor):
    """`span_spectra` for a stored matrix and its dense `orthogonalise` (SVD roundoff: eps relative)."""
    u, s, vh = torch.linalg.svd(g.double())
    r = int((s > s[0] * max(g.shape) * torch.finfo(s.dtype).eps).sum())
    return s[:r] / s[:r].norm(), torch.diagonal(u[:, :r].T @ out.double() @ vh[:r].T)


@dataclass
class MuonCall:
    """One Newton-Schulz call of the limit at update ``step``: the gradient's normalised singular values and the update
    on their directions, the core's size (the live history's outer-product terms) and its matrix: "grown" (both fans
    grow), "member" (a growing group's member block with fixed rows, `per_member`), "explicit" (one growing side) or
    "dense" (no growing side: a fixed block's `orthogonalise`)."""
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
        return (self.update >= LO) & (self.update <= HI)


def participation(g: torch.Tensor) -> float:
    """(sum s^2)^2 / sum s^4 over g's singular values: r for r equal values, about 1 for one dominant one."""
    s2 = torch.linalg.svdvals(g.double()).pow(2)
    return (s2.sum() ** 2 / s2.pow(2).sum()).item()


def log_slope(low: list[float], high: list[float], ratios: tuple[float, float]) -> float:
    """The exponent in r between two width ratios of the geometric means of ``low`` and ``high``."""
    mean = [sum(map(math.log, xs)) / len(xs) for xs in (low, high)]
    return (mean[1] - mean[0]) / math.log(ratios[1] / ratios[0])


@dataclass
class MuonRecord:
    """The limit's Newton-Schulz calls, the Muon updates that produced a change without one (`skipped`: (kind,
    step), e.g. the damped series), which the spectrum check cannot read, and the finite runs' `participation` of
    each matrix Newton-Schulz orthogonalises (`finite`: (width ratio, parameter, step) -> values over seeds, layers
    and stack members)."""
    calls: list[MuonCall] = field(default_factory=list)
    skipped: list[tuple[str, int]] = field(default_factory=list)
    finite: dict[tuple[float, str, int], list[float]] = field(default_factory=dict)


def record_muon(monkeypatch) -> MuonRecord:
    """Record every Muon update of `LimitModel` (`tp.limits.Orthogonal`) and its Newton-Schulz calls
    (`tp.updates.newton_schulz_core`, and `newton_schulz.orthogonalise` inside the rule), and the finite runs'
    (`tp.finite.finite_trace`, width ratios only) `orthogonalise` inputs per `EngineOptimizer` matrix step."""
    record = MuonRecord()
    state = {"step": 0, "kind": None, "ratio": None, "matrix": None}
    core, dense = updates.newton_schulz_core, newton_schulz.orthogonalise
    limit_step, rule = LimitModel.step, limits.Orthogonal
    trace, direction = finite.finite_trace, EngineOptimizer._direction

    def spied_core(k, a, b, eps=0.0):
        out = core(k, a, b, eps)
        record.calls.append(MuonCall(state["step"], *span_spectra(k, out, a, b), k.shape[0], state["kind"]))
        return out

    def spied_dense(g, *args, **kwargs):
        out = dense(g, *args, **kwargs)
        if state["kind"] is not None:
            record.calls.append(MuonCall(state["step"], *dense_spectra(g, out), min(g.shape), "dense"))
        elif state["matrix"] is not None:
            record.finite.setdefault((state["ratio"], *state["matrix"]), []).append(participation(g))
        return out

    def spied_trace(graph, derivation, rules, optimizer, base, ratios, *args, **kwargs):
        if set(ratios) != {"width"}:
            raise ValueError(f"record_muon: finite ratios {ratios}; the participation check reads width only")
        state["ratio"] = float(ratios["width"])
        try:
            return trace(graph, derivation, rules, optimizer, base, ratios, *args, **kwargs)
        finally:
            state["ratio"] = None

    def spied_direction(self, group, st, g, weight):
        if state["ratio"] is None:
            raise RuntimeError("record_muon: an EngineOptimizer step outside `finite.finite_trace`")
        state["matrix"] = (group["name"].rsplit("__", 1)[0], st["t"])
        try:
            return direction(self, group, st, g, weight)
        finally:
            state["matrix"] = None

    def spied_step(self, t):
        state["step"] = t
        return limit_step(self, t)

    def within(kind, method, changed):
        def spied(*args):
            outer, before = state["kind"], len(record.calls)
            state["kind"] = kind
            try:
                out = method(*args)
            finally:
                state["kind"] = outer
            if outer is None and changed(out) and len(record.calls) == before:
                record.skipped.append((kind, state["step"]))
            return out
        return spied
    monkeypatch.setattr(updates, "newton_schulz_core", spied_core)
    monkeypatch.setattr(newton_schulz, "orthogonalise", spied_dense)
    monkeypatch.setattr(LimitModel, "step", spied_step)
    monkeypatch.setattr(finite, "finite_trace", spied_trace)
    monkeypatch.setattr(EngineOptimizer, "_direction", spied_direction)
    monkeypatch.setattr(rule, "grown_step", within("grown", rule.grown_step, bool))
    monkeypatch.setattr(rule, "per_member", staticmethod(within("member", rule.per_member, bool)))
    monkeypatch.setattr(rule, "explicit_step", within("explicit", rule.explicit_step, lambda u: not u.is_zero))
    return record


def assert_muon_spectra(record: MuonRecord, steps: int) -> dict[int, set[str]]:
    """Every limit Muon update went through Newton-Schulz at every step, lifts each normalised gradient value >= DELTA
    into the polar band (claims.newton_schulz_band) and maps every value to at most a^K times itself. Neither says the
    values are comparable (`flat_failures` does). Returns, per step, the kinds of matrix with a value below a^-K, where
    the per-direction polar premise (`newton_schulz.orthogonal_saturated_branch`) fails."""
    assert record.skipped == []
    calls = record.calls
    assert {c.step for c in calls} == set(range(1, steps + 1))
    for c in calls:
        roundoff = math.sqrt(c.terms * torch.finfo(c.update.dtype).eps) * float(c.update.abs().max())
        assert bool(c.lifted[c.gradient >= DELTA].all()), c
        assert bool((c.update <= GAIN * c.gradient + roundoff).all()), c
    return {t: {c.kind for c in calls if c.step == t and not c.polar} for t in range(1, steps + 1)}


def polar_edge() -> float:
    """s_lo: the normalised value where the Newton-Schulz map's rising branch reaches the polar band's LO; a spectrum is
    polar (`spectrum_status`) iff its smallest value is at least s_lo (the map stays in the band above it)."""
    return optimize.brentq(lambda s: float(newton_schulz_polynomial(np.array([s]))[0]) - LO, 0.0, DELTA)


LAW_KINDS = frozenset({"dense"})   # a fixed block's spectrum is random in the limit itself: no value to place


def limit_polar(record: MuonRecord, pilot: dict) -> dict[int, set[str]]:
    """Per step, the kinds whose smallest normalised gradient value lies below `polar_edge` in the limit; every other
    kind (`LAW_KINDS` aside) lies above it. Each limit draw's smallest value over the kind's calls estimates it (biased
    low: an "above" verdict is conservative); the draws' log-mean band (`bands.mean`, Bonferroni over the pairs) must
    lie wholly on one side of the edge. ``pilot``: {(step, kind): (|log-mean - edge|, log sd)} the draws were sized
    from (`polar_seeds`); a realised sd beyond its pilot's (a chi^2 test) fails."""
    draws = []
    for i, c in enumerate(record.calls):
        if i == 0 or c.step < record.calls[i - 1].step:
            draws.append([])
        draws[-1].append(c)
    pairs = sorted({(c.step, c.kind) for c in record.calls if c.kind not in LAW_KINDS})
    assert set(pilot) == set(pairs), (sorted(pilot), pairs)
    edge, out, unplaced = math.log(polar_edge()), {t: set() for t, _ in pairs}, []
    for t, kind in pairs:
        logs = [math.log(min(float(c.gradient.min()) for c in draw if (c.step, c.kind) == (t, kind))) for draw in draws]
        centre, half = statistics.fmean(logs), bands.mean(logs, len(pairs))
        assert statistics.variance(logs) <= pilot[t, kind][1] ** 2 * bands.variance_ratio(len(logs), len(pairs))[1], \
            (t, kind, statistics.stdev(logs), pilot[t, kind])
        if centre + half < edge:
            out[t].add(kind)
        elif centre - half <= edge:
            unplaced.append((t, kind, round(centre - edge, 2), round(half, 2)))
    assert unplaced == [], f"the draws do not place these against the polar edge: {unplaced}"
    return out


def polar_seeds(pilot: dict) -> int:
    """The limit draws `limit_polar` needs to place every pair of ``pilot`` together (`bands.seeds`, one sample)."""
    return max(bands.seeds(margin, sd, len(pilot), power=bands.POWER ** (1 / len(pilot)), sides=1)
               for margin, sd in pilot.values())


def flat_failures(record: MuonRecord, graph, optimizer) -> dict[tuple[str, int], tuple[float, Fraction]]:
    """`FLAT_SPECTRUM` on the finite runs: the counted rank r = min(R, fan_in, fan_out) has r comparable singular
    values, so the `participation` of the matrix Newton-Schulz orthogonalises grows like r. Per (parameter, step):
    the log-slope of its geometric mean between the two width ratios against r's width exponent. Those exponents are
    integers here (asserted), so a slope within 1/2 reads r's exponent (calibrated on flat Gaussian nulls at the
    operating shapes: `test_participation_slope_reads_the_flat_null`). Returns {(parameter, step): (slope, r's
    exponent)} where it reads another one; each such parameter's transform states FLAT_SPECTRUM (asserted)."""
    ratios = tuple(sorted({r for r, _, _ in record.finite}))
    assert len(ratios) == 2, ratios
    geometry, out = param_geometry(graph), {}
    assert {key[1] for key in record.finite} == {n for n, p in graph.params.items() if p.is_matrix and p.trainable}
    for name, step in sorted({key[1:] for key in record.finite}):
        transform = optimizer.transform_for(graph.params[name], geometry[name])
        assert isinstance(transform, Orthogonal), (name, transform)     # the counted rank is Orthogonal's
        counted = transform.counted(geometry[name].read_fan_in, geometry[name].fan_out).get("width")
        assert counted.denominator == 1, (name, counted)
        slope = log_slope(record.finite[(ratios[0], name, step)], record.finite[(ratios[1], name, step)], ratios)
        if abs(slope - counted) >= 0.5:
            assert FLAT_SPECTRUM in transform.assumes, name
            out[(name, step)] = (round(slope, 2), counted)
    return out


def growing_rank(graph, optimizer) -> dict[str, Fraction]:
    """{matrix: width exponent} of each trained matrix whose transform's flat update counts a rank min(R, fan_in,
    fan_out) growing with the width, read off the transforms (``structure``, ``cap``), not the derivation."""
    geometry, out = param_geometry(graph), {}
    for name, p in graph.params.items():
        if p.trainable and p.is_matrix:
            g = geometry[name]
            transform = optimizer.transform_for(p, g)
            if transform.structure == Structure.FLAT:
                grows = counted_rank(transform.cap, g.read_fan_in, g.fan_out).get("width")
                if grows != 0:
                    out[name] = grows
    return out


def assert_engine_polar(derivation):
    """Every trained matrix's rule states the polar branch the limit runs at step 1."""
    matrices = [name for name, r in derivation.params.items() if r.param.is_matrix and r.param.trainable]
    assert matrices and all(orthogonal_saturated_branch() in derivation.param_stated[name] for name in matrices)
