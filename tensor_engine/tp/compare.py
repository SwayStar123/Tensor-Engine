"""The engine's width exponents against the Tensor Programs limit.

Each row is one claim at one step: a tensor's forward (step 0, against the init-time forward `onset.init_forward`),
change (`Derivation.delta`) or gradient (`Derivation.grad`), a parameter's update (`ParamResult.mu`), noise and copy
deviations; the limit gives the leading order of its width series. Kinds (`Row.kind`):

* agree: the limit's order is the engine's.
* real: a disagreement (TP LARGER / TP smaller / exactly zero), or the run saturating ("LIMIT SATURATES").
* onset: TP smaller where the engine's own per-step orders (`onset.orders`) predict it at that step.
* unresolved: replica seeds disagree on the order, or the particle-noise diagnostic flags an uncalibrated call.
* convention: a row that is no claim (a graph input, a stream start's noise or copy deviation): kept for audit.
* open, neither confirmed nor refuted (`OPEN_KINDS`): nondegeneracy (a stated training-built mean the run's sums did
  not tell from zero, `_nondegeneracy`), bound (an init forward below an upper bound where `onset.init_forward` refuses,
  `_bound_rows`: a too-small init there shows only in later rows), crossover (a row recorded past a crossover the run
  did not hold, `_past_crossovers`), refused (a row reading what the limit could not determine, `_refused`).

Passes in order: `verdicts`, conventions, `_first_steps`, `_bound_rows`, `_past_crossovers`, `_nondegeneracy`,
`_refused`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

import numpy

from .. import certified, core
from ..assumptions import EXACT_CANCELLATION, Structure
from ..crossover import FLOORED_DIVISOR
from ..calculus import counted_rank
from ..copies import deviation_dependencies, flows, stream_updates
from ..errors import LimitRefusal
from ..exponents import mono_max
from ..onset import (TRAINED_ALIGNMENT, Orders, common_parts, forward_sweep, init_forward, orders, zero_at_init,
                     zero_init_params)
from ..solve import DerivationError
from . import BASE_EPS, MOVED_TOL
from .nulltest import PARTICLE_UNCALIBRATED, particle_dominated, particle_t, particle_threshold
from .program import ROUNDING_READ_AS_ZERO, LimitModel, Trace, to_scalar
from .series import UNDETERMINED, Series


ZERO_TOL = 1e-9     # a change or deviation up to this share of its tensor may be conditioning rounding: undecided
UNRESOLVED = (f"above float64 forward rounding ({MOVED_TOL:g} of the tensor) but within {ZERO_TOL:g} of it: not told from "
              "the rounding of the Gaussian conditioning")
FEWER = 4           # the robust rerun's smaller seeds divide `virtual` and `sample` by this
FEWER_SEEDS = 2     # 1 / FEWER-count seeds per full-count one: that side carries most of the variance, at half the cost


@dataclass
class Row:
    quantity: str          # forward / delta / grad / update
    name: str              # tensor or parameter
    step: int              # forward: 0; delta: update t (1-based); grad: step t (0-based); update: t (1-based)
    engine: Fraction | None
    tp: Fraction | None
    coef: float
    verdict: str = ""
    note: str = ""         # a stated reading of an "agree" (`init_gradient_shifts`, `UNPHYSICAL`), an untested noise row
    floor: float | None = None   # the weakest mean (in per-term standard deviations) its sums tell from zero (`nulltest`)
    t: float | None = None       # its particle-noise statistic (`nulltest.particle_t`), where `particle_noise` ran it
    tested: int | None = None    # the particle-noise summary row: the rows its t test ran on (`particle_noise`)
    family: int | None = None    # the particle-noise summary row: its Bonferroni family (rows larger than the engine's)
    kind: str = "agree"     # agree, real, noise, unresolved, onset, or an open kind (`OPEN_KINDS`, module docstring)

    def __str__(self) -> str:
        e = "-" if self.engine is None else str(self.engine)
        t = "0" if self.tp is None else str(self.tp)
        note = f"  [{self.note}]" if self.note else ""
        floor = "" if self.floor is None else f"  [sums resolve means above {self.floor:.2g} sd]"
        return (f"{self.quantity:7s} {self.name:14s} step {self.step}  engine r^{e:5s} TP r^{t:5s} ({self.coef:.3g})  "
                f"{self.verdict}{note}{floor}")


def width_exp(m) -> Fraction | None:
    return None if m is None else m.get("width")


UNPHYSICAL = 1e3        # an update coefficient beyond this is no step an Adam-like rule can take (`verdicts`)
UNREACHABLE = 1e6       # a width ratio beyond this is not reached by any run (an asymptotic regime beyond it is a note)


def lead_over_layers(series_by_layer: list[Series]) -> tuple[Fraction | None, float]:
    """Leading order over layers and the RMS coefficient (over layers) at that order."""
    leads = [s.lead for s in series_by_layer if s is not None and not s.is_zero]
    if not leads:
        return None, 0.0
    top = max(leads)
    sq = [s.terms[top].coef.double().pow(2).mean().item() for s in series_by_layer
          if s is not None and top in s.terms]
    return top, (sum(sq) / len(series_by_layer)) ** 0.5


def by_tensor(d: dict) -> dict[str, list]:
    out: dict[str, list] = {}
    for (name, layer), v in sorted(d.items(), key=lambda kv: kv[0][1]):
        out.setdefault(name, []).append(v)
    return out


def rounding(coefficient: float, reference: float) -> str | None:
    """How a coefficient reads beside its tensor's ``reference``: "zero" within float64 forward rounding (`MOVED_TOL`:
    an exactly unchanged value recomputed), `UNRESOLVED` up to `ZERO_TOL` (neither a decided zero nor a decided order),
    None above."""
    if coefficient <= MOVED_TOL * reference:
        return "zero"
    return UNRESOLVED if coefficient <= ZERO_TOL * reference else None


def lead_past_rounding(series_by_layer: list[Series], reference: float, trace: Trace,
                       where: str) -> tuple[Fraction | None, float, str | None]:
    """`lead_over_layers` with the orders that are `rounding` "zero" beside ``reference`` passed over (an exact
    cancellation's residue hides no lower order), and how the order found reads (`rounding`). A nonzero order passed
    over is a float read as zero: stated at ``where`` (`ROUNDING_READ_AS_ZERO`)."""
    orders = {e for s in series_by_layer for e, t in s.terms.items() if s.decided(e, t)}
    for e in sorted(orders, reverse=True):
        sq = [s.terms[e].coef.double().pow(2).mean().item() for s in series_by_layer if e in s.terms]
        c = (sum(sq) / len(series_by_layer)) ** 0.5
        small = rounding(c, reference)
        if small != "zero":
            return e, c, small
        if c and (where, ROUNDING_READ_AS_ZERO) not in trace.stated:
            trace.stated.append((where, ROUNDING_READ_AS_ZERO))
    return None, 0.0, None


def tp_orders(trace: Trace, steps: int) -> list[tuple[str, str, int, Fraction | None, float]]:
    """(quantity, name, step, leading exponent or None for zero, coefficient) for everything recorded; a change that
    `rounding` cannot tell from rounding keeps its order and is recorded as refused (`Trace.refused`, "delta")."""
    if not trace.values:        # saturated at step 0: no state recorded
        return []
    rows = []
    fluct = {}
    for key, (e, c) in trace.fluctuations.items():
        name = key.rsplit("@", 1)[0]
        if name not in fluct or e > fluct[name][0]:
            fluct[name] = (e, c)
    for name, layers in by_tensor(trace.values[0]).items():
        e, c = lead_over_layers(layers)
        if e is None and name in fluct:
            e, c = fluct[name]
            name_q = "forward*"          # from the init fluctuation (the LLN limit is exactly zero)
        else:
            name_q = "forward"
        rows.append((name_q, name, 0, e, c))
    for t in range(1, steps + 1):
        prev, cur = by_tensor(trace.values[t - 1]), by_tensor(trace.values[t])
        for name in cur:
            e, c, small = lead_past_rounding([b - a for a, b in zip(prev[name], cur[name])],
                                             lead_over_layers(cur[name])[1], trace, f"{name} (change {t})")
            if small is not None:
                for key in (key for key in trace.values[t] if key[0] == name):
                    trace.refused[("delta", t, key)] = trace.refused.get(("delta", t, key), frozenset()) | {small}
            rows.append(("delta", name, t, e, c))
    for t, grads in enumerate(trace.grads):
        recorded = by_tensor(grads)
        for name in by_tensor(trace.values[t]):
            layers = recorded.get(name, [])
            e, c = lead_over_layers(layers)
            rows.append(("grad", name, t, e, c))
    for t, sizes in enumerate(trace.updates, start=1):
        per_param: dict[str, list] = {}
        for key, v in sizes.items():
            per_param.setdefault(key.rsplit("__", 1)[0], []).append(v)
        for name, vs in per_param.items():
            live = [v for v in vs if v is not None]
            if not live:
                rows.append(("update", name, t, None, 0.0))
                continue
            top = max(e for e, _ in live)
            c = (sum(c * c for e, c in live if e == top) / len(vs)) ** 0.5
            rows.append(("update", name, t, top, c))
    return rows


def copy_deviation_rows(graph, trace: Trace, derivation, ahead, ratios: dict | None = None) -> list[Row]:
    """Compare each centered TP series once its producing dependencies reach their fixed points; a real row whose
    dependency's order rests on the training-built alignment (`Orders.rests_on_alignment`) cites `TRAINED_ALIGNMENT`."""
    if not trace.values:        # saturated at step 0: no state recorded
        return []
    rows = []
    last = len(trace.values) - 1
    copy_flows, residuals = flows(graph), stream_updates(graph)
    for (name, axis), order in derivation.deviation.items():
        claim = scalar_exp(order, ratios)
        matching = [flow for flow in copy_flows if flow.axis == axis and name in flow.tensors]
        if len(matching) != 1:
            raise ValueError(f"copy deviation {name}@{axis}: expected one copy flow, found {len(matching)}")
        flow = matching[0]
        dim = next((i for i, d in enumerate(graph.tensors[name].dims) if d.name == axis), None)
        if dim is None:
            raise ValueError(f"copy deviation {name}@{axis}: tensor has no such axis")
        coordinate = dim + 2        # series carry the batch and position coordinates before the tensor's own dims
        values, params = deviation_dependencies(graph, flow, name, residuals)
        changing_values = [tensor for tensor in values
                           if derivation.delta[tensor] is not None
                           and mono_max((derivation.forward[tensor], derivation.delta[tensor]))
                           != derivation.forward[tensor]]
        dependencies = sorted([
            *(("update", param) for param in params if derivation.params[param].mu is not None),
            *(("delta", tensor) for tensor in changing_values),
        ])
        first_steps = [(quantity, dependency, ahead.first(quantity, dependency))
                       for quantity, dependency in dependencies]
        missing = [(quantity, dependency) for quantity, dependency, step in first_steps if step is None]
        if missing:
            unavailable = ", ".join(f"{quantity} {dependency}" + (" (upper readings only)" if ahead.bounded_only(
                quantity, dependency) else "") for quantity, dependency in missing)
            rows.append(Row("deviation", f"{name}@{axis}", last, claim, None, 0.0, "unavailable",
                            f"fixed point unavailable: {unavailable} do not reach their steady orders at a fixed step; "
                            f"{_transient(ahead)}", kind="unresolved"))
            continue
        first = max((step for _, _, step in first_steps), default=1)
        aligned = any(ahead.rests_on_alignment(quantity, dependency) for quantity, dependency in dependencies)
        if first > last:
            rows.append(Row("deviation", f"{name}@{axis}", last, claim, None, 0.0, "unavailable",
                            f"dependencies reach their steady orders at step {first}, after trace step {last}; "
                            f"{_transient(ahead)}", kind="unresolved"))
            continue
        for step, step_values in enumerate(trace.values[first:], start=first):
            values = [value for (value_name, _), value in step_values.items() if value_name == name]
            series = [value - value.map(lambda x: x.mean(coordinate, keepdim=True)) for value in values]
            if not series:
                raise ValueError(f"copy deviation {name}@{axis}: tensor is absent from TP trace step {step}")
            actual, coefficient, small = lead_past_rounding(series, lead_over_layers(values)[1], trace,
                                                            f"{name}@{axis} (deviation {step})")
            verdict = "agree" if actual == claim else "TP LARGER" if claim is None or (
                actual is not None and actual > claim) else "TP smaller"
            row = Row("deviation", f"{name}@{axis}", step, claim, actual, coefficient, verdict,
                      _transient(ahead) if dependencies else "",     # reads the engine's transient orders
                      kind="agree" if verdict == "agree" else "real")
            if row.kind == "real" and aligned:
                _add_note(row, _alignment_note(ahead))
            if any(s.undetermined for s in series):
                row.verdict, row.kind = f"{OPEN}{row.verdict}", "refused"
                _add_note(row, f"reads: {name}@{axis} (deviation {step}): {UNDETERMINED}")
            elif small is not None:
                row.verdict, row.kind = f"{OPEN}{row.verdict}", "refused"
                _add_note(row, f"reads: {name}@{axis} (deviation {step}): {small}")
            rows.append(row)
    return rows


def noise_rows(noise: dict, steps: int) -> list:
    """(quantity, name, step, leading exponent, coefficient) of the fresh-mask noise series per tensor
    (`LimitModel.noise`), in the layout of `tp_orders`."""
    return [("noise", name, steps, *lead_over_layers(layers)) for name, layers in by_tensor(noise).items()]


def scalar_exp(value, ratios: dict | None = None) -> Fraction | None:
    return None if value is None else to_scalar(value, ratios or {}).exp


def engine_orders(d, ratios: dict | None = None) -> dict[tuple[str, str], Fraction | None]:
    out = {}
    for name, m in d.noise.items():
        if m is not None:
            out[("noise", name)] = scalar_exp(m, ratios)
    for name, m in d.forward.items():
        out[("forward", name)] = scalar_exp(m, ratios)
    for name, m in d.delta.items():
        out[("delta", name)] = scalar_exp(m, ratios)
    for name, m in d.grad.items():
        out[("grad", name)] = scalar_exp(m, ratios)
    for name, r in d.params.items():
        out[("update", name)] = scalar_exp(r.mu, ratios)
    return out


def rank_regime_mismatches(derivation, ratios: dict | None = None) -> dict[str, str]:
    """{parameter: why} for the trained parameters whose flat update's counted rank min(R, fan_in, fan_out) (the
    derivation's ``structures`` and ``update_ranks``) grows with the width; the limit's fixed batch has R <= t B P."""
    caps = dict(derivation.assumptions.update_ranks)
    out = {}
    for name, r in derivation.params.items():
        if r.mu is None or r.structure != Structure.FLAT:
            continue
        grows = scalar_exp(counted_rank(caps.get(name), r.geometry.read_fan_in, r.geometry.fan_out), ratios)
        if grows != 0:
            out[name] = f"counted rank r^{grows}; the limit's fixed batch keeps R <= t B P"
    return out


def replica_seed(seed: int, k: int) -> int:
    """The ``k``-th replica seed of a run at ``seed``: a 64-bit hash of the pair, so runs at different seeds share no
    replica (up to a hash collision)."""
    return int(numpy.random.SeedSequence([seed, k]).generate_state(1, numpy.uint64)[0])


@dataclass
class ParticleNoise:
    """`particle_noise`'s outcome. Its family, fixed before any replica runs, is the rows this run reads larger than
    the engine's order, where a particle error read as the leading term would make a mismatch (one that fakes an
    agreement, a residue at the engine's order over a smaller true term, is not tested)."""
    seeds: int
    family: int
    flagged: set = field(default_factory=set)       # keys the t test calls particle-error dominated
    t: dict = field(default_factory=dict)           # key -> its `particle_t`, for every row the t test ran on
    larger: dict = field(default_factory=dict)      # key -> the largest order a full-count replica leads it at
    untested: dict = field(default_factory=dict)    # family key -> why the t test skipped it (may be in `larger`)

    def summary(self) -> Row:
        fewer = FEWER_SEEDS * self.seeds
        unsupported = "; " + PARTICLE_UNCALIBRATED if self.t else ""
        threshold = particle_threshold(self.seeds, fewer, max(self.family, 1))
        return Row("limit", "particle noise", 0, None, None, 0.0, "agree",
                   f"{len(self.flagged)} of {len(self.t)} rows flagged as possible noise (family: the {self.family} rows larger "
                   f"than the engine's order; {self.seeds} full-count and {fewer} 1/{FEWER}-count seeds, called at "
                   f"t < -{threshold:.3g}); {len(self.larger)} unresolved; "
                   f"{len(self.untested.keys() - self.larger.keys())} otherwise untested "
                   f"(`nulltest.particle_threshold`){unsupported}",
                   tested=len(self.t), family=self.family)


def particle_noise(rows, run, seed: int, seeds: int, family: set) -> ParticleNoise:
    """Diagnostic flags for the ``family`` rows (keys of ``rows``, `tp_orders` of the run at ``seed``):
    ``run(s, fewer)`` the rows at seed s and 1 / ``fewer`` of the particles; replicas `replica_seed` (seed, 1 ..
    ``seeds``) at the full count and the next `FEWER_SEEDS` * ``seeds`` at 1 / `FEWER`. The t test reads the replicas
    only, so a family chosen on this run's rows does not bias it. A seed's coefficient at the row's order is 0 where
    its leading order is smaller, and the row is tested by `nulltest.particle_dominated` at ALPHA over the family. Any
    row a full-count replica leads at a larger order is unresolved (`larger`: the limit has one order per row, so in
    some seed a term at that order is particle error or was missed). A replica that lacks a family row (or refuses it:
    ``run`` leaves it out), or a fewer-particle one leading it higher (its coefficient at the row's order is unknown),
    leaves it untested.
    Flags have no established calibration and remain unresolved in `verdicts`."""
    runs = [{row[:3]: row[3:] for row in run(replica_seed(seed, k), 1 if k <= seeds else FEWER)}
            for k in range(1, (1 + FEWER_SEEDS) * seeds + 1)]
    full_runs, fewer_runs = runs[:seeds], runs[seeds:]
    ordered = [row for row in rows if row[3] is not None]
    if not family <= {row[:3] for row in ordered}:
        raise ValueError(f"particle_noise: family rows without an order: {family - {row[:3] for row in ordered}}")
    out = ParticleNoise(seeds, len(family))
    for quantity, name, step, e, _ in ordered:
        key = (quantity, name, step)
        higher = [other[key][0] for other in full_runs if key in other and other[key][0] is not None
                  and other[key][0] > e]
        if higher:
            out.larger[key] = max(higher)
        if key not in family:
            continue
        if any(key not in other for other in runs):
            out.untested[key] = "a replica lacks the row or refuses it"
        elif any(other[key][0] is not None and other[key][0] > e for other in fewer_runs):
            out.untested[key] = "a fewer-particle replica leads at a larger order"
        elif not higher:
            full, fewer = ([c2 if e2 == e else 0.0 for e2, c2 in (other[key] for other in part)]
                           for part in (full_runs, fewer_runs))
            out.t[key] = particle_t(full, fewer, FEWER)
            if particle_dominated(full, fewer, FEWER, out.family):
                out.flagged.add(key)
    return out


def verdicts(rows, engine: dict, noise: ParticleNoise | None = None, shifts: dict | None = None) -> list[Row]:
    """Each row's verdict against the engine's order. A row ``noise`` flags (`particle_noise`) keeps its verdict behind
    an "unresolved" prefix: its diagnostic has no established calibration or remainder bound. A row it finds
    unresolved is judged at the larger order a full-count replica leads it at: "TP LARGER" where that order exceeds
    the engine's, "unresolved" otherwise; one it leaves untested says why."""
    out = []
    for quantity, name, step, e, c in rows:
        key = (quantity.rstrip("*"), name)
        if key not in engine:
            continue
        claim = engine[key]
        if claim is None and e is None:
            continue
        row = Row(quantity, name, step, claim, e, c)
        tag = (quantity, name, step)
        if noise is not None:
            row.t = noise.t.get(tag)
        seen = noise.larger.get(tag) if noise is not None else None
        disagree = f"seeds disagree on the order (r^{e} here, r^{seen} at a full-count replica)"
        if seen is not None and (claim is None or seen >= claim):
            row.kind = "real" if claim is None or seen > claim else "unresolved"
            row.verdict = ("TP LARGER" if row.kind == "real" else "unresolved") + ": " + disagree
            if tag in noise.untested:
                _add_note(row, f"particle-noise test: untested, {noise.untested[tag]}")
            out.append(row)
            continue
        if seen is not None:        # every seed below the engine's order: judged at the largest
            e = row.tp = seen
            _add_note(row, disagree)
        row.kind = "real"
        if claim is None:
            row.verdict = "TP larger (engine: exactly zero)"
        elif e is None:
            row.verdict = "TP smaller (exactly zero)"
        elif e == claim:
            row.verdict, row.kind = "agree", "agree"
        elif e > claim:
            row.verdict = "TP LARGER"
        elif shifts and e == claim + shifts.get(key, 0) and shifts.get(key, 0) != 0:
            row.verdict, row.kind = "agree", "agree"
            _add_note(row, "at the init-scale gradient: an update linear in the gradient; the training scale "
                      "(`Assumptions.gradient_scale`) needs alignment")
        else:
            row.verdict = "TP smaller"
            if quantity == "update" and c > UNPHYSICAL and e < 0:
                # a normalised step is O(lr) at any reachable width: a coefficient this large means the damping-dominated
                # expansion (g / eps, `adam_direction`) is asymptotic, valid only once r^e c has fallen below the step bound
                terms = [(Fraction(c), 1 / Fraction(-e))]
                crossover = certified.product(terms)     # reported; decided exactly:
                if core.sign_of_product([*terms, (Fraction(UNREACHABLE), Fraction(-1))]) > 0:
                    row.verdict, row.kind = "agree", "agree"
                    _add_note(row, f"up to r ~ {crossover:.0e}: the engine's damping exceeds this (smaller, "
                              "init-scale) gradient only beyond it (`Assumptions.gradient_scale`)")
                else:
                    row.verdict += f"; eps-dominated expansion, valid only for r > {crossover:.0e}"
        if noise is not None and tag in noise.flagged:
            row.verdict, row.kind = f"unresolved ({PARTICLE_UNCALIBRATED}): {row.verdict}", "unresolved"
        if noise is not None and tag in noise.untested:
            _add_note(row, f"particle-noise test: untested, {noise.untested[tag]}")
        out.append(row)
    return out


ALIGNMENT_NOTE = (f"{TRAINED_ALIGNMENT.name}: the fixed point's order rests on the training-built alignment, built "
                  "by a step not derived")


def _alignment_note(ahead) -> str:
    """`ALIGNMENT_NOTE`, with the refusal's reason where the orders read the alignment as refused
    (`Stated.refused_by`)."""
    stated = next((s for s in ahead.stated if s.name == TRAINED_ALIGNMENT.name), None)
    if stated is None:
        raise ValueError("a row rests on the trained alignment, but the orders do not state "
                         f"{TRAINED_ALIGNMENT.name!r}")
    return f"{ALIGNMENT_NOTE} ({'; '.join(stated.reasons)})" if stated.reasons else ALIGNMENT_NOTE


def _add_note(row: Row, note: str) -> None:
    row.note = f"{row.note}; {note}" if row.note else note


# row quantity -> (`onset.Orders` quantity, the row's step minus the 1-based step of `Orders`)
STEP_QUANTITIES = {"delta": ("delta", 0), "update": ("update", 0), "grad": ("tensor_grad", -1)}


def _transient(ahead) -> str:
    """What a row reading the engine's transient orders (`onset.orders`) rests on, but `TRAINED_ALIGNMENT` (cited on
    the rows resting on it, `_first_steps`)."""
    return "; ".join(s.name for s in ahead.stated if s.name != TRAINED_ALIGNMENT.name)


OPEN = "open (limit refused): "        # a refused row's verdict prefix (`_refused`)
OPEN_KINDS = ("nondegeneracy", "bound", "crossover", "refused")     # rows neither agreement nor a disagreement (module docstring)


def init_bounds(derivation) -> frozenset[str]:
    """The tensors whose init forward `Derivation.forward` reads at a finite upper bound, exponents having no additive
    zero: an exact zero (`Primitive.forward_zero`), the output of an op reading a zero-init parameter (`rules.forward`:
    at its grown size) and what is computed from them. A stream start (its input plus the blocks' outputs) only
    through a block output above its input: one at most its input does not set the start's max."""
    graph, forward = derivation.graph, derivation.forward
    zero, exact = zero_at_init(graph, zero_init_params(derivation))

    def rule(op, flags) -> bool:
        reads_zero = op.param is not None and op.param.name in zero
        return exact[op.output.name] or reads_zero or any(flags[t.name] for t in op.inputs)

    def combine(x: bool, previous: dict, start, ops) -> bool:
        stream = forward[start.inputs[0].name]
        return x or any(previous[r.output.name] and not forward[r.output.name].le(stream) for r in ops)
    return frozenset(name for name, flag in forward_sweep(graph, rule, lambda name: False, combine).items() if flag)


def _bound_rows(rows: list[Row], derivation, refused: str) -> list[Row]:
    """Kind "bound" (open, not agreement) for each init forward row smaller than `Derivation.forward` where that is an
    upper bound (`init_bounds`) and the init forward has no zeta limit (`onset.init_forward` refused: ``refused``):
    checked from above only; a too-small init there shows in the later delta, gradient and update rows."""
    bounds = init_bounds(derivation)
    for r in rows:
        smaller = r.verdict.startswith("TP smaller")
        if r.kind == "real" and r.quantity.startswith("forward") and r.name in bounds and smaller:
            r.kind = "bound"
            _add_note(r, f"checked from above only: the engine's forward here is an upper bound at init ({refused})")
    return rows


def _first_steps(rows: list[Row], ahead, ratios: dict | None = None, param_stated: dict | None = None) -> list[Row]:
    """Annotate the rows smaller than the engine's order with the engine's own prediction for that step
    (`onset.orders`, compared on the width exponent): "engine's order from step k" where the limit has the predicted
    order and the engine predicts its order from step k, else what the engine predicts at this step. An update the
    engine predicts exactly zero at every step against a nonzero steady order is onset only where its parameter states
    the cancellation (``param_stated``, `EXACT_CANCELLATION`). A row from onset's fixed point on whose order rests on
    the training-built alignment (`Orders.rests_on_alignment`) cites `TRAINED_ALIGNMENT` and stays real."""
    fixed = ahead.fixed_point()
    for r in rows:
        if r.kind != "real" or r.quantity not in STEP_QUANTITIES or not r.verdict.startswith("TP smaller"):
            continue
        quantity, shift = STEP_QUANTITIES[r.quantity]
        k = r.step - shift
        predicted = scalar_exp(ahead.at(quantity, r.name, k), ratios)
        first = ahead.first(quantity, r.name, lambda order: scalar_exp(order, ratios))
        if predicted != r.tp:
            order = "exactly zero" if predicted is None else f"r^{predicted}"
            r.verdict += f"; the engine predicts {order} at this step"
        elif first is None and predicted is None:
            if r.quantity == "update" and EXACT_CANCELLATION in (param_stated or {}).get(r.name, ()):
                r.verdict += f"; as the engine predicts (exactly zero at every step: {EXACT_CANCELLATION.name})"
                r.kind = "onset"
            else:
                r.verdict += "; the engine predicts exactly zero at every step, against its steady order"
        elif first is None:
            upper = ahead.bounded_only(quantity, r.name)
            at = "attained at no step shown: upper readings" if upper else "at no fixed step"
            r.verdict += f"; as the engine predicts at this step (its order {at})"
            r.kind = "onset"
        else:
            r.verdict += f"; engine's order from step {first + shift}"
            r.kind = "onset"
        _add_note(r, _transient(ahead))
        if (fixed is None or k >= fixed) and ahead.rests_on_alignment(quantity, r.name):
            _add_note(r, _alignment_note(ahead))
    return rows


def _summed(node: str) -> tuple[str, str]:
    """The `Orders` quantity and name of a tested node: ``t@layer`` a tensor, ``p__layer`` a parameter
    (`LimitModel._param_key`, also as ``p__layer.map`` through a parameter map)."""
    return ("tensor_grad", node.rsplit("@", 1)[0]) if "@" in node else ("grad", node.rsplit("__", 1)[0])


def _tested(floors: dict, step: int, tensors=(), params=()) -> dict:
    """The run's null tests at training state ``step`` of the sums of these tensors' or parameters' gradients (key:
    floor, `Resolution.floors`, nodes read by `_summed`): kind "tensor" only, a forward reduction ("forward") and an
    update applied to an input ("param", Delta W y) being other sums than the gradient's."""
    def named(node: str) -> bool:
        quantity, name = _summed(node)
        return name in (tensors if quantity == "tensor_grad" else params)
    return {key: f for key, f in floors.items() if key[0] == "tensor" and key[2] == step and named(key[1])}


def _floor(floors: dict, step: int, tensors=(), params=()) -> float | None:
    """The weakest mean the run's null tests at ``step`` resolve in these sums (`_tested`); None: none was tested."""
    return max(_tested(floors, step, tensors, params).values(), default=None)


def _nondegeneracy(rows: list[Row], derivation, optimizer, damping: bool, floors: dict, told: dict,
                   ratios: dict | None = None) -> list[Row]:
    """Kind "nondegeneracy" (open, not agreement) for each real row smaller than the engine's order where the engine's
    order rests on a training-built mean it states on its parameters (`onset.common_parts`): the engine's own orders
    with that mean zero give the limit's order, and the limit tested the sums reading the mean at the gradient's
    training state (a resolution floor there, not a parity zero) and told none of their entries from zero at the order
    the engine gives those sums (``told``, `Resolution.told`: a mean detected there is the engine's common part present
    in the limit, so the row is real). The run cannot tell such a mean from zero below its floor, so the row is
    neither confirmed nor refuted. Any floor qualifies: the mean's size is not derived, so no floor is known to lie
    below it."""
    parts = common_parts(derivation)
    own = orders(derivation, optimizer, damping)
    alternatives: dict[str, Orders] = {}

    def detected(key, k: int) -> bool:      # a mean told at (or above) the engine's order of the sum at step k
        sum_order = own.at(*_summed(key[1]), k)
        return key in told and (sum_order is None or told[key] >= scalar_exp(sum_order, ratios))
    for r in rows:
        if r.kind != "real" or r.quantity not in STEP_QUANTITIES or not r.verdict.startswith("TP smaller"):
            continue
        quantity, shift = STEP_QUANTITIES[r.quantity]
        k = r.step - shift              # the step whose gradient, at theta_(k-1), the row reads
        for part in parts:
            tested = _tested(floors, k - 1, part.tensors, part.params_summed)
            if not tested or any(detected(key, k) for key in tested):
                continue
            floor = max(tested.values())
            if part.stated not in alternatives:
                alternatives[part.stated] = orders(derivation, optimizer, damping, reading=part.without)
            alternative = alternatives[part.stated]
            if scalar_exp(alternative.at(quantity, r.name, k), ratios) == r.tp:
                r.kind = "nondegeneracy"
                below = ("cannot resolve any mean of its sums at this particle count" if floor == float("inf") else
                         f"does not tell its mean from zero below {floor:.2g} sd at this step")
                _add_note(r, f"open: rests on '{part.stated}'; the limit {below}")
                for s in alternative.stated[1:]:        # past `TRANSIENT_PROPAGATION`: what the mean-zero reading adds
                    if s.name != TRAINED_ALIGNMENT.name:
                        _add_note(r, s.line)
                break
    return rows


def _past_crossovers(rows: list[Row], derivation, held: set[str]) -> list[Row]:
    """Rows "real" whose exponent the derivation records as holding only below a crossover along width
    (`Derivation.crossovers`, `Crossover.holds`) become "crossover": the limit reads past it, where the derivation
    claims nothing (a gradient row records a floored divisor's only, an update row none, so a fault there stays real).
    A norm eps the run held at its moment's scale (``held``, `LimitModel.eps_moments`) is no such crossover: its rows
    are judged."""
    for r in rows:
        found = [c for c in derivation.crossovers.get((r.quantity.rstrip("*"), r.name), ())
                 if c.holds == "below" and c.axis == "width"
                 and not (c.claim == FLOORED_DIVISOR and c.tensor in held)]
        if r.kind == "real" and found:
            r.kind = "crossover"
            _add_note(r, "the limit reads past " + "; ".join(map(str, found)))
    return rows


def check_robust(robust, counts: dict | None = None) -> None:
    """Refuse a ``robust`` that is no count of replica seeds (0: no particle-noise test, or at least 2) and, with it,
    particle ``counts`` (virtual, sample) the 1 / `FEWER`-count replicas cannot divide."""
    if isinstance(robust, bool) or not isinstance(robust, int) or robust < 0 or robust == 1:
        raise ValueError(f"robust={robust!r}: a count of replica seeds, 0 (no particle-noise test) or at least 2")
    if robust and counts is not None and any(n % FEWER for n in counts.values()):
        raise ValueError(f"robust: the particle counts {counts} are not multiples of {FEWER}")


def limit_rows(graph, derivation, rules, optimizer, base, base_depth, ratios, *, tokens, targets, steps, inputs, noise,
               **limit_kwargs) -> tuple[LimitModel, Trace, list, dict]:
    """The mean-field limit, its trace, its `tp_orders` rows and the refusals each reads (`row_refusals`), with the
    fresh-mask `noise_rows` of a second, mask-drawing limit if ``noise`` (and the run did not saturate). That limit's
    refusals are the noise rows'; a saturated one gives no noise rows, a refusal of the run's that says so."""
    model = LimitModel(graph, derivation, rules, optimizer, base, base_depth, ratios,
                       **{**limit_kwargs, "training": False})
    trace = model.train(tokens, targets, steps, inputs)
    rows = tp_orders(trace, len(trace.values) - 1)
    noise_refused = {}
    if noise and trace.saturated is None:
        noisy = LimitModel(graph, derivation, rules, optimizer, base, base_depth, ratios,
                           **{**limit_kwargs, "training": True})
        noisy_trace = noisy.train(tokens, targets, steps, inputs)
        if noisy_trace.saturated is None:
            rows += noise_rows(noisy.noise(tokens, inputs, step=steps), steps)
            noise_refused = noisy.noise_refused
        else:
            noisy.refuse(f"no noise rows: LIMIT SATURATES: {noisy_trace.saturation}")
        trace.refusals.extend(f"mask-drawing limit: {why}" for why in noisy.refusals)
    return model, trace, rows, row_refusals(trace, noise_refused, steps)


def read_key(quantity: str, name: str, step: int) -> tuple:
    """A row's key in `row_refusals`: an init-fluctuation forward or a copy deviation reads its tensor's values."""
    if quantity == "deviation":
        return "forward", name.rsplit("@", 1)[0], step
    return ("forward" if quantity == "forward*" else quantity), name, step


def row_refusals(trace: Trace, noise: dict, steps: int) -> dict:
    """{`read_key`: the refusals the row reads (`Trace.refused`)}: a forward (or deviation) row its values
    at that step, a change those before and after it and its own, a gradient or update row its own, a noise row
    ``noise``'s (by (tensor, layer)), the saturation row its saturating input's; over the layers."""
    out: dict = {}

    def add(key, why):
        out[key] = out.get(key, frozenset()) | why
    for (what, t, key), why in trace.refused.items():
        if what == "value":
            for quantity, step in (("forward", t), ("delta", t), ("delta", t + 1)):
                add((quantity, key[0], step), why)
        else:
            add((what, key.rsplit("__", 1)[0] if what == "update" else key[0], t), why)
    for (name, _), why in noise.items():
        add(("noise", name, steps), why)
    if trace.saturation_refused:
        add(("limit", "saturation", trace.saturated), trace.saturation_refused)
    return out


def compare(graph, derivation, rules, optimizer, base: dict, tokens, targets, steps: int = 3, *,
            base_depth: dict | None = None, ratios: dict | None = None, robust: int = 0, noise: bool = False,
            inputs: dict | None = None, init_derivation=None, **limit_kwargs) -> list[Row]:
    """Train ``graph`` in the limit under the engine's ``rules`` and compare every order with the engine. The rows
    of values, changes, gradients and updates are those of the mean-field network (random ops such as dropout replaced
    by their mean: their fresh noise is not a change made by training); ``noise``: also train a second limit with
    the masks drawn (as real training) and compare the order of each tensor's fresh-mask noise after the last step
    with `Derivation.noise` (rows "noise"). Centered copy-deviation rows are included once the per-step engine orders
    reach their fixed point. ``init_derivation``: the derivation under ``gradient_scale="init"``
    (`rules.Assumptions`): the step-0 gradients are those at init, which the engine reports separately from the training
    scale its rules use (a normalisation after a mixer whose output is small at init amplifies the init gradient); the
    step-0 gradient rows are judged against it, every other row against ``derivation``. ``robust``: the full-count
    replica seeds of the particle-noise test (`particle_noise`, on the rows larger than the engine's order), 0 for
    none; diagnostic noise calls remain "unresolved" until their remainder and seed law are bounded."""
    check_robust(robust)
    mismatched = rank_regime_mismatches(derivation, ratios)
    if mismatched:
        raise LimitRefusal("rank regime mismatch: " + "; ".join(f"{name}: {why}"
                           for name, why in mismatched.items()))
    limit = (graph, derivation, rules, optimizer, base, base_depth, ratios)
    data = {"tokens": tokens, "targets": targets, "steps": steps, "inputs": inputs, "noise": noise}
    model, trace, rows, reads = limit_rows(*limit, **data, **limit_kwargs)
    at_init = [row for row in rows if init_derivation is not None and row[0] == "grad" and row[2] == 0]
    later = [row for row in rows if row not in at_init]
    ahead = orders(derivation, optimizer, damping=limit_kwargs.get("base_eps", BASE_EPS) is not None)
    engine = engine_orders(derivation, ratios)
    try:        # step-0 forward rows against the init-time forward (`onset.init_forward`), not the trained bound
        engine.update({("forward", name): scalar_exp(v, ratios) for name, v in init_forward(derivation).items()})
        refused = None
    except DerivationError as e:
        refused = f"`onset.init_forward`: {e}"
    init_engine = {} if init_derivation is None else {("grad", name): scalar_exp(m, ratios)
                                                      for name, m in init_derivation.grad.items()}
    shifts = init_gradient_shifts(graph, derivation, init_derivation, optimizer)
    is_convention = conventions(derivation)

    def judged(noise: ParticleNoise | None) -> tuple[list[Row], list[Row]]:
        return tuple(_conventions_marked(judged_rows, is_convention) for judged_rows in
                     (verdicts(later, engine, noise, shifts), verdicts(at_init, init_engine, noise)))
    flagged = None
    if robust:
        counts = {"virtual": model.layout.virtual, "sample": model.sample}
        check_robust(robust, counts)

        def run(seed: int, fewer: int) -> list:       # a replica's refusals leave its rows untested, nothing else
            sizes = {k: n // fewer for k, n in counts.items()}
            _, _, replica_rows, replica_reads = limit_rows(*limit, **data, **{**limit_kwargs, "seed": seed, **sizes})
            return [row for row in replica_rows if not replica_reads.get(read_key(*row[:3]))]
        family = {(r.quantity, r.name, r.step) for r in sum(judged(None), [])
                  if r.kind != "convention" and r.verdict.startswith(("TP LARGER", "TP larger"))}
        flagged = particle_noise(rows, run, limit_kwargs.get("seed", 0), robust, family)
    out, init_rows = judged(flagged)
    out += _conventions_marked([r for r in copy_deviation_rows(graph, trace, derivation, ahead, ratios)],
                               lambda r: r.verdict != "unavailable" and is_convention(r))
    if at_init:
        out += init_rows
        for r in out:     # a later step's gradient still at the init scale: the training scale needs alignment
            if (r.kind == "real" and r.quantity == "grad" and r.step > 0 and r.verdict.startswith("TP smaller")
                    and init_engine.get(("grad", r.name)) == r.tp):
                r.verdict, r.kind = "agree", "agree"
                _add_note(r, "at the init-scale gradient: the training scale (`Assumptions.gradient_scale`) needs "
                          "alignment")
    out = _first_steps(out, ahead, ratios, derivation.param_stated)
    if refused is not None:
        out = _bound_rows(out, derivation, refused)
    out = _past_crossovers(out, derivation, model.held)
    if trace.resolution is not None and trace.resolution.tested:
        out.append(Row("limit", "resolution", 0, None, None, 0.0, "agree", f"{trace.resolution} (`nulltest`)"))
        floors = trace.resolution.floors
        for r in out:       # the floor of the sums that built a tensor's gradient at that step
            r.floor = _floor(floors, r.step, tensors=(r.name,)) if r.quantity == "grad" else None
        out = _nondegeneracy(out, derivation, optimizer, limit_kwargs.get("base_eps", BASE_EPS) is not None, floors,
                             trace.resolution.told, ratios)
    if robust:
        out.append(flagged.summary())
    if trace.crossover is not None:
        out.append(Row("limit", "crossover", 0, None, None, 0.0, "agree",
                       f"the smallest reported regime crossover is beyond r ~ {trace.crossover:.0e}; the damped "
                       "(epsilon-dominated) Muon / Adam regimes remain retained (`updates.take_unreached`)"))
    out.append(Row("limit", "fill", 0, None, None, trace.fill, "agree",
                   f"Gaussian bases span up to {trace.fill:.2f} of a side's particles "
                   "(`GaussianMatrix.fill`)"))
    for matrix, records in trace.zdot_raw_moment_standard_errors.items():
        for record in records:
            if record.standard_errors is None:
                out.append(Row("Z-dot raw moment SEM", matrix, 0, None, None, float("nan"), "agree",
                               f"{record.direction} application {record.application}; unavailable because independent "
                               "coordinate samples are not identified"))
                continue
            flat = record.standard_errors.flatten()
            index = int(flat.argmax())
            column_count = record.standard_errors.shape[1]
            term = int(record.regression_terms[index // column_count])
            column = index % column_count
            out.append(Row("Z-dot raw moment SEM", matrix, 0, None, None, float(flat[index]), "agree",
                           f"{record.direction} application {record.application}, regression term {term}, "
                           f"output column {column}; pre-whitening cross-product mean only"))
    if trace.saturated is not None:      # the engine's rules take the run out of the limit's domain: a finding
        out.append(Row("limit", "saturation", trace.saturated, None, None, 0.0, "LIMIT SATURATES: " + trace.saturation,
                       kind="real"))
    return _refused(out, reads, trace.refusals)


def _refused(rows: list[Row], reads: dict, refusals: list[str]) -> list[Row]:
    """Kind "refused" (open) for each row reading what the limit could not determine (``reads``, `row_refusals`): no
    verdict; the others stand. One row per refusal states it."""
    for r in rows:
        why = reads.get(read_key(r.quantity, r.name, r.step))
        if why:
            r.verdict = r.verdict if r.verdict.startswith(OPEN) else f"{OPEN}{r.verdict}"
            r.kind = "refused"
            _add_note(r, "reads: " + "; ".join(sorted(why)))
    return rows + [Row("limit", "refusal", 0, None, None, 0.0, f"{OPEN}{why}", kind="refused")
                   for why in refusals]


def init_gradient_shifts(graph, derivation, init_derivation, optimizer) -> dict:
    """{("update", param) / ("delta", the param's output tensor): exponent shift} for the parameters whose update is linear
    in the gradient (SGD): the rules size the update for the *training-scale* gradient, and a gradient that is smaller at
    init (a CLT sum where training builds a coherent one, a normaliser amplifying it) makes the first updates smaller by
    exactly the gradient's ratio, until alignment builds the training scale (`Assumptions.gradient_scale`). The shift is
    the init-scale gradient's exponent minus the training-scale one."""
    if init_derivation is None:
        return {}
    from ..param_geometry import param_geometry
    from .limits import Linear
    geometry, out = param_geometry(graph), {}
    for name, p in graph.params.items():
        if name not in derivation.params or name not in init_derivation.params or derivation.params[name].mu is None:
            continue
        if not isinstance(optimizer.transform_for(p, geometry[name]).limit_rule(), Linear):
            continue
        shift = width_exp(init_derivation.params[name].grad) - width_exp(derivation.params[name].grad)
        if shift != 0:
            out[("update", name)] = shift
            for op in graph.ops:
                if op.param is p and sum(1 for o in graph.ops if o.output is op.output) == 1:
                    out[("delta", op.output.name)] = shift
    return out


def conventions(derivation):
    """The predicate of the rows that are engine conventions, not claims about values: graph inputs (their gradients
    are not used) and the noise or copy deviation of a stream's start (the engine's stands for the stream at a typical
    layer, the limit's is the first layer's)."""
    graph = derivation.graph

    def is_convention(row: Row) -> bool:
        name = row.name.rsplit("@", 1)[0] if row.quantity == "deviation" else row.name
        t = graph.tensors.get(name)
        if t is None:
            return False
        if t.producer is None:
            return True
        return row.quantity in ("noise", "deviation") and t.producer.stream_role == "start"
    return is_convention


def _conventions_marked(rows: list[Row], is_convention) -> list[Row]:
    """``rows`` with the conventions' kind "convention": kept for audit, neither agreement nor a disagreement."""
    for r in rows:
        if is_convention(r):
            r.kind = "convention"
    return rows
