"""The engine's width exponents against the Tensor Programs limit.

For every tensor the engine claims an init scale (`Derivation.forward`), a per-step change
(`Derivation.delta`) and a gradient scale (`Derivation.grad`); for every parameter an effective
update size (`ParamResult.mu`). The limit run gives, for each of these at each step, the leading
order of the width series (the largest exponent with a nonzero term) and its coefficient. Verdicts:

* agree:       TP's leading order is the engine's exponent (a finite nonzero limit after scaling);
* TP larger:   a nonzero term above the engine's exponent (the quantity blows up relative to it);
* TP smaller:  no term at or above the engine's exponent (it vanishes relative to it). The report adds the
               engine's own prediction for that step (`onset.orders`: an exact zero forced by structure, as a
               zero-init readout's first step, or a gradient still below its training scale): from which step
               the engine's order is reached, that it is reached at no fixed step, or the order it predicts
               when the limit's differs. An init forward below an exact zero or a zero-init parameter's grown size,
               which the engine reads at a finite size, is a convention (`init_bounds`, `conventions`);
* saturation:  the run leaves the domain of a bounded map (a sigmoid whose input grows with the width): the rows up to
               that step are reported, then one row "LIMIT SATURATES" with the op and the growth (the engine's rules
               take the network out of the regime the limit describes);
* noise:       a row read larger than the engine's order whose leading term the particle error is told to dominate
               at the run's particle count N (a residue of a zero that parity bookkeeping did not catch, or a term
               too small to resolve at this N), from ``robust`` independent replica seeds at N and `FEWER_SEEDS` times
               as many at N / `FEWER` (particles and coordinate sample; `particle_noise`, `nulltest`); the row keeps
               its verdict after the prefix; only with ``robust``;
* nondegeneracy: open, not agreement: TP smaller where the engine's order rests on a training-built mean it states
               (`onset.common_parts`) and the limit's sums there were tested against zero at that step: below the
               floor the run cannot tell the mean from zero (`_nondegeneracy`). Such a mean's size is not derived; it
               can be far below the copies' spread (a scalar gate read through a final norm);
* bound:       open, not agreement: an init forward smaller than the engine's computed from an exact zero or a
               zero-init parameter's grown size, which the engine's exponent only bounds (`_bound_rows`); a too-small
               init there shows in later delta, gradient and update rows;
* unresolved:  a full-count replica seed leads the row at a larger order than this run (seeds disagree on the order);
               that order is still judged against the engine's, so a "TP LARGER" it shows stays reported;
* crossover:   open, not agreement: a disagreeing row resting on a crossover the derived exponent holds only below
               that the run did not hold (a rank reading, an eps no limit rule holds at its moment's scale): the limit
               reads past it, the derivation claims nothing there.

A derivation whose rules read a gradient rank the limit does not realise is refused (`rank_regime_mismatches`).

Init values of moments whose LLN limit is exactly zero (logits, scores) are checked against their
r^-1/2 fluctuation (`Trace.fluctuations`), which is exact at init.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

import numpy

from ..assumptions import EXACT_CANCELLATION, NORM_EPS_DOMINANCE, Structure
from ..calculus import RANK_ONE_GRADIENT, counted_rank
from ..copies import deviation_dependencies, flows, stream_updates
from ..exponents import mono_max
from ..onset import Orders, common_parts, forward_sweep, orders, zero_at_init
from ..primitives import of
from ..solve import rests_on
from . import BASE_EPS
from .nulltest import particle_dominated, particle_t, particle_threshold
from .program import LimitModel, Trace, to_scalar
from .series import Series


ZERO_TOL = 1e-9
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
    kind: str = "agree"     # agree, real, noise, unresolved, onset, nondegeneracy, bound or crossover (module docstring)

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


def tp_orders(trace: Trace, steps: int) -> list[tuple[str, str, int, Fraction | None, float]]:
    """(quantity, name, step, leading exponent or None for zero, coefficient) for everything recorded."""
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
            e, c = lead_over_layers([b - a for a, b in zip(prev[name], cur[name])])
            _, ref = lead_over_layers(cur[name])
            if e is not None and c <= ZERO_TOL * ref:     # rounding error of an exactly unchanged value
                e, c = None, 0.0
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
    """Compare each centered TP series once its producing dependencies reach their fixed points."""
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
            unavailable = ", ".join(f"{quantity} {dependency}" for quantity, dependency in missing)
            rows.append(Row("deviation", f"{name}@{axis}", last, claim, None, 0.0, "unavailable",
                            f"fixed point unavailable: {unavailable} do not reach their steady orders at a fixed step; "
                            f"{_transient(ahead)}", kind="unresolved"))
            continue
        first = max((step for _, _, step in first_steps), default=1)
        if first > last:
            rows.append(Row("deviation", f"{name}@{axis}", last, claim, None, 0.0, "unavailable",
                            f"dependencies reach their steady orders at step {first}, after trace step {last}; "
                            f"{_transient(ahead)}", kind="unresolved"))
            continue
        for step, step_values in enumerate(trace.values[first:], start=first):
            series = []
            for (value_name, _), value in step_values.items():
                if value_name == name:
                    series.append(value - value.map(lambda x: x.mean(coordinate, keepdim=True)))
            if not series:
                raise ValueError(f"copy deviation {name}@{axis}: tensor is absent from TP trace step {step}")
            actual, coefficient = lead_over_layers(series)
            if coefficient <= ZERO_TOL:
                actual, coefficient = None, 0.0
            verdict = "agree" if actual == claim else "TP LARGER" if claim is None or (
                actual is not None and actual > claim) else "TP smaller"
            rows.append(Row("deviation", f"{name}@{axis}", step, claim, actual, coefficient, verdict,
                            _transient(ahead) if dependencies else "",     # reads the engine's transient orders
                            kind="agree" if verdict == "agree" else "real"))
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
            out[name] = f"counted rank r^{grows}, the limit's R <= t B P ({RANK_ONE_GRADIENT.name})"
    return out


def replica_seed(seed: int, k: int) -> int:
    """The ``k``-th replica seed of a run at ``seed``: a 64-bit hash of the pair, so runs at different seeds share no
    replica (up to a hash collision)."""
    return int(numpy.random.SeedSequence([seed, k]).generate_state(1, numpy.uint64)[0])


PARTICLE_DOMINATED = "particle error dominates the term at this particle count"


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
        threshold = particle_threshold(self.seeds, fewer, max(self.family, 1))
        return Row("limit", "particle noise", 0, None, None, 0.0, "agree",
                   f"{len(self.flagged)} of {len(self.t)} rows tested are noise (family: the {self.family} rows larger "
                   f"than the engine's order; {self.seeds} full-count and {fewer} 1/{FEWER}-count seeds, called at "
                   f"t < -{threshold:.3g}); {len(self.larger)} unresolved; "
                   f"{len(self.untested.keys() - self.larger.keys())} otherwise untested "
                   f"(`nulltest.particle_threshold`)",
                   tested=len(self.t), family=self.family)


def particle_noise(rows, run, seed: int, seeds: int, family: set) -> ParticleNoise:
    """The ``family`` rows (keys of ``rows``, `tp_orders` of the run at ``seed``) the particle error dominates:
    ``run(s, fewer)`` the rows at seed s and 1 / ``fewer`` of the particles; replicas `replica_seed` (seed, 1 ..
    ``seeds``) at the full count and the next `FEWER_SEEDS` * ``seeds`` at 1 / `FEWER`. The t test reads the replicas
    only, so a family chosen on this run's rows does not bias it. A seed's coefficient at the row's order is 0 where
    its leading order is smaller, and the row is tested by `nulltest.particle_dominated` at ALPHA over the family. Any
    row a full-count replica leads at a larger order is unresolved (`larger`: the limit has one order per row, so in
    some seed a term at that order is particle error or was missed). A replica that lacks a family row, or a
    fewer-particle one leading it higher (its coefficient at the row's order is unknown), leaves it untested."""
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
            out.untested[key] = "a replica lacks the row"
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
    a "noise" prefix: the mismatch it shows is told to be particle error at this particle count. A row it finds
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
        if noise is not None and tag in noise.larger:
            seen = noise.larger[tag]
            row.kind = "real" if claim is None or seen > claim else "unresolved"
            row.verdict = ("TP LARGER" if row.kind == "real" else "unresolved") + \
                f": seeds disagree on the order (r^{e} here, r^{seen} at a full-count replica)"
            if tag in noise.untested:
                _add_note(row, f"particle-noise test: untested, {noise.untested[tag]}")
            out.append(row)
            continue
        row.kind = "real"
        if claim is None:
            row.verdict = "TP larger (engine: no change)"
        elif e is None:
            row.verdict = "TP smaller (exactly zero)"
        elif e == claim:
            row.verdict, row.kind = "agree", "agree"
        elif e > claim:
            row.verdict = "TP LARGER"
        elif shifts and e == claim + shifts.get(key, 0) and shifts.get(key, 0) != 0:
            row.verdict, row.kind = "agree", "agree"
            row.note = ("at the init-scale gradient: an update linear in the gradient; the training scale "
                        "(`Assumptions.gradient_scale`) needs alignment")
        else:
            row.verdict = "TP smaller"
            if quantity == "update" and c > UNPHYSICAL and e < 0:
                # a normalised step is O(lr) at any reachable width: a coefficient this large means the damping-dominated
                # expansion (g / eps, `adam_direction`) is asymptotic, valid only once r^e c has fallen below the step bound
                crossover = c ** (1 / float(-e))
                if crossover > UNREACHABLE:
                    row.verdict, row.kind = "agree", "agree"
                    row.note = (f"up to r ~ {crossover:.0e}: the engine's damping exceeds this (smaller, init-scale) "
                                f"gradient only beyond it (`Assumptions.gradient_scale`)")
                else:
                    row.verdict += f"; eps-dominated expansion, valid only for r > {crossover:.0e}"
        if noise is not None and tag in noise.flagged:
            row.verdict, row.kind = f"noise ({PARTICLE_DOMINATED}): {row.verdict}", "noise"
        if noise is not None and tag in noise.untested:
            _add_note(row, f"particle-noise test: untested, {noise.untested[tag]}")
        out.append(row)
    return out


def _add_note(row: Row, note: str) -> None:
    row.note = f"{row.note}; {note}" if row.note else note


# row quantity -> (`onset.Orders` quantity, the row's step minus the 1-based step of `Orders`)
STEP_QUANTITIES = {"delta": ("delta", 0), "update": ("update", 0), "grad": ("tensor_grad", -1)}


def _transient(ahead) -> str:
    """What a row reading the engine's transient orders (`onset.orders`) rests on."""
    return "; ".join(s.name for s in ahead.stated)


OPEN_KINDS = ("nondegeneracy", "bound", "crossover")     # rows neither agreement nor a disagreement (module docstring)
EXACT, GROWN, DOWNSTREAM = "exact", "grown", "downstream"      # `init_bounds`' readings


def init_bounds(derivation) -> dict[str, str]:
    """{tensor: why} for the tensors whose init forward the engine reads at a finite upper bound, exponents having no
    additive zero: `EXACT`, exactly zero (`Primitive.forward_zero`, e.g. a `zero` op keeping its source's bound);
    `GROWN`, the output of an op reading a zero-init parameter at the size it grows to (`rules.forward`); `DOWNSTREAM`,
    computed from one of those. A stream start (its input plus the blocks' outputs) is bounded only through a block
    output above its input: one at most its input does not set the start's max."""
    graph, forward = derivation.graph, derivation.forward
    zero, exact = zero_at_init(graph, [p for p, s in derivation.scales.items() if s.sigma is None and s.mu is not None])

    def rule(op, flags) -> bool:
        reads_zero = op.param is not None and op.param.name in zero
        return exact[op.output.name] or reads_zero or any(flags[t.name] for t in op.inputs)

    def combine(x: bool, previous: dict, start, ops) -> bool:
        stream = forward[start.inputs[0].name]
        return x or any(previous[r.output.name] and not forward[r.output.name].le(stream) for r in ops)
    bounded = forward_sweep(graph, rule, lambda name: False, combine)
    owners = {op.output.name for op in graph.ops if op.param is not None and op.param.name in zero}
    return {name: EXACT if exact[name] else GROWN if name in owners else DOWNSTREAM
            for name, flag in bounded.items() if flag}


def _bound_rows(rows: list[Row], derivation) -> list[Row]:
    """Kind "bound" (open, not agreement) for each init forward row smaller than the engine's order downstream of an
    upper bound (`init_bounds`): checked from above only; a too-small init there shows in the later delta, gradient and
    update rows."""
    bounds = init_bounds(derivation)
    for r in rows:
        downstream = bounds.get(r.name) == DOWNSTREAM
        if r.kind == "real" and r.quantity.startswith("forward") and downstream and r.verdict.startswith("TP smaller"):
            r.kind = "bound"
            _add_note(r, "checked from above only: the engine's forward here is an upper bound at init (`init_bounds`)")
    return rows


def _first_steps(rows: list[Row], ahead, ratios: dict | None = None, param_stated: dict | None = None) -> list[Row]:
    """Annotate the rows smaller than the engine's order with the engine's own prediction for that step
    (`onset.orders`, compared on the width exponent): "engine's order from step k" where the limit has the predicted
    order and the engine predicts its order from step k, else what the engine predicts at this step. An update the
    engine predicts exactly zero at every step against a nonzero steady order is onset only where its parameter states
    the cancellation (``param_stated``, `EXACT_CANCELLATION`)."""
    for r in rows:
        if r.quantity not in STEP_QUANTITIES or not r.verdict.startswith("TP smaller"):
            continue
        quantity, shift = STEP_QUANTITIES[r.quantity]
        predicted = scalar_exp(ahead.at(quantity, r.name, r.step - shift), ratios)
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
            r.verdict += "; as the engine predicts at this step (its order at no fixed step)"
            r.kind = "onset"
        else:
            r.verdict += f"; engine's order from step {first + shift}"
            r.kind = "onset"
        _add_note(r, _transient(ahead))
    return rows


NODES = {"tensor": "@", "param": "__"}      # a null-tested node's kind -> its layer separator (`Resolution.resolved`)


def _floor(floors: dict, step: int, tensors=(), params=()) -> float | None:
    """The weakest mean the run's null tests at training state ``step`` resolve in the sums of these tensors' or
    parameters' gradients; None: none of them was tested there."""
    names = {"tensor": tensors, "param": params}
    return max((f for (kind, node, s), f in floors.items()
                if s == step and node.rsplit(NODES[kind], 1)[0] in names[kind]), default=None)


def _nondegeneracy(rows: list[Row], derivation, optimizer, damping: bool, floors: dict,
                   ratios: dict | None = None) -> list[Row]:
    """Kind "nondegeneracy" (open, not agreement) for each real row smaller than the engine's order where the engine's
    order rests on a training-built mean it states on its parameters (`onset.common_parts`): the engine's own orders
    with that mean zero give the limit's order, and the limit tested the sums reading the mean against zero at the
    gradient's training state (a resolution floor there, not a parity zero). The run cannot tell such a mean from zero
    below its floor, so the row is neither confirmed nor refuted."""
    parts = common_parts(derivation)
    alternatives: dict[str, Orders] = {}
    for r in rows:
        if r.kind != "real" or r.quantity not in STEP_QUANTITIES or not r.verdict.startswith("TP smaller"):
            continue
        quantity, shift = STEP_QUANTITIES[r.quantity]
        k = r.step - shift              # the step whose gradient, at theta_(k-1), the row reads
        for part in parts:
            floor = _floor(floors, k - 1, part.tensors, part.params_summed)
            if floor is None:
                continue
            if part.stated not in alternatives:
                alternatives[part.stated] = orders(derivation, optimizer, damping, reading=part.without)
            if scalar_exp(alternatives[part.stated].at(quantity, r.name, k), ratios) == r.tp:
                r.kind = "nondegeneracy"
                below = ("cannot resolve any mean of its sums at this particle count" if floor == float("inf") else
                         f"does not tell its mean from zero below {floor:.2g} sd at this step")
                _add_note(r, f"open: rests on '{part.stated}'; the limit {below}")
                break
    return rows


def _past_crossovers(rows: list[Row], derivation, held: set[str]) -> list[Row]:
    """Rows "real" that rest on a crossover along width the derived exponent holds only below (`Crossover.holds`,
    closed over every row quantity by `solve.rests_on`; a change also on its own parameter's update) become
    "crossover": the limit reads past it, where the derivation claims nothing. A norm eps the run held at its moment's
    scale (``held``, `LimitModel.eps_moments`) is no such crossover: its rows are judged."""
    own: dict[tuple[str, str], tuple] = {}
    for found in derivation.crossovers.values():
        for c in found:
            if c.holds == "below" and c.axis == "width" and not (c.claim == NORM_EPS_DOMINANCE.name
                                                                 and c.tensor in held):
                own[c.quantity, c.tensor] = tuple(dict.fromkeys(own.get((c.quantity, c.tensor), ()) + (c,)))
    reached = rests_on(derivation.graph, own, derivation.assumptions)
    producers = {t.name: t.producer for t in derivation.graph.tensors.values()}
    for r in rows:
        found = reached.get(("param" if r.quantity == "update" else r.quantity, r.name), ())
        if r.quantity == "delta" and (op := producers.get(r.name)) is not None and op.param is not None:
            found = tuple(dict.fromkeys(found + reached.get(("param", op.param.name), ())))
        if r.kind == "real" and found:
            r.kind = "crossover"
            _add_note(r, "the limit reads past " + "; ".join(map(str, found)))
    return rows


def limit_rows(graph, derivation, rules, optimizer, base, base_depth, ratios, *, tokens, targets, steps, inputs, noise,
               **limit_kwargs) -> tuple[LimitModel, Trace, list]:
    """The mean-field limit, its trace and its `tp_orders` rows, with the fresh-mask `noise_rows` of a second,
    mask-drawing limit if ``noise`` (and the run did not saturate)."""
    model = LimitModel(graph, derivation, rules, optimizer, base, base_depth, ratios,
                       **{**limit_kwargs, "training": False})
    trace = model.train(tokens, targets, steps, inputs)
    rows = tp_orders(trace, len(trace.values) - 1)
    if noise and trace.saturated is None:
        noisy = LimitModel(graph, derivation, rules, optimizer, base, base_depth, ratios,
                           **{**limit_kwargs, "training": True})
        noisy.train(tokens, targets, steps, inputs)
        rows += noise_rows(noisy.noise(tokens, inputs, step=steps), steps)
    return model, trace, rows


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
    none."""
    if isinstance(robust, bool) or not isinstance(robust, int) or robust < 0 or robust == 1:
        raise ValueError(f"robust={robust!r}: a count of replica seeds, 0 (no particle-noise test) or at least 2")
    mismatched = rank_regime_mismatches(derivation, ratios)
    if mismatched:
        raise NotImplementedError("rank regime mismatch: " + "; ".join(f"{name}: {why}"
                                                                      for name, why in mismatched.items()))
    limit = (graph, derivation, rules, optimizer, base, base_depth, ratios)
    data = {"tokens": tokens, "targets": targets, "steps": steps, "inputs": inputs, "noise": noise}
    model, trace, rows = limit_rows(*limit, **data, **limit_kwargs)
    at_init = [row for row in rows if init_derivation is not None and row[0] == "grad" and row[2] == 0]
    later = [row for row in rows if row not in at_init]
    ahead = orders(derivation, optimizer, damping=limit_kwargs.get("base_eps", BASE_EPS) is not None)
    engine = engine_orders(derivation, ratios)
    init_engine = {} if init_derivation is None else {("grad", name): scalar_exp(m, ratios)
                                                      for name, m in init_derivation.grad.items()}
    shifts = init_gradient_shifts(graph, derivation, init_derivation, optimizer)
    is_convention = conventions(derivation)

    def judged(noise: ParticleNoise | None) -> tuple[list[Row], list[Row]]:
        return tuple([r for r in judged_rows if not is_convention(r)] for judged_rows in
                     (verdicts(later, engine, noise, shifts), verdicts(at_init, init_engine, noise)))
    flagged = None
    if robust:
        counts = {"virtual": model.layout.virtual, "sample": model.sample}
        if any(n % FEWER for n in counts.values()):
            raise ValueError(f"robust: the particle counts {counts} are not multiples of {FEWER}")

        def run(seed: int, fewer: int) -> list:
            sizes = {k: n // fewer for k, n in counts.items()}
            return limit_rows(*limit, **data, **{**limit_kwargs, "seed": seed, **sizes})[2]
        family = {(r.quantity, r.name, r.step) for r in sum(judged(None), [])
                  if r.verdict.startswith(("TP LARGER", "TP larger"))}
        flagged = particle_noise(rows, run, limit_kwargs.get("seed", 0), robust, family)
    out, init_rows = judged(flagged)
    out += [r for r in copy_deviation_rows(graph, trace, derivation, ahead, ratios)
            if r.verdict == "unavailable" or not is_convention(r)]
    if at_init:
        out += init_rows
        for r in out:     # a later step's gradient still at the init scale: the training scale needs alignment
            if (r.quantity == "grad" and r.step > 0 and r.verdict.startswith("TP smaller")
                    and init_engine.get(("grad", r.name)) == r.tp):
                r.verdict, r.kind = "agree", "agree"
                _add_note(r, "at the init-scale gradient: the training scale (`Assumptions.gradient_scale`) needs "
                          "alignment")
    out = _past_crossovers(_bound_rows(_first_steps(out, ahead, ratios, derivation.param_stated), derivation),
                           derivation, model.held)
    if trace.resolution is not None and trace.resolution.tested:
        out.append(Row("limit", "resolution", 0, None, None, 0.0, "agree", f"{trace.resolution} (`nulltest`)"))
        floors = trace.resolution.floors
        for r in out:       # the floor of the sums that built a tensor's gradient at that step
            r.floor = _floor(floors, r.step, tensors=(r.name,)) if r.quantity == "grad" else None
        out = _nondegeneracy(out, derivation, optimizer, limit_kwargs.get("base_eps", BASE_EPS) is not None, floors,
                             ratios)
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
        out.append(Row("limit", "saturation", trace.saturated, None, None, 0.0, "LIMIT SATURATES: " + trace.issues[-1],
                       kind="real"))
    return out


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
    are not used), the noise of a stream's start (the engine's stands for the stream at a typical layer, the limit's is
    the first layer's), an init forward smaller than an exact zero's or a zero-init parameter's grown size where the
    engine reads it (`init_bounds` `EXACT`, `GROWN`), except an exact zero the limit reads nonzero."""
    graph, bounds = derivation.graph, init_bounds(derivation)

    def is_convention(row: Row) -> bool:
        name = row.name.rsplit("@", 1)[0] if row.quantity == "deviation" else row.name
        t = graph.tensors.get(name)
        if t is None:
            return False
        if t.producer is None:
            return True
        bound = bounds.get(name)
        if row.quantity.startswith("forward") and bound is not None and row.verdict.startswith("TP smaller"):
            if bound == EXACT:
                return row.tp is None       # exactly zero, as `onset.zero_at_init` says; nonzero: a disagreement
            return bound == GROWN           # a DOWNSTREAM row is kind "bound" (`_bound_rows`), not a convention
        return row.quantity in ("noise", "deviation") and of(t.producer).stream_role == "start"
    return is_convention
