"""The engine's width exponents against the Tensor Programs limit.

For every tensor the engine claims an init scale (`Derivation.forward`), a per-step change
(`Derivation.delta`) and a gradient scale (`Derivation.grad`); for every parameter an effective
update size (`ParamResult.mu`). The limit run gives, for each of these at each step, the leading
order of the width series (the largest exponent with a nonzero term) and its coefficient. Verdicts:

* agree:       TP's leading order is the engine's exponent (a finite nonzero limit after scaling);
* TP larger:   a nonzero term above the engine's exponent (the quantity blows up relative to it);
* TP smaller:  no term at or above the engine's exponent (it vanishes relative to it). At a step
               where an exact zero is forced by structure (e.g. zero-init readout, first step), the
               report says from which step the engine's order is reached;
* saturation:  the run leaves the domain of a bounded map (a sigmoid whose input grows with the width): the rows up to
               that step are reported, then one row "LIMIT SATURATES" with the op and the growth (the engine's rules
               take the network out of the regime the limit describes);
* noise:       the leading term shrinks like N^-1/2 when the particle count N grows (a Monte Carlo
               artefact of a zero that parity bookkeeping did not catch); only with ``robust``.

Init values of moments whose LLN limit is exactly zero (logits, scores) are checked against their
r^-1/2 fluctuation (`Trace.fluctuations`), which is exact at init.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from ..exponents import Envelope, Mono
from ..primitives import of
from .program import LimitModel, Trace
from .series import Series


ZERO_TOL = 1e-9


@dataclass
class Row:
    quantity: str          # forward / delta / grad / update
    name: str              # tensor or parameter
    step: int              # forward: 0; delta: update t (1-based); grad: step t (0-based); update: t (1-based)
    engine: Fraction | None
    tp: Fraction | None
    coef: float
    verdict: str = ""

    def __str__(self) -> str:
        e = "-" if self.engine is None else str(self.engine)
        t = "0" if self.tp is None else str(self.tp)
        return f"{self.quantity:7s} {self.name:14s} step {self.step}  engine r^{e:5s} TP r^{t:5s} ({self.coef:.3g})  {self.verdict}"


def width_exp(m) -> Fraction | None:
    if m is None:
        return None
    if isinstance(m, Mono):
        return m.get("width")
    if isinstance(m, Envelope):
        exps = [t.get("width") for t in m.terms]
        return min(exps) if m.kind == "min" else max(exps)
    raise TypeError(m)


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
        for name, layers in by_tensor(grads).items():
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


def noise_rows(noise: dict, steps: int) -> list:
    """(quantity, name, step, leading exponent, coefficient) of the fresh-mask noise series per tensor
    (`LimitModel.noise`), in the layout of `tp_orders`."""
    return [("noise", name, steps, *lead_over_layers(layers)) for name, layers in by_tensor(noise).items()]


def engine_orders(d) -> dict[tuple[str, str], Fraction | None]:
    out = {}
    for name, m in d.noise.items():
        if m is not None:
            out[("noise", name)] = width_exp(m)
    for name, m in d.forward.items():
        out[("forward", name)] = width_exp(m)
    for name, m in d.delta.items():
        out[("delta", name)] = width_exp(m)
    for name, m in d.grad.items():
        out[("grad", name)] = width_exp(m)
    for name, r in d.params.items():
        out[("update", name)] = width_exp(r.mu)
    return out


def verdicts(rows, engine: dict, noise: dict | None = None) -> list[Row]:
    out = []
    for quantity, name, step, e, c in rows:
        key = (quantity.rstrip("*"), name)
        if key not in engine:
            continue
        claim = engine[key]
        if claim is None and e is None:
            continue
        row = Row(quantity, name, step, claim, e, c)
        if noise is not None and (quantity, name, step) in noise and e is not None:
            e2, c2 = noise[(quantity, name, step)]
            if e2 == e and c2 > 1.4 * c and c2 > 0:
                row.verdict = "noise (shrinks like N^-1/2)"
                out.append(row)
                continue
        if claim is None:
            row.verdict = "TP larger (engine: no change)"
        elif e is None:
            row.verdict = "TP smaller (exactly zero)"
        elif e == claim:
            row.verdict = "agree"
        elif e > claim:
            row.verdict = "TP LARGER"
        else:
            row.verdict = "TP smaller"
        out.append(row)
    return _first_steps(out)


def _first_steps(rows: list[Row]) -> list[Row]:
    """Annotate per-step quantities that reach the engine's order only from a later step."""
    by_key: dict[tuple, list[Row]] = {}
    for r in rows:
        by_key.setdefault((r.quantity, r.name), []).append(r)
    for rs in by_key.values():
        rs.sort(key=lambda r: r.step)
        first = next((r.step for r in rs if r.verdict == "agree"), None)
        if first is None:
            continue
        for r in rs:
            if r.step < first and r.verdict.startswith("TP smaller"):
                r.verdict += f"; engine's order from step {first}"
    return rows


def compare(graph, derivation, rules, optimizer, base: dict, tokens, targets, steps: int = 3, *,
            base_depth: dict | None = None, ratios: dict | None = None, robust: bool = False, noise: bool = False,
            inputs: dict | None = None, init_derivation=None, **limit_kwargs) -> list[Row]:
    """Train ``graph`` in the limit under the engine's ``rules`` and compare every order with the engine. The rows
    of values, changes, gradients and updates are those of the mean-field network (random ops such as dropout replaced
    by their mean: their fresh noise is not a change made by training); ``noise``: also train a second limit with
    the masks drawn (as real training) and compare the order of each tensor's fresh-mask noise after the last step
    with `Derivation.noise` (rows "noise"). ``init_derivation``: the derivation under ``gradient_scale="init"``
    (`rules.Assumptions`): the step-0 gradients are those at init, which the engine reports separately from the training
    scale its rules use (a normalisation after a mixer whose output is small at init amplifies the init gradient); the
    step-0 gradient rows are judged against it, every other row against ``derivation``."""
    mean_field = {**limit_kwargs, "training": False}
    model = LimitModel(graph, derivation, rules, optimizer, base, base_depth, ratios, **mean_field)
    trace = model.train(tokens, targets, steps, inputs)
    done = len(trace.values) - 1
    rows = tp_orders(trace, done)
    if noise and trace.saturated is None:
        noisy = LimitModel(graph, derivation, rules, optimizer, base, base_depth, ratios,
                           **{**limit_kwargs, "training": True})
        noisy.train(tokens, targets, steps, inputs)
        rows += noise_rows(noisy.noise(tokens, inputs, step=steps), steps)
    fewer = None
    if robust:
        kw = {**mean_field, "virtual": max(1, mean_field.get("virtual", 64) // 4)}
        small = LimitModel(graph, derivation, rules, optimizer, base, base_depth, ratios, **kw).train(
            tokens, targets, steps, inputs)
        fewer = {(q, n, s): (e, c) for q, n, s, e, c in tp_orders(small, len(small.values) - 1)}
        if noise and trace.saturated is None:
            noisy_small = LimitModel(graph, derivation, rules, optimizer, base, base_depth, ratios,
                                     **{**kw, "training": True})
            noisy_small.train(tokens, targets, steps, inputs)
            fewer.update({(q, n, s): (e, c) for q, n, s, e, c in
                          noise_rows(noisy_small.noise(tokens, inputs, step=steps), steps)})
    at_init = [row for row in rows if init_derivation is not None and row[0] == "grad" and row[2] == 0]
    engine = engine_orders(derivation)
    out = [r for r in verdicts([row for row in rows if row not in at_init], engine, fewer) if not convention(r, graph)]
    if at_init:
        init_engine = {("grad", name): width_exp(m) for name, m in init_derivation.grad.items()}
        out += [r for r in verdicts(at_init, init_engine, fewer) if not convention(r, graph)]
    if trace.saturated is not None:      # the engine's rules take the run out of the limit's domain: a finding
        out.append(Row("limit", "saturation", trace.saturated, None, None, 0.0, "LIMIT SATURATES: " + trace.issues[-1]))
    return out


def convention(row: Row, graph) -> bool:
    """Rows that are engine conventions, not claims about values: graph inputs (their gradients are not
    used), the noise of a stream's start (the engine's stands for the stream at a typical layer, the limit's is the
    first layer's), and the init value of an op with a zero-init parameter, for which the engine reports the size
    the parameter grows to (`rules.forward`)."""
    t = graph.tensors.get(row.name)
    if t is None:
        return False
    if t.producer is None:
        return True
    if row.quantity == "noise" and of(t.producer).stream_role == "start":
        return True          # the engine's stream start stands for the stream at a typical layer; the limit's is layer 0
    p = t.producer.param
    return row.quantity.startswith("forward") and p is not None and p.zero_init
