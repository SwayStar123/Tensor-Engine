"""A given coefficient table checked against a derivation's own rows (`Derivation.check`): the table's init,
multiplier and lr set the rows' variables (sigma, alpha, mu), the rows are evaluated there by the rules that built
them (`solve.evaluate`), and every stability row or desideratum the table misses along its axis is reported by how
much, with the premises its row rests on and where the user's code made it. eps and weight decay are not row
variables: each is held to its own rule, moved by as much as that rule's reading moves from the derived point to the
table's."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from fractions import Fraction

from .assumptions import Stated
from .calculus import Optimizer
from .desiderata import lazy_along, unwitnessed
from .errors import DerivationError
from .exponents import Mono, is_mono
from .parameterization import Gauge, MultiplierFree, parameterize
from .sde import Undetermined

COLUMNS = ("init", "multiplier", "lr", "eps", "wd")
MAX_STEP_READINGS = 8       # evaluations reading a gradient-sized step's lr at the table before it is unchecked


@dataclass(frozen=True)
class Finding:
    """A row the table misses along the axis by ``excess`` (> 0): ``kind`` "stability" (a rule's or an O(1) row),
    "nondegenerate" or "non_lazy" (a desideratum), "eps" or "weight decay" (above its rule's reading)."""
    kind: str
    tensor: str
    quantity: str
    excess: Fraction
    issue: str
    premises: tuple[Stated, ...]
    site: str           # `Graph.site` of ``tensor``

    def __str__(self) -> str:
        site = "" if self.site in self.issue else self.site
        return f"{self.kind} {self.quantity} {self.tensor}: missed by {self.excess}{site}: {self.issue}"


@dataclass(frozen=True)
class TableCheck:
    """`Derivation.check`'s answer: the rows ``table`` misses along ``axis``, largest miss first, the cells it could
    not read, and where its effective init or update (sigma, mu) is below the derived rule (no row's miss, but not the
    derivation's maximum: `Derivation.uniqueness` names its trade-offs) or its weight decay below its rule's."""
    axis: str
    table: Mapping[str, Mapping[str, Fraction]]
    findings: tuple[Finding, ...]
    unchecked: tuple[str, ...]
    below: tuple[str, ...]

    @property
    def meets(self) -> bool:
        return not self.findings and not self.unchecked

    def __str__(self) -> str:
        lines = [f"check along {self.axis}: {len(self.findings)} rows missed, {len(self.unchecked)} cells unchecked"]
        for f in self.findings:
            lines += [f"  {f}", f"    rests on: {', '.join(s.name for s in f.premises) or 'nothing stated'}"]
        return "\n".join(lines + [f"  unchecked: {why}" for why in self.unchecked]
                         + [f"  below the derived maximum: {what}" for what in self.below])


def check(d, table: Mapping[str, Mapping[str, object]], optimizer: Optimizer, *, axis: str | None = None,
          gauge: Gauge = MultiplierFree()) -> TableCheck:
    """`Derivation.check`. A cell the table omits is the rendered one; the propagation shares and grown stream starts
    derive's caller did not give are derived at each point evaluated, as `solve.evaluate` derives them."""
    from .solve import evaluate, returned_scales     # solve imports this module
    if d.outside_domain is not None:
        raise DerivationError(f"no rows to check a table against: {d.outside_domain.reason}")
    axes = sorted({a for r in d.params.values() for s in (r.sigma, r.mu) if s is not None for a in s.axes})
    if axis is None and len(axes) != 1:
        raise ValueError(f"the derivation scales along {axes}: name the table's axis")
    axis = axes[0] if axis is None else axis
    if axis not in axes:
        raise ValueError(f"axis {axis!r} is not one of the derivation's axes {axes}")
    rules = parameterize(d, optimizer, gauge)
    given = _read_table(table, rules)
    refused = {name for name, rule in rules.items() if rule.refused}
    derived = {name: gauge.multiplier(r) for name, r in d.params.items()}
    alphas, lrs, wanted, scales = dict(derived), {}, {}, dict(d.scales)
    unchecked = [f"{name}: refused, its rule is not derived" for name in rules if name in refused]
    unchecked += [f"{name}: {rules[name].status.value}, in no row" for name in given if name not in d.params]
    for name, r in d.params.items():
        rule, cells = rules[name], given.get(name, {})
        if name in refused:         # its rows read the derivation's own scales; no finding is its
            continue
        alphas[name] = _set(derived[name], cells.get("multiplier"), axis, f"{name} multiplier")
        init = _set(rule.init_std, cells.get("init"), axis, f"{name} init")
        sigma = None if init is None else init + alphas[name]
        if r.mu is None:
            if set(cells) & {"lr", "eps", "wd"}:
                raise ValueError(f"{name} is not stepped: it has no lr, eps or weight decay")
            scales[name] = returned_scales(scales[name], sigma, None)
            continue
        lrs[name] = _set(rule.lr, cells.get("lr"), axis, f"{name} lr")
        wanted[name] = lrs[name] - rule.lr if "lr" in cells else Mono()
        scales[name] = returned_scales(scales[name], sigma, r.mu + wanted[name] + (alphas[name] - derived[name]))
    if d.given is None:
        raise ValueError("check reads a derivation's given assumptions: check the result of derive")
    # the shares and stream starts the caller left to the engine are derived again at each point evaluated
    assumptions = replace(d.assumptions, propagation=d.given.propagation, grown_starts=d.given.grown_starts)
    base = evaluate(d.graph, dict(d.scales), assumptions, dict(d.evaluated_factors))
    unread = set()
    for _ in range(MAX_STEP_READINGS):      # a step read off the gradient: its lr read again at the table's gradient
        at = evaluate(d.graph, dict(scales), assumptions, dict(d.evaluated_factors))
        gaps = {name: _lr_gap(optimizer, base.params[name], at.params[name], derived[name], alphas[name],
                              wanted[name]) for name in lrs}
        unread = {name for name, gap in gaps.items() if gap is None}
        if all(gap in (None, Mono()) for gap in gaps.values()):
            break
        for name, gap in gaps.items():
            if gap is not None:
                scales[name] = returned_scales(scales[name], scales[name].sigma, scales[name].mu + gap)
    else:       # the rows at an unsettled update predict nothing
        unchecked += [f"{name} lr: its update does not settle at the table's gradient (still {gap} short after "
                      f"{MAX_STEP_READINGS} readings); no row checked" for name, gap in gaps.items()
                      if gap not in (None, Mono())]
        return TableCheck(axis, given, (), tuple(unchecked), ())
    unchecked += [f"{name} lr: its rule is not determined at the table" for name in sorted(unread)]
    rows = {v.issue for v in at.violations}
    unchecked += dict.fromkeys(f"unattributed issue at the table: {issue}" for issue in at.unresolved
                               if issue not in rows and issue not in base.unresolved)
    steps, decay_below = _step_findings(optimizer, rules, given, base, at, derived, alphas, lrs, axis, unchecked)
    findings = [f for f in _rows(at, axis) + steps if f.tensor not in refused]
    weights = {axis: Fraction(1)}
    below = tuple(f"{name} {kind} by {gap}" for name in d.params if name not in refused for kind in ("sigma", "mu")
                  if (ours := getattr(d.params[name], kind)) is not None
                  and (gap := ours.at(weights) - getattr(scales[name], kind).at(weights)) > 0) + decay_below
    return TableCheck(axis, given, tuple(sorted(findings, key=lambda f: -f.excess)), tuple(unchecked), below)


def _read_table(table, rules) -> dict[str, dict[str, Fraction]]:
    given = {}
    for name, cells in table.items():
        if name not in rules:
            raise ValueError(f"{name!r} is not one of the derivation's parameters {sorted(rules)}")
        if unknown := set(cells) - set(COLUMNS):
            raise ValueError(f"{name}: unknown columns {sorted(unknown)}; a table's are {COLUMNS}")
        given[name] = {column: Fraction(value) for column, value in cells.items()}
    return given


def _set(derived, value: Fraction | None, axis: str, what: str):
    """``derived`` with its exponent along ``axis`` set to ``value`` (None: kept)."""
    if value is None:
        return derived
    if derived is None or not is_mono(derived):
        raise ValueError(f"{what}: its derived coefficient {derived} is not one power law, which a cell would set")
    return derived + Mono.of(**{axis: value - derived.get(axis)})


def _lr_gap(optimizer, base, at, alpha, moved, wanted: Mono) -> Mono | None:
    """How far the update must still move for the step's lr (`Optimizer.lr`) to move by ``wanted`` from the derived
    point (``base``, multiplier ``alpha``) to the table's (``at``, ``moved``); None where its lr is not determined."""
    before, after = optimizer.lr(base, alpha), optimizer.lr(at, moved)
    if isinstance(before, Undetermined) or isinstance(after, Undetermined):
        return None
    return wanted - (after - before)


def _rows(e, axis: str) -> list[Finding]:
    """The stability rows and the stated desiderata the evaluation ``e`` misses along ``axis``."""
    from . import measurable
    weights = {axis: Fraction(1)}
    producers = {op.output.name: op for op in e.graph.ops}
    facts = measurable.analyse(e.graph)

    def finding(kind, tensor, quantity, excess, issue) -> Finding:
        op = producers.get(tensor)
        premises = e.stated_at(op, facts) if op is not None else e.op_stated.get(tensor, ())
        return Finding(kind, tensor, quantity, excess, issue, premises, e.graph.site(tensor))
    found = [finding("stability", v.tensor, v.quantity, v.excess.at(weights), v.issue)
             for v in e.violations if v.excess.at(weights) > 0]
    e._structure()
    if "nondegenerate" in e.assumptions.desiderata:
        found += [finding("nondegenerate", read.op, read.what, -read.witnessed_scale(e).at(weights),
                          f"{read.kind} {read.op} reads its {read.what} {read.tensor} at {read.witnessed_scale(e)}, "
                          "below its own O(1) scale") for read in e.reads if unwitnessed(read, e, weights)]
    if "non_lazy" in e.assumptions.desiderata:
        found += [finding("non_lazy", name, "delta", min(e.forward[name].at(weights), 0) - e.delta[name].at(weights),
                          f"{name} changes by {e.delta[name]} per step, below its scale {e.forward[name]}")
                  for name in lazy_along(e, weights, e.exempt)]
    return found


def _step_findings(optimizer, rules, given, base, at, derived, alphas, lrs, axis,
                   unchecked) -> tuple[list[Finding], tuple[str, ...]]:
    """Every stepped parameter's eps and weight decay (the table's, else the rendered) above their rules' readings at
    the table, the rendered ones moved by as much as those rules' readings move from the derived point to the table's;
    and each weight decay below its reading (no longer the size of the update)."""
    weights, found, below = {axis: Fraction(1)}, [], ()
    for name in lrs:
        rule, cells = rules[name], given.get(name, {})
        for column, rendered in (("eps", rule.eps), ("wd", rule.weight_decay)):
            if rendered is None:
                if column in cells:
                    raise ValueError(f"{name}: its step has no {column}")
                continue
            if column == "eps":
                before, after = optimizer.eps(base.params[name], derived[name]), optimizer.eps(at.params[name],
                                                                                                alphas[name])
            else:
                before = optimizer.weight_decay(base.params[name], rule.lr)
                after = optimizer.weight_decay(at.params[name], lrs[name])
            if not all(is_mono(v) for v in (rendered, before, after)):
                unchecked.append(f"{name} {column}: its rule is not one power law at the table")
                continue
            required = (rendered + after - before).at(weights)
            value = cells.get(column, rendered.at(weights))
            if column == "wd" and value < required:
                below += (f"{name} wd by {required - value}",)
            if (excess := value - required) > 0:
                what = "damps the step below its update" if column == "eps" else "holds the weight below its scale"
                found.append(Finding("eps" if column == "eps" else "weight decay", name, column, excess,
                                     f"{column} exponent {value} above its rule's {required}: it {what}",
                                     rule.assumes, at.graph.site(name)))
    return found, below
