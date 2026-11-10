"""Who reads an assumption's lower side: one every reading of which is upper-free (`claims.core.bound_sides`) bounds
nothing; it only attains its readings. It is stated where a consumer at the returned rules needs that lower side, found
by re-reading the evaluation with its upper-free readings as rest (`solve.lower_parts`): a consumer whose certificate
it held and that fails without it.

* a trained parameter's gradient read by its coefficients (`solve.dominance` degrades): stated on that parameter;
* a non-lazy tensor's witness (`Derivation.unwitnessed_non_lazy`), a read met through an attained change
  (`Read.attained_scale`, `solve._uncancelled_reads`), an activation read at its trained scale by the gradients: stated;
* a tight stability row (a change at O(1), a change rule's requirement at its bound) whose attained part it carries:
  the rule is stable without it and maximal only under it, a `NotMaximal` carrying it.

A reading read negatively (its lower side bounding from above) states it. Where the evaluation reads changes this does
not split (noise sources, copies' deviations) or does not settle, every such assumption is stated."""
from __future__ import annotations

import copy

from . import copies, rules
from .assumptions import GradientScale, NotMaximal, Stated
from .exponents import ONE, mono_max
from .provenance import backward_regimes
from .solve import (Derivation, _noise_channels, _strictly_below, _uncancelled_reads, dominance, gradient_parts,
                    gradient_readers, lower_parts, upstream_params)

ROW_KINDS = ("row", "requirement")       # maximality consumers: a `NotMaximal`, not a statement
PHASES = ("delta", "backward", "param_activation")


def state_lower_sides(d: Derivation, optimizer=None, geometry=None, restate=lambda s: (s,)) -> None:
    """State in ``d`` (`Derivation.stated`, `param_stated`, `issues`, `lower_uses`) the assumptions read only upper-free
    where a consumer needs their lower side. ``restate``: the statements a needed assumption is stated as."""
    base = lower_parts(d, frozenset())
    found = {s.name: s for use, free in base.rested.sides if free and use.phase in PHASES for s in use.stated}
    names = frozenset(found) - set(d.assumptions.without)
    if not names:
        return
    readers = gradient_readers(d, d.params, optimizer, geometry)
    if not d.settled or copies.flows(d.graph) or _noise_channels(d.graph):     # stated as read: every gradient reading it
        reading = backward_regimes(d.graph, d.assumptions, d.scales, upper_free=True)
        needs = {name: {("unsplit", "the evaluation")} | {("gradient", p) for p in readers
                                                          if name in {s.name for s in reading.get(p, ())}}
                 for name in names}
    else:
        needs = _needs(d, base, names, readers)
    for name in sorted(names):
        d.lower_uses[name] = ()                 # no consumer needs it: not stated (the Unneeded rung)
        if name in needs:
            _state(d, found[name], needs[name], readers, restate)


def _needs(d: Derivation, base, names: frozenset[str], readers: dict) -> dict[str, set]:
    """By assumption, the consumers whose certificate fails without its lower side (each alone; a consumer failing
    only without several needs each of them): worse than met with it, at ``base`` or at ``d``'s own parts, which
    ``base`` re-reads and may exceed."""
    own = base._replace(attained=d.attained_delta, unattained=d.unattained_delta, own=d.own_parts,
                        grad=gradient_parts(d))
    mine = _statuses(d, own, readers)
    before = {key: min(status, mine.get(key, 2)) for key, status in _statuses(d, base, readers).items()}

    def lost(parts) -> set:
        return {key for key, status in _statuses(d, parts, readers).items() if status > before.get(key, 2)}
    every = lower_parts(d, names)
    needs = {name: {("negative", "")} for name in every.rested.negative & names}
    failing = lost(every)
    if not failing:
        return needs
    alone = {name: failing if len(names) == 1 else lost(lower_parts(d, frozenset({name}))) for name in names}
    jointly = failing - set().union(*alone.values())
    for name in names:
        if keys := alone[name] | jointly:
            needs[name] = needs.get(name, set()) | keys
    return needs


def _statuses(d: Derivation, parts, readers: dict) -> dict[tuple, int]:
    """Each consumer's certificate on ``parts``: 0 met, 1 met if a tied rest does not cancel it, 2 not met."""
    d._structure()
    view = copy.copy(d)
    view.attained_delta, view.unattained_delta, view.own_parts = parts.attained, parts.unattained, parts.own
    out = {("gradient", name): dominance(*parts.grad.get(("param", name), (None, None))) for name in readers}
    if "non_lazy" in d.assumptions.desiderata:
        out |= {("non-lazy", name): 0 if met else 2 for name, met in view.non_lazy_witnesses().items()}
    uncancelled = set(_uncancelled_reads(view))
    for read in d.reads:
        if read.change_attained and not read.parameter and not read.ratio:
            scale = read.attained_scale(view)
            out["read", read] = 2 if scale is None or not ONE.le(scale) else 1 if read in uncancelled else 0

    def change(name: str, covered) -> int:
        """A change's certificate: its attained part covering ``covered`` (0 where the whole change is attained), its
        rest strictly below that part (else 1)."""
        part = parts.attained.get(name)
        if name not in parts.unattained:
            return 0
        if part is None or not covered.le(part):
            return 2
        rest = parts.unattained[name]
        return 0 if rest is None or _strictly_below(rest, part) else 1
    if d.assumptions.gradient_scale == GradientScale.TRAINING:      # an op's input, read at its trained scale
        read = {t.name for op in d.graph.ops for t in op.inputs}
        for name, delta in d.delta.items():
            if name in read and delta is not None and not delta.le(d.forward[name]):     # its change outgrows its init
                part = parts.attained.get(name)
                trained = mono_max([d.forward[name], delta])
                out["trained", name] = change(name, trained if part is None or not trained.le(
                    mono_max([d.forward[name], part])) else part)
    for name, delta in d.delta.items():
        if delta is not None and not _strictly_below(delta, ONE):
            out["row", name] = change(name, delta)
    ops = {op.output.name: op for op in d.graph.ops}
    for reading, expr, bound in parts.required:
        if reading is not None and reading[1] == "delta" and not _strictly_below(expr, bound):
            found = [2 if reading[0] in parts.rested.ops else 0] + [
                change(t.name, d.delta[t.name]) for t in rules.operands(ops[reading[0]]) if d.delta[t.name] is not None]
            out["requirement", reading[0]] = max(out.get(("requirement", reading[0]), 0), *found)
    return out


def _uses(keys, readers: dict) -> tuple[str, ...]:
    """The consumers ``keys`` in words."""
    words = {"gradient": lambda name: f"{name}'s gradient (read by {', '.join(readers[name])})",
             "non-lazy": lambda name: f"non-lazy {name}",
             "read": lambda read: f"{read.tensor} (read by {read.op})",
             "trained": lambda name: f"{name}'s trained scale (read by the gradients)",
             "row": lambda name: f"{name}'s change at O(1)",
             "requirement": lambda name: f"a requirement of {name}'s change rule at its bound",
             "negative": lambda _: "a reading of it read negatively (its lower side bounds from above)",
             "unsplit": lambda what: f"{what}, not split by attainment here"}
    return tuple(sorted(words[kind](what) for kind, what in keys))


def _state(d: Derivation, stated: Stated, keys: set, readers: dict, restate) -> None:
    """State ``stated`` for the consumers ``keys`` needing its lower side, or where only tight rows do, report the
    rules upstream of them maximal under it."""
    d.lower_uses[stated.name] = _uses(keys, readers)
    statements = restate(stated) or (stated,)
    if any(kind not in ROW_KINDS for kind, _ in keys):
        d.stated = tuple(dict.fromkeys(d.stated + statements))
        for kind, name in keys:
            if kind == "gradient":
                d.param_stated[name] = tuple(dict.fromkeys(d.param_stated.get(name, ()) + statements))
        return
    order = list(d.graph.tensors)                    # graph order: the text does not depend on the names
    names = sorted({name for _, name in keys}, key=order.index)
    params = tuple(name for name in d.params if name in upstream_params([d.graph.tensors[n] for n in names]))
    rows = ", ".join(f"{name}'s change" for name in names)
    for statement in statements:
        d.issues.append(NotMaximal(
            f"the rules upstream of the tight rows of {rows} (at O(1), or a requirement of its rule at its bound) are "
            f"stable without {statement.name}, which only attains the readings leading them: maximal only under it",
            params, f"derive {statement.name} (its lower side)", statement))
