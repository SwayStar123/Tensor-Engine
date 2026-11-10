"""Who reads an assumption's lower side: one every reading of which is upper-free (`claims.core.bound_sides`) only
attains its readings; it is stated where a consumer at the returned rules fails without it (`solve.lower_parts`), and
where only tight change rows do, the rules upstream are reported maximal under it (`NotMaximal.stated`)."""
from __future__ import annotations

from . import copies, rules
from .assumptions import GradientScale, NotMaximal, Stated
from .exponents import ONE, strictly_below
from .provenance import backward_regimes
from .solve import (Derivation, dominance, gradient_parts, gradient_readers, lower_parts, noise_channels,
                    uncancelled_reads, upstream_params)

ROW_KINDS = ("row",)        # a tight change row (bound O(1)): its rule is stable without the assumption, maximal under it
PHASES = ("delta", "backward", "param_activation")


def state_lower_sides(d: Derivation, optimizer=None, geometry=None, restate=lambda s: (s,)) -> None:
    """State in ``d`` (`stated`, `param_stated`, `issues`, `lower_uses`) the assumptions read only upper-free where a
    consumer needs their lower side, and drop from `stated` those of `lower_read` none needs. ``restate``: the
    statements a needed assumption is stated as."""
    base = lower_parts(d, frozenset())
    found = {s.name: s for use, free in base.rested.sides if free and use.phase in PHASES for s in use.stated}
    names = frozenset(found) - set(d.assumptions.without)
    if not names:
        return
    readers = gradient_readers(d, d.params, optimizer, geometry)
    reading = backward_regimes(d.graph, d.assumptions, d.scales)
    if not d.settled or copies.flows(d.graph) or noise_channels(d.graph) or _unit_sides_differ(d, base):
        # stated as read: the evaluation is not split here, every gradient reading it rests on it
        needs = {name: {("unsplit", "the evaluation")} | {("gradient", p) for p in readers
                                                          if name in {s.name for s in reading.get(p, ())}}
                 for name in names}
    else:
        needs = _needs(d, base, names, readers)
    kept = {s for s in d.stated if s not in d.lower_read}       # stated by a reading that is not lower-only
    stated = set()
    for name in sorted(names):
        d.lower_uses[name] = ()                 # no consumer needs it: not stated (the Unneeded rung)
        if name in needs and _state(d, found[name], needs[name], readers, restate, found[name] in kept):
            stated.add(name)
    attached = {s for found in d.param_stated.values() for s in found}
    d.stated = tuple(s for s in d.stated if s not in d.lower_read or s.name in stated or s in attached)


def _unit_sides_differ(d: Derivation, base) -> bool:
    """Whether a backward reading `backward_regimes` (at unit tensor scales) finds upper-free is two-sided at the
    derivation's scales: its regime was not given to the parameters upstream (fail closed)."""
    from .claims.core import bound_sides
    with bound_sides() as (unit, _):
        backward_regimes(d.graph, d.assumptions, d.scales)
    two_sided = {(use.op, use.input, s.name) for use, free in unit if not free for s in use.stated}
    return any((use.op, use.input, s.name) not in two_sided for use, free in base.rested.sides
               if not free and use.phase == "backward" for s in use.stated)


def _needs(d: Derivation, base, names: frozenset[str], readers: dict) -> dict[str, set]:
    """By assumption, the consumers whose certificate fails without its lower side, each alone; a consumer failing only
    without several needs each of them. Worse means worse than met at ``base`` or at ``d``'s own parts (``base``
    re-reads them and may exceed them). The re-read is sound only for change rules monotone in each input change: a
    rule reading a rest part negatively or as a bound flags its op (`solve._probe_rests`), which fails closed."""
    own = base._replace(attained=d.attained_delta, unattained=d.unattained_delta, own=d.own_parts,
                        grad=gradient_parts(d))
    mine = _statuses(d, own, readers)
    before = {key: min(status, mine.get(key, 2)) for key, status in _statuses(d, base, readers).items()}

    def lost(parts) -> set:
        flagged = {("flagged", op) for op in parts.rested.flagged - base.rested.flagged}
        negative = {("negative", name) for name in parts.rested.negative & parts.rested.names}
        return flagged | negative | {key for key, status in _statuses(d, parts, readers).items()
                                     if status > before.get(key, 2)}
    failing = lost(lower_parts(d, names))
    if not failing:
        return {}
    alone = {name: failing if len(names) == 1 else lost(lower_parts(d, frozenset({name}))) for name in names}
    jointly = failing - set().union(*alone.values())
    return {name: keys for name in names if (keys := alone[name] | jointly)}


def _statuses(d: Derivation, parts, readers: dict) -> dict[tuple, int]:
    """Each consumer's certificate on ``parts``: 0 met, 1 met if a tied rest does not cancel it, 2 not met."""
    view = d.at_parts(parts)
    out = {("gradient", name): dominance(*parts.grad.get(("param", name), (None, None))) for name in readers}
    if "non_lazy" in d.assumptions.desiderata:
        out |= {("non-lazy", name): 0 if met else 2 for name, met in view.non_lazy_witnesses().items()}
    uncancelled = set(uncancelled_reads(view))
    for read in view.reads:
        if read.change_attained and not read.parameter and not read.ratio:
            scale = read.attained_scale(view)
            out["read", read] = 2 if scale is None or not ONE.le(scale) else 1 if read in uncancelled else 0

    def change(name: str, covered) -> int:
        """A change's certificate: 0 wholly attained, else its attained part covering ``covered`` (2 if not), its rest
        strictly below that part (1 if not)."""
        if name not in parts.unattained:
            return 0
        part, rest = parts.attained.get(name), parts.unattained[name]
        if part is None or not covered.le(part):
            return 2
        return 0 if rest is None or strictly_below(rest, part) else 1
    if d.assumptions.gradient_scale == GradientScale.TRAINING:      # an op's input, read at its trained scale
        read = {t.name for op in d.graph.ops for t in op.inputs}
        for name, delta in d.delta.items():
            if name in read and delta is not None and not delta.le(d.forward[name]):     # its change outgrows its init
                out["trained", name] = change(name, delta)
    for name, delta in d.delta.items():
        if delta is not None and not strictly_below(delta, ONE):
            out["row", name] = change(name, delta)
    ops = {op.output.name: op for op in d.graph.ops}
    for reading, expr, bound in parts.required:     # a change rule's requirement at its bound: either side may read it
        if reading is not None and reading[1] == "delta" and not strictly_below(expr, bound):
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
             "requirement": lambda name: f"a requirement of {name}'s rule at its bound",
             "negative": lambda _: "a reading of it read negatively (its lower side bounds from above)",
             "flagged": lambda name: f"{name}'s rule, not split by attainment",
             "unsplit": lambda what: f"{what}, not split by attainment here"}
    return tuple(sorted(words[kind](what) for kind, what in keys))


def _state(d: Derivation, stated: Stated, keys: set, readers: dict, restate, kept: bool) -> bool:
    """State ``stated`` for the consumers ``keys`` needing its lower side (True); where only tight change rows do and
    nothing else states it (``kept``), report the rules upstream of them maximal under it (False)."""
    d.lower_uses[stated.name] = _uses(keys, readers)
    statements = restate(stated) or (stated,)
    if kept or any(kind not in ROW_KINDS for kind, _ in keys):
        d.stated = tuple(dict.fromkeys(s for x in d.stated for s in (statements if x == stated else (x,))))
        d.stated = tuple(dict.fromkeys(d.stated + statements))
        for kind, name in keys:
            if kind == "gradient":
                d.param_stated[name] = tuple(dict.fromkeys(d.param_stated.get(name, ()) + statements))
        return True
    order = list(d.graph.tensors)                    # graph order: the text does not depend on the names
    names = sorted({name for _, name in keys}, key=order.index)
    params = tuple(name for name in d.params if name in upstream_params([d.graph.tensors[n] for n in names]))
    rows = ", ".join(f"{name}'s change" for name in names)
    for statement in statements:
        d.issues.append(NotMaximal(
            f"the rules upstream of the tight rows of {rows} (at O(1)) are stable without {statement.name}, which only "
            "attains the readings leading those changes (`lower_sides`): maximal only under it",
            params, f"derive {statement.name} (its lower side)", statement))
    return False
