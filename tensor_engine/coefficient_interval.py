"""A step coefficient's transfer between two builds: its interval and the safe end rendered.

An lr or eps that is a min / max of powers moves, between the base build and another, by a factor its branches' O(1)
constants decide. For positive constants that factor lies between the smallest and the largest of the monomials'
factors (the envelope is monotone and positively homogeneous), and both ends occur. Where a branch's constant rests
on a count that a count claim's exponent reading floors (a power-1 claim whose terms add, e.g. a routed member's
P_eff = 1 + n q), its finite-size value moves between its terms' factors: the branch then moves by its constant's
power of each term too (`count_variants`). The safe end is the smallest factor: for an lr the stable side (a step no
larger than the one that keeps the update Theta(1)), for an eps the undamped side (no larger than the smallest
gradient reading it is sized at). An eps has no count variants: it is sized on a gradient reading, which reads no
P_eff. A decay at its step-stationary equilibrium follows the lr rendered, so lr wd keeps its rule's exponent."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import product

from . import certified
from .assumptions import DECAY_STEP_STATIONARITY, SAFE_END, Stated
from .errors import OpenBranchConstants
from .exponents import Envelope, Mono, Scale, joint

FIELDS = ("lr", "eps", "weight_decay")


@dataclass(frozen=True)
class Rendered:
    """A step coefficient at a build: the monomial executed (``value``: an lr's or eps's ``low`` end, a weight decay's
    ``high`` one, the lr's low end's decay) and the ends' monomials, ``stated`` where they differ; ``limit``: whether
    ``value`` is the branch that holds in the limit along the move."""
    value: Mono
    low: Mono
    high: Mono
    stated: tuple[Stated, ...]
    limit: bool

    def bounds(self, ratios: Mapping[str, float | Fraction], scale: float = 1) -> tuple[float, float]:
        return self.low.value(ratios, scale), self.high.value(ratios, scale)


def monomials(x: Scale) -> tuple[Mono, ...]:
    return (x,) if isinstance(x, Mono) else tuple(dict.fromkeys(m for g in x.groups for m in g))


def _below(a: Mono, b: Mono, ratios: Mapping[str, Fraction]) -> int:
    """The sign of ln(a's factor / b's) at ``ratios``, exactly (`certified.sign_of_log`)."""
    return certified.sign_of_log([(ratios[axis], a.get(axis) - b.get(axis)) for axis in sorted(ratios)])


def _extreme(monos, ratios, side: int) -> Mono:
    """The monomial of least (``side`` -1) or greatest (+1) factor, the first of ties."""
    best = monos[0]
    for m in monos[1:]:
        if _below(m, best, ratios) == side:
            best = m
    return best


def limit(x: Scale, ratios) -> Mono:
    """The monomial ``x``'s normal form selects at the branches' own factors at ``ratios``: the branch holding in the
    limit along the move (max over groups of min)."""
    if isinstance(x, Mono):
        return x
    exact = {axis: Fraction(value) for axis, value in ratios.items()}
    return _extreme([_extreme(list(g), exact, -1) for g in x.groups], exact, 1)


def _exact(x: Scale, monos, ratios, what: str) -> dict[str, Fraction]:
    """``ratios`` as Fractions on every axis ``monos`` read (``x``: the coefficient they come from, for the refusal)."""
    try:
        return {axis: Fraction(ratios[axis]) for axis in sorted({a for m in monos for a in m.axes})}
    except KeyError as error:
        raise ValueError(f"missing scaling axis {error.args[0]!r}: {what} = {x} reads it") from None


def interval(x: Scale, variants: tuple[Mono, ...], ratios, what: str) -> Rendered:
    """``x`` (an lr or eps) with its ``variants`` (`count_variants`) at ``ratios``: its safe end and interval."""
    monos = list(monomials(x) + variants)
    exact = _exact(x, monos, ratios, what)
    low, high = _extreme(monos, exact, -1), _extreme(monos, exact, 1)
    if _below(low, high, exact) == 0:
        return Rendered(low, low, high, (), True)
    limit_held = _below(low, limit(x, exact), exact) == 0
    return Rendered(low, low, high, (SAFE_END,), limit_held)


def _decay_product(wd: Scale, lr: Scale) -> Mono | None:
    """K with wd = K / lr branch by branch (`Transform.weight_decay`: wd's exponent is a ratio less lr's), else None."""
    ws, ls = monomials(wd), monomials(lr)
    if len(ws) != len(ls):
        return None
    k = (sum(ws, Mono()) + sum(ls, Mono())) / len(ls)
    return k if set(ws) == {k - m for m in ls} else None


def render(rule, coefficient: str, ratios: Mapping[str, float | Fraction], what: str,
           strict: bool = False) -> Rendered:
    """``rule``'s ``coefficient`` (`FIELDS`) at ``ratios`` to the base build: an lr or eps at its safe end
    (`interval`, with the lr's `Rule.lr_variants`), a step-stationary weight decay as its decay product over that lr,
    any other as one branch (`exponents.joint`). ``strict``: the
    one branch every monomial moves by, refused (`OpenBranchConstants`) where they move apart (`exponents.joint`) or
    where the lr's count variants move apart from it (a weight decay's too)."""
    value = getattr(rule, coefficient)
    if strict:
        m = joint(value, ratios, what)
        if coefficient != "eps" and (found := interval(rule.lr, rule.lr_variants, ratios, what)).stated:
            raise OpenBranchConstants(f"{what} = {value}: the count its lr's constant rests on moves its factor at "
                                      f"{dict(ratios)} within [{found.low}, {found.high}], which the theory leaves "
                                      "open")
        return Rendered(m, m, m, (), True)
    if coefficient != "weight_decay":
        return interval(value, rule.lr_variants if coefficient == "lr" else (), ratios, what)
    k = _decay_product(value, rule.lr) if DECAY_STEP_STATIONARITY in rule.assumes else None
    if k is None:
        m = joint(value, ratios, what)
        return Rendered(m, m, m, (), True)
    _exact(value, monomials(value), ratios, what)
    lr = interval(rule.lr, rule.lr_variants, ratios, what)
    return Rendered(k - lr.value, k - lr.high, k - lr.low, lr.stated, lr.limit)


def why(r: Rendered, what: str) -> str:
    """What ``r`` executes, for a record: the safe end of its interval, and whether it is the limit's branch."""
    past = "" if r.limit else "; not the branch that holds in the limit along this move"
    return f"{what} executed at {r.value}, the safe end of its interval [{r.low}, {r.high}]{past}"


def count_gaps(d, op) -> tuple[Mono, ...]:
    """Per count claim recorded at ``op``'s output whose terms add (power 1, identity) and count ``positions``, the
    exponent its finite-size second term sits from the term its reading keeps: dropped - leading along each axis."""
    from .claims import CLAIMS
    gaps: dict[str, dict[str, Fraction]] = {}
    for cs in d.crossovers.values():
        for c in cs:
            claim = CLAIMS.get(c.claim)
            if (c.tensor == op.output.name and claim is not None and claim.power == 1
                    and claim.terms_kind == "identity" and "positions" in claim.counts):
                gaps.setdefault(c.claim, {})[c.axis] = c.dropped - c.leading
    return tuple(Mono.from_dict(g) for g in gaps.values())


def _translation(derived: Scale, lr: Scale) -> Mono | None:
    """The one monomial ``lr`` is ``derived`` times branch by branch (a schedule factor), else None."""
    ds, ls = monomials(derived), monomials(lr)
    offset = ls[0] - ds[0]
    return offset if len(ds) == len(ls) and {m + offset for m in ds} == set(ls) else None


def count_variants(d, optimizer, name: str, rule, branch: Mono | None = None) -> tuple[Mono, ...]:
    """``rule``'s lr branches with the count each branch's constant rests on at its other term: per use, its update
    gain's parts (`rules.update_gains`, coherent and own) at its P_eff moved by each subset of its `count_gaps`, each
    lr branch moved against its own part's gain: the sign pair's (`finite_width.sign_branches` on the derivation's lr,
    `Optimizer.lr`, carried through the rule's schedule factor); a single branch, the part its whole gain is; else
    every part, a superset whose safe end may lie below the tight one. ``branch``: that lr branch's variants only."""
    from . import finite_width
    from .rules import update_gains
    lr = rule.lr
    uses = [(op, gaps) for op in d.graph.ops if op.param is not None and op.param.name == name
            if (gaps := count_gaps(d, op))]
    if not isinstance(lr, (Mono, Envelope)) or not uses:
        return ()
    r = d.params[name]
    how = optimizer.structure_for(r.param, r.geometry)
    fi, fo, rank = r.geometry.read_fan_in, r.param.fan_out, optimizer.rank_for(r.param, r.geometry)
    derived = optimizer.lr(r, rule.multiplier)
    offset = _translation(derived, lr) if isinstance(derived, (Mono, Envelope)) else None
    found = None if offset is None or isinstance(lr, Mono) else finite_width.sign_branches(d, name, derived)
    pair = None if found is None else tuple(m + offset for m in found)

    def part(kind, at):
        gains = update_gains(fi, fo, how, positions=at, rank=rank, part=kind)
        return gains[0] if gains else None
    variants = []
    for op, gaps in uses:
        positions = op.attrs.get("action_positions", op.attrs.get("positions")) or Mono()
        whole = update_gains(fi, fo, how, positions=positions, rank=rank)
        for chosen in product(*((Mono(), g) for g in gaps)):
            moved = positions + sum(chosen, Mono())
            shifts = {kind: (None if part(kind, positions) is None else part(kind, moved) - part(kind, positions))
                      for kind in ("coherent", "own")}
            for m in (m for m in monomials(lr) if branch in (None, m)):
                if pair is not None:
                    kinds = ("coherent",) if m == pair[0] else ("own",)
                elif isinstance(lr, Mono) and len(whole) == 1:
                    kinds = tuple(k for k in shifts if part(k, positions) == whole[0]) or tuple(shifts)
                else:
                    kinds = tuple(shifts)
                variants += [m - shifts[k] for k in kinds if shifts[k] is not None and shifts[k] != Mono()]
    return tuple(dict.fromkeys(m for m in variants if m not in monomials(lr)))
