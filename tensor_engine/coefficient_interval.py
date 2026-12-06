"""A step coefficient's transfer between two builds: its interval and the safe end rendered.

An lr or eps that is a min / max of powers moves, between the base build and another, by a factor its branches' O(1)
constants decide. For positive constants that factor lies between the smallest and the largest of the monomials' factors
(the envelope is monotone and positively homogeneous), and both ends occur. Where a branch's constant rests on a count
law (a power-1 claim whose terms add, e.g. a routed member's P_eff = 1 + n q), the branch moves by its power of the
claim's exact count at the two builds' executed sizes (`CountLaw`). The safe end is the smallest factor: for an lr the
stable side (a step no larger than the one that keeps the update Theta(1)), for an eps the undamped side (no larger than
the smallest gradient reading it is sized at). An eps has no count law: it is sized on a gradient reading, which reads
no P_eff. A decay at its step-stationary equilibrium is its rule's function of the lr (`decay_slope`), evaluated at the
lr executed."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from fractions import Fraction
from itertools import product

from . import certified
from .assumptions import DECAY_STEP_STATIONARITY, SAFE_END, Stated
from .errors import OpenBranchConstants
from .exponents import AxisRatios, Envelope, Mono, Scale, joint

FIELDS = ("lr", "eps", "weight_decay")
PROBE = ":lr_probe"     # a probe of how a rule moves with the lr or a count (`RESERVED_AXIS_PREFIXES`: no user axis)


@dataclass(frozen=True)
class Factor:
    """``mono`` times the exact factors ``counts`` (`certified.Term`s: a count law's terms between two builds)."""
    mono: Mono
    counts: tuple[certified.Term, ...] = ()

    def terms(self, ratios: Mapping[str, float | Fraction]) -> list[certified.Term]:
        return self.mono.power_terms(ratios) + list(self.counts)

    def value(self, ratios: Mapping[str, float | Fraction], scale: float = 1) -> float:
        return certified.times(scale, self.terms(ratios))

    def affine(self, slope: Fraction, offset: Mono) -> Factor:
        """``offset`` plus ``slope`` times this, in exponents."""
        return Factor(self.mono * slope + offset, tuple((x, g * slope) for x, g in self.counts))

    def __str__(self) -> str:
        return str(self.mono) if not self.counts else f"{self.mono} x {certified.product(list(self.counts)):.6g}"


@dataclass(frozen=True)
class Rendered:
    """A step coefficient at one build over another: the factor executed (``value``: an lr's or eps's ``low`` end, a
    weight decay's at that lr) and the ends, ``stated`` where they differ; ``limit``: whether ``value`` is the branch
    that holds in the limit along the move. Its factors read the ratios it was rendered at."""
    value: Factor
    low: Factor
    high: Factor
    stated: tuple[Stated, ...]
    limit: bool

    def bounds(self, ratios: Mapping[str, float | Fraction], scale: float = 1) -> tuple[float, float]:
        return self.low.value(ratios, scale), self.high.value(ratios, scale)


@dataclass(frozen=True)
class Builds:
    """The two builds a coefficient moves between: each one's sizes over the derivation's base build and its dims'
    possible executed sizes (one where the build pins it, each rounding its builder may take where not)."""
    target: Mapping[str, float | Fraction]
    reference: Mapping[str, float | Fraction] = field(default_factory=AxisRatios)
    target_sizes: Mapping[str, frozenset[int]] = field(default_factory=dict)
    reference_sizes: Mapping[str, frozenset[int]] = field(default_factory=dict)


@dataclass(frozen=True)
class Count:
    """A count claim's argument ``name``: its ``scale``, its count at the derivation's base build (``base``, None:
    unknown) and the graph dim it executes as (``dim``, None: none)."""
    name: str
    scale: Mono
    base: int | None
    dim: str | None

    def executed(self, ratios: Mapping[str, float | Fraction], sizes: Mapping[str, frozenset[int]]):
        """The sizes it may execute at in a build (``ratios``, ``sizes``: as `Builds`'), None where unknown."""
        if self.dim is not None and self.dim in sizes:
            return frozenset(sizes[self.dim])
        return None if self.base is None else frozenset({max(1, self.scale.count(ratios, self.base))})


@dataclass(frozen=True)
class CountLaw:
    """An lr ``branch`` that moves as the ``power``-th power of the count claims its constant rests on: per claim its
    name, its exponent reading (the rule's, per axis its leading term's) and its arguments."""
    branch: Mono
    power: Fraction
    claims: tuple[tuple[str, Mono, tuple[Count, ...]], ...]

    def factors(self, ratios: Mapping[str, Fraction], builds: Builds, what: str) -> list[Factor]:
        """The branch with each claim's reading replaced by each factor its exact count may move by (`_moves`)."""
        from .claims import CLAIMS
        moves = [_moves(CLAIMS[claim], counts, ratios, builds, what) for claim, _, counts in self.claims]
        readings = [(ratios[a], -self.power * reading.get(a)) for _, reading, _ in self.claims for a in reading.axes]
        return [Factor(self.branch, tuple((x, g) for x, g in [*((m, self.power) for m in chosen), *readings]
                                          if x != 1 and g != 0)) for chosen in product(*moves)]

    @property
    def scales(self) -> tuple[Mono, ...]:
        return tuple(m for _, reading, counts in self.claims for m in (reading, *(c.scale for c in counts)))


HELD = (2, 3)       # values a held count of unknown size is read at: its terms' factors must not depend on it


def _moves(claim, counts: tuple[Count, ...], ratios, builds: Builds, what: str) -> list[Fraction]:
    """The factors a count claim's exact value (`Claim.evaluate`'s terms, summed) may move by between ``builds``: at
    every pair of sizes its arguments may execute at. An argument of unknown size must be held between them (else
    refused); its claim's sum then moves between its terms' own factors, which must not depend on the held value (a
    term vanishing at one build only does)."""
    ends = [(c, c.executed(builds.target, builds.target_sizes), c.executed(builds.reference, builds.reference_sizes))
            for c in counts]
    held = [c for c, t, r in ends if t is None or r is None]
    if moved := [c.name for c in held if any(ratios[a] != 1 for a in c.scale.axes)]:
        raise OpenBranchConstants(f"{what}: its {claim.name} count reads {moved}, moving at {dict(ratios)} with no "
                                  "executed size known at both builds, so the factor it moves by is open")
    known = [(c, t, r) for c, t, r in ends if c not in held]

    def terms(sizes, value) -> tuple[Fraction, ...]:
        return claim.evaluate(**{c.name: n for (c, _, _), n in zip(known, sizes)}, **{c.name: value for c in held})
    found = set()
    for target, reference in product(product(*(t for _, t, _ in known)), product(*(r for _, _, r in known))):
        if not held:
            found.add(sum(terms(target, None)) / sum(terms(reference, None)))
            continue
        moves = {tuple(a / b if b else None for a, b in zip(terms(target, v), terms(reference, v))) for v in HELD}
        if len(moves) != 1 or any((t == 0) != (r == 0) for v in HELD for t, r in zip(terms(target, v),
                                                                                      terms(reference, v))):
            raise OpenBranchConstants(f"{what}: its {claim.name} count's terms move with the held "
                                      f"{[c.name for c in held]}, whose executed sizes are unknown, so the factor it "
                                      "moves by is open")
        found.update(m for m in moves.pop() if m is not None)
    return sorted(found)


def monomials(x: Scale) -> tuple[Mono, ...]:
    return (x,) if isinstance(x, Mono) else tuple(dict.fromkeys(m for g in x.groups for m in g))


def _below(a: Factor, b: Factor, ratios: Mapping[str, Fraction]) -> int:
    """The sign of ln(a's factor / b's) at ``ratios``, exactly (`certified.sign_of_log`)."""
    return certified.sign_of_log(a.terms(ratios) + [(x, -g) for x, g in b.terms(ratios)])


def _extreme(factors, ratios, side: int) -> Factor:
    """The factor least (``side`` -1) or greatest (+1), the first of ties."""
    best = factors[0]
    for f in factors[1:]:
        if _below(f, best, ratios) == side:
            best = f
    return best


def limit(x: Scale, ratios) -> Mono:
    """The monomial ``x``'s normal form selects at the branches' own factors at ``ratios``: the branch holding in the
    limit along the move (max over groups of min)."""
    if isinstance(x, Mono):
        return x
    exact = _exact(x, monomials(x), ratios, str(x))
    pick = lambda monos, side: _extreme([Factor(m) for m in monos], exact, side).mono
    return pick([pick(list(g), -1) for g in x.groups], 1)


def _exact(x: Scale, monos, ratios, what: str) -> dict[str, Fraction]:
    """``ratios`` as Fractions on every axis ``monos`` read (``x``: the coefficient they come from, for the refusal)."""
    try:
        return {axis: Fraction(ratios[axis]) for axis in sorted({a for m in monos for a in m.axes})}
    except KeyError as error:
        raise ValueError(f"missing scaling axis {error.args[0]!r}: {what} = {x} reads it") from None


def interval(x: Scale, laws: tuple[CountLaw, ...], ratios, builds: Builds, what: str) -> Rendered:
    """``x`` (an lr or eps) with its count ``laws`` at ``ratios`` between ``builds``: each branch a law moves by its
    law's factors, any other at its own; their safe end and interval."""
    monos = monomials(x)
    exact = _exact(x, monos + tuple(m for law in laws for m in law.scales), ratios, what)
    candidates = list(dict.fromkeys(f for m in monos for f in (
        [f for law in laws if law.branch == m for f in law.factors(exact, builds, what)] or [Factor(m)])))
    low, high = _extreme(candidates, exact, -1), _extreme(candidates, exact, 1)
    if _below(low, high, exact) == 0:
        return Rendered(low, low, high, (), True)
    return Rendered(low, low, high, (SAFE_END,), _below(low, Factor(limit(x, exact)), exact) == 0)


def render(rule, coefficient: str, ratios: Mapping[str, float | Fraction], what: str, strict: bool = False,
           builds: Builds | None = None, lr: Rendered | None = None) -> Rendered:
    """``rule``'s ``coefficient`` (`FIELDS`) at ``ratios`` between ``builds`` (default: ``ratios``' build and the base
    one): an lr or eps at its safe end (`interval`, with the lr's `Rule.count_laws`), a decay following its lr
    (`Rule.decay_slope`) at the lr executed (``lr``: rendered already), any other decay as one branch
    (`exponents.joint`). ``strict``: refused (`OpenBranchConstants`) where that is not one point."""
    found = _rendered(rule, coefficient, ratios, what, builds or Builds(ratios), lr)
    if strict and found.stated:
        low, high = found.bounds(ratios)
        raise OpenBranchConstants(f"{what} = {getattr(rule, coefficient)}: it moves within [{found.low}, "
                                  f"{found.high}] ({low:.6g} to {high:.6g}) at {dict(ratios)}, which the theory "
                                  "leaves open")
    return found


def _rendered(rule, coefficient: str, ratios, what: str, builds: Builds, lr: Rendered | None) -> Rendered:
    value = getattr(rule, coefficient)
    if coefficient != "weight_decay":
        return interval(value, rule.count_laws if coefficient == "lr" else (), ratios, builds, what)
    lr = lr or interval(rule.lr, rule.count_laws, ratios, builds, what)
    offset = None if rule.decay_slope is None else _offset(value, rule.lr, rule.decay_slope)
    if DECAY_STEP_STATIONARITY not in rule.assumes or offset is None:
        if DECAY_STEP_STATIONARITY in rule.assumes and lr.stated:
            raise OpenBranchConstants(f"{what} = {value}: its equilibrium follows an lr executed within [{lr.low}, "
                                      f"{lr.high}], which it is no derived function of")
        m = Factor(joint(value, ratios, what))
        return Rendered(m, m, m, (), True)
    slope = rule.decay_slope
    _exact(value, monomials(value), ratios, what)
    low, high = (lr.low, lr.high) if slope >= 0 else (lr.high, lr.low)
    return Rendered(lr.value.affine(slope, offset), low.affine(slope, offset), high.affine(slope, offset), lr.stated,
                    lr.limit)


def why(r: Rendered, what: str) -> str:
    """What ``r`` executes, for a record: the safe end of its interval, and whether it is the limit's branch."""
    past = "" if r.limit else "; not the branch that holds in the limit along this move"
    return f"{what} executed at {r.value}, the safe end of its interval [{r.low}, {r.high}]{past}"


def is_count_law(claim) -> bool:
    """Whether a claim is a count law an lr's constant rests on: a power-1 sum of terms counting positions."""
    return claim.power == 1 and claim.terms_kind == "identity" and "positions" in claim.counts


def _offset(wd: Scale, lr: Scale, slope: Fraction) -> Mono | None:
    """The monomial k with ``wd`` = ``slope`` lr + k as scales (every build, branch by branch), else None."""
    found = {w - m * slope for w in monomials(wd) for m in monomials(lr)} if isinstance(wd, (Mono, Envelope)) else ()
    return next((k for k in found if lr * slope + k == wd), None)


def decay_slope(weight_decay, r, lr: Scale, wd: Scale, final_lr: Scale) -> Fraction | None:
    """How the decay moves with its lr, in exponents: the decay rule ``weight_decay(r, lr)`` probed with the lr and
    the step it reads at mu moved together (the step is linear in the lr: `weight_decay_equilibrium`). ``wd`` and
    ``final_lr``, after the schedule factors they share, must stay that slope apart plus a monomial (`_offset`). None
    where the probe moves it by no one power."""
    if not isinstance(lr, (Mono, Envelope)) or not isinstance(final_lr, (Mono, Envelope)):
        return None
    probe = Mono.of(**{PROBE: 1})
    moved = weight_decay(replace(r, mu=r.mu + probe), lr + probe)
    if not isinstance(moved, (Mono, Envelope)):
        return None
    slopes = {m.get(PROBE) for m in monomials(moved)}
    if len(slopes) != 1:
        return None
    (slope,) = slopes
    return slope if moved == weight_decay(r, lr) + probe * slope and _offset(wd, final_lr, slope) is not None else None


def _translation(derived: Scale, lr: Scale) -> Mono | None:
    """The one monomial ``lr`` is ``derived`` times branch by branch (a schedule factor), else None."""
    ds, ls = monomials(derived), monomials(lr)
    offset = ls[0] - ds[0]
    return offset if len(ds) == len(ls) and {m + offset for m in ds} == set(ls) else None


def _claim_counts(claim, inputs, counts) -> tuple[str, Mono, tuple[Count, ...]]:
    """A count claim read at ``inputs`` as (its name, its reading: per axis its terms' largest exponent, its
    arguments), each argument's base and dim the op's ``counts``' (`BaseCount`; a bound, a cap on the count, gives
    neither: the count is unknown below it)."""
    args = dict(inputs)

    def count(name):
        b = next((b for b in counts if b.reads(name, args[name])), None)
        exact = b is not None and not b.bound
        base = b.base if exact and isinstance(b.base, int) and not isinstance(b.base, bool) else None
        return Count(name, args[name], base, b.dim if exact else None)
    exponents = [sum((args[n] * c for n, c in term), Mono()) for term in claim.terms]
    axes = sorted({a for m in exponents for a in m.axes})
    return (claim.name, Mono.from_dict({a: max(m.get(a) for m in exponents) for a in axes}),
            tuple(count(name) for name in claim.counts))


def count_laws(d, optimizer, name: str, rule) -> tuple[CountLaw, ...]:
    """``rule``'s lr branches and the count laws their constants rest on: per use, the count claims its rules read
    (`Derivation.count_reads`), each branch moving as its own part's power of P_eff (`rules.update_gains`, coherent and
    own, probed): the sign pair's (`finite_width.sign_branches` on the derivation's lr, `Optimizer.lr`, carried through
    the rule's schedule factor); a single branch, the part its whole gain is; else every part, a superset whose safe
    end may lie below the tight one."""
    from . import finite_width, primitives
    from .claims import CLAIMS
    from .rules import update_gains
    lr = rule.lr
    uses = [(op, reads) for op in d.graph.ops if op.param is not None and op.param.name == name
            if (reads := d.count_reads.get(op.output.name))]
    if not isinstance(lr, (Mono, Envelope)) or not uses:
        return ()
    r = d.params[name]
    how = optimizer.structure_for(r.param, r.geometry)
    fi, fo, rank = r.geometry.read_fan_in, r.param.fan_out, optimizer.rank_for(r.param, r.geometry)
    derived = optimizer.lr(r, rule.multiplier)
    offset = _translation(derived, lr) if isinstance(derived, (Mono, Envelope)) else None
    found = None if offset is None or isinstance(lr, Mono) else finite_width.sign_branches(d, name, derived)
    pair = None if found is None else tuple(m + offset for m in found)
    probe = Mono.of(**{PROBE: 1})

    def part(kind, at):
        gains = update_gains(fi, fo, how, positions=at, rank=rank, part=kind)
        return gains[0] if gains else None
    laws = []
    for op, reads in uses:
        counts = primitives.of(op).base_counts(op, d.graph)
        claims = tuple(dict.fromkeys(_claim_counts(CLAIMS[claim], inputs, counts) for claim, inputs in reads))
        positions = op.attrs.get("action_positions", op.attrs.get("positions")) or Mono()
        whole = update_gains(fi, fo, how, positions=positions, rank=rank)
        powers = {}
        for kind in ("coherent", "own"):
            if (here := part(kind, positions)) is not None:
                shift = part(kind, positions + probe) - here
                if set(shift.axes) - {PROBE}:
                    raise ValueError(f"{name}: its {kind} gain moves off P_eff's own power: {shift}")
                powers[kind] = -shift.get(PROBE)
        for m in monomials(lr):
            if pair is not None:
                kinds = ("coherent",) if m == pair[0] else ("own",)
            elif isinstance(lr, Mono) and len(whole) == 1:
                kinds = tuple(k for k in powers if part(k, positions) == whole[0]) or tuple(powers)
            else:
                kinds = tuple(powers)
            laws += [CountLaw(m, powers[k], claims) for k in kinds if powers.get(k)]
    return tuple(dict.fromkeys(laws))


def variants(rule, branch: Mono, ratios, builds: Builds | None = None) -> tuple[Factor, ...]:
    """``branch`` of ``rule``'s lr at ``ratios`` moved by each count law it rests on (`CountLaw.factors`), or itself."""
    what = f"{rule.param}.lr"
    exact = _exact(rule.lr, (branch, *(m for law in rule.count_laws for m in law.scales)), ratios, what)
    return tuple(f for law in rule.count_laws if law.branch == branch
                 for f in law.factors(exact, builds or Builds(ratios), what)) or (Factor(branch),)
