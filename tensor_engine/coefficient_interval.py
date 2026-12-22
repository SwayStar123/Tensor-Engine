"""An lr's transfer between two builds where a branch's constant rests on a count law: its interval and safe end.

A count law is a power-1 claim whose terms add and count positions (`is_count_law`; a routed member's
P_eff = M = 1 + n q, claims.ROUTED_EFFECTIVE_POSITIONS). Its exponent reading keeps, per axis, the leading term; the
dropped term's constant is a count (n q = 16 at the MoE case's base), not O(1), so between two builds the count moves
by a factor between its terms' own factors (a positive sum's ratio is a weighted mean of its terms' ratios), and an lr
branch resting on it as M^power moves within those factors to that power. The safe end is the smallest factor of any
branch: the stable side, a step no larger than the one that keeps the update Theta(1). Which end holds needs the count
at both builds (P per step), which no rule reads: it is stated (`SAFE_END`), not decided. A decay at its step-stationary
equilibrium follows the lr executed through its rule's own slope (`decay_slope`)."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import product
from math import lcm, log, prod

from .assumptions import DECAY_STEP_STATIONARITY
from .errors import OpenBranchConstants
from .exponents import Envelope, Mono, Scale, joint

PROBE = ":lr_probe"     # a probe of how a gain or decay moves with P_eff or the lr (`RESERVED_AXIS_PREFIXES`)


def is_count_law(claim) -> bool:
    """Whether ``claim`` is a count law an lr's constant can rest on: a power-1 sum of terms counting positions."""
    return claim.power == 1 and claim.terms_kind == "identity" and "positions" in claim.counts


@dataclass(frozen=True)
class CountLaw:
    """An lr ``branch`` moving as the ``power``-th power of count claims: per claim, its name, its exponent reading
    (per axis its leading term's) and its terms' exponents."""
    branch: Mono
    power: Fraction
    claims: tuple[tuple[str, Mono, tuple[Mono, ...]], ...]

    def variants(self) -> tuple[Mono, ...]:
        """The branch with each claim's reading replaced by one of its terms (every choice): the monomials whose
        factors bound the branch's between any two builds."""
        return tuple(self.branch + sum(((term - reading) * self.power
                                        for (_, reading, _), term in zip(self.claims, chosen)), Mono())
                     for chosen in product(*(terms for _, _, terms in self.claims)))


def _sign(a: Mono, b: Mono, ratios: Mapping[str, Fraction]) -> int:
    """The sign of ln(a / b) at ``ratios``, exactly: prod r^(D (a - b)) against 1, D the exponents' denominators'
    lcm."""
    differences = {axis: a.get(axis) - b.get(axis) for axis in ratios}
    common = lcm(*(d.denominator for d in differences.values()))
    value = prod((ratios[axis] ** int(d * common) for axis, d in differences.items()), start=Fraction(1))
    return (value > 1) - (value < 1)


def _monomials(x: Scale) -> tuple[Mono, ...]:
    return (x,) if isinstance(x, Mono) else tuple(dict.fromkeys(m for g in x.groups for m in g))


@dataclass(frozen=True)
class Rendered:
    """An lr at one build over the base: the branch executed (``low``, its safe end) and the interval's top."""
    low: Mono
    high: Mono


def interval(lr: Scale, laws: tuple[CountLaw, ...], ratios: Mapping[str, float | Fraction], what: str
             ) -> Rendered | None:
    """``lr``'s interval at ``ratios`` where its count ``laws`` move it apart from its branches' common factor (None:
    no law moves it, or its own branches move apart, which `exponents.joint` refuses as before)."""
    monos = _monomials(lr)
    candidates = tuple(dict.fromkeys(v for m in monos for v in (
        [v for law in laws if law.branch == m for v in law.variants()] or [m])))
    axes = sorted({a for m in candidates for a in m.axes})
    try:
        exact = {axis: Fraction(ratios[axis]) for axis in axes}
    except KeyError as error:
        raise ValueError(f"missing scaling axis {error.args[0]!r}: {what} = {lr} reads it") from None
    if len(monos) > 1 and any(_sign(monos[0], m, exact) for m in monos[1:]):
        return None
    low = high = candidates[0]
    for m in candidates[1:]:
        low = m if _sign(m, low, exact) < 0 else low
        high = m if _sign(m, high, exact) > 0 else high
    return None if _sign(low, high, exact) == 0 else Rendered(low, high)


def render(rule, coefficient: str, ratios: Mapping[str, float | Fraction], what: str,
           moving: Callable = joint) -> Scale:
    """``rule``'s ``coefficient`` at ``ratios`` as executed: an lr at the safe end of its count laws' interval, a decay
    at its step-stationary equilibrium following that lr (`Rule.decay_slope`; refused where it has no slope), else
    ``moving``'s reading. A followed decay's monomial is its value at ``ratios`` only."""
    value = getattr(rule, coefficient)
    if coefficient not in ("lr", "weight_decay") or not rule.count_laws:
        return moving(value, ratios, what)
    found = interval(rule.lr, rule.count_laws, ratios, f"{rule.param}.lr")
    if found is None:
        return moving(value, ratios, what)
    if coefficient == "lr":
        return found.low
    if rule.decay_slope is None:
        if DECAY_STEP_STATIONARITY in rule.assumes:
            raise OpenBranchConstants(f"{what} = {value}: its equilibrium follows an lr executed within [{found.low}, "
                                      f"{found.high}] at {dict(ratios)}, which it is no derived function of")
        return moving(value, ratios, what)
    return joint(value, ratios, what) + (found.low - joint(rule.lr, ratios, what)) * rule.decay_slope


def spread(rule, ratios: Mapping[str, float | Fraction]) -> float:
    """ln(low / high) of ``rule``'s lr at ``ratios`` (0: one point): how far below its interval's top it executes."""
    found = None if not rule.count_laws else interval(rule.lr, rule.count_laws, ratios, f"{rule.param}.lr")
    return 0.0 if found is None else sum(float(found.low.get(a) - found.high.get(a)) * log(float(ratios[a]))
                                         for a in {*found.low.axes, *found.high.axes})


def decay_slope(weight_decay: Callable, r, lr: Scale, wd: Scale | None) -> Fraction | None:
    """How the decay moves with its lr, in exponents: ``weight_decay(r, lr)`` with the lr and the step it reads at mu
    moved together (the step is linear in the lr: `weight_decay_equilibrium`), one power for every branch; None where
    the probe moves it by no one power."""
    if wd is None or not isinstance(lr, (Mono, Envelope)):
        return None
    probe = Mono.of(**{PROBE: 1})
    moved = weight_decay(replace(r, mu=r.mu + probe), lr + probe)
    if not isinstance(moved, (Mono, Envelope)):
        return None
    slopes = {m.get(PROBE) for m in _monomials(moved)}
    if len(slopes) != 1:
        return None
    (slope,) = slopes
    return slope if moved == wd + probe * slope else None


def _claim_terms(claim, inputs) -> tuple[str, Mono, tuple[Mono, ...]]:
    """A count claim read at ``inputs``: (its name, its reading: per axis its terms' largest exponent, its terms)."""
    args = dict(inputs)
    terms = tuple(sum((args[n] * c for n, c in term), Mono()) for term in claim.terms)
    axes = sorted({a for m in terms for a in m.axes})
    return claim.name, Mono.from_dict({a: max(m.get(a) for m in terms) for a in axes}), terms


def count_laws(d, optimizer, name: str, rule) -> tuple[CountLaw, ...]:
    """``rule``'s lr branches and the count laws their constants rest on: per use, the count claims its rules read
    (`Derivation.count_reads`), each branch moving as its own part's power of P_eff (`rules.update_gains`, coherent and
    own, probed): of the sign pair's branches (`finite_width.sign_branches`) each its part's; a single branch, the part
    its whole gain is; else every part, a superset whose safe end may lie below the tight one."""
    from . import finite_width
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
    pair = None if isinstance(lr, Mono) else finite_width.sign_branches(d, name, lr)
    probe = Mono.of(**{PROBE: 1})

    def part(kind, at):
        gains = update_gains(fi, fo, how, positions=at, rank=rank, part=kind)
        return gains[0] if gains else None
    laws = []
    for op, reads in uses:
        claims = tuple(dict.fromkeys(_claim_terms(CLAIMS[claim], inputs) for claim, inputs in reads))
        positions = op.attrs.get("action_positions", op.attrs.get("positions")) or Mono()
        whole = update_gains(fi, fo, how, positions=positions, rank=rank)
        powers = {}
        for kind in ("coherent", "own"):
            if (here := part(kind, positions)) is not None:
                shift = part(kind, positions + probe) - here
                if set(shift.axes) - {PROBE}:
                    raise ValueError(f"{name}: its {kind} gain moves off P_eff's own power: {shift}")
                powers[kind] = -shift.get(PROBE)
        for m in _monomials(lr):
            if pair is not None:
                kinds = ("coherent",) if m == pair[0] else ("own",)
            elif isinstance(lr, Mono) and len(whole) == 1:
                kinds = tuple(k for k in powers if part(k, positions) == whole[0]) or tuple(powers)
            else:
                kinds = tuple(powers)
            laws += [CountLaw(m, powers[k], claims) for k in kinds if powers.get(k)]
    return tuple(dict.fromkeys(laws))
