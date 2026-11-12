"""Exchange certificates: an exchange midpoint (`solve._order_choices`) trains exactly as every order's maximal point.

Each order's point must differ from the midpoint by an exact loss rescaling resting on nothing and moving no stream,
with every rule the midpoint's moved by that law (`rescaling.moved_rule`) and each moved parameter's step covariant by
its transform's declared homogeneity (`calculus.Transform.homogeneity`): then it is a gauge over real arithmetic.
Finite-precision trajectory equality retains `exchange execution arithmetic`; execution tests are validation only.
"""
from __future__ import annotations

from dataclasses import dataclass

from .assumptions import EXCHANGE_EXECUTION_ARITHMETIC, Decision, Stated
from .calculus import update_descriptors
from .errors import DerivationError
from .exponents import ONE, Mono
from .parameterization import parameterize, refusal
from .rescaling import moved_rule
from .solve import Derivation, Exchange, decide, derive_uncertified, exchange_orders, rescalings

COEFFICIENTS = ("multiplier", "init_std", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")


@dataclass(frozen=True)
class Certificate:
    """The exchange of ``params`` certified for the updates ``descriptors`` (`update_descriptors`): rules rendered under
    other updates state ``stated`` again (`parameterize`)."""
    params: tuple[str, ...]
    descriptors: dict
    stated: Stated


def order_point(d: Derivation, optimizer, assumptions, init_independent_of, init, exchange: Exchange,
                order: int) -> Derivation:
    """``d``'s derivation (`derive_for` with its arguments) with ``exchange`` fixed at the ``order``-th order's
    maximal point instead of the mean."""
    token = exchange_orders.set({exchange.params: order})
    try:
        return derive_uncertified(d.source, optimizer, assumptions, init_independent_of, init)
    finally:
        exchange_orders.reset(token)


def certify(d: Derivation, optimizer, assumptions, init_independent_of, init) -> None:
    """Drop each of ``d.exchanges``' statements a `Certificate` shows is a gauge choice, recording the certificate, and
    why each other is not certified (`Derivation.uncertified_exchanges`)."""
    pending = [e for e in d.exchanges if e.stated in d.stated]
    if not pending:
        return
    if (error := refusal(d, optimizer)) is not None:
        d.uncertified_exchanges = {e.params: f"the midpoint renders no rules: {error}" for e in pending}
        return
    rules = parameterize(d, optimizer)
    laws = rescalings(d.graph)
    for exchange in pending:
        why = None
        for order in range(exchange.orders):
            try:
                other = order_point(d, optimizer, assumptions, init_independent_of, init, exchange, order)
            except DerivationError as error:
                why = f"order {order}'s point is not derived: {error}"
            else:
                why = _departure(d, rules, laws, other, optimizer, exchange)
            if why is not None:
                break
        if why is None:
            d.stated = tuple(dict.fromkeys((*[s for s in d.stated if s != exchange.stated],
                                           EXCHANGE_EXECUTION_ARITHMETIC)))
            decide(d, exchange.stated, Decision.DERIVED, f"{', '.join(exchange.params)}: every order's point is the "
                   "midpoint moved by an exact loss rescaling its steps are covariant with over real arithmetic "
                   "(`exchange.certify`); trajectory equality in floating point keeps "
                   f"`{EXCHANGE_EXECUTION_ARITHMETIC.name}`")
            d.exchange_certificates += (Certificate(exchange.params, update_descriptors(optimizer, d.params),
                                                    exchange.stated),)
        else:
            d.uncertified_exchanges[exchange.params] = why


def _departure(d: Derivation, rules: dict, laws, other: Derivation, optimizer, exchange: Exchange) -> str | None:
    """Why ``other`` may not train as ``d`` does (None: it does)."""
    shift = _moved_scales(d, other)
    if shift is None or not set(shift) <= set(exchange.params):
        return "its scales do not move as one rescaling of the exchanged parameters"
    if not laws.exact(shift) or laws.moves_stream(shift) or laws.rests_on(shift):
        return f"its move {shift} is no exact, stream-preserving, unconditional loss rescaling"
    if (error := refusal(other, optimizer)) is not None:
        return f"it renders no rules: {error}"
    moved = parameterize(other, optimizer)
    if moved.keys() != rules.keys():
        return "it rules other parameters"
    for name, rule in rules.items():
        expected = {f: getattr(rule, f) for f in COEFFICIENTS}
        if name in shift:
            if not _covariant(optimizer, d.params[name]) or not all(isinstance(v, Mono | None)
                                                                    for v in expected.values()):
                return f"{name}'s step is not covariant with its weight by its declared homogeneity"
            expected = moved_rule(rule, shift[name], optimizer, d.params[name])
        if any(getattr(moved[name], f) != expected[f] for f in COEFFICIENTS):
            return f"{name}'s rule is not the midpoint's moved by its rescaling"
    return None


def _moved_scales(d: Derivation, other: Derivation) -> dict[str, Mono] | None:
    """Each parameter's one scale move from ``d`` to ``other`` (its init, update and grown part together), the moved
    ones only; None where the multipliers, the numeric attributes or a parameter's parts do not move as one."""
    if other.factors != d.factors or other.numeric_scales != d.numeric_scales or other.scales.keys() != d.scales.keys():
        return None
    shift = {}
    for name, s in d.scales.items():
        pairs = [(a, getattr(other.scales[name], part)) for part, a in
                 (("sigma", s.sigma), ("mu", s.mu), ("grown", s.grown))]
        if any((a is None) != (b is None) for a, b in pairs):
            return None
        moves = {b - a for a, b in pairs if a is not None}
        if len(moves) > 1 or not all(isinstance(m, Mono) for m in moves):
            return None
        if moves - {ONE}:
            shift[name] = moves.pop()
    return shift


def _covariant(optimizer, r) -> bool:
    """Whether the parameter's real update formula moves exactly with its weight as `rescaling.moved_rule`
    reads it: its declared homogeneity (`Optimizer.homogeneity_for`) has the gradient degree and damped grade of its
    noise powers, and weight degree 1 for a weight-relative step (0 else)."""
    declared = optimizer.homogeneity_for(r.param, r.geometry)
    degree, damped = optimizer.noise_powers(r.param, r.geometry)
    relative = optimizer.transform_for(r.param, r.geometry).weight_relative
    return declared is not None and (declared.gradient, declared.weight, declared.damped) == (degree, int(relative),
                                                                                              damped)
