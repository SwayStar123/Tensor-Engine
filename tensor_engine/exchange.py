"""Exchange certificates: an exchange midpoint (`solve._order_choices`) trains exactly as every order's maximal point.

Each order's point must differ from the midpoint by an exact loss rescaling resting on nothing and moving no stream,
with every rule the midpoint's moved by that law (`rescaling.moved_rule`) and each moved parameter's step covariant:
then it is a gauge. Both covariance checks are required: the symbolic one is exact on the declared grades, the executed
one samples the shipped step.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

from .assumptions import Stated
from .calculus import Transform, update_descriptors
from .errors import DerivationError
from .exponents import ONE, Envelope, Mono
from .grades import Expression
from .parameterization import parameterize, refusal
from .rescaling import moved_rule
from .solve import Derivation, Exchange, derive_uncertified, exchange_orders, rescalings

COEFFICIENTS = ("multiplier", "init_std", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")
SCALES = (0.5, 2.0, 3.0)        # the weight moves `_covariant` executes
GRADIENT_SCALES = tuple(10.0 ** k for k in range(-6, 6, 2))     # each step's gradient size (entries 1e-3 to 1e3 of it)
BASE = {"lr": 1e-2, "eps": 1e-3, "weight_decay": 0.1, "betas": (0.9, 0.99)}     # the base constants it renders
TOLERANCE = 1e-9        # float64 roundoff of a few steps, relative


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
            d.stated = tuple(s for s in d.stated if s != exchange.stated)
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
            if not _graded_step(optimizer, d.params[name]) or not all(isinstance(v, Mono | None)
                                                                      for v in expected.values()):
                return f"{name}'s step is not covariant with its weight by its declared grades"
            expected = moved_rule(rule, shift[name], optimizer, d.params[name])
        if any(getattr(moved[name], f) != expected[f] for f in COEFFICIENTS):
            return f"{name}'s rule is not the midpoint's moved by its rescaling"
        if name in shift and not _covariant(d.graph, rules, moved, name, shift[name], optimizer):
            return f"{name}'s step is not covariant with its weight when executed"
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


def _graded_step(optimizer, r) -> bool:
    """Whether the parameter's declared step moves exactly with a rescaling of its weight as `rescaling.moved_rule` reads
    it: no manifold, clip or gradient-coupled L2; its step and damped quantities each of one grade (`grades`). A clip
    anywhere in its transform refuses, even under a wrapper that divides the step's RMS out: its state may hold the
    clipped steps."""
    param, geometry = r.param, r.geometry
    transform = optimizer.transform_for(param, geometry)
    if optimizer.manifold_for(param, geometry) is not None or any(t.clip_premise is not None for t in _parts(transform)) \
            or optimizer.gradient_coupled_l2_for(param, geometry):
        return False
    output, damping = optimizer.records_for(param, geometry)
    degree, damped = optimizer.noise_powers(param, geometry)
    if not _graded(output, degree, 1 if transform.weight_relative else 0):
        return False
    if damping is None or damped is None:
        return damping is None and damped is None
    return all(_graded(quantity, damped, 0) for quantity in damping)


def _parts(transform: Transform):
    """``transform`` and every transform its fields hold, recursively."""
    yield transform
    for f in fields(transform):
        if isinstance(part := getattr(transform, f.name), Transform):
            yield from _parts(part)


def _graded(expression: Expression, gradient, weight) -> bool:
    return expression.homogeneous and expression.grade.gradient == gradient and expression.grade.weight == weight


def _covariant(graph, rules: dict, moved: dict, name: str, m: Mono, optimizer) -> bool:
    """Whether ``name``'s executed step (`torch_bridge.param_groups` run by `EngineOptimizer`: its transform with every
    wrapper and its state, its manifold and weight decay) under ``moved``'s rules, from its init moved by m on the
    gradients moved by m^-1, moves the weight by m at every step it takes under ``rules``: at sizes where m is each of
    `SCALES`, on gradients whose sizes span `GRADIENT_SCALES` (sampled: a constant outside them goes unseen)."""
    axes = {a for rule in (rules[name], moved[name]) for f in COEFFICIENTS
            if isinstance(v := getattr(rule, f), Mono | Envelope) for a in v.axes}
    for ratios in _sizes(m, axes):
        s = m.value(ratios)
        base = _trajectory(graph, rules, name, optimizer, ratios, 1.0)
        scaled = _trajectory(graph, moved, name, optimizer, ratios, s)
        if base is None or scaled is None:
            return False
        pairs = [(base[0], scaled[0])] + [(b1 - b0, s1 - s0) for b0, b1, s0, s1 in
                                          zip(base, base[1:], scaled, scaled[1:])]
        if any(not (s * b - c).norm() <= TOLERANCE * (s * b).norm() for b, c in pairs):
            return False
    return True


def _sizes(m: Mono, axes: set) -> list[dict[str, float]]:
    """Ratios of ``axes`` and m's (each at 2 unless set) where m is each of `SCALES`: along m's own exponents and,
    for an m of several axes, along each axis alone."""
    exponents = {a: float(m.get(a)) for a in m.axes}
    rays = [exponents] + ([{a: e} for a, e in exponents.items()] if len(exponents) > 1 else [])
    sizes = []
    for ray in rays:
        norm = sum(e * e for e in ray.values())
        sizes += [{**dict.fromkeys(axes | set(exponents), 2.0), **{a: s ** (e / norm) for a, e in ray.items()}}
                  for s in SCALES]
    return sizes


def _trajectory(graph, rules: dict, name: str, optimizer, ratios: dict, scale: float):
    """``name``'s weight, and after each step its group takes, both rendered from ``rules`` at ``ratios`` and `BASE`
    (float64), on random gradients of each of the `GRADIENT_SCALES` sizes over ``scale``; None where the rules render
    no group."""
    import torch    # (only a certificate executes steps: deriving imports no torch)
    from .torch_bridge import param_groups
    from .torch_optim import EngineOptimizer
    rule = rules[name]
    generator = torch.Generator().manual_seed(0)
    shape = [3 + i for i in range(len(graph.params[name].shape))]
    init = 0.0 if rule.init_std is None else rule.init_std.value(ratios)
    weight = torch.nn.Parameter(torch.randn(shape, generator=generator, dtype=torch.float64) * init)
    try:
        groups = param_groups({name: weight}, rules, ratios, BASE["lr"], BASE["eps"], base_betas=BASE["betas"],
                              optimizer=optimizer, graph=graph, base_weight_decay=BASE["weight_decay"])
    except (ValueError, NotImplementedError):
        return None
    path = [weight.detach().clone()]
    if groups:
        step = EngineOptimizer(groups)
        for size in GRADIENT_SCALES:
            magnitudes = 10.0 ** (6 * torch.rand(shape, generator=generator, dtype=torch.float64) - 3)
            signs = torch.randint(0, 2, shape, generator=generator).to(torch.float64) * 2 - 1
            weight.grad = size * signs * magnitudes / scale
            step.step()
            path.append(weight.detach().clone())
    return path
