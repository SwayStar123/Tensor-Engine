"""Seeded escape: a state unstable with per-step log growth lambda, seeded at relative size s, reaches relative size c
after ln(c/s)/lambda steps. Exact arithmetic never seeds a symmetric state (identical copies stay identical under a
deterministic, permutation-equivariant order); reordered reductions (atomics) and stochastic rounding do, at the sizes
derived here. lambda is the growth of a factor pair's symmetric saddle: the unstable eigenvalue of its mode Hessian
[[y, x], [x, 0]] (`blocks`; with no curvature block, onset's two-factor `linearized_log_growth_factor`) under heavy
ball and decoupled decay (`momentum_log_growth`), whose O(1) constants are task statistics; this module checks the
pair's structure and gives the exponents of its blocks, of lambda and of the seed.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from fractions import Fraction
from typing import Callable, Mapping

from . import certified
from .assumptions import (PAIR_SADDLE, PATH_CURVATURE, ROUNDING_POSITION, GradientScale, Stated,
                          seeded_coupling_attained)
from .claims.core import Bounds
from .copies import computed, exact_axes
from .errors import DerivationError, LimitRefusal
from .exponents import ONE, Mono, Scale, is_mono, mono_max, mono_min
from .graph import Graph, Op, total_size
from .param_geometry import LOOKUP_ENCODINGS, is_lookup_input, lookup_ids, op_share, sequence_uses, use_terms
from .parameterization import Rule, parameterize
from .primitives import of
from .primitives.base import backward_cuts
from .primitives.route import SELECTION_ATTRS
from .provenance import backward_regimes_at
from .solve import Derivation, path_change, state
from .tp.spaces import index_spaces, param_spaces

BENFORD_INVERSE_SQUARE = 3 / (8 * math.log(2))   # E[1/m^2] for a log-uniform significand m in [1, 2)


def escape_steps(log_growth: float, seed: float, threshold: float = 1.0, *, reseeded: bool = False) -> float:
    """Steps for a mode growing by exp(log_growth) per step from relative size ``seed`` to ``threshold``.
    ``reseeded``: an independent seed of the same RMS size enters at step 0 and after every step (rounding at each
    step), so after t steps (t + 1 seeds) the RMS is seed exp(lambda t) / sqrt(1 - exp(-2 lambda)) for large t;
    counting t seeds (none at step 0) it is exp(-lambda) of that, one step later."""
    if not (math.isfinite(log_growth) and log_growth > 0):
        raise ValueError("seeded escape needs a positive finite log growth")
    if not 0 < seed < threshold:
        raise ValueError("seeded escape needs 0 < seed < threshold")
    if reseeded:
        seed /= math.sqrt(-math.expm1(-2 * log_growth))
    return math.log(threshold / seed) / log_growth


def momentum_log_growth(log_growth: float, beta: float, decay: float = 0.0) -> float:
    """`growth_log` at x = e^log_growth - 1: x - (1 - beta) decay is 0 only at log_growth = decay = 0 (else x is
    transcendental, Lindemann)."""
    if not 0 <= beta < 1:
        raise ValueError("heavy-ball momentum needs 0 <= beta < 1")
    if not 0 <= decay < 1:
        raise ValueError("decoupled decay needs 0 <= lr wd < 1")
    if not log_growth >= 0:
        raise ValueError("a GD growth factor 1 + x needs x >= 0")
    if log_growth == decay == 0:
        return 0.0
    g = Fraction(log_growth)
    return growth_log(lambda a: a.sub(a.exp(a.value(g)), a.value(Fraction(1))), _exact(1 - Fraction(beta)),
                      _exact(Fraction(decay)))


def _exact(q: Fraction) -> Callable:
    return lambda a: a.value(q)


def _inverse(terms: list[certified.Term]) -> list[certified.Term]:
    return [(v, -g) for v, g in terms]


def growth_log(x: Callable, e: Callable, c: Callable) -> float:
    """The log of the GD growth factor 1 + x (x >= 0; x, e, c: `certified` enclosures) under heavy ball (m <- beta m
    + g, step -lr m, e = 1 - beta) and decoupled decay (both factors times 1 - c per step, c = lr wd): the larger
    modulus of the roots of z^2 - s z + beta (1 - c), s = 1 + beta + x - c > 0, which is max((s + sqrt(max(D, 0))) / 2,
    sqrt(beta (1 - c))) for the discriminant D (both roots positive, or a conjugate pair): no branch on D's sign. It
    grows iff d = x - e c > 0 (`EscapeScaling.growth`); the caller decides d != 0 exactly (at d = 0 the log is 0)."""
    one, half = Fraction(1), Fraction(1, 2)

    def lift(a):        # the larger modulus less 1
        xa, ea, ca = x(a), e(a), c(a)
        y = a.sub(xa, a.add(ea, ca))
        low, high = a.add(a.mul(y, y), a.mul(a.value(Fraction(4)), a.sub(xa, a.mul(ea, ca))))
        real = a.mul(a.value(half), a.add(y, a.sqrt((low, max(high, 0)))))     # `sqrt` clamps the low end
        pair = a.sub(a.sqrt(a.mul(a.sub(a.value(one), ea), a.sub(a.value(one), ca))), a.value(one))
        return max(real[0], pair[0]), max(real[1], pair[1])
    return certified.nearest(lambda a: a.log1p(lift(a)))


def reordered_sum_seed(u: float, terms: int, coherent: bool) -> float:
    """Upper estimate of the RMS relative difference between two random orders of a recursive round-to-nearest sum of
    ``terms`` addends, relative to the sum's own scale (K mu if ``coherent``, else sqrt(K) sigma):
    2 kappa u^2 sum_k E S_k^2 / E S_K^2, kappa = E[1/m^2] / 3, ~0.35 sqrt(K) u and ~0.42 sqrt(K) u. The two orders'
    errors are treated as independent, so the measured ratio is 0.70-0.97 of this on float32 sums, with the same K^(1/2)
    (`tests/test_seeded.py`, `test_shuffled_escape_shift_is_the_reduction_seed_ratio`)."""
    if terms < 2:
        raise ValueError("a reordered sum needs at least two terms")
    k = terms
    partial = (k * (k + 1) * (2 * k + 1) / 6 - 1) / k ** 2 if coherent else (k * (k + 1) / 2 - 1) / k
    return u * math.sqrt(2 * BENFORD_INVERSE_SQUARE / 3 * partial)


def stochastic_rounding_seed(u: float) -> float:
    """RMS relative difference between two independent stochastic roundings of one value: u / sqrt(2 ln 2)."""
    return u / math.sqrt(2 * math.log(2))


class NotAPair(ValueError):
    """Two parameters whose uses do not form a `pair_path`: a structural outcome, not a refusal."""


def _use(graph: Graph, name: str) -> Op:
    ops = [op for op in graph.ops if op.param is not None and op.param.name == name]
    if not ops:
        raise ValueError(f"{name}: no op uses this parameter")
    if len(ops) != 1:
        raise DerivationError(f"{name}: a seeded escape needs a parameter with one use, found {len(ops)}")
    return ops[0]


def _between(op: Op, i: int) -> str | None:
    """Why ``op`` cannot sit between a pair's factors on its input ``i`` (None: it can)."""
    if backward_cuts(op)[0][i]:
        return "stops the gradient"
    if of(op).stream_role is not None:
        return "enters the depth-repeated stream, whose other blocks feed back into the mode"
    return "trains" if op.param is not None and op.param.trainable else None


def pair_path(graph: Graph, left: str, right: str) -> list[tuple[Op, int]]:
    """The ops between a pair's factors that reach ``right``, each with the input it is reached through, in graph
    order. Raises `NotAPair` unless both factors' ops are linear in their parameter and ``right``'s in the input reached
    (`Primitive.linear_inputs`: no second derivative in either factor) and ``left``'s output reaches the loss only
    through ``right``'s input, each op on the way passing the gradient (`backward_zero`), training no parameter (the
    two uses are consecutive), staying off a depth-repeated stream and reached through one input. The ops may be
    nonlinear (an activation, a norm, a frozen bias): their curvature is the mode's diagonal block (`blocks`)."""
    first, last = _use(graph, left), _use(graph, right)
    for op in (first, last):
        if "param" not in of(op).linear_inputs(op):
            raise NotAPair(f"not a pair: {op.param.name}'s {op.kind} is not linear in its parameter")
    consumers: dict[str, list[tuple[Op, int]]] = {}
    for op in graph.ops:
        for i, t in enumerate(op.inputs):
            consumers.setdefault(t.name, []).append((op, i))
    loss = {t.name for t in graph.loss_inputs}
    todo, reached, between = [first.output], False, {}
    while todo:
        t = todo.pop()
        if t.name in loss:
            raise NotAPair(f"not a pair: {left} reaches the loss at {t.name} without passing through {right}")
        for op, i in consumers.get(t.name, []):
            if op is last:
                if i not in of(op).linear_inputs(op):
                    raise NotAPair(f"not a pair: {right}'s {op.kind} is not linear in input {i}")
                reached = True
                continue
            why = _between(op, i)
            if id(op) in between and between[id(op)][1] != i:
                why = "is reached through two of its inputs"
            if why:
                raise NotAPair(f"not a pair: {op.output.name} ({op.kind}) after {left} {why}")
            if id(op) not in between:
                between[id(op)] = (op, i)
                todo.append(op.output)
    if not reached:
        raise NotAPair(f"not a pair: {left}'s output does not reach {right}")
    reaching = {t.name for t in last.inputs}        # drop dead-end branches: they never feed the mode back
    for op in reversed(graph.ops):
        if id(op) in between and op.output.name in reaching:
            reaching.add(op.inputs[between[id(op)][1]].name)
    return [between[id(op)] for op in graph.ops if id(op) in between and op.output.name in reaching]


def _mono(value, what: str) -> Mono:
    if not is_mono(value):
        raise DerivationError(f"lambda is undetermined: {what} is {value}, not one power law")
    return value


def _curved(op: Op, i: int) -> bool:
    """Whether ``op``'s Jacobian on input ``i`` moves with that input: not affine (`Primitive.affine`, its parameter
    frozen on the path), not returning it unchanged (`value_preserving_inputs`), and not linear in it
    (`linear_inputs`: a GLU's up branch, attention's values, dropout, a rotation)."""
    p = of(op)
    return not (p.affine or i in p.linear_inputs(op) or i in p.value_preserving_inputs(op))


def blocks(d: Derivation, optimizer, left: str, right: str,
           rules: Mapping[str, Rule] | None = None) -> tuple[Mono, Mono | None, Mono | None, tuple[Stated, ...]]:
    """Mode-Hessian exponents (cross x, diagonal y) of a `pair_path` at a symmetric saddle (`PAIR_SADDLE`, the caller's
    statement), x's lower bound, and its premise where a factor's training-state gradient is only an upper bound
    (`seeded_coupling_attained`). x = (lr_L + lr_R) / 2 + ||C|| = (g_R - g_L) / 2 + terms read off the scales; y =
    left schedule + max rho_o over the curved path ops (None: none curved, `PATH_CURVATURE`). The lower bound reads
    g_L's upper end and g_R's lower end (`grad_reading`; None without one: the premise's proxy x stands in)."""
    path = pair_path(d.graph, left, right)
    for name in (left, right):
        r = d.params[name]
        if not optimizer.gradient_linear(r.param, r.geometry):
            raise DerivationError(f"{name}: lambda is undetermined: its update is not linear in the gradient, so its "
                             "linearisation depends on gradient statistics")
        if d.scales[name].mu is None:
            held = "no gradient reaches it: held at its init" if name in d.unstepped else "frozen"
            raise DerivationError(f"{name}: lambda is undetermined: it has no update ({held})")
        if optimizer.manifold_for(r.param, r.geometry) is not None:
            raise DerivationError(f"{name}: lambda is undetermined: a manifold step projects the mode Hessian onto its "
                             "tangent space")
    try:
        change = path_change(d, left, path)
    except DerivationError as error:
        raise DerivationError(f"lambda is undetermined: {error}") from error
    (into,) = [t for t in _use(d.graph, right).inputs if t.name in change]
    try:
        _, _, grads, _ = state(d, d.scales, replace(d.assumptions, gradient_scale=GradientScale.TRAINING))
    except DerivationError as error:
        raise DerivationError(f"lambda is undetermined: {error}") from error
    for name in (left, right):
        if name not in grads:
            raise DerivationError(f"{name}: lambda is undetermined: no gradient reaches it at the training state")
    scheduled, rates = {}, {}
    for name in (left, right):
        scheduled[name] = ONE
        if rules is not None:
            _unrefused(rules[name], name)
            unscheduled = optimizer.lr(d.params[name], rules[name].multiplier)
            scheduled[name] = _mono(rules[name].lr, f"{name}'s lr") - _mono(unscheduled, f"{name}'s unscheduled lr")
        rates[name] = d.scales[name].mu - grads[name].gradient + scheduled[name]

    def relative(t) -> Mono:
        return _mono(change[t.name], f"{left}'s change at {t.name}") - d.trained(t.name)

    entries = {name: total_size(d.graph.params[name].shape) for name in (left, right)}
    norm = grads[right].gradient + relative(into) - d.scales[left].mu + (entries[right] - entries[left]) / 2
    cross = _mono((rates[left] + rates[right]) / 2 + norm, "the coupling")
    curved = [relative(op.inputs[i]) for op, i in path if _curved(op, i)]
    lower = None if grads[right].lo is None else _mono(cross + (grads[right].lo - grads[right].gradient) / 2,
                                                       "the coupling's lower bound")
    upper = [name for name in (left, right) if grads[name].bound is Bounds.UPPER]
    return (cross, scheduled[left] + mono_max(curved) if curved else None, lower,
            (seeded_coupling_attained(upper, cross),) if upper else ())


def _dominated(cross: Mono, diagonal: Mono | None) -> None:
    """Raises unless the diagonal block is at most the cross block on every ray, where lambda = Theta(x): ``cross``,
    x's lower bound; ``diagonal``, y's upper one."""
    if diagonal is not None and not diagonal.le(cross):
        raise DerivationError(f"lambda is undetermined: the path's curvature block y ~ {diagonal} outgrows the cross block "
                         f"x ~ {cross} along some ray; there the unstable eigenvalue lies between x^2 / y and y, "
                         "set by the curvature's sign and spectrum (task statistics)")


def coupling(d: Derivation, optimizer, left: str, right: str,
             rules: Mapping[str, Rule] | None = None) -> tuple[Mono, tuple[Stated, ...]]:
    """Exponent of the pair's GD growth increment x (lambda = ln(1 + x)) at its symmetric saddle (`blocks`, which does
    not check the saddle), and its premise where x is read off gradients only bounded above: the cross block's, the
    unstable eigenvalue of [[y, x], [x, 0]] being Theta(x) wherever y = O(x) (`_dominated`, x's lower bound against y;
    its lower bound x^2 / (|y| + x) and upper bound |y| + x, whatever y's sign)."""
    cross, diagonal, lower, premise = blocks(d, optimizer, left, right, rules)
    _dominated(cross if lower is None else lower, diagonal)
    return cross, premise


def _fans(op: Op) -> tuple[Mono, Mono]:
    """(fan_in, fan_out) of an op's matrix as applied: a transposed shared weight swaps them."""
    p = op.param
    return (p.fan_out, p.fan_in) if of(op).param_transposed(op) else (p.fan_in, p.fan_out)


def reductions(graph: Graph, name: str) -> dict[str, Mono]:
    """Lengths of the reductions parameter ``name``'s op runs each step: its matrix's forward fan-in (none for a column
    lookup) and backward fan-out (`_fans`; an op applying no matrix has neither), and its weight gradient's sum over
    examples, counted per entry in nonzero addends (zero addends add exactly, so they seed nothing): the batch
    (`Graph.batch`) times the use's hard uses per example (`sequence_uses`; positions and broadcast copies, not P_eff),
    times the share k / N of them a route's selection leaves nonzero (`use_terms`) and, for a column lookup, the share
    holding one entry's id (`LookupLaw`). Refused unless the use apart from the selection declares full or column
    `gradient_support`: another's gradient may carry its own share or within-use terms (a pool's slots, a depth
    read's sources)."""
    op = _use(graph, name)
    if op.attrs.get("parameter_detached"):
        raise DerivationError(f"{name}: its use is detached, so no weight gradient sums over its examples")
    unrouted = replace(op, attrs={key: value for key, value in op.attrs.items() if key not in SELECTION_ATTRS})
    support = of(op).gradient_support(unrouted)
    if support not in ("full", "columns"):
        raise DerivationError(f"{name}: {op.kind} {op.output.name} declares no full or column gradient support, so "
                              "the share of its weight gradient's terms one entry sums is not derived")
    terms = use_terms(sequence_uses(op), None, op_share(op) if "support_over" in op.attrs else None)
    if terms is None:
        raise DerivationError(f"{name}: its route records no exposure, so its weight gradient's nonzero addends are "
                              "not derived")
    examples = graph.batch + terms[0]
    lookups = [t for t in op.inputs if is_lookup_input(t)]
    if lookups and of(op).gradient_support(op) != "columns":      # routed: the routing's dependence on the id
        raise DerivationError(f"{name}: {op.kind} {op.output.name} reads lookup input {lookups[0].name} without "
                              "declaring a column gradient, so the addends one entry's gradient sums are not derived")
    for t in lookups:
        examples += LOOKUP_ENCODINGS[t.encoding].share(lookup_ids(t), sequence_uses(op))
    if not of(op).applies_matrix(op):
        return {"examples": examples}
    fan_in, fan_out = _fans(op)
    if lookups:         # the forward selects a column: no sum
        return {"fan-out": fan_out, "examples": examples}
    return {"fan-in": fan_in, "fan-out": fan_out, "examples": examples}


def path_reductions(graph: Graph, left: str, right: str) -> dict[str, Mono]:
    """Lengths of the sums each op between a `pair_path`'s factors runs on the input it is reached through,
    forward and backward: a matrix's fan-in and fan-out (`_fans`); otherwise, for an affine or elementwise op, the
    sizes of the input's dims its output drops (forward) and of the output's dims the input lacks (backward, e.g. an
    expand's copies). Raises for any other op (a norm, a softmax): its internal sums are declared by no rule."""
    found = {}
    for op, i in pair_path(graph, left, right):
        if not (of(op).affine or of(op).elementwise):
            raise DerivationError(f"the seed is undetermined: {op.output.name} ({op.kind}) between {left} and {right} "
                             "sums internally over lengths no primitive rule declares")
        if of(op).applies_matrix(op):
            forward, backward = _fans(op)
        else:
            ins, outs = ({dim.name: dim for dim in t.dims} for t in (op.inputs[i], op.output))
            forward = total_size(tuple(dim for name, dim in ins.items() if name not in outs))
            backward = total_size(tuple(dim for name, dim in outs.items() if name not in ins))
        found[f"{op.output.name} forward"] = forward
        found[f"{op.output.name} backward"] = backward
    return found


def reduction_seed(graph: Graph, left: str, right: str) -> Scale:
    """Exponent of the largest seed a reordered reduction puts on what a `pair_path` computes:
    `reordered_sum_seed` ~ K^(1/2) u over both parameter ops' `reductions` and the `path_reductions` between them,
    u fixed in every scaling axis. Each seeds the copies' difference, so the dominant one is their max."""
    lengths = [*reductions(graph, left).values(), *reductions(graph, right).values(),
               *path_reductions(graph, left, right).values()]
    return mono_max(length / 2 for length in lengths)


def symmetric_pairs(d: Derivation) -> list[tuple[str, str, str]]:
    """(left, right, copy axis) for each `pair_path` at a symmetric saddle only rounding leaves: a computed copy axis
    (`copies.computed`) indexes both factors and stays exact up to the right's input (`copies.exact_axes`), the right
    factor starts equal along it (zero init or constant: distinct slices split the copies at first order) and contracts
    it, and no other trainable parameter carries it. A zero-initialised pair has no derivation (`onset.DegenerateInit`):
    no rounding seeds a product with an exact zero. A pair `pair_path` refuses (`DerivationError`) is kept unread (no
    exact-axis reach either): its escape time is undetermined, not absent."""
    graph = d.graph
    copied, exact = computed(graph), exact_axes(graph)
    if not copied:
        return []
    try:
        union, _ = index_spaces(graph)
    except LimitRefusal as error:       # the derivation layer's refusal, as the limit's would be out of reach
        raise DerivationError(str(error)) from error

    def spaces(t, axes) -> dict:
        return {union.find(("t", t.name, k)): t.dims[k].name for k in axes}
    stepped = d.stepped
    found = []
    for first in graph.ops:
        for last in graph.ops:
            # a parameter the derivation leaves out or gives no update (frozen, unstepped) never moves
            if first.param is None or last.param is None or first.param is last.param or not all(
                    op.param.name in stepped for op in (first, last)):
                continue
            equal = d.params[last.param.name].sigma is None or of(last).constant_param
            axes = param_spaces(union, first.param) & param_spaces(union, last.param)
            axes -= spaces(last.output, range(len(last.output.dims))).keys()
            candidates = spaces(first.output, copied.get(first.output.name, ())) if equal else {}
            for space, axis in sorted(candidates.items(), key=lambda item: item[1]):
                if space not in axes:
                    continue
                carriers = {name for name in stepped if space in param_spaces(union, graph.params[name])}
                if carriers != {first.param.name, last.param.name}:
                    continue
                try:
                    path = pair_path(graph, first.param.name, last.param.name)
                except NotAPair:
                    continue
                except DerivationError:     # a pair the seeded theory cannot read: its escape is undetermined
                    path = None
                if path is not None:
                    reached = {first.output.name} | {op.output.name for op, _ in path}
                    if not any(space in spaces(t, exact[t.name]) for t in last.inputs if t.name in reached):
                        continue
                found.append((first.param.name, last.param.name, axis))
    return list(dict.fromkeys(found))     # a factor used twice meets its pair once per use


@dataclass(frozen=True)
class EscapeScaling:
    """Escape time t = ln(c / s) / lambda, lambda the heavy-ball growth (`momentum_log_growth`, `growth`) of a pair with
    coupling x ~ x0 n^coupling (`coupling`; the curvature block y ~ n^curvature, None: none), 1 - beta1 ~
    (1 - beta0) n^momentum and decoupled decay lr wd ~ d0 n^decay (None: none), seeded at s ~ s0 n^seed. Valid while
    the base point escapes (x0 > (1 - beta0) d0, `PAIR_SADDLE`) and (1 - beta1) lr wd grows no faster than x along any
    ray. Not a power law: 1 / lambda carries n^power, ln(c / s) carries scale only through a log. ``coupling_lower``:
    x's lower bound (`blocks`), which the curvature's and the decay's dominance read (None: x, on its premise)."""
    coupling: Mono
    seed: Scale
    momentum: Mono = ONE
    decay: Mono | None = None
    curvature: Mono | None = None
    coupling_lower: Mono | None = None
    gradient_regimes: tuple[Stated, ...] = field(kw_only=True)

    def __post_init__(self):
        lower = self.coupling if self.coupling_lower is None else self.coupling_lower
        _dominated(lower, self.curvature)
        for what, exponent, why in (("coupling", self.coupling, "the step map itself is unstable"),
                                    ("1 - beta1", self.momentum, "beta1 leaves [0, 1)"),
                                    ("lr wd", self.decay or ONE, "the decay leaves [0, 1)")):
            growing = [axis for axis, power in exponent.powers if power > 0]
            if growing:
                raise DerivationError(f"{what} {exponent} grows along {', '.join(growing)}: {why}")
        if self.decay is not None and not (self.momentum + self.decay).le(lower):
            raise DerivationError(f"(1 - beta1) lr wd ~ {self.momentum + self.decay} outgrows the coupling x ~ "
                             f"{lower} along some ray: the decay stops the escape there")

    @property
    def stated(self) -> tuple[Stated, ...]:
        return tuple(dict.fromkeys((PAIR_SADDLE, ROUNDING_POSITION)
                                   + ((PATH_CURVATURE,) if self.curvature is not None else ()) + self.gradient_regimes))

    @property
    def growth(self) -> Scale:
        """Exponent of lambda = Theta(x / max(sqrt x, 1 - beta1, lr wd))."""
        x = self.coupling
        return mono_min([x / 2, x - self.momentum, *(() if self.decay is None else (x - self.decay,))])

    @property
    def power(self) -> Scale:
        """Exponent of 1 / lambda, the power-law factor of t."""
        return -self.growth

    def steps(self, coupling: float, seed: float, ratios: Mapping[str, float], threshold: float = 1.0,
              beta: float = 0.0, decay: float = 0.0) -> float:
        """t at axis ratios (`Mono.value`) from the base point's coupling x0, seed s0, beta0 and lr wd d0
        (`escape_steps`)."""
        if decay and self.decay is None:
            raise ValueError("a base decay needs the decay's exponent")
        if not 0 <= beta < 1 or not 0 <= decay < 1 or coupling < 0:
            raise ValueError("seeded escape needs coupling >= 0, 0 <= beta < 1 and 0 <= lr wd < 1")

        x, e, c = (scale.power_terms(ratios, base) if base else [] for scale, base in (
            (self.coupling, coupling), (self.momentum, 1 - Fraction(beta)), (self.decay or ONE, decay)))
        if certified.sign_of_log(e) > 0 or (c and certified.sign_of_log(c) >= 0):
            raise ValueError("the momentum step 1 - beta must stay <= 1 and lr wd < 1 at these ratios")
        # d = x - e c = 0 (no growth) exactly: both 0, or a product identity x / (e c) = 1
        still = not x and not c or bool(x and c) and certified.product_is_one([*x, *_inverse(e), *_inverse(c)])
        lam = 0.0 if still else growth_log(*(certified.enclosure(t) if t else _exact(Fraction(0)) for t in (x, e, c)))
        # the seed rounds monotonically, so its comparison with the float threshold in `escape_steps` is exact
        return escape_steps(lam, self.seed.value(ratios, seed), threshold)


def _unrefused(rule: Rule, name: str) -> Rule:
    """``rule``, refused (lambda undetermined) where the derivation refuses it (`Rule.refused`)."""
    if rule.refused:
        raise DerivationError(f"{name}: lambda is undetermined: its coefficients are not derived: {rule.refused[0]}")
    return rule


def escape_scaling(d: Derivation, optimizer, left: str, right: str, rules: Mapping[str, Rule] | None = None, *,
                   decayed: bool = True) -> EscapeScaling:
    """The pair's `EscapeScaling` from its `blocks`, `reduction_seed`, and both factors' 1 - beta1 and per-step
    decay lr wd read off ``rules`` (`parameterize`'s; None: ``parameterize(d, optimizer)``). ``decayed``: False when
    the base weight decay is 0. Undetermined (`DerivationError`) where the two factors' exponents differ: heavy ball and
    decay then act on the mode's factors differently, not as one scalar per eigenmode."""
    rules = parameterize(d, optimizer) if rules is None else rules
    momentum, decay = set(), set()
    for name in (left, right):
        rule = _unrefused(rules[name], name)
        if rule.gradient_coupled_l2:
            raise DerivationError(f"{name}: lambda is undetermined: gradient-coupled L2 runs the decay through the "
                             "momentum, not derived here")
        momentum.add(_mono(rule.one_minus_beta1, f"{name}'s 1 - beta1"))
        if decayed:
            decay.add(_mono(rule.lr, f"{name}'s lr") + _mono(rule.weight_decay, f"{name}'s weight decay"))
    if len(momentum) > 1 or len(decay) > 1:
        raise DerivationError(f"lambda is undetermined: {left} and {right} have different 1 - beta1 or lr wd exponents")
    cross, curvature, lower, premise = blocks(d, optimizer, left, right, rules)
    regimes = backward_regimes_at(d.graph, d.assumptions, d.scales, GradientScale.TRAINING, (left, right))
    return EscapeScaling(cross, reduction_seed(d.graph, left, right), *momentum, *(decay or {None}), curvature, lower,
                         gradient_regimes=regimes.flat + premise)
