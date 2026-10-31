"""Seeded escape: a state unstable with per-step log growth lambda, seeded at relative size s, reaches relative size c
after ln(c/s)/lambda steps. Exact arithmetic never seeds a symmetric state (identical copies stay identical under a
deterministic, permutation-equivariant order); reordered reductions (atomics) and stochastic rounding do, at the sizes
derived here. lambda is the growth of a factor pair's symmetric saddle: the unstable eigenvalue of its mode Hessian
[[y, x], [x, 0]] (`blocks`; with no curvature block, onset's two-factor `linearized_log_growth_factor`) under heavy
ball and decoupled decay (`momentum_log_growth`), whose O(1) constants are task statistics; this module checks the
pair's structure and gives the exponents of its blocks, of lambda and of the seed.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Mapping

from .assumptions import PAIR_SADDLE, PATH_CURVATURE, ROUNDING_POSITION, GradientScale, Stated
from .copies import computed, exact_axes
from .errors import DerivationError
from .exponents import ONE, Mono, Scale, mono_max, mono_min
from .graph import Graph, Op, total_size
from .parameterize import Rule, parameterize
from .primitives import of
from .sde import B as BATCH, parameter_exposures
from .solve import Derivation, path_change, state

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
    """The GD growth factor 1 + x under heavy ball (m <- beta m + g, step -lr m) and decoupled decay (both factors
    times 1 - ``decay`` per step, decay = lr wd): the log of the larger root of z^2 - (1 + beta + x - decay) z +
    beta (1 - decay) = 0, i.e. z - 1 = (y + sqrt(y^2 + 4 (x - e decay))) / 2 with e = 1 - beta, y = x - e - decay. It
    grows iff x > e decay, and where x - e decay = Theta(x) (x, e, decay <= 1) z - 1 = Theta(x / max(sqrt x, e, decay))
    (`EscapeScaling.growth`). Complex roots: the log of their modulus."""
    if not 0 <= beta < 1:
        raise ValueError("heavy-ball momentum needs 0 <= beta < 1")
    if not 0 <= decay < 1:
        raise ValueError("decoupled decay needs 0 <= lr wd < 1")
    s = 1 + beta + math.expm1(log_growth) - decay
    discriminant = s * s - 4 * beta * (1 - decay)
    if discriminant < 0:
        return 0.5 * math.log(beta * (1 - decay))
    return math.log((s + math.sqrt(discriminant)) / 2)


def reordered_sum_seed(u: float, terms: int, coherent: bool) -> float:
    """Upper estimate of the RMS relative difference between two random orders of a recursive round-to-nearest sum of
    ``terms`` addends, relative to the sum's own scale (K mu if ``coherent``, else its CLT scale sqrt(K) sigma):
    2 kappa u^2 sum_k E S_k^2 / E S_K^2 with kappa = E[1/m^2] / 3, ~0.35 sqrt(K) u and ~0.42 sqrt(K) u. It treats the
    two orders' errors as independent; a term added on the same grid in both orders has the same error, so the
    difference is smaller: 0.70-0.97 of this on float32 sums, with the same K^(1/2) (`tests/test_seeded.py`, and
    on the shipped path `test_shuffled_escape_shift_is_the_reduction_seed_ratio`)."""
    if terms < 2:
        raise ValueError("a reordered sum needs at least two terms")
    k = terms
    partial = (k * (k + 1) * (2 * k + 1) / 6 - 1) / k ** 2 if coherent else (k * (k + 1) / 2 - 1) / k
    return u * math.sqrt(2 * BENFORD_INVERSE_SQUARE / 3 * partial)


def stochastic_rounding_seed(u: float) -> float:
    """RMS relative difference between two independent stochastic roundings of one value: u / sqrt(2 ln 2)."""
    return u / math.sqrt(2 * math.log(2))


def _use(graph: Graph, name: str) -> Op:
    ops = [op for op in graph.ops if op.param is not None and op.param.name == name]
    if len(ops) != 1:
        raise ValueError(f"{name}: a seeded escape needs a parameter with one use, found {len(ops)}")
    return ops[0]


def _between(op: Op, i: int) -> str | None:
    """Why ``op`` cannot sit between a pair's factors on its input ``i`` (None: it can)."""
    if of(op).backward_zero(op, [False] * len(op.inputs), None if op.param is None else False)[0][i]:
        return "stops the gradient"
    if of(op).stream_role is not None:
        return "enters the depth-repeated stream, whose other blocks feed back into the mode"
    return "trains" if op.param is not None and op.param.trainable else None


def pair_path(graph: Graph, left: str, right: str) -> list[tuple[Op, int]]:
    """The ops between a pair's factors that reach ``right``, each with the input it is reached through, in graph
    order. Raises unless both factors' ops are linear in their parameter and ``right``'s in the input reached
    (`Primitive.linear_inputs`: no second derivative in either factor) and ``left``'s output reaches the loss only
    through ``right``'s input, each op on the way passing the gradient (`backward_zero`), training no parameter (the
    two uses are consecutive), staying off a depth-repeated stream and reached through one input. The ops may be
    nonlinear (an activation, a norm, a frozen bias): their curvature is the mode's diagonal block (`blocks`)."""
    first, last = _use(graph, left), _use(graph, right)
    for op in (first, last):
        if "param" not in of(op).linear_inputs(op):
            raise ValueError(f"not a pair: {op.param.name}'s {op.kind} is not linear in its parameter")
    consumers: dict[str, list[tuple[Op, int]]] = {}
    for op in graph.ops:
        for i, t in enumerate(op.inputs):
            consumers.setdefault(t.name, []).append((op, i))
    loss = {t.name for t in graph.loss_inputs}
    todo, reached, between = [first.output], False, {}
    while todo:
        t = todo.pop()
        if t.name in loss:
            raise ValueError(f"not a pair: {left} reaches the loss at {t.name} without passing through {right}")
        for op, i in consumers.get(t.name, []):
            if op is last:
                if i not in of(op).linear_inputs(op):
                    raise ValueError(f"not a pair: {right}'s {op.kind} is not linear in input {i}")
                reached = True
                continue
            why = _between(op, i)
            if id(op) in between and between[id(op)][1] != i:
                why = "is reached through two of its inputs"
            if why:
                raise ValueError(f"not a pair: {op.output.name} ({op.kind}) after {left} {why}")
            if id(op) not in between:
                between[id(op)] = (op, i)
                todo.append(op.output)
    if not reached:
        raise ValueError(f"not a pair: {left}'s output does not reach {right}")
    reaching = {t.name for t in last.inputs}        # drop dead-end branches: they never feed the mode back
    for op in reversed(graph.ops):
        if id(op) in between and op.output.name in reaching:
            reaching.add(op.inputs[between[id(op)][1]].name)
    return [between[id(op)] for op in graph.ops if id(op) in between and op.output.name in reaching]


def _mono(value, what: str) -> Mono:
    if not isinstance(value, Mono):
        raise ValueError(f"lambda is undetermined: {what} is {value}, not one power law")
    return value


def _curved(op: Op, i: int) -> bool:
    """Whether ``op``'s Jacobian on input ``i`` moves with that input: not affine (`Primitive.affine`, its parameter
    frozen on the path), not returning it unchanged (`value_preserving_inputs`), and not linear in it
    (`linear_inputs`: a GLU's up branch, attention's values, dropout, a rotation)."""
    p = of(op)
    return not (p.affine or i in p.linear_inputs(op) or i in p.value_preserving_inputs(op))


def blocks(d: Derivation, optimizer, left: str, right: str,
           rules: Mapping[str, Rule] | None = None) -> tuple[Mono, Mono | None]:
    """Exponents (cross x, diagonal y) of the pair's mode Hessian in lr units, M = P^(1/2) H P^(1/2) =
    [[y, x], [x, 0]] blockwise, for a `pair_path` with ``left`` feeding ``right`` at a symmetric saddle
    (`PAIR_SADDLE`, the caller's statement: not checked, e.g. by `symmetric_pairs`; elsewhere the Gauss-Newton part
    need not vanish and these are only the saddle's block exponents): the GD step maps the mode z to (I - M) z. On
    the copies' zero-sum mode the right factor's output does not move at first order (the copies cancel in its
    contraction), so the Gauss-Newton part and the right's diagonal block vanish exactly (it is linear in its
    parameter); what is left is the residual weighted second derivative of the right's output: the cross block C (the
    right's weight gradient per unit change of the left's weight, through the path's Jacobian, phi' included) and the
    left's block H_LL = g_z . d^2 z (the gradient at the right's input against the path's second derivative, phi''
    included). In entry exponents, at training scale (`solve.state`): lr = mu - the weight gradient (times ``rules``'
    schedule over the optimizer's own lr, `Optimizer.lr`); one left step moves the right's input by its relative size
    rho (`solve.path_change` minus `Derivation.trained`), so C's aligned entry gain is grad_R + rho - mu_L and ||C||
    adds (N_R - N_L) / 2 on a top singular pair spread over the factors' entries: x = (lr_L + lr_R) / 2 + ||C||. H_LL
    moves the left's gradient by the relative Jacobian change of each curved path op (`_curved`), at most its input's
    relative change rho_o per left step (`PATH_CURVATURE`), so y = lr_L + grad_L + max rho_o - mu_L = the left's
    schedule + max rho_o; None: no path op is curved."""
    path = pair_path(d.graph, left, right)
    for name in (left, right):
        if name not in d.params:
            raise ValueError(f"{name}: lambda is undetermined: the derivation leaves it out (no gradient reaches it)")
        r = d.params[name]
        if not optimizer.gradient_linear(r.param, r.geometry):
            raise ValueError(f"{name}: lambda is undetermined: its update is not linear in the gradient, so its "
                             "linearisation depends on gradient statistics")
        if d.scales[name].mu is None:
            raise ValueError(f"{name}: lambda is undetermined: it has no update (frozen)")
        if optimizer.manifold_for(r.param, r.geometry) is not None:
            raise ValueError(f"{name}: lambda is undetermined: a manifold step projects the mode Hessian onto its "
                             "tangent space")
    try:
        change = path_change(d, left, path)
    except DerivationError as error:
        raise ValueError(f"lambda is undetermined: {error}") from error
    (into,) = [t for t in _use(d.graph, right).inputs if t.name in change]
    try:
        _, _, grads = state(d, d.scales, replace(d.assumptions, gradient_scale=GradientScale.TRAINING))
    except DerivationError as error:
        raise ValueError(f"lambda is undetermined: {error}") from error
    for name in (left, right):
        if name not in grads:
            raise ValueError(f"{name}: lambda is undetermined: no gradient reaches it at the training state")
    scheduled, rates = {}, {}
    for name in (left, right):
        scheduled[name] = ONE
        if rules is not None:
            unscheduled = optimizer.lr(d.params[name], rules[name].multiplier)
            scheduled[name] = _mono(rules[name].lr, f"{name}'s lr") - _mono(unscheduled, f"{name}'s unscheduled lr")
        rates[name] = d.scales[name].mu - grads[name] + scheduled[name]

    def relative(t) -> Mono:
        return _mono(change[t.name], f"{left}'s change at {t.name}") - d.trained(t.name)

    entries = {name: total_size(d.graph.params[name].shape) for name in (left, right)}
    norm = grads[right] + relative(into) - d.scales[left].mu + (entries[right] - entries[left]) / 2
    cross = _mono((rates[left] + rates[right]) / 2 + norm, "the coupling")
    curved = [relative(op.inputs[i]) for op, i in path if _curved(op, i)]
    return cross, (scheduled[left] + mono_max(curved) if curved else None)


def _dominated(cross: Mono, diagonal: Mono | None) -> None:
    """Raises unless the diagonal block is at most the cross block on every ray, where lambda = Theta(x)."""
    if diagonal is not None and not diagonal.le(cross):
        raise ValueError(f"lambda is undetermined: the path's curvature block y ~ {diagonal} outgrows the cross block "
                         f"x ~ {cross} along some ray; there the unstable eigenvalue lies between x^2 / y and y, "
                         "set by the curvature's sign and spectrum (task statistics)")


def coupling(d: Derivation, optimizer, left: str, right: str, rules: Mapping[str, Rule] | None = None) -> Mono:
    """Exponent of the pair's GD growth increment x (lambda = ln(1 + x)) at its symmetric saddle (`blocks`, which does
    not check the saddle): the cross block's, the unstable eigenvalue of [[y, x], [x, 0]] being Theta(x) wherever
    y = O(x) (`_dominated`; its lower bound x^2 / (|y| + x) and upper bound |y| + x, whatever y's sign)."""
    cross, diagonal = blocks(d, optimizer, left, right, rules)
    _dominated(cross, diagonal)
    return cross


def _fans(op: Op) -> tuple[Mono, Mono]:
    """(fan_in, fan_out) of an op's matrix as applied: a transposed shared weight swaps them."""
    p = op.param
    return (p.fan_out, p.fan_in) if of(op).param_transposed(op) else (p.fan_in, p.fan_out)


def reductions(graph: Graph, name: str) -> dict[str, Mono]:
    """Lengths of the reductions parameter ``name``'s op runs each step: its matrix's forward fan-in and backward
    fan-out (`_fans`; an op applying no matrix has neither), and its weight gradient's sum over examples, batch
    times the use's positions (P_eff, as `linear` reads its ``positions``) times its data exposure
    (`sde.parameter_exposures`, B a / N for a routed expert)."""
    op = _use(graph, name)
    examples = BATCH + op.attrs.get("positions", Mono()) + parameter_exposures(graph)[name].scale
    if not of(op).applies_matrix:
        return {"examples": examples}
    fan_in, fan_out = _fans(op)
    return {"fan-in": fan_in, "fan-out": fan_out, "examples": examples}


def path_reductions(graph: Graph, left: str, right: str) -> dict[str, Mono]:
    """Lengths of the sums each op between a `pair_path`'s factors runs on the input it is reached through,
    forward and backward: a matrix's fan-in and fan-out (`_fans`); otherwise, for an affine or elementwise op, the
    sizes of the input's dims its output drops (forward) and of the output's dims the input lacks (backward, e.g. an
    expand's copies). Raises for any other op (a norm, a softmax): its internal sums are declared by no rule."""
    found = {}
    for op, i in pair_path(graph, left, right):
        if not (of(op).affine or of(op).elementwise):
            raise ValueError(f"the seed is undetermined: {op.output.name} ({op.kind}) between {left} and {right} "
                             "sums internally over lengths no primitive rule declares")
        if of(op).applies_matrix:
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
    """(left, right, copy axis) for each `pair_path` sitting at a symmetric saddle only rounding leaves: its shared
    tensor carries a computed copy axis (`copies.computed`, bitwise copies only in exact arithmetic) that indexes both
    factors and stays exact up to the right's input (`copies.exact_axes`: a frozen random bias or a non-copy operand
    along it on the path splits the copies at first order), the right one starting equal along it (zero init in the
    derivation, ``derive_for(init=...)`` included, or a constant parameter; distinct slices split the copies at first
    order, no seed needed) and contracting it (so the copies' zero-sum mode leaves its output unmoved at first order),
    and no other trainable parameter carrying it (a third factor of the mode). A zero-initialised pair has no
    derivation (`onset.DegenerateInit`): its zeros are products with an exact zero, which no rounding seeds
    (`zero_gradient_fixed_point`)."""
    graph = d.graph
    copied, exact = computed(graph), exact_axes(graph)
    found = []
    for first in graph.ops:
        for last in graph.ops:
            # a trainable parameter the derivation leaves out gets no gradient (a blocked path): it never moves
            if first.param is None or last.param is None or first.param is last.param or not all(
                    op.param.trainable and op.param.name in d.params for op in (first, last)):
                continue
            equal = d.params[last.param.name].sigma is None or of(last).constant_param
            axes = {dim.name for dim in first.param.shape} & {dim.name for dim in last.param.shape}
            axes -= {dim.name for dim in last.output.dims}
            for axis in sorted(copied.get(first.output.name, frozenset()) & axes if equal else ()):
                carriers = {name for name, p in graph.params.items()
                            if p.trainable and name in d.params and axis in {dim.name for dim in p.shape}}
                if carriers != {first.param.name, last.param.name}:
                    continue
                try:
                    path = pair_path(graph, first.param.name, last.param.name)
                except ValueError:
                    continue
                reached = {first.output.name} | {op.output.name for op, _ in path}
                if not any(axis in exact[t.name] for t in last.inputs if t.name in reached):
                    continue
                found.append((first.param.name, last.param.name, axis))
    return found


@dataclass(frozen=True)
class EscapeScaling:
    """Escape time t = ln(c / s) / lambda, lambda the heavy-ball growth (`momentum_log_growth`) of a pair with
    coupling x ~ x0 n^coupling (the unstable eigenvalue of its mode Hessian, Theta of the cross block where the
    path's curvature block y ~ n^curvature is at most it, `coupling`; None: no curvature block), 1 - beta1 ~
    (1 - beta0) n^momentum and decoupled decay lr wd ~ d0 n^decay (None: none), seeded at s ~ s0 n^seed.
    lambda = Theta(x / max(sqrt x, 1 - beta1, lr wd)) (`growth`) while x - (1 - beta1) lr wd = Theta(x), which the
    base point's escape (x0 > (1 - beta0) d0, `PAIR_SADDLE`: x0 carries the curvature's sign, so a positive one can
    stop it) and (1 - beta1) lr wd growing no faster than x along any ray give. Not a power law: 1 / lambda carries
    n^power; ln(c / s) = ln(c / s0) - sum_a seed_a ln n_a carries scale only through a log, which is all of t's scaling where
    lambda = Theta(1)."""
    coupling: Mono
    seed: Scale
    momentum: Mono = ONE
    decay: Mono | None = None
    curvature: Mono | None = None

    def __post_init__(self):
        _dominated(self.coupling, self.curvature)
        for what, exponent, why in (("coupling", self.coupling, "the step map itself is unstable"),
                                    ("1 - beta1", self.momentum, "beta1 leaves [0, 1)"),
                                    ("lr wd", self.decay or ONE, "the decay leaves [0, 1)")):
            growing = [axis for axis, power in exponent.powers if power > 0]
            if growing:
                raise ValueError(f"{what} {exponent} grows along {', '.join(growing)}: {why}")
        if self.decay is not None and not (self.momentum + self.decay).le(self.coupling):
            raise ValueError(f"(1 - beta1) lr wd ~ {self.momentum + self.decay} outgrows the coupling x ~ "
                             f"{self.coupling} along some ray: the decay stops the escape there")

    @property
    def stated(self) -> tuple[Stated, ...]:
        return (PAIR_SADDLE, ROUNDING_POSITION) + ((PATH_CURVATURE,) if self.curvature is not None else ())

    @property
    def growth(self) -> Scale:
        """Exponent of lambda."""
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
        lam = momentum_log_growth(math.log1p(coupling * self.coupling.value(ratios)),
                                  1 - (1 - beta) * self.momentum.value(ratios),
                                  decay * (self.decay or ONE).value(ratios))
        return escape_steps(lam, seed * self.seed.value(ratios), threshold)


def escape_scaling(d: Derivation, optimizer, left: str, right: str, rules: Mapping[str, Rule] | None = None, *,
                   decayed: bool = True) -> EscapeScaling:
    """The pair's `EscapeScaling` from its `blocks`, `reduction_seed`, and both factors' 1 - beta1 and per-step
    decay lr wd read off ``rules`` (`parameterize`'s; None: ``parameterize(d, optimizer)``). ``decayed``: False when
    the base weight decay is 0. Undetermined (ValueError) where the two factors' exponents differ: heavy ball and
    decay then act on the mode's factors differently, not as one scalar per eigenmode."""
    rules = parameterize(d, optimizer) if rules is None else rules
    momentum, decay = set(), set()
    for name in (left, right):
        rule = rules[name]
        if rule.gradient_coupled_l2:
            raise ValueError(f"{name}: lambda is undetermined: gradient-coupled L2 runs the decay through the "
                             "momentum, not derived here")
        momentum.add(_mono(rule.one_minus_beta1, f"{name}'s 1 - beta1"))
        if decayed:
            decay.add(_mono(rule.lr, f"{name}'s lr") + _mono(rule.weight_decay, f"{name}'s weight decay"))
    if len(momentum) > 1 or len(decay) > 1:
        raise ValueError(f"lambda is undetermined: {left} and {right} have different 1 - beta1 or lr wd exponents")
    cross, curvature = blocks(d, optimizer, left, right, rules)
    return EscapeScaling(cross, reduction_seed(d.graph, left, right), *momentum, *(decay or {None}), curvature)
