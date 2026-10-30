"""Seeded escape: a state unstable with per-step log growth lambda, seeded at relative size s, reaches relative size c
after ln(c/s)/lambda steps. Exact arithmetic never seeds a symmetric state (identical copies stay identical under a
deterministic, permutation-equivariant order); reordered reductions (atomics) and stochastic rounding do, at the sizes
derived here. lambda is the product-pair growth factor (`onset.linearized_log_growth_factor`) under heavy ball and
decoupled decay (`momentum_log_growth`), whose O(1) cross-gradient derivatives are task statistics; this module checks
the pair's structure and gives the exponents of its coupling, of lambda and of the seed.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Mapping

from .assumptions import PRODUCT_PAIR, ROUNDING_POSITION, GradientScale, Stated
from .copies import computed
from .errors import DerivationError
from .exponents import ONE, Mono, Scale, mono_max, mono_min
from .graph import Graph, Op, total_size
from .parameterize import Rule, parameterize
from .primitives import of
from .rules import Channel
from .sde import B as BATCH, parameter_exposures
from .solve import Derivation, direct_change, state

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


def stored_seed(seed: float, u: float) -> float:
    """RMS relative difference after rounding two values a Gaussian relative ``seed`` apart to nearest with unit
    roundoff ``u >> seed``: they differ by one spacing with probability |delta| / spacing, so the seed becomes
    sqrt(sqrt(2 / pi) u seed / ln 2), the geometric mean of the two up to that constant."""
    if not 0 < seed < u:
        raise ValueError("a stored seed needs 0 < seed < u")
    return math.sqrt(math.sqrt(2 / math.pi) * u * seed / math.log(2))


def _use(graph: Graph, name: str) -> Op:
    ops = [op for op in graph.ops if op.param is not None and op.param.name == name]
    if len(ops) != 1:
        raise ValueError(f"{name}: a seeded escape needs a parameter with one use, found {len(ops)}")
    return ops[0]


def _between(op: Op, i: int) -> str | None:
    """Why ``op`` cannot sit between a pair's factors on its input ``i`` (None: it can)."""
    if not of(op).affine:
        return "is not affine"
    if of(op).backward_zero(op, [False] * len(op.inputs), None if op.param is None else False)[0][i]:
        return "stops the gradient"
    if i not in of(op).homogeneous(op):
        return f"is affine, not linear, in input {i}"
    return "trains" if op.param is not None and op.param.trainable else None


def product_pair(graph: Graph, left: str, right: str) -> list[tuple[Op, int]]:
    """The ops between the pair's factors, each with the input it is reached through. Raises unless the pair's output
    is bilinear in the two factors: both ops linear in their parameter and input (`Primitive.homogeneous`, `affine`),
    and ``left``'s output reaching the loss only through ``right``'s input, along gradient-passing ops
    (`backward_zero`) with no trainable parameter (the two uses are consecutive), each linear in the input it is
    reached through: affine and homogeneous there, so its other inputs do not enter (an added skip or bias makes the
    path affine, not linear; a sum of two paths from ``left`` is linear but rejected)."""
    first, last = _use(graph, left), _use(graph, right)
    for op in (first, last):
        if not (of(op).affine and "param" in of(op).homogeneous(op)):
            raise ValueError(f"not a product pair: {op.param.name}'s {op.kind} is not linear in its parameter and "
                             "input")
    consumers: dict[str, list[tuple[Op, int]]] = {}
    for op in graph.ops:
        for i, t in enumerate(op.inputs):
            consumers.setdefault(t.name, []).append((op, i))
    loss = {t.name for t in graph.loss_inputs}
    todo, seen, reached, between = [first.output], set(), False, []
    while todo:
        t = todo.pop()
        if t.name in loss:
            raise ValueError(f"not a product pair: {left} reaches the loss at {t.name} without passing through {right}")
        for op, i in consumers.get(t.name, []):
            if op is last:
                if i not in of(op).homogeneous(op):
                    raise ValueError(f"not a product pair: {right}'s {op.kind} is not linear in input {i}")
                reached = True
                continue
            why = _between(op, i)
            if why:
                raise ValueError(f"not a product pair: {op.output.name} ({op.kind}) after {left} {why}")
            between.append((op, i))
            if op.output.name not in seen:
                seen.add(op.output.name)
                todo.append(op.output)
    if not reached:
        raise ValueError(f"not a product pair: {left}'s output does not reach {right}")
    return between


def _mono(value, what: str) -> Mono:
    if not isinstance(value, Mono):
        raise ValueError(f"lambda is undetermined: {what} is {value}, not one power law")
    return value


def coupling(d: Derivation, optimizer, left: str, right: str, rules: Mapping[str, Rule] | None = None) -> Mono:
    """Exponent of the pair's coupling x (lambda = ln(1 + x) under GD), for a `product_pair` with ``left`` feeding
    ``right``. At the saddle the unstable mode obeys a += lr_R C b, b += lr_L C^T a, C the cross block (the right
    factor's weight gradient per unit change of the left's weight: the gradient at the right's output times the
    fixed linear path from the left's weight to the right's input), so x = sqrt(lr_L lr_R) ||C||, whatever the
    factors' current scales. In entry exponents, every quantity at its training scale (`solve.state`): lr = mu - the
    weight gradient; one left step moves the right's input by its own relative size rho (`solve.direct_change` minus
    `Derivation.trained`), and the right's weight gradient, linear in that input, by the same, so C's aligned entry
    gain is K = grad_R + rho - mu_L; on a top singular pair spread over the N_L and N_R entries of the factors,
    ||C|| = K + (N_R - N_L) / 2. ``rules``: `parameterize`'s (same derivation and optimizer), whose lr over the
    optimizer's own (`Optimizer.lr`) is the schedule's (`sde.schedule`, batch and duration)."""
    product_pair(d.graph, left, right)
    for name in (left, right):
        r = d.params[name]
        if not optimizer.gradient_linear(r.param, r.geometry):
            raise ValueError(f"{name}: lambda is undetermined: its update is not linear in the gradient, so its "
                             "linearisation depends on gradient statistics")
        if optimizer.manifold_for(r.param, r.geometry) is not None:
            raise ValueError(f"{name}: lambda is undetermined: a manifold step projects the two-factor Jacobian "
                             "(`onset`) onto its tangent space")
    try:
        change = direct_change(d, left)
        # other blocks' updates feeding back into the left's own input reach the path in the non-shared channels too
        feedback = any(change[t.name] is not None for t in _use(d.graph, left).inputs)
        if feedback:
            change = direct_change(d, left, (Channel.SHARED,))
    except DerivationError as error:
        raise ValueError(f"lambda is undetermined: {error}") from error
    into = [t for t in _use(d.graph, right).inputs if change[t.name] is not None]
    if len(into) != 1:
        raise ValueError(f"lambda is undetermined: {left}'s update sets a change on {len(into)} of {right}'s inputs, "
                         "not one" + (" in the shared channel (a fixed matrix on the path rotates it out of it, and "
                                      "the feedback through the stream is not separated from it)" if feedback else ""))
    _, _, grads = state(d, d.scales, replace(d.assumptions, gradient_scale=GradientScale.TRAINING))
    rates = {}
    for name in (left, right):
        scheduled = ONE
        if rules is not None:
            unscheduled = optimizer.lr(d.params[name], rules[name].multiplier)
            scheduled = _mono(rules[name].lr, f"{name}'s lr") - _mono(unscheduled, f"{name}'s unscheduled lr")
        rates[name] = d.scales[name].mu - grads[name] + scheduled
    rho = change[into[0].name] - d.trained(into[0].name)
    entries = {name: total_size(d.graph.params[name].shape) for name in (left, right)}
    cross = grads[right] + rho - d.scales[left].mu + (entries[right] - entries[left]) / 2
    return _mono((rates[left] + rates[right]) / 2 + cross, "the coupling")


def reductions(graph: Graph, name: str) -> dict[str, Mono]:
    """Lengths of the reductions parameter ``name``'s op runs each step: its matrix's forward fan-in and backward
    fan-out (`Graph.fans`; an op applying no matrix has neither), and its weight gradient's sum over examples, batch
    times the use's positions (P_eff, as `linear` reads its ``positions``) times its data exposure
    (`sde.parameter_exposures`, B a / N for a routed expert)."""
    op = _use(graph, name)
    examples = BATCH + op.attrs.get("positions", Mono()) + parameter_exposures(graph)[name].scale
    if not of(op).applies_matrix:
        return {"examples": examples}
    fan_in, fan_out = Graph.fans(op)
    return {"fan-in": fan_in, "fan-out": fan_out, "examples": examples}


def path_reductions(graph: Graph, left: str, right: str) -> dict[str, Mono]:
    """Lengths of the sums each op between a `product_pair`'s factors runs on the input it is reached through,
    forward and backward: a matrix's fan-in and fan-out (`Graph.fans`); otherwise the sizes of the input's dims its
    output drops (forward) and of the output's dims the input lacks (backward, e.g. an expand's copies)."""
    found = {}
    for op, i in product_pair(graph, left, right):
        if of(op).applies_matrix:
            forward, backward = Graph.fans(op)
        else:
            ins, outs = ({dim.name: dim for dim in t.dims} for t in (op.inputs[i], op.output))
            forward = total_size(tuple(dim for name, dim in ins.items() if name not in outs))
            backward = total_size(tuple(dim for name, dim in outs.items() if name not in ins))
        found[f"{op.output.name} forward"] = forward
        found[f"{op.output.name} backward"] = backward
    return found


def reduction_seed(graph: Graph, left: str, right: str) -> Scale:
    """Exponent of the largest seed a reordered reduction puts on what a `product_pair` computes:
    `reordered_sum_seed` ~ K^(1/2) u over both parameter ops' `reductions` and the `path_reductions` between them,
    u fixed in every scaling axis. Each seeds the copies' difference, so the dominant one is their max."""
    lengths = [*reductions(graph, left).values(), *reductions(graph, right).values(),
               *path_reductions(graph, left, right).values()]
    return mono_max(length / 2 for length in lengths)


def symmetric_pairs(d: Derivation) -> list[tuple[str, str, str]]:
    """(left, right, copy axis) for each `product_pair` sitting at a symmetric state only rounding leaves: its shared
    tensor carries a computed copy axis (`copies.computed`, bitwise copies only in exact arithmetic) that indexes both
    factors, the right one starting equal along it (zero init in the derivation, ``derive_for(init=...)`` included, or
    a constant parameter; distinct slices split the copies at first order, no seed needed). A zero-initialised pair
    has no derivation (`onset.DegenerateInit`): its zeros are products with an exact zero, which no rounding seeds
    (`zero_gradient_fixed_point`)."""
    graph = d.graph
    copied = computed(graph)
    found = []
    for first in graph.ops:
        for last in graph.ops:
            # a trainable parameter the derivation leaves out gets no gradient (a blocked path): it never moves
            if first.param is None or last.param is None or first.param is last.param or not all(
                    op.param.trainable and op.param.name in d.params for op in (first, last)):
                continue
            equal = d.params[last.param.name].sigma is None or of(last).constant_param
            axes = {dim.name for dim in first.param.shape} & {dim.name for dim in last.param.shape}
            for axis in sorted(copied.get(first.output.name, frozenset()) & axes if equal else ()):
                try:
                    product_pair(graph, first.param.name, last.param.name)
                except ValueError:
                    continue
                found.append((first.param.name, last.param.name, axis))
    return found


@dataclass(frozen=True)
class EscapeScaling:
    """Escape time t = ln(c / s) / lambda, lambda the heavy-ball growth (`momentum_log_growth`) of a pair with
    coupling x ~ x0 n^coupling, 1 - beta1 ~ (1 - beta0) n^momentum and decoupled decay lr wd ~ d0 n^decay (None:
    none), seeded at s ~ s0 n^seed. lambda = Theta(x / max(sqrt x, 1 - beta1, lr wd)) (`growth`) while
    x - (1 - beta1) lr wd = Theta(x), which the base point's escape (x0 > (1 - beta0) d0, `PRODUCT_PAIR`) and
    (1 - beta1) lr wd growing no faster than x along any ray give. Not a power law: 1 / lambda carries n^power;
    ln(c / s) = ln(c / s0) - sum_a seed_a ln n_a carries scale only through a log, which is all of t's scaling where
    lambda = Theta(1)."""
    coupling: Mono
    seed: Scale
    momentum: Mono = ONE
    decay: Mono | None = None
    stated: tuple[Stated, ...] = (PRODUCT_PAIR, ROUNDING_POSITION)

    def __post_init__(self):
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
    """The pair's `EscapeScaling` from its `coupling`, `reduction_seed`, and both factors' 1 - beta1 and per-step
    decay lr wd read off ``rules`` (`parameterize`'s; None: ``parameterize(d, optimizer)``). ``decayed``: False when
    the base weight decay is 0. Undetermined (ValueError) where the two factors' exponents differ: the Jacobian's
    diagonal is then not one scalar."""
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
    return EscapeScaling(coupling(d, optimizer, left, right, rules), reduction_seed(d.graph, left, right),
                         *momentum, *(decay or {None}))
