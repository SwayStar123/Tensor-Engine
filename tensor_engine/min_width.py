"""The width from which an init-scale prediction holds, from proved finite-width rates.

`min_widths` certifies, per parameter, that the RMS of its op output at init is within a factor F of
`GraphModel.predicted_rms` with probability >= 1 - delta for every width n >= `MinWidth.width`, or says why it cannot
(`sde.Undetermined`). The program upstream (`netsor.program`) is a plain chain (`mlp_init_rate`, `first_layer_rate`,
`mlp_init_rate_homogeneous`) or the residual MLP (`residual_init_window`), read through the claim's evaluator. The
bounds are sufficient, not tight, in exact rational arithmetic; training coefficients have no rate theorem.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Mapping, NamedTuple, Sequence

from .activations import ACTIVATIONS
from .claims import (FIRST_LAYER_RATE, GAUSS_ITER_WSUM, MLP_INIT_RATE, MLP_INIT_RATE_HOMOGENEOUS,
                     MLP_TRAINING_STEP_RATE, MSE_WINDOW, MSE_WINDOW_INTERVAL, RESIDUAL_INIT_WINDOW,
                     USED_ONCE_INIT_RATE)
from .claims.coefficient_certificates import claim_enclosure, theta, upper_sqrt
from .constants import act_moment, act_rms
from .errors import DerivationError
from .exponents import ONE
from .netsor import Combine, Identity, MatMul, Nonlin, Outside, Step, instructions, program
from .graph import DENSE
from .param_geometry import is_lookup_input
from .sde import Undetermined

Interval = tuple[Fraction, Fraction]
Kernel = list[Interval]                        # q_l of each matrix

OPTIMIZER_FIELDS = ("lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")   # `Rule`'s, besides init
LR_REASON = ("lr: its effect is the change of the op output over the steps of training; no proved finite-width "
             f"training-rate certificate is tied to this program ({MLP_TRAINING_STEP_RATE.name} is stated for one muP "
             "SGD step of a one-hidden-layer network with a scalar loss)")
STATE_REASON = "{field}: acts through the optimizer's state over many steps; no finite-width rate theorem covers it"
MARGIN = Fraction(1, 10 ** 9)            # relative widening of sigma, of every q_l and of every quadrature value
Z4 = Fraction(13161, 10 ** 4)            # an upper bound of 3^(1/4) = (E Z⁴)^(1/4)
MIN_KERNEL = 1e-100                      # a smaller non-zero q_l may be float underflow, not a value
MAX_WIDTH_BITS = 1024                    # no width search beyond 2^MAX_WIDTH_BITS


@dataclass(frozen=True)
class MinWidth:
    """P(RMS of ``tensor`` outside [scale / factor, scale * factor]) <= delta for every ``width`` >= `width` (the
    number of coordinates of ``dim``, the tensor's width dims). `width` is certified, not necessarily the least: a
    chain's search can miss the least by rounding, and every larger width is covered because the proved constant M(n)
    is antitone. A parameter of a repeated block has the largest width over its layers; every other field, ``layer``
    included, is that layer's."""
    tensor: str
    dim: str
    scale: float                        # the RMS the parameter's init predicts (`predicted_rms`); 0 if exactly zero
    factor: float
    delta: float
    width: int                          # unbounded: an astronomical value is reported as it is
    claim: str
    approximations: tuple[str, ...]     # the steps the certificate rests on that are not proved or are numerical
    layer: int | None = None            # the layer of a repeated block the width is for


def min_widths(model, factor: float, delta: float, inputs: Mapping[str, Sequence[float]] | None = None, *,
               fixed_init: Mapping[str, str] | None = None) -> dict[str, dict[str, MinWidth | Undetermined]]:
    """Per parameter and coefficient (``"init"``: init_std and multiplier together, then each of `Rule`'s optimizer
    fields it has), the `MinWidth` of its prediction or `Undetermined` with the reason.

    ``factor`` > 1 is the accepted ratio on the RMS, ``delta`` in (0, 1) the failure probability. ``inputs``: for a
    dense graph input, its mean square at every position of the batch the certificate is about, one entry per position
    (equal weights, so only the proportions of the values matter; a one-hot input needs none). The certified
    statistic is the RMS over all those positions and the width dims. ``fixed_init``: parameter name -> reason its
    init is not the engine's draw (its ops are outside). The certificate covers the init forward of Gaussian-init
    programs (`_analyse`, `_used_once`), for any optimizer.
    """
    if not factor > 1:
        raise ValueError(f"factor must exceed 1, got {factor}")
    if not 0 < delta < 1:
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    stated = _stated(model, inputs)
    table = instructions(model, fixed_init)
    predict = _predictor(model)
    out = {}
    uses = {name: [] for name in model.graph.params}
    for op in model.graph.ops:
        if op.param is not None:
            uses[op.param.name].append(op)
    for name in model.graph.params:
        out[name] = {"init": _init(model, table, uses[name], factor, delta, stated, predict)}
        rule = model.rules.get(name)
        for field in OPTIMIZER_FIELDS:
            if rule is not None and getattr(rule, field) is not None:
                out[name][field] = Undetermined(LR_REASON if field == "lr" else STATE_REASON.format(field=field))
    return out


def min_widths_module(traced, scale: Mapping[str, float], factor: float, delta: float, rules, derivation=None,
                      inputs: Mapping[str, Sequence[float]] | None = None):
    """`min_widths` for a traced module (`frontend.trace`) at ``scale``: on the engine-init `GraphModel` of its graph
    with ``rules`` (and ``derivation``, for derived factors) and the base init std the trace recorded. A parameter the
    module initialises to a non-zero constant (zero constants are the graph's `zero_init`) or keeps rescaled is not a
    Gaussian draw: its ops are outside."""
    from . import roles
    from .torch_model import GraphModel, Shape
    base = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}
    blocks = {stream: 1 for stream in roles.blocks(traced.graph)}    # one base block: the scale's depth sets the layers
    base_std = {name: value for name, (kind, value) in traced.base_init.items() if kind == "normal"}
    fixed = {name: f"initialised to the constant {value} by the module"
             for name, (kind, value) in traced.base_init.items() if kind == "const" and value != 0}
    fixed |= {name: "its module init is kept, rescaled (not a zero-mean draw)"
              for name, (kind, _) in traced.base_init.items() if kind == "rescaled"}
    model = GraphModel(traced.graph, derivation, rules, Shape(base, traced.ratios(scale), blocks), base_std).double()
    return min_widths(model, factor, delta, inputs, fixed_init=fixed)


def _stated(model, inputs) -> dict[str, tuple[float, ...]]:
    """The stated mean squares, checked against the graph's dense inputs."""
    dense = {t.name for t in model.graph.tensors.values() if t.producer is None and t.encoding == DENSE}
    stated = {name: tuple(values) for name, values in (inputs or {}).items()}
    if set(stated) - dense:
        raise ValueError(f"inputs {sorted(set(stated) - dense)} are not dense graph inputs (dense: {sorted(dense)})")
    for name, values in stated.items():
        if not values or any(not (math.isfinite(v) and v >= 0) for v in values):
            raise ValueError(f"input {name!r}: state one finite mean square >= 0 per position, got {values}")
    return stated


def _init(model, table, uses, factor, delta, stated, predict) -> MinWidth | Undetermined:
    if len(uses) > 1:
        return Undetermined(f"{uses[0].param.name!r} is used by {len(uses)} ops: the later uses read the same matrix, "
                            "not a fresh draw")
    (op,) = uses
    here = table[op]
    if isinstance(here, MatMul) and here.std == 0:
        return MinWidth(op.output.name, _names(op.param.out_dims), 0.0, factor, delta, 1, "exact: zero init", ())
    stream = model.in_block.get(op)
    layers = (None,) if stream is None else range(model.shape.blocks(model.graph, stream))
    programs = [(layer, program(model, op.output, table, layer)) for layer in layers]  # a zero-init bias: Identity
    outside = next((steps for _, steps in programs if isinstance(steps, Outside)), None)
    if outside is not None:
        return Undetermined(outside.reason)
    if model.unpredicted:           # `predicted_rms` refuses the whole graph, not only the ops upstream of ``op``
        first = next(iter(model.unpredicted.values()))
        return Undetermined(f"{first} (`predicted_rms` predicts no init RMS for any parameter of a graph holding such "
                            "an op)")
    found = [_at_layer(model, steps, op, layer, factor, delta, stated, predict) for layer, steps in programs]
    problems = [r for r in found if isinstance(r, Undetermined)]
    return problems[0] if problems else max(found, key=lambda r: r.width)


def _at_layer(model, steps, op, layer, factor, delta, stated, predict) -> MinWidth | Undetermined:
    """The least width over the certificates the program ``steps`` upstream of ``op`` (at ``layer`` of its block) meets;
    the reason of the class it belongs to (a residual stream, else a chain) when none does."""
    certificates = [_analyse(model, steps, op.output, stated, predict),
                    _used_once(model, steps, op.output, stated, predict, layer or 0)]
    widths = [c.width(factor, delta) for c in certificates if not isinstance(c, Undetermined)]
    found = [w for w in widths if isinstance(w, MinWidth)]
    if found:
        return replace(min(found, key=lambda w: w.width), layer=layer)
    residual = any(isinstance(step.instruction, Combine) for step in steps)
    problems = widths + [certificates[1 if residual else 0]]
    return next(p for p in problems if isinstance(p, Undetermined))


def _names(dims) -> str:
    return " x ".join(d.name for d in dims)


def _spread(x: float) -> Interval:
    """The float x as an interval of relative width `MARGIN` (floats are exact rationals; the margin covers the
    rounding and quadrature error of the prediction)."""
    q = Fraction(x)
    return q * (1 - MARGIN), q * (1 + MARGIN)


def _moment(phi: Nonlin, p: int, q: Interval) -> Interval:
    """An enclosure of E phi(√Q Z)^p, Z ~ N(0, 1), for every variance Q in ``q`` (p = 2 or 4): the quadrature value at
    a float m inside the roots [r1, r2] of ``q``, widened by `MARGIN`, plus a radius. With d = max(r2 - m, m - r1) and L
    the Lipschitz constant the claim proves, |phi(rZ)^p - phi(mZ)^p| <= p L d |Z| W^(p-1), W = |phi(mZ)| + L d |Z| >=
    |phi(rZ)|, for every r in [r1, r2]; E |Z| W^(p-1) is at most sqrt(E phi(mZ)²) + L d (p = 2: Cauchy-Schwarz,
    Minkowski) or 3^(1/4) (E phi(mZ)⁴)^(1/4) + ... (p = 4: Hölder), so nothing is assumed of the monotonicity of the
    moment in r."""
    r1, r2 = claim_enclosure(("sqrt", theta("x"), None), {"x": q})
    mid = float((r1 + r2) / 2)
    m = Fraction(mid)
    d = max(r2 - m, m - r1)
    value = act_rms(phi.fn, mid) ** 2 if p == 2 else act_moment(phi.fn, p, mid)
    low, high = _spread(value)
    slack = phi.lipschitz * d
    reach = upper_sqrt(high) + slack if p == 2 else Z4 * (upper_sqrt(upper_sqrt(high)) + Z4 * slack) ** 3
    radius = p * slack * reach
    return max(low - radius, Fraction(0)), high + radius


def _homogeneous_moments(phi: Nonlin) -> tuple[Interval, Interval]:
    """(G(1), E phi(Z)⁴) of ``phi``."""
    one = (Fraction(1), Fraction(1))
    return _moment(phi, 2, one), _moment(phi, 4, one)


def _embed_scale(matrix: MatMul, x) -> float:
    """sqrt(q_0 / ms(x)) of a matrix on the graph input ``x``: std sqrt(fan_in) (`RESIDUAL_INIT_WINDOW`: s0 = this times
    √ms(x)), a lookup column's std."""
    return matrix.std * (1.0 if is_lookup_input(x) else math.sqrt(matrix.fan_in))


def _exact_zero(tensor, dim, claim, predicted: float, factor, delta) -> MinWidth | Undetermined:
    """The limit is exactly 0: width 1 if the engine predicts 0 as well."""
    if predicted != 0:
        return Undetermined(f"{tensor!r}: the limit is exactly 0 but the engine predicts {predicted:g}")
    return MinWidth(tensor, dim, 0.0, factor, delta, 1, f"{claim} (limit 0: the output is 0)", ())


def _predictor(model):
    """``model.predicted_rms(1, ...)`` at the stated mean squares of the dense inputs (a tuple of (input, mean square)
    pairs; empty: one-hot only), kept per key; a failure is not kept."""
    @functools.lru_cache(maxsize=None)
    def predict(stated: tuple[tuple[str, float], ...]):
        return model.predicted_rms(1, inputs=dict(stated) or None)
    return predict


def _positions(x, stated) -> list[float | None] | Undetermined:
    """The stated mean square of input ``x`` at each position (one-hot: one class, None)."""
    if is_lookup_input(x):
        return [None]
    if x.encoding != DENSE:
        return Undetermined(f"input {x.name!r} ({x.encoding}) has no stated law")
    if x.name not in stated:
        return Undetermined(f"dense input {x.name!r}: state the mean square of its fixed vectors (inputs=)")
    return list(stated[x.name])


def _width_dims(matrices) -> tuple | str:
    """The width dims every matrix of ``matrices`` ((step, matrix, graph input read or None) triples) shares, or why
    they do not: the theorems have n x n matrices after the first, whose output has a dim growing with width."""
    for step, m, _ in matrices:
        if not any(d.size.axes for d in m.out_dims):
            return (f"{step.op.output.name!r}: its output has no dim growing with width ({_names(m.out_dims)}): a "
                    "mean over a fixed number of coordinates does not concentrate in n")
    dims = matrices[0][1].out_dims
    for step, m, x in matrices:
        if m.out_dims != dims or (x is None and m.fan_in_dims != dims):
            return f"{step.op.output.name!r}: not a square matrix on the width dims {_names(dims)}"
    return dims


def _grows(model, steps, matrices, dims) -> str | None:
    """Why a matrix's output scale or sigma, or a stream multiplier, scales with a width axis (the theorems fix
    them)."""
    for axis in sorted({a for d in dims for a in d.size.axes}):
        for step, m, x in matrices:
            rule = model.rules.get(m.matrix)
            drawn = rule is not None and rule.init_std is not None
            init, mult = (rule.init_std, rule.multiplier) if drawn else (ONE, ONE)
            fan = sum((d.size.get(axis) for d in m.fan_in_dims), Fraction(0))
            e = init.get(axis) + mult.get(axis) + step.op.factor.get(axis) + (0 if x is not None and is_lookup_input(x)
                                                                             else fan / 2)
            if e != 0:
                what = "output scale" if x is not None else "sigma"
                return f"{m.matrix!r}: its {what} scales like {axis}^{e}, but the claim holds it fixed as n grows"
        for step in steps:
            factor = step.op.attrs.get("factor")        # an add has none; a derived one is outside (`Primitive.netsor`)
            if isinstance(step.instruction, Combine) and factor is not None and factor.get(axis) != 0:
                return (f"{step.op.output.name!r}: its multiplier scales like {axis}^{factor.get(axis)}, but the claim "
                        "holds it fixed as n grows")
    return None


# ---- plain chains: mlp_init_rate, mlp_init_rate_homogeneous, first_layer_rate ----------------------------------------
class _Certificate(NamedTuple):
    claim: object
    ms: object          # (chain, kernel, n) -> an upper bound of M(n) at the last layer


def _generic_ms(chain, kernel, n) -> Fraction:
    return MLP_INIT_RATE.evaluate(sigma=chain.sigma, lipschitz=chain.lipschitz, phi0=chain.phi0, kernel=kernel,
                                  width=n).ms[-1][1]


def _homogeneous_ms(chain, kernel, n) -> Fraction:
    """`Rates.homMs` at the last layer; q0 = ms(x) of the claim, the chain's first pre-activation q_0 = sigma² q0 (the
    first layer's own sigma is absorbed into the input)."""
    if kernel[0] == (0, 0):
        return Fraction(0)
    sigma = chain.sigma
    q0 = (kernel[0][0] / sigma[1] ** 2, kernel[0][1] / sigma[0] ** 2)
    return MLP_INIT_RATE_HOMOGENEOUS.evaluate(sigma=sigma, gain=chain.gain, fourth=chain.fourth, q0=q0, width=n,
                                              depth=len(kernel)).ms[-1][1]


def _first_layer_ms(chain, kernel, n) -> Fraction:
    return FIRST_LAYER_RATE.evaluate(kernel=kernel[0]).ms[0][1]


class _Position(NamedTuple):
    weight: Fraction
    kernel: Kernel          # enclosures of the limit q_l of each matrix's output: the claims' `Limits.kernel` recursion
    predicted: float        # the engine's predicted mean square of the output


@dataclass(frozen=True)
class _Chain:
    """A chain inside the claims' class: what `MLP_INIT_RATE` (with ``gain`` and ``fourth`` of a homogeneous phi,
    `MLP_INIT_RATE_HOMOGENEOUS`; with no nonlinearity, `FIRST_LAYER_RATE`) is evaluated at."""
    tensor: str
    dim: str
    positions: list[_Position]                   # one per distinct input mean square
    sigma: Interval
    lipschitz: Fraction
    phi0: Interval                               # |phi(0)|
    gain: Interval | None                        # G(1) = E phi(Z)² and E phi(Z)⁴ of a homogeneous phi
    fourth: Interval | None
    certificates: tuple[_Certificate, ...]
    approximations: tuple[str, ...]

    def limit(self) -> Interval:
        """The enclosure of the limit of the output's mean square, averaged over the positions."""
        return (sum(p.weight * p.kernel[-1][0] for p in self.positions),
                sum(p.weight * p.kernel[-1][1] for p in self.positions))

    def predicted(self) -> Fraction:
        """The engine's predicted mean square of the output, averaged over the positions: the value reported."""
        return sum(p.weight * Fraction(p.predicted) for p in self.positions)

    def bound(self, certificate: _Certificate, n: int) -> Fraction:
        """An upper bound of M(n): E(X - q)² <= M(n) / n, composing the positions by `MSE_WINDOW`'s Minkowski part."""
        total = sum(p.weight * upper_sqrt(certificate.ms(self, p.kernel, n)) for p in self.positions)
        return total ** 2

    def width(self, factor: float, delta: float) -> MinWidth | Undetermined:
        found = [self._width(c, factor, delta) for c in self.certificates]
        widths = [w for w in found if isinstance(w, MinWidth)]
        return min(widths, key=lambda w: w.width) if widths else found[0]

    def _width(self, certificate: _Certificate, factor: float, delta: float) -> MinWidth | Undetermined:
        q = self.predicted()
        limit_low, limit_high = self.limit()
        if limit_high == 0:
            return _exact_zero(self.tensor, self.dim, certificate.claim.name, float(q), factor, delta)
        if q <= 0 or limit_low <= 0:
            return Undetermined("the limit's enclosure or the engine's prediction reaches 0 where the other does not")
        # `MSE_WINDOW_INTERVAL`: the limit lies in [q_low, q_high] (the hull holds the reported q too); with F'² = F²
        # min(q_low / q, q / q_high) > 1 the failure probability is <= M / (n (q_low (1 - F'^-2))²).
        q_low, q_high = min(limit_low, q), max(limit_high, q)
        window = Fraction(factor) ** 2 * min(q_low / q, q / q_high)
        t = q_low * (1 - 1 / window) if window > 1 else Fraction(0)
        if t <= 0:
            return Undetermined(f"factor {factor} leaves no room around the prediction once its margin is allowed")
        reach = Fraction(delta) * t ** 2
        width = _least(lambda n: self.bound(certificate, n) <= reach * n)
        if width is None:
            return Undetermined(f"no width below 2^{MAX_WIDTH_BITS} satisfies the bound")
        names = (certificate.claim.name, MSE_WINDOW.name, MSE_WINDOW_INTERVAL.name)
        return MinWidth(self.tensor, self.dim, math.sqrt(float(q)), factor, delta, width, " + ".join(names),
                        self.approximations)


def _certificates(first_layer: bool, homogeneous: bool) -> tuple[_Certificate, ...]:
    """The claims whose hypotheses the chain meets: for the first layer alone, whatever phi, `FIRST_LAYER_RATE` (its
    constant is sharper than the generic one); else `MLP_INIT_RATE`, and `MLP_INIT_RATE_HOMOGENEOUS` for a homogeneous
    phi."""
    if first_layer:
        return (_Certificate(FIRST_LAYER_RATE, _first_layer_ms),)
    return (_Certificate(MLP_INIT_RATE, _generic_ms),) + (
        (_Certificate(MLP_INIT_RATE_HOMOGENEOUS, _homogeneous_ms),) if homogeneous else ())


def _alternation(steps: list[Step]) -> tuple[list[tuple[Step, MatMul]], list[tuple[Step, Nonlin]]] | Undetermined:
    """The matrices and the nonlinearities of ``steps`` in order, zero-init biases (Identity) dropped, or why they do
    not alternate matrix, nonlinearity, matrix, ... ."""
    mats, acts = [], []
    for step in steps:
        match step.instruction:
            case Identity() if step.scale == 1:
                continue
            case Identity():
                return Undetermined(f"{step.op.output.name!r}: a bias output scaled by {step.scale}")
            case Combine():
                return Undetermined(f"{step.op.output.name!r}: a sum of tensors (a residual stream), not a plain chain")
            case MatMul() if step.scale != 1:
                return Undetermined(f"{step.op.output.name!r}: a matrix scaled by {step.scale}, a unit-scaling "
                                    "constant with no derived width law")
            case MatMul() as m if len(mats) == len(acts):
                mats.append((step, m))
            case MatMul():
                return Undetermined(f"{step.op.output.name!r}: a matrix applied to a matrix, no nonlinearity between")
            case Nonlin() as a if len(acts) + 1 == len(mats):
                acts.append((step, a))
            case Nonlin():
                return Undetermined(f"{step.op.output.name!r}: a nonlinearity not applied to a matrix's output")
    return mats, acts


def _analyse(model, steps: list[Step], tensor, stated, predict) -> _Chain | Undetermined:
    """The hypotheses of `MLP_INIT_RATE` as code: input -> W -> (phi -> W)*, zero-init biases between, one phi, the
    same width n on every layer, one sigma on layers >= 2, none of them growing with n, ending at ``tensor``.

    A unit-scaling constant (`GraphModel.op_scale`) is only set on activations: 1 / (the activation's RMS at its
    pre-activation RMS sqrt(q_l)), a function of q_l alone, so it is width-free exactly when the exponents checked in
    `_grows` make q_l so. A matrix carrying one has no derived width law.

    `MLP_INIT_RATE_HOMOGENEOUS` applies when phi declares a homogeneity claim, `FIRST_LAYER_RATE` to a matrix with no
    nonlinearity upstream."""
    found = _alternation(steps)
    if isinstance(found, Undetermined):
        return found
    mats, acts = found
    if not mats:
        return Undetermined(f"{tensor.name!r}: no random matrix upstream, the output is a fixed function of the inputs")
    x = steps[0].op.inputs[0]                                  # the graph input the chain starts at
    fns = {a.fn for _, a in acts}
    if len(fns) > 1:
        return Undetermined(f"the chain mixes activations {sorted(fns)}: the claim has one phi")
    dims = _width_dims([(step, m, x if k == 0 else None) for k, (step, m) in enumerate(mats)])
    if isinstance(dims, str):
        return Undetermined(dims)
    scales = [1.0] + [acts[k - 1][0].scale for k in range(1, len(mats))]
    sigmas = [m.std * s * math.sqrt(m.fan_in) for (_, m), s in zip(mats, scales)]
    if any(not math.isclose(s, sigmas[1], rel_tol=1e-12) for s in sigmas[2:]):
        return Undetermined(f"the matrices after the first have different sigma {sigmas[1:]}: the claim has one "
                            "for them")
    problem = _grows(model, steps, [(step, m, x if k == 0 else None) for k, (step, m) in enumerate(mats)], dims)
    if problem is not None:
        return Undetermined(problem)
    phi = acts[0][1] if acts else None
    silent = [m.std == 0 for _, m in mats]
    kernels = _kernels(model, [(step.op.output.name, step.layer) for step, _ in mats], silent, x, phi, sigmas,
                       _embed_scale(mats[0][1], x), stated, predict)
    if isinstance(kernels, Undetermined):
        return kernels
    sigma = sigmas[-1]
    if not (math.isfinite(sigma) and (sigma > MIN_KERNEL or silent[-1])):
        return Undetermined(f"sigma = {sigma} of the last matrix is not a representable positive float")
    homogeneous = phi is not None and phi.homogeneity is not None and not silent[-1]
    try:
        gain, fourth = _homogeneous_moments(phi) if homogeneous else (None, None)
    except (DerivationError, ValueError, OverflowError, FloatingPointError, MemoryError) as error:
        return Undetermined(f"the homogeneous moments cannot be evaluated: {error}")
    lipschitz, phi0 = (phi.lipschitz, _spread(phi.phi0)) if phi else (Fraction(0), (Fraction(0), Fraction(0)))
    return _Chain(tensor.name, _names(dims), kernels, _spread(sigma), lipschitz, phi0, gain, fourth,
                  _certificates(phi is None, homogeneous), _approximations(acts, x, stated, homogeneous))


def _least(ok) -> int | None:
    """The least n >= 1 with ok(n) as far as a search can tell (squaring up, then bisection); None beyond
    2^MAX_WIDTH_BITS. Outward rounding may break monotonicity, so the search can miss the least width; the n it returns
    satisfies ok, which certifies every n' >= n (M is antitone, `Rates.postConst_antitone` / `Rates.homMs_antitone`, and
    constant for `FIRST_LAYER_RATE`: M(n') <= M(n) <= M_hi(n) <= delta n t² <= delta n' t²)."""
    lo, hi = 0, 1
    while not ok(hi):
        lo, hi = hi, (hi * hi if hi > 1 else 2)
        if (hi - 1).bit_length() > MAX_WIDTH_BITS:                    # hi > 2^MAX_WIDTH_BITS
            return None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return hi


def _limit_kernel(phi, s0: float, sigmas, zero) -> Kernel:
    """The enclosures of q_l of each matrix: q_0 = s0², q_(l+1) = sigma² E phi(√q_l Z)² (`Limits.kernel`), with ``s0``
    and the sigma floats widened by `MARGIN` and the moments by `_moment`. ``zero[l]``: the matrix is silent, or its
    input is 0 and phi(0) = 0 (the claim's degenerate case, where the prediction's correlation map is undefined):
    q_l = 0."""
    kernel: Kernel = []
    for l, off in enumerate(zero):
        if off:
            kernel.append((Fraction(0), Fraction(0)))
            continue
        if l == 0:
            low, high = _spread(s0)
            q = (low ** 2, high ** 2)
        else:
            g = _moment(phi, 2, kernel[-1])
            low, high = _spread(abs(sigmas[l]))
            q = (low ** 2 * g[0], high ** 2 * g[1])
        kernel.append(q)
    return kernel


def _kernels(model, names, silent, x, phi, sigmas, first, stated, predict) -> list[_Position] | Undetermined:
    """Per distinct stated mean square v of the input (one-hot: one class, weight = share of the positions), the limit
    enclosures q_l of `_limit_kernel` (``first`` √v = the first pre-activation's RMS) and the engine's predicted
    mean square of the output; ``names``: (output, layer) per matrix. Any predicted q_l that is not a finite float of at
    least `MIN_KERNEL` (and not structurally 0) is no value to certify."""
    values = _positions(x, stated)
    if isinstance(values, Undetermined):
        return values
    phi0 = 0.0 if phi is None else phi.phi0
    out = []
    for v in sorted(set(values), key=lambda v: -1 if v is None else v):
        zero = []
        for l, off in enumerate(silent):
            zero.append(off or ((v == 0) if l == 0 else (zero[-1] and phi0 == 0)))
        try:
            kernel = _limit_kernel(phi, first * math.sqrt(1.0 if v is None else v), sigmas, zero)
            rms = None if all(zero) else predict(() if v is None else ((x.name, v),))
        except (DerivationError, ValueError, OverflowError, FloatingPointError, MemoryError) as error:
            return Undetermined(f"the engine's prediction cannot be evaluated at this scale: {error}")
        for (name, _), (low, _), off in zip(names, kernel, zero):
            if not off and low <= 0:
                return Undetermined(f"the enclosure of the limit q_l of {name!r} reaches 0: the Lipschitz radius of "
                                    "the moments at the earlier layers, amplified by about L sqrt(q) per layer, "
                                    "exceeds their value")
        predicted = 0.0
        if rms is not None:
            qs = [rms[name][layer] ** 2 for name, layer in names]
            for (name, _), q, off in zip(names, qs, zero):
                if not off and not (math.isfinite(q) and q >= MIN_KERNEL):
                    return Undetermined(f"the predicted limit mean square {q} of {name!r} is not a representable "
                                        "positive float (underflow or overflow)")
            predicted = 0.0 if zero[-1] else qs[-1]
        out.append(_Position(Fraction(values.count(v), len(values)), kernel, predicted))
    return out


def _approximations(acts, x, stated, homogeneous: bool) -> tuple[str, ...]:
    out = []
    if acts and ACTIVATIONS[acts[0][1].fn].second_moment_claim is None:
        out.append(f"q_l: E phi(sqrt(q) Z)^2 of {acts[0][1].fn} by composite Gauss-Legendre quadrature "
                   "(constants.act_rms), not a closed form")
    if homogeneous:
        out.append(f"{MLP_INIT_RATE_HOMOGENEOUS.name}: E phi(Z)^4 of {acts[0][1].fn} by composite Gauss-Legendre "
                   "quadrature (constants.act_moment)")
    if x.name in stated:
        out.append(f"the mean squares of input {x.name!r} are stated (inputs=), not derived")
    out.append(f"sigma and every q_l (floats; their rounding and quadrature error is assumed at most 1e-15 relative) "
               f"widened by the relative margin {float(MARGIN):g} in the unfavourable direction, quadrature values "
               "enclosed over the q_l intervals by `_moment`; the constants, the bound and the comparison are then "
               "exact rational arithmetic with outward rounding to 15 digits")
    return tuple(out)


# ---- the residual MLP: residual_init_window, whose constants are used_once_init_rate's ------------------------------
class _Read(NamedTuple):
    """One matrix of the program and what it reads: ("input", tensor), ("form", coefficients) of the earlier matrices'
    outputs, or ("act", coefficients, nonlinearity, scale) of such a form."""
    step: Step
    matrix: MatMul
    reads: tuple


def _program(steps: list[Step]) -> tuple[list[_Read], dict[int, Fraction]] | Undetermined:
    """The matrices of ``steps`` with what each reads, as linear forms over the earlier matrices' outputs (G-vars) and
    one nonlinearity: add / scale / residual are `Combine`s (exact coefficients), zero-init biases and stream starts
    pass through. Also the form of the last step's output. Undetermined where a step is not of that shape."""
    reads: list[_Read] = []
    values: list[tuple] = []
    for step in steps:
        ins = [("input", step.op.inputs[i]) if s is None else values[s] for i, s in enumerate(step.sources)]
        name = step.op.output.name
        match step.instruction:
            case Identity() if step.scale == 1:
                values.append(ins[0])
            case Identity():
                return Undetermined(f"{name!r}: a bias output scaled by {step.scale}")
            case MatMul() if step.scale != 1:
                return Undetermined(f"{name!r}: a matrix scaled by {step.scale}, a unit-scaling constant with no "
                                    "derived width law")
            case MatMul() as m:
                reads.append(_Read(step, m, ins[0]))
                values.append(("form", {len(reads) - 1: Fraction(1)}))
            case Nonlin() as a if ins[0][0] == "form":
                values.append(("act", ins[0][1], a, step.scale))
            case Nonlin():
                return Undetermined(f"{name!r}: a nonlinearity not applied to a linear combination of matrix outputs")
            case Combine(coefficients=c) if step.scale == 1 and all(v[0] == "form" for v in ins):
                form: dict[int, Fraction] = {}
                for coef, (_, part) in zip(c, ins):
                    for j, w in part.items():
                        form[j] = form.get(j, Fraction(0)) + Fraction(coef) * w
                values.append(("form", form))
            case Combine():
                return Undetermined(f"{name!r}: a sum of something other than matrix outputs, or a scaled sum")
    last = values[-1] if values else None
    if not reads or last is None or last[0] != "form":
        return Undetermined("no random matrix upstream, the output is a fixed function of the inputs")
    return reads, last[1]


def _residual_shape(reads: list[_Read], target: dict[int, Fraction]) -> tuple | str:
    """(a, c, phi, sigma) if the program is the residual MLP of `RESIDUAL_INIT_WINDOW` (up to the embedding's scale a,
    absorbed into s0: instruction 0 reads a graph input, instruction k >= 1 reads phi(a g^0 + c sum_(0<j<k) g^j) with
    the same phi, c and sigma, at least one block) ending at the last matrix's output; else why not."""
    if target != {len(reads) - 1: 1}:
        return "the output is not a matrix output"
    if len(reads) < 2:
        return "the output is the embedding, not a block's (a chain: its own certificate)"
    first, blocks = reads[0], reads[1:]
    if first.reads[0] != "input":
        return f"{first.step.op.output.name!r} reads no graph input"
    a, c, phi, sigma = Fraction(1), None, None, None
    for k, read in enumerate(blocks, start=1):
        name = read.step.op.output.name
        if read.reads[0] != "act":
            return f"{name!r} does not read a nonlinearity of the stream"
        _, form, nonlin, scale = read.reads
        if set(form) != set(range(k)):
            return f"{name!r} does not read the stream of every earlier matrix"
        mine = float(read.matrix.std * scale * math.sqrt(read.matrix.fan_in))
        if phi is None:
            a, phi, sigma = form[0], nonlin, mine
        elif form[0] != a or nonlin != phi or not math.isclose(mine, sigma, rel_tol=1e-12):
            return f"{name!r} reads a different nonlinearity, embedding weight or sigma than the first block"
        for j in range(1, k):
            if c is None:
                c = form[j]
            elif form[j] != c:
                return f"{name!r} weighs matrix {j}'s output differently from the other blocks"
    return a, Fraction(0) if c is None else c, phi, sigma                  # c is unread with one block


def _gaussian_moments(phi: Nonlin | None, q: Interval) -> tuple[Interval, Interval]:
    """(E psi(√Q Z)², E psi(√Q Z)⁴) for psi = ``phi`` (None: a constant 1) over the variance interval ``q``
    (`GAUSS_ITER_WSUM`: the iterated Gaussian integral of psi(Σ a_j u_j) is this average at Q = Σ a_j² v_j)."""
    if phi is None:
        return (Fraction(1), Fraction(1)), (Fraction(1), Fraction(1))
    return _moment(phi, 2, q), _moment(phi, 4, q)


class _Class(NamedTuple):
    weight: Fraction
    read: Fraction                # an upper bound of `uoRead` of the output: M = read²
    mean_square: Interval         # the squared limit RMS
    predicted: float              # the engine's predicted mean square


@dataclass(frozen=True)
class _UsedOnce:
    """The residual MLP at the position classes of its input: what `RESIDUAL_INIT_WINDOW` turns into a width."""
    tensor: str
    dim: str
    classes: list[_Class]
    approximations: tuple[str, ...]

    def width(self, factor: float, delta: float) -> MinWidth | Undetermined:
        claim = RESIDUAL_INIT_WINDOW.name
        low = sum(c.weight * c.mean_square[0] for c in self.classes)
        high = sum(c.weight * c.mean_square[1] for c in self.classes)
        predicted = math.sqrt(sum(float(c.weight) * c.predicted for c in self.classes))
        if high == 0:
            return _exact_zero(self.tensor, self.dim, claim, predicted, factor, delta)
        point = {"x": (low, high)}
        r_lo, r_hi = claim_enclosure(("sqrt", theta("x"), None), point)
        rt = Fraction(predicted)
        if r_lo <= 0 or rt <= 0:
            return Undetermined("the limit's enclosure or the engine's prediction reaches 0 where the other does not")
        # `RESIDUAL_INIT_WINDOW`: the limit r = √Σ_a w_a v_a in [r_lo, r_hi], the reported value rt (the hull holds
        # both); F' = F min(r_lo / rt, rt / r_hi) > 1 gives the failure probability
        # M / (n (r_lo (1 - 1/F'))²), M = Σ_a w_a read_a²
        r_lo, r_hi = min(r_lo, rt), max(r_hi, rt)
        window = Fraction(factor) * min(r_lo / rt, rt / r_hi)
        if window <= 1:
            return Undetermined(f"factor {factor} leaves no room around the prediction once its margin is allowed")
        t = r_lo * (1 - 1 / window)
        m = sum(c.weight * c.read ** 2 for c in self.classes)
        n = max(1, math.ceil(m / (Fraction(delta) * t ** 2)))
        return MinWidth(self.tensor, self.dim, predicted, factor, delta, n, claim, self.approximations)


def _used_once(model, steps: list[Step], tensor, stated, predict, layer: int = 0) -> _UsedOnce | Undetermined:
    """The residual MLP of `RESIDUAL_INIT_WINDOW` upstream of ``tensor``, a block's matrix: an embedding (a matrix on a
    graph input: a one-hot lookup or a dense input of stated mean square), blocks of one matrix each reading act of the
    stream of the earlier matrices' outputs, one act, sigma and branch multiplier, matrices n x n with none of the
    scales growing with n. Its constants are `USED_ONCE_INIT_RATE`'s at that program."""
    found = _program(steps)
    if isinstance(found, Undetermined):
        return found
    reads, target = found
    triples = [(r.step, r.matrix, r.reads[1] if r.reads[0] == "input" else None) for r in reads]
    dims = _width_dims(triples)
    if isinstance(dims, str):
        return Undetermined(dims)
    problem = _grows(model, steps, triples, dims)
    if problem is not None:
        return Undetermined(problem)
    shape = _residual_shape(reads, target)
    if isinstance(shape, str):
        return Undetermined(f"{tensor.name!r}: a used-once program with no executed-forward bridge ("
                            f"{RESIDUAL_INIT_WINDOW.name} covers the blocks W_k act(g^0 + c sum g^j) of the executed "
                            f"residual MLP; {USED_ONCE_INIT_RATE.name} is stated for the abstract `Limits.gvars`): "
                            f"{shape}")
    a, c, phi, sigma = shape
    x = reads[0].reads[1]
    values = _positions(x, stated)
    if isinstance(values, Undetermined):
        return values
    base = _embed_scale(reads[0].matrix, x)                                  # RESIDUAL_INIT_WINDOW: s0 = base √ms(x)
    count = len(reads)
    lip = phi.lipschitz
    weights = [{}] + [{0: Fraction(1), **{j: c for j in range(1, k)}} for k in range(1, count)]
    classes = []
    for v in sorted(set(values), key=lambda v: -1 if v is None else v):
        try:
            rms = predict(() if v is None else ((x.name, v),))
            s0 = _spread(abs(float(a)) * base * (1.0 if v is None else math.sqrt(v)))
            out = USED_ONCE_INIT_RATE.evaluate(
                sigma=[s0] + [_spread(abs(sigma))] * (count - 1), lipschitz=[0] + [lip] * (count - 1), weights=weights,
                moments=lambda k, q: _gaussian_moments(None if k == 0 else phi, q), readouts=[{count - 1: Fraction(1)}])
        except (DerivationError, ValueError, OverflowError, FloatingPointError, MemoryError) as error:
            return Undetermined(f"the engine's prediction or the limit constants cannot be evaluated at this scale: "
                                f"{error}")
        classes.append(_Class(Fraction(values.count(v), len(values)), out.read[0][1], out.mean_square[0],
                              rms[tensor.name][layer] ** 2))
    notes = [f"G_k and the fourth moment of {phi.fn}(√Q Z) over the limit variances Q: composite Gauss-Legendre "
             "quadrature at the middle of the interval plus a Lipschitz radius "
             f"({GAUSS_ITER_WSUM.name} makes them the iterated Gaussian integrals)"]
    if not is_lookup_input(x):
        notes.append(f"the first layer is the executed n x fan_in layer of s = std sqrt(fan_in) on the inputs of the "
                     f"stated mean squares ({RESIDUAL_INIT_WINDOW.name})")
    if x.name in stated:
        notes.append(f"the mean squares of input {x.name!r} are stated (inputs=), not derived")
    notes.append(f"sigma and the quadrature values (floats, error assumed at most 1e-15 relative) widened by the "
                 f"relative margin {float(MARGIN):g}; the constants, the window and the comparison are exact rational "
                 "arithmetic with outward rounding to 15 digits")
    return _UsedOnce(tensor.name, _names(dims), classes, tuple(notes))
