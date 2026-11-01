"""The width from which an init-scale prediction holds, from a proved finite-width rate.

`min_widths` certifies, for every parameter, that the RMS of its op output at init is within a factor F of
`GraphModel.predicted_rms` with probability at least 1 - delta, for every width n >= `MinWidth.width`; or says why it
cannot (`sde.Undetermined`). A parameter of a repeated block is certified at every layer (the program is unrolled,
`netsor.program`; a matrix tied across depth is outside). The certificates, each read through its claim's evaluator, so
the number is what the generated Lean statement states, and the least width among those whose hypotheses the program
meets is reported (`MinWidth.claim` names it):

* plain chains, input -> W -> (phi -> W)*: `claims.MLP_INIT_RATE` (any Lipschitz phi), and for a phi that declares
  `Activation.homogeneity_claim` (relu) `claims.MLP_INIT_RATE_HOMOGENEOUS`, whose exact gain gives growth linear in depth.
  Mean-square rates, turned into the window probability by `claims.MSE_WINDOW_INTERVAL` (Chebyshev around the
  prediction, the limit anywhere in its enclosure) and combined over positions by `claims.MSE_WINDOW` (Minkowski);
* the residual MLP of `claims.RESIDUAL_INIT_RATE` (an embedding, then blocks g^k = W_k act(g^0 + c sum_j g^j) with one
  act, sigma and c; the add / scale / residual ops are `netsor.Combine` instructions): RMS-scale rates with the
  constants of `claims.USED_ONCE_INIT_RATE`, the embedding by `claims.EMBED_LAW`, the limits by `claims.GAUSS_ITER_WSUM`,
  the window by `claims.RMS_WINDOW`. A used-once program of any other shape has no theorem tying the executed forward to
  the abstract program (`used_once_init_rate` is stated for `Limits.gvars`) and is undetermined.

The hypotheses are the class matchers `_analyse` and `_used_once`: Gaussian-init matrices with one nonlinearity of a
proved Lipschitz constant in between, read off the graph by each primitive's `netsor`. The a.e. measurability the
windows need holds because the executed statistic is a continuous function of the Gaussian weights. Training
coefficients have no rate theorem.

The constants are loose (Chebyshev, plus the claims' slack), so a width is sufficient, not tight (relu chain layers 0-3:
15, 52, 89, 127; the generic constant: 29, 1398, 6898, 28787; F = 2, delta = 1/4). The bounds and the comparisons are
exact rational arithmetic (a width beyond float range is returned as the integer it is); the float inputs (sigma,
the predicted limits, the quadrature values) are widened by a stated relative margin first.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Mapping, NamedTuple, Sequence

from .activations import ACTIVATIONS
from .claims import (EMBED_LAW, GAUSS_ITER_WSUM, MLP_INIT_RATE, MLP_INIT_RATE_HOMOGENEOUS, MLP_TRAINING_STEP_RATE,
                     MSE_WINDOW, MSE_WINDOW_INTERVAL, RESIDUAL_INIT_RATE, RMS_WINDOW, USED_ONCE_INIT_RATE)
from .claims.coefficient_certificates import claim_enclosure, theta, upper_sqrt
from .constants import act_fourth, act_rms
from .exponents import ONE
from .netsor import Combine, Identity, MatMul, Nonlin, Outside, Step, instructions, program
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
MIN_KERNEL = 1e-100                      # a smaller non-zero q_l may be float underflow, not a value
MAX_WIDTH_BITS = 1024                    # no width search beyond 2^MAX_WIDTH_BITS


@dataclass(frozen=True)
class MinWidth:
    """P(RMS of ``tensor`` outside [scale / factor, scale * factor]) <= delta for every ``width`` >= `width` (the
    number of coordinates of ``dim``, the tensor's width dims), at ``layer`` of its block (the worst layer). `width` is
    certified, not necessarily the least: a chain's search can miss the least by rounding, and every larger width is
    covered because the proved constant M(n) is antitone."""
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
    (equal weights, so only the proportions of the values matter; a one-hot input needs none). The certified statistic is the RMS over all those positions and the width
    dims. ``fixed_init``: parameter name -> reason its init is not the engine's draw (its ops are outside). The
    certificate covers the init forward of Gaussian-init programs (`_analyse`, `_used_once`), for any optimizer.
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
    module initialises to a non-zero constant (zero constants are the graph's `zero_init`) is not a Gaussian draw: its
    ops are outside."""
    from . import roles
    from .torch_model import GraphModel, Shape
    base = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}
    blocks = {stream: 1 for stream in roles.blocks(traced.graph)}           # one base block: the scale's depth sets the layers
    base_std = {name: value for name, (kind, value) in traced.base_init.items() if kind == "normal"}
    constants = {name: f"initialised to the constant {value} by the module"
                 for name, (kind, value) in traced.base_init.items() if kind == "const" and value != 0}
    model = GraphModel(traced.graph, derivation, rules, Shape(base, traced.ratios(scale), blocks), base_std).double()
    return min_widths(model, factor, delta, inputs, fixed_init=constants)


def _stated(model, inputs) -> dict[str, tuple[float, ...]]:
    """The stated mean squares, checked against the graph's dense inputs."""
    dense = {t.name for t in model.graph.tensors.values() if t.producer is None and t.encoding == "dense"}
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
    found = [_at_layer(model, table, op, layer, factor, delta, stated, predict) for layer in layers]
    problems = [r for r in found if isinstance(r, Undetermined)]
    return problems[0] if problems else max(found, key=lambda r: r.width)


def _at_layer(model, table, op, layer, factor, delta, stated, predict) -> MinWidth | Undetermined:
    """The least width over the certificates the program upstream of ``op`` (at ``layer`` of its block) meets; the
    reason of the class it belongs to (a residual stream, else a chain) when none does."""
    steps = program(model, op.output, table, layer)           # a zero-init bias passes its input through (Identity)
    if isinstance(steps, Outside):
        return Undetermined(steps.reason)
    certificates = [_analyse(model, steps, op.output, stated, predict, layer or 0),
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


def _hull(values: Sequence[float]) -> Interval:
    """The interval of relative margin `MARGIN` around the smallest and the largest of ``values``."""
    return Fraction(min(values)) * (1 - MARGIN), Fraction(max(values)) * (1 + MARGIN)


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
    if x.encoding != "dense":
        return Undetermined(f"input {x.name!r} ({x.encoding}) has no stated law")
    if x.name not in stated:
        return Undetermined(f"dense input {x.name!r}: state the mean square of its fixed vectors (inputs=)")
    return list(stated[x.name])


def _width_dims(matrices) -> tuple | str:
    """The width dims every matrix of ``matrices`` ((step, matrix, graph input read or None) triples) shares, or why they
    do not: the theorems have n x n matrices after the first, whose output has a dim growing with width."""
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
    """Why a matrix's output scale or sigma, or a stream multiplier, scales with a width axis (the theorems fix them)."""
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
            factor = step.op.attrs.get("factor")           # an add has none; a derived one is outside (`Primitive.netsor`)
            if isinstance(step.instruction, Combine) and factor is not None and factor.get(axis) != 0:
                return (f"{step.op.output.name!r}: its multiplier scales like {axis}^{factor.get(axis)}, but the claim "
                        "holds it fixed as n grows")
    return None


# ---- plain chains: mlp_init_rate, mlp_init_rate_homogeneous ----------------------------------------------------------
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


@dataclass(frozen=True)
class _Chain:
    """A chain inside the claims' class: what `MLP_INIT_RATE` (and, with ``gain`` and ``fourth`` of a homogeneous phi,
    `MLP_INIT_RATE_HOMOGENEOUS`) is evaluated at."""
    tensor: str
    dim: str
    kernels: list[tuple[Fraction, Kernel]]       # (weight, kernel) per distinct input mean square
    sigma: Interval
    lipschitz: Fraction
    phi0: float
    gain: Interval | None                        # G(1) = E phi(Z)² and E phi(Z)⁴ of a homogeneous phi
    fourth: Interval | None
    approximations: tuple[str, ...]

    def interval(self) -> Interval:
        """The output's mean square, averaged over the positions: the last layer's (lo, hi)."""
        return sum(w * k[-1][0] for w, k in self.kernels), sum(w * k[-1][1] for w, k in self.kernels)

    def limit(self) -> Fraction:
        """The predicted mean square of the output: the middle of its interval."""
        low, high = self.interval()
        return (low + high) / 2

    def certificates(self) -> list[_Certificate]:
        return [_Certificate(MLP_INIT_RATE, _generic_ms)] + (
            [] if self.gain is None else [_Certificate(MLP_INIT_RATE_HOMOGENEOUS, _homogeneous_ms)])

    def bound(self, certificate: _Certificate, n: int) -> Fraction:
        """An upper bound of M(n): E(X - q)² <= M(n) / n, composing the positions by `MSE_WINDOW`'s Minkowski part."""
        total = sum(w * upper_sqrt(certificate.ms(self, k, n)) for w, k in self.kernels)
        return total ** 2

    def width(self, factor: float, delta: float) -> MinWidth | Undetermined:
        found = [self._width(c, factor, delta) for c in self.certificates()]
        widths = [w for w in found if isinstance(w, MinWidth)]
        return min(widths, key=lambda w: w.width) if widths else found[0]

    def _width(self, certificate: _Certificate, factor: float, delta: float) -> MinWidth | Undetermined:
        q = self.limit()
        q_low, q_high = self.interval()
        if q == 0:
            return MinWidth(self.tensor, self.dim, 0.0, factor, delta, 1,
                            f"{certificate.claim.name} (q = 0: the output is 0)", ())
        # `MSE_WINDOW_INTERVAL`: the limit lies anywhere in [q_low, q_high], the reported value is q; with F'² = F² min(q_low
        # / q, q / q_high) > 1 the failure probability is <= M / (n (q_low (1 - F'^-2))²).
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
                return Undetermined(f"{step.op.output.name!r}: a matrix scaled by {step.scale}, a unit-scaling constant "
                                    "with no derived width law")
            case MatMul() as m if len(mats) == len(acts):
                mats.append((step, m))
            case MatMul():
                return Undetermined(f"{step.op.output.name!r}: a matrix applied to a matrix, no nonlinearity between")
            case Nonlin() as a if len(acts) + 1 == len(mats):
                acts.append((step, a))
            case Nonlin():
                return Undetermined(f"{step.op.output.name!r}: a nonlinearity not applied to a matrix's output")
    return mats, acts


def _homogeneous_moments(fn: str) -> tuple[Interval, Interval]:
    """(G(1), E phi(Z)⁴) of ``fn`` by `constants` quadrature, widened by `MARGIN`."""
    return _hull([act_rms(fn, 1.0) ** 2]), _hull([act_fourth(fn, 1.0)])


def _analyse(model, steps: list[Step], tensor, stated, predict, layer: int = 0) -> _Chain | Undetermined:
    """The hypotheses of `MLP_INIT_RATE` as code: input -> W -> (phi -> W)*, zero-init biases between, one phi, the
    same width n on every layer, one sigma on layers >= 2, none of them growing with n, ending at ``tensor``.

    A unit-scaling constant (`GraphModel.op_scale`) is only set on activations: 1 / (the activation's RMS at its
    pre-activation RMS sqrt(q_l)), a function of q_l alone, so it is width-free exactly when the exponents checked in
    `_grows` make q_l so. A matrix carrying one has no derived width law.

    `MLP_INIT_RATE_HOMOGENEOUS` applies when phi declares a homogeneity claim. At the first layer its bound does not
    involve phi (h^1 is linear in x), so a chain with no nonlinearity upstream takes a homogeneous activation of the
    registry as the witness."""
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
    lipschitz, phi0 = (acts[0][1].lipschitz, acts[0][1].phi0) if acts else (Fraction(0), 0.0)
    silent = [m.std == 0 for _, m in mats]
    kernels = _kernels(model, [(step.op.output.name, step.layer) for step, _ in mats], silent, x, phi0, stated, predict)
    if isinstance(kernels, Undetermined):
        return kernels
    sigma = sigmas[-1]
    if not (math.isfinite(sigma) and (sigma > MIN_KERNEL or silent[-1])):
        return Undetermined(f"sigma = {sigma} of the last matrix is not a representable positive float")
    homogeneous = acts[0][1].homogeneity if acts else next(
        (a.homogeneity_claim for a in ACTIVATIONS.values() if a.homogeneity_claim), None)
    witness = acts[0][1].fn if acts else next((fn for fn, a in ACTIVATIONS.items() if a.homogeneity_claim), None)
    gain, fourth = _homogeneous_moments(witness) if homogeneous is not None and not silent[-1] else (None, None)
    return _Chain(tensor.name, _names(dims), kernels, _spread(sigma), lipschitz, phi0, gain, fourth,
                  _approximations(acts, x, stated, witness if gain is not None else None))


def _least(ok) -> int | None:
    """The least n >= 1 with ok(n) as far as a search can tell (squaring up, then bisection); None beyond
    2^MAX_WIDTH_BITS. Outward rounding may break monotonicity, so the search can miss the least width; the n it returns
    satisfies ok, which certifies every n' >= n (M is antitone: M(n') <= M(n) <= M_hi(n) <= delta n t² <= delta n' t²)."""
    lo, hi = 0, 1
    while not ok(hi):
        lo, hi = hi, (hi * hi if hi > 1 else 2)
        if (hi - 1).bit_length() > MAX_WIDTH_BITS:                    # hi > 2^MAX_WIDTH_BITS
            return None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return hi


def _kernels(model, names, silent, x, phi0, stated, predict) -> list[tuple[Fraction, Kernel]] | Undetermined:
    """(weight, [(lo, hi) of q_l of each matrix's output]) per distinct stated mean square of the input (one-hot: one
    class), q_l the squared `predicted_rms` widened by `MARGIN`; ``names``: (output, layer) per matrix. A layer is exactly
    0 when its matrix has std 0, or its input is 0 and phi(0) = 0 (the claim's degenerate case, where the prediction's
    correlation map is undefined); any other q_l that is not a finite float of at least `MIN_KERNEL` is no value to
    certify."""
    values = _positions(x, stated)
    if isinstance(values, Undetermined):
        return values
    out = []
    for v in sorted(set(values), key=lambda v: -1 if v is None else v):
        dead = []
        for k, off in enumerate(silent):
            dead.append(off or ((v == 0) if k == 0 else (dead[-1] and phi0 == 0)))
        if all(dead):
            k = [(Fraction(0), Fraction(0))] * len(names)
        else:
            try:
                rms = predict(() if v is None else ((x.name, v),))
            except (ValueError, OverflowError, FloatingPointError, MemoryError) as error:
                return Undetermined(f"the engine's prediction cannot be evaluated at this scale: {error}")
            qs = [rms[name][layer] ** 2 for name, layer in names]
            for (name, _), q, zero in zip(names, qs, dead):
                if not zero and not (math.isfinite(q) and q >= MIN_KERNEL):
                    return Undetermined(f"the predicted limit mean square {q} of {name!r} is not a representable "
                                        "positive float (underflow or overflow)")
            k = [(Fraction(0), Fraction(0)) if zero else _spread(q) for q, zero in zip(qs, dead)]
        out.append((Fraction(values.count(v), len(values)), k))
    return out


def _approximations(acts, x, stated, witness=None) -> tuple[str, ...]:
    out = []
    if acts and ACTIVATIONS[acts[0][1].fn].second_moment_claim is None:
        out.append(f"q_l: E phi(sqrt(q) Z)^2 of {acts[0][1].fn} by composite Gauss-Legendre quadrature "
                   "(constants.act_rms), not a closed form")
    if witness is not None:
        out.append(f"{MLP_INIT_RATE_HOMOGENEOUS.name}: E phi(Z)^4 of {witness} by composite Gauss-Legendre quadrature "
                   "(constants.act_fourth)" + ("" if acts else f"; no nonlinearity upstream: {witness} witnesses the "
                                               "first layer, whose bound does not involve phi"))
    if x.name in stated:
        out.append(f"the mean squares of input {x.name!r} are stated (inputs=), not derived")
    out.append(f"sigma and every q_l (floats; their rounding and quadrature error is assumed at most 1e-15 relative) "
               f"widened by the relative margin {float(MARGIN):g} in the unfavourable direction; the constants, the "
               "bound and the comparison are then exact rational arithmetic with outward rounding to 15 digits")
    return tuple(out)


# ---- the residual MLP: residual_init_rate, used_once_init_rate -------------------------------------------------------
class _Read(NamedTuple):
    """One matrix of the program and what it reads: ("input", tensor), ("form", coefficients) of the earlier matrices'
    outputs, or ("act", coefficients, nonlinearity, scale) of such a form."""
    step: Step
    matrix: MatMul
    reads: tuple


def _program(steps: list[Step]) -> tuple[list[_Read], dict[int, Fraction]] | Undetermined:
    """The matrices of ``steps`` with what each reads, as linear forms over the earlier matrices' outputs (G-vars) and
    one nonlinearity: add / scale / residual are `Combine`s (exact coefficients), zero-init biases and stream starts pass
    through. Also the form of the last step's output. Undetermined where a step is not of that shape."""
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
    """(a, c, phi, sigma) if the program is the residual MLP of `RESIDUAL_INIT_RATE` (up to the embedding's scale a,
    absorbed into s0: instruction 0 reads a graph input, instruction k >= 1 reads phi(a g^0 + c sum_(0<j<k) g^j) with the
    same phi, c and sigma; no blocks: phi None) ending at the last matrix's output; else why not."""
    if target != {len(reads) - 1: 1}:
        return "the output is not a matrix output"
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
    return a, Fraction(0) if c is None else c, phi, 0.0 if sigma is None else sigma


def _gaussian_moments(fn: str | None, q: Interval) -> tuple[Interval, Interval]:
    """(E psi(√Q Z)², E psi(√Q Z)⁴) for psi = ``fn`` (None: a constant 1) at the variance interval ``q``, by quadrature
    at the ends (`GAUSS_ITER_WSUM`: the iterated Gaussian integral of psi(Σ a_j u_j) is this average at Q = Σ a_j² v_j)."""
    if fn is None:
        return (Fraction(1), Fraction(1)), (Fraction(1), Fraction(1))
    roots = [math.sqrt(float(end)) for end in q]
    return (_hull([act_rms(fn, r) ** 2 for r in roots]), _hull([act_fourth(fn, r) for r in roots]))


class _Class(NamedTuple):
    weight: Fraction
    read: Fraction                # an upper bound of `uoRead` of the output: M = read²
    mean_square: Interval         # the squared limit RMS
    predicted: float              # the engine's predicted mean square


@dataclass(frozen=True)
class _UsedOnce:
    """The residual MLP at the position classes of its input: what `RMS_WINDOW` turns into a width."""
    tensor: str
    dim: str
    classes: list[_Class]
    approximations: tuple[str, ...]

    def width(self, factor: float, delta: float) -> MinWidth | Undetermined:
        claim = f"{RESIDUAL_INIT_RATE.name} + {RMS_WINDOW.name}"
        low = sum(c.weight * c.mean_square[0] for c in self.classes)
        high = sum(c.weight * c.mean_square[1] for c in self.classes)
        predicted = math.sqrt(sum(float(c.weight) * c.predicted for c in self.classes))
        if high == 0:
            return MinWidth(self.tensor, self.dim, predicted, factor, delta, 1, f"{claim} (limit 0: the output is 0)", ())
        point = {"x": (low, high)}
        r_lo, r_hi = claim_enclosure(("sqrt", theta("x"), None), point)
        rt = Fraction(predicted)
        if r_lo <= 0 or rt <= 0:
            return Undetermined("the limit's enclosure or the engine's prediction reaches 0 where the other does not")
        # `RMS_WINDOW`: the limit in [r_lo, r_hi], the reported value rt (the hull holds both); F' = F min(r_lo / rt, rt /
        # r_hi) > 1 gives the failure probability M / (n (r_lo (1 - 1/F'))²), M = Σ_a w_a read_a² (positions: Minkowski)
        r_lo, r_hi = min(r_lo, rt), max(r_hi, rt)
        window = Fraction(factor) * min(r_lo / rt, rt / r_hi)
        if window <= 1:
            return Undetermined(f"factor {factor} leaves no room around the prediction once its margin is allowed")
        t = r_lo * (1 - 1 / window)
        m = sum(c.weight * c.read ** 2 for c in self.classes)
        n = max(1, math.ceil(m / (Fraction(delta) * t ** 2)))
        return MinWidth(self.tensor, self.dim, predicted, factor, delta, n, claim, self.approximations)


def _used_once(model, steps: list[Step], tensor, stated, predict, layer: int = 0) -> _UsedOnce | Undetermined:
    """The residual MLP of `RESIDUAL_INIT_RATE` upstream of ``tensor``: an embedding (a matrix on a graph input: a
    one-hot lookup or a dense input of stated mean square, `EMBED_LAW`), blocks of one matrix each reading act of the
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
                            f"{RESIDUAL_INIT_RATE.name} covers the embedding and the blocks W_k act(g^0 + c sum g^j) of "
                            f"the residual MLP; {USED_ONCE_INIT_RATE.name} is stated for the abstract `Limits.gvars`): {shape}")
    a, c, phi, sigma = shape
    x = reads[0].reads[1]
    values = _positions(x, stated)
    if isinstance(values, Undetermined):
        return values
    embed = reads[0].matrix
    base = embed.std * (1.0 if is_lookup_input(x) else math.sqrt(embed.fan_in))      # EMBED_LAW: s0 = base √ms(x)
    count = len(reads)
    fn = None if phi is None else phi.fn
    lip = Fraction(0) if phi is None else phi.lipschitz
    weights = [{}] + [{0: Fraction(1), **{j: c for j in range(1, k)}} for k in range(1, count)]
    classes = []
    for v in sorted(set(values), key=lambda v: -1 if v is None else v):
        try:
            rms = predict(() if v is None else ((x.name, v),))
            s0 = _spread(abs(float(a)) * base * (1.0 if v is None else math.sqrt(v)))
            out = USED_ONCE_INIT_RATE.evaluate(
                sigma=[s0] + [_spread(sigma)] * (count - 1), lipschitz=[0] + [lip] * (count - 1), weights=weights,
                moments=lambda k, q: _gaussian_moments(None if k == 0 else fn, q), readouts=[{count - 1: Fraction(1)}])
        except (ValueError, OverflowError, FloatingPointError, MemoryError) as error:
            return Undetermined(f"the engine's prediction or the limit constants cannot be evaluated at this scale: "
                                f"{error}")
        classes.append(_Class(Fraction(values.count(v), len(values)), out.read[0][1], out.mean_square[0],
                              rms[tensor.name][layer] ** 2))
    notes = [f"G_k and the fourth moment of {fn}(√Q Z) at the limit variances Q: composite Gauss-Legendre quadrature "
             f"({GAUSS_ITER_WSUM.name} makes them the iterated Gaussian integrals), widened by the margin"
             if fn is not None else "", f"the first layer is the constant-input G-var of s0 = std sqrt(fan_in ms(x)) "
             f"({EMBED_LAW.name})" if not is_lookup_input(x) else ""]
    if x.name in stated:
        notes.append(f"the mean squares of input {x.name!r} are stated (inputs=), not derived")
    notes.append(f"sigma and the quadrature values (floats, error assumed at most 1e-15 relative) widened by the "
                 f"relative margin {float(MARGIN):g}; the constants, the window and the comparison are exact rational "
                 "arithmetic with outward rounding to 15 digits")
    return _UsedOnce(tensor.name, _names(dims), classes, tuple(n for n in notes if n))
