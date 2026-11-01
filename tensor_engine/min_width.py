"""The width from which an init-scale prediction holds, from a proved finite-width rate.

`min_widths` certifies, for every parameter, that the RMS of its op output at init is within a factor F of
`GraphModel.predicted_rms` with probability at least 1 - delta, for every width n >= `MinWidth.width`; or says why it
cannot (`sde.Undetermined`). The constant is `claims.MLP_INIT_RATE` (E(X - q)² <= M(n) / n for X the mean square of
the layer's output), read through its evaluator, so the number is what the generated Lean statement states. The
claim's hypotheses are the class matcher `_analyse`: Gaussian-init matrices with one nonlinearity of a proved Lipschitz
constant in between, read off the graph by each primitive's `netsor`. `claims.MSE_WINDOW` turns M(n) into the window
probability (Chebyshev) and combines the batch positions (Minkowski, weights >= 0); its AEMeasurable hypothesis holds
because the executed mean square is a continuous function of the Gaussian weights. Training coefficients have no rate
theorem.

The constants are loose (Chebyshev, plus the claim's per-layer slack), so a width is sufficient, not tight, and it grows
about 4-5x per layer after the first (widths 29, 1398, 6898, 28787 for relu, F = 2, delta = 0.25). The bound and the
comparison are exact rational arithmetic (a width beyond float range is returned as the integer it is); the float
inputs (sigma, q_l) are widened by a stated relative margin first.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Mapping, Sequence

from .activations import ACTIVATIONS
from .claims import MLP_INIT_RATE, MLP_TRAINING_STEP_RATE, MSE_WINDOW
from .claims.coefficient_certificates import upper_sqrt
from .exponents import ONE
from .netsor import Identity, MatMul, Nonlin, Outside, Step, instructions, program
from .param_geometry import is_lookup_input
from .sde import Undetermined

Kernel = list[tuple[Fraction, Fraction]]       # (lo, hi) of q_l per matrix

OPTIMIZER_FIELDS = ("lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")   # `Rule`'s, besides init
LR_REASON = ("lr: its effect is the change of the op output over the steps of training; no proved finite-width "
             f"training-rate certificate is tied to this program ({MLP_TRAINING_STEP_RATE.name} is stated for one muP "
             "SGD step of a one-hidden-layer network with a scalar loss)")
STATE_REASON = "{field}: acts through the optimizer's state over many steps; no finite-width rate theorem covers it"
MARGIN = Fraction(1, 10 ** 9)            # relative widening of sigma and of every q_l before the exact evaluation
MIN_KERNEL = 1e-100                      # a smaller non-zero q_l may be float underflow, not a value
MAX_WIDTH_BITS = 1024                    # no width search beyond 2^MAX_WIDTH_BITS


@dataclass(frozen=True)
class MinWidth:
    """P(RMS of ``tensor`` outside [scale / factor, scale * factor]) <= delta for every ``width`` >= `width` (the
    number of coordinates of ``dim``, the tensor's width dims). `width` is certified, not necessarily the least: the
    search can miss the least by rounding, and every larger width is covered because the proved constant M(n) is
    antitone."""
    tensor: str
    dim: str
    scale: float                        # the RMS the parameter's init predicts (`predicted_rms`); 0 if exactly zero
    factor: float
    delta: float
    width: int                          # unbounded: an astronomical value is reported as it is
    claim: str
    approximations: tuple[str, ...]     # the steps the certificate rests on that are not proved or are numerical


def min_widths(model, factor: float, delta: float, inputs: Mapping[str, Sequence[float]] | None = None, *,
               fixed_init: Mapping[str, str] | None = None) -> dict[str, dict[str, MinWidth | Undetermined]]:
    """Per parameter and coefficient (``"init"``: init_std and multiplier together, then each of `Rule`'s optimizer
    fields it has), the `MinWidth` of its prediction or `Undetermined` with the reason.

    ``factor`` > 1 is the accepted ratio on the RMS, ``delta`` in (0, 1) the failure probability. ``inputs``: for a
    dense graph input, its mean square at every position of the batch the certificate is about, one entry per position
    (equal weights, so only the proportions of the values matter; a one-hot input needs none). The certified statistic is
    the RMS over all those positions and the width dims. ``fixed_init``: parameter name -> reason its init is not the
    engine's draw (its ops are outside). The certificate covers the init forward of Gaussian-init chains (`_analyse`),
    for any optimizer.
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
    blocks = {stream: 1 for stream in roles.blocks(traced.graph)}           # block ops are outside: one copy suffices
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
    steps = program(model, op.output, table)                  # a zero-init bias passes its input through (Identity)
    if isinstance(steps, Outside):
        return Undetermined(steps.reason)
    chain = _analyse(model, steps, op.output, stated, predict)
    return chain if isinstance(chain, Undetermined) else chain.width(factor, delta)


def _names(dims) -> str:
    return " x ".join(d.name for d in dims)


def _spread(x: float) -> tuple[Fraction, Fraction]:
    """The float x as an interval of relative width `MARGIN` (floats are exact rationals; the margin covers the
    rounding and quadrature error of the prediction)."""
    q = Fraction(x)
    return q * (1 - MARGIN), q * (1 + MARGIN)


@dataclass(frozen=True)
class _Chain:
    """A chain inside the claim's class: what `MLP_INIT_RATE` is evaluated at."""
    tensor: str
    dim: str
    kernels: list[tuple[Fraction, Kernel]]       # (weight, kernel) per distinct input mean square
    sigma: tuple[Fraction, Fraction]
    lipschitz: Fraction
    phi0: float
    approximations: tuple[str, ...]

    def interval(self) -> tuple[Fraction, Fraction]:
        """The output's mean square, averaged over the positions: the last layer's (lo, hi)."""
        return sum(w * k[-1][0] for w, k in self.kernels), sum(w * k[-1][1] for w, k in self.kernels)

    def limit(self) -> Fraction:
        """The predicted mean square of the output: the middle of its interval."""
        low, high = self.interval()
        return (low + high) / 2

    def bound(self, n: int) -> Fraction:
        """An upper bound of M(n): E(X - q)² <= M(n) / n, composing the positions by `mse_window`'s Minkowski part."""
        total = sum(w * upper_sqrt(MLP_INIT_RATE.evaluate(sigma=self.sigma, lipschitz=self.lipschitz, phi0=self.phi0,
                                                          kernel=k, width=n).ms[-1][1]) for w, k in self.kernels)
        return total ** 2

    def width(self, factor: float, delta: float) -> MinWidth | Undetermined:
        q = self.limit()
        q_low, q_high = self.interval()
        if q == 0:
            return MinWidth(self.tensor, self.dim, 0.0, factor, delta, 1,
                            f"{MLP_INIT_RATE.name} (q = 0: the output is 0)", ())
        # The window is [q / F^2, F^2 q] for the prediction q, the limit xs lies anywhere in [q_low, q_high]. `mse_window`
        # at xs with F'^2 = F^2 min(q_low / q, q / q_high) has its window [xs / F'^2, F'^2 xs] inside it for every such
        # xs, so the failure probability is <= M / (n (xs (1 - F'^-2))^2), largest at xs = q_low.
        window = Fraction(factor) ** 2 * min(q_low / q, q / q_high)
        t = q_low * (1 - 1 / window) if window > 1 else Fraction(0)
        if t <= 0:
            return Undetermined(f"factor {factor} leaves no room around the prediction once its margin is allowed")
        reach = Fraction(delta) * t ** 2
        width = _least(lambda n: self.bound(n) <= reach * n)
        if width is None:
            return Undetermined(f"no width below 2^{MAX_WIDTH_BITS} satisfies the bound")
        return MinWidth(self.tensor, self.dim, math.sqrt(float(q)), factor, delta, width,
                        f"{MLP_INIT_RATE.name} + {MSE_WINDOW.name}", self.approximations)


def _predictor(model):
    """``model.predicted_rms(1, ...)`` at an input's mean square (None: one-hot), kept per (input, value); a failure is
    not kept."""
    @functools.lru_cache(maxsize=None)
    def predict(name: str, mean_square: float | None):
        return model.predicted_rms(1, inputs=None if mean_square is None else {name: mean_square})
    return predict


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


def _analyse(model, steps: list[Step], tensor, stated, predict) -> _Chain | Undetermined:
    """The hypotheses of `MLP_INIT_RATE` as code: input -> W -> (phi -> W)*, zero-init biases between, one phi, the
    same width n on every layer, one sigma on layers >= 2, none of them growing with n, ending at ``tensor``.

    A unit-scaling constant (`GraphModel.op_scale`) is only set on activations: 1 / (the activation's RMS at its
    pre-activation RMS sqrt(q_l)), a function of q_l alone, so it is width-free exactly when the exponents checked in
    `_grows` make q_l so. A matrix carrying one has no derived width law."""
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
    for step, m in mats:
        if not any(d.size.axes for d in m.out_dims):
            return Undetermined(f"{step.op.output.name!r}: its output has no dim growing with width "
                                f"({_names(m.out_dims)}): a mean over a fixed number of coordinates does not "
                                "concentrate in n")
    dims = mats[0][1].out_dims
    for step, m in mats[1:]:
        if m.out_dims != dims or m.fan_in_dims != dims:
            return Undetermined(f"{step.op.output.name!r}: not a square matrix on the width dims {_names(dims)}")
    scales = [1.0] + [acts[k - 1][0].scale for k in range(1, len(mats))]
    sigmas = [m.std * s * math.sqrt(m.fan_in) for (_, m), s in zip(mats, scales)]
    if any(not math.isclose(s, sigmas[1], rel_tol=1e-12) for s in sigmas[2:]):
        return Undetermined(f"the matrices after the first have different sigma {sigmas[1:]}: the claim has one "
                            "for them")
    problem = _grows(model, mats, is_lookup_input(mats[0][0].op.inputs[0]), dims)
    if problem is not None:
        return Undetermined(problem)
    lipschitz, phi0 = (acts[0][1].lipschitz, acts[0][1].phi0) if acts else (Fraction(0), 0.0)
    silent = [m.std == 0 for _, m in mats]
    kernels = _kernels(model, [step.op.output.name for step, _ in mats], silent, x, phi0, stated, predict)
    if isinstance(kernels, Undetermined):
        return kernels
    sigma = sigmas[-1]
    if not (math.isfinite(sigma) and (sigma > MIN_KERNEL or silent[-1])):
        return Undetermined(f"sigma = {sigma} of the last matrix is not a representable positive float")
    return _Chain(tensor.name, _names(dims), kernels, _spread(sigma), lipschitz, phi0, _approximations(acts, x, stated))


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


def _grows(model, mats, selects: bool, dims) -> str | None:
    """Why the first layer's output scale or a later layer's sigma scales with a width axis (the claim fixes them)."""
    for axis in sorted({a for d in dims for a in d.size.axes}):
        for k, (step, m) in enumerate(mats):
            rule = model.rules.get(m.matrix)
            drawn = rule is not None and rule.init_std is not None
            init, mult = (rule.init_std, rule.multiplier) if drawn else (ONE, ONE)
            fan = sum((d.size.get(axis) for d in m.fan_in_dims), Fraction(0))
            e = init.get(axis) + mult.get(axis) + step.op.factor.get(axis) + (0 if k == 0 and selects else fan / 2)
            if e != 0:
                what = "output scale" if k == 0 else "sigma"
                return f"{m.matrix!r}: its {what} scales like {axis}^{e}, but the claim holds it fixed as n grows"
    return None


def _kernels(model, names, silent, x, phi0, stated, predict) -> list[tuple[Fraction, Kernel]] | Undetermined:
    """(weight, [(lo, hi) of q_l of each matrix's output]) per distinct stated mean square of the input (one-hot: one
    class), q_l the squared `predicted_rms` widened by `MARGIN`. A layer is exactly 0 when its matrix has std 0, or
    its input is 0 and phi(0) = 0 (the claim's degenerate case, where the prediction's correlation map is undefined);
    any other q_l that is not a finite float of at least `MIN_KERNEL` is no value to certify."""
    if is_lookup_input(x):
        values = [None]
    elif x.encoding != "dense":
        return Undetermined(f"input {x.name!r} ({x.encoding}) has no stated law")
    elif x.name not in stated:
        return Undetermined(f"dense input {x.name!r}: state the mean square of its fixed vectors (inputs=)")
    else:
        values = list(stated[x.name])
    out = []
    for v in sorted(set(values), key=lambda v: -1 if v is None else v):
        dead = []
        for k, off in enumerate(silent):
            dead.append(off or ((v == 0) if k == 0 else (dead[-1] and phi0 == 0)))
        if all(dead):
            k = [(Fraction(0), Fraction(0))] * len(names)
        else:
            try:
                rms = predict(x.name, v)
            except (ValueError, OverflowError, FloatingPointError, MemoryError) as error:
                return Undetermined(f"the engine's prediction cannot be evaluated at this scale: {error}")
            qs = [rms[name][0] ** 2 for name in names]
            for name, q, zero in zip(names, qs, dead):
                if not zero and not (math.isfinite(q) and q >= MIN_KERNEL):
                    return Undetermined(f"the predicted limit mean square {q} of {name!r} is not a representable "
                                        "positive float (underflow or overflow)")
            k = [(Fraction(0), Fraction(0)) if zero else _spread(q) for q, zero in zip(qs, dead)]
        out.append((Fraction(values.count(v), len(values)), k))
    return out


def _approximations(acts, x, stated) -> tuple[str, ...]:
    out = []
    if acts and ACTIVATIONS[acts[0][1].fn].second_moment_claim is None:
        out.append(f"q_l: E phi(sqrt(q) Z)^2 of {acts[0][1].fn} by composite Gauss-Legendre quadrature "
                   "(constants.act_rms), not a closed form")
    if x.name in stated:
        out.append(f"the mean squares of input {x.name!r} are stated (inputs=), not derived")
    out.append(f"sigma and every q_l (floats; their rounding and quadrature error is assumed at most 1e-15 relative) "
               f"widened by the relative margin {float(MARGIN):g} in the unfavourable direction; msConst, the bound and "
               "the comparison are then exact rational arithmetic with outward rounding to 15 digits")
    return tuple(out)
