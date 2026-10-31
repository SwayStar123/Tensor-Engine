"""The width from which an init-scale prediction holds, from a proved finite-width rate.

`min_widths` certifies, for every parameter, that the RMS of its op output at init is within a factor F of
`GraphModel.predicted_rms` with probability at least 1 - delta, for every width n >= `MinWidth.width`; or says why it
cannot (`sde.Undetermined`). The constant is `claims.MLP_INIT_RATE` (E(X - q)² <= M(n) / n for X the mean square of
the layer's output), read through its evaluator, so the number is what the generated Lean statement states. The
claim's hypotheses are the class matcher `_chain`: Gaussian-init matrices with one nonlinearity of a proved Lipschitz
constant in between, read off the graph by each primitive's `netsor`. Training coefficients have no rate theorem.

The constants are loose (Chebyshev, plus the claim's per-layer slack), so a width is sufficient, not tight.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Mapping, Sequence

from .activations import ACTIVATIONS
from .claims import MLP_INIT_RATE
from .exponents import ONE
from .netsor import Identity, MatMul, Nonlin, Outside, Step, program
from .param_geometry import is_lookup_input
from .primitives import of
from .sde import Undetermined

OPTIMIZER_FIELDS = ("lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")   # `Rule`'s, besides init
LR_REASON = ("lr: its effect is the change of the op output over the steps of training; the only rate theorem for "
             "training (mlp_training_step_rate) is one muP SGD step of a one-hidden-layer network with a scalar loss, "
             "and the executed loss is softmax cross-entropy over a class dim")
STATE_REASON = "{field}: acts through the optimizer's state over many steps; no finite-width rate theorem covers it"
CHEBYSHEV = ("Chebyshev's inequality with the factor arithmetic (|X - q| <= q (1 - F^-2) puts X in [q / F^2, F^2 q]): "
             "elementary, not formalized")
MINKOWSKI = ("Minkowski's inequality over the positions' mean squares (each is covered by the claim for one input; "
             "M does not depend on their number): not formalized")


@dataclass(frozen=True)
class MinWidth:
    """P(RMS of ``tensor`` outside [scale / factor, scale * factor]) <= delta for every ``width`` >= `width` (the
    number of coordinates of ``dim``, the tensor's width dims)."""
    tensor: str
    dim: str
    scale: float                        # the RMS the parameter's init predicts (`predicted_rms`); 0 if exactly zero
    factor: float
    delta: float
    width: int                          # unbounded: an astronomical value is reported as it is
    claim: str
    approximations: tuple[str, ...]     # the steps the certificate rests on that are not proved or are numerical


def min_widths(model, factor: float, delta: float, inputs: Mapping[str, Sequence[float]] | None = None
               ) -> dict[str, dict[str, MinWidth | Undetermined]]:
    """Per parameter and coefficient (``"init"``: init_std and multiplier together, then each of `Rule`'s optimizer
    fields it has), the `MinWidth` of its prediction or `Undetermined` with the reason.

    ``factor`` > 1 is the accepted ratio on the RMS, ``delta`` in (0, 1) the failure probability. ``inputs``: for a
    dense graph input the mean square of its fixed vector at each position (a one-hot input needs none). The
    certificate covers the init forward of Gaussian-init chains (`_chain`), for any optimizer.
    """
    if not factor > 1:
        raise ValueError(f"factor must exceed 1, got {factor}")
    if not 0 < delta < 1:
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    stated = _stated(model, inputs)
    predictions = {}
    out = {}
    for name, param in model.graph.params.items():
        uses = [op for op in model.graph.ops if op.param is not None and op.param.name == name]
        out[name] = {"init": _init(model, uses, factor, delta, stated, predictions)}
        rule = model.rules.get(name)
        for field in OPTIMIZER_FIELDS:
            if rule is not None and getattr(rule, field) is not None:
                out[name][field] = Undetermined(LR_REASON if field == "lr" else STATE_REASON.format(field=field))
    return out


def min_widths_module(traced, scale: Mapping[str, float], factor: float, delta: float, rules, derivation=None,
                      inputs: Mapping[str, Sequence[float]] | None = None):
    """`min_widths` for a traced module (`frontend.trace`) at ``scale``: on the engine-init `GraphModel` of its graph
    with ``rules`` (and ``derivation``, for derived factors) and the base init std the trace recorded."""
    from . import roles
    from .torch_model import GraphModel, Shape
    base = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}
    blocks = {stream: 1 for stream in roles.blocks(traced.graph)}
    base_std = {name: value for name, (kind, value) in traced.base_init.items() if kind == "normal"}
    model = GraphModel(traced.graph, derivation, rules, Shape(base, traced.ratios(scale), blocks), base_std).double()
    return min_widths(model, factor, delta, inputs)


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


def _init(model, uses, factor, delta, stated, predictions) -> MinWidth | Undetermined:
    if len(uses) != 1:
        return Undetermined("no op uses the parameter" if not uses else
                            f"{uses[0].param.name!r} is used by {len(uses)} ops: the later uses read the same matrix, "
                            "not a fresh draw")
    (op,) = uses
    here = of(op).netsor(op, model.ctx)
    if isinstance(here, Identity) or (isinstance(here, MatMul) and here.std == 0):
        dims = op.param.out_dims
        return MinWidth(op.output.name, _names(dims), 0.0, factor, delta, 1, "exact: zero init", ())
    steps = program(model, op.output)
    if isinstance(steps, Outside):
        return Undetermined(steps.reason)
    return _chain(model, steps, factor, delta, stated, predictions)


def _names(dims) -> str:
    return " x ".join(d.name for d in dims)


def _chain(model, steps: list[Step], factor, delta, stated, predictions) -> MinWidth | Undetermined:
    """The hypotheses of `MLP_INIT_RATE` as code: input -> W -> (phi -> W)*, zero-init biases between, one phi, the
    same width n on every layer, one sigma on layers >= 2, none of them growing with n."""
    mats, acts = [], []
    for step in steps:
        match step.instruction:
            case Identity() if step.scale == 1:
                continue
            case Identity():
                return Undetermined(f"{step.op.output.name!r}: a bias output scaled by {step.scale}")
            case MatMul() as m if len(mats) == len(acts):
                mats.append((step, m))
            case MatMul():
                return Undetermined(f"{step.op.output.name!r}: a matrix applied to a matrix, no nonlinearity between")
            case Nonlin() as a if len(acts) + 1 == len(mats):
                acts.append((step, a))
            case Nonlin():
                return Undetermined(f"{step.op.output.name!r}: a nonlinearity not applied to a matrix's output")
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
    scales = [mats[0][0].scale] + [mats[k][0].scale * acts[k - 1][0].scale for k in range(1, len(mats))]
    sigmas = [m.std * s * math.sqrt(m.fan_in) for (_, m), s in zip(mats, scales)]
    if any(not math.isclose(s, sigmas[1], rel_tol=1e-12) for s in sigmas[2:]):
        return Undetermined(f"the matrices after the first have different sigma {sigmas[1:]}: the claim has one "
                            "for them")
    problem = _grows(model, mats, is_lookup_input(mats[0][0].op.inputs[0]), dims)
    if problem is not None:
        return Undetermined(problem)
    lipschitz, phi0 = (float(acts[0][1].lipschitz), acts[0][1].phi0) if acts else (0.0, 0.0)
    kernels = _kernels(model, [step.op.output.name for step, _ in mats], x, phi0, stated, predictions)
    if isinstance(kernels, Undetermined):
        return kernels
    target = mats[-1][0].op.output.name
    q = sum(w * k[-1] for w, k in kernels)
    n_dim = _names(dims)
    if q == 0:
        return MinWidth(target, n_dim, 0.0, factor, delta, 1, f"{MLP_INIT_RATE.name} (q = 0: the output is 0)", ())

    def bound(n: int) -> float:
        """M(n): E(X - q)² <= M(n) / n, composing the positions by Minkowski."""
        return sum(w * math.sqrt(MLP_INIT_RATE.evaluate(sigma=sigmas[-1], lipschitz=lipschitz, phi0=phi0, kernel=k,
                                                        width=n).ms[-1]) for w, k in kernels) ** 2
    reach = delta * (q * (1 - factor ** -2)) ** 2
    width = _least(lambda n: bound(n) <= reach * n)
    return MinWidth(target, n_dim, math.sqrt(q), factor, delta, width, MLP_INIT_RATE.name,
                    _approximations(acts, x, stated))


def _least(ok) -> int:
    """The least n >= 1 with ok(n), for an ok that holds from some n on (doubling, then bisection)."""
    hi = 1
    while not ok(hi):
        hi *= 2
    lo = hi // 2                                               # not ok(lo), unless hi = 1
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


def _kernels(model, names, x, phi0, stated, predictions):
    """(weight, [q_l of each matrix's output]) per distinct stated mean square of the input (one-hot: one class), q_l
    the squared `predicted_rms`. An input of mean square 0 through phi(0) = 0 gives 0 throughout (the claim's
    degenerate case), where the prediction's correlation map is undefined."""
    if is_lookup_input(x):
        values = [None]
    elif x.encoding != "dense":
        return Undetermined(f"input {x.name!r} ({x.encoding}) has no stated law")
    elif x.name not in stated:
        return Undetermined(f"dense input {x.name!r}: state the mean square of its fixed vectors (inputs=)")
    else:
        values = list(stated[x.name])
    out = []
    for v in sorted(set(values)):
        if v == 0 and phi0 == 0:
            out.append((values.count(v) / len(values), [0.0] * len(names)))
            continue
        if (x.name, v) not in predictions:
            predictions[x.name, v] = model.predicted_rms(1, inputs=None if v is None else {x.name: v})
        out.append((values.count(v) / len(values), [predictions[x.name, v][name][0] ** 2 for name in names]))
    return out


def _approximations(acts, x, stated) -> tuple[str, ...]:
    out = [CHEBYSHEV, MINKOWSKI]
    if acts and ACTIVATIONS[acts[0][1].fn].second_moment_claim is None:
        out.append(f"q_l: E phi(sqrt(q) Z)^2 of {acts[0][1].fn} by composite Gauss-Legendre quadrature "
                   "(constants.act_rms), not a closed form")
    if x.name in stated:
        out.append(f"the mean squares of input {x.name!r} are stated (inputs=), not derived")
    out.append("msConst and the width search evaluated in float64")
    return tuple(out)
