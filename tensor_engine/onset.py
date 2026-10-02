"""Onset ("Theta(1) from step k"): which tensors, gradients and updates are identically zero at each step.

A structural-zero analysis over the graph with one small rule per op kind (forward zero, backward zero, change over
a step), given the zero-initialised parameters. A parameter's update at optimizer step k (theta_{k-1} -> theta_k) is
nonzero iff its gradient at theta_{k-1} is, for every update transform with T(g) = 0 iff g = 0 (the pairing claims);
weight decay keeps 0 at 0. A parameter whose gradient is identically zero at the fixed point of this analysis never
moves: an exact saddle (zero_gradient_fixed_point), reported as `DegenerateInit` (`solve.derive` rejects it), not as
a rate. "Generically" means: a sum of structurally nonzero terms is taken to be nonzero (no exact cancellation at the
actual constants; analyticity makes cancellation non-generic).

Activations: phi(0) and phi'(0) are evaluated on the executed activation table (`torch_ops.ACTIVATIONS`). Ops the
frontend maps to something else are analysed as what they are mapped to: it traces cos / sin / log as identity
(scale-preserving), so a saddle through them is missed (e.g. cos'(0) = 0: a zero-init linear feeding cos gets no
gradient, while identity'(0) = 1 says it does).

Used by `solve.derive` (kept free of the LP / witness machinery, see `nondegeneracy`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable, Iterable

from .graph import Graph, Op
from .solve import DerivationError


@lru_cache(maxsize=None)
def activation_at_zero(fn: str) -> tuple[bool, bool]:
    """(phi(0) == 0, phi'(0) == 0) for an activation, evaluated (value and autograd at 0, float64) on the executed
    activation table `torch_ops.ACTIVATIONS`: the same functions `GraphModel` runs (e.g. torch's relu'(0) = 0).
    An activation missing from the table is an error, never a guess."""
    import torch                                    # only when a graph has activations
    from .torch_ops import ACTIVATIONS
    if fn not in ACTIVATIONS:
        raise NotImplementedError(f"onset: activation {fn!r} is not in torch_ops.ACTIVATIONS")
    x = torch.zeros((), dtype=torch.float64, requires_grad=True)
    y = ACTIVATIONS[fn](x)
    (dy,) = torch.autograd.grad(y, x)
    return y.item() == 0.0, dy.item() == 0.0


class DegenerateInit(DerivationError):
    """Some parameters never receive a nonzero gradient: the initialisation is an exact saddle for them."""


def _forward_zero(op: Op, z: list[bool], pz: bool | None) -> bool:
    """Is op's output identically zero? ``z``: zero flags of the inputs; ``pz``: of op's parameter (None: no
    parameter). Norms have eps > 0, so a zero input gives a zero output and a finite Jacobian."""
    k = op.kind
    if k == "linear":
        return z[0] or pz
    if k == "bias":
        return z[0] and pz
    if k == "act":
        return z[0] and activation_at_zero(op.attrs["fn"])[0]
    if k in ("norm", "gain"):
        return z[0] or bool(pz)
    if k in ("add", "concat"):
        return all(z)
    if k in ("mul", "contract"):
        return z[0] or z[1]
    if k in ("softmax", "offset"):         # weights summing to 1; x + c with c != 0
        return False
    if k == "attend":
        return z[1]
    if k == "lerp":                        # (1 - w) a + w b
        return z[0] and (z[1] or pz)
    if k == "residual":
        if op.attrs.get("normalized"):     # Norm(s + a (b - s))
            return z[0] and (z[1] or pz)
        return z[0] and z[1]
    if k in ("scale", "rope", "stream", "reshape", "expand"):
        return z[0]
    raise NotImplementedError(f"onset: no forward-zero rule for op kind {k!r}")


def _backward_zero(op: Op, z: list[bool], pz: bool | None) -> tuple[list[bool], bool | None]:
    """For a nonzero output gradient: (is the gradient of each input identically zero, is the parameter's).
    The parameter flag is None for ops without a parameter."""
    k, n = op.kind, len(op.inputs)
    if k == "linear":                      # dx = W^T g, dW = g x^T
        return [bool(pz)], z[0]
    if k == "bias":
        return [False], False
    if k == "act":
        return [z[0] and activation_at_zero(op.attrs["fn"])[1]], None
    if k == "norm":                        # dx: gain times a Jacobian that is nonzero even at x = 0 (eps > 0)
        return [bool(pz)], (z[0] if op.param is not None else None)
    if k == "gain":
        return [bool(pz)], z[0]
    if k in ("mul", "contract"):
        return [z[1], z[0]], None
    if k == "attend":                      # d probs = g . v, d v = p^T g
        return [z[1], False], None
    if k == "lerp":                        # d a = (1 - w) g, d b = w g, d w = g (b - a)
        return [False, bool(pz)], z[0] and z[1]
    if k == "residual":
        if op.attrs.get("normalized"):     # d b = a J^T g, d a = J^T g (b - s)
            return [False, bool(pz)], z[0] and z[1]
        return [False, False], None
    if k in ("add", "concat", "softmax", "offset", "scale", "rope", "stream", "reshape", "expand"):
        return [False] * n, None
    raise NotImplementedError(f"onset: no backward-zero rule for op kind {k!r}")


def _changes(op: Op, d: list[bool], z0: list[bool], z1: list[bool], dp: bool, pz0: bool | None) -> bool:
    """Does op's output change over a step? ``d``: input changes; ``z0`` / ``z1``: input zero flags before /
    after the step; ``dp``: the parameter changes; ``pz0``: the parameter is zero before the step. Uses the
    exact finite difference of each op (e.g. W1 x1 - W0 x0 = dW x1 + W0 dx), so second-order changes (two
    zero factors updated in the same step) are not missed."""
    k = op.kind
    if k == "norm" and op.param is None:   # a fixed map of its input
        return d[0]
    if k in ("linear", "gain", "norm"):    # dW x1 + W0 dx
        return (dp and not z1[0]) or (not pz0 and d[0])
    if k == "bias":
        return d[0] or dp
    if k in ("mul", "contract"):           # da b1 + a0 db
        return (d[0] and not z1[1]) or (not z0[0] and d[1])
    if k == "attend":                      # dP v1 + P0 dv, P never zero
        return (d[0] and not z1[1]) or d[1]
    if k == "lerp":                        # da + dw (b1 - a1) + w0 (db - da)
        return d[0] or (dp and not (z1[0] and z1[1])) or (not pz0 and d[1])
    if k == "residual" and op.attrs.get("normalized"):
        return d[0] or (dp and not (z1[0] and z1[1])) or (not pz0 and d[1])
    if k in ("act", "add", "concat", "residual", "softmax", "offset", "scale", "rope", "stream", "reshape",
             "expand"):
        return any(d)
    raise NotImplementedError(f"onset: no change rule for op kind {k!r}")


def _stream_ops(graph: Graph) -> dict[str, list[Op]]:
    """Residual ops of each stream (by the stream-start tensor's name)."""
    out: dict[str, list[Op]] = {}
    for op in graph.ops:
        if op.kind == "residual":
            out.setdefault(op.attrs["stream"], []).append(op)
    return out


def _sweep(graph: Graph, rule, start: Callable[[str], bool], combine) -> dict[str, bool]:
    """A forward sweep of ``rule`` (op -> flag) over the graph. A stream start stands for the stream at a
    typical layer, which also carries the outputs of earlier blocks' residual adds: iterate to the fixed point,
    ``combine(input flag, residual-output flags)``."""
    residuals = _stream_ops(graph)
    flags: dict[str, bool] = {t.name: start(t.name) for t in graph.tensors.values() if t.producer is None}
    previous: dict[str, bool] = {}
    for _ in range(len(graph.ops) + 2):
        for op in graph.ops:
            value = rule(op, flags)
            if op.kind == "stream" and previous:
                value = combine(value, [previous[r.output.name] for r in residuals.get(op.output.name, ())])
            flags[op.output.name] = value
        if flags == previous:
            return flags
        previous = dict(flags)
    raise RuntimeError("onset: stream fixed point not reached")


def _zeros(graph: Graph, pzero: dict[str, bool]) -> dict[str, bool]:
    """Tensor zero flags with these parameter zero flags."""
    def rule(op, z):
        return _forward_zero(op, [z[t.name] for t in op.inputs], pzero[op.param.name] if op.param else None)
    return _sweep(graph, rule, lambda name: False, lambda x, rs: x and all(rs))


def _live_gradients(graph: Graph, z: dict[str, bool], pzero: dict[str, bool]) -> tuple[set[str], dict[str, bool]]:
    """Parameters whose loss gradient is not identically zero (a shared parameter: any use), and the zero flags of
    every tensor's loss gradient."""
    gzero = {t: True for t in graph.tensors}
    for t in graph.loss_inputs:             # d(cross-entropy)/d(logits) = p - onehot, never zero
        gzero[t.name] = False
    live = set()
    for op in reversed(graph.ops):
        if gzero[op.output.name]:
            continue
        flags, param_zero = _backward_zero(op, [z[t.name] for t in op.inputs],
                                           pzero[op.param.name] if op.param else None)
        for t, flag in zip(op.inputs, flags):
            gzero[t.name] = gzero[t.name] and flag
        if op.param is not None and param_zero is False:
            live.add(op.param.name)
    return live, gzero


@dataclass
class Onset:
    """Structural onset of every parameter's update and every tensor's change.

    Steps are optimizer steps k = 1, 2, ...: step k uses the gradient at theta_{k-1} and produces theta_k
    (theta_0 = init). ``update[p]``: the first k whose update of p is nonzero (it stays nonzero after: liveness
    only grows). ``nonzero[x]``: the first index j with x(theta_j) not identically zero (0: at init), for
    parameters and tensors. ``change[t]``: the first k with t(theta_k) - t(theta_{k-1}) not identically zero.
    ``grad[t]``: the first k whose update uses a loss gradient of t (taken at theta_{k-1}) not identically zero.
    None: never (exactly, not "within a horizon": the analysis runs to its fixed point)."""
    zero: frozenset[str]
    update: dict[str, int | None]
    nonzero: dict[str, int | None]
    change: dict[str, int | None]
    grad: dict[str, int | None] = field(default_factory=dict)
    unused: list[str] = field(default_factory=list)   # parameters the loss does not depend on at all
    # norms whose input is identically zero at init: their output and Jacobian (gain / sqrt(eps)) are set by eps,
    # so they pass gradients here, but the unit-output lower bound (rms_norm_output_lower: eps <= ms) fails
    eps_dominated: list[str] = field(default_factory=list)
    frozen: list[str] = field(default_factory=list)   # never updated by design (`Param.trainable`)

    @property
    def never(self) -> list[str]:
        """Trained parameters that affect the loss but never move: the init is an exact saddle for them."""
        return sorted(p for p, k in self.update.items() if k is None and p not in self.unused and p not in self.frozen)

    def check(self) -> "Onset":
        if self.never:
            raise DegenerateInit(
                f"zero-initialised parameters {sorted(self.zero)} make the gradient of {self.never} identically "
                "zero at every step (an exact saddle: e.g. two consecutive zero matrices with zero biases). "
                "No rate is derived for them; change the init.")
        return self


def onset(graph: Graph, zero: Iterable[str] = (), strict: bool = True) -> Onset:
    """Structural onset analysis. Zero-initialised parameters: the graph's ``zero_init`` ones plus ``zero``
    (as ``derive(init={name: "zero"})``); a pretrained one (`Param.pretrained`) is not zero, it carries what training
    added. ``strict``: raise `DegenerateInit` on an exact saddle (else it is listed in ``Onset.never``)."""
    zero = frozenset(zero) | {p for p, prm in graph.params.items() if prm.zero_init and not prm.pretrained}
    unknown = zero - set(graph.params)
    if unknown:
        raise ValueError(f"unknown parameters {sorted(unknown)}")
    nonzero: dict[str, int | None] = {p: None if p in zero else 0 for p in graph.params}
    update: dict[str, int | None] = {}
    grad: dict[str, int | None] = {t: None for t in graph.tensors}
    states = []                                     # (param zero flags, tensor zero flags) at theta_j
    j = 0
    while True:
        pzero = {p: nonzero[p] is None or nonzero[p] > j for p in graph.params}
        z = _zeros(graph, pzero)
        states.append((pzero, z))
        new = False
        live, gzero = _live_gradients(graph, z, pzero)
        for t, is_zero in gzero.items():
            if not is_zero and grad[t] is None:
                grad[t] = j + 1
        for p in live:
            if p not in update and graph.params[p].trainable:
                update[p], new = j + 1, True
                if nonzero[p] is None:
                    nonzero[p] = j + 1
        if not new:
            break
        j += 1
    states.append(states[-1])                       # nothing new after the fixed point
    for t in graph.tensors.values():
        nonzero[t.name] = next((i for i, (_, z) in enumerate(states) if not z[t.name]), None)
    change: dict[str, int | None] = {t: None for t in graph.tensors}
    for k in range(1, len(states)):
        (pz0, z0), (_, z1) = states[k - 1], states[k]
        moved = {p for p, s in update.items() if s <= k}

        def rule(op, d, z0=z0, z1=z1, pz0=pz0, moved=moved):
            p = op.param.name if op.param else None
            return _changes(op, [d[t.name] for t in op.inputs], [z0[t.name] for t in op.inputs],
                            [z1[t.name] for t in op.inputs], p in moved, pz0[p] if p else None)
        flags = _sweep(graph, rule, lambda name: False, lambda x, rs: x or any(rs))
        for t, flag in flags.items():
            if flag and change[t] is None:
                change[t] = k
    used, _ = _live_gradients(graph, {t: False for t in graph.tensors}, {p: False for p in graph.params})
    init_zero = states[0][1]
    eps_dominated = [op.output.name for op in graph.ops if op.kind == "norm" and init_zero[op.inputs[0].name]]
    result = Onset(zero, {p: update.get(p) for p in graph.params}, nonzero, change, grad,
                   sorted(set(graph.params) - used), eps_dominated,
                   sorted(p for p, prm in graph.params.items() if not prm.trainable))
    return result.check() if strict else result
