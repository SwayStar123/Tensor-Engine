"""Init moments of an op whose output is one scalar function F of one tensor z at each coordinate.

An op reading as independent two operands computed from one tensor z by scalar functions at the same coordinates
(`Primitive.scalar_function`: x + gelu(x), relu(u) * relu(u), tanh(a / 2) * sigmoid(a)) outputs y = F(z) entrywise.
z must be a zero-mean Gaussian at init in the width limit with one variance at every position (`Primitive.law`: a
random matrix's product over a growing side, plus independent Gaussian biases; GAUSSIAN_SOURCE). E[F(z)^2] and the
correlation of F(z) across positions are then Gaussian expectations: composite Gauss-Legendre estimates
(`scalar_moments`, `quadrature`: ~1e-12 relative for F smooth at z's scale; a sharp feature costs more, 6e-9 in the
RMS and 5e-7 in the correlation of z tanh(100 z)), F evaluated by the ops' own executors, which no declared form covers.
A kinked op's input must be affine in z (`Primitive.affine` ops only), so its kinks pull back to z exactly. Only init
moments: first-step constants still reject (`step_constants`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .assumptions import Stated
from .errors import DerivationError
from .graph import Graph, Op, Tensor
from .primitives import of
from .provenance import InitProvenance
from .quadrature import gaussian_mean, nodes

if TYPE_CHECKING:
    import torch

GAUSSIAN_SOURCE = Stated(
    "Gaussian scalar-map sources",
    "an init moment computed as one scalar function of one tensor z (`scalar_maps`) reads z per entry as Gaussian with "
    "one variance at every position: its width limit (a random matrix's product over a growing side of a steady input, "
    "a graph input's growing features read as i.i.d., or a one-hot lookup's rows), approximate at finite width; across positions as jointly Gaussian at z's correlation, "
    "which a lookup's z is not (two positions holding one token hold one row; todo 10.1); its moments are composite "
    "Gauss-Legendre estimates, not enclosed (`scalar_maps.scalar_moments`)")


@dataclass(frozen=True)
class ScalarMap:
    """``ops`` (graph order, the found op last) compute the found op's output from ``source`` alone, entrywise."""
    source: Tensor
    ops: tuple[Op, ...]

    def values(self, x, ctx, op_scale) -> dict[Tensor, torch.Tensor]:
        """Every tensor of ``ops`` at source values ``x``, each op run by its executor and times ``op_scale(op)``."""
        import torch
        values = {self.source: torch.as_tensor(x, dtype=torch.float64)}
        for op in self.ops:
            values[op.output] = of(op).run(op, [values[t] for t in op.inputs], None, ctx) * op_scale(op)
        return values

    def kinks(self, ctx, op_scale) -> tuple[float, ...]:
        """The source values where F is not smooth: each op's kinks pulled back through its input, a x + b in the
        source x (read off at x = 0 and 1); a constant input (a = 0) has none."""
        values = self.values(np.array([0.0, 1.0]), ctx, op_scale)
        out = set()
        for op in self.ops:
            b, at_one = values[op.inputs[0]].tolist()
            if at_one != b:
                out.update((kink - b) / (at_one - b) for kink in of(op).scalar_function(op))
        return tuple(sorted(out))

    def moments(self, z: tuple[float, float], ctx, op_scale) -> tuple[float, float]:
        """The found op's (RMS, cross-position correlation) for the source's ``z``."""
        out = self.ops[-1].output

        def f(x):
            return self.values(x, ctx, op_scale)[out].numpy()
        return scalar_moments(out.name, f, z[0], z[1], self.kinks(ctx, op_scale))


def scalar_maps(graph: Graph, prov: InitProvenance, names) -> dict[str, ScalarMap]:
    """The ops of ``names`` whose output is a scalar function of one tensor in their own block (`scalar_map_of`)."""
    from .roles import blocks
    in_block = {o: s for s, block in blocks(graph).items() for o in block.ops}
    out = {}
    for name in names:
        op = graph.tensors[name].producer
        found = scalar_map_of(graph, op, prov, lambda t: in_block.get(t.producer) not in (None, in_block.get(op)))
        if found is not None:
            out[name] = found
    return out


def scalar_map_of(graph: Graph, op: Op, prov: InitProvenance, stop) -> ScalarMap | None:
    """``op``'s output as a scalar function of one Gaussian tensor (`Primitive.law`) through ops with a
    `scalar_function`, every kinked op's input affine in it (``stop(t)``: a tensor the walk does not pass); None if
    there is no such tensor."""
    def passes(o):
        return of(o).scalar_function(o) is not None
    if not passes(op):
        return None
    found, leaves, todo = {op}, set(), [op]
    while todo:
        for t in todo.pop().inputs:
            if t.producer is None or stop(t) or not passes(t.producer):
                leaves.add(t)
            elif t.producer not in found:
                found.add(t.producer)
                todo.append(t.producer)
    if len(leaves) != 1:
        return None
    (source,) = leaves
    if prov.law.get(source.name) != "gaussian":
        return None
    ops = tuple(o for o in graph.ops if o in found)
    affine = {source}
    for o in ops:
        if of(o).affine and all(t in affine for t in o.inputs):
            affine.add(o.output)
    if any(of(o).scalar_function(o) and o.inputs[0] not in affine for o in ops):
        return None
    return ScalarMap(source, ops)


# at most `NODES` nodes per axis of the two-dimensional rule (its cost is their square)
NODES = 20_000


def scalar_moments(label: str, f, input_rms: float, rho: float, points: tuple[float, ...] = ()) -> tuple[float, float]:
    """(RMS, correlation E f(x) f(y) / E f^2) of a vectorised scalar function ``f`` (``label`` names it in errors) not
    smooth at the inputs ``points``, x, y ~ N(0, input_rms^2) with correlation ``rho``: `quadrature.gaussian_mean` and
    its two-dimensional tensor rule, refused past `NODES` nodes per axis."""
    if not -1.0 <= rho <= 1.0:
        raise ValueError(f"{label}: rho must be in [-1, 1], got {rho}")
    r = abs(input_rms)
    if r == 0:
        value = abs(float(f(np.zeros(1))[0]))
        if value == 0:
            raise DerivationError(f"{label}: the correlation is undefined at zero input RMS")
        return value, 1.0
    breaks = tuple(x / r for x in points)
    ms = gaussian_mean(lambda z: f(r * z) ** 2, 1.0 / r, breaks)
    if ms == 0:
        raise DerivationError(f"{label}: the correlation is undefined: second moment zero")
    if rho == 1:
        return math.sqrt(ms), 1.0
    if rho == -1:
        return math.sqrt(ms), gaussian_mean(lambda z: f(r * z) * f(-r * z), 1.0 / r, breaks) / ms
    zs, weights = nodes(1.0 / r, breaks)
    if len(zs) > NODES:
        raise DerivationError(f"{label}: the correlation at input RMS {r} needs {len(zs)} quadrature nodes per axis, "
                              f"over the budget {NODES}")
    conditional = math.sqrt(1.0 - rho * rho)
    cross, tile = 0.0, 1024
    for first in range(0, len(zs), tile):
        z1, w1 = zs[first:first + tile, None], weights[first:first + tile, None]
        for second in range(0, len(zs), tile):
            z2, w2 = zs[None, second:second + tile], weights[None, second:second + tile]
            cross += float(np.sum(w1 * w2 * f(r * z1) * f(r * (rho * z1 + conditional * z2))))
    return math.sqrt(ms), cross / ms
