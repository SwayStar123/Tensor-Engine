"""Init moments of an op whose output is one scalar function F of one tensor z at each coordinate.

An op reading as independent two operands computed from one tensor z by scalar functions at the same coordinates
(`Primitive.scalar_function`: x + gelu(x), relu(u) * relu(u), tanh(a / 2) * sigmoid(a)) outputs y = F(z) entrywise.
Under the law the activation rules assume for z (zero-mean Gaussian of its predicted RMS and cross-position correlation;
z must be odd under an exact sign flip of a random source, so its mean is zero), E[F(z)^2] and the correlation of F(z)
across positions are Gaussian expectations: the quadrature of `act.predict` (`constants.scalar_moments`), with F
evaluated by the ops' own executors. A kinked op's input must be affine in z (`Primitive.affine` ops only), so its kinks
pull back to z exactly. Only init moments: first-step constants still reject (`step_constants`).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .constants import scalar_moments
from .graph import Graph, Op, Tensor
from .primitives import of
from .provenance import OWN, InitProvenance, without_sources


@dataclass(frozen=True)
class ScalarMap:
    """``ops`` (graph order, the found op last) compute the found op's output from ``source`` alone, entrywise."""
    source: Tensor
    ops: tuple[Op, ...]

    def values(self, x, ctx, op_scale) -> dict[Tensor, torch.Tensor]:
        """Every tensor of ``ops`` at source values ``x``, each op run by its executor and times ``op_scale(op)``."""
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


def scalar_map_of(graph: Graph, op: Op, prov: InitProvenance, stop) -> ScalarMap | None:
    """``op``'s output as a scalar function of one zero-mean tensor through ops with a `scalar_function`, every kinked
    op's input affine in it (``stop(t)``: a tensor the walk does not pass); None if there is no such tensor."""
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
    parity = without_sources(prov.parity[source.name], prov.pretrained)
    if not any(v == -1 for k, v in parity.items() if not k.endswith(OWN)):
        return None
    ops = tuple(o for o in graph.ops if o in found)
    affine = {source}
    for o in ops:
        if of(o).affine and all(t in affine for t in o.inputs):
            affine.add(o.output)
    if any(of(o).scalar_function(o) and o.inputs[0] not in affine for o in ops):
        return None
    return ScalarMap(source, ops)
