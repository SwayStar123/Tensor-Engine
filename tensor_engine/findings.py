"""`lint`'s findings: one diagnosis per row, ranked by kind."""
from __future__ import annotations

from dataclasses import dataclass

from .assumptions import Stated
from .primitives import of

KINDS = ("unchecked", "dead", "conflict", "conformance", "size_scalar", "vanishing", "fading", "lazy", "seeded",
         "starved", "finite_width", "one_sided", "rank_saturation", "not_maximal", "selection", "gauge", "undetermined",
         "redundant", "stagnation", "range", "accumulation", "rounding", "precision unchecked",
         "conformance unchecked", "exposure")  # by severity
# "unchecked" may hide dead parameters, so first; "redundant" is harmless to the loss in exact arithmetic (its rounding
# residue may be stepped); "precision unchecked" and "conformance unchecked" note analyses not run or rows no exponent
# was compared on, not model defects; "exposure" is
# informational (the rules follow it): last


@dataclass(frozen=True)
class Finding:
    kind: str                       # one of `KINDS`
    params: tuple[str, ...]         # the affected parameters
    reason: str                     # the structural reason
    scaling: str                    # how it behaves along the scaling axes
    fix: str                        # the design change that removes it
    assumes: tuple[Stated, ...] = ()    # what the reason and scaling rest on

    def __str__(self) -> str:
        assumes = f"; assumes: {', '.join(a.name for a in self.assumes)}" if self.assumes else ""
        return (f"[{self.kind}] {', '.join(self.params) or '-'}: {self.reason}; scaling: {self.scaling}; "
                f"fix: {self.fix}{assumes}")


def nearest_params(graph, *tensors: str) -> tuple[str, ...]:
    """The parameters of the nearest ops upstream of ``tensors`` (each one's own producer's, if it has one) whose
    parameter scales their output: the walk passes ops whose parameter enters additively (`Rescaling.param_summand`)."""
    found, stack, seen = set(), [graph.tensors[t] for t in tensors], set()
    while stack:
        t = stack.pop()
        if t.producer is None or t.name in seen:
            continue
        seen.add(t.name)
        op = t.producer
        if op.param is not None and not of(op).rescaling(op).param_summand:
            found.add(op.param.name)
        else:
            stack.extend(op.inputs)
    return tuple(sorted(found))
