"""`lint`'s findings: one diagnosis per row, ranked by kind."""
from __future__ import annotations

from dataclasses import dataclass

from .assumptions import Stated

KINDS = ("unchecked", "dead", "conflict", "vanishing", "lazy", "undetermined", "stagnation", "range", "accumulation",
         "rounding", "precision unchecked")      # by severity
# "unchecked" may hide dead parameters, so first; "precision unchecked" notes analyses not run, not model defects: last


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


def upstream_params(graph, tensor: str) -> tuple[str, ...]:
    """The parameters of the nearest parameterised ops upstream of ``tensor`` (its own producer's, if it has one)."""
    found, stack, seen = set(), [graph.tensors[tensor]], set()
    while stack:
        t = stack.pop()
        if t.producer is None or t.name in seen:
            continue
        seen.add(t.name)
        if t.producer.param is not None:
            found.add(t.producer.param.name)
        else:
            stack.extend(t.producer.inputs)
    return tuple(sorted(found))
