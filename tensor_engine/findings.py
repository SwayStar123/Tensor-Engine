"""`lint`'s findings: one diagnosis per row, ranked by kind."""
from __future__ import annotations

from dataclasses import dataclass

from .assumptions import Stated
from .primitives import of

KINDS = ("unchecked", "dead", "conflict", "conformance", "size_scalar", "vanishing", "fading", "lazy", "seeded",
         "starved", "finite_width", "one_sided", "rank_saturation", "not_maximal", "selection", "gauge", "undetermined",
         "redundant", "stagnation", "range", "accumulation", "rounding", "precision unchecked", "exposure")  # by severity
# "unchecked" may hide dead parameters, so first; "redundant" is harmless to the loss in exact arithmetic (its rounding
# residue may be stepped); "precision unchecked" notes analyses not run, not model defects; "exposure" is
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


class ParameterSets:
    """Immutable sets of parameter indices, shared across every fan-out.
    A root is an integer: 0 empty, 1 present leaf, else a pair of subtrees on
    the next bit of the index. Intern identical pairs; never hash or copy a tree.
    A union visits each distinct pair of nontrivial subproblems once. Recursion
    is bounded by the index width, not the depth of the graph."""
    def __init__(self, names):
        self.names = sorted(set(names))
        self.links = {}
        self.children = [(), ()]
        self.unions = {}
        self.single = {}
        depth = (len(self.names) - 1).bit_length()
        for i, name in enumerate(self.names):
            root = 1
            for bit in range(depth):
                root = self.link(0, root) if i & (1 << bit) else self.link(root, 0)
            self.single[name] = root

    def link(self, left, right):
        pair = left, right
        if pair not in self.links:
            self.links[pair] = len(self.children)
            self.children.append(pair)
        return self.links[pair]

    def union(self, a, b):
        if not a or not b or a == b:
            return a or b
        key = (a, b) if a < b else (b, a)
        if key not in self.unions:
            x, y = self.children[a]
            u, v = self.children[b]
            self.unions[key] = self.link(self.union(x, u), self.union(y, v))
        return self.unions[key]

    def members(self, root, prefix=0):
        if root == 1:
            yield self.names[prefix]
        elif root:
            left, right = self.children[root]
            yield from self.members(left, 2 * prefix)
            yield from self.members(right, 2 * prefix + 1)


def _owns(op):
    return op.param is not None and not of(op).rescaling(op).param_summand


class NearestParams:
    """Follow requested edges to the first parameter scaling its output. For premise
    attachment also collect intervening additive parameters and free factors. An
    operation with no coefficient merely passes on its inputs' immutable roots."""
    def __init__(self, graph, *, contributing=False):
        self.graph = graph
        self.contributing = contributing
        factors = (op.output.name for op in graph.free_scales) if contributing else ()
        self.sets = ParameterSets((*graph.params, *factors))
        self.roots = {}
        self.found = {}

    def _root(self, tensor):
        pending = [(tensor, False)]
        while pending:
            t, ready = pending.pop()
            if t in self.roots:
                continue
            op = t.producer
            if op is None:
                self.roots[t] = 0
            elif ready or _owns(op):
                root = 0
                if op.param is not None and (not ready or self.contributing):
                    root = self.sets.single[op.param.name]
                if self.contributing and op.is_free_scale:
                    root = self.sets.union(root, self.sets.single[op.output.name])
                if ready:      # only the uses that are not scaling owners continue upstream
                    for parent in op.inputs:
                        root = self.sets.union(root, self.roots[parent])
                self.roots[t] = root
            else:
                pending.append((t, True))
                pending.extend((parent, False) for parent in op.inputs)
        return self.roots[tensor]

    def __call__(self, *tensors: str) -> tuple[str, ...]:
        root = 0
        for name in tensors:
            root = self.sets.union(root, self._root(self.graph.tensors[name]))
        if root not in self.found:
            self.found[root] = tuple(self.sets.members(root))
        return self.found[root]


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
        if _owns(op):
            found.add(op.param.name)
        else:
            stack.extend(op.inputs)
    return tuple(sorted(found))
