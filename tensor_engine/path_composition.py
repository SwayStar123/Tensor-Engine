"""Which crossover reaches can share a path (`crossover.PATH_MIX`): a row's change is a sum of terms, each a product
of the factors it reads, and two reaches' factors meet in one term only where their changes interact on the way to
the row (`composes`); the row's mix family is then the products over pairs of realizable factor sets (`atoms`)."""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations, product

from .assumptions import Stated
from .graph import Graph, Op
from .primitives import of

PATH_COMPOSITION = Stated(
    "path composition",
    "Two crossovers reaching a row share a term of its change only where their changes interact on the way to it: "
    "one's op lies on the other's path (a trained op times a changed input, or a claim scaling all that passes it; "
    "a residual stream carries each block's writes into the next), or they sit at ops sharing a parameter (one "
    "update, nonlinear in their summed gradient), or at one step they meet at an op curved in the input both enter "
    "or multiplying the distinct inputs they enter; changes meeting only at affine ops, neither feeding the other, "
    "add (their second difference is zero). Over several steps every pair composes: a later gradient may read any "
    "state the other change moved, through the loss, a loss coupling its inputs or an optimizer coupling parameters "
    "(a global gradient clip, not modelled). A term is the product of the factors it reads (`crossover.PATH_MIX`); "
    "two claims at one op, or at ops sharing a parameter, share terms (one update, one op's change).")


def curved(op: Op, i: int) -> bool:
    """Whether ``op``'s Jacobian on input ``i`` moves with that input: not affine (`Primitive.affine`, its parameter
    frozen on the path), not returning it unchanged (`value_preserving_inputs`), and not linear in it
    (`linear_inputs`: a GLU's up branch, attention's values, dropout, a rotation)."""
    p = of(op)
    return not (p.affine or i in p.linear_inputs(op) or i in p.value_preserving_inputs(op))


def _successors(graph: Graph) -> dict[str, set[str]]:
    """Tensor -> the tensors its value flows into: each op's inputs into its output, and a residual update's output
    into its stream's start (the stream at a typical layer carries every block's writes, `Graph.stream_of`)."""
    out = defaultdict(set)
    for op in graph.ops:
        for t in op.inputs:
            out[t.name].add(op.output.name)
        if of(op).stream_role == "update":
            out[op.output.name].add(Graph.stream_of(op.output).name)
    return out


def _closure(edges: dict[str, set[str]], start: str) -> set[str]:
    seen, todo = {start}, [start]
    while todo:
        for nxt in edges.get(todo.pop(), ()):
            if nxt not in seen:
                seen.add(nxt)
                todo.append(nxt)
    return seen


def provenance(graph: Graph, source: str, row: str) -> tuple[str, ...]:
    """The tensors on some path from tensor ``source`` to tensor ``row``, ``source`` first, the rest in graph order;
    empty where ``source`` does not reach ``row``."""
    for name in (source, row):
        if name not in graph.tensors:
            raise KeyError(f"provenance: no tensor {name!r} in the graph")
    forward = _successors(graph)
    backward = defaultdict(set)
    for t, nexts in forward.items():
        for n in nexts:
            backward[n].add(t)
    on = _closure(forward, source) & _closure(backward, row)
    if row not in on:
        return ()
    return (source, *(name for name in graph.tensors if name in on and name != source))


def composes(graph: Graph, a: tuple[str, ...], b: tuple[str, ...], steps: int) -> bool:
    """Whether the changes along provenance paths ``a`` and ``b`` (`provenance`, carriers ``a[0]``, ``b[0]``) to one
    row can share a term of it (`PATH_COMPOSITION`) through ``steps`` optimizer steps."""
    if not a or not b:
        raise ValueError("composes: a reach's provenance path is empty")
    if a[0] in b or b[0] in a:
        return True
    if steps > 1:
        return True
    params = defaultdict(set)
    for op in graph.ops:
        if op.param is not None:
            params[op.output.name].add(op.param.name)
    if params[a[0]] & params[b[0]]:
        return True
    on_a, on_b = set(a), set(b)
    for op in graph.ops:
        if op.output.name not in on_a or op.output.name not in on_b:
            continue
        slots_a = [i for i, t in enumerate(op.inputs) if t.name in on_a]
        slots_b = [i for i, t in enumerate(op.inputs) if t.name in on_b]
        if any(curved(op, i) if i == j else not of(op).affine for i in slots_a for j in slots_b):
            return True
    return False


def composing(graph: Graph, paths: list[tuple[str, ...]], steps: int) -> set[tuple[int, int]]:
    """The pairs i < j of reaches along ``paths`` (`provenance`) that compose (`composes`)."""
    return {(i, j) for i, j in combinations(range(len(paths)), 2) if composes(graph, paths[i], paths[j], steps)}


def _cliques(nodes: int, adjacent) -> list[tuple[int, ...]]:
    """Every clique of nodes ``range(nodes)`` under ``adjacent``, the empty one included."""
    found = [()]
    for node in range(nodes):
        found += [(*c, node) for c in found if all(adjacent(other, node) for other in c)]
    return found


def atoms(kinds: list, related: set[tuple[int, int]]) -> set[tuple]:
    """The factor multisets {A ⊎ B : A, B realizable} of reaches of factor ``kinds`` whose composing pairs are
    ``related`` (i < j, `composing`): a realizable set is a clique, the empty one included. Each atom is a sorted
    tuple of (kind, reads), one entry per reach it reads once or twice. Twin reaches (one kind, one neighbourhood
    apart from each other) are counted per class, never enumerated one by one. Cost: pairs of cliques of the
    twin-class graph; where every pair composes (any row past one step), the per-kind counts read once and twice
    directly, as many as the atoms."""
    m = len(kinds)
    if len(related) == m * (m - 1) // 2:      # every subset is a clique: per kind, any twice / once counts
        counts = defaultdict(int)
        for kind in kinds:
            counts[kind] += 1
        per_kind = [[[(kind, 2)] * twice + [(kind, 1)] * once
                     for twice in range(n + 1) for once in range(n + 1 - twice)] for kind, n in counts.items()]
        return {tuple(sorted(sum(choice, []))) for choice in product(*per_kind)}
    near = [{j for j in range(m) if (min(i, j), max(i, j)) in related and i != j} for i in range(m)]
    closed = defaultdict(list)
    for i in range(m):
        closed[kinds[i], frozenset(near[i] | {i})].append(i)
    classes = [(members, len(members)) for members in closed.values() if len(members) > 1]   # pairwise composing
    apart = defaultdict(list)
    for members in closed.values():
        if len(members) == 1:
            apart[kinds[members[0]], frozenset(near[members[0]])].append(members[0])
    classes += [(members, 1) for members in apart.values()]       # pairwise not composing: one per clique
    first = [members[0] for members, _ in classes]

    def adjacent(c, d):
        return first[d] in near[first[c]]

    cliques = _cliques(len(classes), adjacent)
    found = set()
    for left, right in product(cliques, repeat=2):
        both = set(left) | set(right)
        options = []
        for c in sorted(both):
            size, cap = len(classes[c][0]), classes[c][1]
            in_left, in_right = c in left, c in right
            options.append([(c, twice, once) for a in (range(1, cap + 1) if in_left else (0,))
                            for b in (range(1, cap + 1) if in_right else (0,))
                            for twice in range(max(0, a + b - size), min(a, b) + 1)
                            for once in (a + b - 2 * twice,)])
        for choice in product(*options):
            atom = []
            for c, twice, once in choice:
                kind = kinds[first[c]]
                atom += [(kind, 2)] * twice + [(kind, 1)] * once
            found.add(tuple(sorted(atom)))
    return found
