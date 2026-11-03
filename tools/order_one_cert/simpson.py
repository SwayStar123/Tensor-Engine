"""Bit-exact mirror of formal/.../Instance/TwoStep/Check/Simpson.lean: Simpson's rule with a 4-jet error on cells of
[0, 8] and its tensor product on cells of [0, 8] × [−8, 8] (the flat rule beside both), chunks of cells with claimed
sums, split trees, and the refinement that builds them (untrusted: it only proposes, the checks decide)."""
from fractions import Fraction
from typing import NamedTuple, Optional

from . import dyadic as dy
from .dyadic import Ival, mag
from .generate import UNIT, Chunk, add_all, flat_of
from .program import eval_ival, eval_jet4

G = 20  # cell endpoints are n·2^-G (generate.G)
X_ROOT = (0, 8 * UNIT)
ROOT = (0, 8 * UNIT, -8 * UNIT, 8 * UNIT)

# Untrusted heuristics (they steer the search, the checks decide): kernel cost per instruction of an interval
# evaluation (at a point or over a cell) and of a 4-jet, a `decide +kernel` theorem's overhead, and a chunk's cap.
PT_COST = Fraction(1, 3)
J4_COST = Fraction(5, 3)
THEOREM_COST = 13
CHUNK_COST = 120


def pt(n: int) -> Ival:
    return Ival(n << (dy.P - G), n << (dy.P - G))


def mid(a: int, b: int) -> Ival:
    m = (a + b) << (dy.P - G - 1)
    return Ival(m, m)


def span(a: int, b: int) -> Ival:
    return Ival(a << (dy.P - G), b << (dy.P - G))


def simp_of(w: int, s: Ival, d4: Ival) -> Ival:
    """`simpOf`: h/6·S ± h⁵·|c₄|/120 on a cell of width h = w·2^-G, S ∋ f(a) + 4f(m) + f(b), c₄ ∋ f⁗/24."""
    e = dy.cdiv(mag(d4) * w ** 5, 120 << (5 * G))
    return Ival((s.lo * w) // (6 << G) - e, dy.cdiv(s.hi * w, 6 << G) + e)


def simp2_of(wx: int, wy: int, s: Ival, dx: Ival, dy4: Ival) -> Ival:
    """`simp2Of`: hx·hy/36·S ± hx·hy·(hx⁴|c₄ˣ| + hy⁴|c₄ʸ|)/120, S the weighted sum of the nine node values."""
    e = dy.cdiv((mag(dx) * wx ** 4 + mag(dy4) * wy ** 4) * wx * wy, 120 << (6 * G))
    return Ival((s.lo * wx * wy) // (36 << (2 * G)) - e, dy.cdiv(s.hi * wx * wy, 36 << (2 * G)) + e)


def flat2_of(wx: int, wy: int, i: Ival) -> Ival:
    """`flat2Of`: hx·hy·I."""
    return Ival((i.lo * wx * wy) >> (2 * G), dy.ce(2 * G, i.hi * wx * wy))


def weigh(a: Ival, m: Ival, b: Ival) -> Ival:
    """a + 4m + b."""
    return dy.add(dy.add(a, dy.mul_nat(m, 4)), b)


# ---- one dimension ----

class Cell1(NamedTuple):
    """A cell's enclosures by Simpson's and the flat rule (None if refused) and the half-widths (units 2^-P) each adds
    beyond the width the parameter box gives the midpoint value (which no refinement removes)."""
    simp: Optional[list]
    flat: Optional[list]
    es: Optional[list]
    ef: Optional[list]


def eval_cell1(prog, box, a: int, b: int) -> Cell1:
    w = b - a
    vs = [eval_ival(prog, box, x) for x in (pt(a), mid(a, b), pt(b))]
    jet = eval_jet4(prog, box, span(a, b))
    iv = eval_ival(prog, box, span(a, b))
    simp = es = flat = ef = None
    if None not in vs and jet is not None:
        simp = [simp_of(w, weigh(*v), j.c[4]) for *v, j in zip(*vs, jet)]
        es = [mag(j.c[4]) * w ** 5 / (120 << (5 * G)) for j in jet]
    if iv is not None:
        flat = [flat_of(w, i) for i in iv]
        if vs[1] is not None:
            ef = [max(0, (i.hi - i.lo) - (v.hi - v.lo)) * w / (2 << G) for i, v in zip(iv, vs[1])]
    return Cell1(simp, flat, es, ef)


def cell1(prog, box, flat: bool, a: int, b: int) -> Optional[list[Ival]]:
    """`cell4Bound`."""
    if not a < b:
        return None
    if flat:
        iv = eval_ival(prog, box, span(a, b))
        return None if iv is None else [flat_of(b - a, i) for i in iv]
    vs = [eval_ival(prog, box, x) for x in (pt(a), mid(a, b), pt(b))]
    jet = eval_jet4(prog, box, span(a, b))
    if None in vs or jet is None:
        return None
    return [simp_of(b - a, weigh(*v), j.c[4]) for *v, j in zip(*vs, jet)]


# ---- two dimensions ----

class Cell2(NamedTuple):
    """As Cell1, with Simpson's half-widths split into the x- and y-terms."""
    simp: Optional[list]
    flat: Optional[list]
    ex: Optional[list]
    ey: Optional[list]
    ef: Optional[list]


def nine(px, box, a: int, b: int, c: int, d: int) -> Optional[list[Ival]]:
    """Per output, Σ wᵢwⱼ f(xᵢ, yⱼ) over the Simpson nodes with weights (1, 4, 1) ⊗ (1, 4, 1)."""
    rows = []
    for y in (pt(c), mid(c, d), pt(d)):
        vs = [eval_ival(px, box + [y], x) for x in (pt(a), mid(a, b), pt(b))]
        if None in vs:
            return None
        rows.append([weigh(*v) for v in zip(*vs)])
    return [weigh(*r) for r in zip(*rows)]


def eval_cell2(px, py, box, a: int, b: int, c: int, d: int) -> Cell2:
    """px is the integrand with variable x and y = param len(box), py the reverse."""
    wx, wy = b - a, d - c
    xc, yc = span(a, b), span(c, d)
    s = nine(px, box, a, b, c, d)
    jx = eval_jet4(px, box + [yc], xc)
    jy = eval_jet4(py, box + [xc], yc)
    iv = eval_ival(px, box + [yc], xc)
    simp = ex = ey = flat = ef = None
    if s is not None and jx is not None and jy is not None:
        simp = [simp2_of(wx, wy, v, p.c[4], q.c[4]) for v, p, q in zip(s, jx, jy)]
        ex = [mag(p.c[4]) * wx ** 5 * wy / (120 << (6 * G)) for p in jx]
        ey = [mag(q.c[4]) * wx * wy ** 5 / (120 << (6 * G)) for q in jy]
    if iv is not None:
        flat = [flat2_of(wx, wy, i) for i in iv]
        vm = eval_ival(px, box + [mid(c, d)], mid(a, b))
        if vm is not None:
            ef = [max(0, (i.hi - i.lo) - (v.hi - v.lo)) * wx * wy / (2 << (2 * G)) for i, v in zip(iv, vm)]
    return Cell2(simp, flat, ex, ey, ef)


def cell2(px, py, box, flat: bool, a: int, b: int, c: int, d: int) -> Optional[list[Ival]]:
    """`cell2Bound`."""
    if not (a < b and c < d):
        return None
    if flat:
        iv = eval_ival(px, box + [span(c, d)], span(a, b))
        return None if iv is None else [flat2_of(b - a, d - c, i) for i in iv]
    cl = eval_cell2(px, py, box, a, b, c, d)
    return cl.simp


# ---- refinement ----

def halves(r: tuple, sx: bool) -> tuple[tuple, tuple]:
    """The halves of a cell (a, b) or (a, b, c, d) split at the midpoint of x (sx) or y."""
    k = 0 if sx else 2
    lo, hi = r[k], r[k + 1]
    if hi - lo < 2:
        raise RuntimeError(f"cell {r} cannot be split further")
    m = (lo + hi) // 2
    return r[:k] + (lo, m) + r[k + 2:], r[:k] + (m, hi) + r[k + 2:]


def choose(simp_e, flat_e, limits: list) -> tuple[Optional[bool], list]:
    """(flat?, errors) of the rule with the smaller worst error relative to the limits (None, inf if both refused)."""
    worst = lambda e: max(x / lim for x, lim in zip(e, limits))
    if simp_e is None and flat_e is None:
        return None, [float("inf")] * len(limits)
    if simp_e is None or (flat_e is not None and worst(flat_e) <= worst(simp_e)):
        return True, flat_e
    return False, simp_e


def refine(root: tuple, errs_of, limits: list) -> tuple[dict, dict]:
    """Leaves of a split tree over root: per round, for the output furthest over its limit, the leaves of largest
    error until they cover 4/3 of its excess (at most half its total; both untrusted heuristics) are split
    (errs_of(cell) = (errors, split in x?)); returns the leaves' errors and the splits {cell: x?}."""
    leaves = {root: errs_of(root)}
    splits: dict = {}
    n = len(limits)
    while True:
        totals = [sum(e[0][i] for e in leaves.values()) for i in range(n)]
        worst = max(range(n), key=lambda i: totals[i] / limits[i])
        if totals[worst] <= limits[worst]:
            return leaves, splits
        goal, picked = min((totals[worst] - limits[worst]) * 4 / 3, totals[worst] / 2), 0.0
        for r in sorted(leaves, key=lambda r: -leaves[r][0][worst]):
            if picked >= goal:
                break
            picked += leaves[r][0][worst]
            sx = leaves.pop(r)[1]
            splits[r] = sx
            for h in halves(r, sx):
                leaves[h] = errs_of(h)


def to_flat(leaves: list, rule: dict, simp_e: dict, flat_e: dict, limits: list) -> None:
    """Moves Simpson leaves to the flat rule, least error added first, while the totals stay within the limits."""
    n = len(limits)
    totals = [sum((flat_e if rule[k] else simp_e)[k][i] for k in leaves) for i in range(n)]
    cand = [k for k in leaves if not rule[k] and flat_e[k] is not None]
    key = lambda k: max((f - e) / lim for f, e, lim in zip(flat_e[k], simp_e[k], limits))
    for k in sorted(cand, key=key):
        new = [t - e + f for t, e, f in zip(totals, simp_e[k], flat_e[k])]
        if all(t <= lim for t, lim in zip(new, limits)):
            totals, rule[k] = new, True


def limits_of(budgets) -> list[float]:
    """Half-width limits (units 2^-P) of the half-domain sums, from the budgets of the doubled totals."""
    return [float(bg) * (1 << dy.P) / 2 for bg in budgets]


def sum_claims(n: int, claims) -> list[Ival]:
    total = [dy.ZERO] * n
    for c in claims:
        total = add_all(c, total)
    return total


# ---- 1-D channels: chunks of consecutive cells of one rule (#90's `Chunk`) ----

def cell1_cost(prog, flat: bool) -> Fraction:
    return len(prog[0]) * (PT_COST if flat else 3 * PT_COST + J4_COST)


def part1(name: str, prog, box, budgets) -> list[Chunk]:
    """The chunks of ∫₀⁸ (all outputs at once) within the budgets."""
    limits = limits_of(budgets)
    info: dict = {}

    def errs_of(r):
        info[r] = eval_cell1(prog, box, *r)
        flat, e = choose(info[r].es, info[r].ef, limits)
        return e, True

    leaves, _ = refine(X_ROOT, errs_of, limits)
    rule = {k: choose(info[k].es, info[k].ef, limits)[0] for k in leaves}
    if None in rule.values():
        raise ValueError(f"{name}: a cell is refused by both rules")
    to_flat(list(leaves), rule, {k: info[k].es for k in leaves}, {k: info[k].ef for k in leaves}, limits)
    cells = sorted((a, b, rule[(a, b)]) for a, b in leaves)
    chunks, run = [], []
    for a, b, flat in cells + [(None, None, None)]:
        if run and (flat != run[0][2] or (len(run) + 1) * cell1_cost(prog, flat) > CHUNK_COST):
            claim = sum_claims(len(prog[1]), [(info[(x, y)].flat if f else info[(x, y)].simp) for x, y, f in run])
            chunks.append(Chunk(run[0][0], [c[1] for c in run], run[0][2], claim))
            run = []
        run.append((a, b, flat))
    return chunks


def part1_sum(n: int, chunks: list[Chunk]) -> list[Ival]:
    return sum_claims(n, [c.claim for c in chunks])


def part1_cells(chunks: list[Chunk]) -> int:
    return sum(len(c.pts) for c in chunks)


def part1_cost(prog, chunks: list[Chunk]) -> Fraction:
    return sum(cell1_cost(prog, c.flat) * len(c.pts) + THEOREM_COST for c in chunks)


# ---- 2-D channels: split trees with claimed subtrees ----

class Node(NamedTuple):
    """A cell (a, b, c, d) (grid units): a leaf (`flat`: its rule) or split at the midpoint of x (dir "x") or y into
    `kids`; `claim` is its claimed enclosure (one chunk, a `decide` check) or None (above the chunks)."""
    r: tuple
    dir: Optional[str]
    kids: tuple
    flat: bool
    claim: Optional[list]


def cell2_cost(px, flat: bool) -> Fraction:
    return len(px[0]) * (PT_COST if flat else 9 * PT_COST + 2 * J4_COST)


def tree_sum(node: Node) -> list[Ival]:
    return node.claim if node.claim is not None else add_all(tree_sum(node.kids[0]), tree_sum(node.kids[1]))


def bare(node: Node) -> Node:
    return node._replace(claim=None, kids=tuple(bare(k) for k in node.kids))


def build_tree(r: tuple, splits: dict, leaf, cost) -> tuple[Node, Fraction]:
    """The tree at cell r with a claim on each maximal subtree of cost at most CHUNK_COST and on each leaf outside
    those (leaf(r) = (flat, claim)); returns it and its cost."""
    if r not in splits:
        flat, claim = leaf(r)
        return Node(r, None, (), flat, claim), cost(flat)
    sx = splits[r]
    (lo, cl), (hi, ch) = (build_tree(k, splits, leaf, cost) for k in halves(r, sx))
    if cl + ch <= CHUNK_COST:
        return Node(r, "x" if sx else "y", (bare(lo), bare(hi)), False, add_all(tree_sum(lo), tree_sum(hi))), cl + ch
    return Node(r, "x" if sx else "y", (lo, hi), False, None), cl + ch


def leaves_of(node: Node) -> list[Node]:
    return [node] if node.dir is None else [x for k in node.kids for x in leaves_of(k)]


def chunks_of(node: Node) -> list[Node]:
    """The claimed subtrees, in leaf order."""
    return [node] if node.claim is not None else [x for k in node.kids for x in chunks_of(k)]


def part2(name: str, px, py, box, budgets) -> Node:
    """The split tree of ∫∫ over [0, 8] × [−8, 8] (all outputs at once) within the budgets."""
    limits = limits_of(budgets)
    info: dict = {}

    def errs_of(r):
        cl = info[r] = eval_cell2(px, py, box, *r)
        simp_e = None if cl.ex is None else [x + y for x, y in zip(cl.ex, cl.ey)]
        flat, e = choose(simp_e, cl.ef, limits)
        if flat is False:
            k = max(range(len(limits)), key=lambda i: simp_e[i] / limits[i])
            return e, cl.ex[k] > cl.ey[k]
        return e, r[1] - r[0] >= r[3] - r[2]

    leaves, splits = refine(ROOT, errs_of, limits)
    simp_e = {k: None if info[k].ex is None else [x + y for x, y in zip(info[k].ex, info[k].ey)] for k in leaves}
    rule = {k: choose(simp_e[k], info[k].ef, limits)[0] for k in leaves}
    if None in rule.values():
        raise ValueError(f"{name}: a cell is refused by both rules")
    to_flat(list(leaves), rule, simp_e, {k: info[k].ef for k in leaves}, limits)
    leaf = lambda r: (rule[r], info[r].flat if rule[r] else info[r].simp)
    return build_tree(ROOT, splits, leaf, lambda flat: cell2_cost(px, flat))[0]


def part2_cost(px, tree: Node) -> Fraction:
    return (sum(cell2_cost(px, lf.flat) for lf in leaves_of(tree)) + THEOREM_COST * len(chunks_of(tree)))
