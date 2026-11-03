"""Bit-exact mirror of formal/.../Instance/TwoStep/Check/Quad4.lean: the two-point Gauss–Legendre rule with a 4-jet
error on cells of [0, 8] and its tensor product on cells of [0, 8] × [−8, 8] (the flat rule beside both), each with the
parameter-only prelude of its program evaluated once per chunk; chunks of cells with claimed sums, split trees, and the
refinement that builds them (untrusted: it proposes, the checks decide)."""
from fractions import Fraction
from typing import NamedTuple, Optional

from . import dyadic as dy
from .dyadic import Ival, mag
from .generate import UNIT, Chunk, add_all, flat_of
from .program import eval_ival, eval_jet4, eval_jxy

G = 20  # cell endpoints are n·2^-G (generate.G)
X_ROOT = (0, 8 * UNIT)
ROOT = (0, 8 * UNIT, -8 * UNIT, 8 * UNIT)
RT3 = Ival(10650232656628343401, 10650232656628343402)  # ∋ 1/√3 (units 2^-P)

# Untrusted heuristics (they steer the search, the checks decide): kernel seconds per instruction of an interval
# evaluation (at a node or over a cell), of a 4-jet and of a jet pair (measured on finProg), a `decide +kernel`
# theorem's overhead and a chunk's cap.
PT_COST = Fraction(19, 10000)
J4_COST = Fraction(49, 10000)
JXY_COST = Fraction(70, 10000)
THEOREM_COST = Fraction(1, 2)
CHUNK_COST = 4


def pt(n: int) -> Ival:
    return Ival(n << (dy.P - G), n << (dy.P - G))


def mid(a: int, b: int) -> Ival:
    m = (a + b) << (dy.P - G - 1)
    return Ival(m, m)


def span(a: int, b: int) -> Ival:
    return Ival(a << (dy.P - G), b << (dy.P - G))


def nodes(a: int, b: int) -> tuple[Ival, Ival]:
    """`glNodes`: enclosures of m ∓ (h/2)/√3 on [a, b]·2^-G."""
    hw = (b - a) << (dy.P - G - 1)
    off = dy.mul(Ival(hw, hw), RT3)
    return dy.sub(mid(a, b), off), dy.add(mid(a, b), off)


def gl_of(w: int, s: Ival, d4: Ival) -> Ival:
    """`glOf`: h/2·S ± h⁵·|c₄|/180 on a cell of width h = w·2^-G, S ∋ f(x₁) + f(x₂), c₄ ∋ f⁗/24."""
    e = dy.cdiv(mag(d4) * w ** 5, 180 << (5 * G))
    return Ival((s.lo * w) // (2 << G) - e, dy.cdiv(s.hi * w, 2 << G) + e)


def gl2_of(wx: int, wy: int, s: Ival, dx: Ival, dy4: Ival) -> Ival:
    """`gl2Of`: hx·hy/4·S ± hx·hy·(hx⁴|c₄ˣ| + hy⁴|c₄ʸ|)/180, S the sum of the four node values."""
    e = dy.cdiv((mag(dx) * wx ** 4 + mag(dy4) * wy ** 4) * wx * wy, 180 << (6 * G))
    return Ival((s.lo * wx * wy) // (4 << (2 * G)) - e, dy.cdiv(s.hi * wx * wy, 4 << (2 * G)) + e)


def flat2_of(wx: int, wy: int, i: Ival) -> Ival:
    """`flat2Of`: hx·hy·I."""
    return Ival((i.lo * wx * wy) // (1 << (2 * G)), dy.cdiv(i.hi * wx * wy, 1 << (2 * G)))


def prelude(split, box: list[Ival]) -> Optional[list[Ival]]:
    """The main program's box: the prelude's outputs (`Split.box`)."""
    return eval_ival(split[0], box, dy.ZERO)


# ---- one dimension ----

class Cell(NamedTuple):
    """A cell's enclosures by the Gauss and the flat rule (None if refused) and per output the half-widths (units
    2^-P) each adds beyond the width the parameter box gives the node values (which no refinement removes); for a
    plane cell the Gauss half-width split into its x- and y-terms."""
    gauss: Optional[list]
    flat: Optional[list]
    ex: Optional[list]
    ey: Optional[list]
    ef: Optional[list]


def eval_cell1(main, box, a: int, b: int) -> Cell:
    w = b - a
    vs = [eval_ival(main, box, x) for x in nodes(a, b)]
    jet = eval_jet4(main, box, span(a, b))
    iv = eval_ival(main, box, span(a, b))
    gauss = ex = flat = ef = None
    if None not in vs and jet is not None:
        gauss = [gl_of(w, dy.add(u, v), j.c[4]) for u, v, j in zip(*vs, jet)]
        ex = [mag(j.c[4]) * w ** 5 / (180 << (5 * G)) for j in jet]
    if iv is not None:
        flat = [flat_of(w, i) for i in iv]
        if vs[0] is not None:
            ef = [max(0, (i.hi - i.lo) - (v.hi - v.lo)) * w / (2 << G) for i, v in zip(iv, vs[0])]
    return Cell(gauss, flat, ex, None, ef)


def cell1(main, box, flat: bool, a: int, b: int) -> Optional[list[Ival]]:
    """`cell4Bound` on the main program's box."""
    if not a < b:
        return None
    if flat:
        iv = eval_ival(main, box, span(a, b))
        return None if iv is None else [flat_of(b - a, i) for i in iv]
    return eval_cell1(main, box, a, b).gauss


# ---- two dimensions ----

def eval_cell2(main, box, a: int, b: int, c: int, d: int) -> Cell:
    """main is the integrand with variable x and y = its last param (index len(box))."""
    wx, wy = b - a, d - c
    xc, yc = span(a, b), span(c, d)
    vs = [eval_ival(main, box + [y], x) for x in nodes(a, b) for y in nodes(c, d)]
    jets = eval_jxy(main, box, xc, yc)
    iv = eval_ival(main, box + [yc], xc)
    gauss = ex = ey = flat = ef = None
    if None not in vs and jets is not None:
        s = [dy.add(dy.add(p, q), dy.add(r, t)) for p, q, r, t in zip(*vs)]
        gauss = [gl2_of(wx, wy, v, jx.c[4], jy.c[4]) for v, (jx, jy) in zip(s, jets)]
        ex = [mag(jx.c[4]) * wx ** 5 * wy / (180 << (6 * G)) for jx, _ in jets]
        ey = [mag(jy.c[4]) * wx * wy ** 5 / (180 << (6 * G)) for _, jy in jets]
    if iv is not None:
        flat = [flat2_of(wx, wy, i) for i in iv]
        if vs[0] is not None:
            ef = [max(0, (i.hi - i.lo) - (v.hi - v.lo)) * wx * wy / (2 << (2 * G)) for i, v in zip(iv, vs[0])]
    return Cell(gauss, flat, ex, ey, ef)


def cell2(main, box, flat: bool, a: int, b: int, c: int, d: int) -> Optional[list[Ival]]:
    """`cell2Bound` on the main program's box."""
    if not (a < b and c < d):
        return None
    if flat:
        iv = eval_ival(main, box + [span(c, d)], span(a, b))
        return None if iv is None else [flat2_of(b - a, d - c, i) for i in iv]
    return eval_cell2(main, box, a, b, c, d).gauss


# ---- refinement ----

def halves(r: tuple, sx: bool) -> tuple[tuple, tuple]:
    """The halves of a cell (a, b) or (a, b, c, d) split at the midpoint of x (sx) or y."""
    k = 0 if sx else 2
    lo, hi = r[k], r[k + 1]
    if hi - lo < 2:
        raise RuntimeError(f"cell {r} cannot be split further")
    m = (lo + hi) // 2
    return r[:k] + (lo, m) + r[k + 2:], r[:k] + (m, hi) + r[k + 2:]


def gauss_errors(cl: Cell) -> Optional[list]:
    return None if cl.ex is None else cl.ex if cl.ey is None else [x + y for x, y in zip(cl.ex, cl.ey)]


def choose(cl: Cell, limits: list) -> tuple[Optional[bool], list]:
    """(flat?, errors) of the rule with the smaller worst error relative to the limits (None, inf if both refused)."""
    worst = lambda e: max(x / lim for x, lim in zip(e, limits))
    ge = gauss_errors(cl)
    if ge is None and cl.ef is None:
        return None, [float("inf")] * len(limits)
    if ge is None or (cl.ef is not None and worst(cl.ef) <= worst(ge)):
        return True, cl.ef
    return False, ge


def split_dir(r: tuple, cl: Cell, limits: list) -> bool:
    """Split a Gauss plane cell across its larger error term of its worst output, a flat one across its longer side."""
    flat, e = choose(cl, limits)
    if len(r) == 2:
        return True
    if flat is False:
        k = max(range(len(limits)), key=lambda i: e[i] / limits[i])
        return cl.ex[k] > cl.ey[k]
    return r[1] - r[0] >= r[3] - r[2]


def refine(root: tuple, cell_of, limits: list) -> tuple[dict, dict]:
    """Leaves {cell: Cell} of a split tree over root and its splits {cell: x?}: per round, for the output furthest
    over its limit, the leaves of largest error until they cover 4/3 of its excess (at most half its total; both
    untrusted heuristics) are split; then Gauss leaves move to the flat rule, least error added first, while every
    total stays within its limit. Raises if a cell is refused by both rules and cannot be split."""
    leaves = {root: cell_of(root)}
    err = {root: choose(leaves[root], limits)[1]}
    splits: dict = {}
    n = len(limits)
    while True:
        totals = [sum(e[i] for e in err.values()) for i in range(n)]
        worst = max(range(n), key=lambda i: totals[i] / limits[i])
        if totals[worst] <= limits[worst]:
            break
        goal, picked = min((totals[worst] - limits[worst]) * 4 / 3, totals[worst] / 2), 0.0
        for r in sorted(err, key=lambda r: -err[r][worst]):
            if picked >= goal:
                break
            picked += err[r][worst]
            splits[r] = split_dir(r, leaves[r], limits)
            del leaves[r], err[r]
            for h in halves(r, splits[r]):
                leaves[h] = cell_of(h)
                err[h] = choose(leaves[h], limits)[1]
    rule = {r: choose(cl, limits)[0] for r, cl in leaves.items()}
    cand = sorted((max((f - e) / lim for f, e, lim in zip(cl.ef, gauss_errors(cl), limits)), r)
                  for r, cl in leaves.items() if rule[r] is False and cl.ef is not None)
    for _, r in cand:
        new = [t - e + f for t, e, f in zip(totals, gauss_errors(leaves[r]), leaves[r].ef)]
        if all(t <= lim for t, lim in zip(new, limits)):
            totals, rule[r] = new, True
    return {r: (rule[r], cl.flat if rule[r] else cl.gauss) for r, cl in leaves.items()}, splits


def project(cl: Cell, weights) -> Cell:
    """The cell with its per-output half-widths e replaced by the constrained combinations W·e (W = None: e)."""
    if weights is None:
        return cl
    w = lambda e: None if e is None else [sum(c * x for c, x in zip(row, e)) for row in weights]
    return cl._replace(ex=w(cl.ex), ey=w(cl.ey), ef=w(cl.ef))


def limits_of(budgets) -> list[float]:
    """Half-width limits (units 2^-P) of the half-domain sums, from the budgets of the doubled totals."""
    return [float(bg) * (1 << dy.P) / 2 for bg in budgets]


def sum_claims(n: int, claims) -> list[Ival]:
    total = [dy.ZERO] * n
    for c in claims:
        total = add_all(c, total)
    return total


# ---- 1-D parts: chunks of consecutive cells of one rule (#90's `Chunk`) ----

def cell1_cost(main, flat: bool) -> Fraction:
    return len(main[0]) * (PT_COST if flat else 2 * PT_COST + J4_COST)


def part1(name: str, split, box, budgets, weights=None) -> list[Chunk]:
    """The chunks of ∫₀⁸ (all outputs at once), split = (prelude, main), with the half-widths W·e within the
    budgets (`project`)."""
    main, mbox = split[1], prelude(split, box)
    if mbox is None:
        raise ValueError(f"{name}: the prelude is refused")
    leaves, _ = refine(X_ROOT, lambda r: project(eval_cell1(main, mbox, *r), weights), limits_of(budgets))
    if any(flat is None for flat, _ in leaves.values()):
        raise ValueError(f"{name}: a cell is refused by both rules")
    cells = sorted((a, b, leaves[(a, b)][0]) for a, b in leaves)
    chunks, run = [], []
    for a, b, flat in cells + [(None, None, None)]:
        if run and (flat != run[0][2] or (len(run) + 1) * cell1_cost(main, flat) > CHUNK_COST):
            claim = sum_claims(len(main[1]), [leaves[(x, y)][1] for x, y, _ in run])
            chunks.append(Chunk(run[0][0], [c[1] for c in run], run[0][2], claim))
            run = []
        run.append((a, b, flat))
    return chunks


def part1_sum(n: int, chunks: list[Chunk]) -> list[Ival]:
    return sum_claims(n, [c.claim for c in chunks])


def part1_cells(chunks: list[Chunk]) -> int:
    return sum(len(c.pts) for c in chunks)


def part1_cost(main, chunks: list[Chunk]) -> Fraction:
    return sum(cell1_cost(main, c.flat) * len(c.pts) + THEOREM_COST for c in chunks)


# ---- 2-D parts: split trees with claimed subtrees ----

class Node(NamedTuple):
    """A cell r = (a, b, c, d) (grid units): a leaf (`flat`: its rule) or split at the midpoint of x (dir "x") or y
    into `kids`; `claim` is its claimed enclosure (a chunk, one `decide` check) or None (above the chunks)."""
    r: tuple
    dir: Optional[str]
    kids: tuple
    flat: bool
    claim: Optional[list]


def cell2_cost(main, flat: bool) -> Fraction:
    return len(main[0]) * (PT_COST if flat else 4 * PT_COST + JXY_COST)


def tree_sum(node: Node) -> list[Ival]:
    return node.claim if node.claim is not None else add_all(tree_sum(node.kids[0]), tree_sum(node.kids[1]))


def bare(node: Node) -> Node:
    return node._replace(claim=None, kids=tuple(bare(k) for k in node.kids))


def build_tree(r: tuple, splits: dict, leaves: dict, cost) -> tuple[Node, Fraction]:
    """The tree at cell r with a claim on each maximal subtree of cost at most CHUNK_COST and on each leaf outside
    those; returns it and its cost."""
    if r not in splits:
        flat, claim = leaves[r]
        return Node(r, None, (), flat, claim), cost(flat)
    sx = splits[r]
    (lo, cl), (hi, ch) = (build_tree(k, splits, leaves, cost) for k in halves(r, sx))
    if cl + ch <= CHUNK_COST:
        return Node(r, "x" if sx else "y", (bare(lo), bare(hi)), False, add_all(tree_sum(lo), tree_sum(hi))), cl + ch
    return Node(r, "x" if sx else "y", (lo, hi), False, None), cl + ch


def leaves_of(node: Node) -> list[Node]:
    return [node] if node.dir is None else [x for k in node.kids for x in leaves_of(k)]


def chunks_of(node: Node) -> list[Node]:
    """The claimed subtrees, in leaf order."""
    return [node] if node.claim is not None else [x for k in node.kids for x in chunks_of(k)]


def part2(name: str, split, box, budgets, weights=None) -> Node:
    """The split tree of ∫∫ over [0, 8] × [−8, 8] (all outputs at once), the half-widths W·e within the budgets."""
    main, mbox = split[1], prelude(split, box)
    if mbox is None:
        raise ValueError(f"{name}: the prelude is refused")
    leaves, splits = refine(ROOT, lambda r: project(eval_cell2(main, mbox, *r), weights), limits_of(budgets))
    if any(flat is None for flat, _ in leaves.values()):
        raise ValueError(f"{name}: a cell is refused by both rules")
    return build_tree(ROOT, splits, leaves, lambda flat: cell2_cost(main, flat))[0]


def part2_cost(main, tree: Node) -> Fraction:
    return sum(cell2_cost(main, lf.flat) for lf in leaves_of(tree)) + THEOREM_COST * len(chunks_of(tree))
