"""Generator of the two-step certificate: f₂(7/5) < 1 < f₂(7/4), sup_J f₂ < 49/50 on J = [1250/979, 10000/7829] (s an
interval), 7829/10⁴ < K < 7832/10⁴ with 1/K at least 1/15000 inside J, and the pivots v₀, ω > 0, F < 1 (p5e §4–§6).

Every moment of formal/.../Instance/TwoStep.lean is the Gaussian expectation of a reduced erf-mixture integrand
(`program.TWO_STEP_DEFS`, p5e (34), (35), (40)–(43)) whose parameters are the raw moments upstream, widened by its
replacement allowance (`ledger` and the `*_vals` functions). A channel whose box holds wide parameters is a mean-value
form: the integral at the box centre (narrow parameters stay boxed) plus, per wide parameter i in order, its offset
times the integral over the whole box of the i-derivative (`program.deriv_prog`; telescoping, the fundamental theorem
of calculus in each parameter, then Fubini over t ∈ [0, 1]). One-dimensional integrals run over [0, 8],
two-dimensional ones over [0, 8] × [−8, 8] in binary split trees of product cells over unit squares, then are doubled
by evenness / the joint sign symmetry, with the tail at the true parameters. `python -m tools.order_one_cert.two_step`
prints every enclosure and gate.
"""
import sys
from fractions import Fraction
from typing import NamedTuple, Optional

from . import dyadic as dy
from .dyadic import Ival, mag, rat
from .generate import (CHUNK_COST, FLAT_COST, G, THEOREM_COST, TOL, UNIT, abs_hull, add_all, cell_cost, channel,
                       chunks_of, cost, fl, gauss, grid_pt, ledger, outer_f, refine, sigma, sum_claims,
                       values, widen)
from .program import PROGRAMS, deriv_prog, eval_ival, eval_jet

TAIL2 = 1 << (dy.P - 32)  # the tail at radius 8 of an envelope 32(1 + x²) or 32(1 + x² + y²)
TOLI = rat(TOL)
F_ = Fraction
CENTRE = dy.P - 32  # box centres are multiples of 2^-32

# Kernel cost per instruction of a two-dimensional midpoint cell (a value and two jets).
MID2_COST = Fraction(5, 3)

# Quadrature half-width budgets: of q, β, α, χ (for K); of C̃, ∫qInt, D̃; of F̃, ϱ̃, S̃₁₁, τ̃, ε̃; of k̃₀, k̃_h, m̃_B,
# m̃_N, ∫G; of f̃₂. SENS_* bound, per output, the derivative terms' quadrature half-width Σ_i |δ_i|·width(S_ik)/2.
BUDGET_BASE = Fraction(1, 200000)
BUDGET_COL1 = (Fraction(1, 5000),) * 3
BUDGET_ROW = (Fraction(1, 4000),) * 5
BUDGET_COL2 = (Fraction(1, 400),) * 5
BUDGET_FIN = (Fraction(1, 250),)
SENS_ROW, SENS_COL2, SENS_FIN = Fraction(1, 2000), Fraction(1, 1000), Fraction(1, 250)

CHECKS = {"lo": (F_(7, 5), F_(7, 5)), "hi": (F_(7, 4), F_(7, 4)), "J": (F_(1250, 979), F_(10000, 7829))}
K_LO, K_HI = F_(7829, 10000), F_(7832, 10000)
J_LO, J_HI = CHECKS["J"]
INSET = F_(1, 15000)

# Parameter layouts (program.TWO_STEP_DEFS) and the wide ones (the rest are boxed in the centre channel).
ROW_WIDE = [2, 3, 4]  # C, Q, D of (s, q, C, Q, D)
COL_WIDE = [3, 4, 6, 7, 8, 9, 10]  # C, Q, F, ϱ, S₁₁, τ, ε (D is unused) of (s, q, β, C, Q, D, F, ϱ, S₁₁, τ, ε)
FIN_WIDE = list(range(3, 14))  # C … m_N of (s, q, β, C, Q, D, F, ϱ, S₁₁, k₀, k_h, Q₂, m_B, m_N)


def centre(i: Ival) -> Ival:
    """The midpoint of i rounded down to a multiple of 2^-32 (inside i)."""
    m = (((i.lo + i.hi) // 2) >> CENTRE) << CENTRE
    if not i.lo <= m <= i.hi:
        raise ValueError("box entry narrower than the centre grid")
    return Ival(m, m)


def centre_box(box: list, wide: list) -> list:
    return [centre(b) if k in wide else b for k, b in enumerate(box)]


def cell_ival(a: int, b: int) -> Ival:
    return Ival(grid_pt(a), grid_pt(b))


def mid_pt(a: int, b: int) -> Ival:
    m = (a + b) << (dy.P - G - 1)
    return Ival(m, m)


def flat2_of(wx: int, wy: int, i: Ival) -> Ival:
    return Ival((i.lo * wx * wy) >> (2 * G), dy.ce(2 * G, i.hi * wx * wy))


def mid2_of(wx: int, wy: int, v: Ival, jx, jy) -> Ival:
    """hx·hy·V ± (hx³hy·sup|Jx2| + hx hy³·sup|Jy2|)/12 on a cell of widths wx·2^-G, wy·2^-G."""
    e = dy.cdiv(mag(jx.d2) * wx ** 3 * wy + mag(jy.d2) * wx * wy ** 3, 12 << (4 * G))
    return Ival(((v.lo * wx * wy) >> (2 * G)) - e, dy.ce(2 * G, v.hi * wx * wy) + e)


def set_at(box: list, i: int, x: Ival) -> list:
    return box[:i] + [x] + box[i + 1:]


# ---- two-dimensional split trees ----

class Node(NamedTuple):
    """A cell [a, b] × [c, d] (grid units, c, d signed): a leaf (`flat`: its rule) or split at the midpoint of x
    (dir "x") or y into `kids`; `claim` is its claimed enclosure (one `decide` check) or None (summed from its kids)."""
    a: int
    b: int
    c: int
    d: int
    dir: Optional[str]
    kids: tuple
    flat: bool
    claim: Optional[list]


ROOTS = [(k * UNIT, (k + 1) * UNIT, c * UNIT, (c + 1) * UNIT) for k in range(8) for c in range(-8, 8)]


def halves(r: tuple, sx: bool) -> tuple[tuple, tuple]:
    a, b, c, d = r
    if (b - a if sx else d - c) < 2:
        raise RuntimeError(f"cell {r} cannot be split further")
    if sx:
        return (a, (a + b) // 2, c, d), ((a + b) // 2, b, c, d)
    return (a, b, c, (c + d) // 2), (a, b, (c + d) // 2, d)


def refine_tree(errs_of, n: int, limits: list) -> tuple[dict, dict]:
    """Leaves of the split trees over ROOTS: per round, for the output furthest over budget, the leaves of largest
    error until they cover 4/3 of its excess (at most half its total) are split (errs_of(cell) = (errors, split in
    x?)); returns the leaves' errors and the splits {cell: x?}."""
    leaves = {r: errs_of(*r) for r in ROOTS}
    splits: dict = {}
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
                leaves[h] = errs_of(*h)


def tree_sum(node: Node) -> list[Ival]:
    return node.claim if node.claim is not None else add_all(tree_sum(node.kids[0]), tree_sum(node.kids[1]))


def bare(node: Node) -> Node:
    """The subtree without claims (inside a claimed node the checker recomputes it)."""
    return node._replace(claim=None, kids=tuple(bare(k) for k in node.kids))


def build_tree(r: tuple, splits: dict, flats: dict, bound, leaf_cost) -> tuple[Node, Fraction]:
    """The tree at cell r with a claim on each maximal subtree of cost at most CHUNK_COST and on each leaf outside
    those; returns it and its cost."""
    if r not in splits:
        return Node(*r, None, (), flats[r], bound(flats[r], *r)), leaf_cost(flats[r])
    sx = splits[r]
    (l, cl), (h, ch) = (build_tree(k, splits, flats, bound, leaf_cost) for k in halves(r, sx))
    if cl + ch <= CHUNK_COST:
        return Node(*r, "x" if sx else "y", (bare(l), bare(h)), False, add_all(tree_sum(l), tree_sum(h))), cl + ch
    return Node(*r, "x" if sx else "y", (l, h), False, None), cl + ch


def tree_leaves(node: Node) -> list[Node]:
    return [node] if node.dir is None else [x for k in node.kids for x in tree_leaves(k)]


def tree_claims(node: Node) -> int:
    return (node.claim is not None) + sum(tree_claims(k) for k in node.kids)


class Cell2(NamedTuple):
    """Enclosures of a cell integral by the midpoint and the flat rule (None if refused), and per output the
    half-widths the midpoint rule adds through its x- and y-terms and the flat rule beyond the centre value's width."""
    mid: Optional[list]
    flat: Optional[list]
    ex: Optional[list]
    ey: Optional[list]
    ef: Optional[list]


def eval_cell2(px, py, box, a: int, b: int, c: int, d: int) -> Cell2:
    """The midpoint rule: centre value, an x-jet along y = centre, a y-jet with x boxed over [a, b] (the other
    variable is param len(box))."""
    wx, wy = b - a, d - c
    xm, ym, xc, yc = mid_pt(a, b), mid_pt(c, d), cell_ival(a, b), cell_ival(c, d)
    vs = eval_ival(px, box + [ym], xm)
    jx = eval_jet(px, box + [ym], xc)
    jy = eval_jet(py, box + [xc], yc)
    iv = eval_ival(px, box + [yc], xc)
    mid = ex = ey = flat = ef = None
    if vs is not None and jx is not None and jy is not None:
        mid = [mid2_of(wx, wy, v, p, q) for v, p, q in zip(vs, jx, jy)]
        ex = [mag(p.d2) * wx ** 3 * wy / (12 << (4 * G)) for p in jx]
        ey = [mag(q.d2) * wx * wy ** 3 / (12 << (4 * G)) for q in jy]
    if iv is not None:
        flat = [flat2_of(wx, wy, i) for i in iv]
        if vs is not None:
            ef = [max(0, (i.hi - i.lo) - (v.hi - v.lo)) * wx * wy / (2 << (2 * G)) for i, v in zip(iv, vs)]
    return Cell2(mid, flat, ex, ey, ef)


def rule2(cl: Cell2, limits: list, wide_x: bool):
    """(flat?, errors, split in x?) of the cheaper-in-error rule of a cell (a flat cell splits its longer side)."""
    mid_e = None if cl.ex is None else [x + y for x, y in zip(cl.ex, cl.ey)]
    if mid_e is None or (cl.ef is not None and max(f / lim for f, lim in zip(cl.ef, limits))
                         <= max(e / lim for e, lim in zip(mid_e, limits))):
        return True, cl.ef, wide_x
    k = max(range(len(limits)), key=lambda i: mid_e[i] / limits[i])
    return False, mid_e, cl.ex[k] > cl.ey[k]


def forest_sum(n: int, trees: list[Node]) -> list[Ival]:
    total = [dy.ZERO] * n
    for tr in trees:
        total = add_all(tree_sum(tr), total)
    return total


def point2(name: str, px, py, box, budgets) -> tuple[list[Node], list[Ival]]:
    """The split trees of ∫∫ over [0, 8] × [−8, 8] at a box by the midpoint or flat rule per leaf, then leaves moved to
    the flat rule while the budgets allow; returns the trees and the sum of their claims."""
    limits = [float(bg) * (1 << dy.P) / 2 for bg in budgets]
    cache: dict = {}

    def errs_of(*k):
        cache[k] = eval_cell2(px, py, box, *k)
        if cache[k].mid is None and cache[k].flat is None:
            raise ValueError(f"{name}: cell {k} refused")
        _, e, sx = rule2(cache[k], limits, k[1] - k[0] >= k[3] - k[2])
        return e, sx

    leaves, splits = refine_tree(errs_of, len(limits), limits)
    flats = {k: rule2(cache[k], limits, True)[0] for k in leaves}
    totals = [sum(e[0][i] for e in leaves.values()) for i in range(len(limits))]
    mid_e = {k: [x + y for x, y in zip(cache[k].ex, cache[k].ey)] for k in leaves if cache[k].ex is not None}
    swaps = sorted((max((f - e) / lim for f, e, lim in zip(cache[k].ef, mid_e[k], limits)), k) for k in leaves
                   if not flats[k] and cache[k].ef is not None)
    for _, k in swaps:
        new = [t - e + f for t, e, f in zip(totals, mid_e[k], cache[k].ef)]
        if all(t <= lim for t, lim in zip(new, limits)):
            totals, flats[k] = new, True
    trees = [build_tree(r, splits, flats, lambda flat, *k: cache[k].flat if flat else cache[k].mid,
                        lambda flat: len(px[0]) * (FLAT_COST if flat else MID2_COST))[0] for r in ROOTS]
    return trees, forest_sum(len(px[1]), trees)


# ---- the mean-value form ----

class MV(NamedTuple):
    """A mean-value channel over [0, 8] (chunks) or [0, 8] × [−8, 8] (split trees): the integrals P_k at the centre
    box `cbox`, the integrals S_ik of the derivative program (`program.deriv_prog`, outputs ∂_i out_k) over the full
    `box`, and the Gaussian expectations gauss(P_k + Σ_i δ_i S_ik), δ_i = box_i − cbox_i."""
    name: str
    progs: tuple
    wide: list
    cbox: list
    box: list
    centre: list
    deriv: list
    total: list


def offsets(box: list, cbox: list, wide: list) -> list[Ival]:
    return [dy.sub(box[i], cbox[i]) for i in wide]


def combine(pt: list[Ival], sens: list[Ival], deltas: list[Ival], tail: int) -> list[Ival]:
    """gauss(P_k + Σ_i δ_i S_ik): the telescoped mean-value form on the half domain, doubled, with the tail at the
    true parameters."""
    n = len(pt)
    total = list(pt)
    for j, dl in enumerate(deltas):
        total = add_all([dy.mul(dl, t) for t in sens[j * n:(j + 1) * n]], total)
    return [gauss(t, tail) for t in total]


def deriv_budgets(deltas: list[Ival], n: int, sens) -> list:
    """Each S_ik gets the half-width sens / Σ_i |δ_i|, so that Σ_i |δ_i|·width(S_ik)/2 ≤ sens."""
    return [sens / sum(Fraction(mag(dl), 1 << dy.P) for dl in deltas)] * (n * len(deltas))


def mv1(name: str, prog: str, box: list, wide: list, budgets, sens, tail: int) -> MV:
    p = PROGRAMS[prog]
    dp = deriv_prog(p, wide)
    cbox = centre_box(box, wide)
    deltas = offsets(box, cbox, wide)
    centre = chunks_of(f"{name} ({prog})", p, cbox, refine(p, cbox, budgets), lambda flat: cell_cost(p, flat))
    deriv = chunks_of(f"{name} (d {prog})", dp, box, refine(dp, box, deriv_budgets(deltas, len(p[1]), sens)),
                      lambda flat: cell_cost(dp, flat))
    total = combine(sum_claims(len(p[1]), centre), sum_claims(len(dp[1]), deriv), deltas, tail)
    return MV(name, (prog,), wide, cbox, box, centre, deriv, total)


def mv2(name: str, progs: tuple[str, str], box: list, wide: list, budgets, sens) -> MV:
    px, py = PROGRAMS[progs[0]], PROGRAMS[progs[1]]
    cbox = centre_box(box, wide)
    deltas = offsets(box, cbox, wide)
    centre, pt = point2(name, px, py, cbox, budgets)
    deriv, st = point2(f"{name} (d)", deriv_prog(px, wide), deriv_prog(py, wide), box,
                       deriv_budgets(deltas, len(px[1]), sens))
    return MV(name, progs, wide, cbox, box, centre, deriv, combine(pt, st, deltas, TAIL2))


def mv_cells(ch: MV) -> tuple[int, int]:
    """(centre cells, derivative cells)."""
    if len(ch.progs) == 1:
        return tuple(sum(len(k.pts) for k in part) for part in (ch.centre, ch.deriv))
    return tuple(sum(len(tree_leaves(tr)) for tr in part) for part in (ch.centre, ch.deriv))


def mv_cost(ch: MV) -> Fraction:
    """The modelled kernel cost: per cell its program length times its rule's cost, per claim THEOREM_COST."""
    p = PROGRAMS[ch.progs[0]]
    c = Fraction(0)
    for part, prog in ((ch.centre, p), (ch.deriv, deriv_prog(p, ch.wide))):
        if len(ch.progs) == 1:
            c += sum(cell_cost(prog, k.flat) * len(k.pts) + THEOREM_COST for k in part)
        else:
            c += sum(len(prog[0]) * (FLAT_COST if lf.flat else MID2_COST) for tr in part for lf in tree_leaves(tr))
            c += THEOREM_COST * sum(tree_claims(tr) for tr in part)
    return c


# ---- the moments and their ledger ----

class Base(NamedTuple):
    q: Ival
    beta: Ival
    alpha: Ival
    chi: Ival
    K: Ival
    chans: list


def base() -> Base:
    """q, β, α = E d(z)², χ = E tanh(√q z)² and K = χ + β(q + α) (#90's programs for q, β, α)."""
    qc = channel("q2Ch", "qProg", [], "[]", [BUDGET_BASE])
    q = qc.total[0]
    bc = channel("beta2Ch", "betaProg", [q], "[q2Ch.val 0]", [BUDGET_BASE])
    ac = channel("alphaCh", "betaProg", [dy.ONE], "[Ival.one]", [BUDGET_BASE])
    cc = channel("chiCh", "chiProg", [q], "[q2Ch.val 0]", [BUDGET_BASE])
    beta, alpha, chi = bc.total[0], ac.total[0], cc.total[0]
    return Base(q, beta, alpha, chi, dy.add(chi, dy.mul(beta, dy.add(q, alpha))), [qc, bc, ac, cc])


def first_row_vals(lg, bs: Base, s: Ival, c: Ival, d: Ival, tot: list[Ival]) -> dict:
    """F, ϱ, S₁₁, τ, ε from the totals of F̃, ϱ̃, S̃₁₁, τ̃, ε̃ and the ledger: tol(|J| + s√q) (19),
    tol√β·n, tol(2 + tol)n², tol√q·n, tol·n with n² = E a₁² = 1 + s²χ."""
    n2 = dy.add(dy.ONE, dy.mul(dy.sq(s), bs.chi))
    n = dy.sqrt(n2)
    return dict(F=outer_f(lg, s, c, d, tot[0]), rho=widen(tot[1], dy.mul(TOLI, dy.mul(dy.sqrt(bs.beta), n))),
                S11=widen(tot[2], dy.mul(dy.mul(TOLI, dy.add(rat(F_(2)), TOLI)), n2)),
                tau=widen(tot[3], dy.mul(dy.mul(TOLI, lg.sq), n)), epsE=widen(tot[4], dy.mul(TOLI, n)), n=n)


def second_col_vals(lg, bs: Base, m: dict, tot: list[Ival]) -> dict:
    """k₀, k_h, m_B, m_N, Q₂ from the totals of k̃₀, k̃_h, m̃_B, m̃_N, ∫G: tol√q, tol√Q, tol√β, tol|α|√ω(1 − Q), tol."""
    mn_err = dy.mul(dy.mul(TOLI, abs_hull(m["disp2"])), dy.mul(dy.sqrt(m["omega"]), dy.sub(dy.ONE, m["Q"])))
    return dict(k0=widen(tot[0], dy.mul(TOLI, lg.sq)), kh=widen(tot[1], dy.mul(TOLI, dy.sqrt(m["Q"]))),
                mB=widen(tot[2], dy.mul(TOLI, dy.sqrt(bs.beta))), mN=widen(tot[3], mn_err),
                Q2=widen(dy.sub(dy.ONE, tot[4]), TOLI))


def f2_err(m: dict) -> Ival:
    """The output ledger (44): tol(n + |α| + |k⊥|/(2√v₀) + |ℓ₀| + |ℓ₁|)."""
    kp = dy.mul(abs_hull(m["kperp"]), dy.inv(dy.mul_nat(dy.sqrt(m["v0"]), 2)))
    return dy.mul(TOLI, dy.add(dy.add(m["n"], abs_hull(m["disp2"])),
                               dy.add(dy.add(kp, abs_hull(m["ell0"])), abs_hull(m["ell1"]))))


class Check(NamedTuple):
    name: str
    s: Ival
    m: dict
    gates: dict
    col1: object
    mvs: list  # row, col2, fin


def run_check(name: str, bs: Base, lo: Fraction, hi: Fraction, scale: Fraction = Fraction(1)) -> Check:
    """All moments of TwoStep at s ∈ [lo, hi], in order, and the check's gates (every budget times scale)."""
    sc = lambda budgets: [bg * scale for bg in budgets]
    s = dy.of_rat(lo, hi)
    lg = ledger(bs.q)
    m = dict(s=s)
    col1 = channel(f"{name}_col1", "innerProg", [bs.beta, s], "", sc(BUDGET_COL1))
    m["C"], m["Q"], m["D"] = values(lg, *col1.total)
    m["v0"] = sigma(lg, m["C"], m["Q"])
    m["J"] = dy.mul(s, dy.add(m["C"], m["D"]))
    row = mv1(f"{name}_row", "rowProg", [s, bs.q, m["C"], m["Q"], m["D"]], ROW_WIDE, sc(BUDGET_ROW),
              SENS_ROW * scale, TAIL2)
    m.update(first_row_vals(lg, bs, s, m["C"], m["D"], row.total))
    m["omega"] = dy.sub(m["S11"], dy.mul(dy.sq(m["rho"]), dy.inv(bs.beta)))
    m["kappa1"] = dy.mul(m["epsE"], dy.inv(dy.sqrt(m["v0"])))
    m["kappa0"] = dy.mul(dy.sub(m["tau"], dy.mul(m["C"], m["kappa1"])), lg.iq)
    m["disp2"] = dy.mul(s, dy.sub(dy.ONE, m["F"]))
    first = [s, bs.q, bs.beta, m["C"], m["Q"], m["D"], m["F"], m["rho"], m["S11"]]
    col2 = mv2(f"{name}_col2", ("colXProg", "colYProg"), first + [m["tau"], m["epsE"]], COL_WIDE, sc(BUDGET_COL2),
               SENS_COL2 * scale)
    m.update(second_col_vals(lg, bs, m, col2.total))
    m["kperp"] = dy.sub(m["kh"], dy.mul(dy.mul(m["C"], lg.iq), m["k0"]))
    m["v2"] = dy.sub(dy.sub(m["Q2"], dy.mul(dy.sq(m["k0"]), lg.iq)), dy.mul(dy.sq(m["kperp"]), dy.inv(m["v0"])))
    so = dy.sqrt(m["omega"])
    m["ell0"] = dy.sub(dy.add(dy.mul(m["mB"], dy.inv(bs.beta)), dy.mul(s, m["k0"])),
                       dy.mul(dy.mul(m["rho"], m["mN"]), dy.inv(dy.mul(bs.beta, so))))
    m["ell1"] = dy.add(dy.mul(m["mN"], dy.inv(so)), dy.mul(m["disp2"], m["kh"]))
    fin = mv2(f"{name}_fin", ("finXProg", "finYProg"), first + [m["k0"], m["kh"], m["Q2"], m["mB"], m["mN"]],
              FIN_WIDE, sc(BUDGET_FIN), SENS_FIN * scale)
    m["f2"] = widen(fin.total[0], f2_err(m))
    return Check(name, s, m, gates(name, bs, m), col1, [row, col2, fin])


def le_one(i: Ival) -> bool:
    return dy.mag(i) <= dy.ONE.hi


def gates(name: str, bs: Base, m: dict) -> dict:
    """The pivots, the envelopes' parameter conditions and the output gate of one check."""
    env = dy.add(dy.add(dy.mul(abs_hull(m["kperp"]), dy.inv(dy.sqrt(m["v0"]))), abs_hull(m["ell0"])),
                 abs_hull(m["ell1"]))
    out = {"lo": lambda f: dy.hi_lt(f, F_(1)), "hi": lambda f: dy.lo_gt(f, F_(1)),
           "J": lambda f: dy.hi_lt(f, F_(49, 50))}[name]
    return {"v0 > 0": dy.pos(m["v0"]), "omega > 0": dy.pos(m["omega"]), "omega <= 1": le_one(m["omega"]),
            "F < 1": dy.hi_lt(m["F"], F_(1)), "|alpha| <= 1": le_one(m["disp2"]),
            "|k_perp|/sqrt(v0) + |l0| + |l1| < 8": dy.hi_lt(env, F_(8)),
            "0 < beta <= 1": dy.pos(bs.beta) and le_one(bs.beta),
            "0 < s <= 7/4": dy.pos(m["s"]) and m["s"].hi <= dy.rat(F_(7, 4)).hi, "f2": out(m["f2"])}


def k_gates(k: Ival) -> dict:
    """7829/10⁴ < K < 7832/10⁴, and 1/K at least 1/15000 inside J: K < 1/(J_lo + inset), K > 1/(J_hi − inset)."""
    return {"K bracket": dy.lo_gt(k, K_LO) and dy.hi_lt(k, K_HI),
            "1/K inside J": dy.hi_lt(k, 1 / (J_LO + INSET)) and dy.lo_gt(k, 1 / (J_HI - INSET))}


ORDER = ["C", "Q", "D", "v0", "J", "F", "rho", "S11", "tau", "epsE", "omega", "kappa1", "kappa0", "disp2", "k0", "kh",
         "Q2", "mB", "mN", "kperp", "v2", "ell0", "ell1", "f2"]


def build(log, scale: Fraction = Fraction(1)):
    bs = base()
    for k in ("q", "beta", "alpha", "chi", "K"):
        log(k, fl(getattr(bs, k)))
    kg = k_gates(bs.K)
    log("K gates", kg)
    checks = [run_check(name, bs, lo, hi, scale) for name, (lo, hi) in CHECKS.items()]
    ok = all(kg.values())
    for ch in checks:
        log(f"check {ch.name} s = {fl(ch.s)}")
        for k in ORDER:
            log(f"  {k}", fl(ch.m[k]))
        log("  cells", {ch.col1.name: sum(len(x.pts) for x in ch.col1.chunks)},
            {mv.name: mv_cells(mv) for mv in ch.mvs})
        log("  gates", {k: "OK" if v else "FAIL" for k, v in ch.gates.items()})
        ok &= all(ch.gates.values())
    c1 = sum(cost(c) for c in bs.chans + [ch.col1 for ch in checks])
    cm = {mv.name: float(mv_cost(mv)) for ch in checks for mv in ch.mvs}
    log("costs: base + col1", float(c1), "| mean-value channels", cm, "| total", float(c1) + sum(cm.values()))
    log("gates", "OK" if ok else "FAIL")
    return bs, checks, ok


def main():
    _, _, ok = build(print)
    if not ok:
        sys.exit("a gate fails")


if __name__ == "__main__":
    main()
