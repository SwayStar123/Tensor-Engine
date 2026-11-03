"""Generator of the two-step certificate: f₂(7/5) < 1 < f₂(7/4), sup_J f₂ < 49/50 on J = [1250/979, 10000/7829] (s an
interval), 7829/10⁴ < K < 7832/10⁴ with 1/K at least 1/15000 inside J, and the pivots v₀, ω > 0, F < 1 (p5e §4–§6).

Every moment of formal/.../Instance/TwoStep.lean is the Gaussian expectation of a reduced erf-mixture integrand
(`program.TWO_STEP_DEFS`, p5e (34), (35), (40)–(43)) whose parameters are the raw moments upstream, widened by its
replacement allowance (`ledger` and the `*_vals` functions). A channel whose box holds wide parameters is a mean-value
form: the integral at the box centre (narrow parameters stay boxed), plus, per wide parameter i in order, its offset
times the integral of the i-derivative over the whole box (`program.swap_var` jets, flat rule; telescoping and the mean
value theorem pointwise). One-dimensional integrals run over [0, 8], two-dimensional ones over [0, 8] × [−8, 8] in
strips [a, b] × [−8, 8] of product cells, then doubled by evenness / the joint sign symmetry, with the tail at the true
parameters. `python -m tools.order_one_cert.two_step` prints every enclosure and gate.
"""
import sys
from fractions import Fraction
from typing import NamedTuple, Optional

from . import dyadic as dy
from .dyadic import Ival, mag, rat
from .generate import (FLAT_COST, G, THEOREM_COST, TOL, UNIT, Chunk, abs_hull, add_all, cell_cost, channel,
                       chunks_of, cost, fl, flat_of, gauss, grid_pt, ledger, outer_f, refine, sigma, sum_claims,
                       values, widen)
from .program import PROGRAMS, eval_ival, eval_jet, swap_var

TAIL2 = 1 << (dy.P - 32)  # the tail at radius 8 of an envelope 32(1 + x²) or 32(1 + x² + y²)
R = 8 * UNIT  # radius in grid units
TOLI = rat(TOL)
F_ = Fraction
CENTRE = dy.P - 32  # box centres are multiples of 2^-32

# Kernel cost per instruction of a two-dimensional midpoint cell (a value and two jets) and of a jet alone.
MID2_COST = Fraction(5, 3)
JET_COST = Fraction(2, 3)

# Quadrature half-width budgets: of q, β, α, χ (for K); of C̃, ∫qInt, D̃; of F̃, ϱ̃, S̃₁₁, τ̃, ε̃; of k̃₀, k̃_h, m̃_B,
# m̃_N, ∫G; of f̃₂. SENS is the budget of each mean-value channel's derivative terms, per output.
BUDGET_BASE = Fraction(1, 200000)
BUDGET_COL1 = (Fraction(1, 5000),) * 3
BUDGET_ROW = (Fraction(1, 4000),) * 5
BUDGET_COL2 = (Fraction(1, 2000),) * 5
BUDGET_FIN = (Fraction(1, 500),)
SENS = Fraction(1, 2000)

CHECKS = {"lo": (F_(7, 5), F_(7, 5)), "hi": (F_(7, 4), F_(7, 4)), "J": (F_(1250, 979), F_(10000, 7829))}
K_LO, K_HI = F_(7829, 10000), F_(7832, 10000)
J_LO, J_HI = CHECKS["J"]
INSET = F_(1, 15000)

# Parameter layouts (program.TWO_STEP_DEFS) and the wide ones (the rest are boxed in the centre channel).
ROW_WIDE = [2, 3, 4]  # C, Q, D of (s, q, C, Q, D)
COL_WIDE = list(range(3, 11))  # C … ε of (s, q, β, C, Q, D, F, ϱ, S₁₁, τ, ε)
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


# ---- two-dimensional strips ----

class Strip(NamedTuple):
    a: int
    b: int
    chunks: list  # `Chunk`s over y ∈ [−8, 8] (start, pts in y grid units, signed)


def split_strips(strips: dict, split_x: set, split_y: set):
    """Bisects the y-cells in split_y and, in split_x, whole strips."""
    for a, b, c, d in split_y:
        if (a, b) in split_x:
            continue
        if d - c < 2:
            raise RuntimeError(f"cell y [{c}, {d}] cannot be split further")
        ys = strips[(a, b)]
        i = ys.index((c, d))
        ys[i:i + 1] = [(c, (c + d) // 2), ((c + d) // 2, d)]
    for a, b in split_x:
        if b - a < 2:
            raise RuntimeError(f"strip [{a}, {b}] cannot be split further")
        ys = strips.pop((a, b))
        strips[(a, (a + b) // 2)], strips[((a + b) // 2, b)] = list(ys), list(ys)


def refine_strips(errs_of, n: int, limits: list) -> dict:
    """Strips {(a, b): [(c, d)]} of [0, 8] × [−8, 8]: per round, for the output furthest over budget, the cells of
    largest error until they cover its excess are split (errs_of(cell) = (errors, split in x?))."""
    strips = {(k * UNIT, (k + 1) * UNIT): [(c * UNIT, (c + 1) * UNIT) for c in range(-8, 8)] for k in range(8)}
    info: dict = {}
    while True:
        keys = [(a, b, c, d) for (a, b), ys in strips.items() for c, d in ys]
        for k in keys:
            if k not in info:
                info[k] = errs_of(*k)
        totals = [sum(info[k][0][i] for k in keys) for i in range(n)]
        worst = max(range(n), key=lambda i: totals[i] / limits[i])
        if totals[worst] <= limits[worst]:
            return strips, info
        excess, picked = totals[worst] - limits[worst], 0.0
        split_x, split_y = set(), set()
        for k in sorted(keys, key=lambda k: -info[k][0][worst]):
            if picked >= excess * 4 / 3:
                break
            picked += info[k][0][worst]
            (split_x.add(k[:2]) if info[k][1] else split_y.add(k))
        split_strips(strips, split_x, split_y)


class Cell2(NamedTuple):
    """Enclosures of a cell integral by the midpoint and the flat rule (None if refused), and per output the
    half-widths the midpoint rule adds through its x- and y-terms and the flat rule beyond the centre value's width."""
    mid: Optional[list]
    flat: Optional[list]
    ex: Optional[list]
    ey: Optional[list]
    ef: Optional[list]


def eval_cell2(px, py, box, a: int, b: int, c: int, d: int) -> Cell2:
    """The midpoint rule: centre value, an x-jet along y = centre, a y-jet with x boxed over [a, b]."""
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


def rule2(cl: Cell2, limits: list):
    """(flat?, errors, split in x?) of the cheaper-in-error rule of a cell."""
    mid_e = None if cl.ex is None else [x + y for x, y in zip(cl.ex, cl.ey)]
    if mid_e is None and cl.ef is None:
        return None, [float("inf")] * len(limits), True
    if mid_e is None or (cl.ef is not None and max(f / lim for f, lim in zip(cl.ef, limits))
                         <= max(e / lim for e, lim in zip(mid_e, limits))):
        return True, cl.ef, True
    k = max(range(len(limits)), key=lambda i: mid_e[i] / limits[i])
    return False, mid_e, cl.ex[k] > cl.ey[k]


def strip_chunks(name: str, p, box, parts: dict, bound, cost_of) -> list[Strip]:
    """Chunks along y of each strip, with their claims (bound(flat, a, b, c, d) the cell enclosures)."""
    strips = []
    for (a, b), ys in sorted(parts.items()):
        chunks = chunks_of(f"{name} strip [{a}, {b}]", p, box, ys, cost_of,
                           lambda _p, _box, flat, c, d, a=a, b=b: bound(flat, a, b, c, d))
        if chunks[0].start != -R or chunks[-1].pts[-1] != R:
            raise RuntimeError("strip does not cover [−8, 8]")
        strips.append(Strip(a, b, chunks))
    return strips


def strips_sum(n: int, strips: list[Strip]) -> list[Ival]:
    total = [dy.ZERO] * n
    for st in strips:
        total = add_all(sum_claims(n, st.chunks), total)
    return total


def point2(name: str, px, py, box, budgets) -> tuple[list[Strip], list[Ival]]:
    """The midpoint/flat strips of ∫∫ over [0, 8] × [−8, 8] at a box, then cells moved to the flat rule while the
    budgets allow; returns the strips and the sum of their claims."""
    limits = [float(bg) * (1 << dy.P) / 2 for bg in budgets]
    cache: dict = {}

    def errs_of(*k):
        cache[k] = eval_cell2(px, py, box, *k)
        _, e, sx = rule2(cache[k], limits)
        return e, sx

    parts, info = refine_strips(errs_of, len(limits), limits)
    keys = [(a, b, c, d) for (a, b), ys in parts.items() for c, d in ys]
    flats = {k: rule2(cache[k], limits)[0] for k in keys}
    totals = [sum(info[k][0][i] for k in keys) for i in range(len(limits))]
    mid_e = {k: [x + y for x, y in zip(cache[k].ex, cache[k].ey)] for k in keys if cache[k].ex is not None}
    swaps = sorted((max((f - e) / lim for f, e, lim in zip(cache[k].ef, mid_e[k], limits)), k) for k in keys
                   if not flats[k] and cache[k].ef is not None)
    for _, k in swaps:
        new = [t - e + f for t, e, f in zip(totals, mid_e[k], cache[k].ef)]
        if all(t <= lim for t, lim in zip(new, limits)):
            totals, flats[k] = new, True
    cells = {s: [(c, d, flats[(*s, c, d)]) for c, d in sorted(ys)] for s, ys in parts.items()}
    strips = strip_chunks(name, px, box, cells,
                          lambda flat, a, b, c, d: cache[(a, b, c, d)].flat if flat else cache[(a, b, c, d)].mid,
                          lambda flat: len(px[0]) * (FLAT_COST if flat else MID2_COST))
    return strips, strips_sum(len(px[1]), strips)


# ---- the mean-value form ----

class Sens(NamedTuple):
    """The integral over the half domain of the derivative in param i over the whole box (flat rule on jets of
    swap_var(prog, i)): `chunks` in one dimension, `strips` in two."""
    i: int
    chunks: list
    strips: list
    total: list


class MV(NamedTuple):
    """A mean-value channel: centre box, full box, the centre integral's chunks / strips and sum, the derivative
    terms, and the Gaussian expectations."""
    name: str
    progs: tuple
    cbox: list
    box: list
    chunks: list
    strips: list
    sens: list
    total: list


def sens_cell1(sw, box, i: int, a: int, b: int) -> Optional[list[Ival]]:
    jets = eval_jet(sw, set_at(box, i, cell_ival(a, b)), box[i])
    return None if jets is None else [flat_of(b - a, j.d1) for j in jets]


def sens_cell2(sw, box, i: int, n: int, a: int, b: int, c: int, d: int) -> Optional[list[Ival]]:
    jets = eval_jet(sw, set_at(set_at(box, i, cell_ival(a, b)), n, cell_ival(c, d)), box[i])
    return None if jets is None else [flat2_of(b - a, d - c, j.d1) for j in jets]


def offsets(box: list, cbox: list, wide: list) -> list[Ival]:
    return [dy.sub(box[i], cbox[i]) for i in wide]


def sens_errs(cells: list, deltas: list[Ival]) -> list[float]:
    """Per output, Σ_i |δ_i|·(half-width of the cell's derivative integral)."""
    return [sum(mag(dl) / (1 << dy.P) * (c[k].hi - c[k].lo) / 2 for dl, c in zip(deltas, cells))
            for k in range(len(cells[0]))]


def combine(pt: list[Ival], sens: list[Sens], deltas: list[Ival], tail: int) -> list[Ival]:
    """gauss(P + Σ_i δ_i S_i): the telescoped mean-value form on the half domain, doubled, with the tail."""
    total = list(pt)
    for dl, s in zip(deltas, sens):
        total = add_all([dy.mul(dl, t) for t in s.total], total)
    return [gauss(t, tail) for t in total]


def mv1(name: str, prog: str, box: list, wide: list, budgets, tail: int) -> MV:
    p = PROGRAMS[prog]
    cbox = centre_box(box, wide)
    chunks = chunks_of(f"{name} ({prog})", p, cbox, refine(p, cbox, budgets), lambda flat: cell_cost(p, flat))
    deltas = offsets(box, cbox, wide)
    sws = {i: swap_var(p, i) for i in wide}
    limit = float(SENS) * (1 << dy.P) / 2
    cells = [(k * UNIT, (k + 1) * UNIT) for k in range(8)]
    info = {}
    while True:
        for c in cells:
            if c not in info:
                vals = [sens_cell1(sws[i], box, i, *c) for i in wide]
                if any(v is None for v in vals):
                    raise ValueError(f"{name}: derivative cell {c} refused")
                info[c] = vals
        errs = {c: sens_errs(info[c], deltas) for c in cells}
        totals = [sum(errs[c][k] for c in cells) for k in range(len(p[1]))]
        worst = max(range(len(totals)), key=lambda k: totals[k])
        if totals[worst] <= limit:
            break
        a, b = max(cells, key=lambda c: errs[c][worst])
        cells.remove((a, b))
        cells += [(a, (a + b) // 2), ((a + b) // 2, b)]
    cells.sort()
    sens = []
    for n_, i in enumerate(wide):
        ch = chunks_of(f"{name} d/dp{i}", sws[i], box, [(a, b, True) for a, b in cells],
                       lambda flat: len(p[0]) * JET_COST,
                       lambda _p, _box, _flat, a, b, n_=n_: info[(a, b)][n_])
        sens.append(Sens(i, ch, [], sum_claims(len(p[1]), ch)))
    pt = sum_claims(len(p[1]), chunks)
    return MV(name, (prog,), cbox, box, chunks, [], sens, combine(pt, sens, deltas, tail))


def mv2(name: str, progs: tuple[str, str], box: list, wide: list, budgets) -> MV:
    px, py = PROGRAMS[progs[0]], PROGRAMS[progs[1]]
    n, nout = len(box), len(px[1])
    cbox = centre_box(box, wide)
    strips, pt = point2(name, px, py, cbox, budgets)
    deltas = offsets(box, cbox, wide)
    sws = {i: swap_var(px, i) for i in wide}
    limits = [float(SENS) * (1 << dy.P) / 2] * nout
    cache: dict = {}

    def errs_of(a, b, c, d):
        vals = [sens_cell2(sws[i], box + [dy.ZERO], i, n, a, b, c, d) for i in wide]
        if any(v is None for v in vals):
            raise ValueError(f"{name}: derivative cell {(a, b, c, d)} refused")
        cache[(a, b, c, d)] = vals
        return sens_errs(vals, deltas), b - a > d - c

    parts, _ = refine_strips(errs_of, nout, limits)
    cells = {s: [(c, d, True) for c, d in sorted(ys)] for s, ys in parts.items()}
    sens = []
    for n_, i in enumerate(wide):
        st = strip_chunks(f"{name} d/dp{i}", sws[i], box, cells,
                          lambda _flat, a, b, c, d, n_=n_: cache[(a, b, c, d)][n_],
                          lambda flat: len(px[0]) * JET_COST)
        sens.append(Sens(i, [], st, strips_sum(nout, st)))
    return MV(name, progs, cbox, box, [], strips, sens, combine(pt, sens, deltas, TAIL2))


def mv_cells(ch: MV) -> tuple[int, int]:
    """(centre cells, derivative cells per wide parameter)."""
    pts = sum(len(c.pts) for c in ch.chunks) + sum(len(c.pts) for st in ch.strips for c in st.chunks)
    s = ch.sens[0]
    return pts, sum(len(c.pts) for c in s.chunks) + sum(len(c.pts) for st in s.strips for c in st.chunks)


def mv_cost(ch: MV) -> Fraction:
    p = PROGRAMS[ch.progs[0]]
    mid = MID2_COST if ch.strips else Fraction(1)
    c = sum(len(p[0]) * (FLAT_COST if k.flat else mid) * len(k.pts) + THEOREM_COST
            for k in ch.chunks + [k for st in ch.strips for k in st.chunks])
    for s in ch.sens:
        c += sum(len(p[0]) * JET_COST * len(k.pts) + THEOREM_COST
                 for k in s.chunks + [k for st in s.strips for k in st.chunks])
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


def run_check(name: str, bs: Base, lo: Fraction, hi: Fraction) -> Check:
    """All moments of TwoStep at s ∈ [lo, hi], in order, and the check's gates."""
    s = dy.of_rat(lo, hi)
    lg = ledger(bs.q)
    m = dict(s=s)
    col1 = channel(f"{name}_col1", "innerProg", [bs.beta, s], "", BUDGET_COL1)
    m["C"], m["Q"], m["D"] = values(lg, *col1.total)
    m["v0"] = sigma(lg, m["C"], m["Q"])
    m["J"] = dy.mul(s, dy.add(m["C"], m["D"]))
    row = mv1(f"{name}_row", "rowProg", [s, bs.q, m["C"], m["Q"], m["D"]], ROW_WIDE, BUDGET_ROW, TAIL2)
    m.update(first_row_vals(lg, bs, s, m["C"], m["D"], row.total))
    m["omega"] = dy.sub(m["S11"], dy.mul(dy.sq(m["rho"]), dy.inv(bs.beta)))
    m["kappa1"] = dy.mul(m["epsE"], dy.inv(dy.sqrt(m["v0"])))
    m["kappa0"] = dy.mul(dy.sub(m["tau"], dy.mul(m["C"], m["kappa1"])), lg.iq)
    m["disp2"] = dy.mul(s, dy.sub(dy.ONE, m["F"]))
    first = [s, bs.q, bs.beta, m["C"], m["Q"], m["D"], m["F"], m["rho"], m["S11"]]
    col2 = mv2(f"{name}_col2", ("colXProg", "colYProg"), first + [m["tau"], m["epsE"]], COL_WIDE, BUDGET_COL2)
    m.update(second_col_vals(lg, bs, m, col2.total))
    m["kperp"] = dy.sub(m["kh"], dy.mul(dy.mul(m["C"], lg.iq), m["k0"]))
    m["v2"] = dy.sub(dy.sub(m["Q2"], dy.mul(dy.sq(m["k0"]), lg.iq)), dy.mul(dy.sq(m["kperp"]), dy.inv(m["v0"])))
    so = dy.sqrt(m["omega"])
    m["ell0"] = dy.sub(dy.add(dy.mul(m["mB"], dy.inv(bs.beta)), dy.mul(s, m["k0"])),
                       dy.mul(dy.mul(m["rho"], m["mN"]), dy.inv(dy.mul(bs.beta, so))))
    m["ell1"] = dy.add(dy.mul(m["mN"], dy.inv(so)), dy.mul(m["disp2"], m["kh"]))
    fin = mv2(f"{name}_fin", ("finXProg", "finYProg"), first + [m["k0"], m["kh"], m["Q2"], m["mB"], m["mN"]],
              FIN_WIDE, BUDGET_FIN)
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
            "0 < beta <= 1": dy.pos(bs.beta) and le_one(bs.beta), "0 < s <= 7/4": dy.pos(m["s"]) and m["s"].hi <= dy.rat(F_(7, 4)).hi, "f2": out(m["f2"])}


def k_gates(k: Ival) -> dict:
    """7829/10⁴ < K < 7832/10⁴, and 1/K at least 1/15000 inside J: K < 1/(J_lo + inset), K > 1/(J_hi − inset)."""
    return {"K bracket": dy.lo_gt(k, K_LO) and dy.hi_lt(k, K_HI),
            "1/K inside J": dy.hi_lt(k, 1 / (J_LO + INSET)) and dy.lo_gt(k, 1 / (J_HI - INSET))}


ORDER = ["C", "Q", "D", "v0", "J", "F", "rho", "S11", "tau", "epsE", "omega", "kappa1", "kappa0", "disp2", "k0", "kh",
         "Q2", "mB", "mN", "kperp", "v2", "ell0", "ell1", "f2"]


def build(log):
    bs = base()
    for k in ("q", "beta", "alpha", "chi", "K"):
        log(k, fl(getattr(bs, k)))
    kg = k_gates(bs.K)
    log("K gates", kg)
    checks = [run_check(name, bs, lo, hi) for name, (lo, hi) in CHECKS.items()]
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
