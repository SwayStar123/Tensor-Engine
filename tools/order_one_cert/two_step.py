"""Generator of the two-step certificate: f₂(7/5) < 1 < f₂(7/4), sup_J f₂ < 49/50 on J = [1250/979, 10000/7829] (s an
interval), 7829/10⁴ < K < 7832/10⁴ with 1/K at least 1/15000 inside J, and the pivots ω, v₀ > 0, F < 1 (p5e §4–§6).

Every moment of formal/.../Instance/TwoStep.lean is the Gaussian expectation of a reduced erf-mixture integrand
(`program.TWO_STEP_DEFS`, p5e (34), (35), (40)–(43)) over an adaptive dyadic partition, widened by its replacement
allowance (`LEDGER`). One-dimensional channels are `generate.channel`; the two second-step integrals run over
[0, 8] × [−8, 8] (doubled by the joint sign symmetry) in strips [a, b] × [−8, 8] of product cells, each by the
iterated midpoint rule (value at the centre, a u-jet along y = centre, a y-jet with u boxed over [a, b]) or by the flat
rule. `python -m tools.order_one_cert.two_step` prints every enclosure and gate.
"""
import sys
from fractions import Fraction
from typing import NamedTuple, Optional

from . import dyadic as dy
from .dyadic import Ival, mag, rat
from .generate import (CHUNK_COST, FLAT_COST, G, THEOREM_COST, TOL, UNIT, Channel, Chunk, abs_hull, add_all, channel,
                       chunks_of, cost, fl, grid_pt, ledger, outer_f, sigma, sum_claims, values, widen)
from .program import PROGRAMS, eval_ival, eval_jet

TAIL2 = 1 << (dy.P - 32)  # the tail of an envelope 32(1 + x²) or 32(1 + x² + y²) at radius 8
R = 8 * UNIT  # radius in grid units
TOLI = rat(TOL)
F_ = Fraction

# Two-dimensional cells cost a point evaluation and two jets (the 1-D model's midpoint cell is one of each).
MID2_COST = Fraction(5, 3)

# Half-width budgets: of q, β, α, χ (for K); per check of C̃, ∫qInt, D̃; of F̃, ϱ̃, S̃₁₁, τ̃, ε̃; of k̃₀, k̃_h, m̃_B, m̃_N,
# ∫G; of f̃₂.
BUDGET_BASE = Fraction(1, 200000)
BUDGET_COL1 = (Fraction(1, 5000),) * 3
BUDGET_ROW = (Fraction(1, 2000),) * 5
BUDGET_COL2 = (Fraction(1, 1000),) * 5
BUDGET_FIN = (Fraction(1, 200),)

CHECKS = {"lo": (F_(7, 5), F_(7, 5)), "hi": (F_(7, 4), F_(7, 4)), "J": (F_(1250, 979), F_(10000, 7829))}
K_LO, K_HI = F_(7829, 10000), F_(7832, 10000)
J_LO, J_HI = CHECKS["J"]
INSET = F_(1, 15000)


# ---- two-dimensional quadrature (strips of product cells) ----

def mid2_of(wx: int, wy: int, v: Ival, jx, jy) -> Ival:
    """hx·hy·V ± (hx³hy·sup|Jx2| + hx hy³·sup|Jy2|)/12 on a cell of widths wx·2^-G, wy·2^-G."""
    e = dy.cdiv(mag(jx.d2) * wx ** 3 * wy + mag(jy.d2) * wx * wy ** 3, 12 << (4 * G))
    return Ival(((v.lo * wx * wy) >> (2 * G)) - e, dy.ce(2 * G, v.hi * wx * wy) + e)


def flat2_of(wx: int, wy: int, i: Ival) -> Ival:
    return Ival((i.lo * wx * wy) >> (2 * G), dy.ce(2 * G, i.hi * wx * wy))


def mid_pt(a: int, b: int) -> Ival:
    m = (a + b) << (dy.P - G - 1)
    return Ival(m, m)


def cell_ival(a: int, b: int) -> Ival:
    return Ival(grid_pt(a), grid_pt(b))


class Cell2(NamedTuple):
    """Enclosures of the cell integrals by each rule (None if refused), and per output the quadrature half-widths of
    the midpoint rule's x- and y-terms and of the flat rule (beyond the width of the centre value)."""
    mid: Optional[list]
    flat: Optional[list]
    ex: Optional[list]
    ey: Optional[list]
    ef: Optional[list]


def eval_cell2(px, py, box, a: int, b: int, c: int, d: int) -> Cell2:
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


class Strip(NamedTuple):
    a: int
    b: int
    chunks: list  # `Chunk`s over y ∈ [−8, 8] (start, pts in y grid units, signed)


class Channel2(NamedTuple):
    name: str
    progs: tuple  # (x-jet program, y-jet program)
    box: list
    strips: list
    total: list


def refine2(px, py, box, budgets) -> dict:
    """Strips {(a, b): [(c, d, flat)]} of [0, 8] × [−8, 8]: per round, the cells of largest error for the output
    furthest over budget, until their error covers its excess, split in the direction of their larger midpoint term
    (an x split halves the whole strip); then cells move to the flat rule while the budgets allow."""
    limits = [float(bg) * (1 << dy.P) / 2 for bg in budgets]
    n = len(limits)
    info: dict = {}
    strips = {(k * UNIT, (k + 1) * UNIT): [(c * UNIT, (c + 1) * UNIT) for c in range(-8, 8)] for k in range(8)}

    def rule(cl: Cell2):
        mid_e = None if cl.ex is None else [x + y for x, y in zip(cl.ex, cl.ey)]
        if mid_e is None and cl.ef is None:
            return None, [float("inf")] * n
        if mid_e is None or (cl.ef is not None and max(f / lim for f, lim in zip(cl.ef, limits))
                             <= max(e / lim for e, lim in zip(mid_e, limits))):
            return True, cl.ef
        return False, mid_e

    while True:
        keys = [(a, b, c, d) for (a, b), ys in strips.items() for c, d in ys]
        for k in keys:
            if k not in info:
                info[k] = eval_cell2(px, py, box, *k)
        errs = {k: rule(info[k])[1] for k in keys}
        totals = [sum(errs[k][i] for k in keys) for i in range(n)]
        worst = max(range(n), key=lambda i: totals[i] / limits[i])
        if totals[worst] <= limits[worst]:
            break
        excess, picked = totals[worst] - limits[worst], 0.0
        split_x, split_y = set(), set()
        for k in sorted(keys, key=lambda k: -errs[k][worst]):
            if picked >= excess * 4 / 3:
                break
            picked += errs[k][worst]
            cl, (a, b, c, d) = info[k], k
            if cl.ex is not None and cl.ex[worst] > cl.ey[worst] or cl.ex is None and b - a >= d - c:
                split_x.add((a, b))
            else:
                split_y.add(k)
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
    keys = [(a, b, c, d) for (a, b), ys in strips.items() for c, d in ys]
    flats = {k: rule(info[k])[0] for k in keys}
    mid_e = {k: [x + y for x, y in zip(info[k].ex, info[k].ey)] for k in keys if info[k].ex is not None}
    swaps = sorted((max((f - e) / lim for f, e, lim in zip(info[k].ef, mid_e[k], limits)), k) for k in keys
                   if not flats[k] and info[k].ef is not None)
    for _, k in swaps:
        new = [t - e + f for t, e, f in zip(totals, mid_e[k], info[k].ef)]
        if all(t <= lim for t, lim in zip(new, limits)):
            totals, flats[k] = new, True
    return {s: [(c, d, flats[(*s, c, d)]) for c, d in sorted(ys)] for s, ys in sorted(strips.items())}, info


def cell2_cost(p, flat: bool) -> Fraction:
    return len(p[0]) * (FLAT_COST if flat else MID2_COST)


def channel2(name: str, progs: tuple[str, str], box: list, budgets) -> Channel2:
    px, py = PROGRAMS[progs[0]], PROGRAMS[progs[1]]
    parts, info = refine2(px, py, box, budgets)
    strips = []
    for (a, b), ys in parts.items():
        def bound(_p, _box, flat, c, d, a=a, b=b):
            cl = info[(a, b, c, d)]
            return cl.flat if flat else cl.mid
        cells = [(c, d, flat) for c, d, flat in ys]
        chunks = chunks_of(f"{name} strip [{a}, {b}]", px, box, cells, lambda flat: cell2_cost(px, flat), bound)
        if chunks[0].start != -R or chunks[-1].pts[-1] != R:
            raise RuntimeError("strip does not cover [−8, 8]")
        strips.append(Strip(a, b, chunks))
    total = [dy.ZERO] * len(px[1])
    for st in strips:
        total = add_all(sum_claims(len(px[1]), st.chunks), total)
    return Channel2(name, progs, box, strips, [Ival(2 * t.lo - TAIL2, 2 * t.hi + TAIL2) for t in total])


def cells2(ch: Channel2) -> int:
    return sum(len(c.pts) for st in ch.strips for c in st.chunks)


def cost2(ch: Channel2) -> Fraction:
    px = PROGRAMS[ch.progs[0]]
    return sum(cell2_cost(px, c.flat) * len(c.pts) + THEOREM_COST for st in ch.strips for c in st.chunks)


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
    chans: list  # 1-D channels
    chans2: list  # 2-D channels


def run_check(name: str, bs: Base, lo: Fraction, hi: Fraction) -> Check:
    """All moments of TwoStep at s ∈ [lo, hi], in order, and the check's gates."""
    s = dy.of_rat(lo, hi)
    lg = ledger(bs.q)
    m = dict(s=s)
    col1 = channel(f"{name}_col1", "innerProg", [bs.beta, s], "", BUDGET_COL1)
    m["C"], m["Q"], m["D"] = values(lg, *col1.total)
    m["v0"] = sigma(lg, m["C"], m["Q"])
    m["J"] = dy.mul(s, dy.add(m["C"], m["D"]))
    row_box = [s, bs.q, m["C"], m["D"], m["v0"]]
    row = channel(f"{name}_row", "rowProg", row_box, "", BUDGET_ROW, TAIL2)
    m.update(first_row_vals(lg, bs, s, m["C"], m["D"], row.total))
    m["omega"] = dy.sub(m["S11"], dy.mul(dy.sq(m["rho"]), dy.inv(bs.beta)))
    m["kappa1"] = dy.mul(m["epsE"], dy.inv(dy.sqrt(m["v0"])))
    m["kappa0"] = dy.mul(dy.sub(m["tau"], dy.mul(m["C"], m["kappa1"])), lg.iq)
    m["disp2"] = dy.mul(s, dy.sub(dy.ONE, m["F"]))
    col_box = [s, bs.beta, m["kappa0"], m["kappa1"], m["rho"], m["omega"], m["disp2"]]
    col2 = channel2(f"{name}_col2", ("colXProg", "colYProg"), col_box, BUDGET_COL2)
    m.update(second_col_vals(lg, bs, m, col2.total))
    m["kperp"] = dy.sub(m["kh"], dy.mul(dy.mul(m["C"], lg.iq), m["k0"]))
    m["v2"] = dy.sub(dy.sub(m["Q2"], dy.mul(dy.sq(m["k0"]), lg.iq)), dy.mul(dy.sq(m["kperp"]), dy.inv(m["v0"])))
    so = dy.sqrt(m["omega"])
    m["ell0"] = dy.sub(dy.add(dy.mul(m["mB"], dy.inv(bs.beta)), dy.mul(s, m["k0"])),
                       dy.mul(dy.mul(m["rho"], m["mN"]), dy.inv(dy.mul(bs.beta, so))))
    m["ell1"] = dy.add(dy.mul(m["mN"], dy.inv(so)), dy.mul(m["disp2"], m["kh"]))
    fin_box = [s, bs.q, m["C"], m["D"], m["v0"], m["k0"], m["kperp"], m["ell0"], m["ell1"], m["disp2"], m["v2"]]
    fin = channel2(f"{name}_fin", ("finXProg", "finYProg"), fin_box, BUDGET_FIN)
    m["f2"] = widen(fin.total[0], f2_err(m))
    return Check(name, s, m, gates(name, bs, m), [col1, row], [col2, fin])


def le_one(i: Ival) -> bool:
    return dy.mag(i) <= dy.ONE.hi


def gates(name: str, bs: Base, m: dict) -> dict:
    """The pivots, the integrands' parameter regions and the output gate of one check."""
    env = dy.add(dy.add(dy.mul(abs_hull(m["kperp"]), dy.inv(dy.sqrt(m["v0"]))), abs_hull(m["ell0"])),
                 abs_hull(m["ell1"]))
    out = {"lo": lambda f: dy.hi_lt(f, F_(1)), "hi": lambda f: dy.lo_gt(f, F_(1)),
           "J": lambda f: dy.hi_lt(f, F_(49, 50))}[name]
    return {"v0 > 0": dy.pos(m["v0"]), "omega > 1/8": dy.lo_gt(m["omega"], F_(1, 8)),
            "omega <= 1": le_one(m["omega"]), "F < 1": dy.hi_lt(m["F"], F_(1)), "|alpha| <= 1": le_one(m["disp2"]),
            "v2 > 0": dy.pos(m["v2"]), "|k_perp|/sqrt(v0) + |l0| + |l1| < 8": dy.hi_lt(env, F_(8)),
            "beta > 0": dy.pos(bs.beta) and le_one(bs.beta), "s <= 5": dy.hi_lt(m["s"], F_(5)),
            "f2": out(m["f2"])}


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
        log("  cells", {c.name: sum(len(x.pts) for x in c.chunks) for c in ch.chans},
            {c.name: cells2(c) for c in ch.chans2})
        log("  gates", {k: "OK" if v else "FAIL" for k, v in ch.gates.items()})
        ok &= all(ch.gates.values())
    c1 = sum(cost(c) for c in bs.chans + [c for ch in checks for c in ch.chans])
    c2 = sum(cost2(c) for ch in checks for c in ch.chans2)
    n1 = sum(len(x.pts) for c in bs.chans + [c for ch in checks for c in ch.chans] for x in c.chunks)
    n2 = sum(cells2(c) for ch in checks for c in ch.chans2)
    log("1-D cells", n1, "cost", float(c1), "| 2-D cells", n2, "cost", float(c2), "| gates", "OK" if ok else "FAIL")
    return bs, checks, ok


def main():
    _, _, ok = build(print)
    if not ok:
        sys.exit("a gate fails")


if __name__ == "__main__":
    main()
