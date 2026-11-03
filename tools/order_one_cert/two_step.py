"""Generator of the two-step certificate: f₂(7/5) < 1 < f₂(7/4), sup_J f₂ < 49/50 on J = [1250/979, 10000/7829],
7829/10⁴ < K < 7832/10⁴ with 1/K at least 1/15000 inside J, and the pivots v₀, ω > 0, F < 1 (p5e §4–§6).

Every moment of formal/.../Instance/TwoStep.lean is the Gaussian expectation of an erf-mixture integrand
(`program.TWO_STEP_DEFS`) whose parameters are the raw moments upstream, widened by their replacement allowance. A
channel with wide parameters is a mean-value form: the integral at the box centre plus, per wide parameter, its offset
times the integral over the box of the derivative program (`program.sens_prog`). 1-D integrals run over [0, 8], 2-D
ones over [0, 8] × [−8, 8] in split trees, doubled by symmetry, by the fourth-order rules of `quad4`.
`python -m tools.order_one_cert.two_step` prints every enclosure, gate and the modelled kernel time.
"""
import sys
from fractions import Fraction
from typing import NamedTuple

from . import dyadic as dy
from . import quad4 as q4
from .dyadic import Ival, rat
from .generate import TAIL, TOL, abs_hull, add_all, fl, gauss, ledger, outer_f, sigma, values, widen
from .program import ALL_PROGRAMS, hoist, sens_prog

TAIL2 = 1 << (dy.P - 32)  # the tail at radius 8 of an envelope 32(1 + x²) or 32(1 + x² + y²)
TOLI = rat(TOL)
F_ = Fraction
CENTRE = dy.P - 32  # box centres are multiples of 2^-32

BUDGET_BASE = Fraction(1, 200000)  # quadrature half-width of q, β, α, χ (for K)


class Budgets(NamedTuple):
    """Quadrature half-width budgets of one check (untrusted: the gates decide): of C̃, ∫qInt, D̃ (col1), of F̃, ϱ̃,
    S̃₁₁, τ̃, ε̃ (row), of k̃₀, k̃_h, m̃_B, m̃_N, ∫G (col2) and of f̃₂ (fin); sens_* bound per output the derivative
    terms' quadrature half-width Σ_i |δ_i|·width(S_ik)/2."""
    col1: Fraction
    row: Fraction
    sens_row: Fraction
    col2: Fraction
    sens_col2: Fraction
    fin: Fraction
    sens_fin: Fraction


# The cheapest modelled kernel time with the output gate's margin at least 1/500, by a coordinate search in factors 2.
BUDGETS = {"lo": Budgets(*(Fraction(1, d) for d in (5000, 8000, 4000, 800, 500, 125, 250))),
           "hi": Budgets(*(Fraction(1, d) for d in (5000, 4000, 1000, 400, 250, 62, 62))),
           "J": Budgets(*(Fraction(1, d) for d in (5000, 64000, 4000, 800, 500, 62, 62)))}

CHECKS = {"lo": (F_(7, 5), F_(7, 5)), "hi": (F_(7, 4), F_(7, 4)), "J": (F_(1250, 979), F_(10000, 7829))}
K_LO, K_HI = F_(7829, 10000), F_(7832, 10000)
J_LO, J_HI = CHECKS["J"]
INSET = F_(1, 15000)

# Parameter layouts (program.TWO_STEP_DEFS) and the wide ones (the rest are boxed in the centre channel).
ROW_WIDE = [2, 3, 4]  # C, Q, D of (s, q, C, Q, D)
COL_WIDE = [6, 7, 8, 9, 10]  # F, ϱ, S₁₁, τ, ε of (s, q, β, C, Q, D, F, ϱ, S₁₁, τ, ε) (C, Q cost little boxed)
FIN_WIDE = list(range(3, 14))  # C … m_N of (s, q, β, C, Q, D, F, ϱ, S₁₁, k₀, k_h, Q₂, m_B, m_N)


def centre(i: Ival) -> Ival:
    """The midpoint of i rounded down to a multiple of 2^-32 (inside i)."""
    m = (((i.lo + i.hi) // 2) >> CENTRE) << CENTRE
    if not i.lo <= m <= i.hi:
        raise ValueError("box entry narrower than the centre grid")
    return Ival(m, m)


def centre_box(box: list, wide: list) -> list:
    return [centre(b) if k in wide else b for k, b in enumerate(box)]


def offsets(box: list, cbox: list, wide: list) -> list[Ival]:
    return [dy.sub(box[i], cbox[i]) for i in wide]


# ---- channels ----

class Chan(NamedTuple):
    """A plain 1-D channel: the chunks of a program's integral over [0, 8] at `box` and its Gaussian expectations."""
    name: str
    prog: str
    box: list
    chunks: list
    total: list


def chan(name: str, prog: str, box: list, budgets) -> Chan:
    p = ALL_PROGRAMS[prog]
    chunks = q4.part1(f"{name} ({prog})", hoist(p, len(box)), box, budgets)
    return Chan(name, prog, box, chunks, [gauss(t, TAIL) for t in q4.part1_sum(len(p[1]), chunks)])


class MV(NamedTuple):
    """A mean-value channel over [0, 8] (chunks) or [0, 8] × [−8, 8] (a split tree): the integrals P_k at the centre
    box `cbox`, the integrals S_ik of the derivative program (outputs ∂_i out_k) over the full `box`, and the Gaussian
    expectations gauss(P_k + Σ_i δ_i S_ik), δ_i = box_i − cbox_i."""
    name: str
    prog: str
    wide: list
    cbox: list
    box: list
    centre: object
    deriv: object
    total: list


def plane(prog: str, nbox: int) -> bool:
    """A program on a box of nbox parameters integrates over the plane iff it reads the parameter after them (y)."""
    return ("param", nbox) in ALL_PROGRAMS[prog][0]


def splits_of(ch) -> tuple:
    """The (prelude, main) programs of a channel's parts: (centre, derivative) for a mean-value channel."""
    p = ALL_PROGRAMS[ch.prog]
    if isinstance(ch, Chan):
        return (hoist(p, len(ch.box)),)
    return hoist(p, len(ch.box)), hoist(sens_prog(p, ch.wide), len(ch.box))


def combine(pt: list[Ival], sens: list[Ival], deltas: list[Ival], tail: int) -> list[Ival]:
    """gauss(P_k + Σ_i δ_i S_ik): the telescoped mean-value form on the half domain, doubled, with the tail at the
    true parameters."""
    n = len(pt)
    total = list(pt)
    for j, dl in enumerate(deltas):
        total = add_all([dy.mul(dl, t) for t in sens[j * n:(j + 1) * n]], total)
    return [gauss(t, tail) for t in total]


def deriv_weights(deltas: list[Ival], n: int) -> list[list[float]]:
    """Per output k the weights |δ_i| of S_ik: its derivative terms' quadrature half-width is Σ_i |δ_i|·w(S_ik)/2."""
    return [[dy.mag(deltas[j]) / (1 << dy.P) if i == k else 0.0 for j in range(len(deltas)) for i in range(n)]
            for k in range(n)]


def mv(name: str, prog: str, box: list, wide: list, budgets, sens) -> MV:
    """The mean-value channel of a 1-D or a plane program."""
    p = ALL_PROGRAMS[prog]
    n = len(p[1])
    cbox = centre_box(box, wide)
    deltas = offsets(box, cbox, wide)
    ch = MV(name, prog, wide, cbox, box, None, None, None)
    sc, sd = splits_of(ch)
    dw = deriv_weights(deltas, n)
    if not plane(prog, len(box)):
        cen, der = q4.part1(name, sc, cbox, budgets), q4.part1(f"{name} (d)", sd, box, [sens] * n, dw)
        pt, st = q4.part1_sum(n, cen), q4.part1_sum(n * len(wide), der)
    else:
        cen, der = q4.part2(name, sc, cbox, budgets), q4.part2(f"{name} (d)", sd, box, [sens] * n, dw)
        pt, st = q4.tree_sum(cen), q4.tree_sum(der)
    return ch._replace(centre=cen, deriv=der, total=combine(pt, st, deltas, TAIL2))


def parts(ch) -> list:
    """(kind, main program, part) of each part of a channel."""
    sp = splits_of(ch)
    if isinstance(ch, Chan):
        return [("1", sp[0][1], ch.chunks)]
    kind = "2" if plane(ch.prog, len(ch.box)) else "1"
    return [(kind, sp[0][1], ch.centre), (kind, sp[1][1], ch.deriv)]


def cells(ch) -> list[int]:
    return [q4.part1_cells(pt) if k == "1" else len(q4.leaves_of(pt)) for k, _, pt in parts(ch)]


def cost(ch) -> Fraction:
    """The modelled kernel time (s) of a channel."""
    return sum(q4.part1_cost(m, pt) if k == "1" else q4.part2_cost(m, pt) for k, m, pt in parts(ch))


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
    qc = chan("q2Ch", "qProg", [], [BUDGET_BASE])
    q = qc.total[0]
    bc = chan("beta2Ch", "betaProg", [q], [BUDGET_BASE])
    ac = chan("alphaCh", "betaProg", [dy.ONE], [BUDGET_BASE])
    cc = chan("chiCh", "chiProg", [q], [BUDGET_BASE])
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


def run_check(name: str, bs: Base, lo: Fraction, hi: Fraction, bg: Budgets) -> Check:
    """All moments of TwoStep at s ∈ [lo, hi], in order, and the check's gates."""
    s = dy.of_rat(lo, hi)
    lg = ledger(bs.q)
    m = dict(s=s)
    col1 = chan(f"{name}_col1", "innerProg", [bs.beta, s], [bg.col1] * 3)
    m["C"], m["Q"], m["D"] = values(lg, *col1.total)
    m["v0"] = sigma(lg, m["C"], m["Q"])
    m["J"] = dy.mul(s, dy.add(m["C"], m["D"]))
    row = mv(f"{name}_row", "rowProg", [s, bs.q, m["C"], m["Q"], m["D"]], ROW_WIDE, [bg.row] * 5, bg.sens_row)
    m.update(first_row_vals(lg, bs, s, m["C"], m["D"], row.total))
    m["omega"] = dy.sub(m["S11"], dy.mul(dy.sq(m["rho"]), dy.inv(bs.beta)))
    # dy.inv on a zero-containing interval is guarded by the v0, omega and beta gates (a failed gate fails the run).
    m["kappa1"] = dy.mul(m["epsE"], dy.inv(dy.sqrt(m["v0"])))
    m["kappa0"] = dy.mul(dy.sub(m["tau"], dy.mul(m["C"], m["kappa1"])), lg.iq)
    m["disp2"] = dy.mul(s, dy.sub(dy.ONE, m["F"]))
    first = [s, bs.q, bs.beta, m["C"], m["Q"], m["D"], m["F"], m["rho"], m["S11"]]
    col2 = mv(f"{name}_col2", "colProg", first + [m["tau"], m["epsE"]], COL_WIDE, [bg.col2] * 5, bg.sens_col2)
    m.update(second_col_vals(lg, bs, m, col2.total))
    m["kperp"] = dy.sub(m["kh"], dy.mul(dy.mul(m["C"], lg.iq), m["k0"]))
    m["v2"] = dy.sub(dy.sub(m["Q2"], dy.mul(dy.sq(m["k0"]), lg.iq)), dy.mul(dy.sq(m["kperp"]), dy.inv(m["v0"])))
    so = dy.sqrt(m["omega"])
    m["ell0"] = dy.sub(dy.add(dy.mul(m["mB"], dy.inv(bs.beta)), dy.mul(s, m["k0"])),
                       dy.mul(dy.mul(m["rho"], m["mN"]), dy.inv(dy.mul(bs.beta, so))))
    m["ell1"] = dy.add(dy.mul(m["mN"], dy.inv(so)), dy.mul(m["disp2"], m["kh"]))
    fin = mv(f"{name}_fin", "finProg", first + [m["k0"], m["kh"], m["Q2"], m["mB"], m["mN"]], FIN_WIDE, [bg.fin],
             bg.sens_fin)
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


# Every moment of a check; kappa0, kappa1 and v2 are displayed and compared with the oracle only.
ORDER = ["C", "Q", "D", "v0", "J", "F", "rho", "S11", "tau", "epsE", "omega", "kappa1", "kappa0", "disp2", "k0", "kh",
         "Q2", "mB", "mN", "kperp", "v2", "ell0", "ell1", "f2"]


def build(log):
    bs = base()
    for k in ("q", "beta", "alpha", "chi", "K"):
        log(k, fl(getattr(bs, k)))
    kg = k_gates(bs.K)
    log("K gates", kg)
    checks = [run_check(name, bs, lo, hi, BUDGETS[name]) for name, (lo, hi) in CHECKS.items()]
    ok = all(kg.values())
    for ch in checks:
        log(f"check {ch.name} s = {fl(ch.s)}")
        for k in ORDER:
            log(f"  {k}", fl(ch.m[k]))
        log("  cells", {c.name: cells(c) for c in [ch.col1] + ch.mvs})
        log("  gates", {k: "OK" if v else "FAIL" for k, v in ch.gates.items()})
        ok &= all(ch.gates.values())
    cs = {c.name: float(cost(c)) for c in bs.chans + [c for ch in checks for c in [ch.col1] + ch.mvs]}
    log("modelled kernel s", {k: round(v) for k, v in cs.items()}, "| total h", round(sum(cs.values()) / 3600, 2))
    log("gates", "OK" if ok else "FAIL")
    return bs, checks, ok


def main():
    _, _, ok = build(print)
    if not ok:
        sys.exit("a gate fails")


if __name__ == "__main__":
    main()
