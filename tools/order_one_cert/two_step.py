"""Generator of the two-step certificate: f₂(7/5) < 1 < f₂(7/4), sup_J f₂ < 49/50 on J = [1250/979, 10000/7829],
7829/10⁴ < K < 7832/10⁴ with 1/K at least 1/15000 inside J, and the pivots v₀, ω > 0, F < 1 (p5e §4–§6).

Every moment of formal/.../Instance/TwoStep.lean is the Gaussian expectation of an erf-mixture integrand
(`program.TWO_STEP_DEFS`) whose parameters are the raw moments upstream, widened by their replacement allowance, and
boxed: a channel integrates its program over [0, 8] (1-D) or [0, 8] × [−8, 8] (2-D, a split tree) at the whole
parameter box, doubled by symmetry, by the fourth-order rules of `quad4`.
`python -m tools.order_one_cert.two_step` prints every enclosure, gate and the modelled kernel time.
"""
import sys
from fractions import Fraction
from typing import NamedTuple

from . import dyadic as dy
from . import quad4 as q4
from .dyadic import Ival, rat
from .generate import abs_hull, fl, gauss, ledger, sigma, values, widen
from .program import ALL_PROGRAMS, PROGRAMS, eval_ival, hoist

TAIL2 = 1 << (dy.P - 32)  # the tail at radius 8 of an envelope 32(1 + x²) or 32(1 + x² + y²)
# The mixture's tolerances |tanh − φ̃| ≤ TOL0, |d − d̃| ≤ TOL1 (`TwoStep.approx_two_step`, P5e (36)–(37)), from
# node checks |tanh − φ̃| < NODE_TOL[0], |d − d̃| < NODE_TOL[1] at j/NODE_GRID on [0, 6] and the interpolation slacks
# 41/(160 N²), 9/(16 N²) of `Window.approx_within`.
TOL0, TOL1 = Fraction(1, 4800), Fraction(1, 2850)
T0, T1 = rat(TOL0), rat(TOL1)
NODE_GRID = 128
NODE_TOL = (Fraction(1, 5200), Fraction(1, 3180))
NODES = 6 * NODE_GRID + 1
F_ = Fraction

BUDGET_BASE = Fraction(1, 200000)  # quadrature half-width of q, β, α, χ (for K)


class Budgets(NamedTuple):
    """Quadrature half-width budgets per output of one check (untrusted: the gates decide): of C̃, ∫qInt, D̃ (col1), of
    F̃, ϱ̃, S̃₁₁, τ̃, ε̃ (row), of k̃₀, k̃_h, m̃_B, m̃_N, ∫G (col2) and of f̃₂ (fin)."""
    col1: Fraction
    row: Fraction
    col2: Fraction
    fin: Fraction


# The cheapest modelled kernel time with every gate passing and the f₂ margin at least 1/500 (`search`).
BUDGETS = {"lo": Budgets(F_(1, 10000), F_(1, 2000), F_(1, 400), F_(1, 125)),
           "hi": Budgets(F_(1, 10000), F_(1, 500), F_(1, 200), F_(4, 125)),
           "J": Budgets(F_(1, 5000), F_(1, 1000), F_(1, 200), F_(2, 125))}

CHECKS = {"lo": (F_(7, 5), F_(7, 5)), "hi": (F_(7, 4), F_(7, 4)), "J": (F_(1250, 979), F_(10000, 7829))}
K_LO, K_HI = F_(7829, 10000), F_(7832, 10000)
J_LO, J_HI = CHECKS["J"]
INSET = F_(1, 15000)

def node_ok(j: int, tol: tuple = NODE_TOL) -> bool:
    """`nodeOkAt NODE_GRID tol₀ tol₁ j`: both node differences at j/N strictly within their tolerances."""
    out = eval_ival(PROGRAMS["nodeProg"], [], rat(Fraction(j, NODE_GRID)))
    return out is not None and all(dy.lo_gt(i, -e) and dy.hi_lt(i, e) for i, e in zip(out, tol))


def node_slack_ok() -> bool:
    """The side conditions of `approx_within`: the slacks within the tolerances, and the tails within them."""
    n2 = NODE_GRID ** 2
    return (NODE_TOL[0] + Fraction(41, 160 * n2) <= TOL0 and NODE_TOL[1] + Fraction(9, 16 * n2) <= TOL1
            and Fraction(1, 18000) <= TOL0 and Fraction(1, 3000) <= TOL1)


# ---- channels ----

class Chan(NamedTuple):
    """A channel: the integral of a program over [0, 8] (`part`: chunks) or [0, 8] × [−8, 8] (`part`: a split tree)
    at `box`, and the Gaussian expectations of its outputs."""
    name: str
    prog: str
    box: list
    part: object
    total: list


def plane(prog: str, nbox: int) -> bool:
    """A program on a box of nbox parameters integrates over the plane iff it reads the parameter after them (y)."""
    return ("param", nbox) in ALL_PROGRAMS[prog][0]


def split_of(ch: Chan) -> tuple:
    """The (prelude, main) programs of a channel."""
    return hoist(ALL_PROGRAMS[ch.prog], len(ch.box))


def chan(name: str, prog: str, box: list, budgets) -> Chan:
    sp = hoist(ALL_PROGRAMS[prog], len(box))
    if plane(prog, len(box)):
        part = q4.part2(name, sp, box, budgets)
        tot = q4.tree_sum(part)
    else:
        part = q4.part1(name, sp, box, budgets)
        tot = q4.part1_sum(len(sp[1][1]), part)
    return Chan(name, prog, box, part, [gauss(t, TAIL2) for t in tot])


def cells(ch: Chan) -> int:
    return len(q4.leaves_of(ch.part)) if plane(ch.prog, len(ch.box)) else q4.part1_cells(ch.part)


def cost(ch: Chan) -> Fraction:
    """The modelled kernel time (s) of a channel."""
    main = split_of(ch)[1]
    return q4.part2_cost(main, ch.part) if plane(ch.prog, len(ch.box)) else q4.part1_cost(main, ch.part)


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
    """F, ϱ, S₁₁, τ, ε from the totals of F̃, ϱ̃, S̃₁₁, τ̃, ε̃ and the ledger (`row_ledger`): δ₁|J| + δ₀s√q,
    δ₁√β·n, δ₁(2 + δ₁)n², δ₁√q·n, δ₁·n with n² = E a₁² = 1 + s²χ."""
    n2 = dy.add(dy.ONE, dy.mul(dy.sq(s), bs.chi))
    n = dy.sqrt(n2)
    f_err = dy.add(dy.mul(T1, abs_hull(dy.mul(s, dy.add(c, d)))), dy.mul(T0, dy.mul(s, lg.sq)))
    return dict(F=widen(tot[0], f_err), rho=widen(tot[1], dy.mul(T1, dy.mul(dy.sqrt(bs.beta), n))),
                S11=widen(tot[2], dy.mul(dy.mul(T1, dy.add(rat(F_(2)), T1)), n2)),
                tau=widen(tot[3], dy.mul(dy.mul(T1, lg.sq), n)), epsE=widen(tot[4], dy.mul(T1, n)), n=n)


def second_col_vals(lg, bs: Base, m: dict, tot: list[Ival]) -> dict:
    """k₀, k_h, m_B, m_N, Q₂ from the totals of k̃₀, k̃_h, m̃_B, m̃_N, ∫G (`column_ledger`): δ₀√q, δ₀√Q, δ₀√β,
    δ₁|α|√ω(1 − Q), δ₁."""
    mn_err = dy.mul(dy.mul(T1, abs_hull(m["disp2"])), dy.mul(dy.sqrt(m["omega"]), dy.sub(dy.ONE, m["Q"])))
    return dict(k0=widen(tot[0], dy.mul(T0, lg.sq)), kh=widen(tot[1], dy.mul(T0, dy.sqrt(m["Q"]))),
                mB=widen(tot[2], dy.mul(T0, dy.sqrt(bs.beta))), mN=widen(tot[3], mn_err),
                Q2=widen(dy.sub(dy.ONE, tot[4]), T1))


def f2_err(m: dict) -> Ival:
    """The output ledger (`final_ledger`): δ₀(n + |α|) + δ₁(|k⊥|/(2√v₀) + |ℓ₀| + |ℓ₁|)."""
    kp = dy.mul(abs_hull(m["kperp"]), dy.inv(dy.mul_nat(dy.sqrt(m["v0"]), 2)))
    return dy.add(dy.mul(T0, dy.add(m["n"], abs_hull(m["disp2"]))),
                  dy.mul(T1, dy.add(dy.add(kp, abs_hull(m["ell0"])), abs_hull(m["ell1"]))))


class Check(NamedTuple):
    name: str
    s: Ival
    m: dict
    gates: dict
    chans: list  # col1, row, col2, fin


def run_check(name: str, bs: Base, lo: Fraction, hi: Fraction, bg: Budgets) -> Check:
    """All moments of TwoStep at s ∈ [lo, hi], in order, and the check's gates."""
    s = dy.of_rat(lo, hi)
    lg = ledger(bs.q, TOL0, TOL1)
    m = dict(s=s)
    col1 = chan(f"{name}_col1", "innerProg", [bs.beta, s], [bg.col1] * 3)
    m["C"], m["Q"], m["D"] = values(lg, *col1.total)
    m["v0"] = sigma(lg, m["C"], m["Q"])
    m["J"] = dy.mul(s, dy.add(m["C"], m["D"]))
    row = chan(f"{name}_row", "rowProg", [s, bs.q, m["C"], m["Q"], m["D"]], [bg.row] * 5)
    m.update(first_row_vals(lg, bs, s, m["C"], m["D"], row.total))
    m["omega"] = dy.sub(m["S11"], dy.mul(dy.sq(m["rho"]), dy.inv(bs.beta)))
    # dy.inv on a zero-containing interval is guarded by the v0, omega and beta gates (a failed gate fails the run).
    m["kappa1"] = dy.mul(m["epsE"], dy.inv(dy.sqrt(m["v0"])))
    m["kappa0"] = dy.mul(dy.sub(m["tau"], dy.mul(m["C"], m["kappa1"])), lg.iq)
    m["disp2"] = dy.mul(s, dy.sub(dy.ONE, m["F"]))
    first = [s, bs.q, bs.beta, m["C"], m["Q"], m["D"], m["F"], m["rho"], m["S11"]]
    col2 = chan(f"{name}_col2", "colProg", first + [m["tau"], m["epsE"]], [bg.col2] * 5)
    m.update(second_col_vals(lg, bs, m, col2.total))
    m["kperp"] = dy.sub(m["kh"], dy.mul(dy.mul(m["C"], lg.iq), m["k0"]))
    m["v2"] = dy.sub(dy.sub(m["Q2"], dy.mul(dy.sq(m["k0"]), lg.iq)), dy.mul(dy.sq(m["kperp"]), dy.inv(m["v0"])))
    so = dy.sqrt(m["omega"])
    m["ell0"] = dy.sub(dy.add(dy.mul(m["mB"], dy.inv(bs.beta)), dy.mul(s, m["k0"])),
                       dy.mul(dy.mul(m["rho"], m["mN"]), dy.inv(dy.mul(bs.beta, so))))
    m["ell1"] = dy.add(dy.mul(m["mN"], dy.inv(so)), dy.mul(m["disp2"], m["kh"]))
    fin = chan(f"{name}_fin", "finProg", first + [m["k0"], m["kh"], m["Q2"], m["mB"], m["mN"]], [bg.fin])
    m["f2"] = widen(fin.total[0], f2_err(m))
    return Check(name, s, m, gates(name, bs, m), [col1, row, col2, fin])


def le_one(i: Ival) -> bool:
    return dy.mag(i) <= dy.ONE.hi


MARGIN = F_(1, 500)  # the output gates' margin the budgets keep (untrusted: the gates decide)


def margin(name: str, f2: Ival) -> Fraction:
    """The distance of the f₂ enclosure from its gate's bound."""
    lo, hi = (F_(x, 1 << dy.P) for x in (f2.lo, f2.hi))
    return {"lo": 1 - hi, "hi": lo - 1, "J": F_(49, 50) - hi}[name]


def gates(name: str, bs: Base, m: dict) -> dict:
    """The pivots, the envelopes' parameter conditions, the inverses the formulas take (where `dy.inv` is sound)
    and the output gate of one check (`checkGates`, `outGates` in Check/Gates.lean)."""
    env = dy.add(dy.add(dy.mul(abs_hull(m["kperp"]), dy.inv(dy.sqrt(m["v0"]))), abs_hull(m["ell0"])),
                 abs_hull(m["ell1"]))
    out = {"lo": lambda f: dy.hi_lt(f, F_(1)), "hi": lambda f: dy.lo_gt(f, F_(1)),
           "J": lambda f: dy.hi_lt(f, F_(49, 50))}[name]
    so, sv = dy.sqrt(m["omega"]), dy.sqrt(m["v0"])
    invs = [bs.q, bs.beta, sv, so, dy.mul(bs.beta, so), dy.mul_nat(sv, 2)]
    return {"v0 > 0": dy.pos(m["v0"]), "omega > 0": dy.pos(m["omega"]), "omega <= 1": le_one(m["omega"]),
            "F < 1": dy.hi_lt(m["F"], F_(1)), "|alpha| <= 1": le_one(m["disp2"]),
            "|k_perp|/sqrt(v0) + |l0| + |l1| < 8": dy.hi_lt(env, F_(8)),
            "0 < beta <= 1": dy.pos(bs.beta) and le_one(bs.beta),
            "0 < s <= 7/4": dy.pos(m["s"]) and m["s"].hi <= dy.rat(F_(7, 4)).hi,
            "inverses ok": all(dy.inv_ok(i) for i in invs), "f2": out(m["f2"])}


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
        log("  cells", {c.name: cells(c) for c in ch.chans})
        log("  gates", {k: "OK" if v else "FAIL" for k, v in ch.gates.items()}, "| f2 margin",
            float(margin(ch.name, ch.m["f2"])))
        ok &= all(ch.gates.values())
    cs = {c.name: float(cost(c)) for c in bs.chans + [c for ch in checks for c in ch.chans]}
    log("modelled kernel s", {k: round(v) for k, v in cs.items()}, "| total h", round(sum(cs.values()) / 3600, 2))
    log("gates", "OK" if ok else "FAIL")
    return bs, checks, ok


def check_cost(ch: Check) -> Fraction:
    return sum(cost(c) for c in ch.chans)


def search(log, rounds: int = 8):
    """Per check, the budgets of least modelled time with every gate passing and the f₂ margin at least MARGIN: from
    BUDGETS, repeatedly the cheapest passing move of one budget by a factor 2 or 4 either way."""
    bs = base()
    for name, (lo, hi) in CHECKS.items():
        def run(bg):
            try:
                ch = run_check(name, bs, lo, hi, bg)
            except (ValueError, RuntimeError):
                return None
            ok = all(ch.gates.values()) and margin(name, ch.m["f2"]) >= MARGIN
            return (check_cost(ch), margin(name, ch.m["f2"])) if ok else None
        best, res = BUDGETS[name], run(BUDGETS[name])
        if res is None:
            raise SystemExit(f"{name}: the shipped budgets fail")
        for _ in range(rounds):
            moves = [best._replace(**{f: getattr(best, f) * k}) for f in Budgets._fields for k in (4, 2, F_(1, 2))]
            tried = [(r, bg) for bg in moves for r in [run(bg)] if r is not None and r[0] < res[0]]
            if not tried:
                break
            res, best = min(tried, key=lambda t: t[0][0])
            log(name, [str(x) for x in best], f"{float(res[0]):.0f} s, margin {float(res[1]):.4f}")
        log(name, "best", [str(x) for x in best], f"{float(res[0]):.0f} s")


def main():
    if "--search" in sys.argv:
        search(print)
        return
    _, _, ok = build(print)
    if not ok:
        sys.exit("a gate fails")


if __name__ == "__main__":
    main()
