"""Generator of the order-one window certificate (formal/.../Window/Cert/*.lean).

Mirrors bit for bit the checks of `Window/Check/Quad.lean` (cells by the midpoint or the flat rule for all output
slots of a program at once, chunks, channels) and `Window/Check/Gates.lean` (slab and endpoint gates). Per channel it
refines one dyadic partition of [0, 8] adaptively, picks per cell the rule meeting the budgets at the lower cost,
evaluates every gate, and writes the Lean data with one `decide +kernel` theorem per chunk.

    python -m tools.order_one_cert.generate            # write the Lean files
    python -m tools.order_one_cert.generate --check    # verify the committed files are what it emits
    python -m tools.order_one_cert.generate --search   # print the loosest budget scales that pass the gates

`tests/test_order_one_cert.py` runs the same check (`stale`).
"""
import argparse
import sys
import textwrap
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple, Optional

from . import dyadic as dy
from .dyadic import Ival, lean_ival, lean_rat, mag, rat
from .program import ALL_PROGRAMS, WIDTH, eval_ival, eval_jet, outs_name, wrap

G = 20  # grid exponent: cell endpoints are n·2^-G
UNIT = 1 << G
TAIL = 1 << (dy.P - 40)
TOL = Fraction(1, 1024)
CERT = Path(__file__).resolve().parents[2] / "formal/TensorEngine/Proofs/LearningRateTransfer/Instance/Window/Cert"
MODULE = "TensorEngine.Proofs.LearningRateTransfer.Instance.Window"

# Kernel cost model (measured): a cell costs about its program's length (instructions) times 1 for the midpoint rule
# and FLAT_COST for the flat rule (one interval evaluation against a point evaluation and a jet); a `decide +kernel`
# theorem adds THEOREM_COST. One check slows down as it accumulates cells, so a chunk takes consecutive cells of one
# rule up to CHUNK_COST.
FLAT_COST = Fraction(1, 3)
THEOREM_COST = 13
CHUNK_COST = 120
# The node checks (12) at j = 0, …, NODES − 1, in blocks of NODE_BLOCK per kernel check.
NODES = 193
NODE_BLOCK = 16

# Quadrature half-width budgets (p4b §4.2 as a guide; the gates decide): of q and β, of the inner integrals
# (C̃, ∫ qInt, D̃) at a point and of their s-derivatives over a slab, and of F̃ at an endpoint.
BUDGET_Q = BUDGET_BETA = Fraction(1, 20000)
BUDGET_PT = (Fraction(1, 1500), Fraction(1, 1000), Fraction(1, 1500))
BUDGET_DER = (Fraction(1, 4000), Fraction(1, 2000), Fraction(1, 4000))
BUDGET_END = (Fraction(1, 5000), Fraction(1, 3000), Fraction(1, 5000))
BUDGET_F = Fraction(1, 1000)


class SlabSpec(NamedTuple):
    """A slab [a, b] and the scales of its point and slope budgets (`--search` finds the loosest passing ones)."""
    a: Fraction
    b: Fraction
    pt: Fraction = Fraction(1)
    der: Fraction = Fraction(1)


# SLABS_HI and SLABS_LO from 1 on are the cheapest layouts `--search` found over [3, 5] / [1, 3] (1/8 grid, widths up to
# 3/4; the lower slabs only need positivity, the upper ones carry the strong gates). The three slabs of [1/4, 1] are
# fixed by hand at their loosest scales; `--search` over [1/4, 3] was not rerun.
F = Fraction
SLABS_LO = [SlabSpec(F(1, 4), F(1, 2), F(2187, 160), F(6, 5)), SlabSpec(F(1, 2), F(3, 4), F(177147, 2560), F(81, 20)),
    SlabSpec(F(3, 4), F(1), F(177147, 2560), F(2187, 160)), SlabSpec(F(1), F(5, 4), F(177147, 2560), F(2187, 160)),
    SlabSpec(F(5, 4), F(13, 8), F(2187, 160), F(81, 20)), SlabSpec(F(13, 8), F(2), F(2187, 160), F(729, 80)),
    SlabSpec(F(2), F(9, 4), F(59049, 1280), F(243, 40)), SlabSpec(F(9, 4), F(21, 8), F(6561, 320), F(81, 20)),
    SlabSpec(F(21, 8), F(3), F(6561, 320), F(243, 40))]
SLABS_HI = [SlabSpec(F(3), F(27, 8), F(6561, 320), F(27, 10)), SlabSpec(F(27, 8), F(15, 4), F(6561, 320), F(81, 20)),
    SlabSpec(F(15, 4), F(33, 8), F(6561, 320), F(81, 20)), SlabSpec(F(33, 8), F(9, 2), F(6561, 320), F(243, 40)),
    SlabSpec(F(9, 2), F(5), F(243, 40), F(81, 20))]
END_SCALE = {F(3): F(81, 20), F(5): F(9, 5)}  # the endpoints' budget scales, likewise


# ---- Quad.lean ----

def grid_pt(n: int) -> int:
    return n << (dy.P - G)


def cell_ival(a: int, b: int) -> Ival:
    return Ival(grid_pt(a), grid_pt(b))


def mid_pt(a: int, b: int) -> Ival:
    m = (a + b) << (dy.P - G - 1)
    return Ival(m, m)


def mid_of(w: int, v: Ival, jet) -> Ival:
    """`midOf`: h·V ± (h³/24)·2·sup|J2| on a cell of width w·2^-G."""
    e = dy.cdiv(mag(jet.d2) * (w * w * w), 12 << (3 * G))
    return Ival(((v.lo * w) >> G) - e, dy.ce(G, v.hi * w) + e)


def flat_of(w: int, i: Ival) -> Ival:
    """`flatOf`: h·I on a cell of width w·2^-G."""
    return Ival((i.lo * w) >> G, dy.ce(G, i.hi * w))


def cell_bound(prog, box, flat: bool, a: int, b: int) -> Optional[list[Ival]]:
    """`cellBound`: the enclosures of the integrals of the output slots over the cell [a, b]·2^-G."""
    if not a < b:
        return None
    cell = cell_ival(a, b)
    if flat:
        ivs = eval_ival(prog, box, cell)
        return None if ivs is None else [flat_of(b - a, i) for i in ivs]
    vs = eval_ival(prog, box, mid_pt(a, b))
    if vs is None:
        return None
    jets = eval_jet(prog, box, cell)
    return None if jets is None else [mid_of(b - a, v, j) for v, j in zip(vs, jets)]


def add_all(xs: list[Ival], ys: list[Ival]) -> list[Ival]:
    return [dy.add(x, y) for x, y in zip(xs, ys)]


def chunk_sum(prog, box, flat: bool, start: int, pts: list[int]) -> list[Ival]:
    """`chunkSum`, the sums of the cell bounds over start, pts (raises on a refused cell)."""
    total, a = [dy.ZERO] * len(prog[1]), start
    for b in pts:
        c = cell_bound(prog, box, flat, a, b)
        if c is None:
            raise ValueError(f"cell [{a}, {b}]·2^-{G} refused (an inv or sqrt argument not bounded away from 0)")
        total, a = add_all(c, total), b
    return total


def gauss(i: Ival, tail: int = TAIL) -> Ival:
    """`gaussTail`: 2·I ± tail·2^-P (2^-40 by default)."""
    return Ival(2 * i.lo - tail, 2 * i.hi + tail)


class Chunk(NamedTuple):
    start: int
    pts: list
    flat: bool
    claim: list


class Channel(NamedTuple):
    name: str  # Lean identifier
    prog: str
    box: list
    box_lean: str  # the box as it appears in the `Ok` obligation
    chunks: list
    total: list


def cell_errors(prog, box, a: int, b: int) -> tuple:
    """Half-widths (units 2^-P) each rule adds per output on [a, b] beyond the midpoint value's own width (which the
    parameter box causes and no refinement removes); None for a refused rule."""
    w, cell = b - a, cell_ival(a, b)
    vs, jets, ivs = eval_ival(prog, box, mid_pt(a, b)), eval_jet(prog, box, cell), eval_ival(prog, box, cell)
    mid = None if vs is None or jets is None else [mag(j.d2) * w ** 3 / (12 << (3 * G)) for j in jets]
    flat = None if vs is None or ivs is None else [
        max(0, (i.hi - i.lo) - (v.hi - v.lo)) * w / (2 << G) for i, v in zip(ivs, vs)]
    return mid, flat


def refine(prog, box, budgets) -> list[tuple[int, int, bool]]:
    """Cells (a, b, flat) partitioning [0, 8]: bisects, for the output furthest over budget, its cell of largest
    error, until every output's total half-width 2·Σ errors is within its budget; then moves midpoint cells to the
    cheaper flat rule while the budgets allow."""
    limits = [float(bg) * (1 << dy.P) / 2 for bg in budgets]
    info = {}

    def rule(c):
        mid, flat = info[c]
        if mid is None and flat is None:
            return None, [float("inf")] * len(limits)
        if mid is None or (flat is not None and max(f / lim for f, lim in zip(flat, limits))
                           <= max(e / lim for e, lim in zip(mid, limits))):
            return True, flat
        return False, mid

    cells = [(0, 8 * UNIT)]
    while True:
        for c in cells:
            if c not in info:
                info[c] = cell_errors(prog, box, *c)
        errs = {c: rule(c)[1] for c in cells}
        totals = [sum(errs[c][i] for c in cells) for i in range(len(limits))]
        worst = max(range(len(limits)), key=lambda i: totals[i] / limits[i])
        if totals[worst] <= limits[worst]:
            break
        a, b = max(cells, key=lambda c: errs[c][worst])
        if b - a < 2:
            raise RuntimeError(f"cell [{a}, {b}] cannot be split further")
        cells.remove((a, b))
        cells += [(a, (a + b) // 2), ((a + b) // 2, b)]
    flats = {c: rule(c)[0] for c in cells}
    swaps = sorted((max((f - e) / lim for f, e, lim in zip(info[c][1], info[c][0], limits)), c) for c in cells
                   if not flats[c] and info[c][1] is not None)
    for _, c in swaps:
        new = [t - e + f for t, e, f in zip(totals, info[c][0], info[c][1])]
        if all(t <= lim for t, lim in zip(new, limits)):
            totals, flats[c] = new, True
    return [(a, b, flats[(a, b)]) for a, b in sorted(cells)]


def cell_cost(prog, flat: bool) -> Fraction:
    return len(prog[0]) * (FLAT_COST if flat else 1)


def chunks_of(name: str, p, box, cells, cost) -> list[Chunk]:
    """Runs of consecutive cells (a, b, flat) of one rule, each up to CHUNK_COST, with their claimed sums."""
    chunks, run = [], []
    for a, b, flat in cells + [(None, None, None)]:
        if run and (flat != run[0][2] or (len(run) + 1) * cost(flat) > CHUNK_COST):
            try:
                claim = chunk_sum(p, box, run[0][2], run[0][0], [c[1] for c in run])
            except ValueError as err:
                raise ValueError(f"channel {name}: {err}") from None
            chunks.append(Chunk(run[0][0], [c[1] for c in run], run[0][2], claim))
            run = []
        run.append((a, b, flat))
    return chunks


def sum_claims(n: int, chunks: list[Chunk]) -> list[Ival]:
    total = [dy.ZERO] * n
    for c in chunks:
        total = add_all(c.claim, total)
    return total


def channel(name: str, prog: str, box: list, box_lean: str, budgets, tail: int = TAIL) -> Channel:
    p = ALL_PROGRAMS[prog]
    chunks = chunks_of(f"{name} ({prog})", p, box, refine(p, box, budgets), lambda flat: cell_cost(p, flat))
    return Channel(name, prog, box, box_lean, chunks, [gauss(t, tail) for t in sum_claims(len(p[1]), chunks)])


# ---- Gates.lean ----

def widen(i: Ival, e: Ival) -> Ival:
    return Ival(i.lo - e.hi, i.hi + e.hi)


def abs_hull(i: Ival) -> Ival:
    return Ival(0, mag(i))


class Ledger(NamedTuple):
    """The ledger widths tol·√q, tol, tol·(1 − q), 1/q and √q (`Ledger` in Gates.lean)."""
    ec: Ival
    eq: Ival
    ed: Ival
    iq: Ival
    sq: Ival


def ledger(iq: Ival, tol0: Fraction = TOL, tol1: Fraction = TOL) -> Ledger:
    """At tolerances tol0 (tanh) and tol1 (d): tol0·√q, tol1, tol1·(1 − q) (`LedgerValueAt`)."""
    sq = dy.sqrt(iq)
    return Ledger(dy.mul(rat(tol0), sq), rat(tol1), dy.mul(rat(tol1), dy.sub(dy.ONE, iq)), dy.inv(iq), sq)


def values(lg: Ledger, c: Ival, q: Ival, d: Ival) -> tuple[Ival, Ival, Ival]:
    """True C, Q, D from the channel totals of C̃, ∫ qInt, D̃ (`valC`, `valQ`, `valD`)."""
    return widen(c, lg.ec), widen(dy.sub(dy.ONE, q), lg.eq), widen(d, lg.ed)


def sigma(lg: Ledger, c: Ival, q: Ival) -> Ival:
    return dy.sub(q, dy.mul(dy.sq(c), lg.iq))


def slab_gate(iq: Ival, a, b, s0, tot: list[Ival], strong: bool) -> tuple[bool, dict]:
    """`slabGate`: the gates on [a, b] from the totals of C̃, ∫qInt, D̃ at s0 and of C̃′, Q̃′, D̃′ on the slab."""
    lg = ledger(iq)
    c0, q0, d0 = values(lg, *tot[:3])
    ia = rat(1 / a)
    c1, q1, d1 = (widen(tot[3], dy.mul(lg.ec, ia)), widen(tot[4], dy.mul(lg.eq, ia)),
                  widen(tot[5], dy.mul(lg.ed, ia)))
    ds, s = dy.of_rat(a - s0, b - s0), dy.of_rat(a, b)
    c, q, d = dy.add(c0, dy.mul(ds, c1)), dy.add(q0, dy.mul(ds, q1)), dy.add(d0, dy.mul(ds, d1))
    e = sigma(lg, c, q)
    ep = dy.sub(q1, dy.mul(dy.mul_nat(dy.mul(c, c1), 2), lg.iq))
    j = dy.mul(s, dy.add(c, d))
    jp = dy.add(dy.add(c, d), dy.mul(s, dy.add(c1, d1)))
    n = dy.sub(dy.mul(jp, dy.add(dy.ONE, dy.mul_nat(e, 2))), dy.mul(j, ep))
    bb = dy.sub(dy.mul(c1, d), dy.mul(c, d1))
    ok = (dy.inv_ok(iq) and 0 < a <= s0 <= b <= 5 and dy.pos(c) and dy.hi_lt(c1, Fraction(0)) and dy.pos(ep)
          and dy.pos(bb) and dy.pos(n) and (not strong or (dy.lo_gt(n, Fraction(1, 32))
                                                           and dy.hi_lt(e, Fraction(3, 5))
                                                           and dy.hi_lt(j, Fraction(9, 4)))))
    return ok, dict(C=c, C1=c1, e=e, e1=ep, J=j, N=n, B=bb)


def endpoint_box(iq: Ival, s: Fraction, tot: list[Ival]) -> list[Ival]:
    """The outer parameters [s, q, C, D, e] at an endpoint (`outerParams`)."""
    lg = ledger(iq)
    c, q, d = values(lg, *tot)
    return [rat(s), iq, c, d, sigma(lg, c, q)]


def outer_f(lg: Ledger, s: Ival, c: Ival, d: Ival, f: Ival) -> Ival:
    """F from the F̃ total, widened by the outer ledger (19) tol·(|J| + s√q) (s > 0)."""
    j = dy.mul(s, dy.add(c, d))
    return widen(f, dy.mul(rat(TOL), dy.add(abs_hull(j), dy.mul(s, lg.sq))))


def endpoint_f(iq: Ival, s: Fraction, tot: list[Ival], f: Ival) -> Ival:
    """F(s) from the Fout total and the outer ledger (19) (`endpointF`)."""
    lg = ledger(iq)
    c, _, d = values(lg, *tot)
    return outer_f(lg, rat(s), c, d, f)


ENDPOINT_GATES = {Fraction(3): lambda f: dy.lo_gt(f, Fraction(9, 10)) and dy.hi_lt(f, Fraction(19, 20)),
                  Fraction(5): lambda f: dy.lo_gt(f, Fraction(27, 25))}


# ---- driver and Lean output ----

class Slab(NamedTuple):
    name: str
    a: Fraction
    b: Fraction
    s0: Fraction
    pt: Channel
    der: Channel


class Endpoint(NamedTuple):
    name: str
    s: Fraction
    pt: Channel
    box: list
    f: Channel


def fl(i: Ival) -> str:
    return f"[{i.lo / (1 << dy.P):.6f}, {i.hi / (1 << dy.P):.6f}]"


def cells(ch: Channel) -> int:
    return sum(len(c.pts) for c in ch.chunks)


def cost(ch: Channel) -> Fraction:
    """The modelled kernel cost of a channel."""
    return sum(cell_cost(ALL_PROGRAMS[ch.prog], c.flat) * len(c.pts) + THEOREM_COST for c in ch.chunks)


def covers(x: Fraction, y: Fraction, slabs: list[Slab]) -> bool:
    """`slabsCover`."""
    if not slabs:
        return False
    sl = slabs[0]
    return sl.a == x and (sl.b == y or covers(sl.b, y, slabs[1:]))


def scaled(budgets, k: Fraction):
    return [bg * k for bg in budgets]


def point_channel(name: str, ib: Ival, s: Fraction, budgets) -> Channel:
    return channel(name, "innerProg", [ib, rat(s)], f"(pointBox (betaCh.val 0) {lean_rat(s)})", budgets)


def make_slab(name: str, iq: Ival, ib: Ival, spec: SlabSpec, strong: bool) -> tuple[Slab, bool, dict]:
    a, b = spec.a, spec.b
    s0 = (a + b) / 2
    pt = point_channel(f"{name}_pt", ib, s0, scaled(BUDGET_PT, spec.pt))
    der = channel(f"{name}_der", "inner'Prog", [ib, dy.of_rat(a, b)],
                  f"[betaCh.val 0, Ival.ofRat {lean_rat(a)} {lean_rat(b)}]", scaled(BUDGET_DER, spec.der))
    ok, g = slab_gate(iq, a, b, s0, pt.total + der.total, strong)
    return Slab(name, a, b, s0, pt, der), ok, g


def make_endpoint(iq: Ival, ib: Ival, s: Fraction, scale: Fraction) -> tuple[Endpoint, bool, Ival]:
    name = f"end{s}"
    pt = point_channel(f"{name}_pt", ib, s, scaled(BUDGET_END, scale))
    box = endpoint_box(iq, s, pt.total)
    f = channel(f"{name}_f", "outerProg", box, f"{name}_box", [BUDGET_F * scale])
    fv = endpoint_f(iq, s, pt.total, f.total[0])
    return Endpoint(name, s, pt, box, f), dy.inv_ok(iq) and ENDPOINT_GATES[s](fv), fv


def base():
    q = channel("qCh", "qProg", [], "[]", [BUDGET_Q])
    beta = channel("betaCh", "betaProg", [q.total[0]], "[qCh.val 0]", [BUDGET_BETA])
    return q, beta


def build(log):
    q, beta = base()
    log("q", fl(q.total[0]), cells(q))
    log("beta", fl(beta.total[0]), cells(beta))
    iq, ib = q.total[0], beta.total[0]
    groups, ok = [], True
    for tag, strong, specs in (("lo", False, SLABS_LO), ("hi", True, SLABS_HI)):
        group = []
        for k, spec in enumerate(specs):
            sl, good, g = make_slab(f"{tag}{k}", iq, ib, spec, strong)
            ok &= good
            log("slab", sl.a, sl.b, "OK" if good else "FAIL", {k1: fl(v) for k1, v in g.items()},
                [cells(sl.pt), cells(sl.der)])
            group.append(sl)
        ok &= covers(*((F(1, 4), 3) if tag == "lo" else (3, 5)), group)
        groups.append(group)
    ends = []
    for s, scale in END_SCALE.items():
        ep, good, fv = make_endpoint(iq, ib, s, scale)
        ok &= good
        log("F", s, fl(fv), [cells(ep.pt), cells(ep.f)])
        ends.append(ep)
    chans = [q, beta] + [c for g in groups for sl in g for c in (sl.pt, sl.der)]
    chans += [c for e in ends for c in (e.pt, e.f)]
    log("total cells", sum(cells(c) for c in chans), "chunks", sum(len(c.chunks) for c in chans),
        "cost", float(sum(cost(c) for c in chans)), "gates", "OK" if ok else "FAIL")
    if not ok:
        raise SystemExit("a gate fails: refine the budgets or split the failing slab")
    return q, beta, groups, ends


def loosest(passes, fields: list[str], rounds: int = 1, step: Fraction = Fraction(3, 2),
            back: Fraction = Fraction(5, 4)):
    """Budget scales by coordinate ascent: from 1, `rounds` times each field in turn grows by `step` while `passes`;
    then all back off by `back` (a safety margin, kept only if it still passes). None if the unit scales fail."""
    k = dict.fromkeys(fields, Fraction(1))
    if not passes(k):
        return None
    for f in fields * rounds:
        while passes({**k, f: k[f] * step}):
            k[f] *= step
    safe = {f: v / back for f, v in k.items()}
    return safe if passes(safe) else k


def search(log, grid: Fraction = Fraction(1, 8), widths=range(2, 7)):
    """The cheapest slab layouts of [1/4, 3] and [3, 5] on `grid` (slab widths in grid units), each slab at its loosest
    passing budget scales, by dynamic programming over the modelled cost; and the endpoints' loosest scales."""
    q, beta = base()
    iq, ib = q.total[0], beta.total[0]
    for name, strong, lo, hi in (("SLABS_LO", False, F(1, 4), 3), ("SLABS_HI", True, 3, 5)):
        pts = [lo + k * grid for k in range(int((hi - lo) / grid) + 1)]
        best = {pts[0]: (Fraction(0), [])}
        for x in pts[1:]:
            for w in widths:
                y = x - w * grid
                if y not in best:
                    continue
                k = loosest(lambda k: make_slab("s", iq, ib, SlabSpec(y, x, **k), strong)[1], ["pt", "der"], rounds=2)
                if k is None:
                    continue
                sl = make_slab("s", iq, ib, SlabSpec(y, x, **k), strong)[0]
                c = best[y][0] + cost(sl.pt) + cost(sl.der)
                log(name, y, x, k, float(c))
                if x not in best or c < best[x][0]:
                    best[x] = (c, best[y][1] + [SlabSpec(y, x, **k)])
        print(f"{name} = {best[pts[-1]][1]}  # cost {float(best[pts[-1]][0])}")
    ends = {s: loosest(lambda k: make_endpoint(iq, ib, s, k["end"])[1], ["end"])["end"] for s in END_SCALE}
    print(f"END_SCALE = {ends}")


HEADER = """import {imports}

{doc}

namespace TensorEngine.LearningRateTransfer.Instance.Window.Check.Data

open TensorEngine.Core.Interval

open TensorEngine.LearningRateTransfer.Instance.Window.Check

"""
FOOTER = "\nend TensorEngine.LearningRateTransfer.Instance.Window.Check.Data\n"


def header(imports: str, what: str) -> str:
    doc = textwrap.fill(f"/-! Generated by `tools/order_one_cert/generate.py` (do not edit): {what}. -/", WIDTH)
    return HEADER.format(imports=imports, doc=doc)


def forall_cases(proofs: list[str]) -> str:
    """The same as tactics: unfolding `cert` keeps `List.forall_mem_cons` from a slow higher-order unification."""
    return ("  · intro sl h\n    simp only [cert, List.mem_cons, List.not_mem_nil, or_false] at h\n"
            f"    rcases h with {' | '.join(['rfl'] * len(proofs))}\n    exacts [{', '.join(proofs)}]\n")


def lean_theorem(name: str, stmt: str, proof: str) -> str:
    """`theorem name : stmt := proof`, over WIDTH broken after `:=` (a proof `by` stays on its line, for tactic lines
    to follow), and after the colon when the header still does not fit or the proof is `by`."""
    one = f"theorem {name} : {stmt} := {proof}"
    if len(one) <= WIDTH:
        return one + "\n"
    head = f"theorem {name} : {stmt} :="
    if proof == "by" or len(head) > WIDTH:
        head = f"theorem {name} :\n    {stmt} :="
    return f"{head} by\n" if proof == "by" else f"{head}\n  {proof}\n"


def lean_channel(ch: Channel) -> tuple[str, str]:
    """The Lean data of a channel (its chunks and totals) and its checks (one theorem per chunk, then `Ok`)."""
    data, checks = [], []
    outs = outs_name(ch.prog)
    for k, c in enumerate(ch.chunks):
        n = f"{ch.name}_{k}"
        data.append(f"def {n} : Chunk where\n  start := {c.start}\n{wrap('  pts := [', list(map(str, c.pts)), ']')}\n"
                    f"  flat := {str(c.flat).lower()}\n{wrap('  claim := [', list(map(lean_ival, c.claim)), ']')}\n")
        checks.append(lean_theorem(f"{n}_ok", f"{n}.check {ch.box_lean} {ch.prog} {outs} = true", "by decide +kernel"))
    chunks = [f"{ch.name}_{k}" for k in range(len(ch.chunks))]
    data.append(wrap(f"def {ch.name} : Channel := ⟨[", chunks, "],") + "\n"
                + wrap("  [", list(map(lean_ival, ch.total)), "]⟩") + "\n")
    names = [f"{ch.name}_{k}_ok" for k in range(len(ch.chunks))]
    oks = wrap("  exact ⟨", names + ["nofun"], "⟩")
    checks.append(lean_theorem(f"{ch.name}_ok", f"{ch.name}.Ok {ch.box_lean} {ch.prog} {outs}", "by")
                  + f"  refine ⟨by decide +kernel, ?_⟩\n  simp only [{ch.name}, List.forall_mem_cons]\n{oks}\n")
    return "\n".join(data), "\n".join(checks)


def lean_channels(*chs: Channel) -> str:
    """Data and checks of channels."""
    return "\n".join(part for ch in chs for part in lean_channel(ch))


def module(name: str) -> str:
    return f"{MODULE}.Cert.{name}"


def files(q, beta, groups, ends) -> dict[str, str]:
    quad, ints, fmt = (f"{MODULE}.Check.{m}" for m in ("Quad", "Integrands", "Format"))
    parts_imports = f"{module('Base')}\nimport {fmt}"
    # the data of q and β, which every other part uses, apart from their checks: the parts need not wait for these
    (qd, qc), (bd, bc) = lean_channel(q), lean_channel(beta)
    out = {"Base": header(quad, "the channels of q and β") + qd + "\n" + bd + FOOTER,
           "BaseOk": header(f"{module('Base')}\nimport {ints}", "the checks of the channels of q and β")
           + qc + "\n" + bc + FOOTER}
    for sl in (sl for group in groups for sl in group):
        bounds = ", ".join(lean_rat(x) for x in (sl.a, sl.b, sl.s0))
        body = lean_channels(sl.pt, sl.der) + (
            f"\ndef {sl.name} : Slab := ⟨{bounds}, {sl.pt.name}, {sl.der.name}⟩\n"
            f"\ntheorem {sl.name}_ok : {sl.name}.Ok (betaCh.val 0) := ⟨{sl.pt.name}_ok, {sl.der.name}_ok⟩\n")
        out[sl.name.capitalize()] = header(parts_imports, f"the slab [{sl.a}, {sl.b}]") + body + FOOTER
    for e in ends:
        box = "\n".join(f"  {'[' if k == 0 else ' '}{lean_ival(i)}{']' if k == 4 else ','}"
                        for k, i in enumerate(e.box))
        body = lean_channels(e.pt) + f"\ndef {e.name}_box : List Ival :=\n{box}\n\n" + lean_channels(e.f) + (
            f"\ndef {e.name} : Endpoint := ⟨{lean_rat(e.s)}, {e.pt.name}, {e.name}_box, {e.f.name}⟩\n"
            f"\ntheorem {e.name}_ok : {e.name}.Ok (betaCh.val 0) := ⟨{e.pt.name}_ok, {e.f.name}_ok⟩\n")
        out[e.name.capitalize()] = header(parts_imports, f"the endpoint s = {e.s}") + body + FOOTER
    blocks, nb = -(-NODES // NODE_BLOCK), NODE_BLOCK
    out["Nodes"] = header(fmt, "the node checks (12)") + (
        f"theorem nodes_ok (j : ℕ) (hj : j < {NODES}) : nodeOk j = true := by\n"
        f"  have h (i : ℕ) (hi : i < {blocks}) : (List.range' ({nb} * i) {nb}).all nodeOk = true := by\n"
        f"    interval_cases i <;> decide +kernel\n"
        f"  exact List.all_eq_true.mp (h (j / {nb}) (by omega)) j (List.mem_range'_1.mpr ⟨by omega, by omega⟩)\n"
    ) + FOOTER
    parts = [k for k in out if k not in ("Base", "Nodes")]  # `Gates` imports `Nodes` itself
    lo, hi = ([sl.name for sl in g] for g in groups)
    body = (f"/-- The order-one window certificate. -/\ndef cert : Cert := ⟨qCh, betaCh, [{', '.join(lo)}], "
            f"[{', '.join(hi)}], end3, end5⟩\n\ntheorem cert_ok : cert.Ok := by\n"
            f"  refine ⟨qCh_ok, betaCh_ok, ?_, ?_, end3_ok, end5_ok⟩\n"
            + forall_cases([n + "_ok" for n in lo]) + forall_cases([n + "_ok" for n in hi]))
    imports = "\nimport ".join(module(k) for k in parts)
    out["All"] = header(imports, "the certificate") + body + FOOTER
    return out


def stale(out: Optional[dict[str, str]] = None) -> list[str]:
    """Certificate files that differ from what this emits, are missing, or are not emitted."""
    out = files(*build(log=lambda *a: None)) if out is None else out
    differ = [k for k, text in out.items() if not (CERT / f"{k}.lean").exists()
              or (CERT / f"{k}.lean").read_text(encoding="utf-8") != text]
    return differ + sorted(p.stem for p in CERT.glob("*.lean") if p.stem not in out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="verify the committed files are what this emits")
    ap.add_argument("--dry", action="store_true", help="compute and report only")
    ap.add_argument("--search", action="store_true", help="print the loosest budget scales that pass the gates")
    args = ap.parse_args()
    log = lambda *a: print(*a, file=sys.stderr)  # noqa: E731
    if args.search:
        search(log)
        return
    out = files(*build(log))
    if args.dry:
        return
    if args.check:
        bad = stale(out)
        if bad:
            raise SystemExit(f"stale certificate files: {bad}")
        print("certificate files up to date")
        return
    CERT.mkdir(exist_ok=True)
    for path in CERT.glob("*.lean"):
        if path.stem not in out:
            path.unlink()
    for k, text in out.items():
        path = CERT / f"{k}.lean"
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
