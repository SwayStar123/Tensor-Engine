"""Generator of the order-one window certificate (formal/.../Window/Cert/*.lean).

Mirrors bit for bit the checks of `Window/Check/Quad.lean` (midpoint cells, chunks, channels) and
`Window/Check/Gates.lean` (slab and endpoint gates). It refines dyadic partitions of [0, 8] adaptively per channel,
evaluates every gate, and writes the Lean data with one `decide +kernel` theorem per chunk.

    python -m tools.order_one_cert.generate            # write the Lean files
    python -m tools.order_one_cert.generate --check    # verify the committed files are what it emits

`tests/test_order_one_cert.py` runs the same check (`stale`).
"""
import argparse
import heapq
import sys
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple, Optional

from . import dyadic as dy
from .dyadic import Ival, lean_ival, lean_rat, mag, rat
from .program import PROGRAMS, eval_ival, eval_jet

G = 20  # grid exponent: cell endpoints are n·2^-G
UNIT = 1 << G
TAIL = 1 << (dy.P - 40)
TOL = Fraction(1, 1024)
CERT = Path(__file__).resolve().parents[2] / "formal/TensorEngine/Proofs/LearningRateTransfer/Instance/Window/Cert"
MODULE = "TensorEngine.Proofs.LearningRateTransfer.Instance.Window"

CHUNK_CELLS = 48  # most cells per chunk (one `decide +kernel` theorem each)

# Quadrature half-width budgets per channel kind (p4b §4.2, as a guide; the gates decide).
BUDGET = {"q": Fraction(1, 20000), "beta": Fraction(1, 20000), "c": Fraction(1, 1500), "q0": Fraction(1, 1000),
          "d": Fraction(1, 1500), "c1": Fraction(1, 4000), "q1": Fraction(1, 2000), "d1": Fraction(1, 4000),
          "f": Fraction(1, 1000), "ce": Fraction(1, 5000), "qe": Fraction(1, 3000), "de": Fraction(1, 5000)}


def _slabs(*pts):
    return [(Fraction(a), Fraction(b)) for a, b in zip(pts, pts[1:])]


# p4b's half-unit slabs fail the gates below 5/2 (interval dependency over s); these widths pass.
SLABS_LO = _slabs(1, Fraction(11, 8), Fraction(7, 4), Fraction(17, 8), Fraction(5, 2), Fraction(11, 4), 3)
SLABS_HI = _slabs(3, Fraction(7, 2), 4, Fraction(9, 2), 5)


# ---- Quad.lean ----

def grid_pt(n: int) -> int:
    return n << (dy.P - G)


def cell_bound(prog, box, a: int, b: int) -> Optional[Ival]:
    """`cellBound`: h·f(m) ± (h³/24)·2·sup|J2| for the cell [a, b]·2^-G."""
    if not a < b:
        return None
    m = (a + b) << (dy.P - G - 1)
    v = eval_ival(prog, box, Ival(m, m))
    if v is None:
        return None
    jet = eval_jet(prog, box, Ival(grid_pt(a), grid_pt(b)))
    if jet is None:
        return None
    w = b - a
    e = dy.cdiv(mag(jet.d2) * (w * w * w), 12 << (3 * G))
    return Ival(((v.lo * w) >> G) - e, dy.ce(G, v.hi * w) + e)


def chunk_sum(prog, box, start: int, pts: list[int]) -> Ival:
    """`chunkSum`, the sum of the cell bounds over start, pts (raises on a refused cell)."""
    total, a = dy.ZERO, start
    for b in pts:
        c = cell_bound(prog, box, a, b)
        if c is None:
            raise ValueError(f"cell [{a}, {b}]·2^-{G} refused (an inv or sqrt argument not bounded away from 0)")
        total, a = dy.add(c, total), b
    return total


def gauss(i: Ival) -> Ival:
    """`gaussIval`: 2·I ± 2^-40."""
    return Ival(2 * i.lo - TAIL, 2 * i.hi + TAIL)


class Chunk(NamedTuple):
    start: int
    pts: list
    claim: Ival


class Channel(NamedTuple):
    name: str  # Lean identifier
    prog: str
    box: list
    box_lean: str  # the box as it appears in the `Ok` obligation
    chunks: list
    total: Ival


def refine(prog, box, budget: Fraction) -> list[int]:
    """Bisects the cell of largest midpoint error until 2·Σ errors ≤ budget; returns the breakpoints after 0.

    A cell's error is mag(J2)·w³ / (12·2^(3G)) in units of 2^-P; refused cells (no jet) come first and count as
    unbounded."""
    def entry(a, b):
        jet = eval_jet(prog, box, Ival(grid_pt(a), grid_pt(b)))
        return (0, 0, a, b) if jet is None else (1, -mag(jet.d2) * (b - a) ** 3, a, b)

    heap = [entry(k * UNIT, (k + 1) * UNIT) for k in range(8)]
    heapq.heapify(heap)
    total = -sum(e[1] for e in heap)
    refused = sum(e[0] == 0 for e in heap)
    limit = budget * (1 << dy.P) * (12 << (3 * G)) / 2
    while refused or total > limit:
        kind, err, a, b = heapq.heappop(heap)
        refused -= kind == 0
        total += err
        if b - a < 2:
            raise RuntimeError(f"cell [{a}, {b}] cannot be split further")
        m = (a + b) // 2
        for e in (entry(a, m), entry(m, b)):
            heapq.heappush(heap, e)
            refused += e[0] == 0
            total -= e[1]
    return sorted(e[3] for e in heap)


def channel(name: str, prog: str, box: list, box_lean: str, budget: Fraction) -> Channel:
    p = PROGRAMS[prog]
    pts = refine(p, box, budget)
    n = -(-len(pts) // CHUNK_CELLS)
    chunks, start = [], 0
    for k in range(n):
        part = pts[k * len(pts) // n:(k + 1) * len(pts) // n]
        try:
            claim = chunk_sum(p, box, start, part)
        except ValueError as err:
            raise ValueError(f"channel {name} ({prog}): {err}") from None
        chunks.append(Chunk(start, part, claim))
        start = part[-1]
    total = dy.ZERO
    for c in chunks:
        total = dy.add(c.claim, total)
    return Channel(name, prog, box, box_lean, chunks, gauss(total))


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


def ledger(iq: Ival) -> Ledger:
    sq = dy.sqrt(iq)
    return Ledger(dy.mul(rat(TOL), sq), rat(TOL), dy.mul(rat(TOL), dy.sub(dy.ONE, iq)), dy.inv(iq), sq)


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


def endpoint_f(iq: Ival, s: Fraction, tot: list[Ival], f: Ival) -> Ival:
    """F(s) from the Fout total and the outer ledger (19) (`endpointF`)."""
    lg = ledger(iq)
    c, _, d = values(lg, *tot)
    j = dy.mul(rat(s), dy.add(c, d))
    return widen(f, dy.mul(rat(TOL), dy.add(abs_hull(j), dy.mul(rat(s), lg.sq))))


# ---- driver and Lean output ----

class Slab(NamedTuple):
    name: str
    a: Fraction
    b: Fraction
    s0: Fraction
    channels: list  # c0 q0 d0 c1 q1 d1


class Endpoint(NamedTuple):
    name: str
    s: Fraction
    channels: list  # c q d
    box: list
    f: Channel


def fl(i: Ival) -> str:
    return f"[{i.lo / (1 << dy.P):.6f}, {i.hi / (1 << dy.P):.6f}]"


def cells(ch: Channel) -> int:
    return sum(len(c.pts) for c in ch.chunks)


def covers(x: Fraction, y: Fraction, slabs: list[Slab]) -> bool:
    """`slabsCover`."""
    if not slabs:
        return False
    sl = slabs[0]
    return sl.a == x and (sl.b == y or covers(sl.b, y, slabs[1:]))


def build(log):
    q = channel("qCh", "qProg", [], "[]", BUDGET["q"])
    log("q", fl(q.total), cells(q))
    beta = channel("betaCh", "betaProg", [q.total], "[qCh.total]", BUDGET["beta"])
    log("beta", fl(beta.total), cells(beta))
    iq, ib = q.total, beta.total

    def point(name, s, keys):
        box = [ib, rat(s)]
        return [channel(f"{name}_{k}", prog, box, f"(pointBox betaCh.total {lean_rat(s)})", BUDGET[key])
                for k, key, prog in zip(("c", "q", "d"), keys, ("cIntProg", "qIntProg", "dIntProg"))]

    groups, ok = [], True
    for tag, strong, bounds in (("lo", False, SLABS_LO), ("hi", True, SLABS_HI)):
        group = []
        for k, (a, b) in enumerate(bounds):
            name, s0 = f"{tag}{k}", (a + b) / 2
            box = [ib, dy.of_rat(a, b)]
            box_lean = f"[betaCh.total, Ival.ofRat {lean_rat(a)} {lean_rat(b)}]"
            der = [channel(f"{name}_{k1}", prog, box, box_lean, BUDGET[key])
                   for k1, key, prog in (("c1", "c1", "cInt'Prog"), ("q1", "q1", "qInt'Prog"),
                                         ("d1", "d1", "dInt'Prog"))]
            chans = point(name, s0, ("c", "q0", "d")) + der
            good, g = slab_gate(iq, a, b, s0, [ch.total for ch in chans], strong)
            ok &= good
            log("slab", a, b, "OK" if good else "FAIL", {k1: fl(v) for k1, v in g.items()}, [cells(ch) for ch in chans])
            group.append(Slab(name, a, b, s0, chans))
        ok &= covers(*((1, 3) if tag == "lo" else (3, 5)), group)
        groups.append(group)
    ends = []
    for s, gate in ((Fraction(3), lambda f: dy.lo_gt(f, Fraction(9, 10)) and dy.hi_lt(f, Fraction(19, 20))),
                    (Fraction(5), lambda f: dy.lo_gt(f, Fraction(27, 25)))):
        name = f"end{s}"
        chans = point(name, s, ("ce", "qe", "de"))
        tot = [ch.total for ch in chans]
        box = endpoint_box(iq, s, tot)
        f = channel(f"{name}_f", "outerProg", box, f"{name}_box", BUDGET["f"])
        fv = endpoint_f(iq, s, tot, f.total)
        ok &= dy.inv_ok(iq) and gate(fv)
        log("F", s, fl(fv), [cells(ch) for ch in chans + [f]])
        ends.append(Endpoint(name, s, chans, box, f))
    total = cells(q) + cells(beta) + sum(cells(ch) for g in groups for sl in g for ch in sl.channels)
    total += sum(cells(ch) for e in ends for ch in e.channels + [e.f])
    log("total cells", total, "gates", "OK" if ok else "FAIL")
    if not ok:
        raise SystemExit("a gate fails: refine the budgets or split the failing slab")
    return q, beta, groups, ends


HEADER = """import {imports}

/-! Generated by `tools/order_one_cert/generate.py` (do not edit): {what}. -/

namespace TensorEngine.LearningRateTransfer.Instance.Window.Check.Data

open TensorEngine.LearningRateTransfer.Instance.Window.Check

"""
FOOTER = "\nend TensorEngine.LearningRateTransfer.Instance.Window.Check.Data\n"


def forall_cons(proofs: list[str], indent: str = "    ") -> str:
    """A proof of ∀ x ∈ [a₀, …], P x from proofs of P aᵢ."""
    return "".join(f"List.forall_mem_cons.2 ⟨{pr},\n{indent}" for pr in proofs) + "nofun" + "⟩" * len(proofs)


def forall_cases(proofs: list[str]) -> str:
    """The same as tactics: unfolding `cert` keeps `List.forall_mem_cons` from a slow higher-order unification."""
    return ("  · intro sl h\n    simp only [cert, List.mem_cons, List.not_mem_nil, or_false] at h\n"
            f"    rcases h with {' | '.join(['rfl'] * len(proofs))}\n    exacts [{', '.join(proofs)}]\n")


WIDTH = 120


def lean_pts(pts: list[int]) -> str:
    """`  pts := [...]`, wrapped at WIDTH."""
    lines, cur = [], "  pts := ["
    for k, n in enumerate(pts):
        piece = str(n) + ("]" if k == len(pts) - 1 else ",")
        if len(cur) + len(piece) + 1 > WIDTH:
            lines.append(cur)
            cur = "    " + piece
        else:
            cur += ("" if cur.endswith("[") else " ") + piece
    return "\n".join(lines + [cur])


def lean_theorem(name: str, stmt: str, proof: str) -> str:
    """`theorem name : stmt := proof`, broken after `:=` and then after the colon when over WIDTH."""
    one = f"theorem {name} : {stmt} := {proof}"
    if len(one) <= WIDTH and "\n" not in proof:
        return one + "\n"
    head = f"theorem {name} : {stmt} :="
    if len(head) > WIDTH:
        head = f"theorem {name} :\n    {stmt} :="
    return f"{head}\n  {proof}\n"


def lean_channel(ch: Channel) -> str:
    out = []
    for k, c in enumerate(ch.chunks):
        n = f"{ch.name}_{k}"
        out.append(f"def {n} : Chunk where\n  start := {c.start}\n{lean_pts(c.pts)}\n  claim := {lean_ival(c.claim)}\n")
        out.append(lean_theorem(f"{n}_ok", f"{n}.check {ch.box_lean} {ch.prog} = true", "by decide +kernel"))
    chunks = ", ".join(f"{ch.name}_{k}" for k in range(len(ch.chunks)))
    out.append(f"def {ch.name} : Channel := ⟨[{chunks}], {lean_ival(ch.total)}⟩\n")
    names = [f"{ch.name}_{k}_ok" for k in range(len(ch.chunks))]
    out.append(lean_theorem(f"{ch.name}_ok", f"{ch.name}.Ok {ch.box_lean} {ch.prog}",
                            f"⟨by decide +kernel, {forall_cons(names)}⟩"))
    return "\n".join(out)


def module(name: str) -> str:
    return f"{MODULE}.Cert.{name}"


def files(q, beta, groups, ends) -> dict[str, str]:
    quad = f"{MODULE}.Check.Quad"
    out = {"Base": HEADER.format(imports=quad, what="the channels of q and β") + lean_channel(q) + "\n"
           + lean_channel(beta) + FOOTER}
    for group in groups:
        for sl in group:
            body = "\n".join(lean_channel(ch) for ch in sl.channels)
            fields = ", ".join(ch.name for ch in sl.channels)
            bounds = ", ".join(lean_rat(x) for x in (sl.a, sl.b, sl.s0))
            body += (f"\ndef {sl.name} : Slab := ⟨{bounds}, {fields}⟩\n"
                     f"\ntheorem {sl.name}_ok : {sl.name}.Ok betaCh.total :=\n  ⟨"
                     + ", ".join(ch.name + "_ok" for ch in sl.channels) + "⟩\n")
            what = f"the slab [{sl.a}, {sl.b}]"
            out[sl.name.capitalize()] = HEADER.format(imports=module("Base"), what=what) + body + FOOTER
    for e in ends:
        box = "\n".join(f"  {'[' if k == 0 else ' '}{lean_ival(i)}{']' if k == 4 else ','}"
                        for k, i in enumerate(e.box))
        body = "\n".join(lean_channel(ch) for ch in e.channels)
        body += f"\ndef {e.name}_box : List Ival :=\n{box}\n\n" + lean_channel(e.f)
        fields = ", ".join(ch.name for ch in e.channels)
        body += (f"\ndef {e.name} : Endpoint := ⟨{lean_rat(e.s)}, {fields}, {e.name}_box, {e.f.name}⟩\n"
                 f"\ntheorem {e.name}_ok : {e.name}.Ok betaCh.total :=\n  ⟨"
                 + ", ".join(ch.name + "_ok" for ch in e.channels + [e.f]) + "⟩\n")
        out[e.name.capitalize()] = HEADER.format(imports=module("Base"), what=f"the endpoint s = {e.s}") + body + FOOTER
    parts = [k for k in out if k != "Base"]
    lo, hi = ([sl.name for sl in g] for g in groups)
    body = (f"/-- The order-one window certificate. -/\ndef cert : Cert := ⟨qCh, betaCh, [{', '.join(lo)}], "
            f"[{', '.join(hi)}], end3, end5⟩\n\ntheorem cert_ok : cert.Ok := by\n"
            f"  refine ⟨qCh_ok, betaCh_ok, ?_, ?_, end3_ok, end5_ok⟩\n"
            + forall_cases([n + "_ok" for n in lo]) + forall_cases([n + "_ok" for n in hi]))
    imports = "\nimport ".join(module(k) for k in parts)
    out["All"] = HEADER.format(imports=imports, what="the certificate") + body + FOOTER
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
    args = ap.parse_args()
    out = files(*build(log=lambda *a: print(*a, file=sys.stderr)))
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
