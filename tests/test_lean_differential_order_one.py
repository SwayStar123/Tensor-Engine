"""Differential test: the order-one certificate checker's Lean computations (Core/{Dyadic,Elementary,Program}.lean,
Window/Check/Integrands.lean and Quad's cell enclosures `cellBound`, run by `#eval`) against their Python mirror
`tools/order_one_cert/{dyadic,program,generate}.py`, which generates the certificate. Bit-exact: every interval endpoint
is an integer and must agree exactly, refusals included. Chunk and channel sums are not compared: `decide +kernel` on
Window/Cert is their authority. One Lean elaboration runs every case (fixed seeds)."""
import random
import tempfile
from fractions import Fraction
from pathlib import Path

import pytest

from tests.lean_runner import failure, lake, lean_file, requires_lean
from tools.order_one_cert import dyadic as dy
from tools.order_one_cert import generate as gen
from tools.order_one_cert.dyadic import Ival
from tools.order_one_cert.program import PROGRAMS, eval_ival, eval_jet, outs_name, show

pytestmark = requires_lean

MODULE = "TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Check.Integrands"
HEADER = f"""import {MODULE}
open TensorEngine.LearningRateTransfer.Instance.Window.Check
open TensorEngine.Core.Interval TensorEngine.Core.Interval.Ival

def fmt (I : Ival) : String := s!"{{I.lo}} {{I.hi}}"

def showInstr : Instr → String
  | .rat q => s!"rat {{q.num}} {{q.den}}"
  | .pi => "pi"
  | .param i => s!"param {{i}}"
  | .var => "var"
  | .add i j => s!"add {{i}} {{j}}"
  | .sub i j => s!"sub {{i}} {{j}}"
  | .mul i j => s!"mul {{i}} {{j}}"
  | .neg i => s!"neg {{i}}"
  | .sq i => s!"sq {{i}}"
  | .inv i => s!"inv {{i}}"
  | .sqrt i => s!"sqrt {{i}}"
  | .exp i => s!"exp {{i}}"
  | .log1p i => s!"log1p {{i}}"
  | .tanh i => s!"tanh {{i}}"
  | .erf i => s!"erf {{i}}"
  | .sin i => s!"sin {{i}}"
  | .softplus i => s!"softplus {{i}}"
  | .abs i => s!"abs {{i}}"
  | .sign i => s!"sign {{i}}"

def fmtL (l : List Ival) : String := " ".intercalate (l.map fmt)

def showCase (p : List Instr) (ks : List ℕ) (box : List Ival) (X : Ival) : String :=
  let v := match (ivalOps box X).outs p ks with
    | some Is => fmtL Is
    | none => "none"
  let j := match (jetIOps box X).outs p ks with
    | some As => " ".intercalate (As.map fun A => s!"{{fmt A.v}} {{fmt A.d1}} {{fmt A.d2}}")
    | none => "none"
  v ++ " | " ++ j

def showCell (p : List Instr) (ks : List ℕ) (box : List Ival) (flat : Bool) (a b : ℕ) : String :=
  match cellBound box p ks flat a b with
  | some Is => fmtL Is
  | none => "none"
"""

# Parameter ranges per program (in units of 1), wide enough to hit refusals (sqrt/inv of intervals near 0).
RANGES = {"betaProg": [(-0.5, 1.0)], "outerProg": [(-5, 5), (-0.3, 1), (-1, 1), (0, 1), (0, 1)]}
INNER = [(0, 1), (-5, 5)]
BLOCK = 40


def rand_ival(rng: random.Random, a: float, b: float) -> Ival:
    """A random interval starting in [a, b]: a point, one ulp, or a width up to ~(b − a)·2^-2."""
    lo = rng.randint(int(a * (1 << dy.P)), int(b * (1 << dy.P)))
    width = rng.choice([0, 1, rng.randrange(1 << 20), int((b - a) * (1 << dy.P) * rng.random()) >> rng.randint(2, 30)])
    return Ival(lo, lo + width)


def typed(i: Ival) -> str:
    """An Ival literal with its type (dy.lean_ival is the bare anonymous constructor)."""
    return f"({dy.lean_ival(i)} : Ival)"


def dyadic_cases(n: int, seed: int) -> list[tuple[str, str]]:
    """(Lean String expression, Python's value) for every Dyadic/Elementary operation, n random rounds."""
    rng = random.Random(seed)
    out = [("fmt pi", f"{dy.PI.lo} {dy.PI.hi}"), ("fmt erfC", f"{dy.ERF_C.lo} {dy.ERF_C.hi}")]

    def iv(name: str, args: list[str], val: Ival) -> None:
        out.append((f"fmt ({name} {' '.join(args)})", f"{val.lo} {val.hi}"))

    def bl(name: str, args: list[str], val: bool) -> None:
        out.append((f"toString ({name} {' '.join(args)})", str(val).lower()))

    for _ in range(n):
        scale = rng.choice([1e-6, 0.5, 3.0, 40.0, 1e6])
        i, j = rand_ival(rng, -scale, scale), rand_ival(rng, -scale, scale)
        li, lj = typed(i), typed(j)
        k = rng.randrange(1, 1000)
        for name, f in (("add", dy.add), ("sub", dy.sub), ("mul", dy.mul)):
            iv(name, [li, lj], f(i, j))
        for name, f in (("neg", dy.neg), ("sq", dy.sq), ("inv", dy.inv), ("sqrt", dy.sqrt)):
            iv(name, [li], f(i))
        iv("mulNat", [li, str(k)], dy.mul_nat(i, k))
        iv("divNat", [li, str(k)], dy.div_nat(i, k))
        bl("invOk", [li], dy.inv_ok(i))
        bl("pos", [li], dy.pos(i))
        bl("subset", [li, lj], dy.subset(i, j))
        a = Fraction(rng.randrange(-10 ** 6, 10 ** 6), rng.randrange(1, 10 ** 6))
        b = a + Fraction(rng.randrange(0, 10 ** 6), rng.randrange(1, 10 ** 6))
        iv("ofRat", [dy.lean_rat(a), dy.lean_rat(b)], dy.of_rat(a, b))
        bl("hiLt", [li, dy.lean_rat(a)], dy.hi_lt(i, a))
        bl("loGt", [li, dy.lean_rat(a)], dy.lo_gt(i, a))
        for name, f, scales in (("exp", dy.exp, [0.01, 1.0, 20.0, 80.0]), ("tanh", dy.tanh, [0.01, 1.0, 4.0, 12.0]),
                                ("erf", dy.erf, [0.01, 1.0, 2.9, 3.1, 6.0, 12.0])):
            s = rng.choice(scales)
            x = rand_ival(rng, -s, s)
            iv(name, [typed(x)], f(x))
    return out


def rand_box(rng: random.Random, name: str, prog) -> list[Ival]:
    nparams = max((ins[1] + 1 for ins in prog[0] if ins[0] == "param"), default=0)
    return [rand_ival(rng, a, b) for a, b in RANGES.get(name, INNER[:nparams])]


def fmt_list(xs) -> str:
    return "none" if xs is None else " ".join(f"{i.lo} {i.hi}" for i in xs)


def program_cases(n: int, seed: int) -> list[tuple[str, str]]:
    """Each program's instruction list and output slots, and its interval and interval-jet evaluation on n random
    (box, X) each."""
    rng = random.Random(seed)
    out = [(f'String.intercalate "; " ({name}.map showInstr)', "; ".join(map(show, prog[0])))
           for name, prog in PROGRAMS.items()]
    out += [(f"toString {outs_name(name)}", str(prog[1])) for name, prog in PROGRAMS.items()]
    for name, prog in PROGRAMS.items():
        for _ in range(n):
            box, x = rand_box(rng, name, prog), rand_ival(rng, -8, 8)
            v, j = eval_ival(prog, box, x), eval_jet(prog, box, x)
            want = fmt_list(v) + " | " + ("none" if j is None else " ".join(fmt_list(a) for a in j))
            out.append((f"showCase {name} {outs_name(name)} [{', '.join(map(typed, box))}] {typed(x)}", want))
    return out


def cell_cases(n: int, seed: int) -> list[tuple[str, str]]:
    """Each program's cell enclosures (`cellBound`) by both rules on n random dyadic cells of [0, 8] and boxes."""
    rng = random.Random(seed)
    out = []
    for name, prog in PROGRAMS.items():
        for _ in range(n):
            box, width = rand_box(rng, name, prog), gen.UNIT >> rng.randint(0, 8)
            a = rng.randrange(8 * gen.UNIT // width) * width
            for flat in (False, True):
                want = fmt_list(gen.cell_bound(prog, box, flat, a, a + width))
                out.append((f"showCell {name} {outs_name(name)} [{', '.join(map(typed, box))}] {str(flat).lower()} "
                            f"{a} {a + width}", want))
    return out


def lean_lines(cases: list[tuple[str, str]]) -> list[str]:
    build = lake("build", MODULE)
    assert build.returncode == 0, failure(build)
    # one `#eval do` per BLOCK cases: a single long `do` block exceeds the elaborator's recursion depth
    blocks = ["#eval do\n" + "".join(f"  IO.println ({e})\n" for e, _ in cases[k:k + BLOCK])
              for k in range(0, len(cases), BLOCK)]
    src = HEADER + "\n" + "\n".join(blocks)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "OrderOneDiff.lean"
        path.write_text(src, encoding="utf-8")
        res = lean_file(path)
    assert res.returncode == 0, failure(res)
    lines = res.stdout.splitlines()
    assert len(lines) == len(cases), res.stdout[-2000:]
    return lines


@pytest.fixture(scope="module")
def results():
    dyadic, program, cell = dyadic_cases(25, seed=0), program_cases(6, seed=1), cell_cases(4, seed=2)
    lines = lean_lines(dyadic + program + cell)
    k, m = len(dyadic), len(dyadic) + len(program)
    return (dyadic, lines[:k]), (program, lines[k:m]), (cell, lines[m:])


def assert_equal(cases: list[tuple[str, str]], lines: list[str]) -> None:
    bad = [f"{e}\n  lean   {got}\n  python {want}" for (e, want), got in zip(cases, lines) if got.strip() != want]
    assert not bad, f"{len(bad)}/{len(cases)} differ:\n" + "\n".join(bad[:10])


def test_dyadic_and_elementary_ops_match_python(results):
    assert_equal(*results[0])


def test_programs_and_their_evaluation_match_python(results):
    cases, lines = results[1]
    assert any(line.startswith("none") or line.endswith("none") for line in lines), "no case exercises a refusal"
    assert_equal(cases, lines)


def test_cell_enclosures_match_python(results):
    cases, lines = results[2]
    assert any("true" in e and line != "none" for (e, _), line in zip(cases, lines)), "no flat cell evaluated"
    assert any("false" in e and line != "none" for (e, _), line in zip(cases, lines)), "no midpoint cell evaluated"
    assert_equal(cases, lines)
