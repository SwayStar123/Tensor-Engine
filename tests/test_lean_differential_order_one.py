"""Differential test: the order-one certificate checker's Lean computations (Window/Check/{Dyadic,Elementary,Program,
Integrands}.lean, run by `#eval`) against their Python mirror `tools/order_one_cert/{dyadic,program}.py`, which
generates the certificate. Bit-exact: every interval endpoint is an integer and must agree exactly, refusals
included. One Lean elaboration runs every case (fixed seeds)."""
import random
import tempfile
from fractions import Fraction
from pathlib import Path

import pytest

from tests.lean_runner import failure, lake, lean_file, requires_lean
from tools.order_one_cert import dyadic as dy
from tools.order_one_cert.dyadic import Ival
from tools.order_one_cert.program import PROGRAMS, eval_ival, eval_jet, show

pytestmark = requires_lean

MODULE = "TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Check.Integrands"
HEADER = f"""import {MODULE}
open TensorEngine.LearningRateTransfer.Instance.Window.Check Ival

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
  | .tanh i => s!"tanh {{i}}"
  | .erf i => s!"erf {{i}}"

def showCase (p : List Instr) (box : List Ival) (X : Ival) : String :=
  let v := match (ivalOps box X).eval p with
    | some I => fmt I
    | none => "none"
  let j := match (jetIOps box X).eval p with
    | some A => s!"{{fmt A.v}} {{fmt A.d1}} {{fmt A.d2}}"
    | none => "none"
  v ++ " | " ++ j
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


def program_cases(n: int, seed: int) -> list[tuple[str, str]]:
    """Each program's instruction list, and its interval and interval-jet evaluation on n random (box, X) each."""
    rng = random.Random(seed)
    out = [(f'String.intercalate "; " ({name}.map showInstr)', "; ".join(map(show, prog)))
           for name, prog in PROGRAMS.items()]
    for name, prog in PROGRAMS.items():
        nparams = max((ins[1] + 1 for ins in prog if ins[0] == "param"), default=0)
        for _ in range(n):
            box = [rand_ival(rng, a, b) for a, b in RANGES.get(name, INNER[:nparams])]
            x = rand_ival(rng, -8, 8)
            v, j = eval_ival(prog, box, x), eval_jet(prog, box, x)
            want = ("none" if v is None else f"{v.lo} {v.hi}") + " | " + (
                "none" if j is None else " ".join(f"{i.lo} {i.hi}" for i in j))
            out.append((f"showCase {name} [{', '.join(map(typed, box))}] {typed(x)}", want))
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
    dyadic, program = dyadic_cases(25, seed=0), program_cases(6, seed=1)
    lines = lean_lines(dyadic + program)
    return (dyadic, lines[:len(dyadic)]), (program, lines[len(dyadic):])


def assert_equal(cases: list[tuple[str, str]], lines: list[str]) -> None:
    bad = [f"{e}\n  lean   {got}\n  python {want}" for (e, want), got in zip(cases, lines) if got.strip() != want]
    assert not bad, f"{len(bad)}/{len(cases)} differ:\n" + "\n".join(bad[:10])


def test_dyadic_and_elementary_ops_match_python(results):
    assert_equal(*results[0])


def test_programs_and_their_evaluation_match_python(results):
    cases, lines = results[1]
    assert any(line.startswith("none") or line.endswith("none") for line in lines), "no case exercises a refusal"
    assert_equal(cases, lines)
