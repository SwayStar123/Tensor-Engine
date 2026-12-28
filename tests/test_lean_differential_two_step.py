"""Differential test: the two-step certificate checker's Lean computations (TwoStep/Check/{Jet4,Quad4,Programs}.lean,
run by `#eval`) against their Python mirror `tools/order_one_cert/{program,quad4,two_step_cert}.py`, which generates
the certificate. Bit-exact: every interval endpoint is an integer and must agree exactly, refusals included. One Lean
elaboration runs every case (fixed seeds)."""
import random
import tempfile
from fractions import Fraction
from pathlib import Path

import pytest

from tests.lean_runner import failure, lake, lean_file, requires_lean
from tools.order_one_cert import dyadic as dy
from tools.order_one_cert import quad4 as q4
from tools.order_one_cert.dyadic import Ival
from tools.order_one_cert.program import eval_jet4, eval_jxy, show, show_instr_lean
from tools.order_one_cert.two_step_cert import SPLITS, splits

pytestmark = requires_lean
BLOCK = 40


def rand_ival(rng: random.Random, a: float, b: float) -> Ival:
    """A random interval starting in [a, b]: a point, one ulp, or a width up to ~(b − a)·2^-2."""
    lo = rng.randint(int(a * (1 << dy.P)), int(b * (1 << dy.P)))
    width = rng.choice([0, 1, rng.randrange(1 << 20), int((b - a) * (1 << dy.P) * rng.random()) >> rng.randint(2, 30)])
    return Ival(lo, lo + width)


def typed(i: Ival) -> str:
    """An Ival literal with its type (dy.lean_ival is the bare anonymous constructor)."""
    return f"({dy.lean_ival(i)} : Ival)"


def fmt_list(xs) -> str:
    return "none" if xs is None else " ".join(f"{i.lo} {i.hi}" for i in xs)


def assert_equal(cases: list[tuple[str, str]], lines: list[str]) -> None:
    bad = [f"{e}\n  lean   {got}\n  python {want}" for (e, want), got in zip(cases, lines) if got.strip() != want]
    assert not bad, f"{len(bad)}/{len(cases)} differ:\n" + "\n".join(bad[:10])


MODULE = "TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Check.Programs"
HEADER = f"""import {MODULE}
open TensorEngine.LearningRateTransfer.Instance.Window.Check
open TensorEngine.Core.Interval
open TensorEngine.LearningRateTransfer.Instance.TwoStep.Check

def fmt (I : Ival) : String := s!"{{I.lo}} {{I.hi}}"

def fmtL (l : List Ival) : String := " ".intercalate (l.map fmt)

{show_instr_lean()}

def showSplit (sp : Split) : String :=
  "; ".intercalate (sp.pre.map showInstr) ++ " | " ++ toString sp.preOuts ++ " | " ++
    "; ".intercalate (sp.main.map showInstr) ++ " | " ++ toString sp.outs

def showJ4 (A : J4) : String := s!"{{fmt A.v}} {{fmt A.d1}} {{fmt A.d2}} {{fmt A.d3}} {{fmt A.d4}}"

def withBox (sp : Split) (box : List Ival) (f : List Ival → String) : String :=
  match sp.box box with
  | some B => fmtL B ++ " | " ++ f B
  | none => "none"

def showJets (sp : Split) (box : List Ival) (X : Ival) : String := withBox sp box fun B =>
  match (jet4Ops B X).outs sp.main sp.outs with
  | some As => " ".intercalate (As.map showJ4)
  | none => "none"

def showJxy (sp : Split) (box : List Ival) (X Y : Ival) : String := withBox sp box fun B =>
  match (jxyOps B X Y).outs sp.main sp.outs with
  | some As => " ".intercalate (As.map fun A => showJ4 A.1 ++ " " ++ showJ4 A.2)
  | none => "none"

def showCell1 (sp : Split) (box : List Ival) (flat : Bool) (a b : ℕ) : String := withBox sp box fun B =>
  match cell4Bound B sp.main sp.outs flat a b with
  | some Is => fmtL Is
  | none => "none"

def showCell2 (sp : Split) (box : List Ival) (flat : Bool) (r : Rect) : String := withBox sp box fun B =>
  match cell2Bound B sp.main sp.outs flat r with
  | some Is => fmtL Is
  | none => "none"
"""

F = Fraction
# Representative raw parameters per program (two_step's layouts; ω, v₀ > 0 at these values).
FIRST = [F(7, 5), F(3943, 10000), F(6365, 10000), F(358, 1000), F(536, 1000), F(33, 100), F(675, 1000),
         F(2265, 10000), F(2478, 10000)]
PARAMS = {"qProg": [], "betaProg": [F(3943, 10000)], "chiProg": [F(3943, 10000)],
          "innerProg": [F(6365, 10000), F(7, 5)],
          "rowProg": [F(7, 5), F(3943, 10000), F(358, 1000), F(536, 1000), F(33, 100)],
          "colProg": FIRST + [F(1393, 10000), F(-1785, 10000)],
          "finProg": FIRST + [F(15, 100), F(1, 10), F(1, 2), F(-5, 100), F(8, 100)]}
PLANE = {"colProg", "finProg"}


def rand_box(rng: random.Random, prog: str) -> list[Ival]:
    """Each parameter boxed around its representative value: a point, one ulp, or a width up to 2^-6 or 2^-2 (wide
    enough to hit refusals)."""
    out = []
    for v in PARAMS[prog]:
        lo = dy.rat(v).lo - rng.randrange(1 << 40)
        out.append(Ival(lo, lo + rng.choice([0, 1, rng.randrange(1 << 58), rng.randrange(1 << 62)])))
    return out


def rand_cell(rng: random.Random, y: bool) -> tuple[int, int]:
    """A dyadic cell of [0, 8] (or [−8, 8] for y) of width 2^-k, k ≤ 8."""
    w = q4.UNIT >> rng.randint(0, 8)
    lo = -8 * q4.UNIT if y else 0
    a = lo + rng.randrange((8 * q4.UNIT - lo) // w) * w
    return a, a + w


def j4s(js) -> str:
    return " ".join(fmt_list(j.c) for j in js)


def with_box(split, box: list[Ival], f) -> str:
    mbox = q4.prelude(split, box)
    return "none" if mbox is None else fmt_list(mbox) + " | " + f(mbox)


def cases(n: int, seed: int) -> list[tuple[str, str]]:
    """Per split: its instruction lists, and on n random boxes its 4-jets (pairs for plane programs) over a random
    interval and its cell enclosures by both rules on a random cell."""
    rng = random.Random(seed)
    prog_of = {f"{name}Split": prog for prog, (name, _) in SPLITS.items()}
    out = []
    for name, (_, split) in splits().items():
        (pre, pre_outs), main = split
        want = "; ".join(map(show, pre)) + f" | {pre_outs} | " + "; ".join(map(show, main[0])) + f" | {main[1]}"
        out.append((f"showSplit {name}", want))
        prog = prog_of[name]
        for _ in range(n):
            box = rand_box(rng, prog)
            lb = f"[{', '.join(map(typed, box))}]"
            (a, b), (c, d) = rand_cell(rng, False), rand_cell(rng, True)
            x = rand_ival(rng, 0, 8)
            if prog in PLANE:
                y = rand_ival(rng, -8, 8)
                want = with_box(split, box, lambda mb: "none" if (j := eval_jxy(main, mb, x, y)) is None
                                else " ".join(j4s(p) for p in j))
                out.append((f"showJxy {name} {lb} {typed(x)} {typed(y)}", want))
                for flat in (False, True):
                    want = with_box(split, box, lambda mb: fmt_list(q4.cell2(main, mb, flat, a, b, c, d)))
                    out.append((f"showCell2 {name} {lb} {str(flat).lower()} ⟨{a}, {b}, {c}, {d}⟩", want))
            else:
                want = with_box(split, box, lambda mb: "none" if (j := eval_jet4(main, mb, x)) is None else j4s(j))
                out.append((f"showJets {name} {lb} {typed(x)}", want))
                for flat in (False, True):
                    want = with_box(split, box, lambda mb: fmt_list(q4.cell1(main, mb, flat, a, b)))
                    out.append((f"showCell1 {name} {lb} {str(flat).lower()} {a} {b}", want))
    return out


@pytest.fixture(scope="module")
def results():
    cs = cases(4, seed=3)
    build = lake("build", MODULE)
    assert build.returncode == 0, failure(build)
    blocks = ["#eval do\n" + "".join(f"  IO.println ({e})\n" for e, _ in cs[k:k + BLOCK])
              for k in range(0, len(cs), BLOCK)]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "TwoStepDiff.lean"
        path.write_text(HEADER + "\n" + "\n".join(blocks), encoding="utf-8")
        res = lean_file(path)
    assert res.returncode == 0, failure(res)
    lines = res.stdout.splitlines()
    assert len(lines) == len(cs), res.stdout[-2000:]
    return cs, lines


def test_split_programs_jets_and_cells_match_python(results):
    cs, lines = results
    kinds = {k: [(e, w) for e, w in cs if e.startswith(k)] for k in ("showJets", "showJxy", "showCell1", "showCell2")}
    for k, sub in kinds.items():
        assert any(not w.endswith("none") for _, w in sub), f"no {k} case evaluates"
    assert any(w.endswith("none") for e, w in cs if not e.startswith("showSplit")), "no case exercises a refusal"
    assert any(" true " in e and not w.endswith("none") for e, w in kinds["showCell2"]), "no flat plane cell"
    assert any(" false " in e and not w.endswith("none") for e, w in kinds["showCell2"]), "no Gauss plane cell"
    assert_equal(cs, lines)
