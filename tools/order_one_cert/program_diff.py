"""Differential check of `program.py` against Lean: the program literals and the interval and interval-jet
evaluations (`ivalOps`, `jetIOps`) agree bit for bit on random boxes and cells, failures included.

Run from the repo root after `lake build TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Check.Integrands`:
    python -m tools.order_one_cert.program_diff [cases_per_program]
"""
import random
import subprocess
import sys
import tempfile
from pathlib import Path

from . import dyadic as dy
from .dyadic import Ival
from .program import PROGRAMS, eval_ival, eval_jet, show

FORMAL = Path(__file__).resolve().parents[2] / "formal"
ONE = 1 << dy.P

# Parameter ranges per program (in units of 1), wide enough to hit refusals (sqrt/inv of intervals near 0).
RANGES = {
    "betaProg": [(-0.5, 1.0)],
    "outerProg": [(-5, 5), (-0.3, 1), (-1, 1), (0, 1), (0, 1)],
}
INNER = [(0, 1), (-5, 5)]

LEAN_HEADER = """import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Check.Integrands
open TensorEngine.LearningRateTransfer.Instance.Window.Check

def showInstr : Instr → String
  | .rat q => s!"rat {q.num} {q.den}"
  | .pi => "pi"
  | .param i => s!"param {i}"
  | .var => "var"
  | .add i j => s!"add {i} {j}"
  | .sub i j => s!"sub {i} {j}"
  | .mul i j => s!"mul {i} {j}"
  | .neg i => s!"neg {i}"
  | .sq i => s!"sq {i}"
  | .inv i => s!"inv {i}"
  | .sqrt i => s!"sqrt {i}"
  | .exp i => s!"exp {i}"
  | .tanh i => s!"tanh {i}"
  | .erf i => s!"erf {i}"

def showIval (I : Ival) : String := s!"{I.lo} {I.hi}"

def showCase (p : List Instr) (box : List Ival) (X : Ival) : String :=
  let v := match (ivalOps box X).eval p with
    | some I => showIval I
    | none => "none"
  let j := match (jetIOps box X).eval p with
    | some A => s!"{showIval A.v} {showIval A.d1} {showIval A.d2}"
    | none => "none"
  v ++ " | " ++ j
"""


def rand_ival(rng: random.Random, a: float, b: float) -> Ival:
    lo = rng.randint(int(a * ONE), int(b * ONE))
    width = 0 if rng.random() < 0.3 else rng.randint(0, ONE >> rng.randint(2, 30))
    return Ival(lo, lo + width)


def cases(n: int, seed: int = 0):
    rng = random.Random(seed)
    for name, prog in PROGRAMS.items():
        nparams = max((ins[1] + 1 for ins in prog if ins[0] == "param"), default=0)
        ranges = RANGES.get(name, INNER[:nparams])
        for _ in range(n):
            yield name, prog, [rand_ival(rng, a, b) for a, b in ranges], rand_ival(rng, -8, 8)


def py_line(prog, box, x) -> str:
    v, j = eval_ival(prog, box, x), eval_jet(prog, box, x)
    vs = "none" if v is None else f"{v.lo} {v.hi}"
    js = "none" if j is None else " ".join(f"{i.lo} {i.hi}" for i in j)
    return f"{vs} | {js}"


def lean_ival(i: Ival) -> str:
    return f"⟨{i.lo}, {i.hi}⟩"


def main(n: int) -> int:
    cs = list(cases(n))
    body = [LEAN_HEADER, "def main : IO Unit := do"]
    for name in PROGRAMS:
        body.append(f'  IO.println ("P " ++ String.intercalate "; " ({name}.map showInstr))')
    for name, _, box, x in cs:
        body.append(f'  IO.println ("C " ++ showCase {name} [{", ".join(map(lean_ival, box))}] {lean_ival(x)})')
    body.append("\n#eval main")
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "ProgramDiff.lean"
        f.write_text("\n".join(body), encoding="utf-8")
        out = subprocess.run(["lake", "env", "lean", str(f)], cwd=FORMAL, capture_output=True, text=True, check=True)
    lines = out.stdout.splitlines()
    progs = [l[2:] for l in lines if l.startswith("P ")]
    results = [l[2:] for l in lines if l.startswith("C ")]
    bad = sum(lp != "; ".join(map(show, p)) for lp, p in zip(progs, PROGRAMS.values()))
    bad += len(PROGRAMS) - len(progs) + len(cs) - len(results)
    fails = sum(r.startswith("none") or r.endswith("none") for r in results)
    for (name, prog, box, x), r in zip(cs, results):
        if r != py_line(prog, box, x):
            bad += 1
            print("MISMATCH", name, box, x, "\n  lean:", r, "\n  py:  ", py_line(prog, box, x))
    print(f"{len(progs)} programs, {len(results)} cases ({fails} with a refusal), {bad} mismatches")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 30))
