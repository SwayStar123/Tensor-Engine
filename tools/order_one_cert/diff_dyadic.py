"""Differential check: Lean `#eval` of Check/{Dyadic,Elementary}.lean against the Python mirror `dyadic.py`.

Run from anywhere: `python tools/order_one_cert/diff_dyadic.py [--n N] [--seed S]`. Needs the Elementary module built
(`lake build TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Check.Elementary`). Writes a throwaway Lean driver
to a temp dir, runs it with `lake env lean`, and compares every output line with Python.
"""
import argparse
import random
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dyadic as D  # noqa: E402

FORMAL = Path(__file__).resolve().parents[2] / "formal"
HEADER = """import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Check.Elementary
open TensorEngine.LearningRateTransfer.Instance.Window.Check Ival
def fmt (I : Ival) : String := s!"{I.lo} {I.hi}"
"""


def lean_int(n: int) -> str:
    return f"({n} : ℤ)"


def lean_ival(i: D.Ival) -> str:
    return f"(⟨{lean_int(i.lo)}, {lean_int(i.hi)}⟩ : Ival)"


def lean_rat(q: Fraction) -> str:
    return f"(({q.numerator} : ℚ) / {q.denominator})"


def rand_ival(rng: random.Random, scale: float) -> D.Ival:
    """A random interval of members of magnitude ≲ scale, width from 0 to ~scale·2^-20."""
    lo = int(rng.uniform(-scale, scale) * 2 ** D.P)
    width = rng.choice([0, 1, rng.randrange(1 << 20), int(scale * 2 ** (D.P - 20) * rng.random())])
    return D.Ival(lo, lo + width)


def cases(n: int, seed: int) -> list[tuple[str, str]]:
    """(Lean expression of type String, expected output) pairs."""
    rng = random.Random(seed)
    out: list[tuple[str, str]] = []

    def iv(name: str, args: list[str], val: D.Ival) -> None:
        out.append((f"fmt ({name} {' '.join(args)})", f"{val.lo} {val.hi}"))

    def bl(name: str, args: list[str], val: bool) -> None:
        out.append((f"toString ({name} {' '.join(args)})", str(val).lower()))

    iv("pi", [], D.PI)
    for _ in range(n):
        scale = rng.choice([1e-6, 0.5, 3.0, 40.0, 1e6])
        i, j = rand_ival(rng, scale), rand_ival(rng, scale)
        li, lj = lean_ival(i), lean_ival(j)
        k = rng.randrange(1, 1000)
        iv("add", [li, lj], D.add(i, j))
        iv("sub", [li, lj], D.sub(i, j))
        iv("neg", [li], D.neg(i))
        iv("mul", [li, lj], D.mul(i, j))
        iv("sq", [li], D.sq(i))
        iv("inv", [li], D.inv(i))
        iv("sqrt", [li], D.sqrt(i))
        iv("mulNat", [li, str(k)], D.mul_nat(i, k))
        iv("divNat", [li, str(k)], D.div_nat(i, k))
        bl("invOk", [li], D.inv_ok(i))
        bl("pos", [li], D.pos(i))
        bl("subset", [li, lj], D.subset(i, j))
        a = Fraction(rng.randrange(-10 ** 6, 10 ** 6), rng.randrange(1, 10 ** 6))
        b = a + Fraction(rng.randrange(0, 10 ** 6), rng.randrange(1, 10 ** 6))
        iv("ofRat", [lean_rat(a), lean_rat(b)], D.of_rat(a, b))
        bl("hiLt", [li, lean_rat(a)], D.hi_lt(i, a))
        bl("loGt", [li, lean_rat(a)], D.lo_gt(i, a))
        e = rand_ival(rng, rng.choice([0.01, 1.0, 20.0, 80.0]))
        e = D.Ival(e.lo - (abs(e.lo) >> 1) if e.lo > 0 else e.lo, e.hi)  # bias towards negative arguments
        iv("exp", [lean_ival(e)], D.exp(e))
        t = rand_ival(rng, rng.choice([0.01, 1.0, 4.0, 12.0]))
        iv("tanh", [lean_ival(t)], D.tanh(t))
        f = rand_ival(rng, rng.choice([0.01, 1.0, 2.9, 3.1, 6.0, 12.0]))
        iv("erf", [lean_ival(f)], D.erf(f))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30, help="random rounds (each round checks every operation once)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cs = cases(args.n, args.seed)
    body = ",\n  ".join(expr for expr, _ in cs)
    src = HEADER + f"#eval IO.println (String.intercalate \"\\n\" [\n  {body}])\n"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "diff_dyadic_driver.lean"
        path.write_text(src, encoding="utf-8")
        res = subprocess.run(["lake", "env", "lean", str(path)], cwd=FORMAL, capture_output=True, text=True,
                             encoding="utf-8")
    if res.returncode != 0:
        print(res.stdout, res.stderr)
        return 1
    got = res.stdout.strip().splitlines()
    if len(got) != len(cs):
        print(f"expected {len(cs)} lines, got {len(got)}:\n{res.stdout}")
        return 1
    bad = [(expr, want, line) for (expr, want), line in zip(cs, got) if line.strip() != want]
    for expr, want, line in bad[:20]:
        print(f"MISMATCH {expr}\n  lean   {line}\n  python {want}")
    print(f"{len(cs) - len(bad)}/{len(cs)} agree")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
