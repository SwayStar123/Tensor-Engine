"""Regenerate every committed generated file a test checks for staleness, in dependency order: a merge train runs this
on its combined tree instead of merging generated files by hand (task PRs still commit theirs). A lead's run: about
20 min on 3 cores (the derivation golden 12 min, a 6.9 GB demos trace), plus 1.7 h when the seed designs' inputs
changed (their check passing skips the simulation).

    python tools/regen.py
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# (name, arguments after the interpreter[, a check whose pass makes the run unneeded]), in run order. The real edges:
# the rulecheck claims read Rules/Gen.lean (tests/gen_rulecheck_claims.py) and the seed designs hash the demos
# predictions; the demos generators each splice a block of experiments/demos/PROTOCOL.md, so they run one at a time.
# The others write disjoint files and read none.
GENERATORS = (
    ("rulelang", ["-m", "tensor_engine.rulelang", "--write"]),
    ("rulecheck claims", ["-m", "tests.gen_rulecheck_claims"]),
    ("claims", ["-m", "tensor_engine.claims", "--write"]),
    ("obligations", ["-m", "tensor_engine.claims.obligations", "--write"]),
    ("solver certificates", ["-m", "tensor_engine.claims.solver_certificates", "--write"]),
    ("coefficient certificates", ["-m", "tensor_engine.claims.coefficient_certificates", "--write"]),
    ("two-step programs", ["-m", "tools.order_one_cert.two_step_cert", "--programs"]),
    ("two-step certificates", ["-m", "tools.order_one_cert.two_step_cert", "--write"]),
    ("window certificate", ["-m", "tools.order_one_cert.generate"]),
    ("derivation golden", ["tools/behaviour_dump.py", "derivation", "--update"]),
    ("demos predictions", ["-m", "experiments.demos.predictions", "--write"]),
    ("arm (d) inputs", ["-m", "experiments.demos.architecture_part", "--write"]),
    ("seed designs", ["-m", "experiments.demos.seed_design", "run"], ["-m", "experiments.demos.seed_design", "check"]),
)
# generated elsewhere (arguments after the interpreter), with the reason
ELSEWHERE = {
    "tools/behaviour_dump.py execution --update": "the execution golden: the Windows reference machine only",
    "tools/propagation_prereg.py": "frozen predictions: a prereg run, never a regeneration",
    "tools/lean_imports.py --write": "needs the Lean build of the regenerated files",
    "-m tools.formalization_map --write": "a train's last step, on its verified head (needs Lean)",
}


def main():
    for name, arguments, *check in GENERATORS:
        start = time.monotonic()
        if check and subprocess.run([sys.executable, *check[0]], cwd=ROOT).returncode == 0:
            print(f"regen: {name} current", flush=True)
            continue
        code = subprocess.run([sys.executable, *arguments], cwd=ROOT).returncode
        if code:
            raise SystemExit(f"regen: {name} failed (exit {code})")
        print(f"regen: {name} ({time.monotonic() - start:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
