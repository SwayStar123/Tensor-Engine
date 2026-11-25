"""Regenerate every committed generated file a test checks for staleness, in dependency order: a merge train runs this
on its combined tree instead of merging generated files by hand (task PRs still commit theirs). A lead's run: 2.2 h
on a 3-core cloud VM (2026-11-20), 1.7-1.9 h of it the seed designs' simulation (now a rekey: two runs, the generating
side cached in results/), 12 min the derivation golden.

    python tools/regen.py
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# (name, arguments after the interpreter), in run order. The real edges: the rulecheck claims read Rules/Gen.lean
# (tests/gen_rulecheck_claims.py) and the seed designs hash the demos predictions; the demos generators each splice a
# block of experiments/demos/PROTOCOL.md, so they run one at a time. The others write disjoint files and read none.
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
    ("seed designs", ["-m", "experiments.demos.seed_design", "rekey"]),     # refuses where the numbers changed
)
# generated elsewhere (arguments after the interpreter), with the reason
ELSEWHERE = {
    "tools/behaviour_dump.py execution --update": "the execution golden: the Windows reference machine only",
    "-m experiments.demos.seed_design generate": "new seed-design numbers: the reference machine only",
    "tools/propagation_prereg.py": "frozen predictions: a prereg run, never a regeneration",
    "tools/lean_imports.py --write": "needs the Lean build of the regenerated files",
    "-m tools.formalization_map --write": "a train's last step, on its verified head (needs Lean)",
}


def main():
    for name, arguments in GENERATORS:
        start = time.monotonic()
        code = subprocess.run([sys.executable, *arguments], cwd=ROOT).returncode
        if code:
            raise SystemExit(f"regen: {name} failed (exit {code})")
        print(f"regen: {name} ({time.monotonic() - start:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
