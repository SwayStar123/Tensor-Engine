"""Regenerate every committed generated file a test checks for staleness, in dependency order: a merge train runs this
on its combined tree instead of merging generated files by hand (task PRs still commit theirs). A lead's run: 2.2 h
on a 3-core cloud VM (2026-11-20), 1.7-1.9 h of it the seed designs' simulation (now a rekey: two runs, the generating
side cached in results/), 12 min the derivation golden.

    python tools/regen.py                      # every generator
    python tools/regen.py --stale [NODE ...]   # the generators these failed `generated` checks name and their
                                               # readers (a merge train's run; never a golden no check marks)
"""
import argparse
import ast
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
    ("claim credit", ["-m", "tools.formalization_map", "--credit"]),
    ("obligations", ["-m", "tensor_engine.claims.obligations", "--write"]),
    ("tp4 fixture", ["-m", "tensor_engine.claims.tp4_fixture", "--write"]),
    ("coefficient certificates", ["-m", "tensor_engine.claims.coefficient_certificates", "--write"]),
    ("two-step programs", ["-m", "tools.order_one_cert.two_step_cert", "--programs"]),
    ("two-step certificates", ["-m", "tools.order_one_cert.two_step_cert", "--write"]),
    ("window certificate", ["-m", "tools.order_one_cert.generate"]),
    ("derivation golden", ["tools/behaviour_dump.py", "derivation", "--update"]),
    ("demos predictions", ["-m", "experiments.demos.predictions", "--write"]),
    ("seed designs", ["-m", "experiments.demos.seed_design", "rekey"]),     # refuses where the numbers changed
)
# a generator's input among another's output: a rerun of the latter reruns the former
READS = {"rulecheck claims": "rulelang", "seed designs": "demos predictions"}
MARK = "pytest.mark.generated"     # a currency check's decorator, naming its generator
# generated elsewhere (arguments after the interpreter), with the reason
ELSEWHERE = {
    "tools/behaviour_dump.py execution --update": "the execution golden: the Windows reference machine only",
    "-m experiments.demos.seed_design generate": "new seed-design numbers: the reference machine only",
    "tools/propagation_prereg.py": "frozen predictions: a prereg run, never a regeneration",
    "tools/lean_imports.py --write": "needs the Lean build of the regenerated files",
    "-m tools.formalization_map --write": "a train's last step, on its verified head (needs Lean)",
}


def checks() -> dict[str, str]:
    """`file::function` of each currency check -> the generator it checks."""
    found = {}
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        if MARK not in (text := path.read_text(encoding="utf-8")):
            continue
        for function in ast.parse(text).body:
            for mark in getattr(function, "decorator_list", ()):
                if isinstance(mark, ast.Call) and ast.unparse(mark.func) == MARK:
                    found[f"{path.relative_to(ROOT).as_posix()}::{function.name}"] = mark.args[0].value
    return found


def stale(nodes: list[str]) -> list[str]:
    """The generators to rerun after ``nodes`` (node ids of failed checks) failed: theirs and their readers'. A
    behaviour golden has no mark, so its mismatch stays a failure. Refused for a node that is not a check."""
    marks = checks()
    if unknown := sorted(node for node in nodes if node.split("[")[0] not in marks):
        raise SystemExit(f"regen: not a generated check: {', '.join(unknown)}")
    chosen = {marks[node.split("[")[0]] for node in nodes}
    while readers := {reader for reader, source in READS.items() if source in chosen} - chosen:
        chosen |= readers
    return [name for name, _ in GENERATORS if name in chosen]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stale", nargs="*", metavar="NODE", help="rerun only what these failed checks need")
    args = parser.parse_args()
    chosen = None if args.stale is None else set(stale(args.stale))
    for name, arguments in GENERATORS:
        if chosen is not None and name not in chosen:
            continue
        start = time.monotonic()
        code = subprocess.run([sys.executable, *arguments], cwd=ROOT).returncode
        if code:
            raise SystemExit(f"regen: {name} failed (exit {code})")
        print(f"regen: {name} ({time.monotonic() - start:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
