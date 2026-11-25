"""Mutation check of the map rule: for each source file, a fault that fires when its module is imported, then one that
fires when any of its functions runs; every test file that fails under a mutant (and passes unmutated) must be among
those `map_select` selects. Run at the map's commit on a clean tree:

    python tools/dep_map_mutation.py --map MAP --files tensor_engine/a.py ... --tests tests/test_x.py ... [-- PYTEST ARGS]

Exits 1 on a missed failure. Each mutant rewrites the file in place (restored afterwards) and runs the given tests.
"""
import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # this checkout, not the editable install

from tools.test_select import map_select  # noqa: E402

FAULT = "raise RuntimeError('dep-map mutant')"


def _body_start(body: list[ast.stmt]) -> int:
    """Where a fault goes in a body: after its docstring and `from __future__` imports."""
    index = 1 if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
        and isinstance(body[0].value.value, str) else 0
    while index < len(body) and isinstance(body[index], ast.ImportFrom) and body[index].module == "__future__":
        index += 1
    return index


def mutants(source: str) -> dict[str, str]:
    """The module-level fault and the fault in every function body, each as a rewritten module."""
    tree = ast.parse(source)
    module = ast.parse(source)
    module.body.insert(_body_start(module.body), ast.parse(FAULT).body[0])
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            node.body.insert(_body_start(node.body), ast.parse(FAULT).body[0])
    return {"import": ast.unparse(module), "call": ast.unparse(tree)}


def failing(tests: list[str], args: list[str]) -> set[str]:
    """The test files with a failure or error in a run of ``tests``."""
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rfE", "-p", "no:cacheprovider", *args, *tests],
                         cwd=REPO, capture_output=True, text=True)
    found = {line.split()[1].split("::")[0] for line in run.stdout.splitlines()
             if line.startswith(("FAILED ", "ERROR "))}
    if run.returncode not in (0, 1) and not found:
        raise RuntimeError(f"pytest exited {run.returncode}:\n{run.stdout[-3000:]}\n{run.stderr[-3000:]}")
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--map", required=True, help="the dependency map, measured at HEAD")
    parser.add_argument("--files", nargs="+", required=True, help="source files to mutate (repository-relative)")
    parser.add_argument("--tests", nargs="+", required=True, help="test files to run under each mutant")
    parser.add_argument("pytest_args", nargs="*", help="after --: extra pytest arguments (e.g. -n 4 --dist loadfile)")
    args = parser.parse_args()
    dep_map = json.loads(Path(args.map).read_text())
    baseline = failing(args.tests, args.pytest_args)
    print(f"baseline failures (ignored): {sorted(baseline)}")
    missed = 0
    for rel in args.files:
        path = REPO / rel
        original = path.read_text(encoding="utf-8")
        try:
            for kind, text in mutants(original).items():
                path.write_text(text, encoding="utf-8")
                selected = map_select(dep_map, REPO)
                failed = failing(args.tests, args.pytest_args) - baseline
                miss = sorted(failed - selected.keys())
                missed += len(miss)
                print(f"{rel} [{kind}]: {len(failed)} failing, {len(selected.keys() & set(args.tests))} of "
                      f"{len(args.tests)} selected, missed {miss}")
        finally:
            path.write_text(original, encoding="utf-8")
    print(f"missed failures: {missed}")
    sys.exit(1 if missed else 0)


if __name__ == "__main__":
    main()
