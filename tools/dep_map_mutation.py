"""Mutation check of the map rule: each mutant is one fault (in one function's body, or at the top of a module) inserted
as a line, so the rest of the file stays as it is; every test file that fails under a mutant (and passes unmutated)
must be among those `map_select` selects. Run at the map's commit on a clean tree:

    python tools/dep_map_mutation.py --map MAP --files tensor_engine/a.py ... --tests tests/test_x.py ... \\
        [--functions 4] [-- PYTEST ARGS]

Exits 1 on a missed failure.
"""
import argparse
import ast
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # this checkout, not the editable install

from tools.dep_map import map_select, read_map  # noqa: E402

FAULT = "raise RuntimeError('dep-map mutant')"


def site(node: ast.Module | ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[int, int] | None:
    """(line index, indentation) before which a fault goes: after the docstring and `from __future__` imports; None
    for a body on its definition's line."""
    body, index = node.body, int(ast.get_docstring(node, clean=False) is not None)
    while index < len(body) and isinstance(body[index], ast.ImportFrom) and body[index].module == "__future__":
        index += 1
    anchor = body[index] if index < len(body) else body[-1]
    if not isinstance(node, ast.Module) and anchor.lineno == node.lineno:
        return None
    return (anchor.lineno - 1 if index < len(body) else anchor.end_lineno), anchor.col_offset


def mutants(path: Path, functions: int) -> dict[str, str]:
    """The module-level mutant, and up to ``functions`` single-function mutants spread over the file."""
    source = path.read_text(encoding="utf-8")
    lines = source.splitlines(keepends=True)
    tree = ast.parse(source)
    named = [(node.name, found) for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
             if (found := site(node)) is not None]
    sample = named[::max(1, len(named) // functions)][:functions] if functions else []

    def at(line, indent):
        return "".join([*lines[:line], " " * indent + FAULT + "\n", *lines[line:]])
    return {"<module>": at(*site(tree)), **{f"{name}@{line + 1}": at(line, indent) for name, (line, indent) in sample}}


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
    parser.add_argument("--map", required=True, help="the dependency map, recorded at HEAD (of --tests at least)")
    parser.add_argument("--files", nargs="+", required=True, help="source files to mutate (repository-relative)")
    parser.add_argument("--tests", nargs="+", required=True, help="test files to run under each mutant")
    parser.add_argument("--functions", type=int, default=4, help="single-function mutants per file")
    parser.add_argument("pytest_args", nargs="*", help="after --: extra pytest arguments (e.g. -n 4 --dist loadfile)")
    args = parser.parse_args()
    dep_map = read_map(args.map)
    baseline = failing(args.tests, args.pytest_args)
    print(f"baseline failures (ignored): {sorted(baseline)}")
    missed = 0
    for rel in args.files:
        path = REPO / rel
        original = path.read_text(encoding="utf-8")
        try:
            for where, text in mutants(path, args.functions).items():
                path.write_text(text, encoding="utf-8")
                selected = map_select(dep_map, REPO, sample=True)
                failed = failing(args.tests, args.pytest_args) - baseline
                miss = sorted(failed - selected.keys())
                missed += len(miss)
                print(f"{rel} {where}: {len(failed)} failing, {len(selected.keys() & set(args.tests))} of "
                      f"{len(args.tests)} selected, missed {miss}")
        finally:
            path.write_text(original, encoding="utf-8")
    print(f"missed failures: {missed}")
    sys.exit(1 if missed else 0)


if __name__ == "__main__":
    main()
