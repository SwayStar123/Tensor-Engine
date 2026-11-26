"""Mutation check of the map rule: every test file that fails under a mutant (and passes unmutated) must be among those
`map_select` selects. A mutant is one fault: a raise inserted as a line in one function's body or at the top of a
module (the rest of the file as it is), a raising module added at a name the tests' records tried and missed inside a
repository package, a repository module their `find_spec` probes found removed, or a line appended to a non-Python
repository file they opened or stat'd. Run at the map's commit on a clean tree:

    python tools/dep_map_mutation.py --map MAP --files tensor_engine/a.py ... --tests tests/test_x.py ... \\
        [--functions 4] [--missed 2] [--specs 2] [--data 2] [--workers 4] [-- PYTEST ARGS]

Exits 1 on a missed failure.
"""
import argparse
import ast
import contextlib
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # this checkout, not the editable install

from tools.dep_map import environment, map_select, read_map  # noqa: E402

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


def spread(items: list, count: int) -> list:
    return items[::max(1, len(items) // count)][:count] if count else []


def mutants(path: Path, functions: int) -> dict[str, str]:
    """The module-level mutant, and up to ``functions`` single-function mutants spread over the file."""
    source = path.read_text(encoding="utf-8")
    lines = source.splitlines(keepends=True)
    tree = ast.parse(source)
    named = [(node.name, found) for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
             if (found := site(node)) is not None]

    def at(line, indent):
        return "".join([*lines[:line], " " * indent + FAULT + "\n", *lines[line:]])
    return {"<module>": at(*site(tree)),
            **{f"{name}@{line + 1}": at(line, indent) for name, (line, indent) in spread(named, functions)}}


def missed_modules(records: list[dict], count: int) -> list[str]:
    """Up to ``count`` files a missed name would load: inside a repository package, under no existing module."""
    found = set()
    for name in {name for record in records for name in record.get("missed", ())}:
        parts = name.split(".")
        prefixes = [Path(*parts[:i]) for i in range(1, len(parts) + 1)]
        if (REPO / parts[0] / "__init__.py").exists() and not any(
                (REPO / prefix).with_suffix(".py").exists() for prefix in prefixes):
            found.add(prefixes[-1].with_suffix(".py").as_posix())
    return spread(sorted(found), count)


def found_modules(records: list[dict], count: int) -> list[str]:
    """Up to ``count`` repository modules the records' `find_spec` probes found."""
    found = {where for record in records for where in record.get("specs", {}).values()
             if where.endswith(".py") and (REPO / where).is_file()}
    return spread(sorted(found), count)


def read_files(records: list[dict], count: int) -> list[str]:
    """Up to ``count`` non-Python repository files the records opened or stat'd."""
    found = {path for record in records for path in record.get("opened", {})
             if not path.endswith(".py") and (REPO / path).is_file()}
    return spread(sorted(found), count)


@contextlib.contextmanager
def applied(rel: str, content: bytes | None):
    """``rel`` holding ``content`` (created with its directories, or overwritten; None: removed), restored afterwards."""
    path = REPO / rel
    original = path.read_bytes() if path.exists() else None
    created = next((parent for parent in reversed(path.relative_to(REPO).parents) if not (REPO / parent).exists()),
                   None)
    if content is None:
        path.unlink()
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    try:
        yield
    finally:
        if original is not None:
            path.write_bytes(original)
        elif created is not None:
            shutil.rmtree(REPO / created)
        else:
            path.unlink()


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
    parser.add_argument("--files", nargs="*", default=[], help="source files to mutate (repository-relative)")
    parser.add_argument("--tests", nargs="+", required=True, help="test files to run under each mutant")
    parser.add_argument("--functions", type=int, default=4, help="single-function mutants per file")
    parser.add_argument("--missed", type=int, default=2, help="modules added at names the tests missed")
    parser.add_argument("--specs", type=int, default=2, help="modules the tests' find_spec probes found, removed")
    parser.add_argument("--data", type=int, default=2, help="files the tests read or stat'd, appended to")
    parser.add_argument("--workers", type=int, default=4, help="the map's recording --workers")
    parser.add_argument("pytest_args", nargs="*", help="after --: extra pytest arguments (e.g. -n 4 --dist loadfile)")
    args = parser.parse_args()
    dep_map = read_map(args.map)
    if dep_map["environment"] != environment(args.workers):
        sys.exit("the map's environment is not this one: every file would be selected")
    records = [dep_map["files"][test] for test in args.tests]
    cases = [(f"{rel} {where}", rel, text.encode()) for rel in args.files
             for where, text in mutants(REPO / rel, args.functions).items()]
    cases += [(f"added {rel}", rel, FAULT.encode() + b"\n") for rel in missed_modules(records, args.missed)]
    cases += [(f"removed {rel}", rel, None) for rel in found_modules(records, args.specs)]
    cases += [(f"appended to {rel}", rel, (REPO / rel).read_bytes() + b"\ndep-map mutant\n")
              for rel in read_files(records, args.data)]
    baseline = failing(args.tests, args.pytest_args)
    print(f"baseline failures (ignored): {sorted(baseline)}")
    missed = 0
    for label, rel, content in cases:
        with applied(rel, content):
            selected = map_select(dep_map, args.workers, REPO, sample=True)
            failed = failing(args.tests, args.pytest_args) - baseline
        miss = sorted(failed - selected.keys())
        missed += len(miss)
        print(f"{label}: {len(failed)} failing, {len(selected.keys() & set(args.tests))} of {len(args.tests)} "
              f"selected, missed {miss}")
    print(f"missed failures: {missed}")
    sys.exit(1 if missed else 0)


if __name__ == "__main__":
    main()
