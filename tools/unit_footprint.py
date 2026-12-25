"""Prototype: what a scheduling unit executes, by function, and which units a diff then reaches.

    UNIT_FOOTPRINT=DIR python -m pytest -p tools.unit_footprint -n 4 --dist loadfile ... [files]     # record
    python tools/unit_footprint.py DIR [--since DATE] [--batch N ...]                             # evaluate on history

Recording (in each worker, `sys.monitoring`): every repository function, class body and module body a unit starts is
recorded once (the event is disabled after its first firing and restarted at the next unit, so the cost is one call
per function per unit). A unit that starts a process is marked ``children``: its children are not traced. The
derivation cache shared between workers (`tests/derive_cache.py`) is switched off, as a unit reading a derivation
another worker computed would record none of the engine's functions.

Evaluation: for each master commit since DATE (and each run of N consecutive commits, a train), the functions whose
definition changed (`ast`: a function without its nested definitions; a class or module body without its functions'
bodies) and every other changed file. A unit is reached when it started a changed function or
anything defined inside a changed function, class body or module body, when it marks ``children`` and any Python
file changed, or when its own file changed. Non-Python files reach every unit (reads are not recorded here;
`tests/read_stamp.py` has them).

Limits, each of which makes a unit look unreached when it is not: a value an earlier unit of the same worker memoised
(a `functools.cache`, a cached property on a module constant) is read without its function starting, so a sound
record needs a process per unit or memo-aware tracing; a footprint taken at this checkout is compared with older
commits' functions by name.
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
TOOL = 4       # a free `sys.monitoring` tool id


class Footprint:
    """A worker's recorder: one JSON line per finished unit in ``DIR/<worker>.jsonl``."""

    def __init__(self, directory: str):
        from tests import derive_cache
        derive_cache.MIN_SECONDS = float("inf")     # every derivation runs where it is asked
        Path(directory).mkdir(parents=True, exist_ok=True)
        self.out = open(Path(directory, f"{os.environ.get('PYTEST_XDIST_WORKER', 'main')}.jsonl"), "a")
        self.unit, self.started, self.children = None, set(), False
        self.root = str(REPO) + os.sep
        monitoring = sys.monitoring
        monitoring.use_tool_id(TOOL, "unit footprint")
        monitoring.register_callback(TOOL, monitoring.events.PY_START, self.start)
        monitoring.set_events(TOOL, monitoring.events.PY_START)
        sys.addaudithook(self.audit)

    def start(self, code, offset):
        if code.co_filename.startswith(self.root):
            self.started.add((code.co_filename[len(self.root):], code.co_qualname))
        return sys.monitoring.DISABLE

    def audit(self, event, args):
        if event in ("subprocess.Popen", "os.posix_spawn", "os.exec", "os.fork"):
            self.children = True

    def flush(self):
        if self.unit is not None:
            self.out.write(json.dumps({"unit": self.unit, "children": self.children,
                                       "started": sorted(self.started)}) + "\n")
            self.out.flush()

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_protocol(self, item, nextitem):
        from tests.schedule import unit_of
        if (unit := unit_of(item.nodeid)) != self.unit:
            self.flush()
            self.unit, self.started, self.children = unit, set(), False
            sys.monitoring.restart_events()
        return (yield)

    def pytest_sessionfinish(self, session):
        self.flush()
        self.out.close()


def pytest_configure(config):
    if os.environ.get("UNIT_FOOTPRINT") and (hasattr(config, "workerinput") or not config.getoption("numprocesses", 0)):
        config.pluginmanager.register(Footprint(os.environ["UNIT_FOOTPRINT"]), "unit footprint")


# ----- evaluation ------------------------------------------------------------------------------------------------

def definitions(source: str) -> dict[str, str]:
    """Qualified name -> the definition's own code: a function without its nested functions and classes; a class or
    the module (``<module>``) without its functions' bodies (their signatures and decorators stay)."""
    out = {}

    def own(node, qualname, body_of_function):
        parts = []
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = f"{qualname}.{child.name}" if qualname else child.name
                inner = name + ".<locals>" if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else name
                own(child, inner, isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)))
                head = ast.dump(child.args) if hasattr(child, "args") else ast.dump(ast.Tuple(child.bases))
                parts.append(f"def {child.name} {head} {[ast.dump(d) for d in child.decorator_list]}")
            else:
                parts.append(ast.dump(child))
        out[qualname.removesuffix(".<locals>") or "<module>"] = "\n".join(parts)

    try:
        own(ast.parse(source), "", False)
    except SyntaxError:
        return {"<module>": source}
    return out


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True, text=True).stdout


def show(rev: str, path: str) -> str | None:
    done = subprocess.run(["git", "show", f"{rev}:{path}"], cwd=REPO, capture_output=True, text=True)
    return done.stdout if done.returncode == 0 else None


def changed(base: str, head: str) -> tuple[set[tuple[str, str]], set[str], bool]:
    """Between two revisions: the (file, qualified name) definitions that changed (``<module>`` and class bodies
    included), the Python files touched, and whether a file that is not Python source or documentation changed."""
    moved, files, other = set(), set(), False
    for path in git("diff", "--name-only", base, head).splitlines():
        if not path.endswith(".py"):
            other |= not path.startswith("docs/") and not path.endswith(".md")
            continue
        files.add(path)
        before, after = (definitions(text) if (text := show(rev, path)) is not None else {} for rev in (base, head))
        moved |= {(path, name) for name in before.keys() | after.keys() if before.get(name) != after.get(name)}
    return moved, files, other


def enclosing(qualname: str) -> list[str]:
    """The definitions whose own code a started code object belongs to or was built by: itself, each enclosing
    function and class, and its module's body."""
    parts, names = qualname.split("."), ["<module>"]
    for i, part in enumerate(parts):
        if part != "<locals>" and not part.startswith("<"):
            names.append(".".join(parts[:i + 1]))
    return names


def reached(unit: dict, moved: set, files: set, other: bool) -> bool:
    from tests.schedule import file_of
    if other or file_of(unit["unit"]) in files or (unit["children"] and files):
        return True
    return any((path, name) in moved for path, qualname in unit["started"] if path in files
               for name in enclosing(qualname))


def evaluate(directory: Path, since: str, batches: list[int]) -> str:
    from tests import schedule
    units = [json.loads(line) for path in sorted(directory.glob("*.jsonl")) for line in path.read_text().splitlines()]
    rows = schedule.read(schedule.FILE_TIMES)["seconds"]
    weight = {unit["unit"]: rows.get(unit["unit"], [1.0])[0] for unit in units}
    total = sum(weight.values())
    commits = git("log", f"--since={since}", "--first-parent", "--reverse", "--format=%H", "HEAD").split()
    out = [f"{len(units)} units ({sum(u['children'] for u in units)} start a process), {total:,.0f} row seconds; "
           f"{len(commits)} commits since {since}"]
    for batch in batches:
        shares, whole = [], 0
        for i in range(0, len(commits) - batch + 1, batch):
            moved, files, other = changed(f"{commits[i]}~1", commits[i + batch - 1])
            hit = sum(weight[unit["unit"]] for unit in units if reached(unit, moved, files, other))
            shares.append(hit / total)
            whole += hit == total
        shares.sort()
        out.append(f"trains of {batch:>2}: {len(shares):>3} trains; share of the units' seconds reached: mean "
                   f"{sum(shares) / len(shares):.0%}, median {shares[len(shares) // 2]:.0%}, "
                   f"trains reaching everything {whole}, reaching under half {sum(s < 0.5 for s in shares)}")
    return "\n".join(out)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--since", default="2026-12-16")
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 5, 10])
    args = ap.parse_args()
    print(evaluate(args.directory, args.since, args.batch))
    return 0


if __name__ == "__main__":
    sys.exit(main())
