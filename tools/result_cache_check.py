"""Checks of the test-result cache (`tests/result_cache.py`): can a reused pass hide a real failure?

    python tools/result_cache_check.py mutants --count N --seed S        # list generated mutants (JSON lines)
    python tools/result_cache_check.py mutate --store DIR --count N --seed S --batch B [pytest args...]
    python tools/result_cache_check.py isolate --store DIR --work DIR [--tests N] [pytest args...]
    python tools/result_cache_check.py estimate --store DIR --durations XML [--merges N]  # what edits would rerun

``mutate`` applies batches of generated mutants (one per file; an area, an operator kind and a site drawn uniformly: the
engine with its rules and tables, experiments, test helpers, test modules and conftest, data files) to a copy of the
working tree, runs every test for real in the normal order (``--verify all``; ``hits``: only the would-be hits' files,
an approximation of that order) against a copy of the records in ``--store``, and reports every hidden failure: a test
the cache would have reused that fails. One is a bug in the record; ``--break-records`` first clears the mutated files
from the records, so the check must fire. The records must come from a full run of the same tree with the same pytest
arguments.

``isolate`` records every test file again alone in a fresh process (and ``--tests`` sampled tests each alone): what a
test depends on when nothing ran before it must be within what the full run recorded for it, else state another test
left hid a dependency; and a test that passed in the full run must pass alone, else it needs state another test
leaves (order-dependent: a cached run that skips that test changes its outcome).
"""
import argparse
import ast
import itertools
import json
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA_SITES = 50
TARGETS = ("tensor_engine/**/*.py", "tests/*.py", "experiments/**/*.py")
SWAPS = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Div, ast.Div: ast.Mult, ast.FloorDiv: ast.Mod,
         ast.Mod: ast.FloorDiv, ast.Pow: ast.Mult, ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE,
         ast.GtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.In: ast.NotIn, ast.NotIn: ast.In,
         ast.Is: ast.IsNot, ast.IsNot: ast.Is, ast.And: ast.Or, ast.Or: ast.And}
VERIFY = re.compile(r"result cache verify: (\d+) hidden failures")
WOULD_BE = re.compile(r"result cache verify: (\d+) would-be hits ran for real")
# the R2 secret stays in the children's environment: it keys the variables' digests (a directory store is used)
OWN_VARIABLES = "RESULT_CACHE_"


def target_files() -> list[str]:
    files = {p.relative_to(ROOT).as_posix() for pattern in TARGETS for p in ROOT.glob(pattern)}
    return sorted(f for f in files if "__pycache__" not in f
                  and not f.startswith(("tests/result_", "tests/source_index", "tests/test_result_cache")))


def unmutable(tree) -> set[int]:
    """Constants a mutation must not touch: docstrings and the parts of f-strings."""
    found = {id(part) for node in ast.walk(tree) if isinstance(node, ast.JoinedStr) for part in ast.walk(node)}
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) and isinstance(body[0].value,
                                                                                          ast.Constant):
            found.add(id(body[0].value))
    return found


def sites(rel: str):
    """Every mutation of ``rel``: (line, column, end line, end column, replacement source, operator)."""
    source = (ROOT / rel).read_text()
    tree = ast.parse(source)
    skip = unmutable(tree)
    for node in ast.walk(tree):
        if not hasattr(node, "end_lineno"):
            continue
        found = mutated(node, skip)
        if found is not None:
            yield node.lineno, node.col_offset, node.end_lineno, node.end_col_offset, *found


def mutated(node, skip):
    """(``node``'s mutated source, the operator's kind), or None when no operator applies."""
    if isinstance(node, (ast.BinOp, ast.BoolOp, ast.Compare)):
        copy = ast.parse(ast.unparse(node), mode="eval").body
        if isinstance(copy, ast.Compare):
            if type(copy.ops[0]) not in SWAPS:
                return None
            copy.ops[0] = SWAPS[type(copy.ops[0])]()
        elif type(copy.op) in SWAPS:
            copy.op = SWAPS[type(copy.op)]()
        else:
            return None
        return f"({ast.unparse(copy)})", type(node).__name__
    if isinstance(node, ast.Constant) and id(node) not in skip:
        value = node.value
        if isinstance(value, bool):
            return repr(not value), "bool"
        if isinstance(value, int):
            return repr(value + 1), "int"
        if isinstance(value, float):
            return repr(value * 1.5 if value else 1.0), "float"
        if isinstance(value, str) and value:
            return repr(value + "_"), "str"
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return f"({ast.unparse(node.operand)})", "not"
    if isinstance(node, ast.Return) and node.value is not None:
        return "return None", "return"
    return None


def data_sites(rel: str):
    """Mutations of a data file the tests read: one of its first ``DATA_SITES`` digits, incremented."""
    for number, line in enumerate((ROOT / rel).read_text().splitlines(), 1):
        for column, char in enumerate(line):
            if char.isdigit():
                yield number, len(line[:column].encode()), number, len(line[:column + 1].encode()), \
                    str((int(char) + 1) % 10), "data"


def data_files() -> list[str]:
    listed = subprocess.run(["git", "ls-files", "tensor_engine", "tests"], cwd=ROOT, check=True,
                            capture_output=True, text=True).stdout.split()
    return [rel for rel in listed if rel.endswith((".json", ".txt"))]


def area(rel: str) -> str:
    name = Path(rel).name
    if not rel.endswith(".py"):
        return "data"
    if rel.startswith("tests/"):
        return "test modules" if name.startswith("test_") or name == "conftest.py" else "test helpers"
    return rel.split("/")[0]


def generate(count: int, seed: int) -> list[dict]:
    """``count`` mutants: an area (engine, experiments, test helpers, test modules, data), then an operator kind, then a
    site, each drawn uniformly (string constants and test modules alone outnumber the rest)."""
    sites_by: dict[str, dict[str, list]] = {}
    for rel in target_files():
        for site in sites(rel):
            sites_by.setdefault(area(rel), {}).setdefault(site[-1], []).append((rel, *site))
    for rel in data_files():
        sites_by.setdefault("data", {}).setdefault("data", []).extend(
            (rel, *site) for site in itertools.islice(data_sites(rel), DATA_SITES))
    total = sum(len(found) for kinds in sites_by.values() for found in kinds.values())
    if count > total:
        raise ValueError(f"only {total} mutation sites")
    rng, chosen = random.Random(seed), []
    while len(chosen) < count:
        kinds = sites_by[rng.choice(sorted(sites_by))]
        site = rng.choice(kinds[rng.choice(sorted(kinds))])
        if site not in chosen:
            chosen.append(site)
    keys = ("file", "line", "col", "end_line", "end_col", "replacement", "kind")
    return [dict(zip(keys, m)) for m in chosen]


def apply(tree: Path, mutants) -> None:
    """Write ``mutants`` (at most one per file) into the copy ``tree``."""
    for mutant in mutants:
        path = tree / mutant["file"]
        lines = path.read_text().splitlines(keepends=True)
        start = sum(len(l) for l in lines[:mutant["line"] - 1]) + len(
            lines[mutant["line"] - 1].encode()[:mutant["col"]].decode())
        end = sum(len(l) for l in lines[:mutant["end_line"] - 1]) + len(
            lines[mutant["end_line"] - 1].encode()[:mutant["end_col"]].decode())
        text = "".join(lines)
        path.write_text(text[:start] + mutant["replacement"] + text[end:])


def batches(mutants, size):
    """Groups of at most ``size`` mutants, each in a distinct file."""
    pending = list(mutants)
    while pending:
        batch, files = [], set()
        for mutant in list(pending):
            if mutant["file"] not in files and len(batch) < size:
                batch.append(mutant)
                files.add(mutant["file"])
                pending.remove(mutant)
        yield batch


def copy_tree(destination: Path) -> Path:
    """A copy of the working tree's tracked and untracked files (no .git, no caches)."""
    if destination.exists():
        shutil.rmtree(destination)
    listed = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, check=True,
                            capture_output=True, text=True).stdout.split()
    for rel in listed:
        source = ROOT / rel
        if source.is_file():
            target = destination / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    return destination


def mutate(args, pytest_args) -> int:
    mutants = generate(args.count, args.seed)
    total_hidden = checking = 0
    batch_list = list(batches(mutants, args.batch))
    for number, batch in enumerate(batch_list):
        work = Path(args.work)
        tree = copy_tree(work / "tree")
        apply(tree, batch)
        store = work / "store"      # the verify run stores its own records: never into the base records
        if store.exists():
            shutil.rmtree(store)
        shutil.copytree(args.store, store)
        if args.break_records:      # the detector must fire: records that miss the mutated files
            break_records(store, {mutant["file"] for mutant in batch})
        env = {k: v for k, v in os.environ.items() if not k.startswith(OWN_VARIABLES)}
        env["RESULT_CACHE_STORE"] = str(store)
        decided = sum(value == "hit" for value in estimate_tree(tree, str(store)).values())
        done = subprocess.run([sys.executable, "-m", "pytest", "--result-cache-verify", args.verify,
                               "-p", "no:cacheprovider", "--basetemp", str(work / "basetemp"), *pytest_args],
                              cwd=tree, env=env, capture_output=True, text=True)
        found = VERIFY.search(done.stdout)
        hidden = [line.strip() for line in done.stdout.splitlines() if line.strip().startswith("HIDDEN ")]
        failed = [line for line in done.stdout.splitlines() if line.startswith(("FAILED ", "ERROR "))]
        summary = done.stdout.strip().splitlines()[-1] if done.stdout.strip() else done.stderr[-500:]
        would_be = int(hit[1]) if (hit := WOULD_BE.search(done.stdout)) else 0
        print(json.dumps({"batch": number, "mutants": batch, "hidden": hidden, "failed": len(failed),
                          "would-be hits": would_be, "summary": summary, "verified": found is not None}), flush=True)
        if "during collection" in done.stdout:     # a mutant broke a file's collection: the batch runs nothing
            continue
        if found is None or decided and not would_be:
            # no verify line, or the records decide hits the run did not see (it read none: another environment key)
            print(done.stdout[-3000:], done.stderr[-3000:], file=sys.stderr)
            return 2
        total_hidden += int(found.group(1))
        checking += would_be > 0
    # a batch without a would-be hit checks nothing (a mutant every reusable test depends on): all such fails
    print(json.dumps({"mutants": len(mutants), "batches": len(batch_list), "batches checking": checking,
                      "hidden failures": total_hidden}))
    return 1 if total_hidden else 2 if not checking else 0


def break_records(store: Path, files: set[str]) -> None:
    """Clear every record's pieces of ``files`` (a deliberately broken record)."""
    import numpy as np
    from tests import result_blob
    for blob in store.rglob("*.npz"):
        segments = result_blob.load(blob.read_bytes())
        for segment in segments:
            mask = np.packbits(np.array([key[1] in files for key in segment.keys] or [False]), bitorder="little")
            segment.bits &= ~mask[:segment.bits.shape[1]]
        blob.write_bytes(result_blob.dump({}, segments))


def pieces_by_test(store: Path) -> dict[str, set]:
    """Node id -> its recorded pieces (key and hash), over every blob in ``store``."""
    import numpy as np
    from tests import result_blob
    found = {}
    for blob in store.rglob("*.npz"):
        for segment in result_blob.load(blob.read_bytes()):
            table = list(zip(segment.keys, segment.hashes))
            for row, nodeid in enumerate(segment.nodeids):
                if segment.outcomes[row] == "passed":
                    bits = np.flatnonzero(np.unpackbits(segment.bits[row], bitorder="little")[:len(table)])
                    found[nodeid] = {table[i] for i in bits}
    return found


def isolate(args, pytest_args) -> int:
    from concurrent.futures import ThreadPoolExecutor
    full = pieces_by_test(Path(args.store))
    files = sorted({nodeid.split("::")[0] for nodeid in full})
    sampled = random.Random(args.seed).sample(sorted(full), min(args.tests, len(full)))
    work = Path(args.work)
    (work / "bt").mkdir(parents=True, exist_ok=True)     # pytest makes a base temp, not its parent
    env = {k: v for k, v in os.environ.items() if not k.startswith(OWN_VARIABLES)}

    def alone(number_target):
        number, target = number_target
        store, report = work / "stores" / str(number), work / "reports" / f"{number}.xml"
        if not report.is_file():        # a rerun resumes: a target run before is not run again
            subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",  # an empty store: all record
                            "--basetemp", str(work / "bt" / str(number)), f"--junitxml={report}", *pytest_args,
                            target], cwd=ROOT, env={**env, "RESULT_CACHE_STORE": str(store)}, capture_output=True)
        return target, pieces_by_test(store), outcomes(report)

    missing, unlike = {}, {}
    with ThreadPoolExecutor(args.jobs) as pool:
        for target, recorded, alone_outcomes in pool.map(alone, enumerate([*files, *sampled])):
            for nodeid, pieces in recorded.items():
                if nodeid in full and (extra := pieces - full[nodeid]):
                    missing[f"{nodeid} (alone: {target})"] = sorted(str(key) for key, _ in extra)[:5]
            expected = [n for n in full if n == target or n.split("::")[0] == target]
            for nodeid in expected:     # it passed in the full run: alone it passes too, or it needs another's state
                if alone_outcomes.get(nodeid) != "passed":
                    unlike[f"{nodeid} (alone: {target})"] = alone_outcomes.get(nodeid, "missing")
            print(json.dumps({"target": target, "tests": len(recorded)}), flush=True)
    for nodeid, extra in missing.items():
        print(json.dumps({"incomplete": nodeid, "missing": extra}))
    for nodeid, outcome in unlike.items():
        print(json.dumps({"passes only after other tests": nodeid, "alone": outcome}))
    print(json.dumps({"files": len(files), "tests alone": len(sampled), "incomplete records": len(missing),
                      "passing only after other tests": len(unlike)}))
    return 1 if missing or unlike else 0


def outcomes(report: Path) -> dict[str, str]:
    """Node id -> passed / failed / skipped, from a junit XML (none when the run made no report)."""
    import xml.etree.ElementTree as ET
    if not report.is_file():
        return {}
    found = {}
    for case in ET.parse(report).iter("testcase"):
        nodeid = nodeid_of(case)
        found[nodeid] = ("failed" if case.find("failure") is not None or case.find("error") is not None
                         else "skipped" if case.find("skipped") is not None else "passed")
    return found


def nodeid_of(case) -> str:
    parts = case.get("classname", "").split(".")
    module = next(i for i in range(len(parts), 0, -1) if (ROOT / Path(*parts[:i])).with_suffix(".py").is_file())
    return "/".join(parts[:module]) + ".py::" + "::".join([*parts[module:], case.get("name")])


SYNTHETIC = {      # edit class -> (file, function) whose body gets one more statement; docs: a line appended
    "docs only": None,
    "one test": ("tests/test_liveness.py", "test_invariance_rules_are_unions_of_single_kinds"),
    "one primitive's rule": ("tensor_engine/primitives/rope.py", "capture_law"),
    "solver core": ("tensor_engine/solve.py", "_sweep"),
}


def touch_function(tree: Path, rel: str, name: str | None) -> str:
    """Append ``pass`` to the body of function ``name`` (default: the file's first function) in ``tree``."""
    path = tree / rel
    lines = path.read_text().splitlines(keepends=True)
    node = next(n for n in ast.walk(ast.parse("".join(lines))) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                and (name is None or n.name == name))
    indent = lines[node.body[-1].lineno - 1][:node.body[-1].col_offset]
    lines.insert(node.end_lineno, f"{indent}pass\n")
    path.write_text("".join(lines))
    return node.name


def edit(tree: Path, label: str) -> None:
    """Make the synthetic edit ``label`` (`SYNTHETIC`) in ``tree``."""
    if SYNTHETIC[label] is None:
        for rel in ("README.md", "docs/todo.md"):
            with open(tree / rel, "a") as handle:
                handle.write("\nAn added line.\n")
    else:
        touch_function(tree, *SYNTHETIC[label])


def durations(xml: str) -> dict[str, float]:
    """Node id -> seconds, from a junit XML of the recorded run."""
    import xml.etree.ElementTree as ET
    found = {}
    for case in ET.parse(xml).iter("testcase"):
        nodeid = nodeid_of(case)
        found[nodeid] = found.get(nodeid, 0.0) + float(case.get("time", 0))
    return found


def decisions(store: str) -> dict[str, str]:
    """The decisions of the newest blobs in ``store`` for the tree ``RESULT_CACHE_ROOT`` names."""
    from tests import result_blob
    newest = max(Path(store).rglob("*.npz"), key=lambda p: p.stat().st_mtime)
    blobs = sorted(newest.parent.glob("*.npz"), key=lambda p: p.stat().st_mtime, reverse=True)[:3]
    return result_blob.decide([s for blob in blobs for s in result_blob.load(blob.read_bytes())])[0]


def estimate_tree(tree: Path, store: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(OWN_VARIABLES)}
    env["RESULT_CACHE_ROOT"] = str(tree)
    done = subprocess.run([sys.executable, str(ROOT / "tools" / "result_cache_check.py"), "decisions", "--store",
                           store], env=env, capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


def estimate(args) -> int:
    seconds = durations(args.durations)
    total = sum(seconds.values())
    cases = {}
    for label in SYNTHETIC:
        tree = copy_tree(Path(args.work) / "tree")
        edit(tree, label)
        cases[label] = estimate_tree(tree, args.store)
    merges = subprocess.run(["git", "rev-list", "--first-parent", f"-{args.merges}", "origin/master"], cwd=ROOT,
                            check=True, capture_output=True, text=True).stdout.split()
    for commit in merges:
        tree = copy_tree(Path(args.work) / "tree")
        patch = subprocess.run(["git", "diff", "--binary", f"{commit}^1", commit], cwd=ROOT, check=True,
                               capture_output=True).stdout
        applied = subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], cwd=tree, input=patch,
                                 capture_output=True)
        title = subprocess.run(["git", "log", "-1", "--format=%h %s", commit], cwd=ROOT, check=True,
                               capture_output=True, text=True).stdout.strip()[:70]
        cases[title] = estimate_tree(tree, args.store) if applied.returncode == 0 else None
    for label, decided in cases.items():
        if decided is None:
            print(json.dumps({"edit": label, "applies": False}))
            continue
        rerun = [n for n, v in decided.items() if v != "hit"]
        print(json.dumps({"edit": label, "tests": len(decided), "rerun": len(rerun),
                          "rerun seconds": round(sum(seconds.get(n, 0.0) for n in rerun)),
                          "recorded seconds": round(total)}), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("mutants")
    run = sub.add_parser("mutate")
    for command in (listing, run):
        command.add_argument("--count", type=int, required=True)
        command.add_argument("--seed", type=int, default=0)
    run.add_argument("--store", required=True)
    run.add_argument("--batch", type=int, default=10)
    run.add_argument("--verify", choices=("all", "hits"), default="all",
                     help="run every test, or only the would-be hits' files (cheaper; an approximation: the tests "
                          "before each in its worker differ from a full ordered run)")
    run.add_argument("--work", required=True, help="a scratch directory for the mutated copy")
    run.add_argument("--break-records", action="store_true", help="clear the mutated files from the records first")
    estimated = sub.add_parser("estimate")
    estimated.add_argument("--store", required=True)
    estimated.add_argument("--durations", required=True, help="the junit XML of the recorded run")
    estimated.add_argument("--merges", type=int, default=20)
    estimated.add_argument("--work", required=True)
    sub.add_parser("decisions").add_argument("--store", required=True)
    edited = sub.add_parser("edit", help="make a synthetic edit in a tree (for timed runs)")
    edited.add_argument("--tree", required=True)
    edited.add_argument("label", choices=SYNTHETIC)
    isolated = sub.add_parser("isolate")
    isolated.add_argument("--store", required=True)
    isolated.add_argument("--work", required=True)
    isolated.add_argument("--tests", type=int, default=0)
    isolated.add_argument("--seed", type=int, default=0)
    isolated.add_argument("--jobs", type=int, default=4)
    args, rest = parser.parse_known_args()
    if args.command == "edit":
        edit(Path(args.tree), args.label)
        return 0
    if args.command == "decisions":
        print(json.dumps(decisions(args.store)))
        return 0
    if args.command == "estimate":
        return estimate(args)
    if args.command == "isolate":
        return isolate(args, rest)
    if args.command == "mutants":
        for mutant in generate(args.count, args.seed):
            print(json.dumps(mutant))
        return 0
    return mutate(args, rest)


if __name__ == "__main__":
    sys.exit(main())
