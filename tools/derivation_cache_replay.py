"""History replay for the persistent derivation cache (docs/research/engine_speed.md, "Persistent derivation cache",
acceptance gate 2).

Replays the measured window backwards from the branch head, cache included: state 0 is the head, state k is state k-1
with the k-th newest window commit's engine changes reverted, so neighbouring states differ by one real historic change.
A revert that conflicts is recorded, leaves the state as it was, and every older state also lacks that change. Each
state derives a rotation of the grid (graph i with optimizer i mod 5) through the cache, all states sharing one store.
Every hit is re-derived in a fresh process at that state with the cache off and must match it (the canonical digest of
its inputs and derivation, `encoding.canonical`, and the rendered grid text). Each state builds its own compiled Lean
core (`tools/build_core.py`); a state before the core, or whose build fails, runs the engine's stated no-core path and
is counted apart.

    python tools/derivation_cache_replay.py --work DIR [--limit N] [--start K] [--jobs J] [--store DIR] [--log FILE]

Exits non-zero on a hit that differs from its fresh derivation, a worker that lost cases, or a cache error."""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATHS = ["tensor_engine", "formal", "pyproject.toml", "setup.py", "setup.cfg"]
# newest first; the cutoff is an instant (midnight in the commits' own zone), so the window is one in every time zone
WINDOW = ["log", "--first-parent", "--since=2026-11-22T00:00:00+05:30", "--format=%H", "2808cff", "--", *PATHS]


def _git(*args: str, cwd: Path = ROOT, stdin: str | None = None, check: bool = True) -> subprocess.CompletedProcess:
    done = subprocess.run(["git", *args], cwd=cwd, input=stdin, capture_output=True, text=True)
    if check and done.returncode:
        raise RuntimeError(f"git {' '.join(args)}: {done.stderr.strip()}")
    return done


# ---------------------------------------------------------------------------------------------------------------------
# worker: runs inside a subprocess whose import path is the worktree at one commit
# ---------------------------------------------------------------------------------------------------------------------

def _emit(record: dict) -> None:
    print(json.dumps(record), flush=True)


def _grid():
    from tests.derivation_grid import GRAPHS, OPTIMIZERS, RULE_SETTINGS, format_derivation_case
    optimizers = list(OPTIMIZERS)
    cases = [(graph, optimizers[i % len(optimizers)]) for i, graph in enumerate(GRAPHS)]
    return GRAPHS, OPTIMIZERS, RULE_SETTINGS, format_derivation_case, cases


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def _digest(result, graph, optimizer) -> str:
    """`encoding.canonical` of the derive's inputs (as it left them) and result."""
    from tensor_engine import derive_for
    from tensor_engine.encoding import Unencodable, canonical
    from tensor_engine.fingerprint import Unhashable
    bound = inspect.signature(derive_for).bind(graph, optimizer)
    bound.apply_defaults()
    try:
        return canonical(bound.arguments, result).hex()[:16]
    except (Unhashable, Unencodable) as error:
        return f"unencodable: {error}"


def _text_digest(result, label, optimizer, settings, render) -> str:
    from tensor_engine import parameterize
    try:
        return _sha(render(label, result, (parameterize(result, optimizer, g, ts) for g, ts in settings)).encode())
    except Exception as error:
        return f"render raised: {type(error).__name__}: {error}"


def _worker_case(graph: str, optimizer: str, cached: bool) -> dict:
    from tensor_engine import derivation_cache, derive_for
    graphs, optimizers, settings, render, _ = _grid()
    built, opt = graphs[graph](), optimizers[optimizer]
    record = {"case": f"{graph}/{optimizer}"}
    start = time.perf_counter()
    try:
        if cached:
            result, outcome = derivation_cache.run(derive_for, built, opt)
        else:
            result, outcome = derive_for(built, opt), "fresh"
    except Exception as error:
        traceback.print_exc()
        text = f"{type(error).__name__}: {error}"
        kind = "cache error" if text.split(": ", 1)[-1].startswith("derivation cache:") else "raised"
        return record | {"outcome": f"{kind}: {text}", "seconds": time.perf_counter() - start}
    record |= {"outcome": outcome, "seconds": time.perf_counter() - start}
    if outcome == "hit" or not cached:
        record["digest"] = _digest(result, built, opt)
        record["text"] = _text_digest(result, f"{graph} / {optimizer}", opt, settings, render)
    return record


def _core_loaded() -> bool:
    try:
        from tensor_engine import core
    except ImportError:         # a state before the verified core
        return False
    return core.available()


def _isolate() -> None:
    """Drop import finders that resolve the engine outside the state's checkout (an editable install maps modules missing
    from an old state to the live one)."""
    root = os.getcwd() + os.sep
    sys.meta_path[:] = [finder for finder in sys.meta_path if not hasattr(finder, "find_spec")
                        or not (spec := finder.find_spec("tensor_engine", None)) or not spec.origin
                        or spec.origin.startswith(root)]


def _foreign() -> list[str]:
    root = os.getcwd() + os.sep
    return sorted(name for name, module in sys.modules.items() if name.split(".")[0] == "tensor_engine"
                  and getattr(module, "__file__", None) and not module.__file__.startswith(root))


def _worker(mode: str, index: int, jobs: int, case: str | None) -> None:
    _isolate()
    import tensor_engine
    try:
        *_, cases = _grid()
    except Exception as error:
        _emit({"root": tensor_engine.__file__, "grid_error": f"{type(error).__name__}: {error}"})
        return
    mine = [c for i, c in enumerate(cases) if i % jobs == index] if case is None else [tuple(case.split("/"))]
    _emit({"root": tensor_engine.__file__, "core": _core_loaded(), "cases": [f"{g}/{o}" for g, o in mine]})
    for graph, optimizer in mine:
        _emit(_worker_case(graph, optimizer, cached=mode == "run"))
    if foreign := _foreign():
        raise SystemExit(f"engine modules imported from outside the state's checkout: {', '.join(foreign)}")


# ---------------------------------------------------------------------------------------------------------------------
# orchestrator
# ---------------------------------------------------------------------------------------------------------------------

def _spawn(worktree: Path, store: Path, scratch: Path, name: str, mode: str, *extra: str) -> subprocess.Popen:
    env = {**os.environ, "PYTHONHASHSEED": "0", "PYTHONPATH": str(worktree),
           "TE_DERIVATION_CACHE": str(store) if mode == "run" else "off"}
    command = [sys.executable, "-P", str(Path(__file__).resolve()), "--worker", mode, *extra]
    return subprocess.Popen(command, cwd=worktree, env=env, text=True, stdout=open(scratch / f"{name}.out", "w"),
                            stderr=open(scratch / f"{name}.err", "w"))


def _collect(process: subprocess.Popen, scratch: Path, name: str, timeout: float) -> tuple[list[dict], str]:
    try:
        process.wait(timeout)
        status = "" if process.returncode == 0 else f"worker exited {process.returncode}"
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        status = f"worker timed out after {timeout:.0f} s"
    lines = [line for line in (scratch / f"{name}.out").read_text().splitlines() if line.startswith("{")]
    tail = (scratch / f"{name}.err").read_text().strip().splitlines()[-3:]
    return [json.loads(line) for line in lines], (status + " " + " | ".join(tail)).strip() if status else ""


def _revert(worktree: Path, commit: str) -> str | None:
    """Revert the commit's engine changes in the worktree and commit the state; the reason it conflicts, or None."""
    patch = _git("diff", "--full-index", f"{commit}^1", commit, "--", *PATHS).stdout
    done = _git("apply", "-R", "--3way", "--whitespace=nowarn", "-", cwd=worktree, stdin=patch, check=False)
    if done.returncode:
        _git("reset", "--hard", "-q", cwd=worktree)
        files = re.findall(r"'([^']+)' with conflicts|error: (\S+): (?:does not exist|patch does not apply)",
                           done.stderr)
        return "revert conflicts: " + (" ".join(a or b for a, b in files) or done.stderr.strip().splitlines()[-1])
    _git("add", "-A", cwd=worktree)
    _git("-c", "user.name=replay", "-c", "user.email=replay@localhost", "commit", "-q", "--allow-empty", "--no-verify",
         "-m", f"revert {commit}", cwd=worktree)
    return None


def _build_core(worktree: Path) -> str | None:
    """Build the state's compiled Lean core; why it could not be (a state before the core has none to build), or
    None."""
    if not (worktree / "tensor_engine" / "core.py").exists():
        return "this state predates the verified core"
    try:
        done = subprocess.run([sys.executable, str(worktree / "tools" / "build_core.py")], cwd=worktree,
                              capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired:
        return "the core build timed out (30 min)"
    return None if done.returncode == 0 else "the core build failed: " + " | ".join(
        (done.stderr or done.stdout).strip().splitlines()[-3:])


def _run_state(commit: str, state: int, unreverted: int, worktree: Path, store: Path, scratch: Path, jobs: int,
               timeout: float) -> list[dict]:
    _git("clean", "-fdxq", cwd=worktree)
    unbuilt = _build_core(worktree)
    workers = [_spawn(worktree, store, scratch, f"run{j}", "run", "--slice", f"{j}/{jobs}") for j in range(jobs)]
    runs, lost = [], []
    for j, process in enumerate(workers):
        records, problem = _collect(process, scratch, f"run{j}", timeout)
        head, cases = (records[0] if records else {}), records[1:]
        if "grid_error" in head:
            runs.append((j, head, []))
        elif not head or head["root"].startswith(str(worktree) + os.sep):
            runs.append((j, head, cases))
        else:
            raise SystemExit(f"worker imported {head['root']}, not the worktree {worktree}")
        if problem:
            lost.append((j, problem))
    errors = {h["grid_error"] for _, h, _ in runs if "grid_error" in h}
    if len(errors) and all("grid_error" in h for _, h, _ in runs):
        return [{"commit": commit, "state": state, "skipped": f"grid unavailable: {sorted(errors)[0]}"}]
    problems = dict(lost)
    out = []
    for j, head, cases in runs:
        done = {c["case"] for c in cases}
        if not head:
            out.append({"commit": commit, "state": state, "case": f"worker {j}",
                        "outcome": f"lost: {problems.get(j, 'no output')}"})
        out += [{"commit": commit, "state": state, "unreverted": unreverted, "core": head.get("core"),
                 "core_unbuilt": unbuilt, **c} for c in cases]
        out += [{"commit": commit, "state": state, "case": c, "outcome": f"lost: {problems.get(j, 'no record')}"}
                for c in head.get("cases", []) if c not in done]
    _compare_hits(out, commit, worktree, scratch, jobs, timeout)
    return out


def _compare_hits(records: list[dict], commit: str, worktree: Path, scratch: Path, jobs: int, timeout: float) -> None:
    hits = [r for r in records if r.get("outcome") == "hit"]

    def fresh(record: dict) -> dict:
        name = "fresh-" + record["case"].replace("/", "-")
        process = _spawn(worktree, scratch, scratch, name, "fresh", "--case", record["case"])
        found, problem = _collect(process, scratch, name, timeout)
        return (found[-1] if len(found) > 1 else {}) | ({"problem": problem} if problem else {})

    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        for record, again in zip(hits, pool.map(fresh, hits), strict=True):
            record["fresh_seconds"] = again.get("seconds")
            record["digest_equal"] = "digest" in again and again["digest"] == record["digest"] and not (
                record["digest"].startswith("unencodable"))
            record["text_equal"] = "text" in again and again["text"] == record["text"]
            record["equal"] = record["digest_equal"] and record["text_equal"]
            if not record["equal"]:
                record["fresh"] = {k: again.get(k) for k in ("outcome", "problem", "digest", "text")}


def _read_log(log: Path) -> list[dict]:
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def _channel(outcome: str) -> str:
    first = outcome.split("missed: ", 1)[1].split("; missed: ")[0]
    return re.split(r"[ :]", first, maxsplit=1)[0]


def summarize(records: list[dict], found: int) -> tuple[str, bool]:
    skipped = [r for r in records if "skipped" in r]
    cases = [r for r in records if "case" in r]
    kinds = collections.Counter()
    channels = collections.Counter()
    failures = []
    for r in cases:
        outcome = r["outcome"]
        if outcome == "hit":
            kinds["hit"] += 1
        elif outcome.startswith("stored"):
            kinds["stored"] += 1
            channels[_channel(outcome) if "missed: " in outcome else "(no earlier entry)"] += 1
        else:
            kinds[outcome.split(":", 1)[0]] += 1
        if r.get("equal") is False or outcome.startswith(("lost", "cache error")):
            failures.append(r)
    states = len({r["commit"] for r in cases})
    coreless = {r["commit"]: r.get("core_unbuilt") or "not loaded" for r in cases if not r.get("core")}
    lines = [f"commits in window: {found}; states run: {states}; skipped states: {len(skipped)}",
             f"states with the compiled Lean core: {states - len(coreless)}; without (stated no-core path): "
             f"{len(coreless)}",
             f"cases: {len(cases)}; hits: {kinds['hit']}; stored: {kinds['stored']}; "
             f"raised: {kinds['raised']}; other outcomes: "
             f"{ {k: v for k, v in kinds.items() if k not in ('hit', 'stored', 'raised')} }"]
    lines += [f"  skipped {r['commit'][:8]}: {r['skipped']}" for r in skipped]
    lines += [f"  no core at {commit[:8]}: {why}" for commit, why in coreless.items()]
    lines += [f"  stored after a miss on {c}: {n}" for c, n in channels.most_common()]
    lines += [f"FAILURE {r['commit'][:8]} {r['case']}: {r['outcome']} "
              f"digest_equal={r.get('digest_equal')} text_equal={r.get('text_equal')} {r.get('fresh', '')}"
              for r in failures]
    lines.append(f"failures: {len(failures)}")
    return "\n".join(lines), bool(failures)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--worker", choices=("run", "fresh"), help=argparse.SUPPRESS)
    parser.add_argument("--slice", default="0/1", help=argparse.SUPPRESS)
    parser.add_argument("--case", help=argparse.SUPPRESS)
    parser.add_argument("--work", type=Path, default=Path(tempfile.gettempdir()) / "derivation_cache_replay",
                        help="scratch directory: worktree, default store and log")
    parser.add_argument("--limit", type=int, help="run N states (0 is the head, k reverts the k-th newest commit)")
    parser.add_argument("--start", type=int, default=0,
                        help="first state to run; the earlier reverts are still applied")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--store", type=Path)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--timeout", type=float, default=7200, help="seconds per worker process")
    args = parser.parse_args()
    if args.worker:
        index, jobs = map(int, args.slice.split("/"))
        _worker(args.worker, index, jobs, args.case)
        return 0

    work = args.work.resolve()
    store, log = (args.store or work / "store").resolve(), (args.log or work / "log.jsonl").resolve()
    scratch, worktree = work / "scratch", work / "worktree"
    for path in (store, scratch, log.parent):
        path.mkdir(parents=True, exist_ok=True)
    window = _git(*WINDOW).stdout.split()
    print(f"{len(window)} commits in the window")
    head = _git("rev-parse", "HEAD").stdout.strip()
    sequence = [head, *window]                  # state k reverts sequence[k]; state 0 is the head
    shown = range(args.start, args.start + args.limit) if args.limit else range(args.start, len(sequence))
    done = {r["commit"] for r in _read_log(log)}
    if worktree.exists():
        _git("worktree", "remove", "--force", str(worktree), check=False)
    _git("worktree", "prune")
    _git("worktree", "add", "--detach", str(worktree), head)
    conflicts, clean = [], 0
    try:
        for state, commit in enumerate(sequence[:max(shown) + 1]):
            reason = _revert(worktree, commit) if state else None
            clean += bool(state) and reason is None
            if reason:
                conflicts.append(f"{commit[:8]} {reason}")
            if state not in shown or commit in done:
                continue
            began = time.perf_counter()
            records = ([{"commit": commit, "state": state, "skipped": reason}] if reason else
                       _run_state(commit, state, len(conflicts), worktree, store, scratch, args.jobs, args.timeout))
            with log.open("a") as f:
                f.writelines(json.dumps(r) + "\n" for r in records)
            hits = sum(r.get("outcome") == "hit" for r in records)
            print(f"[{state}] {commit[:8]} {len(records)} records, {hits} hits, {time.perf_counter() - began:.0f} s "
                  f"{records[0].get('skipped', '')}", flush=True)
    finally:
        _git("worktree", "remove", "--force", str(worktree), check=False)
    print(f"reverted cleanly: {clean} of {len(conflicts) + clean} attempted ({len(window)} commits in the window)")
    selected_set = {sequence[k] for k in shown if k < len(sequence)}
    text, failed = summarize([r for r in _read_log(log) if r["commit"] in selected_set], len(window))
    print(text)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
