"""Mutation gate of the derivation cache: a stored derivation must not be reused when engine code its manifest records
nothing about changed. Each pair is a stored entry and one mutant (one `ast` operator) of an engine function or
module-level assignment the entry's manifest does not record. In a scratch copy with the mutant applied, a fresh
process checks `manifest.stale` (None would be a hit), then takes the hit and derives the case fresh; the two must
have equal `encoding.canonical` digests. A raise, a timeout or a difference is a failure (the hit would have been
wrong). Draws that are not pairs are resampled and counted: duplicates, unmutable sites, mutants that fail to import,
mutants the manifest records after all (stale), and mutants that move the key (a correct miss). With no failure over
N pairs, a channel that wrongly hits on at least 3/N of such pairs is excluded at 95 % (rule of three).

A second class tests that a manifest does not depend on the process's history. One process derives every case
uncached, warming the engine's memos, then stores each case (a warm entry); the pairs are a warm entry and one mutant of
a function its case's cold entry ran but the warm derive did not (a callee only a memo reached). The mutant must make
the entry miss: a hit is a failure.

Each check runs in a private mount namespace (`unshare --mount`, root) with its copy bound onto the repository's
path, since a manifest records the engine's absolute path; a ``--store`` must come from derives run at that path. An
entry whose unmutated copy is not a hit that re-derives equal (a control) is excluded and listed: no mutant could be
judged against it.

    python tools/derivation_cache_mutants.py [--pairs 200] [--warm-pairs 200] [--jobs 4] [--seed 0] [--cases 6]
        [--store DIR] [--log FILE]

Exits 1 on a failure."""
import argparse
import ast
import copy
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

REPO = Path(__file__).resolve().parents[1]
CACHE_MODULES = {"derivation_cache", "manifest", "encoding", "fingerprint"}
FLIPS = {ast.Lt: ast.GtE, ast.LtE: ast.Gt, ast.Gt: ast.LtE, ast.GtE: ast.Lt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq,
         ast.Is: ast.IsNot, ast.IsNot: ast.Is, ast.In: ast.NotIn, ast.NotIn: ast.In}
SWAPS = {ast.Add: ast.Sub, ast.Sub: ast.Add}
MTIME_SHIFT_NS = 10**13     # a mutated file's mtime moves, so its bytecode in the copy is never reused


# ---------------------------------------------------------------------------------------------------------------------
# mutants
# ---------------------------------------------------------------------------------------------------------------------

class Site(NamedTuple):
    operator: str
    target: ast.AST     # the node whose source span is replaced


class Candidate(NamedTuple):
    kind: str                   # "function" or "assignment"
    path: str                   # the file, relative to the repository
    key: str                    # function: its manifest code key; assignment: module:targets
    names: frozenset[str]       # names the manifest must not hold
    sites: tuple[Site, ...]


def site_of(node: ast.AST) -> Site | None:
    if isinstance(node, ast.Compare) and type(node.ops[0]) in FLIPS:
        return Site("compare", node)
    if isinstance(node, ast.BinOp) and type(node.op) in SWAPS:
        return Site("arith", node)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return Site("constant", node)
    if isinstance(node, ast.Return) and node.value is not None and not (
            isinstance(node.value, ast.Constant) and node.value.value is None):
        return Site("return", node.value)
    if isinstance(node, (ast.If, ast.While, ast.IfExp)):
        return Site("negate", node.test)
    return None


def sites_in(roots) -> tuple[Site, ...]:
    """The mutable sites under ``roots`` (f-strings left alone), in source order."""
    found, stack = [], list(roots)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.JoinedStr):
            continue
        stack.extend(ast.iter_child_nodes(node))
        if (site := site_of(node)) is not None:
            found.append(site)
    return tuple(sorted(found, key=lambda s: (s.target.lineno, s.target.col_offset, s.operator)))


def functions_in(body, prefix: str = ""):
    """(qualname, name, enclosing class names, function) of every function and method outside function bodies."""
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield prefix + node.name, node.name, prefix.split(".")[:-1] if prefix else [], node
        elif isinstance(node, ast.ClassDef):
            for found in functions_in(node.body, f"{prefix}{node.name}."):
                yield found


def candidates() -> list[Candidate]:
    """Every engine function and module-level assignment with a mutable site, but the cache's own modules."""
    found = []
    for path in sorted((REPO / "tensor_engine").rglob("*.py")):
        if path.stem in CACHE_MODULES and path.parent.name == "tensor_engine":
            continue
        rel = path.relative_to(REPO).as_posix()
        parts = list(path.relative_to(REPO).with_suffix("").parts)
        module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        tree = ast.parse(path.read_bytes())
        for qualname, name, classes, function in functions_in(tree.body):
            if sites := sites_in(function.body):
                found.append(Candidate("function", rel, f"{module}:{qualname}",
                                       frozenset({name, module.rsplit(".", 1)[-1], *classes}), sites))
        for node in tree.body:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(
                node, ast.AnnAssign) and node.value is not None else []
            names = frozenset(n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name))
            if names and (sites := sites_in([node.value])):
                found.append(Candidate("assignment", rel, f"{module}:{','.join(sorted(names))}", names, sites))
    return found


def mutate(source: bytes, site: Site) -> tuple[bytes, str, str]:
    """(the mutated source, the span's text before, the text in its place); ValueError when it is no valid mutant."""
    node, target = site.target, copy.deepcopy(site.target)
    lines = source.splitlines(keepends=True)
    head = b"".join(lines[:node.lineno - 1]) + lines[node.lineno - 1][:node.col_offset]
    tail = lines[node.end_lineno - 1][node.end_col_offset:] + b"".join(lines[node.end_lineno:])
    span = source[len(head):len(source) - len(tail)]
    before = span.decode()
    match site.operator:
        case "compare":
            target.ops[0] = FLIPS[type(target.ops[0])]()
            after = ast.unparse(target)
        case "arith":
            target.op = SWAPS[type(target.op)]()
            after = ast.unparse(target)
        case "constant":
            value = target.value + 1 if isinstance(target.value, int) else target.value * 2 or 1.0
            if not math.isfinite(value):
                raise ValueError("not finite")
            after = repr(value)
        case "return":
            after = "None"
        case "negate":
            after = f"not ({before})"
    mutated = head + after.encode() + tail
    try:
        compile(mutated, "mutant", "exec")
    except (SyntaxError, ValueError) as error:
        raise ValueError(f"does not compile: {error}") from error
    if mutated == source:
        raise ValueError("no change")
    return mutated, before, after



# ---------------------------------------------------------------------------------------------------------------------
# children: fresh processes, each importing the engine from one root
# ---------------------------------------------------------------------------------------------------------------------

def run_child(src: Path, store: str, args: dict, timeout: float, flags=()) -> tuple[list[dict], str, bool]:
    """(the records the child emitted, its stderr tail, whether it timed out). The child runs in a private mount
    namespace with ``src`` bound onto the repository's path: every copy imports from the path manifests record."""
    result = Path(args["result"])
    result.unlink(missing_ok=True)
    bind = 'mount --bind "$1" "$2" && cd "$2" && shift 2 && exec "$@"'
    command = ["unshare", "--mount", "--propagation", "private", "sh", "-c", bind, "sh", str(src), str(REPO),
               sys.executable, "-P", *flags, str(Path(__file__).resolve()), "--child",
               json.dumps(args | {"root": str(REPO)})]
    env = os.environ | {"PYTHONHASHSEED": "0", "TE_DERIVATION_CACHE": store}
    try:
        done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=timeout)
        stderr, timed_out = done.stderr, False
    except subprocess.TimeoutExpired as error:
        stderr, timed_out = error.stderr or "", True
    if isinstance(stderr, bytes):
        stderr = stderr.decode(errors="replace")
    records = [json.loads(line) for line in result.read_text().splitlines()] if result.exists() else []
    return records, stderr[-2000:], timed_out


def emit(path: str, **record) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def child(args: dict) -> None:
    """One fresh process: ``keys`` (every grid case's key), ``warm`` (bytecode), ``build`` (derive through the cache),
    ``warm build`` (derive ``cases`` uncached, then each through the cache) or ``check`` (a stored entry against the
    engine under ``root``)."""
    root, mode, out = args["root"], args["mode"], args["result"]
    sys.path.insert(0, root)
    assert sys.flags.hash_randomization == 0, "PYTHONHASHSEED is not 0"
    try:
        import tensor_engine
        assert tensor_engine.__file__.startswith(root + os.sep), f"engine imported from {tensor_engine.__file__}"
        from tests.derivation_grid import GRAPHS, OPTIMIZERS
        from tensor_engine import derive_for, manifest
        from tensor_engine.derivation_cache import keyed
        from tensor_engine.fingerprint import Fingerprint
        if mode == "keys":
            return emit(out, keys={
                f"{g}/{o}": Fingerprint().add(keyed(derive_for, make(), OPTIMIZERS[o])).digest().hex()
                for g, make in GRAPHS.items() for o in OPTIMIZERS})
        if mode == "warm build":
            from tensor_engine.derivation_cache import run
            cases = [(GRAPHS[c.split("/")[0]], OPTIMIZERS[c.split("/")[1]]) for c in args["cases"]]
            store, os.environ["TE_DERIVATION_CACHE"] = os.environ["TE_DERIVATION_CACHE"], "off"
            for make, optimizer in cases:
                derive_for(make(), optimizer)
            os.environ["TE_DERIVATION_CACHE"] = store
            return [emit(out, phase="build", case=c, outcome=run(derive_for, make(), optimizer)[1][:200])
                    for c, (make, optimizer) in zip(args["cases"], cases)]
        graph_name, optimizer_name = args["case"].split("/")
        graph, optimizer = GRAPHS[graph_name](), OPTIMIZERS[optimizer_name]
        inputs = keyed(derive_for, graph, optimizer)
        key = Fingerprint().add(inputs).digest().hex()
    except Exception as error:
        return emit(out, phase="setup", error=f"{type(error).__name__}: {str(error)[:300]}")
    if mode == "warm":
        return emit(out, phase="warm", result=type(derive_for(graph, optimizer)).__name__)
    if mode == "build":
        from tensor_engine.derivation_cache import run
        return emit(out, phase="build", outcome=run(derive_for, graph, optimizer)[1][:200])
    if key != args["key"]:
        return emit(out, phase="key")
    stale = manifest.stale(json.loads(Path(args["manifest"]).read_text()))
    emit(out, phase="stale", stale=stale)
    if stale is not None:
        return
    from tensor_engine.derivation_cache import run
    from tensor_engine.encoding import canonical
    try:
        hit_graph = GRAPHS[graph_name]()
        hit, how = run(derive_for, hit_graph, optimizer)
        if how != "hit":
            return emit(out, phase="done", raised=f"not a hit: {how[:300]}")
        derived = derive_for(graph, optimizer)
    except Exception as error:
        return emit(out, phase="done", raised=f"{type(error).__name__}: {str(error)[:300]}")
    emit(out, phase="done", equal=canonical(keyed(derive_for, hit_graph, optimizer), hit)
         == canonical(inputs, derived))


# ---------------------------------------------------------------------------------------------------------------------
# the gate
# ---------------------------------------------------------------------------------------------------------------------

HITS = {"equal", "differs", "raised", "timeout"}
# per class: the valid outcomes, the failed ones, the resampled ones
CLASSES = {"cold": (HITS, HITS - {"equal"}, ("duplicate", "unmutable", "unimportable", "recorded, misses", "key moved",
                                            "inconclusive")),
           "warm": (HITS | {"recorded, misses"}, HITS, ("duplicate", "unmutable", "unimportable", "key moved",
                                                       "inconclusive"))}


class Entry(NamedTuple):
    case: str
    key: str
    index: int
    manifest: dict
    manifest_file: str

    @property
    def id(self) -> str:
        return f"{self.case.replace('/', '-')}.{self.index}"


class Gate:
    def __init__(self, a, kind: str, store: str, entries: list[Entry], pool: list[Candidate], pairs: int,
                 cold: dict[str, dict] | None = None):
        """``kind`` is the pair class (`CLASSES`); ``cold`` the warm class's cold manifest per case."""
        self.a, self.kind, self.store, self.entries, self.pool, self.pairs = a, kind, store, entries, pool, pairs
        self.valid_outcomes, self.failed_outcomes, self.resampled = CLASSES[kind]
        self.cold = cold or {}
        self.sources = {c.path: (REPO / c.path).read_bytes() for c in pool}
        self.available: dict[str, list[Candidate]] = {}
        self.lock = threading.Lock()
        self.seen: set = set()
        self.counts: Counter = Counter()
        self.failures: list[dict] = []
        self.excluded: list[tuple[str, dict]] = []
        self.draws = self.valid = self.inflight = 0

    def screen(self, pool, slots: list[Path]) -> None:
        """Keep the entries whose unmutated copy is a hit that re-derives equal (a control)."""
        def controls(slot, mine):
            return [(e, self.check(slot, e, f"control-{e.id}")) for e in mine]
        parts = pool.map(controls, slots, [self.entries[i::len(slots)] for i in range(len(slots))])
        results = [r for part in parts for r in part]
        self.entries = sorted((e for e, r in results if r["outcome"] == "equal"), key=lambda e: e.id)
        self.excluded = [(e.id, {k: r[k] for k in r if k in ("outcome", "stale", "error")})
                         for e, r in results if r["outcome"] != "equal"]

    def available_for(self, entry: Entry) -> list[Candidate]:
        """Cold class: the candidates the entry's manifest records nothing about. Warm class: the functions its case's
        cold entry ran and the warm derive did not."""
        if entry.id not in self.available:
            m, names = entry.manifest, set(entry.manifest["names"])
            if self.kind == "warm":
                spared = self.cold[entry.case]["code"].keys() - m["code"].keys()
                self.available[entry.id] = [c for c in self.pool if c.kind == "function" and c.key in spared]
            else:
                self.available[entry.id] = [c for c in self.pool if (
                    c.names.isdisjoint(names) and f"<engine>/{c.path}" not in m["files"] and (
                        c.kind == "assignment" or c.key not in m["code"]))]
        return self.available[entry.id]

    def claim(self):
        """The next draw (index, entry, candidate, site, whether an earlier draw was the same pair); None when the
        pairs are done, "wait" while running draws may yet be resampled. A draw depends on the seed and its index."""
        with self.lock:
            if self.valid >= self.pairs:
                return None
            if self.valid + self.inflight >= self.pairs:
                return "wait"
            rng = random.Random(f"{self.a.seed}:{self.kind}:{self.draws}")
            entry = rng.choice([e for e in self.entries if self.available_for(e)])
            candidate = rng.choice(self.available_for(entry))
            site = rng.choice(candidate.sites)
            identity = (entry.id, candidate.path, site.target.lineno, site.target.col_offset, site.operator)
            duplicate = identity in self.seen
            self.seen.add(identity)
            self.inflight += 1
            self.draws += 1
            return self.draws - 1, entry, candidate, site, duplicate

    def worker(self, slot: Path) -> None:
        while (draw := self.claim()) is not None:
            if draw == "wait":
                time.sleep(0.2)
                continue
            record = self.attempt(slot, *draw)
            with self.lock:
                self.inflight -= 1
                self.counts[record["outcome"]] += 1
                self.valid += record["outcome"] in self.valid_outcomes
                self.failures += [record] * (record["outcome"] in self.failed_outcomes)
                with open(self.a.log, "a") as f:
                    f.write(json.dumps(record) + "\n")

    def attempt(self, slot: Path, index: int, entry: Entry, candidate: Candidate, site: Site, duplicate: bool) -> dict:
        started = time.time()
        record = {"class": self.kind, "draw": index, "case": entry.case, "entry": entry.index, "file": candidate.path,
                  "line": site.target.lineno, "operator": site.operator, "kind": candidate.kind,
                  "target": candidate.key}
        if duplicate:
            return record | {"outcome": "duplicate"}
        source = self.sources[candidate.path]
        try:
            mutated, before, after = mutate(source, site)
        except ValueError as error:
            return record | {"outcome": "unmutable", "error": str(error)}
        target = slot / candidate.path
        stamp = target.stat().st_mtime_ns
        try:
            target.write_bytes(mutated)
            os.utime(target, ns=(stamp + MTIME_SHIFT_NS,) * 2)
            outcome = self.check(slot, entry, f"d{index}")
        finally:
            target.write_bytes(source)
            os.utime(target, ns=(stamp,) * 2)
        return record | {"before": before, "after": after} | outcome | {"seconds": round(time.time() - started, 2)}

    def check(self, slot: Path, entry: Entry, tag: str) -> dict:
        """What a fresh process in ``slot`` finds for the entry (the mutant, if any, already applied)."""
        args = {"mode": "check", "case": entry.case, "key": entry.key, "manifest": entry.manifest_file,
                "result": str(slot / f"{tag}.jsonl")}
        records, stderr, timed_out = run_child(slot, self.store, args, self.a.timeout, ("-B",))
        by_phase = {r["phase"]: r for r in records}
        if "setup" in by_phase:
            return {"outcome": "unimportable", "error": by_phase["setup"]["error"]}
        if "key" in by_phase:
            return {"outcome": "key moved"}
        if "stale" not in by_phase:
            return {"outcome": "inconclusive", "error": "timeout before stale" if timed_out else stderr[-400:]}
        if (stale := by_phase["stale"]["stale"]) is not None:
            return {"outcome": "recorded, misses", "stale": stale[:200]}
        done = by_phase.get("done")
        if done is None:
            return {"outcome": "timeout", "stale": None,
                    "error": f"no derivation within {self.a.timeout}s" if timed_out else stderr[-400:]}
        if "raised" in done:
            return {"outcome": "raised", "stale": None, "error": done["raised"]}
        return {"outcome": "equal" if done["equal"] else "differs", "stale": None}


def chosen(a) -> list[str]:
    """The ``--cases`` grid cases derived into the stores."""
    from tests.derivation_grid import GRAPHS, OPTIMIZERS
    return random.Random(a.seed).sample([f"{g}/{o}" for g in GRAPHS for o in OPTIMIZERS], a.cases)


def build_store(a, work: Path, store: str) -> None:
    """Derive the chosen cases through the cache, each in a fresh process (after one warming the bytecode)."""
    cases = chosen(a)
    warmed = run_child(REPO, store, {"mode": "warm", "case": "mlp2_relu/sgd", "result": str(work / "warm")}, 1800)
    print("warm-up", warmed[0], flush=True)

    def build(item):
        args = {"mode": "build", "case": item[1], "result": str(work / f"build{item[0]}")}
        records, stderr, _ = run_child(REPO, store, args, 3600, ("-B",))
        print(f"build {item[1]}: {records or stderr[-300:]}", flush=True)
    with ThreadPoolExecutor(a.jobs) as pool:
        list(pool.map(build, enumerate(cases)))


def build_warm_store(a, work: Path, store: str) -> None:
    """Derive the chosen cases uncached in one process, then each through the cache in it."""
    args = {"mode": "warm build", "cases": chosen(a), "result": str(work / "warm-build")}
    records, stderr, _ = run_child(REPO, store, args, 3600 * 4, ("-B",))
    print(f"warm build: {records or stderr[-300:]}", flush=True)


def load_entries(work: Path, store: str, kind: str) -> list[Entry]:
    """Every stored entry of a grid case, its manifest written out for the children."""
    from tensor_engine.derivation_cache import Store, unpack
    keys = run_child(REPO, store, {"mode": "keys", "result": str(work / "keys")}, 600)[0][0]["keys"]
    entries = []
    (work / f"entries-{kind}").mkdir(exist_ok=True)
    for case, key in keys.items():
        for index, (_, data) in enumerate(Store(store).entries(key)):
            header = unpack(data)[0]
            entry = Entry(case, key, index, header["manifest"], "")
            manifest_file = work / f"entries-{kind}" / f"{entry.id}.manifest"
            manifest_file.write_text(json.dumps(header["manifest"]))
            entries.append(entry._replace(manifest_file=str(manifest_file)))
    return entries


def report(a, gate: Gate, seconds: float) -> None:
    counts, kinds = gate.counts, Counter(c.kind for c in gate.pool)
    sizes = [(sum(c.kind == "function" for c in gate.available_for(e)),
              sum(c.kind == "assignment" for c in gate.available_for(e))) for e in gate.entries]
    passed = ("misses", "recorded, misses") if gate.kind == "warm" else ("equal", "equal")
    print(f"\n{gate.kind} pairs {gate.valid}: {passed[0]} {counts[passed[1]]}, failures {len(gate.failures)}; "
          f"{len(gate.entries)} entries, seed {a.seed}, {seconds:.0f} s")
    print(f"controls: {len(gate.entries)} entries kept, {len(gate.excluded)} excluded (their unmutated copy is not a "
          f"hit that re-derives equal): " + "; ".join(f"{i} {r}" for i, r in gate.excluded))
    print("resampled draws: " + ", ".join(f"{k} {counts[k]}" for k in gate.resampled))
    if gate.kind == "warm":
        print(f"callees only a memo reached (cold entry ran, warm derive did not), per entry: functions "
              f"{min(s[0] for s in sizes)}..{max(s[0] for s in sizes)}")
    else:
        print(f"engine candidates with a mutable site: {kinds['function']} functions, {kinds['assignment']} "
              f"assignments; recorded by nothing, per entry: functions {min(s[0] for s in sizes)}.."
              f"{max(s[0] for s in sizes)}, assignments {min(s[1] for s in sizes)}..{max(s[1] for s in sizes)}")
    for r in gate.failures:
        print(f"FAIL draw {r['draw']} {r['case']} {r['file']}:{r['line']} {r['operator']} {r['before']!r} -> "
              f"{r['after']!r}: {r['outcome']} {r.get('error', '')}")
    if not gate.failures and gate.valid:
        print(f"no failure: a channel wrongly hitting on >= {300 / gate.valid:.2f} % of such pairs is excluded at 95 %")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pairs", type=int, default=200)
    parser.add_argument("--warm-pairs", type=int, default=200, help="warm-class pairs (needs --cases)")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cases", type=int, default=6, help="grid cases derived into the store first (0: as is)")
    parser.add_argument("--store", help="derivation cache directory (default: new, in the work directory)")
    parser.add_argument("--log", help="JSONL, one line per draw (default: in the work directory)")
    parser.add_argument("--work", help="work directory (default: a new temporary one)")
    parser.add_argument("--timeout", type=float, default=600, help="seconds a mutant's check may run")
    a = parser.parse_args()
    work = Path(a.work or tempfile.mkdtemp(prefix="te-mutants-")).resolve()
    work.mkdir(parents=True, exist_ok=True)
    store = str(Path(a.store).resolve()) if a.store else str(work / "store")
    warm_store = str(work / "warm-store")
    a.log = a.log or str(work / "pairs.jsonl")
    Path(a.log).write_text("")
    sys.path.insert(0, str(REPO))
    if a.warm_pairs and not a.cases:
        sys.exit("--warm-pairs needs --cases: the warm and cold entries of the same cases")
    if a.cases:
        build_store(a, work, store)
    entries = load_entries(work, store, "cold")
    if not entries:
        sys.exit("no stored entries for the grid cases")
    pool = candidates()
    gates = [Gate(a, "cold", store, entries, pool, a.pairs)]
    if a.warm_pairs:
        build_warm_store(a, work, warm_store)
        cold = {e.case: e.manifest for e in sorted(entries, key=lambda e: -e.index)}
        warm = [e for e in load_entries(work, warm_store, "warm") if e.case in cold]
        gates.append(Gate(a, "warm", warm_store, warm, pool, a.warm_pairs, cold))
    slots = [work / f"slot{i}" for i in range(a.jobs)]
    try:
        for slot in slots:
            for folder in ("tensor_engine", "tests"):
                shutil.copytree(REPO / folder, slot / folder)
            (slot / "tools").mkdir()
            shutil.copy2(__file__, slot / "tools")
        with ThreadPoolExecutor(a.jobs) as threads:
            for gate in gates:
                started = time.time()
                gate.screen(threads, slots)
                if not gate.entries:
                    sys.exit(f"no {gate.kind} entry's unmutated copy is a hit that re-derives equal: {gate.excluded}")
                list(threads.map(gate.worker, slots))
                report(a, gate, time.time() - started)
    finally:
        for slot in slots:
            shutil.rmtree(slot, ignore_errors=True)
    print(f"log {a.log}, stores {store} {warm_store}, work {work}")
    return 1 if any(gate.failures for gate in gates) else 0


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--child":
        child(json.loads(sys.argv[2]))
    else:
        sys.exit(main())
