"""Run a merge train's test shards on cloud VMs and collect their results.

    python tools/shard_run.py prompts --shards K --tier {fast,full} --ref BRANCH [--sha SHA]   # mints the invocation
    python tools/shard_run.py run I/K --tier T --invocation ID [--store DIR]    # on a shard VM: run, report, upload
    python tools/shard_run.py collect --sha SHA --ref BRANCH --tier T --shards K --invocation ID [--base B_SHA B_ID] [--write-times]
    python tools/shard_run.py rerun --sha SHA --tier T --shards K --invocation ID [--at BASE_REF]

Merge-train bars: (a) every failure passes on rerun or fails identically on master (`rerun --at BASE_REF`); (b) the
failed and affected tests pass on rerun (`rerun`). Affected: every test collected in a failed id's file.
Results go to the lean-cache bucket (R2_* variables) under `shard-runs/<sha>/<tier>/<invocation>/`, or under
`--store DIR`; `collect` and `rerun` read one invocation only.
A shard is complete when each collected id has exactly one JUnit outcome (pytest's call failure plus teardown error
counts once) and either ran its test function (the conftest's `called` property: an `xfail(run=False)` did not), failed,
or is a skip listed in tests/expected_skips.txt.
A failure's identity is its phase, crash line (`file:line: Type`, the last of its JUnit traceback) and message after
normalising object reprs' addresses (`<... object at 0x...>`), source line numbers (`file.py:<line>`) and the run's
basetemp, worker directories and checkout root as path prefixes; one without a crash line matches nothing. A worker
lost on both sides is `crash on base too`, outside bar (a); a plain `rerun` reruns an id whose worker was lost in the
shard and again alone, so a crash beside other files' memory still gets a real pass.
The inventory collects without the ini `addopts`; `PYTEST_ADDOPTS` / `PYTEST_PLUGINS` are refused, since they would
select tests for the inventory and the shards alike.
The full tier excuses EXPECTED only for its call-phase golden mismatch (GOLDEN_MISMATCH). Runs use the documented
`-n 4` and refuse a machine of fewer cores. Both tiers record table rows (`--write-file-times`; the fast tier measures
its whole time class, `conftest.CLASS_SELECTIONS`), so every train refreshes the weights of what it ran. A full-tier
`--write-times` records its run (sha, invocation, each failed id's class: `collect --base`'s, then `rerun`'s) in
`FULL_RECORD`; unless that run met bar (a) (`BAR_A`: each failure same on base or passed on rerun) and lies within
`FULL_EVERY` first-parent commits (`full_tier_refusal`), a fast-tier train (a `TRAIN_PREFIX` ref) is refused at
`prompts` and fails at `collect`, and any fast-tier `--write-times` is refused, so the slow and Lean tests cannot go
unrun or rot; other refs only print the note. The full tier's collecting checkout must collect the same set as the
shards (Lean installed: `TE_REQUIRE_LEAN=1` makes a missing `lake` abort the collection).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import uuid
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # this checkout, not the editable install
from tests.conftest import CALLED, WRITTEN, merged_shards, parse_shard  # noqa: E402
TABLES = ("tests/file_times.json", "tests/file_memory.json")
FULL_RECORD = ROOT / "tests/full_tier.json"     # the last complete full-tier run: its sha, invocation, failure classes
BAR_A = ("same on base", "passed on rerun")    # the failure classes a train may merge with (merge-train bar (a))
TRAIN_PREFIX = "cl-train-"   # merge trains' branches: their fast tier needs a recent passing full-tier run
FULL_EVERY = 30         # first-parent commits a fast-tier refresh may lie past the last full-tier run: about four trains
EXPECTED = "tests/test_behaviour_dump_execution.py::test_execution_behaviour_matches_golden"
GOLDEN_MISMATCH = "Failed: execution.txt dump differs from its golden"   # EXPECTED's one excused failure
EXPECTED_SKIPS = ROOT / "tests/expected_skips.txt"
FAST = ["-m", "not slow and not lean"]
WORKERS = 4             # the documented `-n 4`, so numerical-library threading matches
SUMMARY = re.compile(r"^=+ (.+ in [\d.]+s.*?) =+$", re.M)
LEAN_SKIPS = re.compile(r"^lean skips: \d+$", re.M)
ADDRESS = re.compile(r"(<[^<>\n]* object at )0x[0-9a-fA-F]+>")     # an object repr's address: `<Foo object at 0x7f..>`
WORKER_DIR = re.compile(r"<tmp>([/\\])popen-gw\d+(?![\w-]|\.\w)")    # an xdist worker's basetemp subdirectory
CRASH = re.compile(r"^\S.*:\d+: \w+$", re.M)     # a traceback entry's `file:line: Type` line
LINE = re.compile(r"(\.py):\d+\b")    # a source location's line number: an edit above it moves it, nothing else
WORKER_CRASH = re.compile(r"^failed on setup with \"worker '[^']+' crashed while running ")    # xdist lost the worker
SERIAL_LIMIT = 8        # more affected ids than this rerun on WORKERS workers
MARKER = Path("/tmp/shard_run.done")     # `run` writes its exit code here when it ends
LOG = "/tmp/shard_run.log"
TAIL = 3000             # characters of output kept when a run leaves no junit
INHERITED = ("PYTEST_ADDOPTS", "PYTEST_PLUGINS")    # pytest options a run must not inherit


class DirStore:
    """The store of `--store DIR`: a local directory."""

    def __init__(self, root):
        self.root = Path(root)

    def put(self, key, data):
        (path := self.root / key).parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def get(self, key):
        path = self.root / key
        return path.read_bytes() if path.exists() else None

    def keys(self, prefix):
        return sorted(str(path.relative_to(self.root)) for path in self.root.glob(f"{prefix}*") if path.is_file())


class BucketStore:
    """The R2 bucket through `lean_cache.Store`."""

    def __init__(self):
        from tools.lean_cache import Store
        self.store = Store()

    def put(self, key, data):
        self.store.put(key, data)

    def get(self, key):
        blob = self.store.get(key)
        return None if blob is None else blob.data

    def keys(self, prefix):
        return sorted(key for key, *_ in self.store.list(prefix))


def open_store(directory):
    return DirStore(directory) if directory else BucketStore()


def run_prefix(sha, tier, invocation):
    return f"shard-runs/{sha}/{tier}/{invocation}/"


def result_key(sha, tier, invocation, index, count):
    return f"{run_prefix(sha, tier, invocation)}{index}-of-{count}.json"


def git(*args, cwd=None):
    return subprocess.run(["git", *args], cwd=cwd or ROOT, check=True, capture_output=True, text=True).stdout.strip()


def markers(tier):
    return FAST if tier == "fast" else []


def require_cores():
    if (cores := os.cpu_count()) < WORKERS:
        sys.exit(f"refusing to run: this machine has {cores} cores, the documented run is `-n {WORKERS}`")


def expected_skips():
    """The node ids a run may skip: tests/expected_skips.txt without its comments."""
    lines = (line.partition("#")[0].strip() for line in EXPECTED_SKIPS.read_text().splitlines())
    return {line for line in lines if line}


def environment(tier, cwd=ROOT):
    """The run's env; ``cwd`` leads PYTHONPATH, so it wins over the editable install. Exits under an inherited
    pytest option."""
    if inherited := [name for name in INHERITED if os.environ.get(name)]:
        sys.exit(f"refusing to run: {', '.join(inherited)} would change the tests of the inventory and shards alike")
    return {**os.environ, "PYTHONHASHSEED": "0", "PYTHONPATH": os.pathsep.join([str(cwd), *filter(None, [os.environ.get("PYTHONPATH")])]),
            **({"TE_REQUIRE_LEAN": "1"} if tier == "full" else {})}


def collected_ids(tier, shard=None, cwd=ROOT):
    """The node ids `--collect-only -q` lists: in this shard when given, else the inventory, without the ini
    `addopts`."""
    argv = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
            *(["--shard", shard] if shard else ["-o", "addopts="]), *markers(tier)]
    done = subprocess.run(argv, cwd=cwd, env=environment(tier, cwd), capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"collection failed:\n{done.stdout[-2000:]}{done.stderr[-2000:]}")
    listed = done.stdout.split("\n\n", 1)[0]     # the ids end at the first blank line, before the summary
    return [line for line in listed.splitlines() if line.startswith("tests/") and "::" in line]


def file_of(nodeid):
    return nodeid.split("::", 1)[0]


def junit_key(nodeid):
    """The (classname, name) JUnit gives a node id."""
    head, bracket, params = nodeid.partition("[")
    file, *rest = head.split("::")
    classname = ".".join([file.removesuffix(".py").replace("/", "."), *rest[:-1]])
    return classname, rest[-1] + bracket + params


def testcase(case):
    """A JUnit testcase's outcome and whether its test function ran; a failure's phase, message and crash (its last
    `file:line: Type` line, or None)."""
    called = any(prop.get("name") == CALLED for prop in case.iter("property"))
    for tag in ("failure", "error", "skipped"):
        if (child := case.find(tag)) is not None:
            break
    else:
        return {"outcome": "passed", "called": called}
    message = child.get("message", "")
    if tag == "skipped":
        outcome = "xfailed" if child.get("type") == "pytest.xfail" else "skipped"
        return {"outcome": outcome, "called": called, "message": message}
    phase = "call" if tag == "failure" else "teardown" if message.startswith("failed on teardown") else "setup"
    crashes = CRASH.findall(child.text or "")
    return {"outcome": "failed", "called": called, "phase": phase, "message": message,
            "crash": crashes[-1] if crashes else None}


def parse_junit(path, ids):
    """Id -> its JUnit testcases (`testcase`); a testcase of no id raises ValueError."""
    by_key = {junit_key(nodeid): nodeid for nodeid in ids}
    records = {}
    for case in ET.parse(path).getroot().iter("testcase"):
        if (key := (case.get("classname"), case.get("name"))) not in by_key:
            raise ValueError(f"JUnit testcase {key} is none of the collected ids (a collection error?)")
        records.setdefault(by_key[key], []).append(testcase(case))
    return records


def outcomes(records):
    """(failures, skipped ids, repeated ids, uncalled ids) of `parse_junit` records: an id has one testcase, or two
    for a call failure and then its teardown error (pytest's one double report); uncalled: neither failed nor skipped,
    its test function never ran (an `xfail(run=False)`)."""
    failures, skipped, repeated, uncalled = [], [], [], []
    for nodeid, cases in records.items():
        if len(cases) > 1 and [case.get("phase") for case in cases] != ["call", "teardown"]:
            repeated.append(nodeid)
        if any(case["outcome"] == "skipped" for case in cases):
            skipped.append(nodeid)
        elif nodeid not in repeated and not any(case["outcome"] == "failed" or case["called"] for case in cases):
            uncalled.append(nodeid)
        failures += [{"id": nodeid, **case} for case in cases if case["outcome"] == "failed"]
    return failures, sorted(skipped), sorted(repeated), sorted(uncalled)


def changed_rows(before, after):
    """The rows of ``after`` that are new or differ from ``before``."""
    return {file: row for file, row in after.items() if before.get(file) != row}


def table_rows(written):
    """The `--write-file-times` rows this run changed in the two tables, tables restored; ``written``: conftest said
    it wrote them."""
    rows = []
    for table in TABLES:
        old = json.loads(git("show", f"HEAD:{table}"))
        rows.append(changed_rows(old, json.loads((ROOT / table).read_text())))
    git("checkout", "--", *TABLES)
    return {"file_times": rows[0], "file_memory": rows[1], "tables_written": written}


def machine():
    meminfo = Path("/proc/meminfo").read_text()
    return {"nproc": os.cpu_count(), "mem_total_kb": int(re.search(r"MemTotal:\s+(\d+)", meminfo).group(1))}


def stream(argv, env, cwd=ROOT):
    """Run ``argv`` echoing its output live; (exit code, output)."""
    process = subprocess.Popen(argv, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in process.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    return process.wait(), "".join(lines)


def build_result(sha, tier, invocation, shard, argv, started, ended, code, output, ids, junit, basetemp):
    """The shard's result; a missing or unreadable junit (usage error, collection error, crash) leaves no outcomes,
    and the exit code (never 0 then) and output tail say why."""
    try:
        records = parse_junit(junit, ids) if junit.exists() else {}
        problem = None if junit.exists() else "no junit.xml"
    except (ET.ParseError, ValueError) as error:
        records, problem = {}, f"junit unreadable: {error}"
    failures, skipped, repeated, uncalled = outcomes(records)
    summary, skips = SUMMARY.findall(output), LEAN_SKIPS.findall(output)
    index, count = parse_shard(shard)
    return {"sha": sha, "tier": tier, "invocation": invocation, "index": index, "count": count, "argv": argv,
            "start": started.isoformat(), "end": ended.isoformat(), "elapsed": (ended - started).total_seconds(),
            "exit_code": code or int(problem is not None), "junit_problem": problem,
            "output_tail": output[-TAIL:] if problem or code else "",
            "summary": summary[-1] if summary else None, "lean_skips": skips[-1] if skips else None,
            "failures": failures, "skipped": skipped, "repeated": repeated,
            "uncalled": uncalled, "collected": ids, "ran": sorted(records), "root": str(ROOT),
            "basetemp": str(basetemp),
            **table_rows(WRITTEN in output), **machine()}


def format_report(result, key):
    lines = [f"SHARD {result['index']}/{result['count']} {result['tier']} {result['sha']} {result['invocation']}",
             f"summary: {result['summary']}", f"{result['lean_skips']}", f"elapsed: {result['elapsed']:.0f}s",
             f"exit code: {result['exit_code']}", f"ran {len(result['ran'])} of {len(result['collected'])} collected",
             f"skipped: {len(result['skipped'])}, repeated: {len(result['repeated'])}, "
             f"uncalled: {len(result['uncalled'])}",
             f"tables written: {result['tables_written']}", f"failures: {len(result['failures'])}"]
    lines += [f"  FAILED {failure['id']} ({failure['phase']}) - {failure['message'][:200]}"
              for failure in result["failures"]]
    if result["junit_problem"]:
        lines += [f"JUNIT PROBLEM: {result['junit_problem']}", f"output tail:\n{result['output_tail']}"]
    return "\n".join([*lines, f"result: {key}"])


def run_argv(tier, shard, tmp):
    """A shard's pytest argv, recording its rows of the tables."""
    tier_args = [*markers(tier), "--write-file-times"] if tier == "fast" else ["--write-file-times", "--expect-failure",
                                                                               EXPECTED, GOLDEN_MISMATCH]
    return [sys.executable, "-m", "pytest", "--shard", shard, "-n", str(WORKERS), "--dist", "loadfile",
            f"--basetemp={tmp / 'base'}", f"--junitxml={tmp / 'junit.xml'}", *tier_args]


def run(args):
    """Run the shard; the marker file holds the exit code as its last act, whatever the outcome."""
    MARKER.unlink(missing_ok=True)
    code = 1
    try:
        code = run_shard(args)
        return code
    finally:
        MARKER.write_text(str(code))


def run_shard(args):
    if dirty := git("status", "--porcelain"):
        print(f"refusing to run: the checkout is not clean:\n{dirty}")
        return 1
    require_cores()
    sha, tier = git("rev-parse", "HEAD"), args.tier
    env = environment(tier)     # refuses an inherited pytest option before any build
    if tier == "full" and (code := subprocess.run([sys.executable, "tools/lean_cache.py", "build"], cwd=ROOT).returncode):
        return code
    tmp = Path(tempfile.mkdtemp(prefix="shard-"))
    ids = collected_ids(tier, args.shard)
    argv = run_argv(tier, args.shard, tmp)
    started = datetime.now(timezone.utc)
    code, output = stream(argv, env)
    result = build_result(sha, tier, args.invocation, args.shard, argv, started, datetime.now(timezone.utc), code,
                          output, ids, tmp / "junit.xml", tmp / "base")
    key = result_key(sha, tier, args.invocation, *parse_shard(args.shard))
    (tmp / "result.json").write_text(json.dumps(result))
    print(f"\n=== SHARD REPORT ===\n{format_report(result, key)}\nlocal copy: {tmp / 'result.json'}")
    open_store(args.store).put(key, json.dumps(result).encode())
    return result["exit_code"]


def load_results(store, sha, tier, invocation, count):
    """(index -> result, missing indices) of one invocation; a result naming another run exits."""
    found, missing = {}, []
    for index in range(1, count + 1):
        data = store.get(result_key(sha, tier, invocation, index, count))
        if data is None:
            missing.append(index)
            continue
        result = json.loads(data)
        named = tuple(result[field] for field in ("sha", "tier", "invocation", "index", "count"))
        if named != (sha, tier, invocation, index, count):
            sys.exit(f"the result stored for shard {index}/{count} of {invocation} names another run: {named}")
        found[index] = result
    return found, missing


def partition_problems(shard_ids, expected):
    """Ids listed more than once, and (when ``expected`` is given) the differences from its sorted list."""
    listed = {}
    for index, ids in sorted(shard_ids.items()):
        for nodeid in ids:
            listed.setdefault(nodeid, []).append(index)
    problems = [f"listed {len(found)} times (shards {', '.join(map(str, found))}): {nodeid}"
                for nodeid, found in sorted(listed.items()) if len(found) > 1]
    if expected is not None:
        wanted, found = Counter(expected), Counter(nodeid for ids in shard_ids.values() for nodeid in ids)
        problems += [f"in no shard: {nodeid}" for nodeid in sorted(wanted - found)]
        problems += [f"not collected at this sha: {nodeid}" for nodeid in sorted(set(listed) - set(wanted))]
        problems += [f"collected {count} times here: {nodeid}" for nodeid, count in sorted(wanted.items()) if count > 1]
    return problems


def normalise(message, basetemp, root):
    """``message`` with object reprs' addresses, source files' line numbers (`LINE`), and the run's basetemp, its xdist
    worker directories and checkout root as whole path prefixes (relative suffixes kept), made run-independent; nothing
    else changes."""
    message = LINE.sub(r"\g<1>:<line>", ADDRESS.sub(r"\g<1>0x?>", message))
    for prefix, name in sorted(((basetemp, "<tmp>"), (root, "<root>")), key=lambda pair: -len(pair[0])):
        message = re.sub(r"(?<![\w.\-/\\])" + re.escape(prefix) + r"(?![\w-]|\.\w)", name, message)
    return WORKER_DIR.sub(r"<tmp>\g<1><worker>", message)


def excused(result, failure):
    """The full tier's execution golden failing in its call with the known golden mismatch, nothing else on it."""
    return (result["tier"] == "full" and failure["id"] == EXPECTED and failure["phase"] == "call"
            and failure["message"].startswith(GOLDEN_MISMATCH))


def failure_map(results):
    """Id -> its unexcused failures, each with its identity: (phase, crash, message), normalised; None without a crash
    line."""
    failures = {}
    for result in results:
        for failure in result["failures"]:
            if not excused(result, failure):
                crash, message = (normalise(failure[field] or "", result["basetemp"], result["root"])
                                  for field in ("crash", "message"))
                identity = failure["crash"] and (failure["phase"], crash, message)
                failures.setdefault(failure["id"], []).append({**failure, "identity": identity})
    return failures


def crashed(failure) -> bool:
    """Whether ``failure`` is its xdist worker's loss (e.g. an out-of-memory kill), not the test's own outcome."""
    return failure["phase"] == "setup" and bool(WORKER_CRASH.match(failure["message"]))


def classify(nodeid, failures, base_failures, base_ids):
    """`same on base`, `differs on base`, `crash on base too` (its worker lost on both sides), `passes on base`,
    `base not run` or `unidentified` (no crash line) for a failed id, by failure identity."""
    if nodeid not in base_ids:
        return "base not run"
    if nodeid not in base_failures:
        return "passes on base"
    if all(map(crashed, [*failures, *base_failures[nodeid]])):
        return "crash on base too"      # not bar (a): a crash hides the assertion, so it shows nothing of the head
    here, there = ([failure["identity"] for failure in found] for found in (failures, base_failures[nodeid]))
    if None in here + there:
        return "unidentified (no crash line)"
    return "same on base" if sorted(here) == sorted(there) else "differs on base"


def incomplete(result):
    """Why a shard's result does not show every collected test with exactly one outcome, if so."""
    problems = []
    if missing := sorted(set(result["collected"]) - set(result["ran"])):
        problems.append(f"{len(missing)} collected ids did not run (first: {missing[0]})")
    if result["repeated"]:
        problems.append(f"{len(result['repeated'])} ids have more than one outcome (first: {result['repeated'][0]})")
    if result["uncalled"]:
        problems.append(f"{len(result['uncalled'])} ids never ran their test function (first: {result['uncalled'][0]})")
    if skips := sorted(set(result["skipped"]) - expected_skips()):
        problems.append(f"{len(skips)} skips are not in {EXPECTED_SKIPS.name} (first: {skips[0]})")
    code = result["exit_code"]
    if code not in (0, 1) or (code and not result["failures"]):
        problems.append(f"exit code {code} " + ("is neither 0 nor 1" if code > 1 else "with no failure listed")
                        + f" ({result['junit_problem']})")
    return problems


def load_base(store, sha, invocation, tier):
    """(failures, ran ids) of a complete base run; an incomplete one exits with the reason."""
    found = [(int(index), int(count), key) for key in store.keys(run_prefix(sha, tier, invocation))
             if (match := re.search(r"/(\d+)-of-(\d+)\.json$", key)) for index, count in [match.groups()]]
    if not found:
        sys.exit(f"no base results for {sha} {invocation}")
    counts = {count for _, count, _ in found}
    if len(counts) != 1 or {index for index, _, _ in found} != set(range(1, max(counts) + 1)):
        sys.exit(f"base {sha} has an incomplete or mixed set of shard results: {sorted(found)}")
    results = load_results(store, sha, tier, invocation, max(counts))[0].values()
    if bad := {f"{result['index']}/{result['count']}": problem for result in results
               if (problem := incomplete(result))}:
        sys.exit(f"base {sha} is incomplete, so nothing can pass or fail the same on it: {bad}")
    return failure_map(results), {nodeid for result in results for nodeid in result["ran"]}


def table_refusal(found, missing, problems, unfinished):
    """Why `--write-times` must not write, if anything: the run must be complete (`incomplete`), each shard with tables
    (a file with an unexcused failure keeps its old rows: `merge_tables`)."""
    if missing:
        return f"shards {', '.join(f'{index}/{len(found) + len(missing)}' for index in missing)} are missing"
    if problems:
        return "the partition has problems"
    if unfinished:
        return f"shards {', '.join(f'{index}/{len(found)}' for index in sorted(unfinished))} are incomplete"
    unwritten = [f"{index}/{result['count']}" for index, result in sorted(found.items()) if not result["tables_written"]]
    return f"shards {', '.join(unwritten)} wrote no tables" if unwritten else ""


def full_tier_refusal(sha):
    """Why a fast-tier train or `--write-times` at ``sha`` is refused, if anything: the slow and Lean tests run only in
    the full tier, so a train running the fast tier needs a passing full-tier run within `FULL_EVERY` first-parent
    commits (`FULL_RECORD`), or they rot unseen."""
    if not FULL_RECORD.exists():
        return "no full-tier run is recorded: run the full tier"
    record = json.loads(FULL_RECORD.read_text())
    recorded = record["sha"]
    if bad := sorted(nodeid for nodeid, verdict in record["failures"].items() if verdict not in BAR_A):
        return (f"the full-tier run {recorded} has {len(bad)} failures neither same on base nor passed on rerun "
                f"(first: {bad[0]}: {record['failures'][bad[0]]}): fix them, or classify them with `collect --base` / "
                "`rerun`")
    code = subprocess.run(["git", "merge-base", "--is-ancestor", recorded, sha], cwd=ROOT, capture_output=True).returncode
    if code > 1:
        return f"git cannot compare the recorded full-tier run {recorded} with {sha} (unknown commit or shallow clone)"
    if code:
        return f"the recorded full-tier run {recorded} is not an ancestor of {sha}: run the full tier"
    behind = int(git("rev-list", "--first-parent", "--count", f"{recorded}..{sha}"))
    if behind > FULL_EVERY:
        return f"the last full-tier run {recorded} is {behind} first-parent commits back: run the full tier"
    return ""


def write_record(record):
    FULL_RECORD.write_text(json.dumps(record, indent=1) + "\n")


def reclassify(args, verdicts):
    """Carry a full-tier rerun's verdicts into `FULL_RECORD` when it records this run: `rerun --at`'s base class, or
    `passed on rerun` for a failure that passed again; a class meeting bar (a) is never replaced by one that does
    not."""
    if args.tier != "full" or not FULL_RECORD.exists():
        return
    record = json.loads(FULL_RECORD.read_text())
    if (record["sha"], record["invocation"]) != (args.sha, args.invocation):
        return
    for nodeid in record["failures"].keys() & verdicts.keys():
        flaky = verdicts[nodeid].endswith("(flaky in the shard)")
        new = verdicts[nodeid] if args.at else "passed on rerun" if flaky else ""
        if new in BAR_A or new and record["failures"][nodeid] not in BAR_A:
            record["failures"][nodeid] = new
    write_record(record)


def merge_tables(results):
    """Merge the shards' changed rows into the tables (`tests.conftest.merged_shards`), none of a file with an
    unexcused failure on any shard (`failure_map`: a split file's other machines measured only part of a run that
    failed, and the full tier's golden failing otherwise than excused is not a clean measurement)."""
    failed = {nodeid.split("::", 1)[0] for nodeid in failure_map(results)}
    times, memory = merged_shards(*(json.loads((ROOT / table).read_text()) for table in TABLES),
                                  [({file: row for file, row in result["file_times"].items() if file not in failed},
                                    {file: peak for file, peak in result["file_memory"].items() if file not in failed},
                                    result["collected"]) for result in results])
    (ROOT / TABLES[0]).write_text(json.dumps(times, indent=1) + "\n")
    (ROOT / TABLES[1]).write_text(json.dumps(memory, indent=1) + "\n")


def require_checkout(sha):
    if (head := git("rev-parse", "HEAD")) != sha:
        sys.exit(f"this checkout must be at {sha}, it is at {head}")


def collect(args):
    require_checkout(args.sha)
    store = open_store(args.store)
    found, missing = load_results(store, args.sha, args.tier, args.invocation, args.shards)
    if missing:
        print(f"MISSING shards: {', '.join(f'{index}/{args.shards}' for index in missing)}")
    expected = None if missing else collected_ids(args.tier)
    problems = partition_problems({index: result["collected"] for index, result in found.items()}, expected)
    status = f"{len(problems)} problems" if problems else "ok" if not missing else "ok so far (shards missing)"
    print(f"partition: {status}")
    print("\n".join(f"  {problem}" for problem in problems))
    unfinished = {index: problem for index, result in found.items() if (problem := incomplete(result))}
    for index, result in found.items():
        print(f"shard {index}/{args.shards}: {result['summary']} | {result['elapsed']:.0f}s | {result['lean_skips']}")
        print("".join(f"  INCOMPLETE: {problem}\n" for problem in unfinished.get(index, ())), end="")
    elapsed = [result["elapsed"] for result in found.values()]
    print(f"train wall time (max elapsed): {max(elapsed, default=0):.0f}s; summed: {sum(elapsed):.0f}s")
    base_failures, base_ids = load_base(store, *args.base, args.tier) if args.base else ({}, set())
    failures = failure_map(found.values())
    if args.tier == "full":
        print(f"excused: {EXPECTED} failing in its call with {GOLDEN_MISMATCH!r}")
    print(f"failures: {len(failures)}")
    classes = {nodeid: classify(nodeid, cases, base_failures, base_ids) if args.base else "unclassified"
               for nodeid, cases in failures.items()}
    for nodeid, cases in failures.items():
        label = f" [{classes[nodeid]}]" if args.base else ""
        print("".join(f"  FAILED {nodeid}{label} ({case['phase']}) - {case['message'][:200]}\n" for case in cases), end="")
    if stale := args.tier == "fast" and full_tier_refusal(args.sha):
        print(f"full tier: {stale}")
    train = args.ref.startswith(TRAIN_PREFIX)
    if args.write_times:
        if refusal := table_refusal(found, missing, problems, unfinished) or stale:
            print(f"--write-times refused: {refusal}")
            return 1
        merge_tables(found.values())
        if args.tier == "full":
            write_record({"sha": args.sha, "invocation": args.invocation, "failures": dict(sorted(classes.items()))})
    return int(bool(problems or missing or failures or unfinished or train and stale))


def pytest_run(tier, files, ids, cwd, tmp, lost_ok=False):
    """Run ``files`` once (on WORKERS workers, by file, when they hold many of ``ids``, their collection at ``cwd``);
    (pytest's exit code, `parse_junit` records); ``lost_ok``: a run killed before its junit (no records) returns
    none, else it exits."""
    parallel = len(ids) > SERIAL_LIMIT
    if parallel:
        require_cores()
    argv = [sys.executable, "-m", "pytest", *files, "-p", "no:cacheprovider", f"--basetemp={tmp / 'base'}",
            f"--junitxml={tmp / 'junit.xml'}", *(["-n", str(WORKERS), "--dist", "loadfile"] if parallel else []),
            *markers(tier)]
    code, _ = stream(argv, environment(tier, cwd), cwd)
    if not (tmp / "junit.xml").exists():
        if lost_ok:
            return code, {}
        sys.exit(f"the rerun left no junit.xml (pytest exit code {code})")
    return code, parse_junit(tmp / "junit.xml", ids)


def rerun_verdicts(ids, records, failed):
    """Each id's rerun outcome. Passing: "passed" and "xfailed" of an id that did not fail, "passed on rerun (flaky in
    the shard)" of one that did, and "skipped (expected)" of an id that did not fail; anything else fails."""
    failures, skipped, repeated, uncalled = outcomes(records)
    again, approved = {failure["id"] for failure in failures}, expected_skips()
    verdicts = {}
    for nodeid in ids:
        if nodeid not in records:
            verdicts[nodeid] = "not run"
        elif nodeid in repeated:
            verdicts[nodeid] = f"ran {len(records[nodeid])} times"
        elif nodeid in uncalled:
            verdicts[nodeid] = "test function not called"
        elif nodeid in again:
            verdicts[nodeid] = "failed again" if nodeid in failed else "failed"
        elif nodeid in skipped:
            verdicts[nodeid] = "skipped (expected)" if nodeid in approved and nodeid not in failed else "skipped"
        else:
            outcome = records[nodeid][0]["outcome"]
            if nodeid not in failed:
                verdicts[nodeid] = outcome
            elif outcome == "passed":     # a failed id needs a real pass
                verdicts[nodeid] = "passed on rerun (flaky in the shard)"
            else:
                verdicts[nodeid] = f"{outcome} on rerun"
    return verdicts


def alone(tier, verdicts, failures, records, tmp) -> dict:
    """The verdicts of the failed ids whose worker crashed in the shard and again in the batched rerun, each rerun in a
    process of its own: a crash beside other files' memory is the shard's, a pass alone "passed on rerun alone (flaky
    in the shard)"; anything else (a process killed alone included) keeps its verdict."""
    out, lost = {}, []
    for nodeid, verdict in verdicts.items():
        again = [case for case in records.get(nodeid, []) if case["outcome"] == "failed"]
        if verdict == "failed again" and again and all(
                crashed(failure) for failure in [*failures[nodeid], *({**case, "id": nodeid} for case in again)]):
            lost.append(nodeid)
    for index, nodeid in enumerate(lost):
        (run := tmp / f"alone-{index}").mkdir()
        _, record = pytest_run(tier, [nodeid], [nodeid], ROOT, run, lost_ok=True)
        if rerun_verdicts([nodeid], record, {nodeid}) == {nodeid: "passed on rerun (flaky in the shard)"}:
            out[nodeid] = "passed on rerun alone (flaky in the shard)"
    return out


def passing(verdict):
    return verdict in ("passed", "xfailed", "skipped (expected)") or verdict.endswith("(flaky in the shard)")


def affected(tier, files, cwd):
    """The ids collected at ``cwd`` in ``files``, and the files among them."""
    ids = [nodeid for nodeid in collected_ids(tier, cwd=cwd) if file_of(nodeid) in files]
    return ids, sorted({file_of(nodeid) for nodeid in ids})


def rerun(args):
    require_checkout(args.sha)
    found, missing = load_results(open_store(args.store), args.sha, args.tier, args.invocation, args.shards)
    if bad := {f"{index}/{args.shards}": problem for index, result in found.items() if (problem := incomplete(result))}:
        sys.exit(f"incomplete shards, so their failures are not the full picture: {bad}")
    if missing:
        print(f"MISSING shards: {', '.join(f'{index}/{args.shards}' for index in missing)}")
    failures = failure_map(found.values())
    if not failures:
        print("no failures to rerun")
        return int(bool(missing))
    tmp, files = Path(tempfile.mkdtemp(prefix="rerun-")), {file_of(nodeid) for nodeid in failures}
    if args.at:
        git("fetch", "origin", args.at.removeprefix("origin/"))
        worktree = tmp / "worktree"
        git("worktree", "add", "--detach", str(worktree), "FETCH_HEAD")
        try:
            if args.tier == "full" and (code := subprocess.run([sys.executable, "tools/lean_cache.py", "build"],
                                                              cwd=worktree).returncode):
                sys.exit(f"the base's Lean build failed (exit {code})")
            ids, there = affected(args.tier, files, worktree)
            code, records = pytest_run(args.tier, there, ids, worktree, tmp) if there else (0, {})
        finally:
            git("worktree", "remove", "--force", str(worktree))
        base_failures, skipped, repeated, uncalled = outcomes(records)
        base = failure_map([{"tier": args.tier, "failures": base_failures, "basetemp": str(tmp / "base"),
                             "root": str(worktree)}])
        ran = set(records) - set(skipped) - set(repeated) - set(uncalled)
        verdicts = {nodeid: classify(nodeid, cases, base, ran) for nodeid, cases in failures.items()}
        bad = [nodeid for nodeid, verdict in verdicts.items() if verdict != "same on base"]
        status = code if code > 1 else int(bool(bad or missing))
    else:
        collected, there = affected(args.tier, files, ROOT)
        ids = list(dict.fromkeys([*failures, *collected]))    # a failed id no longer collected is "not run"
        code, records = pytest_run(args.tier, there, ids, ROOT, tmp) if there else (0, {})
        verdicts = rerun_verdicts(ids, records, failures)
        verdicts |= alone(args.tier, verdicts, failures, records, tmp)
        bad = [nodeid for nodeid, verdict in verdicts.items() if not passing(verdict)]
        status = (code if code > 1 else 0) or int(bool(bad or missing))     # a failure is a bad verdict
    reclassify(args, verdicts)
    print(f"\n=== RERUN REPORT ===\npytest exit code: {code}")
    print("\n".join(f"{verdict}: {nodeid}" for nodeid, verdict in verdicts.items()))
    if flaky := [nodeid for nodeid, verdict in verdicts.items() if verdict.endswith("(flaky in the shard)")]:
        print("FLAKY in the shard (passed on rerun):\n" + "\n".join(f"  {nodeid}" for nodeid in flaky))
    return status


def shard_prompt(index, args, sha, invocation):
    bootstrap = "sh tools/bootstrap.sh" + (" --lean" if args.tier == "full" else "")
    return (f"You are shard {index}/{args.shards} of a {args.tier}-tier test run at commit {sha}. In the Tensor-Engine "
            f"checkout run in the foreground: git fetch origin {args.ref} && git checkout --detach {sha} && "
            f"{bootstrap}. Then start the run fully detached (a tool timeout must not kill it): rm -f {MARKER}; setsid nohup python "
            f"tools/shard_run.py run {index}/{args.shards} --tier {args.tier} --invocation {invocation} > {LOG} 2>&1 "
            f"< /dev/null & "
            f"Then wait with foreground calls of `timeout 240 sh -c 'until [ -f {MARKER} ] || ! pgrep -f \"[s]hard_run.py run\" "
            f">/dev/null; do sleep 10; done'`, repeating until {MARKER} exists (it holds the exit code); if the run process "
            f"is gone and there is no marker, it died: reply with the tail of {LOG} instead. "
            f"Never kill a process you did not start, never "
            "edit code, never regenerate tests/golden/execution.txt. Then cat the log and reply with the text from "
            "'=== SHARD REPORT ===' through its 'local copy' line verbatim, then any error after it, and nothing else.")


def prompts(args):
    """The invocation id `collect` and `rerun` take, then one prompt per shard."""
    if args.sha:
        sha = args.sha
    else:
        git("fetch", "origin", args.ref)
        sha = git("rev-parse", f"origin/{args.ref}")
    if args.tier == "fast" and (stale := full_tier_refusal(sha)):
        if args.ref.startswith(TRAIN_PREFIX):
            sys.exit(f"a fast-tier train is refused before any VM: {stale}")
        print(f"full tier: {stale}", file=sys.stderr)
    invocation = uuid.uuid4().hex
    print("\n\n".join([f"invocation: {invocation}",
                       *(shard_prompt(index, args, sha, invocation) for index in range(1, args.shards + 1))]))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("prompts", "run", "collect", "rerun"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--tier", choices=("fast", "full"), required=True)
        if name == "run":
            cmd.add_argument("shard", metavar="I/K")
        else:
            cmd.add_argument("--shards", type=int, required=True)
        if name != "prompts":
            cmd.add_argument("--store", metavar="DIR", help="a local directory instead of the bucket")
            cmd.add_argument("--invocation", required=True, metavar="ID", help="the id `prompts` minted")
        if name in ("prompts", "collect"):
            cmd.add_argument("--ref", required=True)
        if name in ("prompts", "collect", "rerun"):
            cmd.add_argument("--sha", required=name != "prompts")
    sub.choices["collect"].add_argument("--base", nargs=2, metavar=("BASE_SHA", "BASE_ID"))
    sub.choices["collect"].add_argument("--write-times", action="store_true")
    sub.choices["rerun"].add_argument("--at", metavar="BASE_REF")
    args = ap.parse_args(argv)
    return {"prompts": prompts, "run": run, "collect": collect, "rerun": rerun}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
