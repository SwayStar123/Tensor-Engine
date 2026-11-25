"""Run a merge train's test shards on cloud VMs and collect their results.

    python tools/shard_run.py prompts --shards K --tier {fast,full} --ref BRANCH [--sha SHA]   # one prompt per VM
    python tools/shard_run.py run I/K --tier T [--store DIR]                    # on a shard VM: run, report, upload
    python tools/shard_run.py collect --sha SHA --tier T --shards K [--base BASE_SHA] [--write-times]
    python tools/shard_run.py rerun --sha SHA --tier T --shards K [--at BASE_REF]   # the failed ids, here or on a base

Merge-train bars: (a) every failure passes on rerun or fails identically on master (`rerun --at BASE_REF`); (b) the
failed and affected tests pass on rerun (`rerun`: "passed on rerun (flaky in the shard)" or "failed again").
Results go to the lean-cache bucket (R2_* variables) under `shard-runs/<sha>/<tier>/`, or under `--store DIR`.
"Same on base" compares the JUnit failure message text. Failure messages are compared after normalising object addresses (` at 0x...`) and the run's basetemp and checkout
roots only: float noise and other paths are not normalised. The fast tier runs without `--write-file-times` (conftest
refuses it with `-m`), so it records no table rows. The full tier's collecting checkout must collect the same set as
the shards (Lean installed: `TE_REQUIRE_LEAN=1` makes a missing `lake` abort the collection).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # this checkout, not the editable install
from tests.conftest import WRITTEN, merged_shards, parse_shard  # noqa: E402
TABLES = ("tests/file_times.json", "tests/file_memory.json")
EXPECTED = "tests/test_behaviour_dump_execution.py::test_execution_behaviour_matches_golden"
FAST = ["-m", "not slow and not lean"]
SUMMARY = re.compile(r"^=+ (.+ in [\d.]+s.*?) =+$", re.M)
LEAN_SKIPS = re.compile(r"^lean skips: \d+$", re.M)
ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")
SERIAL_LIMIT = 8        # more failed ids than this rerun on all cores
MARKER = Path("/tmp/shard_run.done")     # `run` writes its exit code here when it ends
LOG = "/tmp/shard_run.log"
TAIL = 3000             # characters of output kept when a run leaves no junit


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


def result_key(sha, tier, index, count):
    return f"shard-runs/{sha}/{tier}/{index}-of-{count}.json"


def git(*args, cwd=None):
    return subprocess.run(["git", *args], cwd=cwd or ROOT, check=True, capture_output=True, text=True).stdout.strip()


def markers(tier):
    return FAST if tier == "fast" else []


def environment(tier, cwd=ROOT):
    """The run's env; ``cwd`` leads PYTHONPATH, so it wins over the editable install."""
    return {**os.environ, "PYTHONHASHSEED": "0", "PYTHONPATH": os.pathsep.join([str(cwd), *filter(None, [os.environ.get("PYTHONPATH")])]),
            **({"TE_REQUIRE_LEAN": "1"} if tier == "full" else {})}


def collected_ids(tier, shard=None, cwd=ROOT):
    """The node ids `--collect-only -q` lists, in this shard when given."""
    argv = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
            *(["--shard", shard] if shard else []), *markers(tier)]
    done = subprocess.run(argv, cwd=cwd, env=environment(tier, cwd), capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"collection failed:\n{done.stdout[-2000:]}{done.stderr[-2000:]}")
    listed = done.stdout.split("\n\n", 1)[0]     # the ids end at the first blank line, before the summary
    return [line for line in listed.splitlines() if line.startswith("tests/") and "::" in line]


def junit_key(nodeid):
    """The (classname, name) JUnit gives a node id."""
    head, bracket, params = nodeid.partition("[")
    file, *rest = head.split("::")
    classname = ".".join([file.removesuffix(".py").replace("/", "."), *rest[:-1]])
    return classname, rest[-1] + bracket + params


def parse_junit(path, ids, lenient=False):
    """(failures: id -> message, ran ids) of a JUnit file; a testcase of no id raises ValueError,
    or is skipped when ``lenient`` (a rerun that had to run whole test functions)."""
    by_key = {junit_key(nodeid): nodeid for nodeid in ids}
    failures, ran = {}, set()
    for case in ET.parse(path).getroot().iter("testcase"):
        key = (case.get("classname"), case.get("name"))
        if key not in by_key and lenient:
            continue
        if key not in by_key:
            raise ValueError(f"JUnit testcase {key} is none of the collected ids (a collection error?)")
        nodeid = by_key[key]
        ran.add(nodeid)
        bad = case.find("failure") if case.find("failure") is not None else case.find("error")
        if bad is not None and nodeid not in failures:
            failures[nodeid] = bad.get("message", "")
    return failures, ran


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


def build_result(sha, tier, shard, argv, started, ended, code, output, ids, junit, basetemp):
    """The shard's result; a missing or unreadable junit (usage error, collection error, crash) leaves no failures
    or ran ids, and the exit code (never 0 then) and output tail say why."""
    try:
        failures, ran = parse_junit(junit, ids) if junit.exists() else ({}, set())
        problem = None if junit.exists() else "no junit.xml"
    except (ET.ParseError, ValueError) as error:
        failures, ran, problem = {}, set(), f"junit unreadable: {error}"
    summary, skips = SUMMARY.findall(output), LEAN_SKIPS.findall(output)
    index, count = parse_shard(shard)
    return {"sha": sha, "tier": tier, "index": index, "count": count, "argv": argv,
            "start": started.isoformat(), "end": ended.isoformat(), "elapsed": (ended - started).total_seconds(),
            "exit_code": code or int(problem is not None), "junit_problem": problem,
            "output_tail": output[-TAIL:] if problem or code else "",
            "summary": summary[-1] if summary else None, "lean_skips": skips[-1] if skips else None,
            "failures": [{"id": nodeid, "message": message} for nodeid, message in failures.items()],
            "collected": ids, "ran": sorted(ran), "root": str(ROOT), "basetemp": str(basetemp),
            **table_rows(WRITTEN in output), **machine()}


def format_report(result, key):
    lines = [f"SHARD {result['index']}/{result['count']} {result['tier']} {result['sha']}",
             f"summary: {result['summary']}", f"{result['lean_skips']}", f"elapsed: {result['elapsed']:.0f}s",
             f"exit code: {result['exit_code']}", f"ran {len(result['ran'])} of {len(result['collected'])} collected",
             f"tables written: {result['tables_written']}", f"failures: {len(result['failures'])}"]
    lines += [f"  FAILED {failure['id']} - {failure['message'][:200]}" for failure in result["failures"]]
    if result["junit_problem"]:
        lines += [f"JUNIT PROBLEM: {result['junit_problem']}", f"output tail:\n{result['output_tail']}"]
    return "\n".join([*lines, f"result: {key}"])


def run_argv(tier, shard, cores, tmp):
    """A shard's pytest argv: the full tier records the tables (conftest refuses that with `-m`), the fast tier not."""
    tier_args = [*markers(tier)] if tier == "fast" else ["--write-file-times", "--expect-failure", EXPECTED]
    return [sys.executable, "-m", "pytest", "--shard", shard, "-n", str(cores), "--dist", "loadfile",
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
    sha, tier = git("rev-parse", "HEAD"), args.tier
    if tier == "full" and (code := subprocess.run([sys.executable, "tools/lean_cache.py", "build"], cwd=ROOT).returncode):
        return code
    tmp = Path(tempfile.mkdtemp(prefix="shard-"))
    ids = collected_ids(tier, args.shard)
    argv = run_argv(tier, args.shard, os.cpu_count(), tmp)
    started = datetime.now(timezone.utc)
    code, output = stream(argv, environment(tier))
    result = build_result(sha, tier, args.shard, argv, started, datetime.now(timezone.utc), code, output, ids,
                          tmp / "junit.xml", tmp / "base")
    key = result_key(sha, tier, *parse_shard(args.shard))
    (tmp / "result.json").write_text(json.dumps(result))
    print(f"\n=== SHARD REPORT ===\n{format_report(result, key)}\nlocal copy: {tmp / 'result.json'}")
    open_store(args.store).put(key, json.dumps(result).encode())
    return result["exit_code"]


def load_results(store, sha, tier, count):
    """(index -> result, missing indices)."""
    found, missing = {}, []
    for index in range(1, count + 1):
        data = store.get(result_key(sha, tier, index, count))
        if data is None:
            missing.append(index)
        else:
            found[index] = json.loads(data)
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
    """``message`` without object addresses (` at 0x...`), the run's basetemp (tails kept) and checkout root."""
    return ADDRESS.sub(" at 0x?", message).replace(basetemp, "<tmp>").replace(root, "<root>")


def classify(nodeid, message, base_failures, base_ids):
    """`same on base`, `differs on base`, `passes on base` or `base not run` for a failure (messages normalised)."""
    if nodeid not in base_ids:
        return "base not run"
    if nodeid not in base_failures:
        return "passes on base"
    return "same on base" if base_failures[nodeid] == message else "differs on base"


def failure_map(results):
    """Id -> normalised message of the failures, but the expected one (the full tier's execution golden)."""
    return {failure["id"]: normalise(failure["message"], result["basetemp"], result["root"])
            for result in results for failure in result["failures"]
            if not (result["tier"] == "full" and failure["id"] == EXPECTED)}


def incomplete(result):
    """Why a shard's result does not show every collected test passing or failing, if so."""
    problems = []
    if missing := sorted(set(result["collected"]) - set(result["ran"])):
        problems.append(f"{len(missing)} collected ids did not run (first: {missing[0]})")
    code = result["exit_code"]
    if code not in (0, 1) or (code and not result["failures"]):
        problems.append(f"exit code {code} " + ("is neither 0 nor 1" if code > 1 else "with no failure listed")
                        + f" ({result['junit_problem']})")
    return problems


def load_base(store, sha, tier):
    """(failures, ran ids) of a complete base run; an incomplete one exits with the reason."""
    found = [(int(index), int(count), key) for key in store.keys(f"shard-runs/{sha}/{tier}/")
             if (match := re.search(r"/(\d+)-of-(\d+)\.json$", key)) for index, count in [match.groups()]]
    if not found:
        sys.exit(f"no base results for {sha}")
    counts = {count for _, count, _ in found}
    if len(counts) != 1 or {index for index, _, _ in found} != set(range(1, max(counts) + 1)):
        sys.exit(f"base {sha} has an incomplete or mixed set of shard results: {sorted(found)}")
    results = [json.loads(store.get(key)) for *_, key in found]
    if bad := {f"{result['index']}/{result['count']}": problem for result in results
               if (problem := incomplete(result))}:
        sys.exit(f"base {sha} is incomplete, so nothing can pass or fail the same on it: {bad}")
    return failure_map(results), {nodeid for result in results for nodeid in result["ran"]}


def table_refusal(found, missing, problems, unfinished, failures):
    """Why `--write-times` must not write, if anything: the run must be complete and clean, each shard with tables."""
    if missing:
        return f"shards {', '.join(f'{index}/{len(found) + len(missing)}' for index in missing)} are missing"
    if problems:
        return "the partition has problems"
    if unfinished:
        return f"shards {', '.join(f'{index}/{len(found)}' for index in sorted(unfinished))} are incomplete"
    if failures:
        return f"{len(failures)} unexpected failures"
    unwritten = [f"{index}/{result['count']}" for index, result in sorted(found.items()) if not result["tables_written"]]
    return f"shards {', '.join(unwritten)} wrote no tables" if unwritten else ""


def merge_tables(results):
    """Merge the shards' changed rows into the tables (`tests.conftest.merged_shards`)."""
    times, memory = merged_shards(*(json.loads((ROOT / table).read_text()) for table in TABLES),
                                  [(result["file_times"], result["file_memory"], result["collected"])
                                   for result in results])
    (ROOT / TABLES[0]).write_text(json.dumps(times, indent=1) + "\n")
    (ROOT / TABLES[1]).write_text(json.dumps(memory, indent=1) + "\n")


def require_checkout(sha):
    if (head := git("rev-parse", "HEAD")) != sha:
        sys.exit(f"this checkout must be at {sha}, it is at {head}")


def collect(args):
    require_checkout(args.sha)
    store = open_store(args.store)
    found, missing = load_results(store, args.sha, args.tier, args.shards)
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
    base_failures, base_ids = load_base(store, args.base, args.tier) if args.base else ({}, set())
    failures = failure_map(found.values())
    if args.tier == "full":
        print(f"excluded from failures and base comparison: expected execution-golden failure ({EXPECTED})")
    print(f"failures: {len(failures)}")
    for nodeid, message in failures.items():
        label = f" [{classify(nodeid, message, base_failures, base_ids)}]" if args.base else ""
        print(f"  FAILED {nodeid}{label} - {message[:200]}")
    if args.write_times:
        if refusal := table_refusal(found, missing, problems, unfinished, failures):
            print(f"--write-times refused: {refusal}")
            return 1
        merge_tables(found.values())
    return int(bool(problems or missing or failures or unfinished))


def pytest_run(tier, ids, cwd, tmp):
    """Run ``ids`` once (on all cores, by file, when many); (failures with normalised messages, ran ids). pytest
    splits a node id at every `::`, so a parameter id holding one runs its whole test function."""
    whole = {nodeid.partition("[")[0] for nodeid in ids if "::" in nodeid.partition("[")[2]}
    targets = dict.fromkeys(nodeid.partition("[")[0] if nodeid.partition("[")[0] in whole else nodeid for nodeid in ids)
    argv = [sys.executable, "-m", "pytest", *targets, "-p", "no:cacheprovider", f"--basetemp={tmp / 'base'}",
            f"--junitxml={tmp / 'junit.xml'}",
            *(["-n", str(os.cpu_count()), "--dist", "loadfile"] if len(ids) > SERIAL_LIMIT else []), *markers(tier)]
    stream(argv, environment(tier, cwd), cwd)
    failures, ran = parse_junit(tmp / "junit.xml", ids, lenient=True)
    return {nodeid: normalise(message, str(tmp / "base"), str(cwd)) for nodeid, message in failures.items()}, ran


def rerun(args):
    require_checkout(args.sha)
    found, missing = load_results(open_store(args.store), args.sha, args.tier, args.shards)
    if bad := {f"{index}/{args.shards}": problem for index, result in found.items() if (problem := incomplete(result))}:
        sys.exit(f"incomplete shards, so their failures are not the full picture: {bad}")
    if missing:
        print(f"MISSING shards: {', '.join(f'{index}/{args.shards}' for index in missing)}")
    failures = failure_map(found.values())
    if not failures:
        print("no failures to rerun")
        return int(bool(missing))
    tmp, ids = Path(tempfile.mkdtemp(prefix="rerun-")), list(failures)
    if args.at:
        git("fetch", "origin", args.at.removeprefix("origin/"))
        worktree = tmp / "worktree"
        git("worktree", "add", "--detach", str(worktree), "FETCH_HEAD")
        try:
            if args.tier == "full" and (code := subprocess.run([sys.executable, "tools/lean_cache.py", "build"],
                                                              cwd=worktree).returncode):
                sys.exit(f"the base's Lean build failed (exit {code})")
            present = set(collected_ids(args.tier, cwd=worktree))
            there = [nodeid for nodeid in ids if nodeid in present]
            again, ran = pytest_run(args.tier, there, worktree, tmp) if there else ({}, set())
        finally:
            git("worktree", "remove", "--force", str(worktree))
        verdicts = {nodeid: classify(nodeid, failures[nodeid], again, ran) for nodeid in ids}
        bad = [nodeid for nodeid, verdict in verdicts.items() if verdict != "same on base"]
    else:
        again, ran = pytest_run(args.tier, ids, ROOT, tmp)
        verdicts = {nodeid: "failed again" if nodeid in again else "passed on rerun (flaky in the shard)"
                    if nodeid in ran else "not run" for nodeid in ids}
        bad = [nodeid for nodeid, verdict in verdicts.items() if not verdict.startswith("passed")]
    print("\n=== RERUN REPORT ===")
    print("\n".join(f"{verdict}: {nodeid}" for nodeid, verdict in verdicts.items()))
    if flaky := [nodeid for nodeid, verdict in verdicts.items() if verdict.startswith("passed on rerun")]:
        print("FLAKY in the shard (passed on rerun):\n" + "\n".join(f"  {nodeid}" for nodeid in flaky))
    return int(bool(bad or missing))


def shard_prompt(index, args, sha):
    bootstrap = "sh tools/bootstrap.sh" + (" --lean" if args.tier == "full" else "")
    return (f"You are shard {index}/{args.shards} of a {args.tier}-tier test run at commit {sha}. In the Tensor-Engine "
            f"checkout run in the foreground: git fetch origin {args.ref} && git checkout --detach {sha} && "
            f"{bootstrap}. Then start the run fully detached (a tool timeout must not kill it): rm -f {MARKER}; setsid nohup python "
            f"tools/shard_run.py run {index}/{args.shards} --tier {args.tier} > {LOG} 2>&1 < /dev/null & "
            f"Then wait with foreground calls of `timeout 240 sh -c 'until [ -f {MARKER} ] || ! pgrep -f \"[s]hard_run.py run\" "
            f">/dev/null; do sleep 10; done'`, repeating until {MARKER} exists (it holds the exit code); if the run process "
            f"is gone and there is no marker, it died: reply with the tail of {LOG} instead. "
            f"Never kill a process you did not start, never "
            "edit code, never regenerate tests/golden/execution.txt. Then cat the log and reply with the text from "
            "'=== SHARD REPORT ===' through its 'local copy' line verbatim, then any error after it, and nothing else.")


def prompts(args):
    if args.sha:
        sha = args.sha
    else:
        git("fetch", "origin", args.ref)
        sha = git("rev-parse", f"origin/{args.ref}")
    print("\n\n".join(shard_prompt(index, args, sha) for index in range(1, args.shards + 1)))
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
        if name == "prompts":
            cmd.add_argument("--ref", required=True)
        if name in ("prompts", "collect", "rerun"):
            cmd.add_argument("--sha", required=name != "prompts")
    sub.choices["collect"].add_argument("--base")
    sub.choices["collect"].add_argument("--write-times", action="store_true")
    sub.choices["rerun"].add_argument("--at", metavar="BASE_REF")
    args = ap.parse_args(argv)
    return {"prompts": prompts, "run": run, "collect": collect, "rerun": rerun}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
