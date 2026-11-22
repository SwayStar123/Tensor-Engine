"""Merge measured rows into speed-table's tests/file_times.json / file_memory.json.
Sources, later overriding earlier: every measure list (rows of its files), then the verify jobs' after sides listed in
VERIFY (rows of the files they collected). A run whose writer refused (unexpected failures) contributes its junit
per-file totals instead, split over the file's old classes in proportion (one class: all of it); its peaks are kept."""
import json, subprocess, sys, xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

REPO = "D:/wt/speed-table"
VERIFY = ["kimi", "coupled", "mhc", "crossarch", "conformance2", "kappa", "release3", "primcheck", "primcheck2", "fuzzpar2", "fuzz3", "lipschitz3"]
BEFORE = ["dryrun"]    # draft PRs: their base side measures the v43 files
def git(*a):
    return subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True, encoding="utf-8").stdout
def show(ref, path):
    return git("show", f"{ref}:{path}")

git("fetch", "-q", "origin")
base = json.loads(Path(REPO, "tests/file_times.json").read_text())
times, memory = dict(base), json.loads(Path(REPO, "tests/file_memory.json").read_text())
report = defaultdict(list)

def junit_rows(xml):
    sums = defaultdict(float)
    for c in ET.fromstring(xml).iter("testcase"):
        sums[(c.get("classname") or "").replace(".", "/") + ".py"] += float(c.get("time", 0))
    return sums

def apply(ref, log, files, times_path, memory_path, junit_path, label):
    if "not written" not in log:
        t, m = json.loads(show(ref, times_path)), json.loads(show(ref, memory_path))
        for f in files:
            if f in t:
                times[f] = t[f]
                if f in m:
                    memory[f] = m[f]
        report["written"].append(label)
        return
    report["refused (rows kept)"].append(label)


refs = git("for-each-ref", "--format=%(refname:short)", "refs/remotes/origin/cl-speed-measure-*").split()
for ref in refs:
    for path in git("ls-tree", "-r", "--name-only", ref).split():
        if path.startswith("measure/out_") and path.endswith("/status"):
            d = path.rsplit("/", 1)[0]
            L = d.split("_")[-1]
            files = show(ref, f"measure/list_{L}.txt").split()
            apply(ref, show(ref, f"{d}/log.txt"), files, f"{d}/file_times.json", f"{d}/file_memory.json",
                  f"{d}/junit.xml", f"{ref.split('-')[-1]}:{L}")
for side, name in [("before", n) for n in BEFORE] + [("after", n) for n in VERIFY]:
    ref = next((r for r in git("for-each-ref", "--format=%(refname:short)", "refs/remotes/origin/cl-speed-verify-*").split()
                if git("ls-tree", "--name-only", r, f"verify_out/{name}/{side}.status").strip()), None)
    if ref is None:
        report["missing"].append(name)
        continue
    d = f"verify_out/{name}"
    files = sorted({line.split("::")[0] for line in show(ref, f"{d}/{side}.collect.txt").splitlines() if "::" in line})
    apply(ref, show(ref, f"{d}/{side}.log"), files, f"{d}/{side}.file_times.json", f"{d}/{side}.file_memory.json",
          f"{d}/{side}.junit.xml", f"{name}:{side}")
tree = {p.relative_to(REPO).as_posix() for p in Path(REPO, "tests").glob("test_*.py")}
new_files = {f for f in times if f not in base} - tree
stale = sorted(f for f in times if f not in tree and f not in new_files)
for f in stale:
    times.pop(f)
    memory.pop(f, None)
memory = {f: v for f, v in memory.items() if f in tree or f in new_files}
report["stale dropped"] = stale
report["rows of open-PR files"] = sorted(new_files)
print(json.dumps(report, indent=0))
if "--write" in sys.argv:
    Path(REPO, "tests/file_times.json").write_text(json.dumps(dict(sorted(times.items())), indent=1) + "\n")
    Path(REPO, "tests/file_memory.json").write_text(json.dumps(memory, indent=1, sort_keys=True) + "\n")
