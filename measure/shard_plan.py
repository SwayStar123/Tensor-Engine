"""Shard plan from speed-table's merged file_times.json: conftest's LPT over units (rulecheck corpus readers = one unit),
each shard's wall estimated as max(load / workers, longest file). Usage: shard_plan.py N [N ...]"""
import json, math, re, sys
from pathlib import Path
REPO = Path("D:/wt/speed-table")
times = json.loads((REPO / "tests/file_times.json").read_text())
files = sorted(p.relative_to(REPO).as_posix() for p in (REPO / "tests").glob("test_*.py"))
extra = [f for f in times if f not in files and Path(REPO, f).name.startswith("test_")]   # split files of open PRs
files += [f for f in extra if not any(f == g for g in files)]
w = {f: math.fsum(times.get(f, {}).values()) for f in files}
known = sorted(v for v in w.values() if v > 0)
med = known[len(known) // 2]
w = {f: (v if v > 0 else med) for f, v in w.items()}
reader = re.compile(r"rulecheck_differential_shared")
unit_of = {}
for f in files:
    p = REPO / f
    if p.exists() and reader.search(p.read_text(encoding="utf-8", errors="ignore")) and "rulecheck_differential" in f:
        unit_of[f] = "rulecheck corpus"
units = {}
for f, v in w.items():
    units.setdefault(unit_of.get(f, f), []).append((v, f))
total = sum(w.values())
print(f"files {len(files)} (+{len(extra)} from open PRs), total {total:.0f} worker-s, median fallback {med:.1f}")
print("largest units:", sorted(((round(sum(v for v, _ in m)), u) for u, m in units.items()), reverse=True)[:6])
for n in map(int, sys.argv[1:]):
    loads, longest = [0.0] * n, [0.0] * n
    for u in sorted(units, key=lambda u: (-sum(v for v, _ in units[u]), u)):
        i = loads.index(min(loads))
        loads[i] += sum(v for v, _ in units[u])
        longest[i] = max(longest[i], max(v for v, _ in units[u]))
    walls = [max(l / 4, m) for l, m in zip(loads, longest)]
    print(f"N={n}: max shard wall ~{max(walls)/60:.1f} min (load/4 {max(loads)/4/60:.1f}, longest file {max(longest)/60:.1f})")
