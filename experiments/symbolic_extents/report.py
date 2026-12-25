"""Summarise `plugin` logs: ``python -m experiments.symbolic_extents.report <log dir>... [--list]``."""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path


def load(directories: list[Path]) -> list[dict]:
    """The logs' rows, each certificate row given the outcome of the trace it ran in; a test a later log reran is read
    from that log only."""
    logs = [_load(directory) for directory in directories]
    reran = [{row["test"] for row in log} for log in logs]
    return [row for k, log in enumerate(logs) for row in log
            if not any(row["test"] in later for later in reran[k + 1:])]


def _load(directory: Path) -> list[dict]:
    rows = []
    for file in sorted(directory.glob("*.jsonl")):
        pending = []
        for line in file.read_text().splitlines():
            row = json.loads(line)
            pending.append(row)
            if row["kind"] == "trace":
                for r in pending:
                    r["trace"] = row["outcome"]
                rows += pending
                pending = []
        rows += pending
    return rows


def side(verdict: str) -> str:
    return "accept" if verdict.startswith("accept") else "refuse"


def kind(verdict: str) -> str:
    return re.match(r"\w+:?\s*(\w*)", verdict).group(1) if verdict.startswith("refuse:") or ":" in verdict[:8] else ""


def replay_class(row: dict) -> str:
    text = row["replay"]
    if text.startswith("accept"):
        return "accept"
    for key, pattern in (("extent", "computed from the runtime"), ("values", "computed from a model input's values"),
                         ("draw", "random draw"), ("state", "not replayed exactly"),
                         ("failed", "could not be replayed"),
                         ("axis", "output axis")):
        if pattern in text:
            return f"refuse/{key}"
    return "refuse/other"


def table(title: str, counts: collections.Counter) -> None:
    print(f"\n{title}")
    for key, n in sorted(counts.items(), key=lambda item: -item[1]):
        print(f"  {n:6d}  {key}")


def main() -> None:
    rows = load([Path(a) for a in sys.argv[1:] if not a.startswith("--")])
    listing = "--list" in sys.argv
    by = collections.defaultdict(list)
    for row in rows:
        by[row["kind"]].append(row)
    traces = by["trace"]
    print(f"traces {len(traces)} ({sum(t['outcome'] != 'ok' for t in traces)} refused), tests "
          f"{len({r['test'] for r in rows})}, symbolic runs {len(by['run'])}, plugin errors {len(by['plugin_error'])}")

    free = by["extent_free"]
    matrix, kinds, unique = collections.Counter(), collections.Counter(), collections.defaultdict(set)
    for r in free:
        cell = (replay_class(r), side(r["symbolic"]))
        matrix[cell] += 1
        detail = re.sub(r"\(.*", "", r["symbolic"]).strip()
        kinds[(replay_class(r), detail)] += 1
        unique[cell].add((r["node"], tuple(r["cone"]), detail))
    table("extent_free calls: (replay, symbolic)", matrix)
    table("extent_free: distinct (node, cone) per cell", collections.Counter({k: len(v) for k, v in unique.items()}))
    table("extent_free: (replay, symbolic verdict)", kinds)

    reasons = collections.Counter()
    for r in free:
        if side(r["replay"]) != side(r["symbolic"]):
            reason = re.sub(r"\bs\d+\b|\bu\d+\b", "s", r["symbolic"])[:110]
            reasons[(replay_class(r), reason, "input-free" if r["input_free"] else "reads inputs")] += 1
    table("extent_free disagreements, by symbolic reason", reasons)
    if listing:
        seen = set()
        for r in free:
            key = (r["node"], r["symbolic"][:60], replay_class(r))
            if side(r["replay"]) != side(r["symbolic"]) and key not in seen:
                seen.add(key)
                print(f"   {r['test'][-70:]} | {r['node']} | {r['replay'][:70]} | {r['symbolic'][:160]} | {r['cone']}")

    extent_refusal = re.compile(r"computed from the runtime|shape guard|Dynamo trace fixes|resolving a runtime|"
                                r"runtime (batch|position) extent")
    level = collections.Counter()
    current, groups = [], []
    for row in rows:        # a trace's rows precede its "trace" row
        current.append(row)
        if row["kind"] == "trace":
            groups.append(current)
            current = []
    for group in groups:
        calls = [r for r in group if r["kind"] in ("extent_free", "copy_extents")]
        builds = [b for r in group if r["kind"] == "run" for b in r["builds"]]
        policies = [v for r in group if r["kind"] == "dynamo_guards" for v in r["symbolic"]]
        if not calls and not builds and not policies:
            continue
        specialised = any(b.get("specialised") for b in builds)
        # a Dynamo guard false above takes one run of the model there, which is the shipped check: its verdict
        guard_refusal = any(
            any(v.startswith(("refuse:static", "refuse:unread")) for v in r["symbolic"])
            or r["replay"].startswith("refuse")
            and any(v.startswith(("refuse:pinned", "domain")) for v in r["symbolic"])
            for r in group if r["kind"] == "dynamo_guards")
        refuses = any(side(r["symbolic"]) == "refuse" for r in calls) or specialised or guard_refusal
        stated = any(b["domain"] or b["pinned"] for b in builds) or any(v.startswith("domain") for v in policies)
        outcome = group[-1]["outcome"]
        shipped = "accept" if outcome == "ok" else "refuse (extent)" if extent_refusal.search(outcome) \
            else "refuse (another reason)"
        level[(f"shipped {shipped}", "symbolic " + ("refuse" if refuses else "accept, domain stated" if stated
                                                    else "accept"))] += 1
    table("traces that asked a certificate or met a guard: (shipped trace, symbolic route up to its first refusal)",
          level)

    sources = collections.Counter()
    for r in by["run"]:
        for b in r["builds"]:
            for g, op in b.get("sources", {}).items():
                sources[(("pinned" if g in b["pinned"] else "domain"), op, re.sub(r"\d+", "N", g)[:60])] += 1
    table("stated-domain and pinning guards of the symbolic runs: (kind, fx op, guard)",
          collections.Counter(dict(sources.most_common(25))))
    print(f"\nsymbolic runs with a batch or position axis traced at one entry (not a symbol; the route would ask for "
          f"an example of 2 or more): {sum(any(b.get('unit') for b in r['builds']) for r in by['run'])} of "
          f"{len(by['run'])}")
    pins = collections.Counter(v for r in by["run"] for b in r["builds"] for v in b.get("pins", {}).values())
    table("unproved guards of the symbolic runs, by one run of the model where the guard is false", pins)

    copies = by["copy_extents"]
    agreement = collections.Counter()
    for r in copies:
        same = r["replay"] == r["symbolic"] if side(r["replay"]) == "accept" else side(r["symbolic"]) == "refuse"
        agreement[("same" if same else "differ", replay_class(r), re.sub(r"\(.*", "", r["symbolic"])[:40])] += 1
    table("copy_extents: (agreement, replay, symbolic)", agreement)
    if listing:
        for r in copies:
            if r["replay"] != r["symbolic"] and not (side(r["replay"]) == side(r["symbolic"]) == "refuse"):
                print(f"   {r['test'][-60:]} | {r['node']} | {r['replay'][:90]} | {r['symbolic'][:160]}")

    guards = collections.Counter()
    for r in by["dynamo_guards"]:
        policy = "refuse (extent traced at 0 or 1)" if any(v.startswith("refuse:static") for v in r["symbolic"]) else \
            "pin: one run of the model off it" if any(v.startswith("refuse:pinned") for v in r["symbolic"]) else \
            "accept, domain stated without a run" if any(v.startswith("domain") for v in r["symbolic"]) else \
            "accept, all guards proved or none"
        shipped = "refuse" if r["replay"].startswith("refuse") else \
            "accept, domain stated" if any(s.startswith("extent domain") for s in r["stated"]) else "accept"
        guards[(f"shipped {shipped}", f"symbolic {policy}")] += 1
    table("Dynamo guard checks: (shipped falsify-run-retrace, symbolic prove / pin / state)", guards)
    conjuncts = collections.Counter(v.split(" ")[0] for r in by["dynamo_guards"] for v in r["symbolic"])
    table("Dynamo guard conjuncts over input extents", conjuncts)

    run_builds = [b for r in by["run"] for b in r["builds"]]
    failed = collections.Counter(re.sub(r"^[^:]*: ", "", b["error"])[:70] for b in run_builds if b["error"])
    table(f"symbolic runs that stopped early ({sum(failed.values())} of {len(run_builds)} builds)", failed)
    table("symbolic runs: guard handling", collections.Counter({
        "guards recorded": sum(b["guards"] for b in run_builds),
        "proved by the core": sum(b["proved_guards"] for b in run_builds),
        "stated domain": sum(len(b["domain"]) for b in run_builds), "pinned": sum(len(b["pinned"]) for b in run_builds),
        "branches inside torch kernels (dropped)": sum(b.get("branches", 0) for b in run_builds),
        "coupled input extents": sum(len(b["coupled"]) for b in run_builds)}))
    unruled = collections.Counter()
    for b in run_builds:
        unruled.update(b["unruled"])
    table("ATen ops over a runtime extent with no stability rule (default: refuse)", unruled)

    replay = sum(r["seconds"] for r in free + copies if r["outer"]) + sum(r["seconds"] for r in by["dynamo_guards"])
    symbolic = sum(r["symbolic_seconds"] for r in free + copies)
    run_seconds = sum(r["seconds"] for r in by["run"])
    total = sum(t["seconds"] for t in traces)
    print(f"\nseconds: traces {total:.1f}; replay certificates {replay:.1f} ({100 * replay / max(total, 1e-9):.1f}% of "
          f"trace time; extent_free {sum(r['seconds'] for r in free if r['outer']):.1f}, copy_extents "
          f"{sum(r['seconds'] for r in copies if r['outer']):.1f}, dynamo_guards "
          f"{sum(r['seconds'] for r in by['dynamo_guards']):.1f}); symbolic {symbolic:.1f} (runs {run_seconds:.1f}, "
          f"{len(run_builds)} builds, {sum(r['nodes'] for r in by['run'])} fx nodes) -> "
          f"x{replay / max(symbolic, 1e-9):.2f}")
    for label, keep in (("community corpus", lambda t: "community_model_corpus" in t),
                        ("frontend tests", lambda t: "community_model_corpus" not in t)):
        part = [r for r in free + copies if keep(r["test"])]
        guard_seconds = sum(r["seconds"] for r in by["dynamo_guards"] if keep(r["test"]))
        print(f"  {label}: replay certificates {sum(r['seconds'] for r in part if r['outer']):.1f} s + guard checks "
              f"{guard_seconds:.1f} s, symbolic {sum(r['symbolic_seconds'] for r in part):.1f} s over "
              f"{sum(len(r['builds']) for r in by['run'] if keep(r['test']))} builds, traces "
              f"{sum(t['seconds'] for t in traces if keep(t['test'])):.1f} s")
    slow = sorted(free + copies + by["dynamo_guards"], key=lambda r: -r["seconds"])[:8]
    print("slowest replay certificates: " + ", ".join(f"{r['seconds']:.1f}s {r['kind']}" for r in slow))


if __name__ == "__main__":
    main()
