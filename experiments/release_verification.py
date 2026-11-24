"""The release's verification of the rows the suite lists as underpowered (`tests/known_misses.py`, category
"underpowered", release models): the suite's own checks (`tests/test_release_checks.py`) on fresh seeds, at the design
PLAN fixes before any run, every row read at one level, ERROR_RATE over the verified rows. The suite's 16 / 48-seed
design stays the ratchet; this runs once per release on cloud compute, one part per (model, group) (`run`, recorded
in DIR with its head and plan), and `report` prints the verdicts for findings.

PLAN's seeds are the power rule's (`Check.seeds_needed` at the plan's level) on the rows as listed at head 748a74f,
from their recorded se: 144 first-step seeds cover all 56 law rows (at most 134 needed); 256 conformance seeds cover 56
of V4.1's 59 (three need 391-519, left underpowered rather than double V4.1's cost)."""
import argparse
import json
import subprocess
from pathlib import Path

PLAN = {"first_seed": 1000, "rows": 115, "seeds": {"release first step": 144, "release conformance": 256}}
DIR = Path(__file__).with_name("release_verification")
CHECKS = {"release first step": "_first_steps", "release conformance": "_conformance"}


def rows() -> dict:
    """{(model, group): [check key]} of the release models' rows listed underpowered."""
    from tests.known_misses import MISSES
    out = {}
    for miss in MISSES:
        if miss.model and miss.value == "underpowered":
            out.setdefault((miss.model, miss.group), []).append(miss.key)
    return out


def level() -> float:
    from tensor_engine.validate import ERROR_RATE
    n = sum(map(len, rows().values()))
    if n != PLAN["rows"]:
        raise ValueError(f"{n} rows are listed underpowered; the plan was fixed for {PLAN['rows']}")
    return ERROR_RATE / n


def _head() -> str:
    if subprocess.run(["git", "diff", "--quiet", "HEAD"]).returncode:
        raise RuntimeError("uncommitted changes: a verification part records the head it ran on")
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def _path(model: str, group: str) -> Path:
    return DIR / f"{model.replace(' ', '_')}__{group.replace(' ', '_')}.json"


def run(model: str, group: str) -> dict:
    """One part: ``model``'s listed underpowered rows of ``group`` on PLAN's seeds, read by the suite's `_missed` at
    `level` ("pass" where nothing fails or is unresolved)."""
    from tests import test_release_checks as checks_module
    head, keys = _head(), rows()[model, group]
    build = getattr(checks_module, CHECKS[group])
    checks = build(model, first_seed=PLAN["first_seed"], seeds=PLAN["seeds"][group])
    found = checks_module._missed({key: checks[key] for key in keys}, level=level())
    part = {"head": head, "plan": PLAN, "level": level(), "model": model, "group": group,
            "rows": {repr(key): {"verdict": found[key][0] if key in found else "pass",
                                 "reading": found[key][1] if key in found else str(checks[key])} for key in keys}}
    DIR.mkdir(exist_ok=True)
    _path(model, group).write_text(json.dumps(part, indent=1) + "\n", encoding="utf-8")
    return part


def report() -> str:
    """The verdicts of every part, each on PLAN and on one head; a part missing is named."""
    lines = []
    for model, group in sorted(rows()):
        path = _path(model, group)
        if not path.exists():
            lines.append(f"{model}, {group}: not run")
            continue
        part = json.loads(path.read_text(encoding="utf-8"))
        if part["plan"] != PLAN:
            raise ValueError(f"{path}: run on another plan")
        verdicts = [row["verdict"] for row in part["rows"].values()]
        counts = ", ".join(f"{verdicts.count(v)} {v}" for v in sorted(set(verdicts)))
        lines.append(f"{model}, {group} (head {part['head'][:9]}, level {part['level']:.2e}): {counts}")
        lines += [f"  {key}: {row['verdict']}: {row['reading']}" for key, row in part["rows"].items()
                  if row["verdict"] != "pass"]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("run", "report"))
    parser.add_argument("--model")
    parser.add_argument("--group", choices=tuple(CHECKS))
    args = parser.parse_args(argv)
    if args.command == "run":
        part = run(args.model, args.group)
        print(f"{args.model}, {args.group}: {len(part['rows'])} rows")
    print(report())


if __name__ == "__main__":
    main()
