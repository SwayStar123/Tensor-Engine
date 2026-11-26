"""Once per release: the rows `tests/release_status.py` reads underpowered (its committed status is the pre-specified
row set), re-read by the suite's checks on fresh seeds at PLAN's design, one level (ERROR_RATE over every such row);
one part per (model, group) into DIR, kept as checks so a part runs before the others, and `report` reads every part
at that level for findings. A first-step part steps only its rows' groups (`_first_steps(only=...)`); a conformance
part measures only its rows' axes."""
import argparse
import pickle
import subprocess
from pathlib import Path

PLAN = {"first_seed": 1000, "seeds": {"release first step": 144, "release conformance": 256}}
DIR = Path(__file__).resolve().parents[1] / "results" / "release_verification"     # gitignored
CHECKS = {"release first step": "_first_steps", "release conformance": "_conformance"}


def rows(complete: bool = True) -> dict:
    """{(model, group): [check key]} of the release models' rows read underpowered (``complete``: every model's
    status present, else it raises)."""
    from tests.release_status import status
    out = {}
    for (model, group), found in status(complete=complete).items():
        keys = [key for key, (state, _) in found.items() if state == "underpowered"]
        if keys:
            out[model, group] = keys
    return out


def level() -> float:
    """ERROR_RATE over every underpowered row of every release model."""
    from tensor_engine.validate import ERROR_RATE
    return ERROR_RATE / sum(map(len, rows().values()))


def _head() -> str:
    root = Path(__file__).resolve().parents[1]
    if subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=root).returncode:
        raise RuntimeError("uncommitted changes: a verification part records the head it ran on")
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                          cwd=root).stdout.strip()


def _path(model: str, group: str) -> Path:
    return DIR / f"{model.replace(' ', '_')}__{group.replace(' ', '_')}.pkl"


def run(model: str, group: str) -> int:
    """One part: ``model``'s underpowered rows of ``group`` measured on PLAN's seeds, kept with the head and plan;
    returns the rows measured."""
    from tests import test_release_checks as checks_module
    found = rows(complete=False)
    if (model, group) not in found:
        raise ValueError(f"{model}, {group}: no underpowered rows to verify")
    head, keys = _head(), found[model, group]
    build = getattr(checks_module, CHECKS[group])
    narrow = ({"only": tuple(sorted({key[2].split(" -> ")[0] for key in keys}))} if group == "release first step"
              else {"axes": tuple(sorted({key[0] for key in keys}))})
    checks = build(model, first_seed=PLAN["first_seed"], seeds=PLAN["seeds"][group], **narrow)
    DIR.mkdir(parents=True, exist_ok=True)
    _path(model, group).write_bytes(pickle.dumps({"head": head, "plan": PLAN, "rows": {k: checks[k] for k in keys}}))
    return len(keys)


def report() -> str:
    """Every part's rows read by the suite's `_missed` at `level`, their premise too ("pass" where nothing fails or is
    unresolved), each part on PLAN and on one head; a part missing is named."""
    from tests import test_release_checks as checks_module
    lines, heads, at = [], set(), level()
    lines.append(f"level {at:.2e} over {sum(map(len, rows().values()))} rows")
    for (model, group), keys in sorted(rows().items()):
        path = _path(model, group)
        if not path.exists():
            lines.append(f"{model}, {group}: not run")
            continue
        part = pickle.loads(path.read_bytes())
        if part["plan"] != PLAN or set(part["rows"]) != set(keys):
            raise ValueError(f"{path}: run on another plan or row set")
        heads.add(part["head"])
        if len(heads) > 1:
            raise ValueError(f"{path}: run on another head than the parts before it ({sorted(heads)})")
        found = checks_module._missed(part["rows"], level=at, premise=at)
        verdicts = {key: found[key][0] if key in found else "pass" for key in keys}
        counts = ", ".join(f"{list(verdicts.values()).count(v)} {v}" for v in sorted(set(verdicts.values())))
        lines.append(f"{model}, {group} (head {part['head'][:9]}): {counts}")
        lines += [f"  {key}: {verdict}: {found[key][1]}" for key, verdict in verdicts.items() if verdict != "pass"]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("run", "report"))
    parser.add_argument("--model")
    parser.add_argument("--group", choices=tuple(CHECKS))
    args = parser.parse_args(argv)
    if args.command == "run" and not (args.model and args.group):
        parser.error("run needs --model and --group")
    if args.command == "run":
        print(f"{args.model}, {args.group}: {run(args.model, args.group)} rows")
    else:
        print(report())


if __name__ == "__main__":
    main()
