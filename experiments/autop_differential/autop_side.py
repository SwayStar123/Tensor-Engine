"""Runs in AutoP's venv: `python autop_side.py <case> <engine.json> <out.json>` solves the case's program with
`autop` and checks the engine's table (the keys AutoP knows) with `check`."""
from __future__ import annotations

import importlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _clean(value):
    return {k: float(v) for k, v in value.items()} if isinstance(value, dict) else value


EPS_MISS = "term:div:const^"      # AutoP's requirement that an eps track the quantity it is added to


def eps_only_repair(violations, table: dict) -> dict:
    """The missed eps keys moved by their misses, when eps misses are all the table has; else {}."""
    if not violations or not all(str(rule).startswith(EPS_MISS + "hp:eps/") for rule, _ in violations):
        return {}
    return {key: table[key] - float(miss) for key, miss in ((str(r)[len(EPS_MISS):], d) for r, d in violations)}


def main(case: str, engine_path: str, out_path: str) -> None:
    from autop import autop, check

    spec = importlib.import_module(f"cases.{case}")
    engine = json.loads(Path(engine_path).read_text())
    out = {}
    for name, run in spec.AUTOP_RUNS.items():
        kwargs = dict(run["kwargs"])
        program = run["program"]
        start = time.time()
        try:
            res = autop(program, **kwargs)
        except Exception as error:  # AutoP's refusal is a result here: the capability gap
            out[name] = {"refused": f"{type(error).__name__}: {error}", "seconds": time.time() - start}
            continue
        entry = {"exponents": _clean(res.exponents), "meets": bool(res.meets),
                 "intervals": {k: [float(a), float(b)] for k, (a, b) in res.intervals.items()},
                 "symmetries": [_clean(s) for s in res.symmetries],
                 "violations": [list(map(str, v)) for v in res.violations],
                 "warnings": [str(w) for w in res.warnings], "seconds": time.time() - start}
        table = {k: v for k, v in engine.get(name, {}).items() if isinstance(v, float) and k in res.exponents}
        entry["engine_unknown_keys"] = sorted(k for k in engine.get(name, {})
                                             if k not in res.exponents and not k.startswith("_") and k != "refused")
        if table:
            scaled = {"scaled": kwargs["scaled"]} if "scaled" in kwargs else {}
            c = check(program, kwargs["base"], kwargs["symbol"], table, **scaled)
            entry["check_engine"] = {"meets": bool(c.meets), "violations": [list(map(str, v)) for v in c.violations],
                                     "as_written": _clean(c.as_written), "checked": table}
            if repair := eps_only_repair(c.violations, table):
                again = check(program, kwargs["base"], kwargs["symbol"], table | repair, **scaled)
                entry["check_engine"]["eps_repair"] = {"meets": bool(again.meets), "keys": repair}
        out[name] = entry
    Path(out_path).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
