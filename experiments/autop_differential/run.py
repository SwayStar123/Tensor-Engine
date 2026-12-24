"""`python -m experiments.autop_differential.run [--autop-python PATH] <case> [...]`: the engine's tables, then AutoP's
solve and its check of the engine's table (in AutoP's interpreter; `AUTOP_PYTHON` also names it), then one side-by-side
markdown table per run, under results/autop_differential/."""
from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "results" / "autop_differential"


def fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:+g}"
    return str(v)


def verdict(ee, ae, interval, refused: bool, symmetric: bool) -> str:
    """The `equal` column; `symmetric`: AutoP's check of the whole table (no key as written) meets."""
    if ae is not None and (refused or (isinstance(ee, str) and ee.startswith("Undetermined"))):
        return "refused"
    if ae is not None and isinstance(ee, str):
        return "text"
    if ae is None or ee is None:
        return "n/a"
    lo, hi = interval
    if lo - 1e-9 <= ee <= hi + 1e-9:
        return "yes"
    return "sym" if symmetric else "NO"


def check_line(chk: dict, column: str) -> str:
    subject = f"AutoP check of the {column} table"
    if not chk:
        return f"{subject}: none"
    if chk["as_written"]:
        return f"{subject}: partial (keys as written: {', '.join(chk['as_written'])}), meets={chk['meets']}"
    return f"{subject}: meets={chk['meets']}"


def run_section(run: str, e: dict, a: dict) -> list[str]:
    refused = e.get("refused")
    notes = {k: v for k, v in e.items() if k.startswith("_")}
    column = notes.pop("_column", "engine")
    e = {k: v for k, v in e.items() if k != "refused" and not k.startswith("_")}
    lines = []
    if "refused" in a or refused:
        lines += ["", f"## {run}: refused", "", f"- engine: {refused or 'answers'}",
                  f"- AutoP: {a.get('refused', 'answers')}"]
    if "refused" in a:
        if e:
            lines += ["", f"| key | {column} |", "|---|---|", *(f"| {k} | {fmt(v)} |" for k, v in sorted(e.items()))]
        return lines + [line for k, v in notes.items() for line in ("", f"{column} {k[1:]}: {v}")]
    chk = a.get("check_engine", {})
    symmetric = bool(chk) and chk["meets"] and not chk["as_written"]
    lines += ["", f"## {run}: AutoP meets={a['meets']} ({a['seconds']:.0f} s); {check_line(chk, column)}", "",
              f"| key | {column} | AutoP | AutoP range | equal |", "|---|---|---|---|---|"]
    for k in sorted(set(e) | set(a["exponents"])):
        ae, ee = a["exponents"].get(k), e.get(k)
        lo, hi = a["intervals"].get(k, [ae, ae]) if ae is not None else (None, None)
        same = verdict(ee, ae, (lo, hi), bool(refused), symmetric)
        lines.append(f"| {k} | {fmt(ee)} | {fmt(ae)} | {'' if lo == hi else f'[{lo:+g}, {hi:+g}]'} | {same} |")
    if a["symmetries"]:
        lines += ["", "AutoP's exact symmetries: " + "; ".join(
            ", ".join(f"{k} {v:+g}" for k, v in s.items()) for s in a["symmetries"])]
    if chk.get("violations"):
        lines += ["", f"AutoP check of the {column} table misses: " + "; ".join(
            f"{r} by {d}" for r, d in chk["violations"][:12])]
    if repair := chk.get("eps_repair"):
        moved = ", ".join(f"{k} at {v:+g}" for k, v in repair["keys"].items())
        lines += ["", f"Every miss is an eps. With only {moved}: meets={repair['meets']} (a NO row above may only be "
                      "that miss seen through a symmetry)."]
    if not a["meets"]:
        lines += ["", "AutoP's own answer misses: " + "; ".join(f"{r} by {d}" for r, d in a["violations"][:12])]
    for k, v in notes.items():
        lines += ["", f"{column} {k[1:]}: {v}"]
    if a.get("engine_unknown_keys"):
        lines += ["", f"{column} keys AutoP has no hyperparameter for: " + ", ".join(a["engine_unknown_keys"])]
    return lines


def side_by_side(case: str, engine: dict, autop: dict) -> str:
    lines = [f"# {case}"]
    for run, a in autop.items():
        lines += run_section(run, engine.get(run, {}), a)
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description="Engine tables next to AutoP's.")
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--autop-python", default=os.environ.get("AUTOP_PYTHON"),
                        help="interpreter of the venv holding AutoP (default: $AUTOP_PYTHON)")
    args = parser.parse_args(argv)
    if not args.autop_python:
        parser.error("name AutoP's interpreter with --autop-python or AUTOP_PYTHON")
    OUT.mkdir(parents=True, exist_ok=True)
    for case in args.cases:
        module = importlib.import_module(f"experiments.autop_differential.cases.{case}")
        engine_path, autop_path = OUT / f"{case}.engine.json", OUT / f"{case}.autop.json"
        engine_path.write_text(json.dumps(module.engine_tables(), indent=1))
        subprocess.run([args.autop_python, str(HERE / "autop_side.py"), case, str(engine_path), str(autop_path)],
                       check=True, cwd=HERE)
        report = side_by_side(case, json.loads(engine_path.read_text()), json.loads(autop_path.read_text()))
        (OUT / f"{case}.md").write_text(report)
        print(report)


if __name__ == "__main__":
    main(sys.argv[1:])
