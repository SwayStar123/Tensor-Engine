"""`python -m experiments.autop_differential.run <case> [...]`: the engine's tables, then AutoP's solve and its check of
the engine's table (in AutoP's venv), then one side-by-side markdown table per run, under results/autop_differential/."""
from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "results" / "autop_differential"
AUTOP_PYTHON = os.environ.get("AUTOP_PYTHON", "/home/user/autop_venv/bin/python")


def fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:+g}"
    return str(v)


def side_by_side(case: str, engine: dict, autop: dict) -> str:
    lines = [f"# {case}"]
    for run, a in autop.items():
        e = engine.get(run, {})
        if "refused" in a or "refused" in e:
            lines += ["", f"## {run}: refused", "", f"- engine: {e.get('refused', 'answers')}",
                      f"- AutoP: {a.get('refused', 'answers')}"]
            if "refused" in a:
                continue
        chk = a.get("check_engine", {})
        notes = {k: v for k, v in e.items() if k.startswith("_")}
        e = {k: v for k, v in e.items() if k != "refused" and not k.startswith("_")}
        lines += ["", f"## {run}: AutoP meets={a['meets']} ({a['seconds']:.0f} s); "
                      f"AutoP check of the engine's table: meets={chk.get('meets')}", "",
                  "| key | engine | AutoP | AutoP range | equal |", "|---|---|---|---|---|"]
        for k in sorted(set(e) | set(a["exponents"])):
            ae, ee = a["exponents"].get(k), e.get(k)
            lo, hi = a["intervals"].get(k, [ae, ae]) if ae is not None else (None, None)
            if ae is None or ee is None:
                same = "n/a"
            else:
                same = "yes" if isinstance(ee, float) and lo - 1e-9 <= ee <= hi + 1e-9 else "NO"
            lines.append(f"| {k} | {fmt(ee)} | {fmt(ae)} | {'' if lo == hi else f'[{lo:+g}, {hi:+g}]'} | {same} |")
        if a["symmetries"]:
            lines += ["", "AutoP's exact symmetries: " + "; ".join(
                ", ".join(f"{k} {v:+g}" for k, v in s.items()) for s in a["symmetries"])]
        if chk.get("violations"):
            lines += ["", "AutoP check of the engine's table misses: " + "; ".join(
                f"{r} by {d}" for r, d in chk["violations"][:12])]
        if not a["meets"]:
            lines += ["", "AutoP's own answer misses: " + "; ".join(f"{r} by {d}" for r, d in a["violations"][:12])]
        for k, v in notes.items():
            lines += ["", f"engine {k[1:]}: {v}"]
        if a.get("engine_unknown_keys"):
            lines += ["", "engine keys AutoP has no hyperparameter for: " + ", ".join(a["engine_unknown_keys"])]
    return "\n".join(lines) + "\n"


def main(cases: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for case in cases:
        module = importlib.import_module(f"experiments.autop_differential.cases.{case}")
        engine_path, autop_path = OUT / f"{case}.engine.json", OUT / f"{case}.autop.json"
        engine_path.write_text(json.dumps(module.engine_tables(), indent=1))
        subprocess.run([AUTOP_PYTHON, str(HERE / "autop_side.py"), case, str(engine_path), str(autop_path)],
                       check=True, cwd=HERE)
        report = side_by_side(case, json.loads(engine_path.read_text()), json.loads(autop_path.read_text()))
        (OUT / f"{case}.md").write_text(report)
        print(report)


if __name__ == "__main__":
    main(sys.argv[1:])
