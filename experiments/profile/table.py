"""One row per profile: total sampled seconds and the share in each category, as a markdown table.

    python -m experiments.profile.table RATE STACKS... [--json OUT]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from experiments.profile.analyze import summarise

COLUMNS = (("rules", ("rule evaluation (defn/rulelang/primitives)",)),
           ("exponents", ("exponent algebra (exponents.py)",)),
           ("solve.py", ("derivation solve.py", "parameterize (rendering)")),
           ("LP exact", ("LP: exact rational (lp.py)",)), ("HiGHS", ("LP: HiGHS (C++)",)),
           ("frontend", ("frontend trace",)), ("core (Lean)", ("verified core (Lean)",)), ("torch", ("torch",)),
           ("other engine", ("other engine modules",)), ("child wait", ("waiting on a child process (lake, git, python)",)),
           ("tests/stdlib", ("other (tests, stdlib, import)",)))


def main() -> None:
    args = sys.argv[1:]
    out_path = None
    if "--json" in args:
        out_path = args[args.index("--json") + 1]
        args = args[:args.index("--json")]
    rate, paths = float(args[0]), args[1:]
    print("| profile | s | " + " | ".join(name for name, _ in COLUMNS) + " | fractions | gc |")
    print("|---|" + "---|" * (len(COLUMNS) + 3))
    saved = {}
    for path in paths:
        out = summarise([path], rate)
        saved[Path(path).stem] = out
        total = max(out["total_s"], 1e-9)
        cells = [f"{100 * sum(out['categories'].get(c, 0) for c in cats) / total:.0f}" for _, cats in COLUMNS]
        print(f"| {Path(path).stem} | {out['total_s']:.0f} | " + " | ".join(cells)
              + f" | {100 * out['in_fractions_s'] / total:.0f} | {100 * out['in_gc_s'] / total:.0f} |", flush=True)
    if out_path:
        Path(out_path).write_text(json.dumps(saved, indent=1))


if __name__ == "__main__":
    main()
