"""Freeze the engine's answer for one blind case: python freeze.py <case_dir>.

<case_dir>/engine_case.py defines freeze() -> dict(traced=, derivation=, rules=, optimizer=) (optimizer: the engine
descriptor; plus model=, a built
base model whose torch parameter names are mapped to engine names). Writes <case_dir>/engine/{table.txt, rules.json, stated.txt, lint.txt, commit.txt}.
"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import torch

torch.set_num_threads(2)
FROZEN = "36fae2e31"   # origin/master when wave 7 started
case = Path(sys.argv[1]).resolve()
out = case / "engine"
out.mkdir(exist_ok=True)
spec = importlib.util.spec_from_file_location("engine_case", case / "engine_case.py")
module = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(case))
spec.loader.exec_module(module)
frozen = module.freeze()
traced, derivation, rules, optimizer = (frozen[k] for k in ("traced", "derivation", "rules", "optimizer"))

from tensor_engine import export_rules, format_table, lint  # noqa: E402

repo = Path(__file__).resolve().parents[3]
frozen_at = subprocess.check_output(["git", "-C", str(repo), "rev-parse", FROZEN], text=True)
subprocess.check_call(["git", "-C", str(repo), "diff", "--quiet", FROZEN, "--", "tensor_engine"])
(out / "commit.txt").write_text(frozen_at)
(out / "table.txt").write_text(format_table(rules) + "\n")
(out / "stated.txt").write_text("".join(f"{a.name}: {a.statement}\n" for a in derivation.stated))
names = {name: traced.engine_name(name) for name, _ in frozen["model"].named_parameters()}
(out / "names.json").write_text(json.dumps(names, indent=1))
try:
    document = export_rules(derivation, rules, optimizer=optimizer, base_sizes=traced.bases, include_provenance=False)
    (out / "rules.json").write_text(json.dumps(document, indent=1, default=str))
except Exception as error:  # the table is the frozen answer; the export is a convenience
    (out / "rules.json.error").write_text(repr(error))
try:
    (out / "lint.txt").write_text("".join(f"{finding}\n" for finding in lint(traced, optimizer)))
except Exception as error:
    (out / "lint.txt").write_text(f"lint failed: {error!r}\n")
for key in ("factors", "issues", "undetermined"):
    value = getattr(derivation, key, None)
    try:
        value = value() if callable(value) else value
    except Exception as error:  # an engine crash in a report is recorded, the table stays the frozen answer
        (out / f"{key}.error.txt").write_text(f"{error!r}\n")
        continue
    if value:
        (out / f"{key}.txt").write_text(f"{value}\n")
print("FROZEN", case.name)
