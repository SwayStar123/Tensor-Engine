"""F200-V24: `validate.verify` (trace, derive, render, module conformance) on one model; writes a JSON report.
python -m fleet.V24.run <model> [--ratios 1,4,16] [--max-seeds N]"""
import argparse
import json
import time
import traceback

from tensor_engine import ADAM, validate
from tensor_engine.assumptions import DataLaw
from tensor_engine.objectives import MSE
from tensor_engine.core import available as core_available

from fleet.V24.models import MODELS

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("--base", type=int, default=32)
p.add_argument("--ratios", default="1,4,16")
p.add_argument("--max-seeds", type=int, default=64)
a = p.parse_args()
build, example, layouts, objective = MODELS[a.model]
ratios = tuple(int(r) for r in a.ratios.split(","))
out = {"model": a.model, "base": a.base, "ratios": ratios, "core": core_available()}
t0 = time.time()
try:
    v = validate.verify(lambda width: build(width), example, layouts, ADAM, {"width": (a.base, 2 * a.base)},
                        objective=objective, ratios={"width": ratios}, max_seeds=a.max_seeds,
                        data_law=DataLaw(gaussian_target_rms=1.0) if objective is MSE else None)
    out["refused"] = v.refused
    out["seeds"] = (v.pilot_seeds, v.seeds)
    if v.result is not None:
        checks = v.result["width"]
        failing, unresolved = validate.gate(tuple(checks), validate.SMALL_SIZES, v.result.level)
        out.update(n_checks=len(checks), level=v.result.level, failing=failing, unresolved=unresolved,
                   unobservable=[str(u) for u in v.result.unobservable],
                   unchecked={f"{q}/{n}": r for (q, n), r in v.result.unchecked.get("width", {}).items()},
                   checks=[str(c) for c in checks])
    from tensor_engine.verification import summary
    out["summary"] = summary(v.rules)
except Exception as e:  # a trace/derive refusal raises here: record it verbatim
    out["error"] = f"{type(e).__name__}: {e}"
    out["traceback"] = traceback.format_exc()[-4000:]
out["seconds"] = round(time.time() - t0, 1)
with open(f"fleet/V24/out/{a.model}.json", "w") as f:
    json.dump(out, f, indent=1, default=str)
print(a.model, "error" if "error" in out else ("refused" if out.get("refused") else "answered"), out["seconds"])
