"""F1's cause: the eps readings of GPT-2's fused c_attn.weight without and with the shipped dropout (run from the repo root).

    python fleet/C09/eps_readings.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from functools import partial
from compare import table
from models import MODELS, NODROP
from tensor_engine import solve, ADAM
build, example, layouts = MODELS["gpt2"]
P = "model.transformer.h.0.attn.c_attn.weight"
for mode, b in (("nodrop", partial(build, **NODROP["gpt2"])), ("shipped", build)):
    traced, d, rules = table(b, example, layouts)
    other = solve._at_other_scale(d)
    print("#####", mode, "eps", rules[P].eps, "other:", type(other).__name__, str(other)[:300] if isinstance(other, Exception) else "")
    read = solve.labelled_eps_readings(d, ADAM, [P], other, solve._other_scale(d), None)
    if read is None:
        print(" labelled_eps_readings: None (a reading refused or not settled)")
        continue
    found, by_slice, per_entry, _ = read
    print(" readings:", sorted({(str(r.gradient), r.slice, r.upper) for r in found[P]}, key=str))
    print(" per_entry:", P in per_entry, "column blocks unread:", solve._column_blocks_unread(d, other, P))
    print(" eps_gradient:", d.params[P].eps_gradient, "unsettled:", d.unsettled[:3], d.eps_unsettled[:3])
    print(" None readings:", [r for r in found[P] if r.gradient is None])
    print(" all params with eps_gradient None:", [n for n, r in d.params.items() if r.eps_gradient is None and rules.get(n) and rules[n].eps is not None])
    print(" rule assumes eps-damped onset:", [n for n, r in rules.items() if any(s.name == "eps-damped onset" for s in r.assumes)])
