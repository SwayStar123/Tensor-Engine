"""F200-S19: a weight wrongly zero-initialised (init_std None), and one initialised where the derivation says zero."""
from __future__ import annotations

import sys
from dataclasses import replace

sys.path.insert(0, "fleet/S19")
from plant_sweep import ADAM, KW, conformance, mlp, verdict


def zeroed(name):
    def edit(rules):
        rules[name] = replace(rules[name], init_std=None)
        return rules
    return edit


for name in ("W_h1", "W_out", "b_h1"):
    try:
        checks = conformance(mlp(), ADAM, "width", **KW, edit_rules=zeroed(name))
        state, lines = verdict(checks)
        print(f"{state} zero-init {name}: {len(checks)} rows; {[l[:140] for l in lines[:3]]}", flush=True)
    except Exception as error:
        print(f"RAISED zero-init {name}: {type(error).__name__}: {str(error)[:200]}", flush=True)
