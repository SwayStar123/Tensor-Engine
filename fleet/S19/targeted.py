"""F200-S19: targeted plants the sweep's defaults do not reach: decay and beta clocks at later steps, with a decay
actually executed (`base_weight_decay`), all hidden-layer rules a full unit off."""
from __future__ import annotations

import sys
from fractions import Fraction

sys.path.insert(0, "fleet/S19")
from plant_sweep import ADAM, KW, conformance, mlp, shifted, verdict

CASES = [
    ("weight_decay", Fraction(1), dict(step=2, base_weight_decay=0.1)),
    ("weight_decay", Fraction(-1), dict(step=2, base_weight_decay=0.1)),
    ("weight_decay", Fraction(1), dict(step=4, base_weight_decay=10.0)),
    ("one_minus_beta1", Fraction(-1), dict(step=4)),
    ("one_minus_beta2", Fraction(-1), dict(step=4)),
    ("one_minus_beta1", Fraction(-1, 2), dict(step=4)),
]
for quantity, shift, extra in CASES:
    try:
        clean = verdict(conformance(mlp(), ADAM, "width", **KW, **extra))[0]
        checks = conformance(mlp(), ADAM, "width", **KW, **extra, edit_rules=shifted("W_h1", quantity, shift))
        state, lines = verdict(checks)
        rows = sorted({c.quantity for c in checks})
    except Exception as error:
        clean, state, lines, rows = "?", "RAISED", [f"{type(error).__name__}: {str(error)[:200]}"], []
    print(f"{state:10s} (clean {clean}) W_h1 {quantity} {float(shift):+.1f} {extra} rows={rows} {lines[:1]}", flush=True)
