"""Accumulation error growth against `precision.accumulation`'s exponents, three seeds.

Recursive sums of K terms with every partial sum rounded to bf16 / fp16 (`experiments/precision_emulation.py`), for
random-sign terms (an independent sum), positive terms (aligned) and repeated positive terms (Higham-Mary's adversarial
constant vectors). Reported per case: the log-log slope of the rms relative error over K below the predicted stagnation
size, against the predicted K/2 (mean-independent errors) or K (worst case), and the error over its bound u sqrt(K).

    python -m experiments.precision_accumulation
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.precision_emulation import DTYPES, relative_rms_error
from experiments.reporting import slope
from tensor_engine.formats import BF16, FP16

ROWS = 512
LENGTHS = [2 ** p for p in range(4, 13)]
LAWS = {
    "random sign": lambda g, k: torch.randn(ROWS, k, dtype=torch.float64, generator=g),
    "positive": lambda g, k: torch.rand(ROWS, k, dtype=torch.float64, generator=g),
    "repeated": lambda g, k: (0.5 + 0.5 * torch.rand(ROWS, 1, dtype=torch.float64, generator=g)).expand(ROWS, k),
}
GAIN = {"random sign": 0.5, "positive": 1.0, "repeated": 1.0}     # |sum| / |term| exponent in K


def main():
    out = []
    for fmt in (BF16, FP16):
        u = float(fmt.unit_roundoff)
        for law, draw in LAWS.items():
            stagnation = u ** (-1 / GAIN[law])        # u K^gain = 1 (typical-term absorption)
            for stochastic in (False, True):
                for seed in range(3):
                    errors = [relative_rms_error(draw(torch.Generator().manual_seed(1000 * seed + k), k),
                                                 DTYPES[fmt.name], stochastic, seed) for k in LENGTHS]
                    fit = [(k, e) for k, e in zip(LENGTHS, errors) if k <= stagnation / 4]
                    predicted = 1.0 if law == "repeated" and not stochastic else 0.5
                    row = {"format": fmt.name, "law": law, "rounding": "stochastic" if stochastic else "nearest",
                           "seed": seed, "predicted_slope": predicted, "stagnation_K": stagnation,
                           "slope_below_stagnation": slope(*zip(*fit)),
                           "error_over_bound": [e / (u * np.sqrt(k)) for k, e in zip(LENGTHS, errors)],
                           "lengths": LENGTHS, "errors": errors}
                    out.append(row)
                    print(f"{fmt.name} {law:12s} {row['rounding']:10s} seed {seed}: slope "
                          f"{row['slope_below_stagnation']:.3f} (predicted {predicted}); error/bound "
                          + " ".join(f"{r:.2f}" for r in row["error_over_bound"]))
    path = Path("results/precision_accumulation.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
