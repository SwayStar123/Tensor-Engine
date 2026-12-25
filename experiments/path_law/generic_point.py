"""Path-law spike: `_solve_region` at a user's actual log-sizes (rounded to 1e-6, so large denominators) against the
same family at a small-denominator point: the exact vertex reconstruction's cost depends on the point's digits.

    python -m experiments.path_law.generic_point NAME [NAME ...]
"""
from __future__ import annotations

import json
import math
import sys
import time
from fractions import Fraction

from tensor_engine.parametric import RegionalCertificate

from .stage0 import captured, cell, export, models

SIZES = {"width": 768, "depth": 12}     # every other axis at 24


def main():
    for name, derive in models().items():
        if not any(key in name for key in sys.argv[1:]):
            continue
        _, calls, _ = captured(derive)
        family = export(calls[-1], False)
        if family is None:
            print(json.dumps({"model": name, "exported": False}), flush=True)
            continue
        axes = calls[-1]["axes"]
        points = {"small": tuple(Fraction(4) for _ in axes),
                  "log_sizes_1e-6": tuple(Fraction(round(math.log(SIZES.get(a, 24)) * 10 ** 6), 10 ** 6) for a in axes)}
        found = {"model": name, "variables": len(family.names), "rows": len(family.rows)}
        for label, point in points.items():
            started = time.perf_counter()
            _, certificate, _, _ = cell(family, point)
            found[label] = {"seconds": round(time.perf_counter() - started, 3),
                            "certificate": type(certificate).__name__}
            if isinstance(certificate, RegionalCertificate):
                found[label]["dual_rows"] = sum(len(dual) for dual in certificate.duals)
        print(json.dumps(found), flush=True)


if __name__ == "__main__":
    main()
