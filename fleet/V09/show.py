"""Compact table of an hsep_analyze.py JSON report."""
import json
import sys

KEYS = ["n_optima", "gamma_meas", "gamma_meas_se", "gamma_pred", "pi", "sigma", "ratio_pred", "ratio_meas",
        "NL_horizons", "horizons"]


def short(value):
    if isinstance(value, float):
        return round(value, 3)
    if isinstance(value, list):
        return [short(v) for v in value]
    return value


for name, v in json.load(open(sys.argv[1])).items():
    print(name, "|", v["verdict"], "|", {k: short(v.get(k)) for k in KEYS})
    for seed in v["per_seed"]:
        print("   seed", {k: short(x) for k, x in seed.items()})
