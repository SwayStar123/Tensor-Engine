"""Applies PREREG's gates: prints prediction vs mean measurement per cell, with pass/fail."""
import json
import math

import numpy as np

p = json.load(open("fleet/V34/predictions.json"))
print("SOAP: cell pred meas(mean, sd) gate")
s = json.load(open("fleet/V34/meas_soap.json"))
for key, ops in s.items():
    pred, meas = p["soap"][key], float(np.mean(ops))
    gate = ("P1 " + ("pass" if meas <= 1.01 else "FAIL")) if "float64" in key else \
        ("P2 " + ("pass" if abs(math.log(meas / pred)) <= math.log(1.5) else "FAIL")) if pred > 1.05 else \
        ("P2 n/a" if meas <= 1.05 else "P2 FAIL (unpredicted excess)")
    print(f"{key:28s} {pred:7.3f} {meas:7.3f} {np.std(ops):6.3f} {gate}")
try:
    a = json.load(open("fleet/V34/meas_adamuon.json"))
except FileNotFoundError:
    raise SystemExit
for stage, band in (("ns", 1.25), ("full", 1.5)):
    print(f"AdaMuon {stage}: cell pred meas(mean, sd) gate (ln {band})")
    for key, vals in a[stage].items():
        k, n = key.split("|")
        pk = f"{'flat' if k.startswith('flat') else k}|{n}"
        pred, meas = p["adamuon_" + stage][pk], float(np.mean(vals))
        ok = abs(math.log(meas / pred)) <= math.log(band)
        print(f"{key:10s} {pred:7.3f} {meas:7.3f} {np.std(vals):6.3f} {'pass' if ok else 'FAIL'}")
