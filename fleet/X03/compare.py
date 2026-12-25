"""Compare the fingerprints `routes.py` wrote under OUT: runs against the cold one, then routes against each other."""
import json
import sys
from pathlib import Path

from routes import NAMES, differences

OUT = Path(sys.argv[1])
cold = {n: json.loads((OUT / f"cold_{n}.json").read_text().splitlines()[-1]) for n in NAMES}
runs = {f: json.loads((OUT / f"{f}.json").read_text().splitlines()[-1]) for f in ("fwd", "rev", "mix")}

print("== cold vs warm / order")
for run, passes in runs.items():
    for which, prints in passes.items():
        for name, fp in prints.items():
            if found := differences(cold[name], fp):
                print(f"{run}/{which}/{name}: {found}")

# (route A key, route B key, what agrees)
PAIRS = [("table", "parameterize_again", "parameterize twice"),
         ("table", "json_table", "JSON round trip: table"),
         ("rules", "json_rules", "JSON round trip: coefficients"),
         ("rule_assumes", "json_rule_assumes", "JSON round trip: Rule.assumes"),
         ("rule_qualified", "json_rule_qualified", "JSON round trip: Rule.qualified_by"),
         ("premises", "json_premises", "JSON round trip: coefficient_premises"),
         ("stated", "json_stated", "JSON round trip: stated"),
         ("conventions", "json_conventions", "JSON round trip: conventions"),
         ("factors", "json_factors", "JSON round trip: factors"),
         ("setup", "setup_loaded", "setup from rendered vs loaded rules")]
print("== routes")
for name, fp in cold.items():
    for a, b, what in PAIRS:
        if a in fp and b in fp and (found := differences(fp[a], fp[b])):
            print(f"{name}: {what}: {found[:6]}")
    if fp.get("parameterize_again_equal") is not True:
        print(f"{name}: parameterize twice: rules unequal")
    if fp.get("json_rules_equal"):
        print(f"{name}: loaded Rule != rendered Rule: {fp['json_rules_equal'][:6]}")
    route = fp["derive_route"]
    if isinstance(route, str):
        print(f"{name}: derive route: {route}")
    else:
        for key in ("table", "rules", "stated", "premises"):
            if found := differences(fp[key], route[key]):
                print(f"{name}: derive vs derive_for: {key}: {found[:6]}")
    for key in ("setup", "setup_loaded"):
        setup = fp.get(key)
        if isinstance(setup, str):
            print(f"{name}: {key}: {setup}")
        elif setup:
            if setup["groups"] != setup["engine_groups"]:
                print(f"{name}: {key}: EngineOptimizer.param_groups differ from param_groups")
            for k in ("stock_groups", "generated"):
                if isinstance(setup.get(k), str):
                    print(f"{name}: {key}/{k}: {setup[k]}")
    if isinstance(fp["json"], str) and fp["json"].startswith("RAISED"):
        print(f"{name}: export: {fp['json']}")
    if fp["warnings"]:
        print(f"{name}: warnings: {fp['warnings']}")
    if isinstance(fp["branches"], str):
        print(f"{name}: factor_branches: {fp['branches']}")
