"""Compare every case of fleet/X04/results.json against its model's `generic` table."""
import json
from pathlib import Path

results = json.loads((Path(__file__).parent / "results.json").read_text())
KEYS = ("rules", "stated", "unresolved", "factors", "warnings")
for model, cases in results.items():
    base = cases["generic"]
    print(f"== {model}: {len(cases)} cases")
    for label, got in cases.items():
        if "rules" not in got:
            print(f"  {label}: {'REFUSED' if 'refused' in got else 'CRASHED'}: {str(got)[:400]}")
            continue
        if "rules" not in base:
            print(f"  {label}: derives where generic does not")
            continue
        for key in KEYS:
            if got[key] == base[key]:
                continue
            if key == "rules":
                for name in sorted(set(base[key]) | set(got[key])):
                    a, b = base[key].get(name), got[key].get(name)
                    if a != b:
                        diff = {f: (a[f], b[f]) for f in a if a[f] != b[f]} if a and b else (a, b)
                        print(f"  {label}: RULE {name}: {diff}")
            else:
                a, b = set(base[key]), set(got[key])
                if isinstance(base[key], dict):
                    a, b = set(base[key].items()), set(got[key].items())
                print(f"  {label}: {key}: -{sorted(a - b)} +{sorted(b - a)}")
