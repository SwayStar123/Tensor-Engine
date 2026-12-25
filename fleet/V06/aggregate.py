"""Apply the preregistered decision rule to out/*.json and print the tables used in REPORT.md."""
import glob
import json
from collections import defaultdict

BANDS = {"synthetic_noise": (0.95, 1.05), "mlp_noise": (0.90, 1.10)}
CONTROLS = ("synthetic_signal", "mlp_signal")
FLOOR = 20

runs = defaultdict(list)
for path in sorted(glob.glob("out/*.json")):
    text = open(path).read()
    if not text:
        continue
    run = json.loads(text)
    runs[run["arm"]].append(run)

for arm, group in runs.items():
    group.sort(key=lambda run: run["seed"])
    entries = [run["entries"] for run in group]
    print(f"\n## {arm}  entries per seed {entries}")
    print("| beta1 | " + " | ".join(f"seed {run['seed']}: S/(2/pi) at T=400" for run in group) + " | t=2 (finite-t form) | t=10 (form) |")
    values = []
    for beta in group[0]["betas"]:
        final = [run["betas"][beta]["400"]["S_over_2pi"] for run in group]
        values += final
        early = [" ".join(f"{run['betas'][beta][t]['S_over_2pi']:.3f}" for run in group)
                 + f" ({group[0]['betas'][beta][t]['finite_t_prediction']:.3f})" for t in ("2", "10")]
        print(f"| {beta} | " + " | ".join(f"{v:.4f}" for v in final) + " | " + " | ".join(early) + " |")
    if min(entries) < FLOOR and arm.startswith("mlp"):
        verdict = "NOT MEASURED (entry floor)"
    elif arm in BANDS:
        low, high = BANDS[arm]
        verdict = "law CONFIRMED" if all(low <= v <= high for v in values) else "law FAILS"
    elif arm in CONTROLS:
        verdict = "control leaves the law" if all(v > 2 or v < 0.5 for v in values) else "control STAYS on the law"
    else:
        verdict = "exploratory, not gated"
    print(f"range [{min(values):.4f}, {max(values):.4f}] -> {verdict}")
