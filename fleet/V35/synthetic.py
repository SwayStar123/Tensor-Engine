"""F200-V35: the unpatched plan (registered shape) driven phase by phase with synthetic final records, as vast.run
relists it: the booking of looks, extensions and the report, without training.

    python fleet/V35/synthetic.py ROOT SD SP_SLOPE [DIVERGE_ABOVE]
"""
import json, math, sys
from dataclasses import asdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments import verdicts
from experiments.demos import analyze, plan
from experiments.release.config import RunConfig

root, sd, sp_slope = Path(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
diverge = float(sys.argv[4]) if len(sys.argv) > 4 else math.inf
OPT = {"engine": -7.25, "sp": -9.75, "mup": -9.75}


def loss(c):
    doublings = math.log2(c["width"] / plan.PROXY)
    opt = OPT[c["arm"]] + (sp_slope * doublings if c["arm"] == "sp" else 0.0)
    if c["log2_lr"] - opt > diverge:
        return None
    rng = np.random.default_rng([c["seed"], c["width"], int(c["log2_lr"] * 2) + 100, ("engine", "sp", "mup").index(c["arm"])])
    return 3.0 + 0.5 * (c["log2_lr"] - opt) ** 2 + sd * rng.standard_normal()


def record(c):
    cfg = json.loads(json.dumps(asdict(RunConfig(**c))))
    run = root / "runs" / cfg["name"]
    run.mkdir(parents=True)
    value = loss(cfg)
    (run / "config.json").write_text(json.dumps(cfg))
    (run / "final.json").write_text(json.dumps({"config": cfg, **cfg, "finished": value is not None,
                                                "diverged": None if value is not None else 3,
                                                "ema_val_loss": value, "val_loss": value, "mfu": 0.3, "max_mem_gb": 1.0}))


(root / "runs").mkdir(parents=True, exist_ok=True)
for phase in plan.PHASES:
    rounds = []
    while True:
        rows = plan.finished(root)
        done = {row["name"] for row in rows}
        try:
            configs, notes = plan.phase_configs(phase, rows)
        except verdicts.Pending as wait:
            rounds.append(f"PENDING {str(wait)[:200]}")
            break
        new = [c for c in configs if c["name"] not in done]
        if phase == "W2":
            rounds.append((len(new), {f"{v}/{a}": plan.look(rows, v, a) for v, a in plan.cells() if a in plan.GATED}))
        else:
            rounds.append(len(new))
        for note in notes:
            print("  note:", note)
        for c in new:
            record(c)
        if not new or phase not in plan.EXTENDING:
            break
    print(phase, rounds, flush=True)
rows = plan.finished(root)
print(len(rows), "runs;", {f"{v}/{a}": len(plan.compared(rows, v, a)) for v, a in plan.cells()})
print(analyze.report(root))
