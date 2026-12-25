"""Part 1 (PREREG.md): the shipped `validate.conformance` on the route case's MoE block along experts at step 2."""
import json
import sys
import time
from pathlib import Path

from tensor_engine import validate
from tensor_engine.calculus import ADAM, SGD
from tensor_engine.primitives.route import MOE_BASE, moe_block

MEMBERS = ("W_down", "W_up", "W_gate")
CONTROLS = ("W_shared_up", "W_shared_down", "unembed")
SETTINGS = dict(ratios=(1, 2, 4, 8), base=MOE_BASE, batch=8, seq=64, seeds=6, gradient_scale="training", step=2)


def main(name: str) -> None:
    optimizer = {"sgd": SGD, "adam": ADAM}[name]
    started = time.time()
    checks = validate.conformance(moe_block("sqrt_softplus", shared_act="softplus"), optimizer, "experts", **SETTINGS)
    rows = []
    for c in checks:
        failure = None
        if not (c.undetermined or c.uncalibrated):
            failure = c.failure(validate.SMALL_SIZES, validate.ERROR_RATE / max(validate.n_tests(checks), 1))
        rows.append(dict(quantity=c.quantity, name=c.name, engine=c.engine, measured=c.measured, se=c.se,
                         seeds=c.seeds, bound=None if c.bound is None else str(c.bound),
                         undetermined=c.undetermined, unresolved=sorted(u.name for u in c.unresolved),
                         refuted=c.refuted, uncalibrated=c.uncalibrated,
                         stated=[s.name for s in c.stated], failure=failure, text=str(c)))
    Path(__file__).with_name(f"part1_{name}.json").write_text(json.dumps(rows, indent=1, default=str))
    print(f"{name}: {len(checks)} checks in {time.time() - started:.0f} s")
    for row in rows:
        mark = "MEMBER " if row["name"] in MEMBERS else "control" if row["name"] in CONTROLS else "       "
        if row["quantity"] == "param":
            print(f"  {mark} param {row['name']:16s} engine {row['engine']:+.3f} measured {row['measured']:+.3f} "
                  f"+- {row['se']:.3f}  gap {row['measured'] - row['engine']:+.3f}  bound={row['bound']} "
                  f"undetermined={row['undetermined']} failure={row['failure']}")
    print("all rows:")
    for row in rows:
        print("  ", row["text"])


if __name__ == "__main__":
    main(sys.argv[1])
