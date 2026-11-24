"""Focus 3: the shipped demo gate (`plan.look`, `plan.width_gate`, `verdicts.optimum_drift` through `power.sequential`)
on model M: quadratic curves, kappa h^2 = 1, iid noise sd r, the optimum drifting theta octaves per doubling.

    python gate_shipped.py R REPS [DRIFT ...]    # prints pass rate, mean compared seeds, per-look stops, and how often
                                                 # the last look's bounds put the slope beyond tau (a shift shown)

A class-lr scan read by the same gate is this at r / s_c (s_c the class's curvature share), its drift the class's shift.
"""
import sys
from multiprocessing import Pool
from types import SimpleNamespace

import numpy as np

from experiments import verdicts
from experiments.demos import plan, power

KAPPA = 1 / verdicts.STEP**2
LAW = SimpleNamespace(widths=plan.WIDTHS)
X = np.log2(np.asarray(plan.WIDTHS) / plan.PROXY)


def one(job):
    r, theta, rep = job
    centre = power.centre("engine")
    noise = {}

    def loss(k, lr, seed):
        key = (k, round(2 * lr), seed)
        if key not in noise:
            noise[key] = np.random.default_rng([rep, k, round(2 * lr) + 1000, seed]).standard_normal()
        return KAPPA / 2 * (lr - centre - theta * X[k]) ** 2 + r * noise[key]

    rows, _ = power.runs(LAW, plan.LOOKS[-1], "engine", loss)
    n = plan.look(rows, power.VARIANT, "engine")
    passed = plan.width_gate(rows, power.VARIANT, "engine", plan.COMPARED[:n], plan.look_levels(n))[0] == "PASS"
    last = plan.LOOKS[-1]
    bounds = plan.width_gate(rows, power.VARIANT, "engine", plan.COMPARED[:last], plan.look_levels(last))[2]
    beyond = isinstance(bounds, list) and (bounds[0] > plan.TAU or bounds[1] < -plan.TAU)
    return passed, n, beyond


def main():
    r, reps, drifts = float(sys.argv[1]), int(sys.argv[2]), [float(x) for x in sys.argv[3:]]
    with Pool(3) as pool:
        for theta in drifts:
            found = pool.map(one, [(r, theta, rep) for rep in range(reps)])
            passed = np.array([p for p, _, _ in found])
            seeds = np.array([n for _, n, _ in found])
            beyond = np.mean([b for _, _, b in found])
            stops = [int(((seeds == look) & passed).sum()) for look in plan.LOOKS]
            print(f"r {r} drift {theta:+.4f}: pass {passed.mean():.3f} ({passed.sum()}/{reps}), mean seeds "
                  f"{seeds.mean():.1f}, passes per look {stops}, shown beyond tau at {plan.LOOKS[-1]} seeds {beyond:.3f}",
                  flush=True)


if __name__ == "__main__":
    main()
