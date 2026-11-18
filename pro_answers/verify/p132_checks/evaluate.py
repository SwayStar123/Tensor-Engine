"""Stage 2: cross-arch and cross-dataset transfer sweeps, held-out-seed evaluation, kappa drift. Needs every
results/<arch>_<data>.summary.json with "free"."""
import json, math, os, sys
import tiny
from sweep import Runs, ray_sweep, HALF, equal_movement_lrs

SEEDS = tuple(int(s) for s in os.environ.get("SEEDS", "1,2").split(","))


def load(a, d):
    return json.load(open(f"results/{a}_{d}.summary.json"))


def main(arch, ds):
    S = load(arch, ds)
    R = Runs(arch, ds)
    gs = sorted(S["kappa_sec"])
    other = "code" if ds == "prose" else "prose"
    So = load(arch, other)
    configs = {name: r["lrs"] for name, r in S["rays"].items()}
    configs["free"] = S["free"]["lrs"]
    S.setdefault("transfer", {})
    if arch != "dense":
        Sd = load("dense", ds)
        Dd = Sd["rays"]["kappa"]["D"]
        configs["kappa@D_dense"] = {g: Dd / S["kappa_sec"][g] for g in gs}
        S["transfer"]["kappa@D_dense"] = {"D_dense": Dd, "D_own": S["rays"]["kappa"]["D"]}
        De = Sd["rays"]["eqmove"]["D"]
        configs["eqmove@D_dense"] = equal_movement_lrs(tiny.build(arch, 0), R.data, De, gs)
        S["transfer"]["eqmove@D_dense"] = {"D_dense": De, "D_own": S["rays"]["eqmove"]["D"]}
        Du = Sd["rays"]["uniform"]["D"]
        configs["uniform@D_dense"] = {g: Du for g in gs}
        S["transfer"]["uniform@D_dense"] = {"D_dense": Du, "D_own": S["rays"]["uniform"]["D"]}
    # within graph, across datasets: the other dataset's free ratios times one swept scalar
    if "free_ratios_from_other" not in S["transfer"]:
        base = So["free"]["lrs"]
        D, v, curve = ray_sweep(R, lambda s: {g: s * base[g] for g in gs}, 1.0, "otherfree")
        S["transfer"]["free_ratios_from_other"] = {"scale": D, "loss": v, "curve": curve}
        json.dump(S, open(f"results/{arch}_{ds}.summary.json", "w"), indent=1)
    sc = S["transfer"]["free_ratios_from_other"]["scale"]
    configs["other_free_ratios"] = {g: sc * So["free"]["lrs"][g] for g in gs}
    ev = {}
    for name, lrs in configs.items():
        ev[name] = [R.loss(lrs, seed=s, tag=f"eval {name}") for s in SEEDS]
    S["eval"] = ev
    if "kappa_end" not in S:
        v, (model, opt) = tiny.train(arch, R.data, S["free"]["lrs"], 0, int(os.environ.get("STEPS", 300)),
                                     return_model=True)
        S["kappa_end"] = tiny.kappa(model, R.data, direction=tiny.adam_direction(model, opt))
        S["kappa_end_sec"] = tiny.kappa(model, R.data, direction=tiny.adam_direction(model, opt), eps=1e-3,
                                        secant=True)
    json.dump(S, open(f"results/{arch}_{ds}.summary.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
