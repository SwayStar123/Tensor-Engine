"""Per (arch, dataset) pipeline: kappa, ray sweeps (uniform lr, 1/kappa_sec, equal finite first-step movement), free
per-group coordinate descent on seed 0, cross-arch transfer of D, and held-out-seed evaluation. Results cached in
results/<arch>_<data>.jsonl (one line per training run)."""
import json, math, os, sys, copy
import torch
import tiny

STEPS = int(os.environ.get("STEPS", 300))
HALF = math.sqrt(2)


class Runs:
    def __init__(self, arch, ds):
        self.arch, self.ds = arch, ds
        self.data = tiny.corpus(ds)
        os.makedirs("results", exist_ok=True)
        self.path = f"results/{arch}_{ds}.jsonl"
        self.cache = {}
        if os.path.exists(self.path):
            for line in open(self.path):
                r = json.loads(line)
                self.cache[self.key(r["lrs"], r["seed"], r["steps"])] = r["loss"]

    @staticmethod
    def key(lrs, seed, steps):
        return json.dumps([sorted((g, round(math.log2(v), 3)) for g, v in lrs.items()), seed, steps])

    def loss(self, lrs, seed=0, steps=STEPS, tag=""):
        k = self.key(lrs, seed, steps)
        if k not in self.cache:
            v = tiny.train(self.arch, self.data, lrs, seed, steps)
            self.cache[k] = v
            with open(self.path, "a") as f:
                f.write(json.dumps({"lrs": lrs, "seed": seed, "steps": steps, "loss": v, "tag": tag}) + "\n")
        v = self.cache[k]
        return v if math.isfinite(v) else 99.0


def movement(model, data, eta_by_group, nprobe=4, seed=777):
    """RMS logit movement of group g's first Adam step at lr eta_g (alone), per group."""
    k = tiny.kappa(model, data, eps=eta_by_group, secant=True, nprobe=nprobe, seed=seed)
    return {g: k[g] * eta for g, eta in eta_by_group.items()}


def equal_movement_lrs(model, data, D, groups):
    """Per group, the lr whose first Adam step moves the logits by RMS D (log-bisection)."""
    lo = {g: 1e-6 for g in groups}
    hi = {g: 1.0 for g in groups}
    for _ in range(22):
        mid = {g: math.sqrt(lo[g] * hi[g]) for g in groups}
        mv = movement(model, data, mid, nprobe=2)
        for g in groups:
            (hi if mv[g] > D else lo)[g] = mid[g]
    return {g: math.sqrt(lo[g] * hi[g]) for g in groups}


def ray_sweep(R, make, D0, tag):
    """Half-octave sweep of D along the ray; 7 points centred on D0, extended while the minimum is at an edge."""
    pts = {}
    ks = list(range(-3, 4))
    while True:
        for k in ks:
            if k not in pts:
                pts[k] = R.loss(make(D0 * HALF ** k), tag=f"{tag} k={k}")
        best = min(pts, key=pts.get)
        if best == min(pts):
            ks = [best - 1, best - 2]
        elif best == max(pts):
            ks = [best + 1, best + 2]
        else:
            break
        if pts[best] >= 99 or abs(best) > 12:
            break
    best = min(pts, key=pts.get)
    return D0 * HALF ** best, pts[best], {round(D0 * HALF ** k, 9): v for k, v in sorted(pts.items())}


def coordinate_descent(R, lrs, best):
    lrs = dict(lrs)
    for f in (2.0,) * int(os.environ.get("CD_PASSES", 2)):
        for g in sorted(lrs):
            for direction in (f, 1 / f):
                moved = False
                for _ in range(4):
                    trial = dict(lrs, **{g: lrs[g] * direction})
                    v = R.loss(trial, tag=f"cd {g}")
                    if v < best:
                        lrs, best, moved = trial, v, True
                    else:
                        break
                if moved:
                    break
    return lrs, best


def main(arch, ds):
    R = Runs(arch, ds)
    out_path = f"results/{arch}_{ds}.summary.json"
    S = json.load(open(out_path)) if os.path.exists(out_path) else {}
    m0 = tiny.build(arch, 0)
    gs = sorted(tiny.groups(m0))
    if "kappa_sec" not in S:
        S["kappa_der"] = tiny.kappa(m0, R.data, eps=1e-7)
        S["kappa_sec"] = tiny.kappa(m0, R.data, eps=1e-3, secant=True)
    ks = S["kappa_sec"]
    rays = {
        "uniform": lambda D: {g: D for g in gs},
        "kappa": lambda D: {g: D / ks[g] for g in gs},
    }
    emcache = {}

    def eqmove(D):
        key = round(math.log2(D), 3)
        if key not in emcache:
            emcache[key] = equal_movement_lrs(m0, R.data, D, gs)
        return emcache[key]
    rays["eqmove"] = eqmove
    D0 = {"uniform": 3e-3, "kappa": 0.1, "eqmove": 0.1}
    S.setdefault("rays", {})
    for name, make in rays.items():
        if name not in S["rays"]:
            D, v, curve = ray_sweep(R, make, D0[name], name)
            S["rays"][name] = {"D": D, "loss": v, "lrs": make(D), "curve": curve}
            json.dump(S, open(out_path, "w"), indent=1)
    if "free" not in S:
        start = min(S["rays"].values(), key=lambda r: r["loss"])
        lrs, v = coordinate_descent(R, start["lrs"], start["loss"])
        S["free"] = {"lrs": lrs, "loss": v, "start": min(S["rays"], key=lambda n: S["rays"][n]["loss"])}
        json.dump(S, open(out_path, "w"), indent=1)
    json.dump(S, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
