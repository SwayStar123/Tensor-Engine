"""Owner's follow-up: (1) is the embedding's missing factor Theorem S's exposure term, per lookup row
s_v = f_v^x with f_v the unigram frequency (x = 1/(alpha+1) - 1/2 for a coherent sign-step kappa, which lacks the
weak-force sqrt(B); x = 1/(alpha+1) if kappa already carried it)?  (2) does kappa after a short transient (k steps at
a fixed untuned lr 1e-3) remove the init scatter?  Rays D * r_g swept on seed 0, evaluated on seeds 1, 2 against the
main pipeline's uniform and free configurations. Writes results/<arch>_<data>.corr.json."""
import json, math, os, sys
import numpy as np
import torch, torch.nn.functional as F
import tiny
from sweep import ray_sweep

KS, SEEDS_K, REF_LR = (0, 10, 30), (0, 1, 2), 1e-3


def state_after(arch, data, seed, k):
    m = tiny.build(arch, seed)
    opt = torch.optim.Adam(m.parameters(), lr=REF_LR, betas=(0.9, 0.95), eps=1e-8)
    for x, y in tiny.batches(data[0], k, tiny.BATCH, 5000 + seed):
        loss = F.cross_entropy(m(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m


class CorrRuns:
    def __init__(self, arch, ds, data):
        self.arch, self.data, self.path = arch, data, f"results/{arch}_{ds}.corr_runs.jsonl"
        self.cache = {}
        if os.path.exists(self.path):
            for l in open(self.path):
                r = json.loads(l)
                self.cache[(r["variant"], round(math.log2(r["D"]), 3), r["seed"])] = r["loss"]

    def loss(self, variant, D, lrs, seed, row_scale):
        key = (variant, round(math.log2(D), 3), seed)
        if key not in self.cache:
            v = tiny.train(self.arch, self.data, lrs, seed, int(os.environ.get("STEPS", 300)), row_scale=row_scale)
            self.cache[key] = v
            with open(self.path, "a") as f:
                f.write(json.dumps({"variant": variant, "D": D, "seed": seed, "loss": v, "lrs": lrs}) + "\n")
        v = self.cache[key]
        return v if math.isfinite(v) else 99.0


def main(arch, ds):
    out_path = f"results/{arch}_{ds}.corr.json"
    C = json.load(open(out_path)) if os.path.exists(out_path) else {}
    data = tiny.corpus(ds)
    S = json.load(open(f"results/{arch}_{ds}.summary.json"))
    alpha = json.load(open("results/alpha.json"))["alpha"]
    gs = sorted(S["kappa_sec"])
    if "kappa" not in C:
        C["kappa"] = {}
        for k in KS:
            for s in SEEDS_K:
                m = state_after(arch, data, s, k)
                C["kappa"][f"{k}/{s}"] = {"der": tiny.kappa(m, data, eps=1e-7),
                                          "sec": tiny.kappa(m, data, eps=1e-3, secant=True)}
        json.dump(C, open(out_path, "w"), indent=1)
    C["scatter"] = {}
    for k in KS:
        for kind in ("der", "sec"):
            arr = {g: np.log2([C["kappa"][f"{k}/{s}"][kind][g] for s in SEEDS_K]) for g in gs}
            C["scatter"][f"{k}/{kind}"] = {g: float(v.max() - v.min()) for g, v in arr.items()}
    kT = {g: float(2 ** np.mean([math.log2(C["kappa"][f"{KS[-1]}/{s}"]["sec"][g]) for s in SEEDS_K])) for g in gs}
    C["kappa_T"] = kT
    tok = data[0]
    f = torch.bincount(tok, minlength=tiny.VOCAB).double() / len(tok)
    fpos = torch.where(f > 0, f, f[f > 0].min())
    C["unigram_tokenmean_f"] = float((f * f).sum())
    C["exposure_exponents"] = {"alpha_hat": alpha, "x(alpha_hat)": 1 / (alpha + 1) - 0.5, "x(alpha=3)": -0.25}
    # Theorem S, first form (kappa is a coherent sign-step response, no weak-force sqrt(B_g)): row v sees B T f_v of
    # the B T tokens a dense matrix sees, so s_v = f_v^(1/(alpha+1) - 1/2), absolute (not renormalised)
    rays = {"kappaT": (kT, None),
            "kappaT+emb(alpha_hat)": (kT, (fpos ** (1 / (alpha + 1) - 0.5)).float()),
            "kappaT+emb(alpha=3)": (kT, (fpos ** -0.25).float())}
    C["row_scale_tokenmean"] = {n: float((f * rs.double()).sum()) for n, (_, rs) in rays.items() if rs is not None}
    C.setdefault("rays", {})
    R = CorrRuns(arch, ds, data)
    for name, (kap, rs) in rays.items():
        if name in C["rays"]:
            continue
        g0 = gs[0]

        class Adapter:
            def loss(self, lrs, tag="", kap=kap, rs=rs, name=name):
                return R.loss(name, lrs[g0] * kap[g0], lrs, 0, rs)
        Dbest, v, curve = ray_sweep(Adapter(), lambda D, kap=kap: {g: D / kap[g] for g in gs},
                                    S["rays"]["kappa"]["D"], name)
        C["rays"][name] = {"D": Dbest, "loss": v, "curve": curve}
        json.dump(C, open(out_path, "w"), indent=1)
    ev = {}
    for name, (kap, rs) in rays.items():
        D = C["rays"][name]["D"]
        ev[name] = [R.loss(name, D, {g: D / kap[g] for g in gs}, s, rs) for s in (1, 2)]
    C["eval"] = ev
    json.dump(C, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
