"""Referee: the i.i.d.-law arm (runs/h256, 7 batches): own exact n_in weights, post-stratified and plain kappa with
delete-one-batch jackknife; ratio to the text arm (pooled, real weights)."""
import glob, json, math
import numpy as np
from scipy import stats
D = "/home/user/wt-strata/results/pro_answers/kappa_trained_batch.d"
BINS = [0, 1, 2, 3, 5, 9, 17, 33, 65, 129, 257, 513, 10 ** 9]
c = np.load(f"{D}/data/counts.npy").astype(float); p = c[c > 0] / c.sum()
w = np.array([(p * (stats.binom.cdf(min(hi, 8193) - 1, 8192, p) - stats.binom.cdf(lo - 1, 8192, p))).sum()
              for lo, hi in zip(BINS[:-1], BINS[1:])])
wa = np.array(json.load(open(f"{D}/strata.json"))["8192"]["P"])
print("own weights vs author's: max diff", np.abs(w - wa).max(), "sum", w.sum())
zs = [dict(np.load(f)) for f in sorted(glob.glob(f"{D}/runs/h256/batch_*.npz"))]
for z in zs:
    z["b_norm"] = z["b_norm_coh"] + z["b_perp"]; z["cell"] = np.searchsorted(BINS, z["count"], side="right") - 1
    assert int(z["perp_fixed"]) == 2
def post(bs, key):
    v = np.concatenate([z[key] for z in bs]); cl = np.concatenate([z["cell"] for z in bs])
    m = np.array([v[cl == j].mean() if (cl == j).any() else np.nan for j in range(len(w))])
    ok = ~np.isnan(m); return (w[ok] * m[ok]).sum() / w[ok].sum()
plain = lambda bs, key: np.mean([z[key].mean() for z in bs])
def jack(f):
    loo = np.array([f(zs[:i] + zs[i + 1:]) for i in range(len(zs))]); n = len(zs)
    return f(zs), math.sqrt((n - 1) / n * ((loo - loo.mean()) ** 2).sum())
r = {}
for key in ("a_out", "b_out", "a_norm", "b_norm"):
    r[key] = jack(lambda b: post(b, key)); r[key + "_plain"] = jack(lambda b: plain(b, key))
for role in ("out", "norm"):
    r["k_" + role] = jack(lambda b: post(b, "b_" + role) / post(b, "a_" + role))
    r["k_" + role + "_plain"] = jack(lambda b: plain(b, "b_" + role) / plain(b, "a_" + role))
for k, v in r.items(): print(f"{k} {v[0]:.5g} ± {v[1]:.2g}")
t = json.load(open("check_batches.json"))
print("text/iid a_out ratio (author model wts):", t["model/pooled"]["a_out"][0] / r["a_out"][0],
      " a_norm:", t["model/pooled"]["a_norm"][0] / r["a_norm"][0],
      " b_out:", t["model/pooled"]["b_out"][0] / r["b_out"][0], " b_norm:", t["model/pooled"]["b_norm"][0] / r["b_norm"][0])
