"""One width of the P83 sweep (run per n in parallel). Antithetic readout pairs (R, -R) on shared hidden weights;
pair means are i.i.d., so standard errors are honest. Splits W_n into its R-odd part (expected Theta(n^-1/2)) and
R-even part (expected O(1/n))."""
import sys, time, json, os
import numpy as np
from resmlp import Setup, stats

act, n, pairs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
final = os.environ.get("FINAL", "1") == "1"
st = Setup(act=act, L=2, ell=0)
st.final = final
lim = st.limit(final_norm=final)
lim_ans = st.limit(final_norm=False)
rng = np.random.default_rng(10 ** 6 + n + 7919 * int(os.environ.get("SEED", "0")))
S = max(1, min(64, int(3e8 / (n * n * 8 * 6))))
rows = []
t0 = time.time()
while len(rows) < pairs:
    W0, U, D, R = st.draw(n, S, rng)
    o = [stats(st, st.jets((W0, U, D, s * R)), lim) for s in (1, -1)]
    for i in range(S):
        P = {k: 0.5 * (o[0][k][i] + o[1][k][i]) for k in ("dT2", "T4", "W2", "dW", "b", "a", "nc")}
        P["Tb"] = 0.5 * (o[0]["T"][i] + o[1]["T"][i]) - lim["T"]
        P["dTans"] = 0.5 * sum(((oo["T"][i] - lim_ans["T"]) ** 2).sum() for oo in o)
        P["Wodd2"] = ((o[0]["Wraw"][i] - o[1]["Wraw"][i]) ** 2).sum() / 4
        P["Weven2"] = ((o[0]["Wraw"][i] + o[1]["Wraw"][i]) ** 2).sum() / 4
        rows.append(P)
keys = rows[0].keys()
out = {"act": act, "n": n, "final": final, "pairs": len(rows), "secs": time.time() - t0}
for k in keys:
    x = np.array([r[k] for r in rows])
    out[k] = [x.mean(0).tolist(), (x.std(0) / np.sqrt(len(x))).tolist()]
out["lim"] = {k: np.asarray(v).tolist() for k, v in lim.items() if k != "k"}
os.makedirs("logs/raw", exist_ok=True)
json.dump(out, open(f"logs/raw/{act}_{'F' if final else 'noF'}{os.environ.get('SEED', '')}_{n}.json", "w"))
print(json.dumps({k: out[k] for k in ("n", "pairs", "secs", "b", "a")}))
