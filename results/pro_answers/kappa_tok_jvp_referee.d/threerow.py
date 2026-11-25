"""Held row + two step rows sharing id v: exact 3-row limit vs the library's 2-row single patterns (cross-row SS dropped)."""
import sys, math, time, torch
sys.path.insert(0, "/home/user/wt-tok/results/pro_answers/kappa_tok_jvp.d")
import limit_tok as L
torch.set_num_threads(2)
P, K = 32, 50304
OMEGA, EPS, SIGMA_O = math.sqrt(256/3), 1e-8, math.sqrt(256/3)/256
W = 1/torch.arange(1, K+1, dtype=L.DT); LAW = W/W.sum()
a1, t1, t2 = map(int, sys.argv[1:4]); S = int(sys.argv[4])
v = 7
def ids_rows(steps):
    rows = []
    for j, t in enumerate(steps):
        r = 1000*(j+1) + torch.arange(P); r[t] = v; rows.append(r)
    h = 100 + torch.arange(P); h[a1] = v
    return torch.cat(rows + [h])
t0 = time.time()
ids3 = ids_rows([t1, t2])
f3 = L.recursion(ids3, ids3 == v, [slice(0,P), slice(P,2*P), slice(2*P,3*P)], L.Arch(), S, torch.Generator().manual_seed(1))
T = 3*P; tan3 = f3[T:, T:]
ss3 = tan3[:2*P, :2*P]; hs3 = tan3[2*P:, :2*P]
two = []
for j, t in enumerate([t1, t2]):
    ids2 = ids_rows([t])
    f2 = L.recursion(ids2, ids2 == v, [slice(0,P), slice(P,2*P)], L.Arch(), S, torch.Generator().manual_seed(2+j))
    tan2 = f2[2*P:, 2*P:]
    two.append((tan2[P:, :P], tan2[:P, :P]))
print("secs", round(time.time()-t0))
for j in range(2):
    hs2, ss2 = two[j]
    sl = slice(j*P, (j+1)*P)
    print(f"row {j}: hs 3row vs 2row max|diff|/max {float((hs3[:, sl]-hs2).abs().max()/hs2.abs().max()):.2e}; "
          f"ss {float((ss3[sl, sl]-ss2).abs().max()/ss2.abs().max()):.2e}")
cross = ss3[:P, P:]
d = ss3.diagonal().clamp_min(0).sqrt()
print("cross block: max", float(cross.abs().max()), "at", divmod(int(cross.abs().argmax()), P),
      " sum", float(cross.sum()), " diag ss row0 at t1", float(ss3[t1, t1]), " CS bound ratio max",
      float((cross.abs()/(d[:P, None]*d[None, P:])).max()), "mean", float((cross/(d[:P, None]*d[None, P:])).mean()))
gen = torch.Generator().manual_seed(9)
res = {k: [] for k in ("exact", "dropped", "cs+1")}
ssd = ss3.clone(); ssd[:P, P:] = 0; ssd[P:, :P] = 0
ssb = ss3.clone(); bnd = d[:, None]*d[None, :]; ssb[:P, P:] = bnd[:P, P:]; ssb[P:, :P] = bnd[P:, :P]
for _ in range(400):
    y = torch.multinomial(LAW, 2*P, True, generator=gen)
    labels = torch.unique(y)
    for k, ss in (("exact", ss3), ("dropped", ssd), ("cs+1", ssb)):
        x, vp, e, h = L.contribution(hs3, ss, y, labels, K, 1.0, OMEGA, EPS, SIGMA_O, 256*P)
        res[k].append(L.gain_curvature(x, LAW, labels) + (vp,))
for k, r in res.items():
    r = torch.tensor(r, dtype=L.DT); print(k, "E[a] %.5g E[b] %.5g E[V'] %.5g" % tuple(r.mean(0)))
ex = torch.tensor(res["exact"]); dr = torch.tensor(res["dropped"])
print("dropped/exact - 1: a %+.3e b %+.3e (paired, per id in two rows)" % (dr[:, 0].mean()/ex[:, 0].mean()-1, dr[:, 1].mean()/ex[:, 1].mean()-1))
