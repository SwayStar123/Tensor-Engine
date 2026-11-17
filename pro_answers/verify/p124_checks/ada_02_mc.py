from ada_common import *
import time
rng = np.random.default_rng(1)
def mc(m, n, K, ndraw):
    r = {k: [] for k in ("S_real","G_real","S_sur","G_sur","G_sur_cv")}
    for _ in range(ndraw):
        U = rng.standard_normal((m, K)); V = rng.standard_normal((n, K))
        G = U @ V.T
        Fs = ns_matrix(np.sign(G))
        r["S_real"].append((Fs**2).sum()); r["G_real"].append((G*Fs).sum())
        E = rng.standard_normal((m, n))
        W = (ALPHA*G/np.sqrt(K) + BETA*E)/np.sqrt(n)
        Fw = ns_matrix(W)
        r["S_sur"].append((Fw**2).sum()); r["G_sur"].append((G*Fw).sum())
        A0 = U@U.T/K; T = BETA2*np.eye(m)+ALPHA**2*A0
        M = np.linalg.solve(T, A0)  # T^-1 A0 (commute)
        r["G_sur_cv"].append(ALPHA*np.sqrt(n*K)*np.sum(M*(Fw@W.T)))
    return {k: (np.mean(v), np.std(v)/np.sqrt(len(v))) for k, v in r.items()}
res = []
for m in (256, 1024):
    for K in (m//4, m//2, m):
        n = m; t0 = time.time()
        o = mc(m, n, K, 24 if m == 256 else 3)
        f = free(m, n, K)
        fw = free(m, n, K, weight=lambda t: np.ones_like(t))
        fa = free(m, n, K, argscale=2*m)
        print("m=n=%d K=%d  (MC %.0fs)" % (m, K, time.time()-t0))
        for key, fk in (("S_real","S"),("S_sur","S"),("G_real","G"),("G_sur","G"),("G_sur_cv","G")):
            mu, se = o[key]
            rel = f[fk]/mu - 1
            print("   %-9s MC=%.5g +-%.2g   free=%.5g   rel.err(free/MC-1)=%+.4f" % (key, mu, se, f[fk], rel))
        print("   CONTROL unweighted-nu gain: %.5g (vs G_sur_cv %.5g)  rel %+.3f ; wrong arg-scale 2m: S=%.5g G=%.5g (rel S %+.3f)" % (fw["G"], o["G_sur_cv"][0], fw["G"]/o["G_sur_cv"][0]-1, fa["S"], fa["G"], fa["S"]/o["S_sur"][0]-1))
        res.append((m, K, f["S"]/o["S_sur"][0]-1, f["G"]/o["G_sur_cv"][0]-1, f["S"]/o["S_real"][0]-1, f["G"]/o["G_real"][0]-1))
        # pass criteria: free vs surrogate within 2% (model claim); report real separately
        check("m=%d K=%d free vs surrogate MC size/gain within 2%%" % (m, K), abs(res[-1][2]) < 0.02 and abs(res[-1][3]) < 0.02, "relS=%+.4f relG=%+.4f" % res[-1][2:4])
        check("m=%d K=%d free vs REAL Sign MC size/gain within 5%%" % (m, K), abs(res[-1][4]) < 0.05 and abs(res[-1][5]) < 0.05, "relS=%+.4f relG=%+.4f" % res[-1][4:6])
finish()
