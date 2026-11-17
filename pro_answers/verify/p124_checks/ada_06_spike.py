from ada_common import *
rng = np.random.default_rng(21)
m = n = 256; K = 64; N = 60
r = np.full(m, (m/2)/(m-1)); r[0] = m/2
sr = np.sqrt(r); fac = sr.sum()/m
print("sum r=%.3f  sum sqrt(r)/m = %.5f" % (r.sum(), fac))
acc = {k: [] for k in ("S_real", "G_real", "G_real0", "S_corr", "G_corr", "G_corr0", "S_unc", "G_unc", "S_sur0", "G_sur0")}
for _ in range(N):
    U = rng.standard_normal((m, K)); V = rng.standard_normal((n, K)); G0 = U@V.T; E = rng.standard_normal((m, n))
    G = sr[:, None]*G0
    Fs = ns_matrix(np.sign(G)); assert np.array_equal(np.sign(G), np.sign(G0))
    acc["S_real"].append((Fs**2).sum()); acc["G_real"].append((G*Fs).sum()); acc["G_real0"].append((G0*Fs).sum())
    Wc = (ALPHA*G0/np.sqrt(K)+BETA*E)/np.sqrt(n)   # = (alpha R^-1/2 G/sqrt K + beta E)/sqrt n
    Fc = ns_matrix(Wc)
    acc["S_corr"].append((Fc**2).sum()); acc["G_corr"].append((G*Fc).sum()); acc["G_corr0"].append((G0*Fc).sum())
    Wu = (ALPHA*G/np.sqrt(K)+BETA*E)/np.sqrt(n)
    Fu = ns_matrix(Wu)
    acc["S_unc"].append((Fu**2).sum()); acc["G_unc"].append((G*Fu).sum())
f = lambda v: (np.mean(v), np.std(v)/np.sqrt(len(v)))
R = {k: f(v) for k, v in acc.items()}
for k, (mu, se) in R.items():
    if k in R: print("   %-8s %.5g +- %.2g" % (k, mu, se))
check("(57) corrected-surrogate gain = fac * E<G0,F(W0)> (exchangeability)", abs(R["G_corr"][0]/(fac*R["G_corr0"][0])-1) < 4*max(R["G_corr"][1]/R["G_corr"][0], 1e-3), "G_corr=%.5g  fac*G_corr0=%.5g" % (R["G_corr"][0], fac*R["G_corr0"][0]))
check("(57) real Sign gain = fac * E<G0,F(S)>", abs(R["G_real"][0]/(fac*R["G_real0"][0])-1) < 4*max(R["G_real"][1]/R["G_real"][0], 1e-3), "G_real=%.5g fac*G_real0=%.5g" % (R["G_real"][0], fac*R["G_real0"][0]))
dc_s = R["S_corr"][0]/R["S_real"][0]-1; du_s = R["S_unc"][0]/R["S_real"][0]-1
dc_g = R["G_corr"][0]/R["G_real"][0]-1; du_g = R["G_unc"][0]/R["G_real"][0]-1
print("   rel err vs REAL: corrected size %+.4f gain %+.4f | uncorrected size %+.4f gain %+.4f" % (dc_s, dc_g, du_s, du_g))
check("corrected (56) closer to real than uncorrected (size and gain)", abs(dc_s) < abs(du_s) and abs(dc_g) < abs(du_g), "|corr| %.4f/%.4f < |unc| %.4f/%.4f" % (abs(dc_s), abs(dc_g), abs(du_s), abs(du_g)))
check("corrected within 2% of real", abs(dc_s) < 0.02 and abs(dc_g) < 0.03, "size %+.4f gain %+.4f" % (dc_s, dc_g))
finish()
