from ada_common import *
rng = np.random.default_rng(31)
K = 64
form58 = p(1.0)**2
form59 = p(ALPHA)**2 + L**2*BETA2
print("p(1)^2=%.6f  p(alpha)^2=%.6f  L^2 beta^2=%.2f  formula (59)=%.2f" % (form58, p(ALPHA)**2, L**2*BETA2, form59))
for (m, n, N) in [(256, 256, 20), (512, 512, 10), (1024, 1024, 4), (2048, 2048, 2), (256, 512, 10)]:
    Ss = []; Su = []; Gu = []; Gr = []
    for _ in range(N):
        U = rng.standard_normal((m, K)); V = rng.standard_normal((n, K)); G0 = U@V.T
        G = np.ones((m, 1))@(np.ones((1, m))@G0)/np.sqrt(m)     # R^{1/2} G0 with R = 11^T
        Fs = ns_matrix(np.sign(G)); Ss.append((Fs**2).sum()); Gr.append((G*Fs).sum())
        W = (ALPHA*G/np.sqrt(K)+BETA*rng.standard_normal((m, n)))/np.sqrt(n)
        Fw = ns_matrix(W); Su.append((Fw**2).sum()); Gu.append((G*Fw).sum())
    sv = np.linalg.svd(W, compute_uv=False); sv = sv/np.linalg.norm(sv)
    print("m=%d n=%d K=%d: real size=%.6f (p(1)^2=%.6f); uncorrected surrogate size MC=%.2f +-%.2f ; formula(59)=%.1f ; top normalised sv of W=%.4f (alpha=%.4f)" % (m, n, K, np.mean(Ss), form58, np.mean(Su), np.std(Su)/np.sqrt(N), form59, sv[0], ALPHA))
    check("(58) real size = p(1)^2, m=%d" % m, abs(np.mean(Ss)-form58) < 1e-5, "%.6f vs %.6f" % (np.mean(Ss), form58))
    check("(59) surrogate size ~ p(alpha)^2+L^2 beta^2 at m=%d (within 20%%)" % m, abs(np.mean(Su)/form59-1) < 0.2, "MC=%.2f formula=%.1f ratio MC/formula=%.4g" % (np.mean(Su), form59, np.mean(Su)/form59))
# saturated-diffuse prediction: p(alpha)^2 + free diffuse part
for m in (256, 512, 1024, 2048):
    # diffuse part ~ square-matrix quarter-circle singular values scaled: sum_i p(beta*s_i/sqrt(m))^2 , s_i^2 MP(1) m-sample (a proxy: simulated)
    E = rng.standard_normal((m, m))/np.sqrt(m); s = np.linalg.svd(E, compute_uv=False)
    val = p(ALPHA)**2 + (p(BETA*s/np.sqrt(m)/np.sqrt(1))**2).sum()
    print("   proxy m=%d: p(alpha)^2 + sum p(beta s_i/sqrt m)^2 = %.2f (diffuse singular values only; not exact)" % (m, val))
finish()
