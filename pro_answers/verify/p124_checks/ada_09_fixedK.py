from ada_common import *
import mpmath as mp
from scipy import integrate, special
rng = np.random.default_rng(51)
def lam_formula(K, r):
    l1 = special.gamma(K/2)/(np.sqrt(np.pi)*special.gamma((K+1)/2))
    return l1*(-1)**r*float(mp.rf(0.5, r)/mp.rf((K+1)/2, r))
def lam_fh(K, l):
    if K == 2:
        return integrate.quad(lambda ph: np.sign(np.cos(ph))*np.cos(l*ph), 0, np.pi, points=[np.pi/2], epsabs=1e-13, limit=200)[0]/np.pi
    al = (K-2)/2
    wgt = lambda t: (1-t*t)**((K-3)/2)
    num = integrate.quad(lambda t: special.eval_gegenbauer(l, al, t)/special.eval_gegenbauer(l, al, 1.0)*wgt(t), 0, 1, epsabs=1e-14, epsrel=1e-13)[0]*2
    den = integrate.quad(wgt, -1, 1, epsabs=1e-14)[0]
    return num/den
def dim(K, l):
    return special.comb(l+K-1, K-1, exact=True)-(special.comb(l+K-3, K-1, exact=True) if l >= 2 else 0)
for K in (2, 3, 4, 8):
    worst = 0; line = []
    for r in range(5):
        l = 2*r+1
        a, b = lam_formula(K, r), lam_fh(K, l)
        worst = max(worst, abs(a-b)); line.append("l=%d: %.8f/%.8f" % (l, a, b))
    ev = [abs(lam_fh(K, l)) for l in (0, 2, 4, 6)]
    check("(61) lambda_{2r+1} formula vs Funk-Hecke, K=%d" % K, worst < 1e-9, "max dev %.2e ; formula/quadrature: %s ; even-degree |lambda|: %s" % (worst, "; ".join(line), np.array(ev)))
    if K >= 3:
        dd = [(2*l+K-2)*special.factorial(l+K-3)/(special.factorial(l)*special.factorial(K-2)) for l in range(1, 9)]
        dm = [dim(K, l) for l in range(1, 9)]
        check("multiplicity d_l formula vs dim of harmonics, K=%d" % K, np.allclose(dd, dm), str([int(x) for x in dd]) + " vs " + str(dm))
    else:
        r = np.arange(5)
        check("K=2: lambda_{2r+1}=2(-1)^r/(pi(2r+1))", np.allclose([lam_fh(2, 2*k+1) for k in r], 2*(-1.0)**r/(np.pi*(2*r+1)), atol=1e-10), "")
    # Parseval: sum d lambda^2 -> 1
    S = 0.0
    for r in range(0, 4000):
        l = 2*r+1
        d = 2 if K == 2 else (2*l+K-2)*float(mp.factorial(l+K-3))/(float(mp.factorial(l))*float(mp.factorial(K-2))) if l < 150 else None
        if d is None: break
        S += d*lam_formula(K, r)**2
    print("      K=%d Parseval partial sum (l<150): %.6f (-> 1)" % (K, S))
# (62) K=3 mpmath
mp.mp.dps = 60
a, b, c = mp.mpf("3.4445"), mp.mpf("-4.775"), mp.mpf("2.0315")
def pm(t):
    for _ in range(5):
        t = a*t+b*t**3+c*t**5
    return t
l1 = mp.mpf(1)/2
tot = mp.mpf(0); par = mp.mpf(0); lam = l1; lmax = 1201
for r in range(0, (lmax-1)//2+1):
    l = 2*r+1
    if r > 0:
        lam = lam*(-1)*(mp.mpf(1)/2+r-1)/(2+r-1)
    tot += (2*l+1)*pm(abs(lam))**2
    par += (2*l+1)*lam**2
print("K=3 sum_{l<=1201 odd} d p(|lam|)^2 = %s ; sum d lam^2 = %s ; tau=%s" % (mp.nstr(tot, 15), mp.nstr(par, 15), mp.nstr(1-par, 8)))
check("(62) certified claim 4012.749520 < partial sum < 4012.749521", mp.mpf("4012.749520") < tot < mp.mpf("4012.749521"), mp.nstr(tot, 15))
tau = 1-par; lam_next = abs(lam*(-1)*(mp.mpf(1)/2+(600))/(2+600))
lo = L**2*tau-2*L**2*mp.mpf("29998.1365954")*lam_next**2*tau; hi = L**2*tau
print("   tail bound (64): [%s, %s]; lam_next=%s -> L_3 in [%s, %s]" % (mp.nstr(lo, 8), mp.nstr(hi, 8), mp.nstr(lam_next, 6), mp.nstr(tot+lo, 10), mp.nstr(tot+hi, 10)))
# actual tail by float64 extension (lambda recursion), to l=4e6
r = np.arange(601, 2_000_001); 
lg = special.gammaln(r+0.5)-special.gammaln(0.5)-(special.gammaln(r+2)-special.gammaln(2))
lam_t = 0.5*np.exp(lg); lt = 2*r+1
tail = ((2*lt+1)*p(lam_t)**2).sum(); par_t = ((2*lt+1)*lam_t**2).sum()
tau_end = float(tau)-par_t
L3_est = float(tot)+tail+L**2*tau_end
print("   float tail l in (1201, 4e6]: %.4f ; remaining tau_end=%.3e -> L^2 tau_end=%.3f ; L_3 ~ %.4f" % (tail, tau_end, L**2*tau_end, L3_est))
check("L_3 > 4000 (partial sum alone)", tot > 4000, "partial %.6f, full L_3 ~ %.3f (partial sum only %.1f%% of L_3)" % (float(tot), L3_est, 100*float(tot)/L3_est))
print("   RECONCILE: previous referee L_3 = 4137.2 ; here L_3 ~ %.2f (partial %.3f + tail %.3f)" % (L3_est, float(tot), L3_est-float(tot)))
check("(65) 2048*1.203^2/4000 = 0.740971008", abs(2048*1.203**2/4000-0.740971008) < 1e-9, "%.9f ; with true L_3: %.6f" % (2048*1.203**2/4000, 2048*1.203**2/L3_est))
# (63) MC
mu = 2*np.sqrt(2/np.pi)
lim = mu**2*p(0.5)
print("(63) limit (E chi_3)^2 p(1/2) = %.6f  (E chi_3 = %.6f, p(0.5)=%.6f)" % (lim, mu, p(0.5)))
for (m, N) in [(256, 20), (1024, 6), (2048, 2)]:
    g = []; sz = []
    for _ in range(N):
        G = rng.standard_normal((m, 3))@rng.standard_normal((3, m))
        Fs = ns_matrix(np.sign(G)); g.append((G*Fs).sum()/m); sz.append((Fs**2).sum())
    print("   m=n=%d K=3: gain/sqrt(mn)=%.5f +- %.4f (limit %.5f, ratio %.4f); size=%.2f +- %.2f ; size/L_3=%.4f ; bound m*1.203^2=%.1f" % (m, np.mean(g), np.std(g)/np.sqrt(N), lim, np.mean(g)/lim, np.mean(sz), np.std(sz)/np.sqrt(N), np.mean(sz)/L3_est, m*1.203**2))
    check("(65)-type: size <= 1.203^2 m, m=%d" % m, np.mean(sz) <= m*1.203**2, "%.2f <= %.1f" % (np.mean(sz), m*1.203**2))
    check("(63) gain ratio to limit within 10%% at m=%d" % m, abs(np.mean(g)/lim-1) < 0.10, "ratio %.4f" % (np.mean(g)/lim))
finish()
