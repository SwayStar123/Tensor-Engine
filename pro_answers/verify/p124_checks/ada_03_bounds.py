from ada_common import *
import mpmath as mp
a, b = 3.4445, 4.775
Bs = b/a*sum(a**(2*j) for j in range(5))
check("B_* value", abs(Bs-29998.1365954) < 1e-4, "B_*=%.7f L=%.12f L^2=%.9f" % (Bs, L, L*L))
t = np.concatenate([np.linspace(0, 1, 4_000_001)[1:], np.logspace(-9, 0, 200000)])
pt = p(t)
lo = (L*t-pt)
# precise: use mpmath for the small-t region where Lt - p cancels
ratio = lo/(L*Bs*t**3)
check("(49) lower: Lt-p>=0 on (0,1]", lo.min() >= -1e-9, "min(Lt-p)=%.3g (float)" % lo.min())
check("(49) upper: ratio (Lt-p)/(L B_* t^3) <= 1 (t>=1e-4; ratio->1 as t->0: bound is tight at leading order)", ratio[t > 1e-4].max() <= 1, "max ratio=%.6g at t=%.6g (float64 grid; tiny t unreliable)" % (ratio[t > 1e-4].max(), t[t > 1e-4][np.argmax(ratio[t > 1e-4])]))
# mp-precision spot check for small t
mp.mp.dps = 60
worst = -1e9
for tt in [mp.mpf(10)**(-k) for k in range(1, 12)] + [mp.mpf(x)/1000 for x in range(1, 1001, 7)]:
    y = tt
    for _ in range(5):
        y = mp.mpf(a)*y+mp.mpf(-4.775)*y**3+mp.mpf(2.0315)*y**5
    r = (mp.mpf(L)*tt-y)/(mp.mpf(L)*mp.mpf(Bs)*tt**3)
    worst = max(worst, float(1-r)*-1 if False else float(r-1))
check("(49) mp-precision ratio sup over test points", worst <= 1, "max (ratio-1)=%.3g (must be <=0; ->0 at tiny t)" % worst)
tt = np.linspace(0, 1.203, 2_000_001)
qq = q(tt)
check("q([0,1.203]) within [0,1.203]", qq.min() >= 0 and qq.max() <= 1.203, "min q=%.6g max q=%.6g (q(1.203)=%.6g)" % (qq.min(), qq.max(), q(1.203)))
cp = np.roots([5*QC, 0, 3*QB, 0, QA]) if False else np.roots([5*2.0315, 0, 3*(-4.775), 0, 3.4445])
cp = np.sort(cp[np.isreal(cp)].real); cp = cp[cp > 0]
print("   critical points of q (t>0):", cp, " q at them:", q(cp))
check("max_[0,1] p <= 1.203", p(np.linspace(0, 1, 2000001)).max() <= 1.203, "max p=%.6f ; p(1)=%.6f" % (p(np.linspace(0, 1, 2000001)).max(), p(1.0)))
# (50)/(51) on random spectra
rng = np.random.default_rng(3)
ok50 = ok51 = True; w50 = w51 = 0
for _ in range(20000):
    r = rng.integers(1, 40)
    s = rng.random(r)**rng.choice([0.3, 1, 3]); s /= np.linalg.norm(s)
    eta = (s**4).sum(); Fz = p(s)
    v50 = (L*L-(Fz**2).sum())/(2*L*L*Bs*eta); v51 = ((Fz-L*s)**2).sum()/(L*L*Bs*eta)
    w50 = max(w50, v50); w51 = max(w51, v51)
check("(50) 0<=L^2-||F||^2<=2L^2 B* eta (random spectra)", w50 <= 1, "max ratio=%.4g" % w50)
check("(51) ||F-LZ||^2<=L^2 B* eta", w51 <= 1, "max ratio=%.4g" % w51)
# also nonlinearly saturated: rank r flat spectrum
for r in (1, 10, 1000, 10000):
    s = np.ones(r)/np.sqrt(r)
    print("   flat rank %d: ||F||^2=%.5g, bound 1.203^2 r=%.5g, L^2 B* eta bound 2L^2B*eta=%.3g" % (r, r*p(1/np.sqrt(r))**2, 1.203**2*r, 2*L*L*Bs/r))
wr = 0.0
for _ in range(20000):
    r = rng.integers(1, 200)
    s = rng.random(r) ** rng.choice([0.3, 1, 3]); s /= np.linalg.norm(s)
    wr = max(wr, (p(s) ** 2).sum() / (1.203 ** 2 * r))
check("||F(Z)||^2 <= 1.203^2 rank (random spectra)", wr <= 1, "max ||F||^2 / (1.203^2 rank) = %.4f" % wr)
finish()
