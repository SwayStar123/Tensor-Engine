# Item 1: exact identities (49),(51),(52),(53),(54),(55)-(57),(58) with wrong-variant controls.
from asym_common import *
from scipy import integrate
from math import sqrt, pi, exp
from numpy.polynomial.hermite_e import hermegauss

def rel(a, b): return abs(a - b) / max(abs(b), 1e-300)

print("== (49) sigma=0: M=(n+C+B)^-m ; control (n+C)^-m")
for (n, C, B, parts, e) in [(3, 1, 0.5, (2,), 1), (4, 2, 1.0, (1, 1), 2), (5, 0, 2.0, (3,), 0)]:
    m = sum(parts) + e
    v = mom(n, C, B, 0.0, parts, e) if not (C == 0 and e) else None
    print(f" n={n} C={C} B={B} {parts} e={e}: eval={v:.12e} formula relerr={rel(v,(n+C+B)**-m):.1e}  control(no B) relerr={rel(v,(n+C)**-m):.1e}")
print(" overlap(n,0,rho)=1/n:", [overlap(n, 0.0, r).value * n for n, r in [(3, .5), (7, -1.0)]])

print("== (51) n=2 table; U=sigma Z/sqrt2 (2 Gaussian), U=sigma Z/2 (1 Gaussian + 1 const)")
gh_x, gh_w = hermegauss(200); gh_w = gh_w / gh_w.sum()
def table(sig, kU):
    phi = lambda z: exp(-z * z / 2) / sqrt(2 * pi)
    J = 0.25 * integrate.quad(lambda z: phi(z) / np.cosh(sig * z / kU) ** 2, -40, 40, epsabs=1e-15, epsrel=1e-14, limit=400, points=[0])[0]
    K = integrate.quad(lambda z: phi(z) / np.cosh(sig * z / kU) ** 4, -40, 40, epsabs=1e-15, epsrel=1e-14, limit=400, points=[0])[0] / 16
    return {(1,0):.5, (2,0):.5-J, (1,1):J, (3,0):.5-1.5*J, (2,1):J/2, (4,0):.5-2*J+K, (3,1):J/2-K, (2,2):K}, J, K
for sig in [0.5, 1.0, 3.0]:
    t2, J, K = table(sig, sqrt(2)); t1, _, _ = table(sig, 2.0)
    worst2 = worst1 = worst_ctrl = worst_pert = 0
    for (a, b), val in t2.items():
        parts = (a, b) if b else (a,)
        parts = tuple(sorted(parts, reverse=True))
        ev = mom(2, 0, 0, sig, parts, 0)
        worst2 = max(worst2, rel(ev, val))
        # constant variant: q1^a q2^b -> Gaussian exponent a, c exponent b (n=1,C=1), symmetric so any assignment
        ev1 = mom(1, 1, 0, sig, (a,), b) if a else None
        if ev1 is not None:
            worst1 = max(worst1, rel(ev1, t1[(a, b)]))
            worst_ctrl = max(worst_ctrl, rel(ev1, t2[(a, b)]))   # wrong U scale (sqrt2 instead of 2)
        worst_pert = max(worst_pert, rel(ev, val * (1 + 1e-3 * (a == 3 and b == 1)) if (a, b) == (3, 1) else val)) if (a, b) == (3, 1) else worst_pert
    # perturbed coefficient: E q1^4 = 1/2 - 2.1 J + K
    ev4 = mom(2, 0, 0, sig, (4,), 0)
    print(f" sigma={sig}: n=2 table max relerr={worst2:.1e}; const-variant (U=sigZ/2) max relerr={worst1:.1e}; const-variant using U=sigZ/sqrt2 relerr={worst_ctrl:.1e}; "
          f"control E q^4 with -2.1J relerr={rel(ev4,.5-2.1*J+K):.1e}")
    # (1-keys const variant has entries with a=0 (c-only) omitted)
print("== (52) H2(1)+H2(-1)=1")
for sig in [0.3, 1.0, 3.0]:
    a = overlap(2, sig, 1.0); b = overlap(2, sig, -1.0)
    print(f" sigma={sig}: sum={a.value+b.value:.15f} (bounds {a.bound:.0e},{b.bound:.0e}); control H2(1)+H2(1)={2*a.value:.6f}")

print("== (53) normalisation  M(l,e)=sum_i M(l+e_i,e)+(n-s)M(l+(1),e)+D M(l,e+1)")
def lhs_rhs(n, C, B, sig, l, e, perturb=None):
    D = C + B
    s = len(l)
    srt = lambda x: tuple(sorted(x, reverse=True))
    M = lambda ll, ee: mom(n, C, B, sig, srt(ll), ee)
    r = 0.0
    for i in range(s):
        ll = list(l); ll[i] += 1; r += M(ll, e)
    ns = n - s
    t2 = ns * M(list(l) + [1], e) if ns > 0 else 0.0
    t3 = D * M(l, e + 1)
    if perturb == 'noD': t3 = C * M(l, e + 1)
    if perturb == 'ns': t2 = (ns + 1) * M(list(l) + [1], e)
    if perturb == 'sign': t3 = -t3
    return M(l, e), r + t2 + t3
for (n, C, B, sig, l, e) in [(4, 1, 0.0, 0.8, (1,), 0), (4, 1, 0.7, 0.8, (1,), 1), (5, 2, 1.5, 1.5, (2,), 0), (3, 1, 2.0, 2.0, (1, 1), 0), (6, 1, 0.5, 3.0, (1,), 2), (5, 1, 3.0, 0.5, (), 3)]:
    if not l: continue
    a, b = lhs_rhs(n, C, B, sig, l, e)
    cs = [rel(*lhs_rhs(n, C, B, sig, l, e, p)) for p in ('noD', 'ns', 'sign')]
    print(f" n={n} C={C} B={B} s={sig} l={l} e={e}: lhs={a:.12e} rhs={b:.12e} relerr={rel(a,b):.1e}; controls(noD(use C),ns+1,sign) relerr={cs[0]:.1e},{cs[1]:.1e},{cs[2]:.1e}")
print(" (C=0,B>0 with e>0 is not computed by the evaluator (returns 0); M depends on C,B only via D=C+B, so (C=1,B) covers it)")

print("== (54) (-1)^r d^r/dB^r M(l,e) = (m)_r M(l,e+r)   (C=1, 4th-order stencil)")
def stencil(f, x, h, r):
    if r == 1: return (-f(x+2*h) + 8*f(x+h) - 8*f(x-h) + f(x-2*h)) / (12*h)
    return (-f(x+2*h) + 16*f(x+h) - 30*f(x) + 16*f(x-h) - f(x-2*h)) / (12*h*h)
for (n, sig, l, e, B0) in [(4, 0.9, (1,), 1, 0.8), (4, 1.5, (1, 1), 0, 2.0), (5, 0.6, (2,), 0, 0.5), (3, 2.0, (1,), 1, 1.5)]:
    for r in (1, 2):
        m = sum(l) + e
        if m + r > 4: continue
        h = 0.01 * B0
        d = stencil(lambda B: mom(n, 1, B, sig, l, e), B0, h, r) * (-1) ** r
        poch = np.prod([m + k for k in range(r)])
        rhs = mom(n, 1, B0, sig, l, e + r)
        print(f" n={n} s={sig} l={l} e={e} B={B0} r={r}: FD={d:.10e} (m)_r M={poch*rhs:.10e} relerr={rel(d,poch*rhs):.1e}; control m^r: {rel(d,m**r*rhs) if r>1 else float('nan'):.1e}; control sign flip: {rel(-d,poch*rhs):.1e}")

print("== (55) dM/dv = 1/2 E[f(sum l^2 - 2m sum l_i q_i + m(m+1) sum q^2 - m sum q)]  (v=sigma^2, FD in v)")
def rhs55(n, C, B, sig, l, e, c2=-2, c3=None, c4=-1):
    m = sum(l) + e; s = len(l); D = C + B
    srt = lambda x: tuple(sorted(x, reverse=True))
    M = lambda ll, ee: mom(n, C, B, sig, srt(ll), ee)
    t1 = sum(x * x for x in l) * M(l, e)
    t2 = 0
    for i in range(s):
        ll = list(l); ll[i] += 1; t2 += l[i] * M(ll, e)
    sq = 0; sm = 0
    for i in range(s):
        ll = list(l); ll[i] += 2; sq += M(ll, e)
        ll = list(l); ll[i] += 1; sm += M(ll, e)
    if n > s:
        sq += (n - s) * M(list(l) + [2], e); sm += (n - s) * M(list(l) + [1], e)
    c3 = m * (m + 1) if c3 is None else c3
    return 0.5 * (t1 + c2 * m * t2 + c3 * sq + c4 * m * sm)
for (n, C, B, v0, l, e) in [(4, 1, 0.0, 0.5, (1,), 1), (4, 1, 0.7, 1.0, (2,), 0), (3, 2, 1.0, 2.0, (1, 1), 0), (3, 1, 0.5, 4.0, (1,), 1), (4, 0, 0.0, 1.0, (2,), 0)]:
    fd = stencil(lambda v: mom(n, C, B, sqrt(v), l, e), v0, 0.01 * v0, 1)
    a = rhs55(n, C, B, sqrt(v0), l, e)
    ca = rhs55(n, C, B, sqrt(v0), l, e, c2=-1)
    cb = rhs55(n, C, B, sqrt(v0), l, e, c3=0)
    cc = rhs55(n, C, B, sqrt(v0), l, e, c4=+1)
    print(f" n={n} C={C} B={B} v={v0} l={l} e={e}: FD={fd:.10e} RHS={a:.10e} relerr={rel(fd,a):.1e}; controls(-2m->-m, drop m(m+1), +m): {rel(fd,ca):.1e},{rel(fd,cb):.1e},{rel(fd,cc):.1e}")

print("== (57) dQ_n/dv = E[S2-4S3+3S2^2]; (56) d/dv E log Z = (1-Q_n)/2")
for (n, v0) in [(2, 0.5), (3, 1.0), (4, 2.0), (6, 0.3)]:
    sig = sqrt(v0)
    Qf = lambda v: sum_p2(n, sqrt(v)).value
    fd = stencil(Qf, v0, 0.01 * v0, 1)
    M = lambda parts: mom(n, 0, 0, sig, parts, 0)
    S2 = n * M((2,)); S3 = n * M((3,)); S22 = n * M((4,)) + n * (n - 1) * M((2, 2))
    def r57(c4=-4, c3=3): return S2 + c4 * S3 + c3 * S22
    print(f" n={n} v={v0}: FD dQ/dv={fd:.10e} formula={r57():.10e} relerr={rel(fd,r57()):.1e}; controls(-4->-3, 3->2): {rel(fd,r57(c4=-3)):.1e},{rel(fd,r57(c3=2)):.1e}")
# (56) via Gauss-Hermite for n=2,3
def Elogz(n, v, K=60):
    x, w = hermegauss(K); w = w / w.sum()
    grids = np.meshgrid(*([x] * n), indexing='ij'); W = 1.0
    for i in range(n): W = W * w[(slice(None),) + (None,) * (n - 1 - i)] if False else W
    ws = np.meshgrid(*([w] * n), indexing='ij'); W = np.prod(ws, axis=0)
    Z = sum(np.exp(sqrt(v) * g) for g in grids)
    return (W * np.log(Z)).sum()
for (n, v0) in [(2, 0.5), (3, 1.0), (3, 2.0)]:
    fd = stencil(lambda v: Elogz(n, v), v0, 0.05 * v0, 1)
    Q = sum_p2(n, sqrt(v0)).value
    print(f" (56) n={n} v={v0}: FD dElogZ/dv={fd:.10e} (1-Q)/2={(1-Q)/2:.10e} relerr={rel(fd,(1-Q)/2):.1e}; control (1+Q)/2 relerr={rel(fd,(1+Q)/2):.1e}; control (1-Q) relerr={rel(fd,1-Q):.1e}")

print("== (58) rho-monotonicity, H_n(0)=1/n, H_n(1)=Q_n")
for n in [2, 3, 5, 20]:
    for sig in [0.5, 1.5, 4.0]:
        rhos = np.linspace(-1, 1, 21)
        H = np.array([overlap(n, sig, float(r)).value for r in rhos])
        Q = sum_p2(n, sig).value
        print(f" n={n} s={sig}: min diff(H)={np.diff(H).min():.2e} (must be >0); H(0)*n-1={overlap(n,sig,0.0).value*n-1:.1e}; H(1)-Q={H[-1]-Q:.1e}; H(-1)={H[0]:.6f}<1/n={1/n:.6f}; control reversed-order monotone? {bool(np.all(np.diff(H[::-1])>0))}")
print(" (58) derivative formula vs FD of overlap (RHS by MC, common draws)")
rng = np.random.default_rng(11); N = 6_000_000
for (n, sig, rho) in [(3, 0.8, 0.4), (4, 1.2, -0.3)]:
    x = rng.normal(0, sig, (N, n)); y = rng.normal(0, sig, (N, n))
    x2 = rho * x + sqrt(1 - rho**2) * y
    p = np.exp(x); p /= p.sum(1, keepdims=True); p2 = np.exp(x2); p2 /= p2.sum(1, keepdims=True)
    inner = (1 - p[:, 0]) * (1 - p2[:, 0]) + (p[:, 1:] * p2[:, 1:]).sum(1)
    f = n * sig**2 * p[:, 0] * p2[:, 0] * inner
    fm = n * sig**2 * p[:, 0] * p2[:, 0] * ((1 - p[:, 0]) * (1 - p2[:, 0]) - (p[:, 1:] * p2[:, 1:]).sum(1))
    h = 0.02
    fd = (-overlap(n, sig, rho + 2*h).value + 8*overlap(n, sig, rho + h).value - 8*overlap(n, sig, rho - h).value + overlap(n, sig, rho - 2*h).value) / (12*h)
    se = f.std() / sqrt(N)
    print(f" n={n} s={sig} rho={rho}: FD H'={fd:.6f}; (58) RHS MC={f.mean():.6f} se={se:.1e} z={(f.mean()-fd)/se:+.2f}; control (sum_j -> minus) MC={fm.mean():.6f}; control no sigma^2: {f.mean()/sig**2:.6f}")
