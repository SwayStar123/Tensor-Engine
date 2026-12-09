# Endpoint-pinch (Landau) points of B(t) = E[phi'(U) phi'(U + sqrt(2t) phi'(U) C)], C arcsine on [-1,1].
# Pinch: U + w phi'(U) = p (a pole of phi'), 1 + w phi''(U) = 0, t = w^2/2.  Prints |t*| and 1/|t*| (predicted rate).
import mpmath as mp
mp.mp.dps = 30

def tanh_d(z): return mp.sech(z)**2
def tanh_dd(z): return -2*mp.sech(z)**2*mp.tanh(z)
sig = lambda z: 1/(1+mp.e**(-z))
def silu_d(z): s = sig(z); return s + z*s*(1-s)
def silu_dd(z): s = sig(z); return 2*s*(1-s) + z*s*(1-s)*(1-2*s)

def pinches(d1, d2, pole, starts):
    out = set()
    for u0, w0 in starts:
        try:
            u, w = mp.findroot(lambda u, w: [1/(u + w*d1(u) - pole), 1 + w*d2(u)], (u0, w0)) if False else \
                   mp.findroot(lambda u, w: [(u + w*d1(u) - pole), 1 + w*d2(u)], (u0, w0))
        except Exception:
            continue
        t = w**2/2
        out.add((round(float(t.real), 8), round(float(t.imag), 8), complex(u), complex(w)))
    return sorted(out, key=lambda r: abs(complex(r[0], r[1])))

import itertools
grid = [mp.mpc(a, b) for a, b in itertools.product([-2, -1, -0.5, 0.3, 1, 2], [-1.5, -0.5, 0.5, 1.5])]
for name, d1, d2, pole in [("tanh", tanh_d, tanh_dd, 1j*mp.pi/2), ("silu", silu_d, silu_dd, 1j*mp.pi)]:
    res = pinches(d1, d2, pole, [(u, w) for u in grid for w in grid[:8]])
    print(name)
    for tr, ti, u, w in res[:6]:
        t = complex(tr, ti)
        print(f"  t*={t:.6f} |t*|={abs(t):.6f} 1/|t*|={1/abs(t):.6f} arg(t*)/pi={float(mp.arg(t)/mp.pi):.4f} U*={u:.4f}")
