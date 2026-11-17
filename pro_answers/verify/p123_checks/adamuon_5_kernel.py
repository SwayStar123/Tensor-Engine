"""(7.10)-(7.13): sign-kernel spectrum, L_K, gain limit; MC of gain at m=n=2048 (arg: draws, default 20)."""
from adamuon_common import *
from scipy import integrate
from scipy.special import eval_gegenbauer, gamma as Gm
rng = np.random.default_rng(5)


def quad_eig(K, l):
    if K == 2:
        v = integrate.quad(lambda th: np.sign(np.cos(th)) * np.cos(l * th), 0, np.pi, points=[np.pi / 2], limit=400)[0]
        return v / np.pi
    al = (K - 2) / 2
    w = lambda t: (1 - t * t) ** ((K - 3) / 2)
    num = integrate.quad(lambda t: eval_gegenbauer(l, al, t) / eval_gegenbauer(l, al, 1.0) * w(t), 0, 1, limit=400)[0]
    den = integrate.quad(w, 0, 1)[0]
    return num / den


for K in range(2, 7):
    err = max(abs(a_l(K, l) - quad_eig(K, l)) for l in range(1, 10, 2))
    report(f'(7.10) a_l (with sign) vs Funk-Hecke quadrature K={K}, l=1,3,5,7,9', err < 1e-7, f'max err {err:.2e}')
    # even degrees vanish
    ev = max(abs(quad_eig(K, l)) for l in range(2, 10, 2))
    report(f'(7.10) even-degree eigenvalues vanish K={K}', ev < 1e-8, f'{ev:.2e}')
# multiplicity: dim of harmonic polynomials
from scipy.special import comb
for K in range(2, 8):
    ok = all(abs(d_mult(K, l) - (2 if K == 2 else comb(K + l - 1, l) - comb(K + l - 3, l - 2))) < 1e-6 * max(1, d_mult(K, l)) for l in range(1, 12))
    report(f'(7.10) multiplicity d_K,l = dim harmonic polys K={K}, l<=11', ok)
J = 2_000_000
ls = 2 * np.arange(J) + 1
for K in (2, 3, 4, 5, 6):
    s = np.sum(d_mult(K, ls.astype(float)) * a_l(K, ls) ** 2)
    print(f'  K={K}: sum_odd d a^2 truncated at l<{2*J} = {s:.10f} (1-sum={1-s:.2e}, tail ~ 1/l)')
    report(f'(7.11) sum_odd d a^2 = 1 K={K} (tail-consistent)', abs(1 - s) < 3e-6)

# L_K and truncation bound (7.12)
A = ns.A ** 5
ref = {2: 599.14, 3: 4137.03, 4: 10025.79}
L = {}
for K in (2, 3, 4):
    full = np.sum(d_mult(K, ls.astype(float)) * ns.p(a_l(K, ls)) ** 2)
    tail = A ** 2 * (1 - np.sum(d_mult(K, ls.astype(float)) * a_l(K, ls) ** 2))
    L[K] = full + tail
    print(f'  K={K}: L_K (J={J} terms) = {full:.3f}; + exact linear-regime tail A^2(1-sum) = {tail:.3f} -> {L[K]:.3f}; P121: {ref[K]}')
    report(f'(7.11) L_K matches P121 K={K}', abs(L[K] / ref[K] - 1) < 5e-4, f'{L[K]:.3f} vs {ref[K]}')
    for Lt in (11, 101, 1001):
        m_ = ls <= Lt
        tr = np.sum(d_mult(K, ls[m_].astype(float)) * ns.p(a_l(K, ls[m_])) ** 2)
        b = A ** 2 * (1 - np.sum(d_mult(K, ls[m_].astype(float)) * a_l(K, ls[m_]) ** 2))
        print(f'     truncation l<={Lt}: partial {tr:.2f}, (7.12) bound on loss {b:.2f}, actual loss {L[K]-tr:.2f}')
        report(f'(7.12) truncation bound valid K={K}, L={Lt}', L[K] - tr <= b + 1e-6)

# gain limit (7.13)
def gain_limit(K):
    ek = np.sqrt(2) * Gm((K + 1) / 2) / Gm(K / 2)
    return ek ** 2 * float(ns.p(np.array(a_l(K, 1))))


import sys
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
m = 2048
for K in (2, 3, 4):
    gl = gain_limit(K)
    g, s = [], []
    for _ in range(N):
        G = sample_G(rng, m, m, K, np.float32)
        U = ns_fast(np.sign(G))
        g.append(np.sum(G.astype(np.float64) * U) / m)
        s.append(np.sum(U * U))
    (mg, sg), (ms, ss) = mean_se(g), mean_se(s)
    print(f'  K={K} m=n={m}: gain MC {mg:.4f}+-{sg:.4f} (N={N}) limit (7.13) {gl:.4f} rel {mg/gl-1:+.4f} z={(mg-gl)/sg:+.1f}; size MC {ms:.1f}+-{ss:.1f} vs L_K {L[K]:.1f} (ratio {ms/L[K]:.3f})', flush=True)
    report(f'(7.13) gain limit within 2% of MC at m=2048 K={K}', abs(mg / gl - 1) < 0.02, f'MC {mg:.4f}+-{sg:.4f} limit {gl:.4f} z={(mg-gl)/sg:+.1f}')
    # controls: a_1 -> wrong linearization, and Gaussian-radii dropped
    wrong = (2 / np.pi if K == 2 else 1) * float(ns.p(np.array(a_l(K, 1)))) * K
    print(f'     control (E chi)^2 -> K: {wrong:.4f}')
for K, v in ((2, 1.0609), (3, 1.12536), (4, 1.99884)):
    # P121's normalisation is gain / sqrt(K) (adamuon_5b_p121norm.py)
    report(f'(7.13) limit / sqrt(K) reproduces P121 limit K={K}', abs(gain_limit(K) / np.sqrt(K) - v) < 5e-4, f'{gain_limit(K) / np.sqrt(K):.5f} vs {v}')
finish()
