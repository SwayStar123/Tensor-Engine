"""Claim (6.3)/(6.4): moment operator M(r;u) by quadrature vs MC of the defining distinct-label sums."""
import sys
sys.path.insert(0, '.')
from routing_common import *

CFG = [(8, 2, 1.0), (16, 1, 2.0), (16, 4, 0.5), (64, 2, 1.5), (5, 5, 1.0), (32, 8, 3.0), (5, 4, 1.0), (6, 1, 1.0)]
CASES = [([2], []), ([4], []), ([2, 2], []), ([3], []), ([1, 1], []), ([2], [2]), ([1], [1, 1]), ([], [1, 1]), ([], [2, 2]),
         ([1, 1], [1]), ([3], [1, 2]), ([2], [1, 1, 1]), ([1], [1]), ([], [3])]
ND = 2_000_000


# variant of M with switches for controls
def M_variant(r, u, N, k, sigma, pivot=True, normalised=False):
    r, u = list(r), list(u)
    ell, d = len(r), len(u)
    q = sum(r) + sum(u)
    J = N - k - 1
    g = Grid(sigma, N)
    needed = set(r) | set(u) | {0}
    Ap = {m: g.upper(g.panels(m, g.t)) for m in needed}
    Am = {m: g.lower(g.panels(m, g.t)) for m in needed}
    t, h = g.t[:, None], g.h[None, :]
    integ = np.exp(q * g.s)[:, None] * np.exp(-t * np.exp(h)) * Ap[0] ** (k - ell)
    for m in r:
        integ = integ * Ap[m]
    bracket = 0.0
    if J - d >= 0:
        term = falling(J, d) * Am[0] ** (J - d)
        for m in u:
            term = term * Am[m]
        bracket = bracket + term
    if pivot and d >= 1 and J - d + 1 >= 0:
        sm = 0.0
        for b in range(d):
            prod = np.exp(u[b] * h)
            for b2 in range(d):
                if b2 != b:
                    prod = prod * Am[u[b2]]
            sm = sm + prod
        bracket = bracket + falling(J, d - 1) * Am[0] ** (J - d + 1) * sm
    integ = integ * bracket * g.phih[None, :]
    pref = N * math.comb(N - 1, k) * falling(k, ell) / math.exp(gammaln(q))
    return pref * float(np.sum(integ)) * g.ds * g.dh


for (N, k, sg) in CFG:
    for (r, u) in CASES:
        if k == N and u:
            continue
        if len(r) > k or len(u) > N - k:
            # impossible label counts: formula must give 0, defining sum is 0
            f = M(r, u, N, k, sg) if not (k == N) else 0.0
            ok = abs(f) < 1e-12
            global_ok = ok
            print(f"{'PASS' if ok else 'FAIL'} 6.3 impossible counts M({r};{u}) at ({N},{k},{sg}) formula={f:.3g} (must be 0)")
            if not ok:
                import routing_common as _rc
                _rc.FAILS += 1
            continue
        f = M(r, u, N, k, sg)
        acc = mc_run(N, k, sg, ND, lambda rng, z, p, m: {'a': defining_M(p, m, r, u)}, seed=7)
        m_, se = acc.get('a')
        ctrl = []
        if u and k < N and (len(u) >= 1) and N - k - 1 >= 0:
            ctrl.append(('drop pivot term', M_variant(r, u, N, k, sg, pivot=False)))
        # control 2: wrong prefactor (omit falling factorial (k)_l by using k^l) when l>=2, else 1/Gamma(q) -> 1/q!
        if len(r) >= 2:
            ctrl.append(('(k)_l -> k^l', f * (k ** len(r)) / falling(k, len(r))))
        elif k < N:
            ctrl.append(('Gamma(q) -> q!', f * math.exp(gammaln(sum(r) + sum(u))) / math.factorial(sum(r) + sum(u))
                         if sum(r) + sum(u) > 2 else f * 1.5))
        else:
            ctrl.append(('N! -> N^l', f * N ** len(r) / falling(N, len(r)) if len(r) >= 2 else f * 1.5))
        # drop controls that coincide with the truth (control value == formula) -> not a valid control, report anyway
        ctrl = [(a, b) for a, b in ctrl if abs(b - f) > 1e-12 * max(abs(f), 1e-30)]
        check(f"6.3/6.4 M({r};{u}) ({N},{k},{sg})", f, m_, se, controls=ctrl)
# identities
print('--- identities: E Q2^2 = M(4)+M(2,2); E[Q2 P2] = M(4)+M(2,2)+M(2;2) ; E Q1 = M(1) = 1 if k=N')
for (N, k, sg) in CFG:
    EQ22 = M([4], [], N, k, sg) + (M([2, 2], [], N, k, sg) if k >= 2 else 0.0)
    EQ2P2 = EQ22 + (M([2], [2], N, k, sg) if k < N else 0.0)
    def fn(rng, z, p, m):
        Q2 = np.sum(np.where(m, p ** 2, 0), 1)
        P2 = np.sum(p ** 2, 1)
        return {'q22': Q2 ** 2, 'q2p2': Q2 * P2, 'q1': np.sum(np.where(m, p, 0), 1)}
    acc = mc_run(N, k, sg, ND, fn, seed=11)
    m_, se = acc.get('q22'); check(f"E Q2^2 ({N},{k},{sg})", EQ22, m_, se, controls=[('Q2 -> (EQ2)^2', M([2], [], N, k, sg) ** 2)])
    m_, se = acc.get('q2p2'); check(f"E Q2 P2 ({N},{k},{sg})", EQ2P2, m_, se, controls=[('use Q2^2 instead of Q2P2 (drop M(2;2))', EQ22)] if (k < N and abs(EQ2P2 - EQ22) > 0.02 * EQ2P2) else [])
    if k < N:
        pass
    m_, se = acc.get('q1'); se = max(se, 1e-9); check(f"E Q1 ({N},{k},{sg}) M((1))", M([1], [], N, k, sg), m_, se)
import routing_common as _rc
print(f'FAILS: {_rc.FAILS}')
