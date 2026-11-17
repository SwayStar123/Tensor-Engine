"""Claims (6.11), (6.12): cross-position coefficient C_ab by the four-variable quadrature vs MC; special cases."""
import sys, time
sys.path.insert(0, '.')
import routing_common as rc
from routing_common import *
from scipy.special import gammaln as lgam, roots_legendre


def grid(sigma, span=6.0, dmax=0.3, ng=5):
    d = min(dmax, 0.3 * sigma)
    P = int(math.ceil(2 * span * sigma / d))
    edges = -span * sigma + d * np.arange(P + 1)
    x, w = roots_legendre(ng)
    mid = 0.5 * (edges[:-1] + edges[1:])
    z = (mid[:, None] + 0.5 * d * x[None, :]).reshape(-1)
    wz = np.repeat(0.5 * d * w[None, :], P, axis=0).reshape(-1)
    return dict(d=d, P=P, edges=edges, z=z, wz=wz, ng=ng)


def C_formula(N, ka, kb, sa, sb, rho, ds=0.5, dmax=0.3, ng=5, span=6.0):
    A, B = grid(sa, span, dmax, ng), grid(sb, span, dmax, ng)
    Pa, Pb = A['P'], B['P']
    lo = -span * max(sa, sb) - math.log(N) - 14
    hi = span * max(sa, sb) + 4
    s = np.arange(lo, hi + ds / 2, ds)
    t = np.exp(s)
    ea = np.exp(-t[:, None] * np.exp(A['z'])[None, :]) * A['wz'][None, :]      # (S, Nza)
    eb = np.exp(-t[:, None] * np.exp(B['z'])[None, :]) * B['wz'][None, :]
    if rho < 1:
        zz, zw = A['z'][:, None], B['z'][None, :]
        norm = 1.0 / (2 * math.pi * sa * sb * math.sqrt(1 - rho ** 2))
        K = norm * np.exp(-0.5 / (1 - rho ** 2) * (zz ** 2 / sa ** 2 - 2 * rho * zz * zw / (sa * sb) + zw ** 2 / sb ** 2))
        hw = (np.exp(-0.5 / (1 - rho ** 2) * (A['edges'][:, None] ** 2 / sa ** 2 - 2 * rho * A['edges'][:, None] * B['edges'][None, :] / (sa * sb)
                                              + B['edges'][None, :] ** 2 / sb ** 2)) * norm)
    else:
        assert sa == sb and Pa == Pb
        hw = np.diag(np.exp(-A['edges'] ** 2 / (2 * sa ** 2)) / (sa * math.sqrt(2 * math.pi)) / A['d'])   # diag: phi(h) (dh dh' -> dh)
    ng_ = A['ng']
    # coefficient bookkeeping
    n = N - 1
    terms = []
    for r in range(ka):
        for r2 in range(kb):
            for m in range(0, min(r, r2) + 1):
                n10, n01, n11 = r - m, r2 - m, m
                n00 = n - r - r2 + m
                if n00 < 0:
                    continue
                lc = lgam(n + 1) - lgam(n00 + 1) - lgam(n10 + 1) - lgam(n01 + 1) - lgam(n11 + 1)
                terms.append((n00, n10, n01, n11, math.exp(lc)))
    hfac = np.exp(A['edges'][:, None] + B['edges'][None, :]) * hw * A['d'] * B['d']       # (Pa+1,Pb+1) trapezoid weights
    pa_edge = np.exp(-t[:, None] * np.exp(A['edges'])[None, :])                           # (S,Pa+1)
    pb_edge = np.exp(-t[:, None] * np.exp(B['edges'])[None, :])
    total = 0.0
    for i in range(len(s)):
        # Lpan for all t' at fixed t_i
        if rho < 1:
            Ma = (ea[i][:, None] * K)                                                      # (Nza,Nzb)
            Lnode = Ma[None, :, :] * eb[:, None, :]                                        # (S,Nza,Nzb)
            Lpan = Lnode.reshape(len(s), Pa, ng_, Pb, ng_).sum(axis=(2, 4))               # (S,Pa,Pb)
        else:
            dnode = ea[i][None, :] * eb / A['wz'][None, :] * (np.exp(-A['z'] ** 2 / (2 * sa ** 2)) / (sa * math.sqrt(2 * math.pi)))[None, :]
            dpan = dnode.reshape(len(s), Pa, ng_).sum(-1)
            Lpan = np.zeros((len(s), Pa, Pb))
            idx = np.arange(Pa)
            Lpan[:, idx, idx] = dpan
        # region sums: S11[a,b] = sum_{i>=a, j>=b}
        c = np.cumsum(np.cumsum(Lpan[:, ::-1, ::-1], axis=1), axis=2)[:, ::-1, ::-1]
        S11 = np.zeros((len(s), Pa + 1, Pb + 1)); S11[:, :Pa, :Pb] = c
        Sa = np.zeros((len(s), Pa + 1)); Sa[:, :Pa] = np.cumsum(Lpan.sum(2)[:, ::-1], axis=1)[:, ::-1]
        Sb = np.zeros((len(s), Pb + 1)); Sb[:, :Pb] = np.cumsum(Lpan.sum(1)[:, ::-1], axis=1)[:, ::-1]
        tot = Lpan.sum(axis=(1, 2))[:, None, None]
        L11 = S11
        L10 = Sa[:, :, None] - S11
        L01 = Sb[:, None, :] - S11
        L00 = tot - Sa[:, :, None] - Sb[:, None, :] + S11
        L10 = np.maximum(L10, 0); L01 = np.maximum(L01, 0); L00 = np.maximum(L00, 0)
        Pc = 0.0
        for (n00, n10, n01, n11, coef) in terms:
            Pc = Pc + coef * L00 ** n00 * L10 ** n10 * L01 ** n01 * L11 ** n11
        ker = pa_edge[i][None, :, None] * pb_edge[:, None, :] * hfac[None, :, :] * Pc                  # (S,Pa+1,Pb+1)
        total += float(np.sum(ker * (t[:, None, None] * t[i]))) * ds * ds
    return N * total


def C_mc(N, ka, kb, sa, sb, rho, nd=2_000_000, seed=1, tau=None):
    acc = Acc()
    rng = np.random.default_rng(seed)
    done = 0
    chunk = max(1000, min(200_000, 8_000_000 // N))
    while done < nd:
        m = min(chunk, nd - done)
        g1 = rng.standard_normal((m, N)); g2 = rng.standard_normal((m, N))
        za = sa * g1
        zb = sb * (rho * g1 + math.sqrt(max(0, 1 - rho ** 2)) * g2)
        pa, pb = softmax(za), softmax(zb)
        ma, mb = topk_mask(za, ka), topk_mask(zb, kb)
        both = ma & mb
        d = {'C': np.sum(np.where(both, pa * pb, 0.0), 1),
             'Q1a': np.sum(np.where(ma, pa, 0.0), 1), 'Q1b': np.sum(np.where(mb, pb, 0.0), 1),
             'Q2a': np.sum(np.where(ma, pa ** 2, 0.0), 1), 'Q2b': np.sum(np.where(mb, pb ** 2, 0.0), 1)}
        if tau is not None:
            h1 = rng.standard_normal((m, N)); h2 = rng.standard_normal((m, N))
            Ya, Yb = h1, tau * h1 + math.sqrt(1 - tau ** 2) * h2
            ya = np.sum(np.where(ma, pa, 0) * Ya, 1); yb = np.sum(np.where(mb, pb, 0) * Yb, 1)
            d.update({'yab': ya * yb, 'ya2': ya ** 2, 'yb2': yb ** 2})
        acc.add(d)
        done += m
    return acc


if __name__ == '__main__':
    t0 = time.time()
    CASES = [(8, 2, 2, 1.0, 1.0), (16, 4, 4, 0.5, 0.5), (8, 2, 3, 1.0, 1.0), (8, 3, 2, 1.0, 1.0)]
    RHOS = [0.0, 0.5, 0.9, 1.0]
    EQ_cache = {}
    for (N, ka, kb, sa, sb) in CASES:
        for rho in RHOS:
            if rho == 1.0 and (sa != sb):
                continue
            if ka != kb and rho not in (0.5, 1.0):
                continue
            t1 = time.time()
            f = C_formula(N, ka, kb, sa, sb, rho)
            acc = C_mc(N, ka, kb, sa, sb, rho, seed=int(1000 * rho) + N + ka)
            m_, se = acc.get('C')
            ctrl = []
            q1a, q1b = acc.get('Q1a')[0], acc.get('Q1b')[0]
            if rho > 0:
                ctrl.append(('independent product E Q1a E Q1b / N', q1a * q1b / N))
            if rho == 0:
                ctrl.append(('E Q2 (identical-logit value)', M([2], [], N, min(ka, kb), sa)))
            ctrl = [c for c in ctrl if c[1] is not None]
            if rho == 0 and abs(q1a * q1b / N - m_) < 1e-9:
                pass
            check(f"6.12 C_ab (N={N},ka={ka},kb={kb},sa={sa},sb={sb},rho={rho}) [{time.time() - t1:.0f}s]", f, m_, se, controls=ctrl)
            if rho == 0.0:
                check(f"   rho=0 special case C = EQ1a EQ1b/N", q1a * q1b / N, m_, se)
            if rho == 1.0:
                # identical logits: C = E Q2 at k=min(ka,kb)
                kk = min(ka, kb)
                EQ2 = M([2], [], N, kk, sa) if kk < N else M([2], [], N, N, sa)
                check(f"   rho=1 identical logits C = E Q2 (k=min={kk}) via (6.3)", EQ2, m_, se)
                print(f"   (6.12) value {f:.8f} vs M((2)) value {EQ2:.8f}: rel diff {abs(f - EQ2) / EQ2:.2e}")
    # refinement of one (hardest) case
    f1 = C_formula(8, 2, 2, 1.0, 1.0, 0.5)
    f2 = C_formula(8, 2, 2, 1.0, 1.0, 0.5, ds=0.35, dmax=0.2, ng=6)
    print(f"refinement (8,2,2,1,1,rho=0.5): {f1:.9f} vs finer {f2:.9f} rel diff {abs(f1 - f2) / f1:.1e}")
    # (6.11): corr formula with correlated experts
    N, ka, kb, sg, rho, tau = 8, 2, 2, 1.0, 0.5, 0.6
    acc = C_mc(N, ka, kb, sg, sg, rho, tau=tau, seed=9)
    Cf = C_formula(N, ka, kb, sg, sg, rho)
    EQ2 = M([2], [], N, ka, sg)
    m_, se = acc.get('yab')
    check("6.11 E[y_a y_b] = tau C_ab (c=1)", tau * Cf, m_, se, controls=[('tau * E Q2 (wrong C)', tau * EQ2)])
    corr_mc = m_ / math.sqrt(acc.get('ya2')[0] * acc.get('yb2')[0])
    corr_f = tau / 1.0 * Cf / math.sqrt(EQ2 * EQ2)
    print(f"6.11 Corr formula {corr_f:.6f} vs MC {corr_mc:.6f} (rel {abs(corr_f - corr_mc) / corr_mc:.2e})")
    print(f"elapsed {time.time() - t0:.0f}s")
    print(f"FAILS: {rc.FAILS}")
