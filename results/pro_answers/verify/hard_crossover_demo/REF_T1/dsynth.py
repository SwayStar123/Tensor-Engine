"""Referee: brute-force E[R]/P, R = sum c D^2 / sum D^2, multinomial counts, Gaussian D (no quadrature, no Poissonisation).
Laws per row: D_v = c_v (m_i + t_v) + sqrt(c_v sig2) z_v,
  'glob'  : m_i ~ N(0, mu2) per row (coherent across tokens), t_v ~ N(0, tau2) per token
  'fixed' : m_i = sqrt(mu2) deterministic, t_v ~ N(0, tau2)
  'tok'   : m_i = 0, t_v ~ N(0, mu2 + tau2)   (the author's treatment)
Also roe = (r M3 + M2)/(P(P + r M2)) style closed form computed from exact multinomial moments."""
import sys, math, json
import numpy as np

PU = np.load('<scratch>/work/DATA/unigram.npy')
V = 50304


def zipf(s):
    w = np.arange(1, V + 1, dtype=np.float64) ** -s
    return w / w.sum()


def roe(p, P, mu2, tau2, sig2):
    e1 = P * p
    e2 = e1 + P * (P - 1) * p ** 2
    e3 = e1 + 3 * P * (P - 1) * p ** 2 + P * (P - 1) * (P - 2) * p ** 3
    a = mu2 + tau2
    return float((e3 * a + e2 * sig2).sum() / (e2 * a + e1 * sig2).sum()) / P


def mc(p, P, mu2, tau2, sig2, law, draws, inner, seed):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(draws):
        c = rng.multinomial(P, p).astype(np.float64)
        k = c > 0
        c = c[k]
        for _ in range(inner):
            z = rng.standard_normal(c.size) * np.sqrt(c * sig2)
            if law == 'glob':
                m = rng.standard_normal() * math.sqrt(mu2) + rng.standard_normal(c.size) * math.sqrt(tau2)
            elif law == 'fixed':
                m = math.sqrt(mu2) + rng.standard_normal(c.size) * math.sqrt(tau2)
            else:
                m = rng.standard_normal(c.size) * math.sqrt(mu2 + tau2)
            D = c * m + z
            vals.append((c * D * D).sum() / (D * D).sum())
    v = np.array(vals).reshape(draws, inner).mean(1) / P
    return v.mean(), v.std(ddof=1) / math.sqrt(draws)


def main():
    cases = [
        ('zipf1', zipf(1.0), 4096, 0.05, 0.0, 0.95),
        ('real', PU, 4096, 0.0077116, 0.055235, 0.93705),
        ('real', PU, 262144, 0.0077116, 0.055235, 0.93705),
        ('zipf1', zipf(1.0), 262144, 0.0, 0.0, 1.0),
        ('zipf1.2', zipf(1.2), 262144, 0.0, 0.0, 1.0),
        ('real', PU, 262144, 0.0, 0.0, 1.0),
    ]
    which = sys.argv[1:] and [int(a) for a in sys.argv[1:]] or range(len(cases))
    res = []
    for i in which:
        name, p, P, mu2, tau2, sig2 = cases[i]
        laws = ('tok',) if mu2 == 0 else ('glob', 'fixed', 'tok')
        draws, inner = (400, 8) if P <= 8192 else (300, 8)
        r0 = roe(p, P, mu2, tau2, sig2)
        for law in laws:
            m, se = mc(p, P, mu2, tau2, sig2, law, draws, inner, 7 + i)
            print(f"{name} P={P} mu2={mu2} tau2={tau2} law={law:5s}  MC P_eff {1/m:8.2f} [{1/(m+2*se):7.2f},{1/(m-2*se):7.2f}] (2SE)"
                  f"   roe {1/r0:8.2f}   exact/roe {r0/m:.3f}", flush=True)
            res.append(dict(case=name, P=P, mu2=mu2, tau2=tau2, law=law, p_eff=1 / m, se_inv=se, roe=1 / r0))
    json.dump(res, open('dsynth_' + '_'.join(map(str, which)) + '.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
