"""Claims (6.1), (6.2): E y^2, E y^4 (Gaussian, Rademacher, Laplace experts), E|y| (Gaussian). Formulas via (6.3)/(6.4)/(6.5) quadrature."""
import sys
sys.path.insert(0, '.')
from routing_common import *

CFG = [(8, 2, 1.0), (16, 1, 2.0), (16, 4, 0.5), (64, 2, 1.5), (5, 5, 1.0), (32, 8, 3.0)]
ND = 4_000_000
C = 1.3
LAWS = {  # name: (v, mu4, sampler(rng, shape) -> Y with variance v)
    'gauss(v=2.5)': (2.5, 3 * 2.5 ** 2, lambda rng, s: np.sqrt(2.5) * rng.standard_normal(s)),
    'rademacher(v=0.7)': (0.7, 0.7 ** 2, lambda rng, s: np.sqrt(0.7) * rng.choice([-1.0, 1.0], size=s)),
    'laplace(v=1)': (1.0, 6.0, lambda rng, s: rng.laplace(scale=math.sqrt(0.5), size=s)),
}
for (N, k, sg) in CFG:
    EQ2 = M([2], [], N, k, sg)
    EQ4 = M([4], [], N, k, sg)
    EQ22 = EQ4 + M([2, 2], [], N, k, sg)           # E Q2^2 = M(4)+M(2,2)
    Es = EsqrtQ2(N, k, sg)
    print(f"--- (N,k,sigma)=({N},{k},{sg}): EQ2={EQ2:.8f} EQ2^2={EQ22:.8f} EQ4={EQ4:.8f} E sqrtQ2={Es:.8f}")
    for name, (v, mu4, samp) in LAWS.items():
        def fn(rng, z, p, m):
            a = np.where(m, p, 0.0)
            y = C * np.sum(a * samp(rng, a.shape), axis=1)
            out = {'y2': y ** 2, 'y4': y ** 4, 'absy': np.abs(y)}
            return out
        acc = mc_run(N, k, sg, ND, fn, seed=hash((N, k, name)) % 2 ** 31)
        tag = f"({N},{k},{sg}) {name}"
        norm_q2 = 1.0 / k if k > 0 else 1  # normalised weights ~ equal -> Q2 ~ 1/k at best (control)
        m, se = acc.get('y2')
        check(f"6.1 Ey2 {tag}", C ** 2 * v * EQ2, m, se, controls=[('Q2 -> E[Q1^2]/k', C ** 2 * v * (EQ2 * 0 + 1.0 / N if k == N else 1.0 / k))] if False else [('EQ2 -> 1/k (normalised weights)' if k < N else 'EQ2 -> 1/N', C ** 2 * v / (k if k < N else N))])
        m, se = acc.get('y4')
        ctrl = [('drop (mu4-3v^2)EQ4', C ** 4 * 3 * v ** 2 * EQ22)] if abs(mu4 - 3 * v * v) > 1e-9 else [('EQ2^2 -> (EQ2)^2 (independent)', C ** 4 * 3 * v ** 2 * EQ2 ** 2)]
        check(f"6.1 Ey4 {tag}", C ** 4 * (3 * v ** 2 * EQ22 + (mu4 - 3 * v ** 2) * EQ4), m, se, controls=ctrl)
        if name.startswith('gauss'):
            m, se = acc.get('absy')
            check(f"6.2 E|y| {tag}", C * math.sqrt(2 * v / math.pi) * Es, m, se,
                  controls=[('sqrt(EQ2) (Jensen)', C * math.sqrt(2 * v / math.pi) * math.sqrt(EQ2))])
finish()
