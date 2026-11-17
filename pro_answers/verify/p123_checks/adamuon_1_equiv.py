"""(7.2) flat Gaussian equivalence: moments and quantiles of squared singular values of Sign(G)/sqrt(n) vs surrogates."""
from adamuon_common import *
rng = np.random.default_rng(1)
QS = [0.05, 0.25, 0.5, 0.75, 0.9, 0.99]


def spec(X, n):
    H = X / np.sqrt(n)
    return np.linalg.eigvalsh(H @ H.T)


def run(m, n, K, reps):
    out = {k: [] for k in ('sign', 'sur', 'lin', 'a1')}
    ev = {k: [] for k in out}
    for _ in range(reps):
        G = sample_G(rng, m, n, K)
        E = rng.standard_normal((m, n))
        Gs = G / np.sqrt(K)
        for k, X in (('sign', np.sign(G)), ('sur', ALPHA * Gs + BETA * E), ('lin', ALPHA * Gs), ('a1', Gs + BETA * E)):
            e = spec(X, n)
            ev[k].append(e)
            out[k].append([np.mean(e ** j) for j in (1, 2, 3, 4)])
    return {k: np.array(v) for k, v in out.items()}, {k: np.concatenate(v) for k, v in ev.items()}


res = {}
for (m, n, K, reps) in [(200, 200, 200, 60), (800, 800, 800, 8), (400, 800, 200, 16)]:
    mo, ev = run(m, n, K, reps)
    res[(m, n, K)] = (mo, ev)
    print(f'--- (m,n,K)=({m},{n},{K}) reps={reps}; moments (1/m)E tr(HH^T)^j, j=1..4')
    for k in ('sign', 'sur', 'lin', 'a1'):
        mu = mo[k].mean(0)
        print(f'  {k:5s}', ' '.join(f'{x:10.4f}' for x in mu))
    for k in ('sur', 'lin', 'a1'):
        d, se = [], []
        for j in range(4):
            a, sa = mean_se(mo['sign'][:, j])
            b, sb = mean_se(mo[k][:, j])
            d.append((b - a) / a)
            se.append(np.hypot(sa, sb) / a)
        print(f'  rel diff {k:5s} vs sign:', ' '.join(f'{x:+.4f}(se {s:.4f})' for x, s in zip(d, se)))
    qs = {k: np.quantile(v, QS) for k, v in ev.items()}
    print('  quantiles', QS)
    for k in ('sign', 'sur', 'lin', 'a1'):
        print(f'  {k:5s}', ' '.join(f'{x:10.4f}' for x in qs[k]))

# shrink with size: max rel moment discrepancy surrogate vs sign, square case
def maxrel(key, k):
    mo = res[key][0]
    return max(abs(mo[k][:, j].mean() / mo['sign'][:, j].mean() - 1) for j in range(4))


for k in ('sur',):
    r200, r800 = maxrel((200, 200, 200), k), maxrel((800, 800, 800), k)
    report('(7.2) max_j rel moment discrepancy of surrogate shrinks 200->800', r800 < r200, f'{r200:.4f} -> {r800:.4f}')
    report('(7.2) discrepancy at 800 below 3%', r800 < 0.03, f'{r800:.4f}')
for key in res:
    mo = res[key][0]
    rs, rl, ra = (max(abs(mo[k][:, j].mean() / mo['sign'][:, j].mean() - 1) for j in range(4)) for k in ('sur', 'lin', 'a1'))
    report(f'control fires {key}: pure-linear (no beta) off by > 5x surrogate', rl > 5 * rs, f'sur {rs:.4f} lin {rl:.4f}')
    report(f'control fires {key}: alpha=1 variant off by > 5x surrogate', ra > 5 * rs, f'sur {rs:.4f} a1 {ra:.4f}')
    q = {k: np.quantile(res[key][1][k], QS) for k in ('sign', 'sur')}
    print(f'  {key} max rel quantile diff sur vs sign: {np.max(np.abs(q["sur"] / q["sign"] - 1)):.4f}')
finish()
