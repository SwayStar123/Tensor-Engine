"""A-priori (Theorem-1 style) error radius of the hybrid recursion, B = 1 x 32 (check_proxy ids).
Per mixer layer: two-sided Maurer-Pontil on bounded summands (delta: psi = o^_s.o^_t/64 in [-1, 1]; attention:
(1/4) sum_h (A_h C A_h^T)_st in [-1, 1]), union over entries x layers at total delta; tube from the input box e on C
by Cauchy-Schwarz + Gaussian chi^2: |E_C' f - E_C f| <= sqrt(E f^2) theta, theta^2 = exp(m a^2 / (2 (1 - a^2))) - 1,
a = |e|_F / lambda_min(C^) (m Gaussian rows with covariance prop. to C: delta 194 (GDN) / 193 (KDA), attention 320),
bounded crudely by sqrt(E f^2) <= 1; gate Lipschitz; normaliser box; SwiGLU Lipschitz.
Variance: "projected" plugs the sample variance at `heads` into the radius at every N (a projection, not a bound);
"bound" uses the a-priori bound sample variance <= N/(N - 1) rng^2/4 of summands of range rng (rigorous at every N).
    python radius.py gdn|kda heads projected|bound"""
import math, sys
import torch
sys.path.insert(0, ".")
import hybrid_ld as H
torch.set_num_threads(2)
variant, heads, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
gen = torch.Generator().manual_seed(7)
ids = torch.randint(0, 50304, (1, 32), generator=gen)
ids[0, 17] = ids[0, 9]
rec = []
H.proxy_gram(variant, ids, heads, heads, gen, rec)
lw = H.law(variant)
T = 32
M = T * (T + 1) // 2


def mp(var, rng, n, delta):
    """two-sided Maurer-Pontil radius for the mean of n summands of range rng, sample variance var (per entry)."""
    if mode == "bound":
        var = torch.full_like(var, n / (n - 1) * rng * rng / 4)
    l = math.log(4 / delta)
    return (2 * var * l / n).sqrt() + 7 * rng * l / (3 * (n - 1))


def norm_box(k, E):
    """max |N(K') - N(K)| over K' in [K - E, K + E] (corners; K_aa - E_aa kept > 0)."""
    d = k.diagonal()
    e = E.diagonal()
    lo, hi = (d - e).clamp_min(1e-12), d + e
    c = H.normalise(k)
    cands = []
    for kk in (k - E, k + E):
        for da in (lo, hi):
            for db in (lo, hi):
                cands.append((kk / (da[:, None] * db[None]).sqrt()).clamp(-1, 1))
    return torch.stack([(x - c).abs() for x in cands]).amax(0)


print(f"{variant}: mixer inputs C_l, lambda_min:", [f"{torch.linalg.eigvalsh(r[1]).min():.2e}" for r in rec if r[0].endswith('mixer')])
for N in (1e4, 1e6, 1e8, 1e10, 1e12):
    delta = 0.05 / (4 * M)       # per entry, union over 4 mixer layers x M entries
    k = H.initial_gram(ids, lw["tok"])
    E = torch.zeros(T, T, dtype=torch.float64)
    out = []
    ok = True
    for i, blk in enumerate(lw["blocks"]):
        kern = H.Kernels(blk["w1"], blk.get("g_proj"))
        name, c, add, stats = rec[2 * i]
        e = norm_box(k, E) if i else torch.zeros_like(E)
        lam = torch.linalg.eigvalsh(c).min().item()
        a = e.norm().item() / lam if lam > 0 else math.inf
        if i and a >= 1:
            ok = False
            out.append(f"L{i}: alpha={a:.2g} >= 1 (no tube)")
            break
        if blk["mixer"] == "attention":
            m, scale = 320, blk["wo"] * blk["wv"]
            var = (stats["se"] / scale) ** 2 * (heads - 1)
            theta = math.sqrt(math.expm1(m * a * a / (2 * (1 - a * a)))) if i else 0.0
            inc = scale * (mp(var, 2.0, N, delta) + theta + e.abs().max())   # explicit-C term: |A dC A^T| <= max|dC|
        else:
            m = 194 if blk["mixer"] == "gdn" else 193
            gate = stats["gate"]
            var = stats["omega_se"] ** 2 * (heads - 1)
            theta = math.sqrt(math.expm1(m * a * a / (2 * (1 - a * a)))) if i else 0.0
            lg = sum(j * b for j, b in enumerate(kern.gate[0].tolist()))     # max |kappa_gate'| on [-1, 1]
            inc = blk["wo"] * (gate * (mp(var, 2.0, N, delta) + theta) + lg * e)
        E = E + inc
        k = k + add
        name, c2, add2, _ = rec[2 * i + 1]
        e2 = norm_box(k, E)
        coef = kern.silu[0]
        gam = blk["w2"] * blk["w3"] * sum((j + 1) * b for j, b in enumerate(coef.tolist()))   # max |d (c kappa_silu(c))/dc|
        E = E + gam * e2
        k = k + add2
        out.append(f"L{i}: alpha={a:.2g} theta={theta:.2g} max E={E.max():.2g}")
    fin = norm_box(k, E).max().item() if ok else math.inf
    print(f"N={N:.0e}: " + "; ".join(out) + f" -> final radius (max entry of N(K_8)) {fin:.3g}")
