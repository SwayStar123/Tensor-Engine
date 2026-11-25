# Item 5(d): typical sizes of Z2^Q / rho^2 at D = 64, two rows of r = 8, 4 heads, smooth correlation with
# lambda_min ~ 0.3, e = rho constant off the diagonal.  With e = rho (1 - I): Z2^Q = rho^2 (a(X) + rho b(X)) exactly,
# a = degree-2 part, b = widening part; both are sampled.  h^Q is sampled at Delta = e (all signs +) for comparison.
import os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qcalc
torch.set_num_threads(1)
DT = torch.float64
r, D, H = 8, 64, 4
T = 2 * r
N = int(sys.argv[1]) if len(sys.argv) > 1 else 400
i = torch.arange(T, dtype=DT)
C = 0.7 * torch.exp(-(i[:, None] - i[None, :]).abs() / 6.0) + 0.3 * torch.eye(T, dtype=DT)
print("C = 0.7 exp(-|a-b|/6) + 0.3 I, T = 16 (rows 0..7 and 8..15); lambda_min", torch.linalg.eigvalsh(C).min().item(),
      " min offdiag", (C + 2 * torch.eye(T)).min().item())
L = torch.linalg.cholesky(C)
gen = torch.Generator().manual_seed(2026)
ones = 1 - torch.eye(T, dtype=DT)
off = ~torch.eye(T, dtype=torch.bool)
names = ["QQ", "QK", "Qd"]
acc = {}


def add(name, x):
    s = acc.setdefault(name, [torch.zeros_like(x), torch.zeros_like(x), torch.zeros_like(x)])
    s[0] += x
    s[1] += x**2
    s[2] = torch.maximum(s[2], x.abs())


t0 = time.time()
nG = 0
for n in range(N):
    q = L @ torch.randn(H, T, D, generator=gen, dtype=DT)
    k = L @ torch.randn(T, D, generator=gen, dtype=DT)
    nG += bool(((q * q).sum(-1) >= D / 4).all() and ((k * k).sum(-1) >= D / 4).all())
    for tight in (False, True):
        z1 = qcalc.Z2_Q_terms(q, k, C, 1.0 * ones, r, tight).mean(1)         # a + b
        z0 = qcalc.Z2_Q_terms(q, k, C, 1e-3 * ones, r, tight).mean(1) * 1e6   # a + 1e-3 b
        b = (z1 - z0) / (1 - 1e-3)
        a = z1 - b
        tag = "tight" if tight else "fast "
        for j in range(3):
            add(f"Z2 {tag} a {names[j]}", a[j])
            add(f"Z2 {tag} b {names[j]}", b[j])
        add(f"Z2 {tag} a total", a.sum(0))
        add(f"Z2 {tag} b total", b.sum(0))
        for rho in (0.01, 0.05):
            add(f"Z2 {tag} /rho^2 at rho={rho}", a.sum(0) + rho * b.sum(0))
    ht = qcalc.h_Q_terms(q, k, C, ones, r).mean(1)
    for j in range(3):
        add(f"h^Q(Delta=1) {names[j]}", ht[j])
        add(f"|h^Q(Delta=1)| {names[j]}", ht[j].abs())
    add("h^Q(Delta=1) total", ht.sum(0))
    add("|h^Q(Delta=1)| total", ht.sum(0).abs())
    nb = qcalc.norm_bound_terms(q, k, 1e-3 * ones, r).mean(1).sum(0) * 1e6
    add("norm-only bound /rho^2 (rho->0)", nb)
print(f"N = {N} samples, {nG} in G, {time.time() - t0:.0f}s.  Columns: over the off-diagonal entries (u != v) of the 16 x 16 array:")
print(f"{'quantity':36s} {'mean_uv E':>11s} {'max_uv E':>11s} {'max_uv sqrt(E x^2)':>19s} {'max_uv max_n |x|':>17s} {'max_uv s.e.(E)':>15s}")
for name, (s1, s2, mx) in acc.items():
    m = s1 / N
    rms = (s2 / N).sqrt()
    se = ((s2 / N - m**2).clamp_min(0) / N).sqrt()
    am = m.abs()
    print(f"{name:36s} {m[off].mean().item():11.4f} {am[off].max().item():11.4f} {rms[off].max().item():19.4f} "
          f"{mx[off].max().item():17.4f} {se[off].max().item():15.4f}")
c2 = qcalc.c2Q(D)
print("pathwise constants on G: Z2^Q <= rho^2 (%.2f + %.2f rho)" % c2)
