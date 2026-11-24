"""Numerical checks / evaluations for S/out/abstract.md (h = 1/V = 1 units unless stated). No constant of a
certificate is taken from here: every number is an evaluation of a proved formula or an LP check of one."""
import math
import numpy as np
from scipy.optimize import linprog, brentq, minimize

E = math.tanh(math.log(2) / 16)       # per-mean relative budget, quarter octave on a 4-mean ratio
V = 64
print(f"budget e = {E:.6f}")


# ---- A: identified set by LP: max/min F(0) s.t. F(t_i) = y_i, |F^(j)| <= 1 on [0, tmax]
def ident(nodes, j, y, n=6000, sense=+1, lo=-1.0, hi=1.0):
    tmax = max(nodes)
    edges = np.linspace(0, tmax, n + 1)
    a, b = edges[:-1], edges[1:]
    rows = []
    for ti in nodes:
        ker = (np.clip(ti - a, 0, None) ** j - np.clip(ti - b, 0, None) ** j) / math.factorial(j)
        poly = [ti ** k for k in range(j)]
        rows.append(np.concatenate([poly, ker]))
    c = np.zeros(j + n)
    c[0] = -sense
    bounds = [(None, None)] * j + [(lo, hi)] * n
    res = linprog(c, A_eq=np.array(rows), b_eq=np.array(y, float), bounds=bounds, method="highs")
    return res.x[0] if res.status == 0 else None


print("\nminimax radius r_j = sup{F(0): F(nodes)=0, |F^(j)|<=1} / h^j ; compare prod(t)/j! of the j finest nodes")
for nodes in ([.5, 1, 2], [.5, 1, 2, 4], [.25, .5, 1, 2], [.25, .5, 1, 2, 4]):
    for j in range(1, len(nodes) + 1):
        r = ident(nodes, j, [0] * len(nodes))
        fin = sorted(nodes)[:j]
        print(f"  nodes {nodes} j={j}: radius {r:.6f}   finest-j rule {np.prod(fin) / math.factorial(j):.6f}")

# closed form for j=2, 3 nodes: hi = Q1 + 1/8 + psi(delta), delta = D0/(M h^2)
def psi(d):
    if d >= -0.25:
        return 0.125
    u = math.sqrt((d + 0.75) / 2)
    return u - u * u - 0.125
print("\nj=2, nodes (1/2,1,2): LP upper end minus Q1 vs closed form 1/8 + psi(delta)")
for d in (-0.74, -0.6, -0.4, -0.25, 0.0, 0.5, 0.74):
    # data: F = quadratic with D0 = d: F = (d / 1.5) t^2 -> D0 = 1.5 * dd2 = 1.5 * (d/1.5) = d ; Q1 = 2F(.5)-F(1)
    c2 = d / 1.5
    y = [c2 * t * t for t in (.5, 1, 2)]
    q1 = 2 * y[0] - y[1]
    up = ident([.5, 1, 2], 2, y)
    dn = ident([.5, 1, 2], 2, y, sense=-1)
    print(f"  delta {d:+.2f}: LP hi-Q1 {up - q1:.5f} closed {0.125 + psi(d):.5f} | LP Q1-lo {q1 - dn:.5f} closed {0.125 + psi(-d):.5f}")

# ---- B: sharp multipliers under kappa-variation of F'' (3 widths) and of F''' (4 widths)
def sharp_ratio(num, den, grid, kappa):
    """sup and inf of int num g / int den g over 1 <= g <= kappa (num, den probability densities on grid)."""
    dx = grid[1] - grid[0]
    lr = np.where(den > 0, num / np.maximum(den, 1e-300), np.inf)
    order = np.argsort(-lr)
    cn = np.cumsum(num[order]) * dx
    cd = np.cumsum(den[order]) * dx
    up = np.max((1 + (kappa - 1) * cn) / (1 + (kappa - 1) * cd))
    dn = np.min((1 + (kappa - 1) * (1 - cn)) / (1 + (kappa - 1) * (1 - cd)))
    return dn, up

g = np.linspace(0, 2, 400001)
w2 = np.where(g < .5, 4 * g, np.where(g < 1, 4 * (1 - g), 0))                       # kernel of L - Q1, normalised
b2 = np.where(g < .5, 0, np.where(g < 1, (8 / 3) * (g - .5), (4 / 3) * (2 - g)))    # kernel of D0, normalised
print("\nB1 (3 widths, sup F''/inf F'' <= kappa): L - Q1 in (D0/3)[l,u];  T - L in (D0/3)[1-u, 1-l]")
for k in (1.1, 1.25, 1.5, 2, 3, 5, 10):
    dn, up = sharp_ratio(w2, b2, g, k)
    a = np.linspace(.5, 1, 200001)
    cf = np.max((1 + (k - 1) * (1 - 2 * (1 - a) ** 2)) / (1 + (k - 1) * (4 / 3) * (a - .5) ** 2))
    print(f"  kappa {k:5.2f}: sharp [l,u] = [{dn:.4f}, {up:.4f}] (closed-form u {cf:.4f}); crude [1/k,k] = [{1/k:.4f}, {k:.4f}]; |T-L|/|D0|: sol-tail 4(k-1)/(3(4-k)) = {4*(k-1)/(3*(4-k)) if k<4 else float("inf"):.4f}, ours sharp {max(up-1,1-dn)/3:.4f}, ours crude {(k-1)/3:.4f}")

def bspline_kernel(nodes, grid):
    """normalised Peano kernel of the divided difference on nodes (order len-1)."""
    n = len(nodes) - 1
    out = np.zeros_like(grid)
    for i, ti in enumerate(nodes):
        wgt = 1 / np.prod([ti - tj for k, tj in enumerate(nodes) if k != i])
        out += wgt * np.clip(ti - grid, 0, None) ** (n - 1)
    return out * n
for tag, nodes4, tm in (("4th = V/4", [.5, 1, 2, 4], 4), ("4th = 4V", [.25, .5, 1, 2], 2)):
    g4 = np.linspace(0, tm, 400001)
    k3 = bspline_kernel([0, .5, 1, 2], g4)         # kernel of T - L (density, mass 1) for the (V/2, V, 2V) rule
    b3 = bspline_kernel(nodes4, g4)
    assert abs(np.trapezoid(k3, g4) - 1) < 1e-6 and abs(np.trapezoid(b3, g4) - 1) < 1e-6 and k3.min() > -1e-12 and b3.min() > -1e-12
    print(f"B3 ({tag}, sup F'''/inf F''' <= kappa): (T - L)/(h^3 Delta3) in [l,u]")
    for k in (1.25, 1.5, 2, 3, 5):
        dn, up = sharp_ratio(k3, b3, g4, k)
        print(f"  kappa {k:5.2f}: sharp [{dn:.4f}, {up:.4f}]  crude [{1/k:.4f}, {k:.4f}]")

# ---- A(iv): analytic majorant, region needed for the budget
def amp(x, ratios=(2, 1, .5)):
    return np.prod([r * x / (1 - r * x) for r in ratios])
print("\nA(iv): smallest R (majorant |c_k| <= C R^-k) meeting e; x = h/R; R*V; complex widths |w| > V x")
for name, ratios in (("3 nodes V/2,V,2V", (2, 1, .5)), ("4 nodes +V/4", (4, 2, 1, .5)), ("4 nodes +4V", (2, 1, .5, .25)),
                     ("5 nodes V/4..4V", (4, 2, 1, .5, .25))):
    for Cc in (1, 2, 10, 100):
        x = brentq(lambda x: Cc * amp(x, ratios) - E, 1e-9, 1 / max(ratios) - 1e-12)
        print(f"  {name:18s} C/centre {Cc:4d}: x = {x:.4f}, R = {1/x:.3f}/V = {1/(x*V):.5f}, |w| > {x*V:.2f}; H-inf minimax version K prod(t/R): x = {(E/Cc/np.prod(ratios))**(1/len(ratios)):.4f}")
x = 24.25 / 64
print(f"  sol's inverse-Gram toy 1/(1 - 24.25 t): x = {x:.4f}, exact T - F(0) = {amp(x):.5f}")

# ---- D: budgets
print("\nD: largest constant / centre meeting e at V=64 (all budget on width)")
print(f"  M_X (remainder, 5/V^3): {E*V**3/5:.1f}")
for j, mult, tag in ((1, 1/(2*V), "M_1, node 2V"), (2, 1/(4*V**2), "M_2, nodes V,2V"), (3, 1/(6*V**3), "M_3, V/2,V,2V"),
                     (4, 1/(6*V**4), "M_4, +V/4"), (3, 1/(48*V**3), "M_3, V,2V,4V"), (4, 1/(96*V**4), "M_4, +4V"),
                     (5, 1/(120*V**5), "M_5, V/4..4V")):
    print(f"  {tag:18s}: bias <= {mult:.4e} * M  ->  M/centre <= {E/mult:.4e}")
print("  crossovers: M_3 route beats M_2 route iff M_3/M_2 < 3V/2 =", 1.5*V, "; M_2 beats M_1 iff M_2/M_1 < 2V =", 2*V,
      "; M_4(+V/4) beats M_3 iff M_4/M_3 < V =", V, "; M_4(+4V) beats M_3(V/2..2V) iff M_4/M_3 < 16V =", 16*V)

# ---- A: optimised grids under cost w^gamma (independent replicas per width, equal per-replica sd)
def weights0(ts):
    return np.array([np.prod([tj / (tj - ti) for j, tj in enumerate(ts) if j != i]) for i, ti in enumerate(ts)])
def J(ratios, gamma):
    ts = np.concatenate([[1.0], np.cumprod(ratios)])          # t_i / t_min, finest first
    k = len(ts)
    N = np.sum(np.abs(weights0(ts)) * ts ** (-gamma / 2))
    return (np.prod(ts) ** (gamma / 2) * N ** k) ** (1 / (k + gamma / 2))
print("\noptimised grids: figure of merit J = (prod(t_i/t_min)^(gamma/2) N^k)^(1/(k+gamma/2)); error* ∝ J * C^(-k/(2k+gamma))")
for k in (2, 3, 4):
    for gamma in (1.0, 1.5, 2.0):
        geo = minimize(lambda r: J([math.exp(r[0])] * (k - 1), gamma), [0.7], method="Nelder-Mead")
        free = minimize(lambda r: J(np.exp(r), gamma), [0.7] * (k - 1), method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-10, "maxiter": 5000})
        print(f"  k={k} gamma={gamma}: J(ratio 2) = {J([2.0]*(k-1), gamma):.4f}; best geometric ratio {math.exp(geo.x[0]):.3f} J = {geo.fun:.4f}; "
              f"best free ratios {np.round(np.exp(free.x), 3)} J = {free.fun:.4f}; rate exponent {k/(2*k+gamma):.4f}")

# ---- C: single-term randomised estimator: raw fourth-moment ratio for v_l = v 2^(-beta l), m4_l = kD v_l^2, p_l ∝ 2^(-r l)
print("\nC: single-term estimator E Z^4 / (E Z^2)^2 / k_Delta  (levels l >= 0, geometric law rate r), beta = 2")
for r in (1.05, 1.1, 1.2, 1.3, 1.33):
    beta = 2.0
    if r < beta and 3 * r < 2 * beta:
        val = (1 - 2 ** (r - beta)) ** 2 / ((1 - 2 ** (-r)) * (1 - 2 ** (3 * r - 2 * beta)))
        print(f"  r = {r}: {val:.3f}   (cost finite iff gamma < r; variance iff r < 2; 4th moment iff r < 4/3)")
