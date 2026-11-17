"""P119 §6.4: antithetic randomised multilevel (Rhee-Glynn) estimator through a nested expectation program.
Toy: x_{j+1} = E tanh(c_j x_j + s_j Z + b_j), J = 3 nodes, final g = sin. Checks the L4 rate (6.11), the antithetic
L2 rate (6.12)-(6.13) per level, unbiasedness, E Z^2 and expected cost (6.14); controls: independent (non-antithetic)
coarse paths, and a fixed-depth plug-in (biased)."""
import math
import numpy as np
from common import check, summary

rng = np.random.default_rng(11904)
c = np.array([1.5, 2.0, 1.8])
s = np.array([1.0, 0.7, 1.2])
b = np.array([0.3, -0.2, 0.5])
x0, J = 0.4, 3
gx, gw = np.polynomial.hermite_e.hermegauss(80)
gw = gw / gw.sum()


def exact():
    x = x0
    out = [x]
    for j in range(J):
        x = np.sum(gw * np.tanh(c[j] * x + s[j] * gx + b[j]))
        out.append(x)
    return out


XS = exact()
g = np.sin
target = g(XS[-1])
M0, M1, M2 = 1.0, c.max(), c.max() ** 2 * 4 / (3 * math.sqrt(3))      # sup|tanh|, sup|tanh'|, sup|tanh''|
g1, g2 = 1.0, 1.0


def path(Z):
    """Z: (reps, J, n) node samples -> states (reps, J+1)."""
    x = np.full(Z.shape[0], x0)
    st = [x]
    for j in range(J):
        x = np.tanh(c[j] * x[:, None] + s[j] * Z[:, j] + b[j]).mean(1)
        st.append(x)
    return np.stack(st, 1)


def level(k, reps, antithetic=True):
    """Delta_k samples and the per-node fine-minus-average-coarse states."""
    n = 2 ** k
    Z = rng.standard_normal((reps, J, n))
    fine = path(Z)
    if k == 0:
        return g(fine[:, -1]), None, fine
    if antithetic:
        ca, cb = path(Z[:, :, : n // 2]), path(Z[:, :, n // 2:])
    else:
        ca, cb = path(rng.standard_normal((reps, J, n // 2))), path(rng.standard_normal((reps, J, n // 2)))
    return g(fine[:, -1]) - 0.5 * (g(ca[:, -1]) + g(cb[:, -1])), fine - 0.5 * (ca + cb), fine


# answer's recursion (6.11)-(6.12) and the fixed recursion with the omitted (M2/2)||x_F - m||^2 term
a_, b_, bfix = [0.0], [0.0], [0.0]
for j in range(J):
    a_.append(M1 * a_[j] + 2 * 3 ** 0.25 * M0)
    b_.append(M1 * b_[j] + M1 * a_[j] / math.sqrt(2) + M2 * a_[j] ** 2 / 2)
    bfix.append((M1 + (M2 * M0 if j > 0 else 0)) * bfix[j] + M1 * a_[j] / math.sqrt(2) + M2 * a_[j] ** 2 / 2)
print(f"  a_j = {np.round(a_, 2)}, b_j (answer) = {np.round(b_, 2)}, b_j (fixed) = {np.round(bfix, 2)}")

worst_a = worst_b = 0
EDk = {}
for k in range(0, 12):
    reps = 40000 if k < 9 else 8000
    d, diff, fine = level(k, reps)
    EDk[k] = np.mean(d ** 2)
    n = 2 ** k
    l4 = np.mean(np.abs(fine - np.array(XS)) ** 4, 0) ** 0.25 * math.sqrt(n)
    worst_a = max(worst_a, np.max(l4[1:] / np.array(a_[1:])))
    if diff is not None:
        l2 = np.sqrt(np.mean(diff ** 2, 0)) * (n // 2)          # coarse path uses n/2 samples
        bb = np.array(b_[1:])
        worst_b = max(worst_b, np.max(np.where(bb > 0, l2[1:] / np.where(bb > 0, bb, 1), np.where(l2[1:] > 1e-12, np.inf, 0))))
    print(f"  k={k:2d}: E Delta_k^2 = {EDk[k]:.3e}, 4^k E Delta_k^2 = {EDk[k] * 4 ** k:.4f}"
          + ("" if diff is None else f", n||x_F - m||_2 per node = {np.round(l2[1:], 4)}"))
check("(6.11) L4 rate ||x^(n)-x||_4 <= a_j n^-1/2", worst_a <= 1, f"max ratio {worst_a:.3f}")
check("(6.12) antithetic L2 rate <= b_j/n", worst_b <= 1, f"max ratio {worst_b:.4f} (node 1 is an exact mean: b_1 = 0 and diff = 0)")
rate = [EDk[k] * 4 ** k for k in range(4, 12)]
check("(6.13) E Delta_k^2 = O(4^-k)", max(rate) / min(rate) < 2.5, f"4^k E Delta_k^2 over k=4..11: {min(rate):.3f}..{max(rate):.3f}")
CD = max(EDk[0], 4 * (g1 * b_[J] + g2 * a_[J] ** 2 / 2) ** 2)
check("(6.13) C_Delta bounds every level", all(EDk[k] * 4 ** k <= CD for k in EDk), f"C_Delta = {CD:.0f}")
# control: independent coarse paths decay only like 2^-k
dind = [np.mean(level(k, 20000, antithetic=False)[0] ** 2) * 2 ** k for k in (6, 8, 10)]
check("control: independent coarse paths give E Delta^2 ~ 2^-k (not 4^-k)", min(dind) > 0.5 * max(dind) and
      dind[-1] * 2 ** 10 > 20 * EDk[10] * 4 ** 10 / 4 ** 0, f"2^k E Delta^2 = {np.round(dind, 4)}")

# randomised level, s = 3/2
sexp = 1.5
NR = 400_000
pk = lambda k: (1 - 2 ** -sexp) * 2 ** (-sexp * k)
ks = np.minimum(rng.geometric(1 - 2 ** -sexp, NR) - 1, 30)
Zs = np.zeros(NR)
cost = np.zeros(NR)
for k in np.unique(ks):
    idx = np.where(ks == k)[0]
    d, _, _ = level(int(k), len(idx))
    Zs[idx] = d / pk(k)
    cost[idx] = 2 ** k * (1 if k == 0 else 2)                  # fine plus two coarse halves
zsc = (Zs.mean() - target) / (Zs.std() / math.sqrt(NR))
check("(6.14) E Z = g(x_J) (unbiased)", abs(zsc) < 4, f"mean {Zs.mean():.5f} ± {Zs.std() / math.sqrt(NR):.5f}, "
      f"target {target:.5f}, z={zsc:+.2f}")
EZ2 = np.mean(Zs ** 2)
bound2 = CD / ((1 - 2 ** -sexp) * (1 - 2 ** (sexp - 2)))
pred2 = sum(EDk[min(k, 11)] * (4 ** min(k, 11) / 4 ** k) / pk(k) for k in range(40))
check("(6.14) E Z^2 <= C_Delta/((1-2^-s)(1-2^{s-2}))", EZ2 <= bound2, f"E Z^2 = {EZ2:.3f} (from levels {pred2:.3f}), bound {bound2:.0f}")
ccost = 2.0                                                     # level k costs <= 2 * 2^k path evaluations
cb = ccost * (1 - 2 ** -sexp) / (1 - 2 ** (1 - sexp))
check("(6.14) E cost <= C_cost (1-2^-s)/(1-2^{1-s})", cost.mean() <= cb, f"{cost.mean():.3f} <= {cb:.3f} (factor 2.20711)")
check("constants at s=3/2", abs((1 - 2 ** -1.5) / (1 - 2 ** -0.5) - 2.20711) < 1e-5 and
      abs(1 / ((1 - 2 ** -1.5) * (1 - 2 ** -0.5)) - 5.28151) < 1e-5, "2.20711, 5.28151")
# control: a fixed-V plug-in is biased
plug = np.mean(g(path(rng.standard_normal((200000, J, 8)))[:, -1]))
check("control: fixed V=8 plug-in is biased", abs(plug - target) > 4 * 0.002, f"bias {plug - target:+.5f}")
summary()
