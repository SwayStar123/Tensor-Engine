"""Forward-probe check of the answer's tangent recursions: residual MLP (9.2)-(9.4) for a selected U or D, and
SwiGLU (11.6)-(11.8) for a selected gate, value or down matrix. Exact first-order forward mode with an N(0,1/n) probe
on the selected matrix; (1/n)<xdot(x), xdot(z)> at the last stream must converge to the recursion's V^D (no final
norm, as in the answer). A wrong injection or propagation factor shows as a ratio away from 1."""
import numpy as np
from resmlp import Setup

silu = lambda u: u / (1 + np.exp(-u))
dsilu = lambda u: (lambda l: l + u * l * (1 - l))(1 / (1 + np.exp(-u)))
st = Setup(act="tanh")
X = st.X[:, :3]
sig, al, eps, Dn = 1.3, 0.7, st.eps, 3


def gauss(C, f, g):
    return st._gauss2(C, f, g)


def limit(kind, sel, j_sel, wrong=False):
    s2, a2 = sig ** 2, al ** 2
    Q = s2 * X.T @ X / X.shape[0]
    V = None
    for j in range(Dn):
        s = np.sqrt(np.diag(Q) + eps)
        ss = np.outer(s, s)
        N = Q / ss
        if kind == "mlp":
            A, Ad = gauss(s2 * N, np.tanh, np.tanh), gauss(s2 * N, st.dphi, st.dphi)
            if j == j_sel:
                V = a2 * s2 * Ad * N if sel == "U" else a2 * A
            elif j > j_sel:
                V = V * (1 + a2 * s2 * (1 if wrong else s2) * Ad / ss)
            Q = Q + a2 * s2 * A
        else:
            A, Ad = gauss(s2 * N, silu, silu), gauss(s2 * N, dsilu, dsilu)
            if j == j_sel:
                V = {"gate": a2 * s2 ** 2 * N ** 2 * Ad, "value": a2 * s2 * N * A, "down": a2 * s2 * N * A}[sel]
            elif j > j_sel:
                V = V * (1 + a2 * s2 ** 2 * ((0 if wrong else A) + s2 * N * Ad) / ss)
            Q = Q + a2 * s2 ** 2 * N * A
    return V


def executed(kind, sel, j_sel, n, S, rng):
    g = rng.standard_normal
    z = (g((S, n, X.shape[0])) * sig / np.sqrt(X.shape[0])) @ X
    zd = np.zeros_like(z)
    for j in range(Dn):
        mu = (z * z).mean(1, keepdims=True)
        s = np.sqrt(mu + eps)
        y = z / s
        yd = zd / s - z * (z * zd).mean(1, keepdims=True) / s ** 3
        mats = [g((S, n, n)) * sig / np.sqrt(n) for _ in range(3)]
        P = g((S, n, n)) / np.sqrt(n)
        if kind == "mlp":
            U, D = mats[0], mats[1]
            h = U @ y
            hd = U @ yd + (P @ y if (j == j_sel and sel == "U") else 0)
            a, ad = np.tanh(h), st.dphi(h) * hd
            zd = zd + al * (D @ ad + (P @ a if (j == j_sel and sel == "D") else 0))
            z = z + al * D @ a
        else:
            U, Vm, D = mats
            u, v = U @ y, Vm @ y
            ud = U @ yd + (P @ y if (j == j_sel and sel == "gate") else 0)
            vd = Vm @ yd + (P @ y if (j == j_sel and sel == "value") else 0)
            a = silu(u) * v
            ad = dsilu(u) * v * ud + silu(u) * vd
            zd = zd + al * (D @ ad + (P @ a if (j == j_sel and sel == "down") else 0))
            z = z + al * D @ a
    return np.einsum("sia,sib->sab", zd, zd) / n


rng = np.random.default_rng(7)
fails = 0
for kind, sels in (("mlp", ("U", "D")), ("swiglu", ("gate", "value", "down"))):
    for sel in sels:
        V, Vw = limit(kind, sel, 0), limit(kind, sel, 0, wrong=True)
        line, zmax, zwrong = [], 0, 0
        for n, S in ((64, 4000), (256, 600), (1024, 40)):
            G = executed(kind, sel, 0, n, S, rng)
            m, se = G.mean(0), G.std(0) / np.sqrt(S)
            z, zw = np.abs(m - V) / se, np.abs(m - Vw) / se
            if n >= 256:                                  # n = 64 carries the O(1/n) finite-width bias
                zmax = max(zmax, z.max())
            zwrong = max(zwrong, zw.max())
            line.append(f"n={n}: rel={np.abs(m - V).max() / np.abs(V).max():.4f} z={z.max():.1f} (wrong-formula z={zw.max():.0f})")
        ok = zmax < 4.5 and zwrong > 10
        fails += not ok
        print(kind, sel, "V^D[0,0]", round(V[0, 0], 5), "|", "; ".join(line), "PASS" if ok else "FAIL", flush=True)
print("FAILS", fails)
