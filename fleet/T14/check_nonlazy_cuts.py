"""F200-T14: what replaces non-laziness where the gradient path is cut. Numpy only: `python fleet/T14/check_nonlazy_cuts.py`.

L0 (the derivable case): y = f(W), one loss, dW = -eta * P(G) with <G, P(G)> > 0. To first order
<g_y, dy> = <G, dW> < 0, so |dy| >= |<G, dW>| / |g_y|. Each case below checks the replacement claim (C*) and a
negative control (N*): the naive premise checked on a witness model that agrees on every gradient and breaks it.
"""
import numpy as np

ETA = 1e-4          # first-order regime: identities hold to O(ETA)
TOL = 5e-3          # relative first-order remainder allowed at ETA
RESULTS = []


def record(name, ok, detail):
    RESULTS.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")


def dot(a, b):
    return float(np.sum(a * b))


def norm(a):
    return float(np.sqrt(np.sum(a * a)))


def close(a, b, tol=TOL):
    return abs(a - b) <= tol * max(abs(a), abs(b), 1e-300)


def pairing_bound(pairing, g):
    """L0's lower bound on |dy| from the descent pairing."""
    return abs(pairing) / norm(g)


# ----- case 0: the uncut baseline, and that descent alignment is what it uses -------------------------------------
def baseline(rng):
    n, P = 64, 32
    x, t = rng.normal(size=(P, n)), rng.normal(size=(P, n))
    W = rng.normal(size=(n, n)) / np.sqrt(n)
    g = (x @ W.T - t) / P
    G = g.T @ x
    dy = (-ETA * G @ x.T).T
    record("C0 pairing identity <g,dy> = <G,dW>", close(dot(g, dy), -ETA * dot(G, G)),
           f"{dot(g, dy):.6e} vs {-ETA * dot(G, G):.6e}")
    bound = pairing_bound(-ETA * dot(G, G), g)
    record("C0 |dy| >= pairing bound, same order", bound <= norm(dy) <= 8 * bound,
           f"|dy| / bound = {norm(dy) / bound:.3f}")
    R = rng.normal(size=G.shape)
    R *= norm(G) / norm(R)       # the same step size, no descent alignment
    weak = pairing_bound(-ETA * dot(G, R), g)
    record("N0 a non-descent step of equal size certifies nothing", weak < 0.05 * bound,
           f"random-step bound / descent bound = {weak / bound:.4f}")


# ----- case 1: top-k route ----------------------------------------------------------------------------------------
def softplus(a):
    return np.logaddexp(0.0, a)


class Route:
    """out_p = sum_{e in topk(s_p)} w_pe v_pe, w = s / sum_selected s, s = softplus(R x), v_e = W_e x; L = MSE / P.
    ``frozen``: the witness twin, whose unselected (position, member) entries read init copies of W and R."""

    def __init__(self, rng, N=8, k=2, n=24, d=12, P=64, frozen=False):
        self.k, self.P, self.frozen = k, P, frozen
        self.x, self.t = rng.normal(size=(P, n)), rng.normal(size=(P, d))
        self.W = rng.normal(size=(N, d, n)) / np.sqrt(n)
        self.R = rng.normal(size=(N, n)) / np.sqrt(n)
        self.W0, self.R0 = self.W.copy(), self.R.copy()
        self.m0 = self.select(softplus(self.x @ self.R.T))

    def select(self, s):
        m = np.zeros_like(s)
        np.put_along_axis(m, np.argsort(-s, axis=1)[:, :self.k], 1.0, axis=1)
        return m

    def forward(self, W, R, mask=None):
        s = softplus(self.x @ R.T)
        v = np.einsum("edn,pn->ped", W, self.x)
        if self.frozen:     # unselected entries read the init copies: the output never sees them
            keep = self.m0
            s = keep * s + (1 - keep) * softplus(self.x @ self.R0.T)
            v = keep[:, :, None] * v + (1 - keep[:, :, None]) * np.einsum("edn,pn->ped", self.W0, self.x)
        m = self.select(s) if mask is None else mask
        S = (m * s).sum(1, keepdims=True)
        out = np.einsum("pe,ped->pd", m * s / S, v)
        return dict(s=s, v=v, m=m, S=S, out=out, loss=0.5 * np.sum((out - self.t) ** 2) / self.P)

    def grads(self):
        f = self.forward(self.W, self.R)
        g = (f["out"] - self.t) / self.P
        w = f["m"] * f["s"] / f["S"]
        gv = w[:, :, None] * g[:, None, :]
        gs = f["m"] * np.einsum("pd,ped->pe", g, f["v"] - f["out"][:, None, :]) / f["S"]
        GW = np.einsum("ped,pn->edn", gv, self.x)
        GR = (gs / (1 + np.exp(-self.x @ self.R.T))).T @ self.x
        return f, g, gv, gs, GW, GR


def route(rng):
    seed = int(rng.integers(1 << 30))
    A, B = Route(np.random.default_rng(seed)), Route(np.random.default_rng(seed), frozen=True)
    f, g, gv, gs, GW, GR = A.grads()
    eps, E = 1e-6, np.random.default_rng(0).normal(size=A.R.shape)
    fd = (A.forward(A.W, A.R + eps * E, f["m"])["loss"] - A.forward(A.W, A.R - eps * E, f["m"])["loss"]) / (2 * eps)
    record("C1 analytic router gradient = finite difference (fixed selection)", close(fd, dot(GR, E), 1e-5),
           f"{fd:.8e} vs {dot(GR, E):.8e}")
    m = f["m"]
    record("C1 unselected entries get no gradient (values and scores)",
           norm(gv * (1 - m)[:, :, None]) == 0 and norm(gs * (1 - m)) == 0, "exact zeros off the selected support")

    after = A.forward(A.W - ETA * GW, A.R - ETA * GR, m)
    dout = after["out"] - f["out"]
    pair = -ETA * (dot(GW, GW) + dot(GR, GR))
    record("C1 fixed-selection pairing: <g,dout> = sum_e <G_We,dW_e> + <G_R,dR>", close(dot(g, dout), pair),
           f"{dot(g, dout):.6e} vs {pair:.6e}")
    dv, ds = after["v"] - f["v"], after["s"] - f["s"]
    worst = min(norm(dv[:, e] * m[:, e, None]) / pairing_bound(-ETA * dot(GW[e], GW[e]), gv[:, e])
                for e in range(A.W.shape[0]) if m[:, e].any())
    record("C1 each selected member's own pairing bounds its change on its selecting positions", worst >= 1 - TOL,
           f"min_e |dv_e|_sel / bound_e = {worst:.3f}")
    record("C1 router scores: the pairing bounds the change on the selected support",
           norm(ds * m) >= (1 - TOL) * pairing_bound(-ETA * dot(GR, GR), gs),
           f"|ds|_sel / bound = {norm(ds * m) / pairing_bound(-ETA * dot(GR, GR), gs):.3f}")

    fB, gB, gvB, gsB, GWB, GRB = B.grads()
    same = (f["loss"] == fB["loss"] and np.array_equal(GW, GWB) and np.array_equal(GR, GRB)
            and np.array_equal(g, gB))
    afterB = B.forward(B.W - ETA * GWB, B.R - ETA * GRB, m)
    off = (1 - m)[:, :, None]
    record("N1 witness twin: same loss and gradients, unselected value change differs (so stays unprovable)",
           same and np.allclose(afterB["out"], after["out"], rtol=0, atol=1e-14)
           and norm((afterB["v"] - fB["v"]) * off) == 0 and norm(dv * off) > 0.1 * norm(dv),
           f"|dv|_unselected: model A {norm(dv * off):.3e}, twin {norm((afterB['v'] - fB['v']) * off):.1e}")
    record("N1 same twin for the scores' unselected entries",
           norm((afterB["s"] - fB["s"]) * (1 - m)) == 0 and norm(ds * (1 - m)) > 0.1 * norm(ds),
           f"|ds|_unselected: model A {norm(ds * (1 - m)):.3e}, twin 0")

    one = Route(np.random.default_rng(seed), k=1)
    record("C1 k = 1 normalised: w = s / s = 1, the router's gradient is exactly cut (lazy, decided)",
           norm(one.grads()[5]) < 1e-15, f"|G_R| = {norm(one.grads()[5]):.1e}")

    big = 0.5       # a step that re-selects: the flipped positions leave the pairing, the others keep it
    stepped = A.forward(A.W - big * GW, A.R - big * GR)
    kept = (stepped["m"] == m).all(1)
    smooth = A.forward(A.W - big * GW, A.R - big * GR, m)["out"] - f["out"]
    true = stepped["out"] - f["out"]
    record("C1 a re-selecting step: non-flipped positions carry the fixed-selection change exactly",
           0 < kept.sum() < A.P and np.array_equal(true[kept], smooth[kept])
           and norm(true) >= norm(smooth[kept]),
           f"{A.P - kept.sum()} of {A.P} positions flipped; |dout| = {norm(true):.3f} >= "
           f"|smooth|_kept = {norm(smooth[kept]):.3f}")
    record("N1 on the flipped positions the fixed-selection change is not the change",
           not np.allclose(true[~kept], smooth[~kept], rtol=0.1),
           f"|true - smooth|_flipped / |smooth|_flipped = {norm((true - smooth)[~kept]) / norm(smooth[~kept]):.2f}")


# ----- case 2: key masks ------------------------------------------------------------------------------------------
class Masked:
    """x = Q K^T / sqrt(d) (queries x keys), y = x on a causal window of w keys, cross-entropy over the visible keys.
    ``frozen``: the twin whose hidden entries read init copies of Q and K."""

    def __init__(self, rng, T=48, d=16, w=4, frozen=False):
        self.T, self.d, self.frozen = T, d, frozen
        self.Q, self.K = rng.normal(size=(T, d)), rng.normal(size=(T, d))
        self.Q0, self.K0 = self.Q.copy(), self.K.copy()
        i, j = np.indices((T, T))
        self.M = ((j <= i) & (i < j + w)).astype(float)
        self.target = np.array([rng.choice(np.flatnonzero(row)) for row in self.M])

    def scores(self, Q, K):
        x = Q @ K.T / np.sqrt(self.d)
        return self.M * x + (1 - self.M) * (self.Q0 @ self.K0.T / np.sqrt(self.d)) if self.frozen else x

    def grads(self):
        x = self.scores(self.Q, self.K)
        z = np.where(self.M > 0, x, -np.inf)
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        g = p.copy()
        g[np.arange(self.T), self.target] -= 1
        g /= self.T
        loss = -np.mean(np.log(p[np.arange(self.T), self.target]))
        return x, g, loss, g @ self.K / np.sqrt(self.d), g.T @ self.Q / np.sqrt(self.d)


def keymask(rng):
    seed = int(rng.integers(1 << 30))
    A, B = Masked(np.random.default_rng(seed)), Masked(np.random.default_rng(seed), frozen=True)
    x, g, loss, GQ, GK = A.grads()
    dx = A.scores(A.Q - ETA * GQ, A.K - ETA * GK) - x
    pair = -ETA * (dot(GQ, GQ) + dot(GK, GK))
    record("C2 fixed mask is a projection: <g_y, M dx> = <M g_y, dx> = <G,dW>, g = 0 on hidden keys",
           norm(g * (1 - A.M)) == 0 and close(dot(g, A.M * dx), pair), f"{dot(g, A.M * dx):.6e} vs {pair:.6e}")
    bound = pairing_bound(pair, g)
    record("C2 the pairing bounds the visible change", norm(A.M * dx) >= (1 - TOL) * bound,
           f"|M dx| / bound = {norm(A.M * dx) / bound:.3f}")
    xB, gB, lossB, GQB, GKB = B.grads()
    dxB = B.scores(B.Q - ETA * GQB, B.K - ETA * GKB) - xB
    record("N2 witness twin: same loss and gradients, hidden-key change differs",
           loss == lossB and np.array_equal(GQ, GQB) and np.array_equal(GK, GKB)
           and np.array_equal(A.M * dx, B.M * dxB) and norm((1 - B.M) * dxB) == 0
           and norm((1 - A.M) * dx) > norm(A.M * dx),
           f"|dx|_hidden: model A {norm((1 - A.M) * dx):.3e} (visible {norm(A.M * dx):.3e}), twin 0")
    full = norm(dxB) / np.sqrt(dxB.size)
    visible = norm(B.M * dxB) / np.sqrt(B.M.sum())
    record("N2 so the unmasked scores' full RMS is not bounded by the visible one (falls by sqrt(visible share))",
           close(full / visible, np.sqrt(B.M.mean()), 1e-9), f"twin full / visible RMS = {full / visible:.3f} = "
           f"sqrt({B.M.mean():.3f})")


# ----- case 3: detach, and case 4: the propagated part of a mixed tensor -----------------------------------------
def chain_setup(rng, n=16, P=8):
    """h = W z, u = V h, L_aux = MSE(u, t) / P; the upstream objective differs per model."""
    z, t = rng.normal(size=(P, n)), rng.normal(size=(P, n))
    W, V = rng.normal(size=(n, n)) / np.sqrt(n), rng.normal(size=(n, n)) / np.sqrt(n)
    h = z @ W.T
    g = (h @ V.T - t) / P
    return z, W, V, h, g, g.T @ h


def cancelling_seed(z, V, h, g):
    """The gradient C on h (rows: positions) whose SGD step on W gives V dh = -dV h to first order."""
    return -np.linalg.solve(z @ z.T, (h @ h.T) @ g) @ np.linalg.inv(V).T


def step(z, W, V, h, GV, C):
    """(dh, own, propagated, du) after one SGD step, C the gradient reaching h."""
    W1, V1 = W - ETA * C.T @ z, V - ETA * GV
    dh = z @ W1.T - h
    return dh, h @ (V1 - V).T, dh @ V.T, (z @ W1.T) @ V1.T - h @ V.T


def detach(rng):
    z, W, V, h, g, GV = chain_setup(rng)
    seeds = {"A (trunk trained by its own loss)": rng.normal(size=h.shape) / len(z),
             "B (trunk frozen)": np.zeros_like(h),
             "C (trunk loss chosen to cancel)": cancelling_seed(z, V, h, g)}
    out = {name: step(z, W, V, h, GV, C) for name, C in seeds.items()}
    bound = pairing_bound(-ETA * dot(GV, GV), g)
    record("C3 behind a detach the own part keeps its pairing in every model (aux gradients are shared)",
           all(close(dot(g, own), -ETA * dot(GV, GV)) and norm(own) >= (1 - TOL) * bound
               for _, own, _, _ in out.values()), f"|own| / bound = {norm(out['B (trunk frozen)'][1]) / bound:.3f}")
    sizes = {name: norm(du) / bound for name, (_, _, _, du) in out.items()}
    record("N3 total change behind a detach: same aux gradients, three verdicts (noncancellation stays stated)",
           sizes["C (trunk loss chosen to cancel)"] < 1e-2 < 0.5 < sizes["B (trunk frozen)"],
           "; ".join(f"{name}: |du| / bound = {v:.2e}" for name, v in sizes.items()))


def mixed(rng):
    z, W, V, h, g, GV = chain_setup(rng)
    through = g @ V            # the gradient h receives through u
    dh, own, prop, du = step(z, W, V, h, GV, through)
    GW = through.T @ z
    p_own, p_prop = dot(g, own), dot(g, prop)
    record("C4 u post-dominates W: the propagated part's pairing is W's own descent, one-signed with the own part",
           close(p_prop, -ETA * dot(GW, GW)) and p_own < 0 and p_prop < 0
           and norm(du) >= (1 - TOL) * (abs(p_own) + abs(p_prop)) / norm(g),
           f"<g,own> = {p_own:.3e}, <g,prop> = {p_prop:.3e}, |du| / bound = "
           f"{norm(du) * norm(g) / (abs(p_own) + abs(p_prop)):.3f}")
    other = cancelling_seed(z, V, h, g) - through      # a second consumer of h: total seed = the cancelling one
    _, own2, prop2, du2 = step(z, W, V, h, GV, through + other)
    record("N4 a second consumer of h: same g_u and G_V, the propagated pairing turns positive and cancels the own",
           dot(g, prop2) > 0 and close(dot(g, prop2), -dot(g, own2)) and norm(du2) < 1e-2 * norm(own2),
           f"<g,prop> = {dot(g, prop2):.3e} = -<g,own>; |du| / |own| = {norm(du2) / norm(own2):.1e}")


# ----- case 5: exact transports -----------------------------------------------------------------------------------
def transports(rng):
    def rms(a):
        return norm(a) / np.sqrt(a.size)
    dx, g = rng.normal(size=(6, 4, 10)), rng.normal(size=(6, 4, 10))
    isometries = {"reshape": (lambda a: a.reshape(24, 10), lambda b: b.reshape(6, 4, 10)),
                  "permute": (lambda a: a.transpose(2, 0, 1), lambda b: b.transpose(1, 2, 0)),
                  "expand x3": (lambda a: np.broadcast_to(a[None], (3, *a.shape)), lambda b: b.sum(0))}
    ok = True
    for name, (T, Tt) in isometries.items():
        gy = rng.normal(size=T(g).shape)
        ok &= close(rms(T(dx)), rms(dx), 1e-12) and close(dot(gy, T(dx)), dot(Tt(gy), dx), 1e-12)
    record("C5 reshape / permute / expand: RMS-isometric with an exact adjoint, so the source's verdict is the image's",
           ok, "rms(T dx) = rms(dx) and <g_y, T dx> = <T^t g_y, dx> to 1e-12")
    concentrated = np.zeros_like(dx)
    concentrated[:, :, 0] = rng.normal(size=(6, 4))
    record("N5 a selecting transport (index / slice) is not an isometry: it is the mask case",
           rms(concentrated[:, :, 1:]) == 0 < rms(concentrated), "a change on the dropped entries has a zero image")


if __name__ == "__main__":
    rng = np.random.default_rng(14)
    for case in (baseline, route, keymask, detach, mixed, transports):
        case(rng)
    failed = [name for name, ok in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)} of {len(RESULTS)} checks passed" + (f"; FAILED: {failed}" if failed else ""))
    raise SystemExit(1 if failed else 0)
