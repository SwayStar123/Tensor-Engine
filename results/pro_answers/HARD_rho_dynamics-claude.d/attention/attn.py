"""T=1 sign step, one sequence of S positions, pre-norm residual stack of single-head attention blocks (optionally
interleaved with ReLU-MLP blocks, unit = attention + MLP). Finite-n simulation and the alpha=1 limit. numpy only."""
import sys
import numpy as np
from math import sqrt, pi

relu = lambda x: np.maximum(x, 0)

def softmax(A):
    A = A - A.max(1, keepdims=True)
    e = np.exp(A)
    return e / e.sum(1, keepdims=True)

def sim(n, L, c, S, rho_c, chi, sV, sO, eV, eO, q0, seed, causal=False, qk=None, mlp=None, f32=np.float32):
    """qk=None: Q,K frozen (uniform attention at both times). qk=(sQ,sK,eQ,eK): exact sign step on W_Q, W_K too.
    mlp=None or (s1,s2,e1,e2): each unit = attention block followed by an MLP block (writes summed per unit)."""
    g = np.random.default_rng(seed)
    rms = lambda x: np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True))
    mean = lambda x, y: np.mean(x.astype(np.float64) * y, axis=-1)
    com = g.standard_normal(n)
    h1 = (sqrt(q0) * (sqrt(rho_c) * com + sqrt(1 - rho_c) * g.standard_normal((S, n)))).astype(f32)
    r = g.standard_normal(n).astype(f32)
    P0 = np.tril(np.ones((S, S))) / np.arange(1, S + 1)[:, None] if causal else np.full((S, S), 1.0 / S)
    P0 = P0.astype(f32)
    chi = np.asarray(chi, f32)[:, None]
    W = lambda s: (s / sqrt(n) * g.standard_normal((n, n), dtype=f32))
    blocks = []
    h = h1.copy()
    # ---- init forward
    for l in range(L):
        b = {}
        v = h / rms(h)
        b["v"] = v
        if qk:
            b["WQ"], b["WK"] = W(qk[0]), W(qk[1])
            b["q"], b["k"] = v @ b["WQ"].T, v @ b["WK"].T
            b["p"] = softmax(b["q"].astype(np.float64) @ b["k"].T.astype(np.float64) / n).astype(f32)
            if causal:
                raise NotImplementedError
        else:
            b["p"] = P0
        b["WV"], b["WO"] = W(sV), W(sO)
        b["vbar"] = b["p"] @ v
        b["val"] = v @ b["WV"].T
        b["m"] = b["p"] @ b["val"]
        h = h + c * (b["m"] @ b["WO"].T)
        if mlp:
            b["W1"], b["W2"] = W(mlp[0]), W(mlp[1])
            v2 = h / rms(h)
            b["v2"], b["s2"] = v2, rms(h)
            b["z"] = v2 @ b["W1"].T
            h = h + c * (relu(b["z"]) @ b["W2"].T)
        b["s"] = rms(v * 0 + (h if False else 1))  # placeholder
        blocks.append(b)
    # stream norms at block inputs (recompute cheaply)
    h = h1.copy()
    for b in blocks:
        b["s"] = rms(h)
        h = h + c * (b["m"] @ b["WO"].T)
        if mlp:
            h = h + c * (relu(b["z"]) @ b["W2"].T)
    sT = rms(h)
    vT = h / sT
    D = chi * (r[None, :] - vT * mean(vT, r[None, :])[:, None]) / sT        # Delta_{L+1,i} = n dL/dh
    logit_grad_rel = []
    # ---- backward (time 0)
    for b in reversed(blocks):
        if mlp:
            b["d_mlp"] = D.astype(f32)
            b["bz"] = (b["z"] > 0) * (D.astype(f32) @ b["W2"])
            beta = b["bz"] @ b["W1"]
            D = D + c * (beta - b["v2"] * mean(b["v2"], beta)[:, None]) / b["s2"]
        b["d"] = D.astype(f32)
        u = b["d"] @ b["WO"]                                   # uhat_i = W_O^T Delta_i
        b["u"] = u
        ubar = b["p"].T @ u
        back = ubar @ b["WV"]
        if qk:
            E = b["p"] * (mean(u[:, None, :], b["val"][None, :, :]) - mean(u, b["m"])[:, None])   # E_ij
            b["E"] = E
            b["dq"] = (E @ b["k"]).astype(f32)
            b["dk"] = (E.T @ b["q"]).astype(f32)
            back = back + b["dq"] @ b["WQ"] + b["dk"] @ b["WK"]
            logit_grad_rel.append(np.abs(E).max())
        D = D + c * (back - b["v"] * mean(b["v"], back)[:, None]) / b["s"]
    # ---- sign step and time-1 forward
    H = h1.copy()
    U, logits1, diag = [], [], []
    for b in blocks:
        v1 = H / rms(H)
        if qk:
            dWQ = -(qk[2] / n) * np.sign(b["dq"].T @ b["v"])
            dWK = -(qk[3] / n) * np.sign(b["dk"].T @ b["v"])
            q1 = v1 @ (b["WQ"] + dWQ).T
            k1 = v1 @ (b["WK"] + dWK).T
            A1 = q1.astype(np.float64) @ k1.T.astype(np.float64) / n
            logits1.append(A1)
            p1 = softmax(A1).astype(f32)
        else:
            p1 = b["p"]
        dWV = -(eV / n) * np.sign(b["u"].T @ b["vbar"])
        dWO = -(eO / n) * np.sign(b["d"].T @ b["m"])
        m1 = p1 @ (v1 @ (b["WV"] + dWV).T)
        ga = m1 @ (b["WO"] + dWO).T
        H = H + c * ga
        if mlp:
            v21 = H / rms(H)
            dW1 = -(mlp[2] / n) * np.sign(b["bz"].T @ b["v2"])
            dW2 = -(mlp[3] / n) * np.sign(b["d_mlp"].T @ relu(b["z"]))
            gm = relu(v21 @ (b["W1"] + dW1).T) @ (b["W2"] + dW2).T
            H = H + c * gm
            ga = ga + gm
        U.append(ga.astype(np.float64))
    U = np.array(U)                                           # (L, S, n)
    G = np.einsum("lsn,msn->lm", U, U) / (n * S)
    rho = (G.sum() - np.trace(G)) / ((L - 1) * np.trace(G))
    return dict(rho=rho, G=G, logits1=logits1, grad_rel=logit_grad_rel)

def limit_attn(c0, S, rho_c, chi, sV, sO, eV, eO, q0, causal=False, m=4000, L=None):
    """alpha=1 limit, attention-only stack, Q,K frozen. L=None: ODE; L given: Euler with L steps plus the O(c^2 L)
    stream-noise terms (not the exact fixed-L limit: backward vectors are still taken collinear)."""
    chi = np.asarray(chi, float)
    P = np.tril(np.ones((S, S))) / np.arange(1, S + 1)[:, None] if causal else np.full((S, S), 1.0 / S)
    rho0 = rho_c + (1 - rho_c) * np.eye(S)
    gA2 = sV * sV * sO * sO
    aV, aO = eV * sO * 2 / pi, eO * sV * sqrt(2 / pi)
    Xi = aV * aV + 2 * aV * aO * sqrt(2 / pi) + aO * aO
    steps = L or m
    h = 1.0 / steps
    c2 = (c0 / L) ** 2 if L else 0.0
    K0 = q0 * rho0.copy()            # <h0_j,h0_j'>
    K1 = q0 * rho0.copy()            # <h1_j,h1_j'> without drift
    C = q0 * rho0.copy()             # C[j',j] = <h0_j', h1_j>
    Wd = np.zeros(S)
    den = 0.0
    def rates(K0, K1, C, Wd):
        s0 = np.sqrt(np.diag(K0))
        S1 = np.sqrt(np.diag(K1) + c0 * c0 * Xi * Wd * Wd)
        C1 = C / np.outer(s0, S1)
        lam = P @ C1.T @ P.T                                   # lam[i,i'] = <vbar0_i', vbar1_i>
        Lam = P @ (K0 / np.outer(s0, s0)) @ P.T
        w = lam @ chi / sqrt(chi @ Lam @ chi)
        r1 = (K1 + c0 * c0 * Xi * np.outer(Wd, Wd)) / np.outer(S1, S1)
        Lam1 = P @ r1 @ P.T
        noise = gA2 * Lam1 + sO * sO * eV * eV * (2 / pi) * np.outer(w, w)     # sigma_O^2 <m1_i,m1_i'>
        d = np.diag(noise) + Xi * w * w
        return w, d.sum(), gA2 * Lam, gA2 * lam.T, noise
    for i in range(steps):
        if L:
            w, d, n0, ncross, n1 = rates(K0, K1, C, Wd)
            K0, K1, C, Wd, den = K0 + c2 * n0, K1 + c2 * n1, C + c2 * ncross, Wd + h * w, den + h * d
        else:
            w, _, _, _, _ = rates(K0, K1, C, Wd)
            w2, d, _, _, _ = rates(K0, K1, C, Wd + 0.5 * h * w)
            Wd, den = Wd + h * w2, den + h * d
    return Xi * (Wd ** 2).sum() / den

def closed_uniform(c0, rhobar, sV, sO, eV, eO, q0, m=20000):
    """Uniform non-causal attention: closed form by quadrature of the scalar ODE W' = sqrt(rhobar/(1+bW^2))."""
    xi = (4 / pi ** 2) * (eV / sV) ** 2 + (8 / pi ** 2) * (eV / sV) * (eO / sO) + (2 / pi) * (eO / sO) ** 2
    b = c0 * c0 * sV * sV * sO * sO * xi / q0
    W = den = 0.0
    h = 1.0 / m
    f = lambda W: sqrt(rhobar / (1 + b * W * W))
    for i in range(m):
        Wm = W + 0.5 * h * f(W)
        den += h * ((rhobar + b * Wm * Wm) + ((2 / pi) * (eV / sV) ** 2 + xi) * rhobar) / (1 + b * Wm * Wm)
        W += h * f(Wm)
    return xi * W * W / den, xi

if __name__ == "__main__":
    n = int(sys.argv[1])
    S, rho_c, chi = 4, 0.3, (1.0, -0.5, 2.0, 1.0)
    sV, sO, q0 = 1.1, 0.9, 1.0
    for (L, c0, eV, eO, causal) in ((16, 1.5, 0.4, 0.5, False), (16, 1.5, 0.15, 0.2, False), (16, 1.5, 0.4, 0.5, True)):
        rb = rho_c + (1 - rho_c) / S
        print(f"L={L} c0={c0} e=({eV},{eO}) causal={causal}: ODE", limit_attn(c0, S, rho_c, chi, sV, sO, eV, eO, q0, causal),
              "Euler-L", limit_attn(c0, S, rho_c, chi, sV, sO, eV, eO, q0, causal, L=L),
              "closed(uniform)", None if causal else closed_uniform(c0, rb, sV, sO, eV, eO, q0)[0],
              "finite n", [round(sim(n, L, c0 / L, S, rho_c, chi, sV, sO, eV, eO, q0, sd, causal)["rho"], 4) for sd in (1, 2, 3)])
