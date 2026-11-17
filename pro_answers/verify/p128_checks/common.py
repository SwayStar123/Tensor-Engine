"""Shared pieces for the P128 checks: the executed GDN/KDA block per head (engine orientation, `torch_ops.delta_rule`,
`experiments/models/llama.py::DeltaMixer`), and the answer's independent-packet transfer (10)-(14), (17)-(22)."""
import numpy as np

FAILS = []
D = P = 8          # d_k = d_v
W = 4              # conv taps
NORM_EPS = 1e-12   # F.normalize's clamp c
RMS_EPS = 1e-6     # llama.OUTPUT_NORM_EPS


def check(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name + ": " + detail, flush=True)
    if not ok:
        FAILS.append(name)


def summary():
    print(f"{len(FAILS)} FAIL" + (": " + ", ".join(FAILS) if FAILS else ""))


def silu(x):
    return x / (1 + np.exp(-x))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def decay_map(x):
    """activations.bounded_decay: exp(-5 sigmoid(x)) (DECAY_LOG_FLOOR = -5), decay bias -4."""
    return np.exp(-5 * sigmoid(x - 4))


def l2(x, c=NORM_EPS):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), c)


def conv(x, taps):
    """short_conv: y_t = sum_j taps[..., j] x_{t-j}, zero padded. x (N, T, d), taps (N, d, W) or None (identity)."""
    if taps is None:
        return x
    y = np.zeros_like(x)
    for j in range(taps.shape[-1]):
        y[:, j:] += taps[:, None, :, j] * x[:, :x.shape[1] - j]
    return y


def gaussian_paths(rng, N, chol, ch):
    """N heads x ch channels of a Gaussian over positions with covariance chol chol^T: (N, T, ch)."""
    T = chol.shape[0]
    return np.einsum("ts,nsc->ntc", chol, rng.standard_normal((N, T, ch)))


def inputs(rng, N, chol, kda, conv_taps="random", qkv=True):
    """The block's per-head inputs from preactivations with position covariance chol chol^T.
    conv_taps: 'random' (randn / sqrt(W) per head and channel, as DeltaMixer), 'none', or an array (W,) fixed."""
    T = chol.shape[0]

    def taps():
        if conv_taps == "random":
            return rng.standard_normal((N, D, W)) / np.sqrt(W)
        if conv_taps == "none":
            return None
        return np.broadcast_to(np.asarray(conv_taps), (N, D, W))
    k = l2(silu(conv(gaussian_paths(rng, N, chol, D), taps())))
    q = l2(silu(conv(gaussian_paths(rng, N, chol, D), taps())))
    v = silu(conv(gaussian_paths(rng, N, chol, P), taps()))
    beta = sigmoid(gaussian_paths(rng, N, chol, 1)[..., 0])
    alpha = decay_map(gaussian_paths(rng, N, chol, D if kda else 1))
    if not kda:
        alpha = alpha[..., 0]
    return q, k, v, beta, alpha


def scan(q, k, v, beta, alpha, keep_states=False):
    """torch_ops.delta_rule (erase=True): S <- alpha * S (rows = key channels); S <- S - beta k (k^T S);
    S <- S + beta k v^T; o = S^T q. S (N, d, p). Returns o (N, T, p) [and states]."""
    N, T = k.shape[:2]
    S = np.zeros((N, k.shape[-1], v.shape[-1]))
    outs, states = [], []
    for t in range(T):
        a = alpha[:, t]
        S = (a[:, :, None] if a.ndim == 2 else a[:, None, None]) * S
        bk = beta[:, t, None] * k[:, t]
        S = S - bk[:, :, None] * np.einsum("nk,nkv->nv", k[:, t], S)[:, None, :]
        S = S + bk[:, :, None] * v[:, t, None, :]
        outs.append(np.einsum("nk,nkv->nv", q[:, t], S))
        if keep_states:
            states.append(S.copy())
    o = np.stack(outs, 1)
    return (o, np.stack(states, 1)) if keep_states else o


def rms(o, eps=RMS_EPS):
    return o / np.sqrt((o ** 2).mean(-1, keepdims=True) + eps)


def pair_moment(x):
    """E[x_t . x_s] / p over heads: (T, T), and its standard error."""
    N, T, p = x.shape
    per = np.einsum("ntp,nsp->nts", x, x) / p
    return per.mean(0), per.std(0) / np.sqrt(N)


def key_moments(k):
    """Raw moments m1..m4 of k samples (n, d)."""
    n = k.shape[0]
    m1 = k.mean(0)
    m2 = k.T @ k / n
    m3 = np.einsum("ni,nj,nk->ijk", k, k, k, optimize=True) / n
    m4 = np.einsum("ni,nj,nk,nl->ijkl", k, k, k, k, optimize=True) / n
    return m1, m2, m3, m4


def gate_moments(beta, alpha):
    """Joint gate moments for KDA/GDN: E[beta^j alpha_a alpha_b] (G_j, (22)), E[beta^j alpha_a] (j=0,1,2)."""
    if alpha.ndim == 1:
        alpha = np.repeat(alpha[:, None], D, 1)
    n = beta.shape[0]
    G = [np.einsum("n,na,nb->ab", beta ** j, alpha, alpha) / n for j in range(3)]
    g1 = [(beta[:, None] ** j * alpha).mean(0) for j in range(3)]
    return G, g1, beta.mean(), (beta ** 2).mean()


def transfer(km, gm, R, Qq, drop_mixed=False):
    """The answer's raw forward transfer (10)-(12), (14), (21)-(22) with packets independent across time and of the
    values. km[t] = (m1, m2, m3, m4) of k_t, gm[t] = gate_moments, R (T, T) raw (uncentred) value moments
    E[v_t,a v_u,a], Qq (T, T, d, d) = E[q_t q_s^T]. Returns E[o_t . o_s] / p (T, T)."""
    T = len(km)
    out = np.zeros((T, T))
    h = np.zeros((T, T, D))           # h[t, u] = E[r_t v_u]
    K = np.zeros((T, D, D))
    Kts = {}
    for t in range(T):
        m1, m2, m3, m4 = km[t]
        G, g1, Eb, Eb2 = gm[t]
        Abar = np.diag(g1[0]) - m2 * g1[1][None, :]           # E[(I - b k k^T) Lam] = diag(Ea) - M2 diag(E[b a])
        bbar = Eb * m1

        def T_op(X):
            B = [G[j] * X for j in range(3)]
            return B[0] - m2 @ B[1] - B[1] @ m2 + np.einsum("ijkl,jk->il", m4, B[2])

        def M_op(hv):
            # E[A h b^T] = E[(Lam - b k k^T Lam) h b k^T] = (E[b a] o h) m1^T - E[b^2 k (k^T (a o h)) k^T]
            return np.outer(g1[1] * hv, m1) - np.einsum("ijk,j->ik", m3, g1[2] * hv)
        Kprev = K[t - 1] if t else np.zeros((D, D))
        hprev = h[t - 1] if t else np.zeros((T, D))
        mix = np.zeros((D, D)) if drop_mixed else M_op(hprev[t])
        K[t] = T_op(Kprev) + mix + mix.T + R[t, t] * Eb2 * m2
        h[t] = hprev @ Abar.T + R[t][:, None] * bbar[None, :]
        Kts[(t, t)] = K[t]
        for s in range(t):
            Kts[(t, s)] = Abar @ Kts[(t - 1, s)] + np.outer(bbar, h[s, t])
    for t in range(T):
        for s in range(t + 1):
            val = np.sum(Kts[(t, s)] * Qq[t, s])
            out[t, s] = out[s, t] = val
    return out
