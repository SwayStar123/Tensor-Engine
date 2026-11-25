"""tok.weight's first-step a, b in the width limit by backward + JVP (kappa_tok_jvp.md).

The width limit of the dense pre-norm Llama (QK-RMS-normed GQA attention with RoPE, SwiGLU) as a kernel recursion over
an augmented Gram: the primal stream x and one tangent x' (the JVP of the forward along xi, xi ~ N(0, I) put on every
occurrence of one coincident id v, held and step rows alike). Its final tangent Gram is
Pi(p, q) = lim (1/n) tr(J_{p,v}^T J_{q,v}) (J = d z / d x0, z the final norm's output): the held x step block is the
JVP cross Gram, the step x step block the backward Gram of the step gradient G_v. Exact given Pi (closed forms):
the readout integral (Stein), Adam's first step psi_eps(G) = G / (|G| + eps) (factor h(e) by quadrature), the class
contractions. Monte Carlo only inside the attention expectation (per KV group, D channels: no closed form).

    fdot_{a,c} = -eta omega sum_v h(e_v) [sum_tau (1/K - [y_tau = c]) Pi^v(a, tau)] / sqrt(V'_v)
    V'_v = sum_{tau, tau'} ([y_tau = y_tau'] - 1/K) Pi^v(tau, tau'),  e_v = eps N / (sigma_o sqrt(V'_v))
    x_{a,c} = fdot_{a,c} - fdot_{a,out};  a = mean_a sum_{c in C} (pi_c - 1/K) x_{a,c};
    b = (1/K) mean_a [sum_c x_{a,c}^2 - (sum_c x_{a,c})^2 / K]

(omega = n sigma_o the readout's limit constant, eta tok's lr, N the step positions; decoupled decay contributes 0.)
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field

import numpy as np
import torch

sys.path.insert(0, "/home/user/wt-tok")
from tensor_engine.primitives.rope import rotary  # noqa: E402

torch.set_num_threads(2)
DT = torch.float64


@dataclass
class Arch:
    """Variance gains g = std^2 fan_in per block and matrix (keys q k v o w1 w3 w2), the embedding's entry variance."""
    depth: int = 4
    head_dim: int = 64
    group: int = 4                       # query heads per KV head
    gains: list = field(default_factory=lambda: [dict.fromkeys(("q", "k", "v", "o", "w1", "w3", "w2"), 1 / 3)] * 4)
    emb_var: float = 1.0

    @classmethod
    def from_base_init(cls, base: dict, depth: int, head_dim: int, width: int, hidden: int):
        """Gains from a GraphModel's base_init (each base std times sqrt of its base fan-in)."""
        fan = dict(q=width, k=width, v=width, o=width, w1=width, w3=width, w2=hidden)
        name = dict(q="mixer.wq", k="mixer.wk", v="mixer.wv", o="mixer.wo", w1="mlp.w1", w3="mlp.w3", w2="mlp.w2")
        gains = [{m: base[f"blocks.{i}.{name[m]}.weight"] ** 2 * fan[m] for m in name} for i in range(depth)]
        return cls(depth, head_dim, 4, gains, base["tok.weight"] ** 2)


# ----- Gaussian expectations of SiLU derivatives (2-D Gauss-Hermite) --------------------------------------------------

GH_NODES = 40
_GH = np.polynomial.hermite_e.hermegauss(GH_NODES)
GH_X = torch.tensor(_GH[0], dtype=DT)
GH_W = torch.tensor(_GH[1] / math.sqrt(2 * math.pi), dtype=DT)


def silu_derivs(x):
    s = torch.sigmoid(x)
    d = s * (1 - s)
    return [x * s, s + x * d, 2 * d + x * d * (1 - 2 * s), 3 * d * (1 - 2 * s) + x * d * (1 - 6 * s + 6 * s * s)]


def silu_moments(rho: torch.Tensor, var: float, pairs, chunk: int = 512):
    """{(i, j): E[s^(i)(h_p) s^(j)(h_q)]} at Var h = var, corr rho (any shape), by a 40 x 40 Gauss-Hermite grid (exact to 1e-15 at 40 vs 64 nodes):
    h_p = sd x, h_q = sd (rho x + sqrt(1 - rho^2) y)."""
    sd = math.sqrt(var)
    flat = rho.clamp(-1, 1).reshape(-1)
    dp = [d * GH_W for d in silu_derivs(sd * GH_X)]           # (nodes,) in x, weighted
    out = {pq: torch.empty_like(flat) for pq in pairs}
    for i in range(0, len(flat), chunk):
        r = flat[i:i + chunk, None, None]
        hq = sd * (r * GH_X[:, None] + torch.sqrt(1 - r * r) * GH_X[None, :])
        dq = silu_derivs(hq)
        for a, b in pairs:
            out[a, b][i:i + chunk] = torch.einsum("x,cxy,y->c", dp[a], dq[b], GH_W)
    return {pq: v.reshape(rho.shape) for pq, v in out.items()}


# ----- Gram transforms ------------------------------------------------------------------------------------------------

def rms_norm(M: torch.Tensor, T: int) -> torch.Tensor:
    """Augmented Gram [[K, Kpt], [Ktp, Ktt]] of (x, x') -> that of (z, z'), z = x / rms(x) (gain 1)."""
    K, Kpt, Ktt = M[:T, :T], M[:T, T:], M[T:, T:]
    r = K.diagonal().sqrt()
    m = Kpt.diagonal()                      # x_q . x'_q / n
    c = m / r ** 2
    Zpp = K / r[:, None] / r[None, :]
    Zpt = (Kpt - K * c[None, :]) / r[:, None] / r[None, :]
    Ztt = (Ktt - Kpt.T * c[None, :] - Kpt * c[:, None] + K * c[:, None] * c[None, :]) / r[:, None] / r[None, :]
    return torch.cat((torch.cat((Zpp, Zpt), 1), torch.cat((Zpt.T, Ztt), 1)), 0)


def swiglu(Z: torch.Tensor, T: int, g1: float, g3: float, g2: float) -> torch.Tensor:
    """The SwiGLU branch's augmented Gram (after w2) from the normed input's, by Stein's identities."""
    C, Cpt, Ctt = Z[:T, :T], Z[:T, T:], Z[T:, T:]
    E = silu_moments(C, g1, [(0, 0), (1, 1), (0, 2), (2, 0), (3, 1), (2, 2), (1, 3)])
    dpt = Cpt.diagonal()
    Mpp = E[0, 0] * g3 * C
    # E[s_p s'_q h'_q] = g1 (Cpt[p,q] E11 + Cpt[q,q] E02)
    s_sq = g1 * (Cpt * E[1, 1] + dpt[None, :] * E[0, 2])
    Mpt = s_sq * g3 * C + E[0, 0] * g3 * Cpt
    # E[s'_p h'_p s_q] = g1 (Cpt[q,p] E11 + Cpt[p,p] E20)
    sp_s = g1 * (Cpt.T * E[1, 1] + dpt[:, None] * E[2, 0])
    t1 = g1 * Ctt * E[1, 1] + g1 ** 2 * (dpt[:, None] * Cpt * E[3, 1] + dpt[:, None] * dpt[None, :] * E[2, 2]
                                          + Cpt.T * Cpt * E[2, 2] + Cpt.T * dpt[None, :] * E[1, 3])
    Mtt = t1 * g3 * C + sp_s * g3 * Cpt + s_sq * g3 * Cpt.T + E[0, 0] * g3 * Ctt
    return g2 * torch.cat((torch.cat((Mpp, Mpt), 1), torch.cat((Mpt.T, Mtt), 1)), 0)


class Rope:
    """RoPE (rotate-half, `torch_ops.rope`) over the positions of one row, tables precomputed; checked against
    `primitives.rope.rotary` at construction."""

    def __init__(self, P: int, D: int):
        from tensor_engine.torch_ops import rope_angles
        angles = rope_angles(P, D, dtype=torch.float32)
        self.cos, self.sin, self.half = angles.cos(), angles.sin(), D // 2
        x = torch.randn(3, 2, P, D)
        ref = rotary(x.reshape(-1, P, 1, D)).reshape(x.shape)
        if not torch.allclose(self(x), ref, atol=1e-5):
            raise AssertionError("Rope tables disagree with the model's rotary")

    def __call__(self, x):
        x1, x2 = x[..., :self.half], x[..., self.half:]
        return torch.cat((x1 * self.cos - x2 * self.sin, x1 * self.sin + x2 * self.cos), -1)


def _normed(x, dx):
    """F.rms_norm over the head dim (eps negligible) and its JVP."""
    r = x.pow(2).mean(-1, keepdim=True).sqrt()
    y = x / r
    return y, dx / r - y * (y * dx).mean(-1, keepdim=True) / r


def _summed(A, X):
    """sum over the leading (sample, head) axes of the batched product A @ X, as one GEMM."""
    a = A.reshape(-1, *A.shape[-2:])
    x = X.reshape(-1, *X.shape[-2:]) if X.dim() > 2 else None
    if x is None:       # X fixed: (sum A) @ X
        return a.sum(0) @ X
    return a.permute(1, 0, 2).reshape(a.shape[1], -1) @ x.reshape(-1, x.shape[-1])


def attention(Z: torch.Tensor, rows, D: int, group: int, gv: float, go: float, samples: int, gen, batch: int = 512):
    """The attention branch's augmented Gram (after wo) and its per-batch estimates (for Monte Carlo standard errors).
    Per sample and query head: A, A' per row (causal softmax of RMS-normed, rotated q, k and its JVP); the values are
    integrated in closed form (v = wv z is independent of q, k): blocks of AA Zv AA^T, AA = [[A, 0], [A', A]].
    The sampling runs in float32 (its rounding is far below the Monte Carlo error)."""
    T = Z.shape[0] // 2
    w, V = torch.linalg.eigh(Z)
    keep = w > w.max() * 1e-12
    L = (V[:, keep] * w[keep].sqrt()).float()
    Zv = (gv * Z).float()
    ropes = {}
    total, parts, done = torch.zeros_like(Z), [], 0
    while done < samples:
        s = min(batch, samples - done)
        k = L @ torch.randn(s, 1, L.shape[1], D, generator=gen, dtype=torch.float32)
        q = L @ torch.randn(s, group, L.shape[1], D, generator=gen, dtype=torch.float32)
        As, dAs = [], []
        for sl in rows:
            P = sl.stop - sl.start
            rope = ropes.setdefault(P, Rope(P, D))
            mask = torch.ones(P, P, dtype=torch.bool).tril()
            qn, dq = _normed(q[:, :, sl], q[:, :, T + sl.start:T + sl.stop])
            kn, dk = _normed(k[:, :, sl], k[:, :, T + sl.start:T + sl.stop])
            qn, dq, kn, dk = map(rope, (qn, dq, kn, dk))
            S = (qn @ kn.transpose(-1, -2) / math.sqrt(D)).masked_fill(~mask, -math.inf)
            dS = ((dq @ kn.transpose(-1, -2) + qn @ dk.transpose(-1, -2)) / math.sqrt(D)).masked_fill(~mask, 0)
            A = torch.softmax(S, -1)
            As.append(A)
            dAs.append(A * (dS - (A * dS).sum(-1, keepdim=True)))
        out = torch.zeros(2 * T, 2 * T, dtype=DT)
        n = s * group
        for i, r in enumerate(rows):
            tr = slice(T + r.start, T + r.stop)
            for j, c in enumerate(rows):
                tc = slice(T + c.start, T + c.stop)
                At, dAt = As[j].transpose(-1, -2), dAs[j].transpose(-1, -2)
                X = Zv[r, c] @ At
                U = Zv[r, c] @ dAt + Zv[r, tc] @ At
                W = Zv[tr, c] @ dAt + Zv[tr, tc] @ At
                out[r, c] = _summed(As[i], X).double() / n
                out[r, tc] = _summed(As[i], U).double() / n
                out[tr, c] = _summed(dAs[i], X).double() / n
                out[tr, tc] = (_summed(dAs[i], U) + _summed(As[i], W)).double() / n
        total += out * s
        parts.append(out)
        done += s
    return go * total / samples, go * torch.stack(parts)


def recursion(ids: torch.Tensor, occurrence: torch.Tensor, rows, arch: Arch, samples: int, gen):
    """The final normed augmented Gram (2T x 2T) of positions with token ``ids`` (T), the tangent xi on ``occurrence``."""
    T = len(ids)
    K0 = arch.emb_var * (ids[:, None] == ids[None, :]).to(DT)
    o = occurrence.to(DT)
    M = torch.zeros(2 * T, 2 * T, dtype=DT)
    M[:T, :T] = K0
    M[T:, T:] = o[:, None] * o[None, :]
    for g in arch.gains:
        att, _ = attention(rms_norm(M, T), rows, arch.head_dim, arch.group, g["v"], g["o"], samples, gen)
        M = M + att
        M = M + swiglu(rms_norm(M, T), T, g["w1"], g["w3"], g["w2"])
    return rms_norm(M, T)


# ----- the closed-form step and contractions --------------------------------------------------------------------------

def adam_factor(e: float) -> float:
    """h(e) = E[e / (|Z| + e)^2], Z ~ N(0, 1): sqrt(V) E[psi_eps'(sqrt(V) Z)] at e = eps / sqrt(V). By parts,
    h(e) = sqrt(2/pi) - 2 e int_0^inf z phi(z) / (z + e) dz (a bounded integrand)."""
    from scipy import integrate
    phi = lambda z: math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
    tail = integrate.quad(lambda z: z * phi(z) / (z + e), 0, math.inf, epsabs=1e-14, epsrel=1e-12)[0]
    return math.sqrt(2 / math.pi) - 2 * e * tail


@dataclass
class Replica:
    """One replica's ids and targets: rows (step rows first, then the held row) of P positions each."""
    step_ids: torch.Tensor          # (B, P)
    step_targets: torch.Tensor      # (B, P)
    held_ids: torch.Tensor          # (P,)


def coincident(rep: Replica) -> list[int]:
    return sorted(set(rep.held_ids.tolist()) & set(rep.step_ids.reshape(-1).tolist()))


def pi_kernels(rep: Replica, v: int, arch: Arch, samples: int, gen):
    """(Pi^v held x step block over the step rows holding v, Pi^v step x step block, those rows' targets)."""
    P = rep.held_ids.numel()
    holding = [r for r in range(rep.step_ids.shape[0]) if (rep.step_ids[r] == v).any()]
    ids = torch.cat([rep.step_ids[r] for r in holding] + [rep.held_ids])
    rows = [slice(i * P, (i + 1) * P) for i in range(len(holding) + 1)]
    final = recursion(ids, ids == v, rows, arch, samples, gen)
    T, S = len(ids), len(holding) * P
    tangent = final[T:, T:]
    return tangent[S:, :S], tangent[:S, :S], torch.cat([rep.step_targets[r] for r in holding])


def contribution(hs, ss, y, labels, K: int, eta: float, omega: float, eps: float, sigma_o: float, N: int):
    """One coincident id's x (held positions x step classes ``labels``) from its kernels: hs (held x step positions of
    the rows holding it), ss (those step positions squared), y their targets. Returns (x, V', e, h)."""
    same = (y[:, None] == y[None, :]).to(DT)
    vp = float(((same - 1 / K) * ss).sum())
    e = eps * N / (sigma_o * math.sqrt(vp))
    h = adam_factor(e)
    onehot = (y[:, None] == labels[None, :]).to(DT)
    return eta * omega * h * (hs @ onehot) / math.sqrt(vp), vp, e, h


def gain_curvature(x, law, labels) -> tuple[float, float]:
    """a = mean_a sum_c (pi_c - 1/K) x_ac, b = (1/K) mean_a [sum_c x_ac^2 - (sum_c x_ac)^2 / K] (`_Classes`)."""
    K = len(law)
    a = float((x @ (law[labels] - 1 / K)).mean())
    b = float(((x * x).sum(1) - x.sum(1) ** 2 / K).mean() / K)
    return a, b


def ab(rep: Replica, law: torch.Tensor, arch: Arch, omega: float, eta: float, eps: float, sigma_o: float,
       samples: int, gen) -> dict:
    """a, b of one replica in the limit (module docstring); law: the targets' law pi over K classes."""
    K, N, P = len(law), rep.step_ids.numel(), rep.held_ids.numel()
    labels = torch.unique(rep.step_targets.reshape(-1))
    x = torch.zeros(P, len(labels), dtype=DT)
    detail = []
    for v in coincident(rep):
        hs, ss, y = pi_kernels(rep, v, arch, samples, gen)
        dx, vp, e, h = contribution(hs, ss, y, labels, K, eta, omega, eps, sigma_o, N)
        x += dx
        detail.append({"v": v, "Vp": vp, "e": e, "h": h})
    a, b = gain_curvature(x, law, labels)
    return {"a": a, "b": b, "detail": detail, "x": x}
