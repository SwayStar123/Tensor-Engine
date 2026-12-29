"""Numerical checks of spectral statements on the shipped `torch_ops` maps: the Sinkhorn log-response (S1, S2, S4) and
column-sum contraction (S5b), and the normalised stream's operator-norm reduction (N1)."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine.torch_ops import norm, normalized_residual, sinkhorn

CPU = torch.device("cpu")      # every tensor is created on the CPU explicitly, in float64; never the GPU
F64 = torch.float64
EPS = 1e-12                    # the shipped norm / normalised-residual epsilon inside the root


def cross_osc(W: torch.Tensor) -> float:
    """max_{i,k,j,l} |W_ij + W_kl - W_il - W_kj|: zero iff W is a row constant plus a column constant."""
    Wc = W - W.mean(1, keepdim=True) - W.mean(0, keepdim=True) + W.mean()
    four = Wc[:, None, :, None] + Wc[None, :, None, :] - Wc[:, None, None, :] - Wc[None, :, :, None]
    return four.abs().max().item()


def _jacobian(Z: torch.Tensor, iters: int, eps: float) -> torch.Tensor:
    n = Z.shape[0]
    return torch.autograd.functional.jacobian(lambda z: sinkhorn(z, iters, eps), Z).reshape(n * n, n * n)


def sinkhorn_checks(seed: int, n: int = 8, H: float = 1.0, iters: tuple[int, ...] = (1, 2, 5, 20, 200),
                    epsilons: tuple[float, ...] = (0.0, 1e-6, 1e-2)) -> dict:
    g = torch.Generator().manual_seed(seed)
    Z = (torch.rand(n, n, generator=g, device=CPU, dtype=F64) * 2 - 1) * H
    dZ = (torch.rand(n, n, generator=g, device=CPU, dtype=F64) * 2 - 1) * 0.3
    E = torch.zeros(n, n, device=CPU, dtype=F64)
    E[0, 0] = E[1, 1] = 1
    E[0, 1] = E[1, 0] = -1
    out = {}
    for eps in epsilons:
        W0 = torch.log((Z + dZ).softmax(-1) + eps) - torch.log(Z.softmax(-1) + eps)
        defect, sup, l2n = 0.0, {}, {}
        for K in iters:
            M, M2 = sinkhorn(Z, K, eps), sinkhorn(Z + dZ, K, eps)
            defect = max(defect, abs(cross_osc(torch.log(M2) - torch.log(M)) - cross_osc(W0)))
            J = _jacobian(Z, K, eps)
            sup[K] = (J / M.reshape(-1, 1)).abs().sum(1).max().item()
            l2n[K] = torch.linalg.matrix_norm(J, 2).item() * n
        out[eps] = {"invariance_defect": defect, "sup_log_jacobian": sup, "l2_jacobian_times_n": l2n}
    M = sinkhorn(Z, iters[-1], 0.0)
    dM = (_jacobian(Z, iters[-1], 0.0) @ E.reshape(-1)).reshape(n, n)
    out["lower_bound_ratio"] = n * dM.abs().max().item() / (math.exp(-4 * H) / 4 * cross_osc(E))
    out["lower_bound_crossosc"] = cross_osc(dM / M) / cross_osc(E)
    return out


# ----- normalised stream (the shipped `torch_ops.norm` and `torch_ops.normalized_residual`) -----------------------

def _unit(x):
    return norm(x, (-1,), eps=EPS)


def _branch(h, A, B):
    return B @ torch.relu(A @ h)


def _step(h, A, B, c, a):
    return normalized_residual(h, _unit(_branch(h, A, B)), a, factor=c, eps=EPS, n_over=1)


def _opnorm(J):
    return torch.linalg.matrix_norm(J, 2).item()


def _steps(g, n, a, channelwise):
    scale = 0.5 + torch.rand(n, generator=g, device=CPU, dtype=F64) if channelwise else torch.ones(n, device=CPU,
                                                                                                  dtype=F64)
    return a * scale


def block_factor(seed: int, n: int, L: int, a: float = 1.0, channelwise: bool = False) -> dict:
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(n, n, generator=g, device=CPU, dtype=F64) / math.sqrt(n)
    B = torch.randn(n, n, generator=g, device=CPU, dtype=F64) / math.sqrt(n)
    h = _unit(torch.randn(n, generator=g, device=CPU, dtype=F64))
    steps = _steps(g, n, a, channelwise)
    Fh = _branch(h, A, B)
    u = _unit(Fh)
    cos = (h @ u / n).item()
    JN = torch.autograd.functional.jacobian(_unit, Fh)
    JF = torch.autograd.functional.jacobian(lambda x: _branch(x, A, B), h)
    lam = _opnorm(JN @ JF)
    c = L ** -0.5
    s = c * steps
    y = h + s * (u - h)
    ms_h, ms_u = h.pow(2).mean().item(), u.pow(2).mean().item()      # ms / (ms + eps) under the shipped eps, not 1
    ms_y = y.pow(2).mean().item()
    ms_identity = (1 - c * a) ** 2 * ms_h + (c * a) ** 2 * ms_u + 2 * c * a * (1 - c * a) * cos   # N1 (i), equal step
    ms_identity_eps0 = 1 - 2 * c * a * (1 - c * a) * (1 - cos)         # the same with ms(h) = ms(u) = 1 (eps = 0)
    J = torch.autograd.functional.jacobian(lambda x: _step(x, A, B, c, steps), h)
    bound = ((1 - s).abs().max().item() + s.max().item() * lam) / math.sqrt(ms_y + EPS)
    return {"cos": cos, "lambda": lam, "ms_y": ms_y, "ms_identity": ms_identity, "ms_identity_eps0": ms_identity_eps0,
            "step_norm": _opnorm(J), "g": bound}


def suffix_transport(seed: int, n: int, L: int, a: float = 1.0) -> dict:
    g = torch.Generator().manual_seed(seed)
    c = L ** -0.5
    h = _unit(torch.randn(n, generator=g, device=CPU, dtype=F64))
    steps = _steps(g, n, a, False)
    T, log_prod = torch.eye(n, device=CPU, dtype=F64), 0.0
    for _ in range(L):
        A = torch.randn(n, n, generator=g, device=CPU, dtype=F64) / math.sqrt(n)
        B = torch.randn(n, n, generator=g, device=CPU, dtype=F64) / math.sqrt(n)
        J = torch.autograd.functional.jacobian(lambda x: _step(x, A, B, c, steps), h)
        log_prod += math.log(_opnorm(J))
        T = J @ T
        h = _step(h, A, B, c, steps)
    return {"actual": _opnorm(T), "log_product": log_prod}


# ----- S5b: the column-sum contraction (pair recursion, level lemma) ---------------------------

def _spread(u: torch.Tensor) -> float:
    return math.log((u.max() / u.min()).item())


def _round(N: torch.Tensor, Y: torch.Tensor, Xp: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """The exact pair-ratio round F_t: N = (P, R) -> (P+, R+) with P = x/x', R = y'/y (S5b)."""
    n = Y.shape[0]
    P, R = N[:n], N[n:]
    P2 = (Y * alpha * R[None, :]).sum(1) + (1 - Y.sum(1)) * P
    return torch.cat([P2, 1 / ((Xp * alpha / P2[:, None]).sum(0) + (1 - Xp.sum(0)) / R)])


def column_sum_checks(seed: int, n: int = 6, H: float = 1.0, v: float = 1e-3, T: int = 8, eps_frac: float = 0.5) -> dict:
    """S5b lemmas on the unrolled executed iteration (eps = eps_frac * m, m = 1/(4 e^{8H})): the unrolling equals
    `torch_ops.sinkhorn`, the pair recursion residual, the level lemma, and |dc|/(eps v) from the defects."""
    g = torch.Generator().manual_seed(seed)
    eps = eps_frac / (4 * math.exp(8 * H))
    Z = (torch.rand(n, n, generator=g, device=CPU, dtype=F64) * 2 - 1) * (H - v)
    Z2 = Z + (torch.rand(n, n, generator=g, device=CPU, dtype=F64) * 2 - 1) * v
    A, A2 = Z.softmax(-1) + eps, Z2.softmax(-1) + eps
    alpha = A2 / A

    def run(M):
        x, y, out = torch.ones(n, device=CPU, dtype=F64), 1 / (M.sum(0) + eps), []
        for _ in range(T + 2):
            X = x[:, None] * M * y[None, :]
            r = X.sum(1)
            Y = X / (r[:, None] + eps)
            s = Y.sum(0)
            out.append(dict(x=x, y=y, X=X, r=r, s=s, Y=Y, Xp=Y / (s[None, :] + eps)))
            x, y = x / (r + eps), y / (s + eps)
        return out

    a, b = run(A), run(A2)
    N = [torch.cat([a[t]["x"] / b[t]["x"], b[t]["y"] / a[t]["y"]]) for t in range(T + 2)]
    unrolled = max((a[t]["X"] - sinkhorn(Z, t + 1, eps)).abs().max().item() for t in range(T))
    recursion, level, dc = 0.0, 0.0, []
    for t in range(T):
        recursion = max(recursion, (_round(N[t], a[t]["Y"], a[t]["Xp"], alpha) / N[t + 1] - 1).abs().max().item())
        phi = ((b[t]["r"] + eps) / (a[t]["r"] + eps)).log()
        psi = ((b[t]["s"] + eps) / (a[t]["s"] + eps)).log()
        level = max(level, max(phi.abs().max().item(), psi.abs().max().item()) - _spread(N[t + 1] / N[t]))
        # c' - c = eps (s' - s) / ((s + eps)(s' + eps)): no cancellation between the two column sums
        dcol = eps * (b[t]["s"] - a[t]["s"]) / ((a[t]["s"] + eps) * (b[t]["s"] + eps))
        dc.append(dcol.abs().max().item() / (eps * v))
    return {"unrolled_vs_shipped": unrolled, "recursion_residual": recursion, "level_excess": level,
            "dc_over_eps_v": dc}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    for seed in range(args.seeds):
        s = sinkhorn_checks(seed)
        for eps, r in s.items():
            if isinstance(eps, float):
                print(f"seed {seed} eps {eps:g}: invariance defect {r['invariance_defect']:.1e}; sup log-Jacobian "
                      + " ".join(f"K={K}:{v:.4f}" for K, v in r["sup_log_jacobian"].items()) + "; ||dM/dZ||_2 n "
                      + " ".join(f"K={K}:{v:.4f}" for K, v in r["l2_jacobian_times_n"].items()))
        print(f"seed {seed}: lower-bound ratio {s['lower_bound_ratio']:.3f}, "
              f"crossosc ratio {s['lower_bound_crossosc']:.12f}")
        c = column_sum_checks(seed)
        print(f"seed {seed} S5b: unrolled vs shipped {c['unrolled_vs_shipped']:.1e}, recursion {c['recursion_residual']:.1e}, "
              f"level excess {c['level_excess']:.1e}, |dc|/(eps v) " + " ".join(f"{d:.1e}" for d in c["dc_over_eps_v"]))
        for L in (16, 64):
            b, t = block_factor(seed, 64, L), suffix_transport(seed, 64, L)
            bc = block_factor(seed, 64, L, channelwise=True)
            print(f"seed {seed} n=64 L={L}: cos {b['cos']:+.4f} Lambda {b['lambda']:.4f} "
                  f"||D step|| {b['step_norm']:.4f} <= g {b['g']:.4f} "
                  f"(channelwise {bc['step_norm']:.4f} <= {bc['g']:.4f}); "
                  f"actual ||T|| {t['actual']:.4f} vs product {math.exp(t['log_product']):.4g}")


if __name__ == "__main__":
    main()
