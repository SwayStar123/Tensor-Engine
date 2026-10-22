"""Numerical checks for `docs/research/spectral_view.md`: the executed Sinkhorn's projective log-response invariance
and iteration dependence of its logit Jacobian (S1, S2, S4), and the normalised stream's per-block transport factor and
its submultiplicative product against the actual suffix transport at finite depth (N1). CPU, float64, deterministic per
seed."""
from __future__ import annotations

import argparse
import math

import torch

from tensor_engine.torch_ops import sinkhorn

CPU = torch.device("cpu")      # every tensor is created on the CPU explicitly, in float64; never the GPU
F64 = torch.float64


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
    """Per eps: the worst invariance defect |crossosc(log M' - log M) - crossosc(W0)| over ``iters`` (S1); the sup-norm
    logit Jacobian of log M and ||dM/dZ||_2 * n per iteration count (S2); and, at eps = 0 and the last iteration count,
    the lower-bound ratio n max|dM| / ((m / 4) crossosc(dZ)) for a cross-ratio direction with m = e^-4H (S4)."""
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


# ----- normalised stream -------------------------------------------------------------------------------------------

def _norm(x):
    return x / x.pow(2).mean().sqrt()


def _branch(h, A, B):
    return B @ torch.relu(A @ h)


def _step(h, A, B, c, a):
    return _norm(h + c * a * (_norm(_branch(h, A, B)) - h))


def _opnorm(J):
    return torch.linalg.matrix_norm(J, 2).item()


def block_factor(seed: int, n: int, L: int, a: float = 1.0) -> dict:
    """One relu-MLP block (entries 1 / sqrt(n)) on a unit-RMS stream at c = L^-1/2: the exact rms(y) identity, the
    per-block operator-norm bound g_l of N1 (ii) and the realised ||D step||, Lambda_l and cos_l."""
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(n, n, generator=g, device=CPU, dtype=F64) / math.sqrt(n)
    B = torch.randn(n, n, generator=g, device=CPU, dtype=F64) / math.sqrt(n)
    h = _norm(torch.randn(n, generator=g, device=CPU, dtype=F64))
    Fh = _branch(h, A, B)
    u = _norm(Fh)
    cos = (h @ u / n).item()
    JF = torch.autograd.functional.jacobian(lambda x: _branch(x, A, B), h)
    lam = _opnorm((torch.eye(n, device=CPU, dtype=F64) - torch.outer(u, u) / n) @ JF) / Fh.pow(2).mean().sqrt().item()
    c = L ** -0.5
    rms_y = (h + c * a * (u - h)).pow(2).mean().sqrt().item()
    rms_identity = math.sqrt(1 - 2 * c * a * (1 - c * a) * (1 - cos))
    J = torch.autograd.functional.jacobian(lambda x: _step(x, A, B, c, a), h)
    return {"cos": cos, "lambda": lam, "rms_y": rms_y, "rms_identity": rms_identity,
            "step_norm": _opnorm(J), "g": (1 - c * a * (1 - lam)) / rms_identity}


def suffix_transport(seed: int, n: int, L: int, a: float = 1.0) -> dict:
    """An L-block stack of independent relu-MLP blocks at alpha = 1/2: the actual ||T_{L<-0}|| against the product of
    the per-block operator norms (N1 (iii))."""
    g = torch.Generator().manual_seed(seed)
    c = L ** -0.5
    h = _norm(torch.randn(n, generator=g, device=CPU, dtype=F64))
    T, log_prod = torch.eye(n, device=CPU, dtype=F64), 0.0
    for _ in range(L):
        A = torch.randn(n, n, generator=g, device=CPU, dtype=F64) / math.sqrt(n)
        B = torch.randn(n, n, generator=g, device=CPU, dtype=F64) / math.sqrt(n)
        J = torch.autograd.functional.jacobian(lambda x: _step(x, A, B, c, a), h)
        log_prod += math.log(_opnorm(J))
        T = J @ T
        h = _step(h, A, B, c, a)
    return {"actual": _opnorm(T), "log_product": log_prod}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    for seed in range(args.seeds):
        s = sinkhorn_checks(seed)
        for eps, r in s.items():
            if isinstance(eps, float):
                print(f"seed {seed} eps {eps:g}: invariance defect {r['invariance_defect']:.1e}; sup log-Jacobian "
                      + " ".join(f"K={K}:{v:.3f}" for K, v in r["sup_log_jacobian"].items()))
        print(f"seed {seed}: lower-bound ratio {s['lower_bound_ratio']:.2f}, "
              f"crossosc ratio {s['lower_bound_crossosc']:.4f}")
        for L in (16, 64):
            b, t = block_factor(seed, 64, L), suffix_transport(seed, 64, L)
            print(f"seed {seed} n=64 L={L}: cos {b['cos']:+.3f} Lambda {b['lambda']:.2f} "
                  f"||D step|| {b['step_norm']:.3f} <= g {b['g']:.3f}; "
                  f"actual ||T|| {t['actual']:.2f} vs product {math.exp(t['log_product']):.3g}")


if __name__ == "__main__":
    main()
