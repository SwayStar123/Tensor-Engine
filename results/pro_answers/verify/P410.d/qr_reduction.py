"""P410 claim 2: the exact reduction of `_apply_unit`'s conditioning eigensystem (m x m, m = token columns) to the
k = min(n, m) space, against the shipped dense path (`gaussian.sqrt_psd`, `_residual_tolerance`), with the same noise.

Part A builds the parity-masked case directly (basis, its Cholesky factor, a row mask making the Schur complement
indefinite). Part B wraps the shipped `GaussianMatrix._apply_unit` in a small engine run (--virtual 1: n = 256 particles
< m columns) and checks every product's root and retained count against the reduced path.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from tensor_engine.tp import gaussian
from tensor_engine.tp.gaussian import GaussianMatrix, _residual_tolerance, sqrt_psd

torch.set_default_dtype(torch.float64)


def reduced_root(x, a_full_fn, var, tol):
    """Q sqrt_psd(var H) Q^T with X^T / sqrt(n) = Q T, H = T T^T - A0^T A0, A0 = A Q (A = A0 Q^T exactly)."""
    n, m = x.shape
    q, t = torch.linalg.qr(x.T / n ** 0.5)          # m x k, k x k (k = min(n, m))
    a0 = a_full_fn(x) @ q                          # A Q: A's rows lie in span(X^T) = span(Q)
    h = t @ t.T - a0.T @ a0
    w, v = torch.linalg.eigh((h + h.T) / 2)
    keep = w > var * _residual_tolerance(x, tol)
    u = q @ v[:, keep]
    return u, w[keep], (u * (var * w[keep]).sqrt()) @ u.T


def part_a(n=7, m=19, s=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    c = torch.randn(n, s, generator=g)
    c[:, 1] = 0.9 * c[:, 0] + 0.1 * c[:, 1]        # two stored directions correlated 0.99
    L = torch.linalg.cholesky(c.T @ c / n)
    mask = torch.ones(s)
    mask[1] = 0.0                                  # the new block's moment with basis column 1 zeroed by parity
    x = torch.randn(n, m, generator=g)
    x[:, :2] = c[:, :1]                            # new columns along a stored direction
    a_fn = lambda x: torch.linalg.solve_triangular(L, mask[:, None] * (c.T @ x / n), upper=False)
    a = a_fn(x)
    s_dense = x.T @ x / n - a.T @ a
    var, tol = 1.0, gaussian.PINV_RTOL
    root = sqrt_psd(var * s_dense, var * _residual_tolerance(x, tol))
    _, lam, root_r = reduced_root(x, a_fn, var, tol)
    e = torch.randn(5, m, generator=g)
    print(f"A: n={n} m={m} s={s}: min eig of the dense residual {float(torch.linalg.eigvalsh(s_dense).min()):.6g}, "
          f"retained {len(lam)}; max |root_dense - root_reduced| {float((root - root_r).abs().max()):.3g}; "
          f"same-noise innovations max diff {float((e @ root - e @ root_r).abs().max()):.3g}")


def part_b(batch, virtual):
    from experiments.demos import architecture_part as ap, plan
    from tensor_engine import ADAM
    from tensor_engine.tp import kappa
    stats = {"calls": 0, "reduced": 0, "indefinite": 0, "worst_root": 0.0, "worst_count": 0}
    orig = GaussianMatrix._apply_unit

    def unit(self, x, parity, same, other, var, *rest, **kw):
        basis = same.basis
        a_fn = lambda y: basis.whiten(basis.gram_with(y, parity))
        a = a_fn(x)
        residual = x.T @ x / x.shape[0] - a.T @ a
        v = var * gaussian.hat_covariance()
        cut = v * _residual_tolerance(x, self.tol)
        root = sqrt_psd(v * residual, cut)
        _, lam, root_r = reduced_root(x, a_fn, v, self.tol)
        w = torch.linalg.eigvalsh((residual + residual.T) / 2)
        stats["calls"] += 1
        stats["reduced"] += x.shape[1] > x.shape[0]
        stats["indefinite"] += bool(w.min() < -1e-8)
        scale = max(float(root.abs().max()), 1e-300)
        stats["worst_root"] = max(stats["worst_root"], float((root - root_r).abs().max()) / scale)
        stats["worst_count"] = max(stats["worst_count"], abs(int((w > cut).sum()) - len(lam)))
        return orig(self, x, parity, same, other, var, *rest, **kw)

    GaussianMatrix._apply_unit = unit
    cfg = ap.proxy(plan.SOURCE)
    model = ap.graph_model(cfg)
    group = "tok.weight"
    gen = torch.Generator().manual_seed(0)
    data = ap.data_law(model)
    batches = [kappa.probe(model.graph, model.shape.base, batch, cfg.seq, data, gen) for _ in range(2)]
    rules = {k: r if k == group else kappa.replace(r, lr=None) for k, r in model.rules.items()}
    try:
        kappa._run(model, group, rules, ADAM, tuple(cfg.betas), cfg.eps, virtual, 0, data, batches, None,
                   cfg.weight_decay)
        print("B: run finished")
    except kappa.LimitRefusal as e:
        print("B: run refused:", str(e)[:300])
    GaussianMatrix._apply_unit = orig
    print(f"B: batch {batch} virtual {virtual}: {stats['calls']} products ({stats['reduced']} with m > n, "
          f"{stats['indefinite']} with an indefinite residual); max relative |root_dense - root_reduced| "
          f"{stats['worst_root']:.3g}; max retained-count difference {stats['worst_count']}")


if __name__ == "__main__":
    part_a()
    part_a(n=40, m=120, s=12, seed=3)
    if len(sys.argv) > 1:
        part_b(int(sys.argv[1]), int(sys.argv[2]))
