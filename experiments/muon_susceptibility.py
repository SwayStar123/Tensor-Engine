"""Evidence for docs/research/adam_sde_theorem.md, Muon sections 5 and 6: the susceptibility J = E DPhi(G) of the
executed Newton-Schulz map Phi = `orthogonalise` under Gaussian noise G ~ N(0, Sigma) is not positive for every Sigma.

    python -m experiments.muon_susceptibility cert                       # section 5 enclosures of L(eps0), ~5 min
    python -m experiments.muon_susceptibility kgrid --draws 2000         # section 5 lambda_ts table (quick run)
    python -m experiments.muon_susceptibility kgrid --draws 8000 --eps0 1e-5
    python -m experiments.muon_susceptibility kgrid --draws 200000 --eps0 1e-5 --deltas 0.1,0.01 --pathwise
    python -m experiments.muon_susceptibility kron --draws 2000          # section 6 table (quick run)

`cert` is rigorous interval arithmetic (mpmath.iv) on the shipped quintic; `kgrid` and `kron` are Monte Carlo through
the shipped map.
Results are printed, nothing is written.
"""
from __future__ import annotations

import argparse
import math
from collections.abc import Iterator
from pathlib import Path
import sys

import numpy as np
import torch
from mpmath import iv
from scipy.integrate import quad
from scipy.special import exp1
from torch.func import jacrev, jvp, vmap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments._context import default_dtype
from tensor_engine.newton_schulz import NEWTON_SCHULZ, NEWTON_SCHULZ_STEPS, orthogonalise

A, B, C = NEWTON_SCHULZ
SQ2 = math.sqrt(2)


def p(s):
    return s * (A + s * s * (B + C * s * s))


def q_prime(x):
    """Derivative of q = p^(NEWTON_SCHULZ_STEPS) (the executed map on a singular value)."""
    s, d = x, 1.0
    for _ in range(NEWTON_SCHULZ_STEPS):
        d = d * (A + s * s * (3 * B + 5 * C * s * s))
        s = p(s)
    return d


# ---- cert: L(eps0) = E_g[q'(x)/(|g| + eps0)], x = |g|/(sqrt2 (|g| + eps0)), g ~ N(0, 1) ---------------------------
# By parts L = -int_0^inf q(x(u)) dW(u), W(u) = 2 sqrt2 phi(u)(u + eps0)/eps0 (q(x(0)) = 0, W(inf) = 0). On a piece
# where W is monotone, int q dW lies in [min q, max q] * dW; q's range on [xa, xb] is the range of p iterated
# (p is piecewise monotone, critical points S1 < S2). All bounds are mpmath interval arithmetic (iv, directed rounding)
# on float nodes; eps0 is a decimal string, enclosed exactly. Lean's `nsPoly_iterate`: q <= 121/100 on [0, 1].

def critical_points():
    """Intervals S1, S2 (p' = 0: p increases, decreases, increases), each with p at it."""
    a, b, c = (iv.mpf(t) for t in (A, B, C))
    root = iv.sqrt(9 * b * b - 20 * a * c)
    return [(s, p(s)) for s in (iv.sqrt((-3 * b - root) / (10 * c)), iv.sqrt((-3 * b + root) / (10 * c)))]


def prange(lo, hi, crit):
    """Enclosure (bottom, top) of p([lo, hi]): the endpoints, plus p(S1) / p(S2) when S1 / S2 may lie in [lo, hi]."""
    ends = p(iv.mpf(lo)), p(iv.mpf(hi))
    top, bottom = max(e.b for e in ends), min(e.a for e in ends)
    (s1, p1), (s2, p2) = crit
    if lo <= s1.b and hi >= s1.a:
        top = max(top, p1.b)
    if lo <= s2.b and hi >= s2.a:
        bottom = min(bottom, p2.a)
    return bottom, top


def qrange(lo, hi, crit):
    for _ in range(NEWTON_SCHULZ_STEPS):
        lo, hi = prange(lo, hi, crit)
    return lo, hi


def certificate(eps0: str, nx=100_000, nu=100_000, upper=8.0, split=0.01):
    """Rigorous enclosure (lo, hi) of L(eps0), as mpf, and the number of pieces. Pieces: nx uniform in x on u <= split
    (where x(u) is steep), nu uniform in u up to `upper`, and [ua, ub] around the maximum of W (the one non-monotone
    piece, bounded by qmax = sup q on x <= 1/sqrt2 times its total variation). The tail u > upper adds at most
    qmax W(upper)."""
    iv.prec = 100
    crit = critical_points()
    sq2 = iv.sqrt(2)
    qlo, qhi = qrange(0, (1 / sq2).b, crit)
    qmax = max((-qlo).b, qhi.b)
    e = iv.mpf(eps0)
    eps0 = float(eps0)
    wfun = lambda u: 2 / iv.sqrt(iv.pi) * iv.exp(-u * u / 2) * (u + e) / e          # W = 2 sqrt2 phi(u)(u + eps0)/eps0
    ustar = (-e + iv.sqrt(e * e + 4)) / 2                                           # W' = 0
    xc = split / (SQ2 * (split + eps0))
    xg = np.linspace(0, xc, nx + 1)
    u_x = SQ2 * eps0 * xg / (1 - SQ2 * xg)
    u_x[-1] = split
    ua, ub = np.nextafter(float(ustar.a), 0), np.nextafter(float(ustar.b), 9)
    us = np.unique(np.concatenate([u_x, np.linspace(split, upper, nu + 1)[1:], [ua, ub]]))
    nodes = [iv.mpf(float(u)) for u in us]
    weights = [wfun(u) for u in nodes]
    xs = [u / (sq2 * (u + e)) for u in nodes]
    total = iv.mpf(0)
    for i in range(len(us) - 1):
        qlo, qhi = qrange(xs[i].a, xs[i + 1].b, crit)
        if us[i] == ua:
            assert us[i + 1] == ub, "a node inside the maximum's enclosure"
            w = wfun(iv.mpf([ua, ub]))
            total += iv.mpf([-1, 1]) * qmax * 2 * (w.b - w.a)               # |int q dW| <= qmax TV <= 2 qmax osc W
        else:
            total += iv.mpf([qlo, qhi]) * (weights[i + 1] - weights[i])
    return (-total.b).a, (-total.a + qmax * weights[-1].b).b, len(us)


def quadrature(eps0, upper=12.0):
    """L(eps0) by adaptive quadrature of E[q'(x)/(|g| + eps0)] over u = |g|, split at every decade from eps0."""
    edges = [0.0] + [eps0 * 10.0 ** k for k in range(int(math.log10(upper / eps0)) + 1)] + [upper]
    edges = sorted(e for e in set(edges) if e <= upper)

    def integrand(u):
        return 2 * math.exp(-u * u / 2) / math.sqrt(2 * math.pi) * q_prime(u / (SQ2 * (u + eps0))) / (u + eps0)

    return sum(quad(integrand, a, b, limit=500, epsabs=1e-11, epsrel=1e-11)[0] for a, b in zip(edges, edges[1:]))


def run_cert(args):
    for eps0 in args.eps0:
        lo, hi, pieces = certificate(eps0, args.nx, args.nu)
        print(f"eps0={eps0}: L in [{float(lo):.6f}, {float(hi):.6f}]  quadrature {quadrature(float(eps0)):.6f}  "
              f"(pieces {pieces})", flush=True)


# ---- Monte Carlo through the shipped map -------------------------------------------------------------------------

BASIS = torch.tensor([[[1.0, 0], [0, -1]], [[0.0, 1], [1, 0]], [[0.0, 1], [-1, 0]]], dtype=torch.float64) / SQ2
IDENTITY = torch.eye(2, dtype=torch.float64).reshape(-1) / SQ2     # BASIS: traceless symmetric (2), antisymmetric


def jacobians(m: int, n: int, sroot, eps: float, draws: int, seed: int, chunk: int = 10000) -> Iterator[torch.Tensor]:
    """Chunks of per-sample Jacobians DPhi(G) (chunk, mn, mn), G = vec^-1(sroot z), z ~ N(0, I)."""
    gen = torch.Generator().manual_seed(seed)
    jac = vmap(jacrev(lambda v: orthogonalise(v.reshape(m, n), eps=eps).reshape(-1)))
    for start in range(0, draws, chunk):
        z = torch.randn(min(chunk, draws - start), m * n, generator=gen)
        yield jac(z @ sroot.T)


def ts_form(js):
    """Mean of the two diagonal entries <M, J M> of the traceless-symmetric plane (both unbiased for lambda_ts)."""
    md, mo = BASIS[0].reshape(-1), BASIS[1].reshape(-1)
    return 0.5 * (torch.einsum("i,nij,j->n", md, js, md) + torch.einsum("i,nij,j->n", mo, js, mo))


def kernel_grid(w, eps, s_nodes):
    """K(s, W) = <M, DPhi_eps(s I/sqrt2 + W) M>, averaged over the two traceless-symmetric directions."""
    f = lambda v: orthogonalise(v.reshape(2, 2), eps=eps).reshape(-1)
    forms = [vmap(lambda v, m=m: jvp(f, (v,), (m,))[1] @ m) for m in (BASIS[0].reshape(-1), BASIS[1].reshape(-1))]
    out = np.empty((w.shape[0], len(s_nodes)))
    for i, s in enumerate(s_nodes):
        g = w + float(s) * IDENTITY
        out[:, i] = (0.5 * (forms[0](g) + forms[1](g))).numpy()
    return out


def lambda_ts(k_grid, s_nodes, delta):
    """Per-draw estimates of lambda_ts: trapezoid over s against the weight 2 phi_{1/dp}(s)/sqrt(1+delta),
    dp = delta/(1+delta), the tail s > s_nodes[-1] closed by K = q'(1/sqrt2)/s."""
    dp = delta / (1 + delta)
    c = 2 / math.sqrt(2 * math.pi) / math.sqrt(1 + delta)
    weight = c * np.exp(-s_nodes ** 2 * dp / 2)
    a = s_nodes[-1] * math.sqrt(dp)
    return np.trapezoid(k_grid * weight, s_nodes, axis=1) + q_prime(1 / SQ2) * c * 0.5 * exp1(a * a / 2)


def run_kgrid(args):
    """lambda_ts(Sigma_delta), Sigma_delta = vec(I)vec(I)^T/2 + delta I_4 on 2x2, eps = eps0 (Frobenius rms 1 at
    delta = 0). Conditional reduction: G = t I/sqrt2 + sqrt(delta) W, t ~ N(0, 1+delta), W standard on the 3-d
    complement of I. By Phi_{c eps}(c G) = Phi_eps(G), DPhi(G) = DPhi_{eps/sqrt(delta)}(G/sqrt(delta))/sqrt(delta) with
    G/sqrt(delta) = s I/sqrt2 + W, s ~ N(0, 1/dp), so lambda_ts = E_W int_0^inf K(s, W) w(s) ds. eps0 = 0 is the exact
    limit (G = 0 has probability 0)."""
    fine = 2 if args.fine else 1
    s_nodes = np.concatenate([np.linspace(0, 20, 200 * fine + 1)[:-1], np.geomspace(20, 3000, 200 * fine)])
    gen = torch.Generator().manual_seed(11)
    w = torch.einsum("nk,kij->nij", torch.randn(args.draws, 3, generator=gen), BASIS).reshape(args.draws, 4)
    shared = kernel_grid(w, 0.0, s_nodes) if args.eps0 == 0 else None
    if shared is not None:
        i = len(s_nodes) - 1
        print(f"tail check: s K(s) at s = {s_nodes[i]:g} is {s_nodes[i] * shared[:, i].mean():.4f}, "
              f"q'(1/sqrt2) = {q_prime(1 / SQ2):.4f}")
    for delta in args.deltas:
        k = shared if shared is not None else kernel_grid(w, args.eps0 / math.sqrt(delta), s_nodes)
        est = lambda_ts(k, s_nodes, delta)
        print(f"delta={delta:g} kappa={(1 + delta) / delta:.3g} eps0={args.eps0:g}: "
              f"lambda_ts={est.mean():.4f}+-{est.std() / math.sqrt(args.draws):.4f}", flush=True)


def run_pathwise(args):
    """Check on the reduction: plain pathwise draws of E DPhi at Sigma_delta, no conditioning (heavy-tailed)."""
    for delta in args.deltas:
        extra = math.sqrt(1 + delta) - math.sqrt(delta)
        sroot = math.sqrt(delta) * torch.eye(4) + extra * torch.outer(IDENTITY, IDENTITY)
        per = torch.cat([ts_form(js) for js in jacobians(2, 2, sroot, args.eps0, args.draws, seed=3, chunk=20000)])
        se = per.std().item() / math.sqrt(args.draws)
        print(f"delta={delta:g}: pathwise lambda_ts={per.mean().item():.4f}+-{se:.4f}", flush=True)


# ---- kron: independent-entry Sigma (J is diagonal in the E_ij basis, j_ij = E dPhi_ij/dG_ij) ----------------------

def kron_rows(m, n, row, col):
    fmt = lambda v: "(" + ",".join(f"{x:g}" for x in v) + ")"
    variances = torch.outer(torch.tensor(row, dtype=torch.float64), torch.tensor(col, dtype=torch.float64))
    return (m, n), variances, f"{fmt(row)}x{fmt(col)}"


def diag_dominant(n, d):
    return (n, n), d * torch.ones(n, n) + (1 - d) * torch.eye(n), f"diag 1, off-diag {d:g}"


def kron_cases():
    cases = [kron_rows(2, 2, (1, a), (1, b)) for a in (1, 0.1, 0.01, 0.001) for b in (1, 0.1, 0.001)]
    cases += [diag_dominant(2, d) for d in (0.1, 0.01, 1e-4)] + [diag_dominant(3, d) for d in (0.01, 1e-4)]
    cases += [kron_rows(3, 3, (1, 1, a), (1, 1, 1)) for a in (0.01, 1e-4)]
    cases += [kron_rows(2, 3, (1, a), (1, b, b * b)) for a in (1, 0.01) for b in (1, 0.1)]
    return cases + [kron_rows(4, 4, (1,) * 4, (1,) * 4)]


def kron_row(m, n, variances, eps0, draws, seed=5):
    """(rms j_ij matrix, SE matrix, largest off-diagonal |mean J|, top-sample variance share of the minimising entry);
    eps = eps0 * rms, rms = ||Sigma||_tr^(1/2) the Frobenius rms of G."""
    rms = float(variances.sum().sqrt())
    sroot = torch.diag(variances.sqrt().reshape(-1))
    diag, total = [], 0
    for js in jacobians(m, n, sroot, eps0 * rms, draws, seed):
        diag.append(torch.diagonal(js, dim1=1, dim2=2))
        total = total + js.sum(0)
    diag = torch.cat(diag)
    mean_j = total / draws
    off = (mean_j - torch.diag(torch.diagonal(mean_j))).abs().max().item()
    mean = diag.mean(0)
    k = int(torch.argmin(mean))
    r = (diag[:, k] - mean[k]) ** 2
    share = (r.max() / r.sum()).item()           # Gaussian-like ~1e-4; large where the integrand is heavy-tailed
    return (mean * rms).reshape(m, n), (diag.std(0) / math.sqrt(draws) * rms).reshape(m, n), off * rms, share


def run_kron(args):
    print("| shape | V (entry variances) | min_ij rms*j_ij +- SE | at | max_ij | max abs off-diagonal | "
          "top-sample variance share |")
    print("|---|---|---|---|---|---|---|")
    for (m, n), variances, label in kron_cases():
        if args.only in label or args.only in f"{m}x{n}":
            mu, se, off, share = kron_row(m, n, variances, args.eps0, args.draws)
            k = int(torch.argmin(mu))
            print(f"| {m}x{n} | {label} | {mu.min().item():.4f} +- {se.reshape(-1)[k].item():.4f} | {divmod(k, n)} | "
                  f"{mu.max().item():.3f} | {off:.3f} | {share:.2f} |", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threads", type=int, default=2)
    sub = ap.add_subparsers(dest="command", required=True)
    cert = sub.add_parser("cert", help="rigorous interval enclosure of L(eps0) (section 5)")
    cert.add_argument("eps0", nargs="*", default=["1e-3", "1e-4", "1e-5", "1e-7"], help="decimal strings")
    cert.add_argument("--nx", type=int, default=100_000, help="pieces uniform in x on u <= 0.01")
    cert.add_argument("--nu", type=int, default=100_000, help="pieces uniform in u on [0.01, 8]")
    cert.set_defaults(run=run_cert)
    kgrid = sub.add_parser("kgrid", help="lambda_ts along Sigma_delta, conditional reduction (section 5)")
    kgrid.add_argument("--draws", type=int, default=50000)
    kgrid.add_argument("--eps0", type=float, default=0.0, help="0 is the exact eps -> 0 limit")
    kgrid.add_argument("--deltas", type=lambda t: [float(x) for x in t.split(",")],
                       default=[1e-1, 1e-2, 3e-3, 1e-3, 5e-4, 3e-4, 2e-4, 1.5e-4, 1e-4, 7e-5, 5e-5, 3e-5, 1e-5, 3e-6,
                                1e-6])
    kgrid.add_argument("--fine", action="store_true", help="twice the s-grid (quadrature-error check)")
    kgrid.add_argument("--pathwise", action="store_true", help="plain pathwise draws instead (check on the reduction)")
    kgrid.set_defaults(run=lambda a: run_pathwise(a) if a.pathwise else run_kgrid(a))
    kron = sub.add_parser("kron", help="independent-entry and Kronecker Sigma (section 6)")
    kron.add_argument("--draws", type=int, default=200000)
    kron.add_argument("--eps0", type=float, default=1e-6)
    kron.add_argument("--only", default="", help="substring of the row label or shape")
    kron.set_defaults(run=run_kron)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    with default_dtype(torch.float64):
        args.run(args)


if __name__ == "__main__":
    main()
