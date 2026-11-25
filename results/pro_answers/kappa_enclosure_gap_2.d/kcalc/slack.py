# Diagnostic (NUMERICAL, not used by any proof): how far is the degree-2 part of Z2_K above the pointwise supremum
# of |h_K(X; C^, Delta)| over the sign corners Delta = rho * sigma? h_K(X; C^, .) is a quadratic form in the entries
# of Delta; its matrix is taken by autograd through kcalc.h_K and maximised over sigma in {+-1}^n by 1-flip local
# search from random starts (a lower bound of the supremum). Entry (u, v) = (7, 7) (largest E Z2_K), sizes.py setting.
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import kcalc  # noqa: E402

torch.set_num_threads(1)
dd = torch.float64
r, D, H, N = 8, 64, 4, 24
T = 2 * r
t = torch.arange(T)
pos, row = (t % r).double(), t // r
kern = torch.exp(-(pos[:, None] - pos[None, :]).abs() / 4) * torch.where(row[:, None] == row[None, :], 1.0, 0.5)
C = 0.3 * torch.eye(T, dtype=dd) + 0.7 * kern
off = 1 - torch.eye(T, dtype=dd)
iu = torch.triu_indices(r, r, 1)                     # pairs inside row 0: the only entries of Delta that F_77 sees


def local_max(Q, g, starts=300):
    """max over sigma in {+-1}^n of |sigma^T Q sigma| / 2, by 1-flip ascent on both signs."""
    best = 0.0
    n = Q.shape[0]
    Qo = Q - torch.diag(Q.diagonal())
    for sign in (1.0, -1.0):
        for _ in range(starts):
            s = torch.sign(torch.randn(n, generator=g, dtype=dd))
            while True:
                gain = -2 * sign * s * (Qo @ s)             # change of sign * s^T Q s / 2 * 2 when flipping one entry
                i = torch.argmax(gain)
                if gain[i] <= 1e-14:
                    break
                s[i] = -s[i]
            best = max(best, (sign * (s @ Q @ s) / 2).item())
    return best


def brute_max(Q):
    """Exact max over sigma in {+-1}^n of |sigma^T Q sigma| / 2 (n = 28: 2^27 sign vectors up to a global sign)."""
    n, best, chunk = Q.shape[0], 0.0, 1 << 18
    bits = torch.arange(n - 1)
    for start in range(0, 1 << (n - 1), chunk):
        idx = torch.arange(start, start + chunk)
        s = torch.ones(chunk, n, dtype=dd)
        s[:, 1:] = 1 - 2 * ((idx[:, None] >> bits[None, :]) & 1).to(dd)
        best = max(best, ((s @ Q) * s).sum(-1).abs().max().item() / 2)
    return best


if __name__ == "__main__":
    g = torch.Generator().manual_seed(7)
    Lc = torch.linalg.cholesky(C)
    u = v = r - 1
    rows = []
    for i in range(N):
        k = Lc @ torch.randn(T, D, generator=g, dtype=dd)
        q = Lc @ torch.randn(H, T, D, generator=g, dtype=dd)

        def f(theta):
            delta = torch.zeros(T, T, dtype=dd).index_put((iu[0], iu[1]), theta)
            return kcalc.h_K(q, k, C, delta + delta.T, r)[u, v]
        Q = torch.autograd.functional.hessian(f, torch.zeros(iu.shape[1], dtype=dd))
        sig = torch.sign(torch.randn(iu.shape[1], generator=g, dtype=dd))
        assert abs(f(sig).item() - (sig @ Q @ sig).item() / 2) < 1e-10      # h is exactly this quadratic form
        sup = local_max(Q, g)
        if i < 2:
            print(f"draw {i}: local search {sup:.6f}, exhaustive maximum over the 2^27 corners {brute_max(Q):.6f}", flush=True)
        z2r = kcalc.Z2_K(q, k, C, off, r, widen='rho', parts=True)[0][u, v].item()
        z2e = kcalc.Z2_K(q, k, C, off, r, widen='entry', parts=True)[0][u, v].item()
        rows.append((sup, abs(f(sig).item()), abs(f(torch.ones_like(sig)).item()), z2r, z2e))
    R = torch.tensor(rows)
    m = R.mean(0)
    print(f"entry (7,7), N={N} draws, rho = 1 scale (everything is / rho^2), C' = C^:")
    print(f"  mean over draws: max_sigma |h_K| (local search) {m[0]:.4f}; |h_K| at a random corner {m[1]:.4f}; at Delta = rho(1-I) {m[2]:.4f}")
    print(f"  mean degree-2 part of Z2_K: {m[3]:.4f} (widen rho), {m[4]:.4f} (widen entry)")
    print(f"  per-draw ratio max_sigma |h_K| / Z2_K(deg 2): widen rho mean {(R[:, 0] / R[:, 3]).mean():.4f} max {(R[:, 0] / R[:, 3]).max():.4f}; "
          f"widen entry mean {(R[:, 0] / R[:, 4]).mean():.4f} max {(R[:, 0] / R[:, 4]).max():.4f}")
