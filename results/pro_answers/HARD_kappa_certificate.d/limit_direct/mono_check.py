"""Is the attention kernel map entrywise monotone? Signed Price form of D Att(C)[e_ab + e_ba] at the Gram after the
first block of pattern (15, 0) (runs/test_state.pt), for a few within-row and cross-row input entries. Numerical."""
import sys
import torch
sys.path.insert(0, "/home/user/Tensor-Engine")
import ld

torch.set_num_threads(1)
c = ld.normalise(torch.load("runs/test_state.pt")["k"])
n = int(sys.argv[1])
for a, b in ((3, 7), (10, 11), (32 + 20, 5), (32 + 15, 0)):
    d = torch.zeros(ld.T, ld.T, dtype=torch.float64)
    d[a, b] = d[b, a] = 1.0
    mean, var, _, parts = ld.lipschitz_bound(c, d, 0.0, n, torch.Generator().manual_seed(3), signed=True)
    se = (var / n).sqrt()
    zs = mean / se.clamp_min(1e-300)
    neg = (zs < -4) & (se > 0)
    u, v = divmod(int(zs.argmin()), ld.T)
    print(f"input ({a}, {b}), C_ab = {c[a, b]:.4f}: sum of D Att entries {mean.sum():.4f} (explicit {parts[0].sum():.4f},"
          f" q {parts[1].sum():.4f}, k {parts[2].sum():.4f}); sum |.| = {mean.abs().sum():.4f};"
          f" entries below -4 se: {int(neg.sum())}; most negative: ({u}, {v}) = {mean[u, v]:.3e} +- {se[u, v]:.1e}"
          f" (explicit part there {parts[0][u, v]:.3e})", flush=True)
