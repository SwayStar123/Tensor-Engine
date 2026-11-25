"""(1) zlit.Z_entry vs refnum/zsampler.Z_gap1 at full size (rows of 32, D = 64, 4 heads), identical samples.
(2) zlit.rotate vs the engine's rotary.
(3) Lemma D: sum_a omega_a |grad_a Z| (autograd) <= the pathwise bound, on random and adversarial inputs
    (omega arbitrary nonnegative weights; includes points far outside G). Reports the max ratio (must be <= 1).
(4) Lemma g: |d/dt P_k y / |k|| <= (2/sqrt 3) |y| |delta| / |k|^2, random search for the max ratio.
(5) the closed form of Z_11 at rows of 2.  (6) alpha < 1 does not imply the entrywise Neumann hypothesis.
(7) tail probabilities and Theorem T's constants."""
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "refnum"))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, *[".."] * 4)))
import zlit  # noqa: E402

torch.set_num_threads(1)
DT = torch.float64


def corr(T, gen, mix=0.6, floor=0.3):
    x = torch.randn(T, 3 * T, generator=gen, dtype=DT) + mix * torch.randn(1, 3 * T, generator=gen, dtype=DT)
    C = x @ x.T
    d = C.diagonal().sqrt()
    C = C / d[:, None] / d[None, :]
    return (1 - floor) * C + floor * torch.eye(T, dtype=DT)


def radii(T, gen, rho, dense=1.0):
    e = torch.rand(T, T, generator=gen, dtype=DT) * (torch.rand(T, T, generator=gen) < dense)
    e = torch.maximum(e, e.T)
    e.fill_diagonal_(0)
    return e * rho / e.max()


def full_size():
    import zsampler as zs
    from tensor_engine.primitives.rope import rotary
    g = torch.Generator().manual_seed(1)
    C = corr(64, g)
    e = radii(64, g, 3e-3)
    q, k = zs.sample_X(C, 2, torch.Generator().manual_seed(3))
    ref = zs.Z_gap1(zs.Z_parts(q, k, C, e))
    worst = 0.0
    for (u, v) in [(31, 31), (5, 20), (20, 5), (7, 40), (63, 33), (0, 0), (0, 17), (32, 1), (13, 13)]:
        mine = zlit.Z_entry(q, k, C, e, u, v, 32)
        worst = max(worst, ((mine - ref[:, u, v]).abs() / ref[:, u, v].abs().clamp_min(1e-30)).max().item())
    print(f"(1) full size, 9 entries x 2 samples: max rel |Z_zlit - Z_gap1(zsampler)| = {worst:.2e}")
    x = torch.randn(3, 32, 1, 64, generator=g, dtype=DT)
    mine = zlit.rotate(x[:, :, 0], zlit.angles(32, 64)[:32])
    print(f"(2) rotate vs engine rotary: {(mine - rotary(x)[:, :, 0]).abs().max():.2e}; inverse: "
          f"{(zlit.rotate(x[:, :, 0], zlit.angles(32, 64)[:32], True) - rotary(x, inverse=True)[:, :, 0]).abs().max():.2e}")


def lemma_d():
    g = torch.Generator().manual_seed(7)
    worst_k = worst_q = 0.0
    count = 0
    for (r, D, H) in [(2, 4, 1), (3, 8, 2), (4, 16, 1), (4, 16, 4), (8, 64, 4), (6, 32, 3)]:
        T = 2 * r
        for trial in range(6):
            C = corr(T, g, floor=[0.3, 0.05, 1e-3][trial % 3])
            rho = [1e-3, 0.05, 0.5][trial % 3] if trial < 3 else [0.2, 1e-2, 1.0][trial % 3]
            e = radii(T, g, rho, dense=[1.0, 0.3][trial % 2])
            n = 64
            q, k = zlit.sample(C, n, H, D, g)
            # scale positions at random so that points far from G (small and large norms) are covered
            q = q * torch.exp(1.5 * torch.randn(n, H, T, 1, generator=g, dtype=DT))
            k = k * torch.exp(1.5 * torch.randn(n, T, 1, generator=g, dtype=DT))
            if trial % 2:                      # near-duplicate keys: small score spread, larger weights
                k[:, 1:] = 0.9 * k[:, :1] + 0.1 * k[:, 1:]
            om_k = torch.rand(n, T, generator=g, dtype=DT) ** 4
            om_q = torch.rand(n, H, T, generator=g, dtype=DT) ** 4
            pairs = [(r - 1, r - 1), (r - 1, T - 1), (1, r - 1), (T - 1, r), (0, 1), (r, 0), (1, 1), (r + 1, 1)]
            for (u, v) in pairs:
                _, gq, gk = zlit.grads(q, k, C, e, u, v, r)
                lk = (om_k * gk.norm(dim=-1)).sum(-1)
                lq = (om_q * gq.norm(dim=-1)).sum((-1, -2))
                bk, bq = zlit.lemma_d_bounds(q, k, e, u, v, r, om_k, om_q)
                worst_k = max(worst_k, (lk / bk.clamp_min(1e-300)).max().item())
                worst_q = max(worst_q, (lq / bq.clamp_min(1e-300)).max().item())
                count += n
    print(f"(3) Lemma D on {count} (sample, entry) points: max sum_a om_a|grad_k Z| / bound = {worst_k:.4f}, "
          f"max sum om|grad_q Z| / bound = {worst_q:.4f}  (both must be <= 1)")


def prop_g():
    g = torch.Generator().manual_seed(11)
    worst = 0.0
    for D in (2, 3, 8, 64):
        k = torch.randn(200000, D, generator=g, dtype=DT)
        y = torch.randn(200000, D, generator=g, dtype=DT)
        d = torch.randn(200000, D, generator=g, dtype=DT)
        # bias towards the extremal configuration: delta, y in the plane of k and one normal
        y[::2, 2:] = 0
        d[::2, 2:] = 0
        k[::2, 1:] = 0
        k = k.requires_grad_(True)
        kn = k.norm(dim=-1, keepdim=True)
        kh = k / kn
        f = (y - kh * (kh * y).sum(-1, keepdim=True)) / kn
        import torch.autograd.forward_ad as fw
        with fw.dual_level():
            kd = fw.make_dual(k.detach(), d)
            knd = kd.norm(dim=-1, keepdim=True)
            khd = kd / knd
            fd = fw.unpack_dual((y - khd * (khd * y).sum(-1, keepdim=True)) / knd).tangent
        ratio = fd.norm(dim=-1) * k.detach().norm(dim=-1) ** 2 / (y.norm(dim=-1) * d.norm(dim=-1))
        worst = max(worst, ratio.max().item())
    print(f"(4) max |d(P_k y/|k|)| |k|^2 / (|y||delta|) over 8e5 draws = {worst:.6f}  (bound 2/sqrt3 = {2 / math.sqrt(3):.6f})")


def closed_form():
    """Rows of 2, entry (1,1): Z_11 = (2/H) sum_h e_01 s(1-s) [2 + (1 - C_01 + 12 rho) |<g_10, g_11>|], s = A_11."""
    g = torch.Generator().manual_seed(13)
    worst = 0.0
    for (D, H) in [(4, 1), (16, 3), (64, 4)]:
        C = corr(4, g)
        e = radii(4, g, 0.07)
        q, k = zlit.sample(C, 50, H, D, g)
        A, gv, _, _ = zlit.row(q, k, 1, 2)
        s = A[:, :, 1]
        gam = (gv[:, :, 0] * gv[:, :, 1]).sum(-1)
        cf = (2 * e[0, 1] * s * (1 - s) * (2 + (1 - C[0, 1] + 12 * e.max()) * gam.abs())).mean(1)
        worst = max(worst, ((cf - zlit.Z_entry(q, k, C, e, 1, 1, 2)).abs() / cf).max().item())
    print(f"(5) rows of 2, entry (1,1): max rel |closed form - Z| = {worst:.2e}")


def neumann_example():
    """alpha < 1 does not imply spectral radius(e |C^-1|) < 1 (the entrywise Neumann majorant's hypothesis)."""
    g = torch.Generator().manual_seed(0)
    best = (0.0, None)
    for T in (3, 4, 6, 8):
        for _ in range(2000):
            m = int(torch.randint(1, T + 1, (1,), generator=g))
            x = torch.randn(T, m, generator=g, dtype=DT)
            C = x @ x.T + 10 ** (-2 * torch.rand(1, generator=g).item()) * m * torch.eye(T, dtype=DT)
            d = C.diagonal().sqrt()
            C = C / d[:, None] / d[None, :]
            lam = torch.linalg.eigvalsh(C)[0].item()
            e = 1 - torch.eye(T, dtype=DT)
            e = e / e.norm() * lam                                    # alpha = 1
            rad = torch.linalg.eigvals(e @ torch.linalg.inv(C).abs()).abs().max().item()
            if rad > best[0]:
                best = (rad, T, lam)
    print(f"(6) e = (alpha lambda_min / |1 1^T - I|_F)(1 1^T - I): max over seeded search of spectral radius(e |C^-1|) / alpha"
          f" = {best[0]:.4f} (T = {best[1]}, lambda_min = {best[2]:.4f}); so the radius exceeds 1 for alpha > {1 / best[0]:.4f}")


def constants():
    """Tail probabilities of G_Lambda and Theorem T's pathwise constant c2(C^) at the reference states."""
    import mpmath as mp
    mp.mp.dps = 30
    lo = mp.gammainc(32, 0, 8, regularized=True)
    hi = mp.gammainc(32, 88, mp.inf, regularized=True)
    print(f"(7) P(chi2_64 < 16) = {mp.nstr(lo, 6)}, P(chi2_64 > 176) = {mp.nstr(hi, 6)}, 320 * (sum) = {mp.nstr(320 * (lo + hi), 4)}")
    cg = 2 / math.sqrt(3)
    print(f"    on G (D = 64, H = 4): k: {(204 + 8 * cg) / 2:.3f} + {(260 + 24 * cg) / 2:.3f} rho; q: {(52 + cg) / 4:.3f} + {(70 + cg) / 4:.3f} rho")
    for layer in (1, 2, 3):
        st = torch.load(os.path.join(HERE, "..", "refnum", f"state_ld_l{layer}.pt"), weights_only=False)
        C, e = st["C"].to(DT), st["e"].to(DT)
        C = (C + C.T) / 2
        e = torch.maximum(e, e.T)
        e.fill_diagonal_(0)
        lam = torch.linalg.eigvalsh(C)[0].item()
        rho, alpha, T = e.max().item(), e.norm().item() / lam, C.shape[0]
        N = torch.linalg.inv(C).abs().sum().item() + alpha / (1 - alpha) * math.sqrt(T * (T - 1)) / lam
        c2 = 286.4 * math.sqrt(176) * N
        print(f"    layer {layer}: N(C^, alpha) = {N:.1f}, c2(C^) = {c2:.3e}, c2 rho^2 (1 + rho) = {c2 * rho ** 2 * (1 + rho):.3f}")


if __name__ == "__main__":
    full_size()
    lemma_d()
    prop_g()
    closed_form()
    neumann_example()
    constants()
