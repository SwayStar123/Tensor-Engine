# Items 5(b), 5(c): Z2_K >= |h_K(X; C', Delta)| at corners of the boxes, and the norm-only (pathwise) bound of Z2_K.
# Corners: Delta = sigma o e and C' = C^ + sigma' o e with random symmetric signs, the uniform corners +-e, signs
# aligned with one row's Gram <g_ua, g_ub>, and interior points. X ranges over Gaussian draws at C^, keys rescaled to
# small and large norms, and queries aligned with a key (peaked softmax). The claims are pointwise in X.
import math
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import kcalc  # noqa: E402

torch.set_num_threads(1)
dd = torch.float64


def sym_signs(T, g):
    s = torch.sign(torch.randn(T, T, generator=g, dtype=dd)).triu(1)
    return s + s.T


def random_corr(T, g, floor):
    B = torch.randn(T, T + 2, generator=g, dtype=dd)
    C = B @ B.T
    d = C.diagonal().sqrt()
    return (1 - floor) * C / d[:, None] / d[None, :] + floor * torch.eye(T, dtype=dd)


def draw(r, D, H, g, mode):
    T = 2 * r
    C = random_corr(T, g, 0.2)
    Lc = torch.linalg.cholesky(C)
    k = Lc @ torch.randn(T, D, generator=g, dtype=dd)
    q = Lc @ torch.randn(H, T, D, generator=g, dtype=dd)
    if mode == 'norms':                                    # keys of very different norms (some far below the event G)
        k = k * torch.exp(1.5 * torch.randn(T, 1, generator=g, dtype=dd))
    if mode == 'peaked':                                   # each query nearly aligned with one key of its row
        R = kcalc.rot_mats(r, D)
        tgt = (torch.arange(T) // r) * r + torch.randint(0, r, (T,), generator=g)
        aligned = torch.einsum('uji,uj->ui', R, torch.einsum('uij,uj->ui', R[tgt], k[tgt]))   # R_u^T R_a k_a
        q = aligned[None] + 0.3 * q
    return q, k, C


def R2(k, r):
    """R2[u,v] = max of r_x r_y over x != y in row(u) + row(v); Rs[u,v] = max r_x^2 there. r_x = sqrt(D)/|k_x|."""
    T, D = k.shape
    rr = math.sqrt(D) / k.norm(dim=-1)
    rows = [rr[i * r:(i + 1) * r] for i in range(T // r)]
    out2, outs = torch.zeros(T, T, dtype=dd), torch.zeros(T, T, dtype=dd)
    for i in range(T // r):
        for j in range(T // r):
            top = torch.sort(rows[i] if i == j else torch.cat([rows[i], rows[j]]), descending=True).values
            out2[i * r:(i + 1) * r, j * r:(j + 1) * r] = top[0] * top[1]
            outs[i * r:(i + 1) * r, j * r:(j + 1) * r] = top[0]**2
    return out2, outs


def run(r, D, H, ninst, seed, label):
    g = torch.Generator().manual_seed(seed)
    T = 2 * r
    off = 1 - torch.eye(T, dtype=dd)
    stats = dict(ratio_rho=0.0, ratio_entry=0.0, viol=0, cases=0, path2=0.0, pathS=0.0, entry_over_rho=0.0,
                 onG=0, pathG=0.0)
    for it in range(ninst):
        mode = ('gauss', 'norms', 'peaked')[it % 3]
        q, k, C = draw(r, D, H, g, mode)
        rho = (0.01, 0.1, 1.0)[(it // 3) % 3]
        e = rho * off if it % 2 == 0 else rho * (lambda u: (u + u.T) / 2)(torch.rand(T, T, generator=g, dtype=dd)) * off
        rho = e.max().item()
        Zr = kcalc.Z2_K(q, k, C, e, r, widen='rho')
        Ze = kcalc.Z2_K(q, k, C, e, r, widen='entry')
        stats['entry_over_rho'] = max(stats['entry_over_rho'], (Ze / Zr.clamp_min(1e-300)).max().item())
        geo = kcalc.geometry(q[0], k, kcalc.rot_mats(r, D), kcalc.causal_mask(r))
        aligned = torch.sign(torch.einsum('ai,bi->ab', geo['g'][T - 1], geo['g'][T - 1])) * off
        corners = [(sym_signs(T, g), sym_signs(T, g)) for _ in range(6)]
        corners += [(off, off), (off, -off), (-off, off), (-off, -off), (aligned, off), (aligned, -off),
                    (aligned, sym_signs(T, g)), (-aligned, sym_signs(T, g)),
                    ((2 * torch.rand(T, T, generator=g, dtype=dd) - 1).triu(1), (2 * torch.rand(T, T, generator=g, dtype=dd) - 1).triu(1))]
        for sd, sc in corners:
            sd, sc = (sd.triu(1) + sd.triu(1).T), (sc.triu(1) + sc.triu(1).T)
            h = kcalc.h_K(q, k, C + sc * e, sd * e, r).abs()
            for name, Z in (('ratio_rho', Zr), ('ratio_entry', Ze)):
                ok = Z > 0
                assert (h[~ok] == 0).all()
                stats[name] = max(stats[name], (h[ok] / Z[ok]).max().item())
                stats['viol'] += int((h > Z * (1 + 1e-12) + 1e-300).sum())
            stats['cases'] += 1
        p2, ps = R2(k, r)
        b2, bs = kcalc.pathwise_bound(rho, p2.sqrt(), D), kcalc.pathwise_bound(rho, ps.sqrt(), D)
        stats['path2'] = max(stats['path2'], (Zr / b2).max().item())
        stats['pathS'] = max(stats['pathS'], (Zr / bs).max().item())
        if (k.norm(dim=-1)**2 >= D / 4).all():             # the event G for the keys: every r_a <= 2
            stats['onG'] += 1
            stats['pathG'] = max(stats['pathG'], (Zr / kcalc.pathwise_bound(rho, 2.0, D)).max().item())
    print(f"{label}: r={r} D={D} H={H}, {ninst} draws x {stats['cases'] // ninst} corners: "
          f"max |h_K|/Z2_K = {stats['ratio_rho']:.4f} (widen rho), {stats['ratio_entry']:.4f} (widen entry), "
          f"violations {stats['viol']}; max Z2_K(entry)/Z2_K(rho) = {stats['entry_over_rho']:.4f}")
    print(f"    pathwise: max Z2_K / bound(R2) = {stats['path2']:.4f}, max Z2_K / bound(R*) = {stats['pathS']:.4f}; "
          f"draws in G: {stats['onG']}, there max Z2_K / bound(R=2) = {stats['pathG']:.4f}")
    return stats


if __name__ == "__main__":
    a0, a1 = kcalc.path_consts(64)
    print(f"D=64: Z2_K <= rho^2 R^4 ({a0:.6f} + {a1:.6f} rho) + 16 rho^2 R^2; "
          f"on G (R <= 2): Z2_K <= {16 * a0 + 64:.4f} rho^2 + {16 * a1:.4f} rho^3")
    tot = 0
    tot += run(3, 4, 2, 90, 101, "small")['viol']
    tot += run(4, 6, 2, 90, 102, "small")['viol']
    tot += run(4, 16, 3, 60, 103, "medium")['viol']
    tot += run(8, 64, 4, 36, 104, "reference width")['viol']
    print("total violations:", tot)
