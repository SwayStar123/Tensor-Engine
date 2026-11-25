# Item 5(d): typical sizes of Z2_K at D = 64, 4 heads, two rows of r = 8, a smooth PD correlation, e = rho off-diagonal.
# With e = rho (1 - I), Z2_K = rho^2 z2 + rho^3 z3 exactly (z2: degree-2 part at C^, z3: widening part), so one pass at
# rho = 1 gives every rho. For scale: |h_K| / rho^2 at C' = C^ for Delta = rho * (random signs) and Delta = rho (1 - I).
import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import kcalc  # noqa: E402

torch.set_num_threads(1)
dd = torch.float64
r, D, H, N = 8, 64, 4, 300
T = 2 * r
t = torch.arange(T)
pos, row = (t % r).double(), t // r
kern = torch.exp(-(pos[:, None] - pos[None, :]).abs() / 4) * torch.where(row[:, None] == row[None, :], 1.0, 0.5)
C = 0.3 * torch.eye(T, dtype=dd) + 0.7 * kern
off = 1 - torch.eye(T, dtype=dd)


def stat(x, name, sel):
    """x (N, T, T): mean and sd error of the entry mean, and the largest entry mean, over the entries `sel`."""
    m, se = x.mean(0), x.std(0) / x.shape[0]**0.5
    i = torch.argmax(m * sel)
    print(f"  {name:<46s} entry-mean {m[sel].mean().item():9.4f}   max entry {m.flatten()[i].item():9.4f} "
          f"+- {se.flatten()[i].item():.4f} at (u,v)=({i.item() // T},{i.item() % T})")


if __name__ == "__main__":
    print(f"r={r} D={D} H={H} N={N}; lambda_min(C^)={torch.linalg.eigvalsh(C).min().item():.4f}, "
          f"off-diagonal C^ in [{(C + 9 * torch.eye(T)).min().item():.3f}, {(C * off).max().item():.3f}]")
    g = torch.Generator().manual_seed(2026)
    Lc = torch.linalg.cholesky(C)
    R, mask, blocks = kcalc.rot_mats(r, D), kcalc.causal_mask(r), kcalc.row_blocks(r)
    acc = {key: [] for key in ('z2r', 'z3r', 'z2e', 'z3e', 'L2', 'L1', 'hrand', 'hunif', 'Rs2')}
    for i in range(N):
        k = Lc @ torch.randn(T, D, generator=g, dtype=dd)
        q = Lc @ torch.randn(H, T, D, generator=g, dtype=dd)
        for w in 're':
            z2, z3 = kcalc.Z2_K(q, k, C, off, r, widen={'r': 'rho', 'e': 'entry'}[w], parts=True)
            acc['z2' + w].append(z2)
            acc['z3' + w].append(z3)
        # split of z2 (widen rho): |.|-form of (L^k)^2 F at C^, and of 2 L^k F(Delta)
        def forms(P, Q, I, J):
            m, n = kcalc._forms(P, Q, C[I][:, J])
            return m.abs(), n.abs(), *kcalc._widths(P, Q, off[I][:, J], 1.0, 'rho')
        res = [kcalc._head(kcalc.geometry(qh, k, R, mask), off, blocks, forms, True) for qh in q]
        acc['L2'].append(sum(x[0] for x in res) / H)
        acc['L1'].append(2 * sum(x[1] for x in res) / H)
        s = torch.sign(torch.randn(T, T, generator=g, dtype=dd)).triu(1)
        acc['hrand'].append(kcalc.h_K(q, k, C, s + s.T, r).abs())
        acc['hunif'].append(kcalc.h_K(q, k, C, off, r).abs())
        acc['Rs2'].append((D / (k * k).sum(-1)).max())
    acc = {key: torch.stack(val) for key, val in acc.items()}
    sel = torch.ones(T, T, dtype=torch.bool)
    assert torch.allclose(acc['z2r'], acc['L2'] + acc['L1'])
    print("all entries (u, v); per-sample quantities are divided by the stated power of rho")
    stat(acc['z2r'], "E z2 = E Z2_K(deg 2)/rho^2   [widen rho]", sel)
    stat(acc['L2'], "   of which |.|-form of (L^k)^2 F(C^)", sel)
    stat(acc['L1'], "   of which bound of 2 L^k F(Delta)", sel)
    stat(acc['z3r'], "E z3 = E Z2_K(widening)/rho^3 [widen rho]", sel)
    stat(acc['z2e'], "E z2                          [widen entry]", sel)
    stat(acc['z3e'], "E z3                          [widen entry]", sel)
    stat(acc['hrand'], "E |h_K(C^, rho * signs)|/rho^2", sel)
    stat(acc['hunif'], "E |h_K(C^, rho (1 - I))|/rho^2", sel)
    for rho in (0.01, 0.03, 0.1):
        for w, nm in (('r', 'rho'), ('e', 'entry')):
            Z = acc['z2' + w] + rho * acc['z3' + w]
            m1, m2 = Z.mean(0), (Z**2).mean(0).sqrt()
            print(f"  rho={rho:<5} widen {nm:<5}: E Z2_K/rho^2 entry-mean {m1.mean().item():8.4f} max {m1.max().item():8.4f};  "
                  f"sqrt(E Z2_K^2)/rho^2 entry-mean {m2.mean().item():8.4f} max {m2.max().item():8.4f};  "
                  f"max over samples and entries {Z.max().item():8.4f}")
    a0, a1 = kcalc.path_consts(D)
    Rs2 = acc['Rs2']
    print(f"R*^2 = max_t 64/|k_t|^2 over the 16 positions: mean {Rs2.mean().item():.4f}, max {Rs2.max().item():.4f}; "
          f"norm-only bound at the mean R*: rho^2 * {a0 * Rs2.mean().item()**2 + 16 * Rs2.mean().item():.2f} "
          f"+ rho^3 * {a1 * Rs2.mean().item()**2:.2f}")
    # cost (single thread): one sample, 4 heads
    for rr in (8, 32):
        TT = 2 * rr
        tt = torch.arange(TT)
        kern = torch.exp(-((tt % rr)[:, None] - (tt % rr)[None, :]).abs() / (rr / 2)) * torch.where((tt // rr)[:, None] == (tt // rr)[None, :], 1.0, 0.5)
        CC = 0.3 * torch.eye(TT, dtype=dd) + 0.7 * kern
        Lc = torch.linalg.cholesky(CC)
        k, q = Lc @ torch.randn(TT, D, generator=g, dtype=dd), Lc @ torch.randn(H, TT, D, generator=g, dtype=dd)
        ee = 1 - torch.eye(TT, dtype=dd)
        t0 = time.time()
        hh = kcalc.h_K(q, k, CC, ee, rr)
        t1 = time.time()
        z2, z3 = kcalc.Z2_K(q, k, CC, ee, rr, parts=True)
        t2 = time.time()
        zz = kcalc.Z2_K(q, k, CC, ee, rr)
        t3 = time.time()
        assert torch.allclose(zz, z2 + z3)
        print(f"cost r={rr} (T={TT}), H=4: h_K {t1 - t0:.2f} s, Z2_K {t3 - t2:.2f} s (parts=True {t2 - t1:.2f} s); this sample: "
              f"entry-mean z2 {z2.mean().item():.3f}, z3 {z3.mean().item():.3f}, max entry z2 {z2.max().item():.3f}, z3 {z3.max().item():.3f}, "
              f"|h_K(C^, 1 - I)| entry-mean {hh.abs().mean().item():.4f}")
