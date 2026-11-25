# Item 5(b),(c): Z2^Q >= |h^Q(X; C^+E, Delta)| at random sign corners of the boxes |Delta| <= e, |E| <= e,
# family by family and in total; and Z2^Q <= the norm-only bound (hence <= the bound on G).
import os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qcalc
torch.set_num_threads(1)
DT = torch.float64


def corr(T, gen, kind):
    if kind == 'generic':
        Y = torch.randn(T, T + 3, generator=gen, dtype=DT)
        C = Y @ Y.T
        s = C.diagonal().sqrt()
        return 0.7 * C / s[:, None] / s[None, :] + 0.3 * torch.eye(T, dtype=DT)
    if kind == 'smooth':                                   # positive, slowly decaying: strongly correlated positions
        i = torch.arange(T, dtype=DT)
        return 0.7 * torch.exp(-(i[:, None] - i[None, :]).abs() / T) + 0.3 * torch.eye(T, dtype=DT)
    return torch.eye(T, dtype=DT)


def ratio(h, Z):
    """max |h| / Z over the entries with Z > 1e-12; where Z <= 1e-12 (rows with a one-point softmax) h must vanish."""
    big = Z > 1e-12
    assert h.abs()[~big].max() < 1e-10 if (~big).any() else True
    return (h.abs()[big] / Z[big]).max().item()


def sign_corner(e, gen):
    s = torch.randint(0, 2, e.shape, generator=gen).to(DT) * 2 - 1
    s = torch.triu(s, 1)
    return (s + s.T) * e


def adversarial(q, k, C, e, r, Z, gen, targets, rounds):
    """Sign-corner ascent on |h^Q_uv(C + E, Delta)| for a few entries (u, v): h^Q is linear in E and quadratic in
    Delta, so each half-step moves to the corner given by the sign of the gradient.  Returns the max of |h|/Z2."""
    T = C.shape[0]
    cand = (Z > 1e-12).nonzero()
    best = 0.0
    for t in torch.randint(0, len(cand), (targets,), generator=gen):
        u, v = cand[t].tolist()
        Delta, E = sign_corner(e, gen), sign_corner(e, gen)
        for it in range(rounds):
            Delta.requires_grad_(True)
            E.requires_grad_(True)
            val = qcalc.h_Q(q, k, C + E, Delta, r)[u, v]
            gD, gE = torch.autograd.grad(val, (Delta, E))
            best = max(best, (val.abs() / Z[u, v]).item())
            sg = torch.sign(val.detach())
            step = lambda g: e * torch.where(sg * (g + g.T) >= 0, 1.0, -1.0)
            Delta, E = (step(gD), E.detach()) if it % 2 == 0 else (Delta.detach(), step(gE))
        best = max(best, (qcalc.h_Q(q, k, C + E, Delta, r)[u, v].abs() / Z[u, v]).item())
    return best


def run(r, D, H, nX, ncorner, seed, radius, kind, scale, tight):
    gen = torch.Generator().manual_seed(seed)
    T = 2 * r
    worst = torch.zeros(4)                 # max ratio |h| / Z2 for QQ, QK, Qd, total
    worst_norm = torch.zeros(4)            # max Z2 / norm-only bound, per family and for the head sum
    tight_le_fast = 0.0
    worst_G, nG, worst_adv = 0.0, 0, 0.0
    for _ in range(nX):
        C = corr(T, gen, kind)
        if radius == 'const':
            e = 0.05 * (1 - torch.eye(T, dtype=DT))
        else:
            e = torch.rand(T, T, generator=gen, dtype=DT) * 0.2
            e = torch.triu(e, 1)
            e = e + e.T
        L = torch.linalg.cholesky(C)
        q = L @ torch.randn(H, T, D, generator=gen, dtype=DT)
        k = L @ torch.randn(T, D, generator=gen, dtype=DT)
        if scale:                          # stress the inverse norms: rescale every vector by a factor in [0.3, 3]
            q = q * torch.exp((torch.rand(H, T, 1, generator=gen, dtype=DT) * 2 - 1) * 1.1)
            k = k * torch.exp((torch.rand(T, 1, generator=gen, dtype=DT) * 2 - 1) * 1.1)
        Zt = qcalc.Z2_Q_terms(q, k, C, e, r, tight)
        Z = Zt.sum(0).mean(0)
        nb = qcalc.norm_bound_terms(q, k, e, r)
        off = ~torch.eye(T, dtype=torch.bool)
        rn = [(Zt[i] / nb[i])[:, off].max().item() for i in range(3)] + [(Zt.sum(0) / nb.sum(0))[:, off].max().item()]
        worst_norm = torch.maximum(worst_norm, torch.tensor(rn))
        Zf, Ztt = (qcalc.Z2_Q_terms(q, k, C, e, r, False), Zt) if tight else (Zt, qcalc.Z2_Q_terms(q, k, C, e, r, True))
        tight_le_fast = max(tight_le_fast, (Ztt - Zf).max().item())
        rho = e.max().item()
        onG = bool(((q * q).sum(-1) >= D / 4).all() and ((k * k).sum(-1) >= D / 4).all())
        if onG:
            nG += 1
            c2 = qcalc.c2Q(D)
            worst_G = max(worst_G, (Zt.sum(0) / (rho**2 * (c2[0] + c2[1] * rho))).max().item())
        worst_adv = max(worst_adv, adversarial(q, k, C, e, r, Z, gen, *((1, 2) if D == 64 else (3, 4))))
        for _ in range(ncorner):
            Delta, E = sign_corner(e, gen), sign_corner(e, gen)
            ht = qcalc.h_Q_terms(q, k, C + E, Delta, r)
            ratios = [ratio(ht[i], Zt[i]) for i in range(3)]
            ratios.append(ratio(ht.sum(0).mean(0), Z))
            worst = torch.maximum(worst, torch.tensor(ratios))
            assert ht[:, :, ~off].abs().max() == 0
    print(f"r={r} D={D} H={H} C={kind:8s} e={radius:6s} rescaled={scale!s:5s} tight={tight!s:5s} draws={nX} corners={ncorner}: "
          f"max |h|/Z2  QQ {worst[0]:.4f}  QK {worst[1]:.4f}  Qd {worst[2]:.4f}  total {worst[3]:.4f}  adversarial total {worst_adv:.4f} | "
          f"max Z2/normbound  QQ {worst_norm[0]:.4f}  QK {worst_norm[1]:.4f}  Qd {worst_norm[2]:.4f}  total {worst_norm[3]:.4f} | "
          f"on G: {nG} draws, max_h Z2/(rho^2 (c2 + c3 rho)) {worst_G:.4f} | max(tight - fast) {tight_le_fast:.1e}", flush=True)
    assert tight_le_fast <= 1e-12
    return max(worst.max().item(), worst_norm.max().item(), worst_G, worst_adv)


if __name__ == "__main__":
    t0 = time.time()
    w = 0.0
    seed = 0
    for tight in (False, True):
        for (r, D, H) in [(3, 4, 2), (4, 6, 2), (4, 16, 2), (8, 64, 2)]:
            for kind in ('generic', 'smooth', 'identity'):
                for radius in ('random', 'const'):
                    for scale in (False, True):
                        seed += 1
                        nX = 2 if D == 64 else 12
                        w = max(w, run(r, D, H, nX, 3 if D == 64 else 5, seed, radius, kind, scale, tight))
    print(f"overall max ratio {w:.4f}, minus one: {w - 1:.2e}  (must be <= 1 up to rounding)   [{time.time() - t0:.0f}s]")
    print("PASS" if w <= 1 + 1e-9 else "FAIL")
