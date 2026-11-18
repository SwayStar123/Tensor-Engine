"""P130's proved counterexamples and formulas, executed (exact rationals where the claim is exact; the scans run through
the shipped `torch_ops.delta_rule`). Each block prints the claim's numbers and a wrong-variant control."""
import math
from fractions import Fraction as Fr

import numpy as np
import torch

from common import sys  # noqa: F401  (puts DEMO_TREE on the path)
from tensor_engine.torch_ops import delta_rule

torch.set_default_dtype(torch.float64)
rng = np.random.default_rng(0)
E = torch.eye(8)


def head(*xs):
    """(B=1, T, H=1, d) from a list of d-vectors."""
    return torch.stack(xs)[None, :, None, :]


def s23():
    R = np.array([[1, -1], [1, 1]]) / math.sqrt(2)
    r = np.array([1.0, 2.0])
    a, b = np.sign(r), R @ np.sign(R.T @ r)
    print(f"[2.3] SGD kernels equal: {np.allclose(R @ R.T, np.eye(2))}; sign updates I: {a}, R: {np.round(b, 6)}; "
          f"parallel: {abs(a[0] * b[1] - a[1] * b[0]) < 1e-12}")
    P = np.array([[0, -1], [1, 0]])                                  # control: a signed permutation
    print(f"[2.3 control] signed permutation: output update {P @ np.sign(P.T @ r)} equals the identity's: "
          f"{np.allclose(P @ np.sign(P.T @ r), a)}")


def s34():
    phi = lambda A, z: np.exp(-A * np.logaddexp(0, z))               # noqa: E731
    for x in (40.0, -40.0):
        print(f"[3.4] mean gate at x={x:+.0f}: {(phi(1, x) + 7 * phi(1, 0)) / 8:.6f}", end="  ")
    print("(claimed 7/16 = 0.4375, 9/16 = 0.5625)")
    worst = 0.0
    for _ in range(20000):
        A, z, d = rng.uniform(0.01, 5), rng.normal(0, 3), 8
        h = rng.normal(0, rng.uniform(0.01, 2), d)
        h -= h.mean()
        lhs = abs(phi(A, z + h).mean() - phi(A, z))
        worst = max(worst, lhs / ((A * A + A / 4) / (2 * d) * (h * h).sum()))
    zs = np.linspace(-30, 30, 200001)
    sig = 1 / (1 + np.exp(-zs))
    ratio = max(np.abs(phi(A, zs) * (A * A * sig ** 2 - A * sig * (1 - sig))).max() / (A * A + A / 4)
                for A in (0.01, 0.25, 1, 5))
    print(f"[3.4 eq.13] max lhs/bound over 20000 draws: {worst:.3f} (<=1 claimed); max |phi_zz|/(A^2+A/4): {ratio:.3f}")


def s31_demo():
    """The demo's f_down is one width -> head_dim map shared by all heads: UV has rank <= head_dim, GDN's broadcast
    logit matrix (rows a_h repeated over each head's channels) has rank = heads. Eckart-Young residual of the best fit."""
    for width, hd in ((256, 64), (2048, 64), (8192, 64), (64, 4)):
        H = width // hd
        A = torch.randn(H, width) / width ** 0.5
        s = torch.cat([torch.linalg.svdvals(A) * hd ** 0.5, torch.zeros(1)])   # W = A repeated hd times per row
        assert width > 256 or torch.allclose(s[:-1], torch.linalg.svdvals(A.repeat_interleave(hd, 0))[:H])
        print(f"[3.1 demo] width {width}, head_dim {hd}: heads {H}, rank(W) {int((s > 1e-9 * s[0]).sum())}, best rank-{hd} "
              f"relative residual {(s[hd:].norm() / s.norm()).item():.3f} (0: embeds)")


def s41():
    d, n, r = 8, 5, 3
    U = torch.ones(d, 1) @ torch.randn(1, r)                         # tied U = 1 u^T
    V = torch.randn(r, n)
    G = torch.randn(d, n)
    eu, ev = 0.3, 0.7
    U2, V2 = U.clone().requires_grad_(), V.clone().requires_grad_()
    ((U2 @ V2) * G).sum().backward()                                 # dL/d(UV) = G
    dW = (U - eu * U2.grad) @ (V - ev * V2.grad) - U @ V
    lin = -eu * U2.grad @ V - ev * U @ V2.grad
    u, g = U[0], G.sum(0)
    Q = ev * (u @ u) * torch.eye(n) + eu / d * V.T @ V
    P = torch.eye(d) - torch.ones(d, d) / d
    print(f"[4.1 eq.14] mean row of linear update vs -gQ: {(lin.mean(0) + g @ Q).abs().max():.1e}; eq.15 deviation: "
          f"{(P @ lin + eu * P @ G @ V.T @ V).abs().max():.1e}; second-order term (eq.19) size {(dW - lin).abs().max():.2e}")
    V = torch.tensor([[math.sqrt(d), 0.0]])
    Q = 1.0 * torch.eye(2) + 1.0 / d * V.T @ V
    print(f"[4.1 counterexample] Q = {Q.tolist()} (claimed diag(2,1)): not a scalar multiple of I")


def s53():
    g = torch.tensor([8.0] + [-1.0] * 7)
    for name, p, grad in (("8 channel biases", torch.zeros(8, requires_grad=True), g),
                          ("1 shared bias", torch.zeros(1, requires_grad=True), g.sum().view(1))):
        opt = torch.optim.Adam([p], lr=1.0, eps=0.0)
        p.grad = grad.clone()
        opt.step()
        print(f"[5.3] first Adam step, {name}: mean move {p.detach().mean():+.4f}", end="; ")
    print("(claimed -1/8*(1-7) = +0.75 vs -1: opposite directions)")
    p = torch.zeros(8, requires_grad=True)                           # control: summing before Adam (the restricted map)
    opt = torch.optim.Adam([p], lr=1.0, eps=0.0)
    p.grad = g.sum().expand(8).clone()
    opt.step()
    print(f"[5.3 control] channel biases fed the summed gradient: every channel moves {p.detach()[0]:+.4f}")
    # weak-force susceptibility: d/de E sign(xi + e m) with xi ~ N(0,1) iid per channel, d = 8
    d, n, e = 8, 4_000_000, 0.02
    xi = rng.standard_normal((n, d))
    m = rng.uniform(0.5, 1.5, d)
    chan = (np.sign(xi + e * m).mean(0) - np.sign(xi - e * m).mean(0)).mean() / (2 * e)
    src = (np.sign(xi.sum(1) + e * m.sum()).mean() - np.sign(xi.sum(1) - e * m.sum()).mean()) / (2 * e)
    print(f"[5.3 weak force] source / channel-mean linear response = {src / chan:.3f} (claimed sqrt(8) = {math.sqrt(8):.3f})")


def s62():
    a = torch.tensor(0.6, requires_grad=True)
    q, k, v = head(E[0], E[0]), head(E[0], E[0]), head(E[0], E[1])
    beta = torch.full((1, 2, 1), 0.5)
    decay = torch.stack([torch.ones(()), a]).view(1, 2, 1)
    o = delta_rule(q, k, v, decay, beta)[0, 1, 0]
    do = torch.stack([torch.autograd.grad(o[i], a, retain_graph=True)[0] for i in range(2)])
    n = torch.nn.functional.rms_norm(o, (8,))
    dn = torch.stack([torch.autograd.grad(n[i], a, retain_graph=True)[0] for i in range(2)])
    print(f"[6.2] o_2[:2] = {o[:2].tolist()} (claimed (a/4, 1/2) = (0.15, 0.5)); do/da[:2] = {do.tolist()}; "
          f"d RMS(o)/da[:2] = {[round(x, 4) for x in dn.tolist()]} (nonzero: not radial)")


def s63():
    # state S_{t-1} = e1 e1^T built by one write, then t: k = e2, q = (e1+e2)/sqrt2, v = e2, beta = 1
    def out(d2):
        q, k, v = head(E[0], (E[0] + E[1]) / math.sqrt(2)), head(E[0], E[1]), head(E[0], E[1])
        decay = torch.stack([torch.ones(8), d2])[None, :, None, :]
        return delta_rule(q, k, v, decay, torch.ones(1, 2, 1))[0, 1, 0]
    al = 0.7
    base = out(torch.full((8,), al))
    dev = torch.zeros(8)
    dev[:2] = torch.tensor([1.0, -1.0])
    tm = torch.autograd.functional.jvp(out, torch.full((8,), al), torch.ones(8))[1]
    td = torch.autograd.functional.jvp(out, torch.full((8,), al), dev)[1]
    print(f"[6.3] tangent of mean I: {tm[:2].tolist()}, of zero-sum deviation: {td[:2].tolist()} (both e1/sqrt2 = "
          f"{1 / math.sqrt(2):.4f}); base o[:2] = {base[:2].tolist()}")
    dev2 = torch.zeros(8)
    dev2[1:3] = torch.tensor([1.0, -1.0])                            # control: a deviation off the state's support
    print(f"[6.3 control] deviation diag(0,1,-1,...): tangent {torch.autograd.functional.jvp(out, torch.full((8,), al), dev2)[1][:3].tolist()}")


def s72():
    al = torch.tensor([0.9, 0.5, 0.7, 0.8, 0.6, 0.6, 0.6, 0.6])
    def o_rms(qt, alphas):
        # writes e1, e2, e3 (beta = 1), values scaled so the state is exactly I on channels 1-3, then t: k = e4, v = 0
        T = 4
        decay = alphas.expand(T, 8)[None, :, None, :]
        vals = [E[i] / alphas[i] ** (2 - i) for i in range(3)]   # undo the decays between write i and t
        q = head(E[0], E[1], E[2], qt)
        k = head(E[0], E[1], E[2], E[3])
        v = head(*vals, torch.zeros(8))
        o = delta_rule(q, k, v, decay, torch.ones(1, T, 1))[0, -1, 0]
        return torch.nn.functional.rms_norm(o, (8,))
    for name, alphas in (("scalar", torch.full((8,), 0.7)), ("channel", al)):
        f = lambda qt: o_rms(qt, alphas)                             # noqa: E731
        print(f"[7.2] {name}: o_rms = {[round(x, 4) for x in f(E[2]).tolist()[:4]]}; "
              f"D_q along e1, e2: {[round(torch.autograd.functional.jvp(f, E[2], E[i])[1][i].item(), 4) for i in (0, 1)]}",
              end="")
        print(f" (claimed sqrt8 * alpha_i/alpha_3 = {[round(math.sqrt(8) * (alphas[i] / alphas[2]).item(), 4) for i in (0, 1)]})")


def s82():
    b1, b2, a2 = 0.6, 0.4, 0.8
    q = head(E[0], (-E[0] + E[1]) / math.sqrt(2))
    k = head(E[0], E[1])
    v0 = head(E[0], E[1])
    decay = torch.tensor([1.0, a2]).view(1, 2, 1)
    beta = torch.tensor([b1, b2]).view(1, 2, 1)
    f = lambda v: torch.nn.functional.rms_norm(delta_rule(q, k, v, decay, beta), (8,))[0, :, 0, 2]   # noqa: E731
    M = torch.stack([torch.autograd.functional.jvp(f, v0, torch.zeros_like(v0).index_put_(
        (torch.tensor(0), torch.tensor(u), torch.tensor(0), torch.tensor(2)), torch.tensor(1.0)))[1] for u in (0, 1)], 1)
    s = (torch.stack([q[0, :, 0] @ k[0, u, 0] for u in (0, 1)], 1) / 8).masked_fill(torch.ones(2, 2).triu(1).bool(), -1e9)
    P = s.softmax(-1)
    print(f"[8.2] GDN value tangent M = {np.round(M.numpy(), 4).tolist()}, Gram offdiag {(M @ M.T)[0, 1]:+.4f}; "
          f"attention M = {np.round(P.numpy(), 4).tolist()}, Gram offdiag {(P @ P.T)[0, 1]:+.4f}")
    print(f"[8.2 check] unnormalised GDN h21 = -a2 b1/sqrt2 = {-a2 * b1 / math.sqrt(2):.4f}, h22 = b2/sqrt2 = {b2 / math.sqrt(2):.4f}")


def s92():
    wp, wm = [Fr(x, 16) for x in (3, 7, 1, 5)], [Fr(x, 16) for x in (5, 1, 7, 3)]
    lam = [1, 2, 3, 4]
    mom = lambda w, p: sum(wi * l ** p for wi, l in zip(w, lam))     # noqa: E731
    print(f"[9.2] source masses {sum(wp)}, {sum(wm)}; m1 {mom(wp, 1)}, {mom(wm, 1)}; m2 {mom(wp, 2)}, {mom(wm, 2)}")
    y = Fr(1, 2)                                                     # e^{-2 c0 T} at c0 = log2/2, T = 1
    dr = lambda w: -2 * sum(wi * l * y ** l for wi, l in zip(w, lam)) + Fr(53, 64)   # noqa: E731
    print(f"[9.2] dR/dc at c0: w+ {dr(wp)}, w- {dr(wm)} (claimed 0 and 1/32)")
    cs = np.linspace(1e-3, 3, 300001)
    for name, w in (("w+", wp), ("w-", wm)):
        R = sum(float(wi) * np.exp(-2 * cs * l) for wi, l in zip(w, lam)) + 53 / 64 * cs
        print(f"[9.2] {name}: grid argmin {cs[R.argmin()]:.5f} (log2/2 = {math.log(2) / 2:.5f})", end="; ")
    yy = np.exp(-2 * cs)
    diff = sum((float(a) - float(b)) * yy ** l for a, b, l in zip(wp, wm, lam))
    print(f"curve difference vs -1/8 y(1-y)^3: {np.abs(diff + yy * (1 - yy) ** 3 / 8).max():.1e}")


def q_formulas():
    al, M, nu, B, T, gam = 0.7, 2.0, 0.3, 64.0, 100.0, 1.7
    r = lambda c, M=M, B=B, T=T, gam=gam, nu=nu: M * math.gamma(al + 1) * (2 * T * gam * c) ** -al + nu * gam * c / B  # noqa
    cs = np.exp(np.linspace(-15, 5, 400001))
    c1 = (al * M * math.gamma(al + 1) * B / (nu * (2 * T) ** al)) ** (1 / (al + 1)) / gam
    print(f"[1.1 eq.1] closed form {c1:.6g}, grid argmin {cs[np.argmin(r(cs))]:.6g}")
    u = 1.9
    print(f"[12 eq.41] r(u c*)/r(c*) = {r(u * c1) / r(c1):.6f}, formula {(u ** -al + al * u) / (1 + al):.6f}")
    m, e, n, gB = 1.8, 0.5, 1.3, 0.9
    lam_ = (m * e / n) ** (1 / (al + 1))
    rB = lambda c: r(c, M=M * m, B=B * e, gam=gB, nu=nu * n)        # noqa: E731
    c = 0.37
    print(f"[12 eq.43] r_B(gA/gB lam c) = {rB(gam / gB * lam_ * c):.6f}, n lam/e r_A(c) = {n * lam_ / e * r(c):.6f}")
    # 9.3: phi(l) = q l^p maps mu([0,x]) ~ M x^a to ~ M q^{-a/p} x^{a/p}
    p, q, xs = 2.0, 3.0, np.array([1e-6, 1e-8])
    lam_samples = rng.uniform(0, 1, 2_000_000) ** (1 / al)          # mu([0,x]) = x^al on [0,1], M = 1
    mapped = q * lam_samples ** p
    est = [(mapped <= x).mean() / (q ** (-al / p) * x ** (al / p)) for x in (1e-3, 1e-4)]
    print(f"[9.3] pushed-forward mass / (M q^(-a/p) x^(a/p)) at x = 1e-3, 1e-4: {[round(v, 3) for v in est]}")
    # eq. 38 on mu with F(x) = x^a + C x^(a+delta) on [0, 1] (C = 0.5, delta = 0.5), M = 1
    a_, C, dl, Lam = al, 0.5, 0.5, 1.0
    from scipy import integrate, special
    for u_ in (5.0, 50.0, 500.0):
        exact = integrate.quad(lambda x: u_ * math.exp(-u_ * x) * min(x ** a_ + C * x ** (a_ + dl), 1 + C), 0, 50,
                               points=[1 / u_, 1.0], limit=500)[0]
        err = abs(exact - math.gamma(a_ + 1) * u_ ** -a_)
        bound = (C * math.gamma(a_ + dl + 1) * u_ ** (-a_ - dl) + (1 + C) * math.exp(-u_ * Lam)
                 + u_ ** -a_ * special.gammaincc(a_ + 1, u_ * Lam) * math.gamma(a_ + 1))
        print(f"[10 eq.38] u={u_:g}: |error| {err:.6e}, bound {bound:.6e}, error/bound {err / bound:.6f}")


def s65():
    n = 2_000_000
    x1, x2 = rng.choice([-1.0, 1.0], n), rng.choice([-1.0, 1.0], n)
    t = x1 * x2 / 4                                                  # gate sigma(w x2) tangent at w = 0, times y = x1
    print(f"[6.5] E[t x1] = {np.mean(t * x1):+.4f}, E[t x2] = {np.mean(t * x2):+.4f} (0: orthogonal to linear "
          f"branch functions); E[t^2] = {np.mean(t * t):.4f}")
    w = 1e-3
    fd = ((1 / (1 + np.exp(-w * x2)) - 0.5) * x1 / w)[:5]
    print(f"[6.5] finite-difference gate tangent / (x1 x2 / 4) on 5 draws: {np.round(fd / t[:5], 6).tolist()}")


if __name__ == "__main__":
    for f in (s23, s31_demo, s34, s41, s53, s62, s63, s72, s82, s92, q_formulas, s65):
        f()
