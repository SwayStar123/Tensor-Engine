"""Direct finite-n simulation: one bias-corrected Adam step g/(|g|+eps_A) on the pre-norm ReLU stack, B >= 1.
Gradients are the exact ones (manual backward, checked against autograd in __main__)."""
import numpy as np, torch
torch.set_num_threads(2)

def rms(x): return x.pow(2).mean().sqrt()

def run(n, L, c, eta1, eta2, e1, e2, sigma1=1.0, sigma2=1.0, q0=1.0, R=1.0, chis=(1.0,), seed=0, probe=0,
        corr=0.0, dtype=torch.float32, exact_sign=False, ret_vectors=False):
    """Loss = (1/B) sum_b chi_b f(x_b), f = <r, N(h_{L+1})>_n (so l'_b = chi_b exactly). Adam step one:
    dW = -lr g/(|g| + eps_A), lr = eta/n, eps_A = e c/n  (e_i = the dimensionless 'eps-hat': entry step is
    -(eta/n) q(G_ij/e) with G_ij = (1/B) sum_b chi_b a^b_i b^b_j).  Inputs: h_1^b iid N(0,q0) with pairwise corr."""
    g = torch.Generator().manual_seed(seed)
    B = len(chis); chi = torch.tensor(chis, dtype=dtype)
    base = torch.randn(n, generator=g, dtype=dtype)
    h1 = torch.stack([(corr ** 0.5) * base + ((1 - corr) ** 0.5) * torch.randn(n, generator=g, dtype=dtype)
                      for _ in range(B)], 1) * q0 ** 0.5                       # n x B
    r = torch.randn(n, generator=g, dtype=dtype) * R ** 0.5
    W1 = [torch.randn(n, n, generator=g, dtype=dtype) * sigma1 / n ** 0.5 for _ in range(L)]
    W2 = [torch.randn(n, n, generator=g, dtype=dtype) * sigma2 / n ** 0.5 for _ in range(L)]
    def nrm(h): return (h.pow(2).mean(0, keepdim=True)).sqrt()
    # time-0 forward
    hs, vs, zs, xs = [h1], [], [], []
    for l in range(L):
        s = nrm(hs[-1]); v = hs[-1] / s; z = W1[l] @ v; x = z.clamp_min(0)
        vs.append(v); zs.append(z); xs.append(x); hs.append(hs[-1] + c * (W2[l] @ x))
    sL = nrm(hs[-1]); vL = hs[-1] / sL
    a = (vL * r[:, None]).mean(0, keepdim=True)
    f0 = a.squeeze(0)
    delta = (r[:, None] - a * vL) / sL                                        # delta_{L+1} = n df/dh
    deltas = [None] * (L + 1); deltas[L] = delta; bs = [None] * L
    for l in range(L - 1, -1, -1):
        u = W2[l].T @ deltas[l + 1]; b = (zs[l] > 0).to(dtype) * u; bs[l] = b
        beta = W1[l].T @ b; s = nrm(hs[l]); al = (vs[l] * beta).mean(0, keepdim=True)
        deltas[l] = deltas[l + 1] + (c / s) * (beta - al * vs[l])
    # time-1 forward on the probe (step applied layer by layer; the step only uses time-0 quantities)
    H = h1[:, probe].clone(); Us = []; extra = {}
    for l in range(L):
        G1 = (bs[l] * chi) @ vs[l].T / B          # n dL/dW1 / c
        G2 = (deltas[l + 1] * chi) @ xs[l].T / B  # n dL/dW2 / c
        st1 = torch.sign(G1) if (exact_sign or e1 == 0) else G1 / (G1.abs() + e1)
        st2 = torch.sign(G2) if (exact_sign or e2 == 0) else G2 / (G2.abs() + e2)
        v1 = H / rms(H); z1 = W1[l] @ v1 - (eta1 / n) * (st1 @ v1); x1 = z1.clamp_min(0)
        g1 = W2[l] @ x1 - (eta2 / n) * (st2 @ x1)
        if ret_vectors and l == ret_vectors - 1:
            extra = dict(delta=deltas[l + 1].clone(), x=xs[l].clone(), x1=x1.clone(), own=(st2 @ x1) / n, st2=None)
        Us.append(c * g1); H = H + c * g1
        del G1, G2, st1, st2
    U = torch.stack(Us, 1).double()
    Gm = (U.T @ U / n).numpy(); D = np.trace(Gm); Q = Gm.sum()
    out = dict(G=Gm, rho1=(Q / D - 1) / (L - 1) if L > 1 else float("nan"), makeup2=Q / float(h1[:, probe].pow(2).mean()),
               rU=float((r.double() * U.sum(1)).mean()), f0=f0.numpy(), S2=float(H.pow(2).mean()))
    out.update(extra)
    return out

def autograd_check(n=64, L=3, c=0.7, B=2):
    torch.manual_seed(0); dt = torch.float64
    h1 = torch.randn(n, B, dtype=dt); r = torch.randn(n, dtype=dt); chi = torch.tensor([1.0, -0.6], dtype=dt)
    W1 = [(torch.randn(n, n, dtype=dt) / n ** 0.5).requires_grad_() for _ in range(L)]
    W2 = [(torch.randn(n, n, dtype=dt) / n ** 0.5).requires_grad_() for _ in range(L)]
    h = h1; vs, zs, xs, hs = [], [], [], [h1]
    for l in range(L):
        s = h.pow(2).mean(0, keepdim=True).sqrt(); v = h / s; z = W1[l] @ v; x = z.clamp_min(0)
        vs.append(v); zs.append(z); xs.append(x); h = h + c * (W2[l] @ x); hs.append(h)
    sL = h.pow(2).mean(0, keepdim=True).sqrt(); f = ((h / sL) * r[:, None]).mean(0)
    loss = (chi * f).mean(); loss.backward()
    with torch.no_grad():
        vL = h / sL; a = (vL * r[:, None]).mean(0, keepdim=True); delta = (r[:, None] - a * vL) / sL
        err = 0.0
        for l in range(L - 1, -1, -1):
            G2 = (delta * chi) @ xs[l].T / B
            err = max(err, float((W2[l].grad - c / n * G2).abs().max() / W2[l].grad.abs().max()))
            u = W2[l].T @ delta; b = (zs[l] > 0).to(dt) * u
            G1 = (b * chi) @ vs[l].T / B
            err = max(err, float((W1[l].grad - c / n * G1).abs().max() / W1[l].grad.abs().max()))
            beta = W1[l].T @ b; s = hs[l].pow(2).mean(0, keepdim=True).sqrt(); al = (vs[l] * beta).mean(0, keepdim=True)
            delta = delta + (c / s) * (beta - al * vs[l])
    return err

if __name__ == "__main__":
    print("max rel. error of the manual gradients vs autograd:", autograd_check())
