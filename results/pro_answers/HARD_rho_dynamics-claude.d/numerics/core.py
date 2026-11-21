"""Pre-norm residual MLP, sign/Adam online training, write-coherence measurements.

Model (exact):
  h_1 = E x / sqrt(d0),  E_ij ~ N(0,1) FROZEN,  x ~ N(0, I_d0)
  h_{l+1} = h_l + c * W2_l relu(W1_l u_l),  u_l = h_l / rms(h_l)      (no gain)
  W1_l in R^{m x n} ~ N(0, 2/n),  W2_l in R^{n x m} ~ N(0, 1/m)  (or 0 if zero_w2)
     => xi_l = W2 relu(W1 u) has unit RMS coordinates at init
  f(x) = w^T u_{L+1} / n,  w_i ~ N(0,1) trainable (muP readout, f = O(n^-1/2) at init)
  loss = 0.5 * mean_b (f - y)^2, fresh batch of size B each step.
Optimizer: per-entry lr eta/n for W1 and W2 (fan-in n and m=n), eta_out for w.
  sign: p -= lr * sign(grad);  adam: beta (.9,.999), eps 1e-12, bias-corrected.
  null: p -= lr * random +-1 (non-gradient control, all tensors).
"""
import math
import torch

torch.set_num_threads(int(__import__('os').environ.get('NT', 4)))
DT = torch.float32


def teacher(x, kind):
    if kind == "lin":
        return x[:, 0]
    if kind == "he2":  # single-index, information exponent 2
        return (x[:, 0] ** 2 - 1) / math.sqrt(2)
    if kind == "relu":  # single-index with a linear component
        return (torch.relu(x[:, 0]) - 0.3989) / 0.5838
    raise ValueError(kind)


def rmsnorm(h):
    return h / h.pow(2).mean(-1, keepdim=True).sqrt()


class Net:
    def __init__(self, n, L, d0, seed, zero_w2=False, m=None):
        g = torch.Generator().manual_seed(seed)
        m = m or n
        self.n, self.L, self.d0, self.m = n, L, d0, m
        self.E = torch.randn(n, d0, generator=g, dtype=DT)
        self.W1 = [(torch.randn(m, n, generator=g, dtype=DT) * math.sqrt(2 / n)).requires_grad_() for _ in range(L)]
        self.W2 = [
            (torch.randn(n, m, generator=g, dtype=DT) * (0.0 if zero_w2 else math.sqrt(1 / m))).requires_grad_()
            for _ in range(L)
        ]
        self.w = torch.randn(n, generator=g, dtype=DT).requires_grad_()
        self.W1_0 = [p.detach().clone() for p in self.W1]
        self.W2_0 = [p.detach().clone() for p in self.W2]

    def forward(self, x, c):
        h = x @ self.E.T / math.sqrt(self.d0)
        for l in range(self.L):
            h = h + c * torch.relu(rmsnorm(h) @ self.W1[l].T) @ self.W2[l].T
        return rmsnorm(h) @ self.w / self.n


def train(net, c, eta, eta_out, T_list, B, teacher_kind, opt, seed, probe, want_cos=False):
    """Online training; returns {T: metrics} measured at each T in T_list (0 allowed)."""
    g = torch.Generator().manual_seed(10_000 + seed)
    hidden = net.W1 + net.W2
    params = hidden + [net.w]
    lrs = [eta / net.n] * len(net.W1) + [eta / net.m] * len(net.W2) + [eta_out]
    mom = [torch.zeros_like(p) for p in params]
    var = [torch.zeros_like(p) for p in params]
    out = {}
    for t in range(max(T_list) + 1):
        if t in T_list:
            out[t] = measure(net, c, probe, teacher_kind, want_cos)
        if t == max(T_list):
            break
        x = torch.randn(B, net.d0, generator=g, dtype=DT)
        y = teacher(x, teacher_kind)
        loss = 0.5 * (net.forward(x, c) - y).pow(2).mean()
        grads = torch.autograd.grad(loss, params)
        with torch.no_grad():
            for p, gr, lr, m_, v_ in zip(params, grads, lrs, mom, var):
                if opt == "sign":
                    p -= lr * torch.sign(gr)
                elif opt == "adam":
                    m_.mul_(0.9).add_(gr, alpha=0.1)
                    v_.mul_(0.999).addcmul_(gr, gr, value=0.001)
                    p -= lr * (m_ / (1 - 0.9 ** (t + 1))) / ((v_ / (1 - 0.999 ** (t + 1))).sqrt() + 1e-12)
                elif opt == "null":
                    p -= lr * (torch.randint(0, 2, p.shape, generator=g, dtype=DT) * 2 - 1)
                else:
                    raise ValueError(opt)
    return out


def _off(M):
    return float(M.sum() - M.diagonal().sum())


def _coh(M, L):
    tr = float(M.diagonal().sum())
    return _off(M) / ((L - 1) * tr) if tr > 0 else float("nan")


@torch.no_grad()
def measure(net, c, x, teacher_kind, want_cos=False):
    L, n = net.L, net.n
    P = x.shape[0]
    h = x @ net.E.T / math.sqrt(net.d0)
    h1 = h.clone()
    comps = torch.empty(L, 4, P * n, dtype=DT)  # xi, own, local, second
    for l in range(L):
        u = rmsnorm(h)
        p0 = torch.relu(u @ net.W1_0[l].T)
        dp = torch.relu(u @ net.W1[l].T) - p0
        dW2 = net.W2[l] - net.W2_0[l]
        parts = [p0 @ net.W2_0[l].T, p0 @ dW2.T, dp @ net.W2_0[l].T, dp @ dW2.T]
        for k in range(4):
            comps[l, k] = parts[k].reshape(-1)
        h = h + c * (parts[0] + parts[1] + parts[2] + parts[3])
    f = rmsnorm(h) @ net.w / n
    loss = float(0.5 * (f - teacher(x, teacher_kind)).pow(2).mean())
    X = comps.reshape(4 * L, P * n).double()
    G4 = (X @ X.T / (P * n)).reshape(L, 4, L, 4)
    Gxx = G4[:, 0, :, 0]
    Gxa = G4[:, 0, :, 1:].sum(-1)
    Gaa = G4[:, 1:, :, 1:].sum((1, 3))
    G = Gxx + Gxa + Gxa.T + Gaa
    D = float(G.diagonal().sum())
    Q = float(G.sum())
    Q_direct = float((h - h1).double().pow(2).sum() / (P * n)) / c ** 2
    if D == 0:  # zero-init branch output before any step
        return dict(D=0.0, Q=0.0, rho=float('nan'), kappa=float('nan'), loss=loss)
    rho = (Q / D - 1) / (L - 1)
    den = (L - 1) * D
    Dxx, Daa = float(Gxx.diagonal().sum()), float(Gaa.diagonal().sum())
    r_xx, r_xa, r_aa = _off(Gxx) / den, 2 * _off(Gxa) / den, _off(Gaa) / den
    names = ["xi", "own", "loc", "sec"]
    res = dict(
        D=D, Q=Q, rho=rho, r_xx=r_xx, r_xa=r_xa, r_aa=r_aa,
        ident_resid=rho - (r_xx + r_xa + r_aa), Q_resid=Q_direct / Q - 1,
        f=Daa / D, f_x=Dxx / D, f_cross=2 * float(Gxa.diagonal().sum()) / D,
        kappa=_coh(Gaa, L), coh_xx=_coh(Gxx, L),
        coh_xa=_off(Gxa) / ((L - 1) * math.sqrt(Dxx * Daa)) if Daa > 0 and Dxx > 0 else float("nan"),
        theta=math.sqrt(Daa / Dxx) if Dxx > 0 else float("nan"),
        rms_a=math.sqrt(Daa / L), rms_xi=math.sqrt(Dxx / L),
        hgrow=float(h.pow(2).mean() / h1.pow(2).mean()), loss=loss,
        s=float(((h - h1).pow(2).sum() / h1.pow(2).sum()).sqrt()), dtil=math.sqrt(D / L), c=c,
    )
    for k in range(1, 4):
        Gk = G4[:, k, :, k]
        res["coh_" + names[k]] = _coh(Gk, L)
        res["share_" + names[k]] = float(Gk.diagonal().sum()) / Daa if Daa > 0 else float("nan")
    if want_cos:
        d = Gaa.diagonal().clamp_min(1e-300).sqrt()
        res["cos_aa"] = (Gaa / d[:, None] / d[None, :]).tolist()
        dx = Gxx.diagonal().clamp_min(1e-300).sqrt()
        res["cos_xx"] = (Gxx / dx[:, None] / dx[None, :]).tolist()
    return res


def run(n, L, c, eta, T_list, seed, B=256, P=128, d0=32, teacher_kind="lin", opt="sign", eta_out=0.05,
        zero_w2=False, want_cos=False, data_seed=None):
    net = Net(n, L, d0, seed, zero_w2)
    probe = torch.randn(P, d0, generator=torch.Generator().manual_seed(77_000 + seed), dtype=DT)
    return train(net, c, eta, eta_out, T_list, B, teacher_kind, opt, seed if data_seed is None else data_seed, probe, want_cos)
