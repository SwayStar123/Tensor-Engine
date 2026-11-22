"""Loop-map simulator for MAP.md. Same model, RNG streams and conventions as round-2 numerics/core.py + lib.py
(pre-norm ReLU stack, frozen embedding, trainable muP readout, loss 0.5 mean (f-y)^2, fresh batch per step, hidden
per-entry lr eta/n), with a leading grid axis G: all G branch factors are trained in one pass (common random numbers).
Optimizers: 'sign' (exact sign), 'dsign' (memoryless damped sign g/(|g|+eps)), 'adam' (.9,.999, m/(sqrt(v)+eps)).
eps = e0 * rms(first-step gradient of that tensor, that c)."""
import math, os
import torch
torch.set_num_threads(int(os.environ.get("NT", 1)))
DT = torch.float32


def rms(h):
    return h.pow(2).mean(-1, keepdim=True).sqrt()


def init(n, L, d0, seed):
    g = torch.Generator().manual_seed(seed)
    E = torch.randn(n, d0, generator=g, dtype=DT)
    W1 = [torch.randn(n, n, generator=g, dtype=DT) * math.sqrt(2 / n) for _ in range(L)]
    W2 = [torch.randn(n, n, generator=g, dtype=DT) * math.sqrt(1 / n) for _ in range(L)]
    w = torch.randn(n, generator=g, dtype=DT)
    return E, W1, W2, w


def c_of(rho, L, chat=1.0):
    return chat * (L * (1 + (L - 1) * rho)) ** -0.5


def stream(net, c, x, keep=False):
    """x [P,d0] -> terminal h [G,P,n], J [G] (pooled over probe and coordinates), f [G,P]; caches for backward."""
    E, W1, W2, w = net
    n = E.shape[0]
    h = (x @ E.T / math.sqrt(x.shape[1])).expand(c.shape[0], -1, -1)
    h1 = h
    D = torch.zeros(c.shape[0], dtype=torch.float64)
    cache = []
    for l in range(len(W1)):
        r = rms(h)
        u = h / r
        p = torch.relu(u @ W1[l].transpose(-1, -2))
        g = p @ W2[l].transpose(-1, -2)
        D += g.double().pow(2).sum((1, 2))
        if keep:
            cache.append((r, u, p))
        h = h + c * g
    Q = (h - h1).double().pow(2).sum((1, 2)) / c[:, 0, 0].double() ** 2
    r = rms(h)
    u = h / r
    f = (u * w[:, None, :]).sum(-1) / n
    return dict(J=Q / D, f=f, u=u, r=r, cache=cache)


def run(n, L, eta, T, seed, rhos, B=128, opt="sign", e0=0.0, d0=32, eta_out=0.05, probes=None, data_seed=None,
        target=None, same_x=False, chat=1.0, Tlist=None):
    """Returns dict of lists over the grid. target: None = linear teacher y = x_0; float = constant label."""
    E, W1, W2, w = init(n, L, d0, seed)
    G = len(rhos)
    c = torch.tensor([c_of(r, L, chat) for r in rhos], dtype=DT).view(G, 1, 1)
    W1 = [a.expand(G, -1, -1).clone() for a in W1]
    W2 = [a.expand(G, -1, -1).clone() for a in W2]
    w = w.expand(G, -1).clone()
    net = (E, W1, W2, w)
    gen = torch.Generator().manual_seed(10_000 + (seed if data_seed is None else data_seed))
    probes = probes or {"big": torch.randn(512, d0, generator=torch.Generator().manual_seed(88_000 + seed), dtype=DT)}
    params = W1 + W2 + [w]
    lrs = [eta / n] * (2 * L) + [eta_out]
    eps = [None] * len(params)
    mom = [torch.zeros_like(p) for p in params] if opt == "adam" else None
    var = [torch.zeros_like(p) for p in params] if opt == "adam" else None
    out = dict(rho_in=list(rhos), c=c.view(-1).tolist(), loss=[], alpha=[], xi=[], agree=[], fbar=[], snap={})
    prev = None
    x = None
    for t in range(T):
        if Tlist and t in Tlist:
            out["snap"][t] = {k: stream(net, c, px)["J"].tolist() for k, px in probes.items()}
        if x is None or not same_x:
            x = torch.randn(B, d0, generator=gen, dtype=DT)
        y = x[:, 0] if target is None else torch.full((B,), float(target), dtype=DT)
        s = stream(net, c, x, keep=True)
        chi = s["f"] - y                                        # [G,B]
        out["loss"].append((0.5 * chi.pow(2).mean(1)).tolist())
        al = (s["f"] * y).sum(1) / y.pow(2).sum()
        out["alpha"].append(al.tolist())
        out["xi"].append(((s["f"] - al[:, None] * y).pow(2).sum(1) / y.pow(2).sum()).sqrt().tolist())
        out["fbar"].append(s["f"].mean(1).tolist())
        out.setdefault("chi", []).append(chi.clone())
        ff, cg = [], []
        df = chi / B
        grads = [None] * len(params)
        grads[-1] = (df.unsqueeze(-1) * s["u"]).sum(1) / n
        du = df.unsqueeze(-1) * w[:, None, :] / n
        dh = (du - s["u"] * (du * s["u"]).mean(-1, keepdim=True)) / s["r"]
        for l in reversed(range(L)):
            r, u, p = s["cache"][l]
            dg = c * dh
            grads[L + l] = dg.transpose(1, 2) @ p
            dz = (dg @ W2[l]) * (p > 0)
            grads[l] = dz.transpose(1, 2) @ u
            du = dz @ W1[l]
            dh = dh + (du - u * (du * u).mean(-1, keepdim=True)) / r
        del s
        wi = L + L // 2
        for i, (p_, gr, lr) in enumerate(zip(params, grads, lrs)):
            if opt == "sign":
                st = torch.sign(gr)
            else:
                if eps[i] is None:
                    eps[i] = e0 * gr.pow(2).mean(tuple(range(1, gr.dim())), keepdim=True).sqrt()
                if opt == "dsign":
                    st = gr / (gr.abs() + eps[i])
                else:
                    mom[i].mul_(0.9).add_(gr, alpha=0.1)
                    var[i].mul_(0.999).addcmul_(gr, gr, value=0.001)
                    st = (mom[i] / (1 - 0.9 ** (t + 1))) / ((var[i] / (1 - 0.999 ** (t + 1))).sqrt() + eps[i])
            if i == wi:
                if prev is not None:
                    out["agree"].append(((st * prev).sum((1, 2)) / (st.norm(dim=(1, 2)) * prev.norm(dim=(1, 2)))).tolist())
                prev = st
                if G > 1:      # fraction of entries of the last step whose sign differs between neighbouring grid points
                    out["flipfrac"] = (torch.sign(st[1:]) != torch.sign(st[:-1])).float().mean((1, 2)).tolist()
            if G == 2 and i < 2 * L:
                ff.append(float((torch.sign(st[0]) != torch.sign(st[1])).float().mean()))
                cg.append(math.acos(min(1.0, float((gr[0] * gr[1]).sum() / (gr[0].norm() * gr[1].norm())))) / math.pi)
            p_.sub_(lr * st)
            grads[i] = None
        if ff:
            out.setdefault("ff", []).append(sum(ff) / len(ff))
            out.setdefault("ffpred", []).append(sum(cg) / len(cg))
    for k, px in probes.items():
        out["J_" + k] = stream(net, c, px)["J"].tolist()
    out["J_train"] = stream(net, c, x)["J"].tolist()
    return out
