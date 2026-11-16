"""P78 referee: rho of the routed product dw*dv after one sign step, the prompt's exact setting (torch, CPU, float64).

rho = E sum_p sum_{e!=f in S_p} <X_pe, X_pf> / ((k-1) E sum_p sum_{e in S_p} |X_pe|^2), a ratio of expectations
(accumulated over seeds, never a mean of per-seed ratios). eta = 0 gives the eta -> 0 limit exactly (jvp: X / eta^2
-> s_dot * v_dot). 'rb' also returns the B-perp Rao-Blackwellised estimator of the answer's eq. (15).
"""
import math
import torch
from torch.func import jvp

torch.set_default_dtype(torch.float64)
F_ = torch.nn.functional


def phi(z):
    return torch.sqrt(F_.softplus(z))


def init(cfg, gen):
    D, V, N, F = cfg["D"], cfg["V"], cfg["N"], cfg["F"]
    s = cfg["sig"]
    n = lambda *shape, sd: torch.randn(*shape, generator=gen) * sd
    return dict(E=n(D, V, sd=s["E"]), R=n(N, D, sd=s["r"]), G=n(N, F, D, sd=s["in"]), U=n(N, F, D, sd=s["in"]),
                B=n(N, D, F, sd=s["out"]), W=n(V, D, sd=s["W"]))


def stream(th, toks, cfg):
    x = th["E"][:, toks].T                                    # P x D
    if cfg["stream"] == "norm":
        x = math.sqrt(cfg["D"]) * x / x.norm(dim=1, keepdim=True)
    elif cfg["stream"] == "rms":
        x = x / torch.sqrt((x * x).mean(dim=1, keepdim=True) + cfg.get("rms_eps", 1e-6))
    return x


def members(th, toks, sel, cfg):
    """Scores s (P,k), hidden a (P,k,F), values v (P,k,D) of the held selection sel (P,k)."""
    x = stream(th, toks, cfg)
    z = torch.einsum("nd,pd->pn", th["R"], x).gather(1, sel)
    Gx = torch.einsum("nfd,pd->pnf", th["G"], x)
    Ux = torch.einsum("nfd,pd->pnf", th["U"], x)
    idx = sel[..., None].expand(-1, -1, cfg["F"])
    a = (F_.silu(Gx) * Ux).gather(1, idx)
    Bsel = th["B"][sel]                                        # P,k,D,F
    v = torch.einsum("pkdf,pkf->pkd", Bsel, a)
    return phi(z), a, v


def loss(th, toks, labels, sel, cfg):
    s, _, v = members(th, toks, sel, cfg)
    out = stream(th, toks, cfg) + (s[..., None] * v).sum(1)
    return F_.cross_entropy(out @ th["W"].T, labels)


def one_seed(cfg, seed, etas=(0.0,), rb=False):
    gen = torch.Generator().manual_seed(seed)
    th = init(cfg, gen)
    P, V, k = cfg["P"], cfg["V"], cfg["k"]
    toks = torch.randint(V, (P,), generator=gen)
    labels = torch.randint(V, (P,), generator=gen)
    x = stream(th, toks, cfg)
    sel = torch.einsum("nd,pd->pn", th["R"], x).topk(k, dim=1).indices
    names = list(th)
    leaves = [th[n].clone().requires_grad_(True) for n in names]
    g = torch.autograd.grad(loss(dict(zip(names, leaves)), toks, labels, sel, cfg), leaves)
    H = {n: -torch.sign(gi) for n, gi in zip(names, g)}
    if cfg.get("frozen_E"):
        H["E"] = torch.zeros_like(H["E"])
    f = lambda t: members(t, toks, sel, cfg)
    res = {}
    for eta in etas:
        if eta == 0.0:
            (s, a, v), (sd, ad, vd) = jvp(f, (th,), (H,))
            X = sd[..., None] * vd
        else:
            s, a, v = f(th)
            s1, a1, v1 = f({n: th[n] + eta * H[n] for n in names})
            X = (s1 - s)[..., None] * (v1 - v) / eta ** 2
        tot = X.sum(1)
        diag = (X * X).sum()
        res[eta] = ((tot * tot).sum() - diag).item(), diag.item()
    if rb:                                                     # eq. (15) at eta -> 0, conditioning out B-perp
        (s, a, v), (sd, ad, vd) = jvp(f, (th,), (H,))
        W = th["W"]
        Pw = W.T @ torch.linalg.pinv(W @ W.T) @ W              # projector on the row space of W
        Bsel, HBsel = th["B"][sel], H["B"][sel]
        Bad = torch.einsum("pkdf,pkf->pkd", Bsel, ad)
        m = Bad @ Pw.T + torch.einsum("pkdf,pkf->pkd", HBsel, a)
        rW = torch.linalg.matrix_rank(W).item()
        Y = sd[..., None] * m
        tot = Y.sum(1)
        diagY = (Y * Y).sum()
        res["rb"] = ((tot * tot).sum() - diagY).item(), (diagY + (sd ** 2 * (ad * ad).sum(-1)).sum()
                                                         * cfg["sig"]["out"] ** 2 * (cfg["D"] - rW)).item()
    return res


def ratio(nums, dens, k):
    """rho = sum num / ((k-1) sum den), with a jackknife-free delta-method s.e. over seeds."""
    nums, dens = torch.tensor(nums), torch.tensor(dens)
    r = nums.sum() / dens.sum()
    resid = nums - r * dens
    se = resid.std() * math.sqrt(len(nums)) / dens.sum()
    return (r / (k - 1)).item(), (se / (k - 1)).item()


def b1_cfg(D, V, P, k, kappa, F, stream="raw", frozen_E=False):
    return dict(D=D, V=V, P=P, k=k, N=round(k / kappa), F=F, stream=stream, frozen_E=frozen_E,
                sig=dict(E=1.0, r=D ** -0.5, **{"in": D ** -0.5}, W=D ** -0.5, out=F ** -0.5))


def run(cfg, seeds, etas=(0.0,), rb=False, start=0):
    acc = {}
    for sd in range(start, start + seeds):
        for key, (n, d) in one_seed(cfg, sd, etas, rb).items():
            acc.setdefault(key, ([], []))
            acc[key][0].append(n)
            acc[key][1].append(d)
    return {key: ratio(n, d, cfg["k"]) for key, (n, d) in acc.items()}
