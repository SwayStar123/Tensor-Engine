"""Routed-r2 referee: the p78 exact model (sim.py), batched over seeds with torch.func, plus the variants the answers
treat: per-group step multipliers (mu-P), normalised routing, Adam's first step g/(|g|+eps), phi = identity.

rho = sum num / ((k-1) sum den) over seeds (ratio of expectations). eta -> 0 exactly via jvp (X/eta^2 -> s_dot v_dot).
`check_simb.py` checks this file against sim.py seed by seed.
"""
import math
import torch
from torch.func import grad, jvp, vmap

torch.set_default_dtype(torch.float64)
F_ = torch.nn.functional
GROUPS = ("E", "R", "G", "U", "B", "W")


def phi_of(name):
    return {"sqrtsp": lambda z: torch.sqrt(F_.softplus(z)), "id": lambda z: z}[name]


def cfg_of(D, V, P, k, kappa, F, stream="raw", frozen_E=False, lam=None, route="raw", opt=("sign",), phi="sqrtsp",
           x0=None):
    """x0: one fixed embedding vector used for every token (P = 1 checks at a fixed stream)."""
    return dict(D=D, V=V, P=P, k=k, N=round(k / kappa), F=F, stream=stream, frozen_E=frozen_E, route=route, opt=opt,
                phi=phi, lam=lam or {}, x0=x0, sig=dict(E=1.0, r=D ** -0.5, **{"in": D ** -0.5}, W=D ** -0.5, out=F ** -0.5))


def mup_lam(D, F):
    """The prompts' mu-P multipliers: embedding 1; router, G, U, readout 1/D; B 1/F."""
    return dict(E=1.0, R=1 / D, G=1 / D, U=1 / D, B=1 / F, W=1 / D)


def init(cfg, S, gen):
    D, V, N, F, s = cfg["D"], cfg["V"], cfg["N"], cfg["F"], cfg["sig"]
    n = lambda *shape, sd: torch.randn(S, *shape, generator=gen) * sd
    E = n(D, V, sd=s["E"]) if cfg.get("x0") is None else cfg["x0"][None, :, None].expand(S, D, V).clone()
    return dict(E=E, R=n(N, D, sd=s["r"]), G=n(N, F, D, sd=s["in"]), U=n(N, F, D, sd=s["in"]),
                B=n(N, D, F, sd=s["out"]), W=n(V, D, sd=s["W"]))


def stream(E, toks, cfg):
    x = E[:, toks].T
    if cfg["stream"] == "norm":
        x = math.sqrt(cfg["D"]) * x / x.norm(dim=1, keepdim=True)
    elif cfg["stream"] == "rms":
        x = x / torch.sqrt((x * x).mean(dim=1, keepdim=True) + cfg.get("rms_eps", 1e-6))
    return x


def members(th, toks, sel, cfg):
    """Gates w (P,k) as they multiply v (raw score, or score renormalised over the selected set) and values v (P,k,D)."""
    x = stream(th["E"], toks, cfg)
    phi = phi_of(cfg["phi"])
    z = torch.gather(x @ th["R"].T, 1, sel)
    Gx = torch.einsum("nfd,pd->pnf", th["G"], x)
    Ux = torch.einsum("nfd,pd->pnf", th["U"], x)
    idx = sel[..., None].expand(-1, -1, cfg["F"])
    a = torch.gather(F_.silu(Gx) * Ux, 1, idx)
    v = torch.einsum("pkdf,pkf->pkd", th["B"][sel], a)
    s = phi(z)
    w = s / s.sum(1, keepdim=True) if cfg["route"] == "norm" else s
    return w, v


def loss(th, toks, labels, sel, cfg):
    w, v = members(th, toks, sel, cfg)
    out = stream(th["E"], toks, cfg) + (w[..., None] * v).sum(1)
    return F_.cross_entropy(out @ th["W"].T, labels)


def step_dir(g, cfg):
    if cfg["opt"][0] == "sign":
        return -torch.sign(g)
    return -g / (g.abs() + cfg["opt"][1])


def one(th, toks, labels, sel, cfg):
    g = grad(loss)(th, toks, labels, sel, cfg)
    H = {n: cfg["lam"].get(n, 1.0) * step_dir(g[n], cfg) for n in th}
    if cfg["frozen_E"]:
        H["E"] = torch.zeros_like(H["E"])
    (w, v), (wd, vd) = jvp(lambda t: members(t, toks, sel, cfg), (th,), (H,))
    X = wd[..., None] * vd
    tot = X.sum(1)
    diag = (X * X).sum()
    return (tot * tot).sum() - diag, diag, (wd * wd).sum(), (vd * vd).sum()


def batch(cfg, S, gen):
    th = init(cfg, S, gen)
    P, V, k = cfg["P"], cfg["V"], cfg["k"]
    toks = torch.randint(V, (S, P), generator=gen)
    labels = torch.randint(V, (S, P), generator=gen)
    x = vmap(lambda E, t: stream(E, t, cfg))(th["E"], toks)
    sel = torch.einsum("snd,spd->spn", th["R"], x).topk(k, dim=2).indices
    return vmap(lambda t, a, b, c: one(t, a, b, c, cfg))(th, toks, labels, sel)


def run(cfg, seeds, bs=256, seed=0):
    """rho_0 and its delta-method s.e.; also the mean squared gate and value tangents."""
    gen = torch.Generator().manual_seed(seed)
    out = [batch(cfg, min(bs, seeds - i), gen) for i in range(0, seeds, bs)]
    num, den, wd, vd = (torch.cat(c) for c in zip(*out))
    r = num.sum() / den.sum()
    se = (num - r * den).std() * math.sqrt(len(num)) / den.sum()
    k = cfg["k"]
    return dict(rho=(r / (k - 1)).item(), se=(se / (k - 1)).item(), wd2=wd.mean().item(), vd2=vd.mean().item())
