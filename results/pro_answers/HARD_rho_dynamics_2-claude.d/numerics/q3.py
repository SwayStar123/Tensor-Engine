"""Round-2 refocus: (i) the rho = 0 end c = c0 L^-1/2 at T > 1 (makeup, stream norm vs L);
(ii) run-measurable premises for J = Theta(L) at c = c0/L (displacement along a direction, per-step first-order
loss change per block, net/gross travel). python q3.py half|one"""
import json, math, sys, time, warnings
import torch
import lib
from lib import Net, rmsnorm, DT
warnings.filterwarnings("ignore")
torch.set_num_threads(1)
stage = sys.argv[1]
fh = open(f"out/q3_{stage}.jsonl", "a")
t0 = time.time()
N, P = 512, 64


def unit(a):
    return a / a.norm()


@torch.no_grad()
def measure(net, c, x, y):
    """Pooled over probe inputs and coordinates. J_w = <w, h_{L+1}-h_1>^2 / (c^2 D) <= J for any pooled-unit w."""
    h = x @ net.E.T / math.sqrt(net.d0)
    h1, h0 = h.clone(), h.clone()
    D = 0.0
    for l in range(net.L):
        g = torch.relu(rmsnorm(h) @ net.W1[l].T) @ net.W2[l].T
        D += float(g.double().pow(2).sum())
        h = h + c * g
        h0 = h0 + c * torch.relu(rmsnorm(h0) @ net.W1_0[l].T) @ net.W2_0[l].T
    dh = h - h1
    Q = float(dh.double().pow(2).sum()) / c ** 2
    rms = h.pow(2).mean(-1, keepdim=True).sqrt()
    u = h / rms
    f = u @ net.w / net.n
    grad = (net.w[None, :] - u * (u @ net.w)[:, None] / net.n) / (net.n * rms)  # d f / d h_{L+1}, per input
    dirs = dict(read=unit(grad), lossgrad=unit((f - y)[:, None] * grad), moved=unit(h - h0),
                target=unit(y[:, None] * grad), embed=unit(x[:, :1] * net.E[:, 0][None, :]))
    J = Q / D
    out = dict(J=J, rho=(J - 1) / (net.L - 1), D=D, Q=Q, s=float((dh.pow(2).sum() / h1.pow(2).sum()).sqrt()),
               hgrow=float(h.pow(2).sum() / h1.pow(2).sum()), loss=float(0.5 * (f - y).pow(2).mean()),
               moved_rel=float(((h - h0).pow(2).sum() / h1.pow(2).sum()).sqrt()))
    for k, w in dirs.items():
        d = float((w * dh).sum())
        out["Jw_" + k] = d * d / (c * c * D)
        out["disp_" + k] = d / float(h1.norm())  # signed, in units of ||h_1||
    return out


def run(tag, L, c, eta, TL, seed, B=128, kind="lin", opt="sign", eta_out=0.05, n=N, **kw):
    net = Net(n, L, 32, seed)
    gp = torch.Generator().manual_seed(77_000 + seed)
    px = torch.randn(P, 32, generator=gp, dtype=DT)
    py = lib.teacher(px, kind, gp)
    g = torch.Generator().manual_seed(10_000 + seed)
    params = net.W1 + net.W2 + [net.w]
    lrs = [eta / n] * (2 * L) + [eta_out]
    mom = [torch.zeros_like(p) for p in params]
    var = [torch.zeros_like(p) for p in params]
    gross = [0.0] * (2 * L)
    steps = []
    res = {}
    for t in range(max(TL) + 1):
        if t in TL:
            res[t] = measure(net, c, px, py)
        if t == max(TL):
            break
        x = torch.randn(B, 32, generator=g, dtype=DT)
        y = lib.teacher(x, kind, g)
        loss = 0.5 * (net.forward(x, c) - y).pow(2).mean()
        grads = torch.autograd.grad(loss, params)
        with torch.no_grad():
            fo = [0.0] * (L + 1)
            for i, (p, gr, lr) in enumerate(zip(params, grads, lrs)):
                if opt == "sign":
                    st = torch.sign(gr)
                else:
                    mom[i].mul_(0.9).add_(gr, alpha=0.1)
                    var[i].mul_(0.999).addcmul_(gr, gr, value=0.001)
                    st = (mom[i] / (1 - 0.9 ** (t + 1))) / ((var[i] / (1 - 0.999 ** (t + 1))).sqrt() + 1e-12)
                p.add_(st, alpha=-lr)
                fo[i % L if i < 2 * L else L] += -lr * float((gr * st).sum())  # first-order loss change, per block
                if i < 2 * L:
                    gross[i] += lr * float(st.norm())
            after = float(0.5 * (net.forward(x, c) - y).pow(2).mean())
            steps.append(dict(loss=float(loss), actual=after - float(loss), fo_blocks=sum(fo[:L]), fo_read=fo[L],
                              neg_frac=sum(v < 0 for v in fo[:L]) / L, fo_min=min(fo[:L]), fo_max=max(fo[:L])))
    with torch.no_grad():
        eff = [float((p - p0).norm()) / gr_ for p, p0, gr_ in zip(params[:2 * L], net.W1_0 + net.W2_0, gross)] if gross[0] > 0 else [float("nan")]
    for T in TL:
        st = steps[:T]
        fh.write(json.dumps(dict(tag=tag, L=L, c=c, eta=eta, T=T, Tmax=max(TL), seed=seed, B=B, kind=kind, opt=opt, eta_out=eta_out, n=n,
                                 eff=sum(eff) / len(eff), neg_frac=(sum(v["neg_frac"] for v in st) / T if T else None),
                                 actual=sum(v["actual"] for v in st), fo=sum(v["fo_blocks"] + v["fo_read"] for v in st), fo_blocks=sum(v["fo_blocks"] for v in st),
                                 up_steps=sum(v["actual"] > 0 for v in st), blk_spread=(max(v["fo_min"] / v["fo_max"] for v in st) if T else None), **kw, **res[T])) + "\n")
    fh.flush()


LS = [4, 8, 16, 32, 64]
TL = [0, 2, 5, 20]
if stage == "half":
    for opt in ["sign", "adam"]:
        for kind in ["lin", "he2"]:
            for B in [128, 1]:
                for s in range(3):
                    for L in LS:
                        run("half", L, L ** -0.5, 0.3, TL, s, B=B, kind=kind, opt=opt, cfg="base")
                print("half", opt, kind, B, round(time.time() - t0), flush=True)
    for name, cf in [("rand", dict(kind="rand")), ("rand B=1", dict(kind="rand", B=1)), ("rand adam", dict(kind="rand", opt="adam")),
                     ("eta=3", dict(eta=3.0)), ("eta_out=1", dict(eta_out=1.0)), ("eta=0.03", dict(eta=0.03))]:
        for s in range(3):
            for L in LS:
                run("half_x", L, L ** -0.5, cf.get("eta", 0.3), TL, s, cfg=name, **{k: v for k, v in cf.items() if k != "eta"})
        print("half_x", name, round(time.time() - t0), flush=True)
if stage == "one":
    for opt in ["sign", "adam"]:
        for kind in ["lin", "he2"]:
            for B in [128, 1]:
                for s in range(3):
                    for L in [4, 64]:
                        run("one", L, 1.0 / L, 0.3, TL, s, B=B, kind=kind, opt=opt, cfg="base")
                print("one", opt, kind, B, round(time.time() - t0), flush=True)
    for name, cf in [("rand", dict(kind="rand")), ("eta=3", dict(eta=3.0))]:
        for s in range(3):
            for L in [4, 64]:
                run("one_x", L, 1.0 / L, cf.get("eta", 0.3), TL, s, cfg=name, **{k: v for k, v in cf.items() if k != "eta"})
        print("one_x", name, round(time.time() - t0), flush=True)
