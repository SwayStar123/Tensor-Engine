"""Round-2 trainer on top of round-1 core.py (same model, same RNG streams => same numbers for sign/lin).
Adds: light measurement on several probes, per-step diagnostics, net/gross travel, 'rand' labels."""
import math
import torch
import core
from core import Net, rmsnorm, DT


def teacher(x, kind, g=None):
    if kind == "rand":  # balanced labels independent of the input: population gradient vanishes
        return torch.randint(0, 2, (x.shape[0],), generator=g, dtype=DT) * 2 - 1
    return core.teacher(x, kind)


@torch.no_grad()
def light(net, c, x):
    """rho, J, makeup from the stream only (Q = ||sum U||^2, D = sum ||U_l||^2), pooled over probe and coordinates."""
    h = x @ net.E.T / math.sqrt(net.d0)
    h1 = h.clone()
    D = 0.0
    for l in range(net.L):
        g = torch.relu(rmsnorm(h) @ net.W1[l].T) @ net.W2[l].T
        D += float(g.double().pow(2).sum())
        h = h + c * g
    Q = float((h - h1).double().pow(2).sum()) / c ** 2
    f = rmsnorm(h) @ net.w / net.n
    J = Q / D
    return dict(rho=(J - 1) / (net.L - 1), J=J, s=float(((h - h1).pow(2).sum() / h1.pow(2).sum()).sqrt()),
                slope=float((f * x[:, 0]).mean() / x[:, 0].pow(2).mean()), frms=float(f.pow(2).mean().sqrt()))


def train(net, c, eta, T_list, B, kind, opt, data_seed, probes, eta_out=0.05, full=False, want_cos=False, diag=True):
    """Online training. probes: {name: x}. Returns {T: {name: metrics}} plus 'diag'."""
    g = torch.Generator().manual_seed(10_000 + data_seed)
    L = net.L
    params = net.W1 + net.W2 + [net.w]
    lrs = [eta / net.n] * L + [eta / net.m] * L + [eta_out]
    mom = [torch.zeros_like(p) for p in params] if opt == "adam" else None
    var = [torch.zeros_like(p) for p in params] if opt == "adam" else None
    gross = [0.0] * (2 * L)
    watch = [L // 2, L + L // 2]  # mid W1, mid W2
    prev = {}
    out, dg = {}, dict(loss=[], slope=[], agree=[])
    x = None
    for t in range(max(T_list) + 1):
        if t in T_list:
            out[t] = {}
            for name, px in probes.items():
                out[t][name] = core.measure(net, c, px, "lin" if kind == "rand" else kind, want_cos) if full else light(net, c, px)
            if x is not None:
                out[t]["lastbatch"] = light(net, c, x)
        if t == max(T_list):
            break
        x = torch.randn(B, net.d0, generator=g, dtype=DT)
        y = teacher(x, kind, g)
        f = net.forward(x, c)
        loss = 0.5 * (f - y).pow(2).mean()
        grads = torch.autograd.grad(loss, params)
        dg["loss"].append(float(loss))
        dg["slope"].append(float((f * y).mean() / y.pow(2).mean()))
        with torch.no_grad():
            ag = []
            for i, (p, gr, lr) in enumerate(zip(params, grads, lrs)):
                if opt == "sign":
                    st = torch.sign(gr)
                elif opt == "adam":
                    mom[i].mul_(0.9).add_(gr, alpha=0.1)
                    var[i].mul_(0.999).addcmul_(gr, gr, value=0.001)
                    st = (mom[i] / (1 - 0.9 ** (t + 1))) / ((var[i] / (1 - 0.999 ** (t + 1))).sqrt() + 1e-12)
                elif opt == "null":
                    st = torch.randint(0, 2, p.shape, generator=g, dtype=DT) * 2 - 1
                else:
                    raise ValueError(opt)
                p.add_(st, alpha=-lr)
                if i < 2 * L:
                    gross[i] += lr * float(st.norm())
                    if diag and i in watch:
                        if i in prev:
                            ag.append(float((st * prev[i]).sum() / (st.norm() * prev[i].norm())))
                        prev[i] = st
            if ag:
                dg["agree"].append(sum(ag) / len(ag))
    with torch.no_grad():
        W0 = net.W1_0 + net.W2_0
        net_tr = [float((p - p0).norm()) for p, p0 in zip(params[:2 * L], W0)]
    eff = [a / b if b > 0 else float("nan") for a, b in zip(net_tr, gross)]
    dg["eff_W1"] = sum(eff[:L]) / L
    dg["eff_W2"] = sum(eff[L:]) / L
    dg["eff_blocks"] = [(eff[l] + eff[L + l]) / 2 for l in range(L)]
    out["diag"] = dg
    return out


def probe_set(seed, d0=32, P=64, big=512):
    p = torch.randn(P, d0, generator=torch.Generator().manual_seed(77_000 + seed), dtype=DT)
    pb = torch.randn(big, d0, generator=torch.Generator().manual_seed(88_000 + seed), dtype=DT)
    return {"probe": p, "big": pb}


def c_of(rho, L, chat=1.0):
    return chat * (L * (1 + (L - 1) * max(rho, -0.9 / (L - 1)))) ** -0.5


def F(n, L, eta, T, seed, rho_in, B=128, kind="lin", opt="sign", data_seed=None, big=512):
    """One evaluation of the loop map with common random numbers (init, batches, probe fixed by seed)."""
    net = Net(n, L, 32, seed)
    r = train(net, c_of(rho_in, L), eta, [T], B, kind, opt, seed if data_seed is None else data_seed, probe_set(seed, big=big))
    m = r[T]
    d = r["diag"]
    return dict(rho_in=rho_in, rho=m["probe"]["rho"], rho_big=m["big"]["rho"], rho_train=m["lastbatch"]["rho"],
                slope=m["big"]["slope"], s=m["big"]["s"], loss=d["loss"], tslope=d["slope"], agree=d["agree"],
                eff1=d["eff_W1"], eff2=d["eff_W2"])
