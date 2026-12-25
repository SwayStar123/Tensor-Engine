"""F200-V17 measurement: one pre-norm attention block with QK-norm, plain torch (float64)."""
import json
import sys

import torch

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
H = 2
STEPS = 100
WIDTHS = (64, 128, 256, 512, 1024)
SEEDS = (0, 1, 2)
BASE = 64        # reference width for the base constants


def rms(x):
    return x.pow(2).mean().sqrt().item()


def unit(x):
    return x / x.pow(2).mean(-1, keepdim=True).sqrt()


class Net:
    def __init__(self, n, seed, vocab, batch, seq, placement="A", unembed_exp=-0.5):
        g = torch.Generator().manual_seed(seed)
        hd = n // H
        self.n, self.hd = n, hd
        c = 1.0 / hd                       # the n^-1 score scale, placed by `placement`
        self.c_q, self.c_k, self.s = {"A": (1.0, 1.0, c), "B": (c, 1.0, 1.0), "C": (c ** 0.5, c ** 0.5, 1.0)}[placement]
        rand = lambda *shape: torch.randn(*shape, generator=g)
        self.p = {
            "embed": rand(vocab, n),
            "W_q": rand(n, n) / n ** 0.5, "W_k": rand(n, n) / n ** 0.5, "W_v": rand(n, n) / n ** 0.5,
            "W_o": rand(n, n) / n ** 0.5,
            "unembed": rand(n, vocab) * n ** unembed_exp,
            "g_q": torch.full((hd,), self.c_q), "g_k": torch.full((hd,), self.c_k),
        }
        for v in self.p.values():
            v.requires_grad_(True)
        self.tokens = torch.randint(0, vocab, (batch, seq), generator=g)
        self.targets = torch.randint(0, vocab, (batch, seq), generator=g)
        self.noise = torch.Generator().manual_seed(10_000 + seed)

    def forward(self, redraw=False):
        p = self.p
        x = p["embed"][self.tokens]
        a = unit(x)
        split = lambda y: y.view(*y.shape[:2], H, self.hd).transpose(1, 2)       # (B, H, T, hd)
        q, k, v = (split(a @ p[w]) for w in ("W_q", "W_k", "W_v"))
        khat = unit(torch.randn(k.shape, generator=self.noise)) if redraw else unit(k)
        scores = self.s * torch.einsum("bhti,bhsi->bhts", unit(q) * p["g_q"], khat * p["g_k"])
        scores.retain_grad()
        o = (scores.softmax(-1) @ v).transpose(1, 2).reshape(x.shape)
        h = x + o @ p["W_o"]
        logits = unit(h) @ p["unembed"]
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), self.targets.flatten())
        return scores, loss


def run(n, seed, opt="adam", train="all", placement="A", redraw=False, gain_lr_exp=None, vocab=4, batch=8, seq=8,
        lr=3e-3, steps=STEPS, keep=False):
    net = Net(n, seed, vocab, batch, seq, placement)
    r = n / BASE
    names = {"all": list(net.p), "gain": ["g_q", "g_k"], "qk": ["W_q", "W_k"]}[train]
    scale = {"g_q": net.c_q, "g_k": net.c_k}       # abc rescaling of a gain's lr (and 1 / eps)
    groups = []
    for name in names:
        if opt == "adam":
            exp = {"embed": 0, "g_q": 0, "g_k": 0}.get(name, -1)
            group = {"lr": lr * r ** exp * scale.get(name, 1.0), "eps": 1e-30 / scale.get(name, 1.0)}
        else:
            group = {"lr": lr * r ** gain_lr_exp}
        groups.append({"params": [net.p[name]], **group})
    optim = torch.optim.Adam(groups, betas=(0.9, 0.999)) if opt == "adam" else torch.optim.SGD(groups)
    out, traj = {}, []
    for step in range(steps + 1):
        scores, loss = net.forward(redraw)
        if step == 0:
            s0 = scores.detach().clone()
            optim.zero_grad()
            loss.backward()
            out.update(init_score=rms(s0), score_grad=rms(scores.grad) * scores.numel(),
                       gain_grad=rms(net.p["g_q"].grad) if "g_q" in names else None, loss0=loss.item())
        if redraw:   # the change the trained gains make on a fresh khat draw
            with torch.no_grad():
                change = fresh_change(net)
        else:
            change = scores.detach() - s0
        if keep:
            traj.append(scores.detach().clone())
        if step in (1, 10, 100):
            out[f"d{step}"] = rms(change)
        if step == steps:
            break
        if step:
            optim.zero_grad()
            loss.backward()
        optim.step()
    out["loss_end"] = loss.item()
    return (out, traj) if keep else out


def fresh_change(net):
    """Control read: s * sum_i (g_q g_k - init)_i qhat_i khat_i on a fresh khat draw."""
    p = net.p
    a = unit(p["embed"][net.tokens])
    q = (a @ p["W_q"]).view(*a.shape[:2], H, net.hd).transpose(1, 2)
    khat = unit(torch.randn(q.shape, generator=net.noise))
    return net.s * torch.einsum("bhti,bhsi->bhts", unit(q) * (p["g_q"] * p["g_k"] - net.c_q * net.c_k), khat)


CONFIGS = {
    "adam_all": dict(),
    "adam_gain": dict(train="gain"),
    "adam_qk": dict(train="qk"),
    "sgd_gain_lr1": dict(opt="sgd", train="gain", gain_lr_exp=1, lr=1.0),
    "sgd_gain_lr0": dict(opt="sgd", train="gain", gain_lr_exp=0, lr=1.0),
    "control_redraw": dict(train="gain", redraw=True),
    "orig_v64_adam_all": dict(vocab=64, batch=16, seq=16),
    "orig_v64_adam_gain": dict(train="gain", vocab=64, batch=16, seq=16),
}


def gauge(n, seed):
    """P3: max over steps of ||S_X(t) - S_A(t)|| / ||S_A(t) - S_A(0)|| for X in B, C."""
    ref = run(n, seed, keep=True)[1]
    worst = {}
    for placement in "BC":
        other = run(n, seed, placement=placement, keep=True)[1]
        worst[placement] = max(((o - a).norm() / (a - ref[0]).norm()).item() for a, o in zip(ref[1:], other[1:]))
    return worst


if __name__ == "__main__":
    which = sys.argv[1]
    results = {}
    for n in WIDTHS:
        for seed in SEEDS:
            results[f"{n}/{seed}"] = gauge(n, seed) if which == "gauge" else run(n, seed, **CONFIGS[which])
            print(which, n, seed, results[f"{n}/{seed}"], flush=True)
    json.dump(results, open(f"{sys.argv[2]}/{which}.json", "w"), indent=1)
