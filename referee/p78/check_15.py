"""Eq. (15)'s premise: every update sign entering X (all but W's) depends on B only through W B, so resampling B's component off W's row space
leaves all signs unchanged; and the conditional cross moment over that resampling is dw_e dw_f <m_e, m_f>."""
import torch
from sim import b1_cfg, init, loss, members, stream
from torch.func import jvp

cfg = b1_cfg(16, 4, 4, 3, 0.5, 4)
for stream_mode in ("raw", "norm"):
    cfg["stream"] = stream_mode
    gen = torch.Generator().manual_seed(1)
    th = init(cfg, gen)
    toks, labels = torch.randint(4, (4,), generator=gen), torch.randint(4, (4,), generator=gen)
    sel = torch.einsum("nd,pd->pn", th["R"], stream(th, toks, cfg)).topk(cfg["k"], dim=1).indices
    Pw = th["W"].T @ torch.linalg.pinv(th["W"] @ th["W"].T) @ th["W"]

    def signs(t):
        leaves = {n: t[n].clone().requires_grad_(True) for n in t}
        g = torch.autograd.grad(loss(leaves, toks, labels, sel, cfg), list(leaves.values()))
        return {n: -torch.sign(gi) for n, gi in zip(t, g)}

    H0 = signs(th)
    same, cross, diag = 0, [], []
    for i in range(4000):
        Bn = Pw @ th["B"] + (torch.eye(16) - Pw) @ (torch.randn(th["B"].shape, generator=gen) * cfg["sig"]["out"])
        t = {**th, "B": Bn}
        H = signs(t)
        same += all(torch.equal(H[n], H0[n]) for n in H if n != "W")   # W never enters X
        (s, a, v), (sd, ad, vd) = jvp(lambda q: members(q, toks, sel, cfg), (t,), (H,))
        X = sd[..., None] * vd
        cross.append(((X.sum(1) ** 2).sum() - (X * X).sum()).item())
    (s, a, v), (sd, ad, vd) = jvp(lambda q: members(q, toks, sel, cfg), (th,), (H0,))
    m = torch.einsum("pkdf,pkf->pkd", th["B"][sel], ad) @ Pw.T + torch.einsum("pkdf,pkf->pkd", H0["B"][sel], a)
    Y = sd[..., None] * m
    pred = ((Y.sum(1) ** 2).sum() - (Y * Y).sum()).item()
    c = torch.tensor(cross)
    print(stream_mode, "signs unchanged in", same, "/ 4000; cross mean", c.mean().item(), "+-",
          (c.std() / 63.2).item(), "eq. (15)", pred)
