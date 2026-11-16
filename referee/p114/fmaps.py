"""P114 §3.2: fixed-head forward covariance maps (3.7)-(3.10) against executed blocks at increasing width.
Executed: G_n = F^T F / n over the M = (B+1) T positions, F = block(RMSNorm(W0 X)), averaged over seeds.
Predicted: Phi(N) with N the limit normalised input Gram, by Monte Carlo over the head law (preactivations drawn
directly from N(0, N), not through weights). A control (a plausible wrong map) must be rejected at the largest width."""
import math
import numpy as np
import torch
from net import Net, rms, silu

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
g = torch.Generator().manual_seed(77)
NF = 0
proto = Net(["mlp"], 8, 1, seed=0)
X = proto.X.reshape(-1, 6)                                    # (M, d0)
Bq, T = proto.B + 1, proto.T
M = Bq * T
Q0 = X @ X.T / 6
s = torch.sqrt(Q0.diag() + proto.eps)
N = Q0 / torch.outer(s, s)
L = torch.linalg.cholesky(N + 1e-12 * torch.eye(M))
LQ = torch.linalg.cholesky(Q0 + 1e-12 * torch.eye(M))
DH, EPSH = proto.dh, proto.eps_h


def gauss(H, d=None):
    """H draws (or H x d) of M-vectors ~ N(0, N)."""
    shape = (H, M) if d is None else (H, d, M)
    return torch.randn(*shape, generator=g) @ L.T


def heads(kind, H):
    """Per-head outputs (H, M, channels) whose E[out out^T]/channels is Phi, and a control version."""
    if kind == "mlp":                                          # control: the unnormalised Gram Q0 instead of N
        xi = torch.randn(H, M, generator=g)
        return torch.tanh(xi @ L.T)[..., None], torch.tanh(xi @ LQ.T)[..., None]
    if kind == "swiglu":                                       # control: drops the N_st factor (value independent)
        Gg, Gv = gauss(H), gauss(H)
        return (silu(Gg) * Gv)[..., None], (silu(Gg) * torch.randn(H, M, generator=g))[..., None]
    q, k, v = (gauss(H, DH).transpose(1, 2).reshape(H, Bq, T, DH) for _ in range(3))
    if kind == "attn":
        sc = torch.einsum("hbtd,hbud->hbtu", q, k) / DH
        sc = sc.masked_fill(~torch.ones(T, T, dtype=torch.bool).tril(), float("-inf"))
        P = torch.softmax(sc, -1)
        Pbar = P.mean(0, keepdim=True).expand_as(P)                  # control: attention weights replaced by their mean
        return (torch.einsum("hbtu,hbud->hbtd", P, v).reshape(H, M, DH),
                torch.einsum("hbtu,hbud->hbtd", Pbar, v).reshape(H, M, DH))
    # gdn
    q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    k = k / k.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    beta = torch.sigmoid(gauss(H).reshape(H, Bq, T))
    dec = torch.sigmoid(gauss(H).reshape(H, Bq, T))
    gate = silu(gauss(H, DH).transpose(1, 2).reshape(H, Bq, T, DH))

    def scan(vv):
        St = torch.zeros(H, Bq, DH, DH)
        outs = []
        for t in range(T):
            kt, qt, bt, at = k[:, :, t], q[:, :, t], beta[:, :, t, None, None], dec[:, :, t, None, None]
            Sk = torch.einsum("hbvk,hbk->hbv", St, kt)
            St = at * (St - bt * Sk[..., None] * kt[..., None, :]) + bt * vv[:, :, t, :, None] * kt[..., None, :]
            outs.append(torch.einsum("hbvk,hbk->hbv", St, qt))
        return (rms(torch.stack(outs, 2), EPSH) * gate).reshape(H, M, DH)
    vind = torch.randn(H, Bq, T, DH, generator=g)                     # control: v independent across positions
    return scan(v), scan(vind)


def predict(kind, H=400_000, chunk=50_000):
    acc, accc = 0, 0
    for _ in range(H // chunk):
        o, oc = heads(kind, chunk)
        acc = acc + torch.einsum("hmc,hpc->mp", o, o) / (o.shape[-1] * H)
        accc = accc + torch.einsum("hmc,hpc->mp", oc, oc) / (oc.shape[-1] * H)
    return acc, accc


def executed(kind, n, seeds):
    Gs = []
    for i in range(seeds // 8):
        net = Net([kind], n, 8, seed=5000 + 17 * n + i)
        x = torch.einsum("snd,btd->sbtn", net.P["W0"], net.X)
        F = net.block(0, kind, net.P, x).reshape(8, M, n)
        Gs.append(torch.einsum("smn,spn->smp", F, F) / n)
    return torch.cat(Gs)


for kind in ("mlp", "swiglu", "attn", "gdn"):
    phi, ctrl = predict(kind)
    rows = []
    for n in (64, 256, 1024):
        G = executed(kind, n, (64 if n < 1024 else 32) * (4 if kind == "mlp" else 1))
        m, se = G.mean(0), G.std(0) / math.sqrt(G.shape[0])
        dev = ((m - phi).abs() / (se + 1e-3 * phi.abs().max())).max().item()     # 0.1% floor for the Phi MC error
        dc = ((m - ctrl).abs() / (se + 1e-3 * phi.abs().max())).max().item()
        rows.append((n, (m - phi).abs().max().item(), dev, dc))
        print(f"   {kind} n={n}: max|E G_n - Phi| = {rows[-1][1]:.2e} (max z {dev:.1f}); control max z {dc:.1f}")
    ok = rows[-1][2] < 5 and rows[-1][3] > 10
    NF += not ok
    print(f"{'PASS' if ok else 'FAIL'}  ({ {'mlp': '3.7', 'swiglu': '3.8', 'attn': '3.9', 'gdn': '3.10'}[kind]}) {kind} "
          f"forward map at n=1024 (z < 5) and its control rejected (z > 10)")
print(f"fmaps.py: {NF} FAIL")
