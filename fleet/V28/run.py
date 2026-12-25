"""F200-V28: optimal-lr drift vs fluctuation for a muP two-layer ReLU net (SGD, Adam)."""
import argparse, json, math, time
import torch

D, K, B, NOISE = 8, 4, 16, 0.5
p = argparse.ArgumentParser()
p.add_argument("--opt", choices=["sgd", "adam"], required=True)
p.add_argument("--feat", choices=["gauss", "orth"], default="gauss")
p.add_argument("--widths", default="64,128,256,512,1024,2048,4096,8192")
p.add_argument("--seeds", type=int, default=48)
p.add_argument("--seed0", type=int, default=0)
p.add_argument("--steps", type=int, default=300)
p.add_argument("--lrs", required=True, help="log2 lr grid: lo,hi,count")
p.add_argument("--out", required=True)
a = p.parse_args()
torch.set_num_threads(4)

# Fixed task (teacher, data stream, test set) shared by every width and seed: seeds vary the init only.
g = torch.Generator().manual_seed(12345)
Wt, vt = torch.randn(K, D, generator=g), torch.randn(K, generator=g)
teacher = lambda x: torch.relu(x @ Wt.T / math.sqrt(D)) @ vt / math.sqrt(K)
xs = torch.randn(a.steps, B, D, generator=g)
ys = teacher(xs) + NOISE * torch.randn(a.steps, B, generator=g)
lo, hi, cnt = a.lrs.split(",")
log2lr = torch.linspace(float(lo), float(hi), int(cnt))

def init(n, seed):
    gi = torch.Generator().manual_seed(1_000_003 * seed + n)
    if a.feat == "gauss":
        W = torch.randn(n, D, generator=gi)
    else:  # stacked random orthogonal DxD blocks, rows of norm sqrt(D): sum_i w_i w_i^T = n I exactly
        W = torch.cat([torch.linalg.qr(torch.randn(D, D, generator=gi))[0] * math.sqrt(D) for _ in range(n // D)])
    return W, torch.randn(n, generator=gi)

def run(n):
    S, L = a.seeds, len(log2lr)
    Ws, vs = zip(*(init(n, a.seed0 + s) for s in range(S)))
    W = torch.stack(Ws)[:, None].expand(S, L, n, D).clone()  # same init across the lr grid (common random numbers)
    v = torch.stack(vs)[:, None].expand(S, L, n).clone()
    lr = (2.0 ** log2lr)[None, :]
    # muP (mean-field form): f = (1/n) sum_i v_i relu(w_i.x/sqrt(D)); SGD lr scales as n, Adam lr is O(1).
    eta = (lr * n if a.opt == "sgd" else lr)[..., None]
    mW = torch.zeros_like(W); sW = torch.zeros_like(W); mv = torch.zeros_like(v); sv = torch.zeros_like(v)
    b1, b2, eps = 0.9, 0.999, 1e-8 / n
    online = torch.zeros(S, L)  # metric: mean prequential (fresh-batch) loss over the second half of training
    for t in range(a.steps):
        x, y = xs[t], ys[t]
        pre = torch.einsum("slnd,bd->slbn", W, x) / math.sqrt(D)
        h = torch.relu(pre)
        f = torch.einsum("slbn,sln->slb", h, v) / n
        if t >= a.steps // 2:
            online += 0.5 * ((f - y) ** 2).mean(-1) / (a.steps - a.steps // 2)
        r = (f - y) / B  # d(0.5*mean sq)/df
        gv = torch.einsum("slb,slbn->sln", r, h) / n
        gpre = r[..., None] * v[:, :, None, :] / n * (pre > 0)
        gW = torch.einsum("slbn,bd->slnd", gpre, x) / math.sqrt(D)
        if a.opt == "sgd":
            W -= eta[..., None] * gW
            v -= eta * gv
        else:
            c1, c2 = 1 - b1 ** (t + 1), 1 - b2 ** (t + 1)
            for P, G, M, Q, e in ((W, gW, mW, sW, eta[..., None]), (v, gv, mv, sv, eta)):
                M.mul_(b1).add_(G, alpha=1 - b1)
                Q.mul_(b2).addcmul_(G, G, value=1 - b2)
                P -= e * (M / c1) / ((Q / c2).sqrt() + eps)
    return torch.nan_to_num(online, nan=float("inf"))

res = {"args": vars(a), "log2lr": log2lr.tolist(), "loss": {}}
for n in map(int, a.widths.split(",")):
    t0 = time.time()
    res["loss"][n] = run(n).tolist()
    print(n, f"{time.time() - t0:.1f}s", flush=True)
    json.dump(res, open(a.out, "w"))
