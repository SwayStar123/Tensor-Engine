"""Task A: growth of the inputs' shared direction along Engine-arm training (held-out windows, every step to 16).

    python spike.py OUT.json --width 256 --lr -8 --batch 8 --steps 256 --warmup 0.02 --head-dim 64 --seed 1 --data real
"""
import argparse, json, math, time
from num_common import *
from num_common import V, UNIGRAM, cfg2, data_fn, train2

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--width", type=int, default=256)
ap.add_argument("--lr", type=float, default=-8.0)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--steps", type=int, default=256)      # the schedule's length (round 1: 256 -> warmup 5)
ap.add_argument("--warmup", type=float, default=None)   # warmup_frac; None keeps the plan's 0.02
ap.add_argument("--head-dim", type=int, default=64)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--data", default="real")
ap.add_argument("--stop", type=int, default=64)
a = ap.parse_args()
TIMES = sorted(set(range(17)) | {24, 32, 48, 64})
TIMES = [t for t in TIMES if t <= a.stop]
HELD = 16                                   # sequences per held-out half (2 x 16 x 128 = 4096 positions)

cfg = cfg2(a.width, a.lr, a.seed, a.batch, a.steps, a.head_dim, a.warmup)
data = data_fn(a.data)
p = torch.from_numpy(np.load(UNIGRAM))
held_sets = {"real": [windows(np.random.default_rng(12345 + i), HELD, val=True) for i in (0, 1)]}
if a.data == "uniform":
    held_sets["own"] = [data(np.random.default_rng(22345 + i), HELD, True) for i in (0, 1)]
ell = torch.log(torch.clamp(p, min=0.5 / 134.2e6)).float()   # zero counts floored at half a count


def input_stats(XA, XB):
    X = torch.cat([XA, XB]).double()
    P, n = X.shape
    m = X.mean(0)
    ms = float((X * X).sum(1).mean())
    C = X.T @ X / P
    ev, evec = torch.linalg.eigh(C)
    v1 = evec[:, -1]
    A, B = XA.double(), XB.double()
    s, sh = float((A * A).sum() / (A.shape[0] * n)), float((B * B).sum() / (B.shape[0] * n))
    q = ((A @ B.T / n) ** 2).sum(1)
    inv_u = float(q.mean()) / (B.shape[0] * s * sh) - 1 / n
    return {"s_share": float(m @ m) / ms, "top1": float(ev[-1] / ev.sum()),
            "P_x": 1 / inv_u if inv_u > 0 else math.inf,
            "cos_top_mean": abs(float(v1 @ m)) / float(m.norm()), "ms": ms}


@torch.no_grad()
def measure(model, held):
    caps = {}
    hooks = []

    def pre(name):
        def h(mod, inp):
            caps.setdefault(name, []).append(inp[0].detach().reshape(-1, inp[0].shape[-1]))
        return h
    for i, blk in enumerate(model.blocks):
        hooks += [blk.register_forward_pre_hook(pre(f"b{i}.stream")),
                  blk.mixer.wq.register_forward_pre_hook(pre(f"b{i}.wq")),
                  blk.mixer.wo.register_forward_pre_hook(pre(f"b{i}.wo")),
                  blk.mlp.w1.register_forward_pre_hook(pre(f"b{i}.w1")),
                  blk.mlp.w2.register_forward_pre_hook(pre(f"b{i}.w2"))]
    hooks += [model.norm.register_forward_pre_hook(pre("final.stream")),
              model.out.register_forward_pre_hook(pre("head"))]
    model.eval()
    halves = []
    pisum, cnt = torch.zeros(V, dtype=torch.float64), 0
    for x, _ in held:
        for i in range(0, len(x), 4):
            lg = model(x[i:i + 4]).flatten(0, 1)
            pisum += torch.softmax(lg, -1).double().sum(0)
            cnt += lg.shape[0]
            del lg
        halves.append({k: torch.cat(v) for k, v in caps.items()})
        caps.clear()
    model.train()
    for h in hooks:
        h.remove()
    row = {k: input_stats(halves[0][k], halves[1][k]) for k in halves[0]}
    pibar = pisum / cnt
    pd = p.double()
    nz = pd > 0
    row["softmax"] = {"inv_sum_pibar2": float(1 / (pibar * pibar).sum()),
                      "KL_unigram_pibar": float((pd[nz] * (pd[nz] / pibar[nz]).log()).sum())}
    # head-input mean vs the head's unigram directions
    W = model.out.weight.detach().double()
    xbar = torch.cat([halves[0]["head"], halves[1]["head"]]).double().mean(0)
    lc = ell.double() - (pd * ell.double()).sum()              # p-centred log unigram
    w = pd                                                       # p-weighted least squares: min sum_v p_v (W u - lc)_v^2
    G = W.T @ (W * w[:, None])
    u_ls = torch.linalg.solve(G, W.T @ (w * lc))
    fit = W @ u_ls
    r2 = 1 - float((w * (fit - lc) ** 2).sum() / (w * lc ** 2).sum())
    u_g = W.T @ (pd - 1 / V)                                     # first-step mean-input push direction
    logit = W @ xbar
    lcen = logit - (pd * logit).sum()
    cos = lambda a, b: float(a @ b / (a.norm() * b.norm()))
    row["head_dir"] = {"cos_xbar_uls": cos(xbar, u_ls), "r2_uls": r2, "cos_xbar_ug": cos(xbar, u_g),
                       "pcorr_meanlogit_logp": float((pd * lcen * lc).sum() / math.sqrt((pd * lcen**2).sum() * (pd * lc**2).sum())),
                       "proj_xbar_on_uls_over_norm": float(xbar @ u_ls / u_ls.norm()) / float(xbar.norm())}
    return row


def cotangent_share(model, held):
    """gamma_t: |mean_p delta_p|^2 / mean_p |delta_p|^2, delta_p = d(per-position CE)/d(final stream x_p), first half."""
    cap = {}
    h = model.norm.register_forward_pre_hook(lambda mod, inp: cap.__setitem__("x", inp[0]))
    model.eval()
    ds = []
    x, y = held[0]
    for i in range(0, len(x), 4):
        lg = model(x[i:i + 4])
        loss = F.cross_entropy(lg.flatten(0, 1), y[i:i + 4].flatten(), reduction="sum")
        ds.append(torch.autograd.grad(loss, cap["x"])[0].detach().reshape(-1, cap["x"].shape[-1]))
        del lg, loss
    model.train()
    h.remove()
    D = torch.cat(ds).double()
    m = D.mean(0)
    return {"gamma": float(m @ m) / float((D * D).sum(1).mean())}


result = {"args": vars(a), "config": {"warmup_frac": cfg.warmup_frac, "final_lr_frac": cfg.final_lr_frac,
                                       "warmup_steps": max(1, round(a.steps * cfg.warmup_frac)),
                                       "head_dim": cfg.head_dim, "ema_halflife": cfg.ema_halflife},
          "rows": {}}
t0 = time.time()


def cb(t, model):
    if t not in TIMES:
        return
    result["rows"][t] = {name: measure(model, held) for name, held in held_sets.items()}
    for name, held in held_sets.items():
        result["rows"][t][name]["cotangent"] = cotangent_share(model, held)
    r = result["rows"][t]["real"]
    print(f"t={t} w1b2 s={r['b2.w1']['s_share']:.3f} Px={r['b2.w1']['P_x']:.1f} head s={r['head']['s_share']:.3f} "
          f"Px={r['head']['P_x']:.1f} g={r['cotangent']['gamma']:.3f} 1/sum={r['softmax']['inv_sum_pibar2']:.0f} ({time.time()-t0:.0f}s)", flush=True)


model, losses, sched, _, _ = train2(cfg, a.steps, a.stop, data, data_seed=a.seed, callback=cb)
result["train_loss"] = losses
result["schedule"] = sched
result["wall_s"] = time.time() - t0
json.dump(result, open(a.out, "w"), indent=1)
print("done", result["wall_s"])
