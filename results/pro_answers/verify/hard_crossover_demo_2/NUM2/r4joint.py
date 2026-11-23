"""R4 request: first-order first-step change of the final normed stream h_L (input of `out`), per unit base lr, under
the Adam first step's sign update with the engine's per-group lr (weight decay excluded), at width 256 (head dim 64),
S = 1024, real text; and the head's own first-step logits change. Measured on the stepped batch (in-batch) and on
held-out windows of the same length.

    python r4joint.py OUT.json B [B ...]
"""
import json, math, sys, time
from num_common import *
from num_common import cfg2, tokens

EPS = (1e-3, 1e-4)        # central-difference steps along the tangent (forward AD is not implemented for CPU SDPA)


@torch.no_grad()
def central(model, params, tangent, x, eps):
    """(h, (h(θ+εΔ) − h(θ−εΔ))/2ε) in float64."""
    for n, p in params.items():
        p.add_(tangent[n], alpha=eps)
    hp = model(x)
    for n, p in params.items():
        p.add_(tangent[n], alpha=-2 * eps)
    hm = model(x)
    for n, p in params.items():
        p.add_(tangent[n], alpha=eps)
    return model(x), (hp - hm) / (2 * eps)

S, WIDTH, LOG2_LR, HELD = 1024, 256, -8.0, 4
out = sys.argv[1]
batches = [int(b) for b in sys.argv[2:]]


def wins(rng, count, val=False):
    t = tokens()
    n = len(t)
    lo, hi = (n - 2_000_000, n - S - 2) if val else (0, n - 2_000_000 - S - 2)
    w = torch.from_numpy(np.stack([np.asarray(t[o:o + S + 1], dtype=np.int64) for o in rng.integers(lo, hi, size=count)]))
    return w[:, :-1], w[:, 1:]


result = {"width": WIDTH, "seq": S, "log2_lr": LOG2_LR, "rows": {}}
for B in batches:
    t0 = time.time()
    cfg = cfg2(WIDTH, LOG2_LR, 1, B, 512, 64)
    model, groups, info = arms.build(cfg, fast=True)
    base = 2 ** LOG2_LR
    names = {id(p): n for n, p in model.named_parameters()}
    lr_of = {names[id(p)]: g["lr"] / base for g in groups for p in g["params"]}
    head = model.out
    model.out = torch.nn.Identity()          # the model now returns the final normed stream h_L
    params = dict(model.named_parameters())
    x, y = wins(np.random.default_rng(100 + B), B)
    grads = {n: torch.zeros_like(p) for n, p in params.items()}
    W = head.weight
    for i in range(B):                       # gradient of the mean CE, one sequence at a time
        h = model(x[i:i + 1])
        loss = F.cross_entropy(head(h).flatten(0, 1), y[i:i + 1].flatten(), reduction="sum") / (B * S)
        gs = torch.autograd.grad(loss, list(params.values()) + [W])
        for n, g in zip(params, gs[:-1]):
            grads[n] += g
        gW = gs[-1] if i == 0 else gW + gs[-1]
        del h, loss, gs
    tangent = {n: -lr_of[n] * torch.sign(grads[n]) for n in params}     # per unit base lr
    tangent_ng = {n: (torch.zeros_like(v) if n == "norm.weight" else v) for n, v in tangent.items()}
    dW = -lr_of["out.weight"] * torch.sign(gW)
    M = (dW.T @ dW).double()
    model.double()
    tangent = {n: v.double() for n, v in tangent.items()}
    tangent_ng = {n: v.double() for n, v in tangent_ng.items()}
    row = {"lr_per_unit_base": {k: v for k, v in lr_of.items() if k.endswith("weight") and "blocks.0" in k or k in ("tok.weight", "out.weight")}}
    held = wins(np.random.default_rng(999), HELD, val=True)
    for label, xs in (("in_batch", x), ("held_out", held[0])):
        sq_dh = sq_h = sq_head = sq_ng = sq_dh2 = 0.0
        npos = 0
        for i in range(len(xs)):
            h, dh = central(model, params, tangent, xs[i:i + 1], EPS[0])
            _, dh2 = central(model, params, tangent, xs[i:i + 1], EPS[1])
            _, dng = central(model, params, tangent_ng, xs[i:i + 1], EPS[0])
            sq_ng += float((dng.double() ** 2).sum())
            sq_dh2 += float((dh2 ** 2).sum())
            h2 = h.reshape(-1, h.shape[-1]).double()
            sq_dh += float((dh.double() ** 2).sum())
            sq_h += float((h2 ** 2).sum())
            sq_head += float(((h2 @ M) * h2).sum())
            npos += h2.shape[0]
            del h, dh
        row[label] = {"rms_dh_per_unit_lr": math.sqrt(sq_dh / (npos * WIDTH)), "rms_dh_eps_small": math.sqrt(sq_dh2 / (npos * WIDTH)), "rms_dh_excl_final_gain": math.sqrt(sq_ng / (npos * WIDTH)), "rms_h": math.sqrt(sq_h / (npos * WIDTH)),
                      "rms_head_own_dlogits_per_unit_lr": math.sqrt(sq_head / (npos * W.shape[0])), "positions": npos}
    row["wall_s"] = time.time() - t0
    result["rows"][B] = row
    print(B, json.dumps({k: v for k, v in row.items() if k != "lr_per_unit_base"}), flush=True)
    json.dump(result, open(out, "w"), indent=1)
    model.out = head
    model.float()
