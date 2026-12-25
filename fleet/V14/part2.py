"""Part 2: does the tuned Adam lr's batch exponent leave 1/2 before sqrt(v_hat) stops reading noise?

python part2.py OUT_DIR SEED STEP MATRIX   (needs part1's checkpoints and moments in OUT_DIR)
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from common import Net, Source, token_losses

OUT, SEED, STEP, NAME = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
K, BATCHES, DATA_SEEDS, LR0 = 50, [2 ** i for i in range(11)], (0, 1, 2), 1e-6


def source(stream):
    """Part 1's chain for SEED (its table is drawn from the global RNG after the model's init) on a fresh stream."""
    torch.manual_seed(SEED)
    Net()
    src = Source(SEED)
    src.g = torch.Generator().manual_seed(stream)
    return src


def run(state, src_seed, batch, lr, eval_set):
    net = Net()
    net.load_state_dict(state)
    w = getattr(net.blocks[1], NAME).weight
    for p in net.parameters():
        p.requires_grad_(p is w)
    src = source(77 + 1000 * src_seed + batch)   # same data for every lr at (seed, batch)
    opt = torch.optim.Adam([w], lr=lr, betas=(0.9, 0.99), eps=1e-12)
    for _ in range(K):
        x, y = src.sample(batch)
        opt.zero_grad()
        token_losses(net, x, y).mean().backward()
        opt.step()
    with torch.no_grad():
        loss = token_losses(net, *eval_set).mean().item()
    v_hat = opt.state[w]["exp_avg_sq"] / (1 - 0.99 ** K)
    return loss, v_hat.sqrt().mean().item()


def tune(state, batch, centre, eval_set):
    """lr* on the lattice LR0 * 2^(i/2): widen until the seed-mean minimum has two lattice neighbours each side."""
    cache = {}

    def at(i):
        if i not in cache:
            cache[i] = np.mean([run(state, s, batch, LR0 * 2 ** (i / 2), eval_set) for s in DATA_SEEDS], 0)
        return cache[i][0]

    lo, hi = centre - 2, centre + 2
    while True:
        best = min(range(lo, hi + 1), key=at)
        if best - lo < 2:
            lo -= 1
        elif hi - best < 2:
            hi += 1
        else:
            break
    idx = np.arange(best - 2, best + 3)
    c = np.polyfit(idx, [at(i) for i in idx], 2)
    star = float(np.clip(-c[1] / (2 * c[0]), best - 1, best + 1)) if c[0] > 0 else float(best)
    return star, LR0 * 2 ** (star / 2), cache[best][1], cache[best][0], len(cache)


def local_exponents(values):
    logs = np.log2(values)
    return (logs[2:] - logs[:-2]) / 2


def crossing(batches, f, level):
    """Smallest batch (log-interpolated) where f - level changes sign, None if it never does."""
    d = np.asarray(f) - level
    for i in range(1, len(d)):
        if d[i - 1] * d[i] <= 0 and d[i - 1] != d[i]:
            t = d[i - 1] / (d[i - 1] - d[i])
            return float(2 ** (np.log2(batches[i - 1]) + t * np.log2(batches[i] / batches[i - 1])))
    return None


def main():
    torch.set_num_threads(4)
    state = torch.load(OUT / f"ckpt_s{SEED}_k{STEP}.pt")
    mom = torch.load(OUT / f"mom_s{SEED}_k{STEP}_{NAME}.pt")
    p1 = next(r for r in json.loads((OUT / "part1.json").read_text())
              if (r["seed"], r["step"], r["matrix"]) == (SEED, STEP, NAME))
    bs, bn = p1["B_simple"], p1["B_noise"]
    eval_set = source(555).sample(4096)
    with torch.no_grad():
        net = Net()
        net.load_state_dict(state)
        loss0 = token_losses(net, *eval_set).mean().item()
    print('loss0', loss0, flush=True)
    rows, centre = [], 18
    for b in BATCHES:
        star, lr, sqrt_v, loss, evals = tune(state, b, centre, eval_set)
        centre = round(star) + 1
        rows.append(dict(B=b, lr_star=lr, loss=float(loss), gain=float(loss0 - loss), sqrt_v=float(sqrt_v), lrs_tried=evals))
        print({k: float(v) for k, v in rows[-1].items()}, flush=True)
    B = np.array(BATCHES, float)
    mid = B[1:-1]
    e_lr, e_v = local_exponents([r["lr_star"] for r in rows]), local_exponents([r["sqrt_v"] for r in rows])
    fine = 2.0 ** np.arange(0, 12.01, 0.05)
    e_lr_pred = 0.5 + fine / (2 * (fine + bs)) - fine / (fine + bn)
    g2 = (mom["gbar"] ** 2 - mom["diag_c"] / 8192).clamp(min=0)   # unbiased mean^2 per entry, clamped at 0
    sv = np.array([(g2 + mom["diag_c"].clamp(min=0) / x).sqrt().mean().item() for x in fine])
    e_v_pred = np.gradient(np.log(sv), np.log(fine))
    out = dict(seed=SEED, step=STEP, matrix=NAME, R=p1["R"], B_simple=bs, B_noise=bn, loss0=loss0, rows=rows,
               mid_B=mid.tolist(), e_lr=e_lr.tolist(), e_sqrt_v=e_v.tolist(),
               B_lr=crossing(mid, np.abs(e_lr - 0.5), 0.15), B_eps=crossing(mid, e_v, -0.35),
               B_lr_pred=crossing(fine, np.abs(e_lr_pred - 0.5), 0.15), B_eps_pred=crossing(fine, e_v_pred, -0.35),
               e_lr_pred_at_mid=(0.5 + mid / (2 * (mid + bs)) - mid / (mid + bn)).tolist(),
               e_sqrt_v_pred_at_mid=np.interp(np.log(mid), np.log(fine), e_v_pred).tolist())
    (OUT / f"part2_s{SEED}_k{STEP}_{NAME}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
