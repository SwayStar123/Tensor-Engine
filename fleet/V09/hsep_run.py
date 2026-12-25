"""F200-V09 runs: terminal risk on the (lr, D) grid for the H-SEP test (see PREREG.md)."""
import argparse
import json
import math
from multiprocessing import Pool

import torch

CONFIG = {
    "linreg": {"d": 512, "batch": 8, "replicas": 32, "s2": 4.0, "k_max": 16, "d0": 64,
               "sgd": {"lr0": 0.002, "n_lr": 15}, "adam": {"lr0": 2e-4, "n_lr": 17}},
    "transformer": {"batch": 16, "replicas": 2, "k_max": 12, "d0": 64, "vocab": 16, "length": 16,
                    "sgd": {"lr0": 0.1, "n_lr": 13}, "adam": {"lr0": 5e-4, "n_lr": 13}},
}


def grid(task, opt):
    c = CONFIG[task]
    lrs = [c[opt]["lr0"] * 2 ** (j / 2) for j in range(c[opt]["n_lr"])]
    steps = [round(c["d0"] * 2 ** (k / 2)) for k in range(c["k_max"] + 1)]
    return lrs, steps


def linreg(opt, seed):
    """All lrs and replicas in one tensor; the data stream is shared across lrs (CRN)."""
    c = CONFIG["linreg"]
    lrs, steps = grid("linreg", opt)
    gen = torch.Generator().manual_seed(seed)
    idx = torch.arange(1, c["d"] + 1, dtype=torch.float64)
    lam = idx ** -1.5
    bias = idx ** -2.0
    w_star = (bias / bias.sum() / lam).sqrt()
    lr = torch.tensor(lrs, dtype=torch.float64)[:, None, None]
    w = torch.zeros(len(lrs), c["replicas"], c["d"], dtype=torch.float64)
    m = torch.zeros_like(w)
    v = torch.zeros_like(w)
    risks = {}
    for t in range(1, steps[-1] + 1):
        x = torch.randn(c["replicas"], c["batch"], c["d"], generator=gen, dtype=torch.float64) * lam.sqrt()
        noise = torch.randn(c["replicas"], c["batch"], generator=gen, dtype=torch.float64) * math.sqrt(c["s2"])
        err = torch.einsum("lrd,rbd->lrb", w - w_star, x) - noise
        g = torch.einsum("lrb,rbd->lrd", err, x) / c["batch"]
        if opt == "sgd":
            w -= lr * g
        else:
            m.mul_(0.9).add_(g, alpha=0.1)
            v.mul_(0.999).addcmul_(g, g, value=0.001)
            w -= lr * (m / (1 - 0.9 ** t)) / ((v / (1 - 0.999 ** t)).sqrt() + 1e-8)
        if t in steps:
            risks[t] = (((w - w_star) ** 2 * lam).sum(-1)).mean(1).tolist()
    return [[risks[t][j] for t in steps] for j in range(len(lrs))]


class Block(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.n1 = torch.nn.LayerNorm(d)
        self.attn = torch.nn.MultiheadAttention(d, 2, batch_first=True)
        self.n2 = torch.nn.LayerNorm(d)
        self.mlp = torch.nn.Sequential(torch.nn.Linear(d, 2 * d), torch.nn.GELU(), torch.nn.Linear(2 * d, d))

    def forward(self, x, mask):
        h = self.n1(x)
        x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.n2(x))


class Tiny(torch.nn.Module):
    def __init__(self, vocab, length, d=32):
        super().__init__()
        self.tok = torch.nn.Embedding(vocab, d)
        self.pos = torch.nn.Parameter(torch.randn(length, d) * 0.02)
        self.blocks = torch.nn.ModuleList([Block(d), Block(d)])
        self.norm = torch.nn.LayerNorm(d)
        self.head = torch.nn.Linear(d, vocab)
        self.register_buffer("mask", torch.triu(torch.ones(length, length, dtype=torch.bool), 1))

    def forward(self, tokens):
        x = self.tok(tokens) + self.pos[: tokens.shape[1]]
        for block in self.blocks:
            x = block(x, self.mask[: tokens.shape[1], : tokens.shape[1]])
        return self.head(self.norm(x))


def sample(logp, n, length, gen):
    """Order-2 Markov sequences of length + 1 tokens (the last is only a target)."""
    vocab = logp.shape[0]
    seq = torch.randint(vocab, (n, 2), generator=gen)
    for _ in range(length - 1):
        probs = logp[seq[:, -2], seq[:, -1]].exp()
        seq = torch.cat([seq, torch.multinomial(probs, 1, generator=gen)], 1)
    return seq


def transformer(job):
    opt, seed, replica, lr = job
    torch.set_num_threads(1)
    c = CONFIG["transformer"]
    _, steps = grid("transformer", opt)
    source = torch.Generator().manual_seed(12345)
    logp = torch.log_softmax(torch.randn(c["vocab"], c["vocab"], c["vocab"], generator=source) * 1.5, -1)
    held = sample(logp, 2048, c["length"], source)
    true = logp[held[:, :-2], held[:, 1:-1]]
    torch.manual_seed(seed)
    model = Tiny(c["vocab"], c["length"])
    make = torch.optim.SGD if opt == "sgd" else torch.optim.Adam
    optim = make(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(1000 * seed + replica + 7)
    risks = []
    for t in range(1, steps[-1] + 1):
        if (t - 1) % 256 == 0:
            chunk = sample(logp, 256 * c["batch"], c["length"], gen).view(256, c["batch"], -1)
        seq = chunk[(t - 1) % 256]
        logits = model(seq[:, :-1])[:, 1:]
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, c["vocab"]), seq[:, 2:].reshape(-1))
        optim.zero_grad()
        loss.backward()
        optim.step()
        if t in steps:
            with torch.no_grad():
                pred = torch.log_softmax(model(held[:, :-1])[:, 1:], -1)
                risks.append(float((true.exp() * (true - pred)).sum(-1).mean()))
            if not math.isfinite(risks[-1]):
                risks += [float("inf")] * (len(steps) - len(risks))
                break
    return risks


def run(task, opt, seeds, pool):
    lrs, steps = grid(task, opt)
    if task == "linreg":
        risk = pool.starmap(linreg, [(opt, s) for s in seeds])
    else:
        reps = CONFIG[task]["replicas"]
        jobs = [(opt, s, r, lr) for s in seeds for lr in lrs for r in range(reps)]
        flat = pool.map(transformer, jobs, chunksize=1)
        risk = [[[sum(flat[(si * len(lrs) + j) * reps + r][k] for r in range(reps)) / reps
                  for k in range(len(steps))] for j in range(len(lrs))] for si in range(len(seeds))]
    return {"task": task, "opt": opt, "seeds": seeds, "lrs": lrs, "steps": steps, "risk": risk}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--opt", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", required=True)
    parser.add_argument("--replicas", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.replicas:
        CONFIG[args.task]["replicas"] = args.replicas
    with Pool(4) as pool:
        result = run(args.task, args.opt, args.seeds, pool)
    with open(args.out, "w") as handle:
        json.dump(result, handle)
