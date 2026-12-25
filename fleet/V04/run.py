"""F200-V04 runs: P_eff of reads, signal share, on a muP MLP / transformer and a lazy MLP (see PREREG.md)."""
import argparse
import json
import math
import os
import time
from multiprocessing import Pool

import torch

K = 4
D = 64
VOCAB = 64
T = 8
NOISE = 0.5
TIMES = [0, 1, 2, 4, 8, 16, 32, 64, 125, 250, 500, 1000, 1414, 2000]
WIDTHS = [64, 128, 256, 512, 1024]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def p_eff(x):
    gram = x.double() @ x.double().T
    return float(gram.trace() ** 2 / gram.square().sum())


class MLP:
    batch = 64

    def __init__(self, n, task, eta, lazy, gen):
        self.task = task
        self.u = torch.linalg.qr(torch.randn(D, K, generator=gen))[0]
        out_sd = n ** -0.5 if lazy else 1 / n
        self.w1 = (torch.randn(n, D, generator=gen) * D ** -0.5).requires_grad_()
        self.w2 = (torch.randn(n, n, generator=gen) * n ** -0.5).requires_grad_()
        self.w3 = (torch.randn(K, n, generator=gen) * out_sd).requires_grad_()
        lrs = (eta * n ** -0.5 / D, eta * n ** -1.5, eta / n) if lazy else (eta / D, eta / n, eta / n)
        self.groups = [{"params": [p], "lr": lr} for p, lr in zip((self.w1, self.w2, self.w3), lrs)]

    def sample(self, count, gen):
        x = torch.randn(count, D, generator=gen)
        z = x @ self.u
        y = z if self.task == "fast" else (z.square() - 1) / math.sqrt(2)
        return x, y + NOISE * torch.randn(count, K, generator=gen)

    def forward(self, x):
        h1 = torch.tanh(x @ self.w1.T)
        h2 = torch.tanh(h1 @ self.w2.T)
        return h2 @ self.w3.T, h1, h2

    def loss(self, batch):
        x, y = batch
        return 0.5 * (self.forward(x)[0] - y).square().sum(1).mean()

    def probe(self, gen):
        self.px = self.sample(1024, gen)[0]

    def reads(self):
        with torch.no_grad():
            _, h1, h2 = self.forward(self.px)
        return {"raw": p_eff(self.px), "mid": p_eff(h1), "readout": p_eff(h2)}


def rms(x):
    return x / x.square().mean(-1, keepdim=True).add(1e-12).sqrt()


class Transformer:
    batch = 16

    def __init__(self, n, task, eta, lazy, gen):
        assert not lazy
        self.task = task
        self.n = n
        self.table = torch.randn(VOCAB, K, generator=gen)
        mat = lambda: (torch.randn(n, n, generator=gen) * n ** -0.5).requires_grad_()
        self.emb = torch.randn(VOCAB, n, generator=gen).requires_grad_()
        self.pos = torch.randn(T, n, generator=gen).requires_grad_()
        self.blocks = [[mat() for _ in range(6)] for _ in range(2)]
        self.out = (torch.randn(K, n, generator=gen) / n).requires_grad_()
        mats = [m for block in self.blocks for m in block] + [self.out]
        self.groups = [{"params": [self.emb, self.pos], "lr": eta}, {"params": mats, "lr": eta / n}]

    def sample(self, count, gen):
        tokens = torch.randint(VOCAB, (count, T), generator=gen)
        m = self.table[tokens].sum(1) / math.sqrt(T)
        y = m if self.task == "fast" else (m.square() - 1) / math.sqrt(2)
        return tokens, y + NOISE * torch.randn(count, K, generator=gen)

    def forward(self, tokens):
        x = self.emb[tokens] + self.pos
        mids = []
        for q, k, v, o, w1, w2 in self.blocks:
            h = rms(x)
            mids.append(h)
            attn = torch.softmax((h @ q.T) @ (h @ k.T).transpose(1, 2) / self.n, -1)
            x = x + (attn @ (h @ v.T)) @ o.T
            x = x + torch.tanh(rms(x) @ w1.T) @ w2.T
        last = rms(x[:, -1])
        return last @ self.out.T, mids[1], last

    def loss(self, batch):
        tokens, y = batch
        return 0.5 * (self.forward(tokens)[0] - y).square().sum(1).mean()

    def probe(self, gen):
        self.ptok = self.sample(1024, gen)[0]

    def reads(self):
        with torch.no_grad():
            _, mid, _ = self.forward(self.ptok[:128])
            _, _, last = self.forward(self.ptok)
        onehot = torch.nn.functional.one_hot(self.ptok[:128].reshape(-1), VOCAB).float()
        return {"raw": p_eff(onehot), "mid": p_eff(mid.reshape(-1, self.n)), "readout": p_eff(last)}


def signal_share(model, params, gen, count=32):
    total, energy = None, 0.0
    for _ in range(count):
        grads = torch.autograd.grad(model.loss(model.sample(model.batch, gen)), params)
        flat = torch.cat([g.reshape(-1) for g in grads]).double()
        energy += float(flat.square().sum()) / count
        total = flat if total is None else total + flat
    mean_sq = float((total / count).square().sum())
    return (mean_sq - energy / count) / (1 - 1 / count) / energy


def run(cfg):
    arch, task, n, eta, lazy, seed = cfg
    name = f"{arch}_{task}_n{n}_eta{eta}_{'lazy' if lazy else 'mup'}_s{seed}"
    path = os.path.join(OUT, name + ".json")
    if os.path.exists(path):
        return name, 0.0
    torch.set_num_threads(1)
    start = time.time()
    gen = torch.Generator().manual_seed(1000 * seed + 17)
    model = (MLP if arch == "mlp" else Transformer)(n, task, eta, lazy, gen)
    model.probe(gen)
    params = [p for group in model.groups for p in group["params"]]
    opt = torch.optim.Adam(model.groups, betas=(0.9, 0.999), eps=1e-12)
    eval_gen = torch.Generator().manual_seed(1000 * seed + 99)
    eval_batch = model.sample(4096, eval_gen)
    rows = []
    for step in range(TIMES[-1] + 1):
        if step in TIMES:
            with torch.no_grad():
                loss = float(model.loss(eval_batch))
            rows.append({"t": step, "loss": loss, "share": signal_share(model, params, gen), **model.reads()})
        opt.zero_grad()
        model.loss(model.sample(model.batch, gen)).backward()
        opt.step()
    with open(path, "w") as handle:
        json.dump({"arch": arch, "task": task, "n": n, "eta": eta, "lazy": lazy, "seed": seed, "rows": rows}, handle)
    return name, time.time() - start


def configs():
    seeds = (0, 1, 2)
    out = []
    for seed in seeds:
        for task in ("fast", "slow"):
            for n in WIDTHS:
                out.append(("mlp", task, n, 0.03, False, seed))
                out.append(("mlp", task, n, 0.03, True, seed))
                out.append(("tf", task, n, 0.03, False, seed))
        for eta in (0.01, 0.1):
            out += [("mlp", "fast", n, eta, False, seed) for n in (64, 256, 1024)]
            out += [("tf", "fast", n, eta, False, seed) for n in (64, 256)]
    cost = lambda c: c[2] ** 2 * (30 if c[0] == "tf" else 1)
    return sorted(out, key=cost, reverse=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--procs", type=int, default=4)
    args = parser.parse_args()
    os.makedirs(OUT, exist_ok=True)
    with Pool(args.procs) as pool:
        for name, seconds in pool.imap_unordered(run, configs()):
            print(f"{name} {seconds:.0f}s", flush=True)
