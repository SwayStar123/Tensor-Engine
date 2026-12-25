"""F200-V05: hidden-gradient RMS behind a CE head against the class count K (PREREG.md)."""
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

N, D_IN, DATA, BATCH, STEPS, LR = 128, 32, 4096, 256, 30, 1e-3
KS = [2 ** i for i in range(6, 15)]
SEEDS = (0, 1, 2)


class MLP(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.fc1 = nn.Linear(D_IN, N, bias=False)
        self.fc2 = nn.Linear(N, N, bias=False)
        self.head = nn.Linear(N, classes, bias=False)

    def hidden(self, x):
        return torch.tanh(self.fc2(torch.tanh(self.fc1(x))))


def make_data(classes, prior, gen):
    x = torch.randn(DATA, D_IN, generator=gen)
    teacher = torch.randn(classes, D_IN, generator=gen) / math.sqrt(D_IN)
    log_prior = -torch.log(torch.arange(1, classes + 1.0)) if prior == "zipf" else torch.zeros(classes)
    labels = torch.multinomial(torch.softmax(x @ teacher.T + log_prior, -1), 1, generator=gen).squeeze(1)
    coins = (torch.rand(DATA, classes, generator=gen) < 0.5).float()
    return x, labels, coins


def loss_of(kind, logits, labels, coins):
    if kind == "ce":
        return F.cross_entropy(logits, labels)
    if kind == "mse":
        return F.mse_loss(logits, F.one_hot(labels, logits.shape[1]).float())
    return F.binary_cross_entropy_with_logits(logits, coins, reduction="sum") / len(logits)     # the plant


def probe(model, kind, batch):
    x, labels, coins = batch
    model.zero_grad()
    h = model.hidden(x)
    h.retain_grad()
    loss_of(kind, model.head(h), labels, coins).backward()
    return {"g_h": (h.grad * len(x)).square().mean().sqrt().item(),
            "g_W": model.fc2.weight.grad.square().mean().sqrt().item(), "head_row": model.head.weight.norm(dim=1).max().item()}


def run(kind, prior, classes, seed, eps_upstream=1e-12):
    gen = torch.Generator().manual_seed(1000 * seed + 7)
    torch.manual_seed(seed)
    x, labels, coins = make_data(classes, prior, gen)
    model = MLP(classes)
    fixed = (x[:BATCH], labels[:BATCH], coins[:BATCH])
    out = {"init": probe(model, kind, fixed)}
    start = model.fc2.weight.detach().clone()
    opt = torch.optim.Adam([{"params": [model.fc1.weight, model.fc2.weight], "eps": eps_upstream},
                            {"params": [model.head.weight], "eps": 1e-12}], lr=LR)
    for _ in range(STEPS):
        idx = torch.randint(DATA, (BATCH,), generator=gen)
        opt.zero_grad()
        loss_of(kind, model.head(model.hidden(x[idx])), labels[idx], coins[idx]).backward()
        opt.step()
    out["step30"] = probe(model, kind, fixed)
    out["fc2_move"] = (model.fc2.weight.detach() - start).square().mean().sqrt().item()
    return out


def slope(ks, values):
    lx, ly = [math.log(k) for k in ks], [math.log(v) for v in values]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


def main():
    torch.set_num_threads(4)
    rows = []
    for kind, prior in (("ce", "uniform"), ("ce", "zipf"), ("plant", "uniform"), ("mse", "uniform")):
        for classes in KS:
            for seed in SEEDS:
                rows.append({"kind": kind, "prior": prior, "K": classes, "seed": seed, **run(kind, prior, classes, seed)})
                print(json.dumps(rows[-1]), flush=True)
    eps0 = next(r for r in rows if r["kind"] == "ce" and r["prior"] == "uniform" and r["K"] == 64
                and r["seed"] == 0)["init"]["g_W"]
    for power in (0.0, 0.5, 1.0):
        for classes in KS:
            for seed in SEEDS:
                eps = eps0 * (classes / 64) ** power
                rows.append({"kind": "eps", "power": power, "eps": eps, "K": classes, "seed": seed,
                             "fc2_move": run("ce", "uniform", classes, seed, eps)["fc2_move"]})
                print(json.dumps(rows[-1]), flush=True)
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
