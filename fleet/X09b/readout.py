"""F200-X09b task 1 (PREREG.md): the target-logit change the init readout reads, W0 (h_k - h_0) at the target, under
the engine's and the blind readout init, swept over B*T at fixed V (S1) and V at fixed B*T (S2), with the step-1
change split by channel and the cell law's predictors; S3 is the lr-multiplier stability sweep.
Run: python fleet/X09b/readout.py <seed> (writes out/readout_seed<seed>.json)."""
import json
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from lm import CHANNELS, build  # noqa: E402

WIDTHS, STEPS = (64, 128, 256, 512), (1, 4, 16)
S1 = [(v, bt) for v in (16, 64) for bt in (16, 64, 256, 1024, 4096, 16384)]
S2 = [(v, 1024) for v in (16, 32, 64, 128, 256)]
S3_VOCABS, S3_MULTIPLIERS, S3_STEPS = (16, 64, 256), tuple(2.0 ** j for j in range(-2, 7)), 64


def batch(vocab, bt, perm, data, gen):
    x = torch.randint(0, vocab, (bt // 4, 4), generator=gen)
    return x, (perm[x] if data == "bigram" else torch.randint(0, vocab, x.shape, generator=gen))


def loss_of(model, x, y):
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten())


def cell_predictors(model, x, y):
    """g_target / ||g||_F of the init cotangent arranged per update direction: one per token (emb), all tokens
    stacked (hidden), the whole batch (out)."""
    vocab = model.lm.out_features
    g = (F.softmax(model(x), -1) - F.one_hot(y, vocab)).flatten(0, 1)
    xs, ys = x.flatten(), y.flatten()
    cells = torch.zeros(vocab, vocab).index_add_(0, xs, g)
    at_target = -cells[xs, ys]
    return {"emb": (at_target / cells.norm(dim=1)[xs]).mean().item(),
            "hidden": (at_target / cells.norm()).mean().item(),
            "out": (-cells.sum(0)[ys] / cells.sum(0).norm()).mean().item()}


def readout_run(width, vocab, bt, init, data, seed, steps=STEPS):
    model, opt = build(width, vocab, init, seed)
    gen = torch.Generator().manual_seed(1000 + seed)
    perm = torch.randperm(vocab, generator=gen)
    px, py = batch(vocab, bt, perm, data, gen)
    w0 = model.lm.weight.detach().clone()
    start = {n: p.detach().clone() for n, p in model.named_parameters()}

    def read():
        d = (model.features(px) - h0) @ w0.T
        return d.gather(-1, py[..., None]).mean().item(), d.square().mean().sqrt().item()

    with torch.no_grad():
        h0, z0 = model.features(px), model(px)
        out = {"sigma": w0.std().item(), "predictor": cell_predictors(model, px, py), "loss0": loss_of(model, px, py).item()}
    for step in range(1, max(steps) + 1):
        x, y = (px, py) if data == "random" or step == 1 else batch(vocab, bt, perm, data, gen)
        opt.zero_grad()
        loss_of(model, x, y).backward()
        opt.step()
        if step not in steps:
            continue
        with torch.no_grad():
            target, rms = read()
            full = (model(px) - z0).gather(-1, py[..., None]).mean().item()
            out[step] = {"target": target, "rms": rms, "full": full, "loss": loss_of(model, px, py).item()}
            if step == 1:
                stepped = {n: p.detach().clone() for n, p in model.named_parameters()}
                for channel, prefixes in CHANNELS.items():
                    for n, p in model.named_parameters():
                        p.copy_(stepped[n] if n.startswith(prefixes) else start[n])
                    out[1][channel] = read()[0]
                for n, p in model.named_parameters():
                    p.copy_(stepped[n])
    return out


def stability_run(vocab, init, multiplier, seed, width=512, bt=1024):
    model, opt = build(width, vocab, init, seed, multiplier)
    gen = torch.Generator().manual_seed(1000 + seed)
    perm = torch.randperm(vocab, generator=gen)
    losses = []
    for _ in range(S3_STEPS):
        x, y = batch(vocab, bt, perm, "bigram", gen)
        opt.zero_grad()
        loss = loss_of(model, x, y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def main(seed):
    torch.set_num_threads(1)
    results = {}
    for sweep, cells in (("S1", S1), ("S2", S2)):
        for vocab, bt in cells:
            for width in WIDTHS:
                for init in ("engine", "blind"):
                    for data in ("bigram", "random"):
                        results[f"{sweep}|{vocab}|{bt}|{width}|{init}|{data}"] = readout_run(width, vocab, bt, init, data, seed)
            print(sweep, vocab, bt, flush=True)
    for vocab in S3_VOCABS:
        for init in ("engine", "blind"):
            for multiplier in S3_MULTIPLIERS:
                results[f"S3|{vocab}|{init}|{multiplier}"] = stability_run(vocab, init, multiplier, seed)
        print("S3", vocab, flush=True)
    with open(__file__.rsplit("/", 1)[0] + f"/out/readout_seed{seed}.json", "w") as f:
        json.dump(results, f)


if __name__ == "__main__":
    main(int(sys.argv[1]))
