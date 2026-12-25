"""F200-X09 case 2: does the untied readout's init std carry vocab^(1/2) (engine: min(V^1/2 n^-1, n^-1/2)) or V^0
(blind: n^-1)? Measures the init readout acting on the trained feature change, W0 @ (h_k - h_0), per logit entry:
its RMS over the vocabulary and its value at the target logit, vs V at fixed width, 3 seeds, Adam.
Data: "bigram" (target = fixed permutation of the input token: features can align per class) and "random"
(targets independent of inputs). Run: python fleet/X09/vocab_readout.py"""
import json
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N, B, T, STEPS, SEEDS, VOCABS = 1024, 32, 32, (1, 4, 16), (0, 1, 2), (16, 64, 256)
LR, EPS = 3e-3, 1e-12


class LM(nn.Module):
    def __init__(self, width, vocab):
        super().__init__()
        self.emb, self.n1 = nn.Embedding(vocab, width), nn.LayerNorm(width)
        self.fc1, self.fc2 = nn.Linear(width, width), nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.lm = nn.Linear(width, vocab, bias=False)

    def features(self, tokens):
        x = self.emb(tokens)
        return self.norm(x + self.fc2(F.gelu(self.fc1(self.n1(x)))))

    def forward(self, tokens):
        return self.lm(self.features(tokens))


def run(vocab, init, data, seed):
    torch.manual_seed(seed)
    model = LM(N, vocab)
    sigma = math.sqrt(vocab) / N if init == "engine" else 1 / N
    nn.init.normal_(model.lm.weight, std=sigma)
    matrices = [model.fc1.weight, model.fc2.weight, model.lm.weight]         # engine: lr n^-1, vocab^0
    others = [p for p in model.parameters() if all(p is not m for m in matrices)]
    opt = torch.optim.Adam([{"params": matrices, "lr": LR * 64 / N}, {"params": others, "lr": LR}], eps=EPS)
    perm = torch.randperm(vocab)

    def batch():
        x = torch.randint(0, vocab, (B, T))
        return x, (perm[x] if data == "bigram" else torch.randint(0, vocab, (B, T)))

    px, py = batch()                                                         # fixed probe batch
    w0 = model.lm.weight.detach().clone()
    with torch.no_grad():
        h0 = model.features(px)
    out = {}
    for step in range(1, max(STEPS) + 1):
        x, y = (px, py) if data == "random" else batch()                     # random labels: fit the probe itself
        opt.zero_grad()
        F.cross_entropy(model(x).flatten(0, 1), y.flatten()).backward()
        opt.step()
        if step in STEPS:
            with torch.no_grad():
                d = (model.features(px) - h0) @ w0.T                         # init readout on the feature change
                out[step] = {"rms": d.square().mean().sqrt().item(),
                             "target": d.gather(-1, py[..., None]).mean().item(),
                             "loss": F.cross_entropy(model(px).flatten(0, 1), py.flatten()).item()}
    return out


def main():
    results = {}
    for data in ("bigram", "random"):
        for init in ("engine", "blind"):
            for vocab in VOCABS:
                runs = [run(vocab, init, data, seed) for seed in SEEDS]
                for step in STEPS:
                    for key in ("rms", "target", "loss"):
                        values = [r[step][key] for r in runs]
                        results[f"{data}|{init}|{vocab}|{step}|{key}"] = (float(np.mean(values)), float(np.std(values)))
    print(f"width {N}, batch x positions {B * T}, seeds {SEEDS}; slope = d log|value| / d log V over V = {VOCABS}")
    print(f"{'data':7} {'init':7} {'step':>4} {'stat':7} " + " ".join(f"V={v:<14}" for v in VOCABS) + " slope")
    for data in ("bigram", "random"):
        for init in ("engine", "blind"):
            for step in STEPS:
                for key in ("rms", "target", "loss"):
                    cells = [results[f"{data}|{init}|{v}|{step}|{key}"] for v in VOCABS]
                    slope = np.polyfit(np.log(VOCABS), np.log(np.abs([m for m, _ in cells])), 1)[0]
                    row = " ".join(f"{m:+.3e}±{s:.1e}" for m, s in cells)
                    print(f"{data:7} {init:7} {step:4d} {key:7} {row} {slope:+.2f}")
    with open("fleet/X09/out/vocab_readout.json", "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
