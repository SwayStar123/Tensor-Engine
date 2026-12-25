"""F200-C06: the sign step's in-batch and fresh P_eff of a down-projection read (PREREG.md). `python run.py OUT.json`."""
import itertools
import json
import math
import sys

import torch
import torch.nn.functional as F

WIDTHS = (64, 256, 1024, 2048)
USES = (16, 96, 400, 1600)
SEEDS = (0, 1, 2)
SEQ = 8
FRESH = 512
ACTS = ("relu", "gelu", "silu", "tanh", "crelu", "swiglu")
PHI = {"relu": F.relu, "gelu": F.gelu, "silu": F.silu, "tanh": torch.tanh,
       "crelu": lambda h: F.relu(h) - 1 / math.sqrt(2 * math.pi)}


def gaussian(rows, cols):
    return torch.randn(rows, cols) / math.sqrt(cols)


class Up(torch.nn.Module):
    """phi(W_up x) at unit-variance pre-activations (SwiGLU: silu(W_a x) W_b x)."""

    def __init__(self, fan_in, n, act):
        super().__init__()
        self.act = act
        self.a = torch.nn.Parameter(gaussian(n, fan_in))
        self.b = torch.nn.Parameter(gaussian(n, fan_in))

    def forward(self, x):
        if self.act == "swiglu":
            return F.silu(x @ self.a.T) * (x @ self.b.T)
        return PHI[self.act](x @ self.a.T)


class MLP(torch.nn.Module):
    def __init__(self, n, act):
        super().__init__()
        self.n = n
        self.up = Up(n, n, act)
        self.down = torch.nn.Parameter(gaussian(max(64, n // 4), n))

    def inputs(self, uses):
        return torch.randn(uses, self.n)

    def forward(self, x):
        """(the read's input per use, the read's output, the network output)."""
        features = self.up(x)
        y = features @ self.down.T
        if y.requires_grad:
            y.retain_grad()
        return features, y, y


class Block(torch.nn.Module):
    def __init__(self, n, act):
        super().__init__()
        self.d = n // 4
        self.ln1, self.ln2, self.ln3 = (torch.nn.LayerNorm(self.d) for _ in range(3))
        self.attn = torch.nn.MultiheadAttention(self.d, 4, batch_first=True)
        self.up = Up(self.d, n, act)
        self.down = torch.nn.Parameter(gaussian(self.d, n))

    def inputs(self, uses):
        return torch.randn(uses // SEQ, SEQ, self.d)

    def forward(self, x):
        normed = self.ln1(x)
        x1 = x + self.attn(normed, normed, normed, need_weights=False)[0]
        features = self.up(self.ln2(x1))
        y = features @ self.down.T
        if y.requires_grad:
            y.retain_grad()
        return features.flatten(0, 1), y, self.ln3(x1 + y)


def inverse_p(update, tested):
    """The sign law inverted: A^2 = n s (1 + (2/pi)(n - 1)/P_eff) on the tested uses' inputs."""
    n = tested.shape[1]
    action = ((tested @ update.T) ** 2).mean().item()
    return (action / (n * (tested ** 2).mean().item()) - 1) * (math.pi / 2) / (n - 1)


def cell(arch, act, n, uses, seed, cotangent):
    torch.manual_seed(seed)
    model = (MLP if arch == "mlp" else Block)(n, act).double()
    features, y, out = model(model.inputs(uses).double())
    loss = (torch.randn_like(out) * out).sum() if cotangent == "white" else (y ** 2).sum() / 2
    loss.backward()
    cot = y.grad.flatten(0, -2)                     # uses x rows
    features = features.detach()
    update = torch.sign(cot.T @ features)           # sign(dL/dW_down)
    with torch.no_grad():
        fresh = model(model.inputs(FRESH).double())[0]
        result = {"batch": inverse_p(update, features), "fresh": inverse_p(update, fresh)}
        if n == WIDTHS[-1]:
            gram = features @ features.T
            sd = gram @ cot
            result["ratio"] = ((sd ** 2).sum(0) / (cot * sd).sum(0)).mean().item() / gram.trace().item()
    return result


def main(path):
    rows = []
    for arch, act, n, uses in itertools.product(("mlp", "block"), ACTS, WIDTHS, USES):
        for cotangent in ("white", "shared") if arch == "mlp" else ("white",):
            for seed in SEEDS:
                rows.append({"arch": arch, "act": act, "n": n, "uses": uses, "cotangent": cotangent, "seed": seed,
                             **cell(arch, act, n, uses, seed, cotangent)})
        print(arch, act, n, uses, rows[-1], flush=True)
    with open(path, "w") as f:
        json.dump(rows, f)


if __name__ == "__main__":
    torch.set_num_threads(4)
    main(sys.argv[1])
