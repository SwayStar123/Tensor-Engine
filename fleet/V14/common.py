"""Shared model, data source and per-unit gradient capture for F200-V14."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

V, D, T, HEADS, LAYERS = 64, 64, 32, 4, 2


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv, self.proj = nn.Linear(D, 3 * D, bias=False), nn.Linear(D, D, bias=False)
        self.fc1, self.fc2 = nn.Linear(D, 4 * D, bias=False), nn.Linear(4 * D, D, bias=False)

    def forward(self, h):
        b, t, _ = h.shape
        q, k, v = (z.view(b, t, HEADS, -1).transpose(1, 2) for z in self.qkv(self.ln1(h)).chunk(3, -1))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, D)
        h = h + self.proj(a)
        return h + self.fc2(F.gelu(self.fc1(self.ln2(h))))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, D), nn.Embedding(T, D)
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.ln, self.head = nn.LayerNorm(D), nn.Linear(D, V, bias=False)

    def forward(self, x):
        h = self.tok(x) + self.pos(torch.arange(x.shape[1]))
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.ln(h))


class Source:
    """Order-2 Markov chain over V tokens with sparse Dirichlet transitions; every call draws fresh sequences."""

    def __init__(self, seed):
        g = torch.Generator().manual_seed(1000 + seed)
        self.p = torch.distributions.Dirichlet(torch.full((V,), 0.1)).sample((V * V,)).cumsum(-1)
        self.g = g

    def sample(self, n):
        x = torch.empty(n, T + 1, dtype=torch.long)
        x[:, :2] = torch.randint(V, (n, 2), generator=self.g)
        for t in range(2, T + 1):
            u = torch.rand(n, 1, generator=self.g)
            x[:, t] = torch.searchsorted(self.p[x[:, t - 2] * V + x[:, t - 1]], u).squeeze(1).clamp_(max=V - 1)
        return x[:, :-1], x[:, 1:]


def token_losses(net, x, y):
    return F.cross_entropy(net(x).flatten(0, 1), y.flatten(), reduction="none").view(x.shape)


def capture(net, layer, x, y):
    """Inputs a (b, T, n) and per-use output gradients g (b, T, m) of `layer`, g = d(token-summed loss)/d(output)."""
    store = {}
    def hook(mod, inp, out):
        store["a"] = inp[0].detach()
        out.register_hook(lambda gr: store.__setitem__("g", gr))

    h1 = layer.register_forward_hook(hook)
    token_losses(net, x, y).sum().backward()
    h1.remove()
    net.zero_grad()
    return store["a"].double(), store["g"].double()


def train(net, src, steps, lr=3e-3, batch=64):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for _ in range(steps):
        x, y = src.sample(batch)
        opt.zero_grad()
        token_losses(net, x, y).mean().backward()
        opt.step()
