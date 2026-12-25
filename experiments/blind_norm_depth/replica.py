"""Blind check, normalisation and depth: a plain-torch replica of the case family (no engine code), vectorised over
seeds. The parameterisation (`rules`) is derived here independently; `engine.py` compares it with the engine's.

One draw: uniform tokens, Gaussian init, uniform targets, one mean cross-entropy backward. Per parameter (name, layer)
and optimizer it records the first step per unit base lr: gain <G, T(G)> lr, step norm ||T(G)||_F lr (T = identity for
SGD, sign for Adam at step 1 with negligible eps), and per group (a name's every layer) the logit change of that
group's step alone (forward-mode derivative): its RMS over uses and logits and its part along -dL/dy."""
from __future__ import annotations

import math
from fractions import Fraction

import torch

from cases import Case

BASE_WIDTH = 16     # the width the base constants sit at: std(v) = BASE_WIDTH^-1/2 there, every lr 1 (at one block)


def rules(case: Case, n: int, depth: int) -> dict:
    """name -> (init std, {optimizer: lr factor}, in block). Derived by hand (README of this directory): mean-field
    width exponents (CLT init, LLN updates) and, per block, updates that add coherently over the depth."""
    width = n / BASE_WIDTH
    alpha = Fraction(case.alpha or 1)
    stream = case.order != "plain"
    sgd_block = float(depth) ** float(2 * alpha - 1) if stream else 1.0     # dW = lr s g, summed: L s^2 lr
    adam_block = float(depth) ** float(alpha - 1) if stream else 1.0        # dW = lr sign, summed: L s lr
    out = {"U": (1.0, {"sgd": width, "adam": 1.0}, False),
           "v": (BASE_WIDTH ** -0.5 / width, {"sgd": 1 / width, "adam": 1 / width}, False)}
    for name in ("W",) if case.branch == "one" else ("W_a", "W_b"):
        out[name] = (n ** -0.5, {"sgd": sgd_block, "adam": adam_block / width}, stream)
    vector = []
    if case.norm:
        # a post-norm vector acts on the stream itself, once per block: its L updates add without the multiplier
        post = {"sgd": width / depth, "adam": 1 / depth}
        block = post if case.order == "post" else {"sgd": width * sgd_block, "adam": adam_block}
        if case.order != "final":
            vector.append(("ln", block, stream))
        if case.order != "post":
            vector.append(("ln_f", {"sgd": width, "adam": 1.0}, False))
    for name, lr, in_block in vector:
        if case.gain:
            out[name] = (None, lr, in_block)            # a gain: ones
        if case.bias:
            out[name + "_b"] = (0.0, lr, in_block)
    return out


def _norm(x, kind):
    if kind == "layer":
        x = x - x.mean(-1, keepdim=True)
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-12)


def _act(x, fn):
    return torch.tanh(x) if fn == "tanh" else torch.relu(x)


def forward(case: Case, params: dict, tokens, depth: int):
    """Logits (seeds, batch, classes); ``params``: (name, layer) -> (seeds, ...) tensor."""
    seeds = tokens.shape[0]
    scale = float(depth) ** -float(Fraction(case.alpha or 1))

    def normed(x, name, layer):
        if case.norm is None:
            return x
        y = _norm(x, case.norm)
        if case.gain:
            y = y * params[name, layer][:, None, :]
        return y + params[name + "_b", layer][:, None, :] if case.bias else y

    def linear(x, name, layer):
        return torch.einsum("sbj,sij->sbi", x, params[name, layer])

    def branch(x, layer):
        if case.branch == "one":
            return linear(_act(x, case.act), "W", layer)
        return linear(_act(linear(x, "W_a", layer), case.act), "W_b", layer)

    h = params["U", 0].transpose(1, 2)[torch.arange(seeds)[:, None], tokens]
    if case.order == "plain":
        h = branch(normed(h, "ln", 0), 0)
    for layer in range(depth if case.order != "plain" else 0):
        if case.order == "pre":
            h = h + scale * branch(normed(h, "ln", layer), layer)
        elif case.order == "final":
            h = h + scale * branch(h, layer)
        else:
            h = normed(h + scale * branch(h, layer), "ln", layer)
    if case.order != "post":
        h = normed(h, "ln_f", 0)
    return linear(h, "v", 0)


def draw(case: Case, n: int, depth: int, seeds: int, vocab: int, classes: int, generator) -> dict:
    shapes = {"U": (n, vocab), "v": (classes, n)}
    params = {}
    for name, (std, _, in_block) in rules(case, n, depth).items():
        shape = shapes.get(name, (n, n) if name.startswith("W") else (n,))
        for layer in range(depth if in_block else 1):
            value = (torch.ones(seeds, *shape, dtype=torch.float64) if std is None else
                     std * torch.randn(seeds, *shape, dtype=torch.float64, generator=generator))
            params[name, layer] = value.requires_grad_()
    return params


def measure(case: Case, n: int, depth: int, *, seeds: int, batch: int = 4, vocab: int = 16, classes: int = 4,
            seed: int = 0, function_space: bool = True) -> dict:
    """Per-seed arrays: ("gain" | "fro", optimizer, name, layer) and ("rms" | "aligned", optimizer, name)."""
    generator = torch.Generator().manual_seed(seed)
    params = draw(case, n, depth, seeds, vocab, classes, generator)
    tokens = torch.randint(0, vocab, (seeds, batch), generator=generator)
    targets = torch.randint(0, classes, (seeds, batch), generator=generator)
    keys = list(params)
    logits = forward(case, params, tokens, depth)
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, classes), targets.reshape(-1), reduction="sum") / batch
    dl, *grads = torch.autograd.grad(loss, [logits, *params.values()])
    grads = dict(zip(keys, grads))
    lrs = {name: lr for name, (_, lr, _) in rules(case, n, depth).items()}
    out = {}
    steps = {}
    for opt in ("sgd", "adam"):
        for (name, layer), g in grads.items():
            step = (g if opt == "sgd" else torch.sign(g)) * lrs[name][opt]
            steps[opt, name, layer] = step
            flat = (-1,) + (1,) * (g.dim() - 1)
            out["gain", opt, name, layer] = (g * step).flatten(1).sum(1)
            out["fro", opt, name, layer] = step.flatten(1).norm(dim=1)
    out["dl_norm"] = dl.flatten(1).norm(dim=1)
    if function_space:
        detached = {key: p.detach() for key, p in params.items()}
        for opt in ("sgd", "adam"):
            for name in lrs:
                tangents = {key: -steps[opt, key[0], key[1]] if key[0] == name else torch.zeros_like(p)
                            for key, p in detached.items()}
                _, df = torch.func.jvp(lambda p: forward(case, p, tokens, depth), (detached,), (tangents,))
                out["rms", opt, name] = df.flatten(1).pow(2).mean(1).sqrt()
                out["aligned", opt, name] = -(df * dl).flatten(1).sum(1) / out["dl_norm"]
    return {key: value.detach() for key, value in out.items()}
