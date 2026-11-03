"""Is the best learning rate a fixed per-step feature change? (validation for an lr-free target)

For several settings whose optimal Adam lr may differ (data, batch size), sweep the base lr of
the engine-parameterised transformer and log, on a fixed probe batch, the relative change per
optimizer step  rms(h_after - h_before) / rms(h_before)  of several tensors (final hidden state,
logits, MLP activations, attention output; block tensors averaged over layers). If the best lr
corresponds to about the same per-step change in every setting while the lr itself moves, that
change is a candidate target for an lr-free step-size controller.

    python -m experiments.feature_change
"""
from __future__ import annotations

import re
import time

import numpy as np
import torch

from tensor_engine import ADAM, derive, parameterize
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.model_zoo.models import deep_transformer
from experiments.batch_transfer import BASE, BASE_DEPTH, SEQ
from experiments.tinystories import bytes_ as story_bytes, windows

TENSORS = ["ln_f", "unembed", "act", "attn"]
TOKENS = 2_000_000
PROBE_EVERY = 25


def corpora():
    raw = story_bytes()
    text = re.sub(r"\s+", " ", raw.decode("utf-8", errors="ignore").replace("<|endoftext|>", " "))
    words = text.split(" ")
    shuffled = " ".join(words[i] for i in np.random.default_rng(0).permutation(len(words)))
    out = {}
    for name, t in (("text", text), ("words", shuffled)):
        a = np.frombuffer(t.encode(), dtype=np.uint8)
        split = int(len(a) * 0.9)
        out[name] = {"train": a[:split], "eval": a[split:]}
    return out


def rel_change(before, after):
    return float(np.mean([((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt()).item()
                          for a, b in zip(after, before)]))


def run(graph, d, rules, data, batch, lr, seed=0):
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, Shape(BASE, {"width": 1.0, "depth": 2.0}, BASE_DEPTH)).cuda()
    opt = torch.optim.Adam(param_groups(model, lr, 1e-12, base_betas=(0.9, 0.99)), betas=(0.9, 0.99))
    rng = np.random.default_rng(seed)
    probe = windows(data["eval"], 8, SEQ, np.random.default_rng(7))[:, :-1]
    steps = TOKENS // (batch * SEQ)
    changes = {k: [] for k in TENSORS}
    for step in range(steps):
        seq = windows(data["train"], batch, SEQ, rng)
        logits, _ = model(seq[:, :-1])
        loss = loss_fn(logits, seq[:, 1:])
        if not torch.isfinite(loss):
            return float("nan"), None
        opt.zero_grad()
        loss.backward()
        probing = step % PROBE_EVERY == 0
        if probing:
            with torch.no_grad():
                _, before = model(probe, record=True)
        opt.step()
        if probing:
            with torch.no_grad():
                _, after = model(probe, record=True)
            for k in TENSORS:
                changes[k].append(rel_change(before[k], after[k]))
    eval_rng = np.random.default_rng(123)
    with torch.no_grad():
        losses = []
        for _ in range(8):
            seq = windows(data["eval"], 32, SEQ, eval_rng)
            logits, _ = model(seq[:, :-1])
            losses.append(loss_fn(logits, seq[:, 1:]).item())
    # per-step change averaged over the middle and late phases (after the first 10% of steps)
    summary = {k: float(np.mean(v[len(v) // 10:])) for k, v in changes.items()}
    return float(np.mean(losses)), summary


def main():
    data = corpora()
    graph = deep_transformer()
    d = derive(graph, init_independent_of=("depth",))
    rules = parameterize(d, ADAM)
    lrs = [0.002, 0.004, 0.008, 0.016, 0.032]
    settings = [("text", 16), ("words", 16), ("text", 4)]
    for corpus, batch in settings:
        print(f"\n=== {corpus}, batch {batch}x{SEQ}, {TOKENS:,} tokens: per-step relative change (after 10% of training)")
        print("lr        eval    " + "  ".join(f"{k:>9}" for k in TENSORS))
        t0 = time.time()
        rows = []
        for lr in lrs:
            loss, summary = run(graph, d, rules, data[corpus], batch, lr)
            rows.append((lr, loss, summary))
            cells = "  ".join(f"{summary[k]:9.4f}" for k in TENSORS) if summary else "   diverged"
            print(f"{lr:<8g}  {loss:.4f}  {cells}", flush=True)
        best = min(rows, key=lambda r: r[1] if np.isfinite(r[1]) else 1e9)
        print(f"best lr {best[0]:g}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
