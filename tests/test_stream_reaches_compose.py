"""`crossover.PATH_MIX` keeps the products of every subset of a row's tied reaches. With D(S) the block output's change
after AdamW steps training only the parameters in S (the others restored after every step), the shipped Llama at
width 128 has a nonzero second difference D({a,b}) - D({a}) - D({b}) for every pair of the stream row's mixed reaches,
far above the same pipeline's reading on a pair additive by construction (findings 2026-11-11). Whether it survives
width growth is open."""
import argparse
import copy
import itertools

import pytest
import torch

from experiments.release import coord
from experiments.release.arms import build, predicted
from experiments.release.train import training_loss

MARGIN = 1e6    # a non-additive pair reads this many times above the additive control (or float64 eps, if larger)


def _change(model0, groups0, run, block, train, steps):
    """The change of ``block``'s output under ``run`` after ``steps`` AdamW steps training only the parameters named in
    ``train`` (``run`` does the forward and returns the loss)."""
    model = copy.deepcopy(model0)
    names = {id(p): n for n, p in model0.named_parameters()}
    by = dict(model.named_parameters())
    groups = [{**{k: v for k, v in g.items() if k != "params"}, "params": [by[names[id(p)]] for p in g["params"]]}
              for g in groups0]
    optimizer = torch.optim.AdamW(groups)
    start = {n: p.detach().clone() for n, p in model.named_parameters()}
    seen = []
    hook = block(model).register_forward_hook(
        lambda module, args, out: seen.append((out[0] if isinstance(out, tuple) else out).detach()))
    model.eval()
    run(model)
    for _ in range(steps):
        model.train()
        optimizer.zero_grad()
        run(model).backward()
        optimizer.step()
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n not in train:
                    p.copy_(start[n])
    model.eval()
    run(model)
    hook.remove()
    return seen[-1] - seen[0]


def _second_differences(model0, groups0, run, block, carriers, steps):
    """|D({a,b}) - D({a}) - D({b})| / |D({a,b})| for every pair of ``carriers``."""
    changes = {}

    def change(train):
        key = frozenset(train)
        if key not in changes:
            changes[key] = _change(model0, groups0, run, block, key, steps)
        return changes[key]

    return {(a, b): float((change({a, b}) - change({a}) - change({b})).norm() / change({a, b}).norm())
            for a, b in itertools.combinations(carriers, 2)}


class _Parallel(torch.nn.Module):
    """y = A x + B x read by a fixed linear loss: each weight's gradient is constant, so A's and B's changes add."""

    def __init__(self):
        super().__init__()
        self.a = torch.nn.Linear(16, 16, bias=False)
        self.b = torch.nn.Linear(16, 16, bias=False)

    def forward(self, x):
        return self.a(x) + self.b(x)


def _additive_null(steps):
    """The pipeline's second difference on the additive pair, with decay on so a frozen group that moves shows."""
    torch.manual_seed(0)
    model = _Parallel().double()
    inputs = torch.randn(8, 16, dtype=torch.float64)
    readout = torch.randn(8, 16, dtype=torch.float64)
    groups = [{"params": list(model.parameters()), "lr": 1e-2, "weight_decay": 0.1}]
    seconds = _second_differences(model, groups, lambda m: (m(inputs) * readout).sum(), lambda m: m,
                                  ["a.weight", "b.weight"], steps)
    return max(seconds.values())


@pytest.mark.parametrize("steps", [1, coord.STEPS])
def test_an_additive_pair_reads_zero(steps):
    assert _additive_null(steps) < 1e3 * torch.finfo(torch.float64).eps


def test_the_additive_control_fires_when_frozen_parameters_move(monkeypatch):
    shipped = _change

    def unrestored(model0, groups0, run, block, train, steps):
        return shipped(model0, groups0, run, block, {n for n, _ in model0.named_parameters()}, steps)

    monkeypatch.setitem(globals(), "_change", unrestored)
    assert _additive_null(coord.STEPS) > 0.5


@pytest.mark.slow
@pytest.mark.parametrize("steps", [1, coord.STEPS])
def test_every_pair_of_llamas_stream_reaches_is_non_additive_at_width_128(steps):
    widths = list(coord.WIDTHS["llama"])
    cfg = coord._config(argparse.Namespace(log2_lr=-8, steps=steps), "llama", "engine", widths[0], 1, widths)
    traced, derivation = predicted(cfg)
    graph = traced.graph
    row = [op.output.name for op in graph.ops if op.kind == "residual"][-1]     # the block's last write: its output
    reached = [r for r in derivation.crossover_reach("width")[("delta", row)] if r.mixed]
    torch.manual_seed(0)
    model0, groups0, _ = build(cfg)
    model0 = model0.double()
    torch_names = {traced.engine_name(n): n for n, _ in model0.named_parameters()}
    params = {op.output.name: torch_names[op.param.name] for op in graph.ops if op.param is not None}
    carriers = [params[r.crossover.tensor] for r in reached]
    assert len(set(carriers)) == len(reached) >= 2    # one distinct parameter per mixed reach the derivation reports
    tokens = coord.draw_tokens(cfg, "cpu")
    inputs, targets = tokens[:, :-1], tokens[:, 1:]
    threshold = MARGIN * max(_additive_null(steps), torch.finfo(torch.float64).eps)
    seconds = _second_differences(model0, groups0, lambda m: training_loss(m, m(inputs), targets)[0],
                                  lambda m: m.blocks[0], carriers, steps)
    assert all(second > threshold for second in seconds.values()), (threshold, seconds)
