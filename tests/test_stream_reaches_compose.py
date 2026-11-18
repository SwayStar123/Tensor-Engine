"""`crossover.PATH_MIX` keeps the products of every subset of a row's tied reaches. The shipped Llama shows why no
pair may be dropped: with D(S) the block output's change after the gate's steps of AdamW training only the parameters
in S (the others restored after every step), the second difference D({a,b}) - D({a}) - D({b}) of every pair of the
stream row's reaches is nonzero, so no pairwise factorisation of the change drops an atom (findings 2026-11-11)."""
import argparse
import copy
import itertools

import pytest
import torch

from experiments.release import coord
from experiments.release.arms import build, predicted
from experiments.release.train import training_loss

NON_ADDITIVE = 1e-3     # at widths[0] (width 128, 1 x 32 design) the smallest pair measures 1.2e-2 at one step; noise ~1e-16


def _change(model0, groups0, inputs, targets, train, steps):
    """The block output's change after ``steps`` AdamW steps training only the parameters named in ``train``."""
    model = copy.deepcopy(model0)
    names = {id(p): n for n, p in model0.named_parameters()}
    by = dict(model.named_parameters())
    groups = [{**{k: v for k, v in g.items() if k != "params"}, "params": [by[names[id(p)]] for p in g["params"]]}
              for g in groups0]
    optimizer = torch.optim.AdamW(groups)
    start = {n: p.detach().clone() for n, p in model.named_parameters()}
    seen = []
    hook = model.blocks[0].register_forward_hook(
        lambda module, args, out: seen.append((out[0] if isinstance(out, tuple) else out).detach()))
    model.eval()
    model(inputs)
    for _ in range(steps):
        model.train()
        optimizer.zero_grad()
        training_loss(model, model(inputs), targets)[0].backward()
        optimizer.step()
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n not in train:
                    p.copy_(start[n])
    model.eval()
    model(inputs)
    hook.remove()
    return seen[-1] - seen[0]


@pytest.mark.slow
@pytest.mark.parametrize("steps", [1, coord.STEPS])
def test_every_pair_of_llamas_stream_reaches_shares_a_term(steps):
    widths = list(coord.WIDTHS["llama"])
    cfg = coord._config(argparse.Namespace(log2_lr=-8, steps=steps), "llama", "engine", widths[0], 1, widths)
    traced, derivation = predicted(cfg)
    graph = traced.graph
    row = [op.output.name for op in graph.ops if op.kind == "residual"][-1]     # the block's last write: its output
    reached = [r for r in derivation.crossover_reach("width")[("delta", row)] if r.mixed]
    torch.manual_seed(0)
    model0, groups0, _ = build(cfg, sparse_moe=False)
    model0 = model0.double()
    torch_names = {traced.engine_name(n): n for n, _ in model0.named_parameters()}
    params = {op.output.name: torch_names[op.param.name] for op in graph.ops if op.param is not None}
    carriers = [params[r.crossover.tensor] for r in reached]
    assert len(set(carriers)) == len(reached) > 1     # one distinct parameter per mixed reach the derivation reports
    tokens = coord.draw_tokens(cfg, "cpu")
    inputs, targets = tokens[:, :-1], tokens[:, 1:]
    changes = {}

    def change(train):
        key = frozenset(train)
        if key not in changes:
            changes[key] = _change(model0, groups0, inputs, targets, key, steps)
        return changes[key]

    for a, b in itertools.combinations(carriers, 2):
        both = change({a, b})
        second = float((both - change({a}) - change({b})).norm() / both.norm())
        assert second > NON_ADDITIVE, (a, b, second)
