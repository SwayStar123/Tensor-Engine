"""Dry run of the demo scripts on CPU at tiny sizes (experiments/demos/PROTOCOL.md): every variant traces through the
frontend's graph check, derives without unresolved issues, builds every arm's groups with its training executors
checked against the traced paths, and takes two AdamW steps."""
from dataclasses import replace
import math

import pytest
import torch
import torch.nn.functional as F

from experiments.demos import plan
from experiments.models import llama
from experiments.release import arms, sweep
from experiments.release.config import RunConfig

pytestmark = [pytest.mark.usefixtures("one_thread"), pytest.mark.on_change("experiments/demos/",
                                                                           "experiments/release/arms.py",
                                                                           "experiments/models/",
                                                                           "tensor_engine/frontend.py",
                                                                           "tensor_engine/codegen.py",
                                                                           "tensor_engine/torch_bridge.py")]


@pytest.fixture(autouse=True)
def no_refusals(monkeypatch):
    """No variant is refused, independent of the registered predictions.json."""
    monkeypatch.setattr(plan, "refused", dict)


def tiny(variant, arm="engine", depth=None):
    """The variant's run config at CPU sizes: width 32 (heads of 8), one layer pattern of blocks unless ``depth``, 2
    scan tiles of positions."""
    c = plan.config(variant, arm, plan.PROXY, sweep.PROTOCOL["centres"]["llama"][arm], 1)
    tokens = 2 * 4 * 2 * llama.SCAN_CHUNK
    c.update(width=32, depth=depth or len(c["mixers"]), vocab=64, seq=2 * llama.SCAN_CHUNK, head_dim=8, batch_seqs=4,
             micro_seqs=4, tokens=tokens, reference={"width": 32, "batch_seqs": 4, "tokens": tokens}, mup_base_width=32,
             compile=False, trace_axes={**c["trace_axes"], "width": [32, 64]})
    return RunConfig(**c)


@pytest.mark.parametrize("variant", list(plan.VARIANTS))
def test_variant_derives_builds_and_steps(variant):
    cfg = tiny(variant)
    _, derivation, _ = arms.engine(cfg)    # an EngineRefusal names the unresolved issues or the undetermined rule
    assert derivation.unresolved == []
    for arm in plan.ARMS:
        model, groups, _ = arms.build(replace(cfg, arm=arm))
        arms.assert_fast_matches_reference(model)
        optimizer = torch.optim.AdamW(groups)
        before = [p.detach().clone() for p in model.parameters()]
        tokens = torch.randint(0, cfg.vocab, (cfg.batch_seqs, cfg.seq + 1), generator=torch.Generator().manual_seed(0))
        for _ in range(2):
            optimizer.zero_grad()
            logits = model(tokens[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())
            loss.backward()
            optimizer.step()
            assert math.isfinite(loss.item()), (variant, arm)
        moved = [not torch.equal(a, b) for a, b in zip(before, model.parameters())]
        assert all(moved), (variant, arm, [n for (n, _), m in zip(model.named_parameters(), moved) if not m])
