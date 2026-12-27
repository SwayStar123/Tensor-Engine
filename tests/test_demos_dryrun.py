"""The demos' variants on CPU at tiny sizes (experiments/demos/PROTOCOL.md): every variant traces through the frontend's
graph check, derives without unresolved issues, builds every arm's groups with its training executors checked against
the traced paths, and takes two AdamW steps; the plan's phases and the analysis follow the finished runs."""
from dataclasses import replace
import json
import math
import random

import pytest
import torch
import torch.nn.functional as F

from experiments.demos import analyze, plan, predictions
from experiments.release import arms, sweep
from experiments.release.config import RunConfig
from tensor_engine import finite_width as fw
from tensor_engine.effective_positions import declared

pytestmark = pytest.mark.usefixtures("one_thread")
FIRST = plan.COMPARED[:plan.LOOKS[0]]    # the first look's compared seeds


def tiny(variant, arm="engine", depth=None):
    """The variant's run config at CPU sizes: width 32 (heads of 8), one layer pattern of blocks unless ``depth``,
    sequence 32."""
    c = plan.config(variant, arm, plan.PROXY, sweep.PROTOCOL["centres"]["llama"][arm], 1)
    tokens = 8 * 32
    c.update(width=32, depth=depth or len(c["mixers"]), vocab=64, seq=32, head_dim=8, batch_seqs=4,
             micro_seqs=4, tokens=tokens, reference={"width": 32, "batch_seqs": 4, "tokens": tokens}, mup_base_width=32,
             compile=False, trace_axes={**c["trace_axes"], "width": [32, 64]})
    return RunConfig(**c)


def delta(mixer, arm="engine"):
    """`tiny` dense with a ``mixer`` (gdn or kda) delta layer before its attention layer."""
    return replace(tiny("dense", arm), mixers=(mixer, "attention"), depth=2)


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


def _rows(optimum, loss=None):
    """Finished-run records of every phase-P run (seeds 1-3), LOSS (log2 lr - ``optimum``)² unless ``loss``
    (variant, arm, lr, seed) gives it."""
    rows = []
    for variant, arm in plan.cells():
        for c in plan._phase_runs("P", [], variant, arm):
            lr = c["log2_lr"]
            value = (lr - optimum) ** 2 if loss is None else loss(variant, c["arm"], lr, c["seed"])
            rows.append({**c, plan.LOSS: value})
    return rows


def _curves(variant, arm, optimum, noise=1e-4, shift=0.0, loss=None, seeds=FIRST):
    """Finished records of a cell's curve set: seed 1, P's seeds and the compared ``seeds`` (default the first look's)
    on the proxy's registered grid, elsewhere seed 1 and ``seeds`` on 7 points centred on the proxy optimum; LOSS (lr -
    optimum(width))² / 4 + 3 + ``shift`` + noise unless ``loss`` (width, lr, seed) gives it."""
    def value(width, lr, seed):
        if loss is not None:
            return loss(width, lr, seed)
        noisy = random.Random(f"{variant} {arm} {width} {lr} {seed}").gauss(0, noise)
        return (lr - optimum(width)) ** 2 / 4 + 3 + shift + noisy

    def runs(width, grid, seeds):
        return [{**plan.config(variant, arm, width, lr, seed), plan.LOSS: value(width, lr, seed)}
                for lr in grid for seed in seeds]

    proxy = plan.registered([], variant, arm, plan.PROXY)
    rows = runs(plan.PROXY, proxy, sorted({*plan.PROXY_SEEDS, *seeds}))
    for width in plan.WIDTHS[1:]:
        rows += runs(width, sweep.half_grid(optimum(plan.PROXY), plan.POINTS["width"]), (1, *seeds))
    return rows


@pytest.fixture
def predicting(tmp_path, monkeypatch):
    """Registers dense SP's predicted width drift ``direction`` (the Engine's "none"; SP's "none" until set): a
    predictions.json `plan` reads."""
    path = tmp_path / "predictions.json"
    monkeypatch.setattr(plan, "PREDICTIONS", path)

    def write(direction):
        drift = {arm: {"width": {"direction": d}} for arm, d in (("engine", "none"), ("sp", direction))}
        path.write_text(json.dumps({"variants": {"dense": {"drift": drift}}}), encoding="utf-8")
    write("none")
    return write


def _verdicts(predicting, rows, direction):
    """`analyze.width_verdicts` with dense SP's predicted drift ``direction``."""
    predicting(direction)
    return analyze.width_verdicts(rows)


@pytest.mark.generated("demos predictions")
@pytest.mark.slow
def test_registered_predictions_are_current_and_no_variant_is_refused():
    """PROTOCOL.md's generated block and predictions.json equal the engine's current derivations (at TRACE_SEQ); every
    variant derives."""
    data = predictions.generate()
    stale = [path.name for path, text in predictions.outputs(data).items()
             if not path.exists() or path.read_text(encoding="utf-8") != text]
    assert stale == [], f"stale {stale}: python -m experiments.demos.predictions --write"
    assert data["variants"].keys() == plan.VARIANTS.keys()
    assert not [variant for variant, dump in data["variants"].items() if "refused" in dump]
    for variant, dump in data["variants"].items():     # onsets at the run's uses per step, not the trace's
        run = predictions.proxy_config(variant)
        hard = fw.SignAction(declared(run.batch_seqs * run.seq, "hard uses")).onsets(plan.TAU).slope
        found = dump["plateau"]["width"]
        assert found["onsets"] == [pytest.approx(hard)] * 2
        assert found["off"] == sorted(found["off"]) and len(found["off"]) == found["of"] > 0
        assert found["fans"][1] < hard
        for drift in dump["drift"].values():     # no update mismatch: "none" by exponents, off the plateau here
            untested = drift["width"]["direction"] == "undetermined"
            assert untested == (not drift["width"]["update"]) and untested == (drift["width"]["interval"] is None)


def test_a_sign_stepped_arm_has_no_none_and_its_plateau_is_read_at_the_runs_shape():
    """`predictions.plateau` enumerates the stepped sign reads from the graph, not from the trace's crossovers: traced at
    one use per step (no crossover recorded, P_eff = 1) both reads (fans 32, 64) are listed and past the slope onset
    5 (pi / 2 - 1); run at 200 times the trace's tokens (T = 200, onset 5 (100 pi - 1) = 1566) both are off it. A
    "none" is "undetermined", with no slope interval, for any sign-stepped arm, on its plateau too (P_eff does not fix
    the optimum's drift); it stands for an arm with no sign read (SGD), and a "falls" is kept. Uses that are not per
    traced token are refused."""
    from tensor_engine import ADAM, SGD, derive_for
    from tensor_engine.claims import SIGN_UPDATE_COHERENCE
    from tests.test_finite_width import head
    none = {"direction": "none", "interval": ["0", "0"], "update": {}, "init": {}, "factors": {}}
    undetermined = {**none, "direction": "undetermined", "interval": None}
    d = derive_for(head(base_uses=1), ADAM)
    assert not [c for cs in d.crossovers.values() for c in cs if c.claim == SIGN_UPDATE_COHERENCE.name]
    at_trace, at_run = (predictions.plateau(d, ADAM, "width", scale, 1) for scale in (1, 200))
    assert at_trace == {"off": [], "of": 2, "fans": [32, 64], "onsets": [pytest.approx(5 * (math.pi / 2 - 1))] * 2}
    assert at_run["off"] == ["W1", "head"] and at_run["onsets"][0] == pytest.approx(5 * (100 * math.pi - 1))
    assert predictions._undetermined(none, at_trace) == predictions._undetermined(none, at_run) == undetermined
    unsigned = predictions.plateau(derive_for(head(base_uses=1), SGD), SGD, "width", 200, 1)
    assert unsigned == {"off": [], "of": 0, "fans": None, "onsets": None}
    assert predictions._undetermined(none, unsigned) == none
    falls = {**none, "direction": "falls", "interval": ["-1", "0"]}
    assert predictions._undetermined(falls, at_run) == falls
    with pytest.raises(ValueError, match="not per token"):
        predictions.plateau(derive_for(head(base_uses=2), ADAM), ADAM, "width", 1, 4)
