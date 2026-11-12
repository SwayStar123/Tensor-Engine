"""The demos' variants on CPU at tiny sizes (experiments/demos/PROTOCOL.md): every variant traces through the frontend's
graph check, derives without unresolved issues, builds every arm's groups with its training executors checked against
the traced paths, and takes two AdamW steps; the plan's phases follow the finished runs."""
from dataclasses import replace
from fractions import Fraction
from functools import lru_cache
import math
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from experiments import verdicts
from experiments.demos import analyze, architecture_part, plan, predictions
from experiments.demos.vast import run
from experiments.models import llama
from experiments.release import arms, sweep
from experiments.release.config import RunConfig
from tensor_engine import ADAM
from tensor_engine.errors import FirstStepRefused
from tensor_engine.exponents import ONE
from tensor_engine.sde import Exposure, Undetermined
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import param_groups
from tensor_engine.torch_optim import DEFAULT_EPS, EngineOptimizer
from tensor_engine.validate import _draw_inputs, _draw_targets, _mean_loss
from tests.step_constants_cases import sampling_sds

pytestmark = pytest.mark.usefixtures("one_thread")

# the engine work each variant's derivation belongs to (docs/cloud_leads/132.md, 133.md, 134.md)
OWNER = {"moe1": "task 132", "moe4": "task 132", "gdn": "task 133", "kda": "task 133"}
# the engine's refusals each owner's task removes, verbatim: their variants fail strictly on any other outcome
_GAIN = ("its sign update's RMS operator norm outgrows its tested gain (claims.NORMALIZED_UPDATE_OPERATOR's floor), so "
         "`grown-map near identity` at that gain is false and the stream's grown-map response is not certified")
_SHARES = ("are not derived (a reduced scale of 35 monomials (more than 32)): read as the whole change built (the "
           "operator-norm bound)")
_ROUTED_EXPERT_ISSUES = [f"blocks.0.mlp.w3: {_GAIN}", f"blocks.0.mlp.w1: {_GAIN}",
                         f"the built shares of the changes read by blocks.0.mlp.w1 {_SHARES}",
                         f"the built shares of the changes read by blocks.0.mlp.w3 {_SHARES}"]
BLOCKERS = {variant: f"engine derivation issues: {_ROUTED_EXPERT_ISSUES}" for variant in ("moe1", "moe4")}


def tiny(variant, arm="engine"):
    """The variant's run config at CPU sizes: width 32 (heads of 8), one block, 2 scan tiles of positions."""
    c = plan.config(variant, arm, plan.PROXY, sweep.PROTOCOL["centres"]["llama"][arm], 1)
    tokens = 2 * 4 * 2 * llama.SCAN_CHUNK
    c.update(width=32, depth=1, vocab=64, seq=2 * llama.SCAN_CHUNK, head_dim=8, batch_seqs=4, micro_seqs=4,
             tokens=tokens, reference={"batch_seqs": 4, "tokens": tokens}, mup_base_width=32, compile=False,
             trace_axes={**c["trace_axes"], "width": [32, 64]})
    return RunConfig(**c)


@pytest.mark.parametrize("variant", [
    pytest.param(v, marks=pytest.mark.xfail(strict=True, raises=arms.EngineRefusal,
                                            reason=f"blocker for {OWNER.get(v, 'task 134')}: {BLOCKERS[v]}"))
    if v in BLOCKERS else v
    for v in plan.VARIANTS
])
def test_variant_derives_builds_and_steps(variant):
    cfg = tiny(variant)
    try:
        _, derivation, _ = arms.engine(cfg)
    except arms.EngineRefusal as refusal:    # names the unresolved issues or the undetermined rule
        if str(refusal) != BLOCKERS.get(variant):
            pytest.fail(f"{variant}: blocker for {OWNER.get(variant, 'task 134')}: {refusal}")
        raise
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


# what the first-step constants of each variant whose engine arm runs refuse today, verbatim (the first refusal in graph
# order; an arm (d) blocker)
KAPPA_REFUSALS = dict.fromkeys(("gdn", "kda"), "first-step coefficients of normalize: an L2 norm")
KAPPA_SEEDS = 16         # inits and batches of the measured first step
EPS_STEP = 1e-6          # base lr of the measured step: small enough that the logits move linearly in it


@lru_cache(maxsize=None)
def _pair_part(name):
    return architecture_part.pair_part(name, tiny)


def _routed_fractions(variant):
    """{engine group: k / N} of the variant's routed experts' parameters (router included: a row's score enters the loss
    only where it is selected), by construction of `llama.RoutedSwiGLU`."""
    cfg = tiny(variant)
    traced, _, _ = arms.derived(cfg)
    return {traced.engine_name(f"{prefix}.{name}"): Fraction(module.k, module.router.out_features)
            for prefix, module in arms.construct(cfg).named_modules() if isinstance(module, llama.RoutedSwiGLU)
            for name, _ in module.named_parameters()}


@pytest.mark.parametrize("name", list(plan.PAIRS))
def test_architecture_part_reports_every_group_once_kappa_or_its_refusal_and_exact_exposures(name):
    """Every B group once, matched (to its namesake when A has one, else to A-only groups) or unmatched with why; every A
    group matched or listed unmatched; κ undetermined with the engine arm's refusal (pinned in BLOCKERS), else with the
    first-step constants' (pinned in KAPPA_REFUSALS), else a positive number (its value: the measured-step test below);
    exposure ratios the rules' at the targets, k / N of each routed variant's construction."""
    part = _pair_part(name)
    cfgs = {variant: tiny(variant) for variant in plan.PAIRS[name]}
    models = {variant: architecture_part.graph_model(cfg) for variant, cfg in cfgs.items()}
    (a, source), (b, target) = ((variant, model.graph.params) for variant, model in models.items())
    assert list(part.groups) == list(target)
    for group in part.groups.values():
        assert bool(group.matches) != bool(group.unmatched), group.name
        names = [m.name for m in group.matches]
        if group.name in source:
            assert names == [group.name]
        else:
            assert set(names) <= source.keys() - target.keys(), group.name
    taken = {m.name for group in part.groups.values() for m in group.matches}
    assert taken | part.unmatched_sources.keys() == source.keys() and not taken & part.unmatched_sources.keys()
    kappas = {a: {m.name: m.kappa for group in part.groups.values() for m in group.matches},
              b: {group.name: group.kappa for group in part.groups.values()}}
    for variant, cfg in cfgs.items():
        refused = architecture_part.refusal(cfg)
        assert refused == BLOCKERS.get(variant), variant
        if refused is not None:
            assert set(kappas[variant].values()) == {Undetermined(f"engine arm refuses: {refused}")}
            continue
        try:
            step_constants(models[variant], ADAM, betas=tuple(cfg.betas), batch=cfg.batch_seqs, seq_len=cfg.seq)
        except FirstStepRefused as step_refused:
            assert str(step_refused) == KAPPA_REFUSALS.get(variant), variant
            assert set(kappas[variant].values()) == {Undetermined(f"first-step constants refused: {step_refused}")}
            continue
        assert variant not in KAPPA_REFUSALS
        assert all(isinstance(kappa, float) and math.isfinite(kappa) and kappa > 0
                   for kappa in kappas[variant].values()), variant
    fractions = {variant: _routed_fractions(variant) for variant in cfgs}
    for variant, model in models.items():
        for group, rule in model.rules.items():
            exposure = rule.exposure.constant * Fraction(rule.exposure.scale.value(model.shape.ratios))
            assert exposure == fractions[variant].get(group, 1), (variant, group)
    for group in part.groups.values():
        for match in group.matches:
            ratio = fractions[b].get(group.name, Fraction(1)) / fractions[a].get(match.name, Fraction(1))
            assert match.exposure == Exposure(ONE, ratio), (group.name, match.name)


def _measured_kappa(cfg, group, seed):
    """The logits' first-order move along -dL/df per unit base lr when only ``group`` takes its first executed engine
    step (`param_groups`, `EngineOptimizer`), on a fresh init and batch: <Δf, -dL/df> / (lr ||dL/df||)."""
    torch.manual_seed(seed)
    model = architecture_part.graph_model(cfg).double()
    inputs = _draw_inputs(model, cfg.batch_seqs, cfg.seq)
    (logits,), _ = model(None, inputs=inputs)
    logits.retain_grad()
    targets = _draw_targets(None, cfg.batch_seqs, cfg.seq, logits.shape[-1])
    _mean_loss(model.graph, [logits], targets, cfg.batch_seqs).backward()
    groups = param_groups(model, EPS_STEP, DEFAULT_EPS, optimizer=ADAM, base_betas=tuple(cfg.betas))
    EngineOptimizer([{**g, "lr": g["lr"] if g["name"].rsplit("__", 1)[0] == group else 0.0} for g in groups]).step()
    with torch.no_grad():
        (after,), _ = model(None, inputs=inputs)
    return float(-((after - logits.detach()) * logits.grad).sum()) / (EPS_STEP * float(logits.grad.norm()))


def test_qk_norm_pair_matches_every_group_at_its_exact_key():
    part = _pair_part("qk_norm")
    assert {group.agreement for group in part.groups.values()} == {"exact key"} and not part.unmatched_sources


_QK_CONTRADICTED = pytest.mark.xfail(strict=True, reason=(
    "findings 2026-11-12 'The engine's init κ under QK-norm moves the opposite way to the measured first step'"))
QK_GROUPS = ["blocks.0.mixer.wv.weight", "blocks.0.mlp.w1.weight",
             *(pytest.param(f"blocks.0.mixer.{w}.weight", marks=_QK_CONTRADICTED) for w in ("wq", "wk"))]


@pytest.mark.parametrize("group", QK_GROUPS)
def test_qk_norm_kappa_ratio_is_the_measured_paired_first_step_ratio(group):
    """κ_A / κ_B of a qk_norm group (what the conversion reads) against the ratio of the measured first steps on the
    same init and batch (the two variants have the same parameters), within the sampling margin of the paired ratios'
    mean over the QK_GROUPS comparisons."""
    part = _pair_part("qk_norm")
    a, b = plan.PAIRS["qk_norm"]
    engine = part.groups[group].matches[0].kappa / part.groups[group].kappa
    ratios = np.array([_measured_kappa(tiny(a), group, seed) / _measured_kappa(tiny(b), group, seed)
                       for seed in range(KAPPA_SEEDS)])
    se = ratios.std(ddof=1) / np.sqrt(KAPPA_SEEDS)
    assert abs(engine - ratios.mean()) <= sampling_sds(KAPPA_SEEDS, len(QK_GROUPS)) * se, (engine, ratios.mean(), se)


@pytest.mark.parametrize("variant", ["gdn", "kda", "moe4"])
def test_the_fast_executor_check_fires_on_a_perturbed_executor(variant, monkeypatch):
    """Negative control: a fast path off by 1% is refused (the delta rule's off by 1% of v, a change its output norm,
    which cancels any per-head scale, keeps)."""
    model = arms.construct(tiny(variant))
    arms.assert_fast_matches_reference(model)
    if variant == "moe4":
        original = torch.Tensor.index_add_
        monkeypatch.setattr(torch.Tensor, "index_add_",
                            lambda tensor, dim, index, source, *a, **k: original(tensor, dim, index, 1.01 * source, *a, **k))
    else:
        original = llama.chunked_delta_rule
        monkeypatch.setattr(llama, "chunked_delta_rule", lambda q, k, v, *a: original(q, k, v, *a) + 0.01 * v)
    with pytest.raises(RuntimeError, match="fast executor"):
        arms.assert_fast_matches_reference(model)


@pytest.mark.parametrize("decay_shape", ["head", "channel"])
def test_chunked_delta_rule_matches_the_scan_across_tiles_and_bounded_decays(decay_shape):
    """`chunked_delta_rule` equals `torch_ops.delta_rule` in float64 over 4 tiles, with decays down to the bounded map's
    floor e^-5 (a tile's cumulative decay at its extreme)."""
    generator = torch.Generator().manual_seed(3)
    B, T, H, d = 2, 4 * llama.SCAN_CHUNK, 3, 5
    q, k = (F.normalize(torch.randn(B, T, H, d, dtype=torch.float64, generator=generator), dim=-1) for _ in range(2))
    v = torch.randn(B, T, H, d, dtype=torch.float64, generator=generator)
    logits = 8 * torch.randn(B, T, H, *((d,) if decay_shape == "channel" else ()), dtype=torch.float64,
                             generator=generator)
    decay = llama.bounded_decay(logits)
    beta = torch.sigmoid(torch.randn(B, T, H, dtype=torch.float64, generator=generator))
    expected = llama.delta_rule(q, k, v, decay, beta)
    assert torch.allclose(llama.chunked_delta_rule(q, k, v, decay, beta), expected, rtol=0,
                          atol=1e-10 * float(expected.abs().max()))
    assert float(decay.min()) < math.exp(-4.9)


def _rows(optimum, losses=None):
    """Finished-run records of every phase-P run, val loss (log2 lr - ``optimum``)^2 unless ``losses`` names it."""
    rows = []
    for variant, arm in plan.cells():
        for c in plan._phase_runs("P", [], variant, arm):
            loss = (losses or {}).get((variant, arm, c["log2_lr"]), (c["log2_lr"] - optimum) ** 2)
            rows.append({**c, "val_loss": loss})
    return rows


def test_phases_centre_the_width_grids_on_the_proxy_optimum_and_extend_at_an_edge():
    rows = _rows(-9.0)
    assert plan.phase_configs("Px", rows) == ([], [])
    configs, _ = plan.phase_configs("W1", rows)
    grid = sweep.half_grid(-9.0, plan.POINTS["width"])
    assert {(c["width"], c["log2_lr"]) for c in configs} == {(w, lr) for w in plan.WIDTHS[1:] for lr in grid}
    assert len(configs) == len(plan.VARIANTS) * len(plan.ARMS) * len(plan.WIDTHS[1:]) * len(grid)
    with pytest.raises(verdicts.Pending):
        plan.phase_configs("W2", rows)
    configs, _ = plan.phase_configs("Px", _rows(-20.0))    # below every arm's grid: each extends below its edge
    for arm in plan.ARMS:
        edge = sweep.half_grid(sweep.PROTOCOL["centres"]["llama"][arm], plan.POINTS["proxy"])[0]
        found = {(plan.variant_of(c), c["log2_lr"]) for c in configs if c["arm"] == arm}
        assert found == {(v, lr) for v in plan.VARIANTS for lr in (edge - 1, edge - 0.5)}, arm


def test_compared_seeds_run_on_seed_ones_finite_block():
    rows = _rows(-9.0)
    widths = plan.WIDTHS[1:]
    rows += [{**c, "val_loss": math.inf if c["log2_lr"] == -7.5 else (c["log2_lr"] + 9) ** 2}
             for c in plan.phase_configs("W1", rows)[0]]
    configs, _ = plan.phase_configs("W2", rows)
    wide = {c["log2_lr"] for c in configs if c["width"] in widths}
    assert wide == {-10.5, -10.0, -9.5, -9.0, -8.5, -8.0}    # the diverged -7.5 ends the block
    assert {c["seed"] for c in configs} == set(plan.COMPARED)


def test_drift_prediction_reads_the_sign_of_every_update_mismatch():
    def entries(**updates):
        return {name: {"init": {"width": 0}, "update": {"width": u}} for name, u in updates.items()}

    engine = entries(a=-1, b=-1, c=0)
    assert predictions.drift(engine, entries(a=0, b=0, c=0), "width")["direction"] == "falls"
    assert predictions.drift(engine, entries(a=0, b=-1, c=0), "width")["interval"] == ["-1", "0"]
    assert predictions.drift(engine, entries(a=-1, b=-1, c=0), "width")["direction"] == "none"
    assert predictions.drift(engine, entries(a=-2, b=-1, c=0), "width")["direction"] == "rises"
    assert predictions.drift(engine, entries(a=-2, b=0, c=0), "width")["direction"] == "mixed"


def _curves(variant, arm, loss):
    """Finished records of a full width curve set: P's grid and every width's 7 points, seeds 1 and COMPARED."""
    rows = []
    for width in plan.WIDTHS:
        centre = sweep.PROTOCOL["centres"]["llama"][arm] if width == plan.PROXY else -9.0
        grid = sweep.half_grid(centre, plan.POINTS["proxy" if width == plan.PROXY else "width"])
        rows += [{**plan.config(variant, arm, width, lr, seed), "val_loss": loss(lr, seed)}
                 for lr in grid for seed in (1, *plan.COMPARED)]
    return rows


def test_width_verdicts_pass_a_fixed_optimum_and_leave_a_diverged_grid_undetermined(monkeypatch):
    monkeypatch.setattr(plan, "VARIANTS", {"qk": plan.VARIANTS["qk"]})
    monkeypatch.setattr(plan, "ARMS", ("engine", "sp"))
    rows = _curves("qk", "engine", lambda lr, seed: (lr + 9) ** 2 / 4 + 3 + random.Random(f"{lr} {seed}").gauss(0, 1e-4))
    rows += _curves("qk", "sp", lambda lr, seed: math.inf)
    data = {"variants": {"qk": {"drift": {"sp": {"width": {"direction": "falls"}}}}}}
    found = analyze.width_verdicts(rows, data)
    assert found["qk", "engine"][:2] == ("fixed", "PASS") and abs(found["qk", "engine"][2]) < 1e-3
    assert found["qk", "sp"][:2] == ("falls", "undetermined")


class _Store:
    def __init__(self, objects):
        self.objects = dict(objects)

    def list(self, prefix):
        return [(key, None, len(data), None) for key, data in self.objects.items() if key.startswith(prefix)]

    def get(self, key):
        return SimpleNamespace(data=self.objects[key])

    def put(self, key, data):
        self.objects[key] = data


def test_synchronise_restores_and_uploads_finished_runs_only(tmp_path):
    for name in ("local", "started"):
        (tmp_path / "runs" / name).mkdir(parents=True)
        for record in run.RECORDS[:-1]:
            (tmp_path / "runs" / name / record).write_text(f"{name} {record}")
    (tmp_path / "runs" / "local" / "final.json").write_text("local final")
    store = _Store({f"{run.PREFIX}remote/{record}": f"remote {record}".encode() for record in run.RECORDS})
    run.synchronise(store, tmp_path)
    assert (tmp_path / "runs" / "remote" / "final.json").read_text() == "remote final.json"
    assert store.objects[f"{run.PREFIX}local/final.json"] == b"local final"
    assert not any(key.startswith(f"{run.PREFIX}started/") for key in store.objects)


def test_trainer_env_holds_one_gpu_and_neither_rendezvous_nor_credentials(monkeypatch):
    for key, value in {"RANK": "3", "LOCAL_RANK": "1", "MASTER_PORT": "1", "TORCHELASTIC_RUN_ID": "x",
                       "R2_SECRET_ACCESS_KEY": "s", "CUDA_VISIBLE_DEVICES": "4,5,6", "RELEASE_ROOT": "/r"}.items():
        monkeypatch.setenv(key, value)
    env = run.trainer_env(1)
    assert env["CUDA_VISIBLE_DEVICES"] == "5" and env["RELEASE_ROOT"] == "/r"
    assert not {"RANK", "LOCAL_RANK", "MASTER_PORT", "TORCHELASTIC_RUN_ID", "R2_SECRET_ACCESS_KEY"} & env.keys()


@pytest.mark.slow
def test_registered_predictions_are_current_and_qk_norm_is_the_null_control():
    """PROTOCOL.md's generated block and predictions.json equal the engine's current derivations, and the engine
    changes no QK-norm rule along width (the registered null control, PROTOCOL "Questions" 1)."""
    data = predictions.generate()
    stale = [path.name for path, text in predictions.outputs(data).items()
             if not path.exists() or path.read_text(encoding="utf-8") != text]
    assert stale == [], f"stale {stale}: python -m experiments.demos.predictions --write"
    assert data["pairs"]["qk_norm"]["same_along_width"]
