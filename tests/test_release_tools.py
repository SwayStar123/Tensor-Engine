import collections
import csv
import dataclasses
import json
import math
import random
import re
import shutil
import statistics
import types
from pathlib import Path

import numpy as np
import pytest
from scipy import stats
import torch

from experiments import verdicts
from experiments.models.deepseek import DeepSeekV41, Dims
from experiments.models.llama import Llama
from experiments.release import (
    advance,
    analyze,
    arms,
    check_env,
    collect,
    coord,
    gates,
    gpt2_reference,
    pack,
    preprocess,
    sweep,
    train,
)
from experiments.release.arms import TUNED_ROLES
from experiments.release.config import RunConfig
from experiments.release.data import Order, Shards, manifest_identity
from experiments.release.train import NO_EDITS, digest, main as train_main
from tensor_engine import crossover
from tests import release_coord, release_fixtures
from tests.release_fixtures import due_looks, planted_optimum, planted_result, write_planted, write_run
from tests.test_release_train import REAL_AUTHORIZE, _tiny_config, _write_data, tiny_registry

CONFIG_FIELDS = {field.name for field in dataclasses.fields(RunConfig)}
pytestmark = pytest.mark.usefixtures("one_thread", tiny_registry.__name__)    # tiny models: one thread; their own registry


@pytest.fixture(autouse=True)
def _no_plots(request, monkeypatch):
    if request.node.get_closest_marker("corpus") is None:      # the corpus tests' subject is the landscape PNGs
        monkeypatch.setattr(analyze, "plot_landscapes", lambda _rows, _output: None)


def test_preprocess_shards_and_verify(tmp_path):
    docs = [("0", "abc"), ("1", "defgh")]
    manifest = preprocess.encode_documents(
        docs,
        lambda text: list(text.encode()),
        tmp_path,
        tokenizer="bytes",
        vocab=256,
        eos=256,
        shard_tokens=4,
    )
    manifest["source"] = {"dataset": "text", "config": None, "files": []}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert preprocess.verify(tmp_path)
    shard = next(tmp_path.glob("*.bin"))
    content = bytearray(shard.read_bytes())
    content[0] ^= 1
    shard.write_bytes(content)
    assert not preprocess.verify(tmp_path)


def test_sweep_grid_and_reference():
    rows = sweep.generate("medium", "W", "grid", "/does/not/exist")
    curve = [
        r
        for r in rows
        if r["arch"] == "llama" and r["arm"] == "engine" and r["width"] == 256
    ]
    assert [r["log2_lr"] for r in curve] == [-9.5, -9, -8.5, -8, -7.5, -7, -6.5]
    assert all(
        r["reference"] == {"width": 512, "depth": 8, "batch_seqs": 256, "tokens": 2_100_000_000} for r in curve
    )


@pytest.mark.parametrize("arch", sweep.ARCHS)
def test_every_stage_reads_its_base_constants_at_the_p_build(arch):
    """P tunes the base constants at the proxy, so its reference is its own build; every other stage's is the proxy's
    shape, and T / XT, which transfer in batch and duration too, the whole P build."""
    proxy = sweep.PROTOCOL["proxy"][arch]
    tuning = sweep.base_config("medium", "P", arch, "engine", *proxy, 0.0, 1)
    shape = ("width", "depth", *(("experts",) if arch == "deepseek" else ()))
    built = {field: tuning[field] for field in (*shape, "batch_seqs", "tokens")}
    assert tuning["reference"] == built
    for stage in ("W", "L", "D", "X", "T", "XT"):
        config = sweep.base_config("medium", stage, arch, "engine",
                                   *(proxy if stage == "X" else sweep._shape(stage, arch, "medium")[0]), 0.0, 1)
        own = {field: config[field] for field in ("batch_seqs", "tokens")}
        assert config["reference"] == ({**built, **own} if stage in ("W", "L", "D", "X") else built), stage


def test_tiny_grid_and_pack_decision(tmp_path):
    rows = sweep.generate("small", "smoke", "tiny", tmp_path)
    assert len(rows) == 126
    curve = [
        row
        for row in rows
        if row["arch"] == "deepseek" and row["arm"] == "mup" and row["width"] == 512
    ]
    assert [row["log2_lr"] for row in curve] == [-11.5, -11, -10.5, -10, -9.5, -9, -8.5]
    task_list = tmp_path / "tasks.list"
    task_list.write_text("# note\nfirst\n\nsecond\nthird\n")
    assert pack.commands(task_list, 1, 2) == [(5, "third")]
    assert pack.outcome([0, 0]) == "done"
    assert pack.outcome([0, 3]) == "requeue"
    assert pack.outcome([0, 7]) == "failed"
    assert pack.outcome([3, 7]) == "requeue"    # a failed sibling must not strand the task that asked for a requeue


def test_collect_reports_pass_fail_and_missing(tmp_path):
    (tmp_path / "coord").mkdir()
    (tmp_path / "coord" / "llama.json").write_text(json.dumps({"passed": True}))
    (tmp_path / "coord" / "deepseek.json").write_text(json.dumps({"passed": False}))
    output = collect.collect("1a", tmp_path)
    summary = (output / "summary.md").read_text()
    assert "1a.1 coordinates" in summary and "**FAIL**" in summary
    assert "1a.2 tiny landscape" in summary and "**MISSING**" in summary
    assert (tmp_path / "collect" / "1a.tar.gz").exists()
    (tmp_path / "check_env.json").write_text("{}")
    assert _gate_status("1b", tmp_path, "1b.1") == "FAIL"


def test_environment_gate_validates_payload(tmp_path):
    (tmp_path / "check_env.json").write_text(json.dumps(_environment_payload()))
    assert _gate_status("1b", tmp_path, "1b.1") == "PASS"
    payload = _environment_payload()
    payload["trace"]["deepseek"]["issues"] = ["unsupported op"]
    (tmp_path / "check_env.json").write_text(json.dumps(payload))
    assert _gate_status("1b", tmp_path, "1b.1") == "FAIL"


def test_duration_parity_smoke_and_requeue_matrices(tmp_path):
    duration = sweep.generate("small", "D", "grid", tmp_path)
    llama_engine = [
        row for row in duration if row["arch"] == "llama" and row["arm"] == "engine"
    ]
    proxy = next(row for row in llama_engine if row["duration_factor"] == 1.0)
    assert proxy["reference"] == {field: proxy[field] for field in ("width", "depth", "batch_seqs", "tokens")}
    # every duration keeps the 1x proxy as its reference, so the engine's duration rule sees tokens / reference
    assert {
        (row["duration_factor"], row["tokens"] / row["reference"]["tokens"])
        for row in llama_engine
    } == {(0.25, 0.25), (1.0, 1.0), (4.0, 4.0)}
    assert all(row["reference"] == proxy["reference"] for row in duration if row["arch"] == "llama")
    parity = sweep.generate("small", "T", "parity", tmp_path)
    assert [
        (row["arch"], row["width"], row["depth"], row["batch_seqs"], row["tokens"])
        for row in parity
    ] == [("llama", 768, 12, 512, 10_000_000_000)]
    smoke = sweep.generate("small", "smoke", "smoke", tmp_path)
    assert all(
        row["head_dim"] == 16 and row["batch_seqs"] == 8 and row["micro_seqs"] == 4
        for row in smoke
    )
    assert all(row["reference"] == {**sweep.trace_base(row), "batch_seqs": 8, "tokens": row["tokens"]} for row in smoke)


def test_every_diagnostic_config_divides_its_batch_over_its_own_topology(tmp_path):
    """The trainer's check: each registered diagnostic run's batch splits exactly over the ranks its recipe names."""
    for phases in sweep.DIAGNOSTIC_PHASES.values():
        for phase in phases:
            for c in sweep.diagnostic_phase(tmp_path, phase):
                assert c["batch_seqs"] % (c["nodes"] * c["ranks_per_node"] * c["micro_seqs"]) == 0, (phase, c["name"])


@pytest.mark.parametrize("arch", ["llama", "deepseek"])
def test_parameter_estimate_is_exact_model_count(arch):
    width, depth, vocab, experts = 128, 2, 320, 4
    if arch == "llama":
        model = Llama(width, depth, vocab, 128, head_dim=64)
    else:
        model = DeepSeekV41(
            width, depth, experts, vocab=vocab,
            dims=Dims(**sweep.DEEPSEEK_DIMS),
        )
    assert sweep._estimate_params(arch, width, depth, vocab, experts) == sum(
        parameter.numel() for parameter in model.parameters()
    )


def test_medium_target_resources_follow_time_and_parallel_rules():
    llama = sweep.base_config("medium", "T", "llama", "engine", 2048, 24, -8, 1)
    deepseek = sweep.base_config("medium", "T", "deepseek", "engine", 1536, 6, -8, 1)
    for config in (llama, deepseek):    # whole nodes finishing within 10 h at the assumed MFU
        assert config["nodes"] == math.ceil(sweep.config_gpu_hours(config) / (10 * sweep.GPUS_PER_NODE))
    assert (llama["nodes"], deepseek["nodes"]) == (4, 1)
    assert llama["parallel"] == "ddp"
    assert deepseek["parallel"] == "ddp"


def test_bench_has_three_micro_batches_per_release_shape(tmp_path):
    rows = sweep.generate("medium", "1b", "bench", tmp_path)
    identities = [
        tuple(row.get(key) for key in (
            "arch", "width", "depth", "experts", "batch_seqs", "nodes",
            "parallel", "micro_seqs", "act_ckpt", "dense_moe_benchmark",
        ))
        for row in rows
    ]
    assert len(identities) == len(set(identities))
    assert all(row["tokens"] == 60 * row["batch_seqs"] * row["seq"] for row in rows)
    shape = next(row for row in rows if row["planned_stage"] == "P" and row["arch"] == "llama")
    estimate = sweep.base_config("medium", "P", "llama", "engine", shape["width"], shape["depth"], -8, 1)["micro_seqs"]
    assert sorted(
        row["micro_seqs"] for row in rows
        if sweep.shape_key(row) == sweep.shape_key(shape)
    ) == sorted(value for value in (estimate, estimate // 2, estimate // 4) if value >= 1)
    assert all(row["stage"] == "bench" and row["name"] == sweep.run_name(row) for row in rows)
    targets = {(row["arch"], row["width"], row["depth"]) for row in rows if row["planned_stage"] == "T"}
    assert targets == {("llama", 2048, 24), ("deepseek", 1536, 6)}
    (requeue,) = sweep.generate("small", "requeue", "requeue", tmp_path)
    assert requeue["name"] == sweep.run_name(requeue)


def test_target_center_is_architecture_specific():
    """Registered W SP curves at every width (exact parabolas, seed 1): Llama's optima rise with width, DeepSeek's fall."""
    rows = []
    for arch, slope in (("llama", 0.5), ("deepseek", -0.5)):
        for k, width in enumerate(sweep.PROTOCOL["widths"]):
            optimum = sweep.PROTOCOL["centres"][arch]["sp"] + slope * min(k, 2)

            def run(config, optimum=optimum, width=width):
                config = {**config, "name": sweep.run_name(config)}
                return {**config, "config": config, "val_loss": (config["log2_lr"] - optimum) ** 2, "finished": True,
                        "nonembedding_params": width * width}

            curve = [c for c in sweep.phase_configs("small", "W", "grid", [])
                     if (c["arch"], c["arm"], c["width"]) == (arch, "sp", width)]
            rows += [run(c) for c in curve]
            rows += [run({**curve[0], "log2_lr": lr, "seed": seed})    # the seeds phase's follow-ups
                     for lr, seed in sweep.follow_points(rows, "W", arch, "sp", width=width)]
    assert sweep.target_sp_center(rows, "llama", 2**20) > sweep.target_sp_center(rows, "deepseek", 2**20)


def test_extend_edge_and_w_seeds_on_seed_ones_finite_grid(tmp_path):
    grid = sweep.half_grid(sweep.PROTOCOL["centres"]["llama"]["sp"], sweep.PROTOCOL["grid_points"]["W"])
    for i, lr in enumerate(grid):
        d = tmp_path / str(i)
        d.mkdir()
        config = sweep.base_config("small", "W", "llama", "sp", 256, 8, lr, 1)
        (d / "final.json").write_text(
            json.dumps(
                {
                    **config,
                    "config": config,
                    "val_loss": None if i == 4 else lr - grid[0] + 1,    # a diverged seed-1 run ends the block
                    "finished": i != 4,
                    "diverged": 5 if i == 4 else None,
                }
            )
        )
        (d / "config.json").write_text(json.dumps(config))
    extended = sweep.generate("small", "W", "extend", tmp_path)
    assert [x["log2_lr"] for x in extended] == [grid[0] - 1, grid[0] - 0.5]
    with pytest.raises(ValueError, match="seed 1's registered points are not all terminal"):    # extension pending
        sweep.generate("small", "W", "seeds", tmp_path)
    for config in extended:    # worse than the grid's edge: seed 1's best stays there
        (tmp_path / config["name"]).mkdir()
        (tmp_path / config["name"] / "final.json").write_text(json.dumps(
            {**config, "config": config, "val_loss": 5.0, "finished": True}))
        (tmp_path / config["name"] / "config.json").write_text(json.dumps(config))
    seeds = sweep.generate("small", "W", "seeds", tmp_path)    # gate 2.1: the compared seeds on seed 1's finite block
    compared = verdicts.drift_seeds(0)
    block = [grid[0] - 1, grid[0] - 0.5, *grid[:4]]
    assert len(seeds) == len(compared) * 6 and {(x["seed"], x["log2_lr"]) for x in seeds} == {
        (seed, lr) for seed in compared for lr in block
    }
    assert sweep.finite_block([-2.0, -1.5, -1.0, -0.5], [3.0, 1.0, 2.0, 0.5]) == [-2.0, -1.5, -1.0, -0.5]
    assert sweep.finite_block([-2.0, -1.5, -1.0, 0.0], [3.0, 1.0, 2.0, 0.5]) == [0.0]    # a gap ends it too


def test_duration_followups_preserve_each_curve_identity(tmp_path):
    for phase in ("grid", "extend"):    # follow-ups wait for seed 1's grid and its extension
        for config in sweep.generate("small", "D", phase, tmp_path / "runs"):
            optimum = -10.5 + 0.5 * math.log2(config["duration_factor"])
            _write_run(tmp_path, {**config, "val_loss": (config["log2_lr"] - optimum) ** 2, "finished": True})
    followups = sweep.generate("small", "D", "seeds", tmp_path / "runs")
    llama_sp = [row for row in followups if row["arch"] == "llama" and row["arm"] == "sp"]
    assert sorted({row["duration_factor"] for row in llama_sp}) == [0.25, 1.0, 4.0]
    for row in llama_sp:
        assert row["tokens"] == round(row["reference"]["tokens"] * row["duration_factor"])
        center = -10.5 + 0.5 * math.log2(row["duration_factor"])
        assert row["log2_lr"] in {center - 0.5, center, center + 0.5}


@pytest.mark.parametrize("mixers, blocks, sequence", [
    (("attention",), 2 * (768 + 3 * 16 * 44 + 32), 2 * 6 * 8 * 16),
    # gdn: q / k / v 768, their convolutions 3 · 2 heads · 8 · 4 taps, b / a projections 32 each, decay bias 2, gate 256,
    # wo 256; its scan 3 d (8 SCAN_CHUNK + 6 head_dim) per position
    (("gdn", "attention"), (768 + 192 + 32 + 32 + 2 + 256 + 256) + 768 + 2 * (3 * 16 * 44 + 32),
     3 * 16 * (8 * 16 + 6 * 8) + 6 * 8 * 16),
])
def test_flops_per_token_counts_each_matmul_once(mixers, blocks, sequence):
    """d 16, L 2, V 11, T 8, head_dim 8: 6 × (per block: wq 256 + wk, wv 128 each + wo 256 + the FFN + norms 32, or
    the delta mixer's weights; final norm 16; head 11·16, once) + each block's sequence term."""
    with torch.device("meta"):
        model = Llama(16, 2, 11, 8, 8, False, mixers)
    cfg = types.SimpleNamespace(arch="llama", mixers=mixers, depth=2, seq=8, width=16, vocab=11, head_dim=8)
    assert arms.flops_per_token(cfg, model) == 6 * (blocks + 16 + 11 * 16) + sequence


def test_protocols_compute_table_and_the_stage_totals_it_quotes_are_the_generated_ones(capsys):
    protocol = (Path(sweep.__file__).parent / "PROTOCOL.md").read_text(encoding="utf-8")
    sweep.main(["--compute-table"])
    printed = capsys.readouterr().out
    assert printed == f"{sweep.compute_table()}\n" and f"\n{printed}\n" in protocol
    for variant in ("small", "medium"):    # Running on JUPITER, steps 8 and 9
        total, days = sweep.budget(variant)
        assert f"≈ {total:.0f} GPU-h" in protocol and f"≥ {days:.1f} days on 32 GPUs" in protocol


@pytest.mark.parametrize("variant", sorted(sweep.PROTOCOL["variants"]))
@pytest.mark.parametrize("stage", ["W", "L", "D", "P"])
def test_planned_runs_are_the_grid_and_seeds_phases_without_extensions_or_divergences(tmp_path, variant, stage):
    grid = sweep.generate(variant, stage, "grid", tmp_path / "runs")
    write_planted(tmp_path, grid)    # every seed-1 run finite: a W compared seed runs seed 1's whole grid
    for config in sweep.generate(variant, stage, "extend", tmp_path / "runs"):    # followed, not planned: it diverges
        write_run(tmp_path, config, **{**planted_result(config), "val_loss": None, "test_loss": None})
    configs = grid + sweep.generate(variant, stage, "seeds", tmp_path / "runs")
    planned = [pair for arch in sweep.ARCHS for pair in sweep.planned_runs(variant, stage, arch)]
    identity = ("arch", "width", "depth", "tokens")
    assert collections.Counter(tuple(c[key] for key in identity) for c in configs) == {
        tuple(config[key] for key in identity): runs for config, runs in planned
    }
    assert sweep.stage_gpu_hours(variant, stage) == pytest.approx(sum(sweep.config_gpu_hours(c) for c in configs))


@pytest.mark.parametrize("variant", sorted(sweep.PROTOCOL["variants"]))
def test_planned_targets_are_the_registered_seeds_target_set_and_the_ladders_parity_run(tmp_path, variant):
    for arch in sweep.ARCHS:
        (target, runs), *parity = sweep.planned_runs(variant, "T", arch)
        assert (target["width"], target["depth"]) == sweep.PROTOCOL["variants"][variant]["targets"][arch]
        assert runs == sweep.target_runs(len(sweep.PROTOCOL["seeds"]) - 1, variant)
        ladder = any(due.key == "parity" for due in advance.phases(variant, []))
        expected = sweep.generate(variant, "T", "parity", tmp_path) if arch == "llama" and ladder else []
        identity = ("stage", "arch", "width", "depth", "batch_seqs", "tokens")
        assert [(tuple(config[key] for key in identity), runs) for config, runs in parity] == [
            (tuple(config[key] for key in identity), 1) for config in expected
        ]


def test_identity_requires_embedded_fields_and_distinguishes_beta_control():
    config = sweep.base_config("small", "T", "llama", "engine", 1024, 16, -8, 1)
    normal = analyze.ExperimentIdentity.from_row({**config, "config": config})
    held = {**config, "engine_hold_betas": True}
    assert analyze.ExperimentIdentity.from_row({**held, "config": held}) != normal
    missing = dict(config)
    missing.pop("duration_factor")
    with pytest.raises(ValueError, match="duration_factor"):
        analyze.ExperimentIdentity.from_row({**missing, "config": missing})
    with pytest.raises(ValueError, match="disagrees"):
        analyze.ExperimentIdentity.from_row({**config, "transfer_source": "own", "config": config})


def test_analysis_math():
    assert analyze.parabola_fit([-1, 0, 1], [4, 1, 2]) == pytest.approx((0.25, 0.25))    # a = 2, b = -1: the vertex and its offset from the centre point
    assert analyze.parabola_fit([-1, 0, 1, 2], [3, 1, 2, 5]) == pytest.approx((1 / 6, 1 / 6))    # a = 1.5, b = -0.5 around the centre 0
    assert analyze.parabola_fit([0, 1, 2], [2, 1, 1.5]) == pytest.approx((7 / 6, 1 / 6))    # centre 1: the offset is the vertex minus 1
    assert analyze.parabola_fit([-1, 0, 1], [1, 0, 1]) == pytest.approx((0.0, 0.0))
    for ys in ([1, 2, 3], [3, 2, 1], [4, 1, math.inf], [math.inf, 1, 2]):    # an edge minimum or a diverged neighbour
        with pytest.raises(ValueError, match="lacks a finite interior minimum"):
            analyze.parabola_fit([-1, 0, 1], ys)


def test_drift_tolerance_is_derived_from_the_shapes(monkeypatch):
    """τ = h/(2D), D the doublings from the proxy width to MEDIUM's target width, as registered in the sweep."""
    assert analyze.drift_tolerance("llama") == pytest.approx(0.25 / math.log2(2048 / 512))
    assert analyze.drift_tolerance("deepseek") == pytest.approx(0.25 / math.log2(1536 / 512))
    monkeypatch.setitem(sweep.PROTOCOL["proxy"], "llama", (256, 8))
    assert analyze.drift_tolerance("llama") == pytest.approx(0.25 / 3)


NOISE = ((0.01, -0.01, 0.005), (-0.005, 0.01, -0.01), (0.0, 0.005, 0.01), (0.01, 0.0, -0.01), (-0.01, 0.005, 0.0))
SEEDS = range(1, 2 + verdicts.LOOKS[0])    # seeds 1..5: seed 1 and the first look's seeds 2..5


def _p_row(arch, arm, lr, seed, loss):
    """A finished P run of the registered recipe (`sweep.base_config`) at ``lr`` and ``seed``, as `_results` reads it."""
    config = sweep.base_config("small", "P", arch, arm, *sweep.PROTOCOL["proxy"][arch], lr, seed)
    config["name"] = sweep.run_name(config)
    return {**config, "config": config, "val_loss": loss, "finished": True}


def _p(arm="engine", seed_one=range(9), seed_rest=(3, 4, 5), offsets=(-0.01, 0.0, 0.02, -0.02, 0.01), noise=0.0, kappa=0.4, arch="llama"):
    """P rows of one arm: seed 1 at 9 lrs (index ``seed_one``), seeds 2..5 at ``seed_rest`` (loss κ(x − centre)²/2, seed
    offsets ``offsets``, ``noise`` times NOISE per seed at the anchor lrs (index 3..5)), on the registered grid of the arm."""
    centre = sweep.PROTOCOL["centres"][arch][arm]
    return [
        _p_row(arch, arm, centre + 0.5 * (i - 4), seed,
               kappa * (0.5 * (i - 4)) ** 2 / 2 + offsets[seed - 1] + (noise * NOISE[seed - 1][i - 3] if 3 <= i <= 5 else 0))
        for seed in SEEDS for i in (seed_one if seed == 1 else seed_rest)
    ]


def test_tolerance_is_the_lower_confidence_bound_of_the_curvature_at_a_precise_first_look_from_seeds_2_to_5():
    rows = _p(noise=0.2) + _p("sp")
    offsets = (0.0, 0.0, 0.02, -0.02, 0.01)    # seed 1 chose the anchor: out
    ys = [[0.4 * (0.5 * (i - 4)) ** 2 / 2 + offsets[k] + 0.2 * NOISE[k][i - 3] for i in (3, 4, 5)] for k in (1, 2, 3, 4)]
    draws = [(low - 2 * mid + high) / 0.25 for low, mid, high in ys]    # each seed's second difference, one draw of κ
    kappa = sum(draws) / 4
    lcb = kappa - stats.t.isf(verdicts.LOOK_LEVEL, 3) * statistics.stdev(draws) / 2    # df = s - 1, each look at LEVEL / looks
    assert verdicts.PRECISION * kappa <= lcb < kappa    # precise: the first look is the last one walked
    bound, _, _, last, due, _ = analyze.kappa_walk(rows, "llama")
    assert (bound, last, due) == (pytest.approx(lcb), 1, None)
    assert analyze.arch_tolerance(rows, "llama") == pytest.approx(lcb * 0.25 / 8)
    assert analyze.arch_seed_count(rows, "llama") >= 2


def test_seed_ones_values_at_the_anchor_do_not_enter_the_curvature_bound():
    base = analyze.arch_tolerance(_p(noise=0.2), "llama")
    moved = [{**row, "val_loss": row["val_loss"] - 5.0} if row["seed"] == 1 and row["log2_lr"] == sweep.PROTOCOL["centres"]["llama"]["engine"] else row
             for row in _p(noise=0.2)]    # seed 1 at the anchor (index 4) drops: its argmin stays
    assert analyze.arch_tolerance(moved, "llama") == pytest.approx(base)


def test_a_per_seed_shift_does_not_widen_the_curvature_bound():
    shifted, unshifted = _p(offsets=(-0.3, 0.0, 0.3, -0.2, 0.2), noise=0.2), _p(offsets=(0.0,) * 5, noise=0.2)
    assert analyze.arch_tolerance(shifted, "llama") == pytest.approx(analyze.arch_tolerance(unshifted, "llama"))    # κ̂'s seed shift cancels


def _looks(last, noise, kappa=0.4, arch="llama"):
    """P rows with the Engine arm's seeds 2..``last`` at the anchor (index 3..5) on the parabola of ``_p`` plus ``noise`` times
    a fixed pseudo-random draw per run (``noise`` may be a function of the seed); seed 1 is exact and the SP arm keeps its three seeds."""
    centre = sweep.PROTOCOL["centres"][arch]["engine"]
    engine = [row for row in _p(kappa=kappa, arch=arch) if row["seed"] == 1]
    engine += [
        _p_row(arch, "engine", centre + 0.5 * (i - 4), seed, kappa * (0.5 * (i - 4)) ** 2 / 2
               + (noise(seed) if callable(noise) else noise) * random.Random(f"{seed} {i}").gauss(0, 1))
        for seed in range(2, last + 1) for i in (3, 4, 5)
    ]
    return engine + _p("sp", arch=arch)


def _table(rows, look, arch="llama"):
    """The Engine rows of seeds 2..1+LOOKS[look - 1] at the anchor (1-based ``look``), built by hand."""
    centre = sweep.PROTOCOL["centres"][arch]["engine"]
    loss = {(row["seed"], row["log2_lr"]): row["val_loss"] for row in rows if row["arm"] == "engine"}
    return [[loss[seed, centre + 0.5 * (i - 4)] for i in (3, 4, 5)] for seed in verdicts.look_seeds(look)]


def _bound(rows, look, arch="llama"):
    """κ's lower bound at ``look`` (1-based)."""
    return verdicts.curvature_bound(_table(rows, look, arch), verdicts.LOOK_LEVEL)    # (estimate, bound)


LAST = 1 + verdicts.LOOKS[-1]
LAST_LOOK = {0.0: 1, 0.005: 2, 0.01: 2, 0.02: 4, 0.05: 5, 0.12: 5, 0.3: 5, 1.0: 5}    # P's noise (none to far above what κ = 0.4 resolves) -> last look walked


def test_the_sequential_design_stops_at_the_first_precise_look_and_fixes_delta_at_the_largest_bound():
    for noise, last in LAST_LOOK.items():
        rows = _looks(LAST, noise)
        walk = [_bound(rows, look) for look in range(1, len(verdicts.LOOKS) + 1)]
        precise = [look for look, (estimate, bound) in enumerate(walk, 1) if bound > 0 and bound >= verdicts.PRECISION * estimate]
        assert last == (precise[0] if precise else len(verdicts.LOOKS)), noise    # no look before it is precise
        positive = [bound for _, bound in walk[:last] if bound > 0]
        bound, _, _, walked, due, _ = analyze.kappa_walk(rows, "llama")
        assert (walked, due) == (last, None), noise
        assert bound == (pytest.approx(max(positive)) if positive else None), noise
        if positive:
            assert analyze.arch_tolerance(rows, "llama") == pytest.approx(verdicts.tolerance(max(positive)))
    looks = [_bound(_looks(LAST, 0.01), look) for look in (1, 2)]    # a positive, imprecise bound (look 1) does not stop
    assert 0 < looks[0][1] < verdicts.PRECISION * looks[0][0] and looks[1][1] >= verdicts.PRECISION * looks[1][0]
    assert analyze.kappa_walk(_looks(LAST, 0.12), "llama").bound == pytest.approx(_bound(_looks(LAST, 0.12), 5)[1])    # the last look
    assert analyze.kappa_walk(_looks(LAST, 0.3), "llama").bound is None    # undetermined: no positive bound in any look


def test_the_design_reads_one_walk_and_takes_kappa_and_sigma_from_the_look_that_gave_delta():
    for noise in (0.0, 0.01, 0.02, 0.05, 0.12):
        rows = _looks(LAST, noise)
        walk = [_bound(rows, look) for look in range(1, len(verdicts.LOOKS) + 1)]
        walked = analyze.kappa_walk(rows, "llama")
        chosen = max(range(walked.last), key=lambda i: walk[i][1])    # the look whose bound is the largest walked
        estimate, bound = walk[chosen]
        assert walked.look == chosen + 1
        design = analyze.arch_design(rows, "llama")
        assert design["kappa"] == pytest.approx(estimate) and design["delta"] == pytest.approx(verdicts.tolerance(bound))
        assert design["sigma"] == pytest.approx(verdicts.run_noise(_table(rows, chosen + 1)))
        assert design["r"] == pytest.approx(design["sigma"] / (estimate * verdicts.STEP**2))
        assert design["seeds"] == analyze.arch_seed_count(rows, "llama")


def test_sigma_comes_from_the_look_of_the_largest_bound_when_it_is_not_the_last_walked():
    rows = _looks(LAST, lambda seed: 0.005 if seed <= 5 else 0.1)    # look 1 is tight, the later seeds are noisy
    walked = analyze.kappa_walk(rows, "llama")
    assert (walked.look, walked.last) == (1, len(verdicts.LOOKS))
    design = analyze.arch_design(rows, "llama")
    assert design["sigma"] == pytest.approx(verdicts.run_noise(_table(rows, 1)))
    assert design["sigma"] != pytest.approx(verdicts.run_noise(_table(rows, walked.last)))
    assert design["kappa"] == pytest.approx(walked.kappa)


def test_a_look_uses_the_seeds_2_to_1_plus_its_count_and_none_of_the_later_ones():
    rows = _looks(LAST, 0.02)
    last = analyze.kappa_walk(rows, "llama").last
    assert 0 < last < len(verdicts.LOOKS)
    base = analyze.arch_tolerance(rows, "llama")
    centre = sweep.PROTOCOL["centres"]["llama"]["engine"]    # one lr only: a shift common to a seed's lrs cancels
    shift = lambda keep: [{**row, "val_loss": row["val_loss"] - 0.01} if row["arm"] == "engine" and row["log2_lr"] == centre and keep(row["seed"])
                          else row for row in rows]
    assert analyze.arch_tolerance(shift(lambda seed: seed > 1 + verdicts.LOOKS[last - 1]), "llama") == pytest.approx(base)    # later seeds
    assert analyze.arch_tolerance(shift(lambda seed: seed == 2), "llama") != pytest.approx(base)    # a seed of the look
    assert analyze.arch_tolerance(shift(lambda seed: seed == 1), "llama") == pytest.approx(base)    # seed 1 chose the anchor


def test_the_next_look_is_pending_while_its_runs_are_absent_and_undetermined_after_the_last():
    for look in range(1, len(verdicts.LOOKS) + 1):    # noise 0.05: every look before the last is negative or positive but imprecise
        rows = _looks(1 + (verdicts.LOOKS[look - 2] if look > 1 else len(sweep.PROTOCOL["seeds"]) - 1), 0.05)    # earlier looks in, this one's seeds absent
        assert analyze.kappa_walk(rows, "llama").due == look
        lrs = analyze.anchor(rows, "llama", "engine")[0]
        with pytest.raises(analyze.Pending) as error:
            analyze.arch_tolerance(rows, "llama")
        assert error.value.missing == [(lr, seed) for seed in sweep.kappa_seeds(look) for lr in lrs]
        assert f"(look {look} of {len(verdicts.LOOKS)})" in str(error.value)
        with pytest.raises(analyze.Pending):
            analyze.arch_seed_count(rows, "llama")
    rows = _looks(LAST, 1.0)    # noise far above what κ resolves, every look in
    assert analyze.kappa_walk(rows, "llama") == (None, None, 0, len(verdicts.LOOKS), None, None)
    with pytest.raises(ValueError, match="llama has no tolerance: .*after the last look") as error:
        analyze.arch_tolerance(rows, "llama")
    assert not isinstance(error.value, analyze.Pending)


def test_the_design_separates_the_across_seed_spread_from_the_shift_free_run_noise():
    """σ̂_d comes from the arms' across-seed sd (the Engine's pooled over seeds 1..1+s of the last look walked, SP's over its
    seeds 1..3 at the three lrs); r̂'s σ̂ is the Engine's two-way residual sd over seeds 2..1+s (a seed's shift cancels)."""
    noisy = _looks(LAST, 0.02)
    last = analyze.kappa_walk(noisy, "llama").last
    seeds = range(1, 2 + verdicts.LOOKS[last - 1])
    assert last < len(verdicts.LOOKS)
    lrs = analyze.anchor(noisy, "llama", "engine")[0]
    loss = {(row["arm"], row["seed"], row["log2_lr"]): row["val_loss"] for row in noisy}

    def across(arm, seeds):
        anchor = analyze.anchor(noisy, "llama", arm)[0]
        return math.sqrt(sum(statistics.variance([loss[arm, seed, lr] for seed in seeds]) for lr in anchor) / 3)

    design = analyze.arch_design(noisy, "llama")
    assert design["spread"] == pytest.approx(math.sqrt(2) * max(across("engine", seeds), across("sp", (1, 2, 3))))
    table = np.array([[loss["engine", seed, lr] for lr in lrs] for seed in seeds[1:]])
    residual = table - table.mean(1, keepdims=True) - table.mean(0, keepdims=True) + table.mean()
    assert design["sigma"] == pytest.approx(math.sqrt((residual**2).sum() / ((len(table) - 1) * 2)))
    shifted = [{**row, "val_loss": row["val_loss"] + 3 * row["seed"]} if row["arm"] == "engine" else row for row in noisy]
    assert analyze.arch_design(shifted, "llama")["sigma"] == pytest.approx(design["sigma"])    # a per-seed shift is no run noise


def test_p_runs_not_in_yet_are_pending_and_p_data_that_cannot_decide_are_not():
    for rows in (
        [],    # no P runs
        _p(seed_one=range(8)) + _p("sp"),    # a seed-1 grid point missing
        _p(seed_one=(0, 1, 2, 3, 4, 5, 6, 7, 8), seed_rest=(3, 4)) + _p("sp"),    # seed 2 and 3 missing at the best + 1
    ):
        with pytest.raises(analyze.Pending):
            analyze.arch_seed_count(rows, "llama")
    edge = [{**row, "val_loss": row["log2_lr"]} for row in _p()]    # best at the grid's edge, its extension not run
    with pytest.raises(analyze.Pending, match="extension"):
        analyze.arch_tolerance(edge, "llama")
    centre = sweep.PROTOCOL["centres"]["llama"]["engine"]
    extension = lambda lrs: [_p_row("llama", "engine", lr, 1, lr) for lr in lrs]    # the extension's seed-1 runs
    lrs = sweep.extension_lrs("P", "llama", "engine", [row for row in edge if row["seed"] == 1])
    assert lrs == [centre - 3, centre - 2.5]
    with pytest.raises(analyze.Pending, match="extension"):    # half the extension has run
        analyze.arch_tolerance(edge + extension(lrs[:1]), "llama")
    with pytest.raises(ValueError, match="grid edge") as error:    # extended, still an edge
        analyze.arch_tolerance(edge + extension(lrs), "llama")
    assert not isinstance(error.value, analyze.Pending)
    twice = _p() + [{**_p()[0], "name": "again"}]
    with pytest.raises(ValueError, match="two runs at log2 lr .*, seed 1: again") as error:
        analyze.arch_tolerance(twice, "llama")
    assert not isinstance(error.value, analyze.Pending)
    diverged = [{**row, "val_loss": None} if row["seed"] == 2 and row["log2_lr"] == -8 else row for row in _p()]
    with pytest.raises(ValueError, match="diverged seed") as error:
        analyze.arch_tolerance(diverged, "llama")
    assert not isinstance(error.value, analyze.Pending)


def test_one_run_per_seed():
    rows = [{"name": f"r{i}", "seed": seed, "val_loss": 1.0} for i, seed in enumerate((1, 2, 2))]
    with pytest.raises(ValueError, match="seed 2 has two runs: r2"):
        analyze.seed_losses(rows)
    assert analyze.seed_losses(rows[:2]) == {1: 1.0, 2: 1.0}


def test_paired_report_lists_the_dropped_reference_diverged_seeds():
    engine, control = {1: 1.0, 2: 1.0, 3: 1.0}, {1: 1.0, 2: math.inf, 3: 1.0}
    report = analyze.paired_report(engine, control, 0.5)
    assert "reference diverged at seeds [2]" in report and "gap +0, " in report and "not worse by Δ: yes" in report
    assert "matches: no" in report
    assert "a diverged seed" in analyze.paired_report(control, engine, 0.5)
    assert "reference diverged" not in analyze.paired_report(control, engine, 0.5)


def test_gpt2_zero_checkpoint_loss():
    vocab, dim, seq = 7, 4, 3
    state = {
        "wte.weight": torch.zeros(vocab, dim),
        "wpe.weight": torch.zeros(seq, dim),
        "ln_f.weight": torch.ones(dim),
        "ln_f.bias": torch.zeros(dim),
    }
    inputs = torch.zeros((2, seq), dtype=torch.long)
    targets = torch.arange(6).reshape(2, seq) % vocab
    assert gpt2_reference.loss(state, inputs, targets, n_head=2) == pytest.approx(
        math.log(vocab)
    )


def test_gpt2_reference_uses_the_last_gpt2_token():
    vocab = 50257
    weight = torch.zeros(vocab, 2, dtype=torch.float64)
    weight[-1] = torch.tensor([1.0, -1.0])
    state = {
        "wte.weight": weight,
        "wpe.weight": torch.zeros(2, 2, dtype=torch.float64),
        "ln_f.weight": torch.ones(2, dtype=torch.float64),
        "ln_f.bias": torch.zeros(2, dtype=torch.float64),
    }
    inputs = torch.tensor([[vocab - 1, vocab - 1]])
    targets = torch.tensor([[vocab - 1, 0]])
    last_logit = 2 / math.sqrt(1 + 1e-5)
    expected = math.log(vocab - 1 + math.exp(last_logit)) - last_logit / 2
    assert gpt2_reference.loss(state, inputs, targets) == pytest.approx(expected)


def _write_run(root, row, events=()):
    """``row`` as a run directory; its embedded config holds the row's config fields (as train.py's), identity defaulted."""
    config = {
        "stage": row.get("stage", "smoke"),
        "arch": row.get("arch", "llama"),
        "arm": row.get("arm", "engine"),
        "width": row.get("width", 64),
        "depth": row.get("depth", 2),
        "experts": row.get("experts", 0),
        "tokens": row.get("tokens", 1),
        "batch_seqs": row.get("batch_seqs", 1),
        "role_lr": row.get("role_lr", {}),
        "engine_hold_betas": row.get("engine_hold_betas", False),
        "transfer_source": row.get("transfer_source", ""),
        "duration_factor": row.get("duration_factor", 1.0),
        "reference": row.get("reference", {"batch_seqs": row.get("batch_seqs", 1), "tokens": row.get("tokens", 1)}),
        **{key: value for key, value in row.items() if key in CONFIG_FIELDS},
    }
    row = {**row, "config": config}
    path = root / "runs" / row["name"]
    path.mkdir(parents=True, exist_ok=True)
    (path / "final.json").write_text(json.dumps(row))
    (path / "config.json").write_text(json.dumps(config))
    (path / "log.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events)
    )


def _gate_status(stage, root, number):
    """The gate's status as `collect` reports it (it plots before gating)."""
    summary = (collect.collect(stage, root) / "summary.md").read_text()
    line = next(line for line in summary.splitlines() if line.startswith(f"| {number} "))
    return line.split("**")[1]


def _regret_status(root):
    """Gate 2.1's regret components (both architectures; FAIL, then MISSING, then PASS): the gate itself is MISSING
    while its step input is pending."""
    return regret_part(gates.verdicts_of("small", collect_runs(root), root)["2.1"])


def collect_runs(root):
    """The runs `collect --stage 2` reads (the small variant's and the parity run)."""
    return [row for row in analyze.load_runs(root) if row["stage"] == "parity" or sweep.in_variant("small", row)]


def regret_part(verdict, arch=None):
    """The status of a 2.1 verdict's regret components (``arch``'s, or both): FAIL, then MISSING, then PASS."""
    statuses = {item.status for item in verdict.components
                if item.name.endswith("engine regret") and (arch is None or item.name.startswith(arch))}
    return next(status for status in ("FAIL", "MISSING", "PASS") if status in statuses)


def _gate_line(root):
    """Gate 1a.1's line of `collect`'s summary."""
    return next(line for line in (collect.collect("1a", root) / "summary.md").read_text().splitlines()
                if line.startswith("| 1a.1 "))


def _coord_result(arch="llama", arms=("sp", "mup", "engine")):
    """A coord JSON as coord.main writes it at ``arch``'s registered widths and looks: every arm's forward and delta rows
    of the stream and the logits."""
    widths = list(coord.WIDTHS[arch])
    rows = [{"arm": arm, "quantity": quantity, "tensor": tensor, "predicted": 0.0, "measured": 0.01,
             "rms": {str(width): 1.0 for width in widths}, "undetermined": None, "passed": True}
            for arm in arms for quantity in ("forward", "delta") for tensor in ("blocks.stream", "out.weight")]
    return {"arch": arch, "widths": widths, "steps": 10, "criteria": rows, "issues": {},
            "gated": {arm: ["blocks.stream", "out.weight"] for arm in ("sp", "mup", "engine")},
            "conformance_failures": [], "conformance_underpowered": [], "kind": "gate", "device": "cuda",
            "schedule": coord.look_schedule(*coord.LOOKS[arch]), "verdict": "PASS", "passed": True, "seeds": [1, 2],
            "looks": [{"verdict": "PASS"}], "skip_conformance": False, "first_seed": 1,
            "commit": "0" * 40, "edits": NO_EDITS, "arms_stated": {arm: [] for arm in ("sp", "mup", "engine")}}


FAILED = {"verdict": "FAIL", "passed": False, "looks": [{"verdict": "continue"}, {"verdict": "FAIL"}]}


def _write_coord(root, arch, result):
    """``arch``'s coord JSON."""
    (root / "coord").mkdir(exist_ok=True)
    (root / "coord" / f"{arch}.json").write_text(json.dumps(result))


def test_gate_1a1_pass_fail_and_missing(tmp_path):
    assert _gate_status("1a", tmp_path, "1a.1") == "MISSING"
    for arch in coord.ARCHS:
        _write_coord(tmp_path, arch, _coord_result(arch))
    assert _gate_status("1a", tmp_path, "1a.1") == "PASS"
    _write_coord(tmp_path, "llama", {**_coord_result(), **FAILED})
    assert _gate_status("1a", tmp_path, "1a.1") == "FAIL"


def test_gate_1a1_passes_on_the_premise_an_arm_states(tmp_path):
    """An arm whose reach read hops sampled (`coord.arm_stated`: `crossover.CYCLE_PERSISTS`) passes only on that
    premise: the gate row's criterion names it beside its PASS, per model and arm."""
    premise = crossover.CYCLE_PERSISTS.name
    _write_coord(tmp_path, "llama", _coord_result())
    _write_coord(tmp_path, "deepseek", {**_coord_result("deepseek"),
                                        "arms_stated": {"sp": [], "mup": [], "engine": [premise]}})
    line = _gate_line(tmp_path)
    assert line.endswith(f"; deepseek engine stated: {premise} | **PASS** |") and "mup stated" not in line


@pytest.mark.parametrize("stated, reason", [
    (None, "arms_stated is None, not a map from each arm to its list of names"),
    ({"sp": [], "engine": []}, "arms_stated has no list for arm 'mup'")],
    ids=["legacy", "an arm missing"])
def test_gate_1a1_fails_a_result_not_stating_every_gated_arm(tmp_path, stated, reason):
    """A result without what its arms state (a legacy one) or missing a gated arm's list (`coord.result_invalid`) is a
    failed coordinate result, named in the criterion; the other model's is still read."""
    _write_coord(tmp_path, "llama", {**_coord_result(), "arms_stated": {"sp": [], "mup": [], "engine": ["premise"]}})
    result = _coord_result("deepseek")
    if stated is None:
        del result["arms_stated"]
    else:
        result["arms_stated"] = stated
    _write_coord(tmp_path, "deepseek", result)
    line = _gate_line(tmp_path)
    assert line.endswith(f"; deepseek: its result is not complete ({reason}); llama engine stated: premise | **FAIL** |"
                         ), line


GATED_INVALID = [
    (None, "gated is None, not a map from each arm to its list of names"),
    (3, "gated is 3, not a map from each arm to its list of names"),
    ({"sp": 3, "mup": ["out.weight"], "engine": ["out.weight"]}, "gated['sp'] is 3, not a list of names"),
    ({"sp": ["t"], "mup": ["t"], "engine": [["out.weight"]]},
     "gated['engine'] is [['out.weight']], not a list of names"),
    ({"sp": ["t"], "mup": ["t"]}, "gated has no list for arm 'engine'")]


@pytest.mark.parametrize("gated, reason", GATED_INVALID)
def test_gate_1a1_fails_a_result_whose_gated_tensors_are_no_map(tmp_path, gated, reason):
    """Every arm stated and every row passing: a ``gated`` that does not map every arm to its tensors' names is a
    failed coordinate result naming the field (a9a0bb4: `collect.coord_passed` raised on it)."""
    _write_coord(tmp_path, "llama", _coord_result())
    invalid = {**_coord_result("deepseek"), "gated": gated}
    _write_coord(tmp_path, "deepseek", invalid)
    reasons = coord.result_invalid(invalid)
    assert reasons == [reason]
    assert f"; deepseek: its result is not complete ({'; '.join(reasons)})" in _gate_line(tmp_path)
    assert _gate_status("1a", tmp_path, "1a.1") == "FAIL"


STATED_INVALID = [
    ({"sp": [], "mup": [], "engine": [], "extra": 7},
     ["arms_stated states for 'extra', which is not a gated arm", "arms_stated['extra'] is 7, not a list of names"]),
    ({"sp": [], "mup": [], "engine": [], "extra": []}, ["arms_stated states for 'extra', which is not a gated arm"]),
    ({"sp": [], "mup": [3], "engine": []}, ["arms_stated['mup'] is [3], not a list of names"])]


@pytest.mark.parametrize("stated, reasons", STATED_INVALID)
def test_gate_1a1_fails_a_result_with_an_arms_stated_entry_no_formatter_reads(tmp_path, stated, reasons):
    """Valid but for `arms_stated` entries (the formatters read every one): a failed coordinate result naming them,
    not a TypeError, and the replay refuses the same file."""
    _write_coord(tmp_path, "llama", _coord_result())
    invalid = {**_coord_result("deepseek"), "arms_stated": stated}
    _write_coord(tmp_path, "deepseek", invalid)
    assert f"; deepseek: its result is not complete ({'; '.join(reasons)})" in _gate_line(tmp_path)
    assert _gate_status("1a", tmp_path, "1a.1") == "FAIL"
    with pytest.raises(SystemExit) as exit_info:
        release_coord._replay(tmp_path / "coord.json", invalid)
    assert exit_info.value.code == 2
    assert coord.result_invalid(invalid) == reasons


def test_coord_refuses_an_existing_output_not_stating_every_gated_arm(tmp_path):
    """An existing output is replayed only once it states every gated arm (`coord.result_invalid`): a legacy one is
    refused, not taken as complete."""
    result = _coord_result()
    del result["arms_stated"]
    with pytest.raises(SystemExit) as exit_info:
        release_coord._replay(tmp_path / "coord.json", result)
    assert exit_info.value.code == 2
    stated = {**result, "arms_stated": {arm: [] for arm in coord.ARMS}}
    assert release_coord._replay(tmp_path / "coord.json", stated) == 0


EMPTY_ARM = {"sp": ["blocks.stream"], "mup": ["blocks.stream"], "engine": []}
SELECTED = {"kind": "selector", "verdict": None, "passed": None, "first_seed": coord.SELECTOR_FIRST_SEED,
            "schedule": [len(coord.selector_seeds(len(coord.WIDTHS["llama"])))]}
UNCHECKED = {"kind": "check", "passed": None, "skip_conformance": True, "conformance_failures": None, "device": "cpu"}


@pytest.mark.parametrize("genuine, code", [({**FAILED, "gated": EMPTY_ARM}, 1), (FAILED, 1), (SELECTED, 0),
                                           (UNCHECKED, 1), ({}, 0)])
def test_coord_replays_what_main_writes_with_its_own_exit_code(tmp_path, genuine, code):
    """Results as `main` writes them (a FAIL, one with an arm gating nothing, `decide`; a selector's; a check without
    module conformance; a PASS) are valid, and the same run asked again replays each one's exit code."""
    result = {**_coord_result(), **genuine}
    assert coord.result_invalid(result) == []
    assert release_coord._replay(tmp_path / "coord.json", result) == code


def test_gate_1a1_fails_a_fail_with_an_empty_gated_arm(tmp_path):
    result = {**_coord_result(), **FAILED, "gated": EMPTY_ARM}
    _write_coord(tmp_path, "llama", result)
    _write_coord(tmp_path, "deepseek", _coord_result("deepseek"))
    assert _gate_status("1a", tmp_path, "1a.1") == "FAIL"


EMPTY = "gated['engine'] is empty in a PASS"
LOOKS = "its looks' verdicts are {}, not continue until a last PASS or FAIL"
NO_REPLAY = {
    "a PASS gating nothing for an arm": ({}, {"gated": EMPTY_ARM}, [EMPTY]),
    "a gate FAIL without its verdict": ({**FAILED, "gated": EMPTY_ARM}, {"verdict": None},
                                        ["verdict is None, not 'FAIL' (a gate's last look's, or none)"]),
    "a selector's PASS look gating nothing for an arm": (SELECTED, {"gated": EMPTY_ARM}, [EMPTY]),
    "a gate FAIL passed": (FAILED, {"passed": True},
                           ["passed is True, which is not what a gate whose verdict is 'FAIL' records"]),
    "a gate FAIL called a selector": (
        FAILED, {"kind": "selector"}, ["verdict is 'FAIL', not None (a selector's last look's, or none)",
                                       "passed is False, which is not what a selector whose verdict is None records"]),
    "an undecided last look": (FAILED, {"looks": [{"verdict": "continue"}]}, [LOOKS.format(["continue"])]),
    "no looks": ({}, {"looks": None}, [LOOKS.format([])]),
    "an earlier look's verdict no word": ({}, {"looks": [{"verdict": ["PASS"]}, {"verdict": "PASS"}]},
                                          [LOOKS.format([["PASS"], "PASS"])]),
    "an unchecked PASS said to be checked": (
        UNCHECKED, {"skip_conformance": False},
        ["skip_conformance is False in a check whose module conformance did not run"]),
    "a gate without module conformance": ({}, {"skip_conformance": True, "conformance_failures": None},
                                          ["skip_conformance is True in a gate whose module conformance did not run"]),
    "no kind": ({}, {"kind": None}, ["kind is None, not one of ('selector', 'diagnostic', 'gate', 'check')"])}


@pytest.mark.parametrize("genuine, change, reasons", NO_REPLAY.values(), ids=NO_REPLAY)
def test_coord_refuses_an_existing_output_main_could_not_have_written(tmp_path, capsys, genuine, change, reasons):
    """One field changed in a result `main` writes, so that its verdict, its looks, its ``passed``, its kind or its
    module conformance no longer agree, or a PASS (a look's included) has an arm gating no tensor: replay refuses it
    with the reasons, and collection fails a gate's file with them (3a7791f, 8379513: replay exited 0 on a PASS with
    an empty arm, on a FAIL without its verdict and on a selector's PASS look with an empty arm)."""
    wrote = {**_coord_result(), **genuine}
    result = {**wrote, **change}
    with pytest.raises(SystemExit) as exit_info:
        release_coord._replay(tmp_path / "coord.json", result, wrote)
    assert exit_info.value.code == 2 and "; ".join(reasons) in capsys.readouterr().err
    assert coord.result_invalid(result) == reasons
    if result["kind"] == "gate":
        _write_coord(tmp_path, "llama", result)
        _write_coord(tmp_path, "deepseek", _coord_result("deepseek"))
        assert "; ".join(reasons) in _gate_line(tmp_path) and _gate_status("1a", tmp_path, "1a.1") == "FAIL"


@pytest.mark.parametrize("gated, reason", GATED_INVALID)
def test_coord_refuses_an_existing_output_with_malformed_gated(tmp_path, capsys, gated, reason):
    """A passing output with every `arms_stated` entry intact but a malformed ``gated`` is refused, with the reason
    collection gives for the same file, not replayed."""
    result = {**_coord_result(), "gated": gated}
    with pytest.raises(SystemExit) as exit_info:
        release_coord._replay(tmp_path / "coord.json", result)
    assert exit_info.value.code == 2
    assert reason in capsys.readouterr().err
    _write_coord(tmp_path, "llama", result)
    _write_coord(tmp_path, "deepseek", _coord_result("deepseek"))
    assert reason in _gate_line(tmp_path)


def test_coord_refuses_a_selectors_result_at_the_gates_output(tmp_path, capsys):
    """A selector's result whose last look is FAIL, its ``--out`` then reused for the registered gate: refused as
    another run's (721ee7a: replayed with the selector's exit code 0, as a gate that passed)."""
    selected = {**_coord_result(), **SELECTED, "looks": FAILED["looks"]}
    out = tmp_path / "coord.json"
    assert coord.result_invalid(selected) == [] and release_coord._replay(out, selected) == 0
    with pytest.raises(SystemExit) as exit_info:
        release_coord._replay(out, selected, _coord_result())
    assert exit_info.value.code == 2
    assert "'kind': 'selector'}, not this run's {'first_seed': 1, " in capsys.readouterr().err


CHECK = {"kind": "check", "passed": None, "steps": 1}    # of the registered widths, on a GPU: a check by its steps alone
ANOTHER_RUN = {"model": {"arch": "deepseek"}, "widths": {"widths": [128, 256]}, "steps": {"steps": 2},
               "device": {"device": "cpu"}, "module conformance": {"skip_conformance": True},
               "commit": {"commit": "1" * 40}, "edits": {"edits": "a diff"}}


@pytest.mark.parametrize("asked", ANOTHER_RUN.values(), ids=ANOTHER_RUN)
def test_coord_refuses_an_existing_output_of_another_run(tmp_path, capsys, asked):
    """A complete result is replayed for the run that wrote it alone: asked for a run differing in one field of its
    request, `main` refuses, naming both sides."""
    result, out = {**_coord_result(), **CHECK}, tmp_path / "coord.json"
    assert release_coord._replay(out, result) == 0
    with pytest.raises(SystemExit) as exit_info:
        release_coord._replay(out, result, {**result, **asked})
    refusal = f"is the result of a run with { {field: result[field] for field in asked} }, not this run's {asked}:"
    assert exit_info.value.code == 2 and refusal in capsys.readouterr().err


def test_coord_refuses_an_existing_output_at_another_registered_schedule(tmp_path, capsys):
    """A gate's result under looks no longer the registered ones is not this gate's."""
    result, out = _coord_result(), tmp_path / "coord.json"
    assert release_coord._replay(out, result) == 0
    with pytest.raises(SystemExit) as exit_info:
        release_coord._replay(out, result, LOOKS={"llama": (2, 2)})
    refusal = f"is the result of a run with {{'schedule': {result['schedule']}}}, not this run's {{'schedule': [2]}}:"
    assert exit_info.value.code == 2 and refusal in capsys.readouterr().err


def test_coord_refuses_an_existing_output_where_git_cannot_tell_the_code(tmp_path, capsys):
    """As a checkpoint (`coord.load_checkpoint`): a result naming no commit is not replayed for code git cannot name."""
    with pytest.raises(SystemExit) as exit_info:
        release_coord._replay(tmp_path / "coord.json", {**_coord_result(), "commit": None})
    assert exit_info.value.code == 2 and "git cannot tell this run's code" in capsys.readouterr().err


@pytest.mark.parametrize("schedule", [None, [8, 12, 16], [8, 12, 16, 23, 32, 46, 64, 91, 128, 182, 256, 363]])
def test_gate_1a1_fails_a_gate_result_not_run_at_its_registered_looks(tmp_path, schedule):
    """Every row passes: only a schedule other than the registered one (`coord.LOOKS`) fails it, and says so."""
    _write_coord(tmp_path, "deepseek", _coord_result("deepseek"))
    result = {**_coord_result(), "schedule": schedule}
    _write_coord(tmp_path, "llama", result)
    assert result["passed"] is True and all(row["passed"] for row in result["criteria"])
    assert _gate_status("1a", tmp_path, "1a.1") == "FAIL"
    assert f"llama: run at looks {schedule}, not its registered" in _gate_line(tmp_path)


@pytest.mark.parametrize("changes", [{"edits": "1" * 64}, {"edits": None}, {"commit": None}, {"edits": "absent"}])
def test_gate_1a1_fails_a_gate_result_run_from_uncommitted_code(tmp_path, changes):
    """Every row passes: a result whose code git could not tell, or that ran with uncommitted edits, fails."""
    _write_coord(tmp_path, "deepseek", _coord_result("deepseek"))
    result = {**_coord_result(), **changes}
    if changes.get("edits") == "absent":
        del result["edits"]
    _write_coord(tmp_path, "llama", result)
    assert _gate_status("1a", tmp_path, "1a.1") == "FAIL"
    assert "llama: run from commit" in _gate_line(tmp_path) and "not a committed checkout" in _gate_line(tmp_path)


def test_protocol_registers_each_models_looks_or_names_them_pending():
    """PROTOCOL's gate 1a.1 table cell and its "Looks" bullet state, per model, `coord.LOOKS` ("Llama n₀ = A, cap =
    B") or, for a model in `coord.LOOKS_PENDING`, that its looks are pending: the code and the registration move
    together, and no stand-in is written as registered."""
    protocol = (Path(sweep.__file__).parent / "PROTOCOL.md").read_text(encoding="utf-8")
    cell = next(line for line in protocol.splitlines() if line.startswith("| 1a.1 coordinates |"))
    assert set(coord.LOOKS_PENDING) <= set(coord.LOOKS) == set(coord.ARCHS)
    names = {"llama": "Llama", "deepseek": "DeepSeek"}
    stated = "; ".join(f"{names[arch]} pending" if arch in coord.LOOKS_PENDING else f"{names[arch]} n₀ = {n0}, cap = {cap}"
                       for arch, (n0, cap) in coord.LOOKS.items())
    assert f"looks {stated}" in cell
    assert f"Registered: {stated}" in " ".join(protocol.split())


def test_gate_1a1_fails_a_gate_result_at_other_than_its_registered_widths(tmp_path):
    """Llama's registered widths reach 4096 (change log 2026-11-09): a gate at DeepSeek's 128-2048 fails."""
    _write_coord(tmp_path, "deepseek", _coord_result("deepseek"))
    other = list(coord.WIDTHS["deepseek"])
    _write_coord(tmp_path, "llama", {**_coord_result(), "widths": other})
    assert _gate_status("1a", tmp_path, "1a.1") == "FAIL"
    assert f"llama: run at widths {other}, not its registered {list(coord.WIDTHS['llama'])}" in _gate_line(tmp_path)


def test_gate_1a1_misses_a_model_without_its_result(tmp_path):
    _write_coord(tmp_path, "deepseek", _coord_result("deepseek"))
    assert _gate_status("1a", tmp_path, "1a.1") == "MISSING"


def test_gate_1a1_names_each_undetermined_row_with_its_cause(tmp_path):
    _write_coord(tmp_path, "deepseek", _coord_result("deepseek"))
    result = _coord_result()
    result["criteria"][0].update(passed=False, undetermined="a cause")
    _write_coord(tmp_path, "llama", {**result, **FAILED})
    row = result["criteria"][0]
    assert f"llama {row['arm']} {row['quantity']} {row['tensor']} (a cause)" in _gate_line(tmp_path)


def test_gate_1a1_fails_a_cpu_check_that_passed(tmp_path):
    """A check (--gate at other widths or steps, or not on a GPU) has no verdict: passed is None."""
    _write_coord(tmp_path, "deepseek", _coord_result("deepseek"))
    _write_coord(tmp_path, "llama", {**_coord_result(), "kind": "check", "verdict": "PASS", "passed": None})
    assert _gate_status("1a", tmp_path, "1a.1") == "FAIL"


@pytest.mark.parametrize("changes", [{"device": "cpu"}, {"device": None}, {"kind": "diagnostic"}])
def test_gate_1a1_fails_a_result_not_the_gate_on_a_gpu_and_says_why(tmp_path, changes):
    """PROTOCOL 1a.1 never uses a CPU number: every row passing, a gate kind run on a CPU (or with no device recorded)
    fails, with the reason in the criterion; the same result on cuda:0 passes."""
    _write_coord(tmp_path, "deepseek", _coord_result("deepseek"))
    _write_coord(tmp_path, "llama", {**_coord_result(), **changes})
    assert _gate_status("1a", tmp_path, "1a.1") == "FAIL"
    line = _gate_line(tmp_path)
    kind, device = changes.get("kind", "gate"), changes.get("device", "cuda")
    assert f"llama: not the gate on a GPU (kind {kind}, device {device})" in line
    _write_coord(tmp_path, "llama", {**_coord_result(), "device": "cuda:0"})
    assert _gate_status("1a", tmp_path, "1a.1") == "PASS"


@pytest.mark.parametrize("incomplete", ["arm", "quantity", "tensor"])
def test_gate_1a1_fails_a_coord_result_missing_an_arm_quantity_or_tensor(tmp_path, incomplete):
    """An existing but incomplete file is a failed run (coord never reruns over its output), so FAIL, not MISSING."""
    _write_coord(tmp_path, "deepseek", _coord_result("deepseek"))
    result = _coord_result(arms=("sp", "engine")) if incomplete == "arm" else _coord_result()
    if incomplete == "quantity":
        result["criteria"] = [row for row in result["criteria"] if row["quantity"] == "forward"]
    if incomplete == "tensor":
        result["criteria"] = [row for row in result["criteria"] if row["tensor"] != "out.weight" or row["arm"] != "mup"]
    _write_coord(tmp_path, "llama", result)
    assert result["passed"] is True and all(row["passed"] for row in result["criteria"])
    assert _gate_status("1a", tmp_path, "1a.1") == "FAIL"


def test_gate_1a1_passes_reported_baseline_rows_but_not_a_reported_engine_row(tmp_path):
    """Reported rows (`coord.UNSOUND_REPORTED` arms resting on violated requirements) do not fail the gate."""
    _write_coord(tmp_path, "deepseek", _coord_result("deepseek"))
    result = _coord_result()
    for row in result["criteria"]:
        if row["arm"] == "sp":
            row.update(passed=False, reported=True)
    _write_coord(tmp_path, "llama", result)
    assert _gate_status("1a", tmp_path, "1a.1") == "PASS"
    for row in result["criteria"]:
        if row["arm"] == "engine":
            row.update(passed=False, reported=True)
    _write_coord(tmp_path, "llama", result)
    assert _gate_status("1a", tmp_path, "1a.1") == "FAIL"


@pytest.fixture
def stage1_registry(monkeypatch):
    """The Stage 1 checks train tiny stand-ins of the registered gpuresume and requeue runs under fixed names: the
    registry the collector reads (`sweep.diagnostic_phase`) lists those, the real one every other phase."""
    real = sweep.diagnostic_phase
    stand_ins = {
        "gpuresume": [{"name": f"gpuresume-{arch}-{mode}-{kind}", "arch": arch, "deterministic": mode == "det",
                       "stop_at_step": 1 if kind == "stop" else None}
                      for arch in sweep.ARCHS for mode in ("det", "bf16") for kind in ("full", "stop")],
        "requeue": [{"name": "requeue-llama"}],
    }
    monkeypatch.setattr(sweep, "diagnostic_phase", lambda root, phase: stand_ins.get(phase) or real(root, phase))


def _run_trainer(root, name, *, env=None, **changes):
    """One real trainer invocation on the tiny CPU model; returns its exit code."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("RELEASE_ROOT", str(root))
        for key, value in (env or {}).items():
            patch.setenv(key, value)
        _, path = _tiny_config(root, name, **changes)
        patch.setattr(train, "authorize", lambda config, _root: None if config["name"] == name else "not this check's")
        return train_main(path)


def _edit_log(root, name, edit):
    path = root / "runs" / name / "log.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    path.write_text("".join(json.dumps(event) + "\n" for event in edit(events)))


def _copy_run(root, source, target):
    shutil.copytree(root / "runs" / source, root / "runs" / target)
    path = root / "runs" / target / "final.json"
    row = json.loads(path.read_text())
    row["name"] = row["config"]["name"] = target
    path.write_text(json.dumps(row))


@pytest.fixture(scope="module")
def trained_resume_pairs(tmp_path_factory):
    """Real llama trainer runs of the four gpuresume names: complete, and stopped at step 12 then resumed."""
    root = tmp_path_factory.mktemp("gpuresume")
    _write_data(root, windows=300)
    for deterministic, mode in ((True, "det"), (False, "bf16")):
        for kind in ("full", "stop"):
            options = dict(
                stage="smoke", tokens=30 * 8 * 128, deterministic=deterministic,
                eval_every=6, eval_tokens=256, final_eval_tokens=256,
                stop_at_step=12 if kind == "stop" else None,
            )
            name = f"gpuresume-llama-{mode}-{kind}"
            if kind == "stop":
                assert _run_trainer(root, name, **options) == 3
            assert _run_trainer(root, name, **options) == 0
    return root


@pytest.fixture
def resume_root(trained_resume_pairs, tmp_path, stage1_registry):
    shutil.copytree(trained_resume_pairs, tmp_path / "root", ignore=shutil.ignore_patterns("ckpt", "data"))
    root = tmp_path / "root"
    for mode in ("det", "bf16"):
        for kind in ("full", "stop"):
            _copy_run(root, f"gpuresume-llama-{mode}-{kind}", f"gpuresume-deepseek-{mode}-{kind}")
    return root


@pytest.mark.corpus
def test_gate_1a2_runs_the_real_collect_flow(tmp_path):
    assert _gate_status("1a", tmp_path, "1a.2") == "MISSING"
    planned = sweep.generate("small", "smoke", "tiny", tmp_path / "absent")
    for row in planned:
        _write_run(tmp_path, {**row, "finished": True, "val_loss": 1.0 + (row["log2_lr"] + 8) ** 2})
    # the gpuresume pairs share the smoke stage and the widths 128 / 256 / 512 but are not part of the landscape
    for row in sweep.generate("small", "smoke", "gpuresume", tmp_path / "absent"):
        _write_run(tmp_path, {**row, "finished": True, "val_loss": 1.0})
    assert _gate_status("1a", tmp_path, "1a.2") == "PASS"
    assert any((tmp_path / "collect" / "1a").glob("landscape-smoke-llama-*.png"))

    victim = planned[0]
    diverged = {**victim, "finished": False, "diverged": 5, "val_loss": None, "test_loss": None}
    _write_run(tmp_path, diverged)
    assert _gate_status("1a", tmp_path, "1a.2") == "PASS"    # a diverged run is a result
    _write_run(tmp_path, {**victim, "finished": False, "val_loss": None})
    assert _gate_status("1a", tmp_path, "1a.2") == "MISSING"    # an unfinished, undiverged one is not
    _write_run(tmp_path, {**victim, "finished": True, "val_loss": 1.0})

    duplicate = tmp_path / "runs" / "duplicate-directory"
    shutil.copytree(tmp_path / "runs" / victim["name"], duplicate)
    assert _gate_status("1a", tmp_path, "1a.2") == "FAIL"
    shutil.rmtree(duplicate)
    shutil.rmtree(tmp_path / "runs" / victim["name"])
    assert _gate_status("1a", tmp_path, "1a.2") == "MISSING"


def test_gate_1a3_ignores_wall_clock_fields_of_trainer_records(resume_root):
    records = [
        json.loads(line)
        for line in (resume_root / "runs" / "gpuresume-llama-det-stop" / "log.jsonl").read_text().splitlines()
    ]
    full = [
        json.loads(line)
        for line in (resume_root / "runs" / "gpuresume-llama-det-full" / "log.jsonl").read_text().splitlines()
    ]
    timings = lambda events: [event["seconds"] for event in events if event["kind"] == "train"]
    assert timings(records) != timings(full)    # the producer's timing fields differ between the two runs
    assert _gate_status("1a", resume_root, "1a.3") == "PASS"


def test_gate_1a3_exact_and_bf16_tolerances(resume_root):
    def perturb(stopped, factor):
        """The first train loss of ``stopped`` becomes ``factor`` times that of its complete counterpart."""
        full = stopped.replace("-stop", "-full")
        reference = next(
            json.loads(line)["loss"]
            for line in (resume_root / "runs" / full / "log.jsonl").read_text().splitlines()
            if json.loads(line)["kind"] == "train"
        )

        def edit(events):
            next(event for event in events if event["kind"] == "train")["loss"] = reference * factor
            return events

        _edit_log(resume_root, stopped, edit)

    assert _gate_status("1a", resume_root, "1a.3") == "PASS"
    perturb("gpuresume-llama-bf16-stop", 1 + 0.9e-3)
    assert _gate_status("1a", resume_root, "1a.3") == "PASS"
    perturb("gpuresume-llama-bf16-stop", 1 + 1.1e-3)
    assert _gate_status("1a", resume_root, "1a.3") == "FAIL"
    perturb("gpuresume-llama-bf16-stop", 1)
    perturb("gpuresume-deepseek-det-stop", 1 + 1e-12)
    assert _gate_status("1a", resume_root, "1a.3") == "FAIL"    # deterministic pairs must agree exactly


def test_gate_1a3_missing_pair(tmp_path, stage1_registry):
    assert _gate_status("1a", tmp_path, "1a.3") == "MISSING"


def _environment_payload():
    versions = [
        {"host": host, "gpus": 4, "torch": "2.9", "cuda": "13", "nccl": "2.27"}
        for host in ("node-a", "node-b")
        for _ in range(4)
    ]
    return check_env._artifact_payload(
        versions,
        8,
        {"llama": True, "deepseek": True},
        {arch: {"seconds": 1.0, "issues": []} for arch in ("llama", "deepseek")},
    )


def test_gate_1b1_pass_fail_and_missing(tmp_path):
    assert _gate_status("1b", tmp_path, "1b.1") == "MISSING"
    (tmp_path / "check_env.json").write_text(json.dumps(_environment_payload()))
    assert _gate_status("1b", tmp_path, "1b.1") == "PASS"
    payload = _environment_payload()
    payload["gpus_per_node"] = [4, 3]
    (tmp_path / "check_env.json").write_text(json.dumps(payload))
    assert _gate_status("1b", tmp_path, "1b.1") == "FAIL"



def test_stage1b_summary_reports_the_release_size_engine_trace(tmp_path):
    payload = _environment_payload()
    payload["trace"]["llama"].update(seconds=310.5, cumulative_peak_rss_gib=14.2, lint_findings=0)
    (tmp_path / "check_env.json").write_text(json.dumps(payload))
    collect.collect("1b", tmp_path)
    summary = (tmp_path / "collect" / "1b" / "summary.md").read_text()
    assert "cumulative peak RSS (GiB)" in summary
    assert "| llama | 310.5 | 14.2 | 0 |" in summary
    assert "| deepseek | 1.0 | None | None |" in summary    # absent fields show as None

def _write_bench_matrix(root, variants=sweep.BENCH_VARIANTS):
    configs = {c["name"]: c for variant in variants for c in sweep.generate(variant, "1b", "bench", root / "absent")}
    for config in configs.values():
        row = {
            **config,
            "finished": True,
            "steps": 60,
            "tokens_per_s": 10.0,
            "mfu": 0.2,
            "max_mem_gb": 80.0,
        }
        if row["arch"] == "deepseek":
            row.update(sparse_tokens_per_s=8.0, dense_tokens_per_s=2.0)
        _write_run(root, row)


def test_gate_1b2_pass_fail_and_missing(tmp_path):
    assert _gate_status("1b", tmp_path, "1b.2") == "MISSING"
    _write_bench_matrix(tmp_path, variants=("small",))
    assert _gate_status("1b", tmp_path, "1b.2") == "FAIL"    # MEDIUM's shapes are calibrated in the same stage
    _write_bench_matrix(tmp_path)
    assert _gate_status("1b", tmp_path, "1b.2") == "PASS"
    path = next(
        path for path in (tmp_path / "runs").glob("*/final.json")
        if json.loads(path.read_text()).get("bench")
    )
    victim = json.loads(path.read_text())
    for candidate in (tmp_path / "runs").glob("*/final.json"):
        row = json.loads(candidate.read_text())
        if sweep.shape_key(row) == sweep.shape_key(victim):
            row.update(finished=False, oom=True)
            candidate.write_text(json.dumps(row))
    assert _gate_status("1b", tmp_path, "1b.2") == "FAIL"


def test_a_bench_run_resumed_in_its_last_steps_has_no_throughput_and_fails_the_gate_without_crashing(tmp_path):
    _write_bench_matrix(tmp_path, variants=("small",))
    for path in (tmp_path / "runs").glob("*/final.json"):
        row = json.loads(path.read_text())
        path.write_text(json.dumps({**row, "tokens_per_s": None, "mfu": None}))    # what train.py writes for a late resume
    assert _gate_status("1b", tmp_path, "1b.2") == "FAIL"
    collect.collect("1b", tmp_path)


def test_a_finished_bench_row_without_throughput_fails_1b_2_naming_it_instead_of_a_smaller_micro_batch_winning(tmp_path):
    _write_bench_matrix(tmp_path)
    assert _gate_status("1b", tmp_path, "1b.2") == "PASS"
    rows = [(path, json.loads(path.read_text())) for path in (tmp_path / "runs").glob("*/final.json")]
    path, victim = max(((p, r) for p, r in rows if r["arch"] == "llama"), key=lambda item: item[1]["micro_seqs"])
    path.write_text(json.dumps({**victim, "tokens_per_s": None, "mfu": None}))
    assert _gate_status("1b", tmp_path, "1b.2") == "FAIL"
    assert f"no throughput measured for {victim['name']}" in (collect.collect("1b", tmp_path) / "summary.md").read_text()


def test_collect_picks_largest_safe_micro_and_writes_calibration(tmp_path):
    _write_bench_matrix(tmp_path)
    rows = list((tmp_path / "runs").glob("*/final.json"))
    victim = next(row for row in map(lambda path: json.loads(path.read_text()), rows) if row["arch"] == "llama")
    same_shape = []
    for path in rows:
        row = json.loads(path.read_text())
        if sweep.shape_key(row) == sweep.shape_key(victim):
            same_shape.append((path, row))
    largest_path, largest = max(same_shape, key=lambda item: item[1]["micro_seqs"])
    largest["max_mem_gb"] = 89.0
    largest_path.write_text(json.dumps(largest))
    collect.collect("1b", tmp_path)
    calibration = json.loads((tmp_path / "calibration" / "micro.json").read_text())
    expected = max(row["micro_seqs"] for _, row in same_shape if row is not largest)
    assert calibration["shapes"][sweep.shape_key(victim)] == expected


def test_sweep_consumes_calibration_and_rejects_missing_shape(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    config = sweep.base_config("small", "W", "llama", "engine", 256, 8, -8, 1)
    _calibrate(tmp_path, [{**config, "micro_seqs": 1}])
    with pytest.raises(ValueError, match="lacks shape"):
        sweep.generate("small", "W", "grid", tmp_path / "results")
    _calibrate(tmp_path, [{**row, "micro_seqs": 1} for row in sweep.generate("small", "1b", "bench", tmp_path / "results")])
    rows = sweep.generate("small", "W", "grid", tmp_path / "results")
    assert all(row["micro_seqs"] == 1 for row in rows)


@pytest.fixture(scope="module")
def trained_requeue(tmp_path_factory):
    """The real trainer's requeue-llama: stopped at step 15 of 40 (restart 0), then resumed by the same job (restart 1)."""
    root = tmp_path_factory.mktemp("requeue")
    _write_data(root, windows=400)
    options = dict(
        stage="requeue", tokens=40 * 8 * 128, eval_every=10, eval_tokens=256, final_eval_tokens=256,
        stop_at_step=15, seed=3,
    )
    job = {"SLURM_JOB_ID": "77", "SLURM_ARRAY_JOB_ID": "70", "SLURM_ARRAY_TASK_ID": "2"}
    assert _run_trainer(root, "requeue-llama", env={**job, "SLURM_RESTART_COUNT": "0"}, **options) == 3
    assert _run_trainer(root, "requeue-llama", env={**job, "SLURM_RESTART_COUNT": "1"}, **options) == 0
    return root


@pytest.fixture
def requeue_root(trained_requeue, tmp_path, stage1_registry):
    shutil.copytree(trained_requeue, tmp_path / "root", ignore=shutil.ignore_patterns("ckpt", "data"))
    return tmp_path / "root"


def _change(events, kind, **fields):
    """Set ``fields`` on the last ``kind`` event of a list."""
    next(event for event in reversed(events) if event["kind"] == kind).update(fields)
    return events


def test_gate_1b3_accepts_the_trainers_stop_and_resume(requeue_root):
    assert _gate_status("1b", requeue_root, "1b.3") == "PASS"


@pytest.mark.parametrize(
    "edit",
    [
        pytest.param(lambda events: _change(events, "start", slurm_job_id="78"), id="another-job"),
        pytest.param(lambda events: _change(events, "start", slurm_restart_count=0), id="restart-not-counted"),
        pytest.param(lambda events: _change(events, "start", resumed_from=14), id="resumed-elsewhere"),
        pytest.param(
            lambda events: [event for event in events if not (event["kind"] == "train" and event["step"] == 21)],
            id="first-step-after-resume-skipped",
        ),
        pytest.param(lambda events: _change(events, "train", step=11), id="steps-rewind"),
        pytest.param(lambda events: _change(events, "train", tokens=1), id="token-counter-off"),
        pytest.param(
            lambda events: [event for event in events if event.get("reason") != "stop"], id="no-stop-checkpoint"
        ),
    ],
)
def test_gate_1b3_rejects_broken_resumes(requeue_root, edit):
    _edit_log(requeue_root, "requeue-llama", edit)
    assert _gate_status("1b", requeue_root, "1b.3") == "FAIL"


def test_gate_1b3_requires_a_finished_run(requeue_root):
    path = requeue_root / "runs" / "requeue-llama" / "final.json"
    row = json.loads(path.read_text())
    path.write_text(json.dumps({**row, "finished": False}))
    assert _gate_status("1b", requeue_root, "1b.3") == "FAIL"
    path.unlink()
    assert _gate_status("1b", requeue_root, "1b.3") == "MISSING"


def _data_records(seed, windows, batch_seqs, world=8):
    """The data events the trainer logs for steps 0-2: its rank digests of the global batch and the batch itself."""
    order = Order(windows, seed)
    events = []
    for step in range(3):
        indices = order.global_batch(step, batch_seqs)
        events.append({
            "kind": "data",
            "step": step,
            "ranks": [digest(Order.rank_slice(indices, rank, world)) for rank in range(world)],
            "indices": indices.tolist(),
        })
    return events


def test_gate_1b4_rank_order_pass_fail_and_missing(tmp_path, stage1_registry):
    assert _gate_status("1b", tmp_path, "1b.4") == "MISSING"
    row = {"name": "requeue-llama", "finished": True, "seed": 5, "batch_seqs": 16, "seq": 128}
    start = {"kind": "start", "world": 8, "hosts": ["node-a", "node-b"], "order_windows": 500}
    events = [start, *_data_records(5, 500, 16)]
    _write_run(tmp_path, row, events)
    assert _gate_status("1b", tmp_path, "1b.4") == "PASS"
    wrong = [dict(event) for event in events]
    wrong[2]["ranks"] = wrong[2]["ranks"][::-1]
    _write_run(tmp_path, row, wrong)
    assert _gate_status("1b", tmp_path, "1b.4") == "FAIL"
    _write_run(tmp_path, row, [*events[:3]])    # step 2 never logged
    assert _gate_status("1b", tmp_path, "1b.4") == "FAIL"
    _write_run(tmp_path, row, [{**start, "hosts": ["node-a"]}, *events[1:]])
    assert _gate_status("1b", tmp_path, "1b.4") == "FAIL"


@pytest.mark.parametrize(
    "variant,dw,target",
    [
        ("small", 1_050_000_000, (1024, 16)),
        ("medium", 2_100_000_000, (2048, 24)),
    ],
)
def test_exact_llama_grid_and_target_matrices(tmp_path, variant, dw, target):
    grid = sweep.generate(variant, "W", "grid", tmp_path)
    actual = {
        (
            r["stage"],
            r["arch"],
            r["arm"],
            r["width"],
            r["depth"],
            r["tokens"],
            r["log2_lr"],
            r["seed"],
        )
        for r in grid
        if r["arch"] == "llama"
    }
    expected = {
        ("W", "llama", arm, width, 8, dw, center + offset, 1)
        for arm, center in (("sp", -10), ("mup", -10), ("engine", -8))
        for width in (256, 512, 1024, 2048)
        for offset in (-1.5, -1, -0.5, 0, 0.5, 1, 1.5)
    }
    assert actual == expected
    results = []
    w_loss = lambda config: (config["log2_lr"] + 10 + 0.5 * math.log2(config["width"] / 256)) ** 2
    for arch in ("llama", "deepseek"):
        depth = 8 if arch == "llama" else 2
        for width in (256, 512, 1024, 2048):
            for lr in (-12.5, -12, *sweep.stage_grid("W", arch, "sp")):    # the grid, and d2048's low extension
                config = sweep.base_config(variant, "W", arch, "sp", width, depth, lr, 1)
                config["name"] = sweep.run_name(config)
                results.append({**config, "val_loss": w_loss(config), "nonembedding_params": width * width,
                                "finished": True})
        for arm, best in (("sp", -10), ("mup", -10), ("engine", -8)):
            for lr in (best + 0.5 * i for i in range(-4, 5)):    # P's seed-1 grid, the first look's seeds at its best ± 1 (the spread)
                for seed in SEEDS if abs(lr - best) <= 0.5 else (1,):
                    config = sweep.base_config(variant, "P", arch, arm, 512, depth, lr, seed)
                    config["name"] = sweep.run_name(config)
                    loss = 1 + 0.2 * (lr - best) ** 2 + 0.004 * (seed - 2)
                    results.append({**config, "val_loss": loss, "finished": True})
    for row in results:
        _write_run(tmp_path, row)
    for config in sweep.generate(variant, "W", "seeds", tmp_path / "runs"):    # W SP's follow-ups
        _write_run(tmp_path, {**config, "val_loss": w_loss(config), "nonembedding_params": config["width"] ** 2,
                              "finished": True})
    target_rows = [
        r
        for r in sweep.generate(variant, "T", "target", tmp_path / "runs")
        if r["arch"] == "llama"
    ]
    target_tokens = 20 * sweep._estimate_params("llama", *target)
    with torch.device("meta"):
        model = Llama(*target, 50304, 1024)
    target_params = sum(p.numel() for p in model.parameters()) - model.tok.weight.numel()
    # the fixture's W optima, -10 - 0.5 log2(width / 256) at width² params, extrapolated to the T model's own params
    center = round(2 * (-10 - 0.25 * (math.log2(target_params) - 16))) / 2
    actual_target = {
        (
            r["stage"],
            r["arch"],
            r["arm"],
            r["width"],
            r["depth"],
            r["tokens"],
            r["log2_lr"],
            r["seed"],
        )
        for r in target_rows
    }
    expected_target = {
        ("T", "llama", "sp", *target, target_tokens, center + offset, 1)
        for offset in (-1, -0.5, 0, 0.5, 1)
    }
    count = sweep.seed_counts(variant, tmp_path / "runs")["llama"]
    assert count >= 2
    expected_target |= {
        ("T", "llama", "engine", *target, target_tokens, -8, seed) for seed in sweep.confirmation_seeds(count)
    }
    expected_target |= {    # the retuned Engine's seed-1 grid around P's lr
        ("T", "llama", "engine", *target, target_tokens, -8 + offset, 1) for offset in (-1, -0.5, 0, 0.5, 1)
    }
    expected_target |= {
        ("T", "llama", "sp", *target, target_tokens, -10, 1),
        ("T", "llama", "mup", *target, target_tokens, -10, 1),
    }
    assert actual_target == expected_target


def _stage2_fixture(root):
    """W, P and T (with parity) exactly as the ladder generates them; L, D and X are absent, so 2.5 stays MISSING."""
    for stage in ("W", "P"):
        for phase in ("grid", "extend", "seeds"):    # exact W optima: gate 2.1 tests their slope, not the seed noise
            write_planted(root, sweep.generate("small", stage, phase, root / "runs"), noise=stage != "W")
    while looks := due_looks("small", "P", root / "runs"):    # P's κ looks until the walk is done
        write_planted(root, looks)
    assert not due_looks("small", "W", root / "runs")    # exact optima: decided at gate 2.1's first look
    for phase in ("target", "target-seeds"):
        write_planted(root, sweep.generate("small", "T", phase, root / "runs"))
    _passing_parity(root)


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    """``planted(root, build)``: copies the run tree ``build`` writes, built once per module and protocol (a test may
    patch `sweep.PROTOCOL`, which the build reads), into ``root``."""
    built = {}

    def copy_into(root, build):
        key = build, json.dumps(sweep.PROTOCOL, sort_keys=True, default=repr), verdicts.DRIFT_LOOKS
        if key not in built:
            built[key] = tmp_path_factory.mktemp(build.__name__)
            build(built[key])
        shutil.copytree(built[key], root, dirs_exist_ok=True)

    return copy_into


def _passing_parity(root):
    (parity,) = sweep.generate("small", "T", "parity", root / "runs")
    _write_run(
        root,
        {**parity, "test_loss": 1.5, "finished": True},
        [{"kind": "eval", "step": 100, "split": "test", "loss": 1.5, "tokens": 4096, "data": "test split"}],
    )
    (root / "gpt2_reference.json").write_text(json.dumps({"test_loss": 2.0, "tokens": 4096, "data": "test split"}))


def _run_dir(root, **fields):
    (match,) = [
        path.parent for path in (root / "runs").glob("*/final.json")
        if all(json.loads(path.read_text()).get(key) == value for key, value in fields.items())
    ]
    return match


def _counts(root):
    return sweep.seed_counts("small", root / "runs")


def _rewrite_targets(root, label, fields):
    """Overwrite the target runs of the confirmation seeds c_k in ``fields`` ({k ≥ 1: fields}) per architecture (where
    they exist); tuned SP's are the seeds at its best seed-1 grid point, which no rewrite moves, so the runs are read
    once."""
    fields = {sweep.confirmation_seeds(k)[-1]: value for k, value in fields.items()}
    runs = [row for row in analyze.load_runs(root) if row["stage"] == "T"]
    for arch in ("llama", "deepseek"):
        arm = [row for row in runs if row["arch"] == arch and analyze.target_arm(row) == label]
        if label == "tuned sp":
            arm = analyze.best_point(arm)
        for row in [row for row in arm if row["seed"] in fields]:
            path = row["path"] / "final.json"
            path.write_text(json.dumps({**json.loads(path.read_text()), **fields[row["seed"]]}))


def _rewrite_target(root, label, k, **fields):
    _rewrite_targets(root, label, {k: fields})


def _rewrite_arm(root, label, loss):
    """Every confirmation seed c_k of one target arm: test loss ``loss(k)``."""
    _rewrite_targets(root, label, {k: {"test_loss": loss(k)} for k in range(1, max(_counts(root).values()) + 1)})


DIVERGED = {"test_loss": None, "val_loss": None, "diverged": 40, "finished": False}    # as train.py writes it


def test_stage2_gates_pass_fail_missing_duplicate_and_divergence(tmp_path, planted):
    assert [_gate_status("2", tmp_path, f"2.{i}") for i in range(1, 6)] == [
        "MISSING"
    ] * 5
    planted(tmp_path, _stage2_fixture)
    assert [_gate_status("2", tmp_path, f"2.{i}") for i in range(1, 6)] == [
        "MISSING", "PASS", "PASS", "PASS", "MISSING"
    ]    # 2.1: its regret passes, its step part is pending (never a pass on the regret alone)
    assert _regret_status(tmp_path) == "PASS"
    assert f"waiting: {gates.STEP_PENDING}" in (collect.collect("2", tmp_path) / "summary.md").read_text()
    shape = {"stage": "W", "arch": "llama", "arm": "engine", "width": 1024, "seed": 1}    # a regret target width
    victim = _run_dir(tmp_path, **shape, log2_lr=-8.0) / "final.json"
    saved = victim.read_text()
    victim.unlink()
    assert _regret_status(tmp_path) == "MISSING"
    assert _gate_status("2", tmp_path, "2.5") == "MISSING"
    victim.write_text(saved)
    row = json.loads(victim.read_text())
    row["name"] = "duplicate"
    _write_run(tmp_path, row)
    assert _regret_status(tmp_path) == "FAIL"
    assert _gate_status("2", tmp_path, "2.5") == "FAIL"    # two outcomes of one point: final, though L, D and X wait

    duplicate = tmp_path / "runs" / "duplicate"
    for path in duplicate.iterdir():
        path.unlink()
    duplicate.rmdir()
    neighbour = _run_dir(tmp_path, **shape, log2_lr=-7.5) / "final.json"
    row = json.loads(neighbour.read_text())
    row["val_loss"] = None
    neighbour.write_text(json.dumps(row))
    assert not {"L", "D", "X"} & {r["stage"] for r in analyze.load_runs(tmp_path)}
    assert _gate_status("2", tmp_path, "2.5") == "FAIL"    # a diverged neighbour of the best: final while L, D, X wait
    detail = gates.verdicts_of("small", collect_runs(tmp_path), tmp_path)["2.5"].text()
    assert "W llama engine d1024: a diverged run at seed 1's best or a neighbour" in detail
    assert "still waiting: " in detail


def _sp(seed):
    """Tuned SP's test loss: a seed spread of 0.05 per seed (init and data order), shared by every paired arm."""
    return 1.0 + 0.05 * seed


def _delta(root):
    rows = analyze.load_runs(root)
    return min(analyze.arch_tolerance(rows, arch) for arch in ("llama", "deepseek"))


def test_gate_2_3_compares_engine_with_tuned_sps_best_point_seeds_at_the_derived_count(tmp_path, planted):
    planted(tmp_path, _stage2_fixture)
    for arch, count in _counts(tmp_path).items():
        rows = [row for row in analyze.load_runs(tmp_path) if row["stage"] == "T" and row["arch"] == arch]
        assert sorted(analyze.target_arm(row) for row in rows) == sorted(
            ["engine"] * (sweep.TARGET_GRID_POINTS + count) + ["beta control"] * count
            + ["tuned sp"] * (sweep.TARGET_GRID_POINTS + count)
            + ["sp-transfer", "mup-transfer"]
        )
        assert all(row["transfer_source"] in ("", "proxy") for row in rows)
    delta = _delta(tmp_path)
    _rewrite_arm(tmp_path, "tuned sp", _sp)
    _rewrite_arm(tmp_path, "engine", lambda seed: _sp(seed) + delta / 2)    # worse, but by less than Δ on every seed
    assert _gate_status("2", tmp_path, "2.3") == "PASS"
    _rewrite_arm(tmp_path, "engine", lambda seed: _sp(seed) + 2 * delta)    # worse by 2Δ on every seed
    assert _gate_status("2", tmp_path, "2.3") == "FAIL"    # whatever the seed spread: it is shared, the differences are exact
    _rewrite_arm(tmp_path, "engine", lambda seed: _sp(seed) + delta / 2 + (-1) ** seed * 2 * delta)
    assert _gate_status("2", tmp_path, "2.3") == "FAIL"    # the same mean gap, noisy differences: its upper bound passes Δ
    _rewrite_arm(tmp_path, "engine", lambda seed: _sp(seed) - 1.0)    # far better than SP
    assert _gate_status("2", tmp_path, "2.3") == "PASS"
    summary = (collect.collect("2", tmp_path) / "summary.md").read_text()
    for arch, count in _counts(tmp_path).items():
        seeds = sweep.confirmation_seeds(count)
        assert re.search(rf"{arch} Engine vs tuned SP, seeds {seeds[0]}\.\.{seeds[-1]}: PASS: gap -1", summary)


@pytest.mark.parametrize("case", ["absent", "off the grid", "no outcome"])
@pytest.mark.parametrize("arm", ["sp", "engine"])
def test_gate_2_3_waits_for_every_registered_seed_1_outcome_of_a_tuned_grid(tmp_path, planted, arm, case):
    """A tuned target grid's registered seed-1 point without a terminal run could still win: absent, replaced by a run
    off the registered grid (four registered points plus another still lack one), or a run with no outcome (an OOM:
    neither finished nor diverged). Then neither comparator is chosen, 2.3 waits (MISSING) and target-seeds refuses."""
    planted(tmp_path, _stage2_fixture)
    assert _gate_status("2", tmp_path, "2.3") == "PASS"
    grid = sorted((row for row in analyze.load_runs(tmp_path) if row["stage"] == "T" and row["arch"] == "llama"
                   and row["seed"] == 1 and analyze.target_arm(row) == ("tuned sp" if arm == "sp" else "engine")),
                  key=analyze.log2_lr)
    assert len(grid) == sweep.TARGET_GRID_POINTS
    top = grid[-1]    # not the best: the best among the rest is unchanged
    if case == "no outcome":
        path = top["path"] / "final.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "finished": False, "diverged": None}))
    else:
        shutil.rmtree(top["path"])
    if case == "off the grid":
        config = {**top["config"], "log2_lr": top["log2_lr"] + 0.5}
        write_run(tmp_path, {**config, "name": sweep.run_name(config)}, finished=True, val_loss=1.0, test_loss=1.0)
    assert _gate_status("2", tmp_path, "2.3") == "MISSING"
    with pytest.raises(ValueError, match="not every registered seed-1 point has finished or diverged"):
        sweep.generate("small", "T", "target-seeds", tmp_path / "runs")


def test_only_small_and_medium_run_the_retuned_engine():
    assert sweep.RETUNED_VARIANTS == ("small", "medium")
    for variant in sweep.PROTOCOL["variants"]:
        grids = 2 if variant in sweep.RETUNED_VARIANTS else 1
        assert sweep.target_runs(3, variant) == grids * (sweep.TARGET_GRID_POINTS + 3) + 2 * 3 + 2


def test_gate_2_3_fails_when_tuned_sp_diverged_at_all_but_one_target_seed(tmp_path, planted):
    planted(tmp_path, _stage2_fixture)
    assert _gate_status("2", tmp_path, "2.3") == "PASS"
    _rewrite_targets(tmp_path, "tuned sp", dict.fromkeys(range(1, max(_counts(tmp_path).values())), DIVERGED))
    assert _gate_status("2", tmp_path, "2.3") == "FAIL"


def test_a_duplicate_target_seed_fails_gates_2_3_and_2_4_with_the_message_instead_of_crashing_collect(tmp_path, planted):
    planted(tmp_path, _stage2_fixture)
    first = sweep.confirmation_seeds(1)[0]
    shape = {"stage": "T", "arch": "llama", "arm": "engine", "seed": first, "engine_hold_betas": False}
    original = json.loads((_run_dir(tmp_path, **shape) / "final.json").read_text())
    copy = tmp_path / "runs" / "duplicate"
    copy.mkdir()
    (copy / "final.json").write_text(json.dumps({**original, "name": "duplicate"}))
    assert [_gate_status("2", tmp_path, f"2.{i}") for i in (3, 4)] == ["FAIL", "FAIL"]
    assert f"seed {first} has two runs" in (collect.collect("2", tmp_path) / "summary.md").read_text()


def test_gate_2_4_flags_a_control_better_than_the_engine_by_delta(tmp_path, planted):
    planted(tmp_path, _stage2_fixture)
    delta = _delta(tmp_path)
    _rewrite_arm(tmp_path, "engine", _sp)
    _rewrite_arm(tmp_path, "beta control", lambda seed: _sp(seed) - delta / 2)    # better by less than Δ
    assert _gate_status("2", tmp_path, "2.4") == "PASS"
    _rewrite_arm(tmp_path, "beta control", lambda seed: _sp(seed) - 2 * delta)    # better by 2Δ
    assert _gate_status("2", tmp_path, "2.4") == "FLAG"
    summary = (collect.collect("2", tmp_path) / "summary.md").read_text()
    seeds = sweep.confirmation_seeds(_counts(tmp_path)["llama"])
    assert re.search(rf"llama Engine vs β control, seeds {seeds[0]}\.\.{seeds[-1]}: FLAG: gap \+0\.0", summary)
    _rewrite_arm(tmp_path, "beta control", lambda seed: _sp(seed) + 1.0)    # a worse control is never flagged
    assert _gate_status("2", tmp_path, "2.4") == "PASS"
    _rewrite_target(tmp_path, "engine", 2, **DIVERGED)    # an engine seed that diverged: flagged whatever the control does
    assert _gate_status("2", tmp_path, "2.4") == "FLAG"
    _rewrite_target(tmp_path, "beta control", 2, **DIVERGED)    # both diverged: undefined, so not shown non-inferior
    assert _gate_status("2", tmp_path, "2.4") == "FLAG"


def test_gate_2_4_drops_the_seeds_where_only_the_control_diverged(tmp_path, planted):
    planted(tmp_path, _stage2_fixture)
    delta = _delta(tmp_path)
    _rewrite_arm(tmp_path, "engine", _sp)
    _rewrite_arm(tmp_path, "beta control", lambda seed: _sp(seed) - 2 * delta)
    assert _gate_status("2", tmp_path, "2.4") == "FLAG"
    _rewrite_target(tmp_path, "beta control", 2, **DIVERGED)    # that seed is dropped: the others still flag the control
    assert _gate_status("2", tmp_path, "2.4") == "FLAG"
    # diverged at all but one seed: no test is possible
    _rewrite_targets(tmp_path, "beta control", dict.fromkeys(range(1, max(_counts(tmp_path).values())), DIVERGED))
    assert _gate_status("2", tmp_path, "2.4") == "FLAG"
    summary = (collect.collect("2", tmp_path) / "summary.md").read_text()
    assert "reference diverged at seeds" in summary and "fewer than 2 finite pairs" in summary


def test_gates_2_3_and_2_4_wait_for_every_seed_of_each_compared_arm(tmp_path, planted):
    planted(tmp_path, _stage2_fixture)
    count = _counts(tmp_path)["llama"]
    shape = {"stage": "T", "arch": "llama", "seed": sweep.confirmation_seeds(count)[-1], "engine_hold_betas": True}
    control = _run_dir(tmp_path, **shape, arm="engine") / "final.json"
    saved = control.read_text()
    control.unlink()
    assert _gate_status("2", tmp_path, "2.4") == "MISSING"
    assert _gate_status("2", tmp_path, "2.3") == "PASS"    # the control is not compared by 2.3
    control.write_text(saved)
    sp = [row for row in analyze.load_runs(tmp_path) if row["stage"] == "T" and row["arch"] == "llama"
          and analyze.target_arm(row) == "tuned sp" and row["seed"] == sweep.confirmation_seeds(count)[-1]]
    shutil.rmtree(sp[0]["path"])    # a tuned SP seed: 2.3 waits, 2.4 does not compare it
    assert [_gate_status("2", tmp_path, f"2.{i}") for i in (3, 4)] == ["MISSING", "PASS"]
    engine = _run_dir(tmp_path, stage="T", arch="llama", arm="engine", seed=sweep.confirmation_seeds(count)[-1], engine_hold_betas=False) / "final.json"
    engine.unlink()
    assert [_gate_status("2", tmp_path, f"2.{i}") for i in (3, 4)] == ["MISSING", "MISSING"]


def test_gates_2_3_and_2_4_fail_naming_the_reason_when_delta_or_the_seed_count_is_undetermined(tmp_path, planted):
    planted(tmp_path, _stage2_fixture)
    assert [_gate_status("2", tmp_path, f"2.{i}") for i in (3, 4)] == ["PASS", "PASS"]
    _set_loss(    # no seed spread at P's llama curves: no count
        tmp_path,
        lambda row: row["stage"] == "P" and row["arch"] == "llama",
        lambda row: 1 + 0.2 * (row["log2_lr"] - planted_optimum(row)) ** 2,
    )
    summary = (collect.collect("2", tmp_path) / "summary.md").read_text()
    assert [_gate_status("2", tmp_path, f"2.{i}") for i in (3, 4)] == ["FAIL", "FAIL"]
    assert "llama has no seed count" in summary
    edge = lambda row: row["stage"] == "P" and row["arch"] == "llama" and row["arm"] == "engine"
    _set_loss(tmp_path, edge, lambda row: row["log2_lr"])    # Engine's P minimum at the grid's edge
    assert [_gate_status("2", tmp_path, f"2.{i}") for i in (3, 4)] == ["MISSING", "MISSING"]    # its extension has not run
    assert "extension has not run" in (collect.collect("2", tmp_path) / "summary.md").read_text()
    write_planted(tmp_path, sweep.generate("small", "P", "extend", tmp_path / "runs"))
    _set_loss(tmp_path, edge, lambda row: row["log2_lr"])    # still the edge after the extension: no κ̂, so no Δ
    summary = (collect.collect("2", tmp_path) / "summary.md").read_text()
    assert [_gate_status("2", tmp_path, f"2.{i}") for i in (3, 4)] == ["FAIL", "FAIL"]
    assert "llama has no tolerance" in summary
    with pytest.raises(ValueError, match="llama has no tolerance"):
        sweep.generate("small", "T", "target", tmp_path / "runs")    # and no target phase
    for row in analyze.load_runs(tmp_path):    # so no target runs: still no input the verdict waits for
        if row["stage"] == "T" and row["arch"] == "llama":
            shutil.rmtree(row["path"])
    assert [_gate_status("2", tmp_path, f"2.{i}") for i in (3, 4)] == ["FAIL", "FAIL"]


def test_gates_2_3_and_2_4_wait_for_the_p_runs_of_delta_and_the_seed_count(tmp_path, planted):
    planted(tmp_path, _stage2_fixture)
    assert [_gate_status("2", tmp_path, f"2.{i}") for i in (3, 4)] == ["PASS", "PASS"]
    anchor = analyze.best_lr([row for row in analyze.load_runs(tmp_path)
                              if row["stage"] == "P" and row["arch"] == "llama" and row["arm"] == "sp"])
    shape = {"stage": "P", "arch": "llama", "arm": "sp", "seed": 3, "log2_lr": anchor + 0.5}
    victim = _run_dir(tmp_path, **shape) / "final.json"
    saved = victim.read_text()
    victim.unlink()    # seed 3 at the seed-1 best + 1 of SP's P curve: the spread, so n, waits for it
    summary = (collect.collect("2", tmp_path) / "summary.md").read_text()
    assert [_gate_status("2", tmp_path, f"2.{i}") for i in (3, 4)] == ["MISSING", "MISSING"]
    assert "FAIL" not in summary.split("2.3 transfer")[1].split("\n")[0]
    victim.write_text(saved)
    grid = _run_dir(tmp_path, stage="P", arch="llama", arm="engine", seed=1, log2_lr=sweep.PROTOCOL["centres"]["llama"]["engine"] - 1.0)
    shutil.rmtree(grid)    # a seed-1 grid point of the Engine's P curve
    assert [_gate_status("2", tmp_path, f"2.{i}") for i in (3, 4)] == ["MISSING", "MISSING"]


def test_gate_2_3_fails_when_tuned_sp_diverged_at_every_seed_1_grid_point(tmp_path, planted):
    planted(tmp_path, _stage2_fixture)
    for row in analyze.load_runs(tmp_path):
        if row["stage"] == "T" and row["arch"] == "llama" and analyze.target_arm(row) == "tuned sp" and row["seed"] == 1:
            path = row["path"] / "final.json"
            path.write_text(json.dumps({**json.loads(path.read_text()), **DIVERGED}))
    assert _gate_status("2", tmp_path, "2.3") == "FAIL"    # no baseline: not a traceback, not a vacuous pass


def test_gate_2_3_waits_for_every_seed_1_tuned_sp_grid_point_before_failing(tmp_path, planted):
    planted(tmp_path, _stage2_fixture)
    grid = sorted(
        (row for row in analyze.load_runs(tmp_path)
         if row["stage"] == "T" and row["arch"] == "llama" and analyze.target_arm(row) == "tuned sp" and row["seed"] == 1),
        key=lambda row: row["log2_lr"],
    )
    assert len(grid) == sweep.TARGET_GRID_POINTS
    for row in grid[:-1]:
        path = row["path"] / "final.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), **DIVERGED}))
    last = grid[-1]["path"] / "final.json"
    saved = last.read_text()
    last.unlink()    # four diverged, one not reported yet
    assert _gate_status("2", tmp_path, "2.3") == "MISSING"
    last.write_text(json.dumps({**json.loads(saved), **DIVERGED}))
    assert _gate_status("2", tmp_path, "2.3") == "FAIL"


def _set_loss(root, selects, loss, field="val_loss"):
    for row in analyze.load_runs(root):
        if selects(row):
            path = row["path"] / "final.json"
            path.write_text(json.dumps({**json.loads(path.read_text()), field: loss(row)}))


def test_gate_2_5_covers_an_exploratory_role_scan_curve(tmp_path, planted):
    planted(tmp_path, _synthetic_small_run)
    _passing_parity(tmp_path)
    assert _gate_status("2", tmp_path, "2.5") == "PASS"
    last = TUNED_ROLES[-1]    # an earlier scan's new fit would leave the later scans unregistered: MISSING
    _set_loss(    # seed-1 minimum at the scan's lowest lr: monotone in the scanned role's lr
        tmp_path,
        lambda row: row["stage"] == "X" and row["arch"] == "llama" and row.get("scan_role") == last,
        lambda row: 1 + math.log2(row["role_lr"][last]) / 100,
    )
    for phase in ("xfinal", "xtransfer", "xtransfer-seeds"):    # the refit moves their recipes: they run again
        write_planted(tmp_path, sweep.generate("small", "X", phase, tmp_path / "runs"))
    assert _gate_status("2", tmp_path, "2.5") == "FAIL"


def test_gate_2_5_also_requires_the_seed_averaged_minimum_to_be_interior(tmp_path, planted):
    planted(tmp_path, _synthetic_small_run)
    _passing_parity(tmp_path)
    assert _gate_status("2", tmp_path, "2.5") == "PASS"
    def loss(row):    # seed 1: best at -8 (interior), a near-best edge at -9.5; seeds 2 and 3 are good only at that edge
        if row["seed"] > 1:
            return 1.0 if row["log2_lr"] == -9.5 else 10.0
        return {-8.0: 1.0, -9.5: 1.1}.get(row["log2_lr"], 5.0)

    _set_loss(
        tmp_path,
        lambda row: row["stage"] == "W" and row["arch"] == "llama" and row["arm"] == "engine" and row["width"] == 256,
        loss,
    )
    assert _gate_status("2", tmp_path, "2.5") == "FAIL"    # the seed-1 anchor is interior, the averaged minimum is the edge


def test_gate_2_3_counts_a_diverged_seed_as_infinite(tmp_path, planted):
    planted(tmp_path, _stage2_fixture)
    count = _counts(tmp_path)["llama"]
    _rewrite_arm(tmp_path, "engine", lambda seed: 0.5)
    _rewrite_arm(tmp_path, "tuned sp", lambda seed: 3.0 + seed / 10)
    _rewrite_target(tmp_path, "engine", 1, **DIVERGED)
    assert _gate_status("2", tmp_path, "2.3") == "FAIL"    # not MISSING: a diverged seed is a result
    collect.collect("2", tmp_path)
    summary = (tmp_path / "collect" / "2" / "summary.md").read_text()
    assert "- `T-" in summary.split("## Diverged runs")[1]
    assert "## Failed runs" not in summary
    seeds = sweep.confirmation_seeds(count)
    assert f"llama Engine vs tuned SP, seeds {seeds[0]}..{seeds[-1]}: FAIL: a diverged seed" in summary
    _rewrite_target(tmp_path, "tuned sp", 2, **DIVERGED)
    assert _gate_status("2", tmp_path, "2.3") == "FAIL"    # both diverged (different seeds, or the same: nan)
    _rewrite_target(tmp_path, "engine", 2, **DIVERGED)
    assert _gate_status("2", tmp_path, "2.3") == "FAIL"
    _rewrite_target(tmp_path, "engine", 2, test_loss=0.5, val_loss=1.0, diverged=None, finished=True)
    _rewrite_target(tmp_path, "engine", 1, test_loss=0.5, val_loss=1.0, diverged=None, finished=True)
    assert _gate_status("2", tmp_path, "2.3") == "PASS"    # only SP diverged


def _synthetic_small_run(root, engine_drift=0.0, noise=True):
    def save(stage, phase):
        configs = sweep.generate("small", stage, phase, root / "runs")
        write_planted(root, configs, engine_drift, noise)
        return configs

    for stage in ("W", "L", "D", "P"):
        for phase in ("grid", "extend", "seeds"):
            save(stage, phase)
    for stage in ("P", "W"):    # P's κ looks until the walk is done (gate 2.1's regret needs Δ), then W's later looks
        while looks := due_looks("small", stage, root / "runs"):
            write_planted(root, looks, engine_drift, noise)
    for stage, phase in (("T", "target"), ("T", "target-seeds"), ("T", "parity")):
        save(stage, phase)
    for role in TUNED_ROLES:
        assert {row["scan_role"] for row in save("X", "xroles")} == {role}
    for stage, phase in (("X", "xfinal"), ("X", "xtransfer"), ("X", "xtransfer-seeds"), ("XT", "xtarget")):
        save(stage, phase)


def test_no_x_config_duplicates_a_p_config(tmp_path, planted):
    planted(tmp_path, _synthetic_small_run)
    runs = tmp_path / "runs"
    everything = [
        c
        for stage, phase in (
            ("P", "grid"), ("X", "xroles"), ("X", "xfinal"), ("X", "xtransfer"), ("X", "xtransfer-seeds"), ("XT", "xtarget"),
        )
        for c in sweep.generate("small", stage, phase, runs)
    ]
    identities = [json.dumps({k: v for k, v in c.items() if k not in ("name", "stage")}, sort_keys=True) for c in everything]
    assert len(identities) == len(set(identities))
    x = [c for c in everything if c["stage"] == "X"]
    assert {c["arch"] for c in x} == {"llama", "deepseek"}
    assert all(c["role_lr"] for c in x)    # no global-grid X run: the global grid is P's
    rows = sweep._results(runs)
    for c in sweep.generate("small", "X", "xfinal", runs):
        assert c["log2_lr"] == sweep.proxy_lr(rows, c["arch"])    # P's optimum


def _averaged_best_moved(rows):
    """Landscape curves whose seed-averaged best point is not their seed-1 best."""
    curves = {}
    for row in rows:
        if row["stage"] in ("W", "L", "D", "P"):
            key = (row["stage"], row["arch"], row["arm"], row["width"], row["depth"], row["tokens"])
            curves.setdefault(key, {}).setdefault(row["log2_lr"], []).append(row)
    return [
        key for key, by_lr in curves.items()
        if min(by_lr, key=lambda lr: sum(map(analyze.measured_loss, by_lr[lr])) / len(by_lr[lr]))
        != analyze.best_lr([row for values in by_lr.values() for row in values])
    ]


def _check_fitted_optima_match_the_planted(root):
    """Every W curve's seed-averaged parabola optimum (gate 2.1's input) is the planted optimum: on the noise-free
    landscapes the loss is an exact quadratic, so the three-point fit recovers its vertex to float precision."""
    curves = {}
    for row in analyze.load_runs(root):
        if row["stage"] == "W":
            curves.setdefault((row["arch"], row["arm"], row["width"]), {}).setdefault(row["log2_lr"], []).append(row)
    assert curves
    for rows_by_lr in curves.values():
        xs = sorted(rows_by_lr)
        ys = [sum(map(analyze.measured_loss, rows_by_lr[x])) / len(rows_by_lr[x]) for x in xs]
        assert analyze.parabola_fit(xs, ys)[0] == pytest.approx(planted_optimum(rows_by_lr[xs[0]][0]), abs=1e-9)


def _anchored_statuses(root):
    """Gates 2.2 to 2.5, and 2.1's regret only as not MISSING (its noise may fail it, not this test's concern), which
    would mean the gates ran on an incomplete anchor."""
    assert _regret_status(root) != "MISSING"
    return [_gate_status("2", root, f"2.{i}") for i in range(2, 6)]


def test_gates_are_anchored_on_the_seed_1_best_point_where_the_seeds_ran(tmp_path, monkeypatch, planted):
    monkeypatch.setattr(verdicts, "DRIFT_LOOKS", (2,))    # few enough seeds for the fixture's noise to move a mean
    planted(tmp_path, _synthetic_small_run)
    _passing_parity(tmp_path)
    assert _averaged_best_moved(analyze.load_runs(tmp_path))    # the fixture's seed noise exercises the anchor
    assert _anchored_statuses(tmp_path) == ["PASS"] * 4
    for seed in (2, 3):    # seed-1 best -8; seeds 2 and 3 make -7.5 the averaged best, whose neighbour -7 has seed 1 only
        shape = {"stage": "W", "arch": "llama", "arm": "engine", "width": 256, "log2_lr": -7.5, "seed": seed}
        path = _run_dir(tmp_path, **shape) / "final.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "val_loss": 0.9}))
    assert _anchored_statuses(tmp_path) == ["PASS"] * 4


@pytest.mark.corpus
def test_stage2_analysis_dry_run_and_planted_drift(tmp_path):
    _synthetic_small_run(tmp_path, noise=False)    # the planted optima are exact only without seed noise
    _check_fitted_optima_match_the_planted(tmp_path)    # gate 2.1's inputs
    analyze.main(["--root", str(tmp_path), "--variant", "small"])
    output = collect.collect("2", tmp_path)
    assert _regret_status(tmp_path) == "PASS"
    with (tmp_path / "analysis" / "small" / "optima.csv").open() as stream:
        optima = list(csv.DictReader(stream))
    width_rows = [
        row for row in optima if row["stage"] == "W" and row["arch"] == "llama"
    ]
    engine = sorted(
        (int(row["width"]), float(row["log2_lr_optimum"]))
        for row in width_rows
        if row["arm"] == "engine"
    )
    sp = sorted(
        (int(row["width"]), float(row["log2_lr_optimum"]))
        for row in width_rows
        if row["arm"] == "sp"
    )
    assert [value for _, value in engine] == pytest.approx([-8, -8, -8, -8], abs=0.05)
    assert np.polyfit(np.log2([w for w, _ in engine]), [v for _, v in engine], 1)[0] == pytest.approx(0, abs=0.05)
    assert np.polyfit(np.log2([w for w, _ in sp]), [v for _, v in sp], 1)[0] == pytest.approx(-0.5, abs=0.05)
    analysis = tmp_path / "analysis" / "small"
    tuning = (analysis / "gates.md").read_text().split("Tuning GPU-hours:")[1]
    assert float(next(line for line in tuning.splitlines() if line.startswith("- llama engine")).split(": ")[1]) > 0
    results = (analysis / "gates.md").read_text().split("Tuning GPU-hours:")[0]
    for arch, count in sweep.seed_counts("small", tmp_path / "runs").items():
        for reference in ("tuned SP", "β control"):
            number = "2.3" if reference == "tuned SP" else "2.4"
            line = next(line for line in results.splitlines()
                        if line.startswith(f"- gate {number}: {arch} Engine vs {reference}"))
            seeds = sweep.confirmation_seeds(count)
            assert f"seeds {seeds[0]}..{seeds[-1]}: PASS: gap " in line and "90% interval [" in line and line.endswith("not worse by Δ: yes.")
    assert (analysis / "transfer.md").read_text().startswith("# Transfer")
    assert (analysis / "exploratory.md").read_text().startswith("# Exploratory")
    for arch in ("llama", "deepseek"):
        plots = list(output.glob(f"landscape-*-{arch}-*.png"))
        assert plots and all(path.stat().st_size > 0 for path in plots)

    # exact optima: at 0.05 octave per doubling the carried -8 stays every target grid's best; at 0.25 the best at 2048
    # is a step away (regret κ/4, eight times κh²/8)
    for name, drift, status in (("inside", 0.05, "PASS"), ("drifting", 0.25, "FAIL")):
        run = tmp_path / name
        _synthetic_small_run(run, engine_drift=drift, noise=False)
        assert _regret_status(run) == status


@pytest.mark.parametrize("engine,sp,status", [
    ([0.0] * 4, [0.0, -0.5, -1.0, -1.5], "PASS"),
    # the engine wanders and returns: its slope is 0, but the proxy's lr costs κ/2 octave² at 2048
    ([0.0, 1.0, 1.0, 0.0], [0.0, -0.5, -1.0, -1.5], "FAIL"),
    ([0.0] * 4, [0.0] * 4, "PASS"),                       # SP flat in width: reported, not in the verdict
])
def test_gate_21s_regret_part_reads_the_engine_alone(tmp_path, monkeypatch, engine, sp, status):
    def optimum(config, engine_drift=0.0):
        return -8 + (sp if config["arm"] == "sp" else engine)[int(math.log2(config["width"] / 256))]

    monkeypatch.setattr(release_fixtures, "planted_optimum", optimum)
    _synthetic_small_run(tmp_path, noise=False)
    assert _regret_status(tmp_path) == status


def _engine_seed_drift(root, drift):
    """The Engine's W seeds 2.. on exact parabolas (val and test loss) whose optimum drifts ``drift(seed)`` per doubling
    from -8; seed 1 keeps the fixture's fixed optimum, so the anchors and the carried lr stay at -8."""
    for field in ("val_loss", "test_loss"):
        _set_loss(root, lambda row: row["stage"] == "W" and row["arm"] == "engine" and row["seed"] > 1,
                  lambda row: 1 + release_fixtures.CURVATURE / 2 * (
                      row["log2_lr"] + 8 - drift(row["seed"]) * math.log2(row["width"] / 256)) ** 2, field)


def _carried_noise(root, size):
    """The carried lr's (-8, the planted optimum: loss 1) test loss at the regret's target widths, seeds 2..:
    1 + (−1)^seed · ``size``, so the paired differences keep their mean and spread by ``size``."""
    _set_loss(root, lambda row: (row["stage"] == "W" and row["arm"] == "engine" and row["seed"] > 1
                                 and row["log2_lr"] == -8.0 and row["width"] in analyze.target_widths(row["arch"])),
              lambda row: 1 + (-1) ** row["seed"] * size, "test_loss")


def test_gate_21_decides_on_the_compared_seeds_paired_regret(tmp_path, monkeypatch):
    """Two compared seeds: a drift of ½τ keeps -8 the best grid point at 2048 (PASS), 1.5τ moves the best a step away
    (regret ≈ 9Δ: FAIL), and a carried-lr spread of 2Δ leaves the 1-df bound above Δ although the mean regret is
    negative (FAIL)."""
    monkeypatch.setattr(verdicts, "DRIFT_LOOKS", (2,))
    _stage2_fixture(tmp_path)
    tau = min(analyze.drift_tolerance(arch) for arch in ("llama", "deepseek"))
    _engine_seed_drift(tmp_path, lambda seed: 0.5 * tau)
    assert _regret_status(tmp_path) == "PASS"
    _engine_seed_drift(tmp_path, lambda seed: 1.5 * tau)
    assert _regret_status(tmp_path) == "FAIL"
    _engine_seed_drift(tmp_path, lambda seed: 0.0)
    _carried_noise(tmp_path, 2 * _delta(tmp_path))
    assert _regret_status(tmp_path) == "FAIL"


def test_gate_21_runs_its_next_registered_look_where_a_look_does_not_decide(tmp_path, monkeypatch):
    """Looks (2, 6): a carried-lr spread of Δ leaves look 0's regret bound (1 df) above Δ, so look 1's seeds 4..7 are
    due for the Engine arms alone, on each width's block, and the gate waits for them (MISSING, not FAIL); look 1 shows
    the regret below Δ. A spread of 10Δ is not shown by the last look: FAIL."""
    monkeypatch.setattr(verdicts, "DRIFT_LOOKS", (2, 6))
    _stage2_fixture(tmp_path)
    delta = _delta(tmp_path)
    _carried_noise(tmp_path, delta)
    assert _regret_status(tmp_path) == "MISSING"
    assert "look 1 of 2 (6 seeds)" in (collect.collect("2", tmp_path) / "summary.md").read_text()
    due = due_looks("small", "W", tmp_path / "runs")
    blocks = {(row["arch"], row["width"]): set() for row in due}
    for row in analyze.load_runs(tmp_path):
        if row["stage"] == "W" and row["arm"] == "engine" and row["seed"] == 2:
            blocks.get((row["arch"], row["width"]), set()).add(row["log2_lr"])
    assert {row["arm"] for row in due} == {"engine"} and set(blocks) == {
        (arch, width) for arch in ("llama", "deepseek") for width in sweep.PROTOCOL["widths"]}
    assert sorted((row["arch"], row["width"], row["log2_lr"], row["seed"]) for row in due) == sorted(
        (arch, width, lr, seed) for (arch, width), lrs in blocks.items() for lr in lrs for seed in range(4, 8))
    write_planted(tmp_path, due, noise=False)
    _carried_noise(tmp_path, delta)
    assert _regret_status(tmp_path) == "PASS"
    assert not due_looks("small", "W", tmp_path / "runs")
    _carried_noise(tmp_path, 10 * delta)
    assert _regret_status(tmp_path) == "FAIL"
    assert "a regret not shown below Δ by the last look (6 seeds)" in (
        collect.collect("2", tmp_path) / "summary.md").read_text()


def test_gate_21_runs_the_carried_lr_where_seed_1_diverged_at_a_target_width(tmp_path, monkeypatch):
    """Seed 1 diverging at the carried lr -8 at Llama's d1024 cuts it from that width's block: the sweep runs the
    compared seeds there at -8 too, and the gate waits for them; their test loss decides."""
    monkeypatch.setattr(verdicts, "DRIFT_LOOKS", (2,))
    _stage2_fixture(tmp_path)
    _set_loss(tmp_path, lambda row: (row["stage"] == "W" and row["arch"] == "llama" and row["arm"] == "engine"
                                     and row["width"] == 1024 and row["log2_lr"] == -8.0 and row["seed"] == 1),
              lambda row: None)
    for row in analyze.load_runs(tmp_path):    # the compared seeds' runs at -8 are not in the cut block: remove them
        if row["stage"] == "W" and row["arch"] == "llama" and row["width"] == 1024 and row["log2_lr"] == -8.0:
            if row["arm"] == "engine" and row["seed"] > 1:
                shutil.rmtree(row["path"])
    assert analyze.carried_lr(analyze.load_runs(tmp_path), "llama") == -8.0
    regret = lambda: regret_part(gates.verdicts_of("small", collect_runs(tmp_path), tmp_path)["2.1"], "llama")
    assert regret() == "MISSING"
    due = [row for row in sweep.generate("small", "W", "seeds", tmp_path / "runs") if row["arm"] == "engine"
           and row["arch"] == "llama" and row["width"] == 1024 and row["log2_lr"] == -8.0]
    assert sorted(row["seed"] for row in due) == list(verdicts.drift_seeds(0))
    write_planted(tmp_path, due, noise=False)
    assert regret() == "PASS"
    _set_loss(tmp_path, lambda row: (row["stage"] == "W" and row["arch"] == "llama" and row["arm"] == "engine"
                                     and row["width"] == 1024 and row["log2_lr"] == -8.0 and row["seed"] == 2),
              lambda row: None, "test_loss")    # the carried lr diverges at a target seed: E L(c) = ∞
    monkeypatch.setattr(verdicts, "DRIFT_LOOKS", (2, 6))    # final at the look that sees it, later looks unrun
    walk = analyze.regret_walk(analyze.load_runs(tmp_path), "llama")
    assert (walk.status, walk.reason) == ("FAIL", "the carried lr diverged at a target width: [(1024, 2)]")
    shutil.rmtree(_run_dir(tmp_path, stage="W", arch="llama", arm="engine", width=2048, seed=3, log2_lr=-7.5))
    assert analyze.regret_walk(analyze.load_runs(tmp_path), "llama").status == "FAIL"    # a look incomplete: still FAIL
    shutil.rmtree(_run_dir(tmp_path, stage="W", arch="llama", arm="engine", width=2048, seed=1, log2_lr=-9.5))
    assert analyze.regret_walk(analyze.load_runs(tmp_path), "llama").status == "FAIL"    # another width's grid too


def test_gate_21_reports_sps_slope_and_its_difference_from_the_engines(tmp_path, monkeypatch):
    """Llama's SP compared seeds rising 0.1 per doubling against a flat Engine: neither SP's slope nor its difference is
    shown below 0, reported; the gate, the Engine's regret, passes."""
    monkeypatch.setattr(verdicts, "DRIFT_LOOKS", verdicts.DRIFT_LOOKS[:1])
    _stage2_fixture(tmp_path)
    _set_loss(tmp_path, lambda row: row["stage"] == "W" and row["arch"] == "llama" and row["arm"] == "sp" and row["seed"] > 1,
              lambda row: 1 + release_fixtures.CURVATURE / 2 * (
                  row["log2_lr"] + 10 - 0.1 * math.log2(row["width"] / 256)) ** 2)
    assert _regret_status(tmp_path) == "PASS"
    summary = (collect.collect("2", tmp_path) / "summary.md").read_text()
    slopes = summary.split("llama slopes (reported): ")[1]
    for name in ("sp slope +0.1", "sp − engine slope +0.1"):
        assert name in slopes and slopes.split(name)[1].split(";")[0].endswith("below 0 not shown")


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_gate_21_reports_an_engine_curve_without_interior_minimum(tmp_path, seed):
    """At the proxy width, seed 1 diverging next to its best (its block ends there) or the compared seeds' val loss
    monotone leaves the Engine's θ undetermined: the reported lines say why, and the regret, read at the target
    widths, passes."""
    _stage2_fixture(tmp_path)
    if seed == 1:
        _set_loss(tmp_path, lambda row: row["stage"] == "W" and row["arch"] == "llama" and row["arm"] == "engine"
                  and row["width"] == 512 and row["seed"] == 1 and row["log2_lr"] == -7.5, lambda row: None)
    else:
        _set_loss(tmp_path, lambda row: row["stage"] == "W" and row["arch"] == "llama" and row["arm"] == "engine"
                  and row["width"] == 512 and row["seed"] > 1, lambda row: 1 - row["log2_lr"] / 100)
    assert _regret_status(tmp_path) == "PASS"
    summary = (collect.collect("2", tmp_path) / "summary.md").read_text()
    assert ("transfer tolerance (reported): llama engine W d512: the seed-mean curve's interpolant has no interior "
            "minimum") in summary
    assert "llama slopes (reported): llama engine W d512: the seed-mean curve's" in summary


def test_gate_21_reads_a_compared_seeds_divergence_at_a_rival_as_an_infinite_expected_loss(tmp_path):
    """A compared seed diverging at a target width's top lr, far from the optimum -8: that rival's expected loss is
    infinite and drops out, the gate passes; a missing run elsewhere leaves the arm pending."""
    _stage2_fixture(tmp_path)
    for field in ("val_loss", "test_loss"):
        _set_loss(tmp_path, lambda row: (row["stage"] == "W" and row["arch"] == "llama" and row["arm"] == "engine"
                                         and row["width"] == 1024 and row["seed"] == 2 and row["log2_lr"] == -6.5),
                  lambda row: None, field)
    assert _regret_status(tmp_path) == "PASS"
    assert re.search(r"llama engine regret: [^;]*PASS[^;]*: carried log2 lr -8, look 0 of ",
                     (collect.collect("2", tmp_path) / "summary.md").read_text())
    (_run_dir(tmp_path, stage="W", arch="llama", arm="engine", width=2048, seed=3, log2_lr=-8.0) / "final.json").unlink()
    assert _regret_status(tmp_path) == "MISSING"


def test_calibration_applies_only_to_planned_stages(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    validation = [
        ("smoke", "tiny"), ("smoke", "gpuresume"), ("smoke", "smoke"), ("T", "parity"), ("requeue", "requeue"),
    ]

    def micros():
        return {
            phase: [(c["name"], c["micro_seqs"]) for c in sweep.generate("small", stage, phase, tmp_path / "absent")]
            for stage, phase in validation
        }

    before = micros()
    _write_bench_matrix(tmp_path)
    shape = sweep.shape_key(sweep.base_config("small", "W", "llama", "engine", 256, 8, -8, 1))
    benched = [
        path for path in (tmp_path / "runs").glob("*/final.json")
        if sweep.shape_key(json.loads(path.read_text())) == shape
    ]
    largest = max(benched, key=lambda path: json.loads(path.read_text())["micro_seqs"])
    row = json.loads(largest.read_text())
    largest.write_text(json.dumps({**row, "max_mem_gb": 89.0}))
    collect.collect("1b", tmp_path)
    calibrated = json.loads((tmp_path / "calibration" / "micro.json").read_text())["shapes"][shape]
    assert calibrated < row["micro_seqs"]
    assert micros() == before    # tiny, gpuresume, smoke, parity and requeue keep the micro-batch they were sized with
    grid = sweep.generate("small", "W", "grid", tmp_path / "absent")
    assert {c["micro_seqs"] for c in grid if sweep.shape_key(c) == shape} == {calibrated}
    collect.collect("1a", tmp_path)    # 1a after 1b must still gate


def test_requeue_run_is_sized_to_two_signal_slices(tmp_path):
    spec = sweep.PROTOCOL["requeue"]
    assert spec["slices"] == 2    # PROTOCOL Stage 1b: two slices' work, so two or three 20-min slices
    config = sweep.generate("small", "requeue", "requeue", tmp_path)[0]
    assert (config["nodes"], config["batch_seqs"]) == (2, 256)
    assert config["batch_seqs"] % (4 * config["nodes"] * config["micro_seqs"]) == 0
    rate = (
        sweep._assumed_mfu("llama", 1024) * sweep.PROTOCOL["peak_flops"] * 4 * config["nodes"]
        / sweep._flops_per_token("llama", 1024, 8, 1024, 50304, 0)
    )
    slice_seconds = (spec["minutes"] - spec["lead_minutes"]) * 60
    assert config["tokens"] / rate == pytest.approx(spec["slices"] * slice_seconds, rel=1e-3)
    assert slice_seconds < config["tokens"] / rate < 3 * slice_seconds    # requeues once at least, ends within three


def test_tuning_gpu_hours_follow_the_protocol_per_arm(tmp_path, monkeypatch):
    _write_data(tmp_path)
    monkeypatch.setattr(gates, "authorize", lambda config, root: None)    # tiny stand-ins for P/T/W runs: not gated here
    runs = [    # name, stage, arm, transfer_source
        ("p-sp", "P", "sp", ""), ("p-mup", "P", "mup", ""), ("p-engine", "P", "engine", ""),
        ("t-sp-grid", "T", "sp", ""), ("t-sp-seed", "T", "sp", ""), ("t-sp-transfer", "T", "sp", "proxy"),
        ("t-engine", "T", "engine", ""), ("w-sp", "W", "sp", ""),
    ]
    for name, stage, arm, transfer in runs:
        assert _run_trainer(tmp_path, name, stage=stage, arm=arm, transfer_source=transfer, tokens=3 * 8 * 128) == 0
    rows = [json.loads(path.read_text()) for path in (tmp_path / "runs").glob("*/final.json")]
    seconds = {row["name"]: row["gpu_seconds"] for row in rows}
    assert all(value > 0 for value in seconds.values())
    assert analyze.tuning_gpu_hours(rows) == pytest.approx({
        ("llama", "sp"): seconds["p-sp"] / 3600,
        ("llama", "mup"): seconds["p-mup"] / 3600,
        ("llama", "engine"): seconds["p-engine"] / 3600,
        ("llama", "sp-tuned"): (seconds["t-sp-grid"] + seconds["t-sp-seed"]) / 3600,
    })


def _tiny_gpt2(path, vocab, dim=24, seq=1024):
    from safetensors.torch import save_file

    generator = torch.Generator().manual_seed(0)
    state = {
        "wte.weight": torch.randn(vocab, dim, generator=generator),
        "wpe.weight": torch.randn(seq, dim, generator=generator) * 0.1,
        "ln_f.weight": torch.ones(dim),
        "ln_f.bias": torch.zeros(dim),
    }
    path.mkdir()
    save_file(state, str(path / "model.safetensors"))
    return state


def _gpt2_data(path, vocab, tokenizer="gpt2"):
    path.mkdir()
    tokens = torch.randint(0, vocab, (6 * 1024 + 500,), generator=torch.Generator().manual_seed(1))
    tokens[:2] = vocab - 1   # the highest ID is read as both input and target
    tokens.numpy().astype("<u2").tofile(path / "test.bin")
    entry = [{"file": "test.bin", "tokens": len(tokens), "sha256": ""}]
    (path / "manifest.json").write_text(
        json.dumps({"tokenizer": tokenizer, "dtype": "uint16", "splits": {"test": entry}})
    )
    return tokens


@pytest.fixture(scope="module")
def gpt2_parity_reference(tmp_path_factory):
    root = tmp_path_factory.mktemp("gpt2-parity")
    source, data = root / "source", root / "data"
    vocab = 257
    state = _tiny_gpt2(source, vocab)
    tokens = _gpt2_data(data, vocab)
    gpt2_reference.main(["--root", str(root), "--variant", "small", "--source", str(source), "--data", str(data)])
    assert not list(root.glob("gpt2_reference.json.*"))    # written atomically: no temporary left behind
    weight, positions = state["wte.weight"].double(), state["wpe.weight"].double()
    losses = []
    for start in range(0, 4 * 1024, 1024):
        inputs = tokens[start : start + 1024]
        targets = tokens[start + 1 : start + 1025]
        hidden = weight[inputs] + positions
        centered = hidden - hidden.mean(dim=-1, keepdim=True)
        # This checkpoint's final norm has unit gain and zero bias.
        normalized = centered / (centered.square().mean(dim=-1, keepdim=True) + 1e-5).sqrt()
        logits = normalized @ weight.T
        target_logits = (normalized * weight[targets]).sum(dim=-1)
        losses.append((logits.logsumexp(dim=-1) - target_logits).mean().item())
    return root / "gpt2_reference.json", statistics.mean(losses)


def _parity_run(root, test_loss, events, **changes):
    """A finished run of the registered parity config (`sweep.parity_config`), ``changes`` applied."""
    (parity,) = sweep.generate("small", "T", "parity", root / "runs")
    _write_run(root, {**parity, **changes, "test_loss": test_loss, "finished": True}, events)


@pytest.mark.parametrize("delta, status", [(-0.1, "PASS"), (0.1, "FAIL")])
def test_gpt2_reference_feeds_parity_gate(tmp_path, delta, status, gpt2_parity_reference):
    root = tmp_path
    path, expected = gpt2_parity_reference
    reference = json.loads(Path(shutil.copy(path, root)).read_text())
    # 6 windows exist, far fewer than final_eval_tokens asks for; the parity run (world 4) evaluates a multiple of 4
    assert reference == {"test_loss": pytest.approx(expected, rel=1e-5), "tokens": 4 * 1024,
                         "data": Shards(path.parent / "data", "test").identity}
    assert _gate_status("2", root, "2.2") == "MISSING"
    _parity_run(root, reference["test_loss"] + delta,
                [{"kind": "eval", "step": 100, "split": "test", "loss": 1.0, "tokens": reference["tokens"],
                  "data": reference["data"]}])
    assert _gate_status("2", root, "2.2") == status


@pytest.mark.parametrize("changes", [{"tokens": 10_000}, {"log2_lr": -10}, {"final_eval_tokens": 4096},
                                     {"nested_init": True}])
def test_parity_gate_reads_only_the_registered_recipe(tmp_path, monkeypatch, changes):
    """A parity run off the registered recipe (fewer tokens, another lr, other test windows, another init) is no
    evidence: 2.2 stays MISSING however low its loss, and `authorize` refuses its config while accepting the registered
    one."""
    (tmp_path / "gpt2_reference.json").write_text(json.dumps({"test_loss": 2.0, "tokens": 4096, "data": "test split"}))
    _parity_run(tmp_path, 1.0, [{"kind": "eval", "split": "test", "tokens": 4096, "data": "test split"}], **changes)
    assert _gate_status("2", tmp_path, "2.2") == "MISSING"
    (parity,) = sweep.generate("small", "T", "parity", tmp_path / "runs")
    _calibrate(tmp_path, [])
    monkeypatch.setattr(gates, "GATES", {number: dataclasses.replace(gate, pending=None)
                                         for number, gate in gates.GATES.items()})
    assert gates.authorize(parity, tmp_path) is None    # the registered parity run, once its stage may launch
    assert "is no registered parity run" in gates.authorize(_named({**parity, **changes}), tmp_path)


@pytest.mark.parametrize("events, reason", [
    ([{"kind": "eval", "split": "test", "tokens": 2048, "data": "test split"}],
     "evaluated 2048 test tokens of split test split, the reference 4096 of test split"),
    ([{"kind": "eval", "split": "test", "tokens": 4096, "data": "another split"}],
     "evaluated 4096 test tokens of split another split, the reference 4096 of test split"),
    ([{"kind": "eval", "split": "val", "tokens": 4096, "data": "test split"}], "no test eval record"),
    ([{"kind": "eval", "split": "test", "tokens": 4096}], "the parity eval record or the reference names no test split"),
])
def test_parity_gate_fails_unless_the_test_windows_are_the_references(tmp_path, events, reason):
    (tmp_path / "gpt2_reference.json").write_text(json.dumps({"test_loss": 2.0, "tokens": 4096, "data": "test split"}))
    _parity_run(tmp_path, 1.0, events)
    summary = (collect.collect("2", tmp_path) / "summary.md").read_text()
    line = next(line for line in summary.splitlines() if line.startswith("| 2.2 "))
    assert "**FAIL**" in line and reason in line


def test_parity_gate_fails_when_neither_record_names_its_split(tmp_path):
    """No split identity on the eval record nor on the reference: two absences never agree."""
    (tmp_path / "gpt2_reference.json").write_text(json.dumps({"test_loss": 2.0, "tokens": 4096}))
    _parity_run(tmp_path, 1.0, [{"kind": "eval", "split": "test", "tokens": 4096}])
    assert _gate_status("2", tmp_path, "2.2") == "FAIL"


def test_gpt2_reference_rejects_bad_inputs(tmp_path):
    source, data = tmp_path / "source", tmp_path / "data"
    source.mkdir()
    checkpoint = source / "model.safetensors"
    checkpoint.touch()
    _gpt2_data(data, vocab=257, tokenizer="bytes")
    with pytest.raises(ValueError, match="needs 'gpt2'"):
        gpt2_reference.evaluate(source, data, "small", torch.device("cpu"))
    checkpoint.unlink()
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        gpt2_reference.evaluate(source, data, "small", torch.device("cpu"))
    with pytest.raises(SystemExit):
        gpt2_reference.main(["--root", str(tmp_path), "--variant", "small", "--source", str(source)])    # --data is required


def test_a_duplicate_target_or_exploratory_seed_is_that_lines_error_not_a_crash(tmp_path, planted):
    planted(tmp_path, _synthetic_small_run)
    target = _run_dir(tmp_path, stage="T", arch="llama", arm="engine", seed=sweep.confirmation_seeds(1)[0],
                      transfer_source="", engine_hold_betas=False)
    shutil.copytree(target, tmp_path / "runs" / "duplicate-target")
    own = _run_dir(tmp_path, stage="X", arch="deepseek", transfer_source="own", seed=2)
    shutil.copytree(own, tmp_path / "runs" / "duplicate-own")
    analyze.main(["--root", str(tmp_path), "--variant", "small"])
    report = (tmp_path / "analysis" / "small" / "gates.md").read_text()
    assert f"- gate 2.3: llama target: FAIL: seed {sweep.confirmation_seeds(1)[0]} has two runs" in report
    assert "deepseek Engine vs tuned SP" in report
    assert "- own: seed 2 has two runs" in (tmp_path / "analysis" / "small" / "exploratory.md").read_text()


def test_missing_p_runs_print_pending_not_undetermined(tmp_path, planted):
    planted(tmp_path, _stage2_fixture)
    shutil.rmtree(_run_dir(tmp_path, stage="P", arch="llama", arm="engine", seed=1, log2_lr=sweep.PROTOCOL["centres"]["llama"]["engine"] - 1.0))
    analyze.main(["--root", str(tmp_path), "--variant", "small"])
    assert "- pending: llama has no tolerance yet" in (tmp_path / "analysis" / "small" / "gates.md").read_text()


def test_the_gate_table_is_closed():
    """Every gate's inputs are declared run sets, every stage decides and requires declared gates, and the collector
    titles exactly the table's gates."""
    assert all(name in gates.RUN_SETS for gate in gates.GATES.values() for name in gate.inputs)
    assert all(set(stage.decides) | set(stage.requires) <= set(gates.GATES) for stage in gates.STAGES.values())
    assert set(collect.CRITERIA) == set(gates.GATES)
    assert collect.STAGE_VARIANTS == {"2": "small", "3": "medium"}


def _passing_small_run(root):
    """The whole small ladder on exact W landscapes, with a passing parity run: every Stage 2 gate's inputs complete."""
    _synthetic_small_run(root, noise=False)
    _passing_parity(root)


def _statuses(root):
    """{gate: (status, its summary line)} of one `collect` of Stage 2."""
    summary = (collect.collect("2", root) / "summary.md").read_text()
    return {line[2:].split()[0]: (line.split("**")[1], line) for line in summary.splitlines() if line.startswith("| 2.")}


def test_collect_writes_no_verdict_whose_inputs_are_incomplete(tmp_path, planted, monkeypatch):
    """Walk the table from a passing Stage 2 (its not-yet-built step input stood in for): withholding each declared run
    set in turn turns exactly the gates declaring it MISSING, naming it, and leaves the others' PASS. Then on real runs:
    a required landscape curve cut to one recorded point turns 2.5 MISSING, and the step input back (pending cleared
    or not) holds 2.1 at MISSING whatever its regret says."""
    planted(tmp_path, _passing_small_run)
    cleared = {number: dataclasses.replace(gate, pending=None) for number, gate in gates.GATES.items()}
    monkeypatch.setattr(gates, "GATES", cleared)
    step = gates.RUN_SETS["step-conformance"]
    evidence = gates.Input(None, gates.Component("step conformance", "PASS", "every read and both controls"))
    monkeypatch.setitem(gates.RUN_SETS, "step-conformance", lambda runs, root, variant: evidence)
    assert {number: status for number, (status, _) in _statuses(tmp_path).items()} == dict.fromkeys(gates.GATES, "PASS")
    for name, complete in gates.RUN_SETS.items():
        monkeypatch.setitem(gates.RUN_SETS, name, lambda runs, root, variant, name=name: gates.Input(f"withheld {name}"))
        for number, (status, line) in _statuses(tmp_path).items():
            reads = name in gates.GATES[number].inputs
            assert (status, f"waiting: withheld {name}" in line) == (("MISSING", True) if reads else ("PASS", False))
        monkeypatch.setitem(gates.RUN_SETS, name, complete)
    curve = [row for row in analyze.load_runs(tmp_path) if row["stage"] == "L" and row["arch"] == "llama"
             and row["arm"] == "engine" and row["depth"] == 4]
    best = analyze.best_lr(curve)
    for row in curve:    # one recorded point left: present, but short of its registered grid
        if (row["seed"], row["log2_lr"]) != (1, best):
            shutil.rmtree(row["path"])
    found = _statuses(tmp_path)
    assert found["2.5"][0] == "MISSING" and "L llama engine L4: a registered seed-1 point" in found["2.5"][1]
    monkeypatch.setitem(gates.RUN_SETS, "step-conformance", step)
    assert _statuses(tmp_path)["2.1"][0] == "MISSING" and _regret_status(tmp_path) == "PASS"


def collected(root, statuses):
    """Stage 2 collected with ``statuses`` ({gate: status}): its summary and the verdicts `gates.launch` reads."""
    output = root / "collect" / "2"
    output.mkdir(parents=True, exist_ok=True)
    rows = {number: gates.row(f"{number} x", "y", status) for number, status in statuses.items()}
    (output / "summary.md").write_text("".join(f"{row}\n" for row in rows.values()))
    (output / gates.VERDICTS).write_text(json.dumps({
        "inputs": gates.stage_inputs(root, "small"),
        "gates": {number: {"status": statuses[number], "row": row} for number, row in rows.items()}}))
    return rows


def test_launch_follows_the_gate_table(tmp_path, monkeypatch):
    """A stage deciding a gate with a pending input does not launch; medium needs every Stage 2 verdict passed (2.4's
    FLAG only once accepted for that very row) and its approval, read from the persisted verdicts, not the summary;
    every stage needs Stage 1b's current calibration."""
    calibration = tmp_path / "calibration" / "micro.json"
    assert gates.launch("small", tmp_path) == (f"no current {calibration}: run bash experiments/release/slurm/stage1b.sh, "
                                               "then collect --stage 1b")
    _calibrate(tmp_path, [])
    assert gates.launch("small", tmp_path) == f"no launch: gate 2.1: {gates.STEP_PENDING}"
    monkeypatch.setattr(gates, "GATES", {number: dataclasses.replace(gate, pending=None)
                                         for number, gate in gates.GATES.items()})
    assert gates.launch("small", tmp_path) is None
    assert gates.launch("medium", tmp_path) == f"Stage 3 requires {tmp_path / 'collect' / '2' / gates.VERDICTS}"
    rows = collected(tmp_path, {**dict.fromkeys(gates.STAGE_GATES, "PASS"), "2.4": "FLAG"})
    assert "not ['2.4']" in gates.launch("medium", tmp_path)
    (tmp_path / "ACCEPT_2.4").write_text(rows["2.4"] + "\n")
    approve = gates.stage_inputs(tmp_path, "small")
    assert gates.launch("medium", tmp_path) == ("Stage 3 requires explicit approval of Stage 2's current verdicts: "
                                                f"printf '{approve}' > {tmp_path / 'GO_MEDIUM'}")
    (tmp_path / "GO_MEDIUM").write_text(approve)
    assert gates.launch("medium", tmp_path) is None
    (tmp_path / "collect" / "2" / "summary.md").write_text("")    # the summary is a report: launch does not read it
    assert gates.launch("medium", tmp_path) is None
    collected(tmp_path, {**dict.fromkeys(gates.STAGE_GATES, "PASS"), "2.4": "FLAG", "2.3": "MISSING"})
    assert "not ['2.3']" in gates.launch("medium", tmp_path)


def test_sweep_and_train_refuse_stage_2_runs_the_gate_table_does_not_allow(tmp_path, monkeypatch):
    """With gate 2.1's input not built, a standalone sweep writes no Stage 2 task list (the parity run's included) and
    the trainer refuses a Stage 2 config before creating its run; Stage 1's phases are not gated."""
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _calibrate(tmp_path, sweep.generate("small", "W", "grid", tmp_path / "runs"))
    with pytest.raises(SystemExit, match="no W grid task list: no launch: gate 2.1"):
        sweep.main(["--variant", "small", "--stage", "W", "--phase", "grid"])
    assert not (tmp_path / "configs").exists()
    sweep.main(["--variant", "small", "--stage", "smoke", "--phase", "tiny"])    # Stage 1a
    config = _named(sweep.base_config("small", "W", "llama", "engine", 256, 8, -8.0, 2))
    path = tmp_path / "w.json"
    path.write_text(json.dumps(config))
    with pytest.raises(SystemExit, match="no training: no launch: gate 2.1"):
        train_main(path)
    assert not (tmp_path / "runs" / config["name"]).exists()
    with pytest.raises(SystemExit, match="no T parity task list: no launch: gate 2.1"):    # gate 2.2's run too
        sweep.main(["--variant", "small", "--stage", "T", "--phase", "parity"])


def test_analyze_labels_the_lines_of_an_incomplete_gate_diagnostic(tmp_path, planted, monkeypatch):
    """A β-control seed missing leaves 2.4's inputs incomplete: every 2.4 line in gates.md is a diagnostic (the complete
    architecture's too: its "matches: yes" is no verdict), 2.3's are verdicts."""
    planted(tmp_path, _stage2_fixture)
    monkeypatch.setattr(analyze, "plot_landscapes", lambda _rows, _output: None)
    count = _counts(tmp_path)["llama"]
    (_run_dir(tmp_path, stage="T", arch="llama", arm="engine", seed=sweep.confirmation_seeds(count)[-1], engine_hold_betas=True)
     / "final.json").unlink()
    analyze.main(["--root", str(tmp_path), "--variant", "small"])
    lines = (tmp_path / "analysis" / "small" / "gates.md").read_text().splitlines()
    control = [line for line in lines if "Engine vs β control" in line]
    tuned = [line for line in lines if "Engine vs tuned SP" in line]
    assert len(control) == len(tuned) == 2    # one per architecture
    assert all(line.startswith("- diagnostic, gate 2.4 incomplete: ") for line in control)
    assert "seeds not all reported" in control[0] and "matches: yes" in control[1]    # llama waits, deepseek's is in
    assert all(line.startswith("- gate 2.3: ") and line.endswith("not worse by Δ: yes.") for line in tuned)


@pytest.mark.parametrize("stage", ["W", "L", "P", "D"])
def test_the_landscapes_registered_grids_are_the_generated_ones(tmp_path, stage):
    """Gate 2.5's registered seed-1 grid of each landscape curve is what the grid phase generates for it."""
    generated = collections.defaultdict(set)
    for config in sweep.generate("small", stage, "grid", tmp_path):
        generated[config["arch"], config["arm"]].add(config["log2_lr"])
    registered = collections.defaultdict(set)
    for curve in gates._required([], "small"):
        if curve.label.startswith(f"{stage} "):
            registered[tuple(curve.label.split()[1:3])] |= set(curve.first([])[0])
    assert generated and generated == registered


def test_the_target_landscapes_registered_grid_is_the_generated_one(tmp_path, planted):
    planted(tmp_path, _stage2_fixture)
    runs = analyze.load_runs(tmp_path)
    for arch in gates.ARCHS:
        generated = {row["log2_lr"] for row in runs if row["stage"] == "T" and row["arch"] == arch
                     and row["arm"] == "sp" and row["seed"] == 1 and not row["transfer_source"]}
        (curve,) = [curve for curve in gates._required(runs, "small") if curve.label == f"T {arch} tuned sp"]
        assert generated == set(curve.first(runs)[0])


def test_a_rival_finishing_with_c_on_fewer_than_two_seeds_blocks_the_regret(tmp_path, monkeypatch):
    """Two compared seeds; a d1024 rival diverging on one of them leaves one jointly finished pair: the width's bound is
    infinite and the walk fails naming the width (a pass needs every rival read on at least 2 seeds)."""
    monkeypatch.setattr(verdicts, "DRIFT_LOOKS", (2,))
    _stage2_fixture(tmp_path)
    assert analyze.regret_walk(analyze.load_runs(tmp_path), "llama").status == "PASS"
    _set_loss(tmp_path, lambda row: (row["stage"] == "W" and row["arch"] == "llama" and row["arm"] == "engine"
                                     and row["width"] == 1024 and row["log2_lr"] == -9.5 and row["seed"] == 2),
              lambda row: None, "test_loss")
    walk = analyze.regret_walk(analyze.load_runs(tmp_path), "llama")
    assert walk.status == "FAIL" and walk.reason.endswith("at d[1024] a rival finished with c on fewer than 2 seeds")


def _withhold_p_run(root):
    """Delete one of P's Engine anchor runs: Δ is pending."""
    rows = analyze.load_runs(root)
    anchor = analyze.anchor(rows, "llama", "engine")[0]
    (victim,) = [row for row in rows if row["stage"] == "P" and row["arch"] == "llama" and row["arm"] == "engine"
                 and row["seed"] == 2 and row["log2_lr"] == anchor[1]]
    shutil.rmtree(victim["path"])


def test_a_carried_divergence_is_decisive_before_delta(tmp_path, monkeypatch):
    """With Δ pending (a P run withheld), a recorded carried divergence still fails the regret component; gate 2.1
    stays MISSING (its step input) and shows that FAIL. A W run with no outcome (a crash) leaves its point pending."""
    monkeypatch.setattr(verdicts, "DRIFT_LOOKS", (2,))
    _stage2_fixture(tmp_path)
    _withhold_p_run(tmp_path)
    assert _regret_status(tmp_path) == "MISSING"
    carried = {"stage": "W", "arch": "llama", "arm": "engine", "width": 1024, "log2_lr": -8.0, "seed": 2}
    path = _run_dir(tmp_path, **carried) / "final.json"
    saved = path.read_text()
    path.write_text(json.dumps({**json.loads(saved), "finished": False, "diverged": None, "test_loss": None}))
    assert _regret_status(tmp_path) == "MISSING"    # a crash is no divergence
    path.write_text(json.dumps({**json.loads(saved), **DIVERGED}))
    found = gates.verdicts_of("small", collect_runs(tmp_path), tmp_path)["2.1"]
    assert found.status == "MISSING" and regret_part(found, "llama") == "FAIL"
    assert "llama engine regret: diagnostic FAIL, gate incomplete: the carried lr diverged" in (
        collect.collect("2", tmp_path) / "summary.md").read_text()


def test_gate_21_fails_on_failed_step_evidence_whatever_the_regret(tmp_path, planted, monkeypatch):
    """Once step evidence replaces the pending input, a failed read or planted control fails 2.1 although its regret
    passes; passing evidence passes it."""
    planted(tmp_path, _stage2_fixture)
    monkeypatch.setattr(gates, "GATES", {number: dataclasses.replace(gate, pending=None)
                                         for number, gate in gates.GATES.items()})
    for status in ("FAIL", "PASS"):
        evidence = gates.Component("step conformance", status, "the +¼ control did not fire" if status == "FAIL" else "")
        monkeypatch.setitem(gates.RUN_SETS, "step-conformance", lambda runs, root, variant: gates.Input(None, evidence))
        found = gates.verdicts_of("small", collect_runs(tmp_path), tmp_path)["2.1"]
        assert regret_part(found) == "PASS" and found.status == status


def test_gate_22_waits_for_a_parity_run_with_an_outcome(tmp_path, planted):
    planted(tmp_path, _stage2_fixture)
    assert _gate_status("2", tmp_path, "2.2") == "PASS"
    (parity,) = [row for row in analyze.load_runs(tmp_path) if row["stage"] == "parity"]
    path = parity["path"] / "final.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "finished": False}))    # a crash: no outcome
    assert _gate_status("2", tmp_path, "2.2") == "MISSING"


def test_a_missing_gates_row_qualifies_its_components(tmp_path, planted):
    """With 2.4's input incomplete, collect's row marks the other architecture's complete comparison diagnostic, never
    an unqualified "matches: yes"."""
    planted(tmp_path, _stage2_fixture)
    count = _counts(tmp_path)["llama"]
    (_run_dir(tmp_path, stage="T", arch="llama", arm="engine", seed=sweep.confirmation_seeds(count)[-1], engine_hold_betas=True)
     / "final.json").unlink()
    status, line = _statuses(tmp_path)["2.4"]
    assert status == "MISSING" and "matches: yes" in line
    for part in line.split("; deepseek Engine vs β control")[1:]:
        assert part.split(": ")[1] == "diagnostic PASS, gate incomplete"


@pytest.mark.parametrize("case", ["retuned grid gone", "β control poisoned", "an off-grid row"])
def test_gate_25_reads_the_registered_curves_only(tmp_path, planted, monkeypatch, case):
    """From a passing Stage 2: the whole retuned Engine target grid removed leaves 2.5 MISSING; the β control's losses
    at P's lr do not pool into the Engine's curve (2.5 stays PASS); a row off tuned SP's registered grid beyond an edge
    minimum does not make it interior (2.5 FAILs)."""
    planted(tmp_path, _passing_small_run)
    monkeypatch.setattr(gates, "GATES", {number: dataclasses.replace(gate, pending=None)
                                         for number, gate in gates.GATES.items()})
    assert _statuses(tmp_path)["2.5"][0] == "PASS"
    rows = [row for row in analyze.load_runs(tmp_path) if row["stage"] == "T" and row["arch"] == "llama"]
    if case == "retuned grid gone":
        for row in rows:
            if analyze.target_arm(row) == "engine" and row["seed"] == 1:
                shutil.rmtree(row["path"])
        expected = "MISSING"
    elif case == "β control poisoned":
        _set_loss(tmp_path, lambda row: row["stage"] == "T" and row.get("engine_hold_betas"), lambda row: None)
        expected = "PASS"
    else:
        tuned = [row for row in rows if analyze.target_arm(row) == "tuned sp" and row["seed"] == 1]
        grid = sorted(row["log2_lr"] for row in tuned)
        _set_loss(tmp_path, lambda row: row["stage"] == "T" and row["arch"] == "llama" and row["arm"] == "sp"
                  and not row["transfer_source"], lambda row: 1 + (row["log2_lr"] - grid[0]) ** 2)    # edge minimum
        count = _counts(tmp_path)["llama"]
        for seed, lr, loss in [*((seed, grid[0], 1.0) for seed in sweep.confirmation_seeds(count)), (1, grid[0] - 0.5, 2.0)]:
            config = {**tuned[0]["config"], "seed": seed, "log2_lr": lr}
            write_run(tmp_path, {**config, "name": sweep.run_name(config)}, finished=True, val_loss=loss, test_loss=loss)
        expected = "FAIL"
    assert _statuses(tmp_path)["2.5"][0] == expected


def _clear_pending(monkeypatch):
    monkeypatch.setattr(gates, "GATES", {number: dataclasses.replace(gate, pending=None)
                                         for number, gate in gates.GATES.items()})


def _rerun(root, row, **result):
    """A second run of ``row``'s config under another name, with ``result``."""
    write_run(root, {**row["config"], "name": row["name"] + "-again"}, finished=True, **result)


def test_a_role_scan_pools_only_its_registered_points(tmp_path, planted, monkeypatch):
    """A seed-1 run scanning the second role with the first role at another multiplier than its fit is no point of the
    second scan: neither its fit nor gate 2.5 reads it, though its loss would make the scan's minimum an edge."""
    planted(tmp_path, _passing_small_run)
    _clear_pending(monkeypatch)
    rows = collect_runs(tmp_path)
    fitted = sweep.fitted_role_lrs(rows, "llama")
    first, second = TUNED_ROLES[:2]
    (edge,) = [row for row in rows if row["stage"] == "X" and row["arch"] == "llama" and row.get("scan_role") == second
               and row["role_lr"][second] == 2.0 ** sweep.ROLE_OCTAVES[0]]
    stray = {**edge["config"], "role_lr": {first: 4 * fitted[first], second: edge["role_lr"][second]}}
    write_run(tmp_path, {**stray, "name": sweep.run_name(stray) + "-stray"}, finished=True, val_loss=0.0, test_loss=0.0)
    assert sweep.fitted_role_lrs(collect_runs(tmp_path), "llama") == fitted
    assert _statuses(tmp_path)["2.5"][0] == "PASS"


def test_off_grid_w_rows_move_neither_the_target_grid_nor_the_regret(tmp_path, planted, monkeypatch):
    """Seed-1 W runs beyond each curve's registered grid and extension, at a loss below every registered point's, leave
    tuned SP's target grid, gate 2.1's blocks and its regret walk as they were."""
    planted(tmp_path, _passing_small_run)
    _clear_pending(monkeypatch)
    rows = collect_runs(tmp_path)
    before = sweep.target_grid(rows, "llama", "tuned sp", "small"), analyze.regret_walk(rows, "llama")
    for row in rows:
        if row["stage"] == "W" and row["arch"] == "llama" and row["seed"] == 1 and row["log2_lr"] == max(
                r["log2_lr"] for r in rows if r["stage"] == "W" and r["arch"] == "llama" and r["arm"] == row["arm"]
                and r["width"] == row["width"]):
            stray = {**row["config"], "log2_lr": row["log2_lr"] + 2}
            write_run(tmp_path, {**stray, "name": sweep.run_name(stray)}, finished=True, val_loss=0.0, test_loss=0.0,
                      nonembedding_params=row["nonembedding_params"])
    rows = collect_runs(tmp_path)
    assert (sweep.target_grid(rows, "llama", "tuned sp", "small"), analyze.regret_walk(rows, "llama")) == before


def _stray(root, row, **changes):
    """A finished run of ``row``'s config with ``changes`` (named apart), at val and test loss 0: as good as any."""
    config = {**row["config"], **changes}
    write_run(root, {**config, "name": sweep.run_name(config) + "-stray"}, finished=True, val_loss=0.0, test_loss=0.0,
              nonembedding_params=row.get("nonembedding_params"))


def test_unregistered_p_and_w_rows_move_no_anchor_lr_block_or_count(tmp_path, planted, monkeypatch):
    """Off-grid seed-1 P runs, W runs off their curve's recipe (the β control's held betas, another final_eval_tokens)
    and a partial W SP width leave P's anchor, lr, Δ and n, gate 2.1's blocks and walk as they were; a W SP width with
    no curve leaves tuned SP's target grid undetermined, not fitted from the rest."""
    planted(tmp_path, _passing_small_run)
    _clear_pending(monkeypatch)
    rows = collect_runs(tmp_path)
    before = ([analyze.anchor(rows, arch, "engine")[0] for arch in sweep.ARCHS], [sweep.proxy_lr(rows, arch) for arch in sweep.ARCHS],
              [analyze.arch_design(rows, arch) for arch in sweep.ARCHS], analyze.regret_walk(rows, "llama"))
    for row in rows:
        if row["stage"] == "P" and row["seed"] == 1 and row["log2_lr"] == max(
                r["log2_lr"] for r in rows if r["stage"] == "P" and r["arch"] == row["arch"] and r["arm"] == row["arm"]):
            _stray(tmp_path, row, log2_lr=row["log2_lr"] + 2)
        if row["stage"] == "W" and row["arch"] == "llama" and row["arm"] == "engine" and row["seed"] in (1, 2):
            _stray(tmp_path, row, engine_hold_betas=True)
            _stray(tmp_path, row, final_eval_tokens=4096)
    rows = collect_runs(tmp_path)
    assert ([analyze.anchor(rows, arch, "engine")[0] for arch in sweep.ARCHS], [sweep.proxy_lr(rows, arch) for arch in sweep.ARCHS],
            [analyze.arch_design(rows, arch) for arch in sweep.ARCHS], analyze.regret_walk(rows, "llama")) == before
    for row in rows:
        if row["stage"] == "W" and row["arch"] == "llama" and row["arm"] == "sp" and row["width"] == 2048:
            shutil.rmtree(row["path"])
    with pytest.raises(ValueError, match="width 2048: .*seed 1's registered points are not all terminal"):
        sweep.target_grid(collect_runs(tmp_path), "llama", "tuned sp", "small")


def test_each_later_w_look_is_its_own_phase(tmp_path, planted, monkeypatch):
    """Look k is phase w-seeds-k, registered once an architecture's walk has reached it: with Llama due at look 1 and
    DeepSeek at look 2, phase 1 holds both (DeepSeek's already run), phase 2 DeepSeek's alone."""
    planted(tmp_path, _stage2_fixture)
    looks = {"llama": 1, "deepseek": 2}
    monkeypatch.setattr(analyze, "regret_walk",
                        lambda rows, arch: analyze.RegretWalk("MISSING", looks[arch], "due", None, None))
    for look in (1, 2):
        due = sweep.generate("small", "W", f"w-seeds-{look}", tmp_path / "runs")
        assert {c["arch"] for c in due} == {arch for arch, k in looks.items() if k >= look}
        assert {c["seed"] for c in due} == set(verdicts.drift_seeds(look)[verdicts.DRIFT_LOOKS[look - 1]:])


def test_gate_24_reads_only_the_registered_beta_control(tmp_path, planted, monkeypatch):
    """β-control runs at another lr than P's (P's optimum moved since they ran) are no evidence: with the registered
    control gone, 2.4 is MISSING however good they look."""
    planted(tmp_path, _stage2_fixture)
    _clear_pending(monkeypatch)
    for row in analyze.load_runs(tmp_path):
        if row["stage"] == "T" and row["engine_hold_betas"]:
            _stray(tmp_path, row, log2_lr=row["log2_lr"] + 0.5)
            shutil.rmtree(row["path"])
    assert _statuses(tmp_path)["2.4"][0] == "MISSING"


def test_gate_25_counts_duplicates_among_registered_runs_only(tmp_path, planted, monkeypatch):
    """Two runs of one unregistered recipe (an off-grid W lr) leave 2.5 PASS; two of a registered one FAIL it."""
    planted(tmp_path, _passing_small_run)
    _clear_pending(monkeypatch)
    (row, *_) = [row for row in collect_runs(tmp_path) if row["stage"] == "W" and row["seed"] == 1]
    for copy in ("-a", "-b"):
        config = {**row["config"], "log2_lr": row["log2_lr"] + 5}
        write_run(tmp_path, {**config, "name": sweep.run_name(config) + copy}, finished=True, val_loss=1.0, test_loss=1.0)
    assert _statuses(tmp_path)["2.5"][0] == "PASS"
    _rerun(tmp_path, row, val_loss=row["val_loss"], test_loss=row["test_loss"])
    status, line = _statuses(tmp_path)["2.5"]
    assert status == "FAIL" and "two terminal runs of one recipe" in line


@pytest.mark.parametrize("case", ["grid diverged", "neighbour diverged"])
def test_gate_25_fails_a_w_curve_that_diverged_without_waiting(tmp_path, planted, monkeypatch, case):
    """A W Engine curve whose whole seed-1 grid diverged, or whose seed-1 neighbour of its best diverged (so the seeds
    phase, on seed 1's finite block, never runs seeds there): collect writes 2.5 FAIL, neither raising nor waiting for
    seeds no phase schedules."""
    planted(tmp_path, _passing_small_run)
    _clear_pending(monkeypatch)
    curve = [row for row in collect_runs(tmp_path) if row["stage"] == "W" and row["arch"] == "llama"
             and row["arm"] == "engine" and row["width"] == 256]
    best = analyze.best_lr(curve)
    if case == "grid diverged":
        hit = {row["log2_lr"] for row in curve}
    else:
        hit = {best + verdicts.STEP}
        for row in curve:
            if row["log2_lr"] in hit and row["seed"] > 1:
                shutil.rmtree(row["path"])
    for row in curve:
        if row["log2_lr"] in hit and row["seed"] == 1:
            path = row["path"] / "final.json"
            path.write_text(json.dumps({**json.loads(path.read_text()), "finished": False, "diverged": 7,
                                        "val_loss": None, "test_loss": None}))
    assert _statuses(tmp_path)["2.5"][0] == "FAIL"


def _diverge(row):
    path = row["path"] / "final.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "finished": False, "diverged": 7, "val_loss": None,
                                "test_loss": None}))


def test_gate_25_reads_every_registered_w_look(tmp_path, planted, monkeypatch):
    """Llama's walk due at look 1: 2.5 waits for that look's new Engine W seeds; with them in it passes, and one of
    them diverging next to seed 1's best fails it, although the seeds phase's points alone are stable."""
    planted(tmp_path, _passing_small_run)
    _clear_pending(monkeypatch)
    monkeypatch.setattr(analyze, "regret_walk", lambda rows, arch: analyze.RegretWalk(
        "MISSING", 1 if arch == "llama" else 0, "due", None, None))
    assert _statuses(tmp_path)["2.5"][0] == "MISSING"
    later = due_looks("small", "W", tmp_path / "runs")
    assert later and {(c["arch"], c["arm"]) for c in later} == {("llama", "engine")}
    write_planted(tmp_path, later, noise=False)
    assert _statuses(tmp_path)["2.5"][0] == "PASS"
    curve = [row for row in collect_runs(tmp_path) if row["stage"] == "W" and row["arch"] == "llama"
             and row["arm"] == "engine" and row["width"] == 256 and row["seed"] == 1]
    neighbour = analyze.best_lr(curve) + verdicts.STEP
    names = {c["name"] for c in later if c["width"] == 256 and c["log2_lr"] == neighbour}
    assert names
    for row in collect_runs(tmp_path):
        if row["name"] in names:
            _diverge(row)
    assert _statuses(tmp_path)["2.5"][0] == "FAIL"


def _no_anchor(rows, arch, arm):
    raise ValueError("seed 1's best is a grid edge")


def test_a_later_look_registers_only_on_its_own_stage_and_never_without_an_anchor(tmp_path, planted, monkeypatch):
    """With both walks due at look 1: W's look registers nothing on P and κ's nothing on W; a P Engine curve with no
    anchor registers no κ point, so its follow-ups stay the seeds phase's and gate 2.5 judges the curve, not waits."""
    planted(tmp_path, _passing_small_run)
    rows = collect_runs(tmp_path)
    monkeypatch.setattr(analyze, "regret_walk", lambda rows, arch: analyze.RegretWalk("MISSING", 1, "due", None, None))
    monkeypatch.setattr(analyze, "kappa_walk", lambda rows, arch: verdicts.Walk(None, None, 0, 0, 1, None))
    assert {c["stage"] for c in sweep.phase_configs("small", "W", "w-seeds-1", rows)} == {"W"}
    assert {c["stage"] for c in sweep.phase_configs("small", "P", "kappa-seeds-1", rows)} == {"P"}
    assert sweep.phase_configs("small", "P", "w-seeds-1", rows) == []
    assert sweep.phase_configs("small", "W", "kappa-seeds-1", rows) == []
    seeds = sweep.look_points({}, rows, "P", "llama", "engine", 0)
    assert sweep.registered_points(rows, "P", "llama", "engine") > seeds
    monkeypatch.setattr(analyze, "anchor", _no_anchor)
    assert sweep.registered_points(rows, "P", "llama", "engine") == seeds


def _retry(root, row, **result):
    """A second run of ``row``'s recipe under another execution setting (compile flipped): its own content name."""
    config = {**row["config"], "compile": not row["config"]["compile"]}
    write_run(root, {**config, "name": sweep.run_name(config)}, nonembedding_params=row.get("nonembedding_params"),
              **result)


def test_a_retried_run_at_a_reached_w_look_keeps_that_look_and_fails_gate_25(tmp_path, planted, monkeypatch):
    """Looks (2, 6) and the real regret walk: a carried-lr spread of Δ leaves look 0 inconclusive, so look 1 is
    reached; 2.5 waits for its runs, then passes. A diverged retry of a look-1 run beside seed 1's best at a target
    width fails the walk at look 1, not look 0, so 2.5 still reads look 1 and fails on the two outcomes of one point."""
    monkeypatch.setattr(verdicts, "DRIFT_LOOKS", (2, 6))
    planted(tmp_path, _passing_small_run)
    _clear_pending(monkeypatch)
    delta = _delta(tmp_path)
    _carried_noise(tmp_path, delta)
    assert _statuses(tmp_path)["2.5"][0] == "MISSING"
    later = due_looks("small", "W", tmp_path / "runs")
    write_planted(tmp_path, later, noise=False)
    _carried_noise(tmp_path, delta)
    assert _statuses(tmp_path)["2.5"][0] == "PASS"
    assert analyze.regret_walk(collect_runs(tmp_path), "llama")[:2] == ("PASS", 1)
    width = analyze.target_widths("llama")[0]
    rows = collect_runs(tmp_path)
    seed_1 = [row for row in rows if row["stage"] == "W" and row["arch"] == "llama" and row["arm"] == "engine"
              and row["width"] == width and row["seed"] == 1]
    neighbour = analyze.best_lr(seed_1) + verdicts.STEP
    names = {c["name"] for c in later if c["arch"] == "llama" and c["width"] == width and c["log2_lr"] == neighbour}
    (row, *_) = [row for row in rows if row["name"] in names]
    _retry(tmp_path, row, finished=False, diverged=7, val_loss=None, test_loss=None)
    walk = analyze.regret_walk(collect_runs(tmp_path), "llama")
    assert (walk.status, walk.look) == ("FAIL", 1) and "two runs" in walk.reason
    status, line = _statuses(tmp_path)["2.5"]
    assert status == "FAIL" and "two terminal runs of one recipe" in line


@pytest.mark.parametrize("seed", [1, 2])
def test_tuned_sp_refuses_two_outcomes_of_one_registered_w_sp_point(tmp_path, planted, seed):
    """A retry of a registered W SP run (seed 1's grid, or a follow-up) at a better loss would move tuned SP's centre:
    the fit refuses the curve instead of averaging both."""
    planted(tmp_path, _passing_small_run)
    assert sweep.target_grid(collect_runs(tmp_path), "llama", "tuned sp", "small")
    (row, *_) = [row for row in collect_runs(tmp_path) if row["stage"] == "W" and row["arch"] == "llama"
                 and row["arm"] == "sp" and row["width"] == 256 and row["seed"] == seed]
    _retry(tmp_path, row, finished=True, val_loss=0.0, test_loss=0.0)
    with pytest.raises(ValueError, match="width 256: a registered point has two terminal runs"):
        sweep.target_grid(collect_runs(tmp_path), "llama", "tuned sp", "small")


def test_tuned_sp_waits_for_every_registered_w_sp_follow_up(tmp_path, planted):
    """One registered W SP follow-up without an outcome (a crashed seed-2 run) leaves tuned SP's target grid
    undetermined: Llama's T registration (what authorize admits) loses every tuned SP run it held before."""
    planted(tmp_path, _passing_small_run)

    def tuned():
        return {sweep.recipe_id(c) for c in sweep.registered_configs("small", "T", collect_runs(tmp_path))
                if c["arch"] == "llama" and analyze.target_arm(c) == "tuned sp"}

    before = tuned()
    assert before
    (crashed, *_) = [row for row in collect_runs(tmp_path) if row["stage"] == "W" and row["arch"] == "llama"
                     and row["arm"] == "sp" and row["width"] == 256 and row["seed"] == 2]
    path = crashed["path"] / "final.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "finished": False}))
    with pytest.raises(ValueError, match="width 256: a registered follow-up point has no terminal run"):
        sweep.target_grid(collect_runs(tmp_path), "llama", "tuned sp", "small")
    assert tuned() == set()


def test_a_duplicated_seed_fails_only_the_gate_reading_its_arm(tmp_path, planted, monkeypatch):
    """A second run of a β-control seed fails 2.4, the gate that reads that arm, and leaves 2.3 as it was."""
    planted(tmp_path, _stage2_fixture)
    _clear_pending(monkeypatch)
    before = _statuses(tmp_path)["2.3"]
    (beta,) = [row for row in analyze.load_runs(tmp_path) if row["stage"] == "T" and row["arch"] == "llama"
               and row["engine_hold_betas"] and row["seed"] == sweep.confirmation_seeds(1)[0]]
    _rerun(tmp_path, beta, val_loss=beta["val_loss"], test_loss=beta["test_loss"])
    after = _statuses(tmp_path)
    assert after["2.3"] == before and before[0] == "PASS"
    assert after["2.4"][0] == "FAIL" and "has two runs" in after["2.4"][1]


def _calibrate(root, configs):
    """Stage 1b's calibration holding each of ``configs``' micro-batch, recording the benchmark runs under ``root`` as
    they are now (`sweep.calibration`)."""
    (root / "calibration").mkdir(exist_ok=True)
    (root / "calibration" / "micro.json").write_text(json.dumps({
        "inputs": sweep.inputs_hash(root, [c["name"] for c in sweep.bench_configs(root)]),
        "shapes": {sweep.shape_key(c): c["micro_seqs"] for c in configs}}))


def _named(config):
    """``config`` stamped and named by content as `sweep.generate` leaves a config (no data under the test roots)."""
    return sweep.stamped(config, Path("/nonexistent"))


def test_authorize_holds_seeded_runs_to_the_approved_counts_and_their_registered_seeds(tmp_path, planted, monkeypatch):
    """With no input pending and Stage 1b's calibration in, a run that follows the paired seed counts (a target, an
    exploratory X config) is refused until ACCEPT_SEEDS holds the derived counts, then accepted only as registered now:
    a T config off its confirmation seeds or with another final_eval_tokens, a role-scan config at seed 2 and a direct
    XT config (no transfer qualified) are refused. A W config is held to neither."""
    planted(tmp_path, _stage2_fixture)
    _clear_pending(monkeypatch)
    first = sweep.confirmation_seeds(1)[0]
    (target,) = [row["config"] for row in analyze.load_runs(tmp_path)
                 if row["stage"] == "T" and row["arch"] == "llama" and row["arm"] == "engine" and row["seed"] == first
                 and not row["engine_hold_betas"]]
    width = sweep.generate("small", "W", "grid", tmp_path / "runs")[0]
    exploratory = sweep.generate("small", "X", "xroles", tmp_path / "runs")[0]    # the first role scan's
    direct = _named(sweep.base_config("small", "XT", "deepseek", "engine", *sweep._shape("XT", "deepseek", "small")[0],
                                      -8.0, first))
    _calibrate(tmp_path, [target, width, exploratory, direct])
    assert all("need your approval" in gates.authorize(config, tmp_path) for config in (target, exploratory, direct))
    assert gates.authorize(width, tmp_path) is None
    counts = _counts(tmp_path)
    (tmp_path / "ACCEPT_SEEDS").write_text("".join(f"{arch} {count}\n" for arch, count in counts.items()))
    assert gates.authorize(target, tmp_path) is None and gates.authorize(exploratory, tmp_path) is None
    assert "is no registered XT run" in gates.authorize(direct, tmp_path)
    assert "is no registered T run" in gates.authorize(_named({**target, "seed": 2}), tmp_path)
    assert "recipe stamp" in gates.authorize({**target, "final_eval_tokens": 4096}, tmp_path)    # edited after generate
    assert "is no registered T run" in gates.authorize(_named({**target, "final_eval_tokens": 4096}), tmp_path)
    assert "is no registered X run" in gates.authorize(_named({**exploratory, "seed": 2}), tmp_path)
    assert "is no registered W run" in gates.authorize(_named({**width, "seed": 30}), tmp_path)    # no phase runs it


def test_a_role_refit_is_a_new_run_never_the_old_checkpoint(tmp_path, planted):
    """A run's name is its content: after a refit moves a role multiplier, the exploratory runs' configs are new runs in
    new directories, so the old run's final record and checkpoint (left in place) are never resumed or read."""
    planted(tmp_path, _synthetic_small_run)
    (old, *_) = sweep.generate("small", "X", "xfinal", tmp_path / "runs")
    (tmp_path / "runs" / old["name"] / "ckpt" / "step_1").mkdir(parents=True)
    last = TUNED_ROLES[-1]
    _set_loss(tmp_path, lambda row: row["stage"] == "X" and row["arch"] == old["arch"] and row.get("scan_role") == last,
              lambda row: (math.log2(row["role_lr"][last]) - 2) ** 2)    # the last role refits to 4
    refit = {c["arch"]: c for c in sweep.generate("small", "X", "xfinal", tmp_path / "runs") if c["seed"] == old["seed"]}
    new = refit[old["arch"]]
    assert new["role_lr"][last] == 4.0 != old["role_lr"][last]
    assert new["name"] != old["name"] and not (tmp_path / "runs" / new["name"]).exists()
    assert new["name"] == sweep.run_name(new) and old["name"] == sweep.run_name(old)


def test_a_smoke_label_is_no_registration(tmp_path):
    """A diagnostic stage admits only its registered runs (`sweep.DIAGNOSTIC_PHASES`): a registered tiny-landscape run
    is authorized, the same run with another lr (still labelled smoke, named by its content) is not."""
    tiny = sweep.generate("small", "smoke", "tiny", tmp_path / "runs")[0]
    assert gates.authorize(tiny, tmp_path) is None
    assert "is no registered smoke run" in gates.authorize(_named({**tiny, "log2_lr": tiny["log2_lr"] + 0.25}), tmp_path)
    assert "not its content's" in gates.authorize({**tiny, "log2_lr": tiny["log2_lr"] + 0.25}, tmp_path)


def test_a_rebuilt_shard_set_retires_every_run_on_the_old_one(tmp_path):
    """The data's identity (`data.manifest_identity`: the splits' manifest) is in every run's content: after a shard is
    rebuilt at the same path, the runs on the old shards are out of every loader (`analyze.load_runs`,
    `advance.load_rows`, `sweep.generate`), a regenerated config is a new run, and authorize refuses the old configs."""
    _write_data(tmp_path, windows=8)
    grid = sweep.generate("small", "P", "grid", tmp_path / "runs")
    assert {c["data_identity"] for c in grid} == {manifest_identity(tmp_path / "data")} != {""}
    write_planted(tmp_path, grid)
    extension = sweep.generate("small", "P", "extend", tmp_path / "runs")
    write_planted(tmp_path, extension)
    assert len(analyze.load_runs(tmp_path)) == len(advance.load_rows(tmp_path)) == len(grid) + len(extension)
    assert sweep.generate("small", "P", "seeds", tmp_path / "runs")    # seed 1's points in: their follow-ups
    (tmp_path / "data" / "test.bin").write_bytes(b"rebuilt")
    manifest = json.loads((tmp_path / "data" / "manifest.json").read_text())
    manifest["splits"]["test"][0]["sha256"] = "rebuilt"
    (tmp_path / "data" / "manifest.json").write_text(json.dumps(manifest))
    assert analyze.load_runs(tmp_path) == [] == advance.load_rows(tmp_path)
    assert sweep.generate("small", "P", "seeds", tmp_path / "runs") == []    # no seed-1 run on these shards
    assert {c["name"] for c in sweep.generate("small", "P", "grid", tmp_path / "runs")}.isdisjoint(c["name"] for c in grid)
    assert "its data is not the shards" in gates.authorize(grid[0], tmp_path)


def test_the_trainer_refuses_a_config_edited_after_generation(tmp_path, monkeypatch):
    """The real registry behind the trainer: a registered tiny-landscape config with its lr edited in place (its name
    still the old content's) is refused before any run directory exists."""
    monkeypatch.setattr(train, "authorize", REAL_AUTHORIZE)    # not the trainer checks' stand-in
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    config = sweep.generate("small", "smoke", "tiny", tmp_path / "runs")[0]
    path = tmp_path / "edited.json"
    path.write_text(json.dumps({**config, "log2_lr": config["log2_lr"] + 1}))
    with pytest.raises(SystemExit, match="not its content's"):
        train_main(path)
    assert not (tmp_path / "runs" / config["name"]).exists()


def test_the_trainer_refuses_a_topology_its_config_does_not_name(tmp_path, monkeypatch):
    """The nodes and ranks per node are part of a run's recipe (they set the eval windows): a job on another node count
    or ranks per node is refused before training."""
    _write_data(tmp_path)
    _, path = _tiny_config(tmp_path, "topology")
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "2")
    with pytest.raises(SystemExit, match="names 1 nodes of 1 ranks; the job has 2 nodes"):
        train_main(path)
    assert not (tmp_path / "runs" / "topology").exists()
    cfg = RunConfig.load(path)
    monkeypatch.delenv("SLURM_JOB_NUM_NODES")
    assert train.topology(cfg, 1) is None
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")    # torchrun on one node with two ranks: another eval world
    assert "2 ranks per node and 2 in all" in train.topology(cfg, 2)


def test_stale_prerequisites_are_missing(tmp_path, planted, monkeypatch):
    """Stage 1b's calibration and Stage 2's verdicts and GO_MEDIUM hold the hash of the runs they were computed from: a
    corrected benchmark run makes the calibration stale, a corrected Stage 2 run invalidates the verdicts (and the
    approval of the old ones)."""
    planted(tmp_path, _stage2_fixture)
    _clear_pending(monkeypatch)
    bench = sweep.bench_configs(tmp_path)[0]
    write_run(tmp_path, bench, finished=True, val_loss=1.0)
    _calibrate(tmp_path, [])
    assert sweep.calibration(tmp_path)[1] == {}
    write_run(tmp_path, bench, finished=True, val_loss=2.0)    # rerun after the calibration was written
    assert sweep.calibration(tmp_path)[1] is None and "no current" in gates.launch("small", tmp_path)
    _calibrate(tmp_path, [])
    collected(tmp_path, dict.fromkeys(gates.STAGE_GATES, "PASS"))
    (tmp_path / "GO_MEDIUM").write_text(gates.stage_inputs(tmp_path, "small"))
    assert gates.launch("medium", tmp_path) is None
    (row, *_) = [row for row in analyze.load_runs(tmp_path) if row["stage"] == "P"]
    path = row["path"] / "final.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "val_loss": 9.0}))    # a corrected Stage 2 result
    assert "is stale" in gates.launch("medium", tmp_path)
    collected(tmp_path, dict.fromkeys(gates.STAGE_GATES, "PASS"))    # re-collected: the old approval is not for these
    assert "requires explicit approval" in gates.launch("medium", tmp_path)


def test_follow_ups_wait_for_every_registered_seed_1_point(tmp_path, monkeypatch):
    """P's seeds phase derives its winner from seed 1's whole grid (and extension), never from the points in so far:
    with one seed-1 point finished, generation raises and authorize admits no seeds-phase config."""
    grid = sweep.generate("small", "P", "grid", tmp_path / "runs")
    (first, *_) = [c for c in grid if (c["arch"], c["arm"]) == ("llama", "engine")]
    write_run(tmp_path, first, finished=True, val_loss=0.0)
    with pytest.raises(ValueError, match="seed 1's registered points are not all terminal"):
        sweep.generate("small", "P", "seeds", tmp_path / "runs")
    _clear_pending(monkeypatch)
    _calibrate(tmp_path, [first])
    assert gates.authorize(first, tmp_path) is None
    assert "is no registered P run now" in gates.authorize(_named({**first, "seed": 2}), tmp_path)


def test_readers_take_only_registered_points(tmp_path, planted, monkeypatch):
    """Runs on a curve's recipe at a seed no phase registered (a compared seed past the looks reached, or one past
    every look) move neither tuned SP's centre, gate 2.5 nor the regret walk, even diverged at the carried lr."""
    planted(tmp_path, _passing_small_run)
    _clear_pending(monkeypatch)
    rows = collect_runs(tmp_path)
    before = (sweep.target_grid(rows, "llama", "tuned sp", "small"), analyze.regret_walk(rows, "llama"),
              _statuses(tmp_path)["2.5"][0])
    carried = analyze.carried_lr(rows, "llama")
    for row in rows:
        if row["stage"] == "W" and row["arch"] == "llama" and row["seed"] == 2:
            late = {**row["config"], "seed": verdicts.drift_seeds(len(verdicts.DRIFT_LOOKS) - 1)[-1] + 5}
            diverged = row["arm"] == "engine" and row["log2_lr"] == carried
            write_run(tmp_path, _named(late), finished=not diverged, diverged=7 if diverged else None,
                      val_loss=None if diverged else 0.0, test_loss=None if diverged else 0.0,
                      nonembedding_params=row["nonembedding_params"])
    rows = collect_runs(tmp_path)
    assert (sweep.target_grid(rows, "llama", "tuned sp", "small"), analyze.regret_walk(rows, "llama"),
            _statuses(tmp_path)["2.5"][0]) == before


def test_recipe_id_reads_a_config_as_the_trainer_does():
    """How a run executes (name, micro-batch, compile, activation checkpointing, checkpoint cadence) and JSON or filled
    defaults leave the id as it is; an init flag, eval budget or stop step changes it; a config with an unknown or
    missing field is refused. Its name hashes all of it."""
    config = sweep.generate("small", "W", "grid", Path("/nonexistent"))[0]
    rid = sweep.recipe_id(config)
    executed = {"name": "x", "micro_seqs": 1, "compile": False, "act_ckpt": True, "ckpt_minutes": 1}
    assert sweep.recipe_id({**config, **executed}) == rid == config["recipe"]
    assert sweep.run_name({**config, **executed}) != config["name"] == sweep.run_name(config)
    assert sweep.recipe_id({**config, "stop_at_step": 3}) != rid
    assert sweep.recipe_id(json.loads(json.dumps(config))) == rid
    assert sweep.recipe_id({**config, "nested_init": False, "role_lr": None}) == rid
    assert sweep.recipe_id({**config, "nested_init": True}) != rid != sweep.recipe_id({**config, "final_eval_tokens": 4096})
    with pytest.raises(ValueError, match="not a release run config"):
        sweep.recipe_id({**config, "unknown": 1})
    with pytest.raises(ValueError, match="not a release run config"):
        sweep.recipe_id({key: value for key, value in config.items() if key != "betas"})


def test_authorize_holds_a_run_to_stage_1bs_calibration(tmp_path, monkeypatch):
    """No calibration file, or a micro-batch other than the calibrated one for the config's shape: refused."""
    _clear_pending(monkeypatch)
    config = sweep.generate("small", "W", "grid", tmp_path / "runs")[0]
    assert "calibration/micro.json: run bash experiments/release/slurm/stage1b.sh" in gates.authorize(config, tmp_path)
    _calibrate(tmp_path, [{**config, "micro_seqs": 2 * config["micro_seqs"]}])
    assert f"micro_seqs {config['micro_seqs']} is not {tmp_path / 'calibration' / 'micro.json'}'s for its shape" in (
        gates.authorize(config, tmp_path))
    _calibrate(tmp_path, [config])
    assert gates.authorize(config, tmp_path) is None


def test_sweep_derives_its_configs_from_the_root_it_authorizes_against():
    """No --results: the configs a standalone sweep lists come from RELEASE_ROOT's runs, the root `authorize` reads."""
    with pytest.raises(SystemExit):
        sweep.main(["--variant", "small", "--stage", "W", "--phase", "grid", "--results", "/elsewhere"])
