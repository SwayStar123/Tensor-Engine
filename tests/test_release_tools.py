import collections
import dataclasses
import json
import math
import random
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
from experiments.release.config import RunConfig
from experiments.release.data import Order, Shards, manifest_identity
from experiments.release.train import NO_EDITS, digest, main as train_main
from tests.release_fixtures import due_looks, planted_result, write_planted, write_run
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
    shape, and T, which transfers in batch and duration too, the whole P build."""
    proxy = sweep.PROTOCOL["proxy"][arch]
    tuning = sweep.base_config("medium", "P", arch, "engine", *proxy, 0.0, 1)
    shape = ("width", "depth", *(("experts",) if arch == "deepseek" else ()))
    built = {field: tuning[field] for field in (*shape, "batch_seqs", "tokens")}
    assert tuning["reference"] == built
    for stage in ("W", "L", "D", "T"):
        config = sweep.base_config("medium", stage, arch, "engine", *sweep._shape(stage, arch, "medium")[0], 0.0, 1)
        own = {field: config[field] for field in ("batch_seqs", "tokens")}
        assert config["reference"] == ({**built, **own} if stage in ("W", "L", "D") else built), stage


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
        ladder = any(due.key == "parity" for due in advance.phases(variant))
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


def collect_runs(root):
    """The runs `collect --stage 2` reads (the small variant's and the parity run)."""
    return [row for row in analyze.load_runs(root) if row["stage"] == "parity" or sweep.in_variant("small", row)]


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
            "commit": "0" * 40, "edits": NO_EDITS}


def _write_coord(root, arch, result):
    """``arch``'s coord JSON."""
    (root / "coord").mkdir(exist_ok=True)
    (root / "coord" / f"{arch}.json").write_text(json.dumps(result))


def test_gate_1a1_pass_fail_and_missing(tmp_path):
    assert _gate_status("1a", tmp_path, "1a.1") == "MISSING"
    for arch in coord.ARCHS:
        _write_coord(tmp_path, arch, _coord_result(arch))
    assert _gate_status("1a", tmp_path, "1a.1") == "PASS"
    _write_coord(tmp_path, "llama", {**_coord_result(), "passed": False})
    assert _gate_status("1a", tmp_path, "1a.1") == "FAIL"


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
    _write_coord(tmp_path, "llama", {**result, "passed": False})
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


DIVERGED = {"test_loss": None, "val_loss": None, "diverged": 40, "finished": False}    # as train.py writes it


def test_only_small_and_medium_run_the_retuned_engine():
    assert sweep.RETUNED_VARIANTS == ("small", "medium")
    for variant in sweep.PROTOCOL["variants"]:
        grids = 2 if variant in sweep.RETUNED_VARIANTS else 1
        assert sweep.target_runs(3, variant) == grids * (sweep.TARGET_GRID_POINTS + 3) + 2 * 3 + 2


def _set_loss(root, selects, loss, field="val_loss"):
    for row in analyze.load_runs(root):
        if selects(row):
            path = row["path"] / "final.json"
            path.write_text(json.dumps({**json.loads(path.read_text()), field: loss(row)}))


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


def test_a_duplicate_target_seed_is_that_lines_error_not_a_crash(tmp_path, planted):
    planted(tmp_path, _synthetic_small_run)
    target = _run_dir(tmp_path, stage="T", arch="llama", arm="engine", seed=sweep.confirmation_seeds(1)[0],
                      transfer_source="", engine_hold_betas=False)
    shutil.copytree(target, tmp_path / "runs" / "duplicate-target")
    analyze.main(["--root", str(tmp_path), "--variant", "small"])
    report = (tmp_path / "analysis" / "small" / "gates.md").read_text()
    assert f"- gate 2.3: llama target: FAIL: seed {sweep.confirmation_seeds(1)[0]} has two runs" in report
    assert "deepseek Engine vs tuned SP" in report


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


def _clear_pending(monkeypatch):
    monkeypatch.setattr(gates, "GATES", {number: dataclasses.replace(gate, pending=None)
                                         for number, gate in gates.GATES.items()})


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
    assert sweep.recipe_id({**config, "nested_init": False}) == rid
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
