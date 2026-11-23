import argparse
from collections import Counter
import copy
from dataclasses import asdict, replace
from datetime import timedelta
from fractions import Fraction
from functools import cache
from heapq import heappop, heappush
from itertools import product
import json
import math
from pathlib import Path
import threading
import time
import tracemalloc

from mpmath import iv, libmp, mp
import numpy as np
import pytest
from scipy import optimize, stats
import torch

from experiments.models.deepseek import DeepSeekV41, Dims, MoE, STREAMS
from experiments.release import arms, check_env, collect, coord, design, seeds, sweep, train
from experiments.release.arms import predicted
from experiments.release.config import RunConfig
from tensor_engine import ADAM, SGD, Mono, crossover, derive_for, solve
from tensor_engine.errors import DerivationError, ScaleTooComplex
from tensor_engine.frontend import Traced
from tensor_engine.graph import Graph
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.validate import Check, n_tests
from tests.cached import cache as module_cache

LLAMA_WIDTHS = coord.WIDTHS["llama"]      # PROTOCOL 1a.1's registered widths of the llama derivations below
PAIR = {"llama": (128, 256)}    # coord's registered widths patched to a CPU-sized pair


def _load_generated(tmp_path, config):
    path = tmp_path / f"{config['name']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config))
    loaded = RunConfig.load(path)
    roundtrip = path.with_name(path.stem + "-roundtrip.json")
    loaded.dump(roundtrip)
    assert RunConfig.load(roundtrip) == loaded


@pytest.fixture(scope="module", params=["small", "medium", "large"])
def independent_sweep_configs(request, tmp_path_factory):
    variant = request.param
    root = tmp_path_factory.mktemp(f"sweep-{variant}")
    phases = [(stage, "grid") for stage in ("W", "L", "D", "P")]
    phases += [("1a", phase) for phase in ("tiny", "gpuresume", "parity", "requeue", "smoke", "bench")]
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("RELEASE_ROOT", str(root / "root"))
        configs = [(phase, sweep.generate(variant, stage, phase, root / "results")) for stage, phase in phases]
    return variant, root, configs


def test_every_independent_sweep_config_loads(independent_sweep_configs, tmp_path):
    _, _, phases = independent_sweep_configs
    for phase, configs in phases:
        assert configs
        for config in configs:
            _load_generated(tmp_path / phase, config)


def test_environment_collector_accepts_probe_serialization(tmp_path):
    versions = [
        {"host": host, "gpus": 4, "torch": "2", "cuda": "12", "nccl": "3"}
        for host in ("node-a", "node-b")
        for _ in range(4)
    ]
    payload = check_env._artifact_payload(
        versions,
        8,
        {"llama": True, "deepseek": True},
        {"llama": {"issues": []}, "deepseek": {"issues": []}},
    )
    path = tmp_path / "check_env.json"
    path.write_text(json.dumps(payload))
    assert collect._environment(path) == "PASS"
    payload["gpus_per_node"][1] = 3
    path.write_text(json.dumps(payload))
    assert collect._environment(path) == "FAIL"


def test_deepseek_bench_configs_are_sparse_dense_pairs(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    configs = sweep.generate("small", "1b", "bench", tmp_path / "results")
    deepseek = [row for row in configs if row["arch"] == "deepseek"]
    identities = {}
    for row in deepseek:
        key = (sweep.shape_key(row), row["micro_seqs"])
        identities.setdefault(key, set()).add(row.get("dense_moe_benchmark", False))
        _load_generated(tmp_path / "configs", row)
    assert identities
    assert all(values == {False, True} for values in identities.values())


def test_dense_moe_benchmark_is_rejected_outside_deepseek_bench():
    config = sweep.base_config("small", "W", "deepseek", "engine", 256, 2, -8, 1)
    config["name"] = "invalid-dense"
    config["dense_moe_benchmark"] = True
    with pytest.raises(ValueError, match="requires a DeepSeek bench"):
        RunConfig(**config)


def test_every_config_fills_whole_gpus_with_whole_microbatches(independent_sweep_configs, monkeypatch):
    variant, root, phases = independent_sweep_configs
    monkeypatch.setenv("RELEASE_ROOT", str(root / "root"))
    configs = [c for _, rows in phases for c in rows]
    for stage in ("T", "XT"):
        for arch in ("llama", "deepseek"):
            width, depth = sweep._shape("T", arch, variant)[0]
            configs.append(sweep.base_config(variant, stage, arch, "engine", width, depth, -8, 1))
    for c in configs:
        gpus = 1 if c["stage"] == "smoke" else 4 * c["nodes"]    # the smoke stage runs as one-GPU packed tasks
        assert c["batch_seqs"] % (gpus * c["micro_seqs"]) == 0, c["name"]


def test_proxy_stages_share_the_proxy_batch():
    batches = {
        stage: sweep.base_config("small", stage, "llama", "engine", 512, 8, -8, 1)["batch_seqs"]
        for stage in ("P", "D", "X")
    }
    assert batches == {"P": 128, "D": 128, "X": 128}    # PROTOCOL: X runs at the P shapes, token counts and batch


def test_requeue_job_literals_match_the_protocol():
    spec = sweep.PROTOCOL["requeue"]
    script = (Path(__file__).parents[1] / "experiments/release/slurm/stage1b.sh").read_text()
    assert f"--nodes={spec['nodes']} --time=00:{spec['minutes']}:00" in script
    assert f"--signal=B:USR1@{spec['lead_minutes'] * 60}" in script


def test_deepseek_compile_probe_block_is_the_block_training_builds():
    dims = Dims(head_dim=16, rotary_dim=4, index_dim=8, index_heads=2, window=16, groups=2, topk_encoder=8,
                topk_decoder=8)
    trained = DeepSeekV41(64, 1, 8, vocab=320, dims=dims, sparse_moe=True, indexer_loss=True).enc[0]
    probe = check_env._deepseek_block(64, dims)
    assert [(n, p.shape) for n, p in probe.named_parameters()] == [(n, p.shape) for n, p in trained.named_parameters()]
    moes = [module for module in probe.modules() if isinstance(module, MoE)]
    assert moes and all(module.sparse_moe for module in moes)
    assert any(getattr(module, "compute_indexer_loss", False) for module in probe.modules())
    X = torch.randn(1, 32, STREAMS, 64)
    probe(X).square().mean().backward()    # what the probe compiles


def test_environment_probe_waits_an_hour_for_the_slowest_node(monkeypatch, tmp_path):
    seen = {}

    class Reached(Exception):
        pass

    def init(backend, **options):
        seen.update(backend=backend, **options)
        raise Reached

    monkeypatch.setattr(check_env, "env_preflight", lambda *, gpu: ([], []))
    monkeypatch.setattr(check_env.dist, "init_process_group", init)
    monkeypatch.setattr(check_env.torch.cuda, "set_device", lambda device: None)
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    monkeypatch.setenv("LOCAL_RANK", "0")
    with pytest.raises(Reached):
        check_env.main()
    assert seen == {"backend": "nccl", "timeout": timedelta(minutes=60)}


def _coord_args(**changes):
    values = dict(arch="llama", log2_lr=-8, steps=2, seeds=1, device="cpu", out=None)
    return argparse.Namespace(**{**values, **changes})


def test_coord_conformance_checks_are_the_engine_arms_named_by_axis(monkeypatch):
    checks = {"width": [Check("forward", "ok", 0.0, 0.1, 0.05, 2), Check("grad", "off", 0.0, 0.5, 0.05, 2)],
              "depth": [Check("forward", "ok", 0.0, 0.1, 0.05, 2)]}
    seen = {}

    def conformance(cfg, **options):
        seen.update(arm=cfg.arm, **options)
        return checks

    monkeypatch.setattr(coord, "engine_conformance", conformance)
    found, error = coord.conformance_checks(_coord_args(), [128, 256, 512], range(5, 8))
    assert error is None and [(c.quantity, c.name) for c in found] == [
        ("forward", "width:ok"), ("grad", "width:off"), ("forward", "depth:ok")]
    assert seen["arm"] == "engine" and seen["seeds"] == 3 and seen["first_seed"] == 5
    traced, _ = predicted(coord._config(_coord_args(), "llama", "engine", 128, 1, [128, 256, 512]))
    assert set(seen["ratios"]) == set(traced.stacks.values()) and traced.stacks    # every stack axis, from 2 blocks
    assert all(min(ratios) * traced.bases[axis] >= 2 for axis, ratios in seen["ratios"].items())


_CHECKS = {"width": [Check("forward", "ok", 0.0, 0.0, 0.0002, 2)]}    # one powered check within the band


ONE_LOOK = {"llama": (2, 2)}    # `coord.LOOKS` patched to one look of two seeds


def _gate(tmp_path, looks=ONE_LOOK, **patches):
    """A gate run (`--gate`) at the registered widths (PAIR, one step, patched) on a GPU (`coord.on_gpu` patched: the
    run is on CPU) at the looks ``looks``, every row passing (`_ALL_PASS`); (exit code, JSON)."""
    return _run_coord(tmp_path, "128,256", 1, gate=True, WIDTHS=PAIR, STEPS=1, LOOKS=looks,
                      on_gpu=lambda device: True, **{**_ALL_PASS, **patches})


@pytest.fixture(scope="module")
def gate_sample(tmp_path_factory):
    """Shared output directory and cache of real one-look samples for the conformance verdicts."""
    run_sample = coord.run_sample
    samples = {}

    def sample(args, cfg, traced, positions):
        key = (tuple(sorted(vars(args).items())), json.dumps(asdict(cfg), sort_keys=True),
               tuple(traced.stacks.items()), tuple(positions.items()))
        if key not in samples:
            samples[key] = run_sample(args, cfg, traced, positions)
        return samples[key].copy()

    return tmp_path_factory.mktemp("coord-conformance"), sample


def _conformance_gate(checks, gate_sample):
    """A one-look gate whose module_conformance returns ``checks``; (exit code, JSON)."""
    tmp_path, sample = gate_sample
    # Reuse --out without replaying a published verdict or an interrupted look.
    for name in ("coord.json", "coord.json.partial.jsonl"):
        (tmp_path / name).unlink(missing_ok=True)
    return _gate(tmp_path, engine_conformance=lambda cfg, **options: {"width": checks}, run_sample=sample)


def _margin(check, checks, rows):
    """``check``'s margin at the first look's level: the rows' slope checks and fits (`coord.n_row_tests`) and
    ``checks``."""
    return check.margin(coord.test_level(coord.n_row_tests(rows) + n_tests(checks), 0))


def test_coord_gate_fails_a_conformance_check_outside_the_allowance_plus_its_margin(capsys, gate_sample):
    """The allowance (TOLERANCE) plus the check's k se (k at the look's `coord.test_level` over its tests), not
    the bare allowance: an error beyond TOLERANCE but inside the margin passes, one beyond both fails."""
    inside = Check("forward", "inside", 0.0, coord.TOLERANCE + 0.1, 0.0005, 2)
    beyond = Check("grad", "beyond", 0.0, coord.TOLERANCE + 0.5, 0.0005, 2)
    checks = [inside, beyond]
    code, result = _conformance_gate(checks, gate_sample)
    assert 0.1 < _margin(inside, checks, result["criteria"]) < 0.5
    assert coord.TOLERANCE + 0.5 > coord.TOLERANCE + _margin(beyond, checks, result["criteria"])
    assert len(result["conformance_failures"]) == 1 and "beyond" in result["conformance_failures"][0]
    assert "width:beyond" in result["conformance_failures"][0]
    assert result["conformance_underpowered"] == [] and result["conformance_seeds"] == 2
    assert result["kind"] == "gate" and result["passed"] is False and code == 1
    assert "conformance FAIL " in capsys.readouterr().out


def test_coord_gate_fails_an_underpowered_conformance_check(capsys, gate_sample):
    """k se above the allowance leaves a check unable to see a deviation it admits: at the last look it fails the gate
    as underpowered at the cap, with the seeds the power rule needs, and is not also listed as failing."""
    noisy = Check("forward", "noisy", 0.0, 0.0, 0.5, 2)
    quiet = Check("grad", "quiet", 0.0, 0.0, 0.0002, 2)
    checks = [noisy, quiet]
    code, result = _conformance_gate(checks, gate_sample)
    rows = result["criteria"]
    level = coord.test_level(coord.n_row_tests(rows) + n_tests(checks), 0)
    assert _margin(noisy, checks, rows) > coord.TOLERANCE >= _margin(quiet, checks, rows)
    assert result["conformance_failures"] == []
    (note,) = result["conformance_underpowered"]
    assert "width:noisy" in note and f"needs ~{noisy.seeds_needed(coord.TOLERANCE, level)} seeds" in note
    assert result["looks"][-1]["reasons"] == [f"underpowered at the cap: {note}"]
    assert result["verdict"] == "FAIL" and result["passed"] is False and code == 1
    assert "conformance UNDERPOWERED " in capsys.readouterr().out


def test_coord_gate_passes_powered_conformance_checks_within_the_band(gate_sample):
    checks = [Check("forward", "a", 0.0, 0.1, 0.0005, 2), Check("grad", "b", 0.0, -0.2, 0.0005, 2)]
    code, result = _conformance_gate(checks, gate_sample)
    assert result["conformance_failures"] == [] and result["conformance_underpowered"] == []
    assert result["passed"] is True and code == 0


def test_coord_gate_fails_a_conformance_run_without_checks(capsys, gate_sample):
    """No check is no evidence: a run whose module_conformance returns none fails the gate, not passes vacuously."""
    code, result = _conformance_gate([], gate_sample)
    assert result["conformance_failures"] == ["ran no checks"]
    assert result["passed"] is False and code == 1
    assert "conformance FAIL ran no checks" in capsys.readouterr().out


def test_coord_judges_the_rows_in_one_family_with_the_conformance_checks(coord_run):
    """One fail-class family per model run: the lack-of-fit level, and the slope margins', is the first look's
    `coord.test_level` over the slope checks, the fits and the conformance checks; the t-tests and decay exclusions
    run at the look's whole pass share (`coord.pass_level`)."""
    rows = coord_run[1]["criteria"]
    fits = [fit for row in rows for fit in row["low_side"]]
    slopes = [row for row in rows if row["slope"] is not None]
    level = coord.test_level(len(slopes) + len(fits) + n_tests(_CHECKS["width"]), 0)
    assert fits and slopes and {fit["level"] for fit in fits} == {level}
    assert {fit["pass_level"] for fit in fits} == {coord.pass_level(0)} and level < coord.pass_level(0)
    assert all(fit["threshold"] == pytest.approx(stats.t.isf(coord.pass_level(0), fit["df"])) for fit in fits)
    assert [row["slope_margin"] for row in slopes] == [coord.slope_check(row).margin(level) for row in slopes]


def test_coord_runs_conformance_at_each_looks_seeds_and_a_diagnostic_at_its_own(tmp_path):
    """Looks of 2 then 3 seeds (`coord.LOOKS` patched): conformance underpowered at 2 seeds continues to the next look,
    which measures only the new seed of each width and runs conformance on seeds 1..3; a diagnostic at its own seeds,
    from DIAGNOSTIC_FIRST_SEED."""
    seen, measured = [], []
    noisy = {"width": [Check("forward", "noisy", 0.0, 0.0, 0.5, 2)]}
    patches = {"engine_conformance": lambda cfg, **options: seen.append(options) or (
        noisy if options["seeds"] == 2 else _CHECKS), "run_sample": _counting(measured)}
    code, result = _gate(tmp_path / "gate", {"llama": (2, 3)}, **patches)
    assert [(o["seeds"], o["first_seed"]) for o in seen] == [(2, 1), (3, 1)]
    assert [(look["n"], look["verdict"]) for look in result["looks"]] == [(2, "continue"), (3, "PASS")]
    assert result["schedule"] == [2, 3] and result["seeds"] == [1, 2, 3] and code == 0
    assert sorted(measured) == sorted((width, seed) for width in (128, 256) for seed in (1, 2, 3))
    seen.clear()
    _invoke_coord(tmp_path / "diagnostic", "128,256", 1, ["--seeds", "3"], WIDTHS=PAIR, STEPS=1,
                  **{**_ALL_PASS, "engine_conformance": lambda cfg, **options: seen.append(options) or _CHECKS})
    assert [(o["seeds"], o["first_seed"]) for o in seen] == [(3, coord.DIAGNOSTIC_FIRST_SEED)]


class _Killed(BaseException):
    """A kill mid-look: not an `Exception`, so `coord.conformance_checks` does not record it as a measurement error."""


def test_coord_resumes_a_killed_gate_replaying_its_decided_looks(tmp_path):
    """Looks of 2 then 3 seeds, killed while look 1 measures conformance: the resumed run replays look 0 from its
    checkpoint, conformance result included, so it is not measured again (here it would now fail) and look 0 stays
    "continue"; look 1 measures and decides. The RMS samples are synthetic."""
    noisy = {"width": [Check("forward", "noisy", 0.0, 0.0, 0.5, 2)]}
    failing = {"width": [Check("forward", "off", 0.0, 3.0, 0.0002, 2)]}

    def killed(cfg, **options):
        if options["seeds"] == 3:
            raise _Killed
        return noisy

    def sample(args, cfg, traced, positions):
        keys = [(quantity, name) for name in positions for quantity in coord.QUANTITIES]
        return {key: 1.0 + (cfg.width + cfg.seed + i / 10) / 1000 for i, key in enumerate(keys)}

    with pytest.raises(_Killed):
        _gate(tmp_path, {"llama": (2, 3)}, engine_conformance=killed, run_sample=sample)
    seen = []
    code, result = _gate(tmp_path, {"llama": (2, 3)}, run_sample=sample,
                         engine_conformance=lambda cfg, **options: seen.append(options["seeds"]) or (
                             failing if options["seeds"] == 2 else _CHECKS))
    assert seen == [3]
    assert [(look["n"], look["verdict"]) for look in result["looks"]] == [(2, "continue"), (3, "PASS")] and code == 0
    assert result["looks"][0]["conformance_underpowered"] and result["looks"][0]["conformance_failures"] == []


def test_coord_returns_an_existing_outputs_verdict(tmp_path):
    """An existing output is never looked at again: a rerun returns its recorded verdict's exit code."""
    def failing(arm, derivation, widths, rms, steps):
        return [{**row, "measured": 10.0} for row in _all_pass(arm, derivation, widths, rms, steps)]

    code, result = _gate(tmp_path, criteria=failing)
    assert result["verdict"] == "FAIL" and code == 1
    assert _gate(tmp_path, measure=_unreachable)[0] == 1
    passed = _gate(tmp_path / "passed")
    assert passed[1]["verdict"] == "PASS" and passed[0] == 0 == _gate(tmp_path / "passed", measure=_unreachable)[0]


def test_coord_records_the_code_it_ran(tmp_path):
    _, result = _gate(tmp_path)
    assert result["commit"] == train.git_commit() and result["edits"] == train.git_edits() is not None


def _seed_row(undetermined, seed_limited):
    return {"arm": "engine", "quantity": "delta", "tensor": "x", "reported": False, "undetermined": undetermined,
            "seed_limited": seed_limited, "slope_failure": None, "low_side": [], "passed": False}


def test_decide_continues_on_a_seed_limited_undetermined_row_and_fails_a_structural_one():
    """A row undetermined for want of seeds is no decision (it continues, and at the cap fails as underpowered); one
    undetermined by its structure fails at once."""
    gated = {"engine": ["x"]}
    limited = _seed_row("the low-side law is unidentifiable: 4 seeds leave the covariance singular", True)
    reason = "engine delta x: undetermined (the low-side law is unidentifiable: 4 seeds leave the covariance singular)"
    assert coord.decide([limited], gated, [], None, False) == ("continue", [reason])
    assert coord.decide([limited], gated, [], None, True) == ("FAIL", [f"underpowered at the cap: {reason}"])
    structural = _seed_row("the derivation's delta exponent is None", False)
    assert coord.decide([structural], gated, [], None, False) == (
        "FAIL", ["engine delta x: undetermined (the derivation's delta exponent is None)"])


def test_low_side_marks_only_the_seed_limited_reasons():
    ratios = [2.0 ** k for k in range(4)]
    rms = np.sqrt(1 + 2 / np.asarray(ratios)) * np.exp(0.01 * np.random.default_rng(4).standard_normal((3, 4)))
    assert coord.low_side(0, 2, [1], ratios, rms[:2])["seed_limited"] is True        # 2 seeds, p = 2
    assert coord.low_side(0, 2, [1], ratios, rms[:1])["seed_limited"] is True
    assert "seed_limited" not in coord.low_side(0, 2, [1, 2, 3], ratios, rms)        # 4 terms at 4 widths
    assert "seed_limited" not in coord.low_side(0, 2, [1], ratios, rms)               # identified


def _counting(measured):
    """`coord.run_sample` recording each (width, seed) it measures."""
    run_sample = coord.run_sample

    def counted(args, cfg, traced, positions):
        measured.append((cfg.width, cfg.seed))
        return run_sample(args, cfg, traced, positions)
    return counted


def test_coord_refuses_one_seed_unless_conformance_is_skipped(tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        _invoke_coord(tmp_path, "128,256", 1, ["--seeds", "1"], **_ALL_PASS)
    assert exit_info.value.code == 2 and "module_conformance needs a standard error" in capsys.readouterr().err
    _, out = _invoke_coord(tmp_path / "skipped", "128,256", 1, ["--seeds", "1", "--skip-conformance"], **_ALL_PASS)
    assert json.loads(out.read_text(encoding="utf-8"))["conformance_seeds"] is None


def _invoke_coord(tmp_path, widths, steps, seeding, **patches):
    """coord.main on llama (CPU) with ``patches`` on coord and the ``seeding`` flags; (exit code, output path)."""
    out = tmp_path / "coord.json"
    args = ["--arch", "llama", "--widths", widths, "--steps", str(steps), "--out", str(out), "--device", "cpu",
            *seeding]
    with pytest.MonkeyPatch.context() as patch:
        for name, value in {"LOOKS_PENDING": (), **patches}.items():    # looks registered unless a test says otherwise
            patch.setattr(coord, name, value)
        patch.setattr(coord.design, "refusal", lambda *refused, **options: None)    # these runs' widths and seeds are not the design's
        patch.setattr("sys.argv", ["coord", *args])
        return coord.main(), out


def _run_coord(tmp_path, widths, steps, seeds=1, selector=False, gate=False, skip_conformance=False, **patches):
    """_invoke_coord as the selector pilot, at the registered looks (``gate``), or as a diagnostic at ``seeds`` seeds, with
    module_conformance skipped if ``skip_conformance``; (exit code, JSON)."""
    seeding = ["--selector"] if selector else ["--gate"] if gate else ["--seeds", str(seeds)]
    seeding += ["--skip-conformance"] * skip_conformance
    code, out = _invoke_coord(tmp_path, widths, steps, seeding, **patches)
    return code, json.loads(out.read_text(encoding="utf-8"))


# at 3 seeds the μP and engine rows' slope checks need up to 4 (`Check.seeds_needed`, design 1 × 32); 5 power them all
COORD_RUN_SEEDS = 5
COORD_RUN_WIDTHS = (128, 256, 512, 1024)    # a tied row's path mix to second order (`coord.law_drops`)


@pytest.fixture(scope="module")
def coord_run(tmp_path_factory):
    return _run_coord(tmp_path_factory.mktemp("coord"), ",".join(map(str, COORD_RUN_WIDTHS)), 2, COORD_RUN_SEEDS,
                      engine_conformance=lambda cfg, **options: _CHECKS)


def _row(result, arm, quantity, tensor):
    (row,) = [row for row in result["criteria"]
              if (row["arm"], row["quantity"], row["tensor"]) == (arm, quantity, tensor)]
    return row


def test_coord_compares_every_arm_with_its_own_derived_exponents(coord_run):
    code, result = coord_run
    assert {row["arm"] for row in result["criteria"]} == {"sp", "mup", "engine"}
    assert {(row["quantity"], row["tensor"]) for row in result["criteria"]} == {
        (quantity, tensor) for quantity in ("forward", "delta") for tensor in ("blocks.stream", "out.weight")}
    derivations = {arm: _derivation(arm)[1] for arm in ("sp", "mup", "engine")}
    unsound = derivations["sp"].unsound_along({"width": Fraction(1)})
    fitted = 0
    powered, refused = [], []
    for row in result["criteria"]:
        assert math.isfinite(row["measured"])
        if row["arm"] == "sp" and (row["quantity"], row["tensor"]) in unsound:    # see the next test
            assert row["undetermined"] and row["predicted"] is None and row["passed"] is False and row["reported"]
            continue
        assert row["undetermined"] is None and math.isfinite(row["predicted"]) and row["reported"] is False
        d = derivations[row["arm"]]
        key = (row["quantity"], row["tensor"])
        found = tuple(r for r in d.crossover_reach("width").get(key, ()) if r.crossover.applies(coord.STEPS))
        below = [str(c) for c in d.crossovers_along("width", step=coord.STEPS).get(key, ()) if c.holds == "below"]
        assert row["direction"] == coord.row_law(found)[0] and row["crossovers"] == [
            f"{r.crossover} ({r.direction})" for r in found] + below
        assert len(row["low_side"]) == bool(found)
        fitted += bool(found)
        if row["arm"] != "sp":      # the engine and μP arms hold every check, powered, the low side included
            assert row["slope_seeds_needed"] is None and row["slope_failure"] is None, row
            assert all(fit["passed"] and fit["decay"]["D2_rejects"] for fit in row["low_side"]), row
            _, power, _, _, mix = coord.law_terms(found, len(COORD_RUN_WIDTHS)) if found else (None, 1, (), 0, None)
            ratios = tuple(width / COORD_RUN_WIDTHS[0] for width in COORD_RUN_WIDTHS)
            exponent = (d.forward if key[0] == "forward" else d.delta)[key[1]].at({"width": Fraction(1)})
            # they pass where both decay bounds have power on K at these widths (the stream's change: no, m κ < 1)
            both = all(design._bounded(row["direction"], power, exponent, found, mix, ratios, side) is None
                       for side in coord.SIDES)
            (powered if both else refused).append(row)
    assert fitted
    assert powered and {row["arm"] for row in powered} & {"engine"}
    assert all(row["passed"] is True for row in powered), powered
    assert not any(row["passed"] for row in refused), refused
    for arm in ("engine", "mup"):    # the logits' init scale and one-step change derived for the μP family
        assert _row(result, arm, "forward", "out.weight")["predicted"] == pytest.approx(-0.5)
        assert _derivation(arm)[1].delta["out.weight"] == Mono()
    assert _row(result, "sp", "forward", "out.weight")["predicted"] != pytest.approx(-0.5)
    assert result["issues"]["sp"] and not result["issues"]["engine"]
    assert result["conformance_failures"] == []
    assert result["kind"] == "diagnostic" and result["verdict"] is None and result["passed"] is None and code == 0


VANISHING_WIDTHS = LLAMA_WIDTHS[:-1]    # Llama's widths short of 4096, whose CPU measurement takes about a minute


def _vanishing(power):
    """`arms.build` with the lr shrinking like width^-power (Adam's update with it)."""
    build = arms.build

    def vanishing(cfg, **options):
        model, groups, info = build(cfg, **options)
        for group in groups:
            group["lr"] *= (cfg.mup_base_width / cfg.width) ** power
        return model, groups, info
    return vanishing


def _vanishing_run(tmp_path, power, seeds):
    """The engine arm at VANISHING_WIDTHS, its lr shrinking like width^-power, at ``seeds`` seeds, rows only (a
    diagnostic without module_conformance): its rows, every change row's slope check holding and its law fitted."""
    _, result = _run_coord(tmp_path, ",".join(map(str, VANISHING_WIDTHS)), 2, seeds, ARMS=("engine",),
                           build=_vanishing(power), skip_conformance=True)
    changes = _changes(result["criteria"])
    assert changes and all(row["slope_failure"] is None and row["low_side"] for row in changes)
    return result["criteria"]


def _changes(rows):
    return [row for row in rows if row["quantity"] == "delta"]


def test_coord_low_side_fails_an_engine_arm_whose_update_vanishes_fast(tmp_path):
    """The low side fires on a measured run: the engine arm with lr ~ width^-1 keeps every change row under the upper
    check and fails the low side's t-test on each at 3 seeds."""
    rows = _vanishing_run(tmp_path, 1.0, 3)
    assert all(fit["t"] < fit["threshold"] and not fit["passed"] for row in _changes(rows) for fit in row["low_side"])
    assert not any(row["passed"] for row in _changes(rows))


VANISHING_LOOKS = {"llama": (8, 16)}    # `coord.LOOKS` patched: looks of 8, 12 and 16 seeds


def _vanishing_gate(tmp_path, power):
    """The sequential gate (`--gate`, a check: rows only) on the engine arm at VANISHING_WIDTHS, its lr shrinking
    like width^-power, at VANISHING_LOOKS; (exit code, JSON)."""
    return _run_coord(tmp_path, ",".join(map(str, VANISHING_WIDTHS)), 2, gate=True, ARMS=("engine",),
                      build=_vanishing(power), skip_conformance=True, LOOKS=VANISHING_LOOKS)


@pytest.mark.slow
def test_the_gate_fails_an_update_vanishing_like_the_decay_and_excludes_the_decay_of_the_unscaled_one(tmp_path):
    """The negative and positive controls through the sequential procedure (a check, rows only, at the registered
    design and VANISHING_WIDTHS, where the design certifies too; the refusal is patched only because the widths are not
    the registered ones). The engine arm with lr ~ width^-0.3 (its change rows RMS ~ their law times n^-0.3) passes no
    look and fails: the residual stream's change, its crossovers below the window (d⊙K ∩ K = ∅ certified), fails by
    its lack of fit, a fail-class test. The unscaled arm fails no test and passes. On the logits' change the decay
    exclusion separates the arms at every look: it rejects for the unscaled arm (certified) and not for the mutant."""
    code, mutant = _vanishing_gate(tmp_path / "mutant", 0.3)
    _, unscaled = _vanishing_gate(tmp_path / "unscaled", 0.0)
    assert mutant["kind"] == "check" and mutant["verdict"] == "FAIL" and code == 1
    assert "PASS" not in [look["verdict"] for look in mutant["looks"]]
    assert any(reason.startswith("engine delta blocks.stream: lack of fit rejects")
               for reason in mutant["looks"][-1]["reasons"])
    assert unscaled["verdict"] == "PASS" and unscaled["looks"][-1]["verdict"] == "PASS"
    for result, excluded in ((mutant, False), (unscaled, True)):
        for look in result["looks"]:
            rows = {row["tensor"]: row for row in _changes(look["criteria"])}
            (fit,) = rows["out.weight"]["low_side"]
            assert fit["decay"]["D2_rejects"] is excluded and fit["passed"]
            assert all(row["slope_failure"] is None for row in rows.values())
            assert not any(row["low_side"][0]["D2_rejects"] for name, row in rows.items()
                           if result is unscaled or name != "blocks.stream")


@pytest.mark.slow
@pytest.mark.parametrize("power", [0.6, 0.9])
def test_the_gate_passes_no_look_of_an_update_vanishing_faster_than_the_decay(tmp_path, power):
    """The negative control beyond H_dec: the engine arm with lr ~ width^-power, power above DECAY, at
    VANISHING_LOOKS. Its change rows lie outside K and outside d⊙K but inside the decay bound's null
    (`coord.decay_contrast`): no look passes and the check fails."""
    code, mutant = _vanishing_gate(tmp_path, power)
    assert [look["verdict"] for look in mutant["looks"]].count("PASS") == 0
    assert mutant["verdict"] == "FAIL" and code == 1


@pytest.mark.slow
def test_the_unscaled_engine_arm_passes_at_the_looks_its_selector_pilot_plans(tmp_path):
    """The positive control (rows only, VANISHING_WIDTHS, the registered design): the unscaled engine arm's selector
    pilot (`coord.py --selector`, its own seeds) plans n0 and the cap by the registered rule (`seeds.plan`); at those
    looks the unscaled arm passes, and the arm with lr ~ width^-DECAY passes no look and fails."""
    widths = ",".join(map(str, VANISHING_WIDTHS))
    engine = dict(ARMS=("engine",), skip_conformance=True)
    _, pilot = _run_coord(tmp_path / "selector", widths, 2, selector=True, **engine)
    plan = seeds.plan(pilot)
    assert not isinstance(plan, str), plan
    looks = {"llama": (plan["n0"], plan["cap"])}
    _, unscaled = _run_coord(tmp_path / "unscaled", widths, 2, gate=True, LOOKS=looks, **engine)
    code, mutant = _run_coord(tmp_path / "mutant", widths, 2, gate=True, LOOKS=looks,
                              build=_vanishing(float(coord.DECAY)), **engine)
    assert unscaled["schedule"] == plan["looks"] and unscaled["verdict"] == "PASS", unscaled["looks"][-1]["reasons"]
    assert [look["verdict"] for look in mutant["looks"]].count("PASS") == 0
    assert mutant["verdict"] == "FAIL" and code == 1


def test_coord_fails_an_undetermined_prediction(tmp_path):
    def without_logit_change(cfg):
        traced, derivation = predicted(cfg)
        if cfg.arm == "mup":    # evaluated afresh for each call: the engine's cached derivation is untouched
            derivation.crossover_reach("width")     # read off the rows as derived, before one is removed
            del derivation.delta[traced.graph.loss_inputs[0].name]
        return traced, derivation

    code, result = _run_coord(tmp_path, "128,256", 1, gate=True, LOOKS={"llama": (3, 3)}, predicted=without_logit_change,
                              engine_conformance=lambda cfg, **options: _CHECKS)
    row = _row(result, "mup", "delta", "out.weight")
    assert row["undetermined"] == "the derivation's delta exponent is None" and row["predicted"] is None
    assert math.isfinite(row["measured"])    # only the comparison is impossible
    assert row["passed"] is False and result["kind"] == "check" and result["verdict"] == "FAIL" and code == 1
    assert ("mup delta out.weight: undetermined (the derivation's delta exponent is None)"
            in result["looks"][0]["reasons"])


def _fresh_derivation(arm):
    """Read a Llama arm at the synthetic row tests' configuration."""
    return predicted(coord._config(_coord_args(log2_lr=-10), "llama", arm, 128, 1, [128, 256, 512]))


@module_cache
def _derivation(arm):
    """Share the unmodified arm reading and its crossover probes."""
    return _fresh_derivation(arm)


KEYS = [(quantity, name) for quantity in ("forward", "delta") for name in ("blocks.stream", "out.weight")]


# A row measured on its derived exponent, seeds agreeing exactly: the slope check holds (`coord.judge`).
_ON_THE_EXPONENT = {"direction": None, "measured": 0.0, "predicted": 0.0,
                    "slope": {"se": 0.0, "seeds": 3},
                    "decay_bounds": {side: {"side": side, "power": "1", "constant": 1.0, "mean": 1.0, "se": 0.0,
                                            "df": 2} for side in coord.SIDES}}


def _judged(arm, derivation, widths, rms):
    """{(quantity, tensor): row} of coord.criteria, judged (``rms``: width -> key -> RMS per seed)."""
    return {(row["quantity"], row["tensor"]): row
            for row in coord.judge(coord.criteria(arm, derivation, list(widths), rms, coord.STEPS), 0, 0)}


def _slope_holds(row):
    """Whether ``row``'s slope check holds (`coord.judge_at`: measured, and no ``slope_failure``)."""
    return row["slope"] is not None and row["slope_failure"] is None


def _edge(arm, derivation, key, side, widths=(128, 256, 512)):
    """The slope ``side`` (+1 above, -1 below) of ``key``'s derived exponent at which its check turns: SLOPE_TOLERANCE
    plus the row's margin (`coord.slope_margin`, set by the seeds' spread alone), and that margin."""
    row = _slope_criteria(arm, derivation, key, 0.0, widths)
    margin = row["slope_margin"]
    assert margin > 0 and row["slope_powered"]
    return row["predicted"] + side * (coord.SLOPE_TOLERANCE + margin), margin


def _seeds(value, rng):
    """Three seeds of ``value`` with 1% multiplicative noise (the measured seed spread is 0.2-2%)."""
    return [value * (1 + 0.01 * rng.standard_normal()) for _ in range(3)]


def _criteria(arm, derivation, widths=(128, 256, 512)):
    """coord.criteria on llama's gated quantities, every RMS growing like the width (three noisy seeds)."""
    rng = np.random.default_rng(0)
    return _judged(arm, derivation, widths, {width: {key: _seeds(float(width), rng) for key in KEYS}
                                             for width in widths})


def test_coord_reads_a_quantity_resting_on_a_violated_requirement_as_undetermined():
    """SP's residual branches outgrow the stream along width (its forward rule keeps only the stream's own term), and
    its SiLU reads an input growing with width: the stream's scales, and the logits' change, rest on those violations
    (`Derivation.unsound`) and read undetermined with them; the logits' init scale (behind the final norm) is
    compared."""
    derivation = _derivation("sp")[1]
    unsound = derivation.unsound_along({"width": Fraction(1)})
    rows = _criteria("sp", derivation)
    assert {key for key, row in rows.items() if row["undetermined"]} == set(unsound) & set(rows) == {
        ("forward", "blocks.stream"), ("delta", "blocks.stream"), ("delta", "out.weight")}
    for key, violations in unsound.items():
        if key in rows:
            assert rows[key]["predicted"] is None and rows[key]["passed"] is False and rows[key]["reported"] is True
            assert rows[key]["measured"] == pytest.approx(1.0, abs=0.02)
            assert rows[key]["violations"] == [{"tensor": v.tensor, "quantity": v.quantity, "issue": v.issue}
                                               for v in violations]
            for tensor in {v.tensor for v in violations}:
                assert rows[key]["undetermined"].count(f"{tensor} (") == 1
            assert violations[0].issue in rows[key]["undetermined"]
            assert rows[key]["undetermined"].count(violations[0].issue) == 1
    assert any(v.issue.startswith("violated: branches of") for v in unsound["forward", "blocks.stream"])
    assert rows["forward", "out.weight"]["undetermined"] is None


def test_coord_reports_only_the_baselines_rows_resting_on_violated_requirements():
    """SP (`UNSOUND_REPORTED`) is outside the theory's domain: its rows resting on violated requirements are reported,
    not failed. The same violations on the μP arm, and an SP row undetermined for another reason, are not."""
    sp = _derivation("sp")[1]
    mup = replace(_derivation("mup")[1], unsound=sp.unsound)
    key = ("delta", "out.weight")
    assert _criteria("sp", sp)[key]["reported"] is True and coord.UNSOUND_REPORTED == ("sp",)
    row = _criteria("mup", mup)[key]
    assert row["undetermined"] and row["reported"] is False and row["passed"] is False
    sp = replace(sp, delta={k: v for k, v in sp.delta.items() if k != key[1]},
                 unsound={k: v for k, v in sp.unsound.items() if k != key})
    row = _criteria("sp", sp)[key]
    assert row["undetermined"] == "the derivation's delta exponent is None" and row["reported"] is False


def test_coord_compares_a_quantity_whose_violations_hold_along_width():
    """μP's residual multiplier 1 outgrows the stream over depth only (L^1/2): a width slope rests on nothing violated,
    so every row is compared (at the registered widths, which identify the logits' tie, `coord.law_drops`)."""
    derivation = _derivation("mup")[1]
    assert derivation.unsound and not derivation.unsound_along({"width": Fraction(1)})
    for row in _criteria("mup", derivation, LLAMA_WIDTHS).values():
        assert row["undetermined"] is None and row["violations"] == []


def _slope_criteria(arm, derivation, key, slope, widths=(128, 256, 512)):
    """The row of ``key`` when every RMS grows like width^slope (three noisy seeds)."""
    rng = np.random.default_rng(0)
    rms = {width: {k: _seeds(float(width) ** (slope if k == key else 1.0), rng) for k in KEYS} for width in widths}
    return _judged(arm, derivation, widths, rms)[key]


def test_coord_compares_a_row_resting_on_crossovers_one_sided():
    """The logits' change rests on Adam's sign law (its uses per step: the run's batch x sequence length, traced) and
    the head's propagation split (its fan-out: the vocabulary), identity claims whose dropped terms lower its local
    slope (`Derivation.crossover_reach`): its slope check passes up to SLOPE_TOLERANCE above the derived exponent,
    however far below; below, the law the crossovers declare (tied: a path mix, at Llama's registered widths RMS^2 =
    a + b1 n^-1 + ... + b4 n^-4) is fitted (a steep decay fails it). Each crossover's own minimum width is reported,
    not gated."""
    cfg = coord._config(_coord_args(log2_lr=-10), "llama", "mup", 128, 1, [128, 256, 512])
    derivation = _derivation("mup")[1]
    key = ("delta", "out.weight")
    found = derivation.crossover_reach("width")[key]
    assert {(r.crossover.claim, r.crossover.base[0].base) for r in found if r.crossover.tensor == "out.weight"} == {
        ("sign_update_coherence", cfg.batch_seqs * cfg.seq), ("propagation_split", cfg.vocab)}
    assert all(r.crossover.kind == "identity" and r.crossover.crossover is not None and r.direction == crossover.LOWERS
               for r in found)
    assert _slope_criteria("mup", derivation, key, 1.0, LLAMA_WIDTHS)["predicted"] == pytest.approx(0.0)
    assert coord.SLOPE_TOLERANCE == 0.15
    tolerance = coord.SLOPE_TOLERANCE
    edge, margin = _edge("mup", derivation, key, +1, LLAMA_WIDTHS)
    at_zero = _slope_criteria("mup", derivation, key, 0.0, LLAMA_WIDTHS)
    level = at_zero["low_side"][0]["level"]    # one family: the slope's margin at the run's level, as the fits
    assert margin == pytest.approx(stats.t.isf(level, 2) * at_zero["slope"]["se"]) and edge > tolerance
    for slope, holds in ((edge - 0.02, True), (edge + 0.02, False), (-1.15, True)):
        row = _slope_criteria("mup", derivation, key, slope, LLAMA_WIDTHS)
        assert row["measured"] == pytest.approx(slope, abs=0.02) and row["undetermined"] is None
        assert row["direction"] == crossover.LOWERS and _slope_holds(row) is holds
        (fit,) = row["low_side"]
        assert fit["law"] == FOURTH_ORDER and (slope < -1 or fit["a"] > 0)
        assert row["crossovers"] == [f"{r.crossover} (lowers)" for r in found]
        assert row["local_min_widths"] == [r.crossover.min_ratio(tolerance) * 128 for r in found]
    assert row["passed"] is False and fit["passed"] is False


FIRST_ORDER_SEEDS = len(LLAMA_WIDTHS) - 1    # a two-term law at Llama's widths: Hotelling needs seeds > p = 4
FOURTH_ORDER = "RMS^2 = a n^0 + b1 n^-1 + b2 n^-2 + b3 n^-3 + b4 n^-4"    # a tie's path mix at Llama's six widths


def _reached(derivation, key, *reaches):
    """A copy with ``key`` reached along width by ``reaches`` alone."""
    width = {**derivation.crossover_reach("width"), key: reaches}
    return replace(derivation, reach={**derivation.reach, "width": width})


def test_coord_compares_a_row_its_crossovers_raise_one_sided_below():
    """A crossover whose claim the row reads with a negative coefficient (a P_eff read as 1 / P_eff) raises its local
    slope: the slope check passes down to SLOPE_TOLERANCE below the derived exponent, however far above; above, the
    mirrored law (`Reach.law`: coefficient -1/2 on the logits' sign law, RMS^-4 = a + b n^-1) is fitted, and must hold
    with a significantly positive (FIRST_ORDER_SEEDS: its lack-of-fit test needs more seeds than its 3 df)."""
    derivation = _derivation("mup")[1]
    key = ("delta", "out.weight")
    (first, *_) = derivation.crossover_reach("width")[key]
    derivation = _reached(derivation, key, crossover.Reach(first.crossover, crossover.RAISES, Fraction(-1, 2)))
    rng = np.random.default_rng(0)
    kept = _law_row(derivation, key, lambda r: (0.03 + 0.15 / r) ** -0.5, FIRST_ORDER_SEEDS, rng)
    (fit,) = kept["low_side"]
    assert fit["law"] == "RMS^-4 = a n^0 + b n^-1" and kept["direction"] == crossover.RAISES
    assert kept["passed"] is True and kept["measured"] > 0.1
    edge, _ = _edge("mup", derivation, key, -1)
    for slope, holds in ((edge + 0.02, True), (edge - 0.02, False), (1.15, True)):
        assert _slope_holds(_slope_criteria("mup", derivation, key, slope)) is holds
    shrinking = _law_row(derivation, key, lambda r: r ** -0.4, FIRST_ORDER_SEEDS, rng)
    assert _slope_holds(shrinking) is False and shrinking["passed"] is False
    vanishing = _law_row(derivation, key, lambda r: 0.2 * r ** 0.5, FIRST_ORDER_SEEDS, rng)    # RMS^-4 ~ n^-1: a = 0
    assert _slope_holds(vanishing) is True and vanishing["passed"] is False


def test_a_raising_rows_decay_exclusion_tests_growth_on_its_open_side():
    """A raising row's slope check bounds it below (`coord.slope_check`), so the decay it must exclude is growth: RMS
    times n^+DECAY (`coord.decay_shift`). On RMS^-2 = a + b/r (a crossover raising the row: coefficient −1) the
    decayed fit's leading exponent is −2·DECAY, the law itself is excluded, and the law times n^+DECAY is not."""
    claim = crossover.Crossover("c", "delta", "width", "claim", "identity", Fraction(1), Fraction(1, 2), (), 0.5, 2,
                                None, (), True)
    reached = (crossover.Reach(claim, crossover.RAISES, Fraction(-1)),)
    ratios = [2.0 ** k for k in range(6)]
    law = (1 + 2 / np.asarray(ratios)) ** -0.5
    noise = np.exp(0.002 * np.random.default_rng(3).standard_normal((40, len(ratios))))
    level = coord.pass_level(0)
    for truth, excluded in ((law, True), (law * np.asarray(ratios) ** float(coord.DECAY), False)):
        why, (fit,), _ = coord.law_fit(reached, Fraction(0), ratios, truth * noise)
        assert why is None and fit["law"] == "RMS^-2 = a n^0 + b n^-1"
        assert fit["decayed"]["exponents"][0] == str(-2 * coord.DECAY)
        assert coord.decay_exclusion(fit, level)["D2_rejects"] is excluded


@pytest.mark.parametrize("case, reason", [
    ("mixed", "no one-sided reading along width: {} (the probes disagree in direction: per unit of the claim it "
              "falls by 1 when the claim is lowered and rises by -1 when raised, and moves by -1 with the whole gap "
              "lowered)"),
    ("both", "lower and raise"),
    ("breakpoint", "not derived, so neither is its law: {} (a breakpoint: the probes move it by 1 lowered and 2 raised "
                   "per unit of the claim)"),
    ("diverging", "not derived, so neither is its law: {} (the raised probe's sweep does not settle and its hops do "
                  "not grow periodically, so its response 5 gives the sign only)")])
def test_coord_reads_a_row_without_a_derived_one_sided_law_as_undetermined(case, reason):
    """A crossover moving the row's slope both ways (`crossover.MIXED`), crossovers lowering and raising it, or one
    whose coefficient is not derived (a breakpoint, a diverging raised sweep) give no one-sided reading or law:
    undetermined, naming each crossover with its cause (`crossover.reach`)."""
    derivation = _derivation("mup")[1]
    key = ("delta", "out.weight")
    (first, *_) = derivation.crossover_reach("width")[key]
    c = first.crossover
    step = crossover.PROBE * (c.leading - c.dropped)
    reaches = {"mixed": (crossover.reach(c, 0, -step, -step, -1),),
               "both": (first, crossover.Reach(c, crossover.RAISES, Fraction(-1, 2))),
               "breakpoint": (crossover.reach(c, 0, -step, 2 * step, -1),),
               "diverging": (crossover.reach(c, 0, 0, 5 * step, 0, diverging=True),)}[case]
    row = _slope_criteria("mup", _reached(derivation, key, *reaches), key, 1.0)
    assert row["passed"] is False and row["predicted"] is None and str(c) in row["undetermined"]
    assert reason.format(c) in row["undetermined"]


def _unsettled_raise(monkeypatch):
    """Report every raised probe's sweep (`solve._probed_rows`) as not settling, as a gain-1 cycle's does."""
    probed = solve._probed_rows

    def unsettled(along, probe, sweeps=None):
        rows, settled = probed(along, probe, sweeps)
        return rows, settled and (probe is None or probe[1] > 0)

    monkeypatch.setattr(solve, "_probed_rows", unsettled)


def test_a_diverging_raised_probe_names_its_cause_in_the_gate(monkeypatch):
    """A raised sweep that does not settle (`solve.PROBE_SWEEPS`) and whose hops do not grow periodically leaves the
    logits' change without a coefficient; coord's row names the crossovers and the cause."""
    _unsettled_raise(monkeypatch)
    monkeypatch.setattr(solve, "_hop_rates", lambda *args: None)
    derivation = _fresh_derivation("mup")[1]
    key = ("delta", "out.weight")
    found = derivation.crossover_reach("width")[key]
    assert found and all(r.coefficient is None and "do not grow periodically" in r.why for r in found)
    row = _slope_criteria("mup", derivation, key, 1.0)
    assert all(f"{r.crossover} ({r.why})" in row["undetermined"] for r in found)


def test_a_raised_sweep_reported_unsettled_whose_hops_settle_derives_the_same_coefficients(monkeypatch):
    """Llama's raised probes settle: read hop by hop (`solve._hop_rates`) they rise by nothing, so the coefficients
    are those of the settled sweeps."""
    expected = _derivation("mup")[1].crossover_reach("width")
    _unsettled_raise(monkeypatch)
    derivation = _fresh_derivation("mup")[1]
    assert derivation.crossover_reach("width") == expected
    assert any(r.coefficient is not None for rs in expected.values() for r in rs)
    assert crossover.CYCLE_RATE not in derivation.stated


@pytest.mark.parametrize("failure", ["fails", "does not settle"])
def test_a_failing_or_unsettled_probe_leaves_its_rows_mixed_naming_the_probe(monkeypatch, failure):
    probed = solve._probed_rows

    def failing_whole_gap(along, probe, sweeps=None):
        rows, settled = probed(along, probe, sweeps)
        if probe is None or probe[1] != 1:
            return rows, settled
        if failure == "fails":
            raise DerivationError("a test failure")
        return rows, False

    monkeypatch.setattr(solve, "_probed_rows", failing_whole_gap)
    derivation = _fresh_derivation("mup")[1]
    key = ("delta", "out.weight")
    why = ("its whole-gap probe's sweep fails (a test failure)" if failure == "fails"
           else f"its whole-gap probe's sweep does not settle within {solve.PROBE_SWEEPS} sweeps")
    found = derivation.crossover_reach("width")[key]
    assert found and all((r.direction, r.why) == (crossover.MIXED, why) for r in found)
    assert why in _slope_criteria("mup", derivation, key, 1.0)["undetermined"]


def test_coord_keeps_the_two_sided_check_for_a_row_without_crossovers():
    derivation = _derivation("mup")[1]
    key = ("forward", "out.weight")
    assert _slope_criteria("mup", derivation, key, 1.0)["predicted"] == pytest.approx(-0.5)
    assert coord.SLOPE_TOLERANCE == 0.15
    assert key not in derivation.crossover_reach("width")
    above, _ = _edge("mup", derivation, key, +1)
    below, _ = _edge("mup", derivation, key, -1)
    for slope, passes in ((below + 0.02, True), (below - 0.02, False), (above - 0.02, True), (above + 0.02, False)):
        row = _slope_criteria("mup", derivation, key, slope)
        assert row["direction"] is None and row["crossovers"] == [] and row["passed"] is passes


def _law_row(derivation, key, mean_square, seeds, rng, noise=0.005):
    """The judged row of ``key`` measured with RMS = sqrt(mean_square(n / 128)) times 1 + N(0, noise^2) per seed and
    width (multiplicative, at the measured seed spread); every other row's seeds as noisy at RMS 1."""
    rms = {width: {k: [(math.sqrt(mean_square(width / LLAMA_WIDTHS[0])) if k == key else 1.0)
                       * (1 + noise * rng.standard_normal()) for _ in range(seeds)] for k in KEYS}
           for width in LLAMA_WIDTHS}
    return _judged("mup", derivation, LLAMA_WIDTHS, rms)[key]


def test_coord_low_side_requires_the_crossover_laws_leading_term():
    """Below a one-sided row's derived exponent, the law its crossovers declare (the logits' change, a tie mixing paths
    read to fourth order at Llama's registered widths: RMS^2 = a + b1/n + ... + b4/n^4, `crossover.PATH_MIX`) must hold
    over the seeds with a leading term significantly positive: a change measured as that law, far below the derived 0,
    holds it (its decay exclusion, `coord.decay_exclusion`, is a separate pass-class test); one vanishing with width fails, fast (RMS^2 ~ 1/n^2: a = 0, the t-test, at 3 seeds) or slowly (RMS ~
    n^-0.3: the law does not fit, at 16 seeds, where `test_coord_mixed_low_side_fails_an_update_vanishing_with_width`
    shows its power), each passing the upper check. A single seed, or seeds that do not vary, give no standard error:
    undetermined. The lack of fit's level is this model's first look's fail share over its tests (here six: four slope
    checks, and two low-side fits, the stream's and the logits' change), the t-test's the look's pass share; the
    lack-of-fit D² is the distance of the seeds' residuals to
    the tie's null cone (`coord.mix_atoms`, the two-cone T±) against Hotelling's T²(1, 2) quantile."""
    derivation = _derivation("mup")[1]
    key = ("delta", "out.weight")
    rng = np.random.default_rng(0)
    kept = _law_row(derivation, key, lambda r: 0.05 + 0.15 / r, 3, rng)
    (fit,) = kept["low_side"]
    assert fit["passed"] is True and _slope_holds(kept) and kept["measured"] < -coord.SLOPE_TOLERANCE
    assert fit["level"] == coord.test_level(6, 0) and fit["df"] == 2 and fit["p"] == 1    # 4 slopes, 2 fits
    assert fit["pass_level"] == coord.pass_level(0)
    assert fit["threshold"] == pytest.approx(stats.t.isf(fit["pass_level"], 2)) and fit["t"] >= fit["threshold"]
    reached = derivation.crossover_reach("width")[key]
    assert {k: v for k, v in fit["mix"].items() if k != "lead"} == coord.mix_atoms(reached)
    assert fit["mix"]["lead"] == fit["exponents"][0]
    assert len(fit["centre"]) == 2 and fit["D2_reading"] == "numerical"
    assert fit["D2_threshold"] == pytest.approx(stats.t.isf(fit["level"] / 2, 2) ** 2)    # T²(1, n - 1) = t²
    assert fit["D2"] <= fit["D2_threshold"]
    assert fit["law"] == FOURTH_ORDER and fit["order"] == 4
    fast =_law_row(derivation, key, lambda r: 0.2 / r ** 2, 3, rng)
    (fit,) = fast["low_side"]
    assert _slope_holds(fast) is True and fast["passed"] is False and fit["t"] < fit["threshold"]
    slow = _law_row(derivation, key, lambda r: 0.2 * r ** -0.6, 16, rng)
    (fit,) = slow["low_side"]
    assert _slope_holds(slow) is True and slow["passed"] is False and fit["t"] >= fit["threshold"]
    assert fit["D2"] > fit["D2_threshold"]
    for count, noise in ((1, 0.005), (3, 0.0)):
        row = _law_row(derivation, key, lambda r: 0.05 + 0.15 / r, count, rng, noise)
        assert row["passed"] is False and row["low_side"] == [] and "no standard error" in row["undetermined"]


def test_coord_reads_a_row_on_a_gain_one_cycle_as_a_mix():
    """A row on a gain-1 cycle sums the paths through it k times, path k reading the claim with coefficient k mu (mu
    the growth per hop, `crossover.CYCLE_RATE`), with a path Gram matrix not derived: a mix (`crossover.PATH_MIX`) read
    through RMS^2 to the order its widths identify. The mHC stream's changes (mu = 1 on claims of power 2 and gap 1/2)
    get the derived power 2 and, at Llama's registered widths, drops 1/2, 1, 3/2 and 2: RMS^2 = a + b1/n + ... + b4/n^4.
    A row whose only mix is a cycle is fitted with that law, stating both, and its decay exclusion runs on the same
    family (`coord.decay_exclusion`)."""
    d = derive_for(conformance_graph(), ADAM, init_independent_of=("depth",))
    for key in (("delta", "res"), ("delta", "collapse")):
        reached = d.crossover_reach("width")[key]
        cycles = [r for r in reached if r.cycle]
        direction, power, gaps, why, mixed = coord.row_law(reached)
        assert cycles and why is None and direction == crossover.LOWERS and mixed
        assert (power, gaps) == (2, (Fraction(1, 2),))
        assert coord.law_drops(gaps, mixed, len(LLAMA_WIDTHS)) == (
            (Fraction(1, 2), Fraction(1), Fraction(3, 2), Fraction(2)), 4, None)
    key = ("delta", "out.weight")
    derivation = _derivation("mup")[1]
    (first, *rest) = derivation.crossover_reach("width")[key]
    reaches = (replace(first, tied=False, cycle=True), *(replace(r, tied=False) for r in rest))
    row = _law_row(_reached(derivation, key, *reaches), key, lambda r: 0.05 + 0.15 / r, 3, np.random.default_rng(0))
    (fit,) = row["low_side"]
    assert fit["law"] == FOURTH_ORDER and fit["order"] == 4
    assert fit["p"] == 1
    assert fit["passed"] is True and _slope_holds(row) and row["undetermined"] is None
    assert {crossover.CYCLE_RATE.name, crossover.PATH_MIX.name} <= set(row["stated"])
    assert fit["decayed"]["mix"] == {**fit["mix"], "lead": str(-2 * coord.DECAY)}


def test_a_mix_of_five_reaches_leaves_the_decay_not_excluded_at_ten_seeds():
    """The cost of `crossover.PATH_MIX`'s products at a real row's shape (llama's residual stream change: four tied
    reaches crossing at 12.57, one at 4.57, coefficient 1, power 2, gap 1/2): for the change 0.05 + 0.15/r at 10 seeds
    the five-factor family's wider wedge d⊙K sits nearer (its planned noncentrality, `seeds.decay_noncentrality`, is a
    fraction of one reach's), so the decay exclusion does not reject and the row does not pass; with one of those
    reaches the same exclusion is certified and the row passes. Both laws hold."""
    key = ("delta", "out.weight")
    derivation = _derivation("mup")[1]

    def reach(tensor, ratio):
        found = crossover.Crossover(tensor, "delta", "width", "claim", "identity", Fraction(1), Fraction(1, 2), (),
                                    ratio, 2, None, (), True)
        return crossover.Reach(found, crossover.LOWERS, Fraction(1), tied=True)

    five = tuple(reach(tensor, ratio) for tensor, ratio in (("wv", 12.566370614359178), ("wo", 12.566370614359178),
                                                             ("w1", 12.566370614359178), ("w3", 12.566370614359178),
                                                             ("w2", 4.569589314312427)))
    found = {}
    for name, reaches in (("one", five[:1]), ("five", five)):
        row = _law_row(_reached(derivation, key, *reaches), key, lambda r: 0.05 + 0.15 / r, 10,
                       np.random.default_rng(0))
        (fit,) = row["low_side"]
        assert fit["passed"] is True and _slope_holds(row)
        found[name] = row, fit
    assert found["one"][0]["passed"] is True and found["one"][1]["decay"]["D2_rejects"] is True
    five = found["five"][1]["decay"]
    assert found["five"][0]["passed"] is False and five["D2_rejects"] is False
    assert 0 < seeds.decay_noncentrality(found["five"][1]) < seeds.decay_noncentrality(found["one"][1]) / 2


def test_coord_reads_a_mixed_row_through_its_rms_squared_whatever_its_coefficients():
    """A mix's law is its RMS^2, a polynomial in the paths' z (`crossover.PATH_MIX`), so its power is 2 and its gap
    p (leading - dropped) / 2 whatever coefficient its reaches carry: tied reaches of coefficients 1/2 and 1 (unmixed
    laws of powers 4 and 2, undetermined together) give one RMS^2 law."""
    key = ("delta", "out.weight")
    first, second = _derivation("mup")[1].crossover_reach("width")[key]
    halved = replace(first, coefficient=Fraction(1, 2))
    gap = Fraction(first.crossover.power) * (first.crossover.leading - first.crossover.dropped) / 2
    assert coord.row_law((halved, second)) == (crossover.LOWERS, 2, (gap,), None, True)
    unmixed = coord.row_law((replace(halved, tied=False), replace(second, tied=False)))
    assert unmixed[1] is None and "different powers" in unmixed[3]


def test_coord_reads_a_row_without_a_mix_to_first_order():
    """A row no tied or cyclic reach mixes keeps the first-order law, without `crossover.PATH_MIX`, and an exact null
    (K = {0}: its D² is Hotelling's T²); a mixed one at three widths, which identify only the first order, is
    undetermined."""
    key = ("delta", "out.weight")
    derivation = _derivation("mup")[1]
    found = derivation.crossover_reach("width")[key]
    assert all(r.tied and not r.cycle for r in found)
    row = _law_row(_reached(derivation, key, *(replace(r, tied=False) for r in found)), key,
                   lambda r: 0.05 + 0.15 / r, FIRST_ORDER_SEEDS, np.random.default_rng(0))
    (fit,) = row["low_side"]
    assert fit["law"] == "RMS^2 = a n^0 + b n^-1" and fit["order"] == 1 and row["passed"] is True
    ys = np.array([row["rms"][str(w)] for w in LLAMA_WIDTHS]).T ** 2
    z = ys @ coord.lack_of_fit_basis(fit["exponents"], fit["ratios"], np.ones(len(LLAMA_WIDTHS)))     # v = r^0
    centre = z.mean(axis=0)
    assert "mix" not in fit and fit["D2_reading"] == "Hotelling's T², exact"
    assert fit["p"] == len(LLAMA_WIDTHS) - 2
    assert fit["D2"] == pytest.approx(len(z) * centre @ np.linalg.solve(np.cov(z, rowvar=False), centre), rel=1e-9)
    assert "normaliser" not in fit and np.asarray(fit["map"]) == pytest.approx(coord.lack_of_fit_basis(
        fit["exponents"], fit["ratios"], np.ones(len(LLAMA_WIDTHS))))
    assert crossover.PATH_MIX.name not in row["stated"]
    mixed = _slope_criteria("mup", _derivation("mup")[1], key, -0.5)
    assert mixed["passed"] is False and mixed["low_side"] == []
    assert mixed["undetermined"] == ("its 3 widths do not identify the second order of its path mix, where a mix first "
                                     "departs from a pure power (`crossover.PATH_MIX`)")


def test_coord_reads_a_mixed_row_of_several_gaps_as_undetermined():
    """The null set is derived for one gap (`crossover.PATH_MIX`): a tie of gaps 1/2 and 1, whose second order
    six widths identify, is undetermined, naming why."""
    derivation = _derivation("mup")[1]
    key = ("delta", "out.weight")
    first, second = derivation.crossover_reach("width")[key]
    changed = replace(second, crossover=replace(second.crossover, dropped=Fraction(0)))
    derivation = _reached(derivation, key, first, changed)
    widths = LLAMA_WIDTHS
    assert len(widths) == 6
    gaps = coord.row_law(derivation.crossover_reach("width")[key])[2]
    assert gaps == (Fraction(1, 2), Fraction(1)) and coord.law_drops(gaps, True, len(widths))[2] is None
    rng = np.random.default_rng(0)
    row = _judged("mup", derivation, widths, {width: {k: _seeds(1.0, rng) for k in KEYS} for width in widths})[key]
    assert row["passed"] is False and row["low_side"] == [] and row["undetermined"] == (
        "its path mix has several gaps; the null set its lack-of-fit test rests on is derived for one gap "
        "(`crossover.PATH_MIX`)")


MIX_CROSSOVER = 4.0     # the claim's crossover ratio: `crossover.PATH_MIX`'s family has beta <= 4 (power 2, gap 1/2)


def _mix_reaches(paths):
    """The reaches of a mix of ``paths`` paths on one claim of power 2 and gap 1/2 (u = 1/r), kappa 1, crossing over
    at MIX_CROSSOVER: a tie for two paths, else a gain-1 cycle through ``paths`` - 1 distinct mixers (M)."""
    def reach(tensor):
        found = crossover.Crossover(tensor, "delta", "width", "claim", "identity", Fraction(1), Fraction(1, 2), (),
                                    MIX_CROSSOVER, 2, None, (), True)
        return crossover.Reach(found, crossover.LOWERS, Fraction(1), tied=paths == 2, cycle=paths > 2)
    return tuple(reach(f"mixer{k}") for k in range(max(1, paths - 1)))


NOISE = 0.005       # the measured per-seed spread of an RMS, multiplicative
EACH_MODEL = pytest.mark.parametrize("arch", coord.ARCHS)    # at each model's registered widths (`coord.WIDTHS`)


def _ratios(arch):
    return [width / coord.WIDTHS[arch][0] for width in coord.WIDTHS[arch]]


def _drops(arch):
    """A tie's dropped exponents at ``arch``'s widths, to the order they identify (1/2 .. 2 at six, 1/2 .. 3/2 at
    five)."""
    return coord.law_drops((Fraction(1, 2),), True, len(_ratios(arch)))[0]


def _mixed_fit(arch, rms, paths=2, lead=0):
    """The low-side fit of ``rms`` (per seed, the RMS at ``arch``'s widths) on a mix of ``paths`` paths
    (`_mix_reaches`), against its null family (`coord.low_side`), at the exponent ``lead`` (−DECAY: the decay
    exclusion's fit)."""
    return _fit_on(arch, rms, _mix_reaches(paths), lead)


def _fit_on(arch, rms, reached, lead=0):
    """The low-side fit of ``rms`` at ``arch``'s widths against the null family of the ``reached`` crossovers."""
    return coord.low_side(lead, 2, [float(x) for x in _drops(arch)], _ratios(arch), rms, coord.mix_atoms(reached))


def _cov(arch, correlated):
    """The seeds' noise covariance across ``arch``'s widths: independent NOISE, or widths sharing a seed's data
    stream (correlation 0.9)."""
    k = len(coord.WIDTHS[arch])
    return NOISE ** 2 * ((0.1 * np.eye(k) + 0.9) if correlated else np.eye(k))


def _mixed_rates(arch, rms, seeds, draws, rng, level=None, correlated=False):
    """The rate at which ``rms`` (of the width ratio), measured at ``arch``'s registered widths with multiplicative
    Gaussian noise (`_cov`), fails the law of a tie of power 2 and gap 1/2 (`coord.fit_passes`: its t-test or lack of
    fit) at ``level`` (default: the first look's fail level of one fit)."""
    mean = np.array([rms(r) for r in _ratios(arch)])
    cov = _cov(arch, correlated)
    level = coord.test_level(1, 0) if level is None else level
    failed = 0
    for _ in range(draws):
        fit = _mixed_fit(arch, mean * (1 + rng.multivariate_normal(np.zeros(len(mean)), cov, size=seeds)), 2)
        failed += not coord.fit_passes(fit, level, level)
    return failed / draws


def _gram_mix(gram, beta):
    """RMS(r) of RMS^2 = sum_ij G_ij z^(i+j), z^2 = 1 + beta / r (`crossover.PATH_MIX`, p = 2, gap 1/2, kappa 1)."""
    gram = np.asarray(gram, dtype=float)
    k = np.arange(len(gram))
    return lambda r: math.sqrt(float(((1 + beta / r) ** ((k[:, None] + k) / 2) * gram).sum()))


def _paths(weights):
    """The Gram matrix of parallel paths of RMS ``weights`` (adding in RMS)."""
    return np.outer(weights, weights)


FIVE = np.ones(5)
MIXES = {    # inside `crossover.PATH_MIX`'s family: G >= 0, beta <= 4 (a tie: two paths; a cycle: five, four mixers)
    "pure": ([[0, 0], [0, 0.1]], 1.0),                    # RMS^2 = 0.1 + 0.1 / r: exact at first order
    "tie": (_paths([1, 1]), 1.0),                         # slope -0.06
    "light tie": (_paths([0.2, 1]), 0.3),                 # -0.04
    "orthogonal tie": (np.eye(2), 1.0),
    "cycle": (_paths(FIVE), 0.1),                         # four passes of a cycle: -0.03
    "far cycle": (_paths(np.arange(5) ** 2 + 0.1), 0.1),  # far-weighted: -0.05
    "steep cycle": (_paths(FIVE), 1.0),                   # -0.26
    "halving cycle": (_paths(0.5 ** np.arange(5)), 1.0),
    "steep tie": (_paths([1, 1]), 3.0),                   # -0.13
    "steepest tie": (_paths([0, 1]), 4.0),                # the family's steepest: -0.27
}
OUTSIDE = {    # outside it: a larger beta, or paths cancelling in part
    "wide tie": (_paths([1, 1]), 10.0),                   # -0.23
    "cancelling tie": ([[1, -0.8], [-0.8, 1]], 3.0),        # correlation -0.8 (-0.3 and -0.5 stay within the bound)
}


def _mix_coordinates(arch, mean_square, paths=2):
    """(the null cone's generators, the mean's coordinates Mᵀm, M) of a mix of ``paths`` paths (`_mix_reaches`,
    `coord.mix_atoms`) at ``arch``'s widths, M = diag(1/m) [e_W, Q] at the mean ``mean_square`` (a gate's map at a
    normaliser on the mean)."""
    ratios = _ratios(arch)
    q = coord.lack_of_fit_basis([-2.0 * float(d) for d in (0, *_drops(arch))], ratios, mean_square)
    mapping = np.column_stack([np.eye(len(ratios))[-1], q]) / np.asarray(mean_square)[:, None]
    return coord.cone_generators(_family(arch, _mix_reaches(paths)), mapping), mapping.T @ mean_square, mapping


def _family(arch, reached):
    """A fit's family fields (ratios, exponents, mix with lead 0) of the crossovers ``reached`` at ``arch``'s widths."""
    return {"ratios": _ratios(arch), "exponents": [0.0], "mix": {**coord.mix_atoms(reached), "lead": "0"}}


def _in_cones(generators, mu, mapping):
    """Whether coordinates ``mu`` lie in the numerical K ∪ −K (``generators``) at unit covariance, within rounding:
    d² ≤ (W eps)² (1 + |μ|²)."""
    distance = coord.two_cone_distance(mu, np.eye(len(mu)), generators)
    return bool(distance <= (len(mapping) * np.finfo(float).eps) ** 2 * (1 + mu @ mu))


def _in_null(arch, mix):
    """Whether a row of true RMS² the Gram ``mix`` at ``arch``'s widths lies in the null set of a mix of its paths
    (`_in_cones`)."""
    gram, beta = mix
    mean_square = np.array([_gram_mix(gram, beta)(r) ** 2 for r in _ratios(arch)])
    generators, mu, mapping = _mix_coordinates(arch, mean_square, len(gram))
    return _in_cones(generators, mu, mapping)


@EACH_MODEL
@pytest.mark.parametrize("mix", MIXES)
def test_coord_mixed_null_set_contains_its_stated_family(arch, mix):
    """`crossover.PATH_MIX`'s family lies in `coord.mix_atoms`' cone: every mix's mean is in the null set, so the test
    holds its level on it at every seed count and covariance (`coord.lack_of_fit`)."""
    assert _in_null(arch, MIXES[mix])


@EACH_MODEL
@pytest.mark.parametrize("mix", OUTSIDE)
def test_coord_mixed_null_set_excludes_mixes_outside_its_stated_family(arch, mix):
    """The family's boundary is real: a tie past its beta bound (10 > 4) or with paths cancelling in part lies outside
    the null set, so enough seeds fail it."""
    assert not _in_null(arch, OUTSIDE[mix])


def _boundary(arch, reached, end):
    """RMS(r) of a row on an edge of the null cone of the crossovers ``reached`` at ``arch``'s widths (p = 1: a wedge,
    whose edges are where the level binds): the atom f(beta) of its smallest (``end`` 0) or largest (1) cross-section
    slope over `coord.family_atoms`' grid."""
    ratios = np.asarray(_ratios(arch))
    atoms = coord.family_atoms(_family(arch, reached)).T
    mapping = _mix_coordinates(arch, np.ones(len(ratios)))[2]
    slopes = [(mapping.T @ f)[1] / (mapping.T @ f)[0] for f in atoms]
    return dict(zip(ratios, np.sqrt(atoms[int(np.argmax(slopes) if end else np.argmin(slopes))]))).__getitem__


@EACH_MODEL
@pytest.mark.parametrize("end", [0, 1], ids=["low edge", "high edge"])
@pytest.mark.parametrize("correlated", [False, True], ids=["independent", "correlated"])
def test_coord_mixed_low_side_holds_its_level_on_the_null_cones_edge(arch, end, correlated):
    """At level 0.05 and 10 seeds, a row on an edge of its null cone fails the lack of fit (or the t-test) at most at
    the level (four binomial standard errors; p37 (27)), at independent and strongly correlated widths. The level
    binds near the edge: at least half of it is an empirical detector check (one side of the t across the edge), not a
    consequence of the upper bound."""
    draws, level = 4000, 0.05
    rate = _mixed_rates(arch, _boundary(arch, _mix_reaches(2), end), 10, draws, np.random.default_rng(5), level,
                        correlated)
    se = math.sqrt(level * (1 - level) / draws)
    assert level / 2 - 4 * se <= rate <= level + 4 * se


def _null_point(arch, rng, paths):
    """A random mean of RMS² in a mix's null family (`coord.mix_atoms` of ``paths`` paths) at ``arch``'s widths: each
    atom's weight 0 with probability 1/2, else exponential, at each factor's beta uniform over its bound (one atom at
    least)."""
    u, family = coord._family(_family(arch, _mix_reaches(paths)))
    weights = rng.exponential(size=len(family)) * (rng.random(len(family)) < 0.5)
    weights[rng.integers(len(weights))] += rng.exponential()
    return sum(g * np.prod([np.ones_like(u), *((1 + rng.uniform(0, bound) * u) ** a for a, bound in atom)], axis=0)
               for g, atom in zip(weights, family))


# about the gate's per-test level (`coord.test_level` over a model's tests); at 4000 draws its check catches only a rate
# of about 7 times it (three of 4000 rejections pass): a gross failure, such as an uncertified rejection rule
REGISTERED_LEVEL = 1.15e-4


@EACH_MODEL
@pytest.mark.parametrize("paths", [2, 5], ids=["tie", "cycle"])
def test_coord_mixed_lack_of_fit_holds_its_level_at_random_points_of_its_null_family(arch, paths):
    """p37 Theorem 9 through the shipped path (`coord.low_side`, `coord.lack_of_fit`): rows whose mean is a random point
    of the null family (random beta and Gram weights, singletons and mixtures, `_null_point`), 10 seeds of strongly
    correlated multiplicative noise, fail the lack of fit at most at the level within
    four binomial standard errors, at 0.05, 0.01 and about the registered per-test level, 4000 draws each (certified
    rejections and undetermined certificates, both failing the gate: `coord.lack_of_fit_fails`). The detector fires: the tie times n^-DECAY at 16 seeds fails the same
    family's lack of fit at 0.05 in at least 90 % of 500 draws."""
    rng = np.random.default_rng(21)
    ratios, cov = _ratios(arch), _cov(arch, True)

    def fitted(mean, seeds):
        return _mixed_fit(arch, np.sqrt(mean * (1 + rng.multivariate_normal(np.zeros(len(mean)), cov, size=seeds))),
                          paths)

    draws, levels = 4000, (0.05, 0.01, REGISTERED_LEVEL)
    rejected = _lack_of_fit_failures([fitted(_null_point(arch, rng, paths), 10) for _ in range(draws)], levels)
    for level, hits in rejected.items():
        assert hits / draws <= level + 4 * math.sqrt(level * (1 - level) / draws), (level, hits)
    tie = _gram_mix(*MIXES["tie"])
    decayed = np.array([tie(r) ** 2 * r ** (-2 * coord.DECAY) for r in ratios])
    fired = sum(coord.lack_of_fit(fitted(decayed, 16), 0.05)["D2_rejects"] for _ in range(500))
    assert fired / 500 >= 0.9


def _lack_of_fit_failures(fits, levels):
    """Per level, how many of ``fits`` the shipped gate fails on its lack of fit (`coord.fit_passes`: a certified
    rejection or an undetermined certificate, `coord.lack_of_fit_fails`)."""
    failed = dict.fromkeys(levels, 0)
    for fit in fits:
        for level in levels:
            coord.fit_passes(fit, level, level)
            failed[level] += coord.lack_of_fit_fails(fit)
    return failed


def _interval(value):
    """An mpmath interval holding the rational ``value``."""
    value = Fraction(value)
    return iv.mpf(value.numerator) / value.denominator


TAYLOR_ORDER = 10     # `_section_bound`'s Taylor form, the order per factor of a one-factor atom (split among more)


def _section_bound(fit, sign, tolerance=Fraction(1, 10 ** 24), splits=5000):
    """A Fraction at least max sign·h over a mixed ``fit``'s stated family (exact rate, exponents, lead and ratios),
    h = (Mᵀf)₁ / (Mᵀf)₀, by branch and bound on each atom's box of betas in 300-bit outward intervals: a box's bound is
    the smallest of the per-term product of its factors' monotone endpoint hulls, the product of the factors' Taylor
    forms of order TAYLOR_ORDER over the factor count (coefficients at the midpoint, the last enclosed on the box; tight
    where the terms cancel to a flat extreme, as an atom does at beta = 0 to the law's order), and, for integer
    exponents a, the polynomial form Σ c_α beta^α / Π (1 + beta_k u_W)^a_k, whose coefficients cancel to the working
    precision (an atom in the law's span, h ≡ 0, is a face no hull resolves); boxes split their widest factor
    (relative to its bound) until the largest bound is within ``tolerance`` Σ|k| of the best point value over every
    atom (a failure past ``splits`` per atom)."""
    prec, iv.prec = iv.prec, 300
    try:
        rate, lead = _interval(Fraction(fit["mix"]["rate"])), _interval(Fraction(fit["mix"]["lead"]))
        logs = [iv.log(_interval(r)) for r in fit["ratios"]]
        u = [iv.exp(-rate * x) for x in logs]
        k = [sign * _interval(Fraction(row[1]) / Fraction(fit["map"][-1][0])) * iv.exp(lead * (x - logs[-1]))
             for row, x in zip(fit["map"], logs)]       # M's amplitude column is e_W / v_W
        scale = sum(abs(_fraction(kw.b)) for kw in k)

        def factor(a, beta):
            """Per width, ((1 + beta u_w) / (1 + beta u_W))^a at the interval ``beta``."""
            return [iv.exp(a * (iv.log(1 + beta * uw) - iv.log(1 + beta * u[-1]))) for uw in u]

        def point(atom, betas):
            """h's enclosure at ``betas`` (Fractions, one per factor)."""
            values = [factor(a, _interval(b)) for (a, _, _), b in zip(atom, betas)]
            return sum((kw * math.prod((v[w] for v in values), start=iv.mpf(1)) for w, kw in enumerate(k)), iv.mpf(0))

        def series(a, uw, centre, order):
            """((1 + (centre + t) u_w) / (1 + (centre + t) u_W))^a's Taylor coefficients in t to ``order`` (an
            interval ``centre``: each coefficient's enclosure over it), the series of e^(a L), L = log((1 + beta u_w)
            / (1 + beta u_W))."""
            x, y = uw / (1 + centre * uw), u[-1] / (1 + centre * u[-1])
            logs = [iv.log(1 + centre * uw) - iv.log(1 + centre * u[-1])]
            logs += [(-1) ** (j + 1) * (x ** j - y ** j) / j for j in range(1, order + 1)]
            powers = [iv.exp(a * logs[0])]
            for n in range(1, order + 1):
                powers.append(sum(j * a * logs[j] * powers[n - j] for j in range(1, n + 1)) / n)
            return powers

        def upper(atom, box):
            spans = [iv.mpf([_interval(b1).a, _interval(b2).b]) for b1, b2 in box]
            mids = [_interval((b1 + b2) / 2) for b1, b2 in box]
            hulls = []
            for (a, _, _), (b1, b2) in zip(atom, box):
                ends = zip(factor(a, _interval(b1)), factor(a, _interval(b2)))
                hulls.append([iv.mpf([_interval(min(_fraction(x.a), _fraction(y.a))).a,
                                      _interval(max(_fraction(x.b), _fraction(y.b))).b]) for x, y in ends])
            hull = sum(_fraction((kw * math.prod((h[w] for h in hulls), start=iv.mpf(1))).b) for w, kw in enumerate(k))
            order = max(1, TAYLOR_ORDER // len(atom))
            total = {}
            for kw, uw in zip(k, u):
                poly = {(): kw}
                for (a, _, _), mid, span in zip(atom, mids, spans):
                    coefficients = [*series(a, uw, mid, order)[:-1], series(a, uw, span, order)[-1]]
                    poly = {key + (j,): c * x for key, c in poly.items() for j, x in enumerate(coefficients)}
                for key, c in poly.items():
                    total[key] = total.get(key, iv.mpf(0)) + c
            steps = [span - mid for span, mid in zip(spans, mids)]
            found = [hull, _fraction(sum((c * math.prod((s ** j for s, j in zip(steps, key)), start=iv.mpf(1))
                                          for key, c in total.items()), iv.mpf(0)).b)]
            powers = [exact for _, exact, _ in atom]
            if all(x.denominator == 1 and x >= 0 for x in powers):
                moments = [sum((kw * uw ** j for kw, uw in zip(k, u)), iv.mpf(0)) for j in range(int(sum(powers)) + 1)]
                numerator = sum((moments[sum(alpha)] * math.prod(math.comb(int(x), j) * span ** j
                                                                 for x, j, span in zip(powers, alpha, spans))
                                 for alpha in product(*(range(int(x) + 1) for x in powers))), iv.mpf(0))
                denominator = math.prod(((1 + span * u[-1]) ** int(x) for x, span in zip(powers, spans)),
                                        start=iv.mpf(1))
                found.append(_fraction((numerator / denominator).b))
            return min(found)

        atoms = [[(_interval(Fraction(a)), Fraction(a), _fraction(iv.exp(rate * iv.log(_interval(ratio))).b))
                  for a, ratio in atom] for atom in fit["mix"]["atoms"]]
        best = max(_fraction(point(atom, corner).a)
                   for atom in atoms for corner in ([Fraction(0)] * len(atom), [top for _, _, top in atom]))
        best_overall = []
        for atom in atoms:
            tops = [top for _, _, top in atom]
            if not atom:
                best_overall.append(_fraction(point([], []).b))
                continue
            root = tuple((Fraction(0), top) for top in tops)
            heap = [(-upper(atom, root), root)]
            for _ in range(splits):
                bound, box = heap[0]
                if -bound <= best + tolerance * scale:
                    break
                heappop(heap)
                split = max(range(len(box)), key=lambda j: (box[j][1] - box[j][0]) / tops[j])
                b1, b2 = box[split]
                mid = (b1 + b2) / 2
                best = max(best, _fraction(point(atom, [(x + y) / 2 for x, y in box]).a))
                for half in ((b1, mid), (mid, b2)):
                    part = (*box[:split], half, *box[split + 1:])
                    heappush(heap, (-upper(atom, part), part))
            else:
                raise AssertionError(f"the reference section bound did not converge on atom {atom}")
            best_overall.append(-heap[0][0])
        return max(best_overall)
    finally:
        iv.prec = prec


def _fraction(x):
    """The exact value of an mpmath interval's degenerate endpoint (or a raw mpf)."""
    return Fraction(*libmp.to_rational(x._mpi_[0] if hasattr(x, "_mpi_") else x._mpf_))


def _slope_range(fit):
    """(low, high), Fractions: an outer enclosure of a mixed ``fit``'s cross-section (`_section_bound`; data-free, so
    cached on the family and map)."""
    return _family_slope_range(json.dumps([fit["map"], fit["mix"], fit["ratios"]]))


@cache
def _family_slope_range(key):
    """`_slope_range` on its fields as JSON."""
    mapping, mix, ratios = json.loads(key)
    fit = {"map": mapping, "mix": mix, "ratios": ratios}
    return -_section_bound(fit, -1), _section_bound(fit, 1)


def _exact_two_cone(fit, digits=50):
    """(d²(Z̄, K'), d²(−Z̄, K')) per seed at ``digits`` digits, Z_s = Mᵀy_s from the recorded floats and K' ⊇ K the
    wedge of `_slope_range`: each at most that side's exact distance to K."""
    low, high = _slope_range(fit)
    with mp.workdps(digits):
        low, high = (mp.mpf(x.numerator) / x.denominator for x in (low, high))      # within 10^-50 of the bounds
        mapping = mp.matrix([[mp.mpf(x) for x in row] for row in fit["map"]])
        zs = [mapping.T * mp.matrix([mp.mpf(y) for y in seed]) for seed in fit["samples"]]
        mean = sum(zs, mp.matrix(2, 1)) / len(zs)
        inverse = (sum(((z - mean) * (z - mean).T for z in zs), mp.matrix(2, 2)) / (len(zs) - 1)) ** -1

        def distance(x):
            if x[0] >= 0 and low * x[0] <= x[1] <= high * x[0]:
                return mp.mpf(0)
            gains = []
            for edge in (low, high):
                ray = mp.matrix([1, edge])
                gains.append(max((ray.T * inverse * x)[0], 0) ** 2 / (ray.T * inverse * ray)[0])
            return (x.T * inverse * x)[0] - max(gains)

        return distance(mean), distance(-mean)


def _two_reaches():
    """Two tied reaches of one gap (power 2, gap 1/2) with different coefficients (1 and 1/2) and ratios (4 and 9)."""
    found = []
    for name, coefficient, ratio in (("a", Fraction(1), 4.0), ("b", Fraction(1, 2), 9.0)):
        claim = crossover.Crossover(name, "delta", "width", "claim", "identity", Fraction(1), Fraction(1, 2), (),
                                    ratio, 2, None, (), True)
        found.append(crossover.Reach(claim, crossover.LOWERS, coefficient, tied=True))
    return tuple(found)


FAMILIES = {"tie": _mix_reaches(2), "cycle": _mix_reaches(5), "two reaches": _two_reaches()}


def _integer_reaches(count):
    """``count`` tied reaches of one gap (power 2, gap 1/2) of coefficient 2, so every exponent s κ / p is 1 or 2:
    `_section_bound`'s polynomial form resolves each atom whatever its factor count; ratios 4, 9, 2."""
    return tuple(crossover.Reach(crossover.Crossover(f"r{k}", "delta", "width", "claim", "identity", Fraction(1),
                                                     Fraction(1, 2), (), ratio, 2, None, (), True),
                                 crossover.LOWERS, Fraction(2), tied=True) for k, ratio in zip(range(count), (4.0, 9.0, 2.0)))
REFERENCE_FACTORS = 2     # `_section_bound` resolves atoms of at most this many factors (`_outer_two_cone`)


def _outer_two_cone(fit):
    """`_exact_two_cone` where `_section_bound` resolves ``fit``'s family (atoms of at most REFERENCE_FACTORS factors),
    else None. Past it an atom holds ridges off the corner where h ≡ 0 (equal betas whose exponents sum to an integer
    within the law's order: there it is a polynomial of the law); where a ridge is the section's extreme the
    reference's monomial-wise Taylor range is 2 c r² across it, so reaching its tolerance needs boxes of r ~
    (tolerance / c)^(1/2) along the whole ridge (about 10^12 per ridge at 10^-24)."""
    if max(len(atom) for atom in fit["mix"]["atoms"]) > REFERENCE_FACTORS:
        return None
    return _exact_two_cone(fit)


def test_coord_mixed_null_set_contains_a_path_reading_several_reaches():
    """A path may read every crossover reaching its row (`crossover.PATH_MIX`): RMS = 1 + (1 + 4/r)^(3/2)
    (1 + 9/r)^(3/2), a constant path and one reading two tied claims (coefficient 3, power 2, gap 1/2, ratios 4 and 9), lies in the
    null set (`coord.mix_atoms`), and 30 seeds of 0.1 % multiplicative noise on RMS² at Llama's widths do not fail its
    lack of fit at 0.05 through the shipped path (`coord.law_fit`, `coord.lack_of_fit`)."""
    reached = []
    for name, ratio in (("a", 4.0), ("b", 9.0)):
        claim = crossover.Crossover(name, "delta", "width", "claim", "identity", Fraction(1), Fraction(1, 2), (),
                                    ratio, 2, None, (), True)
        reached.append(crossover.Reach(claim, crossover.LOWERS, Fraction(3), tied=True))
    ratios = np.asarray(_ratios("llama"))
    law = (1 + (1 + 4 / ratios) ** 1.5 * (1 + 9 / ratios) ** 1.5) ** 2
    ys = law * (1 + 0.001 * np.random.default_rng(0).standard_normal((30, len(ratios))))
    why, (fit,), _ = coord.law_fit(tuple(reached), Fraction(0), ratios.tolist(), np.sqrt(ys))
    assert why is None
    mapping = np.asarray(fit["map"])
    assert _in_cones(coord.cone_generators(fit, mapping), mapping.T @ law, mapping)
    assert coord.lack_of_fit(fit, 0.05)["D2_rejects"] is False


@pytest.mark.parametrize("family", FAMILIES)
def test_coord_mixed_lack_of_fit_rejects_only_on_a_certified_bound_below_the_exact_statistic(family):
    """`coord.lack_of_fit` on mixed rows near and past their threshold (the tie times n^-d at 10 seeds, d swept, both
    models, against ``family``'s null cone): it never rejects where the numerical inner cone's T± is within the
    threshold (there it reports the screen's T± against the outer wedge `coord.outer_section`, at most the inner
    cone's); every rejection's certified D² is at most n min over the sides of `_outer_two_cone` (an outer cone at
    50 digits, so at most the exact T±), where the reference resolves the family, else at most the numerical T± (the
    inner cone's, at least the exact); where it resolves it, every row whose outer T± clears the threshold by 1 % is
    rejected (the certificate loses little); some rejections occur. Where it does not (the cycle's four half-integer
    factors) this is a numerical-consistency check only: three-factor atoms are checked against the exact reference
    in `test_coord_mixed_lack_of_fit_on_three_factor_atoms_against_an_exact_reference`."""
    rng = np.random.default_rng(23)
    tie = _gram_mix(*MIXES["tie"])
    rejections = 0
    for arch in coord.ARCHS:
        ratios = _ratios(arch)
        law = np.array([tie(r) ** 2 for r in ratios])
        for decay in (0.0, 0.02, 0.05, 0.1, 0.2, 0.3):
            ys = law * np.asarray(ratios) ** (-2 * decay) * (1 + NOISE * rng.standard_normal((10, len(ratios))))
            fit = _fit_on(arch, np.sqrt(ys), FAMILIES[family])
            found = coord.lack_of_fit(fit, 0.05)
            generators = coord.cone_generators(fit, fit["map"])
            numerical = 10 * float(coord.two_cone_distance(fit["centre"], fit["cov"], generators))
            assert found["D2_rejects"] is (found["D2_reading"] == "certified lower bound")
            if numerical <= found["D2_threshold"]:
                screened = 10 * float(coord.two_cone_distance(fit["centre"], fit["cov"], coord.outer_section(fit)))
                assert not found["D2_rejects"] and found["D2"] == pytest.approx(screened, rel=1e-12)
                assert screened <= numerical * (1 + 1e-9)
                continue
            sides = _outer_two_cone(fit)
            if sides is None:      # the numerical T±, its float rounding
                assert not found["D2_rejects"] or found["D2_threshold"] < found["D2"] <= numerical * (1 + 1e-9)
                rejections += found["D2_rejects"]
                continue
            outer = 10 * min(sides)
            assert found["D2_rejects"] or outer < 1.01 * found["D2_threshold"]
            if found["D2_rejects"]:
                rejections += 1
                # D2 is the certified Fraction rounded to a float (one ulp); the numerical cone's value, its float rounding
                assert found["D2_threshold"] < found["D2"] <= outer * (1 + 2 ** -52) and outer <= numerical * (1 + 1e-9)
    assert rejections >= 3


@pytest.mark.slow
def test_coord_mixed_lack_of_fit_on_three_factor_atoms_against_an_exact_reference():
    """Multifactor certification against an independent truth: three reaches whose exponents are integers
    (`_integer_reaches`), so every atom of up to three factors is resolved by the reference (`_outer_two_cone`, an
    outer cone at 50 digits). Rows of the tie's law times n^{2d} (d = 0.3, 0.05: outside K, 10 seeds) and n^{-0.2}
    (inside) at Llama's widths: a rejection's certified D² lies above the threshold and at most n min over the sides
    of the outer two-cone distance (so at most the exact T±), every row whose outer T± clears the threshold by 1 % is
    rejected, and the row inside K passes as a decided non-rejection."""
    rng = np.random.default_rng(23)
    tie = _gram_mix(*MIXES["tie"])
    ratios = np.asarray(_ratios("llama"))
    law = np.array([tie(r) ** 2 for r in ratios])
    rejected = []
    for decay in (-0.3, -0.05, 0.2):
        ys = law * ratios ** (-2 * decay) * (1 + NOISE * rng.standard_normal((10, len(ratios))))
        fit = _fit_on("llama", np.sqrt(ys), _integer_reaches(3))
        assert max(len(atom) for atom in fit["mix"]["atoms"]) == 3
        found, outer = coord.lack_of_fit(fit, 0.05), 10 * min(_exact_two_cone(fit))
        assert not found["D2_undetermined"]
        assert found["D2_rejects"] or outer < 1.01 * found["D2_threshold"]
        if found["D2_rejects"]:
            assert found["D2_threshold"] < found["D2"] <= outer * (1 + 2 ** -52)
        rejected.append(found["D2_rejects"])
    assert rejected == [True, True, False]


def _dense_support(c, fit, points=2001):
    """The largest c·f / f_W over ``fit``'s stated family at 30 digits (a lower bound on the max): per atom a product
    grid of about ``points`` betas ending at each factor's exact bound, for several factors then again over the cells
    around its best point."""
    with mp.workdps(30):
        def exact(value):
            return mp.mpf(Fraction(value).numerator) / Fraction(value).denominator

        rate, lead = exact(Fraction(fit["mix"]["rate"])), exact(Fraction(fit["mix"]["lead"]))
        r = [exact(x) for x in fit["ratios"]]
        u = [x ** -rate for x in r]
        weights = [exact(x) * (rw / r[-1]) ** lead for x, rw in zip(c, r)]
        best = -mp.inf
        for atom in fit["mix"]["atoms"]:
            atom = [(exact(Fraction(a)), mp.mpf(ratio) ** rate) for a, ratio in atom]
            side = max(2, round(points ** (1 / len(atom)))) if atom else 1
            boxes = [(mp.mpf(0), top) for _, top in atom]
            for _ in range(2 if len(atom) > 1 else 1):
                grids = [[low + (high - low) * j / (side - 1) for j in range(side)] for low, high in boxes]
                value, betas = max((sum(w * mp.fprod(((1 + b * uw) / (1 + b * u[-1])) ** a for (a, _), b in zip(atom, betas))
                                        for w, uw in zip(weights, u)), betas) for betas in product(*grids))
                best = max(best, value)
                boxes = [(max(low, b - (high - low) / (side - 1)), min(high, b + (high - low) / (side - 1)))
                         for b, (low, high) in zip(betas, boxes)]
        return best


def test_polar_support_bounds_the_dense_max():
    """`coord.polar_support` on random stated families (`coord.mix_atoms` of one or two tied reaches, coefficients 1/2,
    1 or −1/2, ratios 1.5 to 20, rates 1/2 or 1, lead 0 or −1: products of two factors among the atoms) and random c
    near the polar: its bound, decided, is at least the dense max at 30 digits (`_dense_support`) and within 10⁻⁴ Σ|c| of it
    (the dense grid's own resolution)."""
    rng = np.random.default_rng(2)
    ratios = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    for _ in range(12):
        rate = Fraction(str(rng.choice(["1/2", "1"])))
        reached = tuple(crossover.Reach(crossover.Crossover(f"t{k}", "delta", "width", "claim", "identity", Fraction(1),
                                                            1 - rate / 2, (), float(rng.uniform(1.5, 20)), 2, None, (),
                                                            True),
                                        crossover.LOWERS, Fraction(str(rng.choice(["1/2", "1", "-1/2"]))), tied=True)
                        for k in range(int(rng.integers(1, 3))))
        fit = {"ratios": ratios, "exponents": [0.0], "mix": {**coord.mix_atoms(reached),
                                                              "lead": str(rng.choice(["0", "-1"]))}}
        c = [Fraction(float(x)) for x in rng.normal(0, 1, len(ratios))]
        c[-1] -= Fraction(float(_dense_support(c, fit, 201)))       # about polar
        dense = _dense_support(c, fit)
        bound, decided = coord.polar_support(c, fit, 0.0, math.inf)
        assert decided and bound >= Fraction(*libmp.to_rational(dense._mpf_)) - Fraction(1, 10 ** 25)
        assert bound <= Fraction(*libmp.to_rational(dense._mpf_)) + Fraction(1, 10 ** 4) * sum(abs(x) for x in c)


def test_coord_mixed_lack_of_fit_is_undetermined_where_its_support_search_runs_out(monkeypatch):
    """A tie times n^-0.3 at Llama's widths (10 seeds) is rejected on a certified bound; with no support splits
    (SUPPORT_SPLITS 0) the certificate from the numerical direction is undecided, so the row is undetermined and fails,
    never passed as a non-rejection; an in-family row stays a decided non-rejection (the numerical T± within the
    threshold) and passes."""
    rng = np.random.default_rng(23)
    tie = _gram_mix(*MIXES["tie"])
    ratios = np.asarray(_ratios("llama"))
    law = np.array([tie(r) ** 2 for r in ratios])
    noise = 1 + NOISE * rng.standard_normal((10, len(ratios)))
    decayed = _fit_on("llama", np.sqrt(law * ratios ** (-2 * 0.3) * noise), FAMILIES["tie"])
    held = _fit_on("llama", np.sqrt(law * noise), FAMILIES["tie"])
    assert coord.lack_of_fit(decayed, 0.05)["D2_reading"] == "certified lower bound"
    _starve_certificates(monkeypatch, decayed)
    assert coord.fit_passes(decayed, 0.05, 0.05) is False
    assert decayed["D2_undetermined"] is True and decayed["D2_rejects"] is False
    assert decayed["D2_reading"].startswith("undetermined")
    assert coord.fit_passes(held, 0.05, 0.05) is True and held["D2_undetermined"] is False


def _starve_certificates(monkeypatch, fit):
    """No support splits for the certificates (SUPPORT_SPLITS 0), the screen's outer wedge kept at the shipped budget
    (`coord.outer_section` of ``fit``'s design; at 0 splits it widens and the screen passes more)."""
    shipped = coord.outer_section(fit)
    monkeypatch.setattr(coord, "outer_section", lambda found: shipped)
    monkeypatch.setattr(coord, "SUPPORT_SPLITS", 0)


def test_null_calibration_counts_an_exhausted_certificate_as_a_failure(monkeypatch):
    """A level calibration counts what the gate fails (`_lack_of_fit_failures`): with no support splits, null rows of a
    tie past the outer wedge's threshold (`coord.outer_section`) leave their certificate undecided, which certifies no
    rejection but fails the gate (`coord.fit_passes`); the count equals the gate's failures, more than its certified
    rejections."""
    rng = np.random.default_rng(21)
    cov = _cov("llama", True)
    fits = [_mixed_fit("llama", np.sqrt(mean * (1 + rng.multivariate_normal(np.zeros(len(mean)), cov, size=10))))
            for mean in (_null_point("llama", rng, 2) for _ in range(400))]
    _starve_certificates(monkeypatch, fits[0])
    (counted,) = _lack_of_fit_failures(fits, (0.05,)).values()
    assert all(fit["t"] >= fit["threshold"] for fit in fits)
    assert counted == sum(not fit["passed"] for fit in fits) > sum(fit["D2_rejects"] for fit in fits)


def _tied_branches(count, coefficient=Fraction(1), ratio=MIX_CROSSOVER):
    """``count`` parallel linear branches tied on one claim each of power 2, gap 1/2, all alike."""
    return tuple(crossover.Reach(crossover.Crossover(f"branch{k}", "delta", "width", "claim", "identity", Fraction(1),
                                                     Fraction(1, 2), (), ratio, 2, None, (), True),
                                 crossover.LOWERS, coefficient, tied=True) for k in range(count))


def test_mix_atoms_combines_equal_factors_and_refuses_more_than_its_certifier_can_split():
    """Equal factors combine into multisets (k alike: (k + 1)(k + 2) / 2 atoms, each the set of 3^k read assignments
    sorted); twenty tied branches, 3^20 assignments, are refused as undetermined (more betas per atom than
    `polar_support` can halve once each within SUPPORT_SPLITS, `coord.MAX_FACTORS`) within 10 s."""
    alike = _tied_branches(coord.MAX_FACTORS)
    atoms = coord.mix_atoms(alike)["atoms"]
    assert len(atoms) == (len(alike) + 1) * (len(alike) + 2) // 2
    assert {tuple(map(tuple, atom)) for atom in atoms} == {
        tuple(sorted((str(s * Fraction(1, 2)), MIX_CROSSOVER) for s in reads if s))
        for reads in product(range(3), repeat=len(alike))}
    found = []
    worker = threading.Thread(target=lambda: found.append(coord.mix_atoms(_tied_branches(20))), daemon=True)
    worker.start()
    worker.join(10)
    assert not worker.is_alive() and found == [
        f"its path mix reads 20 crossovers: an atom reading each has 20 betas, past the {coord.MAX_FACTORS} whose box "
        f"`polar_support` can halve once each within its {coord.SUPPORT_SPLITS} splits"]
    assert coord.law_fit(_tied_branches(20), Fraction(0), _ratios("llama"), np.ones((10, 6))) == (found[0], [], False)
    assert 2 ** coord.MAX_FACTORS - 1 <= coord.SUPPORT_SPLITS < 2 ** (coord.MAX_FACTORS + 1) - 1


def test_mix_atoms_refuses_nine_distinct_reaches_before_allocating_their_grid():
    """Nine distinct crossovers (3^9 = 19,683 atoms, 22,428,179 grid columns: ~1.08 GB of floats at six widths) are
    refused with that count, quickly and allocating little; `family_atoms` checks the same way."""
    reaches = [r for k in range(coord.MAX_FACTORS)
               for r in _tied_branches(1, ratio=MIX_CROSSOVER * (1 + k))]
    tracemalloc.start()
    start = time.perf_counter()
    found = coord.mix_atoms(tuple(reaches))
    elapsed, (_, peak) = time.perf_counter() - start, tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert found == (f"its null family has up to 19683 atoms and 22428179 grid columns at 6 widths, past the "
                     f"{coord.FAMILY_BYTES} bytes of floats one copy of them may take")
    assert elapsed < 10 and peak < 50 * 2 ** 20
    assert 22428179 * 6 * 8 > 1.0e9 > coord.FAMILY_BYTES
    fit = {"ratios": _ratios("llama"), "mix": {"rate": "1", "lead": "0", "atoms": [[("1/2", 1.0)] * 9] * 19683}}
    with pytest.raises(ValueError, match="grid columns"):
        coord.family_atoms(fit)


def _end_looks(arch):
    """The seeds of ``arch``'s first and last registered looks (`coord.LOOKS`): the gate's smallest and largest counts."""
    looks = coord.look_schedule(*coord.LOOKS[arch])
    return sorted({looks[0], looks[-1]})


def _skipped_screen_bound(cov, seeds):
    """A bound on the probability that `coord.lack_of_fit` skips its float screen at ``seeds`` Gaussian seeds of
    population covariance ``cov`` (2 x 2): λ_min(S) ≤ 2 ε tr S needs r = λ_min(W) / tr W ≤ 2 ε κ (W = Σ^-½ S Σ^-½
    Wishart, κ = cond Σ), and for p = 2 r has density ∝ (r (1 − r))^((m − 3) / 2) (1 − 2 r) on [0, ½], m = seeds − 1,
    independent of tr W."""
    eigenvalues = np.linalg.eigvalsh(cov)
    x = mp.mpf(2 * np.finfo(float).eps * eigenvalues[-1] / eigenvalues[0])
    with mp.workdps(30):
        density = lambda r: (r * (1 - r)) ** (mp.mpf(seeds - 4) / 2) * (1 - 2 * r)     # noqa: E731
        return float(mp.quad(density, [0, x]) / mp.quad(density, [0, mp.mpf(1) / 2]))


@pytest.mark.slow
@EACH_MODEL
@pytest.mark.parametrize("family", ["tie", "two reaches", "cycle"])
def test_coord_mixed_lack_of_fit_fails_a_null_row_only_past_its_outer_wedge(arch, family):
    """The failure event, certificate exhaustion included, at the registered looks' ends (`_end_looks`) and levels: the
    gate fails a mix (a certified rejection or a run-out certificate, `coord.lack_of_fit_fails`) only where T± against
    the certified outer wedge K⁺ ⊇ K (`coord.outer_section`) passes the threshold, or where it skips its float screen.
    K⁺'s T± is at most K's, so P(fail) ≤ α (p37 Theorem 9, any count and covariance) plus the skipped screen's
    probability, bounded at the rows' covariance (`_skipped_screen_bound`) below 10⁻⁶ α. Checked: K⁺ holds the
    reference section where `_slope_range` resolves the family; on each edge of the null cone (`_boundary`), strongly
    correlated noise, 60 draws at 0.05 and the registered level, every failing fit is past K⁺'s threshold, and the
    failures at 0.05 are within four binomial standard errors of the level."""
    draws, levels = 60, (0.05, REGISTERED_LEVEL)
    rng, cov = np.random.default_rng(7), _cov(arch, True)
    for n, end in product(_end_looks(arch), (0, 1)):
        mean = np.array([_boundary(arch, FAMILIES[family], end)(r) ** 2 for r in _ratios(arch)])
        failed = dict.fromkeys(levels, 0)
        for draw in range(draws):
            fit = _fit_on(arch, np.sqrt(mean * (1 + rng.multivariate_normal(np.zeros(len(mean)), cov, size=n))),
                          FAMILIES[family])
            if draw == 0:
                section = coord.outer_section(fit)[1]
                if max(len(atom) for atom in fit["mix"]["atoms"]) <= REFERENCE_FACTORS:
                    low, high = _slope_range(fit)
                    assert section[0] <= float(low) + 1e-15 and section[1] >= float(high) - 1e-15, (section, low, high)
                mapping = np.asarray(fit["map"])
                population = mapping.T @ (np.outer(mean, mean) * cov) @ mapping
                assert _skipped_screen_bound(population, n) < 1e-6 * REGISTERED_LEVEL
            outer = coord.outer_section(fit)
            past = n * min(coord.cone_distance(sign * np.asarray(fit["centre"]), fit["cov"], outer)[0]
                           for sign in (1, -1))
            for level in levels:
                found = coord.lack_of_fit(fit, level)
                failed[level] += coord.lack_of_fit_fails(found)
                assert not coord.lack_of_fit_fails(found) or past > coord.lack_of_fit_threshold(level, 1, n), (
                    n, end, level, found, past)
        assert failed[0.05] / draws <= 0.05 + 4 * math.sqrt(0.05 * 0.95 / draws), (n, end, failed)


@pytest.mark.parametrize("family", ["tie", "two reaches"])
def test_polar_direction_is_polar_on_the_dense_grid(family):
    """`coord.polar_direction` for 12 random w (w1 of both signs) whose shift is positive, on ``family``'s Llama
    design: it lowers c = M w at its last width and leaves c·f ≤ 0 on the dense grid (`_dense_support`); there the
    shifted c·f / f_W is w1 (g − a end), so the slope end that does not bound g would fail it."""
    rng = np.random.default_rng(41)
    tie = _gram_mix(*MIXES["tie"])
    ratios = _ratios("llama")
    law = np.array([tie(r) ** 2 for r in ratios])
    fit = _fit_on("llama", np.sqrt(law * (1 + NOISE * rng.standard_normal((10, len(ratios))))), FAMILIES[family])
    for k in range(12):
        w1 = (-1) ** k * abs(rng.normal())
        w = [-w1 * float(coord.family_slopes(fit)[w1 > 0][0]) + abs(rng.normal()), w1]
        c = [sum(Fraction(m) * Fraction(float(x)) for m, x in zip(row, w)) for row in fit["map"]]
        shifted, decided = coord.polar_direction(fit, w)
        assert decided and shifted[:-1] == c[:-1] and shifted[-1] < c[-1], (k, w)
        assert _dense_support(shifted, fit) <= 0, (k, w)


@pytest.mark.parametrize("family", FAMILIES)
def test_certified_distance_is_at_most_each_sides_exact_distance(family):
    """`coord.certified_distance` from each side's numerical direction, for rows outside and inside ``family``'s cone
    (both signs; the tie times n^-d at 10 seeds), is at most that side's distance to an outer cone at 50 digits
    (`_outer_two_cone`) and within 1 % of it where the reference resolves the family, else at most the numerical
    distance (the inner cone's, at least the exact one) with its polar direction (`coord.polar_direction`) c·f ≤ 0 on
    the dense grid (`_dense_support`)."""
    rng = np.random.default_rng(31)
    tie = _gram_mix(*MIXES["tie"])
    arch = "llama"
    ratios = _ratios(arch)
    law = np.array([tie(r) ** 2 for r in ratios])
    for decay in (0.0, 0.1, 0.3):
        ys = law * np.asarray(ratios) ** (-2 * decay) * (1 + NOISE * rng.standard_normal((10, len(ratios))))
        fit = _fit_on(arch, np.sqrt(ys), FAMILIES[family])
        generators = coord.cone_generators(fit, fit["map"])
        samples = [[Fraction(y) for y in seed] for seed in fit["samples"]]
        outer = _outer_two_cone(fit)
        for k, sign in enumerate((1, -1)):
            d2, w = coord.cone_distance(sign * np.asarray(fit["centre"]), fit["cov"], generators)
            bound = coord.certified_distance(fit, samples, w, sign)[0]
            if outer is None:
                assert bound <= float(d2) * (1 + 1e-9)
                assert _dense_support(coord.polar_direction(fit, w)[0], fit) <= 0
            else:
                assert bound <= Fraction(*libmp.to_rational(outer[k]._mpf_)) + Fraction(1, 10 ** 30)
                if d2 > 0:
                    assert bound > 0.99 * float(d2) * (1 - 1e-9)


@pytest.mark.parametrize("family", ["tie", "two reaches"])
def test_family_slopes_bound_every_directions_support(family):
    """The shared certificate (`coord.family_slopes`) bounds each direction's own support: for 200 random w (w1 of
    both signs) on ``family``'s Llama design, s = a (w0 + w1 (hi⁺ if w1 > 0 else lo⁺)) is at least the dense max of
    c·f / f_W, c = M w (`_dense_support`, a lower bound on the max), and at least `coord.polar_support`'s decided bound
    on it (budget −∞: no stop before its tolerance) less that search's stopping slack, SUPPORT_TOLERANCE Σ_w |c_w|
    (r_w / r_W)^lead (times 1 + 2⁻³⁰ for its intervals' outward rounding): a decided bound lies within it of a value
    the family attains."""
    rng = np.random.default_rng(37)
    tie = _gram_mix(*MIXES["tie"])
    ratios = _ratios("llama")
    law = np.array([tie(r) ** 2 for r in ratios])
    fit = _fit_on("llama", np.sqrt(law * (1 + NOISE * rng.standard_normal((10, len(ratios))))), FAMILIES[family])
    (low, decided_low), (high, decided_high) = coord.family_slopes(fit)
    assert decided_low and decided_high and low < high
    amplitude, lead = Fraction(fit["map"][-1][0]), Fraction(fit["mix"]["lead"])
    with mp.workdps(30):
        scale = [(mp.mpf(r) / ratios[-1]) ** (mp.mpf(lead.numerator) / lead.denominator) for r in ratios]
    for k in range(200):
        w = [Fraction(float(rng.normal())), (-1) ** k * Fraction(float(abs(rng.normal())))]
        c = [sum(Fraction(m) * x for m, x in zip(row, w)) for row in fit["map"]]
        shared = amplitude * (w[0] + w[1] * (high if w[1] > 0 else low))
        bound, decided = coord.polar_support(c, fit, -math.inf, math.inf)
        with mp.workdps(30):
            slack = coord.SUPPORT_TOLERANCE * mp.fsum(abs(mp.mpf(x.numerator) / x.denominator) * f
                                                     for x, f in zip(c, scale)) * (1 + mp.mpf(2) ** -30)
        assert decided and shared >= bound - Fraction(*libmp.to_rational(slack._mpf_)), (k, w)
        assert shared >= Fraction(*libmp.to_rational(_dense_support(c, fit, 201)._mpf_)), (k, w)


@EACH_MODEL
def test_coord_mixed_lack_of_fit_holds_its_level_whatever_the_seeds_common_scale(arch):
    """p37 Lemma 7's counterexample shape: a row on an edge of its null cone (`_boundary`), seeds y = X m* + ε
    (X ~ N(1, 0.01²) common to the widths, ε 0.1 % independent), 100 seeds, which inflated #148's plug-in null under a
    pilot normaliser. The normaliser is fixed by design (`coord.low_side`: the law's leading power), and K is a cone,
    so D² is unchanged by a common scale c of the seeds (c drawn N(1, 0.01² / 9) below 1), and the rejection rate is
    at most the level within four binomial standard errors (4000 draws, 0.05)."""
    edge = _boundary(arch, _mix_reaches(2), 1)
    ratios = _ratios(arch)
    mean = np.array([edge(r) ** 2 for r in ratios])
    draws, level, rejected = 4000, 0.05, 0
    rng = np.random.default_rng(29)
    for k in range(draws):
        ys = mean * (1 + 0.01 * rng.standard_normal((100, 1))) * (1 + 1e-3 * rng.standard_normal((100, len(mean))))
        found = coord.lack_of_fit(_mixed_fit(arch, np.sqrt(ys)), level)
        rejected += coord.lack_of_fit_fails(found)
        if k < 20:
            c = 1 - abs(0.01 / 3 * rng.standard_normal())
            other = coord.lack_of_fit(_mixed_fit(arch, np.sqrt(c * ys)), level)
            assert other["D2"] == pytest.approx(found["D2"], rel=1e-8, abs=1e-12)
    assert rejected / draws <= level + 4 * math.sqrt(level * (1 - level) / draws)


@EACH_MODEL
@pytest.mark.parametrize("correlated", [False, True], ids=["independent", "correlated"])
def test_coord_unmixed_low_side_is_hotellings_t2_at_its_level(arch, correlated):
    """An exact law (null set {0}, `coord.low_side` without a mix) fails the lack of fit at the level, within four
    binomial standard errors, at 10 seeds and level 0.05, whatever the widths' correlation: E z = Qᵀ(m / v) = 0, so
    D² is Hotelling's T²."""
    draws, level = 4000, 0.05
    ratios = np.asarray(_ratios(arch))
    law = np.sqrt(0.1 + 0.1 / ratios)
    cov = _cov(arch, correlated)
    rng = np.random.default_rng(6)
    failed = 0
    for _ in range(draws):
        rms = law * (1 + rng.multivariate_normal(np.zeros(len(law)), cov, size=10))
        failed += coord.lack_of_fit_fails(coord.lack_of_fit(coord.low_side(0.0, 2, [0.5], ratios.tolist(), rms), level))
    assert abs(failed / draws - level) <= 4 * math.sqrt(level * (1 - level) / draws)


def test_cone_distance_is_the_nearest_point_of_the_cone():
    """`coord.cone_distance` (p = 1, the wedge in closed form) equals a quasi-Newton minimum over θ ≥ 0 of
    (x − Gθ)ᵀS⁻¹(x − Gθ) over all the generators; w is polar to each (wᵀg ≤ 0), with d² = (wᵀx)² / wᵀSw outside the
    wedge and w = 0 inside; over draws it is the per-draw value; K = {0} gives xᵀS⁻¹x."""
    rng = np.random.default_rng(7)
    generators = np.vstack([np.ones(9), rng.normal(0, 0.5, 9)])
    centre = rng.normal(0, 1, (8, 2)) + np.eye(2)[0]
    root = rng.standard_normal((8, 2, 2))
    cov = root @ root.transpose(0, 2, 1) + 0.5 * np.eye(2)
    found, w = coord.cone_distance(centre, cov, generators)
    for k in range(8):
        assert found[k] == pytest.approx(coord.cone_distance(centre[k], cov[k], generators)[0], rel=1e-12, abs=1e-15)
        best = optimize.minimize(lambda t: (g := centre[k] - generators @ t) @ np.linalg.solve(cov[k], g),
                                 np.zeros(9), bounds=[(0, None)] * 9, method="L-BFGS-B",
                                 options={"ftol": 1e-15, "gtol": 1e-12})
        assert found[k] == pytest.approx(best.fun, rel=1e-6, abs=1e-10) and found[k] <= best.fun + 1e-12
        assert (w[k] @ generators <= 1e-12).all()
        if found[k] > 0:
            assert found[k] == pytest.approx((w[k] @ centre[k]) ** 2 / (w[k] @ cov[k] @ w[k]), rel=1e-9)
        else:
            assert not w[k].any()
    zero = coord.cone_distance(centre, cov, None)[0]
    assert zero == pytest.approx(np.einsum("ki,ki->k", centre, np.linalg.solve(cov, centre[..., None])[..., 0]))


def test_coord_low_side_refuses_a_mix_at_another_number_of_lack_of_fit_df():
    """A path mix's null cone is derived at p = 1 (`coord.law_drops` reads a one-gap mix to one lack-of-fit df): a mix
    fitted to second order at Llama's six widths (p = 3) is refused, naming why."""
    ratios = _ratios("llama")
    rms = np.sqrt(1 + 1 / np.asarray(ratios)) * (1 + NOISE * np.random.default_rng(8).standard_normal((10, 6)))
    with pytest.raises(ValueError, match="derived at one lack-of-fit df .* not 3"):
        coord.low_side(0.0, 2, [0.5, 1.0], ratios, rms, coord.mix_atoms(_mix_reaches(2)))


@pytest.mark.parametrize("level", [0.05, 1.15e-4, 1e-6, 3e-7])
@pytest.mark.parametrize("seeds", [3, 4, 10, 100, 20000])
def test_certified_threshold_is_at_least_the_exact_quantile(level, seeds):
    """`coord.certified_threshold` (p = 1) has F tail at most ``level`` at 60 digits, and is within 10⁻⁹ of scipy's
    quantile (which falls below the exact one by 2.9·10⁻¹¹ at level 10⁻⁶, three seeds)."""
    found = coord.certified_threshold(level, 1, seeds)
    with mp.workdps(60):
        t = mp.mpf(found.numerator) / found.denominator      # at p = 1 Hotelling's factor p (n − 1) / (n − p) is 1
        d2 = mp.mpf(seeds - 1)
        assert mp.betainc(d2 / 2, mp.mpf(1) / 2, 0, d2 / (d2 + t), regularized=True) <= level
    assert float(found) == pytest.approx(coord.lack_of_fit_threshold(level, 1, seeds), rel=1e-9)


def test_coord_exact_law_rejects_on_its_exact_hotelling_statistic():
    """An exact law is decided by its exact statistic (`coord.exact_hotelling`, against `coord.certified_threshold`):
    RMS ~ n^-0.3 against RMS^2 = a + b / n at Llama's widths, 10 seeds, rejects with the exact statistic, which matches
    the float one; a law that holds is accepted on the same exact statistic."""
    ratios = np.asarray(_ratios("llama"))
    rng = np.random.default_rng(9)
    noise = 1 + NOISE * rng.standard_normal((10, len(ratios)))
    fit = coord.low_side(0.0, 2, [0.5], ratios.tolist(), ratios ** -0.3 * noise)
    found = coord.lack_of_fit(fit, 0.05)
    statistic = 10 * np.asarray(fit["centre"]) @ np.linalg.solve(fit["cov"], fit["centre"])
    assert found["D2_rejects"] and found["D2_reading"] == "Hotelling's T², exact"
    assert found["D2"] == pytest.approx(statistic, rel=1e-9) == float(coord.exact_hotelling(fit))
    held = coord.lack_of_fit(coord.low_side(0.0, 2, [0.5], ratios.tolist(), np.sqrt(0.1 + 0.1 / ratios) * noise), 0.05)
    assert not held["D2_rejects"] and held["D2_reading"] == "Hotelling's T², exact"


def test_coord_exact_law_keeps_its_level_at_rounding_noise():
    """Data on an exact law up to noise of a few ulps (RMS = 1 + 1 / (2r), every value and the law exact floats; 100
    seeds) reject at most at the level plus four binomial standard errors: a float complement of the law's columns
    would leave a rounding bias in z's mean that such noise does not hide."""
    ratios = 2.0 ** np.arange(5)
    law = 1 + 0.5 / ratios
    rng = np.random.default_rng(0)
    draws, level = 40, 0.05
    rejected = 0
    for _ in range(draws):
        rms = law + 2.0 ** -52 * np.round(3 * rng.standard_normal((100, len(ratios))))
        fit = coord.low_side(0.0, 1, [1.0], ratios.tolist(), rms)
        rejected += coord.lack_of_fit_fails(coord.lack_of_fit(fit, level))
    assert rejected / draws <= level + 4 * math.sqrt(level * (1 - level) / draws)


@EACH_MODEL
def test_coord_low_side_needs_more_seeds_than_lack_of_fit_df(arch):
    """Hotelling's T² needs seeds > p: a two-term law at W widths (p = W − 2) is unidentifiable at p seeds."""
    ratios = _ratios(arch)
    p = len(ratios) - 2
    noise = NOISE * np.random.default_rng(8).standard_normal((p, len(ratios)))
    rms = np.sqrt(0.1 + 0.1 / np.asarray(ratios)) * (1 + noise)
    fit = coord.low_side(0.0, 2, [0.5], ratios, rms)
    assert fit["unidentifiable"] == (f"RMS^2 = a n^0 + b n^-1: {p} seeds leave the covariance of the {p} lack-of-fit "
                                     "coordinates singular")


@EACH_MODEL
def test_coord_decay_exclusion_holds_its_level_and_rejects_the_undecayed_tie(arch):
    """`coord.decay_exclusion` is the shipped lack-of-fit test on the law lowered by DECAY: rows whose mean is a random
    point of the decayed family d⊙K (`_null_point` times d), 10 seeds of correlated noise, are rejected at most at
    0.05 within four binomial standard errors (1000 draws); the undecayed tie (in K, outside d⊙K) is rejected at 16
    seeds in at least 90 % of 200 draws."""
    rng = np.random.default_rng(6)
    ratios, cov = np.asarray(_ratios(arch)), _cov(arch, True)
    d = ratios ** (-2 * float(coord.DECAY))

    def excluded(mean, seeds, level):
        rms = np.sqrt(mean * (1 + rng.multivariate_normal(np.zeros(len(mean)), cov, size=seeds)))
        return coord.decay_exclusion({"decayed": _mixed_fit(arch, rms, lead=-coord.DECAY)}, level)["D2_rejects"]

    draws, level = 1000, 0.05
    rate = sum(excluded(d * _null_point(arch, rng, 2), 10, level) for _ in range(draws)) / draws
    assert rate <= level + 4 * math.sqrt(level * (1 - level) / draws)
    tie = _gram_mix(*MIXES["tie"])
    law = np.array([tie(r) ** 2 for r in ratios])
    assert sum(excluded(law, 16, level) for _ in range(200)) / 200 >= 0.9


@pytest.mark.parametrize("rms, seeds", [(lambda r: r ** -0.3, 20), (lambda r: r ** -0.5, 3), (lambda r: r ** -0.5, 10),
                                        (lambda r: 0.4 / r, 3), (lambda r: 0.4 / r, 10)],
                         ids=["n^-0.3-20", "n^-0.5-3", "n^-0.5-10", "fast-3", "fast-10"])
@EACH_MODEL
def test_coord_mixed_low_side_fails_an_update_vanishing_with_width(arch, rms, seeds):
    """A change vanishing with width fails the mixed row's law at each model's registered widths (fourth order at
    Llama's six, third at DeepSeek's five): RMS ~ n^-0.3 (RMS^2 ~ n^-0.6, which the law cannot carry: the lack of fit)
    at 20 seeds (at the first look's level, 16 suffice at five widths, not at six); RMS ~
    n^-0.5 and RMS^2 ~ n^-2 are the law's own terms with a = 0, so the t-test fails them at 1 - level at 3 and 10
    seeds: within four binomial standard errors of it, or above."""
    draws = 2000
    level = coord.test_level(1, 0)
    rate = _mixed_rates(arch, rms, seeds, draws, np.random.default_rng(3))
    assert rate >= 1 - level - 4 * math.sqrt(level * (1 - level) / draws)


@pytest.mark.parametrize("widths, seeds", [*((widths, len(widths) - 1) for widths in coord.WIDTHS.values()),
                                           (LLAMA_WIDTHS[:3], 3)])
@pytest.mark.parametrize("mean_square, error", [(lambda r: 0.2 / r, "pass"), (lambda r: 0.05 + 0.15 / r, "fail")])
def test_coord_low_side_errs_at_its_level(widths, seeds, mean_square, error):
    """Calibrated at both nulls, multiplicative seed noise at the measured spread (0.5%), at each model's registered
    widths (one seed more than the law's W − 2 lack-of-fit df: Hotelling needs more) and DeepSeek's CPU widths
    (128-512, 3 seeds): a law without its leading term (a = 0) holds (`coord.fit_passes`) at the t-test's level, the
    first look's pass share (`coord.pass_level`), and a law that holds fails at the lack of fit's, the first look's
    fail share over one fit beside its slope check (`coord.test_level`), each within four binomial standard errors."""
    rng = np.random.default_rng(1)
    ratios = [width / widths[0] for width in widths]
    fail, passing = coord.test_level(2, 0), coord.pass_level(0)
    draws, errors = 20000, 0
    for _ in range(draws):
        rms = [[math.sqrt(mean_square(r)) * (1 + 0.005 * rng.standard_normal()) for r in ratios] for _ in range(seeds)]
        errors += coord.fit_passes(coord.low_side(0.0, 2, [0.5], ratios, rms), fail, passing) is (error == "pass")
    level = passing if error == "pass" else fail
    assert abs(errors / draws - level) <= 4 * math.sqrt(level * (1 - level) / draws)


def _excluded(rms, mix=None):
    """`coord.decay_exclusion` at the first look's pass level of RMS^2 = a + b n^-1 at Llama's widths, per seed
    ``rms``, read exactly (``mix`` None) or as a tie's mix (`TIE_MIX`, to fourth order); (its record, the fits)."""
    drops = [0.5] if mix is None else [float(x) for x in _drops("llama")]
    fit, decayed = (coord.low_side(e, 2, drops, _ratios("llama"), rms, mix) for e in (0, -coord.DECAY))
    return coord.decay_exclusion({**fit, "decayed": decayed}, coord.pass_level(0)), fit, decayed


TIE_MIX = coord.mix_atoms(_mix_reaches(2))


@pytest.mark.parametrize("mix", [None, TIE_MIX], ids=["exact law", "tie"])
def test_decay_exclusion_rejects_an_undecayed_law_and_not_one_inside_the_decayed_family(mix):
    """At 10 seeds (0.5 % noise, a fixed seed): the law 0.05 + 0.15 / r is rejected far past the threshold (its
    distance to d⊙K is large; a mix's on a certified bound), and the same law times n^-DECAY (in d⊙K) is not. The
    decayed fit is the law's at exponent power·(e − DECAY), exactly, and its coordinates are the law's of y / d
    (M' = diag(1/(v·d))[e_W, Q])."""
    rng = np.random.default_rng(4)
    ratios = np.asarray(_ratios("llama"))
    law = np.sqrt(0.05 + 0.15 / ratios)
    noise = 1 + NOISE * rng.standard_normal((10, len(ratios)))
    rejected, fit, decayed = _excluded(law * noise, mix)
    assert rejected["D2_rejects"] and rejected["D2"] > 5 * rejected["D2_threshold"]
    assert rejected["D2_reading"] == ("Hotelling's T², exact" if mix is None else "certified lower bound")
    assert decayed["exponents"][0] == "-3/5" and (mix is None or decayed["mix"]["lead"] == "-3/5")
    d = ratios ** (-2 * float(coord.DECAY))
    z = np.asarray(fit["samples"]) / d @ np.asarray(fit["map"])
    assert np.asarray(decayed["centre"]) == pytest.approx(z.mean(axis=0), rel=1e-9)
    held, _, _ = _excluded(law * ratios ** -float(coord.DECAY) * noise, mix)
    assert not held["D2_rejects"] and not held["D2_undetermined"]


@pytest.mark.parametrize("side", coord.SIDES)
@pytest.mark.parametrize("direction, power", [(None, None), (crossover.LOWERS, 2), (crossover.RAISES, -2),
                                              (crossover.RAISES, 2)])
def test_the_decay_bound_holds_its_level_at_the_registered_decay_and_rejects_the_undecayed_row(direction, power, side):
    """`coord.decay_contrast` on each side, on a pure power law RMS ~ n^(e + shift) at Llama's widths (0.5 % noise, 8
    seeds, the first look's pass level), for a row no crossover reaches (RMS itself: vanishing on the open side,
    growing on the closed), a lowered row (RMS^2), a raised one (RMS^-2) and a raised mix (RMS^2, the contrast negated,
    `coord.contrast_constant`; K the power law itself): moved at the registered rate to the side's null boundary it
    rejects at its level within
    four binomial standard errors; twice as far it rejects no more; unmoved it rejects every time."""
    rng = np.random.default_rng(5)
    ratios = np.asarray(_ratios("llama"))
    e, level, draws = Fraction(1, 2), coord.pass_level(0), 4000
    away = float(coord.DECAY) * (1 if direction == crossover.RAISES else -1) * (1 if side == "open" else -1)

    end = None if direction is None else coord.family_end_ratio(power, e, (), None, ratios.tolist(),
                                                                 coord.closed_starts_least(direction, power))

    def rate(shift, draws):
        rms = ratios ** (float(e) + shift) * (1 + NOISE * rng.standard_normal((draws, 8, len(ratios))))
        return np.mean([coord.decay_bound_rejects(
            coord.decay_contrast(direction, power, e, ratios.tolist(), seeds, side, end), level) for seeds in rms])

    assert abs(rate(away, draws) - level) <= 4 * math.sqrt(level * (1 - level) / draws)
    assert rate(2 * away, 400) <= level + 4 * math.sqrt(level * (1 - level) / 400)
    assert rate(0.0, 400) == 1.0


@pytest.mark.parametrize("side", coord.SIDES)
def test_an_uncrossed_row_vanishing_or_growing_like_the_decay_does_not_pass_inside_its_band(side):
    """A row no crossover reaches (the mup stream at init) carries both decay bounds (`coord.criteria`): measured 0.3
    below its derived exponent (open side: vanishing) or above it (closed: growing), three seeds, 20 % noise, that
    side's null boundary, its bound rejects at most at its level and the row never passes (its slope check is
    unpowered there too); on its exponent both bounds reject and the row passes, and with only that side's bound
    swapped for a moved draw's, which does not reject, `coord.judge` fails it although its slope check still holds:
    the pass needs the bound."""
    derivation = _derivation("mup")[1]
    key = ("forward", "blocks.stream")
    assert key not in derivation.crossover_reach("width")
    widths = LLAMA_WIDTHS
    exponent = float(derivation.forward["blocks.stream"].at({"width": Fraction(1)}))

    def row(shift, noise, rng):
        rms = {width: {k: [(width / widths[0]) ** ((exponent + shift) if k == key else 1.0)
                           * (1 + noise * rng.standard_normal()) for _ in range(3)] for k in KEYS} for width in widths}
        return _judged("mup", derivation, widths, rms)[key]

    moved = [row(float(coord.DECAY) * {"open": -1, "closed": 1}[side], 0.2, np.random.default_rng(seed))
             for seed in range(40)]
    assert all(r["direction"] is None and r["decay_bounds"] is not None for r in moved)
    assert not any(r["passed"] for r in moved)
    assert sum(r["decay_bounds"][side]["rejects"] for r in moved) <= 3      # level 0.0125 at the first look, 40 draws
    held = row(0.0, NOISE, np.random.default_rng(0))
    assert all(bound["rejects"] for bound in held["decay_bounds"].values()) and held["passed"]
    stray = next(r["decay_bounds"][side] for r in moved if not r["decay_bounds"][side]["rejects"])
    unbounded = {**held, "decay_bounds": {**held["decay_bounds"], side: dict(stray)}}
    coord.judge([unbounded], 0, 0)
    assert _slope_holds(unbounded) and unbounded["slope_powered"] and not unbounded["passed"]


def _unmixed_reach(ratio, direction, leading, dropped):
    """An unmixed reach of crossover ``ratio``: its law term β r^-rate, rate = 2 (leading − dropped), 0 ≤ β ≤
    ratio^rate (`coord.family_end_ratio`)."""
    return crossover.Reach(crossover.Crossover("x", "delta", "width", "claim", "identity", leading, dropped, (), ratio,
                                               2, None, (), True), direction, Fraction(1))


@pytest.mark.parametrize("direction, power", [(None, None), (crossover.LOWERS, 2), (crossover.RAISES, -2)])
def test_the_contrast_constant_meets_the_null_lemmas_hypotheses(direction, power):
    """`coord.contrast_constant` against `claims.DECAY_CONTRAST_NULL` in exact arithmetic (60-digit intervals) at
    Llama's widths, e = 1/2, one unmixed reach (leading 1 > dropped 1/2, ratio 4: K's end ratios lie between r^(qe)
    times 9/40, at beta = 4, and r^(qe), at 0). The lemma's hypotheses, not the code's choice: a side whose deviation
    lowers y's end ratio needs ρ ≥ every law's end ratio of K, else ρ ≤ every one. The open side's deviation is RMS
    times n^-DECAY where the crossovers lower the row, n^+DECAY where they raise it, y = RMS^q; the closed side's the
    other. Then a law at K's box corner on the side the null needs, moved by exactly κ the closed way, has E x ≤ 0."""
    ratios = [2.0 ** k for k in range(6)]
    e = Fraction(1, 2)
    q = Fraction(1) if direction is None else Fraction(power)
    lead = None if direction is None else Fraction(32) ** (q * e)     # q e = ±1: exact
    reach = () if direction is None else (_unmixed_reach(4.0, direction, 1, Fraction(1, 2)),)
    open_lowers = direction is None or (q > 0) == (direction == crossover.LOWERS)
    if direction is not None:
        assert coord.closed_starts_least(direction, power) == open_lowers
    end = None if direction is None else coord.family_end_ratio(power, e, reach, None, ratios, open_lowers)
    if direction is not None and open_lowers:
        assert end <= lead * Fraction(9, 40)        # K's least end ratio, at β = 4
    elif direction is not None:
        assert end >= lead                           # K's greatest, at β = 0
    precision, iv.dps = iv.dps, 60
    log_r = iv.log(32)
    for side in coord.SIDES:
        got, c, lowers = coord.contrast_constant(direction, power, e, ratios, side, end)
        shift = (-coord.DECAY if direction is None else coord.decay_shift(direction)) * (1 if side == "open" else -1)
        assert got == q and lowers == (q * shift < 0)      # y's end ratio times r^(q shift)
        assert lowers == (open_lowers == (side == "open"))
        rho = (iv.exp(coord._interval(q * e) * log_r) if side == "open" or direction is None
               else coord._interval(end))
        kappa = iv.exp(coord._interval(q * shift) * log_r)
        bound = rho * kappa
        if lowers:
            assert Fraction(c) >= coord._fraction(bound._mpi_[1]), side
        else:
            assert Fraction(c) <= coord._fraction(bound._mpi_[0]), side
        if side == "closed" and direction is not None:
            # a law at K's corner (f_1, f_W) = a (1 + β, r^(qe) (1 + β / 32)), a = 1, moved by κ at the last width
            f1, fw = (Fraction(1), lead) if lowers else (Fraction(5), lead * Fraction(9, 8))
            moved = fw * coord._fraction(kappa._mpi_[1 if lowers else 0])      # outward: the larger κ if lowering
            assert (moved / Fraction(c) - f1) * (1 if lowers else -1) <= 0
    iv.dps = precision


def test_a_lowered_row_at_its_familys_corner_moved_up_by_the_decay_passes_only_at_the_closed_bounds_level():
    """The closed side's null starts from K's least end ratio, not the derived law's. A row its crossovers lower,
    RMS^2 = (1 + 16 / r) r^0.6: the law of K at its box corner (one reach of ratio 16, rate 1; end ratio 0.088 of the
    derived law's 1), moved up by n^0.3 (lognormal 30 % noise, 8 seeds at Llama's widths), the closed bound's null
    boundary, its low side not read. Its slope (≈ −0.05) holds its one-sided check, powered, with the open bound
    rejecting in more than half the draws (0.76); `coord.judge` passes it at most at the first look's pass level within
    four binomial standard errors (0.0085). With the derived law's end ratio as the closed side's ρ the same rows
    pass in more than half the draws (0.73): the family's corner is what bounds the wrong pass."""
    rng = np.random.default_rng(13)
    ratios = np.asarray(_ratios("llama"))
    reach = (_unmixed_reach(16.0, crossover.LOWERS, 1, Fraction(1, 2)),)
    corner = coord.family_end_ratio(2, Fraction(0), reach, None, ratios.tolist(), True)
    level, draws, held, passed, derived = coord.pass_level(0), 2000, 0, 0, 0
    for _ in range(draws):
        rms = np.sqrt((1 + 16 / ratios) * ratios ** (2 * float(coord.DECAY))) * np.exp(
            0.3 * rng.standard_normal((8, len(ratios))))
        slopes = np.polyfit(np.log(ratios), np.log(rms).T, 1)[0]

        def judged(end):
            (row,) = coord.judge([{
                "quantity": "delta", "tensor": "x", "direction": crossover.LOWERS, "predicted": 0.0,
                "measured": float(slopes.mean()), "low_side": [],
                "decay_bounds": {side: coord.decay_contrast(crossover.LOWERS, 2, Fraction(0), ratios.tolist(), rms,
                                                            side, end) for side in coord.SIDES},
                "slope": {"se": float(slopes.std(ddof=1) / math.sqrt(len(slopes))), "seeds": len(slopes)}}], 0, 0)
            return row

        row = judged(corner)
        held += _slope_holds(row) and row["slope_powered"] and row["decay_bounds"]["open"]["rejects"]
        passed += row["passed"]
        derived += judged(1)["passed"]
    assert held / draws > 0.5
    assert passed / draws <= level + 4 * math.sqrt(level * (1 - level) / draws)
    assert derived / draws > 0.5


SEQUENTIAL_LOOKS = coord.look_schedule(8, 32)    # 8, 12, 16, 23, 32 seeds: the synthetic sequential controls' looks


def _sequential(mean_square, mix, rng):
    """One run of the sequential rule on a low-side row RMS^2 = ``mean_square`` at Llama's widths (0.5 % noise, the
    seeds nested across SEQUENTIAL_LOOKS, each look's levels for one fit beside its slope check): "FAIL" at the first
    certified lack-of-fit rejection, "PASS" at the first look whose fit passes (`coord.fit_passes`) with both its decay
    bounds rejecting (`coord.decay_bound_rejects`) and its decay excluded (`coord.decay_exclusion`), else "continue"
    (underpowered at the cap). The row's one-sided slope check is not read: it is open on the side these laws
    fall. K: the tie's mix, or the exact law's one term of crossover ratio MIX_CROSSOVER."""
    ratios = _ratios("llama")
    drops = [0.5] if mix is None else [float(x) for x in _drops("llama")]
    reach = () if mix else (_unmixed_reach(MIX_CROSSOVER, crossover.LOWERS, 1, Fraction(1, 2)),)
    end = coord.family_end_ratio(2, Fraction(0), reach, mix, ratios, True)
    scale = np.sqrt(mean_square(np.asarray(ratios)))
    rms = scale * (1 + NOISE * rng.standard_normal((SEQUENTIAL_LOOKS[-1], len(ratios))))
    for look, n in enumerate(SEQUENTIAL_LOOKS):
        fit, decayed = (coord.low_side(e, 2, drops, ratios, rms[:n], mix) for e in (0, -coord.DECAY))
        if "unidentifiable" in fit or "unidentifiable" in decayed:      # seed-limited: no decision at this look
            continue
        passed = coord.fit_passes(fit, coord.test_level(2, look), coord.pass_level(look))
        if fit["D2_rejects"]:
            return "FAIL"
        if (passed and all(coord.decay_bound_rejects(coord.decay_contrast(crossover.LOWERS, 2, Fraction(0), ratios,
                                                                          rms[:n], side, end), coord.pass_level(look))
                               for side in coord.SIDES)
                and coord.decay_exclusion({**fit, "decayed": decayed}, coord.pass_level(look))["D2_rejects"]):
            return "PASS"
    return "continue"


@pytest.mark.slow
@pytest.mark.parametrize("mix", [None, TIE_MIX], ids=["exact law", "tie"])
def test_the_looks_pass_a_law_that_holds_and_none_vanishing_at_least_like_the_decay(mix):
    """The sequential rule's controls on synthetic rows through the shipped tests (`_sequential`), rates within four
    binomial standard errors. Positive (100 runs): the law 0.05 + 0.15 / r is failed by a certified lack-of-fit
    rejection at most at the looks' summed fail levels, and every other run passes by the cap. Negative (50 runs
    each): a lowering law times n^-δ, δ ≥ DECAY, lies in the decay bound's null H_slow whatever its constants
    (`claims.DECAY_CONTRAST_NULL`), so it passes at most at the looks' summed pass levels: laws in K at a large and a
    small crossover weight (0.05 + 0.15 / r, 1 + 0.1 / r) and laws outside K's box (1 + 64 / r and its root), at δ =
    DECAY, between DECAY and the law's gap ½ (0.4, 0.45: nearly inside K, where the fitted a is positive and the
    decay exclusion alone passed them), 0.6, 0.9 and 1.05."""
    draws = 100
    rng = np.random.default_rng(11)
    fail = sum(coord.test_level(2, look) for look in range(len(SEQUENTIAL_LOOKS)))
    passing = sum(coord.pass_level(look) for look in range(len(SEQUENTIAL_LOOKS)))

    def allowed(level):
        return level + 4 * math.sqrt(level * (1 - level) / draws)

    held = Counter(_sequential(lambda r: 0.05 + 0.15 / r, mix, rng) for _ in range(draws))
    assert held["FAIL"] / draws <= allowed(fail) and held["continue"] == 0, held
    draws = 50
    laws = (lambda r: 0.05 + 0.15 / r, lambda r: 1 + 0.1 / r, lambda r: 1 + 64 / r, lambda r: np.sqrt(1 + 64 / r))
    for law, decay in product(laws, (float(coord.DECAY), 0.4, 0.45, 0.6, 0.9, 1.05)):
        found = Counter(_sequential(lambda r: law(r) * r ** (-2 * decay), mix, rng) for _ in range(draws))
        assert found["PASS"] / draws <= allowed(passing), (law(1.0), decay, found)


def _look_row(mean_square, seeds, rng, noise=NOISE):
    """The judged mup logits' change (a tie at Llama's widths) measured as ``mean_square`` at ``seeds`` seeds."""
    return _law_row(_derivation("mup")[1], ("delta", "out.weight"), mean_square, seeds, rng, noise)


def test_a_look_fails_on_a_rejection_passes_when_every_row_passes_and_otherwise_continues_to_the_cap():
    """`coord.decide` on rows judged through `coord.criteria` from synthetic RMS: a row whose law and decay exclusion
    hold passes the look; one whose decay is not yet excluded (3 seeds at 5 % noise) continues, and fails as
    underpowered at the last look; a lack-of-fit rejection (RMS ~ n^-0.3 at 30 seeds), a missing row, a gated arm
    without tensors, or a conformance failure fails at once; a row undetermined for want of seeds (one seed) and an
    underpowered conformance check continue."""
    rng = np.random.default_rng(0)
    gated = {"mup": ["out.weight"]}
    passing = _look_row(lambda r: 0.05 + 0.15 / r, 10, rng)
    assert passing["passed"] and passing["low_side"][0]["decay"]["D2_rejects"]
    assert coord.decide([passing], gated, [], ([], []), False) == ("PASS", [])
    early = _look_row(lambda r: 0.05 + 0.15 / r, 3, rng, noise=0.05)
    (fit,) = early["low_side"]
    assert not (fit["decay"]["D2_rejects"] or fit["D2_rejects"] or early["slope_failure"] or early["passed"])
    assert coord.decide([early], gated, [], ([], []), False) == ("continue", ["mup delta out.weight"])
    assert coord.decide([early], gated, [], ([], []), True) == (
        "FAIL", ["underpowered at the cap: mup delta out.weight"])
    decayed = _look_row(lambda r: 0.2 * r ** -0.6, 30, rng)
    assert decayed["low_side"][0]["D2_rejects"]
    verdict, reasons = coord.decide([decayed], gated, [], ([], []), False)
    assert verdict == "FAIL" and reasons == [f"mup delta out.weight: lack of fit rejects {FOURTH_ORDER}"]
    undetermined = _look_row(lambda r: 0.05 + 0.15 / r, 1, rng)       # one seed: undetermined for want of seeds
    assert undetermined["undetermined"] and undetermined["seed_limited"]
    assert coord.decide([undetermined], gated, [], None, False)[0] == "continue"
    assert coord.decide([undetermined], gated, [], None, True)[0] == "FAIL"
    assert coord.decide([passing], gated, [("mup", "forward", "out.weight")], None, False) == (
        "FAIL", ["mup forward out.weight: missing"])
    assert coord.decide([passing], {**gated, "sp": []}, [], None, False) == ("FAIL", ["sp: no gated tensors"])
    assert coord.decide([passing], gated, [], (["width:x off"], []), False) == ("FAIL", ["width:x off"])
    assert coord.decide([passing], gated, [], ([], ["width:x underpowered"]), False) == (
        "continue", ["width:x underpowered"])
    assert coord.decide([{**passing, "passed": False, "reported": True}], gated, [], None, True) == ("PASS", [])


@pytest.mark.parametrize("kind", ["bound", "alternatives", "lower"])
def test_coord_reads_a_row_resting_on_a_crossover_of_a_claim_not_an_identity_as_undetermined(kind):
    """The one-sided reading is derived only for identities: one crossover of another kind makes the row undetermined,
    naming it."""
    derivation = _derivation("mup")[1]
    key = ("delta", "out.weight")
    first, *rest = derivation.crossover_reach("width")[key]
    changed = replace(first, crossover=replace(first.crossover, kind=kind))
    row = _slope_criteria("mup", _reached(derivation, key, changed, *rest), key, 1.0)
    assert row["passed"] is False and row["predicted"] is None and str(changed.crossover) in row["undetermined"]


@pytest.mark.parametrize("crossover", [1.5, 8.0, None])
def test_coord_reads_a_row_measured_past_a_below_crossover_as_undetermined(crossover):
    """A crossover below which the exponent holds (the rank reading's) bounds the measured widths (128-512 here):
    measured past it, or with it unknown, the row is undetermined, naming it; within it, the row is compared as if
    it rested on nothing (two-sided: the exponent holds exactly there) and still reports it."""
    derivation = _derivation("mup")[1]
    key = ("forward", "out.weight")
    assert key not in derivation.crossovers_along("width", step=coord.STEPS)
    (first, *_) = derivation.crossovers[("delta", "out.weight")]
    below = replace(first, quantity="delta", holds="below", kind="alternatives", crossover=crossover)  # a rank reading's
    derivation = replace(derivation, crossovers={**derivation.crossovers, key: (below,)}, reach={})
    row = _slope_criteria("mup", derivation, key, -0.5)
    assert row["local_min_widths"] == []
    assert row["local_max_widths"] == [None if crossover is None else crossover * 128]
    if crossover is not None and crossover >= 512 / 128:
        assert row["undetermined"] is None and row["direction"] is None and row["crossovers"] == [str(below)]
        assert row["passed"] is True
    else:
        assert row["passed"] is False and row["predicted"] is None
        assert "measured across a crossover" in row["undetermined"] and str(below) in row["undetermined"]


def test_coord_compares_a_crossover_of_unknown_base_one_sided_and_reports_no_minimum_width():
    """The one-sided slope check and the open decay bound do not depend on where the crossover is; the closed bound
    starts from K's least end ratio, which an unknown crossover leaves at its unbounded β's limit
    (`coord.family_end_ratio`), so an unmixed row it reaches holds every check but has no closed-bound power on K
    (`design._bounded`) and does not pass. A path mix's null set needs the crossover (`coord.mix_atoms`), so a mixed
    row reached by an unknown crossover is undetermined."""
    derivation = _derivation("mup")[1]
    key = ("delta", "out.weight")
    first, *rest = derivation.crossover_reach("width")[key]
    unknown = replace(first, crossover=replace(first.crossover, crossover=None))
    unmixed = (replace(unknown, tied=False), *(replace(r, tied=False) for r in rest))
    derivation = _reached(derivation, key, *unmixed)
    row = _law_row(derivation, key, lambda r: 0.05 + 0.15 / r, FIRST_ORDER_SEEDS, np.random.default_rng(0))
    assert row["undetermined"] is None and row["direction"] == crossover.LOWERS
    assert _slope_holds(row) and row["slope_powered"] and row["decay_bounds"]["open"]["rejects"]
    assert all(fit["passed"] and fit["decay"]["D2_rejects"] for fit in row["low_side"])
    ratios = tuple(width / LLAMA_WIDTHS[0] for width in LLAMA_WIDTHS)
    power = coord.law_terms(unmixed, len(LLAMA_WIDTHS))[1]
    assert design._bounded(crossover.LOWERS, power, Fraction(0), unmixed, None, ratios, "closed") is not None
    assert row["passed"] is False
    assert row["local_min_widths"][0] is None
    derivation = _reached(derivation, key, unknown, *rest)
    row = _law_row(derivation, key, lambda r: 0.05 + 0.15 / r, 3, np.random.default_rng(0))
    assert "ratio is unknown" in row["undetermined"] and row["passed"] is False


@pytest.mark.slow
@pytest.mark.parametrize("arch", ["llama", "deepseek"])
def test_coord_config_reads_every_gated_change_one_sided(arch):
    """At the registered config no crossover along width moves the engine and mu-P arms' gated init scales (two-sided)
    and every gated change is lowered by some, all from identity claims of known base (one-sided; PROTOCOL 1a.1).
    DeepSeek's streams' hyper-connection mixer crossovers sit on a gain-1 cycle (`crossover.CYCLE_RATE`), so those two
    rows mix paths (`crossover.PATH_MIX`) and read their law to the order the widths identify (`coord.law_drops`)."""
    for arm in ("engine", "mup"):
        args = _coord_args(log2_lr=-8 if arm == "engine" else -10)
        cfg = coord._config(args, arch, arm, coord.WIDTHS[arch][0], 1, list(coord.WIDTHS[arch]))
        traced, derivation = coord.reading(cfg)     # as the gate reads it: selections held
        reach = derivation.crossover_reach("width")
        on_cycle = set()
        for name in coord.gated_positions(cfg, traced):
            assert ("forward", name) not in reach, (arm, name)
            direction, _, gaps, why, mixed = coord.row_law(reach[("delta", name)])
            assert why is None and direction == crossover.LOWERS, (arm, name, why)
            assert coord.law_drops(gaps, mixed, len(coord.WIDTHS[arch]))[2] is None, (arm, name, gaps)
            if any(r.cycle for r in reach[("delta", name)]):
                on_cycle.add(name)
                assert mixed, (arm, name)
            for r in reach[("delta", name)]:
                assert r.direction == crossover.LOWERS and r.coefficient is not None, (arm, name, str(r.crossover))
                assert r.crossover.kind == "identity" and r.crossover.crossover is not None, (arm, name, str(r))
        assert on_cycle == ({"enc.stream", "dec.stream"} if arch == "deepseek" else set()), (arm, on_cycle)


def test_coord_reads_every_row_of_an_arm_whose_evaluation_does_not_settle_as_undetermined():
    """DeepSeek's SP arm: each sweep multiplies its streams' changes by a width factor (a growth proved constant,
    `solve._jump`), so the evaluation has no fixed point and is refused (`solve.Unsettled`). Every row is undetermined
    with the refusal's own reasons and fails (not a violated requirement: not reported); its slope is still measured."""
    widths = [128, 256]
    cfg = coord._config(_coord_args(arch="deepseek", log2_lr=-10), "deepseek", "sp", widths[0], 1, widths)
    traced, refusal = coord.reading(cfg)
    assert isinstance(refusal, solve.Unsettled)
    assert any(why.startswith("residual stream changes diverge") for why in refusal.unsettled)
    keys = [(quantity, name) for quantity in coord.QUANTITIES for name in coord.gated_positions(cfg, traced)]
    rng = np.random.default_rng(0)
    rms = {width: {key: _seeds(float(width), rng) for key in keys} for width in widths}
    rows = _judged("sp", refusal, widths, rms)
    assert list(rows) == keys
    ratios = np.log([width / widths[0] for width in widths])
    for key, row in rows.items():
        assert row["undetermined"].startswith("an evaluation did not settle; no reading is taken off it: ")
        assert row["undetermined"].endswith("; ".join(refusal.unsettled))
        assert row["predicted"] is None and row["passed"] is False and row["reported"] is False
        # the planted RMS's own log-log slope (the undetermined row's estimator), exactly
        assert row["measured"] == float(np.polyfit(ratios, np.log([np.mean(rms[w][key]) for w in widths]), 1)[0])


def test_a_design_with_an_arm_whose_evaluation_outgrows_the_scale_cap_is_refused(monkeypatch):
    """An arm whose evaluation outgrows the scale cap (`ScaleTooComplex`) is refused as one that does not settle
    (`coord.REFUSALS`): `design.trace_arms` holds the refusal for it and derives the other arms, and the certificate
    has no rows for it, so `coord.main` refuses the gate, a check and the selector before any seed (`design.refusal`);
    a diagnostic reads the derived rows' certificate only."""
    cap = ScaleTooComplex("a reduced scale of 33 monomials (more than 32)")

    def capped(cfg):
        if cfg.arm == "sp":
            raise cap
        return predicted(cfg)

    monkeypatch.setattr(coord, "predicted", capped)
    widths = [128, 256]
    derived = coord.design.trace_arms(_coord_args(steps=1), "llama", widths)
    assert derived["sp"][1] is cap and all(not isinstance(derived[arm][1], coord.REFUSALS) for arm in ("mup", "engine"))
    assert coord.design.refusal(derived, widths, 1) == f"sp - -: not derived: {cap}"
    kept = coord.design.refusal(derived, widths, 1, refused_arms=False)      # a diagnostic: only the derived rows
    assert kept is None or not kept.startswith("sp ")


def test_a_diagnostic_measures_beside_an_arm_whose_evaluation_is_refused(tmp_path):
    """A diagnostic (`--seeds`, no verdict) proceeds past an arm whose evaluation is refused (`ScaleTooComplex`): that
    arm's rows are undetermined with the refusal's reason, which is its issue, and the other arms are read as
    derived."""
    cap = ScaleTooComplex("a reduced scale of 33 monomials (more than 32)")

    def capped(cfg):
        if cfg.arm == "sp":
            raise cap
        return predicted(cfg)

    code, result = _run_coord(tmp_path, "128,256", 1, 3, predicted=capped,
                              engine_conformance=lambda cfg, **options: _CHECKS)
    rows = [row for row in result["criteria"] if row["arm"] == "sp"]
    assert rows and all(row["undetermined"] == str(cap) and row["predicted"] is None and row["passed"] is False
                        and row["decay_bounds"] is None for row in rows)
    assert result["issues"]["sp"] == [str(cap)]
    assert all(row["predicted"] is not None for row in result["criteria"] if row["arm"] != "sp" and
               row["quantity"] == "forward")
    assert all(str(cap) not in result["issues"][arm] for arm in ("mup", "engine"))
    assert result["kind"] == "diagnostic" and result["verdict"] is None and code == 0


def test_coord_fails_a_result_missing_an_arms_rows(tmp_path):
    criteria = coord.criteria

    def without_engine_delta(arm, derivation, widths, rms, steps):    # every row it keeps passes
        return [{**row, "undetermined": None, "reported": False, **_ON_THE_EXPONENT, "low_side": []}
                for row in criteria(arm, derivation, widths, rms, steps)
                if (arm, row["quantity"]) != ("engine", "delta")]

    code, result = _run_coord(tmp_path, "128,256", 1, gate=True, LOOKS={"llama": (3, 3)}, criteria=without_engine_delta,
                              engine_conformance=lambda cfg, **options: _CHECKS)
    assert result["criteria"] and all(row["passed"] for row in result["criteria"])
    assert result["verdict"] == "FAIL" and code == 1
    assert "engine delta blocks.stream: missing" in result["looks"][0]["reasons"]


_CRITERIA = coord.criteria    # `_all_pass` replaces coord.criteria


def _all_pass(arm, derivation, widths, rms, steps):
    return [{**row, "undetermined": None, "reported": False, **_ON_THE_EXPONENT, "low_side": []}
            for row in _CRITERIA(arm, derivation, widths, rms, steps)]


_ALL_PASS = dict(ARMS=("engine",), criteria=_all_pass, engine_conformance=lambda cfg, **options: _CHECKS)


def test_coord_at_its_looks_and_the_registered_widths_on_a_gpu_is_the_gate(tmp_path, capsys):
    """Every row passes: a --gate run at WIDTHS and STEPS on a GPU (`coord.on_gpu`, patched: the run is on CPU) is the
    gate, passing at its first look, with its device, schedule and looks recorded."""
    code, result = _gate(tmp_path)
    assert all(row["passed"] for row in result["criteria"])
    assert result["kind"] == "gate" and result["seeds"] == [1, 2] and result["device"] == "cpu"
    assert result["schedule"] == [2] and [(look["n"], look["verdict"]) for look in result["looks"]] == [(2, "PASS")]
    (look,) = result["looks"]
    assert (look["fail_level"], look["pass_level"]) == (coord.test_level(len(result["criteria"]) + 1, 0),
                                                        coord.pass_level(0))
    assert result["verdict"] == "PASS" and result["passed"] is True and code == 0
    out = capsys.readouterr().out
    assert "gate: PASS at look 0, seeds 1..2" in out and "no verdict" not in out


@pytest.mark.parametrize("registered, steps", [((128, 256, 512), 1), ((128, 256), 2), ((128, 256), 1)])
def test_coord_gate_elsewhere_is_a_check_without_a_verdict(tmp_path, capsys, registered, steps):
    """The run's widths or steps differ from the registered ones, or it runs on a CPU (PROTOCOL 1a.1 never uses a CPU
    number): the last case is at the registered widths and steps. The same sequential procedure runs."""
    assert not coord.on_gpu("cpu") and coord.on_gpu("cuda:0")
    code, result = _run_coord(tmp_path, "128,256", steps, gate=True, WIDTHS={"llama": registered}, STEPS=1,
                              LOOKS=ONE_LOOK, **_ALL_PASS)
    assert result["kind"] == "check" and result["seeds"] == [1, 2]
    assert result["verdict"] == "PASS" and result["passed"] is None and code == 0
    assert "check: PASS at look 0, seeds 1..2" in (out := capsys.readouterr().out) and "no verdict" in out


def test_coord_gate_fails_when_a_check_fails(tmp_path):
    def failing(arm, derivation, widths, rms, steps):
        return [{**row, "measured": 10.0} for row in _all_pass(arm, derivation, widths, rms, steps)]

    code, result = _gate(tmp_path, {"llama": (2, 3)}, criteria=failing)
    assert result["kind"] == "gate" and result["verdict"] == "FAIL" and result["passed"] is False and code == 1
    assert len(result["looks"]) == 1    # a fail-class rejection stops at once


def test_coord_refuses_to_skip_conformance_for_the_gate(tmp_path, capsys):
    """--skip-conformance is for a check: a gate run (the registered widths and steps on a GPU, patched) with it is
    refused before anything runs."""
    with pytest.raises(SystemExit) as exit_info:
        _invoke_coord(tmp_path, "128,256", 1, ["--gate", "--skip-conformance"], WIDTHS=PAIR, STEPS=1,
                      on_gpu=lambda device: True, **_ALL_PASS)
    assert exit_info.value.code == 2 and "--skip-conformance is for a check only" in capsys.readouterr().err
    assert not (tmp_path / "coord.json").exists()


def test_coord_skips_conformance_in_a_check_and_has_no_result(tmp_path, capsys):
    """A run with --skip-conformance never runs module conformance, so it has no check result (exit 1, ``passed``
    None) and says so; its lines carry the run's kind unless it is the gate. Without the flag conformance runs."""
    ran = []
    patches = {**_ALL_PASS, "engine_conformance": lambda cfg, **options: ran.append(cfg) or _CHECKS}
    _invoke_coord(tmp_path / "full", "128,256", 1, ["--seeds", "2"], WIDTHS=PAIR, STEPS=1, **patches)
    assert ran and "NOT run" not in capsys.readouterr().out
    ran.clear()
    code, out = _invoke_coord(tmp_path / "skipped", "128,256", 1, ["--gate", "--skip-conformance"],
                              WIDTHS={"llama": (128, 256, 512)}, STEPS=1, LOOKS=ONE_LOOK, **patches)
    result = json.loads(out.read_text(encoding="utf-8"))
    assert code == 1 and not ran and result["kind"] == "check"
    assert result["skip_conformance"] is True and result["passed"] is None and result["verdict"] == "PASS"
    assert result["conformance_failures"] is None
    lines = capsys.readouterr().out.splitlines()
    assert any("check: NO RESULT, module conformance NOT run (--skip-conformance)" in line for line in lines)
    rows = [line for line in lines if " derived " in line]
    assert rows and all(line.startswith("[check] ") for line in rows)
    _invoke_coord(tmp_path / "diagnostic", "128,256", 1, ["--seeds", "2", "--skip-conformance"], WIDTHS=PAIR,
                  STEPS=1, **patches)
    assert "[diagnostic] engine " in capsys.readouterr().out


def test_coord_diagnostic_is_no_verdict_even_at_the_registered_widths(tmp_path, capsys):
    code, result = _run_coord(tmp_path, "128,256", 1, 2, WIDTHS=PAIR, STEPS=1, **_ALL_PASS)
    first = coord.DIAGNOSTIC_FIRST_SEED
    assert result["kind"] == "diagnostic" and result["seeds"] == [first, first + 1] and result["schedule"] == [2]
    assert (result["looks"][0]["fail_level"], result["looks"][0]["pass_level"]) == (
        coord.test_level(len(result["criteria"]) + 1, 0), coord.pass_level(0))
    assert result["verdict"] is None and result["passed"] is None and code == 0
    assert f"diagnostic: no verdict (seeds {first}..{first + 1})" in capsys.readouterr().out


def test_look_schedule_is_strictly_increasing_and_spends_less_than_each_share():
    """n_k = ⌈n0·2^(k/2)⌉ up to the cap (exact integers); `coord.look_level` spends share / 2^(k+1) at look k, so all
    looks of any schedule spend less than each share, whose two sum to the registered 0.05 (`claims.SPENT_LEVEL`)."""
    assert coord.look_schedule(8, 256) == [8, 12, 16, 23, 32, 46, 64, 91, 128, 182, 256]
    assert coord.look_schedule(2, 6) == [2, 3, 4, 6] and coord.look_schedule(5, 5) == [5]
    for n0 in range(2, 40):
        looks = coord.look_schedule(n0, 10 ** 5)
        assert all(a < b for a, b in zip(looks, looks[1:]))
    for n0, cap in ((2, 10 ** 5), (3, 1000), (7, 999_999)):
        looks = coord.look_schedule(n0, cap)
        assert all((n - 1) ** 2 < n0 * n0 * 2 ** k <= n * n for k, n in enumerate(looks))
        assert all(n == n0 * 2 ** (k // 2) for k, n in enumerate(looks) if k % 2 == 0)
        assert looks[-1] <= cap < math.isqrt(n0 * n0 * 2 ** len(looks) - 1) + 1
    for n0, cap in ((1, 8), (0, 8), (9, 8)):
        with pytest.raises(ValueError, match="the looks need 2 ≤ n0 ≤ cap"):
            coord.look_schedule(n0, cap)
    assert coord.FAIL_SHARE + coord.PASS_SHARE == Fraction(1, 20)
    for share in (coord.FAIL_SHARE, coord.PASS_SHARE):
        assert [coord.look_level(share, k) for k in range(3)] == [share / 2, share / 4, share / 8]
        assert sum(coord.look_level(share, k) for k in range(64)) == share * (1 - Fraction(1, 2 ** 64))
    for look in range(4):
        assert Fraction(coord.pass_level(look)) <= coord.look_level(coord.PASS_SHARE, look)
        assert Fraction(coord.test_level(7, look)) <= coord.look_level(coord.FAIL_SHARE, look) / (2 * 7)
        assert coord.test_level(7, look) == pytest.approx(float(coord.FAIL_SHARE) / 2 ** (look + 1) / 14, rel=1e-15)


@pytest.mark.parametrize("looks, reason", [
    ({"llama": (2, 10 ** 6)}, "the registered cap 1000000 reaches the selector's seeds"),
    ({"llama": (1, 8)}, "the looks need 2 ≤ n0 ≤ cap")])
def test_coord_refuses_a_cap_reaching_the_selectors_seeds_and_a_first_look_below_two(tmp_path, capsys, looks, reason):
    with pytest.raises(SystemExit) as exit_info:
        _invoke_coord(tmp_path, "128,256", 1, ["--gate"], LOOKS=looks, measure=_unreachable)
    assert exit_info.value.code == 2 and reason in capsys.readouterr().err
    assert not (tmp_path / "coord.json").exists()


@pytest.mark.parametrize("flag", [["--looks", "2,3"], ["--cap", "512"], ["--n0", "4"], ["--count", "x.json"],
                                  ["--pilot"]])
def test_coord_has_no_command_line_path_to_set_looks_or_a_cap(tmp_path, flag):
    """The looks are registered in `coord.LOOKS` only: no flag sets them, a cap or a count."""
    with pytest.raises(SystemExit) as exit_info:
        _invoke_coord(tmp_path, "128,256", 1, ["--gate", *flag], measure=_unreachable)
    assert exit_info.value.code == 2


def test_selector_seeds_leave_every_hotelling_test_three_denominator_df():
    """A two-term law has the most lack-of-fit df, p = widths − 2; the selector runs p + 3 seeds from
    SELECTOR_FIRST_SEED: 7 at Llama's registered 6 widths, 6 at DeepSeek's 5."""
    first = coord.SELECTOR_FIRST_SEED
    assert first == 10 ** 6
    assert coord.selector_seeds(len(coord.WIDTHS["llama"])) == range(first, first + 7)
    assert coord.selector_seeds(len(coord.WIDTHS["deepseek"])) == range(first, first + 6)
    for widths in range(3, 9):
        assert len(coord.selector_seeds(widths)) - (widths - 2) == 3


def test_the_registered_looks_stay_below_the_selectors_seeds():
    """PROTOCOL 1a.1: the gate's 1..cap and the selector's seeds from 10⁶ never meet, for every model: model
    construction reseeds the same init from a seed."""
    assert set(coord.LOOKS) == set(coord.ARCHS)
    for arch, (n0, cap) in coord.LOOKS.items():
        looks = coord.look_schedule(n0, cap)
        assert looks[-1] <= cap < coord.SELECTOR_FIRST_SEED == coord.selector_seeds(len(coord.WIDTHS[arch])).start


def test_coord_refuses_gate_seeds_reaching_the_selectors(tmp_path):
    """With the selector from seed 4 (SELECTOR_FIRST_SEED patched), a cap of 4 would run seed 4: refused before any
    measurement."""
    with pytest.raises(SystemExit) as exit_info:
        _invoke_coord(tmp_path, "128,256", 1, ["--gate"], SELECTOR_FIRST_SEED=4, LOOKS={"llama": (2, 4)},
                      measure=_unreachable)
    assert exit_info.value.code == 2 and not (tmp_path / "coord.json").exists()


def _unreachable(*args):
    raise AssertionError("measured after a refusal")


def test_coord_refuses_the_gate_of_a_model_whose_looks_are_pending(tmp_path, capsys):
    """A model in `coord.LOOKS_PENDING` holds stand-in looks: `--gate` is refused before any measurement, a check
    included; its selector pilot and a diagnostic still run."""
    with pytest.raises(SystemExit) as exit_info:
        _invoke_coord(tmp_path, "128,256", 1, ["--gate"], LOOKS_PENDING=("llama",), measure=_unreachable)
    assert exit_info.value.code == 2 and "llama's looks are not registered" in capsys.readouterr().err
    assert not (tmp_path / "coord.json").exists()
    _, result = _run_coord(tmp_path / "diagnostic", "128,256", 1, 3, LOOKS_PENDING=("llama",), ARMS=("engine",),
                           skip_conformance=True)
    assert result["kind"] == "diagnostic"


def test_a_diagnostic_reads_no_seed_of_the_gate_or_the_selector(tmp_path):
    """A diagnostic's seeds start at DIAGNOSTIC_FIRST_SEED, past every registered cap and the selector's seeds at any
    width count, so no diagnostic is an unregistered look at the gate's data."""
    _, result = _run_coord(tmp_path, "128,256", 1, 3, ARMS=("engine",), skip_conformance=True)
    first = coord.DIAGNOSTIC_FIRST_SEED
    assert result["seeds"] == [first, first + 1, first + 2]
    assert max(cap for _, cap in coord.LOOKS.values()) < coord.SELECTOR_FIRST_SEED
    assert all(coord.selector_seeds(widths).stop <= first for widths in range(2, 100))


def test_coord_selector_runs_its_seeds_and_records_conformance_without_a_verdict(tmp_path):
    seen = []
    checks = [Check("forward", "powered", 0.0, 0.1, 0.002, 3), Check("grad", "noisy", 0.0, 0.0, 0.5, 3),
              Check("delta", "off", 0.0, 2.0, 0.002, 3)]

    def conformance(cfg, **options):
        seen.append(options)
        return {"width": checks}

    code, result = _run_coord(tmp_path, "128,256", 1, ARMS=("engine",), selector=True, engine_conformance=conformance)
    first = coord.SELECTOR_FIRST_SEED
    assert result["kind"] == "selector" and result["seeds"] == [first, first + 1, first + 2]    # 2 widths: 3 seeds
    assert result["passed"] is None and result["verdict"] is None and code == 0
    assert [(o["seeds"], o["first_seed"]) for o in seen] == [(3, first)]
    level = coord.test_level(coord.n_row_tests(result["criteria"]) + n_tests(checks), 0)
    record = result["conformance"]
    assert record["error"] is None and record["tests"] == 3
    for row, check in zip(record["checks"], [replace(c, name=f"width:{c.name}") for c in checks]):
        assert row == {"quantity": check.quantity, "name": check.name, "engine": check.engine,
                       "measured": check.measured, "se": check.se, "seeds": check.seeds,
                       "one_sided": check.side is not None, "failure": check.failure(coord.TOLERANCE, level)}
    assert [row["failure"] is None for row in record["checks"]] == [True, True, False]


def test_coord_selector_records_a_conformance_measurement_error(tmp_path):
    def failing(cfg, **options):
        raise RuntimeError("held top-k selection was not recorded")

    code, result = _run_coord(tmp_path, "128,256", 1, ARMS=("engine",), selector=True, engine_conformance=failing)
    assert code == 0 and result["conformance"] == {
        "error": "RuntimeError: held top-k selection was not recorded", "checks": [], "tests": 0}


def test_coord_selector_can_skip_conformance(tmp_path):
    ran = []
    _invoke_coord(tmp_path / "skipped", "128,256", 1, ["--selector", "--skip-conformance"], ARMS=("engine",),
                  engine_conformance=lambda cfg, **options: ran.append(cfg) or _CHECKS)
    skipped = json.loads((tmp_path / "skipped" / "coord.json").read_text())
    assert not ran and skipped["conformance"] is None and skipped["conformance_seeds"] is None


def test_coord_runs_its_models_registered_widths_by_default(tmp_path):
    """Without --widths a run is at its model's entry of `coord.WIDTHS` (patched: the other model's differs)."""
    out = tmp_path / "coord.json"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(coord, "WIDTHS", {"llama": (128, 256), "deepseek": (256, 512)})
        patch.setattr("sys.argv", ["coord", "--arch", "llama", "--seeds", "2", "--skip-conformance", "--steps", "1",
                                   "--out", str(out), "--device", "cpu"])
        patch.setattr(coord, "ARMS", ("engine",))
        patch.setattr(coord.design, "refusal", lambda *refused, **options: None)    # two widths certify no law
        coord.main()
    assert json.loads(out.read_text(encoding="utf-8"))["widths"] == [128, 256]


def test_coord_needs_exactly_one_of_gate_selector_or_seeds(tmp_path):
    for seeding in ([], ["--gate", "--seeds", "2"], ["--selector", "--gate"]):
        with pytest.raises(SystemExit) as exit_info:
            _invoke_coord(tmp_path, "128,256", 1, seeding)
        assert exit_info.value.code == 2


def test_coord_trains_every_objective_the_graph_takes_as_a_loss_input():
    """The DeepSeek indexer's objective is a loss input: coord steps on train.py's loss (cross entropy plus every
    indexer KL), so the indexer is trained; a model whose loss leaves an objective out is refused."""
    traced = Traced(Graph(), {}, stack_outside={"enc": frozenset(), "dec": frozenset()})    # DeepSeekV41's stacks
    cfg = coord._config(_coord_args(arch="deepseek", log2_lr=-10), "deepseek", "sp", 128, 1, [128, 256])
    tokens = torch.randint(0, cfg.vocab, (2, cfg.seq + 1), generator=torch.Generator().manual_seed(0))
    model, groups, _ = arms.build(cfg, fast=False, indexer_loss=True)
    indexer = {name: p.detach().clone() for name, p in model.named_parameters() if ".indexer." in name}
    coord.measure(model, groups, tokens, 1, traced, {})
    assert indexer and all(not torch.equal(p, dict(model.named_parameters())[name]) for name, p in indexer.items())
    model, groups, _ = arms.build(cfg, fast=False)
    with pytest.raises(ValueError, match="0 indexer terms for the forward's [1-9][0-9]* objectives"):
        coord.measure(model, groups, tokens, 1, traced, {})


def test_coord_criteria_fail_a_slope_off_the_derived_exponent():
    cfg = coord._config(_coord_args(), "llama", "engine", 128, 1, [128, 256, 512])
    traced, derivation = predicted(cfg)
    widths = [128, 256, 512]
    rng = np.random.default_rng(0)
    off = {width: {("forward", "out.weight"): _seeds(float(width), rng)} for width in widths}  # slope +1, derived -1/2
    on = {width: {("forward", "out.weight"): _seeds(width ** -0.5, rng)} for width in widths}
    (failed,) = coord.judge(coord.criteria("engine", derivation, widths, off, coord.STEPS), 0, 0)
    (passed,) = coord.judge(coord.criteria("engine", derivation, widths, on, coord.STEPS), 0, 0)
    assert failed["predicted"] == pytest.approx(-0.5) and failed["measured"] == pytest.approx(1.0, abs=0.02)
    assert failed["passed"] is False and failed["undetermined"] is None
    assert passed["measured"] == pytest.approx(-0.5, abs=0.02) and passed["passed"] is True


def test_ordinary_scales_reject_an_unreadable_init_and_a_gradient_dependent_step(monkeypatch):
    cfg = coord._config(_coord_args(), "llama", "mup", 128, 1, [128, 256, 512])
    traced, _ = predicted(cfg)
    with pytest.raises(ValueError, match="on .*the update depends on the gradient"):
        arms.ordinary_scales(cfg, traced, SGD)
    construct = arms.construct

    def random_gain(cfg, **options):
        model = construct(cfg, **options)
        with torch.no_grad():
            model.norm.weight.normal_()
        return model

    monkeypatch.setattr(arms, "construct", random_gain)
    with pytest.raises(ValueError, match="norm.weight: left as constructed but not constant-valued"):
        arms.ordinary_scales(cfg, traced, ADAM)


def test_ordinary_prediction_honours_the_arms_init_where_the_trace_reads_a_zero(monkeypatch):
    """The trace marks zero_init from the model as constructed; the SP arm draws every matrix, so marking the logits'
    weight zero at construction must not change the SP prediction, nor the engine's cached graph."""
    cfg = coord._config(_coord_args(), "llama", "sp", 128, 1, [128, 256, 512])
    traced, derivation = predicted(cfg)
    engine = arms.engine

    def built_zero(cfg):
        traced, derivation, rules = engine(cfg)
        graph = copy.deepcopy(traced.graph)
        graph.params["out.weight"].zero_init = True
        return replace(traced, graph=graph), derivation, rules

    monkeypatch.setattr(arms, "engine", built_zero)
    _, honoured = predicted(cfg)
    assert honoured.graph.params["out.weight"].zero_init is False
    assert traced.graph.params["out.weight"].zero_init is False
    logits = traced.graph.loss_inputs[0].name
    assert honoured.forward[logits] == derivation.forward[logits] and honoured.delta[logits] == derivation.delta[logits]
    ordinary_init_std = arms.ordinary_init_std
    monkeypatch.setattr(arms, "engine", engine)
    monkeypatch.setattr(arms, "ordinary_init_std", lambda cfg, shapes, name, parameter: (
        0.0 if name == "out.weight" else ordinary_init_std(cfg, shapes, name, parameter)))
    _, zeroed = predicted(cfg)
    assert zeroed.graph.params["out.weight"].zero_init is True and zeroed.forward[logits] != derivation.forward[logits]
    assert arms.engine(cfg)[0].graph.params["out.weight"].zero_init is False    # the cached trace is not mutated


def test_ordinary_scales_reject_an_init_zero_at_some_sizes_only(monkeypatch):
    cfg = coord._config(_coord_args(), "llama", "sp", 128, 1, [128, 256, 512])
    traced, _ = predicted(cfg)
    ordinary_init_std = arms.ordinary_init_std
    monkeypatch.setattr(arms, "ordinary_init_std", lambda cfg, shapes, name, parameter: (
        0.0 if name == "out.weight" and cfg.width == 128 else ordinary_init_std(cfg, shapes, name, parameter)))
    with pytest.raises(ValueError, match=r"out\.weight: init std \[0\.0, .*\] .* is zero at some sizes only"):
        arms.ordinary_scales(cfg, traced, ADAM)


@pytest.mark.parametrize("error", [
    ValueError("delta keymask: non-finite or negative RMS"),
    AssertionError("sdpa: the reference path's value differs from the fused op's"),
    RuntimeError("held top-k selection was not recorded"),
], ids=lambda error: type(error).__name__)
def test_coord_gates_a_conformance_measurement_error(tmp_path, error):
    def failing(cfg, **options):
        raise error

    code, result = _gate(tmp_path, {"llama": (2, 3)}, engine_conformance=failing)
    assert all(row["passed"] for row in result["criteria"]) and len(result["looks"]) == 1
    assert result["conformance_failures"] == [f"{type(error).__name__}: {error}"]
    assert result["kind"] == "gate" and result["passed"] is False and code == 1


def test_the_slope_checks_err_at_their_share_of_the_fail_share():
    """A look's fail-class tests (slope checks, lack-of-fit tests, conformance tests) and both models share the look's
    part of FAIL_SHARE: their levels, over all of a run's tests, sum to it. A one-row run on the exponent, judged by
    `coord.judge` with no allowance (the power rule off: it needs a positive allowance), fails its slope check at the
    level, within four binomial standard errors, whether it is two-sided or one-sided (crossovers lowering or raising
    it), so the gate fails a correct engine at most at FAIL_SHARE over all its looks."""
    checks = 7
    for look in range(3):
        assert len(coord.ARCHS) * checks * coord.test_level(checks, look) == pytest.approx(
            float(coord.look_level(coord.FAIL_SHARE, look)))
    level = coord.test_level(1, 0)
    rng = np.random.default_rng(5)
    draws, seeds = 20000, 4
    samples = rng.standard_normal((draws, seeds))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(coord, "SLOPE_TOLERANCE", 0.0)
        patch.setattr(coord.Check, "seeds_needed", lambda self, allowance, level: None)
        for direction in (None, crossover.LOWERS, crossover.RAISES):
            failed = 0
            for sample in samples:
                (row,) = coord.judge([{
                    "quantity": "forward", "tensor": "x", "direction": direction, "predicted": 0.0,
                    "measured": float(sample.mean()), "low_side": [], "decay_bounds": None,
                    "slope": {"se": float(sample.std(ddof=1) / math.sqrt(seeds)), "seeds": seeds}}], 0, 0)
                failed += not _slope_holds(row)
            assert abs(failed / draws - level) <= 4 * math.sqrt(level * (1 - level) / draws), direction


def test_coord_resumes_a_killed_run_exactly(tmp_path):
    """A run killed after N measurements leaves a checkpoint with N samples and no output; with its last line cut
    short, the rerun measures the rest and that sample, writes the uninterrupted run's criteria, and removes the
    checkpoint."""
    seeding = ["--seeds", "2", "--skip-conformance"]
    real, calls, kill_after = coord.measure, [], 3

    def killed(*args):
        if len(calls) == kill_after:
            raise KeyboardInterrupt
        return counted(*args)

    def counted(*args):
        calls.append(1)
        return real(*args)

    patches = {"WIDTHS": PAIR, "STEPS": 1}
    _, whole = _invoke_coord(tmp_path / "whole", "128,256", 1, seeding, **patches)
    with pytest.raises(KeyboardInterrupt):
        _invoke_coord(tmp_path / "resumed", "128,256", 1, seeding, measure=killed, **patches)
    out = tmp_path / "resumed" / "coord.json"
    partial = out.with_name("coord.json.partial.jsonl")
    lines = partial.read_text().splitlines()
    assert len(lines) == 1 + kill_after and not out.exists()    # the run line, then a line per sample
    partial.write_text("\n".join(lines)[:-20])    # the kill cut the last line mid-way
    calls.clear()
    _invoke_coord(tmp_path / "resumed", "128,256", 1, seeding, measure=counted, **patches)
    assert len(calls) == 2 * 2 * len(coord.ARMS) - kill_after + 1 and not partial.exists()    # widths x seeds x arms
    whole_criteria = json.loads(whole.read_text(encoding="utf-8"))["criteria"]
    assert json.loads(out.read_text(encoding="utf-8"))["criteria"] == whole_criteria


@pytest.mark.parametrize("helper, before, after", [("git_commit", "aaaa111", "bbbb222"),
                                                   ("git_edits", "dddd333", "eeee444"),
                                                   ("git_commit", "aaaa111", None)],
                         ids=["commit", "uncommitted edits", "unknown commit"])
def test_coord_refuses_a_checkpoint_of_other_code(tmp_path, capsys, monkeypatch, helper, before, after):
    """A killed run's checkpoint names its code (the commit and a hash of the uncommitted edits): a rerun on other
    code, or on code git cannot tell, is refused, naming both."""
    real, calls = coord.measure, []

    def killed(*args):
        if calls:
            raise KeyboardInterrupt
        calls.append(1)
        return real(*args)

    monkeypatch.setattr(coord, helper, lambda: before)
    with pytest.raises(KeyboardInterrupt):
        _invoke_coord(tmp_path, "128,256", 1, ["--seeds", "2", "--skip-conformance"], measure=killed)
    monkeypatch.setattr(coord, helper, lambda: after)
    with pytest.raises(SystemExit):
        _invoke_coord(tmp_path, "128,256", 1, ["--seeds", "2", "--skip-conformance"])
    err = capsys.readouterr().err
    key = helper.removeprefix("git_")
    assert ("git cannot tell" in err if after is None else f"'{key}': '{before}'" in err and f"'{key}': '{after}'" in err)


def test_coord_output_killed_while_published_is_not_taken_as_done(tmp_path, monkeypatch):
    """The output is published atomically (`coord._publish`): a run killed between writing it and moving it in place
    leaves no output, so its rerun measures again from the checkpoint and publishes it."""
    real = coord.os.replace

    def killed(source, target):
        if Path(target).name.endswith(".json"):
            raise KeyboardInterrupt
        return real(source, target)

    monkeypatch.setattr(coord.os, "replace", killed)
    with pytest.raises(KeyboardInterrupt):
        _invoke_coord(tmp_path, "128,256", 1, ["--seeds", "2", "--skip-conformance"])
    outputs = [path for path in tmp_path.rglob("*.json")]
    assert outputs == []
    monkeypatch.setattr(coord.os, "replace", real)
    code, out = _invoke_coord(tmp_path, "128,256", 1, ["--seeds", "2", "--skip-conformance"])
    assert json.loads(out.read_text(encoding="utf-8"))["criteria"] and not list(tmp_path.rglob("*.partial.jsonl"))


@pytest.mark.parametrize("header", ["", '{"arch": "ll'], ids=["empty", "cut-off"])
def test_load_checkpoint_starts_over_from_a_file_without_a_complete_run_line(tmp_path, header):
    path, run = tmp_path / "out.partial.jsonl", {"arch": "llama", "commit": "c", "edits": "e"}
    path.write_text(header)
    assert coord.load_checkpoint(path, run, None) == ({}, {})
    assert path.read_text() == json.dumps(run) + "\n" and not list(tmp_path.glob("*.tmp"))


def test_load_checkpoint_writes_through_the_durable_writer_and_replaces_a_cut_tail_atomically(tmp_path, monkeypatch):
    path, run = tmp_path / "out.partial.jsonl", {"arch": "llama", "commit": "c", "edits": "e"}
    written, real = [], coord._write_durable
    monkeypatch.setattr(coord, "_write_durable", lambda target, text: (written.append(target), real(target, text)))
    tmp = path.with_name(path.name + ".tmp")
    assert coord.load_checkpoint(path, run, None) == ({}, {}) and written == [tmp]      # the header, fsynced, then replaced
    sample = json.dumps(["sp", 128, 1, [["forward", "x", 0.5]]])
    path.write_text(json.dumps(run) + "\n" + sample + "\n" + sample[:9])
    written.clear()
    assert coord.load_checkpoint(path, run, None) == ({("sp", 128, 1): {("forward", "x"): 0.5}}, {}) and written == [tmp]
    assert path.read_text() == json.dumps(run) + "\n" + sample + "\n" and not tmp.exists()


def test_coord_refuses_a_checkpoint_of_another_run(tmp_path, capsys):
    seeding = ["--skip-conformance"]
    real, calls = coord.measure, []

    def killed(*args):
        if calls:
            raise KeyboardInterrupt
        calls.append(1)
        return real(*args)

    with pytest.raises(KeyboardInterrupt):
        _invoke_coord(tmp_path, "128,256", 1, ["--seeds", "2", *seeding], measure=killed)
    with pytest.raises(SystemExit):
        _invoke_coord(tmp_path, "128,256", 1, ["--seeds", "3", *seeding])
    err = capsys.readouterr().err
    assert "'looks': [2]" in err and "'looks': [3]" in err


def test_coord_refuses_to_resume_a_gate_under_another_schedule(tmp_path, capsys):
    """The run identity holds the look schedule: a gate killed under looks [2, 3] is not resumed under [2, 3, 4]."""
    real, calls = coord.measure, []

    def killed(*args):
        if calls:
            raise KeyboardInterrupt
        calls.append(1)
        return real(*args)

    seeding = ["--gate", "--skip-conformance"]
    with pytest.raises(KeyboardInterrupt):
        _invoke_coord(tmp_path, "128,256", 1, seeding, LOOKS={"llama": (2, 3)}, measure=killed)
    with pytest.raises(SystemExit):
        _invoke_coord(tmp_path, "128,256", 1, seeding, LOOKS={"llama": (2, 4)})
    err = capsys.readouterr().err
    assert "'looks': [2, 3]" in err and "'looks': [2, 3, 4]" in err


def test_coord_never_looks_again_at_an_existing_output(tmp_path):
    """A published output is final: rerunning the gate, under any schedule, measures nothing, keeps it and returns its
    exit code (1: a check without module_conformance, `coord._exit_code`)."""
    first, out = _invoke_coord(tmp_path, "128,256", 1, ["--gate", "--skip-conformance"], LOOKS={"llama": (2, 2)},
                           **_ALL_PASS)
    published = out.read_text()
    code, _ = _invoke_coord(tmp_path, "128,256", 1, ["--gate", "--skip-conformance"], LOOKS={"llama": (2, 3)},
                            measure=_unreachable, predicted=_unreachable)
    assert code == first == 1 and out.read_text() == published


DOUBLINGS = [1, 2, 4, 8, 16, 32]    # the review's ratios: its float annihilator misses the constant by 2⁻⁵⁶..2⁻⁵⁴


def _constant_null_fit(seed, shift=0.0, seeds=200):
    """`coord.low_side` of RMS = 1 + ``shift`` (r / 32)² + 2⁻⁵² noise against RMS = a + b / r at DOUBLINGS (its
    normaliser r⁰ = 1): ``shift`` 0 is an exact null (a constant lies in the law's span)."""
    rng = np.random.default_rng(seed)
    rms = 1 + shift * (np.asarray(DOUBLINGS) / 32.0) ** 2 + 2.0 ** -52 * rng.standard_normal((seeds, len(DOUBLINGS)))
    return coord.low_side(0.0, 1, [1.0], DOUBLINGS, rms)


def test_exact_hotelling_rejects_a_null_whose_noise_is_below_the_float_annihilators_error_at_its_level():
    """A constant mean is in span(1, 1/r) exactly; at noise 2⁻⁵² and 200 seeds the float QR annihilator's error
    (Mᵀ1 ≠ 0) gave noncentrality ~90, rejecting every draw. The exact annihilator's statistic (`coord.exact_hotelling`)
    does not drift: over 40 draws it rejects at most 6 times at level 0.05 (P(Bin(40, 0.05) ≥ 7) < 0.007)."""
    found = [coord.lack_of_fit(_constant_null_fit(seed), 0.05) for seed in range(40)]
    assert sum(coord.lack_of_fit_fails(f) for f in found) <= 6, [f["D2"] for f in found]


def test_exact_hotelling_rejects_an_alternative_at_the_nulls_noise():
    """The detector fires at that operating point: a 2⁻⁴⁶ quadratic bump (outside span(1, 1/r)) under the same 2⁻⁵²
    noise and 200 seeds rejects in every draw, certified."""
    for seed in range(5):
        found = coord.lack_of_fit(_constant_null_fit(seed, shift=2.0 ** -46), 0.05)
        assert found["D2_rejects"] and found["D2_reading"] == "Hotelling's T², exact", found


@pytest.mark.parametrize("seeds", [40, len(DOUBLINGS) - 1])
def test_exact_hotelling_is_hotellings_t2_on_an_exact_annihilator(seeds):
    """On a bump outside span(1, 1/r), `coord.exact_hotelling` (its annihilator enclosed in intervals) is Hotelling's
    T² of Bᵀy for an exact rational annihilator B of X = [1, 1/r] (row i: (1/r₁ − 1/r₂, 1/r₂ − 1/r₀, 1/r₀ − 1/r₁) on
    widths i..i+2, BᵀX = 0 checked exactly), down to W − 1 seeds (one more than its W − 2 lack-of-fit df)."""
    fit = _constant_null_fit(3, shift=2.0 ** -46, seeds=seeds)
    r = [Fraction(x) for x in DOUBLINGS]
    rows = []
    for i in range(len(r) - 2):
        row = [Fraction(0)] * len(r)
        row[i], row[i + 1], row[i + 2] = 1 / r[i + 1] - 1 / r[i + 2], 1 / r[i + 2] - 1 / r[i], 1 / r[i] - 1 / r[i + 1]
        assert sum(row) == 0 and sum(k / x for k, x in zip(row, r)) == 0
        rows.append(row)
    zs = [[sum(k * Fraction(y) for k, y in zip(row, seed)) for row in rows] for seed in fit["samples"]]
    mean = [sum(z[j] for z in zs) / seeds for j in range(len(rows))]
    cov = [[sum((z[i] - mean[i]) * (z[j] - mean[j]) for z in zs) / (seeds - 1) for j in range(len(rows))]
           for i in range(len(rows))]
    system = [row + [m] for row, m in zip(cov, mean)]
    for i in range(len(system)):        # exact Gauss–Jordan on [S | z̄] (S positive definite)
        system[i] = [x / system[i][i] for x in system[i]]
        for other in range(len(system)):
            if other != i:
                system[other] = [x - system[other][i] * y for x, y in zip(system[other], system[i])]
    reference = seeds * sum(m * row[-1] for m, row in zip(mean, system))
    found = coord.exact_hotelling(fit)
    assert found <= reference and float(found) == pytest.approx(float(reference), rel=1e-9)
    assert coord.lack_of_fit(fit, 0.05)["D2_rejects"]


@pytest.mark.parametrize("level", [1e-7, 3e-7, 1.15e-4, 0.05])
@pytest.mark.parametrize("p, seeds", [(1, 3), (2, 7), (4, 7), (4, 200), (3, 2400), (1, 20001)])
def test_certified_threshold_is_an_outward_certified_hotelling_quantile(level, p, seeds):
    """`coord.certified_threshold` is the shared outward-certified F quantile (`experiments.quantiles.f_isf`) times
    Hotelling's p (n − 1) / (n − p): at least the exact quantile (60-digit mpmath reference) and within 10⁻⁹ of it."""
    from experiments.quantiles import f_isf

    found = coord.certified_threshold(level, p, seeds)
    assert found == f_isf(level, p, seeds - p) * Fraction(p * (seeds - 1), seeds - p)
    with mp.workdps(60):
        d1, d2 = mp.mpf(p), mp.mpf(seeds - p)

        def excess(t):
            return mp.betainc(d2 / 2, d1 / 2, 0, d2 / (d2 + d1 * t), regularized=True) - mp.mpf(level)

        guess = mp.mpf(float(stats.f.isf(level, p, seeds - p)))
        exact = mp.findroot(excess, (guess * (1 - mp.mpf(10) ** -6), guess * (1 + mp.mpf(10) ** -6)),
                            solver="anderson") * p * (seeds - 1) / (seeds - p)
        value = mp.mpf(found.numerator) / found.denominator
        assert exact <= value <= exact * (1 + mp.mpf(10) ** -9)


CUBES = [1, 8, 64, 512]    # r^(-2/3) = 1, 1/4, 1/16, 1/64: a non-dyadic exponent whose terms floats hold exactly


def _two_thirds_null(seed, floats=False):
    """`coord.low_side` of 200 seeds of RMS = 2⁻²⁰ + r^(-2/3) (exactly on the law a + b r^(-2/3), power 1, drop 2/3)
    times 1 + 2⁻⁵² noise at CUBES; ``floats``: its exponents read as their floats' binary values (the old record)."""
    rng = np.random.default_rng(seed)
    mean = 2.0 ** -20 + np.array([1, 1 / 4, 1 / 16, 1 / 64])
    fit = coord.low_side(0, 1, [Fraction(2, 3)], CUBES, mean * (1 + 2.0 ** -52 * rng.standard_normal((200, 4))))
    return fit | {"exponents": [str(Fraction(float(Fraction(x)))) for x in fit["exponents"]]} if floats else fit


def test_low_side_records_its_exponents_exactly_so_the_certified_null_is_the_law():
    """A gap of 2/3 is not dyadic: `coord.low_side` records the exponents as exact fractions ("-2/3"), so
    `coord.exact_hotelling`'s X is the law and an exact null at noise 2⁻⁵² is rejected at most 6 times in 40 draws at
    level 0.05 (P(Bin(40, 0.05) ≥ 7) < 0.007); read as floats (r^-0.666…63 misses r^(-2/3) by about one ulp at 512)
    the same draws are rejected in at least 35."""
    assert _two_thirds_null(0)["exponents"] == ["0", "-2/3"]
    for floats, rejected in ((False, lambda k: k <= 6), (True, lambda k: k >= 35)):
        found = [coord.lack_of_fit(_two_thirds_null(seed, floats), 0.05) for seed in range(40)]
        failed = sum(f["D2_rejects"] if floats else coord.lack_of_fit_fails(f) for f in found)    # the null: both fail
        assert rejected(failed), (floats, [f["D2"] for f in found])
