import copy
from dataclasses import asdict, replace
from datetime import timedelta
from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.models.deepseek import DeepSeekV41, Dims, MoE, STREAMS
from experiments.release import arms, check_env, collect, coord, sweep, train
from experiments.release.arms import predicted
from experiments.release.config import RunConfig
from tensor_engine import ADAM, SGD, crossover
from tensor_engine.errors import ScaleTooComplex
from tensor_engine.frontend import Traced
from tensor_engine.graph import Graph
from tensor_engine.validate import Check, n_tests
from tests import bands
from tests.release_coord import (
    _CHECKS,
    _coord_args,
    _invoke_coord,
    _run_coord,
    _sample_cache,
    _seeds,
    _slope_holds,
)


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


# A row measured on its derived exponent, seeds agreeing exactly: the slope check holds (`coord.judge`).
_ON_THE_EXPONENT = {"direction": None, "measured": 0.0, "predicted": 0.0,
                    "slope": {"se": 0.0, "seeds": 3},
                    "decay_bounds": {side: {"side": side, "power": "1", "constant": 1.0, "mean": 1.0, "se": 0.0,
                                            "df": 2} for side in coord.SIDES}}


ONE_LOOK = {"llama": (2, 2)}    # `coord.LOOKS` patched to one look of two seeds


def _gate(tmp_path, looks=ONE_LOOK, **patches):
    """A gate run (`--gate`) at the registered widths (PAIR, one step, patched) on a GPU (`coord.on_gpu` patched: the
    run is on CPU) at the looks ``looks``, every row passing (`_ALL_PASS`); (exit code, JSON)."""
    return _run_coord(tmp_path, "128,256", 1, gate=True, WIDTHS=PAIR, STEPS=1, LOOKS=looks,
                      on_gpu=lambda device: True, **{**_ALL_PASS, **patches})


@pytest.fixture(scope="module")
def gate_sample(tmp_path_factory):
    """Shared output directory and cache of real one-look samples for the conformance verdicts."""
    def key(args, cfg, traced, positions):
        return (tuple(sorted(vars(args).items())), json.dumps(asdict(cfg), sort_keys=True),
                tuple(traced.stacks.items()), tuple(positions.items()))

    return tmp_path_factory.mktemp("coord-conformance"), _sample_cache(key)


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
    code, result = _run_coord(tmp_path, "128,256", 1, gate=True, LOOKS={"llama": (3, 3)},
                              criteria=_without_engine_delta, engine_conformance=lambda cfg, **options: _CHECKS)
    assert result["criteria"] and all(row["passed"] for row in result["criteria"])
    assert result["verdict"] == "FAIL" and code == 1
    assert "engine delta blocks.stream: missing" in result["looks"][0]["reasons"]


_CRITERIA = coord.criteria    # `_all_pass` replaces coord.criteria


def _all_pass(arm, derivation, widths, rms, steps):
    return [{**row, "undetermined": None, "reported": False, **_ON_THE_EXPONENT, "low_side": []}
            for row in _CRITERIA(arm, derivation, widths, rms, steps)]


def _without_engine_delta(arm, derivation, widths, rms, steps):
    """`_all_pass` less the engine's change rows, which a look then misses."""
    return [row for row in _all_pass(arm, derivation, widths, rms, steps)
            if (arm, row["quantity"]) != ("engine", "delta")]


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


def test_a_gate_passing_on_an_arms_premise_says_so(tmp_path, capsys):
    """Every row passes, but the engine arm's reach read hops sampled (`crossover.CYCLE_PERSISTS`, planted on its
    reading): the look's and the gate's PASS lines and the JSON (`coord.arm_stated`, what `collect` reports) carry
    that premise; the verdict is unchanged."""
    reading = coord.reading

    def sampled(cfg):
        traced, derivation = reading(cfg)
        reach = coord.compared(derivation).memo.reach
        reach["width"] = reach["width"]._replace(stated=(*reach["width"].stated, crossover.CYCLE_PERSISTS))
        return traced, derivation
    code, result = _gate(tmp_path, reading=sampled)
    premise = f"; engine stated: {crossover.CYCLE_PERSISTS.name}"
    out = capsys.readouterr().out.splitlines()
    assert "look 0: PASS" + premise in out
    assert any(line.startswith("gate: PASS at look 0, seeds 1..2") and line.endswith(premise) for line in out), out
    assert result["verdict"] == "PASS" and code == 0 and result["arms_stated"] == {
        "engine": [crossover.CYCLE_PERSISTS.name]}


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
    level, within its binomial band, whether it is two-sided or one-sided (crossovers lowering or raising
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
            assert abs(failed / draws - level) <= bands.proportion(draws, level, tests=3), direction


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
    assert ("git cannot tell" in err if after is None
            else f"'{key}': '{before}'" in err and f"'{key}': '{after}'" in err)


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
    # The header is fsynced before replacement.
    assert coord.load_checkpoint(path, run, None) == ({}, {}) and written == [tmp]
    sample = json.dumps(["sp", 128, 1, [["forward", "x", 0.5]]])
    path.write_text(json.dumps(run) + "\n" + sample + "\n" + sample[:9])
    written.clear()
    assert (coord.load_checkpoint(path, run, None) == ({("sp", 128, 1): {("forward", "x"): 0.5}}, {})
            and written == [tmp])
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
    assert "'schedule': [2]" in err and "'schedule': [3]" in err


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
    assert "'schedule': [2, 3]" in err and "'schedule': [2, 3, 4]" in err


def test_coord_never_looks_again_at_an_existing_output(tmp_path):
    """A published output is final: asked again, its run measures nothing, keeps it and returns its exit code (1: a
    check without module_conformance, `coord._exit_code`)."""
    gate = ["128,256", 1, ["--gate", "--skip-conformance"]]
    first, out = _invoke_coord(tmp_path, *gate, LOOKS={"llama": (2, 2)}, **_ALL_PASS)
    published = out.read_text()
    code, _ = _invoke_coord(tmp_path, *gate, LOOKS={"llama": (2, 2)}, ARMS=("engine",), measure=_unreachable,
                            predicted=_unreachable)
    assert code == first == 1 and out.read_text() == published


def test_coord_refuses_its_selectors_output_for_the_gate(tmp_path, capsys):
    """A selector's output, its last look a FAIL, reused as the gate's ``--out``: refused as another run's and kept
    (721ee7a: the gate exited 0, the selector's exit code)."""
    run = dict(ARMS=("engine",), criteria=_without_engine_delta)
    selected, out = _invoke_coord(tmp_path, "128,256", 1, ["--selector", "--skip-conformance"], **run)
    published = out.read_text()
    assert selected == 0 and json.loads(published)["looks"][-1]["verdict"] == "FAIL"
    with pytest.raises(SystemExit) as exit_info:
        _invoke_coord(tmp_path, "128,256", 1, ["--gate", "--skip-conformance"], LOOKS={"llama": (2, 2)},
                      measure=_unreachable, **run)
    assert exit_info.value.code == 2 and out.read_text() == published
    assert "'kind': 'selector'}, not this run's {'first_seed': 1, " in capsys.readouterr().err
