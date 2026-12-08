from datetime import timedelta
from fractions import Fraction
import json
import math
from pathlib import Path
import numpy as np
import pytest
import torch
from experiments.models.deepseek import DeepSeekV41, Dims, MoE, STREAMS
from experiments.release import arms, check_env, collect, coord, sweep
from experiments.release.arms import predicted
from experiments.release.config import RunConfig
from tensor_engine.frontend import Traced
from tensor_engine.graph import Graph
from tests.release_coord import _CHECKS, _coord_args, _invoke_coord, _run_coord, _seeds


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


def _unreachable(*args):
    raise AssertionError("measured after a refusal")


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
