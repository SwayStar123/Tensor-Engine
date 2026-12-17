import numpy as np
import pytest
import torch
from experiments.release import arms, coord
from experiments.release.arms import predicted
from tensor_engine.frontend import Traced
from tensor_engine.graph import Graph
from tests.release_coord import _CHECKS, _coord_args, _invoke_coord, _run_coord, _seeds


PAIR = {"llama": (128, 256)}    # coord's registered widths patched to a CPU-sized pair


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
