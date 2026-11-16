import json
import re
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments import damping_regime
from experiments._context import default_dtype
from tensor_engine import torch_ops
from tensor_engine.exponents import ONE, Mono
from tests.frontier_replicas_shared import CAPPED_ISSUE, pinned_uses


RS = np.array([1.0, 2.0, 4.0])


def _runs(**series):
    return {r: [{key: [coefficient * r ** exponent for coefficient, exponent in values]
                 for key, values in series.items()}]
            for r in RS}


@pytest.mark.parametrize(
    "prediction,case_name,case,configurations",
    [
        ("P1.3", "attention", SimpleNamespace(params=("W_q",)), {
            ("adam", 0.02, 1.0): _runs(**{"dg:W_q": [(0, 0), (1, -1)]}),
            ("adam", 0.1, 1.0): _runs(**{"dg:W_q": [(0, 0), (5, -1)]}),
        }),
        ("P1.5", "attention", SimpleNamespace(params=("W_q",)), {
            ("adam", 0.02, 1.0): _runs(),
            ("adam", 0.02, 1e-6): _runs(**{
                "u:W_q": [(1, -1)], "change:scores": [(1, 0)],
            }),
        }),
        ("P1.6", "attention", SimpleNamespace(params=("W_q",)), {
            ("adam", 0.02, 1.0): _runs(),
            ("muon", 0.02, 1.0): _runs(**{
                "change:scores": [(1, 0)], "u:W_q": [(1, 0)],
            }),
            ("muon", 0.02, 1e4): _runs(**{"u:W_q": [(1, -0.5)]}),
        }),
        ("P2.3", "qk_norm", SimpleNamespace(params=("k_norm",)), {
            ("adam", 0.02, 1.0): _runs(),
            ("adam", 0.02, 1e-6): _runs(**{"u:k_norm": [(1, 0)]}),
        }),
        ("P3.3", "deepseek_v4", SimpleNamespace(params=("gate.base_pre",)), {
            ("adam", 0.02, 1.0): _runs(**{"dg:gate.base_pre": [(1, 0), (1, 0), (1, -1.5)]}),
            ("adam", 0.1, 1.0): _runs(**{"dg:gate.base_pre": [(1, 0), (1, 0), (1, -0.5)]}),
        }),
    ],
)
def test_registered_comparison_executes_paired_configurations(
        monkeypatch, prediction, case_name, case, configurations):
    monkeypatch.setattr(damping_regime, "REGISTERED", {
        prediction: damping_regime.REGISTERED[prediction],
    })

    assert damping_regime.registered_checks(case_name, case, configurations, RS, 3)[0][1] == damping_regime.PASS


def test_registered_cli_rejects_noncanonical_configuration(monkeypatch):
    assert damping_regime.main(["--case", "attention", "--lr", "0.1"]) == 2


def test_main_restores_process_global_torch_state():
    dtype = torch.get_default_dtype()
    encodings = dict(torch_ops.ENCODINGS)

    assert damping_regime.main(["--case", "attention", "--lr", "0.1"]) == 2

    assert torch.get_default_dtype() == dtype
    assert torch_ops.ENCODINGS == encodings


def test_one_hot_encoding_follows_computation_dtype():
    with default_dtype(torch.float64):
        encoded = torch_ops.ENCODINGS["one_hot"].build(torch.tensor([[0, 1]]), 2)

    assert encoded.dtype == torch.float64


def test_registered_cli_runs_real_configurations_and_fails_false_supported_criterion(
        monkeypatch, tmp_path):
    criterion = dict(damping_regime.REGISTERED["P1.5"], targets=(100.0, 100.0))
    monkeypatch.setattr(damping_regime, "REGISTERED", {"P1.5": criterion})
    monkeypatch.chdir(tmp_path)

    status = damping_regime.main([
        "--case", "attention",
        "--ratios", "1", "2", "4",
        "--seeds", "1",
        "--steps", "1",
    ])

    assert status == 1
    assert list((tmp_path / "results").glob("damping_regime_attention_*.json"))


@pytest.mark.slow
@pytest.mark.parametrize(
    "prediction,case_name,steps,expected_outcome",
    [
        ("P1.5", "attention", 1, "PASS"),
        ("P1.6", "attention", 1, "FAIL"),
        ("P2.1", "qk_norm", 1, None),         # None: evaluated, either way (not re-measured at registered sizes)
        ("P2.2", "qk_norm", 1, "NOT_EVALUATED"),
        ("P2.4", "qk_norm_untied", 1, None),
    ],
)
def test_registered_cli_exercises_real_case_and_optimizer_wiring(
        monkeypatch, tmp_path, capsys, prediction, case_name, steps, expected_outcome):
    monkeypatch.setattr(damping_regime, "REGISTERED", {
        prediction: damping_regime.REGISTERED[prediction],
    })
    case_factory = damping_regime.CASES[case_name]

    def cheap_case():
        case = case_factory()
        positions = 4 if case_name == "deepseek_v4" else 2
        case.data = (case.data[0], 1, min(case.data[2], positions))
        return case

    monkeypatch.setitem(damping_regime.CASES, case_name, cheap_case)
    monkeypatch.chdir(tmp_path)
    ratios = ("0.5", "1", "2") if case_name == "deepseek_v4" else ("1", "2", "4")

    status = damping_regime.main([
        "--case", case_name,
        "--ratios", *ratios,
        "--seeds", "1",
        "--steps", str(steps),
    ])

    output = capsys.readouterr().out
    result = next((tmp_path / "results").glob(f"damping_regime_{case_name}_*.json"))
    (outcome,) = re.findall(rf"  (PASS|FAIL|NOT_EVALUATED) {re.escape(prediction)}:", output)
    assert outcome == expected_outcome if expected_outcome else outcome in ("PASS", "FAIL")
    assert status == (0 if outcome == "PASS" else 1)
    if outcome != "NOT_EVALUATED":
        assert "needs step" not in output
    assert set(json.loads(result.read_text())["registered"]) == {prediction}


@pytest.mark.slow
def test_registered_deepseek_case_derives_sinkhorn_eps_at_inverse_composed_depth(monkeypatch, tmp_path):
    """The registered P3.2 case derives through the executed eps-final Sinkhorn (each eps scaled as the inverse
    composed depth), its capped built shares pinned; the damping report and the registered check follow, P3.2 its
    expected failure."""
    monkeypatch.setattr(damping_regime, "REGISTERED", {"P3.2": damping_regime.REGISTERED["P3.2"]})
    derived = []
    real = damping_regime.derive_for

    def spy(graph, opt):
        derivation = real(graph, opt)
        derived.append(derivation)
        return derivation

    monkeypatch.setattr(damping_regime, "derive_for", spy)
    monkeypatch.chdir(tmp_path)
    assert damping_regime.main([
        "--case", "deepseek_v4", "--ratios", "0.5", "1", "2", "--seeds", "1", "--steps", "3",
    ]) == 0

    (derivation,) = derived
    # its issues: the uses whose built-share evaluation outgrew the scale cap, pinned at the operator-norm bound, and the
    # grown maps whose update's operator norm outgrows its tested gain
    capped = [i for i in derivation.unresolved if CAPPED_ISSUE.fullmatch(str(i))]
    grown = [i for i in derivation.unresolved if i not in capped]
    # the grown issues are exactly the refuted grown maps (`solve._grown_operator_issues`)
    refuted = {name for name, reading in derivation.grown_operators.items() if reading is None}
    assert sorted(str(i).split(": its ", 1)[0] for i in grown) == sorted(refuted), grown
    pinned = pinned_uses(capped)
    shares = derivation.assumptions.propagation
    assert pinned and len(pinned) == len(capped) and all(shares.share(use) == ONE for use in pinned)
    sinkhorns = [op for op in derivation.graph.ops if op.kind == "sinkhorn"]
    assert sinkhorns and all(op.attrs["eps"] > 0 for op in sinkhorns)
    inverse_depth = Mono.of(depth=Fraction(-1))
    assert [derivation.numeric_scales[(op.output.name, "eps")][0] for op in sinkhorns] == [inverse_depth] * len(sinkhorns)


def test_registered_outcome_marks_failures_and_unexpected_passes_for_nonzero_exit():
    assert not damping_regime._has_unexpected([
        ("supported", damping_regime.PASS, False, ""),
        ("unsupported", damping_regime.FAIL, True, ""),
    ])
    assert damping_regime._has_unexpected([("supported", damping_regime.FAIL, False, "")])
    assert damping_regime._has_unexpected([("unsupported", damping_regime.PASS, True, "")])
    assert damping_regime._has_unexpected([
        ("unsupported", damping_regime.NOT_EVALUATED, True, ""),
    ])


def test_expected_failure_with_too_few_steps_is_not_evaluated(monkeypatch):
    monkeypatch.setattr(damping_regime, "REGISTERED", {
        "P2.2": damping_regime.REGISTERED["P2.2"],
    })
    runs = _runs(**{"dg:k_norm": [(1, 0)]})
    checks = damping_regime.registered_checks(
        "qk_norm", SimpleNamespace(params=("k_norm",)),
        {("adam", 0.02, 1.0): runs}, RS, 1,
    )

    assert checks == [("P2.2", damping_regime.NOT_EVALUATED, True, "needs steps through 10")]
    assert damping_regime._has_unexpected(checks)
