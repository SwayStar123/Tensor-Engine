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
from tensor_engine.exponents import Mono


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


def test_registered_cli_rejects_noncanonical_configuration():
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


@pytest.mark.parametrize(
    "case_name,checks",
    [
        pytest.param("attention", [("P1.5", "PASS", {}), ("P1.5", "FAIL", {"targets": (100.0, 100.0)})], id="P1.5"),
        pytest.param("attention", [("P1.6", "FAIL", {})], marks=pytest.mark.slow, id="P1.6"),
        pytest.param("qk_norm", [("P2.1", None, {}), ("P2.2", "NOT_EVALUATED", {})],
                     marks=pytest.mark.slow, id="P2.1-P2.2"),
        pytest.param("qk_norm_untied", [("P2.4", None, {})], marks=pytest.mark.slow, id="P2.4"),
    ],
)
def test_registered_cli_exercises_real_case_and_optimizer_wiring(monkeypatch, tmp_path, capsys, case_name, checks):
    registered = damping_regime.REGISTERED
    case_factory = damping_regime.CASES[case_name]

    def cheap_case():
        case = case_factory()
        case.data = (case.data[0], 1, min(case.data[2], 2))
        return case

    measurements = {}
    measure = damping_regime._configuration_runs

    def measure_once(case, d, rules, rs, seeds, seed0, steps, opt_name, lr, eps):
        key = (case.data, tuple(rs), seeds, seed0, steps, opt_name, lr, eps)
        if key not in measurements:
            measurements[key] = measure(case, d, rules, rs, seeds, seed0, steps, opt_name, lr, eps)
        return measurements[key]

    monkeypatch.setitem(damping_regime.CASES, case_name, cheap_case)
    monkeypatch.setattr(damping_regime, "_configuration_runs", measure_once)
    monkeypatch.chdir(tmp_path)
    result = tmp_path / "results" / f"damping_regime_{case_name}_adam_lr0.02_eps1_k1_s0.json"
    for prediction, expected_outcome, overrides in checks:
        criteria = {prediction: {**registered[prediction], **overrides}}
        monkeypatch.setattr(damping_regime, "REGISTERED", criteria)
        status = damping_regime.main([
            "--case", case_name, "--ratios", "1", "2", "4", "--seeds", "1", "--steps", "1",
        ])

        output = capsys.readouterr().out
        ((outcome, detail),) = re.findall(rf"^  (PASS|FAIL|NOT_EVALUATED) {re.escape(prediction)}: (.*)$",
                                          output, re.MULTILINE)
        if expected_outcome is None:
            assert outcome in ("PASS", "FAIL")
        else:
            assert outcome == expected_outcome
        assert status == (0 if outcome == "PASS" else 1)
        if outcome == "NOT_EVALUATED":
            assert detail == "needs steps through 10"
        else:
            assert "needs step" not in output
        assert json.loads(result.read_text())["registered"] == json.loads(json.dumps(criteria))


@pytest.mark.slow
def test_registered_deepseek_case_derives_sinkhorn_eps_at_inverse_composed_depth(monkeypatch, tmp_path, capsys):
    """The full V4 damping run uses inverse-depth Sinkhorn epsilon, pins no built shares, and reports a finite P3.2 failure."""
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
    (ratios,) = re.findall(r"^  EXPECTED-FAIL P3\.2: ratios ([^;]+);", capsys.readouterr().out, re.MULTILINE)
    assert np.isfinite([float(value) for value in ratios.split(", ")]).all()
    result = tmp_path / "results" / "damping_regime_deepseek_v4_adam_lr0.02_eps1_k3_s0.json"
    assert set(json.loads(result.read_text())["registered"]) == {"P3.2"}

    (derivation,) = derived
    # its issues: the grown maps whose update's operator norm outgrows its tested gain (`solve._grown_operator_issues`)
    refuted = {name for name, reading in derivation.grown_operators.items() if reading is None}
    assert sorted(str(i).split(": its ", 1)[0] for i in derivation.unresolved) == sorted(refuted), derivation.unresolved
    # nothing pinned: the over-cap built sweeps fit with coarsened ratios (`provenance._coarsened`, `RATIO_READ`)
    assert derivation.capped_shares == {} and derivation.under_read == {}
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
