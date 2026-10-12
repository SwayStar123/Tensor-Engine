from types import SimpleNamespace

import numpy as np
import pytest

from experiments import damping_regime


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

    assert damping_regime.registered_checks(case_name, case, configurations, RS, 3)[0][1]


def test_registered_cli_rejects_noncanonical_configuration(monkeypatch):
    assert damping_regime.main(["--case", "attention", "--lr", "0.1"]) == 2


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


def test_registered_outcome_marks_failures_and_unexpected_passes_for_nonzero_exit():
    assert not damping_regime._has_unexpected([
        ("supported", True, False, ""),
        ("unsupported", False, True, ""),
    ])
    assert damping_regime._has_unexpected([("supported", False, False, "")])
    assert damping_regime._has_unexpected([("unsupported", True, True, "")])
