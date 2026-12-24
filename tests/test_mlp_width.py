"""Width rules for MLPs: the engine must reproduce muP from first principles."""
import pytest

from tensor_engine import ADAM, MUON, SGD, Mono, UnitInit, derive, derive_for, parameterize
from tensor_engine.solve import evaluate
from tensor_engine.rules import ParamScales

from . import references as ref
from tensor_engine.model_zoo.models import mlp

# Paper role labels; parameter_roles cannot supply them (W_out is "position:hidden" in a stream-free mlp).
ROLE_OF = {"W_in": "input", "W_h1": "hidden", "W_out": "output", "b_in": "bias", "b_h1": "bias"}


def engine_values():
    d = derive(mlp(depth=2, zero_bias=False))      # TP5 lists the maximal (unit) bias init
    tables = {
        "adam": parameterize(d, ADAM),
        "sgd": parameterize(d, SGD),
        "muon": parameterize(derive_for(mlp(depth=2, zero_bias=False), MUON), MUON),
        "unit": parameterize(d, ADAM, UnitInit()),
    }
    values = {}
    for param in ROLE_OF:
        values[(param, "init_std")] = tables["adam"][param].init_std
        values[(param, "adam_lr")] = tables["adam"][param].lr
        values[(param, "adam_eps")] = tables["adam"][param].eps
        values[(param, "sgd_lr")] = tables["sgd"][param].lr
        values[(param, "muon_lr")] = tables["muon"][param].lr
        for quantity, optimizer in (("adamw_wd", "adam"), ("sgd_wd", "sgd")):
            decay = tables[optimizer][param].weight_decay
            values[(param, quantity)] = "independent" if decay.get("width") == 0 else decay
        values[(param, "multiplier")] = tables["unit"][param].multiplier
        values[(param, "unit_adam_lr")] = tables["unit"][param].lr
    return values, tables


def compare(name, claims):
    values, _ = engine_values()
    for (role, quantity), claimed in claims.items():
        key = (name, role, quantity)
        for param in (p for p, r in ROLE_OF.items() if r == role):
            if key in ref.KNOWN_DISAGREEMENTS:
                assert values[(param, quantity)] != claimed, f"{key} now agrees for {param}; remove it from KNOWN_DISAGREEMENTS"
            else:
                assert values[(param, quantity)] == claimed, f"{name} {param} {quantity}: engine {values[(param, quantity)]}, paper {claimed}"


def test_derivation_is_clean():
    d = derive(mlp(depth=3))
    assert d.issues == []
    assert d.lazy() == {}                            # every layer's features move by O(1)
    assert set(d.vanishing()) == {"W_out"}           # only the logits vanish at init (n^-1/2)


def test_tp5_table3():
    compare("TP5_TABLE3", ref.TP5_TABLE3)


def test_tp5_adam_epsilon():
    compare("TP5_ADAM_EPS", ref.TP5_ADAM_EPS)


def test_tp5_weight_decay():
    compare("TP5_WEIGHT_DECAY", ref.TP5_WEIGHT_DECAY)


def test_complete_d_p_epsilon():
    compare("COMPLETE_D_P_EPS", ref.COMPLETE_D_P_EPS)


def test_u_mup_gauge():
    compare("U_MUP", ref.U_MUP)


def test_muon_spectral():
    compare("MUON_SPECTRAL", ref.MUON_SPECTRAL)


def test_moonlight_muon():
    compare("MOONLIGHT_MUON", ref.MOONLIGHT_MUON)


def test_jordan_muon():
    compare("JORDAN_MUON", ref.JORDAN_MUON)


def test_spectral_parametrization():
    compare("SPECTRAL_PZN", ref.SPECTRAL_PZN)


def test_modula_linear():
    compare("MODULA_LINEAR", ref.MODULA_LINEAR)


def test_rules_independent_of_depth_count():
    a = parameterize(derive(mlp(depth=2)), ADAM)
    b = parameterize(derive(mlp(depth=5)), ADAM)
    for name in ("W_in", "W_h1", "W_out"):
        assert (a[name].init_std, a[name].lr) == (b[name].init_std, b[name].lr)


@pytest.mark.parametrize("act", ["relu", "tanh", "gelu", "identity"])
def test_activation_does_not_change_width_rules(act):
    assert parameterize(derive(mlp(act=act)), ADAM)["W_h1"].lr == Mono.of(width=-1)


def test_audit_flags_standard_parameterization():
    """SP with Adam (init 1/sqrt(fan_in), constant LR) must be flagged as unstable."""
    g = mlp(depth=2, biases=False)
    sp = {name: ParamScales(sigma=-p.fan_in / 2, mu=Mono()) for name, p in g.params.items()}
    d = evaluate(g, sp)
    assert any("changes by O(1)" in issue for issue in d.issues)


def test_audit_detects_ntk_laziness():
    """NTK-style SGD scaling (update entries 1/n in hidden layers... everywhere) leaves features frozen."""
    g = mlp(depth=2, biases=False)
    ntk = {name: ParamScales(sigma=-p.fan_in / 2, mu=Mono.of(width=-1) - p.fan_in / 2)
           for name, p in g.params.items()}
    d = evaluate(g, ntk)
    assert d.issues == []
    assert "h1" in d.lazy()
