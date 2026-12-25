"""Width rules for MLPs: the engine must reproduce muP from first principles."""
import pytest

from tensor_engine import ADAM, MUON, SGD, Mono, UnitInit, derive, derive_for, parameterize
from tensor_engine.exponents import mono_max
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
        values[(param, "adam_weight_decay")] = tables["adam"][param].weight_decay
        values[(param, "sgd_lr")] = tables["sgd"][param].lr
        values[(param, "muon_lr")] = tables["muon"][param].lr
        # the lr written in front of Moonlight's RMS-matching factor 0.2 sqrt(max(fan_out, fan_in))
        fans = d.graph.params[param]
        values[(param, "kimi_lr")] = tables["muon"][param].lr - mono_max((fans.fan_out, fans.fan_in)) / 2
        values[(param, "multiplier")] = tables["unit"][param].multiplier
        values[(param, "unit_adam_lr")] = tables["unit"][param].lr
    return values, tables


def compare(name, claims, values=None):
    values = values or engine_values()[0]
    for (role, quantity), claimed in claims.items():
        key = (name, role, quantity)
        if key in ref.NOT_ENGINE_COEFFICIENTS:
            continue
        params = [p for p, r in ROLE_OF.items() if r == role]
        assert params, key
        for param in params:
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


@pytest.mark.parametrize("name", ["MUON_MUP", "TRANSFER_MECHANISMS"])
def test_muon_under_mup(name):
    compare(name, ref.PAPER_CLAIM_RECORDS[name])


def test_operator_norm_width_scaling():
    compare("OPNORM_WIDTH", ref.OPNORM_WIDTH)


@pytest.mark.parametrize("name", ["MUON_COMPLETEP_SPECTRAL", "MUON_COMPLETEP_MUON_PAPER"])
def test_lr_rules_on_rms_matched_muon(name):
    compare(name, ref.PAPER_CLAIM_RECORDS[name])


@pytest.mark.parametrize("name", ["TRANSFER_EMBEDDING_MUP", "DEPTH_MUP_LR"])
def test_mup_tables_without_multipliers(name):
    compare(name, ref.PAPER_CLAIM_RECORDS[name])


def test_fast_transfer_mup_mlp():
    """GD's muP MLP in the paper's gauge: unit stored init and lr eta n on every layer."""
    d = derive(mlp(depth=2, zero_bias=False))
    gauge = ref.ClaimGauge({param: ref.FAST_TRANSFER[(role, "multiplier")] for param, role in ROLE_OF.items()
                            if (role, "multiplier") in ref.FAST_TRANSFER})
    rules = parameterize(d, SGD, gauge)
    compare("FAST_TRANSFER", ref.FAST_TRANSFER, {
        (param, quantity): getattr(rules[param], field)
        for param in ROLE_OF for quantity, field in (("init_std", "init_std"), ("sgd_lr", "lr"))})


def test_moe_step_width_table():
    """The output cells at the stored init the table states (its multiplier row is omitted): the engine's output
    multiplier there is the 1 / fan_in of mu-Transfer, and the lr cell is compared in that gauge."""
    values, _ = engine_values()
    d = derive(mlp(depth=2, zero_bias=False))
    multiplier = d.params["W_out"].sigma - ref.MOE_STEP[("output", "init_std")]
    assert multiplier == -d.graph.params["W_out"].fan_in
    values[("W_out", "adam_lr")] = parameterize(d, ADAM, ref.ClaimGauge({"W_out": multiplier}))["W_out"].lr
    compare("MOE_STEP", ref.MOE_STEP, values)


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
