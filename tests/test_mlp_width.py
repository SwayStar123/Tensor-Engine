"""Width rules for MLPs: the engine must reproduce muP from first principles."""
import pytest

from tensor_engine import ADAM, CROSS_ENTROPY, MUON, SGD, Graph, Mono, UnitInit, derive, derive_for, parameterize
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


def test_complete_d_p_epsilon():
    compare("COMPLETE_D_P_EPS", ref.COMPLETE_D_P_EPS)


def test_autop_quick_start():
    """AutoP's README MLP under Adam (W0 on a fixed input, W1 hidden, w the readout): init, lr and eps per layer."""
    compare("AUTOP_MLP_ADAM", ref.AUTOP_MLP_ADAM)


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


def vocabulary_mlp(vocab_grows, logit_scale=None):
    """Token lookup, one ReLU layer, a readout over the same vocabulary (`docs/papers/embedding_lr.md`), its logits
    optionally times a fixed ``logit_scale``."""
    g = Graph()
    vocab = g.dim("vocab", width=1) if vocab_grows else g.dim("vocab")
    n = g.dim("hidden", width=1)
    x = g.linear(g.input("tokens", vocab), n, "embed")
    h = g.act(g.linear(x, n, "hidden"), "relu", name="h")
    logits = g.linear(h, vocab, "output")
    g.loss(logits if logit_scale is None else g.scale(logits, logit_scale, "logit_scale"), CROSS_ENTROPY)
    return g


def test_large_vocabulary_embedding_lr():
    """At vocabulary ~ width: the engine's lr over init std, embedding over output, is Hayou and Liu's; its embedding
    cells are not their parametrization's."""
    rules = parameterize(derive_for(vocabulary_mlp(True), ADAM), ADAM)
    cells = {(name, quantity): getattr(rules[name], field) for name in ("embed", "hidden", "output")
             for quantity, field in (("init_std", "init_std"), ("adam_lr", "lr"))}
    cells[("embed_over_output", "relative_adam_lr")] = (
        rules["embed"].lr - rules["embed"].init_std - (rules["output"].lr - rules["output"].init_std))
    assert cells.keys() == ref.EMBEDDING_LVP.keys()
    for key, claimed in ref.EMBEDDING_LVP.items():
        assert cells[key] == ref.DISAGREEMENT_ENGINE_VALUES.get(("EMBEDDING_LVP", *key), claimed), key
        assert (cells[key] != claimed) is (("EMBEDDING_LVP", *key) in ref.KNOWN_DISAGREEMENTS), (key, cells[key])
    # at a fixed vocabulary the same graph is muP (TP5 Table 3)
    fixed = parameterize(derive_for(vocabulary_mlp(False), ADAM), ADAM)
    for name, role in (("embed", "input"), ("hidden", "hidden"), ("output", "output")):
        assert fixed[name].init_std == ref.TP5_TABLE3[(role, "init_std")], name
        assert fixed[name].lr == ref.TP5_TABLE3[(role, "adam_lr")], name


def test_lvp_is_the_engine_rule_at_a_stated_logit_scale():
    """Hayou and Liu's choice stated as a fixed d^-1/2 logit scale: the engine's rules, with the scale folded into
    the embedding by hand, are every LVP cell. By ReLU's positive homogeneity c U relu(W E e) = U relu(W (c E) e), so
    the embedding's init std gains c and its Adam lr c (Adam's step, eps aside, does not read the gradient's size)."""
    c = Mono.of(width="-1/2")
    rules = parameterize(derive_for(vocabulary_mlp(True, logit_scale=c), ADAM), ADAM)
    cells = {(name, quantity): getattr(rules[name], field) + (c if name == "embed" else Mono())
             for name in ("embed", "hidden", "output") for quantity, field in (("init_std", "init_std"),
                                                                                ("adam_lr", "lr"))}
    cells[("embed_over_output", "relative_adam_lr")] = (
        cells[("embed", "adam_lr")] - cells[("embed", "init_std")]
        - (cells[("output", "adam_lr")] - cells[("output", "init_std")]))
    assert cells == ref.EMBEDDING_LVP
