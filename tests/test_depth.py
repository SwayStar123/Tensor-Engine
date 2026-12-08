"""Depth rules: residual streams repeated over L blocks (CompleteP / Complete(d)P)."""
from fractions import Fraction

import pytest

from tensor_engine import ADAM, Graph, Mono, derive, derive_for, parameterize, rules
from tensor_engine.assumptions import FORWARD_WRITE_ORTHOGONALITY

from tensor_engine.model_zoo.models import deep_transformer
from tests import references as ref
from .patching import patch_depth_coherence

BIASES = ("b_q", "b_k", "b_v", "b_o", "b_up", "b_down")


def scalar_gain_stack(*, recurrent=True):
    graph = Graph()
    width = graph.dim("hidden", width=1)
    features = graph.dim("features")
    depth = Mono.of(depth=1)
    x = graph.linear(graph.input("x", features, encoding="dense"), width, "input")
    stream = graph.stream(x, "stream", depth)
    branch = graph.linear(stream if recurrent else x, width, "branch")
    gain = graph.gain(branch, "gain", ())
    graph.loss(graph.linear(graph.residual(stream, gain, "res", scale=-depth / 2), features, "readout"))
    graph.freeze("input", "branch", "readout")
    return graph


def test_scalar_branch_gain_lr_follows_the_init_write_depth_sum():
    # A fixed input removes the grown gain's action on the recurrent stream change.
    d = derive_for(scalar_gain_stack(recurrent=False), ADAM, init_independent_of=("depth",))
    assert FORWARD_WRITE_ORTHOGONALITY in d.stated
    op = d.graph.tensors["res"].producer
    depth_gain = rules.aligned_gain(op.attrs["depth"], rules.Coherence.INDEPENDENT)
    expected = -op.factor - d.forward["branch"] - depth_gain
    assert parameterize(d, ADAM)["gain"].lr.get("depth") == expected.get("depth")


def regression_pins(alpha):
    """Cells no paper states, fixed by theory: biases start at zero; QK norms are hidden norms (init 1, lr L^(alpha-1):
    Complete(d)P has an eps row for them but no lr row)."""
    pins = {(name, "init_std"): None for name in BIASES}
    for name in ("q_norm", "k_norm"):
        pins[(name, "init_std")] = Mono()
        pins[(name, "lr")] = Mono.of(depth=alpha - 1)
    return pins


def check(d, alpha, completep, vector_eps):
    """Adam's rules against CompleteP's cells (an unembedding in the claim's multiplier gauge) and Complete(d)P's vector
    eps cells (a recorded disagreement at its pinned engine value); every other cell is a regression pin."""
    rules = parameterize(d, ADAM)
    claims = {**completep, **getattr(ref, vector_eps)}
    pins = regression_pins(alpha)
    for name, rule in rules.items():
        for quantity in ref.GAUGE_SIGN:
            key = (name, quantity)
            if key in claims and (name, "multiplier") in claims:
                got, expected = ref.in_claim_gauge(rule, claims, name, quantity), claims[key]
            else:
                got = getattr(rule, quantity)
                expected = ref.DISAGREEMENT_ENGINE_VALUES.get((vector_eps, *key), claims.get(key, pins.get(key)))
            assert got == expected, f"{name}/{quantity}: engine {got}, expected {expected}"


@pytest.mark.parametrize(("alpha", "reference_name"), [
    (Fraction(1, 2), "COMPLETE_D_P_REST_WD_ALPHA_HALF"), (Fraction(1), "COMPLETE_D_P_REST_WD_ALPHA_ONE")])
def test_hidden_norm_weight_decay_against_complete_d_p_rest_row(alpha, reference_name):
    """The engine's decay keeps lr*weight_decay constant, the table's 'Rest' row has no depth factor."""
    d = derive(deep_transformer(branch_scale=Mono.of(depth=-alpha), biases=True), init_independent_of=("depth",))
    rule = parameterize(d, ADAM)["ln_attn"]
    claimed = getattr(ref, reference_name)[("ln_attn", "weight_decay")]
    assert rule.weight_decay == -rule.lr
    if (reference_name, "ln_attn", "weight_decay") in ref.KNOWN_DISAGREEMENTS:
        assert rule.weight_decay != claimed
    else:
        assert rule.weight_decay == claimed


def test_free_branch_scale_derives_complete_p():
    """No alpha given: maximality (every block keeps learning) selects alpha = 1."""
    d = derive(deep_transformer(biases=True), init_independent_of=("depth",))
    assert d.unresolved == [] and d.lazy() == {}
    assert d.factors["res_attn"] == d.factors["res_mlp"] == ref.COMPLETEP_BRANCH_SCALE[Fraction(1)]
    check(d, Fraction(1), ref.COMPLETEP_ALPHA_ONE, "COMPLETE_D_P_VECTOR_EPS_ALPHA_ONE")


def test_imposed_alpha_half_gives_depth_mup_and_lazy_blocks():
    """alpha = 1/2 is stable and matches Complete(d)P's alpha=1/2 rules, but every block is lazy (CompleteP D3)."""
    d = derive(deep_transformer(branch_scale=Mono.of(depth="-1/2"), biases=True), init_independent_of=("depth",))
    assert d.unresolved == []
    check(d, Fraction(1, 2), ref.COMPLETEP_ALPHA_HALF, "COMPLETE_D_P_VECTOR_EPS_ALPHA_HALF")
    lazy = d.lazy()
    assert set(lazy) >= {"W_q", "W_up", "act", "W_down", "attn"}
    assert all(v == Mono.of(depth="-1/2") for v in lazy.values())


def test_alpha_half_imposed_scale_determines_effective_branch_scale():
    """An imposed branch exponent cannot be cancelled by shrinking the branch's last weight."""
    d = derive(deep_transformer(branch_scale=Mono.of(depth="-1/2"), biases=True))
    rules = parameterize(d, ADAM)
    assert rules["W_o"].init_std == Mono.of(width="-1/2")
    assert rules["W_q"].init_std == Mono.of(width="-1/2")
    assert rules["W_o"].lr == Mono.of(width="-1", depth="-1/2")


def test_alpha_below_half_is_unstable():
    """Branch scale L^-1/4: the L random branches blow up the stream at init (D1: alpha >= 1/2)."""
    from tensor_engine import DerivationError
    with pytest.raises(DerivationError):
        derive(deep_transformer(branch_scale=Mono.of(depth="-1/4")), init_independent_of=("depth",))


def test_width_rules_unchanged_by_depth():
    from tensor_engine.model_zoo.models import transformer
    wide = parameterize(derive(transformer(scale_heads=True, qk_norm=True)), ADAM)
    deep = parameterize(derive(deep_transformer(), init_independent_of=("depth",)), ADAM)
    for name in ["W_q", "W_up", "unembed", "embed"]:
        ref = wide[name + "0"] if name not in ("unembed", "embed") else wide[name]
        assert deep[name].init_std == ref.init_std
        assert Mono.from_dict({"width": deep[name].lr.get("width")}) == ref.lr


def test_incoherent_local_changes_limit_depth_correction_to_stream_writers(monkeypatch):
    """Counterfactual change to the stated depth-coherence policy: if update-driven changes rotated by a block's random
    weights added incoherently over depth, alpha = 1/2 would need the L^-1/2 LR factor only on stream writers."""
    patch_depth_coherence(monkeypatch, local="independent")
    d = derive(deep_transformer(branch_scale=Mono.of(depth="-1/2"), biases=True), init_independent_of=("depth",))
    rules = parameterize(d, ADAM)
    assert d.unresolved == [] and d.lazy() == {}
    for name in ("W_o", "W_down", "b_o", "b_down"):
        assert rules[name].lr.get("depth") == Fraction(-1, 2)
    for name in ("W_q", "W_k", "W_v", "W_up", "ln_attn", "ln_mlp", "q_norm"):
        assert rules[name].lr.get("depth") == 0


def test_prop_coherence_separates_alpha_one_from_alpha_half(monkeypatch):
    """The stated policy reads the init-map 'prop' channel (a stream change carried through each block's independent
    init Jacobian) as a random sum over L untied blocks. The grown-map channel is instead coherent. The worst case is
    (claims.RESIDUAL_DEPTH_SUMS). At alpha = 1 both readings give the same rules (so the trained-network theorems need
    no orthogonality of the propagated changes); at alpha = 1/2 the coherent reading has no stable parameterization:
    Complete(d)P's alpha = 1/2 rests on a robust-propagation bound for the init-map channel (docs/formalization.md,
    round 5; engine finding 8)."""
    from tensor_engine import DerivationError

    def rules(alpha, prop):
        patch_depth_coherence(monkeypatch, prop=prop)
        d = derive(deep_transformer(branch_scale=Mono.of(depth=alpha), biases=True), init_independent_of=("depth",))
        assert d.unresolved == []
        return {k: (r.lr, r.eps, r.init_std) for k, r in parameterize(d, ADAM).items()}
    assert rules("-1", "aligned") == rules("-1", "independent")
    rules("-1/2", "independent")
    with pytest.raises(DerivationError):
        rules("-1/2", "aligned")


def test_depth_coherence_recorded_reference_table_consistency():
    from tensor_engine import Assumptions, rules
    from .references import DEPTH_COHERENCE_CLAIMS, KNOWN_DISAGREEMENTS

    d = derive(deep_transformer(), init_independent_of=("depth",))
    res = next(op for op in d.graph.ops if op.kind == "residual")
    engine = {"own": rules.depth_coherence(rules.Channel.SHARED, res, d.assumptions),
              "prop": rules.depth_coherence(rules.Channel.PROP, res, d.assumptions)}
    engine["multiplier"] = d.factors["res_attn"]
    assert engine["multiplier"] == d.factors["res_mlp"] == Mono.of(depth=-1)
    for (paper, quantity), claim in DEPTH_COHERENCE_CLAIMS.items():
        if ("DEPTH_COHERENCE_CLAIMS", paper, quantity) not in KNOWN_DISAGREEMENTS:
            assert engine[quantity] == claim, (paper, quantity)
    disagreeing = {paper for _, paper, _ in (k for k in KNOWN_DISAGREEMENTS if k[0] == "DEPTH_COHERENCE_CLAIMS")}
    assert all(DEPTH_COHERENCE_CLAIMS[(p, "multiplier")] == Mono.of(depth="-1/2") for p in disagreeing)
    lazy = derive(deep_transformer(), Assumptions(desiderata=()), init_independent_of=("depth",))
    choices = {(t.partner.owner, t.gain) for t in lazy.undetermined() if t.axis == "depth"}
    assert {("res_attn", Fraction(-1, 2)), ("res_mlp", Fraction(-1, 2))} <= choices
    half = derive(deep_transformer(branch_scale=Mono.of(depth="-1/2")), init_independent_of=("depth",))
    assert half.unresolved == [] and half.lazy()["W_down"] == Mono.of(depth="-1/2")
