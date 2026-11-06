"""Depth rules: residual streams repeated over L blocks (CompleteP / Complete(d)P)."""
from fractions import Fraction

import pytest

from tensor_engine import ADAM, Mono, derive, parameterize

from tensor_engine.model_zoo.models import deep_transformer
from tests import references as ref
from .patching import patch_depth_coherence

# Table 1's unembedding cells are in CompleteP's output-multiplier gauge, the engine's multiplier-free one: they agree
# once the multiplier is folded into the cell (`GAUGE_SIGN`: init and lr scale with it, eps against it).
GAUGE_SIGN = {"init_std": 1, "lr": 1, "eps": -1}


def check(d, claims):
    """Adam's rules against the paper's cells (`references.COMPLETEP_ALPHA_*`); a cell the paper has none for (norm and
    bias epsilons, QK norms, the final norm's epsilon, bias init) is the derivation's own: lr from the update scale mu,
    eps from the gradient scale it tracks, init from the derived weight scale (None: zero init)."""
    rules = parameterize(d, ADAM)
    for name, r in rules.items():
        for quantity, sign in GAUGE_SIGN.items():
            got = getattr(r, quantity)
            if (name, quantity) not in claims:
                own = {"init_std": d.params[name].sigma, "lr": d.params[name].mu, "eps": d.params[name].grad}[quantity]
                assert got == own, f"{name}/{quantity}: engine {got}, derived {own}"
            elif name == "unembed":
                shift = sign * claims[(name, "multiplier")]
                assert got + sign * r.multiplier == claims[(name, quantity)] + shift, quantity
            else:
                assert got == claims[(name, quantity)], f"{name}/{quantity}: engine {got}, paper {claims[(name, quantity)]}"


def test_free_branch_scale_derives_complete_p():
    """No alpha given: maximality (every block keeps learning) selects alpha = 1."""
    d = derive(deep_transformer(biases=True), init_independent_of=("depth",))
    assert d.issues == [] and d.lazy() == {}
    assert d.factors["res_attn"] == d.factors["res_mlp"] == ref.COMPLETEP_BRANCH_SCALE[Fraction(1)]
    check(d, ref.COMPLETEP_ALPHA_ONE)


def test_imposed_alpha_half_gives_depth_mup_and_lazy_blocks():
    """alpha = 1/2 is stable and matches Complete(d)P's alpha=1/2 rules, but every block is lazy (CompleteP D3)."""
    d = derive(deep_transformer(branch_scale=Mono.of(depth="-1/2"), biases=True), init_independent_of=("depth",))
    assert d.issues == []
    check(d, ref.COMPLETEP_ALPHA_HALF)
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
    assert d.issues == [] and d.lazy() == {}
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
        assert d.issues == []
        return {k: (r.lr, r.eps, r.init_std) for k, r in parameterize(d, ADAM).items()}
    assert rules("-1", "aligned") == rules("-1", "independent")
    rules("-1/2", "independent")
    with pytest.raises(DerivationError):
        rules("-1/2", "aligned")


def test_depth_coherence_recorded_reference_table_consistency():
    from tensor_engine import Assumptions, rules
    from .references import DEPTH_COHERENCE_CLAIMS, KNOWN_DISAGREEMENTS

    engine = {"own": rules.depth_coherence(rules.Channel.SHARED), "prop": rules.depth_coherence(rules.Channel.PROP)}
    d = derive(deep_transformer(), init_independent_of=("depth",))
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
    assert half.issues == [] and half.lazy()["W_down"] == Mono.of(depth="-1/2")
