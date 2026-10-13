"""Depth rules: residual streams repeated over L blocks (CompleteP / Complete(d)P)."""
from fractions import Fraction

import pytest

from tensor_engine import ADAM, Mono, derive, parameterize

from tensor_engine.model_zoo.models import deep_transformer
from .patching import patch_depth_coherence

HIDDEN = ["W_q", "W_k", "W_v", "W_o", "W_up", "W_down"]
BLOCK_VECTORS = ["b_q", "b_o", "b_down", "ln_attn", "ln_mlp", "q_norm", "k_norm"]
OUTSIDE = ["embed", "ln_f", "unembed"]


def complete_p_table(alpha: Fraction):
    """CompleteP / Complete(d)P Table 1, width and depth parts, heads-scaled width with QK-norm."""
    n = lambda p: Mono.of(width=p)  # noqa: E731
    L = lambda p: Mono.of(depth=p)  # noqa: E731
    table = {}
    for w in HIDDEN:
        table[w] = {"lr": n(-1) + L(alpha - 1), "eps": n(-1) + L(-alpha), "init_std": n("-1/2")}
    for v in BLOCK_VECTORS:
        eps = L(-alpha) if v in ("q_norm", "k_norm") else n(-1) + L(-alpha)   # QK-norm: Complete(d)P B.1
        table[v] = {"lr": L(alpha - 1), "eps": eps, "init_std": None if v.startswith("b_") else Mono()}   # biases: zero init
    table["embed"] = {"lr": Mono(), "eps": n(-1), "init_std": Mono()}
    table["ln_f"] = {"lr": Mono(), "eps": n(-1), "init_std": Mono()}    # see KNOWN_DISAGREEMENTS (ln_f eps)
    table["unembed"] = {"lr": n(-1), "eps": Mono(), "init_std": n(-1)}
    return table


def check(rules, table):
    for name, expected in table.items():
        r = rules[name]
        got = {"lr": r.lr, "eps": r.eps, "init_std": r.init_std}
        assert got == expected, f"{name}: engine {got}, expected {expected}"


def test_free_branch_scale_derives_complete_p():
    """No alpha given: maximality (every block keeps learning) selects alpha = 1."""
    d = derive(deep_transformer(biases=True), init_independent_of=("depth",))
    assert d.issues == [] and d.lazy() == {}
    assert d.factors["res_attn"] == d.factors["res_mlp"] == Mono.of(depth=-1)
    check(parameterize(d, ADAM), complete_p_table(Fraction(1)))


def test_imposed_alpha_half_gives_depth_mup_and_lazy_blocks():
    """alpha = 1/2 is stable and matches Complete(d)P's alpha=1/2 rules, but every block is lazy (CompleteP D3)."""
    d = derive(deep_transformer(branch_scale=Mono.of(depth="-1/2"), biases=True), init_independent_of=("depth",))
    assert d.issues == []
    check(parameterize(d, ADAM), complete_p_table(Fraction(1, 2)))
    lazy = d.lazy()
    assert set(lazy) >= {"W_q", "W_up", "act", "W_down", "attn"}
    assert all(v == Mono.of(depth="-1/2") for v in lazy.values())


def test_alpha_half_without_init_convention_moves_depth_into_last_weight():
    """Without fixing init across depth, the engine keeps block internals non-lazy by shrinking
    only each branch's last weight: branch multiplier and that weight's scale are gauge-equivalent."""
    d = derive(deep_transformer(branch_scale=Mono.of(depth="-1/2"), biases=True))
    rules = parameterize(d, ADAM)
    # Branch outputs start small and change by as much (they learn relative to their own
    # scale). (With unit-init biases, the biases added to them would be lazy; zero-init ones are not.)
    assert set(d.lazy()) == set()
    assert rules["W_o"].init_std == Mono.of(width="-1/2", depth="-1/2")
    assert rules["W_q"].init_std == Mono.of(width="-1/2")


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
    """The stated depth-coherence policy reads the 'prop' channel (a stream change carried through each block's
    Jacobian) as a random sum over L untied blocks. The worst case, true for any trained stack, is a coherent sum
    (claims.RESIDUAL_DEPTH_SUMS). At alpha = 1 both readings give the same rules (so the trained-network theorems need
    no orthogonality of the propagated changes); at alpha = 1/2 the coherent reading has no stable parameterization:
    Complete(d)P's alpha = 1/2 rests on the blocks' propagated changes being orthogonal (docs/formalization.md,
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
    """Check engine/table consistency and that the table's source metadata resolves."""
    import re
    from pathlib import Path
    from tensor_engine import Assumptions, rules
    from .references import DEPTH_COHERENCE_CLAIMS, DEPTH_COHERENCE_SOURCES, KNOWN_DISAGREEMENTS

    papers = {paper for paper, _ in DEPTH_COHERENCE_CLAIMS}
    assert DEPTH_COHERENCE_SOURCES.keys() == papers
    for anchors in DEPTH_COHERENCE_SOURCES.values():
        for anchor in anchors:
            match = re.fullmatch(r"(.+):(\d+)(?:-(\d+))?", anchor)
            assert match, anchor
            path, first, last = match.group(1), int(match.group(2)), int(match.group(3) or match.group(2))
            assert Path(path).is_file(), anchor
            assert 1 <= first <= last <= len(Path(path).read_text().splitlines()), anchor

    engine = {"own": rules.depth_coherence(rules.Channel.SHARED), "prop": rules.depth_coherence(rules.Channel.PROP)}
    d = derive(deep_transformer(), init_independent_of=("depth",))
    engine["multiplier"] = d.factors["res_attn"]
    assert engine["multiplier"] == d.factors["res_mlp"] == Mono.of(depth=-1)
    for (paper, quantity), claim in DEPTH_COHERENCE_CLAIMS.items():
        if claim is not None and ("DEPTH_COHERENCE_CLAIMS", paper, quantity) not in KNOWN_DISAGREEMENTS:
            assert engine[quantity] == claim, (paper, quantity)
    disagreeing = {paper for _, paper, _ in (k for k in KNOWN_DISAGREEMENTS if k[0] == "DEPTH_COHERENCE_CLAIMS")}
    assert all(DEPTH_COHERENCE_CLAIMS[(p, "multiplier")] == Mono.of(depth="-1/2") for p in disagreeing)
    lazy = derive(deep_transformer(), Assumptions(desiderata=()), init_independent_of=("depth",))
    choices = {(t.partner.owner, t.gain) for t in lazy.undetermined() if t.axis == "depth"}
    assert {("res_attn", Fraction(-1, 2)), ("res_mlp", Fraction(-1, 2))} <= choices
    half = derive(deep_transformer(branch_scale=Mono.of(depth="-1/2")), init_independent_of=("depth",))
    assert half.issues == [] and half.lazy()["W_down"] == Mono.of(depth="-1/2")
