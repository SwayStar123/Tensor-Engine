"""Depth rules: residual streams repeated over L blocks (CompleteP / Complete(d)P)."""
from fractions import Fraction

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, MSE, SGD, Assumptions, Mono, derive, derive_for, parameterize, trace
from tensor_engine.assumptions import DESIDERATA
from tensor_engine.frontend import multiplier
from tensor_engine.model_zoo.models import deep_transformer
from tests import references as ref
from .patching import patch_depth_coherence

BIASES = ("b_q", "b_k", "b_v", "b_o", "b_up", "b_down")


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
    d = derive_for(deep_transformer(branch_scale=Mono.of(depth=-alpha), biases=True), ADAM,
                   init_independent_of=("depth",))
    rule = parameterize(d, ADAM)["ln_attn"]
    claimed = getattr(ref, reference_name)[("ln_attn", "weight_decay")]
    assert rule.weight_decay == -rule.lr
    if (reference_name, "ln_attn", "weight_decay") in ref.KNOWN_DISAGREEMENTS:
        assert rule.weight_decay != claimed
    else:
        assert rule.weight_decay == claimed


def test_free_branch_scale_derives_complete_p():
    """No alpha given: maximality (every block keeps learning) selects alpha = 1."""
    d = derive_for(deep_transformer(biases=True), ADAM, init_independent_of=("depth",))
    assert d.unresolved == [] and d.lazy() == {}
    assert d.factors["res_attn"] == d.factors["res_mlp"] == ref.COMPLETEP_BRANCH_SCALE[Fraction(1)]
    check(d, Fraction(1), ref.COMPLETEP_ALPHA_ONE, "COMPLETE_D_P_VECTOR_EPS_ALPHA_ONE")


def test_imposed_alpha_half_gives_depth_mup_and_lazy_blocks():
    """alpha = 1/2 is stable and matches Complete(d)P's alpha=1/2 rules, but every block is lazy (CompleteP D3)."""
    d = derive_for(deep_transformer(branch_scale=Mono.of(depth="-1/2"), biases=True), ADAM,
                   init_independent_of=("depth",))
    assert d.unresolved == []
    check(d, Fraction(1, 2), ref.COMPLETEP_ALPHA_HALF, "COMPLETE_D_P_VECTOR_EPS_ALPHA_HALF")
    lazy = d.lazy()
    assert set(lazy) >= {"W_q", "W_up", "act", "W_down", "attn"}
    assert all(v == Mono.of(depth="-1/2") for v in lazy.values())


def test_alpha_half_imposed_scale_determines_effective_branch_scale():
    """An imposed branch exponent cannot be cancelled by shrinking the branch's last weight."""
    d = derive_for(deep_transformer(branch_scale=Mono.of(depth="-1/2"), biases=True), ADAM)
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
    wide = parameterize(derive_for(transformer(scale_heads=True, qk_norm=True), ADAM), ADAM)
    deep = parameterize(derive_for(deep_transformer(), ADAM, init_independent_of=("depth",)), ADAM)
    for name in ["W_q", "W_up", "unembed", "embed"]:
        ref = wide[name + "0"] if name not in ("unembed", "embed") else wide[name]
        assert deep[name].init_std == ref.init_std
        assert Mono.from_dict({"width": deep[name].lr.get("width")}) == ref.lr


def test_incoherent_local_changes_limit_depth_correction_to_stream_writers(monkeypatch):
    """Counterfactual change to the stated depth-coherence policy: if update-driven changes rotated by a block's random
    weights added incoherently over depth, alpha = 1/2 would need the L^-1/2 LR factor only on stream writers."""
    patch_depth_coherence(monkeypatch, local="independent")
    d = derive_for(deep_transformer(branch_scale=Mono.of(depth="-1/2"), biases=True), ADAM,
                   init_independent_of=("depth",))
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
        d = derive_for(deep_transformer(branch_scale=Mono.of(depth=alpha), biases=True), ADAM,
                       init_independent_of=("depth",))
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


@pytest.mark.parametrize("desiderata, scale", [(DESIDERATA, Mono.of(depth=-1)),
                                               (tuple(d for d in DESIDERATA if d != "non_lazy"),
                                                Mono.of(depth="-1/2"))], ids=["default", "without_non_lazy"])
def test_branch_scale_is_the_same_with_and_without_the_residual_marker(desiderata, scale):
    """Protects the derived branch scale (L^-1, L^-1/2 without the non-lazy desideratum): it depends on the function
    family, not on whether `multiplier` marks it (the marker's factor and the weight's init trade:
    `Graph.factor_absorbers`)."""
    width, data = 32, torch.randn(4, 8)

    class Block(nn.Module):
        def __init__(self, marked):
            super().__init__()
            self.marked = marked
            self.norm = nn.RMSNorm(width, eps=1e-6, elementwise_affine=False)
            self.down = nn.Linear(width, width, bias=False)

        def forward(self, x):
            out = self.down(torch.relu(self.norm(x)))
            return x + (multiplier(out, "res") if self.marked else out)

    class Net(nn.Module):
        def __init__(self, depth, marked):
            super().__init__()
            self.Win = nn.Linear(8, width, bias=False)
            self.blocks = nn.ModuleList(Block(marked) for _ in range(depth))
            self.norm = nn.RMSNorm(width, eps=1e-6, elementwise_affine=False)
            self.wout = nn.Linear(width, 1, bias=False)

        def forward(self, x):
            x = self.Win(x)
            for block in self.blocks:
                x = block(x)
            return self.wout(self.norm(x))

    def branch_scale(marked):
        traced = trace(lambda depth: Net(depth, marked), lambda m: (data,), None, {"x": "BF"},
                       axes={"depth": (1, 2)}, objective=MSE)
        derivation = derive_for(traced.graph, SGD, Assumptions(desiderata=desiderata))
        init = parameterize(derivation, SGD)["blocks.0.down.weight"].init_std
        return init + derivation.factors["res"] if marked else init    # monomial product

    assert branch_scale(True) == branch_scale(False) == scale


class _Gained(nn.Module):
    """x -> a -> relu -> b -> relu -> c with free multipliers placed by ``mode``."""

    def __init__(self, width, mode):
        super().__init__()
        self.mode = mode
        self.a, self.d = nn.Linear(8, width, bias=False), nn.Linear(8, width, bias=False)
        self.b, self.c = nn.Linear(width, width, bias=False), nn.Linear(width, 1, bias=False)

    def forward(self, x):
        h = torch.relu(self.a(x))
        if self.mode == "plain":
            h = multiplier(h, "g1")
        elif self.mode == "shared":         # b used twice: the walk back from g1 ends at a shared use
            h = multiplier(torch.relu(self.b(h)), "g1")
        elif self.mode == "branched":       # a product of two uses: the factor could split over either
            h = multiplier(self.a(x) * self.d(x), "g1")
        elif self.mode == "stacked":
            h = multiplier(multiplier(h, "g1"), "g2")
        elif self.mode == "product":        # two gains on one product path
            h = multiplier(h, "g1") * multiplier(torch.relu(self.d(x)), "g2")
        elif self.mode == "readout":
            return multiplier(multiplier(self.c(torch.relu(self.b(h))), "g1"), "g2")
        return self.c(torch.relu(self.b(h)))


def _gained(mode):
    return trace(lambda **at: _Gained(at["width"], mode), lambda m: (torch.randn(4, 8),), None, {"x": "BF"},
                 axes={"width": (16, 32)}, objective=MSE).graph


@pytest.mark.parametrize("mode, zero, pretrained, absorbed", [
    ("plain", (), False, {"g1": ("a.weight", "a.weight")}), ("plain", ("a.weight",), False, {}),
    ("plain", (), True, {}), ("shared", (), False, {}), ("branched", (), False, {})],
    ids=["lone_use", "zero_init", "pretrained", "shared", "branched"])
def test_a_free_multiplier_trades_only_with_a_lone_free_init(mode, zero, pretrained, absorbed):
    """Protects `Graph.factor_absorbers`: a factor trades with the init of the one use it moves into, never a shared,
    zero-init or pretrained parameter's, nor across a product it could split over."""
    graph = _gained(mode)
    if pretrained:
        graph.freeze("a.weight", pretrained=True)
    assert graph.factor_absorbers(set(zero)) == absorbed


@pytest.mark.parametrize("mode", ["stacked", "product", "readout"])
def test_free_multipliers_first_read_at_one_tensor_are_each_derived(mode):
    """Protects free multipliers whose scales are first read at one tensor (a chain, two gains on one product path):
    one holds their gauge (`Graph.factor_absorbers`), the others keep their O(1) rows, so each is derived (1)."""
    d = derive_for(_gained(mode), ADAM)
    assert d.unresolved == [] and d.factors == {"g1": Mono(), "g2": Mono()}
