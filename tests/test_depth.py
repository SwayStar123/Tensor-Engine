"""Depth rules: residual streams repeated over L blocks (CompleteP / Complete(d)P)."""
from fractions import Fraction

import pytest
import torch
from torch import nn

from tensor_engine import (ADAM, CROSS_ENTROPY, LION, MSE, MUON, SGD, Assignment, Assumptions, Graph, Mono, derive,
                           derive_for, parameterize, trace)
from tensor_engine.assumptions import DESIDERATA
from tensor_engine.frontend import multiplier
from tensor_engine.model_zoo.models import deep_transformer, prenorm_mlp_stack
from tensor_engine.solve import Infeasible
from tests import references as ref
from .patching import patch_depth_coherence
from .test_codegen import TOKENS as GPT_TOKENS, MarkerGPT

# Scion's configuration: sign descent at the end layers, Muon inside.
SCION = Assignment([(lambda p, g: p.name in ("embed", "unembed"), LION, None), (lambda p, g: True, MUON, None)],
                   "scion")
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


def test_free_branch_scale_against_autop():
    """AutoP's CompleteP line: the derived branch multiplier, and the depth part of every hidden matrix's Adam lr and
    eps; the lr is a recorded disagreement."""
    d = derive(deep_transformer(), init_independent_of=("depth",))
    rules = parameterize(d, ADAM)

    def depth_part(quantity):
        (value,) = {Mono.of(depth=getattr(rules[name], quantity).get("depth"))
                    for name in ("W_q", "W_k", "W_v", "W_o", "W_up", "W_down")}
        return value
    engine = {("branch", "multiplier"): d.factors["res_attn"], ("hidden", "adam_eps"): depth_part("eps"),
              ("hidden", "adam_lr"): depth_part("lr")}
    (completep,) = {Mono.of(depth=ref.COMPLETEP_ALPHA_ONE[(name, "lr")].get("depth")) for name in ("W_q", "W_up")}
    assert engine[("hidden", "adam_lr")] == completep     # the engine sides with CompleteP's table
    for field, claim in ref.AUTOP_DEPTH.items():
        assert (engine[field] != claim) == (("AUTOP_DEPTH", *field) in ref.KNOWN_DISAGREEMENTS), field


def test_imposed_alpha_half_gives_depth_mup_and_lazy_blocks():
    """alpha = 1/2 is stable and matches Complete(d)P's alpha=1/2 rules, but every block is lazy (CompleteP D3)."""
    d = derive(deep_transformer(branch_scale=Mono.of(depth="-1/2"), biases=True), init_independent_of=("depth",))
    assert d.unresolved == []
    check(d, Fraction(1, 2), ref.COMPLETEP_ALPHA_HALF, "COMPLETE_D_P_VECTOR_EPS_ALPHA_HALF")
    lazy = d.lazy()
    assert set(lazy) >= {"W_q", "W_up", "act", "W_down", "attn"}
    assert all(v == Mono.of(depth="-1/2") for v in lazy.values())


@pytest.mark.parametrize("ff_axis", [True, False])
def test_free_branch_scale_derives_the_hidden_width_gd_rules(ff_axis):
    """Chizat's 2LP rules, with M on its own axis and with M ~ D. The paper's parameters in the engine's:
    u = D W_a and v = M W_b, so an init std gains that factor, an SGD lr its square and the branch multiplier loses
    1/M."""
    d = derive_for(prenorm_mlp_stack(ff_axis=ff_axis), SGD)
    rules = parameterize(d, SGD)
    stream = Mono.of(width=1)
    hidden = Mono.of(ffn=1) if ff_axis else stream
    got = {
        ("v", "branch_factor"): d.factors["res"] - hidden,
        ("u", "sgd_lr"): rules["W_a"].lr + stream * 2,
        ("v", "sgd_lr"): rules["W_b"].lr + hidden * 2,
        ("u", "init_std"): rules["W_a"].init_std + stream,
        ("v", "init_std"): rules["W_b"].init_std + hidden,
    }
    assert d.unresolved == []
    for key, value in got.items():
        claimed = ref.HIDDEN_WIDTH[key]
        if not ff_axis:
            claimed = Mono.of(depth=claimed.get("depth"), width=claimed.get("width") + claimed.get("ffn"))
        case = ("HIDDEN_WIDTH_FFN" if ff_axis else "HIDDEN_WIDTH", *key)
        assert (value != claimed) is (case in ref.KNOWN_DISAGREEMENTS), f"{key}: engine {value}, paper {claimed}"
        assert value == ref.DISAGREEMENT_ENGINE_VALUES.get(case, claimed), f"{key}: engine {value}"


def test_hidden_width_critical_init_on_a_ray():
    """Chizat's critical init (`HIDDEN_WIDTH_FFN`'s disagreement) is the joint maximum min(fan_in^-1/2, fan_out^1/2 /
    fan_in), no product of per-axis rules: on the tested ray M = D^2 (in Theorem 3's D <= M)
    the engine derives it and every other HIDDEN_WIDTH cell; imposed on free axes it is refused, unstable at fixed M."""
    rates = {"width": Fraction(1), "ffn": Fraction(2), "depth": Fraction(1)}
    d = derive_for(prenorm_mlp_stack(ff_axis=True).along(rates), SGD)
    rules = parameterize(d, SGD)
    stream, hidden = Mono.of(t=rates["width"]), Mono.of(t=rates["ffn"])
    got = {
        ("v", "branch_factor"): d.factors["res"] - hidden,
        ("u", "sgd_lr"): rules["W_a"].lr + stream * 2,
        ("v", "sgd_lr"): rules["W_b"].lr + hidden * 2,
        ("u", "init_std"): rules["W_a"].init_std + stream,
        ("v", "init_std"): rules["W_b"].init_std + hidden,
    }
    assert d.unresolved == []
    for key, claimed in ref.HIDDEN_WIDTH.items():
        assert got[key] == Mono.of(t=sum(claimed.get(axis) * rate for axis, rate in rates.items())), key
    critical = {"W_a": Mono.of(width="-1/2"), "W_b": Mono.of(width="1/2", ffn=-1)}
    with pytest.raises(Infeasible, match="W_b is O\\(1\\) at init"):
        derive_for(prenorm_mlp_stack(ff_axis=True), SGD, init=critical)


@pytest.mark.parametrize("alpha, name", [
    (Fraction(1), "COMPLETE_SCION_ALPHA_ONE"), (Fraction(1, 2), "COMPLETE_SCION_ALPHA_HALF")])
def test_muon_depth_lr_and_decay_against_complete_scion(alpha, name):
    """Scion's configuration on deep_transformer, alpha = 1 derived and alpha = 1/2 imposed."""
    claims = getattr(ref, name)
    imposed = None if alpha == 1 else Mono.of(depth=-alpha)
    d = derive_for(deep_transformer(branch_scale=imposed), SCION, init_independent_of=("depth",))
    rules = parameterize(d, SCION)
    for role, params in (("embed", ("embed",)), ("hidden", ("W_q", "W_k", "W_v", "W_o", "W_up", "W_down")),
                         ("unembed", ("unembed",))):
        for param in params:
            assert rules[param].lr.get("depth") == claims[(role, "lr")].get("depth"), param
            step = (rules[param].lr + rules[param].weight_decay).get("depth")
            case = (name, role, "decay_step")
            assert (step != claims[case[1:]].get("depth")) is (case in ref.KNOWN_DISAGREEMENTS), param
            assert step == ref.DISAGREEMENT_ENGINE_VALUES.get(case, claims[case[1:]]).get("depth"), param


def test_sign_ends_and_muon_hidden_match_complete_scion_across_width():
    """Scion's configuration against the paper's LMO factors."""
    rules = parameterize(derive_for(deep_transformer(), SCION, init_independent_of=("depth",)), SCION)
    for role, params in (("embed", ("embed",)), ("hidden", ("W_q", "W_k", "W_v", "W_o", "W_up", "W_down")),
                         ("unembed", ("unembed",))):
        for param in params:
            assert rules[param].lr.get("width") == ref.COMPLETE_SCION_WIDTH[(role, "lr")].get("width"), param


@pytest.mark.parametrize("optimizer", [ADAM, MUON, LION], ids=lambda o: o.name)
def test_depth_free_hidden_lrs_at_the_inverse_depth_branch(optimizer):
    """The L-smoothness prescription: no depth correction to the branch weights' lr (the branch scale is derived)."""
    rules = parameterize(derive_for(deep_transformer(), optimizer, init_independent_of=("depth",)), optimizer)
    for name in ("W_q", "W_k", "W_v", "W_o", "W_up", "W_down"):
        assert rules[name].lr.get("depth") == ref.DEPTH_LSMOOTH_LR[("hidden", "lr")].get("depth"), name


def learned_stream_stack(branch_scale):
    """A residual MLP stack whose stream matrix is learned, h <- (I + D) h + branch (Complete Scion's Z = I + D)."""
    g = Graph()
    d_in, d, d_ff, d_out = g.dim("in"), g.dim("d_model", width=1), g.dim("d_ff", width=1), g.dim("out")
    h = g.stream(g.linear(g.input("x", d_in), d, "W_e"), "stream", depth=Mono.of(depth=1))
    up = g.act(g.linear(g.norm(h, "ln"), d_ff, "W_a"), "relu", name="act")
    branch = g.linear(up, d, "W_b")
    h = g.residual(h, g.linear(h, d, "D", zero_init=True), "res_z", scale=Mono())
    h = g.residual(h, branch, "res", scale=branch_scale)
    g.loss(g.linear(g.norm(h, "ln_f"), d_out, "W_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("alpha, name", [
    (Fraction(1), "COMPLETE_SCION_ALPHA_ONE"), (Fraction(1, 2), "COMPLETE_SCION_ALPHA_HALF")])
def test_a_learned_stream_matrix_takes_lr_one_over_L(alpha, name):
    """Z has no branch multiplier, so its step is 1/L whatever alpha is."""
    imposed = None if alpha == 1 else Mono.of(depth=-alpha)
    d = derive_for(learned_stream_stack(imposed), MUON, init_independent_of=("depth",))
    assert d.unresolved == []
    assert parameterize(d, MUON)["D"].lr.get("depth") == getattr(ref, name)[("Z", "lr")].get("depth")


@pytest.mark.parametrize("imposed", [Mono.of(depth="-1/2"), None], ids=["variance 1/L", "derived"])
def test_effective_resnet_lr_against_the_multipath_law(imposed):
    """The SGD lr of the multiplier-free branch weight (branch multiplier squared times the stored weight's lr), with
    the paper's branch variance 1 / L and with the engine's own branch scale."""
    d = derive_for(prenorm_mlp_stack(branch_scale=imposed), SGD)
    branch = d.factors["res"] if imposed is None else imposed      # an imposed scale is not a derived factor
    engine = branch * 2 + parameterize(d, SGD)["W_a"].lr
    key = ("MULTIPATH_RESNET", "branch", "sgd_lr")
    assert (engine.get("depth") != ref.MULTIPATH_RESNET[key[1:]].get("depth")) is (key in ref.KNOWN_DISAGREEMENTS)
    assert engine.get("depth") == ref.DISAGREEMENT_ENGINE_VALUES[key].get("depth")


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


@pytest.mark.parametrize("desiderata", [DESIDERATA, tuple(d for d in DESIDERATA if d != "non_lazy")],
                         ids=["default", "without_non_lazy"])
def test_branch_scale_is_the_same_with_and_without_the_residual_marker(desiderata):
    """Protects the derived branch scale: it depends on the function family, not on whether `multiplier` marks it, with
    or without the non-lazy desideratum (the marker's factor and the weight's init trade: `Graph.factor_absorbers`)."""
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

    assert branch_scale(True) == branch_scale(False)


def test_two_free_multipliers_on_one_chain_share_one_gauge():
    """Protects the derivation of a tied free head read by a free multiplier: neither output loses its O(1) row, so the
    two cannot trade without limit (`Graph.factor_interior`)."""
    traced = trace(lambda width: MarkerGPT(width, n_layer=1, tied=True), GPT_TOKENS, (32, 64), {"idx": "BT"},
                   free={"lm_head": ("width",)}, check=False, objective=CROSS_ENTROPY)
    assert {"lm_head", "logits"} <= set(derive_for(traced.graph, ADAM).factors)
    assert traced.graph.factor_interior() == frozenset()
