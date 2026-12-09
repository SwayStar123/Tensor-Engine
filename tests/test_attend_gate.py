"""attend's softmax weights gate the next norm's statistic (`Stat.gated`) exactly where the output's per-head factor
p^T G p keeps a Theta(1) spread over inits: order-1 weight fluctuations shared along a growing value axis (read from
the logits' init scale under the model's rules, `GraphModel.forward_scale`), or a values' Gram G that is a fixed-size
random draw (`Stat.random_gram`: an ALBERT-style fixed-size embedding, even with mu-P's vanishing logits; a drawn bias
over head_dim shared by growing heads, on v or, more weakly, through the scores on q). Checked
against the executed attention output's row mean square over inits: under mu-P it concentrates with heads growing (an
independent factor per head), with head_dim growing (1/d scores vanish) and after a soft MoE whose fixed-size router
draw reaches the stream only as vanishing-logit weights; 1/sqrt(head_dim) scores at standard q / k init with head_dim
growing (the negative control), the fixed-size bottleneck and the shared biases keep a Theta(1) relative spread."""
from tensor_engine.objectives import CROSS_ENTROPY
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.errors import DerivationError, FirstStepRefused
from tensor_engine.step_constants import fixed_draw, step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of
from tests.cached import cache
from tests.step_constants_cases import hashed_seeds, refused
from tests.test_feature_softmax import JOINT

SEED_BLOCK = 17                     # `hashed_seeds` block of this file
HALF = Mono.of(width=Fraction(-1, 2))
BASE = {"vocab": 512, "d_model": 8, "heads": 2, "head_dim": 4, "kv": 1, "m": 4, "experts": 4, "ff": 8}
SEQ, SEEDS, WIDTHS = 8, 200, (8.0, 64.0)
# block regime -> (the dim growing with width, a fixed score scale (None: derived), standard q / k init, keys grow with
# width, a fixed-size embedding of m entries normalised and mapped up to d_model, a soft MoE over fixed experts before
# attention, dropout on the MoE weights)
BLOCKS = {"heads": ("heads", None, False, False, False, False, False),
          "head_dim": ("head_dim", None, False, False, False, False, False),
          "control": ("head_dim", HALF, True, False, False, False, False),
          "bottleneck_heads": ("heads", None, False, False, True, False, False),
          "bottleneck_head_dim": ("head_dim", None, False, False, True, False, False),
          "moe": ("head_dim", None, False, False, False, True, False),
          "moe_dropout": ("head_dim", None, False, False, False, True, True),
          "keys": ("head_dim", HALF, True, True, False, False, False)}  # order-1 scores, keys growing: refused earlier
# values read a norm of a vanishing fixed-size draw (d -> m -> d at n^-1/2) through: case -> (map, norm kind)
BRANCHES = {"sigmoid_layer": ("sigmoid", "layer"),
            "zero_sum": ("zero_sum", "rms"), "drawn_sum": ("drawn_sum", "rms")}
# a gated statistic refuses as `Stat.gated`, or where `latent` reads it, as a factor that may cancel
GATED = r"Stat\.gated|noncancelling"
# case -> (the tensor whose executed row mean square is read, the tensor whose `Stat.gated` is the verdict)
READS = {"moe_gate": ("moe", "moe")}
GRAPH_CASE = {"moe_gate": "moe"}
# whether the executed statistic concentrates (pinned from `test_the_executed_statistic_concentrates_as_pinned`)
CONCENTRATES = {"heads": True, "head_dim": True, "control": False, "bottleneck_heads": False,
                "bottleneck_head_dim": False, "moe": True, "moe_gate": True, "sigmoid_layer": False,
                "zero_sum": False, "drawn_sum": True, "v_bias": False, "q_bias": False}
# widths the executed CV is compared at, where not `WIDTHS`: a q bias's CV 0.63, 0.24, 0.13 at 1, 8, 64 fits
# sqrt(c^2 + a^2 / w) with c ~ 0.10, which predicts 0.82 from 64 to 512 before it was run (0.84; the null's 0.35)
WIDTHS_OF = {"q_bias": (64.0, 512.0)}


def block(grow: str, scale: Mono | None, final_norm: bool, keys_grow: bool, bottleneck: bool, moe: bool,
          dropped: bool, copied_qk: bool = False) -> Graph:
    g = Graph(seq=Mono.of(width=1) if keys_grow else Mono())
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = ((g.dim("heads", width=1), g.dim("head_dim")) if grow == "heads"
                       else (g.dim("heads"), g.dim("head_dim", width=1)))
    tokens = g.input("tokens", vocab)
    h = (g.linear(g.norm(g.linear(tokens, g.dim("m"), "embed"), "ln_e", gain=False), d, "up") if bottleneck
         else g.linear(tokens, d, "embed"))
    if moe:             # a fixed-size router's softmax weighing fixed experts: its draw reaches the stream as weights only
        experts, x = g.dim("experts"), g.norm(h, "ln_m")
        weights = g.feature_softmax(g.linear(x, experts, "router"), experts, "gates")
        if dropped:     # per-use noise between the softmax and the mix: the weights are not uniform in the limit
            weights = g.dropout(weights, 0.5, "gates_drop")
        values = g.linear(g.act(g.linear(x, g.dim("ff", width=1), "up"), "relu", "hidden"), (experts, d), "experts")
        h = g.add(h, g.mix(weights, values, experts, "moe"), "res_m")
    a = g.norm(h, "ln")
    v = g.linear(a, (heads, head_dim), "W_v")
    if copied_qk:       # one shared q / k head copied onto every head: the weights are shared, not independent per head
        kv = g.dim("kv")
        q, k = (g.expand(g.linear(a, (kv, head_dim), f"W_{c}"), (heads, head_dim), f"{c}_rep", new=()) for c in "qk")
    else:
        q, k = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qk")
    return attention(g, q, k, v, h, scale, final_norm)


def attention(g: Graph, q, k, v, h, scale: Mono | None, final_norm: bool) -> Graph:
    vocab, d, head_dim = (g.dims[name] for name in ("vocab", "d_model", "head_dim"))
    fixed = {"scale": scale} if scale is not None else {"scale": None, "free_axes": ("width",)}
    scores = g.contract(q, k, over=head_dim, name="scores", **fixed)
    o = g.reshape(g.attend(g.softmax(scores, "probs"), v, "attn"), (d,), "merge")
    h = g.add(h, g.linear(o, d, "W_o"), "res")
    g.loss(g.linear(g.norm(h, "ln_f") if final_norm else h, vocab, "unembed"), CROSS_ENTROPY)
    return g


def branch(kind: str, norm: str, final_norm: bool) -> Graph:
    """mu-P attention whose q / k read the embedding and whose values read a norm of ``kind`` of a vanishing draw."""
    g = Graph()
    vocab, d, m = g.dim("vocab"), g.dim("d_model", width=1), g.dim("m")
    heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    hn = g.norm(h, "ln_b", gain=False)
    small = g.scale(g.linear(g.norm(g.linear(hn, m, "down"), "ln_m", gain=False), d, "up"), HALF, "small")
    s = {"sigmoid": lambda: g.act(small, "sigmoid", "s"), "softmax": lambda: g.feature_softmax(small, d, "s"),
         "zero_sum": lambda: g.add(g.linear(hn, d, "z", zero_init=True), small, "s"),
         "drawn_sum": lambda: g.add(g.linear(hn, d, "z"), small, "s")}[kind]()
    a, x = g.norm(s, "ln", kind=norm), g.norm(h, "ln_qk")
    q, k = (g.linear(x, (heads, head_dim), f"W_{c}") for c in "qk")
    return attention(g, q, k, g.linear(a, (heads, head_dim), "W_v"), h, None, final_norm)


def qk_bottleneck(final_norm: bool) -> Graph:
    """Heads growing at order-1 scores, q / k reading a normalised fixed-size embedding: the heads share its Gram."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads", width=1), g.dim("head_dim")
    tokens = g.input("tokens", vocab)
    h = g.linear(tokens, d, "embed")
    x = g.norm(g.linear(g.norm(g.linear(tokens, g.dim("m"), "e_m"), "ln_e", gain=False), d, "up"), "ln_qk")
    q, k = (g.linear(x, (heads, head_dim), f"W_{c}") for c in "qk")
    return attention(g, q, k, g.linear(g.norm(h, "ln"), (heads, head_dim), "W_v"), h, None, final_norm)


def biased(target: str, final_norm: bool) -> Graph:
    """mu-P attention, heads growing, ``target`` (q or v) plus one drawn bias over head_dim shared by every head."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads", width=1), g.dim("head_dim")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    a = g.norm(h, "ln")
    q, k, v = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qkv")
    q, v = (g.bias(t, f"b_{c}", dims=(head_dim,), zero_init=False) if c == target else t for c, t in (("q", q), ("v", v)))
    return attention(g, q, k, v, h, None, final_norm)


GRAPHS = ({case: (lambda final_norm, a=args: block(a[0], a[1], final_norm, *a[3:])) for case, args in BLOCKS.items()}
          | {case: (lambda final_norm, a=args: branch(*a, final_norm)) for case, args in BRANCHES.items()}
          | {"qk_bottleneck": qk_bottleneck, "v_bias": lambda final_norm: biased("v", final_norm),
             "q_bias": lambda final_norm: biased("q", final_norm)})
CASES = tuple(CONCENTRATES)
# (case, final_norm) -> the refusal of a step whose gate verdict is not read: a LayerNorm of nonzero-mean rows (the
# sigmoid's) keeps its removed directions opaque, and ln_m reads them through the sigmoid (master read them as
# isotropic: alpha 0.163 against an executed 0 in `test_a_later_read_of_a_norm_s_underived_directions_refuses_even_
# behind_a_map`); behind a final norm the gated statistic refuses first
LOST = {"sigmoid_layer": r"op kind 'act'.*: lost directions are not derived "
                         r"\(LayerNorm centres rows with nonzero or underived means\)"}
GATE_CASES = tuple(case for case in CASES if case not in LOST)


@cache
def derived(case: str, final_norm: bool):
    graph = GRAPHS[case](final_norm)
    d = derive_for(graph, ADAM)
    rules = parameterize(d, ADAM)
    if case in BLOCKS and BLOCKS[case][2]:     # q, k at 1/sqrt(fan_in): the derived smaller init makes scores vanish
        rules = {n: replace(r, init_std=HALF) if n in ("W_q", "W_k") else r for n, r in rules.items()}
    return graph, d, rules


def model(case: str, width: float, final_norm: bool = False) -> GraphModel:
    graph, d, rules = derived(GRAPH_CASE.get(case, case), final_norm)
    return GraphModel(graph, d, rules, Shape(BASE, _ratios_of({"width": width}), {})).double()


def verdict(case: str) -> bool:
    found = step_constants(model(case, 1.0), ADAM, betas=DEFAULT_BETAS, seq_len=SEQ)
    return found.forward[READS.get(case, ("merge", "attn"))[1]][0].gated


def sequence(case: str, width: float) -> int:
    return round(SEQ * width) if case == "keys" else SEQ


@cache
def _executed_cvs(case: str, width: float) -> dict[str, np.ndarray]:
    """Per query position and read tensor, the coefficient of variation over inits of its row mean square."""
    tokens = torch.arange(sequence(case, width)).reshape(1, -1)
    reads = ("merge", "moe") if case == "moe" else ("merge",)
    samples = {name: [] for name in reads}
    for seed in hashed_seeds(SEEDS, SEED_BLOCK):
        torch.manual_seed(seed)
        with torch.no_grad():
            logits, recorded = model(case, width)(tokens, record=True)
        for name in reads:
            samples[name].append(recorded[name][0][0].pow(2).mean(-1).numpy())
        del logits, recorded
    cvs = {}
    for name, rows in samples.items():
        ms = np.array(rows)
        cvs[name] = ms.std(0) / ms.mean(0)
    return cvs


def executed_cv(case: str, width: float) -> np.ndarray:
    read = READS.get(case, ("merge", "attn"))[0]
    return _executed_cvs(GRAPH_CASE.get(case, case), width)[read]


@pytest.mark.parametrize("case", GATE_CASES)
def test_the_weights_gate_exactly_where_the_executed_statistic_does_not_concentrate(case):
    assert verdict(case) is not CONCENTRATES[case]


@pytest.mark.parametrize("case", sorted(LOST))
def test_a_layer_norm_s_opaque_directions_refuse_every_parameter_behind_them(case):
    constants = step_constants(model(case, 1.0, final_norm=False), ADAM, betas=DEFAULT_BETAS, seq_len=SEQ)
    assert refused(constants, LOST[case]) == {"embed", "up", "down"} == {key[0] for key in constants.refused}


@pytest.mark.parametrize("case", sorted(LOST))
def test_behind_a_final_norm_the_gate_refuses_first(case):
    with pytest.raises(UnsupportedFirstStepError, match=GATED):
        step_constants(model(case, 1.0, final_norm=True), ADAM, betas=DEFAULT_BETAS, seq_len=SEQ)


@pytest.mark.parametrize("case", GATE_CASES)
def test_a_norm_after_gated_weights_refuses_and_after_ungated_ones_does_not(case):
    run = lambda: step_constants(model(case, 1.0, final_norm=True), ADAM, betas=DEFAULT_BETAS, seq_len=SEQ)
    if verdict(case):
        with pytest.raises(UnsupportedFirstStepError, match=GATED):
            run()
    else:
        run()


def test_a_softmax_of_the_vanishing_draw_is_refused_before_the_gate():
    """Its logits read the draw d -> m -> d: the contraction two maps up adds terms growing with the softmax
    (`joint_growth`)."""
    with pytest.raises(DerivationError) as error:
        branch("softmax", "layer", False)
    assert str(error.value) == "feature_softmax s: " + JOINT.format("d_model", "width", "n", "linear down", "forward")


def test_a_growing_key_count_at_order_one_scores_is_refused_before_the_gate():
    with pytest.raises(FirstStepRefused, match="growing along width"):
        step_constants(model("keys", 1.0), ADAM, betas=DEFAULT_BETAS, seq_len=SEQ)


def test_heads_sharing_one_copied_query_and_key_gate_though_heads_grow():
    graph = block("heads", None, True, False, False, False, False, copied_qk=True)
    d = derive_for(graph, ADAM)
    m = GraphModel(graph, d, parameterize(d, ADAM), Shape(BASE, _ratios_of({"width": 1.0}), {})).double()
    with pytest.raises(UnsupportedFirstStepError, match=GATED):
        step_constants(m, ADAM, betas=DEFAULT_BETAS, seq_len=SEQ)


def test_a_fixed_size_draw_reaches_the_values_gram_only_where_it_survives():
    """Weights (the MoE router's softmax) and a summand whose init share vanishes (mu-P's d -> m -> d branch) carry no
    random Gram on; a bottleneck mapped up does."""
    found = {regime: step_constants(model(regime, 1.0), ADAM, betas=DEFAULT_BETAS, seq_len=SEQ).forward
             for regime in ("moe", "bottleneck_head_dim")}
    assert found["moe"]["router"][0].random_gram and not found["moe"]["res_m"][0].random_gram
    assert found["bottleneck_head_dim"]["W_v"][0].random_gram
    g = Graph()
    vocab, d, m = g.dim("vocab"), g.dim("d_model", width=1), g.dim("m")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    h = g.add(h, g.linear(g.linear(g.norm(h, "ln_b"), m, "down"), d, "up"), "res_b")
    g.loss(g.linear(h, vocab, "unembed"), CROSS_ENTROPY)
    derivation = derive_for(g, ADAM)
    m = GraphModel(g, derivation, parameterize(derivation, ADAM), Shape(BASE, _ratios_of({"width": 1.0}), {})).double()
    assert m.forward_scale("up").get("width") < 0
    stats = step_constants(m, ADAM, betas=DEFAULT_BETAS, seq_len=SEQ).forward
    assert stats["up"][0].random_gram and not stats["res_b"][0].random_gram


def test_a_fixed_size_draw_is_read_from_any_op_s_own_parameter():
    """`step_constants.fixed_draw`: a drawn bias over fixed dims and a fixed-size map on a growing carried axis are
    fixed-size draws, as is any drawn map onto fixed-size outputs; a zero-init bias, a map from a growing fan-in onto
    fixed dims carried along growing heads (independent per head) and a norm gain (ones) are not."""
    g = Graph()
    vocab, d, heads, k = g.dim("vocab"), g.dim("d_model", width=1), g.dim("heads", width=1), g.dim("head_dim")
    x = g.linear(g.input("tokens", vocab), (heads, k), "embed")
    flags = {"b": g.bias(x, "b", dims=(k,), zero_init=False), "b0": g.bias(x, "b0", dims=(k,)),
             "fixed_fan": g.linear(x, k, "fixed_fan", over=(k,)), "out": g.linear(x, g.dim("m"), "out"),
             "growing_fan": g.linear(g.linear(g.input("ids", vocab), (heads, d), "wide"), k, "growing_fan",
                                     over=(d,)),
             "gain": g.norm(x, "gain", over=(k,))}
    found = {name: fixed_draw(t.producer, 1.0) for name, t in flags.items()}
    assert found == {"b": True, "b0": False, "fixed_fan": True, "out": True, "growing_fan": False, "gain": False}
    assert not fixed_draw(flags["b"].producer, 0.0)          # a zero output has no Gram
    g.params["b"].pretrained = True                          # a known value, the same at every init
    assert not fixed_draw(flags["b"].producer, 1.0)


def test_an_op_s_declared_random_gram_wins_over_its_own_draw(monkeypatch):
    """A rule that declares its output's `Stat.random_gram` is read as declared, a fixed-size draw of its own aside."""
    bias = type(PRIMITIVES["bias"])
    rule = bias.first_step
    monkeypatch.setattr(bias, "first_step", lambda self, op, xs, y, sc: replace(rule(self, op, xs, y, sc),
                                                                                 random_gram=False))
    found = step_constants(model("v_bias", 1.0), ADAM, betas=DEFAULT_BETAS, seq_len=SEQ).forward
    assert not found["b_v"][0].random_gram


def test_dropped_softmax_weights_and_heads_sharing_a_drawn_query_key_gram_gate():
    """Dropout between a vanishing router's softmax and the mix adds per-use noise; heads at order-1 scores whose q / k
    read one fixed-size draw share its Gram (executed CV 0.092 at width 64, 0.063 at 256: sqrt(c^2 + a^2 / w) fits a floor
    c near 0.05)."""
    with pytest.raises(UnsupportedFirstStepError, match=GATED):     # the norm reading the mix
        verdict("moe_dropout")
    assert verdict("qk_bottleneck")


@pytest.mark.slow
@pytest.mark.parametrize("case", CASES)
def test_the_executed_statistic_concentrates_as_pinned(case):
    # positions >= 1 (the first query sees one key: its weight is 1). Concentration shrinks the CV like 1/sqrt(8) = 0.35
    # from width 8 to 64; a CV over 200 seeds has a relative standard error of about 1/20 (measured: `findings_log.md`)
    small, large = (executed_cv(case, w)[1:].mean() for w in WIDTHS_OF.get(case, WIDTHS))
    assert large / small < 0.45 if CONCENTRATES[case] else large / small > 0.6, (small, large)
