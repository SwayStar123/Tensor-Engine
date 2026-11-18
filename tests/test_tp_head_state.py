"""`tp.head_state` (wired into `tp.kappa.first_steps`): a residual stack's branch groups under Adam read by Gaussian
readout elimination, against the executed first Adam step at growing width (paired over the probe batches), with the
Jensen plug-in as the negative control; the branch structure, uniform attention, structural zeros and the delta rule's
eps-dominated query path."""

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, Graph, derive_for, parameterize
from tensor_engine.assumptions import KAPPA_GAUSSIAN_HEADS, KAPPA_STEP_EXPANSION, DataLaw
from tensor_engine.sde import Undetermined
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.tp import adam_gauss, head_state, kappa
from tensor_engine.tp.branches import site, stack
from tensor_engine.tp.kappa import FirstStep, Unbounded, executed, first_steps, ratio
from tensor_engine.validate import _ratios_of

from .tp_models import attention_graph

PROBE = {"betas": (0.9, 0.99), "batch": 4, "seq_len": 4, "data": DataLaw.zipf(8)}
BASE = {"vocab": 8, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}
Z = 3.0
SEEDS = 32
WIDTH = 16.0        # the executed step's width ratio: d_model 256, 32 heads of 8


def _model(graph, base=BASE, width=1.0) -> GraphModel:
    derivation = derive_for(graph, ADAM)
    return GraphModel(graph, derivation, parameterize(derivation, ADAM), Shape(base, _ratios_of({"width": width}), {}))


def _estimate(found) -> FirstStep:
    return found.estimate if isinstance(found, Unbounded) else found


def _paired(limit: FirstStep, run) -> tuple[float, float, float, float]:
    """(kappa_limit - kappa_executed, its se; a_limit - a_executed, its se) over the shared probe batches: the limit's
    replicas extrapolated over its widths (`kappa._nested`), the executed ones' in the step, one delta method."""
    x = torch.cat((limit.replicas, run.replicas), 1)
    lim = lambda m, col: kappa._nested(lambda m, i: m[2 * i + col])(m)
    exe = lambda m, col: (4 * m[6 + col + 2] - m[6 + col]) / 3
    dk, pk, _ = kappa._delta(lambda m: lim(m, 1) / lim(m, 0) - exe(m, 1) / exe(m, 0), x)
    da, pa, _ = kappa._delta(lambda m: lim(m, 0) - exe(m, 0), x)
    return dk, kappa._se(pk), da, kappa._se(pa)


def test_the_branches_of_a_pre_norm_layer():
    """attention_graph: two branches (attention, MLP) with their pre-norms, projections, interiors and W_out; the
    final norm before the readout. Keys sharing the query matrix (tied) or reading a second input are not a stack."""
    graph = attention_graph()
    found = stack(graph, kappa._readout(graph))
    attn, mlp = found.branches
    assert [op.param.name for op in attn.projections] == ["W_q", "W_k", "W_v"] and attn.out.param.name == "W_o"
    assert [op.output.name for op in attn.pre] == ["ln_attn"] and attn.stream.name == "embed"
    assert {op.output.name for op in attn.interior} == {"scores", "probs", "attn", "merge"}
    assert [op.param.name for op in mlp.projections] == ["W_up"] and [op.output.name for op in found.final] == ["ln_f"]
    assert {name: site(found, name) for name in ("W_q", "W_o", "W_down", "embed", "ln_f")} == {
        "W_q": (0, "projection"), "W_o": (0, "out"), "W_down": (1, "out"), "embed": None, "ln_f": None}
    for other in (attention_graph(shared_qk=True), attention_graph(cross=True)):
        assert head_state.graph_stack(other, kappa._readout(other)) is None


@pytest.fixture(scope="module")
def attention_limit():
    return first_steps(_model(attention_graph()), ADAM, **PROBE, replicas=SEEDS, virtual=16,
                       groups={"W_q", "W_k", "W_v", "W_o"})


@pytest.mark.parametrize("group", ["W_q", "W_k", "W_v", "W_o"])
def test_attention_kappa_matches_the_executed_adam_step(attention_limit, group):
    """Heads growing at fixed head_dim: each attention group's limit E[a] and kappa (exact derivatives, nested over
    V/2, V, 2V) against the executed first Adam step at width ratio 16 on the same probe batches, within Z combined
    paired standard errors; stated as Gaussian heads, without the finite-difference step's expansion."""
    found = _estimate(attention_limit[group])
    assert found.stencils == 1 and KAPPA_GAUSSIAN_HEADS in found.stated and KAPPA_STEP_EXPANSION not in found.stated
    run = executed(_model(attention_graph(), width=WIDTH), ADAM, group, **PROBE, seeds=range(SEEDS))
    dk, dk_se, da, da_se = _paired(found, run)
    assert abs(dk) <= Z * dk_se and abs(da) <= Z * da_se, (group, dk, dk_se, da, da_se)


def test_the_jensen_plug_in_misses_the_executed_gain(monkeypatch):
    """Negative control: L_e at the mean gradient variance E x'Ax (Jensen's plug-in) in place of the determinant
    integral over the input coordinate moves W_v's E[a] beyond Z paired standard errors of the executed step's."""
    def plug_in(jac, site, rtol=1e-8):
        q = np.zeros(site.gram.shape)
        for j, a in zip(jac, adam_gauss.gradient_variance(jac, site)):
            g = adam_gauss._through(j, site.root)
            q += site.head_var * adam_gauss.damped_gain(float(np.sum(a * site.gram)), site.damping)[0] * g @ g.T
        return adam_gauss.Source(q, 0.0)
    monkeypatch.setattr(adam_gauss, "projection_source", plug_in)
    found = _estimate(first_steps(_model(attention_graph()), ADAM, **PROBE, replicas=SEEDS, virtual=16,
                                  groups={"W_v"})["W_v"])
    run = executed(_model(attention_graph(), width=WIDTH), ADAM, "W_v", **PROBE, seeds=range(SEEDS))
    _, _, da, da_se = _paired(found, run)
    assert abs(da) > Z * da_se, (da, da_se)


def _zero_query() -> Graph:
    """attention_graph's layer with a zero-initialised W_q: q = 0, so every attention row is uniform at init."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim, d_ff = g.dim("heads", width=1), g.dim("head_dim"), g.dim("d_ff", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    a = g.norm(h, "ln_attn")
    q = g.linear(a, (heads, head_dim), "W_q", zero_init=True)
    k, v = (g.linear(a, (heads, head_dim), name) for name in ("W_k", "W_v"))
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    o = g.attend(g.softmax(scores, "probs"), v, "attn")
    h = g.add(h, g.linear(g.reshape(o, (d,), "merge"), d, "W_o"), "res_attn")
    m = g.norm(h, "ln_mlp")
    h = g.add(h, g.linear(g.act(g.linear(m, d_ff, "W_up"), "gelu", name="act"), d, "W_down"), "res_mlp")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"))
    return g


def test_uniform_attention_leaves_the_query_gain_defined_and_the_key_a_structural_zero():
    """P118 §1.2 at fixed head_dim: a uniform row (q = 0) still has dO/dq = (1/d) sum_u p k_j (v_u - o) != 0, so W_q's
    E[a] is positive (not refused); dO/dk carries q, so W_k's first step is exactly zero: a structural zero. The
    embedding, outside the branches, keeps the finite-difference path and its stated step expansion."""
    found = first_steps(_model(_zero_query()), ADAM, **PROBE, replicas=4, virtual=16, groups={"W_q", "W_k", "embed"})
    query = _estimate(found["W_q"])
    assert isinstance(query, FirstStep) and query.a > 0 and bool((query.replicas[:, 0::2] > 0).all()), found["W_q"]
    assert found["W_k"] == Undetermined(kappa._STRUCTURAL_ZERO)
    embed = _estimate(found["embed"])       # not a branch site: finite differences, the step's expansion stated
    assert embed.stencils == 2 and KAPPA_STEP_EXPANSION in embed.stated and KAPPA_GAUSSIAN_HEADS not in embed.stated


def _delta_stack() -> Graph:
    """A residual delta-rule mixer (l2-normalised q, k; per-head RMS norm over dv) read through a final norm."""
    g = Graph()
    heads, dk, dv, d, vocab = g.dim("heads", width=1), g.dim("dk"), g.dim("dv"), g.dim("d", width=1), g.dim("vocab")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    x = g.norm(h, "ln")
    q, k = (g.norm(g.linear(x, (heads, dk), f"W_{n}"), n, gain=False, over=(dk,), kind="l2") for n in "qk")
    o = g.norm(g.delta_rule(q, k, g.linear(x, (heads, dv), "W_v"), None, None, "o"), "on", gain=False, over=(dv,))
    h = g.add(h, g.linear(g.reshape(o, (g.dim("hv", width=1),), "merge"), d, "W_o"), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"))
    return g


def test_a_delta_rule_query_through_its_eps_dominated_output_norm_is_refused():
    """The delta rule's output vanishes at early positions, so its RMS norm's backward is eps-dominated off the radial
    value path (`norm._tail_guard`): W_q, W_k are refused with that reason, W_v and W_o are read."""
    base = {"vocab": 8, "d": 16, "heads": 4, "dk": 8, "dv": 8, "hv": 32}
    found = first_steps(_model(_delta_stack(), base), ADAM, **PROBE, replicas=2, virtual=16,
                        groups={"W_q", "W_k", "W_v", "W_o"})
    for name in ("W_q", "W_k"):
        assert isinstance(found[name], Undetermined) and "the gradient through it" in found[name].reason and \
            "its input o" in found[name].reason, found[name]
    for name in ("W_v", "W_o"):
        assert isinstance(_estimate(found[name]), FirstStep), found[name]


def test_a_ratio_pairs_exact_with_finite_difference_replicas():
    """A one-stencil estimate against itself written as two equal stencils (h, h / 2): the ratio is exactly 1."""
    gen = torch.Generator().manual_seed(0)
    x = 1 + torch.rand(16, 6, generator=gen, dtype=torch.float64)
    x[:, 1::2] *= 4
    c = torch.zeros(16, 3, dtype=torch.float64)
    exact = kappa._estimate(x, c, 1, 0.0, (), tuple(range(16)), 16)
    doubled = kappa._estimate(x.reshape(16, 3, 2).repeat(1, 1, 2).reshape(16, 12), c, 2, 0.0, (), tuple(range(16)), 16)
    found = ratio(exact, doubled)
    assert found.value == pytest.approx(1, abs=1e-12) and found.bounds == pytest.approx((1, 1), abs=1e-12)
