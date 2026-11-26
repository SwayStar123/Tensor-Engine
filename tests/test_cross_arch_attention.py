"""Cross-architecture matching of attention projections and their factor chains."""
from tensor_engine.objectives import CROSS_ENTROPY
import pytest

from tensor_engine import Graph
from tensor_engine.assumptions import FACTORISED_RATE_SPLIT
from tensor_engine.roles import factor_chains
from tests.cross_arch_gpt import GPT_BASE
from tests.cross_arch_matching import _model_from_setup, _part, _part_for_models


@pytest.mark.parametrize("factorised", ["target", "source"])
def test_a_factorised_query_matches_the_plain_one_with_a_flat_split(factorised, cross_arch_gpt_setup):
    source_latent = factorised == "source"
    source = _model_from_setup(cross_arch_gpt_setup(source_latent), GPT_BASE)
    target = _model_from_setup(cross_arch_gpt_setup(not source_latent), GPT_BASE)
    part = _part_for_models(source, target)
    chain = ("W_qa0", "W_qb0")
    if factorised == "target":
        for member in chain:
            group = part.groups[member]
            assert ([m.name for m in group.matches], group.factors, group.share) == (["W_q0"], chain, 0.5)
        assert part.groups["q_norm0"].unmatched == "no candidate"
    else:
        group = part.groups["W_q0"]
        assert (tuple(m.name for m in group.matches), group.factors, group.share) == (chain, (), 1)
        assert part.unmatched_sources["q_norm0"] == "no candidate"
    assert FACTORISED_RATE_SPLIT in part.stated


def _attention(order: str = "qkv", qk_act: str | None = None, latent_kv: bool = False) -> Graph:
    """One pre-norm attention block: projections defined in ``order``, ``qk_act`` on the queries and keys,
    ``latent_kv``: keys and values read one fixed-rank latent (W_kb, W_vb after W_kva and a norm)."""
    g = Graph()
    vocab, d, rank = g.dim("vocab"), g.dim("d_model", width=1), g.dim("rank")
    heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    a = g.norm(h, "ln_attn")
    if latent_kv:
        c = g.norm(g.linear(a, rank, "W_kva"), "kv_norm", gain=False)
        proj = {"q": g.linear(a, (heads, head_dim), "W_q"), "k": g.linear(c, (heads, head_dim), "W_kb"),
                "v": g.linear(c, (heads, head_dim), "W_vb")}
    else:
        proj = {c: g.linear(a, (heads, head_dim), f"W_{c}") for c in order}
    q, k = (g.act(proj[c], qk_act, name=f"{c}a") if qk_act else proj[c] for c in "qk")
    o = g.attend(g.softmax(g.contract(q, k, over=head_dim, name="scores", scale=None), "probs"), proj["v"], "attn")
    h = g.add(h, g.linear(g.reshape(o, (d,), "merge"), d, "W_o"), "res_attn")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"), CROSS_ENTROPY)
    return g


ATTENTION_BASE = {"vocab": 64, "d_model": 32, "heads": 2, "head_dim": 16, "rank": 8}


def test_an_activation_on_the_path_matches_by_embedded_path_not_by_graph_order():
    """Queries and keys behind a tanh, the keys defined first: each still matches its own role."""
    part = _part(_attention(), _attention(order="kqv", qk_act="tanh"), ATTENTION_BASE)
    for name in ("W_q", "W_k"):
        assert ([m.name for m in part.groups[name].matches], part.groups[name].agreement) == ([name], "embedded path")


def test_a_latent_read_by_several_maps_is_no_factorisation():
    """K and V read one latent: W_kva feeds two maps, so it starts no chain, and nothing is split."""
    latent = _attention(latent_kv=True)
    assert factor_chains(latent) == []
    part = _part(_attention(), latent, ATTENTION_BASE)
    assert {name: part.groups[name].unmatched for name in ("W_kva", "W_kb", "W_vb")} == dict.fromkeys(
        ("W_kva", "W_kb", "W_vb"), "no candidate")
    assert {name: part.unmatched_sources[name] for name in ("W_k", "W_v")} == dict.fromkeys(("W_k", "W_v"),
                                                                                           "no candidate")
