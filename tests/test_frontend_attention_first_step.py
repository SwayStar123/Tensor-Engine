"""Attention's first-step constants and predictions on traced models: rectangular causal, windowed and multihead
attention with appended keys, and input extents (split from `tests/test_frontend.py` for its scheduling time)."""
import numpy as np
import pytest
import torch
from torch import nn

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.errors import DerivationError
from tensor_engine.frontend import trace
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.torch_optim import DEFAULT_BETAS
from tests.test_frontend import WindowRoute, _projected_causal_model, _window_trace


@pytest.mark.parametrize("queries,keys", [(3, 5), (5, 3)])
def test_rectangular_causal_attention_has_first_step_constants(queries, keys):
    """Top-left aligned causal visibility over unequal extents: finite constants, the key and value gradients on the
    source axis and the query gradient on the queries'; keys no query sees (more keys than queries) get exactly none."""
    import numpy as np

    from tensor_engine.primitives.softmax import SCORE_ROWS
    from tensor_engine.step_constants import step_constants

    result = step_constants(_projected_causal_model(queries, keys), ADAM, batch=2, seq_len=queries, betas=DEFAULT_BETAS)
    assert SCORE_ROWS in result.stated
    unseen = np.arange(keys) >= queries
    for name, extent in (("q.weight", queries), ("k.weight", keys), ("v.weight", keys)):
        delta = result.params[(name, 0)].law.delta
        assert delta.positions == extent and np.isfinite(delta.uses.within).all(), name
        if extent == keys:
            assert (delta.uses.within[unseen] == 0).all() and (delta.uses.within[:, unseen] == 0).all(), name
            assert not (np.diag(delta.uses.within)[~unseen] == 0).any(), name


def test_window_cross_attention_prediction_is_driven_by_the_keymask_count():
    from tensor_engine.torch_model import GraphModel, Shape

    def predicted(keys, window=2):
        traced = _window_trace(lambda width, length: WindowRoute(width, 3 * length, keys * length, window),
                               {"length": (1, 2)})
        derivation = derive_for(traced.graph, ADAM)
        base = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}
        model = GraphModel(traced.graph, derivation, parameterize(derivation, ADAM),
                           Shape(base, traced.ratios({"width": 8, "length": 1}), {}))
        attend = next(op for op in traced.graph.ops if op.kind == "attend")
        return {"attend": model.predicted_rms(3, with_rho=True)[attend.output.name]}
    cross, square, narrower = predicted(5), predicted(3), predicted(5, window=1)
    assert cross["attend"][0] == pytest.approx(square["attend"][0])
    assert narrower["attend"][0][0] != pytest.approx(cross["attend"][0][0])


def test_window_attention_has_first_step_constants():
    from tensor_engine.primitives.softmax import SCORE_ROWS
    from tensor_engine.step_constants import step_constants
    from tensor_engine.torch_model import GraphModel, Shape

    traced = _window_trace(lambda width, length: WindowRoute(width, 3 * length, 3 * length), {"length": (1, 2)})
    derivation = derive_for(traced.graph, ADAM)
    base = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}
    model = GraphModel(traced.graph, derivation, parameterize(derivation, ADAM),
                       Shape(base, traced.ratios({"width": 8, "length": 1}), {}))
    result = step_constants(model, ADAM, batch=2, seq_len=3, betas=DEFAULT_BETAS)
    assert SCORE_ROWS in result.stated
    delta = result.params[("proj.weight", 0)].law.delta
    within = delta.uses.within
    assert delta.positions == 3 and np.isfinite(within).all()
    # query 0 sees one key: its softmax row is constant, so no gradient reaches it (without the mask it would)
    assert not within[0].any()
    assert (np.diag(within)[1:] > 0).all()


def test_traced_input_extents_reach_attention_predictions_and_first_step():
    from tensor_engine.primitives.attend import attend_out
    from tensor_engine.step_constants import step_constants
    from tensor_engine.torch_model import GraphModel, Shape

    def model_of(bias_kv, query_len, source_len):
        class Attention(nn.Module):
            def __init__(self, width):
                super().__init__()
                self.attn = nn.MultiheadAttention(width, 2, bias=False, batch_first=True, add_bias_kv=bias_kv,
                                                  kdim=2 * width, vdim=2 * width)
                self.head = nn.Linear(width, 5)

            def forward(self, q, source):
                return self.head(self.attn(q, source, source, need_weights=False)[0])

        traced = trace(Attention, lambda model: (torch.randn(2, query_len, model.head.in_features),
                                                 torch.randn(2, source_len, 2 * model.head.in_features)),
                       (8, 16), {"q": "BTF", "source": "BTF"}, objective=CROSS_ENTROPY)
        derivation = derive_for(traced.graph, ADAM)
        base = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}
        return traced, GraphModel(traced.graph, derivation, parameterize(derivation, ADAM),
                                  Shape(base, traced.ratios({"width": 8}), {}))

    from tensor_engine.primitives.keymask import Visibility

    traced, model = model_of(True, 3, 5)
    predicted = model.predicted_rms(3, with_rho=True)
    value_rms, value_rho = predicted["attn_v_append"][0]
    assert predicted["attn_attended"][0][0] == pytest.approx(
        attend_out(3, 6, predicted["attn_scores"][0][0], value_rms, value_rho, Visibility("none"))[0])
    with _rejects_random_appended_keys():
        step_constants(model, ADAM, batch=2, seq_len=3, betas=DEFAULT_BETAS)
    traced.graph.counts.position_extents.clear()
    with pytest.raises(ValueError, match="concrete extent for input 'source' axis"):
        model.predicted_rms(3)
    traced, model = model_of(False, 3, 3)
    assert step_constants(model, ADAM, batch=2, seq_len=3, betas=DEFAULT_BETAS).params
    traced, model = model_of(False, 3, 5)
    assert step_constants(model, ADAM, batch=2, seq_len=3, betas=DEFAULT_BETAS).params[("attn.k_proj_weight", 0)].law.delta.positions == 5


def _rejects_random_appended_keys():
    """A random bias_k gives the appended position energy and a part shared by every sequence: the position concat lacks
    the joint law of its two parts."""
    return pytest.raises(DerivationError, match=r"several parts carrying signal: their uses' cross-part correlation")


@pytest.mark.parametrize("zero_readout", [False, True], ids=["readout", "zero_readout"])    # zero: no backward signal
@pytest.mark.parametrize("option", ["zero_attn", "bias_k", "zero_bias_k"])
def test_multihead_attention_appended_zero_keys_have_first_step_constants(option, zero_readout):
    """An appended zero key / value (add_zero_attn, zero-initialised bias_k / bias_v) is a constant key of the score rows
    and a zero value (`softmax.ScoreClasses`): the projections step on the source extent (6, not the 7 keys), zero bias_k /
    bias_v step on their one position, under the score-row law. A random bias_k still rejects."""
    from tensor_engine.primitives.softmax import SCORE_ROWS
    from tensor_engine.step_constants import step_constants
    from tensor_engine.torch_model import GraphModel, Shape

    class Attention(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.attn = nn.MultiheadAttention(width, 2, bias=False, batch_first=True, add_bias_kv=option != "zero_attn",
                                              add_zero_attn=option == "zero_attn", kdim=2 * width, vdim=2 * width)
            if option == "zero_bias_k":
                nn.init.zeros_(self.attn.bias_k)
                nn.init.zeros_(self.attn.bias_v)
            self.head = nn.Linear(width, 5)
            if zero_readout:
                nn.init.zeros_(self.head.weight)

        def forward(self, q, source):
            return self.head(self.attn(q, source, source, need_weights=False)[0])

    traced = trace(Attention, lambda model: (torch.randn(2, 4, model.head.in_features),
                                             torch.randn(2, 6, 2 * model.head.in_features)),
                   (8, 16), {"q": "BTF", "source": "BTF"}, objective=CROSS_ENTROPY)
    derivation = derive_for(traced.graph, ADAM)
    base = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}
    model = GraphModel(traced.graph, derivation, parameterize(derivation, ADAM),
                       Shape(base, traced.ratios({"width": 8}), {}))
    if option == "bias_k":
        with _rejects_random_appended_keys():
            step_constants(model, ADAM, batch=2, seq_len=4, betas=DEFAULT_BETAS)
        return
    result = step_constants(model, ADAM, batch=2, seq_len=4, betas=DEFAULT_BETAS)
    if zero_readout:            # nothing reaches the attention: only the readout steps
        assert {name for name, _ in result.params} == {"head.weight", "head.bias"}
        return
    positions = {name: step.law.delta.positions for (name, _), step in result.params.items()}
    assert {name: positions[name] for name in ("attn.q_proj_weight", "attn.k_proj_weight", "attn.v_proj_weight")} == {
        "attn.q_proj_weight": 4, "attn.k_proj_weight": 6, "attn.v_proj_weight": 6}
    biases = {"attn.bias_k", "attn.bias_v"}
    assert biases <= positions.keys() if option == "zero_bias_k" else not biases & positions.keys()
    assert all(positions[name] == 1 and result.params[(name, 0)].gain > 0 for name in biases & positions.keys())
    assert SCORE_ROWS in result.stated
