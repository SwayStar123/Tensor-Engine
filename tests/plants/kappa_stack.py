"""Plants of the kappa stack's checks: the readout's draw, the line's decay, lookup-dim compaction, the limit's init and the bias's constant reading."""
from __future__ import annotations

from dataclasses import replace

import torch

from tensor_engine import ADAM, SGD, Graph, Mono, derive, derive_for, parameterize
from tensor_engine.errors import DerivationError, FirstStepRefused, LimitRefusal
from tensor_engine.frontend import trace
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.tp import kappa
from tensor_engine.tp.program import LimitModel
from tests.plants import guards
from tests.test_init_law import _Shifted as Shifted
from tests.test_tp_kappa import _lookup_net as compacted_net
from tests.tp_kappa_helpers import MLP_BASE, _model, mlp


def present(ids: torch.Tensor) -> LimitModel:
    """The compacted lookup net's limit at ``ids`` present."""
    g, base = compacted_net(), {"vocab": 32, "classes": 8, "d_model": 8}
    d = derive_for(g, SGD)
    return LimitModel(g, d, parameterize(d, SGD), SGD, base, virtual=4, present_ids=ids)


def const_readout() -> Graph:
    """The spherical MLP whose readout is a traced constant, not a zero-mean draw."""
    g = mlp()
    g.params["W_out"].init_law = "const"
    return g


def _decayed(edit: dict):
    """`kappa.line_decay` of the MLP's W_h at weight decay 0.1, its rule edited by ``edit``."""
    model = _model(mlp(), ADAM, MLP_BASE)
    limit = LimitModel(model.graph, model.derivation, model.rules, ADAM, MLP_BASE, virtual=4)
    limit.rules = {**limit.rules, "W_h": replace(limit.rules["W_h"], **edit(limit.rules["W_h"]))}
    return kappa.line_decay(limit, "W_h", 0.1)


def _compacted(tokens: torch.Tensor):
    return present(torch.tensor([3, 7])).forward(tokens)


def _matrix_init(law: str | None):
    """A LimitModel of the MLP whose W_h (two growing sides) carries the traced base law ``law``."""
    g = mlp()
    g.params["W_h"].init_law = law
    d = derive_for(g, SGD)
    return LimitModel(g, d, parameterize(d, SGD), SGD, MLP_BASE, virtual=4)


def _shifted(value: float, after_sigmoid: bool = False, pretrained: bool = False):
    traced = trace(lambda w: Shifted(w, after_sigmoid, value), lambda m: (torch.randn(4, 8),), widths=(16, 32),
                   layouts={"x": "BF"}, objective=CROSS_ENTROPY)
    if pretrained:
        traced.graph.params["shift"].pretrained = True
    derivation = derive(traced.graph)
    return traced.engine_model(dict(traced.bases), parameterize(derivation, ADAM), derivation)


def _first_step(value: float):
    return step_constants(_shifted(value), ADAM, betas=DEFAULT_BETAS, batch=4, seq_len=2)


PLANTS = {
    "tensor_engine.primitives.bias:Bias.first_step": guards(_first_step, (0.0,), [(-4.0,)], FirstStepRefused),
    "tensor_engine.primitives.bias:_refuse_shift": guards(
        lambda kw: _shifted(-4.0, **kw).predicted_rms(2), ({},), [({"pretrained": True},), ({"after_sigmoid": True},)],
        DerivationError),
    "tensor_engine.tp.kappa:line_decay": guards(
        _decayed, (lambda rule: {},),
        [(lambda rule: {"gradient_coupled_l2": True},),
         (lambda rule: {"weight_decay": Mono.of(width=5)},)], LimitRefusal),     # lr wd grows like n^4
    "tensor_engine.tp.program:LimitModel._ids": guards(_compacted, (torch.tensor([[3, 7]]),),
                                                       [(torch.tensor([[3, 20]]),)]),
    "tensor_engine.tp.program:LimitModel._init": guards(_matrix_init, (None,), [("const",)], LimitRefusal),
}
