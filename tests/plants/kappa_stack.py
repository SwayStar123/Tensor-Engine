"""Plants of the kappa stack's checks: the readout's draw and its b_perp's paths and step guard, the line's decay, lookup-dim compaction, the limit's init and the bias's constant reading."""
from __future__ import annotations

from dataclasses import replace
from unittest import mock

import torch

from tensor_engine import ADAM, SGD, Graph, Mono, derive, derive_for, parameterize
from tensor_engine.assumptions import DataLaw
from tensor_engine.errors import DerivationError, FirstStepRefused, LimitRefusal
from tensor_engine.frontend import trace
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.tp import kappa
from tensor_engine.tp.program import LimitModel
from tensor_engine.validate import _ratios_of
from tests.plants import Plant, guards
from tests.test_init_law import _Shifted as Shifted
from tests.test_kappa_radial import SIGN, WIDTH, model as radial_model, probe as radial_probe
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


def _readout_op(model):
    return model.graph.tensors[model.graph.loss_inputs[0].name].producer


def _adam_model(g: Graph, k: int = 64) -> GraphModel:
    derivation = derive_for(g, ADAM)
    return GraphModel(g, derivation, parameterize(derivation, ADAM),
                      Shape({"in": 8, "hidden": 1, "out": k}, _ratios_of({"width": float(WIDTH)}), {}))


def mixed_sphere() -> GraphModel:
    """A gain s behind a dense W behind an eps-free norm: W mixes s's signed entries into every readout input."""
    g = Graph()
    n = g.dim("hidden", width=1)
    s = g.gain(g.act(g.linear(g.input("x", g.dim("in")), n, "W_in"), "tanh"), "s", (n,))
    z = g.norm(g.act(g.linear(s, n, "W"), "tanh", name="t"), "norm", gain=False, eps=0.0)
    g.loss(g.linear(z, g.dim("out"), "out"), CROSS_ENTROPY)
    return _adam_model(g)


def _wide() -> GraphModel:
    """The readout's input a linear producer of fan-in 8."""
    g = Graph()
    g.loss(g.linear(g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=1), "W"), g.dim("out"), "out"),
           CROSS_ENTROPY)
    return _adam_model(g)


def perp(build, group: str, optimizer=ADAM, damping: str | None = None) -> float:
    """`kappa._perp` of ``group`` on the model ``build()`` gives, against 4 step targets of 64 classes."""
    model = build()
    classes = kappa._classes(torch.tensor(DataLaw.zipf(64).targets), torch.tensor([0, 1, 2, 3]), 4, False,
                             torch.Generator())
    return kappa._perp(model, group, _readout_op(model), classes, optimizer, damping)


def _radial64() -> GraphModel:
    return radial_model(64)


def _mixed(model, group: str):
    return kappa._mixed(model, group, _readout_op(model))


def _gain_line(run: kappa.Run):
    """The (limit, group) of the norm gain's first stepped line under Adam at ``run`` (eps 0: a pure sign; the
    default eps: damped)."""
    seen = []
    with mock.patch.object(kappa, "_damping", lambda limit, group: seen.append((limit, group))):
        kappa.first_steps(radial_model(8), ADAM, **radial_probe(8, run), replicas=2, virtual=32, groups={"norm"})
    return seen[0]


def _adam_damping(run: kappa.Run):
    limit, group = _gain_line(run)
    (state,) = [s for key, s in limit.state.items() if kappa._name(key) == group]
    return state["adam"].damping()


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


NOT_CHECKS = {"tensor_engine.tp.limits:LimitRule.damping": "a rule's declaration that it has no damping regime "
                                                         "(always its reason; the Adam override decides)"}

PLANTS = {
    "tensor_engine.primitives.bias:Bias.first_step": guards(_first_step, (0.0,), [(-4.0,)], FirstStepRefused),
    "tensor_engine.primitives.bias:_refuse_shift": guards(
        lambda kw: _shifted(-4.0, **kw).predicted_rms(2), ({},), [({"pretrained": True},), ({"after_sigmoid": True},)],
        DerivationError),
    "tensor_engine.tp.kappa:_damping": Plant(lambda: kappa._damping(*_gain_line(kappa.Run())),
                                             lambda: kappa._damping(*_gain_line(SIGN))),
    "tensor_engine.tp.kappa:_mixed": Plant(lambda: _mixed(mixed_sphere(), "s"), lambda: _mixed(radial_model(64), "W")),
    "tensor_engine.tp.kappa:_perp": guards(
        perp, (_radial64, "W"), [(_radial64, "norm", SGD), (_radial64, "norm", ADAM, "damped"), (_wide, "W")],
        LimitRefusal),
    "tensor_engine.tp.kappa:line_decay": guards(
        _decayed, (lambda rule: {},),
        [(lambda rule: {"gradient_coupled_l2": True},),
         (lambda rule: {"weight_decay": Mono.of(width=5)},)], LimitRefusal),     # lr wd grows like n^4
    "tensor_engine.tp.updates:AdamRunning.damping": Plant(lambda: _adam_damping(kappa.Run()),
                                                          lambda: _adam_damping(SIGN)),
    "tensor_engine.tp.program:LimitModel._ids": guards(_compacted, (torch.tensor([[3, 7]]),),
                                                       [(torch.tensor([[3, 20]]),)]),
    "tensor_engine.tp.program:LimitModel._init": guards(_matrix_init, (None,), [("const",)], LimitRefusal),
}
