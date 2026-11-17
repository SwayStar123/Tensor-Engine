"""The init-noise floor's parity derivation (`init_gradient.term_parities`) against execution: a gradient term derived
odd under the data flip is odd when executed, and one derived not odd is not, with the loss seed held fixed. The pool
and tanh cases hold both verdicts (the values' maps odd, the logits' not; the weights odd, the biases not)."""
import pytest
import torch

from tensor_engine import init_gradient, validate
from tensor_engine.calculus import ADAM
from tensor_engine.graph import DENSE, Graph
from tensor_engine.model_zoo.models import mlp
from tensor_engine.parameterization import parameterize
from tensor_engine.primitives.pool import conformance_graph
from tensor_engine.provenance import _symmetric
from tensor_engine.solve import derive_for
from tensor_engine.torch_model import AxisRatios, GraphModel, Shape

pytestmark = pytest.mark.usefixtures("one_thread")


def random_logits_pool() -> Graph:
    """The pool case's plain half with random logits: the values' weights then read the data too."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("feats"), encoding=DENSE), g.dim("d", width=1), "W_in")
    out = g.pool(g.linear(h, h.dims[0], "W_v"), g.linear(h, h.dims[0], "W_z"), g.dim("block", compression=1), "p")
    g.loss(g.linear(out, g.dim("classes"), "W_out"))
    return g


CASES = {"pool": (conformance_graph, {"feats": 16, "d": 32, "d2": 64, "block": 2, "classes": 8}),
         # four slots: a two-slot softmax's derivative p (1 - p) is even in the logits' sign, which the rule leaves generic
         "random_logits_pool": (random_logits_pool, {"feats": 16, "d": 32, "block": 4, "classes": 8}),
         "tanh_mlp": (lambda: mlp(act="tanh"), {"in": 16, "hidden": 32, "out": 8}),
         "relu_mlp": (lambda: mlp(act="relu"), {"in": 16, "hidden": 32, "out": 8})}


def seeded_gradients(model, graph, inputs, seeds) -> dict[str, torch.Tensor]:
    """Every parameter's gradient of sum(logits * seed): the loss gradient's target noise, held fixed."""
    model.zero_grad()
    logits, _ = model(None, inputs=inputs)
    sum((y * s).sum() for y, s in zip(logits, seeds)).backward()
    return {key: p.grad.clone() for key, p in model.params.items() if p.grad is not None}


@pytest.mark.parametrize("case", list(CASES))
def test_a_term_derived_odd_under_the_data_flip_is_odd_when_executed(case):
    build, base = CASES[case]
    graph = validate.at_measurement(build(), base, {}, batch=4, seq=8)
    d = derive_for(graph, ADAM)
    terms = init_gradient.term_parities(d)
    odd = {op.param.name: terms[op.output.name].get(init_gradient.DATA) == -1
           for op in d.graph.ops if op.output.name in terms}
    torch.manual_seed(0)
    shape = Shape(base, AxisRatios({}), {})
    model = GraphModel(d.graph, d, parameterize(d, ADAM), shape)
    inputs = validate._inputs(d.graph, shape, 4, 8)
    flipped = {name: -x if _symmetric(d.graph.tensors[name]) else x for name, x in inputs.items()}
    logits, _ = model(None, inputs=inputs)
    seeds = [torch.randn_like(y) for y in logits]
    grads, back = seeded_gradients(model, d.graph, inputs, seeds), seeded_gradients(model, d.graph, flipped, seeds)
    executed = {key.rsplit("__", 1)[0]: bool((back[key] + grads[key]).norm() <= 1e-4 * grads[key].norm())
                for key in grads}
    assert {name: executed[name] for name in odd} == odd
