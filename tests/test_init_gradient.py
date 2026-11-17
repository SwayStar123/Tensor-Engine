"""The init-noise floor's parity derivation (`init_gradient.term_parities`) against execution: a gradient term derived
odd under the data flip is odd when executed, and one derived not odd is not, with the loss seed held fixed. The pool
and tanh cases hold both verdicts (the values' maps odd, the logits' not; the weights odd, the biases not); adds and
zero-init biases keep the parity they pass."""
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


def residual_relu() -> Graph:
    """W x + relu(V x), then + U x, read out: adds after a generic activation, every weight's term odd."""
    g = Graph()
    x, d = g.input("x", g.dim("in"), encoding=DENSE), g.dim("d", width=1)
    c = g.add(g.linear(x, d, "W"), g.act(g.linear(x, d, "V"), "relu", name="r"), "c")
    g.loss(g.linear(g.add(c, g.linear(x, d, "U"), "c2"), g.dim("out"), "W_out"))
    return g


def zero_bias_chain() -> Graph:
    """x -> W_in -> a zero-init bias -> W_mid -> W_out: the bias's output is not zero at init."""
    g = Graph()
    x, d = g.input("x", g.dim("in"), encoding=DENSE), g.dim("d", width=1)
    h = g.bias(g.linear(x, d, "W_in"), "b1")
    g.loss(g.linear(g.linear(h, d, "W_mid"), g.dim("out"), "W_out"))
    return g


SIZES = {"in": 16, "d": 32, "out": 8}
CASES = {"pool": (conformance_graph, {"feats": 16, "d": 32, "d2": 64, "block": 2, "classes": 8}),
         # four slots: a two-slot softmax's derivative p (1 - p) is even in the logits' sign, which the rule leaves generic
         "random_logits_pool": (random_logits_pool, {"feats": 16, "d": 32, "block": 4, "classes": 8}),
         "tanh_mlp": (lambda: mlp(act="tanh"), {"in": 16, "hidden": 32, "out": 8}),
         "relu_mlp": (lambda: mlp(act="relu"), {"in": 16, "hidden": 32, "out": 8}),
         "residual_relu": (residual_relu, SIZES), "zero_bias_chain": (zero_bias_chain, SIZES)}


def seeded_gradients(model, inputs, seeds) -> dict[str, torch.Tensor]:
    """Every parameter's gradient of sum(logits * seed): the loss gradient's target noise, held fixed."""
    model.zero_grad()
    logits, _ = model(None, inputs=inputs)
    sum((y * s).sum() for y, s in zip(logits, seeds)).backward()
    return {key.rsplit("__", 1)[0]: p.grad.clone() for key, p in model.params.items() if p.grad is not None}


@pytest.mark.parametrize("case", list(CASES))
def test_a_term_derived_odd_under_the_data_flip_is_odd_when_executed(case):
    build, base = CASES[case]
    graph = validate.at_measurement(build(), base, {}, batch=4, seq=8)
    d = derive_for(graph, ADAM)
    terms = init_gradient.term_parities(d)
    uses = {op.param.name: op.output.name for op in d.graph.ops if op.output.name in terms}
    assert uses and len(uses) == len(terms), "one use per parameter: the executed gradient is the use's"
    odd = {name: terms[use][0].get(init_gradient.DATA) == -1 for name, use in uses.items()}
    torch.manual_seed(0)
    shape = Shape(base, AxisRatios({}), {})
    model = GraphModel(d.graph, d, parameterize(d, ADAM), shape)
    inputs = validate._inputs(d.graph, shape, 4, 8)
    flipped = {name: -x if _symmetric(d.graph.tensors[name]) else x for name, x in inputs.items()}
    seeds = [torch.randn_like(y) for y in model(None, inputs=inputs)[0]]
    grads, back = seeded_gradients(model, inputs, seeds), seeded_gradients(model, flipped, seeds)
    assert all(grads[name].norm() > 0 for name in odd), "an exactly zero gradient is no evidence"
    executed = {name: bool((back[name] + grads[name]).norm() <= 1e-4 * grads[name].norm()) for name in odd}
    assert executed == odd
