"""Reference graphs with pretrained frozen weights (`Graph.freeze(pretrained=True)`): a weight with a random part, a
grown part and no update of its own. Used by the behaviour dump and the rule-model differential test, whose graphs
otherwise have no parameter of this shape (so `rules.forward`'s grown-part term was never compared with the Lean
model)."""
from tensor_engine import Graph

from tensor_engine.model_zoo import models as M


def pretrained(graph: Graph, trainable: set[str]) -> Graph:
    """``graph`` with every parameter outside ``trainable`` frozen as pretrained (trained, then frozen)."""
    graph.freeze(*[name for name in graph.params if name not in trainable], pretrained=True)
    return graph


def pretrained_mlp() -> Graph:
    """The 2-hidden-layer MLP (unit-scale biases) with the first layer trainable and everything after it pretrained:
    the pretrained head W_out has init n^-1 and grown part n^-1, so its logits are O(1) (a fresh frozen head, whose
    grown part is nothing, has n^-1/2); linear and bias weights with a random part and a grown part."""
    return pretrained(M.mlp(2, zero_bias=False), {"W_in", "b_in"})


def pretrained_deep() -> Graph:
    """The deep pre-norm transformer with only the embedding trainable: pretrained matrices and norm gains (the QK
    norms) inside a residual stack."""
    return pretrained(M.deep_transformer(), {"embed"})


def pretrained_ngpt() -> Graph:
    """nGPT's normalised stream with a logit gain, only the embedding trainable: pretrained residual steps (a
    parameter read by the residual rule) and a pretrained gain."""
    return pretrained(M.deep_transformer(stream="normalized", logit_scale=True), {"embed"})
