"""A tied head without `free=` (`rescaling.placements`, lint kind "gauge"): the head's derived multiplier n^-1 is carried
by the final norm's gain and bias instead, an exact rescaling of the loss (logits = E (g z + b): (g, b) / c with the
head's multiplier c). Expected values come from the derivation with the multiplier freed; the measurement runs the
user's module (`validate.module_conformance`) under both rule sets."""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import ADAM, MUON, SGD, derive_for, lint, parameterize, trace
from tensor_engine.exponents import ONE
from tensor_engine.rescaling import placements
from tests.slope_null import band, slopes
from tests.test_lint_gauge import attention

V, T = 2, 4     # two tokens: the logits' self term (Theta(1)) dominates their random part (n^(-1/2)) at the widths measured
HEAD = {"lm": ("width",)}


class TiedHead(nn.Module):
    """Embedding, one pre-norm MLP block, a final norm (``norm``) and the tied head; ``aux``: "sum" adds an untied head
    on the final norm's output to the logits, "hidden" also returns that output."""
    def __init__(self, width, norm=True, aux=None):
        super().__init__()
        self.emb, self.n1 = nn.Embedding(V, width), nn.LayerNorm(width)
        self.fc1, self.fc2 = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)
        self.norm = nn.LayerNorm(width) if norm else nn.Identity()
        self.lm = nn.Linear(width, V, bias=False)
        self.lm.weight = self.emb.weight
        self.aux = nn.Linear(width, V, bias=False) if aux == "sum" else None
        self.hidden = aux == "hidden"

    def forward(self, tokens):
        x = self.emb(tokens)
        h = self.norm(x + self.fc2(F.gelu(self.fc1(self.n1(x)))))
        logits = self.lm(h) if self.aux is None else self.lm(h) + self.aux(h)
        return (logits, h) if self.hidden else logits


def example(_model):
    return (torch.randint(0, V, (8, T)),)


def traced(free=None, widths=(8, 16), **kwargs):
    return trace(lambda w: TiedHead(w, **kwargs), example, widths, {"tokens": "BT"}, free=free)


def shift(default, free):
    """Each parameter whose (sigma, mu) differ between the two derivations: the one shift of both (init and change)."""
    moved = {}
    for name, r in default.params.items():
        other = free.params[name]
        shifts = {a - b for a, b in ((r.sigma, other.sigma), (r.mu, other.mu)) if a is not None}
        assert len(shifts) == 1
        if (m := shifts.pop()) != ONE:
            moved[name] = m
    return moved


@pytest.mark.parametrize("optimizer", [ADAM, MUON, SGD], ids=["adam", "muon", "sgd"])
@pytest.mark.parametrize("aux", [None, "sum", "hidden"])
def test_the_absorbed_head_multiplier_is_a_placement(optimizer, aux):
    """Without `free=` the rules equal the freed derivation's moved along one rescaling: the multiplier at 'lm' (1,
    derived n^-1 with `free=`), the final norm's gain and bias by its inverse, and a second reader of the norm's output
    in the loss (an untied head) by the multiplier. lint names the site and the moved parameters; with `free=` there is
    nothing to report. A second output returned beside the logits is rescaled: the finding names it."""
    model = traced(aux=aux)
    default, free = derive_for(model.graph, optimizer), derive_for(traced(HEAD, aux=aux).graph, optimizer)
    (placement,) = placements(default, optimizer)
    assert placement.sites == {"lm": (ONE, free.factors["lm"])} and free.factors["lm"] != ONE
    assert placement.moved == shift(default, free)
    assert {"norm.weight", "norm.bias"} <= set(placement.moved) and ("aux.weight" in placement.moved) == (aux == "sum")
    output = default.graph.return_inputs[-1].name
    assert placement.returned == ({output: placement.moved["norm.weight"]} if aux == "hidden" else {})
    (finding,) = [f for f in lint(model, optimizer, derivation=default) if "'lm'" in f.reason]
    assert finding.kind == "gauge" and finding.params == tuple(sorted(placement.moved))
    assert (repr(output) in finding.scaling) == (aux == "hidden")
    assert placements(free, optimizer) == []


def test_no_norm_before_the_tied_head_is_no_placement():
    """Without the final norm the fixed multiplier changes the parameterization: the stream would carry n^(-1/2)
    against the block's norm eps (a vanishing read); lint reports that read, not a placement."""
    model = traced(norm=False)
    default = derive_for(model.graph, ADAM)
    assert placements(default, ADAM) == []
    kinds = {f.kind: f for f in lint(model, ADAM, derivation=default)}
    assert kinds["vanishing"].params == ("emb.weight",)


def test_an_unscaled_score_is_a_placement():
    """The same analysis at a parameter-free op: q . k with multiplier 1 where the derived one is 1/head dim; the rules
    carry the difference in W_k (which of the pair carries it is the solve's choice)."""
    default, free = (derive_for(attention(scale=scale), ADAM) for scale in (ONE, None))
    (placement,) = placements(default, ADAM)
    assert placement.sites == {"scores": (ONE, free.factors["scores"])} and free.factors["scores"] != ONE
    assert placement.moved == shift(default, free) == {"W_k": free.factors["scores"]}


@pytest.fixture
def float64():
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(dtype)


def measured(model, rules=None):
    d = derive_for(model.graph, ADAM)
    return slopes(lambda w: TiedHead(w), example, model, d, rules or parameterize(d, ADAM), ADAM, ratios=(1, 2, 4, 8),
                  allow_unobservable=True)


def test_measured_gauge_equivalence(float64):
    """On the module at widths 16..128 (four seed sets, band = 3 sd of their mean): the absorbed and the `free=` rules
    give the same logits, seed by seed, at the engine's exponents; the final norm's output and gain gradient move by
    the placement's n^-1 between them, as derived. A wrong rule (the gain at its free-rule init and lr, no multiplier)
    puts the logits outside the band."""
    default, free = traced(widths=(16, 32)), traced(HEAD, widths=(16, 32))
    absorbed, freed = measured(default), measured(free)
    logits = default.graph.loss_inputs[0].name
    norm = default.graph.tensors[logits].producer.inputs[0].name
    for quantity in ("forward", "delta"):
        engine, values = absorbed[quantity, logits]
        assert engine == freed[quantity, logits][0]
        np.testing.assert_allclose(values, freed[quantity, logits][1], rtol=1e-9)
        assert abs(values.mean() - float(engine)) < band(values)
    for key in (("delta", norm), ("param", "norm.weight"), ("param", "norm.bias")):
        for engine, values in (absorbed[key], freed[key]):
            assert abs(values.mean() - float(engine)) < band(values), key
    rules, free_rules = (parameterize(derive_for(t.graph, ADAM), ADAM) for t in (default, free))
    wrong = measured(default, {**rules, "norm.weight": free_rules["norm.weight"], "norm.bias": free_rules["norm.bias"]})
    for quantity in ("forward", "delta"):
        engine, values = wrong[quantity, logits]
        assert abs(values.mean() - float(engine)) > 3 * band(values)
