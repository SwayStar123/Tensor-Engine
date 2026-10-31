"""`lint`: the engine's derived diagnostics as ranked findings, each naming its parameters, reason, scaling and fix."""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

from fractions import Fraction

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, Chain, Elementwise, Graph, Mono, TrainingScale, derive_for, lint, trace
from tensor_engine.linting import KINDS
from tensor_engine.model_zoo.models import completep_transformer, deep_transformer, gpt, mlp
from tests.test_liveness import window_blocks_graph

pytestmark = pytest.mark.usefixtures("one_thread")


def test_imposed_depth_scaling_conflicts_and_is_lazy():
    """alpha = 1/2 imposed on a deep transformer: stability makes non-laziness infeasible on the depth rays, so the
    blocks do not learn (change L^-1/2 per step) and the softmax reads scores that vanish like L^-1/2; conflicts rank
    above vanishing reads, which rank above lazy tensors."""
    found = lint(deep_transformer(branch_scale=Mono.of(depth=Fraction(-1, 2))), ADAM, sizes={"d_model": 16})
    kinds = [f.kind for f in found]
    assert kinds == sorted(kinds, key=KINDS.index)
    # each ray's canonical minimal conflict (`solve.Infeasible`) names the stated bound (the stream's grown-map change,
    # read coherently over depth); the rows differ by ray
    conflicts = [f for f in found if f.kind == "conflict"]
    assert sorted(f.scaling for f in conflicts) == ["on the rays depth=1", "on the rays depth=1, width=1"]
    assert all("stream stream's grown-map change is O(1) per step" in f.reason for f in conflicts)
    (vanishing,) = [f for f in found if f.kind == "vanishing"]
    assert vanishing.reason == "softmax 'probs' reads its input 'scores' below its own O(1) scale"
    assert vanishing.scaling == "the read is L^(-1/2), vanishing on the ray depth=1"
    (lazy,) = [f for f in found if f.kind == "lazy"]
    assert lazy.scaling == "changes like L^(-1/2) per step" and {"W_up", "W_down", "W_v"} <= set(lazy.params)


def test_dead_slices_are_reported_per_dim():
    """A readout of the second half of a feature concatenation: the first part's map is dead whole, the other live."""
    g = Graph()
    d, wide, half = g.dim("d", width=1), g.dim("wide", width=1), g.dim("half", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in")
    cat = g.concat([g.linear(h, d, "W_a"), g.act(g.linear(h, d, "W_b"), "gelu")], (wide,), "cat")
    g.loss(g.linear(g.slice(cat, (half,), "back", select={0: (0.5, 1.0)}), g.dim("out"), "W_out"))
    found = lint(g, sizes={"wide": 8})
    assert lint(g, sizes={"wide": 8}, derivation=derive_for(g, ADAM)) == found
    (dead,) = [f for f in found if f.kind == "dead"]
    assert dead.params == ("W_a",) and dead.scaling == "an exact zero gradient by structure at the executed sizes"
    assert dead.reason == "never reaches the loss (all of it): reshape 'back'@0 reads only wide [4-7] of 8 of input 0"
    assert dead.fix == "make reshape 'back'@0 read the entries it drops, or remove the part that only feeds them"


def test_traced_module_with_dropped_positions():
    """A traced module mixing two token sets along positions, read out only at the second set's: the first set's own
    projection never reaches the loss (no op mixes positions), the shared ones do."""
    class TwoSets(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.txt, self.img = nn.Linear(8, width, bias=False), nn.Linear(8, width, bias=False)
            self.mlp, self.head = nn.Linear(width, width, bias=False), nn.Linear(width, 2, bias=False)

        def forward(self, t, x):
            h = torch.cat([self.txt(t), self.img(x)], 1)
            return self.head(torch.tanh(self.mlp(h))[:, 3:])

    traced = trace(TwoSets, lambda model: (torch.randn(2, 3, 8), torch.randn(2, 4, 8)), widths=(4, 8),
                   layouts={"t": "BTF", "x": "BTF"})
    (dead,) = lint(traced)
    assert dead.kind == "dead" and dead.params == ("txt.weight",)
    assert dead.reason == ("never reaches the loss (all of it): reshape 'getitem'@0 reads only axis 1 [3-6] of 7 "
                           "of input 0")


def test_undetermined_coefficients():
    """A fixed-memory elementwise optimizer under a skewed stationary response below the sqrt-duration batch regime:
    lr, eps and weight decay are undetermined, one finding per coefficient naming every parameter it affects."""
    training = TrainingScale(stationary_response="skewed", skew_batch_regime="below_sqrt_duration")
    found = [f for f in lint(mlp(biases=False), Chain(Elementwise(memory_class="fixed")), training=training)
             if f.kind == "undetermined"]
    assert {f.reason.split(":")[0] for f in found} == {"lr", "eps", "weight_decay"}
    assert all("W_h1" in f.params for f in found)


def test_detached_parameter_is_dead():
    """A traced module reading a weight only through ``.detach()``: that weight is dead, with the reason."""
    class Detached(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.a, self.b = nn.Linear(8, width, bias=False), nn.Linear(width, 2, bias=False)

        def forward(self, x):
            return nn.functional.linear(torch.tanh(self.a(x)), self.b.weight.detach())

    traced = trace(Detached, lambda model: (torch.randn(2, 8),), widths=(4, 8), layouts={"x": "BF"})
    (dead,) = lint(traced)
    assert dead.params == ("b.weight",) and dead.reason.endswith("uses it detached")
    assert dead.fix == "remove the detach at linear 'b.weight'@0, or freeze the parameter"


def test_parameters_the_forward_never_reads():
    """A submodule the forward never calls: its parameters are outside the traced graph, reported from the trace."""
    class Unused(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc, self.head, self.spare = (nn.Linear(8, width, bias=False), nn.Linear(width, 2, bias=False),
                                              nn.Linear(width, 3))

        def forward(self, x):
            return self.head(torch.tanh(self.fc(x)))

    traced = trace(Unused, lambda model: (torch.randn(2, 8),), widths=(4, 8), layouts={"x": "BF"})
    assert [(f.kind, f.params) for f in lint(traced)] == [("dead", ("spare.bias",)), ("dead", ("spare.weight",))]


def test_positions_exceed_every_block():
    """Blocks of 16 positions are complete at the default executed length, so no pooled branch looks dead."""
    assert [f for f in lint(window_blocks_graph(), sizes={"d": 16, "block": 16, "half": 2}) if f.kind == "dead"] == []


def test_unexecutable_graph_is_reported():
    """A hand-built graph naming a fixed table it does not hold, or whose default executed sizes break a reshape:
    liveness is reported as not run, with where it stopped, not skipped."""
    (table,) = [f for f in lint(completep_transformer()) if f.kind == "unchecked"]
    assert "a fixed table (a buffer) is not executed" in table.reason
    (sizes,) = [f for f in lint(gpt()) if f.kind == "unchecked"]
    assert "after 'attn0'" in sizes.reason and sizes.fix.startswith("pass sizes=")
    assert not [f for f in lint(gpt(), sizes={"ctx": 9, "d_model": 16}) if f.kind == "unchecked"]


def test_a_detached_branch_is_blocked():
    """A map read only through a stop-gradient: the cut names the op that passes no gradient, and the fix that."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_a")
    g.loss(g.linear(g.act(g.stop_gradient(h, "sg"), "gelu"), g.dim("out"), "W_out"))
    (dead,) = lint(g)
    assert dead.reason == "never reaches the loss (all of it): stop_gradient 'sg'@0 passes no gradient to input 0"
    assert dead.fix == ("let stop_gradient 'sg'@0 pass a gradient, or give what feeds it an objective of its own "
                        "(or remove it)")


def test_head_collapse_is_a_diagnostic_vanishing_read():
    """Head dims growing with width at a fixed head count: the head-specific score part's init scale falls below its
    trained scale (`attend`'s diagnostic `RegimeRead`), and lint reports it as such, not as an O(1)-scale failure."""
    from tests.tp_models import attention_graph
    g = attention_graph(scale_heads=False)
    found = lint(g, ADAM, sizes={d: 4 for d in g.dims}, derivation=derive_for(g, ADAM))
    (collapse,) = [f for f in found if f.kind == "vanishing" and "head-specific score part" in f.reason]
    assert collapse.reason == "attend 'attn' reads its head-specific score part 'scores' below its trained scale"
    assert collapse.scaling == "the read is n^(-1/2), vanishing on the ray width=1"
    assert collapse.fix.startswith("a diagnostic, not a failure")


EXPERT_SIZES = {"experts": 8, "top": 3}         # the base sizes liveness executes


def routed_experts_graph(growing_topk: bool, dense_scores: bool = False):
    """3 of 8 experts and a shared expert; N grows along ``experts``, k fixed or growing with it (k/N fixed);
    ``dense_scores``: the router's scores are also read by a dense readout."""
    g = Graph()
    vocab, d, ff = g.dim("vocab"), g.dim("d_model", width=1), g.dim("ff", width=1)
    experts = g.dim("experts", base_size=8, experts=1)
    top = g.dim("top", base_size=3, **({"experts": 1} if growing_topk else {}))
    h = g.linear(g.input("tokens", vocab), d, "embed")
    x = g.norm(h, "ln")
    scores = g.act(g.linear(x, experts, "router"), "sigmoid", "scores")
    values = g.grouped(g.act(g.grouped(x, experts, ff, "expert_up"), "relu", "hidden"), experts, d, "expert_down")
    shared = g.linear(g.act(g.linear(x, ff, "shared_up"), "relu", "shared_h"), d, "shared_down")
    routed = g.add(g.route(scores, values, experts, top, "routed"), shared, "moe")
    if dense_scores:
        routed = g.add(routed, g.linear(scores, d, "score_readout"), "moe_scores")
    g.loss(g.linear(g.norm(g.add(h, routed, "res"), "ln_f"), vocab, "head"))
    return g


def test_experts_growing_with_fixed_topk_are_starved():
    """The exposure E = 3/8 vanishes like experts^-1 when N grows with k fixed: one finding for the parameters whose
    gradient a route selects (`route.refresh_routed_support`): the members' matrices and the router, whose only reader
    is the route (`carried_selections` gives its scores the selection). Not the shared expert, embedding or head, nor
    the router once a dense readout reads its scores too. It reads only `Rule.exposure`, which the route primitive
    derives from the dims, so nothing is fitted to this graph."""
    (starved,) = [f for f in lint(routed_experts_graph(False), sizes=EXPERT_SIZES) if f.kind == "starved"]
    assert starved.params == ("expert_down", "expert_up", "router")
    assert starved.reason == ("their gradients are supported on a fraction E = 3/8 of the positions (per member of "
                              "the group) at the base sizes; this rests on the stated balanced exposure, spread "
                              "routing weights")
    assert starved.scaling == ("the data exposure E scales like experts^-1, vanishing on the ray experts=1: the "
                               "effective batch and tokens are B*E and D*E as read by `sde.schedule` (only with "
                               "`training=`), so their data per step vanishes relative to the dense parameters")
    assert starved.fix == ("keep the exposure fixed as the model scales (grow the number selected with the group), or "
                           "grow batch and tokens with it; pass `training=` so the rules include it")
    (dense,) = [f for f in lint(routed_experts_graph(False, dense_scores=True), sizes=EXPERT_SIZES)
                if f.kind == "starved"]
    assert dense.params == ("expert_down", "expert_up")


def test_a_frozen_routed_parameter_is_not_starved():
    """A frozen member matrix is never updated, so its exposure is irrelevant: only the trainable ones are reported."""
    graph = routed_experts_graph(False)
    graph.freeze("expert_up")
    (starved,) = [f for f in lint(graph, sizes=EXPERT_SIZES) if f.kind == "starved"]
    assert starved.params == ("expert_down", "router")


def test_a_parameter_with_two_exposures_raises():
    """A router tied to a dense use: its uses see different data (`parameter_exposures`), which lint does not swallow."""
    g = Graph()
    vocab, d, ff = g.dim("vocab"), g.dim("d_model", width=1), g.dim("ff", width=1)
    experts = g.dim("experts", base_size=8, experts=1)
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln")
    scores = g.act(g.linear(x, experts, "router"), "sigmoid", "scores")
    values = g.grouped(g.act(g.grouped(x, experts, ff, "expert_up"), "relu", "hidden"), experts, d, "expert_down")
    tied = g.linear(x, experts, "router_dense", shared="router")
    g.loss(g.add(g.route(scores, values, experts, g.dim("top", base_size=3), "routed"), g.linear(tied, d, "readout"),
                 "out"))
    with pytest.raises(ValueError, match="router: parameter uses have different data exposures"):
        lint(g, sizes=EXPERT_SIZES)


@pytest.mark.parametrize("graph", [routed_experts_graph(True), deep_transformer()], ids=["k/N fixed", "dense"])
def test_constant_or_dense_exposure_is_not_starved(graph):
    """k growing with N keeps the exposure a constant 3/8 (an O(1) factor the rules carry, not a starvation), and a
    dense graph has full exposure."""
    assert [f for f in lint(graph, sizes={"d_model": 16, **EXPERT_SIZES}) if f.kind == "starved"] == []
