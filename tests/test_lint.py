"""`lint`: the engine's derived diagnostics as ranked findings, each naming its parameters, reason, scaling and fix."""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

from fractions import Fraction

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, Chain, Elementwise, Graph, Mono, TrainingScale, derive_for, lint, trace
from tensor_engine.linting import KINDS
from tensor_engine.model_zoo.models import completep_transformer, deep_transformer, gpt, mlp, prenorm_mlp_stack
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


def _fading(graph, **kwargs):
    return [f for f in lint(graph, **kwargs) if f.kind == "fading"]


def test_blocks_fading_with_depth():
    """A fixed residual factor L^-3/2: each branch stays O(1) (activations are capped), so a block writes L^-3/2 of the
    stream, the L blocks L^-1 at init (a CLT sum) and at most L^-1/2 per step (coherent): they vanish from the trained
    stream, with no conflict and nothing lazy. One finding per residual, naming its branch's own parameters (the
    stream's other writers excluded). Depth-tied blocks add coherently at init too (L^-1/2). Not fitted: the check
    reads only each residual's derived scales and factor and the engine's depth sums, no name or axis; the same code
    reports the width ray in `test_blocks_fading_with_width`."""
    found = _fading(deep_transformer(branch_scale=Mono.of(depth=Fraction(-3, 2))), sizes={"d_model": 16})
    assert [f.params for f in found] == [("W_down", "W_up", "ln_mlp"),
                                         ("W_k", "W_o", "W_q", "W_v", "k_norm", "ln_attn", "q_norm")]
    attn = found[1]
    assert attn.reason == "the L blocks of residual 'res_attn' (branch 'W_o') vanish from the trained stream 'stream'"
    assert attn.scaling == ("per block L^(-3/2) of the stream at init and L^(-3/2) per step; summed over the L blocks "
                            "L^-1 at init and at most L^(-1/2) per step: at most L^(-1/2) of the trained stream, "
                            "vanishing on the ray depth=1")
    assert attn.fix == ("let the engine derive the factor of 'res_attn' (scale=None in Graph.residual), or fix one at "
                        "which each block's change is Theta(1/L) of the stream's (the depth budget)")
    tied = _fading(deep_transformer(branch_scale=Mono.of(depth=Fraction(-3, 2)), tied_depth=True),
                   sizes={"d_model": 16})
    assert [f.scaling for f in tied] == [
        "per block L^(-3/2) of the stream at init and L^(-3/2) per step; summed over the L blocks L^(-1/2) at init "
        "and at most L^(-1/2) per step: at most L^(-1/2) of the trained stream, vanishing on the ray depth=1"] * 2


def test_blocks_fading_with_width():
    """A residual MLP stack with the fixed factor n^-1 L^-1: the depth sums are those of the derived alpha = 1, but each
    block's write is n^-1 smaller, so the blocks together are n^-1 of the trained stream: reported on the width ray."""
    (found,) = _fading(prenorm_mlp_stack(branch_scale=Mono.of(width=-1, depth=-1)))
    assert found.params == ("W_a", "W_b")
    assert found.reason == "the L blocks of residual 'res' (branch 'W_b') vanish from the trained stream 'stream'"
    assert found.scaling == ("per block L^-1 n^-1 of the stream at init and L^-1 n^-1 per step; summed over the L "
                             "blocks L^(-1/2) n^-1 at init and at most n^-1 per step: at most n^-1 of the trained "
                             "stream, vanishing on the ray width=1")


@pytest.mark.parametrize("branch_scale", [None, Mono(), Mono.of(depth=Fraction(-1, 2))])
def test_blocks_kept_in_the_trained_stream(branch_scale):
    """Silent where the blocks make up a Theta(1) part of the trained stream: the derived factor L^-1 (its init share
    L^-1/2 vanishes by design, the updates sum to Theta(1)), a fixed factor 1 (the engine shrinks each branch to L^-1)
    and alpha = 1/2 imposed (the init sum alone is Theta(1))."""
    assert _fading(deep_transformer(branch_scale=branch_scale), sizes={"d_model": 16}) == []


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
