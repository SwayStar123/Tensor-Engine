"""A select's bounds are stored once, exactly (`Reshape.slice`): certification (`Reshape.read_region`,
`noncancellation`) and execution (`Reshape.run`) round the same numbers. A float bound whose float product with the
extent rounds otherwise than its exact value (0.1 * 5 = 0.5 in float, banker's rounding to 0; exactly 0.5000...03,
to 1) must not split them: on a fixed extent of 5 the certified disjoint reads of h would execute overlapping."""
from fractions import Fraction as F

import pytest
import torch

from tensor_engine import ADAM, Graph, derive_for
from tensor_engine.claims import NONCANCEL_DISJOINT_SUPPORT
from tensor_engine.noncancellation import Certificate
from tensor_engine.parameterization import parameterize
from tensor_engine.primitives import of
from tensor_engine.torch_model import GraphModel, Shape

SUPPORT = Certificate("disjoint support", NONCANCEL_DISJOINT_SUPPORT)
Q = F(0.1)                  # the exact binary float 0.1: A's stop, B's start given as the float 0.1
SIZES = {"in": 6, "k": 5, "four": 4, "one": 1, "f": 4, "out_a": 3, "out_c": 3}


def three_reads(b_rows: str, b_stop: float) -> Graph:
    """h = W x of dims (k, f), k fixed at 5: A reads its rows [0, Q), B rows [0.1, ``b_stop``) into ``b_rows`` ("k" or
    "four"), C row [0, 1/5) of B; A and C each through a readout."""
    g = Graph()
    k, f, one = g.dim("k", base_size=5), g.dim("f", width=1), g.dim("one", base_size=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), (k, f), "h")
    a = g.slice(h, (one, f), "a", select={0: (0, Q)})
    b = g.slice(h, (k if b_rows == "k" else g.dim(b_rows, base_size=4), f), "b", select={0: (0.1, b_stop)})
    c = g.slice(b, (one, f), "c", select={0: (0, F(1, 5))})
    for name, part in (("a", a), ("c", c)):
        g.loss(g.linear(part, g.dim(f"out_{name}"), f"y_{name}"))
    return g


def executed(g: Graph, width: int) -> dict:
    """Each executed op's output and inputs at ``width`` (`GraphModel.tape`), keyed by output name."""
    torch.manual_seed(width)
    d = derive_for(g, ADAM)
    model = GraphModel(g, d, parameterize(d, ADAM), Shape(SIZES, {"width": width}, {}))
    model.double()
    model.tape = []
    model(None, inputs={"x": torch.randn(2, 3, SIZES["in"], dtype=torch.float64)})
    return {op.output.name: (op, xs, out) for op, _, xs, out in model.tape}


def test_bounds_are_stored_exact():
    """The float 0.1 is stored as its exact value, the number both certification and execution read."""
    b = three_reads("four", 0.9).tensors["b"].producer
    assert b.attrs["select"] == {0: (Q, F(0.9))}
    assert all(type(end) is F for end in b.attrs["select"][0])


@pytest.mark.parametrize("width", [1, 2])
def test_certified_reads_execute_disjoint(width):
    """B = [0.1, 0.9) of 5 rows executes rows [1, 5) (exact bounds), not [0, 4) (float products, banker's rounding):
    A (row 0) and C (B's row 0, h's row 1) are certified apart, and opposite gradients through them do not cancel at
    h, each sent only inside its certified region."""
    g = three_reads("four", 0.9)
    assert derive_for(g, ADAM).noncancelled[("grad", "h")] == SUPPORT
    tape = executed(g, width)
    h = tape["a"][1][0]
    seed = torch.randn_like(tape["a"][2])
    sent = [torch.autograd.grad(tape[name][2], h, s, retain_graph=True)[0] for name, s in (("a", seed), ("c", -seed))]
    assert all(bool(part.ne(0).any()) for part in sent)
    assert bool((sent[0] + sent[1]).ne(0).any()), "A and C cancel at h while h is certified"
    for read, part in zip(("a", "b"), sent):          # C reaches h through B
        op = tape[read][0]
        lo, hi = of(op).read_region(op, 0)[-2]
        rows = part.ne(0).any(dim=-1).any(dim=(0, 1)).nonzero().flatten().tolist()
        assert rows and round(lo * 5) <= min(rows) and max(rows) < round(hi * 5), f"{read} sends h rows {rows}"


def test_the_executor_reads_the_certified_rows():
    """The reviewer's repro: B = [0.1, 1) of 5 rows keeps 4 (exact bounds), so it cannot regroup into k's 5; with
    float products it read all 5 and C re-read A's row, cancelling A under h's certificate."""
    g = three_reads("k", 1)
    with pytest.raises(ValueError, match="sliced feature reshape requires"):
        executed(g, 1)
