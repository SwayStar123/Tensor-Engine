"""Zero and epsilon rules of the ops that divide (norm, normalised residual, normalised route) agree with their executed
divisor: an identically zero statistic over a floor is eps-set, over no floor 0 / 0 (no zero claimed), and a zero
branch over a nonzero stream is neither."""
import torch

from tensor_engine import Graph, Mono
from tensor_engine.onset import eps_dominated, zero_at_init
from tensor_engine.primitives import of
from tensor_engine.primitives.dependence import Step


def _residual(zero_stream: bool):
    g = Graph()
    d = g.dim("d", width=1)
    stream = g.stream(g.linear(g.input("x", d, encoding="dense"), d, "W_in"), "s", depth=Mono.of(depth=1))
    branch = g.linear(stream, d, "W_branch")
    g.loss(g.linear(g.residual(stream, branch, "res", normalized="step"), g.dim("out"), "head"))
    return g, ({"W_in"} if zero_stream else {"W_branch"})


def test_a_normalised_residual_is_eps_set_only_where_its_stream_is_zero():
    for zero_stream, dominated in ((False, False), (True, True)):
        g, zero = _residual(zero_stream)
        assert ("res" in eps_dominated(g, zero)) is dominated


def _norm(eps: float, entries: Mono | int):
    g = Graph()
    d = g.dim("d", base_size=entries) if isinstance(entries, int) else g.dim("d", **{"width": 1})
    x = g.linear(g.input("x", d, encoding="dense"), d, "W")
    g.loss(g.linear(g.norm(x, "n", gain=False, kind="layer", eps=eps), g.dim("out"), "head"))
    return g


def test_a_norm_of_a_zero_input_is_eps_set_only_over_a_floor():
    assert "n" in eps_dominated(_norm(1e-6, Mono()), {"W"})
    assert "n" not in eps_dominated(_norm(0.0, Mono()), {"W"})


def test_an_eps_free_one_entry_layer_norm_claims_no_zero():
    """x - mean(x) over one entry is 0, over an eps-free divisor 0 / 0: executed NaN, not the zero a floor gives."""
    for eps, zero in ((1e-6, True), (0.0, False)):
        _, zeros = zero_at_init(_norm(eps, 1))
        assert zeros["n"] is zero
        executed = torch.nn.functional.layer_norm(torch.randn(3, 1), (1,), eps=eps)
        assert bool((executed == 0).all()) is zero


def test_a_normalised_route_of_zero_scores_has_no_structural_zero():
    from tensor_engine.primitives.route import moe_block
    op = next(op for op in moe_block().ops if op.kind == "route")
    k, n, dm = 2, 4, 3
    for normalize, varies in ((True, True), (False, False)):        # 0 / 0 is no structural zero; 0 * v is
        op.attrs["normalize"] = normalize
        step = Step(op, None, [(k, n), (k, n, dm)], (k, dm), None,
                    [torch.zeros(k, n, dtype=torch.float64), torch.full((k, n, dm), float("nan"))], None, (None, None))
        assert bool(of(op).constants(op, step).isnan().all()) is varies
