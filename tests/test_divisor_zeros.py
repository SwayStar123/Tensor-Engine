"""Zero and epsilon rules of the ops that divide (norm, normalised residual, normalised route) agree with their executed
divisor: an identically zero statistic over a floor is eps-set, over no floor 0 / 0 (no zero claimed), a zero branch
over a nonzero stream is neither, and a sum of scores not certified positive may vanish."""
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


def test_an_eps_free_one_entry_layer_norm_has_no_constant_zero_entry():
    """The per-entry constants path agrees with `forward_zero`: 0 / 0 without a floor, the eps-set 0 over one."""
    for eps, zero in ((1e-6, True), (0.0, False)):
        g = _norm(eps, 1)
        op = next(op for op in g.ops if op.kind == "norm")
        step = Step(op, None, [(3, 1)], (3, 1), None, [torch.full((3, 1), float("nan"))], None, (None,))
        assert bool((of(op).constants(op, step) == 0).all()) is zero


def _route(router: str):
    from tensor_engine.primitives.route import moe_block
    return next(op for op in moe_block(router=router).ops if op.kind == "route")


def test_a_normalised_route_over_unsigned_scores_claims_no_zero():
    """Selected scores (1, -1) sum to zero: zero values give 0 / 0 when executed, so neither `forward_zero` nor the
    per-entry constants claim a zero, nor over merely nonnegative scores (a relu's, an underflowed sigmoid's, all zero at
    the selection); scores certified positive (`entry_floor`) never sum to zero and keep the claim."""
    from tensor_engine import torch_ops
    executed = torch_ops.route(torch.tensor([[1.0, -1.0]]), torch.zeros(1, 2, 3), 2, normalize=True)
    assert bool(executed.isnan().all())
    for router, claimed in (("tanh", False), ("sigmoid", False), ("bounded_decay", True)):
        op = _route(router)
        assert of(op).forward_zero(op, [False, True], None) is claimed
        step = Step(op, None, [(1, 2), (1, 2, 3)], (1, 3), None,
                    [torch.tensor([[1.0, -1.0]], dtype=torch.float64), torch.zeros(1, 2, 3, dtype=torch.float64)],
                    None, (None, None))
        assert bool((of(op).constants(op, step) == 0).all()) is claimed


def test_a_normalised_route_of_zero_scores_has_no_structural_zero():
    from tensor_engine.primitives.route import moe_block
    op = next(op for op in moe_block().ops if op.kind == "route")
    k, n, dm = 2, 4, 3
    for normalize, varies in ((True, True), (False, False)):        # 0 / 0 is no structural zero; 0 * v is
        op.attrs["normalize"] = normalize
        step = Step(op, None, [(k, n), (k, n, dm)], (k, dm), None,
                    [torch.zeros(k, n, dtype=torch.float64), torch.full((k, n, dm), float("nan"))], None, (None, None))
        assert bool(of(op).constants(op, step).isnan().all()) is varies
