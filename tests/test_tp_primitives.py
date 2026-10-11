"""The Tensor Programs limits of the frontier primitives (`Primitive.limit`) against finite-width execution.


Each case trains a graph that uses the primitives in the width limit (`tp.program.LimitModel`) and at finite widths
(`tp.finite`), under the engine's rules, and compares every tensor's RMS at every step (`tests/tp_checks.py`: converged
series only, tolerance from the number of independent entries). The limit of an op is a composition of series
operations (bilinear moments, smooth maps, fixed linear maps, a selection), so this checks the composition, the tape's
backward pass through it and the update rules acting on its parameters at once. The widths are two ratios of a base of
16-32 (the finite side), the particle count of the limit 32 per base unit.
"""
import ast
from pathlib import Path

import pytest
import torch

from tensor_engine import ADAM, MUON, SGD, derive_for, parameterize

from .tp_checks import limit_vs_finite
from .models import dropout_mlp
from .tp_models import grouped_heads, lerp_offset, shared_kv_attention

pytestmark = pytest.mark.slow


def data(batch=2, positions=8, vocab=16, dense=None, seed=0):
    gen = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, vocab, (batch, positions), generator=gen)
    targets = torch.randint(0, vocab if dense is None else dense, (batch, positions), generator=gen)
    inputs = None if dense is None else {"x": torch.randn(batch, positions, 16, generator=gen)}
    return tokens, targets, inputs


def assert_matches(cmp, ratio, names=None, at_least=3, issues=(), slack: float = 0.0):
    """No converged tensor differs from the limit by more than its sampling tolerance (+ ``slack``); enough tensors
    were compared."""
    assert len(cmp.errors(ratio, names)) >= at_least, "too few converged tensors compared"
    assert [(key, round(err, 3), round(tol + slack, 3)) for key, err, tol in cmp.errors(ratio, names)
            if abs(err) > tol + slack] == []
    assert [i for i in cmp.issues if not any(s in i for s in issues)] == []


def assert_converges(cmp, names=None):
    """The finite network approaches the limit with the width: the larger width's mean |error| over the tensors
    converged at both is no larger than the smaller one's (up to the sampling noise of a few entries)."""
    small, large = cmp.ratios[0], cmp.ratios[-1]
    both = {key: (a, b) for (key, a, _), (k2, b, _) in zip(cmp.errors(small, names), cmp.errors(large, names)) if key == k2}
    if both:
        mean = lambda i: sum(abs(v[i]) for v in both.values()) / len(both)      # noqa: E731
        assert mean(1) <= mean(0) + 0.03


def test_loss_limit_mse_objective_value_matches_finite_execution():
    from types import SimpleNamespace
    from tensor_engine import Graph
    from tensor_engine.primitives import of
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Layout, Node, Tape

    graph = Graph()
    d = graph.dim("d")
    prediction = graph.input("prediction", d, encoding="dense")
    target = graph.input("target", d, encoding="dense")
    op = graph.loss(prediction, kind="mse", target=target).producer
    prediction_value = torch.tensor([[[1.0, 3.0]]], dtype=torch.float64)
    target_value = torch.tensor([[[2.0, -1.0]]], dtype=torch.float64)
    prediction_series = Series.of(prediction_value) + Series.of(torch.ones_like(prediction_value), -0.5)
    layout = Layout(graph, {"d": 2}, 1)
    model = SimpleNamespace(tape=Tape(layout), dtype=torch.float64)
    nodes = [Node(prediction_series, ("B", "P", d), prediction_value.shape),
             Node(Series.of(target_value), ("B", "P", d), target_value.shape)]
    actual = of(op).limit(op, model, nodes, 0, "loss").value
    for ratio in (1.0, 4.0):
        value = prediction_value + torch.ones_like(prediction_value) / ratio ** 0.5
        expected = torch.nn.functional.mse_loss(value, target_value).item()
        total = sum(term.coef * ratio ** float(exp) for exp, term in actual.terms.items())
        assert total.item() == pytest.approx(expected)


# ----- one primitive per case: the repo's own conformance graphs, at small sizes ---------------------------------------

def test_sink_softmax_limit():
    from tensor_engine.primitives.sink_softmax import conformance_graph
    tokens, targets, inputs = data(positions=8, dense=8)
    base = {"feats": 16, "d": 16, "heads": 2, "head_dim": 8, "classes": 8}
    cmp = limit_vs_finite(conformance_graph(), ADAM, base, tokens, targets, 2, inputs=inputs)
    assert_matches(cmp, 32, at_least=6)
    assert_converges(cmp)


def test_mix_limit():
    from tensor_engine.primitives.mix import _conformance_graph
    tokens, targets, _ = data(positions=6)
    base = {"vocab": 16, "d": 16, "n": 4, "m": 16}
    cmp = limit_vs_finite(_conformance_graph(), ADAM, base, tokens, targets, 2)
    assert_matches(cmp, 32, names={"weights", "mix", "ln_y", "W_v"}, at_least=4)


def test_sinkhorn_limit():
    from tensor_engine.primitives.sinkhorn import _conformance_graph
    tokens, targets, _ = data(positions=6)
    base = {"vocab": 16, "d": 16, "n": 4, "m": 16}
    cmp = limit_vs_finite(_conformance_graph(), ADAM, base, tokens, targets, 2)
    assert_matches(cmp, 32, names={"B", "read", "ln_y", "W_v"}, at_least=4)


def test_shortconv_limit():
    from tensor_engine.primitives.shortconv import conformance_graph
    tokens, targets, inputs = data(positions=8, dense=8)
    base = {"in": 16, "d": 16, "kernel": 4, "out": 8}
    cmp = limit_vs_finite(conformance_graph(), ADAM, base, tokens, targets, 2, inputs=inputs)
    assert_matches(cmp, 32, at_least=4)


def test_hyper_residual_limit():
    """mHC: copies of the embedding in n streams, a sigmoid read, a sigmoid write and a Sinkhorn mixing per block, the
    streams collapsed by a mix: expand, mix, sinkhorn, hyper_residual and the stream machinery together. With zero static
    biases the streams stay identical copies and the first block's gates have an exactly zero gradient
    (`test_identical_stream_copies_give_the_first_read_gate_no_gradient`); Adam would normalise the finite network's rounding
    noise there into full steps, so both sides run with a damping of 1e-6 (far above rounding, far below the gradients)."""
    from tensor_engine.primitives.hyper_residual import conformance_graph
    tokens, targets, _ = data(positions=6)
    base = {"vocab": 16, "d": 16, "n": 4, "d_ff": 32}
    cmp = limit_vs_finite(conformance_graph(), ADAM, base, tokens, targets, 2, base_depth={"stream": 2}, eps=1e-6,
                          other={"depth": 1.0})
    assert_matches(cmp, 32, names={"res", "read", "collapse", "ln_f", "xh", "xf", "B", "head"}, at_least=8)


def test_identical_stream_copies_give_the_first_read_gate_no_gradient():
    """The first block of an mHC reads n identical copies of the embedding: whatever the gates, A X is (sum A) x, the
    read weights' gradient <g, x> is the same for every stream and, the mix feeding a normalisation (g orthogonal to its
    input), (sum A) <g, x> = 0: exactly zero. The limit has no first-layer gradient, the finite float32 network has
    rounding (1e-3 of the next block's gradient, whose streams the first write made generic)."""
    from tensor_engine.primitives.hyper_residual import conformance_graph
    from tensor_engine.tp.finite import finite_trace
    from tensor_engine.tp.program import LimitModel
    tokens, targets, _ = data(positions=6)
    base = {"vocab": 16, "d": 16, "n": 4, "d_ff": 32}
    graph = conformance_graph(random_biases=True)
    d = derive_for(graph, ADAM, init_independent_of=("depth",))
    rules = parameterize(d, ADAM)
    trace = LimitModel(graph, d, rules, ADAM, base, {"stream": 2}, {"depth": 1.0}, base_lr=0.02, virtual=32, sample=256,
                       seed=0, base_eps=None).train(tokens, targets, 1)
    fin = finite_trace(graph, d, rules, ADAM, base, {"width": 16.0, "depth": 1.0}, tokens, targets, 1,
                       base_depth={"stream": 2}, base_lr=0.02, base_eps=None, seed=0)
    from tensor_engine.onset import first_block_null
    null = first_block_null(graph)          # derived by the engine from the graph (`onset`): the read and mixing gates
    assert null == {"S_pre", "W_pre", "S_res", "W_res"}
    assert all((name, 0) not in trace.grads[0] for name in null) and ("S_pre", 1) in trace.grads[0]
    first, second = (float(fin["grads"][0][("S_pre", layer)].double().pow(2).mean().sqrt()) for layer in (0, 1))
    assert first < 1e-3 * second
    # (the limit's step-1 gradient of the first layer's read gate is not zero, 9e-5 at order r^0 where the finite network has
    # 1e-10: the backward pass differentiates at the leading-order inputs, which breaks the norm's radial identity at
    # lower orders; `docs/findings_log.md`)


def test_expand_over_growing_heads_limit():
    """A key and value shared by every query head (multi-query attention, width in the heads): the backward pass of
    `expand` sums over the growing axis of copies, a law of large numbers for an even gradient and a CLT fluctuation for
    one that is odd under a source (`Tape._summed`)."""
    tokens, targets, _ = data(batch=4, positions=8)
    base = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8}
    # eight particles per base unit, so the limit's sum over the heads is rescaled (r = 16, 64 times the base) rather than
    # equal to the finite sum by coincidence; the gradient of the shared value is the row the backward sum decides
    cmp = limit_vs_finite(shared_kv_attention(), SGD, base, tokens, targets, 1, ratios=(16, 64), virtual=8,
                          limit_seeds=3, finite_seeds=4, gradients=True)
    assert_matches(cmp, 64, at_least=2, slack=0.1)
    # without the sum's factor the shared value's gradient is 59% off at r = 16, with it 13% (tolerance 14%)
    errors = cmp.errors(16, {"grad W_v"})
    assert errors and all(abs(err) <= tol + 0.1 for _, err, tol in errors)


def test_expand_repeating_a_fixed_kv_dim_sums_the_gradient_over_the_growing_heads():
    """GQA with a fixed number of kv heads: the query heads (growing) repeat the one kv head, so the shared key's and value's
    gradient is a sum over the growing repetition. Without that sum the limit's gradient falls like r^-1 against the finite
    network's r^-1/2 (2.7 times too small at r = 64)."""
    from .models import deep_transformer
    tokens, targets, _ = data(vocab=16, positions=6)
    base = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32, "kv_heads": 1}
    cmp = limit_vs_finite(deep_transformer(kv_groups=True), SGD, base, tokens, targets, 1, ratios=(16, 64), virtual=8,
                          base_depth={"stream": 2}, limit_seeds=3, finite_seeds=4, gradients=True, lr=0.05)
    errors = cmp.errors(64, {"grad W_k", "grad W_v"})
    assert len(errors) >= 3 and all(abs(err) <= tol + 0.15 for _, err, tol in errors)


def test_delta_rule_limit():
    """The scan unrolled into series operations: a short memory of T = 6 positions, q and k L2-normalised over the
    growing key dim, a sigmoid write strength and a per-channel bounded decay."""
    from tensor_engine.primitives.delta_rule import conformance_graph
    tokens, targets, inputs = data(positions=6, dense=8)
    base = {"in": 16, "d": 16, "heads": 2, "dk": 8, "dv": 8, "hv": 16, "out": 8}
    cmp = limit_vs_finite(conformance_graph(), ADAM, base, tokens, targets, 2, inputs=inputs, limit_seeds=6,
                          finite_seeds=8)
    # the read's entries share their few scalar scores (positions x heads of them): its sampling error is that of those
    # (a step-2 error of 7% at six and eight seeds, 6-38% at two and three, over seeds and particle counts)
    assert_matches(cmp, 32, names={"o", "merge", "beta", "decay", "q", "k"}, at_least=4, slack=0.12)


def test_compressed_attention_limit():
    """Window and top-k key masks, block softmax pooling, a joint softmax over two key sets and an explicitly frozen
    selector (stop_gradient, concat, keymask, pool, softmax, attend together)."""
    from tensor_engine.primitives.keymask import conformance_graph
    tokens, targets, inputs = data(positions=8, dense=8)
    base = {"feats": 16, "d": 16, "heads": 4, "head_dim": 8, "index_dim": 8, "block": 2, "classes": 8}
    cmp = limit_vs_finite(conformance_graph(train_selector=False), ADAM, base, tokens, targets, 1, inputs=inputs)
    assert_matches(cmp, 32, names={"near", "far", "scores", "probs", "attended", "values", "kv_pooled", "scores_near",
                                   "scores_far"}, at_least=8)


def test_attnres_limit():
    """Block AttnRes: depth_stack, depth_push and zero-initialised depth_read queries that learn."""
    from tensor_engine.primitives.depth_read import attnres_graph
    tokens, targets, _ = data(positions=6)
    base = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}
    cmp = limit_vs_finite(attnres_graph(layers=1), ADAM, base, tokens, targets, 2, base_depth={"stack": 2},
                          other={"depth": 1.0})
    assert_matches(cmp, 32, names={"read_attn0", "read_mlp0", "read_out", "push", "sum_mlp0", "attn0", "ln_f"},
                   at_least=8)


@pytest.mark.parametrize("case", ["attnres", "moe", "delta_rule"])
def test_gradients_match_finite_width(case):
    """The backward pass of the limit through depth reads, a top-k route and the unrolled delta rule: every converged
    gradient tensor (RMS over its entries) at r = 16 times the base, with eight particles per base unit so that the sums
    over growing dims are rescaled, against finite width (mean of four seeds)."""
    if case == "attnres":
        from tensor_engine.primitives.depth_read import attnres_graph
        tokens, targets, _ = data(positions=6)
        graph, base = attnres_graph(layers=1), {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}
        extra = {"base_depth": {"stack": 2}, "other": {"depth": 1.0}}
    elif case == "moe":
        from tensor_engine.primitives.route import moe_block
        tokens, targets, _ = data(positions=8)
        graph = moe_block("sqrt_softplus", shared_act="softplus")
        base, extra = {"vocab": 16, "d_model": 16, "ff": 16, "experts": 4, "topk": 2, "shared_ff": 16}, {}
    else:
        from tensor_engine.primitives.delta_rule import conformance_graph
        tokens, targets, inputs = data(positions=6, dense=8)
        graph, extra = conformance_graph(), {"inputs": inputs}
        base = {"in": 16, "d": 16, "heads": 2, "dk": 8, "dv": 8, "hv": 16, "out": 8}
    cmp = limit_vs_finite(graph, ADAM, base, tokens, targets, 1, ratios=(16,), virtual=8, limit_seeds=3, finite_seeds=4,
                          gradients=True, **extra)
    errors = [(k[1][0], round(e, 3), round(t + 0.1, 3)) for k, e, t in cmp.errors(16)
              if k[1][0].startswith("grad") and abs(e) > t + 0.1]
    assert errors == []
    # (the routed block has two gradient tensors that have converged at this ratio, the others three or more)
    assert len([1 for k, *_ in cmp.errors(16) if k[1][0].startswith("grad")]) >= (2 if case == "moe" else 3)


def test_lerp_and_offset_limits():
    """A learned per-channel interpolation (random weight, bilinear against the difference) and a fixed offset."""
    tokens, targets, _ = data(positions=6)
    cmp = limit_vs_finite(lerp_offset(), ADAM, {"vocab": 16, "d": 16}, tokens, targets, 2)
    assert_matches(cmp, 32, names={"skip", "shifted", "ln_f", "u"}, at_least=4, slack=0.05)


@pytest.mark.parametrize("per", ["coordinate", "example"])
def test_dropout_limit(per):
    """The mask is a fresh i.i.d. vector of the program every pass (per-example: one value per example): the
    network's RMS with the masks drawn, through training, against finite width. A per-example mask is a few random
    numbers (one per example), so its tolerance is the sampling error of that many."""
    gen = torch.Generator().manual_seed(0)
    batch = 128 if per == "example" else 4
    x = torch.randn(batch, 1, 8, generator=gen)
    tokens, targets = torch.zeros(batch, 1, dtype=torch.long), torch.randint(0, 4, (batch, 1), generator=gen)
    cmp = limit_vs_finite(dropout_mlp(p=0.3, per=per), ADAM, {"in": 8, "hidden": 16, "out": 4}, tokens, targets, 2,
                          inputs={"x": x}, finite_seeds=4, limit_seeds=3)
    assert_matches(cmp, 32, names={"h0", "drop0", "h1", "drop1"}, at_least=8, slack=0.15 if per == "example" else 0.05)


# ----- routing and stacks of matrices -----------------------------------------------------------------------------------

@pytest.mark.parametrize("optimizer", [ADAM, MUON], ids=["adam", "muon"])
def test_moe_limit(optimizer):
    """Top-k routing over grouped experts (a broadcast group, a batched group), a shared expert: the selection is made
    by the router's r^-1/2 fluctuation at init (every score ties to leading order)."""
    from tensor_engine.primitives.route import moe_block
    tokens, targets, _ = data(positions=8)
    base = {"vocab": 16, "d_model": 16, "ff": 16, "experts": 4, "topk": 2, "shared_ff": 16}
    cmp = limit_vs_finite(moe_block("sqrt_softplus", shared_act="softplus"), optimizer, base, tokens, targets, 2)
    # the routed sum picks k of N members per position: its sampling error is that of a few independent positions
    assert_matches(cmp, 32, names={"scores", "gate", "glu", "W_down", "routed", "moe", "res"}, at_least=8, slack=0.08)
    assert_converges(cmp)


@pytest.mark.parametrize("optimizer", [SGD, ADAM, MUON], ids=["sgd", "adam", "muon"])
def test_grouped_stack_limit(optimizer):
    """A stack of per-member matrices with a fixed number of members (each member a Gaussian matrix of the limit: its own
    gradient factors and update, per-member Muon), broadcast and batched."""
    from tensor_engine.primitives.grouped import grouped_block
    tokens, targets, _ = data(vocab=16, positions=8)
    base = {"vocab": 16, "d_model": 16, "heads": 3, "head_dim": 8, "merged": 24}
    cmp = limit_vs_finite(grouped_block(), optimizer, base, tokens, targets, 2, lr=0.05 if optimizer is SGD else 0.02)
    assert_matches(cmp, 32, at_least=6)


@pytest.mark.parametrize("optimizer", [SGD, ADAM, MUON], ids=["sgd", "adam", "muon"])
def test_grouped_heads_limit(optimizer):
    """Per-head matrices with the heads growing with the width (Kimi's per-head projections): a broadcast stack with a
    growing group is one Gaussian matrix with the group among its output dims (per-head Muon orthogonalises each member's
    block on its own, `Orthogonal.per_member`); a batched one is block-diagonal with fixed blocks, an explicit array of the
    limit."""
    tokens, targets, _ = data(positions=8)
    base = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "merged": 16}
    cmp = limit_vs_finite(grouped_heads(), optimizer, base, tokens, targets, 2, lr=0.05 if optimizer is SGD else 0.02)
    assert_matches(cmp, 32, at_least=4)


# ----- coverage: every registered primitive has a limit, and a value check against finite width ---------------------

# primitives whose limit is validated against finite width elsewhere or in the cases above: kind -> where
VALUE_CHECKED = {
    "linear": "tests/test_tp_limit.py", "bias": "tests/test_tp_limit.py", "act": "tests/test_tp_limit.py",
    "norm": "tests/test_tp_limit.py", "add": "tests/test_tp_limit.py", "gain": "tests/test_tp_limit.py",
    "mul": "tests/test_tp_limit.py", "scale": "tests/test_tp_limit.py", "rope": "tests/test_tp_limit.py",
    "stream": "tests/test_tp_limit.py", "reshape": "tests/test_tp_limit.py", "contract": "tests/test_tp_limit.py",
    "softmax": "tests/test_tp_limit.py", "attend": "tests/test_tp_limit.py", "residual": "tests/test_tp_limit.py",
    "sink_softmax": "test_sink_softmax_limit", "mix": "test_mix_limit", "sinkhorn": "test_sinkhorn_limit",
    "shortconv": "test_shortconv_limit", "hyper_residual": "test_hyper_residual_limit",
    "expand": "test_expand_over_growing_heads_limit", "delta_rule": "test_delta_rule_limit",
    "keymask": "test_compressed_attention_limit", "pool": "test_compressed_attention_limit",
    "concat": "test_compressed_attention_limit", "stop_gradient": "test_compressed_attention_limit",
    "depth_stack": "test_attnres_limit", "depth_push": "test_attnres_limit", "depth_read": "test_attnres_limit",
    "route": "test_moe_limit", "grouped": "test_grouped_stack_limit", "dropout": "test_dropout_limit",
    "lerp": "test_lerp_and_offset_limits", "offset": "test_lerp_and_offset_limits",
    "loss": ("test_loss_limit_mse_objective_value_matches_finite_execution",
             "test_loss_limit_cross_entropy_objective_value_matches_finite_execution"),
}
# primitives with no limit, with the reason (empty: every registered primitive has one)
NO_LIMIT: dict[str, str] = {
    "spatial_pool": "spatial pooling needs correlation-aware Tensor Program laws",
}


def test_every_primitive_has_a_limit_or_a_justified_exclusion():
    from tensor_engine.primitives import PRIMITIVES, Primitive
    has = {kind for kind, p in PRIMITIVES.items() if type(p).limit is not Primitive.limit}
    assert sorted(set(PRIMITIVES) - has - set(NO_LIMIT)) == []
    assert not set(NO_LIMIT) & has, "excluded, but it has a limit"
    assert all(len(reason) > 20 for reason in NO_LIMIT.values())


def test_every_primitive_limit_has_a_value_check():
    """A new primitive's limit is checked against finite width: name the test that does it."""
    from tensor_engine.primitives import PRIMITIVES
    assert sorted(set(PRIMITIVES) - set(VALUE_CHECKED) - set(NO_LIMIT)) == []
    assert sorted(set(VALUE_CHECKED) - set(PRIMITIVES)) == []
    for references in VALUE_CHECKED.values():
        for reference in references if isinstance(references, tuple) else (references,):
            path = Path(reference) if reference.endswith(".py") else Path(__file__)
            tests = {node.name for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
                     if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")}
            assert tests, f"{reference}: no tests exist"
            if not reference.endswith(".py"):
                assert reference in tests, f"coverage references nonexistent test {reference}"


def test_a_normalised_first_position_read_has_an_infinite_second_moment_gradient():
    """The delta rule's read at the first position is o_0 = beta (k_0 . q_0) v_0 for unit k, q: the scalar k . q has a density
    at zero, so the head-wise RMSNorm after it (gradient g / |o|) has E[1 / |o|^2] = infinity. The mean square of the gradient
    over n heads is then set by the smallest |o| (min |k . q| ~ 1 / n, so a single head contributes ~ n^2 / n) and grows
    like n^(1/2) instead of staying at the bulk's value; the median stays at it. This is why a second-moment (RMS) comparison of
    Kimi-style replicas shows a gradient that grows with width where the engine's bulk exponent (the median's) falls like
    r^-1/2, and why SGD on the projections that feed it saturates (`docs/findings_log.md`, finding on K3)."""
    gen = torch.Generator().manual_seed(0)
    rows = []
    for n in (10 ** 3, 10 ** 4, 10 ** 5):
        k = torch.nn.functional.normalize(torch.randn(n, 16, generator=gen, dtype=torch.double), dim=-1)
        q = torch.nn.functional.normalize(torch.randn(n, 16, generator=gen, dtype=torch.double), dim=-1)
        grad = ((k * q).sum(-1)).abs().reciprocal()           # |g_in| for unit g_out and |v| = 1: 1 / |o|
        rows.append((grad.pow(2).mean().sqrt().item(), grad.median().item()))
    assert rows[2][0] > 3 * rows[0][0]                        # the RMS grows with n
    assert rows[2][1] < 1.2 * rows[0][1]                      # the median does not


@pytest.mark.parametrize("vanishing", [False, True])
def test_loss_limit_cross_entropy_objective_value_matches_finite_execution(vanishing):
    from types import SimpleNamespace
    from tensor_engine import Graph
    from tensor_engine.primitives import of
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Layout, Node, Tape

    graph = Graph()
    d = graph.dim("d")
    prediction = graph.input("prediction", d, encoding="dense")
    op = graph.loss(prediction).producer
    value = torch.tensor([[[0.2, -0.4, 0.7], [-0.3, 0.6, 0.1]]], dtype=torch.float64)
    target = torch.tensor([[0, 2]])
    series = Series.of(value, -0.5 if vanishing else 0)
    model = SimpleNamespace(tape=Tape(Layout(graph, {"d": 3}, 1)), dtype=torch.float64,
                            objective_targets=target, objective_samples={})
    node = Node(series, ("B", "P", d), value.shape)
    actual = of(op).limit(op, model, [node], 0, "loss").value
    errors = []
    for ratio in (100.0, 400.0):
        logits = value / ratio ** 0.5 if vanishing else value
        expected = torch.nn.functional.cross_entropy(logits.flatten(0, 1), target.flatten()).item()
        total = sum(term.coef * ratio ** float(exp) for exp, term in actual.terms.items()).item()
        if vanishing:
            errors.append(abs(total - expected))
            assert total == pytest.approx(expected, abs=2e-5 / (ratio / 100) ** 1.5)
        else:
            assert total == pytest.approx(expected, abs=1e-14)
    if vanishing:
        assert errors[1] < errors[0] / 7



def test_value_coverage_gate_rejects_nonexistent_test(monkeypatch):
    monkeypatch.setitem(VALUE_CHECKED, "loss", "test_fabricated_objective_coverage")
    with pytest.raises(AssertionError, match="nonexistent test"):
        test_every_primitive_limit_has_a_value_check()


@pytest.mark.parametrize("kind", ["linear", "gain", "relu"])
@pytest.mark.parametrize("invalid_axes", [False, True])
def test_operations_after_position_selection_keep_execution_axes(kind, invalid_axes, monkeypatch):
    from tensor_engine.graph import Graph
    from tensor_engine.tp.program import LimitModel

    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    selected = graph.slice(x, x.dims, "selected", position_index=(1, 0))
    if kind == "linear":
        y = graph.linear(selected, d, "W")
    elif kind == "gain":
        y = graph.gain(selected, "scaled", (d,))
    else:
        y = graph.act(selected, "relu")
    graph.loss(y)
    derivation = derive_for(graph, ADAM)
    model = LimitModel(graph, derivation, parameterize(derivation, ADAM), ADAM, {"d": 3}, virtual=2)
    model.objective_targets = torch.zeros(2, dtype=torch.long)
    if invalid_axes:
        axes = model.act_axes
        monkeypatch.setattr(model, "act_axes", lambda tensor: ("B", "P", d) if tensor is y else axes(tensor))
        with pytest.raises(ValueError, match=f"{y.producer.kind} .*3 axis labels for execution rank 2"):
            model.forward(torch.zeros(2, 4, dtype=torch.long), inputs={"x": torch.randn(2, 4, 3)})
        return
    values = model.forward(torch.zeros(2, 4, dtype=torch.long), inputs={"x": torch.randn(2, 4, 3)})
    node = values[(y.name, 0)]
    assert node.shape == (2, 3)
    assert node.axes == ("B", d)
