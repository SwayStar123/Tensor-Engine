"""The product scale certificates (`backward_scale`, P60b, P60c): which uses' W0^T g (and, from the shape, W0 x) read
at the CLT exponent, at init and in training, and what stays stated where not. The executed checks run the shipped
GraphModel path (`validate`)."""
import math
from functools import cache
from unittest import mock

import numpy as np
import pytest

from tensor_engine import ADAM, Graph, Mono, derive, derive_for, parameterize
from tensor_engine.objectives import CROSS_ENTROPY, MSE, Objective
from tensor_engine.assumptions import (PRODUCT_SCALE_COEFFICIENT, RANDOM_BACKWARD_INDEPENDENCE,
                                       TOKEN_PULLBACK, TRAINED_RANDOM_BACKWARD_INDEPENDENCE, Assumptions, Decision)
from tensor_engine.backward_scale import Budget, band, budgets, width_threshold
from tensor_engine.graph import Count, Reduction
from tensor_engine.calculus import Chain, Elementwise, Identity, Sphere
from tensor_engine.relative import LAMB

USES = 4                    # each linear's per-step uses at the base build (batch x positions)


def chain(width: int = 256, out: int = 16, uses=None, base_uses: int | None = USES) -> Graph:
    """x -> V -> tanh -> W (square, internal) -> tanh -> R (tall: a fixed readout below the width): V's gradient passes
    W^T g and R^T g, W's only R^T g."""
    g = Graph()
    d_in, n, o = g.dim("in", base_size=8), g.dim("hidden", width=1, base_size=width), g.dim("out", base_size=out)
    h = g.act(g.linear(g.input("x", d_in, encoding="dense"), n, "V", base_uses=USES), "tanh", "a")
    h = g.act(g.linear(h, n, "W", base_uses=base_uses, uses=uses), "tanh", "h")
    g.loss(g.linear(h, o, "R", base_uses=USES))
    return g


def regimes(d) -> dict[str, set[str]]:
    read = {RANDOM_BACKWARD_INDEPENDENCE, TRAINED_RANDOM_BACKWARD_INDEPENDENCE, PRODUCT_SCALE_COEFFICIENT, TOKEN_PULLBACK}
    return {name: {s.name for s in found if s in read} for name, found in d.param_stated.items()}


def decided(d, regime) -> dict[Decision, str]:
    return {o.outcome: o.reason for o in d.decided if o.name == regime.name}


def reason(graph, steps=3, **kwargs) -> str:
    """W's certificate in training at ``steps``, under an optimizer reading no weight other than through products."""
    found = budgets(graph, Assumptions(steps=steps, weight_reads=(), **kwargs))["W"]
    return ("certified: " if found.certified else "") + found.reason


@cache
def _three_steps():
    return derive_for(chain(), ADAM, Assumptions(steps=3))


def test_a_square_source_within_its_query_budget_is_certified_in_training():
    """Q = 4 uses x (3 + 1) snapshots = 16 queries, d* = 256 >= 4Q - 2 = 62: W's trained backward reads at the CLT
    exponent, so V rests on its coefficient alone; R is tall (16 / 256), certified at any Q, its own backward row on
    the coefficient too."""
    d = _three_steps()
    assert regimes(d) == {"V": {PRODUCT_SCALE_COEFFICIENT.name}, "W": {PRODUCT_SCALE_COEFFICIENT.name},
                          "R": {PRODUCT_SCALE_COEFFICIENT.name}}
    assert TRAINED_RANDOM_BACKWARD_INDEPENDENCE not in d.stated
    reasons = decided(d, TRAINED_RANDOM_BACKWARD_INDEPENDENCE)
    assert set(reasons) == {Decision.DERIVED}
    assert "W at W: Q = 4 uses per step x 4 snapshot(s) = 16, d* = 256 >= 4Q - 2 = 62" in reasons[Decision.DERIVED]
    assert "R at R: tall, fan_out / fan_in = 16/256" in reasons[Decision.DERIVED]


@pytest.mark.parametrize("steps, why", [(100, "W at W: query budget exceeded, Q = 4 uses per step x 101 snapshot(s) "
                                               "= 404: d* = 256 < 4Q - 2 = 1614"),
                                        (None, "W at W: no horizon stated")])
def test_a_source_past_or_without_its_query_budget_stays_stated(steps, why):
    """Past the budget (or with no horizon stated) W's trained reading stays stated on V and on W (its own backward
    row reads it), with its reason; R's tall certificate needs no count."""
    d = derive_for(chain(), ADAM, Assumptions(steps=steps))
    assert regimes(d)["V"] == {TRAINED_RANDOM_BACKWARD_INDEPENDENCE.name, PRODUCT_SCALE_COEFFICIENT.name}
    assert regimes(d)["W"] == {TRAINED_RANDOM_BACKWARD_INDEPENDENCE.name, PRODUCT_SCALE_COEFFICIENT.name}
    reasons = decided(d, TRAINED_RANDOM_BACKWARD_INDEPENDENCE)
    assert reasons[Decision.UNDECIDED].startswith(why)
    assert "R at R: tall" in reasons[Decision.DERIVED]


def test_the_init_reading_is_certified_at_one_snapshot_without_a_horizon():
    """At init Q is one pass's uses (4), whatever the run's horizon: d* = 256 >= 14; at d* = 8 it is not, nor per
    token (its loss law is undeclared)."""
    d = derive_for(chain(), ADAM, Assumptions(gradient_scale="init"))
    assert RANDOM_BACKWARD_INDEPENDENCE not in d.stated
    assert "W at W: Q = 4 uses per step x 1 snapshot(s) = 4, d* = 256 >= 4Q - 2 = 14" in decided(
        d, RANDOM_BACKWARD_INDEPENDENCE)[Decision.DERIVED]
    narrow = derive_for(chain(width=8, out=4), ADAM, Assumptions(gradient_scale="init"))
    assert ("query budget exceeded, Q = 4 uses per step x 1 snapshot(s) = 4: d* = 8 < 4Q - 2 = 14; per token: loss R's "
            "objective law is undeclared") in decided(narrow, RANDOM_BACKWARD_INDEPENDENCE)[Decision.UNDECIDED]
    assert RANDOM_BACKWARD_INDEPENDENCE in narrow.param_stated["V"]


@pytest.mark.parametrize("optimizer, why", [
    (Sphere(ADAM), "W at W: a constraint projects or retracts it"),
    (LAMB, "W at W: its step is a multiple of its own scale"),
    (Chain(Elementwise(), "adam_l2", gradient_coupled_l2=True), "W at W: L2 coupled into a step not linear"),
], ids=["sphere", "lamb", "adam_coupled_l2"])
def test_a_step_reading_the_weight_other_than_through_products_is_not_certified(optimizer, why):
    """Negative control: a retraction, a trust ratio or L2 inside Adam reads W0 entrywise, outside the query class (W_t
    is not c W0 + Delta): the tall R is not certified either."""
    d = derive_for(chain(), optimizer, Assumptions(steps=3))
    reasons = decided(d, TRAINED_RANDOM_BACKWARD_INDEPENDENCE)
    assert why in reasons[Decision.UNDECIDED] and why.replace("W at W", "R at R") in reasons[Decision.UNDECIDED]
    assert Decision.DERIVED not in reasons
    assert TRAINED_RANDOM_BACKWARD_INDEPENDENCE in d.param_stated["V"]


def test_a_query_count_growing_with_the_batch_is_not_certified():
    """Uses per step carrying a batch exponent (`geometry.uses`) lose the width-free constant."""
    assert reason(chain(uses=Mono.of(batch=1))).startswith("W at W: query budget exceeded: its queries grow along batch")


def test_a_zero_init_parameter_is_not_a_certified_random_source():
    """`derive`'s zero set reaches the decision: a zero-init W has no product to certify."""
    for d in (derive(chain(), Assumptions(steps=3), init={"W": "zero"}),
              derive_for(chain(), ADAM, Assumptions(steps=3), init={"W": "zero"})):
        assert not any("W at W" in o.reason for o in d.decided)


def test_the_certified_records_name_the_gaussian_draw_the_init_law_restates():
    from tensor_engine.init_law import InitLaw, stated
    d = _three_steps()
    assert "init_law.stated" in decided(d, TRAINED_RANDOM_BACKWARD_INDEPENDENCE)[Decision.DERIVED]
    assert {RANDOM_BACKWARD_INDEPENDENCE, TRAINED_RANDOM_BACKWARD_INDEPENDENCE} <= set(stated(InitLaw.UNIFORM, d.graph))


def test_l2_coupled_into_a_linear_step_keeps_product_access():
    """SGD on g + lambda W is (1 - lr lambda) W - lr g: W_t = c_t W0 + Delta_t, inside the query class."""
    d = derive_for(chain(), Chain(Identity(), "sgd_l2", gradient_coupled_l2=True), Assumptions(steps=3))
    assert Decision.UNDECIDED not in decided(d, TRAINED_RANDOM_BACKWARD_INDEPENDENCE)


def test_no_optimizer_leaves_a_trained_source_uncertified():
    """Without the optimizer's reads (a bare `derive`, or one given an optimizer, which skips `_for`) W_t may not be
    c W0 + Delta: not even the tall R is certified; `derive_for` is the positive control."""
    for d in (derive(chain(), Assumptions(steps=3)), derive(chain(), Assumptions(steps=3), optimizer=Sphere(ADAM))):
        reasons = decided(d, TRAINED_RANDOM_BACKWARD_INDEPENDENCE)
        assert "W at W: no optimizer" in reasons[Decision.UNDECIDED] and "R at R: no optimizer" in reasons[Decision.UNDECIDED]
        assert Decision.DERIVED not in reasons
    assert "R at R: tall" in decided(_three_steps(),
                                     TRAINED_RANDOM_BACKWARD_INDEPENDENCE)[Decision.DERIVED]


def _square(out=None, grows: bool = True) -> Graph:
    """x -> V -> tanh -> W -> tanh, W from ``hidden`` (64 at the base, growing with width if ``grows``) to the dim
    ``out(graph)`` builds (default hidden)."""
    g = Graph()
    n = g.dim("hidden", base_size=64, **({"width": 1} if grows else {}))
    m = n if out is None else out(g)
    h = g.act(g.linear(g.input("x", g.dim("in", base_size=8), encoding="dense"), n, "V", base_uses=USES), "tanh", "a")
    g.loss(g.act(g.linear(h, m, "W", base_uses=USES), "tanh", "h"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("graph, why", [
    (lambda: chain(uses=Mono.of(width=1)), "W at W: query budget exceeded: its queries grow along width"),
    (lambda: chain(base_uses=None), "W at W: its per-step uses at the base build are unknown"),
    (lambda: _square(lambda g: g.dim("wide", width=2, base_size=64)), "W at W: its aspect fan_out / fan_in grows"),
    (lambda: _square(lambda g: g.dim("head", width=1, heads=-1, base_size=64)), "W at W: a fan shrinks along heads"),
    (lambda: _square(grows=False), "W at W: d* grows along no axis"),
    (lambda: _square(lambda g: g.dim("narrow", base_size=16), grows=False), "W at W: d* grows along no axis"),
], ids=["growing_queries", "unknown_uses", "widening", "shrinking", "fixed_fans", "fixed_tall_fans"])
def test_structural_failures_are_not_certified(graph, why):
    """Queries growing with an axis lose the width-free constant; a growing aspect its upper one; a shrinking fan or
    fixed fans the width limit; unknown counts certify nothing."""
    assert reason(graph()).startswith(why)


def test_unknown_sizes_detached_and_non_gaussian_sources_are_not_certified():
    g = Graph()
    n = g.dim("hidden", width=1)
    g.loss(g.linear(g.act(g.linear(g.input("x", n, encoding="dense"), n, "V"), "tanh", "a"), n, "W"), CROSS_ENTROPY)
    assert reason(g) == "W: its fans at the base build are unknown"
    detached = chain()
    next(op for op in detached.ops if op.output.name == "W").attrs["parameter_detached"] = True     # as `trace` marks
    assert reason(detached).startswith("W at W: a detached use (W)")
    pretrained = chain()
    pretrained.freeze("W", pretrained=True)
    assert reason(pretrained) == "W: its init is not a Gaussian draw"


def test_each_use_is_certified_in_its_own_orientation():
    """W (64 -> 16) is tall where applied, so its backward is certified for every g, and applied transposed at Wt, whose
    backward W g is not (W^T has a kernel); Q counts both uses."""
    g = Graph()
    n, o = g.dim("hidden", width=1, base_size=64), g.dim("out", base_size=16)
    h = g.act(g.linear(g.input("x", g.dim("in", base_size=8), encoding="dense"), n, "V", base_uses=USES), "tanh", "a")
    y = g.act(g.linear(h, o, "W", base_uses=USES), "tanh", "y")
    g.loss(g.act(g.linear(y, n, "Wt", shared="W", parameter_transpose=True, base_uses=USES), "tanh", "h"),
           CROSS_ENTROPY)
    found = budgets(g, Assumptions(steps=3, weight_reads=()))
    assert found["W"].certified and found["W"].reason.startswith("W at W: tall, fan_out / fan_in = 16/64")
    assert found["Wt"].reason == "W at Wt: its aspect fan_out / fan_in grows along width"


def test_a_broadcast_stack_is_tall_only_when_the_stacked_matrix_is():
    """A broadcast stack's backward sums its members' W_m^T g_m: the stacked (G k x d) matrix's transpose. Four 8 x 64
    members stack to 32 < 64. Four 32 x 64 members are wide at the base but eventually tall for fixed rows;
    if rows grow like the input they stay wide."""
    def stack(rows, power=0):
        g = Graph()
        n, group = g.dim("hidden", width=1, base_size=64), g.dim("experts", base_size=4)
        h = g.act(g.linear(g.input("x", g.dim("in", base_size=8), encoding="dense"), n, "V", base_uses=USES), "tanh",
                  "a")
        g.loss(g.act(g.grouped(h, group, g.dim("rows", width=power, base_size=rows), "W", base_uses=USES), "tanh", "h"))
        return g
    assert reason(stack(8)).startswith("certified: W at W: tall, fan_out / fan_in = 32/64")
    assert reason(stack(32)).startswith("certified: W at W: tall, fan_out / fan_in = 128/64")
    assert reason(stack(8, 1)).startswith("certified: W at W: tall, fan_out / fan_in = 32/64")
    assert reason(stack(32, 1)).startswith("W at W: query budget exceeded")


@pytest.mark.parametrize("steps", [-1, True, 2.5])
def test_the_horizon_is_a_nonnegative_integer(steps):
    with pytest.raises(ValueError, match="steps must be a nonnegative integer"):
        Assumptions(steps=steps)


def test_the_band_and_the_threshold():
    """P60c's sharp limit band against the referee's executed table (p60c.md 5a: rho = 1, Q = 4: 0.121 to 3.618;
    Q = 8: 0.0341 to 3.879; rho = 2, Q = 8: 0.0020), a closed form (p = 2, rho = 4: the 2 x 2 matrix [[1, 2], [2, 5]]
    has eigenvalues (6 -+ sqrt 32) / 2, upper end 7), the lower end below round-off at its bound (p = 200, rho = 4:
    about 10^-124), and P60b's d >= 2(F + B - 1)."""
    for p, aspect, low, high in ((4, 1.0, 0.121, 3.618), (8, 1.0, 0.0341, 3.879), (8, 2.0, 0.0020, None)):
        lower, upper = band(p, aspect)      # to the table's last digit
        assert abs(10 ** lower - low) <= 5e-5 if low < 0.1 else abs(10 ** lower - low) <= 5e-4
        assert high is None or abs(10 ** upper - high) <= 5e-4
    lower, upper = band(2, 4.0)
    assert 10 ** lower == pytest.approx((6 - math.sqrt(32)) / 2) and 10 ** upper == pytest.approx(7)
    assert -125 < band(200, 4.0)[0] < -124
    assert band(1, 2.0) == (0.0, math.log10(3))
    with pytest.raises(ValueError, match="tall"):
        band(4, 0.5)
    assert width_threshold(24) == 2 * (24 + 24 - 1)


TOKENS = 2 ** 18            # the release's per-step uses (batch x positions)
WIDE = 4096                 # the release's width at the base build


def separated(between=lambda g, h, n: h, tied: bool = False, width: int = WIDE, tokens: int = TOKENS,
              context: Mono = Mono(), uses: Mono | None = None, objective=CROSS_ENTROPY) -> Graph:
    """x -> V -> tanh -> W (square, ``width`` at the base, growing with width) -> ``between`` -> tanh -> R (tall),
    every use at ``tokens`` uses per step, so W is past its query budget (d* < 4Q - 2); ``context``: how the positions
    per example (and so each use's count) grow, ``uses`` W's count alone; ``tied``: W applied twice; ``objective``:
    the loss R's."""
    g = Graph(seq=context, positions=context, uses=context)
    n = g.dim("hidden", width=1, base_size=width)
    h = g.act(g.linear(g.input("x", g.dim("in", base_size=8), encoding="dense"), n, "V", base_uses=tokens), "tanh",
              "a")
    h = g.linear(h, n, "W", base_uses=tokens, uses=uses)
    if tied:
        h = g.linear(g.act(h, "tanh", "b"), n, "W2", shared="W", base_uses=tokens)
    g.loss(g.linear(g.act(between(g, h, n), "tanh", "h"), g.dim("out", base_size=16), "R", base_uses=tokens),
           objective)
    return g


INIT = Assumptions(gradient_scale="init")
EXCEEDED = "W at W: query budget exceeded, Q = 262144 uses per step x 1 snapshot(s) = 262144: d* = 4096 < 4Q - 2"
MIXES = "an op downstream reads a tensor it reaches off its own token (`separable.separable`)"


RELEASE = ("used once, no op downstream mixes tokens: per token, eps ≈ 0.177 within the declared monomial envelope "
           f"(Q = {TOKENS}, base eps 0.177; ln(3Q / delta) / fan at most its base value inside the envelope), "
           "within [1 - eps, (1 + eps)(1 + rho)] of the CLT size (rho = this build's fan-out / fan-in) "
           "and about [10^0.00, 10^0.30] in the width limit; Q at the base build's batch: a batch "
           "transfer at fixed width is not checked, eps grows like sqrt(log B / d*) (claims.PER_TOKEN_STEP0_BACKWARD)")


def test_a_use_once_before_token_separable_ops_is_certified_per_token_at_init():
    """Q = 2^18 >> d* = 4096: past the query budget, W's one use feeds only per-token ops, so its init backward is
    certified per token at the claim's eps there (band(1, 1)) and V's init reading rests on the coefficient; the
    decided record says so."""
    assert budgets(separated(), INIT)["W"].reason == "W at W: " + RELEASE
    d = derive_for(separated(), ADAM, INIT)
    assert RANDOM_BACKWARD_INDEPENDENCE not in d.stated
    assert {PRODUCT_SCALE_COEFFICIENT.name, TOKEN_PULLBACK.name} <= regimes(d)["V"]
    assert TOKEN_PULLBACK in parameterize(d, ADAM)["V"].assumes
    assert RANDOM_BACKWARD_INDEPENDENCE.name not in regimes(d)["V"]
    assert "W at W: " + RELEASE in decided(d, RANDOM_BACKWARD_INDEPENDENCE)[Decision.DERIVED]


@pytest.mark.parametrize("detached", [False, True])
def test_only_consumed_transposes_charge_token_pullbacks(detached):
    g = Graph()
    d = g.dim("hidden", width=1, base_size=256)
    x = g.linear(g.input("x", d, encoding="dense"), d, "first", base_uses=8192)
    if detached:
        branch = g.linear(g.stop_gradient(x, "cut"), d, "project", base_uses=8192)
        x = g.add(x, branch, "skip")
    g.loss(x, MSE)
    found = budgets(g, INIT)
    assert set(found) == ({"first", "project"} if detached else {"first"})
    assert all(b.certified and TOKEN_PULLBACK in b.premises for b in found.values())
    derived = derive_for(g, ADAM)
    assert TOKEN_PULLBACK not in derived.stated
    assert all(TOKEN_PULLBACK not in rs for rs in derived.op_stated.values())
    assert all(TOKEN_PULLBACK not in r.assumes for r in parameterize(derived, ADAM).values())


def test_a_budget_scans_once_and_only_for_viable_sources():
    from tensor_engine import core, separable

    for size, grants in [(64, 0), (256, 8)]:
        g = Graph()
        d = g.dim("hidden", width=1, base_size=size)
        x = g.input("x", d, encoding="dense")
        for i in range(8):
            x = g.linear(x, d, f"w{i}", base_uses=8192)
        g.loss(x, MSE)
        separable._decided.cache_clear()
        with mock.patch.object(separable, "own", wraps=separable.own) as own, mock.patch.object(
                core, "ask", wraps=core.ask) as ask:
            found = budgets(g, INIT)
        assert {use for use, b in found.items() if b.certified} == {f"w{i}" for i in range(grants)}
        assert [c.args[0] for c in own.call_args_list] == (g.ops if grants else [])
        assert sum(c.args[0].startswith("separable") for c in ask.call_args_list) == bool(grants)


def test_stream_feedback_is_indexed_without_rewalking_update_chains():
    from tensor_engine import separable
    g = Graph()
    d = g.dim("hidden", width=1, base_size=256)
    x = g.input("x", d, encoding="dense")
    h = start = g.stream(x, "start", depth=Mono.of(depth=1))
    for i in range(8):
        h = g.residual(h, x, f"r{i}", scale=Mono())
    g.scan(start, "mix", "sum", 1)
    with mock.patch.object(Graph, "stream_of", wraps=Graph.stream_of) as walk:
        _, downstream = separable.Batch(g).flags
    walk.assert_not_called()
    assert {name for name, flag in downstream.items() if flag} == {"mix"}


def test_the_last_block_of_a_decoder_is_certified_per_token_at_a_release_token_count():
    """Two pre-norm blocks at 64 x 4096 tokens per step (width 4096 at the base): the last block's attention output,
    MLP up and down projections feed only per-token ops (norms over features, gelu, residual adds, the head), every
    earlier use reaches an attention, which mixes positions."""
    from tensor_engine.model_zoo.models import transformer
    from tensor_engine.validate import at_measurement
    graph = transformer()
    base = {dim.name: WIDE for t in graph.tensors.values() for dim in t.dims}
    found = budgets(at_measurement(graph, base, {}, batch=64, seq=4096), INIT)
    assert {use for use, b in found.items() if b.certified} == {"W_o1", "W_up1", "W_down1", "unembed"}
    # A fixed vocabulary and growing width give a tall transpose in the limit even at a square base.
    assert found["unembed"].reason.startswith("unembed at unembed: tall, fan_out / fan_in = 4096/4096")
    assert found["W_up1"].reason == "W_up1 at W_up1: " + RELEASE
    assert found["W_q1"].reason.startswith("W_q1 at W_q1: query budget exceeded, Q = 262144")
    assert found["W_q1"].reason.endswith("; per token: " + MIXES)


def test_a_stream_block_feeds_back_into_every_later_layer():
    """A compact residual stream stands for its L layers: a block's output feeds the next layer's attention through the
    stream's feedback edges, so the representative block's MLP is not separable, while the head after the stream is."""
    from tensor_engine.model_zoo.models import deep_transformer
    from tensor_engine.separable import separable
    graph = deep_transformer()
    assert not separable(graph, "W_up") and not separable(graph, "W_down")
    assert separable(graph, "unembed")


@pytest.mark.parametrize("graph", [
    lambda: separated(lambda g, h, n: g.attend(g.softmax(g.contract(h, h, over=n, name="scores", scale=None),
                                                         "probs"), h, "attn")),
    lambda: separated(lambda g, h, n: g.norm(
        h, "bn", gain=False, over=Reduction.of(g, (Count(Mono.of(batch=1), "batch"), n), "bn", ((0, 2), 3)))),
    lambda: separated(lambda g, h, n: g.scan(h, "cumsum", "sum", 1)),
    lambda: separated(lambda g, h, n: g.shortconv(h, g.dim("kernel", base_size=3), "conv")),
], ids=["attention", "batch_norm", "scan", "shortconv"])
def test_an_op_mixing_tokens_downstream_keeps_the_query_budget(graph):
    """Attention (positions read as keys), a batch statistic, a scan and a short convolution over positions read W's
    output off its own token: the decider refuses through their index maps, so W keeps its failed query budget."""
    from tensor_engine.separable import separable
    g = graph()
    assert not separable(g, "W")
    result = budgets(g, INIT)["W"]
    # A batch-only ray fixes the fans: numerical coverage refuses before the scan.
    why = "the token band lacks a certified margin or growing fans on every scaling ray" if "batch" in g.scaling_axes else MIXES
    assert not result.certified and result.reason.startswith(EXCEEDED) and result.reason.endswith("; per token: " + why)


def test_a_delta_rule_downstream_is_not_token_separable():
    """The delta rule's read mixes positions: its key projection's output is not separable, its readout's is."""
    from tensor_engine.primitives.delta_rule import conformance_graph
    from tensor_engine.separable import separable
    assert not separable(conformance_graph(), "W_k") and separable(conformance_graph(), "W_out")


def test_a_tied_use_a_broadcast_prefix_and_the_trained_scale_are_not_certified_per_token():
    """W used twice (its second use reads the first's output at its own token: separable, but not used once); a use
    reading a prefix (two copies per token, each a product with W, read together downstream); the training scale,
    whose budget counts every step's queries."""
    tied = budgets(separated(tied=True), INIT)["W"].reason
    assert tied.startswith("W at W: query budget exceeded, Q = 524288") and tied.endswith("; per token: used 2 times "
                                                                                          "per layer")
    g = Graph()
    n, k = g.dim("hidden", width=1, base_size=WIDE), g.dim("copies", base_size=2)
    a = g.act(g.linear(g.input("x", g.dim("in", base_size=8), encoding="dense"), (k, n), "V", base_uses=TOKENS),
              "tanh", "a")
    y = g.reshape(g.linear(a, n, "W", over=(n,), base_uses=TOKENS), (g.dim("flat", width=1, base_size=2 * WIDE),),
                  "flat")
    g.loss(g.linear(g.act(y, "tanh", "h"), g.dim("out", base_size=16), "R", base_uses=TOKENS), CROSS_ENTROPY)
    prefix = budgets(g, INIT)["W"].reason
    assert prefix.startswith("W at W: query budget exceeded, Q = 524288") and prefix.endswith(
        "; per token: its use keeps a prefix of its input, read by several output entries")
    trained = budgets(separated(), Assumptions(steps=3, weight_reads=()))["W"].reason
    assert trained.startswith("W at W: query budget exceeded, Q = 262144 uses per step x 4 snapshot(s)")
    assert trained.endswith("; per token: its band holds at init only")


@pytest.mark.parametrize("objective, why", [
    (Objective(lambda y, t: y.softmax(0) - t, "sum", "mean", "mean"), "a supplied cotangent law, which can mix tokens"),
    (Objective(), "undeclared"),
], ids=["callable", "undeclared"])
def test_a_loss_law_not_declared_per_entry_is_not_certified_per_token(objective, why):
    """A supplied cotangent law sees the whole boundary (it may mix tokens, here a softmax over the batch), and an
    undeclared law states nothing: W keeps its failed query budget."""
    reason = budgets(separated(objective=objective), INIT)["W"].reason
    assert reason.startswith(EXCEEDED) and reason.endswith(f"; per token: loss R's objective law is {why}")


def test_a_narrow_base_build_or_tokens_outgrowing_the_fans_are_not_certified_per_token():
    """At a 64-wide base build Q = 2^18 tokens leave the family's eps above one, so the band bounds nothing; positions
    per example growing along a context axis the fans do not grow along outgrow them."""
    from tensor_engine.backward_scale import _family_eps
    family = _family_eps(math.log(3 * TOKENS * 10 ** 6), 64, 64)
    narrow = budgets(separated(width=64), INIT)["W"].reason
    assert family >= 1 and narrow.endswith(f"; per token: eps = {family:.2f} >= 1 from the base build up (n_in = 64, "
                                           "Q = 262144): the band bounds nothing there")
    grown = budgets(separated(context=Mono.of(context=1)), INIT)["W"].reason
    assert grown.startswith("W at W: query budget exceeded: its queries grow along context")
    assert grown.endswith("; per token: its tokens per example grow along context as context^1, faster than "
                          "ln(3Q / delta) = 27.39 times its fan-in's exponent 0: eps grows along it")


def test_the_family_condition_uses_a_conservative_log_lower_bound():
    """Positions per example growing as width^a with fans ~ width: ln(3Q / delta) / n stays at most its base value
    for a ≤ ln(3Q / delta) ≈ 27.39. The core uses 39 × .693 = 27.027, so 27.1 already refuses."""
    certified = budgets(separated(context=Mono.of(width=27)), INIT)["W"]
    assert certified.certified and certified.reason.endswith(RELEASE)
    from fractions import Fraction
    assert not budgets(separated(context=Mono.of(width=Fraction(271, 10))), INIT)["W"].certified
    refused = budgets(separated(context=Mono.of(width=28)), INIT)["W"].reason
    assert refused.endswith("; per token: its tokens per example grow along width as width^28, faster than "
                            "ln(3Q / delta) = 27.39 times its fan-in's exponent 1: eps grows along it")


@pytest.mark.parametrize("aspect", [2, 0.5], ids=["n_in_term", "n_out_term"])
@pytest.mark.parametrize("n, tokens", [(64, 2 ** 10), (1024, 2048), (WIDE, TOKENS)])
def test_the_family_eps_bounds_the_claims_eps_at_every_larger_build(n, tokens, aspect):
    """`_family_eps` against `PER_TOKEN_STEP0_BACKWARD.evaluate` from the base up (fans n x aspect n, both scaled by
    s): at u / n fixed at its base value (the envelope of every family `_outgrown` admits: u0 + a ln s <= u0 s), along
    the boundary power law Q ~ s^u0 and at a fixed Q. With n_out = 2 n_in the n_in deviation dominates and the claim's
    eps rises with s at fixed u / n, so the base eps alone does not bound the family; with n_out = n_in / 2 the n_out
    deviation dominates."""
    from tensor_engine.backward_scale import _family_eps
    from tensor_engine.claims import PER_TOKEN_STEP0_BACKWARD
    from tensor_engine.claims.transpose_bounds import per_token_u
    delta = 1e-6
    u = per_token_u(tokens, delta)
    n_out = int(aspect * n)
    family = _family_eps(u, n, n_out)

    def eps(s, q):
        return PER_TOKEN_STEP0_BACKWARD.evaluate(n_in=n * s, n_out=n_out * s, tokens=q, delta=delta)
    envelope = [eps(s, delta / 3 * math.exp(u * s)) for s in (1, 2, 4, 16)]
    assert all(e <= family for e in envelope)
    assert all(eps(s, q) <= family for s in (1, 2, 16, 1024, 2 ** 20) for q in (tokens * s ** u, tokens))
    if aspect > 1:
        assert envelope[-1] > envelope[0]
    else:
        # Both readings now round outward, not to the result of a nearest-rounded float expression.
        assert family == envelope[0]


def test_the_per_step_count_reads_the_steps_batch():
    """A trace whose step batch is 4 traced examples (`Graph.step_batch`): Q, in the query budget and per token, is
    the per-step count 4 x 2^16 = 2^18, not the traced 2^16; a step batch leaving a fractional count is refused."""
    from fractions import Fraction
    graph = separated(tokens=2 ** 16)
    graph.step_batch = Fraction(4)
    found = budgets(graph, INIT)["W"]
    assert found.certified and found.reason == "W at W: " + RELEASE
    trained = budgets(graph, Assumptions(steps=3, weight_reads=()))["W"].reason
    assert trained.startswith("W at W: query budget exceeded, Q = 262144 uses per step x 4 snapshot(s)")
    odd = separated(tokens=2 ** 16 + 1)
    odd.step_batch = Fraction(3, 2)
    assert budgets(odd, INIT)["W"] == Budget(False, "W: 65537 traced uses at the step's batch are 196611/2, not a "
                                                    "whole count")


def test_a_global_token_band_cannot_cover_a_batch_only_ray_with_fixed_fans():
    """The finite bound at the declared batch is not a family certificate."""
    found = budgets(separated(uses=Mono.of(batch=1)), INIT)["W"]
    assert not found.certified and "growing fans on every scaling ray" in found.reason


def test_a_grouped_depth_tied_or_detached_use_is_not_certified_per_token():
    """Each refusal branch of `_per_token` ahead of the decider, with its reason: a grouped (stacked) matrix, a matrix
    tied over a stream's layers (one use in the compact graph), a detached use."""
    from tensor_engine.model_zoo.models import deep_transformer
    from tensor_engine.validate import at_measurement
    g = Graph()
    n, group = g.dim("hidden", width=1, base_size=WIDE), g.dim("experts", base_size=4)
    h = g.act(g.linear(g.input("x", g.dim("in", base_size=8), encoding="dense"), n, "V", base_uses=TOKENS), "tanh",
              "a")
    g.loss(g.act(g.grouped(h, group, g.dim("rows", width=1, base_size=WIDE), "W", base_uses=TOKENS), "tanh", "h"),
           MSE)
    assert budgets(g, INIT)["W"].reason.endswith("; per token: a grouped matrix: its stack's members share tokens")
    tied = deep_transformer(tied_depth=True)
    base = {dim.name: WIDE for t in tied.tensors.values() for dim in t.dims}
    found = budgets(at_measurement(tied, base, {"stream": 2}, batch=64, seq=4096), INIT)["W_up"].reason
    assert found.endswith("; per token: depth-tied: one matrix read by every layer")
    detached = separated()
    detached.tensors["W"].producer.attrs["parameter_detached"] = True      # as `trace` marks
    assert budgets(detached, INIT)["W"].reason.endswith("; per token: a detached use")


def test_a_use_off_its_own_token_or_of_unknown_tokens_is_not_certified_per_token():
    """No shipped primitive applies a matrix off its own token (a convolution is refused earlier, `_refusal`), so the
    branch is reached through W's index map alone planted as unknown (`index_maps.unknown`); a use with no base count
    at the base build."""

    from tensor_engine.index_maps import unknown
    from tensor_engine.primitives import of
    graph = separated()
    linear = type(of(graph.tensors["W"].producer))
    shipped = linear.index_map
    with mock.patch.object(linear, "index_map",
                           lambda self, op: unknown(op) if op.output.name == "W" else shipped(self, op)):
        planted = budgets(graph, INIT)["W"].reason
    assert planted.endswith("; per token: its use reads its input off its own token")
    uncounted = separated()
    del uncounted.base_uses["W"]
    reason = budgets(uncounted, INIT)["W"].reason
    assert reason.startswith("W at W: its per-step uses at the base build are unknown")
    assert reason.endswith("; per token: its tokens per step at the base build are unknown")


def test_without_the_core_a_use_keeps_its_query_budget():
    """The decider's conservative fallback: not separable, so nothing is certified per token, and the reason says so."""

    from tensor_engine import core
    with mock.patch.object(core, "_LIB", None):
        found = budgets(separated(), INIT)
        assert not found["R"].certified
        within = budgets(chain(), INIT)["W"]
        assert not within.certified and "verified core is unavailable" in within.reason
        reason = found["W"].reason
    assert reason.startswith(EXCEEDED)
    assert reason.endswith("; per token: the verified core is unavailable, so token separability is not decided")


# ----- executed: the shipped path ---------------------------------------------------------------------------------

def _reuse_ratio(d: int, queries: int, rng) -> float:
    """||W0^T g||^2 / ||g||^2 for a frozen square Gaussian W0 (entries N(0, 1/d), CLT size 1) and g after
    ``queries`` - 1 reuses x_(t+1) = (I - W0 W0^T / 3) x_t, ``queries`` per orientation (P60b numerics (a), inside
    the query class)."""
    w = rng.standard_normal((d, d)) / math.sqrt(d)
    x = rng.standard_normal(d)
    for _ in range(queries - 1):
        x = x - w @ (w.T @ x) / 3
    return float(np.sum((w.T @ x) ** 2) / np.sum(x ** 2))


def test_the_scale_is_kept_where_certified_and_lost_where_the_budget_is_exceeded():
    """Negative control on the premise, at the counts `budgets` certifies and refuses for the square W (4 uses per
    step): at Q = 4 (steps 0, certified at every width) the reuse adversary's ratio is width-free (spread under 20% from
    d = 64 to 1024, at about 0.19); at Q = d / 2 (refused) it falls like 1 / Q, by over 8x as Q grows 16x."""
    rng = np.random.default_rng(0)
    widths = (64, 256, 1024)
    assert all(reason(chain(width=d), steps=0).startswith("certified") for d in widths)
    fixed = [np.mean([_reuse_ratio(d, USES, rng) for _ in range(16)]) for d in widths]
    assert max(fixed) / min(fixed) < 1.2 and min(fixed) > 10 ** band(USES, 1.0)[0]
    assert all("query budget exceeded" in reason(chain(width=d), steps=d // (2 * USES) - 1) for d in widths)
    grown = [np.mean([_reuse_ratio(d, d // 2, rng) for _ in range(4)]) for d in widths]
    assert grown[-1] < 0.01 and grown[0] / grown[-1] > 8


def test_certified_trained_gradients_conform_on_graphmodel():
    """Regression check through `validate.conformance` (GraphModel, Adam, 3 steps, widths 64-1024, batch 1 x 1
    position): the sources the gradients pass are certified (W_h1: Q = 1 x 4 = 4, d* = 32 >= 14 at the base build;
    W_out tall, 16 / 32; W_in's backward reaches only the data), so no random backward regime is stated, and the
    measured trained gradients match the derived exponents."""
    from tensor_engine.model_zoo.models import mlp
    from tensor_engine.validate import at_measurement, conformance, expected_quantities, measured, off
    graph, base = mlp(), {"in": 32, "hidden": 32, "out": 16}
    found = budgets(at_measurement(graph, base, {}, batch=1, seq=1), Assumptions(steps=3, weight_reads=()))
    assert {name for name, b in found.items() if b.certified} == {"W_h1", "W_out"}
    checks = conformance(graph, ADAM, "width", ratios=(2, 8, 32), base=base, batch=1, seq=1, seeds=14,
                         assumptions=Assumptions(steps=3), step=3)
    assert measured(checks) == expected_quantities(graph, first_pass=False)
    stated = {s for c in checks if c.quantity in ("grad", "param") for s in c.stated}
    assert PRODUCT_SCALE_COEFFICIENT in stated
    assert not stated & {TRAINED_RANDOM_BACKWARD_INDEPENDENCE, RANDOM_BACKWARD_INDEPENDENCE}
    assert off(checks, 0.15) == []


def test_a_nested_pretraining_solve_reads_its_backward_regimes_under_its_own_zero_set():
    """A tall Gaussian W after a trainable V on one branch, a pretrained head on the other, W zero-init outside: the
    head's pretraining solve draws W at random, so V's record there rests on W's product scale coefficient, as the same
    graph derived on its own (init-scale gradients) does."""

    from tensor_engine import solve
    from tensor_engine.assumptions import GradientScale

    def graph(pretrained):
        g = Graph()
        d_in, n, o = g.dim("in", base_size=8), g.dim("hidden", width=1, base_size=256), g.dim("out", base_size=16)
        a = g.act(g.linear(g.input("x", d_in, encoding="dense"), n, "V", base_uses=USES), "tanh", "a")
        g.loss(g.add(g.linear(a, o, "W", base_uses=USES), g.linear(a, o, "head", base_uses=USES), "y"))
        if pretrained:
            g.freeze("head", pretrained=True)
        return g
    assumptions = Assumptions(gradient_scale=GradientScale.INIT)
    exported = []
    export = solve._export_premises

    def recorded(d, sized):
        exported.append(d)
        return export(d, sized)
    with mock.patch.object(solve, "_export_premises", recorded):
        derive(graph(True), assumptions, init={"W": "zero"})
    nested = [d for d in exported if d.graph.params["head"].trainable]
    alone = derive(graph(False), assumptions)
    assert len(nested) == 1 and PRODUCT_SCALE_COEFFICIENT.name in regimes(alone)["V"]
    assert regimes(nested[0])["V"] == regimes(alone)["V"]


def test_eps_sizing_reads_its_own_zero_set_inside_another_scope():
    """`parameterize` sizing a training-scale derivation's eps inside a scope zeroing W: the init-scale pass still draws
    W at random, so V's regimes are those sized outside any scope."""
    from tensor_engine import provenance, solve

    g = Graph()
    d_in, n, o = g.dim("in", base_size=8), g.dim("hidden", width=1, base_size=256), g.dim("out", base_size=16)
    a = g.act(g.linear(g.input("x", d_in, encoding="dense"), n, "V", base_uses=USES), "tanh", "a")
    g.loss(g.add(g.linear(a, o, "W", base_uses=USES), g.linear(a, o, "head", base_uses=USES), "y"))
    d = derive(g, Assumptions())
    alone = solve.eps_sized_for(d, ADAM)
    with provenance.memoized({"W": "zero"}):
        inside = solve.eps_sized_for(d, ADAM)
    assert RANDOM_BACKWARD_INDEPENDENCE.name not in regimes(alone)["V"]
    assert regimes(inside)["V"] == regimes(alone)["V"]


def test_each_token_of_a_certified_use_lies_in_the_per_token_band_on_graphmodel():
    """`PER_TOKEN_STEP0_BACKWARD` on the shipped GraphModel at init, at the executed shape itself (base width 1024,
    Q = 4 x 512 = 2048 > n_in tokens), where the engine certifies W per token: one draw, every token's |W0^T g_q|^2
    (the gradient reaching W's input, read only by W) over its CLT size s^2 n_in |g_q|^2 lies in the claim's finite
    band at failure 10^-3. A scan over positions after W is refused at the same shape."""
    import torch
    import torch.nn.functional as F

    from tensor_engine import parameterize
    from tensor_engine.claims import PER_TOKEN_STEP0_BACKWARD
    from tensor_engine.torch_model import GraphModel, Shape
    batch, seq, n = 4, 512, 1024
    graph = separated(width=n, tokens=batch * seq)
    certified = budgets(graph, INIT)["W"]
    assert certified.certified and certified.reason.startswith("W at W: used once")
    mixed = budgets(separated(lambda g, h, _: g.scan(h, "cumsum", "sum", 1), width=n, tokens=batch * seq), INIT)["W"]
    assert not mixed.certified and mixed.reason.endswith("; per token: " + MIXES)
    d = derive_for(graph, ADAM, INIT)
    model = GraphModel(graph, d, parameterize(d, ADAM), Shape({"in": 8, "hidden": n, "out": 16}, {"width": 1},
                                                               {})).double()
    torch.manual_seed(0)
    (logits,), recorded = model(None, record=True, retain_grad=True,
                                inputs={"x": torch.randn(batch, seq, 8, dtype=torch.float64)})
    F.cross_entropy(logits.reshape(-1, 16), torch.randint(16, (batch * seq,))).backward()
    g, back = (recorded[name][0].grad.reshape(-1, n) for name in ("W", "a"))
    s = model.weight_std(graph.tensors["W"].producer)
    ratio = (back.pow(2).sum(-1) / (s ** 2 * n * g.pow(2).sum(-1))).numpy()
    eps = PER_TOKEN_STEP0_BACKWARD.evaluate(n_in=n, n_out=n, tokens=batch * seq, delta=1e-3)
    assert batch * seq > n and eps < 0.3
    assert 1 - eps <= ratio.min() and ratio.max() <= (1 + eps) * 2


def test_a_rounded_build_can_leave_the_finite_token_envelope():
    """The full powers predict 192√2 but the growing extent still rounds to one.
    This is not a finite certificate at every rounded intermediate build."""
    from fractions import Fraction
    from tensor_engine.claims import PER_TOKEN_STEP0_BACKWARD

    g = Graph(seq=Mono.of(width=10), uses=Mono.of(width=10))
    dims = (g.dim("fixed", base_size=192), g.dim("grow", base_size=1, width=Fraction(1, 2)))
    g.loss(g.linear(g.input("x", dims, encoding="dense"), dims, "map", base_uses=8192), CROSS_ENTROPY)
    found = budgets(g, INIT)["map"]
    assert found.certified and "within the declared monomial envelope" in found.reason
    n = 192 * round(math.sqrt(2))
    bounds = [PER_TOKEN_STEP0_BACKWARD.evaluate(n_in=n, n_out=n, tokens=8192 * r**10, delta=1e-6) for r in (1, 2)]
    assert bounds[0] < 1 < bounds[1]


def test_a_rounded_build_inside_the_envelope_needs_its_actual_aspect():
    """Both fans reach their monomials, but rounding up two output extents
    raises the ratio. An epsilon bound is not a bound on the aspect."""
    from fractions import Fraction
    g = Graph()
    d = g.dim("input", base_size=8192, width=1)
    fixed = g.dim("fixed", base_size=8192)
    a, b = (g.dim(name, base_size=1, width=Fraction(1, 2)) for name in ("a", "b"))
    g.loss(g.linear(g.input("x", d, encoding="dense"), (fixed, a, b), "map", base_uses=8192), CROSS_ENTROPY)
    found = budgets(g, INIT)["map"]
    n, m = 8192 * 3, 8192 * round(math.sqrt(3))**2
    assert n == 24576 and m == 32768 and m > n
    assert found.certified and "rho = this build's fan-out / fan-in" in found.reason
    assert "(1 + eps)(1 + rho)" in found.reason
