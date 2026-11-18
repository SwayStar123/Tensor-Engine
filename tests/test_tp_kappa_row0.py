"""The delta rule's degenerate rows behind its output norm (`DeltaRule.degenerate_rows`, `norm._row_verdict`): P85's
per-group table on a one-position GDN block (`docs/research/cross_arch_conversion.md` §2), coincidence decided by the
declared data (token ids, `LimitModel.coincident_rows`) and the guards on d_v by the moments of U = |v|^2 / d_v
(`tp.row0.value_moment`); the executed first step of a coincident SGD query projection, where the refusal's eps^-1
really shows."""
import math

import pytest
import torch
from scipy import stats

from tensor_engine import ADAM, SGD, Assignment, Graph
from tensor_engine.assumptions import DELTA_RULE_ROWS, ROW0_REGULAR_JOINT
from tensor_engine.primitives import of
from tensor_engine.primitives.norm import Orders
from tensor_engine.torch_optim import DEFAULT_EPS
from tensor_engine.tp.kappa import TAIL, FirstStep, executed, executed_stencils, first_steps, probe
from tensor_engine.tp.program import LimitModel

from .test_tp_kappa import PROBE, _model

BASE = {"vocab": 2, "in": 8, "d": 16, "heads": 4, "dk": 8, "dv": 8, "hv": 32, "out": 8}
GROUPS = ("W_in", "W_q", "W_k", "W_v", "W_beta", "W_decay", "W_out")
FINITE = "the position-0 row's limit is finite"
DIVERGES = "a step linear in the gradient on coincident position-0 rows"


def gdn(tokens: bool, eps: float = 1e-12, squash: bool = True, feeds: bool = False) -> Graph:
    """Token ids (rows can coincide) or dense inputs, L2-normalised q and k over d_k, v, sigmoid gate and per-head decay
    (``squash`` False: the bare projections, which can vanish), the erasing delta rule, an RMS norm over d_v (``eps``),
    a readout over heads x d_v; ``feeds``: v and the gate each read their own hidden layer (W_fv, W_fb) off the
    stream, a group upstream of that slot alone."""
    g = Graph()
    heads, dk, dv = g.dim("heads", width=1), g.dim("dk"), g.dim("dv")
    x = g.input("x", g.dim("vocab")) if tokens else g.input("x", g.dim("in"), encoding="dense")
    h = g.linear(x, g.dim("d", width=1), "W_in")
    feed = g.dim("f", width=1) if feeds else None
    hv, hb = (g.linear(h, feed, f"W_f{n}") if feeds else h for n in "vb")
    q, k = (g.norm(g.linear(h, (heads, dk), f"W_{n}"), n, gain=False, over=(dk,), kind="l2") for n in "qk")
    beta, decay = g.linear(hb, (heads,), "W_beta"), g.linear(h, (heads,), "W_decay")
    if squash:
        beta, decay = (g.act(x, "sigmoid", n) for x, n in ((beta, "beta"), (decay, "decay")))
    o = g.norm(g.delta_rule(q, k, g.linear(hv, (heads, dv), "W_v"), decay, beta, "o"), "on", gain=False, over=(dv,),
               eps=eps)
    g.loss(g.linear(g.reshape(o, (g.dim("hv", width=1),), "merge"), g.dim("out"), "W_out"))
    return g


def _limit(tokens: bool, optimizer, seq_len: int = 1, dv: int = 8, squash: bool = True,
           feeds: bool = False) -> LimitModel:
    """The init forward of the one-block model in the width limit, where the guards run."""
    base = {**BASE, "dv": dv, "hv": 4 * dv, **({"f": 16} if feeds else {})}
    model = _model(gdn(tokens, squash=squash, feeds=feeds), optimizer, base)
    limit = LimitModel(model.graph, model.derivation, model.rules, optimizer, base, {}, {}, base_lr=1.0,
                       base_eps=DEFAULT_EPS, betas=PROBE["betas"], virtual=4, sample=64, seed=0)
    ids, _, inputs = probe(model.graph, base, 4, seq_len, PROBE["data"], torch.Generator().manual_seed(0))
    limit.forward(ids, step=0, inputs=inputs)
    return limit


def refusals(limit: LimitModel, group: str) -> list[str]:
    """Why the last forward refused ``group``: a backward on a tensor it is behind (`Tape.refuse_gradient`) or its own
    next update (`LimitModel.refuse_steps`)."""
    return sorted({why for (name, _), node in limit.values.items() if group in limit.behind(name)
                   for why in node.grad_refused} | limit.step_refusals.get(group, set()))


def _outcome(limit: LimitModel) -> dict[str, str]:
    return {group: "; ".join(refusals(limit, group)) for group in GROUPS}


def test_one_position_rows_take_the_per_group_table():
    """At one position o_0 = s v_0: q and k are transverse, beta a gate, the decay absent, v radial of order d_v = 8.
    Adam (bounded), and SGD off coincidence: every transverse group is refused because its finite value is the
    quadrature over s the particles do not run; v, the gate, the decay and the readout are not refused. SGD on
    coincident token rows: the transverse groups diverge as eps^-1/2, v's order 8 is at most 8 (b reads the row twice);
    the gate's E U^-3/2 is finite at d_v = 8."""
    for tokens, optimizer in ((False, ADAM), (True, ADAM), (False, SGD)):
        limit = _limit(tokens, optimizer)
        found = _outcome(limit)
        assert {("on", DELTA_RULE_ROWS), ("on", ROW0_REGULAR_JOINT)} <= set(limit.stated), limit.stated
        for group in ("W_in", "W_q", "W_k"):
            assert FINITE in found[group] and DIVERGES not in found[group], (tokens, optimizer, group, found[group])
        assert not any(found[g] for g in ("W_v", "W_beta", "W_decay", "W_out")), (tokens, optimizer, found)
    limit = _limit(True, SGD)
    found = _outcome(limit)
    assert ("on", DELTA_RULE_ROWS) not in limit.stated and ("on", ROW0_REGULAR_JOINT) in limit.stated
    for group in ("W_in", "W_q", "W_k"):
        assert DIVERGES in found[group], (group, found[group])
    assert "over a factor vanishing with order 8, at most 8" in found["W_v"], found["W_v"]
    assert not any(found[g] for g in ("W_beta", "W_decay", "W_out")), found


def test_a_row_assumption_stays_stated_while_a_group_behind_its_slot_still_steps():
    """Mixed steps on coincident token rows: SGD on W_v and W_beta, Adam elsewhere. v's tail (order d_v) at most 8
    refuses W_v's linear step, and at d_v = 3 the gate's E U^-3/2 = inf refuses W_beta's; W_fv and W_fb, Adam groups
    feeding only v and the gate, still step through those rows, so DELTA_RULE_ROWS and ROW0_REGULAR_JOINT stay stated
    (per group, not per slot). All-SGD refuses both feeds too, and neither is stated."""
    linear = {"W_v", "W_beta"}
    mixed = Assignment([(lambda param, geometry: param.name in linear, SGD, None),
                        (lambda param, geometry: True, ADAM, None)], "SGD on v and the gate")
    for dv, which, stated in ((8, "W_v", DELTA_RULE_ROWS), (3, "W_beta", ROW0_REGULAR_JOINT)):
        limit = _limit(True, mixed, dv=dv, feeds=True)
        found = _outcome(limit)
        feed = "W_fv" if which == "W_v" else "W_fb"
        assert found[which] and not "; ".join(refusals(limit, feed)), (dv, found[which], refusals(limit, feed))
        assert ("on", stated) in limit.stated, (dv, limit.stated)
        limit = _limit(True, SGD, dv=dv, feeds=True)
        assert refusals(limit, feed) and ("on", stated) not in limit.stated, (dv, limit.stated)


def test_beyond_position_0_only_v_and_the_per_head_decay_stay():
    """Over four positions every one is degenerate (order <= 4): q, k and the erasing gate have no row theory there;
    v moves the rows by O(|o| / sigma_min(V_3)), order 8 - 3 = 5 > 4, and the per-head decay alike."""
    found = _outcome(_limit(False, ADAM, seq_len=4))
    for group in ("W_in", "W_q", "W_k", "W_beta"):
        assert "no theory of these rows" in found[group], (group, found[group])
    assert not any(found[g] for g in ("W_v", "W_decay", "W_out")), found


@pytest.mark.parametrize("dv, sgd, adam", [(1, {"gate", "log"}, {"gate", "log"}), (2, {"gate"}, {"gate"}),
                                          (3, {"gate"}, set()), (4, set(), set())])
def test_the_guards_on_dv_follow_the_moments_of_u(dv, sgd, adam):
    """The coincident gate's gain reads E U^-3/2 under SGD, E U^-1 under Adam (P85 (9.2)), U ~ Gamma(d_v / 2): finite
    from d_v = 4 and 3; the transverse kernel's E U^-1/2 is infinite only at d_v = 1 (log-divergent, P85 (11.3))."""
    for optimizer, refused in ((SGD, sgd), (ADAM, adam)):
        found = _outcome(_limit(True, optimizer, dv=dv))
        kinds = {kind for kind, group, text in (("gate", "W_beta", "the position-0 gate's coincident gain reads E U^"),
                                                ("log", "W_q", "log-divergent in eps")) if text in found[group]}
        assert kinds == refused, (dv, optimizer, found["W_beta"], found["W_q"])


def test_a_gate_or_decay_that_can_vanish_is_not_read_as_radial():
    """Break-it: a bare linear gate or decay vanishes on a hyperplane (its order is not infinite), so its relative
    change is unbounded there and o_0 = beta_0 (q_0 . k_0) v_0 also vanishes with beta_0: no row theory, refused, at one
    position (the gate) and at four (the decay)."""
    assert "no theory of these rows" in _outcome(_limit(False, ADAM, squash=False))["W_beta"]
    assert "no theory of these rows" in _outcome(_limit(False, ADAM, seq_len=4, squash=False))["W_decay"]


def test_the_delta_rules_roles_are_read_from_its_slots():
    """The roles are the rule's own (by slot), not names: one position, then four."""
    limit = _limit(False, ADAM)
    op = next(o for o in limit.graph.ops if o.kind == "delta_rule")
    orders = Orders(limit.ctx)
    one = [(r.kind, r.order) for r in of(op).degenerate_rows(op, orders, 4, 1)]
    assert one == [("transverse", math.inf), ("transverse", math.inf), ("radial", 8), ("gate", math.inf),
                   ("absent", math.inf)], one
    four = [(r.kind, r.order) for r in of(op).degenerate_rows(op, orders, 4, 4)]
    assert four == [("open", math.inf), ("open", math.inf), ("radial", 5), ("open", math.inf), ("radial", 5)], four


def _mean(x: torch.Tensor) -> tuple[float, float]:
    """(mean, its standard error) over seeds."""
    return x.mean().item(), x.std().item() / math.sqrt(len(x))


@pytest.mark.slow
def test_the_coincident_sgd_query_step_diverges_as_eps_shrinks():
    """The executed control behind the refusal: W_q under SGD on coincident token rows moves each held-out row by its
    own kernel (P85 (8.10)-(8.15)): from eps = 1e-2 to 1e-4 (width ratio 4, 64 seeds) E[a] grows by eps^-1/2's 10 and
    b's Gauss-Newton part by at least eps^-1's 100 (the head average squared; its O(1 / heads) self-term grows by
    eps^-3/2's 1000), each within three standard errors of its log ratio. (b's remainder, the self-term's opposite
    network-curvature part, makes E[b] itself negative at these widths: the per-sample cancellation of §2.)"""
    found = {}
    for eps in (1e-2, 1e-4):
        rows, _ = executed_stencils(_model(gdn(True, eps), SGD, BASE, width=4.0), SGD, "W_q",
                                    **{**PROBE, "seq_len": 1}, seeds=range(64))
        found[eps] = _mean((4 * rows[:, 2] - rows[:, 0]) / 3), _mean(rows[:, 4])
    for i, (low, high) in enumerate(((10, 10), (100, 1000))):
        (small, small_se), (large, large_se) = found[1e-2][i], found[1e-4][i]
        ratio, spread = large / small, 3 * math.hypot(small_se / small, large_se / large)
        assert low * math.exp(-spread) <= ratio <= high * math.exp(spread), (i, ratio, spread, found)


@pytest.mark.slow
def test_the_value_projection_read_through_position_0_agrees_with_the_executed_step():
    """W_v, no longer refused at the output norm (radial, order 8 > 4, Adam): its width-limit kappa (64 replicas)
    against the executed first step at width ratio 4 (64 seeds), within the limit's bound plus the executed z-quantile
    standard error (`experiments/demos/kappa_check.py`'s gap <= 1)."""
    data = {**PROBE, "seq_len": 1}
    (found,) = first_steps(_model(gdn(True), ADAM, BASE), ADAM, **data, replicas=64, virtual=8,
                           groups={"W_v"}).values()
    assert isinstance(found, FirstStep), found
    run = executed(_model(gdn(True), ADAM, BASE, width=4.0), ADAM, "W_v", **data, seeds=range(64))
    z = float(stats.t.ppf(1 - TAIL, 63))
    assert abs(run.kappa - found.kappa) <= found.error + z * run.se, (found, run)
