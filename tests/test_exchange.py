"""Exchange certificates (`exchange.certify`): where an exchange midpoint provably trains as every order's maximal
point, its statement is dropped and the coefficients stay; where a step is not covariant, it stays stated. Executed:
the exchanged points' engine rules trained through `GraphModel` and `EngineOptimizer` give one loss trajectory (float64
roundoff) exactly where the certificate fires, and part where the step's one eps damps quantities of two grades."""
from dataclasses import replace

import pytest
import torch

from tensor_engine import Assumptions, Mono, derive_for, parameterize
from tensor_engine import exchange, solve
from tensor_engine.assumptions import NORM_EPS_DOMINANCE
from tensor_engine.calculus import ADAM, MUON, SGD, Chain, Elementwise, Grafted, Identity, MemoryClass, Orthogonal
from tensor_engine.exponents import ONE
from tensor_engine.graph import Graph
from tensor_engine.relative import Relative
from tensor_engine.rescaling import Rescalings
from tensor_engine.solve import EXCHANGE_MIDPOINT
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.update_norms import NORMUON_STEP, Clipped, PostSecondMoment, UnitRMS
from tensor_engine.validate import _classes, _inputs, _mean_loss, _ratios
from tests.derivation_grid import GRAPHS, OPTIMIZERS
from tests.test_op_order import pair

GRID = ("deep_alpha_half", "deep_normalized_alpha_half")    # the grid's models whose q / k norm gains trade
BASE = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}
NORMUON = Chain(NORMUON_STEP)   # one eps added to ||M||_F (gradient grade 1) and to a row moment of O (grade 0)
ROUNDOFF = 1e-13


def qk():
    """One attention block whose W_q and W_k trade along width (head_dim grows)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    a = g.norm(h, "ln")
    q, k = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qk")
    o = g.reshape(g.attend(g.softmax(g.contract(q, k, over=head_dim, name="scores"), "probs"),
                           g.linear(a, (heads, head_dim), "W_v"), "attn"), (d,), "merge")
    g.loss(g.linear(g.norm(g.add(h, g.linear(o, d, "W_o"), "res"), "ln_f"), vocab, "unembed"))
    return g


def points(graph, optimizer):
    """The derivation, and its exchange at each order's maximal point."""
    d = derive_for(graph, optimizer)
    (traded,) = d.exchanges
    return d, [exchange.order_point(d, optimizer, Assumptions(), (), None, traded, k) for k in range(traded.orders)]


def losses(d, rules, optimizer, shape, steps=6, scale=1.0, degree=1):
    """The loss before each of ``steps`` steps (lr 0.1 / ``scale`` ** ``degree`` on the loss times ``scale``: for a
    step of that gradient degree, the same unclipped dynamics on gradients ``scale`` times larger; eps 1e-3, decoupled
    weight decay 0.1), in float64."""
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        torch.manual_seed(0)
        model = GraphModel(d.graph, d, rules, shape)
        opt = EngineOptimizer(param_groups(model, 0.1 / scale ** degree, 1e-3, optimizer=optimizer, base_weight_decay=0.1,
                                           base_betas=(0.9, 0.99)))
        out = []
        for step in range(steps):
            torch.manual_seed(100 + step)
            inputs = _inputs(d.graph, shape, 2, 4)
            targets = torch.randint(0, _classes(d.graph, shape), (2, 4))
            opt.zero_grad()
            loss = _mean_loss(d.graph, model(None, inputs=inputs)[0], targets, 2)
            (loss * scale).backward()
            opt.step()
            out.append(loss.item())
        return out
    finally:
        torch.set_default_dtype(dtype)


def gap(a, b) -> float:
    return max(abs(x - y) / abs(x) for x, y in zip(a, b))


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
@pytest.mark.parametrize("graph", GRID)
def test_the_certificate_drops_the_grid_models_statement_and_keeps_their_rules(graph, optimizer, monkeypatch):
    """The q and k norm gains trade exactly and their vector steps are covariant: certified, so not stated; each
    order's maximal point is the midpoint moved by an exact rescaling; the rules are those of the uncertified
    derivation, which states it."""
    d = derive_for(GRAPHS[graph](), OPTIMIZERS[optimizer])
    assert not [s for s in d.stated if s.name == EXCHANGE_MIDPOINT]
    (certificate,), (traded,) = d.exchange_certificates, d.exchanges
    assert certificate.params == traded.params and not d.uncertified_exchanges
    for order in range(traded.orders):
        other = exchange.order_point(d, OPTIMIZERS[optimizer], Assumptions(), (), None, traded, order)
        moved = {name: other.params[name].sigma - d.params[name].sigma for name in traded.params}
        assert ONE not in moved.values() and Rescalings.of(d.graph).exact(moved)
    monkeypatch.setattr(exchange, "certify", lambda *args: None)
    uncertified = derive_for(GRAPHS[graph](), OPTIMIZERS[optimizer])
    assert [s.name for s in uncertified.stated].count(EXCHANGE_MIDPOINT) == 1
    assert parameterize(uncertified, OPTIMIZERS[optimizer]) == parameterize(d, OPTIMIZERS[optimizer])


@pytest.mark.parametrize("optimizer", [ADAM, SGD, MUON], ids=["adam", "sgd", "muon"])
def test_certified_points_train_identically_at_two_depths(optimizer):
    """The grid model's midpoint and each order's maximal point, run through torch at depth ratios 2 and 4: one loss
    trajectory to roundoff. The check can fire: the order's point with one coefficient of a moved gain left at the
    midpoint's departs."""
    d, others = points(GRAPHS["deep_alpha_half"](), optimizer)
    assert d.exchange_certificates
    rules = parameterize(d, optimizer)
    for ratio in (2, 4):
        shape = Shape(BASE, _ratios("depth", ratio), {"stream": 2})
        mid = losses(d, rules, optimizer, shape)
        for other in others:
            assert gap(mid, losses(other, parameterize(other, optimizer), optimizer, shape)) < ROUNDOFF
    other = parameterize(others[0], optimizer)
    broken = {**other, "q_norm": replace(other["q_norm"], lr=rules["q_norm"].lr)}
    assert gap(mid, losses(others[0], broken, optimizer, shape)) > 1e-6


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_a_width_exchange_of_matrices_trains_identically_at_two_widths(optimizer):
    d, others = points(qk(), optimizer)
    assert [c.params for c in d.exchange_certificates] == [("W_k", "W_q")]
    for ratio in (2, 3):
        shape = Shape(BASE, _ratios("width", ratio), {})
        mid = losses(d, parameterize(d, optimizer), optimizer, shape)
        for other in others:
            assert gap(mid, losses(other, parameterize(other, optimizer), optimizer, shape)) < ROUNDOFF


def test_a_step_whose_eps_damps_two_grades_keeps_the_statement_and_trains_apart():
    """Negative control: NorMuon's one eps damps ||M||_F (grade 1) and its rows' second moment (grade 0), so no eps
    moves with the exchange: the certificate does not fire, the statement stays, and the exchanged points' trajectories
    differ far above roundoff (they agree under Muon, `test_certified_points_train_identically_at_two_depths`)."""
    d, others = points(qk(), NORMUON)
    assert not d.exchange_certificates
    (why,) = d.uncertified_exchanges.values()
    assert list(d.uncertified_exchanges) == [("W_k", "W_q")]
    assert why.endswith("'s step is not covariant with its weight by its declared grades")
    assert [s.statement.split(":")[0] for s in d.stated if s.name == EXCHANGE_MIDPOINT] == ["W_k, W_q"]
    for ratio in (2, 3):
        shape = Shape(BASE, _ratios("width", ratio), {})
        mid = losses(d, parameterize(d, NORMUON), NORMUON, shape)
        assert min(gap(mid, losses(other, parameterize(other, NORMUON), NORMUON, shape)) for other in others) > 1e-6


def covariant(graph, optimizer) -> dict[str, bool]:
    """Whether each parameter the first order's point moves steps covariantly, by `exchange._covariant`."""
    d, (other, *_) = points(graph, optimizer)
    rules, moved = parameterize(d, optimizer), parameterize(other, optimizer)
    return {name: exchange._covariant(d.graph, rules, moved, name, m, optimizer)
            for name, m in exchange._moved_scales(d, other).items()}


def test_the_executed_check_rejects_a_clipped_step_and_accepts_adam():
    """A clipped step's size stops following its gradient past the threshold; Adam's moves with its weight."""
    assert covariant(pair("contract"), ADAM) == {"U": True, "W": True}
    assert covariant(pair("contract"), Chain(Clipped(Identity(), d=1))) == {"U": False, "W": False}


def test_clipping_inside_a_graft_keeps_the_statement_and_trains_apart():
    """The graft's norm part clips: refused by its forwarded clip premise and by its execution alike; the statement
    stays, and the exchanged points train apart."""
    optimizer = Chain(Grafted(Clipped(Identity(), d=1), Elementwise()))
    assert covariant(pair("contract"), optimizer) == {"U": False, "W": False}
    d, others = points(pair("contract"), optimizer)
    assert not d.exchange_certificates
    assert d.uncertified_exchanges == {("U", "W"): "U's step is not covariant with its weight by its declared grades"}
    assert [s.statement.split(":")[0] for s in d.stated if s.name == EXCHANGE_MIDPOINT] == ["U, W"]
    shape = Shape({"in": 8, "k": 4, "d": 16}, _ratios("width", 2), {})
    mid = losses(d, parameterize(d, optimizer), optimizer, shape)
    assert min(gap(mid, losses(o, parameterize(o, optimizer), optimizer, shape)) for o in others) > 1e-6


def test_a_clip_beyond_the_sampled_gradients_keeps_the_statement_by_its_grades():
    """A clip at 1e30 never fires on the sampled gradients, so the executed check passes; the declared clip premise
    still refuses (the step stops following its gradient past it): the statement stays with the symbolic reason."""
    optimizer = Chain(Clipped(Identity(), d=1e30))
    assert covariant(pair("contract"), optimizer) == {"U": True, "W": True}
    d = derive_for(pair("contract"), optimizer)
    assert not d.exchange_certificates
    assert d.uncertified_exchanges == {("U", "W"): "U's step is not covariant with its weight by its declared grades"}
    assert [s.statement.split(":")[0] for s in d.stated if s.name == EXCHANGE_MIDPOINT] == ["U, W"]


def far_clip():
    return Clipped(Identity(), d=1e8)


FIXED = MemoryClass.FIXED
POST_MOMENT_CLIP = PostSecondMoment(Clipped(Identity(memory_class=FIXED), d=1e8))   # V holds the clipped steps
NESTED_CLIPS = {    # a clip at 1e8 under a wrapper: beyond the executed check's sampled gradients
    "graft_muon": Chain(Grafted(far_clip(), Orthogonal())),
    "post_moment": Chain(POST_MOMENT_CLIP),
    "graft_post_moment": Chain(Grafted(POST_MOMENT_CLIP, Orthogonal())),
    "graft_adam": Chain(Grafted(far_clip(), Elementwise())),
    "graft_of_graft": Chain(Grafted(Grafted(far_clip(), Elementwise()), Orthogonal())),
    "graft_relative": Chain(Grafted(Relative(Clipped(Identity(memory_class=FIXED), d=1e8), normalised=False),
                                    Elementwise(memory_class=FIXED))),
}


@pytest.mark.parametrize("optimizer", NESTED_CLIPS.values(), ids=NESTED_CLIPS)
def test_a_far_clip_nested_in_a_wrapper_keeps_the_statement_by_its_grades(optimizer):
    """Regression: the symbolic check refuses a clip anywhere in the step's transform, which the executed check never
    reaches (a graft's norm part; a post second moment, whose V averages the clipped steps)."""
    d = derive_for(pair("contract"), optimizer)
    assert not d.exchange_certificates
    assert d.uncertified_exchanges == {("U", "W"): "U's step is not covariant with its weight by its declared grades"}
    assert [s.statement.split(":")[0] for s in d.stated if s.name == EXCHANGE_MIDPOINT] == ["U, W"]


def test_a_far_clip_in_a_grafts_norm_trains_apart_once_it_binds():
    """Executed: with gradients 1e7 times larger (lr 1e7 times smaller) the 1e8 clip binds and the exchanged points
    train apart at width ratio 4, where the move s = 2 keeps float arithmetic exactly covariant; uncertified."""
    optimizer = NESTED_CLIPS["graft_muon"]
    d, others = points(pair("contract"), optimizer)
    assert not d.exchange_certificates
    shape = Shape({"in": 8, "k": 4, "d": 16}, _ratios("width", 4), {})
    mid = losses(d, parameterize(d, optimizer), optimizer, shape, scale=1e7)
    assert max(gap(mid, losses(o, parameterize(o, optimizer), optimizer, shape, scale=1e7)) for o in others) > 1e-3


def test_a_far_clip_under_a_post_second_moment_trains_apart_once_it_binds():
    """Executed: the post second moment's step is of gradient degree 0, so on gradients 1e9 times larger (lr kept) the
    unclipped dynamics are unchanged while the 1e8 clip binds, and the exchanged points train apart (s = 2: exactly
    together at the base); uncertified."""
    optimizer = NESTED_CLIPS["post_moment"]
    d, others = points(pair("contract"), optimizer)
    assert not d.exchange_certificates
    shape = Shape({"in": 8, "k": 4, "d": 16}, _ratios("width", 4), {})
    for scale, apart in ((1.0, False), (1e9, True)):
        mid = losses(d, parameterize(d, optimizer), optimizer, shape, steps=8, scale=scale, degree=0)
        gaps = [gap(mid, losses(o, parameterize(o, optimizer), optimizer, shape, steps=8, scale=scale, degree=0))
                for o in others]
        assert (max(gaps) > 1e-3) if apart else max(gaps) < ROUNDOFF, (scale, gaps)


def test_a_clip_two_levels_under_renormalising_wrappers_is_refused():
    """The symbolic check walks the transform's whole tree: a clip under two wrappers that each divide the step's RMS
    out (so neither forwards its clip premise) still refuses."""
    optimizer = Chain(UnitRMS(Relative(Clipped(Identity(memory_class=FIXED), d=1e8)), by="actual"))
    assert optimizer.transform.clip_premise is None and optimizer.transform.inner.clip_premise is None
    d = derive_for(pair("contract"), optimizer)
    assert not d.exchange_certificates
    assert d.uncertified_exchanges == {("U", "W"): "U's step is not covariant with its weight by its declared grades"}


def test_a_rescaling_through_a_norm_rests_on_its_eps():
    """`Rescalings.rests_on`: moving the embedding rescales the norms' inputs (exact only while their moment dominates
    eps); the W_q / W_k exchange rescales no norm input."""
    rescalings = Rescalings.of(qk())
    assert NORM_EPS_DOMINANCE in rescalings.rests_on({"embed": Mono.of(width=1)})
    assert rescalings.rests_on({"W_q": Mono.of(width=1), "W_k": Mono.of(width=-1)}) == ()


def test_order_point_fixes_the_named_order():
    """`exchange.order_point` k = 0 is the operand walk's maximal point: the derivation with no exchange fixed."""
    d, (walk, _) = points(qk(), ADAM)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(solve, "_order_choices", lambda *args, **kwargs: solve._Choices())
        unfixed = derive_for(qk(), ADAM)
    assert parameterize(walk, ADAM) == parameterize(unfixed, ADAM)


def test_a_certificate_holds_for_its_optimizer_only():
    """Rendered under another optimizer the certified exchange is stated again: the Adam-certified order points train
    apart under NorMuon (`test_a_step_whose_eps_damps_two_grades_keeps_the_statement_and_trains_apart`)."""
    d, others = points(qk(), ADAM)
    assert d.exchange_certificates
    own, foreign = parameterize(d, ADAM), parameterize(d, NORMUON)
    traded = d.exchange_certificates[0]
    assert all(traded.stated not in own[name].assumes for name in traded.params)
    assert all(traded.stated in foreign[name].assumes for name in traded.params)
    shape = Shape(BASE, _ratios("width", 2), {})
    mid = losses(d, foreign, NORMUON, shape)
    assert max(gap(mid, losses(o, parameterize(o, NORMUON), NORMUON, shape)) for o in others) > 1e-6


def test_a_certificate_holds_for_any_optimizer_with_its_update_data():
    """The certificate records the updates it read, not an optimizer object: a separately built descriptor with equal
    update data (another name) does not state the exchange again, and the order points train as the midpoint under it;
    one whose data differ (an undamped step) does."""
    d, others = points(qk(), ADAM)
    traded = d.exchange_certificates[0]
    same = Chain(Elementwise(), "adam_rebuilt")
    assert same is not ADAM and same.name != ADAM.name
    rules = parameterize(d, same)
    assert rules == parameterize(d, ADAM)
    assert all(traded.stated not in rules[name].assumes for name in traded.params)
    shape = Shape(BASE, _ratios("width", 2), {})
    mid = losses(d, rules, same, shape)
    assert max(gap(mid, losses(o, parameterize(o, same), same, shape)) for o in others) < ROUNDOFF
    differing = Chain(Elementwise(damped=False), "undamped")
    assert all(traded.stated in parameterize(d, differing)[name].assumes for name in traded.params)
