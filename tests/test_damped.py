"""The damped statistic: what each executed step adds its eps to (`damped`, `EngineOptimizer.damped`), and the
conformance row comparing its measured scaling with the rendered eps exponent (`validate`'s "damped" quantity)."""
from dataclasses import replace
import math
from fractions import Fraction

import pytest
import scipy.stats
import torch
import torch.nn as nn

from tensor_engine import Graph, derive_for, parameterize, validate
from tensor_engine.assumptions import LIMITING_MEMBER_TAIL, SPREAD_POOLING
from tensor_engine.calculus import (Chain, ADAM, EIGENBASIS_DIAGONAL_GRADIENT, LION, MUON, SHAMPOO, SOAP, Elementwise,
                                    Grafted, Identity, Kronecker, Orthogonal, Rotated, executed_transforms)
from tensor_engine.damped import REUSED, Recording, Sizes, consumed, recording
from tensor_engine.dual import Dual
from tensor_engine.errors import UnsupportedMeasurementError
from tensor_engine.exponents import Mono
from tensor_engine.filter_transforms import ADEMAMIX
from tensor_engine.grades import Norm
from tensor_engine.model_zoo import models
from tensor_engine.model_zoo.models import mlp, readout_into_stack
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.param_geometry import param_geometry
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.update_norms import ADAFACTOR, NORMUON, PostSecondMoment
from tensor_engine.solve import eps_params
from tensor_engine.validate import ERROR_RATE, SMALL_SIZES, conformance, engine_slope, n_tests
from tests import wave7_cases

# every executed transform, the duals and a graft composed of two, and the refreshed statistics reused between refreshes
TRANSFORMS = executed_transforms() + (Dual(kind="spectral"), Dual(kind="rows"), Grafted(Identity(), Elementwise()),
                                      Kronecker("1/4", "1/4", every=2), Rotated(every=2))
BETAS = (0.9, 0.99)
C = 4.0


def _stream(transform, eps: float, dtype, substitute=None, steps: int = 4):
    """The steps on a fixed gradient stream in ``dtype``, recorded (``substitute``: each use's eps)."""
    generator = torch.Generator().manual_seed(7)
    gradients = [torch.randn(6, 5, generator=generator, dtype=torch.double).to(dtype) for _ in range(steps)]
    weight = torch.randn(6, 5, generator=generator, dtype=torch.double).to(dtype)
    state = {}
    with recording(substitute) as found:
        steps = [transform.execute(g, state, t, BETAS, eps, weight=weight) for t, g in enumerate(gradients, 1)]
    return torch.stack(steps), found


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=str)
@pytest.mark.parametrize("transform", TRANSFORMS, ids=str)
def test_every_use_of_eps_goes_through_its_recorded_operation(transform, dtype):
    """eps changed at the recorded uses only (`damped.consumed`) steps exactly as eps changed everywhere: no use of
    eps bypasses the record, over later steps and refreshes reused, at a binding eps (it moves the step), changed up
    and down, in float32 working precision; each use is of a declared quantity."""
    if transform.damping is None and not transform.shifted_quantities:
        assert not _stream(transform, 0.3, dtype)[1].events      # an undamped step uses no eps
        return
    for eps, factor in ((0.3, 2.0), (0.6, 0.5)):       # both ways: a floor at eps binds only on the way down
        substituted, found = _stream(transform, eps, dtype, substitute=lambda e: factor * e)
        assert torch.equal(substituted, _stream(transform, factor * eps, dtype)[0])
        assert not torch.equal(substituted, _stream(transform, eps, dtype)[0])
    declared = (*(transform.damping or ()), *transform.shifted_quantities)
    assert all(any(q is d for d in declared) for q, _ in found.events) and found.events


def test_a_use_of_eps_that_bypasses_the_record_is_seen(monkeypatch):
    """The substitution check fires on an eps use outside `damped.consumed`: Shampoo's eigenvalue floor planted on the
    raw eps (the Grams of 4 gradients of a 6 x 5 matrix have null directions, where the floor binds)."""
    def floored(stat, power, eps, quantity=None):
        used = consumed(eps, quantity, stat, spectrum=True)
        vals, vecs = torch.linalg.eigh(stat + used * torch.eye(stat.shape[0], dtype=stat.dtype))
        return (vecs * vals.clamp_min(eps).pow(-power)) @ vecs.T
    monkeypatch.setattr(Kronecker, "inverse_root", staticmethod(floored))
    transform = Kronecker("1/4", "1/4")
    substituted = _stream(transform, 0.6, torch.float64, substitute=lambda eps: eps / 2)[0]     # the floor binds
    assert not torch.equal(substituted, _stream(transform, 0.3, torch.float64)[0])


def test_a_reduced_precision_use_records_the_operand_it_adds_eps_to():
    """Newton-Schulz normalises by ||M||_F + eps in float32 (`OrthogonaliserRules.formed`): a bfloat16 step records its
    float32 working norm, and its eps substituted at the use steps as eps changed everywhere."""
    transform, g = Orthogonal(), torch.randn(6, 5, generator=torch.Generator().manual_seed(3)).to(torch.bfloat16)
    with recording() as found:
        transform.orthogonalise(g, 0.3)
    ((quantity, sizes),) = found.events
    assert quantity is transform._norm and sizes.size() == g.float().norm().item()
    with recording(lambda eps: 2 * eps):
        substituted = transform.orthogonalise(g, 0.3)
    assert torch.equal(substituted, transform.orthogonalise(g, 0.6))


def _sizes(transform, c: float, steps: int = 3) -> list[float]:
    """Each declared quantity's recorded size after ``steps`` steps on a fixed float64 gradient stream scaled by c."""
    torch.manual_seed(0)
    gradients = [torch.randn(6, 5, dtype=torch.double) for _ in range(steps)]
    weight = nn.Parameter(torch.randn(6, 5, dtype=torch.double))
    opt = EngineOptimizer([{"optimizer": Chain(transform), "params": [weight], "transform": transform, "betas": BETAS, "eps": 1e-14, "lr": 1e-3}],
                          record_damping=True)
    for g in gradients:
        weight.grad = c * g
        opt.step()
    return [use.size() for uses in opt.damped[weight] for use in uses]


@pytest.mark.parametrize("transform", TRANSFORMS, ids=str)
def test_each_recorded_size_scales_with_its_declared_grade(transform):
    """Each damped use's size scales with the gradient stream by c^(its quantity's declared gradient grade)."""
    base, scaled = _sizes(transform, 1.0), _sizes(transform, C)
    grades = [float(q.grade.gradient) for q in transform.damping or ()]
    assert len(base) == len(grades) and all(b / a == pytest.approx(C ** grade, rel=1e-6)
                                            for grade, a, b in zip(grades, base, scaled))


def _self_weighted(x: torch.Tensor) -> float:
    x = x.abs().double()
    return (x.square().sum() / x.sum()).item()


@pytest.mark.parametrize("transform, expected", [
    (Elementwise(), lambda g: _self_weighted(g)),                                   # sqrt(v_hat) = |g| at step 1
    (Elementwise(power=2, moment="factored"), lambda g: _self_weighted(g * g)),     # eps1 on g^2
    (Elementwise(power=2, moment="entry"), lambda g: _self_weighted(g * g)),        # on g^2, not (1 - b2) g^2
    (Kronecker("1/4", "1/4"), lambda g: _self_weighted(torch.linalg.eigvalsh(g @ g.T))),
    (Orthogonal(), lambda g: Orthogonal().filtered(g.clone(), {}, BETAS).norm().item())],      # ||M||_F
    ids=["adam", "adafactor", "entry square", "shampoo", "muon"])
@pytest.mark.parametrize("b2", [0.99, 0.5])
def test_the_first_step_records_what_its_eps_is_added_to(transform, expected, b2):
    """Recomputed at step 1 without the record, at either beta clock: Adam's |g|, g^2 for an eps on the square (in eps's
    units, whatever the average's (1 - b2)), Shampoo's left Gram G G^T's eigenvalues, Muon's ||M||_F of its filtered
    momentum."""
    g = torch.randn(6, 5, dtype=torch.double, generator=torch.Generator().manual_seed(3))
    weight = nn.Parameter(torch.zeros(6, 5, dtype=torch.double))
    opt = EngineOptimizer([{"optimizer": Chain(transform), "params": [weight], "transform": transform, "betas": (BETAS[0], b2), "eps": 1e-14,
                            "lr": 1e-3}], record_damping=True)
    weight.grad = g
    opt.step()
    assert opt.damped[weight][0][0].size() == pytest.approx(expected(g), rel=1e-9)


def test_a_max_of_uses_records_its_governing_steps():
    """A dual in a max of uses' norms (a tied embedding and head) steps each governing use's own step, whose uses of
    eps are on the quantities it declares: the solve's damping factor's too (`max_norm._damping`)."""
    for solve in (False, True):
        transform = Dual(solve=solve).resolved(param_geometry(models.deep_transformer(tied=True))["embed"])
        weight = nn.Parameter(torch.randn(2, 5, dtype=torch.double))
        opt = EngineOptimizer([{"optimizer": Chain(transform), "params": [weight], "transform": transform, "betas": BETAS, "eps": 1e-3,
                                "lr": 1e-3}], record_damping=True)
        weight.grad = torch.randn(2, 5, dtype=torch.double)
        opt.step()
        assert len(opt.damped[weight]) == len(transform.damping) and all(opt.damped[weight])


WEIGHT = nn.Parameter(torch.randn(6, 5))
SHAMPOO_STEP = EngineOptimizer([{"optimizer": SHAMPOO, "params": [WEIGHT], "transform": Kronecker("1/4", "1/4"), "betas": BETAS, "eps": 1e-8,
                                 "lr": 1e-3}], record_damping=True)


def _keep(events, kept=None):
    """`EngineOptimizer._keep_damped` of a Shampoo step's ``events`` (its two Grams), after ``kept``."""
    SHAMPOO_STEP.damped.clear()
    if kept is not None:
        SHAMPOO_STEP.damped[WEIGHT] = kept
    SHAMPOO_STEP._keep_damped(SHAMPOO_STEP.param_groups[0], WEIGHT, Recording(events=events))
    return SHAMPOO_STEP.damped[WEIGHT]


def test_the_records_hold_each_use_to_the_declaration():
    """Each declared quantity is used or declared reused at every step; a reuse keeps its last use's sizes. An
    undeclared quantity, a quantity neither used nor reused, a reuse before any use, and a quantity both used and
    reused raise."""
    left, right = SHAMPOO_STEP.param_groups[0]["transform"].damping
    sizes = Sizes(torch.ones(1), torch.ones(1), False, 1e-16)
    kept = _keep([(left, sizes), (right, sizes)])
    assert kept == ((sizes,), (sizes,)) and _keep([(left, REUSED), (right, REUSED)], kept) == kept
    for events, kept, match in (([(left, sizes), (right, sizes), (Norm(left, "other"), sizes)], None, "not declare"),
                                ([(left, sizes)], None, "neither used"),
                                ([(left, REUSED), (right, REUSED)], None, "before any use"),
                                ([(left, sizes), (left, REUSED), (right, sizes)], kept, "both used and reused")):
        with pytest.raises(UnsupportedMeasurementError, match=match):
            _keep(events, kept)


def test_the_limiting_unit_is_kept():
    """The damped statistic is the limiting unit's, not a pool: each independently executed unit keeps its own reading
    (a zero gradient damps nothing: None; one below what its dtype resolves is `AtRoundoff`, read again), and the
    unit kept is the smallest of those a seed damps, chosen on the other seeds' mean (held out from the value it
    reports; a per-seed min would be an order statistic of the units' noise)."""
    def layer(value):
        return (True, ((Sizes(torch.tensor([value ** 2]), torch.tensor([value]), False, 2.0 ** -23),),))
    units = validate.damped_units([layer(1.0), layer(1e-3), layer(0.0), layer(1e-5)], None)
    assert units[:3] == pytest.approx([1.0, 1e-3, None]) and isinstance(units[3], validate.AtRoundoff)
    sizes, roundoff = validate.smallest_damped([{"w": [layer(1.0), layer(1e-5)]}], {})
    assert sizes == {"w": [1.0, math.inf]} and roundoff == {"w": {1: {0: pytest.approx(1e-5)}}}
    assert validate.limiting_unit([(1.0, 1e-3, math.inf), (0.9, 2e-3, math.inf)]) == ([1e-3, 2e-3], False)
    assert validate.limiting_unit([(1.0, 0.5), (0.4, 0.6)]) == ([1.0, 0.6], False)
    assert validate.limiting_unit([(1.0, math.inf), (0.9, 0.1), (0.8, 0.2)]) == ([1.0, 0.1, 0.2], False)   # live units
    # a sparse top-1 sweep: seed 0's only live expert no other seed routes to reads its own, flagged; none live reads 0
    inf = math.inf
    assert validate.limiting_unit([(0.3, inf, inf), (inf, 0.2, inf), (inf, 0.4, inf), (inf, inf, inf)]) == (
        [0.3, 0.2, 0.4, 0.0], True)
    # partial coverage: the shared unit has held-out support, the rarer more damped one none: flagged
    assert validate.limiting_unit([(1.0, inf), (1.0, 0.01)]) == ([1.0, 1.0], True)


@pytest.mark.parametrize("wide, size, unmeasured", [
    ([None, None], math.inf, set()),                        # zero in float64: cancelled
    ([validate.AtRoundoff(1e-14), None], math.inf, set()),  # fallen to float64's roundoff: cancelled
    ([1e-14, 1e-14], math.inf, {("w", 1)}),                 # fallen to a value float64 resolves: unmeasured
    ([1.7e-7, 2.1e-7], 1.7e-7, set()),                      # stable across the precisions: real, gated
    ([validate.AtRoundoff(1.8e-7), validate.AtRoundoff(2e-7)], 1.8e-7, set()),     # stable, tiny beside its peers
    ([6e-8, 9e-8], math.inf, {("w", 1)}),                   # changed, not by the precision: unmeasured
    ([validate.AtRoundoff(1e-14), 2e-7], math.inf, {("w", 1)}),     # cancelled at one step only: unmeasured
    ([None, None, 0.5], math.inf, {("w", 1)})])             # unit 0 moved: another path (a fresh top-k), unmeasured
def test_a_unit_at_roundoff_is_read_again_in_float64(wide, size, unmeasured):
    """`resolved_roundoff`: a float32 unit at roundoff at steps 0 and 1 is an exact cancellation where it changes with
    the precision, real where it is stable across them (however small beside its peers), else unmeasured; on another
    execution path, unmeasured."""
    sizes, roundoff = {"w": [1.0, math.inf]}, {"w": {1: {0: 1.8e-7, 1: 2e-7}}}
    narrow = [{"w": [1.0, validate.AtRoundoff(low)]} for low in (1.8e-7, 2e-7)]
    moved = len(wide) == 3
    steps = [{"w": [wide[2] if moved else 1.0, value]} for value in wide[:2]]
    assert validate.resolved_roundoff(sizes, roundoff, narrow, steps) == unmeasured
    assert sizes == {"w": [1.0, size]}


def _encoder_decoder():
    """An encoder's depth stack (axis enc) pushed by its block, then a decoder stream (axis dec) whose block reads the
    completed stack through a norm."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    stack = g.depth_stack(g.linear(g.input("tokens", vocab), d, "embed"), "enc", depth=Mono.of(enc=1))
    stack = g.depth_push(stack, g.linear(g.norm(g.depth_read(stack, "read_enc"), "ln_enc"), d, "W_enc"), "push")
    m = g.stream(g.linear(g.norm(g.depth_read(stack, "enc_out"), "ln_e"), d, "merge"), "dec", depth=Mono.of(dec=1))
    r = g.norm(g.depth_read(stack, "read_dec"), "ln_dec")
    m = g.residual(m, g.linear(g.add(r, g.norm(m, "ln_m"), "mix"), d, "W_dec"), "dec.res", scale=None,
                   free_axes=("dec",))
    g.loss(g.linear(g.norm(m, "ln_f"), vocab, "unembed"))
    return g


def test_only_a_read_of_its_own_growing_history_sizes_eps_at_its_earliest_layer():
    """`solve.earliest_layer`: the encoder block's read of the stack it pushes to reads O(1) entries at its earliest
    layer, below its representative reading, and its eps is sized there (no other reading is that small); the decoder
    block reads the completed stack, the full history at every layer, and a read outside any block has one layer:
    neither has an earliest reading."""
    from tensor_engine.exponents import mono_min
    from tensor_engine.solve import executed_eps_readings
    names = ["read_enc", "read_dec", "enc_out"]
    d = derive_for(_encoder_decoder(), ADAM, init_independent_of=())
    readings, sizes = executed_eps_readings(d, ADAM, names, frozenset())[:2]
    assert {name for name, found in readings.items() if any(r.earliest for r in found)} == {"read_enc"}
    representative = mono_min([r.gradient for r in readings["read_enc"] if not r.earliest])
    assert sizes["read_enc"] == mono_min([r.gradient for r in readings["read_enc"]]) != representative


def test_a_pools_merged_gradients_leave_their_mean_open_one_sided():
    """claims.SUM_OF_MEAN_PLUS_NOISE: a mean of K terms is max(m, s K^-1/2), m not derived. Every parameter whose
    gradient terms the pool merges into its T / r blocks (`solve.merged_counts`: its maps, its bias, the readout after
    it) has a row one-sided at the coherent reading, naming that open mean, and passing: the maps building the logits
    and the pools' biases too, their gradient passing the pooling weights' `block_softmax_derivative`, attained under
    the stated `spread pooling`."""
    from tensor_engine.primitives.pool import Pool
    case = Pool().conformance_case()
    checks = case.measure("compression", ADAM)
    merged = ("W_in", "W_v", "W_z", "W_v2", "W_z2", "pooled_bias", "pooled_overlap_bias", "W_out")
    rows = {c.name: c for c in _damped(checks)}
    assert set(rows) == set(merged)
    # the pools' own biases and the maps building their logits: their gradient passes only the pooling weights
    graph = case.graph()
    logits = {op.param.name for pool in graph.ops if pool.kind == "pool" for op in (pool, pool.inputs[1].producer)}
    assert logits == {"W_z", "W_z2", "pooled_bias", "pooled_overlap_bias"}
    d = derive_for(graph, ADAM)
    assert SPREAD_POOLING in d.stated and not logits & d.unattained_grads[0]
    assert all(not c.undetermined and c.bound.side == "lower" and "is not derived" in c.incomplete
               for c in rows.values())
    level = ERROR_RATE / n_tests(checks)
    assert all(c.failure(case.allowance, level) is None for c in rows.values())


def _pooled(squash: bool = False, twice: bool = False, offset: bool = False, fixed: bool = False):
    """A dense input pooled over blocks growing along compression (``twice``: pooled again), read out (``squash``:
    through a sigmoid, an O(1) common input); ``offset``: a fixed per-position table added to the values, so a block's
    slots are not exchangeable; ``fixed``: blocks of 4."""
    g = Graph()
    feats, d = g.dim("feats"), g.dim("d", width=1)
    block = g.dim("block", base_size=4) if fixed else g.dim("block", compression=1)
    h = g.linear(g.input("x", feats, encoding="dense"), d, "W_in")
    v = g.linear(h, d, "W_v")
    if offset:
        v = g.add(v, g.linear(g.input("positions", g.dim("ctx"), encoding="position_index"), d, "pos_embed"), "v+pos")
    y = g.pool(v, g.linear(h, d, "W_z", zero_init=True), block, "pooled")
    if twice:
        y = g.pool(g.linear(y, d, "W_v2"), g.linear(y, d, "W_z2", zero_init=True), g.dim("block2", compression=1),
                   "pooled2")
    g.loss(g.linear(g.act(y, "sigmoid") if squash else y, g.dim("classes"), "W_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("graph, fitted", [(dict(fixed=True), []), (dict(), ["pooled"]),
                                           (dict(twice=True), ["pooled", "pooled2"])])
def test_a_pools_blocks_are_read_through_from_a_certified_or_stated_position(graph, fitted):
    """A pool's T // r blocks: the core certifies a position for an exact block (from T >= 4 on) and none for a free
    one, whose reads rest on the stated `BLOCKS_FIT` (`index_maps.fitted_blocks`), its floor passed on to the readout
    (and through a second pool). Either way the loss certainly reads every edge before the pool."""
    from tensor_engine import index_maps
    from tensor_engine.assumptions import BLOCKS_FIT
    from tensor_engine.solve import _branched, unproven_edges
    g = _pooled(**graph)
    assert [t.name for t in index_maps.fitted_blocks(g)] == fitted
    assert (BLOCKS_FIT in derive_for(g, ADAM).stated) is bool(fitted)
    assert not unproven_edges(g)
    assert index_maps.certified_from(g, _branched(g)) == (1 if fitted else 4)


def test_a_free_blocks_reads_rest_on_blocks_fit(monkeypatch):
    """Without `BLOCKS_FIT` no position of a free block's T // r is certain: every edge before the pool is unproven."""
    from tensor_engine import index_maps
    from tensor_engine.solve import unproven_edges
    monkeypatch.setattr(index_maps, "fitted_blocks", lambda graph: ())
    g = _pooled()
    assert {op.output.name for op in g.ops if (id(op), 0) in unproven_edges(g)} >= {"W_v", "W_z", "pooled"}


@pytest.mark.parametrize("graph", [dict(twice=True), dict(offset=True), dict(squash=True)])
def test_no_merged_mean_is_read_as_zero(graph):
    """Each parameter's readings keep its coherent reading, the mean over the fewest groups its terms are merged into
    open: a second pool's maps and bias over B T / (r1 r2), the first's over B T / r1. With a fixed per-position offset
    on the values (slot j of every block reads 1 + (-1)^j, say, out = 1: the bias's slot gradient is (-1)^j g / r, a
    mean wherever g has one) no noise reading applies either."""
    from tensor_engine.counts import position_counts
    from tensor_engine.solve import _at_other_scale, executed_eps_readings
    d = derive_for(_pooled(**graph), ADAM)
    other, counts = _at_other_scale(d), position_counts(d.graph)
    groups = {"W_z": "pooled", "pooled_bias": "pooled", "W_out": "pooled"}
    if graph.get("twice"):
        groups = {"W_z": "pooled2", "pooled_bias": "pooled2", "W_z2": "pooled2", "pooled2_bias": "pooled2",
                  "W_out": "pooled2"}
    readings = executed_eps_readings(d, ADAM, list(groups), frozenset())[0]
    for name, pool in groups.items():
        coherent = {d.assumptions.gradient_scale.value: d.params[name].grad,
                    other.assumptions.gradient_scale.value: other.params[name].grad}
        assert {r.scale: r.gradient for r in readings[name] if r.scale} == coherent, name
        assert {r.open_mean for r in readings[name]} == {counts[pool].scale}, name


# blocks of 8 to 128 positions over 32 x 128: past the small blocks' transient, the logits' map's mean visible
SQUASHED = dict(base={"feats": 16, "d": 32, "block": 8, "classes": 8}, ratios=(1, 4, 16), seq=128, batch=32,
                seeds=14)


@pytest.fixture(scope="module")
def squashed_logits():
    """W_z's damped row behind a sigmoid, and its eps's derived slope (the coherent reading) along compression."""
    checks = conformance(_pooled(squash=True), ADAM, "compression", **SQUASHED)
    (z,) = [c for c in _damped(checks) if c.name == "W_z"]
    rules = parameterize(derive_for(_pooled(squash=True), ADAM), ADAM)
    return checks, z, engine_slope(rules["W_z"].eps, "compression", SQUASHED["ratios"])


def test_a_logit_maps_eps_is_not_the_noise_where_its_mean_is_nonzero(squashed_logits):
    """Behind a sigmoid the classifier sends the pooled output a gradient g with a mean, and the logits' map reads its
    input's covariance with the values (they share h): its gradient's mean over the blocks is nonzero. Its eps keeps
    the coherent reading, a lower bound that passes."""
    checks, z, coherent = squashed_logits
    assert not z.undetermined, z.undetermined
    level = ERROR_RATE / n_tests(checks)
    assert z.bound.side == "lower" and z.engine == coherent == 0 and z.failure(SMALL_SIZES, level) is None


def test_the_noise_reading_of_a_logit_maps_eps_fails(squashed_logits):
    """The control on the one-sided (coherent) reading: the noise reading, 1/2 above it along compression, fails the
    same run."""
    from dataclasses import replace
    checks, z, coherent = squashed_logits
    assert not z.undetermined and z.bound.side == "lower"
    noise = replace(z, engine=coherent + 0.5, bound=None, incomplete=None, undetermined=None)
    assert noise.failure(SMALL_SIZES, ERROR_RATE / n_tests(checks)) is not None, noise


def test_an_eps_on_an_upper_bounded_gradient_names_the_claims_it_rests_on():
    """`solve.unattained_reasons`: the parameters only bounded above (`Derivation.unattained_grads`) name the claims
    whose unattained readings (`attainment.Unattained`: a `Claim.unattained` claim, an UPPER claim's upper-only term)
    cut their own use or an edge downstream of it, as the damped row's undetermined reason does."""
    from tensor_engine.claims import CLAIMS, Bounds
    from tensor_engine.primitives.hyper_residual import conformance_graph
    from tensor_engine.solve import unattained_reasons
    d = derive_for(conformance_graph(), ADAM, init_independent_of=())
    weak = d.unattained_grads[0]
    assert weak and all(unattained_reasons(d, name) for name in weak)
    assert all(CLAIMS[claim].unattained or CLAIMS[claim].bounds is Bounds.UPPER
               for name in weak for claim in unattained_reasons(d, name))


def test_a_unit_at_roundoff_is_reported_in_the_verdict():
    """A damped row whose units its dtype cannot resolve says so on its line and is not passed by `gate`."""
    check = validate.Check("damped", "w", -1.0, -1.0, 0.01, 8, unmeasured="unmeasured: unit 0 at roundoff at ratio 2")
    assert "unmeasured: unit 0 at roundoff" in str(check) and validate.gate([check], 0.15) == ([], [str(check)])


@pytest.mark.parametrize("read, dropped", [
    ((1, 2), "ratio 2: [], ratio 2: [], ratio 8: [1], ratio 8: [1]"),      # across the ratios
    ((1,), "ratio 2: [], ratio 2: [1], ratio 8: [1], ratio 8: [1]"),       # across the seeds at one ratio
    ((), None)])
def test_a_damped_row_dropping_different_units_at_roundoff_is_undetermined(read, dropped, monkeypatch):
    """Each parameter given a second damped unit, half its first, at roundoff in float32: read again stable at some
    (ratio, seed) runs (``read``, in run order) but unread at others, the limiting unit would switch between them (a
    slope of no single quantity), so every damped row is undetermined, not fitted: its coverage lost
    (`Unresolved.MIXED_ROUNDOFF`) and `gate` leaves it unresolved, no failure; unread at every run, the same unit is
    dropped everywhere and the row is still judged (and passes, never as a pass: `Check.unmeasured`)."""
    real_smallest, calls = validate.smallest_damped, []

    def smallest(steps, blocks):
        sizes, _ = real_smallest(steps, blocks)
        return ({name: units + [math.inf] for name, units in sizes.items()},
                {name: {len(units): {len(steps) - 1: validate.AtRoundoff(1e-7)}} for name, units in sizes.items()})

    def resolved(sizes, roundoff, narrow, wide):
        calls.append(None)
        if len(calls) in read:      # stable in float64: read
            for units in sizes.values():
                units[-1] = units[0] / 2
            return set()
        return {(name, len(units) - 1) for name, units in sizes.items()}
    monkeypatch.setattr(validate, "smallest_damped", smallest)
    monkeypatch.setattr(validate, "resolved_roundoff", resolved)
    ratios = (2, 8)
    d, rules, data, executed = validate.measure(mlp(), ADAM, "width", ratios=ratios, base_depth={}, seeds=2,
                                                **{k: MLP[k] for k in ("base", "batch", "seq")})
    assert len(calls) == 4
    rows = _damped(validate.compare(d.graph, d, "width", ratios, data, rules, executed=executed))
    assert {c.name for c in rows} == set(rules)
    for c in rows:
        if dropped:
            assert f"its units unread at roundoff differ across the ratios or seeds ({dropped})" in c.undetermined
            assert validate.Unresolved.MIXED_ROUNDOFF in c.unresolved, c
            assert validate.gate([c], ALLOWANCE, ERROR_RATE) == ([], [str(c)]) and not validate.fired([c], ALLOWANCE)
        else:
            assert c.undetermined is None and c.unmeasured and c.failure(ALLOWANCE, ERROR_RATE) is None, c


def test_measuring_the_damped_statistic_leaves_every_other_measurement_alone(monkeypatch):
    """`measure` with its damped records turned off steps and measures the same: every forward, gradient, parameter
    and change row equal to the bit."""
    def rows(data):
        return {ratio: {key: v for key, v in by.items() if key[0] != "damped"} for ratio, by in data.items()}
    kwargs = dict(ratios=(2, 8), base={"in": 32, "hidden": 32, "out": 32}, base_depth={}, batch=2, seq=2, seeds=2)
    recorded = validate.measure(mlp(), ADAM, "width", **kwargs)[2]

    class Unrecorded(EngineOptimizer):
        def __init__(self, groups, **options):
            super().__init__(groups, **{**options, "record_damping": False})
            self.damped = {}
    monkeypatch.setattr(validate, "EngineOptimizer", Unrecorded)
    plain = validate.measure(mlp(), ADAM, "width", **kwargs)[2]
    assert any(key[0] == "damped" for key in recorded[2]) and rows(recorded) == rows(plain)


# hidden widths 64-1024 at batch 1 x 1 position: as tests/test_conformance.py's MLP cases
MLP = dict(ratios=(2, 8, 32), base={"in": 32, "hidden": 32, "out": 32}, batch=1, seq=1, seeds=8)
ALLOWANCE = 0.15            # tests/test_conformance.py's MLP_SIZES
SEED_SETS = 8
FAMILIES = {"adam": (ADAM, Elementwise), "adafactor": (ADAFACTOR, Elementwise), "ademamix": (ADEMAMIX, Elementwise),
            "muon": (MUON, Orthogonal), "shampoo": (SHAMPOO, Kronecker), "soap": (SOAP, Rotated),
            "normuon": (NORMUON, PostSecondMoment)}
SHIFT = Mono.of(width=Fraction(1, 2))        # a planted eps fault: n^(1/2) per gradient power too large


def _damped(checks):
    return [c for c in checks if c.quantity == "damped"]


def _gated(checks) -> tuple[set[str], set[str], set[str]]:
    """The damped rows the production `gate` (over the run's every check) rejects, finds underpowered, and those it
    cannot gate (undetermined: an eps crossover, `Transform.eps_crossovers`)."""
    failing, underpowered = (set(found) for found in validate.gate(checks, ALLOWANCE))
    level = ERROR_RATE / n_tests(checks)
    determined = [c for c in _damped(checks) if c.undetermined is None]
    return ({c.name for c in determined if c.failure(ALLOWANCE, level) in failing},
            {c.name for c in determined if any(u.startswith(str(c) + ":") for u in underpowered)},
            {c.name for c in _damped(checks) if c.undetermined is not None})


def _crossed(optimizer, step):
    """The MLP's eps parameters whose eps crossovers (`Optimizer.eps_crossovers`) bound step ``step`` along width."""
    d = derive_for(validate.at_measurement(mlp(), MLP["base"], {}, batch=MLP["batch"], seq=MLP["seq"]), optimizer)
    return {name for name in eps_params(d, optimizer) for c in optimizer.eps_crossovers(d.params[name].param,
                                                                                          d.params[name].geometry)
            if c.axis == "width" and c.applies(step)}


@pytest.mark.parametrize("step", [1, 3])
def test_the_damped_rows_hold_their_error_rate_under_the_null(step):
    """The null at the operating point: the shipped engine on an MLP, SEED_SETS seed sets of each damped family held out
    from the planted runs', measured at steps 1 and 3. The production gate (ERROR_RATE over the run's every test, plus
    the finite-size allowance) rejects a damped row in at most the binomial 99.9% quantile of the runs at the damped
    rows' share of that rate (underpowered rows are no rejection: the planted test holds their power at the fault's
    size); the rows across an eps crossover (SOAP's matrices past step one) are undetermined, naming their premise."""
    families = list(FAMILIES.values())
    runs = [(optimizer, conformance(mlp(), optimizer, "width", **MLP, step=step,
                                    seed_offset=MLP["seeds"] * (SEED_SETS * i + k + 1)))
            for i, (optimizer, _) in enumerate(families) for k in range(SEED_SETS)]
    for optimizer, checks in runs:
        assert _gated(checks)[2] == _crossed(optimizer, step)
        assert all(EIGENBASIS_DIAGONAL_GRADIENT.name in c.undetermined for c in _damped(checks) if c.undetermined)
    assert _crossed(SOAP, 3) and not _crossed(SOAP, 1)
    share = max(ERROR_RATE * n_tests([c for c in _damped(checks) if c.undetermined is None]) / n_tests(checks)
                for _, checks in runs)
    rejections = sum(bool(_gated(checks)[0]) for _, checks in runs)
    assert rejections <= scipy.stats.binom.ppf(0.999, len(runs), share)


def _planted(monkeypatch, family_class, shift):
    """``family_class``'s eps rule moved by ``shift`` per gradient power of the quantity it damps (its declared grade)."""
    original = family_class.eps

    def shifted(self, g, fi, fo):
        e = original(self, g, fi, fo)
        return None if e is None else e + shift * max(q.grade.gradient for q in self.damping)
    monkeypatch.setattr(family_class, "eps", shifted)


@pytest.mark.parametrize("sign", [1, -1], ids=["too large", "too small"])
@pytest.mark.parametrize("step", [1, 3])
@pytest.mark.parametrize("family", FAMILIES)
def test_a_planted_eps_fault_fires_on_exactly_the_parameters_it_moves(monkeypatch, family, step, sign):
    """The family's eps rule planted n^(1/2) too large or too small per gradient power of the quantity it damps: on the
    MLP every damped row is sized on a reading its steps observe (two-sided), and the production gate fails exactly the
    damped rows of the parameters whose rendered eps it moves (SOAP's matrices past step one aside: undetermined),
    measured after the first step and after the third (the smallest reading over the steps, `validate.smallest_damped`).
    """
    optimizer, family_class = FAMILIES[family]
    graph = mlp()
    clean = parameterize(derive_for(graph, optimizer), optimizer)
    crossed = _crossed(optimizer, step)      # a planted eps may meet the reading past the crossover there
    _planted(monkeypatch, family_class, SHIFT * sign)
    planted = parameterize(derive_for(graph, optimizer), optimizer)
    moved = {name for name, rule in planted.items() if rule.eps != clean[name].eps}
    assert moved
    checks = conformance(graph, optimizer, "width", **MLP, step=step)
    assert all(c.bound is None for c in _damped(checks))
    assert _gated(checks)[2] <= crossed and _gated(checks)[0] == moved - crossed
    level = ERROR_RATE / n_tests(checks)
    shift = {name: abs(engine_slope(planted[name].eps, "width", MLP["ratios"])
                       - engine_slope(clean[name].eps, "width", MLP["ratios"])) for name in moved}
    assert all(ALLOWANCE + c.margin(level) < shift[c.name] for c in _damped(checks) if c.name in moved - crossed)


# a stack read from an outer readout: the solver derives no reading Adam's eps is sized on (`solve.eps_readings`)
STACK = dict(ratios=(2, 4, 8), base={"a": 32, "b": 32, "f": 32, "in": 32, "out": 32}, base_depth={"mid": 2}, batch=1,
             seq=1, seeds=8)


def test_a_sizing_reading_the_steps_do_not_observe_leaves_the_row_one_sided_and_incomplete(monkeypatch):
    """The control: where eps's sizing reading is not one the measured steps make, its damped row is a lower bound
    reporting incomplete coverage, so an eps planted too small (its open side) fires nothing."""
    assert not _gated(conformance(readout_into_stack(), ADAM, "depth", **STACK))[0]
    _planted(monkeypatch, Elementwise, -Mono.of(depth=Fraction(1, 2)))
    checks = conformance(readout_into_stack(), ADAM, "depth", **STACK)
    assert all(c.bound is not None and c.bound.side == "lower" and c.incomplete for c in _damped(checks))
    assert not _gated(checks)[0]


def test_a_training_scale_run_observes_only_the_steps_it_executes():
    """A projection feeding a normaliser has a larger gradient at init than in training (tests/test_gradient_peak.py):
    eps sized at the training reading is not observed by a fresh model's first step, whatever scale the rows compare
    with, so the row is a lower bound ceiled at step one's reading, and it passes."""
    from tests.test_gradient_peak import normalised_projection
    base = {"vocab": 32, "d_model": 32, "k": 8}
    for scale in ("training", "init"):
        checks = conformance(normalised_projection(), ADAM, "width", ratios=(1, 2, 4, 8), base=base, batch=2, seq=4,
                             seeds=8, gradient_scale=scale)
        (row,) = (c for c in _damped(checks) if c.name == "W_r")
        assert row.bound.side == "lower" and row.incomplete and row.ceiling == pytest.approx(0.5)
        assert row.failure(ALLOWANCE, ERROR_RATE / n_tests(checks)) is None


def test_compare_reads_the_damped_history_its_step_covers(monkeypatch):
    """`validate.compare` given `measure`'s data at step 3 sides its damped rows by steps 1..3, the history the
    statistic is the smallest over (`smallest_damped`), and reproduces `conformance`'s rows there."""
    kwargs = dict(ratios=(2, 8, 32), base={"in": 32, "hidden": 32, "out": 32}, batch=1, seq=1, seeds=4)
    d, rules, data, executed = validate.measure(mlp(), ADAM, "width", step=3, base_depth={}, **kwargs)
    covered, bounds = [], validate.damped_bounds

    def spied(*args):
        covered.append(args[4].steps)
        return bounds(*args)
    monkeypatch.setattr(validate, "damped_bounds", spied)
    rows = validate.compare(d.graph, d, "width", kwargs["ratios"], data, rules, executed=executed)
    assert covered == [3] and executed.steps == 3
    direct = conformance(mlp(), ADAM, "width", step=3, **kwargs)
    assert [str(c) for c in _damped(rows)] == [str(c) for c in _damped(direct)] and _damped(rows)


def test_compare_keeps_the_units_its_measurement_left_unmeasured():
    """A sparse top-1 sweep at one token per seed: each seed's live expert is one no other seed routes to, so the
    experts' damped rows are unmeasured (`limiting_unit`). `validate.compare` given `measure`'s `Executed` keeps that
    flag on every row, as `conformance` does; their experts grow with width at one position per step, across their
    routed selection's crossover and outside their selection's tail bound (`route.SelectionTail`), so they are
    undetermined, and `gate` passes neither row: it leaves them unresolved."""
    kwargs = dict(ratios=(2, 4, 8), base={"vocab": 16, "d_model": 16, "ff": 16, "experts": 1, "topk": 1}, batch=1,
                  seq=1, seeds=4)
    d, rules, data, executed = validate.measure(models.topk_moe(True), ADAM, "width", base_depth={}, **kwargs)
    assert set(executed.unmeasured) == {"expert_up", "expert_down"}
    rows = {c.name: c for c in _damped(validate.compare(d.graph, d, "width", kwargs["ratios"], data, rules,
                                                        executed=executed))}
    direct = {c.name: c for c in _damped(conformance(models.topk_moe(True), ADAM, "width", **kwargs))}
    assert {n: (str(c), c.undetermined, c.unmeasured) for n, c in rows.items()} == {
        n: (str(c), c.undetermined, c.unmeasured) for n, c in direct.items()}
    failing, unresolved = validate.gate(list(rows.values()), SMALL_SIZES)
    assert failing == []
    for name, why in executed.unmeasured.items():
        assert rows[name].unmeasured == why and "routed member selected" in rows[name].undetermined
        assert LIMITING_MEMBER_TAIL.name in rows[name].undetermined
        assert str(rows[name]) in unresolved


def test_compare_leaves_a_determined_row_with_an_unmeasured_unit_unresolved():
    """A determined damped row whose measurement left a unit unread (`Executed.unmeasured`, here marked on the MLP's
    own run): `compare` keeps the flag and `gate` neither passes nor fails it, but leaves it unresolved. A guard of the
    path the sparse case above no longer takes (its rows are crossed)."""
    d, rules, data, executed = validate.measure(mlp(), ADAM, "width", base_depth={}, **MLP)
    why = "unmeasured: unit 0 at roundoff at ratio 2"
    flagged = replace(executed, unmeasured={"W_in": why})
    rows = {c.name: c for c in _damped(validate.compare(d.graph, d, "width", MLP["ratios"], data, rules,
                                                        executed=flagged))}
    plain = {c.name: c for c in _damped(validate.compare(d.graph, d, "width", MLP["ratios"], data, rules,
                                                         executed=executed))}
    row = rows["W_in"]
    assert row.undetermined is None and row.unmeasured == why and plain["W_in"].unmeasured is None
    failing, unresolved = validate.gate([row], ALLOWANCE)
    assert validate.gate([plain["W_in"]], ALLOWANCE) == ([], [])       # the run's own row passes
    assert failing == [] and unresolved == [str(row)]
    assert {n for n, c in rows.items() if c.unmeasured is not None} == {"W_in"}


def test_an_undamped_optimizer_has_no_damped_rows():
    assert not _damped(conformance(mlp(), LION, "width", **{**MLP, "seeds": 2}))


@pytest.mark.parametrize("case", list(wave7_cases.WAVE7))
def test_wave_7s_eps_cases_and_their_controls_pass(case):
    """Wave 7's eps cases, each a blind loss, and their controls: N1 (paths cancelling at init), N2 (SOAP's fused
    matrix) and N3 (a pre-stack parameter's depth reading) pass, as do the controls (a single-path loss, Muon,
    Shampoo and per-slice Adam on the fused matrix, a mean read): the production gate, at the run's every test, fails
    and leaves unresolved no damped row."""
    for checks in wave7_cases.checks(case).values():
        damped = [c for c in checks if c.quantity == "damped"]
        failing, unresolved = validate.gate(damped, SMALL_SIZES, ERROR_RATE / n_tests(checks))
        assert damped and failing == [] and unresolved == []
