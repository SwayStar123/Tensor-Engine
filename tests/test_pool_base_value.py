"""The pool's premised base-value lower bound (`Pool.base_value`, claims.POOLED_BASE_LOWER): the engine's value against
the claim's formula, the shipped torch pool against it on adversarial inputs, the guards (conservative: a refused pair,
such as tied maps, may still satisfy the bound) and the check of the logit scale the bound is premised on."""
import math
from dataclasses import replace
from unittest import mock

import pytest
import torch
from scipy import integrate, stats

from tensor_engine import ADAM, SGD, Graph, derive_for, parameterize
from tensor_engine.assumptions import POOL_OUTPUT_CHECK
from tensor_engine.exponents import Mono
from tensor_engine.crossover import FLOORED_DIVISOR
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.rules_data import _crossovers
from tensor_engine.parameterization import DerivationError, require_branch
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives import pool as pool_module
from tensor_engine.primitives.base import (AT_LEAST, UNIT, Premise, UnsupportedFirstStepError, declared_base,
                                          floor_bound, lower_premises, premised_base)
from tensor_engine.primitives.pool import LOGIT_SHARE, pool, tail_mean
from tensor_engine.validate import ShippedModel, pool_output_floor
from tests.first_step_graphs import pool_graph
from tests.step_constants_cases import predict
from tests.test_norm_eps_dominance import Replayed, _base_sizes

D_IN, CHANNELS, BATCH, POSITIONS, SEEDS = 32, 8, 64, 64, 6
KINDS = ("iid", "alternating", "copies", "rank_one_zero_sum")
CASES = ((2, False), (4, True), (16, False))


def _graph(ratio, overlap=False, bias=True, zero_init=True, other_logit_input=False, tie=False, act=False,
           same=False):
    """input -> RMSNorm -> values and logits maps -> pool; returns (graph, pool output, values map, logits map)."""
    g = Graph()
    feats, d, d2 = g.dim("feats", base_size=D_IN), g.dim("d", base_size=CHANNELS), g.dim("d2", base_size=2 * CHANNELS)
    h = g.norm(g.input("x", feats, encoding="dense"), "h", gain=False, eps=0)
    h_z = g.norm(g.input("y", g.dim("feats_z", base_size=D_IN), encoding="dense"), "h_z", gain=False,
                 eps=0) if other_logit_input else h
    width = d2 if overlap else d
    values = g.linear(h, width, "Wv")
    if act:
        values = g.act(values, "tanh", name="v_act")
    logits = values if same else g.linear(h_z, width, "Wz", shared="Wv" if tie else None)
    out = g.pool(values, logits, g.dim("block", base_size=ratio), "p", overlap=overlap, bias=bias,
                 out=(d,) if overlap else None, zero_init=zero_init)
    return g, out, values, logits


def _rows(kind, ratio, gen):
    u = torch.randn(BATCH, 1, D_IN, generator=gen, dtype=torch.float64)
    sign = (-1.0) ** torch.arange(POSITIONS).view(1, -1, 1)
    if kind == "iid":
        x = torch.randn(BATCH, POSITIONS, D_IN, generator=gen, dtype=torch.float64)
    elif kind == "alternating":
        x = u * sign
    elif kind == "copies":
        x = u.expand(BATCH, POSITIONS, D_IN)
    else:
        rank = torch.rand(BATCH, POSITIONS // ratio, ratio, generator=gen).argsort(-1).argsort(-1)
        x = u * torch.where(rank < ratio // 2, 1.0, -1.0).reshape(BATCH, POSITIONS, 1).double()
    return x / x.pow(2).mean(-1, keepdim=True).sqrt()


def _pooled(logits, ratio, overlap):
    """The logits the claim's Z averages: complete blocks' slots each output pools from its own block."""
    logits = logits[:, :POSITIONS // ratio * ratio]
    return logits[..., logits.shape[-1] // 2:] if overlap else logits


def _executed(rows_v, rows_z, ratio, overlap, scale, gen):
    """(executed E out^2, the values' mean square V, the logits' Z, both over `_pooled`) for one weight draw;
    s_z = scale^2 s_v."""
    width = CHANNELS * (2 if overlap else 1)
    w_v, w_z = (torch.randn(width, D_IN, generator=gen, dtype=torch.float64) / math.sqrt(D_IN) for _ in range(2))
    logits = rows_z @ (scale * w_z).T
    values = rows_v @ w_v.T
    out = pool(values, logits, ratio, overlap=overlap)
    return (out.pow(2).mean().item(), _pooled(values, ratio, overlap).pow(2).mean().item(),
            _pooled(logits, ratio, overlap).pow(2).mean().item())


def _averaged(kind_v, kind_z, ratio, overlap, scale):
    """(mean executed E out^2, mean V, mean Z) over `SEEDS` draws."""
    gen = torch.Generator().manual_seed(7)
    runs = []
    for _ in range(SEEDS):
        rows_v = _rows(kind_v, ratio, gen)
        rows_z = rows_v if kind_z is None else _rows(kind_z, ratio, gen)
        runs.append(_executed(rows_v, rows_z, ratio, overlap, scale, gen))
    return tuple(sum(r[i] for r in runs) / SEEDS for i in range(3))


def _claim(v, z, ratio, overlap, scale):
    """claims.POOLED_BASE_LOWER's (s_v / s_z) f(Z) / n at the executed Z, and the engine's premised form V f(Z_0) /
    (Z_0 n) at the executed V and Z_0 = (LOGIT_SHARE sqrt Z)^2."""
    n, c = ratio * (2 if overlap else 1), math.log(ratio * (2 if overlap else 1))
    z0 = (LOGIT_SHARE * math.sqrt(z)) ** 2
    return tail_mean(math.sqrt(z), c) ** 2 / (scale ** 2 * n), v * tail_mean(math.sqrt(z0), c) ** 2 / (z0 * n)


def test_tail_mean_is_the_gaussian_tail_integral():
    """`tail_mean` against quadrature of (rho x - c)_+ phi(x), independent of its closed form."""
    for rho, c in ((0.3, 0.0), (1.0, math.log(2)), (2.5, math.log(8)), (0.7, 3.0), (5.0, 1.0)):
        quad, _ = integrate.quad(lambda x: (rho * x - c) * stats.norm.pdf(x), c / rho, math.inf)
        assert tail_mean(rho, c) == pytest.approx(quad, rel=1e-9)
    assert tail_mean(0.1, 3.01) == 0.0 < tail_mean(0.1, 2.99)      # past c / rho = 30: 0, below the subnormal noise


@pytest.mark.parametrize("ratio,overlap,bias,factors", [(2, False, True, (1, 1)), (4, True, True, (1, 1)),
                                                        (2, False, False, (1, 1)), (4, True, True, (2.0, 0.5))])
def test_a_pools_lower_base_is_the_claims_bound_premised_on_its_logit_scale(ratio, overlap, bias, factors):
    """A pool of fresh maps of one normed input (zero-init bias or none) gets the claim's (s_v / s_z) f(Z_0) / n with
    s_v / s_z the maps' base values' ratio and Z_0 = (LOGIT_SHARE z_base)^2, AT_LEAST, premised on the executed output
    keeping it; no declared base."""
    g, out, values, logits = _graph(ratio, overlap, bias)
    values.producer.attrs["base_factor"], logits.producer.attrs["base_factor"] = factors
    n = ratio * (2 if overlap else 1)
    v_base, z_base = declared_base(values, g).value, declared_base(logits, g).value
    floor = LOGIT_SHARE * z_base
    base = premised_base(out, g)
    claimed = (v_base / z_base) ** 2 * tail_mean(floor, math.log(n)) ** 2 / n     # (s_v / s_z) f(Z_0) / n
    assert declared_base(out, g) is None and base.side == AT_LEAST
    assert base.value ** 2 == pytest.approx(claimed, rel=1e-12)
    assert base.premises == {Premise(POOL_OUTPUT_CHECK, out.name, base.value)}


@pytest.mark.parametrize("scale", (0.3, 1.0, 3.0))
@pytest.mark.parametrize("ratio,overlap", CASES)
@pytest.mark.parametrize("kind", KINDS)
def test_the_executed_pool_meets_the_claim_and_its_premised_form(kind, ratio, overlap, scale):
    """The shipped pool's output power on adversarial inputs is at least the claim's bound at the executed Z and the
    premised form V f(Z_0) / (Z_0 n) at the executed V and Z_0 = (LOGIT_SHARE sqrt Z)^2."""
    power, v, z = _averaged(kind, None, ratio, overlap, scale)
    assert all(power >= form for form in _claim(v, z, ratio, overlap, scale))


@pytest.mark.parametrize("scale", (0.1, 0.3))
def test_a_bound_without_the_log_n_shift_exceeds_the_executed_power_so_the_executed_check_has_power(scale):
    """Zero-sum rank-one rows at n = 2 pool to less than the shift-free bound (tail_mean(rho, 0)^2 / n at the logits'
    RMS): the executed comparison would fire on that planted fault."""
    power, _, z = _averaged("rank_one_zero_sum", None, 2, False, scale)
    inflated = tail_mean(math.sqrt(z), 0.0) ** 2 / (scale ** 2 * 2)
    assert inflated > power


@pytest.mark.parametrize("ratio", (2, 16))
def test_logits_of_another_input_break_the_bound_and_the_engine_declines(ratio):
    """Logits reading another input (constant over a block) pool alternating values to zero, below the formula; None."""
    power, v, z = _averaged("alternating", "copies", ratio, False, 0.3)
    assert power < _claim(v, z, ratio, False, 0.3)[0]
    g, out, _, _ = _graph(ratio, other_logit_input=True)
    assert premised_base(out, g) is None


@pytest.mark.parametrize("variant", ({"tie": True}, {"bias": True, "zero_init": False}, {"act": True}, {"same": True}))
def test_unfresh_producers_a_nonzero_bias_or_values_as_logits_get_no_bound(variant):
    """Tied maps, a constant-initialised bias, values through a nonlinearity and one tensor as both values and logits
    each get no bound."""
    g, out, _, _ = _graph(2, **variant)
    assert premised_base(out, g) is None


def test_a_planted_shared_input_guard_makes_the_engine_claim_what_the_executed_pool_violates():
    """`_shared_fresh_maps` accepting producers of different inputs: the engine claims a premised value the executed
    pool (logits of another input, constant within blocks, pooling alternating values to zero) falls below."""
    g, out, _, _ = _graph(2, other_logit_input=True)
    real = pool_module._fresh_map

    def lax(op):
        values, logits = (real(t) for t in op.inputs)
        return None if values is None or logits is None else (values, logits)

    with mock.patch.object(pool_module, "_shared_fresh_maps", lax):
        claimed = premised_base(out, g)
    assert claimed is not None and claimed.side == AT_LEAST and claimed.premises
    power, _, _ = _averaged("alternating", "copies", 2, False, 1.0)
    assert math.sqrt(power) < claimed.value


def test_a_one_slot_pool_keeps_its_values_base():
    """With one slot a block the pool's output is its values: the same base."""
    g, out, values, _ = _graph(1)
    assert declared_base(out, g) == declared_base(values, g)


def _alternating(x):
    """Values +1, -1 along the positions, shaped as ``x``."""
    return (-1.0) ** torch.arange(x.shape[1]).view(1, -1, *[1] * (x.ndim - 2)) * torch.ones_like(x)


def _floored(g, out):
    """``out`` feeding a floored norm through s, so a location rests on its premise."""
    g.loss(g.linear(g.norm(g.scale(out, Mono.of(width=-1), "s"), "n", eps=1e-6), g.dim("o", base_size=4), "Wo"),
           CROSS_ENTROPY)


def _checked(ratio=2, overlap=False, output=None, cancelling=False, values_rms=None):
    """`pool_output_floor` of a pool whose output feeds a floored norm through s (so its location rests on the
    premise), the executed output s reads mapped by ``output`` (None: as executed), its values map's base RMS
    ``values_rms`` (None: its init's). ``cancelling``: Codex's counterexample, the pool executing values +1, -1 over
    each block at equal logits 1, each RMS above its floor, so its output is 0."""
    g, out, values, _ = _graph(ratio, overlap)
    if values_rms is not None:
        values.producer.attrs["base_factor"] = values_rms / declared_base(values, g).value
    _floored(g, out)
    d = derive_for(g, ADAM)
    shipped = ShippedModel(d, ADAM, _base_sizes(d, 1), batch=4, seq=8, inputs_are_data=True)

    pooling = next(o for o in d.graph.ops if o.kind == "pool")

    def cancelling_inputs(xs):
        return (_alternating(xs[0]), torch.ones_like(xs[1]), *xs[2:])

    def executions(ops, seed):
        found = shipped.executions([*ops, pooling], seed)
        if cancelling:      # Codex's inputs executed by the pool; s reads its output
            found[pooling] = [(cancelling_inputs(xs), w, ctx) for xs, w, ctx in found[pooling]]
            outs = [PRIMITIVES["pool"].run(pooling, xs, w, ctx) for xs, w, ctx in found[pooling]]

        def read(op, i, xs):
            if op.output.name != "s":
                return xs
            return (outs[i] if cancelling else xs[0] if output is None else output(xs[0]), *xs[1:])
        return {op: [(read(op, i, xs), w, ctx) for i, (xs, w, ctx) in enumerate(execs)]
                for op, execs in found.items() if op in ops}
    return pool_output_floor(Replayed(d, executions), seeds=SEEDS), d, executions


@pytest.mark.parametrize("ratio,overlap", ((2, False), (4, True)))
def test_the_pool_output_check_confirms_its_executed_output_and_refutes_a_shrunk_one(ratio, overlap):
    """Executed at its unit constants the pooled output keeps its premised base value: confirmed. Scaled below its
    smallest margin, every margin scales with it and falls below 1: refuted."""
    kept = _checked(ratio, overlap)[0]
    (found,) = kept.margins.values()
    assert kept.confirmed and not kept.unmeasured
    factor = 0.9 / max(found)
    (shrunk,) = (scaled := _checked(ratio, overlap, lambda x: factor * x)[0]).margins.values()
    assert shrunk == pytest.approx(tuple(factor * m for m in found), rel=1e-9) and not scaled.confirmed


def test_a_non_finite_pool_output_refutes_its_premise():
    """A NaN output is no evidence the floor holds: refuted, never skipped."""
    reading = _checked(output=lambda x: x * math.nan)[0]
    assert reading.refuted and all(math.isnan(m) for ms in reading.margins.values() for m in ms)


def test_a_pool_output_with_an_infinite_entry_refutes_its_premise():
    """One +inf entry, no NaN: its RMS is infinite, above any floor, yet no evidence the floor holds: refuted."""
    def infinite(x):
        x = x.clone(memory_format=torch.contiguous_format)
        x.view(-1)[0] = math.inf
        return x
    reading = _checked(output=infinite)[0]
    assert reading.refuted and all(math.isnan(m) for ms in reading.margins.values() for m in ms)


def test_the_pool_premise_a_location_rests_on_names_its_share_and_its_gaussian_law():
    """The stated premise (`assumptions.pool_output_floored`) names `LOGIT_SHARE` and the Gaussian logit-map law the
    claim's population moment is read under."""
    g, out, _, _ = _graph(2)
    _floored(g, out)
    d = derive_for(g, ADAM)
    (premise,) = {s for c in d.crossovers["forward", "n"] for s in c.under if s.check == POOL_OUTPUT_CHECK}
    assert premise in d.stated
    assert f"share {LOGIT_SHARE:g}" in premise.statement and "Gaussian logit-map entries" in premise.statement


def test_a_pool_bound_below_the_float_range_places_no_location():
    """Two slots at logit base RMS 0.04: log 2 / (`LOGIT_SHARE` 0.04) > 30, so `tail_mean` underflows to 0 and the pool
    gets no base value; the positive-eps norm its width-scaled output feeds derives, its crossover unlocated."""
    g, out, _, logits = _graph(2)
    logits.producer.attrs["base_factor"] = 0.04 / declared_base(logits, g).value
    assert tail_mean(LOGIT_SHARE * 0.04, math.log(2)) == 0.0
    _floored(g, out)
    assert premised_base(out, g) is None
    found = derive_for(g, ADAM).crossovers["forward", "n"]
    assert found and all(c.crossover is None for c in found)


def test_a_logit_floor_below_the_float_range_places_no_location():
    """At the smallest positive logit base RMS, `LOGIT_SHARE` of it rounds to 0 (no Gaussian tail of scale 0): the
    pool gets no base value and the norm its output feeds derives, its crossover unlocated."""
    g, out, _, logits = _graph(2)
    logits.producer.attrs["base_factor"] = 5e-324 / declared_base(logits, g).value
    assert declared_base(logits, g).value == 5e-324 and LOGIT_SHARE * 5e-324 == 0
    _floored(g, out)
    assert premised_base(out, g) is None
    found = derive_for(g, ADAM).crossovers["forward", "n"]
    assert found and all(c.crossover is None for c in found)


def test_a_pool_bound_whose_square_overflows_places_no_location():
    """Values at base RMS 1e160: the pool's bound (~1e158) is finite, its square, the floor's moment, is not: the norm
    its output feeds derives, its crossover unlocated."""
    g, out, values, _ = _graph(2)
    values.producer.attrs["base_factor"] = 1e160 / declared_base(values, g).value
    _floored(g, out)
    assert math.isfinite(bound := premised_base(out, g).value) and bound * bound == math.inf
    found = derive_for(g, ADAM).crossovers["forward", "n"]
    assert found and all(c.crossover is None for c in found)


def test_a_dense_input_whose_moment_overflows_leaves_its_floored_norm_unread():
    """Codex's case: a dense input of exact base RMS 1 scaled by 1e160 into a floored norm: the moment's square
    overflows, so its ratio to eps is unknown: no floor-bound branch, the eps moment read at the unit base constant,
    its crossover unlocated."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("feats", base_size=8), encoding="dense"), g.dim("d", base_size=8), "W")
    h.producer.attrs["base_factor"] = 1e160 / declared_base(h, g).value
    n = g.norm(g.scale(h, Mono.of(width=-1), "s"), "n", eps=1e-6)
    g.loss(g.linear(n, g.dim("o", base_size=4), "Wo"), CROSS_ENTROPY)
    assert (rms := declared_base(h, g).value) * rms == math.inf and not floor_bound(n.producer)
    assert PRIMITIVES["norm"].eps_moment(n.producer, [Mono.of()], [declared_base(n.producer.inputs[0], g)])[2] == UNIT
    found = derive_for(g, ADAM).crossovers["forward", "n"]
    assert found and all(c.crossover is None for c in found)


def test_finite_entries_whose_squares_overflow_keep_their_rms():
    """Codex's case at a premised value ~1.3e154: one entry 1.4e154, the rest 0, so the RMS is below the floor, though
    the entry's square overflows: refuted, not passed on an infinite RMS."""
    def spike(x):
        y = torch.zeros_like(x)
        y.view(-1)[0] = 1.4e154
        return y
    found, d, _ = _checked(values_rms=1e156, output=spike)
    bound = premised_base(d.graph.tensors["p"], d.graph).value
    assert 1.4e154 * 1.4e154 == math.inf and 1.4e154 / math.sqrt(2) < bound < 1.4e154
    assert found.refuted and all(m < 1 for ms in found.margins.values() for m in ms)


def test_a_pool_whose_output_cancels_is_refuted_though_its_values_and_logits_keep_their_floors():
    """Codex's counterexample: values +1, -1 over a block at equal logits keep each input's RMS at 1, at least
    `LOGIT_SHARE` of its base value (what an input-RMS check read), yet the pooled output is 0: refuted."""
    reading, d, executions = _checked(cancelling=True)
    op = next(o for o in d.graph.ops if o.kind == "pool")
    for xs, *_ in executions([op], 0)[op]:
        assert all(x.pow(2).mean().sqrt() >= LOGIT_SHARE * declared_base(t, d.graph).value
                   for x, t in zip(xs[:2], op.inputs))
    assert reading.refuted == (op.output.name,) and set(reading.margins[op.output.name]) == {0.0}


class _AtWidth(Replayed):
    """`Replayed` named a build off the base (`UserModule.ratios`): 4x its width."""
    ratios = {"width": 4}


def test_a_pool_cancelling_only_at_the_target_build_is_refused_there():
    """pool -> width^-1 scale -> norm -> readout: the base pool keeps its premised value, the 4x-width pool executes
    opposite values at equal logits and pools to 0, and no floor-row premise guards the norm. The location is placed
    from the base value and applied at the target, so the premise is read at both: held at the base alone, refuted
    once the target is read too."""
    from tensor_engine.validate import premise_readings
    _, d, executions = _checked()
    pooling = next(o for o in d.graph.ops if o.kind == "pool")
    pooled = pooling.output.name

    def cancelling(ops, seed):      # the target's pool executed on values +1, -1 over each block at equal logits
        found = executions([*ops, pooling], seed)
        outs = [PRIMITIVES["pool"].run(pooling, (_alternating(xs[0]), torch.ones_like(xs[1]), *xs[2:]), w, ctx)
                for xs, w, ctx in found[pooling]]
        return {op: [((outs[i], *xs[1:]) if op.output.name == "s" else xs, w, ctx)
                     for i, (xs, w, ctx) in enumerate(found[op])] for op in ops}
    base, target = Replayed(d, executions), _AtWidth(d, cancelling)
    assert set(premise_readings(base)) == {POOL_OUTPUT_CHECK}
    assert premise_readings(base)[POOL_OUTPUT_CHECK].held == {pooled}
    both = premise_readings(target, base, seeds=SEEDS)[POOL_OUTPUT_CHECK]
    assert both.refuted == (pooled,) and not both.held


def test_a_premised_value_off_the_base_is_its_base_value_moved_by_the_derived_exponent():
    """At 4x width a premised value read at the target is the base value times 4^a, a its tensor's derived forward
    exponent along width (here declared 1 on the pool's output): the same executions read 4x smaller margins there."""
    _, d, executions = _checked()
    pooled = next(o for o in d.graph.ops if o.kind == "pool").output.name
    grown = replace(d, forward={**d.forward, pooled: Mono.of(width=1)})
    at_base = pool_output_floor(Replayed(grown, executions), seeds=2).margins[pooled]
    at_target = pool_output_floor(_AtWidth(grown, executions), seeds=2).margins[pooled]
    assert at_target == pytest.approx(tuple(m / 4 for m in at_base), rel=1e-12)


def _clipped():
    """A floored norm kv reading a stream whose base ignores its branch, a linear map of c_norm (floored) of a pool:
    the derivation and the pool's output name."""
    g, out, _, _ = _graph(2)
    c_norm = g.norm(g.scale(out, Mono.of(width=-1), "s"), "c_norm", eps=1e-6)
    dm = g.dim("dm", base_size=CHANNELS, width=1)
    stream = g.stream(g.linear(g.input("t", g.dim("v", base_size=64)), dm, "embed"), "stream", depth=Mono.of(depth=1))
    g.base_depths["stream"] = 2
    kv = g.norm(g.scale(g.residual(stream, g.linear(c_norm, dm, "Wb"), "r"), Mono.of(width=-1), "s2"), "kv", eps=1e-6)
    g.loss(g.linear(kv, g.dim("o", base_size=4), "Wo"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    return d, out.name


def test_a_location_clipped_to_an_upstream_divisors_end_rests_on_its_premises():
    """A norm reading a stream whose base ignores a branch holding a premised pool places its location over the region
    the upstream floored norm's reading holds, so it is clipped to that norm's end: it names the pool's premise too (on
    the recorded crossover, so its JSON export has it), and a build between the base and the location is refused until
    the pool's output is confirmed."""
    d, pool_out = _clipped()
    rule = parameterize(d, ADAM)["Wo"]
    ends = {p.tensor: p for p in rule.past_crossover}
    assert not {p.source for p in lower_premises(d.graph.tensors["kv"].producer, d.graph)}
    assert ends["c_norm"].premise == (pool_out,) and ends["kv"].at <= ends["c_norm"].at
    assert ends["kv"].premise == (pool_out,)
    located = [c for c in d.crossovers["forward", "kv"] if c.claim == FLOORED_DIVISOR and c.crossover is not None]
    assert located and all([s.check for s in c.under] == [POOL_OUTPUT_CHECK] for c in located)    # so published
    published = [c for found in _crossovers(d) if (found["quantity"], found["name"]) == ("forward", "kv")
                 for c in found["crossovers"] if c["claim"] == FLOORED_DIVISOR and c["crossover"] is not None]
    assert [[s["name"] for s in c["under"]] for c in published] == [[s.name for s in c.under] for c in located]
    kv_only = replace(rule, past_crossover=(ends["kv"],))
    ratios = {"width": ends["kv"].at / 2}
    assert ends["kv"].at > 1
    with pytest.raises(DerivationError, match="kv"):
        require_branch(kv_only, ratios, ends["kv"].fields)
    require_branch(kv_only, ratios, ends["kv"].fields, confirmed=frozenset({pool_out}))


def test_a_downstream_location_clipped_to_the_pool_premised_end_is_read_as_underived_when_the_runs_do_not_read_it(
        monkeypatch):
    """`kv` has no premise of its own but its location is clipped to c_norm's pool-premised end, whose premise it
    records (`solve._eps_crossovers`): the runs read no pool premise, so it is read as underived (crossover None; held
    over, outside the measured ratios on its holds side, when kv is on its branch). Reading only its own premises (the
    old `_evidenced`) leaves it located: the planted fault."""
    from tensor_engine import validate
    from tensor_engine.crossover import FLOORED_DIVISOR
    from tensor_engine.validate import Executed, _evidenced
    d, _ = _clipped()

    def location(found):
        (c,) = {c for cs in found.crossovers.values() for c in cs if c.claim == FLOORED_DIVISOR and c.tensor == "kv"
                and c.quantity == "forward"}
        return c
    assert location(d).premised and location(d).crossover is not None

    def read(on_branch):
        runs = Executed((), None, True, on_branch=frozenset({"kv"} if on_branch else ()), above_eps=frozenset())
        return location(_evidenced(d, runs))
    assert read(False).crossover is None
    held = read(True)
    for ratio in (0.25, 1.0, 64.0):
        assert held.crossover <= ratio if held.holds == "above" else held.crossover >= ratio

    def own(found):
        return {c: lower_premises(found.graph.tensors[c.tensor].producer, found.graph) if c.premised else frozenset()
                for cs in found.crossovers.values() for c in cs if c.claim == FLOORED_DIVISOR
                and c.quantity == "forward"}
    with monkeypatch.context() as old:
        old.setattr(validate, "inherited_premises", own)
        assert location(_evidenced(d, Executed((), None, True, on_branch=frozenset(), above_eps=frozenset()))
                        ).crossover is not None


def test_random_logits_of_a_shared_input_are_refused():
    """The value, output and input-map readings of values and logits read from one input are not derived at random
    logits: refused, not read independent."""
    refusal = r"values and logits of one input: random logits: .*E p\^T C p.*none derived"
    with pytest.raises(UnsupportedFirstStepError, match=refusal):
        predict(pool_graph(shared=True), SGD, {"feats": 16, "d": 32, "d2": 64, "block": 4, "classes": 8}, {}, 4, 16)
