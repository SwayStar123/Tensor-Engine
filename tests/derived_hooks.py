"""Probe the derived Primitive interface on the same operands, with and without the native core."""
from collections import defaultdict
from dataclasses import replace

import torch

from tensor_engine import (ADAM, capture, claims, coordinates, core, index_maps, jets, lineage, measurable, provenance,
                           rule_memo, rules, solve)
from tensor_engine.capture import Law
from tensor_engine.assumptions import Decided, Decision, NotDerived, Stated
from tensor_engine.rulelang import DIRECTIONS
from tensor_engine.netsor import Outside
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import ONE
from tensor_engine.primitives import of
from tensor_engine.primitives import base
from tensor_engine.step_constants import StepRule, gaussian
from tensor_engine.validate import Use


def probes(op, model, sweep, rows, readers, tape):
    g, d = model.graph, model.derivation
    a = d.assumptions
    xs = [d.forward.get(t.name, ONE) for t in rules.operands(op)]
    z = [False] * len(op.inputs)
    missing = [None] * len(z)
    p = d.scales.get(op.param.name, rules.ParamScales(ONE, ONE, ONE)) if op.param else None
    scales = capture.CaptureScales(d.forward)
    scales.factors, scales.params, scales.assumptions = d.factors, capture._trained_param_scales(d), a
    ctx = solve._EvalContext(g, a, d.factors)
    ctx.emitted = defaultdict(list)
    factor = ctx.factor(op) if op.has_factor else None
    copies = [frozenset(range(len(x.dims))) for x in op.inputs]
    bases = [base.Base(1., base.EXACT)] * len(z)
    laws = [Law.DIFFUSE] * len(z)
    over = op.output.dims
    axes = set(over).union(*(x.dims for x in op.inputs))
    inputs = range(len(z))
    update = op.stream_role == "update"
    pz = False if p else None
    args = {
        "forward_zero": [(z, pz)], "backward_zero": [(z, pz)], "changes": [(z, z, z, False, pz)],
        "issues": [(a,)], "fact_producers": [(a,)], "decided": [(a,)], "stated": [(a,)],
        "unattained_inputs": [(getattr(claims, c), g) for c in of(op).claims],
        "layout_map": [(op.inputs[0].physical_layout,)] if z and op.inputs[0].physical_layout else [],
        "derived_extents": [(model.ctx.size,)], "validate_shape": [(model.ctx,)],
        "constant_param": [()] if p else [], "param_roles": [()] if p else [],
        "propagation_fans": [()] if p and op.param.is_matrix and of(op).applies_matrix(op) else [],
        "state_projection": [(i,) for i in inputs], "base_counts": [(g,)], "positions_law": [(g, model.ctx.ratios)],
        "eps_moment": [(xs[:len(z)], bases)], "row_multiple": [(over,)], "numeric_scales": [(g,)],
        "input_composition_depth": [(i,) for i in inputs], "upstream_stated": [(d, ADAM)], "premise_reach": [(g,)],
        "post_solve_premises": [(d, readers)], "capture_write_scale": [(scales,)] if update else [],
        "capture_write_law": [(laws, scales)] if update else [], "capture_write_inputs": [(laws, scales)] if update else [],
        "capture_stated": [(laws, scales)], "channel_law": [(lambda: None,)],
        "held_coordinates": [(coordinates.source(x.name, x.dims),) for x in op.inputs],
        "order_preserving": [(dim,) for dim in over], "forward": [(xs, p, ctx)],
        "delta": [(xs, [ONE] * len(xs), p, ctx)], "backward": [(xs, ONE, p, factor, a)],
        "param_activation": [(xs, a, factor or ONE)] if p and of(op).defines("param_activation") else [],
        "coordinate_scale_input": [(set(over),)], "refreshed_positions": [((),)],
        "role_path": [(i,) for i in inputs], "stream_depth": [()] if op.stream_role == "start" else [],
        "depth_share": [(d,)] if update else [],
        "depth_rules": [(d, missing)] if update else [],
        "entry_floor": [(missing,)], "entry_ceiling": [(missing, missing)],
        "repeats": [(i, k) for i, t in enumerate(op.inputs) for k in range(len(t.dims))],
        "copy_axes": [(False,), (True,)], "premise_scale_inputs": [(lambda x: x.name in sweep.out.zeros,)],
        "jet": [([jets.Jet.source()] * len(z),)], "law": [(["gaussian"] * len(z), sweep)],
        "lineage": [([sweep.out.lineage[x.name] for x in op.inputs], sweep)],
        "base_value": [(bases, g)], "init_rows": [(over, rows)],
        "convex_read": [(x, b) for x in op.inputs for b in (True, False)],
        "hidden_after": [(base.MASKED,), (base.ZERO,)], "averaging": [(i,) for i in inputs],
        "overlap_carry": [(i,) for i in inputs], "forward_value": [(missing, pz)],
        "flat_at": [(missing, g)], "mixing_bound": [(dim.name, ONE) for dim in over],
        "coherence_sign": [(True,), (False,)], "equivariant_at": [(dim.name,) for dim in axes],
        "permutes": [(dim.name,) for dim in axes], "copy_flow": [(copies, True)],
        "derived_invariance": [(base.ALL, copies)], "operand_invariances": [(base.ALL, copies)],
        "unpremised": [(frozenset(), [base.ALL] * (len(z) + bool(p)))],
        "conditional_mean": [((),)], "divisor_nonzero": [(z,)], "eps_dominated": [(z,), ([True] * len(z),)],
        "flip_parity": [([{} for _ in z], {} if p else None)],
        "gradient_positions": [(g,)], "change_coherence": [(dict.fromkeys(g.tensors, True), a, frozenset())],
        "base_gain": [(model.ctx,)], "base_factor": [(1., model.ctx)], "netsor": [(model.ctx,)],
        "first_step_reads_along": [([gaussian(1.) for _ in z], StepRule(lambda _: ()))],
    }
    for name in ("run", "eps_statistic", "tangential_fraction", "weight_norm", "init"):
        args[name] = []
    for layer, tensors, out in tape:
        execution = replace(model.ctx, buffer=lambda n, l=layer: model.fixed_buffer(n, l))
        w = model.used_parameter(op, layer) if p else None
        use = Use(tensors, torch.ones_like(out), lambda ten, w=w, c=execution: of(op).run(op, ten, w, c), w, execution)
        args["run"].append((tensors, w, execution))
        args["eps_statistic"].append((tensors, w, execution))
        args["tangential_fraction"].append((use,))
        if p:
            args["weight_norm"].append((w, execution))
            args["init"].append((list(w.shape), 1., execution))
    return args


def calls(model, hooks, rows):
    g = model.graph
    sweep = provenance.Sweep(provenance.init_provenance(g))
    for op in g.ops:
        if op.param and op.param.is_matrix:
            sweep.fed.setdefault((op.param.name, of(op).param_transposed(op)), []).extend(op.inputs)
    readers, tape = defaultdict(list), defaultdict(list)
    for op in g.ops:
        for x in op.inputs:
            readers[x].append(op)
    for op, layer, tensors, out in model.tape:
        tape[op.output.name].append((layer, tensors, out))
    solved = {op.output.name: op for op in model.derivation.graph.ops}
    for op in g.ops:
        args = probes(op, model, sweep, rows, readers, tape[op.output.name])
        # Exercise the partially migrated zero/liveness rules too (test_primitives.REQUIRED).
        partial = {n for n in ("forward_zero", "backward_zero", "changes", "axis_links")
                   if getattr(type(of(op)), n) is getattr(base.Primitive, n)}
        for name in sorted(set(hooks) | partial):
            f = getattr(of(op), name)
            if name == "accumulations":
                # Accumulations read d.trained on the solved graph (dead operands have been pruned).
                if op.output.name in solved:
                    yield op, name, f, (solved[op.output.name], model.derivation)
            elif name in ("runs_rule_set", "defines"):
                for direction in DIRECTIONS:
                    yield op, name, f, (direction,)
            else:
                for extra in args.get(name, [()]):
                    yield op, name, f, (op, *extra)


REFUSAL = (DerivationError, core.CoreError, Outside, ValueError)


def obligations(got, ref):
    # A decision can revert to a stated premise, not the other way round.
    def asserted(xs):
        return {(x.name, x.outcome) for x in xs if isinstance(x, Decided)
                and x.outcome in (Decision.DERIVED, Decision.BOUNDED)}

    def required(xs):
        return {x.name for x in xs if isinstance(x, Stated) or isinstance(x, Decided)
                and x.outcome in (Decision.UNDECIDED, Decision.FAILED)}

    if not asserted(got) <= asserted(ref):
        return False
    if any(isinstance(x, NotDerived) for x in got):
        return True
    failed = {x.name for x in ref if isinstance(x, Decided) and x.outcome == Decision.FAILED}
    # A different proof can rest on a different explicit premise (e.g. pooled vs per-channel).
    new, old = required(got), required(ref)
    return failed <= new and (new >= old or bool(new - old))


def covers(p, q):
    """A read widened to a spread may forget the coordinate and the parity of the use."""
    if p == q or p == replace(q, coupled=lineage.Coupling.CENTRED):
        return True
    # A regroup can move a contiguous leading crop into the flat frame.
    a, b = p.frame.block
    lo, hi = p.image[0] if p.image else lineage.WHOLE
    flat = (p.image[1:] == lineage.whole(p.frame.dims[1:])
            and a + lo * (b - a) <= q.frame.block[0] <= q.frame.block[1] <= a + hi * (b - a))
    return (not p.own and p.via in (None, q.via) and p.diluted <= q.diluted
            and p.region == lineage.whole(q.region)
            and (flat or p.frame == q.frame and p.image == lineage.read_entries(q)))


def weaker(got, ref):
    if got is None or got is core.UNKNOWN or isinstance(got, REFUSAL):
        return True
    if isinstance(got, (Stated, NotDerived)):
        return True
    if isinstance(got, Decided):
        return obligations([got], [ref])
    if isinstance(got, base.KeyRestriction) and got.pairs is None:
        return True
    if ref is None or type(got) is not type(ref):
        return False
    if isinstance(got, torch.Tensor):
        return torch.allclose(got, ref, rtol=0, atol=0, equal_nan=True)
    if isinstance(got, base.RegimeRead) and got.diagnostic and ref.diagnostic:
        # Without a monotonicity proof the margin diagnostic reports the immediate operand.
        return replace(got, ratio_of=ref.ratio_of) == ref
    if isinstance(got, base.MixingBound):
        return (scales_cover(got.defect, ref.defect) and weaker(got.doubly_stochastic, ref.doubly_stochastic)
                and obligations(got.stated, ref.stated) and weaker(got.retention, ref.retention))
    if isinstance(got, base.Base):
        return (got.centred <= ref.centred and got.mean_over <= ref.mean_over and got.premises >= ref.premises
                and (got.lower is None or ref.lower is not None and got.lower <= ref.lower)
                and (got.side == base.AT_MOST and ref.side in (base.AT_MOST, base.EXACT) and got.value >= ref.value
                     or got.side == base.AT_LEAST and ref.side in (base.AT_LEAST, base.EXACT) and got.value <= ref.value
                     or (got.side, got.value) == (ref.side, ref.value)))
    if isinstance(got, base.ForwardSum):
        return (not got.bounded or ref.bounded) and got.fixed_sums_of in (None, ref.fixed_sums_of) and (
            replace(got, bounded=ref.bounded, fixed_sums_of=ref.fixed_sums_of) == ref)
    if isinstance(got, base.Accumulation):
        return ((got.what, got.forward) == (ref.what, ref.forward) and ref.length.le(got.length)
                and (ref.length - ref.gain).le(got.length - got.gain) and obligations(got.assumes, ref.assumes))
    if isinstance(got, bool):
        return not got or ref
    if isinstance(got, frozenset):
        return got <= ref
    if type(got) in (tuple, list):
        if all(isinstance(x, (Stated, Decided, NotDerived)) for x in (*got, *ref)):
            return obligations(got, ref)
        return len(got) == len(ref) and all(weaker(g, r) for g, r in zip(got, ref))
    return got == ref


def conservative(name, got, ref):
    if isinstance(got, REFUSAL) or got is core.UNKNOWN or got is Law.UNKNOWN:
        return True
    if isinstance(ref, TypeError):
        return got is None
    if isinstance(ref, REFUSAL):
        return False
    if name == "role_path":  # retaining a label refuses to identify two structural paths
        return got == ref or ref is None
    if name == "coherence_sign":  # a reason refuses the sign proof
        return got is not None or ref is None
    if name in ("kinked", "dead_entries", "eps_dominated", "floored", "changes"):
        return got is ref or got is True and ref is False
    if name in ("parameter_multiplied_inputs", "multiplicative_inputs", "unattained_inputs"):
        return set(got) >= set(ref)  # possible modulations and upper-only slots
    if name == "issues":
        return set(got) >= set(ref)
    if name == "certificates":
        return all(k in ref and weaker(v, ref[k]) for k, v in got.items())
    if name == "lineage":
        return all(any(covers(p, q) for p in got.get(k, ())) for k, pieces in ref.items() for q in pieces)
    if name == "value_bounds":
        return got is None or ref is not None and got[0] <= ref[0] <= ref[1] <= got[1]
    if name in ("forward", "delta", "backward", "param_activation"):
        return scales_cover(got, ref)
    if name == "key_inputs":
        return (got[0] is None or got[0] == ref[0]) and weaker(got[1], ref[1])
    if name == "gradient_positions":
        # Fewer independent positions give the larger sum gain (weight_gradient).
        return got is None or ref is not None and got.le(ref)
    if name in ("key_consumed", "pair_inputs", "pair_pullback_inputs", "exchangeable_inputs",
                "exact_quantities", "odd_slots", "linear_inputs", "value_preserving_inputs", "repeats", "copy_axes"):
        return set(got) <= set(ref)
    return weaker(got, ref)


def scales_cover(got, ref):
    if isinstance(ref, list):
        return len(got) == len(ref) and all(scales_cover(g, r) for g, r in zip(got, ref))
    if ref is None or got is None:
        return ref is None
    return ref.le(got)


def answers(cases, facts):
    core.clear_cache()
    index_maps.ask.cache_clear()
    with rule_memo.scope(fresh=True), torch.no_grad():
        for op, name, f, args in cases:
            try:
                if name in ("run", "init"):
                    torch.manual_seed(1)
                result = f(*args)
                if name == "key_inputs":
                    # The only observations are these two disjunctions; multiple inputs can carry the same key.
                    result = base.key_axis(op.output), base.laid_out_pairwise(op.output)
                if name == "certificates":
                    result = {k: test(facts, op) for k, test in result.items()}
                yield result
            except (DerivationError, core.CoreError) as e:
                yield e
            except ValueError as e:
                if name != "accumulations" or "exceeds the hard use count" not in str(e):
                    raise
                yield e
            except Exception as e:
                # The native centred-mean probe can fail converting a numpy scalar to Fraction.
                if core.available() and isinstance(e, TypeError) and name == "centred_mean":
                    yield e
                else:
                    raise AssertionError(f"{op.kind}.{name} {op.output.name}, core={core.available()}") from e


def compare(cases, facts, patch):
    assert core.available()
    ref = list(answers(cases, facts))
    with patch.context() as m:
        m.setattr(core, "_LIB", None)
        got = list(answers(cases, facts))
    errors = []
    for (op, name, _, _), g, r in zip(cases, got, ref, strict=True):
        if not conservative(name, g, r):
            site = f"{op.kind}.{name} {op.output.name}"
            if isinstance(r, ValueError) and isinstance(g, tuple):
                errors.append(f"{site}: returned sums despite native refusal: {r}")
            else:
                errors.append(f"{site}: {repr(g)[:250]} vs native {repr(r)[:250]}")
    return errors


def audit(model, hooks, patch):
    with rule_memo.scope(fresh=True):
        rows = measurable.Rows(model.derivation)
        cases = list(calls(model, hooks, rows))
    return compare(cases, rows.facts, patch)
