"""The derivation certificate boundary (split from `tests/test_derivation_certificate.py`: its own unit)."""
from __future__ import annotations

import re
from dataclasses import replace
from fractions import Fraction
from unittest import mock
import pytest
from tensor_engine import ADAM, Graph, Mono, assumptions, certificate, core, derive_for, rules
from tensor_engine.assumptions import Assumptions, attained_divisors
from tensor_engine.calculus import SGD
from tensor_engine.graph import DENSE
from tensor_engine.model_zoo import models as M
from tests.plants import certificate as plants
from tools.derivation_certificate import checked
from tests.test_derivation_certificate import (
    ACCEPTED_CREDIT,
    _NON_LAZY,
    _attend_calls,
    _attend_rejections,
    _attention_block,
    _context,
    _embeddings,
    _grid,
    _heads_split_emitted,
    _members,
    _rejections,
    _stack,
    _summed_attention,
    _summed_emitted,
    _tanh,
    _two_embeddings,
    _unstated,
    _zero_bias_cert,
    needs_core,
)


@needs_core
def test_the_nondegenerate_reads_are_rebuilt_at_exact_scales():
    """A split producer loses tanh's witness. A norm's scale-free read of a stream is not enforced."""
    e = _tanh()
    member = assumptions.nondegenerate_read("W_h1", "h1", 0, "input").name
    known = _members(e, certificate.DECIDED, drop=(member,))
    assert known.reads and all("unbuilt change independence" in ps for _, ps in known.reads.values())
    producer = next(line for line in e.text.splitlines() if line.startswith("op ") and " pname=W_h1 " in line)
    # A stated member cannot rescue a missed exact row.
    smaller = replace(e, text=e.text.replace(producer, producer.replace(" factor=1 ", " factor=width:-1 ")))
    missed = _members(smaller, certificate.DECIDED, add=(member,))
    assert any("violates a row the recipe imposes (the nondegenerate read of W_h1 at h1)" in v
               for v in _rejections(missed))
    split = replace(e, text=e.text.replace(producer, producer.replace(" split=0 ", " split=1 ")))
    missing = _members(split, certificate.DECIDED, drop=(member,))
    assert not missing.reads and any(f"needs {member}," in v for v in _rejections(missing))
    assert not any("nondegenerate" in v for v in _rejections(plants._checked(_stack().text.split("\n"), of=_stack)))


@needs_core
def test_accepting_coverage_does_not_waive_a_nondegenerate_inputs_replay_error():
    """Only rebuild nondegenerate rows. The producer's forward call sets an op field, a model error even there."""
    lines = [re.sub(r" ds=\S+", " ds=nondegenerate", line) if line.startswith("assume ") else line
             for line in _tanh().text.split("\n")]
    producer = next(line.split()[1] for line in lines if line.startswith("op ") and " pname=W_h1 " in line)
    call = next(i for i, line in enumerate(lines) if line.startswith(f"call {producer} forward "))
    lines[call] += " kind=linear"
    report = plants._checked(lines, certificate.DECIDED | {"desideratum coverage"}, rebound=True, of=_tanh)
    assert any("nondegenerate" in v and "sets kind" in v and report.blockers[k] == ("other", False)
               for k, v in report.verdicts.items())


@needs_core
def test_split_rotated_scores_read_clt_by_slices():
    """`Slices`: W_q's row slices pass the head split (a regroup) and rope (pairs), so the scores' head_dim sum is
    a sum of orthogonal pairs, read CLT (the carries are the core's, `Core/SliceParity.lean`)."""
    report, = certificate.check([_heads_split_emitted()])
    assert not any("contract reads init coherence" in v for v in report.rejected.values())


@needs_core
@pytest.mark.parametrize("same, certified", [
    (False, True),
    (True, False),                                              # x + x: its addends flip together
])
def test_a_sum_of_uncorrelated_addends_has_an_exact_scale(same, certified):
    """`Cert.exactOf`: wte + wpe, each flipping alone under its own draw, has its terms' largest as exact scale, so
    the norm reading it is shown non-lazy; a sum whose addends may cancel has none. The norm's non-lazy member, which
    the engine states (its change's roles are unattained), is left out: the core decides."""
    emitted = certificate.emit(lambda: derive_for(_embeddings(same), ADAM))[1]
    e = emitted[0]
    lines = [line for line in e.text.split("\n") if not line.startswith(_NON_LAZY)]
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    emitted = [certificate.Emitted("\n".join(lines), e.variables, bound, e.solution), *emitted[1:]]
    verdicts = [v for r in checked(emitted, ACCEPTED_CREDIT) for v in r.verdicts.values()]
    refused = [v for v in verdicts if "covers ln through" in v and "without exact divisor inputs" in v]
    assert verdicts and (all(v == "certified" for v in verdicts) if certified else refused == verdicts), verdicts


@needs_core
@pytest.mark.parametrize("second, certified", [
    ("two", True),
    ("same", False),            # x + x has no joint fact: its addends share a draw
])
def test_a_sum_of_independent_lookups_is_sliced_by_their_joint_flip(second, certified):
    """`Slices.jointFacts`: flipping wte's and wpe's column together negates the embedding's (the core's joint carry,
    `Valued.jointAt`), the norm carries it, so the two normed embeddings are uncorrelated addends with an exact scale
    (`Cert.uncorrelatedSum`) and the last norm is shown non-lazy; with a shared draw the sum has no exact scale. The
    norms' non-lazy members, which the engine states (their changes' roles are unattained), are left out: the core
    decides."""
    emitted = certificate.emit(lambda: derive_for(_two_embeddings(second), ADAM))[1]
    e = emitted[0]
    lines = [line for line in e.text.split("\n") if not line.startswith(_NON_LAZY)]
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    emitted = [certificate.Emitted("\n".join(lines), e.variables, bound, e.solution), *emitted[1:]]
    verdicts = [v for r in checked(emitted, ACCEPTED_CREDIT) for v in r.verdicts.values()]
    refused = [v for v in verdicts if "without exact divisor inputs" in v]
    assert verdicts and (all(v == "certified" for v in verdicts) if certified else refused == verdicts), verdicts


@needs_core
def test_a_coherent_average_rests_on_its_stated_premise():
    """`Cert.averagePremised`: attention_block's attend average, read coherent by the engine, is no decided read while
    `coherent averages` is stated, and is one without it."""
    lines = plants._attention().text.split("\n")
    def refused(lines, rebound):
        report = plants._checked(lines, frozenset(), rebound=rebound, of=plants._attention)
        return any("attend reads init coherence" in v for v in _rejections(report))
    assert not refused(lines, False)
    assert refused([line for line in lines if line != "stated coherent%20averages"], True)


@needs_core
def test_a_choice_between_agreeing_branches_reads_nothing():
    """`branchesAgree`: an attend over a fixed number of positions with values of their own (no score-value overlap)
    gives the same terms read coherent or not, so its init coherence is no read, though its replay is reached (its
    attained change planted: the engine drops it, softmax's change being unattained). Attention_block's count grows
    with its positions, its branches disagree, and the decided read is charged. Not `transformer()`: its attend has a
    core-decided overlap, so its arms differ."""
    _, emitted = _attention_block(own_values=True, over=True)
    reports = certificate.check(emitted)
    whys = [why for r in reports for why in [*r.verdicts.values(), *r.rejected.values()]]
    calls = _attend_calls(emitted[0].text)
    rejected = [why for r in reports for why in r.rejected.values()]
    assert calls and not any(why.split(":")[0] in calls for why in rejected)      # none at attend's own calls
    # its lowered change's `mul_delta` read rests on `product change moments` stated for attend, the lower condition of
    # its credit: stated only at the scores op (also stating it), the change bounds no demand
    moments = assumptions.PRODUCT_CHANGE_MOMENTS.name
    without = _unstated(emitted[0], {moments}, "attn")
    assert without.rows[0] == reports[0].rows[0] - 1                                  # the one product read at attn
    assert any(f"the lower condition {moments} is not stated" in why for why in without.rejected.values())
    assert not any("mul_delta: " in why for why in rejected)
    assert not any("attend reads init coherence" in why for why in whys)
    lines = [line for line in plants._attention().text.split("\n") if line != "stated coherent%20averages"]
    report = plants._checked(lines, frozenset(), rebound=True, of=plants._attention)
    assert any("attend reads init coherence" in v for v in _rejections(report))


@needs_core
@pytest.mark.parametrize("own_values", [False, True])
def test_the_planted_attention_over_claims_are_the_engines_no_more(own_values):
    """Clean case of `plants.over_claimed` on the attention graphs the tests above plant it on: the engine's own
    certificate reads no change role the core leaves unattained, the planted one does."""
    def unattained(over):
        return {why for r in certificate.check(_attention_block(own_values, over)[1])
                for why in r.rejected.values() if "not shown attained" in why}
    assert not unattained(False) and unattained(True)


@needs_core
def test_an_attends_overlap_is_decided_by_the_core_from_its_carries_and_draws():
    """`Overlap.decide`: attention_block's attend reads its overlap from the graph (P36's shape: rows of a contraction
    of two maps of one norm's output, values a third, distinct fresh draws), so no replay of it is refused as decided
    across overlap; a softmax whose carry is undeclared brings the refusal back (two maps renamed to one parameter are refused); a
    lookup zero at init (`Node.zero`, `derive`'s init override) leaves the Gram undecided."""
    lines = plants._attention().text.split("\n")

    def refused(edited):
        report = plants._checked(edited, frozenset(), rebound=True, of=plants._attention)
        return any("attend reads across overlap" in v for v in _rejections(report))

    def edit(pattern, old, new):
        return [line.replace(old, new) if line.startswith("op ") and pattern in line else line for line in lines]

    assert not refused(lines)
    assert refused(edit(" out=probs ", " ov=R ", " ov=_ "))
    with pytest.raises(core.CoreError, match="is no exponent of the graph"):  # a renamed parameter leaves its variables (`Cert.varFault`)
        refused(edit(" pname=W_k ", " pname=W_k ", " pname=W_q "))
    from tests.models_coverage import self_masked_attention
    decided = lambda g, zero: core.overlaps("\n".join(certificate.overlap_lines(g, zero)))  # noqa: E731
    attention, masked = M.attention_block(), self_masked_attention("blocks", False, grown=False)
    assert decided(attention, frozenset())["attn"][0] == Mono() and "attn" not in decided(attention, {"embed"})
    assert decided(masked, frozenset())["scores"][0] == Mono() and "scores" not in decided(masked, {"W_in"})


@needs_core
def test_a_normed_sum_of_lookups_has_the_colliding_lookups_overlap_where_the_checker_finds_their_scales_tied():
    """`Overlap.gram`'s sum branch: the sum of a colliding and a never-colliding lookup reads the colliding one's
    value (that of attention_block's lone lookup); an addend that is no accepted lookup leaves it undecided; the checker
    refuses the read where x* gives the two tables different init scales (`Cert.untied`)."""
    emitted, graph = _summed_emitted()[0], _summed_attention()
    decided = lambda lines: core.overlaps("\n".join(lines))  # noqa: E731
    overlap = certificate.overlap_lines(graph, frozenset())
    assert decided(overlap)["attn"] == decided(certificate.overlap_lines(M.attention_block(), frozenset()))["attn"] \
        == (Mono(), Mono())
    plain = [line.replace(" ov=L ", " ov=_ ") if " pname=wpe" in line else line for line in overlap]
    assert decided(plain)["attn"] == (None, None)
    lines = emitted.text.split("\n")

    def refused(edited):
        bound = certificate.digest([line for line in edited if line.startswith(certificate.BOUND)])
        report, = certificate.check([certificate.Emitted("\n".join(edited), emitted.variables, bound, emitted.solution)])
        return any("summed lookups' init scales" in why for why in report.rejected.values())

    assert not refused(lines)
    with pytest.raises(core.CoreError, match="is no exponent of the graph"):  # a renamed parameter leaves its variables (`Cert.varFault`)
        refused([line.replace(" pname=wpe", " pname=W_o") for line in lines])


@needs_core
def test_an_average_of_softmax_rows_over_width_free_keys_is_decided_by_the_core():
    """`Overlap.averageAt`: gpt's attend (values a map of the normed lookups' sum) reads neither init coherence nor the
    position premise (`Cert.discharged`, all three counts width-free). A values map renamed to the keys'
    parameter is refused (`Cert.varFault`), and values of a dense input (a lookup-free input has the upper side only,
    `Cert.coreUpperOnly`) a CLT reading over blocks that no witness rests on (its attained change, planted, is
    replayed). Growing keys or value coordinates leave neither: the position premise is position_reduce's
    (`Stated.kinds`), not attend's; that the decision reads the keys alone is `averageAt_sound`'s."""
    premise = "position-reduction initialization"
    exact = _attend_rejections()
    assert "init coherence" not in exact and premise not in exact and "over blocks" not in exact
    with pytest.raises(core.CoreError, match="is no exponent of the graph"):  # a renamed parameter leaves its variables (`Cert.varFault`)
        _attend_rejections(edit=lambda line: line.replace(" pname=W_v ", " pname=W_k "))
    keys = _attend_rejections(growing=True)
    assert premise not in keys
    coordinates = _attend_rejections(growing_head_dim=True)
    assert premise not in coordinates and "init coherence" not in coordinates
    upper = _attend_rejections(dense_values=True, over=True)
    assert "over blocks" in upper and "init coherence" not in upper and premise not in upper


@needs_core
@pytest.mark.parametrize("dense_values", [False, True])
def test_an_average_decided_from_both_sides_has_its_values_exact_scale(dense_values):
    """`Cert.exactOf`: a lookup-built average (both sides) passes its values' exact scale on, so the norm of the
    residual sum it joins is shown non-lazy; one over a dense input (above only) has none. The norms' non-lazy
    members, which the engine states (their changes' roles are unattained), are left out: the core decides."""
    emitted = _summed_emitted(dense_values=dense_values)
    e = emitted[0]
    lines = [line for line in e.text.split("\n") if not line.startswith(_NON_LAZY)]
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    emitted = [certificate.Emitted("\n".join(lines), e.variables, bound, e.solution), *emitted[1:]]
    verdicts = [v for r in checked(emitted, ACCEPTED_CREDIT) for v in r.verdicts.values()]
    refused = [v for v in verdicts if "covers ln_f through" in v and "without exact divisor inputs" in v]
    assert bool(refused) == dense_values, verdicts


@needs_core
@pytest.mark.parametrize("fault", [None, "undeclared", "untied"])
def test_an_average_over_a_normed_sum_of_lookups_and_fresh_maps_has_its_values_exact_scale(fault):
    """`Overlap.ledBy`, `Cert.ledTied`: values a map of the norm of the lookups' sum joined by a map of a fresh draw
    have the lookups' share of a lookup Gram, so the average passes its values' exact scale on and `ln_f` is shown
    non-lazy. Not where that addend's carry is undeclared (no map: its cross terms with the lookups may not vanish), nor
    where x* puts both tables' init scales below the stream's (the lookups' share is not Theta(1)). The engine's
    stated non-lazy members are left out."""
    e = _summed_emitted(residual=True)[0]
    lines = [line.replace(" ov=M:0:_ ", " ov=_ ") if fault == "undeclared" and " out=W_m " in line else line
             for line in e.text.split("\n") if not line.startswith(_NON_LAZY)]
    if fault == "untied":
        var = {tuple(line.split()[2:]): int(line.split()[1]) for line in lines if line.startswith("var ")}
        k = next(i for i, line in enumerate(lines) if line.startswith("point "))
        point = [Fraction(x) for x in lines[k].split()[1:]]
        for t in ("wte", "wpe"):
            point[var["sigma", t]] -= Fraction(1, 2)
        lines[k] = " ".join(["point", *map(str, point)])
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    report, = checked([certificate.Emitted("\n".join(lines), e.variables, bound, e.solution)], ACCEPTED_CREDIT)
    refused = [v for v in report.verdicts.values() if "covers ln_f through" in v and "without exact divisor" in v]
    assert report.verdicts and bool(refused) == (fault is not None), report.verdicts


@needs_core
def test_attends_prune_over_unknowns_replays():
    """`pruneKept`: no replay of attend's prune over its values' unknowns, at its forward or exact scales, is refused
    for comparing an unknown."""
    report, = certificate.check([plants._attention()], accept=certificate.DECIDED)
    unknown = [v for v in _rejections(report) if "compares an unknown" in v or "prune over effects" in v]
    assert not unknown


@needs_core
def test_attends_lowered_change_keeps_its_second_order_term_on_noncancellation():
    """With its member premises dropped and the downstream norm's supplied, attend's lower change replay drops the two
    first-order terms of `mul_delta` the table leaves unattained and keeps `dx0 dx1`, resting on the stated
    noncancellation and `product change moments`, which credit its lower `mul_delta` read. Without the moments, its
    credit's lower condition, it bounds no demand; likewise with noncancellation unstated. Attend's attained change is
    planted (the engine drops it: softmax's change is unattained)."""
    e = _attention_block(over=True)[1][0]
    product = "contraction forward product law"
    noncancelling = assumptions.NONCANCELLING_CHANGE_TERMS.name
    drop = (assumptions.non_lazy_tensor("attn").name,
            assumptions.nondegenerate_read("scores", "probs", 0, "input").name)
    # Supply the downstream norm's independent obligations so a refusal at attend cannot be hidden.
    add = (product, assumptions.non_lazy_tensor("ln_f").name, attained_divisors("attn").name)
    accept = certificate.DECIDED
    unattained = r"call \d+: mul_delta's reading is not shown attained"
    report = _members(e, accept, drop=drop, add=add)
    assert noncancelling in report.stated and set(drop).isdisjoint(report.stated)
    assert not report.reads and not any(re.search(unattained, why) for why in report.rejected.values()), \
        _rejections(report)
    calls = _attend_calls(e.text)
    assert calls and not any(why.split(":")[0] in calls for why in report.rejected.values()), _rejections(report)
    assert not any("mul_delta: " in why for why in report.rejected.values()), _rejections(report)
    moments = assumptions.PRODUCT_CHANGE_MOMENTS.name
    without = _members(e, accept, drop=(*drop, moments), add=add)
    assert any(f"the lower condition {moments} is not stated" in why for why in without.rejected.values()), \
        _rejections(without)
    unstated = _members(e, accept, drop=(*drop, noncancelling), add=add)
    assert noncancelling not in unstated.stated
    assert any(f"the lower condition {noncancelling} is not stated" in why for why in unstated.rejected.values()), \
        _rejections(unstated)
    assert not any("prune" in v for v in _rejections(report))


def test_a_call_is_snapshot_as_it_ran():
    """A noise call (`solve._noise_terms`) swaps the context's assumptions and channel for its call only: the record
    keeps those it ran under, and two calls differing only in their context are two calls."""
    op = M.mlp().ops[0]
    base = Assumptions()
    noisy = rules.noise_assumptions(base, rules.Channel.NOISE)
    ctx = _context(noisy, "noise")
    call = certificate._record(op, "delta", [], [], None, ctx)
    ctx.assumptions, ctx.channel = base, "shared"
    assert (call.assumptions, call.channel) == (noisy, "noise")
    assert call != certificate._record(op, "delta", [], [], None, ctx)
    assert replace(call, assumptions=base, channel="shared") == certificate._record(op, "delta", [], [], None, ctx)


def test_without_the_core_nothing_is_certified():
    emitted = certificate.Emitted("axis width\nstep 0 0:1\npin 1", ["x", "y", "z"], "g",
                                  {0: Fraction(0), 1: Fraction(0)}, {("eps", "W_q"): Fraction(-1)})
    with mock.patch.object(core, "available", lambda: False):
        report, = certificate.check([emitted])
    assert report.verdicts == {"x": certificate.UNAVAILABLE, "y": certificate.UNAVAILABLE}
    assert report.steps == {("eps", "W_q"): certificate.UNAVAILABLE}


@needs_core
@pytest.mark.parametrize("fault", [None, "law=gaussian", "mapped=1", "kind=linear"])
def test_an_added_zero_init_parameter_passes_its_input_exact_scale(fault):
    """`GOp.passes`: x + 0 has x's exact scale at init, so the norm of the sum is no longer refused for want of exact
    inputs; with the bias declared drawn or value-mapped the core decides no pass and the sum has no exact scale. The
    norms' non-lazy members, which the engine states (their changes' roles are unattained), are left out: the core decides."""
    verdicts = [v for r in checked([_zero_bias_cert(fault, (_NON_LAZY,))], ACCEPTED_CREDIT) for v in r.verdicts.values()]
    refused = [v for v in verdicts if "covers ln_res through" in v and "without exact divisor inputs" in v]
    if fault == "kind=linear":      # the rules refuse the relabelled op as well: no pass, so no coefficient behind it certifies
        assert verdicts and any(v != "certified" for v in verdicts), verdicts
        return
    if fault == "law=gaussian":     # declared drawn with no init exponent numbered: refused before any row
        assert verdicts and all("sigma[b] is no variable" in v for v in verdicts), verdicts
        return
    assert verdicts and (not refused if fault is None else refused == verdicts), verdicts


@needs_core
@pytest.mark.parametrize("fault", [None, "law=gaussian", "mapped=1", "kind=linear"])
def test_a_divisor_is_read_attained_where_the_core_decides_its_scale(fault):
    """`Cert.exactScale`: x + 0's forward replay does not show its scale attained, but the core decides its exact scale
    (its input's, `GOp.passes`) and its terms peak there at x*, so the norm reading the sum as a divisor needs no stated
    premise. With the bias value-mapped it has no exact scale, but the sum's scale is still its embedding term's: the
    bias's term, read at its bound (`upperOf`), stays below it, so no divisor premise is read either (the engine's own
    reading, `solve._unattained_divisors`)."""
    premise = attained_divisors("b").name
    emitted = _zero_bias_cert(fault)
    assert certificate.token(premise) not in emitted.text
    verdicts = list(certificate.check([emitted])[0].verdicts.values())
    unstated = [v for v in verdicts if f"rests on {premise}, not stated" in v]
    if fault == "kind=linear":
        assert verdicts and any(v != "certified" for v in verdicts), verdicts
        return
    if fault == "law=gaussian":     # declared drawn with no init exponent numbered: refused before any row
        assert verdicts and all("sigma[b] is no variable" in v for v in verdicts), verdicts
        return
    assert verdicts and not unstated, verdicts


@needs_core
def test_the_bias_free_mlp_under_sgd_is_fully_certified_and_each_updated_op_states_its_alignment():
    """Every coefficient is strictly certified, `mu[W_in]` included, whose tested input has a width-free fan-in (the
    stated `UPDATE_INPUT_ALIGNMENT`, not decided: the certificate carries no sample configuration). Without it stated
    at one op, that op's coefficient is not."""
    emitted = _grid("mlp3_tanh_nobias", SGD)
    report, = certificate.check([emitted])
    assert not report.accepted and all(verdict == "certified" for verdict in report.verdicts.values()), report.verdicts
    alignment = certificate.token(assumptions.UPDATE_INPUT_ALIGNMENT.name)
    for op in ("W_in", "W_h1"):
        lines = [line for line in emitted.text.split("\n") if line != f"stated {alignment} {op}"]
        bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
        stripped, = certificate.check([replace(emitted, text="\n".join(lines), bound_digest=bound)])
        assert f"mu[{op}]" in {str(v) for v, verdict in stripped.verdicts.items() if verdict != "certified"}


@pytest.mark.parametrize(("graph", "relu"), [("mlp3_tanh_nobias", False),
                                             (lambda: M.mlp(2, biases=False), True)], ids=["tanh3", "relu2"])
def test_end_to_ends_hypotheses_are_met_by_the_bias_free_mlp_under_sgd(graph, relu):
    """Non-vacuity of `EndToEnd.end_to_end` (row W of `docs/research/end_to_end.md`): the core's witness deciders, sound
    by `EndToEnd.witness_sound`, accept every conjunct of `Accepted ∧ Scope` on a shipped certificate. The relu MLP's
    certificate carries relu ops on the gradient path, which the compiler writes as the relu VJPs `kinkFree` and
    `kinkFresh` inspect. Fails, not skips, without the core."""
    emitted = _grid(graph, SGD) if isinstance(graph, str) else certificate.emit(lambda: derive_for(graph(), SGD))[1][0]
    assert relu == any(" kind=act fn=relu " in line for line in emitted.text.split("\n") if line.startswith("op "))
    reply = core.ask("witness\n" + emitted.text)
    names = ("accepted", "ray", "depth", "given", "targets", "live", "plain", "compiles", "gaussFwd", "bwdOk",
             "fwdFresh", "gateFresh", "unshared", "kinkFree", "kinkFresh")
    assert reply.split("\n") == [f"{name} true" for name in names], reply


@needs_core
def test_an_input_read_through_storage_labels_leaves_its_axes_unplaced():
    """`scalar._labelling` places no axis of an input its term reads through storage labels (a permuting reshape),
    rather than failing to order them; the core parses the op line."""
    g = Graph()
    d, n = g.dim("width", width=1), g.dim("n")
    y = g.reshape(g.input("x", (d, n), encoding=DENSE), (n, d), "perm")
    y.producer.attrs.update(order=(0, 2, 1))
    assert core.passes("\n".join(certificate.overlap_lines(g, frozenset()))) == {}


def test_the_training_check_trains_the_readout_bias():
    """`trainCheck` takes zero-init hidden biases (`b_in`, `b_h1`) and the readout bias (`Prog.rbias`, a program
    parameter by the term's structure): mlp2_relu SGD's witness holds in full. Fails, not skips, without the core."""
    reply = core.ask("witness\n" + _grid("mlp2_relu", SGD).text).split("\n")
    assert "compiles true" in reply, reply
    assert all(line.endswith(" true") for line in reply if line), reply


@pytest.mark.parametrize("out, edit, why", [
    # a scalar bias broadcast over the logits: under cross-entropy it never moves, one bias per logit would
    ("b_out", lambda line: line.replace("leaf%201%202%20co", "leaf%200%20co"), "b_out: an op after the readout"),
    ("b_out", lambda line: line.replace(" factor=_ ", " factor=1 "), "b_out: a readout bias with a factor"),
    ("W_out", lambda line: line.replace(" loss=0 ", " loss=1 "), "several loss inputs"),
])
def test_compile_refuses_a_readout_bias_it_cannot_train(out, edit, why):
    """`compile` trains a readout bias only with one entry per logit, no factor, and the loss reading the bias alone
    (`lossLaw`: one loss input, so never two biases)."""
    emitted = _grid("mlp2_relu", SGD)
    lines = [edit(line) if line.startswith("op ") and f" out={out} " in line else line
             for line in emitted.text.split("\n")]
    assert lines != emitted.text.split("\n")
    reply = core.ask("witness\n" + "\n".join(lines)).split("\n")
    assert f"compiles false: {why}" in reply, reply
