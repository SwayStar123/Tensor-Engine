"""The derivation certificate boundary (split from `tests/test_derivation_certificate.py`: its own unit)."""
from __future__ import annotations

import re
from dataclasses import replace
from fractions import Fraction
from unittest import mock
from urllib.parse import quote
import pytest
from tensor_engine import (ADAM, Graph, Mono, assumptions, certificate, claims, core, derive_for, onset, parameterize,
                           rules, solve)
from tensor_engine.assumptions import Assumptions, Decision, attained_divisors
from tensor_engine.calculus import SGD
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import Var
from tensor_engine.graph import DENSE
from tensor_engine.model_zoo import models as M
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives.rope import rotary
from tests.cached import cache
from tests.plants import certificate as plants
from tools.derivation_certificate import checked
from tests.test_derivation_certificate import (
    ACCEPTED_CREDIT,
    _NON_LAZY,
    _attend_calls,
    _attend_rejections,
    _attention_block,
    _context,
    _digit_projection,
    _embeddings,
    _emitted,
    _edited,
    _frozen_heads,
    _grid,
    _head_gradient,
    _heads_split_emitted,
    _members,
    _rejections,
    _stack,
    _stack_chain,
    _summed_attention,
    _summed_emitted,
    _tanh,
    _two_embeddings,
    _unstated,
    _verdict,
    _with_fields,
    _zero_bias_cert,
    needs_core,
)


@needs_core
def test_an_untied_stacks_residual_claims_need_no_depth_premise_and_a_tied_one_stays_refused():
    """`Cert.flipShows`: the core's mean-zero writes show the residual claims' depth premises at an untied update; read
    depth tied, the update is refused."""
    e = _stack()
    (untied,) = certificate.check([e])
    assert set(untied.verdicts.values()) == {"certified"}, untied.verdicts
    (tied,) = certificate.check([_edited(e, lambda lines: [line.replace(" dt=- ", " dt=res ") for line in lines])])
    refused = [verdict for verdict in tied.verdicts.values() if "reads depth tying (Assumptions.depth_tied)" in verdict]
    assert len(refused) == len(tied.verdicts), tied.verdicts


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
@pytest.mark.parametrize("fault", [
    lambda line: re.sub(r" el=\S+", " el=stream", line) if line.startswith("assume ") else line,
    lambda line: line.replace(" depth=depth:1 ", " depth=depth:1/2 ") if " out=res " in line else line],
    ids=["earliest layer", "not its stream's depth"])
def test_a_stream_updates_depth_read_is_the_cores_only_at_its_streams_declared_depth(fault):
    """`DepthRead.decide`: the stack's residual reads its stream's declared depth, so no coefficient is blocked on its
    `depth` read (with `depth tying`, which reads first, accepted); its stream read at the earliest layer (`el`,
    emitted from `Assumptions.earliest`), or a depth other than the stream start's, puts it back."""
    assert " el=stream|res" in " " + certificate._assume(Assumptions(earliest=("stream", "res")), None)
    def blocked(lines):
        report = plants._checked(lines, frozenset({"depth tying"}), rebound=True, of=_stack)
        return {family for family, _ in (*report.blockers.values(), *report.step_blockers.values())}
    lines = _stack().text.split("\n")
    assert "depth" not in blocked(lines)
    faulty = [fault(line) for line in lines]
    assert faulty != lines and "depth" in blocked(faulty)


@needs_core
def test_a_rejected_exact_minimum_row_gives_way_to_the_recipe_operand_the_core_justifies():
    """`Cert.relaxedRows`: the stack's final norm bounds its change by an exact minimum, a row no justification may
    read; the emitter lists the cap-relaxed recipe operand the core proposes in its place, so with the stack's depth
    premises stated every exponent certifies. That row forged back to the minimum's leaves `sigma[W_out]` refused."""
    premises = ("per-layer buffers differ", "writes mean zero over depth", "depth-tied blocks")
    chain = [e.text.split("\n") + [f"stated {certificate.token(p)}" for p in premises] for e in _stack_chain()]
    check = lambda texts: certificate.check([certificate.rebound(e, t) for e, t in zip(_stack_chain(), texts)])
    assert all(v == "certified" for report in check(chain) for v in report.verdicts.values())
    lines = chain[1]
    rows, whys = plants._of(lines, "row "), plants._of(lines, "why ")
    minimum = {int(line.split()[1]) for line in plants._of(lines, "var ") if line.split()[2] == "M"}
    read = next(i for i, row in enumerate(rows) if minimum & set(certificate.entries(row.split()[2]))
                and whys[i] == whys[-1])
    forged = [rows[read] if line == rows[-1] else line for line in lines]
    sigma = next(v for v in _stack_chain()[1].variables if str(v) == "sigma[W_out]")
    assert "reads an exact minimum" in check([chain[0], forged, chain[2]])[1].verdicts[sigma]


def test_listed_rows_go_after_the_solves_own_and_move_its_split_alternatives_past_them():
    """`_listed`: a proposed row follows the listed rows, its justification theirs; a proof's or bound's alternative
    row (an index past the listed rows) moves past it, a listed row's index stays."""
    text = "\n".join(["row 0 0:1", "row 0 1:1", "point 0 0", "proof 0 S 0 2 L 0:1,2:1 L 1:1,2:1", "ub 1:1 E 2:1,1:1",
                      "why bound 0", "why bound 1"])
    e = certificate._listed(certificate.Emitted(text, [], "", {}), [["0", "0:1,1:-1", "rule 0 -"]])
    assert e.text.split("\n") == ["row 0 0:1", "row 0 1:1", "row 0 0:1,1:-1", "point 0 0",
                                  "proof 0 S 0 2 L 0:1,3:1 L 1:1,3:1", "ub 1:1 E 1:1,3:1", "why bound 0", "why bound 1",
                                  "why rule 0 -"]
    assert e.appended == 1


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
@pytest.mark.parametrize("rotated", [False, True])
def test_two_sided_forward_scales(rotated):
    e = _frozen_heads() if rotated else _heads_split_emitted(False)
    report, = certificate.check([e])
    assert report.steps["grad", "W_q"] == "certified", report.steps
    if rotated:
        assert "contraction forward moments" in report.step_reads["grad", "W_q"][1]
    with mock.patch.object(core, "available", lambda: False):
        assert _head_gradient(e) == certificate.UNAVAILABLE


@needs_core
def test_optional_bound_cannot_change_a_frozen_point():
    """The tight first cap needs no update. Its optional LP proof still needs the full change recipe."""
    e = _frozen_heads()
    u = replace(e, text=e.text + "\nub 0:1 L 0:1")
    clean, extra = certificate.check([e, u])
    assert clean.rows == extra.rows and not clean.rejected
    assert clean.steps["grad", "W_q"] == extra.steps["grad", "W_q"] == "certified"
    assert clean.justified[Var("sigma", "W_k")] == extra.justified[Var("sigma", "W_k")] == "given"
    assert not clean.bounds
    bound, = extra.bounds
    assert bound.verdict.startswith("uncertified:") and "Dshared" in bound.verdict
    with mock.patch.object(core, "available", lambda: False):
        absent, = certificate.check([u])
    assert absent.steps["grad", "W_q"] == absent.verdicts[Var("sigma", "W_k")] == certificate.UNAVAILABLE


@needs_core
@pytest.mark.parametrize("shift, blocker", [(1, "recipe row"), (-1, "desideratum coverage")])
def test_frozen_keys_cannot_bypass_the_softmax_regime(shift, blocker):
    """Only F caps are listed. Growing logits violate stability; shrinking logits
    miss the enabled nondegenerate read without its member premise."""
    e = _frozen_heads()
    k = e.variables.index(Var("sigma", "W_k"))
    q = e.solution[k] + shift
    grad = e.steps["grad", "W_q"] + shift
    lines = [line for line in e.text.splitlines() if not line.startswith("stated nondegenerate%20read")]
    for i, line in enumerate(lines):
        if line.startswith("point "):
            point = line.split()
            point[k + 1] = str(q)
            lines[i] = " ".join(point)
        elif line.startswith(f"given {k} "):
            lines[i] = f"given {k} {q}"
        elif line.startswith("coef grad W_q "):
            lines[i] = f"coef grad W_q {grad}"
    bad = replace(certificate.rebound(e, lines), solution=e.solution | {k: q}, steps={("grad", "W_q"): grad})
    report, = certificate.check([bad])
    assert report.rows[0] == report.rows[1] > 0
    assert report.step_blockers["grad", "W_q"][0] == blocker
    assert report.blockers[Var("sigma", "W_k")][0] == blocker
    if shift < 0:
        assert "nondegenerate read at scores" in report.steps["grad", "W_q"]


@needs_core
def test_product_law_after_a_shared_use_cannot_be_substituted_by_a_statement():
    """Make the query path read the key draw too. The query draw still provides
    pair flips. Even stating the product law cannot restore the extra witness."""
    e = _frozen_heads()
    lines = e.text.splitlines()
    i = next(i for i, line in enumerate(lines) if " out=left " in line)
    slot = e.variables.index(Var("sigma", "W_k"))
    lines[i] = lines[i].replace("pname=_", "pname=W_k").replace("draw=0 unk=0", "draw=1 unk=1").replace(
        "law=-", "law=gaussian")
    lines = [line.replace(" p=0 ", f" p=1 sigma=${slot}:1 mu=_ grown=_ ") if line.startswith(f"call {i} forward ")
             else line for line in lines]
    assert "contraction forward product law, decided by the engine" in _head_gradient(certificate.rebound(e, lines))
    premise = quote("contraction forward product law")
    lines = [f"stated {premise} scores" if line.startswith(f"decided {premise} ") else line for line in lines]
    assert "divisor rests on attained divisors at scores," in _head_gradient(certificate.rebound(e, lines))


@needs_core
def test_missing_post_transform_moments():
    e = _frozen_heads()
    lines = [line for line in e.text.splitlines() if line != "stated contraction%20forward%20moments scores"]
    assert lines != e.text.splitlines()
    assert "contraction forward moments, not stated" in _head_gradient(certificate.rebound(e, lines))


@needs_core
@pytest.mark.parametrize("out,old,new", [
    ("replicate", "%20p%20", "%20k%20"),
    ("unflatten", "%20p%20", "%20k%20"),
    ("W_v", " ov=M:0:_ ", " ov=M:0:0 "),
    ("embed", " mapped=0 ", " mapped=1 "),
    ("embed", " mapped=0 ", " "),
    ("embed", " ball=0 ", " ball=1 "),
    ("embed", " pview=0 ", " pview=1 "),
])
def test_unwitnessed_average(out, old, new):
    e = _heads_split_emitted(False)
    lines = [line.replace(old, new, 1) if f" out={out} " in line else line for line in e.text.splitlines()]
    assert lines != e.text.splitlines()
    assert "divisor rests on attained divisors at avg," in _head_gradient(certificate.rebound(e, lines))


@needs_core
def test_omitted_feature_is_not_a_total_view():
    """The copy before the radix omits the last source label, then it reappears
    at the output. Position still matches but Term.Valued.pull can pad."""
    e = _frozen_heads()
    lines = [line.replace(quote("move 5 0 1 2 4 3"), quote("move 4 0 1 2 4"))
             if " out=replicate " in line else line for line in e.text.splitlines()]
    assert lines != e.text.splitlines()
    assert "divisor rests on attained divisors at avg," in _head_gradient(certificate.rebound(e, lines))


@needs_core
@pytest.mark.parametrize("role", ["Q:1;K:0", "Q:0;K:0"])
def test_moments_do_not_waive_the_joined_volume(role):
    # The free heads axis grows. The contraction is over the fixed feature axis.
    e = _frozen_heads()
    lines = [line.replace(" ov=Q:1;K:1 ", f" ov={role} ") for line in e.text.splitlines()]
    assert lines != e.text.splitlines()
    result = _head_gradient(certificate.rebound(e, lines))
    assert "divisor rests on attained divisors at scores," in result


@needs_core
@pytest.mark.parametrize("out", ["W_q", "W_v"])
def test_an_undrawn_projection_fails_before_the_dot_or_average(out):
    e = _frozen_heads()
    lines = [line.replace(" draw=1 ", " draw=0 ") if f" out={out} " in line else line for line in e.text.splitlines()]
    assert lines != e.text.splitlines()
    assert "reads init coherence (Assumptions.init_coherent), decided by the engine" in _head_gradient(certificate.rebound(e, lines))


@needs_core
@pytest.mark.parametrize("old,new,success", [
    ("2 0 1 leaf 0", "2 1 0 leaf 0", True),
    ("mul 2 2 3", "mul 2 3 2", True),
    ("mul 2 2 3", "div 2 2 3", False),
    ("leaf 2 3 2", "leaf 2 2 3", False),
])
def test_one_hot_requires_a_column_in_storage_order(old, new, success):
    """The input encoding and scalar-program fields alone cannot grant the lookup."""
    e = _heads_split_emitted(False)
    lines = e.text.splitlines()
    i = next(i for i, line in enumerate(lines) if " out=embed " in line)
    head, vt = lines[i].split(" vt=")
    assert quote(old) in vt
    lines[i] = head + " vt=" + vt.replace(quote(old), quote(new), 1)
    result = _head_gradient(certificate.rebound(e, lines))
    if success:
        assert result == "certified"
    else:
        assert "divisor rests on attained divisors at avg," in result


@needs_core
@pytest.mark.parametrize("order,ok", [("1,0", True), ("0,1", True), ("0,0", False), ("0,2", False), ("0", False)])
def test_column_storage_order(order, ok):
    e = _heads_split_emitted(False)
    lines = [re.sub(r" pview=0( rawOrder=\S+)? ", f" pview=1 rawOrder={order} ", line) if " out=embed " in line
             else line for line in e.text.splitlines()]
    assert lines != e.text.splitlines()
    result = _head_gradient(certificate.rebound(e, lines))
    if ok:
        assert result == "certified"
    else:
        assert "divisor rests on attained divisors at avg," in result


@needs_core
@pytest.mark.parametrize("functional", [True, False])
def test_traced_storage_order_is_the_executed_view_not_nominal_axes(functional):
    from tests.test_embedding_max_norm import _trace
    from tensor_engine.graph import StorageOrder

    traced, model = _trace(functional)
    op = next(op for op in traced.graph.ops if op.attrs.get("parameter_map") is not None)
    view = op.attrs["parameter_map"]
    weight = model.embed.weight
    assert view.apply(weight).equal(weight.T)
    assert certificate._storage_fields(op)["rawOrder"] == "1,0"
    # Same nominal axes but an arbitrary action must not inherit the permutation.
    op.attrs["parameter_map"] = replace(view, apply=lambda w: w.T[:1].expand_as(w.T))
    assert certificate._storage_fields(op)["rawOrder"] == "-"

    class Overridden(StorageOrder):
        def __call__(self, value):
            return value.T[:1].expand_as(value.T)

    op.attrs["parameter_map"] = replace(view, apply=Overridden((1, 0)))
    assert certificate._storage_fields(op)["rawOrder"] == "-"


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
    """`Overlap.decide`: attention_block's attend reads its overlap from the graph (rows of a contraction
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
    # a keymask of zero scores, which no Python term rule evaluates: the onset sweep refuses it, the lines leave its
    # zero to the core's reading of its program (`certificate.init_zeros`)
    with pytest.raises(DerivationError, match="mask: computed from constants at init"):
        onset.zero_at_init(masked, {"W_in"})
    mask, = [line for line in certificate.overlap_lines(masked, frozenset({"W_in"})) if " out=mask " in line]
    assert " prog=" in mask and " zero=" not in mask

    # A declared zero is available when binding the operand list. A solve-only zero must not
    # let replay restore the overlap without a bound score operand.
    from tests.test_sequence import _normed_attention
    for declared in (True, False):
        g = _normed_attention(False, Mono.of(width=2), mask="none",
                              wrap=lambda g, p: g.bias(p, "pb", zero_init=declared))
        d, emitted = certificate.emit(lambda: solve.derive(g, init={} if declared else {"pb": "zero"}))
        assert emitted
        if not declared:
            assert d.forward["o"] == d.forward["W_v"]
            assert any(i.startswith("o: no verified source") for i in d.issues)
        for e, report in zip(emitted, certificate.check(emitted), strict=True):
            rows = e.text.splitlines()
            op, = [line for line in plants._of(rows, "op ") if " out=o " in line]
            assert (" reads=scores " if declared else " reads=- ") in op
            calls = {f"call {i}" for i, line in enumerate(plants._of(rows, "call "))
                     if line.split()[1] == op.split()[1]}
            assert calls
            rejected = [why for why in report.rejected.values() if why.split(":")[0] in calls]
            if declared:
                assert not rejected
            else:
                assert any("attend reads across overlap" in why for why in rejected)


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
    assert not report.limit
    with mock.patch.object(core, "available", lambda: False):
        sized, (projection,) = certificate.emit(lambda: derive_for(_digit_projection(6, 2, 3), ADAM))
        plain, (block,) = certificate.emit(lambda: derive_for(M.mlp(2), ADAM))
    law = assumptions.GAUSSIAN_INIT_DRAWS
    stated = f"stated {certificate.token(law.name)}"
    assert law in sized.stated and assumptions.MATRIX_FAN_SIZES in sized.stated
    assert projection.text.splitlines().count(stated) == 1
    assert law not in plain.stated and stated not in block.text.splitlines()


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
    """Non-vacuity of `EndToEnd.end_to_end`: the core's witness deciders, sound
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


@pytest.mark.parametrize("out, edit, why", [
    # a scalar bias broadcast over the logits: under cross-entropy it never moves, one bias per logit would
    ("b_out", lambda line: line.replace("leaf%201%202%20co", "leaf%200%20co"), "b_out: an op after the readout"),
    ("b_out", lambda line: line.replace(" factor=_ ", " factor=1 "), "b_out: a readout bias with a factor"),
    ("W_out", lambda line: line.replace(" loss=0 ", " loss=1 "), "several loss inputs"),
])
def test_compile_refuses_a_readout_bias_it_cannot_train(out, edit, why):
    """`compile` trains a readout bias only with one entry per logit, no factor, and the loss reading the bias alone
    (`lossLaw`: one loss input, so never two biases)."""
    _, emitted = _emitted(SGD)
    lines = [edit(line) if line.startswith("op ") and f" out={out} " in line else line
             for line in emitted.text.split("\n")]
    assert lines != emitted.text.split("\n")
    reply = core.ask("witness\n" + "\n".join(lines)).split("\n")
    assert f"compiles false: {why}" in reply, reply


@cache
def _stepped(optimizer=ADAM):
    derivation, (emitted,) = certificate.emit(lambda: derive_for(M.mlp(), optimizer), optimizer)
    return derivation, emitted


@cache
def _stepped_report() -> certificate.Report:
    """mlp's Adam certificate, checked strictly."""
    return certificate.check([_stepped()[1]])[0]


@needs_core
def test_step_coefficients_certify_at_the_rendered_rules_or_name_their_first_rejection():
    """Adam's lr and weight decay rest on the step claims alone; its eps on the gradient the backward rows rebuild; a
    lookup's gradient on the read share the core decides from its bound counts (`Cert.readShare`), which with its
    shared ids' share falling rests on the uniform id law: unstated, the engine's share is read and refused."""
    derivation, emitted = _stepped()
    report = _stepped_report()
    rendered = parameterize(derivation, ADAM)
    for kind, field in zip(certificate.STEP_KINDS[1:], ("lr", "eps", "weight_decay")):
        assert report.steps[kind, "W_h1"] == "certified"
        assert emitted.steps[kind, "W_h1"] == getattr(rendered["W_h1"], field).get("width")
    assert report.step_reads["lr", "W_h1"][0] == ("adam_step_bound",)
    assert set(report.step_reads["wd", "W_h1"][0]) == {"weight_decay_equilibrium", "adam_step_bound"}
    assert {"decay step stationarity", "decay equilibrium"} <= set(report.step_reads["wd", "W_h1"][1])
    assert "adam_damping" in report.step_reads["eps", "W_h1"][0]
    assert report.steps["grad", "W_h1"] == "certified"
    assert report.steps["grad", "W_in"] == "certified"
    assert report.steps["lr", "W_in"] == "certified"
    counts = " lookup_ids=1 lookup_uses=1"
    lines = [line.replace(counts, " lookup_ids=width:1 lookup_uses=width:1") for line in emitted.text.split("\n")]
    assert sum(counts in line for line in emitted.text.split("\n")) == 1
    falling = plants._checked(lines, frozenset(), rebound=True, of=lambda: emitted)
    assert falling.step_blockers["grad", "W_in"] == ("read_share", True)


@needs_core
def test_bias_pullback_adds_no_power_on_a_renamed_axis():
    """The readout bias passes the unit seed unchanged; the readout input is also unit."""
    _, e = _stepped()
    key = "grad", "W_out"
    assert e.steps[key] == 0
    renamed = certificate.rebound(e, e.text.replace("width", "#g").splitlines())
    forged = replace(renamed, steps=e.steps | {key: Fraction(1)},
                     text=renamed.text.replace("coef grad W_out 0", "coef grad W_out 1"))
    clean, bad = certificate.check([renamed, forged])
    assert clean.steps[key] == "certified"
    assert bad.step_blockers[key] == ("step value", False)


@needs_core
def test_a_counted_gradient_rests_on_its_terms_moments_at_every_count():
    """Two terms of a counted gradient sum can cancel whatever the count (a norm gain broadcast over
    two rows), so a broadcast parameter's gradient rests on `sum term moments` at every count
    (`Core/Attained.lean`'s `termMomentRests`): it reports it, and with it unstated its gradient is refused."""
    _, emitted = _stepped()
    premise = assumptions.SUM_TERM_MOMENTS.name
    report = _stepped_report()
    assert report.steps["grad", "b_h1"] == "certified"
    assert premise in report.step_reads["grad", "b_h1"][1]
    scoped = f"stated {certificate.token(premise)}"
    lines = [line for line in emitted.text.splitlines() if line != f"{scoped} b_h1"]
    assert f"{scoped} W_out" in lines and f"s{scoped} b_h1" in lines
    none = [line for line in lines if not line.startswith(scoped + " ")]
    # Separate derivations: solves of one derivation share their premise records (`Chain.checkedChain`).
    (without,), (absent,) = (certificate.check([certificate.rebound(emitted, ls)]) for ls in (lines, none))
    for refused in (without, absent):
        assert refused.step_blockers["grad", "b_h1"][0] == "unstated premise"
        assert premise in refused.steps["grad", "b_h1"]
    assert report.verdicts[Var("mu", "b_h1")] == "certified"
    assert "no attained gradient path" in without.verdicts[Var("mu", "b_h1")]


@needs_core
def test_plant_a_misstated_step_coefficient_is_uncertified():
    _, emitted = _stepped()
    stated = f"coef lr W_h1 {emitted.steps['lr', 'W_h1']}"
    assert stated in emitted.text.split("\n")
    report, = certificate.check([replace(emitted, text=emitted.text.replace(stated, "coef lr W_h1 5"))])
    assert report.steps["lr", "W_h1"].startswith("uncertified: its rows give")
    assert report.step_blockers["lr", "W_h1"] == ("step value", False)
    assert report.steps["wd", "W_h1"] == "certified"


@needs_core
def test_plant_a_step_reading_other_than_the_transforms_is_refused():
    """`readingOf`: an `sx` line whose entry claim reads the gradient at another power than the `xf` descriptor's."""
    _, emitted = _stepped()
    lines = [line.replace(" adam_step_bound ", " sgd_momentum ") if line.startswith("sx W_h1 ") else line
             for line in emitted.text.split("\n")]
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    report, = certificate.check([replace(emitted, text="\n".join(lines), bound_digest=bound)])
    assert bound != emitted.bound_digest
    assert report.step_blockers["lr", "W_h1"] == ("step reading", False)


@needs_core
def test_exponent_verdicts_do_not_read_the_step_lines():
    """A rendered rule's premises are stated for its step coefficients only (`sstated`): the exponents' verdicts and
    reads are those of the certificate without an optimizer."""
    _, emitted = _stepped()
    _, plain = _emitted()
    assert any(line.startswith("sstated ") for line in emitted.text.split("\n"))
    assert [line for line in emitted.text.split("\n") if line.startswith("stated ")] == [
        line for line in plain.text.split("\n") if line.startswith("stated ")]
    stepped, bare = _stepped_report(), *certificate.check([plain])
    assert (stepped.verdicts, stepped.reads) == (bare.verdicts, bare.reads)


@needs_core
def test_a_gradient_scaled_step_is_certified_only_through_its_backward_rows():
    """SGD's lr reads the stored gradient: where a backward row is not shown attained it is uncertified there."""
    _, emitted = _stepped(SGD)
    report, = certificate.check([emitted])
    assert report.steps["lr", "W_out"] == "certified" and "sgd_momentum" in report.step_reads["lr", "W_out"][0]
    assert report.step_blockers["lr", "W_h1"] == ("unattained", True)
    assert report.step_blockers["eps", "W_h1"] == ("unstated coefficient", True)


@cache
def _attention_steps():
    return certificate.emit(lambda: derive_for(M.attention_block(), ADAM), ADAM)[1]


@cache
def _attention_reports():
    return certificate.check(_attention_steps())


@needs_core
def test_a_fixed_id_space_attains_the_average_even_over_growing_keys():
    """The sequence solve has growing positions but only a fixed table's worth of distinct values."""
    i = next(i for i, e in enumerate(_attention_steps()) if "axis seq" in e.text.splitlines())
    report = _attention_reports()[i]
    assert report.steps["grad", "W_q"] == "certified", report.steps["grad", "W_q"]
    with mock.patch.object(core, "available", lambda: False):
        absent = certificate.check(_attention_steps())[i]
    assert absent.steps["grad", "W_q"] == certificate.UNAVAILABLE


@needs_core
@pytest.mark.parametrize("fault", ["support", "axis"])
def test_a_growing_average_needs_fixed_ids_on_the_key_axis(fault):
    """Neither an unchanged collision field nor an unchanged map role suffices."""
    e = next(e for e in _attention_steps() if "axis seq" in e.text.splitlines())
    lines = e.text.splitlines()
    if fault == "support":
        lines = _with_fields(lines, "embed", insizes="seq:1")
    else:
        # Keep the feature layout, but remove the position label from the value map.
        lines = [line.replace("%20p%20", "%20k%20", 1) if " out=W_v " in line else line for line in lines]
    assert lines != e.text.splitlines()
    report, = certificate.check([certificate.rebound(e, lines)])
    assert "divisor rests on attained divisors at attn, not stated" in report.steps["grad", "W_q"], report.steps


@needs_core
def test_an_average_read_coherent_is_credited_by_its_claim():
    """`claims.COHERENT_SUM`: attention_block's attend average, read coherent on `coherent averages`, credits the rows
    reading it, so its second solve certifies W_o's exponents and step."""
    report = _attention_reports()[1]
    for name in ("sigma[W_o]", "mu[W_o]"):
        assert _verdict(report, name) == "certified"
        claims_read, premises = {str(v): r for v, r in report.reads.items()}[name][:2]
        assert claims.COHERENT_SUM.name in claims_read and assumptions.COHERENT_AVERAGE.name in premises
    assert report.steps["lr", "W_o"] == report.steps["wd", "W_o"] == "certified"


@needs_core
@pytest.mark.parametrize("gain", ["ln", "ln_f"])
def test_a_norm_gains_gradient_reads_no_claim_of_a_branch_it_does_not_take(gain):
    """`Expr.specialize`: an rms norm's gain gradient drops its coherent term (mean-free) and a decided choice between
    agreeing branches, noting only the claims of the branches they take, so no l2 output claim's unattained role is
    charged."""
    assert _attention_reports()[1].step_blockers.get(("grad", gain), ("certified",))[0] != "unattained"


@needs_core
def test_no_step_coefficient_reads_an_exact_minimum():
    """`stepLines_minima`: the steps are re-derived with x*'s exact minima cleared, so attention_block's gradients
    through its norm, whose saturated change is an unsettled minimum, certify without reading it."""
    report = _attention_reports()[1]
    minima = [v for v in _attention_steps()[1].variables if v.kind == "M"]
    assert any(report.verdicts.get(v) != "certified" and v not in report.justified for v in minima)
    assert report.steps["grad", "W_q"] == report.steps["eps", "W_o"] == "certified"
    assert not {v for reads in report.step_reads.values() for v in reads[2]} & set(minima)


@needs_core
def test_a_step_reading_an_unsettled_variable_is_refused():
    """`coefVerdict`: mlp's W_h1 gradient reads the variable the solve's last lex step settles; with that step's dual
    cut short the variable is unsettled and the gradient is refused on reading it."""
    _, emitted = _stepped()
    lines = emitted.text.split("\n")
    last = [line for line in lines if line.startswith("step ")][-1]
    target = int(last.split()[1])
    report = _stepped_report()
    assert target in [emitted.variables.index(v) for v in report.step_reads["grad", "W_h1"][2]]
    planted, = certificate.check([replace(emitted, text="\n".join(f"step {target} 0:1" if line == last else line
                                                                  for line in lines))])
    assert planted.steps["grad", "W_h1"].startswith(f"uncertified: reads variable {target}: "), planted.steps


def _sized_eps(edit) -> tuple[str, tuple]:
    """attention_block's width-solve eps of W_q, which the engine sizes at its init gradient (`size_eps`), each line
    edited by ``edit``: its verdict and first blocker."""
    e = _attention_steps()[1]
    report, = certificate.check([certificate.rebound(e, [edit(line) for line in e.text.split("\n")])])
    return report.steps["eps", "W_q"], report.step_blockers.get(("eps", "W_q"))


@needs_core
def test_an_eps_sized_at_another_reading_is_rebuilt_at_both_gradient_scales():
    """`Core/StepCoef.lean` `epsOf`: W_q's eps is the damping claim at the smaller of its gradients at both scales, the
    init one replayed with `gs` flipped. Its copies do not grow and the gradient reads no unsettled minimum, so both
    certify. A size below the rebuilt one may use a reading not rebuilt (open); one above is refused."""
    report = _attention_reports()[1]
    assert report.steps["eps", "W_q"] == report.steps["grad", "W_q"] == "certified"
    resized = lambda q: lambda line: f"coef eps W_q {q}" if line == "coef eps W_q -1" else line
    assert _sized_eps(resized(-2))[1] == ("not implemented", True)
    assert _sized_eps(resized(0))[1] == ("step value", False)


@needs_core
def test_a_broadcast_mean_above_one_stays_a_decided_read():
    """Replay init first: only the other scale can see W_q's oversized training-only mean."""
    def oversized(line):
        return line.replace("gs=training", "gs=init").replace("W_q>1>1", "W_q>width:1>1")

    verdict, blocker = _sized_eps(oversized)
    assert blocker == ("broadcast mean", True)
    assert verdict.startswith("uncertified: at the other gradient scale: the parameter row of W_q:")
    assert "no single value" not in verdict


@needs_core
def test_an_eps_sized_at_init_needs_a_loss_law_that_keeps_its_seed():
    """`otherGrad`: at init the rows read the loss seed as attained, which only a proved law keeps
    (`Netsor.provedLoss`); mse's vanishes as its output nears its target, so the sized eps is not rebuilt."""
    verdict, blocker = _sized_eps(lambda line: line.replace("lossLaw=cross_entropy", "lossLaw=mse"))
    assert blocker == ("not implemented", True)
    assert verdict == "uncertified: the loss input unembed's law is not proved to keep its seed at init"


@cache
def _deep_emitted():
    return certificate.emit(lambda: derive_for(M.deep_transformer(), ADAM), ADAM)


def _deep_steps():
    return _deep_emitted()[1][0]


@cache
def _deep_reports():
    return certificate.check(_deep_emitted()[1])


@needs_core
def test_growing_copies_explain_the_unchecked_training_only_mean():
    """The gain is shared over heads: the pick changes with the mean on width and the joint ray, not depth."""
    d, solves = _deep_emitted()
    depth, width, ray = _deep_reports()
    with mock.patch.object(core, "available", lambda: False):
        unavailable = certificate.check(solves)
    for gain in ("q_norm", "k_norm"):
        for step in ("grad", "eps"):
            key = step, gain
            assert all(r.steps[key] == certificate.UNAVAILABLE for r in unavailable)
            assert depth.steps[key] == "certified"
            for axis, report, solve in (("width", width, solves[1]), ("ray", ray, solves[2])):
                # Single use, Adam damping power one: remove the common output cotangent from both readings.
                rates = dict.fromkeys(d.solve_axes if axis == "ray" else (axis,), Fraction(1))
                g = d.exponent_at("grad", gain, rates)
                assert isinstance(g, Fraction)
                x, y = solve.steps["grad", gain] - g, solve.steps["eps", gain] - g
                assert report.step_blockers[key] == ("broadcast mean", True)
                why = report.steps[key]
                assert "decided by the engine: no core fact checker" in why, why
                assert "unit mean at training and absence at init" in why, why
                assert f"at fixed training inputs on {axis}: unit mean {x} > absent {y}" in why, why
                assert "no single value holds across all admissible mean tables" in why, why


@cache
def _pinned_stream():
    """Only F caps are listed. All parameters are frozen with given scale 1, all forward
    coordinates are 0, and both residual factors are 1/L. No lex step checks the recipe."""
    e = _deep_steps()
    assert "axis depth" in e.text.splitlines()
    keep = {i: v for i, v in enumerate(e.variables) if v.kind in ("F", "sigma")}
    slots = {i: k for k, i in enumerate(keep)}
    variables = list(keep.values())
    pins = {k: Fraction(0) for k, v in enumerate(variables) if v.kind == "sigma"}
    lines = []
    for line in e.text.splitlines():
        if line.startswith("op "):
            scale = "depth:-1" if " stream=stream " in line else "1"
            lines.append(line.replace(" tr=1 ", " tr=0 ").replace(" factor=free ", f" factor={scale} "))
        elif line.startswith(("stream ", "axis ", "assume ", "xf ", "stated ", "decided ")):
            lines.append(line)
        elif line.startswith("call ") and line.split()[2] == "forward":
            # Keep the ordinary F calls, not auxiliary affine reruns.
            xs = line.split(" xs=")[1].split()[0]
            if any(e.variables[int(i)].kind != "F" for i in re.findall(r"\$(\d+)", xs)):
                continue
            frozen = re.sub(r" (mu|grown)=\S+", r" \1=_", line)
            lines.append(re.sub(r"\$(\d+)", lambda m: f"${slots[int(m[1])]}", frozen))
    for k, v in enumerate(variables):
        lines.append(f"var {k} {v.kind} {v.owner}")
        if k in pins:
            lines.extend([f"given {k} 0", f"pin {k}"])
        else:
            lines.extend([f"row 0 {k}:1", f"why bound {k}"])
    for premise in (assumptions.PER_LAYER_BUFFERS_DIFFER, assumptions.WRITES_MEAN_ZERO_OVER_DEPTH,
                    assumptions.DEPTH_TIED_BLOCKS):
        lines.append("stated " + quote(premise.name, safe=""))
    lines.extend(["point " + " ".join("0" for _ in variables), "coef grad W_q -1"])
    return certificate.rebound(certificate.Emitted("", variables, "", pins, {("grad", "W_q"): Fraction(-1)}), lines)


@needs_core
def test_the_streams_lookup_survives_the_writes_before_the_attention_average():
    """Both depth sums fit the incoming scale; the step passes without any lex steps."""
    e = _pinned_stream()
    report, = certificate.check([e])
    assert report.steps["grad", "W_q"] == "certified", report.steps
    with mock.patch.object(core, "available", lambda: False):
        absent, = certificate.check([e])
    assert absent.steps["grad", "W_q"] == certificate.UNAVAILABLE


@needs_core
def test_a_pinned_step_cannot_omit_the_last_writes_depth_bound():
    """The listed rows still hold, but L unscaled writes swamp the embedding."""
    e = _pinned_stream()
    lines = _with_fields(e.text.splitlines(), "res_mlp", factor="1")
    report, = certificate.check([certificate.rebound(e, lines)])
    assert report.rows[0] == report.rows[1] > 0
    assert "depth-summed" in report.steps["grad", "W_q"], report.steps
    assert "depth-summed" in report.verdicts[Var("sigma", "W_down")]


@needs_core
@pytest.mark.parametrize("write", ["shared", "cancel", "nonlocal"])
def test_a_write_without_a_fresh_copy_keeps_the_attention_average_upper_only(write):
    """Feed U twice, subtract that same U, or reuse a layer's draw."""
    e = _pinned_stream()
    lines = e.text.splitlines()
    if write == "nonlocal":
        i = next(i for i, line in enumerate(lines) if line.startswith("stream "))
        stream, start, end, own, block, loop = lines[i].split()
        draws = own.split(";")
        draws.remove("W_down")
        lines[i] = " ".join((stream, start, end, ";".join(draws), block, loop))
    else:
        lines = _with_fields(lines, "res_mlp", **{"in": "res_attn;W_o"})
        f = {v.owner: i for i, v in enumerate(e.variables) if v.kind == "F"}
        lines = [line.replace(f";${f['W_down']}:1", f";${f['W_o']}:1") if line.startswith("call ") else line
                 for line in lines]
        if write == "cancel":
            edited = [line.replace("%20add%20", "%20sub%20") if " out=res_mlp " in line else line for line in lines]
            assert edited != lines
            lines = edited
    report, = certificate.check([certificate.rebound(e, lines)])
    assert "divisor rests on attained divisors at attn, not stated" in report.steps["grad", "W_q"], report.steps


@needs_core
def test_a_norm_gains_own_update_is_attained_only_on_its_products_moments():
    """A gain shared by norms of complementary entries can step where one norm's entries are small, so
    a norm gain's own update rows (`positivity.NORM_OWN_UPDATE`) rest on `product change moments`, which the
    engine states at each trainable norm: withdrawn there, the rows reading that update attained are refused, and the
    norm's desideratum is no longer covered by it."""
    e = _deep_steps()
    premise = quote(assumptions.PRODUCT_CHANGE_MOMENTS.name, safe="")
    norms = {op.output.name for op in M.deep_transformer().ops if op.kind == "norm" and op.param is not None}
    lines = e.text.split("\n")
    kept = [line for line in lines if not (line.split()[:2] == ["stated", premise] and line.split()[-1] in norms)]
    assert len(lines) - len(kept) == len(norms)
    report = _deep_reports()[0]
    without = plants._checked(kept, frozenset(), rebound=True, of=lambda: e)
    refused = {i: why for i, why in without.rejected.items() if why != report.rejected.get(i)}
    passthrough = r"call \d+: passthrough mu's reading is not shown attained"
    covers = rf"the core does not show the desideratum covers ({'|'.join(norms)}): .*"
    assert any(re.fullmatch(passthrough, why) for why in refused.values()), refused
    assert any(re.fullmatch(covers, why) for why in refused.values()), refused
    assert all(re.fullmatch(passthrough, why) or re.fullmatch(covers, why) for why in refused.values()), refused


@needs_core
def test_a_norms_call_with_no_term_in_a_channel_bounds_nothing_there():
    """deep_transformer's norms also read their input's propagated change (channel `prop`, frozen gain), a call putting
    no term in `shared`: their gains' attained shared changes need no attained reading of it (`Core/Divisor.lean`,
    `unprojected`), so the rows' rebuild does not stop there."""
    e = _deep_steps()
    lines = e.text.split("\n")
    norms = {line.split()[1] for line in plants._of(lines, "op ") if " kind=norm " in line}
    prop = {f"call {k}: " for k, line in enumerate(plants._of(lines, "call "))
            if line.split()[1] in norms and " channel=prop " in line}
    report = _deep_reports()[0]
    whys = [*report.verdicts.values(), *report.rejected.values(), *(str(b) for b in report.step_blockers.values())]
    assert prop and not any(call in why for why in whys for call in prop), sorted(set(whys))


def _q_norm_grad(edit=lambda line: line) -> tuple:
    """The first blocker of deep_transformer's W_q gradient, each certificate line edited by ``edit`` (None: dropped)."""
    emitted = _deep_steps()
    lines = [edited for line in emitted.text.split("\n") if (edited := edit(line)) is not None]
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    edited = replace(emitted, text="\n".join(lines), bound_digest=bound)
    report = _deep_reports()[0] if edited == emitted else certificate.check([edited])[0]
    return report.step_blockers.get(("grad", "W_q"), ("certified",))


def _q_norm(**fields):
    return lambda line: _with_fields([line], "q_norm", **fields)[0]


@needs_core
@pytest.mark.parametrize("edit, room", [
    (lambda line: line, True),
    (lambda line: None if line == "stated fixed%20norm%20group%20entries" else line, False),
    (_q_norm(grpu=0), False),
    (_q_norm(grpu=0, grpn=2), True),
    (_q_norm(grpn=1), False),
], ids=["undeclared stated", "undeclared unstated", "unknown", "two entries", "one declared entry stated"])
def test_a_fixed_norm_group_has_room_on_its_entries_or_its_stated_premise(edit, room):
    """`Core/NormGroup.lean`: deep_transformer's q_norm runs over a fixed head dim of undeclared extent; its backward
    is attained on the stated `fixed norm group entries`, or on two declared entries (an rms norm's), never on one, which
    the premise does not override."""
    assert (_q_norm_grad(edit)[0] != "unattained") == room


def _trainer(build, objective=CROSS_ENTROPY):
    import torch
    from tensor_engine import TrainingScale, trace
    from tensor_engine.setup_plan import Groups

    ids = torch.tensor([[2, 1, 0], [1, 2, 1]])
    targets = ids.roll(-1, 1)
    steps = 7
    tokens = ids.numel() * steps
    traced = trace(build, lambda _: (ids,), (16, 32), {"input_1": "BT"}, objective=objective,
                   scale_bases={"batch": ids.size(0), "tokens": tokens})
    spec = Groups(0.007, (0.82, 0.965), {"width": 32, "batch": 4, "tokens": tokens}, 2e-6, ADAM, 0., stock=True)
    training = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))
    return certificate.Trainer(traced, build(16), spec, training=training, confirmed=frozenset(), steps=steps,
                               seq=ids.size(1), batch=(ids.flatten().tolist(), targets.flatten().tolist()),
                               schedule=None, clip=None, hold_betas=False)


def _emit_trainer(trainer):
    return certificate.emit(lambda: derive_for(trainer.traced.graph, ADAM), ADAM, trainer=trainer)


def _check_trainer_groups(trainer, d, e):
    traced, model, spec = trainer.traced, trainer.model, trainer.groups
    rules = parameterize(d, ADAM, training=trainer.training)
    groups = traced.param_groups(model, rules, traced.bases, spec.base_lr, spec.base_eps, optimizer=ADAM,
                                 base_betas=spec.base_betas, base_weight_decay=spec.base_weight_decay,
                                 reference=spec.reference, stock=True)
    fields = [dict(pair.split("=", 1) for pair in line.split()[2:]) for line in e.text.splitlines()
              if line.startswith("op ")]
    by_name = {f["pname"]: f for f in fields}
    for group in groups:
        name = traced.engine_name(group["name"])
        law, init = traced.base_init[name]
        s = Fraction(init) if law == "normal" else 1
        mu = rules[name].multiplier.value(traced.ratios(traced.bases))
        op, = [op for op in d.graph.ops if op.param is not None and op.param.name == name]
        divisor = -d.params[name].sigma.get("width") - (op.factor.get("width") if op.has_factor else 0)
        assert list(map(Fraction, by_name[name]["adPowers"].split(":"))) == [
            e.steps[kind, name] for kind in ("lr", "eps", "wd")]
        assert Fraction(by_name[name]["adUse"]) == Fraction(op.attrs.get("base_factor", 1.0))
        assert list(map(Fraction, by_name[name]["adGauge"].split(":"))) == [s, mu, divisor]
        assert list(map(Fraction, by_name[name]["adGroup"].split(":"))) == [
            Fraction(init) * Fraction(mu), Fraction(group["lr"]) / s, Fraction(group["eps"]) * s]
    assert "module init redrawn" in certificate.untoken(re.search(r" adSetup=(\S+)", e.text)[1])
    form, a, b, steps, seq, x, y = re.search(r" adRun=(\S+)", e.text)[1].split(":")
    assert form == ADAM.transform_for(d.params[name].param, d.params[name].geometry).step_form
    assert all((Fraction(a), Fraction(b)) == tuple(map(Fraction, g["betas"])) for g in groups)
    assert (int(steps), int(seq)) == (trainer.steps, trainer.seq)
    assert (list(map(int, x.split(","))), list(map(int, y.split(",")))) == trainer.batch
    assert all(g["betas"] != spec.base_betas for g in groups)
    return rules, by_name


@needs_core
def test_trainer_wire_uses_the_rendered_groups_and_refuses_other_trajectories():
    """Fixed and indexed CE close for scheduled AdamW, with and without decay."""
    from torch import nn

    def build(width):
        return nn.Sequential(nn.Embedding(11, width), nn.Linear(width, width, bias=False),
                             nn.Linear(width, 11, bias=False))

    trainer = _trainer(build)
    traced, spec = trainer.traced, trainer.groups
    ratios = {k: Fraction(value) / Fraction(spec.reference[k]) for k, value in traced.bases.items()}

    def emit(**changes):
        return _emit_trainer(replace(trainer, **changes))

    d, (e,) = emit()
    rules, by_name = _check_trainer_groups(trainer, d, e)
    assert core.ask("adam-compile\n" + e.text) == "closed"
    certificate.check([e])
    _, (held,) = emit(hold_betas=True)
    base = tuple(map(Fraction, spec.base_betas))
    assert tuple(map(Fraction, re.search(r" adRun=([^ ]+)", held.text)[1].split(":")[1:3])) == base
    assert core.ask("adam-compile\n" + held.text) == "closed"
    _, (summed,) = _emit_trainer(_trainer(build, replace(CROSS_ENTROPY, batch="sum")))
    assert " adReduction=sum:mean:sum" in summed.text
    with pytest.raises(core.CoreError, match="reduction"):
        core.ask("adam-compile\n" + summed.text)
    with pytest.raises(core.CoreError, match="duplicate gs"):
        core.ask("adam-compile\n" + e.text.replace(" gs=training", " gs=training gs=init"))
    with pytest.raises(core.CoreError, match="seed"):
        core.ask("adam-compile\n" + e.text.replace(" seed=1 ", " seed=width:3 "))
    for field in ("adDecay", "adGroup", "adGauge", "adBase", "adSetup", "adBetas", "adStep", "adInit",
                  "adReduction", "adUnscaled", "adLookup", "adPowers", "adUse"):
        with pytest.raises(core.CoreError, match=field):
            core.ask("adam-compile\n" + re.sub(f" {field}=\\S+", "", e.text, count=1))
    rates = (0.25, 0.5, 0.75, 1., 0.75, 0.25, 0.)
    _, (scheduled,) = emit(schedule=rates)
    assert list(map(Fraction, re.search(r" adSchedule=(\S+)", scheduled.text)[1].split(","))) == list(map(Fraction, rates))
    decay = replace(spec, base_weight_decay=0.02)
    _, (decayed,) = emit(groups=decay)
    for line in decayed.text.splitlines():
        if " adDecay=" in line:
            f = dict(pair.split("=", 1) for pair in line.split()[2:])
            name = f["pname"]
            wd = rules[name].weight_decay.value(ratios, decay.base_weight_decay)
            assert Fraction(f["adDecay"]) == Fraction(wd) * Fraction(by_name[name]["adGauge"].split(":")[0])
    _, (both,) = emit(groups=decay, schedule=rates)
    _, (stream,) = emit(groups=decay, schedule=rates, batch="Order::1:2")
    assert " adBatch=Order%3A%3A1%3A2 " in stream.text and ":-:- " in stream.text
    for other in (scheduled, decayed, both, stream):
        assert core.ask("adam-compile\n" + other.text) == "closed"
    _, (changing,) = emit(batch="shuffled")
    for original in (both, stream):
        bank = re.search(r" adPowers=\S+", original.text)[0]
        for invalid in (" adPowers=-:0:0", " adPowers=0:-:0", " adPowers=0:0:-", bank + bank):
            with pytest.raises(core.CoreError, match="adPowers"):
                core.ask("adam-compile\n" + original.text.replace(bank, invalid, 1))
    bad_decay = re.sub(r" adDecay=\S+", " adDecay=0", both.text)
    short = re.sub(r" adSchedule=\S+", " adSchedule=1/2,1", both.text)
    wrong_size = stream.text.replace("Order%3A%3A1%3A2", "Order%3A%3A1%3A3")
    mixed = e.text.replace("adBatch=-", "adBatch=Order%3A%3A1%3A2")
    for text, reason in [(bad_decay, "decay"), (short, "schedule"), (changing.text, "unsupported changing batch"),
                         (wrong_size, "token count"), (mixed, "ambiguous changing batch")]:
        with pytest.raises(core.CoreError, match=reason):
            core.ask("adam-compile\n" + text)
    with mock.patch.object(core, "_LIB", None):
        with pytest.raises(core.CoreError, match="trainer.*unavailable"):
            emit()


def _trainer_rms(width, eps=None):
    from torch import nn

    model = nn.Sequential(nn.Embedding(11, width), nn.Linear(width, width, bias=False),
                          nn.RMSNorm(width, eps=eps), nn.Linear(width, 11, bias=False))
    nn.init.constant_(model[2].weight, 2.)
    return model


@needs_core
def test_trainer_wire_keeps_runtime_rms_floor_symbolic():
    """Dtype defaults stay symbolic, even on a scheduled, decayed bf16 run. Literal floors stay exact."""
    build = _trainer_rms
    trainer = _trainer(build)
    mixed = build(16)
    mixed[2].double()
    bf16 = _trainer(lambda w: build(w).bfloat16())
    scheduled = replace(bf16, groups=replace(bf16.groups, base_weight_decay=0.02),
                        schedule=(0.5, 0., 1., 1., 0.75, 0.5, 0.25))
    for case in (trainer, replace(trainer, model=build(16).double()), replace(trainer, model=mixed),
                 _trainer(lambda w: build(w).half()), scheduled):
        _, (e,) = _emit_trainer(case)
        assert re.findall(r" adFloor=(\S+)", e.text) == ["runtime"]
        assert core.ask("adam-compile\n" + e.text) == "closed"
    certificate.check([e])
    policy = re.search(r" adFloorPolicy=(\S+)", e.text)[1]
    for edited in (e.text.replace(" adFloorPolicy=" + policy, ""),
                   e.text.replace(policy, policy.rsplit(";", 1)[0]),
                   e.text.replace(policy, policy.replace("bfloat16", "unknown")),
                   e.text.replace(policy, policy.replace("runtime", "1/128")),
                   e.text.replace(policy, policy + " adFloorPolicy=" + policy)):
        with pytest.raises(core.CoreError, match="adFloorPolicy"):
            core.ask("adam-compile\n" + edited)
    for floor in ("0", "-1", "unbound", "width:1"):
        with pytest.raises(core.CoreError, match="adFloor"):
            core.ask("adam-compile\n" + e.text.replace("adFloor=runtime", f"adFloor={floor}"))
    with pytest.raises(core.CoreError, match="duplicate adFloor"):
        core.ask("adam-compile\n" + e.text.replace("adFloor=runtime", "adFloor=1 adFloor=runtime"))
    with pytest.raises(core.CoreError, match="missing adFloor"):
        core.ask("adam-compile\n" + re.sub(r" adFloor=\S+", "", e.text))
    with pytest.raises(core.CoreError, match="digest"):
        certificate.check([replace(e, text=re.sub(r" adFloor=\S+", " adFloor=1", e.text))])

    _, (varying,) = _emit_trainer(_trainer(lambda w: build(w, 1 / w)))
    assert " adUnscaled=width:-1" in varying.text
    with pytest.raises(core.CoreError, match="adUnscaled.*width-dependent"):
        core.ask("adam-compile\n" + varying.text)

    # A valued literal cannot be reinterpreted as a runtime parameter or changed independently.
    literal = _trainer(lambda w: build(w, 0.003))
    d, (other,) = _emit_trainer(literal)
    _check_trainer_groups(literal, d, other)
    assert f" adFloor={Fraction(literal.model[2].eps)}" in other.text
    assert core.ask("adam-compile\n" + other.text) == "closed"
    for floor in ("runtime", "1"):
        with pytest.raises(core.CoreError, match="unsupported term"):
            core.ask("adam-compile\n" + re.sub(r" adFloor=\S+", f" adFloor={floor}", other.text))


@needs_core
def test_trainer_binds_probe_dtypes_and_lookup_pullback():
    """Equal shapes and forward options do not establish the floor policy or the weight gradient."""
    import torch
    from torch import nn
    from tensor_engine import trace
    from tensor_engine.setup_plan import Groups

    ids = torch.tensor([[0, 1, 1], [0, 1, 1]])
    targets = [[1, 1, 3], [1, 1, 0]]
    groups = Groups(0.007, (0.82, 0.965), {"width": 32}, 2e-6, ADAM, 0.02, stock=True)

    def wire(vary=False, **lookup):
        def build(width):
            model = nn.Sequential(nn.Embedding(11, width, **lookup), nn.Linear(width, width, bias=False),
                                  nn.RMSNorm(width, eps=None if vary else 0.003), nn.Linear(width, 11, bias=False))
            nn.init.constant_(model[2].weight, 2.)
            return model if vary and width != 16 else model.double()

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(249)
            traced = trace(build, lambda _: (ids,), (16, 32), {"input_1": "BT"}, objective=CROSS_ENTROPY)
            trainer = certificate.Trainer(traced, build(16), groups, training=None, confirmed=frozenset(),
                                          steps=3, seq=3, batch=(ids.flatten().tolist(), sum(targets, [])),
                                          schedule=(0.5, 0., 1.), clip=None, hold_betas=False)
            _, (e,) = _emit_trainer(trainer)
        certificate.check([e])
        return e

    varying = wire(vary=True)
    policy = re.search(r" adFloorPolicy=(\S+)", varying.text)[1]
    assert policy.split(";") == ["3", "16:runtime:float64:float64:float64:cpu",
                                 "32:runtime:float32:float32:float32:cpu", "64:runtime:float32:float32:float32:cpu"]
    with pytest.raises(core.CoreError, match="adFloorPolicy.*dtype"):
        core.ask("adam-compile\n" + varying.text)
    with pytest.raises(core.CoreError, match="digest"):
        certificate.check([replace(varying, text=varying.text.replace(policy, policy.replace("float64", "float32")))])

    plain = wire()
    assert "adLookup=scatter:-:0:0" in plain.text.split()
    assert core.ask("adam-compile\n" + plain.text) == "closed"
    for opts, mode in [({"scale_grad_by_freq": True}, "-:1:0"), ({"padding_idx": 0}, "0:0:0"),
                       ({"sparse": True}, "-:0:1")]:
        changed = wire(**opts)
        assert f"adLookup=scatter:{mode}" in changed.text.split()
        assert changed.bound_digest != plain.bound_digest
        with pytest.raises(core.CoreError, match="adLookup.*scatter-add"):
            core.ask("adam-compile\n" + changed.text)
        with pytest.raises(core.CoreError, match="digest"):
            certificate.check([replace(changed, text=changed.text.replace(f"scatter:{mode}", "scatter:-:0:0"))])


@needs_core
def test_order_binds_the_embedding_scatter_on_repeated_tokens(tmp_path):
    """Same ordered windows, but only the plain pullback adds every cotangent."""
    import json
    import numpy as np
    import torch
    from torch import nn
    from experiments.release import data, train
    from tensor_engine import trace
    from tensor_engine.setup_plan import Groups

    shard = [0, 1, 1, 0, 1, 1, 3, 1, 2, 4, 0, 0, 5, 4, 1, 6, 6, 0, 7]
    np.asarray(shard, dtype="<u2").tofile(tmp_path / "train.bin")
    (tmp_path / "manifest.json").write_text(json.dumps({
        "dtype": "uint16", "splits": {"train": [{"file": "train.bin"}]}}), encoding="utf-8")
    shards = data.Shards(tmp_path, "train")
    order = data.Order(shards.windows(3), 91)
    batches = [order.global_batch(t, 2) for t in range(3)]
    assert [b.tolist() for b in batches] == [[1, 0], [5, 4], [3, 2]]
    ids, targets = train._batch(shards, order, batches[0], 3, "cpu")
    assert ids.tolist() == [[0, 1, 1], [0, 1, 1]] and targets.tolist() == [[1, 1, 3], [1, 1, 0]]

    def run(**options):
        def build(w):
            return nn.Sequential(nn.Embedding(11, w, **options), nn.Linear(w, w, bias=False),
                                 nn.Linear(w, 11, bias=False)).double()

        torch.manual_seed(249)
        traced = trace(build, lambda _: (ids,), (16, 32), {"input_1": "BT"}, objective=CROSS_ENTROPY)
        model = build(16)
        spec = Groups(0.007, (0.82, 0.965), {"width": 32}, 2e-6, ADAM, 0.02, stock=True)
        trainer = certificate.Trainer(traced, model, spec, training=None, confirmed=frozenset(), steps=3,
                                      seq=3, batch="Order::91:2", schedule=(0.5, 0., 1.), clip=None, hold_betas=False)
        d, (e,) = _emit_trainer(trainer)
        certificate.check([e])
        assert ":-:- adBatch=Order%3A%3A91%3A2 " in e.text
        rules = parameterize(d, ADAM)
        traced.apply_multipliers(model, rules, traced.bases, d.factors)
        torch.manual_seed(78)
        traced.init_(model, rules, traced.bases)
        groups = traced.param_groups(model, rules, traced.bases, spec.base_lr, spec.base_eps, optimizer=ADAM,
                                     base_betas=spec.base_betas, base_weight_decay=spec.base_weight_decay,
                                     reference=spec.reference, stock=True)
        for group in groups:
            group["lr"] *= trainer.schedule[0]
        optim = torch.optim.AdamW(groups)
        emb = model[0](ids)
        emb.retain_grad()
        nn.functional.cross_entropy(model[2](model[1](emb)).flatten(0, 1), targets.flatten()).backward()
        cot = torch.stack([emb.grad[ids == k].sum(dim=0) for k in (0, 1)])
        weight = model[0].weight
        grad = weight.grad[:2]
        optim.step()
        avg = optim.state[weight]["exp_avg"][:2]
        torch.testing.assert_close(avg, grad * (1 - spec.base_betas[0]))
        return e, cot, grad, avg

    with torch.random.fork_rng(devices=[]):
        plain, cot, grad, avg = run()
        freq, freq_cot, freq_grad, freq_avg = run(scale_grad_by_freq=True)
        pad, pad_cot, pad_grad, _ = run(padding_idx=0)
    torch.testing.assert_close(grad, cot)
    torch.testing.assert_close(freq_cot, cot)
    assert cot[1, 0] != 0 and pad_cot[0, 0] != 0
    torch.testing.assert_close(freq_grad[1], cot[1] / 4)
    torch.testing.assert_close(freq_avg[1], avg[1] / 4)
    assert pad_grad[0].count_nonzero() == 0
    assert "adLookup=scatter:-:0:0" in plain.text.split()
    assert core.ask("adam-compile\n" + plain.text) == "closed"
    for other, mode in ((freq, "-:1:0"), (pad, "0:0:0")):
        assert f"adLookup=scatter:{mode}" in other.text.split()
        assert other.bound_digest != plain.bound_digest
        with pytest.raises(core.CoreError, match="adLookup.*scatter-add"):
            core.ask("adam-compile\n" + other.text)
    for field in ("adSetup", "adUnscaled", "adLookup"):
        with pytest.raises(core.CoreError, match=field):
            core.ask("adam-compile\n" + re.sub(f" {field}=\\S+", "", plain.text, count=1))
    with pytest.raises(core.CoreError, match="token count"):
        core.ask("adam-compile\n" + plain.text.replace("Order%3A%3A91%3A2", "Order%3A%3A91%3A3"))


@needs_core
def test_order_checks_rms_policy_on_the_width_probes():
    """Order shares a single floor policy per site, including with lr schedules and decay."""
    def emit(builder):
        t = _trainer(builder)
        _, (e,) = _emit_trainer(replace(t, batch=f"Order:{'e' * 64}:91:2",
                                        groups=replace(t.groups, base_weight_decay=0.02),
                                        schedule=(0.5, 0., 1., 1., 0.75, 0.5, 0.25)))
        certificate.check([e])
        return e.text

    bf16 = emit(lambda w: _trainer_rms(w).bfloat16())
    assert re.findall(r" adFloor=(\S+)", bf16) == ["runtime"]
    assert core.ask("adam-compile\n" + bf16) == "closed"
    with pytest.raises(core.CoreError, match="adFloorPolicy"):
        core.ask("adam-compile\n" + re.sub(r" adFloorPolicy=\S+", "", bf16))
    varying = emit(lambda w: _trainer_rms(w).double() if w == 16 else _trainer_rms(w))
    with pytest.raises(core.CoreError, match="adFloorPolicy.*dtype"):
        core.ask("adam-compile\n" + varying)
    moving = emit(lambda w: _trainer_rms(w, 1 / w))
    with pytest.raises(core.CoreError, match="adUnscaled"):
        core.ask("adam-compile\n" + moving)


@needs_core
def test_trainer_wire_binds_the_executed_score_multiplier():
    """A fixed power doesn't determine the multiplier: use a nondefault SDPA scale."""
    from torch import nn
    from torch.nn import functional as F

    class Attend(nn.Module):
        def __init__(self, eps):
            super().__init__()
            self.eps = eps

        def forward(self, x):
            b, t, _ = x.shape
            z = x.reshape(b, t, -1, 4).transpose(1, 2)
            q = F.rms_norm(z, (4,), eps=self.eps)
            y = F.scaled_dot_product_attention(q, z, z, is_causal=True, scale=0.37)
            return y.transpose(1, 2).reshape(b, t, -1)

    def build(width, eps=0.125):
        return nn.Sequential(nn.Embedding(11, width), Attend(eps), nn.Linear(width, 11, bias=False))

    trainer = _trainer(build)
    _, (e,) = _emit_trainer(trainer)
    score, = [op for op in trainer.traced.graph.ops if "base_factor" in op.attrs]
    fields, = [dict(p.split("=", 1) for p in line.split()[2:]) for line in e.text.splitlines()
               if line.startswith("op ") and " adFactor=" in line]
    assert certificate.untoken(fields["out"]) == score.output.name
    assert Fraction(fields["adFactor"]) == Fraction(score.attrs["base_factor"]) == Fraction(0.37)
    certificate.check([e])
    with pytest.raises(core.CoreError, match="digest"):
        certificate.check([replace(e, text=e.text.replace(f' adFactor={fields["adFactor"]}', ' adFactor=1'))])

    # Compiler probes, not attempts to pass the old digest with a changed graph.
    def compile_bound(text):
        return core.ask("adam-compile\n" + text)

    assert " adFloor=1/8" in e.text and compile_bound(e.text) == "closed"
    _, (runtime,) = _emit_trainer(_trainer(lambda w: build(w, None)))
    assert " adFloor=runtime" in runtime.text and compile_bound(runtime.text) == "closed"
    # Changing windows use exactly the same checked head closure and bound factor.
    _, (stream,) = _emit_trainer(replace(trainer, batch="Order::1:2"))
    assert " adBatch=Order%3A%3A1%3A2 " in stream.text and compile_bound(stream.text) == "closed"
    with pytest.raises(core.CoreError, match="adFactor"):
        compile_bound(re.sub(r" adFactor=\S+", "", stream.text))
    # Keep the probe declaration consistent, so only the valued leaf can catch the mismatch.
    for original, old, new in ((e, "1/8", "runtime"), (e, "1/8", "1/4"), (runtime, "runtime", "1/8")):
        edit = original.text.replace(f"adFloor={old}", f"adFloor={new}").replace(f":{old}:", f":{new}:")
        with pytest.raises(core.CoreError, match="no local rule"):
            compile_bound(edit)
    for value in ("", " adFactor=1/0", " adFactor=1 adFactor=1"):
        with pytest.raises(core.CoreError, match="adFactor"):
            compile_bound(re.sub(r" adFactor=\S+", value, e.text))
    with pytest.raises(core.CoreError, match="adFactor"):
        compile_bound(e.text.replace("kind=softmax", "kind=softmax adFactor=2"))
    vt = fields["vt"]
    assert compile_bound(e.text.replace("kind=contract", "kind=alias")) == "closed"
    for old, new in (("mul 2 2 3", "mul 2 3 2"), ("ein 4 0 1 4 2 2 0 1", "ein 4 0 1 4 2 2 1 0"),
                     ("in 0 4 0 1 2 3 in 1 4 0 4 2 3", "in 1 4 0 4 2 3 in 0 4 0 1 2 3")):
        edit = vt.replace(quote(old), quote(new))
        assert edit != vt and compile_bound(e.text.replace(vt, edit)) == "closed"
    with pytest.raises(core.CoreError, match="no local rule.*move"):
        compile_bound(e.text.replace(quote("radix 2 3 4"), quote("radix 2 4 3")))


@needs_core
def test_trainer_links_grouped_rotary_attention_by_its_index_program():
    from torch import nn
    from torch.nn import functional as F

    class Grouped(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.q = nn.Linear(width, width, bias=False)
            self.kv = nn.Linear(width, width // 2, bias=False)

        def forward(self, x):
            b, t, _ = x.shape
            q = rotary(self.q(x).reshape(b, t, -1, 4), position_scale=1.5, base=1000)
            k = self.kv(x).reshape(b, t, -1, 4).transpose(1, 2)
            y = F.scaled_dot_product_attention(q.transpose(1, 2), k, k, is_causal=True, enable_gqa=True)
            return y.transpose(1, 2).reshape(b, t, -1)

    def build(width):
        return nn.Sequential(nn.Embedding(11, width), Grouped(width), nn.Linear(width, 11, bias=False))

    _, (e,) = _emit_trainer(_trainer(build))
    assert " adFactor=1/2" in e.text and core.ask("adam-compile\n" + e.text) == "closed"
    # Change just the exponentiation base to zero in the valued DAG.
    bad = e.text.replace(quote("c 0x3E8 0x1"), quote("c 0x0 0x1"))
    assert bad != e.text
    with pytest.raises(core.CoreError, match="no local rule.*pow"):
        core.ask("adam-compile\n" + bad)


def _gated_trainer(scale=None, *, down=1., query=1.):
    """Residual product downstream of an optional, explicitly scaled attention branch."""
    from torch import nn

    class Model(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.x = nn.Embedding(11, d)
            if scale is not None:
                self.n = nn.RMSNorm(d)
                self.q, self.k, self.h, self.o = (nn.Linear(d, d, bias=False) for _ in range(4))
            self.m = nn.RMSNorm(d)
            self.u, self.v = (nn.Linear(d, 2 * d, bias=False) for _ in range(2))
            self.w, self.t = nn.Linear(2 * d, d, bias=False), nn.RMSNorm(d)
            self.r = nn.Linear(d, 11, bias=False)

        def forward(self, input_1):
            x = self.x(input_1)
            if scale is not None:
                b, t, _ = x.shape
                y = self.n(x)

                def heads(z):
                    return z.reshape(b, t, -1, 4).transpose(1, 2)

                q, k, v = heads(self.q(y) * query), heads(self.k(y)), heads(self.h(y))
                a = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)
                x = x + self.o(a.transpose(1, 2).reshape(b, t, -1))
            m = self.m(x)
            return self.r(self.t(x + self.w(nn.functional.silu(self.u(m)) * self.v(m)) * down))

    return _trainer(Model)


@needs_core
def test_trained_order_does_not_make_a_zero_multiplier_an_attained_power():
    import torch

    for scale in (0.5, 0.):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(127)
            trainer = _gated_trainer(scale)
        for t in (trainer, replace(trainer, batch="Order::3:2")):
            d, (e,) = _emit_trainer(t)
            assert not d.unresolved
            assert re.findall(r" adFactor=(\S+)", e.text) == [str(Fraction(scale))]
            # Both real-valued programs close. Only the nonzero factor admits order credit.
            assert core.ask("adam-compile\n" + e.text) == "closed"
            report, = certificate.check([e])
            for kind in ("grad", "eps"):
                for name in ("q.weight", "k.weight"):
                    key = kind, name
                    assert e.steps[key] == -1
                    if scale:
                        assert report.steps[key] == "certified"
                        assert "mul_backward" in report.step_reads[key][0]
                    else:
                        assert report.step_blockers[key] == ("credit mul_backward", True)


@needs_core
@pytest.mark.parametrize("site, affected", [("w", ("u", "v")), ("q", ("q", "k"))])
def test_trained_order_binds_fused_literal_on_the_actual_use(site, affected):
    """Same gauge and monomial, but zero annihilates both paths. No wire edits for this pair."""
    import torch

    controls = {}
    for value in (0.5, 0., -1.75):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(127)
            trainer = _gated_trainer(down=value) if site == "w" else _gated_trainer(0.5, query=value)
        for indexed, t in enumerate((trainer, replace(trainer, batch="Order::3:2"))):
            d, (e,) = _emit_trainer(t)
            assert not d.unresolved
            op, = [g for g in d.graph.ops if g.param and g.param.name == site + ".weight"]
            assert op.attrs["base_factor"] == value
            line, = [l for l in e.text.splitlines() if l.startswith("op ") and f" pname={site}.weight " in l]
            literal = f" adUse={Fraction(value)} "
            assert line.count(" adUse=") == 1 and literal in line and " adFactor=" not in line
            if indexed in controls:
                old, base = controls[indexed]
                # The literal fills its use and its factor scalar, nothing else.
                assert old.replace(" adUse=1/2 ", literal).replace(
                    " factorBase=1/2 ", f" factorBase={Fraction(value)} ") == line
                assert base.bound_digest != e.bound_digest and base.steps == e.steps
            else:
                controls[indexed] = line, e
            assert core.ask("adam-compile\n" + e.text) == "closed"
            report, = certificate.check([e])
            keys = [(kind, p + ".weight") for kind in ("grad", "eps") for p in affected]
            for k in keys:
                assert e.steps[k] == -1
                if value:
                    assert report.steps[k] == "certified"
                    assert "mul_backward" in report.step_reads[k][0]
                else:
                    assert report.step_blockers[k] == ("credit mul_backward", True)

            # W's own gradient would otherwise pass *without* using a
            # product exception. Its VJP vanishes just as surely as dL/dp.
            if not value and site == "w":
                for kind in ("grad", "eps"):
                    assert report.step_blockers[kind, "w.weight"] == ("step reading", False)
                    assert "adUse" in report.steps[kind, "w.weight"]

            if value == 0.5:
                changed = e.text.replace(line, line.replace(literal, " adUse=1 "))
                with pytest.raises(core.CoreError, match="digest"):
                    certificate.check([replace(e, text=changed)])
                for bad in (" ", " adUse=1/2 adUse=1/2 ", " adUse=1/0 "):
                    wire = certificate.rebound(e, e.text.replace(line, line.replace(literal, bad)).splitlines())
                    with pytest.raises(core.CoreError, match="adUse"):
                        core.ask("adam-compile\n" + wire.text)
                    refused, = certificate.check([wire])
                    assert all(refused.step_blockers[k] == ("credit mul_backward", True) for k in keys)
                    assert "certified" not in refused.steps.values()


@needs_core
def test_fused_use_also_guards_ordinary_step_verdicts_without_a_trainer():
    for value in (0.5, 0.):
        graph = _gated_trainer(down=value).traced.graph
        _, (e,) = certificate.emit(lambda: derive_for(graph, ADAM), ADAM)
        assert " adRun=" not in e.text
        c, = certificate.check([e])
        k = "grad", "w.weight"
        if value:
            assert c.steps[k] == "certified"
        else:
            assert c.step_blockers[k] == ("step reading", False)
            assert "adUse" in c.steps[k]


@needs_core
def test_refused_bank_cannot_supply_an_unbound_training_power():
    from tensor_engine.assumptions import DECAY_EQUILIBRIUM
    from tensor_engine.calculus import Chain

    class Extra(Chain):
        contract_key = "review@1"

        def weight_decay(self, r, lr, radius="update"):
            return r.sigma * -2

    opt = Extra(ADAM.transform, "adam")
    trainer = _gated_trainer()
    trainer = replace(trainer, groups=replace(trainer.groups, optimizer=opt, base_weight_decay=.125),
                      schedule=(.5, 1., 1., .75, .5, .25, .125))

    def derive():
        d = derive_for(trainer.traced.graph, opt)
        solve.decide(d, DECAY_EQUILIBRIUM, Decision.FAILED, "readout retention unbounded")
        return d

    for t in (trainer, replace(trainer, batch="Order::3:2")):
        _, (e,) = certificate.emit(derive, opt, trainer=t)
        key = "wd", "r.weight"
        assert e.steps[key] == 2
        forged = replace(e, text=e.text.replace("coef wd r.weight 2", "coef wd r.weight 1"))
        assert sum(a != b for a, b in zip(e.text, forged.text, strict=True)) == 1
        assert forged.bound_digest == e.bound_digest and forged.steps == e.steps
        for item in (e, forged):
            with pytest.raises(core.CoreError, match="adPowers"):
                core.ask("adam-compile\n" + item.text)
            report, = certificate.check([item])
            assert "weight_decay_equilibrium rests on decay equilibrium" in report.steps[key]
            for kind in ("grad", "eps"):
                assert report.step_blockers[kind, "u.weight"] == ("credit mul_backward", True)
        # Changing the renderer record as well must invalidate the original digest.
        edited = forged.text.replace(" adPowers=-1:0:2 ", " adPowers=-1:0:1 ")
        assert edited != forged.text
        with pytest.raises(core.CoreError, match="digest"):
            certificate.check([replace(forged, text=edited)])
