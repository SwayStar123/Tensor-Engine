"""The rule language (`tensor_engine.rulelang`): the generated Lean rules are fresh, the Lean semantics reads the same
vocabulary, the ported kinds have no hand-written rule left on either side, and the evaluator's algebra is the one the
rules relied on (tropical sums, absent quantities, effects in order). That the Lean semantics computes what the Python
evaluator computes is the differential test's job (`tests/test_rulecheck_differential_*.py`)."""
import re
import types
from fractions import Fraction

import pytest

from tensor_engine.errors import DerivationError
from tensor_engine import Mono, rules
from tensor_engine.assumptions import Assumptions
from tensor_engine.exponents import ONE, Affine, Var as LPVar, mono_max
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.rulelang import (NOTHING, ONE_, Absent, Acting, Case, Cat, Change, DeviatingAlong, Deviation, Do,
                                    Each, EffectiveCount, Emit, Fail, FixedSums, If, Input, Item, Le, Let, MaxOf,
                                    OnCopies, OnTestedInput, Prune, Ref, Regime, Require, RuleSet, Scale, Str, Sub, Sum,
                                    Term, Under, UpdateGains, Var, claim, present, walk)
from tensor_engine.rulelang.lean import TARGET, arms, camel, cond, dispatch, expr, render
from tensor_engine.rulelang.semantics import delta as run_delta
from tensor_engine.rulelang.semantics import forward as run_forward
from tensor_engine.rulelang.semantics import record_branches
from tensor_engine.rulelang.vocabulary import ATTRS, FLAGS, ITEMS, STRS, VARS
from tests import gen_rulecheck_claims as gen

LANG = TARGET.with_name("Lang.lean")
W, L = Mono.of(width=1), Mono.of(depth=1)


def test_generated_rules_are_fresh():
    assert TARGET.read_text(encoding="utf-8") == render(), \
        "formal/TensorEngine/Rules/Gen.lean is stale: run python -m tensor_engine.rulelang --write"


def _constructors(inductive: str) -> set[str]:
    text = LANG.read_text(encoding="utf-8")
    body = re.search(rf"inductive {inductive}\n((?:  \|[^\n]*\n)+)", text).group(1)
    return set(re.findall(r"\|\s*(\w+)", body))


@pytest.mark.parametrize("inductive,names", [("Var", VARS), ("Attr", ATTRS), ("StrVar", STRS), ("Flag", FLAGS),
                                             ("ItemRead", ITEMS)])
def test_the_lean_semantics_reads_the_same_vocabulary(inductive, names):
    assert _constructors(inductive) == {camel(n) for n in names}


def _model_function(name: str) -> str:
    """The hand-written rule ``name`` of the Lean rule model (comments removed)."""
    return re.search(rf"\ndef {name} .*?(?=\n(?:def|theorem|end) )", gen.model_source(), flags=re.DOTALL).group(0)


LEAN_RULES = {"forward": "forwardPrim", "delta": "delta", "backward": "backward",
              "param_activation": "paramActivation"}


# every kind's primitive runs a generated rule, per direction (param_activation: the kinds with a parameter)
_PARAMS = {"bias", "depth_read", "gain", "grouped", "lerp", "linear", "norm", "pool", "residual", "score_bias",
           "shortconv", "sink_softmax"}
PORTED = {d: _PARAMS if d == "param_activation" else set(PRIMITIVES) for d in LEAN_RULES}


@pytest.mark.parametrize("direction", sorted(LEAN_RULES))
def test_a_ported_kind_has_no_hand_written_rule_left(direction):
    """A kind whose primitive runs its rule set for a direction has neither a Python method nor a Lean branch of its own
    for it: the generated rule is the only one."""
    from tensor_engine.primitives import Primitive
    # the kinds the hand-written rule names (an `nth` / `need` message and a claim input's name are not kinds)
    body = re.sub(r'\b(?:nth|need)\b[^"\n]*"[^"]*"|\("[^"]*",', "", _model_function(LEAN_RULES[direction]))
    assert set(dispatch()[direction]) == PORTED[direction]
    for kind in PORTED[direction]:
        assert getattr(type(PRIMITIVES[kind]), direction) is getattr(Primitive, direction), kind
        assert f'"{kind}"' not in body, f"Rules/Model.lean still has a hand-written {direction} rule for {kind}"



def test_docs_state_the_single_source_count():
    root = TARGET.parents[3]
    ported = len(set().union(*(set(kinds) for kinds in dispatch().values())))
    count = rf"{ported} of (?:the )?{len(PRIMITIVES)}"
    for path in (root / "README.md", root / "docs/formalization.md"):
        assert re.search(count, path.read_text(encoding="utf-8")), f"stale single-source count in {path}"

# ----- the evaluator --------------------------------------------------------------------------------------------------

class _Op:
    kind, attrs, param, inputs = "test", {}, None, ()

    class output:
        name = "y"


class _Ctx:
    def __init__(self, channel=rules.Channel.SHARED):
        self.channel, self.calls = channel, []

    def require_le(self, expr, bound, why):
        self.calls.append(("require", expr, why))

    def regime(self, input_index, what, saturates, gain):
        self.calls.append(("regime", input_index, what, saturates, gain))

    def emit(self, channel, term):
        self.calls.append(("emit", channel, term))

    def factor(self, op):
        return Mono()

    def saturate(self, op, left, right):
        return left.min(right)


def _forward(e, xs=(), ctx=None):
    return run_forward(RuleSet("t", e, NOTHING, ()), _Op(), list(xs), None, ctx or _Ctx())


def test_under_declares_its_assumptions_and_lean_reads_its_expression():
    """`Under` declares its stated assumptions when evaluated (`claims.core.read_under`); the Lean model, which states
    none, reads its expression alone."""
    from tensor_engine.assumptions import BACKWARD_ALIGNMENT
    from tensor_engine.claims.core import regimes_read
    with regimes_read(1) as log:
        assert _forward(Under((BACKWARD_ALIGNMENT,), Input(0)), [W]) == [W]
    assert log == [(0, BACKWARD_ALIGNMENT)]
    assert expr(Under((BACKWARD_ALIGNMENT,), Input(0))) == expr(Input(0))


def test_the_count_an_under_sums_over_is_python_only():
    """Lean never reads ``over``: the Lean-facing walk (arms, claims, named parts) skips it, the Python one sees it, and
    its branches are not recorded as the model's."""
    from tensor_engine.assumptions import BACKWARD_ALIGNMENT
    from tensor_engine.rulelang import Flag
    count, e = If(Flag("has_param"), ONE_, ONE_), Input(0)
    rs = RuleSet("t", Under((BACKWARD_ALIGNMENT,), e, count), NOTHING, ())
    assert [n for n in walk(rs.forward)] == [rs.forward, e, count, count.cond, count.then, count.orelse]
    assert list(walk(rs.forward, lean=True)) == [rs.forward, e]
    assert not arms(rs)
    with record_branches() as taken:
        assert _forward(rs.forward, [W]) == [W]
    assert not taken


def test_an_unders_condition_gates_only_the_statement_and_a_python_only_field_holds_no_effect():
    """``where`` states the assumptions only where it holds; Lean, which erases it, reads the same expression, and no
    branch of it is recorded. A field Lean erases (`python_only`) holding an effect or a claim could act in Python
    alone: refused."""
    from tensor_engine.assumptions import BACKWARD_ALIGNMENT
    from tensor_engine.claims.core import regimes_read
    from tensor_engine.rulelang import Flag, Not
    for where, stated in ((Flag("has_param"), []), (Not(Flag("has_param")), [(0, BACKWARD_ALIGNMENT)])):
        rs = RuleSet("t", Under((BACKWARD_ALIGNMENT,), Input(0), where=where), NOTHING, ())
        with regimes_read(1) as log, record_branches() as taken:
            assert _forward(rs.forward, [W]) == [W]
        assert log == stated and not taken and not arms(rs)
        assert expr(rs.forward) == expr(Input(0)) and list(walk(rs.forward, lean=True)) == [rs.forward, rs.forward.e]
    emits, reads = Do(Emit("shared", ONE_), ONE_), claim("ADD_FORWARD", a=ONE_, b=ONE_)
    for build in (lambda: Under((BACKWARD_ALIGNMENT,), Input(0), where=Absent(emits)),
                  lambda: Under((BACKWARD_ALIGNMENT,), Input(0), where=Le(reads, ONE_)),
                  lambda: Under((BACKWARD_ALIGNMENT,), Input(0), where=Le(Under((BACKWARD_ALIGNMENT,), ONE_), ONE_)),
                  lambda: Under((BACKWARD_ALIGNMENT,), Input(0), over=emits),
                  lambda: OnTestedInput(Input(0), fan_in=ONE_, positions=emits),
                  lambda: OnTestedInput(Input(0), fan_in=ONE_, routed=Absent(emits))):
        with pytest.raises(TypeError, match="reads .*(Emit|Claim|Under).*: Lean erases it"):
            build()


def test_a_python_only_field_logs_nothing_and_its_own_failure_is_a_rule_bug():
    """A field Lean erases decides what Python states and nothing else. A claim a `Var` there reads (a lookup row's
    share, `LINEAR_LOOKUP_ROWS`) is logged in no open block and not counted as computed; the Lean-facing walk skips a
    tested use's ``routed`` and a failure's arguments; and a quantity missing there alone is a rule bug, where one the
    reading misses too stays the reading's failure."""
    from tensor_engine import Graph
    from tensor_engine.assumptions import BACKWARD_ALIGNMENT
    from tensor_engine.claims.core import claim_reads, claims_computed, claims_used
    from tensor_engine.rulelang import Attr, Flag, Need
    g = Graph()
    lookup = g.linear(g.input("tokens", g.dim("vocab")), g.dim("d", width=1), "embed").producer
    ctx = _Ctx()
    ctx.assumptions = Assumptions()

    def run(e):
        return run_forward(RuleSet("t", e, NOTHING, ()), lookup, [W], None, ctx)
    with claims_used() as used, claim_reads() as read, claims_computed() as computed:
        assert run(Under((BACKWARD_ALIGNMENT,), Input(0), over=Var("read_share"))) == [W]
    assert used == [] and read == [] and computed == set()
    routed = RuleSet("t", OnTestedInput(Input(0), Flag("has_param"), fan_in=ONE_), NOTHING, ())
    assert list(walk(routed.forward, lean=True)) == [routed.forward, routed.forward.e]
    fails = Fail("no {size}", size=ONE_)
    assert list(walk(fails, lean=True)) == [fails] and list(walk(fails)) == [fails, ONE_]
    missing = Need(Attr("support"), "support")
    for build in (lambda e: Under((BACKWARD_ALIGNMENT,), e, over=missing),
                  lambda e: Under((BACKWARD_ALIGNMENT,), e, where=Absent(missing)),
                  lambda e: OnTestedInput(e, Absent(missing), fan_in=ONE_),
                  lambda e: OnTestedInput(e, fan_in=missing)):
        with pytest.raises(RuntimeError, match="that Lean erases fails where its reading does not: KeyError"):
            run(build(Input(0)))
        with pytest.raises(KeyError, match="support"):
            run(build(missing))


class _TwoInputs(_Op):
    inputs = ("a", "b")


@pytest.mark.parametrize("entry", [0, 1])
def test_a_backward_entry_declares_its_regime_for_its_own_input(entry):
    """A rule set's backward entry i is evaluated as the gradient of input i (`claims.core.gradient_of`): a regime
    read in one entry belongs to that input alone; without the tag the multi-input read fails closed."""
    from tensor_engine.assumptions import BACKWARD_ALIGNMENT
    from tensor_engine.claims.core import regimes_read
    from tensor_engine.rulelang.semantics import backward as run_backward
    entries = [Var("grad"), Var("grad")]
    entries[entry] = Under((BACKWARD_ALIGNMENT,), Var("grad"))
    with regimes_read(2) as log:
        assert run_backward(RuleSet("t", NOTHING, NOTHING, tuple(entries)), _TwoInputs(), [W, L], W, None, None,
                            Assumptions()) == [W, W]
    assert log == [(entry, BACKWARD_ALIGNMENT)]


@pytest.mark.parametrize("how", ["sign", "flat", "aligned"])
def test_update_gains_state_the_tested_use_only_under_tested_use(how):
    """`UpdateGains` itself reads no assumption, in any direction; `OnTestedInput` reads the tested-use conditions of
    its structure over a growing fan-in only: a sign update's noncancellation and P_eff, an aligned update's alignment
    with its input, nothing for a flat one."""
    from tensor_engine.assumptions import TESTED_USE_NONCANCELLATION, UPDATE_INPUT_ALIGNMENT, declared_positions
    from tensor_engine.claims.core import regimes_read
    from tensor_engine.rulelang import Attr, Need
    expected = {"sign": [TESTED_USE_NONCANCELLATION, declared_positions(ONE)], "flat": [],
                "aligned": [UPDATE_INPUT_ALIGNMENT]}[how]
    gains = UpdateGains(Input(0), Input(0), how, ONE_, NOTHING)
    with regimes_read(1) as log:
        _forward(gains, [W])
        run_delta(RuleSet("t", NOTHING, gains, ()), _Op(), [W], [], None, _Ctx())
    assert log == []
    with regimes_read(1) as log:
        assert _forward(OnTestedInput(gains), [W]) == _forward(gains, [W])
    assert [r for _, r in log] == expected
    unread = Need(Attr("support"), "support")       # ``positions`` belongs to an explicit ``fan_in``: not evaluated
    assert _forward(OnTestedInput(gains, positions=unread), [W]) == _forward(gains, [W])
    with regimes_read(1) as log:
        _forward(OnTestedInput(gains), [ONE])
    assert log == []
    assert expr(OnTestedInput(gains)) == expr(gains)         # Lean's model states no assumptions
    with pytest.raises(TypeError, match="not an UpdateGains"):
        OnTestedInput(Input(0))


def test_activation_gains_state_the_alignment_over_a_growing_count_only():
    """`activation_gains` reads `Assumptions.activation_alignment` and, in a change rule read under a log
    (`regimes_read(None)`), states `ACTIVATION_ALIGNMENT` where its count grows; Lean reads the bare sum."""
    from tensor_engine.assumptions import ACTIVATION_ALIGNMENT, Coherence
    from tensor_engine.claims.core import regimes_read
    from tensor_engine.rulelang import SumGains, activation_gains
    gains = activation_gains(Input(0))
    for how in Coherence:
        ctx = _Ctx()
        ctx.assumptions = Assumptions(activation_alignment=how)
        for x, expected in ((W, [ACTIVATION_ALIGNMENT]), (ONE, [])):
            with regimes_read(None) as log:
                found = run_delta(RuleSet("t", NOTHING, gains, ()), _Op(), [x], [], None, ctx)
            assert found == rules.sum_gains(x, how)
            assert log == [(None, r) for r in expected]
    assert expr(gains) == expr(SumGains(Input(0), Str("activation_alignment")))


def test_a_reading_is_stated_only_where_its_terms_are_used():
    """A sum or difference with an absent part logs none of its parts' regimes; a bound value's regimes are logged
    where a `Ref` uses it, and dropped with the absent sum that does (`semantics._used`, `_eval_Let`)."""
    from tensor_engine.assumptions import BACKWARD_ALIGNMENT
    from tensor_engine.claims.core import regimes_read
    read = Under((BACKWARD_ALIGNMENT,), Input(0))

    def logged(e, dxs):
        with regimes_read(None) as log:
            terms = run_delta(RuleSet("t", NOTHING, e, ()), _Op(), [W], dxs, None, _Ctx())
        return terms, [r for _, r in log]
    assert logged(Sum(Change(0), read), [None]) == ([], [])
    assert logged(Sum(Change(0), read), [L]) == ([L + W], [BACKWARD_ALIGNMENT])
    assert logged(Sub(Change(0), read), [None]) == ([], [])
    assert logged(Let("r", read, Change(0)), [L]) == ([L], [])                     # bound, never used
    assert logged(Let("r", read, Sum(Change(0), Ref("r"))), [None]) == ([], [])    # used by an absent sum
    assert logged(Let("r", read, Sum(Change(0), Ref("r"))), [L]) == ([L + W], [BACKWARD_ALIGNMENT])


@pytest.mark.parametrize("effect", ["emit", "require"])
def test_an_effect_that_runs_states_its_premise_whatever_the_terms_around_it(effect):
    """An emitted term or a requirement runs inside an absent sum or an unused bound value; the regimes its reading
    read are logged (`semantics._effect`), the returned terms' held ones still dropped."""
    from tensor_engine.assumptions import BACKWARD_ALIGNMENT
    from tensor_engine.claims.core import regimes_read
    read = Under((BACKWARD_ALIGNMENT,), Input(0))
    run = Emit("local", read) if effect == "emit" else Require(read, "{name}: bounded")
    for e in (Sum(Change(0), Do(run, Input(0))), Let("r", Do(run, Input(0)), Change(0))):
        ctx = _Ctx()
        with regimes_read(None) as log:
            terms = run_delta(RuleSet("t", NOTHING, e, ()), _Op(), [W], [None], None, ctx)
        assert terms == [] and [r for _, r in log] == [BACKWARD_ALIGNMENT]
        assert [call[0] for call in ctx.calls] == ["emit" if effect == "emit" else "require"]


def test_sum_adds_every_combination_first_operand_outermost():
    assert _forward(Sum(Cat(Input(0), Input(1)), Cat(ONE_, Input(0))), [W, L]) == [W, W * 2, L, W + L]


def test_an_absent_quantity_is_the_empty_list():
    """A sum with an absent part is absent, a concatenation drops it (`semantics._eval_Sum`, `_eval_Cat`)."""
    def delta(e, dxs):
        return run_delta(RuleSet("t", NOTHING, e, ()), _Op(), [W], dxs, None, _Ctx())
    assert delta(Cat(Sum(Change(0), Input(0)), Input(0)), [None]) == [W]
    assert delta(Cat(Sum(Change(0), Input(0)), Input(0)), [L]) == [L + W, W]


def test_spatial_transform_forward_includes_an_inserted_constant():
    from tensor_engine.primitives.spatial_transform import SpatialTransform
    op = _Op()
    op.attrs = {"transform": ("pad", (0, 1), 0.25)}
    assert run_forward(SpatialTransform.rule_set, op, [W], None, _Ctx()) == [W, Mono()]


def test_effective_count_coef_and_prune_are_the_rules_helpers():
    assert _forward(EffectiveCount(Input(0), "independent"), [W]) == [rules._effective_count(W, "independent")]
    assert _forward(EffectiveCount(Input(0), "1/2"), [W]) == [rules._effective_count(W, "1/2")] == [W / 2]
    assert _forward(Scale("EQUICORRELATED_SUM", "effective", Input(0), 0), [W]) == [W * Fraction(-1, 2)]
    with pytest.raises(ValueError, match="negative scale"):
        _forward(Scale("EQUICORRELATED_SUM", "effective", Cat(Input(0), Input(1)), 0), [W, L])
    assert _forward(Prune(Cat(Input(0), ONE_, Input(1))), [W, L]) == [W, L]
    assert _forward(Prune(Cat(Input(0), Input(0))), [W]) == [W]


def test_present_drops_the_terms_reading_an_absent_argument_and_claim_does_not():
    def delta(e, dxs):
        return run_delta(RuleSet("t", NOTHING, e, ()), _Op(), [W], dxs, None, _Ctx())
    assert delta(present("ADD_BOUND", a=Change(0), b=Input(0)), [None]) == [W]
    assert delta(present("ADD_BOUND", a=Change(0), b=Input(0)), [L]) == [L, W]
    with pytest.raises(KeyError):
        delta(claim("ADD_BOUND", a=Change(0), b=Input(0)), [None])


def test_a_claims_multi_term_argument_is_iterated_outside_its_terms():
    # ADD_BOUND = [a, b]: for each a-term, both claim terms
    assert _forward(claim("ADD_BOUND", a=Cat(Input(0), Input(1)), b=ONE_), [W, L]) == [W, Mono(), L, Mono()]


def _op_with_inputs(*sizes):
    op = _Op()
    op.inputs = tuple(type("Input", (), {"size": size})() for size in sizes)
    return op


def test_each_reads_every_input_from_first_on_in_order():
    op = _op_with_inputs(W, L, W * 2)
    rs = RuleSet("t", Each(Cat(Item("input"), Item("size"))), Each(Item("change"), first=1), ())
    assert run_forward(rs, op, [W, L, W * 2], None, _Ctx()) == [W, W, L, L, W * 2, W * 2]
    assert run_delta(rs, op, [W, L, W * 2], [W, None, L], None, _Ctx()) == [L]       # input 1 has no change
    assert run_forward(RuleSet("t", Each(Item("input"), first=3), NOTHING, ()), op, [W, L, W * 2], None, _Ctx()) == []


def _named_op(slots, *sizes):
    op = _op_with_inputs(*sizes)
    op.attrs = {"slots": slots}
    return op


def test_an_item_by_slot_reads_the_input_the_op_names_so_and_is_absent_without_one():
    op = _named_op(("a", "b"), W, L)
    rs = RuleSet("t", Cat(Item("input", "b"), Item("size", "a"), Item("input", "c")), Item("change", "b"), ())
    assert run_forward(rs, op, [W * 2, L * 2], None, _Ctx()) == [L * 2, W]
    assert run_delta(rs, op, [W, L], [W, None], None, _Ctx()) == []
    assert run_forward(rs, _op_with_inputs(W), [W], None, _Ctx()) == []         # an op without slots
    assert expr(Item("change", "b")) == '(.item .change (some "b"))'
    assert expr(Item("feature_size")) == "(.item .featureSize none)"


def test_each_names_its_slot_and_a_backward_cases_on_it():
    from tensor_engine.rulelang.semantics import backward as run_backward
    op = _named_op(("a", "b"), W, L)
    rs = RuleSet("t", NOTHING, NOTHING, Each(Case(Str("slot"), ((("a",), Input(1)), (("b",), Input(0))))))
    assert run_backward(rs, op, [W, L], L, None, None, Assumptions()) == [L, W]
    with pytest.raises(DerivationError, match="no rule for 'c'"):
        run_backward(rs, _named_op(("c",), W), [W], L, None, None, Assumptions())


def test_a_regime_reads_an_input_by_slot():
    from tensor_engine.errors import DerivationError
    from tensor_engine.rulelang.semantics import regime_reads
    rs = RuleSet("t", Do(Regime("b", "gate"), Fail("a value the declared reads do not compute")), NOTHING, ())
    op, ctx = _named_op(("a", "b"), W, L), _Ctx()
    with pytest.raises(DerivationError, match="a value the declared"):
        run_forward(rs, op, [W, L], None, ctx)
    assert ctx.calls == [("regime", 1, "gate", True, ONE), ("require", L, "gate of test y must be O(1)")]
    assert [(r.input_index, r.what) for r in regime_reads(rs, op)] == [(1, "gate")]
    with pytest.raises(DerivationError, match="no"):
        run_forward(rs, _named_op(("a",), W), [W], None, _Ctx())


def test_each_as_a_backward_is_one_gradient_per_input_and_reads_nothing_outside_its_inputs():
    from tensor_engine.rulelang import G
    from tensor_engine.rulelang.semantics import backward as run_backward
    rs = RuleSet("t", NOTHING, NOTHING, Each(MaxOf(Cat(G, Sum(G, Item("input"))))))
    assert run_backward(rs, _op_with_inputs(W, L), [W, L * 2], L, None, None, Assumptions()) == [
        mono_max([L, L + W]), mono_max([L, L + L * 2])]
    assert expr(Each(Item("size"), first=1)) == "(.each 1 (.item .size none))"
    with pytest.raises(ValueError, match="not from 1"):
        RuleSet("t", NOTHING, NOTHING, Each(Item("input"), first=1))
    with pytest.raises(ValueError, match="outside an Each"):
        _forward(Item("input"), [W])


def test_the_dominant_input_size_is_one_of_the_inputs_sizes():
    dominant = RuleSet("t", Var("dominant_input_size"), NOTHING, ())
    assert run_forward(dominant, _op_with_inputs(W, W / 2, Mono()), [], None, _Ctx()) == [W]
    with pytest.raises(DerivationError, match="no part dominates the size"):
        run_forward(dominant, _op_with_inputs(W, L), [], None, _Ctx())


def test_effects_run_in_evaluation_order_and_have_no_terms():
    ctx = _Ctx()
    out = _forward(Do(Cat(Require(Input(0), "{kind} {name}"), Emit("local", Input(1))), Input(1)), [W, L], ctx)
    assert out == [L]
    assert ctx.calls == [("require", W, "test y"), ("emit", rules.Channel.LOCAL, L)]


def test_a_requirement_without_terms_reads_no_bound():
    assert _forward(Require(NOTHING, "w", bound=NOTHING)) == []


def test_a_requirement_compares_with_its_bound_in_python_and_lean():
    ctx = _Ctx()
    ctx.require_le = lambda expr, bound, why: ctx.calls.append(("require", expr, bound, why))
    assert _forward(Require(Input(0), "{name}", bound=Input(1)), [W, L], ctx) == []
    assert ctx.calls == [("require", W, L, "y")]
    assert expr(Require(Input(0), "w", bound=Input(1))) == "(.require (.input 0) (.input 1))"
    assert expr(Require(Input(0), "w")) == "(.require (.input 0) .unit)"


def test_the_lean_channels_are_the_ones_the_protocol_documents():
    """Every change channel (`rules.Channel`) is documented in the protocol, and the hand-written model names no other."""
    protocol = TARGET.with_name("Protocol.lean").read_text(encoding="utf-8")
    documented = set(re.findall(r"`([a-z_]+)`", re.search(r"Context keys: channel \(([^)]*)\)", protocol).group(1)))
    assert documented == {c.value for c in rules.Channel}
    sources = "".join(p.read_text(encoding="utf-8") for p in TARGET.parent.glob("*.lean") if p != TARGET)
    assert set(re.findall(r'channel\s*(?::=|==)\s*"([a-z_]+)"', sources)) <= documented


def test_the_claims_a_rule_set_reads_are_the_ones_its_generated_rule_names():
    from tensor_engine.rulelang.lean import rule_sets
    for rs in rule_sets():
        text = " ".join(expr(e) for _, roots in rs.roots() for e in roots)
        assert set(rs.claims()) == set(re.findall(r"Claims\.(\w+)", text)), rs.name


ACTED = Cat(Input(0), Change(0), Change(1))         # own, init and grown parts


@pytest.mark.parametrize("channel,decorrelates,kept,emitted", [
    (rules.Channel.SHARED, True, [W, L, W * 2], []),
    (rules.Channel.PROP, True, [W, L], [(rules.Channel.PROP_GROWN, W * 2)]),
    (rules.Channel.PROP, False, [W, L], [(rules.Channel.PROP_GROWN, W * 2)]),
    (rules.Channel.PROP_GROWN, True, [W, W * 2], [(rules.Channel.PROP, L)]),
    (rules.Channel.PROP_GROWN, False, [W, L, W * 2], []),       # a constant init map keeps the incoming channel
])
def test_acting_routes_a_maps_init_and_grown_parts_and_keeps_the_rest_in_order(channel, decorrelates, kept, emitted):
    ctx = _Ctx(channel)
    e = Acting(ACTED, init=(1,), grown=(2,), decorrelates=decorrelates)
    assert run_delta(RuleSet("t", NOTHING, e, ()), _Op(), [W], [L, W * 2], None, ctx) == kept
    assert ctx.calls == [("emit", c, t) for c, t in emitted]
    assert expr(e) == ("(.acting (.cons (.input 0) (.cons (.change 0) (.cons (.change 1) .nil))) [1] [2] "
                       f"{str(decorrelates).lower()})")


def test_acting_on_a_present_claim_routes_claim_terms_in_claim_order():
    # GAIN_DELTA = [sigma + dx, mu + x, grown + dx]
    gain = present("GAIN_DELTA", sigma=Input(1), dx=Change(0), mu=Input(2), x=Input(0), grown=Input(3))
    ctx = _Ctx(rules.Channel.PROP)
    e = Acting(gain, init=(0,), grown=(2,), decorrelates=False)
    xs = [W, L, W * 3, L * 2]
    assert run_delta(RuleSet("t", NOTHING, e, ()), _Op(), xs, [W * 5], None, ctx) == [L + W * 5, W * 4]
    assert ctx.calls == [("emit", rules.Channel.PROP_GROWN, L * 2 + W * 5)]
    assert expr(e) == expr(gain).replace("(.claim ", "(.actingClaim ").replace(" true)", " [0] [2] false)")
    with pytest.raises(ValueError, match="components of claim GAIN_DELTA, which has 3"):
        Acting(gain, (0,), (3,), False)


def test_acting_refuses_a_claim_that_declares_counts():
    """An Acting reads each claim term as a single-term claim, which would drop the claim's crossovers silently."""
    split = present("PROPAGATION_SPLIT", sigma=Input(1), fan_in=Input(2), fan_out=Input(3), dx=Change(0),
                    factor=Input(1), share=Input(1))
    e = Acting(split, init=(0,), grown=(1,), decorrelates=False)
    with pytest.raises(ValueError, match="claim propagation_split: an Acting reads each term"):
        run_delta(RuleSet("t", NOTHING, e, ()), _Op(), [W, W, W, W], [W], None, _Ctx(rules.Channel.PROP))


@pytest.mark.parametrize("init,grown,message", [((1,), (1,), "both init and grown"),
                                                 ((1,), (3,), "components of a Cat of 3"),
                                                 ((-1,), (), "components of a Cat of 3")])
def test_acting_rejects_overlapping_or_missing_parts_when_built(init, grown, message):
    with pytest.raises(ValueError, match=message):
        Acting(ACTED, init, grown, True)


def test_acting_reads_a_cat_or_a_present_claim():
    with pytest.raises(TypeError, match="a Cat or a present Claim"):
        Acting(Change(0), (), (), False)
    with pytest.raises(TypeError, match="a Cat or a present Claim"):
        Acting(claim("GAIN_DELTA"), (), (), False)


def _acting_nodes():
    from tensor_engine.primitives import PRIMITIVES
    from tensor_engine.rulelang import walk
    return [(kind, n) for kind, p in PRIMITIVES.items() if p.rule_set is not None
            for _, roots in p.rule_set.roots() for r in roots for n in walk(r) if isinstance(n, Acting)]


def test_a_ported_kinds_acting_init_map_decorrelates_unless_its_parameter_starts_constant():
    from tensor_engine.primitives import PRIMITIVES
    acting = [(kind, n) for kind, n in _acting_nodes() if PRIMITIVES[kind].rule_set.param_activation is not None]
    assert acting
    assert all(n.decorrelates != PRIMITIVES[kind].constant_param for kind, n in acting)


def test_an_acting_input_map_is_read_as_a_fixed_matrix():
    """A kind without a parameter acts with an input (hyper_residual's mixing, an activation): not an independent
    mean-zero draw per block."""
    from tensor_engine.primitives import PRIMITIVES
    acting = [n for kind, n in _acting_nodes() if PRIMITIVES[kind].rule_set.param_activation is None]
    assert acting
    assert not any(n.decorrelates for n in acting)


@pytest.mark.parametrize("saturates", (False, True))
def test_regime_records_its_gain_and_only_a_saturating_read_requires_the_gained_operand(saturates):
    ctx = _Ctx()
    gain = L * 2
    assert _forward(Regime(0, "scaled input", saturates, Input(1)), [W, gain], ctx) == []
    expected = [("regime", 0, "scaled input", saturates, gain)]
    if saturates:
        expected.append(("require", W + gain, "scaled input of test y must be O(1)"))
    assert ctx.calls == expected


def test_a_do_reads_the_same_in_the_recorder_and_in_a_run():
    """The reads a rule set declares are its effects' (`regime_reads` does not evaluate the value, which may read the
    assumptions); `Do` itself is evaluated the same everywhere."""
    from tensor_engine.rulelang import str_eq
    from tensor_engine.rulelang.semantics import regime_reads
    rs = RuleSet("t", Do(Regime(0, "input"), If(str_eq(Str("gradient_scale"), "training"), Input(0), ONE_)), NOTHING, ())
    op = _Op()
    op.inputs = (object(),)
    assert [(r.input_index, r.what) for r in regime_reads(rs, op)] == [(0, "input")]
    ctx = _Ctx()
    ctx.assumptions = Assumptions()
    assert run_forward(rs, op, [W], None, ctx) in ([W], [Mono()])
    assert [c[:3] for c in ctx.calls if c[0] == "regime"] == [("regime", 0, "input")]


def test_a_regime_outside_the_effect_chain_is_rejected():
    from tensor_engine.rulelang.semantics import regime_reads
    op = _Op()
    op.inputs = (object(),)
    with pytest.raises(ValueError, match="a Regime outside the effects"):
        regime_reads(RuleSet("t", Cat(Regime(0, "input"), Input(0)), NOTHING, ()), op)


def test_regime_rejects_an_absent_gain():
    with pytest.raises(ValueError, match="regime gain: expected one term, got 0"):
        _forward(Regime(0, "input", True, NOTHING), [W])


def test_term_checks_its_count_and_sub_needs_one_term():
    with pytest.raises(ValueError):
        _forward(Term(Cat(Input(0), Input(0)), 0, 1), [W])
    assert _forward(Term(Cat(Input(0), Input(1)), 1, 2), [W, L]) == [L]
    with pytest.raises(ValueError):
        _forward(Sub(Input(0), Cat(Input(0), Input(0))), [W])


def test_let_maxof_and_case():
    assert _forward(Let("a", Cat(Input(0), Input(1)), MaxOf(Ref("a"))), [W, L]) == [mono_max([W, L])]
    assert _forward(MaxOf(NOTHING)) == []
    rs = RuleSet("t", Case(Str("fn"), ((("a", "b"), Input(0)), (("c",), ONE_))), NOTHING, ())

    def with_fn(fn):
        op = _Op()
        op.attrs = {"fn": fn}
        return run_forward(rs, op, [W], None, _Ctx())
    assert with_fn("b") == [W] and with_fn("c") == [Mono()]
    with pytest.raises(DerivationError):
        with_fn("d")


def test_a_failing_rule_raises_its_message():
    rs = RuleSet("t", If(Le(Input(0), Input(1)), Input(0), Fail("{kind} {name}: the first read outgrows the second")),
                 NOTHING, ())
    assert run_forward(rs, _Op(), [L, W + L], None, _Ctx()) == [L]
    with pytest.raises(DerivationError, match="the first read outgrows the second"):
        run_forward(rs, _Op(), [W + L, W], None, _Ctx())


def test_a_failing_rule_names_its_inputs_and_expressions():
    rs = RuleSet("t", Fail("{kind} {name}: {inputs[1]} reads {a} against {b}", a=Input(0), b=Sum(Input(0), Input(1))),
                 NOTHING, ())
    op = _Op()
    op.inputs = (types.SimpleNamespace(name="x"), types.SimpleNamespace(name="w"))
    with pytest.raises(DerivationError) as caught:
        run_forward(rs, op, [W, L], None, _Ctx())
    assert str(caught.value) == f"test y: w reads {W} against {W + L}"


class _DeviationCtx(_Ctx):
    deviation_axis = "n"

    def __init__(self, seen):
        super().__init__()
        self.seen = seen            # per input name

    def deviation(self, tensor, axis):
        return self.seen.get(tensor.name) if axis == "n" else None


def _deviation_op():
    op = _Op()
    op.attrs = {"copy_axis": types.SimpleNamespace(name="n")}
    op.inputs = (types.SimpleNamespace(name="x"), types.SimpleNamespace(name="y"))
    return op


@pytest.mark.parametrize("seen,terms", [(None, [L * 2]), ([], []), ([W], [W])])
def test_a_copy_deviation_is_a_value_exact_copies_or_the_otherwise(seen, terms):
    """`Deviation` has the terms of the context's deviation of its input along the op's recorded axis, none for exact
    copies, its ``otherwise`` when the context has none (`OnCopies` false); `DeviatingAlong` compares the context's
    axis with the recorded one."""
    ctx, op = _DeviationCtx({"y": seen, "x": [L]}), _deviation_op()
    assert run_forward(RuleSet("t", Deviation(1, "copy_axis", Sum(Input(0), Input(0))), NOTHING, ()), op, [L], None,
                       ctx) == terms
    on = RuleSet("t", If(OnCopies(1, "copy_axis"), ONE_, NOTHING), NOTHING, ())
    assert run_forward(on, op, [L], None, ctx) == ([] if seen is None else [Mono()])
    along = RuleSet("t", If(DeviatingAlong("copy_axis"), ONE_, NOTHING), NOTHING, ())
    assert run_forward(along, op, [L], None, ctx) == [Mono()]
    op.attrs = {"copy_axis": types.SimpleNamespace(name="m")}
    assert run_forward(along, op, [L], None, ctx) == []


def test_a_deviation_read_needs_the_recorded_axis():
    for node in (Deviation(0, "copy_axis", NOTHING), If(OnCopies(0, "copy_axis"), ONE_, NOTHING)):
        with pytest.raises(KeyError, match="copy_axis"):
            run_forward(RuleSet("t", node, NOTHING, ()), _Op(), [L], None, _DeviationCtx({}))


@pytest.mark.parametrize("eps,fixed", [(0.0, True), (1e-3, False)])
def test_fixed_sums_read_the_producer_of_each_input(eps, fixed):
    """`FixedSums` holds for an input whose producer fixes its sums over the recorded axis exactly (`Primitive.fixed_sums`:
    a Sinkhorn projection's columns at eps = 0), for no other input, and for no input of an op without that axis."""
    from tensor_engine import Graph
    g = Graph()
    d, n = g.dim("d", width=1), g.dim("n")
    x = g.input("x", d)
    weights = g.sinkhorn(g.linear(x, (n, n), "W_logits"), n, n, "B", eps=eps)
    values = g.linear(x, (n, d), "W_v")
    one = g.mix(weights, values, n, "one").producer
    two = g.mix(weights, g.linear(x, (n, n, d), "W_w"), (n, n), "two").producer
    held = [run_forward(RuleSet("t", If(FixedSums(i, "copy_axis"), ONE_, NOTHING), NOTHING, ()), op, [L, L], None,
                        _Ctx()) for op, i in ((one, 0), (one, 1), (two, 0))]
    assert held == [[Mono()] if fixed else [], [], []]


def test_only_the_copies_the_protocol_carries_are_generated_for_lean():
    """Lean reads each input's copy deviation and fixed sums along attrs[copy_axis] (`Rules/Protocol.lean`): another
    attribute fails at generation, not in a rule the model silently misreads."""
    assert expr(Deviation(1, "copy_axis", NOTHING)) == "(.deviation 1 \"copy_axis\" .none)"
    assert cond(DeviatingAlong("copy_axis")) == '(.deviatingAlong "copy_axis")'
    assert cond(OnCopies(1, "copy_axis")) == '(.onCopies 1 "copy_axis")'
    assert cond(FixedSums(0, "copy_axis")) == '(.fixedSums 0 "copy_axis")'
    for node, render_ in ((Deviation(0, "over", NOTHING), expr), (DeviatingAlong("over"), cond),
                          (OnCopies(0, "over"), cond), (FixedSums(0, "over"), cond)):
        with pytest.raises(ValueError, match="the Lean model reads copies along attrs.copy_axis"):
            render_(node)


def test_lean_reads_the_update_rank_only_as_the_literal_var():
    """Lean picks the exact rank by syntax (`Expr.readsRank`), Python by value: a rank through a `Let` / `Ref` or
    inside another expression fails at generation instead of splitting the two."""
    gains = lambda rank: UpdateGains(Input(0), Input(0), Str("structure"), Input(0), rank)
    assert expr(gains(Var("rank"))).endswith('(.var .rank) "whole")')
    assert expr(gains(NOTHING)).endswith('.none "whole")')
    for rank in (Let("r", Var("rank"), Ref("r")), Sum(Var("rank"), Input(0)), Ref("r")):
        with pytest.raises(ValueError, match="only as the literal"):
            expr(gains(rank))


def test_a_fail_argument_is_pure():
    """Lean raises a failure's raw text, its arguments erased: they hold no effect and no claim (`PURE`)."""
    from tensor_engine.assumptions import BACKWARD_ALIGNMENT
    from tensor_engine.rulelang import Saturate
    for impure in (Require(Input(0), "w"), Emit("prop", Input(0)), Regime(0, "g"), Fail("no"), Saturate(ONE_, ONE_),
                   claim("ADD_FORWARD", a=ONE_, b=ONE_), Under((BACKWARD_ALIGNMENT,), ONE_)):
        with pytest.raises(TypeError, match=f"Fail.args reads .*{type(impure).__name__}.*: Lean erases it"):
            Fail("{a}", a=Sum(Input(0), impure))


def test_a_fail_message_reads_an_input_name_only_if_it_names_it():
    op = _Op()
    op.inputs = (types.SimpleNamespace(), types.SimpleNamespace(name="w"))       # input 0 has no name
    for message, shown in (("{kind} {name}: nothing named", "test y: nothing named"), ("{inputs[1]}", "w")):
        with pytest.raises(DerivationError) as caught:
            run_forward(RuleSet("t", Fail(message), NOTHING, ()), op, [W, L], None, _Ctx())
        assert str(caught.value) == shown
    with pytest.raises(AttributeError, match="name"):
        run_forward(RuleSet("t", Fail("{inputs[0]}"), NOTHING, ()), op, [W, L], None, _Ctx())


def test_the_branches_taken_are_recorded_by_arm():
    rs = RuleSet("t", NOTHING, If(Absent(Change(0)), ONE_, NOTHING), ())
    labels = arms(rs)
    with record_branches() as taken:
        run_delta(rs, _Op(), [W], [None], None, _Ctx())
    assert [labels[key][2:] for key in taken] == [("(.absent (.change 0))", "true")]
    with record_branches() as taken:
        run_delta(rs, _Op(), [W], [L], None, _Ctx())
    assert [labels[key][2:] for key in taken] == [("(.absent (.change 0))", "false")]
    assert {label[2:] for label in labels.values()} == {("(.absent (.change 0))", arm) for arm in ("true", "false")}


def test_a_shared_branch_is_recorded_per_direction():
    """A node used by two rules counts once per rule: an arm taken in one direction is not exercised in the other."""
    from tensor_engine.rulelang import Flag
    from tensor_engine.rulelang.semantics import param_activation as run_param
    shared = If(Flag("has_param"), ONE_, NOTHING)
    rs = RuleSet("t", shared, NOTHING, (), param_activation=Cat(shared, ONE_))
    with record_branches() as taken:
        run_param(rs, _Op(), [W], None)
    assert {key[1] for key in taken} == {"param_activation"}
    with record_branches() as taken:
        run_forward(rs, _Op(), [W], None, _Ctx())
    assert {key[1] for key in taken} == {"forward"}
    assert {label[1] for label in arms(rs).values()} == {"forward", "param_activation"}



def test_a_max_does_not_commute_with_negation():
    """A multi-term argument read with a negative coefficient, or scaled by a negative number, is refused (its max would
    become a min)."""
    with pytest.raises(ValueError, match="negative coefficient"):
        _forward(claim("RMS_NORM_BACKWARD", g=ONE_, gain=ONE_, x=Cat(Input(0), Input(1))), [W, L])
    assert _forward(claim("RMS_NORM_BACKWARD", g=ONE_, gain=ONE_, x=Input(0)), [W]) == [W * -1]


def test_let_is_lexical():
    with pytest.raises(KeyError):
        _forward(Cat(Let("a", Input(0), Ref("a")), Ref("a")), [W])


def test_the_norm_delta_uses_the_solvers_saturation():
    """The linear-program pass uses its exact piecewise minimum; Mono evaluation stays sound on every ray."""
    from tensor_engine.primitives.base import floor_bound
    from tensor_engine.primitives.norm import Norm
    from tensor_engine.rulelang.semantics import delta as rule_delta
    from tensor_engine import solve
    from tensor_engine.graph import Graph
    graph = Graph()
    x = graph.input("x", graph.dim("model", width=1, base_size=32))     # a declared size: the one-hot's RMS
    real_op = graph.norm(x, "norm", gain=False).producer        # a real op: the rule reads its branch off its graph
    dx = Affine.var(LPVar("mu", "W"))

    rs = Norm().rule_set
    assert rule_delta(rs, real_op, [W], [L], None, _Ctx()) == [(L - W).min(Mono())]   # unordered: the piecewise minimum
    assert rule_delta(rs, real_op, [W], [W * -1], None, _Ctx()) == [W * -2]         # ordered relative change
    # on the floor-bound branch (the base moment at most eps) the divisor is fixed: the change itself
    small = graph.scale(x, Mono(), "small", base_factor=1e-8)
    bound = graph.norm(small, "bound", gain=False).producer
    assert floor_bound(bound) and not floor_bound(real_op)
    assert rule_delta(rs, bound, [W * -1], [W * -2], None, _Ctx()) == [W * -2]
    ctx = solve._LPContext(Assumptions(), {x.name: W})
    ctx.channel = rules.Channel.SHARED
    result = rule_delta(rs, real_op, [W], [dx], None, ctx)
    assert len(result) == 1
    minimum = result[0]
    why = "saturated change of norm"
    assert ctx.rows == [(minimum - (dx - W), why), (minimum - Mono(), why)]
    assert ctx.disjunctions == [solve.Desideratum(
        "stability", (dx - W - minimum, Mono() - minimum), why)]
    snapshot = (list(ctx.rows), list(ctx.disjunctions))
    assert rule_delta(rs, real_op, [W], [dx], None, ctx) == [minimum]
    assert (ctx.rows, ctx.disjunctions) == snapshot


def _unary(build):
    from tensor_engine import Graph
    g = Graph()
    return build(g, g.input("x", g.dim("model", width=1))).producer


@pytest.mark.parametrize("kind, build, bounded", [
    ("softmax", lambda g, x: g.softmax(x, "y", mask="none"), True),
    ("act", lambda g, x: g.act(x, "gelu", "y"), True),
    ("act", lambda g, x: g.act(x, "relu", "y"), False)])
def test_a_bounded_input_change_is_required_where_masters_rule_requires_it(kind, build, bounded):
    """Master's `rules._bounded(ctx, op, dx, "input change")`: softmax always, an activation of bounded input."""
    from tensor_engine.primitives import PRIMITIVES
    op, ctx = _unary(build), _Ctx()
    PRIMITIVES[kind].delta(op, [W], [L], None, ctx)
    expected = [("require", L, f"input change of {kind} y must be O(1)")] if bounded else []
    assert [c for c in ctx.calls if c[0] == "require"] == expected
    ctx = _Ctx()
    PRIMITIVES[kind].delta(op, [W], [None], None, ctx)
    assert not ctx.calls


@pytest.mark.parametrize("build", [lambda g, x: g.act(x, "gelu", "y"), lambda g, x: g.act(x, "relu", "y"),
                                   lambda g, x: g.softmax(x, "y", mask="none"), lambda g, x: g.norm(x, "y", kind="l2")])
def test_the_shipped_forward_applies_the_reads_the_rule_set_lists(build):
    """The reads `Primitive.regime_reads` lists are the `Regime` effects the shipped forward applies."""
    from tensor_engine.primitives import PRIMITIVES
    op, ctx = _unary(build), _Ctx()
    PRIMITIVES[op.kind].forward(op, [ONE], None if op.param is None else rules.ParamScales(ONE, ONE, ONE), ctx)
    applied = [(c[1], c[2], c[3], c[4]) for c in ctx.calls if c[0] == "regime"]
    listed = [(r.input_index, r.what, r.saturates, r.gain) for r in PRIMITIVES[op.kind].regime_reads(op)]
    assert applied == listed


def test_an_activation_registered_at_run_time_has_its_own_rules(monkeypatch):
    """The act rule set follows the activation registry: a registered activation (tanh's definition but for its forward
    claim: the sigmoid's, a bounded output) is evaluated by its own claims in every direction."""
    from dataclasses import replace
    from tensor_engine.activations import ACTIVATIONS
    from tensor_engine.primitives import PRIMITIVES
    monkeypatch.setitem(ACTIVATIONS, "probe", replace(ACTIVATIONS["tanh"], forward_claim="ACT_SIGMOID_FORWARD"))
    act = PRIMITIVES["act"]
    probe, tanh = (_unary(lambda g, x, fn=fn: g.act(x, fn, "y")) for fn in ("probe", "tanh"))
    assert act.forward(probe, [W], None, _Ctx()) == [Mono()]
    assert act.forward(tanh, [W], None, _Ctx()) == [W]
    assert act.delta(probe, [W], [L], None, _Ctx()) == act.delta(tanh, [W], [L], None, _Ctx())
    assert act.backward(probe, [W], L, None, None, rules.Assumptions()) ==         act.backward(tanh, [W], L, None, None, rules.Assumptions())
