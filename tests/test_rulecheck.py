"""The Lean model of the rules reads the claims' coefficients from a generated file: it must be fresh, and must
cover every claim `tensor_engine/rules.py` reads. (The model itself is compared with rules.py by
tests/test_rulecheck_differential.py; its soundness theorems are checked with the other areas' proofs by
tests/test_claims.py, area RuleCheck.)

The coverage gates: every registered kind is modelled or listed (`test_every_kind_is_modelled_or_listed`), and every
BRANCH of the modelled rules is run by some query of the differential test
(`test_every_branch_of_a_modelled_rule_is_exercised`), so a branch added to a rule that no query reaches is a failing
test, not a silent gap between the engine and the verified model."""
import re

import pytest

from tests import gen_rulecheck_claims as gen
from tests.branch_coverage import HAVE_MONITORING, BranchRecorder

MODEL = gen.TARGET.parent / "Model.lean"
RULECHECK_PROOFS = gen.TARGET.parent.parent / "Proofs" / "RuleCheck"


def test_generated_claims_file_is_fresh():
    assert gen.TARGET.read_text(encoding="utf-8") == gen.render(), \
        "formal/TensorEngine/Rules/Claims.lean is stale: run python -m tests.gen_rulecheck_claims"


def test_backward_linear_soundness_tracks_model_positions_and_routing():
    """Grown-linear hypotheses must read the model's backward positions and exclude its sparse routed branch."""
    per_op = (RULECHECK_PROOFS / "PerOp6.lean").read_text(encoding="utf-8")
    bridge = (RULECHECK_PROOFS / "Bridge3.lean").read_text(encoding="utf-8")
    backward = (RULECHECK_PROOFS / "Backward.lean").read_text(encoding="utf-8")

    nonaligned = per_op.split("theorem backward_linear_nonaligned_sound", 1)[1].split(
        "/-! ### the normalised", 1)[0]
    constructors = bridge.split("| linearAligned", 1)[1].split("| normRms", 1)[0]
    aligned = backward.split("theorem backward_linear_sound", 1)[1].split(
        "/-- `backward` of an RMS norm", 1)[0]

    assert "backwardPositionsOf op" in nonaligned
    assert "backwardPositionsOf op" in constructors
    assert "positionsOf op" not in nonaligned
    assert "positionsOf op" not in constructors
    assert "op.routedOutput = none" in nonaligned
    assert constructors.count("op.routedOutput = none") == 2
    assert "op.routedOutput = none" in aligned


# Unmodelled kinds and claim branches are listed explicitly below.
MODELLED_KINDS = {"linear", "bias", "act", "norm", "add", "gain", "lerp", "offset", "mul", "scale", "rope", "stream",
                  "reshape", "expand", "concat", "contract", "softmax", "attend", "residual", "dropout",
                  "depth_stack", "stop_gradient", "keymask", "pool", "depth_push", "depth_read", "mix",
                  "grouped", "shortconv", "sink_softmax", "route", "sinkhorn", "delta_rule", "hyper_residual"}
NOT_MODELLED_BRANCHES = {"KEYMASK_VISIBLE_COUNTS"}
# The registered kinds and activations the Lean rule model does not cover yet: an explicit, reviewed gap (docs/todo.md
# P0.8.1), not a silent one. Shrink these as the model grows; a new primitive or activation must be added to the model
# or listed here (test_every_kind_is_modelled_or_listed).
NOT_YET_MODELLED_KINDS = set()
MODELLED_ACTIVATIONS = {"bounded_decay", "gelu", "hardsigmoid", "hardswish", "identity", "relu", "relu6",
                        "sigmoid", "silu", "sin", "softplus", "sqrt_softplus", "tanh"}
NOT_YET_MODELLED_ACTIVATIONS = set()

# (rule kind, upstream owner kind, attribute): outside the exponent protocol, explicitly tracked as a gap.
NOT_MODELLED_UPSTREAM_ATTRIBUTES = {
    ("delta_rule", "act", "fn"): "the upstream activation's contraction-gap diagnostic is not encoded",
}

# Frontier optimizer-calculus features checked before their outputs enter the rule-model corpus. ScoreClip is an
# executed, coefficient-only post-step operation, not a calculus Transform; it changes no exponent under its assumption.
CHECKED_CALCULUS_TRANSFORMS = {"UnitRMS", "Balanced"}
NOT_MODELLED_CALCULUS_TRANSFORMS = {
    "ScoreClip": "post-step coefficient rescaling has no exponent rule for the rule model to evaluate",
}


def test_every_kind_is_modelled_or_listed():
    """Coverage gate (docs/todo.md P0.8.1): every registered primitive kind and activation is either in the Lean rule
    model or in the explicit not-yet-modelled lists above, so the gap between the engine and the verified model can
    only grow by a reviewed edit to this file."""
    from tensor_engine import activations, primitives
    kinds, acts = set(primitives.PRIMITIVES), set(activations.ACTIVATIONS)
    assert not MODELLED_KINDS & NOT_YET_MODELLED_KINDS
    assert kinds == MODELLED_KINDS | NOT_YET_MODELLED_KINDS, (
        f"unlisted kinds {sorted(kinds - MODELLED_KINDS - NOT_YET_MODELLED_KINDS)}; "
        f"stale entries {sorted((MODELLED_KINDS | NOT_YET_MODELLED_KINDS) - kinds)}")
    assert acts == MODELLED_ACTIVATIONS | NOT_YET_MODELLED_ACTIVATIONS, (
        f"unlisted activations {sorted(acts - MODELLED_ACTIVATIONS - NOT_YET_MODELLED_ACTIVATIONS)}")
    model = re.sub(r"/-.*?-/|--[^\n]*", "", MODEL.read_text(encoding="utf-8"), flags=re.DOTALL)
    for kind in MODELLED_KINDS:
        assert re.search(rf"\b{kind}\b", model), f"{kind} is listed as modelled but Rules/Model.lean never names it"


def test_frontier_calculus_transform_outputs_are_checked_or_listed():
    """Check the exponent-visible outputs supplied to the rule model, not just transform registration."""
    from tensor_engine import Mono
    from tensor_engine.assumptions import POSITIONS_RANK, Structure
    from tensor_engine.calculus import Orthogonal
    from tensor_engine.update_norms import Balanced, UnitRMS
    from tests import test_rulecheck_differential as differential

    transforms = [getattr(opt, "transform", None) for opt in differential.OPTS.values()]
    checked = {type(transform).__name__ for transform in transforms if isinstance(transform, (Balanced, UnitRMS))}
    assert checked == CHECKED_CALCULUS_TRANSFORMS
    assert set(NOT_MODELLED_CALCULUS_TRANSFORMS) == {"ScoreClip"}
    assert all(NOT_MODELLED_CALCULUS_TRANSFORMS.values())

    width = Mono.of(width=1)
    grad = Mono.of(width=-2)
    # From Q'(G) = Q(G) / rho: full-rank shape normalisation cancels the orthogonal entry exponent; a rank-one
    # square update retains n^-1/2 relative to it, while actual-RMS normalisation pins entries in both cases.
    assert UnitRMS().entry(grad, width, width) == Mono()
    assert UnitRMS(Orthogonal(rank="one")).entry(grad, width, width) == Mono.of(width="-1/2")
    assert UnitRMS(by="actual").entry(grad, width, width) == Mono()
    assert UnitRMS(Orthogonal(rank="one"), by="actual").entry(grad, width, width) == Mono()
    assert UnitRMS(Orthogonal(rank="one")).cap == Mono()
    assert UnitRMS(Orthogonal(rank=width)).cap == width
    _check_unitrms_symbolic_entries()

    # Alternating row/column normalisation gives unit-RMS entries; its structural output preserves the declared cap.
    assert Balanced().entry(grad, width, width) == Mono()
    assert Balanced().structure == Structure.FLAT and Balanced().cap == POSITIONS_RANK
    assert Balanced(rank="one").structure == Structure.ALIGNED and Balanced(rank="one").cap == Mono()
    assert Balanced(rank="full").structure == Structure.FLAT and Balanced(rank="full").cap is None
    assert Balanced(rank=width).structure == Structure.FLAT and Balanced(rank=width).cap == width
    for rank in ("one", "full", width):
        for fi, fo in ((width, width), (width * 2, width * 3), (width * 3, width * 2)):
            assert Balanced(rank=rank).entry(grad, fi, fo) == Mono()


def _check_unitrms_symbolic_entries():
    from tensor_engine import Mono
    from tensor_engine.calculus import Orthogonal
    from tensor_engine.update_norms import UnitRMS

    # RMS squared is r/(fan_in * fan_out); shape rescaling multiplies it by max(fans).
    # Thus the entry exponent is (min(rank, fan_in, fan_out) - min(fans))/2.
    for fi, fo, rank, expected in (
        (2, 2, 1, "-1/2"),
        (2, 3, 1, "-1/2"),
        (3, 2, 1, "-1/2"),
        (2, 3, 2, 0),
        (2, 3, 4, 0),
    ):
        inner = Orthogonal(rank=Mono.of(width=rank))
        fans = (Mono.of(width=fi), Mono.of(width=fo))
        assert UnitRMS(inner).entry(Mono.of(width=-2), *fans) == Mono.of(width=expected)
        assert UnitRMS(inner, by="actual").entry(Mono.of(width=-2), *fans) == Mono()


def test_unitrms_transform_gate_rejects_zero_symbolic_entries(monkeypatch):
    from tensor_engine import Mono
    from tensor_engine.update_norms import UnitRMS

    original = UnitRMS.entry

    def zero_symbolic(self, g, fi, fo):
        if isinstance(self.inner.rank, Mono):
            return Mono()
        return original(self, g, fi, fo)

    _check_unitrms_symbolic_entries()
    monkeypatch.setattr(UnitRMS, "entry", zero_symbolic)
    with pytest.raises(AssertionError):
        _check_unitrms_symbolic_entries()


def _modelled_claims() -> set[str]:
    """The claims the modelled kinds' rules and the shared helpers read."""
    from tensor_engine import activations, primitives, rules
    used = set(rules.HELPER_CLAIMS)
    for kind in MODELLED_KINDS:
        used |= set(primitives.PRIMITIVES[kind].claims)
    # act reads its activations' claims by name: leave out those only the activations the model does not cover read
    new_activations = NOT_YET_MODELLED_ACTIVATIONS

    def claims_of(a):
        return {c for c in (a.forward_claim, getattr(a, "lipschitz_claim", None), getattr(a, "backward_claim", None))
                if c}
    old = set().union(*(claims_of(a) for name, a in activations.ACTIVATIONS.items() if name not in new_activations))
    new = set().union(*(claims_of(a) for name, a in activations.ACTIVATIONS.items() if name in new_activations))
    return (used & primitives.CLAIMS_USED) - NOT_MODELLED_BRANCHES - (new - old)


def test_model_reads_the_claims_rules_py_reads():
    """Every claim rules.py imports is in the generated file, and the Lean model uses each of the claims the kinds it
    models read (by the same Python name), so neither reads a claim the other ignores."""
    imported = _modelled_claims()
    generated = {name for name, _ in gen.exported()}
    assert imported <= generated
    model = re.sub(r"/-.*?-/|--[^\n]*", "", MODEL.read_text(encoding="utf-8"), flags=re.DOTALL)
    used = {name for name in generated if re.search(rf"\b{name}\b", model)}
    assert used == imported, (sorted(imported - used), sorted(used - imported))


# ----- the branch gate -----------------------------------------------------------------------------------------------
# Every branch (an arm of an `if` / `elif` / `else`, of a conditional expression, an `except` handler: see
# tests/branch_coverage.py for what counts and what does not) of the rules the Lean model covers (rules.py's
# dispatchers and helpers, the modelled primitives' forward / delta / backward / param_activation and what they call)
# must run while the differential test's queries are evaluated. These do not, each for a reviewed reason; the gate
# fails on a branch that is neither exercised nor listed, and on a listed one that now is (a stale entry).
_LP = ("todo P0.8.1: the solver's linear-program pass uses symbolic `Affine` exponents; the model (like the "
       "differential test) evaluates `Mono` exponents only (Rules/Model.lean header), and the same rule code runs on both")
_ERROR = ("an error path (the rule raises: no part of a concatenation dominates the size); failing calls are not "
          "recorded as queries, and the model's `concatTotal` throws the same way")
_NO_DECAY_GAP = "every shipped gate leaves growing memory unresolved"

UNEXERCISED_BRANCHES = {
    ("tensor_engine/rules.py", "_prune.le", "if", "isinstance(diff, Affine)", "true"): _LP,
    ("tensor_engine/rules.py", "_prune.le", "if", "diff.coeffs", "true"): _LP,
    ("tensor_engine/rules.py", "_prune.le", "if", "diff.coeffs", "false"): _LP,
    ("tensor_engine/primitives/dropout.py", "Dropout.forward", "if", "not isinstance(r, Mono)", "true"): _LP,
    ("tensor_engine/primitives/norm.py", "Norm.delta", "if", "isinstance(dx, Mono)", "false"): _LP,
    ("tensor_engine/primitives/norm.py", "Norm.delta", "if", "x_exact == ONE", "true"): _LP,
    ("tensor_engine/primitives/norm.py", "Norm.delta", "if", "x_exact == ONE", "false"): _LP,
    ("tensor_engine/primitives/concat.py", "total", "if", "largest not in sizes", "true"): _ERROR,
    ("tensor_engine/primitives/delta_rule.py", "_has_contraction_gap", "if",
     "primitive.contraction_gap(producer)", "true"): _NO_DECAY_GAP,
    ("tensor_engine/primitives/delta_rule.py", "DeltaRule.forward", "if", "gap", "true"): _NO_DECAY_GAP,
}

# the branch T5 added to `rules.forward` (a pretrained weight's grown part), which no query reached and the Lean model
# lacked: the gate must see it without a pretrained graph among the queries
GROWN_PART = ("tensor_engine/rules.py", "forward", "if",
              "p is not None and p.sigma is not None and p.mu is None and p.grown is not None", "true")

needs_monitoring = pytest.mark.skipif(not HAVE_MONITORING,
                                      reason="branch recording needs sys.monitoring (Python 3.12+)")


@needs_monitoring
def test_every_branch_of_a_modelled_rule_is_exercised():
    from tests import test_rulecheck_differential as differential
    queries, failed, arms = differential.collected()
    assert not failed, failed
    taken = {arm.key: was_taken for arm, was_taken in arms}
    assert len(taken) == len(arms), "two branches with the same source text in one function: key them apart"
    # the universe did not collapse: the rules' dispatchers, the primitives' own rules and the grown-part branch are in
    assert taken[GROWN_PART] is True
    files = {arm.file.rsplit("/", 1)[-1] for arm, _ in arms}
    assert {"rules.py", "linear.py", "attend.py", "residual.py", "dropout.py", "norm.py"} <= files, files
    missing = {arm.key: arm for arm, was_taken in arms if not was_taken}
    unlisted = sorted(set(missing) - set(UNEXERCISED_BRANCHES))
    assert not unlisted, ("branches of the modelled rules no differential query reaches (add a graph or a query that "
                          "does, or list them in UNEXERCISED_BRANCHES with a reason):\n"
                          + "\n".join(f"  {missing[key]}\n    key = {key}" for key in unlisted))
    stale = sorted(set(UNEXERCISED_BRANCHES) - set(missing))
    assert not stale, f"UNEXERCISED_BRANCHES lists branches that are exercised or gone (remove them): {stale}"
    assert all(UNEXERCISED_BRANCHES.values())


@needs_monitoring
def test_the_gate_catches_a_rule_branch_no_query_reaches():
    """The drift T5 introduced: `rules.forward` gained a branch for a pretrained weight's grown part, no differential
    graph had a pretrained weight, and nothing flagged it. Without a pretrained graph among the queries the gate sees
    that branch unexercised; with one it is exercised."""
    from tests import test_rulecheck_differential as differential
    modules, functions = differential.recorder_scope()

    def taken(graphs):
        with BranchRecorder(modules, functions) as recorder:
            differential.collect(graphs, builtin=False)
        return {arm.key: was_taken for arm, was_taken in recorder.arms()}

    assert taken(("mlp2_relu",))[GROWN_PART] is False
    assert taken(("mlp2_relu", "pretrained_mlp"))[GROWN_PART] is True


def test_forward_of_a_pretrained_weight_does_not_depend_on_the_channel_the_context_was_left_in():
    """Engine bug the differential test found (T14 E): `rules.forward` reads a pretrained weight's grown part through the
    primitive's delta rule, which ran in whatever channel the context was left in (`solve._delta_terms` ends in "prop"),
    so a pretrained normalized residual's step summed over depth with the stream's coherence, not the update's, and its
    forward terms depended on the order the ops were evaluated in. The grown part is a parameter update's: shared."""
    from tensor_engine import derive_for, rules, solve
    from tensor_engine.calculus import ADAM
    from tests.models_pretrained import pretrained_ngpt
    d = derive_for(pretrained_ngpt(), ADAM)
    op = next(o for o in d.graph.ops if o.kind == "residual" and o.attrs.get("normalized"))
    sigma, grown = d.pretraining[op.param.name]
    p = rules.ParamScales(sigma, None, grown)
    xs = [d.forward[t.name] for t in op.inputs]

    def terms(channel):
        ctx = solve._EvalContext(d.assumptions, d.factors)
        ctx.channel = channel
        out = rules.forward(op, xs, p, ctx)
        assert ctx.channel == channel, "the context's channel is restored"
        return out

    shared = terms(rules.Channel.SHARED)
    assert len(shared) == 3          # the primitive's term and the grown step's two (one per depth-sum term)
    assert d.assumptions.depth_alignment != d.assumptions.prop_depth_alignment    # the channels do differ here
    assert terms(rules.Channel.LOCAL) == shared and terms(rules.Channel.PROP) == shared
