"""The Lean model of the rules reads the claims' coefficients from a generated file: it must be fresh, and must
cover every claim `tensor_engine/rules.py` reads. (The model itself is compared with rules.py by
tests/test_rulecheck_differential_*.py; its soundness theorems are checked with the other areas' proofs by
tests/test_claims.py, area RuleCheck.)

The coverage gates: every registered kind is modelled or listed (`test_every_kind_is_modelled_or_listed`), and every
BRANCH of the modelled rules is run by some query of the differential test
(`test_every_branch_of_a_modelled_rule_is_exercised`), so a branch added to a rule that no query reaches is a failing
test, not a silent gap between the engine and the verified model."""
import re

import pytest

from tests import gen_rulecheck_claims as gen

RULECHECK_PROOFS = gen.RULES.parent / "Proofs" / "RuleCheck"


def test_generated_claims_files_are_fresh():
    stale = [path.name for path, text in gen.render().items()
             if not path.exists() or path.read_text(encoding="utf-8") != text] + [path.name for path in gen.stale()]
    assert not stale, f"formal/TensorEngine/Rules/Claims/ is stale ({stale}): run python -m tests.gen_rulecheck_claims"


def test_backward_linear_soundness_tracks_model_positions_and_routing():
    """Grown-linear hypotheses must read the model's backward positions and exclude its sparse routed branch."""
    per_op = (RULECHECK_PROOFS / "PerOp6.lean").read_text(encoding="utf-8")
    bridge = (RULECHECK_PROOFS / "Bridge3Rule.lean").read_text(encoding="utf-8")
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
                  "grouped", "shortconv", "sink_softmax", "route", "sinkhorn", "delta_rule", "hyper_residual",
                  "spatial_pool", "spatial_transform", "position_reduce"}
# RADIAL_STREAM_GRADIENT: read only by `HyperResidual.copy_backward`, whose combination logic the model does not cover
# (docs/todo.md, "Open, mHC")
NOT_MODELLED_BRANCHES = {"KEYMASK_VISIBLE_COUNTS", "RADIAL_STREAM_GRADIENT"}
# Claims a modelled kind reads outside its exponent rules, which the model does not evaluate.
NOT_EXPONENT_READS = {
    "CENTRED_MEAN_SQUARE": "LayerNorm's first-step prediction (`Norm.predict` / `first_step`)",
    "KEY_POSITION_NULL": "the softmax / contraction invariances (`Primitive.invariance`)",
    "ATTENTION_VALUE_WEIGHT_GRADIENT": "coefficient certificates, `Primitive.averaging`",
    "ATTENTION_AVERAGE_ENERGY": "coefficient certificates, `Primitive.averaging`",
}
# The registered kinds and activations the Lean rule model does not cover yet: an explicit, reviewed gap (docs/todo.md
# P0.8.1), not a silent one. Shrink these as the model grows; a new primitive or activation must be added to the model
# or listed here (test_every_kind_is_modelled_or_listed).
NOT_YET_MODELLED_KINDS = {"feature_reduce", "unfold", "zero"}
MODELLED_ACTIVATIONS = {"bounded_decay", "gelu", "hardsigmoid", "hardswish", "identity", "relu", "relu6",
                        "gelu_tanh", "sigmoid", "silu", "sin", "softplus", "sqrt_softplus", "tanh"}
NOT_YET_MODELLED_ACTIVATIONS = set()

# (rule kind, upstream owner kind, attribute): outside the exponent protocol, explicitly tracked as a gap.
NOT_MODELLED_UPSTREAM_ATTRIBUTES = {
    ("delta_rule", "act", "fn"): "the upstream activation's contraction-gap diagnostic is not encoded",
    ("attend", "contract", "over"): "the upstream contracted-axis regime diagnostic does not change exponents",
}

# Frontier optimizer-calculus features checked before their outputs enter the rule-model corpus. ScoreClip is an
# executed, coefficient-only post-step operation, not a calculus Transform; it changes no exponent under its assumption.
CHECKED_CALCULUS_TRANSFORMS = {"UnitRMS", "Balanced"}
NOT_MODELLED_CALCULUS_TRANSFORMS = {
    "ScoreClip": "post-step coefficient rescaling has no exponent rule for the rule model to evaluate",
}


@pytest.mark.parametrize("name", sorted(NOT_EXPONENT_READS))
def test_a_claim_outside_the_exponent_reads_has_no_exponent_terms(name):
    """An exponent rule reads a claim only through its terms, so a claim with none cannot change any exponent; this
    fails the moment an exempted claim gains terms (checked on the claim, not by re-running the corpus)."""
    from tensor_engine import claims
    assert getattr(claims, name).terms == ()
    assert NOT_EXPONENT_READS[name]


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
    model = gen.model_source()
    for kind in MODELLED_KINDS:
        assert re.search(rf"\b{kind}\b", model), f"{kind} is listed as modelled but the rule model never names it"


def test_frontier_calculus_transform_outputs_are_checked_or_listed():
    """Check the exponent-visible outputs supplied to the rule model, not just transform registration."""
    from tensor_engine import Mono
    from tensor_engine.assumptions import USES_RANK, Structure
    from tensor_engine.calculus import Orthogonal
    from tensor_engine.update_norms import Balanced, UnitRMS
    from tests import rulecheck_differential_shared as differential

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
    assert Balanced().structure == Structure.FLAT and Balanced().cap == USES_RANK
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
    from tensor_engine.rulelang.lean import lean_view
    used = set(rules.HELPER_CLAIMS)
    for kind in MODELLED_KINDS:
        p = primitives.PRIMITIVES[kind]
        # a rule set's claims on branches the model's channels never take are Python's only (`lean_view`)
        python_only = set() if p.rule_set is None else set(p.rule_set.claims()) - set(p.rule_set.claims(view=lean_view))
        used |= set(p.claims) - python_only
    # act reads its activations' claims by name: leave out those only the activations the model does not cover read
    new_activations = NOT_YET_MODELLED_ACTIVATIONS

    def claims_of(a):
        return {c for c in (a.forward_claim, getattr(a, "lipschitz_claim", None), getattr(a, "backward_claim", None))
                if c}
    old = set().union(*(claims_of(a) for name, a in activations.ACTIVATIONS.items() if name not in new_activations))
    new = set().union(*(claims_of(a) for name, a in activations.ACTIVATIONS.items() if name in new_activations))
    return (used & primitives.CLAIMS_USED) - NOT_MODELLED_BRANCHES - set(NOT_EXPONENT_READS) - (new - old)


def test_model_reads_the_claims_rules_py_reads():
    """Every claim rules.py imports is in the generated file, and the Lean model uses each of the claims the kinds it
    models read (by the same Python name), so neither reads a claim the other ignores."""
    imported = _modelled_claims()
    generated = {name for name, _ in gen.exported()}
    assert imported <= generated
    model = gen.model_source()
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
_BAD_DECLARATION = ("a primitive declaring a regime input its op lacks is a programming error, raised before any rule runs "
                    "(tests/test_regimes.py); no query is built from one")
_UNRESOLVED = ("an error path (the rule raises: the assumptions were not resolved, so the use has no broadcast mean); every "
               "query evaluates resolved assumptions and failing calls are not recorded (tests/test_provenance.py)")
_MALFORMED_CALL = ("an op that owns a parameter its rule reads as a regime read, called without that parameter's scales, "
                   "is malformed: it raises (tests/test_regimes.py) and the harness builds no such query")

_MIX_FIXED_SUM = ("todo, Open mHC: the rule model lacks `mix`'s fixed-sum change path (weights from an "
                  "exact-column-sum producer acting on copies), so a query there could not be compared")

_REGISTRY_CACHE = ("the corpus never changes the activation registry; tests/test_rulelang.py::"
                   "test_an_activation_registered_at_run_time_has_its_own_rules does")

_GUARDED_BUILT = ("an error path: a part built through W^T needs a share; the linear rule reads its built part only "
                  "when the share is present (`primitives.linear.BUILT`), so no query reaches it")

_VALIDATED_PART = ("an error path: the shipped rules' parts are literals (`primitives.linear`), so no query reaches "
                   "it; tests/test_claims_linear.py::test_gain_parts_are_validated does")

UNEXERCISED_BRANCHES = {
    ("tensor_engine/rules.py", "propagation_gain", "if", 'part == "built"', "true"): _GUARDED_BUILT,
    ("tensor_engine/rules.py", "propagation_gain", "if", 'part not in ("whole", "built", "clt")', "true"):
        _VALIDATED_PART,
    ("tensor_engine/rules.py", "update_gains", "if", 'part not in ("whole", "coherent", "own")', "true"):
        _VALIDATED_PART,
    ("tensor_engine/primitives/act.py", "_registered", "if",
     "_Registry.rules is None or _Registry.snapshot != ACTIVATIONS", "true"): _REGISTRY_CACHE,
    ("tensor_engine/primitives/mix.py", "Mix.delta", "if", "seen is None", "false"): _MIX_FIXED_SUM,
    ("tensor_engine/primitives/mix.py", "_seen", "if", "ctx.channel == rules.Channel.DEVIATION", "false"):
        _MIX_FIXED_SUM,
    ("tensor_engine/primitives/mix.py", "_seen", "if", "ctx.channel == rules.Channel.DEVIATION", "true"):
        _MIX_FIXED_SUM,
    ("tensor_engine/primitives/mix.py", "_seen", "if", "len(over) != 1 or not _fixed_sums(op)", "false"):
        _MIX_FIXED_SUM,
    ("tensor_engine/primitives/mix.py", "_seen", "ifexp", "ctx.deviation_axis == over[0].name", "false"):
        _MIX_FIXED_SUM,
    ("tensor_engine/primitives/mix.py", "_seen", "ifexp", "ctx.deviation_axis == over[0].name", "true"):
        _MIX_FIXED_SUM,
    ("tensor_engine/rules.py", "forward", "if", "not 0 <= read.input_index < len(xs)", "true"): _BAD_DECLARATION,
    ("tensor_engine/rules.py", "forward", "if", "p is None", "true"): _MALFORMED_CALL,
    ("tensor_engine/rules.py", "broadcast_mean", "if", "op.output.name not in means", "true"): _UNRESOLVED,
    ("tensor_engine/rules.py", "_prune.le", "if", "isinstance(diff, Affine)", "true"): _LP,
    ("tensor_engine/rules.py", "_prune.le", "if", "diff.coeffs", "true"): _LP,
    ("tensor_engine/rules.py", "_prune.le", "if", "diff.coeffs", "false"): _LP,
    ("tensor_engine/primitives/dropout.py", "Dropout.forward", "if", "not isinstance(r, Mono)", "true"): _LP,
    ("tensor_engine/primitives/concat.py", "leading", "if", "largest not in sizes", "true"): _ERROR,
}

# The rule sets' branches (`rulelang`) no differential query reaches, each for a reviewed reason; the gate
# (`test_every_rule_set_branch_is_exercised`) fails on an unlisted one and on a stale entry.
UNEXERCISED_RULE_ARMS: dict = {
    ("reshape", "backward", "(.le (.var .outputSize) (.var .inputSize))", "false"):
        "an error path (the rule fails: the output outgrows its input); failing calls are not recorded as queries, and "
        "the model's `fail` throws the same way",
}

# the branch T5 added to `rules.forward` (a pretrained weight's grown part), which no query reached and the Lean model
# lacked: the gate must see it without a pretrained graph among the queries
GROWN_PART = ("tensor_engine/rules.py", "forward", "if",
              "p is not None and p.sigma is not None and p.mu is None and p.grown is not None", "true")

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
        ctx = solve._EvalContext(d.graph, d.assumptions, d.factors)
        ctx.channel = channel
        out = rules.forward(op, xs, p, ctx)
        assert ctx.channel == channel, "the context's channel is restored"
        return out

    shared = terms(rules.Channel.SHARED)
    assert len(shared) == 3          # the primitive's term and the grown step's two (one per depth-sum term)
    assert rules.depth_coherence(rules.Channel.SHARED) != rules.depth_coherence(rules.Channel.PROP)   # channels differ
    assert terms(rules.Channel.LOCAL) == shared and terms(rules.Channel.PROP) == shared
