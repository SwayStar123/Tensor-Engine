"""The Lean model of the rules reads the claims' coefficients from a generated file: it must be fresh, and must
cover every claim `tensor_engine/rules.py` reads. (The model itself is compared with rules.py by
tests/test_rulecheck_differential.py; its soundness theorems are checked with the other areas' proofs by
tests/test_claims.py, area RuleCheck.)"""
import re
from pathlib import Path

from tests import gen_rulecheck_claims as gen

RULES = Path(__file__).resolve().parent.parent / "tensor_engine" / "rules.py"
MODEL = gen.TARGET.parent / "Model.lean"


def _claims_used() -> set[str]:
    """The claims the rules read: `rules.CLAIMS_USED` if the rules declare it, else rules.py's claim import."""
    from tensor_engine import rules
    used = getattr(rules, "CLAIMS_USED", None)
    if used is not None:
        return set(used)
    imported = set(re.search(r"from \.claims import \(([^)]*)\)", RULES.read_text(encoding="utf-8")).group(1)
                   .replace("\n", " ").replace(" ", "").split(","))
    imported.discard("")
    return imported


def test_generated_claims_file_is_fresh():
    assert gen.TARGET.read_text(encoding="utf-8") == gen.render(), \
        "formal/TensorEngine/Rules/Claims.lean is stale: run python -m tests.gen_rulecheck_claims"


# The op kinds the Lean rule model covers (one constructor each in Rules/Model.lean). The frontier primitives
# (docs/todo.md "Frontier architectures") and linear's routed-output branch (claims.SPARSE_ALIGNED_SUM, read only when
# a `route` op marks the linear's output) are not modelled yet: their claims are left out of the comparison.
MODELLED_KINDS = {"linear", "bias", "act", "norm", "add", "gain", "lerp", "offset", "mul", "scale", "rope", "stream",
                  "reshape", "expand", "concat", "contract", "softmax", "attend", "residual", "dropout"}
NOT_MODELLED_BRANCHES = {"SPARSE_ALIGNED_SUM"}
# The registered kinds and activations the Lean rule model does not cover yet: an explicit, reviewed gap (docs/todo.md
# P0.8.1), not a silent one. Shrink these as the model grows; a new primitive or activation must be added to the model
# or listed here (test_every_kind_is_modelled_or_listed).
NOT_YET_MODELLED_KINDS = {"delta_rule", "depth_push", "depth_read", "depth_stack", "grouped", "hyper_residual",
                          "keymask", "mix", "pool", "route", "shortconv", "sink_softmax", "sinkhorn", "stop_gradient"}
MODELLED_ACTIVATIONS = {"gelu", "identity", "relu", "sigmoid", "silu", "sin", "tanh"}
NOT_YET_MODELLED_ACTIVATIONS = {"bounded_decay", "softplus", "sqrt_softplus"}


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
    model = MODEL.read_text(encoding="utf-8")
    for kind in MODELLED_KINDS:
        assert re.search(rf"\b{kind}\b", model), f"{kind} is listed as modelled but Rules/Model.lean never names it"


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
    return (used & _claims_used()) - NOT_MODELLED_BRANCHES - (new - old)


def test_model_reads_the_claims_rules_py_reads():
    """Every claim rules.py imports is in the generated file, and the Lean model uses each of the claims the kinds it
    models read (by the same Python name), so neither reads a claim the other ignores."""
    imported = _modelled_claims()
    generated = {name for name, _ in gen.exported()}
    assert imported <= generated
    model = MODEL.read_text(encoding="utf-8")
    used = {name for name in generated if re.search(rf"\b{name}\b", model)}
    assert used == imported, (sorted(imported - used), sorted(used - imported))
