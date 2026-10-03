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


def _modelled_claims() -> set[str]:
    """The claims the modelled kinds' rules and the shared helpers read."""
    from tensor_engine import activations, primitives, rules
    used = set(rules.HELPER_CLAIMS)
    for kind in MODELLED_KINDS:
        used |= set(primitives.PRIMITIVES[kind].claims)
    # act reads its activations' claims by name: leave out those only the activations the model does not cover read
    new_activations = {"softplus", "sqrt_softplus", "bounded_decay"}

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
