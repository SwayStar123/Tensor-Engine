"""The Lean model of the rules reads the claims' coefficients from a generated file: it must be fresh, and must
cover every claim `tensor_engine/rules.py` reads. (The model itself is compared with rules.py by
tests/test_rulecheck_differential.py; its soundness theorems are checked with the other areas' proofs by
tests/test_claims.py, area RuleCheck.)"""
import re
from pathlib import Path

from tests import gen_rulecheck_claims as gen

RULES = Path(__file__).resolve().parent.parent / "tensor_engine" / "rules.py"
MODEL = gen.TARGET.parent / "Model.lean"


def test_generated_claims_file_is_fresh():
    assert gen.TARGET.read_text(encoding="utf-8") == gen.render(), \
        "formal/TensorEngine/Rules/Claims.lean is stale: run python -m tests.gen_rulecheck_claims"


def test_model_reads_the_claims_rules_py_reads():
    """Every claim rules.py imports is in the generated file, and the Lean model uses each of them (by the same
    Python name), so neither reads a claim the other ignores."""
    imported = set(re.search(r"from \.claims import \(([^)]*)\)", RULES.read_text(encoding="utf-8")).group(1)
                   .replace("\n", " ").replace(" ", "").split(","))
    imported.discard("")
    generated = {name for name, _ in gen.exported()}
    assert imported <= generated
    model = MODEL.read_text(encoding="utf-8")
    used = {name for name in generated if re.search(rf"\b{name}\b", model)}
    assert used == imported, (sorted(imported - used), sorted(used - imported))
