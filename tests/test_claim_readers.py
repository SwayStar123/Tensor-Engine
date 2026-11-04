"""The claims' "Read by" lines are generated from the engine's registries (`tensor_engine.claim_readers`)."""
import sys

from tensor_engine import calculus, claims
from tensor_engine.claim_readers import claim_names, function_names, module_functions, readers
from tensor_engine.primitives import CLAIMS_USED, PRIMITIVES


def test_every_claim_the_rules_read_has_readers():
    found = readers()
    assert all(getattr(claims, name).name in found for name in CLAIMS_USED)


def test_a_primitive_is_among_the_readers_of_each_claim_it_declares():
    found = readers()
    for primitive in PRIMITIVES.values():
        module = type(primitive).__module__.removeprefix("tensor_engine.")
        for name in type(primitive).claims:
            assert any(label.startswith(module + ".") for label in found[getattr(claims, name).name]), (module, name)


def test_readers_are_functions_that_name_the_claim():
    found = readers()
    assert found[claims.LINEAR_INIT_FORWARD.name][0] == "primitives.linear.Linear.rule_set.forward"   # a rule set's
    assert "calculus.Identity.entry" in found[claims.SGD_MOMENTUM.name]       # a transform's rule
    assert "rules.effective_sum_gains" in found[claims.EQUICORRELATED_SUM.name]    # a shared helper
    assert "calculus.Optimizer.weight_decay" in found[claims.WEIGHT_DECAY_EQUILIBRIUM.name]   # a descriptor's rule


def test_every_claim_calculus_names_has_its_reader():
    """The optimizer descriptors (Optimizer, Manifold, Assignment), not only the transforms, are scanned."""
    found = readers()
    names = claim_names()
    for label, fn in module_functions(calculus):
        for claim in function_names(fn) & names:
            assert label in found[getattr(claims, claim).name], (label, claim)


def test_the_generated_lean_prints_them():
    text = claims.LINEAR_INIT_FORWARD.lean()
    assert "Read by (generated): primitives.linear.Linear.rule_set.forward" in text


def test_reading_them_needs_no_torch():
    import subprocess
    from pathlib import Path
    code = "import sys; from tensor_engine.claim_readers import readers; readers(); print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parents[1])
    assert (out.returncode, out.stdout.strip()) == (0, "False"), out.stderr
