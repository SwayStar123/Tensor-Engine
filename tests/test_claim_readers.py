"""The claims' "Read by" lines are generated from the engine's registries (`tensor_engine.claim_readers`)."""
import sys

from tensor_engine import claims
from tensor_engine.claim_readers import readers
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
    assert found[claims.LINEAR_INIT_FORWARD.name][0] == "primitives.linear.Linear.forward"
    assert "calculus.Identity.entry" in found[claims.SGD_MOMENTUM.name]       # a transform's rule
    assert "rules.sum_gains" in found[claims.EQUICORRELATED_SUM.name]         # a shared helper


def test_the_generated_lean_prints_them():
    text = claims.LINEAR_INIT_FORWARD.lean()
    assert "Read by (generated): primitives.linear.Linear.forward" in text


def test_reading_them_needs_no_torch():
    import subprocess
    from pathlib import Path
    code = "import sys; from tensor_engine.claim_readers import readers; readers(); print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parents[1])
    assert (out.returncode, out.stdout.strip()) == (0, "False"), out.stderr
