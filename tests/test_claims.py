"""Single source for the engine's primitive claims: the rules use them, the Lean statements are generated
from them (`tensor_engine/claims.py`). These tests keep implementation and formalization from diverging."""
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import pytest

from tensor_engine import Mono, rules
from tensor_engine.claims import CLAIMS, GENERATED, LINEAR_INIT_FORWARD, SUM_OF_MEAN_PLUS_NOISE, lean_source

FORMAL = GENERATED.parent.parent


def test_generated_lean_is_current():
    assert GENERATED.read_text(encoding="utf-8") == lean_source(), \
        "claims changed: run `python -m tensor_engine.claims --write` (then re-check the proofs)"


def test_rules_take_their_coefficients_from_the_claims(monkeypatch):
    """Changing a claim changes the engine: the rules hold no copies of the coefficients."""
    n = Mono.of(width=1)
    assert rules.init_gain(n) == n / 2
    changed = SUM_OF_MEAN_PLUS_NOISE.__class__(**{**SUM_OF_MEAN_PLUS_NOISE.__dict__,
                                                  "terms": ((("size", Fraction(1)), ("mean", Fraction(1))),
                                                            (("size", Fraction(1, 3)), ("noise", Fraction(1))))})
    monkeypatch.setattr(rules, "SUM_OF_MEAN_PLUS_NOISE", changed)
    assert rules.init_gain(n) == n / 3


def test_claim_exponents_match_the_rules():
    sigma, f, x = Mono.of(width="-1/2"), Mono.of(width=1), Mono()
    (out,) = LINEAR_INIT_FORWARD.exponent(sigma=sigma, fan_in=f, x=x)
    assert out == sigma + rules.init_gain(f) + x


def _lake():
    return shutil.which("lake")


@pytest.mark.skipif(_lake() is None, reason="Lean toolchain (lake) not installed")
def test_lean_proofs_check_against_the_generated_statements():
    """Lean builds the proofs against the current statements; reports which claims are proved sorry-free."""
    build = subprocess.run([_lake(), "build"], cwd=FORMAL, capture_output=True, text=True, encoding="utf-8")
    assert build.returncode == 0, build.stdout[-4000:] + build.stderr[-4000:]
    check = subprocess.run([_lake(), "env", "lean", "TensorEngine/Axioms.lean"], cwd=FORMAL,
                           capture_output=True, text=True, encoding="utf-8")
    assert check.returncode == 0, check.stdout[-4000:] + check.stderr[-4000:]
    lines = check.stdout.splitlines()
    for name in CLAIMS:
        for part in ("identity", "scaling"):
            theorem = f"{name}_{part}_holds"
            found = [line for line in lines if f".{theorem}'" in line]
            assert found, f"no proof (even sorry) of {name}_{part} in Proofs.lean"
            assert "sorryAx" not in found[0], f"{theorem} is not fully proved (uses sorry)"
    print(check.stdout)
