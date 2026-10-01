"""Single source for the engine's primitive claims: the rules use them, the Lean statements are generated
from them (`tensor_engine/claims.py`). These tests keep implementation and formalization from diverging."""
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import pytest

from tensor_engine import Mono, rules
from tensor_engine.claims import (ATTEND_MEAN_PLUS_NOISE, CLAIMS, GENERATED, LINEAR_INIT_FORWARD,
                                  RMS_NORM_OUTPUT, ROPE_ROTATION, SUM_OF_MEAN_PLUS_NOISE, lean_source)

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
    sigma, f, x, k = Mono.of(width="-1/2"), Mono.of(width=1), Mono(), Mono.of(depth=-1)
    (out,) = LINEAR_INIT_FORWARD.exponent(sigma=sigma, fan_in=f, x=x, factor=k)
    assert out == sigma + rules.init_gain(f) + x + k


def _with_terms(claim, terms):
    return claim.__class__(**{**claim.__dict__, "terms": terms})


def _op(graph, kind):
    return next(op for op in graph.ops if op.kind == kind)


class _Ctx:
    """Minimal evaluation context for calling a forward/delta rule directly."""
    assumptions = rules.Assumptions()
    channel = "shared"

    def factor(self, op):
        return Mono()

    def exact(self, op, x):
        return x

    def require_le(self, *args):
        pass

    def emit(self, *args):
        pass


def test_new_claims_drive_their_rules(monkeypatch):
    """The norm, rope and attend rules take their exponents from their claims (no literals of their own)."""
    from tests.models import attention_block, deep_transformer
    graph = deep_transformer(modern=True)
    ctx, F = _Ctx(), Fraction
    n = Mono.of(width=1)
    norm, rope, attend = _op(graph, "norm"), _op(graph, "rope"), _op(attention_block(), "attend")
    gain = rules.ParamScales(Mono.of(width=F(-1, 2)), None)
    assert rules.forward(norm, [n], gain, ctx) == [gain.sigma]
    assert rules.forward(rope, [n], None, ctx) == [n]
    assert rules.delta(rope, [n], [n / 2], None, ctx) == [n / 2]
    keys = attend.attrs["keys"]
    assert keys == Mono.of(seq=1)
    assert rules.forward(attend, [-keys, n], None, ctx) == [n - keys / 2]
    monkeypatch.setattr(rules, "RMS_NORM_OUTPUT", _with_terms(RMS_NORM_OUTPUT, ((("gain", F(2)),),)))
    monkeypatch.setattr(rules, "ROPE_ROTATION", _with_terms(ROPE_ROTATION, ((("x", F(3)),),)))
    monkeypatch.setattr(rules, "ATTEND_MEAN_PLUS_NOISE", _with_terms(
        ATTEND_MEAN_PLUS_NOISE, ((("size", F(1)), ("weight", F(1)), ("mean", F(1))),
                                 (("size", F(3, 4)), ("weight", F(1)), ("noise", F(1))))))
    assert rules.forward(norm, [n], gain, ctx) == [gain.sigma * 2]
    assert rules.forward(rope, [n], None, ctx) == [n * 3]
    assert rules.delta(rope, [n], [n / 2], None, ctx) == [n * F(3, 2)]
    assert rules.forward(attend, [-keys, n], None, ctx) == [n - keys / 4]   # the noise term now dominates


def _lake():
    return shutil.which("lake")


@pytest.mark.skipif(_lake() is None, reason="Lean toolchain (lake) not installed")
def test_lean_proofs_check_against_the_generated_statements():
    """Lean builds the proofs against the current statements; reports which claims are proved sorry-free."""
    build = subprocess.run([_lake(), "build"], cwd=FORMAL, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           encoding="utf-8")
    assert build.returncode == 0, build.stdout[-4000:] + build.stderr[-4000:]
    check = subprocess.run([_lake(), "env", "lean", "TensorEngine/Axioms.lean"], cwd=FORMAL,
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8")
    assert check.returncode == 0, check.stdout[-4000:] + check.stderr[-4000:]
    lines = check.stdout.splitlines()
    for name in CLAIMS:
        for part in ("identity", "scaling"):
            theorem = f"{name}_{part}_holds"
            found = [line for line in lines if f".{theorem}'" in line]
            assert found, f"no proof (even sorry) of {name}_{part} in Proofs.lean"
            assert "sorryAx" not in found[0], f"{theorem} is not fully proved (uses sorry)"
    print(check.stdout)
