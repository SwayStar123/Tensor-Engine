"""Single source for the engine's primitive claims: the rules use them, the Lean statements are generated
from them (`tensor_engine/claims/`). These tests keep implementation and formalization from diverging.

Per area (``-k <Area>`` runs one area's checks, e.g. ``-k Norm``): the generated files are current, every claim
has a proof, and no proof uses `sorry`. Area-specific "the rule computes from the claim" tests live in
``tests/test_claims_<area>.py``."""
import re
import shutil
import subprocess
from fractions import Fraction

import pytest

from tensor_engine import Mono, claims, rules
from tensor_engine.claims import (ATTEND_MEAN_PLUS_NOISE, AREAS, CLAIMS, FORMAL, LINEAR_INIT_FORWARD, RMS_NORM_OUTPUT,
                                  ROPE_ROTATION, SUM_OF_MEAN_PLUS_NOISE)
from tests.patching import patch_claim

GENERATED = claims.generated_files()


@pytest.mark.parametrize("path", sorted(GENERATED), ids=lambda p: p.relative_to(FORMAL).as_posix())
def test_generated_lean_is_current(path):
    assert path.exists() and path.read_text(encoding="utf-8") == GENERATED[path],         f"{path.name} is stale: run `python -m tensor_engine.claims --write` (then re-check the proofs)"


def test_no_stale_generated_files():
    assert not claims.stale_files(), "run `python -m tensor_engine.claims --write` to remove them"


def test_every_claim_states_its_theorems():
    """A claim with an exponent reading (terms) states it in Lean, so its coefficients are proved too."""
    for module in AREAS.values():
        for c in module.CLAIMS:
            assert re.fullmatch(r"[a-z][a-z0-9_]*", c.name), c.name
            if c.terms:
                assert c.lean_scaling is not None, f"{c.name}: terms without a Lean exponent reading"


def test_rules_take_their_coefficients_from_the_claims(monkeypatch):
    """Changing a claim changes the engine: the rules hold no copies of the coefficients."""
    n = Mono.of(width=1)
    assert rules.init_gain(n) == n / 2
    changed = SUM_OF_MEAN_PLUS_NOISE.__class__(**{**SUM_OF_MEAN_PLUS_NOISE.__dict__,
                                                  "terms": ((("size", Fraction(1)), ("mean", Fraction(1))),
                                                            (("size", Fraction(1, 3)), ("noise", Fraction(1))))})
    patch_claim(monkeypatch, rules, "SUM_OF_MEAN_PLUS_NOISE", changed)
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
    patch_claim(monkeypatch, rules, "RMS_NORM_OUTPUT", _with_terms(RMS_NORM_OUTPUT, ((("gain", F(2)),),)))
    patch_claim(monkeypatch, rules, "ROPE_ROTATION", _with_terms(ROPE_ROTATION, ((("x", F(3)),),)))
    patch_claim(monkeypatch, rules, "ATTEND_MEAN_PLUS_NOISE", _with_terms(
        ATTEND_MEAN_PLUS_NOISE, ((("size", F(1)), ("weight", F(1)), ("mean", F(1))),
                                 (("size", F(3, 4)), ("weight", F(1)), ("noise", F(1))))))
    assert rules.forward(norm, [n], gain, ctx) == [gain.sigma * 2]
    assert rules.forward(rope, [n], None, ctx) == [n * 3]
    assert rules.delta(rope, [n], [n / 2], None, ctx) == [n * F(3, 2)]
    assert rules.forward(attend, [-keys, n], None, ctx) == [n - keys / 4]   # the noise term now dominates


def _lake():
    return shutil.which("lake")


_AXIOMS_LINE = re.compile(r"'TensorEngine\.([\w.]+)' (depends on axioms: \[[^\]]*\]|does not depend on any axioms)")


def _axioms(output: str) -> dict[str, str]:
    return {m.group(1): m.group(2) for m in _AXIOMS_LINE.finditer(output)}


def _run(*args):
    return subprocess.run([_lake(), *args], cwd=FORMAL, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                          encoding="utf-8")


@pytest.mark.skipif(_lake() is None, reason="Lean toolchain (lake) not installed")
@pytest.mark.parametrize("area", list(AREAS))
def test_lean_proofs_check_against_the_generated_statements(area):
    """Lean builds the area's proofs against its current statements; every claim is proved without `sorry`
    (and so are the area's extra theorems, e.g. bridge lemmas)."""
    module = f"TensorEngine.Axioms.{area}"
    build = _run("build", module)
    assert build.returncode == 0, build.stdout[-4000:] + build.stderr[-4000:]
    found = _axioms(build.stdout)
    wanted = claims.theorems(area)
    if not all(t in found for t in wanted):      # Lake did not replay the messages: elaborate the file again
        check = _run("env", "lean", f"TensorEngine/Axioms/{area}.lean")
        assert check.returncode == 0, check.stdout[-4000:] + check.stderr[-4000:]
        found = _axioms(check.stdout)
    for theorem in wanted:
        assert theorem in found, f"no proof (even sorry) of {theorem} in Proofs/{area}.lean"
        assert "sorryAx" not in found[theorem], f"{theorem} is not fully proved (uses sorry)"
    print("\n".join(f"{t}: {found[t]}" for t in wanted))


@pytest.mark.skipif(_lake() is None, reason="Lean toolchain (lake) not installed")
def test_lake_build_everything():
    """The whole Lean package (every area, the root and the primcheck executables) builds."""
    build = _run("build")
    assert build.returncode == 0, build.stdout[-4000:] + build.stderr[-4000:]
