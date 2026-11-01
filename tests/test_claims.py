"""Single source for the engine's primitive claims: the rules use them, the Lean statements are generated
from them (`tensor_engine/claims/`). These tests keep implementation and formalization from diverging.

Per area (``-k <Area>`` runs one area's checks, e.g. ``-k Norm``): the generated files are current, every claim
has a proof, and every proof uses only the standard axioms (no `sorry`). Area-specific "the rule computes from the
claim" tests live in ``tests/test_claims_<area>.py``."""
import os
import re
from fractions import Fraction
from dataclasses import replace
from pathlib import Path

import pytest

from tensor_engine import Mono, claims, rules
from tensor_engine.assumptions import Stated
from tensor_engine.claims import (ATTEND_MEAN_PLUS_NOISE, AREAS, CLAIMS, FORMAL, LINEAR_INIT_FORWARD, RMS_NORM_OUTPUT,
                                  ROPE_ROTATION, SUM_OF_MEAN_PLUS_NOISE)
from tests.lean_runner import LAKE, failure, lake, lean_file, requires_lean
from tests.patching import patch_claim
from tools.lean_import_closure import reachable_project_modules

GENERATED = claims.generated_files()
REPO = Path(__file__).parents[1]


def test_removed_schedule_vocabulary_is_absent():
    removed = tuple("".join(parts) for parts in (
        ("Domi", "nance"), ("fixed", "_dominant_"), ("SDE", "_NORMALISER"), ("SDE", "_LEARNING_RATE")))
    roots = ("tensor_engine", "tests", "tools", "experiments", "docs")
    for root in roots:
        for path in (REPO / root).rglob("*"):
            if not path.is_file() or "tests/golden" in path.as_posix() or path == REPO / "docs/findings_log.md":
                continue
            try:
                content = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for word in removed:
                assert word not in content, f"removed vocabulary {word!r} remains in {path.relative_to(REPO)}"


@pytest.mark.parametrize("path", sorted(GENERATED), ids=lambda p: p.relative_to(FORMAL).as_posix())
def test_generated_lean_is_current(path):
    assert path.exists() and path.read_text(encoding="utf-8") == GENERATED[path],         f"{path.name} is stale: run `python -m tensor_engine.claims --write` (then re-check the proofs)"


def test_no_stale_generated_files():
    assert not claims.stale_files(), "run `python -m tensor_engine.claims --write` to remove them"


def test_no_references_to_deleted_torch_preconditioners():
    """Claims and supporting prose name the transform method that the shipped optimizer executes."""
    names = "adam|lion|muon|sgd|shampoo|soap|inverse_root|moments|statistics|balanced|balance|EXECUTORS"
    stale = re.compile(
        rf"torch_precond(?:\.py)?\._?(?:{names})|torch_precond\.py `_(?:adam|lion|muon|sgd)`|"
        r"shipped `_(?:adam|lion|muon|sgd)`"
    )

    def sources(root):
        for directory, subdirectories, files in os.walk(REPO / root):
            subdirectories[:] = [d for d in subdirectories if d != ".lake"]  # Mathlib and build outputs, not ours
            yield from (Path(directory, f) for f in files)

    paths = (
        path
        for root in ("tensor_engine", "tests", "formal", "docs", "experiments")
        for path in sources(root)
        if path.suffix in {".py", ".lean", ".md"} and "tests/golden" not in path.as_posix()
    )
    found = [f"{path.relative_to(REPO)}: {match.group()}" for path in paths
             if (match := stale.search(path.read_text(encoding="utf-8")))]
    assert not found, "deleted torch_precond references:\n" + "\n".join(found)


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


def test_equal_claims_restrict_to_their_own_regime_entails_and_terms():
    inner = Stated("inner", "an included assumption")
    first, second = (replace(LINEAR_INIT_FORWARD, regime=Stated("regime", "same statement", entails=entails))
                     for entails in ((), (inner,)))
    assert first == second and first.regime.entails != second.regime.entails
    for claim in (first, second):
        assert claim.restricted((0,)).regime.entails == claim.regime.entails
    one, other = (replace(LINEAR_INIT_FORWARD, terms=((("x", coef),),)) for coef in (1, Fraction(1)))
    assert one == other and repr(one.terms) != repr(other.terms)
    for claim in (one, other):
        assert repr(claim.restricted((0,)).terms) == repr(claim.terms)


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

    def saturate(self, op, x, cap):
        return x.min(cap)

    def require_le(self, *args):
        pass

    def regime(self, *args):
        pass

    def emit(self, *args):
        pass


def test_new_claims_drive_their_rules(monkeypatch):
    """The norm, rope and attend rules take their exponents from their claims (no literals of their own)."""
    from tensor_engine.model_zoo.models import attention_block, deep_transformer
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


# ----- the Lean checks --------------------------------------------------------------------------------------------
#
# A proof is accepted when every theorem the area states depends on no axioms beyond Lean's three standard ones.
# `sorryAx` (an unfinished proof), `Lean.ofReduceBool` (`native_decide`) and any `axiom` declaration are all outside
# that set.

ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
_AXIOMS_LINE = re.compile(
    r"'TensorEngine\.([\w.]+)' (?:depends on axioms: \[([^\]]*)\]|does not depend on any axioms)")
_SORRY_WARNING = re.compile(r"declaration uses [`'‘’]?sorry")


def _axioms(output: str) -> dict[str, frozenset[str]]:
    """Theorem name (without the namespace) -> the axioms Lean's `#print axioms` reports for it."""
    return {m.group(1): frozenset(a.strip() for a in (m.group(2) or "").split(",") if a.strip())
            for m in _AXIOMS_LINE.finditer(output)}


def _check_axioms(theorem: str, axioms: frozenset[str]) -> None:
    assert "sorryAx" not in axioms, f"{theorem} is not fully proved (uses sorry)"
    assert axioms <= ALLOWED_AXIOMS, \
        f"{theorem} depends on axioms outside {sorted(ALLOWED_AXIOMS)}: {sorted(axioms - ALLOWED_AXIOMS)}"


@pytest.fixture(scope="session")
def full_build():
    """One `lake build` of the whole package, shared by the axiom scan and the sorry check (lake's start-up costs ~5 s
    a call); lake prints the messages of up-to-date modules too."""
    return None if LAKE is None else lake("build")


@pytest.fixture(scope="session")
def axiom_scan(full_build):
    """The build and the axiom lines it printed."""
    return full_build, _axioms(full_build.stdout)


@requires_lean
@pytest.mark.parametrize("area", list(AREAS))
def test_lean_proofs_check_against_the_generated_statements(area, axiom_scan):
    """Lean builds the area's proofs against its current statements; every claim is proved without `sorry` and from
    the standard axioms only (and so are the area's extra theorems, e.g. bridge lemmas)."""
    batch, found = axiom_scan
    if batch.returncode != 0:         # something failed to build: build this area alone, so the failing area is named
        build = lake("build", f"TensorEngine.Axioms.{area}")
        assert build.returncode == 0, failure(build)
        found = _axioms(build.stdout)
    wanted = claims.theorems(area)
    if not all(t in found for t in wanted):      # Lake did not replay the messages: elaborate the file again
        check = lean_file(f"TensorEngine/Axioms/{area}.lean")
        assert check.returncode == 0, failure(check)
        found = _axioms(check.stdout)
    for theorem in wanted:
        assert theorem in found, f"no proof (even sorry) of {theorem} in Proofs/{area}.lean"
        _check_axioms(theorem, found[theorem])
    print("\n".join(f"{t}: {sorted(found[t])}" for t in wanted))


@requires_lean
def test_lake_build_everything(full_build):
    """The whole Lean package (every area, the root and the primcheck executables) builds, and no declaration in it
    uses `sorry` (lake replays the warning of an up-to-date module)."""
    build = full_build
    assert build.returncode == 0, failure(build)
    warnings = [line for line in (build.stdout + build.stderr).splitlines() if _SORRY_WARNING.search(line)]
    assert not warnings, "declarations that use sorry:\n" + "\n".join(warnings[:20])


def test_axiom_scan_parses_lean_output():
    """The scan's reading of `#print axioms` output, and what it refuses."""
    out = ("info: A.lean:3:0: 'TensorEngine.a' depends on axioms: [propext, Classical.choice, Quot.sound]\n"
           "info: A.lean:4:0: 'TensorEngine.b' does not depend on any axioms\n"
           "info: A.lean:5:0: 'TensorEngine.c' depends on axioms: [propext, Lean.ofReduceBool]\n"
           "info: A.lean:6:0: 'TensorEngine.d' depends on axioms: [sorryAx]\n"
           "info: A.lean:7:0: 'TensorEngine.e.f' depends on axioms: [myAxiom, propext]\n")
    found = _axioms(out)
    assert found == {"a": ALLOWED_AXIOMS, "b": frozenset(), "c": frozenset({"propext", "Lean.ofReduceBool"}),
                     "d": frozenset({"sorryAx"}), "e.f": frozenset({"myAxiom", "propext"})}
    _check_axioms("a", found["a"])
    _check_axioms("b", found["b"])
    for name, message in (("c", "Lean.ofReduceBool"), ("d", "uses sorry"), ("e.f", "myAxiom")):
        with pytest.raises(AssertionError, match=message):
            _check_axioms(name, found[name])
    assert _SORRY_WARNING.search("warning: TensorEngine/X.lean:1:8: declaration uses `sorry`")
    assert _SORRY_WARNING.search("warning: X.lean:1:8: declaration uses 'sorry'")


# ----- every Lean file is built ------------------------------------------------------------------------------------
#
# `lake build` compiles what the roots of the lakefile import. A file nothing imports is never compiled (and its
# theorems are never axiom-scanned), so it can rot unnoticed: every file under formal/TensorEngine must be reachable
# from a lake root.

def _reachable_lean_modules() -> set[str]:
    """The project modules the lake roots import, transitively (imports of Mathlib and core have no file here)."""
    return reachable_project_modules(FORMAL)


def test_every_lean_file_is_reachable_from_a_lake_root():
    files = {p.relative_to(FORMAL).with_suffix("").as_posix().replace("/", ".")
             for p in (FORMAL / "TensorEngine").rglob("*.lean")}
    reachable = _reachable_lean_modules()
    assert {"TensorEngine", "TensorEngine.Axioms.Sums", "TensorEngine.Rules.Protocol"} <= reachable   # the walk works
    orphans = files - reachable
    assert not orphans, f"Lean files nothing imports (lake never compiles them): {sorted(orphans)}"
