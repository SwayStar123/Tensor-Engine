"""Single source for the engine's primitive claims: the rules use them, the Lean statements are generated
from them (`tensor_engine/claims/`). These tests keep implementation and formalization from diverging.

Per area (``-k <Area>`` runs one area's checks, e.g. ``-k Norm``): the generated files are current, every claim
has a proof, and every proof uses only the standard axioms (no `sorry`). Area-specific "the rule computes from the
claim" tests live in ``tests/test_claims_<area>.py``."""
import functools
import importlib
import os
import pkgutil
import re
import tomllib
from fractions import Fraction
from dataclasses import replace
from pathlib import Path

import pytest

import tensor_engine
from tensor_engine import Mono, claims, rules
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.assumptions import ATTAINED_STEP_MAGNITUDE
from tensor_engine.claims import (ATTEND_MEAN_PLUS_NOISE, AREAS, CLAIMS, DEFAULT_LIBRARY, FORMAL, LINEAR_INIT_FORWARD,
                                  RMS_NORM_OUTPUT, ROPE_ROTATION, SUM_OF_MEAN_PLUS_NOISE)
from tensor_engine.claims import sides
from tensor_engine.claims.core import DRAW_INDEPENDENT_HISTORY, GRADIENT_INDEPENDENCE, History
from tensor_engine.claims.kinds import KINDS
from tests.lean_runner import ALLOWED_AXIOMS, failure, lake, lean_file, requires_lean
from tests.patching import patch_claim
from tools import formalization_map as fm
from tools.lean_import_closure import reachable_project_modules

GENERATED = claims.generated_files()
REPO = Path(__file__).parents[1]


REMOVED_VOCABULARY = tuple("".join(parts) for parts in (
    ("Domi", "nance"), ("fixed", "_dominant_"), ("SDE", "_NORMALISER"), ("SDE", "_LEARNING_RATE")))


def removed_vocabulary_in(root: Path, skip: Path | None = None) -> list[str]:
    """`root`'s text files (but `skip` and the goldens) holding removed vocabulary, with the word."""
    found = []
    for path in root.rglob("*"):
        if not path.is_file() or "tests/golden" in path.as_posix() or path == skip:
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        found += [f"{path.relative_to(root.parent)}: {word}" for word in REMOVED_VOCABULARY if word in content]
    return found


def test_removed_schedule_vocabulary_is_absent():
    assert not [hit for root in ("tensor_engine", "tests", "tools", "experiments")
                for hit in removed_vocabulary_in(REPO / root)]


@pytest.mark.generated("claims")
@pytest.mark.parametrize("path", sorted(GENERATED), ids=lambda p: p.relative_to(FORMAL).as_posix())
def test_generated_lean_is_current(path):
    assert path.exists() and path.read_text(encoding="utf-8") == GENERATED[path],         f"{path.name} is stale: run `python -m tensor_engine.claims --write` (then re-check the proofs)"


def test_generated_layer_norm_backward_states_only_the_centred_share():
    claim = claims.positivity.LAYER_NORM_BACKWARD_LOWER_INIT
    assert "span{1, z}" in claim.statement
    assert "`bounded centred share`" in claim.statement
    assert "`bounded radial share`" not in claim.statement
    generated = (FORMAL / "TensorEngine/Generated/Positivity.lean").read_text(encoding="utf-8")
    assert claim.lean() in generated, "run `python -m tensor_engine.claims --write`"


@pytest.mark.generated("claims")
def test_no_stale_generated_files():
    assert not claims.stale_files(), "run `python -m tensor_engine.claims --write` to remove them"


def test_no_references_to_deleted_torch_preconditioners():
    """Claims and supporting prose name the transform method that the shipped optimizer executes."""
    names = "adam|lion|muon|sgd|shampoo|soap|inverse_root|moments|statistics|balanced|balance|EXECUTORS"
    stale = re.compile(
        rf"torch_precond(?:\.py)?(?:\.|::)_?(?:{names})|torch_precond\.py `_(?:adam|lion|muon|sgd)`|"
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
    """A claim with an exponent reading (terms) states it in Lean, so its coefficients are proved too; each fact a rule
    reads is a Lean statement of its own (`<claim>_<fact>`)."""
    for module in AREAS.values():
        for c in module.CLAIMS:
            assert re.fullmatch(r"[a-z][a-z0-9_]*", c.name), c.name
            for fact in c.facts:
                assert re.fullmatch(r"[a-z][a-z0-9_]*", fact) and fact not in ("identity", "scaling"), (c.name, fact)
                assert f"def {c.name}_{fact} : Prop" in c.lean() and f"{c.name}_{fact}_holds" in c.theorems()
            if c.terms:
                assert c.lean_scaling is not None, f"{c.name}: terms without a Lean exponent reading"


_MARKERS = (   # (statement text, the declaration it requires)
    (re.compile(r"GRADIENT INDEPENDENCE"), lambda c: GRADIENT_INDEPENDENCE in c.conditional_on),
    (re.compile(r"not a theorem about real training", re.I), lambda c: DRAW_INDEPENDENT_HISTORY in c.conditional_on),
    (re.compile(r"\b(?:training history zero|zero training history|training history is trivial)\b", re.I),
     lambda c: c.witness is History.ZERO),
    (re.compile(r"\bhistor(?:y is|ies are) deterministic\b|\bconstant-gradient\b", re.I),
     lambda c: c.witness is History.DRAW_INDEPENDENT))
def test_conditional_claims_declare_it():
    """A claim whose statement carries a conditionality marker declares it in `conditional_on` / `witness`."""
    undeclared, fired = [], set()
    for c in CLAIMS.values():
        for i, (marker, declared) in enumerate(_MARKERS):
            if marker.search(c.statement):
                fired.add(i)
                if not declared(c):
                    undeclared.append((c.name, marker.pattern))
    assert undeclared == []
    assert fired == set(range(len(_MARKERS)))     # every pattern still matches a claim


def test_the_kinds_table_lists_exactly_the_marked_statements():
    """`kinds.KINDS` (Lean's verdict, `tools/claim_kinds.py`) covers each marked statement once and nothing else:
    `#check_credits` then checks every credited side against Lean, so a hand-set kind cannot reach the credit table."""
    marked = {f"{c.name}_{part}" for c in CLAIMS.values() if c.library == claims.DEFAULT_LIBRARY
              for part, text in (("identity", c.lean_identity), ("lower", c.lower.lean if c.lower else ""))
              if sides.OPEN in text}
    assert set(KINDS) == marked


def test_every_credited_claim_derives_its_credited_sides():
    """`claim_kinds.refused`: no credited claim pins no side, contradicts its one-sided `terms_kind`, or has a lower
    statement that does not derive lower (the generator refuses to write such a table)."""
    from tools.claim_kinds import refused
    assert refused(KINDS) == []


_SHAPES = {     # a marked statement (in namespace TensorEngine, `x y : ℝ`) -> the side `#print_sides` derives
    "x ^ 2 + y ^ 2 = Pinned.read ((x + y) ^ 2 - 2 * x * y)": "exact",        # equal to a posynomial
    "∀ (h : 0 < x ^ 2 + y ^ 2), x ^ 2 + y ^ 2 ≤ Pinned.read (3 * x ^ 2 + y ^ 2) ∧ "
    "Pinned.read (3 * x ^ 2 + y ^ 2) ≤ 3 * (x ^ 2 + y ^ 2)": "exact",        # both sides, one order, one context
    "∃ l u : ℝ, 0 < l ∧ 0 < u ∧ ∀ z : ℝ, ∀ (h : 0 < z ^ 2), "
    "l * z ^ 2 ≤ Pinned.read (2 * z ^ 2) ∧ Pinned.read (2 * z ^ 2) ≤ u * z ^ 2": "exact",  # witness constants
    "∃ T : ℝ, 0 < T ∧ ∀ t : ℝ, T ≤ t → t ≤ Pinned.read (t + x ^ 2)": "lower",  # a threshold on a positive witness
    "∀ (f : ℕ → ℝ) (h : ∀ k, 0 < f k), f 1 ≤ Pinned.read (f 1 + x ^ 2)": "lower",   # a quantified hypothesis
    "∀ (M : ℝ) (h : 0 < M) (z : ℝ), M * z ^ 2 ≤ Pinned.read (2 * z ^ 2) ∧ "
    "Pinned.read (2 * z ^ 2) ≤ (M + 1) * z ^ 2": "exact",    # a positive parameter bound before the quantity
    "∀ (h : 0 < y), y ≤ Pinned.read (x ^ 2 + y)": "lower",
    "Pinned.read (x * y + 0 * y) = x * y - 0 * y": "upper",  # planted: a signed split bounds above only
    "Pinned.read |x - y| = |y - x|": "upper",                # planted: an atom of a difference is no posynomial
    "max 1 (x ^ 2) ≤ Pinned.read (x ^ 2 + y ^ 2 + 1) ∧ Pinned.read (x ^ 2 + y ^ 2 + 1) ≤ 1 + x ^ 2": "exact",  # planted
    "1 + x ^ 2 ≤ Pinned.read (x ^ 2 + y ^ 2 + 1) ∧ Pinned.read (x ^ 2 + y ^ 2 + 1) ≤ max 1 (x ^ 2)": "upper",  # planted
    "∀ (h : 0 ≤ x), Pinned.read (x * y + x - x) = x * y + x": "upper",  # planted: a sum of signed monomials
    "∀ (M : ℝ) (h : 0 < M), M * x ^ 2 ≤ Pinned.read (2 * x ^ 2) ∧ "
    "Pinned.read (2 * x ^ 2) ≤ (M + 1) * x ^ 2": "upper",    # planted: a parameter bound after the quantity's variables
    "∀ (h : 0 < y), y ≤ Pinned.read (y + x ^ 2) ∧ Pinned.read (y + x ^ 2) ≤ x": "upper",  # planted: orders differ
    "∀ (N : ℕ) (h : 0 < y), y ≤ Pinned.read ((N : ℝ) * y + y) ∧ Pinned.read ((N : ℝ) * y + y) ≤ (N + 1) * y": "upper",
    "(∀ z : ℝ, z ≤ 0 → 1 ≤ Pinned.read (y ^ 2 + 1)) ∧ ∀ z : ℝ, 0 < z → Pinned.read (y ^ 2 + 1) ≤ 2": "upper",  # planted:
    # bounds under different hypotheses do not pair
    "∃ u : ℝ, Pinned.read (x ^ 2) ≤ u": "upper",             # an upper bound under an ∃ on a quantity free of it
    "0 ≤ Pinned.read (x ^ 2)": "none",                       # planted: bounded below by zero
    "∀ (h : 0 < y), 0 * y ≤ Pinned.read (y + y)": "none",    # planted: a product with zero
    "min y 0 ≤ Pinned.read (y ^ 2)": "none",                 # planted: a minimum
    "∀ (h : 0 ≤ y), y ≤ Pinned.read (y + x ^ 2)": "none",    # planted: only nonnegative
    "Pinned.read |x| = |x|": "none",                         # planted: bounded by itself
    "∃ z : ℝ, Pinned.read (z ^ 2) ≤ x ^ 2": "none",          # planted: a witness bounds nothing above
    "∃ n : ℕ, 1 ≤ Pinned.read ((n : ℝ) + x ^ 2)": "none",    # planted: nor below
    "∃ l : ℝ, 0 ≤ l ∧ ∀ (h : 0 < x ^ 2), l * x ^ 2 ≤ Pinned.read (2 * x ^ 2)": "none",  # planted: a witness may be zero
    "∀ (f : ℕ → ℝ) (h : ∀ k, k ≠ 1 → 0 < f k), f 1 ≤ Pinned.read (f 1 + x ^ 2)": "none",  # planted: a premise
    "let f := fun a b : ℝ => a - b; Pinned.read (x - y) = f x y": "none",  # planted: a let is substituted
    "∃ l u : ℝ, 0 < l ∧ 0 < u ∧ ∀ (h : 0 < x ^ 2), "
    "l * x ^ 2 ≤ Pinned.read (2 * x ^ 2) ∧ Pinned.read (2 * x ^ 2) ≤ u * x ^ 2": "upper",  # planted: witnesses after x
    "∀ n : ℝ, 0 < n → ∃ C c : ℝ, 0 < C ∧ 0 < c ∧ ∀ z : ℝ, Pinned.read (n ^ 2 * z ^ 2) ≤ C * (n * z ^ 2) ∧ "
    "c * (n * z ^ 2) ≤ Pinned.read (n ^ 2 * z ^ 2)": "upper",    # planted: C = c = n absorbs the scale of n
    "∃ c : ℝ, ∀ z : ℝ, 0 < c → c ≤ Pinned.read (z ^ 2)": "none",  # planted: a premise on a witness (c = -1)
    "∃ f : ℝ → ℝ, ∀ z : ℝ, f z ≤ Pinned.read (z ^ 2) ∧ Pinned.read (z ^ 2) ≤ f z": "upper",  # planted: a witness factor
    "Pinned.read (x * 0) = 0 * y": "upper",                  # planted: zero is no input monomial
    "Pinned.read (x * 0) = Finset.sum (∅ : Finset ℕ) fun _ => y ^ 2": "upper",  # planted: a sum may be empty
    "∀ n : ℝ, 0 < n → ∃ C c : ℝ, 0 < C ∧ 0 < c ∧ ∀ z : ℝ, Pinned.read (n ^ 2 * z ^ 2) ≤ C * z ^ 2 ∧ "
    "c * z ^ 2 ≤ Pinned.read (n ^ 2 * z ^ 2)": "upper",       # planted: C = c = n ^ 2 absorbs a scale no factor shows
    "∀ n : ℝ, 0 < n → ∃ C : ℝ, 0 < C ∧ Pinned.read (n ^ 2) = C": "upper",  # planted: C = n ^ 2
    "∃ (c : ℝ) (h : 0 < c), ∀ z : ℝ, 0 < z → c * z ≤ Pinned.read (2 * z)": "lower",  # an ∃-bound proof signs c
    "∃ T : ℝ, 0 < T ∧ ∀ t : ℝ, 0 < t → t ≤ T → t ≤ Pinned.read (t + x ^ 2)": "lower",  # a threshold below T
    "∃ T : ℝ, T < 0 ∧ ∀ t : ℝ, 0 < t → t ≤ T → Pinned.read (2 * t) = t": "none",  # planted: no such t
    "∃ c : ℝ, ∀ z : ℝ, 0 < c → Pinned.read (z ^ 2) = z * z": "none",  # planted: vacuous at c = -1
    "∃ S : Set ℝ, ∀ z ∈ S, Pinned.read (z ^ 2) = z * z": "none",       # planted: vacuous at S = ∅
    "∃ f : ℝ → ℝ, ∀ z w : ℝ, w = f z → w ≤ Pinned.read (z ^ 2) ∧ Pinned.read (z ^ 2) ≤ w": "none",  # planted: an alias
    "∃ T : ℝ, 0 < T ∧ ∀ t : ℝ, 1 ≤ t → t ≤ T → Pinned.read (2 * t) = t": "none",  # planted: empty at T = 1 / 2
    "∃ T : ℝ, ∀ t : ℝ, T ≤ t → t ≤ 1 → Pinned.read (2 * t) = t": "none",           # planted: empty at T = 2
    "∃ T : WithTop ℝ, ∀ t : WithTop ℝ, T < t → Pinned.read (t + t) = t": "none",   # planted: empty at T = ⊤
    "∃ (α : Type) (_ : Preorder α), Filter.Eventually (fun _ : α => Pinned.read (x ^ 2) = x * x) Filter.atTop":
        "none",                                               # planted: vacuous on an empty α
    "∀ n : ℝ, 0 < n → ∃ C : ℝ, 0 < C ∧ ∀ m : ℝ, m = n → Pinned.read (m ^ 2) = C": "upper",  # planted: an alias of n
    **{f"∀ n : ℝ, 0 < n → ∃ C : ℝ, 0 < C ∧ ∀ m : ℝ, {alias} → Pinned.read (m ^ 2) = C": "upper"   # planted: aliases
       for alias in ("m - n = 0", "2 * m = 2 * n", "m ∈ Set.Icc n n", "|m - n| ≤ 0")},   # by co-occurrence
    "Filter.Eventually (fun t : ℝ => t ≤ 1 → Pinned.read (t ^ 2) = 1) Filter.atTop": "none",  # planted: t is capped
    **{f"∃ T : ℝ, ∀ t : ℝ, {first} → {second} → Pinned.read (t ^ 2) = 1": "none"   # planted: empty at T = 2
       for cap in ("|t| ≤ 1", "t ^ 2 ≤ 1", "t + 0 ≤ 1", "t ∈ Set.Icc 0 1")
       for first, second in (("T ≤ t", cap), (cap, "T ≤ t"))},
    "∃ T : ℝ, ∀ t : ℝ, (if t ≤ 1 then T ≤ t else T ≤ -t) → Pinned.read (t ^ 2) = 1": "none",  # planted: empty at T = 2
    "Pinned.read (x * 0) ≤ 0 * y ∧ 0 * y ≤ Pinned.read (x * 0)": "upper",  # planted: pairing checks the form
    "Pinned.read (x - x) ≤ 0 ∧ 0 ≤ Pinned.read (x - x)": "upper",           # planted
    "Pinned.read (x * y + 0 * y) ≤ x * y - 0 * y ∧ x * y - 0 * y ≤ Pinned.read (x * y + 0 * y)": "upper",  # planted
    "Pinned.read (x * 0) = Finset.sum (Finset.Icc 2 1) fun k : ℕ => (k : ℝ) * y ^ 2": "upper",  # planted: empty
    "Pinned.read (x * 0) = ∫ t : ℝ, t ^ 2 + y ^ 2": "upper",               # planted: not integrable, so zero
    "Pinned.read (x * 0) = Real.sqrt (-(y ^ 2))": "upper",                 # planted: the root of a negative is zero
    "Pinned.read (Real.sqrt (x ^ 2 + y ^ 2) * 1) = Real.sqrt (x ^ 2 + y ^ 2)": "exact",  # a root of a posynomial
    "∀ n : ℝ, 0 < n → ∃ C : ℝ, 0 < C ∧ ∀ m : ℝ, PLift (m = n) → Pinned.read (m ^ 2) = C": "upper",  # planted: a data
    # binder aliases
    "y ≤ 1 → ∃ T : ℝ, ∀ t : ℝ, T ≤ min t y → Pinned.read (2 * t) = t": "none",   # planted: empty at T = 2
    "∃ T : ℝ, ∀ t : ℝ, T ≤ t - t → Pinned.read (2 * t) = t": "none",             # planted: empty at T = 1
    "∃ T : ℝ, ∀ t : ℝ, 0 < t → T ≤ -t → Pinned.read (2 * t) = t": "none",        # planted: empty at T = 0
    "∃ T : ℕ, 0 < T ∧ ∀ n : ℕ, 0 < n → n < T → Pinned.read (2 * x) = x": "none",  # planted: empty at T = 1
    "∃ N : ℕ, ∀ n : ℕ → ℕ, N ≤ n 0 → 1 + (n 0 : ℝ) ≤ Pinned.read (1 + (n 0 : ℝ) + x ^ 2)": "lower",  # applied
    "Filter.Eventually (fun _ : Fin 3 => Pinned.read (x ^ 2) = x * x) Filter.atTop": "none",  # planted: a maximum
    "Pinned.read (x * 0) = ((3 : Fin 3) : ℝ) * y ^ 2": "upper",               # planted: a numeral's value wraps to 0
    "∀ p : ℝ × ℝ, Pinned.read (p.2 ^ 2 * 1) = p.2 ^ 2": "exact",               # a projection of an input
    "Pinned.read ((x * Real.sqrt (y ^ 2 + 1)) ^ 2 * 1) = (x * Real.sqrt (y ^ 2 + 1)) ^ 2": "exact",  # a signed square
    **{f"∀ s : ℝ, {h}∃ l u : ℝ, 0 < l ∧ 0 < u ∧ ∀ z : ℝ, (0 < s → 0 < z) → "
       "l * z ^ 2 ≤ Pinned.read (2 * z ^ 2) ∧ Pinned.read (2 * z ^ 2) ≤ u * z ^ 2": side   # s a setting only on finitely
       for h, side in (("(s = 1 ∨ s = -1) → ", "exact"), ("", "upper"), ("(s = 1 ∨ s = x) → ", "upper"))},  # many values
    **{f"∀ c : {ty}, ∃ l u : ℝ, 0 < l ∧ 0 < u ∧ ∀ z : ℝ, (c = {v} → 0 < z) → "
       "l * z ^ 2 ≤ Pinned.read (2 * z ^ 2) ∧ Pinned.read (2 * z ^ 2) ≤ u * z ^ 2": side   # a non-numeric c is a setting
       for ty, v, side in (("Except String Unit", ".ok ()", "exact"), ("ℕ", "0", "upper"))},
    "∀ n : ℝ, 0 < n → ∃ C : ℝ, 0 < C ∧ ∀ (c : Except String Unit) (m : ℝ), (c = .ok () → m = n) → "
    "Pinned.read (m ^ 2) = C": "upper",
    # planted: a setting stops only its own premises' aliases
}

_PINNED = "Pinned.setting \"scalar chart law\" (MeasureTheory.Measure ℝ)"
_PIN_SHAPE = ("∀ p : ℝ, 0 < p → ∃ l u : ℝ, 0 < l ∧ 0 < u ∧ ∀ (z : ℝ) (μ : {}), 0 < z → p ≤ μ.real Set.univ → "
              "l * z ^ 2 ≤ Pinned.read (μ.real Set.univ * z ^ 2) ∧ Pinned.read (μ.real Set.univ * z ^ 2) ≤ u * z ^ 2")
_PINS = {     # (claim, marked statement): side, or the refusal; the claim's readings rest on `scalar chart law`
    ("chart_transfer", _PIN_SHAPE.format(_PINNED)): "exact",           # the law, so p, tied through it, is fixed
    ("chart_transfer", _PIN_SHAPE.format("MeasureTheory.Measure ℝ")): "upper",   # planted: unpinned, p may scale
    ("chart_transfer", _PIN_SHAPE.format(_PINNED.replace("scalar chart law", "orthogonal addends"))):   # planted
        "μ is pinned by orthogonal addends, which the readings of chart_transfer do not rest on",
    ("act_relu_change", _PIN_SHAPE.format(_PINNED)):            # planted: another claim's premise
        "μ is pinned by scalar chart law, which the readings of act_relu_change do not rest on",
    ("chart_transfer", _PIN_SHAPE.replace("∀ p : ℝ", "∀ p : Pinned.setting \"scalar chart law\" ℝ")
     .format("MeasureTheory.Measure ℝ")): "p is pinned by scalar chart law, which pins no value of ℝ",   # planted
}


@requires_lean
def test_the_side_check_reads_marked_shapes(tmp_path):
    """`#print_sides` (`Proofs/Core/CreditCheck.lean`, behind `#check_credits`) derives each planted statement's side,
    and refuses a marked form that does not unfold to its statement or pins a variable no premise of the claim's
    readings fixes."""
    def pair(name, text):
        plain = re.sub(r'Pinned\.setting "[^"]*" (\(([^()]*)\)|(\S+))', lambda m: m[2] or m[3], text)
        return (f"def {name} : Prop := ∀ x y : ℝ, {plain.replace('Pinned.read ', '')}\n"
                f"def {name}_sides : Prop := ∀ x y : ℝ, {text}\n")

    defs = "".join(pair(f"shape{i}_identity", text) for i, text in enumerate(_SHAPES))
    pins = "".join(f"namespace Pin{i}\n{pair(f'{claim}_identity', text)}end Pin{i}\n"
                   for i, (claim, text) in enumerate(_PINS))
    mismatch = ("def bad_identity : Prop := ∀ x : ℝ, x ^ 2 ≤ 1\n"      # the second `#print_sides` refuses it
                "def bad_identity_sides : Prop := ∀ x : ℝ, Pinned.read (x ^ 2) ≤ 2\n" + pins + "#print_sides\n")
    (tmp_path / "shapes.lean").write_text(
        "import Mathlib.Data.Real.Basic\nimport Mathlib.Algebra.BigOperators.Group.Finset.Defs\n"
        "import Mathlib.Order.Filter.AtTopBot.Defs\nimport Mathlib.Order.Interval.Finset.Nat\n"
        "import Mathlib.MeasureTheory.Integral.Bochner.Basic\nimport Mathlib.MeasureTheory.Measure.Lebesgue.Basic\n"
        "import Mathlib.Analysis.Real.Sqrt\n"
        "import TensorEngine.Proofs.Core.CreditCheck\nnamespace TensorEngine\n"
        + defs + "#print_sides\n" + mismatch + "end TensorEngine\n", encoding="utf-8")
    run = lean_file(tmp_path / "shapes.lean")
    found = dict(line.split(" ")[1:3] for line in run.stdout.splitlines() if line.startswith("side "))
    sides_ = {f"TensorEngine.shape{i}_identity": side for i, side in enumerate(_SHAPES.values())}
    pinned = {f"TensorEngine.Pin{i}.{claim}_identity": out for i, ((claim, _), out) in enumerate(_PINS.items())}
    assert found == sides_ | {k: v for k, v in pinned.items() if v in ("exact", "upper")}, failure(run)
    errors = [line.split(": error: ", 1)[1] for line in (run.stdout + run.stderr).splitlines() if ": error" in line]
    bad = "TensorEngine.bad_identity: TensorEngine.bad_identity_sides does not unfold to TensorEngine.bad_identity"
    refused = [f"{k}: {v}" for k, v in pinned.items() if v not in ("exact", "upper")]
    assert sorted(errors) == sorted([bad, *refused]), failure(run)     # every other shape elaborates


_ASSUMED = re.compile(r"is an assumption|an assumption, not|assumed,? not (?:derived|proved|bounded)|\bnot derived\b"
                      r"|remains? (?:a )?hypothes|\b(?:is|are) (?:only |still )?assumed\b|taken as given|\bwe assume\b"
                      r"|\bapproximation\b|stated, not proved|a stated assumption|the rules?'s? assumption|not checked",
                      re.I)
_STATED_ASSUMED = re.compile(r"\bassumed\b|is an assumption|not derived|\bapproximat", re.I)
_GAUSSIAN_INIT = ("Gaussian weights: the default init law; the others are stated (`init_law.stated` / "
                  "`init_law.plan_stated`)")
_ASSUMED_EXEMPT = {      # reviewed (claim, the prose matched: statement, used_by or a Stated's name): its uses meet
    # the hypothesis, or it is outside the claim's scope
    **{(name, "statement"): _GAUSSIAN_INIT for name in (
        "mlp_gaussian_process_limit", "transpose_reuse_spectral", "mlp_layer_concentration",
        "netsor_reuse_master_theorem", "trained_gaussian_event",
        "trained_attention_gaussian_event", "residual_init_limit", "prenorm_init_limit")},
    ("norm_mlp_init_eps0", "statement"): "'not derived' is about steps t >= 1, which the claim does not cover",
    ("prenorm_gain_adam_trained_alpha_one", "statement"): "'not derived' is about alpha = 1/2, outside this alpha = 1 "
                                                          "claim",
    ("delta_rule_decay_weights", "effective memory"): "'not derived' is the erasure horizon's key rank, outside this "
                                                      "any-keys bound; its theta in [0, 2] is in its statement",
    ("rank_window", "statement"): "'not derived' names its scope: a sequence, not a matrix",
    ("depthmix_spread_weights", "random depth query"): "'not derived' is the entries' near-orthogonality and count, "
                                                       "outside this any-logits weight bound",
    ("rank_fraction_spread", "statement"): "'not derived' names its scope: a sequence, not a matrix",
    ("activated_covariance_counterexamples", "statement"): "the constants are given to Lean and checked by quadrature",
    **{(name, "coherent averages"): "the cross moment is not derived; the engine refuses the constants that would read "
                                     "it (`provenance.COHERENT_AVERAGE`)"
       for name in ("attend_coherent_bound", "delta_rule_readout_moment")},
    **{(name, "statement"): "negated in a list: 'no measurability, pseudo-Lipschitz or rowwise structure is assumed'"
       for name in ("program_stability", "program_stability_quantitative")},
    ("attention_value_backward_energy", "statement"): "negated: 'has no independence approximation'",
    ("homogeneous_energy_clt", "statement"): "negated: 'not an iid-row approximation'",
    ("block_ray_transfer", "statement"): "a rational approximation of the ratios, not a hypothesis",
    ("mlp_readout_test_bound", "used_by"): "its used_by names the approximation it validates",
    ("adam_net_small_lr_positivity", "statement"): "its eta = 0 hypotheses are `adam_net_step_alignment`'s conclusion",
    ("absint_reduce_witness", "statement"): "a witness: its iid Gaussian positions meet the stated assumption",
    ("spectral_entry_scale", "statement"): "the approximation is of the singular values passed in (the saturated "
                                           "Newton-Schulz branch's Stated), not of this identity",
    ("transformer_adam_limit_program", "used_by"): "eps > 0 is a hypothesis: the claim holds for every eps > 0 a "
                                                   "config sets; eps = 0 is outside it",
    ("per_token_step0_backward", "product scale coefficient"): "'assumed' is the coefficient and delocalisation read "
                                                               "on a certified whole-vector scale, outside this band",
    ("adam_clock_bound", "moving-beta step bound"): "'not derived' is a step outside this corrected EMA over an EMA",
    ("projected_form", "Gaussian gate seeds"): "a deterministic identity for the statistic the Stated names; the "
                                               "Gaussian law is its consequences' hypothesis (two_cone_level, ...)",
}


def _stated_objects() -> list:
    """The `Stated` objects the engine's modules and classes hold (`formalization_map.held_stateds`), and the claims'
    regimes and identity_under."""
    out = []
    for labels in fm.held_stateds().values():
        module, _, attr = labels[0].rpartition(".")
        if attr == "assumes":
            module, _, cls = module.rpartition(".")
            holder = getattr(importlib.import_module(f"tensor_engine.{module}"), cls)
        else:
            holder = importlib.import_module(f"tensor_engine.{module}")
        value = getattr(holder, attr)
        out += list(value) if isinstance(value, tuple) else [value]
    return out + [s for c in CLAIMS.values() for s in (c.regime, c.identity_under) if s is not None]


def test_a_claim_whose_prose_says_it_rests_on_an_assumption_is_conditional():
    """A TEXTUAL net beside the structural rule: a claim whose statement or ``used_by`` says a hypothesis is assumed,
    not derived, stated or an approximation (unless a negation is the clause's subject: "no ... is assumed"), or that a
    `Stated` names while calling it assumed, not derived or an approximation, has conditions in the map, unless that
    (claim, source) is reviewed in `_ASSUMED_EXEMPT`. Free-text conditions on claims no engine code reads
    (netsor_master_rate, positions_stein) matter only for this net."""
    python = {value.name: name for name, value in vars(claims).items() if isinstance(value, claims.Claim)}
    flagged = set()
    for c in CLAIMS.values():
        for source, text in (("statement", c.statement), ("used_by", c.used_by)):
            for match in _ASSUMED.finditer(text):
                clause = re.split(r"[.;:(,]", text[:match.start()])[-1]
                if not re.match(r"\s*(?:no|nothing)\b", clause, re.I):
                    flagged.add((c.name, source))
    for stated in _stated_objects():
        if _STATED_ASSUMED.search(stated.statement):
            flagged |= {(name, stated.name) for name in CLAIMS
                        if re.search(rf"\b(?:{'|'.join(filter(None, (name, python.get(name))))})\b", stated.statement)}
    assert ("weight_decay_equilibrium", "statement") in flagged
    assert set(_ASSUMED_EXEMPT) <= flagged                    # every exemption still needed
    conditions = fm.claim_conditions()
    assert sorted(f for f in flagged - set(_ASSUMED_EXEMPT) if not conditions[f[0]]) == []


def _engine_object(ref: str) -> bool:
    """Whether ``a.b.c`` names an object of the engine (a module of `tensor_engine`, `primitives` or `claims`, then
    attributes), or ``name.py`` an engine file."""
    if ref.endswith(".py"):
        return any((REPO / "tensor_engine" / sub / ref).is_file() for sub in ("", "primitives", "claims"))
    parts = ref.split(".")
    for prefix in ("tensor_engine", "tensor_engine.primitives", "tensor_engine.claims"):
        for i in range(len(parts), 0, -1):
            try:
                obj = importlib.import_module(".".join((prefix, *parts[:i])))
            except ModuleNotFoundError:
                continue
            for name in parts[i:]:
                if not hasattr(obj, name):
                    return False
                obj = getattr(obj, name)
            return True
    return False


def test_used_by_references_resolve():
    """Every dotted reference to an engine module in a claim's ``used_by`` (``rules.forward``, `primitives.act.Act`,
    ``constants.py``) names an object that exists."""
    modules = {m.name.rpartition(".")[2] for m in pkgutil.walk_packages(tensor_engine.__path__, "tensor_engine.")}
    refs = {(c.name, ref) for c in CLAIMS.values()
            for ref in re.findall(r"(?<![\w./])([a-z_]\w*(?:\.\w+)+)", c.used_by or "") if ref.split(".")[0] in modules}
    assert ("act_lipschitz", "rules.delta") in refs and ("act_lipschitz", "Act.netsor") not in refs
    assert [r for r in sorted(refs) if not _engine_object(r[1])] == []


def test_rules_take_their_coefficients_from_the_claims(monkeypatch):
    """Changing a claim changes the engine: the rules hold no copies of the coefficients."""
    n = Mono.of(width=1)
    assert rules.init_gain(n) == n / 2
    changed = replace(SUM_OF_MEAN_PLUS_NOISE, terms=((("size", Fraction(1)), ("mean", Fraction(1))),
                                                     (("size", Fraction(1, 3)), ("noise", Fraction(1)))))
    patch_claim(monkeypatch, rules, "SUM_OF_MEAN_PLUS_NOISE", changed)
    assert rules.init_gain(n) == n / 3


def test_claim_exponents_match_the_rules():
    sigma, f, x, k = Mono.of(width="-1/2"), Mono.of(width=1), Mono(), Mono.of(depth=-1)
    (out,) = LINEAR_INIT_FORWARD.exponent(sigma=sigma, fan_in=f, x=x, factor=k)
    assert out == sigma + rules.init_gain(f) + x + k


def test_equal_claims_restrict_to_their_own_regime_entails_and_terms():
    first, second = (replace(LINEAR_INIT_FORWARD, regime=replace(ATTAINED_STEP_MAGNITUDE, entails=entails))
                     for entails in ((), ATTAINED_STEP_MAGNITUDE.entails))
    assert first == second and first.regime.entails != second.regime.entails
    for claim in (first, second):
        assert claim.restricted((0,)).regime.entails == claim.regime.entails
    one, other = (replace(LINEAR_INIT_FORWARD, terms=((("x", coef),),)) for coef in (1, Fraction(1)))
    assert one == other and repr(one.terms) != repr(other.terms)
    for claim in (one, other):
        assert repr(claim.restricted((0,)).terms) == repr(claim.terms)


def _with_terms(claim, terms):
    return replace(claim, terms=terms)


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


def _act_mlp(fn: str):
    """A trained MLP with activation ``fn``: its act delta reads ``fn``'s change claim
    (`Activation.lipschitz_claim`)."""
    from tensor_engine import Graph
    g = Graph()
    hidden = g.dim("hidden", width=1)
    h = g.act(g.linear(g.input("x", g.dim("in"), encoding="dense"), hidden, "V"), fn)
    g.loss(g.linear(h, g.dim("out"), "R"))
    return g


def _experts():                                     # a broadcast then a batched grouped use, a trained V upstream
    from tensor_engine import Graph
    g = Graph()                                     # the batched use's fan-out grows: its backward sums over it
    d_in, n, group, out = g.dim("in"), g.dim("hidden", width=1), g.dim("experts", experts=1), g.dim("out", width=1)
    h = g.grouped(g.linear(g.input("x", d_in, encoding="dense"), n, "V"), group, n, "W_e")
    g.loss(g.grouped(h, group, out, "W_b"), CROSS_ENTROPY)
    return g


def _routed():                                      # a router on the routed experts dim, a trained V upstream
    from tensor_engine import Graph
    g = Graph(positions=Mono.of(positions=1))
    d_in, n, out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    group, top = g.dim("experts", base_size=8, experts=1, top=1), g.dim("top", base_size=2, top=1)
    h = g.linear(g.input("x", d_in, encoding="dense"), n, "V")
    scores = g.act(g.linear(h, group, "W_r"), "sigmoid", "scores")
    g.loss(g.linear(g.route(scores, g.grouped(h, group, n, "W_e"), group, top, "routed"), out, "R"))
    return g


def _routed_linear():                               # zero-init members as one linear map onto (experts, hidden): its
    from tensor_engine import Graph
    g = Graph(positions=Mono.of(positions=1))       # grown part acts at init (linear's claims.SPARSE_ALIGNED_SUM)
    d_in, n, out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    group, top = g.dim("experts", base_size=8, experts=1, top=1), g.dim("top", base_size=2, top=1)
    h = g.linear(g.input("x", d_in, encoding="dense"), n, "V")
    scores = g.act(g.linear(h, group, "W_r"), "sigmoid", "scores")
    members = g.linear(h, (group, n), "W_m", zero_init=True)
    g.loss(g.linear(g.route(scores, members, group, top, "routed"), out, "R"))
    return g


def _regime_runs():
    """name -> (graph factory, optimizer): the graphs whose derivations the regime tests read."""
    from tensor_engine import ADAM, SGD
    from tensor_engine.model_zoo.models import (attention_block, completep_transformer, deep_transformer,
                                                hdit_graph)
    from tensor_engine.primitives import hyper_residual
    from tensor_engine.primitives.route import moe_block
    normalized = functools.partial(deep_transformer, stream="normalized")
    softplus, relu = (functools.partial(_act_mlp, fn) for fn in ("softplus", "relu"))
    return {"deep adam": (deep_transformer, ADAM), "deep sgd": (deep_transformer, SGD),
            "normalized adam": (normalized, ADAM), "normalized sgd": (normalized, SGD),
            "hdit adam": (hdit_graph, ADAM), "hdit sgd": (hdit_graph, SGD),
            "experts adam": (_experts, ADAM), "experts sgd": (_experts, SGD), "routed adam": (_routed, ADAM),
            "routed_linear adam": (_routed_linear, ADAM),
            "hyper_residual adam": (hyper_residual.conformance_graph, ADAM),   # claims.COEFFICIENT_GRADIENT
            "attention adam": (attention_block, ADAM),    # growing keys: the contraction's backward sums grow
            "attention sgd": (attention_block, SGD),
            "softplus adam": (softplus, ADAM),            # act: claims.ACT_SOFTPLUS_LIPSCHITZ
            "softplus sgd": (softplus, SGD), "relu adam": (relu, ADAM),     # act: claims.ACT_RELU_CHANGE
            "relu sgd": (relu, SGD), "moe adam": (moe_block, ADAM), "moe sgd": (moe_block, SGD),
            "completep adam": (completep_transformer, ADAM)}      # centred norms: claims.LAYER_NORM_BACKWARD


@functools.cache
def _read_run(name, gradient_scale):
    """A regime run's graph, derivation, the gradient scales its backward is read at, and the claims it read."""
    from tensor_engine import Assumptions, derive_for
    from tensor_engine.assumptions import GradientScale
    from tensor_engine.claims.core import claims_used
    make, optimizer = _regime_runs()[name]
    graph = make()
    with claims_used() as read:
        derivation = derive_for(graph, optimizer, Assumptions(gradient_scale=gradient_scale))
    assert derivation.assumptions.gradient_scale == GradientScale(gradient_scale)
    # the scales its backward is read at: its own, and the other where a step is sized by the run's peak gradient
    # (`solve.derive_uncertified` reads that scale's gradients there and states its regimes)
    other = GradientScale.INIT if derivation.assumptions.gradient_scale == GradientScale.TRAINING else \
        GradientScale.TRAINING
    peaked = any(optimizer.sized_by_peak(r.param, r.geometry) for r in derivation.params.values() if r.mu is not None)
    scales = (derivation.assumptions.gradient_scale,) + ((other,) if peaked else ())
    return graph, derivation, scales, {claim.name for claim in read}


BACKWARD_RUNS = ("deep adam", "normalized adam", "hdit adam", "experts adam", "deep sgd", "experts sgd", "routed adam",
                 "routed_linear adam", "hyper_residual adam", "attention adam", "softplus adam", "relu adam",
                 "completep adam")
FORWARD_RUNS = tuple(f"{graph} {optimizer}"
                     for graph in ("deep", "normalized", "hdit", "softplus", "relu", "moe", "attention")
                     for optimizer in ("adam", "sgd"))


@pytest.mark.parametrize("gradient_scale", ["init", "training"])
def test_every_reader_of_a_regime_claim_states_the_regime(gradient_scale):
    """A claim whose exponent reading is conditional on a `Stated` regime (`Claim.regime`) is reported with it: for
    each primitive that reads the claim (`claim_readers.readers`), every op of its kinds (of a variant reading it) in
    graphs where the derivation reads the claim states the regime (a backward reading: per input whose gradient reads
    it, on a trained parameter upstream of that input; some reader has one). A reader outside the primitives, or one
    without such an op here, fails: extend the graphs or this test."""
    import inspect

    from tensor_engine.assumptions import GradientScale
    from tensor_engine.claim_readers import readers
    from tensor_engine.claims.attainment import role_prefix
    from tensor_engine.claims.positivity import ATTAINS
    from tensor_engine.primitives import PRIMITIVES, of

    read_in = [_read_run(name, gradient_scale) for name in BACKWARD_RUNS]
    regime_claims = [claim for claim in CLAIMS.values() if claim.regime is not None]
    assert regime_claims
    for claim in regime_claims:
        for label in readers().get(claim.name, ()):
            area, module = label.split(".")[:2]
            assert area == "primitives", \
                f"{claim.name} is read by {label}, outside the primitives: state its regime there"
            home = f"tensor_engine.primitives.{module}"
            kinds = {p.kind for p in PRIMITIVES.values() if inspect.getmodule(type(p)).__name__ == home}
            ops = [(graph, op, derivation, scales) for graph, derivation, scales, read in read_in if claim.name in read
                   for op in graph.ops if op.kind in kinds]
            assert ops, f"no op of {sorted(kinds)} in the graphs reads {claim.name} ({label})"
            if label.rsplit(".", 1)[1] in ("backward", "copy_backward"):
                readers_ = [(graph, op, derivation, scale, _inputs_reading(claim, op, derivation, scale))
                            for graph, op, derivation, scales in ops for scale in scales]
                readers_ = [reader for reader in readers_ if reader[4]]
                assert readers_, f"no op of {sorted(kinds)} reads {claim.name} in its backward ({label})"
                checked = 0
                for graph, op, derivation, scale, inputs in readers_:
                    regime = (claim.regime.trained or claim.regime) if scale == GradientScale.TRAINING else claim.regime
                    for i in inputs:
                        upstream = _trained_upstream(op.inputs[i], op)
                        checked += bool(upstream)
                        assert not upstream or _regime_reaches(regime, upstream, graph, derivation), \
                            f"{op.output.name} reads {claim.name} for input {i} but no trained parameter upstream " \
                            f"of it states `{regime.name}`"
                assert checked, f"no reader of {claim.name} has a trained parameter upstream ({label})"
            else:               # where the rule's rows name variants (`positivity.ATTAINS`): the ops of a variant
                rule = label.rsplit(".", 1)[1]                                          # reading the claim
                rows = [key for key in ATTAINS if key[1:3] == (rule, claim.name)]
                # no ATTAINS row names a variant (an EXACT claim's rule lists none): every op of the kind reads it
                ops = [entry for entry in ops if not rows or any(
                    key[0] == entry[1].kind and key[4].startswith(role_prefix(entry[1])) for key in rows)]
                assert ops, f"no op of {sorted(kinds)} reads {claim.name} in its {rule} rows ({label})"
                for _, op, derivation, _ in ops:
                    stated = (*of(op).stated(op, derivation.assumptions), *derivation.op_stated.get(op.output.name, ()))
                    assert claim.regime in stated, \
                        f"{op.output.name} ({label}) reads {claim.name} but states no `{claim.regime.name}`"


def _inputs_reading(claim, op, derivation, scale) -> list[int]:
    """The inputs whose gradient ``op``'s backward rule computes with ``claim``'s regime read (`regimes_read`), at the
    derivation's parameter scales and gradient ``scale``, when the rule reads ``claim``."""
    from tensor_engine.claims.core import claims_used, regimes_read
    from tensor_engine.exponents import ONE
    p = derivation.scales[op.param.name] if op.param is not None else None
    assumptions = replace(derivation.assumptions, gradient_scale=scale)
    with claims_used() as used, regimes_read(len(op.inputs)) as log:
        rules.backward(op, [ONE] * len(op.inputs), ONE, p, ONE if op.has_factor else None, assumptions)
    if claim not in used:
        return []
    return sorted({index for index, regime in log if regime == claim.regime})


def _trained_upstream(tensor, op) -> set[str]:
    """The trained parameters strictly upstream of ``tensor`` (graph reachability through the ops, cut at
    stop_gradient), ``op``'s own excluded."""
    upstream, todo = set(), [tensor]
    while todo:
        producer = todo.pop().producer
        if producer is not None and producer.kind != "stop_gradient" and producer not in upstream:
            upstream.add(producer)
            todo += producer.inputs
    return {o.param.name for o in upstream if o.param is not None and o.param.trainable and o.param is not op.param}


def _regime_reaches(regime, params, graph, derivation) -> bool:
    """Whether one of ``params`` rests on ``regime`` through the backward reading, not through a forward statement of
    the ops that read that parameter."""
    from tensor_engine.primitives import of
    for param in params:
        forward = {s for other in graph.ops if other.param is not None and other.param.name == param
                   for s in of(other).stated(other, derivation.assumptions)}
        if regime in derivation.param_stated[param] and regime not in forward:
            return True
    return False


_COMPUTED_FOR_MESSAGES = {      # reviewed: a runtime reading only formatted into a message or an obligation's text
    "capture_descent": "`capture` formats its lower constant into a conditional obligation's text",
}


def test_every_claim_a_derivation_computes_from_is_read_statically(default_derivation_case):
    """Runtime ground truth for `claim_readers` (static): every claim whose reading (`exponent`, `coef`, `value`,
    `evaluate`: `claims_computed`) the grid's MLP, transformer, MoE, attention and depth graphs evaluate, derived under
    every optimizer and rendered under every gauge and training scale, is a static read, except the reviewed
    message-only readings."""
    from tensor_engine.claim_readers import readers
    from tests.derivation_grid import OPTIMIZERS
    computed = set().union(*(default_derivation_case(graph, optimizer).computed
                             for graph in ("mlp2_relu", "transformer", "moe", "attn_plain", "deep")
                             for optimizer in OPTIMIZERS))
    assert computed - set(readers()) == set(_COMPUTED_FOR_MESSAGES)


def test_every_derivation_that_reads_a_regime_claim_states_its_regime():
    """On the pre-norm, normalised-stream, hierarchical-DiT, softplus MLP, MoE and attention test graphs under Adam and
    SGD, each derivation that reads a claim with a `Claim.regime` (`claims_used`) lists that regime in
    `Derivation.stated`; every such claim read by an engine function (`claim_readers.readers`) is read by one of these
    derivations (none has no reader). Only claims read by forward readers only: a backward
    regime is stated only when a trained parameter is upstream
    (`test_every_reader_of_a_regime_claim_states_the_regime`)."""
    from tensor_engine.claim_readers import readers

    runs = [_read_run(name, "training") for name in FORWARD_RUNS]   # the default gradient scale
    read_in = [(derivation, read) for _, derivation, _, read in runs]
    regime_claims = [claim for claim in CLAIMS.values() if claim.regime is not None]
    unread = {claim.name for claim in regime_claims if claim.name not in readers()}
    assert not unread
    forward_only = [claim for claim in regime_claims if claim.name not in unread
                    and not any(label.endswith(".backward") for label in readers()[claim.name])]
    assert forward_only
    for claim in forward_only:
        reading = [derivation for derivation, read in read_in if claim.name in read]
        assert reading, f"no graph here reads {claim.name} ({readers()[claim.name]}): extend the graphs"
        for derivation in reading:
            assert claim.regime in derivation.stated, \
                f"a derivation reads {claim.name} without stating `{claim.regime.name}`"


# ----- the Lean checks --------------------------------------------------------------------------------------------
#
# A proof is accepted when every theorem the area states depends on no axioms beyond `ALLOWED_AXIOMS`.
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
    return lake("build")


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
    _check_library_proofs(area, DEFAULT_LIBRARY, found)


# (area, non-default Lake library) for every claim whose proof a non-default library builds (`Claim.library`)
OTHER_LIBRARIES = [(area, library) for area in AREAS for library in claims.libraries(area)[1:]]


@requires_lean
@pytest.mark.parametrize("area,library", OTHER_LIBRARIES)
def test_lean_proofs_in_other_libraries_check_against_the_generated_statements(area, library):
    """The same for the claims a non-default library builds: its axiom check module is built (the library's heavy
    certificate with it), so the train pays for it and the default build does not."""
    build = lake("build", f"TensorEngine.Axioms.{claims.proof_stem(area, library)}")
    assert build.returncode == 0, failure(build)
    _check_library_proofs(area, library, _axioms(build.stdout))


def _check_library_proofs(area: str, library: str, found: dict[str, frozenset[str]]) -> None:
    stem = claims.proof_stem(area, library)
    wanted = claims.theorems(area, library)
    if not all(t in found for t in wanted):      # Lake did not replay the messages: elaborate the file again
        check = lean_file(f"TensorEngine/Axioms/{stem}.lean")
        assert check.returncode == 0, failure(check)
        found = _axioms(check.stdout)
    for theorem in wanted:
        assert theorem in found, f"no proof (even sorry) of {theorem} in Proofs/{stem}.lean"
        _check_axioms(theorem, found[theorem])
    print("\n".join(f"{t}: {sorted(found[t])}" for t in wanted))


def test_other_library_proofs_are_roots_of_their_library_only():
    """Each non-default library's axiom checks are roots of it in formal/lakefile.toml and its proof file exists;
    the modules only that library reaches hold its axiom check, its proof and more (the certificate), so `lake build`
    builds none of them."""
    assert OTHER_LIBRARIES      # the mechanism is exercised
    libs = {lib["name"]: lib.get("roots", [lib["name"]])
            for lib in tomllib.loads((FORMAL / "lakefile.toml").read_text(encoding="utf-8"))["lean_lib"]}
    default = reachable_project_modules(FORMAL, libs[DEFAULT_LIBRARY])
    for area, library in OTHER_LIBRARIES:
        stem = claims.proof_stem(area, library)
        assert (FORMAL / "TensorEngine" / "Proofs" / f"{stem}.lean").is_file()
        assert f"TensorEngine.Axioms.{stem}" in libs[library]
        own = reachable_project_modules(FORMAL, libs[library]) - default
        checks = {f"TensorEngine.Axioms.{stem}", f"TensorEngine.Proofs.{stem}"}
        assert checks < own, (library, sorted(checks - own))


@requires_lean
def test_lake_build_everything(full_build):
    """The whole Lean package (every area, the root and the primcheck executables) builds, and no declaration in it
    uses `sorry` among the modules lake elaborated or replayed (a module the artifact cache delivered replays no log)."""
    build = full_build
    assert build.returncode == 0, failure(build)
    warnings = [line for line in (build.stdout + build.stderr).splitlines() if _SORRY_WARNING.search(line)]
    assert not warnings, "declarations that use sorry:\n" + "\n".join(warnings[:20])


@requires_lean
@pytest.mark.parametrize("module", list(fm.OPEN_STATEMENTS))
def test_an_open_statement_builds_with_its_one_sorry(module):
    """A registered open statement (`formalization_map.OPEN_STATEMENTS`) compiles, and its only `sorry` is its
    theorem's proof; outside the default build, so `test_lake_build_everything` keeps the rest sorry-free."""
    theorem = fm.OPEN_STATEMENTS[module][0]
    build = lake("build", module)
    assert build.returncode == 0, failure(build)
    path = module.replace(".", "/") + ".lean"
    # Elaborated afresh: a module the artifact cache delivered replays no log, so `lake build` prints no warning of it.
    run = lean_file(path)
    assert run.returncode == 0, failure(run)
    warnings = [line for line in (run.stdout + run.stderr).splitlines()
                if _SORRY_WARNING.search(line) and path in line]
    assert len(warnings) == 1, warnings
    line = int(re.search(re.escape(path) + r":(\d+):", warnings[0]).group(1))
    source = (FORMAL / path).read_text(encoding="utf-8").splitlines()
    assert source[line - 1].startswith(f"theorem {theorem} "), source[line - 1]
    assert module not in _reachable_default_modules()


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


def _reachable_default_modules() -> set[str]:
    """The project modules `lake build` compiles: those the default targets' roots import, transitively."""
    config = tomllib.loads((FORMAL / "lakefile.toml").read_text(encoding="utf-8"))
    default = set(config["defaultTargets"])
    roots = [r for lib in config["lean_lib"] if lib["name"] in default for r in lib.get("roots", [lib["name"]])]
    roots += [exe["root"] for exe in config["lean_exe"] if exe["name"] in default]
    return reachable_project_modules(FORMAL, roots)


def test_every_lean_file_is_reachable_from_a_lake_root():
    files = {p.relative_to(FORMAL).with_suffix("").as_posix().replace("/", ".")
             for p in (FORMAL / "TensorEngine").rglob("*.lean")}
    reachable = _reachable_lean_modules()
    assert {"TensorEngine", "TensorEngine.Axioms.Sums", "TensorEngine.Rules.Protocol"} <= reachable   # the walk works
    orphans = files - reachable
    assert not orphans, f"Lean files nothing imports (lake never compiles them): {sorted(orphans)}"


def test_every_dotted_engine_reference_in_a_used_by_resolves_to_live_code():
    """``used_by`` prints into the claim's Lean file and backs the formalization map's `cited` bridge: each dotted token
    that is not prose (`claim_readers.used_by_references`) names an existing engine object or a Lean name."""
    from tensor_engine.claim_readers import is_lean_name, resolves, used_by_references
    dead = {(claim.name, ref) for claim in CLAIMS.values() for ref in used_by_references(claim.used_by)
            if not resolves(ref) and not is_lean_name(ref)}
    assert not dead, sorted(dead)


def test_the_used_by_resolver_tells_live_code_dead_code_prose_and_lean_names_apart():
    from tensor_engine.claim_readers import is_lean_name, resolves, used_by_references
    text = "rules.forward (e.g. Ops.sigmoid, w.r.t p.grown; tests/test_x.py) sde.regime Norm.gone"
    assert used_by_references(text) == ["rules.forward", "Ops.sigmoid", "sde.regime", "Norm.gone"]
    assert resolves("rules.forward") and resolves("tensor_engine.step_constants")
    assert resolves("route.refresh_routed_support") and resolves("primitives.route")      # a module by its basename
    assert resolves("Norm.predict") and resolves("TrainingScale.noise_dominated")          # a class found in any module
    assert resolves("GrownMatrix.gauss") and not resolves("GrownMatrix.gone")             # instance attributes count
    # a class nested in a function body is no module attribute: its source members only, never an AttributeError
    assert resolves("ModuleTracer.is_leaf_module") and not resolves("ModuleTracer.gone")
    assert not resolves("sde.regime") and not resolves("rules._residual_delta") and not resolves("Norm.gone")
    assert is_lean_name("Ops.sigmoid") and not is_lean_name("sde.regime") and not is_lean_name("Norm.gone")


def test_a_read_logs_only_the_rests_in_derived(monkeypatch):
    """`Claim._read_rests` logs the entries of `Claim.rests` that `rests.DERIVED` names, on every kind of read
    (`exponent`, `coef`, `value`, `evaluate`, a `ConstClaim`'s exact `value`); one stated where it is used (a `Premise`)
    or per op kind (`Stated.kinds`) is refused until a read can derive it."""
    from tensor_engine.assumptions import UNCORRELATED_MEMBERS
    from tensor_engine.claims import CLAIMS, core, rests
    from tensor_engine.claims.step_constants import STEP_GAUSSIAN_ATOMS
    forward, centring = CLAIMS["route_forward"], CLAIMS["route_weight_change"]
    constants, evaluated = CLAIMS["spectral_entry_scale"], CLAIMS["centred_mean_square"]
    exact = replace(STEP_GAUSSIAN_ATOMS, rests=(UNCORRELATED_MEMBERS,))
    reads = {
        forward: (lambda: forward.coef(0, "weight"),
                  lambda: forward.exponent(**{name: Mono.of() for name, _ in forward.terms[0]})),
        constants: (lambda: constants.value(constants.constants[0][0]),),
        evaluated: (lambda: evaluated.evaluate(ms=1.0, n=2),),
        exact: (lambda: exact.value(exact.exact[0][0]),),
    }

    def logged(read):
        with core.regimes_read(None) as log:
            read()
        return [r.name for _, r in log]
    for claim, claim_reads in reads.items():
        for read in claim_reads:
            assert logged(read) == []
        (named,) = (claim.rests[0].name,)
        monkeypatch.setattr(rests, "DERIVED", frozenset({named}))
        for read in claim_reads:
            assert logged(read) == [named]
        monkeypatch.setattr(rests, "DERIVED", frozenset())
    monkeypatch.setattr(rests, "DERIVED", frozenset({centring.rests[0].name}))
    with pytest.raises(NotImplementedError, match="selected-mean centering"):
        centring.coef(0, "weight")
    per_kind = CLAIMS["equicorrelated_sum"]
    monkeypatch.setattr(rests, "DERIVED", frozenset({per_kind.rests[0].name}))
    with pytest.raises(NotImplementedError, match="per op kind"):
        per_kind.value(per_kind.constants[0][0])


def test_a_derived_premise_stays_at_the_ops_that_read_it(monkeypatch):
    """A premise in `rests.DERIVED` is stated at the ops whose rows' reads logged it: `solve._row_premises` places it
    (`_export_premises`, run several times per derivation, unions what each pass found), `Derivation.stated_at` returns
    it there and `certificate._premise_lines` scopes its line to those ops, refuted ones withheld."""
    from tensor_engine import derive_for, measurable, solve
    from tensor_engine.assumptions import ROUTE_MARGIN, UNCORRELATED_MEMBERS
    from tensor_engine.certificate import _premise_lines
    from tensor_engine.claims import rests
    from tests.derivation_grid import GRAPHS, OPTIMIZERS
    monkeypatch.setattr(rests, "DERIVED", frozenset({UNCORRELATED_MEMBERS.name}))
    d = derive_for(GRAPHS["moe"](), OPTIMIZERS["sgd"])
    route = next(op for op in d.graph.ops if op.kind == "route")
    facts = measurable.analyse(d.graph)
    assert d.op_stated == {route.output.name: (UNCORRELATED_MEMBERS,)}
    assert [op.output.name for op in d.graph.ops if UNCORRELATED_MEMBERS in d.stated_at(op, facts)] == [route.output.name]
    scoped = f"stated {UNCORRELATED_MEMBERS.name.replace(' ', '%20')} {route.output.name}"
    assert scoped in _premise_lines(d)
    d.op_stated = {route.output.name: (ROUTE_MARGIN,)}        # an earlier pass's find is kept by the next pass
    solve._export_premises(d, d.gradient_sized)
    assert d.op_stated == {route.output.name: (ROUTE_MARGIN, UNCORRELATED_MEMBERS)}
    refuted = replace(d, refuted_premises=frozenset({(route.output.name, UNCORRELATED_MEMBERS.name)}))
    assert UNCORRELATED_MEMBERS not in refuted.stated_at(route, facts)
