"""Init sign-flip symmetry facts `measurable.py` relies on: a flipped slice has zero cross moment with what it does
not touch, a normalisation is odd in any negated set of entries, and a RoPE rotation keeps pairs with zero cross
moments and equal second moments so.

Lean: statements generated into `formal/TensorEngine/Generated/SignFlip.lean`; proofs in
`formal/TensorEngine/Proofs/SignFlip.lean`; the ops they are about are `Ops.rmsnorm`, `Ops.rmsnormGain`,
`Ops.l2norm`, `Ops.l2normGain`, `Ops.l2normClamp`, `Ops.l2normClampGain` and, for RoPE, `Ops.rope` (all over ℝ)."""
from __future__ import annotations

from .core import PROBABILITY, Claim, claim_exports

AREA = "SignFlip"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.IdentDistrib", "TensorEngine.Ops.Norm", "TensorEngine.OpsReal")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")
EXTRA_THEOREMS: tuple[str, ...] = ()

_FLIP = PROBABILITY + """
  (X Y : Ω → ℝ),
  IdentDistrib (fun ω => (X ω, Y ω)) (fun ω => (-X ω, Y ω)) volume volume →
  Integrable (fun ω => X ω * Y ω) → ∫ ω, X ω * Y ω = 0"""

SLICE_FLIP_ZERO_CROSS_MOMENT = Claim(
    name="slice_flip_zero_cross_moment",
    used_by=("measurable (`flip_zero_cross_moment`: a slice-flipped tensor's entries have zero pairwise cross "
             "moments; a grid's flip negates exactly the entries at one coordinate of each grid axis, so two entries "
             "differing along one axis have one flipped and the other fixed: `measurable.uncorrelated_along`)"),
    statement=("Real random variables X, Y with (X, Y) =d (-X, Y) (negating the parameter slice that X reads alone "
               "preserves the init law and leaves Y unchanged) and X Y integrable have the raw cross moment E[X Y] = "
               "0 (no means are subtracted: the engine's second moments expand in raw cross moments). The engine's second-moment readings all presume finite second "
               "moments; integrability of the products is that presumption per data value, not checked per graph. "
               "Non-vacuous: "
               "X ~ N(0, 1), Y = X^2 (zero cross moment yet dependent, E X^2 = 1, E Y = 1) "
               "meets every hypothesis."),
    terms=(),
    facts={"flip_zero_cross_moment": _FLIP},
    lean_identity="(" + _FLIP + """) ∧
  ∃ (Ω : Type) (_ : MeasureSpace Ω) (_ : IsProbabilityMeasure (volume : Measure Ω)) (X Y : Ω → ℝ),
    IdentDistrib (fun ω => (X ω, Y ω)) (fun ω => (-X ω, Y ω)) volume volume ∧
    Integrable (fun ω => X ω * Y ω) ∧ ∫ ω, X ω ^ 2 = 1 ∧ ∫ ω, Y ω = 1 ∧ Y = fun ω => X ω ^ 2
""",
)

_NORM_PREFIX = """
∀ (n : ℕ) (eps : ℝ) (g x : Fin n → ℝ) (S : Finset (Fin n)) (i : Fin n),
  let x' := fun j => if j ∈ S then -x j else x j
  """


def _odd(op: str) -> str:
    """The Lean conjunct: the op's output on the flipped input is the output negated on S."""
    g = " g" if op.endswith("Gain") else ""
    return f"(Ops.{op} eps{g} x' i = if i ∈ S then -Ops.{op} eps{g} x i else Ops.{op} eps{g} x i)"


def _odd_fact(*ops: str) -> str:
    return _NORM_PREFIX + " ∧\n  ".join(_odd(op) for op in ops)


NORM_ODD_IN_SLICE = Claim(
    name="norm_odd_in_slice",
    used_by=("primitives.norm.Norm.flip_local (an uncentred rms / l2 normalisation, eps added or clamped, passes a "
             "slice flip, a block of a group or whole groups: the fact of its kind)"),
    statement=("Over ℝ and for every eps, as executed (`Ops.rmsnorm`, `Ops.rmsnormGain`, `Ops.l2norm`, "
               "`Ops.l2normGain`: x_i / sqrt(statistic + eps) (* g_i); `Ops.l2normClamp`, `Ops.l2normClampGain`: "
               "x_i / max(sqrt(statistic), eps) (* g_i); the statistic a sum of squares, hence invariant "
               "under negating any set of entries): negating the entries of any set S of the normalised group (one "
               "entry, a block, the whole group) negates exactly the outputs in S and leaves the others unchanged, "
               "for any gain g. No hypotheses. One fact per kind: rms, l2, clamped l2 (each with and without gain); centring "
               "(LayerNorm) and statistics over several groups are not covered."),
    terms=(),
    facts={"rms_odd_in_slice": _odd_fact("rmsnorm", "rmsnormGain"),
           "l2_odd_in_slice": _odd_fact("l2norm", "l2normGain"),
           "l2_clamp_odd_in_slice": _odd_fact("l2normClamp", "l2normClampGain")},
    lean_identity=_odd_fact("rmsnorm", "rmsnormGain", "l2norm", "l2normGain", "l2normClamp", "l2normClampGain"),
)

_ROPE_WITHIN = """(∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {h : ℕ} (X : Fin (h + h) → Ω → ℝ)
  (base : ℝ) (t : ℕ) (i : Fin h),
  let Y := fun j ω => Ops.rope base t h (fun k => X k ω) j
  Integrable (fun ω => X (Fin.castAdd h i) ω * X (Fin.natAdd h i) ω) →
  Integrable (fun ω => X (Fin.castAdd h i) ω ^ 2) → Integrable (fun ω => X (Fin.natAdd h i) ω ^ 2) →
  ∫ ω, X (Fin.castAdd h i) ω * X (Fin.natAdd h i) ω = 0 →
  ∫ ω, X (Fin.castAdd h i) ω ^ 2 = ∫ ω, X (Fin.natAdd h i) ω ^ 2 →
  ∫ ω, Y (Fin.castAdd h i) ω * Y (Fin.natAdd h i) ω = 0 ∧
    ∫ ω, Y (Fin.castAdd h i) ω ^ 2 = ∫ ω, Y (Fin.natAdd h i) ω ^ 2 ∧
    ∫ ω, Y (Fin.castAdd h i) ω ^ 2 = ∫ ω, X (Fin.castAdd h i) ω ^ 2)"""

_ROPE_CROSS = """(∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {h : ℕ}
  (X X' : Fin (h + h) → Ω → ℝ) (base : ℝ) (t t' : ℕ) (i i' : Fin h),
  let Y := fun j ω => Ops.rope base t h (fun k => X k ω) j
  let Y' := fun j ω => Ops.rope base t' h (fun k => X' k ω) j
  Integrable (fun ω => X (Fin.castAdd h i) ω * X' (Fin.castAdd h i') ω) →
  Integrable (fun ω => X (Fin.castAdd h i) ω * X' (Fin.natAdd h i') ω) →
  Integrable (fun ω => X (Fin.natAdd h i) ω * X' (Fin.castAdd h i') ω) →
  Integrable (fun ω => X (Fin.natAdd h i) ω * X' (Fin.natAdd h i') ω) →
  ∫ ω, X (Fin.castAdd h i) ω * X' (Fin.castAdd h i') ω = 0 →
  ∫ ω, X (Fin.castAdd h i) ω * X' (Fin.natAdd h i') ω = 0 →
  ∫ ω, X (Fin.natAdd h i) ω * X' (Fin.castAdd h i') ω = 0 →
  ∫ ω, X (Fin.natAdd h i) ω * X' (Fin.natAdd h i') ω = 0 →
  ∫ ω, Y (Fin.castAdd h i) ω * Y' (Fin.castAdd h i') ω = 0 ∧
  ∫ ω, Y (Fin.castAdd h i) ω * Y' (Fin.natAdd h i') ω = 0 ∧
  ∫ ω, Y (Fin.natAdd h i) ω * Y' (Fin.castAdd h i') ω = 0 ∧
  ∫ ω, Y (Fin.natAdd h i) ω * Y' (Fin.natAdd h i') ω = 0)"""

_ROPE_GENERAL_WITHIN = """(∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] (a b : Ω → ℝ) (c s : ℝ),
  Integrable (fun ω => a ω * b ω) → Integrable (fun ω => a ω ^ 2) → Integrable (fun ω => b ω ^ 2) →
  ∫ ω, a ω * b ω = 0 → ∫ ω, a ω ^ 2 = ∫ ω, b ω ^ 2 → c ^ 2 + s ^ 2 = 1 →
  ∫ ω, (c * a ω - s * b ω) * (s * a ω + c * b ω) = 0 ∧
    ∫ ω, (c * a ω - s * b ω) ^ 2 = ∫ ω, (s * a ω + c * b ω) ^ 2 ∧
    ∫ ω, (c * a ω - s * b ω) ^ 2 = ∫ ω, a ω ^ 2)"""

_ROPE_GENERAL_CROSS = """(∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] (a b a' b' : Ω → ℝ) (c s c' s' : ℝ),
  Integrable (fun ω => a ω * a' ω) → Integrable (fun ω => a ω * b' ω) →
  Integrable (fun ω => b ω * a' ω) → Integrable (fun ω => b ω * b' ω) →
  ∫ ω, a ω * a' ω = 0 → ∫ ω, a ω * b' ω = 0 → ∫ ω, b ω * a' ω = 0 → ∫ ω, b ω * b' ω = 0 →
  ∫ ω, (c * a ω - s * b ω) * (c' * a' ω - s' * b' ω) = 0 ∧
  ∫ ω, (c * a ω - s * b ω) * (s' * a' ω + c' * b' ω) = 0 ∧
  ∫ ω, (s * a ω + c * b ω) * (c' * a' ω - s' * b' ω) = 0 ∧
  ∫ ω, (s * a ω + c * b ω) * (s' * a' ω + c' * b' ω) = 0)"""

_ROPE_FACT = " ∧\n".join((_ROPE_WITHIN, _ROPE_CROSS, _ROPE_GENERAL_WITHIN, _ROPE_GENERAL_CROSS))

ROPE_PAIR_ZERO_CROSS_MOMENT = Claim(
    name="rope_pair_zero_cross_moment",
    used_by=("primitives.rope.Rope.entry_maps (`rotation_keeps_zero_cross_moments`: any rotation, whatever its "
             "base, position scale, frequencies or direction, keeps pairs with zero cross moments and equal second "
             "moments so; the within-pair hypothesis is the `alike` grid flag: the pair's entries marginally "
             "identically distributed, given the data: i.i.d. parameter rows, or a norm's exchangeable groups of them, "
             "`measurable`)"),
    statement=("Raw moments, no means needed; integrability of the products (finite second moments of the init draws) "
               "is a hypothesis per data value, as in `slice_flip_zero_cross_moment`. (1), (2) are on the executed "
               "`Ops.rope` over ℝ (the fact's first two conjuncts; rotate-half: pair i = entries i and i + h, angle "
               "t * base^(-2 i / d), c^2 + s^2 = 1 by `Real.cos_sq_add_sin_sq`), for any base and position. (1) For a pair (a, b) with a b, a^2, b^2 "
               "integrable, E[a b] = 0, E a^2 = E b^2: the output pair (p, q) has E[p q] = 0 and E p^2 = E q^2 = "
               "E a^2. (2) For pair i of x at position t and pair i' of x' at position t' (any i, i', t, t'; x' = x "
               "allowed) with every cross moment between the pairs' entries zero (products integrable): every cross "
               "moment between the output pairs' entries is zero. (3) The same (the fact's last two conjuncts, what the reader "
               "applies to every rope op) for any rotation (a, b) -> (c a - s b, s a + c b) with c^2 + s^2 = 1, "
               "across pairs any two rotations (c, s), (c', s'): this covers "
               "`torch_ops.rope` with inverse=True ((c, -s)), position_scale and a frequency buffer (all only change "
               "the angle). Non-vacuous: four independent N(0, 1) (two pairs) meet every hypothesis on the pairs."),
    terms=(),
    facts={"rotation_keeps_zero_cross_moments": _ROPE_FACT},
    lean_identity=_ROPE_FACT + " ∧\n" + """∃ (Ω : Type) (_ : MeasureSpace Ω) (_ : IsProbabilityMeasure (volume : Measure Ω)) (a b a' b' : Ω → ℝ),
  Integrable (fun ω => a ω * b ω) ∧ Integrable (fun ω => a ω ^ 2) ∧ Integrable (fun ω => b ω ^ 2) ∧
  ∫ ω, a ω * b ω = 0 ∧ ∫ ω, a ω ^ 2 = ∫ ω, b ω ^ 2 ∧ ∫ ω, a ω ^ 2 = 1 ∧
  Integrable (fun ω => a ω * a' ω) ∧ Integrable (fun ω => a ω * b' ω) ∧
  Integrable (fun ω => b ω * a' ω) ∧ Integrable (fun ω => b ω * b' ω) ∧
  ∫ ω, a ω * a' ω = 0 ∧ ∫ ω, a ω * b' ω = 0 ∧ ∫ ω, b ω * a' ω = 0 ∧ ∫ ω, b ω * b' ω = 0
""",
)

CLAIMS = (SLICE_FLIP_ZERO_CROSS_MOMENT, NORM_ODD_IN_SLICE, ROPE_PAIR_ZERO_CROSS_MOMENT)

__all__ = claim_exports(globals())
