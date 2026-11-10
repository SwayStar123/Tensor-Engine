"""Init sign-flip symmetry facts `measurable.py` relies on: a flipped slice has zero cross moment with what it does
not touch, a normalisation is odd in any negated set of entries, and a RoPE rotation keeps pairs with zero cross
moments and equal second moments so.

Lean: statements generated into `formal/TensorEngine/Generated/SignFlip.lean`; proofs in
`formal/TensorEngine/Proofs/SignFlip.lean`; the ops they are about are `Ops.rmsnorm`, `Ops.rmsnormGain`,
`Ops.l2norm`, `Ops.l2normGain` and, for RoPE, `Ops.rope` (all over ℝ)."""
from __future__ import annotations

from .core import PROBABILITY, Claim, claim_exports

AREA = "SignFlip"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.AdamPositions.Witness", "TensorEngine.OpsReal.Norm")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")
EXTRA_THEOREMS: tuple[str, ...] = ()

SLICE_FLIP_ZERO_CROSS_MOMENT = Claim(
    name="slice_flip_zero_cross_moment",
    used_by=("measurable (a slice-flipped tensor's entries have zero pairwise cross moments, entries differing along "
             "one axis of a multi-axis grid: `measurable.uncorrelated_along`)"),
    statement=("Real random variables X, Y with (X, Y) =d (-X, Y) (negating the parameter slice that X reads alone "
               "preserves the init law and leaves Y unchanged) and X Y integrable have the raw cross moment E[X Y] = "
               "0 (no means are subtracted: the engine's second moments expand in raw cross moments). Integrability of "
               "the product (finite second moments of the init draws) is a hypothesis per data value, not decided by "
               "the engine. Non-vacuous: X ~ N(0, 1), Y = X^2 (zero cross moment yet dependent, E X^2 = 1, E Y = 1) "
               "meets every hypothesis."),
    terms=(),
    lean_identity="(" + PROBABILITY + """
  (X Y : Ω → ℝ),
  IdentDistrib (fun ω => (X ω, Y ω)) (fun ω => (-X ω, Y ω)) volume volume →
  Integrable (fun ω => X ω * Y ω) → ∫ ω, X ω * Y ω = 0) ∧
  ∃ (Ω : Type) (_ : MeasureSpace Ω) (_ : IsProbabilityMeasure (volume : Measure Ω)) (X Y : Ω → ℝ),
    IdentDistrib (fun ω => (X ω, Y ω)) (fun ω => (-X ω, Y ω)) volume volume ∧
    Integrable (fun ω => X ω * Y ω) ∧ ∫ ω, X ω ^ 2 = 1 ∧ ∫ ω, Y ω = 1 ∧ Y = fun ω => X ω ^ 2
""",
)

NORM_ODD_IN_SLICE = Claim(
    name="norm_odd_in_slice",
    used_by=("primitives.norm.Norm.flip_local (an uncentred eps-added rms / l2 normalisation passes a slice flip, a "
             "block of a group or whole groups; the clamped l2 `x / clamp_min(||x||, eps)` is not covered)"),
    statement=("Over ℝ and for every eps, as executed (`Ops.rmsnorm`, `Ops.rmsnormGain`, `Ops.l2norm`, "
               "`Ops.l2normGain`: x_i / sqrt(statistic + eps) (* g_i), the statistic a sum of squares, hence invariant "
               "under negating any set of entries): negating the entries of any set S of the normalised group (one "
               "entry, a block, the whole group) negates exactly the outputs in S and leaves the others unchanged, "
               "for any gain g. No hypotheses. The clamp variant (x / clamp_min(||x||, eps)) is not covered."),
    terms=(),
    lean_identity="""
∀ (n : ℕ) (eps : ℝ) (g x : Fin n → ℝ) (S : Finset (Fin n)) (i : Fin n),
  let x' := fun j => if j ∈ S then -x j else x j
  (Ops.rmsnorm eps x' i = if i ∈ S then -Ops.rmsnorm eps x i else Ops.rmsnorm eps x i) ∧
  (Ops.rmsnormGain eps g x' i = if i ∈ S then -Ops.rmsnormGain eps g x i else Ops.rmsnormGain eps g x i) ∧
  (Ops.l2norm eps x' i = if i ∈ S then -Ops.l2norm eps x i else Ops.l2norm eps x i) ∧
  (Ops.l2normGain eps g x' i = if i ∈ S then -Ops.l2normGain eps g x i else Ops.l2normGain eps g x i)
""",
)

ROPE_PAIR_ZERO_CROSS_MOMENT = Claim(
    name="rope_pair_zero_cross_moment",
    used_by=("primitives.rope.Rope.uncorrelated_through (a rotation keeps pairs with zero cross moments and equal "
             "second moments so)"),
    statement=("Raw moments, no means needed; integrability of the products (finite second moments of the init draws) "
               "is a hypothesis per data value, not decided by the engine. (1), (2) are on the executed `Ops.rope` "
               "over ℝ (rotate-half: pair i = entries i and i + h, angle t * base^(-2 i / d), c^2 + s^2 = 1 by "
               "`Real.cos_sq_add_sin_sq`), for any base and position. (1) For a pair (a, b) with a b, a^2, b^2 "
               "integrable, E[a b] = 0, E a^2 = E b^2: the output pair (p, q) has E[p q] = 0 and E p^2 = E q^2 = "
               "E a^2. (2) For pair i of x at position t and pair i' of x' at position t' (any i, i', t, t'; x' = x "
               "allowed) with every cross moment between the pairs' entries zero (products integrable): every cross "
               "moment between the output pairs' entries is zero. (3) The same for any rotation (a, b) -> "
               "(c a - s b, s a + c b) with c^2 + s^2 = 1, which includes the inverse RoPE (`torch_ops.rope` with "
               "inverse=True: the forward map with sin negated, i.e. (c, -s)). Non-vacuous: four independent N(0, 1) "
               "(two pairs) meet every hypothesis on the pairs."),
    terms=(),
    lean_identity="""
(∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {h : ℕ} (X : Fin (h + h) → Ω → ℝ)
  (base : ℝ) (t : ℕ) (i : Fin h),
  let Y := fun j ω => Ops.rope base t h (fun k => X k ω) j
  Integrable (fun ω => X (Fin.castAdd h i) ω * X (Fin.natAdd h i) ω) →
  Integrable (fun ω => X (Fin.castAdd h i) ω ^ 2) → Integrable (fun ω => X (Fin.natAdd h i) ω ^ 2) →
  ∫ ω, X (Fin.castAdd h i) ω * X (Fin.natAdd h i) ω = 0 →
  ∫ ω, X (Fin.castAdd h i) ω ^ 2 = ∫ ω, X (Fin.natAdd h i) ω ^ 2 →
  ∫ ω, Y (Fin.castAdd h i) ω * Y (Fin.natAdd h i) ω = 0 ∧
    ∫ ω, Y (Fin.castAdd h i) ω ^ 2 = ∫ ω, Y (Fin.natAdd h i) ω ^ 2 ∧
    ∫ ω, Y (Fin.castAdd h i) ω ^ 2 = ∫ ω, X (Fin.castAdd h i) ω ^ 2) ∧
(∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {h : ℕ}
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
  ∫ ω, Y (Fin.natAdd h i) ω * Y' (Fin.natAdd h i') ω = 0) ∧
(∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] (a b : Ω → ℝ) (c s : ℝ),
  Integrable (fun ω => a ω * b ω) → Integrable (fun ω => a ω ^ 2) → Integrable (fun ω => b ω ^ 2) →
  ∫ ω, a ω * b ω = 0 → ∫ ω, a ω ^ 2 = ∫ ω, b ω ^ 2 → c ^ 2 + s ^ 2 = 1 →
  ∫ ω, (c * a ω - s * b ω) * (s * a ω + c * b ω) = 0 ∧
    ∫ ω, (c * a ω - s * b ω) ^ 2 = ∫ ω, (s * a ω + c * b ω) ^ 2 ∧
    ∫ ω, (c * a ω - s * b ω) ^ 2 = ∫ ω, a ω ^ 2) ∧
(∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] (a b a' b' : Ω → ℝ) (c s c' s' : ℝ),
  Integrable (fun ω => a ω * a' ω) → Integrable (fun ω => a ω * b' ω) →
  Integrable (fun ω => b ω * a' ω) → Integrable (fun ω => b ω * b' ω) →
  ∫ ω, a ω * a' ω = 0 → ∫ ω, a ω * b' ω = 0 → ∫ ω, b ω * a' ω = 0 → ∫ ω, b ω * b' ω = 0 →
  ∫ ω, (c * a ω - s * b ω) * (c' * a' ω - s' * b' ω) = 0 ∧
  ∫ ω, (c * a ω - s * b ω) * (s' * a' ω + c' * b' ω) = 0 ∧
  ∫ ω, (s * a ω + c * b ω) * (c' * a' ω - s' * b' ω) = 0 ∧
  ∫ ω, (s * a ω + c * b ω) * (s' * a' ω + c' * b' ω) = 0) ∧
∃ (Ω : Type) (_ : MeasureSpace Ω) (_ : IsProbabilityMeasure (volume : Measure Ω)) (a b a' b' : Ω → ℝ),
  Integrable (fun ω => a ω * b ω) ∧ Integrable (fun ω => a ω ^ 2) ∧ Integrable (fun ω => b ω ^ 2) ∧
  ∫ ω, a ω * b ω = 0 ∧ ∫ ω, a ω ^ 2 = ∫ ω, b ω ^ 2 ∧ ∫ ω, a ω ^ 2 = 1 ∧
  Integrable (fun ω => a ω * a' ω) ∧ Integrable (fun ω => a ω * b' ω) ∧
  Integrable (fun ω => b ω * a' ω) ∧ Integrable (fun ω => b ω * b' ω) ∧
  ∫ ω, a ω * a' ω = 0 ∧ ∫ ω, a ω * b' ω = 0 ∧ ∫ ω, b ω * a' ω = 0 ∧ ∫ ω, b ω * b' ω = 0
""",
)

CLAIMS = (SLICE_FLIP_ZERO_CROSS_MOMENT, NORM_ODD_IN_SLICE, ROPE_PAIR_ZERO_CROSS_MOMENT)

__all__ = claim_exports(globals())
