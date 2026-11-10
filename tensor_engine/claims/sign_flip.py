"""Init sign-flip symmetry facts `measurable.py` relies on: a flipped slice is uncorrelated with what it does not
touch, a normalisation is odd in each entry alone, and a RoPE rotation keeps uncorrelated equal-moment pairs so.

Lean: statements generated into `formal/TensorEngine/Generated/SignFlip.lean`; proofs in
`formal/TensorEngine/Proofs/SignFlip.lean`; the ops they are about are `Ops.rmsnorm`, `Ops.rmsnormGain`,
`Ops.l2norm`, `Ops.l2normGain` (over ℝ) and, for RoPE, the per-pair map transcribed in `rope_pair_uncorrelated`."""
from __future__ import annotations

from .core import PROBABILITY, Claim, claim_exports

AREA = "SignFlip"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.AdamPositions.Witness", "TensorEngine.OpsReal.Norm")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")
EXTRA_THEOREMS: tuple[str, ...] = ()

SLICE_FLIP_UNCORRELATED = Claim(
    name="slice_flip_uncorrelated",
    used_by="measurable (a slice-flipped tensor's entries pairwise uncorrelated: `measurable.uncorrelated_along`)",
    statement=("Real random variables X, Y with (X, Y) =d (-X, Y) (negating the parameter slice that X reads alone "
               "preserves the init law and leaves Y unchanged) and X Y integrable have E[X Y] = 0. Non-vacuous: X ~ "
               "N(0, 1), Y = X^2 (uncorrelated yet dependent, E X^2 = 1, E Y = 1) meets every hypothesis."),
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

NORM_ODD_IN_ENTRY = Claim(
    name="norm_odd_in_entry",
    used_by="primitives.norm.Norm.flip_local (an uncentred rms / l2 normalisation passes a slice flip)",
    statement=("Over ℝ and for every eps, as executed (`Ops.rmsnorm`, `Ops.rmsnormGain`, `Ops.l2norm`, "
               "`Ops.l2normGain`: x_i / sqrt(statistic + eps) (* g_i), the statistic a sum of squares, hence even in "
               "every entry): negating input entry e negates output entry e and leaves every other output entry "
               "unchanged, for any gain g. No hypotheses: a universal identity."),
    terms=(),
    lean_identity="""
∀ (n : ℕ) (eps : ℝ) (g x : Fin n → ℝ) (e i : Fin n),
  let x' := Function.update x e (-x e)
  (Ops.rmsnorm eps x' i = if i = e then -Ops.rmsnorm eps x i else Ops.rmsnorm eps x i) ∧
  (Ops.rmsnormGain eps g x' i = if i = e then -Ops.rmsnormGain eps g x i else Ops.rmsnormGain eps g x i) ∧
  (Ops.l2norm eps x' i = if i = e then -Ops.l2norm eps x i else Ops.l2norm eps x i) ∧
  (Ops.l2normGain eps g x' i = if i = e then -Ops.l2normGain eps g x i else Ops.l2normGain eps g x i)
""",
)

ROPE_PAIR_UNCORRELATED = Claim(
    name="rope_pair_uncorrelated",
    used_by="primitives.rope.Rope.uncorrelated_through (a rotation keeps uncorrelated equal-moment pairs so)",
    statement=("The per-pair map of `torch_ops.rope` (lines 339-342: x1, x2 = x[..., :d/2], x[..., d/2:]; forward "
               "(x1 cos - x2 sin, x1 sin + x2 cos), inverse (x1 cos + x2 sin, -x1 sin + x2 cos), the forward with sin "
               "negated), written rot c s (a, b) = (c a - s b, s a + c b) with c^2 + s^2 = 1 (c, s = cos, sin of the "
               "pair's angle; the inverse is s -> -s). (1) For a, b with a b, a^2, b^2 integrable, E[a b] = 0 and "
               "E a^2 = E b^2: the rotated entries p, q have E[p q] = 0 and E p^2 = E q^2 = E a^2. (2) For two pairs (a, b), "
               "(a', b') with every cross moment E[u v'] = 0 (u in {a, b}, v in {a', b'}, products integrable) and any "
               "two rotations, every cross moment of the rotated pairs is 0. Non-vacuous: four independent N(0, 1) "
               "(two pairs) meet every hypothesis on the pairs (rotations are then any c, s with c^2 + s^2 = 1)."),
    terms=(),
    lean_identity="""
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

CLAIMS = (SLICE_FLIP_UNCORRELATED, NORM_ODD_IN_ENTRY, ROPE_PAIR_UNCORRELATED)

__all__ = claim_exports(globals())
