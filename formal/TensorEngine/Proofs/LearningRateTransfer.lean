/- Deterministic core of learning-rate transfer.

The network-specific task is to put the finite-width and limiting losses into `UniformError`.
The results below then turn that event into argmin transfer, and a `n⁻¹/²` uniform loss
error into the characteristic `n⁻¹/⁴` argmin rate under quadratic growth. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.MeasureTheory.MeasurableSpace.Defs
import Mathlib.Order.Interval.Set.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

open Set MeasureTheory

namespace TensorEngine.LearningRateTransfer

/-- `x` minimises `f` on the closed learning-rate interval `[a,b]`. -/
def IsArgminOn (f : ℝ → ℝ) (a b x : ℝ) : Prop :=
  x ∈ Icc a b ∧ ∀ y ∈ Icc a b, f x ≤ f y

/-- Uniform loss error on `[a,b]`, written without a supremum or continuity assumptions. -/
def UniformError (f g : ℝ → ℝ) (a b ε : ℝ) : Prop :=
  ∀ x ∈ Icc a b, |f x - g x| ≤ ε

/-- The quantitative deterministic argmin lemma.  No uniqueness assumption is hidden:
quadratic growth itself separates the stated limiting minimiser from every other point. -/
theorem argmin_distance_sq_le (f g : ℝ → ℝ) (a b xStar x ε c : ℝ)
    (hxStar : xStar ∈ Icc a b) (hx : IsArgminOn f a b x)
    (hgrowth : ∀ y ∈ Icc a b, c * |y - xStar| ^ 2 ≤ g y - g xStar)
    (herr : UniformError f g a b ε) :
    c * |x - xStar| ^ 2 ≤ 2 * ε := by
  have hfx := hx.2 xStar hxStar
  have hex := herr x hx.1
  have hestar := herr xStar hxStar
  have hlow : g x - ε ≤ f x := by
    rw [abs_le] at hex
    linarith [hex.1]
  have hupp : f xStar ≤ g xStar + ε := by
    rw [abs_le] at hestar
    linarith [hestar.2]
  linarith [hgrowth x hx.1]

/-- A uniform `C / √n` loss bound gives an `n⁻¹/⁴` argmin bound. -/
theorem argmin_fourth_root_rate (f g : ℝ → ℝ) (a b xStar x C c n : ℝ)
    (hn : 0 < n) (hc : 0 < c) (hC : 0 ≤ C)
    (hxStar : xStar ∈ Icc a b) (hx : IsArgminOn f a b x)
    (hgrowth : ∀ y ∈ Icc a b, c * |y - xStar| ^ 2 ≤ g y - g xStar)
    (herr : UniformError f g a b (C / Real.sqrt n)) :
    |x - xStar| ≤ Real.sqrt (2 * C / c) / n ^ (1 / 4 : ℝ) := by
  have hn0 : 0 ≤ n := le_of_lt hn
  have hsqrt : 0 < Real.sqrt n := Real.sqrt_pos.2 hn
  have hsq := argmin_distance_sq_le f g a b xStar x (C / Real.sqrt n) c hxStar hx hgrowth herr
  have hnon : 0 ≤ |x - xStar| := abs_nonneg _
  have hcroot : 0 ≤ Real.sqrt (2 * C / c) := Real.sqrt_nonneg _
  have hnq : 0 < n ^ (1 / 4 : ℝ) := Real.rpow_pos_of_pos hn _
  have hrad : 0 ≤ 2 * C / c := div_nonneg (mul_nonneg (by norm_num) hC) (le_of_lt hc)
  have hpow : n ^ (1 / 2 : ℝ) = (n ^ (1 / 4 : ℝ)) ^ 2 := by
    rw [← Real.rpow_natCast]
    rw [← Real.rpow_mul hn0]
    norm_num
  have hsqrtn : Real.sqrt n = (n ^ (1 / 4 : ℝ)) ^ 2 := by
    rw [Real.sqrt_eq_rpow, hpow]
  have : |x - xStar| ^ 2 ≤ (Real.sqrt (2 * C / c) / n ^ (1 / 4 : ℝ)) ^ 2 := by
    rw [div_pow, Real.sq_sqrt hrad]
    rw [div_div, ← hsqrtn]
    apply (le_div_iff₀ (mul_pos hc hsqrt)).2
    calc
      |x - xStar| ^ 2 * (c * Real.sqrt n) =
          (c * |x - xStar| ^ 2) * Real.sqrt n := by ring
      _ ≤ (2 * (C / Real.sqrt n)) * Real.sqrt n :=
        mul_le_mul_of_nonneg_right hsq hsqrt.le
      _ = 2 * C := by field_simp
  exact (sq_le_sq₀ hnon (div_nonneg hcroot hnq.le)).mp this

/-- Event form of argmin transfer: a bad argmin is contained in the event where the
uniform loss error exceeds the quadratic-growth margin.  This avoids any unnecessary
measurability assumption on a selected argmin. -/
theorem bad_argmin_subset_uniform_bad {Ω : Type*} (loss : Ω → ℝ → ℝ) (limit : ℝ → ℝ)
    (eta : Ω → ℝ) (a b xStar c δ : ℝ) (hc : 0 < c) (hδ : 0 < δ)
    (hxStar : xStar ∈ Icc a b)
    (harg : ∀ ω, IsArgminOn (loss ω) a b (eta ω))
    (hgrowth : ∀ y ∈ Icc a b, c * |y - xStar| ^ 2 ≤ limit y - limit xStar) :
    {ω | δ ≤ |eta ω - xStar|} ⊆
      {ω | ¬ UniformError (loss ω) limit a b (c * δ ^ 2 / 4)} := by
  intro ω hfar hgood
  have hbound := argmin_distance_sq_le (loss ω) limit a b xStar (eta ω)
    (c * δ ^ 2 / 4) c hxStar (harg ω) hgrowth hgood
  have habs : 0 ≤ |eta ω - xStar| := abs_nonneg _
  have : δ ^ 2 ≤ |eta ω - xStar| ^ 2 := (sq_le_sq₀ hδ.le habs).2 hfar
  have hpos : 0 < c * δ ^ 2 := mul_pos hc (sq_pos_of_pos hδ)
  have hle : c * δ ^ 2 ≤ c * |eta ω - xStar| ^ 2 :=
    mul_le_mul_of_nonneg_left this hc.le
  nlinarith

/-- A concrete nondegenerate witness: the limiting loss `(η-1)²` has interior
minimiser `1` on `[1/2,2]` and quadratic-growth constant one. -/
theorem quadratic_witness :
    (1 : ℝ) ∈ Ioo (1 / 2 : ℝ) 2 ∧
      IsArgminOn (fun η : ℝ => (η - 1) ^ 2) (1 / 2) 2 1 ∧
      (∀ η ∈ Icc (1 / 2 : ℝ) 2,
        1 * |η - 1| ^ 2 ≤ (η - 1) ^ 2 - ((1 : ℝ) - 1) ^ 2) := by
  constructor
  · norm_num
  constructor
  · constructor
    · norm_num
    intro y hy
    simpa using sq_nonneg (y - 1)
  intro y hy
  rw [one_mul, sq_abs]
  ring_nf
  exact le_rfl

end TensorEngine.LearningRateTransfer

#print axioms TensorEngine.LearningRateTransfer.argmin_distance_sq_le
#print axioms TensorEngine.LearningRateTransfer.argmin_fourth_root_rate
#print axioms TensorEngine.LearningRateTransfer.bad_argmin_subset_uniform_bad
#print axioms TensorEngine.LearningRateTransfer.quadratic_witness
