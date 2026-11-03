import Mathlib.Analysis.InnerProductSpace.PiL2
import TensorEngine.Proofs.Programs.Stability.Defs
import TensorEngine.Proofs.RatesGeneral.Width

/-! The pathwise coupling step and the L² Minkowski lemma of the used-once rate (plain functions, no program data).

`rms v = √(ms v)` is the root mean square of a width-n vector (`Programs.Stab.ms`). -/

open MeasureTheory

noncomputable section

namespace TensorEngine.Rates

open TensorEngine.Programs.Stab
open TensorEngine.RatesGen

/-- rms v = ‖v‖₂ / √n. -/
lemma sqrt_ms_eq {n : ℕ} (v : Fin n → ℝ) :
    Real.sqrt (ms v) = ‖(WithLp.toLp 2 v : EuclideanSpace ℝ (Fin n))‖ / Real.sqrt n := by
  rw [ms, Real.sqrt_div (Finset.sum_nonneg fun i _ => sq_nonneg _), EuclideanSpace.norm_eq]
  simp

/-- Reverse triangle inequality for rms: |rms a − rms b| ≤ rms (a − b). -/
lemma abs_sqrt_ms_sub_le {n : ℕ} (a b : Fin n → ℝ) :
    |Real.sqrt (ms a) - Real.sqrt (ms b)| ≤ Real.sqrt (ms (a - b)) := by
  simp only [sqrt_ms_eq]
  rw [← sub_div, abs_div, abs_of_nonneg (Real.sqrt_nonneg _)]
  refine div_le_div_of_nonneg_right ?_ (Real.sqrt_nonneg _)
  exact (abs_norm_sub_norm_le _ _).trans_eq (by congr 1)

/-- rms is monotone in the pointwise absolute value. -/
lemma sqrt_ms_le_of_abs_le {n : ℕ} {a b : Fin n → ℝ} (h : ∀ i, |a i| ≤ |b i|) :
    Real.sqrt (ms a) ≤ Real.sqrt (ms b) := by
  refine Real.sqrt_le_sqrt (div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) n.cast_nonneg)
  exact sq_le_sq.2 (h i)

/-- **The pathwise step.** φ Lipschitz through the linear functional w, x* the ideal instruction input
    (columns r*_j Ξ_j), and r̂_k = |σ| rms φ(r̂_j Ξ_j rows): |r̂_k − |σ| √G| ≤
    |σ| (L rms_i |Σ_j w_j (r̂_j − r*_j) Ξ_j i| + |rms x* − √G|). -/
theorem abs_rHat_sub_le {n k : ℕ} (σ L G : ℝ) (hL : 0 ≤ L) (f : (Fin k → ℝ) → ℝ) (w : Fin k → ℝ)
    (hf : ∀ u u', |f u - f u'| ≤ L * |∑ j, w j * (u j - u' j)|) (rHat rStar : Fin k → ℝ)
    (Ξ : Fin k → Fin n → ℝ) (xs : Fin n → ℝ) (hxs : ∀ i, xs i = f fun j => rStar j * Ξ j i) :
    |(|σ| * Real.sqrt (ms fun i => f fun j => rHat j * Ξ j i)) - |σ| * Real.sqrt G|
      ≤ |σ| * (L * Real.sqrt (ms fun i => ∑ j, w j * ((rHat j - rStar j) * Ξ j i))
        + |Real.sqrt (ms xs) - Real.sqrt G|) := by
  set x : Fin n → ℝ := fun i => f fun j => rHat j * Ξ j i with hx
  set d : Fin n → ℝ := fun i => ∑ j, w j * ((rHat j - rStar j) * Ξ j i) with hd
  have h1 : Real.sqrt (ms (x - xs)) ≤ L * Real.sqrt (ms d) := by
    have hs : Real.sqrt (ms fun i => L * d i) = L * Real.sqrt (ms d) := by
      rw [← Real.sqrt_sq hL, ← Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hL]
      congr 1
      simp only [ms, mul_pow, ← Finset.mul_sum, mul_div_assoc]
    rw [← hs]
    refine sqrt_ms_le_of_abs_le fun i => ?_
    rw [Pi.sub_apply, hx, hxs i, abs_mul, abs_of_nonneg hL]
    refine (hf _ _).trans_eq ?_
    simp [hd, ← sub_mul]
  rw [← mul_sub, abs_mul, abs_abs]
  refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
  calc |Real.sqrt (ms x) - Real.sqrt G|
      ≤ |Real.sqrt (ms x) - Real.sqrt (ms xs)| + |Real.sqrt (ms xs) - Real.sqrt G| := abs_sub_le _ _ _
    _ ≤ _ := add_le_add ((abs_sqrt_ms_sub_le _ _).trans h1) le_rfl

/-- **L² Minkowski.** E a² ≤ A and E b² ≤ B (lower integrals) give E (a + b)² ≤ (√A + √B)². -/
theorem lintegral_sq_add_le {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) {a b : Ω → ℝ}
    (ha : AEMeasurable a μ) (hb : AEMeasurable b μ) {A B : ℝ}
    (hA : ∫⁻ ω, ENNReal.ofReal (a ω ^ 2) ∂μ ≤ ENNReal.ofReal A)
    (hB : ∫⁻ ω, ENNReal.ofReal (b ω ^ 2) ∂μ ≤ ENNReal.ofReal B) :
    ∫⁻ ω, ENNReal.ofReal ((a ω + b ω) ^ 2) ∂μ ≤ ENNReal.ofReal ((Real.sqrt A + Real.sqrt B) ^ 2) := by
  have hab : AEMeasurable (a + b) μ := ha.add hb
  have e : ∀ ω, (a ω + b ω) ^ 2 = ((a + b) ω) ^ 2 := fun ω => rfl
  simp_rw [e]
  rw [lintegral_sq_eq μ hab, ENNReal.ofReal_pow (add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))]
  refine pow_le_pow_left' ?_ 2
  rw [ENNReal.ofReal_add (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)]
  exact (eLpNorm_add_le (by norm_num)).trans
    (add_le_add (eLpNorm_le_sqrt μ ha hA) (eLpNorm_le_sqrt μ hb hB))

end TensorEngine.Rates
