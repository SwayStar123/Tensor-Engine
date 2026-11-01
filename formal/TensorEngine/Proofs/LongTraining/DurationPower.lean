/- The shrinking-step contraction estimate used by the executed-network duration theorem. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Tactic

open Filter

noncomputable section

namespace TensorEngine.LongTraining

lemma contraction_pow_rational {x : ℝ} (hx : 0 ≤ x) (hx1 : x ≤ 1) (t : ℕ) :
    (1 - x) ^ t ≤ 1 / (1 + t * x) := by
  have h : (1 - x) ^ t * (1 + t * x) ≤ 1 := by
    induction t with
    | zero => simp
    | succ t ih =>
      have hp : 0 ≤ (1 - x) ^ t := pow_nonneg (by linarith) _
      have hn : 0 ≤ (t : ℝ) := Nat.cast_nonneg t
      have he : 0 ≤ (1 - x) ^ t * ((t : ℝ) + 1) * x ^ 2 := by positivity
      rw [pow_succ, Nat.cast_add, Nat.cast_one]
      nlinarith
  exact (le_div_iff₀ (by positivity)).2 (by simpa using h)

lemma duration_contraction_bound {η : ℝ} (hη : 0 ≤ η) (hη1 : η ≤ 1) {T : ℕ} (hT : 1 ≤ T) :
    (1 - η / Real.sqrt T) ^ T ≤ 1 / (1 + η * Real.sqrt T) := by
  have hn : (1 : ℝ) ≤ T := by exact_mod_cast hT
  have hs : 1 ≤ Real.sqrt T := (Real.le_sqrt (by norm_num) (by positivity)).2 (by simpa using hn)
  have hs0 : 0 < Real.sqrt T := by linarith
  have hx : η / Real.sqrt T ≤ 1 := (div_le_one hs0).2 (hη1.trans hs)
  have h := contraction_pow_rational (div_nonneg hη (le_of_lt hs0)) hx T
  have he : (T : ℝ) * (η / Real.sqrt T) = η * Real.sqrt T := by
    have hsq := Real.sq_sqrt (by positivity : (0 : ℝ) ≤ T)
    field_simp
    nlinarith
  simpa only [he] using h

lemma duration_contraction_tendsto {η : ℝ} (hη : 0 < η) (hη1 : η ≤ 1)
    {T : ℕ → ℕ} (hT : Tendsto T atTop atTop) :
    Tendsto (fun k => (1 - η / Real.sqrt (T k)) ^ T k) atTop (nhds 0) := by
  have hs : Tendsto (fun k => Real.sqrt (T k : ℝ)) atTop atTop :=
    Real.tendsto_sqrt_atTop.comp (tendsto_natCast_atTop_atTop.comp hT)
  have hden : Tendsto (fun k => 1 + η * Real.sqrt (T k : ℝ)) atTop atTop :=
    tendsto_const_nhds.add_atTop (hs.const_mul_atTop hη)
  have hu : Tendsto (fun k => 1 / (1 + η * Real.sqrt (T k : ℝ))) atTop (nhds 0) :=
    by simpa only [one_div, Function.comp_def] using tendsto_inv_atTop_zero.comp hden
  have hev : ∀ᶠ k in atTop, 1 ≤ T k := hT.eventually (eventually_ge_atTop 1)
  apply squeeze_zero' _ _ hu
  · filter_upwards [hev] with k hk
    have hn : (1 : ℝ) ≤ T k := by exact_mod_cast hk
    have hs1 : 1 ≤ Real.sqrt (T k : ℝ) :=
      (Real.le_sqrt (by norm_num) (by positivity)).2 (by simpa using hn)
    have hx : η / Real.sqrt (T k : ℝ) ≤ 1 :=
      (div_le_one (by linarith)).2 (hη1.trans hs1)
    exact pow_nonneg (by linarith) _
  · filter_upwards [hev] with k hk
    exact duration_contraction_bound hη.le hη1 hk

end TensorEngine.LongTraining
