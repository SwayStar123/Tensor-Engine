/- Stability of programs (round 3): the Gaussian tail of a bilinear form of a Gaussian matrix.

   `map_sum_gaussian`: Σ_k c_k w_k of iid N(0, 1) entries is N(0, Σ c_k²) (characteristic functions).
   `gaussian_tail`: P(Z ≥ s) ≤ exp(−s²/2) for Z ~ N(0, v), v ≤ 1, s ≥ 0 (Chernoff with the Gaussian mgf).
   `bilinear_tail`: P(Σ_ij u_i W_ij v_j ≥ s) ≤ exp(−s²/2) for one matrix W of the family `matsLaw` when
   ‖u‖² ‖v‖² ≤ 1. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Defs

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.Stab

/-- A linear functional Σ_k w_k c_k of iid N(0, 1) entries has law N(0, Σ_k c_k²). -/
lemma map_sum_gaussian {ι : Type*} [Fintype ι] (c : ι → ℝ) :
    (Measure.pi fun _ : ι => gaussianReal 0 1).map (fun w => ∑ k, w k * c k)
      = gaussianReal 0 (∑ k, c k ^ 2).toNNReal := by
  have hmeas : Measurable (fun w : ι → ℝ => ∑ k, w k * c k) := by fun_prop
  apply Measure.ext_of_charFun
  funext t
  rw [charFun_apply_real, integral_map hmeas.aemeasurable (by fun_prop), charFun_gaussianReal]
  have hprod : ∀ w : ι → ℝ, Complex.exp (↑t * ↑(∑ k, w k * c k) * Complex.I)
      = ∏ k, Complex.exp (↑(t * c k) * ↑(w k) * Complex.I) := by
    intro w
    rw [← Complex.exp_sum]
    congr 1
    push_cast
    rw [Finset.mul_sum, Finset.sum_mul]
    refine Finset.sum_congr rfl fun k _ => ?_
    ring
  simp_rw [hprod]
  rw [integral_fintype_prod_eq_prod (𝕜 := ℂ) (fun k (x : ℝ) => Complex.exp (↑(t * c k) * ↑x * Complex.I))]
  simp_rw [← charFun_apply_real, charFun_gaussianReal, ← Complex.exp_sum]
  congr 1
  have hV : (((∑ k, c k ^ 2).toNNReal : ℝ) : ℂ) = ((∑ k, c k ^ 2 : ℝ) : ℂ) := by
    rw [Real.coe_toNNReal _ (by positivity)]
  rw [hV]
  push_cast
  have hk : ∀ k, (↑t * ↑(c k) * 0 * Complex.I - 1 * (↑t * ↑(c k)) ^ 2 / 2 : ℂ)
      = -((c k : ℂ) ^ 2 * (t : ℂ) ^ 2 / 2) := fun k => by ring
  simp_rw [hk]
  rw [Finset.sum_neg_distrib, ← Finset.sum_div, ← Finset.sum_mul]
  ring

/-- Gaussian upper tail: P(Z ≥ s) ≤ exp(−s²/2) for Z ~ N(0, v) with v ≤ 1 and s ≥ 0. -/
lemma gaussian_tail {v : NNReal} (hv : (v : ℝ) ≤ 1) {s : ℝ} (hs : 0 ≤ s) :
    gaussianReal 0 v {x | s ≤ x} ≤ ENNReal.ofReal (Real.exp (-(s ^ 2) / 2)) := by
  have h := measure_ge_le_exp_mul_mgf (μ := gaussianReal 0 v) (X := id) s hs
    (by simpa using integrable_exp_mul_gaussianReal (μ := 0) (v := v) s)
  rw [mgf_id_gaussianReal] at h
  have h2 : Real.exp (-s * s) * Real.exp (0 * s + v * s ^ 2 / 2) ≤ Real.exp (-(s ^ 2) / 2) := by
    rw [← Real.exp_add]
    apply Real.exp_le_exp.2
    have := mul_le_mul_of_nonneg_right hv (sq_nonneg s)
    nlinarith
  rw [← ofReal_measureReal]
  exact ENNReal.ofReal_le_ofReal (h.trans h2)

/-- Tail of the bilinear form uᵀ W v of matrix w of the family: P(uᵀ W v ≥ s) ≤ exp(−s²/2) when
    (Σ u_i²)(Σ v_j²) ≤ 1 and s ≥ 0. -/
lemma bilinear_tail {M n : ℕ} (w : Fin M) (u v : Fin n → ℝ) (huv : (∑ i, u i ^ 2) * (∑ j, v j ^ 2) ≤ 1)
    {s : ℝ} (hs : 0 ≤ s) :
    matsLaw M n {Ws | s ≤ ∑ i, ∑ j, u i * Ws (w, i, j) * v j} ≤ ENNReal.ofReal (Real.exp (-(s ^ 2) / 2)) := by
  classical
  set c : Idx M n → ℝ := fun k => if k.1 = w then u k.2.1 * v k.2.2 else 0 with hc_def
  have hY : ∀ Ws : Idx M n → ℝ, ∑ i, ∑ j, u i * Ws (w, i, j) * v j = ∑ k, Ws k * c k := by
    intro Ws
    rw [Fintype.sum_prod_type]
    simp_rw [Fintype.sum_prod_type]
    simp only [hc_def, mul_ite, mul_zero]
    rw [Finset.sum_eq_single w (fun b _ hb => by simp [hb]) (by simp)]
    simp only [ite_true]
    refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
  have hc : ∑ k, c k ^ 2 = (∑ i, u i ^ 2) * (∑ j, v j ^ 2) := by
    rw [Fintype.sum_prod_type]
    simp_rw [Fintype.sum_prod_type]
    simp only [hc_def, ite_pow, zero_pow two_ne_zero]
    rw [Finset.sum_eq_single w (fun b _ hb => by simp [hb]) (by simp)]
    simp only [ite_true]
    rw [Finset.sum_mul_sum]
    refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
  have hmeas : Measurable (fun Ws : Idx M n → ℝ => ∑ k, Ws k * c k) := by fun_prop
  calc matsLaw M n {Ws | s ≤ ∑ i, ∑ j, u i * Ws (w, i, j) * v j}
      = matsLaw M n ((fun Ws : Idx M n → ℝ => ∑ k, Ws k * c k) ⁻¹' Set.Ici s) := by
        congr 1
        ext Ws
        simp [hY]
    _ = ((matsLaw M n).map (fun Ws : Idx M n → ℝ => ∑ k, Ws k * c k)) (Set.Ici s) :=
        (Measure.map_apply hmeas measurableSet_Ici).symm
    _ = gaussianReal 0 (∑ k, c k ^ 2).toNNReal {x | s ≤ x} := by
        rw [matsLaw, map_sum_gaussian]
        rfl
    _ ≤ _ := gaussian_tail (by rw [Real.coe_toNNReal _ (by positivity), hc]; exact huv) hs

end TensorEngine.Programs.Stab
