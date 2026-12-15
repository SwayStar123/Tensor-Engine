import Mathlib.Algebra.Order.Star.Real
import TensorEngine.Proofs.Programs.Univ.Layered.Split
import TensorEngine.Proofs.VardimRate.TransposeExponent

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs

/-- Chebyshev at relative tolerance δ for the sum of standard Gaussian squares. -/
private lemma norm_lower {n : ℕ} (δ : ℝ) (hδ : 0 < δ) (hn : 4 ≤ n * δ^2) :
    1 / 2 ≤ stdPi n {x | (1-δ)*n ≤ ∑ j, x j ^ 2} := by
  let S : (Fin n → ℝ) → ℝ := ∑ i : Fin n, fun x : Fin n → ℝ => x i ^ 2
  have hS (x) : S x = ∑ i, x i ^ 2 := sum_apply _ _ _
  have hn' : 0 < (n:ℝ) := by
    by_contra! h
    linarith [mul_nonpos_of_nonpos_of_nonneg h (sq_nonneg δ)]
  have hi (i : Fin n) : MemLp (fun x : Fin n → ℝ => x i ^ 2) 2 (stdPi n) :=
    (Limits.memLp_sq_gaussianReal 1).comp_measurePreserving
      (measurePreserving_eval (fun _ : Fin n => gaussianReal 0 1) i)
  have he : (∫ x, S x ∂stdPi n) = n := by
    simp_rw [hS]
    rw [integral_finsetSum _ fun i _ => (hi i).integrable one_le_two]
    have h (i : Fin n) : (∫ x, x i ^ 2 ∂stdPi n) = 1 :=
      (integral_comp_eval (μ := fun _ : Fin n => gaussianReal 0 1) (i := i)
        (Limits.memLp_sq_gaussianReal 1).aestronglyMeasurable).trans integral_sq_std
    simp [h]
  have hv : variance S (stdPi n) = 2*n := by
    have h := variance_sum_pi (μ := fun _ : Fin n => gaussianReal 0 1)
      (X := fun (_ : Fin n) (x : ℝ) => x ^ 2) (fun _ => Limits.memLp_sq_gaussianReal 1)
    change variance S (stdPi n) = ∑ _ : Fin n, variance (fun x : ℝ => x ^ 2) (gaussianReal 0 1) at h
    rw [h]
    simp [Limits.variance_sq_gaussianReal,mul_comm]
  have h2 : MemLp S 2 (stdPi n) := memLp_finsetSum' _ fun i _ => hi i
  have hcheb := meas_ge_le_variance_div_sq h2 (mul_pos hδ hn')
  rw [he,hv] at hcheb
  let A := {x : Fin n → ℝ | (1-δ)*n ≤ ∑ j, x j ^ 2}
  have hc : stdPi n Aᶜ ≤ 1 / 2 := by
    refine le_trans (measure_mono ?_) (hcheb.trans ?_)
    · intro x hx
      change ¬ (1-δ)*n ≤ ∑ j, x j ^ 2 at hx
      change δ*n ≤ |S x - n|
      rw [hS]
      exact le_trans (by linarith) (neg_le_abs _)
    · refine (ENNReal.ofReal_le_ofReal (show 2*n/(δ*n)^2 ≤ (1:ℝ)/2 from ?_)).trans_eq ?_
      · rw [div_le_iff₀ (by positivity)]
        linarith [mul_le_mul_of_nonneg_right hn hn'.le]
      · rw [ENNReal.ofReal_div_of_pos (by norm_num), ENNReal.ofReal_one, ENNReal.ofReal_ofNat]
  have hA : MeasurableSet A := measurableSet_le measurable_const (by fun_prop)
  refine ENNReal.le_of_add_le_add_right (by finiteness : (1/2:ℝ≥0∞) ≠ ∞) ?_
  rw [ENNReal.add_halves]
  exact (prob_add_prob_compl (μ := stdPi n) hA).symm.le.trans (add_le_add le_rfl hc)

/-- A row selected before drawing the fresh matrix retains 90% of its spike with probability ≥ 1/4. -/
lemma selected_row {n : ℕ} (hn : 400 ≤ n) (i : Fin n) (h : Fin n → ℝ) (hi : 0 ≤ h i) :
    1/4 ≤ Univ.blockLaw (gaussianReal 0 1) n
      {A | (9/10:ℝ)*n*h i ≤ ∑ j, A i j * ∑ k, A k j * h k} := by
  let μ := Measure.pi fun _ : Fin n => stdPi n
  let s := univ.erase i
  let v := fun A : Fin n → Fin n → ℝ => A i
  let Y := fun (A : Fin n → Fin n → ℝ) (k : s) => A k
  let f := fun (y : s → Fin n → ℝ) (j : Fin n) => ∑ k : s, y k j * h k
  have hv : Measurable v := measurable_pi_apply _
  have hy : Measurable Y := measurable_pi_iff.2 fun k => measurable_pi_apply _
  have hf : Measurable f := by
    unfold f
    fun_prop
  have hpres : μ.map v = stdPi n := (measurePreserving_eval (fun _ : Fin n => stdPi n) i).map_eq
  have hsym : μ.map (fun A => -v A) = μ.map v := by
    change μ.map (Neg.neg ∘ v) = _
    rw [← Measure.map_map measurable_neg hv, hpres]
    change (stdPi n).map (fun x j => -x j) = _
    rw [stdPi, Measure.pi_map_pi (f := fun _ (x : ℝ) => -x) (fun _ => measurable_neg.aemeasurable)]
    simp [gaussianReal_map_neg]
  have hind : IndepFun v Y μ := by
    have hind := iIndepFun_pi (μ := fun _ : Fin n => stdPi n)
      (X := fun _ => id) (fun _ => aemeasurable_id)
    exact (hind.indepFun_finset {i} s (by simp [s]) (fun _ => measurable_pi_apply _)).comp
      (measurable_pi_apply (⟨i, by simp⟩ : ({i} : Finset (Fin n)))) measurable_id
  have hp := VardimRate.reflection_half μ hv hy hf (B := Set.univ) .univ hind hsym (9/10*n)
  simp only [Set.mem_univ, true_and] at hp
  have hlarge : 1/2 ≤ μ {A | (9/10:ℝ)*n ≤ ∑ j, v A j ^ 2} := by
    change _ ≤ μ (v ⁻¹' {x | (9/10:ℝ)*n ≤ ∑ j, x j ^ 2})
    rw [← Measure.map_apply hv (measurableSet_le measurable_const (by fun_prop)), hpres]
    rw [show (9/10:ℝ) = 1-1/10 by norm_num]
    exact norm_lower _ (by norm_num) (by linarith [show (400:ℝ) ≤ n by exact_mod_cast hn])
  have hhalf := mul_le_mul' (le_refl (1/2:ℝ≥0∞)) (hlarge.trans hp)
  rw [← mul_assoc, show (1/2 : ℝ≥0∞) * (1/2) = 1/4 by
    rw [one_div, ← ENNReal.mul_inv (by simp) (by simp)]
    norm_num,
    show (1/2 : ℝ≥0∞) * 2 = 1 by rw [one_div, ENNReal.inv_mul_cancel (by norm_num) (by norm_num)],
    one_mul] at hhalf
  refine hhalf.trans (measure_mono ?_)
  intro A hA
  obtain ⟨hc,hnorm⟩ := hA
  have he (j) : (∑ k, A k j * h k) = A i j * h i + f (Y A) j := by
    rw [← add_sum_erase _ (fun k => A k j * h k) (mem_univ i)]
    unfold f Y
    rw [← sum_attach s (fun k => A k j * h k), univ_eq_attach]
  change _ ≤ ∑ j, A i j * ∑ k, A k j * h k
  simp_rw [he, mul_add, ← mul_assoc, ← sq]
  rw [sum_add_distrib, ← sum_mul]
  exact (mul_le_mul_of_nonneg_right hnorm hi).trans (le_add_of_nonneg_right hc)

end TensorEngine.VardimReal.BorelTails
