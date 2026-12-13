import TensorEngine.Proofs.VardimRate.BetaStar.GaussianAverage
import TensorEngine.Proofs.VardimRate.BetaStar.GaussianRows

open MeasureTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

omit [DecidableEq C] in
/-- A Gaussian average in any class has the stretched rate at the minimum width. -/
theorem gaussian_average_balanced {R β : ℝ} (c : C) {r : ℕ} (hr : 0 < r)
    (hβ : β ≤ min 1 (2 / (r : ℝ))) (A δ : ℝ) (hδ : 0 < δ) (hδ₁ : δ ≤ 1) :
    ∃ B > (0 : ℝ), ∃ a > (0 : ℝ), ∃ N : ℕ, ∀ n : C → ℕ,
      Balanced n R (minDim n) → N ≤ minDim n →
      ∀ f : (Fin P.T → ℝ) → ℝ, Measurable f → (∀ z, |f z| ≤ A * (1 + ‖z‖ ^ r)) →
        (Measure.pi fun _ : Fin (n c) => Programs.stdPi P.T)
          {z | δ ≤ |(∑ i, (f (z i) - ∫ v, f v ∂Programs.stdPi P.T)) / n c|} ≤
          ENNReal.ofReal (B * Real.exp (-(a * (minDim n : ℝ) ^ β))) := by
  obtain ⟨B,hB,a,ha,N,h⟩ := gaussian_average P.T r hr A δ hδ hδ₁
  refine ⟨B,hB,a,ha,N,?_⟩
  intro n hn hN f hf hdom
  refine (h _ (hN.trans (Nat.cast_le.mp (hn.lower c))) f hf hdom).trans ?_
  apply ENNReal.ofReal_le_ofReal
  apply mul_le_mul_of_nonneg_left _ hB.le
  apply Real.exp_le_exp.mpr
  apply neg_le_neg
  exact mul_le_mul_of_nonneg_left ((Real.rpow_le_rpow_of_exponent_le hn.one_le hβ).trans
    (Real.rpow_le_rpow (by positivity) (hn.lower c) (le_min zero_le_one (by positivity)))) ha.le

/-- Masking only decreases the row envelope, so its unmasked mean plus one suffices. -/
theorem rowEnvelope_rate (p q : ℕ) (hp : P.Valid p q) {R β : ℝ} (c : C) {r : ℕ}
    (hr : 0 < r) (hβ : β ≤ min 1 (2 / (r : ℝ))) :
    let W := fun z : Fin P.T → ℝ => 1 + ‖z‖ ^ r
    P.EventRate R β fun n => {x | (∫ z, W z ∂Programs.stdPi P.T) + 1 < P.rowAverage n x c W} := by
  intro W
  let I := ∫ z, W z ∂Programs.stdPi P.T
  obtain ⟨B,hB,a,ha,N,h⟩ := P.gaussian_average_balanced (R := R) c hr hβ 1 1 zero_lt_one le_rfl
  refine ⟨B,hB,a,ha,N,?_⟩
  intro n hn hN
  let U (z : Fin (n c) → Fin P.T → ℝ) := (∑ i, W (z i)) / n c
  have hf : Measurable W := by fun_prop
  have hU : Measurable U := by fun_prop
  change P.sampleLaw n ((fun x => P.gaussianRow n x c) ⁻¹' {z | I + 1 < U z}) ≤ _
  rw [P.gaussian_row_event n p q hp hn.pos c _ (measurableSet_lt measurable_const hU)]
  refine (measure_mono ?_).trans (h n hn hN W hf fun z => by
    unfold W
    rw [abs_of_nonneg (by positivity), one_mul])
  intro z hz
  change I + 1 < U (fun i => P.mask c (z i)) at hz
  have hm : (0 : ℝ) < n c := Nat.cast_pos.mpr (hn.pos c)
  have hu : U (fun i => P.mask c (z i)) ≤ U z :=
    div_le_div_of_nonneg_right (sum_le_sum fun i _ => add_le_add_right
      (pow_le_pow_left₀ (norm_nonneg _) (P.norm_mask_le c (z i)) _) _) hm.le
  rw [Set.mem_ofPred_eq, sum_sub_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul,
    sub_div, mul_div_cancel_left₀ _ hm.ne']
  exact (show 1 ≤ U z - I by linarith only [hz,hu]).trans (le_abs_self _)

end TensorEngine.VardimReal.BetaStar.Program
