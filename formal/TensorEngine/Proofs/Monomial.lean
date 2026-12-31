import TensorEngine.Proofs.Monomial.Bounds

open MeasureTheory

namespace TensorEngine
open Monomial

theorem monomial_exponent_scaling_holds : monomial_exponent_scaling := by
  intro N β n α k hN
  simp only [one_mul, Real.rpow_add hN, Real.rpow_sum_of_pos hN]
  congr 1
  refine Finset.prod_congr rfl fun i _ => ?_
  rw [← Real.rpow_mul hN.le, mul_comm]

private theorem factor_bounds {s l u P : ℝ} (k : ℝ) (hl : 0 < l) (hp : 0 < P)
    (hlo : l * P ≤ s) (hhi : s ≤ u * P) :
    0 ≤ min (l ^ k) (u ^ k) * P ^ k ∧
    min (l ^ k) (u ^ k) * P ^ k ≤ s ^ k ∧ s ^ k ≤ max (l ^ k) (u ^ k) * P ^ k := by
  have hs := (mul_pos hl hp).trans_le hlo
  have hu := pos_of_mul_pos_left (hs.trans_le hhi) hp.le
  rw [min_mul_of_nonneg _ _ (Real.rpow_nonneg hp.le _), max_mul_of_nonneg _ _ (Real.rpow_nonneg hp.le _),
    ← Real.mul_rpow hl.le hp.le, ← Real.mul_rpow hu.le hp.le]
  refine ⟨le_min (by positivity) (by positivity), ?_⟩
  rcases le_total 0 k with hk | hk
  · exact ⟨min_le_of_left_le (Real.rpow_le_rpow (mul_pos hl hp).le hlo hk),
      le_max_of_le_right (Real.rpow_le_rpow hs.le hhi hk)⟩
  exact ⟨min_le_of_right_le (Real.rpow_le_rpow_of_nonpos hs hhi hk),
    le_max_of_le_left (Real.rpow_le_rpow_of_nonpos (mul_pos hl hp) hlo hk)⟩

theorem monomial_exponent_identity_holds : monomial_exponent_identity := by
  intro Ω _ _ n X k hX hs hnz w hw hsum hF a π ha hπ hevent N hN α l u H hl hlo hhi hH P
  have upper := monomial_upper_identity_holds n X k hX hs hnz w hw hsum hF
  have lower := (monomial_lower_identity_holds n X k hX hs hnz upper.1).2.2 a π ha hπ hevent
    (mul_pos (scale_pos k hs) (mul_pos (Real.rpow_pos_of_pos hπ _) (numerator_pos ha)))
  have hP : P = ∏ i, (N ^ α i) ^ k i := by
    simpa [P] using (monomial_exponent_scaling_holds N 0 n α k hN).symm
  have hb (i) := factor_bounds (k i) (hl i) (Real.rpow_pos_of_pos hN _) (hlo i) (hhi i)
  refine ⟨homogeneity k hs, le_trans ?_ lower, upper.2.2.trans ?_⟩
  · apply mul_le_mul_of_nonneg_right _ (mul_nonneg (Real.rpow_nonneg hπ.le _) (numerator_pos ha).le)
    rw [hP, ← Finset.prod_mul_distrib]
    exact Finset.prod_le_prod₀ (fun i _ => (hb i).1) (fun i _ => (hb i).2.1)
  have hscale : scale X k ≤ (∏ i, max (l i ^ k i) (u i ^ k i)) * P := by
    rw [hP, ← Finset.prod_mul_distrib]
    exact Finset.prod_le_prod₀ (fun i _ => Real.rpow_nonneg (hs i).le _) (fun i _ => (hb i).2.2)
  exact mul_le_mul hscale (Finset.prod_le_prod₀ (fun _ _ => lpNorm_nonneg) (fun i _ => hH i))
    (Finset.prod_nonneg fun _ _ => lpNorm_nonneg) ((scale_pos k hs).le.trans hscale)

end TensorEngine
