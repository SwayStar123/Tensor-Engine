import TensorEngine.Proofs.RankFree.AdmissionDefs
import TensorEngine.Proofs.RankFree.WitnessRegularity

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.RankFree

private lemma abs_sqrt_sub_le_sqrt_abs_sub {x y : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) :
    |√x - √y| ≤ √|x - y| := by
  apply le_of_pow_le_pow_left₀ (by decide : (2 : ℕ) ≠ 0) (Real.sqrt_nonneg _)
  rw [sq_abs, Real.sq_sqrt (abs_nonneg _)]
  by_cases h : y ≤ x
  · rw [abs_of_nonneg (sub_nonneg.mpr h)]
    nlinarith only [Real.sq_sqrt hx, Real.sq_sqrt hy,
      mul_nonneg (sub_nonneg.mpr (Real.sqrt_le_sqrt h)) (Real.sqrt_nonneg y)]
  · rw [abs_of_nonpos (sub_nonpos.mpr (le_of_not_ge h))]
    nlinarith only [Real.sq_sqrt hx, Real.sq_sqrt hy,
      mul_nonneg (sub_nonneg.mpr (Real.sqrt_le_sqrt (le_of_not_ge h))) (Real.sqrt_nonneg x)]

/-- Selected coordinate 0 supplies the polynomial factor and unselected 1 supplies α = 1/2. -/
def mixedTermWitness : Program 2 3 1 where
  mat := fun k => if k = 1 then 1 else 0
  tr := fun _ => false
  stage := fun _ => 1
  ordered := fun _ _ _ => le_rfl
  terminal := fun _ _ => by decide
  φ := fun k (u, _) => if k < 2 then 1 else eg u 0 * √|eg u 1|
  scalar := fun _ => .inl fun (u, _) => eg u 0

lemma mixed_term_instance :
    mixedTermWitness.Mixed ({0, 2} : Set ℕ) ∧
      (∀ k < 3, k ∈ ({0, 2} : Set ℕ) → mixedTermWitness.admits ({0, 2} : Set ℕ) k) ∧
      MixedGrowth ({0, 2} : Set ℕ) 2 (mixedTermWitness.φ 2) (fun l => mixedTermWitness.star 2 l) ∧
      Admissible ({0, 2} : Set ℕ) 1 (fun w => eg w.1 0) (mixedTermWitness.law 3)
        (fun l : Fin (count 1 mixedTermWitness.stage 3) => mixedTermWitness.star 3 l) := by
  let P := mixedTermWitness
  let S : Set ℕ := {0, 2}
  let f := P.φ 2
  have mask_zero {k : ℕ} (u : Row k) (h : 0 < k) : |eg u 0| ≤ ‖mask S u‖ := by
    simpa only [eg, dite_eq_left h, mask, if_pos (show (0 : ℕ) ∈ S from by simp [S]),
      ← Real.norm_eq_abs] using norm_le_pi_norm (mask S u) (⟨0, h⟩ : Fin k)
  have mask_one (u : Row 2) : |eg u 1| ≤ ‖mask Sᶜ u‖ := by
    simpa only [eg, dite_eq_left (by decide : (1 : ℕ) < 2), mask,
      if_pos (show (1 : ℕ) ∈ Sᶜ from by simp [S]), ← Real.norm_eq_abs] using
      norm_le_pi_norm (mask Sᶜ u) (⟨1, by decide⟩ : Fin 2)
  have hg : MixedGrowth S 2 f (fun l => P.star 2 l) := by
    refine ⟨1, zero_lt_one, 1, zero_le_one, 0, 1, 1 / 2, by norm_num, by norm_num, ?_⟩
    intro u a _
    change abs (eg u 0 * Real.sqrt (abs (eg u 1))) ≤ _
    rw [abs_mul, abs_of_nonneg (Real.sqrt_nonneg _), ← Real.sqrt_eq_rpow, one_mul, pow_one, pow_zero]
    have h0 : |eg u 0| ≤ 1 + ‖mask S u‖ :=
      (mask_zero u (by decide)).trans (le_add_of_nonneg_left zero_le_one)
    have h1 : √|eg u 1| ≤ √(1 + ‖mask Sᶜ u‖) :=
      Real.sqrt_le_sqrt ((mask_one u).trans (le_add_of_nonneg_left zero_le_one))
    exact (mul_le_mul h0 h1 (Real.sqrt_nonneg _) (by positivity)).trans (by
      have hn : 0 ≤ (1 + ‖mask Sᶜ u‖) ^ (2 / (2 : ℝ)) := Real.rpow_nonneg (by positivity) _
      linarith)
  have hosc : Oscillation 2 f (P.law 2) (fun l => P.star 2 l) := by
    let w (r : ℝ) := r + Real.sqrt r
    refine oscillation_of_modulus w ?_ (by dsimp [w]; fun_prop) (by simp [w]) ?_
    · intro r hr
      have hsqrt : √r ≤ 1 := by simpa only [Real.sqrt_one] using Real.sqrt_le_sqrt hr.2
      exact ⟨add_nonneg hr.1.le (Real.sqrt_nonneg _),
        (add_le_add hr.2 hsqrt).trans_eq (by norm_num)⟩
    · intro u r hr v a huv _
      change abs (eg v 0 * Real.sqrt (abs (eg v 1)) -
        eg u 0 * Real.sqrt (abs (eg u 1))) ≤ (r + √r) * (1 + ‖u‖) ^ 2
      have h0 := (abs_eg_sub_le_norm v u 0).trans huv
      have h1 := (abs_eg_sub_le_norm v u 1).trans huv
      have he : abs (Real.sqrt (abs (eg v 1)) - Real.sqrt (abs (eg u 1))) ≤ √r := by
        refine (abs_sqrt_sub_le_sqrt_abs_sub (abs_nonneg _) (abs_nonneg _)).trans ?_
        exact Real.sqrt_le_sqrt ((abs_abs_sub_abs_le_abs_sub _ _).trans h1)
      have hx : |eg v 0| ≤ 1 + ‖u‖ :=
        (abs_eg_le_norm v 0).trans (by linarith only [norm_le_insert' v u, huv, hr.2])
      have hy : √|eg u 1| ≤ 1 + ‖u‖ := by
        apply Real.sqrt_le_iff.2
        exact ⟨by positivity, (abs_eg_le_norm u 1).trans (by nlinarith [norm_nonneg u])⟩
      rw [show eg v 0 * √|eg v 1| - eg u 0 * √|eg u 1| =
        eg v 0 * (√|eg v 1| - √|eg u 1|) + (eg v 0 - eg u 0) * √|eg u 1| by ring]
      calc
        _ ≤ |eg v 0| * abs (Real.sqrt (abs (eg v 1)) - Real.sqrt (abs (eg u 1))) +
            |eg v 0 - eg u 0| * √|eg u 1| := by
          simpa only [abs_mul, abs_of_nonneg (Real.sqrt_nonneg _)] using
            abs_add_le (eg v 0 * (√|eg v 1| - √|eg u 1|)) ((eg v 0 - eg u 0) * √|eg u 1|)
        _ ≤ (1 + ‖u‖) * √r + r * (1 + ‖u‖) :=
          add_le_add (mul_le_mul hx he (abs_nonneg _) (by positivity))
            (mul_le_mul h0 hy (Real.sqrt_nonneg _) hr.1.le)
        _ = (r + √r) * (1 + ‖u‖) := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left
          (by
            simpa only [pow_one] using
              pow_le_pow_right₀ (le_add_of_nonneg_right (norm_nonneg u)) (show 1 ≤ 2 by decide))
          (add_nonneg hr.1.le (Real.sqrt_nonneg _))
  have coordinate {k l : ℕ} {ν : Measure (Row k)} {θ : Row l}
      (hmask : ∀ u : Row k, |eg u 0| ≤ ‖mask S u‖) :
      Admissible S 1 (fun w : Row k × Row l => eg w.1 0) ν θ := by
    refine ⟨(Measurable.measurable_eg _ _).comp measurable_fst,
      ⟨1, zero_lt_one, 1, zero_le_one, 1, 0, 0, le_rfl, by norm_num, ?_⟩, 0, ?_⟩
    · intro u a _
      rw [one_mul, pow_one, pow_zero, Real.rpow_zero, mul_one, Nat.cast_one, div_one, Real.rpow_two]
      linarith only [hmask u, sq_nonneg (1 + ‖mask Sᶜ u‖)]
    · apply oscillation_of_modulus id (fun r hr => ⟨hr.1.le, hr.2.trans (by norm_num)⟩) continuousAt_id rfl
      intro u r _ v a hv _
      simpa only [id_eq, pow_zero, mul_one] using (abs_eg_sub_le_norm v u 0).trans hv
  refine ⟨⟨?_, ?_⟩, ?_, hg, coordinate (fun u => mask_zero u (by decide))⟩
  · intro k hk
    by_cases hh : k < 2
    · have he : P.φ k = fun _ => 1 := by funext w; simp [P, mixedTermWitness, hh]
      rw [he]
      refine ⟨measurable_const, ⟨1, zero_lt_one, 1, zero_le_one, 0, 0, 0, le_rfl, by norm_num, ?_⟩,
        0, oscillation_of_modulus (fun _ => 0) (by simp) continuousAt_const rfl (by simp)⟩
      intro u a _
      simp
      linarith [norm_nonneg (mask Sᶜ u)]
    · have he : k = 2 := by omega
      subst k
      refine ⟨?_, hg, 2, hosc⟩
      change Measurable (fun w : Row 2 × Row (count 1 P.stage 2) => eg w.1 0 * √|eg w.1 1|)
      exact ((Measurable.measurable_eg _ _).comp measurable_fst).mul
        (((Measurable.measurable_eg _ _).comp measurable_fst).abs.sqrt)
  · intro l hl
    have he : l = 0 := by omega
    subst l
    exact coordinate (fun u => mask_zero u (by decide))
  · intro k hk _
    exact Or.inl fun t ht => ((GenX.cls_eq_opp_iff P.mat P.tr).1 ht.2).2 rfl

end TensorEngine.Programs.RankFree
