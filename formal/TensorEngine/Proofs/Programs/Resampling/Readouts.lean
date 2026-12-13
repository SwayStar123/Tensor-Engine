/- Moment projections, row tests and global class 𝒜 readouts. -/
import TensorEngine.Proofs.Programs.Resampling.Master
import TensorEngine.Proofs.Programs.Resampling.ClassInclusions

open MeasureTheory Filter
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

variable {order M : ℕ} {I : (ℕ → ℝ≥0∞) → Prop}

lemma projection_local {a k : ℕ} (c : Fin a → ℝ) (z : (Fin k → ℝ) → Fin k → ℝ) (b : Fin a) :
    LocalRegAt (fun m _ => m b) c z := by
  have hc : Continuous (fun x : (Fin a → ℝ) × (Fin k → ℝ) => x.1 b) :=
    (continuous_apply b).comp continuous_fst
  refine ⟨hc.measurable, ae_of_all _ fun _ => hc.continuousAt, 1, one_pos,
    1 + |c b|, 0, by positivity, ?_⟩
  intro m u hm
  have hb := (norm_le_pi_norm (m-c) b).trans hm
  rw [Real.norm_eq_abs] at hb
  simp only [pow_zero, mul_one]
  simpa only [sub_add_cancel] using (abs_add_le (m b - c b) (c b)).trans (add_le_add hb le_rfl)

lemma master_moments (hI : RateIdeal I order) (p : Spec M) (hA : ClassALoc p)
    {k : ℕ} (hk : k ≤ p.K) (hP : p.pivots I k) :
    ∀ b ≤ k, CvI I (matsLaw M) (p.moment k b) (p.mstar b) := by
  intro b hb
  let j : Fin (k+1) := ⟨b, Nat.lt_succ_of_le hb⟩
  have h := (master hI p hA hk hP).2 _ (projection_local _ _ j)
  simp only [integral_const, probReal_univ, one_smul] at h
  intro ε hε
  refine hI.mono_eventually (fun _ => prob_le_one) ?_ (h ε hε)
  filter_upwards [eventually_ge_atTop 1] with n hn
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hn)
  simp only [Finset.sum_const, nsmul_eq_mul, Finset.card_univ, Fintype.card_fin,
    mul_div_cancel_left₀ _ hn', j, le_refl]

lemma master_rows (hI : RateIdeal I order) (p : Spec M) (hA : ClassALoc p)
    {k : ℕ} (hk : k ≤ p.K) (hP : p.pivots I k) (f : (Fin k → ℝ) → ℝ)
    (hm : Measurable f) (hf : RegAt f (p.row k)) :
    CvI I (matsLaw M) (fun n W => (∑ i, f (p.rows k n W i)) / n)
      (∫ ξ, f (p.row k ξ) ∂(stdPi k)) := by
  apply (master hI p hA hk hP).2 (fun _ => f)
  obtain ⟨⟨C, q, hC, hg⟩, hc⟩ := hf
  refine ⟨hm.comp measurable_snd, ?_, 1, one_pos, C, q, hC, fun _ u _ => hg u⟩
  filter_upwards [hc] with ξ hξ
  exact hξ.comp (x := ((fun b : Fin (k+1) => p.mstar b), p.row k ξ)) continuous_snd.continuousAt

lemma globalTest_local (p : Spec M) (f : p.Test) (h : p.GlobalTest f) : p.LocalTest f := by
  obtain ⟨hm, ⟨C, q, hC, hg⟩, hc⟩ := h
  let c : Fin (p.K+1) → ℝ := fun b => p.mstar b
  let B := 2 + ‖c‖
  refine ⟨hm, hc, 1, one_pos, C * B^q, q, by positivity, ?_⟩
  intro m u h
  have hn : ‖m‖ ≤ 1 + ‖c‖ := by
    simpa only [sub_add_cancel] using (norm_add_le (m-c) c).trans (add_le_add h le_rfl)
  have he : 1 + ‖(m,u)‖ ≤ B * (1 + ‖u‖) := by
    rw [Prod.norm_def]
    dsimp [B]
    nlinarith [max_le_add_of_nonneg (norm_nonneg m) (norm_nonneg u),
      norm_nonneg c, norm_nonneg u, mul_nonneg (norm_nonneg c) (norm_nonneg u)]
  refine (hg (m,u)).trans ?_
  rw [mul_assoc, ← mul_pow]
  gcongr

/-- Global stage readouts and convergence of the resampled parameters in a rate ideal. -/
theorem global_stage_rate (hI : RateIdeal I order) :
    GlobalStage I ∧ (∀ {M : ℕ} (p : Spec M), p.Global → ∀ k ≤ p.K, p.pivots I k →
      ∀ k' ≤ k, ∀ s t q, CvI I (fun n => Limits.weightLaw n k')
        (fun _ E => thetaHatG p.mat p.tr p.σ p.φ p.ψ p.K k' E s t q) (p.star k' s t q)) := by
  constructor
  · intro M p hA k hk hP
    have h := global_to_local p hA
    refine ⟨master_moments hI p h hk hP, master_rows hI p h hk hP, ?_⟩
    rintro rfl f hf
    exact (master hI p h le_rfl hP).2 f (globalTest_local p f hf)
  · intro M p hA k hk hP j hj
    exact (master hI p (global_to_local p hA) (hj.trans hk)
      (fun a b hab hb ha => hP a b hab hb (ha.trans_le hj))).1

/-- Global stage convergence in probability, including tests reading the terminal moment. -/
theorem global_stage_prob :
    GlobalStage ProbRate ∧ (∀ {M : ℕ} (p : Spec M), p.Global → ∀ k ≤ p.K, p.pivots ProbRate k →
      ∀ k' ≤ k, ∀ s t q, CvI ProbRate (fun n => Limits.weightLaw n k')
        (fun _ E => thetaHatG p.mat p.tr p.σ p.φ p.ψ p.K k' E s t q) (p.star k' s t q)) :=
  global_stage_rate rateIdeal_probRate

#print axioms global_stage_rate
#print axioms global_stage_prob

end TensorEngine.Programs.GenX.ParamControlled
