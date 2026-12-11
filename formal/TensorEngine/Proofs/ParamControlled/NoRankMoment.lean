-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.MixedMaster
import TensorEngine.Proofs.Programs.Degenerate.FrozenLimit
import TensorEngine.Proofs.Programs.NoRank.Zdot

open MeasureTheory Filter

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NoRank

variable {M : ℕ} (p : Spec M)


/-- All-coordinate tightness implies the selected-prefix tightness at every earlier stage. -/
lemma masked_univ_of_momBdd (hB : MomBdd (p.rows p.K)) {a : ℕ} (ha : a ≤ p.K) :
    MaskedMomBdd (matsLaw M) Set.univ (p.rows a) := by
  intro j _ q
  refine Tight.mono (Eventually.of_forall fun n W => ?_) (hB q)
  refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg n)
  have hprefix : p.rows p.K n W i (Fin.castLE ha j) = p.rows a n W i j :=
    congrFun (congrFun (gvarsT_restrictD p.mat p.tr (xM p.σ p.φ p.ψ) ha W) i) j
  rw [← hprefix]
  have hn := norm_le_pi_norm (p.rows p.K n W i) (Fin.castLE ha j)
  rw [Real.norm_eq_abs] at hn
  exact pow_le_pow_left₀ (abs_nonneg _) hn q

lemma all_admissible {A : Type*} [NormedAddCommGroup A] [MeasurableSpace A] {k q : ℕ}
    {f : A → (Fin k → ℝ) → ℝ} {m₀ : A} {z : (Fin k → ℝ) → Fin k → ℝ}
    (hq : q = 1 ∨ q = 2) (hf : LocalRegAt f m₀ z) : Admissible Set.univ q f m₀ z := by
  obtain ⟨δ, hδ, C, r, hC, hb⟩ := hf.growth
  refine ⟨hf, δ, hδ, C, 0, r, 0, hC, le_rfl, ?_, ?_⟩
  · rcases hq with rfl | rfl <;> norm_num
  intro m u hm
  apply (hb m u hm).trans
  have huniv : maskedNorm Set.univ u = ‖u‖ := by simp [maskedNorm]
  have hzero : Real.rpow (1 + maskedNorm Set.univᶜ u) 0 = 1 := Real.rpow_zero _
  rw [huniv, pow_zero, hzero, mul_one]
  refine mul_le_mul_of_nonneg_left ?_ hC
  have hmask : 0 ≤ maskedNorm Set.univᶜ u := norm_nonneg _
  have hn : 0 ≤ Real.rpow (1 + maskedNorm Set.univᶜ u) (2 / (q : ℝ)) :=
    Real.rpow_nonneg (by linarith) _
  exact (le_add_of_nonneg_right zero_le_one).trans (le_add_of_nonneg_right hn)

/-- Known widthwise tightness bypasses the opposite-pivot step in the mixed induction. -/
lemma known_tight_stage (hA : ClassALoc p)
    (hB : ∀ a ≤ p.K, MaskedMomBdd (matsLaw M) Set.univ (p.rows a)) :
    ∀ a ≤ p.K, MixedStage p Set.univ a := by
  let e := p.noExternal
  let W := productCoupling M
  let Θ := zeroExternal M
  have hE := extLocal_of_readoutOnly p (0 : Fin 0 → ℝ) hA
  have hΘ := zeroExternal_rate p
  have hs : ∀ a ≤ p.K, DrivenStage e W Θ Set.univ a := by
    intro a ha
    induction a with
    | zero => exact driven_stage_zero e W Θ hE hΘ Set.univ
    | succ a ih =>
      have h := ih (Nat.le_of_succ_le ha)
      have hinput := driven_input_close e W Θ hE hΘ ha h
        (admissible_prod_ignore (all_admissible (Or.inr rfl) (hA.input a ha)))
      have hc := driven_grow_close e W Θ ha h (propagate_driven_input e W Θ ha hinput)
      have ht := noExternal_masked p hA (hB (a+1) ha)
      exact ⟨driven_grow_moments e W Θ hE hΘ ha h hc ht
        (admissible_prod_ignore (all_admissible (Or.inl rfl) (hA.moment (a+1) ha))), hc, ht⟩
  exact fun a ha => mixedStage_of_noExternal p hA ha (hs a ha)

lemma local_of_momBdd (hA : ClassALoc p) (hB : MomBdd (p.rows p.K)) :
    LocalConclusion p ProbRate ∧ ∀ a ≤ p.K, RowsClose (matsLaw M) (p.rows a) (p.frozenRows a) := by
  have hs := known_tight_stage p hA (fun _ h => masked_univ_of_momBdd p hB h)
  exact ⟨⟨(hs p.K le_rfl).1, fun f hf => mixed_readout p hA Set.univ (hs p.K le_rfl) f
    (all_admissible (Or.inl rfl) hf)⟩, fun a ha => (hs a ha).2.1⟩

lemma momBdd_of_local_tests (h : LocalConclusion p ProbRate) : MomBdd (p.rows p.K) := by
  intro q
  let f : p.Test := fun _ u => ‖u‖^q
  have hc : Continuous (Function.uncurry f) := continuous_snd.norm.pow q
  have hf : p.LocalTest f := ⟨hc.measurable, ae_of_all _ fun _ => hc.continuousAt,
    1, one_pos, 1, q, zero_le_one, fun m u _ => by
      change |‖u‖^q| ≤ 1 * (1 + ‖u‖)^q
      rw [abs_of_nonneg (by positivity), one_mul]
      exact pow_le_pow_left₀ (norm_nonneg _) (by linarith) q⟩
  exact Stab.bddInProb_of_tendsto (p.expect f) (h.2 f hf)

end TensorEngine.Programs.GenX.ParamControlled
