-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.MixedMaster
import TensorEngine.Proofs.Programs.Degenerate.FrozenLimit
import TensorEngine.Proofs.Programs.NoRank.Zdot

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NoRank

variable {M : ℕ} (p : Spec M)


/-- All-coordinate tightness implies the selected-prefix tightness at every earlier stage. -/
lemma masked_univ_of_momBdd (hB : MomBdd (p.rows p.K)) {a : ℕ} (ha : a ≤ p.K) :
    MaskedMomBdd (matsLaw M) Set.univ (p.rows a) := by
  sorry

lemma all_admissible {A : Type*} [NormedAddCommGroup A] [MeasurableSpace A] {k q : ℕ}
    {f : A → (Fin k → ℝ) → ℝ} {m₀ : A} {z : (Fin k → ℝ) → Fin k → ℝ}
    (hq : q = 1 ∨ q = 2) (hf : LocalRegAt f m₀ z) : Admissible Set.univ q f m₀ z := by
  sorry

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
  sorry

end TensorEngine.Programs.GenX.ParamControlled
