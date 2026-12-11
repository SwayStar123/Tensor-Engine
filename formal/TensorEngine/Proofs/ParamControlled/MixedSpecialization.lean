-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.Anticipative
import TensorEngine.Proofs.ParamControlled.Modes

open Filter MeasureTheory Topology

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NoRank

variable {M : ℕ} (p : Spec M)

/-- The fixed program as a parameter family on the zero-dimensional parameter space. -/
abbrev Spec.noExternal := p.withReadoutParam (0 : Fin 0 → ℝ)

/-- The constant parameter sequence used in the no-external-parameters specialization. -/
def zeroExternal (M : ℕ) : ℕ → (∀ n, Idx M n → ℝ) → Fin 0 → ℝ := fun _ _ => 0

lemma zeroExternal_rate : ParamCvI ProbRate (productLaw M) (zeroExternal M) p.noExternal.center := by
  intro ε hε
  have hempty : ∀ n, {ω | ε ≤ ‖zeroExternal M n ω - p.noExternal.center‖} = ∅ := by
    intro n
    exact Set.eq_empty_iff_forall_notMem.mpr fun ω hω => by
      change ε ≤ ‖(0 : Fin 0 → ℝ) - 0‖ at hω
      exact (not_le_of_gt hε) (by simpa only [sub_self, norm_zero] using hω)
  simp only [hempty, measure_empty, ProbRate]
  exact tendsto_const_nhds

lemma noExternal_prefixFree (S : Set ℕ) : PrefixFree p.noExternal S := by
  intro c hc hs a ha θ n G i
  rfl

/-- Move the opposite pivot control to the product coupling, preserving the single-width law. -/
lemma noExternal_opp {S : Set ℕ} (hA : ClassALoc p) (h : OppCondition p S) :
    DrivenOpp p.noExternal (productCoupling M) (zeroExternal M) S := by
  sorry

lemma admissible_prod_ignore {a q : ℕ} {S : Set ℕ}
    {f : (Fin a → ℝ) → (Fin a → ℝ) → ℝ} {c : Fin a → ℝ} {z : (Fin a → ℝ) → Fin a → ℝ}
    (h : Admissible S q f c z) :
    Admissible S q (fun (x : (Fin a → ℝ) × (Fin 0 → ℝ)) => f x.1) (c, 0) z := by
  sorry

/-- Remove the coupling from a statement about the marginal at each width. -/
lemma mixedStage_of_noExternal (hA : ClassALoc p) {a : ℕ} {S : Set ℕ} (ha : a ≤ p.K)
    (h : DrivenStage p.noExternal (productCoupling M) (zeroExternal M) S a) :
    MixedStage p S a := by
  sorry

/-- Move tightness of the already controlled columns to the product coupling. -/
lemma noExternal_masked (hA : ClassALoc p) {S : Set ℕ} {a : ℕ}
    (h : MaskedMomBdd (matsLaw M) S (p.rows a)) :
    MaskedMomBdd (fun _ => productLaw M) S (fun n ω => p.rows a n (ω n)) := by
  sorry

end TensorEngine.Programs.GenX.ParamControlled
