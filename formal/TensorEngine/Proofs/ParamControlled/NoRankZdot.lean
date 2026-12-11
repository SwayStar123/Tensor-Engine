-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.NoRankMoment
import TensorEngine.Proofs.Programs.Degenerate.FrozenLimit
import TensorEngine.Proofs.Programs.NoRank.Zdot

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NoRank

variable {M : ℕ} (p : Spec M)


/-- Tightness of input quadratic means from tightness of preceding output moments. -/
lemma zdot_input_tight (hA : ClassALoc p) {a : ℕ} (ha : a < p.K)
    (hB : MomBdd (p.rows a)) :
    Stab.BddInProb (fun n W => (∑ i, |xin (xM p.σ p.φ p.ψ) (p.rows a n W) a i|^2) / n) := by
  sorry

/-- The Gaussian and Ż pieces transfer input tightness to the new column's moments. -/
lemma zdot_output_tight (hA : ClassALoc p) {a : ℕ} (ha : a < p.K)
    (hZ : ZdotMom p.mat p.tr (xM p.σ p.φ p.ψ) p.K) (hB : MomBdd (p.rows a))
    (hx : Stab.BddInProb (fun n W => (∑ i, |xin (xM p.σ p.φ p.ψ) (p.rows a n W) a i|^2) / n)) :
    MomBdd (p.rows (a+1)) := by
  sorry

lemma momBdd_empty_prefix : MomBdd (p.rows 0) := by
  sorry

lemma momBdd_of_zdot_A (hA : ClassALoc p)
    (hZ : ZdotMom p.mat p.tr (xM p.σ p.φ p.ψ) p.K) : MomBdd (p.rows p.K) := by
  have h : ∀ a ≤ p.K, MomBdd (p.rows a) := by
    intro a ha
    induction a with
    | zero => exact momBdd_empty_prefix p
    | succ a ih =>
      have hB := ih (Nat.le_of_succ_le ha)
      exact zdot_output_tight p hA ha hZ hB (zdot_input_tight p hA ha hB)
  exact h p.K le_rfl

end TensorEngine.Programs.GenX.ParamControlled
