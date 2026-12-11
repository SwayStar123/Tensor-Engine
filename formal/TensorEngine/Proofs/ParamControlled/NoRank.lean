import TensorEngine.Proofs.ParamControlled.Mixed
import TensorEngine.Proofs.Programs.Degenerate.FrozenLimit
import TensorEngine.Proofs.Programs.NoRank.Zdot

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NoRank

variable {M : ℕ} (p : Spec M)

/-- Frozen execution uses the same weights and the moment-free frozen inputs. -/
abbrev Spec.frozenRows (a n : ℕ) (W : Idx M n → ℝ) :=
  gvarsT p.mat p.tr (xM p.σ (phiFrozen p.mat p.tr p.σ p.φ p.ψ p.K) p.ψ) n a W

lemma frozen_readout (hA : ClassALoc p) {k : ℕ} (hk : k ≤ p.K) :
    FrozenReadout (matsLaw M) (p.frozenRows k) (p.row k) := by
  sorry

/-- An opposite class supplies directions only when its pivots and input growth are controlled. -/
def OppCondition (S : Set ℕ) : Prop :=
  ∀ c < p.K, c ∈ S → ∀ t < c, cls p.mat p.tr t = oppClass p.mat p.tr c →
    (p.pivotStar t ≠ 0 ∨ ProbRate (fun n => matsLaw M n {W | p.pivot n t W ≠ 0})) ∧
    PureGrowth (p.φ t) (fun b => p.mstar b) S

/-- Induction invariant: comparisons to the frozen execution and selected tight moments. -/
def MixedStage (S : Set ℕ) (a : ℕ) : Prop :=
  (∀ b ≤ a, CvI ProbRate (matsLaw M) (p.moment a b) (p.mstar b)) ∧
  RowsClose (matsLaw M) (p.rows a) (p.frozenRows a) ∧ MaskedMomBdd (matsLaw M) S (p.rows a)

lemma mixed_stage (hA : ClassALoc p) (S : Set ℕ) (hS : OppCondition p S)
    (hi : ∀ a < p.K, Admissible S 2 (p.φ a) (fun b => p.mstar b) (p.row a))
    (hm : ∀ b ≤ p.K, Admissible S 1 (p.ψ b) (fun c => p.mstar c) (p.row b)) :
    ∀ a ≤ p.K, MixedStage p S a := by
  sorry

lemma mixed_readout (hA : ClassALoc p) (S : Set ℕ) (hs : MixedStage p S p.K) (f : p.Test)
    (hf : Admissible S 1 f (fun b => p.mstar b) (p.row p.K)) :
    CvI ProbRate (matsLaw M) (p.average f) (p.expect f) := by
  sorry

/-- P447b R3 for no external feedback: only the opposite-class pivot hypotheses in (ii). -/
theorem mixed_master (hA : ClassALoc p) (S : Set ℕ) (hS : OppCondition p S)
    (hi : ∀ a < p.K, Admissible S 2 (p.φ a) (fun b => p.mstar b) (p.row a))
    (hm : ∀ b ≤ p.K, Admissible S 1 (p.ψ b) (fun c => p.mstar c) (p.row b)) :
    MixedStage p S p.K ∧ ∀ f : p.Test, Admissible S 1 f (fun b => p.mstar b) (p.row p.K) →
      CvI ProbRate (matsLaw M) (p.average f) (p.expect f) :=
  let h := mixed_stage p hA S hS hi hm p.K le_rfl
  ⟨h, mixed_readout p hA S h⟩

lemma local_of_momBdd (hA : ClassALoc p) (hB : MomBdd (p.rows p.K)) :
    LocalConclusion p ProbRate ∧ ∀ a ≤ p.K, RowsClose (matsLaw M) (p.rows a) (p.frozenRows a) := by
  sorry

lemma momBdd_of_local_tests (h : LocalConclusion p ProbRate) : MomBdd (p.rows p.K) := by
  sorry

lemma momBdd_of_zdot_A (hA : ClassALoc p)
    (hZ : ZdotMom p.mat p.tr (xM p.σ p.φ p.ψ) p.K) : MomBdd (p.rows p.K) := by
  sorry

/-- P447b R1: equivalence including the frozen L² comparison, with Ż-moment sufficiency. -/
theorem momBdd_characterization (hA : ClassALoc p) :
    ((LocalConclusion p ProbRate ∧ ∀ a ≤ p.K, RowsClose (matsLaw M) (p.rows a) (p.frozenRows a)) ↔
      MomBdd (p.rows p.K)) ∧ (ZdotMom p.mat p.tr (xM p.σ p.φ p.ψ) p.K → MomBdd (p.rows p.K)) :=
  ⟨⟨fun h => momBdd_of_local_tests p h.1, local_of_momBdd p hA⟩, momBdd_of_zdot_A p hA⟩

lemma opp_full_momBdd (hA : ClassALoc p) (hO : RankStableOpp p.mat p.tr p.σ p.φ p.ψ p.K) :
    MomBdd (p.rows p.K) := by
  sorry

/-- P447b R2: only opposite-orientation reuse requires rank stability. -/
theorem opposite_master (hA : ClassALoc p) (hO : RankStableOpp p.mat p.tr p.σ p.φ p.ψ p.K) :
    MomBdd (p.rows p.K) ∧ LocalConclusion p ProbRate :=
  let h := opp_full_momBdd p hA hO
  ⟨h, ((momBdd_characterization p hA).1.mpr h).1⟩

#print axioms mixed_master
#print axioms momBdd_characterization
#print axioms opposite_master

end TensorEngine.Programs.GenX.ParamControlled
