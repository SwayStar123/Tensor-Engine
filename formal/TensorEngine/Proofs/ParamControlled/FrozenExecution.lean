-- owner: S-G5b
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

end TensorEngine.Programs.GenX.ParamControlled
