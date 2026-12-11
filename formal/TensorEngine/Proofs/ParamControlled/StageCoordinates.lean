-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.Defs

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate

variable {M : ℕ} (p : Spec M) (I : (ℕ → ℝ≥0∞) → Prop)

/-- Resampled parameters of one prefix. -/
abbrev Spec.hat (k n : ℕ) (E : Fin n → Fin k → ℝ) : ParG k :=
  thetaHatG p.mat p.tr p.σ p.φ p.ψ p.K k E

/-- Coordinatewise convergence of the resampled parameters at one stage. -/
def StageCvI (k : ℕ) : Prop :=
  ∀ s t q, CvI I (fun n => Limits.weightLaw n k) (fun n E => p.hat k n E s t q) (p.star k s t q)

/-- Convergence of one new-row slot, before embedding the row in the larger parameter array. -/
def RowSlotCvI (k : ℕ) (q : Fin 5) : Prop :=
  ∀ t, CvI I (fun n => Limits.weightLaw n (k+1))
    (fun n E => newRowHat p.mat p.tr p.σ p.φ p.ψ p.K k (p.hat k n (initCol E)) E t q)
    (newRowStar p.mat p.tr p.σ p.φ p.ψ p.K k (p.star k) t q)

/-- Pass old entries through column deletion and embed the new row and the zero column. -/
lemma stageCvI_grow (hI : RateIdeal I 2) {k : ℕ} (h : StageCvI p I k)
    (hr : ∀ q, RowSlotCvI p I k q) : StageCvI p I (k+1) := by
  intro s t q
  refine Fin.lastCases ?_ (fun s' => ?_) s
  · have e : ∀ n (E : Fin n → Fin (k+1) → ℝ),
        p.hat (k+1) n E (Fin.last k) t q =
          newRowHat p.mat p.tr p.σ p.φ p.ψ p.K k (p.hat k n (initCol E)) E t q :=
      fun _ _ => growP_lastM _ _ _ _
    refine CvI.congr (fun n E => (e n E).symm) ?_
    rw [show p.star (k+1) (Fin.last k) t q = _ from growP_lastM _ _ _ _]
    exact hr q t
  · refine Fin.lastCases ?_ (fun t' => ?_) t
    · refine CvI.congr (fun n E => (growP_padM _ _ s' q).symm) ?_
      rw [show p.star (k+1) (Fin.castSucc s') (Fin.last k) q = 0 from growP_padM _ _ s' q]
      exact CvI.const hI 0
    · refine CvI.congr (fun n E => (growP_oldM _ _ s' t' q).symm) ?_
      rw [show p.star (k+1) (Fin.castSucc s') (Fin.castSucc t') q = p.star k s' t' q from
        growP_oldM _ _ s' t' q]
      exact CvI.transport hI (μ' := fun n => Limits.weightLaw n (k+1)) (f := fun _ => initCol)
        (fun n => measurable_initCol n k) (fun n => weightLaw_map_initCol n k) (h s' t' q)

end TensorEngine.Programs.GenX.ParamControlled
