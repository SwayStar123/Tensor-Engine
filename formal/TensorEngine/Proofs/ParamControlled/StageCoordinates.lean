import TensorEngine.Proofs.ParamControlled.Defs

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

variable {order : ℕ}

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

/-- Assemble the old entries, the new row, and zero padding under any width laws. -/
lemma cvI_growP {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} (hI : RateIdeal I order) {k : ℕ}
    {T : ∀ n, Ω n → ParG k} {T₀ : ParG k}
    {R : ∀ n, Ω n → Fin (k+1) → Fin 5 → ℝ} {R₀ : Fin (k+1) → Fin 5 → ℝ}
    (h : ∀ s t q, CvI I μ (fun n E => T n E s t q) (T₀ s t q))
    (hr : ∀ t q, CvI I μ (fun n E => R n E t q) (R₀ t q)) :
    ∀ s t q, CvI I μ (fun n E => growP (T n E) (R n E) s t q) (growP T₀ R₀ s t q) := by
  intro s t q
  refine Fin.lastCases ?_ (fun s' => ?_) s
  · simp only [growP_lastM]
    exact hr t q
  · refine Fin.lastCases ?_ (fun t' => ?_) t
    · simp only [growP_padM]
      exact CvI.const hI 0
    · simp only [growP_oldM]
      exact h s' t' q

/-- Lift the old entries through column deletion; growth itself is independent of the laws. -/
lemma stageCvI_grow (hI : RateIdeal I order) {k : ℕ} (h : StageCvI p I k)
    (hr : ∀ q, RowSlotCvI p I k q) : StageCvI p I (k+1) := by
  exact cvI_growP I hI
    (T := fun n E => p.hat k n (initCol E)) (T₀ := p.star k)
    (fun s t q => CvI.transport hI (μ' := fun n => Limits.weightLaw n (k+1)) (f := fun _ => initCol)
      (fun n => measurable_initCol n k) (fun n => weightLaw_map_initCol n k) (h s t q))
    (fun t q => hr q t)

end TensorEngine.Programs.GenX.ParamControlled
