import TensorEngine.Proofs.Programs.OuterRate.Program
import TensorEngine.Proofs.ProgramsAS.Coupling

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.OuterRate

variable {Ω : Type*} [MeasurableSpace Ω] {ρ : Measure Ω}

/-- TP4b Def 1.2.5 [TP4b:433] on one specified space, simultaneously for all exponent allowances. -/
def ASRootRate (ρ : Measure Ω) (X : ℕ → Ω → ℝ) : Prop :=
  ∀ᵐ ω ∂ρ, ∀ ε : ℝ, 0 < ε →
    Tendsto (fun n : ℕ => (n : ℝ) ^ ((1 / 2 : ℝ) - ε) * X n ω) atTop (𝓝 0)

theorem ASRootRate.congr_eventually {X Y : ℕ → Ω → ℝ} (hX : ASRootRate ρ X)
    (he : ∀ᵐ ω ∂ρ, ∀ᶠ n in atTop, X n ω = Y n ω) : ASRootRate ρ Y := by
  filter_upwards [hX, he] with ω hω hxy
  intro ε hε
  exact (hω ε hε).congr' (hxy.mono fun n hn => by rw [hn])

/-- Borel–Cantelli at a countable sequence of exponent allowances on any realization of the laws. -/
theorem asRootRate_of_complete {A : ℕ → Type*} [∀ n, MeasurableSpace (A n)]
    {μ : ∀ n, Measure (A n)} {e : ∀ n, A n → ℝ} (h : RootRate μ e)
    (X : ∀ n, Ω → A n) (hm : ∀ n, Measurable (X n)) (hlaw : ∀ n, ρ.map (X n) = μ n) :
    ASRootRate ρ (fun n ω => e n (X n ω)) := by
  sorry

/-- Truncate only the scalars at deterministic block thresholds, eventually leaving each sample intact. -/
theorem complete_input_modification {M d : ℕ} [IsProbabilityMeasure ρ]
    (X : ∀ n, Ω → Input M d n) (hm : ∀ n, Measurable (X n))
    (hμ : GaussianInputs (fun n => ρ.map (X n))) (hi : ASRootRate ρ fun n ω => ‖(X n ω).2‖) :
    ∃ Y : ∀ n, Ω → Input M d n, (∀ n, Measurable (Y n)) ∧ GaussianInputs (fun n => ρ.map (Y n)) ∧
      RootRate (fun n => ρ.map (Y n)) (fun _ x => ‖x.2‖) ∧
      (∀ᵐ ω ∂ρ, ∀ᶠ n in atTop, Y n ω = X n ω) := by
  sorry

/-- Attach each second marginal conditionally on its observation of the same original sample. -/
theorem extend_width_couplings {A B : ℕ → Type*}
    [∀ n, MeasurableSpace (A n)] [∀ n, MeasurableSpace (B n)]
    [∀ n, StandardBorelSpace (A n)] [∀ n, StandardBorelSpace (B n)] [∀ n, Nonempty (B n)]
    (ρ : Measure Ω) [IsProbabilityMeasure ρ] (X : ∀ n, Ω → A n) (hm : ∀ n, Measurable (X n))
    (π : ∀ n, Measure (A n × B n)) (hlaw : ∀ n, (π n).map Prod.fst = ρ.map (X n)) :
    ∃ Q : Measure (Ω × (∀ n, B n)), Q.map Prod.fst = ρ ∧
      ∀ n, Q.map (fun z => (X n z.1, z.2 n)) = π n := by
  sorry

end TensorEngine.Programs.OuterRate
