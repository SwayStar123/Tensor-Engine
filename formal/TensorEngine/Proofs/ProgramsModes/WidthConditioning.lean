import TensorEngine.Proofs.ProgramsModes.Cond

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.ProgramsModes

open Programs Rate

variable {A : ℕ → Type*} [∀ n, MeasurableSpace (A n)]

/-- Absolute error in the r-th mean on the width marginals, including eventual integrability. -/
def MeanPower (μ : ∀ n, Measure (A n)) (X : ∀ n, A n → ℝ) (c : ℝ) (r : ℕ) : Prop :=
  (∀ᶠ n in atTop, Integrable (fun a => |X n a - c| ^ r) (μ n)) ∧
    Tendsto (fun n => ∫ a, |X n a - c| ^ r ∂μ n) atTop (𝓝 0)

variable {μ : ∀ n, Measure (A n)} {X : ∀ n, A n → ℝ} {c : ℝ}

/-- Repeated draws at the same width are allowed along a diverging index map. -/
theorem MeanPower.reindex {r : ℕ} (h : MeanPower μ X c r) {s : ℕ → ℕ} (hs : Tendsto s atTop atTop) :
    MeanPower (fun m => μ (s m)) (fun m => X (s m)) c r :=
  ⟨hs.eventually h.1, h.2.comp hs⟩

variable {Ω : Type*} [mΩ : MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
  {W : ∀ n, Ω → A n} {B : ℕ → MeasurableSpace Ω}

/-- Conditional contraction can be applied separately at each width (TP3 [X:24]). -/
theorem condMean_l1_of_meanPower (hX : ∀ n, Measurable (X n)) (h₁ : MeanPower μ X c 1)
    (hW : ∀ n, MeasurePreserving (W n) P (μ n)) (hB : ∀ n, B n ≤ mΩ) :
    Tendsto (fun n => ∫ ω, |condExp (B n) P (X n ∘ W n) ω - c| ∂P) atTop (𝓝 0) := by
  simp only [MeanPower, pow_one] at h₁
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds h₁.2
    (Eventually.of_forall fun n => integral_nonneg fun ω => abs_nonneg _) (h₁.1.mono fun n hn => ?_)
  -- Pull the integrable centered variable back from the width marginal.
  have hm : Measurable (fun a => X n a - c) := (hX n).sub measurable_const
  have herr : Integrable (fun ω => X n (W n ω) - c) P :=
    (hW n).integrable_comp_of_integrable ((integrable_norm_iff hm.aestronglyMeasurable).1 hn)
  have hraw : Integrable (X n ∘ W n) P :=
    (herr.add (integrable_const c)).congr
      (Eventually.of_forall fun ω => sub_add_cancel (X n (W n ω)) c)
  -- Each conditional expectation fixes the constant, so centering commutes with it a.e.
  have hcenter := condExp_sub hraw (integrable_const c) (B n)
  rw [condExp_const (hB n) c] at hcenter
  -- Contract the centered error on the coupling, then integrate under its width marginal.
  calc
    ∫ ω, |condExp (B n) P (X n ∘ W n) ω - c| ∂P
        = ∫ ω, |condExp (B n) P (fun ω => X n (W n ω) - c) ω| ∂P :=
          integral_congr_ae (hcenter.mono fun ω h => congrArg abs h.symm)
    _ ≤ ∫ ω, |X n (W n ω) - c| ∂P := integral_abs_condExp_le _
    _ = ∫ a, |X n a - c| ∂μ n := by
      rw [← (hW n).map_eq, integral_map (hW n).measurable.aemeasurable hm.abs.aestronglyMeasurable]

/-- Hölder on each bad event makes its first absolute error summable (P68 (4)–(5)). -/
theorem summable_tail_integrals (hX : ∀ n, Measurable (X n)) (h₄ : MeanPower μ X c 4)
    (hrate : CvI InvSqRate μ X c) {δ : ℝ} (hδ : 0 < δ) [∀ n, IsProbabilityMeasure (μ n)] :
    Summable (fun n => ∫ a in {a | δ ≤ |X n a - c|}, |X n a - c| ∂μ n) := by
  sorry

/-- Truncation and conditional Markov transfer summability to varying conditional means. -/
theorem condMean_complete_of_tails (hX : ∀ n, Measurable (X n)) (h₁ : MeanPower μ X c 1)
    (htail : ∀ δ > 0, Summable (fun n => ∫ a in {a | δ ≤ |X n a - c|}, |X n a - c| ∂μ n))
    (hW : ∀ n, MeasurePreserving (W n) P (μ n)) (hB : ∀ n, B n ≤ mΩ) :
    CvI SummableRate (fun _ : ℕ => P) (fun n => condExp (B n) P (X n ∘ W n)) c := by
  sorry

/-- TP3 [X:11-32], [X:79-85] for moving sub-σ-algebras, from P68 (4)–(5) and P71 Theorem 1. -/
theorem conditional_modes_of_invSq [∀ n, IsProbabilityMeasure (μ n)]
    (hX : ∀ n, Measurable (X n)) (h₁ : MeanPower μ X c 1) (h₄ : MeanPower μ X c 4)
    (hrate : CvI InvSqRate μ X c) (hW : ∀ n, MeasurePreserving (W n) P (μ n))
    (hB : ∀ n, B n ≤ mΩ) :
    Tendsto (fun n => ∫ ω, |condExp (B n) P (X n ∘ W n) ω - c| ∂P) atTop (𝓝 0) ∧
      ∀ᵐ ω ∂P, Tendsto (fun n => condExp (B n) P (X n ∘ W n) ω) atTop (𝓝 c) := by
  have hs := condMean_complete_of_tails hX h₁
    (fun _ hδ => summable_tail_integrals hX h₄ hrate hδ) hW hB
  exact ⟨condMean_l1_of_meanPower hX h₁ hW hB,
    ProgramsAS.ae_tendsto_of_summable (μ := fun _ : ℕ => P)
      (X := fun n => condExp (B n) P (X n ∘ W n)) hs P (fun _ => id) (fun _ => measurable_id)
      (fun _ => Measure.map_id)⟩

/-- The PL conditional clause of TP3 [X:24], [X:79-85] for NETSOR⊤ (P71 Theorem 1 and P68 (5)). -/
theorem netsor_conditional_modes {M K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}
    (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p)
    {f : (Fin K → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : Limits.PseudoLipschitz f L p)
    {V : ∀ n, Ω → Idx M n → ℝ} (hV : ∀ n, MeasurePreserving (V n) P (matsLaw M n))
    (hB : ∀ n, B n ≤ mΩ) :
    let X := avgT mat tr σ φ K f
    let ℓ := limT mat tr σ φ K f
    Tendsto (fun n => ∫ ω, |condExp (B n) P (X n ∘ V n) ω - ℓ| ∂P) atTop (𝓝 0) ∧
      ∀ᵐ ω ∂P, Tendsto (fun n => condExp (B n) P (X n ∘ V n) ω) atTop (𝓝 ℓ) := by
  have hm := (master_lr (mat := mat) (tr := tr) (σ := σ) hφ hf).2
  exact conditional_modes_of_invSq (X := avgT mat tr σ φ K f) (c := limT mat tr σ φ K f)
    (fun n => measurable_avgT hφ hf.continuous n)
    (hm 1 le_rfl) (hm 4 (by norm_num))
    (ProgramsAS.netsor_general_master_as.{0} mat tr σ φ hφ K f L p hf).1 hV hB

#print axioms netsor_conditional_modes

end TensorEngine.ProgramsModes
