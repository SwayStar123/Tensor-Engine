/- The analytic engines of the parameter induction with bad events in a rate ideal I: the LLN with a parameter
   converging with rate I (`lln_param_I`), continuity of the Cholesky coefficients when zero pivots have nonzero
   empirical pivot only on events in I (`cholRec_cvI_deg`, `inv_pivot_cvI_deg`) and entrywise `CvI` of parameter
   arrays giving convergence in norm (`cvI_norm_parGM`). Their in-probability versions are the instances
   I = `ProbRate` (`lln_param`, `cholRec_cvp_deg`, `cholRec_cvp`, `inv_pivot_cvp_deg`, at the end). -/
import TensorEngine.Proofs.Programs.Plumbing
import TensorEngine.Proofs.Programs.Rate.MomentLLN

open MeasureTheory Filter Topology Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.Rate

open Programs (LocPL stdPi cholRec cholRec_lt_same cholRec_lt_ne cholRec_diag cholRec_gt)

/-- **LLN with a parameter converging with rate I.** If the parameter leaves every δ-ball around θ₀ only on events
    in I and F is LocPL at θ₀, then (1/n) Σ_i F(θ n E, E i) → E F(θ₀, ξ) with bad events in I. -/
theorem lln_param_I {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s) {Θ : Type*} [SeminormedAddCommGroup Θ] {K : ℕ}
    {F : Θ → (Fin K → ℝ) → ℝ} {θ₀ : Θ} (hF : LocPL F θ₀) (θ : ∀ n, (Fin n → Fin K → ℝ) → Θ)
    (hθ : ∀ δ > 0, I fun n => Limits.weightLaw n K {E | δ ≤ ‖θ n E - θ₀‖}) :
    CvI I (fun n => Limits.weightLaw n K) (fun n E => (∑ i, F (θ n E) (E i)) / n) (∫ ξ, F θ₀ ξ ∂(stdPi K)) :=
  lln_param_reg_I hI (Programs.GenX.NonSmooth.LocReg.of_locPL hF) θ hθ

/-- Entrywise `CvI` of parameter arrays gives convergence in norm with bad events in I. -/
lemma cvI_norm_parGM {ι : Type*} {I : (ι → ℝ≥0∞) → Prop} (hI : RateClosed I) {Ω : ι → Type*}
    [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)} {k : ℕ}
    {θ : ∀ n, Ω n → Programs.GenX.ParG k}
    {θ₀ : Programs.GenX.ParG k} (h : ∀ s t q, CvI I μ (fun n ω => θ n ω s t q) (θ₀ s t q)) :
    ∀ δ > 0, I fun n => μ n {ω | δ ≤ ‖θ n ω - θ₀‖} := by
  intro δ hδ
  have hsub : ∀ n, {ω | δ ≤ ‖θ n ω - θ₀‖}
      ⊆ ⋃ p : Fin k × Fin k × Fin 5, {ω | δ ≤ |θ n ω p.1 p.2.1 p.2.2 - θ₀ p.1 p.2.1 p.2.2|} := by
    intro n ω hω
    by_contra hc
    simp only [Set.mem_iUnion, Set.mem_ofPred_eq, not_exists, not_le] at hc
    have : ‖θ n ω - θ₀‖ < δ := by
      refine (pi_norm_lt_iff hδ).2 fun s => (pi_norm_lt_iff hδ).2 fun t => (pi_norm_lt_iff hδ).2 fun q => ?_
      rw [Real.norm_eq_abs]
      exact hc (s, t, q)
    exact absurd hω (not_le.mpr this)
  exact hI.mono (fun n => (measure_mono (hsub n)).trans (measure_iUnion_fintype_le _ _))
    (hI.finset_sum (a := fun (p : Fin k × Fin k × Fin 5) n => μ n {ω | δ ≤ |θ n ω p.1 p.2.1 p.2.2 - θ₀ p.1 p.2.1 p.2.2|}) Finset.univ
      fun p _ => h p.1 p.2.1 p.2.2 δ hδ)

variable {M : ℕ} (mat : ℕ → Fin M)

/-- Continuity of `cholRec` with bad events in I, zero pivots allowed: every pivot of the same matrix before
    instruction k is nonzero in the limit or nonzero empirically only on events in I. -/
theorem cholRec_cvI_deg {ι : Type*} {I : (ι → ℝ≥0∞) → Prop} (hI : RateClosed I) {Ω : ι → Type*}
    [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    (Γ : ∀ n, Ω n → ℕ → ℕ → ℝ) (Γs : ℕ → ℕ → ℝ) (hΓ : ∀ a b, CvI I μ (fun n ω => Γ n ω a b) (Γs a b))
    (k : ℕ) (hpiv : ∀ u < k, mat u = mat k → cholRec mat Γs u u ≠ 0 ∨
      I fun n => μ n {ω | cholRec mat (Γ n ω) u u ≠ 0}) :
    ∀ s, CvI I μ (fun n ω => cholRec mat (Γ n ω) k s) (cholRec mat Γs k s) := by
  have key : ∀ a, a ≤ k → mat a = mat k →
      ∀ b, CvI I μ (fun n ω => cholRec mat (Γ n ω) a b) (cholRec mat Γs a b) := by
    intro a
    induction a using Nat.strong_induction_on with
    | _ a iha =>
    intro ha hma b
    induction b using Nat.strong_induction_on with
    | _ b ihb =>
    rcases lt_trichotomy b a with hba | rfl | hab
    · by_cases hm : mat b = mat a
      · have hmb : mat b = mat k := hm.trans hma
        refine CvI.congr (fun n ω => (cholRec_lt_same mat (Γ n ω) hba hm).symm) ?_
        rw [cholRec_lt_same mat Γs hba hm]
        by_cases h0 : cholRec mat Γs b b = 0
        · rcases hpiv b (by omega) hmb with hne | hz
          · exact absurd h0 hne
          · rw [h0]
            exact CvI.div_of_den_zero hI hz _
        refine CvI.div hI (CvI.sub hI (hΓ a b) ?_) (iha b hba (by omega) hmb b) h0
        refine CvI.finset_sum hI (X := fun (t : Fin b) n ω => if mat (t : ℕ) = mat a then
            cholRec mat (Γ n ω) b t * cholRec mat (Γ n ω) a t else 0)
          (a := fun (t : Fin b) => if mat (t : ℕ) = mat a then cholRec mat Γs b t * cholRec mat Γs a t else 0)
          Finset.univ fun t _ => ?_
        by_cases ht : mat (t : ℕ) = mat a
        · simp only [ht, ite_true]
          exact (iha b hba (by omega) hmb t).mul hI (ihb t t.isLt)
        · simp only [ht, ite_false]
          exact CvI.const hI 0
      · refine CvI.congr (fun n ω => (cholRec_lt_ne mat (Γ n ω) hba hm).symm) ?_
        rw [cholRec_lt_ne mat Γs hba hm]
        exact CvI.const hI 0
    · refine CvI.congr (fun n ω => (cholRec_diag mat (Γ n ω) b).symm) ?_
      rw [cholRec_diag mat Γs b]
      refine CvI.sqrt hI (CvI.sub hI (hΓ b b) ?_)
      refine CvI.finset_sum hI (X := fun (t : Fin b) n ω => if mat (t : ℕ) = mat b then
          cholRec mat (Γ n ω) b t ^ 2 else 0)
        (a := fun (t : Fin b) => if mat (t : ℕ) = mat b then cholRec mat Γs b t ^ 2 else 0)
        Finset.univ fun t _ => ?_
      by_cases ht : mat (t : ℕ) = mat b
      · simp only [ht, ite_true]
        exact (ihb t t.isLt).comp hI (fun x => x ^ 2) (continuous_pow 2).continuousAt
      · simp only [ht, ite_false]
        exact CvI.const hI 0
    · refine CvI.congr (fun n ω => (cholRec_gt mat (Γ n ω) hab).symm) ?_
      rw [cholRec_gt mat Γs hab]
      exact CvI.const hI 0
  exact key k le_rfl rfl

/-- The inverse pivot converges with bad events in I when the pivot is nonzero in the limit or nonzero
    empirically only on events in I (then both sides are 0⁻¹ = 0). -/
theorem inv_pivot_cvI_deg {ι : Type*} {I : (ι → ℝ≥0∞) → Prop} (hI : RateClosed I) {Ω : ι → Type*}
    [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)} {P : ∀ n, Ω n → ℝ} {p : ℝ}
    (hP : CvI I μ P p)
    (h : p ≠ 0 ∨ I fun n => μ n {ω | P n ω ≠ 0}) :
    CvI I μ (fun n ω => (P n ω)⁻¹) p⁻¹ := by
  by_cases h0 : p = 0
  · rcases h with hne | hz
    · exact absurd h0 hne
    · rw [h0]
      exact CvI.inv_of_zero hI hz
  · exact hP.comp hI (fun x => x⁻¹) (continuousAt_inv₀ h0)

end TensorEngine.Rate

namespace TensorEngine.Programs

/-- **LLN with a random parameter.** If θ n E → θ₀ in probability (in norm) and F is LocPL at θ₀, then
    (1/n) Σ_i F(θ n E, E i) → E F(θ₀, ξ), ξ ~ N(0, I_K), the rows E i being iid N(0, I_K). -/
theorem lln_param {Θ : Type*} [SeminormedAddCommGroup Θ] {K : ℕ} {F : Θ → (Fin K → ℝ) → ℝ} {θ₀ : Θ}
    (hF : LocPL F θ₀) (θ : ∀ n, (Fin n → Fin K → ℝ) → Θ)
    (hθ : ∀ δ > 0, Tendsto (fun n => Limits.weightLaw n K {E | δ ≤ ‖θ n E - θ₀‖}) atTop (𝓝 0)) :
    CvP (fun n => Limits.weightLaw n K) (fun n E => (∑ i, F (θ n E) (E i)) / n) (∫ ξ, F θ₀ ξ ∂(stdPi K)) :=
  Rate.lln_param_I Rate.rateIdeal_probRate hF θ hθ

variable {M : ℕ} (mat : ℕ → Fin M)

/-- **Continuity of `cholRec` in probability, zero pivots allowed.** If every Gram entry converges in probability,
    and every pivot of the same matrix before instruction k is either nonzero in the limit or zero with probability
    → 1 at finite n, then row k of the Cholesky coefficients converges in probability to the row of the limit. -/
theorem cholRec_cvp_deg {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    (Γ : ∀ n, Ω n → ℕ → ℕ → ℝ) (Γs : ℕ → ℕ → ℝ) (hΓ : ∀ a b, CvP μ (fun n ω => Γ n ω a b) (Γs a b))
    (k : ℕ) (hpiv : ∀ u < k, mat u = mat k → cholRec mat Γs u u ≠ 0 ∨
      Tendsto (fun n => μ n {ω | cholRec mat (Γ n ω) u u ≠ 0}) atTop (𝓝 0)) :
    ∀ s, CvP μ (fun n ω => cholRec mat (Γ n ω) k s) (cholRec mat Γs k s) :=
  Rate.cholRec_cvI_deg mat Rate.rateClosed_probRate Γ Γs hΓ k hpiv

/-- Continuity of `cholRec` in probability: if every Gram entry converges in probability, and every pivot
    of the same matrix before instruction k is nonzero in the limit, then row k of the Cholesky coefficients
    converges in probability to the row of the limit. -/
theorem cholRec_cvp {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    (Γ : ∀ n, Ω n → ℕ → ℕ → ℝ) (Γs : ℕ → ℕ → ℝ) (hΓ : ∀ a b, CvP μ (fun n ω => Γ n ω a b) (Γs a b))
    (k : ℕ) (hpiv : ∀ u < k, mat u = mat k → cholRec mat Γs u u ≠ 0) :
    ∀ s, CvP μ (fun n ω => cholRec mat (Γ n ω) k s) (cholRec mat Γs k s) :=
  cholRec_cvp_deg mat Γ Γs hΓ k fun u hu hm => Or.inl (hpiv u hu hm)

/-- The inverse pivot (the λ of a use whose matrix is used again) converges in probability when the pivot is
    nonzero in the limit or zero with probability → 1 (then both sides are 0⁻¹ = 0). -/
theorem inv_pivot_cvp_deg {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {P : ∀ n, Ω n → ℝ} {p : ℝ} (hP : CvP μ P p)
    (h : p ≠ 0 ∨ Tendsto (fun n => μ n {ω | P n ω ≠ 0}) atTop (𝓝 0)) :
    CvP μ (fun n ω => (P n ω)⁻¹) p⁻¹ :=
  Rate.inv_pivot_cvI_deg Rate.rateClosed_probRate hP h

end TensorEngine.Programs
