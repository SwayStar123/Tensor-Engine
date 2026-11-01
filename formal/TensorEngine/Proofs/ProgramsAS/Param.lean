/- The analytic engines of the parameter induction with bad events in a rate ideal I: the LLN with a parameter
   converging with rate I (`lln_param_I`), continuity of the Cholesky coefficients when zero pivots have nonzero
   empirical pivot only on events in I (`cholRec_cvI_deg`, `inv_pivot_cvI_deg`) and entrywise `CvI` of parameter
   arrays giving convergence in norm (`cvI_norm_parGM`). Their in-probability versions are the instances
   I = `ProbRate` (`lln_param`, `cholRec_cvp_deg`, `cholRec_cvp`, `inv_pivot_cvp_deg`, at the end). -/
import TensorEngine.Proofs.Programs.General.X.MDefs
import TensorEngine.Proofs.Programs.Transpose.LocPL
import TensorEngine.Proofs.ProgramsAS.Rows

open MeasureTheory Filter Topology Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.ProgramsAS

open Limits (PseudoLipschitz)
open Programs (LocPL stdPi cholRec cholRec_lt_same cholRec_lt_ne cholRec_diag cholRec_gt)

/-- **LLN with a parameter converging with rate I.** If the parameter leaves every δ-ball around θ₀ only on events
    in I and F is LocPL at θ₀, then (1/n) Σ_i F(θ n E, E i) → E F(θ₀, ξ) with bad events in I. -/
theorem lln_param_I {I : (ℕ → ℝ≥0∞) → Prop} (hI : RateIdeal I) {Θ : Type*} [SeminormedAddCommGroup Θ] {K : ℕ}
    {F : Θ → (Fin K → ℝ) → ℝ} {θ₀ : Θ} (hF : LocPL F θ₀) (θ : ∀ n, (Fin n → Fin K → ℝ) → Θ)
    (hθ : ∀ δ > 0, I fun n => Limits.weightLaw n K {E | δ ≤ ‖θ n E - θ₀‖}) :
    CvI I (fun n => Limits.weightLaw n K) (fun n E => (∑ i, F (θ n E) (E i)) / n) (∫ ξ, F θ₀ ξ ∂(stdPi K)) := by
  intro ε hε
  obtain ⟨L, p, hL, h⟩ := hF.abs
  set c := ∫ ξ, F θ₀ ξ ∂(stdPi K)
  set B : (Fin K → ℝ) → ℝ := fun u => (1 + ‖u‖) ^ (p + 1) with hBdef
  have hB : PseudoLipschitz B (p + 1) p := Limits.pseudoLipschitz_one_add_norm_pow p
  have hF0 : PseudoLipschitz (F θ₀) L p := by
    intro e e'
    have := h θ₀ θ₀ e e' (by simp) (by simp)
    simpa using this
  set mB := ∫ u, B u ∂(stdPi K)
  set K1 : ℝ := L * 2 ^ p with hK1
  have hK1nn : 0 ≤ K1 := by positivity
  set η : ℝ := min 1 (ε / (2 * (K1 * (|mB| + 1) + 1))) with hη
  have hη0 : 0 < η := lt_min one_pos (div_pos hε (by positivity))
  have hη1 : η ≤ 1 := min_le_left _ _
  have hηK : K1 * η * (|mB| + 1) ≤ ε / 2 := by
    have h1 : η ≤ ε / (2 * (K1 * (|mB| + 1) + 1)) := min_le_right _ _
    have hpos : 0 ≤ K1 * (|mB| + 1) := by positivity
    calc K1 * η * (|mB| + 1) = (K1 * (|mB| + 1)) * η := by ring
      _ ≤ (K1 * (|mB| + 1)) * (ε / (2 * (K1 * (|mB| + 1) + 1))) := mul_le_mul_of_nonneg_left h1 hpos
      _ ≤ ε / 2 := by
          rw [mul_div_assoc', div_le_div_iff₀ (by positivity) (by norm_num)]
          nlinarith
  have hpt : ∀ θ1 : Θ, ‖θ1 - θ₀‖ < η → ∀ e, |F θ1 e - F θ₀ e| ≤ K1 * η * B e := by
    intro θ1 h1 e
    have := h θ1 θ₀ e e (h1.le.trans hη1) (by simp)
    simp only [sub_self, norm_zero, add_zero] at this
    refine this.trans ?_
    have hs : 1 + ‖e‖ + ‖e‖ ≤ 2 * (1 + ‖e‖) := by linarith
    calc L * (1 + ‖e‖ + ‖e‖) ^ p * ‖θ1 - θ₀‖ ≤ L * (2 * (1 + ‖e‖)) ^ p * η := by
          gcongr
      _ = K1 * η * (1 + ‖e‖) ^ p := by rw [hK1, mul_pow]; ring
      _ ≤ K1 * η * B e := by
          gcongr
          exact pow_le_pow_right₀ (by linarith [norm_nonneg e]) (Nat.le_succ p)
  set E1 : ∀ n, Set (Fin n → Fin K → ℝ) := fun n => {E | η ≤ ‖θ n E - θ₀‖}
  set E2 : ∀ n, Set (Fin n → Fin K → ℝ) := fun n => {E | 1 ≤ |(∑ i, B (E i)) / n - mB|}
  set E3 : ∀ n, Set (Fin n → Fin K → ℝ) := fun n => {E | ε / 2 ≤ |(∑ i, F θ₀ (E i)) / n - c|}
  have hsub : ∀ n, 0 < n → {E : Fin n → Fin K → ℝ | ε ≤ |(∑ i, F (θ n E) (E i)) / n - c|}
      ⊆ E1 n ∪ E2 n ∪ E3 n := by
    intro n hn E hE
    by_contra hc
    simp only [Set.mem_union, not_or, E1, E2, E3, Set.mem_ofPred_eq, not_le] at hc
    obtain ⟨⟨h1, h2⟩, h3⟩ := hc
    simp only [Set.mem_ofPred_eq] at hE
    have hn' : (0 : ℝ) < n := by exact_mod_cast hn
    have hdiff : |(∑ i, F (θ n E) (E i)) / n - (∑ i, F θ₀ (E i)) / n| ≤ K1 * η * ((∑ i, B (E i)) / n) := by
      rw [← sub_div, abs_div, abs_of_pos hn', ← sum_sub_distrib, mul_div_assoc', mul_sum]
      exact div_le_div_of_nonneg_right ((abs_sum_le_sum_abs _ _).trans
        (sum_le_sum fun i _ => hpt (θ n E) h1 (E i))) hn'.le
    have hBavg : (∑ i, B (E i)) / n ≤ |mB| + 1 := by
      have := (abs_lt.mp h2).2
      linarith [le_abs_self mB]
    have hK : K1 * η * ((∑ i, B (E i)) / n) ≤ ε / 2 :=
      (mul_le_mul_of_nonneg_left hBavg (by positivity)).trans hηK
    have := abs_sub_le ((∑ i, F (θ n E) (E i)) / n) ((∑ i, F θ₀ (E i)) / n) c
    linarith
  have hE1 := hθ η hη0
  have hE2 := lln_rows_I hI hB 1 one_pos
  have hE3 := lln_rows_I hI hF0 (ε / 2) (by linarith)
  refine hI.mono (fun n => prob_le_one) ((eventually_gt_atTop 0).mono fun n hn => ?_) (hI.add (hI.add hE1 hE2) hE3)
  simp only [Pi.add_apply]
  refine (measure_mono (hsub n hn)).trans ((measure_union_le _ _).trans ?_)
  gcongr
  exact measure_union_le _ _

/-- Entrywise `CvI` of parameter arrays gives convergence in norm with bad events in I. -/
lemma cvI_norm_parGM {I : (ℕ → ℝ≥0∞) → Prop} (hI : RateIdeal I) {Ω : ℕ → Type*}
    [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)] {k : ℕ}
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
  exact hI.of_le (fun n => prob_le_one) (fun n => (measure_mono (hsub n)).trans (measure_iUnion_fintype_le _ _))
    (hI.finset_sum (a := fun (p : Fin k × Fin k × Fin 5) n => μ n {ω | δ ≤ |θ n ω p.1 p.2.1 p.2.2 - θ₀ p.1 p.2.1 p.2.2|}) Finset.univ
      fun p _ => h p.1 p.2.1 p.2.2 δ hδ)

variable {M : ℕ} (mat : ℕ → Fin M)

/-- Continuity of `cholRec` with bad events in I, zero pivots allowed: every pivot of the same matrix before
    instruction k is nonzero in the limit or nonzero empirically only on events in I. -/
theorem cholRec_cvI_deg {I : (ℕ → ℝ≥0∞) → Prop} (hI : RateIdeal I) {Ω : ℕ → Type*}
    [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)]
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
theorem inv_pivot_cvI_deg {I : (ℕ → ℝ≥0∞) → Prop} (hI : RateIdeal I) {Ω : ℕ → Type*}
    [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)] {P : ∀ n, Ω n → ℝ} {p : ℝ}
    (hP : CvI I μ P p)
    (h : p ≠ 0 ∨ I fun n => μ n {ω | P n ω ≠ 0}) :
    CvI I μ (fun n ω => (P n ω)⁻¹) p⁻¹ := by
  by_cases h0 : p = 0
  · rcases h with hne | hz
    · exact absurd h0 hne
    · rw [h0]
      exact CvI.inv_of_zero hI hz
  · exact hP.comp hI (fun x => x⁻¹) (continuousAt_inv₀ h0)

end TensorEngine.ProgramsAS

namespace TensorEngine.Programs

/-- **LLN with a random parameter.** If θ n E → θ₀ in probability (in norm) and F is LocPL at θ₀, then
    (1/n) Σ_i F(θ n E, E i) → E F(θ₀, ξ), ξ ~ N(0, I_K), the rows E i being iid N(0, I_K). -/
theorem lln_param {Θ : Type*} [SeminormedAddCommGroup Θ] {K : ℕ} {F : Θ → (Fin K → ℝ) → ℝ} {θ₀ : Θ}
    (hF : LocPL F θ₀) (θ : ∀ n, (Fin n → Fin K → ℝ) → Θ)
    (hθ : ∀ δ > 0, Tendsto (fun n => Limits.weightLaw n K {E | δ ≤ ‖θ n E - θ₀‖}) atTop (𝓝 0)) :
    CvP (fun n => Limits.weightLaw n K) (fun n E => (∑ i, F (θ n E) (E i)) / n) (∫ ξ, F θ₀ ξ ∂(stdPi K)) :=
  ProgramsAS.lln_param_I ProgramsAS.rateIdeal_probRate hF θ hθ

variable {M : ℕ} (mat : ℕ → Fin M)

/-- **Continuity of `cholRec` in probability, zero pivots allowed.** If every Gram entry converges in probability,
    and every pivot of the same matrix before instruction k is either nonzero in the limit or zero with probability
    → 1 at finite n, then row k of the Cholesky coefficients converges in probability to the row of the limit. -/
theorem cholRec_cvp_deg {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    [∀ n, IsProbabilityMeasure (μ n)]
    (Γ : ∀ n, Ω n → ℕ → ℕ → ℝ) (Γs : ℕ → ℕ → ℝ) (hΓ : ∀ a b, CvP μ (fun n ω => Γ n ω a b) (Γs a b))
    (k : ℕ) (hpiv : ∀ u < k, mat u = mat k → cholRec mat Γs u u ≠ 0 ∨
      Tendsto (fun n => μ n {ω | cholRec mat (Γ n ω) u u ≠ 0}) atTop (𝓝 0)) :
    ∀ s, CvP μ (fun n ω => cholRec mat (Γ n ω) k s) (cholRec mat Γs k s) :=
  ProgramsAS.cholRec_cvI_deg mat ProgramsAS.rateIdeal_probRate Γ Γs hΓ k hpiv

/-- Continuity of `cholRec` in probability: if every Gram entry converges in probability, and every pivot
    of the same matrix before instruction k is nonzero in the limit, then row k of the Cholesky coefficients
    converges in probability to the row of the limit. -/
theorem cholRec_cvp {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    [∀ n, IsProbabilityMeasure (μ n)]
    (Γ : ∀ n, Ω n → ℕ → ℕ → ℝ) (Γs : ℕ → ℕ → ℝ) (hΓ : ∀ a b, CvP μ (fun n ω => Γ n ω a b) (Γs a b))
    (k : ℕ) (hpiv : ∀ u < k, mat u = mat k → cholRec mat Γs u u ≠ 0) :
    ∀ s, CvP μ (fun n ω => cholRec mat (Γ n ω) k s) (cholRec mat Γs k s) :=
  cholRec_cvp_deg mat Γ Γs hΓ k fun u hu hm => Or.inl (hpiv u hu hm)

/-- The inverse pivot (the λ of a use whose matrix is used again) converges in probability when the pivot is
    nonzero in the limit or zero with probability → 1 (then both sides are 0⁻¹ = 0). -/
theorem inv_pivot_cvp_deg {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    [∀ n, IsProbabilityMeasure (μ n)] {P : ∀ n, Ω n → ℝ} {p : ℝ} (hP : CvP μ P p)
    (h : p ≠ 0 ∨ Tendsto (fun n => μ n {ω | P n ω ≠ 0}) atTop (𝓝 0)) :
    CvP μ (fun n ω => (P n ω)⁻¹) p⁻¹ :=
  ProgramsAS.inv_pivot_cvI_deg ProgramsAS.rateIdeal_probRate hP h

end TensorEngine.Programs
