import TensorEngine.Proofs.Programs.Plumbing
import TensorEngine.Proofs.Programs.Rate.MomentLLN

open MeasureTheory Filter Topology

namespace TensorEngine.Programs.GenX.NonSmooth

/-- A measurable function with polynomial growth is in L² under N(0, I). -/
lemma memLp_two_of_bound {K : ℕ} {f : (Fin K → ℝ) → ℝ} (hf : Measurable f) {C : ℝ} {p : ℕ}
    (h : ∀ e, |f e| ≤ C * (1 + ‖e‖) ^ p) : MemLp f 2 (stdPi K) := by
  simpa using memLp_stdPi_of_growth (by decide : 0 < 2) hf h

variable {Θ : Type*} [SeminormedAddCommGroup Θ]

/-- Coordinatewise convergence in probability controls the parameter sup norm. -/
lemma tendsto_norm_of_cvP {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {r : ℕ} {θs : Fin r → ℝ} {θ : ∀ n, Ω n → Fin r → ℝ}
    (hθ : ∀ a, CvP μ (fun n ω => θ n ω a) (θs a)) {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n => μ n {ω | δ ≤ ‖θ n ω - θs‖}) atTop (𝓝 0) := by
  have h : CvP μ (fun n ω => ‖θ n ω - θs‖) 0 :=
    Rate.CvI.norm_pi Rate.rateClosed_probRate (Z := fun a n ω => θ n ω a) hθ
  simpa only [sub_zero, abs_norm] using h δ hδ

lemma LocReg.growth {K : ℕ} {F : Θ → (Fin K → ℝ) → ℝ} {θ₀ : Θ} (hF : LocReg F θ₀) :
    ∃ (C : ℝ) (p : ℕ), 0 ≤ C ∧ ∀ θ e, ‖θ - θ₀‖ ≤ 1 → |F θ e| ≤ C * (1 + ‖e‖) ^ p := by
  obtain ⟨_, C, p, _, hC, hg, _⟩ := hF
  exact ⟨C, p, hC, hg⟩

lemma LocReg.memLp {K : ℕ} {F : Θ → (Fin K → ℝ) → ℝ} {θ₀ : Θ} (hF : LocReg F θ₀) :
    MemLp (F θ₀) 2 (stdPi K) := by
  obtain ⟨C, p, _, hg⟩ := hF.growth
  exact memLp_two_of_bound hF.1 (C := C) (p := p) fun e => hg θ₀ e (by simp)

/-- The parameter may use additional randomness; only the row averages need a law of large numbers. -/
theorem lln_param_reg_of_rows {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {K : ℕ} {F : Θ → (Fin K → ℝ) → ℝ} {θ₀ : Θ} (hF : LocReg F θ₀)
    (R : ∀ n, Ω n → Fin n → Fin K → ℝ)
    (hR : ∀ {g}, MemLp g 2 (stdPi K) →
      CvP μ (fun n E => (∑ i, g (R n E i)) / n) (∫ e, g e ∂(stdPi K)))
    (θ : ∀ n, Ω n → Θ)
    (hθ : ∀ δ > 0, Tendsto (fun n => μ n {E | δ ≤ ‖θ n E - θ₀‖}) atTop (𝓝 0)) :
    CvP μ (fun n E => (∑ i, F (θ n E) (R n E i)) / n) (∫ ξ, F θ₀ ξ ∂(stdPi K)) := by
  have hbase := hR hF.memLp
  obtain ⟨_, C, p, D, _, _, hDm, hDb, hD, hlim⟩ := hF
  exact Rate.lln_envelope Rate.rateClosed_probRate (μ := μ) (Filter.Eventually.of_forall hD)
    (tendsto_integral_stdPi_of_growth hDm hDb hlim) R θ hbase
    (fun j => hR (memLp_two_of_bound (hDm j) (hDb j))) hθ

/-- **LLN with a random parameter, for LocReg functions.** -/
theorem lln_param_reg {K : ℕ} {F : Θ → (Fin K → ℝ) → ℝ} {θ₀ : Θ} (hF : LocReg F θ₀)
    (θ : ∀ n, (Fin n → Fin K → ℝ) → Θ)
    (hθ : ∀ δ > 0, Tendsto (fun n => Limits.weightLaw n K {E | δ ≤ ‖θ n E - θ₀‖}) atTop (𝓝 0)) :
    CvP (fun n => Limits.weightLaw n K) (fun n E => (∑ i, F (θ n E) (E i)) / n) (∫ ξ, F θ₀ ξ ∂(stdPi K)) :=
  Rate.lln_param_reg_I Rate.rateIdeal_probRate hF θ hθ

end TensorEngine.Programs.GenX.NonSmooth
