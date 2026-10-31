/- Joint row LLNs in the `LocPoly` calculus: parameters depending on both row families, rows first or second, and a
   random function replaced by its limit. -/
import TensorEngine.Proofs.Programs.Training.LocPoly
import TensorEngine.Soundness.RatesRows

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (CvP stdPi)
open Programs.Training (LocPoly pd pd_self memLp_of_pow_bound)

/-! ## Joint row LLNs in the `LocPoly` calculus -/

section Joint

/-- A `Fin r` parameter as a sequence (0 beyond r). -/
def extN {r : ℕ} (θs : Fin r → ℝ) : ℕ → ℝ := fun s => if h : s < r then θs ⟨s, h⟩ else 0

/-- `LocPoly` for a `Fin r` parameter. -/
abbrev LocPolyF (r : ℕ) {q : ℕ} (Ψ : (Fin r → ℝ) → (Fin q → ℝ) → ℝ) (θs : Fin r → ℝ) : Prop :=
  LocPoly r (fun θ x => Ψ (fun c => θ c) x) (extN θs)

private lemma extN_fin {r : ℕ} (θ : Fin r → ℝ) : (fun c : Fin r => extN θ c) = θ := by
  funext c
  simp [extN, c.2]

private lemma pd_extN {r : ℕ} (θ θs : Fin r → ℝ) : pd r (extN θ) (extN θs) = ‖θ - θs‖ := by
  rw [pd]
  congr 1
  funext c
  simp [extN, c.2]

lemma LocPolyF.lip {r q : ℕ} {Ψ : (Fin r → ℝ) → (Fin q → ℝ) → ℝ} {θs : Fin r → ℝ} (h : LocPolyF r Ψ θs) :
    MemLp (Ψ θs) 2 (stdPi q) ∧ ∃ K, MemLp K 2 (stdPi q) ∧
      ∀ θ x, ‖θ - θs‖ ≤ 1 → |Ψ θ x - Ψ θs x| ≤ ‖θ - θs‖ * K x := by
  obtain ⟨hm, C, hC, p, hb⟩ := h
  beta_reduce at hm hb
  have h0 : pd r (extN θs) (extN θs) ≤ 1 := by
    rw [pd_self]
    exact zero_le_one
  have hm0 : Measurable (Ψ θs) := by
    have := hm (extN θs)
    rwa [extN_fin] at this
  refine ⟨memLp_of_pow_bound hm0.aestronglyMeasurable hC p fun x => ?_,
    fun x => C * (1 + ‖x‖) ^ p, memLp_of_pow_bound (by fun_prop) hC p fun x => ?_, fun θ x hθ => ?_⟩
  · have := (hb _ _ x h0 h0).1
    rwa [extN_fin] at this
  · rw [abs_of_nonneg (by positivity)]
  · have hθ' : pd r (extN θ) (extN θs) ≤ 1 := by rwa [pd_extN]
    have := (hb (extN θ) (extN θs) x hθ' h0).2
    rwa [pd_extN, extN_fin, extN_fin, mul_comm] at this

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)]
  {q r : ℕ}

/-- The row average of an L² function converges (`lln_paramProdN_joint` without parameters). -/
private lemma cvP_rowAvg {g : (Fin q → ℝ) → ℝ} (hg : MemLp g 2 (stdPi q)) :
    CvP (fun n => (μ n).prod (Limits.weightLaw n q)) (fun n p => (∑ i, g (p.2 i)) / n) (∫ x, g x ∂(stdPi q)) :=
  lln_paramProdN_joint μ (r := 0) (fun _ x => g x) 0 (fun _ => 0) hg MemLp.zero' (fun _ x _ => by simp)
    (θ := fun _ _ => 0) fun c => c.elim0

/-- Rows second, parameters depending on both factors. -/
theorem lln_locPolyF_snd {Ψ : (Fin r → ℝ) → (Fin q → ℝ) → ℝ} {θs : Fin r → ℝ} (hΨ : LocPolyF r Ψ θs)
    {θ : ∀ n, Ω n × (Fin n → Fin q → ℝ) → Fin r → ℝ}
    (hθ : ∀ c, CvP (fun n => (μ n).prod (Limits.weightLaw n q)) (fun n p => θ n p c) (θs c)) :
    CvP (fun n => (μ n).prod (Limits.weightLaw n q)) (fun n p => (∑ i, Ψ (θ n p) (p.2 i)) / n)
      (∫ x, Ψ θs x ∂(stdPi q)) := by
  obtain ⟨hΨ', K, hK, hlip⟩ := hΨ.lip
  exact lln_paramProdN_joint μ Ψ θs K hΨ' hK hlip hθ

/-- Rows first (the j-rows of `rowLaw`). -/
theorem lln_locPolyF_fst {Ψ : (Fin r → ℝ) → (Fin q → ℝ) → ℝ} {θs : Fin r → ℝ} (hΨ : LocPolyF r Ψ θs)
    {θ : ∀ n, (Fin n → Fin q → ℝ) × Ω n → Fin r → ℝ}
    (hθ : ∀ c, CvP (fun n => (Limits.weightLaw n q).prod (μ n)) (fun n p => θ n p c) (θs c)) :
    CvP (fun n => (Limits.weightLaw n q).prod (μ n)) (fun n p => (∑ i, Ψ (θ n p) (p.1 i)) / n)
      (∫ x, Ψ θs x ∂(stdPi q)) := by
  have h := lln_locPolyF_snd μ hΨ (θ := fun n p => θ n p.swap) fun c =>
    (hθ c).transport (f := fun n => Prod.swap) (fun _ => measurable_swap) fun n => Measure.prod_swap
  exact h.transport (f := fun n => Prod.swap) (fun _ => measurable_swap)
    fun n => Measure.prod_swap

/-- Rows second, with a random function `F` (any dependence) replaced by its limit `Fl`. -/
theorem lln_randFun_snd {Ψ : (Fin r → ℝ) → (ℝ → ℝ) → (Fin q → ℝ) → ℝ} {θs : Fin r → ℝ} {Fl : ℝ → ℝ}
    (hΨ : LocPolyF r (fun θ x => Ψ θ Fl x) θs) {K₂ : (Fin q → ℝ) → ℝ} (hK₂ : MemLp K₂ 2 (stdPi q))
    (hlipF : ∀ θ f g x δ, ‖θ - θs‖ ≤ 1 → 0 ≤ δ → (∀ t, |f t - g t| ≤ δ * (1 + |t|)) →
      |Ψ θ f x - Ψ θ g x| ≤ δ * K₂ x)
    {θ : ∀ n, Ω n × (Fin n → Fin q → ℝ) → Fin r → ℝ} {F : ∀ n, Ω n × (Fin n → Fin q → ℝ) → ℝ → ℝ}
    (hθ : ∀ c, CvP (fun n => (μ n).prod (Limits.weightLaw n q)) (fun n p => θ n p c) (θs c))
    (hF : SupCvP (fun n => (μ n).prod (Limits.weightLaw n q)) F Fl) :
    CvP (fun n => (μ n).prod (Limits.weightLaw n q)) (fun n p => (∑ i, Ψ (θ n p) (F n p) (p.2 i)) / n)
      (∫ x, Ψ θs Fl x ∂(stdPi q)) := by
  obtain ⟨hΨ', K₁, hK₁, hlipθ⟩ := hΨ.lip
  exact lln_param_randFun (μ := fun n => (μ n).prod (Limits.weightLaw n q)) Ψ θs Fl K₁ K₂ hlipθ hlipF
    (fun _ p i => p.2 i) (a := ∫ x, Ψ θs Fl x ∂(stdPi q)) (b₁ := ∫ x, K₁ x ∂(stdPi q))
    (b₂ := ∫ x, K₂ x ∂(stdPi q)) (cvP_rowAvg μ hΨ') (cvP_rowAvg μ hK₁) (cvP_rowAvg μ hK₂) hθ hF

end Joint

end TensorEngine.Soundness
