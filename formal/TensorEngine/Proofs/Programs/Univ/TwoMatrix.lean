/- The two-stage nondegenerate witness programs (task 41): g⁰ = σ₀ W₀ 1/√n, g¹ = σ₁ W₁ f(g⁰)/√n on two distinct matrices,
   without transposes. `limit_two`: the Gaussian limit of the second mean square, ms(g¹) → σ₁² E f(σ₀ ξ)² (`limStage`
   of the reuse theorem at K = 2, transported to `zG` / `thetaStarG` by `zG_false_free`). -/
import TensorEngine.Proofs.Programs.Degenerate.Special
import TensorEngine.Proofs.Programs.Kernel
import TensorEngine.Proofs.Programs.Univ.Defs

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.Univ

open Limits (PseudoLipschitz)

/-- Two distinct matrices: instruction 0 uses W₀, every later instruction W₁. -/
def twoMat : ℕ → Fin 2 := fun k => if k = 0 then 0 else 1

lemma twoMat_ne : twoMat 0 ≠ twoMat 1 := by simp [twoMat]

/-- A continuous function of the first coordinate of N(0, I₁) is integrated against N(0, 1). -/
lemma integral_stdPi_one {F : ℝ → ℝ} (hF : Continuous F) :
    ∫ ξ, F (ξ 0) ∂stdPi 1 = ∫ x, F x ∂gaussianReal 0 1 := by
  have := integral_map (μ := stdPi 1) (φ := fun x : Fin 1 → ℝ => x 0) (f := F)
    (measurable_pi_apply 0).aemeasurable hF.aestronglyMeasurable
  rw [← stdG_fin, map_coord] at this
  exact this.symm

variable {M : ℕ} {mat : ℕ → Fin M} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {f : ℝ → ℝ}

lemma limStage_one (h0 : ∀ u, φ 0 u = 1) : limStage mat σ φ 1 0 0 = |σ 0| := by
  show cholRec mat (limGram σ φ (limStage mat σ φ 0)) 0 0 = |σ 0|
  rw [cholRec]
  simp [limGram, inp, h0, Real.sqrt_mul_self_eq_abs]

/-- The second row of the stage-2 limit: no weight on ξ₀, squared weight σ₁² E f(|σ₀| ξ)² on ξ₁. -/
lemma limStage_two_row (hf : Continuous f) (hd : mat 0 ≠ mat 1) (h0 : ∀ u, φ 0 u = 1)
    (h1 : ∀ u, φ 1 u = f (u 0)) :
    limStage mat σ φ 2 1 0 = 0 ∧
    limStage mat σ φ 2 1 1 ^ 2 = σ 1 ^ 2 * ∫ x, f (|σ 0| * x) ^ 2 ∂gaussianReal 0 1 := by
  have hΓ : limGram σ φ (limStage mat σ φ 1) 1 1 = σ 1 ^ 2 * ∫ x, f (|σ 0| * x) ^ 2 ∂gaussianReal 0 1 := by
    have : ∀ ξ : Fin 1 → ℝ, inp σ φ 1 1 (mv (limStage mat σ φ 1) ξ) * inp σ φ 1 1 (mv (limStage mat σ φ 1) ξ)
        = σ 1 ^ 2 * f (|σ 0| * ξ 0) ^ 2 := fun ξ => by
      simp [inp, h1, mv, limStage_one h0]
      ring
    rw [limGram]
    simp_rw [this]
    rw [integral_const_mul, integral_stdPi_one (F := fun x => f (|σ 0| * x) ^ 2) (by fun_prop)]
  have hnn : 0 ≤ limGram σ φ (limStage mat σ φ 1) 1 1 :=
    integral_nonneg fun ξ => mul_self_nonneg _
  constructor
  · show cholRec mat (limGram σ φ (limStage mat σ φ 1)) 1 0 = 0
    rw [cholRec]
    simp [hd]
  · show cholRec mat (limGram σ φ (limStage mat σ φ 1)) 1 1 ^ 2 = _
    rw [cholRec]
    simp [hd]
    rw [Real.sq_sqrt hnn, hΓ]

/-- The second mean square of the stage-2 limit: σ₁² E f(|σ₀| ξ)², ξ ~ N(0, 1). -/
theorem integral_sq_limStage_two (hf : Continuous f) (hd : mat 0 ≠ mat 1) (h0 : ∀ u, φ 0 u = 1)
    (h1 : ∀ u, φ 1 u = f (u 0)) :
    ∫ ξ, mv (limStage mat σ φ 2) ξ 1 ^ 2 ∂stdPi 2 = σ 1 ^ 2 * ∫ x, f (|σ 0| * x) ^ 2 ∂gaussianReal 0 1 := by
  obtain ⟨hr0, hr1⟩ := limStage_two_row (σ := σ) hf hd h0 h1
  have := integral_mv_mul (limStage mat σ φ 2) 1 1
  simp only [← sq] at this
  rw [this, Fin.sum_univ_two, hr0, hr1]
  ring

/-- **The limit of ms(g¹)** for g⁰ = σ₀ W₀ 1/√n, g¹ = σ₁ W₁ f(g⁰)/√n in the general NETSOR⊤ form
    (`zG` / `thetaStarG`, no transposes). -/
theorem limit_two (hf : Continuous f) (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ k) L p) (hd : mat 0 ≠ mat 1)
    (h0 : ∀ u, φ 0 u = 1) (h1 : ∀ u, φ 1 u = f (u 0)) :
    ∫ ξ, zG mat (fun _ => false) σ φ 2 (thetaStarG mat (fun _ => false) σ φ 2 2) ξ 1 ^ 2 ∂stdPi 2
      = σ 1 ^ 2 * ∫ x, f (|σ 0| * x) ^ 2 ∂gaussianReal 0 1 := by
  have hz := zG_false_free (K := 2) mat σ φ hφ 2 le_rfl
  simp_rw [hz]
  exact integral_sq_limStage_two hf hd h0 h1

end TensorEngine.Programs.Univ
