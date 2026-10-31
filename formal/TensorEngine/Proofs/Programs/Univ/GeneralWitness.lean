/- Non-vacuity of the universality theorem (task 41): the program g⁰ = σ₀ W 1/√n, gᵏ = σₖ W tanh(gᵏ⁻¹)/√n (any
   matrix / transpose pattern) under the uniform and Rademacher entry laws (`Witnesses.lean`). The first input is the
   constant 1, so the G-vars are not identically 0: `limit_tanh_one` / `ms_tanh_uniform` show ms(g⁰) → σ₀². -/
import TensorEngine.Proofs.Programs.Univ.General
import TensorEngine.Proofs.Programs.Univ.Tanh
import TensorEngine.Proofs.Programs.Univ.Witnesses

open scoped ContDiff
open Filter Topology

noncomputable section

namespace TensorEngine.Programs.Univ

open Limits (PseudoLipschitz)

/-- The constant 1 for the first instruction, then tanh of the previous pre-activation. -/
def tanhNl (k : ℕ) (u : Fin k → ℝ) : ℝ := if k = 0 then 1 else Real.tanh (rd u (k - 1))

theorem polySmooth_tanhNl (k : ℕ) : PolySmooth (tanhNl k) := by
  by_cases hk : k = 0
  · have : tanhNl k = fun _ => 1 := funext fun u => by simp [tanhNl, hk]
    rw [this]
    exact polySmooth_const _
  · have h : k - 1 < k := by omega
    have : tanhNl k = fun u => Real.tanh (u ⟨k - 1, h⟩) := funext fun u => by simp [tanhNl, rd, h, hk]
    rw [this]
    exact polySmooth_comp_coord contDiff_tanh iteratedDeriv_tanh_bound _

variable {M : ℕ}

/-- Tanh programs under iid uniform entries on [-√3, √3] have the Gaussian limit. -/
theorem netsor_tanh_uniform (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (K : ℕ) (ψ : (Fin K → ℝ) → ℝ) (L : ℝ)
    (p : ℕ) (hψ : PseudoLipschitz ψ L p) : MasterConcl (iidLaw (uniformLaw (√3)) M) mat tr σ tanhNl K ψ :=
  netsor_general_master_univ_subG std_subG_uniform.1 std_subG_uniform.2 mat tr σ tanhNl polySmooth_tanhNl K ψ L p hψ

/-- Tanh programs under iid Rademacher entries have the Gaussian limit. -/
theorem netsor_tanh_rademacher (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (K : ℕ) (ψ : (Fin K → ℝ) → ℝ)
    (L : ℝ) (p : ℕ) (hψ : PseudoLipschitz ψ L p) : MasterConcl (iidLaw rademacher M) mat tr σ tanhNl K ψ :=
  netsor_general_master_univ_subG std_subG_rademacher.1 std_subG_rademacher.2 mat tr σ tanhNl polySmooth_tanhNl K ψ
    L p hψ

/-- Non-vacuity: for K = 1 and ψ = u₀² the limit is σ₀² (the first G-var is N(0, σ₀²)), so the theorems above
    assert ms(g⁰) → σ₀², not the trivial limit 0. -/
theorem limit_tanh_one (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) :
    ∫ ξ, (fun u : Fin 1 → ℝ => u 0 ^ 2) (zG mat tr σ tanhNl 1 (thetaStarG mat tr σ tanhNl 1 1) ξ) ∂stdPi 1
      = σ 0 ^ 2 := by
  have hgram : gramG mat tr σ tanhNl 0 (thetaStarG mat tr σ tanhNl 1 0) 0 0 = σ 0 ^ 2 := by
    simp [gramG, inp, tanhNl, sq]
  have hrow : newRowStar mat tr σ tanhNl 1 0 (thetaStarG mat tr σ tanhNl 1 0) 0 0 = |σ 0| := by
    rw [newRowStar]
    simp only [Matrix.cons_val_zero]
    rw [cholRec]
    simp [hgram, Real.sqrt_sq_eq_abs]
  have hg : ∀ ξ : Fin 1 → ℝ, zG mat tr σ tanhNl 1 (thetaStarG mat tr σ tanhNl 1 1) ξ 0 = |σ 0| * ξ 0 := by
    intro ξ
    have hθ : pg (thetaStarG mat tr σ tanhNl 1 1) 0 0 0 = |σ 0| := by
      simpa [pg, thetaStarG, growP, Fin.snoc] using hrow
    simp [zG, stG, newG, aRow, eg, Fin.snoc, hθ]
  have hsq : ∀ ξ : Fin 1 → ℝ, (|σ 0| * ξ 0) ^ 2 = σ 0 ^ 2 * (ξ 0 * ξ 0) := fun ξ => by
    rw [mul_pow, sq_abs]
    ring
  simp_rw [hg, hsq]
  rw [MeasureTheory.integral_const_mul, integral_coord_mul 1 0 0]
  simp

/-- The squared first pre-activation is pseudo-Lipschitz of degree 1, so it is a test function of the theorems above. -/
theorem pseudoLipschitz_sq_coord : ∃ L : ℝ, PseudoLipschitz (fun u : Fin 1 → ℝ => u 0 ^ 2) L 1 :=
  ⟨_, (pseudoLipschitz_coord (0 : Fin 1)).sq⟩

/-- Non-vacuity of `netsor_tanh_uniform`: ms(g⁰) = (1/n) Σᵢ (g⁰ᵢ)² tends in probability to σ₀² ≠ 0. -/
theorem ms_tanh_uniform (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun n => iidLaw (uniformLaw (√3)) M n
      {Ws | ε ≤ |(∑ i, gvarsT mat tr σ tanhNl n 1 Ws i 0 ^ 2) / n - σ 0 ^ 2|}) atTop (𝓝 0) := by
  obtain ⟨L, hL⟩ := pseudoLipschitz_sq_coord
  simpa [limit_tanh_one] using netsor_tanh_uniform mat tr σ 1 (fun u => u 0 ^ 2) L 1 hL ε hε

end TensorEngine.Programs.Univ
