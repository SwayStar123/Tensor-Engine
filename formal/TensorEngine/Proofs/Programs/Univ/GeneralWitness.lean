/- Non-vacuity of the universality theorem (task 41): the program g⁰ = σ₀ W 1/√n, gᵏ = σₖ W tanh(gᵏ⁻¹)/√n (any
   matrix / transpose pattern) under the uniform and Rademacher entry laws (`Witnesses.lean`). The first input is the
   constant 1, so the G-vars are not identically 0: `limit_tanh_one` / `ms_tanh_uniform` show ms(g⁰) → σ₀².
   A nondegenerate second stage on two distinct matrices (`TwoMatrix.lean`): ms(g¹) → σ₁² E tanh(σ₀ ξ)² > 0 for
   σ₀σ₁ ≠ 0 (`limit_tanh_two`, `limit_tanh_two_pos`, `ms_tanh_two_uniform`). -/
import TensorEngine.Proofs.Programs.Univ.General
import TensorEngine.Proofs.Programs.Univ.Tanh
import TensorEngine.Proofs.Programs.Univ.TwoMatrix
import TensorEngine.Proofs.Programs.Univ.Witnesses

open scoped ContDiff
open MeasureTheory ProbabilityTheory Filter Topology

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

/-- Non-vacuity: for K = 1 and ψ = u₀² the limit is σ₀² (the first G-var is N(0, σ₀²)), which is ≠ 0 for σ₀ ≠ 0, so
    the theorems above assert ms(g⁰) → σ₀², not the trivial limit 0. -/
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

/-! ### A nondegenerate witness with two distinct matrices -/

lemma tanh_eq_zero {y : ℝ} (h : Real.tanh y = 0) : y = 0 := by
  rw [Real.tanh_eq_sinh_div_cosh, div_eq_zero_iff] at h
  exact h.elim Real.sinh_eq_zero.1 fun h => absurd h (Real.cosh_pos y).ne'

lemma continuous_tanh : Continuous Real.tanh := contDiff_tanh.continuous

lemma integral_tanh_sq_pos {c : ℝ} (hc : c ≠ 0) : 0 < ∫ x, Real.tanh (c * x) ^ 2 ∂gaussianReal 0 1 := by
  have hint : Integrable (fun x => Real.tanh (c * x) ^ 2) (gaussianReal 0 1) := by
    refine Integrable.of_bound ((continuous_tanh.comp (continuous_const.mul continuous_id)).pow 2).aestronglyMeasurable
      1 (Filter.Eventually.of_forall fun x => ?_)
    rw [Real.norm_eq_abs, abs_sq, sq_le_one_iff_abs_le_one, abs_le]
    exact ⟨(Real.neg_one_lt_tanh _).le, (Real.tanh_lt_one _).le⟩
  rw [integral_pos_iff_support_of_nonneg (fun x => sq_nonneg _) hint]
  have h0 : gaussianReal 0 1 {0} = 0 :=
    gaussianReal_absolutelyContinuous 0 one_ne_zero (by simp)
  have hsub : (Set.univ : Set ℝ) ⊆ {0} ∪ Function.support (fun x => Real.tanh (c * x) ^ 2) := fun x _ => by
    by_cases hx : x = 0
    · exact Or.inl hx
    · refine Or.inr fun h => hx ?_
      exact (mul_eq_zero.1 (tanh_eq_zero (pow_eq_zero_iff two_ne_zero |>.1 h))).resolve_left hc
  refine pos_iff_ne_zero.2 fun h => ?_
  have := (measure_mono (μ := gaussianReal 0 1) hsub).trans (measure_union_le _ _)
  rw [h0, h] at this
  simp at this

/-- The tanh program on `twoMat`, no transposes: the limit of ms(g¹) is σ₁² E tanh(σ₀ ξ)². -/
theorem limit_tanh_two (σ : ℕ → ℝ) :
    ∫ ξ, zG twoMat (fun _ => false) σ tanhNl 2 (thetaStarG twoMat (fun _ => false) σ tanhNl 2 2) ξ 1 ^ 2 ∂stdPi 2
      = σ 1 ^ 2 * ∫ x, Real.tanh (σ 0 * x) ^ 2 ∂gaussianReal 0 1 := by
  have hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (tanhNl k) L p := fun k =>
    polySmooth_pseudoLipschitz (polySmooth_tanhNl k)
  rw [limit_two continuous_tanh hφ twoMat_ne (fun u => by simp [tanhNl]) (fun u => by simp [tanhNl, rd])]
  rcases abs_choice (σ 0) with h | h <;> rw [h]
  simp_rw [neg_mul, Real.tanh_neg, neg_sq]

/-- The limit is nonzero (positive) for σ₀σ₁ ≠ 0. -/
theorem limit_tanh_two_pos {σ : ℕ → ℝ} (h0 : σ 0 ≠ 0) (h1 : σ 1 ≠ 0) :
    0 < σ 1 ^ 2 * ∫ x, Real.tanh (σ 0 * x) ^ 2 ∂gaussianReal 0 1 :=
  mul_pos (by positivity) (integral_tanh_sq_pos h0)

/-- Non-vacuity at a nonzero limit: for the tanh program on two distinct matrices under iid uniform entries,
    ms(g¹) tends in probability to σ₁² E tanh(σ₀ ξ)², positive for σ₀σ₁ ≠ 0. -/
theorem ms_tanh_two_uniform (σ : ℕ → ℝ) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun n => iidLaw (uniformLaw (√3)) 2 n
      {Ws | ε ≤ |(∑ i, gvarsT twoMat (fun _ => false) σ tanhNl n 2 Ws i 1 ^ 2) / n
        - σ 1 ^ 2 * ∫ x, Real.tanh (σ 0 * x) ^ 2 ∂gaussianReal 0 1|}) atTop (𝓝 0) := by
  obtain ⟨L, hL⟩ : ∃ L : ℝ, PseudoLipschitz (fun u : Fin 2 → ℝ => u 1 ^ 2) L 1 :=
    ⟨_, (pseudoLipschitz_coord (1 : Fin 2)).sq⟩
  have h := netsor_tanh_uniform twoMat (fun _ => false) σ 2 (fun u => u 1 ^ 2) L 1 hL ε hε
  rw [limit_tanh_two] at h
  exact h

end TensorEngine.Programs.Univ
