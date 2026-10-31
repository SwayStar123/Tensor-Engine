/- Non-vacuity of the Lipschitz and layered universality theorems (task 41), whose test class and nonlinearities
   include relu (not PolySmooth): g⁰ = σ₀ W₀ 1/√n, g¹ = σ₁ W₁ relu(g⁰)/√n on two distinct matrices. The limit of ms(g¹)
   is σ₁² σ₀² / 2 (`limit_relu_two`), positive for σ₀σ₁ ≠ 0, and ms(g¹) converges to it under iid uniform entries both by
   `netsor_general_master_univ_lip_deg` (`ms_relu_two_uniform_lip`) and by `netsor_layered_univ`
   (`ms_relu_two_uniform_layered`; the program is layered), and under Haar-orthogonal matrices by
   `netsor_layered_haar` (`ms_relu_two_haar`). -/
import TensorEngine.Proofs.Programs.Univ.Haar.Master
import TensorEngine.Proofs.Programs.Univ.Layered.Master
import TensorEngine.Proofs.Programs.Univ.LipschitzDeg
import TensorEngine.Proofs.Programs.Univ.TwoMatrix
import TensorEngine.Proofs.Programs.Univ.Witnesses

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.Univ

open Limits (PseudoLipschitz)

/-- The constant 1 for the first instruction, then relu of the previous pre-activation. -/
def reluNl (k : ℕ) (u : Fin k → ℝ) : ℝ := if k = 0 then 1 else max (rd u (k - 1)) 0

lemma reluNl_zero (u : Fin 0 → ℝ) : reluNl 0 u = 1 := by simp [reluNl]

lemma reluNl_one (u : Fin 1 → ℝ) : reluNl 1 u = max (u 0) 0 := by simp [reluNl, rd]

lemma lipschitz_reluNl (k : ℕ) : ∀ u v : Fin k → ℝ, |reluNl k u - reluNl k v| ≤ 1 * ‖u - v‖ := fun u v => by
  by_cases hk : k = 0
  · simp [reluNl, hk]
  · have h : k - 1 < k := by omega
    simp only [reluNl, rd, hk, h, ite_false, dite_true, one_mul]
    exact (abs_max_sub_max_le_abs _ _ _).trans (by simpa using norm_le_pi_norm (u - v) ⟨k - 1, h⟩)

lemma pseudoLipschitz_reluNl (k : ℕ) : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (reluNl k) L p :=
  ⟨1, 0, fun u v => by simpa using lipschitz_reluNl k u v⟩

/-! ### The limit -/

lemma integral_gaussian_sq : ∫ x, x ^ 2 ∂gaussianReal 0 1 = 1 := by
  rw [← integral_stdPi_one (F := fun x => x ^ 2) (by fun_prop)]
  simpa [sq] using integral_coord_mul 1 0 0

/-- E relu(ξ)² = 1/2: the positive and negative parts of ξ² have equal mean by the symmetry of the Gaussian. -/
lemma integral_relu_sq : ∫ x, max x 0 ^ 2 ∂gaussianReal 0 1 = 1 / 2 := by
  have hsq : Integrable (fun x : ℝ => x ^ 2) (gaussianReal 0 1) :=
    (memLp_id_gaussianReal (μ := 0) (v := 1) 2).integrable_sq
  have hle : ∀ x : ℝ, max x 0 ^ 2 ≤ x ^ 2 := fun x => by
    rcases le_total x 0 with h | h
    · simp [h]
      positivity
    · simp [h]
  have hint : ∀ s : ℝ, (s = 1 ∨ s = -1) → Integrable (fun x : ℝ => max (s * x) 0 ^ 2) (gaussianReal 0 1) := by
    intro s hs
    refine hsq.mono' (by fun_prop) (Filter.Eventually.of_forall fun x => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    refine (hle _).trans ?_
    rcases hs with rfl | rfl <;> simp
  have hneg : ∫ x, max (-x) 0 ^ 2 ∂gaussianReal 0 1 = ∫ x, max x 0 ^ 2 ∂gaussianReal 0 1 := by
    have := integral_map (μ := gaussianReal 0 1) (φ := fun x : ℝ => -x) (f := fun x => max x 0 ^ 2)
      (by fun_prop) (by fun_prop)
    rw [gaussianReal_map_neg, neg_zero] at this
    exact this.symm
  have hsum : ∀ x : ℝ, max x 0 ^ 2 + max (-x) 0 ^ 2 = x ^ 2 := fun x => by
    rcases le_total x 0 with h | h
    · simp [h]
    · simp [h]
  have h1 := hint 1 (Or.inl rfl)
  have h2 := hint (-1) (Or.inr rfl)
  simp only [one_mul, neg_one_mul] at h1 h2
  have := integral_add h1 h2
  simp_rw [hsum] at this
  rw [integral_gaussian_sq, hneg] at this
  linarith

lemma integral_relu_scaled_sq (c : ℝ) :
    ∫ x, max (|c| * x) 0 ^ 2 ∂gaussianReal 0 1 = c ^ 2 / 2 := by
  have : ∀ x : ℝ, max (|c| * x) 0 ^ 2 = c ^ 2 * max x 0 ^ 2 := fun x => by
    rw [← mul_zero |c|, ← mul_max_of_nonneg _ _ (abs_nonneg c), mul_zero, mul_pow, sq_abs]
  simp_rw [this]
  rw [integral_const_mul, integral_relu_sq]
  ring

/-- The relu program on `twoMat`, no transposes: the limit of ms(g¹) is σ₁² σ₀² / 2. -/
theorem limit_relu_two (σ : ℕ → ℝ) :
    ∫ ξ, zG twoMat (fun _ => false) σ reluNl 2 (thetaStarG twoMat (fun _ => false) σ reluNl 2 2) ξ 1 ^ 2 ∂stdPi 2
      = σ 1 ^ 2 * σ 0 ^ 2 / 2 := by
  rw [limit_two (f := fun x => max x 0) (continuous_id.max continuous_const) pseudoLipschitz_reluNl twoMat_ne
    reluNl_zero reluNl_one, integral_relu_scaled_sq]
  ring

theorem limit_relu_two_pos {σ : ℕ → ℝ} (h0 : σ 0 ≠ 0) (h1 : σ 1 ≠ 0) : 0 < σ 1 ^ 2 * σ 0 ^ 2 / 2 := by
  positivity

/-- **Lipschitz witness.** Under iid uniform entries ms(g¹) → σ₁² σ₀² / 2 (`netsor_general_master_univ_lip_deg`). -/
theorem ms_relu_two_uniform_lip (σ : ℕ → ℝ) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun n => iidLaw (uniformLaw (√3)) 2 n
      {Ws | ε ≤ |(∑ i, gvarsT twoMat (fun _ => false) σ reluNl n 2 Ws i 1 ^ 2) / n - σ 1 ^ 2 * σ 0 ^ 2 / 2|})
      atTop (𝓝 0) := by
  obtain ⟨L, hL⟩ : ∃ L : ℝ, PseudoLipschitz (fun u : Fin 2 → ℝ => u 1 ^ 2) L 1 :=
    ⟨_, (pseudoLipschitz_coord (1 : Fin 2)).sq⟩
  have h := netsor_general_master_univ_lip_deg std_subG_uniform.1 std_subG_uniform.2 twoMat (fun _ => false) σ
    reluNl (fun k => ⟨1, lipschitz_reluNl k⟩) 2 (fun u => u 1 ^ 2) L 1 hL ε hε
  rw [limit_relu_two] at h
  exact h

lemma layered_reluNl : Layered twoMat reluNl 2 := fun k hk u u' hu => by
  interval_cases k
  · simp [reluNl_zero]
  · have := hu ⟨0, one_pos⟩ (by simp [twoMat])
    rw [reluNl_one, reluNl_one]
    exact congrArg (max · 0) this

/-- **Layered witness.** The same limit by `netsor_layered_univ`, whose limit is `mv (limStage ..)`. -/
theorem ms_relu_two_uniform_layered (σ : ℕ → ℝ) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun n => iidLaw (uniformLaw (√3)) 2 n
      {Ws | ε ≤ |(∑ i, gvarsR twoMat σ reluNl n 2 Ws i 1 ^ 2) / n - σ 1 ^ 2 * σ 0 ^ 2 / 2|}) atTop (𝓝 0) := by
  obtain ⟨L, hL⟩ : ∃ L : ℝ, PseudoLipschitz (fun u : Fin 2 → ℝ => u 1 ^ 2) L 1 :=
    ⟨_, (pseudoLipschitz_coord (1 : Fin 2)).sq⟩
  have := std_subG_uniform.1.prob
  have h := netsor_layered_univ std_subG_uniform.1 std_subG_uniform.2.integrable_abs_pow twoMat σ reluNl 2
    layered_reluNl pseudoLipschitz_reluNl (fun u => u 1 ^ 2) L 1 hL ε hε
  rw [integral_sq_limStage_two (f := fun x => max x 0) (continuous_id.max continuous_const) twoMat_ne reluNl_zero
    reluNl_one, integral_relu_scaled_sq, ← mul_div_assoc] at h
  exact h

/-- **Haar witness.** Under independent Haar-orthogonal matrices (entries √n O) the same limit, by
    `netsor_layered_haar`. -/
theorem ms_relu_two_haar (σ : ℕ → ℝ) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun n => Haar.haarMats 2 n
      {Ws | ε ≤ |(∑ i, gvarsR twoMat σ reluNl n 2 Ws i 1 ^ 2) / n - σ 1 ^ 2 * σ 0 ^ 2 / 2|}) atTop (𝓝 0) := by
  obtain ⟨L, hL⟩ : ∃ L : ℝ, PseudoLipschitz (fun u : Fin 2 → ℝ => u 1 ^ 2) L 1 :=
    ⟨_, (pseudoLipschitz_coord (1 : Fin 2)).sq⟩
  have h := Haar.netsor_layered_haar twoMat σ reluNl 2 layered_reluNl pseudoLipschitz_reluNl (fun u => u 1 ^ 2) L 1
    hL ε hε
  rw [integral_sq_limStage_two (f := fun x => max x 0) (continuous_id.max continuous_const) twoMat_ne reluNl_zero
    reluNl_one, integral_relu_scaled_sq, ← mul_div_assoc] at h
  exact h

end TensorEngine.Programs.Univ
