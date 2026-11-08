/- The executed readout `Training.out` in the first-chaos decomposition (`FirstChaos.lean`).

   At fixed hidden features (U, ξ), the readout f(v) = `out φ m U v ξ` = m Σ_i v_i φ(h_i) of the reader
   v ~ N(0, I_n) (the readout column of the engine's iid init array, independent of U) is exactly affine in v:
   b = 0, a = m φ(h), R = 0 (`readout_firstChaos`), so Var_v f = m² Σ_i φ(h_i)² (`readout_variance`); the
   unconditional second moment over the init law is in `Moment.lean`. Witnesses: the readout at n = 2
   (`readout_witness`), and f = ξ_1², whose residual ξ_1² − 1 has E R² = 2, so the L² criterion separates it from
   every affine functional (`sq_coord_firstChaos`). -/
import TensorEngine.Proofs.ReadoutL2.FirstChaos
import TensorEngine.Proofs.Programs.Training.Step
import TensorEngine.Proofs.Programs.Stein

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.ReadoutL2

open Programs Programs.Training

/-- The executed readout is the affine functional of its reader with coefficients m φ(h). -/
lemma out_eq_aff {n d : ℕ} (φ : ℝ → ℝ) (m : ℝ) (U : Fin n → Fin d → ℝ) (ξ : Fin d → ℝ) :
    (fun v => out φ m U v ξ) = aff 0 (fun i => m * φ (hid U ξ i)) := by
  funext v
  rw [out_eq, aff, zero_add, Finset.sum_mul]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- **The executed readout lies in the first chaos of its reader:** b = 0, a = m φ(h), R = 0. -/
theorem readout_firstChaos {n d : ℕ} (φ : ℝ → ℝ) (m : ℝ) (U : Fin n → Fin d → ℝ) (ξ : Fin d → ℝ) :
    chaosB (fun v => out φ m U v ξ) = 0 ∧ chaosA (fun v => out φ m U v ξ) = (fun i => m * φ (hid U ξ i)) ∧
      ∀ v, chaosR (fun v => out φ m U v ξ) v = 0 := by
  rw [out_eq_aff]
  refine ⟨chaosB_aff _ _, funext (chaosA_aff _ _), fun v => ?_⟩
  rw [chaosR, chaosB_aff, show chaosA (aff 0 fun i => m * φ (hid U ξ i)) = _ from funext (chaosA_aff _ _),
    sub_self]

/-- **Readout variance at init:** Var_v out = m² Σ_i φ(h_i)² (all of it in the first chaos). -/
theorem readout_variance {n d : ℕ} (φ : ℝ → ℝ) (m : ℝ) (U : Fin n → Fin d → ℝ) (ξ : Fin d → ℝ) :
    Var[fun v => out φ m U v ξ; stdPi n] = m ^ 2 * ∑ i, φ (hid U ξ i) ^ 2 := by
  have hf : MemLp (fun v => out φ m U v ξ) 2 (stdPi n) := by
    rw [out_eq_aff]
    exact memLp_aff _ _
  obtain ⟨-, hA, hR⟩ := readout_firstChaos φ m U ξ
  rw [variance_firstChaos hf, hA]
  simp only [hR, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, integral_zero, add_zero, mul_pow,
    Finset.mul_sum]

/-! ### Witnesses -/

/-- Readout witness: n = 2, d = 1, φ = id, U = (1, 2)ᵀ, ξ = 1, m = 1/2: a = (1/2, 1) ≠ 0, Var = 5/4. -/
theorem readout_witness :
    chaosA (fun v => out id (1 / 2) (![![1], ![2]] : Fin 2 → Fin 1 → ℝ) v ![1]) = ![1 / 2, 1] ∧
      Var[fun v => out id (1 / 2) (![![1], ![2]] : Fin 2 → Fin 1 → ℝ) v ![1]; stdPi 2] = 5 / 4 := by
  refine ⟨?_, ?_⟩
  · rw [(readout_firstChaos _ _ _ _).2.1]
    funext i
    fin_cases i <;> simp [hid_apply]
  · rw [readout_variance]
    simp [hid_apply, Fin.sum_univ_two]
    norm_num

lemma abs_pow_le_one_add (x : ℝ) {j q : ℕ} (hj : j ≤ q) : |x| ^ j ≤ (1 + |x|) ^ q :=
  (pow_le_pow_left₀ (abs_nonneg x) (by linarith) j).trans
    (pow_le_pow_right₀ (by linarith [abs_nonneg x]) hj)

/-- c x^j with |c| ≤ 3, j ≤ 3 is bounded by 3 (1 + |x|)³ (the growth class of `stein_gaussianReal` below). -/
lemma mono_bound (c x : ℝ) (hc : |c| ≤ 3) {j : ℕ} (hj : j ≤ 3) : |c * x ^ j| ≤ 3 * (1 + |x|) ^ 3 := by
  rw [abs_mul, abs_pow]
  exact mul_le_mul hc (abs_pow_le_one_add x hj) (by positivity) (by norm_num)

lemma integrable_gauss_poly {g : ℝ → ℝ} (hg : Continuous g) {C : ℝ} {q : ℕ} (hb : ∀ x, |g x| ≤ C * (1 + |x|) ^ q) :
    Integrable g (gaussianReal 0 1) :=
  Integrable.mono' ((Limits.integrable_one_add_abs_pow q 1).const_mul C) hg.aestronglyMeasurable
    (Filter.Eventually.of_forall fun x => by rw [Real.norm_eq_abs]; exact hb x)

lemma gauss_m2 : ∫ x, x * x ∂(gaussianReal 0 1) = 1 := by
  have h := stein_gaussianReal 1 (f := fun x => x) (f' := fun _ => 1) (fun x => hasDerivAt_id' x) (C := 3) (q := 3)
    (fun x => by simpa using mono_bound 1 x (by norm_num) (j := 1) (by norm_num))
    (fun x => by simpa using mono_bound 1 x (by norm_num) (j := 0) (by norm_num))
  simpa using h

lemma gauss_m3 : ∫ x, x * x ^ 2 ∂(gaussianReal 0 1) = 0 := by
  have h := stein_gaussianReal 1 (f := fun x => x ^ 2) (f' := fun x => 2 * x)
    (fun x => by simpa using hasDerivAt_pow 2 x) (C := 3) (q := 3)
    (fun x => by simpa using mono_bound 1 x (by norm_num) (j := 2) (by norm_num))
    (fun x => by simpa using mono_bound 2 x (by norm_num) (j := 1) (by norm_num))
  rw [h, integral_const_mul, integral_id_gaussianReal]
  simp

lemma gauss_m4 : ∫ x, x * x ^ 3 ∂(gaussianReal 0 1) = 3 := by
  have h := stein_gaussianReal 1 (f := fun x => x ^ 3) (f' := fun x => 3 * x ^ 2)
    (fun x => by simpa using hasDerivAt_pow 3 x) (C := 3) (q := 3)
    (fun x => by simpa using mono_bound 1 x (by norm_num) (j := 3) le_rfl)
    (fun x => by simpa using mono_bound 3 x (by norm_num) (j := 2) (by norm_num))
  rw [h, integral_const_mul, show (fun x : ℝ => x ^ 2) = fun x => x * x from funext fun x => sq x, gauss_m2]
  simp

/-- f = ξ_1² on N(0, 1). -/
def sqCoord (ξ : Fin 1 → ℝ) : ℝ := ξ 0 ^ 2

lemma memLp_sqCoord : MemLp sqCoord 2 (stdPi 1) := by
  have hc : Continuous sqCoord := by unfold sqCoord; fun_prop
  refine (memLp_two_iff_integrable_sq hc.aestronglyMeasurable).2 ?_
  refine integrable_stdPi_of_growth (by fun_prop) (C := 1) (r := 4) fun ξ => ?_
  have h0 : |ξ 0| ≤ ‖ξ‖ := by simpa [Real.norm_eq_abs] using norm_le_pi_norm ξ 0
  rw [sqCoord, ← pow_mul, one_mul, abs_pow]
  exact pow_le_pow_left₀ (abs_nonneg _) (by linarith) 4

/-- **Criterion witness:** for f = ξ_1², b = 1, a = 0, R = ξ_1² − 1 with E R² = 2 > 0, so no affine functional of
    ξ is within L² distance 1 of f (the criterion is not vacuous). -/
theorem sq_coord_firstChaos :
    chaosB sqCoord = 1 ∧ chaosA sqCoord = 0 ∧ (∀ ξ, chaosR sqCoord ξ = ξ 0 ^ 2 - 1) ∧
      ∫ ξ, chaosR sqCoord ξ ^ 2 ∂(stdPi 1) = 2 ∧
      ¬ ∃ c e, ∫ ξ, (sqCoord ξ - aff c e ξ) ^ 2 ∂(stdPi 1) ≤ 1 ^ 2 := by
  have hB : chaosB sqCoord = 1 := by
    show ∫ ξ, (fun x : ℝ => x ^ 2) (ξ 0) ∂(stdPi 1) = 1
    rw [integral_stdPi_coord 0 (f := fun x => x ^ 2) (by fun_prop),
      show (fun x : ℝ => x ^ 2) = fun x => x * x from funext fun x => sq x, gauss_m2]
  have hA : chaosA sqCoord = 0 := by
    funext j
    rw [Subsingleton.elim j 0]
    show ∫ ξ, (fun x : ℝ => x * x ^ 2) (ξ 0) ∂(stdPi 1) = 0
    rw [integral_stdPi_coord 0 (f := fun x => x * x ^ 2) (by fun_prop), gauss_m3]
  have hR : ∀ ξ, chaosR sqCoord ξ = ξ 0 ^ 2 - 1 := fun ξ => by
    simp [chaosR, aff, hB, hA, sqCoord]
  have hR2 : ∫ ξ, chaosR sqCoord ξ ^ 2 ∂(stdPi 1) = 2 := by
    simp only [hR]
    rw [integral_stdPi_coord 0 (f := fun x => (x ^ 2 - 1) ^ 2) (by fun_prop)]
    have hpt : (fun x : ℝ => (x ^ 2 - 1) ^ 2) = fun x => (x * x ^ 3 - 2 * (x * x)) + 1 := by
      funext x
      ring
    have i4 : Integrable (fun x : ℝ => x * x ^ 3) (gaussianReal 0 1) :=
      integrable_gauss_poly (by fun_prop) (C := 1) (q := 4) fun x => by
        rw [← pow_succ', one_mul, abs_pow]
        exact abs_pow_le_one_add x le_rfl
    have i2 : Integrable (fun x : ℝ => x * x) (gaussianReal 0 1) :=
      integrable_gauss_poly (by fun_prop) (C := 1) (q := 2) fun x => by
        rw [← sq, one_mul, abs_pow]
        exact abs_pow_le_one_add x le_rfl
    have i42 : Integrable (fun x : ℝ => x * x ^ 3 - 2 * (x * x)) (gaussianReal 0 1) := i4.sub (i2.const_mul 2)
    rw [hpt, integral_add i42 (integrable_const 1), integral_sub i4 (i2.const_mul 2),
      integral_const_mul, gauss_m4, gauss_m2]
    simp
    norm_num
  refine ⟨hB, hA, hR, hR2, fun h => ?_⟩
  have := (firstChaos_criterion memLp_sqCoord 1).1 h
  rw [hR2] at this
  norm_num at this

end TensorEngine.ReadoutL2
