/- Fourth moments for the Adam step claims (`claims/adam_sde.py`): E(Σ X_i)⁴ for independent centred L⁴ summands
   (finset induction), whence the denominator's centred fourth moment E(Σ c (r + x)² − (1 + r²))⁴ under iid N(0, 1). -/
import TensorEngine.Proofs.AdamSde.Moments

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.AdamSde

/-! ### Fourth moment of a sum of independent centred variables -/

section Fourth

variable {Ω ι : Type*} {mΩ : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]

lemma integrable_pow_of_memLp {g : Ω → ℝ} (hg : MemLp g 4 μ) {k : ℕ} (hk : k ≤ 4) :
    Integrable (fun ω => g ω ^ k) μ := by
  have hk' : MemLp g k μ := hg.mono_exponent (by exact_mod_cast hk)
  refine Integrable.mono' hk'.integrable_norm_pow' (hg.aestronglyMeasurable.pow k)
    (Filter.Eventually.of_forall fun ω => ?_)
  rw [norm_pow]

/-- E(Σ_{i∈s} X_i)⁴ = Σ_{i∈s} (E X_i⁴ − 3 (E X_i²)²) + 3 (Σ_{i∈s} E X_i²)² for independent centred X_i in L⁴
    (with the second moment E(Σ X_i)² = Σ E X_i² along the way). -/
lemma integral_sum_pow_four [DecidableEq ι] (X : ι → Ω → ℝ) (hind : iIndepFun X μ) (hm : ∀ i, Measurable (X i))
    (h4 : ∀ i, MemLp (X i) 4 μ) (h0 : ∀ i, ∫ ω, X i ω ∂μ = 0) (s : Finset ι) :
    ∫ ω, (∑ i ∈ s, X i ω) ^ 2 ∂μ = ∑ i ∈ s, ∫ ω, X i ω ^ 2 ∂μ ∧
    ∫ ω, (∑ i ∈ s, X i ω) ^ 4 ∂μ = ∑ i ∈ s, (∫ ω, X i ω ^ 4 ∂μ - 3 * (∫ ω, X i ω ^ 2 ∂μ) ^ 2) +
      3 * (∑ i ∈ s, ∫ ω, X i ω ^ 2 ∂μ) ^ 2 := by
  induction s using Finset.induction_on with
  | empty => simp
  | insert i s hi ih =>
    set S : Ω → ℝ := fun ω => ∑ j ∈ s, X j ω
    set Y := X i
    have hSY : IndepFun S Y μ := by
      have h := hind.indepFun_finsetSum_of_notMem hm hi
      convert h using 1
      funext ω
      simp [S, Finset.sum_apply]
    have hS4 : MemLp S 4 μ := by
      have := memLp_finsetSum' s (fun j _ => h4 j)
      convert this using 1
      funext ω
      simp [S, Finset.sum_apply]
    have hSm : Measurable S := Finset.measurable_sum _ fun j _ => hm j
    have hpow : ∀ a b : ℕ, a ≤ 4 → b ≤ 4 → a + b ≤ 4 →
        Integrable (fun ω => S ω ^ a * Y ω ^ b) μ ∧
          ∫ ω, S ω ^ a * Y ω ^ b ∂μ = (∫ ω, S ω ^ a ∂μ) * ∫ ω, Y ω ^ b ∂μ := fun a b ha hb _ => by
      have hi' : IndepFun (fun ω => S ω ^ a) (fun ω => Y ω ^ b) μ :=
        hSY.comp (measurable_id.pow_const a) (measurable_id.pow_const b)
      exact ⟨hi'.integrable_mul (integrable_pow_of_memLp hS4 ha) (integrable_pow_of_memLp (h4 i) hb),
        hi'.integral_mul_eq_mul_integral (hSm.pow_const a).aestronglyMeasurable
          ((hm i).pow_const b).aestronglyMeasurable⟩
    have hS0 : ∫ ω, S ω ∂μ = 0 := by
      simp only [S]
      rw [integral_finsetSum _ fun j _ => (h4 j).integrable (by norm_num)]
      exact Finset.sum_eq_zero fun j _ => h0 j
    have hY0 : ∫ ω, Y ω ∂μ = 0 := h0 i
    have hsum : ∀ ω, ∑ j ∈ insert i s, X j ω = S ω + Y ω := fun ω => by
      rw [Finset.sum_insert hi, add_comm]
    simp_rw [hsum]
    obtain ⟨ih2, ih4⟩ := ih
    have ih2' : ∫ ω, S ω ^ 2 ∂μ = ∑ j ∈ s, ∫ ω, X j ω ^ 2 ∂μ := ih2
    have ih4' : ∫ ω, S ω ^ 4 ∂μ = ∑ j ∈ s, (∫ ω, X j ω ^ 4 ∂μ - 3 * (∫ ω, X j ω ^ 2 ∂μ) ^ 2) +
        3 * (∑ j ∈ s, ∫ ω, X j ω ^ 2 ∂μ) ^ 2 := ih4
    have e2 : ∀ ω, (S ω + Y ω) ^ 2 = S ω ^ 2 * Y ω ^ 0 + 2 * (S ω ^ 1 * Y ω ^ 1) + S ω ^ 0 * Y ω ^ 2 :=
      fun ω => by ring
    have e4 : ∀ ω, (S ω + Y ω) ^ 4 = S ω ^ 4 * Y ω ^ 0 + 4 * (S ω ^ 3 * Y ω ^ 1) +
        6 * (S ω ^ 2 * Y ω ^ 2) + 4 * (S ω ^ 1 * Y ω ^ 3) + S ω ^ 0 * Y ω ^ 4 := fun ω => by ring
    obtain ⟨i20, v20⟩ := hpow 2 0 (by norm_num) (by norm_num) (by norm_num)
    obtain ⟨i11, v11⟩ := hpow 1 1 (by norm_num) (by norm_num) (by norm_num)
    obtain ⟨i02, v02⟩ := hpow 0 2 (by norm_num) (by norm_num) (by norm_num)
    obtain ⟨i40, v40⟩ := hpow 4 0 (by norm_num) (by norm_num) (by norm_num)
    obtain ⟨i31, v31⟩ := hpow 3 1 (by norm_num) (by norm_num) (by norm_num)
    obtain ⟨i22, v22⟩ := hpow 2 2 (by norm_num) (by norm_num) (by norm_num)
    obtain ⟨i13, v13⟩ := hpow 1 3 (by norm_num) (by norm_num) (by norm_num)
    obtain ⟨i04, v04⟩ := hpow 0 4 (by norm_num) (by norm_num) (by norm_num)
    have j2 : Integrable (fun ω => S ω ^ 2 * Y ω ^ 0 + 2 * (S ω ^ 1 * Y ω ^ 1)) μ := i20.add (i11.const_mul 2)
    have j41 : Integrable (fun ω => S ω ^ 4 * Y ω ^ 0 + 4 * (S ω ^ 3 * Y ω ^ 1)) μ := i40.add (i31.const_mul 4)
    have j42 : Integrable (fun ω => S ω ^ 4 * Y ω ^ 0 + 4 * (S ω ^ 3 * Y ω ^ 1) + 6 * (S ω ^ 2 * Y ω ^ 2)) μ :=
      j41.add (i22.const_mul 6)
    have j43 : Integrable (fun ω => S ω ^ 4 * Y ω ^ 0 + 4 * (S ω ^ 3 * Y ω ^ 1) + 6 * (S ω ^ 2 * Y ω ^ 2) +
        4 * (S ω ^ 1 * Y ω ^ 3)) μ := j42.add (i13.const_mul 4)
    simp_rw [e2, e4]
    rw [integral_add j2 i02, integral_add i20 (i11.const_mul 2), integral_const_mul,
      integral_add j43 i04, integral_add j42 (i13.const_mul 4), integral_add j41 (i22.const_mul 6),
      integral_add i40 (i31.const_mul 4), integral_const_mul, integral_const_mul, integral_const_mul,
      v20, v11, v02, v40, v31, v22, v13, v04]
    simp only [pow_zero, pow_one, integral_const, probReal_univ, smul_eq_mul, one_mul, mul_one, hS0, hY0, ih2',
      ih4', Finset.sum_insert hi, Y]
    constructor <;> ring

end Fourth

/-! ### The denominator's fourth moment -/

/-- The centred noncentral χ²₁ increment w = (r + y)² − (1 + r²). -/
def wfun (r y : ℝ) : ℝ := (r + y) ^ 2 - (1 + r ^ 2)

lemma w2_poly (r y : ℝ) : wfun r y ^ 2 = ∑ i : Fin 9,
    (![1, -4 * r, 4 * r ^ 2 - 2, 4 * r, 1, 0, 0, 0, 0] : Fin 9 → ℝ) i * y ^ (i : ℕ) := by
  simp [Fin.sum_univ_succ, wfun]
  ring

lemma w4_poly (r y : ℝ) : wfun r y ^ 4 = ∑ i : Fin 9,
    (![1, -8 * r, 24 * r ^ 2 - 4, -32 * r ^ 3 + 24 * r, 16 * r ^ 4 - 48 * r ^ 2 + 6, 32 * r ^ 3 - 24 * r,
      24 * r ^ 2 - 4, 8 * r, 1] : Fin 9 → ℝ) i * y ^ (i : ℕ) := by
  simp [Fin.sum_univ_succ, wfun]
  ring

lemma w1_poly (r y : ℝ) : wfun r y = ∑ i : Fin 9,
    (![-1, 2 * r, 1, 0, 0, 0, 0, 0, 0] : Fin 9 → ℝ) i * y ^ (i : ℕ) := by
  simp [Fin.sum_univ_succ, wfun]
  ring

lemma memLp_w (r : ℝ) : MemLp (wfun r) 4 N1 := by
  have hm : Measurable (wfun r) := by unfold wfun; fun_prop
  refine (integrable_norm_rpow_iff hm.aestronglyMeasurable (by norm_num) (by norm_num)).1 ?_
  have h : (fun y => ‖wfun r y‖ ^ (4 : ENNReal).toReal) = fun y => wfun r y ^ 4 := by
    funext y
    rw [show (4 : ENNReal).toReal = ((4 : ℕ) : ℝ) by norm_num, Real.rpow_natCast, Real.norm_eq_abs,
      show (4 : ℕ) = 2 * 2 from rfl, pow_mul, sq_abs, ← pow_mul]
  rw [h]
  simp_rw [w4_poly]
  exact integrable_poly8 _

lemma w_moments (r : ℝ) : ∫ y, wfun r y ∂N1 = 0 ∧ ∫ y, wfun r y ^ 2 ∂N1 = 2 + 4 * r ^ 2 ∧
    ∫ y, wfun r y ^ 4 ∂N1 = 60 + 240 * r ^ 2 + 48 * r ^ 4 := by
  refine ⟨?_, ?_, ?_⟩
  · simp_rw [w1_poly]
    rw [integral_poly8]
    simp
  · simp_rw [w2_poly]
    rw [integral_poly8]
    simp
    ring
  · simp_rw [w4_poly]
    rw [integral_poly8]
    simp
    ring

/-- For Σ c = 1, V − (1 + r²) = Σ_k c_k w(x_k). -/
lemma sum_c_wfun {n : ℕ} (c : Fin n → ℝ) (hc : ∑ k, c k = 1) (r : ℝ) (x : Fin n → ℝ) :
    ∑ k, c k * (r + x k) ^ 2 - (1 + r ^ 2) = ∑ k, c k * wfun r (x k) := by
  simp only [wfun, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hc, one_mul]

/-- E(Σ c (r + x)² − (1 + r²))⁴ = 48 (1 + 4r²) Σ c⁴ + 12 (1 + 2r²)² (Σ c²)² when Σ c = 1. -/
lemma integral_V_four {n : ℕ} (c : Fin n → ℝ) (hc : ∑ k, c k = 1) (r : ℝ) :
    ∫ x, (∑ k, c k * (r + x k) ^ 2 - (1 + r ^ 2)) ^ 4 ∂γ n =
      48 * (1 + 4 * r ^ 2) * ∑ k, c k ^ 4 + 12 * (1 + 2 * r ^ 2) ^ 2 * (∑ k, c k ^ 2) ^ 2 := by
  have hwm : Measurable (wfun r) := by unfold wfun; fun_prop
  set X : Fin n → (Fin n → ℝ) → ℝ := fun k x => c k * wfun r (x k)
  have hind : iIndepFun X (γ n) := indep_coords.comp (fun k y => c k * wfun r y) (fun k => hwm.const_mul _)
  have hm : ∀ k, Measurable (X k) := fun k => (hwm.comp (measurable_pi_apply k)).const_mul _
  have h4 : ∀ k, MemLp (X k) 4 (γ n) := fun k =>
    ((memLp_w r).comp_measurePreserving (measurePreserving_eval (fun _ : Fin n => N1) k)).const_mul (c k)
  obtain ⟨w0, w2, w4⟩ := w_moments r
  have hp : ∀ (p : ℕ) k, ∫ x, X k x ^ p ∂γ n = c k ^ p * ∫ y, wfun r y ^ p ∂N1 := fun p k => by
    simp only [X, mul_pow]
    rw [integral_const_mul, integral_coord k (hwm.pow_const p)]
  have h0 : ∀ k, ∫ x, X k x ∂γ n = 0 := fun k => by simpa [w0] using hp 1 k
  have h := (integral_sum_pow_four X hind hm h4 h0 univ).2
  have e2 : ∀ k, ∫ x, X k x ^ 2 ∂γ n = c k ^ 2 * (2 + 4 * r ^ 2) := fun k => by rw [hp 2 k, w2]
  have e4 : ∀ k, ∫ x, X k x ^ 4 ∂γ n = c k ^ 4 * (60 + 240 * r ^ 2 + 48 * r ^ 4) := fun k => by rw [hp 4 k, w4]
  simp_rw [e2, e4] at h
  simp_rw [sum_c_wfun c hc r]
  refine h.trans ?_
  rw [← Finset.sum_mul, Finset.sum_congr rfl fun k _ => show c k ^ 4 * (60 + 240 * r ^ 2 + 48 * r ^ 4) -
      3 * (c k ^ 2 * (2 + 4 * r ^ 2)) ^ 2 = 48 * (1 + 4 * r ^ 2) * c k ^ 4 by ring, ← Finset.mul_sum]
  ring

lemma integrable_V_four {n : ℕ} (c : Fin n → ℝ) (r : ℝ) :
    Integrable (fun x : Fin n → ℝ => (∑ k, c k * wfun r (x k)) ^ 4) (γ n) := by
  have hwm : Measurable (wfun r) := by unfold wfun; fun_prop
  have h4 : MemLp (fun x : Fin n → ℝ => ∑ k, c k * wfun r (x k)) 4 (γ n) := by
    have := memLp_finsetSum' univ fun k _ =>
      ((memLp_w r).comp_measurePreserving (measurePreserving_eval (fun _ : Fin n => N1) k)).const_mul (c k)
    convert this using 1
    funext x
    simp [Finset.sum_apply, Function.comp]
  exact integrable_pow_of_memLp h4 le_rfl

end TensorEngine.AdamSde
