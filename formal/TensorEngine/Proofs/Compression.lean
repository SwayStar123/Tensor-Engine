/- Proofs of the generated claim statements of area Compression (`TensorEngine/Generated/Compression.lean`, generated
   from `tensor_engine/claims/compression.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds`) per claim.

   The softmax facts are proved once for a softmax whose denominator carries an extra nonnegative constant c (the sink
   slot's exp(b); c = 0 is the plain block softmax): positivity and the range bounds, and the derivative of a
   softmax-weighted sum in one logit (`wsum_hasDerivAt`). The convex combination's second moment is
   `weighted_mean_plus_noise_uncorr` (Proofs/Sums.lean) with a constant mean. -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import TensorEngine.Generated.Compression
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.SumsBasic

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine

namespace CompressionProofs

lemma sum_exp_nonneg {n : ℕ} (z : Fin n → ℝ) : 0 ≤ ∑ i, Real.exp (z i) :=
  Finset.sum_nonneg fun i _ => (Real.exp_pos _).le

lemma sum_exp_pos {n : ℕ} (z : Fin n → ℝ) (k : Fin n) : 0 < ∑ i, Real.exp (z i) :=
  Finset.sum_pos (fun i _ => Real.exp_pos _) ⟨k, Finset.mem_univ _⟩

/-- The unnormalised weight of slot j when logit k moves by t. -/
lemma exp_shift_hasDerivAt {n : ℕ} (z : Fin n → ℝ) (k j : Fin n) :
    HasDerivAt (fun t => Real.exp (z j + if j = k then t else 0))
      (Real.exp (z j) * (if j = k then 1 else 0)) 0 := by
  by_cases hj : j = k
  · subst hj
    simp only [if_true, mul_one]
    have h := ((hasDerivAt_id (0 : ℝ)).const_add (z j)).exp
    simpa using h
  · simp only [hj, if_false, add_zero, mul_zero]
    exact hasDerivAt_const _ _

/-- The derivative in logit k of a softmax-weighted sum whose denominator carries an extra constant c >= 0
    (c = exp(b): the sink slot; c = 0: the plain softmax). -/
lemma wsum_hasDerivAt {n : ℕ} (z v : Fin n → ℝ) (c : ℝ) (hc : 0 ≤ c) (k : Fin n) :
    HasDerivAt (fun t => ∑ j, Real.exp (z j + if j = k then t else 0)
        / (∑ i, Real.exp (z i + if i = k then t else 0) + c) * v j)
      (Real.exp (z k) / (∑ i, Real.exp (z i) + c)
        * (v k - ∑ j, Real.exp (z j) / (∑ i, Real.exp (z i) + c) * v j)) 0 := by
  set S := ∑ i, Real.exp (z i) + c with hSdef
  have hS : 0 < S := by
    have := sum_exp_pos z k
    linarith
  have hN : HasDerivAt (fun t => ∑ j, Real.exp (z j + if j = k then t else 0) * v j)
      (∑ j, Real.exp (z j) * (if j = k then 1 else 0) * v j) 0 :=
    HasDerivAt.fun_sum fun j _ => (exp_shift_hasDerivAt z k j).mul_const (v j)
  have hD : HasDerivAt (fun t => ∑ i, Real.exp (z i + if i = k then t else 0) + c)
      (∑ i, Real.exp (z i) * (if i = k then 1 else 0)) 0 :=
    (HasDerivAt.fun_sum fun i _ => exp_shift_hasDerivAt z k i).add_const c
  have hD0 : (∑ i, Real.exp (z i + if i = k then (0 : ℝ) else 0) + c) = S := by
    simp [hSdef]
  have hN0 : (∑ j, Real.exp (z j + if j = k then (0 : ℝ) else 0) * v j) = ∑ j, Real.exp (z j) * v j := by
    simp
  have h := hN.div hD (by rw [hD0]; exact hS.ne')
  convert h using 1
  · funext t
    rw [Pi.div_apply, Finset.sum_div]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  · rw [hD0, hN0]
    simp only [mul_ite, mul_one, mul_zero, ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, if_true]
    have hsum : ∑ j, Real.exp (z j) / S * v j = (∑ j, Real.exp (z j) * v j) / S := by
      rw [Finset.sum_div]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [hsum]
    field_simp

lemma weight_pos {n : ℕ} (z : Fin n → ℝ) (k : Fin n) : 0 < Real.exp (z k) / (∑ i, Real.exp (z i)) :=
  div_pos (Real.exp_pos _) (sum_exp_pos z k)

lemma weights_sum_one {n : ℕ} (hn : 0 < n) (z : Fin n → ℝ) : ∑ k, Real.exp (z k) / (∑ i, Real.exp (z i)) = 1 := by
  rw [← Finset.sum_div, div_self (sum_exp_pos z ⟨0, hn⟩).ne']

/-- The softmax weight of slot k, for a denominator Σ exp z + c with 0 ≤ c ≤ (count) exp(z k + 2M) bounds. -/
lemma sum_le_of_range {n : ℕ} (z : Fin n → ℝ) (a : ℝ) (h : ∀ j, z j ≤ a) :
    ∑ j, Real.exp (z j) ≤ (n : ℝ) * Real.exp a := by
  calc ∑ j, Real.exp (z j) ≤ ∑ _j : Fin n, Real.exp a :=
        Finset.sum_le_sum fun j _ => Real.exp_le_exp.mpr (h j)
    _ = (n : ℝ) * Real.exp a := by simp

lemma le_sum_of_range {n : ℕ} (z : Fin n → ℝ) (a : ℝ) (h : ∀ j, a ≤ z j) :
    (n : ℝ) * Real.exp a ≤ ∑ j, Real.exp (z j) := by
  calc (n : ℝ) * Real.exp a = ∑ _j : Fin n, Real.exp a := by simp
    _ ≤ ∑ j, Real.exp (z j) := Finset.sum_le_sum fun j _ => Real.exp_le_exp.mpr (h j)

end CompressionProofs

open CompressionProofs

/-! ### block_softmax_weights -/

theorem block_softmax_weights_identity_holds : block_softmax_weights_identity := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro n z k
    refine ⟨weight_pos z k, ?_⟩
    rw [div_le_one (sum_exp_pos z k)]
    exact Finset.single_le_sum (f := fun i => Real.exp (z i)) (fun i _ => (Real.exp_pos _).le)
      (Finset.mem_univ k)
  · intro n z hn
    exact weights_sum_one hn z
  · intro n c k
    have hn : (0 : ℝ) < n := by exact_mod_cast k.pos
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  · intro n z M h k
    have hn : (0 : ℝ) < n := by exact_mod_cast k.pos
    have hS := sum_exp_pos z k
    have hup : ∑ j, Real.exp (z j) ≤ (n : ℝ) * Real.exp (z k + 2 * M) :=
      sum_le_of_range z _ fun j => by linarith [h j k]
    have hlo : (n : ℝ) * Real.exp (z k - 2 * M) ≤ ∑ j, Real.exp (z j) :=
      le_sum_of_range z _ fun j => by linarith [h k j]
    rw [Real.exp_add] at hup
    rw [Real.exp_sub] at hlo
    have e2 := Real.exp_pos (2 * M)
    have ek := Real.exp_pos (z k)
    constructor
    · rw [div_le_div_iff₀ hn hS, Real.exp_neg]
      calc (Real.exp (2 * M))⁻¹ * ∑ j, Real.exp (z j)
          ≤ (Real.exp (2 * M))⁻¹ * ((n : ℝ) * (Real.exp (z k) * Real.exp (2 * M))) :=
            mul_le_mul_of_nonneg_left hup (inv_nonneg.mpr e2.le)
        _ = Real.exp (z k) * n := by field_simp
    · rw [div_le_div_iff₀ hS hn]
      calc Real.exp (z k) * n = Real.exp (2 * M) * ((n : ℝ) * (Real.exp (z k) / Real.exp (2 * M))) := by
            field_simp
        _ ≤ Real.exp (2 * M) * ∑ j, Real.exp (z j) := mul_le_mul_of_nonneg_left hlo e2.le

theorem block_softmax_weights_scaling_holds : block_softmax_weights_scaling := by
  intro N t hN
  rw [neg_one_mul, Real.rpow_neg hN.le]

/-! ### block_softmax_derivative -/

theorem block_softmax_derivative_identity_holds : block_softmax_derivative_identity := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro n z v k
    have h := wsum_hasDerivAt z v 0 le_rfl k
    simp only [add_zero] at h
    exact h
  · intro n z v k
    have hterm : ∀ j, HasDerivAt
        (fun t => Real.exp (z j) / (∑ i, Real.exp (z i)) * (v j + if j = k then t else 0))
        (Real.exp (z j) / (∑ i, Real.exp (z i)) * (if j = k then 1 else 0)) 0 := by
      intro j
      by_cases hj : j = k
      · subst hj
        simp only [if_true, mul_one]
        have h := ((hasDerivAt_id (0 : ℝ)).const_add (v j)).const_mul (Real.exp (z j) / (∑ i, Real.exp (z i)))
        simpa using h
      · simp only [hj, if_false, add_zero, mul_zero]
        exact hasDerivAt_const _ _
    have h := HasDerivAt.fun_sum fun j (_ : j ∈ Finset.univ) => hterm j
    simp only [mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, if_true] at h
    exact h
  · intro n z v
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp
    set S := ∑ i, Real.exp (z i)
    set D := ∑ j, Real.exp (z j) / S * v j with hD
    have h1 : ∑ k, Real.exp (z k) / S = 1 := weights_sum_one hn z
    rw [Finset.sum_congr rfl fun k _ => mul_sub _ _ _, Finset.sum_sub_distrib, ← Finset.sum_mul, h1, one_mul,
      ← hD, sub_self]
  · intro n c v k
    have hn : (0 : ℝ) < n := by exact_mod_cast k.pos
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [← Finset.mul_sum]
    field_simp
  · intro n z v pmax hp
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp
    set S := ∑ i, Real.exp (z i)
    set D := ∑ j, Real.exp (z j) / S * v j with hD
    have hpos : ∀ k, 0 ≤ Real.exp (z k) / S := fun k => (weight_pos z k).le
    have hpm : 0 ≤ pmax := (hpos ⟨0, hn⟩).trans (hp ⟨0, hn⟩)
    have h1 : ∑ k, Real.exp (z k) / S = 1 := weights_sum_one hn z
    have hvar : ∑ k, Real.exp (z k) / S * (v k - D) ^ 2 = ∑ k, Real.exp (z k) / S * v k ^ 2 - D ^ 2 := by
      have hexp : ∀ k, Real.exp (z k) / S * (v k - D) ^ 2
          = Real.exp (z k) / S * v k ^ 2 - 2 * D * (Real.exp (z k) / S * v k) + D ^ 2 * (Real.exp (z k) / S) :=
        fun k => by ring
      simp only [hexp, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, h1, ← hD]
      ring
    calc ∑ k, (Real.exp (z k) / S * (v k - D)) ^ 2
        = ∑ k, Real.exp (z k) / S * (Real.exp (z k) / S * (v k - D) ^ 2) :=
          Finset.sum_congr rfl fun k _ => by ring
      _ ≤ ∑ k, pmax * (Real.exp (z k) / S * (v k - D) ^ 2) :=
          Finset.sum_le_sum fun k _ =>
            mul_le_mul_of_nonneg_right (hp k) (mul_nonneg (hpos k) (sq_nonneg _))
      _ = pmax * (∑ k, Real.exp (z k) / S * v k ^ 2 - D ^ 2) := by rw [← Finset.mul_sum, hvar]
      _ ≤ pmax * ∑ k, Real.exp (z k) / S * v k ^ 2 :=
          mul_le_mul_of_nonneg_left (by nlinarith [sq_nonneg D]) hpm
      _ ≤ pmax * ∑ k, pmax * v k ^ 2 :=
          mul_le_mul_of_nonneg_left
            (Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_right (hp k) (sq_nonneg _)) hpm
      _ = pmax ^ 2 * ∑ k, v k ^ 2 := by rw [← Finset.mul_sum]; ring
  · intro n z v pmin h0 hmin
    set S := ∑ i, Real.exp (z i)
    set D := ∑ j, Real.exp (z j) / S * v j
    -- the arithmetic mean minimises the squared deviation: Σ (v - D)² = Σ (v - mean)² + n (mean - D)²
    have hdev : ∑ k, (v k - (∑ j, v j) / n) ^ 2 ≤ ∑ k, (v k - D) ^ 2 := by
      rcases Nat.eq_zero_or_pos n with rfl | hn
      · simp
      have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
      have hsplit : ∀ k, (v k - D) ^ 2 = (v k - (∑ j, v j) / n) ^ 2
          + 2 * ((∑ j, v j) / n - D) * (v k - (∑ j, v j) / n) + ((∑ j, v j) / n - D) ^ 2 := fun k => by ring
      have hcentre : ∑ k, (v k - (∑ j, v j) / n) = 0 := by
        rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        field_simp
        ring
      rw [Finset.sum_congr rfl fun k _ => hsplit k, Finset.sum_add_distrib, Finset.sum_add_distrib,
        ← Finset.mul_sum, hcentre, mul_zero, add_zero]
      exact le_add_of_nonneg_right (Finset.sum_nonneg fun _ _ => sq_nonneg _)
    calc pmin ^ 2 * ∑ k, (v k - (∑ j, v j) / n) ^ 2
        ≤ pmin ^ 2 * ∑ k, (v k - D) ^ 2 := mul_le_mul_of_nonneg_left hdev (sq_nonneg _)
      _ = ∑ k, pmin ^ 2 * (v k - D) ^ 2 := Finset.mul_sum _ _ _
      _ ≤ ∑ k, (Real.exp (z k) / S * (v k - D)) ^ 2 := Finset.sum_le_sum fun k _ => by
          rw [mul_pow]
          exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ h0 (hmin k) 2) (sq_nonneg _)
  · intro n z v c pmin hc h0 hmin hsink
    set S := ∑ i, Real.exp (z i) + c with hSdef
    set D := ∑ j, Real.exp (z j) / S * v j with hDdef
    set m := (∑ j, v j) / ((n : ℝ) + 1) with hm
    have hS0 : 0 ≤ S := add_nonneg (sum_exp_nonneg z) hc
    rcases hS0.eq_or_lt with hS | hS
    · -- no slot carries weight: pmin ≤ c / 0 = 0
      have hp : pmin = 0 := le_antisymm (by simpa [← hS] using hsink) h0
      rw [hp, zero_mul, zero_pow two_ne_zero]
      exact mul_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) (Finset.sum_nonneg fun _ _ => sq_nonneg _)
    have hsum : ∑ k, Real.exp (z k) / S + c / S = 1 := by
      rw [← Finset.sum_div, ← add_div, div_self hS.ne']
    -- v^T J v, the sink slot's value 0: the weighted variance over all n + 1 slots
    set Q := ∑ k, v k * (Real.exp (z k) / S * (v k - D)) with hQdef
    have hQ : Q = ∑ k, Real.exp (z k) / S * (v k - D) ^ 2 + c / S * D ^ 2 := by
      have e1 : ∀ k, v k * (Real.exp (z k) / S * (v k - D))
          = Real.exp (z k) / S * v k ^ 2 - D * (Real.exp (z k) / S * v k) := fun k => by ring
      have e2 : ∀ k, Real.exp (z k) / S * (v k - D) ^ 2
          = Real.exp (z k) / S * v k ^ 2 - 2 * D * (Real.exp (z k) / S * v k) + D ^ 2 * (Real.exp (z k) / S) :=
        fun k => by ring
      rw [hQdef, Finset.sum_congr rfl fun k _ => e1 k, Finset.sum_congr rfl fun k _ => e2 k,
        Finset.sum_sub_distrib, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
        ← Finset.mul_sum, ← hDdef]
      linear_combination (-(D ^ 2)) * hsum
    -- (v, 0)'s squared deviation from D is at least that from its own mean m over the n + 1 slots
    have hT : ∑ k, (v k - m) ^ 2 + m ^ 2 ≤ ∑ k, (v k - D) ^ 2 + D ^ 2 := by
      have hn : (0 : ℝ) < (n : ℝ) + 1 := by positivity
      have hsv : ∑ j, v j = ((n : ℝ) + 1) * m := by rw [hm]; field_simp
      have hcentre : ∑ k, (v k - m) = m := by
        rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, hsv]
        ring
      have e : ∀ k, (v k - D) ^ 2 = (v k - m) ^ 2 + 2 * (m - D) * (v k - m) + (m - D) ^ 2 := fun k => by ring
      rw [Finset.sum_congr rfl fun k _ => e k, Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
        hcentre, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      nlinarith [sq_nonneg (m - D), mul_nonneg (Nat.cast_nonneg n : (0 : ℝ) ≤ n) (sq_nonneg (m - D))]
    have hlow : pmin * (∑ k, (v k - m) ^ 2 + m ^ 2) ≤ Q := by
      calc pmin * (∑ k, (v k - m) ^ 2 + m ^ 2)
          ≤ pmin * (∑ k, (v k - D) ^ 2 + D ^ 2) := mul_le_mul_of_nonneg_left hT h0
        _ = ∑ k, pmin * (v k - D) ^ 2 + pmin * D ^ 2 := by rw [mul_add, Finset.mul_sum]
        _ ≤ ∑ k, Real.exp (z k) / S * (v k - D) ^ 2 + c / S * D ^ 2 :=
            add_le_add (Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_right (hmin k) (sq_nonneg _))
              (mul_le_mul_of_nonneg_right hsink (sq_nonneg _))
        _ = Q := hQ.symm
    calc (pmin * (∑ k, (v k - m) ^ 2 + m ^ 2)) ^ 2
        ≤ Q ^ 2 := pow_le_pow_left₀
          (mul_nonneg h0 (add_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) (sq_nonneg _))) hlow 2
      _ ≤ (∑ k, v k ^ 2) * ∑ k, (Real.exp (z k) / S * (v k - D)) ^ 2 :=
          Finset.sum_mul_sq_le_sq_mul_sq _ _ _

theorem block_softmax_derivative_scaling_holds : block_softmax_derivative_scaling := by
  intro N γ t hN
  rw [one_mul, neg_one_mul, ← sub_eq_add_neg, Real.rpow_sub hN]

/-! ### convex_mean_plus_noise -/

theorem convex_mean_plus_noise_identity_holds : convex_mean_plus_noise_identity := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro Ω _ _ n w m s ξ hL2 horth hmean hvar
    have h := weighted_mean_plus_noise_uncorr w (fun _ => m) s ξ hL2 horth hmean hvar
    rw [← Finset.sum_mul, mul_pow] at h
    exact h
  · intro n w v lo hi hw hsum hv
    constructor
    · calc lo = ∑ j, w j * lo := by rw [← Finset.sum_mul, hsum, one_mul]
        _ ≤ ∑ j, w j * v j := Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hv j).1 (hw j)
    · calc ∑ j, w j * v j ≤ ∑ j, w j * hi :=
            Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hv j).2 (hw j)
        _ = hi := by rw [← Finset.sum_mul, hsum, one_mul]
  · intro n w hw hsum
    have hle : ∀ j, w j ≤ 1 := fun j => by
      rw [← hsum]
      exact Finset.single_le_sum (f := w) (fun i _ => hw i) (Finset.mem_univ j)
    constructor
    · calc ∑ j, w j ^ 2 ≤ ∑ j, w j :=
            Finset.sum_le_sum fun j _ => by nlinarith [hw j, hle j]
        _ = 1 := hsum
    · have h := sq_sum_le_card_mul_sum_sq (s := (Finset.univ : Finset (Fin n))) (f := w)
      rw [hsum, Finset.card_univ, Fintype.card_fin] at h
      simpa using h
  · intro n hn
    have hn' : (0 : ℝ) < n := by exact_mod_cast hn
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp

theorem convex_mean_plus_noise_scaling_holds : convex_mean_plus_noise_scaling := by
  intro N k μ σ hN
  rw [one_mul, one_mul, rpow_sq_eq hN (σ + _), rpow_sq_eq hN σ, ← Real.rpow_sub hN]
  congr 2
  ring

/-! ### sink_softmax_normalisation -/

theorem sink_softmax_normalisation_identity_holds : sink_softmax_normalisation_identity := by
  have hD : ∀ {n : ℕ} (s : Fin n → ℝ) (b : ℝ), 0 < ∑ j, Real.exp (s j) + Real.exp b := fun s b => by
    have := sum_exp_nonneg s
    have := Real.exp_pos b
    linarith
  have hnorm : ∀ {n : ℕ} (s : Fin n → ℝ) (b : ℝ),
      ∑ k, Real.exp (s k) / (∑ j, Real.exp (s j) + Real.exp b)
        = 1 - Real.exp b / (∑ j, Real.exp (s j) + Real.exp b) := fun s b => by
    rw [← Finset.sum_div]
    have := (hD s b).ne'
    field_simp
    ring
  refine ⟨fun n s b => hnorm s b, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro n s b
    refine ⟨div_pos (Real.exp_pos b) (hD s b), ?_⟩
    rw [div_le_one (hD s b)]
    linarith [sum_exp_nonneg s]
  · intro n s v b B hv
    have hp : ∀ k, 0 ≤ Real.exp (s k) / (∑ j, Real.exp (s j) + Real.exp b) :=
      fun k => (div_pos (Real.exp_pos _) (hD s b)).le
    calc |∑ k, Real.exp (s k) / (∑ j, Real.exp (s j) + Real.exp b) * v k|
        ≤ ∑ k, |Real.exp (s k) / (∑ j, Real.exp (s j) + Real.exp b) * v k| := Finset.abs_sum_le_sum_abs _ _
      _ = ∑ k, Real.exp (s k) / (∑ j, Real.exp (s j) + Real.exp b) * |v k| :=
          Finset.sum_congr rfl fun k _ => by rw [abs_mul, abs_of_nonneg (hp k)]
      _ ≤ ∑ k, Real.exp (s k) / (∑ j, Real.exp (s j) + Real.exp b) * B :=
          Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (hv k) (hp k)
      _ = (1 - Real.exp b / (∑ j, Real.exp (s j) + Real.exp b)) * B := by rw [← Finset.sum_mul, hnorm s b]
  · intro n s b k
    have hg : HasDerivAt (fun t => ∑ j, Real.exp (s j) + Real.exp (b + t)) (Real.exp b) 0 := by
      have h := (((hasDerivAt_id (0 : ℝ)).const_add b).exp).const_add (∑ j, Real.exp (s j))
      simpa using h
    have h := (hasDerivAt_const (0 : ℝ) (Real.exp (s k))).div hg (by simpa using (hD s b).ne')
    convert h using 1
    have := (hD s b).ne'
    simp only [add_zero]
    field_simp
    ring
  · intro n s v b k
    exact wsum_hasDerivAt s v (Real.exp b) (Real.exp_pos b).le k
  · intro n c k
    have hn : (0 : ℝ) < n := by exact_mod_cast k.pos
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have := Real.exp_pos c
    field_simp
  · intro n s b M h hb k
    have hn1 : (0 : ℝ) < (n : ℝ) + 1 := by positivity
    have hS := hD s b
    have hup : ∑ j, Real.exp (s j) + Real.exp b ≤ ((n : ℝ) + 1) * Real.exp (s k + 2 * M) := by
      have h1 := sum_le_of_range s (s k + 2 * M) fun j => by linarith [h j k]
      have h2 : Real.exp b ≤ Real.exp (s k + 2 * M) := Real.exp_le_exp.mpr (by linarith [(hb k).2])
      linarith
    have hlo : ((n : ℝ) + 1) * Real.exp (s k - 2 * M) ≤ ∑ j, Real.exp (s j) + Real.exp b := by
      have h1 := le_sum_of_range s (s k - 2 * M) fun j => by linarith [h k j]
      have h2 : Real.exp (s k - 2 * M) ≤ Real.exp b := Real.exp_le_exp.mpr (by linarith [(hb k).1])
      linarith
    rw [Real.exp_add] at hup
    rw [Real.exp_sub] at hlo
    have e2 := Real.exp_pos (2 * M)
    have ek := Real.exp_pos (s k)
    constructor
    · rw [div_le_div_iff₀ hn1 hS, Real.exp_neg]
      calc (Real.exp (2 * M))⁻¹ * (∑ j, Real.exp (s j) + Real.exp b)
          ≤ (Real.exp (2 * M))⁻¹ * (((n : ℝ) + 1) * (Real.exp (s k) * Real.exp (2 * M))) :=
            mul_le_mul_of_nonneg_left hup (inv_nonneg.mpr e2.le)
        _ = Real.exp (s k) * ((n : ℝ) + 1) := by field_simp
    · rw [div_le_div_iff₀ hS hn1]
      calc Real.exp (s k) * ((n : ℝ) + 1)
          = Real.exp (2 * M) * (((n : ℝ) + 1) * (Real.exp (s k) / Real.exp (2 * M))) := by field_simp
        _ ≤ Real.exp (2 * M) * (∑ j, Real.exp (s j) + Real.exp b) := mul_le_mul_of_nonneg_left hlo e2.le

theorem sink_softmax_normalisation_scaling_holds : sink_softmax_normalisation_scaling := by
  intro N t hN
  rw [neg_one_mul, Real.rpow_neg hN.le]

/-! ### keymask_restriction -/

theorem keymask_restriction_identity_holds : keymask_restriction_identity := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro n V s k hk
    rw [if_pos hk]
  · intro n V s k hk
    rw [if_neg hk]
  · intro n V s s' h k
    by_cases hk : k ∈ V
    · rw [if_pos hk, if_pos hk, h k hk]
    · rw [if_neg hk, if_neg hk]
  · intro n V s k hV
    have hR : 0 < ∑ j ∈ V, Real.exp (s j) := Finset.sum_pos (fun j _ => Real.exp_pos _) hV
    have hden : Filter.Tendsto (fun L : ℝ => ∑ j, Real.exp (if j ∈ V then s j else -L)) Filter.atTop
        (nhds (∑ j ∈ V, Real.exp (s j))) := by
      have h := tendsto_finsetSum (Finset.univ : Finset (Fin n))
        (f := fun j (L : ℝ) => Real.exp (if j ∈ V then s j else -L)) (x := Filter.atTop)
        (a := fun j => if j ∈ V then Real.exp (s j) else 0) fun j _ => by
          by_cases hj : j ∈ V
          · simp only [hj, if_true]
            exact tendsto_const_nhds
          · simp only [hj, if_false]
            exact Real.tendsto_exp_neg_atTop_nhds_zero
      rwa [Finset.sum_ite_mem, Finset.univ_inter] at h
    by_cases hk : k ∈ V
    · simp only [hk, if_true]
      exact tendsto_const_nhds.div hden hR.ne'
    · simp only [hk, if_false]
      have h := Real.tendsto_exp_neg_atTop_nhds_zero.div hden hR.ne'
      rw [zero_div] at h
      exact h
  · intro n V s hV
    have hR : 0 < ∑ j ∈ V, Real.exp (s j) := Finset.sum_pos (fun j _ => Real.exp_pos _) hV
    rw [Finset.sum_ite_mem, Finset.univ_inter, ← Finset.sum_div, div_self hR.ne']

theorem keymask_restriction_scaling_holds : keymask_restriction_scaling := by
  intro N ξ hN
  rw [one_mul]

/-! ### keymask_visible_counts -/

theorem keymask_visible_counts_identity_holds : keymask_visible_counts_identity := by
  refine ⟨?_, ?_⟩
  · intro t w
    have h : (Finset.range (t + 1)).filter (fun s => t < s + w) = Finset.Ico (t + 1 - w) (t + 1) := by
      ext s
      simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_Ico]
      omega
    rw [h, Nat.card_Ico]
    omega
  · intro T r t hr ht
    have hle : t / r ≤ T / r := Nat.div_le_div_right ht.le
    have h : (Finset.range (T / r)).filter (fun i => i < t / r) = Finset.range (t / r) := by
      ext i
      simp only [Finset.mem_filter, Finset.mem_range]
      omega
    rw [h, Finset.card_range]

theorem keymask_visible_counts_scaling_holds : keymask_visible_counts_scaling := by
  intro N a b hN
  rw [one_mul, neg_one_mul, ← sub_eq_add_neg, Real.rpow_sub hN]

/-! ### keymask_attending_counts -/

theorem keymask_attending_counts_identity_holds : keymask_attending_counts_identity := by
  refine ⟨fun T s w hs => ⟨?_, by omega, fun _ => by omega⟩, fun T r i hr hT => ⟨?_, fun _ => by
    generalize r * (i + 1) = m at *
    omega⟩⟩
  · have h : (Finset.range T).filter (fun t => s ≤ t ∧ t < s + w) = Finset.Ico s (min (s + w) T) := by
      ext t
      simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_Ico]
      omega
    rw [h, Nat.card_Ico]
    omega
  · have h : (Finset.range T).filter (fun t => i < t / r) = Finset.Ico (r * (i + 1)) T := by
      ext t
      simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_Ico]
      have : i < t / r ↔ r * (i + 1) ≤ t := by
        rw [← Nat.succ_le_iff, Nat.le_div_iff_mul_le hr, mul_comm]
      rw [this]
      omega
    rw [h, Nat.card_Ico]

theorem keymask_attending_counts_scaling_holds : keymask_attending_counts_scaling := by
  intro N a b hN
  rw [one_mul, one_mul]
  exact ((Real.monotone_rpow_of_base_ge_one hN).map_min).symm

end TensorEngine
