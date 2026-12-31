/- Proofs of the generated claim statements of area Compression (`TensorEngine/Generated/Compression.lean`, generated
   from `tensor_engine/claims/compression.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds`) per claim.

   The softmax facts are proved once for a softmax whose denominator carries an extra nonnegative constant c (the sink
   slot's exp(b); c = 0 is the plain block softmax): positivity and the range bounds, and the derivative of a
   softmax-weighted sum in one logit (`wsum_hasDerivAt`). The convex combination's second moment is
   `Gram.mean_noise_moment` with a constant mean. -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Probability.Independence.Integration
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import TensorEngine.Generated.Compression
import TensorEngine.OpsReal
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.Gram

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
  · intro M n z h k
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
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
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

theorem block_softmax_derivative_scaling_holds : block_softmax_derivative_scaling := by
  intro N γ t hN
  rw [one_mul, neg_one_mul, ← sub_eq_add_neg, Real.rpow_sub hN]

/-! ### convex_mean_plus_noise -/

theorem convex_mean_plus_noise_identity_holds : convex_mean_plus_noise_identity := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro Ω _ _ n w m s ξ hL2 ⟨horth, hmean⟩ hvar
    have h := (Gram.mean_noise_moment w (fun _ => m) ξ s hL2 horth hmean hvar).1
    rw [← Finset.sum_mul, mul_pow] at h
    exact ⟨h, fun _ => h⟩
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
    refine ⟨?_, ?_, fun b hspread => ?_⟩
    · calc ∑ j, w j ^ 2 ≤ ∑ j, w j :=
            Finset.sum_le_sum fun j _ => by nlinarith [hw j, hle j]
        _ = 1 := hsum
    · have h := sq_sum_le_card_mul_sum_sq (s := (Finset.univ : Finset (Fin n))) (f := w)
      rw [hsum, Finset.card_univ, Fintype.card_fin] at h
      simpa using h
    · calc ∑ j, w j ^ 2 ≤ ∑ j, w j * (b / n) :=
            Finset.sum_le_sum fun j _ => by rw [sq]; exact mul_le_mul_of_nonneg_left (hspread j) (hw j)
        _ = b / n := by rw [← Finset.sum_mul, hsum, one_mul]
  · intro n hn
    have hn' : (0 : ℝ) < n := by exact_mod_cast hn
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp

theorem convex_mean_plus_noise_scaling_holds : convex_mean_plus_noise_scaling := by
  intro N k μ σ hN
  rw [one_mul, one_mul, rpow_sq_eq hN (σ + _), rpow_sq_eq hN σ, ← Real.rpow_sub hN]
  congr 2
  ring

/-! ### pooled_base_lower -/

theorem pooled_base_lower_identity_holds : pooled_base_lower_identity := by
  intro n z k _
  have hn : (0 : ℝ) < n := by exact_mod_cast Nat.pos_of_ne_zero (by rintro rfl; exact k.elim0)
  set Z := ∑ i, Real.exp (z i) with hZ
  have hZpos : 0 < Z := Finset.sum_pos (fun i _ => Real.exp_pos _) ⟨k, Finset.mem_univ k⟩
  have hw : ∀ j ∈ (Finset.univ : Finset (Fin n)), 0 ≤ Real.exp (z j) / Z :=
    fun j _ => (div_pos (Real.exp_pos _) hZpos).le
  have hsum : ∑ j, Real.exp (z j) / Z = 1 := by
    rw [← Finset.sum_div]
    exact div_self hZpos.ne'
  have hjensen := convexOn_exp.map_sum_le hw hsum (fun j _ => Set.mem_univ (z k - z j))
  have hrhs : ∑ j, Real.exp (z j) / Z * Real.exp (z k - z j) = n * Real.exp (z k) / Z := by
    have : ∀ j, Real.exp (z j) / Z * Real.exp (z k - z j) = Real.exp (z k) / Z := fun j => by
      rw [Real.exp_sub]
      field_simp
    simp only [this, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    ring
  have hzk : Real.exp (z k) ≤ Z :=
    Finset.single_le_sum (f := fun i => Real.exp (z i)) (fun i _ => (Real.exp_pos _).le)
      (Finset.mem_univ k)
  have hle : Real.exp (∑ j, Real.exp (z j) / Z * (z k - z j)) ≤ n := by
    simp only [smul_eq_mul] at hjensen
    refine hjensen.trans ?_
    rw [hrhs, div_le_iff₀ hZpos]
    exact mul_le_mul_of_nonneg_left hzk hn.le
  have hlog := (Real.le_log_iff_exp_le hn).2 hle
  have hexp : ∑ j, Real.exp (z j) / Z * (z k - z j) = z k - ∑ j, Real.exp (z j) / Z * z j := by
    simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hsum, one_mul]
  linarith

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
  · intro M n s b h hb k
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

/-! ### keymask_hidden_diagonal -/

/-- E[(sum_c P_c)^2] for products P_c with E[P_c P_c'] = m on the diagonal and ρ² off it. -/
lemma sum_sq_integral {Ω : Type*} [MeasureSpace Ω] {d : ℕ} (P : Fin d → Ω → ℝ) (m ρ : ℝ)
    (hint : ∀ c c', Integrable (fun ω => P c ω * P c' ω))
    (hdiag : ∀ c, ∫ ω, P c ω * P c ω = m) (hoff : ∀ c c', c ≠ c' → ∫ ω, P c ω * P c' ω = ρ ^ 2) :
    ∫ ω, (∑ c, P c ω) ^ 2 = (d : ℝ) * m + (d : ℝ) * ((d : ℝ) - 1) * ρ ^ 2 := by
  have e : ∀ ω, (∑ c, P c ω) ^ 2 = ∑ c, ∑ c', P c ω * P c' ω := fun ω => by
    rw [sq, Finset.sum_mul_sum]
  simp_rw [e]
  rw [integral_finsetSum _ fun c _ => integrable_finsetSum _ fun c' _ => hint c c']
  have h : ∀ c, ∫ ω, ∑ c', P c ω * P c' ω = ρ ^ 2 * d + (m - ρ ^ 2) := fun c => by
    rw [integral_finsetSum _ fun c' _ => hint c c']
    have hc : ∀ c', ∫ ω, P c ω * P c' ω = ρ ^ 2 + (if c = c' then m - ρ ^ 2 else 0) := fun c' => by
      by_cases hcc : c = c'
      · subst hcc
        simp only [↓reduceIte, hdiag]
        ring
      · simp only [hcc, ↓reduceIte, hoff c c' hcc, add_zero]
    simp only [hc, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
    ring
  simp only [h, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

/-- Two distinct rows of an i.i.d. table (all `2d` entries independent, mean 0, second moment σ²): the products
    `u c * v c` have E[P_c P_c] = σ⁴ and E[P_c P_c'] = 0 for c ≠ c', so E[(Σ_c u_c v_c)²] = d σ⁴. -/
lemma independent_rows_sq {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {d : ℕ}
    (σ : ℝ) (u v : Fin d → Ω → ℝ) (hind : iIndepFun (Sum.elim u v))
    (hmeas : ∀ i, Measurable (Sum.elim u v i)) (hL2 : ∀ i, MemLp (Sum.elim u v i) 2)
    (hmean : ∀ i, ∫ ω, Sum.elim u v i ω = 0) (hvar : ∀ i, ∫ ω, Sum.elim u v i ω ^ 2 = σ ^ 2) :
    ∫ ω, (∑ c, u c ω * v c ω) ^ 2 = (d : ℝ) * σ ^ 4 := by
  set f := Sum.elim u v with hf
  have hP : ∀ c, (fun ω => u c ω * v c ω) = f (.inl c) * f (.inr c) := fun c => rfl
  have hpair : ∀ c, IndepFun (f (.inl c)) (f (.inr c)) := fun c => hind.indepFun Sum.inl_ne_inr
  have hint1 : ∀ c, Integrable (f (.inl c) * f (.inr c)) := fun c =>
    (hpair c).integrable_mul ((hL2 _).integrable one_le_two) ((hL2 _).integrable one_le_two)
  have hmean1 : ∀ c, ∫ ω, (f (.inl c) * f (.inr c)) ω = 0 := fun c => by
    rw [(hpair c).integral_mul_eq_mul_integral (hmeas _).aestronglyMeasurable (hmeas _).aestronglyMeasurable]
    simp [hmean]
  have hsq : ∀ c, IndepFun (fun ω => f (.inl c) ω ^ 2) (fun ω => f (.inr c) ω ^ 2) := fun c =>
    (hpair c).comp (measurable_id.pow_const 2) (measurable_id.pow_const 2)
  have hcross : ∀ c c', c ≠ c' → IndepFun (f (.inl c) * f (.inr c)) (f (.inl c') * f (.inr c')) :=
    fun c c' h => hind.indepFun_mul_mul hmeas _ _ _ _ (by simp [h]) Sum.inl_ne_inr Sum.inr_ne_inl (by simp [h])
  have e4 : ∀ c ω, u c ω * v c ω * (u c ω * v c ω) = f (.inl c) ω ^ 2 * f (.inr c) ω ^ 2 := fun c ω => by
    simp only [hf, Sum.elim_inl, Sum.elim_inr]
    ring
  have h := sum_sq_integral (fun c ω => u c ω * v c ω) (σ ^ 4) 0 (fun c c' => ?_) (fun c => ?_)
    (fun c c' hcc => ?_)
  · rw [h]
    ring
  · by_cases hcc : c = c'
    · subst hcc
      simp only [e4]
      exact (hsq c).integrable_mul (hL2 _).integrable_sq (hL2 _).integrable_sq
    · exact (hcross c c' hcc).integrable_mul (hint1 c) (hint1 c')
  · simp only [e4]
    rw [(hsq c).integral_fun_mul_eq_mul_integral ((hmeas _).pow_const 2).aestronglyMeasurable
      ((hmeas _).pow_const 2).aestronglyMeasurable]
    have h1 := hvar (.inl c)
    have h2 := hvar (.inr c)
    simp only [hf] at h1 h2 ⊢
    rw [h1, h2]
    ring
  · have hi := (hcross c c' hcc).integral_mul_eq_mul_integral (hint1 c).aestronglyMeasurable
      (hint1 c').aestronglyMeasurable
    simp only [Pi.mul_apply] at hi hmean1
    refine hi.trans ?_
    rw [hmean1 c, hmean1 c']
    ring

/-- One fresh-map row's covariance: E[(Σ_i W_i x_i)(Σ_j W_j y_j)] = σ² ⟨x, y⟩ for E[W_i W_j] = σ² δ_ij. -/
lemma row_cov {Ω : Type*} [MeasureSpace Ω] {n : ℕ} (σ : ℝ) (W : Fin n → Ω → ℝ) (x y : Fin n → ℝ)
    (hint : ∀ i j, Integrable (fun ω => W i ω * W j ω))
    (hcov : ∀ i j, ∫ ω, W i ω * W j ω = if i = j then σ ^ 2 else 0) :
    Integrable (fun ω => (∑ i, W i ω * x i) * (∑ j, W j ω * y j)) ∧
      ∫ ω, (∑ i, W i ω * x i) * (∑ j, W j ω * y j) = σ ^ 2 * ∑ i, x i * y i := by
  have e : ∀ ω, (∑ i, W i ω * x i) * (∑ j, W j ω * y j) = ∑ i, ∑ j, W i ω * W j ω * (x i * y j) :=
    fun ω => by
      rw [Finset.sum_mul_sum]
      exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  simp_rw [e]
  refine ⟨integrable_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => (hint i j).mul_const _, ?_⟩
  rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => (hint i j).mul_const _]
  have h : ∀ i, ∫ ω, ∑ j, W i ω * W j ω * (x i * y j) = σ ^ 2 * (x i * y i) := fun i => by
    rw [integral_finsetSum _ fun j _ => (hint i j).mul_const _]
    simp only [integral_mul_const, hcov, ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
  simp only [h, Finset.mul_sum]

/-- The executed score of a self-contraction of a map's output, as a sum over the map's rows. -/
lemma mapped_score {d n T : ℕ} (factor m : ℝ) (W : Fin d → Fin n → ℝ) (x : Fin T → Fin n → ℝ) (q k : Fin T) :
    Ops.contract factor (fun t => Ops.linear m W (x t)) (fun t => Ops.linear m W (x t)) q k
      = factor * m ^ 2 * ∑ c, (∑ i, W c i * x q i) * (∑ j, W c j * x k j) := by
  simp only [Ops.contract_apply, Ops.linear_apply]
  rw [Finset.sum_mul (a := factor), Finset.mul_sum (a := factor * m ^ 2)]
  exact Finset.sum_congr rfl fun c _ => by ring

/-- One row's squared self-product summed over d i.i.d. entries (second moment σ², fourth μ4):
    E[(Σ_c w_c²)²] = d μ4 + d (d - 1) σ⁴. -/
lemma sum_sq_sq_integral {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {d : ℕ}
    (σ μ4 : ℝ) (w : Fin d → Ω → ℝ) (hind : iIndepFun w) (hmeas : ∀ c, Measurable (w c))
    (hL4 : ∀ c, MemLp (w c) 4) (hvar : ∀ c, ∫ ω, w c ω ^ 2 = σ ^ 2) (h4 : ∀ c, ∫ ω, w c ω ^ 4 = μ4) :
    ∫ ω, (∑ c, w c ω * w c ω) ^ 2 = (d : ℝ) * μ4 + (d : ℝ) * ((d : ℝ) - 1) * σ ^ 4 := by
  have hsq : ∀ c c', c ≠ c' → IndepFun (fun ω => w c ω ^ 2) (fun ω => w c' ω ^ 2) := fun c c' h =>
    (hind.indepFun h).comp (measurable_id.pow_const 2) (measurable_id.pow_const 2)
  have hL2 : ∀ c, Integrable (fun ω => w c ω ^ 2) := fun c =>
    ((hL4 c).mono_exponent (by norm_num)).integrable_sq
  have e4 : ∀ c ω, w c ω * w c ω * (w c ω * w c ω) = w c ω ^ 4 := fun c ω => by ring
  have e22 : ∀ c c' ω, w c ω * w c ω * (w c' ω * w c' ω) = w c ω ^ 2 * w c' ω ^ 2 := fun c c' ω => by ring
  have hint4 : ∀ c, Integrable (fun ω => w c ω ^ 4) := fun c => by
    have h := MemLp.integrable_norm_pow' (p := 4) (hL4 c)
    simpa only [Real.norm_eq_abs, Even.pow_abs ⟨2, rfl⟩] using h
  have h := sum_sq_integral (fun c ω => w c ω * w c ω) μ4 (σ ^ 2) (fun c c' => ?_) (fun c => ?_)
    (fun c c' hcc => ?_)
  · rw [h]
    ring
  · by_cases hcc : c = c'
    · subst hcc
      simp only [e4]
      exact hint4 c
    · simp only [e22]
      exact (hsq c c' hcc).integrable_mul (hL2 c) (hL2 c')
  · simp only [e4, h4]
  · simp only [e22]
    rw [(hsq c c' hcc).integral_fun_mul_eq_mul_integral ((hmeas c).pow_const 2).aestronglyMeasurable
      ((hmeas c').pow_const 2).aestronglyMeasurable, hvar, hvar]
    ring

theorem keymask_hidden_diagonal_identity_holds : keymask_hidden_diagonal_identity := by
  refine ⟨?_, ?_, ?_⟩
  · intro Ω _ _ T n d factor m σ x W hint hcov q k
    have hrow : ∀ c (y z : Fin n → ℝ), Integrable (fun ω => (∑ i, W c i ω * y i) * (∑ j, W c j ω * z j)) ∧
        ∫ ω, (∑ i, W c i ω * y i) * (∑ j, W c j ω * z j) = σ ^ 2 * ∑ i, y i * z i := fun c y z =>
      row_cov σ (W c) y z (fun i j => hint c c i j) fun i j => by simp [hcov]
    have hmean : ∀ a b : Fin T, ∫ ω, Ops.contract factor (fun t => Ops.linear m (fun c i => W c i ω) (x t))
        (fun t => Ops.linear m (fun c i => W c i ω) (x t)) a b
          = factor * ((d : ℝ) * (m ^ 2 * σ ^ 2 * ∑ i, x a i * x b i)) := fun a b => by
      simp only [mapped_score]
      rw [integral_const_mul, integral_finsetSum _ fun c _ => (hrow c _ _).1]
      simp only [fun c => (hrow c (x a) (x b)).2, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul]
      ring
    refine ⟨hmean q k, fun hL2 => ?_⟩
    -- (E S)² ≤ E S²: the variance is nonnegative
    have hv := ProbabilityTheory.variance_eq_sub hL2
    have h0 := ProbabilityTheory.variance_nonneg (fun ω => Ops.contract factor
      (fun t => Ops.linear m (fun c i => W c i ω) (x t)) (fun t => Ops.linear m (fun c i => W c i ω) (x t)) q k)
      volume
    rw [hv] at h0
    simp only [Pi.pow_apply] at h0
    have hn : 0 ≤ (∑ i, x q i ^ 2) * ∑ i, x k i ^ 2 :=
      mul_nonneg (Finset.sum_nonneg fun i _ => sq_nonneg _) (Finset.sum_nonneg fun i _ => sq_nonneg _)
    rw [hmean q q, hmean k k]
    calc factor * ((d : ℝ) * (m ^ 2 * σ ^ 2 * ∑ i, x q i * x q i))
          * (factor * ((d : ℝ) * (m ^ 2 * σ ^ 2 * ∑ i, x k i * x k i))) * (∑ i, x q i * x k i) ^ 2
        = (factor * ((d : ℝ) * (m ^ 2 * σ ^ 2 * ∑ i, x q i * x k i))) ^ 2
          * ((∑ i, x q i ^ 2) * ∑ i, x k i ^ 2) := by simp only [sq]; ring
      _ ≤ _ := by
        rw [← hmean q k]
        exact mul_le_mul_of_nonneg_right (by linarith) hn
  · intro Ω _ _ T n d factor m σ ids W hind hmeas hL2 hmean hvar q k hne x
    have hx : ∀ (c : Fin d) (t : Fin T) ω, ∑ i, W c i ω * x t i = W c (ids t) ω := fun c t ω => by
      simp [x, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq']
    have e : ∀ ω, (Ops.contract factor (fun t => Ops.linear m (fun c i => W c i ω) (x t))
        (fun t => Ops.linear m (fun c i => W c i ω) (x t)) q k) ^ 2
          = factor ^ 2 * m ^ 4 * (∑ c, W c (ids q) ω * W c (ids k) ω) ^ 2 := fun ω => by
      rw [mapped_score]
      simp only [hx]
      ring
    refine ⟨fun t => ?_, ?_⟩
    · have hsq : ∀ c, Integrable (fun ω => W c (ids t) ω * W c (ids t) ω) := fun c => by
        simpa [sq] using (hL2 c (ids t)).integrable_sq
      simp only [mapped_score, hx]
      rw [integral_const_mul, integral_finsetSum _ fun c _ => hsq c]
      simp only [← sq, hvar, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    simp_rw [e]
    set g : Fin d ⊕ Fin d → Fin d × Fin n := Sum.elim (fun c => (c, ids q)) (fun c => (c, ids k))
    have hg : Function.Injective g := by
      rintro (a | a) (b | b) h <;> simp [g, Prod.ext_iff] at h ⊢
      · exact h
      · exact hne h.2
      · exact hne h.2.symm
      · exact h
    have hcomp : (fun i => W (g i).1 (g i).2) = Sum.elim (fun c => W c (ids q)) (fun c => W c (ids k)) := by
      funext i
      cases i <;> rfl
    have hind' : iIndepFun (Sum.elim (fun c => W c (ids q)) (fun c => W c (ids k))) := by
      rw [← hcomp]
      exact hind.precomp hg
    have hcase : ∀ (P : (Ω → ℝ) → Prop), (∀ c i, P (W c i)) →
        ∀ j, P (Sum.elim (fun c => W c (ids q)) (fun c => W c (ids k)) j) := fun P hP j => by
      cases j <;> exact hP _ _
    rw [integral_const_mul, independent_rows_sq σ _ _ hind' (hcase (fun f => Measurable f) hmeas)
      (hcase (fun f => MemLp f 2) hL2)
      (hcase (fun f => ∫ ω, f ω = 0) hmean) (hcase (fun f => ∫ ω, f ω ^ 2 = σ ^ 2) hvar)]
  · intro Ω _ _ T n d factor m σ μ4 ids W hind hmeas hL4 hvar h4 q k heq x
    have hx : ∀ (c : Fin d) (t : Fin T) ω, ∑ i, W c i ω * x t i = W c (ids t) ω := fun c t ω => by
      simp [x, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq']
    have e : ∀ ω, (Ops.contract factor (fun t => Ops.linear m (fun c i => W c i ω) (x t))
        (fun t => Ops.linear m (fun c i => W c i ω) (x t)) q k) ^ 2
          = factor ^ 2 * m ^ 4 * (∑ c, W c (ids q) ω * W c (ids q) ω) ^ 2 := fun ω => by
      rw [mapped_score]
      simp only [hx, heq]
      ring
    simp_rw [e]
    have hcol : iIndepFun (fun c => W c (ids q)) :=
      hind.precomp (g := fun c : Fin d => (c, ids q)) fun a b h => by simpa using h
    rw [integral_const_mul, sum_sq_sq_integral σ μ4 _ hcol (fun c => hmeas _ _) (fun c => hL4 _ _)
      (fun c => hvar _ _) (fun c => h4 _ _)]

theorem keymask_hidden_diagonal_scaling_holds : keymask_hidden_diagonal_scaling := by
  intro N ξ o hN
  rw [one_mul, one_mul, Real.rpow_add hN]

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
  · intro T r t
    have hle : t.val / r ≤ T / r := Nat.div_le_div_right t.isLt.le
    have h : (Finset.range (T / r)).filter (fun i => i < t.val / r) = Finset.range (t.val / r) := by
      ext i
      simp only [Finset.mem_filter, Finset.mem_range]
      omega
    refine ⟨by rw [h, Finset.card_range], hle, fun h2 => ?_⟩
    rcases Nat.eq_zero_or_pos r with rfl | hr
    · simp
    calc T / r ≤ (t.val + t.val) / r := Nat.div_le_div_right (by omega)
      _ ≤ 2 * (t.val / r) + 1 := by rw [Nat.add_div hr]; split_ifs <;> omega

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
