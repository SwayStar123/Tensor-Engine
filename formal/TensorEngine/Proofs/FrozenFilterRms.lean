/- Proof of the claim `sde_frozen_filter_rms` (area FrozenFilterRms, `tensor_engine/claims/frozen_filter_rms.py`): the
   second moment of the engine's two linear first-moment filters (bias-corrected EMA `Ops.emaWeights`, SGD heavy ball
   `Rules.Actions.sgdBuf`) on independent noise at a frozen parameter, from the exact identity of
   `frozen_filter_second_moment` (Proofs/FilterKernels) and the two-sided weight sums. -/
import TensorEngine.Generated.FrozenFilterRms
import TensorEngine.Proofs.FilterKernels
import TensorEngine.Proofs.GaussIid

open MeasureTheory ProbabilityTheory

namespace TensorEngine

/-- The squared bias-corrected EMA weights sum to (1 - b)(1 + b^n) / ((1 + b)(1 - b^n)). -/
lemma ema_sq_sum_closed {b : ℝ} (hb0 : 0 ≤ b) (hb1 : b < 1) {n : ℕ} (hn : 1 ≤ n) :
    ∑ j ∈ Finset.range n, ((1 - b) * b ^ j / (1 - b ^ n)) ^ 2 = (1 - b) * (1 + b ^ n) / ((1 + b) * (1 - b ^ n)) := by
  have h1 : 1 - b ≠ 0 := by linarith
  have h2 : 1 - b ^ n ≠ 0 := by linarith [pow_lt_one₀ hb0 hb1 (by omega : n ≠ 0)]
  have h3 : 1 + b ≠ 0 := by linarith
  have hb2 : b ^ 2 ≠ 1 := by nlinarith
  have hg : ∑ j ∈ Finset.range n, (b ^ 2) ^ j = ((b ^ 2) ^ n - 1) / (b ^ 2 - 1) := geom_sum_eq hb2 n
  have hterm : ∀ j : ℕ, ((1 - b) * b ^ j / (1 - b ^ n)) ^ 2 = (1 - b) ^ 2 / (1 - b ^ n) ^ 2 * (b ^ 2) ^ j := fun j => by
    rw [div_pow, mul_pow, ← pow_mul, ← pow_mul, mul_comm j 2]
    ring
  simp_rw [hterm]
  rw [← Finset.mul_sum, hg, ← pow_mul, mul_comm 2 n, pow_mul]
  have h4 : b ^ 2 - 1 ≠ 0 := sub_ne_zero.mpr hb2
  field_simp
  ring

/-- The first n powers of b sum to between min(n, 1/(1-b)) / 2 and min(n, 1/(1-b)) (`sde_filter_partial_sum`). -/
lemma geom_partial_bounds {r : ℝ} (h0 : 0 ≤ r) (h1 : r < 1) {n : ℕ} (hn : 1 ≤ n) :
    min (n : ℝ) (1 / (1 - r)) / 2 ≤ ∑ j ∈ Finset.range n, r ^ j ∧
      ∑ j ∈ Finset.range n, r ^ j ≤ min (n : ℝ) (1 / (1 - r)) := by
  have h := sde_filter_partial_sum_identity_holds 1 1 r n zero_le_one zero_le_one h0 h1 hn
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
  have hS : (1 : ℝ) + ∑ j ∈ Finset.range (m + 1 - 1), 1 * r ^ (j + 1) = ∑ j ∈ Finset.range (m + 1), r ^ j := by
    rw [Nat.add_sub_cancel, Finset.sum_range_succ' (fun j => r ^ j), pow_zero]
    simp [add_comm]
  rw [hS] at h
  simpa using h

/-- The squared powers: V = sum b^(2j) lies between min(n, 1/(1-b)) / 4 and min(n, 1/(1-b)). -/
lemma sq_partial_bounds {b : ℝ} (hb0 : 0 ≤ b) (hb1 : b < 1) {n : ℕ} (hn : 1 ≤ n) :
    min (n : ℝ) (1 / (1 - b)) / 4 ≤ ∑ j ∈ Finset.range n, (b ^ j) ^ 2 ∧
      ∑ j ∈ Finset.range n, (b ^ j) ^ 2 ≤ min (n : ℝ) (1 / (1 - b)) := by
  have hb2 : b ^ 2 < 1 := by nlinarith
  have hV : ∑ j ∈ Finset.range n, (b ^ j) ^ 2 = ∑ j ∈ Finset.range n, (b ^ 2) ^ j :=
    Finset.sum_congr rfl fun j _ => by rw [← pow_mul, mul_comm, pow_mul]
  rw [hV]
  obtain ⟨hl, hu⟩ := geom_partial_bounds (sq_nonneg b) hb2 hn
  have hb' : 0 < 1 - b := by linarith
  have hA : 1 / (1 - b ^ 2) ≤ 1 / (1 - b) := one_div_le_one_div_of_le hb' (by nlinarith)
  have hB : 1 / (1 - b) / 2 ≤ 1 / (1 - b ^ 2) := by
    rw [div_div]
    exact one_div_le_one_div_of_le (by nlinarith) (by nlinarith)
  have hn0 : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  have hm2 : min (n : ℝ) (1 / (1 - b)) / 2 ≤ min (n : ℝ) (1 / (1 - b ^ 2)) := by
    refine le_min ?_ ?_
    · linarith [min_le_left (n : ℝ) (1 / (1 - b))]
    · linarith [min_le_right (n : ℝ) (1 / (1 - b))]
  exact ⟨by linarith, hu.trans (min_le_min le_rfl hA)⟩

/-- The heavy-ball buffer is a sum over the first n steps of b^(n-1-k) times the gradient. -/
lemma sgdBuf_fin (b : ℝ) (g : ℕ → ℝ) (n : ℕ) :
    Rules.Actions.sgdBuf b g n = ∑ k : Fin n, b ^ (n - 1 - (k : ℕ)) * g k := by
  rw [Rules.Actions.sgdBuf_eq, Fin.sum_univ_eq_sum_range (fun k => b ^ (n - 1 - k) * g k) n]

section Moments

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {ξ : ℕ → Ω → ℝ} {n : ℕ}

omit [IsProbabilityMeasure (volume : Measure Ω)] in
/-- The first n noises, as the Fin n family the exact identity reads. -/
lemma fin_family (hL2 : ∀ k < n, MemLp (ξ k) 2) (hm : ∀ k < n, ∫ ω, ξ k ω = 0) (hv : ∀ k < n, ∫ ω, ξ k ω ^ 2 = 1)
    (hind : ∀ i < n, ∀ j < n, i ≠ j → IndepFun (ξ i) (ξ j)) :
    (∀ k : Fin n, MemLp (fun ω => ξ k ω) 2) ∧ (∀ k : Fin n, ∫ ω, ξ k ω = 0) ∧ (∀ k : Fin n, ∫ ω, ξ k ω ^ 2 = 1) ∧
      Pairwise fun i j : Fin n => IndepFun (fun ω => ξ i ω) (fun ω => ξ j ω) :=
  ⟨fun k => hL2 k k.2, fun k => hm k k.2, fun k => hv k k.2, fun i j hij => hind i i.2 j j.2 (fun h => hij (Fin.ext h))⟩

/-- The heavy-ball buffer's second moment: P^2 r^2 + s^2 V. -/
lemma heavy_moment (hL2 : ∀ k < n, MemLp (ξ k) 2) (hm : ∀ k < n, ∫ ω, ξ k ω = 0) (hv : ∀ k < n, ∫ ω, ξ k ω ^ 2 = 1)
    (hind : ∀ i < n, ∀ j < n, i ≠ j → IndepFun (ξ i) (ξ j)) (b r s : ℝ) :
    ∫ ω, (Rules.Actions.sgdBuf b (fun k => r + s * ξ k ω) n) ^ 2 =
      (∑ j ∈ Finset.range n, b ^ j) ^ 2 * r ^ 2 + s ^ 2 * ∑ j ∈ Finset.range n, (b ^ j) ^ 2 := by
  obtain ⟨h1, h2, h3, h4⟩ := fin_family hL2 hm hv hind
  simp only [sgdBuf_fin]
  rw [frozen_filter_second_moment (fun k : Fin n => ξ k) h1 h2 h3 h4]
  have hrefl : ∀ f : ℕ → ℝ, ∑ k : Fin n, f (n - 1 - (k : ℕ)) = ∑ j ∈ Finset.range n, f j := fun f => by
    rw [Fin.sum_univ_eq_sum_range (fun k => f (n - 1 - k)) n, Finset.sum_range_reflect f n]
  rw [hrefl (fun j => b ^ j), hrefl (fun j => (b ^ j) ^ 2)]
  ring

/-- The bias-corrected EMA readout's second moment: r^2 + s^2 W. -/
lemma ema_moment (hn : 1 ≤ n) (hL2 : ∀ k < n, MemLp (ξ k) 2) (hm : ∀ k < n, ∫ ω, ξ k ω = 0)
    (hv : ∀ k < n, ∫ ω, ξ k ω ^ 2 = 1) (hind : ∀ i < n, ∀ j < n, i ≠ j → IndepFun (ξ i) (ξ j))
    {b : ℝ} (hb0 : 0 ≤ b) (hb1 : b < 1) (r s : ℝ) :
    ∫ ω, (∑ k : Fin n, Ops.emaWeights b n k * (r + s * ξ k ω)) ^ 2 =
      r ^ 2 + s ^ 2 * ∑ k : Fin n, Ops.emaWeights b n k ^ 2 := by
  obtain ⟨h1, h2, h3, h4⟩ := fin_family hL2 hm hv hind
  rw [frozen_filter_second_moment (fun k : Fin n => ξ k) h1 h2 h3 h4, Ops.sum_emaWeights hb0 hb1 hn]
  ring

end Moments

theorem sde_frozen_filter_rms_identity_holds : sde_frozen_filter_rms_identity := by
  refine ⟨?_, ?_⟩
  · intro Ω _ _ ξ n hn hL2 hm hv hind b r s hb0 hb1
    have hsum := Ops.sum_emaWeights hb0 hb1 hn
    have hW := (sde_filtered_noise_identity_holds b n hb0 hb1 hn).2
    rw [← emaWeights_sq_sum] at hW
    refine ⟨⟨hsum, ?_, ?_, hW.1, hW.2⟩, heavy_moment hL2 hm hv hind b r s,
      (geom_partial_bounds hb0 hb1 hn).1, (geom_partial_bounds hb0 hb1 hn).2,
      (sq_partial_bounds hb0 hb1 hn).1, (sq_partial_bounds hb0 hb1 hn).2⟩
    · exact ema_moment hn hL2 hm hv hind hb0 hb1 r s
    · rw [← ema_sq_sum_closed hb0 hb1 hn, emaWeights_sq_sum]
  · intro n hn
    refine ⟨GOm n, inferInstance, inferInstance, gxi n, fun k hk => gxi_memLp hk, fun k hk => gxi_mean hk,
      fun k hk => gxi_sq hk, fun i hi j hj hij => gxi_indep hi hj hij, gxi_iIndep n, gxi_law n, ?_, 0, 1,
      one_ne_zero, ?_, ?_⟩
    · have hW := (sde_filtered_noise_identity_holds (1 / 2) n (by norm_num) (by norm_num) hn).2
      rw [← emaWeights_sq_sum] at hW
      exact lt_of_lt_of_le (lt_max_of_lt_left (by positivity)) hW.1
    · rw [ema_moment hn (fun k hk => gxi_memLp hk) (fun k hk => gxi_mean hk) (fun k hk => gxi_sq hk)
        (fun i hi j hj hij => gxi_indep hi hj hij) (by norm_num) (by norm_num)]
      have hW := (sde_filtered_noise_identity_holds (1 / 2) n (by norm_num) (by norm_num) hn).2
      rw [← emaWeights_sq_sum] at hW
      have := lt_of_lt_of_le (lt_max_of_lt_left (by positivity)) hW.1
      simpa using this
    · rw [heavy_moment (fun k hk => gxi_memLp hk) (fun k hk => gxi_mean hk) (fun k hk => gxi_sq hk)
        (fun i hi j hj hij => gxi_indep hi hj hij)]
      have hV := (sq_partial_bounds (b := 1 / 2) (n := n) (by norm_num) (by norm_num) hn).1
      have hm0 : 0 < min (n : ℝ) (1 / (1 - 1 / 2)) :=
        lt_min (by exact_mod_cast hn) (by norm_num)
      simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, one_pow, one_mul]
      linarith

end TensorEngine
