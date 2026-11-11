/- Proof of the claim `sde_frozen_filter_rms` (area FrozenFilterRms, `tensor_engine/claims/frozen_filter_rms.py`): the
   second moment of the SGD heavy ball `Rules.Actions.sgdBuf` on independent noise at a frozen parameter, from the exact
   identity of `frozen_filter_second_moment` (Proofs/FilterKernels) and the two-sided weight sums. -/
import TensorEngine.Generated.FrozenFilterRms
import TensorEngine.Proofs.FilterKernels
import TensorEngine.Proofs.GaussIid

open MeasureTheory ProbabilityTheory

namespace TensorEngine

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

end Moments

theorem sde_frozen_filter_rms_identity_holds : sde_frozen_filter_rms_identity := by
  refine ⟨?_, ?_⟩
  · intro Ω _ _ ξ n hn hL2 hm hv hind b r s hb0 hb1
    exact ⟨heavy_moment hL2 hm hv hind b r s, (geom_partial_bounds hb0 hb1 hn).1, (geom_partial_bounds hb0 hb1 hn).2,
      (sq_partial_bounds hb0 hb1 hn).1, (sq_partial_bounds hb0 hb1 hn).2⟩
  · have hb0 : (0 : ℝ) ≤ 9 / 10 := by norm_num
    have hb1 : (9 / 10 : ℝ) < 1 := by norm_num
    have hn : 1 ≤ 100 := by norm_num
    have hP : 0 < ∑ j ∈ Finset.range 100, (9 / 10 : ℝ) ^ j := by
      have := (geom_partial_bounds hb0 hb1 hn).1
      have hm : min ((100 : ℕ) : ℝ) (1 / (1 - 9 / 10)) = 10 := by norm_num
      rw [hm] at this
      linarith
    refine ⟨GOm 100, inferInstance, inferInstance, gxi 100, fun k hk => gxi_memLp hk, fun k hk => gxi_mean hk,
      fun k hk => gxi_sq hk, fun i hi j hj hij => gxi_indep hi hj hij, gxi_iIndep 100, gxi_law 100, by norm_num,
      1, 1, one_ne_zero, one_ne_zero, by simpa using sq_pos_of_pos hP, ?_⟩
    rw [heavy_moment (fun k hk => gxi_memLp hk) (fun k hk => gxi_mean hk) (fun k hk => gxi_sq hk)
      (fun i hi j hj hij => gxi_indep hi hj hij)]
    have hV := (sq_partial_bounds (b := 9 / 10) (n := 100) hb0 hb1 hn).1
    have hm : min ((100 : ℕ) : ℝ) (1 / (1 - 9 / 10)) = 10 := by norm_num
    rw [hm] at hV
    have := sq_pos_of_pos hP
    simp only [one_pow, mul_one]
    nlinarith

end TensorEngine
