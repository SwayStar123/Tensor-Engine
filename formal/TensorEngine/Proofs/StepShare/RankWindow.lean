/- `rank_window`: the damped singular values d_k = s_k / (‖s‖ + ε) count at most Σ d_k² / δ² directions at δ;
   a floor v0 with r δ² ≤ v0² keeps one of them, and squared condition number K with r K δ² ≤ v0² keeps all. -/
import TensorEngine.Generated.StepShare

open Finset

namespace TensorEngine
namespace StepShare

theorem rank_window_count {r : ℕ} (d : Fin r → ℝ) (δ : ℝ) (hδ : 0 ≤ δ) :
    ((univ.filter (fun k => δ ≤ d k)).card : ℝ) * δ ^ 2 ≤ ∑ k, d k ^ 2 :=
  calc ((univ.filter (fun k => δ ≤ d k)).card : ℝ) * δ ^ 2 = ∑ _k ∈ univ.filter (fun k => δ ≤ d k), δ ^ 2 := by
        rw [sum_const, nsmul_eq_mul]
    _ ≤ ∑ k ∈ univ.filter (fun k => δ ≤ d k), d k ^ 2 :=
        sum_le_sum fun k hk => pow_le_pow_left₀ hδ (mem_filter.1 hk).2 2
    _ ≤ ∑ k, d k ^ 2 := sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun _ _ _ => sq_nonneg _

theorem rank_window_one {r : ℕ} (s : Fin r → ℝ) (ε v0 δ : ℝ) (hr : 0 < r) (hs : ∀ k, 0 ≤ s k) (hε : 0 ≤ ε)
    (hv : v0 ≤ Real.sqrt (∑ l, s l ^ 2) / (Real.sqrt (∑ l, s l ^ 2) + ε))
    (hrδ : (r : ℝ) * δ ^ 2 ≤ v0 ^ 2) (hv0 : 0 ≤ v0) :
    ∃ k, δ ≤ s k / (Real.sqrt (∑ l, s l ^ 2) + ε) := by
  set n := Real.sqrt (∑ l, s l ^ 2)
  have hn0 : 0 ≤ n := Real.sqrt_nonneg _
  have hn2 : n ^ 2 = ∑ l, s l ^ 2 := Real.sq_sqrt (sum_nonneg fun l _ => sq_nonneg _)
  have hr' : (0 : ℝ) < r := by exact_mod_cast hr
  by_contra hne
  simp only [not_exists, not_le] at hne
  rcases eq_or_lt_of_le (add_nonneg hn0 hε) with hD | hD
  · have h0 := hne ⟨0, hr⟩
    rw [← hD, div_zero] at h0 hv
    nlinarith [mul_pos hr' (mul_pos h0 h0)]
  · have hvD : v0 * (n + ε) ≤ n := (le_div_iff₀ hD).1 hv
    have hlt : ∀ k, s k < δ * (n + ε) := fun k => (div_lt_iff₀ hD).1 (hne k)
    have hsum : ∑ l, s l ^ 2 < ∑ _l : Fin r, (δ * (n + ε)) ^ 2 :=
      sum_lt_sum_of_nonempty ⟨⟨0, hr⟩, mem_univ _⟩ fun k _ => pow_lt_pow_left₀ (hlt k) (hs k) two_ne_zero
    rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at hsum
    have : (r : ℝ) * (δ * (n + ε)) ^ 2 ≤ n ^ 2 :=
      calc (r : ℝ) * (δ * (n + ε)) ^ 2 = (r * δ ^ 2) * (n + ε) ^ 2 := by ring
        _ ≤ v0 ^ 2 * (n + ε) ^ 2 := mul_le_mul_of_nonneg_right hrδ (sq_nonneg _)
        _ = (v0 * (n + ε)) ^ 2 := by ring
        _ ≤ n ^ 2 := pow_le_pow_left₀ (mul_nonneg hv0 hD.le) hvD 2
    linarith

theorem rank_window_all {r : ℕ} (s : Fin r → ℝ) (ε v0 δ K : ℝ) (hs : ∀ k, 0 < s k) (hε : 0 ≤ ε) (hδ : 0 ≤ δ)
    (hv0 : 0 ≤ v0) (hK : ∀ k l, s k ^ 2 ≤ K * s l ^ 2)
    (hv : v0 ≤ Real.sqrt (∑ l, s l ^ 2) / (Real.sqrt (∑ l, s l ^ 2) + ε))
    (hrδ : (r : ℝ) * K * δ ^ 2 ≤ v0 ^ 2) (k : Fin r) :
    δ ≤ s k / (Real.sqrt (∑ l, s l ^ 2) + ε) := by
  set n := Real.sqrt (∑ l, s l ^ 2)
  have hn2 : n ^ 2 = ∑ l, s l ^ 2 := Real.sq_sqrt (sum_nonneg fun l _ => sq_nonneg _)
  have hsk := hs k
  have hpos : 0 < ∑ l, s l ^ 2 := sum_pos (fun l _ => pow_pos (hs l) 2) ⟨k, mem_univ _⟩
  have hn : 0 < n := Real.sqrt_pos.2 hpos
  have hD : 0 < n + ε := by linarith
  have hK1 : 1 ≤ K := by
    have := hK k k
    nlinarith [pow_pos hsk 2]
  have hr1 : (1 : ℝ) ≤ r := by exact_mod_cast Nat.one_le_iff_ne_zero.2 (Fin.pos k).ne'
  have hvD : v0 * (n + ε) ≤ n := (le_div_iff₀ hD).1 hv
  have hsum : n ^ 2 ≤ r * K * s k ^ 2 := by
    rw [hn2]
    calc ∑ l, s l ^ 2 ≤ ∑ _l : Fin r, K * s k ^ 2 := sum_le_sum fun l _ => hK l k
      _ = r * K * s k ^ 2 := by rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]; ring
  have hchain : (r * K) * (δ * (n + ε)) ^ 2 ≤ (r * K) * s k ^ 2 :=
    calc (r * K) * (δ * (n + ε)) ^ 2 = (r * K * δ ^ 2) * (n + ε) ^ 2 := by ring
      _ ≤ v0 ^ 2 * (n + ε) ^ 2 := mul_le_mul_of_nonneg_right hrδ (sq_nonneg _)
      _ = (v0 * (n + ε)) ^ 2 := by ring
      _ ≤ n ^ 2 := pow_le_pow_left₀ (mul_nonneg hv0 hD.le) hvD 2
      _ ≤ r * K * s k ^ 2 := hsum
  have hsq := le_of_mul_le_mul_left hchain (by positivity)
  rw [le_div_iff₀ hD]
  exact (pow_le_pow_iff_left₀ (mul_nonneg hδ hD.le) hsk.le two_ne_zero).1 hsq

theorem rank_window : rank_window_identity := by
  refine ⟨fun d δ hδ => rank_window_count d δ hδ, fun s ε v0 δ hr hs hε hv hrδ hv0 =>
    rank_window_one s ε v0 δ hr hs hε hv hrδ hv0, fun s ε v0 δ K hs hε hδ hv0 hK hv hrδ k =>
    rank_window_all s ε v0 δ K hs hε hδ hv0 hK hv hrδ k, ?_, ?_⟩
  · norm_num
  · simp
    norm_num

end StepShare
end TensorEngine
