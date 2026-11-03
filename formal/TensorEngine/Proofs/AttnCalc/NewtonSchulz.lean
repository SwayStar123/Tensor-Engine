/- Muon's executed Newton–Schulz (`Ops.orthogonalise`, the quintic p(t) = 3.4445 t − 4.7750 t³ + 2.0315 t⁵ applied
   `steps` times to the normalised singular values t = s / (‖s‖₂ + eps)):

   * below the band the orbit is squeezed between two geometric growths (g = 321/100, `Updates.nsPoly_iterate_growth`):
       min(g^k t, 17/25) ≤ p^k(t) ≤ min(3.4445^k t, 121/100)   for t ∈ [0, 1]
     (so a small singular value is multiplied by between g^k and 3.4445^k, not sent to 1);
   * explicit step count: k steps with g^k t_min ≥ 17/25 put every t ∈ [t_min, 1] in the band [17/25, 121/100];
   * executed output: ‖orthogonalise(g)‖_F² lies between (17/25)² · #{i : s_i > 0, s_i ≥ t_min (‖s‖₂ + eps)} and
     (121/100)² · #{i : s_i ≠ 0};
   * the normalisation: s_i ≥ t_min (√r s_max + eps) implies s_i ≥ t_min (‖s‖₂ + eps) (the honest condition: it
     depends on σ_max / σ_i and on √rank; normalisation alone guarantees no t_min > 0). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Updates

open Finset Matrix

namespace TensorEngine.AttnCalc

open Updates

lemma nsPoly_zero : nsPoly 0 = 0 := by unfold nsPoly; ring

lemma nsPoly_le_lin {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 121 / 100) : nsPoly t ≤ 34445 / 10000 * t := by
  rw [nsPoly_eq]
  have ht2 : t ^ 2 ≤ 14641 / 10000 := by nlinarith
  have h3 : 0 ≤ t ^ 3 := pow_nonneg h0 3
  nlinarith [mul_nonneg h3 (sub_nonneg.2 ht2)]

/-- p^k(t) ≤ 3.4445^k t on [0, 121/100]. -/
lemma nsPoly_iterate_le_lin (k : ℕ) {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 121 / 100) :
    nsPoly^[k] t ≤ (34445 / 10000) ^ k * t := by
  induction k generalizing t with
  | zero => simp
  | succ k ih =>
    obtain ⟨hs1, hs2⟩ := nsPoly_step h0 h1
    have hp0 : 0 ≤ nsPoly t := le_trans (le_min (by positivity) (by norm_num)) hs1
    rw [Function.iterate_succ_apply]
    calc nsPoly^[k] (nsPoly t) ≤ (34445 / 10000) ^ k * nsPoly t := ih hp0 hs2
      _ ≤ (34445 / 10000) ^ k * (34445 / 10000 * t) :=
          mul_le_mul_of_nonneg_left (nsPoly_le_lin h0 h1) (by positivity)
      _ = (34445 / 10000) ^ (k + 1) * t := by ring

/-- Two-sided orbit bound below and in the band, t ∈ [0, 1]. -/
theorem ns_orbit (k : ℕ) (t : ℝ) (h0 : 0 ≤ t) (h1 : t ≤ 1) :
    min ((321 / 100) ^ k * t) (17 / 25) ≤ nsPoly^[k] t ∧
      nsPoly^[k] t ≤ min ((34445 / 10000) ^ k * t) (121 / 100) := by
  obtain ⟨hlo, hhi⟩ := nsPoly_iterate_growth h0 (by linarith) k
  exact ⟨hlo, le_min (nsPoly_iterate_le_lin k h0 (by linarith)) hhi⟩

/-- Explicit step count: if (321/100)^k t_min ≥ 17/25, every t ∈ [t_min, 1] ends in the band after k steps. -/
theorem ns_band_steps (k : ℕ) (tmin t : ℝ) (hmin : 0 < tmin) (hk : 17 / 25 ≤ (321 / 100) ^ k * tmin)
    (ht : tmin ≤ t) (h1 : t ≤ 1) :
    17 / 25 ≤ nsPoly^[k] t ∧ nsPoly^[k] t ≤ 121 / 100 := by
  obtain ⟨hlo, hhi⟩ := nsPoly_iterate_growth (t := t) (by linarith) (by linarith) k
  refine ⟨le_trans (le_min ?_ le_rfl) hlo, hhi⟩
  have : ((321 : ℝ) / 100) ^ k * tmin ≤ (321 / 100) ^ k * t := mul_le_mul_of_nonneg_left ht (by positivity)
  linarith

lemma nsPoly_iterate_zero (k : ℕ) : nsPoly^[k] 0 = 0 := Function.iterate_fixed nsPoly_zero k

lemma s_le_norm {r : ℕ} (s : Fin r → ℝ) (hs : ∀ i, 0 ≤ s i) (i : Fin r) :
    s i ≤ Real.sqrt (∑ i', s i' ^ 2) := by
  rw [← Real.sqrt_sq (hs i)]
  exact Real.sqrt_le_sqrt (Finset.single_le_sum (f := fun i' => s i' ^ 2) (fun j _ => sq_nonneg _)
    (Finset.mem_univ i))

/-- The normalisation: s_i ≤ ‖s‖₂ + eps, so t_i ∈ [0, 1] for s ≥ 0, eps ≥ 0. -/
lemma norm_t_mem {r : ℕ} (s : Fin r → ℝ) (hs : ∀ i, 0 ≤ s i) (eps : ℝ) (heps : 0 ≤ eps) (i : Fin r) :
    0 ≤ s i / (Real.sqrt (∑ i', s i' ^ 2) + eps) ∧ s i / (Real.sqrt (∑ i', s i' ^ 2) + eps) ≤ 1 := by
  have hN := s_le_norm s hs i
  refine ⟨div_nonneg (hs i) (by positivity), ?_⟩
  rcases (add_nonneg (Real.sqrt_nonneg (∑ i', s i' ^ 2)) heps).eq_or_lt with h | h
  · rw [← h, div_zero]; norm_num
  · rw [div_le_one h]; linarith

/-- Honest condition on the executed normalisation: s_i ≥ t_min (√r s_max + eps) ⇒ s_i ≥ t_min (‖s‖₂ + eps). -/
theorem ns_normalisation {r : ℕ} (s : Fin r → ℝ) (hs : ∀ i, 0 ≤ s i) (smax eps tmin : ℝ)
    (hmax : ∀ i, s i ≤ smax) (htmin : 0 ≤ tmin) (i : Fin r)
    (hi : tmin * (Real.sqrt r * smax + eps) ≤ s i) :
    tmin * (Real.sqrt (∑ i', s i' ^ 2) + eps) ≤ s i := by
  have hsm : 0 ≤ smax := (hs i).trans (hmax i)
  have hsum : ∑ i', s i' ^ 2 ≤ (r : ℝ) * smax ^ 2 := by
    calc ∑ i', s i' ^ 2 ≤ ∑ _i' : Fin r, smax ^ 2 :=
          Finset.sum_le_sum fun j _ => pow_le_pow_left₀ (hs j) (hmax j) 2
      _ = (r : ℝ) * smax ^ 2 := by simp
  have hsq : Real.sqrt (∑ i', s i' ^ 2) ≤ Real.sqrt r * smax := by
    calc Real.sqrt (∑ i', s i' ^ 2) ≤ Real.sqrt ((r : ℝ) * smax ^ 2) := Real.sqrt_le_sqrt hsum
      _ = Real.sqrt r * smax := by
          rw [Real.sqrt_mul (Nat.cast_nonneg r), Real.sqrt_sq hsm]
  have := mul_le_mul_of_nonneg_left (add_le_add_right hsq eps) htmin
  linarith

/-- The executed `orthogonalise` with k steps: its squared Frobenius norm Σ_i p^k(t_i)² lies between
    (17/25)² · #{i : s_i > 0, s_i ≥ t_min (‖s‖₂ + eps)} and (121/100)² · #{i : s_i ≠ 0}, when
    (321/100)^k t_min ≥ 17/25. -/
theorem ns_executed_frobenius (m n r k : ℕ) (eps tmin : ℝ) (U : Matrix (Fin m) (Fin r) ℝ) (s : Fin r → ℝ)
    (V : Matrix (Fin n) (Fin r) ℝ) (hU : Uᵀ * U = 1) (hV : Vᵀ * V = 1) (hs : ∀ i, 0 ≤ s i)
    (heps : 0 ≤ eps) (hmin : 0 < tmin) (hk : 17 / 25 ≤ (321 / 100) ^ k * tmin) :
    (17 / 25) ^ 2 * (∑ i, if 0 < s i ∧ tmin * (Real.sqrt (∑ i', s i' ^ 2) + eps) ≤ s i then (1 : ℝ) else 0)
        ≤ ∑ a, ∑ b, (Matrix.of (Ops.orthogonalise k eps (Matrix.of.symm (U * Matrix.diagonal s * Vᵀ)))) a b ^ 2 ∧
      ∑ a, ∑ b, (Matrix.of (Ops.orthogonalise k eps (Matrix.of.symm (U * Matrix.diagonal s * Vᵀ)))) a b ^ 2
        ≤ (121 / 100) ^ 2 * ∑ i, (if s i ≠ 0 then (1 : ℝ) else 0) := by
  have hspec := newton_schulz_spectral_identity_holds m n r k eps U s V hU hV
  have hP : (fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5) = nsPoly := rfl
  rw [hP] at hspec
  rw [hspec, svd_frobenius hU hV]
  set N := Real.sqrt (∑ i', s i' ^ 2) + eps with hNdef
  have hN0 : 0 ≤ N := add_nonneg (Real.sqrt_nonneg _) heps
  constructor
  · rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    split_ifs with h
    · obtain ⟨hpos, hge⟩ := h
      have hNpos : 0 < N := by linarith [s_le_norm s hs i]
      have ht : tmin ≤ s i / N := by rw [le_div_iff₀ hNpos]; exact hge
      obtain ⟨-, ht1⟩ := norm_t_mem s hs eps heps i
      obtain ⟨hlo, -⟩ := ns_band_steps k tmin (s i / N) hmin hk ht ht1
      have : (17 / 25 : ℝ) ^ 2 ≤ (nsPoly^[k] (s i / N)) ^ 2 := pow_le_pow_left₀ (by norm_num) hlo 2
      linarith
    · rw [mul_zero]; exact sq_nonneg _
  · rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    split_ifs with h
    · obtain ⟨ht0, ht1⟩ := norm_t_mem s hs eps heps i
      obtain ⟨hlo, hhi⟩ := ns_orbit k _ ht0 ht1
      have hp0 : 0 ≤ nsPoly^[k] (s i / N) :=
        le_trans (le_min (by positivity) (by norm_num)) hlo
      have := pow_le_pow_left₀ hp0 (hhi.trans (min_le_right _ _)) 2
      linarith
    · rw [not_not] at h
      rw [h, zero_div, nsPoly_iterate_zero]; norm_num

end TensorEngine.AttnCalc
