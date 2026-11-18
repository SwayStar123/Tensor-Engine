/- The rank-free Frobenius bound of the executed Newton-Schulz output (`Ops.orthogonalise`): at most a^(2 steps), a =
   `Ops.nsA` = 3.4445, for every input, since the Gram eigenvalues d of the normalised input sum to at most 1 and
   φ^k(d) ≤ a^(2k) d (the quintic p(s) ≤ a s on [0, 1.21]). The rank-capped bound is
   `RankCap.orthogonalise_frobenius_le`; the Gram identities used here are RankCap's. -/
import TensorEngine.Proofs.MuonBatch.RankCap

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open Matrix Finset

namespace TensorEngine.Rules.Actions

/-- p(s) ≤ a s on [0, 1.21] (a = `Ops.nsA`), so the k-fold quintic satisfies p^k(s) ≤ a^k s there. -/
theorem nsPoly_iterate_le_lin {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 121 / 100) (k : ℕ) :
    Updates.nsPoly^[k] t ≤ (Ops.nsA : ℝ) ^ k * t := by
  unfold Ops.nsA
  induction k with
  | zero => simp
  | succ k ih =>
    obtain ⟨hlo, hhi⟩ := Updates.nsPoly_iterate_growth h0 h1 k
    have hs0 : 0 ≤ Updates.nsPoly^[k] t := le_trans (le_min (by positivity) (by norm_num)) hlo
    have hp : Updates.nsPoly (Updates.nsPoly^[k] t) ≤ 3.4445 * Updates.nsPoly^[k] t := by
      set s := Updates.nsPoly^[k] t
      have hs2 : s ^ 2 ≤ (121 / 100) ^ 2 := pow_le_pow_left₀ hs0 hhi 2
      have : Updates.nsPoly s - 3.4445 * s = s ^ 3 * (-4.7750 + 2.0315 * s ^ 2) := by
        unfold Updates.nsPoly; ring
      have hneg : -4.7750 + 2.0315 * s ^ 2 ≤ 0 := by nlinarith
      have : s ^ 3 * (-4.7750 + 2.0315 * s ^ 2) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (by positivity) hneg
      linarith
    rw [Function.iterate_succ_apply', pow_succ]
    calc _ ≤ 3.4445 * Updates.nsPoly^[k] t := hp
      _ ≤ 3.4445 * ((3.4445 : ℝ) ^ k * t) := by gcongr
      _ = _ := by ring

/-- On a Gram eigenvalue d ∈ [0, 1]: φ^k(d) ≤ a^(2k) d (a = `Ops.nsA`). -/
theorem phi_iterate_le_lin {d : ℝ} (h0 : 0 ≤ d) (h1 : d ≤ 1) (k : ℕ) :
    phi^[k] d ≤ (Ops.nsA : ℝ) ^ (2 * k) * d := by
  have hs1 : Real.sqrt d ≤ 121 / 100 := by
    have : Real.sqrt d ≤ 1 := by rw [Real.sqrt_le_one]; exact h1
    linarith
  obtain ⟨hlo, -⟩ := Updates.nsPoly_iterate_growth (Real.sqrt_nonneg d) hs1 k
  have hnn : 0 ≤ Updates.nsPoly^[k] (Real.sqrt d) := le_trans (le_min (by positivity) (by norm_num)) hlo
  have := pow_le_pow_left₀ hnn (nsPoly_iterate_le_lin (Real.sqrt_nonneg d) hs1 k) 2
  rw [phi_iterate_eq_sq h0, pow_mul', mul_pow, Real.sq_sqrt h0] at *
  exact this

/-- The k-step iterate on an input of Frobenius norm at most 1 has squared Frobenius norm at most a^(2k) (a =
    `Ops.nsA`), with no rank assumption: Σ_j φ^k(d_j) ≤ a^(2k) Σ_j d_j and Σ_j d_j = ‖X‖_F²
    (`RankCap.nsIter_frobenius_eq` at k = 0). -/
theorem nsIter_frobenius_le_pow {p q : ℕ} (X : Matrix (Fin p) (Fin q) ℝ) (hF : ∑ i, ∑ j, X i j ^ 2 ≤ 1) (k : ℕ) :
    ∑ i, ∑ j, ((Ops.nsStepMatrix Ops.nsA Ops.nsB Ops.nsC)^[k] X) i j ^ 2 ≤ (Ops.nsA : ℝ) ^ (2 * k) := by
  have hsym : (Xᵀ * X)ᵀ = Xᵀ * X := by simp
  obtain ⟨V, d, hV, hB⟩ := exists_orth_diag (Xᵀ * X) hsym
  have hsum : ∑ j, d j ≤ 1 := by
    have h := RankCap.nsIter_frobenius_eq X d hV hB 0
    simp only [Function.iterate_zero, id] at h
    linarith
  rw [RankCap.nsIter_frobenius_eq X d hV hB k]
  calc ∑ j, phi^[k] (d j) ≤ ∑ j, (Ops.nsA : ℝ) ^ (2 * k) * d j := Finset.sum_le_sum fun j _ =>
        phi_iterate_le_lin (RankCap.gram_eigs_mem X hF d hV hB j).1 (RankCap.gram_eigs_mem X hF d hV hB j).2 k
    _ = (Ops.nsA : ℝ) ^ (2 * k) * ∑ j, d j := by rw [Finset.mul_sum]
    _ ≤ (Ops.nsA : ℝ) ^ (2 * k) * 1 := mul_le_mul_of_nonneg_left hsum (pow_nonneg (by unfold Ops.nsA; norm_num) _)
    _ = _ := mul_one _

/-- **Rank-free Frobenius bound of the executed Muon direction** (any shape, entries, step count, eps ≥ 0): its squared
    Frobenius norm is at most `Ops.nsA`^(2 steps). -/
theorem orthogonalise_frobenius_le_pow {m n : ℕ} (steps : ℕ) (eps : ℝ) (heps : 0 ≤ eps) (g : Fin m → Fin n → ℝ) :
    ∑ i, ∑ j, Ops.orthogonalise steps eps g i j ^ 2 ≤ (Ops.nsA : ℝ) ^ (2 * steps) := by
  have hXF := RankCap.normalised_frobenius_le eps heps g
  have h := Ops.orthogonalise_eq (m := m) (n := n) steps eps g
  by_cases hmn : n < m
  · rw [if_pos hmn] at h
    have e : ∑ i, ∑ j, Ops.orthogonalise steps eps g i j ^ 2
        = ∑ i, ∑ j, (((Ops.nsStepMatrix Ops.nsA Ops.nsB Ops.nsC)^[steps] (RankCap.normalised eps g)ᵀ)ᵀ) i j ^ 2 := by
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      have := congrFun (congrFun h i) j
      simp only [Matrix.of_apply] at this
      rw [this]; rfl
    rw [e, RankCap.frob_transpose]
    exact nsIter_frobenius_le_pow _ (by rw [RankCap.frob_transpose]; exact hXF) steps
  · rw [if_neg hmn] at h
    have e : ∑ i, ∑ j, Ops.orthogonalise steps eps g i j ^ 2
        = ∑ i, ∑ j, (((Ops.nsStepMatrix Ops.nsA Ops.nsB Ops.nsC)^[steps] (RankCap.normalised eps g)) i j) ^ 2 := by
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      have := congrFun (congrFun h i) j
      simp only [Matrix.of_apply] at this
      rw [this]; rfl
    rw [e]
    exact nsIter_frobenius_le_pow _ hXF steps

end TensorEngine.Rules.Actions
