/- Non-vacuity witness with a NONZERO training history, part 6 (Muon): the Muon history is nonzero and the earlier
   matrices' steps depend on the readout's init, as for Adam (WitnessHist5), at the same two single-entry draws.
   The nonzero step comes from the Newton-Schulz spectral identity (`newton_schulz_spectral_identity_holds`): at the
   single-entry draw every gradient matrix is a positive multiple of e_0 e_0^T, whose executed `Ops.orthogonalise` has
   entry p^k(r) > 0 (r = σ / (σ + ε) ∈ (0, 1]) at (0, 0), by `Updates.nsPoly_iterate`. -/
import TensorEngine.Proofs.TrainedRules.WitnessHist5

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained.Witness

open Exp Claims TensorEngine.Rules

/-- The Newton-Schulz direction of a positive single-entry matrix has a positive (0, 0) entry. -/
theorem orthogonalise_single_pos {m n : ℕ} (hm : 0 < m) (hn : 0 < n) (ks : ℕ) (eps : ℝ) (heps : 0 ≤ eps)
    (σ : ℝ) (hσ : 0 < σ) :
    0 < Ops.orthogonalise ks eps (fun (i : Fin m) (j : Fin n) => if i.val = 0 ∧ j.val = 0 then σ else 0)
      ⟨0, hm⟩ ⟨0, hn⟩ := by
  let U : Matrix (Fin m) (Fin 1) ℝ := Matrix.of fun i _ => if i.val = 0 then 1 else 0
  let V : Matrix (Fin n) (Fin 1) ℝ := Matrix.of fun j _ => if j.val = 0 then 1 else 0
  have hU : U.transpose * U = 1 := by
    ext a b
    obtain rfl : a = b := Subsingleton.elim _ _
    rw [Matrix.one_apply_eq, Matrix.mul_apply, Finset.sum_eq_single (⟨0, hm⟩ : Fin m)]
    · simp [U]
    · intro i _ hi
      have : i.val ≠ 0 := fun h => hi (Fin.ext h)
      simp [U, this]
    · intro h; exact absurd (Finset.mem_univ _) h
  have hV : V.transpose * V = 1 := by
    ext a b
    obtain rfl : a = b := Subsingleton.elim _ _
    rw [Matrix.one_apply_eq, Matrix.mul_apply, Finset.sum_eq_single (⟨0, hn⟩ : Fin n)]
    · simp [V]
    · intro i _ hi
      have : i.val ≠ 0 := fun h => hi (Fin.ext h)
      simp [V, this]
    · intro h; exact absurd (Finset.mem_univ _) h
  have key := TensorEngine.newton_schulz_spectral_identity_holds m n 1 ks eps U (fun _ => σ) V hU hV
  have hg : Matrix.of.symm (U * Matrix.diagonal (fun _ : Fin 1 => σ) * V.transpose)
      = fun (i : Fin m) (j : Fin n) => if i.val = 0 ∧ j.val = 0 then σ else 0 := by
    funext i j
    by_cases hi : i.val = 0 <;> by_cases hj : j.val = 0 <;>
      simp [Matrix.mul_apply, Matrix.diagonal_apply, U, V, hi, hj]
  rw [hg] at key
  have h00 := congrArg (fun M : Matrix (Fin m) (Fin n) ℝ => M ⟨0, hm⟩ ⟨0, hn⟩) key
  have e : (U * Matrix.diagonal (fun _ : Fin 1 => (fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5)^[ks]
      (σ / (Real.sqrt (∑ k' : Fin 1, σ ^ 2) + eps))) * V.transpose) ⟨0, hm⟩ ⟨0, hn⟩
      = (fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5)^[ks] (σ / (Real.sqrt (∑ k' : Fin 1, σ ^ 2) + eps)) := by
    simp [Matrix.mul_apply, Matrix.diagonal_apply, U, V]
  rw [e] at h00
  have h1 : Matrix.of (Ops.orthogonalise ks eps fun (i : Fin m) (j : Fin n) => if i.val = 0 ∧ j.val = 0 then σ else 0)
      ⟨0, hm⟩ ⟨0, hn⟩ = Ops.orthogonalise ks eps (fun (i : Fin m) (j : Fin n) => if i.val = 0 ∧ j.val = 0 then σ else 0)
      ⟨0, hm⟩ ⟨0, hn⟩ := rfl
  rw [← h1, h00]
  have hs : Real.sqrt (∑ k' : Fin 1, σ ^ 2) = σ := by simp [Real.sqrt_sq hσ.le]
  rw [hs]
  have hr0 : 0 < σ / (σ + eps) := div_pos hσ (by linarith)
  have hr1 : σ / (σ + eps) ≤ 121 / 100 := by
    rw [div_le_iff₀ (by linarith)]; nlinarith
  have hP : (fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5) = Updates.nsPoly := rfl
  rw [hP]
  obtain ⟨hlo, -⟩ := Updates.nsPoly_iterate hr0.le hr1 ks
  exact lt_of_lt_of_le (lt_min (by positivity) (by norm_num)) hlo

/-! ### the single-entry gradient matrices -/

theorem d0_val {N : ℝ} (j : Fin (d0 N)) : j.val = 0 := by
  have := j.isLt
  simp only [d0] at this
  omega

theorem n3_val {N : ℝ} (j : Fin (n3 N)) : j.val = 0 := by
  have := j.isLt
  simp only [n3] at this
  omega

theorem grad1_pt_full (N a : ℝ) (hN : 0 < N) (i : Fin (n1 N)) (j : Fin (d0 N)) :
    grad1 N (pt N a) i j = if i.val = 0 ∧ j.val = 0 then a * (N ^ (-1 : ℝ) * N ^ (-(1 / 2 : ℝ))) else 0 := by
  simp [grad1, del1_pt N a hN, d0_val j, net]

theorem grad2_pt_full (N a : ℝ) (hN : 0 < N) (j : Fin (n2 N)) (k : Fin (n1 N)) :
    grad2 N (pt N a) j k = if j.val = 0 ∧ k.val = 0 then a * N ^ (-1 : ℝ) else 0 := by
  by_cases hj : j.val = 0 <;> by_cases hk : k.val = 0 <;> simp [grad2, del2_pt N a hN, h1_pt, hj, hk]

theorem grad3_pt_full (N a : ℝ) (hN : 0 < N) (i : Fin (n3 N)) (k : Fin (n2 N)) :
    grad3 N (pt N a) i k = if i.val = 0 ∧ k.val = 0 then N ^ (-(1 / 2 : ℝ)) else 0 := by
  by_cases hk : k.val = 0 <;> simp [grad3, h2_pt N a hN, hk, n3_val i]

/-! ### the Muon steps at the two draws -/

section Steps

variable {ks : ℕ} {eps : ℝ → ℝ} (heps : ∀ N, 0 ≤ eps N) {t : ℕ} (c : ℝ)

theorem mW1_eq (N : ℝ) (ω : Om N) (i : Fin (n1 N)) (j : Fin (d0 N)) :
    (histMuonE ks eps t c).L1.ΔW N ω i j
      = -(c * Real.sqrt N) * Ops.orthogonalise ks (eps N) (fun i j => grad1 N ω i j) i j := rfl

theorem mW2_eq (N : ℝ) (ω : Om N) (i : Fin (n2 N)) (j : Fin (n1 N)) :
    (histMuonE ks eps t c).L2.ΔW N ω i j = -c * Ops.orthogonalise ks (eps N) (fun i j => grad2 N ω i j) i j := rfl

theorem mW3_eq (N : ℝ) (ω : Om N) (i : Fin (n3 N)) (j : Fin (n2 N)) :
    (histMuonE ks eps t c).L3.ΔW N ω i j
      = -(c / Real.sqrt N) * Ops.orthogonalise ks (eps N) (fun i j => grad3 N ω i j) i j := rfl

include heps

/-- **The Muon history is nonzero and the earlier matrices' steps depend on the readout's init**: as
    `histAdamE_nonzero`, for the plain-Muon witness (for c ≠ 0). -/
theorem histMuonE_nonzero (hc : c ≠ 0) (N : ℝ) (hN : 1 ≤ N) : StepsNonzero (histMuonE ks eps t c) N := by
  have hN0 : 0 < N := by linarith
  have hp1 : 0 < N ^ (-1 : ℝ) := Real.rpow_pos_of_pos hN0 _
  have hp2 : 0 < N ^ (-(1 / 2 : ℝ)) := Real.rpow_pos_of_pos hN0 _
  have hsq : 0 < Real.sqrt N := Real.sqrt_pos.2 hN0
  have hs1 : 0 < 1 * (N ^ (-1 : ℝ) * N ^ (-(1 / 2 : ℝ))) := by positivity
  have hs2 : 0 < 1 * N ^ (-1 : ℝ) := by positivity
  unfold StepsNonzero
  refine ⟨pt N 1, pt N 0, pt_mem_event N 1 (by norm_num), pt_mem_event N 0 (by norm_num), fun _ _ => rfl,
    fun _ _ => rfl, ?_, ?_, ?_⟩
  · intro i j hi hj
    obtain rfl : i = ⟨0, Nat.succ_pos _⟩ := Fin.ext hi
    obtain rfl : j = ⟨0, Nat.one_pos⟩ := Fin.ext hj
    refine ⟨?_, ?_⟩
    · rw [mW1_eq]
      have hg : (fun i j => grad1 N (pt N 1) i j) = fun (i : Fin (n1 N)) (j : Fin (d0 N)) =>
          if i.val = 0 ∧ j.val = 0 then 1 * (N ^ (-1 : ℝ) * N ^ (-(1 / 2 : ℝ))) else 0 := funext fun i =>
        funext fun j => grad1_pt_full N 1 hN0 i j
      rw [hg]
      exact mul_ne_zero (neg_ne_zero.2 (mul_ne_zero hc hsq.ne'))
        (orthogonalise_single_pos (Nat.succ_pos _) Nat.one_pos ks (eps N) (heps N) _ hs1).ne'
    · rw [mW1_eq]
      have hg : (fun i j => grad1 N (pt N 0) i j) = fun (i : Fin (n1 N)) (j : Fin (d0 N)) => (0 : ℝ) :=
        funext fun i => funext fun j => by rw [grad1_pt_full N 0 hN0 i j]; simp
      rw [hg, orthogonalise_zero]; simp
  · intro i j hi hj
    obtain rfl : i = ⟨0, Nat.succ_pos _⟩ := Fin.ext hi
    obtain rfl : j = ⟨0, Nat.succ_pos _⟩ := Fin.ext hj
    refine ⟨?_, ?_⟩
    · rw [mW2_eq]
      have hg : (fun i j => grad2 N (pt N 1) i j) = fun (i : Fin (n2 N)) (j : Fin (n1 N)) =>
          if i.val = 0 ∧ j.val = 0 then 1 * N ^ (-1 : ℝ) else 0 := funext fun i =>
        funext fun j => grad2_pt_full N 1 hN0 i j
      rw [hg]
      exact mul_ne_zero (neg_ne_zero.2 hc)
        (orthogonalise_single_pos (Nat.succ_pos _) (Nat.succ_pos _) ks (eps N) (heps N) _ hs2).ne'
    · rw [mW2_eq]
      have hg : (fun i j => grad2 N (pt N 0) i j) = fun (i : Fin (n2 N)) (j : Fin (n1 N)) => (0 : ℝ) :=
        funext fun i => funext fun j => by rw [grad2_pt_full N 0 hN0 i j]; simp
      rw [hg, orthogonalise_zero]; simp
  · intro i j hi hj
    obtain rfl : i = ⟨0, Nat.one_pos⟩ := Fin.ext hi
    obtain rfl : j = ⟨0, Nat.succ_pos _⟩ := Fin.ext hj
    rw [mW3_eq]
    have hg : (fun i j => grad3 N (pt N 1) i j) = fun (i : Fin (n3 N)) (j : Fin (n2 N)) =>
        if i.val = 0 ∧ j.val = 0 then N ^ (-(1 / 2 : ℝ)) else 0 := funext fun i =>
      funext fun j => grad3_pt_full N 1 hN0 i j
    rw [hg]
    exact mul_ne_zero (neg_ne_zero.2 (div_ne_zero hc hsq.ne'))
      (orthogonalise_single_pos Nat.one_pos (Nat.succ_pos _) ks (eps N) (heps N) _ hp2).ne'

end Steps

end TensorEngine.Rules.Trained.Witness
