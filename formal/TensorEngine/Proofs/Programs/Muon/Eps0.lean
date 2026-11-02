/- Muon at ε0 = 0: the executed update of one step on a rank-one gradient is 0-homogeneous (Newton–Schulz after the
   Frobenius normalisation), so nothing makes it small when the gradient vanishes.

   * `coreIter_one_eps0`: the 1 × 1 core of `Core.lean` at ε0 = 0 is s_ks (√(pq))⁻¹, s_ks = `nsPoly^[ks] 1`;
   * `muon_eps0_one_step` (A1): with μ = 0, act = id, act' = 1 and a frozen U, v (η = 0), the executed output after one
     Muon step at ε0 = 0 is f_0 − λ s_ks sign(ℓ'(f_0)) √(V H) with V = ‖v‖²/n and H = ‖U_·0‖²/n, for every weight
     value and every width. -/
import TensorEngine.Proofs.NetLaw.Muon
import TensorEngine.Proofs.UpdatesBasic

open Finset Matrix

noncomputable section

namespace TensorEngine.Programs.GenX.Muon

/-- One Newton–Schulz step on a 1 × 1 core R = (r) is r (a + b S + c S²) with S = r² q p. -/
lemma nsCore_one (a b c : ℝ) (P Q R : Matrix (Fin 1) (Fin 1) ℝ) :
    nsCore a b c P Q R = Matrix.of fun _ _ => R 0 0 * (a + b * (R 0 0 ^ 2 * Q 0 0 * P 0 0)
      + c * (R 0 0 ^ 2 * Q 0 0 * P 0 0) ^ 2) := by
  ext i j
  fin_cases i
  fin_cases j
  simp [nsCore, Matrix.mul_apply]
  ring

/-- **The 1 × 1 core at ε0 = 0**: R = s_ks (√(pq))⁻¹ for p, q ≥ 0 (0 when pq = 0: division by 0 reads as 0). -/
lemma coreIter_one_eps0 (ks : ℕ) (P Q : Matrix (Fin 1) (Fin 1) ℝ) (hP : 0 ≤ P 0 0) (hQ : 0 ≤ Q 0 0) :
    coreIter ks (nzExec 0) P Q 1
      = Matrix.of fun _ _ => Updates.nsPoly^[ks] 1 * (Real.sqrt (P 0 0 * Q 0 0))⁻¹ := by
  set r0 := (Real.sqrt (P 0 0 * Q 0 0))⁻¹ with hr0
  have hτ : gramTr P Q 1 = P 0 0 * Q 0 0 := by
    simp [gramTr, Matrix.trace, Matrix.mul_apply]
  have hone : r0 = 0 ∨ r0 ^ 2 * (Q 0 0 * P 0 0) = 1 := by
    by_cases h : P 0 0 * Q 0 0 = 0
    · left
      rw [hr0, h, Real.sqrt_zero, _root_.inv_zero]
    · right
      have hpos : 0 < P 0 0 * Q 0 0 := lt_of_le_of_ne (mul_nonneg hP hQ) (Ne.symm h)
      rw [hr0, inv_pow, Real.sq_sqrt hpos.le, mul_comm (Q 0 0)]
      exact inv_mul_cancel₀ hpos.ne'
  have hstart : nzExec 0 (gramTr P Q 1) • (1 : Matrix (Fin 1) (Fin 1) ℝ) = Matrix.of fun _ _ => r0 := by
    ext i j
    fin_cases i
    fin_cases j
    simp [nzExec, hτ, hr0]
  unfold coreIter
  rw [hstart]
  suffices h : ∀ k : ℕ, (nsCore Ops.nsA Ops.nsB Ops.nsC P Q)^[k] (Matrix.of fun _ _ => r0)
      = Matrix.of fun _ _ => Updates.nsPoly^[k] 1 * r0 from h ks
  intro k
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Function.iterate_succ_apply', ih, nsCore_one, Function.iterate_succ_apply']
    simp only [Matrix.of_apply]
    rcases hone with h | h
    · simp [h]
    · have hS : (Updates.nsPoly^[k] 1 * r0) ^ 2 * Q 0 0 * P 0 0 = (Updates.nsPoly^[k] 1) ^ 2 := by
        linear_combination (Updates.nsPoly^[k] 1) ^ 2 * h
      rw [hS]
      congr 2
      unfold Updates.nsPoly Ops.nsA Ops.nsB Ops.nsC
      ring_nf

/-- The scalar identity behind A1: λ ρ H d V with ρ = s (√(d² V H))⁻¹ is λ s sign(d) √(V H). -/
lemma eps0_algebra (lam s d V H : ℝ) (hV : 0 ≤ V) (hH : 0 ≤ H) :
    lam * (s * (Real.sqrt (d ^ 2 * V * H))⁻¹) * H * d * V = lam * s * Real.sign d * Real.sqrt (V * H) := by
  set w := Real.sqrt (V * H) with hwdef
  have hw0 : 0 ≤ w := Real.sqrt_nonneg _
  have hww : w ^ 2 = V * H := Real.sq_sqrt (mul_nonneg hV hH)
  have hr : Real.sqrt (d ^ 2 * V * H) = |d| * w := by
    rw [mul_assoc, Real.sqrt_mul (sq_nonneg d), Real.sqrt_sq_eq_abs]
  rw [hr]
  rcases hw0.eq_or_lt with hw | hw
  · simp [← hw]
  have hw' : w ≠ 0 := hw.ne'
  rcases lt_trichotomy d 0 with hd | rfl | hd
  · have hd' : d ≠ 0 := hd.ne
    rw [abs_of_neg hd, Real.sign_of_neg hd]
    field_simp
    linear_combination (lam * s) * hww
  · simp
  · have hd' : d ≠ 0 := hd.ne'
    rw [abs_of_pos hd, Real.sign_of_pos hd]
    field_simp
    linear_combination (-lam * s) * hww

/-- **A1: the exact one-step formula at ε0 = 0**, every θ (the sign and the division by 0 read 0 where ℓ'(f_0) V H = 0;
    for ℓ' = |·|, −|·| the sign is ±1 off f_0 = 0, `muOut1_limit`). -/
theorem muon_eps0_one_step (dl : ℝ → ℝ) (ks : ℕ) (lam : ℝ) {n : ℕ} (hn : 0 < n)
    (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) :
    netOut id (muRun 0 ks id (fun _ => 1) dl 0 lam 0 θ 1).2.1 (muRun 0 ks id (fun _ => 1) dl 0 lam 0 θ 1).1
        (muRun 0 ks id (fun _ => 1) dl 0 lam 0 θ 1).2.2.1 ![1, 0]
      = netOut id θ.2.1 θ.1 θ.2.2 ![1, 0]
        - lam * Updates.nsPoly^[ks] 1 * Real.sign (dl (netOut id θ.2.1 θ.1 θ.2.2 ![1, 0]))
          * Real.sqrt ((∑ i, θ.2.2 i ^ 2) / n * ((∑ i, θ.1 i 0 ^ 2) / n)) := by
  obtain ⟨U, W, v⟩ := θ
  have hU : (muRun 0 ks id (fun _ => 1) dl 0 lam 0 (U, W, v) 1).1 = U := by
    funext i j
    simp [muRun, netStepU]
  have hv : (muRun 0 ks id (fun _ => 1) dl 0 lam 0 (U, W, v) 1).2.2.1 = v := by
    funext i
    simp [muRun, netStepV]
  rw [hU, hv]
  simp only [muRun, muonStep, zero_mul, zero_add, add_zero]
  have hsq : Real.sqrt n ≠ 0 := (Real.sqrt_pos.2 (by exact_mod_cast hn)).ne'
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hh1 : ∀ l, netH1 U ![1, 0] l = U l 0 := fun l => by simp [netH1_apply, Fin.sum_univ_two]
  set f0 := netOut id W U v ![1, 0] with hf0
  set V := (∑ i, v i ^ 2) / n with hV
  set H := (∑ i, U i 0 ^ 2) / n with hH
  set A : Matrix (Fin n) (Fin 1) ℝ := Matrix.of fun i _ => dl f0 * v i with hA
  set B : Matrix (Fin n) (Fin 1) ℝ := Matrix.of fun j _ => U j 0 with hB
  have hG : (fun i' j' => netGradW id (fun _ => 1) dl W U v ![1, 0] i' j')
      = Matrix.of.symm ((1 / (n * Real.sqrt n)) • (A * (1 : Matrix (Fin 1) (Fin 1) ℝ) * Bᵀ)) := by
    funext i j
    simp [netGradW, netDelta2, hh1, hA, hB, Matrix.mul_apply]
    ring
  have hp : gramN A A 0 0 = dl f0 ^ 2 * V := by
    simp only [gramN, hA, Matrix.smul_apply, Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply,
      smul_eq_mul]
    rw [show ∑ i, dl f0 * v i * (dl f0 * v i) = dl f0 ^ 2 * ∑ i, v i ^ 2 by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => by ring, hV]
    field_simp
  have hq : gramN B B 0 0 = H := by
    simp only [gramN, hB, Matrix.smul_apply, Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply,
      smul_eq_mul, hH]
    rw [one_div_mul_eq_div]
    simp only [sq]
  have hp0 : 0 ≤ gramN A A 0 0 := by
    rw [hp]
    positivity
  have hq0 : 0 ≤ gramN B B 0 0 := by
    rw [hq]
    positivity
  have hR := coreIter_one_eps0 ks (gramN A A) (gramN B B) hp0 hq0
  rw [hG]
  have hO := orthogonalise_core hn ks 0 A B 1
  rw [hp, hq] at hR
  rw [hR] at hO
  set ρ := Updates.nsPoly^[ks] 1 * (Real.sqrt (dl f0 ^ 2 * V * H))⁻¹ with hρ
  have hOij : ∀ i j, Ops.orthogonalise ks (0 / Real.sqrt n)
      (Matrix.of.symm ((1 / (n * Real.sqrt n)) • (A * (1 : Matrix (Fin 1) (Fin 1) ℝ) * Bᵀ))) i j
      = 1 / n * ρ * (dl f0 * v i) * U j 0 := by
    intro i j
    have := congrFun (congrFun hO i) j
    simp only [Matrix.of_apply] at this
    rw [this]
    simp only [Matrix.mul_apply, Fin.sum_univ_one, Matrix.smul_apply, smul_eq_mul, Matrix.of_apply,
      Matrix.transpose_apply, hA, hB]
    ring
  have hrow : ∀ i, netH2 id (fun i j => W i j - lam * Real.sqrt n *
      Ops.orthogonalise ks (0 / Real.sqrt n)
        (Matrix.of.symm ((1 / (n * Real.sqrt n)) • (A * (1 : Matrix (Fin 1) (Fin 1) ℝ) * Bᵀ))) i j) U ![1, 0] i
      = netH2 id W U ![1, 0] i - lam * (ρ * H * (dl f0 * v i)) := by
    intro i
    simp only [netH2_apply, hh1, hOij, id, sub_mul, Finset.sum_sub_distrib]
    rw [show ∑ x, lam * Real.sqrt n * (1 / n * ρ * (dl f0 * v i) * U x 0) * U x 0
        = lam * Real.sqrt n * (1 / n * ρ * (dl f0 * v i)) * ∑ x, U x 0 ^ 2 by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun x _ => by ring, hH]
    field_simp
  have key : netOut id (fun i j => W i j - lam * Real.sqrt n * Ops.orthogonalise ks (0 / Real.sqrt n)
      (Matrix.of.symm ((1 / (n * Real.sqrt n)) • (A * (1 : Matrix (Fin 1) (Fin 1) ℝ) * Bᵀ))) i j) U v ![1, 0]
      = f0 - lam * ρ * H * dl f0 * V := by
    have hf0' : f0 = (∑ i, v i * netH2 id W U ![1, 0] i) * (1 / (n : ℝ)) := by
      rw [hf0, netOut_apply]
      rfl
    rw [netOut_apply]
    simp only [id, hrow]
    rw [show ∑ i, v i * (netH2 id W U ![1, 0] i - lam * (ρ * H * (dl f0 * v i)))
        = ∑ i, v i * netH2 id W U ![1, 0] i - lam * ρ * H * dl f0 * ∑ i, v i ^ 2 by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring, hV]
    linear_combination (-1 : ℝ) * hf0'
  rw [key, hρ, mul_assoc lam, mul_assoc lam]
  have := eps0_algebra lam (Updates.nsPoly^[ks] 1) (dl f0) V H (by positivity) (by positivity)
  rw [sub_right_inj]
  linear_combination this

end TensorEngine.Programs.GenX.Muon
