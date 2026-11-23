/- Proofs of the Capture claims (`tensor_engine/claims/capture.py`): Muon's input capture.
   `capture_frame` reuses the Gram iteration of `UpdateActions/NewtonSchulz.lean`: the k-th Newton-Schulz iterate of the
   normalised input X has Gram V diag(φ^k(d)) Vᵀ, and the growth bound `Updates.nsPoly_iterate_growth` gives
   (17/25)² d ≤ φ^k(d) ≤ (121/100)² on [0, 1]. -/
import TensorEngine.Generated.Capture
import TensorEngine.Proofs.UpdateActions.NewtonSchulz

set_option linter.unusedSimpArgs false

open Matrix Finset

namespace TensorEngine

namespace Capture

open Rules.Actions

noncomputable def positionMean {N n : ℕ} (x : Fin N → Fin n → ℝ) : Fin n → ℝ :=
  fun l => (N : ℝ)⁻¹ * ∑ j, x j l

noncomputable def cotangentMean {m N : ℕ} (y : Fin N → Fin m → ℝ) : Fin m → ℝ :=
  fun i => (N : ℝ)⁻¹ * ∑ j, y j i

noncomputable def centeredRemainder {m n N : ℕ} (k : ℝ) (y : Fin N → Fin m → ℝ)
    (x : Fin N → Fin n → ℝ) : Matrix (Fin m) (Fin n) ℝ :=
  fun i l => k * ∑ j, y j i * (x j l - positionMean x l)

theorem linear_mean_decomposition_identity_holds : linear_mean_decomposition_identity := by
  intro m n N hN k y x i l
  have hn : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hN)
  have hb : (N : ℝ) * cotangentMean y i = ∑ j, y j i := by
    simp [cotangentMean, hn]
  change Ops.linearWeightVjp k y x i l =
    (N : ℝ) * k * cotangentMean y i * positionMean x l + centeredRemainder k y x i l
  simp only [Ops.linearWeightVjp_apply, centeredRemainder]
  have h : ∑ j, y j i * x j l =
      (∑ j, y j i) * positionMean x l + ∑ j, y j i * (x j l - positionMean x l) := by
    rw [Finset.sum_mul]
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro j _
    ring
  rw [h]
  rw [← hb]
  ring

/-- The eigenvalue map of k Newton-Schulz steps keeps at least (17/25)² of every Gram eigenvalue in [0, 1]. -/
theorem phi_iterate_ge {d : ℝ} (h0 : 0 ≤ d) (h1 : d ≤ 1) (k : ℕ) : (17 / 25) ^ 2 * d ≤ phi^[k] d := by
  have hs0 : 0 ≤ Real.sqrt d := Real.sqrt_nonneg _
  have hs1 : Real.sqrt d ≤ 1 := by rw [Real.sqrt_le_one]; exact h1
  have key : ∀ k : ℕ, phi^[k] d = (Updates.nsPoly^[k] (Real.sqrt d)) ^ 2 := by
    intro k
    induction k with
    | zero => simp [Real.sq_sqrt h0]
    | succ k ih =>
      rw [Function.iterate_succ_apply', Function.iterate_succ_apply', ih, ← phi_eq_sq]
  obtain ⟨hlo, -⟩ := Updates.nsPoly_iterate_growth hs0 (by linarith) k
  have hk : (1 : ℝ) ≤ (321 / 100) ^ k := one_le_pow₀ (by norm_num)
  have hge : 17 / 25 * Real.sqrt d ≤ Updates.nsPoly^[k] (Real.sqrt d) :=
    le_trans (le_min (by nlinarith) (by nlinarith)) hlo
  rw [key]
  calc (17 / 25) ^ 2 * d = (17 / 25 * Real.sqrt d) ^ 2 := by rw [mul_pow, Real.sq_sqrt h0]
    _ ≤ _ := pow_le_pow_left₀ (by positivity) hge 2

/-- A matrix of Frobenius norm at most 1 has a Gram diagonalised by an orthogonal V with eigenvalues in [0, 1]. -/
theorem gram_unit {p q : ℕ} (X : Matrix (Fin p) (Fin q) ℝ) (hF : ∑ i, ∑ j, X i j ^ 2 ≤ 1) :
    ∃ (V : Matrix (Fin q) (Fin q) ℝ) (d : Fin q → ℝ), Vᵀ * V = 1 ∧ Xᵀ * X = V * diagonal d * Vᵀ ∧
      ∀ j, 0 ≤ d j ∧ d j ≤ 1 := by
  obtain ⟨V, d, hV, hB⟩ := exists_orth_diag (Xᵀ * X) (by simp)
  refine ⟨V, d, hV, hB, fun j => ?_⟩
  set u : Fin q → ℝ := V *ᵥ Pi.single j 1 with hu
  have hw : Vᵀ *ᵥ u = Pi.single j 1 := by
    rw [hu, Matrix.mulVec_mulVec, hV, Matrix.one_mulVec]
  have hq : u ⬝ᵥ ((Xᵀ * X) *ᵥ u) = d j := by
    rw [hB, quad_orth_diag hV, hw]
    simp [Pi.single_apply]
  have huu : u ⬝ᵥ u = 1 := by
    rw [← dot_orth hV u, hw]; simp
  have h1 := opBound_frobenius (fun i j => X i j) u
  rw [sq_sum_eq_gram] at h1
  have h0 : 0 ≤ ∑ i, (∑ l, X i l * u l) ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  rw [sq_sum_eq_gram] at h0
  rw [hq] at h0 h1
  rw [show ∑ l, u l ^ 2 = u ⬝ᵥ u by simp [dotProduct, sq], huu] at h1
  exact ⟨h0, by linarith⟩

/-- **Rule A's operator inequality for the executed Muon direction**: ‖U u‖² ≥ (17/25)² ‖g u‖² / (‖g‖_F + eps)². -/
theorem orthogonalise_quad_ge {m n : ℕ} (k : ℕ) (eps : ℝ) (heps : 0 ≤ eps) (g : Fin m → Fin n → ℝ)
    (u : Fin n → ℝ) :
    (17 / 25) ^ 2 * (∑ i, (∑ l, g i l * u l) ^ 2) / (Real.sqrt (∑ i, ∑ l, g i l ^ 2) + eps) ^ 2
      ≤ ∑ i, (∑ l, Ops.orthogonalise k eps g i l * u l) ^ 2 := by
  set F : ℝ := Real.sqrt (∑ i, ∑ j, g i j ^ 2) with hFdef
  set X : Matrix (Fin m) (Fin n) ℝ := (F + eps)⁻¹ • Matrix.of g with hX
  have hF0 : 0 ≤ F := Real.sqrt_nonneg _
  have hFsq : F ^ 2 = ∑ i, ∑ j, g i j ^ 2 :=
    Real.sq_sqrt (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have hXF : ∑ i, ∑ j, X i j ^ 2 ≤ 1 := by
    have e : ∑ i, ∑ j, X i j ^ 2 = (F + eps)⁻¹ ^ 2 * F ^ 2 := by
      rw [hFsq, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      simp [hX, mul_pow]
    rw [e, ← mul_pow]
    rcases eq_or_lt_of_le (add_nonneg hF0 heps) with h | h
    · rw [← h]; simp
    · have : (F + eps)⁻¹ * F ≤ 1 := by
        rw [inv_mul_le_iff₀ h]; linarith
      exact pow_le_one₀ (mul_nonneg (inv_nonneg.2 h.le) hF0) this
  have hout : Matrix.of (Ops.orthogonalise k eps g) = (Ops.nsStepMatrix Ops.nsA Ops.nsB Ops.nsC)^[k] X := by
    rw [Ops.orthogonalise_eq]
    split_ifs with h
    · rw [← nsStepMatrix_iterate_transpose, Matrix.transpose_transpose]
    · rfl
  obtain ⟨V, d, hV, hB, hd⟩ := gram_unit X hXF
  have hU : ∑ i, (∑ l, Ops.orthogonalise k eps g i l * u l) ^ 2
      = ∑ l, phi^[k] (d l) * (Vᵀ *ᵥ u) l ^ 2 := by
    have := sq_sum_eq_gram ((Ops.nsStepMatrix Ops.nsA Ops.nsB Ops.nsC)^[k] X) u
    rw [← hout] at this
    rw [show (∑ i, (∑ l, Ops.orthogonalise k eps g i l * u l) ^ 2)
        = ∑ i, (∑ l, Matrix.of (Ops.orthogonalise k eps g) i l * u l) ^ 2 from rfl, this, hout,
      nsIter_gram X d hV hB k, quad_orth_diag hV]
  have hXu : ∑ i, (∑ l, X i l * u l) ^ 2 = ∑ l, d l * (Vᵀ *ᵥ u) l ^ 2 := by
    rw [sq_sum_eq_gram, hB, quad_orth_diag hV]
  have hscale : ∑ i, (∑ l, X i l * u l) ^ 2 = (F + eps)⁻¹ ^ 2 * ∑ i, (∑ l, g i l * u l) ^ 2 := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← mul_pow, Finset.mul_sum]
    congr 1
    refine Finset.sum_congr rfl fun l _ => ?_
    simp [hX, mul_assoc]
  calc (17 / 25) ^ 2 * (∑ i, (∑ l, g i l * u l) ^ 2) / (F + eps) ^ 2
      = (17 / 25) ^ 2 * ∑ i, (∑ l, X i l * u l) ^ 2 := by
        rw [hscale, div_eq_mul_inv, inv_pow]; ring
    _ = ∑ l, (17 / 25) ^ 2 * d l * (Vᵀ *ᵥ u) l ^ 2 := by
        rw [hXu, Finset.mul_sum]; exact Finset.sum_congr rfl fun l _ => by ring
    _ ≤ ∑ l, phi^[k] (d l) * (Vᵀ *ᵥ u) l ^ 2 :=
        Finset.sum_le_sum fun l _ =>
          mul_le_mul_of_nonneg_right (phi_iterate_ge (hd l).1 (hd l).2 k) (sq_nonneg _)
    _ = _ := hU.symm


/-- The quintic's factor on a Gram eigenvalue, a + b t + c t² (no real root). -/
noncomputable def stepFactor (t : ℝ) : ℝ := 3.4445 + -4.7750 * t + 2.0315 * t ^ 2

theorem stepFactor_pos (t : ℝ) : 0 < stepFactor t := by
  unfold stepFactor; nlinarith [sq_nonneg (t - 1.175)]

/-- The right factor of the k-th iterate on a Gram eigenvalue d: U = X V diag(ψ_k(d)) Vᵀ. -/
noncomputable def psi : ℕ → ℝ → ℝ
  | 0, _ => 1
  | k + 1, d => psi k d * stepFactor (phi^[k] d)

theorem phi_iterate_eq (d : ℝ) (k : ℕ) : phi^[k] d = d * psi k d ^ 2 := by
  induction k with
  | zero => simp [psi]
  | succ k ih =>
    rw [Function.iterate_succ_apply']
    show phi (phi^[k] d) = d * (psi k d * stepFactor (phi^[k] d)) ^ 2
    rw [ih]; unfold phi stepFactor; ring

theorem psi_nonneg (d : ℝ) (k : ℕ) : 0 ≤ psi k d := by
  induction k with
  | zero => simp [psi]
  | succ k ih => exact mul_nonneg ih (stepFactor_pos _).le

/-- The k-th Newton-Schulz iterate is X times a function of its Gram. -/
theorem nsIter_mul {p q : ℕ} (X : Matrix (Fin p) (Fin q) ℝ) {V : Matrix (Fin q) (Fin q) ℝ} (d : Fin q → ℝ)
    (hV : Vᵀ * V = 1) (hX : Xᵀ * X = V * diagonal d * Vᵀ) (k : ℕ) :
    (Ops.nsStepMatrix Ops.nsA Ops.nsB Ops.nsC)^[k] X = X * (V * diagonal (fun j => psi k (d j)) * Vᵀ) := by
  have hV' : V * Vᵀ = 1 := mul_eq_one_comm.1 hV
  induction k with
  | zero =>
    simp only [Function.iterate_zero, id, psi]
    rw [diagonal_one, Matrix.mul_one, hV', Matrix.mul_one]
  | succ k ih =>
    rw [Function.iterate_succ_apply', nsStepMatrix_eq_mul, nsIter_gram X d hV hX k, ih]
    have h1 : (1 : Matrix (Fin q) (Fin q) ℝ) = V * diagonal (fun _ => (1 : ℝ)) * Vᵀ := by
      rw [diagonal_one, Matrix.mul_one, hV']
    rw [Updates.svd_mul hV, h1, Updates.svd_smul, Updates.svd_smul, Updates.svd_smul, Updates.svd_add,
      Updates.svd_add, Matrix.mul_assoc, Updates.svd_mul hV]
    congr 3
    funext j
    simp only [psi, stepFactor, Ops.nsA, Ops.nsB, Ops.nsC]
    ring

/-- **Descent of the executed Muon direction**: <g, U> ≥ (17/25) ‖g‖_F² / (‖g‖_F + eps). -/
theorem orthogonalise_descent {m n : ℕ} (k : ℕ) (eps : ℝ) (heps : 0 ≤ eps) (g : Fin m → Fin n → ℝ) :
    17 / 25 * (∑ i, ∑ l, g i l ^ 2) / (Real.sqrt (∑ i, ∑ l, g i l ^ 2) + eps)
      ≤ ∑ i, ∑ l, g i l * Ops.orthogonalise k eps g i l := by
  set F : ℝ := Real.sqrt (∑ i, ∑ j, g i j ^ 2) with hFdef
  set X : Matrix (Fin m) (Fin n) ℝ := (F + eps)⁻¹ • Matrix.of g with hX
  have hF0 : 0 ≤ F := Real.sqrt_nonneg _
  have hFsq : F ^ 2 = ∑ i, ∑ j, g i j ^ 2 :=
    Real.sq_sqrt (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)
  rcases eq_or_lt_of_le (add_nonneg hF0 heps) with h0 | hpos
  · have hg : ∑ i, ∑ j, g i j ^ 2 = 0 := by rw [← hFsq, show F = 0 by linarith]; ring
    have hzero : ∀ i l, g i l = 0 := fun i l => by
      have hi := (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => Finset.sum_nonneg fun j _ => sq_nonneg (g i j))).1
        hg i (Finset.mem_univ _)
      exact pow_eq_zero_iff (n := 2) (by norm_num) |>.1
        ((Finset.sum_eq_zero_iff_of_nonneg (fun j _ => sq_nonneg (g i j))).1 hi l (Finset.mem_univ _))
    simp [hg, hzero]
  have hXF : ∑ i, ∑ j, X i j ^ 2 ≤ 1 := by
    have e : ∑ i, ∑ j, X i j ^ 2 = (F + eps)⁻¹ ^ 2 * F ^ 2 := by
      rw [hFsq, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      simp [hX, mul_pow]
    rw [e, ← mul_pow]
    have : (F + eps)⁻¹ * F ≤ 1 := by rw [inv_mul_le_iff₀ hpos]; linarith
    exact pow_le_one₀ (mul_nonneg (inv_nonneg.2 hpos.le) hF0) this
  have hout : Matrix.of (Ops.orthogonalise k eps g) = (Ops.nsStepMatrix Ops.nsA Ops.nsB Ops.nsC)^[k] X := by
    rw [Ops.orthogonalise_eq]
    split_ifs with h
    · rw [← nsStepMatrix_iterate_transpose, Matrix.transpose_transpose]
    · rfl
  obtain ⟨V, d, hV, hB, hd⟩ := gram_unit X hXF
  -- <X, U> = tr(XᵀX N) = Σ d ψ
  have hinner : ∑ i, ∑ l, X i l * Ops.orthogonalise k eps g i l = ∑ j, d j * psi k (d j) := by
    have hU : ∀ i l, Ops.orthogonalise k eps g i l
        = (X * (V * diagonal (fun j => psi k (d j)) * Vᵀ)) i l := fun i l => by
      rw [← nsIter_mul X d hV hB k, ← hout]; rfl
    simp_rw [hU]
    have htr : ∑ i, ∑ l, X i l * (X * (V * diagonal (fun j => psi k (d j)) * Vᵀ)) i l
        = Matrix.trace (Xᵀ * (X * (V * diagonal (fun j => psi k (d j)) * Vᵀ))) := by
      simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply]
      rw [Finset.sum_comm]
    rw [htr, ← Matrix.mul_assoc, hB, Updates.svd_mul hV, Matrix.trace_mul_comm, ← Matrix.mul_assoc, hV,
      Matrix.one_mul, Matrix.trace_diagonal]
  have hterm : ∀ j, 17 / 25 * d j ≤ d j * psi k (d j) := fun j => by
    have h2 : (17 / 25 * d j) ^ 2 ≤ (d j * psi k (d j)) ^ 2 := by
      have := phi_iterate_ge (hd j).1 (hd j).2 k
      rw [phi_iterate_eq] at this
      nlinarith [(hd j).1]
    have hb : 0 ≤ d j * psi k (d j) := mul_nonneg (hd j).1 (psi_nonneg (d j) k)
    nlinarith [(hd j).1]
  have htrace : ∑ j, d j = (F + eps)⁻¹ ^ 2 * ∑ i, ∑ l, g i l ^ 2 := by
    have : ∑ j, d j = Matrix.trace (Xᵀ * X) := by
      rw [hB, Matrix.trace_mul_comm, ← Matrix.mul_assoc, hV, Matrix.one_mul, Matrix.trace_diagonal]
    rw [this]
    simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply, hX, Matrix.smul_apply,
      Matrix.of_apply, smul_eq_mul]
    rw [Finset.mul_sum, Finset.sum_comm]
    exact Finset.sum_congr rfl fun i _ => by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun l _ => by ring
  have hscale : ∑ i, ∑ l, g i l * Ops.orthogonalise k eps g i l
      = (F + eps) * ∑ i, ∑ l, X i l * Ops.orthogonalise k eps g i l := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun l _ => ?_
    simp only [hX, Matrix.smul_apply, Matrix.of_apply, smul_eq_mul]
    field_simp
  rw [hscale, hinner]
  have hsum : 17 / 25 * ∑ j, d j ≤ ∑ j, d j * psi k (d j) := by
    rw [Finset.mul_sum]; exact Finset.sum_le_sum fun j _ => hterm j
  rw [htrace] at hsum
  calc 17 / 25 * (∑ i, ∑ l, g i l ^ 2) / (F + eps)
      = (F + eps) * (17 / 25 * ((F + eps)⁻¹ ^ 2 * ∑ i, ∑ l, g i l ^ 2)) := by field_simp
    _ ≤ (F + eps) * ∑ j, d j * psi k (d j) := mul_le_mul_of_nonneg_left hsum hpos.le

end Capture

theorem linear_mean_decomposition_identity_holds : linear_mean_decomposition_identity :=
  Capture.linear_mean_decomposition_identity_holds

theorem capture_frame_identity_holds : capture_frame_identity := by
  intro m n N k eps γ g x heps
  refine ⟨fun u => ⟨by simpa using Capture.orthogonalise_quad_ge k eps heps g u, ?_⟩, fun hrow => ?_⟩
  · simpa using Rules.Actions.orthogonalise_opBound k eps heps g u
  · set c : ℝ := (17 / 25) ^ 2 / (Real.sqrt (∑ i, ∑ l, g i l ^ 2) + eps) ^ 2 with hc
    have hc0 : 0 ≤ c := by positivity
    have hj : ∀ j, c * ∑ i, (∑ l, g i l * x j l) ^ 2 ≤ ∑ i, (∑ l, Ops.orthogonalise k eps g i l * x j l) ^ 2 :=
      fun j => by
        have := Capture.orthogonalise_quad_ge k eps heps g (x j)
        rw [hc]; convert this using 1; ring
    have hrows : γ * (∑ i, ∑ l, g i l ^ 2) ≤ ∑ j, ∑ i, (∑ l, g i l * x j l) ^ 2 := by
      rw [Finset.mul_sum, Finset.sum_comm]
      exact Finset.sum_le_sum fun i _ => hrow i
    calc (17 / 25 : ℝ) ^ 2 * γ * (∑ i, ∑ l, g i l ^ 2) / (Real.sqrt (∑ i, ∑ l, g i l ^ 2) + eps) ^ 2
        = c * (γ * ∑ i, ∑ l, g i l ^ 2) := by rw [hc]; ring
      _ ≤ c * ∑ j, ∑ i, (∑ l, g i l * x j l) ^ 2 := mul_le_mul_of_nonneg_left hrows hc0
      _ = ∑ j, c * ∑ i, (∑ l, g i l * x j l) ^ 2 := by rw [Finset.mul_sum]
      _ ≤ _ := Finset.sum_le_sum fun j _ => hj j

/-- Σ_{j < N} j ρ^j ≤ ρ / (1 - ρ)², the partial sums of the derivative of the geometric series. -/
private theorem sum_mul_geometric_le {ρ : ℝ} (h0 : 0 ≤ ρ) (h1 : ρ < 1) (N : ℕ) :
    ∑ j ∈ Finset.range N, (j : ℝ) * ρ ^ j ≤ ρ / (1 - ρ) ^ 2 := by
  have hn : ‖ρ‖ < 1 := by rw [Real.norm_eq_abs, abs_of_nonneg h0]; exact h1
  rw [← tsum_coe_mul_geometric_of_norm_lt_one hn]
  exact Summable.sum_le_tsum _ (fun j _ => by positivity) (summable_pow_mul_geometric_of_norm_lt_one 1 hn |>.congr
    fun j => by simp)

/-- Σ_{L ≤ j < M} j ρ^j ≤ ρ^L (L (1 - ρ) + ρ) / (1 - ρ)²: a geometric tail's weighted sum past the taps. -/
private theorem sum_Ico_mul_geometric_le {ρ : ℝ} (h0 : 0 ≤ ρ) (h1 : ρ < 1) (L M : ℕ) :
    ∑ j ∈ Finset.Ico L M, (j : ℝ) * ρ ^ j ≤ ρ ^ L * (L * (1 - ρ) + ρ) / (1 - ρ) ^ 2 := by
  have hpos : 0 < 1 - ρ := by linarith
  rw [Finset.sum_Ico_eq_sum_range]
  have hsplit : ∑ k ∈ Finset.range (M - L), ((L + k : ℕ) : ℝ) * ρ ^ (L + k)
      = ρ ^ L * ((L : ℝ) * ∑ k ∈ Finset.range (M - L), ρ ^ k + ∑ k ∈ Finset.range (M - L), (k : ℝ) * ρ ^ k) := by
    simp only [mul_add, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    push_cast
    ring
  rw [hsplit]
  have hgeom : ∑ k ∈ Finset.range (M - L), ρ ^ k ≤ 1 / (1 - ρ) := by
    rw [one_div, ← tsum_geometric_of_lt_one h0 h1]
    exact (summable_geometric_of_lt_one h0 h1).sum_le_tsum _ fun k _ => by positivity
  have hder := sum_mul_geometric_le h0 h1 (M - L)
  calc ρ ^ L * ((L : ℝ) * ∑ k ∈ Finset.range (M - L), ρ ^ k + ∑ k ∈ Finset.range (M - L), (k : ℝ) * ρ ^ k)
      ≤ ρ ^ L * ((L : ℝ) * (1 / (1 - ρ)) + ρ / (1 - ρ) ^ 2) := by gcongr
    _ = ρ ^ L * (L * (1 - ρ) + ρ) / (1 - ρ) ^ 2 := by field_simp

theorem capture_descent_identity_holds : capture_descent_identity := by
  intro m n k eps g heps
  simpa using Capture.orthogonalise_descent k eps heps g

/-- The ledger: a taps-plus-tails filter from a zero state leaks at most its closed form times max q max d. -/
private theorem momentum_ledger_bound : ∀ {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E] (L n T : ℕ)
    (f : ℕ → ℝ) (c r : Fin n → ℝ) (qmax dmax : ℝ) (G : ℕ → E) (P : E →ₗ[ℝ] E) (q d : ℕ → ℝ),
    let h : ℕ → ℝ := fun k => f k + if 1 ≤ k then ∑ i, c i * r i ^ k else 0
    (∀ s ∈ Finset.range (T + 1), ‖P (G s)‖ ≤ q s * ∑ k ∈ Finset.Ioc s T, d k) →
    (∀ k, L ≤ k → f k = 0) → (∀ i, |r i| < 1) → (∀ s, 0 ≤ q s ∧ q s ≤ qmax) → (∀ k, 0 ≤ d k ∧ d k ≤ dmax) →
    ‖P (∑ s ∈ Finset.range (T + 1), h (T - s) • G s)‖
      ≤ (∑ k ∈ Finset.range L, (k : ℝ) * |h k| +
          ∑ i, |c i| * |r i| ^ L * (L * (1 - |r i|) + |r i|) / (1 - |r i|) ^ 2) * qmax * dmax := by
  intro E _ _ L n T f c r qmax dmax G P q d h hs hf hr hq hd
  have hqmax : 0 ≤ qmax := le_trans (hq 0).1 (hq 0).2
  have hdmax : 0 ≤ dmax := le_trans (hd 0).1 (hd 0).2
  have hweights : ∑ j ∈ Finset.range (T + 1), (j : ℝ) * |h j|
      ≤ ∑ k ∈ Finset.range L, (k : ℝ) * |h k| +
          ∑ i, |c i| * |r i| ^ L * (L * (1 - |r i|) + |r i|) / (1 - |r i|) ^ 2 := by
    have hsub : ∑ j ∈ Finset.range (T + 1), (j : ℝ) * |h j| ≤ ∑ j ∈ Finset.range (max (T + 1) L), (j : ℝ) * |h j| :=
      Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_subset_range.mpr (le_max_left _ _)) fun j _ _ => by positivity
    rw [← Finset.sum_range_add_sum_Ico (fun j => (j : ℝ) * |h j|) (le_max_right (T + 1) L)] at hsub
    refine hsub.trans (add_le_add le_rfl ?_)
    have hterm : ∀ j ∈ Finset.Ico L (max (T + 1) L), (j : ℝ) * |h j| ≤ ∑ i, |c i| * ((j : ℝ) * |r i| ^ j) := by
      intro j hj
      rcases Nat.eq_zero_or_pos j with rfl | hj1
      · simp
      · have hh : h j = ∑ i, c i * r i ^ j := by
          have h1j : 1 ≤ j := hj1
          show f j + (if 1 ≤ j then ∑ i, c i * r i ^ j else 0) = _
          simp only [hf j (Finset.mem_Ico.mp hj).1, h1j, ↓reduceIte, zero_add]
        calc (j : ℝ) * |h j| ≤ (j : ℝ) * ∑ i, |c i| * |r i| ^ j := by
              rw [hh]
              refine mul_le_mul_of_nonneg_left ((Finset.abs_sum_le_sum_abs _ _).trans_eq ?_) (Nat.cast_nonneg j)
              exact Finset.sum_congr rfl fun i _ => by rw [abs_mul, abs_pow]
          _ = ∑ i, |c i| * ((j : ℝ) * |r i| ^ j) := by
              rw [Finset.mul_sum]
              exact Finset.sum_congr rfl fun i _ => by ring
    calc ∑ j ∈ Finset.Ico L (max (T + 1) L), (j : ℝ) * |h j|
        ≤ ∑ j ∈ Finset.Ico L (max (T + 1) L), ∑ i, |c i| * ((j : ℝ) * |r i| ^ j) := Finset.sum_le_sum hterm
      _ = ∑ i, |c i| * ∑ j ∈ Finset.Ico L (max (T + 1) L), (j : ℝ) * |r i| ^ j := by
          rw [Finset.sum_comm]
          exact Finset.sum_congr rfl fun i _ => by rw [Finset.mul_sum]
      _ ≤ ∑ i, |c i| * (|r i| ^ L * (L * (1 - |r i|) + |r i|) / (1 - |r i|) ^ 2) :=
          Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left
            (sum_Ico_mul_geometric_le (abs_nonneg _) (hr i) L _) (abs_nonneg _)
      _ = _ := Finset.sum_congr rfl fun i _ => by ring
  have hterm : ∀ s ∈ Finset.range (T + 1),
      |h (T - s)| * ‖P (G s)‖ ≤ qmax * dmax * (((T - s : ℕ) : ℝ) * |h (T - s)|) := by
    intro s hsT
    have hsum : ∑ k ∈ Finset.Ioc s T, d k ≤ ((T - s : ℕ) : ℝ) * dmax := by
      calc ∑ k ∈ Finset.Ioc s T, d k ≤ ∑ _k ∈ Finset.Ioc s T, dmax := Finset.sum_le_sum fun k _ => (hd k).2
        _ = _ := by rw [Finset.sum_const, Nat.card_Ioc, nsmul_eq_mul]
    have hs0 : 0 ≤ ∑ k ∈ Finset.Ioc s T, d k := Finset.sum_nonneg fun k _ => (hd k).1
    have hPs : ‖P (G s)‖ ≤ qmax * (((T - s : ℕ) : ℝ) * dmax) :=
      (hs s hsT).trans (mul_le_mul (hq s).2 hsum hs0 hqmax)
    calc |h (T - s)| * ‖P (G s)‖ ≤ |h (T - s)| * (qmax * (((T - s : ℕ) : ℝ) * dmax)) :=
          mul_le_mul_of_nonneg_left hPs (abs_nonneg _)
      _ = _ := by ring
  have hreflect : ∑ s ∈ Finset.range (T + 1), ((T - s : ℕ) : ℝ) * |h (T - s)|
      = ∑ j ∈ Finset.range (T + 1), (j : ℝ) * |h j| := by
    rw [← Finset.sum_range_reflect (fun j => (j : ℝ) * |h j|) (T + 1)]
    exact Finset.sum_congr rfl fun s _ => by simp only [Nat.add_sub_cancel]
  calc ‖P (∑ s ∈ Finset.range (T + 1), h (T - s) • G s)‖
      = ‖∑ s ∈ Finset.range (T + 1), h (T - s) • P (G s)‖ := by simp only [map_sum, map_smul]
    _ ≤ ∑ s ∈ Finset.range (T + 1), |h (T - s)| * ‖P (G s)‖ :=
        (norm_sum_le _ _).trans_eq (Finset.sum_congr rfl fun s _ => by rw [norm_smul, Real.norm_eq_abs])
    _ ≤ ∑ s ∈ Finset.range (T + 1), qmax * dmax * (((T - s : ℕ) : ℝ) * |h (T - s)|) := Finset.sum_le_sum hterm
    _ = qmax * dmax * ∑ j ∈ Finset.range (T + 1), (j : ℝ) * |h j| := by rw [← Finset.mul_sum, hreflect]
    _ ≤ qmax * dmax * (∑ k ∈ Finset.range L, (k : ℝ) * |h k| +
          ∑ i, |c i| * |r i| ^ L * (L * (1 - |r i|) + |r i|) / (1 - |r i|) ^ 2) :=
        mul_le_mul_of_nonneg_left hweights (mul_nonneg hqmax hdmax)
    _ = _ := by ring

/-- The first-step term e_T G_0 is the ledger of the one-shot sequence [s = 0] G_0 through e. -/
theorem momentum_ledger_identity_holds : momentum_ledger_identity := by
  intro E _ _ L n L' n' T f f' c r c' r' qmax dmax G P q d h e hs hf hr hf' hr' hq hd
  set G' : ℕ → E := fun s => if s = 0 then G 0 else 0 with hG'
  have hs' : ∀ s ∈ Finset.range (T + 1), ‖P (G' s)‖ ≤ q s * ∑ k ∈ Finset.Ioc s T, d k := by
    intro s hsT
    rcases Nat.eq_zero_or_pos s with rfl | hs0
    · simpa [hG'] using hs 0 hsT
    · simp only [hG', hs0.ne', ↓reduceIte, map_zero, norm_zero]
      exact mul_nonneg (hq s).1 (Finset.sum_nonneg fun k _ => (hd k).1)
  have hone : ∑ s ∈ Finset.range (T + 1), e (T - s) • G' s = e T • G 0 := by
    rw [Finset.sum_eq_single 0 (fun s _ hs0 => by simp [hG', hs0]) (fun h0 => absurd (Finset.mem_range.2
      (Nat.succ_pos T)) h0)]
    simp [hG']
  have hmain : ‖P (∑ s ∈ Finset.range (T + 1), h (T - s) • G s)‖
      ≤ (∑ k ∈ Finset.range L, (k : ℝ) * |h k| +
          ∑ i, |c i| * |r i| ^ L * (L * (1 - |r i|) + |r i|) / (1 - |r i|) ^ 2) * qmax * dmax :=
    momentum_ledger_bound L n T f c r qmax dmax G P q d hs hf hr hq hd
  have hstart : ‖P (e T • G 0)‖
      ≤ (∑ k ∈ Finset.range L', (k : ℝ) * |e k| +
          ∑ i, |c' i| * |r' i| ^ L' * (L' * (1 - |r' i|) + |r' i|) / (1 - |r' i|) ^ 2) * qmax * dmax := by
    rw [← hone]
    exact momentum_ledger_bound L' n' T f' c' r' qmax dmax G' P q d hs' hf' hr' hq hd
  calc ‖P (∑ s ∈ Finset.range (T + 1), h (T - s) • G s - e T • G 0)‖
      ≤ ‖P (∑ s ∈ Finset.range (T + 1), h (T - s) • G s)‖ + ‖P (e T • G 0)‖ := by
        rw [map_sub]
        exact norm_sub_le _ _
    _ ≤ _ := (add_le_add hmain hstart).trans_eq (by ring)

/-- The executed unmasked row softmax over ℝ is exp(x j) / Σ exp(x k): the max shift cancels. -/
private theorem softmaxRow_eq {n : ℕ} (x : Fin n → ℝ) (j : Fin n) :
    Ops.softmaxRow x j = Real.exp (x j) / ∑ k, Real.exp (x k) := by
  simp only [Ops.softmaxRow, Ops.sumFin_eq_sum, Ops.exp_real, sub_eq_add_neg, Real.exp_add, ← Finset.sum_mul]
  exact mul_div_mul_right _ _ (Real.exp_pos _).ne'

private theorem visibleSoftmaxFormula_shift {n : ℕ} (v : Fin n → Bool) (s : Fin n → ℝ) (c : ℝ) :
    let w : Fin n → ℝ := fun j => if v j then Real.exp (s j) else 0
    let w' : Fin n → ℝ := fun j => if v j then Real.exp (s j + c) else 0
    (fun j => w' j / ∑ k, w' k) = fun j => w j / ∑ k, w k := by
  dsimp only
  have hscale (j : Fin n) :
      (if v j then Real.exp (s j + c) else 0) =
        (if v j then Real.exp (s j) else 0) * Real.exp c := by
    by_cases h : v j = true <;> simp [h, Real.exp_add]
  funext j
  simp only [hscale, ← Finset.sum_mul]
  exact mul_div_mul_right _ _ (Real.exp_pos _).ne'

theorem softmaxOn_real_formula (n : ℕ) (v : Fin n → Bool) (s : Fin n → ℝ) :
    let w : Fin n → ℝ := fun j => if v j then Real.exp (s j) else 0
    Ops.softmaxOn v s =
      (if (List.finRange n).any v then some (fun j => w j / ∑ k, w k)
       else if n = 0 then some (fun _ => 0) else none) := by
  dsimp only
  cases hf : (List.finRange n).filter v with
  | nil =>
    have ha : ¬ (List.finRange n).any v = true := by
      intro h
      obtain ⟨j, hj, hv⟩ := List.any_eq_true.mp h
      have hm : j ∈ (List.finRange n).filter v := List.mem_filter.mpr ⟨hj, hv⟩
      rw [hf] at hm
      simp at hm
    simp only [Ops.softmaxOn, hf, if_neg ha]
  | cons j js =>
    have hm : j ∈ (List.finRange n).filter v := by
      rw [hf]
      simp
    have ha : (List.finRange n).any v = true := List.any_eq_true.mpr ⟨j, List.mem_filter.mp hm⟩
    simpa only [Ops.softmaxOn, hf, if_pos ha, Ops.sumFin_eq_sum, Ops.exp_real, sub_eq_add_neg] using
      congrArg some (visibleSoftmaxFormula_shift v s (-(js.foldl (fun acc k => max acc (s k)) (s j))))

theorem key_position_null_visible_softmax_shift_invariant_holds :
    key_position_null_visible_softmax_shift_invariant := by
  intro n v s c
  dsimp only
  refine ⟨softmaxOn_real_formula n v s, ?_, ?_⟩
  · simp only [softmaxOn_real_formula]
    split_ifs <;> first | rfl | exact congrArg some (visibleSoftmaxFormula_shift v s c)
  · rw [softmaxOn_real_formula]
    by_cases h : (List.finRange n).any v = true
    · obtain ⟨j, _, hj⟩ := List.any_eq_true.mp h
      have hpos : 0 < ∑ k, (if v k then Real.exp (s k) else 0) :=
        lt_of_lt_of_le (by simpa only [if_pos hj] using Real.exp_pos (s j))
          (Finset.single_le_sum (f := fun k => if v k then Real.exp (s k) else 0)
            (fun k _ => by split_ifs <;> positivity) (Finset.mem_univ j))
      simp only [if_pos h, Option.map_some, ← Finset.sum_div, div_self hpos.ne']
    · by_cases hn : n = 0
      · subst n
        simp [h]
      · simp [h, hn]

theorem softmaxOn_dense {n : ℕ} (s : Fin n → ℝ) :
    Ops.softmaxOn (fun _ => true) s = some (Ops.softmaxRow s) := by
  rw [softmaxOn_real_formula]
  cases n with
  | zero =>
    change some (fun _ : Fin 0 => 0) = some (Ops.softmaxRow s)
    exact congrArg some (funext fun j => Fin.elim0 j)
  | succ n =>
    have h : (List.finRange (n + 1)).any (fun _ => true) = true :=
      List.any_eq_true.mpr ⟨0, by simp, rfl⟩
    rw [if_pos h]
    apply congrArg some
    funext j
    simp [softmaxRow_eq]

theorem softmaxOn_causal {n : ℕ} (q : Fin n) (s : Fin n → ℝ) :
    Ops.softmaxOn (fun j => decide (j ≤ q)) s = some (Ops.causalSoftmaxRow q s) := by
  have h : (List.finRange n).any (fun j => decide (j ≤ q)) = true :=
    List.any_eq_true.mpr ⟨q, by simp, by simp⟩
  rw [softmaxOn_real_formula, if_pos h]
  apply congrArg some
  funext j
  simp only [decide_eq_true_eq, Ops.causalSoftmaxRow_eq]
  split_ifs <;> simp

theorem key_position_null_identity_holds : key_position_null_identity := by
  refine ⟨fun T s c => ?_, fun n s c => ?_, fun Tq Tk d k a b b0 => ?_,
    key_position_null_visible_softmax_shift_invariant_holds, fun T dk n p g q x v c hp hx => ?_⟩
  · funext i
    have h := (key_position_null_visible_softmax_shift_invariant_holds
      T (fun j => decide (j ≤ i)) (s i) (c i)).2.1
    simp only [softmaxOn_causal] at h
    exact Option.some.inj h
  · have h := (key_position_null_visible_softmax_shift_invariant_holds n (fun _ => true) s c).2.1
    simp only [softmaxOn_dense] at h
    exact Option.some.inj h
  · funext i j
    simp only [Ops.contract_apply, mul_add, Finset.sum_add_distrib, add_mul]
  have hrow : ∀ i, ∑ j, p i j * (g i j - ∑ j', p i j' * g i j') = 0 := fun i => by
    rw [Finset.sum_congr rfl fun j _ => mul_sub (p i j) _ _, Finset.sum_sub_distrib, ← Finset.sum_mul, hp i,
      one_mul, sub_self]
  have hkey : ∀ a, ∑ j, ∑ i, p i j * (g i j - ∑ j', p i j' * g i j') * q i a = 0 := fun a => by
    rw [Finset.sum_comm]
    exact Finset.sum_eq_zero fun i _ => by rw [← Finset.sum_mul, hrow i, zero_mul]
  refine ⟨hrow, hkey, fun a => ?_⟩
  calc ∑ l, (∑ j, (∑ i, p i j * (g i j - ∑ j', p i j' * g i j') * q i a) * x j l) * v l
      = ∑ j, (∑ i, p i j * (g i j - ∑ j', p i j' * g i j') * q i a) * ∑ l, x j l * v l := by
        simp only [Finset.sum_mul, Finset.mul_sum]
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun l _ =>
          Finset.sum_congr rfl fun i _ => by ring
    _ = c * ∑ j, ∑ i, p i j * (g i j - ∑ j', p i j' * g i j') * q i a := by
        rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by rw [hx j]; ring
    _ = 0 := by rw [hkey a, mul_zero]

theorem key_position_null_causal_softmax_shift_invariant_holds : key_position_null_causal_softmax_shift_invariant :=
  key_position_null_identity_holds.1

theorem key_position_null_softmax_shift_invariant_holds : key_position_null_softmax_shift_invariant :=
  key_position_null_identity_holds.2.1

theorem key_position_null_contract_key_shift_holds : key_position_null_contract_key_shift :=
  key_position_null_identity_holds.2.2.1

theorem key_position_null_key_gradient_annihilates_position_constants_holds :
    key_position_null_key_gradient_annihilates_position_constants :=
  fun T dk n p g q x v c hp hx => (key_position_null_identity_holds.2.2.2.2 T dk n p g q x v c hp hx).2.2

theorem depth_cone_identity_holds : depth_cone_identity := by
  intro r w lam a b ha hab hw hlam
  have hb : 0 < b := lt_of_lt_of_le ha hab
  have hS0 : 0 ≤ ∑ i, w i := Finset.sum_nonneg fun i _ => hw i
  have h2 : ∑ i, w i * lam i ^ 2 ≤ (a + b) * ∑ i, w i * lam i - a * b * ∑ i, w i := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_le_sum fun i _ => by
      nlinarith [mul_nonneg (hw i) (mul_nonneg (sub_nonneg.2 (hlam i).1) (sub_nonneg.2 (hlam i).2))]
  have hk : 0 ≤ 4 * a * b * ∑ i, w i := by positivity
  nlinarith [mul_le_mul_of_nonneg_left h2 hk, sq_nonneg ((a + b) * ∑ i, w i * lam i - 2 * a * b * ∑ i, w i)]

theorem tied_coherence_identity_holds : tied_coherence_identity := by
  intro m n eps G heps hG
  dsimp only
  have hentry : ∃ i j, G i j ≠ 0 := by
    by_contra h
    apply hG
    funext i j
    by_contra hij
    exact h ⟨i, j, hij⟩
  obtain ⟨i, j, hij⟩ := hentry
  have hsquares : 0 < ∑ i, ∑ j, G i j ^ 2 := by
    have hrow : G i j ^ 2 ≤ ∑ j, G i j ^ 2 :=
      Finset.single_le_sum (fun j _ => sq_nonneg (G i j)) (Finset.mem_univ j)
    have hall : (∑ j, G i j ^ 2) ≤ ∑ i, ∑ j, G i j ^ 2 :=
      Finset.single_le_sum (fun i _ => Finset.sum_nonneg fun j _ => sq_nonneg (G i j)) (Finset.mem_univ i)
    exact lt_of_lt_of_le (sq_pos_of_ne_zero hij) (hrow.trans hall)
  have hdenom : 0 < Real.sqrt (∑ i, ∑ j, G i j ^ 2) + eps :=
    add_pos_of_pos_of_nonneg (Real.sqrt_pos.2 hsquares) heps
  have hlower : 0 < ((17 : ℝ) / 25) * (∑ i, ∑ j, G i j ^ 2) /
      (Real.sqrt (∑ i, ∑ j, G i j ^ 2) + eps) := by positivity
  have hdescent := Capture.orthogonalise_descent 5 eps heps G
  have htotal : 0 < ∑ i, ∑ j, G i j * Ops.orthogonalise 5 eps G i j :=
    lt_of_lt_of_le hlower hdescent
  refine ⟨htotal, ?_, ?_⟩
  · simpa only [neg_mul, Finset.sum_neg_distrib] using neg_lt_zero.mpr htotal
  · calc
      0 < 2 * ∑ i, ∑ j, G i j * Ops.orthogonalise 5 eps G i j := mul_pos (by norm_num) htotal
      _ = ∑ i, ∑ j, (2 * G i j) * Ops.orthogonalise 5 eps G i j := by
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro i _
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun j _ => by ring

end TensorEngine
