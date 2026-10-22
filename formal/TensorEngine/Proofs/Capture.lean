/- Proofs of the Capture claims (`tensor_engine/claims/capture.py`): Muon's input capture.
   `capture_frame` reuses the Gram iteration of `UpdateActions/NewtonSchulz.lean`: the k-th Newton-Schulz iterate of the
   normalised input X has Gram V diag(φ^k(d)) Vᵀ, and the orbit band of `Updates.nsPoly_iterate` gives
   (17/25)² d ≤ φ^k(d) ≤ (121/100)² on [0, 1]. -/
import TensorEngine.Generated.Capture
import TensorEngine.Proofs.UpdateActions.NewtonSchulz

set_option linter.unusedSimpArgs false

open Matrix Finset

namespace TensorEngine

namespace Capture

open Rules.Actions

/-- The position mean, with the `1 / N` convention used for a finite position axis. -/
noncomputable def positionMean {N n : ℕ} (x : Fin N → Fin n → ℝ) : Fin n → ℝ :=
  fun l => (N : ℝ)⁻¹ * ∑ j, x j l

/-- Weight VJP of `Ops.linear k`: its factor is `k` and positions are accumulated, not averaged. -/
noncomputable def linearWeightGrad {m n N : ℕ} (k : ℝ) (y : Fin N → Fin m → ℝ)
    (x : Fin N → Fin n → ℝ) : Matrix (Fin m) (Fin n) ℝ :=
  fun i l => k * ∑ j, y j i * x j l

/-- The cotangent mean, using the same explicit `1 / N` position normalization. -/
noncomputable def cotangentMean {m N : ℕ} (y : Fin N → Fin m → ℝ) : Fin m → ℝ :=
  fun i => (N : ℝ)⁻¹ * ∑ j, y j i

/-- The part of the linear weight VJP contributed by inputs centred over positions. -/
noncomputable def centeredRemainder {m n N : ℕ} (k : ℝ) (y : Fin N → Fin m → ℝ)
    (x : Fin N → Fin n → ℝ) : Matrix (Fin m) (Fin n) ℝ :=
  fun i l => k * ∑ j, y j i * (x j l - positionMean x l)

/-- `linearWeightGrad` is the VJP of the shipped `Ops.linear`: it pairs with every
weight perturbation exactly as the output cotangent pairs with the linear output. -/
theorem linearWeightGrad_pairing {m n N : ℕ} (k : ℝ) (y : Fin N → Fin m → ℝ)
    (x : Fin N → Fin n → ℝ) (D : Matrix (Fin m) (Fin n) ℝ) :
    ∑ j, ∑ i, y j i * Ops.linear k (fun i l => D i l) (x j) i =
      ∑ i, ∑ l, linearWeightGrad k y x i l * D i l := by
  simp only [Ops.linear_apply, linearWeightGrad]
  calc ∑ j, ∑ i, y j i * ((∑ l, D i l * x j l) * k)
      = ∑ j, ∑ i, ∑ l, y j i * x j l * k * D i l := by
        refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => ?_
        rw [Finset.sum_mul, Finset.mul_sum]
        exact Finset.sum_congr rfl fun l _ => by ring
    _ = ∑ i, ∑ l, ∑ j, y j i * x j l * k * D i l := by
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun i _ => Finset.sum_comm
    _ = ∑ i, ∑ l, (k * ∑ j, y j i * x j l) * D i l := by
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun l _ => ?_
        rw [Finset.mul_sum, Finset.sum_mul]
        exact Finset.sum_congr rfl fun j _ => by ring

/-- The weight VJP of the shipped `Ops.linear` convention splits into its explicit
position-mean rank-one matrix and the centred remainder. -/
theorem linearWeightGrad_eq_mean_add_centered {m n N : ℕ} (hN : 0 < N) (k : ℝ)
    (y : Fin N → Fin m → ℝ) (x : Fin N → Fin n → ℝ) :
    linearWeightGrad k y x =
      Matrix.of (fun i l => (N : ℝ) * k * cotangentMean y i * positionMean x l) +
        centeredRemainder k y x := by
  ext i l
  have hn : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hN)
  have hb : (N : ℝ) * cotangentMean y i = ∑ j, y j i := by
    simp [cotangentMean, hn]
  change k * ∑ j, y j i * x j l =
    (N : ℝ) * k * cotangentMean y i * positionMean x l +
      k * ∑ j, y j i * (x j l - positionMean x l)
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
  obtain ⟨hlo, -⟩ := Updates.nsPoly_iterate hs0 (by linarith) k
  have hk : (1 : ℝ) ≤ 3 ^ k := one_le_pow₀ (by norm_num)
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

/-- Σ_{j ≤ T} j μ^j ≤ μ / (1 - μ)², the partial sums of the derivative of the geometric series. -/
private theorem sum_mul_geometric_le {μ : ℝ} (h0 : 0 ≤ μ) (h1 : μ < 1) (T : ℕ) :
    ∑ j ∈ Finset.range (T + 1), (j : ℝ) * μ ^ j ≤ μ / (1 - μ) ^ 2 := by
  have hn : ‖μ‖ < 1 := by rw [Real.norm_eq_abs, abs_of_nonneg h0]; exact h1
  rw [← tsum_coe_mul_geometric_of_norm_lt_one hn]
  exact Summable.sum_le_tsum _ (fun j _ => by positivity) (summable_pow_mul_geometric_of_norm_lt_one 1 hn |>.congr
    fun j => by simp)

theorem capture_descent_identity_holds : capture_descent_identity := by
  intro m n k eps g heps
  simpa using Capture.orthogonalise_descent k eps heps g

theorem momentum_ledger_identity_holds : momentum_ledger_identity := by
  intro E _ _ μ qmax dmax T G P q d h0 h1
  have h1μ : 0 ≤ 1 - μ := by linarith
  refine ⟨?_, fun hT hs => ?_, fun hq hd => ?_⟩
  · simp only [smul_add, Finset.smul_sum, smul_smul]
    congr 1
    refine Finset.sum_congr rfl fun s _ => ?_
    ring_nf
  · rw [map_add, map_smul, hT, smul_zero, zero_add, map_smul, map_sum, norm_smul, Real.norm_eq_abs,
      abs_of_nonneg h0]
    refine mul_le_mul_of_nonneg_left ((norm_sum_le _ _).trans (Finset.sum_le_sum fun s hsT => ?_)) h0
    rw [map_smul, norm_smul, Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    exact mul_le_mul_of_nonneg_left (hs s hsT) (by positivity)
  · have hdmax : 0 ≤ dmax := le_trans (hd 0).1 (hd 0).2
    have hqmax : 0 ≤ qmax := le_trans (hq 0).1 (hq 0).2
    have term : ∀ s ∈ Finset.range (T + 1),
        (1 - μ) * μ ^ (T - s) * (q s * ∑ k ∈ Finset.Ioc s T, d k)
          ≤ (1 - μ) * qmax * dmax * (((T - s : ℕ) : ℝ) * μ ^ (T - s)) := fun s _ => by
      have hsum : ∑ k ∈ Finset.Ioc s T, d k ≤ ((T - s : ℕ) : ℝ) * dmax := by
        calc ∑ k ∈ Finset.Ioc s T, d k ≤ ∑ _k ∈ Finset.Ioc s T, dmax := Finset.sum_le_sum fun k _ => (hd k).2
          _ = _ := by rw [Finset.sum_const, Nat.card_Ioc, nsmul_eq_mul]
      have hs0 : 0 ≤ ∑ k ∈ Finset.Ioc s T, d k := Finset.sum_nonneg fun k _ => (hd k).1
      have hqs : q s * ∑ k ∈ Finset.Ioc s T, d k ≤ qmax * (((T - s : ℕ) : ℝ) * dmax) :=
        mul_le_mul (hq s).2 hsum hs0 hqmax
      have hc : 0 ≤ (1 - μ) * μ ^ (T - s) := by positivity
      nlinarith [mul_le_mul_of_nonneg_left hqs hc]
    have hreflect : ∑ s ∈ Finset.range (T + 1), (((T - s : ℕ) : ℝ) * μ ^ (T - s))
        = ∑ j ∈ Finset.range (T + 1), (j : ℝ) * μ ^ j := by
      rw [← Finset.sum_range_reflect (fun j => (j : ℝ) * μ ^ j) (T + 1)]
      exact Finset.sum_congr rfl fun s hs => by
        rw [Finset.mem_range] at hs
        congr 2
    have hgeo := sum_mul_geometric_le h0 h1 T
    calc μ * ∑ s ∈ Finset.range (T + 1), (1 - μ) * μ ^ (T - s) * (q s * ∑ k ∈ Finset.Ioc s T, d k)
        ≤ μ * ((1 - μ) * qmax * dmax * ∑ j ∈ Finset.range (T + 1), (j : ℝ) * μ ^ j) :=
          mul_le_mul_of_nonneg_left ((Finset.sum_le_sum term).trans_eq (by rw [← Finset.mul_sum, hreflect])) h0
      _ ≤ μ * ((1 - μ) * qmax * dmax * (μ / (1 - μ) ^ 2)) := by
          gcongr
      _ = μ ^ 2 / (1 - μ) * qmax * dmax := by field_simp

theorem key_position_null_identity_holds : key_position_null_identity := by
  refine ⟨fun T s c => ?_, fun T dk n p g q x v c hp hx => ?_⟩
  · funext i j
    simp only [Ops.causalSoftmax, Ops.causalSoftmaxRow_eq, Real.exp_add]
    have hsum : ∑ j', (if j' ≤ i then Real.exp (s i j') * Real.exp (c i) else 0)
        = (∑ j', if j' ≤ i then Real.exp (s i j') else 0) * Real.exp (c i) := by
      rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun j' _ => by split_ifs <;> simp
    rw [hsum]
    split_ifs
    · rw [mul_div_mul_right _ _ (Real.exp_pos _).ne']
    · rfl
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
