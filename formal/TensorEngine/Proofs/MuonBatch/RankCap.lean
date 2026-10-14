/- Rank-capped Muon: the executed Newton-Schulz direction of a matrix of rank at most R has squared Frobenius norm at most
   (1.21)² R (rank cap: R directions, entries of mean square (1.21)² R / (m n)), and at least (17/25)² times the
   number of its normalised singular values above 7/2500 once five steps are taken. Exact form: ‖NS_k(X)‖_F² = Σ_j φ^k(d_j)
   over the eigenvalues d_j of XᵀX (X the Frobenius-normalised input). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.UpdateActions.NewtonSchulz

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open Matrix Finset

namespace TensorEngine.Rules.Actions
namespace RankCap

section Iterate

variable {p q p' q' : ℕ}

/-- The squared Frobenius norm is the trace of OᵀO. -/
lemma frob_eq_trace (O : Matrix (Fin p) (Fin q) ℝ) : ∑ i, ∑ j, O i j ^ 2 = trace (Oᵀ * O) := by
  simp only [trace, Matrix.diag, mul_apply, transpose_apply, sq]
  rw [Finset.sum_comm]

/-- The eigenvalues of XᵀX lie in [0, 1] when ‖X‖_F ≤ 1. -/
lemma gram_eigs_mem (X : Matrix (Fin p) (Fin q) ℝ) (hF : ∑ i, ∑ j, X i j ^ 2 ≤ 1)
    {V : Matrix (Fin q) (Fin q) ℝ} (d : Fin q → ℝ) (hV : Vᵀ * V = 1) (hB : Xᵀ * X = V * diagonal d * Vᵀ) (j : Fin q) :
    0 ≤ d j ∧ d j ≤ 1 := by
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

/-- Exact: ‖NS_k(Y)‖_F² = Σ_j φ^k(d_j), d the eigenvalues of YᵀY. -/
theorem nsIter_frobenius_eq (Y : Matrix (Fin p) (Fin q) ℝ) {V : Matrix (Fin q) (Fin q) ℝ} (d : Fin q → ℝ)
    (hV : Vᵀ * V = 1) (hY : Yᵀ * Y = V * diagonal d * Vᵀ) (k : ℕ) :
    ∑ i, ∑ j, (((Ops.nsStepMatrix Ops.nsA Ops.nsB Ops.nsC)^[k] Y) i j) ^ 2 = ∑ j, phi^[k] (d j) := by
  rw [frob_eq_trace, nsIter_gram Y d hV hY k]
  have : trace (V * diagonal (fun j => phi^[k] (d j)) * Vᵀ) = trace (diagonal (fun j => phi^[k] (d j))) := by
    rw [trace_mul_comm, ← Matrix.mul_assoc, hV, Matrix.one_mul]
  rw [this, trace_diagonal]

/-- The number of nonzero eigenvalues of YᵀY is at most the rank of Y. -/
theorem card_nonzero_le_rank (Y : Matrix (Fin p) (Fin q) ℝ) {V : Matrix (Fin q) (Fin q) ℝ} (d : Fin q → ℝ)
    (hV : Vᵀ * V = 1) (hY : Yᵀ * Y = V * diagonal d * Vᵀ) :
    Fintype.card {j // d j ≠ 0} ≤ Y.rank := by
  have hV' : V * Vᵀ = 1 := mul_eq_one_comm.1 hV
  have hd : diagonal d = Vᵀ * (Yᵀ * Y) * V := by
    rw [hY]
    calc diagonal d = (Vᵀ * V) * diagonal d * (Vᵀ * V) := by rw [hV, Matrix.one_mul, Matrix.mul_one]
      _ = Vᵀ * (V * diagonal d * Vᵀ) * V := by simp only [Matrix.mul_assoc]
  calc Fintype.card {j // d j ≠ 0} = (diagonal d).rank := (rank_diagonal d).symm
    _ = (Vᵀ * (Yᵀ * Y) * V).rank := by rw [← hd]
    _ ≤ (Vᵀ * (Yᵀ * Y)).rank := rank_mul_le_left _ _
    _ ≤ (Yᵀ * Y).rank := rank_mul_le_right _ _
    _ = Y.rank := rank_transpose_mul_self Y

/-- **Rank cap**: for ‖X‖_F ≤ 1 and rank X ≤ R, the k-step Newton-Schulz output has squared Frobenius norm at most
    (121/100)² R. -/
theorem nsIter_frobenius_le (X : Matrix (Fin p) (Fin q) ℝ) (hF : ∑ i, ∑ j, X i j ^ 2 ≤ 1) (R k : ℕ)
    (hR : X.rank ≤ R) :
    ∑ i, ∑ j, (((Ops.nsStepMatrix Ops.nsA Ops.nsB Ops.nsC)^[k] X) i j) ^ 2 ≤ (121 / 100) ^ 2 * R := by
  have hsym : (Xᵀ * X)ᵀ = Xᵀ * X := by simp
  obtain ⟨V, d, hV, hB⟩ := exists_orth_diag (Xᵀ * X) hsym
  rw [nsIter_frobenius_eq X d hV hB k]
  have hcard := card_nonzero_le_rank X d hV hB
  have hbound : ∀ j, phi^[k] (d j) ≤ if d j ≠ 0 then (121 / 100) ^ 2 else 0 := by
    intro j
    by_cases h : d j = 0
    · have : phi^[k] 0 = 0 := by
        induction k with
        | zero => rfl
        | succ k ih => rw [Function.iterate_succ_apply', ih]; simp [phi]
      simp [h, this]
    · simp only [h, ne_eq, not_false_eq_true, ite_true]
      exact phi_iterate_le (gram_eigs_mem X hF d hV hB j).1 (gram_eigs_mem X hF d hV hB j).2 k
  calc ∑ j, phi^[k] (d j) ≤ ∑ j, (if d j ≠ 0 then (121 / 100 : ℝ) ^ 2 else 0) := Finset.sum_le_sum fun j _ => hbound j
    _ = (Fintype.card {j // d j ≠ 0} : ℝ) * (121 / 100) ^ 2 := by
        rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul]
        congr 2
        rw [Fintype.card_subtype]
    _ ≤ R * (121 / 100) ^ 2 := by
        have : (Fintype.card {j // d j ≠ 0} : ℝ) ≤ R := by exact_mod_cast hcard.trans hR
        nlinarith [sq_nonneg (121 / 100 : ℝ)]
    _ = (121 / 100) ^ 2 * R := by ring

/-- φ^k on an eigenvalue is the square of the k-fold quintic on its root. -/
lemma phi_iterate_eq_sq {d : ℝ} (h0 : 0 ≤ d) (k : ℕ) : phi^[k] d = (Updates.nsPoly^[k] (Real.sqrt d)) ^ 2 := by
  induction k with
  | zero => simp [Real.sq_sqrt h0]
  | succ k ih => rw [Function.iterate_succ_apply', Function.iterate_succ_apply', ih, ← phi_eq_sq]

/-- **Band lower bound**: after k ≥ 5 steps every eigenvalue d_j ≥ (7/2500)² of the normalised Gram matrix contributes at
    least (17/25)². -/
theorem nsIter_frobenius_ge (X : Matrix (Fin p) (Fin q) ℝ) (hF : ∑ i, ∑ j, X i j ^ 2 ≤ 1) (k : ℕ) (hk : 5 ≤ k)
    {V : Matrix (Fin q) (Fin q) ℝ} (d : Fin q → ℝ) (hV : Vᵀ * V = 1) (hB : Xᵀ * X = V * diagonal d * Vᵀ) :
    (17 / 25) ^ 2 * ((Finset.univ.filter fun j => (7 / 2500 : ℝ) ^ 2 ≤ d j).card : ℝ)
      ≤ ∑ i, ∑ j, (((Ops.nsStepMatrix Ops.nsA Ops.nsB Ops.nsC)^[k] X) i j) ^ 2 := by
  rw [nsIter_frobenius_eq X d hV hB k]
  have hnn : ∀ j, 0 ≤ phi^[k] (d j) := fun j => by
    rw [phi_iterate_eq_sq (gram_eigs_mem X hF d hV hB j).1]; positivity
  have hlow : ∀ j, (7 / 2500 : ℝ) ^ 2 ≤ d j → (17 / 25 : ℝ) ^ 2 ≤ phi^[k] (d j) := by
    intro j hj
    obtain ⟨h0, h1⟩ := gram_eigs_mem X hF d hV hB j
    rw [phi_iterate_eq_sq h0]
    have hs : (7 / 2500 : ℝ) ≤ Real.sqrt (d j) := by
      rw [show (7 / 2500 : ℝ) = Real.sqrt ((7 / 2500) ^ 2) by rw [Real.sqrt_sq (by norm_num)]]
      exact Real.sqrt_le_sqrt hj
    have hs1 : Real.sqrt (d j) ≤ 121 / 100 := by
      have : Real.sqrt (d j) ≤ 1 := by rw [Real.sqrt_le_one]; exact h1
      linarith
    obtain ⟨hlo, _⟩ := Updates.nsPoly_iterate (by positivity) hs1 k
    have h3 : (17 / 25 : ℝ) ≤ 3 ^ k * Real.sqrt (d j) := by
      have h243 : (243 : ℝ) ≤ 3 ^ k := by
        calc (243 : ℝ) = 3 ^ 5 := by norm_num
          _ ≤ 3 ^ k := pow_le_pow_right₀ (by norm_num) hk
      nlinarith
    have : (17 / 25 : ℝ) ≤ Updates.nsPoly^[k] (Real.sqrt (d j)) := le_trans (le_min h3 le_rfl) hlo
    exact pow_le_pow_left₀ (by norm_num) this 2
  calc (17 / 25 : ℝ) ^ 2 * ((Finset.univ.filter fun j => (7 / 2500 : ℝ) ^ 2 ≤ d j).card : ℝ)
      = ∑ j ∈ Finset.univ.filter (fun j => (7 / 2500 : ℝ) ^ 2 ≤ d j), (17 / 25 : ℝ) ^ 2 := by
        rw [Finset.sum_const, nsmul_eq_mul]; ring
    _ ≤ ∑ j ∈ Finset.univ.filter (fun j => (7 / 2500 : ℝ) ^ 2 ≤ d j), phi^[k] (d j) :=
        Finset.sum_le_sum fun j hj => hlow j (Finset.mem_filter.1 hj).2
    _ ≤ ∑ j, phi^[k] (d j) := Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _) fun j _ _ => hnn j

end Iterate

section Executed

variable {m n : ℕ}

/-- The Frobenius-normalised input of `Ops.orthogonalise`. -/
noncomputable def normalised (eps : ℝ) (g : Fin m → Fin n → ℝ) : Matrix (Fin m) (Fin n) ℝ :=
  (Real.sqrt (∑ i, ∑ j, g i j ^ 2) + eps)⁻¹ • Matrix.of g

lemma normalised_frobenius_le (eps : ℝ) (heps : 0 ≤ eps) (g : Fin m → Fin n → ℝ) :
    ∑ i, ∑ j, normalised eps g i j ^ 2 ≤ 1 := by
  set F : ℝ := Real.sqrt (∑ i, ∑ j, g i j ^ 2) with hFdef
  have hF0 : 0 ≤ F := Real.sqrt_nonneg _
  have hFsq : F ^ 2 = ∑ i, ∑ j, g i j ^ 2 :=
    Real.sq_sqrt (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have e : ∑ i, ∑ j, normalised eps g i j ^ 2 = (F + eps)⁻¹ ^ 2 * F ^ 2 := by
    rw [hFsq, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp [normalised, hFdef, mul_pow]
  rw [e, ← mul_pow]
  rcases eq_or_lt_of_le (add_nonneg hF0 heps) with h | h
  · rw [← h]; simp
  · have : (F + eps)⁻¹ * F ≤ 1 := by
      rw [inv_mul_le_iff₀ h]; linarith
    exact pow_le_one₀ (mul_nonneg (inv_nonneg.2 h.le) hF0) this

lemma rank_normalised_le (eps : ℝ) (g : Fin m → Fin n → ℝ) : (normalised eps g).rank ≤ (Matrix.of g).rank := by
  have : normalised eps g = ((Real.sqrt (∑ i, ∑ j, g i j ^ 2) + eps)⁻¹ • (1 : Matrix (Fin m) (Fin m) ℝ)) * Matrix.of g := by
    simp [normalised]
  rw [this]
  exact rank_mul_le_right _ _

lemma frob_transpose {p' q' : ℕ} (M : Matrix (Fin p') (Fin q') ℝ) : ∑ i, ∑ j, Mᵀ i j ^ 2 = ∑ i, ∑ j, M i j ^ 2 := by
  simp only [transpose_apply]
  exact Finset.sum_comm

/-- **Rank-capped Muon**: if the gradient (momentum) matrix has rank at most R, the executed Muon direction
    `Ops.orthogonalise` (any shape, any step count, eps ≥ 0) has squared Frobenius norm at most (121/100)² R, i.e. entries
    of mean square at most (121/100)² R / (m n). -/
theorem orthogonalise_frobenius_le (steps : ℕ) (eps : ℝ) (heps : 0 ≤ eps) (g : Fin m → Fin n → ℝ) (R : ℕ)
    (hR : (Matrix.of g).rank ≤ R) :
    ∑ i, ∑ j, Ops.orthogonalise steps eps g i j ^ 2 ≤ (121 / 100) ^ 2 * R := by
  have hXF := normalised_frobenius_le eps heps g
  have hrk := (rank_normalised_le eps g).trans hR
  have h := Ops.orthogonalise_eq (m := m) (n := n) steps eps g
  by_cases hmn : n < m
  · rw [if_pos hmn] at h
    have e : ∑ i, ∑ j, Ops.orthogonalise steps eps g i j ^ 2
        = ∑ i, ∑ j, (((Ops.nsStepMatrix Ops.nsA Ops.nsB Ops.nsC)^[steps] (normalised eps g)ᵀ)ᵀ) i j ^ 2 := by
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      have := congrFun (congrFun h i) j
      simp only [Matrix.of_apply] at this
      rw [this]; rfl
    rw [e, frob_transpose]
    refine nsIter_frobenius_le _ (by rw [frob_transpose]; exact hXF) R steps ?_
    rw [rank_transpose]; exact hrk
  · rw [if_neg hmn] at h
    have e : ∑ i, ∑ j, Ops.orthogonalise steps eps g i j ^ 2
        = ∑ i, ∑ j, (((Ops.nsStepMatrix Ops.nsA Ops.nsB Ops.nsC)^[steps] (normalised eps g)) i j) ^ 2 := by
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      have := congrFun (congrFun h i) j
      simp only [Matrix.of_apply] at this
      rw [this]; rfl
    rw [e]
    exact nsIter_frobenius_le _ hXF R steps hrk

/-- **Band lower bound, wide or square input (m ≤ n)**: with five or more steps, every eigenvalue ≥ (7/2500)² of the
    normalised Gram matrix XᵀX (X = g / (‖g‖_F + eps): the squared normalised singular values of g) contributes at least
    (17/25)² to the squared Frobenius norm of the executed direction. -/
theorem orthogonalise_frobenius_ge_wide (hmn : m ≤ n) (steps : ℕ) (hk : 5 ≤ steps) (eps : ℝ) (heps : 0 ≤ eps)
    (g : Fin m → Fin n → ℝ) {V : Matrix (Fin n) (Fin n) ℝ} (d : Fin n → ℝ) (hV : Vᵀ * V = 1)
    (hB : (normalised eps g)ᵀ * normalised eps g = V * diagonal d * Vᵀ) :
    (17 / 25) ^ 2 * ((Finset.univ.filter fun j => (7 / 2500 : ℝ) ^ 2 ≤ d j).card : ℝ)
      ≤ ∑ i, ∑ j, Ops.orthogonalise steps eps g i j ^ 2 := by
  have h := Ops.orthogonalise_eq (m := m) (n := n) steps eps g
  rw [if_neg (not_lt.2 hmn)] at h
  have e : ∑ i, ∑ j, Ops.orthogonalise steps eps g i j ^ 2
      = ∑ i, ∑ j, (((Ops.nsStepMatrix Ops.nsA Ops.nsB Ops.nsC)^[steps] (normalised eps g)) i j) ^ 2 := by
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    have := congrFun (congrFun h i) j
    simp only [Matrix.of_apply] at this
    rw [this]; rfl
  rw [e]
  exact nsIter_frobenius_ge _ (normalised_frobenius_le eps heps g) steps hk d hV hB

/-- The same for a tall input (n < m): the executed direction orthogonalises the transpose, whose Gram matrix is X Xᵀ. -/
theorem orthogonalise_frobenius_ge_tall (hmn : n < m) (steps : ℕ) (hk : 5 ≤ steps) (eps : ℝ) (heps : 0 ≤ eps)
    (g : Fin m → Fin n → ℝ) {V : Matrix (Fin m) (Fin m) ℝ} (d : Fin m → ℝ) (hV : Vᵀ * V = 1)
    (hB : normalised eps g * (normalised eps g)ᵀ = V * diagonal d * Vᵀ) :
    (17 / 25) ^ 2 * ((Finset.univ.filter fun j => (7 / 2500 : ℝ) ^ 2 ≤ d j).card : ℝ)
      ≤ ∑ i, ∑ j, Ops.orthogonalise steps eps g i j ^ 2 := by
  have h := Ops.orthogonalise_eq (m := m) (n := n) steps eps g
  rw [if_pos hmn] at h
  have e : ∑ i, ∑ j, Ops.orthogonalise steps eps g i j ^ 2
      = ∑ i, ∑ j, (((Ops.nsStepMatrix Ops.nsA Ops.nsB Ops.nsC)^[steps] (normalised eps g)ᵀ)ᵀ) i j ^ 2 := by
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    have := congrFun (congrFun h i) j
    simp only [Matrix.of_apply] at this
    rw [this]; rfl
  rw [e, frob_transpose]
  exact nsIter_frobenius_ge _ (by rw [frob_transpose]; exact normalised_frobenius_le eps heps g) steps hk d hV
    (by simpa using hB)

end Executed

end RankCap
end TensorEngine.Rules.Actions
