/- p7c §3, parts A and D: width-uniform energy (3.7), the pointwise bound (3.17) and the W-Lipschitz
   bound (3.8) of the shipped evaluator for moment-free Lipschitz programs, and #96's open hypotheses. -/
import TensorEngine.Proofs.VardimPL.Defs
import TensorEngine.Proofs.VardimReal.UniformNet
import TensorEngine.Proofs.VardimReal.SwapGram

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} [DecidableEq C] (S : Spec C) {N : C → ℕ}

/-- The executed matrix use of instruction `k`, applied to an arbitrary natural-coordinate input. -/
private def applyOp (N : C → ℕ) (W : WIdx S N → ℝ) (k : ℕ) (x : ℕ → ℝ) : ℕ → ℝ :=
  if S.tr k then extend (Ops.linearT (factor S N (S.mat k)) (matrix S W (S.mat k)) fun i => x i)
  else extend (Ops.linear (factor S N (S.mat k)) (matrix S W (S.mat k)) fun i => x i)

omit [DecidableEq C] in
private theorem applyOp_sub (W W' : WIdx S N → ℝ) (k : ℕ) (x y : ℕ → ℝ) :
    applyOp S N W k x - applyOp S N W' k y =
      applyOp S N W k (x - y) + applyOp S N (W - W') k y := by
  funext i
  unfold applyOp extend
  split_ifs with ht
  · by_cases hi : i < N (S.source (S.mat k))
    · simp only [Pi.sub_apply, Pi.add_apply, hi, ↓reduceDIte, Ops.linearT_apply, matrix]
      rw [← sub_mul, ← sum_sub_distrib, ← add_mul, ← sum_add_distrib]
      exact congrArg (· * _) (sum_congr rfl fun j _ => by ring)
    · simp [hi]
  · by_cases hi : i < N (S.target (S.mat k))
    · simp only [Pi.sub_apply, Pi.add_apply, hi, ↓reduceDIte, Ops.linear_apply, matrix]
      rw [← sub_mul, ← sum_sub_distrib, ← add_mul, ← sum_add_distrib]
      exact congrArg (· * _) (sum_congr rfl fun j _ => by ring)
    · simp [hi]

omit [DecidableEq C] in
/-- An operator bound on the matrix of instruction `k` bounds either executed orientation. -/
private theorem applyOp_norm_le (W : WIdx S N → ℝ) (k : ℕ) {K : ℝ} (hK0 : 0 ≤ K)
    (hK : ∀ v, ‖linearE (factor S N (S.mat k)) (matrix S W (S.mat k)) v‖ ≤ K * ‖v‖) (x : ℕ → ℝ) :
    rowNorm N (S.outputClass k) (applyOp S N W k x) ≤ K * rowNorm N (S.inputClass k) x := by
  unfold rowNorm rowVec applyOp Spec.outputClass Spec.inputClass
  cases ht : S.tr k
  · convert hK (WithLp.toLp 2 fun i => x i) using 1
    · congr 1
      ext i
      simp [extend, linearE]
    · rfl
  · convert transpose_operator_bound (factor S N (S.mat k)) (matrix S W (S.mat k))
      hK0 hK (WithLp.toLp 2 fun i => x i) using 1
    · congr 1
      ext i
      simp [extend]
    · rfl

omit [DecidableEq C] in
/-- Frobenius bound for the executed forward primitive. -/
private theorem linearE_frobenius {a b : ℕ} {α : ℝ} (hα : 0 ≤ α) (M : Fin a → Fin b → ℝ) (v : Vec b) :
    ‖linearE α M v‖ ≤ α * Real.sqrt (∑ i, ∑ j, M i j ^ 2) * ‖v‖ := by
  have hM : 0 ≤ ∑ i, ∑ j, M i j ^ 2 := sum_nonneg fun i _ => sum_nonneg fun j _ => sq_nonneg _
  apply (sq_le_sq₀ (norm_nonneg _) (by positivity)).1
  rw [EuclideanSpace.real_norm_sq_eq, mul_pow, mul_pow, Real.sq_sqrt hM, EuclideanSpace.real_norm_sq_eq]
  simp_rw [linearE_apply, mul_pow]
  calc ∑ i, (∑ j, M i j * v j) ^ 2 * α ^ 2 ≤ ∑ i, (∑ j, M i j ^ 2) * (∑ j, v j ^ 2) * α ^ 2 :=
        sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (sum_mul_sq_le_sq_mul_sq _ _ _) (sq_nonneg _)
    _ = α ^ 2 * (∑ i, ∑ j, M i j ^ 2) * ∑ j, v j ^ 2 := by
        rw [← sum_mul, ← sum_mul]
        ring

omit [DecidableEq C] in
/-- One matrix's squared Frobenius norm is part of the whole seed's squared norm. -/
private theorem matrix_sq_le (D : WIdx S N → ℝ) (w : Fin S.M) :
    ∑ i, ∑ j, matrix S D w i j ^ 2 ≤ ∑ x, D x ^ 2 := by
  rw [Fintype.sum_sigma]
  refine le_trans (le_of_eq ?_) (single_le_sum (fun v _ => sum_nonneg fun _ _ => sq_nonneg _) (mem_univ w))
  rw [Fintype.sum_prod_type]
  rfl

omit [DecidableEq C] in
/-- The fused factor turns `√(Rν)` into `√R`. -/
private theorem factor_mul_sqrt_le {R ν : ℝ} (hB : Balanced N R ν) (w : Fin S.M) :
    factor S N w * Real.sqrt (R * ν) ≤ Real.sqrt R := by
  have hν : 0 < Real.sqrt ν := Real.sqrt_pos.2 (by linarith [hB.one_le])
  have hs : Real.sqrt ν ≤ Real.sqrt (N (S.source w)) := Real.sqrt_le_sqrt (hB.lower _)
  rw [factor, Real.sqrt_mul (by linarith [hB.R_one_le]), one_div_mul_eq_div,
    div_le_iff₀ (hν.trans_le hs)]
  nlinarith [Real.sqrt_nonneg R]

/-- Unnormalised moment-free Lipschitz bound for the gap between two nonlinear inputs. -/
private theorem inputE_sub_norm_le {k : ℕ} (H H' : Fin k → ℕ → ℝ) {L : ℝ} (hL : 0 ≤ L)
    (hMF : ∀ μ μ' u, S.φ k μ u = S.φ k μ' u)
    (hLip : ∀ u v, |S.σ k * S.φ k 0 u - S.σ k * S.φ k 0 v| ≤ L * ∑ j, |u j - v j|) :
    ‖inputE S N H - inputE S N H'‖ ≤
      L * ∑ j : Fin k, rowNorm N (S.outputClass j) (fun i => H j i - H' j i) := by
  let c := S.inputClass k
  let g : Fin k → Vec (N c) := fun j => WithLp.toLp 2 fun i => history S c H i j - history S c H' i j
  have hg : ∀ j, ‖g j‖ ≤ rowNorm N (S.outputClass j) (fun i => H j i - H' j i) := by
    intro j
    by_cases hc : S.outputClass j = c
    · simp only [g, history, hc, ite_true, rowNorm, rowVec]
      rw [hc]
    · have hz : g j = 0 := by
        ext i
        simp [g, history, hc]
      rw [hz, norm_zero]
      exact norm_nonneg _
  refine (norm_le_sum _ g hL fun i => ?_).trans
    (mul_le_mul_of_nonneg_left (sum_le_sum fun j _ => hg j) hL)
  simpa only [inputE, PiLp.sub_apply, PiLp.toLp_apply, input, hMF _ 0 _, g] using
    hLip (history S c H i) (history S c H' i)

/-- Unnormalised input energy: the bias over the input class plus the history norms. -/
private theorem inputE_norm_le {k : ℕ} (H : Fin k → ℕ → ℝ) {L : ℝ} (hL : 0 ≤ L)
    (hMF : ∀ μ μ' u, S.φ k μ u = S.φ k μ' u)
    (hLip : ∀ u v, |S.σ k * S.φ k 0 u - S.σ k * S.φ k 0 v| ≤ L * ∑ j, |u j - v j|) :
    ‖inputE S N H‖ ≤ |S.σ k * S.φ k 0 0| * Real.sqrt (N (S.inputClass k)) +
      L * ∑ j : Fin k, rowNorm N (S.outputClass j) (H j) := by
  have h0 : inputE S N (0 : Fin k → ℕ → ℝ) = WithLp.toLp 2 fun _ => S.σ k * S.φ k 0 0 := by
    have hh : ∀ i, history S (S.inputClass k) (0 : Fin k → ℕ → ℝ) i = 0 := fun i => by
      ext t
      simp [history]
    ext i
    simp [inputE, input, hh, hMF _ 0 _]
  have hz : ‖inputE S N (0 : Fin k → ℕ → ℝ)‖ = |S.σ k * S.φ k 0 0| * Real.sqrt (N (S.inputClass k)) := by
    rw [h0]
    apply (sq_eq_sq₀ (norm_nonneg _) (by positivity)).1
    simp [EuclideanSpace.real_norm_sq_eq, mul_pow, Real.sq_sqrt, sq_abs, mul_comm]
  have hd := inputE_sub_norm_le S (N := N) H 0 hL hMF hLip
  simp only [Pi.zero_apply, sub_zero] at hd
  have ht := norm_add_le (inputE S N H - inputE S N 0) (inputE S N 0)
  rw [sub_add_cancel, hz] at ht
  linarith

omit [DecidableEq C] in
/-- `1 + L(1+K) Σ_{j<k} Q^j ≤ Q^k` for `Q = (1+K)(1+L)`. -/
private theorem geom_le {K L : ℝ} (hK : 0 ≤ K) (hL : 0 ≤ L) (k : ℕ) :
    1 + L * (1 + K) * ∑ j ∈ range k, ((1 + K) * (1 + L)) ^ j ≤ ((1 + K) * (1 + L)) ^ k := by
  have h := geom_sum_mul ((1 + K) * (1 + L)) k
  have hs : 0 ≤ ∑ j ∈ range k, ((1 + K) * (1 + L)) ^ j := sum_nonneg fun j _ => by positivity
  nlinarith [mul_le_mul_of_nonneg_right (show L * (1 + K) ≤ (1 + K) * (1 + L) - 1 by nlinarith) hs]

/-- The `j`-th history entry of an execution is the `j`-th executed vector. -/
private theorem rowVec_execute (W : WIdx S N → ℝ) {k : ℕ} (j : Fin k) :
    rowVec N (S.outputClass j) (execute S N W k j) = outVec S N W j := by
  rw [execute_at]
  rfl

variable {T : ℕ} {L B R ν K : ℝ}

/-- The input energy of instruction `k` given the energies of the earlier instructions. -/
private theorem inputE_execute_le (P : LipschitzProgram S T L) (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B)
    (hB : Balanced N R ν) (hK0 : 0 ≤ K) (W : WIdx S N → ℝ) {k : ℕ} (hk : k < T)
    (hprev : ∀ j < k, ‖outVec S N W j‖ ≤ Real.sqrt (R * ν) * B * ((1 + K) * (1 + L)) ^ j * (1 + K)) :
    ‖inputE S N (execute S N W k)‖ ≤ Real.sqrt (R * ν) * B * ((1 + K) * (1 + L)) ^ k := by
  have hL := P.L_nonneg
  have hB0 : 0 ≤ B := (abs_nonneg _).trans (hb k hk)
  have hc : 0 ≤ Real.sqrt (R * ν) * B := mul_nonneg (Real.sqrt_nonneg _) hB0
  have h1 := inputE_norm_le S (N := N) (execute S N W k) hL (P.momentFree k hk) (P.lipschitz k hk)
  simp only [rowNorm, rowVec_execute] at h1
  have hbias : |S.σ k * S.φ k 0 0| * Real.sqrt (N (S.inputClass k)) ≤ B * Real.sqrt (R * ν) :=
    mul_le_mul (hb k hk) (Real.sqrt_le_sqrt (hB.upper _)) (Real.sqrt_nonneg _) hB0
  have hsum : ∑ j : Fin k, ‖outVec S N W j‖ ≤
      Real.sqrt (R * ν) * B * (1 + K) * ∑ j ∈ range k, ((1 + K) * (1 + L)) ^ j := by
    rw [mul_sum, ← Fin.sum_univ_eq_sum_range (fun j => Real.sqrt (R * ν) * B * (1 + K) * ((1 + K) * (1 + L)) ^ j)]
    exact sum_le_sum fun j _ => (hprev j j.isLt).trans_eq (by ring)
  have hg := mul_le_mul_of_nonneg_left (geom_le hK0 hL k) hc
  nlinarith [mul_le_mul_of_nonneg_left hsum hL]

/-- The energy bound in the form `√(Rν) B Q^k (1+K)`, `Q = (1+K)(1+L)`. -/
private theorem outVec_norm_le_Q (P : LipschitzProgram S T L) (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B)
    (hB : Balanced N R ν) (hK0 : 0 ≤ K) {W : WIdx S N → ℝ} (hW : W ∈ operatorEvent S N K) :
    ∀ k < T, ‖outVec S N W k‖ ≤ Real.sqrt (R * ν) * B * ((1 + K) * (1 + L)) ^ k * (1 + K) := by
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    intro hk
    have hI := inputE_execute_le S P hb hB hK0 W hk fun j hj => ih j hj (hj.trans hk)
    have hO := next_norm_bound_event S W (execute S N W k) hK0 (hW (S.mat k))
    calc ‖outVec S N W k‖ ≤ K * ‖inputE S N (execute S N W k)‖ := hO
      _ ≤ (1 + K) * (Real.sqrt (R * ν) * B * ((1 + K) * (1 + L)) ^ k) :=
        mul_le_mul (by linarith) hI (norm_nonneg _) (by linarith)
      _ = _ := by ring

/-- p7c (3.7), unnormalised: on the operator event every executed vector has Euclidean norm at most
`√(Rν) B (1+L)^k (1+K)^(k+1)`. -/
theorem outVec_norm_le (P : LipschitzProgram S T L) (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B)
    (hB : Balanced N R ν) (hK0 : 0 ≤ K) {W : WIdx S N → ℝ} (hW : W ∈ operatorEvent S N K)
    {k : ℕ} (hk : k < T) :
    ‖outVec S N W k‖ ≤ Real.sqrt (R * ν) * (B * (1 + L) ^ k) * (1 + K) ^ (k + 1) :=
  (outVec_norm_le_Q S P hb hB hK0 hW k hk).trans_eq (by
    rw [mul_pow]
    ring)

/-- p7c (3.7): the normalised norm `‖h^k‖_{2,n}` on the operator event. -/
theorem outVec_rowSize_le (P : LipschitzProgram S T L) (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B)
    (hB : Balanced N R ν) (hK0 : 0 ≤ K) {W : WIdx S N → ℝ} (hW : W ∈ operatorEvent S N K)
    {k : ℕ} (hk : k < T) :
    ‖outVec S N W k‖ / Real.sqrt (N (S.outputClass k)) ≤
      Real.sqrt R * (B * (1 + L) ^ k) * (1 + K) ^ (k + 1) := by
  have h := outVec_norm_le S P hb hB hK0 hW hk
  have hν : 0 < Real.sqrt ν := Real.sqrt_pos.2 (by linarith [hB.one_le])
  have hs : Real.sqrt ν ≤ Real.sqrt (N (S.outputClass k)) := Real.sqrt_le_sqrt (hB.lower _)
  have hX : 0 ≤ Real.sqrt R * (B * (1 + L) ^ k) * (1 + K) ^ (k + 1) :=
    mul_nonneg (mul_nonneg (Real.sqrt_nonneg _) (mul_nonneg ((abs_nonneg _).trans (hb k hk))
      (pow_nonneg (by linarith [P.L_nonneg]) _))) (pow_nonneg (by linarith) _)
  rw [div_le_iff₀ (hν.trans_le hs)]
  rw [Real.sqrt_mul (by linarith [hB.R_one_le])] at h
  calc ‖outVec S N W k‖ ≤ Real.sqrt R * Real.sqrt ν * (B * (1 + L) ^ k) * (1 + K) ^ (k + 1) := h
    _ = Real.sqrt R * (B * (1 + L) ^ k) * (1 + K) ^ (k + 1) * Real.sqrt ν := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_left hs hX

/-- p7c (3.7), averaged: the mean absolute coordinate on the operator event. -/
theorem outVec_mean_abs_le (P : LipschitzProgram S T L) (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B)
    (hB : Balanced N R ν) (hK0 : 0 ≤ K) {W : WIdx S N → ℝ} (hW : W ∈ operatorEvent S N K)
    {k : ℕ} (hk : k < T) :
    (∑ j, |outVec S N W k j|) / N (S.outputClass k) ≤
      Real.sqrt R * (B * (1 + L) ^ k) * (1 + K) ^ (k + 1) := by
  have hn : 0 < N (S.outputClass k) := by
    exact_mod_cast (show (0 : ℝ) < N (S.outputClass k) by linarith [hB.one_le, hB.lower (S.outputClass k)])
  exact (mean_abs_le_rowSize _ hn (next S N W (execute S N W k))).trans
    (outVec_rowSize_le S P hb hB hK0 hW hk)

/-- (3.17) for vectors: every seed lies in the operator event at its own `V = opNormMax`. -/
theorem outVec_norm_le_opNormMax (P : LipschitzProgram S T L) (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B)
    (hB : Balanced N R ν) (W : WIdx S N → ℝ) {k : ℕ} (hk : k < T) :
    ‖outVec S N W k‖ ≤ Real.sqrt (R * ν) * (B * (1 + L) ^ k) * (1 + opNormMax S N W) ^ (k + 1) :=
  outVec_norm_le S P hb hB (opNormMax_nonneg S N W)
    ((mem_operatorEvent_iff S N (opNormMax_nonneg S N W)).2 le_rfl) hk

/-- The evaluator's `k`-th vector is the zero-padded `outVec`. -/
theorem execute_eq_outVec (W : WIdx S N → ℝ) (k : Fin T) :
    execute S N W T k = extend (outVec S N W k) := by
  rw [execute_at]
  funext i
  unfold extend
  split_ifs with h
  · rfl
  · unfold next
    simp only [Spec.outputClass] at h
    split_ifs at h ⊢ <;> simp [extend, h]

/-- A coordinate of an executed vector is at most its Euclidean norm. -/
theorem abs_execute_le (W : WIdx S N → ℝ) (k : Fin T) (i : ℕ) :
    |execute S N W T k i| ≤ ‖outVec S N W k‖ := by
  rw [execute_eq_outVec]
  unfold extend
  split_ifs with h
  · simpa only [Real.norm_eq_abs] using PiLp.norm_apply_le (outVec S N W k) ⟨i, h⟩
  · simp

/-- p7c (3.17) in the shape `h317` of `complement_moment_opNormMax` (`e ≡ 1`, `Ecoef = B(1+L)^k`,
`d = k+1`). -/
theorem execute_h317 {Ω₂ : Type*} (P : LipschitzProgram S T L)
    (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B) (hB : Balanced N R ν) (k : Fin T) (i : ℕ) :
    ∀ p : (WIdx S N → ℝ) × Ω₂, |execute S N p.1 T k i| ≤
      Real.sqrt (R * ν) * (B * (1 + L) ^ (k : ℕ)) * (1 + opNormMax S N p.1) ^ ((k : ℕ) + 1) * 1 := by
  intro p
  rw [mul_one]
  exact (abs_execute_le S p.1 k i).trans (outVec_norm_le_opNormMax S P hb hB p.1 k.isLt)

/-- p7c (3.8)'s constant: `(k+1) √R B ((1+K)(1+L))^k`. -/
def lipD (R B L K : ℝ) (k : ℕ) : ℝ := (k + 1) * Real.sqrt R * B * ((1 + K) * (1 + L)) ^ k

omit [DecidableEq C] in
private theorem rowVec_sub (c : C) (x y : ℕ → ℝ) : rowVec N c x - rowVec N c y = rowVec N c (x - y) := rfl

/-- History differences of two executions are differences of executed vectors. -/
private theorem rowVec_execute_sub (W W' : WIdx S N → ℝ) {k : ℕ} (j : Fin k) :
    rowVec N (S.outputClass j) (fun i => execute S N W k j i - execute S N W' k j i) =
      outVec S N W j - outVec S N W' j := by
  rw [execute_at, execute_at]
  rfl

/-- One step of (3.8): `h - h' = A(x - x') + (A - A')x'`. -/
private theorem outVec_sub_step (P : LipschitzProgram S T L) (hK0 : 0 ≤ K) {W W' : WIdx S N → ℝ}
    (hW : W ∈ operatorEvent S N K) {k : ℕ} (hk : k < T) :
    ‖outVec S N W k - outVec S N W' k‖ ≤ K * (L * ∑ j : Fin k, ‖outVec S N W j - outVec S N W' j‖) +
      factor S N (S.mat k) * Real.sqrt (∑ x, (W x - W' x) ^ 2) * ‖inputE S N (execute S N W' k)‖ := by
  have hf : 0 ≤ factor S N (S.mat k) := one_div_nonneg.2 (Real.sqrt_nonneg _)
  have hF : 0 ≤ factor S N (S.mat k) * Real.sqrt (∑ x, (W x - W' x) ^ 2) :=
    mul_nonneg hf (Real.sqrt_nonneg _)
  have hD : ∀ v, ‖linearE (factor S N (S.mat k)) (matrix S (W - W') (S.mat k)) v‖ ≤
      factor S N (S.mat k) * Real.sqrt (∑ x, (W x - W' x) ^ 2) * ‖v‖ := fun v =>
    (linearE_frobenius hf _ v).trans (mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt (matrix_sq_le S (W - W') _)) hf) (norm_nonneg _))
  have h1 := applyOp_norm_le S W k hK0 (hW (S.mat k))
    (input S N (execute S N W k) - input S N (execute S N W' k))
  have h2 := applyOp_norm_le S (W - W') k hF hD (input S N (execute S N W' k))
  have h3 := inputE_sub_norm_le S (N := N) (execute S N W k) (execute S N W' k) P.L_nonneg
    (P.momentFree k hk) (P.lipschitz k hk)
  simp only [rowNorm, rowVec_execute_sub] at h3
  have he : outVec S N W k - outVec S N W' k =
      rowVec N (S.outputClass k) (applyOp S N W k (input S N (execute S N W k))) -
        rowVec N (S.outputClass k) (applyOp S N W' k (input S N (execute S N W' k))) := rfl
  calc ‖outVec S N W k - outVec S N W' k‖
      ≤ rowNorm N (S.outputClass k) (applyOp S N W k (input S N (execute S N W k) -
          input S N (execute S N W' k))) +
        rowNorm N (S.outputClass k) (applyOp S N (W - W') k (input S N (execute S N W' k))) := by
        rw [he, rowVec_sub, applyOp_sub]
        exact norm_add_le (rowVec N (S.outputClass k) _) (rowVec N (S.outputClass k) _)
    _ ≤ K * ‖inputE S N (execute S N W k) - inputE S N (execute S N W' k)‖ +
        factor S N (S.mat k) * Real.sqrt (∑ x, (W x - W' x) ^ 2) * ‖inputE S N (execute S N W' k)‖ :=
        add_le_add h1 h2
    _ ≤ _ := add_le_add (mul_le_mul_of_nonneg_left h3 hK0) le_rfl

/-- p7c (3.8): on the operator event the executed vectors are `lipD`-Lipschitz in the raw Gaussian entries. -/
theorem outVec_sub_norm_le (P : LipschitzProgram S T L) (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B)
    (hB : Balanced N R ν) (hK0 : 0 ≤ K) {W W' : WIdx S N → ℝ} (hW : W ∈ operatorEvent S N K)
    (hW' : W' ∈ operatorEvent S N K) {k : ℕ} (hk : k < T) :
    ‖outVec S N W k - outVec S N W' k‖ ≤ lipD R B L K k * Real.sqrt (∑ x, (W x - W' x) ^ 2) := by
  have hL := P.L_nonneg
  have hB0 : 0 ≤ B := (abs_nonneg _).trans (hb 0 (Nat.zero_lt_of_lt hk))
  have hF := Real.sqrt_nonneg (∑ x, (W x - W' x) ^ 2)
  have hc : 0 ≤ Real.sqrt R * B * Real.sqrt (∑ x, (W x - W' x) ^ 2) :=
    mul_nonneg (mul_nonneg (Real.sqrt_nonneg _) hB0) hF
  have hQ1 : 1 ≤ (1 + K) * (1 + L) := by nlinarith
  suffices h : ∀ k < T, ‖outVec S N W k - outVec S N W' k‖ ≤
      (k + 1) * (Real.sqrt R * B * Real.sqrt (∑ x, (W x - W' x) ^ 2)) * ((1 + K) * (1 + L)) ^ k from
    (h k hk).trans_eq (by
      unfold lipD
      ring)
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    intro hk
    have hs := outVec_sub_step S P hK0 hW hk (W' := W')
    have hI := inputE_execute_le S P hb hB hK0 W' hk fun j hj =>
      outVec_norm_le_Q S P hb hB hK0 hW' j (hj.trans hk)
    have hf : 0 ≤ factor S N (S.mat k) := one_div_nonneg.2 (Real.sqrt_nonneg _)
    have hforce : factor S N (S.mat k) * Real.sqrt (∑ x, (W x - W' x) ^ 2) *
        ‖inputE S N (execute S N W' k)‖ ≤
        Real.sqrt R * B * Real.sqrt (∑ x, (W x - W' x) ^ 2) * ((1 + K) * (1 + L)) ^ k :=
      calc _ ≤ factor S N (S.mat k) * Real.sqrt (∑ x, (W x - W' x) ^ 2) *
            (Real.sqrt (R * ν) * B * ((1 + K) * (1 + L)) ^ k) :=
            mul_le_mul_of_nonneg_left hI (mul_nonneg hf hF)
        _ = factor S N (S.mat k) * Real.sqrt (R * ν) *
            (B * Real.sqrt (∑ x, (W x - W' x) ^ 2) * ((1 + K) * (1 + L)) ^ k) := by ring
        _ ≤ Real.sqrt R * (B * Real.sqrt (∑ x, (W x - W' x) ^ 2) * ((1 + K) * (1 + L)) ^ k) :=
            mul_le_mul_of_nonneg_right (factor_mul_sqrt_le S hB (S.mat k))
              (mul_nonneg (mul_nonneg hB0 hF) (by positivity))
        _ = _ := by ring
    have hsum : ∑ j : Fin k, ‖outVec S N W j - outVec S N W' j‖ ≤
        k * (Real.sqrt R * B * Real.sqrt (∑ x, (W x - W' x) ^ 2)) *
          ∑ j ∈ range k, ((1 + K) * (1 + L)) ^ j := by
      rw [mul_sum, ← Fin.sum_univ_eq_sum_range (fun j => (k : ℝ) *
        (Real.sqrt R * B * Real.sqrt (∑ x, (W x - W' x) ^ 2)) * ((1 + K) * (1 + L)) ^ j)]
      refine sum_le_sum fun j _ => (ih j j.isLt (j.isLt.trans hk)).trans ?_
      have hj : (j : ℝ) + 1 ≤ k := by exact_mod_cast Nat.succ_le_of_lt j.isLt
      exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hj hc) (by positivity)
    have hG := geom_sum_mul ((1 + K) * (1 + L)) k
    have hS0 : 0 ≤ ∑ j : Fin k, ‖outVec S N W j - outVec S N W' j‖ := sum_nonneg fun j _ => norm_nonneg _
    have hKL : K * L ≤ (1 + K) * (1 + L) - 1 := by nlinarith
    have hkc : 0 ≤ (k : ℝ) * (Real.sqrt R * B * Real.sqrt (∑ x, (W x - W' x) ^ 2)) := by positivity
    nlinarith [mul_le_mul_of_nonneg_right hKL hS0,
      mul_le_mul_of_nonneg_left hsum (by linarith : 0 ≤ (1 + K) * (1 + L) - 1)]

/-! ### #96's open hypotheses for the shipped evaluator -/

/-- (3.9) is vacuous for the ξ-free evaluator, with any constant. -/
theorem execute_xiLipschitz (T : ℕ) (k : Fin T) (K H : ℝ) :
    XiLipschitz S (Fin.elim0 : Fin 0 → C) (S.outputClass k) K H (executeStat S N T k) := by
  intro W _ ξ ξ' i
  simp [executeStat]

/-- Boundedness (M) of the executed coordinates on the operator event. -/
theorem execute_bounded (P : LipschitzProgram S T L) (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B)
    (hB : Balanced N R ν) (hK0 : 0 ≤ K) (k : Fin T) :
    ∀ ξ i, ∃ B', ∀ W ∈ operatorEvent S N K, |executeStat S N T k W ξ i| ≤ B' := fun _ i =>
  ⟨_, fun W hW => (abs_execute_le S W k i).trans (outVec_norm_le S P hb hB hK0 hW k.isLt)⟩

/-- (B7) for the executed coordinates, with `E = √R B (1+L)^k (1+K)^(k+1)`. -/
theorem execute_average_bound (P : LipschitzProgram S T L) (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B)
    (hB : Balanced N R ν) (hK0 : 0 ≤ K) (k : Fin T) :
    ∀ W ∈ operatorEvent S N K, ∀ ξ : Fin 0 → ℕ → ℝ,
      (∑ j : Fin (N (S.outputClass k)), |executeStat S N T k W ξ j|) / N (S.outputClass k) ≤
        Real.sqrt R * (B * (1 + L) ^ (k : ℕ)) * (1 + K) ^ ((k : ℕ) + 1) *
          (1 + ∑ r, rowSize N ((Fin.elim0 : Fin 0 → C) r) (ξ r)) := by
  intro W hW ξ
  have he : ∀ j : Fin (N (S.outputClass k)), executeStat S N T k W ξ j = outVec S N W k j := fun j => by
    simp [executeStat, execute_eq_outVec, extend]
  simp only [he, univ_eq_empty, sum_empty, add_zero, mul_one]
  exact outVec_mean_abs_le S P hb hB hK0 hW k.isLt

/-- (3.14)'s deterministic part for the shipped evaluator: `eventMean_abs_le` with no program hypotheses left. -/
theorem eventMean_execute_abs_le (P : LipschitzProgram S T L) (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B)
    (hB : Balanced N R ν) (hK0 : 0 ≤ K) (hP : 0 < law S N (operatorEvent S N K)) (k : Fin T)
    (i : Fin (N (S.outputClass k))) :
    |eventMean S N K (fun W => execute S N W T k i)| ≤
      Real.sqrt R * (B * (1 + L) ^ (k : ℕ)) * (1 + K) ^ ((k : ℕ) + 1) := by
  have hn : 0 < N (S.outputClass k) := by
    exact_mod_cast (show (0 : ℝ) < N (S.outputClass k) by linarith [hB.one_le, hB.lower (S.outputClass k)])
  have h := eventMean_abs_le S (Fin.elim0 : Fin 0 → C) (S.outputClass k) (executeStat S N T k) le_rfl hn
    (execute_equivariant S T k) (execute_xiLipschitz S T k K 0)
    (fun _ i => (continuous_execute S N P.momentFree P.continuous T le_rfl k i).measurable)
    (execute_bounded S P hb hB hK0 k) hP
    (execute_average_bound S P hb hB hK0 k) Fin.elim0 i
  simpa [executeStat] using h

#print axioms outVec_norm_le
#print axioms outVec_rowSize_le
#print axioms outVec_mean_abs_le
#print axioms outVec_norm_le_opNormMax
#print axioms execute_eq_outVec
#print axioms execute_h317
#print axioms outVec_sub_norm_le
#print axioms execute_xiLipschitz
#print axioms execute_bounded
#print axioms execute_average_bound
#print axioms eventMean_execute_abs_le

end TensorEngine.VardimReal
