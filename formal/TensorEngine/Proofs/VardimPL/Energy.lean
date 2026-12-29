/- With moment feedback: width-uniform energy, the pointwise bound and the W-Lipschitz bound of the shipped evaluator
   for jointly Lipschitz programs, at `Λ = max(L, √R Lm)`. Discharges the generic real-ratio argument's hypotheses for
   the evaluator: XiLipschitz (`execute_xiLipschitz`), boundedness (`execute_bounded`), the average bound
   (`execute_average_bound`) and the pointwise bound h317 (`outVec_norm_le_opNormMax`,
   `abs_execute_le`). -/
import TensorEngine.Proofs.VardimPL.FeedbackStep
import TensorEngine.Proofs.VardimReal.UniformNet
import TensorEngine.Proofs.VardimReal.SwapGram

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} [DecidableEq C] (S : Spec C) {N : C → ℕ}

/-- The executed matrix use of instruction `k`, applied to an arbitrary natural-coordinate input. -/
def applyOp (N : C → ℕ) (W : WIdx S N → ℝ) (k : ℕ) (x : ℕ → ℝ) : ℕ → ℝ :=
  if S.tr k then Programs.eg (Ops.linearT (factor S N (S.mat k)) (matrix S W (S.mat k)) fun i => x i)
  else Programs.eg (Ops.linear (factor S N (S.mat k)) (matrix S W (S.mat k)) fun i => x i)

omit [DecidableEq C] in
/-- Applying the matrix is linear in the input; changing the seed adds the seed difference's action. -/
theorem applyOp_sub (W W' : WIdx S N → ℝ) (k : ℕ) (x y : ℕ → ℝ) :
    applyOp S N W k x - applyOp S N W' k y =
      applyOp S N W k (x - y) + applyOp S N (W - W') k y := by
  funext i
  unfold applyOp Programs.eg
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
/-- Frobenius bound for the executed forward primitive. -/
theorem linearE_frobenius {a b : ℕ} {α : ℝ} (hα : 0 ≤ α) (M : Fin a → Fin b → ℝ) (v : Vec b) :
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
theorem matrix_sq_le (D : WIdx S N → ℝ) (w : Fin S.M) :
    ∑ i, ∑ j, matrix S D w i j ^ 2 ≤ ∑ x, D x ^ 2 := by
  rw [Fintype.sum_sigma]
  refine le_trans (le_of_eq ?_) (single_le_sum (fun v _ => sum_nonneg fun _ _ => sq_nonneg _) (mem_univ w))
  rw [Fintype.sum_prod_type]
  rfl

omit [DecidableEq C] in
/-- The fused factor turns `√(Rν)` into `√R`. -/
theorem factor_mul_sqrt_le {R ν : ℝ} (hB : Balanced N R ν) (w : Fin S.M) :
    factor S N w * Real.sqrt (R * ν) ≤ Real.sqrt R := by
  have hν : 0 < Real.sqrt ν := Real.sqrt_pos.2 (by linarith [hB.one_le])
  have hs : Real.sqrt ν ≤ Real.sqrt (N (S.source w)) := Real.sqrt_le_sqrt (hB.lower _)
  rw [factor, Real.sqrt_mul (by linarith [hB.R_one_le]), one_div_mul_eq_div,
    div_le_iff₀ (hν.trans_le hs)]
  nlinarith [Real.sqrt_nonneg R]

omit [DecidableEq C] in
/-- `1 + L(1+K) Σ_{j<k} Q^j ≤ Q^k` for `Q = (1+K)(1+L)`. -/
private theorem geom_le {K L : ℝ} (hK : 0 ≤ K) (hL : 0 ≤ L) (k : ℕ) :
    1 + L * (1 + K) * ∑ j ∈ range k, ((1 + K) * (1 + L)) ^ j ≤ ((1 + K) * (1 + L)) ^ k := by
  have h := geom_sum_mul ((1 + K) * (1 + L)) k
  have hs : 0 ≤ ∑ j ∈ range k, ((1 + K) * (1 + L)) ^ j := sum_nonneg fun j _ => by positivity
  nlinarith [mul_le_mul_of_nonneg_right (show L * (1 + K) ≤ (1 + K) * (1 + L) - 1 by nlinarith) hs]

variable {T : ℕ} {L Lm B R ν K : ℝ}

/-- One step of the energy recursion: the input and the moment of instruction `k` from the earlier energies
    `‖h^j‖ + √(Rν) |μ_j|`, with `Q = (1+K)(1+max(L, √R Lm))`. -/
private theorem energy_step (P : FeedbackLipProgram S T L Lm)
    (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B ∧ |S.ψ k 0 0| ≤ B) (hB : Balanced N R ν) (hK0 : 0 ≤ K)
    (W : WIdx S N → ℝ) {k : ℕ} (hk : k < T)
    (hprev : ∀ j < k, ‖outVec S N W j‖ + Real.sqrt (R * ν) * |outMoment S N W j| ≤
      Real.sqrt (R * ν) * B * ((1 + K) * (1 + max L (Real.sqrt R * Lm))) ^ j * (1 + K)) :
    ‖inputE S N (execute S N W k)‖ ≤ Real.sqrt (R * ν) * B * ((1 + K) * (1 + max L (Real.sqrt R * Lm))) ^ k ∧
      Real.sqrt (R * ν) * |outMoment S N W k| ≤
        Real.sqrt (R * ν) * B * ((1 + K) * (1 + max L (Real.sqrt R * Lm))) ^ k := by
  have hL := P.L_nonneg
  have hB0 : 0 ≤ B := (abs_nonneg _).trans (hb k hk).1
  have hR1 : 1 ≤ Real.sqrt R := Real.one_le_sqrt.2 hB.R_one_le
  set r := Real.sqrt (R * ν)
  set L' := max L (Real.sqrt R * Lm)
  set Q := (1 + K) * (1 + L')
  have hLL : L ≤ L' := le_max_left _ _
  have hRm : Real.sqrt R * Lm ≤ L' := le_max_right _ _
  have hmL : Lm ≤ L' := (le_mul_of_one_le_left P.Lm_nonneg hR1).trans hRm
  have hL' : 0 ≤ L' := hL.trans hLL
  have hr : 0 ≤ r := Real.sqrt_nonneg _
  set Sh := ∑ j : Fin k, ‖outVec S N W j‖
  set Sμ := ∑ b : Fin k, |outMoment S N W b|
  have hSh : 0 ≤ Sh := sum_nonneg fun _ _ => norm_nonneg _
  have hSμ : 0 ≤ Sμ := sum_nonneg fun _ _ => abs_nonneg _
  have hY : Sh + r * Sμ ≤ r * B * (1 + K) * ∑ j ∈ range k, Q ^ j := by
    rw [mul_sum, ← sum_add_distrib, mul_sum, ← Fin.sum_univ_eq_sum_range (fun j => r * B * (1 + K) * Q ^ j)]
    exact sum_le_sum fun j _ => (hprev j j.isLt).trans_eq (by ring)
  have hg := mul_le_mul_of_nonneg_left (geom_le hK0 hL' k) (mul_nonneg hr hB0)
  have hc : r * B + L' * (Sh + r * Sμ) ≤ r * B * Q ^ k := by
    nlinarith [mul_le_mul_of_nonneg_left hY hL']
  constructor
  · have hin : Real.sqrt (N (S.inputClass k)) ≤ r := Real.sqrt_le_sqrt (hB.upper _)
    have := P.Lm_nonneg
    calc ‖inputE S N (execute S N W k)‖ ≤ Real.sqrt (N (S.inputClass k)) * (B + Lm * Sμ) + L * Sh :=
          P.inputE_execute_norm_le hb hk W
      _ ≤ r * (B + Lm * Sμ) + L * Sh := by gcongr
      _ ≤ r * B + L' * (Sh + r * Sμ) := by
          nlinarith [mul_le_mul_of_nonneg_right hmL (mul_nonneg hr hSμ), mul_le_mul_of_nonneg_right hLL hSh]
      _ ≤ r * B * Q ^ k := hc
  · have hn := hB.pos (S.momentClass k)
    have hsn : 0 < Real.sqrt (N (S.momentClass k)) := Real.sqrt_pos.2 (by exact_mod_cast hn)
    have hrn : r ≤ Real.sqrt R * Real.sqrt (N (S.momentClass k)) := by
      rw [show r = Real.sqrt R * Real.sqrt ν from Real.sqrt_mul (by linarith [hB.R_one_le]) ν]
      exact mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt (hB.lower _)) (Real.sqrt_nonneg _)
    have hdiv : r * ∑ j : Fin k, ‖outVec S N W j‖ / Real.sqrt (N (S.momentClass k)) ≤ Real.sqrt R * Sh := by
      rw [← sum_div, mul_div_assoc', div_le_iff₀ hsn]
      nlinarith [mul_le_mul_of_nonneg_right hrn hSh]
    have := P.Lm_nonneg
    calc r * |outMoment S N W k| ≤ r * (B + Lm * (Sμ +
          ∑ j : Fin k, ‖outVec S N W j‖ / Real.sqrt (N (S.momentClass k)))) := by
          gcongr
          exact P.abs_outMoment_le hb hk hn W
      _ = r * B + Lm * (r * Sμ) + Lm * (r * ∑ j : Fin k, ‖outVec S N W j‖ / Real.sqrt (N (S.momentClass k))) := by
          ring
      _ ≤ r * B + Lm * (r * Sμ) + Lm * (Real.sqrt R * Sh) := by gcongr
      _ ≤ r * B + L' * (Sh + r * Sμ) := by
          nlinarith [mul_le_mul_of_nonneg_right hmL (mul_nonneg hr hSμ), mul_le_mul_of_nonneg_right hRm hSh]
      _ ≤ r * B * Q ^ k := hc

/-- The energy induction: `‖h^k‖ + √(Rν) |μ_k| ≤ √(Rν) B Q^k (1+K)` on the operator event. -/
private theorem energy_le (P : FeedbackLipProgram S T L Lm)
    (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B ∧ |S.ψ k 0 0| ≤ B) (hB : Balanced N R ν) (hK0 : 0 ≤ K)
    {W : WIdx S N → ℝ} (hW : W ∈ operatorEvent S N K) :
    ∀ k < T, ‖outVec S N W k‖ + Real.sqrt (R * ν) * |outMoment S N W k| ≤
      Real.sqrt (R * ν) * B * ((1 + K) * (1 + max L (Real.sqrt R * Lm))) ^ k * (1 + K) := by
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    intro hk
    obtain ⟨hI, hμ⟩ := energy_step S P hb hB hK0 W hk fun j hj => ih j hj (hj.trans hk)
    have hO : ‖outVec S N W k‖ ≤ K * ‖inputE S N (execute S N W k)‖ :=
      oriented_operator_bound S W k (input S N (execute S N W k)) hK0 (hW (S.mat k))
    nlinarith [mul_le_mul_of_nonneg_left hI hK0]

/-- Width-uniform energy with moment feedback, unnormalised: on the operator event every executed vector has Euclidean
norm at most `√(Rν) B (1+Λ)^k (1+K)^(k+1)`, `Λ = max(L, √R Lm)`. -/
theorem outVec_norm_le (P : FeedbackLipProgram S T L Lm)
    (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B ∧ |S.ψ k 0 0| ≤ B) (hB : Balanced N R ν) (hK0 : 0 ≤ K)
    {W : WIdx S N → ℝ} (hW : W ∈ operatorEvent S N K) {k : ℕ} (hk : k < T) :
    ‖outVec S N W k‖ ≤ Real.sqrt (R * ν) * (B * (1 + max L (Real.sqrt R * Lm)) ^ k) * (1 + K) ^ (k + 1) := by
  have h := energy_le S P hb hB hK0 hW k hk
  have : 0 ≤ Real.sqrt (R * ν) * |outMoment S N W k| := by positivity
  calc ‖outVec S N W k‖ ≤ Real.sqrt (R * ν) * B * ((1 + K) * (1 + max L (Real.sqrt R * Lm))) ^ k * (1 + K) := by linarith
    _ = _ := by
      rw [mul_pow]
      ring

/-- Width-uniform energy: the normalised norm `‖h^k‖_{2,n}` on the operator event. -/
theorem outVec_rowSize_le (P : FeedbackLipProgram S T L Lm)
    (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B ∧ |S.ψ k 0 0| ≤ B) (hB : Balanced N R ν) (hK0 : 0 ≤ K)
    {W : WIdx S N → ℝ} (hW : W ∈ operatorEvent S N K) {k : ℕ} (hk : k < T) :
    ‖outVec S N W k‖ / Real.sqrt (N (S.outputClass k)) ≤
      Real.sqrt R * (B * (1 + max L (Real.sqrt R * Lm)) ^ k) * (1 + K) ^ (k + 1) := by
  have h := outVec_norm_le S P hb hB hK0 hW hk
  have hν : 0 < Real.sqrt ν := Real.sqrt_pos.2 (by linarith [hB.one_le])
  have hs : Real.sqrt ν ≤ Real.sqrt (N (S.outputClass k)) := Real.sqrt_le_sqrt (hB.lower _)
  have hX : 0 ≤ Real.sqrt R * (B * (1 + max L (Real.sqrt R * Lm)) ^ k) * (1 + K) ^ (k + 1) :=
    mul_nonneg (mul_nonneg (Real.sqrt_nonneg _) (mul_nonneg ((abs_nonneg _).trans (hb k hk).1)
      (pow_nonneg (by positivity [P.L_nonneg]) _))) (pow_nonneg (by linarith) _)
  rw [div_le_iff₀ (hν.trans_le hs)]
  rw [Real.sqrt_mul (by linarith [hB.R_one_le])] at h
  calc ‖outVec S N W k‖ ≤ Real.sqrt R * Real.sqrt ν * (B * (1 + max L (Real.sqrt R * Lm)) ^ k) * (1 + K) ^ (k + 1) := h
    _ = Real.sqrt R * (B * (1 + max L (Real.sqrt R * Lm)) ^ k) * (1 + K) ^ (k + 1) * Real.sqrt ν := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_left hs hX

/-- Width-uniform energy, averaged: the mean absolute coordinate on the operator event. -/
theorem outVec_mean_abs_le (P : FeedbackLipProgram S T L Lm)
    (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B ∧ |S.ψ k 0 0| ≤ B) (hB : Balanced N R ν) (hK0 : 0 ≤ K)
    {W : WIdx S N → ℝ} (hW : W ∈ operatorEvent S N K) {k : ℕ} (hk : k < T) :
    (∑ j, |outVec S N W k j|) / N (S.outputClass k) ≤
      Real.sqrt R * (B * (1 + max L (Real.sqrt R * Lm)) ^ k) * (1 + K) ^ (k + 1) := by
  have hn := hB.pos (S.outputClass k)
  exact (mean_abs_le_rowSize _ hn (next S N W (execute S N W k))).trans
    (outVec_rowSize_le S P hb hB hK0 hW hk)

/-- The pointwise bound for vectors: every seed lies in the operator event at its own `V = opNormMax`. -/
theorem outVec_norm_le_opNormMax (P : FeedbackLipProgram S T L Lm)
    (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B ∧ |S.ψ k 0 0| ≤ B) (hB : Balanced N R ν) (W : WIdx S N → ℝ) {k : ℕ}
    (hk : k < T) :
    ‖outVec S N W k‖ ≤
      Real.sqrt (R * ν) * (B * (1 + max L (Real.sqrt R * Lm)) ^ k) * (1 + opNormMax S N W) ^ (k + 1) :=
  outVec_norm_le S P hb hB (opNormMax_nonneg S N W)
    ((mem_operatorEvent_iff S N (opNormMax_nonneg S N W)).2 le_rfl) hk

/-- The evaluator's `k`-th vector is the zero-padded `outVec`. -/
theorem execute_eq_outVec (W : WIdx S N → ℝ) (k : Fin T) :
    execute S N W T k = Programs.eg (outVec S N W k) := by
  rw [execute_at]
  funext i
  unfold Programs.eg
  split_ifs with h
  · rfl
  · unfold next
    simp only [Spec.outputClass] at h
    split_ifs at h ⊢ <;> simp [Programs.eg, h]

/-- A coordinate of `outVec` is the evaluator's coordinate. -/
theorem outVec_apply (W : WIdx S N → ℝ) {k : ℕ} (hk : k < T) (i : Fin (N (S.outputClass k))) :
    outVec S N W k i = execute S N W T ⟨k, hk⟩ i := by
  rw [execute_eq_outVec]
  simp [Programs.eg]

/-- A coordinate of an executed vector is at most its Euclidean norm. -/
theorem abs_execute_le (W : WIdx S N → ℝ) (k : Fin T) (i : ℕ) :
    |execute S N W T k i| ≤ ‖outVec S N W k‖ := by
  rw [execute_eq_outVec]
  unfold Programs.eg
  split_ifs with h
  · simpa only [Real.norm_eq_abs] using PiLp.norm_apply_le (outVec S N W k) ⟨i, h⟩
  · simp

/-- The W-Lipschitz bound's constant: `(k+1) √R B ((1+K)(1+L))^k`. -/
def lipD (R B L K : ℝ) (k : ℕ) : ℝ := (k + 1) * Real.sqrt R * B * ((1 + K) * (1 + L)) ^ k

omit [DecidableEq C] in
private theorem rowVec_sub (c : C) (x y : ℕ → ℝ) : rowVec N c x - rowVec N c y = rowVec N c (x - y) := rfl

omit [DecidableEq C] in
private theorem rowNorm_sub_comm (c : C) (x y : ℕ → ℝ) : rowNorm N c (x - y) = rowNorm N c (y - x) := by
  simp only [rowNorm, ← rowVec_sub]
  exact norm_sub_rev _ _

/-- One step of the W-Lipschitz bound against an execution with moment maps `ψ'`: `h' - h = A'(x' - x) + (A' - A)x`. -/
private theorem outVec_sub_step (hK0 : 0 ≤ K) (ψ' : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
    {W W' : WIdx S N → ℝ} (hW' : W' ∈ operatorEvent S N K) (k : ℕ) :
    rowNorm N (S.outputClass k)
        (next S N W (execute S N W k) - next { S with ψ := ψ' } N W' (execute { S with ψ := ψ' } N W' k)) ≤
      K * rowNorm N (S.inputClass k)
        (input S N (execute S N W k) - input { S with ψ := ψ' } N (execute { S with ψ := ψ' } N W' k)) +
        factor S N (S.mat k) * Real.sqrt (∑ x, (W x - W' x) ^ 2) * ‖inputE S N (execute S N W k)‖ := by
  set x := input S N (execute S N W k)
  set x' := input { S with ψ := ψ' } N (execute { S with ψ := ψ' } N W' k)
  have hf : 0 ≤ factor S N (S.mat k) := one_div_nonneg.2 (Real.sqrt_nonneg _)
  have hF : 0 ≤ factor S N (S.mat k) * Real.sqrt (∑ x, (W x - W' x) ^ 2) :=
    mul_nonneg hf (Real.sqrt_nonneg _)
  have hd : ∑ i, (W' - W) i ^ 2 = ∑ i, (W i - W' i) ^ 2 := sum_congr rfl fun i _ => by
    rw [Pi.sub_apply]
    ring
  have hD : ∀ v, ‖linearE (factor S N (S.mat k)) (matrix S (W' - W) (S.mat k)) v‖ ≤
      factor S N (S.mat k) * Real.sqrt (∑ x, (W x - W' x) ^ 2) * ‖v‖ := fun v =>
    (linearE_frobenius hf _ v).trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left
      (Real.sqrt_le_sqrt ((matrix_sq_le S (W' - W) _).trans_eq hd)) hf) (norm_nonneg _))
  have h1 : rowNorm N (S.outputClass k) (applyOp S N W' k (x' - x)) ≤ K * rowNorm N (S.inputClass k) (x' - x) :=
    oriented_operator_bound S W' k _ hK0 (hW' (S.mat k))
  have h2 : rowNorm N (S.outputClass k) (applyOp S N (W' - W) k x) ≤
      factor S N (S.mat k) * Real.sqrt (∑ x, (W x - W' x) ^ 2) * rowNorm N (S.inputClass k) x :=
    oriented_operator_bound S (W' - W) k _ hF hD
  have he : next { S with ψ := ψ' } N W' (execute { S with ψ := ψ' } N W' k) - next S N W (execute S N W k) =
      applyOp S N W' k x' - applyOp S N W k x := rfl
  rw [rowNorm_sub_comm, rowNorm_sub_comm (S.inputClass k), he, applyOp_sub]
  exact (norm_add_le (rowVec N (S.outputClass k) _) (rowVec N (S.outputClass k) _)).trans (add_le_add h1 h2)

/-- Feedback stability against an execution at seed `W'` with moment maps `ψ'` within `e` of `ψ`: the vector gap and the
    scaled moment gap grow from the seed gap and from `e`. -/
theorem outVec_outMoment_sub_le_with (P : FeedbackLipProgram S T L Lm)
    (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B ∧ |S.ψ k 0 0| ≤ B) (hB : Balanced N R ν) (hK0 : 0 ≤ K)
    (ψ' : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) {e : ℝ} (he : ∀ k < T, ∀ μ u, |S.ψ k μ u - ψ' k μ u| ≤ e)
    {W W' : WIdx S N → ℝ} (hW : W ∈ operatorEvent S N K) (hW' : W' ∈ operatorEvent S N K) {k : ℕ} (hk : k < T) :
    rowNorm N (S.outputClass k)
        (next S N W (execute S N W k) - next { S with ψ := ψ' } N W' (execute { S with ψ := ψ' } N W' k)) +
        Real.sqrt ν * |outMoment S N W k - outMoment { S with ψ := ψ' } N W' k| ≤
      (k + 1) * (Real.sqrt R * B * Real.sqrt (∑ x, (W x - W' x) ^ 2) + Real.sqrt ν * e) *
        ((1 + K) * (1 + max L (Real.sqrt R * Lm))) ^ k := by
  have hL := P.L_nonneg
  have hB0 : 0 ≤ B := (abs_nonneg _).trans (hb 0 (Nat.zero_lt_of_lt hk)).1
  have he0 : 0 ≤ e := (abs_nonneg _).trans (he 0 (Nat.zero_lt_of_lt hk) 0 0)
  have hR1 : 1 ≤ Real.sqrt R := Real.one_le_sqrt.2 hB.R_one_le
  have hν : 0 < Real.sqrt ν := Real.sqrt_pos.2 (by linarith [hB.one_le])
  set S' := { S with ψ := ψ' }
  set L' := max L (Real.sqrt R * Lm)
  set Q := (1 + K) * (1 + L')
  set d := Real.sqrt (∑ x, (W x - W' x) ^ 2)
  set c := Real.sqrt R * B * d + Real.sqrt ν * e with hcdef
  have hLm := P.Lm_nonneg
  have hLL : L ≤ L' := le_max_left _ _
  have hRm : Real.sqrt R * Lm ≤ L' := le_max_right _ _
  have hmL : Lm ≤ L' := (le_mul_of_one_le_left hLm hR1).trans hRm
  have hL' : 0 ≤ L' := hL.trans hLL
  have hd : 0 ≤ d := Real.sqrt_nonneg _
  have hc : 0 ≤ c := by positivity
  have hQ1 : 1 ≤ Q := by nlinarith
  let g (j : ℕ) := rowNorm N (S.outputClass j) (next S N W (execute S N W j) - next S' N W' (execute S' N W' j))
  suffices h : ∀ k < T, g k + Real.sqrt ν * |outMoment S N W k - outMoment S' N W' k| ≤ (k + 1) * c * Q ^ k from
    h k hk
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    intro hk
    set Dh := ∑ j : Fin k, g j
    set Dμ := ∑ b : Fin k, |outMoment S N W b - outMoment S' N W' b|
    have hDh : 0 ≤ Dh := sum_nonneg fun _ _ => norm_nonneg _
    have hDμ : 0 ≤ Dμ := sum_nonneg fun _ _ => abs_nonneg _
    -- the earlier gaps
    have hsum : Dh + Real.sqrt ν * Dμ ≤ k * c * ∑ j ∈ range k, Q ^ j := by
      rw [mul_sum, ← sum_add_distrib, mul_sum,
        ← Fin.sum_univ_eq_sum_range (fun j => (k : ℝ) * c * Q ^ j)]
      refine sum_le_sum fun j _ => (ih j j.isLt (j.isLt.trans hk)).trans ?_
      have hj : (j : ℝ) + 1 ≤ k := by exact_mod_cast Nat.succ_le_of_lt j.isLt
      exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hj hc) (by positivity)
    -- the input gap is at most `L' (Dh + √ν Dμ)`, the moment gap at most `√ν e` more
    have hin : Real.sqrt (N (S.inputClass k)) ≤ Real.sqrt R * Real.sqrt ν := by
      rw [← Real.sqrt_mul (by linarith [hB.R_one_le])]
      exact Real.sqrt_le_sqrt (hB.upper _)
    have hx : rowNorm N (S.inputClass k) (input S N (execute S N W k) - input S' N (execute S' N W' k)) ≤
        L' * (Dh + Real.sqrt ν * Dμ) :=
      calc _ ≤ Lm * (Real.sqrt (N (S.inputClass k)) * Dμ) + L * Dh := P.inputE_execute_sub_le ψ' hk W W'
        _ ≤ Lm * (Real.sqrt R * Real.sqrt ν * Dμ) + L * Dh := by gcongr
        _ ≤ L' * (Dh + Real.sqrt ν * Dμ) := by
          nlinarith [mul_le_mul_of_nonneg_right hLL hDh,
            mul_le_mul_of_nonneg_right hRm (mul_nonneg hν.le hDμ)]
    have hn := hB.pos (S.momentClass k)
    have hsn : Real.sqrt ν ≤ Real.sqrt (N (S.momentClass k)) := Real.sqrt_le_sqrt (hB.lower _)
    have hdiv : Real.sqrt ν * ∑ j : Fin k, g j / Real.sqrt (N (S.momentClass k)) ≤ Dh := by
      rw [← sum_div, mul_div_assoc', div_le_iff₀ (hν.trans_le hsn), mul_comm]
      exact mul_le_mul_of_nonneg_left hsn hDh
    have hμ : Real.sqrt ν * |outMoment S N W k - outMoment S' N W' k| ≤
        Real.sqrt ν * e + L' * (Dh + Real.sqrt ν * Dμ) :=
      calc _ ≤ Real.sqrt ν * (e + Lm * (Dμ + ∑ j : Fin k, g j / Real.sqrt (N (S.momentClass k)))) := by
            gcongr
            exact P.abs_outMoment_sub_le ψ' hk hn (he k hk) W W'
        _ = Real.sqrt ν * e + Lm * (Real.sqrt ν * Dμ) +
            Lm * (Real.sqrt ν * ∑ j : Fin k, g j / Real.sqrt (N (S.momentClass k))) := by ring
        _ ≤ Real.sqrt ν * e + Lm * (Real.sqrt ν * Dμ) + Lm * Dh := by gcongr
        _ ≤ Real.sqrt ν * e + L' * (Dh + Real.sqrt ν * Dμ) := by
          nlinarith [mul_le_mul_of_nonneg_right hmL (add_nonneg hDh (mul_nonneg hν.le hDμ))]
    -- the forcing `factor · ‖ΔW‖ · ‖x‖ ≤ √R B d Q^k`
    have hI := (energy_step S P hb hB hK0 W hk fun j hj =>
      energy_le S P hb hB hK0 hW j (hj.trans hk)).1
    have hf : 0 ≤ factor S N (S.mat k) := one_div_nonneg.2 (Real.sqrt_nonneg _)
    have hforce : factor S N (S.mat k) * d * ‖inputE S N (execute S N W k)‖ ≤ Real.sqrt R * B * d * Q ^ k :=
      calc _ ≤ factor S N (S.mat k) * d * (Real.sqrt (R * ν) * B * Q ^ k) :=
            mul_le_mul_of_nonneg_left hI (mul_nonneg hf hd)
        _ = factor S N (S.mat k) * Real.sqrt (R * ν) * (B * d * Q ^ k) := by ring
        _ ≤ Real.sqrt R * (B * d * Q ^ k) :=
            mul_le_mul_of_nonneg_right (factor_mul_sqrt_le S hB (S.mat k)) (by positivity)
        _ = Real.sqrt R * B * d * Q ^ k := by ring
    have hs : g k ≤ K * rowNorm N (S.inputClass k) (input S N (execute S N W k) - input S' N (execute S' N W' k)) +
        factor S N (S.mat k) * d * ‖inputE S N (execute S N W k)‖ := outVec_sub_step S hK0 ψ' hW' k
    have hG := geom_sum_mul Q k
    have hKL : (1 + K) * L' ≤ Q - 1 := by nlinarith
    have hY0 : 0 ≤ Dh + Real.sqrt ν * Dμ := by positivity
    have hkc : 0 ≤ (k : ℝ) * c := by positivity
    have hcQ : c * Q ^ k = Real.sqrt R * B * d * Q ^ k + Real.sqrt ν * e * Q ^ k := by
      rw [hcdef]
      ring
    have he' : Real.sqrt ν * e ≤ Real.sqrt ν * e * Q ^ k :=
      le_mul_of_one_le_right (mul_nonneg hν.le he0) (one_le_pow₀ hQ1)
    nlinarith [mul_le_mul_of_nonneg_left hx hK0, mul_le_mul_of_nonneg_right hKL hY0,
      mul_le_mul_of_nonneg_left hsum (by linarith : 0 ≤ Q - 1)]

/-- Feedback stability (`outVec_outMoment_sub_le_with` at `e = 0`) controls the vector gap and the scaled moment gap in
    the same induction. -/
theorem outVec_outMoment_sub_le (P : FeedbackLipProgram S T L Lm)
    (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B ∧ |S.ψ k 0 0| ≤ B) (hB : Balanced N R ν) (hK0 : 0 ≤ K)
    {W W' : WIdx S N → ℝ} (hW : W ∈ operatorEvent S N K) (hW' : W' ∈ operatorEvent S N K) {k : ℕ} (hk : k < T) :
    ‖outVec S N W k - outVec S N W' k‖ + Real.sqrt ν * |outMoment S N W k - outMoment S N W' k| ≤
      lipD R B (max L (Real.sqrt R * Lm)) K k * Real.sqrt (∑ x, (W x - W' x) ^ 2) :=
  (outVec_outMoment_sub_le_with S P hb hB hK0 S.ψ (e := 0) (fun _ _ _ _ => by simp) hW hW' hk).trans_eq (by
    unfold lipD
    ring)

/-- On the operator event the vector output is `lipD`-Lipschitz in the raw Gaussian entries. -/
theorem outVec_sub_norm_le (P : FeedbackLipProgram S T L Lm)
    (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B ∧ |S.ψ k 0 0| ≤ B) (hB : Balanced N R ν) (hK0 : 0 ≤ K)
    {W W' : WIdx S N → ℝ} (hW : W ∈ operatorEvent S N K) (hW' : W' ∈ operatorEvent S N K) {k : ℕ} (hk : k < T) :
    ‖outVec S N W k - outVec S N W' k‖ ≤
      lipD R B (max L (Real.sqrt R * Lm)) K k * Real.sqrt (∑ x, (W x - W' x) ^ 2) :=
  (le_add_of_nonneg_right (mul_nonneg (Real.sqrt_nonneg ν) (abs_nonneg _))).trans
    (outVec_outMoment_sub_le S P hb hB hK0 hW hW' hk)

/-! ### The generic real-ratio argument's hypotheses for the shipped evaluator -/

/-- The initial-array Lipschitz hypothesis holds with any constants:
    there are no initial arrays, so there is no ξ to vary. -/
theorem execute_xiLipschitz (T : ℕ) (k : Fin T) (K H : ℝ) :
    XiLipschitz S (Fin.elim0 : Fin 0 → C) (S.outputClass k) K H (executeStat S N T k) := by
  intro W _ ξ ξ' i
  simp [executeStat]

/-- Boundedness (M) of the executed coordinates on the operator event. -/
theorem execute_bounded (P : FeedbackLipProgram S T L Lm)
    (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B ∧ |S.ψ k 0 0| ≤ B)
    (hB : Balanced N R ν) (hK0 : 0 ≤ K) (k : Fin T) :
    ∀ ξ i, ∃ B', ∀ W ∈ operatorEvent S N K, |executeStat S N T k W ξ i| ≤ B' := fun _ i =>
  ⟨_, fun W hW => (abs_execute_le S W k i).trans (outVec_norm_le S P hb hB hK0 hW k.isLt)⟩

/-- (B7) for the executed coordinates, with `E = √R B (1+max(L, √R Lm))^k (1+K)^(k+1)`. -/
theorem execute_average_bound (P : FeedbackLipProgram S T L Lm)
    (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B ∧ |S.ψ k 0 0| ≤ B)
    (hB : Balanced N R ν) (hK0 : 0 ≤ K) (k : Fin T) :
    ∀ W ∈ operatorEvent S N K, ∀ ξ : Fin 0 → ℕ → ℝ,
      (∑ j : Fin (N (S.outputClass k)), |executeStat S N T k W ξ j|) / N (S.outputClass k) ≤
        Real.sqrt R * (B * (1 + max L (Real.sqrt R * Lm)) ^ (k : ℕ)) * (1 + K) ^ ((k : ℕ) + 1) *
          (1 + ∑ r, rowSize N ((Fin.elim0 : Fin 0 → C) r) (ξ r)) := by
  intro W hW ξ
  have he : ∀ j : Fin (N (S.outputClass k)), executeStat S N T k W ξ j = outVec S N W k j := fun j => by
    simp [executeStat, execute_eq_outVec, Programs.eg]
  simp only [he, univ_eq_empty, sum_empty, add_zero, mul_one]
  exact outVec_mean_abs_le S P hb hB hK0 hW k.isLt

/-- The averaged bound's deterministic part for the shipped evaluator:
    `eventMean_abs_le` with no program hypotheses left. -/
theorem eventMean_execute_abs_le (P : FeedbackLipProgram S T L Lm)
    (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B ∧ |S.ψ k 0 0| ≤ B)
    (hB : Balanced N R ν) (hK0 : 0 ≤ K) (hP : 0 < law S N (operatorEvent S N K)) (k : Fin T)
    (i : Fin (N (S.outputClass k))) :
    |eventMean S N K (fun W => execute S N W T k i)| ≤
      Real.sqrt R * (B * (1 + max L (Real.sqrt R * Lm)) ^ (k : ℕ)) * (1 + K) ^ ((k : ℕ) + 1) := by
  have hn := hB.pos (S.outputClass k)
  have h := eventMean_abs_le S (Fin.elim0 : Fin 0 → C) (S.outputClass k) (executeStat S N T k) le_rfl hn
    (execute_equivariant S T k) (execute_xiLipschitz S T k K 0)
    (fun _ i => (continuous_execute_feedback S N (fun _ hj => P.continuous_input hj)
      (fun _ hb => P.continuous_moment hb) T le_rfl k i).measurable)
    (execute_bounded S P hb hB hK0 k) hP
    (execute_average_bound S P hb hB hK0 k) Fin.elim0 i
  simpa [executeStat] using h

#print axioms outVec_norm_le
#print axioms outVec_rowSize_le
#print axioms outVec_mean_abs_le
#print axioms outVec_norm_le_opNormMax
#print axioms execute_eq_outVec
#print axioms outVec_outMoment_sub_le
#print axioms outVec_sub_norm_le
#print axioms execute_xiLipschitz
#print axioms execute_bounded
#print axioms execute_average_bound
#print axioms eventMean_execute_abs_le

end TensorEngine.VardimReal
