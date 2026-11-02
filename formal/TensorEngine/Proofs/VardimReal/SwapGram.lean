import TensorEngine.Proofs.VardimReal.SwapLp

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} [DecidableEq C] (S : Spec C) {N : C → ℕ}

omit [DecidableEq C] in
private theorem linearE_permute (π : CoordinatePerm N) (W : WIdx S N → ℝ) (w : Fin S.M)
    (x : Vec (N (S.source w))) (i : Fin (N (S.target w))) :
    linearE (factor S N w) (matrix S (permuteWeights S π W) w)
        (WithLp.toLp 2 fun j => x (π (S.source w) j)) i =
      linearE (factor S N w) (matrix S W w) x (π (S.target w) i) := by
  simp only [linearE_apply]
  congr 1
  exact Equiv.sum_comp (π (S.source w)) (fun j => W ⟨w, π (S.target w) i, j⟩ * x j)

omit [DecidableEq C] in
private theorem linearT_permute (π : CoordinatePerm N) (W : WIdx S N → ℝ) (w : Fin S.M)
    (y : Vec (N (S.target w))) (i : Fin (N (S.source w))) :
    Ops.linearT (factor S N w) (matrix S (permuteWeights S π W) w) (fun j => y (π (S.target w) j)) i =
      Ops.linearT (factor S N w) (matrix S W w) y (π (S.source w) i) := by
  rw [Ops.linearT_apply, Ops.linearT_apply]
  congr 1
  exact Equiv.sum_comp (π (S.target w)) (fun j => y j * W ⟨w, j, π (S.source w) i⟩)

/-- `AᵀAx` for the matrix `A` of instruction matrix `w`, with the engine's fused factor on both passes. -/
def gramE (N : C → ℕ) (w : Fin S.M) (W : WIdx S N → ℝ) (x : Vec (N (S.source w))) :
    Vec (N (S.source w)) :=
  WithLp.toLp 2 (Ops.linearT (factor S N w) (matrix S W w)
    (linearE (factor S N w) (matrix S W w) x))

/-- Coordinates of `AᵀAξ₀` in natural (padded) coordinates, for one initial array of class `source w`. -/
def gramStat (N : C → ℕ) (w : Fin S.M) (W : WIdx S N → ℝ) (ξ : Fin 1 → ℕ → ℝ) : ℕ → ℝ :=
  extend (gramE S N w W (rowVec N (S.source w) (ξ 0)))

/-- The single initial array lives in the source class of the matrix. -/
abbrev gramClass (w : Fin S.M) : Fin 1 → C := fun _ => S.source w

omit [DecidableEq C] in
private theorem gramE_permute (π : CoordinatePerm N) (W : WIdx S N → ℝ) (w : Fin S.M)
    (x : Vec (N (S.source w))) (i : Fin (N (S.source w))) :
    gramE S N w (permuteWeights S π W) (WithLp.toLp 2 fun j => x (π (S.source w) j)) i =
      gramE S N w W x (π (S.source w) i) := by
  have h1 : linearE (factor S N w) (matrix S (permuteWeights S π W) w)
      (WithLp.toLp 2 fun j => x (π (S.source w) j)) =
      WithLp.toLp 2 fun j => linearE (factor S N w) (matrix S W w) x (π (S.target w) j) := by
    ext j
    exact linearE_permute S π W w x j
  simp only [gramE, PiLp.toLp_apply, h1]
  exact linearT_permute S π W w (linearE (factor S N w) (matrix S W w) x) i

omit [DecidableEq C] in
/-- Equivariance (E) of `AᵀAξ`, re-proved from the evaluator's two linear primitives. -/
theorem gram_equivariant (w : Fin S.M) : Equivariant S (gramClass S w) (S.source w) (gramStat S N w) := by
  intro π W ξ i
  have hx : rowVec N (S.source w) (permuteInit (gramClass S w) π ξ 0) =
      WithLp.toLp 2 fun j => rowVec N (S.source w) (ξ 0) (π (S.source w) j) := by
    ext j
    simp [rowVec, permuteInit, relabel]
  simp only [gramStat, extend, dite_eq_left i.isLt, dite_eq_left (π (S.source w) i).isLt, hx]
  exact gramE_permute S π W w _ i

omit [DecidableEq C] in
private theorem gramE_sub (w : Fin S.M) (W : WIdx S N → ℝ) (x y : Vec (N (S.source w))) :
    gramE S N w W (x - y) = gramE S N w W x - gramE S N w W y := by
  ext i
  simp [gramE, linearE_apply, Ops.linearT_apply, mul_sub, sub_mul, Finset.sum_sub_distrib]

omit [DecidableEq C] in
/-- On the operator event, `AᵀA` has operator norm at most `K²`. -/
theorem gramE_norm_le (w : Fin S.M) {K : ℝ} (hK : 0 ≤ K) {W : WIdx S N → ℝ}
    (hW : W ∈ operatorEvent S N K) (x : Vec (N (S.source w))) : ‖gramE S N w W x‖ ≤ K ^ 2 * ‖x‖ := by
  have h1 := transpose_operator_bound (factor S N w) (matrix S W w) hK (hW w)
    (linearE (factor S N w) (matrix S W w) x)
  have h2 := hW w x
  calc ‖gramE S N w W x‖ ≤ K * ‖linearE (factor S N w) (matrix S W w) x‖ := h1
    _ ≤ K * (K * ‖x‖) := mul_le_mul_of_nonneg_left h2 hK
    _ = K ^ 2 * ‖x‖ := by ring

omit [DecidableEq C] in
private theorem gramStat_eq (w : Fin S.M) (W : WIdx S N → ℝ) (ξ : Fin 1 → ℕ → ℝ)
    (i : Fin (N (S.source w))) :
    gramStat S N w W ξ i = gramE S N w W (rowVec N (S.source w) (ξ 0)) i := by
  simp [gramStat, extend, i.isLt]

omit [DecidableEq C] in
/-- The ξ-Lipschitz bound (3.9) for `AᵀAξ` with `H = K²`. -/
theorem gram_xiLipschitz (w : Fin S.M) {K : ℝ} (hK : 0 ≤ K) :
    XiLipschitz S (gramClass S w) (S.source w) K (K ^ 2) (gramStat S N w) := by
  intro W hW ξ ξ' i
  have hd : rowVec N (S.source w) (ξ 0) - rowVec N (S.source w) (ξ' 0) =
      rowVec N (S.source w) (fun k => ξ 0 k - ξ' 0 k) := by
    ext k
    rfl
  rw [gramStat_eq, gramStat_eq, ← PiLp.sub_apply, ← gramE_sub, hd, Fin.sum_univ_one]
  have h := (PiLp.norm_apply_le (gramE S N w W (rowVec N (S.source w) fun k => ξ 0 k - ξ' 0 k)) i).trans
    (gramE_norm_le S w hK hW _)
  rwa [Real.norm_eq_abs] at h

omit [DecidableEq C] in
/-- Measurability (M) of `AᵀAξ`: every coordinate is a polynomial in the Gaussian entries. -/
theorem gram_measurable (w : Fin S.M) (ξ : Fin 1 → ℕ → ℝ) (i : ℕ) :
    Measurable fun W : WIdx S N → ℝ => gramStat S N w W ξ i := by
  apply Continuous.measurable
  unfold gramStat extend
  split_ifs with hi
  · simp only [gramE, linearE_apply, Ops.linearT_apply, matrix]
    fun_prop
  · exact continuous_const

omit [DecidableEq C] in
/-- Boundedness (M) of `AᵀAξ` on the event, fixing the initial array. -/
theorem gram_bounded (w : Fin S.M) {K : ℝ} (hK : 0 ≤ K) (ξ : Fin 1 → ℕ → ℝ) (i : ℕ) :
    ∀ W ∈ operatorEvent S N K, |gramStat S N w W ξ i| ≤ K ^ 2 * ‖rowVec N (S.source w) (ξ 0)‖ := by
  intro W hW
  unfold gramStat extend
  split_ifs with hi
  · have h := (PiLp.norm_apply_le (gramE S N w W (rowVec N (S.source w) (ξ 0))) ⟨i, hi⟩).trans
      (gramE_norm_le S w hK hW _)
    rwa [Real.norm_eq_abs] at h
  · simp only [abs_zero]
    positivity

omit [DecidableEq C] in
/-- (B7) for `AᵀAξ` with `E = K²`: the norm bound `‖AᵀAξ‖_{2,n} ≤ K²‖ξ‖_{2,n}` and the constant `1` in `e`. -/
theorem gram_average_bound (w : Fin S.M) {K : ℝ} (hK : 0 ≤ K) (hn : 0 < N (S.source w)) :
    ∀ W ∈ operatorEvent S N K, ∀ ξ : Fin 1 → ℕ → ℝ,
      (∑ j : Fin (N (S.source w)), |gramStat S N w W ξ j|) / N (S.source w) ≤
        K ^ 2 * (1 + ∑ r, rowSize N (gramClass S w r) (ξ r)) := by
  intro W hW ξ
  have h1 := mean_abs_le_rowSize (S.source w) hn (gramStat S N w W ξ)
  have h2 : rowSize N (S.source w) (gramStat S N w W ξ) ≤ K ^ 2 * rowSize N (S.source w) (ξ 0) := by
    have hv : rowVec N (S.source w) (gramStat S N w W ξ) = gramE S N w W (rowVec N (S.source w) (ξ 0)) := by
      ext j
      simp [rowVec, gramStat_eq]
    rw [rowSize, rowNorm, hv, rowSize, rowNorm, ← mul_div_assoc]
    exact div_le_div_of_nonneg_right (gramE_norm_le S w hK hW _) (Real.sqrt_nonneg _)
  rw [Fin.sum_univ_one]
  have h3 : 0 ≤ rowSize N (S.source w) (ξ 0) := div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)
  nlinarith [sq_nonneg K]

/-- Equation (3.13) for `AᵀAξ` with constant `√2·K²`: the concrete instance round C uses of the swap bound. -/
theorem gram_swap_bound (w : Fin S.M) {K : ℝ} (hK : 0 ≤ K)
    (hP : 0 < law S N (operatorEvent S N K)) (ξ : Fin 1 → ℕ → ℝ) (i j : Fin (N (S.source w))) :
    |eventMean S N K (fun W => gramStat S N w W ξ i) - eventMean S N K (fun W => gramStat S N w W ξ j)| ≤
      Real.sqrt 2 * K ^ 2 * |ξ 0 i - ξ 0 j| := by
  have h := eventMean_swap_bound S (gramClass S w) (S.source w) (gramStat S N w)
    (gram_equivariant S w) (gram_xiLipschitz S w hK) (gram_measurable S w)
    (fun ξ i => ⟨_, gram_bounded S w hK ξ i⟩) hP ξ i j
  simpa using h

/-- Equation (3.14), pointwise part, for `AᵀAξ` (`E = H = K²`), for round C of the VarDim moment theorem. -/
theorem gram_mean_bound (w : Fin S.M) {K : ℝ} (hK : 0 ≤ K) (hn : 0 < N (S.source w))
    (hP : 0 < law S N (operatorEvent S N K)) (ξ : Fin 1 → ℕ → ℝ) (i : Fin (N (S.source w))) :
    |eventMean S N K (fun W => gramStat S N w W ξ i)| ≤
      K ^ 2 * (1 + rowSize N (S.source w) (ξ 0)) +
        Real.sqrt 2 * K ^ 2 * (|ξ 0 i| + rowSize N (S.source w) (ξ 0)) := by
  have h := eventMean_abs_le S (gramClass S w) (S.source w) (gramStat S N w) (sq_nonneg K) hn
    (gram_equivariant S w) (gram_xiLipschitz S w hK) (gram_measurable S w)
    (fun ξ i => ⟨_, gram_bounded S w hK ξ i⟩) hP (gram_average_bound S w hK hn) ξ i
  simpa using h

/-- Equation (3.14) in `L^p(ξ)` for `AᵀAξ`, `(K² + 2√2K²)(1 + I)`, from moments of one initial array;
the mean bound of round C of the VarDim moment theorem. -/
theorem gram_mean_lp (w : Fin S.M) {K : ℝ} (hK : 0 ≤ K) (hN : ∀ d, 0 < N d)
    (hP : 0 < law S N (operatorEvent S N K))
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (X : Ω → Fin 1 → ℕ → ℝ) {p : ℝ} (hp : 2 ≤ p) {I : ℝ} (hI0 : 0 ≤ I)
    (hX : ∀ j : Fin (N (S.source w)), AEStronglyMeasurable (fun ω => X ω 0 j) μ)
    (hI : ∀ j : Fin (N (S.source w)), eLpNorm (fun ω => X ω 0 j) (ENNReal.ofReal p) μ ≤ ENNReal.ofReal I)
    (i : Fin (N (S.source w)))
    (hmeas : AEStronglyMeasurable (fun ω => eventMean S N K (fun W => gramStat S N w W (X ω) i)) μ) :
    eLpNorm (fun ω => eventMean S N K (fun W => gramStat S N w W (X ω) i)) (ENNReal.ofReal p) μ ≤
      ENNReal.ofReal ((K ^ 2 + 2 * Real.sqrt 2 * K ^ 2) * (1 + I)) := by
  have h := eventMean_lp S (gramClass S w) (S.source w) (gramStat S N w) (sq_nonneg K) (sq_nonneg K) hN
    (gram_equivariant S w) (gram_xiLipschitz S w hK) (gram_measurable S w)
    (fun ξ i => ⟨_, gram_bounded S w hK ξ i⟩) hP (gram_average_bound S w hK (hN _)) μ X hp
    (fun _ => I) (fun _ => hI0)
    (fun r => by
      rw [Fin.fin_one_eq_zero r]
      exact hX)
    (fun r => by
      rw [Fin.fin_one_eq_zero r]
      exact hI) i hmeas
  simpa using h

/-- The shipped evaluator's executed vectors as a ξ-free statistic (no initial arrays). -/
def executeStat (N : C → ℕ) (T : ℕ) (k : Fin T) :
    (WIdx S N → ℝ) → (Fin 0 → ℕ → ℝ) → ℕ → ℝ :=
  fun W _ => execute S N W T k

/-- Equivariance (E) of the executed vectors, which is `execute_permute` itself. -/
theorem execute_equivariant (T : ℕ) (k : Fin T) :
    Equivariant S (Fin.elim0 : Fin 0 → C) (S.outputClass k) (executeStat S N T k) := by
  intro π W ξ i
  have h : execute S N (permuteWeights S π W) T k i =
      execute S N W T k (relabel π (S.outputClass k) i) :=
    congrFun (congrFun (execute_permute S π W T) k) i
  simp only [executeStat, h, relabel, dite_eq_left i.isLt]

/-- Case `μ_i = μ_j` of (3.12) for the shipped evaluator: all coordinates of an executed vector have
the same mean on the operator event. -/
theorem eventMean_execute {T : ℕ} {L : ℝ} (P : LipschitzProgram S T L) (K : ℝ) (k : Fin T)
    (i j : Fin (N (S.outputClass k))) :
    eventMean S N K (fun W => execute S N W T k i) = eventMean S N K (fun W => execute S N W T k j) := by
  have h := eventMean_swap S (Fin.elim0 : Fin 0 → C) (S.outputClass k) (executeStat S N T k) K
    (execute_equivariant S T k) (fun _ i => (continuous_execute S N P T le_rfl k i).measurable)
    (fun r => r.elim0) i j
  exact h

#print axioms gram_equivariant
#print axioms gram_xiLipschitz
#print axioms gram_swap_bound
#print axioms gram_mean_bound
#print axioms gram_mean_lp
#print axioms eventMean_execute

end TensorEngine.VardimReal
