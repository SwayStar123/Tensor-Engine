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
      linearE (factor S N w) (matrix S W w) x (π (S.target w) i) :=
  linear_permute S π W w (fun j => x j) (factor S N w) i

/-- `AᵀAx` for the matrix `A` of instruction matrix `w`, hand-built from the evaluator's primitives
(`linearE`, `Ops.linearT`) with the fused factor on both passes; the shipped `execute` has no initial arrays,
so this is not an executed quantity. -/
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
  exact linearT_permute S π W w (linearE (factor S N w) (matrix S W w) x) (factor S N w) i

omit [DecidableEq C] in
/-- Equivariance (E) of `AᵀAξ`, re-proved from the evaluator's two linear primitives. -/
theorem gram_equivariant (w : Fin S.M) : Equivariant S (gramClass S w) (S.source w) (gramStat S N w) := by
  intro π W ξ i
  have hx : rowVec N (S.source w) (permuteInit (gramClass S w) π ξ 0) =
      WithLp.toLp 2 fun j => rowVec N (S.source w) (ξ 0) (π (S.source w) j) := by
    ext j
    simp [rowVec, permuteInit, coordinateMap]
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
/-- Joint measurability of `AᵀAξ` in the Gaussian entries and the initial array: every coordinate is a
polynomial in them. -/
theorem gram_jointMeasurable (w : Fin S.M) (i : ℕ) :
    Measurable fun p : (WIdx S N → ℝ) × (Fin 1 → ℕ → ℝ) => gramStat S N w p.1 p.2 i := by
  unfold gramStat extend
  split_ifs with hi
  · have hW : ∀ x, Measurable fun p : (WIdx S N → ℝ) × (Fin 1 → ℕ → ℝ) => p.1 x := fun x =>
      (measurable_pi_apply x).comp measurable_fst
    have hξ : ∀ k, Measurable fun p : (WIdx S N → ℝ) × (Fin 1 → ℕ → ℝ) => p.2 0 k := fun k =>
      (measurable_snd.eval (a := 0)).eval
    simp only [gramE, linearE_apply, Ops.linearT_apply, matrix, rowVec]
    fun_prop
  · exact measurable_const

omit [DecidableEq C] in
/-- Measurability (M) of `AᵀAξ` in the Gaussian entries, for a fixed initial array. -/
theorem gram_measurable (w : Fin S.M) (ξ : Fin 1 → ℕ → ℝ) (i : ℕ) :
    Measurable fun W : WIdx S N → ℝ => gramStat S N w W ξ i := by
  have h := gram_jointMeasurable (N := N) S w i
  exact h.comp (f := fun W : WIdx S N → ℝ => (W, ξ)) (measurable_id.prodMk measurable_const)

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

/-- Equation (3.13) for `AᵀAξ` with constant `√2·K²`. -/
theorem gram_swap_bound (w : Fin S.M) {K : ℝ} (hK : 0 ≤ K)
    (hP : 0 < law S N (operatorEvent S N K)) (ξ : Fin 1 → ℕ → ℝ) (i j : Fin (N (S.source w))) :
    |eventMean S N K (fun W => gramStat S N w W ξ i) - eventMean S N K (fun W => gramStat S N w W ξ j)| ≤
      Real.sqrt 2 * K ^ 2 * |ξ 0 i - ξ 0 j| := by
  have h := eventMean_swap_bound S (gramClass S w) (S.source w) (gramStat S N w)
    (gram_equivariant S w) (gram_xiLipschitz S w hK) (gram_measurable S w)
    (fun ξ i => ⟨_, gram_bounded S w hK ξ i⟩) hP ξ i j
  simpa using h

/-- Equation (3.14), pointwise part, for `AᵀAξ` (`E = H = K²`). -/
theorem gram_mean_bound (w : Fin S.M) {K : ℝ} (hK : 0 ≤ K) (hn : 0 < N (S.source w))
    (hP : 0 < law S N (operatorEvent S N K)) (ξ : Fin 1 → ℕ → ℝ) (i : Fin (N (S.source w))) :
    |eventMean S N K (fun W => gramStat S N w W ξ i)| ≤
      K ^ 2 * (1 + rowSize N (S.source w) (ξ 0)) +
        Real.sqrt 2 * K ^ 2 * (|ξ 0 i| + rowSize N (S.source w) (ξ 0)) := by
  have h := eventMean_abs_le S (gramClass S w) (S.source w) (gramStat S N w) (sq_nonneg K) hn
    (gram_equivariant S w) (gram_xiLipschitz S w hK) (gram_measurable S w)
    (fun ξ i => ⟨_, gram_bounded S w hK ξ i⟩) hP (gram_average_bound S w hK hn) ξ i
  simpa using h

/-- Equation (3.14) in `L^p(ξ)` for `AᵀAξ`, `(K² + 2√2K²)(1 + I)`, from moments of one initial array. -/
theorem gram_mean_lp (w : Fin S.M) {K : ℝ} (hK : 0 ≤ K) (hN : ∀ d, 0 < N d)
    (hP : 0 < law S N (operatorEvent S N K))
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (X : Ω → Fin 1 → ℕ → ℝ) (hX : AEMeasurable X μ) {p : ℝ} (hp : 2 ≤ p) {I : ℝ} (hI0 : 0 ≤ I)
    (hI : ∀ j : Fin (N (S.source w)), eLpNorm (fun ω => X ω 0 j) (ENNReal.ofReal p) μ ≤ ENNReal.ofReal I)
    (i : Fin (N (S.source w))) :
    eLpNorm (fun ω => eventMean S N K (fun W => gramStat S N w W (X ω) i)) (ENNReal.ofReal p) μ ≤
      ENNReal.ofReal ((K ^ 2 + 2 * Real.sqrt 2 * K ^ 2) * (1 + I)) := by
  have h := eventMean_lp S (gramClass S w) (S.source w) (gramStat S N w) (sq_nonneg K) (sq_nonneg K) hN
    (gram_equivariant S w) (gram_xiLipschitz S w hK) (gram_jointMeasurable S w)
    (fun ξ i => ⟨_, gram_bounded S w hK ξ i⟩) hP (gram_average_bound S w hK (hN _)) μ X hX hp
    (fun _ => I) (fun _ => hI0)
    (fun r => by
      rw [Fin.fin_one_eq_zero r]
      exact hI) i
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
      execute S N W T k (coordinateMap π (S.outputClass k) i) :=
    congrFun (congrFun (execute_permute S π W T) k) i
  simp only [executeStat, h, coordinateMap, dite_eq_left i.isLt]

/-- Case `μ_i = μ_j` of (3.12) for the shipped evaluator (no initial arrays): all coordinates of an executed
vector have the same mean on the operator event. -/
theorem eventMean_execute {T : ℕ} {L : ℝ} (P : LipschitzProgram S T L) (K : ℝ) (k : Fin T)
    (i j : Fin (N (S.outputClass k))) :
    eventMean S N K (fun W => execute S N W T k i) = eventMean S N K (fun W => execute S N W T k j) := by
  exact eventMean_swap S (Fin.elim0 : Fin 0 → C) (S.outputClass k) (executeStat S N T k) K
    (execute_equivariant S T k) (fun _ i => (continuous_execute S N P T le_rfl k i).measurable)
    (fun r => r.elim0) i j

#print axioms gram_equivariant
#print axioms gram_jointMeasurable
#print axioms gram_xiLipschitz
#print axioms gram_swap_bound
#print axioms gram_mean_bound
#print axioms gram_mean_lp
#print axioms eventMean_execute

end TensorEngine.VardimReal
