import TensorEngine.Proofs.LearningRateTransfer.MeasurableArgmin
import TensorEngine.Proofs.LearningRateTransfer.TrainTransfer

/-! A measurable compact argmin selector for the executed squared-loss network at every horizon. -/

open MeasureTheory
open TensorEngine.Programs TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.LearningRateTransfer

private lemma initial_gvar {M n : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : InMap)
    (Ws : Idx M n → ℝ) (i : Fin n) (k : ℕ) : ∀ K (hk : k < K),
    GenX.gvarsT mat tr X n K Ws i ⟨k, hk⟩ = GenX.gvarsT mat tr X n (k + 1) Ws i (Fin.last k) := by
  intro K
  induction K with
  | zero =>
    intro hk
    omega
  | succ K ih =>
    intro hk
    by_cases h : k < K
    · change Fin.snoc (α := fun _ => ℝ) _ _ ⟨k, hk⟩ = _
      rw [show (⟨k, hk⟩ : Fin (K + 1)) = Fin.castSucc ⟨k, h⟩ from rfl, Fin.snoc_castSucc]
      exact ih h
    · have he : k = K := by omega
      subst k
      rfl

private lemma initial_row (act dact dl : ℝ → ℝ) (η : ℝ) (T n : ℕ) (Ws : Idx (tK T + 1) n → ℝ)
    (i : Fin n) (k : Fin 2) :
    tRw act dact dl η T Ws i k =
      (∑ j : Fin n, Ws (⟨k + 1, by
        have := k.isLt
        have : 2 ≤ tK T := by simp [tK]
        omega⟩, i, j)) /
        Real.sqrt n := by
  have hk : (k : ℕ) < tK T := by
    have := k.isLt
    have : 2 ≤ tK T := by simp [tK]
    omega
  unfold tRw filterRow filterG eg
  rw [dite_eq_left hk, initial_gvar]
  fin_cases k <;>
    simp [GenX.gvarsT, tTr, tPhi, filterPhi, posOf, stepOf, bsz, GenX.xin, xM, tMat, isW, blk,
      Ops.linear, Ops.dot, Ops.sumFin_eq_sum, div_eq_mul_inv, tK, Fin.snoc, Fin.last]
  refine Or.inl (Finset.sum_congr rfl fun j _ => ?_)
  congr 2

section Continuity

variable {act dact dl : ℝ → ℝ}

private lemma continuous_netOut {P : Type*} [TopologicalSpace P] {n : ℕ}
    (ha : Continuous act) (W : P → Fin n → Fin n → ℝ) (U : P → Fin n → Fin 2 → ℝ) (v : P → Fin n → ℝ)
    (hW : ∀ i j, Continuous (fun p => W p i j)) (hU : ∀ i j, Continuous (fun p => U p i j))
    (hv : ∀ i, Continuous (fun p => v p i)) (x : Fin 2 → ℝ) :
    Continuous (fun p => netOut act (W p) (U p) (v p) x) := by
  simp only [netOut, netH2, netH1, Ops.linear_apply]
  fun_prop

private lemma continuous_netStep {P : Type*} [TopologicalSpace P] {n : ℕ}
    (ha : Continuous act) (hd : Continuous dact) (hl : Continuous dl)
    (η : P → ℝ) (W : P → Fin n → Fin n → ℝ) (U : P → Fin n → Fin 2 → ℝ)
    (v : P → Fin n → ℝ) (hη : Continuous η)
    (hW : ∀ i j, Continuous (fun p => W p i j)) (hU : ∀ i j, Continuous (fun p => U p i j))
    (hv : ∀ i, Continuous (fun p => v p i)) (x : Fin 2 → ℝ) :
    (∀ i j, Continuous (fun p => netStepU act dact dl (η p) (W p) (U p) (v p) x i j)) ∧
    (∀ i j, Continuous (fun p => netStepW act dact dl (η p) (W p) (U p) (v p) x i j)) ∧
    (∀ i, Continuous (fun p => netStepV act dl (η p) (W p) (U p) (v p) x i)) := by
  have h1 (i : Fin n) : Continuous (fun p => netH1 (U p) x i) := by
    simp only [netH1, Ops.linear_apply]
    fun_prop
  have h2 (i : Fin n) : Continuous (fun p => netH2 act (W p) (U p) x i) := by
    simp only [netH2, Ops.linear_apply]
    fun_prop
  have hout := continuous_netOut ha W U v hW hU hv x
  have hdelta (i : Fin n) :
      Continuous (fun p => netDelta2 act dact dl (W p) (U p) (v p) x i) := by
    simp only [netDelta2]
    fun_prop
  have hdx (i : Fin n) :
      Continuous (fun p => netDx1 act dact dl (W p) (U p) (v p) x i) := by
    simp only [netDx1, Ops.linearT_apply]
    fun_prop
  refine ⟨?_, ?_, ?_⟩
  · intro i j
    simp only [netStepU, netGradU]
    fun_prop
  · intro i j
    simp only [netStepW, netGradW]
    fun_prop
  · intro i
    simp only [netStepV, netGradV]
    fun_prop

private lemma continuous_sgdRun {P : Type*} [TopologicalSpace P] {n : ℕ}
    (ha : Continuous act) (hd : Continuous dact) (hl : Continuous dl) (η : P → ℝ)
    (U : P → Fin n → Fin 2 → ℝ) (W : P → Fin n → Fin n → ℝ) (v : P → Fin n → ℝ)
    (hη : Continuous η) (hU : ∀ i j, Continuous (fun p => U p i j))
    (hW : ∀ i j, Continuous (fun p => W p i j)) (hv : ∀ i, Continuous (fun p => v p i)) (t : ℕ) :
    (∀ i j, Continuous (fun p => (sgdRun act dact dl (η p) (U p, W p, v p) t).1 i j)) ∧
    (∀ i j, Continuous (fun p => (sgdRun act dact dl (η p) (U p, W p, v p) t).2.1 i j)) ∧
    (∀ i, Continuous (fun p => (sgdRun act dact dl (η p) (U p, W p, v p) t).2.2 i)) := by
  induction t with
  | zero => exact ⟨hU, hW, hv⟩
  | succ t ih =>
    exact continuous_netStep ha hd hl η _ _ _ hη ih.2.1 ih.1 ih.2.2 ![1, 0]

/-- The executed output is jointly continuous in initialization and learning rate. -/
theorem continuous_executedOutput (ha : Continuous act) (hd : Continuous dact) (hl : Continuous dl)
    (T t n : ℕ) :
    Continuous (fun p : (Idx (tK T + 1) n → ℝ) × ℝ =>
      executedOutput act dact dl T t n p.1 p.2) := by
  have hrow (i : Fin n) (k : Fin 2) :
      Continuous (fun p : (Idx (tK T + 1) n → ℝ) × ℝ =>
        tRw act dact dl p.2 T p.1 i k) := by
    simp_rw [initial_row]
    fun_prop
  have hU (i : Fin n) (j : Fin 2) : Continuous (fun p : (Idx (tK T + 1) n → ℝ) × ℝ =>
      (![tRw act dact dl p.2 T p.1 i 0, 0] : Fin 2 → ℝ) j) := by
    fin_cases j
    · exact hrow i 0
    · exact continuous_const
  have hW (i j : Fin n) : Continuous (fun p : (Idx (tK T + 1) n → ℝ) × ℝ => blk p.1 0 i j) := by
    simp only [blk]
    fun_prop
  obtain ⟨hU1, hW1, hv1⟩ := continuous_sgdRun ha hd hl Prod.snd _ _ _ continuous_snd hU hW
    (fun i => hrow i 1) t
  simp only [executedOutput, tState_eq_sgdRun]
  exact continuous_netOut ha _ _ _ hW1 hU1 hv1 ![1, 0]

/-- Joint continuity is preserved by squared evaluation loss. -/
theorem continuous_executedSquaredLoss (ha : Continuous act) (hd : Continuous dact) (hl : Continuous dl)
    (y : ℝ) (T t n : ℕ) :
    Continuous (fun p : (Idx (tK T + 1) n → ℝ) × ℝ =>
      executedSquaredLoss act dact dl T t y n p.1 p.2) :=
  (((continuous_executedOutput ha hd hl T t n).sub continuous_const).pow 2).div_const 2

/-- Measurable exact minimizers exist for every target, horizon and nonempty compact learning-rate window. -/
theorem exists_measurable_argmin_selector_on
    (ha : Lip act) (hd : Lip dact) (hl : Lip dl) (y a b : ℝ) (hab : a ≤ b) (T t : ℕ) :
    ∃ eta : ∀ n, (Idx (tK T + 1) n → ℝ) → ℝ,
      (∀ n, Measurable (eta n)) ∧
      ∀ n Ws, IsArgminOn
        (executedSquaredLoss act dact dl T t y n Ws)
        a b (eta n Ws) := by
  refine ⟨fun n => maxArgmin (executedSquaredLoss act dact dl T t y n) a b, ?_, ?_⟩
  · intro n
    exact measurable_maxArgmin hab (continuous_executedSquaredLoss ha.continuous hd.continuous hl.continuous y T t n)
  · intro n Ws
    exact maxArgmin_isArgmin hab (continuous_executedSquaredLoss ha.continuous hd.continuous hl.continuous y T t n) Ws

end Continuity

end TensorEngine.LearningRateTransfer

#print axioms TensorEngine.LearningRateTransfer.exists_measurable_argmin_selector_on
