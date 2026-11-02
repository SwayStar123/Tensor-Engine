import TensorEngine.Proofs.LearningRateTransfer.Instance.OneStep
import TensorEngine.Proofs.LearningRateTransfer.MeasurableArgmin

/-! A measurable compact argmin selector for the executed one-step squared-loss network. -/

open MeasureTheory
open TensorEngine.Programs TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance

/-- The literal executedSquaredLoss body for T = t = 1 and squared-loss SGD. -/
def executedLoss (y : ℝ) (n : ℕ) (Ws : Idx (tK 1 + 1) n → ℝ) (η : ℝ) : ℝ :=
  (netOut Real.tanh (tState Real.tanh d (fun f => f - y) η 1 Ws 1).2.1
    (tState Real.tanh d (fun f => f - y) η 1 Ws 1).1
    (tState Real.tanh d (fun f => f - y) η 1 Ws 1).2.2 ![1, 0] - y) ^ 2 / 2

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

private lemma initial_row (y η : ℝ) (n : ℕ) (Ws : Idx (tK 1 + 1) n → ℝ)
    (i : Fin n) (k : Fin 2) :
    tRw Real.tanh d (fun f => f - y) η 1 Ws i k =
      (∑ j : Fin n, Ws (⟨k + 1, by
        have := k.isLt
        norm_num [tK, bsz]
        omega⟩, i, j)) /
        Real.sqrt n := by
  unfold tRw tG eg
  have hk : (k : ℕ) < tK 1 := by
    have := k.isLt
    norm_num [tK, bsz]
    omega
  rw [dite_eq_left hk, initial_gvar]
  fin_cases k <;>
    simp [GenX.gvarsT, tTr, tPhi, posOf, stepOf, bsz, GenX.xin, xM, tMat, isW, blk,
      Ops.linear, Ops.dot, Ops.sumFin_eq_sum, div_eq_mul_inv, tK, Fin.snoc, Fin.last]

attribute [local fun_prop] continuous_tanh continuous_d

private lemma continuous_netOut {P : Type*} [TopologicalSpace P] {n : ℕ}
    (W : P → Fin n → Fin n → ℝ) (U : P → Fin n → Fin 2 → ℝ) (v : P → Fin n → ℝ)
    (hW : ∀ i j, Continuous (fun p => W p i j)) (hU : ∀ i j, Continuous (fun p => U p i j))
    (hv : ∀ i, Continuous (fun p => v p i)) (x : Fin 2 → ℝ) :
    Continuous (fun p => netOut Real.tanh (W p) (U p) (v p) x) := by
  simp only [netOut, netH2, netH1, Ops.linear_apply]
  fun_prop

private lemma continuous_netStep {P : Type*} [TopologicalSpace P] {n : ℕ}
    (y : ℝ) (η : P → ℝ) (W : P → Fin n → Fin n → ℝ) (U : P → Fin n → Fin 2 → ℝ)
    (v : P → Fin n → ℝ) (hη : Continuous η)
    (hW : ∀ i j, Continuous (fun p => W p i j)) (hU : ∀ i j, Continuous (fun p => U p i j))
    (hv : ∀ i, Continuous (fun p => v p i)) (x : Fin 2 → ℝ) :
    (∀ i j, Continuous (fun p => netStepU Real.tanh d (fun f => f - y) (η p) (W p) (U p) (v p) x i j)) ∧
    (∀ i j, Continuous (fun p => netStepW Real.tanh d (fun f => f - y) (η p) (W p) (U p) (v p) x i j)) ∧
    (∀ i, Continuous (fun p => netStepV Real.tanh (fun f => f - y) (η p) (W p) (U p) (v p) x i)) := by
  have h1 (i : Fin n) : Continuous (fun p => netH1 (U p) x i) := by
    simp only [netH1, Ops.linear_apply]
    fun_prop
  have h2 (i : Fin n) : Continuous (fun p => netH2 Real.tanh (W p) (U p) x i) := by
    simp only [netH2, Ops.linear_apply]
    fun_prop
  have hout := continuous_netOut W U v hW hU hv x
  have hdelta (i : Fin n) :
      Continuous (fun p => netDelta2 Real.tanh d (fun f => f - y) (W p) (U p) (v p) x i) := by
    simp only [netDelta2]
    fun_prop
  have hdx (i : Fin n) :
      Continuous (fun p => netDx1 Real.tanh d (fun f => f - y) (W p) (U p) (v p) x i) := by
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

/-- The executed one-step loss is jointly continuous in all initialization entries and the learning rate. -/
theorem continuous_executedLoss (y : ℝ) (n : ℕ) :
    Continuous (fun p : (Idx (tK 1 + 1) n → ℝ) × ℝ => executedLoss y n p.1 p.2) := by
  let W := fun p : (Idx (tK 1 + 1) n → ℝ) × ℝ => blk p.1 0
  let U := fun (p : (Idx (tK 1 + 1) n → ℝ) × ℝ) i =>
    ![tRw Real.tanh d (fun f => f - y) p.2 1 p.1 i 0, 0]
  let v := fun (p : (Idx (tK 1 + 1) n → ℝ) × ℝ) i =>
    tRw Real.tanh d (fun f => f - y) p.2 1 p.1 i 1
  have hrow (i : Fin n) (k : Fin 2) :
      Continuous (fun p : (Idx (tK 1 + 1) n → ℝ) × ℝ =>
        tRw Real.tanh d (fun f => f - y) p.2 1 p.1 i k) := by
    simp_rw [initial_row]
    fun_prop
  have hW (i j : Fin n) : Continuous (fun p => W p i j) := by
    dsimp [W, blk]
    fun_prop
  have hU (i : Fin n) (j : Fin 2) : Continuous (fun p => U p i j) := by
    fin_cases j
    · exact hrow i 0
    · exact continuous_const
  have hv (i : Fin n) : Continuous (fun p => v p i) := hrow i 1
  obtain ⟨hU1, hW1, hv1⟩ := continuous_netStep y Prod.snd W U v continuous_snd hW hU hv ![1, 0]
  have hout := continuous_netOut _ _ _ hW1 hU1 hv1 ![1, 0]
  exact ((hout.sub continuous_const).pow 2).div_const 2

/-- Measurable exact minimizers exist for every target and nonempty compact learning-rate window. -/
theorem exists_measurable_argmin_selector_on (y a b : ℝ) (hab : a ≤ b) :
    ∃ eta : ∀ n, (Idx (tK 1 + 1) n → ℝ) → ℝ,
      (∀ n, Measurable (eta n)) ∧
      ∀ n Ws, IsArgminOn (executedLoss y n Ws) a b (eta n Ws) := by
  refine ⟨fun n => maxArgmin (executedLoss y n) a b, ?_, ?_⟩
  · intro n
    exact measurable_maxArgmin hab (continuous_executedLoss y n)
  · intro n Ws
    exact maxArgmin_isArgmin hab (continuous_executedLoss y n) Ws

/-- Measurable exact minimizers exist at every width for the perturbative transfer instance. -/
theorem exists_measurable_argmin_selector :
    ∃ eta : ∀ n, (Idx (tK 1 + 1) n → ℝ) → ℝ,
      (∀ n, Measurable (eta n)) ∧
      ∀ n Ws, IsArgminOn (executedLoss (1 / 512) n Ws) (1 / 2) 2 (eta n Ws) :=
  exists_measurable_argmin_selector_on (1 / 512) (1 / 2) 2 (by norm_num)

end TensorEngine.LearningRateTransfer.Instance

#print axioms TensorEngine.LearningRateTransfer.Instance.exists_measurable_argmin_selector

#print axioms TensorEngine.LearningRateTransfer.Instance.exists_measurable_argmin_selector_on
