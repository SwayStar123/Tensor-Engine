/- The batch-mean backward map is the gradient of the batch-mean loss through the executed ops.

   Per-sample (`sGradV/W/U`, the formulas of `GenX.netGradV/W/U` with a general input dimension d): for act
   differentiable with derivative act' and ℓ differentiable with derivative ℓ', the partial derivatives of
   ℓ(f(x)) with respect to a coordinate of v, W, U (the executed forward pass `Ops.linear`, δx1 =
   `Ops.linearT (1/√n) W δh2`) are ℓ'(f) act(h2_i)/n, δh2_i act(h1_j)/(n √n), δx1_i act'(h1_i) x_j/n
   (`sGradV_hasDerivAt`, `sGradW_hasDerivAt`, `sGradU_hasDerivAt`, copies of `GenX.netGradV_hasDerivAt` etc.).
   Batch (`gradV_hasDerivAt`, `gradW_hasDerivAt`, `gradU_hasDerivAt`): the derivatives of the batch-mean loss
   (1/B) Σ_b ℓ_b(f(x_b)) are the batch means `gradV`, `gradW`, `gradU` used by the executed Adam step (`step`). -/
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.InnerProductSpace.Basic
import TensorEngine.Proofs.AdamBatch.Net

open Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamBatch


section SGrad

variable {n d : ℕ} (act dact : ℝ → ℝ) (dl : ℝ → ℝ)

/-- ∂ℓ(f)/∂v_i = ℓ'(f) act(h2_i)/n. -/
def sGradV (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ) : Fin n → ℝ :=
  fun i => dl (BatchLimit.netOut act W U v x) * (1 / (n : ℝ)) * act (BatchLimit.netH2 act W U x i)

/-- ∂ℓ(f)/∂W_ij = δh2_i act(h1_j)/(n √n). -/
def sGradW (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ) :
    Fin n → Fin n → ℝ :=
  fun i j => 1 / (n : ℝ) * BatchLimit.netDelta2 act dact dl W U v x i * act (BatchLimit.netH1 U x j) * (1 / Real.sqrt n)

/-- ∂ℓ(f)/∂U_ij = δx1_i act'(h1_i) x_j / n. -/
def sGradU (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ) :
    Fin n → Fin d → ℝ :=
  fun i j => 1 / (n : ℝ) * BatchLimit.netDx1 act dact dl W U v x i * dact (BatchLimit.netH1 U x i) * x j

end SGrad

variable {d : ℕ}

/-! ### The backward map is the gradient -/

section Grad

variable {act dact : ℝ → ℝ} (hact : ∀ x, HasDerivAt act (dact x) x) {ℓ dl : ℝ → ℝ}
  (hℓ : ∀ f, HasDerivAt ℓ (dl f) f) {n : ℕ}

lemma hasDerivAt_affine' (a b : ℝ) : HasDerivAt (fun t : ℝ => a + t * b) b 0 := by
  simpa using ((hasDerivAt_id (0 : ℝ)).mul_const b).const_add a

include hℓ in
/-- ∂(ℓ ∘ f)/∂v_i = ℓ'(f) act(h2_i)/n. -/
theorem sGradV_hasDerivAt (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ)
    (i : Fin n) :
    HasDerivAt (fun t => ℓ (BatchLimit.netOut act W U (fun k => v k + if k = i then t else 0) x))
      (sGradV act dl W U v x i) 0 := by
  have hf : (fun t => BatchLimit.netOut act W U (fun k => v k + if k = i then t else 0) x)
      = fun t => BatchLimit.netOut act W U v x + t * (act (BatchLimit.netH2 act W U x i) * (1 / (n : ℝ))) := by
    funext t
    simp only [BatchLimit.netOut_apply, add_mul, Finset.sum_add_distrib, ite_mul, zero_mul, Finset.sum_ite_eq',
      Finset.mem_univ, ite_true]
    ring
  have hin : HasDerivAt (fun t => BatchLimit.netOut act W U (fun k => v k + if k = i then t else 0) x)
      (act (BatchLimit.netH2 act W U x i) * (1 / (n : ℝ))) 0 := by
    rw [hf]
    exact hasDerivAt_affine' _ _
  have h := (hℓ (BatchLimit.netOut act W U v x)).comp_of_eq 0 hin (by simp)
  unfold sGradV
  exact h.congr_deriv (by ring)

lemma bH2_perturbW (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (x : Fin d → ℝ) (i j k : Fin n) (t : ℝ) :
    BatchLimit.netH2 act (fun k' l => W k' l + if k' = i ∧ l = j then t else 0) U x k
      = BatchLimit.netH2 act W U x k + if k = i then t * (act (BatchLimit.netH1 U x j) * (1 / Real.sqrt n)) else 0 := by
  rw [BatchLimit.netH2_apply, BatchLimit.netH2_apply]
  by_cases hk : k = i
  · simp only [hk, true_and, ite_true, add_mul, Finset.sum_add_distrib, ite_mul, zero_mul,
      Finset.sum_ite_eq', Finset.mem_univ]
    ring
  · simp [hk]

include hact hℓ in
/-- ∂(ℓ ∘ f)/∂W_ij = δh2_i act(h1_j)/(n √n). -/
theorem sGradW_hasDerivAt (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ)
    (i j : Fin n) :
    HasDerivAt (fun t => ℓ (BatchLimit.netOut act (fun k l => W k l + if k = i ∧ l = j then t else 0) U v x))
      (sGradW act dact dl W U v x i j) 0 := by
  set c := act (BatchLimit.netH1 U x j) * (1 / Real.sqrt n) with hc
  have hf : (fun t => BatchLimit.netOut act (fun k l => W k l + if k = i ∧ l = j then t else 0) U v x)
      = fun t => (∑ k, v k * act (BatchLimit.netH2 act W U x k + if k = i then t * c else 0)) * (1 / (n : ℝ)) := by
    funext t
    rw [BatchLimit.netOut_apply]
    simp only [bH2_perturbW]
    rfl
  have hterm : ∀ k ∈ (Finset.univ : Finset (Fin n)),
      HasDerivAt (fun t => v k * act (BatchLimit.netH2 act W U x k + if k = i then t * c else 0))
        (if k = i then v k * (dact (BatchLimit.netH2 act W U x k) * c) else 0) 0 := by
    intro k _
    by_cases hk : k = i
    · simp only [hk, ite_true]
      have ha := (hact (BatchLimit.netH2 act W U x i)).comp_of_eq 0 (hasDerivAt_affine' (BatchLimit.netH2 act W U x i) c) (by simp)
      exact ha.const_mul (v i)
    · simp only [hk, ite_false, add_zero]
      exact hasDerivAt_const _ _
  have hin : HasDerivAt (fun t => BatchLimit.netOut act (fun k l => W k l + if k = i ∧ l = j then t else 0) U v x)
      ((∑ k, if k = i then v k * (dact (BatchLimit.netH2 act W U x k) * c) else 0) * (1 / (n : ℝ))) 0 := by
    rw [hf]
    exact (HasDerivAt.fun_sum hterm).mul_const _
  have h0 : BatchLimit.netOut act W U v x = (fun t => BatchLimit.netOut act (fun k l => W k l + if k = i ∧ l = j then t else 0) U v x) 0 := by
    simp
  have h := (hℓ (BatchLimit.netOut act W U v x)).comp_of_eq 0 hin h0
  simp only [Finset.sum_ite_eq', Finset.mem_univ, ite_true] at h
  unfold sGradW BatchLimit.netDelta2
  exact h.congr_deriv (by rw [hc]; ring)

lemma bH1_perturbU (U : Fin n → Fin d → ℝ) (x : Fin d → ℝ) (i k : Fin n) (j : Fin d) (t : ℝ) :
    BatchLimit.netH1 (fun k' l => U k' l + if k' = i ∧ l = j then t else 0) x k
      = BatchLimit.netH1 U x k + if k = i then t * x j else 0 := by
  rw [BatchLimit.netH1_apply, BatchLimit.netH1_apply]
  by_cases hk : k = i
  · simp only [hk, true_and, ite_true, add_mul, Finset.sum_add_distrib, ite_mul, zero_mul,
      Finset.sum_ite_eq', Finset.mem_univ]
  · simp [hk]

include hact hℓ in
/-- ∂(ℓ ∘ f)/∂U_ij = δx1_i act'(h1_i) x_j / n, δx1 = `Ops.linearT (1/√n) W δh2` (backprop through Wᵀ). -/
theorem sGradU_hasDerivAt (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ)
    (i : Fin n) (j : Fin d) :
    HasDerivAt (fun t => ℓ (BatchLimit.netOut act W (fun k l => U k l + if k = i ∧ l = j then t else 0) v x))
      (sGradU act dact dl W U v x i j) 0 := by
  set r := 1 / Real.sqrt n with hr
  -- the perturbed first layer, second layer, output
  have hh2 : ∀ l : Fin n, HasDerivAt
      (fun t => (∑ k, W l k * act (BatchLimit.netH1 U x k + if k = i then t * x j else 0)) * r)
      (W l i * (dact (BatchLimit.netH1 U x i) * x j) * r) 0 := by
    intro l
    have hterm : ∀ k ∈ (Finset.univ : Finset (Fin n)),
        HasDerivAt (fun t => W l k * act (BatchLimit.netH1 U x k + if k = i then t * x j else 0))
          (if k = i then W l k * (dact (BatchLimit.netH1 U x k) * x j) else 0) 0 := by
      intro k _
      by_cases hk : k = i
      · simp only [hk, ite_true]
        exact ((hact (BatchLimit.netH1 U x i)).comp_of_eq 0 (hasDerivAt_affine' (BatchLimit.netH1 U x i) (x j)) (by simp)).const_mul _
      · simp only [hk, ite_false, add_zero]
        exact hasDerivAt_const _ _
    have := (HasDerivAt.fun_sum hterm).mul_const r
    simpa only [Finset.sum_ite_eq', Finset.mem_univ, ite_true] using this
  have hf : (fun t => BatchLimit.netOut act W (fun k l => U k l + if k = i ∧ l = j then t else 0) v x)
      = fun t => (∑ l, v l * act ((∑ k, W l k * act (BatchLimit.netH1 U x k + if k = i then t * x j else 0)) * r))
          * (1 / (n : ℝ)) := by
    funext t
    rw [BatchLimit.netOut_apply]
    congr 1
    refine Finset.sum_congr rfl fun l _ => ?_
    rw [BatchLimit.netH2_apply]
    simp only [bH1_perturbU]
    rfl
  have h2eq : ∀ l, (∑ k, W l k * act (BatchLimit.netH1 U x k + if k = i then (0 : ℝ) * x j else 0)) * r = BatchLimit.netH2 act W U x l := by
    intro l
    rw [BatchLimit.netH2_apply, hr]
    congr 1
    refine Finset.sum_congr rfl fun k _ => ?_
    split_ifs <;> simp
  have hin : HasDerivAt (fun t => BatchLimit.netOut act W (fun k l => U k l + if k = i ∧ l = j then t else 0) v x)
      ((∑ l, v l * (dact (BatchLimit.netH2 act W U x l) * (W l i * (dact (BatchLimit.netH1 U x i) * x j) * r))) * (1 / (n : ℝ))) 0 := by
    rw [hf]
    refine (HasDerivAt.fun_sum fun l _ => ?_).mul_const _
    have := (hact _).comp_of_eq 0 (hh2 l) rfl
    rw [h2eq l] at this
    exact this.const_mul (v l)
  have h0 : BatchLimit.netOut act W U v x = (fun t => BatchLimit.netOut act W (fun k l => U k l + if k = i ∧ l = j then t else 0) v x) 0 := by
    simp
  have h := (hℓ (BatchLimit.netOut act W U v x)).comp_of_eq 0 hin h0
  unfold sGradU
  rw [BatchLimit.netDx1_apply]
  refine h.congr_deriv ?_
  unfold BatchLimit.netDelta2
  rw [← hr]
  simp only [Finset.mul_sum, Finset.sum_mul]
  refine Finset.sum_congr rfl fun l _ => ?_
  ring

end Grad

/-! ### The batch-mean gradients -/

section Batch

variable {act dact : ℝ → ℝ} (hact : ∀ x, HasDerivAt act (dact x) x) {n : ℕ} (B : ℕ) (xs : ℕ → Fin d → ℝ)
  {ℓ dl : ℕ → ℝ → ℝ} (hℓ : ∀ b f, HasDerivAt (ℓ b) (dl b f) f)

/-- The batch-mean loss (1/B) Σ_b ℓ_b(f(x_b)). -/
def batchLoss (ℓ : ℕ → ℝ → ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) : ℝ :=
  (∑ b ∈ range B, ℓ b (BatchLimit.netOut act W U v (xs b))) / B

include hℓ in
/-- ∂L/∂v_i of the batch-mean loss is `gradV`. -/
theorem gradV_hasDerivAt (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (i : Fin n) :
    HasDerivAt (fun t => batchLoss (act := act) B xs ℓ W U (fun k => v k + if k = i then t else 0))
      (gradV act B xs dl W U v i) 0 := by
  have h := (HasDerivAt.fun_sum (u := range B) fun b _ =>
    sGradV_hasDerivAt (act := act) (hℓ b) W U v (xs b) i).div_const (B : ℝ)
  exact h

include hact hℓ in
/-- ∂L/∂W_ij of the batch-mean loss is `gradW`. -/
theorem gradW_hasDerivAt (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (i j : Fin n) :
    HasDerivAt (fun t => batchLoss (act := act) B xs ℓ (fun k l => W k l + if k = i ∧ l = j then t else 0) U v)
      (gradW act dact B xs dl W U v i j) 0 := by
  have h := (HasDerivAt.fun_sum (u := range B) fun b _ =>
    sGradW_hasDerivAt hact (hℓ b) W U v (xs b) i j).div_const (B : ℝ)
  exact h

include hact hℓ in
/-- ∂L/∂U_ij of the batch-mean loss is `gradU`. -/
theorem gradU_hasDerivAt (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (i : Fin n) (j : Fin d) :
    HasDerivAt (fun t => batchLoss (act := act) B xs ℓ W (fun k l => U k l + if k = i ∧ l = j then t else 0) v)
      (gradU act dact B xs dl W U v i j) 0 := by
  have h := (HasDerivAt.fun_sum (u := range B) fun b _ =>
    sGradU_hasDerivAt hact (hℓ b) W U v (xs b) i j).div_const (B : ℝ)
  exact h

end Batch

end TensorEngine.Programs.AdamBatch
