/- The backward maps of `Net.lean` are the gradients of the batch-mean loss L = (1/B) Σ_b ℓ(f(x_b)): the coordinate
   derivatives of ℓ ∘ f through the executed forward ops (`Ops.linear`), for act differentiable with derivative act'
   and ℓ differentiable with derivative ℓ' (the per-sample theorems are `Programs.GenX.netGrad*_hasDerivAt` of
   `MlpNet.lean` with input dimension d instead of 2). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.MuonBatch.Exec

set_option linter.deprecated false

open Finset

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

section Grad

variable {act dact : ℝ → ℝ} (hact : ∀ x, HasDerivAt act (dact x) x) {ℓ dl : ℝ → ℝ}
  (hℓ : ∀ f, HasDerivAt ℓ (dl f) f) {n d : ℕ}

lemma hasDerivAt_affine_b (a b : ℝ) : HasDerivAt (fun t : ℝ => a + t * b) b 0 := by
  simpa using ((hasDerivAt_id (0 : ℝ)).mul_const b).const_add a

include hℓ in
/-- ∂(ℓ ∘ f)/∂v_i = ℓ'(f) act(h2_i)/n. -/
theorem nGradV_hasDerivAt (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ)
    (i : Fin n) :
    HasDerivAt (fun t => ℓ (nOut act W U (fun k => v k + if k = i then t else 0) x))
      (nGradV act dl W U v x i) 0 := by
  have hf : (fun t => nOut act W U (fun k => v k + if k = i then t else 0) x)
      = fun t => nOut act W U v x + t * (act (nH2 act W U x i) * (1 / (n : ℝ))) := by
    funext t
    simp only [nOut_apply, add_mul, Finset.sum_add_distrib, ite_mul, zero_mul, Finset.sum_ite_eq',
      Finset.mem_univ, ite_true]
    ring
  have hin : HasDerivAt (fun t => nOut act W U (fun k => v k + if k = i then t else 0) x)
      (act (nH2 act W U x i) * (1 / (n : ℝ))) 0 := by
    rw [hf]
    exact hasDerivAt_affine_b _ _
  have h := (hℓ (nOut act W U v x)).comp_of_eq 0 hin (by simp)
  unfold nGradV
  exact h.congr_deriv (by ring)

lemma nH2_perturbW (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (x : Fin d → ℝ) (i j k : Fin n) (t : ℝ) :
    nH2 act (fun k' l => W k' l + if k' = i ∧ l = j then t else 0) U x k
      = nH2 act W U x k + if k = i then t * (act (nH1 U x j) * (1 / Real.sqrt n)) else 0 := by
  rw [nH2_apply, nH2_apply]
  by_cases hk : k = i
  · simp only [hk, true_and, ite_true, add_mul, Finset.sum_add_distrib, ite_mul, zero_mul,
      Finset.sum_ite_eq', Finset.mem_univ]
    ring
  · simp [hk]

include hact hℓ in
/-- ∂(ℓ ∘ f)/∂W_ij = δh2_i act(h1_j)/(n √n). -/
theorem nGradW_hasDerivAt (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ)
    (i j : Fin n) :
    HasDerivAt (fun t => ℓ (nOut act (fun k l => W k l + if k = i ∧ l = j then t else 0) U v x))
      (nGradW act dact dl W U v x i j) 0 := by
  set c := act (nH1 U x j) * (1 / Real.sqrt n) with hc
  have hf : (fun t => nOut act (fun k l => W k l + if k = i ∧ l = j then t else 0) U v x)
      = fun t => (∑ k, v k * act (nH2 act W U x k + if k = i then t * c else 0)) * (1 / (n : ℝ)) := by
    funext t
    rw [nOut_apply]
    simp only [nH2_perturbW]
    rfl
  have hterm : ∀ k ∈ (Finset.univ : Finset (Fin n)),
      HasDerivAt (fun t => v k * act (nH2 act W U x k + if k = i then t * c else 0))
        (if k = i then v k * (dact (nH2 act W U x k) * c) else 0) 0 := by
    intro k _
    by_cases hk : k = i
    · simp only [hk, ite_true]
      have ha := (hact (nH2 act W U x i)).comp_of_eq 0 (hasDerivAt_affine_b (nH2 act W U x i) c) (by simp)
      exact ha.const_mul (v i)
    · simp only [hk, ite_false, add_zero]
      exact hasDerivAt_const _ _
  have hin : HasDerivAt (fun t => nOut act (fun k l => W k l + if k = i ∧ l = j then t else 0) U v x)
      ((∑ k, if k = i then v k * (dact (nH2 act W U x k) * c) else 0) * (1 / (n : ℝ))) 0 := by
    rw [hf]
    exact (HasDerivAt.fun_sum hterm).mul_const _
  have h0 : nOut act W U v x = (fun t => nOut act (fun k l => W k l + if k = i ∧ l = j then t else 0) U v x) 0 := by
    simp
  have h := (hℓ (nOut act W U v x)).comp_of_eq 0 hin h0
  simp only [Finset.sum_ite_eq', Finset.mem_univ, ite_true] at h
  unfold nGradW nDelta2
  exact h.congr_deriv (by rw [hc]; ring)

lemma nH1_perturbU (U : Fin n → Fin d → ℝ) (x : Fin d → ℝ) (i k : Fin n) (j : Fin d) (t : ℝ) :
    nH1 (fun k' l => U k' l + if k' = i ∧ l = j then t else 0) x k
      = nH1 U x k + if k = i then t * x j else 0 := by
  rw [nH1_apply, nH1_apply]
  by_cases hk : k = i
  · simp only [hk, true_and, ite_true, add_mul, Finset.sum_add_distrib, ite_mul, zero_mul,
      Finset.sum_ite_eq', Finset.mem_univ]
  · simp [hk]

include hact hℓ in
/-- ∂(ℓ ∘ f)/∂U_ij = δx1_i act'(h1_i) x_j / n, δx1 = `Ops.linearT (1/√n) W δh2` (backprop through Wᵀ). -/
theorem nGradU_hasDerivAt (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ)
    (i : Fin n) (j : Fin d) :
    HasDerivAt (fun t => ℓ (nOut act W (fun k l => U k l + if k = i ∧ l = j then t else 0) v x))
      (nGradU act dact dl W U v x i j) 0 := by
  set r := 1 / Real.sqrt n with hr
  have hh2 : ∀ l : Fin n, HasDerivAt
      (fun t => (∑ k, W l k * act (nH1 U x k + if k = i then t * x j else 0)) * r)
      (W l i * (dact (nH1 U x i) * x j) * r) 0 := by
    intro l
    have hterm : ∀ k ∈ (Finset.univ : Finset (Fin n)),
        HasDerivAt (fun t => W l k * act (nH1 U x k + if k = i then t * x j else 0))
          (if k = i then W l k * (dact (nH1 U x k) * x j) else 0) 0 := by
      intro k _
      by_cases hk : k = i
      · simp only [hk, ite_true]
        exact ((hact (nH1 U x i)).comp_of_eq 0 (hasDerivAt_affine_b (nH1 U x i) (x j)) (by simp)).const_mul _
      · simp only [hk, ite_false, add_zero]
        exact hasDerivAt_const _ _
    have := (HasDerivAt.fun_sum hterm).mul_const r
    simpa only [Finset.sum_ite_eq', Finset.mem_univ, ite_true] using this
  have hf : (fun t => nOut act W (fun k l => U k l + if k = i ∧ l = j then t else 0) v x)
      = fun t => (∑ l, v l * act ((∑ k, W l k * act (nH1 U x k + if k = i then t * x j else 0)) * r))
          * (1 / (n : ℝ)) := by
    funext t
    rw [nOut_apply]
    congr 1
    refine Finset.sum_congr rfl fun l _ => ?_
    rw [nH2_apply]
    simp only [nH1_perturbU]
    rfl
  have h2eq : ∀ l, (∑ k, W l k * act (nH1 U x k + if k = i then (0 : ℝ) * x j else 0)) * r
      = nH2 act W U x l := by
    intro l
    rw [nH2_apply, hr]
    congr 1
    refine Finset.sum_congr rfl fun k _ => ?_
    split_ifs <;> simp
  have hin : HasDerivAt (fun t => nOut act W (fun k l => U k l + if k = i ∧ l = j then t else 0) v x)
      ((∑ l, v l * (dact (nH2 act W U x l) * (W l i * (dact (nH1 U x i) * x j) * r))) * (1 / (n : ℝ))) 0 := by
    rw [hf]
    refine (HasDerivAt.fun_sum fun l _ => ?_).mul_const _
    have := (hact _).comp_of_eq 0 (hh2 l) rfl
    rw [h2eq l] at this
    exact this.const_mul (v l)
  have h0 : nOut act W U v x
      = (fun t => nOut act W (fun k l => U k l + if k = i ∧ l = j then t else 0) v x) 0 := by
    simp
  have h := (hℓ (nOut act W U v x)).comp_of_eq 0 hin h0
  unfold nGradU
  rw [nDx1_apply]
  refine h.congr_deriv ?_
  unfold nDelta2
  rw [← hr]
  simp only [Finset.mul_sum, Finset.sum_mul]
  refine Finset.sum_congr rfl fun l _ => ?_
  ring

end Grad

/-! ### The batch-mean loss -/

section BatchGrad

variable {act dact : ℝ → ℝ} (hact : ∀ x, HasDerivAt act (dact x) x) {ℓ dl : ℝ → ℝ}
  (hℓ : ∀ f, HasDerivAt ℓ (dl f) f) (C : Cfg) {n : ℕ}

include hℓ in
theorem bGradV_hasDerivAt (W : Fin n → Fin n → ℝ) (U : Fin n → Fin C.d → ℝ) (v : Fin n → ℝ) (i : Fin n) :
    HasDerivAt (fun t => 1 / (C.B : ℝ) * ∑ b : Fin C.B,
        ℓ (nOut act W U (fun k => v k + if k = i then t else 0) (C.x b)))
      (bGradV C act dl W U v i) 0 := by
  have h := (HasDerivAt.fun_sum (u := (Finset.univ : Finset (Fin C.B)))
    (fun b _ => nGradV_hasDerivAt (act := act) hℓ W U v (C.x b) i)).const_mul (1 / (C.B : ℝ))
  exact h

include hact hℓ in
theorem bGradW_hasDerivAt (W : Fin n → Fin n → ℝ) (U : Fin n → Fin C.d → ℝ) (v : Fin n → ℝ) (i j : Fin n) :
    HasDerivAt (fun t => 1 / (C.B : ℝ) * ∑ b : Fin C.B,
        ℓ (nOut act (fun k l => W k l + if k = i ∧ l = j then t else 0) U v (C.x b)))
      (bGradW C act dact dl W U v i j) 0 := by
  have h := (HasDerivAt.fun_sum (u := (Finset.univ : Finset (Fin C.B)))
    (fun b _ => nGradW_hasDerivAt hact hℓ W U v (C.x b) i j)).const_mul (1 / (C.B : ℝ))
  exact h

include hact hℓ in
theorem bGradU_hasDerivAt (W : Fin n → Fin n → ℝ) (U : Fin n → Fin C.d → ℝ) (v : Fin n → ℝ) (i : Fin n)
    (j : Fin C.d) :
    HasDerivAt (fun t => 1 / (C.B : ℝ) * ∑ b : Fin C.B,
        ℓ (nOut act W (fun k l => U k l + if k = i ∧ l = j then t else 0) v (C.x b)))
      (bGradU C act dact dl W U v i j) 0 := by
  have h := (HasDerivAt.fun_sum (u := (Finset.univ : Finset (Fin C.B)))
    (fun b _ => nGradU_hasDerivAt hact hℓ W U v (C.x b) i j)).const_mul (1 / (C.B : ℝ))
  exact h

end BatchGrad

end TensorEngine.Programs.GenX.MuonBatch
