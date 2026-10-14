/- The per-example backward map of the executed network is the gradient of ℓ_b ∘ f (`netGradV`, `netGradW`,
   `netGradU` of `Net.lean`, for inputs of any dimension d): coordinate derivatives of the executed forward pass
   (`Ops.linear`), for act differentiable with derivative act' and ℓ differentiable with derivative ℓ'. The batch step
   (`Cfg.stepU/W/V`) is then the SGD step of the mean loss (1/B) Σ_b ℓ_b(f(x_b)) (the derivative of a mean is the mean of
   the derivatives). Port of `Programs/General/X/MlpNet.lean` (d = 2) to general d. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.BatchLimit.Net
import TensorEngine.Proofs.Programs.General.X.MlpNet

open Finset

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs
open TensorEngine.Programs.GenX (hasDerivAt_affine')

section Grad

variable {act dact : ℝ → ℝ} (hact : ∀ x, HasDerivAt act (dact x) x) {ℓ dl : ℝ → ℝ}
  (hℓ : ∀ f, HasDerivAt ℓ (dl f) f) {n d : ℕ}

include hℓ in
/-- ∂(ℓ ∘ f)/∂v_i = ℓ'(f) act(h2_i)/n. -/
theorem netGradV_hasDerivAt (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ)
    (i : Fin n) :
    HasDerivAt (fun t => ℓ (netOut act W U (fun k => v k + if k = i then t else 0) x))
      (netGradV act dl W U v x i) 0 := by
  have hf : (fun t => netOut act W U (fun k => v k + if k = i then t else 0) x)
      = fun t => netOut act W U v x + t * (act (netH2 act W U x i) * (1 / (n : ℝ))) := by
    funext t
    simp only [netOut_apply, add_mul, Finset.sum_add_distrib, ite_mul, zero_mul, Finset.sum_ite_eq',
      Finset.mem_univ, ite_true]
    ring
  have hin : HasDerivAt (fun t => netOut act W U (fun k => v k + if k = i then t else 0) x)
      (act (netH2 act W U x i) * (1 / (n : ℝ))) 0 := by
    rw [hf]
    exact hasDerivAt_affine' _ _
  have h := (hℓ (netOut act W U v x)).comp_of_eq 0 hin (by simp)
  unfold netGradV
  exact h.congr_deriv (by ring)

lemma netH2_perturbW (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (x : Fin d → ℝ) (i j k : Fin n) (t : ℝ) :
    netH2 act (fun k' l => W k' l + if k' = i ∧ l = j then t else 0) U x k
      = netH2 act W U x k + if k = i then t * (act (netH1 U x j) * (1 / Real.sqrt n)) else 0 := by
  rw [netH2_apply, netH2_apply]
  by_cases hk : k = i
  · simp only [hk, true_and, ite_true, add_mul, Finset.sum_add_distrib, ite_mul, zero_mul,
      Finset.sum_ite_eq', Finset.mem_univ]
    ring
  · simp [hk]

include hact hℓ in
/-- ∂(ℓ ∘ f)/∂W_ij = δh2_i act(h1_j)/(n √n). -/
theorem netGradW_hasDerivAt (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ)
    (i j : Fin n) :
    HasDerivAt (fun t => ℓ (netOut act (fun k l => W k l + if k = i ∧ l = j then t else 0) U v x))
      (netGradW act dact dl W U v x i j) 0 := by
  set c := act (netH1 U x j) * (1 / Real.sqrt n) with hc
  have hf : (fun t => netOut act (fun k l => W k l + if k = i ∧ l = j then t else 0) U v x)
      = fun t => (∑ k, v k * act (netH2 act W U x k + if k = i then t * c else 0)) * (1 / (n : ℝ)) := by
    funext t
    rw [netOut_apply]
    simp only [netH2_perturbW]
    rfl
  have hterm : ∀ k ∈ (Finset.univ : Finset (Fin n)),
      HasDerivAt (fun t => v k * act (netH2 act W U x k + if k = i then t * c else 0))
        (if k = i then v k * (dact (netH2 act W U x k) * c) else 0) 0 := by
    intro k _
    by_cases hk : k = i
    · simp only [hk, ite_true]
      have ha := (hact (netH2 act W U x i)).comp_of_eq 0 (hasDerivAt_affine' (netH2 act W U x i) c) (by simp)
      exact ha.const_mul (v i)
    · simp only [hk, ite_false, add_zero]
      exact hasDerivAt_const _ _
  have hin : HasDerivAt (fun t => netOut act (fun k l => W k l + if k = i ∧ l = j then t else 0) U v x)
      ((∑ k, if k = i then v k * (dact (netH2 act W U x k) * c) else 0) * (1 / (n : ℝ))) 0 := by
    rw [hf]
    exact (HasDerivAt.fun_sum hterm).mul_const _
  have h0 : netOut act W U v x = (fun t => netOut act (fun k l => W k l + if k = i ∧ l = j then t else 0) U v x) 0 := by
    simp
  have h := (hℓ (netOut act W U v x)).comp_of_eq 0 hin h0
  simp only [Finset.sum_ite_eq', Finset.mem_univ, ite_true] at h
  unfold netGradW netDelta2
  exact h.congr_deriv (by rw [hc]; ring)

lemma netH1_perturbU (U : Fin n → Fin d → ℝ) (x : Fin d → ℝ) (i k : Fin n) (j : Fin d) (t : ℝ) :
    netH1 (fun k' l => U k' l + if k' = i ∧ l = j then t else 0) x k
      = netH1 U x k + if k = i then t * x j else 0 := by
  rw [netH1_apply, netH1_apply]
  by_cases hk : k = i
  · simp only [hk, true_and, ite_true, add_mul, Finset.sum_add_distrib, ite_mul, zero_mul,
      Finset.sum_ite_eq', Finset.mem_univ]
  · simp [hk]

include hact hℓ in
/-- ∂(ℓ ∘ f)/∂U_ij = δx1_i act'(h1_i) x_j / n, δx1 = `Ops.linearT (1/√n) W δh2` (backprop through Wᵀ). -/
theorem netGradU_hasDerivAt (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ)
    (i : Fin n) (j : Fin d) :
    HasDerivAt (fun t => ℓ (netOut act W (fun k l => U k l + if k = i ∧ l = j then t else 0) v x))
      (netGradU act dact dl W U v x i j) 0 := by
  set r := 1 / Real.sqrt n with hr
  -- the perturbed first layer, second layer, output
  have hh2 : ∀ l : Fin n, HasDerivAt
      (fun t => (∑ k, W l k * act (netH1 U x k + if k = i then t * x j else 0)) * r)
      (W l i * (dact (netH1 U x i) * x j) * r) 0 := by
    intro l
    have hterm : ∀ k ∈ (Finset.univ : Finset (Fin n)),
        HasDerivAt (fun t => W l k * act (netH1 U x k + if k = i then t * x j else 0))
          (if k = i then W l k * (dact (netH1 U x k) * x j) else 0) 0 := by
      intro k _
      by_cases hk : k = i
      · simp only [hk, ite_true]
        exact ((hact (netH1 U x i)).comp_of_eq 0 (hasDerivAt_affine' (netH1 U x i) (x j)) (by simp)).const_mul _
      · simp only [hk, ite_false, add_zero]
        exact hasDerivAt_const _ _
    have := (HasDerivAt.fun_sum hterm).mul_const r
    simpa only [Finset.sum_ite_eq', Finset.mem_univ, ite_true] using this
  have hf : (fun t => netOut act W (fun k l => U k l + if k = i ∧ l = j then t else 0) v x)
      = fun t => (∑ l, v l * act ((∑ k, W l k * act (netH1 U x k + if k = i then t * x j else 0)) * r))
          * (1 / (n : ℝ)) := by
    funext t
    rw [netOut_apply]
    congr 1
    refine Finset.sum_congr rfl fun l _ => ?_
    rw [netH2_apply]
    simp only [netH1_perturbU]
    rfl
  have h2eq : ∀ l, (∑ k, W l k * act (netH1 U x k + if k = i then (0 : ℝ) * x j else 0)) * r = netH2 act W U x l := by
    intro l
    rw [netH2_apply, hr]
    congr 1
    refine Finset.sum_congr rfl fun k _ => ?_
    split_ifs <;> simp
  have hin : HasDerivAt (fun t => netOut act W (fun k l => U k l + if k = i ∧ l = j then t else 0) v x)
      ((∑ l, v l * (dact (netH2 act W U x l) * (W l i * (dact (netH1 U x i) * x j) * r))) * (1 / (n : ℝ))) 0 := by
    rw [hf]
    refine (HasDerivAt.fun_sum fun l _ => ?_).mul_const _
    have := (hact _).comp_of_eq 0 (hh2 l) rfl
    rw [h2eq l] at this
    exact this.const_mul (v l)
  have h0 : netOut act W U v x = (fun t => netOut act W (fun k l => U k l + if k = i ∧ l = j then t else 0) v x) 0 := by
    simp
  have h := (hℓ (netOut act W U v x)).comp_of_eq 0 hin h0
  unfold netGradU
  rw [netDx1_apply]
  refine h.congr_deriv ?_
  unfold netDelta2
  rw [← hr]
  simp only [Finset.mul_sum, Finset.sum_mul]
  refine Finset.sum_congr rfl fun l _ => ?_
  ring

end Grad

end TensorEngine.BatchLimit
