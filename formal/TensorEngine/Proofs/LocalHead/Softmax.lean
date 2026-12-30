/- Finite causal softmax *inside* a growing row. Binary logadd uses only
   Lipschitz unary functions; exp is applied only to log probabilities. -/
import TensorEngine.Proofs.LocalHead.Code
import TensorEngine.OpsReal.Attention
import TensorEngine.Proofs.Elementwise
import TensorEngine.Proofs.Transformer.Witness

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.LocalHead

open GenX

variable {Tag Vec : Type} {P : Tag → Prop} {S : ℕ}

private lemma lipLogistic : Lip logistic := by
  refine lip_of_deriv hasDerivAt_logistic zero_le_one fun x => ?_
  rw [dlogistic, abs_neg, abs_of_pos (by positivity), inv_le_one₀ (by positivity)]
  exact le_add_of_nonneg_right (Real.exp_pos _).le

private lemma lipExp : Lip fun x => Real.exp (min x 0) := by
  refine ⟨1, zero_le_one, fun x y => ?_⟩
  rw [one_mul]
  exact (abs_exp_sub_exp_le_of_nonpos (min_le_right _ _) (min_le_right _ _)).trans
    (by simpa using abs_min_sub_min_le_max x (0 : ℝ) y 0)

private def logSum (s : Fin S → Code P Vec) (q : Fin S) : List (Fin S) → Code P Vec
  | [] => s q
  | j :: js => s j + applyLip lipLogistic (s j - logSum s q js)

private lemma exp_logSum (ρ : Env Tag Vec) (s : Fin S → Code P Vec) (q : Fin S) (js : List (Fin S)) :
    Real.exp (val ρ (logSum s q js)) =
      (js.map fun j => Real.exp (val ρ (s j))).sum + Real.exp (val ρ (s q)) := by
  induction js with
  | nil => simp [logSum]
  | cons j js ih =>
    simp only [logSum, val_add, val_applyLip, val_sub, logistic, List.map_cons, List.sum_cons]
    rw [Real.exp_add, Real.exp_log (by positivity), mul_add, mul_one, ← Real.exp_add,
      neg_sub, add_sub_cancel, ih, add_assoc]

/-- Seed with the diagonal so even the first prefix is nonempty. -/
def softmax (q : Fin S) (s : Fin S → Code P Vec) (k : Fin S) : Code P Vec :=
  if k ≤ q then applyLip lipExp (s k - logSum s q ((Iic q).erase q).toList)
  else const 0

@[simp] theorem val_softmax (ρ : Env Tag Vec) (q : Fin S) (s : Fin S → Code P Vec) (k : Fin S) :
    val ρ (softmax q s k) = Ops.causalSoftmaxRow q (fun j => val ρ (s j)) k := by
  rw [Ops.causalSoftmaxRow_eq, softmax]
  split
  · next hk =>
    let z := logSum s q ((Iic q).erase q).toList
    have hz : Real.exp (val ρ z) = ∑ j ∈ Iic q, Real.exp (val ρ (s j)) := by
      unfold z
      rw [exp_logSum, sum_map_toList, sum_erase_add _ _ (mem_Iic.mpr le_rfl)]
    have hle : val ρ (s k) ≤ val ρ z := by
      rw [← Real.exp_le_exp, hz]
      exact single_le_sum (f := fun j => Real.exp (val ρ (s j))) (fun _ _ => (Real.exp_pos _).le) (mem_Iic.mpr hk)
    rw [val_applyLip, val_sub, min_eq_left (sub_nonpos.mpr hle), Real.exp_sub, hz, ← Finset.sum_filter,
      show univ.filter (fun j => j ≤ q) = Iic q by ext; simp]
  · rfl

/-- Symmetric Jacobian, with the same causal mask in both occurrences. -/
def softBack (q : Fin S) (s u : Fin S → Code P Vec) (k : Fin S) : Code P Vec :=
  softmax q s k * (u k - total fun j => u j * softmax q s j)

@[simp] theorem val_softBack (ρ : Env Tag Vec) (q : Fin S) (s u : Fin S → Code P Vec) (k : Fin S) :
    val ρ (softBack q s u k) =
      Ops.causalSoftmaxBackRow q (fun j => val ρ (s j)) (fun j => val ρ (u j)) k := by
  simp [softBack, Ops.causalSoftmaxBackRow_apply]

/-- Fixed vocabulary, any targets. The logits may themselves be sums of readout moments. -/
def ce (y : Fin S → ℝ) (s : Fin S → Code P Vec) (o : Fin S) : Code P Vec :=
  softmax ⟨S - 1, by have := o.isLt; omega⟩ s o - const (y o)

@[simp] theorem val_ce (ρ : Env Tag Vec) (y : Fin S → ℝ) (s : Fin S → Code P Vec) (o : Fin S) :
    val ρ (ce y s o) = Transformer.ceDeriv y (fun j => val ρ (s j)) o := by
  simp [ce, Transformer.ceDeriv]

end TensorEngine.Programs.AdamNet.LocalHead
