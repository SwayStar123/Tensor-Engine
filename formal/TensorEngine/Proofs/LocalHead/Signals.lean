/- The fixed-vocabulary CE signal and the row-local gate. -/
import TensorEngine.Proofs.LocalHead.Code
import TensorEngine.Proofs.Transformer.Witness

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.LocalHead

open GenX

/-- The target mass hypothesis is essential: for a general weight vector
    the softmax term in the derivative is multiplied by its total mass. -/
theorem ce_gradient {O : ℕ} (y : Fin O → ℝ) (hy : ∑ j, y j = 1)
    (F : ℝ → Fin O → ℝ) (d : Fin O → ℝ) {t : ℝ} (hd : ∀ j, HasDerivAt (fun s => F s j) (d j) t) :
    HasDerivAt (fun s => Transformer.ceLoss y (F s)) (∑ j, Transformer.ceDeriv y (F t) j * d j) t := by
  have hn : 0 < O := by
    by_contra! h
    obtain rfl : O = 0 := by omega
    simp at hy
  let q : Fin O := ⟨O - 1, by omega⟩
  have hq (j : Fin O) : j ≤ q := Fin.le_def.mpr (by dsimp [q]; omega)
  let p := Ops.causalSoftmaxRow q (F t)
  have hlog (j : Fin O) : HasDerivAt (fun s => Real.log (Ops.causalSoftmaxRow q (F s) j))
      (d j - ∑ k, d k * p k) t := by
    have hj : 0 < Ops.causalSoftmaxRow q (F t) j := by
      simp only [Ops.causalSoftmaxRow_eq, hq, ite_true]
      exact div_pos (Real.exp_pos _) (sum_pos (fun _ _ => Real.exp_pos _) ⟨q, mem_univ _⟩)
    have h := AttnNet.softmaxRow_hasDerivAt_curve q j (fun k s => F s k) d hd
    refine (h.log hj.ne').congr_deriv ?_
    rw [Ops.causalSoftmaxBackRow_apply, mul_div_cancel_left₀ _ hj.ne']
  have h := (HasDerivAt.fun_sum (u := univ) fun j _ => (hlog j).const_mul (y j)).neg
  refine h.congr_deriv ?_
  simp only [Transformer.ceDeriv, mul_sub, sub_mul, sum_sub_distrib, ← sum_mul, hy, one_mul]
  rw [neg_sub]
  exact congrArg (· - ∑ j, y j * d j) (sum_congr rfl fun _ _ => mul_comm _ _)

variable {Tag Vec : Type} {P : Tag → Prop}

def silu (x : Code P Vec) : Code P Vec :=
  applyLip (lip_of_deriv Coefficients.silu_sups.1 (by norm_num) Coefficients.silu_sups.2.1) x

def siluBack (x u : Code P Vec) : Code P Vec :=
  u * applyLip (f := Ops.siluVjp 1) ⟨1/2, by norm_num, Coefficients.silu_sups.2.2⟩ x

/-- Both product edges; the first continues through the activation. -/
theorem gate (ρ : Env Tag Vec) (x y u : Code P Vec) :
    val ρ (silu x * y) = Ops.mulElem (Ops.silu (val ρ x)) (val ρ y) ∧
    val ρ (siluBack x (u * y)) = Ops.siluVjp (Ops.mulElem (val ρ u) (val ρ y)) (val ρ x) ∧
    val ρ (u * silu x) = Ops.mulElem (val ρ u) (Ops.silu (val ρ x)) := by
  refine ⟨?_, ?_, ?_⟩
  · rw [val_mul, silu, val_applyLip, Ops.mulElem]
  · rw [siluBack, val_mul, val_mul]
    change val ρ u * val ρ y * Ops.siluVjp 1 (val ρ x) = _
    simp only [Ops.mulElem, Ops.siluVjp, one_mul, mul_assoc]
  · rw [val_mul, silu, val_applyLip, Ops.mulElem]

end TensorEngine.Programs.AdamNet.LocalHead
