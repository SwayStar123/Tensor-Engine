/- Round 3, composition: a pre-norm residual stream whose branch is one causal attention head, at init.

     z_s = rmsnormGain eps γ (x_l s)                    (per token s < T)
     P   = causalSoftmax (contract f (linear kq WQ z) (linear kk WK z))
     x_{l+1} t = x_l t + a · linear ko WO (attendMap P (linear kv WV z) t)

   The scores may depend on WQ, WK in any way (no hypothesis on their law; WQ, WK need not be independent of each
   other); the values' and the output's matrices are independent of everything before them in the block. Then
   attendMap P (linear kv WV z) t = linear kv WV ζ_t with ζ = attendMap P z (the attention-weighted normalised
   tokens), WV ⟂ ζ, WO ⟂ the value output, and the per-token recursion is exact:
     E ms(x_{l+1} t) = E ms(x_l t) + a² ko² sO² d kv² sV² E |ζ_t|²,
   with |ζ_t|² ≤ n γ² for every scores (weights nonnegative, summing to one). -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FunProp
import Mathlib.Tactic.NormNum
import TensorEngine.Proofs.Composition3.Layer

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace Comp3

open Ops

set_option linter.unusedSectionVars false

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

/-! ### Deterministic facts about the softmax weights -/

theorem causalSoftmaxRow_nonneg' {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (k : Fin T) :
    0 ≤ causalSoftmaxRow q s k := by
  rw [causalSoftmaxRow_eq]
  split_ifs
  · exact div_nonneg (Real.exp_pos _).le (Finset.sum_nonneg fun j _ => by split_ifs <;> positivity)
  · exact le_rfl

/-- (Σ_s p_s v_s)² ≤ Σ_s p_s v_s² for weights p ≥ 0 summing to one. -/
theorem weighted_sq_le {T : ℕ} (p v : Fin T → ℝ) (hp : ∀ s, 0 ≤ p s) (h1 : ∑ s, p s = 1) :
    (∑ s, p s * v s) ^ 2 ≤ ∑ s, p s * v s ^ 2 := by
  set mu := ∑ s, p s * v s
  have h0 : 0 ≤ ∑ s, p s * (v s - mu) ^ 2 := Finset.sum_nonneg fun s _ => mul_nonneg (hp s) (sq_nonneg _)
  have hexp : ∑ s, p s * (v s - mu) ^ 2 = ∑ s, p s * v s ^ 2 - 2 * mu * mu + mu ^ 2 * ∑ s, p s := by
    have hpt : ∀ s, p s * (v s - mu) ^ 2 = p s * v s ^ 2 - 2 * mu * (p s * v s) + mu ^ 2 * p s := fun s => by
      ring
    simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    rfl
  rw [hexp, h1] at h0
  nlinarith

/-- The attention-weighted normalised tokens have |ζ_t|² ≤ n γ² when every token has ms ≤ γ²: for ANY scores. -/
theorem attend_sq_le {T n : ℕ} (S : Fin T → Fin T → ℝ) (z : Fin T → Fin n → ℝ) (γ : ℝ)
    (hz : ∀ s, Ops.meanSquare n (z s) ≤ γ ^ 2) (t : Fin T) :
    ∑ j, (Ops.attendMap (Ops.causalSoftmax S) z t j) ^ 2 ≤ (n : ℝ) * γ ^ 2 := by
  have hp : ∀ s, 0 ≤ Ops.causalSoftmax S t s := fun s => causalSoftmaxRow_nonneg' t (S t) s
  have h1 : ∑ s, Ops.causalSoftmax S t s = 1 := causalSoftmaxRow_sum t (S t)
  have hzs : ∀ s, ∑ j, z s j ^ 2 ≤ (n : ℝ) * γ ^ 2 := by
    intro s
    have := hz s
    rw [Ops.meanSquare_eq] at this
    rcases Nat.eq_zero_or_pos n with hn | hn
    · subst hn; simp
    · rw [div_le_iff₀ (by exact_mod_cast hn)] at this
      linarith
  calc ∑ j, (Ops.attendMap (Ops.causalSoftmax S) z t j) ^ 2
      ≤ ∑ j, ∑ s, Ops.causalSoftmax S t s * z s j ^ 2 := by
        refine Finset.sum_le_sum fun j _ => ?_
        rw [attendMap_apply]
        exact weighted_sq_le _ (fun s => z s j) hp h1
    _ = ∑ s, Ops.causalSoftmax S t s * ∑ j, z s j ^ 2 := by
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun s _ => by rw [Finset.mul_sum]
    _ ≤ ∑ s, Ops.causalSoftmax S t s * ((n : ℝ) * γ ^ 2) :=
        Finset.sum_le_sum fun s _ => mul_le_mul_of_nonneg_left (hzs s) (hp s)
    _ = (n : ℝ) * γ ^ 2 := by rw [← Finset.sum_mul, h1, one_mul]

/-- Each coordinate is bounded too: |ζ_tj| ≤ B when every |z_sj| ≤ B. -/
theorem attend_abs_le {T n : ℕ} (S : Fin T → Fin T → ℝ) (z : Fin T → Fin n → ℝ) (B : ℝ)
    (hz : ∀ s j, |z s j| ≤ B) (t : Fin T) (j : Fin n) : |Ops.attendMap (Ops.causalSoftmax S) z t j| ≤ B := by
  have hp : ∀ s, 0 ≤ Ops.causalSoftmax S t s := fun s => causalSoftmaxRow_nonneg' t (S t) s
  have h1 : ∑ s, Ops.causalSoftmax S t s = 1 := causalSoftmaxRow_sum t (S t)
  rw [attendMap_apply]
  calc |∑ s, Ops.causalSoftmax S t s * z s j| ≤ ∑ s, |Ops.causalSoftmax S t s * z s j| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ s, Ops.causalSoftmax S t s * B := Finset.sum_le_sum fun s _ => by
        rw [abs_mul, abs_of_nonneg (hp s)]; exact mul_le_mul_of_nonneg_left (hz s j) (hp s)
    _ = B := by rw [← Finset.sum_mul, h1, one_mul]

/-- The value projection commutes with the attention average: attendMap P (linear kv WV z) t c
    = (Σ_j WV_cj (attendMap P z) t j) kv. -/
theorem attendMap_linear {T n d : ℕ} (P : Fin T → Fin T → ℝ) (kv : ℝ) (WV : Fin d → Fin n → ℝ)
    (z : Fin T → Fin n → ℝ) (t : Fin T) (c : Fin d) :
    Ops.attendMap P (fun s => Ops.linear kv WV (z s)) t c = (∑ j, WV c j * Ops.attendMap P z t j) * kv := by
  simp only [attendMap_apply, linear_apply, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun s _ => by ring

/-! ### Measurability of the pieces -/

theorem measurable_causalSoftmax {T : ℕ} : Measurable (fun S : Fin T → Fin T → ℝ => Ops.causalSoftmax S) := by
  refine Measurable.of_eval fun q => Measurable.of_eval fun k => ?_
  have : (fun S : Fin T → Fin T → ℝ => Ops.causalSoftmax S q k)
      = fun S => if k ≤ q then Real.exp (S q k) / ∑ j, (if j ≤ q then Real.exp (S q j) else 0) else 0 := by
    funext S; exact causalSoftmaxRow_eq q (S q) k
  rw [this]
  by_cases hk : k ≤ q
  · simp only [hk, ite_true]
    refine Measurable.div (by fun_prop) (Finset.measurable_sum _ fun j _ => ?_)
    by_cases hj : j ≤ q
    · simp only [hj, ite_true]; fun_prop
    · simp only [hj, ite_false]; exact measurable_const
  · simp only [hk, ite_false]; exact measurable_const

/-- The attention-weighted normalised tokens ζ = attendMap P z as a function of (stream, WQ, WK). -/
@[irreducible] noncomputable def attnZeta {T n dq : ℕ} (kq kk f eps γ : ℝ) (WQ WK : Fin dq → Fin n → ℝ) (y : Fin T → Fin n → ℝ) :
    Fin T → Fin n → ℝ :=
  Ops.attendMap (Ops.causalSoftmax (Ops.contract f (fun s => Ops.linear kq WQ (Ops.rmsnormGain eps (fun _ => γ) (y s)))
    (fun s => Ops.linear kk WK (Ops.rmsnormGain eps (fun _ => γ) (y s)))))
    (fun s => Ops.rmsnormGain eps (fun _ => γ) (y s))

theorem measurable_attnZeta (T n dq : ℕ) (kq kk f eps γ : ℝ) :
    Measurable (fun q : (Fin T → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) × (Fin dq → Fin n → ℝ)) =>
      attnZeta kq kk f eps γ q.2.1 q.2.2 q.1) := by
  have hG := measurable_rmsnormGain n eps γ
  have hz : Measurable (fun q : (Fin T → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) × (Fin dq → Fin n → ℝ)) =>
      fun s => Ops.rmsnormGain eps (fun _ => γ) (q.1 s)) :=
    Measurable.of_eval fun s => hG.comp ((measurable_pi_apply s).comp measurable_fst)
  have hzc : ∀ s j, Measurable (fun q : (Fin T → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) × (Fin dq → Fin n → ℝ)) =>
      Ops.rmsnormGain eps (fun _ => γ) (q.1 s) j) := fun s j => (measurable_pi_apply j).comp
        ((measurable_pi_apply s).comp hz)
  have hS : Measurable (fun q : (Fin T → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) × (Fin dq → Fin n → ℝ)) =>
      Ops.contract f (fun s => Ops.linear kq q.2.1 (Ops.rmsnormGain eps (fun _ => γ) (q.1 s)))
        (fun s => Ops.linear kk q.2.2 (Ops.rmsnormGain eps (fun _ => γ) (q.1 s)))) := by
    refine Measurable.of_eval fun t => Measurable.of_eval fun u => ?_
    simp only [contract_apply, linear_apply]
    refine (Finset.measurable_sum _ fun c _ => ?_).mul_const f
    refine ((Finset.measurable_sum _ fun j _ => ?_).mul_const kq).mul
      ((Finset.measurable_sum _ fun j _ => ?_).mul_const kk)
    · have h1 : Measurable (fun q : (Fin T → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) × (Fin dq → Fin n → ℝ)) =>
          q.2.1 c j) := by fun_prop
      exact h1.mul (hzc t j)
    · have h1 : Measurable (fun q : (Fin T → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) × (Fin dq → Fin n → ℝ)) =>
          q.2.2 c j) := by fun_prop
      exact h1.mul (hzc u j)
  have hP := measurable_causalSoftmax.comp hS
  refine Measurable.of_eval fun t => Measurable.of_eval fun j => ?_
  simp only [attnZeta, attendMap_apply]
  refine Finset.measurable_sum _ fun s _ => ?_
  have h1 : Measurable (fun q : (Fin T → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) × (Fin dq → Fin n → ℝ)) =>
      Ops.causalSoftmax (Ops.contract f (fun s => Ops.linear kq q.2.1 (Ops.rmsnormGain eps (fun _ => γ) (q.1 s)))
        (fun s => Ops.linear kk q.2.2 (Ops.rmsnormGain eps (fun _ => γ) (q.1 s)))) t s) :=
    (measurable_pi_apply s).comp ((measurable_pi_apply t).comp hP)
  exact h1.mul (hzc s j)

end Comp3
end TensorEngine
