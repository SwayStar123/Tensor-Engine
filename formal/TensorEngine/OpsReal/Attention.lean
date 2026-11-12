/- Area Attention's executable ops (`TensorEngine/Ops/Attention.lean`) over ℝ: bridge lemmas from their fold forms to
   Mathlib's, used by `TensorEngine/Proofs/Attention.lean`. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import TensorEngine.Ops.Attention
import TensorEngine.OpsReal

open Finset

namespace TensorEngine.Ops

@[simp] theorem contractBackA_apply {Tq Tk d : ℕ} (k : ℝ) (dS : Fin Tq → Fin Tk → ℝ) (b : Fin Tk → Fin d → ℝ)
    (q : Fin Tq) (c : Fin d) : contractBackA k dS b q c = ∑ j, dS q j * k * b j c := by
  simp [contractBackA, sumFin_eq_sum]

@[simp] theorem contractBackB_apply {Tq Tk d : ℕ} (k : ℝ) (dS : Fin Tq → Fin Tk → ℝ) (a : Fin Tq → Fin d → ℝ)
    (j : Fin Tk) (c : Fin d) : contractBackB k dS a j c = ∑ q, dS q j * k * a q c := by
  simp [contractBackB, sumFin_eq_sum]

theorem causalSoftmaxBackRow_apply {T : ℕ} (q : Fin T) (s dP : Fin T → ℝ) (k : Fin T) :
    causalSoftmaxBackRow q s dP k
      = causalSoftmaxRow q s k * (dP k - ∑ j, dP j * causalSoftmaxRow q s j) := by
  simp [causalSoftmaxBackRow, sumFin_eq_sum]

theorem causalSinkBackRow_apply {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (b : ℝ) (dP : Fin T → ℝ) (k : Fin T) :
    causalSinkBackRow q s b dP k
      = causalSinkRow q s b k * (dP k - ∑ j, dP j * causalSinkRow q s b j) := by
  simp [causalSinkBackRow, sumFin_eq_sum]

theorem causalSinkBackSink_apply {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (b : ℝ) (dP : Fin T → ℝ) :
    causalSinkBackSink q s b dP = -(causalSinkWeight q s b * ∑ j, dP j * causalSinkRow q s b j) := by
  simp only [causalSinkBackSink, sumFin_eq_sum]
  ring

@[simp] theorem attendBackP_apply {Tq Tk d : ℕ} (g : Fin Tq → Fin d → ℝ) (v : Fin Tk → Fin d → ℝ) (q : Fin Tq)
    (k : Fin Tk) : attendBackP g v q k = ∑ c, g q c * v k c := by
  simp [attendBackP, sumFin_eq_sum]

@[simp] theorem attendBackV_apply {Tq Tk d : ℕ} (p : Fin Tq → Fin Tk → ℝ) (g : Fin Tq → Fin d → ℝ) (k : Fin Tk)
    (c : Fin d) : attendBackV p g k c = ∑ q, g q c * p q k := by
  simp [attendBackV, sumFin_eq_sum]

end TensorEngine.Ops
