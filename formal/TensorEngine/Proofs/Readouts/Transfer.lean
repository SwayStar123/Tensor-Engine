import Mathlib

/-!
This module proves the deterministic approximate-minimizer transfer inequality.
The requested expectation clipping theorem and causal product propagation theorem
are left for a later module: formalizing their measure-integrability and triangular
recursion interfaces would require substantially more infrastructure than the
standalone deterministic result below.
-/

namespace TensorEngine.Readouts

/-- Uniform objective error transfers an approximate minimizer with twice the error. -/
theorem approximate_minimizer_transfer {H : Type*} [Nonempty H]
    (md m : H → ℝ) (eps eps' : ℝ) (hstar hd : H)
    (hunif : ∀ h, |md h - m h| ≤ eps)
    (hmin : ∀ h, m hstar ≤ m h)
    (happrox : md hd ≤ sInf (Set.range md) + eps') :
    m hd - m hstar ≤ 2 * eps + eps' := by
  have hinf : sInf (Set.range md) ≤ md hstar := by
    apply csInf_le
    · refine ⟨m hstar - eps, ?_⟩
      rintro y ⟨h, rfl⟩
      have herr := (abs_le.mp (hunif h)).1
      have hm := hmin h
      linarith
    · exact Set.mem_range_self hstar
  have hd_err : m hd ≤ md hd + eps := by
    have := (abs_le.mp (hunif hd)).1
    linarith
  have hs_err : md hstar ≤ m hstar + eps := by
    have := (abs_le.mp (hunif hstar)).2
    linarith
  linarith

end TensorEngine.Readouts
