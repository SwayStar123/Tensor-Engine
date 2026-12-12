import TensorEngine.Proofs.Limits.PseudoLipschitz

namespace TensorEngine.Programs

open Limits (PseudoLipschitz)

lemma pseudoLipschitz_coord {k : ℕ} (a : Fin k) : PseudoLipschitz (fun u : Fin k → ℝ => u a) 1 0 := by
  intro u u'
  simp only [pow_zero, one_mul]
  have := norm_le_pi_norm (u - u') a
  rwa [Pi.sub_apply, Real.norm_eq_abs] at this

lemma PseudoLipschitz.mul' {k : ℕ} {f g : (Fin k → ℝ) → ℝ} {Lf Lg : ℝ} {pf pg : ℕ}
    (hf : PseudoLipschitz f Lf pf) (hg : PseudoLipschitz g Lg pg) :
    PseudoLipschitz (fun u => f u * g u) ((|f 0| + |Lf|) * |Lg| + (|g 0| + |Lg|) * |Lf|) (pf + pg + 1) := by
  intro u u'
  set s := 1 + ‖u‖ + ‖u'‖
  have hs1 : 1 ≤ s := by linarith [norm_nonneg u, norm_nonneg u']
  have hfu : |f u| ≤ (|f 0| + |Lf|) * s ^ (pf + 1) :=
    (hf.growth u).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
      (by linarith [norm_nonneg u']) _) (by positivity))
  have hgu : |g u'| ≤ (|g 0| + |Lg|) * s ^ (pg + 1) :=
    (hg.growth u').trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
      (by linarith [norm_nonneg u]) _) (by positivity))
  have hdf := hf.abs_const u u'
  have hdg := hg.abs_const u u'
  calc |f u * g u - f u' * g u'| = |f u * (g u - g u') + g u' * (f u - f u')| := by ring_nf
    _ ≤ |f u| * |g u - g u'| + |g u'| * |f u - f u'| := by
        refine (abs_add_le _ _).trans ?_
        rw [abs_mul, abs_mul]
    _ ≤ ((|f 0| + |Lf|) * s ^ (pf + 1)) * (|Lg| * s ^ pg * ‖u - u'‖)
        + ((|g 0| + |Lg|) * s ^ (pg + 1)) * (|Lf| * s ^ pf * ‖u - u'‖) := by
        gcongr
    _ = ((|f 0| + |Lf|) * |Lg| + (|g 0| + |Lg|) * |Lf|) * s ^ (pf + pg + 1) * ‖u - u'‖ := by
        ring

end TensorEngine.Programs
