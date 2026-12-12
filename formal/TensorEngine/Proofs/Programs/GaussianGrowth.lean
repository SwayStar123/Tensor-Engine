import TensorEngine.Proofs.GaussPi
import TensorEngine.Proofs.Limits.Netsor

open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal

namespace TensorEngine.Programs

lemma integrable_one_add_norm_pow_stdPi (k r : ℕ) :
    Integrable (fun ξ : Fin k → ℝ => (1 + ‖ξ‖) ^ r) (stdPi k) := by
  refine Integrable.mono' (Integrable.fintype_prod (f := fun _ (x : ℝ) => (1 + |x|) ^ r)
    (μ := fun _ => gaussianReal 0 1) fun _ => Limits.integrable_one_add_abs_pow r 1)
    (by fun_prop) (Eventually.of_forall fun u => ?_)
  rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
  exact Limits.one_add_norm_pow_le_prod u r

/-- A polynomially bounded function is integrable under N(0, I_k). -/
lemma integrable_stdPi_of_growth {k : ℕ} {g : (Fin k → ℝ) → ℝ} (hg : AEStronglyMeasurable g (stdPi k))
    {C : ℝ} {r : ℕ} (hb : ∀ x, |g x| ≤ C * (1 + ‖x‖) ^ r) : Integrable g (stdPi k) :=
  Integrable.mono' ((integrable_one_add_norm_pow_stdPi k r).const_mul C) hg
    (Eventually.of_forall fun x => by rw [Real.norm_eq_abs]; exact hb x)

/-- Every positive integral moment exists under a polynomial growth bound. -/
lemma memLp_stdPi_of_growth {k q : ℕ} (hq : 0 < q) {f : (Fin k → ℝ) → ℝ} (hf : Measurable f)
    {C : ℝ} {p : ℕ} (h : ∀ e, |f e| ≤ C * (1 + ‖e‖) ^ p) : MemLp f (q : ℝ≥0∞) (stdPi k) := by
  refine (integrable_norm_rpow_iff hf.aestronglyMeasurable
    (by exact_mod_cast hq.ne') (ENNReal.natCast_ne_top q)).1 ?_
  simp only [ENNReal.toReal_natCast, Real.rpow_natCast, Real.norm_eq_abs]
  refine integrable_stdPi_of_growth (hf.abs.pow_const q).aestronglyMeasurable
    (C := C ^ q) (r := p * q) fun x => ?_
  rw [abs_of_nonneg (pow_nonneg (abs_nonneg (f x)) q), pow_mul, ← mul_pow]
  exact pow_le_pow_left₀ (abs_nonneg _) (h x) q

end TensorEngine.Programs
