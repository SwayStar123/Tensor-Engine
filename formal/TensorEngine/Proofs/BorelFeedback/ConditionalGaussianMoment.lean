-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Envelope
import TensorEngine.Proofs.Programs.Measurable.PolyClass

open Filter MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs.Measurable (PolyBounded memLp_of_le norm_snoc_le measurable_snoc)

/-- Deterministic row scale in the polynomial Gaussian conditional-moment estimate. -/
def conditionalMagnitude {d : ℕ} (u : Row d) (a σ : ℝ) : ℝ :=
  1 + ‖u‖ + |a| + |σ|

lemma conditionalMagnitude_nonneg {d : ℕ} (u : Row d) (a σ : ℝ) :
    0 ≤ conditionalMagnitude u a σ := by unfold conditionalMagnitude; positivity

/-- The polynomial argument for a row with one affine Gaussian coordinate. -/
lemma one_add_norm_affine_snoc_le {d : ℕ} (u : Row d) (a σ z : ℝ) :
    1 + ‖Fin.snoc (α := fun _ => ℝ) u (a+σ*z)‖ ≤
      conditionalMagnitude u a σ * (1+|z|) := by
  have h := norm_snoc_le u (a+σ*z)
  have h' := abs_add_le a (σ*z)
  rw [abs_mul] at h'
  unfold conditionalMagnitude
  nlinarith [mul_nonneg (norm_nonneg u) (abs_nonneg z), mul_nonneg (abs_nonneg a) (abs_nonneg z),
    abs_nonneg σ, abs_nonneg z]

private lemma abs_affine_test_bound {d p : ℕ} {g : Row (d+1) → ℝ} {C : ℝ} (hC : 0 ≤ C)
    (hg : ∀ u, |g u| ≤ C*(1+‖u‖)^p) (u : Row d) (a σ z : ℝ) :
    |g (Fin.snoc (α := fun _ => ℝ) u (a+σ*z))| ≤
      C * (conditionalMagnitude u a σ)^p * (1+|z|)^p := by
  exact (hg _).trans ((mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (by positivity) (one_add_norm_affine_snoc_le u a σ z) p) hC).trans_eq
    (by rw [mul_pow, mul_assoc]))

/-- Every fixed affine conditional row has all polynomial test moments. -/
lemma affine_snoc_test_memLp {d : ℕ} {g : Row (d+1) → ℝ} (hm : Measurable g) (hg : PolyBounded g)
    (u : Row d) (a σ : ℝ) (e : ℕ) :
    MemLp (fun z => g (Fin.snoc (α := fun _ => ℝ) u (a+σ*z))) e (gaussianReal 0 1) := by
  obtain ⟨C, hC, p, h⟩ := hg.exists_nonneg
  have he : Measurable fun z : ℝ => g (Fin.snoc (α := fun _ => ℝ) u (a+σ*z)) :=
    hm.comp ((measurable_snoc d).comp (measurable_const.prodMk (by fun_prop)))
  exact memLp_of_le he e (abs_affine_test_bound hC h u a σ)

/-- Expected conditional moments grow polynomially in the row norm, mean, and scale. -/
lemma affine_snoc_test_moment_le {d p : ℕ} {g : Row (d+1) → ℝ} {C : ℝ} (hC : 0 ≤ C)
    (hm : Measurable g) (hg : ∀ u, |g u| ≤ C*(1+‖u‖)^p) (u : Row d) (a σ : ℝ) (e : ℕ) :
    (∫ z, |g (Fin.snoc (α := fun _ => ℝ) u (a+σ*z))|^e ∂gaussianReal 0 1) ≤
      C^e * (conditionalMagnitude u a σ)^(p*e) *
        ∫ z : ℝ, (1+|z|)^(p*e) ∂gaussianReal 0 1 := by
  let c := C^e * (conditionalMagnitude u a σ)^(p*e)
  rw [← integral_const_mul]
  apply integral_mono_of_nonneg (ae_of_all _ fun _ => by positivity)
    ((TensorEngine.Limits.integrable_one_add_abs_pow (p*e) 1).const_mul c)
  refine ae_of_all _ fun z => ?_
  have hb := pow_le_pow_left₀ (abs_nonneg _) (abs_affine_test_bound hC hg u a σ z) e
  simpa only [c,mul_pow,← pow_mul] using hb

end TensorEngine.BorelFeedback
