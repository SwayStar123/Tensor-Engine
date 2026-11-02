/- Pseudo-Lipschitz functions form an algebra closed under Gaussian conditioning; the variance slope of the
   conditional mean is pseudo-Lipschitz. -/
import TensorEngine.Proofs.CLT.ScaledGaussianDerivative
import TensorEngine.Proofs.Limits.Netsor
import TensorEngine.Proofs.Programs.Master

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Limits

lemma PseudoLipschitz.mono_deg {k : ℕ} {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p p' : ℕ}
    (hf : PseudoLipschitz f L p) (h : p ≤ p') : PseudoLipschitz f |L| p' := fun u u' =>
  (hf.abs_const u u').trans (mul_le_mul_of_nonneg_right
    (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (by linarith [norm_nonneg u, norm_nonneg u']) h)
      (abs_nonneg L)) (norm_nonneg _))

end TensorEngine.Limits

namespace TensorEngine.CLT

open Limits

/-- Pseudo-Lipschitz for some constant and degree. -/
def IsPL {k : ℕ} (f : (Fin k → ℝ) → ℝ) : Prop :=
  ∃ L p, PseudoLipschitz f L p

lemma IsPL.const {k : ℕ} (c : ℝ) : IsPL (fun _ : Fin k → ℝ => c) :=
  ⟨0, 0, fun u u' => by simp⟩

lemma IsPL.add {k : ℕ} {f g : (Fin k → ℝ) → ℝ} (hf : IsPL f) (hg : IsPL g) :
    IsPL (fun u => f u + g u) := by
  obtain ⟨L, p, hf⟩ := hf
  obtain ⟨L', p', hg⟩ := hg
  have h1 := hf.mono_deg (le_max_left p p')
  have h2 := hg.mono_deg (le_max_right p p')
  refine ⟨|L| + |L'|, max p p', fun u u' => ?_⟩
  calc |f u + g u - (f u' + g u')| = |(f u - f u') + (g u - g u')| := by ring_nf
    _ ≤ |f u - f u'| + |g u - g u'| := abs_add_le _ _
    _ ≤ |L| * (1 + ‖u‖ + ‖u'‖) ^ max p p' * ‖u - u'‖ +
          |L'| * (1 + ‖u‖ + ‖u'‖) ^ max p p' * ‖u - u'‖ := add_le_add (h1 u u') (h2 u u')
    _ = (|L| + |L'|) * (1 + ‖u‖ + ‖u'‖) ^ max p p' * ‖u - u'‖ := by ring

lemma IsPL.smul {k : ℕ} {f : (Fin k → ℝ) → ℝ} (c : ℝ) (hf : IsPL f) : IsPL (fun u => c * f u) := by
  obtain ⟨L, p, hf⟩ := hf
  refine ⟨|c| * |L|, p, fun u u' => ?_⟩
  calc |c * f u - c * f u'| = |c| * |f u - f u'| := by rw [← mul_sub, abs_mul]
    _ ≤ |c| * (|L| * (1 + ‖u‖ + ‖u'‖) ^ p * ‖u - u'‖) :=
        mul_le_mul_of_nonneg_left (hf.abs_const u u') (abs_nonneg c)
    _ = |c| * |L| * (1 + ‖u‖ + ‖u'‖) ^ p * ‖u - u'‖ := by ring

lemma IsPL.sub {k : ℕ} {f g : (Fin k → ℝ) → ℝ} (hf : IsPL f) (hg : IsPL g) :
    IsPL (fun u => f u - g u) := by
  simpa only [neg_one_mul, ← sub_eq_add_neg] using hf.add (hg.smul (-1))

lemma IsPL.mul {k : ℕ} {f g : (Fin k → ℝ) → ℝ} (hf : IsPL f) (hg : IsPL g) :
    IsPL (fun u => f u * g u) := by
  obtain ⟨L, p, hf⟩ := hf
  obtain ⟨L', p', hg⟩ := hg
  exact ⟨_, _, Programs.PseudoLipschitz.mul' hf hg⟩

lemma IsPL.sum {k : ℕ} {T : Type*} (s : Finset T) {f : T → (Fin k → ℝ) → ℝ} (hf : ∀ t, IsPL (f t)) :
    IsPL (fun u => ∑ t ∈ s, f t u) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using IsPL.const (k := k) 0
  | insert a s ha ih =>
      simp only [Finset.sum_insert ha]
      exact (hf a).add ih

lemma IsPL.condAvg {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} (hψ : IsPL ψ) (v : NNReal) :
    IsPL (condAvg ψ v) := by
  obtain ⟨L, p, h⟩ := hψ
  exact ⟨_, _, pseudoLipschitz_condAvg h v⟩

lemma IsPL.sq {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : IsPL f) : IsPL (fun u => f u ^ 2) := by
  obtain ⟨L, p, h⟩ := hf
  exact ⟨_, _, h.sq⟩

lemma IsPL.continuous {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : IsPL f) : Continuous f := by
  obtain ⟨L, p, h⟩ := hf
  exact h.continuous

lemma isPL_norm_pow {k : ℕ} (q : ℕ) : IsPL (fun u : Fin k → ℝ => (1 + ‖u‖) ^ (q + 1)) :=
  ⟨_, _, pseudoLipschitz_one_add_norm_pow q⟩

lemma isPL_last {k : ℕ} : IsPL (fun y : Fin (k + 1) → ℝ => y (Fin.last k)) := by
  refine ⟨1, 0, fun u u' => ?_⟩
  simp only [pow_zero, mul_one, one_mul]
  exact norm_le_pi_norm (u - u') (Fin.last k)

end TensorEngine.CLT
