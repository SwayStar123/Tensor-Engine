import TensorEngine.Proofs.BorelFeedback.FirstRepeat
import TensorEngine.Proofs.BorelFeedback.GaussianColumn
import TensorEngine.Proofs.Programs.ClipMom.Seed

open Filter MeasureTheory ProbabilityTheory
open scoped Topology ENNReal Classical

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

lemma pivot_zero_of_const_one {M L : ℕ} (P : Program M L)
    (h : ∀ u, P.freeze 0 u = 1) : P.pivot 0 = 1 := by
  have hempty : Programs.Measurable.retained P.mat P.tr 1 P.freeze (P.pop 0).law
      (cls P.mat P.tr 0) = ∅ := by
    simp only [Programs.Measurable.retained, Finset.range_zero, Finset.filter_empty]
  have hr (u : Row 0) : Programs.Measurable.resStar P.mat P.tr 1 P.freeze (P.pop 0).law u = 1 := by
    simp only [Programs.Measurable.resStar, hempty, Finset.sum_empty, sub_zero, inp,
      dite_eq_left le_rfl, Pi.one_apply, one_mul, h]
  unfold Program.pivot Programs.Measurable.qStar
  simp_rw [hr, one_pow]
  change (∫ _ : Row 0, (1 : ℝ) ∂Measure.dirac Fin.elim0) = 1
  simp

lemma first_pop_mean {M L : ℕ} (P : Program M L) (h0 : P.freeze 0 Fin.elim0 = 1) :
    (∫ u, u 0 ∂(P.pop 1).law) = 0 := by
  rw [first_pop_constant_law P h0,
    Programs.Measurable.integral_limLaw_one (fun _ => measurable_const) (by simp) (measurable_pi_apply 0)]
  exact integral_id_gaussianReal

lemma first_run_const {M L n : ℕ} (P : Program M L) (htr : P.tr 0 = false)
    (hX : ∀ (G : Fin n → Row 0) i, P.X 0 G i = 1)
    (W : Idx M n → ℝ) (i : Fin n) :
    P.run n 1 W i 0 = (1 / Real.sqrt n) * ∑ j, W (P.mat 0,i,j) := by
  simpa [Program.run, ClipMom.act, htr, hX, Ops.linear_apply, blk, mul_comm] using
    congrFun (ClipMom.gvarsT_last (mat := P.mat) (tr := P.tr) P.X (k := 0) W) i

lemma standard_gaussian_square :
    (∫ z, z^2 ∂gaussianReal 0 1) = 1 := by
  have h := variance_fun_id_gaussianReal (μ := 0) (v := 1)
  rw [variance_eq_integral measurable_id'.aemeasurable, integral_id_gaussianReal] at h
  simpa using h

/-- A program reading the first constant-input column has a nonzero sample mean a.s. -/
lemma first_sample_mean_ne_zero {M L n : ℕ} (P : Program M L) (hn : 0 < n)
    (htr : P.tr 0 = false) (hX : ∀ (G : Fin n → Row 0) i, P.X 0 G i = 1)
    {R : (Idx M n → ℝ) → ℝ} (he : ∀ W, R W = avg fun i => P.run n 1 W i 0) :
    ∀ᵐ W ∂matsLaw M n, R W ≠ 0 := by
  filter_upwards [gaussianColumn_mean_ne_zero (P.mat 0) hn] with W hW
  rw [he]
  simp_rw [first_run_const P htr hX]
  exact hW

end TensorEngine.BorelFeedback
