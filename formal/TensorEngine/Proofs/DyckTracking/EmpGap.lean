/- Compare the fitted marginal and common innovation laws in standardized
   coordinates. This works unchanged at scale zero: no inverse empirical pivot. -/
import TensorEngine.Proofs.DyckTracking.EmpLocal
import TensorEngine.Proofs.Programs.Measurable.SeedGood

open MeasureTheory ProbabilityTheory Finset Filter Real Matrix
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.DyckTracking.Empirical

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward GenX

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k p q : ℕ}
  {R : WithTop ℝ} {U : Usage C M 0} {x : Sample U K R k} {A : ℝ} {F : Row (k+1) → Jet p}

local notation "outC" => U.skeleton.outputClass k
local notation "γ" => gaussianReal 0 1

/-- Smoothing at relative variance loss ℓ costs O(ℓ), even for a test
depending discontinuously on the newly sampled row. -/
lemma standard_gap {f : ℝ → ℝ} (hm : Measurable f) (hg : ∀ y, |f y| ≤ A * (1 + |y|)^q)
    {l : ℝ} (hl : 0 ≤ l) (hu : l ≤ 1/2) :
    |(∫ y, f (√(1-l) * y) ∂γ) - ∫ y, f y ∂γ| ≤ lipRaw A 0 0 1 (1/2) q * l := by
  have he := sq_sqrt (by linarith : 0 ≤ 1-l)
  have hn := sqrt_nonneg (1-l)
  have h1 : 1/2 ≤ √(1-l) := by nlinarith
  have h2 : √(1-l) ≤ 1 := by nlinarith
  have hd : |√(1-l) - 1| ≤ l := by
    rw [abs_of_nonpos (sub_nonpos.mpr h2)]
    nlinarith
  have hA : 0 ≤ A := by simpa using (abs_nonneg _).trans (hg 0)
  have h := abs_smoothK_sub_le (f := fun _ : ℝ => f) (v := fun _ => (0:ℝ))
    (p := q) (A := A) (B := 0) (V := 0) (d := 1) (a := 0) (a' := 0)
    (fun u y => (hg y).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
      (add_le_add (le_add_of_nonneg_right (norm_nonneg u)) le_rfl) _) hA)) (fun _ => hm)
    le_rfl le_rfl (by simp) (by simp) (by simp) (by norm_num : (0:ℝ) < 1/2) h1 h2
    (by norm_num : (1:ℝ)/2 ≤ 1) le_rfl 0
  have hgap : |(∫ y, f (√(1-l) * y) ∂γ) - ∫ y, f y ∂γ| ≤
      lipRaw A 0 0 1 (1/2) q * |√(1-l) - 1| := by
    simpa [smoothK, lipRaw] using h
  exact hgap.trans (mul_le_mul_of_nonneg_left hd
    (lipRaw_nonneg hA le_rfl le_rfl zero_le_one (by norm_num) _))

def sizeAt (x : Sample U K R k) (j : Fin (width x.i outC)) :=
  1 + ‖focus x j‖ + |center x (focus x j)| + |sigma x|

lemma sizeAt_one (x : Sample U K R k) (j) : 1 ≤ sizeAt x j := by
  unfold sizeAt
  exact ((one_le_one_add_norm _).trans (le_add_of_nonneg_right (abs_nonneg _))).trans
    (le_add_of_nonneg_right (abs_nonneg _))

private lemma growth_frozen {f : Row (k+1) → ℝ} (hA : 0 ≤ A) (hg : ∀ u, |f u| ≤ A*(1+‖u‖)^q)
    (x : Sample U K R k) (j) (y : ℝ) :
    |f (append (focus x j) (center x (focus x j) + sigma x * y))| ≤
      A * sizeAt x j ^ q * (1 + |y|)^q := by
  refine (growth_append hA hg _ _).trans ?_
  rw [mul_assoc, ← mul_pow]
  refine mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ?_ _) hA
  have h := abs_add_le (center x (focus x j)) (sigma x * y)
  rw [abs_mul] at h
  have hs : |sigma x| ≤ sizeAt x j := le_add_of_nonneg_left (by positivity)
  have h₁ := mul_le_mul_of_nonneg_right hs (abs_nonneg y)
  unfold sizeAt at *
  linarith [abs_nonneg (sigma x)]

lemma Basis.bias (hb : Basis x) (hlev : ∀ j, restrictP x j j ≤ 1/2)
    {f : Row (k+1) → ℝ} (hA : 0 ≤ A) (hf : Measurable f) (hg : ∀ u, |f u| ≤ A*(1+‖u‖)^q)
    (hr : Reads U outC f) :
    |forecast x f - emp x outC (kernel (center x) (sigma x) f)| ≤
      (width x.i outC : ℝ)⁻¹ * ∑ j, lipRaw (A * sizeAt x j ^ q) 0 0 1 (1/2) q * restrictP x j j := by
  rw [forecast, empirical_focus _ _ (hr.kernel (center_reads x) _), ← mul_sub, ← sum_sub_distrib,
    abs_mul, abs_of_nonneg (inv_nonneg.mpr (width_pos _ _).le)]
  refine mul_le_mul_of_nonneg_left ((abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _ => ?_))
    (inv_nonneg.mpr (width_pos _ _).le)
  have hl : 0 ≤ restrictP x j j := projU_diag_nonneg hb.opp_det _
  have hm : Measurable (fun y => f (append (focus x j) (center x (focus x j) + sigma x * y))) :=
    hf.comp ((measurable_snoc _).comp (measurable_const.prodMk
      (measurable_const.add (measurable_const.mul measurable_id))))
  simpa only [argument, sd, kernel, mul_assoc] using
    standard_gap hm (growth_frozen hA hg x j) hl (hlev j)

end TensorEngine.DyckTracking.Empirical
