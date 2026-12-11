/- Gaussian pair averages `gauss2` for Lipschitz test functions of a pair (|f y − f y'| ≤ Lf (|Δy₁| + |Δy₂|)):
   square integrability, the variance bound Var ≤ 4 Lf² (a + b), and the Lipschitz dependence on the covariance
   through the Cholesky factor (`gauss2_sq_diff`: (gauss2 f V − gauss2 f S)² ≤ 3 Lf² cholGain S ‖V − S‖²). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Rates.Chol

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Rates

open Limits

/-- Lipschitz test functions of a pair, in the sum metric. -/
def PairLip (f : ℝ × ℝ → ℝ) (Lf : ℝ) : Prop := ∀ y y' : ℝ × ℝ, |f y - f y'| ≤ Lf * (|y.1 - y'.1| + |y.2 - y'.2|)

lemma PairLip.nonneg {f : ℝ × ℝ → ℝ} {Lf : ℝ} (hf : PairLip f Lf) : 0 ≤ Lf := by
  have h := (abs_nonneg _).trans (hf (1, 0) (0, 0))
  norm_num at h
  exact h

lemma PairLip.continuous {f : ℝ × ℝ → ℝ} {Lf : ℝ} (hf : PairLip f Lf) : Continuous f := by
  have hL := hf.nonneg
  refine (LipschitzWith.of_dist_le_mul (K := (2 * Lf).toNNReal) fun y y' => ?_).continuous
  rw [Real.dist_eq, Real.coe_toNNReal _ (by positivity), Prod.dist_eq, Real.dist_eq, Real.dist_eq]
  refine (hf y y').trans ?_
  have h1 := le_max_left |y.1 - y'.1| |y.2 - y'.2|
  have h2 := le_max_right |y.1 - y'.1| |y.2 - y'.2|
  nlinarith

/-- The standard Gaussian on ℝ² (= `Programs.stdG (Fin 2)`). -/
abbrev std2 : Measure (Fin 2 → ℝ) := Measure.pi fun _ : Fin 2 => gaussianReal 0 1

lemma memLp_coord2 (i : Fin 2) : MemLp (fun z : Fin 2 → ℝ => z i) 2 std2 :=
  Programs.memLp_coord (A := Fin 2) i

lemma integral_coord_sq (i : Fin 2) : ∫ z, z i ^ 2 ∂std2 = 1 := by
  have h := integral_map (μ := std2) (φ := fun z : Fin 2 → ℝ => z i) (f := fun t : ℝ => t ^ 2)
    (measurable_pi_apply i).aemeasurable (by fun_prop)
  rw [(measurePreserving_eval (fun _ : Fin 2 => gaussianReal 0 1) i).map_eq, integral_sq_gaussianReal_zero] at h
  rw [← h]
  simp

lemma integrable_coord_sq (i : Fin 2) : Integrable (fun z : Fin 2 → ℝ => z i ^ 2) std2 :=
  (memLp_coord2 i).integrable_sq

lemma integral_abs_coord_le (i : Fin 2) : ∫ z, |z i| ∂std2 ≤ 1 := by
  have hi : Integrable (fun z : Fin 2 → ℝ => (1 + z i ^ 2) / 2) std2 :=
    ((integrable_const 1).add (integrable_coord_sq i)).div_const 2
  calc ∫ z, |z i| ∂std2 ≤ ∫ z, (1 + z i ^ 2) / 2 ∂std2 := by
        refine integral_mono ((memLp_coord2 i).integrable one_le_two).abs hi fun z => ?_
        nlinarith [sq_nonneg (|z i| - 1), sq_abs (z i)]
    _ = 1 := by
        rw [integral_div, integral_add (integrable_const 1) (integrable_coord_sq i), integral_const,
          integral_coord_sq]
        simp only [probReal_univ, smul_eq_mul, one_mul]
        norm_num

/-- The Cholesky coordinates are linear in z: |chol S z|₁ = √a |z₀|, |chol S z|₂ ≤ |α| |z₀| + |β| |z₁|. -/
lemma chol_fst (S : Cov2) (z : Fin 2 → ℝ) : (chol S z).1 = Real.sqrt S.a * z 0 := rfl

lemma chol_snd (S : Cov2) (z : Fin 2 → ℝ) :
    (chol S z).2 = S.c / Real.sqrt S.a * z 0 + Real.sqrt (S.b - S.c ^ 2 / S.a) * z 1 := rfl

lemma continuous_chol (S : Cov2) : Continuous (chol S) := by
  unfold chol
  fun_prop

/-- Pointwise growth of f ∘ chol S. -/
lemma lip_chol_growth {f : ℝ × ℝ → ℝ} {Lf : ℝ} (hf : PairLip f Lf) (S : Cov2) (z : Fin 2 → ℝ) :
    |f (chol S z)| ≤ |f (0, 0)| + Lf * ((Real.sqrt S.a + |S.c / Real.sqrt S.a|) * |z 0|
      + |Real.sqrt (S.b - S.c ^ 2 / S.a)| * |z 1|) := by
  have hL := hf.nonneg
  have hsa := Real.sqrt_nonneg S.a
  have h1 := hf (chol S z) (0, 0)
  rw [chol_fst, chol_snd, sub_zero, sub_zero, abs_mul, abs_of_nonneg hsa] at h1
  have h2 := abs_add_le (S.c / Real.sqrt S.a * z 0) (Real.sqrt (S.b - S.c ^ 2 / S.a) * z 1)
  rw [abs_mul, abs_mul] at h2
  have h3 := abs_sub_abs_le_abs_sub (f (chol S z)) (f (0, 0))
  have h4 : Lf * (Real.sqrt S.a * |z 0| + |S.c / Real.sqrt S.a * z 0 + Real.sqrt (S.b - S.c ^ 2 / S.a) * z 1|)
      ≤ Lf * ((Real.sqrt S.a + |S.c / Real.sqrt S.a|) * |z 0| + |Real.sqrt (S.b - S.c ^ 2 / S.a)| * |z 1|) := by
    refine mul_le_mul_of_nonneg_left ?_ hL
    linarith
  linarith

/-- f ∘ chol S is square integrable for Lipschitz f. -/
lemma memLp_lip_chol {f : ℝ × ℝ → ℝ} {Lf : ℝ} (hf : PairLip f Lf) (S : Cov2) :
    MemLp (fun z => f (chol S z)) 2 std2 := by
  set A := Real.sqrt S.a + |S.c / Real.sqrt S.a|
  set Bc := |Real.sqrt (S.b - S.c ^ 2 / S.a)|
  have h0 : MemLp (fun z : Fin 2 → ℝ => A * ‖z 0‖) 2 std2 := (memLp_coord2 0).norm.const_mul A
  have h1 : MemLp (fun z : Fin 2 → ℝ => Bc * ‖z 1‖) 2 std2 := (memLp_coord2 1).norm.const_mul Bc
  have h01 : MemLp (fun z : Fin 2 → ℝ => Lf * (A * ‖z 0‖ + Bc * ‖z 1‖)) 2 std2 := (h0.add h1).const_mul Lf
  have hg : MemLp (fun z : Fin 2 → ℝ => |f (0, 0)| + Lf * (A * ‖z 0‖ + Bc * ‖z 1‖)) 2 std2 :=
    (memLp_const |f (0, 0)|).add h01
  have hmeas : AEStronglyMeasurable (fun z => f (chol S z)) std2 :=
    (hf.continuous.comp (continuous_chol S)).aestronglyMeasurable
  refine MemLp.of_le hg hmeas (ae_of_all _ fun z => ?_)
  have h := lip_chol_growth hf S z
  rw [Real.norm_eq_abs, Real.norm_eq_abs, Real.norm_eq_abs, Real.norm_eq_abs]
  exact h.trans (le_abs_self _)

/-- **Variance bound.** Var f(chol V Z) ≤ 4 Lf² (V.a + V.b) when V.a, V.b ≥ 0 and V.c² ≤ V.a V.b. -/
lemma var_lip_chol {f : ℝ × ℝ → ℝ} {Lf : ℝ} (hf : PairLip f Lf) (V : Cov2) (hVa : 0 ≤ V.a)
    (hVb : 0 ≤ V.b) (hVc : V.c ^ 2 ≤ V.a * V.b) :
    Var[fun z => f (chol V z); std2] ≤ 4 * Lf ^ 2 * (V.a + V.b) := by
  have hm : Continuous (fun z => f (chol V z)) := hf.continuous.comp (continuous_chol V)
  set α := V.c / Real.sqrt V.a
  set β := Real.sqrt (V.b - V.c ^ 2 / V.a)
  have hα2 : α ^ 2 ≤ V.b := by
    simp only [α, div_pow, Real.sq_sqrt hVa]
    rcases hVa.lt_or_eq with h | h
    · rw [div_le_iff₀ h]; linarith
    · rw [← h, div_zero]; exact hVb
  have hβ2 : β ^ 2 = V.b - α ^ 2 := by
    simp only [β, α]
    rw [Real.sq_sqrt, div_pow, Real.sq_sqrt hVa]
    have := hα2
    simp only [α, div_pow, Real.sq_sqrt hVa] at this
    linarith
  rw [← variance_sub_const hm.measurable.aestronglyMeasurable (f (0, 0))]
  refine (variance_le_expectation_sq (hm.measurable.sub_const _).aestronglyMeasurable).trans ?_
  have hi : Integrable (fun z => (f (chol V z) - f (0, 0)) ^ 2) std2 :=
    ((memLp_lip_chol hf V).sub (memLp_const _)).integrable_sq
  have hb : Integrable (fun z : Fin 2 → ℝ => Lf ^ 2 * ((2 * V.a + 4 * α ^ 2) * z 0 ^ 2 + 4 * β ^ 2 * z 1 ^ 2))
      std2 :=
    (((integrable_coord_sq 0).const_mul _).add ((integrable_coord_sq 1).const_mul _)).const_mul _
  calc ∫ z, ((fun z => f (chol V z) - f (0, 0)) ^ 2) z ∂std2
      = ∫ z, (f (chol V z) - f (0, 0)) ^ 2 ∂std2 := rfl
    _ ≤ ∫ z, Lf ^ 2 * ((2 * V.a + 4 * α ^ 2) * z 0 ^ 2 + 4 * β ^ 2 * z 1 ^ 2) ∂std2 := by
        refine integral_mono hi hb fun z => ?_
        have h1 := hf (chol V z) (0, 0)
        simp only [chol_fst, chol_snd, sub_zero] at h1
        have hL := hf.nonneg
        set p := |Real.sqrt V.a * z 0|
        set r := |α * z 0 + β * z 1|
        have hp : p ^ 2 = V.a * z 0 ^ 2 := by
          simp only [p]; rw [sq_abs, mul_pow, Real.sq_sqrt hVa]
        have hr : r ^ 2 ≤ 2 * α ^ 2 * z 0 ^ 2 + 2 * β ^ 2 * z 1 ^ 2 := by
          simp only [r]; rw [sq_abs]; nlinarith [sq_nonneg (α * z 0 - β * z 1)]
        have h2 : (f (chol V z) - f (0, 0)) ^ 2 ≤ (Lf * (p + r)) ^ 2 := by
          rw [← sq_abs]
          exact pow_le_pow_left₀ (abs_nonneg _) h1 2
        have h3 : (p + r) ^ 2 ≤ 2 * p ^ 2 + 2 * r ^ 2 := by nlinarith [sq_nonneg (p - r)]
        calc (f (chol V z) - f (0, 0)) ^ 2 ≤ Lf ^ 2 * (p + r) ^ 2 := by rw [← mul_pow]; exact h2
          _ ≤ Lf ^ 2 * (2 * p ^ 2 + 2 * r ^ 2) := mul_le_mul_of_nonneg_left h3 (sq_nonneg _)
          _ ≤ Lf ^ 2 * ((2 * V.a + 4 * α ^ 2) * z 0 ^ 2 + 4 * β ^ 2 * z 1 ^ 2) := by
              refine mul_le_mul_of_nonneg_left ?_ (sq_nonneg _)
              rw [hp]
              nlinarith
    _ = Lf ^ 2 * ((2 * V.a + 4 * α ^ 2) + 4 * β ^ 2) := by
        rw [integral_const_mul, integral_add ((integrable_coord_sq 0).const_mul _)
          ((integrable_coord_sq 1).const_mul _), integral_const_mul, integral_const_mul, integral_coord_sq,
          integral_coord_sq]
        ring
    _ ≤ 4 * Lf ^ 2 * (V.a + V.b) := by
        rw [hβ2]
        nlinarith [sq_nonneg Lf]

/-- **Lipschitz dependence on the Cholesky factor.** -/
lemma gauss2_diff {f : ℝ × ℝ → ℝ} {Lf : ℝ} (hf : PairLip f Lf) (V S : Cov2) :
    |gauss2 f V - gauss2 f S| ≤ Lf * (|Real.sqrt V.a - Real.sqrt S.a|
      + |V.c / Real.sqrt V.a - S.c / Real.sqrt S.a|
      + |Real.sqrt (V.b - V.c ^ 2 / V.a) - Real.sqrt (S.b - S.c ^ 2 / S.a)|) := by
  have hL := hf.nonneg
  set d1 := |Real.sqrt V.a - Real.sqrt S.a|
  set dα := |V.c / Real.sqrt V.a - S.c / Real.sqrt S.a|
  set dβ := |Real.sqrt (V.b - V.c ^ 2 / V.a) - Real.sqrt (S.b - S.c ^ 2 / S.a)|
  have hiV := (memLp_lip_chol hf V).integrable one_le_two
  have hiS := (memLp_lip_chol hf S).integrable one_le_two
  have hb : Integrable (fun z : Fin 2 → ℝ => Lf * ((d1 + dα) * |z 0| + dβ * |z 1|)) std2 :=
    ((((memLp_coord2 0).integrable one_le_two).abs.const_mul _).add
      (((memLp_coord2 1).integrable one_le_two).abs.const_mul _)).const_mul _
  rw [gauss2, gauss2, ← integral_sub hiV hiS]
  refine (abs_integral_le_integral_abs).trans ?_
  calc ∫ z, |f (chol V z) - f (chol S z)| ∂std2
      ≤ ∫ z, Lf * ((d1 + dα) * |z 0| + dβ * |z 1|) ∂std2 := by
        refine integral_mono (hiV.sub hiS).abs hb fun z => ?_
        refine (hf _ _).trans (mul_le_mul_of_nonneg_left ?_ hL)
        simp only [chol_fst, chol_snd]
        have e1 : Real.sqrt V.a * z 0 - Real.sqrt S.a * z 0 = (Real.sqrt V.a - Real.sqrt S.a) * z 0 := by ring
        have e2 : V.c / Real.sqrt V.a * z 0 + Real.sqrt (V.b - V.c ^ 2 / V.a) * z 1
            - (S.c / Real.sqrt S.a * z 0 + Real.sqrt (S.b - S.c ^ 2 / S.a) * z 1)
            = (V.c / Real.sqrt V.a - S.c / Real.sqrt S.a) * z 0
              + (Real.sqrt (V.b - V.c ^ 2 / V.a) - Real.sqrt (S.b - S.c ^ 2 / S.a)) * z 1 := by ring
        rw [e1, e2, abs_mul]
        have := abs_add_le ((V.c / Real.sqrt V.a - S.c / Real.sqrt S.a) * z 0)
          ((Real.sqrt (V.b - V.c ^ 2 / V.a) - Real.sqrt (S.b - S.c ^ 2 / S.a)) * z 1)
        rw [abs_mul, abs_mul] at this
        linarith
    _ = Lf * ((d1 + dα) * ∫ z, |z 0| ∂std2 + dβ * ∫ z, |z 1| ∂std2) := by
        rw [integral_const_mul, integral_add (((memLp_coord2 0).integrable one_le_two).abs.const_mul _)
          (((memLp_coord2 1).integrable one_le_two).abs.const_mul _), integral_const_mul, integral_const_mul]
    _ ≤ Lf * (d1 + dα + dβ) := by
        refine mul_le_mul_of_nonneg_left ?_ hL
        have h0 := integral_abs_coord_le 0
        have h1 := integral_abs_coord_le 1
        have hd1 : 0 ≤ d1 + dα := by positivity
        have hdβ : 0 ≤ dβ := abs_nonneg _
        nlinarith

/-- **Squared form**, for a non-degenerate limit S and any empirical covariance V. -/
theorem gauss2_sq_diff {f : ℝ × ℝ → ℝ} {Lf : ℝ} (hf : PairLip f Lf) (S V : Cov2) (hSa : 0 < S.a)
    (hSd : 0 < S.b - S.c ^ 2 / S.a) (hVa : 0 ≤ V.a) (hVb : 0 ≤ V.b) (hVc : V.c ^ 2 ≤ V.a * V.b) :
    (gauss2 f V - gauss2 f S) ^ 2
      ≤ 3 * Lf ^ 2 * cholGain S * ((V.a - S.a) ^ 2 + (V.c - S.c) ^ 2 + (V.b - S.b) ^ 2) := by
  have h := gauss2_diff hf V S
  have hP := chol_perturb S V hSa hSd hVa hVb hVc
  set d1 := |Real.sqrt V.a - Real.sqrt S.a|
  set dα := |V.c / Real.sqrt V.a - S.c / Real.sqrt S.a|
  set dβ := |Real.sqrt (V.b - V.c ^ 2 / V.a) - Real.sqrt (S.b - S.c ^ 2 / S.a)|
  have hsq : (Real.sqrt V.a - Real.sqrt S.a) ^ 2 + (V.c / Real.sqrt V.a - S.c / Real.sqrt S.a) ^ 2
      + (Real.sqrt (V.b - V.c ^ 2 / V.a) - Real.sqrt (S.b - S.c ^ 2 / S.a)) ^ 2 = d1 ^ 2 + dα ^ 2 + dβ ^ 2 := by
    simp only [d1, dα, dβ, sq_abs]
  rw [hsq] at hP
  have hL := hf.nonneg
  have h2 : (gauss2 f V - gauss2 f S) ^ 2 ≤ (Lf * (d1 + dα + dβ)) ^ 2 := by
    rw [← sq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) h 2
  have h3 : (d1 + dα + dβ) ^ 2 ≤ 3 * (d1 ^ 2 + dα ^ 2 + dβ ^ 2) := by
    nlinarith [sq_nonneg (d1 - dα), sq_nonneg (d1 - dβ), sq_nonneg (dα - dβ)]
  calc (gauss2 f V - gauss2 f S) ^ 2 ≤ Lf ^ 2 * (d1 + dα + dβ) ^ 2 := by rw [← mul_pow]; exact h2
    _ ≤ Lf ^ 2 * (3 * (d1 ^ 2 + dα ^ 2 + dβ ^ 2)) := mul_le_mul_of_nonneg_left h3 (sq_nonneg _)
    _ ≤ Lf ^ 2 * (3 * (cholGain S * ((V.a - S.a) ^ 2 + (V.c - S.c) ^ 2 + (V.b - S.b) ^ 2))) := by
        gcongr
    _ = 3 * Lf ^ 2 * cholGain S * ((V.a - S.a) ^ 2 + (V.c - S.c) ^ 2 + (V.b - S.b) ^ 2) := by ring

end TensorEngine.Rates
