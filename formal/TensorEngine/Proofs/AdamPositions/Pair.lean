/- Stein's identity for linear functionals of standard Gaussians (the positions model of `claims/adam_positions.py`).

   Z_1, ..., Z_R independent N(0, 1) (R = the dimension of the Gaussian noise that generates the K positions'
   inputs at one input coordinate). For a, b ∈ ℝ^R write ⟨a, Z⟩ = Σ_l a_l Z_l (`lin`). With G = ⟨a, Z⟩ the summed
   gradient entry (a = Aᵀ g: the K positions' backward signals g_k through the mixing A of the inputs
   x_k = ⟨A_k, Z⟩) and X = ⟨b, Z⟩ the test input: E[X s(G)] = (⟨a, b⟩ / |a|²) E[G s(G)] for every bounded measurable s. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Basic.Real.Sign
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import TensorEngine.Proofs.AdamPositions.Defs
import TensorEngine.Proofs.UpdatesBasic

open MeasureTheory ProbabilityTheory

set_option linter.unusedSectionVars false

namespace TensorEngine
namespace AdamPositions

section Lin

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

variable {R : ℕ} {Z : Fin R → Ω → ℝ}

lemma StdNoise.memLp (hZ : StdNoise Z) (l : Fin R) : MemLp (Z l) 2 :=
  Updates.memLp_two_of_gaussian (hZ.law l)

lemma StdNoise.gaussianVec (hZ : StdNoise Z) : HasGaussianLaw (fun ω l => Z l ω) volume :=
  iIndepFun.hasGaussianLaw (fun l => (hZ.law l).hasGaussianLaw) hZ.indep

lemma StdNoise.memLp_lin (hZ : StdNoise Z) (a : Fin R → ℝ) : MemLp (lin a Z) 2 :=
  memLp_finsetSum _ fun l _ => (hZ.memLp l).const_mul (a l)

lemma lin_add (a b : Fin R → ℝ) (Z : Fin R → Ω → ℝ) (ω : Ω) :
    lin (a + b) Z ω = lin a Z ω + lin b Z ω := by
  simp [lin, add_mul, Finset.sum_add_distrib]

lemma lin_smul (c : ℝ) (a : Fin R → ℝ) (Z : Fin R → Ω → ℝ) (ω : Ω) :
    lin (c • a) Z ω = c * lin a Z ω := by
  simp [lin, Finset.mul_sum, mul_assoc]

lemma StdNoise.gaussianLin (hZ : StdNoise Z) (a : Fin R → ℝ) : HasGaussianLaw (lin a Z) volume := by
  have h := hZ.gaussianVec.map_fun (∑ l, a l • (ContinuousLinearMap.proj l : (Fin R → ℝ) →L[ℝ] ℝ))
  convert h using 1
  ext ω
  simp [lin]

lemma StdNoise.integral_lin (hZ : StdNoise Z) (a : Fin R → ℝ) : ∫ ω, lin a Z ω = 0 := by
  unfold lin
  rw [integral_finsetSum _ fun l _ => ((hZ.memLp l).integrable one_le_two).const_mul _]
  refine Finset.sum_eq_zero fun l _ => ?_
  rw [integral_const_mul, Updates.integral_of_gaussian (hZ.law l), mul_zero]

lemma StdNoise.cov_coord (hZ : StdNoise Z) (l m : Fin R) :
    cov[Z l, Z m] = if l = m then 1 else 0 := by
  split_ifs with h
  · subst h
    rw [covariance_self (hZ.law l).aemeasurable, Updates.variance_of_gaussian (hZ.law l)]
    simp
  · exact (hZ.indep.indepFun h).covariance_eq_zero (hZ.memLp l) (hZ.memLp m)

lemma StdNoise.cov_lin (hZ : StdNoise Z) (a b : Fin R → ℝ) :
    cov[lin a Z, lin b Z] = ∑ l, a l * b l := by
  have h := covariance_fun_sum_fun_sum (μ := (volume : Measure Ω)) (X := fun l ω => a l * Z l ω)
    (Y := fun m ω => b m * Z m ω) (fun l => (hZ.memLp l).const_mul (a l))
    (fun m => (hZ.memLp m).const_mul (b m))
  have e : ∀ l m, cov[fun ω => a l * Z l ω, fun ω => b m * Z m ω] = a l * b m * (if l = m then 1 else 0) := by
    intro l m
    rw [covariance_const_mul_left, covariance_const_mul_right, hZ.cov_coord]
    ring
  simp only [e] at h
  show cov[fun ω => ∑ l, a l * Z l ω, fun ω => ∑ m, b m * Z m ω] = _
  rw [h]
  simp

lemma StdNoise.var_lin (hZ : StdNoise Z) (a : Fin R → ℝ) :
    Var[lin a Z] = ∑ l, a l * a l := by
  rw [← covariance_self (hZ.memLp_lin a).aemeasurable]
  exact hZ.cov_lin a a


/-- A bounded measurable function of an L² variable times that variable is integrable. -/
lemma integrable_mul_bdd {X : Ω → ℝ} (hX : MemLp X 2) (s : ℝ → ℝ) (hs : Measurable s) (hb : ∀ x, |s x| ≤ 1)
    (Y : Ω → ℝ) (hY : AEMeasurable Y) :
    Integrable fun ω => X ω * s (Y ω) := by
  refine (hX.integrable one_le_two).mono
    (hX.aestronglyMeasurable.mul (hs.comp_aemeasurable hY).aestronglyMeasurable) (ae_of_all _ fun ω => ?_)
  rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_mul]
  exact mul_le_of_le_one_right (abs_nonneg _) (hb _)

/-- Stein's identity: E[⟨b, Z⟩ s(⟨a, Z⟩)] = (⟨a, b⟩ / |a|²) E[⟨a, Z⟩ s(⟨a, Z⟩)] for every bounded measurable s
    (a ≠ 0). Proof: ⟨b, Z⟩ = c ⟨a, Z⟩ + ⟨b − c a, Z⟩ with c = ⟨a, b⟩ / |a|²; the second term is jointly Gaussian with
    ⟨a, Z⟩ and uncorrelated with it, hence independent, and has mean zero. -/
theorem stein_lin (hZ : StdNoise Z) (a b : Fin R → ℝ) (hw : ∑ l, a l * a l ≠ 0)
    (s : ℝ → ℝ) (hs : Measurable s) (hb : ∀ x, |s x| ≤ 1) :
    ∫ ω, lin b Z ω * s (lin a Z ω)
      = ((∑ l, a l * b l) / ∑ l, a l * a l) * ∫ ω, lin a Z ω * s (lin a Z ω) := by
  set w : ℝ := ∑ l, a l * a l with hwdef
  set c : ℝ := (∑ l, a l * b l) / w with hc
  set b' : Fin R → ℝ := b - c • a with hb'
  have hA2 := hZ.memLp_lin a
  have hB'2 := hZ.memLp_lin b'
  have hsplit : ∀ ω, lin b Z ω = c * lin a Z ω + lin b' Z ω := fun ω => by
    have : b = c • a + b' := by simp [hb']
    conv_lhs => rw [this]
    rw [lin_add, lin_smul]
  -- ⟨a, Z⟩ and ⟨b', Z⟩ are jointly Gaussian and uncorrelated
  have hcov : cov[lin a Z, lin b' Z] = 0 := by
    rw [hZ.cov_lin]
    have : ∑ l, a l * b' l = (∑ l, a l * b l) - c * w := by
      simp only [hb', Pi.sub_apply, Pi.smul_apply, smul_eq_mul, hwdef, Finset.mul_sum, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun l _ => by ring
    rw [this, hc]
    field_simp
    ring
  have hpair : HasGaussianLaw (fun ω => (lin a Z ω, lin b' Z ω)) volume := by
    have h := hZ.gaussianVec.map_fun
      ((∑ l, a l • (ContinuousLinearMap.proj l : (Fin R → ℝ) →L[ℝ] ℝ)).prod
        (∑ l, b' l • (ContinuousLinearMap.proj l : (Fin R → ℝ) →L[ℝ] ℝ)))
    convert h using 1
    ext ω <;> simp [lin]
  have hind : IndepFun (lin b' Z) (lin a Z) := (hpair.indepFun_of_covariance_eq_zero hcov).symm
  have hB'0 : ∫ ω, lin b' Z ω = 0 := hZ.integral_lin b'
  have hWs : ∫ ω, lin b' Z ω * s (lin a Z ω) = 0 := by
    show ∫ ω, id (lin b' Z ω) * s (lin a Z ω) = 0
    rw [hind.integral_fun_comp_mul_comp (f := id) (g := s) hB'2.aemeasurable hA2.aemeasurable
      aestronglyMeasurable_id hs.aestronglyMeasurable]
    simp [hB'0]
  have i1 := integrable_mul_bdd hA2 s hs hb (lin a Z) hA2.aemeasurable
  have i2 := integrable_mul_bdd hB'2 s hs hb (lin a Z) hA2.aemeasurable
  have : ∀ ω, lin b Z ω * s (lin a Z ω)
      = c * (lin a Z ω * s (lin a Z ω)) + lin b' Z ω * s (lin a Z ω) := fun ω => by
    rw [hsplit ω]; ring
  simp_rw [this]
  rw [integral_add (i1.const_mul c) i2, integral_const_mul, hWs, add_zero]


/-- ⟨a, Z⟩ ~ N(0, |a|²). -/
lemma StdNoise.hasLaw_lin (hZ : StdNoise Z) (a : Fin R → ℝ) (hw : 0 ≤ ∑ l, a l * a l) :
    HasLaw (lin a Z) (gaussianReal 0 ⟨∑ l, a l * a l, hw⟩) := by
  refine ⟨(hZ.memLp_lin a).aemeasurable, ?_⟩
  have h := (hZ.gaussianLin a).map_eq_gaussianReal
  have h0 : (volume : Measure Ω)[lin a Z] = 0 := hZ.integral_lin a
  have h1 : Var[lin a Z] = ∑ l, a l * a l := hZ.var_lin a
  rw [h0, h1] at h
  rw [h]
  congr 1
  ext
  exact (Real.coe_toNNReal _ hw)

/-- E[⟨a, Z⟩ sign ⟨a, Z⟩] = E|⟨a, Z⟩| = sqrt(2/π) |a|. -/
lemma StdNoise.integral_abs_lin (hZ : StdNoise Z) (a : Fin R → ℝ) (hw : ∑ l, a l * a l ≠ 0) :
    ∫ ω, |lin a Z ω| = Real.sqrt (2 / Real.pi) * Real.sqrt (∑ l, a l * a l) := by
  have hw0 : 0 ≤ ∑ l, a l * a l := Finset.sum_nonneg fun l _ => mul_self_nonneg _
  have hlaw := hZ.hasLaw_lin a hw0
  have hne : (⟨∑ l, a l * a l, hw0⟩ : NNReal) ≠ 0 := fun h => hw (congrArg (fun x : NNReal => (x : ℝ)) h)
  rw [show (∫ ω, |lin a Z ω|) = volume[(fun x : ℝ => |x|) ∘ lin a Z] from rfl,
    hlaw.integral_comp continuous_abs.aestronglyMeasurable, Updates.integral_abs_gaussianReal hne]
  rfl

/-- Stein's identity for the sign: E[⟨b, Z⟩ sign ⟨a, Z⟩] = sqrt(2/π) ⟨a, b⟩ / |a|. -/
theorem stein_sign (hZ : StdNoise Z) (a b : Fin R → ℝ) (hw : ∑ l, a l * a l ≠ 0) :
    ∫ ω, lin b Z ω * Real.sign (lin a Z ω)
      = Real.sqrt (2 / Real.pi) * (∑ l, a l * b l) / Real.sqrt (∑ l, a l * a l) := by
  rw [stein_lin hZ a b hw Real.sign Updates.measurable_real_sign Updates.abs_real_sign_le_one]
  simp_rw [Updates.mul_real_sign]
  rw [hZ.integral_abs_lin a hw]
  have hw0 : 0 < ∑ l, a l * a l := lt_of_le_of_ne (Finset.sum_nonneg fun l _ => mul_self_nonneg _) (Ne.symm hw)
  have hsq : Real.sqrt (∑ l, a l * a l) * Real.sqrt (∑ l, a l * a l) = ∑ l, a l * a l := Real.mul_self_sqrt hw0.le
  have hpos : 0 < Real.sqrt (∑ l, a l * a l) := Real.sqrt_pos.2 hw0
  set t := Real.sqrt (∑ l, a l * a l)
  rw [← hsq]
  field_simp

end Lin

end AdamPositions
end TensorEngine
