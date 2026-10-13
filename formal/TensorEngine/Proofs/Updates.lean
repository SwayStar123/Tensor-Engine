/- Proofs of the generated claim statements of area Updates (`TensorEngine/Generated/Updates.lean`, generated
   from `tensor_engine/claims/updates.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds`
   when the claim has an exponent reading) per claim; `TensorEngine/Axioms/Updates.lean` checks they use no
   `sorry`. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Basic.Real.Sign
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Integral.Gamma
import Mathlib.Probability.Distributions.Gaussian.HasGaussianLaw.Independence
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.Updates
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.AttnCalc2.AdamTwoSided

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

/-! ### Aligned update (deterministic) -/

theorem aligned_update_action_scaling_holds : aligned_update_action_scaling := by
  intro N f α ξ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

theorem aligned_update_action_identity_holds : aligned_update_action_identity := by
  intro m n k a x i
  rw [linear_apply, Finset.mul_sum, Finset.mul_sum, Finset.sum_mul]
  exact Finset.sum_congr rfl fun j _ => by ring

/-! ### Independent update (CLT) -/

theorem independent_update_action_scaling_holds : independent_update_action_scaling := by
  intro N f α ξ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

theorem independent_update_action_identity_holds : independent_update_action_identity := by
  intro Ω _ _ m n k s D X i hD hX hind hDX hmean hvar
  -- E[D_a D_b] = s² δ_ab
  have hcross : ∀ a b, ∫ ω, D i a ω * D i b ω = if a = b then s ^ 2 else 0 := by
    intro a b
    split_ifs with h
    · subst h
      simpa [sq] using hvar a
    · rw [(hind.indepFun h).integral_fun_mul_eq_mul_integral (hD a).aestronglyMeasurable
        (hD b).aestronglyMeasurable, hmean a, zero_mul]
  have hDm : AEMeasurable (fun ω j => D i j ω) := AEMeasurable.of_eval fun j => (hD j).aemeasurable
  have hXm : AEMeasurable (fun ω j => X j ω) := AEMeasurable.of_eval fun j => (hX j).aemeasurable
  -- E[(D_a D_b)(X_a X_b)] = E[D_a D_b] E[X_a X_b], by independence of the row and the input
  have hprod : ∀ a b, ∫ ω, (D i a ω * D i b ω) * (X a ω * X b ω)
      = (∫ ω, D i a ω * D i b ω) * ∫ ω, X a ω * X b ω := by
    intro a b
    exact hDX.integral_fun_comp_mul_comp (f := fun d : Fin n → ℝ => d a * d b)
      (g := fun x : Fin n → ℝ => x a * x b) hDm hXm (by fun_prop) (by fun_prop)
  have hint : ∀ a b, Integrable (fun ω => (D i a ω * D i b ω) * (X a ω * X b ω)) := by
    intro a b
    have h := hDX.comp (φ := fun d : Fin n → ℝ => d a * d b) (ψ := fun x : Fin n → ℝ => x a * x b)
      (by fun_prop) (by fun_prop)
    exact h.integrable_mul ((hD a).integrable_mul (hD b)) ((hX a).integrable_mul (hX b))
  simp only [linear_apply]
  calc ∫ ω, ((∑ j, D i j ω * X j ω) * k) ^ 2
      = ∫ ω, k ^ 2 * ∑ a, ∑ b, (D i a ω * D i b ω) * (X a ω * X b ω) := by
        congr 1; ext ω
        rw [mul_pow, sq (∑ j, D i j ω * X j ω), Finset.sum_mul_sum, mul_comm]
        congr 1
        exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring
    _ = k ^ 2 * ∑ a, ∑ b, (∫ ω, D i a ω * D i b ω) * ∫ ω, X a ω * X b ω := by
        rw [integral_const_mul, integral_finsetSum _ fun a _ => integrable_finsetSum _ fun b _ => hint a b]
        congr 1
        refine Finset.sum_congr rfl fun a _ => ?_
        rw [integral_finsetSum _ fun b _ => hint a b]
        exact Finset.sum_congr rfl fun b _ => hprod a b
    _ = k ^ 2 * (s ^ 2 * ∑ j, ∫ ω, (X j ω) ^ 2) := by
        simp only [hcross, ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true,
          Finset.mul_sum, sq]

/-! ### Sign (Adam) update: Stein-type identity and the diluted sum -/

-- helper lemmas of this area (own namespace, so they cannot clash with other areas' helpers)
namespace Updates

lemma measurable_real_sign : Measurable Real.sign := by
  unfold Real.sign
  exact Measurable.ite measurableSet_Iio measurable_const
    (Measurable.ite measurableSet_Ioi measurable_const measurable_const)

lemma mul_real_sign (r : ℝ) : r * Real.sign r = |r| := by
  rcases lt_trichotomy r 0 with h | h | h
  · rw [Real.sign_of_neg h, abs_of_neg h]; ring
  · simp [h]
  · rw [Real.sign_of_pos h, abs_of_pos h]; ring

lemma real_sign_sq_of_ne_zero {r : ℝ} (h : r ≠ 0) : Real.sign r ^ 2 = 1 := by
  rcases Real.sign_apply_eq_of_ne_zero r h with h' | h' <;> simp [h']

lemma abs_real_sign_le_one (r : ℝ) : |Real.sign r| ≤ 1 := by
  rcases Real.sign_apply_eq r with h | h | h <;> simp [h]

/-- ∫_0^∞ t exp(-t²/(2w)) dt = w. -/
lemma integral_Ioi_mul_exp_neg_sq_div {w : ℝ} (hw : 0 < w) :
    ∫ t in Set.Ioi (0 : ℝ), t * Real.exp (-t ^ 2 / (2 * w)) = w := by
  have h := integral_rpow_mul_exp_neg_mul_rpow (p := 2) (q := 1) (b := 1 / (2 * w)) two_pos
    (by norm_num) (by positivity)
  rw [show ((1 : ℝ) + 1) / 2 = 1 by norm_num, Real.Gamma_one,
    show (-((1 : ℝ) + 1)) / 2 = -1 by norm_num, Real.rpow_neg_one] at h
  convert h using 1
  · refine setIntegral_congr_fun measurableSet_Ioi fun t _ => ?_
    simp only [Real.rpow_one, Real.rpow_two]
    congr 2
    ring
  · field_simp

/-- E|S| = sqrt(2/pi) sqrt(w) for S ~ N(0, w), w > 0. -/
lemma integral_abs_gaussianReal {w : NNReal} (hw : w ≠ 0) :
    ∫ x, |x| ∂(gaussianReal 0 w) = Real.sqrt (2 / Real.pi) * Real.sqrt w := by
  have hw' : (0 : ℝ) < w := lt_of_le_of_ne w.2 (by exact_mod_cast hw.symm)
  rw [integral_gaussianReal_eq_integral_smul hw]
  simp only [gaussianPDFReal, sub_zero, smul_eq_mul]
  set C := (Real.sqrt (2 * Real.pi * w))⁻¹ with hC
  have hf : (fun x : ℝ => C * Real.exp (-x ^ 2 / (2 * w)) * |x|)
      = fun x => (fun t : ℝ => C * (t * Real.exp (-t ^ 2 / (2 * w)))) |x| := by
    ext x
    simp only [sq_abs]
    ring
  rw [hf, integral_comp_abs (f := fun t : ℝ => C * (t * Real.exp (-t ^ 2 / (2 * w)))),
    integral_const_mul, integral_Ioi_mul_exp_neg_sq_div hw']
  have hpos : 0 ≤ 2 * (C * w) := by positivity
  have hsq : (2 * (C * w)) ^ 2 = 2 / Real.pi * w := by
    rw [mul_pow, mul_pow, hC, inv_pow, Real.sq_sqrt (by positivity)]
    field_simp
  rw [← Real.sqrt_mul (by positivity), ← hsq, Real.sqrt_sq hpos]

section Gaussian

variable {Ω : Type*} [MeasureSpace Ω]

/-- The pre-activation of the sign, S = c X + R, is N(0, c² + v). -/
lemma hasLaw_sign_argument (c : ℝ) (v : NNReal) (X R : Ω → ℝ) (hXR : IndepFun X R)
    (hX : HasLaw X (gaussianReal 0 1)) (hR : HasLaw R (gaussianReal 0 v)) :
    HasLaw (fun ω => c * X ω + R ω) (gaussianReal 0 (⟨c ^ 2, sq_nonneg c⟩ + v)) := by
  have hcX := gaussianReal_const_mul hX c
  have hind : IndepFun (fun ω => c * X ω) R := by
    have := hXR.comp (φ := fun x => c * x) (ψ := id) (by fun_prop) measurable_id
    exact this
  have hmap := gaussianReal_add_gaussianReal_of_indepFun hind hcX hR
  refine ⟨hcX.aemeasurable.add hR.aemeasurable, ?_⟩
  rw [show (fun ω => c * X ω + R ω) = (fun ω => c * X ω) + R from rfl, hmap]
  congr 1
  · simp
  · ext; simp only [NNReal.coe_add, mul_one]; rfl

lemma memLp_two_of_gaussian {X : Ω → ℝ} {m : ℝ} {v : NNReal} (hX : HasLaw X (gaussianReal m v)) :
    MemLp X 2 :=
  hX.memLp (memLp_id_gaussianReal' 2 (by norm_num))

lemma integral_of_gaussian {X : Ω → ℝ} {m : ℝ} {v : NNReal} (hX : HasLaw X (gaussianReal m v)) :
    ∫ ω, X ω = m := by
  rw [show (∫ ω, X ω) = volume[X] from rfl, hX.integral_eq, integral_id_gaussianReal]

lemma variance_of_gaussian {X : Ω → ℝ} {m : ℝ} {v : NNReal} (hX : HasLaw X (gaussianReal m v)) :
    Var[X] = v := by
  rw [hX.variance_eq, variance_id_gaussianReal]

/-- E[X²] = 1 for X ~ N(0, 1). -/
lemma integral_sq_of_std_gaussian {X : Ω → ℝ} (hX : HasLaw X (gaussianReal 0 1)) : ∫ ω, X ω ^ 2 = 1 := by
  have h := variance_id_gaussianReal (μ := 0) (v := 1)
  rw [variance_eq_integral aemeasurable_id] at h
  simp only [id, integral_id_gaussianReal, sub_zero, NNReal.coe_one] at h
  rw [show (∫ ω, X ω ^ 2) = volume[(fun x : ℝ => x ^ 2) ∘ X] from rfl,
    hX.integral_comp (by fun_prop), h]

end Gaussian

end Updates

open Updates

/-- Stein-type identity: for X ~ N(0,1) and R ~ N(0,v) independent, v > 0,
    E[X sign(c X + R)] = sqrt(2/pi) c / sqrt(c^2 + v). Proof: S = c X + R and W = v X - c R are jointly
    Gaussian and uncorrelated, hence independent; X = (c S + W) / (c² + v), so
    E[X sign S] = (c E|S| + E[W] E[sign S]) / (c² + v) = c sqrt(2/pi) / sqrt(c² + v). -/
theorem sign_stein_identity {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (c : ℝ) (v : NNReal) (X R : Ω → ℝ) (hv : v ≠ 0) (hXR : IndepFun X R)
    (hX : HasLaw X (gaussianReal 0 1)) (hR : HasLaw R (gaussianReal 0 v)) :
    ∫ ω, X ω * Real.sign (c * X ω + R ω) = Real.sqrt (2 / Real.pi) * c / Real.sqrt (c ^ 2 + v) := by
  have hv' : (0 : ℝ) < v := lt_of_le_of_ne v.2 (by exact_mod_cast hv.symm)
  have hw : (0 : ℝ) < c ^ 2 + v := by positivity
  set S : Ω → ℝ := fun ω => c * X ω + R ω with hS
  set W : Ω → ℝ := fun ω => (v : ℝ) * X ω - c * R ω with hW
  have hX2 := memLp_two_of_gaussian hX
  have hR2 := memLp_two_of_gaussian hR
  have hS2 : MemLp S 2 := (hX2.const_mul c).add hR2
  have hW2 : MemLp W 2 := (hX2.const_mul _).sub (hR2.const_mul c)
  -- (S, W) is Gaussian (a linear image of the Gaussian pair (X, R))
  have hG : HasGaussianLaw (fun ω => (X ω, R ω)) volume :=
    IndepFun.hasGaussianLaw hX.hasGaussianLaw hR.hasGaussianLaw hXR
  let L : ℝ × ℝ →L[ℝ] ℝ × ℝ :=
    (c • ContinuousLinearMap.fst ℝ ℝ ℝ + ContinuousLinearMap.snd ℝ ℝ ℝ).prod
      ((v : ℝ) • ContinuousLinearMap.fst ℝ ℝ ℝ - c • ContinuousLinearMap.snd ℝ ℝ ℝ)
  have hSW : HasGaussianLaw (fun ω => (S ω, W ω)) volume := by
    have h := hG.map_fun L
    convert h using 2 with ω
    ext <;> simp [L, S, W]
  -- Cov(S, W) = c v Var X - c Var R = 0
  have hcov : cov[S, W] = 0 := by
    have e1 : S = (fun ω => c * X ω) + R := rfl
    have e2 : W = (fun ω => (v : ℝ) * X ω) - fun ω => c * R ω := rfl
    have hXR0 : cov[X, R] = 0 := hXR.covariance_eq_zero hX2 hR2
    have hRX0 : cov[R, X] = 0 := hXR.symm.covariance_eq_zero hR2 hX2
    rw [e1, covariance_add_left (hX2.const_mul c) hR2 hW2, e2,
      covariance_sub_right (hX2.const_mul c) (hX2.const_mul _) (hR2.const_mul c),
      covariance_sub_right hR2 (hX2.const_mul _) (hR2.const_mul c)]
    simp only [covariance_const_mul_left, covariance_const_mul_right]
    rw [covariance_self hX.aemeasurable, covariance_self hR.aemeasurable,
      variance_of_gaussian hX, variance_of_gaussian hR, hXR0, hRX0]
    push_cast
    ring
  have hind : IndepFun W S := (hSW.indepFun_of_covariance_eq_zero hcov).symm
  -- E[W sign S] = E[W] E[sign S] = 0
  have hWsign : ∫ ω, W ω * Real.sign (S ω) = 0 := by
    show ∫ ω, id (W ω) * Real.sign (S ω) = 0
    rw [hind.integral_fun_comp_mul_comp (f := id) (g := Real.sign) hW2.aemeasurable hS2.aemeasurable
      aestronglyMeasurable_id measurable_real_sign.aestronglyMeasurable]
    have : ∫ ω, W ω = 0 := by
      rw [hW, integral_sub ((hX2.integrable one_le_two).const_mul _)
        ((hR2.integrable one_le_two).const_mul _), integral_const_mul, integral_const_mul,
        integral_of_gaussian hX, integral_of_gaussian hR]
      ring
    simp [this]
  -- E|S| = sqrt(2/π) sqrt(c² + v)
  have hlawS := hasLaw_sign_argument c v X R hXR hX hR
  have habs : ∫ ω, |S ω| = Real.sqrt (2 / Real.pi) * Real.sqrt (c ^ 2 + v) := by
    have hcoe : ((⟨c ^ 2, sq_nonneg c⟩ + v : NNReal) : ℝ) = c ^ 2 + v := rfl
    have hne : (⟨c ^ 2, sq_nonneg c⟩ + v : NNReal) ≠ 0 := by
      intro h
      have := congrArg (fun x : NNReal => (x : ℝ)) h
      simp only [hcoe, NNReal.coe_zero] at this
      linarith
    rw [show (∫ ω, |S ω|) = volume[(fun x : ℝ => |x|) ∘ S] from rfl,
      hlawS.integral_comp continuous_abs.aestronglyMeasurable, integral_abs_gaussianReal hne, hcoe]
  have hdecomp : ∀ ω, X ω * Real.sign (S ω)
      = (c / (c ^ 2 + v)) * |S ω| + (1 / (c ^ 2 + v)) * (W ω * Real.sign (S ω)) := by
    intro ω
    rw [← mul_real_sign (S ω)]
    simp only [hS, hW]
    field_simp
    ring
  have hint1 : Integrable fun ω => |S ω| := (hS2.integrable one_le_two).abs
  have hint2 : Integrable fun ω => W ω * Real.sign (S ω) := by
    refine (hW2.integrable one_le_two).mono
      (hW2.aestronglyMeasurable.mul (measurable_real_sign.comp_aemeasurable
        hS2.aemeasurable).aestronglyMeasurable) (ae_of_all _ fun ω => ?_)
    rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_mul]
    exact mul_le_of_le_one_right (abs_nonneg _) (abs_real_sign_le_one _)
  simp_rw [show ∀ ω, c * X ω + R ω = S ω from fun ω => rfl, hdecomp]
  rw [integral_add (hint1.const_mul _) (hint2.const_mul _), integral_const_mul, integral_const_mul,
    habs, hWsign]
  have hpos : 0 < Real.sqrt (c ^ 2 + v) := Real.sqrt_pos.2 hw
  have hsq : Real.sqrt (c ^ 2 + v) * Real.sqrt (c ^ 2 + v) = c ^ 2 + v := Real.mul_self_sqrt hw.le
  set s := Real.sqrt (c ^ 2 + v)
  rw [← hsq]
  field_simp
  ring


theorem sign_update_coherence_scaling_holds : sign_update_coherence_scaling := by
  intro N f p μ hN hp hμ
  have hA : (N ^ ((1 : ℝ) * f + ((-1 : ℝ) / 2) * p)) ^ 2 = (N ^ f) ^ 2 * N ^ (-p) := by
    rw [rpow_sq_eq hN, rpow_sq_eq hN, ← Real.rpow_add hN]; congr 1; ring
  have hB : (N ^ (((1 : ℝ) / 2) * f)) ^ 2 = N ^ f := by
    rw [rpow_sq_eq hN]; congr 1; ring
  rw [hA, hB, hμ]
  have hn : 0 < N ^ f := Real.rpow_pos_of_pos hN f
  have ht : 0 < N ^ (-p) := Real.rpow_pos_of_pos hN (-p)
  set n := N ^ f
  set t := N ^ (-p)
  set q := 2 / Real.pi with hq
  have hq0 : 0 < q := div_pos two_pos Real.pi_pos
  have hq1 : q ≤ 1 := by rw [hq, div_le_one Real.pi_pos]; linarith [Real.pi_gt_three]
  have hq2 : 1 - q ≤ q := by
    rw [hq]; rw [sub_le_iff_le_add, ← two_mul, mul_div_assoc', le_div_iff₀ Real.pi_pos]
    linarith [Real.pi_le_four]
  have hnt : 0 ≤ n ^ 2 * t := by positivity
  constructor
  · nlinarith [mul_nonneg hn.le (sub_nonneg.2 hp), mul_nonneg hnt (sub_nonneg.2 hq2),
      mul_nonneg hn.le (mul_nonneg hq0.le (sub_nonneg.2 hp))]
  · nlinarith [mul_nonneg hnt (sub_nonneg.2 hq1), mul_nonneg hn.le (mul_nonneg hq0.le ht.le)]

theorem sign_update_coherence_identity_holds : sign_update_coherence_identity := by
  refine ⟨?_, fun b1 b2 α mα vα hmα0 hvα0 hmα hvα G m v hm0 hv0 hm hv t =>
    AttnCalc2.adam_fixed_direction b1 b2 α mα vα hmα0 hvα0 hmα hvα G m v hm0 hv0 hm hv t,
    fun m n k ρ G x i => ?_⟩
  swap
  · -- the update is linear in its entries: ρ sign(G) acts as ρ times sign(G) (round 3)
    simp only [linear_apply, Finset.sum_mul, Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  intro Ω _ _ m n k c v X R i hv hind hXR hX hR
  set μ := Real.sqrt (2 / Real.pi) * c i / Real.sqrt (c i ^ 2 + v) with hμ
  have hv' : (0 : ℝ) < v := lt_of_le_of_ne v.2 (by exact_mod_cast hv.symm)
  have hw : (0 : ℝ) < c i ^ 2 + v := by positivity
  -- μ² = (2/π) c²/(c² + v) ≤ 1
  have hμsq : μ ^ 2 = 2 / Real.pi * (c i ^ 2 / (c i ^ 2 + v)) := by
    rw [hμ, div_pow, mul_pow, Real.sq_sqrt (by positivity), Real.sq_sqrt hw.le]; ring
  have hμ1 : μ ^ 2 ≤ 1 := by
    rw [hμsq]
    have h1 : c i ^ 2 / (c i ^ 2 + v) ≤ 1 := by rw [div_le_one hw]; linarith
    have h2 : 2 / Real.pi ≤ 1 := by rw [div_le_one Real.pi_pos]; linarith [Real.pi_gt_three]
    have h3 : 0 ≤ c i ^ 2 / (c i ^ 2 + v) := by positivity
    nlinarith
  -- the terms y_j = X_j sign(c X_j + R_j)
  set y : Fin n → Ω → ℝ := fun j ω => X j ω * Real.sign (c i * X j ω + R i j ω) with hy
  have hX2 : ∀ j, MemLp (X j) 2 := fun j => memLp_two_of_gaussian (hX j)
  have hymeas : ∀ j, AEStronglyMeasurable (y j) := fun j =>
    (hX2 j).aestronglyMeasurable.mul ((measurable_real_sign.comp_aemeasurable
      (((hX2 j).aemeasurable.const_mul (c i)).add (hR j).aemeasurable)).aestronglyMeasurable)
  have hy2 : ∀ j, MemLp (y j) 2 := fun j => (hX2 j).of_le (hymeas j) (ae_of_all _ fun ω => by
    simp only [hy, Real.norm_eq_abs, abs_mul]
    exact mul_le_of_le_one_right (abs_nonneg _) (abs_real_sign_le_one _))
  have hmean_y : ∀ j, ∫ ω, y j ω = μ := fun j =>
    sign_stein_identity (c i) v (X j) (R i j) hv (hXR j) (hX j) (hR j)
  -- E[y_j²] = E[X_j²] = 1, since c X_j + R_j ≠ 0 almost surely
  have hsq_y : ∀ j, ∫ ω, y j ω ^ 2 = 1 := by
    intro j
    have hlaw := hasLaw_sign_argument (c i) v (X j) (R i j) (hXR j) (hX j) (hR j)
    have hcoe : ((⟨c i ^ 2, sq_nonneg (c i)⟩ + v : NNReal) : ℝ) = c i ^ 2 + v := rfl
    have hne : (⟨c i ^ 2, sq_nonneg (c i)⟩ + v : NNReal) ≠ 0 := by
      intro h
      have := congrArg (fun x : NNReal => (x : ℝ)) h
      simp only [hcoe, NNReal.coe_zero] at this
      linarith
    have h0 : volume {ω | c i * X j ω + R i j ω = 0} = 0 := by
      rw [hlaw.measure_eq (p := fun x => x = 0) (measurableSet_singleton 0)]
      have := nullSingletonClass_gaussianReal (μ := 0) hne
      exact measure_singleton 0
    have hae : ∀ᵐ ω, c i * X j ω + R i j ω ≠ 0 := ae_iff.2 (by simpa using h0)
    calc ∫ ω, y j ω ^ 2 = ∫ ω, X j ω ^ 2 := integral_congr_ae (hae.mono fun ω h => by
          simp only [hy]
          rw [mul_pow, real_sign_sq_of_ne_zero h, mul_one])
      _ = 1 := integral_sq_of_std_gaussian (hX j)
  -- the fluctuations ξ_j = y_j - μ: independent, mean zero, second moment 1 - μ²
  have hξind : iIndepFun (fun j ω => y j ω - μ) := by
    have h := hind.comp (fun _ p => p.1 * Real.sign (c i * p.1 + p.2) - μ) (fun _ =>
      (measurable_fst.mul (measurable_real_sign.comp
        ((measurable_fst.const_mul _).add measurable_snd))).sub_const _)
    exact h
  have hξ2 : ∀ j, MemLp (fun ω => y j ω - μ) 2 := fun j => (hy2 j).sub (memLp_const μ)
  have hξmean : ∀ j, ∫ ω, (y j ω - μ) = 0 := by
    intro j
    rw [integral_sub ((hy2 j).integrable one_le_two) (integrable_const μ), hmean_y j]
    simp
  have hξvar : ∀ j, ∫ ω, (y j ω - μ) ^ 2 = Real.sqrt (1 - μ ^ 2) ^ 2 := by
    intro j
    rw [Real.sq_sqrt (sub_nonneg.2 hμ1)]
    have he : ∀ ω, (y j ω - μ) ^ 2 = (y j ω ^ 2 + (-2 * μ) * y j ω) + μ ^ 2 := fun ω => by ring
    simp_rw [he]
    have hi1 : Integrable (fun ω => y j ω ^ 2) := (hy2 j).integrable_sq
    have hi2 : Integrable (fun ω => -2 * μ * y j ω) := ((hy2 j).integrable one_le_two).const_mul _
    have hi12 : Integrable (fun ω => y j ω ^ 2 + -2 * μ * y j ω) := hi1.add hi2
    rw [integral_add hi12 (integrable_const _), integral_add hi1 hi2, integral_const_mul, hsq_y j,
      hmean_y j]
    simp
    ring
  have hmain := mean_plus_noise_weighted n (fun _ => (1 : ℝ)) μ (Real.sqrt (1 - μ ^ 2))
    (fun j ω => y j ω - μ) hξ2 hξind hξmean hξvar
  simp only [linear_apply]
  calc ∫ ω, ((∑ j, Real.sign (c i * X j ω + R i j ω) * X j ω) * k) ^ 2
      = ∫ ω, k ^ 2 * (∑ j, (fun _ => (1 : ℝ)) j * (μ + (fun j ω => y j ω - μ) j ω)) ^ 2 := by
        congr 1; ext ω
        rw [mul_pow, mul_comm]
        congr 2
        exact Finset.sum_congr rfl fun j _ => by simp only [hy]; ring
    _ = k ^ 2 * ((n : ℝ) ^ 2 * μ ^ 2 + n * (1 - μ ^ 2)) := by
        rw [integral_const_mul, hmain, Real.sq_sqrt (sub_nonneg.2 hμ1)]
        simp

/-! ### Flat (orthogonalised, Muon) update -/

theorem flat_update_action_scaling_holds : flat_update_action_scaling := by
  intro N o f q p α ξ hN1
  have hN : 0 < N := lt_of_lt_of_le one_pos hN1
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN, ← Real.rpow_sub hN]
  -- N^(-min(q, p)/2) = max(N^(-q/2), N^(-p/2)) for N ≥ 1: the larger term has the smaller rank
  rcases le_total q p with h | h
  · rw [min_eq_left h, max_eq_left (Real.rpow_le_rpow_of_exponent_le hN1 (by linarith))]
    congr 1; ring
  · rw [min_eq_right h, max_eq_right (Real.rpow_le_rpow_of_exponent_le hN1 (by linarith))]
    congr 1; ring

/-- Σ_a (Σ_b A_ab z_b)² = Σ_b z_b² when the columns of A are orthonormal (Σ_a A_ab A_ab' = δ). -/
lemma Updates.sum_sq_of_orthonormal {p q : ℕ} (A : Fin p → Fin q → ℝ) (z : Fin q → ℝ)
    (hA : ∀ b b', ∑ a, A a b * A a b' = if b = b' then 1 else 0) :
    ∑ a, (∑ b, A a b * z b) ^ 2 = ∑ b, z b ^ 2 := by
  calc ∑ a, (∑ b, A a b * z b) ^ 2
      = ∑ a, ∑ b, ∑ b', (A a b * z b) * (A a b' * z b') := by simp only [sq, Finset.sum_mul_sum]
    _ = ∑ b, ∑ b', ∑ a, (z b * z b') * (A a b * A a b') := by
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun b _ => ?_
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun b' _ => Finset.sum_congr rfl fun a _ => by ring
    _ = ∑ b, z b ^ 2 := by
        simp only [← Finset.mul_sum, hA, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq,
          Finset.mem_univ, ite_true, sq]

theorem flat_update_action_identity_holds : flat_update_action_identity := by
  intro m n k Q x
  simp only [linear_apply, mul_pow]
  rw [← Finset.sum_mul]
  refine ⟨?_, ?_, ?_⟩
  · intro hQ
    set y : Fin m → ℝ := fun i => ∑ j, Q i j * x j with hy
    -- Σ_j x_j (Qᵀ y)_j = |y|²  and  |Qᵀ y|² = |y|² (rows of Q orthonormal = columns of Qᵀ)
    have h1 : ∑ j, x j * ∑ i, Q i j * y i = ∑ i, y i ^ 2 := by
      simp only [Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [sq, hy]
      simp only [Finset.sum_mul]
      exact Finset.sum_congr rfl fun j _ => by ring
    have h2 : ∑ j, (∑ i, Q i j * y i) ^ 2 = ∑ i, y i ^ 2 :=
      sum_sq_of_orthonormal (fun j i => Q i j) y hQ
    have h3 : ∑ j, (x j - ∑ i, Q i j * y i) ^ 2
        = ∑ j, x j ^ 2 - 2 * ∑ j, x j * ∑ i, Q i j * y i + ∑ j, (∑ i, Q i j * y i) ^ 2 := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun j _ => by ring
    refine ⟨?_, ?_⟩
    · rw [h3, h1, h2]; ring
    · calc ∑ i, ∑ j, Q i j ^ 2 = ∑ i, ∑ j, Q i j * Q i j := by simp [sq]
        _ = m := by simp [hQ]
  · intro hQ
    refine ⟨?_, ?_⟩
    · rw [sum_sq_of_orthonormal Q x hQ]; ring
    · calc ∑ i, ∑ j, Q i j ^ 2 = ∑ j, ∑ i, Q i j * Q i j := by rw [Finset.sum_comm]; simp [sq]
        _ = n := by simp [hQ]
  · -- any rank r: Q = U Vᵀ with orthonormal columns in U and V
    intro r U V hU hV
    rw [← Finset.sum_mul]
    set w : Fin r → ℝ := fun c => ∑ j', V j' c * x j' with hw
    have hy : ∀ i, ∑ j, (∑ c, U i c * V j c) * x j = ∑ c, U i c * w c := fun i => by
      simp only [hw, Finset.mul_sum, Finset.sum_mul]
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun j _ => by ring
    -- Σ_j x_j (V w)_j = |w|²  and  |V w|² = |w|²
    have h1 : ∑ j, x j * ∑ c, V j c * w c = ∑ c, w c ^ 2 := by
      simp only [Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun c _ => ?_
      rw [sq, hw]
      simp only [Finset.sum_mul]
      exact Finset.sum_congr rfl fun j _ => by ring
    have h2 : ∑ j, (∑ c, V j c * w c) ^ 2 = ∑ c, w c ^ 2 := sum_sq_of_orthonormal V w hV
    have h3 : ∑ j, (x j - ∑ c, V j c * w c) ^ 2
        = ∑ j, x j ^ 2 - 2 * ∑ j, x j * ∑ c, V j c * w c + ∑ j, (∑ c, V j c * w c) ^ 2 := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun j _ => by ring
    refine ⟨?_, ?_⟩
    · simp only [hy]
      rw [sum_sq_of_orthonormal U w hU, h3, h1, h2]; ring
    · calc ∑ i, ∑ j, (∑ c, U i c * V j c) ^ 2 = ∑ j, ∑ i, (∑ c, U i c * V j c) ^ 2 := Finset.sum_comm
        _ = ∑ j, ∑ c, V j c ^ 2 := Finset.sum_congr rfl fun j _ => sum_sq_of_orthonormal U (fun c => V j c) hU
        _ = ∑ c, ∑ j, V j c * V j c := by rw [Finset.sum_comm]; simp [sq]
        _ = r := by simp [hV]

/-! ### Newton-Schulz (Muon's `orthogonalise`) -/

namespace Updates

open Matrix

variable {p q r : ℕ}

/-- (A D_s Bᵀ)(B D_t Cᵀ) = A D_{st} Cᵀ when Bᵀ B = 1. -/
lemma svd_mul {l : ℕ} {A : Matrix (Fin p) (Fin r) ℝ} {B : Matrix (Fin q) (Fin r) ℝ}
    {C : Matrix (Fin l) (Fin r) ℝ} (hB : Bᵀ * B = 1) (s t : Fin r → ℝ) :
    (A * diagonal s * Bᵀ) * (B * diagonal t * Cᵀ) = A * diagonal (fun k => s k * t k) * Cᵀ := by
  simp only [Matrix.mul_assoc]
  rw [← Matrix.mul_assoc Bᵀ B, hB, Matrix.one_mul, ← Matrix.mul_assoc (diagonal s), diagonal_mul_diagonal]

lemma svd_transpose (A : Matrix (Fin p) (Fin r) ℝ) (B : Matrix (Fin q) (Fin r) ℝ) (s : Fin r → ℝ) :
    (A * diagonal s * Bᵀ)ᵀ = B * diagonal s * Aᵀ := by
  rw [transpose_mul, transpose_mul, transpose_transpose, diagonal_transpose, Matrix.mul_assoc]

lemma svd_smul (A : Matrix (Fin p) (Fin r) ℝ) (B : Matrix (Fin q) (Fin r) ℝ) (s : Fin r → ℝ) (c : ℝ) :
    c • (A * diagonal s * Bᵀ) = A * diagonal (fun k => c * s k) * Bᵀ := by
  rw [show (fun k => c * s k) = c • s from rfl, diagonal_smul, Matrix.mul_smul, Matrix.smul_mul]

lemma svd_add (A : Matrix (Fin p) (Fin r) ℝ) (B : Matrix (Fin q) (Fin r) ℝ) (s t : Fin r → ℝ) :
    A * diagonal s * Bᵀ + A * diagonal t * Bᵀ = A * diagonal (fun k => s k + t k) * Bᵀ := by
  rw [← Matrix.add_mul, ← Matrix.mul_add, diagonal_add]

/-- One step maps U diag(s) Vᵀ to U diag(a s + b s³ + c s⁵) Vᵀ. -/
lemma nsStepMatrix_svd {A : Matrix (Fin p) (Fin r) ℝ} {B : Matrix (Fin q) (Fin r) ℝ} (hA : Aᵀ * A = 1)
    (hB : Bᵀ * B = 1) (a b c : ℝ) (s : Fin r → ℝ) :
    Ops.nsStepMatrix a b c (A * diagonal s * Bᵀ)
      = A * diagonal (fun k => a * s k + b * s k ^ 3 + c * s k ^ 5) * Bᵀ := by
  unfold Ops.nsStepMatrix
  simp only [svd_transpose, svd_mul hB, svd_mul hA, svd_smul, svd_add]
  exact congrArg (fun d => A * diagonal d * Bᵀ) (funext fun k => by ring)

/-- The iterated step acts on the singular values only. -/
lemma nsStepMatrix_iterate_svd {A : Matrix (Fin p) (Fin r) ℝ} {B : Matrix (Fin q) (Fin r) ℝ}
    (hA : Aᵀ * A = 1) (hB : Bᵀ * B = 1) (a b c : ℝ) (k : ℕ) (s : Fin r → ℝ) :
    (Ops.nsStepMatrix a b c)^[k] (A * diagonal s * Bᵀ)
      = A * diagonal (fun i => (fun t => a * t + b * t ^ 3 + c * t ^ 5)^[k] (s i)) * Bᵀ := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [Function.iterate_succ_apply', ih, nsStepMatrix_svd hA hB]
    exact congrArg (fun d => A * diagonal d * Bᵀ)
      (funext fun i => (Function.iterate_succ_apply' (fun t => a * t + b * t ^ 3 + c * t ^ 5) k (s i)).symm)

/-- ||X||_F² = trace (X Xᵀ). -/
lemma sum_sq_eq_trace (X : Matrix (Fin p) (Fin q) ℝ) : ∑ i, ∑ j, X i j ^ 2 = trace (X * Xᵀ) := by
  simp [trace, Matrix.mul_apply, sq]

/-- ||A D_s Bᵀ||_F² = Σ s² when Aᵀ A = 1 and Bᵀ B = 1. -/
lemma svd_frobenius {A : Matrix (Fin p) (Fin r) ℝ} {B : Matrix (Fin q) (Fin r) ℝ} (hA : Aᵀ * A = 1)
    (hB : Bᵀ * B = 1) (s : Fin r → ℝ) :
    ∑ i, ∑ j, (A * diagonal s * Bᵀ) i j ^ 2 = ∑ k, s k ^ 2 := by
  rw [sum_sq_eq_trace, svd_transpose, svd_mul hB, trace_mul_comm, ← Matrix.mul_assoc, hA, Matrix.one_mul,
    trace_diagonal]
  simp [sq]

end Updates

theorem newton_schulz_spectral_identity_holds : newton_schulz_spectral_identity := by
  intro m n r steps eps U s V hU hV
  simp only [div_eq_inv_mul]
  set M := U * Matrix.diagonal s * V.transpose
  have hfrob : ∑ i, ∑ j, (Matrix.of.symm M) i j ^ 2 = ∑ k, s k ^ 2 := svd_frobenius hU hV s
  have hP : (fun t : ℝ => Ops.nsA * t + Ops.nsB * t ^ 3 + Ops.nsC * t ^ 5)
      = fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5 := rfl
  rw [Ops.orthogonalise_eq, hfrob, Equiv.apply_symm_apply, svd_smul]
  split_ifs with h
  · rw [svd_transpose, nsStepMatrix_iterate_svd hV hU, svd_transpose, hP]
  · rw [nsStepMatrix_iterate_svd hU hV, hP]

namespace Updates

/-- Muon's quintic. -/
noncomputable def nsPoly (t : ℝ) : ℝ := 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5

lemma nsPoly_eq (t : ℝ) : nsPoly t = 34445 / 10000 * t + (-47750 / 10000) * t ^ 3 + 20315 / 10000 * t ^ 5 := by
  unfold nsPoly; norm_num

lemma nsPoly_le {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 121 / 100) : nsPoly t ≤ 121 / 100 := by
  rw [nsPoly_eq]
  nlinarith [sq_nonneg (t - 5545 / 10000), mul_nonneg h0 (sub_nonneg.2 h1), sq_nonneg t,
    mul_nonneg (mul_nonneg h0 h0) (sq_nonneg (t - 5545 / 10000)),
    mul_nonneg h0 (sq_nonneg (t - 5545 / 10000))]

lemma nsPoly_ge_three {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 3 / 10) : 3 * t ≤ nsPoly t := by
  rw [nsPoly_eq]
  nlinarith [mul_nonneg h0 (sub_nonneg.2 h1), sq_nonneg t,
    mul_nonneg (mul_nonneg h0 h0) (mul_nonneg h0 (sub_nonneg.2 h1)), mul_nonneg h0 (mul_nonneg h0 h0)]

lemma nsPoly_ge_band {t : ℝ} (h0 : 3 / 10 ≤ t) (h1 : t ≤ 121 / 100) : 17 / 25 ≤ nsPoly t := by
  rw [nsPoly_eq]
  nlinarith [sq_nonneg (t - 105 / 100), mul_nonneg (sub_nonneg.2 h0) (sub_nonneg.2 h1),
    mul_nonneg (sub_nonneg.2 h0) (sq_nonneg (t - 105 / 100)),
    mul_nonneg (mul_nonneg (sub_nonneg.2 h0) (sub_nonneg.2 h0)) (sq_nonneg (t - 105 / 100))]

/-- One step: p(t) ≥ min(3t, lo) and p(t) ≤ hi on [0, hi]. -/
lemma nsPoly_step {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 121 / 100) :
    min (3 * t) (17 / 25) ≤ nsPoly t ∧ nsPoly t ≤ 121 / 100 := by
  refine ⟨?_, nsPoly_le h0 h1⟩
  rcases le_total t (3 / 10) with h | h
  · exact (min_le_left _ _).trans (nsPoly_ge_three h0 h)
  · exact (min_le_right _ _).trans (nsPoly_ge_band h h1)

/-- k steps: p^k(t) ≥ min(3^k t, lo) and p^k(t) ≤ hi on [0, hi]: small singular values grow at least 3x per
    step until they enter the band. -/
lemma nsPoly_iterate {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 121 / 100) (k : ℕ) :
    min (3 ^ k * t) (17 / 25) ≤ nsPoly^[k] t ∧ nsPoly^[k] t ≤ 121 / 100 := by
  induction k generalizing t with
  | zero => simp [h1]
  | succ k ih =>
    obtain ⟨hs1, hs2⟩ := nsPoly_step h0 h1
    have hp0 : 0 ≤ nsPoly t := le_trans (le_min (by positivity) (by norm_num)) hs1
    obtain ⟨ih1, ih2⟩ := ih hp0 hs2
    rw [Function.iterate_succ_apply]
    refine ⟨le_trans (le_min ?_ (min_le_right _ _)) ih1, ih2⟩
    have h3 : (0 : ℝ) < 3 ^ k := by positivity
    have hk : (1 : ℝ) ≤ 3 ^ k := one_le_pow₀ (by norm_num)
    rcases le_total (3 * t) (17 / 25) with h | h
    · rw [min_eq_left h] at hs1
      calc min (3 ^ (k + 1) * t) (17 / 25) ≤ 3 ^ (k + 1) * t := min_le_left _ _
        _ = 3 ^ k * (3 * t) := by ring
        _ ≤ 3 ^ k * nsPoly t := mul_le_mul_of_nonneg_left hs1 h3.le
    · rw [min_eq_right h] at hs1
      calc min (3 ^ (k + 1) * t) (17 / 25) ≤ 17 / 25 := min_le_right _ _
        _ ≤ 3 ^ k * (17 / 25) := by nlinarith
        _ ≤ 3 ^ k * nsPoly t := mul_le_mul_of_nonneg_left hs1 h3.le

end Updates

theorem newton_schulz_band_identity_holds : newton_schulz_band_identity := by
  intro k t hk hδ h1
  have hP : (fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5) = nsPoly := rfl
  rw [hP]
  obtain ⟨hlo, hhi⟩ := nsPoly_iterate (t := t) (by linarith) (by linarith) k
  refine ⟨le_trans ?_ hlo, by simpa using hhi⟩
  have h243 : (243 : ℝ) ≤ 3 ^ k := by
    calc (243 : ℝ) = 3 ^ 5 := by norm_num
      _ ≤ 3 ^ k := pow_le_pow_right₀ (by norm_num) hk
  apply le_min _ (by norm_num)
  have ht : (0 : ℝ) ≤ t := by linarith
  norm_num at hδ ⊢
  nlinarith

end TensorEngine
