/- Elementwise lower bounds for the Positivity area (`Proofs/Positivity.lean`): lerp of orthogonal parts, offsets,
   a GLU gate (conditionally independent factors sharing their input: Jensen), and the fourth moment (kappa) of a
   Gaussian layer's output. Built on `Proofs/Elementwise.lean`, `Proofs/Common.lean` and `Proofs/Limits/Gaussian.lean`. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FunProp
import TensorEngine.Proofs.Elementwise
import TensorEngine.Proofs.L2Basics

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Positivity

open Ops

set_option linter.unusedSectionVars false

/-- lerp of orthogonal X, Y: (1 - w)² E X² and w² E Y² are each ≤ E[lerp²]; for |w| ≤ 1/2, E X² / 4 ≤ E[lerp²]. -/
theorem lerp_lower' {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (X Y : Ω → ℝ) (w : ℝ) (hX : MemLp X 2) (hY : MemLp Y 2) (horth : ∫ ω, X ω * Y ω = 0) :
    (1 - w) ^ 2 * ∫ ω, (X ω) ^ 2 ≤ ∫ ω, (lerpMix (X ω) (Y ω) w) ^ 2 ∧
      w ^ 2 * ∫ ω, (Y ω) ^ 2 ≤ ∫ ω, (lerpMix (X ω) (Y ω) w) ^ 2 ∧
      (|w| ≤ 1 / 2 → (∫ ω, (X ω) ^ 2) / 4 ≤ ∫ ω, (lerpMix (X ω) (Y ω) w) ^ 2) := by
  have h : lerp_forward_identity := lerp_forward_identity_holds
  unfold lerp_forward_identity at h
  have e := (@h Ω _ _ X Y w).2.2 hX hY horth
  have ha : 0 ≤ ∫ ω, (X ω) ^ 2 := integral_nonneg fun ω => sq_nonneg _
  have hb : 0 ≤ ∫ ω, (Y ω) ^ 2 := integral_nonneg fun ω => sq_nonneg _
  rw [e]
  refine ⟨by nlinarith [mul_nonneg (sq_nonneg w) hb], by nlinarith [mul_nonneg (sq_nonneg (1 - w)) ha],
    fun hw => ?_⟩
  have hw' := abs_le.mp hw
  have h4 : 1 / 4 ≤ (1 - w) ^ 2 := by nlinarith
  nlinarith [mul_le_mul_of_nonneg_right h4 ha, mul_nonneg (sq_nonneg w) hb]

/-- The offset X + c: E[(X + c)²] = E X² + 2 c E X + c², ≥ Var X always, ≥ E X² + c² when c E X ≥ 0. -/
theorem offset_lower' {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (X : Ω → ℝ) (c : ℝ) (hX : MemLp X 2) :
    ∫ ω, (offsetBy (X ω) c) ^ 2 = (∫ ω, (X ω) ^ 2) + 2 * c * (∫ ω, X ω) + c ^ 2 ∧
      (∫ ω, (X ω) ^ 2) - (∫ ω, X ω) ^ 2 ≤ ∫ ω, (offsetBy (X ω) c) ^ 2 ∧
      (0 ≤ c * ∫ ω, X ω → (∫ ω, (X ω) ^ 2) + c ^ 2 ≤ ∫ ω, (offsetBy (X ω) c) ^ 2) := by
  have hint : Integrable X := hX.integrable one_le_two
  have e : ∫ ω, (offsetBy (X ω) c) ^ 2 = (∫ ω, (X ω) ^ 2) + 2 * c * (∫ ω, X ω) + c ^ 2 := by
    have hfun : (fun ω => (offsetBy (X ω) c) ^ 2) = fun ω => ((X ω) ^ 2 + (2 * c) * X ω) + c ^ 2 := by
      funext ω; simp only [offsetBy]; ring
    rw [hfun, integral_add (f := fun ω => (X ω) ^ 2 + (2 * c) * X ω) (g := fun _ => c ^ 2)
      (hX.integrable_sq.add (hint.const_mul _)) (integrable_const _),
      integral_add (f := fun ω => (X ω) ^ 2) (g := fun ω => (2 * c) * X ω) hX.integrable_sq (hint.const_mul _),
      integral_const_mul, integral_const]
    simp only [probReal_univ, smul_eq_mul, one_mul]
  refine ⟨e, ?_, fun hc => ?_⟩
  · rw [e]; nlinarith [sq_nonneg ((∫ ω, X ω) + c)]
  · rw [e]; nlinarith

/-- One GLU entry for a fixed input a: x = linear k1 W1 a, y = linear k2 W2 a (row i) with independent rows of
    independent mean-zero entries: E x² = k1² s1² |a|², E y² = k2² s2² |a|², E[(x y)²] = E x² E y². -/
theorem glu_inner {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (m d : ℕ) (k1 k2 s1 s2 : ℝ) (W1 W2 : Fin m → Fin d → Ω → ℝ) (i : Fin m) (a : Fin d → ℝ)
    (hL1 : ∀ j, MemLp (W1 i j) 2) (hL2 : ∀ j, MemLp (W2 i j) 2)
    (hi1 : iIndepFun (W1 i)) (hi2 : iIndepFun (W2 i))
    (hI : IndepFun (fun ω j => W1 i j ω) (fun ω j => W2 i j ω))
    (hm1 : ∀ j, ∫ ω, W1 i j ω = 0) (hm2 : ∀ j, ∫ ω, W2 i j ω = 0)
    (hv1 : ∀ j, ∫ ω, (W1 i j ω) ^ 2 = s1 ^ 2) (hv2 : ∀ j, ∫ ω, (W2 i j ω) ^ 2 = s2 ^ 2) :
    ∫ ω, (mulElem (linear k1 (fun i' j => W1 i' j ω) a i) (linear k2 (fun i' j => W2 i' j ω) a i)) ^ 2
        = k1 ^ 2 * s1 ^ 2 * (∑ j, a j ^ 2) * (k2 ^ 2 * s2 ^ 2 * ∑ j, a j ^ 2) ∧
      ∫ ω, (linear k1 (fun i' j => W1 i' j ω) a i) ^ 2 = k1 ^ 2 * s1 ^ 2 * ∑ j, a j ^ 2 ∧
      ∫ ω, (linear k2 (fun i' j => W2 i' j ω) a i) ^ 2 = k2 ^ 2 * s2 ^ 2 * ∑ j, a j ^ 2 := by
  simp only [linear_apply, mulElem]
  set φ : (Fin d → ℝ) → ℝ := fun v => (∑ j, v j * a j) * k1 with hφ
  set ψ : (Fin d → ℝ) → ℝ := fun v => (∑ j, v j * a j) * k2 with hψ
  have hXL2 : MemLp (fun ω => (∑ j, W1 i j ω * a j) * k1) 2 :=
    (memLp_finsetSum _ fun j _ => (hL1 j).mul_const (a j)).mul_const k1
  have hYL2 : MemLp (fun ω => (∑ j, W2 i j ω * a j) * k2) 2 :=
    (memLp_finsetSum _ fun j _ => (hL2 j).mul_const (a j)).mul_const k2
  have hind : IndepFun (fun ω => (∑ j, W1 i j ω * a j) * k1) (fun ω => (∑ j, W2 i j ω * a j) * k2) := by
    have h := hI.comp (φ := φ) (ψ := ψ) (by simp only [hφ]; fun_prop) (by simp only [hψ]; fun_prop)
    simpa [Function.comp_def, hφ, hψ] using h
  have hx : ∫ ω, ((∑ j, W1 i j ω * a j) * k1) ^ 2 = k1 ^ 2 * s1 ^ 2 * ∑ j, a j ^ 2 := by
    have h := Gram.expand_orth_uniform (s1 ^ 2) (W1 i) a hL1 (Gram.orth_of_iIndepFun _ hL1 hi1 hm1) hv1
    simp only [mul_pow]
    rw [integral_mul_const, h]
    ring
  have hy : ∫ ω, ((∑ j, W2 i j ω * a j) * k2) ^ 2 = k2 ^ 2 * s2 ^ 2 * ∑ j, a j ^ 2 := by
    have h := Gram.expand_orth_uniform (s2 ^ 2) (W2 i) a hL2 (Gram.orth_of_iIndepFun _ hL2 hi2 hm2) hv2
    simp only [mul_pow]
    rw [integral_mul_const, h]
    ring
  refine ⟨?_, hx, hy⟩
  rw [Gram.entry_indep_sq hind hXL2 hYL2, hx, hy]

/-- A GLU gate with its input u independent of the weights (iterated expectation): E[(x y)²] =
    k1² s1² k2² s2² E|u|⁴ ≥ E x² E y². -/
theorem glu_lower {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {Ω' : Type*} [MeasureSpace Ω'] [IsProbabilityMeasure (volume : Measure Ω')]
    (m d : ℕ) (k1 k2 s1 s2 : ℝ) (W1 W2 : Fin m → Fin d → Ω → ℝ) (u : Ω' → Fin d → ℝ) (i : Fin m)
    (hL1 : ∀ j, MemLp (W1 i j) 2) (hL2 : ∀ j, MemLp (W2 i j) 2)
    (hi1 : iIndepFun (W1 i)) (hi2 : iIndepFun (W2 i))
    (hI : IndepFun (fun ω j => W1 i j ω) (fun ω j => W2 i j ω))
    (hm1 : ∀ j, ∫ ω, W1 i j ω = 0) (hm2 : ∀ j, ∫ ω, W2 i j ω = 0)
    (hv1 : ∀ j, ∫ ω, (W1 i j ω) ^ 2 = s1 ^ 2) (hv2 : ∀ j, ∫ ω, (W2 i j ω) ^ 2 = s2 ^ 2)
    (hu : MemLp (fun ω' => ∑ j, u ω' j ^ 2) 2) :
    ∫ ω', ∫ ω, (mulElem (linear k1 (fun i' j => W1 i' j ω) (u ω') i)
        (linear k2 (fun i' j => W2 i' j ω) (u ω') i)) ^ 2
      = k1 ^ 2 * s1 ^ 2 * (k2 ^ 2 * s2 ^ 2) * ∫ ω', (∑ j, u ω' j ^ 2) ^ 2 ∧
    (∫ ω', ∫ ω, (linear k1 (fun i' j => W1 i' j ω) (u ω') i) ^ 2)
        * (∫ ω', ∫ ω, (linear k2 (fun i' j => W2 i' j ω) (u ω') i) ^ 2)
      ≤ ∫ ω', ∫ ω, (mulElem (linear k1 (fun i' j => W1 i' j ω) (u ω') i)
        (linear k2 (fun i' j => W2 i' j ω) (u ω') i)) ^ 2 := by
  have hin := fun ω' => glu_inner m d k1 k2 s1 s2 W1 W2 i (u ω') hL1 hL2 hi1 hi2 hI hm1 hm2 hv1 hv2
  have e1 : ∀ ω', ∫ ω, (mulElem (linear k1 (fun i' j => W1 i' j ω) (u ω') i)
      (linear k2 (fun i' j => W2 i' j ω) (u ω') i)) ^ 2
        = k1 ^ 2 * s1 ^ 2 * (k2 ^ 2 * s2 ^ 2) * (∑ j, u ω' j ^ 2) ^ 2 := fun ω' => by
    rw [(hin ω').1]; ring
  have e2 : ∀ ω', ∫ ω, (linear k1 (fun i' j => W1 i' j ω) (u ω') i) ^ 2
      = k1 ^ 2 * s1 ^ 2 * ∑ j, u ω' j ^ 2 := fun ω' => (hin ω').2.1
  have e3 : ∀ ω', ∫ ω, (linear k2 (fun i' j => W2 i' j ω) (u ω') i) ^ 2
      = k2 ^ 2 * s2 ^ 2 * ∑ j, u ω' j ^ 2 := fun ω' => (hin ω').2.2
  simp_rw [e1, e2, e3]
  rw [integral_const_mul, integral_const_mul, integral_const_mul]
  refine ⟨rfl, ?_⟩
  have hj := L2.sq_integral_le hu
  have hc : 0 ≤ k1 ^ 2 * s1 ^ 2 * (k2 ^ 2 * s2 ^ 2) := by positivity
  nlinarith [mul_le_mul_of_nonneg_left hj hc]

/-- A Gaussian layer on a fixed input: y_i = linear k W a i with iid N(0, 1) weights has E y⁴ = 3 (k² |a|²)² and
    E y² = k² |a|². -/
theorem gaussian_layer_moments (m d : ℕ) (k : ℝ) (a : Fin d → ℝ) (i : Fin m) :
    ∫ W, (linear k W a i) ^ 4 ∂(Limits.weightLaw m d) = 3 * (k ^ 2 * ∑ j, a j ^ 2) ^ 2 ∧
      ∫ W, (linear k W a i) ^ 2 ∂(Limits.weightLaw m d) = k ^ 2 * ∑ j, a j ^ 2 := by
  set v : NNReal := (k ^ 2 * ∑ j, a j ^ 2).toNNReal with hvdef
  have hv : (v : ℝ) = k ^ 2 * ∑ j, a j ^ 2 := Real.coe_toNNReal _ (by positivity)
  have hmap := Limits.map_linear_gaussian (m := m) k a
  have hmeas : Measurable (fun W : Fin m → Fin d → ℝ => linear k W a) := by
    have : (fun W : Fin m → Fin d → ℝ => linear k W a) = fun W i => (∑ j, W i j * a j) * k := by
      funext W i; simp [linear_apply]
    rw [this]; fun_prop
  have key : ∀ p : ℕ, ∫ W, (linear k W a i) ^ p ∂(Limits.weightLaw m d) = ∫ z, z ^ p ∂(gaussianReal 0 v) := by
    intro p
    have h1 := integral_map (μ := Limits.weightLaw m d) hmeas.aemeasurable
      (f := fun y : Fin m → ℝ => (y i) ^ p) ((measurable_pi_apply i).pow_const p).aestronglyMeasurable
    rw [← hvdef] at hmap
    rw [← h1, hmap, integral_comp_eval (μ := fun _ : Fin m => gaussianReal 0 v) (i := i)
      (f := fun z : ℝ => z ^ p) (measurable_id.pow_const p).aestronglyMeasurable]
  rw [key 4, key 2, Limits.integral_pow_four_gaussianReal, integral_sq_gaussianReal_zero, hv]
  exact ⟨rfl, rfl⟩

/-- kappa through a Gaussian layer with a random input x independent of the weights (iterated expectation). -/
theorem gaussian_layer_kappa {Ω' : Type*} [MeasureSpace Ω'] [IsProbabilityMeasure (volume : Measure Ω')]
    (m d : ℕ) (k lo hi : ℝ) (x : Ω' → Fin d → ℝ) (i : Fin m) :
    ∫ ω', ∫ W, (linear k W (x ω') i) ^ 4 ∂(Limits.weightLaw m d) = 3 * k ^ 4 * ∫ ω', (∑ j, x ω' j ^ 2) ^ 2 ∧
      ∫ ω', ∫ W, (linear k W (x ω') i) ^ 2 ∂(Limits.weightLaw m d) = k ^ 2 * ∫ ω', ∑ j, x ω' j ^ 2 ∧
      (MemLp (fun ω' => ∑ j, x ω' j ^ 2) 2 → 0 < lo → (∀ ω', lo ≤ ∑ j, x ω' j ^ 2) →
        (∀ ω', ∑ j, x ω' j ^ 2 ≤ hi) →
        ∫ ω', ∫ W, (linear k W (x ω') i) ^ 4 ∂(Limits.weightLaw m d)
          ≤ 3 * (hi / lo) * (∫ ω', ∫ W, (linear k W (x ω') i) ^ 2 ∂(Limits.weightLaw m d)) ^ 2) := by
  have e4 : ∀ ω', ∫ W, (linear k W (x ω') i) ^ 4 ∂(Limits.weightLaw m d)
      = (3 * k ^ 4) * (∑ j, x ω' j ^ 2) ^ 2 := fun ω' => by
    rw [(gaussian_layer_moments m d k (x ω') i).1]; ring
  have e2 : ∀ ω', ∫ W, (linear k W (x ω') i) ^ 2 ∂(Limits.weightLaw m d) = k ^ 2 * ∑ j, x ω' j ^ 2 :=
    fun ω' => (gaussian_layer_moments m d k (x ω') i).2
  simp_rw [e4, e2]
  rw [integral_const_mul, integral_const_mul]
  refine ⟨rfl, rfl, fun hZ hlo hlow hhigh => ?_⟩
  set Z : Ω' → ℝ := fun ω' => ∑ j, x ω' j ^ 2 with hZdef
  have hint : Integrable Z := hZ.integrable one_le_two
  have hsq : ∫ ω', (Z ω') ^ 2 ≤ ∫ ω', hi * Z ω' :=
    integral_mono hZ.integrable_sq (hint.const_mul hi) fun ω' => by
      have h1 := hlow ω'
      have h2 := hhigh ω'
      show Z ω' ^ 2 ≤ hi * Z ω'
      nlinarith
  rw [integral_const_mul] at hsq
  have hI_lo : lo ≤ ∫ ω', Z ω' := by
    have := integral_mono (integrable_const lo) hint hlow
    simpa using this
  have hI_hi : ∫ ω', Z ω' ≤ hi := by
    have := integral_mono hint (integrable_const hi) hhigh
    simpa using this
  have hbound : hi * ∫ ω', Z ω' ≤ hi / lo * (∫ ω', Z ω') ^ 2 := by
    rw [div_mul_eq_mul_div, le_div_iff₀ hlo]
    have hI0 : 0 ≤ ∫ ω', Z ω' := by linarith
    have hhi0 : 0 ≤ hi := by linarith
    nlinarith [mul_nonneg (mul_nonneg hhi0 hI0) (sub_nonneg.mpr hI_lo)]
  have hk4 : 0 ≤ 3 * k ^ 4 := by positivity
  calc 3 * k ^ 4 * ∫ ω', (Z ω') ^ 2 ≤ 3 * k ^ 4 * (hi / lo * (∫ ω', Z ω') ^ 2) :=
        mul_le_mul_of_nonneg_left (hsq.trans hbound) hk4
    _ = 3 * (hi / lo) * (k ^ 2 * ∫ ω', Z ω') ^ 2 := by ring

end TensorEngine.Positivity
