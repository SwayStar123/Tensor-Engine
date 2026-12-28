/- Rapid decay of source densities, uniformly under smooth expanding cutoffs. -/
import Mathlib.Analysis.Calculus.BumpFunction.FiniteDimension
import TensorEngine.Proofs.DyckTracking.PathIntegral

open Finset MeasureTheory Real Filter Metric
open scoped ContDiff Topology

noncomputable section

namespace TensorEngine.DyckTracking.PathJet

open BorelFeedback Programs.Measurable

variable {K : ℕ} {ι : Type} {q : Row K → ℝ} {Q : ι → Row K → ℝ}

/-- Uniform rapid decay, including each iterated directional derivative. -/
structure Rapid (Q : ι → Row K → ℝ) : Prop where
  smooth : ∀ i, ContDiff ℝ ∞ (Q i)
  bound : ∀ vs n, ∃ A : ℝ, 0 ≤ A ∧ ∀ i x, |mixed vs (Q i) x| * (1 + ‖x‖) ^ (n : ℕ) ≤ A

lemma Rapid.deriv (h : Rapid Q) (v : Row K) : Rapid fun i => D v (Q i) :=
  ⟨fun i => smooth_D (h.smooth i) v, fun vs => h.bound (v::vs)⟩

private structure Mild (Q : ι → Row K → ℝ) : Prop where
  smooth : ∀ i, ContDiff ℝ ∞ (Q i)
  bound : ∀ vs, ∃ A : ℝ, 0 ≤ A ∧ ∀ i x, |mixed vs (Q i) x| ≤ A

private lemma Mild.deriv (h : Mild Q) (v : Row K) : Mild fun i => D v (Q i) :=
  ⟨fun i => smooth_D (h.smooth i) v, fun vs => h.bound (v::vs)⟩

private lemma Rapid.mul_mild {F : ι → Row K → ℝ} (h : Rapid Q) (hf : Mild F) :
    Rapid (fun i x => Q i x * F i x) := by
  refine ⟨fun i => (h.smooth i).mul (hf.smooth i), fun vs n => ?_⟩
  induction vs generalizing Q F with
  | nil =>
    obtain ⟨A,hA,ha⟩ := h.bound [] n
    obtain ⟨B,hB,hb⟩ := hf.bound []
    refine ⟨A*B, by positivity, fun i x => ?_⟩
    rw [mixed, abs_mul, mul_right_comm]
    exact mul_le_mul (ha i x) (hb i x) (abs_nonneg _) hA
  | cons v vs ih =>
    obtain ⟨A,hA,ha⟩ := ih h (hf.deriv v)
    obtain ⟨B,hB,hb⟩ := ih (h.deriv v) hf
    refine ⟨A+B, by positivity, fun i x => ?_⟩
    rw [mixed, D_mul (h.smooth i) (hf.smooth i), mixed_add
      ((h.smooth i).mul ((hf.deriv v).smooth i)) (((h.deriv v).smooth i).mul (hf.smooth i))]
    refine (mul_le_mul_of_nonneg_right (abs_add_le _ _) (by positivity)).trans ?_
    rw [add_mul]
    exact add_le_add (ha i x) (hb i x)

private lemma scaled_mixed (hq : ContDiff ℝ ∞ q) (vs : List (Row K)) (c : ℝ) (x : Row K) :
    mixed vs (fun z => q (c • z)) x = mixed vs q (c • x) * c ^ vs.length := by
  induction vs generalizing q with
  | nil => simp [mixed]
  | cons v vs ih =>
    let T : Row K →L[ℝ] Row K := c • ContinuousLinearMap.id ℝ _
    have he : D v (fun z => q (c • z)) = fun z => D v q (c • z) * c := by
      funext z
      change D v (q ∘ T) z = D v q (T z) * c
      rw [D_eq (hq.comp T.contDiff), fderiv_comp _ (hq.differentiable (by simp) _)
        (T.differentiable _), T.fderiv, ContinuousLinearMap.comp_apply, D_eq hq]
      change fderiv ℝ q (T z) (c • v) = _
      rw [map_smul, smul_eq_mul, mul_comm]
    rw [mixed, he, mixed_mul_const (f := fun z => D v q (c • z))
      ((smooth_D hq v).comp T.contDiff), ih (smooth_D hq v), List.length_cons, pow_succ, mixed, mul_assoc]

/-- Shrink the argument of a compactly supported smooth cutoff. -/
private lemma mild_scaled (hq : ContDiff ℝ ∞ q) (hs : HasCompactSupport q)
    {c : ι → ℝ} (hc : ∀ i, |c i| ≤ 1) : Mild (fun i z => q (c i • z)) := by
  refine ⟨fun i => hq.comp (show ContDiff ℝ ∞ (fun z : Row K => c i • z) by fun_prop), fun vs => ?_⟩
  obtain ⟨A,hA⟩ := hs.isCompact.exists_bound_of_continuousOn (smooth_mixed hq vs).continuous.continuousOn
  have h (z) : |mixed vs q z| ≤ max A 0 := by
    by_cases hz : z ∈ tsupport q
    · exact (hA z hz).trans (le_max_left _ _)
    · rw [mixed_congr (show q =ᶠ[𝓝 z] fun _ => 0 from notMem_tsupport_iff_eventuallyEq.mp hz) vs,
        mixed_zero, abs_zero]
      exact le_max_right _ _
  refine ⟨max A 0, le_max_right _ _, fun i x => ?_⟩
  rw [scaled_mixed hq, abs_mul, abs_pow]
  exact (mul_le_of_le_one_right (abs_nonneg _) (pow_le_one₀ (abs_nonneg _) (hc i))).trans (h _)

def cutoff (K : ℕ) : ContDiffBump (0 : Row K) := ⟨1,2,one_pos,by norm_num⟩

def trunc (q : Row K → ℝ) (c : ℝ) (x : Row K) := q x * cutoff K (c • x)

lemma trunc_zero (q : Row K → ℝ) : trunc q 0 = q := by
  funext x
  simp [trunc, (cutoff K).one_of_mem_closedBall (mem_closedBall_self (cutoff K).rIn_pos.le)]

lemma trunc_support {c : ℝ} (hne : c ≠ 0) : HasCompactSupport (trunc q c) :=
  ((cutoff K).hasCompactSupport.comp_smul hne).mul_left

lemma rapid_trunc (hq : Rapid (fun _ : Unit => q)) {c : ι → ℝ} (hc : ∀ i, |c i| ≤ 1) :
    Rapid (fun i => trunc q (c i)) := by
  have h : Rapid (fun _ : ι => q) := by
    refine ⟨fun _ => hq.smooth (), fun vs n => ?_⟩
    obtain ⟨A,hA,ha⟩ := hq.bound vs n
    exact ⟨A,hA,fun _ => ha ()⟩
  exact h.mul_mild (mild_scaled (cutoff K).contDiff (cutoff K).hasCompactSupport hc)

section Gaussian

private structure Moderate (f : Row K → ℝ) : Prop where
  smooth : ContDiff ℝ ∞ f
  bound : ∀ vs, PolyBounded (mixed vs f)

variable {f g : Row K → ℝ}

private lemma Moderate.deriv (h : Moderate f) (v : Row K) : Moderate (D v f) :=
  ⟨smooth_D h.smooth v, fun vs => h.bound (v::vs)⟩

private lemma Moderate.const (c : ℝ) : Moderate (fun _ : Row K => c) := by
  refine ⟨contDiff_const, fun vs => ?_⟩
  cases vs with
  | nil => exact PolyBounded.const _
  | cons v vs =>
    rw [mixed, show D v (fun _ => c) = fun _ => 0 by
      ext
      simp [D, lineDeriv], mixed_zero]
    exact PolyBounded.const _

private lemma Moderate.add (hf : Moderate f) (hg : Moderate g) : Moderate fun x => f x + g x := by
  refine ⟨hf.smooth.add hg.smooth, fun vs => ?_⟩
  rw [funext (mixed_add hf.smooth hg.smooth vs)]
  exact (hf.bound vs).add (hg.bound vs)

private lemma Moderate.mul (hf : Moderate f) (hg : Moderate g) : Moderate fun x => f x * g x := by
  refine ⟨hf.smooth.mul hg.smooth, fun vs => ?_⟩
  induction vs generalizing f g with
  | nil => exact (hf.bound []).mul (hg.bound [])
  | cons v vs ih =>
    rw [mixed, D_mul hf.smooth hg.smooth, funext (mixed_add
      (hf.smooth.mul (hg.deriv v).smooth) ((hf.deriv v).smooth.mul hg.smooth) vs)]
    exact (ih hf (hg.deriv v)).add (ih (hf.deriv v) hg)

private lemma Moderate.sum {I : Type} {s : Finset I} {f : I → Row K → ℝ}
    (h : ∀ i ∈ s, Moderate (f i)) : Moderate fun x => ∑ i ∈ s, f i x := by
  have hc := fun i hi => (h i hi).smooth
  refine ⟨ContDiff.sum hc, fun vs => ?_⟩
  rw [funext (mixed_sum hc vs)]
  exact PolyBounded.sum _ fun i hi => (h i hi).bound vs

private lemma Moderate.linear (T : Row K →L[ℝ] ℝ) : Moderate T := by
  refine ⟨T.contDiff, fun vs => ?_⟩
  cases vs with
  | nil =>
    refine ⟨‖T‖,1,fun x => ?_⟩
    rw [mixed, pow_one]
    exact (T.le_opNorm x).trans (mul_le_mul_of_nonneg_left (le_add_of_nonneg_left zero_le_one) (norm_nonneg _))
  | cons v vs =>
    have he : D v T = fun _ => T v := by
      funext x
      rw [D_eq T.contDiff, T.fderiv]
    rw [mixed, he]
    exact (Moderate.const _).bound vs

private lemma exp_mixed (hf : Moderate f) (vs : List (Row K)) (hg : Moderate g) :
    ∃ b, Moderate b ∧ mixed vs (fun z => g z * exp (f z)) = fun z => b z * exp (f z) := by
  induction vs generalizing g with
  | nil => exact ⟨g,hg,rfl⟩
  | cons v vs ih =>
    have he : D v (fun z => exp (f z)) = fun z => D v f z * exp (f z) := by
      funext z
      rw [D_eq hf.smooth.exp, D_eq hf.smooth]
      have h := hf.smooth.differentiable (by simp) z
      rw [h.hasFDerivAt.exp.fderiv, _root_.smul_apply, smul_eq_mul, mul_comm]
    rw [mixed, D_mul hg.smooth hf.smooth.exp, he]
    obtain ⟨b,hb,h⟩ := ih ((hg.mul (hf.deriv v)).add (hg.deriv v))
    refine ⟨b,hb,Eq.trans ?_ h⟩
    exact congrArg (mixed vs) (funext fun z => by ring)

/-- Gaussian kernel in whitened coordinates, with arbitrary scalar normalization. -/
def gaussian (A : Row K ≃L[ℝ] Row K) (c : ℝ) (x : Row K) :=
  c * exp ((-1/2) * ∑ i, A x i * A x i)

theorem rapid_gaussian (A : Row K ≃L[ℝ] Row K) (c : ℝ) : Rapid (fun _ : Unit => gaussian A c) := by
  let S (x : Row K) := ∑ i, A x i * A x i
  have hm (j : Fin K) : Moderate (fun x => A x j) :=
    Moderate.linear ((ContinuousLinearMap.proj j).comp A.toContinuousLinearMap)
  have he : Moderate (fun x => (-1/2) * S x) :=
    (Moderate.const _).mul (Moderate.sum fun i _ => (hm i).mul (hm i))
  refine ⟨fun _ => contDiff_const.mul he.smooth.exp, fun vs n => ?_⟩
  obtain ⟨b,hb,h⟩ := exp_mixed he vs (Moderate.const c)
  obtain ⟨B,hB,r,hr⟩ := (hb.bound []).exists_nonneg
  let D := 1 + ‖A.symm.toContinuousLinearMap‖
  let m := r+n
  have hD : 0 ≤ D := by
    unfold D
    positivity
  refine ⟨B * D ^ m * (m.factorial * exp 1), by positivity, fun _ x => ?_⟩
  have hS : 0 ≤ S x := sum_nonneg fun _ _ => mul_self_nonneg _
  have hx : ‖A x‖ ≤ 1 + S x / 2 := by
    refine (pi_norm_le_iff_of_nonneg (by positivity : 0 ≤ 1 + S x / 2)).mpr fun j => ?_
    rw [Real.norm_eq_abs]
    have hle : A x j * A x j ≤ S x :=
      single_le_sum (f := fun i => A x i * A x i) (fun _ _ => mul_self_nonneg _) (mem_univ j)
    nlinarith [sq_abs (A x j), sq_nonneg (|A x j| - 1)]
  have hx' : 1 + ‖x‖ ≤ D * (1 + S x / 2) := by
    have hu := A.symm.toContinuousLinearMap.le_opNorm (A x)
    change ‖A.symm (A x)‖ ≤ _ at hu
    rw [A.symm_apply_apply] at hu
    unfold D
    nlinarith [mul_le_mul_of_nonneg_left hx (norm_nonneg A.symm.toContinuousLinearMap)]
  have hex : (1 + S x / 2) ^ m * exp (- S x / 2) ≤ (m.factorial:ℝ) * exp 1 := by
    have hh := Real.pow_div_factorial_le_exp (1 + S x / 2) (by positivity) m
    rw [div_le_iff₀ (by exact_mod_cast Nat.factorial_pos m)] at hh
    refine (mul_le_mul_of_nonneg_right hh (exp_pos _).le).trans_eq ?_
    rw [mul_right_comm, ← exp_add, show 1 + S x / 2 + - S x / 2 = 1 by ring, mul_comm]
  change |mixed vs (fun z => c * exp ((-1/2) * S z)) x| * _ ≤ _
  rw [h, abs_mul, abs_of_pos (exp_pos _), show (-1:ℝ)/2 * S x = - S x / 2 by ring]
  calc _ ≤ B * (1 + ‖x‖) ^ r * exp (-S x / 2) * (1 + ‖x‖) ^ n :=
          mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (hr x) (exp_pos _).le) (by positivity)
    _ = B * (1 + ‖x‖) ^ m * exp (-S x / 2) := by
        rw [show m = r+n from rfl, pow_add]
        ring
    _ ≤ B * (D * (1 + S x / 2)) ^ m * exp (-S x / 2) := by gcongr
    _ = B * D ^ m * ((1 + S x / 2) ^ m * exp (-S x / 2)) := by
        rw [mul_pow]
        ring
    _ ≤ _ := mul_le_mul_of_nonneg_left hex (by positivity)

end Gaussian
end TensorEngine.DyckTracking.PathJet
