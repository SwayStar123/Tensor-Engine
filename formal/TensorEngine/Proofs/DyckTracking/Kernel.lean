/- P479 Lemma 2: one backward Gaussian transition propagates coordinate oscillations, not Lipschitz constants; the
regular laws and the cost of the kernel. -/
import Mathlib.Algebra.Order.Star.Real
import TensorEngine.Proofs.BorelFeedback.Envelope
import TensorEngine.Proofs.DyckTracking.Control
import TensorEngine.Proofs.Programs.Measurable.Moments
import TensorEngine.Proofs.Programs.Measurable.Smoothing

open MeasureTheory ProbabilityTheory Real Filter
open scoped RealInnerProductSpace Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback Programs.Measurable

variable {k p d : ℕ} {A V S l s : ℝ} {w b : ℕ → ℝ} {m : Row k → ℝ}

def apart (j : ℕ) (u v : Row k) : Prop := ∀ i : Fin k, i.val ≠ j → u i = v i

/-- Coordinate oscillations, measured using the larger of the two row norms. -/
structure Osc (A : ℝ) (p : ℕ) (w : ℕ → ℝ) (f : Row k → ℝ) : Prop where
  meas : Measurable f
  nonneg : 0 ≤ A
  weights : ∀ i, 0 ≤ w i
  growth : ∀ u, |f u| ≤ A * (1 + ‖u‖)^p
  osc : ∀ j < k, ∀ u v, apart j u v →
    |f u - f v| ≤ A * w j * (1 + ‖(u,v)‖)^p

lemma Osc.relax {A' : ℝ} (h : Osc A p w f) (hA : A ≤ A') : Osc A' p w f where
  meas := h.meas
  nonneg := h.nonneg.trans hA
  weights := h.weights
  growth u := (h.growth u).trans (mul_le_mul_of_nonneg_right hA (by positivity))
  osc j hj u v huv := (h.osc j hj u v huv).trans
    (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hA (h.weights j)) (by positivity))

lemma Osc.lift_degree {p q : ℕ} {w : ℕ → ℝ} {f : Row k → ℝ} (h : Osc A p w f) (hpq : p ≤ q) : Osc A q w f where
  meas := h.meas
  nonneg := h.nonneg
  weights := h.weights
  growth u := (h.growth u).trans (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (one_le_one_add_norm u) hpq) h.nonneg)
  osc j hj u v huv := (h.osc j hj u v huv).trans (mul_le_mul_of_nonneg_left (pow_le_pow_right₀
    (le_add_of_nonneg_right (norm_nonneg _)) hpq) (mul_nonneg h.nonneg (h.weights j)))

open Finset in
/-- A weighted sum of oscillations oscillates with the weighted sum of the weights. -/
lemma Osc.weighted_sum {κ : Type} (S : Finset κ) {c : κ → ℝ} {f : κ → Row k → ℝ} {w : κ → ℕ → ℝ} (hA : 0 ≤ A)
    (hf : ∀ i ∈ S, Osc A d (w i) (f i)) :
    Osc (A * (1 + ∑ i ∈ S, |c i|)) d (fun j => ∑ i ∈ S, |c i| * w i j) fun z => ∑ i ∈ S, c i * f i z where
  meas := Finset.measurable_sum _ fun i hi => measurable_const.mul (hf i hi).meas
  nonneg := by positivity
  weights j := sum_nonneg fun i hi => mul_nonneg (abs_nonneg _) ((hf i hi).weights j)
  growth u := by
    refine (abs_sum_le_sum_abs _ _).trans ?_
    calc ∑ i ∈ S, |c i * f i u| ≤ ∑ i ∈ S, |c i| * (A * (1 + ‖u‖) ^ d) :=
          sum_le_sum fun i hi => by
            rw [abs_mul]
            exact mul_le_mul_of_nonneg_left ((hf i hi).growth u) (abs_nonneg _)
      _ ≤ A * (1 + ∑ i ∈ S, |c i|) * (1 + ‖u‖) ^ d := by
          rw [← sum_mul, mul_comm A, ← mul_assoc]
          have : 0 ≤ (∑ i ∈ S, |c i|) * A := mul_nonneg (sum_nonneg fun _ _ => abs_nonneg _) hA
          have := mul_nonneg (mul_nonneg hA (pow_nonneg (by positivity : (0 : ℝ) ≤ 1 + ‖u‖) d)) zero_le_one
          nlinarith [pow_nonneg (by positivity : (0 : ℝ) ≤ 1 + ‖u‖) d, mul_nonneg hA
            (pow_nonneg (by positivity : (0 : ℝ) ≤ 1 + ‖u‖) d)]
  osc j hj u v huv := by
    rw [← sum_sub_distrib]
    refine (abs_sum_le_sum_abs _ _).trans ?_
    have hX : 0 ≤ (1 + ‖(u, v)‖) ^ d := by positivity
    calc ∑ i ∈ S, |c i * f i u - c i * f i v| ≤ ∑ i ∈ S, |c i| * (A * w i j * (1 + ‖(u, v)‖) ^ d) :=
          sum_le_sum fun i hi => by
            rw [← mul_sub, abs_mul]
            exact mul_le_mul_of_nonneg_left ((hf i hi).osc j hj u v huv) (abs_nonneg _)
      _ = A * (∑ i ∈ S, |c i| * w i j) * (1 + ‖(u, v)‖) ^ d := by
          rw [mul_sum, sum_mul]
          exact sum_congr rfl fun i _ => by ring
      _ ≤ A * (1 + ∑ i ∈ S, |c i|) * (∑ i ∈ S, |c i| * w i j) * (1 + ‖(u, v)‖) ^ d := by
          have hw : 0 ≤ ∑ i ∈ S, |c i| * w i j := sum_nonneg fun i hi => mul_nonneg (abs_nonneg _) ((hf i hi).weights j)
          have hs : 0 ≤ ∑ i ∈ S, |c i| := sum_nonneg fun _ _ => abs_nonneg _
          have : 0 ≤ A * (∑ i ∈ S, |c i| * w i j) * (1 + ‖(u, v)‖) ^ d := by positivity
          nlinarith [mul_nonneg this hs]
      _ = _ := by ring

def append (u : Row k) (y : ℝ) : Row (k+1) := Fin.snoc (α := fun _ => ℝ) u y

def kernel (m : Row k → ℝ) (s : ℝ) (f : Row (k+1) → ℝ) (u : Row k) : ℝ :=
  ∫ z, f (append u (m u + s*z)) ∂gaussianReal 0 1

variable {f : Row (k+1) → ℝ}

lemma kernel_meas (hm : Measurable m) (s : ℝ) (hf : Measurable f) : Measurable (kernel m s f) := by
  have H := measurable_smoothK (f := fun u y => f (append u y)) (hf.comp (measurable_snoc _)) hm 1 s
  unfold smoothK at H
  unfold kernel
  simpa only [inner_apply, one_mul] using H

def kernelCost (V S : ℝ) (p : ℕ) : ℝ := (1 + V + S)^p * gaussAbsMoment p

/-- The map `(u, z) ↦ (u, m u + s z)` from the row and a standard normal coordinate to the longer row. -/
def extend (m : Row k → ℝ) (s : ℝ) (z : Row k × ℝ) := append z.1 (m z.1 + s*z.2)

lemma ctl_kernelCost {ι : Type} {ρ V S : ι → ℝ} (h1 : ∀ i, 1 ≤ ρ i) (hV : Ctl ρ V) (hS : Ctl ρ S) (p : ℕ) :
    Ctl ρ fun i => kernelCost (V i) (S i) p :=
  (((Ctl.const ρ 1).add h1 hV).add h1 hS |>.pow h1 p).mul h1 (Ctl.const ρ (gaussAbsMoment p))

/-- Polynomial integrability, moments controlled by the size, and one null-set class. -/
structure RegularLaws {ι : Type} (ρ : ι → ℝ) (μ : ι → Measure (Row k)) : Prop where
  poly : ∀ i, PolyMoments (μ i)
  moments : ∀ p : ℕ, Ctl ρ fun i => ∫ u, (1 + ‖u‖)^p ∂μ i
  equiv : ∀ i j, μ i ≪ μ j

lemma growth_append (hA : 0 ≤ A) (hf : ∀ u, |f u| ≤ A * (1 + ‖u‖)^p) (u : Row k) (y : ℝ) :
    |f (append u y)| ≤ A * (1 + ‖u‖ + |y|)^p := by
  refine (hf _).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ?_ _) hA)
  rw [add_assoc]
  exact add_le_add le_rfl (Limits.norm_snoc_le _ _)

/-- A kernel step with scale in `[0, S]` keeps polynomial growth, with constants controlled by `V` and `S`. -/
lemma Osc.growth_kernel (h : Osc V d b m) (hd : 1 ≤ d)
    (hs : 0 ≤ s) (hS : s ≤ S) (hA : 0 ≤ A) (hf : ∀ u, |f u| ≤ A * (1 + ‖u‖)^p) (u : Row k) :
    |kernel m s f u| ≤ A * kernelCost V S p * (1 + ‖u‖)^(d*p) := by
  have H := abs_smoothK_le (f := fun u y => f (append u y)) (v := m) (growth_append hA hf)
    hd h.nonneg (fun x => (norm_eq_abs _).trans_le (h.growth x))
    (a := 1) (B := 1) (by simp) hs hS u
  simpa only [smoothK, inner_apply, kernel, one_mul, kernelCost, mul_assoc] using H

lemma fiber_integrable (hf : Measurable f) (hg : PolyBounded f) (u : Row k) (a s : ℝ) :
    Integrable (fun z => f (append u (a + s*z))) (gaussianReal 0 1) := by
  obtain ⟨A, hA, p, hb⟩ := hg.exists_nonneg
  have H := abs_smoothing_integrand_le (f := fun u y => f (append u y)) (v := fun _ => a)
    (growth_append hA hb) (d := 1) le_rfl (norm_nonneg a)
    (fun u => by simp [mul_add, mul_nonneg (abs_nonneg a) (norm_nonneg u)])
    (a := 1) (B := 1) (by simp) (s := |s|) (abs_nonneg _) le_rfl u
  have hm : Measurable fun z => f (append u (a+s*z)) :=
    hf.comp ((measurable_snoc _).comp (measurable_const.prodMk (by fun_prop)))
  refine ((Limits.integrable_one_add_abs_pow p 1).const_mul
    (A * (1 + 1 * ‖a‖ + |s|)^p * (1 + ‖u‖)^(1*p))).mono' hm.aestronglyMeasurable ?_
  refine Eventually.of_forall fun z => ?_
  rw [norm_eq_abs]
  by_cases hs : 0 ≤ s
  · simpa only [inner_apply, one_mul, abs_of_nonneg hs] using H z
  · simpa only [inner_apply, one_mul, abs_of_neg (not_le.mp hs), neg_mul_neg, abs_neg] using H (-z)

lemma snoc_pair (u v : Row k) {y z : ℝ} (hz : |z| ≤ |y|) :
    ‖(append u y, append v z)‖ ≤ ‖(u,v)‖ + |y| := by
  rw [Prod.norm_def, Prod.norm_def]
  exact max_le ((Limits.norm_snoc_le _ _).trans (add_le_add (le_max_left _ _) le_rfl))
    ((Limits.norm_snoc_le _ _).trans (add_le_add (le_max_right _ _) hz))

variable (hf : Osc A p w f)
include hf

omit hf in
def pairDiff (f : Row (k+1) → ℝ) (j : ℕ) (x : Row k × Row k) (y : ℝ) :=
  if apart j x.1 x.2 then f (append x.1 y) - f (append x.2 y) else 0

lemma Osc.pair_bound {j : ℕ} (hj : j < k) (x : Row k × Row k) (y : ℝ) :
    |pairDiff f j x y| ≤ A * w j * (1 + ‖x‖ + |y|)^p := by
    have hn := mul_nonneg hf.nonneg (hf.weights j)
    unfold pairDiff
    split_ifs with hx
    · have ha : apart j (append x.1 y) (append x.2 y) := by
        intro i hi
        cases i using Fin.lastCases with
        | last => simp [append]
        | cast i => simpa [append] using hx i hi
      refine (hf.osc j (by omega) _ _ ha).trans
        (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ?_ _) hn)
      rw [add_assoc]
      exact add_le_add le_rfl (snoc_pair _ _ le_rfl)
    · rw [abs_zero]
      positivity

end TensorEngine.DyckTracking
