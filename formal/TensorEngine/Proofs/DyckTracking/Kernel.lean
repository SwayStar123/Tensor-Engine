/- P479 Lemma 2: one backward Gaussian transition propagates coordinate oscillations, not Lipschitz constants. -/
import Mathlib.Algebra.Order.Star.Real
import TensorEngine.Proofs.BorelFeedback.Envelope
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

/-- A positive noise scale separated from zero, or a deleted coordinate. -/
structure Channel (V : ℝ) (d : ℕ) (l S : ℝ) (b : ℕ → ℝ) (m : Row k → ℝ) (s : ℝ) : Prop
    extends Osc V d b m where
  degree : 1 ≤ d
  low : 0 < l
  high : s ≤ S
  branch : l ≤ s ∨ (s = 0 ∧ m = 0)

def append (u : Row k) (y : ℝ) : Row (k+1) := Fin.snoc (α := fun _ => ℝ) u y

def kernel (m : Row k → ℝ) (s : ℝ) (f : Row (k+1) → ℝ) (u : Row k) : ℝ :=
  ∫ z, f (append u (m u + s*z)) ∂gaussianReal 0 1

variable {f : Row (k+1) → ℝ}

lemma kernel_meas (hm : Measurable m) (s : ℝ) (hf : Measurable f) : Measurable (kernel m s f) :=
  by
    have H := measurable_smoothK (f := fun u y => f (append u y)) (hf.comp (measurable_snoc _)) hm 1 s
    unfold smoothK at H
    unfold kernel
    simpa only [inner_apply, one_mul] using H

lemma Channel.scale (h : Channel V d l S b m s) : 0 ≤ s :=
  h.branch.elim (fun h' => h.low.le.trans h') (fun h' => h'.1.ge)

lemma Channel.relax {V' l' S' : ℝ} (h : Channel V d l S b m s) (hV : V ≤ V') (hl0 : 0 < l') (hl : l' ≤ l)
    (hS : S ≤ S') : Channel V' d l' S' b m s where
  toOsc := h.toOsc.relax hV
  degree := h.degree
  low := hl0
  high := h.high.trans hS
  branch := h.branch.imp hl.trans id

lemma gauss_moment_nonneg (p : ℕ) : 0 ≤ gaussAbsMoment p := integral_nonneg fun _ => by positivity

def kernelCost (V S : ℝ) (p : ℕ) : ℝ := (1 + V + S)^p * gaussAbsMoment p

lemma growth_append (hA : 0 ≤ A) (hf : ∀ u, |f u| ≤ A * (1 + ‖u‖)^p) (u : Row k) (y : ℝ) :
    |f (append u y)| ≤ A * (1 + ‖u‖ + |y|)^p := by
  refine (hf _).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ?_ _) hA)
  rw [add_assoc]
  exact add_le_add le_rfl (Limits.norm_snoc_le _ _)

lemma Channel.growth_kernel (h : Channel V d l S b m s) (hA : 0 ≤ A)
    (hf : ∀ u, |f u| ≤ A * (1 + ‖u‖)^p) (u : Row k) :
    |kernel m s f u| ≤ A * kernelCost V S p * (1 + ‖u‖)^(d*p) := by
  have H := abs_smoothK_le (f := fun u y => f (append u y)) (v := m) (growth_append hA hf)
    h.degree h.nonneg (fun x => (norm_eq_abs _).trans_le (h.growth x))
    (a := 1) (B := 1) (by simp) h.scale h.high u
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

private lemma snoc_pair (u v : Row k) {y z : ℝ} (hz : |z| ≤ |y|) :
    ‖(append u y, append v z)‖ ≤ ‖(u,v)‖ + |y| := by
  rw [Prod.norm_def, Prod.norm_def]
  exact max_le ((Limits.norm_snoc_le _ _).trans (add_le_add (le_max_left _ _) le_rfl))
    ((Limits.norm_snoc_le _ _).trans (add_le_add (le_max_right _ _) hz))

variable (h : Channel V d l S b m s) (hf : Osc A p w f)
include h hf

omit h hf in
def pairDiff (f : Row (k+1) → ℝ) (j : ℕ) (x : Row k × Row k) (y : ℝ) :=
  if apart j x.1 x.2 then f (append x.1 y) - f (append x.2 y) else 0

omit h in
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

private lemma direct_change {j : ℕ} (hj : j < k) {u v : Row k} (hu : apart j u v) :
    |kernel m s f u - ∫ z, f (append v (m u + s*z)) ∂gaussianReal 0 1| ≤
      A * w j * kernelCost V S p * (1 + ‖(u,v)‖)^(d*p) := by
  have hv (x : Row k × Row k) : ‖m x.1‖ ≤ V * (1 + ‖x‖)^d := by
    rw [norm_eq_abs]
    exact (h.growth _).trans (mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by positivity) (add_le_add le_rfl (le_max_left _ _)) _) h.nonneg)
  have H := abs_smoothK_le (v := fun x => m x.1) (hf.pair_bound hj) h.degree h.nonneg hv
    (a := 1) (B := 1) (by simp) h.scale h.high (u,v)
  have hp : PolyBounded f := ⟨A,p,hf.growth⟩
  rw [kernel, ← integral_sub (fiber_integrable hf.meas hp _ _ _) (fiber_integrable hf.meas hp _ _ _)]
  simpa only [smoothK, inner_apply, pairDiff, ite_eq_left hu, one_mul, kernelCost, mul_assoc] using H

omit h hf in
def shiftCost (V S l : ℝ) (p : ℕ) : ℝ := (1 + V + S)^p * 2 * gaussAbsMoment (p+2) / l

/-- The Osc constant of a kernel image relative to that of the test. -/
def stepCost (V S l : ℝ) (p : ℕ) := kernelCost V S p + shiftCost V S l p * V

omit h hf in
lemma stepCost_nonneg {V S l : ℝ} (hv : 0 ≤ V) (hs : 0 ≤ S) (hl : 0 < l) (p : ℕ) :
    0 ≤ stepCost V S l p := by
  have := gauss_moment_nonneg p
  have := gauss_moment_nonneg (p+2)
  unfold stepCost kernelCost shiftCost
  positivity

lemma shift_change {j : ℕ} (hj : j < k) {u v : Row k} (hu : apart j u v) :
    |(∫ z, f (append v (m u + s*z)) ∂gaussianReal 0 1) - kernel m s f v| ≤
      A * w k * shiftCost V S l p * (1 + ‖(u,v)‖)^(d*(p+1)) * (V * b j) := by
  have hn := mul_nonneg hf.nonneg (hf.weights k)
  have hc : 0 ≤ shiftCost V S l p := by
    have := h.nonneg
    have := h.scale.trans h.high
    have := h.low
    have := gauss_moment_nonneg (p+2)
    unfold shiftCost
    positivity
  rcases h.branch with hs | ⟨_, hm⟩
  case inr =>
    simp only [kernel, hm, Pi.zero_apply, sub_self, abs_zero]
    exact mul_nonneg (mul_nonneg (mul_nonneg hn hc) (by positivity)) (mul_nonneg h.nonneg (h.weights _))
  let g := fun x : Row k × Row k => fun y => f (append x.2 y) - f (append x.2 0)
  have hg (x : Row k × Row k) (y) : |g x y| ≤ A * w k * (1 + ‖x‖ + |y|)^p := by
    have ha : apart k (append x.2 y) (append x.2 0) := by
      intro i hi
      cases i using Fin.lastCases with
      | last => exact absurd rfl hi
      | cast i => simp [append]
    refine (hf.osc k (by omega) _ _ ha).trans
      (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ?_ _) hn)
    rw [add_assoc]
    refine add_le_add le_rfl ((snoc_pair _ _ (by simp : |(0 : ℝ)| ≤ |y|)).trans ?_)
    simp only [Prod.norm_def, max_self]
    exact add_le_add (le_max_right _ _) le_rfl
  have hgm (x) : Measurable (g x) :=
    (hf.meas.comp ((measurable_snoc _).comp (measurable_const.prodMk measurable_id))).sub_const _
  let T := (1 + ‖(u,v)‖)^d
  have ht : 0 < T := by
    unfold T
    positivity
  have ha (z : Row k) (hz : ‖z‖ ≤ ‖(u,v)‖) : ‖m z / T‖ ≤ V := by
    rw [norm_eq_abs, abs_div, abs_of_pos ht, div_le_iff₀ ht]
    exact (h.growth z).trans (mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by positivity) (add_le_add le_rfl hz) _) h.nonneg)
  have H := abs_smoothK_sub_le hg hgm h.degree zero_le_one
    (v := fun x => (1 + ‖x‖)^d) (fun x => by rw [norm_eq_abs, abs_of_nonneg (by positivity), one_mul])
    (ha u (le_max_left _ _)) (ha v (le_max_right _ _)) h.low hs h.high hs h.high (u,v)
  have hdiff : ‖m u / T - m v / T‖ ≤ V * b j := by
    rw [norm_eq_abs, ← sub_div, abs_div, abs_of_pos ht, div_le_iff₀ ht]
    exact h.osc j hj u v hu
  have hEq (z) :
      smoothK g (fun x => (1 + ‖x‖)^d) (m z / T) s (u,v) =
        (∫ y, f (append v (m z + s*y)) ∂gaussianReal 0 1) - f (append v 0) := by
    unfold smoothK
    dsimp only
    rw [inner_apply, show (1 + ‖(u,v)‖)^d = T from rfl, div_mul_cancel₀ _ ht.ne']
    unfold g
    rw [integral_sub (fiber_integrable hf.meas ⟨A,p,hf.growth⟩ _ _ _) (integrable_const _)]
    simp
  rw [hEq, hEq, sub_sub_sub_cancel_right, sub_self, abs_zero, add_zero, mul_one] at H
  refine H.trans ?_
  have hN := mul_nonneg (mul_nonneg hn hc) (pow_nonneg (by positivity : 0 ≤ 1 + ‖(u,v)‖) (d*(p+1)))
  refine le_trans ?_ (mul_le_mul_of_nonneg_left hdiff hN)
  unfold shiftCost
  exact le_of_eq (by ring)

/-- Deleting the last coordinate transports its weight only along actual mean dependencies. -/
theorem kernel_osc :
    Osc (A * stepCost V S l p) (d*(p+1))
      (fun j => w j + b j * w k) (kernel m s f) := by
  have hv := h.nonneg
  have hs := h.scale.trans h.high
  have hl := h.low
  have ha := hf.nonneg
  have hc : 0 ≤ kernelCost V S p := by
    have := gauss_moment_nonneg p
    unfold kernelCost
    positivity
  have ht : 0 ≤ shiftCost V S l p := by
    have := gauss_moment_nonneg (p+2)
    unfold shiftCost
    positivity
  unfold stepCost
  refine ⟨kernel_meas h.meas _ hf.meas, by positivity, fun i =>
    add_nonneg (hf.weights i) (mul_nonneg (h.weights i) (hf.weights k)), fun u => ?_, fun j hj u v hu => ?_⟩
  · refine (h.growth_kernel ha hf.growth u).trans ?_
    gcongr
    · exact le_add_of_nonneg_right (by positivity)
    · simp
    · omega
  have hw := hf.weights j
  have hk := hf.weights k
  have hb := h.weights j
  have h1 := direct_change h hf hj hu
  have h2 := shift_change h hf hj hu
  refine (abs_sub_le _ _ _).trans ((add_le_add h1 h2).trans ?_)
  have hm := pow_le_pow_right₀ (show 1 ≤ 1 + ‖(u,v)‖ by simp) (Nat.mul_le_mul_left d (Nat.le_succ p))
  refine (add_le_add (mul_le_mul_of_nonneg_left hm (by positivity)) le_rfl).trans ?_
  rw [show ∀ x y z a b c B : ℝ, x * y * z * c + x * a * b * c * (V * B) =
    x * (z*y + b*V*B*a) * c by
      intros
      ring]
  rw [mul_assoc A (_ + _) (_ + _)]
  apply mul_le_mul_of_nonneg_right _ (by positivity)
  apply mul_le_mul_of_nonneg_left _ ha
  nlinarith [mul_nonneg (mul_nonneg ht hv) hw, mul_nonneg hc (mul_nonneg hb hk)]

end TensorEngine.DyckTracking
