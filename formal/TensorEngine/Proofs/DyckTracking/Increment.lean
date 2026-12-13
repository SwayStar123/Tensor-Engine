/- A kernel increment from zero mean. The direct changes see the parameter distance, while a changed
   input mean sees the small coefficient itself. -/
import TensorEngine.Proofs.DyckTracking.Kernel

open MeasureTheory ProbabilityTheory Real Filter
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback Programs.Measurable

variable {k p d : ℕ} {A V B D l s s' S δ a : ℝ} {w r : ℕ → ℝ} {X : Row k → ℝ} {f : Row (k+1) → ℝ}

lemma scaled_channel (hx : Osc V d r X) (hd : 1 ≤ d) (hl : 0 < l) (hs : l ≤ s) (hu : s ≤ S)
    (hB : 0 ≤ B) (ha : |a| ≤ B) (hD : 0 ≤ D) (hD' : |a| ≤ B*D) :
    Channel (B*V) d l S (fun j => D * r j) (fun u => a * X u) s := by
  have hv := hx.nonneg
  refine ⟨⟨measurable_const.mul hx.meas,by positivity,fun j => mul_nonneg hD (hx.weights _),
    fun u => ?_,fun j hj u v huv => ?_⟩,hd,hl,hu,.inl hs⟩
  · rw [abs_mul,mul_assoc]
    exact mul_le_mul ha (hx.growth _) (abs_nonneg _) hB
  · rw [← mul_sub,abs_mul]
    exact (mul_le_mul hD' (hx.osc j hj u v huv) (abs_nonneg _) (by positivity)).trans_eq (by ring)

def directCost (B V S l : ℝ) (p : ℕ) :=
  (1 + B*V + S)^p * (V+1) * gaussAbsMoment (p+2) / l * (2*B)

def incCost (B V S l : ℝ) (p : ℕ) := directCost B V S l p + shiftCost (B*V) S l p * (B*V)

lemma inc_nonneg (hB : 1 ≤ B) (hv : 0 ≤ V) (hl : 0 < l) (hu : 0 ≤ S) (p : ℕ) :
    0 ≤ incCost B V S l p := by
  have := gauss_moment_nonneg (p+2)
  have := zero_le_one.trans hB
  unfold incCost directCost shiftCost
  positivity

private lemma direct_gap {E : Type} [NormedAddCommGroup E] {m : E → ℝ} {g : E → ℝ → ℝ}
    (hm : ∀ u, |m u| ≤ V * (1+‖u‖)^d) (hd : 1 ≤ d) (hv : 0 ≤ V)
    (hA : 0 ≤ A) (hg : ∀ u y, |g u y| ≤ A * (1+‖u‖+|y|)^p) (hgm : ∀ u, Measurable (g u))
    (hl : 0 < l) (hs : l ≤ s) (hu : s ≤ S) (hs' : l ≤ s') (hu' : s' ≤ S)
    (ha : |a| ≤ B) (he : |a| + |s-s'| ≤ 2*B*δ) (u : E) :
    |(∫ z, g u (a * m u + s*z) ∂gaussianReal 0 1) - ∫ z, g u (0 + s'*z) ∂gaussianReal 0 1| ≤
      A * directCost B V S l p * δ * (1+‖u‖)^(d*(p+1)) := by
  have hB := (abs_nonneg _).trans ha
  have h := abs_smoothK_sub_le hg hgm hd hv (v := m) (fun x => (norm_eq_abs _).trans_le (hm _))
    (a := a) ((norm_eq_abs _).trans_le ha) (a' := 0) (by simpa using hB) hl hs hu hs' hu' u
  have := (hl.le.trans hs).trans hu
  have := gauss_moment_nonneg (p+2)
  simp only [smoothK,inner_apply,zero_mul,sub_zero,norm_eq_abs] at h
  refine h.trans ((mul_le_mul_of_nonneg_left he (by positivity)).trans_eq ?_)
  unfold directCost
  ring

def increment (X : Row k → ℝ) (a s s' : ℝ) (f : Row (k+1) → ℝ) (u : Row k) :=
  kernel (fun z => a*X z) s f u - kernel 0 s' f u

theorem increment_osc (hx : Osc V d r X) (hf : Osc A p w f) (hd : 1 ≤ d)
    (hl : 0 < l) (hs : l ≤ s) (hu : s ≤ S) (hs' : l ≤ s') (hu' : s' ≤ S)
    (hB : 1 ≤ B) (hD : 0 ≤ D) (hD' : D ≤ B) (hδ : 0 ≤ δ) (hδ' : δ ≤ 1)
    (ha : |a| ≤ δ * D) (he : |s-s'| ≤ B * δ) :
    Osc (A * incCost B V S l p * δ) (d*(p+1)) (fun j => w j + D*r j*w k) (increment X a s s' f) := by
  have ha' := ha.trans (mul_le_mul_of_nonneg_left hD' hδ)
  have haB := ha'.trans (mul_le_of_le_one_left (zero_le_one.trans hB) hδ')
  have hgap : |a| + |s-s'| ≤ 2*B*δ := by linarith
  have hv := hx.nonneg
  have hA := hf.nonneg
  have hB₀ := zero_le_one.trans hB
  have hS := (hl.le.trans hs).trans hu
  have hg := gauss_moment_nonneg (p+2)
  have h1 : 0 ≤ directCost B V S l p := by
    unfold directCost
    positivity
  have h2 : 0 ≤ shiftCost (B*V) S l p := by
    unfold shiftCost
    positivity
  have hc := inc_nonneg hB hv hl hS p
  have hch := scaled_channel hx hd hl hs hu hB₀ haB (mul_nonneg hδ hD)
    (ha.trans (le_mul_of_one_le_left (by positivity) hB))
  refine ⟨(kernel_meas hch.meas s hf.meas).sub (kernel_meas measurable_const s' hf.meas),
    by positivity,fun i => add_nonneg (hf.weights i) (mul_nonneg (mul_nonneg hD (hx.weights _)) (hf.weights _)),
    fun u => ?_,fun j hj u v huv => ?_⟩
  · refine (direct_gap hx.growth hd hv hA (g := fun u y => f (append u y)) (growth_append hA hf.growth)
      (fun z => hf.meas.comp ((measurable_snoc _).comp (measurable_const.prodMk measurable_id)))
      hl hs hu hs' hu' haB hgap u).trans ?_
    exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left (le_add_of_nonneg_right (by positivity)) hA) hδ) (by positivity)
  have hw := hf.weights j
  have hk := hf.weights k
  have hr := hx.weights j
  have hm (x : Row k × Row k) : |X x.1| ≤ V * (1 + ‖x‖)^d :=
    (hx.growth _).trans (mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by positivity) (add_le_add le_rfl (le_max_left _ _)) _) hv)
  have hgm (x) : Measurable (pairDiff f j x) := by
    unfold pairDiff
    by_cases h : apart j x.1 x.2
    · simp only [ite_eq_left h]
      exact (hf.meas.comp ((measurable_snoc _).comp (measurable_const.prodMk measurable_id))).sub
        (hf.meas.comp ((measurable_snoc _).comp (measurable_const.prodMk measurable_id)))
    · simp only [ite_eq_right h]
      exact measurable_const
  have H := direct_gap (m := fun x => X x.1) hm hd hv (mul_nonneg hA hw) (hf.pair_bound hj) hgm
    hl hs hu hs' hu' haB hgap (u,v)
  have hp : PolyBounded f := ⟨_,_,hf.growth⟩
  simp only [pairDiff,ite_eq_left huv] at H
  rw [integral_sub (fiber_integrable hf.meas hp _ _ _) (fiber_integrable hf.meas hp _ _ _),
    integral_sub (fiber_integrable hf.meas hp _ _ _) (fiber_integrable hf.meas hp _ _ _)] at H
  have hh := shift_change hch hf hj huv
  refine le_trans (le_of_eq ?_) ((abs_add_le _ _).trans ((add_le_add H hh).trans ?_))
  · unfold increment kernel
    simp only [Pi.zero_apply]
    congr 1
    ring
  · apply le_of_sub_nonneg
    unfold incCost
    ring_nf
    positivity

end TensorEngine.DyckTracking
