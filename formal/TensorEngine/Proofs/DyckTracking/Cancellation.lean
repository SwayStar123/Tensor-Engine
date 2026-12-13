/- The population cross moment carries a path weight even for discontinuous gates. -/
import TensorEngine.Proofs.DyckTracking.Nondegenerate
import TensorEngine.Proofs.DyckTracking.Paths

open MeasureTheory ProbabilityTheory Real Filter Finset

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable GenX.NonSmooth VardimReal.Forward

variable {ι C : Type} {k d M p : ℕ} {V S l A : ℝ} {μ : ι → Measure (Row k)} {ν : ι → Measure (Row (k+1))}
variable {m : ι → Row k → ℝ} {s : ι → ℝ} {b : ι → ℕ → ℝ} {w : ℕ → ℝ}
variable {U : Usage C M} {N : ι → PosProfile C}

local notation "γ" => gaussianReal 0 1

/-- Uniform in the function and weights, including tests chosen separately for each profile. -/
def Cancellation (U : Usage C M) (N : ι → PosProfile C) (μ : ι → Measure (Row k)) : Prop :=
  ∀ p : ℕ, ∃ B : ℝ, 0 ≤ B ∧ ∀ i t, t < k → U.partners t = ∅ →
    ∀ A w (f : Row k → ℝ), Osc A p w f →
      |∫ u, eg u t * f u ∂μ i| ≤ B * A * budget U (N i) k t w

variable {f : Row (k+1) → ℝ}

private lemma first_kernel (hf : Osc A p w f) {s S : ℝ} (hs : 0 ≤ s) (hS : s ≤ S) (u : Row k) :
    |kernel 0 s (fun z => eg z k * f z) u| ≤
      A * w k * kernelCost 0 S (p+1) * (1 + ‖u‖)^(p+1) := by
  let g := fun x : Row k => fun y => y * (f (append x y) - f (append x 0))
  have hg (x y) : |g x y| ≤ A * w k * (1 + ‖x‖ + |y|)^(p+1) := by
    have ha : apart k (append x y) (append x 0) := by
      intro i hi
      cases i using Fin.lastCases with
      | last => exact absurd rfl hi
      | cast i => simp [append]
    have hn : ‖(append x y, append x 0)‖ ≤ ‖x‖ + |y| := by
      rw [Prod.norm_def]
      exact max_le (Limits.norm_snoc_le _ _) ((Limits.norm_snoc_le _ _).trans
        (add_le_add le_rfl (by simp)))
    unfold g
    rw [abs_mul, mul_comm, pow_succ, ← mul_assoc]
    refine mul_le_mul ((hf.osc k (by omega) _ _ ha).trans ?_) (by linarith [norm_nonneg x])
      (abs_nonneg _) (mul_nonneg (mul_nonneg hf.nonneg (hf.weights _)) (by positivity))
    rw [add_assoc]
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (add_le_add le_rfl hn) _)
      (mul_nonneg hf.nonneg (hf.weights _))
  have H := abs_smoothK_le hg (d := 1) le_rfl (V := 0) le_rfl (v := fun _ => (0 : ℝ))
    (fun _ => by simp) (a := 1) (B := 1) (by simp) hs hS u
  have hp := (polyBounded_eg (k := k+1) k).mul (show PolyBounded f from ⟨A,p,hf.growth⟩)
  have hi := fiber_integrable ((measurable_eg _ k).mul hf.meas) hp u 0 s
  simp only [Pi.mul_apply, append, zero_add, eg_snoc_last] at hi
  have hz : Integrable (fun z => s*z*f (append u 0)) γ :=
    (((memLp_id_gaussianReal' (μ := 0) (v := 1) 2 (by simp)).integrable (by norm_num)).const_mul s).mul_const _
  unfold append at hz
  have hzg : (∫ a : ℝ, s*a ∂γ) = 0 := by rw [integral_const_mul, integral_id_gaussianReal, mul_zero]
  simp only [smoothK, inner_apply, one_mul, zero_add, g, mul_sub, append, integral_sub hi hz,
    integral_mul_const, hzg, mul_zero, zero_mul, sub_zero] at H
  simpa only [kernel, append, Pi.zero_apply, zero_add, eg_snoc_last, kernelCost, mul_assoc] using H

variable [∀ i, IsProbabilityMeasure (μ i)]

lemma transition_cross (H : Transition μ ν V d l S b m s) (i : ι) {t : ℕ} (ht : t < k)
    (hf : Measurable f) (hg : PolyBounded f) :
    ∫ u, eg u t * f u ∂ν i = ∫ u, eg u t * kernel (m i) (s i) f u ∂μ i := by
  rw [H.integral i (f := fun u => eg u t * f u) ((measurable_eg _ t).mul hf) ((polyBounded_eg _).mul hg)]
  refine integral_congr_ae (ae_of_all _ fun u => ?_)
  have he (y) : eg (append u y) t = eg u t :=
    (eg_snoc_lt u y ⟨t,ht⟩).trans (eg_of_lt u ⟨t,ht⟩).symm
  simp only [kernel, he, integral_const_mul]

lemma cancel_step (H : Transition μ ν V d l S (fun i => transfer U (N i) k) m s)
    (hμ : RegularLaws μ) (hc : Cancellation U N μ) (h0 : U.partners k = ∅ → ∀ i, m i = 0) :
    Cancellation U N ν := by
  intro p
  obtain ⟨B,hB,hb⟩ := hc (d*(p+1))
  obtain ⟨D,hD,hd⟩ := hμ.moments (p+1)
  let c := kernelCost V S p + shiftCost V S l p * V
  refine ⟨|B*c| + |D * kernelCost 0 S (p+1)|, by positivity, fun i t ht hfirst A w f hf => ?_⟩
  have hn := hf.nonneg
  have hw := budget_nonneg U (N i) (k+1) t hf.weights
  rcases Nat.lt_succ_iff_lt_or_eq.mp ht with ht | he
  · rw [transition_cross H i ht hf.meas ⟨A,p,hf.growth⟩]
    refine (hb i t ht hfirst _ _ _ (kernel_osc (H.channel i) hf)).trans ?_
    rw [budget_step _ _ ht, ← mul_assoc B, mul_comm B A, mul_assoc A, mul_comm A]
    gcongr
    exact (le_abs_self _).trans (le_add_of_nonneg_right (abs_nonneg _))
  · subst t
    rw [H.integral i (f := fun u => eg u k * f u) ((measurable_eg _ k).mul hf.meas)
      ((polyBounded_eg _).mul ⟨A,p,hf.growth⟩), h0 hfirst i]
    have H' := H.channel i
    have hc' : 0 ≤ kernelCost 0 S (p+1) := by
      have := H'.scale.trans H'.high
      have := gauss_moment_nonneg (p+1)
      unfold kernelCost
      positivity
    have hk := hf.weights k
    refine abs_integral_le_integral_abs.trans ((integral_mono_of_nonneg
      (ae_of_all _ fun _ => abs_nonneg _) (((hμ.poly i) (p+1)).const_mul _)
      (ae_of_all _ (first_kernel hf H'.scale H'.high))).trans ?_)
    rw [integral_const_mul]
    refine (mul_le_mul_of_nonneg_left (hd i) (by positivity)).trans ?_
    rw [show A * w k * kernelCost 0 S (p+1) * D = D * kernelCost 0 S (p+1) * A * w k by ring]
    exact mul_le_mul (mul_le_mul_of_nonneg_right ((le_abs_self _).trans
      (le_add_of_nonneg_left (abs_nonneg _))) hn) (budget_last _ _ _ hf.weights) hk (by positivity)

end TensorEngine.DyckTracking
