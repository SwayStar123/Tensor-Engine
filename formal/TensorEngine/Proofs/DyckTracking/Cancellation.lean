/- The population cross moment carries a path weight even for discontinuous gates. -/
import TensorEngine.Proofs.DyckTracking.Regular
import TensorEngine.Proofs.DyckTracking.Paths

open MeasureTheory ProbabilityTheory Real Filter Finset

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable GenX.NonSmooth VardimReal.Forward

variable {ι C : Type} {k d M p : ℕ} {A : ℝ} {ρ V S l : ι → ℝ} {μ : ι → Measure (Row k)}
  {ν : ι → Measure (Row (k+1))}
variable {m : ι → Row k → ℝ} {s : ι → ℝ} {b : ι → ℕ → ℝ} {w : ℕ → ℝ}
variable {U : Usage C M} {N : ι → PosProfile C}

local notation "γ" => gaussianReal 0 1

/-- Uniform in the function and weights, including tests chosen separately for each profile. -/
def Cancellation (U : Usage C M) (N : ι → PosProfile C) (ρ : ι → ℝ) (μ : ι → Measure (Row k)) : Prop :=
  ∀ p : ℕ, ∃ (B : ℝ) (c : ℕ), 0 ≤ B ∧ ∀ i t, t < k → U.partners t = ∅ →
    ∀ A w (f : Row k → ℝ), Osc A p w f →
      |∫ u, eg u t * f u ∂μ i| ≤ B * ρ i ^ c * A * budget U (N i) k t w

variable {f : Row (k+1) → ℝ}

private lemma first_kernel {s S : ℝ} (hf : Osc A p w f) (hs : 0 ≤ s) (hS : s ≤ S) (u : Row k) :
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

lemma transition_cross (H : Transition μ ν d V l S b m s) (i : ι) {t : ℕ} (ht : t < k)
    (hf : Measurable f) (hg : PolyBounded f) :
    ∫ u, eg u t * f u ∂ν i = ∫ u, eg u t * kernel (m i) (s i) f u ∂μ i := by
  rw [H.integral i (f := fun u => eg u t * f u) ((measurable_eg _ t).mul hf) ((polyBounded_eg _).mul hg)]
  refine integral_congr_ae (ae_of_all _ fun u => ?_)
  have he (y) : eg (append u y) t = eg u t :=
    (eg_snoc_lt u y ⟨t,ht⟩).trans (eg_of_lt u ⟨t,ht⟩).symm
  simp only [kernel, he, integral_const_mul]

lemma cancel_step (H : Transition μ ν d V l S (fun i => transfer U (N i) k) m s)
    (h1 : ∀ i, 1 ≤ ρ i) (hV : Ctl ρ V) (hS : Ctl ρ S) (hl : Ctl ρ fun i => (l i)⁻¹)
    (hμ : RegularLaws ρ μ) (hc : Cancellation U N ρ μ) (h0 : U.partners k = ∅ → ∀ i, m i = 0) :
    Cancellation U N ρ ν := by
  intro p
  obtain ⟨B,c,hB,hb⟩ := hc (d*(p+1))
  obtain ⟨D,e,hD,hd⟩ := hμ.moments (p+1)
  have hρ i : 0 ≤ ρ i := zero_le_one.trans (h1 i)
  have hq : Ctl ρ fun i => B * ρ i ^ c * stepCost (V i) (S i) (l i) p +
      D * ρ i ^ e * kernelCost 0 (S i) (p+1) :=
    (((Ctl.const ρ B).mul h1 ((Ctl.size ρ hρ).pow h1 c)).mul h1 (ctl_stepCost h1 hV hS hl p)).add h1
      (((Ctl.const ρ D).mul h1 ((Ctl.size ρ hρ).pow h1 e)).mul h1
        (ctl_kernelCost (V := fun _ => (0 : ℝ)) h1 (Ctl.const ρ 0) hS (p+1)))
  obtain ⟨B',c',hB',hq'⟩ := hq
  refine ⟨B',c',hB',fun i t ht hfirst A w f hf => ?_⟩
  have hn := hf.nonneg
  have hw := budget_nonneg U (N i) (k+1) t hf.weights
  have H' := H.channel i
  have hsc := stepCost_nonneg H'.nonneg (H'.scale.trans H'.high) H'.low p
  have hkc : 0 ≤ kernelCost 0 (S i) (p+1) := by
    have := H'.scale.trans H'.high
    have := gauss_moment_nonneg (p+1)
    unfold kernelCost
    positivity
  have hρc : 0 ≤ B * ρ i ^ c := by have := hρ i; positivity
  have hρe : 0 ≤ D * ρ i ^ e := by have := hρ i; positivity
  suffices H₀ : |∫ u, eg u t * f u ∂ν i| ≤
      (B * ρ i ^ c * stepCost (V i) (S i) (l i) p + D * ρ i ^ e * kernelCost 0 (S i) (p+1)) * A * budget U (N i) (k+1) t w by
    refine H₀.trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right
      ((le_abs_self _).trans (hq' i)) hn) hw)
  rcases Nat.lt_succ_iff_lt_or_eq.mp ht with ht | he
  · rw [transition_cross H i ht hf.meas ⟨A,p,hf.growth⟩]
    refine (hb i t ht hfirst _ _ _ (kernel_osc H' hf)).trans ?_
    rw [budget_step _ _ ht]
    have := mul_nonneg (mul_nonneg hρe hkc) (mul_nonneg hn hw)
    nlinarith [this]
  · subst t
    rw [H.integral i (f := fun u => eg u k * f u) ((measurable_eg _ k).mul hf.meas)
      ((polyBounded_eg _).mul ⟨A,p,hf.growth⟩), h0 hfirst i]
    have hk := hf.weights k
    refine abs_integral_le_integral_abs.trans ((integral_mono_of_nonneg
      (ae_of_all _ fun _ => abs_nonneg _) (((hμ.poly i) (p+1)).const_mul _)
      (ae_of_all _ (first_kernel hf H'.scale H'.high))).trans ?_)
    rw [integral_const_mul]
    refine (mul_le_mul_of_nonneg_left ((le_abs_self _).trans (hd i)) (by positivity)).trans ?_
    have := mul_le_mul_of_nonneg_left (budget_last _ _ _ hf.weights : w k ≤ budget U (N i) (k+1) k w)
      (mul_nonneg (mul_nonneg hρe hkc) hn)
    have h2 := mul_nonneg (mul_nonneg hρc hsc) (mul_nonneg hn hw)
    nlinarith [this, h2]

end TensorEngine.DyckTracking
