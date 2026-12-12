import Mathlib.Topology.Order.Compact
import TensorEngine.Proofs.BorelFeedback.VarDim.Hypotheses

open Set Filter MeasureTheory
open scoped Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs.Measurable

section Modulus

variable {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
    {F : E → ℝ}

/-- The compact ball gives a measurable modulus without choosing a maximizing perturbation. -/
def windowModulus (F : E → ℝ) (x : ℝ × E) : ℝ :=
  sSup ((fun w => |F (x.2 + x.1 • w) - F x.2|) '' Metric.closedBall (0 : E) 1)

lemma continuous_windowModulus (hF : Continuous F) : Continuous (windowModulus F) := by
  apply (isCompact_closedBall (0 : E) 1).continuous_sSup
    (f := fun x : ℝ × E => fun w => |F (x.2 + x.1 • w) - F x.2|)
  change Continuous (fun x : (ℝ × E) × E => |F (x.1.2 + x.1.1 • x.2) - F x.1.2|)
  fun_prop

lemma windowModulus_zero (F : E → ℝ) (x : E) : windowModulus F (0,x) = 0 := by
  have hn : (Metric.closedBall (0 : E) 1).Nonempty := ⟨0,Metric.mem_closedBall_self zero_le_one⟩
  simp [windowModulus,hn.image_const]

lemma windowModulus_le (F : E → ℝ) {x : E} {r : ℝ} (hr : 0 < r)
    {B : ℝ} (hb : ∀ y, ‖y-x‖ ≤ r → |F y - F x| ≤ B) :
    windowModulus F (r,x) ≤ B := by
  apply csSup_le ((Set.Nonempty.image _ ⟨0,Metric.mem_closedBall_self zero_le_one⟩))
  rintro _ ⟨w,hw,rfl⟩
  apply hb
  simp only [add_sub_cancel_left,norm_smul,Real.norm_of_nonneg hr.le]
  exact mul_le_of_le_one_right hr.le (by simpa [Metric.mem_closedBall] using hw)

lemma le_windowModulus (hF : Continuous F) {x y : E} {r : ℝ} (hr : 0 < r)
    (hy : ‖y-x‖ ≤ r) : |F y - F x| ≤ windowModulus F (r,x) := by
  have hc : Continuous (fun w : E => |F (x + r • w) - F x|) := by fun_prop
  apply le_csSup ((isCompact_closedBall (0 : E) 1).image hc).bddAbove
  refine ⟨r⁻¹ • (y-x),?_,?_⟩
  · rw [Metric.mem_closedBall,dist_zero_right,norm_smul,Real.norm_eq_abs,abs_inv,abs_of_pos hr]
    exact (inv_mul_le_iff₀ hr).2 (by simpa using hy)
  · simp [smul_inv_smul₀ hr.ne']

end Modulus

variable {k L d : ℕ} {μ : Measure (Row k)} {θ : Row L} {f : Row k × Row L → ℝ}

lemma envelope_of_limit (hμ : PolyMoments μ) {D : ℝ → Row k → ℝ} {A : ℝ}
    (hm : ∀ r, Measurable (D r))
    (hb : ∀ r, 0 < r → r ≤ 1 → ∀ u, 0 ≤ D r u ∧ D r u ≤ A * (1+‖u‖)^d)
    (hl : ∀ᵐ u ∂μ, Tendsto (fun r => D r u) (𝓝[Set.Ioi 0] 0) (𝓝 0)) :
    Envelope μ 1 D := by
  have hI := (hμ d).const_mul A
  have hdom (r : ℝ) (hr : 0 < r) (hr' : r ≤ 1) :
      ∀ᵐ u ∂μ, ‖D r u‖ ≤ A*(1+‖u‖)^d :=
    ae_of_all _ fun u => (Real.norm_of_nonneg (hb r hr hr' u).1).trans_le (hb r hr hr' u).2
  refine ⟨one_pos,⟨A,d,fun r hr hr' => ⟨hm r,hb r hr hr'⟩⟩,fun r hr hr' =>
    hI.mono' (hm r).aestronglyMeasurable (hdom r hr hr'),?_⟩
  have hr : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, 0 < r ∧ r ≤ 1 :=
    (eventually_mem_nhdsWithin).and (nhdsWithin_le_nhds (Iic_mem_nhds one_pos))
  simpa only [integral_zero] using tendsto_integral_filter_of_dominated_convergence (f := fun _ => 0)
    (fun u => A*(1+‖u‖)^d) (Eventually.of_forall fun r => (hm r).aestronglyMeasurable)
    (hr.mono fun r h => hdom r h.1 h.2) hI hl

/-- Continuity and polynomial growth suffice for the rank-free joint row and scalar envelope. -/
lemma real_hcont_of_continuous {q : ℝ} (hq : 0 ≤ q) (hμ : PolyMoments μ) (hf : Continuous f)
    (hg : ∀ u t, |f (u,t)| ≤ (1+‖u‖)^q) : RealHCont q μ θ f := by
  let D (r : ℝ) (u : Row k) := windowModulus f (r,u,θ)
  let A := (2:ℝ)^q+1
  have hb (r : ℝ) (hr : 0 < r) (hr' : r ≤ 1) (u : Row k) :
      0 ≤ D r u ∧ D r u ≤ A*(1+‖u‖)^q := by
    refine ⟨(abs_nonneg _).trans (le_windowModulus hf hr
      (show ‖(u,θ)-(u,θ)‖ ≤ r by simpa using hr.le)),windowModulus_le f hr ?_⟩
    rintro ⟨v,t⟩ hv
    have hu : ‖v-u‖ ≤ 1 := (le_max_left ‖v-u‖ ‖t-θ‖).trans (hv.trans hr')
    have hn : 1+‖v‖ ≤ 2*(1+‖u‖) := by linarith [norm_le_norm_sub_add v u,norm_nonneg u]
    refine (abs_sub _ _).trans ((add_le_add (hg v t) (hg u θ)).trans ?_)
    dsimp only [A]
    rw [add_mul,one_mul,← Real.mul_rpow (by norm_num : (0:ℝ) ≤ 2) (by positivity : 0 ≤ 1 + ‖u‖)]
    exact add_le_add (Real.rpow_le_rpow (by positivity) hn hq) le_rfl
  have hm (r : ℝ) : Measurable (D r) :=
    ((continuous_windowModulus hf).comp (continuous_const.prodMk
      (continuous_id.prodMk continuous_const))).measurable
  have ht (u : Row k) : Tendsto (fun r => D r u) (𝓝[Set.Ioi 0] 0) (𝓝 0) := by
    have hc : Continuous (fun r => D r u) :=
      (continuous_windowModulus hf).comp (continuous_id.prodMk continuous_const)
    simpa only [D,windowModulus_zero] using (hc.tendsto 0).mono_left
      (nhdsWithin_le_nhds (s := Set.Ioi (0 : ℝ)))
  have hD : Envelope μ 1 D := by
    refine envelope_of_limit (A := A) (d := ⌈q⌉₊) hμ hm (fun r hr hr' u => ?_) (ae_of_all _ ht)
    refine ⟨(hb r hr hr' u).1,(hb r hr hr' u).2.trans (mul_le_mul_of_nonneg_left ?_ (by unfold A; positivity))⟩
    exact (Real.rpow_le_rpow_of_exponent_le (by simp) (Nat.le_ceil q)).trans_eq (Real.rpow_natCast _ _)
  refine ⟨hf.measurable,1,one_pos,A,D,hD,
    fun r hr hr' u => (hb r hr hr' u).2,fun u t _ => (hg u t).trans
      (le_mul_of_one_le_left (by positivity) (le_add_of_nonneg_left (by positivity))),
    ∅,MeasurableSet.empty,measure_empty,?_⟩
  intro r hr _ u _ v t hv ht
  exact le_windowModulus hf hr (show ‖(v,t)-(u,θ)‖ ≤ r from max_le hv ht)

lemma hcont_of_continuous (hμ : PolyMoments μ) (hf : Continuous f)
    (hg : ∀ u t, |f (u,t)| ≤ (1+‖u‖)^d) : HCont d μ θ f := by
  simpa only [RealHCont,HCont,Real.rpow_natCast] using
    (real_hcont_of_continuous (θ := θ) (q := (d : ℝ)) (by positivity) hμ hf
      (by simpa only [Real.rpow_natCast] using hg))

/-- The ceiling is needed only for reductions taking a natural-degree certificate. -/
lemma RealHCont.ceil {q : ℝ} (h : RealHCont q μ θ f) : HCont ⌈q⌉₊ μ θ f := by
  obtain ⟨hm,r,hr,A,D,hD,hb,hg,ho⟩ := h
  have ha : 0 ≤ A := by
    have hu := (abs_nonneg _).trans (hg 0 θ (by simpa using hr.le))
    simpa using hu
  have he (u : Row k) : A * (1 + ‖u‖) ^ q ≤ A * (1 + ‖u‖) ^ ⌈q⌉₊ :=
    mul_le_mul_of_nonneg_left ((Real.rpow_le_rpow_of_exponent_le (by simp) (Nat.le_ceil q)).trans_eq
      (Real.rpow_natCast _ _)) ha
  exact ⟨hm,r,hr,A,D,hD,fun t ht ht' u => (hb t ht ht' u).trans (he u),
    fun u t ht => (hg u t ht).trans (he u),ho⟩

/-- A discontinuous threshold only requires a null boundary, not a density bound. -/
lemma hcont_threshold (hμ : PolyMoments μ) (hf : Continuous f)
    (hn : ∀ᵐ u ∂μ, f (u,θ) ≠ 1) :
    HCont 1 μ θ (fun x => if 1 < f x then 1 else 0) := by
  let D (r : ℝ) (u : Row k) : ℝ := if |f (u,θ)-1| ≤ windowModulus f (r,u,θ) then 1 else 0
  have hm (r : ℝ) : Measurable (D r) := by
    have h := continuous_windowModulus hf
    exact Measurable.ite (measurableSet_le (by fun_prop)
      ((h.comp (continuous_const.prodMk (continuous_id.prodMk continuous_const))).measurable))
      measurable_const measurable_const
  have hb (r : ℝ) (_hr : 0 < r) (_hr' : r ≤ 1) (u : Row k) :
      0 ≤ D r u ∧ D r u ≤ 1*(1+‖u‖)^1 := by
    unfold D
    split <;> simp <;> positivity
  have ht : ∀ᵐ u ∂μ, Tendsto (fun r => D r u) (𝓝[Set.Ioi 0] 0) (𝓝 0) := by
    filter_upwards [hn] with u hu
    have hc : Continuous (fun r : ℝ => windowModulus f (r,u,θ)) :=
      (continuous_windowModulus hf).comp (continuous_id.prodMk continuous_const)
    have h0 := hc.tendsto 0
    rw [windowModulus_zero] at h0
    apply tendsto_const_nhds.congr'
    filter_upwards [nhdsWithin_le_nhds (h0.eventually (gt_mem_nhds (abs_pos.2 (sub_ne_zero.2 hu))))] with r hr
    exact (ite_eq_right (not_le_of_gt hr)).symm
  refine ⟨Measurable.ite (measurableSet_lt measurable_const hf.measurable) measurable_const measurable_const,
    1,one_pos,1,D,envelope_of_limit hμ hm hb ht,fun r hr hr' u => (hb r hr hr' u).2,?_,
    ∅,MeasurableSet.empty,measure_empty,?_⟩
  · intro u t _
    dsimp only
    split <;> simp <;> positivity
  · intro r hr _ u _ v t hv ht
    have h := le_windowModulus hf hr (show ‖(v,t)-(u,θ)‖ ≤ r from max_le hv ht)
    dsimp only [D]
    rcases le_total (f (u,θ)) 1 with hu | hu
    · rw [abs_of_nonpos (sub_nonpos.2 hu)]
      split_ifs <;> norm_num <;> linarith [abs_le.mp h]
    · rw [abs_of_nonneg (sub_nonneg.2 hu)]
      split_ifs <;> norm_num <;> linarith [abs_le.mp h]

end TensorEngine.BorelFeedback.VarDim
