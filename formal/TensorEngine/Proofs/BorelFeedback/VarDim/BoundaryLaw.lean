import TensorEngine.Proofs.BorelFeedback.VarDim.BoundaryGeometry
import TensorEngine.Proofs.BorelFeedback.VarDim.SpikeAdmission

open Set Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable

variable {Φ : Row 3 → ℝ} {r : Fin 2 → ℝ}

/-- The fourth input and the fresh third column cannot reconstruct the first return. -/
lemma boundary_sixth (hr : r ∈ ratioBox 2) (hB : (program6A Φ).jointBorel 6)
    (hz : ((program6A Φ).pop ((program6A Φ).balanced r) 6).θ 3 = 0) :
    0 < (program6A Φ).pivot ((program6A Φ).balanced r) 5 := by
  let P := program6A Φ
  let p := P.balanced r
  let μ (k) := (P.pop p k).law
  let ρ := boundaryRatio r
  let S := P.keep p 5 (cls P.mat P.tr 5)
  let a := P.coef p 5
  let g (t : ℝ) := ∑ i ∈ S, a i * (if i = 3 then 1 else 1 + (ρ-1/2)*t)
  have hg : Measurable g := by
    refine Finset.measurable_sum _ fun i _ => ?_
    split_ifs <;> fun_prop
  obtain ⟨_,_,_,_,hs3,hs4,hs5⟩ := boundary_scales (Φ := Φ) hr
  have ht : (P.pop p 5).θ 3 = 0 := by
    change (P.pop p 6).θ 3 = 0 at hz
    rw [windowPopulation_earlier_slot p _ (show P.time 3 ≤ 5 from le_rfl)] at hz
    exact hz
  have hres (u : Row 5) : resStar P.mat P.tr p.σ (P.freeze p) (μ 5) u = u 1 - g (u 2) := by
    change inp p.σ (P.freeze p) 5 5 u - ∑ i ∈ S, a i * inp p.σ (P.freeze p) 5 i u = _
    have hi : inp p.σ (P.freeze p) 5 5 u = u 1 := by
      change p.σ 5 * ((1+(P.pop p 5).θ 3)*u 1) = _
      rw [hs5,ht,add_zero,one_mul,one_mul]
    rw [hi]
    refine congrArg (u 1 - ·) (Finset.sum_congr rfl fun i hi => congrArg (a i * ·) ?_)
    obtain ⟨hlt,hcls,_⟩ := mem_retained_iff.1 hi
    have hm := ((cls_eq_iff P.mat P.tr).1 hcls).1
    have hl : 3 ≤ i := by
      by_contra! h
      interval_cases i <;> simp [P,program6A] at hm
    interval_cases i
    · change p.σ 3 * 1 = (1:ℝ)
      rw [hs3,one_mul]
    · change p.σ 4 * P.freeze p 4 (GenX.restrRow (by decide : 4 ≤ 5) u) = 1 + (ρ-1/2)*u 2
      rw [hs4,one_mul,boundary_tilt hr hB]
      rfl
  have : IsProbabilityMeasure (μ 2) := population_probability hB (by decide : 2 ≤ 6)
  have : IsProbabilityMeasure (μ 3) := population_probability hB (by decide : 3 ≤ 6)
  have hne : ¬ ∀ᵐ u ∂μ 3, u 1 = g (u 2) := by
    intro he
    have hl : μ 3 = ((μ 2).prod standardNormal).map
        (fun x => Fin.snoc (α := fun _ => ℝ) x.1 (√ρ*x.2)) := (boundary_fresh hr hB).2.2.1
    let f : Row 2 × ℝ → Row 3 := fun x => Fin.snoc x.1 (√ρ*x.2)
    have hf : Measurable f := (measurable_snoc 2).comp (measurable_fst.prodMk (measurable_const.mul measurable_snd))
    have hj : ∀ᵐ x ∂standardNormal.prod (μ 2), x.2 1 = g (√ρ*x.1) := by
      rw [hl,← Measure.prod_swap] at he
      have hh := ae_of_ae_map hf.aemeasurable he
      exact ae_of_ae_map measurable_swap.aemeasurable hh
    obtain ⟨z,hz'⟩ := (Measure.ae_ae_of_ae_prod hj).exists
    have hp : 0 < P.pivot p 1 := (boundary_ratio_bounds hr).2.trans_eq
      (boundary_first hr hB).2.1.symm
    have havoid := population_avoids_null hB (by decide : 1 < 6) hp
      (measurableSet_singleton (g (√ρ*z))) (measure_singleton _)
    obtain ⟨u,hu,hu'⟩ := (hz'.and havoid).exists
    exact hu' hu
  have hq : 0 ≤ P.pivot p 5 := integral_nonneg fun _ => sq_nonneg _
  by_contra! hle
  have hae := resStar_ae_zero (population_resStar_integrable hB (boundary_growth Φ p)
    (by decide : 5 < 6)) (le_antisymm hle hq)
  apply hne
  let h : 3 ≤ 5 := by decide
  have hl : (μ 5).map (GenX.restrRow h) = μ 3 := population_window_restrRow hB h (by decide : 5 ≤ 6)
  rw [← hl]
  apply (ae_map_iff (GenX.measurable_restrRow h).aemeasurable
    (measurableSet_eq_fun (measurable_pi_apply 1) (hg.comp (measurable_pi_apply 2)))).2
  filter_upwards [hae] with u hu
  exact sub_eq_zero.mp ((hres u).symm.trans hu)

def fifthScale (ρ : ℝ) := √((ρ-1/2)^2*ρ)

lemma boundary_fifth_law (hr : r ∈ ratioBox 2) (hB : (program6A Φ).jointBorel 6) :
    let P := program6A Φ
    let p := P.balanced r
    let s₀ := fifthScale (boundaryRatio r)
    (P.pop p 5).law.map (fun u => u 4) =
      (standardNormal.prod standardNormal).map (fun x => x.1+s₀*x.2) := by
  intro P p s₀
  let μ := (P.pop p 4).law
  have : IsProbabilityMeasure μ := population_probability hB (by decide : 4 ≤ 6)
  let f := stepRow P.mat P.tr p.σ (P.freeze p) p.γ μ
  have hf : Measurable f := measurable_population_step hB (by decide : 4 < 6)
  obtain ⟨hq,hm⟩ := boundary_fifth hr hB
  have hlast (x : Row 4 × ℝ) : f x 4 = x.1 3 + s₀*x.2 := by
    change f x (Fin.last 4) = _
    unfold f stepRow
    rw [Fin.snoc_last]
    change meanStar P.mat P.tr p.σ (P.freeze p) p.γ μ x.1 + √(P.pivot p 4)*x.2 = _
    rw [hm,hq]
    rfl
  have he : standardNormal.prod standardNormal =
      (μ.prod standardNormal).map (Prod.map (fun u => u 3) id) := by
    rw [← Measure.map_prod_map μ standardNormal (measurable_pi_apply 3) measurable_id,
      Measure.map_id,show μ.map (fun u => u 3) = standardNormal from boundary_marginal_three hr hB]
  rw [population_step_law (k := 4),Measure.map_map (measurable_pi_apply 4) hf,
    he,Measure.map_map (show Measurable (fun x : ℝ × ℝ => x.1+s₀*x.2) by fun_prop)
      (show Measurable (Prod.map (fun u : Row 4 => u 3) (id : ℝ → ℝ)) by fun_prop)]
  exact congrArg (Measure.map · (μ.prod standardNormal)) (funext hlast)

/-- The standard-normal component of the fifth column avoids every exceptional code point. -/
lemma continuous_code_shift :
    Continuous (fun t : ℝ => ∫ x, independentMoment (x.1 + t*x.2)
      ∂standardNormal.prod standardNormal) := by
  let ν := standardNormal.prod standardNormal
  have hd : dyadics.Countable :=
    (Set.countable_range (fun p : ℕ × ℕ => (p.2:ℝ)/(2:ℝ)^p.1)).mono
      (by
        rintro x ⟨k,v,_,_,rfl⟩
        exact ⟨(k,v),rfl⟩)
  have hs : Function.Injective squash := by
    intro x y he
    unfold squash at he
    exact Real.arctan_injective ((div_left_inj' Real.pi_ne_zero).1 (add_left_cancel he))
  have : NullSingletonClass standardNormal := nullSingletonClass_gaussianReal one_ne_zero
  have hlim (t : ℝ) : ∀ᵐ x ∂ν, squash (x.1+t*x.2) ∉ dyadics := by
    have hm : Measurable squash := by
      unfold squash
      fun_prop
    have hM : MeasurableSet {x : ℝ × ℝ | squash (x.1+t*x.2) ∉ dyadics} :=
      (hd.measurableSet.preimage (hm.comp (measurable_fst.add (measurable_const.mul measurable_snd)))).compl
    unfold ν
    rw [← Measure.prod_swap,ae_map_iff measurable_swap.aemeasurable hM]
    apply (Measure.ae_prod_iff_ae_ae (measurable_swap hM)).2
    refine ae_of_all _ fun z => ?_
    apply ae_iff.2
    change standardNormal {x : ℝ | ¬ squash (x+t*z) ∉ dyadics} = 0
    simp only [not_not]
    have hi : Function.Injective (fun x : ℝ => squash (x+t*z)) :=
      fun _ _ he => add_right_cancel (hs he)
    exact (hd.preimage hi).measure_zero _
  let f (t : ℝ) (x : ℝ × ℝ) := independentMoment (x.1+t*x.2)
  have hm (t : ℝ) : Measurable (f t) :=
    code_borel.comp (measurable_fst.add (measurable_const.mul measurable_snd))
  apply continuous_iff_continuousAt.2
  intro t
  refine tendsto_integral_filter_of_dominated_convergence (F := f) (f := f t) (fun _ => 1)
    (Eventually.of_forall fun s => (hm s).aestronglyMeasurable) ?_ (integrable_const _) ?_
  · refine Eventually.of_forall fun s => ae_of_all _ fun x => ?_
    rw [Real.norm_eq_abs,abs_of_nonneg (code_bounded _).1]
    exact (code_bounded _).2
  · filter_upwards [hlim t] with x hx
    have hh : Continuous (fun s : ℝ => x.1+s*x.2) := by fun_prop
    exact (code_continuous_off_dyadics _ hx).tendsto.comp (hh.tendsto t)

end TensorEngine.BorelFeedback.VarDim
