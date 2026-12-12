import TensorEngine.Proofs.BorelFeedback.VarDim.BoundaryCenter
import TensorEngine.Proofs.BorelFeedback.VarDim.FrozenReconstruction
import TensorEngine.Proofs.BorelFeedback.VarDim.SpikeAdmission

open Set Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable

abbrev standardNormal := gaussianReal 0 1

/-- A new matrix with unit input contributes an independent Gaussian of the orientation's scale. -/
lemma fresh_unit_column {M L K k : ℕ} {P : Program (Fin 2) M L} {p : Scales}
    (hB : P.jointBorel K) (hk : k < K) (hnew : ∀ i < k, P.mat i ≠ P.mat k)
    (hu : ∀ u, P.freeze p k u = 1) {s : ℝ} (hs : p.σ k = s) (hpos : 0 < s) :
    P.pivot p k = s^2 ∧ (P.pop p (k+1)).law =
      ((P.pop p k).law.prod standardNormal).map
        (fun x => Fin.snoc (α := fun _ => ℝ) x.1 (s*x.2)) := by
  have : IsProbabilityMeasure (P.pop p k).law := population_probability hB hk.le
  have h0 : P.keep p k (cls P.mat P.tr k) = ∅ := by
    apply Finset.eq_empty_of_forall_notMem
    intro i hi
    obtain ⟨hl,he,_⟩ := mem_retained_iff.1 hi
    exact hnew _ hl ((cls_eq_iff P.mat P.tr).1 he).1
  have h1 : P.keep p k (oppClass P.mat P.tr k) = ∅ := by
    apply Finset.eq_empty_of_forall_notMem
    intro i hi
    obtain ⟨hl,he,_⟩ := mem_retained_iff.1 hi
    exact hnew _ hl ((cls_eq_opp_iff P.mat P.tr).1 he).1
  unfold Program.keep at h0 h1
  have hq : qStar P.mat P.tr p.σ (P.freeze p) (P.pop p k).law = s^2 := by
    simp only [qStar,resStar,h0,Finset.sum_empty,sub_zero,inp,dite_eq_left le_rfl,hu,hs,mul_one,
      integral_const,probReal_univ,one_smul]
  refine ⟨hq,?_⟩
  rw [population_step_law]
  congr 1
  funext x
  simp only [stepRow,meanStar,h0,h1,Finset.sum_empty,zero_add,hq,Real.sqrt_sq hpos.le]

variable {Φ : Row 3 → ℝ} {r : Fin 2 → ℝ}

lemma boundary_fresh (hr : r ∈ ratioBox 2) (hB : (program6A Φ).jointBorel 6) :
    let P := program6A Φ
    let p := P.balanced r
    let ρ := boundaryRatio r
    P.pivot p 2 = ρ ∧ P.pivot p 3 = 1 ∧
    (P.pop p 3).law = ((P.pop p 2).law.prod standardNormal).map
      (fun x => Fin.snoc (α := fun _ => ℝ) x.1 (√ρ*x.2)) ∧
    (P.pop p 4).law = ((P.pop p 3).law.prod standardNormal).map
      (fun x => Fin.snoc (α := fun _ => ℝ) x.1 x.2) := by
  intro P p ρ
  obtain ⟨_,_,_,hs2,hs3,_⟩ := boundary_scales (Φ := Φ) hr
  have hn2 (i) (hi : i < 2) : P.mat i ≠ P.mat 2 := by
    interval_cases i <;> exact (by decide : (0 : Fin 3) ≠ 2)
  have hn3 (i) (hi : i < 3) : P.mat i ≠ P.mat 3 := by
    interval_cases i <;> simp [P,program6A]
  have hρ : 0 < ρ := (boundary_ratio_bounds hr).2
  obtain ⟨hq2,hl2⟩ := fresh_unit_column hB (by decide : 2 < 6) hn2 (fun _ => rfl) hs2
    (Real.sqrt_pos.2 hρ)
  obtain ⟨hq3,hl3⟩ := fresh_unit_column hB (by decide : 3 < 6) hn3 (fun _ => rfl) hs3 one_pos
  simp only [one_pow,one_mul] at hq3 hl3
  exact ⟨hq2.trans (Real.sq_sqrt hρ.le),hq3,hl2,hl3⟩

lemma boundary_marginal_three (hr : r ∈ ratioBox 2) (hB : (program6A Φ).jointBorel 6) :
    let P := program6A Φ
    ((P.pop (P.balanced r) 4).law).map (fun u => u 3) = standardNormal := by
  intro P
  let p := P.balanced r
  let f : Row 3 × ℝ → Row 4 := fun x => Fin.snoc x.1 x.2
  have : IsProbabilityMeasure (P.pop p 3).law := population_probability hB (by decide : 3 ≤ 6)
  have hf : Measurable f := measurable_snoc 3
  rw [(boundary_fresh hr hB).2.2.2,Measure.map_map (measurable_pi_apply 3) hf]
  have he : (fun u : Row 4 => u 3) ∘ f = Prod.snd := by
    funext x
    change Fin.snoc (α := fun _ => ℝ) x.1 x.2 (Fin.last 3) = _
    rw [Fin.snoc_last]
  rw [he,Measure.map_snd_prod,measure_univ,one_smul]

lemma boundary_tilt (hr : r ∈ ratioBox 2) (hB : (program6A Φ).jointBorel 6) :
    let P := program6A Φ
    let p := P.balanced r
    ∀ u, P.freeze p 4 u = 1 + (boundaryRatio r-1/2)*u 2 := by
  intro P p u
  let t := (P.pop p 4).θ
  change 1 + max (1/2-t 0) 0 * u 1 + max (t 0-1/2) 0 * u 2 = _
  have ht : t 0 = boundaryRatio r := (boundary_first hr hB).2.2 4 (by decide)
  have h := (boundary_ratio_bounds hr).1
  rw [ht,max_eq_right (sub_nonpos.2 h),max_eq_left (sub_nonneg.2 h),zero_mul,add_zero]

set_option maxHeartbeats 850000 in
/-- Regression removes precisely the constant part of the fifth input. -/
lemma boundary_fifth (hr : r ∈ ratioBox 2) (hB : (program6A Φ).jointBorel 6) :
    let P := program6A Φ
    let p := P.balanced r
    let ρ := boundaryRatio r
    P.pivot p 4 = (ρ-1/2)^2 * ρ ∧
      ∀ u, meanStar P.mat P.tr p.σ (P.freeze p) p.γ (P.pop p 4).law u = u 3 := by
  intro P p ρ
  let μ := (P.pop p 4).law
  have : IsProbabilityMeasure (P.pop p 2).law := population_probability hB (by decide : 2 ≤ 6)
  have : IsProbabilityMeasure μ := population_probability hB (by decide : 4 ≤ 6)
  have hg := boundary_growth Φ p
  obtain ⟨_,hp3,hl3,_⟩ := boundary_fresh hr hB
  have hρ : 0 < ρ := (boundary_ratio_bounds hr).2
  have hmarg (g : ℝ → ℝ) (hm : Measurable g) :
      (∫ u, g (u 2) ∂μ) = ∫ z, g (√ρ*z) ∂standardNormal := by
    let f : Row 2 × ℝ → Row 3 := fun x => Fin.snoc x.1 (√ρ*x.2)
    have hf : Measurable f := (measurable_snoc 2).comp (measurable_fst.prodMk (measurable_const.mul measurable_snd))
    have hj : Measurable (fun u : Row 3 => g (u 2)) := hm.comp (measurable_pi_apply _)
    have he := integral_map (μ := μ) (GenX.measurable_restrRow (by decide : 3 ≤ 4)).aemeasurable
      hj.aestronglyMeasurable
    erw [population_window_restrRow hB (by decide : 3 ≤ 4) (by decide : 4 ≤ 6),hl3,
      integral_map hf.aemeasurable hj.aestronglyMeasurable] at he
    refine he.symm.trans ?_
    have he' (x : Row 2 × ℝ) : f x 2 = √ρ*x.2 := Fin.snoc_last _ _
    simp only [he']
    simpa only [probReal_univ,one_smul] using (integral_fun_snd (μ := (P.pop p 2).law)
      (ν := standardNormal) (fun z => g (√ρ*z)))
  have hmean : (∫ u, u 2 ∂μ) = 0 := by
    refine (hmarg id measurable_id).trans ?_
    change (∫ z, √ρ*z ∂standardNormal) = _
    rw [integral_const_mul,integral_id_gaussianReal,mul_zero]
  have hsq : (∫ u, u 2 ^ 2 ∂μ) = ρ := by
    refine (hmarg (fun z => z^2) (measurable_id.pow_const 2)).trans ?_
    simp only [mul_pow,integral_const_mul,integral_sq_std,Real.sq_sqrt hρ.le,mul_one]
  have hS : P.keep p 4 (cls P.mat P.tr 4) = {3} := by
    ext i
    rw [mem_keep_iff_positive hB hg (by decide : 4 < 6),Finset.mem_singleton]
    constructor
    · rintro ⟨hi,he,_⟩
      have hh := ((cls_eq_iff P.mat P.tr).1 he).1
      interval_cases i <;> simp [P,program6A] at hh ⊢
    · rintro rfl
      exact ⟨by decide,rfl,one_pos.trans_eq hp3.symm⟩
  have hO : P.keep p 4 (oppClass P.mat P.tr 4) = ∅ := by
    apply Finset.eq_empty_of_forall_notMem
    intro i hi
    obtain ⟨hl,he,_⟩ := mem_retained_iff.1 hi
    have hh := (cls_eq_opp_iff P.mat P.tr).1 he
    interval_cases i <;> simp [P,program6A] at hh
  obtain ⟨_,_,_,_,hs3,hs4,_⟩ := boundary_scales (Φ := Φ) hr
  have h3 (u : Row 4) : inp p.σ (P.freeze p) 4 3 u = 1 := by
    change p.σ 3 * 1 = 1
    rw [hs3,one_mul]
  have h4 (u : Row 4) : inp p.σ (P.freeze p) 4 4 u = 1 + (ρ-1/2)*u 2 := by
    change p.σ 4 * P.freeze p 4 u = _
    rw [hs4,one_mul]
    exact boundary_tilt hr hB u
  have hc : P.coef p 4 3 = 1 := by
    let Γ := popGram p.σ (P.freeze p) μ
    let S := P.keep p 4 (cls P.mat P.tr 4)
    have h33 : Γ 3 3 = 1 := by simp [Γ,popGram,h3]
    have h34 : Γ 3 4 = 1 := by
      have hi : Integrable (fun u : Row 4 => u 2) μ :=
        (polynomial_population hB hg (by decide : 4 ≤ 6)).integrable
          (measurable_pi_apply 2).aestronglyMeasurable (polyBounded_eg 2)
      simp only [Γ,popGram,h3,h4,one_mul,integral_add (integrable_const _) (hi.const_mul _),
        integral_const,probReal_univ,one_smul,integral_const_mul,hmean,mul_zero,add_zero]
    have hdet : IsUnit (gramMat Γ S).det :=
      isUnit_det_gramMat_retained (fun i => population_inp_memLp hB hg (by decide : 4 < 6) i)
        (show S ⊆ retained P.mat P.tr p.σ (P.freeze p) μ (cls P.mat P.tr 4) from subset_rfl)
    have hh := sum_mul_solveMat hdet (fun i => Γ i 4) (show 3 ∈ S by simp [S,hS])
    change (∑ i ∈ S, Γ 3 i * P.coef p 4 i) = Γ 3 4 at hh
    rw [show S = {3} from hS,Finset.sum_singleton,h33,h34,one_mul] at hh
    exact hh
  constructor
  · have he (u) : resStar P.mat P.tr p.σ (P.freeze p) μ u = (ρ-1/2)*u 2 := by
      change inp p.σ (P.freeze p) 4 4 u - ∑ i ∈ P.keep p 4 (cls P.mat P.tr 4),
        P.coef p 4 i * inp p.σ (P.freeze p) 4 i u = _
      rw [hS,Finset.sum_singleton,hc,h4,h3]
      ring
    change qStar P.mat P.tr p.σ (P.freeze p) μ = _
    simp only [qStar,he,mul_pow,integral_const_mul,hsq]
  · intro u
    change (∑ i ∈ P.keep p 4 (cls P.mat P.tr 4), P.coef p 4 i * eg u i) +
      (∑ i ∈ P.keep p 4 (oppClass P.mat P.tr 4), P.stein p 4 i * inp p.σ (P.freeze p) 4 i u) = _
    rw [hO,Finset.sum_empty,add_zero,hS,Finset.sum_singleton,hc,one_mul]
    rfl

end TensorEngine.BorelFeedback.VarDim
