import TensorEngine.Proofs.BorelFeedback.VarDim.FrozenReconstruction
import TensorEngine.Proofs.BorelFeedback.VarDim.RatioNull
import TensorEngine.Proofs.BorelFeedback.VarDim.ScalarEvaluation
import TensorEngine.Proofs.Programs.Measurable.SeedGood
import TensorEngine.Proofs.BorelFeedback.H1Projection
import TensorEngine.Proofs.BorelFeedback.FeedbackInputGrowth

open Set Filter Finset MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {p p' : Scales}

/-- A zero-step exact relation with constant coefficients transfers across equivalent prefix
    measures whenever the new centre is within its common parameter radius. -/
lemma constant_zero_near_center (h : ConstantHyp P p K)
    (hk : k < K) (hz : P.pivot p k = 0) :
    ∃ r > (0 : ℝ), ∀ p' : Scales, ConstantHyp P p' K →
      SameNull (P.pop p k).law (P.pop p' k).law →
      P.keep p k (cls P.mat P.tr k) = P.keep p' k (cls P.mat P.tr k) →
      ‖(P.pop p' k).θ - (P.pop p k).θ‖ ≤ r → P.pivot p' k = 0 ∧ P.coef p k = P.coef p' k := by
  obtain ⟨r,hr,N,hNm,hN,hspan⟩ := h.2.2.2 k hk hz
  refine ⟨r,hr,fun p' h' hn hkeep hclose => ?_⟩
  let J := P.keep p' k (cls P.mat P.tr k)
  obtain ⟨a,ha,hσ⟩ := h'.1
  have hRel : ∀ᵐ u ∂(P.pop p' k).law,
      inp p'.σ (P.freeze p') k k u =
        ∑ j ∈ J, P.coef p k j * inp p'.σ (P.freeze p') k j u := by
    have hN' := hn.2 hN
    have hNae : ∀ᵐ u ∂(P.pop p' k).law, u ∉ N := ae_iff.2 (by simpa only [not_not,Set.setOf_mem_eq] using hN')
    filter_upwards [hNae] with u hu
    have hRaw := hspan u hu (P.pop p' k).θ hclose
    rw [hkeep] at hRaw
    rw [frozen_window_inputAt p' le_rfl]
    have he : GenX.restrRow (le_rfl : k ≤ k) u = u := rfl
    rw [he,hRaw,Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j hj
    have hj' := (mem_retained_iff.1 hj).1.le
    have hcls := (mem_retained_iff.1 hj).2.1
    rw [frozen_window_inputAt p' hj',dite_eq_left hj',hσ]
    dsimp only
    rw [hcls]
    ring
  have hLm := population_inp_memLp (constant_jointBorel h') (fun j hj => constant_frozen_growth h' hj) hk
  have hC : ∀ j ∈ J, P.coef p k j = P.coef p' k j :=
    exact_coefficients_of_ae (P.pop p' k).law J subset_rfl hLm _ hRel
  have hCoeff : P.coef p k = P.coef p' k := by
    funext j
    by_cases hj : j ∈ J
    · exact hC j hj
    · have haj : j ∉ P.keep p k (cls P.mat P.tr k) := by rwa [hkeep]
      unfold Program.coef cStar
      exact (solveMat_of_not_mem (show j ∉ retained P.mat P.tr p.σ (P.freeze p) (P.pop p k).law (cls P.mat P.tr k)
        from haj)).trans (solveMat_of_not_mem (show j ∉ retained P.mat P.tr p'.σ (P.freeze p') (P.pop p' k).law
          (cls P.mat P.tr k) from hj)).symm
  refine ⟨?_,hCoeff⟩
  unfold Program.pivot qStar
  refine (integral_congr_ae (g := fun _ => 0) ?_).trans (by simp)
  filter_upwards [hRel] with u hu
  rw [hCoeff] at hu
  dsimp only [J] at hu
  simpa [resStar,Program.coef,Program.keep,hu]

/-- Read the unscaled earlier input on a later row and its available scalar vector. -/
def gateAt (P : Program C M L) (a : ℕ) {k : ℕ} (u : Row k × Row L) : ℝ :=
  if h : a ≤ k then P.gate a (GenX.restrRow h u.1) u.2 else 0

lemma population_clipScalars (p : Scales) {a k : ℕ} (ha : a ≤ k) :
    clipScalars P.toProgram a (P.pop p k).θ = (P.pop p a).θ := by
  funext i
  by_cases hi : P.time i ≤ a
  · simp only [clipScalars, hi, ite_true]
    exact windowPopulation_slot_preserved p ha i hi
  · simp only [clipScalars, hi, ite_false]
    exact (windowPopulation_future_zero p i (lt_of_not_ge hi)).symm

/-- The earlier gate inherits H1 on a later reference law by causal scalar clipping and row projection. -/
lemma h1_lifted_full_gate (h : ConstantHyp P p K) (hk : k ≤ K) {a : ℕ} (ha : a < K) :
    H1 (P.pop p k).law (P.pop p k).θ (gateAt P a (k := k)) := by
  by_cases hh : a ≤ k
  · have hP := h1_projection (GenX.measurable_restrRow hh)
      (fun u => (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun i => norm_le_pi_norm u _)
      (population_window_restrRow (constant_jointBorel h) hh hk)
      (continuous_clipScalars P.toProgram a).measurable (population_clipScalars p hh)
      (fun t => by
        rw [← population_clipScalars p hh]
        exact norm_clipScalars_sub_le P.toProgram a t (P.pop p k).θ)
      (h.2.2.1.1 a ha)
    have he : gateAt P a (k := k) = fun x =>
        P.gate a (GenX.restrRow hh x.1) (clipScalars P.toProgram a x.2) := by
      funext x
      simp only [gateAt,dite_eq_left hh,Program.gate,input_clipScalars]
    rw [he]
    exact hP
  · have he : gateAt P a (k := k) = fun _ => 0 := by funext x; simp [gateAt,hh]
    rw [he]
    exact h1_const _ _ 0

/-- Gram moments under a single reference law depend continuously on the nearby gate parameters. -/
lemma constant_gram_continuousAt (h : ConstantHyp P p K) (hk : k < K) (S : Finset ℕ)
    (hS : ∀ a ∈ S, a < K) :
    ContinuousAt (fun t : Row L =>
      Matrix.of (fun (i j : ↑S) => ∫ u, gateAt P i.val (u,t) * gateAt P j.val (u,t) ∂(P.pop p k).law))
      (P.pop p k).θ := by
  have hμ := polynomial_population (constant_jointBorel h)
    (fun j hj => constant_frozen_growth h hj) hk.le
  apply continuousAt_pi.2
  intro i
  apply continuousAt_pi.2
  intro j
  exact continuousAt_integral_h1 hμ (h1_product hμ
    (h1_lifted_full_gate h hk.le (hS i.val i.property))
    (h1_lifted_full_gate h hk.le (hS j.val j.property)))

/-- Positivity persists on a fixed-law neighborhood of the parameter, even though other
    references may use a different equivalent prefix measure. -/
lemma constant_positive_near_center (h : ConstantHyp P p K)
    (hk : k < K) (hp : 0 < P.pivot p k) :
    ∃ r > (0 : ℝ), ∀ p' : Scales, ConstantHyp P p' K →
      SameNull (P.pop p k).law (P.pop p' k).law →
      P.keep p k (cls P.mat P.tr k) = P.keep p' k (cls P.mat P.tr k) →
      ‖(P.pop p' k).θ - (P.pop p k).θ‖ ≤ r → 0 < P.pivot p' k := by
  let μ := (P.pop p k).law
  let θ := (P.pop p k).θ
  let J := P.keep p k (cls P.mat P.tr k)
  let φ (t : Row L) (a : ℕ) (u : Row a) := P.gate a u t
  let Γ (t : Row L) := popGram p.σ (φ t) μ
  let g (j : ℕ) (x : Row k × Row L) := inp p.σ (φ x.2) k j x.1
  have hg (j : ℕ) : H1 μ θ (g j) := by
    by_cases hj : j < K
    · have h := h1_linear (h1_lifted_full_gate h hk.le hj) (h1_const μ θ 0) (p.σ j) 0
      have hEq : (fun x : Row k × Row L => p.σ j * gateAt P j x + 0*0) = g j := by
        funext x
        unfold g inp gateAt φ
        split_ifs <;> simp only [zero_mul,mul_zero,add_zero] <;> rfl
      rwa [hEq] at h
    · have hj' : ¬ j ≤ k := fun h => hj (h.trans_lt hk)
      simpa only [g,inp,dite_eq_right hj'] using h1_const μ θ 0
  have hμ := polynomial_population (constant_jointBorel h) (fun j hj => constant_frozen_growth h hj) hk.le
  have hΓ : ContinuousAt Γ θ := by
    exact continuousAt_pi.2 fun a => continuousAt_pi.2 fun b =>
      continuousAt_integral_h1 hμ (h1_product hμ (hg a) (hg b))
  have hθ : Γ θ = popGram p.σ (P.freeze p) μ := by
    funext a b
    have he (u : Row k) (j : ℕ) : inp p.σ (φ θ) k j u = inp p.σ (P.freeze p) k j u := by
      by_cases h : j ≤ k
      · rw [frozen_window_inputAt p h]
        simp only [inp,dite_eq_left h,φ,θ] <;> rfl
      · simp [inp,h]
    simp only [Γ,popGram,he]
  have hLp := population_inp_memLp (constant_jointBorel h) (fun j hj => constant_frozen_growth h hj) hk
  have hd : detF J (Γ θ) ≠ 0 := by
    rw [hθ,detF]
    exact (isUnit_det_gramMat_retained hLp subset_rfl).ne_zero
  have hq : 0 < qF J k (Γ θ) := by
    rw [hθ]
    change 0 < qF (retained P.mat P.tr p.σ (P.freeze p) (P.pop p k).law (cls P.mat P.tr k))
      k (popGram p.σ (P.freeze p) (P.pop p k).law)
    rw [← qStar_eq_qF hLp]
    exact hp
  have hd' : ∀ᶠ t in 𝓝 θ, detF J (Γ t) ≠ 0 := by
    have hC := (continuous_detF (S := J)).continuousAt.comp hΓ
    have hU : ({(0 : ℝ)} : Set ℝ)ᶜ ∈ 𝓝 (detF J (Γ θ)) :=
      (isClosed_singleton (x := (0 : ℝ))).isOpen_compl.mem_nhds hd
    exact hC.eventually hU
  have hq' : ∀ᶠ t in 𝓝 θ, 0 < qF J k (Γ t) :=
    ((continuousAt_qF J hd k).comp hΓ).eventually (Ioi_mem_nhds hq)
  have hx (j : Fin (k+1)) : ∀ᶠ t in 𝓝 θ, MemLp (inp p.σ (φ t) k j) 2 μ := by
    obtain ⟨hm,r,hr,B,d,hB⟩ := (hg j).1
    filter_upwards [Metric.closedBall_mem_nhds θ hr] with t ht
    have hm' : Measurable (inp p.σ (φ t) k j) := hm.comp (measurable_id.prodMk measurable_const)
    have hpoly : PolyBounded (inp p.σ (φ t) k j) := ⟨B,d,fun u =>
      hB u t (by simpa only [Metric.mem_closedBall,dist_eq_norm] using ht)⟩
    exact (memLp_two_iff_integrable_sq hm'.aestronglyMeasurable).2
      (hμ.integrable (hm'.pow_const 2).aestronglyMeasurable (by simpa only [sq] using hpoly.mul hpoly))
  have hAll : ∀ᶠ t in 𝓝 θ, ∀ j, MemLp (inp p.σ (φ t) k j) 2 μ := by
    filter_upwards [Filter.eventually_all.2 hx] with t ht j
    by_cases hj : j ≤ k
    · exact ht ⟨j,Nat.lt_succ_of_le hj⟩
    · have he : inp p.σ (φ t) k j = 0 := by
        funext u
        exact dite_eq_right hj
      rw [he]
      exact MemLp.zero
  obtain ⟨δ,hδ,hNear⟩ := Metric.mem_nhds_iff.1 ((hd'.and hq').and hAll)
  refine ⟨δ/2,half_pos hδ,fun p' H hNull hkeep hNear' => ?_⟩
  let θ' := (P.pop p' k).θ
  have ht' : θ' ∈ Metric.ball θ δ := by
    rw [Metric.mem_ball,dist_eq_norm]
    exact hNear'.trans_lt (half_lt_self hδ)
  obtain ⟨⟨hd',hq'⟩,hLp'⟩ := hNear ht'
  have hNonneg : 0 ≤ P.pivot p' k := integral_nonneg fun _ => sq_nonneg _
  apply lt_of_le_of_ne hNonneg
  intro hz
  have hz' := hz.symm
  have hAE := resStar_ae_zero (population_resStar_integrable (constant_jointBorel H)
    (fun j hj => constant_frozen_growth H hj) hk) hz'
  have hAE' : ∀ᵐ u ∂(P.pop p' k).law,
      inp p'.σ (φ θ') k k u = ∑ j ∈ J, P.coef p' k j * inp p'.σ (φ θ') k j u := by
    have he (u : Row k) (j : ℕ) : inp p'.σ (φ θ') k j u = inp p'.σ (P.freeze p') k j u := by
      by_cases hj : j ≤ k
      · rw [frozen_window_inputAt p' hj]
        simp only [inp,dite_eq_left hj,φ,θ'] <;> rfl
      · simp [inp,hj]
    filter_upwards [hAE] with u hu
    unfold resStar at hu
    simp only [Pi.zero_apply] at hu
    simp only [he,J,hkeep]
    exact sub_eq_zero.mp hu
  obtain ⟨σ,hσ,hσp⟩ := h.1
  obtain ⟨τ,hτ,hτp⟩ := H.1
  have hEq : ∀ᵐ u ∂μ, inp p.σ (φ θ') k k u = ∑ j ∈ J, P.coef p' k j * inp p.σ (φ θ') k j u := by
    rw [hσp]
    apply inp_relation_change_measure le_rfl J
      (fun j hj => ⟨(mem_retained_iff.1 hj).1.le,(mem_retained_iff.1 hj).2.1⟩) (hτ _) hNull.1
    simpa only [hτp] using hAE'
  have hDet : IsUnit (gramMat (Γ θ') J).det := isUnit_iff_ne_zero.2 hd'
  have hc := exact_coefficients_of_ae_of_unit μ J hDet hLp' (P.coef p' k) hEq
  have hResid : ∀ᵐ u ∂μ,
      inp p.σ (φ θ') k k u -
        ∑ j ∈ J, solveMat (Γ θ') J (fun a => Γ θ' a k) j * inp p.σ (φ θ') k j u = 0 := by
    filter_upwards [hEq] with u hu
    rw [sub_eq_zero,hu]
    exact Finset.sum_congr rfl fun j hj => by rw [hc j hj]
  have hInt : (∫ u, (inp p.σ (φ θ') k k u -
      ∑ j ∈ J, solveMat (Γ θ') J (fun a => Γ θ' a k) j * inp p.σ (φ θ') k j u)^2 ∂μ) = 0 :=
    (integral_congr_ae (g := fun _ => 0) (hResid.mono fun u hu => by rw [hu,zero_pow (by norm_num)])).trans (by simp)
  rw [integral_resid_sq hLp' hDet k] at hInt
  have heQ : qF J k (Γ θ') = 0 := by
    unfold qF
    rw [← Finset.sum_subset (show J ⊆ Finset.range k from
      fun j hj => Finset.mem_range.2 (mem_retained_iff.1 hj).1)
        (fun j _ hj => by rw [solveMat_of_not_mem hj,zero_mul])]
    exact hInt
  exact (lt_irrefl _ : ¬ (0 : ℝ) < 0) (by rwa [heQ] at hq')

/-- Prior null-set equivalence extends through a common zero graph or two positive Gaussian sections. -/
lemma constant_population_sameNull_succ (h : ConstantHyp P p K) (h' : ConstantHyp P p' K)
    (hk : k < K) (hN : SameNull (P.pop p k).law (P.pop p' k).law)
    (hzero : P.pivot p k = 0 ↔ P.pivot p' k = 0)
    (hgraph : P.pivot p k = 0 → P.keep p k (cls P.mat P.tr k) = P.keep p' k (cls P.mat P.tr k) ∧
      P.coef p k = P.coef p' k) :
    SameNull (P.pop p (k+1)).law (P.pop p' (k+1)).law := by
  let μ := (P.pop p k).law
  let μ' := (P.pop p' k).law
  let ν := gaussianReal 0 1
  let zeroGraph (u : Row k) := Fin.snoc (α := fun _ => ℝ) u (∑ a ∈ P.keep p k (cls P.mat P.tr k), P.coef p k a * eg u a)
  by_cases hz : P.pivot p k = 0
  · have he : P.keep p k (cls P.mat P.tr k) = P.keep p' k (cls P.mat P.tr k) := (hgraph hz).1
    have hc := (hgraph hz).2
    have hB : Measurable zeroGraph := by
      let g (u : Row k) := ∑ a ∈ P.keep p k (cls P.mat P.tr k), P.coef p k a * eg u a
      have hg : Measurable g := Finset.measurable_sum _ fun j _ => (measurable_eg k j).const_mul _
      exact (measurable_snoc k).comp ((measurable_id (α := Row k)).prodMk hg)
    have hM : (P.pop p (k+1)).law = μ.map zeroGraph := by
      rw [population_step_law]
      change (μ.prod ν).map (stepRow P.mat P.tr p.σ (P.freeze p) p.γ μ) = _
      rw [show stepRow P.mat P.tr p.σ (P.freeze p) p.γ μ = zeroGraph ∘ Prod.fst from funext (fun x => by
        unfold stepRow zeroGraph
        simp only [Function.comp_apply, show qStar P.mat P.tr p.σ (P.freeze p) μ = 0 from hz,
          Real.sqrt_zero,zero_mul,add_zero]
        rw [meanStar_of_qStar_eq_zero (population_resStar_integrable (constant_jointBorel h)
          (fun j hj => constant_frozen_growth h hj) hk) hz]
        rfl)]
      rw [← Measure.map_map hB measurable_fst, Measure.map_fst_prod, measure_univ, one_smul]
    have hM' : (P.pop p' (k+1)).law = μ'.map zeroGraph := by
      rw [population_step_law]
      change (μ'.prod ν).map (stepRow P.mat P.tr p'.σ (P.freeze p') p'.γ μ') = _
      rw [show stepRow P.mat P.tr p'.σ (P.freeze p') p'.γ μ' = zeroGraph ∘ Prod.fst from funext (fun x => by
        unfold stepRow zeroGraph
        simp only [Function.comp_apply, show qStar P.mat P.tr p'.σ (P.freeze p') μ' = 0 from hzero.1 hz,
          Real.sqrt_zero,zero_mul,add_zero]
        rw [meanStar_of_qStar_eq_zero (population_resStar_integrable (constant_jointBorel h')
          (fun j hj => constant_frozen_growth h' hj) hk) (hzero.1 hz)]
        congr 1
        change (∑ a ∈ P.keep p' k (cls P.mat P.tr k), P.coef p' k a * eg x.1 a) = _
        rw [he,hc])]
      rw [← Measure.map_map hB measurable_fst, Measure.map_fst_prod, measure_univ, one_smul]
    rw [hM,hM']
    exact same_null_map hN hB
  · have hq (p : Scales) : 0 ≤ P.pivot p k := integral_nonneg (fun _ => sq_nonneg _)
    have hp : 0 < √(P.pivot p k) := Real.sqrt_pos.2 (lt_of_le_of_ne (hq p) (Ne.symm hz))
    have hp' : 0 < √(P.pivot p' k) :=
      Real.sqrt_pos.2 (lt_of_le_of_ne (hq p') (fun h => hz (hzero.2 h.symm)))
    have hm (s : Scales) (hs : ConstantHyp P s K) :
        Measurable (meanStar P.mat P.tr s.σ (P.freeze s) s.γ (P.pop s k).law) := by
      have hm := ((measurable_pi_apply (Fin.last k)).comp (measurable_population_step (p := s) (constant_jointBorel hs) hk)).comp
        (measurable_id.prodMk (measurable_const : Measurable (fun _ : Row k => (0 : ℝ))))
      change Measurable (fun u : Row k => (stepRow P.mat P.tr s.σ (P.freeze s) s.γ (P.pop s k).law
        (u,0)) (Fin.last k)) at hm
      simpa only [stepRow,Fin.snoc_last,mul_zero,add_zero] using hm
    let φ (s : Scales) (x : Row k × ℝ) :=
      (x.1,meanStar P.mat P.tr s.σ (P.freeze s) s.γ (P.pop s k).law x.1 + √(P.pivot s k)*x.2)
    have hφ (s : Scales) (hs : ConstantHyp P s K) : Measurable (φ s) :=
      measurable_fst.prodMk (((hm s hs).comp measurable_fst).add (measurable_const.mul measurable_snd))
    have hG := gaussian_append_null_sets μ (u := id) measurable_id (hm p h) hp.ne'
    have hG' := gaussian_append_null_sets μ' (u := id) measurable_id (hm p' h') hp'.ne'
    simp only [Measure.map_id] at hG hG'
    have hA : SameNull ((μ.prod ν).map (φ p)) ((μ'.prod ν).map (φ p')) :=
      ⟨hG.1.trans ((hN.1.prod Measure.AbsolutelyContinuous.rfl).trans hG'.2),
       hG'.1.trans ((hN.2.prod Measure.AbsolutelyContinuous.rfl).trans hG.2)⟩
    rw [population_step_law,population_step_law]
    change SameNull ((μ.prod ν).map ((fun x : Row k × ℝ => Fin.snoc (α := fun _ => ℝ) x.1 x.2) ∘ φ p))
      ((μ'.prod ν).map ((fun x : Row k × ℝ => Fin.snoc (α := fun _ => ℝ) x.1 x.2) ∘ φ p'))
    rw [← Measure.map_map (measurable_snoc k) (hφ p h), ← Measure.map_map (measurable_snoc k) (hφ p' h')]
    exact same_null_map hA (measurable_snoc k)

end TensorEngine.BorelFeedback.VarDim
