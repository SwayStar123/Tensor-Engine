import TensorEngine.Proofs.BorelFeedback.VarDim.SpikeFinite
import TensorEngine.Proofs.BorelFeedback.VarDim.SpikeAdmission
import TensorEngine.Proofs.BorelFeedback.VarDim.SpikeMoments

open Set Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate

set_option maxHeartbeats 850000

private abbrev normal := gaussianReal 0 1

private lemma normal_tail_pos (t : ℝ) : 0 < normal.real (Set.Ioi t) := by
  apply ENNReal.toReal_pos _ (measure_ne_top _ _)
  intro h
  have hh := gaussianReal_absolutelyContinuous' 0 one_ne_zero h
  simp at hh

private def gateMass (ρ : ℝ) : ℝ :=
  normal.real {z | ρ ≠ 3/2 ∧ |ρ-3/2|⁻¹ < ρ + √ρ * z}

private lemma gateMass_pos {ρ : ℝ} (hρ : 0 < ρ) (hr : ρ ≠ 3/2) : 0 < gateMass ρ := by
  refine (normal_tail_pos ((|ρ-3/2|⁻¹-ρ)/√ρ)).trans_le (measureReal_mono ?_)
  intro x hx
  exact ⟨hr,sub_lt_iff_lt_add'.1 ((div_lt_iff₀ (Real.sqrt_pos.2 hρ)).1 hx |>.trans_eq (mul_comm _ _))⟩

private lemma gateMass_zero : gateMass (3/2) = 0 := by simp [gateMass]

private lemma gateMass_tendsto :
    Tendsto (fun j => gateMass (((profile6B j).1 1 : ℝ) / (profile6B j).1 0)) atTop (𝓝[>] 0) := by
  let m (j : ℕ) := ((profile6B j).1 0 : ℝ)
  let r (j : ℕ) := ((profile6B j).1 1 : ℝ) / m j
  have hm : Tendsto m atTop atTop := tendsto_natCast_atTop_atTop.comp spike_width
  have hp (j) : 0 < m j := Nat.cast_pos.2 ((profile6B j).2 _)
  have he (j) : r j = 3/2 + 1/m j := spike_ratio j
  have hr (j) : 3/2 < r j := by
    rw [he]
    exact lt_add_of_pos_right _ (one_div_pos.2 (hp j))
  refine tendsto_nhdsWithin_iff.2 ⟨?_,Eventually.of_forall fun j =>
    gateMass_pos (by linarith [hr j] : 0 < r j) (hr j).ne'⟩
  let F (j : ℕ) := {z : ℝ | r j ≠ 3/2 ∧ |r j-3/2|⁻¹ < r j + √(r j)*z}
  have hf (j) : MeasurableSet (F j) :=
    (MeasurableSet.const _).inter (measurableSet_lt measurable_const
        (measurable_const.add (measurable_const.mul (measurable_id (α := ℝ)))))
  have hl (z : ℝ) : Tendsto (fun j => (F j).indicator (fun _ => (1:ℝ)) z) atTop (𝓝 0) := by
    refine tendsto_const_nhds.congr' ?_
    filter_upwards [tendsto_atTop.1 hm (4+2*|z|)] with j hj
    have hu : r j ≤ 3 := by
      have hh := div_le_one_of_le₀ (show 1 ≤ m j by linarith [abs_nonneg z]) (hp j).le
      linarith [he j]
    have hs : √(r j) ≤ 2 := (Real.sqrt_le_iff.2 ⟨by norm_num,by linarith⟩)
    have hz : √(r j)*z ≤ 2*|z| :=
      (mul_le_mul_of_nonneg_left (le_abs_self z) (Real.sqrt_nonneg _)).trans
        (mul_le_mul_of_nonneg_right hs (abs_nonneg _))
    apply Eq.symm
    apply Set.indicator_of_notMem
    intro h
    have hh := h.2
    rw [abs_of_pos (sub_pos.2 (hr j)),show r j-3/2 = 1/m j by linarith [he j],
      one_div,inv_inv] at hh
    linarith
  have h := tendsto_integral_filter_of_dominated_convergence (μ := normal) (f := fun _ => 0)
    (fun _ => 1) (Eventually.of_forall fun j => (measurable_const.indicator (hf j)).aestronglyMeasurable)
    (Eventually.of_forall fun j => ae_of_all _ fun z => by
      simp only [Set.indicator]
      split <;> simp)
    (integrable_const _) (ae_of_all _ hl)
  simp_rw [integral_indicator_const _ (hf _),smul_eq_mul,mul_one,integral_zero] at h
  exact h

private def spikeMoment (α : ℝ) := ∫ z : ℝ, |z| ^ (1+α) ∂normal

private lemma spikeMoment_pos {α : ℝ} (hα : 0 < α) (ha : α ≤ 1) : 0 < spikeMoment α := by
  have hi : Integrable (fun z : ℝ => |z| ^ (1+α)) normal := by
    apply Limits.integrable_of_growth (C := 1) (p := 2)
      (continuous_abs.rpow_const (fun _ => Or.inr (by positivity : 0 ≤ 1+α))).measurable
    intro x
    rw [one_mul,abs_of_nonneg (Real.rpow_nonneg (abs_nonneg _) _)]
    simpa using (rpow_le_one_add_rpow (abs_nonneg x) (by positivity : 0 ≤ 1+α)
      (show 1+α ≤ (2:ℕ) by
        norm_num
        linarith))
  unfold spikeMoment
  refine (integral_pos_iff_support_of_nonneg (fun _ => by positivity) hi).2 ?_
  refine lt_of_lt_of_le (ENNReal.ofReal_pos.2 (normal_tail_pos 1)) ?_
  rw [ofReal_measureReal]
  apply measure_mono
  intro x hx
  exact (Real.rpow_pos_of_pos (abs_pos.2 (zero_lt_one.trans hx).ne') _).ne'

private lemma signed_cross {α v : ℝ} (hα : 0 < α) :
    (∫ z, (√v*z) * signedPower α (√v*z) ∂normal) =
      (√v) ^ (1+α) * spikeMoment α := by
  unfold spikeMoment
  rw [← integral_const_mul]
  apply integral_congr_ae
  refine ae_of_all _ fun z => ?_
  have he (x : ℝ) : x * Real.sign x = |x| := by
    rcases lt_trichotomy x 0 with h|rfl|h
    · simp [Real.sign_of_neg h,abs_of_neg h]
    · simp
    · simp [Real.sign_of_pos h,abs_of_pos h]
  dsimp only
  rw [signedPower,← mul_assoc,he,← Real.mul_rpow (Real.sqrt_nonneg v) (abs_nonneg z),
    abs_mul,abs_of_nonneg (Real.sqrt_nonneg v),Real.rpow_add_of_nonneg (by positivity)
      (by norm_num) (by positivity),Real.rpow_one]

private lemma last_integral {M L K k : ℕ} {P : Program (Fin 2) M L} {p : Scales}
    (hB : P.jointBorel K) (hk : k < K)
    [IsProbabilityMeasure (P.pop p k).law] {a v : ℝ}
    (hm : ∀ u, meanStar P.mat P.tr p.σ (P.freeze p) p.γ (P.pop p k).law u = a)
    (hv : P.pivot p k = v) {g : ℝ → ℝ} (hg : Measurable g) :
    (∫ u, g (u (Fin.last k)) ∂(P.pop p (k+1)).law) = ∫ z, g (a+√v*z) ∂normal := by
  have h : Measurable (fun u : Row (k+1) => g (u (Fin.last k))) := hg.comp (measurable_pi_apply _)
  rw [population_step_law,integral_map (measurable_population_step hB hk).aemeasurable
    h.aestronglyMeasurable]
  unfold Program.pivot at hv
  simp only [stepRow,Fin.snoc_last,hm,hv]
  simpa only [probReal_univ,one_smul] using (integral_fun_snd (μ := (P.pop p k).law) (ν := normal)
    (fun z => g (a+√v*z)))

private lemma single_stein {M L K k j : ℕ} {P : Program (Fin 2) M L} {p : Scales}
    (hB : P.jointBorel K) (hg : ∀ i < K, PolyBounded (P.freeze p i)) (hk : k < K)
    (hs : P.keep p k (oppClass P.mat P.tr k) = {j}) :
    popGram p.σ (P.freeze p) (P.pop p k).law j j * P.stein p k j =
      p.γ k * ∫ u, eg u j * resStar P.mat P.tr p.σ (P.freeze p) (P.pop p k).law u ∂(P.pop p k).law := by
  let S := P.keep p k (oppClass P.mat P.tr k)
  have hj : j ∈ S := by
    rw [show S = {j} from hs]
    exact Finset.mem_singleton_self _
  have hdet := isUnit_det_gramMat_retained (fun i => population_inp_memLp hB hg hk i)
    (show S ⊆ retained P.mat P.tr p.σ (P.freeze p) (P.pop p k).law (oppClass P.mat P.tr k) from subset_rfl)
  have hh := sum_mul_solveMat hdet (fun i => p.γ k *
    ∫ u, eg u i * resStar P.mat P.tr p.σ (P.freeze p) (P.pop p k).law u ∂(P.pop p k).law) hj
  change (∑ i ∈ S, popGram p.σ (P.freeze p) (P.pop p k).law j i * P.stein p k i) = _ at hh
  rw [show S = {j} from hs,Finset.sum_singleton] at hh
  exact hh

private lemma no_same (α : ℝ) (p : Scales) (k : ℕ) (hk : k < 4) :
    let P := program6B α
    P.keep p k (cls P.mat P.tr k) = ∅ := by
  intro P
  apply Finset.eq_empty_of_forall_notMem
  intro i hi
  obtain ⟨hl,he,_⟩ := mem_retained_iff.1 hi
  have hh := (cls_eq_iff P.mat P.tr).1 he
  interval_cases k <;> interval_cases i <;> simp [P,program6B] at hh

private lemma spike_res (α : ℝ) (p : Scales) (k : ℕ) (hk : k < 4) (u : Row k) :
    let P := program6B α
    resStar P.mat P.tr p.σ (P.freeze p) (P.pop p k).law u = p.σ k * P.freeze p k u := by
  intro P
  change inp p.σ (P.freeze p) k k u - ∑ i ∈ P.keep p k (cls P.mat P.tr k),
    P.coef p k i * inp p.σ (P.freeze p) k i u = _
  rw [no_same α p k hk,Finset.sum_empty,sub_zero,inp,dite_eq_left le_rfl]
  rfl

/-- The first return has mean ρ and variance ρ; the fresh third column has variance gateMass ρ. -/
private lemma spike_pass {α ρ : ℝ} (hr : ρ ∈ Set.Icc (1:ℝ) 2)
    (h : RestrictedHyp (program6B α) ((program6B α).balanced ![1,ρ]) 4) :
    let P := program6B α
    let p := P.balanced ![1,ρ]
    (P.pop p 2).θ 0 = ρ ∧ P.pivot p 2 = gateMass ρ ∧
    ∀ g : ℝ → ℝ, Measurable g →
      (∫ u : Row 3, g (u 2) ∂(P.pop p 3).law) = ∫ z, g (√(gateMass ρ)*z) ∂normal := by
  intro P p
  have hB : P.jointBorel 4 := valid_jointBorel (q := .restricted) h
  have hg (i) (hi : i < 4) : PolyBounded (P.freeze p i) := restricted_frozen_growth h hi
  have : IsProbabilityMeasure (P.pop p 1).law := population_probability hB (by decide : 1 ≤ 4)
  have : IsProbabilityMeasure (P.pop p 2).law := population_probability hB (by decide : 2 ≤ 4)
  have hρ := zero_lt_one.trans_le hr.1
  have hs : p.σ 0 = 1 := by
    change √((1:ℝ)/1) = 1
    simp
  have hs' : p.σ 1 = √ρ := by
    change √(ρ/1) = _
    simp
  have ht : p.γ 1 = √ρ := by
    change √(ρ/1) = _
    simp
  have hbox : (![1,ρ] : Fin 2 → ℝ) ∈ ratioBox 2 := by
    refine ⟨?_,0,rfl⟩
    intro i
    fin_cases i
    · norm_num
    · exact hr
  have hp0 : 0 < P.pivot p 0 := (spike_first_return hbox).1
  have hS : P.keep p 1 (oppClass P.mat P.tr 1) = {0} := by
    ext j
    rw [mem_keep_iff_positive hB hg (by decide : 1 < 4),Finset.mem_singleton]
    refine ⟨fun h => by omega,?_⟩
    rintro rfl
    exact ⟨by decide,rfl,hp0⟩
  have h0 (u : Row 1) : inp p.σ (P.freeze p) 1 0 u = 1 := by
    change p.σ 0 * 1 = 1
    rw [hs,one_mul]
  have h1 (u : Row 1) :
      resStar P.mat P.tr p.σ (P.freeze p) (P.pop p 1).law u = √ρ * u 0 := by
    rw [spike_res α p 1 (by decide),hs']
    rfl
  have hsq : (∫ u : Row  1, u 0 ^ 2 ∂(P.pop p 1).law) = 1 := by
    rw [first_unit_integral P p (fun _ => rfl) hs ((measurable_pi_apply 0).pow_const 2)]
    exact integral_sq_std
  have hq : P.pivot p 1 = ρ := by
    change qStar P.mat P.tr p.σ (P.freeze p) (P.pop p 1).law = _
    simp only [qStar,h1,mul_pow,integral_const_mul,hsq,Real.sq_sqrt hρ.le,mul_one]
  have hd : P.stein p 1 0 = ρ := by
    have hh := single_stein hB hg (by decide : 1 < 4) hS
    have he (u : Row 1) : eg u 0 * (√ρ * u 0) = √ρ * u 0 ^ 2 := by
      change u 0 * _ = _
      ring
    simp only [popGram,h0,one_mul,integral_const,probReal_univ,one_smul,h1,he,integral_const_mul,
      hsq,ht,mul_one,← sq,one_pow,Real.sq_sqrt hρ.le] at hh
    exact hh
  have hm (u : Row 1) : meanStar P.mat P.tr p.σ (P.freeze p) p.γ (P.pop p 1).law u = ρ := by
    change (∑ i ∈ P.keep p 1 (cls P.mat P.tr 1), P.coef p 1 i * eg u i) +
      (∑ i ∈ P.keep p 1 (oppClass P.mat P.tr 1), P.stein p 1 i * inp p.σ (P.freeze p) 1 i u) = _
    rw [no_same α p 1 (by decide),Finset.sum_empty,zero_add,hS,Finset.sum_singleton,hd,h0,mul_one]
  have hmean : (P.pop p 2).θ 0 = ρ := by
    refine (windowPopulation_instruction (P := P) p 0 (k := 2) rfl).trans ?_
    change (∫ u : Row 2, u 1 ∂(P.pop p 2).law) = ρ
    refine (last_integral hB (by decide : 1 < 4) hm hq measurable_id).trans ?_
    change (∫ z, ρ + √ρ*z ∂normal) = _
    have hint : Integrable (fun z : ℝ => z) normal :=
      (memLp_id_gaussianReal' (μ := 0) (v := 1) 2 (by simp)).integrable (by norm_num)
    rw [integral_add (integrable_const _) (hint.const_mul _),
      integral_const_mul,integral_id_gaussianReal,mul_zero,add_zero,integral_const,probReal_univ,one_smul]
  have hmass : P.pivot p 2 = gateMass ρ := by
    have hs2 : p.σ 2 = 1 := hs
    let g (x : ℝ) := criticalGate x ρ ^ 2
    have hmg : Measurable g := by
      unfold g criticalGate
      exact (Measurable.ite ((MeasurableSet.const _).inter (measurableSet_lt measurable_const
        measurable_id)) measurable_const measurable_const).pow_const 2
    have hr' (u : Row 2) :
        resStar P.mat P.tr p.σ (P.freeze p) (P.pop p 2).law u ^ 2 = g (u 1) := by
      rw [spike_res α p 2 (by decide),hs2,one_mul]
      change criticalGate (u 1) ((P.pop p 2).θ 0) ^ 2 = _
      rw [hmean]
    change qStar P.mat P.tr p.σ (P.freeze p) (P.pop p 2).law = _
    simp only [qStar,hr']
    refine (last_integral hB (by decide : 1 < 4) hm hq hmg).trans ?_
    let T := {z : ℝ | ρ ≠ 3/2 ∧ |ρ-3/2|⁻¹ < ρ + √ρ*z}
    have hT : MeasurableSet T :=
      (MeasurableSet.const _).inter (measurableSet_lt measurable_const
        (measurable_const.add (measurable_const.mul (measurable_id (α := ℝ)))))
    have he : (fun z => g (ρ + √ρ*z)) = T.indicator (fun _ => (1:ℝ)) := by
      funext z
      simp only [T,g,criticalGate,Set.indicator,Set.mem_ofPred_eq]
      split <;> norm_num
    rw [he,integral_indicator_const _ hT,smul_eq_mul,mul_one]
    rfl
  refine ⟨hmean,hmass,fun g hmg => ?_⟩
  have hempty : P.keep p 2 (oppClass P.mat P.tr 2) = ∅ := by
    apply Finset.eq_empty_of_forall_notMem
    intro i hi
    obtain ⟨hl,he,_⟩ := mem_retained_iff.1 hi
    have hh := ((cls_eq_opp_iff P.mat P.tr).1 he).1
    interval_cases i <;> exact (by decide : (0 : Fin 2) ≠ 1) hh
  have hm' (u : Row 2) : meanStar P.mat P.tr p.σ (P.freeze p) p.γ (P.pop p 2).law u = 0 := by
    change (∑ i ∈ P.keep p 2 (cls P.mat P.tr 2), P.coef p 2 i * eg u i) +
      (∑ i ∈ P.keep p 2 (oppClass P.mat P.tr 2), P.stein p 2 i * inp p.σ (P.freeze p) 2 i u) = _
    rw [no_same α p 2 (by decide),hempty,Finset.sum_empty,Finset.sum_empty,zero_add]
  have hh := last_integral hB (by decide : 2 < 4) hm' hmass hmg
  simp only [zero_add] at hh
  exact hh

/-- On active rows and nonnegative final innovations the Stein shift alone gives a lower bound. -/
private lemma spike_answer {q ρ : ℝ} (hq : 2 < q) (hr : ρ ∈ Set.Icc (1:ℝ) 2) :
    let α := (q-2)/(2*q)
    let P := program6B α
    let p := P.balanced ![1,ρ]
    let v := gateMass ρ
    let a := P.realLimit p 0 (test6B q)
    (v = 0 → a = 0) ∧ (0 < v → (∀ k < 4, 0 < P.pivot p k) ∧
      (spikeMoment α)^q * normal.real (Set.Ioi 0) * v^(1+((1+α)/2-1)*q) ≤ a) := by
  intro α P p v a
  have hbox : (![1,ρ] : Fin 2 → ℝ) ∈ ratioBox 2 := by
    refine ⟨?_,0,rfl⟩
    intro i
    fin_cases i
    · norm_num
    · exact hr
  have hρ := zero_lt_one.trans_le hr.1
  have hs : p.σ 3 = √ρ := by
    change √(ρ/1) = _
    simp
  have ht : p.γ 3 = √ρ := by
    change √(ρ/1) = _
    simp
  have hα : 0 < α := div_pos (by linarith) (by linarith)
  have ha : α ≤ 1 := (div_le_iff₀ (by linarith : 0 < 2*q)).2 (by linarith)
  have hq' : 0 < q := by linarith
  obtain ⟨_,_,hTest,h,_⟩ := spike_admissible q hq _ hbox
  have hB : P.jointBorel 4 := valid_jointBorel (q := .restricted) h
  have hg (i) (hi : i < 4) : PolyBounded (P.freeze p i) := restricted_frozen_growth h hi
  obtain ⟨hθ,hv,hpass⟩ := spike_pass hr h
  let μ := (P.pop p 3).law
  let S := P.keep p 3 (oppClass P.mat P.tr 3)
  let R := resStar P.mat P.tr p.σ (P.freeze p) μ
  let M := meanStar P.mat P.tr p.σ (P.freeze p) p.γ μ
  let J := spikeMoment α
  have hJ : 0 < J := spikeMoment_pos hα ha
  have : IsProbabilityMeasure μ := population_probability hB (by decide : 3 ≤ 4)
  have hS (i : ℕ) : i ∈ S ↔ i = 2 ∧ 0 < v := by
    unfold S
    rw [mem_keep_iff_positive hB hg (by decide : 3 < 4)]
    constructor
    · rintro ⟨hl,he,hp⟩
      have hh := ((cls_eq_opp_iff P.mat P.tr).1 he).1
      interval_cases i
      · exact ((by decide : (0 : Fin 2) ≠ 1) hh).elim
      · exact ((by decide : (0 : Fin 2) ≠ 1) hh).elim
      · exact ⟨rfl,hp.trans_eq hv⟩
    · rintro ⟨rfl,hp⟩
      exact ⟨by decide,rfl,hp.trans_eq hv.symm⟩
  have hR (u : Row 3) : R u = √ρ * signedPower α (u 2) := by
    refine (spike_res α p 3 (by decide) u).trans ?_
    rw [hs]
    rfl
  have hM (u : Row 3) : M u = ∑ i ∈ S, P.stein p 3 i * inp p.σ (P.freeze p) 3 i u := by
    change (∑ i ∈ P.keep p 3 (cls P.mat P.tr 3), P.coef p 3 i * eg u i) + _ = _
    rw [no_same α p 3 (by decide),Finset.sum_empty,zero_add]
    rfl
  let F (u : Row 4) := |u 3|^q
  have hF : Measurable F := (measurable_pi_apply 3).abs.pow_const _
  let Y := stepRow P.mat P.tr p.σ (P.freeze p) p.γ μ
  have hY : Measurable Y := measurable_population_step hB (by decide : 3 < 4)
  have hlast (x : Row 3 × ℝ) : F (Y x) = |M x.1 + √(P.pivot p 3)*x.2|^q := by
    change |Y x (Fin.last 3)|^q = _
    unfold Y stepRow
    rw [Fin.snoc_last]
    rfl
  have hlim : a = ∫ x, F (Y x) ∂μ.prod normal := by
    change (∫ u, F u ∂(P.pop p 4).law) = _
    rw [population_step_law (k := 3)]
    exact integral_map hY.aemeasurable hF.aestronglyMeasurable
  rw [hlim]
  constructor
  · intro hzero
    have hempty : S = ∅ := Finset.eq_empty_of_forall_notMem fun i hi =>
      ((hS i).1 hi).2.ne' hzero
    have hp : P.pivot p 3 = 0 := by
      change (∫ u, R u ^ 2 ∂μ) = 0
      simp only [hR]
      have he := hpass (fun z => (√ρ * signedPower α z)^2)
        ((measurable_const.mul (signed_cont hα).measurable).pow_const 2)
      change gateMass ρ = 0 at hzero
      simp only [hzero,Real.sqrt_zero,zero_mul,show signedPower α 0 = 0 by simp [signedPower],
        mul_zero,zero_pow (by decide : 2 ≠ 0),integral_zero] at he
      exact he
    simp only [hlast,hM,hempty,Finset.sum_empty,hp,Real.sqrt_zero,zero_mul,add_zero,abs_zero,
      Real.zero_rpow hq'.ne',integral_zero]
  intro hvpos
  have hsingle : S = {2} := by
    ext i
    rw [hS,Finset.mem_singleton,and_iff_left hvpos]
  have hcross : (∫ u, eg u 2 * R u ∂μ) = √ρ * ((√v)^(1+α) * J) := by
    have hh := hpass (fun z => z * signedPower α z) (measurable_id.mul (signed_cont hα).measurable)
    rw [signed_cross hα] at hh
    have he (u : Row 3) : eg u 2 * R u = √ρ * (u 2 * signedPower α (u 2)) := by
      rw [hR]
      change u 2 * _ = _
      ring
    simp only [he,integral_const_mul]
    exact congrArg (√ρ * ·) hh
  have hp3 : 0 < P.pivot p 3 := by
    have hnn : 0 ≤ P.pivot p 3 := integral_nonneg fun _ => sq_nonneg _
    by_contra! hle
    have hz : ∀ᵐ u ∂μ, R u = 0 := resStar_ae_zero
      (population_resStar_integrable hB hg (by decide : 3 < 4)) (le_antisymm hle hnn)
    have hN : (∫ u, eg u 2 * R u ∂μ) = 0 :=
      (integral_congr_ae (hz.mono fun u hu => show eg u 2 * R u = (0:ℝ) by rw [hu,mul_zero])).trans
        (integral_zero _ _)
    exact (show 0 < √ρ * ((√v)^(1+α) * J) by positivity).ne' (hcross.symm.trans hN)
  have hp2 : 0 < P.pivot p 2 := hvpos.trans_eq hv.symm
  have hg22 : popGram p.σ (P.freeze p) μ 2 2 = v := by
    refine (scaled_population_gram_stage (p := p) hB (by decide : 2 ≤ 3) (by decide : 3 ≤ 4)
      (by decide : 2 < 4) le_rfl le_rfl).symm.trans ?_
    refine Eq.trans ?_ hv
    change _ = qStar P.mat P.tr p.σ (P.freeze p) (P.pop p 2).law
    simp only [popGram,qStar,resStar,show retained P.mat P.tr p.σ (P.freeze p) (P.pop p 2).law
      (cls P.mat P.tr 2) = ∅ from no_same α p 2 (by decide),Finset.sum_empty,sub_zero,sq]
  have hd : P.stein p 3 2 = ρ * J * v ^ ((1+α)/2-1) := by
    have hh := single_stein hB hg (by decide : 3 < 4) hsingle
    change popGram p.σ (P.freeze p) μ 2 2 * P.stein p 3 2 = p.γ 3 * ∫ u, eg u 2 * R u ∂μ at hh
    rw [hg22,ht,hcross,← mul_assoc,Real.mul_self_sqrt hρ.le,Real.sqrt_eq_rpow,
      ← Real.rpow_mul hvpos.le,show 1/2*(1+α) = (1+α)/2 by ring] at hh
    apply mul_left_cancel₀ hvpos.ne'
    rw [hh,Real.rpow_sub hvpos,Real.rpow_one]
    field_simp
  have hp01 := spike_first_return (α := α) hbox
  refine ⟨?_,?_⟩
  · intro i hi
    interval_cases i
    · exact hp01.1
    · exact hp01.2
    · exact hp2
    · exact hp3
  let T := {u : Row 3 | inp p.σ (P.freeze p) 3 2 u = 1}
  have hT : μ.real T = v := by
    refine Eq.trans ?_ hg22
    have he : T.indicator (fun _ => (1:ℝ)) = fun u =>
        inp p.σ (P.freeze p) 3 2 u * inp p.σ (P.freeze p) 3 2 u := by
      funext u
      have hσ : p.σ 2 = 1 := by
        change √((1:ℝ)/1) = 1
        simp
      have ht' : inp p.σ (P.freeze p) 3 2 u = criticalGate (u 1) ((P.pop p 2).θ 0) := by
        rw [inp,dite_eq_left (by decide : 2 ≤ 3),hσ,one_mul]
        rfl
      simp only [Set.indicator,T,Set.mem_ofPred_eq,ht',criticalGate]
      split <;> norm_num
    have hm : Measurable (inp p.σ (P.freeze p) 3 2) := by
      change Measurable (fun u : Row 3 => p.σ 2 * P.gate 2
        (GenX.restrRow (by decide : 2 ≤ 3) u) (P.pop p 2).θ)
      exact measurable_const.mul ((hB.1.1 2 (by decide)).comp
        ((GenX.measurable_restrRow (by decide : 2 ≤ 3)).prodMk measurable_const))
    have hTm : MeasurableSet T := measurableSet_eq_fun hm measurable_const
    unfold popGram
    rw [← he,integral_indicator_const _ hTm,smul_eq_mul,mul_one]
  let b := J * v ^ ((1+α)/2-1)
  have hb : 0 < b := by
    unfold b
    positivity
  have hi : Integrable (fun x => F (Y x)) (μ.prod normal) := by
    have hi' : Integrable F (P.pop p 4).law := by
      obtain ⟨_,r,hr',C,d,hbound⟩ := hTest.h1.1
      exact (polynomial_population hB hg le_rfl).integrable hF.aestronglyMeasurable
        ⟨C,d,fun u => hbound u (P.pop p 4).θ (by
          change ‖(P.pop p 4).θ - (P.pop p 4).θ‖ ≤ r
          simpa using hr'.le)⟩
    rw [population_step_law (k := 3)] at hi'
    exact hi'.comp_measurable hY
  have hlow : b^q * (v * normal.real (Set.Ioi 0)) ≤ ∫ x, F (Y x) ∂μ.prod normal := by
    apply le_trans _ (mul_meas_ge_le_integral_of_nonneg (ae_of_all _ fun x =>
      show 0 ≤ F (Y x) from Real.rpow_nonneg (abs_nonneg _) _) hi (b^q))
    refine mul_le_mul_of_nonneg_left ?_ (Real.rpow_nonneg hb.le _)
    rw [← hT,← measureReal_prod_prod]
    refine measureReal_mono ?_ (measure_ne_top _ _)
    rintro ⟨u,z⟩ ⟨hu,hz⟩
    change b^q ≤ F (Y (u,z))
    rw [hlast]
    dsimp only
    apply Real.rpow_le_rpow hb.le _ hq'.le
    apply le_abs.mpr
    left
    rw [hM,hsingle,Finset.sum_singleton,show inp p.σ (P.freeze p) 3 2 u = 1 from hu,mul_one,hd,mul_assoc]
    exact (le_mul_of_one_le_left hb.le hr.1).trans
      (le_add_of_nonneg_right (mul_nonneg (Real.sqrt_nonneg _) (show 0 < z from hz).le))
  apply le_trans _ hlow
  unfold b J
  rw [Real.mul_rpow hJ.le (Real.rpow_nonneg hvpos.le _),← Real.rpow_mul hvpos.le,
    Real.rpow_add hvpos,Real.rpow_one]
  exact le_of_eq (by ring)

private lemma spike_schedule (j : ℕ) :
    let n := profile6B j
    let r := (n.1 1 : ℝ)/n.1 0
    3/2 < r ∧ r ≤ 2 ∧ minimumRatios n.1 = ![1,r] ∧ n ∈ widthBox 2 := by
  intro n r
  have hp : (0:ℝ) < n.1 0 := Nat.cast_pos.2 (n.2 _)
  have he : minDim n.1 = n.1 0 := by
    refine le_antisymm (minDim_le _ _) (Finset.le_inf' _ _ fun i _ => ?_)
    fin_cases i
    · exact le_rfl
    · change 2*j+1+1 ≤ 3*j+3+1
      omega
  have hd : (n.1 1 : ℝ) ≤ 2 * n.1 0 := by
    exact_mod_cast (show 3*j+3+1 ≤ 2*(2*j+1+1) by omega)
  refine ⟨?_,(div_le_iff₀ hp).2 hd,?_,?_⟩
  · rw [show r = 3/2 + 1/(n.1 0:ℝ) from spike_ratio j]
    exact lt_add_of_pos_right _ (one_div_pos.2 hp)
  · funext i
    unfold minimumRatios
    rw [he]
    fin_cases i
    · exact div_self hp.ne'
    · rfl
  · intro i
    rw [he]
    fin_cases i
    · exact le_mul_of_one_le_left hp.le one_le_two
    · exact hd

/-- The population spike has probability p and height proportional to p^((α-1)/2). -/
lemma spike_population (q : ℝ) (hq : 2 < q) :
    let P := program6B ((q-2)/(2*q))
    let f := test6B q
    P.realLimit (P.balanced ![1,3/2]) 0 f = 0 ∧
    Tendsto (fun j => P.realLimit (P.balanced (minimumRatios (profile6B j).1)) 0 f) atTop atTop ∧
    (∀ j, let n := profile6B j
      n ∈ widthBox 2 ∧ P.rankEvent (P.balanced (minimumRatios n.1)) .source n 4 = Set.univ) := by
  intro P f
  let α := (q-2)/(2*q)
  let r (j : ℕ) := ((profile6B j).1 1 : ℝ)/(profile6B j).1 0
  have hα : 0 < α := div_pos (by linarith) (by linarith)
  have ha : α ≤ 1 := (div_le_iff₀ (by linarith : 0 < 2*q)).2 (by linarith)
  have hr (j) : r j ∈ Set.Icc (1:ℝ) 2 :=
    ⟨le_trans (by norm_num : (1:ℝ) ≤ 3/2) (spike_schedule j).1.le,(spike_schedule j).2.1⟩
  have hv (j) : 0 < gateMass (r j) :=
    gateMass_pos (zero_lt_one.trans_le (hr j).1) (spike_schedule j).1.ne'
  refine ⟨(spike_answer hq (ρ := 3/2) (by constructor <;> norm_num)).1 gateMass_zero,?_,?_⟩
  · have hneg : 1+((1+α)/2-1)*q < 0 := by
      have hx : α*(2*q) = q-2 := div_mul_cancel₀ _ (by linarith)
      nlinarith
    have hc : 0 < spikeMoment α ^ q * normal.real (Set.Ioi 0) :=
      mul_pos (Real.rpow_pos_of_pos (spikeMoment_pos hα ha) _) (normal_tail_pos _)
    have ht := ((tendsto_rpow_neg_nhdsGT_zero hneg).comp gateMass_tendsto).const_mul_atTop hc
    apply tendsto_atTop_mono _ ht
    intro j
    rw [(spike_schedule j).2.2.1]
    exact ((spike_answer hq (hr j)).2 (hv j)).2
  · intro j n
    refine ⟨(spike_schedule j).2.2.2,Set.eq_univ_of_forall ?_⟩
    intro W k hk hz
    rw [show minimumRatios n.1 = ![1,r j] from (spike_schedule j).2.2.1] at hz
    exact ((((spike_answer hq (hr j)).2 (hv j)).1 k hk).ne' hz).elim

#print axioms spike_population

/-- CE 6B: for every q > 2, a linearly bounded gate and degree-q test give blow-up only in the box claim. -/
theorem vardim_counterexample_6B (q : ℝ) (hq : 2 < q) :
    let α := (q-2)/(2*q)
    let P := program6B α
    let f := test6B q
    SpikeAdmissible α q ∧
    P.realLimit (P.balanced ![1,3/2]) 0 f = 0 ∧
    Tendsto (fun j => P.realLimit (P.balanced (minimumRatios (profile6B j).1)) 0 f) atTop atTop ∧
    (∀ j, let n := profile6B j
      n ∈ widthBox 2 ∧ P.rankEvent (P.balanced (minimumRatios n.1)) .source n 4 = Set.univ) ∧
    Tendsto (fun j => let n := profile6B j
      matsLaw 2 (Width n) {W | P.average .source n 0 f W = 0}) atTop (𝓝 1) := by
  obtain ⟨h₀, hb, hr⟩ := spike_population q hq
  exact ⟨spike_admissible q hq, h₀, hb, hr, spike_finite_off q hq⟩

#print axioms vardim_counterexample_6B

end TensorEngine.BorelFeedback.VarDim
