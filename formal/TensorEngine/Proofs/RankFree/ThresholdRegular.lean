import TensorEngine.Proofs.RankFree.Admission
import TensorEngine.Proofs.RankFree.LocalPL
import TensorEngine.Proofs.RankFree.WitnessRegularity
import TensorEngine.Proofs.Programs.Measurable.WitnessLimit
import TensorEngine.Proofs.Programs.General.X.MlpStep

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section
namespace TensorEngine.Programs.RankFree
open StableDeg (mom)

/-- T2-A combines a Lipschitz inexact pivot with a bounded polynomial-threshold gate. -/
def thresholdWitness : Program 2 4 1 where
  mat := fun k => if k = 0 then 0 else 1
  tr := fun k => k == 3
  stage := fun _ => 1
  ordered := fun _ _ _ => le_rfl
  terminal := fun _ _ => by decide
  φ := fun k (u, θ) =>
    if k < 2 then 1
    else if k = 2 then 1 + max (|eg θ 0| - |eg u 1|) 0
    else if 0 < eg u 2 - eg u 1 + (eg u 1) ^ 7 then 1 else 0
  scalar := fun _ => .inl fun (u, _) => eg u 0

private lemma unit_repeat_step {M k t : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool)
    (φ : (a : ℕ) → Row a → ℝ) (ν : Measure (Row k)) [IsProbabilityMeasure ν]
    (ht : t < k) (hcls : cls mat tr t = cls mat tr k)
    (huniq : ∀ a < k, cls mat tr a = cls mat tr k → a = t)
    (hopp : ∀ a < k, cls mat tr a ≠ oppClass mat tr k)
    (htin : ∀ u, inp 1 φ k t u = 1) (hkin : ∀ u, inp 1 φ k k u = 1) :
    Measurable.qStar mat tr 1 φ ν = 0 ∧
    Measurable.stepRow mat tr 1 φ 1 ν =
      fun p => Fin.snoc (α := fun _ => ℝ) p.1 (eg p.1 t) := by
  let Γ := Measurable.popGram 1 φ ν
  have hΓ : Γ t t = 1 := by simp [Γ, Measurable.popGram, htin, probReal_univ]
  have hΓ' : Γ t k = 1 := by simp [Γ, Measurable.popGram, htin, hkin, probReal_univ]
  have hp : cholRec (cls mat tr) Γ t t = 1 := by
    rw [GenX.cholRec_first _ _ (fun a ha he => (Nat.ne_of_lt ha) (huniq a (ha.trans ht) (he.trans hcls))), hΓ,
      Real.sqrt_one]
  have hR : Measurable.retained mat tr 1 φ ν (cls mat tr k) = {t} := by
    ext a
    rw [Measurable.mem_retained_iff, Finset.mem_singleton]
    constructor
    · exact fun h => huniq a h.1 h.2.1
    · intro he
      subst a
      refine ⟨ht, hcls, ?_⟩
      change cholRec (cls mat tr) Γ t t ≠ 0
      rw [hp]
      exact one_ne_zero
  have hO : Measurable.retained mat tr 1 φ ν (oppClass mat tr k) = ∅ := by
    apply Finset.eq_empty_iff_forall_notMem.mpr
    intro a ha
    exact hopp a (Measurable.mem_retained_iff.1 ha).1 (Measurable.mem_retained_iff.1 ha).2.1
  have hG : Measurable.gramMat Γ {t} = 1 := by
    ext i j
    have hi := Finset.mem_singleton.1 i.2
    have hj := Finset.mem_singleton.1 j.2
    have hij : i = j := Subtype.ext (hi.trans hj.symm)
    subst j
    simp [Measurable.gramMat, hi, hΓ]
  have hcoef : Measurable.cStar mat tr 1 φ ν t = 1 := by
    change Measurable.solveMat Γ (Measurable.retained mat tr 1 φ ν (cls mat tr k)) (fun j => Γ j k) t = 1
    rw [hR, Measurable.solveMat, dite_eq_left (Finset.mem_singleton_self t), hG, inv_one, Matrix.one_mulVec]
    exact hΓ'
  have hres (u : Row k) : Measurable.resStar mat tr 1 φ ν u = 0 := by
    simp [Measurable.resStar, hR, hcoef, htin, hkin]
  have hq : Measurable.qStar mat tr 1 φ ν = 0 := by
    simp [Measurable.qStar, hres]
  refine ⟨hq, ?_⟩
  funext p
  simp [Measurable.stepRow, Measurable.meanStar, hq, hR, hO, hcoef]

private lemma fresh_unit_step {M k : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool)
    (φ : (a : ℕ) → Row a → ℝ) (ν : Measure (Row k)) [IsProbabilityMeasure ν]
    (hcls : ∀ a < k, cls mat tr a ≠ cls mat tr k)
    (hopp : ∀ a < k, cls mat tr a ≠ oppClass mat tr k)
    (hkin : ∀ u, inp 1 φ k k u = 1) :
    Measurable.stepRow mat tr 1 φ 1 ν =
      fun p => Fin.snoc (α := fun _ => ℝ) p.1 p.2 := by
  have hR : Measurable.retained mat tr 1 φ ν (cls mat tr k) = ∅ :=
    Finset.eq_empty_iff_forall_notMem.mpr fun a ha =>
      hcls a (Measurable.mem_retained_iff.1 ha).1 (Measurable.mem_retained_iff.1 ha).2.1
  have hO : Measurable.retained mat tr 1 φ ν (oppClass mat tr k) = ∅ :=
    Finset.eq_empty_iff_forall_notMem.mpr fun a ha =>
      hopp a (Measurable.mem_retained_iff.1 ha).1 (Measurable.mem_retained_iff.1 ha).2.1
  have hq : Measurable.qStar mat tr 1 φ ν = 1 := by
    simp [Measurable.qStar, Measurable.resStar, hR, hkin, probReal_univ]
  funext p
  simp [Measurable.stepRow, Measurable.meanStar, hq, hR, hO]

lemma threshold_regular :
    thresholdWitness.gateCont (fun _ => 0) ∧ thresholdWitness.scalarCont (fun _ => 1) ∧
      thresholdWitness.pivot 2 = 0 ∧
      LocalPL 0 (thresholdWitness.φ 2) (fun l => thresholdWitness.star 2 l) ∧
      (∀ᵐ u ∂thresholdWitness.law 3, eg u 2 - eg u 1 + (eg u 1) ^ 7 ≠ 0) := by
  let P := thresholdWitness
  let gauss := ProbabilityTheory.gaussianReal 0 1
  have hf₀ {m : ℕ} (h : 0 < m) : P.frozen m 0 = fun _ => 1 := by
    rw [P.frozen_gate_eq m 0 h]
    rfl
  have hf₁ {m : ℕ} (h : 1 < m) : P.frozen m 1 = fun _ => 1 := by
    rw [P.frozen_gate_eq m 1 h]
    rfl
  have hm₁ (a : ℕ) : Measurable (P.frozen 1 a) := by
    by_cases ha : a = 0
    · subst a
      rw [hf₀ (by decide : 0 < 1)]
      exact measurable_const
    · rw [P.frozen_gate_outside 1 a (by omega)]
      exact measurable_const
  haveI : IsProbabilityMeasure (P.law 1) := Measurable.isProbabilityMeasure_limLaw hm₁ 1
  have hmean₁ : (∫ u : Row 1, u 0 ∂P.law 1) = 0 := by
    rw [Program.law, Measurable.integral_limLaw_one hm₁ (by simp [hf₀ (by decide : 0 < 1)])
      (measurable_pi_apply _)]
    simp [ProbabilityTheory.integral_id_gaussianReal]
  let f (p : Row 1 × ℝ) : Row 2 := Fin.snoc p.1 p.2
  have hf : Measurable f := Measurable.measurable_snoc 1
  have hlaw₂ : P.law 2 = ((P.law 1).prod gauss).map f := by
    change Measurable.limLaw P.mat P.tr 1 (P.frozen 2) 1 2 = _
    rw [Measurable.limLaw, P.law_frozen_prefix (show 1 ≤ 2 by decide)]
    congr 1
    apply fresh_unit_step P.mat P.tr (P.frozen 2) (P.law 1)
    · intro a ha
      have he : a = 0 := by omega
      subst a
      decide
    · intro a ha
      have he : a = 0 := by omega
      subst a
      decide
    · intro u
      simp [inp, hf₁ (by decide : 1 < 2)]
  haveI : IsProbabilityMeasure (P.law 2) := by
    rw [hlaw₂]
    exact (Measure.isProbabilityMeasure_map_iff hf.aemeasurable).2 inferInstance
  have hs₂ : P.star 2 0 = 0 := by
    rw [star_eq_of_lt P (by decide : 0 < count 1 P.stage 2)]
    change (∫ u : Row 2, u 0 ∂P.law 2) = 0
    rw [hlaw₂, integral_map hf.aemeasurable (measurable_pi_apply _).aestronglyMeasurable]
    change (∫ p : Row 1 × ℝ, p.1 0 ∂(P.law 1).prod gauss) = 0
    rw [← integral_map (f := fun u : Row 1 => u 0) measurable_fst.aemeasurable
      (measurable_pi_apply (0 : Fin 1)).aestronglyMeasurable, Measure.map_fst_prod, measure_univ, one_smul]
    exact hmean₁
  have hproj : (P.law 2).map (fun u => eg u 1) = gauss := by
    rw [hlaw₂, Measure.map_map (Measurable.measurable_eg 2 1) hf]
    change ((P.law 1).prod gauss).map Prod.snd = gauss
    simp
  have hnonzero : ∀ᵐ u ∂P.law 2, eg u 1 ≠ 0 := by
    apply ae_iff.2
    have hset : {u : Row 2 | ¬ eg u 1 ≠ 0} = (fun u => eg u 1) ⁻¹' ({0} : Set ℝ) := by
      ext u
      simp
    rw [hset]
    rw [← Measure.map_apply (Measurable.measurable_eg 2 1) (measurableSet_singleton _), hproj]
    letI := ProbabilityTheory.nullSingletonClass_gaussianReal (μ := 0) (v := 1) one_ne_zero
    exact measure_singleton _
  have hf₂ : P.frozen 3 2 = fun _ => 1 := by
    rw [P.frozen_gate_eq 3 2 (by decide)]
    funext u
    change 1 + max (|P.star 2 0| - |eg u 1|) 0 = 1
    rw [hs₂, abs_zero, zero_sub, max_eq_right (neg_nonpos.mpr (abs_nonneg (eg u 1))), add_zero]
  have hreplay : Measurable.qStar P.mat P.tr 1 (P.frozen 3) (P.law 2) = 0 ∧
      Measurable.stepRow P.mat P.tr 1 (P.frozen 3) 1 (P.law 2) =
        fun p => Fin.snoc (α := fun _ => ℝ) p.1 (eg p.1 1) := by
    apply unit_repeat_step P.mat P.tr (P.frozen 3) (P.law 2) (t := 1) (by decide) (by decide)
    · intro a ha he
      interval_cases a
      · exact ((by decide : cls P.mat P.tr 0 ≠ cls P.mat P.tr 2) he).elim
      · rfl
    · intro a ha
      interval_cases a <;> decide
    · intro u
      simp [inp, hf₁ (by decide : 1 < 3)]
    · intro u
      simp [inp, hf₂]
  let d (u : Row 2) : Row 3 := Fin.snoc u (eg u 1)
  have hd : Measurable d := (Measurable.measurable_snoc 2).comp (measurable_id.prodMk (Measurable.measurable_eg 2 1))
  have hlaw₃ : P.law 3 = (P.law 2).map d := by
    change Measurable.limLaw P.mat P.tr 1 (P.frozen 3) 1 3 = _
    rw [Measurable.limLaw, P.law_frozen_prefix (by decide : 2 ≤ 3), hreplay.2]
    change ((P.law 2).prod gauss).map (d ∘ Prod.fst) = _
    rw [← Measure.map_map hd measurable_fst, Measure.map_fst_prod, measure_univ, one_smul]
  haveI : IsProbabilityMeasure (P.law 3) := by
    rw [hlaw₃]
    exact (Measure.isProbabilityMeasure_map_iff hd.aemeasurable).2 inferInstance
  let τ (u : Row 3) := eg u 2 - eg u 1 + (eg u 1) ^ 7
  have hτ : Measurable τ :=
    ((Measurable.measurable_eg 3 2).sub (Measurable.measurable_eg 3 1)).add
      ((Measurable.measurable_eg 3 1).pow_const _)
  have hno : ∀ᵐ u ∂P.law 3, τ u ≠ 0 := by
    have hm : MeasurableSet {u : Row 3 | τ u ≠ 0} :=
      (measurableSet_eq_fun hτ (measurable_const (a := (0 : ℝ)))).compl
    rw [hlaw₃, ae_map_iff hd.aemeasurable hm]
    filter_upwards [hnonzero] with u hu
    change eg (d u) 2 - eg (d u) 1 + (eg (d u) 1) ^ 7 ≠ 0
    simpa only [d, eg, dite_eq_left (by decide : 1 < 2), dite_eq_left (by decide : 1 < 3),
      dite_eq_left (by decide : 2 < 3), show (⟨2, by decide⟩ : Fin 3) = Fin.last 2 from rfl,
      show (⟨1, by decide⟩ : Fin 3) = Fin.castSucc ⟨1, by decide⟩ from rfl,
      Fin.snoc_last, Fin.snoc_castSucc, sub_self, zero_add] using pow_ne_zero 7 hu
  have hlast : HCont 0 (P.φ 3) (P.law 3) (fun a => P.star 3 a) := by
    change HCont 0 (fun w : Row 3 × Row (count 1 P.stage 3) => if 0 < τ w.1 then 1 else 0)
      (P.law 3) _
    refine ⟨Measurable.ite (measurableSet_lt measurable_const (hτ.comp measurable_fst))
      measurable_const measurable_const, ⟨1, zero_lt_one, 1, zero_le_one, ?_⟩, ?_⟩
    · intro u a _
      change |if 0 < τ u then (1 : ℝ) else 0| ≤ 1 * (1 + ‖u‖) ^ 0
      split_ifs <;> norm_num
    · let B (u : Row 3) : ℝ := 9 * (1 + ‖u‖) ^ 6
      let D (r : ℝ) (u : Row 3) : ℝ := if |τ u| ≤ r * B u then 1 else 0
      have hm (r : ℝ) : Measurable (D r) := by
        refine Measurable.ite (measurableSet_le hτ.abs ?_) measurable_const measurable_const
        unfold B
        fun_prop
      have hd₀ (r : ℝ) (u : Row 3) : 0 ≤ D r u := by unfold D; split_ifs <;> norm_num
      have hd₁ (r : ℝ) (u : Row 3) : D r u ≤ 1 := by unfold D; split_ifs <;> norm_num
      have hδ (r : ℝ) (hr : r ≤ 1) {u v : Row 3} (huv : ‖v - u‖ ≤ r) :
          |τ v - τ u| ≤ r * B u := by
        have hr₀ := (norm_nonneg _).trans huv
        have hnorm : ‖v‖ ≤ 1 + ‖u‖ := by linarith [norm_sub_norm_le v u]
        have h1 := (abs_eg_sub_le_norm v u 1).trans huv
        have h2 := (abs_eg_sub_le_norm v u 2).trans huv
        have hm : max |eg v 1| |eg u 1| ≤ 1 + ‖u‖ :=
          max_le ((abs_eg_le_norm _ _).trans hnorm) ((abs_eg_le_norm _ _).trans (by linarith))
        have hpow : |(eg v 1) ^ 7 - (eg u 1) ^ 7| ≤ r * 7 * (1 + ‖u‖) ^ 6 := by
          refine (abs_pow_sub_pow_le (a := eg v 1) (b := eg u 1) (n := 7)).trans ?_
          exact mul_le_mul (mul_le_mul h1 (by norm_num) (by positivity) hr₀) (pow_le_pow_left₀ (by positivity) hm _) (by positivity) (by positivity)
        have hc : 1 ≤ (1 + ‖u‖) ^ 6 := one_le_pow₀ (by linarith [norm_nonneg u])
        calc
          _ ≤ |eg v 2 - eg u 2| + |eg v 1 - eg u 1| + |(eg v 1) ^ 7 - (eg u 1) ^ 7| := by
            have he : τ v - τ u =
                ((eg v 2 - eg u 2) - (eg v 1 - eg u 1)) + ((eg v 1) ^ 7 - (eg u 1) ^ 7) := by
              dsimp [τ]
              ring
            rw [he]
            refine (abs_add_le _ _).trans (add_le_add ?_ le_rfl)
            simpa only [sub_zero, zero_sub, abs_neg] using
              abs_sub_le (eg v 2 - eg u 2) 0 (eg v 1 - eg u 1)
          _ ≤ _ := by dsimp [B]; nlinarith [mul_nonneg hr₀ (sub_nonneg.mpr hc)]
      refine ⟨1, zero_lt_one, 1, zero_le_one, D, ?_, ?_, ?_⟩
      · exact fun r _ => ⟨hm r, fun u => ⟨hd₀ r u, by simpa using hd₁ r u⟩⟩
      · have he : Tendsto (fun r => ∫ u, D r u ∂P.law 3) (𝓝[>] 0) (𝓝 (∫ _u : Row 3, (0 : ℝ) ∂P.law 3)) := by
          have hB : ∀ᶠ r in 𝓝[>] (0 : ℝ), ∀ᵐ u ∂P.law 3, ‖D r u‖ ≤ 1 :=
            Filter.Eventually.of_forall (fun r => Filter.Eventually.of_forall (fun u => by
              simpa only [Real.norm_eq_abs, abs_of_nonneg (hd₀ r u)] using hd₁ r u))
          refine tendsto_integral_filter_of_dominated_convergence (F := D) (fun _ => 1)
            (.of_forall (fun r => (hm r).aestronglyMeasurable)) hB (integrable_const 1) ?_
          filter_upwards [hno] with u hu
          have ht : Tendsto (fun r => r * B u) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
            have H : Continuous fun r : ℝ => r * B u := continuous_id.mul continuous_const
            simpa only [zero_mul] using (H.continuousAt (x := (0 : ℝ))).tendsto.mono_left
              nhdsWithin_le_nhds
          apply tendsto_const_nhds.congr'
          filter_upwards [ht.eventually (Iio_mem_nhds (abs_pos.mpr hu))] with r hr
          simp [D, not_le.mpr hr]
        simpa using he
      · filter_upwards with u r hr v a hv ha
        have hbound := hδ r hr.2 hv
        by_cases hu : 0 < τ u <;> by_cases hv' : 0 < τ v
        · simp [hu, hv', hd₀]
        · have hgate : |τ u| ≤ r * B u := by
            rw [abs_of_pos hu]
            rw [abs_of_nonpos (by linarith)] at hbound
            linarith
          simp [hu, hv', D, hgate]
        · have hgate : |τ u| ≤ r * B u := by
            rw [abs_of_nonpos (not_lt.mp hu)]
            rw [abs_of_nonneg (by linarith)] at hbound
            linarith
          simp [hu, hv', D, hgate]
        · simp [hu, hv', hd₀]
  have hmidPL : LocalPL 0 (P.φ 2) (fun l => P.star 2 l) := by
    change LocalPL 0 (fun w : Row 2 × Row (count 1 P.stage 2) => 1 + max (|eg w.2 0| - |eg w.1 1|) 0) _
    have hm₁ : Measurable (fun w : Row 2 × Row (count 1 P.stage 2) => eg w.2 0) :=
      (Measurable.measurable_eg _ _).comp measurable_snd
    have hm₂ : Measurable (fun w : Row 2 × Row (count 1 P.stage 2) => eg w.1 1) :=
      (Measurable.measurable_eg _ _).comp measurable_fst
    refine ⟨measurable_const.add ((hm₁.abs.sub hm₂.abs).max measurable_const), 1,
      zero_lt_one, 1, zero_le_one, fun u v a b _ _ => ?_⟩
    rw [add_sub_add_left_eq_sub]
    have hh := abs_max_sub_max_le_abs (|eg a 0| - |eg u 1|) (|eg b 0| - |eg v 1|) 0
    have he : (|eg a 0| - |eg u 1|) - (|eg b 0| - |eg v 1|) =
      (|eg a 0| - |eg b 0|) - (|eg u 1| - |eg v 1|) := by ring
    rw [he] at hh
    have ha := (abs_abs_sub_abs_le_abs_sub (eg a 0) (eg b 0)).trans (abs_eg_sub_le_norm a b 0)
    have hb := (abs_abs_sub_abs_le_abs_sub (eg u 1) (eg v 1)).trans (abs_eg_sub_le_norm u v 1)
    have hi := hh.trans ((show _ ≤ |(|eg a 0| - |eg b 0|)| + |(|eg u 1| - |eg v 1|)| by
      simpa only [sub_zero, zero_sub, abs_neg] using
        abs_sub_le (|eg a 0| - |eg b 0|) 0 (|eg u 1| - |eg v 1|)).trans (add_le_add ha hb))
    simp only [pow_zero, one_mul]
    linarith [norm_nonneg (u - v), norm_nonneg (a - b)]
  have hmid : HCont 0 (P.φ 2) (P.law 2) (fun l => P.star 2 l) := by
    refine ⟨hmidPL.1, ⟨1, zero_lt_one, 2, by norm_num, ?_⟩, ?_⟩
    · intro u a ha
      have hθ : |eg a 0| ≤ 1 := by
        simpa [eg, hs₂] using (abs_eg_sub_le_norm a (fun l => P.star 2 l) 0).trans ha
      change |1 + max (|eg a 0| - |eg u 1|) 0| ≤ _
      rw [abs_of_nonneg (by positivity), pow_zero, mul_one]
      have ht : max (|eg a 0| - |eg u 1|) 0 ≤ 1 :=
        max_le (by linarith [abs_nonneg (eg u 1)]) zero_le_one
      linarith
    · have hh (u v : Row 2) (a b : Row (count 1 P.stage 2)) :
          |P.φ 2 (u, a) - P.φ 2 (v, b)| ≤ ‖u - v‖ + ‖a - b‖ := by
        -- Same elementary Lipschitz bound as in hmidPL, with no cube restriction.
        change |1 + max (|eg a 0| - |eg u 1|) 0 - (1 + max (|eg b 0| - |eg v 1|) 0)| ≤ _
        rw [add_sub_add_left_eq_sub]
        have he : (|eg a 0| - |eg u 1|) - (|eg b 0| - |eg v 1|) =
            (|eg a 0| - |eg b 0|) - (|eg u 1| - |eg v 1|) := by ring
        exact (abs_max_sub_max_le_abs _ _ _).trans (by
          rw [he]
          refine (show _ ≤ |(|eg a 0| - |eg b 0|)| + |(|eg u 1| - |eg v 1|)| by
            simpa only [sub_zero, zero_sub, abs_neg] using
              abs_sub_le (|eg a 0| - |eg b 0|) 0 (|eg u 1| - |eg v 1|)).trans (by
            linarith [(abs_abs_sub_abs_le_abs_sub (eg a 0) (eg b 0)).trans (abs_eg_sub_le_norm a b 0),
              (abs_abs_sub_abs_le_abs_sub (eg u 1) (eg v 1)).trans (abs_eg_sub_le_norm u v 1)]))
      apply oscillation_of_modulus (fun r => 2 * r)
      · intro r hr
        constructor <;> linarith [hr.1, hr.2]
      · fun_prop
      · simp
      · intro u r hr v a hv ha
        simp only [pow_zero, mul_one]
        exact (hh ..).trans (by linarith)
  have hpiv : P.pivot 2 = 0 := by
    unfold Program.pivot
    have he (u : Row 2) : inp 1 (P.frozen 4) 2 2 u = 1 := by
      rw [inp, dite_eq_left le_rfl, P.frozen_gate_eq 4 2 (by decide)]
      change 1 * (1 + max (|P.star 2 0| - |eg u 1|) 0) = 1
      simp [hs₂]
    exact (unit_repeat_step P.mat P.tr (P.frozen 4) (P.law 2)
      (t := 1) (by decide) (by decide)
      (by intro a ha hc; interval_cases a; exact ((by decide : cls P.mat P.tr 0 ≠ cls P.mat P.tr 2) hc).elim; rfl)
      (by intro a ha; interval_cases a <;> decide)
      (by intro u; simp [inp, hf₁ (by decide : 1 < 4)]) he).1
  refine ⟨?_, ?_, hpiv, hmidPL, hno⟩
  · intro k hk
    interval_cases k
    · change HCont 0 (fun _ : Row 0 × Row (count 1 P.stage 0) => 1) _ _
      exact ⟨measurable_const, ⟨1, zero_lt_one, 1, zero_le_one, by simp⟩,
        1, zero_lt_one, 0, le_rfl, (fun _ _ => 0), (by simp), (by simp), Filter.Eventually.of_forall (by simp)⟩
    · change HCont 0 (fun _ : Row 1 × Row (count 1 P.stage 1) => 1) _ _
      exact ⟨measurable_const, ⟨1, zero_lt_one, 1, zero_le_one, by simp⟩,
        1, zero_lt_one, 0, le_rfl, (fun _ _ => 0), (by simp), (by simp), Filter.Eventually.of_forall (by simp)⟩
    · exact hmid
    · exact hlast
  · intro l hl
    have he : l = 0 := by omega
    subst l
    have hp : Measurable.PolyMoments (P.law 1) :=
      Measurable.polyMoments_limLaw (fun a => by
        by_cases ha : a = 0
        · subst a; rw [hf₀ (by decide : 0 < 1)]; exact measurable_const
        · rw [P.frozen_gate_outside 1 a (by omega)]; exact measurable_const)
        (fun a => by
          by_cases ha : a = 0
          · subst a; rw [hf₀ (by decide : 0 < 1)]; exact Measurable.PolyBounded.const _
          · rw [P.frozen_gate_outside 1 a (by omega)]; exact Measurable.PolyBounded.const _) 1
    change HCont 1 (fun w : Row 1 × Row 0 => eg w.1 0) (P.law 1) (fun _ => 0)
    simpa using local_pl_hcont hp (localPL_add_eg (k := 1) (p := 0) 0 0 (fun _ : Fin 0 => 0) false)

end TensorEngine.Programs.RankFree
