/- Proof of `route_lex_history_transfer_identity` (`tensor_engine/claims/topk_limit.py`). -/
import Mathlib.MeasureTheory.Measure.Portmanteau
import TensorEngine.Proofs.CLT.VaryingLimit
import TensorEngine.Proofs.TopKLimit.RouteCmpHistoryTransfer

open MeasureTheory Filter Topology Set
open scoped ENNReal

noncomputable section

namespace TensorEngine
open TopKLimit

variable {T B N : ℕ}

private abbrev Field (T B N : ℕ) := Hist T B N × Fin T × Fin B × Fin N → ℝ
private abbrev Coarse (T B N : ℕ) := Hist T B N → Fin T → Fin B → Fin N → ℝ

private def execHist (k : ℕ) (a : Coarse T B N) (d : ℝ) (x : Field T B N) :=
  histRec fun A t b => Ops.routeSel (fun e => a A t b e + d * x (A, t, b, e)) k none

/-- Two-scale keys as a comparison field: the coarse difference where the coarse keys differ, the fine one where
    they tie. -/
private def lexCmp (a : Coarse T B N) (x : Field T B N) : CmpIdx T B N → ℝ := fun i =>
  if a i.1 i.2.1 i.2.2.1 i.2.2.2.1 = a i.1 i.2.1 i.2.2.1 i.2.2.2.2 then
    x (i.1, i.2.1, i.2.2.1, i.2.2.2.1) - x (i.1, i.2.1, i.2.2.1, i.2.2.2.2)
  else a i.1 i.2.1 i.2.2.1 i.2.2.2.1 - a i.1 i.2.1 i.2.2.1 i.2.2.2.2

/-- `lexCmp` plus `d` times the fine difference off the coarse ties: the field of the keys `a + d x`. -/
private def lexCmpAt (a : Coarse T B N) (p : Field T B N × ℝ) : CmpIdx T B N → ℝ := fun i =>
  lexCmp a p.1 i + if a i.1 i.2.1 i.2.2.1 i.2.2.2.1 = a i.1 i.2.1 i.2.2.1 i.2.2.2.2 then 0
    else p.2 * (p.1 (i.1, i.2.1, i.2.2.1, i.2.2.2.1) - p.1 (i.1, i.2.1, i.2.2.1, i.2.2.2.2))

private theorem lexCmp_continuous (a : Coarse T B N) : Continuous (lexCmp a) := by
  refine continuous_pi fun i => ?_
  unfold lexCmp
  split_ifs <;> fun_prop

private theorem lexCmpAt_continuous (a : Coarse T B N) : Continuous (lexCmpAt a) := by
  refine continuous_pi fun i => ?_
  unfold lexCmpAt lexCmp
  split_ifs <;> fun_prop

/-- Scales `1 / d` on coarse ties and `1` elsewhere. -/
private def lexScale (a : Coarse T B N) (d : ℝ) : CmpIdx T B N → ℝ := fun i =>
  if a i.1 i.2.1 i.2.2.1 i.2.2.2.1 = a i.1 i.2.1 i.2.2.1 i.2.2.2.2 then d⁻¹ else 1

private theorem cmpField_lexScale (a : Coarse T B N) {d : ℝ} (hd : d ≠ 0) (x : Field T B N) :
    cmpField (lexScale a d) (fun j => a j.1 j.2.1 j.2.2.1 j.2.2.2 + d * x j) = lexCmpAt a (x, d) := by
  funext i
  simp only [cmpField, lexScale, lexCmpAt, lexCmp]
  split_ifs with h
  · rw [h]
    field_simp
    ring
  · ring

/-- A strict lexicographic history is the strict cut history of its comparison field. -/
private theorem lexCmp_mem_cutRegion {k : ℕ} {a : Coarse T B N} {x : Field T B N} (hx : LexStrictHist k a x) :
    lexCmp a x ∈ cutRegion k (lexHist k a x) := by
  intro t b
  refine ⟨(hx t b).1, fun e he g hg => ?_⟩
  simp only [lexCmp]
  rcases (hx t b).2 e he g hg with hc | ⟨hc, hf⟩
  · rw [if_neg hc.ne', if_neg hc.ne]
    constructor <;> linarith
  · rw [if_pos hc.symm, if_pos hc]
    constructor <;> linarith

private theorem map_lexCmp_strict {k : ℕ} {a : Coarse T B N} {ν : Measure (Field T B N)}
    (hs : ν {x | ¬ LexStrictHist k a x} = 0) : ν.map (lexCmp a) {D | ¬ CutStrictHist k D} = 0 := by
  refine measure_mono_null (t := (⋃ H, cutRegion k H)ᶜ) (fun D hD hU => hD ?_) ?_
  · obtain ⟨H, hH⟩ := mem_iUnion.mp hU
    exact (mem_cutRegion_iff.mp hH).1
  · rw [Measure.map_apply (lexCmp_continuous a).measurable
      (MeasurableSet.iUnion fun H => (cutRegion_open k H).measurableSet).compl]
    exact measure_mono_null (fun x hx hl => hx (mem_iUnion.mpr ⟨_, lexCmp_mem_cutRegion hl⟩)) hs

private theorem measurable_histRec {X : Type*} [MeasurableSpace X]
    (D : X → Hist T B N → Fin T → Fin B → Finset (Fin N))
    (hD : ∀ A t b, Measurable fun x => D x A t b) :
    Measurable fun x => histRec (D x) := by
  suffices hh : ∀ m, Measurable fun x => histUpTo (D x) m from hh T
  intro m
  induction m with
  | zero => exact measurable_const
  | succ m ih =>
    refine Measurable.of_eval fun t => Measurable.of_eval fun b => ?_
    by_cases ht : (t : ℕ) < m
    · simpa only [histUpTo, if_pos ht] using (ih.eval (a := t)).eval (a := b)
    by_cases he : (t : ℕ) = m
    · simp only [histUpTo, if_neg ht, if_pos he]
      exact (measurable_from_prod_countable_left
        (f := fun p : X × Hist T B N => D p.1 p.2 t b) (fun A => hD A t b)).comp
        (measurable_id.prodMk ih)
    · simp only [histUpTo, if_neg ht, if_neg he]
      exact measurable_const

private theorem measurable_execHist (k : ℕ) (a : Coarse T B N) (d : ℝ) :
    Measurable (execHist k a d) := by
  apply measurable_histRec
  intro A t b
  let s (x : Field T B N) (e : Fin N) := a A t b e + d * x (A, t, b, e)
  let cmp (x : Field T B N) (e g : Fin N) := decide (¬ s x e < s x g)
  let pick (p : Fin N → Fin N → Bool) := (((List.finRange N).mergeSort p).take k).toFinset
  have hm : Measurable cmp := by
    refine Measurable.of_eval fun e => Measurable.of_eval fun g => ?_
    have h : MeasurableSet {x | ¬ s x e < s x g} :=
      (measurableSet_lt (by fun_prop : Measurable (fun x => s x e))
        (by fun_prop : Measurable (fun x => s x g))).compl
    have hh : Measurable (fun x : Field T B N => if ¬ s x e < s x g then true else false) :=
      measurable_const.ite h measurable_const
    convert hh using 1
    funext x
    change decide (¬ s x e < s x g) = (if ¬ s x e < s x g then true else false)
    split_ifs with hlt
    · exact decide_eq_false_iff_not.mpr (not_not_intro hlt)
    · exact decide_eq_true hlt
  have hEq : (fun x => Ops.routeSel (s x) k none) = pick ∘ cmp := by
    funext x
    simp [Ops.routeSel, Ops.routeIndices, cmp, pick, Function.comp_def]
  exact hEq ▸ (measurable_of_finite pick).comp hm

private theorem aemeasurable_lexHist (k : ℕ) (a : Coarse T B N) (ν : Measure (Field T B N))
    (hs : ν {x | ¬ LexStrictHist k a x} = 0) : AEMeasurable (lexHist k a) ν := by
  refine ((aemeasurable_cutHist k _ (map_lexCmp_strict hs)).comp_aemeasurable
    (lexCmp_continuous a).measurable.aemeasurable).congr ?_
  filter_upwards [ae_iff.mpr hs] with x hx
  exact (mem_cutRegion_iff.mp (lexCmp_mem_cutRegion hx)).2

variable {Ω : ℕ → Type} [∀ n, MeasurableSpace (Ω n)]
variable (P : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (P n)]

/-- The two-scale history law: `route_cmp_history_transfer` on the comparison field of the keys `a + δ F`. -/
private theorem history_law (k : ℕ) (a : Coarse T B N) (δ : ℕ → ℝ)
    (hδ : ∀ n, 0 < δ n) (hδ0 : Tendsto δ atTop (𝓝 0))
    (F : ∀ n, Ω n → Field T B N)
    (ν : Measure (Field T B N)) [IsProbabilityMeasure ν] (hF : InLawTo P F ν)
    (hs : ν {x | ¬ LexStrictHist k a x} = 0) (H : Hist T B N) :
    Tendsto (fun n => P n {ω | execHist k a (δ n) (F n ω) = H}) atTop (𝓝 (ν {x | lexHist k a x = H})) := by
  have hm := (lexCmp_continuous a).measurable
  have hcvp : Programs.CvP P (fun n _ => δ n) 0 := fun ε hε => by
    refine tendsto_const_nhds.congr' ?_
    filter_upwards [hδ0.eventually (Metric.ball_mem_nhds 0 hε)] with n hn
    have hlt : ¬ ε ≤ |δ n| := not_le.mpr (by simpa [Real.dist_eq] using hn)
    simp [hlt]
  have hlaw := CLT.varying_continuous_comp_prodMk_const (inLawTo_iff_tendstoInDistribution.1 hF)
    (fun n => measurable_const) hcvp (lexCmpAt_continuous a)
  have hZ : (fun ξ => lexCmpAt a (id ξ, 0)) = lexCmp a := by
    funext x i
    simp [lexCmpAt]
  rw [hZ] at hlaw
  have hfun : (fun n ω => cmpField (lexScale a (δ n)) (fun j => a j.1 j.2.1 j.2.2.1 j.2.2.2 + δ n * F n ω j)) =
      fun n ω => lexCmpAt a (F n ω, δ n) := by
    funext n ω
    exact cmpField_lexScale a (hδ n).ne' (F n ω)
  have hD : InLawTo P (fun n ω => cmpField (lexScale a (δ n))
      (fun j => a j.1 j.2.1 j.2.2.1 j.2.2.2 + δ n * F n ω j)) (ν.map (lexCmp a)) := by
    rw [hfun]
    exact inLawTo_iff_tendstoInDistribution.2
      ⟨hlaw.forall_aemeasurable, aemeasurable_id, by simpa only [Measure.map_id] using hlaw.tendsto⟩
  have hr (n : ℕ) (_ : Ω n) (i : CmpIdx T B N) : 0 < lexScale a (δ n) i := by
    unfold lexScale
    split_ifs
    · exact inv_pos.mpr (hδ n)
    · exact one_pos
  have h := (route_cmp_history_transfer_identity_holds k P _ (fun n _ => lexScale a (δ n)) hr _ hD).1
    (map_lexCmp_strict hs) H
  have htarget : ν.map (lexCmp a) {D | cutHist k D = H} = ν {x | lexHist k a x = H} := by
    rw [show ν.map (lexCmp a) {D | cutHist k D = H} = ν.map (lexCmp a) (cutRegion k H) from
      measure_congr (by
        filter_upwards [ae_iff.mpr (map_lexCmp_strict hs)] with D hD
        change (cutHist k D = H) = (D ∈ cutRegion k H)
        rw [mem_cutRegion_iff]
        simp [hD]), Measure.map_apply hm (cutRegion_open k H).measurableSet]
    refine measure_congr ?_
    filter_upwards [ae_iff.mpr hs] with x hx
    have hc := mem_cutRegion_iff.mp (lexCmp_mem_cutRegion hx)
    change (lexCmp a x ∈ cutRegion k H) = (lexHist k a x = H)
    rw [mem_cutRegion_iff, hc.2]
    simp [hc.1]
  rw [← htarget]
  exact h

private theorem integral_finite_readout {X I : Type*} [MeasurableSpace X] [MeasurableSpace I]
    [Fintype I] [MeasurableSingletonClass I] (μ : Measure X) [IsFiniteMeasure μ]
    (Z : X → I) (hZ : AEMeasurable Z μ) (v : I → ℝ) :
    (∫ x, v (Z x) ∂μ) = ∑ i, (μ {x | Z x = i}).toReal * v i := by
  classical
  let Z' := hZ.mk Z
  let S (i : I) := {x | Z' x = i}
  have hm i : MeasurableSet (S i) := hZ.measurable_mk (measurableSet_singleton i)
  have he : ∀ i, μ (S i) = μ {x | Z x = i} := fun i =>
    measure_congr (hZ.ae_eq_mk.symm.mono fun x hx => by simp [S, Z', hx])
  calc
    (∫ x, v (Z x) ∂μ) = ∫ x, ∑ i, (S i).indicator (fun _ => v i) x ∂μ := by
      apply integral_congr_ae
      filter_upwards [hZ.ae_eq_mk] with x hx
      simp [S, indicator_apply, Z', hx]
    _ = _ := by
      rw [integral_finsetSum]
      · apply Finset.sum_congr rfl
        intro i _
        rw [integral_indicator (hm i), setIntegral_const, smul_eq_mul, measureReal_def, he]
      · exact fun i _ => (integrable_const (v i)).indicator (hm i)

omit [∀ n, IsProbabilityMeasure (P n)] in
private theorem readout_measurable {I : Type*} [Fintype I] [MeasurableSpace I]
    [MeasurableSingletonClass I] (X : ∀ n, Ω n → I)
    (hX : ∀ n, AEMeasurable (X n) (P n)) (L : ∀ n, I → Ω n → ℝ)
    (hLm : ∀ n i, AEMeasurable (L n i) (P n)) (n : ℕ) :
    AEMeasurable (fun ω => L n (X n ω) ω) (P n) := by
  have hm : Measurable (fun p : (I → ℝ) × I => p.1 p.2) :=
    measurable_from_prod_countable_left fun i => measurable_pi_apply i
  exact hm.comp_aemeasurable ((AEMeasurable.of_eval fun i => hLm n i).prodMk (hX n))

/-- Bounded tests have vanishing expectation error under finite-history readout replacement. -/
private theorem readout_error {I : Type*} [Fintype I] [MeasurableSpace I]
    [MeasurableSingletonClass I] (X : ∀ n, Ω n → I)
    (hX : ∀ n, AEMeasurable (X n) (P n)) (L : ∀ n, I → Ω n → ℝ)
    (hLm : ∀ n i, AEMeasurable (L n i) (P n)) (ℓ : I → ℝ)
    (hL : ∀ i, Programs.CvP P (fun n => L n i) (ℓ i))
    (g : ℝ → ℝ) (hg : Continuous g) (C : ℝ) (hC : ∀ z, |g z| ≤ C) :
    Tendsto (fun n => (∫ ω, g (L n (X n ω) ω) ∂P n) -
      ∫ ω, g (ℓ (X n ω)) ∂P n) atTop (𝓝 0) := by
  classical
  let D n (ω : Ω n) := g (L n (X n ω) ω) - g (ℓ (X n ω))
  have hmL n : AEMeasurable (fun ω => g (L n (X n ω) ω)) (P n) :=
    hg.measurable.comp_aemeasurable (readout_measurable P X hX L hLm n)
  have hmℓ n : AEMeasurable (fun ω => g (ℓ (X n ω))) (P n) :=
    (measurable_of_finite (g ∘ ℓ)).comp_aemeasurable (hX n)
  have hbdd {n : ℕ} {f : Ω n → ℝ} (hf : AEMeasurable f (P n)) {c : ℝ}
      (hb : ∀ x, |f x| ≤ c) : Integrable f (P n) :=
    (integrable_const c).mono' hf.aestronglyMeasurable
      (Eventually.of_forall fun x => by simpa [Real.norm_eq_abs] using hb x)
  have hD n ω : |D n ω| ≤ 2 * C := by
    exact (abs_sub _ _).trans (by linarith [hC (L n (X n ω) ω), hC (ℓ (X n ω))])
  simp_rw [← integral_sub (hbdd (hmL _) (fun _ => hC _)) (hbdd (hmℓ _) (fun _ => hC _))]
  refine Metric.tendsto_nhds.mpr fun ε hε => ?_
  have hlocal (i : I) : ∃ r > 0, ∀ z, |z - ℓ i| < r → |g z - g (ℓ i)| < ε / 2 := by
    simpa [Real.dist_eq] using
      (Metric.continuousAt_iff.mp (hg.continuousAt (x := ℓ i))) (ε / 2) (by positivity)
  choose r hr hloc using hlocal
  let bad n i := {ω : Ω n | r i ≤ |L n i ω - ℓ i|}
  let U n := ⋃ i, toMeasurable (P n) (bad n i)
  have hU n : MeasurableSet (U n) := MeasurableSet.iUnion fun _ => measurableSet_toMeasurable _ _
  have hu n : P n (U n) ≤ ∑ i, P n (bad n i) := by
    simpa only [measure_toMeasurable, tsum_fintype] using
      (measure_iUnion_le (μ := P n) (fun i : I => toMeasurable (P n) (bad n i)))
  have ht : Tendsto (fun n => ∑ i, P n (bad n i)) atTop (𝓝 0) := by
    simpa only [Finset.sum_const_zero] using
      (tendsto_finsetSum Finset.univ fun i _ => hL i (r i) (hr i))
  have hto : Tendsto (fun n => (P n (U n)).toReal) atTop (𝓝 0) := by
    have hh := tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds ht
      (fun _ => zero_le) hu
    simpa [Function.comp_def] using (ENNReal.tendsto_toReal ENNReal.zero_ne_top).comp hh
  have hc := hto.const_mul (2 * C)
  rw [mul_zero] at hc
  filter_upwards [hc.eventually (gt_mem_nhds (show 0 < ε / 2 by positivity))]
    with n hn
  rw [Real.dist_eq, sub_zero, ← Real.norm_eq_abs]
  calc
    ‖∫ ω, D n ω ∂P n‖ ≤ ∫ ω, ‖D n ω‖ ∂P n := norm_integral_le_integral_norm _
    _ ≤ ∫ ω, ε / 2 + (U n).indicator (fun _ => 2 * C) ω ∂P n := by
      refine integral_mono (hbdd ((hmL n).sub (hmℓ n)) (hD n) |>.norm)
        ((integrable_const _).add ((integrable_const _).indicator (hU n))) fun ω => ?_
      by_cases hw : ω ∈ U n
      · simp only [indicator_of_mem hw, Real.norm_eq_abs]
        exact (hD n ω).trans (by linarith)
      · have hb : ω ∉ bad n (X n ω) :=
          fun hb => hw (mem_iUnion.mpr ⟨X n ω, subset_toMeasurable _ _ hb⟩)
        simpa [indicator_of_notMem hw, Real.norm_eq_abs] using
          (hloc (X n ω) (L n (X n ω) ω) (lt_of_not_ge hb)).le
    _ < ε := by
      rw [integral_add (integrable_const _) ((integrable_const _).indicator (hU n)),
        integral_const, integral_indicator (hU n), setIntegral_const, smul_eq_mul,
        smul_eq_mul, measureReal_def]
      simp only [measure_univ, ENNReal.toReal_one, one_mul, measureReal_def]
      change 2 * C * (P n (U n)).toReal < ε / 2 at hn
      linarith

theorem route_lex_history_transfer_identity_holds : route_lex_history_transfer_identity := by
  intro T B N k _ Ω _ P _ a δ hδ hδ0 F ν _ hF hs L hLm ℓ hL
  classical
  let X n (ω : Ω n) := execHist k a (δ n) (F n ω)
  have hX n : AEMeasurable (X n) (P n) :=
    (measurable_execHist k a (δ n)).comp_aemeasurable (hF.1 n)
  have histLim (H : Hist T B N) :
      Tendsto (fun n => P n {ω | X n ω = H}) atTop (𝓝 (ν {x | lexHist k a x = H})) := by
    exact history_law P k a δ hδ hδ0 F ν hF hs H
  refine ⟨histLim, fun n => readout_measurable P X hX L hLm n, ?_⟩
  intro g hg ⟨C, hC⟩
  have hz := aemeasurable_lexHist k a ν hs
  have hmap : AEMeasurable (ℓ ∘ lexHist k a) ν := (measurable_of_finite ℓ).comp_aemeasurable hz
  change Tendsto _ _ (𝓝 (∫ x, g x ∂ν.map (ℓ ∘ lexHist k a)))
  rw [integral_map hmap hg.measurable.aestronglyMeasurable]
  have hlim : Tendsto (fun n => ∫ ω, g (ℓ (X n ω)) ∂P n) atTop
      (𝓝 (∫ x, g (ℓ (lexHist k a x)) ∂ν)) := by
    have hn (n : ℕ) : (∫ ω, g (ℓ (X n ω)) ∂P n) =
        ∑ H, (P n {ω | X n ω = H}).toReal * g (ℓ H) :=
      integral_finite_readout (P n) (X n) (hX n) (g ∘ ℓ)
    simp_rw [hn]
    change Tendsto _ _ (𝓝 (∫ x, (g ∘ ℓ) (lexHist k a x) ∂ν))
    rw [integral_finite_readout ν _ hz (g ∘ ℓ)]
    exact tendsto_finsetSum Finset.univ fun H _ =>
      ((ENNReal.tendsto_toReal (measure_ne_top _ _)).comp (histLim H)).mul_const (g (ℓ H))
  have ht := (readout_error P X hX L hLm ℓ hL g hg C hC).add hlim
  simpa only [X, execHist, Function.comp_apply, sub_add_cancel, zero_add] using ht

end TensorEngine
