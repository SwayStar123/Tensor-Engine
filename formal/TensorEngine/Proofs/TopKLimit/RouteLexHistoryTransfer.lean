/- Proof of `route_lex_history_transfer_identity` (`tensor_engine/claims/topk_limit.py`). -/
import TensorEngine.Generated.TopKLimit
import TensorEngine.Proofs.RouteFlips.TwoScale
import Mathlib.MeasureTheory.Measure.Portmanteau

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

/-- It is enough to check a proposed history at its own prefixes. -/
private theorem histRec_eq_of_prefix
    (D : Hist T B N → Fin T → Fin B → Finset (Fin N)) (H : Hist T B N)
    (h : ∀ t b, D (prefixH H t) t b = H t b) : histRec D = H := by
  have aux (m : ℕ) : histUpTo D m = fun (t : Fin T) (b : Fin B) => if (t : ℕ) < m then H t b else ∅ := by
    induction m with
    | zero => simp [histUpTo]
    | succ m ih =>
      funext t b
      rw [histUpTo, ih]
      by_cases ht : (t : ℕ) < m
      · simp [ht, ht.trans (Nat.lt_succ_self _)]
      · by_cases he : (t : ℕ) = m
        · have hp : (fun (t' : Fin T) (b' : Fin B) => if (t' : ℕ) < m then H t' b' else ∅) = prefixH H t := by
            subst m
            rfl
          simp only [if_neg ht, if_pos he]
          rw [hp, h, if_pos (by omega)]
        · have hn : ¬ (t : ℕ) < m + 1 := by omega
          simp [ht, he, hn]
  funext t b
  simp [histRec, aux, t.isLt]

private theorem lexSel_eq_of_strict {k : ℕ} {S : Finset (Fin N)} {c f : Fin N → ℝ}
    (h : LexStrictTop k S c f) : lexSel k c f = S := by
  classical
  unfold lexSel
  rw [dif_pos (show ∃ A, LexStrictTop k A c f from ⟨S, h⟩)]
  generalize_proofs hp
  have hA := hp.choose_spec
  apply Finset.eq_of_subset_of_card_le _ (hA.1.trans h.1.symm).ge
  intro e he
  by_contra hes
  obtain ⟨g, hg, hga⟩ : ∃ g ∈ S, g ∉ hp.choose := by
    by_contra hn
    push Not at hn
    exact hes (Finset.eq_of_subset_of_card_le hn (hA.1.trans h.1.symm).le ▸ he)
  rcases hA.2 e he g hga with hc | ⟨hc, hf⟩ <;>
    rcases h.2 g hg e hes with hc' | ⟨hc', hf'⟩ <;> linarith

private def strictRegion (k : ℕ) (a : Coarse T B N) (H : Hist T B N) :
    Set (Field T B N) :=
  {x | ∀ t b, LexStrictTop k (H t b) (a (prefixH H t) t b)
    (fun e => x (prefixH H t, t, b, e))}

private theorem mem_strictRegion_iff {k : ℕ} {a : Coarse T B N} {H : Hist T B N}
    {x : Field T B N} : x ∈ strictRegion k a H ↔ LexStrictHist k a x ∧ lexHist k a x = H := by
  constructor
  · intro hx
    have hh : lexHist k a x = H :=
      histRec_eq_of_prefix _ H fun t b => lexSel_eq_of_strict (hx t b)
    exact ⟨by simpa [LexStrictHist, hh, strictRegion] using hx, hh⟩
  · rintro ⟨hx, rfl⟩
    exact hx

/-- At the positive endpoint `d` require a strict perturbed cutoff as well. -/
private def stableRegion (k : ℕ) (a : Coarse T B N) (H : Hist T B N) (d : ℝ) :
    Set (Field T B N) :=
  {x ∈ strictRegion k a H | ∀ t b e, e ∈ H t b → ∀ g, g ∉ H t b →
    a (prefixH H t) t b g + d * x (prefixH H t, t, b, g) <
      a (prefixH H t) t b e + d * x (prefixH H t, t, b, e)}

private theorem stableRegion_open (k : ℕ) (a : Coarse T B N) (H : Hist T B N) (d : ℝ) :
    IsOpen (stableRegion k a H d) := by
  have allOpen {ι : Type} [Finite ι] {p : ι → Field T B N → Prop}
      (h : ∀ i, IsOpen {x | p i x}) : IsOpen {x | ∀ i, p i x} := by
    simpa only [← Set.ofPred_forall] using isOpen_iInter_of_finite h
  have impOpen {p : Prop} {q : Field T B N → Prop} (hq : IsOpen {x | q x}) :
      IsOpen {x | p → q x} := by
    classical
    by_cases hp : p <;> simp [hp, hq]
  apply IsOpen.inter
  · unfold strictRegion LexStrictTop
    refine allOpen (p := fun (t : Fin T) x => _) ?_
    intro t
    refine allOpen (p := fun (b : Fin B) x => _) ?_
    intro b
    apply IsOpen.inter
    · change IsOpen {x : Field T B N | (H t b).card = k}
      by_cases hc : (H t b).card = k <;> simp [hc]
    refine allOpen (p := fun (e : Fin N) x => _) ?_
    intro e
    apply impOpen
    refine allOpen (p := fun (g : Fin N) x => _) ?_
    intro g
    apply impOpen
    by_cases hlt : a (prefixH H t) t b g < a (prefixH H t) t b e
    · simp [hlt]
    by_cases heq : a (prefixH H t) t b g = a (prefixH H t) t b e
    · simpa [hlt, heq] using
        (isOpen_lt (continuous_apply (prefixH H t, t, b, g))
          (continuous_apply (prefixH H t, t, b, e)) :
          IsOpen {x : Field T B N | x (prefixH H t, t, b, g) < x (prefixH H t, t, b, e)})
    · simp [hlt, heq]
  · refine allOpen (p := fun (t : Fin T) x => _) ?_
    intro t
    refine allOpen (p := fun (b : Fin B) x => _) ?_
    intro b
    refine allOpen (p := fun (e : Fin N) x => _) ?_
    intro e
    apply impOpen
    refine allOpen (p := fun (g : Fin N) x => _) ?_
    intro g
    apply impOpen
    exact isOpen_lt (by fun_prop) (by fun_prop)

/-- Shrinking the scale preserves the endpoint inequality: a favorable fine difference helps,
    and an unfavorable one is multiplied by a smaller positive number. -/
private theorem stableRegion_mono {k : ℕ} {a : Coarse T B N} {H : Hist T B N}
    {d d' : ℝ} (hd' : 0 < d') (hle : d' ≤ d) :
    stableRegion k a H d ⊆ stableRegion k a H d' := by
  intro x hx
  refine ⟨hx.1, fun t b e he g hg => ?_⟩
  have hco := (hx.1 t b).2 e he g hg
  have hend := hx.2 t b e he g hg
  by_cases hf : x (prefixH H t, t, b, g) < x (prefixH H t, t, b, e)
  · have hc : a (prefixH H t) t b g ≤ a (prefixH H t) t b e :=
      hco.elim le_of_lt (fun h => h.1.le)
    exact add_lt_add_of_le_of_lt hc (mul_lt_mul_of_pos_left hf hd')
  · change _ + d' * _ < _ + d' * _
    linarith [mul_nonneg (sub_nonneg.mpr hle) (sub_nonneg.mpr (le_of_not_gt hf))]

private theorem exec_of_stable {k : ℕ} {a : Coarse T B N} {H : Hist T B N}
    {d : ℝ} {x : Field T B N} (hx : x ∈ stableRegion k a H d) :
    execHist k a d x = H := by
  apply histRec_eq_of_prefix
  intro t b
  exact RouteFlips.routeSel_comp_eq_of_strictTopK k (H t b) _ id strictMono_id
    ⟨(hx.1 t b).1, hx.2 t b⟩

private def endpoint (m : ℕ) : ℝ := 1 / ((m : ℝ) + 1)

private theorem endpoint_pos (m : ℕ) : 0 < endpoint m := by unfold endpoint; positivity

private theorem endpoint_lim : Tendsto endpoint atTop (𝓝 0) := by
  have h : Tendsto (fun m : ℕ => (m : ℝ) + 1) atTop atTop :=
    tendsto_atTop_add_const_right atTop (1 : ℝ) tendsto_natCast_atTop_atTop
  change Tendsto (fun m : ℕ => 1 / ((m : ℝ) + 1)) atTop (𝓝 0)
  simpa only [one_div, Pi.inv_def] using h.inv_tendsto_atTop

private theorem strictRegion_eq_iUnion (k : ℕ) (a : Coarse T B N) (H : Hist T B N) :
    strictRegion k a H = ⋃ m, stableRegion k a H (endpoint m) := by
  ext x
  simp only [Set.mem_iUnion]
  constructor
  · intro hx
    have allEventually {ι : Type} [Finite ι] {p : ι → ℕ → Prop}
        (h : ∀ i, ∀ᶠ m in atTop, p i m) : ∀ᶠ m in atTop, ∀ i, p i m :=
      eventually_all.mpr h
    have hev : ∀ᶠ m in atTop, x ∈ stableRegion k a H (endpoint m) := by
      refine (Eventually.of_forall fun _ => hx).and ?_
      refine allEventually (p := fun (t : Fin T) m => _) ?_
      intro t
      refine allEventually (p := fun (b : Fin B) m => _) ?_
      intro b
      refine allEventually (p := fun (e : Fin N) m => _) ?_
      intro e
      by_cases he : e ∈ H t b
      · simp only [he, true_implies]
        refine allEventually (p := fun (g : Fin N) m => _) ?_
        intro g
        by_cases hg : g ∉ H t b
        · simp only [hg, not_false_eq_true, true_implies]
          rcases (hx t b).2 e he g hg with hc | ⟨hc, hf⟩
          · have hcont : Continuous fun d : ℝ =>
                a (prefixH H t) t b e + d * x (prefixH H t, t, b, e) -
                (a (prefixH H t) t b g + d * x (prefixH H t, t, b, g)) := by fun_prop
            have ht := (hcont.continuousAt (x := 0)).tendsto.comp endpoint_lim
            have hh := ht.eventually (lt_mem_nhds (show 0 <
                a (prefixH H t) t b e + 0 * x (prefixH H t, t, b, e) -
                (a (prefixH H t) t b g + 0 * x (prefixH H t, t, b, g)) by
              simpa using hc))
            exact hh.mono fun m hm => sub_pos.mp hm
          · exact Eventually.of_forall fun m =>
              add_lt_add_of_le_of_lt hc.le (mul_lt_mul_of_pos_left hf (endpoint_pos m))
        · exact Eventually.of_forall fun _ h => (hg h).elim
      · exact Eventually.of_forall fun _ h => (he h).elim
    exact hev.exists
  · rintro ⟨m, hm⟩
    exact hm.1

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
  classical
  let E := ⋃ H, strictRegion k a H
  have hE : MeasurableSet E := MeasurableSet.iUnion fun H => by
    rw [strictRegion_eq_iUnion]
    exact MeasurableSet.iUnion fun m => (stableRegion_open k a H _).measurableSet
  let Z (x : Field T B N) := if x ∈ E then lexHist k a x else (fun _ _ => ∅)
  refine ⟨Z, measurable_to_countable' fun H => ?_, ?_⟩
  · have hset : Z ⁻¹' {H} = strictRegion k a H ∪
        {x | x ∉ E ∧ (fun _ _ => (∅ : Finset (Fin N))) = H} := by
      ext x
      simp only [Z, mem_preimage, mem_singleton_iff, mem_union, mem_setOf_eq,
        mem_strictRegion_iff, E, mem_iUnion]
      by_cases hx : LexStrictHist k a x
      · simp [hx]
      · simp [hx]
    rw [hset]
    apply MeasurableSet.union
    · rw [strictRegion_eq_iUnion]
      exact MeasurableSet.iUnion fun m => (stableRegion_open k a H _).measurableSet
    · by_cases he : (fun _ _ => (∅ : Finset (Fin N))) = H
      · simp only [he, and_true]
        exact hE.compl
      · simp [he]
  · have h : ∀ᵐ x ∂ν, LexStrictHist k a x := ae_iff.mpr hs
    filter_upwards [h] with x hx
    have hm : x ∈ E := mem_iUnion.mpr ⟨lexHist k a x, mem_strictRegion_iff.mpr ⟨hx, rfl⟩⟩
    simp [Z, hm]

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
variable (P : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (P n)]

/-- Use the open regions at fixed positive endpoints before passing to endpoint zero. -/
private theorem history_law (k : ℕ) (a : Coarse T B N) (δ : ℕ → ℝ)
    (hδ : ∀ n, 0 < δ n) (hδ0 : Tendsto δ atTop (𝓝 0))
    (F : ∀ n, Ω n → Field T B N)
    (ν : Measure (Field T B N)) [IsProbabilityMeasure ν] (hF : InLawTo P F ν)
    (hs : ν {x | ¬ LexStrictHist k a x} = 0) (s : Set (Hist T B N)) :
    Tendsto (fun n => P n {ω | execHist k a (δ n) (F n ω) ∈ s}) atTop
      (𝓝 (ν {x | lexHist k a x ∈ s})) := by
  let μ (n : ℕ) : ProbabilityMeasure (Field T B N) :=
    ⟨(P n).map (F n), inferInstance⟩
  let νp : ProbabilityMeasure (Field T B N) := ⟨ν, inferInstance⟩
  have hw : Tendsto μ atTop (𝓝 νp) := by
    apply ProbabilityMeasure.tendsto_iff_forall_integral_tendsto.mpr
    intro g
    simp only [μ, νp, ProbabilityMeasure.coe_mk]
    simp_rw [integral_map (hF.1 _) g.continuous.measurable.aestronglyMeasurable]
    exact hF.2 g g.continuous ⟨‖g‖, fun x => by simpa using g.norm_coe_le_norm x⟩
  let X n (ω : Ω n) := execHist k a (δ n) (F n ω)
  let μH n := (P n).map (X n)
  let νH := ν.map (lexHist k a)
  have hXm n : AEMeasurable (X n) (P n) :=
    (measurable_execHist k a (δ n)).comp_aemeasurable (hF.1 n)
  have hZm := aemeasurable_lexHist k a ν hs
  have (n : ℕ) : IsProbabilityMeasure (μH n) := inferInstanceAs (IsProbabilityMeasure ((P n).map (X n)))
  have : IsProbabilityMeasure νH := inferInstanceAs (IsProbabilityMeasure (ν.map (lexHist k a)))
  -- Approximate the event from inside the strict region, then use its complement for the upper bound.
  have lower (u : Set (Hist T B N)) : νH u ≤ atTop.liminf (fun n => μH n u) := by
    let G (m : ℕ) := ⋃ H : u, stableRegion k a H (endpoint m)
    have hG m : IsOpen (G m) := isOpen_iUnion fun H => stableRegion_open k a H _
    have hmono : Monotone G := by
      intro m j hmj
      apply iUnion_mono
      intro H
      apply stableRegion_mono (endpoint_pos j)
      unfold endpoint
      apply one_div_le_one_div_of_le (by positivity)
      exact add_le_add_left (show (m : ℝ) ≤ j by exact_mod_cast hmj) 1
    have hUnion : (⋃ m, G m) = {x | lexHist k a x ∈ u ∧ LexStrictHist k a x} := by
      rw [iUnion_comm]
      simp_rw [← strictRegion_eq_iUnion]
      ext x
      simp only [mem_iUnion, mem_strictRegion_iff, mem_setOf_eq, Subtype.exists]
      exact ⟨fun ⟨H, hu, hs, he⟩ => ⟨he ▸ hu, hs⟩,
        fun ⟨hu, hs⟩ => ⟨_, hu, hs, rfl⟩⟩
    have hu : MeasurableSet u := u.to_countable.measurableSet
    rw [show νH u = ν (⋃ m, G m) from by
      rw [show νH u = ν (lexHist k a ⁻¹' u) from Measure.map_apply_of_aemeasurable hZm hu, hUnion]
      apply measure_congr
      filter_upwards [ae_iff.mpr hs] with x hx
      simp [hx]]
    rw [hmono.measure_iUnion]
    apply iSup_le
    intro m
    refine (ProbabilityMeasure.le_liminf_measure_open_of_tendsto hw (hG m)).trans
      (liminf_le_liminf ?_)
    filter_upwards [hδ0.eventually (gt_mem_nhds (endpoint_pos m))] with n hn
    rw [show (μ n : Measure (Field T B N)) (G m) = P n (F n ⁻¹' G m) from
        Measure.map_apply_of_aemeasurable (hF.1 n) (hG m).measurableSet,
      show μH n u = P n (X n ⁻¹' u) from Measure.map_apply_of_aemeasurable (hXm n) hu]
    apply measure_mono
    intro ω hω
    obtain ⟨H, hH⟩ := mem_iUnion.mp (show F n ω ∈ G m from hω)
    have hx := exec_of_stable (stableRegion_mono (hδ n) hn.le hH)
    simpa only [mem_preimage, X, hx] using H.property
  have hm : MeasurableSet s := s.to_countable.measurableSet
  have ht := tendsto_of_le_liminf_of_limsup_le (lower s)
    (limsup_measure_le_of_le_liminf_measure_compl hm (lower sᶜ))
  simpa only [μH, νH, X, Set.preimage, Measure.map_apply_of_aemeasurable (hXm _) hm,
    Measure.map_apply_of_aemeasurable hZm hm] using ht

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
    simpa only [X, mem_singleton_iff] using history_law P k a δ hδ hδ0 F ν hF hs {H}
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
