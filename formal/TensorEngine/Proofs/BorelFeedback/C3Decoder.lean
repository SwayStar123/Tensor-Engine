import TensorEngine.Proofs.BorelFeedback.BaireSelector
import TensorEngine.Proofs.BorelFeedback.CodeDecode

open Finset Filter MeasureTheory
open scoped Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback

/-- The code average of an unordered finite sample. -/
def sampleCode {n : ℕ} (x : Row n) : ℝ := (∑ i, independentMoment (x i)) / (n : ℝ)

private def unsquash (y : ℝ) : ℝ := Real.tan ((y - 1/2) * Real.pi)

private lemma unsquash_squash (x : ℝ) : unsquash (squash x) = x := by
  unfold unsquash squash
  rw [add_sub_cancel_left, div_mul_cancel₀ _ Real.pi_ne_zero, Real.tan_arctan]

private lemma measurable_unsquash : Measurable unsquash := by
  have hm : Measurable Real.tan := by
    rw [show Real.tan = (fun u => Real.sin u / Real.cos u) from funext Real.tan_eq_sin_div_cos]
    exact Real.continuous_sin.measurable.div Real.continuous_cos.measurable
  exact hm.comp ((measurable_id.sub_const (1/2)).mul_const Real.pi)

private lemma exists_sorted_sample {n : ℕ} {x : Row n} (hx : Function.Injective x) :
    ∃ u : SortedSample n, codeAverage u = sampleCode x ∧
      ∀ i, ∃ j, unsquash (u.val j) = x i := by
  let f : Fin n → ℝ := squash ∘ x
  have hf : Function.Injective f := fun i j h => hx (by
    simpa only [f, Function.comp_apply, unsquash_squash] using congrArg unsquash h)
  let S := Finset.univ.image f
  have hS : S.card = n := by
    simp only [S, Finset.card_image_of_injective _ hf, Finset.card_univ, Fintype.card_fin]
  have hmem (z : ℝ) : z ∈ S ↔ z ∈ Set.range f := by simp [S, Set.mem_range]
  let u : SortedSample n := ⟨S.orderEmbOfFin hS, fun i => by
    obtain ⟨j, hj⟩ := (hmem _).1 (S.orderEmbOfFin_mem hS i)
    rw [← hj]
    change squash (x j) ∈ Set.Ioo 0 1
    have hi := (div_lt_div_iff_of_pos_right Real.pi_pos).2 (Real.arctan_lt_pi_div_two (x j))
    have hl := (div_lt_div_iff_of_pos_right Real.pi_pos).2 (Real.neg_pi_div_two_lt_arctan (x j))
    have he : Real.pi / 2 / Real.pi = 1/2 := by field_simp [Real.pi_ne_zero]
    rw [he] at hi
    rw [neg_div, he] at hl
    exact ⟨by unfold squash; linarith, by unfold squash; linarith⟩,
    (S.orderEmbOfFin hS).strictMono⟩
  refine ⟨u, ?_, ?_⟩
  · unfold codeAverage sampleCode
    congr 1
    calc
      (∑ i, dyadicCode (u.val i)) = ∑ z ∈ S, dyadicCode z := by
        change (∑ i, dyadicCode (S.orderEmbOfFin hS i)) = _
        conv_rhs => rw [← S.image_orderEmbOfFin_univ hS]
        exact (Finset.sum_image (S.orderEmbOfFin hS).injective.injOn).symm
      _ = ∑ i, independentMoment (x i) := Finset.sum_image hf.injOn
  · intro i
    have hi : f i ∈ Set.range (S.orderEmbOfFin hS) := by
      rw [Finset.range_orderEmbOfFin]
      exact (hmem _).2 (Set.mem_range_self i)
    obtain ⟨j, hj⟩ := hi
    exact ⟨j, by change unsquash (S.orderEmbOfFin hS j) = _; rw [hj]; exact unsquash_squash _⟩

private def codeDomain (n : ℕ) : Set (Row 3) :=
  {t | 0 < n ∧ t 0 ≠ 0 ∧ t 1 ∈ Set.range (@codeAverage n) ∧ t 2 ∈ Set.range (@codeAverage n)}

private lemma zero_mem_target (q : ℕ ≃ ℚ) : (0 : ℝ) ∈ selectorTarget q := by
  obtain ⟨j, hj⟩ := q.surjective 0
  refine Set.mem_iInter.2 fun m => Set.mem_iUnion.2 ⟨j, ?_⟩
  simp only [hj, Rat.cast_zero, zero_sub, zero_add]
  exact ⟨neg_lt_zero.mpr (by positivity), by positivity⟩

private lemma local_dilation (q : ℕ ≃ ℚ) (hB : BaireSelection q) (hc : CodeDecoding) (n : ℕ) :
    ∃ F : Row 3 → ℝ, Measurable F ∧ (∀ t ∉ codeDomain n, F t = 0) ∧
      (∀ t, |F t| ≤ min (|t 0|) (1/2)) ∧
      ∀ t ∈ codeDomain n, ∀ x y : SortedSample n,
        codeAverage x = t 1 → codeAverage y = t 2 →
        ∀ i j, (1 + F t) * ((unsquash (y.val j) - unsquash (x.val i)) / t 0) ∈ selectorTarget q := by
  by_cases hn : 0 < n
  · obtain ⟨hinj, hm, g, hg, he⟩ := hc.1 n hn
    let e := Fintype.equivFin (Fin n × Fin n)
    have hl : 0 < Fintype.card (Fin n × Fin n) := by
      letI : Nonempty (Fin n × Fin n) := ⟨(⟨0, hn⟩, ⟨0, hn⟩)⟩
      exact Fintype.card_pos
    obtain ⟨s, hs, hchoose⟩ := hB.2.2.2.2 _ hl
    have hD : MeasurableSet (codeDomain n) := by
      rw [show codeDomain n =
        (fun t : Row 3 => t 0) ⁻¹' ({0} : Set ℝ)ᶜ ∩
          ((fun t => t 1) ⁻¹' Set.range (@codeAverage n) ∩
           (fun t => t 2) ⁻¹' Set.range (@codeAverage n)) from by
            ext t
            simp [codeDomain, hn]]
      exact ((measurableSet_singleton (0 : ℝ)).compl.preimage (measurable_pi_apply (0 : Fin 3))).inter
        ((hm.preimage (measurable_pi_apply (1 : Fin 3))).inter (hm.preimage (measurable_pi_apply (2 : Fin 3))))
    let x (t : codeDomain n) := g ⟨t.val 1, t.property.2.2.1⟩
    let y (t : codeDomain n) := g ⟨t.val 2, t.property.2.2.2⟩
    have hm₁ : Measurable x := hg.comp
      (((measurable_pi_apply (1 : Fin 3)).comp measurable_subtype_coe).subtype_mk)
    have hm₂ : Measurable y := hg.comp
      (((measurable_pi_apply (2 : Fin 3)).comp measurable_subtype_coe).subtype_mk)
    let z (t : codeDomain n) (i : Fin (Fintype.card (Fin n × Fin n))) :=
      (unsquash ((y t).val (e.symm i).2) - unsquash ((x t).val (e.symm i).1)) / t.val 0
    have hz (i) : Measurable fun t => z t i :=
      ((measurable_unsquash.comp ((measurable_pi_apply _).comp (measurable_subtype_coe.comp hm₂))).sub
        (measurable_unsquash.comp ((measurable_pi_apply _).comp (measurable_subtype_coe.comp hm₁)))).div
        ((measurable_pi_apply _).comp measurable_subtype_coe)
    let z' (t : codeDomain n) (i) := if z t i = 0 then 1 else z t i
    let v (t : codeDomain n) :
        {u : Row (Fintype.card (Fin n × Fin n)) // ∀ i, u i ≠ 0} × Set.Ioi (0 : ℝ) :=
      (⟨z' t, fun i => by unfold z'; split_ifs with h <;> simp [h]⟩,
        ⟨|t.val 0|, abs_pos.2 t.property.2.1⟩)
    have hv : Measurable v :=
      ((measurable_pi_iff.2 fun i => Measurable.ite
        (measurableSet_eq_fun (hz i) measurable_const) measurable_const (hz i)).subtype_mk).prodMk
        (((measurable_pi_apply (0 : Fin 3)).comp measurable_subtype_coe).abs.subtype_mk)
    let F := Function.extend ((↑) : codeDomain n → Row 3) (s ∘ v) (fun _ => 0)
    have hF (t : codeDomain n) : F t.val = s (v t) :=
      Subtype.val_injective.extend_apply _ _ _
    have hF₀ (t : Row 3) (ht : t ∉ codeDomain n) : F t = 0 := by
      apply Function.extend_apply'
      exact fun ⟨u, hu⟩ => ht (hu ▸ u.property)
    refine ⟨F, (MeasurableEmbedding.subtype_coe hD).measurable_extend (hs.comp hv) measurable_const,
      hF₀, fun t => ?_, ?_⟩
    · by_cases ht : t ∈ codeDomain n
      · rw [hF ⟨t, ht⟩]
        exact (hchoose (v ⟨t, ht⟩)).1.le
      · rw [hF₀ t ht, abs_zero]
        exact le_min (abs_nonneg _) (by norm_num)
    · intro t ht a b ha hb i j
      let u : codeDomain n := ⟨t,ht⟩
      have ha' : x u = a := hinj ((he ⟨u.val 1, u.property.2.2.1⟩).trans ha.symm)
      have hb' : y u = b := hinj ((he ⟨u.val 2, u.property.2.2.2⟩).trans hb.symm)
      have hz' : z u (e (i,j)) = (unsquash (b.val j) - unsquash (a.val i)) / t 0 := by
        simp [z, ha', hb', u]
      rw [← hz', show F t = s (v u) from hF u]
      by_cases h0 : z u (e (i,j)) = 0
      · rw [h0, mul_zero]
        exact zero_mem_target q
      · simpa only [v, z', if_neg h0] using (hchoose (v u)).2 (e (i,j))
  · refine ⟨fun _ => 0, measurable_const, fun _ _ => rfl, fun _ => ?_, ?_⟩
    · simp only [abs_zero]
      exact le_min (abs_nonneg _) (by norm_num)
    · intro t ht
      exact (hn ht.1).elim

/-- Two unordered coded samples suffice to steer every possible nonzero paired difference. -/
theorem exists_coded_dilation (q : ℕ ≃ ℚ) :
    ∃ Φ : Row 3 → ℝ, Measurable Φ ∧ (∀ t, |Φ t| ≤ min (|t 0|) (1/2)) ∧
      ∀ n > 0, ∀ x y : Row n, Function.Injective x → Function.Injective y →
        ∀ t : Row 3, t 0 ≠ 0 → t 1 = sampleCode x → t 2 = sampleCode y →
        ∀ i j, (1 + Φ t) * ((y j - x i) / t 0) ∈ selectorTarget q := by
  let hc := code_decoding code_independent
  choose F hm hzero hbound hsteer using fun n => local_dilation q (borel_baire_selection q) hc n
  have hdis (n m : ℕ) (hnm : n ≠ m) (t : Row 3) (hn : t ∈ codeDomain n)
      (hn' : t ∈ codeDomain m) : False :=
    Set.disjoint_left.1 (hc.2 n m hn.1 hn'.1 hnm) hn.2.2.1 hn'.2.2.1
  let Φ (t : Row 3) : ℝ := if h : ∃ n, t ∈ codeDomain n then F (Classical.choose h) t else 0
  have hΦ (t : Row 3) (n : ℕ) (ht : t ∈ codeDomain n) : Φ t = F n t := by
    have hex : ∃ m, t ∈ codeDomain m := ⟨n, ht⟩
    have he : Classical.choose hex = n := by
      by_contra hh
      exact hdis _ _ hh t (Classical.choose_spec hex) ht
    simp only [Φ, dif_pos hex, he]
  refine ⟨Φ, ?_, ?_, ?_⟩
  · apply measurable_of_tendsto_metrizable (f := fun N t => ∑ n ∈ Finset.range N, F n t)
    · intro N
      exact Finset.measurable_sum _ fun n _ => hm n
    · refine tendsto_pi_nhds.2 fun t => tendsto_const_nhds.congr' ?_
      by_cases ht : ∃ n, t ∈ codeDomain n
      · obtain ⟨n,hn⟩ := ht
        filter_upwards [eventually_gt_atTop n] with N hN
        rw [hΦ t n hn, Finset.sum_eq_single n]
        · intro m _ hmn
          exact hzero m t fun hh => hdis m n hmn t hh hn
        · exact fun hh => (hh (Finset.mem_range.2 hN)).elim
      · refine Eventually.of_forall fun N => ?_
        rw [show Φ t = 0 by simp [Φ, ht]]
        exact (Finset.sum_eq_zero fun m _ => hzero m t fun hh => ht ⟨m,hh⟩).symm
  · intro t
    by_cases ht : ∃ n, t ∈ codeDomain n
    · obtain ⟨n,hn⟩ := ht
      rw [hΦ t n hn]
      exact hbound n t
    · simp only [Φ, dif_neg ht, abs_zero]
      exact le_min (abs_nonneg _) (by norm_num)
  · intro n hn x y hx hy t ht ht₁ ht₂ i j
    obtain ⟨a, ha, hax⟩ := exists_sorted_sample hx
    obtain ⟨b, hb, hby⟩ := exists_sorted_sample hy
    obtain ⟨k, hk⟩ := hax i
    obtain ⟨l, hl⟩ := hby j
    have hD : t ∈ codeDomain n := ⟨hn,ht,⟨a,ha.trans ht₁.symm⟩,⟨b,hb.trans ht₂.symm⟩⟩
    rw [hΦ t n hD, ← hk, ← hl]
    exact hsteer n t hD a b (ha.trans ht₁.symm) (hb.trans ht₂.symm) k l

end TensorEngine.BorelFeedback
