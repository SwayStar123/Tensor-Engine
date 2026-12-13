import TensorEngine.Proofs.BorelFeedback.C3Decoder

open Finset MeasureTheory
open scoped Classical

noncomputable section

namespace TensorEngine.BorelFeedback

/-- The finite set of reals whose squashed values form a sorted sample carrying the code average `t`. -/
def decoded (t : ℝ) : Set ℝ :=
  {a | ∃ n, 0 < n ∧ ∃ x : SortedSample n, codeAverage x = t ∧ squash a ∈ Set.range x.val}

private lemma squash_injective : Function.Injective squash := by
  intro a b h
  have h' : Real.arctan a / Real.pi = Real.arctan b / Real.pi := add_left_cancel h
  exact Real.arctan_injective ((div_left_inj' Real.pi_ne_zero).1 h')

private lemma decoder_chart (n : ℕ) :
    ∃ (R : Set ℝ) (Ψ : Fin n → ℝ → ℝ), MeasurableSet R ∧ (∀ j, Measurable (Ψ j)) ∧
      (0 < n → ∀ t a, (∃ x : SortedSample n, codeAverage x = t ∧ squash a ∈ Set.range x.val) ↔
        t ∈ R ∧ ∃ j, squash a = Ψ j t) := by
  by_cases hn : 0 < n
  · obtain ⟨hinj, hm, g, hg, he⟩ := (code_decoding code_independent).1 n hn
    let R := Set.range (@codeAverage n)
    let Ψ (j : Fin n) : ℝ → ℝ := Function.extend ((↑) : R → ℝ) (fun s => (g s).val j) (fun _ => 0)
    have hΨ (j : Fin n) (s : R) : Ψ j s.val = (g s).val j :=
      Subtype.val_injective.extend_apply _ _ s
    refine ⟨R, Ψ, hm, fun j => (MeasurableEmbedding.subtype_coe hm).measurable_extend
      ((measurable_pi_apply j).comp (measurable_subtype_coe.comp hg)) measurable_const, fun _ t a => ?_⟩
    constructor
    · rintro ⟨x, hx, j, hj⟩
      have hs : t ∈ R := ⟨x, hx⟩
      have hgx : g ⟨t, hs⟩ = x := hinj ((he ⟨t, hs⟩).trans hx.symm)
      refine ⟨hs, j, ?_⟩
      rw [← hj]
      have := hΨ j ⟨t, hs⟩
      rw [hgx] at this
      exact this.symm
    · rintro ⟨hs, j, hj⟩
      refine ⟨g ⟨t, hs⟩, he ⟨t, hs⟩, j, ?_⟩
      rw [hj]
      exact (hΨ j ⟨t, hs⟩).symm
  · exact ⟨∅, fun j => (hn j.pos).elim, MeasurableSet.empty, fun j => (hn j.pos).elim,
      fun h => (hn h).elim⟩

/-- The relation `a ∈ decoded t` is Borel in `(a, t)`: a countable union of graphs of Borel decoders. -/
lemma measurableSet_decoded : MeasurableSet {p : ℝ × ℝ | p.1 ∈ decoded p.2} := by
  choose R Ψ hR hΨ hiff using decoder_chart
  have hset : {p : ℝ × ℝ | p.1 ∈ decoded p.2} =
      ⋃ n, ⋃ j : Fin n, {p : ℝ × ℝ | p.2 ∈ R n ∧ squash p.1 = Ψ n j p.2} := by
    ext p
    simp only [decoded, Set.mem_setOf_eq, Set.mem_iUnion]
    constructor
    · rintro ⟨n, hn, h⟩
      obtain ⟨hs, j, hj⟩ := (hiff n hn p.2 p.1).1 h
      exact ⟨n, j, hs, hj⟩
    · rintro ⟨n, j, hs, hj⟩
      exact ⟨n, j.pos, (hiff n j.pos p.2 p.1).2 ⟨hs, j, hj⟩⟩
  rw [hset]
  exact MeasurableSet.iUnion fun n => MeasurableSet.iUnion fun j =>
    ((hR n).preimage measurable_snd).inter (measurableSet_eq_fun
      (continuous_squash.measurable.comp measurable_fst) ((hΨ n j).comp measurable_snd))

private lemma exists_sorted_of_injective {n : ℕ} {y : Row n} (hy : Function.Injective y) :
    ∃ u : SortedSample n, codeAverage u = sampleCode y ∧ Set.range u.val = Set.range (squash ∘ y) := by
  let f : Fin n → ℝ := squash ∘ y
  have hf : Function.Injective f := fun i j h => hy (squash_injective h)
  let S := Finset.univ.image f
  have hS : S.card = n := by
    simp only [S, Finset.card_image_of_injective _ hf, Finset.card_univ, Fintype.card_fin]
  have hmem (i : Fin n) : S.orderEmbOfFin hS i ∈ Set.range f := by
    obtain ⟨j, _, hj⟩ := Finset.mem_image.1 (S.orderEmbOfFin_mem hS i)
    exact ⟨j, hj⟩
  let u : SortedSample n := ⟨S.orderEmbOfFin hS, fun i => by
    obtain ⟨j, hj⟩ := hmem i
    rw [← hj]
    exact squash_open (y j), (S.orderEmbOfFin hS).strictMono⟩
  refine ⟨u, ?_, ?_⟩
  · unfold codeAverage sampleCode
    congr 1
    calc
      (∑ i, dyadicCode (u.val i)) = ∑ z ∈ S, dyadicCode z := by
        change (∑ i, dyadicCode (S.orderEmbOfFin hS i)) = _
        conv_rhs => rw [← S.image_orderEmbOfFin_univ hS]
        exact (Finset.sum_image (S.orderEmbOfFin hS).injective.injOn).symm
      _ = ∑ i, independentMoment (y i) := Finset.sum_image hf.injOn
  · change Set.range (S.orderEmbOfFin hS) = _
    rw [Finset.range_orderEmbOfFin]
    ext z
    simp [S, f]

/-- The code average of a nonempty sample of distinct reals decodes to exactly that sample. -/
lemma decoded_sampleCode {n : ℕ} (hn : 0 < n) {y : Row n} (hy : Function.Injective y) :
    decoded (sampleCode y) = Set.range y := by
  have hc := code_decoding code_independent
  obtain ⟨u, hu, hur⟩ := exists_sorted_of_injective hy
  ext a
  constructor
  · rintro ⟨m, hm, x, hx, hax⟩
    have hmn : m = n := by
      by_contra hne
      exact Set.disjoint_left.1 (hc.2 m n hm hn hne) ⟨x, rfl⟩ ⟨u, hu.trans hx.symm⟩
    subst hmn
    have hxu : x = u := (hc.1 m hm).1 (hx.trans hu.symm)
    subst hxu
    rw [hur] at hax
    obtain ⟨i, hi⟩ := hax
    exact ⟨i, squash_injective hi⟩
  · rintro ⟨i, rfl⟩
    refine ⟨n, hn, u, hu, ?_⟩
    rw [hur]
    exact ⟨i, rfl⟩

end TensorEngine.BorelFeedback
