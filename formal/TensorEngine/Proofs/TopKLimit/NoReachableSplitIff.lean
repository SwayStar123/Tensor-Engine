/- Proof of `no_reachable_split_iff_identity` (`tensor_engine/claims/topk_limit.py`). -/
import TensorEngine.Proofs.TopKLimit.GaussianContrastNull
import Mathlib.Data.Prod.Lex

open MeasureTheory
open scoped BigOperators

namespace TensorEngine

open TopKLimit

/-- Select a weak top-k by repeatedly taking a maximum among the remaining members. -/
private theorem exists_weak_top {N k : ℕ} (hk : k ≤ N) {α : Type*} [LinearOrder α]
    (z : Fin N → α) :
    ∃ S : Finset (Fin N), S.card = k ∧ ∀ e ∈ S, ∀ g ∉ S, z g ≤ z e := by
  classical
  induction k with
  | zero => exact ⟨∅, rfl, by simp⟩
  | succ k ih =>
    obtain ⟨S, hS, hweak⟩ := ih (by omega)
    have hcard : S.card < (Finset.univ : Finset (Fin N)).card := by
      simpa [hS] using (show k < N by omega)
    obtain ⟨m, hm, hmax⟩ :=
      Finset.exists_max_image (Finset.univ \ S) z (Finset.sdiff_nonempty_of_card_lt_card hcard)
    refine ⟨insert m S, by rw [Finset.card_insert_of_notMem (Finset.mem_sdiff.mp hm).2, hS], ?_⟩
    intro e he g hg
    have hg' : g ∉ S := fun h => hg (Finset.mem_insert_of_mem h)
    rcases Finset.mem_insert.mp he with rfl | he
    · exact hmax g (Finset.mem_sdiff.mpr ⟨Finset.mem_univ _, hg'⟩)
    · exact hweak e he g hg'

private theorem lexStrictTop_iff {N k : ℕ} (hk : k ≤ N) (c f : Fin N → ℝ) :
    LexStrictTop k (lexSel k c f) c f ↔ ∀ e, ¬ CutsTieGroup k c f e := by
  classical
  let z (e : Fin N) := toLex (c e, f e)
  let above (e : Fin N) := Finset.univ.filter fun g => z e < z g
  let upper (e : Fin N) := Finset.univ.filter fun g => z e ≤ z g
  have hcut (e : Fin N) :
      CutsTieGroup k c f e ↔ (above e).card < k ∧ k < (upper e).card := by
    unfold CutsTieGroup
    simp only [above, upper, z, Prod.Lex.toLex_lt_toLex, Prod.Lex.toLex_le_toLex]
    simp only [eq_comm]
  have hstrict (S : Finset (Fin N)) :
      LexStrictTop k S c f ↔ S.card = k ∧ ∀ e ∈ S, ∀ g ∉ S, z g < z e := by
    simp only [LexStrictTop, z, Prod.Lex.toLex_lt_toLex]
  constructor
  · intro hs e hc
    obtain ⟨hcard, hsep⟩ := (hstrict _).mp hs
    obtain ⟨hlo, hhi⟩ := (hcut e).mp hc
    by_cases he : e ∈ lexSel k c f
    · have hsub : upper e ⊆ lexSel k c f := by
        intro g hg
        by_contra hng
        exact (not_lt_of_ge (Finset.mem_filter.mp hg).2) (hsep e he g hng)
      exact (not_lt_of_ge ((Finset.card_le_card hsub).trans_eq hcard)) hhi
    · have hsub : lexSel k c f ⊆ above e := by
        intro g hg
        exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, hsep g hg e he⟩
      exact (not_lt_of_ge (hcard.symm.trans_le (Finset.card_le_card hsub))) hlo
  · intro hnone
    obtain ⟨S, hcard, hweak⟩ := exists_weak_top hk z
    have hs : LexStrictTop k S c f := (hstrict S).mpr ⟨hcard, by
      intro e he g hg
      by_contra hng
      have heq : z g = z e := le_antisymm (hweak e he g hg) (le_of_not_gt hng)
      have hsub : above e ⊆ S := by
        intro j hj
        by_contra hnj
        exact (not_lt_of_ge (hweak e he j hnj)) (Finset.mem_filter.mp hj).2
      have hsub' : S ⊆ upper e := by
        intro j hj
        exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, heq.symm.trans_le (hweak j hj g hg)⟩
      have hlo : (above e).card < S.card := Finset.card_lt_card <|
        (Finset.ssubset_iff_of_subset hsub).mpr ⟨e, he, by simp [above]⟩
      have hhi : S.card < (upper e).card := Finset.card_lt_card <|
        (Finset.ssubset_iff_of_subset hsub').mpr ⟨g, by simp [upper, heq], hg⟩
      exact hnone e ((hcut e).mpr ⟨hlo.trans_eq hcard, hcard.symm.trans_lt hhi⟩)⟩
    have hex : ∃ S, LexStrictTop k S c f := ⟨S, hs⟩
    simpa only [lexSel, dif_pos hex] using hex.choose_spec

/-- A cut tie group contains a second member with the same keys. -/
private theorem exists_tied_of_cut {N k : ℕ} {c f : Fin N → ℝ} {e : Fin N}
    (h : CutsTieGroup k c f e) : ∃ g, e ≠ g ∧ c e = c g ∧ f e = f g := by
  classical
  let above := Finset.univ.filter fun g => c e < c g ∨ (c g = c e ∧ f e < f g)
  let upper := Finset.univ.filter fun g => c e < c g ∨ (c g = c e ∧ f e ≤ f g)
  change above.card < k ∧ k < upper.card at h
  have hc := Finset.card_insert_le e above
  obtain ⟨g, hg, hng⟩ := Finset.exists_mem_notMem_of_card_lt_card
    (show (insert e above).card < upper.card by omega)
  rw [Finset.mem_insert, not_or] at hng
  obtain ⟨hne, hnabove⟩ := hng
  have hn : ¬ (c e < c g ∨ (c g = c e ∧ f e < f g)) := by simpa [above] using hnabove
  have hu : c e < c g ∨ (c g = c e ∧ f e ≤ f g) := (Finset.mem_filter.mp hg).2
  obtain ⟨heq, hle⟩ := hu.resolve_left (not_or.mp hn).1
  exact ⟨g, Ne.symm hne, heq.symm,
    le_antisymm hle (le_of_not_gt fun hlt => hn (Or.inr ⟨heq, hlt⟩))⟩

private theorem histUpTo_at {T B N : ℕ}
    (F : Hist T B N → Fin T → Fin B → Finset (Fin N)) (t : Fin T) (b : Fin B) (m : ℕ) :
    histUpTo F m t b = if (t : ℕ) < m then F (histUpTo F t) t b else ∅ := by
  induction m with
  | zero => simp [histUpTo]
  | succ m ih =>
    simp only [histUpTo, ih]
    by_cases hlt : (t : ℕ) < m
    · simp [hlt, show (t : ℕ) < m + 1 by omega]
    · by_cases heq : (t : ℕ) = m
      · simp [heq]
      · simp [hlt, heq, show ¬ (t : ℕ) < m + 1 by omega]

/-- At each step the recursion uses exactly the zero-padded prefix of the final history. -/
private theorem histRec_at_prefix {T B N : ℕ}
    (F : Hist T B N → Fin T → Fin B → Finset (Fin N)) (t : Fin T) (b : Fin B) :
    histRec F t b = F (prefixH (histRec F) t) t b := by
  have hp : prefixH (histRec F) t = histUpTo F t := by
    funext j d
    unfold prefixH
    rw [histUpTo_at]
    by_cases hj : (j : ℕ) < t
    · rw [if_pos (show j < t from hj), if_pos hj]
      simp only [histRec, histUpTo_at, if_pos j.isLt]
    · rw [if_neg (show ¬ j < t from hj), if_neg hj]
  rw [hp, histRec, histUpTo_at, if_pos t.isLt]

private theorem lexStrictHist_iff {T B N k : ℕ} (hk : k ≤ N)
    (a : Hist T B N → Fin T → Fin B → Fin N → ℝ)
    (x : Hist T B N × Fin T × Fin B × Fin N → ℝ) :
    LexStrictHist k a x ↔ ∀ t b e,
      ¬ CutsTieGroup k (a (prefixH (lexHist k a x) t) t b)
        (fun g => x (prefixH (lexHist k a x) t, t, b, g)) e := by
  have hs (t : Fin T) (b : Fin B) :
      lexHist k a x t b = lexSel k (a (prefixH (lexHist k a x) t) t b)
        (fun g => x (prefixH (lexHist k a x) t, t, b, g)) :=
    histRec_at_prefix (fun A t b => lexSel k (a A t b) (fun g => x (A, t, b, g))) t b
  unfold LexStrictHist
  exact forall_congr' fun t => forall_congr' fun b => by rw [hs, lexStrictTop_iff hk]

private theorem gaussLaw_coord_tie_null {I : Type} [Fintype I] (R : I → I → ℝ) (i j : I)
    (h : contrastVar R i j ≠ 0) : gaussLaw R {x | x i = x j} = 0 := by
  classical
  let w (l : I) : ℝ := (if l = i then 1 else 0) - (if l = j then 1 else 0)
  have hw (x : I → ℝ) : ∑ l, w l * x l = x i - x j := by
    simp [w, sub_mul, Finset.sum_sub_distrib, ite_mul]
  have hn : ∃ l, ∑ m, w m * R m l ≠ 0 := by
    by_contra! hz
    apply h
    unfold contrastVar
    simp only [hw] at hz
    simp [hz]
  simpa only [hw, sub_eq_zero] using gaussian_contrast_null_identity_holds R w 0 hn

theorem no_reachable_split_iff_identity_holds : no_reachable_split_iff_identity := by
  classical
  intro T B N k hk a R
  let I := Hist T B N × Fin T × Fin B × Fin N
  let P (x : I → ℝ) (t : Fin T) := prefixH (lexHist k a x) t
  let E (i j : I) : Set (I → ℝ) := {x | contrastVar R i j ≠ 0 ∧ x i = x j}
  let D (t : Fin T) (b : Fin B) : Set (I → ℝ) :=
    {x | ∃ e, CutsTieGroup k (a (P x t) t b) (fun g => x (P x t, t, b, g)) e}
  constructor
  · intro h
    -- All fixed-coordinate contrasts are covered, including every possible prefix.
    have hE : gaussLaw R (⋃ i, ⋃ j, E i j) = 0 := by
      apply measure_iUnion_null
      intro i
      apply measure_iUnion_null
      intro j
      by_cases hv : contrastVar R i j = 0
      · simp [E, hv]
      · exact measure_mono_null (fun _ hx => hx.2) (gaussLaw_coord_tie_null R i j hv)
    have hD (t : Fin T) (b : Fin B) : gaussLaw R (D t b) = 0 := by
      let Z : Set (I → ℝ) := {x | ∃ e g, e ≠ g ∧ a (P x t) t b e = a (P x t) t b g ∧
        contrastVar R (P x t, t, b, e) (P x t, t, b, g) = 0 ∧
        x (P x t, t, b, e) = x (P x t, t, b, g) ∧
        CutsTieGroup k (a (P x t) t b) (fun g => x (P x t, t, b, g)) e}
      have hZ : gaussLaw R Z = 0 := h t b
      refine measure_mono_null (t := Z ∪ ⋃ i, ⋃ j, E i j) ?_ (measure_union_null_iff.mpr ⟨hZ, hE⟩)
      rintro x ⟨e, he⟩
      obtain ⟨g, hne, hc, hf⟩ := exists_tied_of_cut he
      by_cases hv : contrastVar R (P x t, t, b, e) (P x t, t, b, g) = 0
      · exact Or.inl ⟨e, g, hne, hc, hv, hf, he⟩
      · exact Or.inr (Set.mem_iUnion.mpr ⟨(P x t, t, b, e),
          Set.mem_iUnion.mpr ⟨(P x t, t, b, g), hv, hf⟩⟩)
    refine measure_mono_null (t := ⋃ t, ⋃ b, D t b) ?_
      (measure_iUnion_null fun t => measure_iUnion_null (hD t))
    intro x hx
    have hn : ¬ ∀ t b e, ¬ CutsTieGroup k (a (P x t) t b)
        (fun g => x (P x t, t, b, g)) e :=
      fun hstrict => hx ((lexStrictHist_iff hk a x).mpr hstrict)
    push Not at hn
    obtain ⟨t, b, e, he⟩ := hn
    exact Set.mem_iUnion.mpr ⟨t, Set.mem_iUnion.mpr ⟨b, e, he⟩⟩
  · intro h t b
    refine measure_mono_null ?_ h
    rintro x ⟨e, g, hne, hc, hv, hf, he⟩ hstrict
    exact (lexStrictHist_iff hk a x).mp hstrict t b e he

end TensorEngine
