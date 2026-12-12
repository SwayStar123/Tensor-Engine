/- Splitting protocol text at ASCII spaces with Lean's byte-position splitter. -/
namespace TensorEngine.Core.Protocol

open String

private theorem cons_induction (x : String) (motive : String → Prop) (nil : motive "")
    (cons : ∀ c s, motive s → motive (singleton c ++ s)) : motive x := by
  rw [← ofList_toList (s := x)]
  induction x.toList with
  | nil => exact nil
  | cons c cs ih => simpa [← ofList_inj] using cons c _ ih

private theorem add_empty (p : Pos.Raw) : p + "" = p := by simp [Pos.Raw.ext_iff]

private theorem add_cons (p : Pos.Raw) (c : Char) (s : String) :
    p + (singleton c ++ s) = p + c + s := by simp [Pos.Raw.ext_iff, Nat.add_assoc]

private theorem ne_add_cons (p : Pos.Raw) (c : Char) (s : String) : p ≠ p + c + s := by
  have := c.utf8Size_pos
  simp [Pos.Raw.ext_iff]
  omega

private theorem get_after (s t : String) (c : Char) (p : Pos.Raw) :
    Pos.Raw.utf8GetAux (s.toList ++ c :: t.toList) p (p + s) = c := by
  induction s using cons_induction generalizing p with
  | nil => simp [Pos.Raw.utf8GetAux, add_empty]
  | cons d s ih =>
    simp only [toList_append, toList_singleton, List.cons_append, List.nil_append,
      Pos.Raw.utf8GetAux, ne_add_cons, ↓reduceIte, add_cons, ih]

private theorem extract_token (s t u : String) :
    Pos.Raw.extract (s ++ t ++ u) s.rawEndPos (s ++ t).rawEndPos = t := by
  have he : ∀ (l : String) (p : Pos.Raw),
      Pos.Raw.extract.go₂ (l.toList ++ u.toList) p (p + l) = l.toList := by
    intro l
    induction l using cons_induction with
    | nil =>
      intro p
      cases h : u.toList <;> simp [Pos.Raw.extract.go₂, add_empty]
    | cons c l ih =>
      intro p
      simp only [toList_append, toList_singleton, List.cons_append, List.nil_append,
        Pos.Raw.extract.go₂, ne_add_cons, ↓reduceIte, add_cons, ih]
  have hb : ∀ (l : String) (p : Pos.Raw),
      Pos.Raw.extract.go₁ (l.toList ++ t.toList ++ u.toList) p (p + l) (p + l + t) = t.toList := by
    intro l
    induction l using cons_induction with
    | nil =>
      intro p
      have h := he t p
      simp only [toList_empty, List.nil_append]
      cases he : t.toList ++ u.toList <;> simp only [Pos.Raw.extract.go₁, he, add_empty, ↓reduceIte] at h ⊢
      all_goals assumption
    | cons c l ih =>
      intro p
      simp only [toList_append, toList_singleton, List.cons_append, List.nil_append,
        Pos.Raw.extract.go₁, ne_add_cons, ↓reduceIte, add_cons, ih]
  rw [Pos.Raw.extract]
  split
  · rename_i h
    simp at h
    have : t.utf8ByteSize = 0 := by omega
    exact (String.isEmpty_iff.mp (String.isEmpty_iff_utf8ByteSize_eq_zero.mpr this)).symm
  · have h := hb s 0
    rw [show (0 : Pos.Raw) + s = s.rawEndPos by simp [Pos.Raw.ext_iff],
      show s.rawEndPos + t = (s ++ t).rawEndPos by simp [Pos.Raw.ext_iff]] at h
    simpa [← toList_inj] using h

private theorem split_step (s : String) (c : Char) (t : String) (b : Pos.Raw) (r : List String) :
    let text := s ++ singleton c ++ t
    let i := (s ++ singleton c).rawEndPos
    splitOnAux text " " b s.rawEndPos 0 r =
      if c = ' ' then splitOnAux text " " i i 0 (b.extract text s.rawEndPos :: r)
      else splitOnAux text " " b i 0 r := by
  have he : s.rawEndPos.atEnd (s ++ singleton c ++ t) = false := by
    have := c.utf8Size_pos
    simp [Pos.Raw.atEnd]
    omega
  have hg : s.rawEndPos.get (s ++ singleton c ++ t) = c := by
    have h := get_after s t c 0
    rw [show (0 : Pos.Raw) + s = s.rawEndPos by simp [Pos.Raw.ext_iff]] at h
    simpa [Pos.Raw.get] using h
  dsimp only
  rw [splitOnAux, he]
  have h0 : (0 : Pos.Raw).get " " = ' ' := by decide
  have h1 : ((0 : Pos.Raw).next " ").atEnd " " = true := by decide
  have h2 : (s.rawEndPos + ' ').unoffsetBy ((0 : Pos.Raw).next " ") = s.rawEndPos := by
    change (s.rawEndPos + ' ').unoffsetBy (0 + ' ') = _
    simp [Pos.Raw.ext_iff]
  have hn : s.rawEndPos.next (s ++ singleton c ++ t) = (s ++ singleton c).rawEndPos := by
    rw [Pos.Raw.next, hg, append_singleton, rawEndPos_push]
  simp only [Bool.false_eq_true, ↓reduceIte, hg, h0, beq_iff_eq, h1, Pos.Raw.unoffsetBy_zero, hn]
  split
  · subst c
    rw [show (s ++ singleton ' ').rawEndPos = s.rawEndPos + ' ' by rw [append_singleton, rawEndPos_push], h2]
  · rfl

private theorem split_token (s t u : String) (r : List String) (h : ' ' ∉ t.toList) :
    splitOnAux (s ++ t ++ u) " " s.rawEndPos s.rawEndPos 0 r =
    splitOnAux (s ++ t ++ u) " " s.rawEndPos (s ++ t).rawEndPos 0 r := by
  induction t using push_induction generalizing u with
  | empty => simp
  | push t c ih =>
    simp at h
    rw [push_eq_append, ← append_assoc, append_assoc (s₁ := s ++ t), ih _ h.1, ← append_assoc (s₁ := s ++ t)]
    rw [split_step, ite_eq_right (Ne.symm h.2)]

private theorem split_aux (l : List String) (hne : l ≠ []) (h : ∀ t ∈ l, ' ' ∉ t.toList)
    (s : String) (r : List String) :
    splitOnAux (s ++ " ".intercalate l) " " s.rawEndPos s.rawEndPos 0 r = r.reverse ++ l := by
  induction l generalizing s r with
  | nil => contradiction
  | cons t ts ih =>
    obtain ⟨ht, hts⟩ := List.forall_mem_cons.mp h
    cases ts with
    | nil =>
      rw [intercalate_singleton]
      have h := split_token s t "" r ht
      have ex := extract_token s t ""
      simp only [append_empty] at h ex
      rw [h, splitOnAux, show (s ++ t).rawEndPos.atEnd (s ++ t) = true by simp [Pos.Raw.atEnd]]
      simp [ex]
    | cons a ts =>
      rw [intercalate_cons_cons, ← append_assoc, ← append_assoc, append_assoc (s₁ := s ++ t),
        split_token s t _ r ht, ← append_assoc (s₁ := s ++ t)]
      erw [split_step (s ++ t) ' ' (" ".intercalate (a :: ts))]
      have ex := extract_token s t (" " ++ " ".intercalate (a :: ts))
      rw [← append_assoc (s₁ := s ++ t)] at ex
      simp only [ite_true, show singleton ' ' = " " from rfl, ex]
      rw [ih (by simp) hts]
      simp

theorem splitOn_intercalate (l : List String) (hne : l ≠ []) (h : ∀ t ∈ l, ' ' ∉ t.toList) :
    (" ".intercalate l).splitOn " " = l := by
  rw [splitOn, ite_eq_right (by decide)]
  simpa using split_aux l hne h "" []

end TensorEngine.Core.Protocol
