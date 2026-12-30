/- The `moment` request's parser (`Core/MomentApi.lean`) answers the reply `Moment.sound` covers.

   `run_complete`: the request the engine sends for a term (`print`: prefix tokens, decimal numerals) is accepted and
   answered with that term's reply; the budget `length + 1` suffices. `run_sound`: an accepted request is `moment`
   followed by a term the parser read from all of its tokens, answered with the reply of that same term, so
   `Moment.sound` applies to it. `run_print`: for a printed request that term is the printed one. -/
import TensorEngine.Core.MomentApi
import TensorEngine.Proofs.Core.Protocol

namespace TensorEngine.Core.MomentApi

open Protocol Moment

/-- A term's request tokens, numerals in decimal. -/
def print : Term → List String
  | .var => ["var"]
  | .const q => ["const", toString q.num, toString q.den]
  | .relu => ["relu"]
  | .abs => ["abs"]
  | .leaky s => ["leaky", toString s.num, toString s.den]
  | .reluD => ["reluD"]
  | .sign => ["sign"]
  | .add a b => "add" :: (print a ++ print b)
  | .mul a b => "mul" :: (print a ++ print b)
  | .neg a => "neg" :: print a
  | .pow a n => "pow" :: (print a ++ [toString n])

private theorem repr_facts (z : Int) : ∃ r : String, (toString z = r ∨ toString z = "-" ++ r) ∧ r ≠ "" ∧
    ∀ c ∈ r.toList, c.isDigit ∨ c = '_' := by
  have hr (n : Nat) : n.repr ≠ "" ∧ ∀ c ∈ n.repr.toList, c.isDigit ∨ c = '_' := by
    obtain ⟨h, hd, _⟩ := String.isNat_iff.mp (Nat.isNat_repr n)
    exact ⟨h, hd⟩
  change ∃ r : String, (Int.repr z = r ∨ Int.repr z = "-" ++ r) ∧ _
  rw [Int.repr_eq_ite]
  split
  · exact ⟨_, Or.inl rfl, hr _⟩
  · exact ⟨_, Or.inr rfl, hr _⟩

private theorem decimal_facts (z : Int) : Clean (toString z) ∧ 'x' ∉ (toString z).toList := by
  obtain ⟨r, hs, hne, hd⟩ := repr_facts z
  have no (c : Char) (hc : ¬ (c.isDigit ∨ c = '_')) (hc' : c ≠ '-') : c ∉ (toString z).toList := by
    intro hm
    rcases hs with h | h <;> rw [h] at hm
    · exact hc (hd c hm)
    · simp only [String.toList_append, List.mem_append] at hm
      rcases hm with hm | hm
      · exact hc' (by simpa using hm)
      · exact hc (hd c hm)
  refine ⟨⟨?_, no ' ' (by decide) (by decide)⟩, no 'x' (by decide) (by decide)⟩
  rcases hs with h | h <;> rw [h]
  · exact hne
  · simp

/-- A decimal integer token. -/
theorem decimal (z : Int) : Encoding int [toString z] z := by
  obtain ⟨hc, hx⟩ := decimal_facts z
  unfold int
  apply Encoding.thenPure (Encoding.one hc)
  have no (p : String) (hp : 'x' ∈ p.toList) : (toString z).startsWith p = false := by
    cases h : (toString z).startsWith p
    · rfl
    · rw [String.startsWith_string_iff] at h
      exact absurd (h.subset hp) hx
  simp only [no "0x" (by decide), no "-0x" (by decide), Bool.or_self, Bool.false_eq_true, ↓reduceIte]
  have h : (toString z).toInt? = some z := Int.toInt?_repr z
  simp [h]
  rfl

/-- A decimal rational, as the engine writes `leaky` and `const`. -/
theorem decimalRational (q : Rat) : Encoding rat [toString q.num, toString q.den] q := by
  unfold rat
  refine (decimal q.num).bind (us := [toString q.den]) ?_
  apply Encoding.thenPure (decimal q.den)
  simp [q.den_nz, Rat.mkRat_self, Int.not_lt.mpr (Int.natCast_nonneg q.den)]

private theorem nullary {f : String → Parser Term} {s : String} {t : Term} (hs : s ≠ "" ∧ ' ' ∉ s.toList)
    (h : f s = pure t) : Encoding (token >>= f) [s] t :=
  (Encoding.one hs).thenPure h

private theorem encodingMap {α β : Type} {p : Parser α} {ts : List String} {x : α} (f : α → β)
    (h : Encoding p ts x) : Encoding (f <$> p) ts (f x) := by
  rw [map_eq_pure_bind]
  exact h.thenPure rfl

private theorem encodingSeq {α β γ : Type} {p : Parser α} {q : Parser β} {ts us : List String} {x : α} {y : β}
    (f : α → β → γ) (ha : Encoding p ts x) (hb : Encoding q us y) : Encoding (f <$> p <*> q) (ts ++ us) (f x y) :=
  (encodingMap f ha).bind (f := fun g => g <$> q) (encodingMap (f x) hb)

/-- The printing of a term parses back to it from any budget that covers its tokens. -/
theorem term_encodes : ∀ (t : Term) (fuel : Nat), (print t).length ≤ fuel → Encoding (term fuel) (print t) t
  | t, 0, h => by cases t <;> simp [print] at h
  | .var, f + 1, _ => by
    rw [term]
    exact nullary (by decide) rfl
  | .const q, f + 1, _ => by
    rw [term]
    exact (Encoding.one (by simp [Clean])).bind (us := [toString q.num, toString q.den])
      (encodingMap _ (decimalRational q))
  | .relu, f + 1, _ => by
    rw [term]
    exact nullary (by decide) rfl
  | .abs, f + 1, _ => by
    rw [term]
    exact nullary (by decide) rfl
  | .leaky s, f + 1, _ => by
    rw [term]
    exact (Encoding.one (by simp [Clean])).bind (us := [toString s.num, toString s.den])
      (encodingMap _ (decimalRational s))
  | .reluD, f + 1, _ => by
    rw [term]
    exact nullary (by decide) rfl
  | .sign, f + 1, _ => by
    rw [term]
    exact nullary (by decide) rfl
  | .add a b, f + 1, h => by
    simp only [print, List.length_cons, List.length_append] at h
    rw [term]
    exact (Encoding.one (by simp [Clean])).bind (encodingSeq _ (term_encodes a f (by omega))
      (term_encodes b f (by omega)))
  | .mul a b, f + 1, h => by
    simp only [print, List.length_cons, List.length_append] at h
    rw [term]
    exact (Encoding.one (by simp [Clean])).bind (encodingSeq _ (term_encodes a f (by omega))
      (term_encodes b f (by omega)))
  | .neg a, f + 1, h => by
    simp only [print, List.length_cons] at h
    rw [term]
    exact (Encoding.one (by simp [Clean])).bind (encodingMap _ (term_encodes a f (by omega)))
  | .pow a n, f + 1, h => by
    simp only [print, List.length_cons, List.length_append] at h
    rw [term]
    exact (Encoding.one (by simp [Clean])).bind (encodingSeq _ (term_encodes a f (by omega))
      (Encoding.natural n))

/-- Every printed request is accepted, and the answer is its term's reply. -/
theorem run_complete (t : Term) : run.run ("moment" :: print t) = .ok (reply t, []) := by
  have h := (term_encodes t ((print t).length + 1) (by omega)).run []
  rw [List.append_nil] at h
  simp [run, token, h, StateT.run_bind]
  rfl

/-- An accepted request is `moment` and a term read from all the other tokens, and the answer is that term's reply. -/
theorem run_sound {ts : List String} {s : String} {rest : List String} (h : run.run ts = .ok (s, rest)) :
    ts.head? = some "moment" ∧ ∃ t fuel, (term fuel).run ts.tail = .ok (t, []) ∧ s = reply t := by
  cases ts with
  | nil => cases h
  | cons op tl =>
    by_cases hop : op = "moment"
    · subst hop
      simp only [run, token, StateT.run_bind] at h
      simp at h
      rcases hT : (term (tl.length + 1)).run tl with e | ⟨t, r⟩
      · rw [hT] at h
        cases h
      · rw [hT] at h
        by_cases hr : r = []
        · subst hr
          simp [bind, Except.bind] at h
          trace_state
          exact ⟨rfl, t, tl.length + 1, hT, h.1.symm⟩
        · simp [hr, bind, Except.bind] at h
          trace_state
          cases h
    · simp only [run, token, StateT.run_bind] at h
      simp [hop] at h
      cases h

/-- For a printed request the term is the printed one. -/
theorem run_print {u : Term} {s : String} {rest : List String} (h : run.run ("moment" :: print u) = .ok (s, rest)) :
    s = reply u := by
  rw [run_complete] at h
  exact (congrArg Prod.fst (Except.ok.inj h)).symm

end TensorEngine.Core.MomentApi
