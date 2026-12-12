/- The forward-independence decision (`Core/Independence.lean`) is sound (`decide_sound`): at a use it decides, the
   parameter is a draw at each of its uses, no op upstream of the first input reads it (`Node.reads`: as its parameter
   or through other layers' writes), and no exactly zero op reaches that input through inputs or a stream entry's
   block output (`Grown`). -/
import TensorEngine.Core.Independence
import TensorEngine.Proofs.Core.Coherence

namespace TensorEngine.Core.Independence

open Coherence

/-- Tensor `t` is grown: an exactly zero op's output, or the output of an op reading a grown tensor, or of a stream
    entry whose block output is grown. -/
inductive Grown (ns : List Node) : String → Prop
  | zero {n : Node} : n ∈ ns → n.zero = true → Grown ns n.out
  | input {n : Node} {t : String} : n ∈ ns → t ∈ n.ins → Grown ns t → Grown ns n.out
  | writes {n : Node} {t : String} : n ∈ ns → n.writes = some t → Grown ns t → Grown ns n.out

/-- A closed set holds every grown tensor. -/
theorem closed_sound {ns : List Node} {gs : List String} (hc : closed ns gs = true) {t : String}
    (h : Grown ns t) : t ∈ gs := by
  have hit_out : ∀ n ∈ ns, hit gs n = true → n.out ∈ gs := fun n hn hh => by
    have := List.all_eq_true.1 hc n hn
    simpa [hh] using this
  induction h with
  | zero hn hz => exact hit_out _ hn (by simp [hit, hz])
  | @input n _ hn ht _ ih =>
    have hh : hit gs n = true := by
      simp only [hit, Bool.or_eq_true, List.any_eq_true]
      exact Or.inl (Or.inr ⟨_, ht, List.contains_iff_mem.2 ih⟩)
    exact hit_out _ hn hh
  | writes hn hw _ ih => exact hit_out _ hn (by simp [hit, hw, ih])

theorem grown_sound {ns : List Node} {gs : List String} (hg : grown ns = some gs) {t : String}
    (h : Grown ns t) : t ∈ gs := by
  simp only [grown] at hg
  split at hg
  · cases hg
    exact closed_sound (by assumption) h
  · cases hg

theorem decide_sound {ns : List Node} {j : Nat} (h : (decide ns)[j]? = some true) :
    ∃ n p x, ns[j]? = some n ∧ n.param = some p ∧ n.ins[0]? = some x ∧
      (∀ m ∈ ns, m.param = some p → m.draw = true) ∧ ¬ Grown ns x ∧
      ∀ l l' b m, Relation.ReflTransGen (Feeds ns) l l' → ns[l']? = some b → b.out = x → ns[l]? = some m →
        m.reads p = false := by
  unfold decide at h
  split at h
  · rename_i gs ho hg
    obtain ⟨hj, hi⟩ : j < ns.length ∧ independentAt ns gs j = true := by
      obtain ⟨a, ha, hi⟩ : ∃ a, (List.range ns.length)[j]? = some a ∧ independentAt ns gs a = true := by
        simpa [List.getElem?_map] using h
      have hj : j < ns.length := by simpa using (List.getElem?_eq_some_iff.1 ha).1
      rw [List.getElem?_range hj] at ha
      cases ha
      exact ⟨hj, hi⟩
    obtain ⟨n, hn⟩ : ∃ n, ns[j]? = some n := ⟨ns[j], List.getElem?_eq_getElem hj⟩
    simp only [independentAt, hn] at hi
    cases hp : n.param with
    | none => simp [hp] at hi
    | some p =>
      cases hx : n.ins[0]? with
      | none => simp [hp, hx] at hi
      | some x =>
        simp only [hp, hx, Bool.and_eq_true, Bool.not_eq_true', List.all_eq_true, Bool.or_eq_true, bne_iff_ne,
          ne_eq] at hi
        obtain ⟨⟨hdraw, hclean⟩, hgrown⟩ := hi
        have hxin : x ∈ n.ins := List.mem_of_getElem? hx
        refine ⟨n, p, x, hn, hp, hx, fun m hm hmp => (hdraw m hm).resolve_left (not_not.2 hmp), ?_, ?_⟩
        · intro hgx
          have := grown_sound hg hgx
          simp [this] at hgrown
        · intro l l' b m hr hb hbx hm
          exact clean_sound ho hn (fun t ht => by simp at ht; exact ht ▸ hxin) hclean hr hb (by simp [hbx]) hm
  · simp [List.getElem?_replicate] at h

end TensorEngine.Core.Independence
