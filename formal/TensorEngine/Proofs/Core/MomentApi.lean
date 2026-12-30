/- The `moment` request's parser (`Core/MomentApi.lean`) answers the reply `Moment.sound` covers.

   `run_complete`: the prefix printing of every term, after `moment`, is accepted and answered with that term's reply
   (the budget `length + 1` suffices for every printed term). `run_sound`: whatever `run` answers is the reply of a term
   the parser read, so every accepted request's reply is one of the decider's. Numerals are read in any spelling the
   protocol accepts (decimal or `0x` hex), so acceptance is not only of printed requests. -/
import TensorEngine.Core.MomentApi
import TensorEngine.Proofs.Core.Protocol

namespace TensorEngine.Core.MomentApi

open Protocol Moment

/-- A term's request tokens, numerals as the protocol prints them. -/
def print : Term → List String
  | .var => ["var"]
  | .const q => ["const", ScaleCodec.showInt q.num, ScaleCodec.showInt q.den]
  | .relu => ["relu"]
  | .abs => ["abs"]
  | .leaky s => ["leaky", ScaleCodec.showInt s.num, ScaleCodec.showInt s.den]
  | .reluD => ["reluD"]
  | .sign => ["sign"]
  | .add a b => "add" :: (print a ++ print b)
  | .mul a b => "mul" :: (print a ++ print b)
  | .neg a => "neg" :: print a
  | .pow a n => "pow" :: (print a ++ [toString n])

private theorem clean_name (s : String) (h : s ≠ "" ∧ ' ' ∉ s.toList := by decide) : Clean s := h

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
    exact (Encoding.one (clean_name "var")).thenPure rfl
  | .const q, f + 1, _ => by
    rw [term]
    exact ((Encoding.one (clean_name "const")).bind (us := [ScaleCodec.showInt q.num, ScaleCodec.showInt q.den])
      (encodingMap _ (Encoding.rational q)))
  | .relu, f + 1, _ => by
    rw [term]
    exact (Encoding.one (clean_name "relu")).thenPure rfl
  | .abs, f + 1, _ => by
    rw [term]
    exact (Encoding.one (clean_name "abs")).thenPure rfl
  | .leaky s, f + 1, _ => by
    rw [term]
    exact ((Encoding.one (clean_name "leaky")).bind (us := [ScaleCodec.showInt s.num, ScaleCodec.showInt s.den])
      (encodingMap _ (Encoding.rational s)))
  | .reluD, f + 1, _ => by
    rw [term]
    exact (Encoding.one (clean_name "reluD")).thenPure rfl
  | .sign, f + 1, _ => by
    rw [term]
    exact (Encoding.one (clean_name "sign")).thenPure rfl
  | .add a b, f + 1, h => by
    simp only [print, List.length_cons, List.length_append] at h
    rw [term]
    exact (Encoding.one (clean_name "add")).bind (encodingSeq _ (term_encodes a f (by omega))
      (term_encodes b f (by omega)))
  | .mul a b, f + 1, h => by
    simp only [print, List.length_cons, List.length_append] at h
    rw [term]
    exact (Encoding.one (clean_name "mul")).bind (encodingSeq _ (term_encodes a f (by omega))
      (term_encodes b f (by omega)))
  | .neg a, f + 1, h => by
    simp only [print, List.length_cons] at h
    rw [term]
    exact (Encoding.one (clean_name "neg")).bind (encodingMap _ (term_encodes a f (by omega)))
  | .pow a n, f + 1, h => by
    simp only [print, List.length_cons, List.length_append] at h
    rw [term]
    exact (Encoding.one (clean_name "pow")).bind (encodingSeq _ (term_encodes a f (by omega))
      (Encoding.natural n))

/-- Every printed term is accepted, and the answer is its reply. -/
theorem run_complete (t : Term) : run.run ("moment" :: print t) = .ok (reply t, []) := by
  have h := (term_encodes t ((print t).length + 1) (by omega)).run []
  rw [List.append_nil] at h
  simp [run, token, h, StateT.run_bind, Except.bind]

/-- Whatever `run` answers is the reply of a term it read. -/
theorem run_sound {ts : List String} {s : String} {rest : List String} (h : run.run ts = .ok (s, rest)) :
    ∃ t, s = reply t := by
  have : Post run (fun s => ∃ t, s = reply t) := by
    unfold run
    refine Post.skip fun op => ?_
    dsimp only
    split
    · refine Post.skip fun _ => Post.skip fun _ => Post.skip fun t => Post.skip fun _ => ?_
      split
      · exact Post.skip fun _ => Post.done ⟨t, rfl⟩
      · exact Post.done ⟨t, rfl⟩
    · refine Post.skip fun _ => Post.skip fun t => Post.skip fun _ => ?_
      split
      · exact Post.skip fun _ => Post.done ⟨t, rfl⟩
      · exact Post.done ⟨t, rfl⟩
  exact this.ok h

end TensorEngine.Core.MomentApi
