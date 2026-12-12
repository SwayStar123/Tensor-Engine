/- Round trips of the verified core's tokens. -/
import TensorEngine.Core.ScaleCodec
import TensorEngine.Proofs.Except
import Std.Data.String.ToInt

namespace TensorEngine.Core.Protocol

def Clean (s : String) : Prop := s ≠ "" ∧ ' ' ∉ s.toList

theorem tokens_append (a b : String) : tokens (a ++ " " ++ b) = tokens a ++ tokens b := by
  simp [tokens, String.toList_split_char, List.splitOn_append_cons_self]

theorem tokens_intercalate (ts : List String) (h : ∀ t ∈ ts, Clean t) :
    tokens (" ".intercalate ts) = ts := by
  unfold tokens
  rw [show " " = String.singleton ' ' from rfl, String.toList_split_intercalate (fun t ht => (h t ht).2)]
  split
  · subst ts
    rfl
  · exact List.filter_eq_self.mpr fun t ht => by simp [(h t ht).1]

theorem clean_nat (n : Nat) : Clean (toString n) := by
  obtain ⟨_, hd, _⟩ := String.isNat_iff.mp (Nat.isNat_repr n)
  change Clean n.repr
  refine ⟨by simp, fun h => ?_⟩
  exact (by decide : ¬ (' '.isDigit = true ∨ ' ' = '_')) (hd _ h)

theorem clean_int (z : Int) : Clean (toString z) := by
  cases z with
  | ofNat n => exact clean_nat n
  | negSucc n =>
    change Clean ("-" ++ toString (n + 1))
    have := (clean_nat (n + 1)).2
    simp [Clean] at this ⊢
    exact this

end TensorEngine.Core.Protocol

namespace TensorEngine.Core.ScaleCodec

private theorem hex_spec (n : Nat) (h : n < 16) : hexDigit (hex n) = some n ∧ hex n ≠ ' ' :=
  (by decide : ∀ i : Fin 16, hexDigit (hex i.val) = some i.val ∧ hex i.val ≠ ' ') ⟨n, h⟩

private theorem ascii_spec (n : Nat) (h : n < 127) :
    let c := Char.ofNat n
    c.toString.toUTF8 = [UInt8.ofNat n].toByteArray ∧ (c = '%' → n = 37) ∧ (c = ' ' → n = 32) := by
  exact (by decide +kernel : ∀ i : Fin 127, let c := Char.ofNat i.val
    c.toString.toUTF8 = [UInt8.ofNat i.val].toByteArray ∧ (c = '%' → i.val = 37) ∧ (c = ' ' → i.val = 32)) ⟨n,h⟩

private theorem byte_spec (b : UInt8) :
    ' ' ∉ escapedByte b ∧ ∀ t cs out, decode t (escapedByte b ++ cs) out = decode t cs (out.push b) := by
  unfold escapedByte
  split
  · have hb := b.toNat_lt
    obtain ⟨x, hx⟩ := hex_spec (b.toNat / 16) (by omega)
    obtain ⟨y, hy⟩ := hex_spec (b.toNat % 16) (by omega)
    refine ⟨by simp [Ne.symm hx, Ne.symm hy], fun t cs out => ?_⟩
    rw [List.cons_append, decode.eq_def]
    simp [x, y, show 16 * (b.toNat / 16) + b.toNat % 16 = b.toNat by omega]
  · rename_i h
    simp [UInt8.le_iff_toNat_le, ← UInt8.toNat_inj] at h
    obtain ⟨ha, hp, hs⟩ := ascii_spec b.toNat (by omega)
    have h1 : Char.ofNat b.toNat ≠ ' ' := fun e => by
      have := hs e
      omega
    have h2 : Char.ofNat b.toNat ≠ '%' := fun e => by
      have := hp e
      omega
    refine ⟨by simp [Ne.symm h1], fun t cs out => ?_⟩
    rw [decode.eq_def]
    simp only [List.cons_append, List.nil_append, h2, ↓reduceIte, ha, UInt8.ofNat_toNat,
      ByteArray.append_toByteArray_singleton]

private theorem decode_bytes (t : String) (bs : List UInt8) (out : ByteArray) :
    decode t (bs.flatMap escapedByte) out = .ok (out ++ bs.toByteArray) := by
  induction bs generalizing out with
  | nil => simp [decode, pure, Except.pure]
  | cons b bs ih =>
    rw [List.flatMap_cons, (byte_spec b).2, ih]
    congr 1
    apply ByteArray.ext
    apply Array.toList_inj.mp
    simp

theorem unescape_escape (s : String) : unescape (escape s) = .ok s := by
  have he : s.toUTF8.data.toList.toByteArray = s.toByteArray := by
    apply ByteArray.ext
    apply Array.toList_inj.mp
    simp
  unfold unescape escape
  rw [String.toList_ofList, decode_bytes, he, ByteArray.empty_append]
  simp [bind, Except.bind, String.fromUTF8?, s.isValidUTF8, pure, Except.pure]
  rfl

theorem clean_escape {s : String} (hs : s ≠ "") : Protocol.Clean (escape s) := by
  constructor
  · intro h
    have := unescape_escape s
    rw [h] at this
    exact hs (Except.ok.inj this.symm)
  · rw [escape, String.toList_ofList]
    intro h
    obtain ⟨b, _, hb⟩ := List.mem_flatMap.mp h
    exact (byte_spec b).1 hb

end TensorEngine.Core.ScaleCodec
namespace TensorEngine.Core.Protocol

open ScaleCodec

/-- The printed tokens survive splitting and the parser consumes exactly them, with any suffix. -/
structure Encoding {α : Type} (p : Parser α) (ts : List String) (x : α) : Prop where
  clean : ∀ t ∈ ts, Clean t
  run : ∀ tail, p.run (ts ++ tail) = .ok (x, tail)

namespace Encoding

variable {α β : Type} {p : Parser α} {ts us : List String} {x : α} {y : β}

theorem bind {f : α → Parser β} (h : Encoding p ts x) (g : Encoding (f x) us y) :
    Encoding (p >>= f) (ts ++ us) y := by
  refine ⟨List.forall_mem_append.mpr ⟨h.clean, g.clean⟩, fun tail => ?_⟩
  rw [List.append_assoc, StateT.run_bind, h.run]
  exact g.run tail

theorem done (x : α) : Encoding (pure x) [] x := ⟨by simp, fun _ => rfl⟩

theorem thenPure {f : α → Parser β} (h : Encoding p ts x) (g : f x = pure y) :
    Encoding (p >>= f) ts y := by
  simpa only [List.append_nil] using h.bind (f := f) (us := []) (y := y) (g.symm ▸ done y)

theorem one {s : String} (hs : Clean s) : Encoding token [s] s := ⟨by simpa, fun _ => rfl⟩

theorem natural (n : Nat) : Encoding nat [toString n] n := by
  unfold nat
  apply thenPure (one (clean_nat n))
  erw [Nat.toNat?_repr]

theorem integer (z : Int) : Encoding int [toString z] z := by
  unfold int
  apply thenPure (one (clean_int z))
  erw [Int.toInt?_repr]

theorem rational (q : Rat) : Encoding rat [toString q.num, toString q.den] q := by
  unfold rat
  refine (integer q.num).bind (us := [toString q.den]) ?_
  apply thenPure (natural q.den)
  simp [q.den_nz, Rat.mkRat_self]

theorem escaped {s : String} (hs : s ≠ "") : Encoding name [escape s] s := by
  unfold name
  apply thenPure (one (clean_escape hs))
  rw [unescape_escape]
  have he : StateT.lift (.ok s : Except String String) = (pure s : Parser String) := rfl
  simp [he, hs]

theorem repeated (l : List α) {write : α → List String}
    (h : ∀ x ∈ l, Encoding p (write x) x) : Encoding (repeatP p l.length) (l.flatMap write) l := by
  induction l with
  | nil => exact done _
  | cons a l ih =>
    rw [List.length_cons, repeatP, List.flatMap_cons]
    apply (h a (by simp)).bind
    apply thenPure (ih (fun x hx => h _ (by simp [hx])))
    rfl

theorem counted (l : List α) {write : α → List String}
    (h : ∀ x ∈ l, Encoding p (write x) x) :
    Encoding (do repeatP p (← nat)) (toString l.length :: l.flatMap write) l :=
  (natural l.length).bind (f := repeatP p) (repeated l h)

end Encoding

/-- All successful parses satisfy the postcondition, regardless of the unconsumed suffix. -/
structure Post {α : Type} (p : Parser α) (P : α → Prop) : Prop where
  ok : ∀ {ts rest a}, p.run ts = .ok (a, rest) → P a

namespace Post

variable {α β : Type} {p : Parser α} {q : Parser β} {f : α → Parser β} {P : α → Prop} {Q : β → Prop}

theorem bind (hp : Post p P) (h : ∀ a, P a → Post (f a) Q) : Post (p >>= f) Q := by
  constructor
  intro ts rest b he
  rw [StateT.run_bind] at he
  obtain ⟨⟨a, us⟩, ha, hb⟩ := bind_ok he
  exact (h a (hp.ok ha)).ok hb

theorem skip (h : ∀ a, Post (f a) Q) : Post (p >>= f) Q :=
  bind (P := fun _ => True) ⟨fun _ => trivial⟩ fun a _ => h a

theorem done {a : α} (ha : P a) : Post (pure a) P := by
  constructor
  intro _ _ _ he
  cases he
  exact ha

theorem fail {e : String} : Post (throw e) P := by
  constructor
  intro _ _ _ he
  contradiction

theorem pair (hp : Post p P) (hq : Post q Q) :
    Post (do pure (← p, ← q)) (fun ab => P ab.1 ∧ Q ab.2) := by
  apply hp.bind
  intro a ha
  apply hq.bind
  exact fun b hb => done ⟨ha, hb⟩

theorem repeated (hp : Post p P) (n : Nat) : Post (repeatP p n) (fun l => ∀ a ∈ l, P a) := by
  induction n with
  | zero => exact done (by simp)
  | succ n ih =>
    rw [repeatP]
    apply hp.bind
    intro x hx
    apply ih.bind
    exact fun xs hxs => done (List.forall_mem_cons.mpr ⟨hx, hxs⟩)

theorem counted (hp : Post p P) : Post (do repeatP p (← nat)) (fun l => ∀ a ∈ l, P a) := by
  apply skip
  exact hp.repeated

end Post

end TensorEngine.Core.Protocol
