/- Round trips of the verified core's tokens. -/
import TensorEngine.Core.ScaleCodec
import TensorEngine.Proofs.Core.Split

namespace TensorEngine.Core.Protocol

def Clean (s : String) : Prop := s ≠ "" ∧ ' ' ∉ s.toList

theorem tokens_intercalate (ts : List String) (h : ∀ t ∈ ts, Clean t) :
    tokens (" ".intercalate ts) = ts := by
  unfold tokens
  by_cases he : ts = []
  · subst ts
    rw [String.intercalate_nil, String.splitOn, ite_eq_right (by decide), String.splitOnAux]
    rfl
  rw [splitOn_intercalate ts he (fun t ht => (h t ht).2)]
  exact List.filter_eq_self.mpr fun t ht => by simp [(h t ht).1]

private def Digit (c : Char) : Prop := c.isDigit ∧ c ≠ '_' ∧ c ≠ ' ' ∧ c ≠ '-'
private def nextDigit (n : Nat) (c : Char) := if c = '_' then n else n * 10 + (c.toNat - '0'.toNat)

private theorem decimal (fuel n : Nat) (hn : n < fuel) (l : List Char) (hl : ∀ c ∈ l, Digit c) :
    let ds := Nat.toDigitsCore 10 fuel n l
    ds ≠ [] ∧ (∀ c ∈ ds, Digit c) ∧ ds.foldl nextDigit 0 = l.foldl nextDigit n := by
  induction fuel generalizing l n with
  | zero => omega
  | succ fuel ih =>
    have hd : ∀ i : Fin 10, Digit i.val.digitChar ∧ ∀ k, nextDigit k i.val.digitChar = k * 10 + i.val := by
      intro i
      have h : ∀ i : Fin 10, i.val.digitChar.isDigit = true ∧ i.val.digitChar ≠ '_' ∧ i.val.digitChar ≠ ' ' ∧
          i.val.digitChar ≠ '-' ∧ i.val.digitChar.toNat - '0'.toNat = i.val := by decide
      obtain ⟨h1, h2, h3, h4, h5⟩ := h i
      exact ⟨⟨h1, h2, h3, h4⟩, fun k => by simp only [nextDigit, h2, ↓reduceIte, h5]⟩
    obtain ⟨d, e⟩ := hd ⟨n % 10, by omega⟩
    have hc : ∀ c ∈ (n % 10).digitChar :: l, Digit c := List.forall_mem_cons.mpr ⟨d, hl⟩
    simp only [Nat.toDigitsCore]
    split
    · exact ⟨by simp, hc, by rw [List.foldl_cons, e, show 0 * 10 + n % 10 = n by omega]⟩
    · obtain ⟨ne, all, eq⟩ := ih (n / 10) (by omega) _ hc
      exact ⟨ne, all, by rw [eq, List.foldl_cons, e, show n / 10 * 10 + n % 10 = n by omega]⟩

private theorem isNat (s : String.Slice) (hne : s.copy.toList ≠ []) (hd : ∀ c ∈ s.copy.toList, Digit c) :
    s.isNat = true := by
  simp only [String.Slice.isNat, String.Slice.forIn_eq_forIn_toList]
  generalize s.copy.toList = l at *
  cases l with
  | nil => contradiction
  | cons c l =>
    obtain ⟨⟨h1, h2, _⟩, h⟩ := List.forall_mem_cons.mp hd
    simp [h1, h2]
    clear hd hne
    induction l with
    | nil => rfl
    | cons a l ih =>
      obtain ⟨⟨ha, ha', _⟩, hl⟩ := List.forall_mem_cons.mp h
      simpa [ha, ha'] using ih hl

private theorem digits (n : Nat) :
    n.repr.toList ≠ [] ∧ (∀ c ∈ n.repr.toList, Digit c) ∧ n.repr.toList.foldl nextDigit 0 = n := by
  simpa [Nat.repr, Nat.toDigits] using decimal (n + 1) n (by omega) [] (by simp)

private theorem nat_slice {s : String.Slice} {n : Nat} (h : s.copy = n.repr) : s.toNat? = some n := by
  obtain ⟨ne, hd, he⟩ := digits n
  rw [String.Slice.toNat?, ite_eq_left (isNat s (h ▸ ne) (h ▸ hd)), String.Slice.foldl_eq_foldl_toList, h]
  exact congrArg some he

theorem nat_string (n : Nat) : (toString n).toNat? = some n :=
  nat_slice (n := n) String.copy_toSlice

theorem int_string (z : Int) : (toString z).toInt? = some z := by
  change z.repr.toSlice.toInt? = _
  rw [String.Slice.toInt?]
  cases z with
  | ofNat n =>
    have hp : n.repr.toSlice.dropPrefix? '-' = none := by
      rw [String.Slice.dropPrefix?_eq_none_iff, String.Slice.startsWith_char_eq_head?, String.copy_toSlice]
      have hd := (digits n).2.1
      cases h : n.repr.toList with
      | nil => rfl
      | cons c cs => simp [(hd c (by simp [h])).2.2.2]
    rw [Int.repr, hp]
    simp [nat_slice String.copy_toSlice]
  | negSucc n =>
    rw [Int.repr]
    split
    · rename_i s h
      have := String.Slice.eq_append_of_dropPrefix?_char_eq_some h
      rw [String.copy_toSlice, show String.singleton '-' = "-" from rfl, String.append_right_inj] at this
      rw [nat_slice this.symm]
      rfl
    · rename_i h
      rw [String.Slice.dropPrefix?_eq_none_iff, String.Slice.startsWith_char_eq_head?] at h
      simp at h

theorem clean_nat (n : Nat) : Clean (toString n) := by
  obtain ⟨ne, hd, _⟩ := digits n
  change Clean n.repr
  exact ⟨fun h => ne (by simp [h]), fun h => (hd _ h).2.2.1 rfl⟩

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
structure Parses {α : Type} (p : Parser α) (ts : List String) (x : α) : Prop where
  clean : ∀ t ∈ ts, Clean t
  run : ∀ tail, p.run (ts ++ tail) = .ok (x, tail)

namespace Parses

variable {α β : Type} {p : Parser α} {ts us : List String} {x : α} {y : β}

theorem bind {f : α → Parser β} (h : Parses p ts x) (g : Parses (f x) us y) :
    Parses (p >>= f) (ts ++ us) y := by
  refine ⟨List.forall_mem_append.mpr ⟨h.clean, g.clean⟩, fun tail => ?_⟩
  rw [List.append_assoc, StateT.run_bind, h.run]
  exact g.run tail

theorem done (x : α) : Parses (pure x) [] x := ⟨by simp, fun _ => rfl⟩

theorem thenPure {f : α → Parser β} (h : Parses p ts x) (g : f x = pure y) :
    Parses (p >>= f) ts y := by
  simpa only [List.append_nil] using h.bind (f := f) (us := []) (y := y) (g.symm ▸ done y)

theorem one {s : String} (hs : Clean s) : Parses token [s] s := ⟨by simpa, fun _ => rfl⟩

theorem natural (n : Nat) : Parses nat [toString n] n := by
  unfold nat
  apply thenPure (one (clean_nat n))
  rw [nat_string]

theorem integer (z : Int) : Parses int [toString z] z := by
  unfold int
  apply thenPure (one (clean_int z))
  rw [int_string]

theorem rational (q : Rat) : Parses rat [toString q.num, toString q.den] q := by
  unfold rat
  refine (integer q.num).bind (us := [toString q.den]) ?_
  apply thenPure (natural q.den)
  simp [q.den_nz, Rat.mkRat_self]

theorem escaped {s : String} (hs : s ≠ "") : Parses name [escape s] s := by
  unfold name
  apply thenPure (one (clean_escape hs))
  rw [unescape_escape]
  have he : StateT.lift (.ok s : Except String String) = (pure s : Parser String) := rfl
  simp [he, hs]

theorem repeated (l : List α) {write : α → List String}
    (h : ∀ x ∈ l, Parses p (write x) x) : Parses (repeatP p l.length) (l.flatMap write) l := by
  induction l with
  | nil => exact done _
  | cons a l ih =>
    rw [List.length_cons, repeatP, List.flatMap_cons]
    apply (h a (by simp)).bind
    apply thenPure (ih (fun x hx => h _ (by simp [hx])))
    rfl

theorem counted (l : List α) {write : α → List String}
    (h : ∀ x ∈ l, Parses p (write x) x) :
    Parses (do repeatP p (← nat)) (toString l.length :: l.flatMap write) l :=
  (natural l.length).bind (f := repeatP p) (repeated l h)

end Parses

end TensorEngine.Core.Protocol
