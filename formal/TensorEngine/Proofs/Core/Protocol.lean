/- Round trips of the verified core's tokens, and the text functions (`Rules/Text.lean`) they are parsed with. -/
import TensorEngine.Core.ScaleCodec
import TensorEngine.Proofs.Except
import Std.Data.String.ToInt

namespace TensorEngine.Text

open TensorEngine.Rules

/-- Cutting at a one-character separator is `List.splitOn`'s accumulating split. -/
theorem cut_char (c : Char) (cs cur : List Char) : cut [c] cs cur = cs.splitOnPPrepend (· == c) cur := by
  induction cs generalizing cur with
  | nil => rfl
  | cons x xs ih =>
    by_cases h : x = c
    · subst h
      simp [cut, List.splitOnPPrepend, ih, List.isPrefixOf]
    · simp [cut, List.splitOnPPrepend, ih, List.isPrefixOf, h, Ne.symm h]

theorem splitOn_char (s : String) (c : Char) :
    splitOn s (String.singleton c) = (s.toList.splitOn c).map String.ofList := by
  have he : (String.singleton c).isEmpty = false := by simp [← String.toList_inj]
  simp only [splitOn, he, String.toList_singleton, List.reverse_singleton, cut_char]
  rfl

theorem toNat?_toString (n : Nat) : toNat? (toString n) = some n := by
  have hd : ∀ d < 10, (Nat.digitChar d).isDigit = true ∧ (Nat.digitChar d).toNat - 48 = d := by decide
  have step : ∀ xs : List Char, xs ≠ [] → parseNatChars xs = xs.foldl (fun acc c => acc.bind fun n =>
      if c.isDigit then some (10 * n + (c.toNat - '0'.toNat)) else none) (some 0) := by
    intro xs h
    cases xs with
    | nil => exact absurd rfl h
    | cons _ _ => rfl
  unfold toNat?
  rw [Nat.toString_eq_ofList_toDigits, String.toList_ofList]
  induction n using Nat.strongRecOn with
  | _ n ih =>
    rw [Nat.toDigits_eq_ite (by decide)]
    split
    · simp [parseNatChars, (hd n ‹_›).1, (hd n ‹_›).2]
    · rename_i hn
      have h := ih (n / 10) (by omega)
      rw [step _ Nat.toDigits_ne_nil] at h
      rw [step _ (by simp), List.foldl_append, h]
      have := hd (n % 10) (Nat.mod_lt _ (by decide))
      simp [this.1, this.2]
      omega

end TensorEngine.Text

namespace TensorEngine.Core.Protocol

def Clean (s : String) : Prop := s ≠ "" ∧ ' ' ∉ s.toList

theorem tokens_append (a b : String) : tokens (a ++ " " ++ b) = tokens a ++ tokens b := by
  unfold tokens
  rw [show " " = String.singleton ' ' from rfl]
  simp only [Text.splitOn_char, String.toList_append, String.toList_singleton, List.append_assoc,
    List.singleton_append, List.splitOn_append_cons_self, List.map_append, List.filter_append]

theorem tokens_intercalate (ts : List String) (h : ∀ t ∈ ts, Clean t) :
    tokens (" ".intercalate ts) = ts := by
  unfold tokens
  rw [show " " = String.singleton ' ' from rfl, Text.splitOn_char, String.toList_intercalate, String.toList_singleton]
  by_cases hts : ts = []
  · subst hts
    rfl
  rw [List.splitOn_intercalate _ (by simpa using fun t ht => (h t ht).2) (by simpa using hts), List.map_map]
  simp only [Function.comp_def, String.ofList_toList, List.map_id']
  exact List.filter_eq_self.mpr fun t ht => by simp [(h t ht).1]

theorem clean_nat (n : Nat) : Clean (toString n) := by
  obtain ⟨_, hd, _⟩ := String.isNat_iff.mp (Nat.isNat_repr n)
  change Clean n.repr
  refine ⟨by simp, fun h => ?_⟩
  exact (by decide : ¬ (' '.isDigit = true ∨ ' ' = '_')) (hd _ h)

end TensorEngine.Core.Protocol

namespace TensorEngine.Core.ScaleCodec
open TensorEngine.Core.Protocol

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

private abbrev Digit := Fin 16
private def upper (d : Digit) := d.val.digitChar.toUpper
private def byte (d : Digit) := UInt8.ofNat (upper d).toNat
private def step (a : Nat) (d : Digit) := a * 16 + d.val

private theorem digit_spec : ∀ d : Digit, upper d ≠ ' ' ∧
    (String.singleton (upper d)).toByteArray.data.toList = [byte d] ∧
    hexDigit (Char.ofNat (byte d).toNat) = some d.val := by decide +kernel

private theorem digits (n : Nat) : ∃ ds : List Digit, ds ≠ [] ∧
    Nat.toDigits 16 n = ds.map (fun d => d.val.digitChar) ∧ ds.foldl step 0 = n := by
  suffices ∀ fuel a, a < fuel → ∀ tail : List Digit, ∃ ds : List Digit, ds ≠ [] ∧
      Nat.toDigitsCore 16 fuel a (tail.map fun d => d.val.digitChar) = ds.map (fun d => d.val.digitChar) ∧
      ds.foldl step 0 = tail.foldl step a from this (n + 1) n (by omega) []
  intro fuel
  induction fuel with
  | zero =>
    intro a h
    omega
  | succ fuel ih =>
    intro a ha tail
    let d : Digit := ⟨a % 16, by omega⟩
    rw [Nat.toDigitsCore]
    have eq : step (a / 16) d = a := by
      change a / 16 * 16 + a % 16 = a
      omega
    split
    · rename_i h
      rw [h] at eq
      exact ⟨d :: tail, by simp, rfl, by rw [List.foldl_cons, eq]⟩
    · obtain ⟨ds, hn, he, hv⟩ := ih (a / 16) (by omega) (d :: tail)
      refine ⟨ds, hn, he, ?_⟩
      rw [hv, List.foldl_cons, eq]

private theorem fold_add (ds : List Digit) (a b : Nat) :
    ds.foldl step (a + b) = a * 16 ^ ds.length + ds.foldl step b := by
  induction ds generalizing a b with
  | nil => simp
  | cons d ds ih =>
    rw [List.foldl_cons, List.foldl_cons, show step (a + b) d = a * 16 + step b d by
      simp [step, Nat.add_mul, Nat.add_assoc], ih, List.length_cons, Nat.pow_succ', Nat.mul_assoc]

/-- Reading a digit block by balanced splits equals the base-16 fold, at any byte offset. -/
private theorem hex_bytes (s : ByteArray) (ds : List Digit) (pre post : List UInt8)
    (hs : s.data.toList = pre ++ ds.map byte ++ post) (hn : ds ≠ []) :
    hexNat s pre.length ds.length = some (ds.foldl step 0) := by
  induction ds using WellFounded.induction (measure (List.length (α := Digit))).wf generalizing pre post with
  | h ds ih =>
    have hpos : ds.length ≠ 0 := by simpa using hn
    rw [hexNat, ite_eq_right hpos]
    split
    · rename_i h1
      obtain ⟨d, rfl⟩ := List.length_eq_one_iff.mp h1
      have he : s[pre.length]? = some (byte d) := by
        have h : s.data.toList[pre.length]? = some (byte d) := by
          rw [hs, List.append_assoc, List.getElem?_append_right (Nat.le_refl _)]
          simp
        rw [Array.getElem?_toList] at h
        exact h
      rw [he]
      simpa [bind, Option.bind, step] using (digit_spec d).2.2
    · let k := ds.length / 2
      let a := ds.take (ds.length - k)
      let b := ds.drop (ds.length - k)
      have ha : a.length = ds.length - k := List.length_take_of_le (by omega)
      have hk : 0 < k ∧ k < ds.length := by
        unfold k
        omega
      have hb : b.length = k := by
        simp only [b, List.length_drop]
        omega
      have hab : a ++ b = ds := List.take_append_drop _ _
      have ht : s.data.toList = pre ++ a.map byte ++ b.map byte ++ post := by
        simp only [hs, ← hab, List.map_append, List.append_assoc]
      have hleft := ih a (show a.length < ds.length by omega) pre (b.map byte ++ post)
        (by simpa [List.append_assoc] using ht) (by simp [← List.length_pos_iff, ha, Nat.sub_pos_of_lt hk.2])
      have hright := ih b (show b.length < ds.length by omega) (pre ++ a.map byte) post ht
        (by simp [← List.length_pos_iff, hb, hk.1])
      rw [ha] at hleft
      rw [List.length_append, List.length_map, ha, ← Nat.add_sub_assoc (show k ≤ ds.length by omega),
        hb] at hright
      dsimp only
      rw [hleft, hright]
      change some ((a.foldl step 0 <<< (4 * k)) + b.foldl step 0) = _
      rw [Nat.shiftLeft_eq, Nat.pow_mul, ← hab, List.foldl_append]
      have h := fold_add b (a.foldl step 0) 0
      rw [Nat.add_zero, hb] at h
      rw [h]

private theorem digits_bytes (ds : List Digit) :
    (String.ofList (ds.map upper)).toByteArray.data.toList = ds.map byte := by
  induction ds with
  | nil => rfl
  | cons d ds ih =>
    rw [List.map_cons, String.ofList_cons, String.toByteArray_append, ByteArray.toList_data_append,
      (digit_spec d).2.1, ih]
    rfl

private theorem read_digits (p : String) (n : Nat) :
    let t := p ++ (String.ofList (Nat.toDigits 16 n)).toUpper
    hexNat t.toUTF8 p.utf8ByteSize (t.utf8ByteSize - p.utf8ByteSize) = some n := by
  obtain ⟨ds, hn, hd, hv⟩ := digits n
  have he : (String.ofList (Nat.toDigits 16 n)).toUpper = String.ofList (ds.map upper) := by
    simp [← String.toList_inj, String.toUpper, hd, Function.comp_def, upper]
  dsimp only
  rw [he]
  have hl : ∀ s : String, s.toByteArray.data.toList.length = s.utf8ByteSize :=
    fun s => by
      rw [Array.length_toList]
      rfl
  have ht := hl (String.ofList (ds.map upper))
  rw [digits_bytes, List.length_map] at ht
  rw [String.utf8ByteSize_append, Nat.add_sub_cancel_left, ← ht, ← hv]
  have h := hex_bytes (p ++ String.ofList (ds.map upper)).toUTF8 ds p.toByteArray.data.toList []
    (by rw [String.toUTF8_eq_toByteArray, String.toByteArray_append, ByteArray.toList_data_append, digits_bytes,
      List.append_nil]) hn
  rwa [hl] at h

theorem clean_int (z : Int) : Clean (showInt z) := by
  obtain ⟨ds, _, hd, _⟩ := digits z.natAbs
  have hn : ' ' ∉ ds.map upper := by
    intro h
    obtain ⟨d, _, he⟩ := List.mem_map.mp h
    exact (digit_spec d).1 he
  unfold showInt
  split <;> simp [Clean, String.toUpper, hd, Function.comp_def, upper] at hn ⊢ <;> exact hn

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
  rw [Text.toNat?_toString]

theorem integer (z : Int) : Encoding int [showInt z] z := by
  unfold int
  apply thenPure (one (clean_int z))
  have starts (p s : String) : (p ++ s).startsWith p = true := by
    rw [String.startsWith_string_iff, String.toList_append]
    exact List.prefix_append _ _
  have no (s : String) : ("0x" ++ s).startsWith "-" = false := by
    simp [String.startsWith_string_eq_false_iff]
  have yes (s : String) : ("-0x" ++ s).startsWith "-" = true := by
    simp [String.startsWith_string_iff]
  unfold showInt
  split
  · have h := read_digits "-0x" z.natAbs
    rw [show "-0x".utf8ByteSize = 3 from rfl] at h
    simp only [starts, Bool.or_true, yes, ite_true, h]
    erw [show -(z.natAbs : Int) = z by omega]
  · have h := read_digits "0x" z.natAbs
    rw [show "0x".utf8ByteSize = 2 from rfl] at h
    simp only [starts, Bool.true_or, no, Bool.false_eq_true, ↓reduceIte, h]
    exact congrArg (fun x => (pure x : Parser Int)) (show (z.natAbs : Int) = z by omega)

theorem rational (q : Rat) : Encoding rat [showInt q.num, showInt q.den] q := by
  unfold rat
  refine (integer q.num).bind (us := [showInt q.den]) ?_
  apply thenPure (integer q.den)
  simp [q.den_nz, Rat.mkRat_self, Int.not_lt.mpr (Int.natCast_nonneg q.den)]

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

theorem bounded (l : List α) (hl : l.length ≤ countLimit) {write : α → List String}
    (h : ∀ x ∈ l, Encoding p (write x) x) :
    Encoding (boundedList p) (toString l.length :: l.flatMap write) l := by
  unfold boundedList
  refine (natural l.length).bind (us := l.flatMap write) ?_
  rw [ite_eq_right (Nat.not_lt.mpr hl)]
  exact repeated l h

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

theorem bounded (hp : Post p P) : Post (boundedList p) (fun l => ∀ a ∈ l, P a) := by
  unfold boundedList
  refine skip fun n => ?_
  split
  · exact fail
  · exact hp.repeated n

end Post

end TensorEngine.Core.Protocol
