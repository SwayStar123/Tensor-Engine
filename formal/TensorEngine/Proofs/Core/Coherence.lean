/- The init-coherence decision (`Core/Coherence.lean`) is sound (`decide_sound`): an op it reads CLT is bounded (every
   coordinate its entry could name has a bounded extent: a sum of a bounded count of terms is within that count of
   any reading, `bounded_sum_sq_le`), or reads CLT through its parameter (`OwnClt`: a sign-symmetric draw, summed only
   over parameter-paired coordinates, that no op upstream of what it reads reads), or through an operand (`OperandClt`:
   linear in input `i`, summed only over output coordinates of the parameter of `i`'s one producer, which is linear in
   it, a draw not the op's own that no op upstream of the producer's inputs or of the op's other operands reads). In
   the last two the parity argument and the independence claims.LINEAR_INIT_FORWARD rests on apply; a replay of such
   an op reads its sums CLT (`initCoherent_decided`). Trusted: the op lines' `draw`, `psum`, `sums`, `lin`, `fsum` and
   read tensors. -/
import TensorEngine.Core.Coherence
import TensorEngine.Rules.Read
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Basic.Real.Basic
import Mathlib.Logic.Relation

namespace TensorEngine.Core.Coherence

/-- Op `i` feeds op `k`: `k` reads `i`'s output. -/
def Feeds (ns : List Node) (i k : Nat) : Prop := ∃ a b, ns[i]? = some a ∧ ns[k]? = some b ∧ a.out ∈ b.ins

/-- Feeding goes forward in an ordered graph. -/
private theorem Feeds.lt {ns : List Node} (ho : ordered ns = true) {i k : Nat} (h : Feeds ns i k) : i < k := by
  obtain ⟨a, b, ha, hb, hin⟩ := h
  refine Nat.lt_of_not_le fun hlt => ?_
  have hk : k < ns.length := (List.getElem?_eq_some_iff.1 hb).1
  have := List.all_eq_true.1 ho k (List.mem_range.2 hk)
  have hmem : a ∈ ns.drop k := by
    rw [List.mem_iff_getElem?]
    exact ⟨i - k, by rw [List.getElem?_drop, Nat.add_sub_cancel' (by omega)]; exact ha⟩
  have := List.all_eq_true.1 this a hmem
  simp [hb] at this
  exact this hin

private theorem tainted_succ {ns : List Node} {m : Nat} {n : Node} (h : ns[m]? = some n) (p : String) :
    tainted p (ns.take (m + 1)) = if n.param == some p || n.ins.any (tainted p (ns.take m)).contains
      then tainted p (ns.take m) ++ [n.out] else tainted p (ns.take m) := by
  rw [List.take_add_one, h]
  simp only [tainted, Option.toList_some, List.foldl_append, List.foldl_cons, List.foldl_nil]
  rfl

private theorem tainted_step (ns : List Node) (p : String) (m : Nat) :
    tainted p (ns.take m) ⊆ tainted p (ns.take (m + 1)) := by
  cases h : ns[m]? with
  | none => rw [List.take_add_one, h]; simp
  | some n => rw [tainted_succ h]; split <;> simp

private theorem tainted_mono (ns : List Node) (p : String) {m m' : Nat} (h : m ≤ m') :
    tainted p (ns.take m) ⊆ tainted p (ns.take m') := by
  induction h with
  | refl => exact fun _ h => h
  | step _ ih => exact fun _ hx => tainted_step ns p _ (ih hx)

/-- The output of op `i` is tainted by `p` from `i + 1` on, when `i` reads `p` or a tainted tensor. -/
private theorem out_tainted {ns : List Node} {i : Nat} {n : Node} {p : String} (h : ns[i]? = some n)
    (hc : n.param = some p ∨ ∃ t ∈ n.ins, t ∈ tainted p (ns.take i)) {m : Nat} (hm : i < m) :
    n.out ∈ tainted p (ns.take m) := by
  refine tainted_mono ns p hm ?_
  rw [tainted_succ h]
  have : (n.param == some p || n.ins.any (tainted p (ns.take i)).contains) = true := by
    rcases hc with hc | ⟨t, ht, htt⟩
    · simp [hc]
    · simp only [Bool.or_eq_true, List.any_eq_true]
      exact Or.inr ⟨t, ht, by simpa using htt⟩
  simp [this]

/-- Along `Feeds` from an op reading `p`, each op's output is tainted by `p`. -/
private theorem reach_tainted {ns : List Node} (ho : ordered ns = true) {p : String} {i l : Nat}
    (hr : Relation.ReflTransGen (Feeds ns) i l) {a : Node} (ha : ns[i]? = some a) (hp : a.param = some p) :
    ∃ b, ns[l]? = some b ∧ b.out ∈ tainted p (ns.take (l + 1)) := by
  induction hr with
  | refl => exact ⟨a, ha, out_tainted ha (Or.inl hp) (Nat.lt_succ_self _)⟩
  | tail _ hf ih =>
    obtain ⟨c, hc, hct⟩ := ih
    obtain ⟨a', b, ha', hb, hin⟩ := hf
    have hlt := Feeds.lt ho ⟨a', b, ha', hb, hin⟩
    rw [hc] at ha'
    cases ha'
    refine ⟨b, hb, out_tainted hb (Or.inr ⟨c.out, hin, ?_⟩) (Nat.lt_succ_self _)⟩
    exact tainted_mono ns p (by omega) hct

/-- Op `j` reads CLT through its own parameter. -/
def OwnClt (ns : List Node) (j : Nat) (n : Node) : Prop :=
  ∃ p, n.param = some p ∧ n.draw = true ∧ n.psum = true ∧
    ∀ i, Relation.TransGen (Feeds ns) i j → ∀ m, ns[i]? = some m → m.param ≠ some p

/-- Op `l` feeds op `j` at its operand `i`. -/
def FeedsAt (ns : List Node) (l j i : Nat) : Prop := ∃ a b, ns[l]? = some a ∧ ns[j]? = some b ∧ b.ins[i]? = some a.out

/-- Op `j` reads CLT through its operand `i`, the output of op `k` alone. -/
def OperandClt (ns : List Node) (j : Nat) (n : Node) (i : Nat) : Prop :=
  ∃ k m p, i ∈ n.lin ∧ n.fsum.getD i false = true ∧ n.ins[i]? = some m.out ∧ ns[k]? = some m ∧
    (∀ k' m', ns[k']? = some m' → m'.out = m.out → k' = k) ∧ m.param = some p ∧ n.param ≠ some p ∧
    m.draw = true ∧ m.plin = true ∧
    (∀ l, Relation.TransGen (Feeds ns) l k → ∀ m', ns[l]? = some m' → m'.param ≠ some p) ∧
    ∀ i', i' ≠ i → ∀ l l', Relation.ReflTransGen (Feeds ns) l l' → FeedsAt ns l' j i' →
      ∀ m', ns[l]? = some m' → m'.param ≠ some p

/-- A sum of boundedly many terms is at most their count times the CLT reading (the sum of their squares). -/
theorem bounded_sum_sq_le {ι : Type*} (s : Finset ι) (t : ι → ℝ) :
    (∑ i ∈ s, t i) ^ 2 ≤ s.card * ∑ i ∈ s, t i ^ 2 :=
  sq_sum_le_card_mul_sum_sq

/-- A tensor read at op `j` that op `i` (reading `p`) reaches is tainted by `p` before `j`. -/
private theorem read_tainted {ns : List Node} (ho : ordered ns = true) {p : String} {i l j : Nat}
    (hr : Relation.ReflTransGen (Feeds ns) i l) {a : Node} (ha : ns[i]? = some a) (hp : a.param = some p)
    {b n : Node} (hb : ns[l]? = some b) (hn : ns[j]? = some n) (hin : b.out ∈ n.ins) :
    b.out ∈ tainted p (ns.take j) := by
  obtain ⟨c, hc, hct⟩ := reach_tainted ho hr ha hp
  rw [hb] at hc
  cases hc
  have hlt := Feeds.lt ho ⟨_, _, hb, hn, hin⟩
  exact tainted_mono ns p (Nat.succ_le_of_lt hlt) hct

/-- `clean` read as: no op reaching a tensor of `ts`, read at `j`, reads `p`. -/
private theorem clean_sound {ns : List Node} (ho : ordered ns = true) {p : String} {j : Nat} {n : Node}
    (hn : ns[j]? = some n) {ts : List String} (hts : ∀ t ∈ ts, t ∈ n.ins) (hc : clean ns j p ts = true)
    {l l' : Nat} (hr : Relation.ReflTransGen (Feeds ns) l l') {b : Node} (hb : ns[l']? = some b) (hbt : b.out ∈ ts)
    {m : Node} (hm : ns[l]? = some m) : m.param ≠ some p := fun hmp => by
  have := read_tainted ho hr hm hmp hb hn (hts _ hbt)
  simp only [clean, Bool.not_eq_true', List.any_eq_false] at hc
  exact hc _ hbt (by simpa using this)

private theorem producer_some {ns : List Node} {t : String} {k : Nat} (h : producer ns t = some k) :
    (∃ m, ns[k]? = some m ∧ m.out = t) ∧ ∀ k' m', ns[k']? = some m' → m'.out = t → k' = k := by
  unfold producer at h
  split at h
  · rename_i hf
    cases h
    have hk : k ∈ (List.range ns.length).filter fun k => (ns[k]?).any (·.out == t) := by rw [hf]; simp
    simp only [List.mem_filter, List.mem_range, Option.any_eq_true, beq_iff_eq] at hk
    obtain ⟨_, m, hm, hmt⟩ := hk
    refine ⟨⟨m, hm, hmt⟩, fun k' m' hm' hmt' => ?_⟩
    have hk' : k' ∈ (List.range ns.length).filter fun k => (ns[k]?).any (·.out == t) := by
      simp only [List.mem_filter, List.mem_range, Option.any_eq_true, beq_iff_eq]
      exact ⟨(List.getElem?_eq_some_iff.1 hm').1, m', hm', hmt'⟩
    rw [hf] at hk'
    simpa using hk'
  · cases h

theorem decide_sound {ns : List Node} {j : Nat} (h : (decide ns)[j]? = some true) :
    ∃ n, ns[j]? = some n ∧ (n.bounded = true ∨ OwnClt ns j n ∨ ∃ i, OperandClt ns j n i) := by
  unfold decide at h
  by_cases ho : ordered ns = true
  · simp only [ho, ↓reduceIte] at h
    obtain ⟨hj, hcl⟩ : j < ns.length ∧ cltAt ns j = true := by
      obtain ⟨a, ha, hcl⟩ : ∃ a, (List.range ns.length)[j]? = some a ∧ cltAt ns a = true := by
        simpa [List.getElem?_map] using h
      have hj : j < ns.length := by simpa using (List.getElem?_eq_some_iff.1 ha).1
      rw [List.getElem?_range hj] at ha
      cases ha
      exact ⟨hj, hcl⟩
    obtain ⟨n, hn⟩ : ∃ n, ns[j]? = some n := ⟨ns[j], List.getElem?_eq_getElem hj⟩
    refine ⟨n, hn, ?_⟩
    simp only [cltAt, hn, Bool.or_eq_true] at hcl
    rcases hcl with (hb | hown) | hop
    · exact Or.inl hb
    · right; left
      cases hpn : n.param with
      | none => simp [hpn] at hown
      | some p =>
        simp only [hpn, Bool.and_eq_true] at hown
        refine ⟨p, hpn, hown.1.1, hown.1.2, fun i hi m hm hmp => ?_⟩
        obtain ⟨l, hl, hf⟩ := Relation.TransGen.tail'_iff.1 hi
        obtain ⟨c, b, hc, hb, hin⟩ := hf
        rw [hn] at hb
        cases hb
        exact clean_sound ho hn (fun _ h => h) hown.2 hl hc hin hm hmp
    · right; right
      obtain ⟨i, -, hi⟩ := List.any_eq_true.1 hop
      refine ⟨i, ?_⟩
      simp only [operandAt, Bool.and_eq_true, Option.any_eq_true] at hi
      obtain ⟨⟨hlin, hfs⟩, t, ht, k, hk, m, hm, hmp⟩ := hi
      obtain ⟨⟨m₀, hm₀, hmt⟩, huniq⟩ := producer_some hk
      rw [hm] at hm₀
      cases hm₀
      cases hpm : m.param with
      | none => simp [hpm] at hmp
      | some p =>
        simp only [hpm, Bool.and_eq_true, bne_iff_ne, ne_eq] at hmp
        obtain ⟨⟨⟨⟨hown, hdraw⟩, hplin⟩, hk_clean⟩, hj_clean⟩ := hmp
        have hkn : ns[k]? = some m := hm
        refine ⟨k, m, p, List.contains_iff_mem.1 hlin, hfs, by rw [ht, hmt], hm,
          fun k' m' h1 h2 => huniq k' m' h1 (h2.trans hmt), hpm, hown, hdraw, hplin, ?_, ?_⟩
        · intro l hl m' hm' hmp'
          obtain ⟨l', hl', hf⟩ := Relation.TransGen.tail'_iff.1 hl
          obtain ⟨c, b, hc, hb, hin⟩ := hf
          rw [hkn] at hb
          cases hb
          exact clean_sound ho hkn (fun _ h => h) hk_clean hl' hc hin hm' hmp'
        · intro i' hi' l l' hr hfa m' hm'
          obtain ⟨b, n', hb, hn', hbi⟩ := hfa
          rw [hn] at hn'
          cases hn'
          refine clean_sound ho hn (ts := (n.ins.zipIdx.filter (·.2 != i)).map (·.1)) ?_ hj_clean hr hb ?_ hm'
          · intro t ht
            simp only [List.mem_map, List.mem_filter] at ht
            obtain ⟨⟨t', i''⟩, ⟨hmem, -⟩, rfl⟩ := ht
            exact List.fst_mem_of_mem_zipIdx hmem
          · simp only [List.mem_map, List.mem_filter, bne_iff_ne, ne_eq]
            exact ⟨(b.out, i'), ⟨List.mk_mem_zipIdx_iff_getElem?.2 hbi, hi'⟩, rfl⟩
  · simp only [ho] at h
    simp [List.getElem?_replicate] at h

open TensorEngine.Rules in
/-- `Cert.replay`'s override for an op whose coherence the core decides: no sum of it is read coherent. -/
theorem initCoherent_decided (op : OpInfo) (a : Assumptions) :
    initCoherent op { a with initCoherent := a.initCoherent.map ((op.outputName, []) :: ·) } = false ∧
      averagedCoherent op { a with initCoherent := a.initCoherent.map ((op.outputName, []) :: ·) } = false := by
  cases a.initCoherent <;> simp [initCoherent, averagedCoherent, coherentSummed, coherentEntry]

end TensorEngine.Core.Coherence
