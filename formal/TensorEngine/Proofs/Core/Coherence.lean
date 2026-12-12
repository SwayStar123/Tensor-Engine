/- The init-coherence decision (`Core/Coherence.lean`) is sound: an op it reads CLT has a sign-symmetric draw for a
   parameter, sums only over coordinates with a parameter axis, and no op upstream of what it reads (`Feeds`'s
   transitive closure) reads that parameter (`decide_sound`), so the parity argument and the independence
   claims.LINEAR_INIT_FORWARD rests on apply; a replay of such an op reads its sums CLT (`initCoherent_decided`).
   Trusted: the op lines' `draw`, `psum` and read tensors. -/
import TensorEngine.Core.Coherence
import TensorEngine.Rules.Read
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

theorem decide_sound {ns : List Node} {j : Nat} (h : (decide ns)[j]? = some true) :
    ∃ n p, ns[j]? = some n ∧ n.param = some p ∧ n.draw = true ∧ n.psum = true ∧
      ∀ i, Relation.TransGen (Feeds ns) i j → ∀ m, ns[i]? = some m → m.param ≠ some p := by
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
    simp only [cltAt, hn] at hcl
    cases hpn : n.param with
    | none => simp [hpn] at hcl
    | some p =>
      simp only [hpn, Bool.and_eq_true, Bool.not_eq_true'] at hcl
      refine ⟨n, p, hn, hpn, hcl.1.1, hcl.1.2, fun i hi m hm hmp => ?_⟩
      obtain ⟨l, hl, hf⟩ := Relation.TransGen.tail'_iff.1 hi
      obtain ⟨c, hc, hct⟩ := reach_tainted ho hl hm hmp
      obtain ⟨a', b, ha', hb, hin⟩ := hf
      rw [hc] at ha'
      cases ha'
      rw [hn] at hb
      cases hb
      have hlt := Feeds.lt ho ⟨_, _, hc, hn, hin⟩
      have := tainted_mono ns p (Nat.succ_le_of_lt hlt) hct
      have hany : n.ins.any (tainted p (ns.take j)).contains = true :=
        List.any_eq_true.2 ⟨c.out, hin, by simpa using this⟩
      simp [hany] at hcl
  · simp only [ho] at h
    simp [List.getElem?_map] at h

open TensorEngine.Rules in
/-- `Cert.replay`'s override for an op whose coherence the core decides: no sum of it is read coherent. -/
theorem initCoherent_decided (op : OpInfo) (a : Assumptions) :
    initCoherent op { a with initCoherent := a.initCoherent.map ((op.outputName, []) :: ·) } = false ∧
      averagedCoherent op { a with initCoherent := a.initCoherent.map ((op.outputName, []) :: ·) } = false := by
  cases a.initCoherent <;> simp [initCoherent, averagedCoherent, coherentSummed, coherentEntry]

end TensorEngine.Core.Coherence
