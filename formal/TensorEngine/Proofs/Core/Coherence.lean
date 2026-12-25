/- A sum read CLT at init pairs each summed coordinate with a slice-flip symmetric parameter whose draw cannot affect
   the inputs, including through stream carries, or with an input sliced by such a draw (`Proofs/Core/Slices.lean`), or
   its terms are each odd in a zero parameter (`zero_sound`); with one-coordinate slices the sum reads CLT on both sides
   (`exact_sound`). Per summed coordinate the same (`comp_sound`). A premised reading is the reading of the graph with
   each premised parameter a draw (`readings_sound`), which changes no other node (`premised_eq`).
   Trusted: the bound ops, blocks and draw laws. -/
import TensorEngine.Core.Coherence
import TensorEngine.Proofs.Core.Slices
import TensorEngine.Rules.Read

namespace TensorEngine.Core.Coherence

open Dependence

universe u v

/-- `n`'s parameter is a fresh draw on every summed coordinate. -/
def FreshSums (ns : List Node) (cs : List Carry) (n : Node) : Prop :=
  wellFormed ns cs = true ∧ ∃ p, n.param = some p ∧ n.draw = true ∧ n.psum = true ∧ Independent.{u, v} ns cs n p

/-- Every term of `n`'s sums is odd in its parameter, which is zero. -/
def ZeroSums (n : Node) : Prop := n.psum = true ∧ n.pzero = true

/-- Summed coordinate `comp` of `n` has an input slot sliced along it (in one-coordinate classes where `single`) by
    draws read through that slot alone. -/
def SlicedComp (ns : List Node) (cs : List Carry) (n : Node) (single : Bool) (comp : List (Nat × Nat)) : Prop :=
  ∃ i ax t ps b, (i, ax) ∈ comp ∧ n.ins[i]? = some t ∧ Slices.Sliced.{u, v} ns cs t ax ps b ∧
    (single = true → b = 1) ∧ Slices.Through.{u, v} ns cs n i ps

/-- Every summed coordinate of `n` is `SlicedComp`. -/
def SlicedSums (ns : List Node) (cs : List Carry) (n : Node) (single : Bool) : Prop :=
  n.sums ≠ [] ∧ ∀ comp ∈ n.sums, SlicedComp.{u, v} ns cs n single comp

private theorem fresh_sound {ns : List Node} {cs : List Carry} {j : Nat} (h : cltAt ns (analyse ns cs) j = true) :
    ∃ n, ns[j]? = some n ∧ FreshSums.{u, v} ns cs n := by
  simp only [cltAt, Option.any_eq_true, Bool.and_eq_true] at h
  obtain ⟨n, hn, p, hp, hs, hf⟩ := h
  have facts := fresh_facts hf
  have hd := facts.2.1 n (List.mem_iff_getElem?.mpr ⟨j, hn⟩) hp
  exact ⟨n, hn, facts.1, p, hp, hd.1, hs, fresh_independent hf⟩

private theorem zero_at {ns : List Node} {j : Nat} (h : zeroAt ns j = true) : ∃ n, ns[j]? = some n ∧ ZeroSums n := by
  simp only [zeroAt, Option.any_eq_true, Bool.and_eq_true] at h
  obtain ⟨n, hn, hp, hz⟩ := h
  exact ⟨n, hn, hp, hz⟩

private theorem sliced_sound {single : Bool} {ns : List Node} {cs : List Carry} {j : Nat}
    (h : (ns[j]?).any (Slices.slicedSum single (analyse ns cs) (Slices.facts ns cs (analyse ns cs))) = true) :
    ∃ n, ns[j]? = some n ∧ SlicedSums.{u, v} ns cs n single := by
  simp only [Option.any_eq_true] at h
  obtain ⟨n, hn, hsum⟩ := h
  obtain ⟨hne, hall⟩ := Slices.slicedSum_sound hsum
  exact ⟨n, hn, hne, hall⟩

private theorem range_at {α : Type} {f : Nat → α} {m j : Nat} {x : α} (h : ((List.range m).map f)[j]? = some x) :
    f j = x := by
  rw [List.getElem?_map] at h
  by_cases hj : j < m
  · rw [List.getElem?_range hj] at h
    exact Option.some.inj h
  · rw [List.getElem?_eq_none (by simpa using hj)] at h
    cases h

private theorem same_node {ns : List Node} {j : Nat} {n m : Node} (hn : ns[j]? = some n) (hm : ns[j]? = some m) :
    m = n := Option.some.inj (hm.symm.trans hn)

theorem clt_sound {ns : List Node} {cs : List Carry} {j : Nat} {r : Reading} (h : (read ns cs)[j]? = some r)
    (hc : r.clt = true) : ∃ n, ns[j]? = some n ∧ (FreshSums.{u, v} ns cs n ∨ SlicedSums.{u, v} ns cs n false) := by
  have := range_at h
  subst this
  rcases Bool.or_eq_true_iff.mp hc with hf | hs
  · obtain ⟨n, hn, hw⟩ := fresh_sound hf
    exact ⟨n, hn, .inl hw⟩
  · obtain ⟨n, hn, hw⟩ := sliced_sound hs
    exact ⟨n, hn, .inr hw⟩

/-- Op `j` sums over parameter coordinates (each term odd in its parameter: trusted, `Node.psum`) of a zero parameter,
    so every term is zero. -/
theorem zero_sound {ns : List Node} {cs : List Carry} {j : Nat} {r : Reading} (h : (read ns cs)[j]? = some r)
    (hc : r.zero = true) : ∃ n, ns[j]? = some n ∧ ZeroSums n := by
  have := range_at h
  subst this
  exact zero_at hc

/-- Every slice is of one-coordinate classes: the sum's terms are single, so it reads CLT on both sides. -/
theorem exact_sound {ns : List Node} {cs : List Carry} {j : Nat} {r : Reading} (h : (read ns cs)[j]? = some r)
    (hc : r.exact = true) :
    ∃ n, ns[j]? = some n ∧ (FreshSums.{u, v} ns cs n ∨ SlicedSums.{u, v} ns cs n true) := by
  have := range_at h
  subst this
  rcases Bool.or_eq_true_iff.mp hc with hf | hs
  · obtain ⟨n, hn, hw⟩ := fresh_sound hf
    exact ⟨n, hn, .inl hw⟩
  · obtain ⟨n, hn, hw⟩ := sliced_sound hs
    exact ⟨n, hn, .inr hw⟩

/-- Summed coordinate `k` of op `j` read CLT. -/
theorem comp_sound {ns : List Node} {cs : List Carry} {j k : Nat} {r : Reading} (h : (read ns cs)[j]? = some r)
    (hc : r.comps[k]? = some true) :
    ∃ n comp, ns[j]? = some n ∧ n.sums[k]? = some comp ∧
      (FreshSums.{u, v} ns cs n ∨ ZeroSums n ∨ SlicedComp.{u, v} ns cs n false comp) := by
  have := range_at h
  subst this
  cases hn : ns[j]? with
  | none => simp [hn] at hc
  | some n =>
    simp only [hn, Option.map_some, Option.getD_some, List.getElem?_map, Option.map_eq_some_iff] at hc
    obtain ⟨comp, hk, hb⟩ := hc
    refine ⟨n, comp, rfl, hk, ?_⟩
    rcases Bool.or_eq_true_iff.mp hb with hw | hs
    · rcases Bool.or_eq_true_iff.mp hw with hf | hz
      · obtain ⟨m, hm, hw⟩ := fresh_sound hf
        exact .inl (same_node hn hm ▸ hw)
      · obtain ⟨m, hm, hw⟩ := zero_at hz
        exact .inr (.inl (same_node hn hm ▸ hw))
    · exact .inr (.inr (Slices.slicedComp_sound hs))

private theorem decided {f : Reading → Bool} {ns : List Node} {cs : List Carry} {j : Nat}
    (h : ((read ns cs).map f)[j]? = some true) : ∃ r, (read ns cs)[j]? = some r ∧ f r = true := by
  simpa [List.getElem?_map] using h

/-- The certificate's per-op reading (`decide`). -/
theorem decide_sound {ns : List Node} {cs : List Carry} {j : Nat} (h : (decide ns cs).1[j]? = some true) :
    ∃ n, ns[j]? = some n ∧ (FreshSums.{u, v} ns cs n ∨ SlicedSums.{u, v} ns cs n false) := by
  obtain ⟨r, hr, hc⟩ := decided h
  exact clt_sound hr hc

theorem decide_exact_sound {ns : List Node} {cs : List Carry} {j : Nat} (h : (decide ns cs).2.1[j]? = some true) :
    ∃ n, ns[j]? = some n ∧ (FreshSums.{u, v} ns cs n ∨ SlicedSums.{u, v} ns cs n true) := by
  obtain ⟨r, hr, hc⟩ := decided h
  exact exact_sound hr hc

/-- Reading a node as premised changes nothing unless it has a premise. -/
theorem premised_eq {n : Node} (h : n.premise = none) : premised n = n := by
  cases n
  simp_all [premised]

/-- A reading is the plain one with no premise, or the premised graph's (`premised`) on every node's premise. -/
theorem readings_sound {ns : List Node} {cs : List Carry} {j : Nat} {r : Reading} {ps : List String}
    (h : (readings ns cs)[j]? = some (r, ps)) :
    (ps = [] ∧ (read ns cs)[j]? = some r) ∨
      (ps = (ns.filterMap (·.premise)).eraseDups ∧ (read (ns.map premised) cs)[j]? = some r) := by
  simp only [readings, List.getElem?_map, Option.map_eq_some_iff] at h
  obtain ⟨⟨r0, q⟩, hz, he⟩ := h
  obtain ⟨h0, hq⟩ := List.getElem?_zip_eq_some.mp hz
  by_cases hb : (q == r0) = true
  · simp only [hb, ite_true, Prod.mk.injEq] at he
    exact .inl ⟨he.2.symm, he.1 ▸ h0⟩
  · simp only [hb, Bool.false_eq_true, ite_false, Prod.mk.injEq] at he
    exact .inr ⟨he.2.symm, he.1 ▸ hq⟩

open TensorEngine.Rules in
/-- `Cert.replay`'s assumptions at an op whose coherence the core decides: no sum of it is read coherent, its averaged
    count as the engine reads it. -/
theorem initCoherent_decided (op : OpInfo) (a : Assumptions) :
    initCoherent op (coreDecided op a) = false ∧ averagedCoherent op (coreDecided op a) = averagedCoherent op a := by
  cases h : a.initCoherent with
  | none => simp [coreDecided, h, initCoherent, averagedCoherent, coherentSummed, coherentEntry]
  | some es => simp [coreDecided, h, initCoherent, averagedCoherent, coherentSummed, coherentEntry, List.filter_filter]

end TensorEngine.Core.Coherence
