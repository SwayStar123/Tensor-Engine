/- Verifies the core's slice facts and `sumAt`: a listed fact is a draw's slice along an axis, read through odd slots
   and carries. Trusted: per-op odd slots, carries and summed coordinates, and the flip symmetry of a draw. -/
import TensorEngine.Core.Slices
import TensorEngine.Proofs.Core.Dependence

namespace TensorEngine.Core.Slices

open Dependence

universe u v

/-- Every use of `p` reads a nonzero draw. -/
def Drawn (ns : List Node) (p : String) : Prop :=
  ∀ m ∈ ns, m.param = some p → m.draw = true ∧ m.zero = false

/-- `t`'s axis `k` is a slice of draw `p`: flipping that slice negates it and fixes the rest. -/
inductive Sliced (ns : List Node) (cs : List Carry) : String → Nat → String → Prop
  | own {n : Node} {k : Nat} {p : String} : n ∈ ns → (∀ c ∈ cs, c.start ≠ n.out) → (k, none) ∈ n.carry →
      none ∈ n.odd → n.param = some p → Independent.{u, v} ns cs n p → Drawn ns p → Sliced ns cs n.out k p
  | carry {n : Node} {k i ax : Nat} {t p : String} : n ∈ ns → (∀ c ∈ cs, c.start ≠ n.out) →
      (k, some (i, ax)) ∈ n.carry → some i ∈ n.odd → n.ins[i]? = some t → Sliced ns cs t ax p →
      n.param ≠ some p → Independent.{u, v} ns cs (without n i) p → Drawn ns p → Sliced ns cs n.out k p

variable {ns : List Node} {cs : List Carry} {n : Node} {k : Nat} {p : String} {l : List Node} {fs : Facts}

private theorem fresh_drawn {a : Node} (h : (analyse ns cs).fresh a p = true) : Drawn ns p :=
  (fresh_facts h).2.1

private theorem through_sound {a : Analysis} {n : Node} {i : Nat} (h : through a n i p = true)
    (ha : a = analyse ns cs) :
    n.param ≠ some p ∧ Independent ns cs (without n i) p ∧ Drawn ns p := by
  subst ha
  obtain ⟨hp, hf⟩ := Bool.and_eq_true_iff.mp h
  exact ⟨by simpa using hp, fresh_independent hf, fresh_drawn hf⟩

private abbrev Inv (ns : List Node) (cs : List Carry) (fs : Facts) : Prop :=
  ∀ t k p, (k, p) ∈ fs.at t → Sliced.{u, v} ns cs t k p

private theorem step_sound (hfs : Inv.{u, v} ns cs fs) (hn : n ∈ ns)
    (h : (k, p) ∈ step cs (analyse ns cs) fs n) : Sliced.{u, v} ns cs n.out k p := by
  unfold step at h
  split at h
  · cases h
  rename_i hcs
  have hnc : ∀ c ∈ cs, c.start ≠ n.out := fun c hc he => hcs (List.any_eq_true.mpr ⟨c, hc, by simp [he]⟩)
  obtain ⟨⟨k', o⟩, hm, hk⟩ := List.mem_flatMap.mp h
  cases o with
  | none =>
    simp only at hk
    split at hk
    · rename_i hodd
      obtain ⟨q, hq, he⟩ := List.mem_map.mp hk
      obtain ⟨hqp, hf⟩ := List.mem_filter.mp hq
      have hpq : n.param = some p := by
        have := Prod.mk.inj he
        obtain ⟨rfl, rfl⟩ := this
        simpa using hqp
      have hk' : k' = k := (Prod.mk.inj he).1
      subst hk'
      have hfr : (analyse ns cs).fresh n p = true := by
        have := (Prod.mk.inj he).2
        subst this
        exact hf
      exact .own hn hnc hm (List.contains_iff_mem.mp hodd) hpq (fresh_independent hfr) (fresh_drawn hfr)
    · cases hk
  | some ia =>
    obtain ⟨i, ax⟩ := ia
    simp only at hk
    split at hk
    · rename_i hodd
      obtain ⟨⟨ax', q⟩, hq, he⟩ := List.mem_map.mp hk
      obtain ⟨hqm, hf⟩ := List.mem_filter.mp hq
      have hk' := Prod.mk.inj he
      obtain ⟨rfl, rfl⟩ := hk'
      obtain ⟨hax, hth⟩ := Bool.and_eq_true_iff.mp hf
      cases hi : n.ins[i]? with
      | none => simp [hi] at hqm
      | some t =>
        simp only [hi, Option.elim] at hqm
        obtain ⟨hne, hind, hdr⟩ := through_sound hth rfl
        have hax' : ax' = ax := by simpa using hax
        subst hax'
        exact .carry hn hnc hm (List.contains_iff_mem.mp hodd) hi (hfs t _ _ hqm) hne hind hdr
    · cases hk

private theorem foldl_inv (hsub : ∀ m ∈ l, m ∈ ns) (hfs : Inv.{u, v} ns cs fs) :
    Inv.{u, v} ns cs (l.foldl (fun fs n => (n.out, step cs (analyse ns cs) fs n) :: fs) fs) := by
  induction l generalizing fs with
  | nil => exact hfs
  | cons m rest ih =>
    refine ih (fun x hx => hsub x (List.mem_cons_of_mem _ hx)) ?_
    intro t k p hkp
    simp only [Facts.at, List.lookup_cons] at hkp
    by_cases ht : t = m.out
    · subst ht
      simp at hkp
      exact step_sound hfs (hsub m (List.mem_cons_self ..)) hkp
    · have : (t == m.out) = false := by simpa using ht
      simp only [this] at hkp
      exact hfs t k p hkp

theorem facts_sound (h : (k, p) ∈ (facts ns cs (analyse ns cs)).at t) : Sliced.{u, v} ns cs t k p :=
  foldl_inv (fs := []) (fun _ hm => hm) (fun t k p h => by simp [Facts.at] at h) t k p h

theorem sumAt_sound (h : sumAt (analyse ns cs) (facts ns cs (analyse ns cs)) n = true) :
    n.sums ≠ [] ∧ ∀ comp ∈ n.sums, ∃ i ax t p, (i, ax) ∈ comp ∧ n.ins[i]? = some t ∧ Sliced.{u, v} ns cs t ax p ∧
      n.param ≠ some p ∧ Independent.{u, v} ns cs (without n i) p ∧ Drawn ns p := by
  obtain ⟨hne, hall⟩ := Bool.and_eq_true_iff.mp h
  refine ⟨by simpa using hne, fun comp hc => ?_⟩
  obtain ⟨⟨i, ax⟩, hia, hany⟩ := List.any_eq_true.mp (List.all_eq_true.mp hall comp hc)
  simp only [Option.any_eq_true] at hany
  obtain ⟨t, hi, hf⟩ := hany
  obtain ⟨⟨ax', p⟩, hm, hq⟩ := List.any_eq_true.mp hf
  obtain ⟨hax, hth⟩ := Bool.and_eq_true_iff.mp hq
  have hax' : ax' = ax := by simpa using hax
  subst hax'
  obtain ⟨hp, hind, hdr⟩ := through_sound hth rfl
  exact ⟨i, ax', t, p, hia, hi, facts_sound hm, hp, hind, hdr⟩

end TensorEngine.Core.Slices
