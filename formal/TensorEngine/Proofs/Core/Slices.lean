/- The core's slice facts and `slicedComp`/`slicedSum`/`uncorrelated` decisions equal the inductive predicates they
   mirror (`Sliced`, `FlipsAlone`): a listed fact is a draw's slice along an axis, in classes of `b` coordinates,
   read through odd slots and carries; `passes` makes a carry keep a class size at most the op's own. This is the decision-level half only.
   The semantic half is `Proofs/Core/Orthogonal.lean`: if a measure-preserving involution of a draw negates one term
   and fixes the others (`Negates`), the cross moments vanish, so a sum of blocks, one per flip class, has second
   moment the sum of the blocks' (`blocks_orthogonal`), and for pairwise-uncorrelated addends the sum of the addends'
   (`sum_second_moment`). `Sliced` and `FlipsAlone` say which term flips alone under which draw: exactly `Negates`'
   hypotheses once each term is read as the block or addend, and `Independent`/`Drawn` as the other terms being fixed.
   Trusted, not proved: that the bound graph's declared flips (`draw`, `odd`, carries, joint carries, blocks,
   regroups, summed coordinates) are such measure-preserving involutions, so that `Sliced`/`FlipsAlone` entail
   `Negates`; the carries' semantics is `Proofs/Core/SliceParity.lean`'s (a `blocks` class is an orbit of the op's
   half roll, `Flip.pairs`; a regroup class the preimage of a digit class, `Flip.radix`). A flip of a set of
   independent draws (each a measure-preserving involution of its own draw) is one; under a `joint` fact's union flip
   each slot's input is negated at the class by its own draws alone (`Through`), which is `Flip` with
   `tgt := .inputs`; disjoint draw sets keep a draw from being flipped twice. Trusted: the slots' classes form one
   common coordinate set `F` (singleton classes on every slot but one). -/
import TensorEngine.Core.Slices
import TensorEngine.Proofs.Core.Dependence

namespace TensorEngine.Core.Slices

open Dependence

universe u v

/-- Every use of `p` reads a nonzero draw. -/
def Drawn (ns : List Node) (p : String) : Prop :=
  ∀ m ∈ ns, m.param = some p → m.draw = true ∧ m.zero = false

/-- Flipping the draws `ps` is read through input slot `i` of `n` alone: `n` has none of them as its parameter and
    its other inputs do not depend on them. -/
def Through (ns : List Node) (cs : List Carry) (n : Node) (i : Nat) (ps : List String) : Prop :=
  ∀ p ∈ ps, n.param ≠ some p ∧ Independent.{u, v} ns cs (without n i) p ∧ Drawn ns p

/-- The non-recursive premises of a joint fact: `chosen` is one fact per slot of `srcs`, which lists every slot of
    `n`, with disjoint draws, read each through its own slot, passing the carry, at most one in larger classes. -/
def JointOk (ns : List Node) (cs : List Carry) (n : Node) (k : Nat) (srcs : List (Nat × Nat))
    (chosen : List (Nat × List String × Nat)) : Prop :=
  srcs ≠ [] ∧ srcs.map (·.1) = List.range n.ins.length ∧ chosen.length = srcs.length ∧
    (chosen.flatMap (·.2.1)).Nodup ∧ (chosen.filter (·.2.2 > 1)).length ≤ 1 ∧
    ∀ s f, (s, f) ∈ srcs.zip chosen → Through.{u, v} ns cs n s.1 f.2.1 ∧ passes n k f.2.2 = true

/-- `t`'s axis `k` is a slice of the draws `ps`: flipping that slice of each negates it and fixes the rest. -/
inductive Sliced (ns : List Node) (cs : List Carry) : String → Nat → List String → Nat → Prop
  | own {n : Node} {k : Nat} {p : String} : n ∈ ns → (∀ c ∈ cs, c.start ≠ n.out) → (k, none) ∈ n.carry →
      none ∈ n.odd → n.param = some p → Independent.{u, v} ns cs n p → Drawn ns p →
      Sliced ns cs n.out k [p] (blockAt n k)
  | carry {n : Node} {k i ax b : Nat} {t : String} {ps : List String} : n ∈ ns → (∀ c ∈ cs, c.start ≠ n.out) →
      (k, some (i, ax)) ∈ n.carry → some i ∈ n.odd → n.ins[i]? = some t → Sliced ns cs t ax ps b →
      passes n k b = true → Through.{u, v} ns cs n i ps → Sliced ns cs n.out k ps (max b (blockAt n k))
  | joint {n : Node} {k : Nat} {srcs : List (Nat × Nat)} {chosen : List (Nat × List String × Nat)} :
      n ∈ ns → (∀ c ∈ cs, c.start ≠ n.out) → (k, srcs) ∈ n.joint → JointOk.{u, v} ns cs n k srcs chosen →
      (∀ s f, (s, f) ∈ srcs.zip chosen → ∀ t, n.ins[s.1]? = some t → Sliced ns cs t s.2 f.2.1 f.2.2) →
      Sliced ns cs n.out k (chosen.flatMap (·.2.1)) (chosen.foldl (fun m f => max m f.2.2) (blockAt n k))

variable {ns : List Node} {cs : List Carry} {n : Node} {k b : Nat} {ps : List String} {l : List Node} {fs : Facts}
  {single : Bool}

private theorem fresh_drawn {p : String} {a : Node} (h : (analyse ns cs).fresh a p = true) : Drawn ns p :=
  (fresh_facts h).2.1

private theorem through_sound {a : Analysis} {n : Node} {i : Nat} (h : through a n i ps = true)
    (ha : a = analyse ns cs) : Through.{u, v} ns cs n i ps := by
  subst ha
  intro p hp
  obtain ⟨hq, hf⟩ := Bool.and_eq_true_iff.mp (List.all_eq_true.mp h p hp)
  exact ⟨by simpa using hq, fresh_independent hf, fresh_drawn hf⟩

private abbrev Inv (ns : List Node) (cs : List Carry) (fs : Facts) : Prop :=
  ∀ t k ps b, (k, ps, b) ∈ fs.at t → Sliced.{u, v} ns cs t k ps b

private theorem picks_mem {α β : Type} {f : α → List β} {xs : List α} {ch : List β} (h : ch ∈ picks f xs) :
    ch.length = xs.length ∧ ∀ x y, (x, y) ∈ xs.zip ch → y ∈ f x := by
  induction xs generalizing ch with
  | nil =>
    simp only [picks, List.mem_singleton] at h
    subst h
    simp
  | cons x xs ih =>
    simp only [picks, List.mem_flatMap, List.mem_map] at h
    obtain ⟨y, hy, ch', hch, rfl⟩ := h
    obtain ⟨hl, hm⟩ := ih hch
    refine ⟨by simp [hl], fun x' y' hxy => ?_⟩
    rw [List.zip_cons_cons, List.mem_cons] at hxy
    rcases hxy with h | h
    · obtain ⟨rfl, rfl⟩ := Prod.mk.injEq _ _ _ _ ▸ h
      exact hy
    · exact hm x' y' h

private theorem joint_sound {k' : Nat} {srcs : List (Nat × Nat)} (hfs : Inv.{u, v} ns cs fs) (hn : n ∈ ns)
    (hnc : ∀ c ∈ cs, c.start ≠ n.out) (hm : (k, srcs) ∈ n.joint)
    (h : (k', ps, b) ∈ jointFacts (analyse ns cs) fs n k srcs) : Sliced.{u, v} ns cs n.out k' ps b := by
  unfold jointFacts at h
  split at h
  · cases h
  rename_i hne
  obtain ⟨ch, hch, hf⟩ := List.mem_filterMap.mp h
  split at hf
  · rename_i hcond
    simp only [Option.some.injEq, Prod.mk.injEq] at hf
    obtain ⟨rfl, rfl, rfl⟩ := hf
    obtain ⟨hl, hmem⟩ := picks_mem hch
    simp only [Bool.or_eq_true, Bool.not_eq_true, bne_iff_ne, ne_eq, not_or, Classical.not_not] at hne
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hcond
    have key : ∀ s f, (s, f) ∈ srcs.zip ch → ∃ t, n.ins[s.1]? = some t ∧ f ∈ fs.at t ∧ f.1 = s.2 ∧
        passes n k f.2.2 = true ∧ through (analyse ns cs) n s.1 f.2.1 = true := by
      rintro ⟨i, ax⟩ ⟨ax', ps', b'⟩ hz
      have := hmem _ _ hz
      cases hi : n.ins[i]? with
      | none => simp [hi] at this
      | some t =>
        simp only [hi, Option.elim, List.mem_filter, Bool.and_eq_true, beq_iff_eq] at this
        exact ⟨t, rfl, this.1, this.2.1.1, this.2.1.2, this.2.2⟩
    refine .joint hn hnc hm ⟨?_, ?_, hl, hcond.1, hcond.2, fun s f hz => ?_⟩ fun s f hz t ht => ?_
    · simpa using hne.1
    · exact hne.2
    · obtain ⟨t, -, -, -, hp, ht⟩ := key s f hz
      exact ⟨through_sound ht rfl, hp⟩
    · obtain ⟨t', ht', hfm, hax, -, -⟩ := key s f hz
      obtain rfl : t' = t := Option.some.inj (ht'.symm.trans ht)
      have := hfs t' f.1 f.2.1 f.2.2 hfm
      rwa [hax] at this
  · cases hf

private theorem step_sound (hfs : Inv.{u, v} ns cs fs) (hn : n ∈ ns)
    (h : (k, ps, b) ∈ step cs (analyse ns cs) fs n) : Sliced.{u, v} ns cs n.out k ps b := by
  unfold step at h
  split at h
  · cases h
  rename_i hcs
  have hnc : ∀ c ∈ cs, c.start ≠ n.out := fun c hc he => hcs (List.any_eq_true.mpr ⟨c, hc, by simp [he]⟩)
  rcases List.mem_append.mp h with h | h
  case inr =>
    obtain ⟨⟨k', srcs⟩, hm, hk⟩ := List.mem_flatMap.mp h
    exact joint_sound hfs hn hnc hm hk
  obtain ⟨⟨k', o⟩, hm, hk⟩ := List.mem_flatMap.mp h
  cases o with
  | none =>
    simp only at hk
    split at hk
    · rename_i hodd
      obtain ⟨q, hq, he⟩ := List.mem_map.mp hk
      obtain ⟨hqp, hf⟩ := List.mem_filter.mp hq
      simp only [Prod.mk.injEq] at he
      obtain ⟨rfl, rfl, rfl⟩ := he
      have hpq : n.param = some q := by simpa using hqp
      have hfr : (analyse ns cs).fresh n q = true := hf
      exact .own hn hnc hm (List.contains_iff_mem.mp hodd) hpq (fresh_independent hfr) (fresh_drawn hfr)
    · cases hk
  | some ia =>
    obtain ⟨i, ax⟩ := ia
    simp only at hk
    split at hk
    · rename_i hodd
      obtain ⟨⟨ax', qs, b0⟩, hq, he⟩ := List.mem_map.mp hk
      obtain ⟨hqm, hf⟩ := List.mem_filter.mp hq
      simp only [Prod.mk.injEq] at he
      obtain ⟨rfl, rfl, rfl⟩ := he
      obtain ⟨hab, hth⟩ := Bool.and_eq_true_iff.mp hf
      obtain ⟨hax, hpass⟩ := Bool.and_eq_true_iff.mp hab
      cases hi : n.ins[i]? with
      | none => simp [hi] at hqm
      | some t =>
        simp only [hi, Option.elim] at hqm
        have hax' : ax' = ax := by simpa using hax
        subst hax'
        exact .carry hn hnc hm (List.contains_iff_mem.mp hodd) hi (hfs t _ _ _ hqm) hpass (through_sound hth rfl)
    · cases hk

private theorem foldl_inv (hsub : ∀ m ∈ l, m ∈ ns) (hfs : Inv.{u, v} ns cs fs) :
    Inv.{u, v} ns cs (l.foldl (fun fs n => (n.out, step cs (analyse ns cs) fs n) :: fs) fs) := by
  induction l generalizing fs with
  | nil => exact hfs
  | cons m rest ih =>
    refine ih (fun x hx => hsub x (List.mem_cons_of_mem _ hx)) ?_
    intro t k ps b hkp
    simp only [Facts.at, List.lookup_cons] at hkp
    by_cases ht : t = m.out
    · subst ht
      simp at hkp
      exact step_sound hfs (hsub m (List.mem_cons_self ..)) hkp
    · have : (t == m.out) = false := by simpa using ht
      simp only [this] at hkp
      exact hfs t k ps b hkp

theorem facts_sound {t : String} (h : (k, ps, b) ∈ (facts ns cs (analyse ns cs)).at t) :
    Sliced.{u, v} ns cs t k ps b :=
  foldl_inv (fs := []) (fun _ hm => hm) (fun t k ps b h => by simp [Facts.at] at h) t k ps b h

theorem slicedComp_sound (h : slicedComp single (analyse ns cs) (facts ns cs (analyse ns cs)) n comp = true) :
    ∃ i ax t ps b, (i, ax) ∈ comp ∧ n.ins[i]? = some t ∧
      Sliced.{u, v} ns cs t ax ps b ∧ (single = true → b = 1) ∧ Through.{u, v} ns cs n i ps := by
  obtain ⟨⟨i, ax⟩, hia, hany⟩ := List.any_eq_true.mp h
  simp only [Option.any_eq_true] at hany
  obtain ⟨t, hi, hf⟩ := hany
  obtain ⟨⟨ax', ps, b⟩, hm, hq⟩ := List.any_eq_true.mp hf
  obtain ⟨hab, hth⟩ := Bool.and_eq_true_iff.mp hq
  obtain ⟨hax, hs⟩ := Bool.and_eq_true_iff.mp hab
  have hax' : ax' = ax := by simpa using hax
  subst hax'
  exact ⟨i, ax', t, ps, b, hia, hi, facts_sound hm, fun hsg => by simpa [hsg] using hs, through_sound hth rfl⟩

theorem slicedSum_sound (h : slicedSum single (analyse ns cs) (facts ns cs (analyse ns cs)) n = true) :
    n.sums ≠ [] ∧ ∀ comp ∈ n.sums, ∃ i ax t ps b, (i, ax) ∈ comp ∧ n.ins[i]? = some t ∧
      Sliced.{u, v} ns cs t ax ps b ∧ (single = true → b = 1) ∧ Through.{u, v} ns cs n i ps := by
  obtain ⟨hne, hall⟩ := Bool.and_eq_true_iff.mp h
  exact ⟨by simpa using hne, fun comp hc => slicedComp_sound (List.all_eq_true.mp hall comp hc)⟩

/-- Addend `x` of `n`, an input slot (`some i`) or the parameter (`none`), flips alone: some draw's flip negates it
    and fixes every other addend. -/
def FlipsAlone.{u', v'} (ns : List Node) (cs : List Carry) (n : Node) : Option Nat → Prop
  | some i => ∃ t k ps b, n.ins[i]? = some t ∧ Sliced.{u', v'} ns cs t k ps b ∧ Through.{u', v'} ns cs n i ps
  | none => ∃ p, n.param = some p ∧ n.draw = true ∧ Independent.{u', v'} ns cs n p ∧ Drawn ns p

/-- `x` is one of `n`'s addends. -/
def Addend (n : Node) : Option Nat → Prop
  | some i => i < n.ins.length
  | none => n.param.isSome = true

/-- Of any two distinct addends of an uncorrelated `n`, one flips alone, so their cross moment vanishes. -/
theorem uncorrelated_sound (h : uncorrelated (analyse ns cs) (facts ns cs (analyse ns cs)) n = true)
    {x y : Option Nat} (hx : Addend n x) (hy : Addend n y) (hne : x ≠ y) :
    FlipsAlone.{u, v} ns cs n x ∨ FlipsAlone.{u, v} ns cs n y := by
  unfold uncorrelated at h
  dsimp only at h
  have h' := of_decide_eq_true h
  generalize hI : (List.range n.ins.length).filter (fun i => !(n.ins[i]?).any fun t =>
    ((facts ns cs (analyse ns cs)).at t).any fun (_, ps, _) => through (analyse ns cs) n i ps) = I at h'
  generalize hpm : (n.param.isSome && !(n.draw && !(own (analyse ns cs) n).isEmpty)) = pm at h'
  have hin : ∀ i, i < n.ins.length → i ∉ I → FlipsAlone.{u, v} ns cs n (some i) := by
    intro i hi hn
    have hnf : ((n.ins[i]?).any fun t => ((facts ns cs (analyse ns cs)).at t).any fun (_, ps, _) =>
        through (analyse ns cs) n i ps) = true :=
      Classical.byContradiction fun hf =>
        hn (hI ▸ List.mem_filter.mpr ⟨List.mem_range.mpr hi, by simp [Bool.eq_false_iff.mpr hf]⟩)
    simp only [Option.any_eq_true] at hnf
    obtain ⟨t, ht, hany⟩ := hnf
    obtain ⟨⟨k, ps, b⟩, hm, hth⟩ := List.any_eq_true.mp hany
    exact ⟨t, k, ps, b, ht, facts_sound hm, through_sound hth rfl⟩
  have hpa : n.param.isSome = true → pm = false → FlipsAlone.{u, v} ns cs n none := by
    intro hs hf
    rw [← hpm, hs, Bool.true_and, Bool.not_eq_false', Bool.and_eq_true, Bool.not_eq_true'] at hf
    obtain ⟨hd, hemp⟩ := hf
    obtain ⟨q, hq⟩ := List.exists_mem_of_ne_nil _ (by simpa using hemp)
    obtain ⟨hqp, hfr⟩ := List.mem_filter.mp hq
    exact ⟨q, by simpa using hqp, hd, fresh_independent hfr, fresh_drawn hfr⟩
  refine Classical.byContradiction fun hc => ?_
  rw [not_or] at hc
  have hlen : ∀ i, i < n.ins.length → i ∈ I ∨ FlipsAlone.{u, v} ns cs n (some i) := fun i hi =>
    (Classical.em (i ∈ I)).imp_right (hin i hi)
  cases x with
  | none =>
    cases y with
    | none => exact hne rfl
    | some j =>
      have hj := (hlen j hy).resolve_right hc.2
      have hp : pm = true := Classical.byContradiction fun hf =>
        hc.1 (hpa hx (by simpa using hf))
      have := List.length_pos_of_mem hj
      have h2 : (if pm = true then 1 else 0) = 1 := by simp [hp]
      omega
  | some i =>
    have hi := (hlen i hx).resolve_right hc.1
    cases y with
    | none =>
      have hp : pm = true := Classical.byContradiction fun hf =>
        hc.2 (hpa hy (by simpa using hf))
      have := List.length_pos_of_mem hi
      have h2 : (if pm = true then 1 else 0) = 1 := by simp [hp]
      omega
    | some j =>
      have hj := (hlen j hy).resolve_right hc.2
      have hjne : j ≠ i := fun e => hne (by rw [e])
      have := List.length_pos_of_mem (List.mem_erase_of_ne hjne |>.mpr hj)
      rw [List.length_erase_of_mem hi] at this
      split at h' <;> omega

end TensorEngine.Core.Slices
