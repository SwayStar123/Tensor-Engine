/- Soundness of a coefficient's verdict (`Core/Verdict.lean`): a coefficient it certifies is lexicographically maximal,
   in closure order holding the pins read, over the listed rows and the disjunctions its proofs split on, and over its
   masked LP, every row of which is `0 ≤ 0` or a listed row whose rejection is none (`Proofs/Core/Cert.lean` adds the
   recipe's rows and shows the disjunctions hold); the verdict is prefix-closed (`verdict_prefix`) and the targets a step's
   LP fixes are earlier lex steps' (`sub_order_before`). -/
import TensorEngine.Core.Chain
import TensorEngine.Proofs.Solver

namespace TensorEngine.Core.Cert

open TensorEngine.Solver TensorEngine.Rules

/-- The core shows a premise at an op only as the two forward premises at a use shown independent, the product law at
    a contraction whose product law it decides, the position premise at an average it decides whose counts are all
    width-free, or the selection premise at an op whose term's moves read each input entry once, or a moment fact. -/
theorem discharged_iff (c : Cert) (op : Nat) (premise : String) :
    c.discharged op premise = true ↔
      c.indep.getD op false = true ∧ (premise = "random forward independence" ∨ premise = "vanishing Z-dot") ∨
        c.product.getD op false = true ∧ premise = "contraction forward product law" ∨
        ((c.coreAverage op).isSome = true ∧ c.freeCounts.getD op false = true ∧
          premise = "position-reduction initialization independence and trained-change coherence") ∨
        (∃ g, c.ops[op]? = some g ∧ Selection.once g.moves = true ∧ premise = "injective selection") ∨
        (premise ∈ ["orthogonal addends", "independent product factors", "nonzero norm rows"] ∧
          c.moment op = some premise) := by
  have shows : (c.ops[op]?).any (·.shows premise) = true ↔
      ∃ g, c.ops[op]? = some g ∧ Selection.once g.moves = true ∧ premise = "injective selection" := by
    cases c.ops[op]? <;> simp [GOp.shows, selectionPremise, and_comm]
  simp only [Cert.discharged, productPremise, positionPremise, Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq,
    List.contains_iff_mem, independentPremises, momentPremises, List.mem_cons, List.not_mem_nil, or_false, or_assoc, and_assoc, shows]

/-- Claim `claim`'s premise `premise` gives way to `a` exactly where `a` is their `Generated.momentAlternatives` row,
    with premises and claims, each of its premises read at `out` (`premised_iff`), and the premise itself not. -/
theorem alternative_eq_some_iff (c : Cert) (out claim premise : String) (a : Generated.MomentAlternative) :
    c.alternative out claim premise = some a ↔
      Generated.momentAlternatives.find? (fun a => a.claim == claim && a.premise == premise) = some a ∧
        a.premises ≠ [] ∧ a.claims ≠ [] ∧
        c.premised out premise = false ∧ ∀ q ∈ a.premises, c.premised out q = true := by
  unfold Cert.alternative
  cases h : Generated.momentAlternatives.find? (fun a => a.claim == claim && a.premise == premise) with
  | none => simp
  | some b =>
    simp only [Option.bind_eq_bind, Option.bind_some, Option.some.injEq]
    by_cases hg : (!b.premises.isEmpty && !b.claims.isEmpty && !c.premised out premise &&
        b.premises.all (c.premised out)) = true
    · simp only [hg, guard, ite_true]
      simp only [Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff, List.all_eq_true] at hg
      obtain ⟨⟨⟨hp, hc⟩, hn⟩, ha⟩ := hg
      constructor
      · rintro ⟨⟩
        exact ⟨rfl, hp, hc, hn, ha⟩
      · rintro ⟨rfl, -⟩
        rfl
    · simp only [hg, guard]
      constructor
      · intro hs
        simp at hs
      · rintro ⟨rfl, hp, hc, hn, ha⟩
        exfalso
        apply hg
        simp only [Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff, List.all_eq_true]
        exact ⟨⟨⟨hp, hc⟩, hn⟩, ha⟩

/-- For any `Cert` record, `flipShows` checks the stored mean-zero bit, the claim/premise pair and the untied flag.
    For a parsed certificate, `DepthCert.lean`'s `flipShows_flips` links that bit to the depth decision and proves
    `Flips` for the summed write slots given the block schedule (`Block`), execution (`Bound`) and sampling (`Fresh`). -/
theorem flipShows_iff (c : Cert) (op : Nat) (claim premise : String) :
    c.flipShows op claim premise = true ↔
      c.meanZero.getD op false = true ∧ (claim, premise) ∈ Generated.flipShown ∧
        ∃ g, c.ops[op]? = some g ∧
          Protocol.str g.fields "oname" ∉ (Protocol.str c.assume "dt" "-").splitOn "|" := by
  simp [Cert.flipShows, Option.any_eq_true, and_assoc]

/-- A call keeps every claim premise except those the core shows (`discharged_iff`, `flipShows_iff`) and, at a forward
    call tied to a matrix in the forward master-theorem mask, the two forward premises. A kept premise is read as itself, or,
    where it gives way to its `alternative` at the op's output, as each of the alternative's premises resting each of
    its claims (never the replaced claim); at such a forward call it rests on `limitPremise` for each claim that rested
    on one of the two; a lookup whose share the core reads on the ids' law rests on it (`Cert.lookupShare`). -/
theorem restsOn_iff (c : Cert) (op : Nat) (pass : Pass) (claims : List String) (claim premise : String) :
    (claim, premise) ∈ restsOn c op pass claims ↔
      (∃ k q, (k, q) ∈ claimRests c op claims ∧
        ¬(c.discharged op q = true ∨ c.flipShows op k q = true ∨
          pass = .forward ∧ c.limit.replaces op = true ∧ q ∈ independentPremises) ∧
        (c.alternative (((c.ops[op]?).map (·.out)).getD "") k q = none ∧ claim = k ∧ premise = q ∨
          ∃ a, c.alternative (((c.ops[op]?).map (·.out)).getD "") k q = some a ∧
            (∃ s, (claim, s) ∈ a.claims) ∧ premise ∈ a.premises)) ∨
      (pass = .forward ∧ c.limit.replaces op = true ∧ claim ∈ claims ∧
        (∃ q, (claim, q) ∈ claimRests c op claims ∧ q ∈ independentPremises) ∧ premise = limitPremise) ∨
      (((c.ops[op]?).bind c.lookupShare).any (·.2) = true ∧ claim = Generated.lookupRows ∧
        premise = Generated.uniformIdGrowth) := by
  have keep : ∀ k q, (!(c.discharged op q || c.flipShows op k q || (pass == .forward && c.limit.replaces op) &&
      independentPremises.contains q)) = true ↔
      ¬(c.discharged op q = true ∨ c.flipShows op k q = true ∨
        pass = .forward ∧ c.limit.replaces op = true ∧ q ∈ independentPremises) := by
    intro k q
    cases c.discharged op q <;> cases c.flipShows op k q <;> cases c.limit.replaces op <;> cases pass <;> simp
  simp only [restsOn, kept, List.mem_append, List.mem_flatMap, List.mem_filter]
  rw [or_assoc]
  apply or_congr
  · constructor
    · rintro ⟨⟨k, q⟩, ⟨hm, hk⟩, hp⟩
      refine ⟨k, q, hm, (keep k q).1 hk, ?_⟩
      cases ha : c.alternative (((c.ops[op]?).map (·.out)).getD "") k q with
      | none =>
        simp only [ha, List.mem_singleton, Prod.mk.injEq] at hp
        exact Or.inl ⟨rfl, hp⟩
      | some a =>
        simp only [ha, List.mem_flatMap, List.mem_map] at hp
        obtain ⟨⟨n, s⟩, hn, q', hq', he⟩ := hp
        simp only [Prod.mk.injEq] at he
        obtain ⟨rfl, rfl⟩ := he
        exact Or.inr ⟨a, rfl, ⟨s, hn⟩, hq'⟩
    · rintro ⟨k, q, hm, hk, ⟨ha, rfl, rfl⟩ | ⟨a, ha, ⟨s, hn⟩, hq⟩⟩
      · exact ⟨(claim, premise), ⟨hm, (keep claim premise).2 hk⟩, by simp [ha]⟩
      · refine ⟨(k, q), ⟨hm, (keep k q).2 hk⟩, ?_⟩
        simp only [ha, List.mem_flatMap, List.mem_map]
        exact ⟨(claim, s), hn, premise, hq, rfl⟩
  apply or_congr
  · generalize c.limit.replaces op = l
    cases l <;> cases pass <;> simp [List.mem_eraseDups, and_assoc, @eq_comm _ limitPremise]
  · cases ((c.ops[op]?).bind c.lookupShare).any (·.2) <;> simp [@eq_comm _ Generated.lookupRows,
      @eq_comm _ Generated.uniformIdGrowth]

/-- A claim as a call reads it (`reread`): pinned to its side exactly where it is a claim of the alternative a read
    claim's kept premise gives way to (`Cert.swap`), unpinned exactly where it is a read claim whose premises all
    stay. -/
theorem mem_reread_iff (c : Cert) (op : Nat) (pass : Pass) (claims : List String) (name : String)
    (pin : Option Generated.Side) :
    (name, pin) ∈ reread c op pass claims ↔
      ∃ claim ∈ claims, c.swap op pass claim = none ∧ name = claim ∧ pin = none ∨
        ∃ a s, c.swap op pass claim = some a ∧ (name, s) ∈ a.claims ∧ pin = some s := by
  simp only [reread, List.mem_eraseDups, List.mem_flatMap]
  refine exists_congr fun claim => and_congr_right fun _ => ?_
  cases c.swap op pass claim with
  | none => simp
  | some a =>
    simp only [List.mem_map, Prod.mk.injEq, reduceCtorEq, false_and, false_or, Option.some.injEq]
    constructor
    · rintro ⟨⟨n, s⟩, hn, rfl, rfl⟩
      exact ⟨a, s, rfl, hn, rfl⟩
    · rintro ⟨b, s, ⟨⟩, hn, rfl⟩
      exact ⟨(name, s), hn, rfl, rfl⟩

/-- An op in the answered certificate's forward mask is marked by `limitOps` (the mask also drops the ops the core shows
    independent). -/
theorem withLimit_limit {c : Cert} {op : Nat}
    (h : (Netsor.withLimit c).1.limit.mask.getD op false = true) : (Netsor.limitOps c .forward)[op]? = some true := by
  simp only [Netsor.withLimit, Netsor.limitOf, Netsor.limitOps] at h ⊢
  cases hc : Netsor.compile c with
  | error e => simp [hc] at h
  | ok p =>
    simp only [hc] at h ⊢
    by_cases hu : (p.unshared && p.atInit.kinkFree) = true
    · simp only [hu, ite_true, List.getD_eq_getElem?_getD, List.getElem?_toArray] at h ⊢
      by_cases ho : op < c.ops.length
      · simp only [List.getElem?_map, List.getElem?_range ho, List.getElem?_eq_getElem ho, Option.map_some,
          Option.getD_some, Bool.and_eq_true] at h
        simp only [Netsor.Prog.limitOps, Netsor.Stream.eligible, hu, ite_true, List.getElem?_map, List.getElem?_eq_getElem ho,
          Option.map_some, Option.some.injEq, Bool.and_eq_true]
        exact h.1
      · simp [List.getElem?_eq_none (by simpa using ho : (List.range c.ops.length).length ≤ op)] at h
    · simp [hu] at h

/-- A (claim, premise) the answered certificate's (`ready`) `restsOn` adds, not read from the claim table, is a claim
    of an alternative a kept premise of a read claim gives way to, resting on one of its premises, read at the op
    (`premised_iff`; the replaced premise is not); or `limitPremise` at a forward call tied to a marked matrix, for a claim
    that rested on a forward independence premise; or a lookup's ids' law where its share rests on it. -/
theorem restsOn_route {c : Cert} {op : Nat} {pass : Pass} {claims : List String} {claim premise : String}
    (h : (claim, premise) ∈ restsOn (ready c) op pass claims)
    (hn : (claim, premise) ∉ claimRests (ready c) op claims) :
    (∃ k q a s, (k, q) ∈ claimRests (ready c) op claims ∧
      (ready c).alternative ((((ready c).ops[op]?).map (·.out)).getD "") k q = some a ∧
      (claim, s) ∈ a.claims ∧ premise ∈ a.premises ∧
      (ready c).premised ((((ready c).ops[op]?).map (·.out)).getD "") premise = true ∧
      (ready c).premised ((((ready c).ops[op]?).map (·.out)).getD "") q = false) ∨
    pass = .forward ∧ (Netsor.withLimit c).1.limit.replaces op = true ∧
      (Netsor.limitOps c .forward)[op]? = some true ∧ claim ∈ claims ∧
      (∃ q, (claim, q) ∈ claimRests c op claims ∧ q ∈ independentPremises) ∧ premise = limitPremise ∨
    ((((ready c).ops[op]?).bind (ready c).lookupShare).any (·.2) = true ∧ claim = Generated.lookupRows ∧
      premise = Generated.uniformIdGrowth) := by
  rcases (restsOn_iff _ _ _ _ _ _).1 h with
    ⟨k, q, hm, -, ⟨-, rfl, rfl⟩ | ⟨a, ha, ⟨s, hs⟩, hp⟩⟩ | ⟨hp, hl, hcl, hq, he⟩ | hlaw
  · exact absurd hm hn
  · obtain ⟨-, -, -, hq, hall⟩ := (alternative_eq_some_iff _ _ _ _ _).1 ha
    exact Or.inl ⟨k, q, a, s, hm, ha, hs, hp, hall premise hp, hq⟩
  · exact Or.inr (Or.inl ⟨hp, hl, withLimit_limit (Bool.and_eq_true_iff.mp hl).1, hcl, hq, he⟩)
  · exact Or.inr (Or.inr hlaw)

/-- `lifts`: some source reads `bwdPremise`, and each that does is `lifted`. -/
theorem lifts_iff (marked : List Bool) (ps : List Source) :
    Source.lifts marked ps = true ↔
      (∃ s ∈ ps, s.premise = bwdPremise) ∧ ∀ s ∈ ps, s.premise = bwdPremise → s.lifted marked = true := by
  simp [Source.lifts, List.filter_eq_nil_iff, List.all_eq_true, or_iff_not_imp_left]

/-- A report's premises (`relabel`): every read premise but `bwdPremise`; `bwdPremise` unless the read `lifts`; and
    `adds` exactly where it does. -/
theorem relabel_iff (marked : List Bool) (adds : List String) (ps : List Source) (p : String) :
    p ∈ relabel marked adds ps ↔
      (p ∈ ps.map (·.premise) ∧ (p ≠ bwdPremise ∨ Source.lifts marked ps = false)) ∨
      (p ∈ adds ∧ Source.lifts marked ps = true) := by
  unfold relabel
  cases h : Source.lifts marked ps
  · simp
  · simp only [ite_true, List.mem_eraseDups, List.mem_append, List.mem_filter, bne_iff_ne, ne_eq]
    constructor
    · rintro (⟨hm, hp⟩ | hp)
      · exact Or.inl ⟨hm, Or.inl hp⟩
      · exact Or.inr ⟨hp, trivial⟩
    · rintro (⟨hm, hp | hp⟩ | ⟨hp, -⟩)
      · exact Or.inl ⟨hm, hp⟩
      · cases hp
      · exact Or.inr hp

/-- `closure`'s fuel suffices: each step `reach` adds is unseen and is `k` or an index into the order. -/
theorem reach_isSome (c : Cert) (ds : List (List Row)) (k : Nat) :
    (reach c ds (c.lp.order.length + 1) [k] []).isSome := by
  let S : Finset Nat := insert k (Finset.range c.lp.order.length)
  have hreads : ∀ j, ∀ x ∈ reads c ds j, x ∈ S := by
    intro j x hx
    simp only [reads] at hx
    split at hx
    · obtain ⟨y, -, hy⟩ := List.mem_filterMap.mp hx
      exact Finset.mem_insert_of_mem (Finset.mem_range.mpr (List.idxOf?_eq_some_iff.mp hy).1)
    · simp at hx
  suffices h : ∀ fuel todo seen, seen.Nodup → (∀ x ∈ todo, x ∈ S) → (∀ x ∈ seen, x ∈ S) →
      S.card ≤ fuel + seen.length → (reach c ds fuel todo seen).isSome from
    h _ [k] [] List.nodup_nil (by simp [S]) (by simp)
      (by simpa using (Finset.card_insert_le k (Finset.range c.lp.order.length)))
  intro fuel
  induction fuel with
  | zero =>
    intro todo seen hnd ht hs hc
    rw [reach.eq_def]
    rcases hd : todo.dropWhile seen.contains with _ | ⟨j, rest⟩
    · rfl
    · exfalso
      have hj : j ∈ todo := List.dropWhile_subset _ (hd ▸ List.mem_cons_self)
      have hn : seen.contains j = false := by simpa [hd] using List.head?_dropWhile_not seen.contains todo
      have hcard := Finset.card_le_card (s := (j :: seen).toFinset) (t := S) fun x hx => by
        rcases List.mem_cons.mp (List.mem_toFinset.mp hx) with rfl | hx
        exacts [ht _ hj, hs _ hx]
      rw [List.toFinset_card_of_nodup (List.nodup_cons.mpr ⟨by simpa using hn, hnd⟩)] at hcard
      simp at hcard
      omega
  | succ fuel ih =>
    intro todo seen hnd ht hs hc
    rw [reach.eq_def]
    rcases hd : todo.dropWhile seen.contains with _ | ⟨j, rest⟩
    · rfl
    · have hsub : j :: rest ⊆ todo := hd ▸ List.dropWhile_subset _
      have hn : seen.contains j = false := by simpa [hd] using List.head?_dropWhile_not seen.contains todo
      refine ih _ _ (List.nodup_cons.mpr ⟨by simpa using hn, hnd⟩) (fun x hx => ?_) (fun x hx => ?_) (by simp; omega)
      · rcases List.mem_append.mp hx with hx | hx
        exacts [hreads j x hx, ht _ (hsub (List.mem_cons_of_mem _ hx))]
      · rcases List.mem_cons.mp hx with rfl | hx
        exacts [ht _ (hsub List.mem_cons_self), hs _ hx]

private theorem dropWhile_nil {p : Nat → Bool} : ∀ (l : List Nat), l.dropWhile p = [] → ∀ x ∈ l, p x = true
  | [], _, x, hx => by simp at hx
  | a :: l, h, x, hx => by
    by_cases ha : p a = true
    · rw [List.dropWhile_cons_of_pos ha] at h
      rcases List.mem_cons.mp hx with rfl | hx
      exacts [ha, dropWhile_nil l h x hx]
    · rw [List.dropWhile_cons_of_neg ha] at h
      cases h

private theorem takeWhile_mem {p : Nat → Bool} : ∀ (l : List Nat), ∀ x ∈ l.takeWhile p, p x = true
  | [], x, hx => by simp at hx
  | a :: l, x, hx => by
    by_cases ha : p a = true
    · rw [List.takeWhile_cons_of_pos ha] at hx
      rcases List.mem_cons.mp hx with rfl | hx
      exacts [ha, takeWhile_mem l x hx]
    · rw [List.takeWhile_cons_of_neg ha] at hx
      simp at hx

private theorem findSome?_congr {α β : Type} {f g : α → Option β} :
    ∀ {l : List α}, (∀ x ∈ l, f x = g x) → l.findSome? f = l.findSome? g
  | [], _ => rfl
  | a :: l, h => by
    rw [List.findSome?_cons, List.findSome?_cons, h a List.mem_cons_self,
      findSome?_congr fun x hx => h x (List.mem_cons_of_mem _ hx)]

/-- `reach` keeps what it has seen and adds what it was asked for. -/
theorem reach_mem (c : Cert) (ds : List (List Row)) : ∀ (fuel : Nat) (todo seen r : List Nat),
    reach c ds fuel todo seen = some r → ∀ x, x ∈ seen ∨ x ∈ todo → x ∈ r := by
  intro fuel
  induction fuel with
  | zero =>
    intro todo seen r h x hx
    rw [reach.eq_def] at h
    rcases hd : todo.dropWhile seen.contains with _ | ⟨j, rest⟩
    · simp only [hd, Option.some.injEq] at h
      subst h
      rcases hx with hx | hx
      · exact hx
      · simpa using dropWhile_nil _ hd x hx
    · simp [hd] at h
  | succ fuel ih =>
    intro todo seen r h x hx
    rw [reach.eq_def] at h
    rcases hd : todo.dropWhile seen.contains with _ | ⟨j, rest⟩
    · simp only [hd, Option.some.injEq] at h
      subst h
      rcases hx with hx | hx
      · exact hx
      · simpa using dropWhile_nil _ hd x hx
    · simp only [hd] at h
      rcases hx with hx | hx
      · exact ih _ _ _ h x (Or.inl (List.mem_cons_of_mem _ hx))
      · rw [← List.takeWhile_append_dropWhile (p := seen.contains) (l := todo), hd] at hx
        rcases List.mem_append.mp hx with hx | hx
        · exact ih _ _ _ h x (Or.inl (List.mem_cons_of_mem _ (by simpa using takeWhile_mem _ x hx)))
        · rcases List.mem_cons.mp hx with rfl | hx
          · exact ih _ _ _ h _ (Or.inl List.mem_cons_self)
          · exact ih _ _ _ h x (Or.inr (List.mem_append_right _ hx))

/-- A step's closure holds it. -/
theorem mem_closure (c : Cert) (ds : List (List Row)) (k : Nat) : k ∈ closure c ds k := by
  obtain ⟨r, hr⟩ := Option.isSome_iff_exists.mp (reach_isSome c ds k)
  simp only [closure, hr, Option.getD_some, List.mem_mergeSort]
  exact reach_mem c ds _ _ _ _ hr k (Or.inr List.mem_cons_self)

/-- A step's closure is ascending. -/
theorem closure_sorted (c : Cert) (ds : List (List Row)) (k : Nat) : (closure c ds k).Pairwise (· ≤ ·) := by
  have h := List.pairwise_mergeSort (le := fun a b : Nat => decide (a ≤ b))
    (fun a b c hab hbc => by simpa using Nat.le_trans (by simpa using hab) (by simpa using hbc))
    (fun a b => by simpa using Nat.le_total a b)
    ((reach c ds (c.lp.order.length + 1) [k] []).getD [])
  exact h.imp (by simp)

/-- In an ascending list's image, what comes before the image of `j` is the image of smaller entries. -/
theorem take_idxOf_filterMap {g : Nat → Option Nat} {j t : Nat} (hg : g j = some t) :
    ∀ {l : List Nat}, l.Pairwise (· ≤ ·) → j ∈ l →
      ∀ v ∈ (l.filterMap g).take ((l.filterMap g).idxOf t), ∃ i ∈ l, i < j ∧ g i = some v := by
  intro l
  induction l with
  | nil => intro _ hj; simp at hj
  | cons a l ih =>
    intro hl hj v hv
    obtain ⟨ha, hl⟩ := List.pairwise_cons.mp hl
    cases hga : g a with
    | none =>
      have hj' : j ∈ l := by
        rcases List.mem_cons.mp hj with rfl | hj
        · rw [hga] at hg; cases hg
        · exact hj
      rw [List.filterMap_cons_none hga] at hv
      obtain ⟨i, hi, hlt, hgi⟩ := ih hl hj' v hv
      exact ⟨i, List.mem_cons_of_mem _ hi, hlt, hgi⟩
    | some u =>
      rw [List.filterMap_cons_some hga] at hv
      by_cases hut : u = t
      · subst hut; simp at hv
      · have hj' : j ∈ l := by
          rcases List.mem_cons.mp hj with rfl | hj
          · rw [hga] at hg; exact absurd (Option.some.inj hg) hut
          · exact hj
        rw [List.idxOf_cons_ne _ hut, List.take_succ_cons] at hv
        rcases List.mem_cons.mp hv with rfl | hv
        · refine ⟨a, List.mem_cons_self, lt_of_le_of_ne (ha j hj') ?_, hga⟩
          rintro rfl
          rw [hga] at hg; exact hut (Option.some.inj hg)
        · obtain ⟨i, hi, hlt, hgi⟩ := ih hl hj' v hv
          exact ⟨i, List.mem_cons_of_mem _ hi, hlt, hgi⟩

/-- In a step's LP, the targets ahead of its own are earlier lex steps'. -/
theorem sub_order_before (c : Cert) (ds : List (List Row)) (rows : List Row) {j : Nat} {s : Step}
    (hs : c.lp.steps[j]? = some s) :
    ∀ v ∈ (sub c ds rows j).order.take ((sub c ds rows j).order.idxOf s.target),
      ∃ i < j, ∃ t, c.lp.steps[i]? = some t ∧ t.target = v := by
  have hord : (sub c ds rows j).order = (closure c ds j).filterMap fun i => (c.lp.steps[i]?).map (·.target) := by
    simp [sub, Certificate.order, closureSteps, List.map_filterMap, Option.map_map, Function.comp_def]
  rw [hord]
  intro v hv
  obtain ⟨i, -, hi, hgi⟩ := take_idxOf_filterMap (g := fun i => (c.lp.steps[i]?).map (·.target)) (by simp [hs])
    (closure_sorted c ds j) (mem_closure c ds j) v hv
  obtain ⟨t, ht, rfl⟩ := Option.map_eq_some_iff.mp hgi
  exact ⟨i, hi, t, ht, rfl⟩

/-- Each row of a masked LP is `0 ≤ 0` or the row at its index, whose rejection is `none`. -/
theorem masked_row (rows : List Row) (errs : List (Option Rejection)) (i : Nat) (r : Row)
    (h : (masked rows errs)[i]? = some r) : r = ⟨[], 0⟩ ∨ (rows[i]? = some r ∧ errs[i]? = some none) := by
  simp only [masked, List.getElem?_map, List.getElem?_zip_eq_some, Option.map_eq_some_iff] at h
  obtain ⟨⟨r', e⟩, ⟨hr, he⟩, rfl⟩ := h
  cases e with
  | none => exact Or.inr ⟨hr, he⟩
  | some _ => exact Or.inl rfl

/-- A point satisfying every row satisfies the masked rows. -/
theorem feasible_masked (rows : List Row) (errs : List (Option Rejection)) (x : Nat → ℝ) (hx : Feasible rows x) :
    Feasible (masked rows errs) x := by
  intro r hr
  obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp hr
  rcases masked_row rows errs i r hi with rfl | ⟨hr', _⟩
  · simp [evalR]
  · exact hx r (List.mem_of_getElem? hr')

/-- No row `violated` finds: `x*` satisfies every row. -/
theorem violated_none (lp : Certificate) (h : violated lp = none) :
    Feasible lp.rows (fun i => ((lp.at i : ℚ) : ℝ)) := by
  intro r hr
  have hle : Solver.eval r.form lp.at ≤ r.bound := by simpa using List.findIdx?_eq_none_iff.mp h r hr
  rw [evalR_cast]
  exact_mod_cast hle

/-- `x*` satisfies every row, and each target is at most its value at `x*` over the real points that meet the rows
    and some alternative of every disjunction of `ds` and agree with `x*` on the pins and the earlier targets. -/
def LexMaxU (ds : List (List Row)) (rows : List Row) (pins order : List Nat) (xstar : Nat → ℝ) : Prop :=
  Feasible rows xstar ∧ ∀ (k : Nat) (hk : k < order.length) (x : Nat → ℝ), Feasible rows x → DisjOk ds x →
    (∀ j ∈ pins ++ order.take k, x j = xstar j) → x order[k] ≤ xstar order[k]

/-- Every step of a checked `stepsOkP` bounds its target. -/
lemma stepsOkP_sound (ds : List (List Row)) (rows : List Row) (q : ℕ → ℚ) :
    ∀ (fixed : List ℕ) (steps : List (Step × Option Proof)), stepsOkP ds rows q fixed steps = true →
      ∀ (k : ℕ) (hk : k < steps.length) (x : ℕ → ℝ), Feasible rows x → DisjOk ds x →
        (∀ j ∈ fixed ++ (steps.map (·.1.target)).take k, x j = q j) →
          x steps[k].1.target ≤ q steps[k].1.target := by
  intro fixed steps
  induction steps generalizing fixed with
  | nil => intro _ k hk; simp at hk
  | cons st rest ih =>
    intro h k hk x hx hd hfix
    obtain ⟨s, p⟩ := st
    simp only [stepsOkP, Bool.and_eq_true] at h
    cases k with
    | zero =>
      have hf : ∀ j ∈ fixed, x j = q j := fun j hj => hfix j (by simp [hj])
      cases p with
      | none => exact stepOk_sound rows fixed q s h.1 x hx hf
      | some proof =>
        have := proofOk_sound ds q fixed [(s.target, 1)] (ds.length + 2) rows proof h.1 x hx hd hf
        simpa [evalR, Solver.eval] using this
    | succ k =>
      have hk' : k < rest.length := by simpa using hk
      refine ih (fixed ++ [s.target]) h.2 k hk' x hx hd (fun j hj => hfix j ?_)
      simp only [List.mem_append, List.mem_singleton] at hj
      simp only [List.map_cons, List.take_succ_cons, List.mem_append, List.mem_cons]
      tauto

/-- A checked LP whose steps carry proofs is lexicographically maximal over its rows and the disjunctions. -/
theorem checkP_sound (ds : List (List Row)) (lp : Certificate) (steps : List (Step × Option Proof))
    (h : checkP ds lp steps = true) (hsteps : steps.map (·.1) = lp.steps) :
    LexMaxU ds lp.rows lp.pins lp.order (fun i => ((lp.at i : ℚ) : ℝ)) := by
  simp only [checkP, Bool.and_eq_true] at h
  have hrows := (lp_certificate_identity_holds { lp with steps := [] } h.1).1
  refine ⟨hrows, fun k hk x hx hd hfix => ?_⟩
  have hk' : k < steps.length := by
    have : k < lp.steps.length := by simpa [Certificate.order] using hk
    simpa [← hsteps] using this
  have := stepsOkP_sound ds lp.rows lp.at lp.pins steps h.2 k hk' x hx hd (by
    simpa [Certificate.order, ← hsteps, Function.comp_def] using hfix)
  simpa [Certificate.order, ← hsteps] using this

/-- A step's prefix-closed verdict reads the own verdicts up to it only. -/
theorem prefixVerdict_congr {objective : Option (List Nat)} {order : List Nat} {why : Nat → Option Rejection}
    {own own' : List (Option Rejection)} {k : Nat} (h : ∀ j ≤ k, own.getD j none = own'.getD j none) :
    prefixVerdict objective order why own k = prefixVerdict objective order why own' k := by
  unfold prefixVerdict
  congr 1
  funext _
  refine findSome?_congr fun j hj => ?_
  have hle : j ≤ k := by
    rcases List.mem_cons.mp hj with rfl | h'
    · exact le_rfl
    · exact (List.mem_range.mp h').le
  rw [h j hle]

/-- A certified coefficient's steps follow the graph's lex order and each step up to it certifies. -/
theorem verdict_none {c : Cert} {ds : List (List Row)} {errs : List (Option Rejection)} {recipe : Option Rejection}
    {why : Nat → Option Rejection} {k : Nat} (h : verdict c ds errs recipe why k = none) :
    orderFault (c.objective (heldPins c why)) c.lp.order why k = none ∧ ∀ j ≤ k, stepVerdict c ds errs recipe why j = none := by
  unfold verdict prefixVerdict at h
  cases ho : orderFault (c.objective (heldPins c why)) c.lp.order why k with
  | some e => simp [ho] at h
  | none =>
    simp only [ho, Option.orElse_none] at h
    refine ⟨rfl, fun j hj => ?_⟩
    have hmem : j ∈ k :: List.range k := by
      rcases Nat.lt_or_eq_of_le hj with h' | h'
      · exact List.mem_cons_of_mem _ (List.mem_range.mpr h')
      · simp [h']
    have := List.findSome?_eq_none_iff.mp h j hmem
    simpa [List.getD_eq_getElem?_getD, List.getElem?_range (show j < k + 1 by omega)] using this

/-- A step that certifies on its own has every pin its closure reads justified. -/
theorem stepVerdict_pins {c : Cert} {ds : List (List Row)} {errs : List (Option Rejection)} {recipe : Option Rejection}
    {why : Nat → Option Rejection} {k : Nat} (h : stepVerdict c ds errs recipe why k = none) :
    ∀ p ∈ pinReads c ds k, why p = none := by
  unfold stepVerdict at h
  split at h
  · simp at h
  · intro p hp
    cases hf : (sub c ds (masked c.lp.rows errs) k).pins.findSome? why with
    | some r => simp [hf] at h
    | none => exact List.findSome?_eq_none_iff.mp hf p hp

/-- **The verdict is prefix-closed**: a certified coefficient has every earlier lex step certified, at the certificate's
    one `x*`, over the same rows and under the same recipe and pin justifications. -/
theorem verdict_prefix {c : Cert} {ds : List (List Row)} {errs : List (Option Rejection)} {recipe : Option Rejection}
    {why : Nat → Option Rejection} {j k : Nat} (h : verdict c ds errs recipe why k = none) (hj : j ≤ k) :
    verdict c ds errs recipe why j = none := by
  obtain ⟨ho, hs⟩ := verdict_none h
  have hoj : orderFault (c.objective (heldPins c why)) c.lp.order why j = none := by
    unfold orderFault at ho ⊢
    split at ho
    · rename_i heq
      cases hobj : c.objective (heldPins c why) with
      | none => simp [hobj] at heq
      | some o =>
        simp only [hobj, Option.map_some, beq_iff_eq, Option.some.injEq] at heq
        have : o.take (j + 1) = c.lp.order.take (j + 1) := by
          have := congrArg (List.take (j + 1)) heq
          rwa [List.take_take, List.take_take, Nat.min_eq_left (by omega)] at this
        simp [this]
    · simp at ho
  unfold verdict prefixVerdict
  simp only [hoj, Option.orElse_none]
  refine List.findSome?_eq_none_iff.mpr fun i hi => ?_
  have hi' : i < j + 1 := by
    rcases List.mem_cons.mp hi with rfl | h'
    · omega
    · have := List.mem_range.mp h'
      omega
  simp [List.getD_eq_getElem?_getD, List.getElem?_range hi', hs i (by omega)]

/-- The listed and masked LPs are lexicographically maximal with the pins read in the closure fixed.
    The recipe checked and none of these pins was refused. -/
theorem verdict_none_lexMax (c : Cert) (ds : List (List Row)) (errs : List (Option Rejection))
    (recipe : Option Rejection) (k : Nat)
    {why : Nat → Option Rejection} (h : verdict c ds errs recipe why k = none) :
    let lp := sub c ds (masked c.lp.rows errs) k
    LexMaxU ds c.lp.rows lp.pins lp.order (fun i => ((c.lp.at i : ℚ) : ℝ)) ∧
      LexMaxU ds lp.rows lp.pins lp.order (fun i => ((c.lp.at i : ℚ) : ℝ)) ∧ recipe = none ∧
      (∀ p ∈ pinReads c ds k, why p = none) ∧ ∃ t, c.lp.steps[k]? = some t ∧ t.target ∈ lp.order := by
  intro lp
  replace h := (verdict_none h).2 k le_rfl
  unfold stepVerdict at h
  split at h
  · simp at h
  · rename_i hv
    dsimp only at h
    split at h
    · simp at h
    · rename_i hp
      split at h
      · rename_i hcheck
        rw [Bool.and_eq_true] at hcheck
        obtain ⟨hlp, ht⟩ := hcheck
        have hmask := checkP_sound ds lp (closureSteps c ds k) hlp rfl
        refine ⟨⟨violated_none c.lp hv, fun j hj y hy hd hfix => ?_⟩, hmask, h, List.findSome?_eq_none_iff.mp hp, ?_⟩
        · exact hmask.2 j hj y (feasible_masked c.lp.rows errs y hy) hd hfix
        · simpa only [Option.any_eq_true, List.contains_iff_mem] using ht
      · simp at h

/-- **A certified bound** (`ubVerdict` none): over the real points that meet the justified rows (`masked`) and some
    alternative of every disjunction of `ds` and agree with `x*` on the pins the bound holds fixed (each justified, `why`), the form is at
    most its value at `x*`. The recipe was checked. -/
theorem ubVerdict_none_bound (c : Cert) (ds : List (List Row)) (errs : List (Option Rejection))
    (recipe : Option Rejection) {why : Nat → Option Rejection} {j : Nat} (h : ubVerdict c ds errs recipe why j = none) :
    recipe = none ∧ Feasible c.lp.rows (fun i => ((c.lp.at i : ℚ) : ℝ)) ∧ (∀ p ∈ c.ubPins ds j, why p = none) ∧
      ∃ form, (c.ubs[j]?).map (·.1) = some form ∧
      ∀ x : ℕ → ℝ, Feasible (masked c.lp.rows errs) x → DisjOk ds x →
        (∀ k ∈ c.ubPins ds j, x k = ((c.lp.at k : ℚ) : ℝ)) →
        evalR form x ≤ evalR form (fun i => ((c.lp.at i : ℚ) : ℝ)) := by
  unfold ubVerdict at h
  rcases hub : c.ubs[j]? with _ | ⟨form, proof⟩
  · simp [hub] at h
  rcases hv : violated c.lp with _ | i
  · simp only [hub, hv] at h
    split at h
    · simp at h
    · rename_i hp
      split at h
      · rename_i hcheck
        refine ⟨h, violated_none c.lp hv, List.findSome?_eq_none_iff.mp hp, form, by simp, fun x hx hd hfix => ?_⟩
        have := proofOk_sound ds c.lp.at (c.ubPins ds j) form (ds.length + 2) (masked c.lp.rows errs) proof hcheck x
          hx hd hfix
        rwa [← evalR_cast form c.lp.at] at this
      · simp at h
  · simp [hub, hv] at h

/-- More rows `x*` satisfies keep it lexicographically maximal. -/
theorem lexMaxU_append (ds : List (List Row)) (rows more : List Row) (pins order : List Nat) (x : Nat → ℝ)
    (h : LexMaxU ds rows pins order x)
    (hm : Feasible more x) : LexMaxU ds (rows ++ more) pins order x := by
  refine ⟨fun r hr => ?_, fun k hk y hy hd hfix =>
    h.2 k hk y (fun r hr => hy r (List.mem_append_left _ hr)) hd hfix⟩
  rcases List.mem_append.mp hr with hr | hr
  · exact h.1 r hr
  · exact hm r hr

/-- No source is lifted at an empty mask. -/
theorem lifts_nil (ps : List Source) : Source.lifts [] ps = false := by
  have h : ∀ s : Source, s.lifted [] = false := fun s => by
    unfold Source.lifted
    split <;> simp
  cases hl : Source.lifts [] ps
  · rfl
  · obtain ⟨⟨s, hs, hp⟩, ha⟩ := (lifts_iff _ _).1 hl
    simp [h] at ha
    exact absurd hp (ha s hs)

/-- With no lifted source a report keeps every read premise. -/
theorem relabel_empty (adds : List String) (ps : List Source) :
    relabel [] adds ps = (ps.map (·.premise)).eraseDups := by
  simp [relabel, lifts_nil]

/-- `bwdLift` marks no op: its route holds just the bound. -/
theorem bwdLift_mask_nil (c : Cert) (r : Except Netsor.Refusal Netsor.Prog) {j : Nat} {mask : List Bool}
    (h : (Netsor.bwdLift c r).route = some (j, mask)) : mask = [] := by
  unfold Netsor.bwdLift at h
  cases hr : r.toOption.bind (Netsor.bwdRoute c) <;> simp_all

end TensorEngine.Core.Cert
