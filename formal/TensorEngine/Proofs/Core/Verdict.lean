/- Soundness of a coefficient's verdict (`Core/Verdict.lean`): a coefficient it certifies is lexicographically maximal,
   in closure order holding the pins read, over the listed rows and over its masked LP, every row of
   which is `0 ≤ 0` or a listed row whose rejection is none (`Proofs/Core/Cert.lean` adds the recipe's rows). -/
import TensorEngine.Core.Chain
import TensorEngine.Proofs.Solver

namespace TensorEngine.Core.Cert

open TensorEngine.Solver TensorEngine.Rules

/-- The core shows a premise at an op only as the two forward premises at a use shown independent, the product law at
    a contraction whose product law it decides, or the position premise at an average it decides whose counts are all
    width-free. -/
theorem discharged_iff (c : Cert) (op : Nat) (premise : String) :
    c.discharged op premise = true ↔
      c.indep.getD op false = true ∧ (premise = "random forward independence" ∨ premise = "vanishing Z-dot") ∨
        c.product.getD op false = true ∧ premise = "contraction forward product law" ∨
        ((c.coreAverage op).isSome = true ∧ c.freeCounts.getD op false = true ∧
          premise = "position-reduction initialization independence and trained-change coherence") := by
  simp only [Cert.discharged, productPremise, positionPremise, Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq,
    List.contains_iff_mem, independentPremises, List.mem_cons, List.not_mem_nil, or_false, or_assoc, and_assoc]

/-- A call keeps every claim premise except those the core shows (`discharged_iff`) and, at a pass's master-theorem op,
    those the pass replaces (`Pass.replaces`); at the latter it rests on what the pass adds (`Pass.adds`) for each claim
    that rested on a replaced premise. -/
theorem restsOn_iff (c : Cert) (op : Nat) (pass : Pass) (claims : List String) (claim premise : String) :
    (claim, premise) ∈ restsOn c op pass claims ↔
      ((claim, premise) ∈ claimRests c op claims ∧
        ¬(c.discharged op premise = true ∨ (c.limit pass).mask.getD op false = true ∧ pass.replaces claim premise = true)) ∨
      ((c.limit pass).mask.getD op false = true ∧ claim ∈ claims ∧
        (∃ q, (claim, q) ∈ claimRests c op claims ∧ pass.replaces claim q = true) ∧
        ∃ g, c.ops[op]? = some g ∧ premise ∈ pass.adds g) := by
  simp only [restsOn, List.mem_append, List.mem_filter]
  generalize c.discharged op premise = d
  generalize (c.limit pass).mask.getD op false = l
  cases d <;> cases l <;> simp [List.mem_flatMap, List.mem_map, List.mem_eraseDups, List.mem_filter, Prod.ext_iff]
  all_goals (cases hg : c.ops[op]? <;> simp [and_assoc])

/-- A pass's limit mask is `limitOps`, and empty for a change call. -/
theorem withLimit_limit {c : Cert} {op : Nat} {pass : Pass}
    (h : ((Netsor.withLimit c).limit pass).mask.getD op false = true) : (Netsor.limitOps c pass)[op]? = some true := by
  simp only [Netsor.withLimit, Netsor.limitOf, Netsor.limitOps] at h ⊢
  cases hc : Netsor.compile c with
  | error e => simp [hc] at h
  | ok p =>
    simp only [hc] at h ⊢
    by_cases hu : (p.unshared && p.kinkFree) = true
    · simp only [hu, ite_true, List.getD_eq_getElem?_getD] at h
      by_cases ho : op < c.ops.length
      · simp only [List.getElem?_map, List.getElem?_range ho, Option.map_some, Option.getD_some, Bool.and_eq_true] at h
        cases hl : (p.limitOps c pass)[op]? with
        | none => simp [hl] at h
        | some b => simpa [hl] using h.1
      · simp [List.getElem?_eq_none (by simpa using ho : (List.range c.ops.length).length ≤ op)] at h
    · simp [hu] at h

/-- A premise the answered certificate's (`ready`) `restsOn` adds, not read from the claim table, is one a pass adds at
    an op the master theorem reads in that pass, for a claim that rested on a premise the pass replaces. -/
theorem restsOn_route {c : Cert} {op : Nat} {pass : Pass} {claims : List String} {claim premise : String}
    (h : (claim, premise) ∈ restsOn (ready c) op pass claims)
    (hn : (claim, premise) ∉ claimRests (ready c) op claims) :
    (Netsor.limitOps c pass)[op]? = some true ∧ claim ∈ claims ∧
      (∃ q, (claim, q) ∈ claimRests c op claims ∧ pass.replaces claim q = true) ∧
      ∃ g, c.ops[op]? = some g ∧ premise ∈ pass.adds g := by
  rcases (restsOn_iff _ _ _ _ _ _).1 h with ⟨h1, -⟩ | ⟨hl, hcl, hq, g, hg, hp⟩
  · exact absurd h1 hn
  · exact ⟨withLimit_limit hl, hcl, hq, g, hg, hp⟩

/-- A `lossPremise` the answered certificate's `restsOn` adds is at a backward call of a backward master-theorem op the
    engine says reads a seed not attained by its law, where `bwdPremise` was read. -/
theorem restsOn_loss {c : Cert} {op : Nat} {pass : Pass} {claims : List String} {claim : String}
    (h : (claim, lossPremise) ∈ restsOn (ready c) op pass claims)
    (hn : (claim, lossPremise) ∉ claimRests (ready c) op claims) :
    pass = .backward ∧ claim = bwdClaim ∧ (Netsor.limitOps c .backward)[op]? = some true ∧
      (bwdClaim, bwdPremise) ∈ claimRests c op claims ∧ ∃ g, c.ops[op]? = some g ∧
        Protocol.str g.fields "seedread" "0" = "1" := by
  obtain ⟨hl, hcl, ⟨q, hq, hr⟩, g, hg, hp⟩ := restsOn_route h hn
  cases pass <;> simp [Pass.adds, limitPremise, lossPremise] at hp hr
  · simp only [Pass.replaces, Bool.and_eq_true, beq_iff_eq] at hr
    refine ⟨rfl, hr.1 ▸ rfl, hl, ?_, g, hg, ?_⟩
    · exact hr.1 ▸ hr.2 ▸ hq
    · simpa using hp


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

/-- The listed and masked LPs are lexicographically maximal with the pins read in the closure fixed.
    The recipe checked and none of these pins was refused. -/
theorem verdict_none_lexMax (c : Cert) (errs : List (Option Rejection)) (recipe : Option Rejection) (k : Nat)
    {why : Nat → Option Rejection} (h : verdict c errs recipe why k = none) :
    let lp := sub c (masked c.lp.rows errs) k
    LexMax c.lp.rows lp.pins lp.order (fun i => ((c.lp.at i : ℚ) : ℝ)) ∧
      LexMax lp.rows lp.pins lp.order (fun i => ((c.lp.at i : ℚ) : ℝ)) ∧ recipe = none ∧
      (∀ p ∈ pinReads c k, why p = none) ∧ ∃ t, c.lp.steps[k]? = some t ∧ t.target ∈ lp.order := by
  intro lp
  unfold verdict at h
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
        have hmask := lp_certificate_identity_holds lp hlp
        refine ⟨⟨violated_none c.lp hv, fun j hj y hy hfix => ?_⟩, hmask, h, List.findSome?_eq_none_iff.mp hp, ?_⟩
        · exact hmask.2 j hj y (feasible_masked c.lp.rows errs y hy) hfix
        · simpa only [Option.any_eq_true, List.contains_iff_mem] using ht
      · split at h <;> simp at h

/-- More rows `x*` satisfies keep it lexicographically maximal. -/
theorem lexMax_append (rows more : List Row) (pins order : List Nat) (x : Nat → ℝ)
    (h : LexMax rows pins order x)
    (hm : Feasible more x) : LexMax (rows ++ more) pins order x := by
  refine ⟨fun r hr => ?_, fun k hk y hy hfix => h.2 k hk y (fun r hr => hy r (List.mem_append_left _ hr)) hfix⟩
  rcases List.mem_append.mp hr with hr | hr
  · exact h.1 r hr
  · exact hm r hr

end TensorEngine.Core.Cert
