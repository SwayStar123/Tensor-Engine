/- Soundness of a coefficient's verdict (`Core/Verdict.lean`): a coefficient it certifies is lexicographically maximal,
   in closure order holding the pins read, over the listed rows and over its masked LP, every row of
   which is `0 ≤ 0` or a listed row whose rejection is none (`Proofs/Core/Cert.lean` adds the recipe's rows). -/
import TensorEngine.Core.NetsorLimit
import TensorEngine.Core.Verdict
import TensorEngine.Proofs.Solver

namespace TensorEngine.Core.Cert

open TensorEngine.Solver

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

/-- A call keeps every claim premise except those the core shows (`discharged_iff`) and, at a forward call read by the
    master theorem, the two forward premises; at the latter it rests on `limitPremise` for each claim that rested on
    one of them. -/
theorem restsOn_iff (c : Cert) (op : Nat) (forward : Bool) (claims : List String) (claim premise : String) :
    (claim, premise) ∈ restsOn c op forward claims ↔
      ((claim, premise) ∈ claimRests c op claims ∧
        ¬(c.discharged op premise = true ∨
          (forward && c.limit.getD op false) = true ∧ premise ∈ independentPremises)) ∨
      ((forward && c.limit.getD op false) = true ∧ premise = limitPremise ∧ claim ∈ claims ∧
        ∃ q ∈ independentPremises, (claim, q) ∈ claimRests c op claims) := by
  simp only [restsOn, List.mem_append, List.mem_filter]
  generalize c.discharged op premise = d
  generalize (forward && c.limit.getD op false) = l
  cases d <;> cases l <;> simp [List.mem_map, List.mem_eraseDups, List.mem_filter, Prod.ext_iff]
  all_goals try refine or_congr_right ?_
  all_goals constructor
  all_goals first
    | (rintro ⟨⟨h1, b, h2, h3⟩, h4⟩; exact ⟨h4.symm, h1, b, h3, h2⟩)
    | (rintro ⟨h4, h1, q, h2, h3⟩; exact ⟨⟨h1, q, h3, h2⟩, h4.symm⟩)

/-- The answered certificate's limit mask is `limitOps`, at ops not shown independent. -/
theorem withLimit_limit {c : Cert} {op : Nat} (h : (Netsor.withLimit c).limit.getD op false = true) :
    (Netsor.limitOps c)[op]? = some true := by
  by_cases ho : op < c.ops.length
  · simp only [Netsor.withLimit, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range ho,
      Option.map_some, Option.getD_some, Bool.and_eq_true] at h
    obtain ⟨h1, -⟩ := h
    cases hl : (Netsor.limitOps c)[op]? with
    | none => simp [hl] at h1
    | some b => simpa [hl] using h1
  · have : (Netsor.withLimit c).limit[op]? = none := by
      apply List.getElem?_eq_none
      simp only [Netsor.withLimit, List.length_map, List.length_range]
      omega
    simp [List.getD_eq_getElem?_getD, this] at h

/-- A `limitPremise` the answered certificate's `restsOn` adds, not read from the claim table, is at a forward call of
    an op the master theorem reads. -/
theorem restsOn_limit {c : Cert} {op : Nat} {forward : Bool} {claims : List String} {claim : String}
    (h : (claim, limitPremise) ∈ restsOn (Netsor.withLimit c) op forward claims)
    (hn : (claim, limitPremise) ∉ claimRests (Netsor.withLimit c) op claims) :
    forward = true ∧ (Netsor.limitOps c)[op]? = some true := by
  rcases (restsOn_iff _ _ _ _ _ _).1 h with ⟨h1, -⟩ | ⟨hl, -⟩
  · exact absurd h1 hn
  · cases forward
    · simp at hl
    · exact ⟨rfl, withLimit_limit (by simpa using hl)⟩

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
