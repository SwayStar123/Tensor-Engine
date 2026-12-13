/- Soundness of a coefficient's verdict (`Core/Verdict.lean`): a coefficient it certifies is lexicographically maximal,
   in closure order holding the pins read, over the listed rows and the disjunctions its proofs split on, and over its
   masked LP, every row of which is `0 ≤ 0` or a listed row whose rejection is none (`Proofs/Core/Cert.lean` adds the
   recipe's rows and shows the disjunctions hold). -/
import TensorEngine.Core.Verdict
import TensorEngine.Proofs.Solver

namespace TensorEngine.Core.Cert

open TensorEngine.Solver

/-- A call keeps every claim premise except the two forward premises at a use shown independent, the product law
    at a contraction whose product law the core decides and the position premise at an average the core decides
    whose counts are all width-free. -/
theorem restsOn_iff (c : Cert) (op : Nat) (claims : List String) (claim premise : String) :
    (claim, premise) ∈ restsOn c op claims ↔ (claim, premise) ∈ claimRests c op claims ∧
      ¬(c.indep.getD op false = true ∧ (premise = "random forward independence" ∨ premise = "vanishing Z-dot") ∨
        c.product.getD op false = true ∧ premise = "contraction forward product law" ∨
        ((c.coreAverage op).isSome = true ∧ c.freeCounts.getD op false = true ∧
          premise = "position-reduction initialization independence and trained-change coherence")) := by
  simp only [restsOn, Cert.discharged, productPremise, positionPremise, List.mem_filter, Bool.not_eq_true', ← Bool.not_eq_true,
    Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, List.contains_iff_mem, independentPremises, List.mem_cons,
    List.not_mem_nil, or_false, or_assoc, and_assoc]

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
        simpa [evalR, eval] using this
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
        have hmask := checkP_sound ds lp (closureSteps c ds k) hlp rfl
        refine ⟨⟨violated_none c.lp hv, fun j hj y hy hd hfix => ?_⟩, hmask, h, List.findSome?_eq_none_iff.mp hp, ?_⟩
        · exact hmask.2 j hj y (feasible_masked c.lp.rows errs y hy) hd hfix
        · simpa only [Option.any_eq_true, List.contains_iff_mem] using ht
      · split at h <;> simp at h

/-- More rows `x*` satisfies keep it lexicographically maximal. -/
theorem lexMaxU_append (ds : List (List Row)) (rows more : List Row) (pins order : List Nat) (x : Nat → ℝ)
    (h : LexMaxU ds rows pins order x)
    (hm : Feasible more x) : LexMaxU ds (rows ++ more) pins order x := by
  refine ⟨fun r hr => ?_, fun k hk y hy hd hfix =>
    h.2 k hk y (fun r hr => hy r (List.mem_append_left _ hr)) hd hfix⟩
  rcases List.mem_append.mp hr with hr | hr
  · exact h.1 r hr
  · exact hm r hr

end TensorEngine.Core.Cert
