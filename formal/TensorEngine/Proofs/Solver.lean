/- Proofs of the generated claim statements of area Solver (`TensorEngine/Generated/Solver.lean`, generated
   from `tensor_engine/claims/solver.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds`
   when the claim has an exponent reading) per claim; `TensorEngine/Axioms/Solver.lean` checks they use no
   `sorry`.

   `lp_certificate_identity_holds`: soundness of the exact LP certificate checker `Solver.check`
   (Proofs/Solver/Check.lean), by weak duality. Then, per certified derivation (data GENERATED into
   Proofs/Solver/<Name>.lean by `python -m tensor_engine.claims.solver_certificates --write`, checked there
   by kernel evaluation), `Solver.<Name>.lex_max`: each of its lexicographic solves is a lexicographic
   maximum over the reals; `Solver.<Name>.unique`: per solve, which objectives are at their maximum alone
   (order independent), which compete (a certified witness; some unbounded alone, a certified ray), and the
   reported quantities' bounds on the lexicographic optimal face (`uniqueness_certificate_identity_holds`). -/
import TensorEngine.Generated.Solver
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.Solver.MlpSgd
import TensorEngine.Proofs.Solver.MlpAdam
import TensorEngine.Proofs.Solver.MlpMuon
import TensorEngine.Proofs.Solver.MlpPositionsAdam
import TensorEngine.Proofs.Solver.DeepTransformerAdam
import TensorEngine.Proofs.Solver.TransformerAdam
import TensorEngine.Proofs.Solver.AttentionScaledAdam
import TensorEngine.Proofs.Solver.DeepTiedAdam
import TensorEngine.Proofs.Solver.NgptAdam
import TensorEngine.Proofs.Solver.DeepGqaAdam

open MeasureTheory ProbabilityTheory

namespace TensorEngine

namespace Solver

/-! ### Linear forms -/

lemma evalR_nil (x : ℕ → ℝ) : evalR [] x = 0 := rfl

lemma evalR_cons (e : ℕ × ℚ) (f : Form) (x : ℕ → ℝ) :
    evalR (e :: f) x = (e.2 : ℝ) * x e.1 + evalR f x := by
  simp [evalR]

lemma evalR_append (f g : Form) (x : ℕ → ℝ) : evalR (f ++ g) x = evalR f x + evalR g x := by
  simp [evalR]

lemma evalR_cast (f : Form) (q : ℕ → ℚ) : evalR f (fun i => (q i : ℝ)) = ((eval f q : ℚ) : ℝ) := by
  induction f with
  | nil => simp [evalR, eval]
  | cons e f ih =>
    rw [evalR_cons, ih]
    simp [eval]

lemma evalR_addTerm (e : ℕ × ℚ) (f : Form) (x : ℕ → ℝ) :
    evalR (addTerm e f) x = (e.2 : ℝ) * x e.1 + evalR f x := by
  induction f with
  | nil => simp [addTerm, evalR]
  | cons d f ih =>
    rw [addTerm]
    split_ifs with h
    · rw [evalR_cons, evalR_cons, h]
      push_cast
      ring
    · rw [evalR_cons, evalR_cons, ih]
      ring

lemma evalR_normalize (f : Form) (x : ℕ → ℝ) : evalR (normalize f) x = evalR f x := by
  induction f with
  | nil => rfl
  | cons e f ih =>
    rw [normalize, List.foldr_cons, evalR_addTerm, ← normalize, ih, evalR_cons]

lemma evalR_scale (y : ℚ) (f : Form) (x : ℕ → ℝ) :
    evalR (f.map fun e => (e.1, y * e.2)) x = (y : ℝ) * evalR f x := by
  induction f with
  | nil => simp [evalR]
  | cons e f ih =>
    rw [List.map_cons, evalR_cons, ih, evalR_cons]
    push_cast
    ring

/-- A form whose coefficients vanish off `fixed` takes the same value at points that agree on `fixed`. -/
lemma evalR_fixed (f : Form) (fixed : List ℕ) (x : ℕ → ℝ) (q : ℕ → ℚ)
    (hf : ∀ e ∈ f, e.1 ∈ fixed ∨ e.2 = 0) (hx : ∀ j ∈ fixed, x j = q j) :
    evalR f x = ((eval f q : ℚ) : ℝ) := by
  induction f with
  | nil => simp [evalR, eval]
  | cons e f ih =>
    rw [evalR_cons, ih (fun d hd => hf d (List.mem_cons_of_mem e hd))]
    simp only [eval, List.map_cons, List.sum_cons]
    push_cast
    rcases hf e List.mem_cons_self with h | h
    · rw [hx _ h]
    · simp [h]

/-! ### Weak duality -/

lemma row_valid (rows : List Row) (x : ℕ → ℝ) (hx : Feasible rows x) (r : ℕ) :
    evalR (row rows r).form x ≤ ((row rows r).bound : ℝ) := by
  unfold row
  rw [List.getD_eq_getElem?_getD]
  cases h : rows[r]? with
  | none => simp [evalR]
  | some a => exact hx a (List.mem_of_getElem? h)

lemma combine_le (rows : List Row) (x : ℕ → ℝ) (hx : Feasible rows x) (dual : List (ℕ × ℚ))
    (hy : ∀ d ∈ dual, 0 ≤ d.2) : evalR (combine rows dual) x ≤ ((dualBound rows dual : ℚ) : ℝ) := by
  induction dual with
  | nil => simp [combine, dualBound, evalR]
  | cons d dual ih =>
    have hd : (0 : ℝ) ≤ (d.2 : ℝ) := by exact_mod_cast hy d List.mem_cons_self
    have hrest := ih (fun d' hd' => hy d' (List.mem_cons_of_mem d hd'))
    have hrow := mul_le_mul_of_nonneg_left (row_valid rows x hx d.1) hd
    simp only [combine, List.flatMap_cons] at hrest ⊢
    rw [evalR_append, evalR_scale]
    simp only [dualBound, List.map_cons, List.sum_cons] at hrest ⊢
    push_cast at hrest ⊢
    linarith

lemma stepOk_sound (rows : List Row) (fixed : List ℕ) (q : ℕ → ℚ) (s : Step)
    (h : stepOk rows fixed q s = true) (x : ℕ → ℝ) (hx : Feasible rows x)
    (hfix : ∀ j ∈ fixed, x j = q j) : x s.target ≤ q s.target := by
  simp only [stepOk, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, Bool.or_eq_true,
    List.contains_iff_mem, beq_iff_eq] at h
  obtain ⟨⟨hy, hf⟩, hb⟩ := h
  set f := normalize (combine rows s.dual ++ [(s.target, -1)]) with hfdef
  have h1 : evalR f x = evalR (combine rows s.dual) x - x s.target := by
    rw [hfdef, evalR_normalize, evalR_append, evalR_cons, evalR_nil]
    push_cast
    ring
  have h2 := evalR_fixed f fixed x q hf hfix
  have h3 := combine_le rows x hx s.dual hy
  have h4 : ((dualBound rows s.dual - eval f q : ℚ) : ℝ) ≤ (q s.target : ℝ) := by exact_mod_cast hb
  push_cast at h4
  linarith

lemma stepsOk_sound (rows : List Row) (q : ℕ → ℚ) :
    ∀ (fixed : List ℕ) (steps : List Step), stepsOk rows q fixed steps = true →
      ∀ (k : ℕ) (hk : k < steps.length) (x : ℕ → ℝ), Feasible rows x →
        (∀ j ∈ fixed ++ (steps.map (·.target)).take k, x j = q j) →
          x steps[k].target ≤ q steps[k].target := by
  intro fixed steps
  induction steps generalizing fixed with
  | nil => intro _ k hk; simp at hk
  | cons s rest ih =>
    intro h k hk x hx hfix
    simp only [stepsOk, Bool.and_eq_true] at h
    cases k with
    | zero =>
      exact stepOk_sound rows fixed q s h.1 x hx (fun j hj => hfix j (by simp [hj]))
    | succ k =>
      have hk' : k < rest.length := by simpa using hk
      refine ih (fixed ++ [s.target]) h.2 k hk' x hx (fun j hj => hfix j ?_)
      simp only [List.mem_append, List.mem_singleton] at hj
      simp only [List.map_cons, List.take_succ_cons, List.mem_append, List.mem_cons]
      tauto

end Solver

theorem lp_certificate_identity_holds : lp_certificate_identity := by
  intro c hc
  simp only [Solver.check, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hc
  obtain ⟨hrows, hsteps⟩ := hc
  refine ⟨fun r hr => ?_, fun k hk x hx hfix => ?_⟩
  · rw [Solver.evalR_cast]
    exact_mod_cast hrows r hr
  · have hk' : k < c.steps.length := by simpa [Solver.Certificate.order] using hk
    have := Solver.stepsOk_sound c.rows c.at c.pins c.steps hsteps k hk' x hx hfix
    simpa [Solver.Certificate.order] using this

theorem envelope_certificate_identity_holds : envelope_certificate_identity := by
  intro cs e hcs he s hs
  simp only [Solver.envelopeOk, List.all_eq_true] at he
  have h := he s hs
  cases hc : cs[s.1]? with
  | none => rw [hc] at h; simp at h
  | some c =>
    rw [hc] at h
    simp only [Bool.and_eq_true, List.contains_iff_mem, beq_iff_eq] at h
    have hmem := List.mem_of_getElem? hc
    exact ⟨c, hmem, lp_certificate_identity_holds c (List.all_eq_true.mp hcs c hmem), h.1, h.2⟩

namespace Solver

/-! ### Uniqueness certificates (`uniqueness_certificate_identity_holds`)

Soundness of `Solver.uniqueOk`. The independent steps and the face bounds are weak duality
(`stepOk_sound`, `boundOk_sound`); witnesses and rays exhibit explicit real points; the order-free part
combines the independent bounds with the lexicographic structure. -/

lemma evalR_neg (f : Form) (x : ℕ → ℝ) : evalR (f.map fun e => (e.1, -e.2)) x = -evalR f x := by
  induction f with
  | nil => simp [evalR]
  | cons e f ih =>
    rw [List.map_cons, evalR_cons, ih, evalR_cons]
    push_cast
    ring

lemma evalR_lin (f : Form) (a b : ℕ → ℝ) (c : ℝ) :
    evalR f (fun i => a i + c * b i) = evalR f a + c * evalR f b := by
  induction f with
  | nil => simp [evalR]
  | cons e f ih =>
    rw [evalR_cons, evalR_cons, evalR_cons, ih]
    ring

/-- An upper bound on a linear form (`boundOk`): weak duality, as `stepOk_sound` for a general form. -/
lemma boundOk_sound (rows : List Row) (fixed : List ℕ) (q : ℕ → ℚ) (b : Bound)
    (h : boundOk rows fixed q b = true) (x : ℕ → ℝ) (hx : Feasible rows x)
    (hfix : ∀ j ∈ fixed, x j = q j) : evalR b.form x ≤ ((eval b.form q : ℚ) : ℝ) := by
  simp only [boundOk, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, Bool.or_eq_true,
    List.contains_iff_mem, beq_iff_eq] at h
  obtain ⟨⟨hy, hf⟩, hb⟩ := h
  set f := normalize (combine rows b.dual ++ b.form.map fun e => (e.1, -e.2)) with hfdef
  have h1 : evalR f x = evalR (combine rows b.dual) x - evalR b.form x := by
    rw [hfdef, evalR_normalize, evalR_append, evalR_neg]
    ring
  have h2 := evalR_fixed f fixed x q hf hfix
  have h3 := combine_le rows x hx b.dual hy
  have h4 : ((dualBound rows b.dual - eval f q : ℚ) : ℝ) ≤ ((eval b.form q : ℚ) : ℝ) := by
    exact_mod_cast hb
  push_cast at h4
  linarith

lemma holdsAt_sound (r : Row) (q : ℕ → ℚ) (h : holdsAt r q = true) :
    evalR r.form (fun i => ((q i : ℚ) : ℝ)) ≤ (r.bound : ℝ) := by
  simp only [holdsAt, decide_eq_true_eq] at h
  rw [evalR_cast]
  exact_mod_cast h

lemma disjOk_sound (ds : List (List Row)) (q : ℕ → ℚ) (h : disjOk ds q = true) :
    DisjOk ds (fun i => ((q i : ℚ) : ℝ)) := by
  intro d hd
  have := List.all_eq_true.mp h d hd
  obtain ⟨r, hr, hrq⟩ := List.any_eq_true.mp this
  exact ⟨r, hr, holdsAt_sound r q hrq⟩

/-- A case with inconsistent multipliers is empty. -/
lemma emptyOk_sound (rows : List Row) (fixed : List ℕ) (q : ℕ → ℚ) (dual : List (ℕ × ℚ))
    (h : emptyOk rows fixed q dual = true) (x : ℕ → ℝ) (hx : Feasible rows x) (hfix : ∀ j ∈ fixed, x j = q j) :
    False := by
  simp only [emptyOk, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, Bool.or_eq_true,
    List.contains_iff_mem, beq_iff_eq] at h
  obtain ⟨⟨hy, hf⟩, hb⟩ := h
  set f := normalize (combine rows dual) with hfdef
  have h1 : evalR f x = evalR (combine rows dual) x := by rw [hfdef, evalR_normalize]
  have h2 := evalR_fixed f fixed x q hf hfix
  have h3 := combine_le rows x hx dual hy
  have h4 : ((dualBound rows dual - eval f q : ℚ) : ℝ) < 0 := by exact_mod_cast hb
  push_cast at h4
  linarith

/-- A bound proof is sound: the form is at most its value at `q` over the real points of the rows and the
disjunctions that agree with `q` on `fixed`. -/
lemma proofOk_sound (ds : List (List Row)) (q : ℕ → ℚ) (fixed : List ℕ) (form : Form) :
    ∀ (fuel : ℕ) (rows : List Row) (proof : Proof), proofOk ds q fixed form fuel rows proof = true →
      ∀ x : ℕ → ℝ, Feasible rows x → DisjOk ds x → (∀ j ∈ fixed, x j = q j) →
        evalR form x ≤ ((eval form q : ℚ) : ℝ) := by
  intro fuel
  induction fuel with
  | zero => intro rows proof h; simp [proofOk] at h
  | succ fuel ih =>
    intro rows proof h x hx hd hfix
    cases proof with
    | leaf dual => exact boundOk_sound rows fixed q ⟨form, dual⟩ h x hx hfix
    | empty dual => exact (emptyOk_sound rows fixed q dual h x hx hfix).elim
    | split d children =>
      simp only [proofOk] at h
      cases hds : ds[d]? with
      | none => rw [hds] at h; simp at h
      | some alts =>
        rw [hds] at h
        simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.mem_range] at h
        obtain ⟨hlen, hall⟩ := h
        obtain ⟨r, hr, hrx⟩ := hd alts (List.mem_of_getElem? hds)
        obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hr
        have hic : i < children.length := hlen ▸ hi
        have hi' := hall i hi
        rw [List.getElem?_eq_getElem hi, List.getElem?_eq_getElem hic] at hi'
        refine ih (rows ++ [alts[i]]) children[i] hi' x ?_ hd hfix
        intro r' hr'
        rcases List.mem_append.mp hr' with h' | h'
        · exact hx r' h'
        · rw [List.mem_singleton.mp h']
          exact hrx

/-- With every objective bounded over `S` (given the fixed variables), every priority order over them has `x*` as its
lexicographic maximum over `S`, and every lexicographic maximum agreeing with `x*` on `fixed` equals `x*` on the
order. -/
lemma lexMaxS_order_free (u : Uniqueness) (fixed : List ℕ) (xs : ℕ → ℝ) (hfeas : FeasibleS u xs) (order : List ℕ)
    (hbd : ∀ t ∈ order, ∀ x : ℕ → ℝ, FeasibleS u x → (∀ j ∈ fixed, x j = xs j) → x t ≤ xs t) :
    LexMaxS u fixed order xs ∧
      ∀ y : ℕ → ℝ, LexMaxS u fixed order y → (∀ j ∈ fixed, y j = xs j) → ∀ t ∈ order, y t = xs t := by
  refine ⟨⟨hfeas, fun k hk x hx hag => hbd _ (List.getElem_mem hk) x hx fun j hj => ?_⟩, ?_⟩
  · exact hag j (List.mem_append_left _ hj)
  intro y hy hpin
  have key : ∀ (k : ℕ) (hk : k < order.length), y order[k] = xs order[k] := by
    intro k
    induction k using Nat.strong_induction_on with
    | _ k ih =>
      intro hk
      refine le_antisymm (hbd _ (List.getElem_mem hk) y hy.1 hpin) (hy.2 k hk xs hfeas ?_)
      intro j hj
      rcases List.mem_append.mp hj with hj | hj
      · exact (hpin j hj).symm
      · obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hj
        have hik : i < k := (by simpa using hi : i < k ∧ _).1
        have hio : i < order.length := lt_trans hik hk
        have := ih i hik hio
        simpa using this.symm
  intro t ht
  obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.mp ht
  exact key k hk

lemma row_getD (rows : List Row) (i : ℕ) (hi : i < rows.length) : row rows i = rows[i] := by
  unfold row
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi]
  rfl

/-- `uniqueOk` is sound. -/
lemma uniqueOk_sound (u : Uniqueness) (hu : uniqueOk u = true) : u.Sound := by
  simp only [uniqueOk, Bool.and_eq_true] at hu
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨hlp, hdisj⟩, hbnd⟩, hcls⟩, hpord⟩, hpcls⟩, hgauge⟩, htrade⟩, hface⟩ := hu
  have hlex := lp_certificate_identity_holds u.lp hlp
  have hxd : DisjOk u.disjunctions (fun i => ((u.lp.at i : ℚ) : ℝ)) := disjOk_sound _ _ hdisj
  have hxS : FeasibleS u (fun i => ((u.lp.at i : ℚ) : ℝ)) := ⟨hlex.1, hxd⟩
  have hbounds : ∀ b ∈ u.bounds, ∀ x : ℕ → ℝ, FeasibleS u x → (∀ j ∈ u.lp.pins ++ b.extra, x j = (u.lp.at j : ℝ)) →
      evalR b.form x ≤ evalR b.form (fun i => ((u.lp.at i : ℚ) : ℝ)) := by
    intro b hb x hx hfix
    have h := List.all_eq_true.mp hbnd b hb
    unfold bndOk at h
    have := proofOk_sound u.disjunctions u.lp.at (u.lp.pins ++ b.extra) b.form _ u.lp.rows b.proof h x hx.1 hx.2 hfix
    rwa [← evalR_cast b.form u.lp.at] at this
  refine ⟨hlex, hxd, hbounds, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro t ht
    have h := List.all_eq_true.mp hcls t ht
    obtain ⟨b, hb, hb2⟩ := List.any_eq_true.mp h
    simp only [Bool.and_eq_true, beq_iff_eq, Bool.or_eq_true] at hb2
    exact ⟨b, hb, hb2.1, hb2.2⟩
  · intro p hp
    exact List.contains_iff_mem.mp (List.all_eq_true.mp hpord p hp)
  · intro p hp
    have h := List.all_eq_true.mp hpcls p hp
    simp only [Bool.or_eq_true, List.any_eq_true, beq_iff_eq, Bool.and_eq_true] at h
    rcases h with (⟨g, hg, hgp⟩ | ⟨b, hb, hb2⟩) | ⟨w, hw, hwp⟩
    · exact Or.inl ⟨g, hg, hgp⟩
    · exact Or.inr (Or.inl ⟨b, hb, hb2.1, hb2.2⟩)
    · exact Or.inr (Or.inr ⟨w, hw, hwp⟩)
  · intro g hg
    have h := List.all_eq_true.mp hgauge g hg
    simp only [gaugeOk, Bool.and_eq_true, List.all_eq_true, List.mem_range, decide_eq_true_eq, beq_iff_eq,
      Bool.or_eq_true, List.contains_iff_mem, List.any_eq_true] at h
    obtain ⟨⟨⟨⟨⟨⟨hrows, hpins⟩, hloss⟩, hpiv⟩, hneg⟩, hcomp⟩, hdj⟩ := h
    have hrow : ∀ i < u.lp.rows.length, evalR (row u.lp.rows i).form (fun j => ((pointAt g.dir j : ℚ) : ℝ)) ≤ 0 := by
      intro i hi
      rw [evalR_cast]
      exact_mod_cast (hrows i hi).1
    have hfeas : ∀ t : ℝ, 0 ≤ t → FeasibleS u (fun i => ((u.lp.at i : ℚ) : ℝ) + t * ((pointAt g.dir i : ℚ) : ℝ)) := by
      intro t ht
      refine ⟨fun r hr => ?_, fun d hd => ?_⟩
      · obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hr
        rw [evalR_lin]
        have h1 := hrow i hi
        rw [row_getD _ _ hi] at h1
        have h2 := hlex.1 _ (List.getElem_mem hi)
        nlinarith
      · obtain ⟨r, hr, hr1, hr2⟩ := hdj d hd
        refine ⟨r, hr, ?_⟩
        rw [evalR_lin]
        have h1 := holdsAt_sound r u.lp.at hr1
        have h2 : evalR r.form (fun j => ((pointAt g.dir j : ℚ) : ℝ)) ≤ 0 := by
          rw [evalR_cast]
          exact_mod_cast hr2
        nlinarith
    obtain ⟨c, hc, hcpos⟩ := hcomp
    refine ⟨hfeas, fun t ht j hj hne => ?_, by exact_mod_cast hneg, ⟨c, hc, by exact_mod_cast hcpos⟩,
      fun j hj => by simpa using hloss j hj, fun i hi h2 hnf => ?_⟩
    · have : pointAt g.dir j = 0 := by
        rcases List.mem_append.mp hj with hj | hj
        · exact hpins j hj
        · rcases hpiv j hj with h | h
          · exact absurd h hne
          · exact h
      simp [this]
    · rw [evalR_cast]
      have := (hrows i hi).2
      rcases this with (h | h) | h
      · omega
      · exact absurd h hnf
      · exact_mod_cast h
  · intro w hw
    have h := List.all_eq_true.mp htrade w hw
    simp only [tradeoffOk, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, beq_iff_eq, Bool.or_eq_true] at h
    obtain ⟨⟨⟨⟨⟨hrows, hdj⟩, hpins⟩, hpiv⟩, hpart⟩, hlow⟩ := h
    set y : ℕ → ℝ := fun i => ((pointAt w.point i : ℚ) : ℝ) with hy
    have hyS : FeasibleS u y := ⟨fun r hr => holdsAt_sound r _ (hrows r hr), disjOk_sound _ _ hdj⟩
    have hag : ∀ j ∈ u.lp.pins ++ u.pivots.filter (· ≠ w.pivot), y j = (u.lp.at j : ℝ) := by
      intro j hj
      rcases List.mem_append.mp hj with hj | hj
      · simp [hy, hpins j hj]
      · obtain ⟨hj1, hj2⟩ := List.mem_filter.mp hj
        have := hpiv j hj1
        rcases this with h | h
        · simp at hj2; exact absurd h hj2
        · simp [hy, h]
    have hp : ((u.lp.at w.partner : ℚ) : ℝ) < y w.partner := by simp only [hy]; exact_mod_cast hpart
    refine ⟨⟨y, hyS, hag, hp, by simp only [hy]; exact_mod_cast hlow⟩, fun rest z hz hzpin => ?_⟩
    have hle := hz.2 0 (by simp) y hyS (fun j hj => by
      have hj' : j ∈ u.lp.pins := by simpa using hj
      rw [hzpin j hj']
      simpa using (hag j (List.mem_append_left _ hj')))
    exact lt_of_lt_of_le hp hle
  · intro b hb x hx hfix
    have := boundOk_sound _ _ _ b (List.all_eq_true.mp hface b hb) x hx hfix
    rwa [← evalR_cast b.form u.lp.at] at this
  · intro order hsub
    refine lexMaxS_order_free u (u.lp.pins ++ u.pivots) _ hxS order fun t ht x hx hfix => ?_
    obtain ⟨hto, htp⟩ := hsub t ht
    obtain ⟨b, hb, hform, hextra⟩ := (by
      have h := List.all_eq_true.mp hcls t hto
      obtain ⟨b, hb, hb2⟩ := List.any_eq_true.mp h
      simp only [Bool.and_eq_true, beq_iff_eq, Bool.or_eq_true] at hb2
      exact ⟨b, hb, hb2.1, hb2.2⟩ : ∃ b ∈ u.bounds, b.form = [(t, 1)] ∧
        (b.extra = [] ∨ b.extra = u.pivots.take (u.pivots.idxOf t)))
    have hfix' : ∀ j ∈ u.lp.pins ++ b.extra, x j = (u.lp.at j : ℝ) := by
      intro j hj
      apply hfix
      rcases List.mem_append.mp hj with hj | hj
      · exact List.mem_append_left _ hj
      · rcases hextra with h | h
        · simp [h] at hj
        · exact List.mem_append_right _ (List.mem_of_mem_take (h ▸ hj))
    have := hbounds b hb x hx hfix'
    rw [hform] at this
    simpa [evalR] using this

end Solver

theorem uniqueness_certificate_identity_holds : uniqueness_certificate_identity :=
  fun u hu => Solver.uniqueOk_sound u hu

/-! ### The certified derivations (`claims.solver_certificates.CERTIFIED`) -/

theorem Solver.MlpSgd.lex_max : ∀ c ∈ Solver.MlpSgd.certificates,
    Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) :=
  fun c hc => lp_certificate_identity_holds c (List.all_eq_true.mp Solver.MlpSgd.checks c hc)

theorem Solver.MlpSgd.envelopes_exact : ∀ e ∈ Solver.MlpSgd.envelopes, ∀ s ∈ e.samples,
    ∃ c ∈ Solver.MlpSgd.certificates, Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) ∧
      s.2.1 ∈ c.order ∧ Solver.envValue e s.2.2 = c.at s.2.1 :=
  fun e he => envelope_certificate_identity_holds _ e Solver.MlpSgd.checks
    (List.all_eq_true.mp Solver.MlpSgd.envelopes_check e he)

theorem Solver.MlpSgd.unique : ∀ u ∈ Solver.MlpSgd.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.MlpSgd.unique_checks u hu)

theorem Solver.MlpAdam.lex_max : ∀ c ∈ Solver.MlpAdam.certificates,
    Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) :=
  fun c hc => lp_certificate_identity_holds c (List.all_eq_true.mp Solver.MlpAdam.checks c hc)

theorem Solver.MlpAdam.envelopes_exact : ∀ e ∈ Solver.MlpAdam.envelopes, ∀ s ∈ e.samples,
    ∃ c ∈ Solver.MlpAdam.certificates, Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) ∧
      s.2.1 ∈ c.order ∧ Solver.envValue e s.2.2 = c.at s.2.1 :=
  fun e he => envelope_certificate_identity_holds _ e Solver.MlpAdam.checks
    (List.all_eq_true.mp Solver.MlpAdam.envelopes_check e he)

theorem Solver.MlpAdam.unique : ∀ u ∈ Solver.MlpAdam.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.MlpAdam.unique_checks u hu)

theorem Solver.MlpMuon.lex_max : ∀ c ∈ Solver.MlpMuon.certificates,
    Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) :=
  fun c hc => lp_certificate_identity_holds c (List.all_eq_true.mp Solver.MlpMuon.checks c hc)

theorem Solver.MlpMuon.envelopes_exact : ∀ e ∈ Solver.MlpMuon.envelopes, ∀ s ∈ e.samples,
    ∃ c ∈ Solver.MlpMuon.certificates, Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) ∧
      s.2.1 ∈ c.order ∧ Solver.envValue e s.2.2 = c.at s.2.1 :=
  fun e he => envelope_certificate_identity_holds _ e Solver.MlpMuon.checks
    (List.all_eq_true.mp Solver.MlpMuon.envelopes_check e he)

theorem Solver.MlpMuon.unique : ∀ u ∈ Solver.MlpMuon.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.MlpMuon.unique_checks u hu)

theorem Solver.MlpPositionsAdam.lex_max : ∀ c ∈ Solver.MlpPositionsAdam.certificates,
    Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) :=
  fun c hc => lp_certificate_identity_holds c (List.all_eq_true.mp Solver.MlpPositionsAdam.checks c hc)

theorem Solver.MlpPositionsAdam.envelopes_exact : ∀ e ∈ Solver.MlpPositionsAdam.envelopes, ∀ s ∈ e.samples,
    ∃ c ∈ Solver.MlpPositionsAdam.certificates, Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) ∧
      s.2.1 ∈ c.order ∧ Solver.envValue e s.2.2 = c.at s.2.1 :=
  fun e he => envelope_certificate_identity_holds _ e Solver.MlpPositionsAdam.checks
    (List.all_eq_true.mp Solver.MlpPositionsAdam.envelopes_check e he)

theorem Solver.MlpPositionsAdam.unique : ∀ u ∈ Solver.MlpPositionsAdam.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.MlpPositionsAdam.unique_checks u hu)

theorem Solver.DeepTransformerAdam.lex_max : ∀ c ∈ Solver.DeepTransformerAdam.certificates,
    Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) :=
  fun c hc => lp_certificate_identity_holds c (List.all_eq_true.mp Solver.DeepTransformerAdam.checks c hc)

theorem Solver.DeepTransformerAdam.envelopes_exact : ∀ e ∈ Solver.DeepTransformerAdam.envelopes, ∀ s ∈ e.samples,
    ∃ c ∈ Solver.DeepTransformerAdam.certificates, Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) ∧
      s.2.1 ∈ c.order ∧ Solver.envValue e s.2.2 = c.at s.2.1 :=
  fun e he => envelope_certificate_identity_holds _ e Solver.DeepTransformerAdam.checks
    (List.all_eq_true.mp Solver.DeepTransformerAdam.envelopes_check e he)

theorem Solver.DeepTransformerAdam.unique : ∀ u ∈ Solver.DeepTransformerAdam.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.DeepTransformerAdam.unique_checks u hu)

theorem Solver.TransformerAdam.lex_max : ∀ c ∈ Solver.TransformerAdam.certificates,
    Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) :=
  fun c hc => lp_certificate_identity_holds c (List.all_eq_true.mp Solver.TransformerAdam.checks c hc)

theorem Solver.TransformerAdam.envelopes_exact : ∀ e ∈ Solver.TransformerAdam.envelopes, ∀ s ∈ e.samples,
    ∃ c ∈ Solver.TransformerAdam.certificates, Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) ∧
      s.2.1 ∈ c.order ∧ Solver.envValue e s.2.2 = c.at s.2.1 :=
  fun e he => envelope_certificate_identity_holds _ e Solver.TransformerAdam.checks
    (List.all_eq_true.mp Solver.TransformerAdam.envelopes_check e he)

theorem Solver.TransformerAdam.unique : ∀ u ∈ Solver.TransformerAdam.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.TransformerAdam.unique_checks u hu)

theorem Solver.AttentionScaledAdam.lex_max : ∀ c ∈ Solver.AttentionScaledAdam.certificates,
    Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) :=
  fun c hc => lp_certificate_identity_holds c (List.all_eq_true.mp Solver.AttentionScaledAdam.checks c hc)

theorem Solver.AttentionScaledAdam.envelopes_exact : ∀ e ∈ Solver.AttentionScaledAdam.envelopes, ∀ s ∈ e.samples,
    ∃ c ∈ Solver.AttentionScaledAdam.certificates, Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) ∧
      s.2.1 ∈ c.order ∧ Solver.envValue e s.2.2 = c.at s.2.1 :=
  fun e he => envelope_certificate_identity_holds _ e Solver.AttentionScaledAdam.checks
    (List.all_eq_true.mp Solver.AttentionScaledAdam.envelopes_check e he)

theorem Solver.AttentionScaledAdam.unique : ∀ u ∈ Solver.AttentionScaledAdam.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.AttentionScaledAdam.unique_checks u hu)

theorem Solver.DeepTiedAdam.lex_max : ∀ c ∈ Solver.DeepTiedAdam.certificates,
    Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) :=
  fun c hc => lp_certificate_identity_holds c (List.all_eq_true.mp Solver.DeepTiedAdam.checks c hc)

theorem Solver.DeepTiedAdam.envelopes_exact : ∀ e ∈ Solver.DeepTiedAdam.envelopes, ∀ s ∈ e.samples,
    ∃ c ∈ Solver.DeepTiedAdam.certificates, Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) ∧
      s.2.1 ∈ c.order ∧ Solver.envValue e s.2.2 = c.at s.2.1 :=
  fun e he => envelope_certificate_identity_holds _ e Solver.DeepTiedAdam.checks
    (List.all_eq_true.mp Solver.DeepTiedAdam.envelopes_check e he)

theorem Solver.DeepTiedAdam.unique : ∀ u ∈ Solver.DeepTiedAdam.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.DeepTiedAdam.unique_checks u hu)

theorem Solver.NgptAdam.lex_max : ∀ c ∈ Solver.NgptAdam.certificates,
    Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) :=
  fun c hc => lp_certificate_identity_holds c (List.all_eq_true.mp Solver.NgptAdam.checks c hc)

theorem Solver.NgptAdam.envelopes_exact : ∀ e ∈ Solver.NgptAdam.envelopes, ∀ s ∈ e.samples,
    ∃ c ∈ Solver.NgptAdam.certificates, Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) ∧
      s.2.1 ∈ c.order ∧ Solver.envValue e s.2.2 = c.at s.2.1 :=
  fun e he => envelope_certificate_identity_holds _ e Solver.NgptAdam.checks
    (List.all_eq_true.mp Solver.NgptAdam.envelopes_check e he)

theorem Solver.NgptAdam.unique : ∀ u ∈ Solver.NgptAdam.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.NgptAdam.unique_checks u hu)

theorem Solver.DeepGqaAdam.lex_max : ∀ c ∈ Solver.DeepGqaAdam.certificates,
    Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) :=
  fun c hc => lp_certificate_identity_holds c (List.all_eq_true.mp Solver.DeepGqaAdam.checks c hc)

theorem Solver.DeepGqaAdam.envelopes_exact : ∀ e ∈ Solver.DeepGqaAdam.envelopes, ∀ s ∈ e.samples,
    ∃ c ∈ Solver.DeepGqaAdam.certificates, Solver.LexMax c.rows c.pins c.order (fun i => ((c.at i : ℚ) : ℝ)) ∧
      s.2.1 ∈ c.order ∧ Solver.envValue e s.2.2 = c.at s.2.1 :=
  fun e he => envelope_certificate_identity_holds _ e Solver.DeepGqaAdam.checks
    (List.all_eq_true.mp Solver.DeepGqaAdam.envelopes_check e he)

theorem Solver.DeepGqaAdam.unique : ∀ u ∈ Solver.DeepGqaAdam.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.DeepGqaAdam.unique_checks u hu)

end TensorEngine
