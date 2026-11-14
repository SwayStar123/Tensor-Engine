/- Proofs of the generated claim statements of area Solver (`TensorEngine/Generated/Solver.lean`, generated
   from `tensor_engine/claims/solver.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds`
   when the claim has an exponent reading) per claim; `TensorEngine/Axioms/Solver.lean` checks they use no
   `sorry`.

   `lp_certificate_identity_holds`: soundness of the exact LP certificate checker `Solver.check`
   (Proofs/Solver/Check.lean), by weak duality. Then, per certified derivation (data GENERATED into
   Proofs/Solver/<Name>.lean by `python -m tensor_engine.claims.solver_certificates --write`, checked there
   by kernel evaluation), `Solver.<Name>.lex_max`: each of its lexicographic solves is a lexicographic
   maximum over the reals; `Solver.<Name>.unique`: per solve, which objectives are at their maximum alone
   independently of other objectives, which compete (a certified witness; some unbounded alone, a certified ray), and the
   reported quantities' bounds on the lexicographic optimal face (`uniqueness_certificate_identity_holds`);
   `Solver.<Name>.fixed_point_greatest`: its previous-solve fixed point, `frozen_reads.greatest`'s argument
   (`fixed_point_certificate_identity_holds`, Proofs/Solver/FixedPoint.lean). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.Solver
import TensorEngine.Proofs.Solver.AttentionScaledAdam
import TensorEngine.Proofs.Solver.AttentionUnitScoresAdam
import TensorEngine.Proofs.Solver.DeepGqaAdam
import TensorEngine.Proofs.Solver.DeepTiedAdam
import TensorEngine.Proofs.Solver.DeepTransformerAdam
import TensorEngine.Proofs.Solver.MlpAdam
import TensorEngine.Proofs.Solver.MlpMuon
import TensorEngine.Proofs.Solver.MlpPositionsAdam
import TensorEngine.Proofs.Solver.MlpSgd
import TensorEngine.Proofs.Solver.NgptAdam
import TensorEngine.Proofs.Solver.PrenormTanhHalfSgd
import TensorEngine.Proofs.Solver.TransformerAdam
import TensorEngine.Proofs.Solver.AttentionUnitScoresAdam
import TensorEngine.Proofs.Solver.AdapterPinnedAdam
import TensorEngine.Proofs.Solver.AdapterPinnedAdam.FixedPoint
import TensorEngine.Proofs.Solver.AttentionScaledAdam.FixedPoint
import TensorEngine.Proofs.Solver.AttentionUnitScoresAdam.FixedPoint
import TensorEngine.Proofs.Solver.TransformerAdam.FixedPoint

open MeasureTheory ProbabilityTheory

namespace TensorEngine

namespace Solver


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
  obtain ⟨⟨_, hrows⟩, hsteps⟩ := hc
  refine ⟨fun r hr => ?_, fun k hk x hx hfix => ?_⟩
  · rw [Solver.evalR_cast]
    exact_mod_cast hrows r hr
  · have hk' : k < c.steps.length := by simpa [Solver.Certificate.order] using hk
    have := Solver.stepsOk_sound c.rows c.at c.pins c.steps hsteps k hk' x hx hfix
    simpa [Solver.Certificate.order] using this

namespace Solver

/-! ### Retained disjunctive searches -/

lemma lexLEReal_refl (order : List ℕ) (x : ℕ → ℝ) : LexLEReal order x x := by
  induction order with
  | nil => trivial
  | cons i order ih => exact Or.inr ⟨rfl, ih⟩

lemma lexLEReal_trans {order : List ℕ} {x y z : ℕ → ℝ} :
    LexLEReal order x y → LexLEReal order y z → LexLEReal order x z := by
  induction order with
  | nil => simp [LexLEReal]
  | cons i order ih =>
    simp only [LexLEReal]
    rintro (hxy | ⟨hxy, htxy⟩) (hyz | ⟨hyz, htyz⟩)
    · exact Or.inl (lt_trans hxy hyz)
    · exact Or.inl (hyz ▸ hxy)
    · exact Or.inl (hxy ▸ hyz)
    · exact Or.inr ⟨hxy.trans hyz, ih htxy htyz⟩

lemma lexLEReal_cast (order : List ℕ) (q r : ℕ → ℚ) :
    lexLE order q r = true → LexLEReal order (fun i => (q i : ℝ)) (fun i => (r i : ℝ)) := by
  induction order with
  | nil => simp [LexLEReal]
  | cons i order ih =>
    intro h
    by_cases hlt : q i < r i
    · left
      change (q i : ℝ) < (r i : ℝ)
      exact_mod_cast hlt
    · have heq : q i = r i := by
        simp [lexLE, hlt] at h
        exact h.1
      right
      constructor
      · change (q i : ℝ) = (r i : ℝ)
        exact_mod_cast heq
      · exact ih (by simpa [lexLE, hlt, heq] using h)

lemma lexMax_lexLE_aux (rows : List Row) (pins pre rest : List ℕ) (q : ℕ → ℚ)
    (hmax : LexMax rows pins (pre ++ rest) (fun i => (q i : ℝ)))
    (x : ℕ → ℝ) (hx : Feasible rows x)
    (hfix : ∀ j ∈ pins ++ pre, x j = (q j : ℝ)) : LexLEReal rest x (fun i => (q i : ℝ)) := by
  induction rest generalizing pre with
  | nil => trivial
  | cons i rest ih =>
    have hk : pre.length < (pre ++ i :: rest).length := by simp
    have hb := hmax.2 pre.length hk x hx
    have hfix' : ∀ j ∈ pins ++ (pre ++ i :: rest).take pre.length, x j = (q j : ℝ) := by
      simpa using hfix
    have hle : x i ≤ (q i : ℝ) := by simpa using hb hfix'
    rcases hle.lt_or_eq with hlt | heq
    · exact Or.inl hlt
    · refine Or.inr ⟨heq, ?_⟩
      apply ih (pre ++ [i])
      · simpa [List.append_assoc] using hmax
      · intro j hj
        rw [List.mem_append] at hj
        rcases hj with hj | hj
        · exact hfix j (List.mem_append_left _ hj)
        · rw [List.mem_append, List.mem_singleton] at hj
          rcases hj with hj | rfl
          · exact hfix j (List.mem_append_right _ hj)
          · exact heq

lemma lexMax_lexLE (c : Certificate) (hc : check c = true) (x : ℕ → ℝ)
    (hx : Feasible c.rows x) (hpins : ∀ j ∈ c.pins, x j = (c.at j : ℝ)) :
    LexLEReal c.order x (fun i => (c.at i : ℝ)) := by
  apply lexMax_lexLE_aux c.rows c.pins [] c.order c.at (lp_certificate_identity_holds c hc) x hx
  simpa using hpins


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

lemma infeasibleOk_sound (rows : List Row) (pins : List ℕ) (q : ℕ → ℚ) (dual : List (ℕ × ℚ))
    (h : infeasibleOk rows pins q dual = true) (x : ℕ → ℝ) (hx : Feasible rows x)
    (hfix : ∀ j ∈ pins, x j = (q j : ℝ)) : False := by
  exact emptyOk_sound rows pins q dual h x hx hfix

lemma pin_map_fixed (pins : List ℕ) (pinValues : List (ℕ × ℚ)) (q : ℕ → ℚ) (x : ℕ → ℝ)
    (hpinmap : pins = pinValues.map (·.1)) (hpvals : pinValues.all (fun p => q p.1 == p.2) = true)
    (hp : ∀ p ∈ pinValues, x p.1 = (p.2 : ℝ)) : ∀ j ∈ pins, x j = (q j : ℝ) := by
  intro j hj
  rw [hpinmap] at hj
  obtain ⟨p, hpmem, rfl⟩ := List.mem_map.mp hj
  rw [hp p hpmem]
  have heq : q p.1 = p.2 := beq_iff_eq.mp (List.all_eq_true.mp hpvals p hpmem)
  exact_mod_cast heq.symm

lemma rowShift_value (a b : Row) (x : ℕ → ℝ) :
    evalR (rowShift a b).form x - ((rowShift a b).bound : ℝ) =
      (evalR a.form x - (a.bound : ℝ)) - (evalR b.form x - (b.bound : ℝ)) := by
  simp only [rowShift, evalR_append, evalR_neg]
  push_cast
  ring

lemma sameRow_value (a b : Row) (h : sameRow a b = true) (x : ℕ → ℝ) :
    evalR a.form x - (a.bound : ℝ) = evalR b.form x - (b.bound : ℝ) := by
  simp only [sameRow, Bool.and_eq_true, beq_iff_eq] at h
  have h0 := evalR_clean (rowShift a b).form x
  rw [h.1, evalR_nil, rowShift, evalR_append, evalR_neg] at h0
  rw [h.2]
  linarith

lemma getD_of_lt {α : Type*} (l : List α) (d : α) {i : ℕ} (h : i < l.length) : l.getD i d = l[i] := by
  simp [List.getD_eq_getElem?_getD, h]

/-- A `shiftedOk` group of disjunctions that all hold at `x` has one `k` whose alternatives all hold: the `k` of
least value of the first member's alternative (the others are it shifted by a constant). -/
lemma shiftedOk_common (ds : List (List Row)) (group : List ℕ) (h : shiftedOk ds group = true) (x : ℕ → ℝ)
    (hd : DisjOk ds x) :
    ∃ k < (ds.getD (group.headD 0) []).length, ∀ d ∈ group,
      evalR (altRow ds d k).form x ≤ ((altRow ds d k).bound : ℝ) := by
  cases group with
  | nil => simp [shiftedOk] at h
  | cons g group =>
    simp only [shiftedOk, Bool.and_eq_true] at h
    obtain ⟨-, h⟩ := h
    split at h
    next => simp at h
    next base hg =>
      have hbase : ds.getD g [] = base := by simp [List.getD_eq_getElem?_getD, hg]
      let v : ℕ → ℝ := fun k => evalR (base.getD k ⟨[], 0⟩).form x - ((base.getD k ⟨[], 0⟩).bound : ℝ)
      obtain ⟨r, hr, hrx⟩ := hd base (List.mem_of_getElem? hg)
      obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hr
      obtain ⟨k, hk, hmin⟩ := (Finset.range base.length).exists_min_image v ⟨j, Finset.mem_range.mpr hj⟩
      have hk' : k < base.length := Finset.mem_range.mp hk
      have hvj : v j ≤ 0 := by
        simp only [v, getD_of_lt _ _ hj]
        linarith
      refine ⟨k, by simp only [List.headD_cons, hbase]; exact hk', ?_⟩
      intro d hdg
      have hvk : v k ≤ v j := hmin j (Finset.mem_range.mpr hj)
      rcases List.mem_cons.mp hdg with rfl | hdm
      · simp only [altRow, hbase]
        have : v k ≤ 0 := le_trans hvk hvj
        simp only [v] at this
        linarith
      · have hdd := List.all_eq_true.mp h d hdm
        split at hdd
        next => simp at hdd
        next alts ha =>
          simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at hdd
          obtain ⟨hlen, hsame⟩ := hdd
          have hshift : ∀ i (hi : i < alts.length),
              evalR alts[i].form x - (alts[i].bound : ℝ) =
                v i + (evalR ((List.zipWith rowShift alts base).headD ⟨[], 0⟩).form x -
                  (((List.zipWith rowShift alts base).headD ⟨[], 0⟩).bound : ℝ)) := by
            intro i hi
            have hiz : i < (List.zipWith rowShift alts base).length := by simp only [List.length_zipWith]; omega
            have hs := sameRow_value _ _ (hsame _ (List.getElem_mem hiz)) x
            rw [List.getElem_zipWith, rowShift_value] at hs
            simp only [v, getD_of_lt _ _ (hlen ▸ hi)]
            linarith
          obtain ⟨r', hr', hr'x⟩ := hd alts (List.mem_of_getElem? ha)
          obtain ⟨j', hj', rfl⟩ := List.mem_iff_getElem.mp hr'
          have hvj' : v k ≤ v j' := hmin j' (Finset.mem_range.mpr (hlen ▸ hj'))
          have hka : k < alts.length := hlen ▸ hk'
          have e1 := hshift k hka
          have e2 := hshift j' hj'
          have hdget : ds.getD d [] = alts := by simp [List.getD_eq_getElem?_getD, ha]
          simp only [altRow, hdget, getD_of_lt _ _ hka]
          linarith

/-- Every feasible point of the full union reaches a feasible leaf whose certified optimum is above it. -/
lemma searchTree_bound (ds : List (List Row)) (pins : List ℕ) (pinValues : List (ℕ × ℚ))
    (objectives : List ℕ) (result : ℕ → ℚ) (baseRowCount : ℕ) :
    ∀ fuel remaining rows tree, searchTreeOk ds pins pinValues objectives fuel baseRowCount remaining rows tree = true →
      leavesLE objectives result fuel tree = true → ∀ x : ℕ → ℝ, Feasible rows x → DisjOk ds x →
      (∀ p ∈ pinValues, x p.1 = (p.2 : ℝ)) → LexLEReal objectives x (fun i => (result i : ℝ)) := by
  intro fuel
  induction fuel with
  | zero => intro remaining rows tree ht; simp [searchTreeOk] at ht
  | succ fuel ih =>
    intro remaining rows tree ht hl x hx hd hp
    cases tree with
    | leaf c =>
      simp only [searchTreeOk, Bool.and_eq_true, beq_iff_eq] at ht
      obtain ⟨⟨⟨⟨⟨hrows, -⟩, hpins⟩, hpinmap⟩, hpvals⟩, hc⟩ := ht
      have hrows' : c.rows = rows := hrows
      have hfix := pin_map_fixed c.pins pinValues c.at x hpinmap hpvals hp
      simp only [leavesLE, Bool.or_eq_true] at hl
      split at hc
      next hempty =>
        simp only [Bool.and_eq_true] at hc
        obtain ⟨horder, hcheck⟩ := hc
        have hq := lexMax_lexLE c hcheck x (hrows' ▸ hx)
        have hl' : lexLE objectives c.at result = true := by simpa [hempty] using hl
        rw [beq_iff_eq.mp horder] at hq
        exact lexLEReal_trans (hq hfix) (lexLEReal_cast objectives c.at result hl')
      next hnonempty =>
        simp only [Bool.and_eq_true] at hc
        exact (infeasibleOk_sound rows pins c.at c.infeasible hc.2 x hx
          (fun j hj => hfix j (hpins ▸ hj))).elim
    | split group children =>
      simp only [searchTreeOk, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.mem_range] at ht
      obtain ⟨⟨⟨hshift, -⟩, hlen⟩, hchildren⟩ := ht
      simp only [leavesLE, List.all_eq_true] at hl
      obtain ⟨k, hk, hkx⟩ := shiftedOk_common ds group hshift x hd
      have hkc : k < children.length := hlen ▸ hk
      have htree := hchildren k hkc
      rw [List.getElem?_eq_getElem hkc] at htree
      apply ih _ (rows ++ group.map (altRow ds · k)) children[k] htree (hl children[k] (List.getElem_mem hkc)) x
      · intro row hrow
        rcases List.mem_append.mp hrow with hrow | hrow
        · exact hx row hrow
        · obtain ⟨d, hdg, rfl⟩ := List.mem_map.mp hrow
          exact hkx d hdg
      · exact hd
      · exact hp

/-- If every leaf is certified infeasible, the complete disjunctive LP has no real point. -/
lemma searchTree_empty (ds : List (List Row)) (pins : List ℕ) (pinValues : List (ℕ × ℚ))
    (objectives : List ℕ) (baseRowCount : ℕ) :
    ∀ fuel remaining rows tree, searchTreeOk ds pins pinValues objectives fuel baseRowCount remaining rows tree = true →
      noFeasibleLeaves fuel tree = true → ∀ x : ℕ → ℝ, Feasible rows x → DisjOk ds x →
      (∀ p ∈ pinValues, x p.1 = (p.2 : ℝ)) → False := by
  intro fuel
  induction fuel with
  | zero => intro remaining rows tree ht; simp [searchTreeOk] at ht
  | succ fuel ih =>
    intro remaining rows tree ht hn x hx hd hp
    cases tree with
    | leaf c =>
      simp only [searchTreeOk, Bool.and_eq_true, beq_iff_eq] at ht
      obtain ⟨⟨⟨⟨⟨hrows, -⟩, hpins⟩, hpinmap⟩, hpvals⟩, hc⟩ := ht
      have hrows' : c.rows = rows := hrows
      have hfix := pin_map_fixed c.pins pinValues c.at x hpinmap hpvals hp
      simp only [noFeasibleLeaves] at hn
      split at hc
      next hempty => simp [hempty] at hn
      next hnonempty =>
        simp only [Bool.and_eq_true] at hc
        exact infeasibleOk_sound rows pins c.at c.infeasible hc.2 x hx
          (fun j hj => hfix j (hpins ▸ hj))
    | split group children =>
      simp only [searchTreeOk, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.mem_range] at ht
      obtain ⟨⟨⟨hshift, -⟩, hlen⟩, hchildren⟩ := ht
      simp only [noFeasibleLeaves, List.all_eq_true] at hn
      obtain ⟨k, hk, hkx⟩ := shiftedOk_common ds group hshift x hd
      have hkc : k < children.length := hlen ▸ hk
      have htree := hchildren k hkc
      rw [List.getElem?_eq_getElem hkc] at htree
      apply ih _ (rows ++ group.map (altRow ds · k)) children[k] htree (hn children[k] (List.getElem_mem hkc)) x
      · intro row hrow
        rcases List.mem_append.mp hrow with hrow | hrow
        · exact hx row hrow
        · obtain ⟨d, hdg, rfl⟩ := List.mem_map.mp hrow
          exact hkx d hdg
      · exact hd
      · exact hp

/-- Soundness of any certificate the generator can emit, over the real semantics of the complete union. -/
theorem searchCheck_sound (s : SearchCertificate) (h : searchCheck s = true) : SearchSound s := by
  simp only [searchCheck, Bool.and_eq_true, beq_iff_eq] at h
  obtain ⟨⟨hpins, htree⟩, hresult⟩ := h
  cases hs : s.result with
  | none =>
    simp [SearchSound, hs]
    rw [hs] at hresult
    intro x hx
    exact searchTree_empty s.disjunctions s.pins s.pinValues s.objectives s.rows.length 1000
      (List.range s.disjunctions.length) s.rows s.tree htree hresult x hx.1 hx.2.1 hx.2.2
  | some result =>
    simp [SearchSound, hs]
    rw [hs] at hresult
    simp only [Bool.and_eq_true, List.all_eq_true] at hresult
    obtain ⟨⟨⟨hrows, hdisj⟩, hpvals⟩, hleaves⟩ := hresult
    refine ⟨⟨?_, ?_, ?_⟩, ?_⟩
    · intro r hr
      have hr' := hrows r hr
      simp only [searchHoldsAt, decide_eq_true_eq] at hr'
      rw [evalR_cast]
      exact_mod_cast hr'
    · exact disjOk_sound s.disjunctions (result.getD · 0) hdisj
    · intro p hp
      have hp' := hpvals p hp
      simp only [beq_iff_eq] at hp'
      change (result.getD p.1 0 : ℝ) = (p.2 : ℝ)
      exact_mod_cast hp'
    · intro x hx
      exact searchTree_bound s.disjunctions s.pins s.pinValues s.objectives (result.getD · 0) s.rows.length 1000
        (List.range s.disjunctions.length) s.rows s.tree htree hleaves x hx.1 hx.2.1 hx.2.2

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

/-- A bound (`bndOk`) is sound: over the points of `S` agreeing with `x*` on the pins and the bound's extra variables, the form
is at most its value at `x*`. -/
lemma bndOk_sound (u : Uniqueness) (b : Bnd) (h : bndOk u b = true) (x : ℕ → ℝ) (hx : FeasibleS u x)
    (hfix : ∀ j ∈ u.lp.pins ++ b.extra, x j = (u.lp.at j : ℝ)) :
    evalR b.form x ≤ evalR b.form (fun i => ((u.lp.at i : ℚ) : ℝ)) := by
  unfold bndOk at h
  have := proofOk_sound u.disjunctions u.lp.at (u.lp.pins ++ b.extra) b.form _ u.lp.rows b.proof h x hx.1 hx.2 hfix
  rwa [← evalR_cast b.form u.lp.at] at this

/-- `x*` is the lexicographic maximum over `S`: one bound per objective, with the earlier ones fixed. -/
lemma lexMaxS_of_lexOk (u : Uniqueness) (h : lexOk u = true) (hxS : FeasibleS u (fun i => ((u.lp.at i : ℚ) : ℝ))) :
    LexMaxS u u.lp.pins u.lp.order (fun i => ((u.lp.at i : ℚ) : ℝ)) := by
  refine ⟨hxS, fun k hk x hx hfix => ?_⟩
  simp only [lexOk, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.mem_range] at h
  obtain ⟨hlen, hall⟩ := h
  have hk' : k < u.lex.length := by omega
  have hh := hall k hk'
  rw [List.getElem?_eq_getElem hk', List.getElem?_eq_getElem hk] at hh
  simp only [Bool.and_eq_true, beq_iff_eq] at hh
  obtain ⟨⟨hform, hextra⟩, hb⟩ := hh
  have hfix' : ∀ j ∈ u.lp.pins ++ u.lex[k].extra, x j = (u.lp.at j : ℝ) := by
    intro j hj
    rw [hextra] at hj
    exact hfix j hj
  have := bndOk_sound u u.lex[k] hb x hx hfix'
  rw [hform] at this
  simpa [evalR] using this

lemma pivotsOk_idx (u : Uniqueness) (h : pivotsOk u = true) :
    ∀ (k : ℕ) (hk : k < u.pivots.length), u.pivots.idxOf u.pivots[k] = k := by
  intro k hk
  simp only [pivotsOk, List.all_eq_true, List.mem_range, beq_iff_eq] at h
  have := h k hk
  simpa [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hk] using this

/-- Maximising the pivots first, in the engine's relative order, fixes the gauge: whatever follows (any order of the
objectives), the lexicographic maxima over `S` have `x*`'s values. -/
lemma pivots_first (u : Uniqueness) (hxS : FeasibleS u (fun i => ((u.lp.at i : ℚ) : ℝ)))
    (hbnd : ∀ b ∈ u.bounds, ∀ x : ℕ → ℝ, FeasibleS u x → (∀ j ∈ u.lp.pins ++ b.extra, x j = (u.lp.at j : ℝ)) →
      evalR b.form x ≤ evalR b.form (fun i => ((u.lp.at i : ℚ) : ℝ)))
    (hcls : ∀ t ∈ u.lp.order, ∃ b ∈ u.bounds, b.form = [(t, 1)] ∧
      (b.extra = [] ∨ b.extra = u.pivots.take (u.pivots.idxOf t)))
    (hidx : ∀ (k : ℕ) (hk : k < u.pivots.length), u.pivots.idxOf u.pivots[k] = k)
    (hpord : ∀ p ∈ u.pivots, p ∈ u.lp.order)
    (rest : List ℕ) (hrest : ∀ t ∈ rest, t ∈ u.lp.order) (hcov : ∀ t ∈ u.lp.order, t ∈ u.pivots ∨ t ∈ rest)
    (y : ℕ → ℝ) (hy : LexMaxS u u.lp.pins (u.pivots ++ rest) y) (hpin : ∀ j ∈ u.lp.pins, y j = (u.lp.at j : ℝ)) :
    ∀ t ∈ u.lp.order, y t = (u.lp.at t : ℝ) := by
  -- an objective is at most its value at x* once y agrees with x* on the pins and the pivots before it
  have hle : ∀ t ∈ u.lp.order, (∀ j ∈ u.pivots.take (u.pivots.idxOf t), y j = (u.lp.at j : ℝ)) →
      y t ≤ (u.lp.at t : ℝ) := by
    intro t ht hag
    obtain ⟨b, hb, hform, hextra⟩ := hcls t ht
    have hfix : ∀ j ∈ u.lp.pins ++ b.extra, y j = (u.lp.at j : ℝ) := by
      intro j hj
      rcases List.mem_append.mp hj with hj | hj
      · exact hpin j hj
      · rcases hextra with h | h
        · simp [h] at hj
        · exact hag j (h ▸ hj)
    have := hbnd b hb y hy.1 hfix
    rw [hform] at this
    simpa [evalR] using this
  have hpiv : ∀ (k : ℕ) (hk : k < u.pivots.length), y u.pivots[k] = (u.lp.at u.pivots[k] : ℝ) := by
    intro k
    induction k using Nat.strong_induction_on with
    | _ k ih =>
      intro hk
      have hagree : ∀ j ∈ u.pivots.take k, y j = (u.lp.at j : ℝ) := by
        intro j hj
        obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hj
        have hi2 : i < k ∧ i < u.pivots.length := by simpa using hi
        have := ih i hi2.1 hi2.2
        simpa using this
      refine le_antisymm (hle _ (hpord _ (List.getElem_mem hk)) ?_) ?_
      · rw [hidx k hk]
        exact hagree
      · have hk' : k < (u.pivots ++ rest).length := by simp; omega
        have := hy.2 k hk' (fun i => ((u.lp.at i : ℚ) : ℝ)) hxS (fun j hj => by
          rcases List.mem_append.mp hj with hj | hj
          · exact (hpin j hj).symm
          · rw [List.take_append_of_le_length (by omega)] at hj
            exact (hagree j hj).symm)
        simpa [List.getElem_append_left hk] using this
  have hpivall : ∀ j ∈ u.pivots, y j = (u.lp.at j : ℝ) := by
    intro j hj
    obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.mp hj
    exact hpiv k hk
  have hrestv : ∀ (i : ℕ) (hi : i < rest.length), y rest[i] = (u.lp.at rest[i] : ℝ) := by
    intro i
    induction i using Nat.strong_induction_on with
    | _ i ih =>
      intro hi
      refine le_antisymm (hle _ (hrest _ (List.getElem_mem hi)) fun j hj => hpivall j (List.mem_of_mem_take hj)) ?_
      have hi' : u.pivots.length + i < (u.pivots ++ rest).length := by simp; omega
      have := hy.2 (u.pivots.length + i) hi' (fun i => ((u.lp.at i : ℚ) : ℝ)) hxS (fun j hj => by
        rcases List.mem_append.mp hj with hj | hj
        · exact (hpin j hj).symm
        · rw [List.take_append, List.take_of_length_le (by omega : u.pivots.length ≤ u.pivots.length + i),
            Nat.add_sub_cancel_left, List.mem_append] at hj
          rcases hj with hj | hj
          · exact (hpivall j hj).symm
          · obtain ⟨i', hi'', rfl⟩ := List.mem_iff_getElem.mp hj
            have hlt : i' < i ∧ i' < rest.length := by simpa using hi''
            have := ih i' hlt.1 hlt.2
            simpa using this.symm)
      simpa [List.getElem_append_right] using this
  intro t ht
  rcases hcov t ht with h | h
  · exact hpivall t h
  · obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp h
    exact hrestv i hi

/-! #### The gauge orbit -/

lemma orbitFrom_eval (f : Form) (x : ℕ → ℝ) (L : List (ℝ × Gauge)) :
    evalR f (orbitFrom x L) = evalR f x + (L.map fun p => p.1 * evalR f (dirR p.2)).sum := by
  induction L with
  | nil =>
    have : orbitFrom x [] = x := funext fun j => rfl
    simp [this]
  | cons p rest ih =>
    obtain ⟨c, g⟩ := p
    have : orbitFrom x ((c, g) :: rest) = fun j => orbitFrom x rest j + c * dirR g j := rfl
    rw [this, evalR_lin, ih]
    simp only [List.map_cons, List.sum_cons]
    ring

lemma orbit_sum_le (L : List (ℝ × Gauge)) (v : Gauge → ℝ) (h : ∀ p ∈ L, 0 ≤ p.1 ∧ v p.2 ≤ 0) :
    (L.map fun p => p.1 * v p.2).sum ≤ 0 := by
  induction L with
  | nil => simp
  | cons p rest ih =>
    simp only [List.map_cons, List.sum_cons]
    have h1 := h p List.mem_cons_self
    have h2 := ih fun q hq => h q (List.mem_cons_of_mem p hq)
    nlinarith [h1.1, h1.2]

lemma orbit_sum_zero (L : List (ℝ × Gauge)) (v : Gauge → ℝ) (h : ∀ p ∈ L, v p.2 = 0) :
    (L.map fun p => p.1 * v p.2).sum = 0 := by
  induction L with
  | nil => simp
  | cons p rest ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [h p List.mem_cons_self, ih fun q hq => h q (List.mem_cons_of_mem p hq)]
    ring

lemma orbitFrom_fixed (x : ℕ → ℝ) (L : List (ℝ × Gauge)) (j : ℕ) (h : ∀ p ∈ L, pointAt p.2.dir j = 0) :
    orbitFrom x L j = x j := by
  induction L with
  | nil => rfl
  | cons p rest ih =>
    obtain ⟨c, g⟩ := p
    have h0 : dirR g j = 0 := by simp [dirR, h (c, g) List.mem_cons_self]
    have := ih fun q hq => h q (List.mem_cons_of_mem _ hq)
    show orbitFrom x rest j + c * dirR g j = x j
    rw [this, h0]
    ring

/-- What `gaugeOk` says about a direction, as statements about the reals. -/
lemma gaugeOk_facts (u : Uniqueness) (g : Gauge) (h : gaugeOk u g = true) :
    (∀ i < u.lp.rows.length, evalR (row u.lp.rows i).form (dirR g) ≤ 0) ∧
    (∀ i < u.lp.rows.length, 2 ≤ (row u.lp.rows i).form.length → i ∉ u.lp.frozen →
        evalR (row u.lp.rows i).form (dirR g) = 0) ∧
    (∀ j ∈ u.lp.pins, pointAt g.dir j = 0) ∧ (∀ j ∈ u.lp.loss, pointAt g.dir j = 0) ∧
    (∀ j ∈ u.pivots, j ≠ g.pivot → pointAt g.dir j = 0) ∧
    pointAt g.dir g.pivot < 0 ∧ (∃ i ∈ u.lp.order, 0 < pointAt g.dir i) ∧
    (∀ d ∈ u.disjunctions, ∀ r ∈ d, holdsAt r u.lp.at = true → evalR r.form (dirR g) ≤ 0) := by
  simp only [gaugeOk, Bool.and_eq_true, List.all_eq_true, List.mem_range, decide_eq_true_eq, beq_iff_eq,
    Bool.or_eq_true, List.contains_iff_mem, List.any_eq_true] at h
  obtain ⟨⟨⟨⟨⟨⟨hrows, hpins⟩, hloss⟩, hpiv⟩, hneg⟩, hcomp⟩, hdj⟩ := h
  refine ⟨fun i hi => ?_, fun i hi h2 hnf => ?_, hpins, fun j hj => by simpa using hloss j hj,
    fun j hj hne => ?_, by exact_mod_cast hneg, ?_, fun d hd r hr hh => ?_⟩
  · have := (hrows i hi).1
    unfold dirR
    rw [evalR_cast]
    exact_mod_cast this
  · have := (hrows i hi).2
    unfold dirR
    rw [evalR_cast]
    rcases this with (h | h) | h
    · omega
    · exact absurd h hnf
    · exact_mod_cast h
  · rcases hpiv j hj with h | h
    · exact absurd h hne
    · exact h
  · obtain ⟨c, hc, hcpos⟩ := hcomp
    exact ⟨c, hc, by exact_mod_cast hcpos⟩
  · rcases hdj d hd r hr with h | h
    · simp [hh] at h
    · unfold dirR
      rw [evalR_cast]
      exact_mod_cast h

/-- `uniqueOk` is sound. -/
lemma uniqueOk_sound (u : Uniqueness) (hu : uniqueOk u = true) : u.Sound := by
  simp only [uniqueOk, Bool.and_eq_true] at hu
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hrows, hdisj⟩, hlexok⟩, hpivok⟩, hbnd⟩, hcls⟩, hpord⟩, hpcls⟩, hgauge⟩, htrade⟩, hface⟩ := hu
  have hxr : Feasible u.lp.rows (fun i => ((u.lp.at i : ℚ) : ℝ)) :=
    fun r hr => holdsAt_sound r u.lp.at (List.all_eq_true.mp hrows r hr)
  have hxd : DisjOk u.disjunctions (fun i => ((u.lp.at i : ℚ) : ℝ)) := disjOk_sound _ _ hdisj
  have hxS : FeasibleS u (fun i => ((u.lp.at i : ℚ) : ℝ)) := ⟨hxr, hxd⟩
  have hlex := lexMaxS_of_lexOk u hlexok hxS
  have hbounds : ∀ b ∈ u.bounds, ∀ x : ℕ → ℝ, FeasibleS u x → (∀ j ∈ u.lp.pins ++ b.extra, x j = (u.lp.at j : ℝ)) →
      evalR b.form x ≤ evalR b.form (fun i => ((u.lp.at i : ℚ) : ℝ)) :=
    fun b hb x hx hfix => bndOk_sound u b (List.all_eq_true.mp hbnd b hb) x hx hfix
  have hclsS : ∀ t ∈ u.lp.order, ∃ b ∈ u.bounds, b.form = [(t, 1)] ∧
      (b.extra = [] ∨ b.extra = u.pivots.take (u.pivots.idxOf t)) := by
    intro t ht
    have h := List.all_eq_true.mp hcls t ht
    obtain ⟨b, hb, hb2⟩ := List.any_eq_true.mp h
    simp only [Bool.and_eq_true, beq_iff_eq, Bool.or_eq_true] at hb2
    exact ⟨b, hb, hb2.1, hb2.2⟩
  have hpordS : ∀ p ∈ u.pivots, p ∈ u.lp.order := fun p hp =>
    List.contains_iff_mem.mp (List.all_eq_true.mp hpord p hp)
  have hF := fun g (hg : g ∈ u.gauge) => gaugeOk_facts u g (List.all_eq_true.mp hgauge g hg)
  refine ⟨hlex, hxd, hbounds, hclsS, hpordS, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro p hp
    have h := List.all_eq_true.mp hpcls p hp
    simp only [Bool.or_eq_true, List.any_eq_true, beq_iff_eq, Bool.and_eq_true] at h
    rcases h with (⟨g, hg, hgp⟩ | ⟨b, hb, hb2⟩) | ⟨w, hw, hwp⟩
    · exact Or.inl ⟨g, hg, hgp⟩
    · exact Or.inr (Or.inl ⟨b, hb, hb2.1, hb2.2⟩)
    · exact Or.inr (Or.inr ⟨w, hw, hwp⟩)
  · intro g hg
    obtain ⟨hrowle, hroweq, hpins, hloss, hpiv, hneg, hcomp, hdj⟩ := hF g hg
    have hfeas : ∀ t : ℝ, 0 ≤ t → FeasibleS u (fun i => ((u.lp.at i : ℚ) : ℝ) + t * ((pointAt g.dir i : ℚ) : ℝ)) := by
      intro t ht
      refine ⟨fun r hr => ?_, fun d hd => ?_⟩
      · obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hr
        have h1 := hrowle i hi
        rw [row_getD _ _ hi] at h1
        have h2 := hxr _ (List.getElem_mem hi)
        have := evalR_lin u.lp.rows[i].form (fun j => ((u.lp.at j : ℚ) : ℝ)) (dirR g) t
        simp only [dirR] at h1 this
        rw [this]
        nlinarith
      · obtain ⟨r, hr, hrh⟩ := List.any_eq_true.mp (List.all_eq_true.mp hdisj d hd)
        refine ⟨r, hr, ?_⟩
        have h1 := holdsAt_sound r u.lp.at hrh
        have h2 := hdj d hd r hr hrh
        have := evalR_lin r.form (fun j => ((u.lp.at j : ℚ) : ℝ)) (dirR g) t
        simp only [dirR] at h2 this
        rw [this]
        nlinarith
    refine ⟨hfeas, fun t ht j hj hne => ?_, hneg, hcomp, hloss, fun i hi h2 hnf => ?_⟩
    · have : pointAt g.dir j = 0 := by
        rcases List.mem_append.mp hj with hj | hj
        · exact hpins j hj
        · exact hpiv j hj hne
      simp [this]
    · exact hroweq i hi h2 hnf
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
    obtain ⟨b, hb, hform, hextra⟩ := hclsS t hto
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
  · intro cs hcs
    have hL : ∀ p ∈ cs.zip u.gauge, 0 ≤ p.1 ∧ p.2 ∈ u.gauge := fun p hp =>
      ⟨hcs _ (List.of_mem_zip hp).1, (List.of_mem_zip hp).2⟩
    refine ⟨⟨fun r hr => ?_, fun d hd => ?_⟩, fun j hj => ?_, fun i hi h2 hnf => ?_⟩
    · obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hr
      unfold Uniqueness.orbit
      rw [orbitFrom_eval]
      have hs := orbit_sum_le (cs.zip u.gauge) (fun g => evalR u.lp.rows[i].form (dirR g))
        (fun p hp => ⟨(hL p hp).1, by
          have := (hF p.2 (hL p hp).2).1 i hi
          rwa [row_getD _ _ hi] at this⟩)
      have h2 := hxr _ (List.getElem_mem hi)
      linarith
    · obtain ⟨r, hr, hrh⟩ := List.any_eq_true.mp (List.all_eq_true.mp hdisj d hd)
      refine ⟨r, hr, ?_⟩
      unfold Uniqueness.orbit
      rw [orbitFrom_eval]
      have hs := orbit_sum_le (cs.zip u.gauge) (fun g => evalR r.form (dirR g))
        (fun p hp => ⟨(hL p hp).1, (hF p.2 (hL p hp).2).2.2.2.2.2.2.2 d hd r hr hrh⟩)
      have h1 := holdsAt_sound r u.lp.at hrh
      linarith
    · unfold Uniqueness.orbit
      apply orbitFrom_fixed
      intro p hp
      rcases List.mem_append.mp hj with hj | hj
      · exact (hF p.2 (hL p hp).2).2.2.1 j hj
      · exact (hF p.2 (hL p hp).2).2.2.2.1 j hj
    · unfold Uniqueness.orbit
      rw [orbitFrom_eval]
      have hs := orbit_sum_zero (cs.zip u.gauge) (fun g => evalR (row u.lp.rows i).form (dirR g))
        (fun p hp => (hF p.2 (hL p hp).2).2.1 i hi h2 hnf)
      linarith
  · intro rest hrest hcov y hy hpin t ht
    exact pivots_first u hxS hbounds hclsS (pivotsOk_idx u hpivok) hpordS rest hrest hcov y hy hpin t ht

end Solver

theorem uniqueness_certificate_identity_holds : uniqueness_certificate_identity :=
  fun u hu => Solver.uniqueOk_sound u hu

theorem envelope_certificate_identity_holds : envelope_certificate_identity := by
  intro us e hus he s hs
  simp only [Solver.envelopeOk, List.all_eq_true] at he
  have h := he s hs
  cases hu : us[s.1]? with
  | none => simp [List.getElem?_map, hu] at h
  | some u =>
    simp only [List.getElem?_map, hu, Option.map_some, Bool.and_eq_true, List.contains_iff_mem, beq_iff_eq] at h
    exact ⟨u, List.mem_of_getElem? hu,
      (uniqueness_certificate_identity_holds u (List.all_eq_true.mp hus u (List.mem_of_getElem? hu))).1, h.1, h.2⟩

theorem fixed_point_certificate_identity_holds : fixed_point_certificate_identity :=
  fun c h => Solver.fixedPointCheck_sound c h

/-! ### The certified derivations (`claims.solver_certificates.CERTIFIED`) -/

theorem Solver.MlpSgd.lex_max : ∀ u ∈ Solver.MlpSgd.uniqueness,
    Solver.LexMaxS u u.lp.pins u.lp.order (fun i => ((u.lp.at i : ℚ) : ℝ)) :=
  fun u hu => (uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.MlpSgd.unique_checks u hu)).1


theorem Solver.MlpSgd.unique : ∀ u ∈ Solver.MlpSgd.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.MlpSgd.unique_checks u hu)

theorem Solver.MlpAdam.lex_max : ∀ u ∈ Solver.MlpAdam.uniqueness,
    Solver.LexMaxS u u.lp.pins u.lp.order (fun i => ((u.lp.at i : ℚ) : ℝ)) :=
  fun u hu => (uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.MlpAdam.unique_checks u hu)).1


theorem Solver.MlpAdam.unique : ∀ u ∈ Solver.MlpAdam.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.MlpAdam.unique_checks u hu)

theorem Solver.MlpMuon.lex_max : ∀ u ∈ Solver.MlpMuon.uniqueness,
    Solver.LexMaxS u u.lp.pins u.lp.order (fun i => ((u.lp.at i : ℚ) : ℝ)) :=
  fun u hu => (uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.MlpMuon.unique_checks u hu)).1


theorem Solver.MlpMuon.unique : ∀ u ∈ Solver.MlpMuon.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.MlpMuon.unique_checks u hu)

theorem Solver.MlpPositionsAdam.lex_max : ∀ u ∈ Solver.MlpPositionsAdam.uniqueness,
    Solver.LexMaxS u u.lp.pins u.lp.order (fun i => ((u.lp.at i : ℚ) : ℝ)) :=
  fun u hu => (uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.MlpPositionsAdam.unique_checks u hu)).1

theorem Solver.MlpPositionsAdam.sampled_envelopes_match : ∀ e ∈ Solver.MlpPositionsAdam.envelopes, ∀ s ∈ e.samples,
    ∃ u ∈ Solver.MlpPositionsAdam.uniqueness, Solver.LexMaxS u u.lp.pins u.lp.order (fun i => ((u.lp.at i : ℚ) : ℝ)) ∧
      s.2.1 ∈ u.lp.order ∧ Solver.envValue e s.2.2 = u.lp.at s.2.1 :=
  fun e he => envelope_certificate_identity_holds _ e Solver.MlpPositionsAdam.unique_checks
    (List.all_eq_true.mp Solver.MlpPositionsAdam.uniqueness_envelopes_check e he)

theorem Solver.MlpPositionsAdam.unique : ∀ u ∈ Solver.MlpPositionsAdam.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.MlpPositionsAdam.unique_checks u hu)

theorem Solver.DeepTransformerAdam.lex_max : ∀ u ∈ Solver.DeepTransformerAdam.uniqueness,
    Solver.LexMaxS u u.lp.pins u.lp.order (fun i => ((u.lp.at i : ℚ) : ℝ)) :=
  fun u hu => (uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.DeepTransformerAdam.unique_checks u hu)).1


theorem Solver.DeepTransformerAdam.unique : ∀ u ∈ Solver.DeepTransformerAdam.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.DeepTransformerAdam.unique_checks u hu)

theorem Solver.TransformerAdam.lex_max : ∀ u ∈ Solver.TransformerAdam.uniqueness,
    Solver.LexMaxS u u.lp.pins u.lp.order (fun i => ((u.lp.at i : ℚ) : ℝ)) :=
  fun u hu => (uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.TransformerAdam.unique_checks u hu)).1


theorem Solver.TransformerAdam.unique : ∀ u ∈ Solver.TransformerAdam.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.TransformerAdam.unique_checks u hu)

theorem Solver.AttentionScaledAdam.lex_max : ∀ u ∈ Solver.AttentionScaledAdam.uniqueness,
    Solver.LexMaxS u u.lp.pins u.lp.order (fun i => ((u.lp.at i : ℚ) : ℝ)) :=
  fun u hu => (uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.AttentionScaledAdam.unique_checks u hu)).1


theorem Solver.AttentionScaledAdam.unique : ∀ u ∈ Solver.AttentionScaledAdam.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.AttentionScaledAdam.unique_checks u hu)

theorem Solver.DeepTiedAdam.lex_max : ∀ u ∈ Solver.DeepTiedAdam.uniqueness,
    Solver.LexMaxS u u.lp.pins u.lp.order (fun i => ((u.lp.at i : ℚ) : ℝ)) :=
  fun u hu => (uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.DeepTiedAdam.unique_checks u hu)).1


theorem Solver.DeepTiedAdam.unique : ∀ u ∈ Solver.DeepTiedAdam.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.DeepTiedAdam.unique_checks u hu)

theorem Solver.NgptAdam.lex_max : ∀ u ∈ Solver.NgptAdam.uniqueness,
    Solver.LexMaxS u u.lp.pins u.lp.order (fun i => ((u.lp.at i : ℚ) : ℝ)) :=
  fun u hu => (uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.NgptAdam.unique_checks u hu)).1


theorem Solver.NgptAdam.unique : ∀ u ∈ Solver.NgptAdam.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.NgptAdam.unique_checks u hu)

theorem Solver.DeepGqaAdam.lex_max : ∀ u ∈ Solver.DeepGqaAdam.uniqueness,
    Solver.LexMaxS u u.lp.pins u.lp.order (fun i => ((u.lp.at i : ℚ) : ℝ)) :=
  fun u hu => (uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.DeepGqaAdam.unique_checks u hu)).1


theorem Solver.DeepGqaAdam.unique : ∀ u ∈ Solver.DeepGqaAdam.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.DeepGqaAdam.unique_checks u hu)

theorem Solver.PrenormTanhHalfSgd.lex_max : ∀ u ∈ Solver.PrenormTanhHalfSgd.uniqueness,
    Solver.LexMaxS u u.lp.pins u.lp.order (fun i => ((u.lp.at i : ℚ) : ℝ)) :=
  fun u hu => (uniqueness_certificate_identity_holds u
    (List.all_eq_true.mp Solver.PrenormTanhHalfSgd.unique_checks u hu)).1


theorem Solver.PrenormTanhHalfSgd.unique : ∀ u ∈ Solver.PrenormTanhHalfSgd.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u
    (List.all_eq_true.mp Solver.PrenormTanhHalfSgd.unique_checks u hu)

theorem Solver.AttentionUnitScoresAdam.lex_max : ∀ u ∈ Solver.AttentionUnitScoresAdam.uniqueness,
    Solver.LexMaxS u u.lp.pins u.lp.order (fun i => ((u.lp.at i : ℚ) : ℝ)) :=
  fun u hu => (uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.AttentionUnitScoresAdam.unique_checks u hu)).1

theorem Solver.AttentionUnitScoresAdam.unique : ∀ u ∈ Solver.AttentionUnitScoresAdam.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u (List.all_eq_true.mp Solver.AttentionUnitScoresAdam.unique_checks u hu)

/-! Soundness for generated search collections. -/

theorem Solver.DeepTransformerAdam.searches_sound : ∀ s ∈ Solver.DeepTransformerAdam.searches, Solver.SearchSound s :=
  fun s hs => Solver.searchCheck_sound s (List.all_eq_true.mp Solver.DeepTransformerAdam.search_checks s hs)

theorem Solver.TransformerAdam.searches_sound : ∀ s ∈ Solver.TransformerAdam.searches, Solver.SearchSound s :=
  fun s hs => Solver.searchCheck_sound s (List.all_eq_true.mp Solver.TransformerAdam.search_checks s hs)

theorem Solver.AttentionScaledAdam.searches_sound : ∀ s ∈ Solver.AttentionScaledAdam.searches, Solver.SearchSound s :=
  fun s hs => Solver.searchCheck_sound s (List.all_eq_true.mp Solver.AttentionScaledAdam.search_checks s hs)

theorem Solver.DeepTiedAdam.searches_sound : ∀ s ∈ Solver.DeepTiedAdam.searches, Solver.SearchSound s :=
  fun s hs => Solver.searchCheck_sound s (List.all_eq_true.mp Solver.DeepTiedAdam.search_checks s hs)

theorem Solver.NgptAdam.searches_sound : ∀ s ∈ Solver.NgptAdam.searches, Solver.SearchSound s :=
  fun s hs => Solver.searchCheck_sound s (List.all_eq_true.mp Solver.NgptAdam.search_checks s hs)

theorem Solver.DeepGqaAdam.searches_sound : ∀ s ∈ Solver.DeepGqaAdam.searches, Solver.SearchSound s :=
  fun s hs => Solver.searchCheck_sound s (List.all_eq_true.mp Solver.DeepGqaAdam.search_checks s hs)

theorem Solver.PrenormTanhHalfSgd.searches_sound : ∀ s ∈ Solver.PrenormTanhHalfSgd.searches, Solver.SearchSound s :=
  fun s hs => Solver.searchCheck_sound s (List.all_eq_true.mp Solver.PrenormTanhHalfSgd.search_checks s hs)

theorem Solver.AttentionUnitScoresAdam.searches_sound : ∀ s ∈ Solver.AttentionUnitScoresAdam.searches, Solver.SearchSound s :=
  fun s hs => Solver.searchCheck_sound s (List.all_eq_true.mp Solver.AttentionUnitScoresAdam.search_checks s hs)

theorem Solver.AdapterPinnedAdam.searches_sound : ∀ s ∈ Solver.AdapterPinnedAdam.searches, Solver.SearchSound s :=
  fun s hs => Solver.searchCheck_sound s (List.all_eq_true.mp Solver.AdapterPinnedAdam.search_checks s hs)

theorem Solver.AdapterPinnedAdam.lex_max : ∀ u ∈ Solver.AdapterPinnedAdam.uniqueness,
    Solver.LexMaxS u u.lp.pins u.lp.order (fun i => ((u.lp.at i : ℚ) : ℝ)) :=
  fun u hu => (uniqueness_certificate_identity_holds u
    (List.all_eq_true.mp Solver.AdapterPinnedAdam.unique_checks u hu)).1

theorem Solver.AdapterPinnedAdam.unique : ∀ u ∈ Solver.AdapterPinnedAdam.uniqueness, u.Sound :=
  fun u hu => uniqueness_certificate_identity_holds u
    (List.all_eq_true.mp Solver.AdapterPinnedAdam.unique_checks u hu)

theorem Solver.TransformerAdam.fixed_point_greatest : Solver.TransformerAdam.fixedPoint.Sound :=
  fixed_point_certificate_identity_holds _ Solver.TransformerAdam.fixed_point_check

theorem Solver.AttentionScaledAdam.fixed_point_greatest : Solver.AttentionScaledAdam.fixedPoint.Sound :=
  fixed_point_certificate_identity_holds _ Solver.AttentionScaledAdam.fixed_point_check

theorem Solver.AttentionUnitScoresAdam.fixed_point_greatest : Solver.AttentionUnitScoresAdam.fixedPoint.Sound :=
  fixed_point_certificate_identity_holds _ Solver.AttentionUnitScoresAdam.fixed_point_check

theorem Solver.AdapterPinnedAdam.fixed_point_greatest : Solver.AdapterPinnedAdam.fixedPoint.Sound :=
  fixed_point_certificate_identity_holds _ Solver.AdapterPinnedAdam.fixed_point_check
