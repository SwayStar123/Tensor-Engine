/- Soundness of the per-objective verdicts (`Core/Verdicts.lean`): what each kind the core replies (`kinds`) says about
the objective over the reals (`Kind.Holds`, `kindOf_sound`). A criterion is strictly monotone in the objectives (every
priority order and every positive weighted sum is); a weakly monotone one can select other points. -/
import TensorEngine.Core.Verdicts
import TensorEngine.Proofs.Solver

namespace TensorEngine.Solver

/-- `x` with its coordinates in `R` taken from `y`. -/
def replaceOn (R : List ℕ) (y x : ℕ → ℝ) (i : ℕ) : ℝ := if i ∈ R then y i else x i

/-- A real criterion strictly monotone in the coordinates `J`. -/
def StrictlyMonotone (J : List ℕ) (f : (ℕ → ℝ) → ℝ) : Prop :=
  ∀ x y : ℕ → ℝ, (∀ j ∈ J, x j ≤ y j) → (∃ j ∈ J, x j < y j) → f x < f y

/-- x* as a real point. -/
def Uniqueness.xs (u : Uniqueness) (i : ℕ) : ℝ := ((u.lp.at i : ℚ) : ℝ)

/-- A point of `S` agreeing with x* on the pins. -/
def Uniqueness.Pinned (u : Uniqueness) (x : ℕ → ℝ) : Prop := FeasibleS u x ∧ ∀ j ∈ u.lp.pins, x j = u.xs j

/-- Every strictly monotone criterion's maximiser over `S`, and every priority order's lexicographic maximum (of any
objectives listing `t`), takes x*'s value at `t`. -/
def Fixed (u : Uniqueness) (t : ℕ) : Prop :=
  (∀ f, StrictlyMonotone u.lp.order f → ∀ y, u.Pinned y → (∀ x, u.Pinned x → f x ≤ f y) → y t = u.xs t) ∧
    ∀ order : List ℕ, (∀ s ∈ order, s ∈ u.lp.order) → t ∈ order →
      ∀ y, LexMaxS u u.lp.pins order y → (∀ j ∈ u.lp.pins, y j = u.xs j) → y t = u.xs t

/-- `S` is a product over `R` and the other variables (pins fixed). -/
def Product (u : Uniqueness) (R : List ℕ) : Prop :=
  ∀ x z, u.Pinned x → u.Pinned z → FeasibleS u (replaceOn R z x)

/-- Another order of the objectives has a lexicographic maximum over the exact set with another value at `t`; the
engine's order has one (x* completed) with x*'s objectives. -/
def Dependent (u : Uniqueness) (v : Verdicts) (t : ℕ) : Prop :=
  (∃ order y, order.Perm u.lp.order ∧ LexMaxS (v.exactS u) u.lp.pins order y ∧ (∀ j ∈ u.lp.pins, y j = u.xs j) ∧
      y t ≠ u.xs t) ∧
    ∃ xc, LexMaxS (v.exactS u) u.lp.pins u.lp.order xc ∧ ∀ j ∈ u.lp.pins ++ u.lp.order, xc j = u.xs j

/-- x* is the greatest point of `S` (pins fixed) on the objectives of `R`. -/
def Greatest (u : Uniqueness) (R : List ℕ) : Prop := ∀ x, u.Pinned x → ∀ j ∈ R, j ∈ u.lp.order → x j ≤ u.xs j

/-- What each verdict says about objective `t` (over `S`, the pins fixed at x*'s values). -/
def Kind.Holds (u : Uniqueness) (v : Verdicts) (t : ℕ) : Kind → Prop
  | .exchange => ∀ x, FeasibleS u x → x t = u.xs t
  | .symmetric => ∃ w, w ≠ t ∧ ∀ x, FeasibleS u x → x t = x w
  | .greatest => Fixed u t ∧ ∃ R ∈ v.replaced, t ∈ R ∧ Greatest u R ∧ Product u R
  | .free => Fixed u t
  | .dependent => Dependent u v t
  | .max => ∀ x, u.Pinned x → x t ≤ u.xs t
  | .open => True

/-! ### Linear forms -/

lemma evalR_congr (f : Form) (a b : ℕ → ℝ) (h : ∀ e ∈ f, e.2 = 0 ∨ a e.1 = b e.1) : evalR f a = evalR f b := by
  induction f with
  | nil => rfl
  | cons e f ih =>
    rw [evalR_cons, evalR_cons, ih fun d hd => h d (List.mem_cons_of_mem e hd)]
    rcases h e List.mem_cons_self with h | h
    · simp [h]
    · rw [h]

lemma evalR_le_of_terms (f : Form) (a b : ℕ → ℝ) (h : ∀ e ∈ f, (e.2 : ℝ) * a e.1 ≤ (e.2 : ℝ) * b e.1) :
    evalR f a ≤ evalR f b := by
  induction f with
  | nil => exact le_refl _
  | cons e f ih =>
    rw [evalR_cons, evalR_cons]
    exact add_le_add (h e List.mem_cons_self) (ih fun d hd => h d (List.mem_cons_of_mem e hd))

lemma evalR_unit (i : ℕ) (x : ℕ → ℝ) : evalR [(i, 1)] x = x i := by simp [evalR]

lemma evalR_neg_unit (i : ℕ) (x : ℕ → ℝ) : evalR [(i, -1)] x = -x i := by simp [evalR]

/-! ### The checks' facts -/

section
variable (u : Uniqueness)

lemma internal_spec {R : List ℕ} {f : Form} (h : internal u R f = true) :
    ∀ e ∈ f, e.2 = 0 ∨ e.1 ∈ R ∨ e.1 ∈ u.lp.pins := by
  intro e he
  simpa [internal, or_assoc] using List.all_eq_true.mp h e he

lemma safe_spec {R : List ℕ} {f : Form} (h : safe u R f = true) :
    ∀ e ∈ f, e.1 ∉ R ∨ e.2 = 0 ∨ (e.2 < 0 ∧ atMax u e.1 = true) := by
  intro e he
  simpa [safe, or_assoc] using List.all_eq_true.mp h e he

lemma avoids_spec {R : List ℕ} {f : Form} (h : avoids R f = true) : ∀ e ∈ f, e.2 = 0 ∨ e.1 ∉ R := by
  intro e he
  simpa [avoids] using List.all_eq_true.mp h e he

lemma atMax_sound (hs : u.Sound) {i : ℕ} (h : atMax u i = true) (x : ℕ → ℝ) (hx : u.Pinned x) :
    x i ≤ u.xs i := by
  obtain ⟨b, hb, hb2⟩ := List.any_eq_true.mp h
  simp only [Bool.and_eq_true, beq_iff_eq] at hb2
  have := hs.2.2.1 b hb x hx.1 fun j hj => by
    rcases List.mem_append.mp hj with hj | hj
    · exact hx.2 j hj
    · simp [hb2.2] at hj
  rw [hb2.1, evalR_unit, evalR_unit] at this
  exact this

lemma xs_pinned (hs : u.Sound) : u.Pinned u.xs := ⟨hs.1.1, fun _ _ => rfl⟩

/-- A form reading only `R` and the pins takes the same value wherever those agree with `z`. -/
lemma internal_value {R : List ℕ} {f : Form} (h : internal u R f = true) (x z : ℕ → ℝ)
    (hx : ∀ j ∈ u.lp.pins, x j = u.xs j) (hz : ∀ j ∈ u.lp.pins, z j = u.xs j) :
    evalR f (replaceOn R z x) = evalR f z := by
  apply evalR_congr
  intro e he
  rcases internal_spec u h e he with h0 | hR | hp
  · exact Or.inl h0
  · exact Or.inr (by simp [replaceOn, hR])
  · by_cases hR : e.1 ∈ R
    · exact Or.inr (by simp [replaceOn, hR])
    · exact Or.inr (by simp [replaceOn, hR, hx _ hp, hz _ hp])

lemma avoids_value {R : List ℕ} {f : Form} (h : avoids R f = true) (x z : ℕ → ℝ) :
    evalR f (replaceOn R z x) = evalR f x := by
  apply evalR_congr
  intro e he
  rcases avoids_spec h e he with h0 | hR
  · exact Or.inl h0
  · exact Or.inr (by simp [replaceOn, hR])

/-- Raising `R` to x*'s values does not raise a safe form. -/
lemma safe_value (hs : u.Sound) {R : List ℕ} {f : Form} (h : safe u R f = true) (x : ℕ → ℝ) (hx : u.Pinned x) :
    evalR f (replaceOn R u.xs x) ≤ evalR f x := by
  apply evalR_le_of_terms
  intro e he
  rcases safe_spec u h e he with hR | h0 | ⟨hneg, hmax⟩
  · simp [replaceOn, hR]
  · simp [h0]
  · by_cases hR : e.1 ∈ R
    · simp only [replaceOn, hR, ite_true]
      exact mul_le_mul_of_nonpos_left (atMax_sound u hs hmax x hx) (by exact_mod_cast hneg.le)
    · simp [replaceOn, hR]

/-! ### Domination: `free` and `greatest` -/

/-- Every point of `S` (pins fixed), its `R` coordinates replaced by x*'s, is a point of `S` dominating it on the
objectives. -/
theorem dominated_sound (hs : u.Sound) {R : List ℕ} (h : dominatedOk u R = true) (x : ℕ → ℝ) (hx : u.Pinned x) :
    u.Pinned (replaceOn R u.xs x) ∧ ∀ j ∈ u.lp.order, x j ≤ replaceOn R u.xs x j := by
  simp only [dominatedOk, Bool.and_eq_true, List.all_eq_true] at h
  obtain ⟨⟨hrows, hdisj⟩, hR⟩ := h
  have hxs := xs_pinned u hs
  refine ⟨⟨⟨fun r hr => ?_, fun d hd => ?_⟩, fun j hj => ?_⟩, fun j hj => ?_⟩
  · rcases Bool.or_eq_true _ _ ▸ hrows r hr with hi | hsafe
    · rw [internal_value u hi x u.xs hx.2 hxs.2]
      exact hxs.1.1 r hr
    · exact le_trans (safe_value u hs hsafe x hx) (hx.1.1 r hr)
  · rcases Bool.or_eq_true _ _ ▸ hdisj d hd with hany | hall
    · obtain ⟨r, hr, hrr⟩ := List.any_eq_true.mp hany
      simp only [Bool.and_eq_true] at hrr
      refine ⟨r, hr, ?_⟩
      rw [internal_value u hrr.1 x u.xs hx.2 hxs.2]
      exact holdsAt_sound r u.lp.at hrr.2
    · obtain ⟨r, hr, hrx⟩ := hx.1.2 d hd
      exact ⟨r, hr, le_trans (safe_value u hs (List.all_eq_true.mp hall r hr) x hx) hrx⟩
  · by_cases hjR : j ∈ R
    · simp [replaceOn, hjR]
    · simp [replaceOn, hjR, hx.2 j hj]
  · by_cases hjR : j ∈ R
    · have hm := hR j hjR
      simp only [Bool.or_eq_true, Bool.not_eq_true'] at hm
      rcases hm with hm | hm
      · simp_all
      · simpa [replaceOn, hjR] using atMax_sound u hs hm x hx
    · simp [replaceOn, hjR]

theorem dominated_fixed (hs : u.Sound) {R : List ℕ} (h : dominatedOk u R = true) {t : ℕ} (htR : t ∈ R)
    (hto : t ∈ u.lp.order) : Fixed u t := by
  have hdom := dominated_sound u hs h
  have hrt : ∀ y, replaceOn R u.xs y t = u.xs t := fun y => by simp [replaceOn, htR]
  refine ⟨fun f hf y hy hmax => ?_, fun order hsub ht y hlex hpin => ?_⟩
  · obtain ⟨hy', hge⟩ := hdom y hy
    refine le_antisymm (hrt y ▸ hge t hto) (not_lt.mp fun hlt => ?_)
    have := hf y _ hge ⟨t, hto, hrt y ▸ hlt⟩
    exact absurd (hmax _ hy') (not_le.mpr this)
  · have hy : u.Pinned y := ⟨hlex.1, hpin⟩
    obtain ⟨hy', hge⟩ := hdom y hy
    -- along `order`, the replaced point agrees with `y` (each position by `y`'s maximality, given the earlier ones)
    have key : ∀ (k : ℕ) (hk : k < order.length), replaceOn R u.xs y order[k] = y order[k] := by
      intro k
      induction k using Nat.strong_induction_on with
      | _ k ih =>
        intro hk
        refine le_antisymm (hlex.2 k hk _ hy'.1 fun j hj => ?_) (hge _ (hsub _ (List.getElem_mem hk)))
        rcases List.mem_append.mp hj with hj | hj
        · rw [hy'.2 j hj, hpin j hj]
        · obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hj
          have hlt : i < k ∧ i < order.length := by simpa using hi
          simpa using ih i hlt.1 hlt.2
    obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.mp ht
    rw [← key k hk, hrt]

theorem dominated_greatest (hs : u.Sound) {R : List ℕ} (h : dominatedOk u R = true) : Greatest u R := by
  intro x hx j hj hjo
  simpa [replaceOn, hj] using (dominated_sound u hs h x hx).2 j hjo

/-- A closed `R`: `S` is a product over it and the rest. -/
theorem closed_product {R : List ℕ} (h : closedOk u R = true) : Product u R := by
  simp only [closedOk, Bool.and_eq_true, List.all_eq_true] at h
  obtain ⟨hrows, hdisj⟩ := h
  intro x z hx hz
  refine ⟨fun r hr => ?_, fun d hd => ?_⟩
  · rcases Bool.or_eq_true _ _ ▸ hrows r hr with hi | ha
    · rw [internal_value u hi x z hx.2 hz.2]
      exact hz.1.1 r hr
    · rw [avoids_value ha x z]
      exact hx.1.1 r hr
  · rcases Bool.or_eq_true _ _ ▸ hdisj d hd with hi | ha
    · obtain ⟨r, hr, hrz⟩ := hz.1.2 d hd
      exact ⟨r, hr, by rw [internal_value u (List.all_eq_true.mp hi r hr) x z hx.2 hz.2]; exact hrz⟩
    · obtain ⟨r, hr, hrx⟩ := hx.1.2 d hd
      exact ⟨r, hr, by rw [avoids_value (List.all_eq_true.mp ha r hr) x z]; exact hrx⟩

/-! ### Exchange midpoints -/

theorem pinned_sound {p : Pinned} (h : pinnedOk u p = true) (x : ℕ → ℝ) (hx : FeasibleS u x) :
    x p.var = u.xs p.var := by
  simp only [pinnedOk, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
  obtain ⟨⟨⟨⟨_, hu⟩, hl⟩, hru⟩, hrl⟩ := h
  have h1 := hx.1 _ (List.getElem_mem hu)
  have h2 := hx.1 _ (List.getElem_mem hl)
  rw [← row_getD _ _ hu, hru, evalR_unit] at h1
  rw [← row_getD _ _ hl, hrl, evalR_neg_unit] at h2
  push_cast at h2
  exact le_antisymm h1 (by unfold Uniqueness.xs; linarith)

theorem tie_sound {p : Tie} (h : tieOk u p = true) (x : ℕ → ℝ) (hx : FeasibleS u x) : x p.var = x p.other := by
  simp only [tieOk, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨_, hu⟩, hl⟩, hru⟩, hrl⟩ := h
  have h1 := hx.1 _ (List.getElem_mem hu)
  have h2 := hx.1 _ (List.getElem_mem hl)
  have e1 := sameRow_value _ _ hru x
  have e2 := sameRow_value _ _ hrl x
  rw [row_getD _ _ hu] at e1
  rw [row_getD _ _ hl] at e2
  simp [evalR] at e1 e2 h1 h2
  linarith

/-! ### Second orders over the exact set -/

lemma feasibleS_of_exact {v : Verdicts} {x : ℕ → ℝ} (h : FeasibleS (v.exactS u) x) : FeasibleS u x :=
  ⟨h.1, fun d hd => h.2 d (List.mem_append_left _ hd)⟩

lemma exactAt_sound {v : Verdicts} {q : ℕ → ℚ} {agree : List ℕ} (h : exactAt u v q agree = true) :
    FeasibleS (v.exactS u) (fun i => (q i : ℝ)) ∧ ∀ j ∈ u.lp.pins ++ agree, (q j : ℝ) = u.xs j := by
  simp only [exactAt, Bool.and_eq_true, List.all_eq_true, beq_iff_eq] at h
  obtain ⟨⟨hrows, hdisj⟩, hag⟩ := h
  exact ⟨⟨fun r hr => holdsAt_sound r q (hrows r hr), disjOk_sound _ q hdisj⟩,
    fun j hj => by simp [Uniqueness.xs, hag j hj]⟩

theorem second_sound {v : Verdicts} {s : Second} (h : secondOk u v s = true) :
    s.order.Perm u.lp.order ∧ LexMaxS (v.exactS u) u.lp.pins s.order (fun i => ((pointAt s.point i : ℚ) : ℝ)) ∧
      ∀ j ∈ u.lp.pins, ((pointAt s.point j : ℚ) : ℝ) = u.xs j := by
  simp only [secondOk, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.mem_range] at h
  obtain ⟨⟨⟨hex, hperm⟩, hlen⟩, hall⟩ := h
  obtain ⟨hfeas, hpin⟩ := exactAt_sound u hex
  refine ⟨List.isPerm_iff.mp hperm, ⟨hfeas, fun k hk x hx hfix => ?_⟩, fun j hj => hpin j (by simpa using hj)⟩
  have hk' : k < s.lex.length := by omega
  have hh := hall k hk'
  rw [List.getElem?_eq_getElem hk', List.getElem?_eq_getElem hk] at hh
  simp only [Bool.and_eq_true, beq_iff_eq] at hh
  obtain ⟨⟨hform, hextra⟩, hb⟩ := hh
  have := proofOk_sound _ _ _ _ _ _ _ hb x hx.1 hx.2 fun j hj => by
    rw [hextra] at hj
    exact hfix j hj
  rw [hform, evalR_unit] at this
  simpa [eval] using this

/-- x* completed into the exact set is its lexicographic maximum in the engine's order. -/
theorem completed_sound (hs : u.Sound) {v : Verdicts} (h : exactAt u v (pointAt v.completed) u.lp.order = true) :
    LexMaxS (v.exactS u) u.lp.pins u.lp.order (fun i => ((pointAt v.completed i : ℚ) : ℝ)) ∧
      ∀ j ∈ u.lp.pins ++ u.lp.order, ((pointAt v.completed j : ℚ) : ℝ) = u.xs j := by
  obtain ⟨hfeas, hag⟩ := exactAt_sound u h
  refine ⟨⟨hfeas, fun k hk x hx hfix => ?_⟩, hag⟩
  show x u.lp.order[k] ≤ ((pointAt v.completed u.lp.order[k] : ℚ) : ℝ)
  rw [hag _ (List.mem_append_right _ (List.getElem_mem hk))]
  exact hs.1.2 k hk x (feasibleS_of_exact u hx) fun j hj => by
    rw [hfix j hj]
    rcases List.mem_append.mp hj with hj | hj
    · exact hag j (List.mem_append_left _ hj)
    · exact hag j (List.mem_append_right _ (List.mem_of_mem_take hj))

/-! ### The verdicts -/

/-- Every objective's reply holds over the reals. -/
theorem kindOf_sound (hu : uniqueOk u = true) {v : Verdicts} (hv : verdictsOk u v = true) {t : ℕ}
    (ht : t ∈ u.lp.order) : (kindOf u v t).Holds u v t := by
  have hs := uniqueOk_sound u hu
  simp only [verdictsOk, Bool.and_eq_true, List.all_eq_true, Bool.or_eq_true] at hv
  obtain ⟨⟨⟨hrep, hpin⟩, htie⟩, hsec⟩ := hv
  unfold kindOf
  split_ifs with h1 h0 h2 h3 h4 h5
  · obtain ⟨p, hp, hpt⟩ := List.any_eq_true.mp h1
    intro x hx
    have := pinned_sound u (hpin p hp) x hx
    rwa [beq_iff_eq.mp hpt] at this
  · obtain ⟨p, hp, hpt⟩ := List.any_eq_true.mp h0
    have hok := htie p hp
    have hne : p.var ≠ p.other := by simp [tieOk] at hok; exact hok.1.1.1.1.2
    rw [beq_iff_eq.mp hpt] at hne
    exact ⟨p.other, hne.symm, fun x hx => by simpa [beq_iff_eq.mp hpt] using tie_sound u hok x hx⟩
  · obtain ⟨R, hR, hR2⟩ := List.any_eq_true.mp h2
    simp only [Bool.and_eq_true, List.contains_iff_mem] at hR2
    exact ⟨dominated_fixed u hs (hrep R hR) hR2.1 ht, R, hR, hR2.1, dominated_greatest u hs (hrep R hR),
      closed_product u hR2.2⟩
  · obtain ⟨R, hR, hR2⟩ := List.any_eq_true.mp h3
    exact dominated_fixed u hs (hrep R hR) (by simpa using hR2) ht
  · obtain ⟨s, hs2, hst⟩ := List.any_eq_true.mp h4
    have hne : v.seconds.isEmpty = false := by
      cases hv : v.seconds with
      | nil => simp [hv] at hs2
      | cons _ _ => rfl
    rcases hsec with hsec | ⟨hc, hall⟩
    · simp [hne] at hsec
    obtain ⟨hperm, hlex, hpins⟩ := second_sound u (hall s hs2)
    refine ⟨⟨s.order, _, hperm, hlex, hpins, fun heq => ?_⟩, _, completed_sound u hs hc⟩
    simp only [bne_iff_ne, ne_eq] at hst
    exact hst (by unfold Uniqueness.xs at heq; exact_mod_cast heq)
  · exact fun x hx => atMax_sound u hs h5 x hx
  · trivial

end

/-! ### Controls

Small solves with their certificates (`ex`: rows, objectives in order, x*, the engine's lexicographic bounds, the
objectives' bounds, pivots and trade-offs, desiderata), each passing `uniqueOk`, so `kindOf_sound` applies; among them
the refereed counterexamples to reading verdicts off stage duals (F200-G43): each is rejected where a priority order
moves the objective, accepted where none can. -/

namespace VerdictControls

def ex (rows : List Row) (order : List Nat) (x : List Rat) (lex bounds : List Bnd) (pivots : List Nat := [])
    (tradeoffs : List Tradeoff := []) (ds : List (List Row) := []) : Uniqueness :=
  { lp := ⟨[], rows, rows.length, [], x, order.map (⟨·, []⟩), [], [], []⟩, disjunctions := ds, lex, pivots, bounds,
    gauge := [], tradeoffs, face := [] }

/-- `t` is at most its value with `extra` fixed, by the dual over the rows. -/
def lf (t : Nat) (extra : List Nat) (dual : List (Nat × Rat)) : Bnd := ⟨[(t, 1)], extra, .leaf dual⟩

/-- The depth trade `m ≤ -1/2`, `m + u ≤ -1`, `u ≤ 0`: `m`'s stage dual is clean, yet `u` first gives `m = -1`. -/
def depth : Uniqueness :=
  ex [⟨[(0, 1)], -1/2⟩, ⟨[(0, 1), (1, 1)], -1⟩, ⟨[(1, 1)], 0⟩] [0, 1] [-1/2, -1/2]
    [lf 0 [] [(0, 1)], lf 1 [0] [(1, 1)]] [lf 0 [] [(0, 1)], lf 1 [0] [(1, 1)]] [0] [⟨0, 1, [-1, 0]⟩]
theorem depth_not_free : uniqueOk depth = true ∧ dominatedOk depth [0] = false ∧ dominatedOk depth [0, 1] = false := by
  decide +kernel

/-- `a ≤ 1`, `b ≤ 1`, `a + b ≤ 2`: a greatest point. -/
def box : Uniqueness :=
  ex [⟨[(0, 1)], 1⟩, ⟨[(1, 1)], 1⟩, ⟨[(0, 1), (1, 1)], 2⟩] [0, 1] [1, 1] [lf 0 [] [(0, 1)], lf 1 [0] [(1, 1)]]
    [lf 0 [] [(0, 1)], lf 1 [] [(1, 1)]]
theorem box_greatest : uniqueOk box = true ∧ verdictsOk box { replaced := [[0, 1]] } = true ∧
    closedOk box [0, 1] = true ∧ dominatedOk box [0] = false ∧
    kinds box { replaced := [[0, 1]] } = [.greatest, .greatest] := by decide +kernel

/-- `a ≤ 1`, `a ≤ b`, `b ≤ 1`, `b + c ≤ 2`, `c ≤ 5`: `a` is at its maximum, but `c` first gives `a = -3`; `c` has a
bound only with `b` fixed, which is no `max`. -/
def chain : Uniqueness :=
  ex [⟨[(0, 1)], 1⟩, ⟨[(0, 1), (1, -1)], 0⟩, ⟨[(1, 1)], 1⟩, ⟨[(1, 1), (2, 1)], 2⟩, ⟨[(2, 1)], 5⟩] [0, 1, 2] [1, 1, 1]
    [lf 0 [] [(0, 1)], lf 1 [0] [(2, 1)], lf 2 [0, 1] [(3, 1)]] [lf 0 [] [(0, 1)], lf 1 [] [(2, 1)], lf 2 [1] [(3, 1)]]
    [1] [⟨1, 2, [-3, -3, 5]⟩]
theorem chain_not_free : uniqueOk chain = true ∧ dominatedOk chain [0] = false ∧ dominatedOk chain [0, 1] = false ∧
    dominatedOk chain [0, 1, 2] = false ∧ verdictsOk chain {} = true ∧ kinds chain {} = [.max, .max, .open] := by
  decide +kernel

/-- Without `a ≤ b`, `a` is free (its stage duals are the same as above). -/
def unchained : Uniqueness :=
  ex [⟨[(0, 1)], 1⟩, ⟨[(1, 1)], 1⟩, ⟨[(1, 1), (2, 1)], 2⟩, ⟨[(2, 1)], 5⟩] [0, 1, 2] [1, 1, 1]
    [lf 0 [] [(0, 1)], lf 1 [0] [(1, 1)], lf 2 [0, 1] [(2, 1)]] [lf 0 [] [(0, 1)], lf 1 [] [(1, 1)], lf 2 [1] [(2, 1)]]
    [1] [⟨1, 2, [1, -3, 5]⟩]
theorem unchained_greatest : uniqueOk unchained = true ∧ verdictsOk unchained { replaced := [[0]] } = true ∧
    kinds unchained { replaced := [[0]] } = [.greatest, .max, .open] := by decide +kernel

/-- `a, b ≤ 2` and (`a ≤ 0` or `b ≤ 0`): the winning leaf's duals are clean, the other leaf holds `(0, 2)`. -/
def split : Uniqueness :=
  ex [⟨[(0, 1)], 2⟩, ⟨[(1, 1)], 2⟩] [0, 1] [2, 0] [lf 0 [] [(0, 1)], ⟨[(1, 1)], [0], splitB⟩]
    [lf 0 [] [(0, 1)], ⟨[(1, 1)], [0], splitB⟩] [0] [⟨0, 1, [0, 2]⟩] [[⟨[(0, 1)], 0⟩, ⟨[(1, 1)], 0⟩]]
where splitB : Proof := .split 0 [.empty [(2, 1)], .leaf [(2, 1)]]
theorem split_not_free : uniqueOk split = true ∧ dominatedOk split [0] = false := by decide +kernel

/-- `a ≤ 1`, `b ≤ a`: raising `a` never breaks `b ≤ a`, so `a` is free, though not in a closed set. -/
def below : Uniqueness :=
  ex [⟨[(0, 1)], 1⟩, ⟨[(1, 1), (0, -1)], 0⟩] [0, 1] [1, 1] [lf 0 [] [(0, 1)], lf 1 [0] [(1, 1)]]
    [lf 0 [] [(0, 1)], lf 1 [] [(0, 1), (1, 1)]]
theorem below_free : uniqueOk below = true ∧ verdictsOk below { replaced := [[0]] } = true ∧
    closedOk below [0] = false ∧ kinds below { replaced := [[0]] } = [.free, .max] := by decide +kernel

/-- `a, b ≤ 1`, `a + b ≤ 1`: `b` first gives `(0, 1)`. -/
def trade : Uniqueness :=
  ex [⟨[(0, 1)], 1⟩, ⟨[(1, 1)], 1⟩, ⟨[(0, 1), (1, 1)], 1⟩] [0, 1] [1, 0] [lf 0 [] [(0, 1)], lf 1 [0] [(2, 1)]]
    [lf 0 [] [(0, 1)], lf 1 [0] [(2, 1)]] [0] [⟨0, 1, [0, 1]⟩]
def bFirst : Second := ⟨[1, 0], [0, 1], [⟨[(1, 1)], [], .leaf [(1, 1)]⟩, ⟨[(0, 1)], [1], .leaf [(2, 1)]⟩]⟩
theorem trade_dependent : uniqueOk trade = true ∧ verdictsOk trade { completed := [1, 0], seconds := [bFirst] } = true ∧
    kinds trade { completed := [1, 0], seconds := [bFirst] } = [.dependent, .dependent] ∧
    kinds trade {} = [.max, .open] ∧
    secondOk trade {} { bFirst with order := [0, 1] } = false ∧ secondOk trade {} { bFirst with order := [1] } = false ∧
    secondOk trade { exact := [[⟨[(1, 1)], 0⟩]] } bFirst = false := by decide +kernel

/-- `t ≤ 3`, `-t ≤ -3`: held at 3. -/
def held (b : Rat) : Uniqueness := ex [⟨[(0, 1)], 3⟩, ⟨[(0, -1)], b⟩] [0] [3] [lf 0 [] [(0, 1)]] [lf 0 [] [(0, 1)]]
theorem pinned_rows : uniqueOk (held (-3)) = true ∧ verdictsOk (held (-3)) { pinned := [⟨0, 0, 1⟩] } = true ∧
    kinds (held (-3)) { pinned := [⟨0, 0, 1⟩] } = [.exchange] ∧ pinnedOk (held (-2)) ⟨0, 0, 1⟩ = false := by
  decide +kernel

/-- `u - w ≤ 0`, `w - u ≤ 0`, `u ≤ 1`: tied, and greatest only inside the S that ties them. -/
def tied : Uniqueness :=
  ex [⟨[(0, 1), (1, -1)], 0⟩, ⟨[(1, 1), (0, -1)], 0⟩, ⟨[(0, 1)], 1⟩] [0, 1] [1, 1] [lf 0 [] [(2, 1)], lf 1 [0] [(1, 1)]]
    [lf 0 [] [(2, 1)], lf 1 [] [(1, 1), (2, 1)]]
def ties : List Tie := [⟨0, 1, 0, 1⟩, ⟨1, 0, 1, 0⟩]
theorem tied_symmetric : uniqueOk tied = true ∧ verdictsOk tied { replaced := [[0, 1]], ties } = true ∧
    kinds tied { replaced := [[0, 1]], ties } = [.symmetric, .symmetric] ∧
    kinds tied { replaced := [[0, 1]] } = [.greatest, .greatest] ∧ tieOk tied ⟨0, 0, 0, 1⟩ = false ∧
    tieOk tied ⟨0, 1, 1, 0⟩ = false := by decide +kernel

/-- `kindOf_sound`'s hypotheses hold on the controls: every kind's statement, from the core's reply. -/
example : Kind.Holds box { replaced := [[0, 1]] } 0 .greatest := by
  have := kindOf_sound box box_greatest.1 box_greatest.2.1 (t := 0) (by decide)
  rwa [show kindOf box { replaced := [[0, 1]] } 0 = .greatest by decide +kernel] at this
example : Kind.Holds below { replaced := [[0]] } 0 .free := by
  have := kindOf_sound below below_free.1 below_free.2.1 (t := 0) (by decide)
  rwa [show kindOf below { replaced := [[0]] } 0 = .free by decide +kernel] at this
example : Kind.Holds trade { completed := [1, 0], seconds := [bFirst] } 0 .dependent := by
  have := kindOf_sound trade trade_dependent.1 trade_dependent.2.1 (t := 0) (by decide)
  rwa [show kindOf trade { completed := [1, 0], seconds := [bFirst] } 0 = .dependent by decide +kernel] at this
example : Kind.Holds chain {} 0 .max := by
  have := kindOf_sound chain chain_not_free.1 chain_not_free.2.2.2.2.1 (t := 0) (by decide)
  rwa [show kindOf chain {} 0 = .max by decide +kernel] at this
example : Kind.Holds (held (-3)) { pinned := [⟨0, 0, 1⟩] } 0 .exchange := by
  have := kindOf_sound (held (-3)) pinned_rows.1 pinned_rows.2.1 (t := 0) (by decide)
  rwa [show kindOf (held (-3)) { pinned := [⟨0, 0, 1⟩] } 0 = .exchange by decide +kernel] at this
example : Kind.Holds tied { replaced := [[0, 1]], ties } 0 .symmetric := by
  have := kindOf_sound tied tied_symmetric.1 tied_symmetric.2.1 (t := 0) (by decide)
  rwa [show kindOf tied { replaced := [[0, 1]], ties } 0 = .symmetric by decide +kernel] at this

end VerdictControls

end TensorEngine.Solver
