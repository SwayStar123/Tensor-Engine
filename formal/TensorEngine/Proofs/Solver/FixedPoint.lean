/- The previous-solve fixed point (`tensor_engine/frozen_reads.py`, `greatest`): what its checker certifies and the proof.

The final solve reads some scales (saturation divisors, trained stream reads) at the previous solve's value. The
formal build puts each read on a formal axis of its own: a read at `r^-t`, at most 1 for `t ≥ 0`, so a row's exponent
along `t` is how the row moves as that read falls. `signsOk` checks the sign table `greatest` asks for (`_monotone`):
rows and case splits get no looser as `t` grows, and each exact minimum whose pieces read `t` has pieces that only grow,
reads no other such minimum, and every other row has a nonnegative coefficient on it (no looser where it falls).
`lower_feasible` is the argument:
every point feasible at some `t ≥ 0`, with each such minimum lowered to its pieces' minimum at `t = 0`, is feasible at
`t = 0`. `containsOk` checks that every constraint of the final solve is a formal one at `t = 0` (`_at_one`, `_system`),
with each minimum the final solve has no variable for replaced by its first piece, which it checks is the least piece
at `t = 0`. The data and checker are `Core/Solver.lean`; the core runs them on a derivation (`Core/SolverData.lean`). -/
import TensorEngine.Proofs.Solver.Pruning

namespace TensorEngine.Solver

/-- The row's value. -/
def FRow.val (r : FRow) (κ x w t : ℕ → ℝ) : ℝ := evalR r.form x + evalR r.base w + evalR r.reads t + evalR r.kappa κ

/-- The formal system at reads `t`. -/
def FixedPoint.Feasible (c : FixedPoint) (κ w t x : ℕ → ℝ) : Prop :=
  (∀ r ∈ c.rows, r.val κ x w t ≤ 0) ∧ (∀ d ∈ c.splits, ∃ a ∈ d, a.val κ x w t ≤ 0) ∧
    ∀ m ∈ c.minima, (∀ q ∈ m.pieces, q.val κ x w t ≤ 0) ∧ ∃ q ∈ m.pieces, 0 ≤ q.val κ x w t

/-- The final solve's system (it reads no formal axis: evaluated at `t = 0`). -/
def FixedPoint.SolvedFeasible (c : FixedPoint) (κ w x : ℕ → ℝ) : Prop :=
  (∀ r ∈ c.solvedRows, r.1.val κ x w 0 ≤ 0) ∧ (∀ d ∈ c.solvedSplits, ∃ a ∈ d, a.val κ x w 0 ≤ 0)

/-- The largest of the values and 0. -/
def maxZero (l : List ℝ) : ℝ := l.foldr max 0

/-- `x` with each minimum lowered to its pieces' minimum at `t = 0` (kept where that is higher). -/
def FixedPoint.lower (c : FixedPoint) (κ w x : ℕ → ℝ) (i : ℕ) : ℝ :=
  match c.minima.find? (·.var == i) with
  | some m => x i - maxZero (m.pieces.map fun q => q.val κ x w 0)
  | none => x i


/-- What `fixedPointCheck` certifies: on every ray `w ≥ 0`, every point feasible for the formal system at some reads
`t ≥ 0` (each read at most 1), with each moving minimum lowered to its value at reads 1 (`lower`), meets every
constraint of the final solve; `lower` moves only those minima, and only down. -/
def FixedPoint.Sound (c : FixedPoint) : Prop :=
  ∀ κ w t x : ℕ → ℝ, (∀ a, 0 ≤ w a) → (∀ i, 0 ≤ t i) → c.Feasible κ w t x →
    c.SolvedFeasible κ w (c.lower κ w x) ∧ (∀ i, i ∉ c.vars → c.lower κ w x i = x i) ∧ ∀ i, c.lower κ w x i ≤ x i

/-! ### Soundness -/

lemma evalR_mono (f : Form) (x y : ℕ → ℝ) (h : ∀ e ∈ f, (e.2 : ℝ) * y e.1 ≤ e.2 * x e.1) :
    evalR f y ≤ evalR f x := by
  induction f with
  | nil => simp [evalR]
  | cons e f ih =>
    rw [evalR_cons, evalR_cons]
    exact add_le_add (h e List.mem_cons_self) (ih fun d hd => h d (List.mem_cons_of_mem e hd))

lemma evalR_zero (f : Form) : evalR f (fun _ => 0) = 0 := by simp [evalR]

lemma evalR_nonpos (f : Form) (x : ℕ → ℝ) (h : ∀ e ∈ f, (e.2 : ℝ) * x e.1 ≤ 0) : evalR f x ≤ 0 := by
  have := evalR_mono f (fun _ => 0) x fun e he => by simpa using h e he
  rwa [evalR_zero] at this

lemma evalR_smul (k : ℚ) (f : Form) (x : ℕ → ℝ) : evalR (smul k f) x = (k : ℝ) * evalR f x := evalR_scale k f x

lemma FRow.val_sub (a b : FRow) (k : ℚ) (κ x w t : ℕ → ℝ) :
    (a.sub k b).val κ x w t = a.val κ x w t - (k : ℝ) * b.val κ x w t := by
  simp only [FRow.val, FRow.sub, evalR_append, evalR_smul]
  push_cast
  ring

lemma FRow.val_neg (r : FRow) (κ x w t : ℕ → ℝ) : r.neg.val κ x w t = -r.val κ x w t := by
  simp only [FRow.val, FRow.neg, evalR_smul]
  push_cast
  ring

lemma FRow.val_t0 (r : FRow) (κ x w : ℕ → ℝ) :
    r.val κ x w 0 = evalR r.form x + evalR r.base w + evalR r.kappa κ := by
  have := evalR_zero r.reads
  simp only [FRow.val, Pi.zero_def] at *
  rw [this, add_zero]

/-- With nonnegative read exponents, a row is no higher at `t = 0` than at `t ≥ 0`. -/
lemma reads_nonneg_le (f : Form) (t : ℕ → ℝ) (ht : ∀ i, 0 ≤ t i) (h : f.all (fun e => decide (0 ≤ e.2)) = true) :
    evalR f (fun _ => 0) ≤ evalR f t :=
  evalR_mono f t _ fun e he => by
    have h0 : (0 : ℝ) ≤ e.2 := by exact_mod_cast of_decide_eq_true (List.all_eq_true.mp h e he)
    simpa using mul_nonneg h0 (ht e.1)

lemma reads_nonpos_ge (f : Form) (t : ℕ → ℝ) (ht : ∀ i, 0 ≤ t i) (h : f.all (fun e => decide (e.2 ≤ 0)) = true) :
    evalR f t ≤ evalR f (fun _ => 0) :=
  evalR_mono f _ t fun e he => by
    have h0 : (e.2 : ℝ) ≤ 0 := by exact_mod_cast of_decide_eq_true (List.all_eq_true.mp h e he)
    simpa using mul_nonpos_of_nonpos_of_nonneg h0 (ht e.1)

lemma le_maxZero (l : List ℝ) : ∀ v ∈ l, v ≤ maxZero l := by
  induction l with
  | nil => simp
  | cons a l ih =>
    intro v hv
    simp only [maxZero, List.foldr_cons] at *
    rcases List.mem_cons.mp hv with rfl | hv
    · exact le_max_left _ _
    · exact (ih v hv).trans (le_max_right _ _)

lemma maxZero_nonneg (l : List ℝ) : 0 ≤ maxZero l := by
  induction l with
  | nil => simp [maxZero]
  | cons a l ih => exact ih.trans (le_max_right _ _)

lemma maxZero_mem (l : List ℝ) : maxZero l = 0 ∨ maxZero l ∈ l := by
  induction l with
  | nil => simp [maxZero]
  | cons a l ih =>
    simp only [maxZero, List.foldr_cons] at *
    rcases le_total a (l.foldr max 0) with h | h
    · rw [max_eq_right h]
      rcases ih with h' | h'
      · exact Or.inl h'
      · exact Or.inr (List.mem_cons_of_mem a h')
    · rw [max_eq_left h]
      exact Or.inr List.mem_cons_self

lemma coeffOn_cons (e : ℕ × ℚ) (f : Form) (i : ℕ) :
    coeffOn (e :: f) i = (if e.1 = i then e.2 else 0) + coeffOn f i := by
  by_cases h : e.1 = i <;> simp [coeffOn, h]

/-- Moving only variable `j` moves the form by its coefficient there. -/
lemma evalR_shift (f : Form) (x y : ℕ → ℝ) (j : ℕ) (h : ∀ e ∈ f, e.1 = j ∨ y e.1 = x e.1) :
    evalR f y = evalR f x + (coeffOn f j : ℝ) * (y j - x j) := by
  induction f with
  | nil => simp [evalR, coeffOn]
  | cons e f ih =>
    rw [evalR_cons, evalR_cons, ih fun d hd => h d (List.mem_cons_of_mem e hd), coeffOn_cons]
    by_cases hj : e.1 = j
    · simp only [hj, ↓reduceIte]
      push_cast
      ring
    · rcases h e List.mem_cons_self with he | he
      · exact absurd he hj
      · rw [he]
        simp only [hj, ↓reduceIte]
        push_cast
        ring

section lower

variable (c : FixedPoint) (κ w x : ℕ → ℝ)

lemma lower_of_not_mem (i : ℕ) (hi : i ∉ c.vars) : c.lower κ w x i = x i := by
  unfold FixedPoint.lower
  rw [List.find?_eq_none.mpr]
  intro m hm h
  exact hi (List.mem_map.mpr ⟨m, hm, by simpa using h⟩)

lemma lower_of_mem (hnd : c.vars.Nodup) (m : Minimum) (hm : m ∈ c.minima) :
    c.lower κ w x m.var = x m.var - maxZero (m.pieces.map fun q => q.val κ x w 0) := by
  unfold FixedPoint.lower
  cases hf : c.minima.find? (·.var == m.var) with
  | none => exact absurd (List.find?_eq_none.mp hf m hm) (by simp)
  | some m' =>
    have hm' := List.mem_of_find?_eq_some hf
    have hv : m'.var = m.var := by simpa using List.find?_some hf
    rw [List.inj_on_of_nodup_map hnd hm' hm hv]

lemma lower_le (i : ℕ) : c.lower κ w x i ≤ x i := by
  unfold FixedPoint.lower
  split
  · linarith [maxZero_nonneg ((‹Minimum›).pieces.map fun q => q.val κ x w 0)]
  · exact le_rfl

end lower

/-- The fixed-point argument (`frozen_reads.greatest`): under the sign table, every point feasible at reads `t ≥ 0`
is feasible at `t = 0` once each moving minimum is lowered to its value there; only the minima move, and only down. -/
theorem lower_feasible (c : FixedPoint) (hs : signsOk c = true) (κ w t x : ℕ → ℝ) (ht : ∀ i, 0 ≤ t i)
    (hx : c.Feasible κ w t x) :
    c.Feasible κ w 0 (c.lower κ w x) ∧ (∀ i, i ∉ c.vars → c.lower κ w x i = x i) ∧
      ∀ i, c.lower κ w x i ≤ x i := by
  simp only [signsOk, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at hs
  obtain ⟨⟨⟨hnd, hrows⟩, hsplits⟩, hmins⟩ := hs
  obtain ⟨hxr, hxs, hxm⟩ := hx
  -- a tightening row is no higher at the lowered point and `t = 0`
  have tight : ∀ r, tightens c.vars r = true → r.val κ x w t ≤ 0 → r.val κ (c.lower κ w x) w 0 ≤ 0 := by
    intro r hr hv
    simp only [tightens, Bool.and_eq_true] at hr
    have hform : evalR r.form (c.lower κ w x) ≤ evalR r.form x := evalR_mono _ _ _ fun e he => by
      have h := List.all_eq_true.mp hr.2 e he
      by_cases hi : e.1 ∈ c.vars
      · have h0 : (0 : ℝ) ≤ e.2 := by
          exact_mod_cast of_decide_eq_true (by simpa [List.contains_iff_mem, hi] using h)
        exact mul_le_mul_of_nonneg_left (lower_le c κ w x e.1) h0
      · rw [lower_of_not_mem c κ w x e.1 hi]
    have hreads := reads_nonneg_le r.reads t ht hr.1
    rw [evalR_zero] at hreads
    rw [FRow.val_t0]
    simp only [FRow.val] at hv
    linarith
  refine ⟨⟨fun r hr => tight r (hrows r hr) (hxr r hr), fun d hd => ?_, fun m hm => ?_⟩,
    lower_of_not_mem c κ w x, lower_le c κ w x⟩
  · obtain ⟨a, ha, hv⟩ := hxs d hd
    exact ⟨a, ha, tight a (hsplits d hd a ha) hv⟩
  · obtain ⟨_, q₀, hq₀, hge⟩ := hxm m hm
    -- each piece row drops by the minimum's lowering
    have piece : ∀ q ∈ m.pieces, q.val κ (c.lower κ w x) w 0 =
        q.val κ x w 0 - maxZero (m.pieces.map fun q => q.val κ x w 0) := by
      intro q hq
      have hg := hmins m hm q hq
      simp only [grows, Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at hg
      have hshift := evalR_shift q.form x (c.lower κ w x) m.var fun e he => by
        rcases (Bool.or_eq_true _ _).mp (hg.1.2 e he) with h | h
        · exact Or.inl (by simpa using h)
        · exact Or.inr (lower_of_not_mem c κ w x e.1 (by simpa [List.contains_iff_mem] using h))
      rw [hg.2, lower_of_mem c κ w x hnd m hm] at hshift
      rw [FRow.val_t0, FRow.val_t0, hshift]
      push_cast
      ring
    refine ⟨fun q hq => ?_, ?_⟩
    · rw [piece q hq]
      linarith [le_maxZero _ _ (List.mem_map_of_mem (f := fun q => q.val κ x w 0) hq)]
    · have hq₀0 : 0 ≤ q₀.val κ x w 0 := by
        have hg := hmins m hm q₀ hq₀
        simp only [grows, Bool.and_eq_true] at hg
        have := reads_nonpos_ge q₀.reads t ht hg.1.1
        rw [evalR_zero] at this
        rw [FRow.val_t0]
        simp only [FRow.val] at hge
        linarith
      rcases maxZero_mem (m.pieces.map fun q => q.val κ x w 0) with h | h
      · exact ⟨q₀, hq₀, by rw [piece q₀ hq₀, h]; linarith⟩
      · obtain ⟨q, hq, hqv⟩ := List.mem_map.mp h
        exact ⟨q, hq, by rw [piece q hq, ← hqv]; simp⟩

lemma sameAt0_val (a b : FRow) (h : sameAt0 a b = true) (κ x w : ℕ → ℝ) : a.val κ x w 0 = b.val κ x w 0 := by
  simp only [sameAt0, Bool.and_eq_true, beq_iff_eq] at h
  have hv := FRow.val_sub a b 1 κ x w 0
  have h0 : (a.sub 1 b).val κ x w 0 = 0 := by
    rw [FRow.val_t0, ← evalR_clean, h.1.1, ← evalR_clean (a.sub 1 b).base, h.1.2,
      ← evalR_clean (a.sub 1 b).kappa, h.2]
    simp [evalR]
  push_cast at hv
  linarith

lemma nonpositive_val (bounds : List ℕ) (r : FRow) (h : nonpositive bounds r = true) (κ x w : ℕ → ℝ)
    (hw : ∀ a, 0 ≤ w a) (hx : ∀ i ∈ bounds, x i ≤ 0) : r.val κ x w 0 ≤ 0 := by
  simp only [nonpositive, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, decide_eq_true_eq,
    List.contains_iff_mem] at h
  rw [FRow.val_t0, ← evalR_clean r.form, ← evalR_clean r.base, ← evalR_clean r.kappa, h.2]
  have h1 := evalR_nonpos (clean r.form) x fun e he =>
    mul_nonpos_of_nonneg_of_nonpos (by exact_mod_cast (h.1.1 e he).1) (hx _ (h.1.1 e he).2)
  have h2 := evalR_nonpos (clean r.base) w fun e he =>
    mul_nonpos_of_nonpos_of_nonneg (by exact_mod_cast h.1.2 e he) (hw _)
  simp only [evalR_nil]
  linarith

/-- The containment (`_at_one`, `_system`): at a formal point at `t = 0`, every solved constraint holds. -/
theorem contains_sound (c : FixedPoint) (h : containsOk c = true) (κ w y : ℕ → ℝ) (hw : ∀ a, 0 ≤ w a)
    (hy : c.Feasible κ w 0 y) : c.SolvedFeasible κ w y := by
  simp only [containsOk, Bool.and_eq_true, List.all_eq_true] at h
  obtain ⟨⟨⟨hbounds, hsub⟩, hrows⟩, hsplits⟩ := h
  obtain ⟨hyr, hys, hym⟩ := hy
  have hb : ∀ i ∈ c.bounds, y i ≤ 0 := by
    intro i hi
    obtain ⟨r, hr, hs⟩ := List.any_eq_true.mp (hbounds i hi)
    have h1 := sameAt0_val _ _ hs κ y w
    have h2 := hyr r hr
    rw [h1, FRow.val_t0] at h2
    simpa [evalR] using h2
  -- a substituted minimum's first piece is 0 at `y`, so substituting it changes no value
  have hzero : ∀ m ∈ c.minima, m.substituted = true → ∀ q qs, m.pieces = q :: qs → q.val κ y w 0 = 0 := by
    intro m hm hm' q qs hp
    have hq := hsub m hm
    simp only [hm', Bool.not_true, Bool.false_or, hp, List.all_eq_true] at hq
    obtain ⟨hle, p, hp', hge⟩ := hym m hm
    rw [hp] at hle hp'
    apply le_antisymm (hle q List.mem_cons_self)
    rcases List.mem_cons.mp hp' with rfl | hp'
    · exact hge
    · have := nonpositive_val _ _ (hq p hp') κ y w hw hb
      rw [FRow.val_sub] at this
      push_cast at this
      linarith
  have hsubst : ∀ r, (c.substitute r).val κ y w 0 = r.val κ y w 0 := by
    intro r
    unfold FixedPoint.substitute
    suffices ∀ (ms : List Minimum), (∀ m ∈ ms, m ∈ c.minima) → ∀ acc : FRow,
        (ms.foldl (fun acc m => match m.substituted, m.pieces with
          | true, q :: _ => acc.sub (coeffOn r.form m.var) q
          | _, _ => acc) acc).val κ y w 0 = acc.val κ y w 0 from this c.minima (fun _ h => h) r
    intro ms
    induction ms with
    | nil => intros; rfl
    | cons m ms ih =>
      intro hms acc
      rw [List.foldl_cons, ih (fun m' h => hms m' (List.mem_cons_of_mem m h))]
      have hm := hms m List.mem_cons_self
      split
      · rename_i q qs hs hp
        rw [FRow.val_sub, hzero m hm hs q qs hp]
        ring
      · rfl
  have hformal : ∀ r ∈ c.formalRows, r.val κ y w 0 ≤ 0 := by
    intro r hr
    rcases List.mem_append.mp hr with hr | hr
    · exact hyr r hr
    · obtain ⟨m, hm, hq⟩ := List.mem_flatMap.mp hr
      exact (hym m hm).1 r hq
  refine ⟨fun s hs => ?_, fun d hd => ?_⟩
  · have h := hrows s hs
    cases hk : s.2 with
    | none =>
      rw [hk] at h
      exact nonpositive_val _ _ h κ y w hw hb
    | some k =>
      rw [hk] at h
      cases hr : c.formalRows[k]? with
      | none => simp [hr] at h
      | some r =>
        simp only [hr] at h
        rw [sameAt0_val _ _ h, hsubst]
        exact hformal r (List.mem_of_getElem? hr)
  · rcases (Bool.or_eq_true _ _).mp (hsplits d hd) with h | h
    · obtain ⟨a, ha, h⟩ := List.any_eq_true.mp h
      exact ⟨a, ha, nonpositive_val _ _ h κ y w hw hb⟩
    · obtain ⟨D, hD, h⟩ := List.any_eq_true.mp h
      -- the formal split's holding alternative is one of `d`'s
      obtain ⟨a, ha, hav⟩ : ∃ a ∈ D, a.val κ y w 0 ≤ 0 := by
        rcases List.mem_append.mp hD with hD | hD
        · exact hys D hD
        · obtain ⟨m, hm, rfl⟩ := List.mem_map.mp hD
          obtain ⟨_, q, hq, hge⟩ := hym m hm
          exact ⟨q.neg, List.mem_map_of_mem hq, by rw [FRow.val_neg]; linarith⟩
      obtain ⟨b, hb', hs⟩ := List.any_eq_true.mp (List.all_eq_true.mp h a ha)
      exact ⟨b, hb', by rw [sameAt0_val _ _ hs, hsubst]; exact hav⟩

theorem fixedPointCheck_sound (c : FixedPoint) (h : fixedPointCheck c = true) : c.Sound := by
  simp only [fixedPointCheck, Bool.and_eq_true] at h
  intro κ w t x hw ht hx
  obtain ⟨hy, hoff, hle⟩ := lower_feasible c h.1 κ w t x ht hx
  exact ⟨contains_sound c h.2 κ w _ hw hy, hoff, hle⟩

/-! ### Controls: the checker rejects a flipped sign -/

namespace Controls

/-- One moving minimum `M = min(s + D + t, s)` and rows `s ≤ 0`, `D ≤ 0`; the final solve reads `M` as its first
piece. -/
def fixedPointSmall : FixedPoint where
  names := ["M", "s", "D"]
  rows := [⟨[(1, 1)], [], [], []⟩, ⟨[(2, 1)], [], [], []⟩]
  splits := []
  minima := [⟨0, [⟨[(0, 1), (1, -1), (2, -1)], [], [(0, -1)], []⟩, ⟨[(0, 1), (1, -1)], [], [], []⟩], true⟩]
  bounds := [2]
  solvedRows := [(⟨[(1, 1)], [], [], []⟩, some 0)]
  solvedSplits := []

theorem accepts_fixed_point : fixedPointCheck fixedPointSmall = true := by decide +kernel

/-- The piece shrinks as the read falls: rejected. -/
theorem rejects_shrinking_piece : fixedPointCheck { fixedPointSmall with
    minima := [⟨0, [⟨[(0, 1), (1, -1), (2, -1)], [], [(0, 1)], []⟩, ⟨[(0, 1), (1, -1)], [], [], []⟩], true⟩] } =
    false := by decide +kernel

/-- A row loosens as the read falls: rejected. -/
theorem rejects_loosening_row :
    fixedPointCheck { fixedPointSmall with rows := [⟨[(1, 1)], [], [(0, -1)], []⟩, ⟨[(2, 1)], [], [], []⟩] } =
    false := by decide +kernel

end Controls

end TensorEngine.Solver
