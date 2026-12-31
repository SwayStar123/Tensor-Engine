/- A recipe demand bounds a minimum, with negative forward reads at exact scales. Its relaxation is
   necessary at every choice of capped scales; its entry checks exactly that minimum at the solved point. -/
import TensorEngine.Core.Divisor
import TensorEngine.Proofs.Core.Overlap
import TensorEngine.Proofs.Solver

namespace TensorEngine.Core.Cert

open TensorEngine.Solver TensorEngine.Rules

variable {c : Cert} {rs : List Replay} {s y : ℕ → ℝ} {own : Option Nat} {r : Row} {d : Demand}

def CappedScales (c : Cert) (s : ℕ → ℝ) : Prop :=
  ∀ v o, c.vars[v]? = some ("F", o) → s v ≤ 0

def CappedPoint (c : Cert) (y : ℕ → ℝ) : Prop :=
  ∀ v k o, c.vars[v]? = some (k, o) → capped k = true → y v ≤ 0

/-- On the cleaned form, read only the negative forward coefficients (other than `own`) at `s`. -/
noncomputable def readAt (c : Cert) (own : Option Nat) (s y : ℕ → ℝ) (r : Row) : ℝ :=
  ((clean r.form).map fun e => (e.2 : ℝ) * (if divisor c own e then s e.1 else y e.1)).sum

theorem readAt_split :
    readAt c own s y r = evalR (relax c own r).form y + evalR (divisors c own r) s := by
  unfold readAt relax divisors
  induction clean r.form with
  | nil => simp [evalR]
  | cons e f ih =>
    cases he : divisor c own e <;> simp [he, evalR] at ih ⊢ <;> linarith

def Meets (c : Cert) (s y : ℕ → ℝ) (d : Demand) : Prop :=
  min (readAt c d.own s y d.left - d.left.bound) (readAt c d.own s y d.right - d.right.bound) ≤ 0

theorem relax_implied (hs : CappedScales c s) (h : readAt c own s y r ≤ r.bound) :
    evalR (relax c own r).form y ≤ (relax c own r).bound := by
  rw [readAt_split] at h
  refine le_trans (le_add_of_nonneg_right ?_) h
  apply List.sum_nonneg
  intro z hz
  obtain ⟨⟨v, q⟩, hm, rfl⟩ := List.mem_map.mp hz
  have hd := (List.mem_filter.mp hm).2
  simp only [divisor, Bool.and_eq_true, decide_eq_true_eq, Option.any_eq_true, beq_iff_eq] at hd
  obtain ⟨⟨hq, _⟩, ⟨k, o⟩, hv, hk⟩ := hd
  change k = "F" at hk
  subst k
  exact mul_nonneg_of_nonpos_of_nonpos (by exact_mod_cast hq.le) (hs v o hv)

theorem sameRow_implied {t : Row} (h : sameRow r t = true) (ht : evalR t.form y ≤ t.bound) :
    evalR r.form y ≤ r.bound := by
  simp only [sameRow, Bool.and_eq_true, beq_iff_eq, List.isEmpty_iff] at h
  have he := evalR_clean (r.form ++ t.form.map fun e => (e.1, -e.2)) y
  rw [h.2, evalR_nil, evalR_append, evalR_neg] at he
  rw [h.1]
  linarith

theorem belowOther_implied {t : Row} (hy : CappedPoint c y) (h : belowOther c r t = true)
    (ht : evalR t.form y ≤ t.bound) : evalR r.form y ≤ r.bound := by
  simp only [belowOther, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
  have hb : (t.bound : ℝ) ≤ r.bound := by exact_mod_cast h.1
  have he : evalR (clean (r.form ++ t.form.map fun e => (e.1, -e.2))) y ≤ 0 := by
    rw [← neg_nonneg, ← evalR_neg]
    apply List.sum_nonneg
    intro z hz
    obtain ⟨entry, hm0, rfl⟩ := List.mem_map.mp hz
    obtain ⟨⟨v, q⟩, hm, he⟩ := List.mem_map.mp hm0
    cases he
    obtain ⟨hq, hv⟩ := h.2 _ hm
    simp only [Option.any_eq_true] at hv
    obtain ⟨⟨k, o⟩, hv, hc⟩ := hv
    exact mul_nonneg_of_nonpos_of_nonpos (by simpa using hq) (hy v k o hv hc)
  rw [evalR_clean, evalR_append, evalR_neg] at he
  linarith

theorem matches_implied (hs : CappedScales c s) (hy : CappedPoint c y)
    (hd : Meets c s y d) (h : matchesDemand c r d = true) : evalR r.form y ≤ r.bound := by
  simp only [matchesDemand, Bool.or_eq_true, Bool.and_eq_true] at h
  simp only [Meets, min_le_iff, sub_nonpos] at hd
  rcases h with ⟨he, hb⟩ | ⟨he, hb⟩
  · apply sameRow_implied he
    exact hd.elim (relax_implied hs) fun h => belowOther_implied hy hb (relax_implied hs h)
  · apply sameRow_implied he
    exact hd.elim (fun h => belowOther_implied hy hb (relax_implied hs h)) (relax_implied hs)

/-- Only calls read by a recipe slot constrain a competing point, and only their facts (`Demand.fact`; the others the
    solved point alone meets); `desired` holds of each lazy of an op whose lazies are all covered. -/
structure Satisfies (lower : Lower) (lazyRead : LazyRead) (c : Cert) (rs : List Replay) (s y : ℕ → ℝ) : Prop where
  caps : CappedPoint c y
  calls : ∀ i kind o, c.vars[i]? = some (kind, o) → capped kind = true →
    ∀ j g, c.ops[j]? = some g → ownedBy c g i = true →
    ∀ ch ∈ callChannels kind, ∀ k ∈ recipeCalls c kind j ch,
    ∀ d, .ok d ∈ demands lower c rs i kind k → d.fact = true → Meets c s y d
  desired : "non_lazy" ∈ (Protocol.str c.assume "ds" "-").splitOn "|" →
    ∀ j g ls, c.ops[j]? = some g → g.stream.isNone = true →
    lazyRead () j g = .ok ls → (∀ l ∈ ls, uncovered c rs g l = none) → ∀ l ∈ ls,
    ∀ alts, some alts ∈ lazyRows c g l → alts ≠ [] →
      ∃ choice ∈ alts, ∀ t ∈ choice, evalR t.form y ≤ t.bound

variable {lower : Lower} {lazyRead : LazyRead} {read : Read}

theorem candidate_meets (hy : Satisfies lower lazyRead c rs s y) {k : Nat}
    (h : .ok d ∈ candidates lower c rs own k) (hf : d.fact = true) : Meets c s y d := by
  obtain ⟨i, _, hi⟩ := List.mem_flatMap.mp h
  split at hi
  · rename_i kind hf
    simp only [feeds, bind, Option.bind_eq_some_iff, guard, Option.pure_def] at hf
    obtain ⟨⟨knd, o⟩, hv, call, hk, g, hg, u, hu, he⟩ := hf
    cases he
    split at hu
    · rename_i hh
      simp only [Bool.and_eq_true, List.any_eq_true] at hh
      obtain ⟨⟨hc, ho⟩, ch, hch, hr⟩ := hh
      exact hy.calls i knd o hv hc call.op g hg ho ch hch k
        (List.mem_filter.mpr ⟨List.mem_range.mpr (Array.getElem?_eq_some_iff.mp hk).1, hr⟩) d hi hf
    · cases hu
  · simp at hi

/-- An attained kind's call whose upper claims are not shown attained is refused when either replay has a term in the
    kind's channels, own or emitted: the lower one (`termReplay`) or the ordinary one. -/
theorem demands_refused {i k : Nat} {kind : String} {rp : Replayed} {why : String}
    (hl : kind.startsWith "A" = true) (ht : termReplay lower c rs kind k = .ok rp) (hu : rp.upperOn = .error why)
    (hterm : inChannels (channelsOf kind) rp ≠ [] ∨
      ∀ u, rs.getD k (.error (.other s!"no call {k}")) = .ok u → inChannels (channelsOf kind) u ≠ []) :
    ∃ e, .error e ∈ demands lower c rs i kind k := by
  have hn : unprojected kind (rs.getD k (.error (.other s!"no call {k}"))) rp = false := by
    unfold unprojected
    rcases hterm with h | h
    · simp [List.isEmpty_iff, h]
    · cases hr : rs.getD k (.error (.other s!"no call {k}")) with
      | error => simp [Except.toOption]
      | ok u => simp [Except.toOption, List.isEmpty_iff, h u hr]
  unfold demands
  dsimp only
  split_ifs
  all_goals try exact ⟨_, List.mem_singleton_self _⟩
  all_goals
    split
    · exact ⟨_, List.mem_singleton_self _⟩
    refine ⟨.other s!"call {k}: {why}", List.mem_append_left _ ?_⟩
    rw [ht]
    simp only [hl, hu, hn]
    exact List.mem_singleton_self _

theorem matching_implied (hs : CappedScales c s) (hy : Satisfies lower lazyRead c rs s y) {calls : List Nat}
    (h : matching lower c rs r own calls = .ok read) : evalR r.form y ≤ r.bound := by
  unfold matching at h
  dsimp only at h
  split at h
  · rename_i k d hf
    have hm := List.find?_some hf
    have ht := List.mem_of_find?_eq_some hf
    obtain ⟨j, _, hj⟩ := List.mem_flatMap.mp ht
    obtain ⟨out, ho, he⟩ := List.mem_map.mp hj
    cases he
    simp only [Bool.and_eq_true] at hm
    exact matches_implied hs hy.caps (candidate_meets hy ho hm.1.1) hm.2
  · split at h <;> cases h

theorem rowCheck_implied (hs : CappedScales c s) (hy : Satisfies lower lazyRead c rs s y) {w : Why}
    (h : rowCheck lower lazyRead c rs r w = .ok read) : evalR r.form y ≤ r.bound := by
  cases w with
  | require => exact matching_implied hs hy h
  | rule =>
    simp only [rowCheck, bind, Except.bind] at h
    split at h
    · split at h
      · cases h
      · exact matching_implied hs hy h
    · cases h
  | none => cases h
  | bound i =>
    simp only [rowCheck, bind, Except.bind] at h
    split at h
    · rename_i kind o hv
      split at h
      · cases h
      · rename_i hc
        split at h
        · rename_i hr
          apply sameRow_implied hr
          simpa [evalR] using hy.caps i kind o hv (by simpa using hc)
        · cases h
    · cases h
  | desideratum f =>
    simp only [rowCheck, lazyCheck, bind, Except.bind] at h
    split at h
    · cases h
    rename_i enabled
    split at h
    · cases h
    rename_i hf
    have eq : f = "non_lazy" := by simpa using hf
    subst f
    split at h
    · rename_i j g l found
      simp only [lazyCovers, bind, Except.bind] at h
      split at h
      · cases h
      rename_i hu
      obtain ⟨⟨i, a, ls⟩, hm, he⟩ := List.exists_of_findSome?_eq_some found
      obtain ⟨v, _, hv⟩ := List.mem_filterMap.mp hm
      obtain ⟨g', hg, ha⟩ := Option.map_eq_some_iff.mp hv
      cases ha
      dsimp only at he
      cases hl : lazyRead () i a with
      | error => simp [hl, Except.toOption] at he
      | ok ls' =>
        simp only [hl, Except.toOption, Option.bind_some] at he
        obtain ⟨l', hl', he⟩ := List.exists_of_findSome?_eq_some he
        split at he
        · rename_i ht
          simp only [Option.some.injEq, Prod.mk.injEq] at he
          obtain ⟨rfl, rfl, rfl, rfl⟩ := he
          have hcov := List.findSome?_eq_none_iff.mp (Option.eq_none_iff_forall_ne_some.mpr hu)
          obtain ⟨alt, halt, ha⟩ := List.any_eq_true.mp ht
          split at ha
          · rename_i t
            have hempty : a.stream.isNone = true := by
              have h1 := hcov l' hl'
              unfold uncovered at h1
              split at h1
              · cases h1
              · simpa using (by assumption : ¬(!a.stream.isNone) = true)
            obtain ⟨z, hz, hle⟩ := hy.desired (by simpa using enabled) i a ls' hg hempty hl hcov l' hl'
              _ halt (by simp)
            rw [List.mem_singleton.mp hz] at hle
            obtain ⟨r', hr, hs⟩ := List.any_eq_true.mp ha
            exact sameRow_implied hs (hle r' hr)
          · cases ha
        · cases he
    · cases h

/-! ### Lazy reads that agree at every op -/

section Congr

variable {a b : LazyRead} (hab : ∀ j g, c.ops[j]? = some g → a () j g = b () j g)
include hab

/-- `lazyCheck` reads its lazy read only at the certificate's ops. -/
theorem lazyCheck_congr {f : String} : lazyCheck a c rs r f = lazyCheck b c rs r f := by
  have h : ((List.range c.ops.length).filterMap fun j => (c.ops[j]?).map fun g => (j, g, a () j g)) =
      (List.range c.ops.length).filterMap fun j => (c.ops[j]?).map fun g => (j, g, b () j g) := by
    congr 1
    funext j
    cases hg : c.ops[j]? with
    | none => rfl
    | some g => simp [hab j g hg]
  simp only [lazyCheck, h]

theorem rowCheck_congr {lower : Lower} {w : Why} : rowCheck lower a c rs r w = rowCheck lower b c rs r w := by
  cases w <;> simp only [rowCheck, lazyCheck_congr hab]

theorem unions_congr : unions a c rs = unions b c rs := by
  unfold unions
  split
  · rfl
  · dsimp only
    congr 1
    funext j
    cases hg : c.ops[j]? with
    | none => rfl
    | some g => simp only [hab j g hg]

theorem splits_congr : splits a c rs = splits b c rs := by
  simp only [splits, matched, unions_congr hab]

end Congr

/-! ### Forward values -/

/-- The selected average's value input is known at the replay peak and appears in
    the terms, so `ScaleAt.op.inputs` supplies its own recursive attainment proof. -/
def ValueAtPeak (c : Cert) (j : ℕ) (g : GOp) (terms : List (Row × Row))
    (x : ℕ → ℚ) (kn : ℕ → Bool) (q : ℚ) : Prop :=
  c.divisorAverage j = some true ∧ (c.cut g.out).split = false ∧ (g.node c).zero = false ∧
  ∃ v, g.overlap.valueInput g.ins = some v ∧ ∃ p ∈ terms, ∃ e ∈ p.1.form ++ p.2.form,
    c.vars[e.1]? = some ("F", v) ∧ kn e.1 = true ∧ x e.1 = q

mutual
/-- The greatest of the recipe forward terms that read known scales only (`kn`). Every known forward variable used has
    its derivation for its owner; an unknown one is read, with a nonnegative coefficient, at a bound on its scale
    (`UpperAt`), so a term reading one is at most the greatest; all other coefficients come from the solved point.
    Terms read without the divisor premise (`decided`) peak at the exact forms' scale or a two-sided average's attained values (`exactScale`). -/
inductive ScaleAt (c : Cert) (rs : List Replay) (ex : List (String × Exact)) : String → ℚ → Prop where
  | op (j : ℕ) (g : GOp) (decided : Bool) (terms : List (Row × Row)) (x : ℕ → ℚ) (kn : ℕ → Bool) (q : ℚ)
      (hg : c.ops[j]? = some g) (ht : forwardTerms c rs j g decided = .ok terms)
      (inputs : ∀ p ∈ terms, ∀ e ∈ p.1.form ++ p.2.form, ∀ t,
        c.vars[e.1]? = some ("F", t) → kn e.1 = true → ScaleAt c rs ex t (x e.1))
      (unknownSign : ∀ p ∈ terms, ∀ e ∈ p.1.form ++ p.2.form, ∀ t,
        c.vars[e.1]? = some ("F", t) → kn e.1 = false → 0 ≤ e.2)
      (unknownUpper : ∀ p ∈ terms, ∀ e ∈ p.1.form ++ p.2.form, ∀ t,
        c.vars[e.1]? = some ("F", t) → kn e.1 = false → UpperAt c rs ex t (x e.1))
      (others : ∀ i, (∀ t, c.vars[i]? ≠ some ("F", t)) → x i = c.lp.at i)
      (attains : ∃ p ∈ terms, (∀ e ∈ p.1.form ++ p.2.form, kn e.1 = true) ∧ valueAt x p = q)
      (bounds : ∀ p ∈ terms, valueAt x p ≤ q)
      (exact : decided = true → (∃ forms ps, ex.lookup g.out = some (.ok (some (forms, ps))) ∧
        formsValue c forms = some q) ∨ ValueAtPeak c j g terms x kn q) :
      ScaleAt c rs ex g.out q

/-- `u` bounds op output `t`'s scale: its exact scale, or the greatest of its forward terms read without the divisor
    premise, each forward variable at its derivation (`kn`) or, with a nonnegative coefficient, at a bound. -/
inductive UpperAt (c : Cert) (rs : List Replay) (ex : List (String × Exact)) : String → ℚ → Prop where
  | known (t : String) (q : ℚ) (h : ScaleAt c rs ex t q) : UpperAt c rs ex t q
  | op (j : ℕ) (g : GOp) (terms : List (Row × Row)) (x : ℕ → ℚ) (kn : ℕ → Bool) (u : ℚ) (hg : c.ops[j]? = some g)
      (ht : forwardTerms c rs j g true = .ok terms)
      (inputs : ∀ p ∈ terms, ∀ e ∈ p.1.form ++ p.2.form, ∀ t,
        c.vars[e.1]? = some ("F", t) → kn e.1 = true → ScaleAt c rs ex t (x e.1))
      (unknownSign : ∀ p ∈ terms, ∀ e ∈ p.1.form ++ p.2.form, ∀ t,
        c.vars[e.1]? = some ("F", t) → kn e.1 = false → 0 ≤ e.2)
      (unknownUpper : ∀ p ∈ terms, ∀ e ∈ p.1.form ++ p.2.form, ∀ t,
        c.vars[e.1]? = some ("F", t) → kn e.1 = false → UpperAt c rs ex t (x e.1))
      (others : ∀ i, (∀ t, c.vars[i]? ≠ some ("F", t)) → x i = c.lp.at i)
      (attains : ∃ p ∈ terms, valueAt x p = u) (bounds : ∀ p ∈ terms, valueAt x p ≤ u) :
      UpperAt c rs ex g.out u
end

variable {ex : List (String × Exact)} {ss : Scales} {ups : Uppers} {q : ℚ} {t : String}

theorem checked_scale {f : Form} (h : checkReads c ss f = .ok ()) {e : ℕ × ℚ}
    (he : e ∈ f) (ht : c.vars[e.1]? = some ("F", t)) : ss.lookup t = some (.ok (scalePoint c ss e.1)) := by
  unfold checkReads at h
  split at h
  · cases h
  · rename_i hn
    have := List.findSome?_eq_none_iff.mp hn e he
    simp only [scalePoint, scaleRead, ht] at this ⊢
    cases hs : ss.lookup t with
    | none => simp [hs] at this
    | some a => cases a <;> simp [hs, Except.toOption] at this ⊢

theorem checked_known {f : Form} (h : checkReads c ss f = .ok ()) {e : ℕ × ℚ} (he : e ∈ f) :
    known c ss e.1 = true := by
  unfold checkReads at h
  split at h
  · cases h
  · rename_i hn
    have := List.findSome?_eq_none_iff.mp hn e he
    unfold known
    cases hs : scaleRead c ss e.1 with
    | error => simp [hs] at this
    | ok => simp [Except.toOption]

theorem known_lookup {v : ℕ} (hk : known c ss v = true) (ht : c.vars[v]? = some ("F", t)) :
    ss.lookup t = some (.ok (scalePoint c ss v)) := by
  simp only [known, scalePoint, scaleRead, ht] at hk ⊢
  cases hs : ss.lookup t with
  | none => simp [hs, Except.toOption] at hk
  | some a => cases a <;> simp [hs, Except.toOption] at hk ⊢

theorem upperPoint_known {v : ℕ} (hk : known c ss v = true) : upperPoint c ss ups v = scalePoint c ss v := by
  simp only [known, upperPoint, upperRead, scalePoint] at hk ⊢
  cases hs : scaleRead c ss v <;> simp [hs, Except.toOption] at hk ⊢

theorem known_other {v : ℕ} (hv : ∀ t, c.vars[v]? ≠ some ("F", t)) :
    known c ss v = true ∧ upperPoint c ss ups v = c.lp.at v := by
  have h : scaleRead c ss v = .ok (c.lp.at v) := by
    unfold scaleRead
    split
    · rename_i t ht
      exact absurd ht (hv t)
    · rfl
  simp [known, upperPoint, upperRead, h, Except.toOption]

/-- A monotone term reads an unknown scale with a nonnegative coefficient, at its bound in `ups`. -/
theorem monotone_unknown {p : Row × Row} (hm : monotone c ss ups p = true) {e : ℕ × ℚ}
    (he : e ∈ p.1.form ++ p.2.form) (hv : c.vars[e.1]? = some ("F", t)) (hk : known c ss e.1 = false) :
    0 ≤ e.2 ∧ ups.lookup t = some (upperPoint c ss ups e.1) := by
  have h := List.all_eq_true.mp hm e he
  have hr : upperRead c ss ups e.1 = ups.lookup t := by
    simp only [known] at hk
    simp only [upperRead, hv]
    cases hs : scaleRead c ss e.1 <;> simp_all [Except.toOption]
  simp only [hk, Bool.false_or, Bool.and_eq_true, decide_eq_true_eq, Option.isSome_iff_exists] at h
  obtain ⟨⟨u, hu⟩, hs⟩ := h
  refine ⟨hs, ?_⟩
  rw [← hr, upperPoint, hu]
  rfl

theorem valueAt_congr {x z : ℕ → ℚ} {p : Row × Row} (h : ∀ e ∈ p.1.form ++ p.2.form, x e.1 = z e.1) :
    valueAt x p = valueAt z p := by
  have hf : ∀ f : Form, (∀ e ∈ f, x e.1 = z e.1) → Solver.eval f x = Solver.eval f z := fun f hf => by
    unfold Solver.eval
    congr 1
    exact List.map_congr_left fun e he => by rw [hf e he]
  unfold valueAt residual
  rw [hf _ fun e he => h e (List.mem_append_left _ he), hf _ fun e he => h e (List.mem_append_right _ he)]

/-- What a computed forward value shows: the greatest of the terms reading known scales is attained by one; each other
    term is monotone and at most it at the upper point. -/
def TermsSpec (c : Cert) (ss : Scales) (ups : Uppers) (terms : List (Row × Row)) (q : ℚ) : Prop :=
  (∃ p ∈ terms, knownTerm c ss p = true ∧ valueAt (scalePoint c ss) p = q) ∧
    (∀ p ∈ terms, knownTerm c ss p = true → valueAt (scalePoint c ss) p ≤ q) ∧
    ∀ p ∈ terms, knownTerm c ss p = false → monotone c ss ups p = true ∧ valueAt (upperPoint c ss ups) p ≤ q

private theorem termsValue_max {j : ℕ} {g : GOp} {b : Bool} (h : termsValue c rs ss ups j g b = .ok q) :
    ∃ terms, forwardTerms c rs j g b = .ok terms ∧ TermsSpec c ss ups terms q := by
  simp only [termsValue, termsPeak, bind, Except.bind] at h
  split at h
  · cases h
  rename_i terms ht
  refine ⟨terms, ht, ?_⟩
  split at h
  rotate_left
  · split at h <;> cases h
  split at h
  · cases h
  cases h
  rename_i hm hu
  obtain ⟨ha, hb⟩ := List.max?_eq_some_iff.mp hm
  obtain ⟨p, hp, hv⟩ := List.mem_map.mp ha
  refine ⟨⟨p, (List.mem_filter.mp hp).1, (List.mem_filter.mp hp).2, hv⟩,
    fun p hp hk => hb _ (List.mem_map.mpr ⟨p, List.mem_filter.mpr ⟨hp, hk⟩, rfl⟩), fun p hp hk => ?_⟩
  by_contra hn
  have hin : p ∈ terms.filter fun p => !monotone c ss ups p || decide (q < valueAt (upperPoint c ss ups) p) := by
    refine List.mem_filter.mpr ⟨hp, ?_⟩
    by_cases hmo : monotone c ss ups p = true
    · have : q < valueAt (upperPoint c ss ups) p := lt_of_not_ge fun hle => hn ⟨hmo, hle⟩
      simp [this]
    · simp [hmo]
  have hall : knownTerm c ss p = true := List.all_eq_true.mpr fun e he =>
    checked_known hu (List.mem_flatMap.mpr ⟨p, hin, he⟩)
  rw [hall] at hk
  cases hk

/-- The form branch peaks at the largest exact form at `x*`. Attainment of those forms
    is `Cert.exactOf`'s trust, not proved here. -/
private theorem formScale_attained {j : ℕ} {g : GOp} {ps : List String}
    (h : formScale c rs ex ss ups j g = some (q, ps)) :
    (∃ forms, ex.lookup g.out = some (.ok (some (forms, ps))) ∧ formsValue c forms = some q) ∧
      termsValue c rs ss ups j g true = .ok q := by
  simp only [formScale, bind, Option.bind] at h
  split at h
  · rename_i forms ps' hl
    cases hf : formsValue c forms with
    | none => simp [hf] at h
    | some e =>
      cases ht : termsValue c rs ss ups j g true with
      | error => simp [hf, ht, Except.toOption] at h
      | ok q' =>
        by_cases hq : q' = e
        · subst hq
          simp [hf, ht, Except.toOption, guard, pure] at h
          obtain ⟨rfl, rfl⟩ := h
          exact ⟨⟨forms, hl, hf⟩, rfl⟩
        · simp [hf, ht, Except.toOption, hq, guard] at h
  · cases h

/-- Exact peak witnesses for the checker's divisor decision. A point-only average
    takes no extra premises: its input scale's own checks remain in the derivation. -/
theorem exactScale_attained {j : ℕ} {g : GOp} {ps : List String}
    (h : exactScale c rs ex ss ups j g = some (q, ps)) :
    termsValue c rs ss ups j g true = .ok q ∧
    ∀ terms, forwardTerms c rs j g true = .ok terms →
      (∃ forms, ex.lookup g.out = some (.ok (some (forms, ps))) ∧ formsValue c forms = some q) ∨
      (ps = [] ∧ ValueAtPeak c j g terms (upperPoint c ss ups) (known c ss) q) := by
  cases hf : formScale c rs ex ss ups j g with
  | some z =>
    have he : z = (q, ps) := by simpa [exactScale, hf] using h
    subst z
    obtain ⟨hl, ht⟩ := formScale_attained hf
    exact ⟨ht, fun _ _ => .inl hl⟩
  | none =>
    have ha : averageScale c rs ss ups j g = some (q, ps) := by simpa [exactScale, hf] using h
    simp only [averageScale, bind, Option.bind_eq_some_iff, guard, pure, Option.some.injEq, Prod.mk.injEq] at ha
    obtain ⟨v, hv, _, hg, terms, ht, _, hm, q', hq, _, ha, rfl, rfl⟩ := ha
    split at hg <;> try contradiction
    rename_i hcond
    split at hm <;> try contradiction
    rename_i hval
    split at ha <;> try contradiction
    rename_i hread
    simp only [Bool.and_eq_true, beq_iff_eq, Bool.not_eq_true', and_assoc, List.any_eq_true] at hcond hval hread
    obtain ⟨p, hp, e, he, hi⟩ := hval
    have hq' : termsValue c rs ss ups j g true = .ok q' := by
      cases he : forwardTerms c rs j g true with
      | error => simp [he, Except.toOption] at ht
      | ok ts =>
        simp only [he, Except.toOption, Option.some.injEq] at ht
        subst ts
        simp only [termsValue, he, bind, Except.bind]
        cases hu : termsPeak c ss ups g terms <;> simp [hu, Except.toOption] at hq
        simp [hq]
    refine ⟨hq', fun ts hs => .inr ⟨rfl, hcond.1, hcond.2.1, hcond.2.2, v, hv, ?_⟩⟩
    rw [hs] at ht
    cases ht
    obtain ⟨qv, hss, heq⟩ := Option.bind_eq_some_iff.mp hread
    cases qv with
    | error => contradiction
    | ok qv =>
      cases heq
      have hk : known c ss e.1 = true := by simp [known, scaleRead, hi, hss, Except.toOption]
      refine ⟨p, hp, e, he, hi, hk, ?_⟩
      rw [upperPoint_known hk]
      simp [scalePoint, scaleRead, hi, hss, Except.toOption]

private theorem scaleOf_max {j : ℕ} {g : GOp} (h : scaleOf c rs ex ss ups j g = .ok q) :
    ∃ b terms, forwardTerms c rs j g b = .ok terms ∧ TermsSpec c ss ups terms q ∧
      (b = true → (∃ forms ps, ex.lookup g.out = some (.ok (some (forms, ps))) ∧ formsValue c forms = some q) ∨
        ValueAtPeak c j g terms (upperPoint c ss ups) (known c ss) q) := by
  simp only [scaleOf] at h
  split at h
  · rename_i q' ps he
    cases h
    obtain ⟨ht, hw⟩ := exactScale_attained he
    obtain ⟨terms, h1, h2⟩ := termsValue_max ht
    refine ⟨true, terms, h1, h2, fun _ => ?_⟩
    rcases hw terms h1 with ⟨forms, hl, hf⟩ | ⟨_, hvalue⟩
    · exact .inl ⟨forms, ps, hl, hf⟩
    · exact .inr hvalue
  · obtain ⟨terms, h1, h2⟩ := termsValue_max h
    exact ⟨false, terms, h1, h2, by simp⟩

/-- The computed scales and bounds so far are shown. -/
def Shown (c : Cert) (rs : List Replay) (ex : List (String × Exact)) (acc : Scales × Uppers) : Prop :=
  (∀ t q, acc.1.lookup t = some (.ok q) → ScaleAt c rs ex t q) ∧ ∀ t u, acc.2.lookup t = some u → UpperAt c rs ex t u

theorem scaleOf_sound {j : ℕ} {g : GOp} (hg : c.ops[j]? = some g) (ih : Shown c rs ex (ss, ups))
    (h : scaleOf c rs ex ss ups j g = .ok q) : ScaleAt c rs ex g.out q := by
  obtain ⟨b, terms, ht, ⟨⟨p, hp, hk, hv⟩, hb, hu⟩, hx⟩ := scaleOf_max h
  have hkp : ∀ p, knownTerm c ss p = true → valueAt (upperPoint c ss ups) p = valueAt (scalePoint c ss) p :=
    fun p hk => valueAt_congr fun e he => upperPoint_known (List.all_eq_true.mp hk e he)
  have hm : ∀ p ∈ terms, ∀ e ∈ p.1.form ++ p.2.form, ∀ t, c.vars[e.1]? = some ("F", t) →
      known c ss e.1 = false → 0 ≤ e.2 ∧ ups.lookup t = some (upperPoint c ss ups e.1) := by
    intro p hp e he t hv hk
    have hnot : knownTerm c ss p = false := by
      cases hkt : knownTerm c ss p
      · rfl
      · simp [List.all_eq_true.mp hkt e he] at hk
    exact monotone_unknown (hu p hp hnot).1 he hv hk
  refine .op j g b terms (upperPoint c ss ups) (known c ss) q hg ht ?_
    (fun p hp e he t hv hk => (hm p hp e he t hv hk).1) (fun p hp e he t hv hk => ih.2 t _ (hm p hp e he t hv hk).2)
    (fun i hi => (known_other hi).2) ⟨p, hp, List.all_eq_true.mp hk, ?_⟩ ?_ hx
  · intro p _ e _ t hv hk
    rw [upperPoint_known hk]
    exact ih.1 _ _ (known_lookup hk hv)
  · rw [hkp p hk, hv]
  · intro p hp
    cases hkt : knownTerm c ss p
    · exact (hu p hp hkt).2
    · rw [hkp p hkt]
      exact hb p hp hkt

theorem upperOf_sound {j : ℕ} {g : GOp} {u : ℚ} (hg : c.ops[j]? = some g) (ih : Shown c rs ex (ss, ups))
    (h : upperOf c rs ss ups j g = some u) : UpperAt c rs ex g.out u := by
  simp only [upperOf, bind, Option.bind_eq_some_iff] at h
  obtain ⟨terms, ht, hrest⟩ := h
  have ht : forwardTerms c rs j g true = .ok terms := by
    cases hf : forwardTerms c rs j g true <;> simp [hf, Except.toOption] at ht
    exact congrArg _ ht
  by_cases hall : terms.all (monotone c ss ups) = true
  · simp only [hall, guard, ite_true] at hrest
    have hmo := fun p hp => List.all_eq_true.mp hall p hp
    obtain ⟨ha, hb⟩ := List.max?_eq_some_iff.mp (by simpa using hrest)
    refine .op j g terms (upperPoint c ss ups) (known c ss) u hg ht ?_
      (fun p hp e he t hv hk => (monotone_unknown (hmo p hp) he hv hk).1)
      (fun p hp e he t hv hk => ih.2 t _ (monotone_unknown (hmo p hp) he hv hk).2)
      (fun i hi => (known_other hi).2) (List.mem_map.mp ha |>.imp fun p hp => hp)
      (fun p hp => hb _ (List.mem_map.mpr ⟨p, hp, rfl⟩))
    intro p _ e _ t hv hk
    rw [upperPoint_known hk]
    exact ih.1 _ _ (known_lookup hk hv)
  · simp [hall, guard] at hrest

theorem scalesUppers_shown : Shown c rs ex (scalesUppers c rs ex) := by
  unfold scalesUppers
  refine List.foldlRecOn (motive := Shown c rs ex) _ _ ⟨by simp, by simp⟩ ?_
  intro acc hs j _
  unfold scaleStep
  cases hg : c.ops[j]? with
  | none => exact hs
  | some g =>
    obtain ⟨ss, ups⟩ := acc
    refine ⟨fun t q h => ?_, fun t u h => ?_⟩
    · simp only [List.lookup_append] at h
      cases hl : ss.lookup t with
      | some a => exact hs.1 t q (by simpa [hl] using h)
      | none =>
        simp only [hl, Option.none_or, List.lookup_cons, List.lookup_nil] at h
        split at h
        · rename_i eq
          rw [beq_iff_eq] at eq
          subst t
          exact scaleOf_sound hg hs (Option.some.inj h)
        · cases h
    · dsimp only at h
      rw [List.lookup_append] at h
      cases hl : ups.lookup t with
      | some a => exact hs.2 t u (by simpa [hl] using h)
      | none =>
        rw [hl, Option.none_or] at h
        cases hq : scaleOf c rs ex ss ups j g with
        | ok q =>
          have hor : (some q <|> upperOf c rs ss ups j g) = some q := rfl
          simp only [hq, Except.toOption, hor, Option.toList_some, List.map_cons, List.map_nil,
            List.lookup_cons, List.lookup_nil] at h
          split at h
          · rename_i eq
            rw [beq_iff_eq] at eq
            subst t
            cases h
            exact .known _ _ (scaleOf_sound hg hs hq)
          · cases h
        | error =>
          simp only [hq, Except.toOption] at h
          cases hu : upperOf c rs ss ups j g with
          | none => simp [hu] at h
          | some v =>
            replace h : List.lookup t [(g.out, v)] = some u := by
              simpa [hu, HOrElse.hOrElse, OrElse.orElse, Option.orElse] using h
            simp only [List.lookup_cons, List.lookup_nil] at h
            split at h
            · rename_i eq
              rw [beq_iff_eq] at eq
              subst t
              cases h
              exact upperOf_sound hg hs hu
            · cases h

theorem scales_sound (h : (scales c rs ex).lookup t = some (.ok q)) : ScaleAt c rs ex t q :=
  scalesUppers_shown.1 t q h

/-! ### Recipe entries at the solved point -/

noncomputable def solved (c : Cert) : ℕ → ℝ := fun i => c.lp.at i

noncomputable def exactPoint (c : Cert) (ss : Scales) : ℕ → ℝ := fun i => scalePoint c ss i

theorem residual_substitute (c : Cert) (ss : Scales) (own : Option Nat) (r : Row) :
    (residual (substitute c ss own r) c.lp.at : ℝ) =
      readAt c own (exactPoint c ss) (solved c) r - r.bound := by
  unfold exactPoint solved
  simp only [residual, substitute, readAt_split, evalR_cast, Rat.cast_sub]
  ring

/-- After subtracting the variable from each operand, the minimum must be nonpositive. -/
theorem entry_spec {w : String} (h : entry c ss d = .ok (w, r)) :
    evalR r.form (solved c) ≤ r.bound ↔ Meets c (exactPoint c ss) (solved c) d := by
  simp only [entry, bind, Except.bind, pure, Except.pure] at h
  split at h
  · cases h
  rw [Meets, ← residual_substitute, ← residual_substitute, ← Rat.cast_min]
  rw [← sub_nonpos]
  have hr : evalR r.form (solved c) - r.bound = (residual r c.lp.at : ℝ) := by
    unfold solved
    rw [evalR_cast, residual, Rat.cast_sub]
  rw [hr]
  split at h
  · rename_i hle
    cases h
    rw [min_eq_left hle]
  · rename_i hgt
    cases h
    rw [min_eq_right (le_of_not_ge hgt)]

/-- No missing scale is used in a successful entry. -/
theorem entry_scales {w : String} (h : entry c (scales c rs ex) d = .ok (w, r)) {e : ℕ × ℚ}
    (he : e ∈ divisors c d.own d.left ++ divisors c d.own d.right)
    (ht : c.vars[e.1]? = some ("F", t)) : ScaleAt c rs ex t (scalePoint c (scales c rs ex) e.1) := by
  simp only [entry, bind, Except.bind] at h
  split at h
  · cases h
  rename_i u hu
  cases u
  exact scales_sound (checked_scale hu he ht)

/-! ### The solved divisor scales are capped too -/

private theorem mem_flatMapM {α β : Type} {xs : List α} {ys : List β} {f : α → Checked (List β)}
    (h : xs.flatMapM f = .ok ys) {b : β} (hb : b ∈ ys) : ∃ a ∈ xs, ∃ zs, f a = .ok zs ∧ b ∈ zs := by
  induction xs generalizing ys with
  | nil =>
    cases h
    cases hb
  | cons a xs ih =>
    rw [List.flatMapM_cons] at h
    cases ha : f a <;> cases ht : xs.flatMapM f <;>
      simp [ha, ht, bind, Except.bind, pure, Except.pure] at h
    subst ys
    rcases List.mem_append.mp hb with hm | hm
    · exact ⟨a, by simp, _, ha, hm⟩
    · obtain ⟨x, hx, z, hz⟩ := ih ht hm
      exact ⟨x, by simp [hx], z, hz⟩

private theorem mem_mapM {α β : Type} {xs : List α} {ys : List β} {f : α → Checked β}
    (h : xs.mapM f = .ok ys) {b : β} (hb : b ∈ ys) : ∃ a ∈ xs, f a = .ok b := by
  induction xs generalizing ys with
  | nil =>
    cases h
    cases hb
  | cons a xs ih =>
    rw [List.mapM_cons] at h
    cases ha : f a <;> cases ht : xs.mapM f <;>
      simp [ha, ht, bind, Except.bind, pure, Except.pure] at h
    subst ys
    rcases List.mem_cons.mp hb with rfl | hm
    · exact ⟨a, by simp, ha⟩
    · obtain ⟨x, hx, hz⟩ := ih ht hm
      exact ⟨x, by simp [hx], hz⟩

private def deduct (r : Row) (i : ℕ) : Row := { r with form := r.form ++ [(i, -1)] }

private theorem termRow_deduct {a : String} {t : Exp} (i : ℕ) (h : termRow a t [] = some r) :
    termRow a t [(i, -1)] = some (deduct r i) := by
  unfold termRow at *
  generalize hs : (⟨[], 0⟩ : Row) = z at h
  rw [show (⟨[(i, -1)], 0⟩ : Row) = deduct z i from congrArg (deduct · i) hs]
  clear hs
  induction t generalizing z with
  | nil =>
    cases h
    rfl
  | cons e t ih =>
    obtain ⟨k, b⟩ := e
    rw [List.foldlM_cons] at h ⊢
    dsimp only at h ⊢
    split
    · rename_i he
      simp only [he, ite_true, bind, Option.bind_some] at h
      exact ih _ h
    · rename_i he
      rw [ite_eq_right he] at h
      split
      · rename_i ds hd
        rw [hd] at h
        cases hn : parseNatChars ds <;>
          simp only [hn, Option.map_none, Option.map_some, bind, Option.bind_none,
            Option.bind_some, reduceCtorEq] at h ⊢
        exact ih _ h
      · rename_i hn
        split at h
        · rename_i _ hd
          simp [hd] at hn
        · cases h

private theorem forward_demand {j i : ℕ} {g : GOp} {b : Bool} {ps : List (Row × Row)} {p : Row × Row}
    (ht : forwardTerms c rs j g b = .ok ps) (hp : p ∈ ps) :
    ∃ k ∈ recipeCalls c "F" j "forward", ∃ what rp,
      .ok ⟨what, rp, some i, .forward, deduct p.1 i, deduct p.2 i, [], true⟩ ∈ demands lower c rs i "F" k := by
  simp only [forwardTerms, bind, Except.bind] at ht
  split at ht
  · cases ht
  split at ht
  · cases ht
  obtain ⟨k, hk, zs, hz, hm⟩ := mem_flatMapM ht hp
  split at hz
  · cases hz
  rename_i rp hr
  split at hz
  · cases hz
  have hm' : ∃ a ∈ inChannels ["forward"] rp, operandRows c [] a = some p := by
    split at hz
    · cases hz
    obtain ⟨a, ha, he⟩ := mem_mapM hz hm
    refine ⟨a, ha, ?_⟩
    cases hs : operandRows c [] a <;> rw [hs] at he <;> cases he
    rfl
  obtain ⟨a, ha, hs⟩ := hm'
  have hn : "F".startsWith "A" = false := by
    rw [String.startsWith_string_eq_false_iff]
    decide
  simp only [operandRows, bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq] at hs
  obtain ⟨l, hl, g, hg, rfl⟩ := hs
  refine ⟨k, hk, s!"a term of call {k} bounding variable {i}", rp, ?_⟩
  simp only [demands, termReplay, hn, Option.toList_none, List.map_nil, List.append_nil, Option.map_some,
    Option.isNone_some, Bool.and_false, Option.isSome_some, Bool.true_or, Bool.false_eq_true, ite_false,
    Option.bind_none, hr]
  refine List.mem_append_left _ (List.mem_map.mpr ⟨a, ha, ?_⟩)
  have h1 : termRow c.axis a.1 [(i, -1)] = some (deduct l i) := termRow_deduct i hl
  have h2 : termRow c.axis a.2 [(i, -1)] = some (deduct g i) := termRow_deduct i hg
  simp [operandRows, h1, h2]

private theorem clean_preserves {P : ℕ → Prop} {f : Form} (h : ∀ e ∈ f, P e.1) :
    ∀ e ∈ clean f, P e.1 := by
  suffices ∀ e ∈ normalize f, P e.1 from fun e he => this e (List.mem_filter.mp he).1
  unfold Solver.normalize
  induction f with
  | nil => simp
  | cons a f ih =>
    have ha := h a (by simp)
    have ht := ih (fun e he => h e (by simp [he]))
    clear ih
    rw [List.foldr_cons]
    generalize f.foldr addTerm [] = rest at *
    induction rest with
    | nil => simpa [addTerm] using ha
    | cons b rest ih' =>
      rw [addTerm]
      split
      · simpa using ht
      · simp only [List.forall_mem_cons] at ht ⊢
        exact ⟨ht.1, ih' ht.2⟩

private def InputAt (c : Cert) (s y : ℕ → ℝ) (x : ℕ → ℚ) (i v : ℕ) : Prop :=
  v ≠ i ∧ (x v : ℝ) ≤ y v ∧
    if (c.vars[v]?).any (·.1 == "F") then (x v : ℝ) = s v else (x v : ℝ) = y v

private theorem forward_le {x : ℕ → ℚ} {i : ℕ}
    (hx : ∀ e ∈ r.form, InputAt c s y x i e.1)
    (hr : readAt c (some i) s y (deduct r i) ≤ (deduct r i).bound) : (residual r x : ℝ) ≤ y i := by
  let z := fun j => if j = i then y j else (x j : ℝ)
  have hz : evalR r.form z = (Solver.eval r.form x : ℝ) := by
    rw [← evalR_cast]
    unfold evalR
    congr 1
    exact List.map_congr_left fun e he => by simp [z, (hx e he).1]
  have he : evalR (deduct r i).form z ≤ readAt c (some i) s y (deduct r i) := by
    rw [← evalR_clean]
    apply List.sum_le_sum
    intro e he
    have H := clean_preserves (f := (deduct r i).form) (P := fun v => v = i ∨ InputAt c s y x i v)
      (by
        intro a ha
        rcases List.mem_append.mp ha with h | h
        · exact Or.inr (hx a h)
        · exact Or.inl (by rw [List.mem_singleton.mp h])) e he
    rcases H with hi | ⟨hi, hle, hv⟩
    · simp [divisor, z, hi]
    · split at hv
      · rename_i hf
        by_cases hq : e.2 < 0
        · simp [divisor, hf, z, hi, hq, hv]
        · simp only [divisor, hq, decide_false, Bool.false_and, Bool.false_eq_true, ite_false, z, hi]
          exact mul_le_mul_of_nonneg_left hle (by exact_mod_cast not_lt.mp hq)
      · rename_i hf
        simp [divisor, hf, z, hi, hv]
  have h := he.trans hr
  simp only [deduct, evalR_append, hz, evalR_cons, evalR_nil, z, ite_true, Rat.cast_neg, Rat.cast_one] at h
  rw [residual, Rat.cast_sub]
  linarith

private def Bounded (c : Cert) (ss : Scales) : Prop :=
  ∀ i t q, c.vars[i]? = some ("F", t) → ss.lookup t = some (.ok q) → (q : ℝ) ≤ solved c i

/-- At every prefix, a successfully computed forward scale is no larger than the LP variable.
    Negative reads agree with the final table; positive reads can only decrease. -/
private theorem scale_step {j i : ℕ} {g : GOp} {more : Scales} (hg : c.ops[j]? = some g)
    (hy : Satisfies lower lazyRead c rs (exactPoint c (ss ++ more)) (solved c))
    (ih : Bounded c ss) (hv : c.vars[i]? = some ("F", g.out)) (fresh : ss.lookup g.out = none)
    (h : scaleOf c rs ex ss ups j g = .ok q) : (q : ℝ) ≤ solved c i := by
  obtain ⟨_, terms, ht, ⟨⟨p, hp, hkp, rfl⟩, -, -⟩, -⟩ := scaleOf_max h
  obtain ⟨k, hk, _, _, hd⟩ := forward_demand (lower := lower) (i := i) ht hp
  have hb := hy.calls i "F" g.out hv rfl j g hg (by simp [ownedBy, hv]) "forward" (by simp [callChannels]) k hk _ hd rfl
  have hx : ∀ e ∈ p.1.form ++ p.2.form,
      InputAt c (exactPoint c (ss ++ more)) (solved c) (scalePoint c ss) i e.1 := by
    intro e he
    have read := fun t (ht : c.vars[e.1]? = some ("F", t)) =>
      known_lookup (List.all_eq_true.mp hkp e he) ht
    have hi : e.1 ≠ i := by
      intro heq
      have := read g.out (heq.symm ▸ hv)
      simp [fresh] at this
    refine ⟨hi, ?_⟩
    split
    · rename_i hf
      simp only [Option.any_eq_true, beq_iff_eq] at hf
      obtain ⟨⟨k, t⟩, ht, hk⟩ := hf
      change k = "F" at hk
      subst k
      have hs := read t ht
      refine ⟨ih _ _ _ ht hs, ?_⟩
      unfold exactPoint
      conv_rhs => unfold scalePoint scaleRead
      simp [ht, List.lookup_append, hs, Except.toOption]
    · rename_i hf
      have eq : scalePoint c ss e.1 = c.lp.at e.1 := by
        unfold scalePoint scaleRead
        split
        · rename_i hv
          simp [hv] at hf
        · rfl
      simp [eq, solved]
  simp only [Meets, min_le_iff, sub_nonpos] at hb
  rw [valueAt, Rat.cast_min, min_le_iff]
  exact hb.imp (forward_le (fun e he => hx e (List.mem_append_left _ he)))
    (forward_le (fun e he => hx e (List.mem_append_right _ he)))

theorem scales_capped (hy : Satisfies lower lazyRead c rs (exactPoint c (scales c rs ex)) (solved c)) :
    CappedScales c (exactPoint c (scales c rs ex)) := by
  have bound : ∀ more : Scales,
      Satisfies lower lazyRead c rs (exactPoint c (scales c rs ex ++ more)) (solved c) → Bounded c (scales c rs ex) := by
    unfold scales scalesUppers
    refine List.foldlRecOn (motive := fun acc : Scales × Uppers => ∀ more : Scales,
      Satisfies lower lazyRead c rs (exactPoint c (acc.1 ++ more)) (solved c) → Bounded c acc.1) _ _
      (by simp [Bounded]) ?_
    intro ⟨ss, ups⟩ ih j _
    unfold scaleStep
    cases hg : c.ops[j]? with
    | none => exact ih
    | some g =>
      intro more h i t q hv hq
      dsimp only at h hq ih
      simp only [List.lookup_append] at hq
      rw [List.append_assoc] at h
      have hb := ih _ h
      cases hl : ss.lookup t with
      | some a => exact hb i t q hv (by simpa [hl] using hq)
      | none =>
        simp only [hl, Option.none_or, List.lookup_cons, List.lookup_nil] at hq
        split at hq
        · rename_i he
          rw [beq_iff_eq] at he
          subst t
          exact scale_step hg h hb hv hl (Option.some.inj hq)
        · cases hq
  intro i t hv
  unfold exactPoint scalePoint
  simp only [scaleRead, hv]
  cases hs : (scales c rs ex).lookup t with
  | none => simp [Except.toOption]
  | some a =>
    cases a with
    | error => simp [Except.toOption]
    | ok q => exact (bound [] (by simpa using hy) i t q hv hs).trans (hy.caps i "F" t hv rfl)

theorem nameIndex_eq {κ α : Type} [BEq κ] [Hashable κ] [LawfulBEq κ] (xs : List (κ × α)) (s : κ) : nameIndex xs s = xs.lookup s := by
  unfold nameIndex
  generalize xs.length = n
  let slot := fun k : κ => (hash k).toNat % (n + 1)
  let bins := fun l : List (κ × α) =>
    l.foldr (fun p a => a.modify (slot p.1) (p :: ·)) (Array.replicate (n + 1) [])
  change (bins xs)[slot s]?.bind _ = _
  have aux : ∀ l, ∃ bucket, (bins l)[slot s]? = some bucket ∧ List.lookup s bucket = List.lookup s l := by
    intro l
    induction l with
    | nil => exact ⟨[], by simp [bins, slot, Nat.mod_lt _ (Nat.succ_pos n)], rfl⟩
    | cons p l ih =>
      obtain ⟨bucket, hb, hi⟩ := ih
      change ∃ _, ((bins l).modify (slot p.1) (p :: ·))[slot s]? = _ ∧ _
      rw [Array.getElem?_modify, hb]
      cases p with
      | mk k y =>
        by_cases he : slot k = slot s
        · exact ⟨(k, y) :: bucket, by simp [he], by simp [List.lookup_cons, hi]⟩
        · have hn : s ≠ k := fun h => he (congrArg slot h.symm)
          exact ⟨bucket, by simp [he], by simpa [List.lookup_cons, beq_eq_false_iff_ne.mpr hn] using hi⟩
  obtain ⟨bucket, hb, hi⟩ := aux xs
  rw [hb]
  exact hi

theorem indexed_var (c : Cert) (k o : String) :
    nameIndex c.vars.toList.zipIdx (k, o) = varOf c k o := by
  let p := fun ko : String × String => ko.1 == k && ko.2 == o
  have aux (l : List (String × String)) (n : Nat) :
      (l.zipIdx n).lookup (k, o) = (l.findIdx? p).map (n + ·) := by
    induction l generalizing n with
    | nil => rfl
    | cons ko l ih =>
      have he : ((k, o) == ko) = p ko := by
        cases ko
        apply Bool.eq_iff_iff.mpr
        simp only [p, beq_iff_eq, Prod.mk.injEq, Bool.and_eq_true]
        exact ⟨fun h => ⟨h.1.symm, h.2.symm⟩, fun h => ⟨h.1.symm, h.2.symm⟩⟩
      rw [List.zipIdx_cons, List.lookup_cons, he, List.findIdx?_cons]
      cases h : p ko with
      | true => simp
      | false =>
        simp only [Bool.false_eq_true, ite_false, ih, Option.map_map]
        exact Option.map_congr fun _ _ => by simp [Nat.add_comm, Nat.add_left_comm]
  rw [nameIndex_eq, aux]
  simp [varOf, p, ← List.findIdx?_toArray]

theorem indexed_mem {κ : Type} [BEq κ] [Hashable κ] [LawfulBEq κ] (l : List κ) (i : κ) :
    (nameIndex (l.map (·, ())) i).isSome = l.contains i := by
  rw [nameIndex_eq]
  induction l with
  | nil => rfl
  | cons k ks ih =>
    simp only [List.map_cons, List.lookup_cons, List.contains_cons]
    cases he : i == k <;> simp [ih]

theorem op_index (ops : List GOp) (o : String) :
    nameIndex (ops.map fun g => (g.out, g)) o = ops.find? (·.out == o) := by
  rw [nameIndex_eq]
  induction ops with
  | nil => rfl
  | cons g gs ih =>
    simp only [List.map_cons, List.lookup_cons, List.find?_cons, ih]
    by_cases h : g.out = o
    · simp [h]
    · simp [beq_eq_false_iff_ne.mpr h, beq_eq_false_iff_ne.mpr (Ne.symm h)]

theorem lead_index {c : Cert} {j : ℕ} {l : String × List String}
    (hl : c.leads.getD j none = some l) : j ∈ c.leadIndices := by
  rw [Array.getD_eq_getD_getElem?] at hl
  cases he : c.leads[j]? <;> simp [he] at hl
  subst_vars
  exact List.mem_filterMap.mpr ⟨(some l, j), List.mem_zipIdx_iff_getElem?.mpr (by simpa using he), rfl⟩

/-- Specification of a lead table entry at its original list index. -/
def leadAt (c : Cert) (j : ℕ) : Lead :=
  let (x, los) := (c.leads.getD j none).getD ("", [])
  ⟨(c.ops[j]?).map (·.out), x, c.divisorAverage j == some true,
    los.map fun o => (c.ops.find? (·.out == o)).bind c.lookupScale, c.ledVars j⟩

theorem leadTable_eq (c : Cert) : c.leadTable = c.leadIndices.map (leadAt c) := by
  unfold Cert.leadTable
  refine List.map_congr_left fun j hj => ?_
  obtain ⟨⟨l, k⟩, hk, h⟩ := List.mem_filterMap.mp hj
  cases l with
  | none => cases h
  | some l =>
    have he : c.leads.getD j none = some l := by
      cases h
      have hl : c.leads.toList[k]? = some (some l) := List.mem_zipIdx_iff_getElem?.mp hk
      rw [Array.getD_eq_getD_getElem?, show c.leads[k]? = some (some l) by simpa using hl]
      rfl
    simp only [leadAt, Cert.divisorAverage, Cert.coreAverage, Cert.ledTied, Cert.ledVars, Cert.lookupScale, List.getElem?_toArray,
      ← List.getD_eq_getElem?_getD, indexed_var, op_index, he, Option.getD_some, Option.all_some,
      Option.map_some, Solver.Certificate.at, reaches, List.any_map]
    rcases c.averages.getD j none with _ | (_ | _) <;> simp
    · exact fun _ _ => rfl
    · exact ⟨rfl, fun _ _ => rfl⟩
    · exact ⟨rfl, fun _ _ => rfl⟩

/-! ### Independent bounds for additive carries -/

/-- The forward requirements are present and checked independently of the listed LP rows. -/
theorem depthRequires_sound {j : ℕ} {g : GOp} (h : depthRequires c rs ups j g = true) :
    ∀ k ∈ recipeCalls c "F" j "forward", ∃ rp, rs[k]? = some (.ok rp) ∧
      ∀ a b, (a,b) ∈ rp.effects.requires → ∃ r, termRow c.axis (a.sub b) [] = some r ∧
        (∀ i v, (i,v) ∈ r.form → (upperRead c [] ups i).isSome ∧
          (∀ t, c.vars[i]? = some ("F",t) → g.stream = none → 0 ≤ v)) ∧
        residual r (upperPoint c [] ups) ≤ 0 := by
  intro k hk
  obtain ⟨rp, hr, hps⟩ := (Option.any_eq_true _ _).mp (List.all_eq_true.mp h k hk)
  obtain ⟨p, hp, he⟩ := Option.bind_eq_some_iff.mp hr
  cases p with
  | error => contradiction
  | ok p =>
    cases he
    refine ⟨_, hp, fun a b hab => ?_⟩
    obtain ⟨r, hr, hu⟩ := (Option.any_eq_true _ _).mp (List.all_eq_true.mp hps _ hab)
    obtain ⟨hall, hle⟩ := Bool.and_eq_true_iff.mp hu
    refine ⟨_, hr, fun i v hiv => ?_, by simpa using hle⟩
    have hh := List.all_eq_true.mp hall _ hiv
    simp only at hh
    split at hh
    · rename_i t ht
      simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at hh
      refine ⟨?_, fun _ _ hn => ?_⟩
      · simpa [upperRead, scaleRead, ht] using hh.1
      · simpa [hn] using hh.2
    · rename_i kind t hne ht
      simp [upperRead, scaleRead, ht, show kind ≠ "F" from by grind]
    · contradiction

/-- An upper-only replay tree. No leaf can appeal to an attained divisor.
    A stream edge additionally carries both the incoming bound and an independently
    derived bound for its write, including the multiplier and the declared depth. -/
inductive DepthUpper (c : Cert) (rs : List Replay) (needed : List String) : String → ℚ → Prop where
  | op (j : ℕ) (g : GOp) (ups : Uppers) (terms : List (Row × Row)) (q : ℚ)
      (hg : c.ops[j]? = some g) (used : g.out ∈ needed)
      (earlier : ∀ t u, ups.lookup t = some u → DepthUpper c rs needed t u)
      (ht : forwardTerms c rs j g true = .ok terms)
      (checks : depthRequires c rs ups j g = true)
      (inputs : ∀ p ∈ terms, ∀ e ∈ p.1.form ++ p.2.form, ∀ t, c.vars[e.1]? = some ("F", t) →
        0 ≤ e.2 ∧ ups.lookup t = some (upperPoint c [] ups e.1))
      (bound : ∀ p ∈ terms, valueAt (upperPoint c [] ups) p ≤ q)
      (transport : ∀ s, g.stream = some s → ∃ i update prev,
        g.overlap.fold = some (i, update) ∧ g.ins[i]? = some prev ∧ ups.lookup prev = some q ∧
        match update with
        | none => g.out = s
        | some k => ∃ write w f d, g.ins[k]? = some write ∧ ups.lookup write = some w ∧
            writeFactor c g = some f ∧ DepthRead.decide c.assume (c.ops.map GOp.depthEntry) g.depthEntry = true ∧
            (Protocol.parseMono g.depthEntry.depth).toOption = some d ∧ w + f + d.get c.axis / 2 ≤ q) :
      DepthUpper c rs needed g.out q

private theorem depthStep_sound {j : ℕ} {g : GOp} {needed : List String}
    (hg : c.ops[j]? = some g) (hu : g.out ∈ needed)
    (ih : ∀ t u, ups.lookup t = some u → DepthUpper c rs needed t u)
    (h : depthStep c rs ups j g = some q) : DepthUpper c rs needed g.out q := by
  simp only [depthStep, bind, Option.bind_eq_some_iff, guard, pure] at h
  obtain ⟨u, hq, _, hc, h⟩ := h
  split at hc <;> try contradiction
  rename_i hreq
  have he : u = q := by
    split at h
    · simp only [Option.bind_eq_some_iff] at h
      obtain ⟨⟨_, update⟩, _, _, _, _, _, _, _, h⟩ := h
      cases update <;> simp only [Option.bind_eq_some_iff, Option.some.injEq] at h <;> grind
    · exact Option.some.inj h
  subst u
  simp only [upperOf, bind, Option.bind_eq_some_iff] at hq
  obtain ⟨terms, ht, hm⟩ := hq
  have ht' : forwardTerms c rs j g true = .ok terms := by
    cases hf : forwardTerms c rs j g true <;> simp [hf, Except.toOption] at ht
    exact congrArg _ ht
  obtain ⟨_, hguard, hmax⟩ := hm
  simp only [guard] at hguard
  split at hguard <;> try contradiction
  rename_i hmo
  have hb := (List.max?_eq_some_iff.mp hmax).2
  refine .op j g ups terms q hg hu ih ht' hreq ?_ (fun p hp => hb _ (List.mem_map.mpr ⟨p, hp, rfl⟩)) ?_
  · intro p hp e he t hv
    exact monotone_unknown (List.all_eq_true.mp hmo _ hp) he hv (by simp [known, scaleRead, hv, Except.toOption])
  intro s hs
  simp only [hs, Option.bind_eq_some_iff] at h
  obtain ⟨⟨i, update⟩, hi, prev, hp, u, hu, _, hguard, h⟩ := h
  split at hguard <;> try contradiction
  rename_i he
  rw [eq_of_beq he] at hu
  refine ⟨_, _, _, hi, hp, hu, ?_⟩
  cases update with
  | none =>
    obtain ⟨_, hg, _⟩ := Option.bind_eq_some_iff.mp h
    split at hg <;> try contradiction
    exact eq_of_beq (by assumption)
  | some k =>
    simp only [Option.bind_eq_some_iff] at h
    obtain ⟨_, hd, d, hdepth, write, hw, w, hw', f, hf, _, hg, _⟩ := h
    split at hd <;> try contradiction
    split at hg <;> try contradiction
    exact ⟨_, _, _, _, hw, hw', hf, by assumption, hdepth, by assumption⟩

theorem depthBounds_sound {needed : List String}
    (h : (depthBounds c rs needed).lookup t = some q) : DepthUpper c rs needed t q := by
  unfold depthBounds at h
  suffices ∀ t q, (depthBounds c rs needed).lookup t = some q → DepthUpper c rs needed t q from this t q h
  unfold depthBounds
  refine List.foldlRecOn (motive := fun (ups : Uppers) => ∀ t q, ups.lookup t = some q → DepthUpper c rs needed t q)
    _ _ (by simp) ?_
  intro ups ih gj hgj t q ht
  obtain ⟨g,j⟩ := gj
  dsimp only at ht
  split at ht
  · exact ih _ _ ht
  rename_i hused
  split at ht
  · rename_i u hstep
    rw [List.lookup_cons] at ht
    split at ht
    · rename_i same
      cases ht
      have := depthStep_sound (List.mem_zipIdx_iff_getElem?.mp hgj)
        (by simpa [Overlap.members_iff] using hused) ih hstep
      exact (by simpa [eq_of_beq same] using this)
    · exact ih _ _ ht
  · exact ih _ _ ht

/-- Interpret the upper rows at tensor scales T, never at the LP's feasible F. -/
def depthPoint (c : Cert) (T : String → ℚ) (i : ℕ) : ℚ :=
  match c.vars[i]? with
  | some ("F", t) => T t
  | _ => c.lp.at i

/-- Local upper laws for the depth-summed model. The replay terms may bound a
    Fold only after including its write with the full depth gain. No row lower
    laws, stability of the stream, or divisor attainment hypotheses. -/
def DepthLaws (c : Cert) (rs : List Replay) (needed : List String) (T : String → ℚ) : Prop :=
  ∀ j g terms, c.ops[j]? = some g → g.out ∈ needed → forwardTerms c rs j g true = .ok terms →
    (∃ p ∈ terms, T g.out ≤ valueAt (depthPoint c T) p) ∨
    (∃ s i k write f d, g.stream = some s ∧ g.overlap.fold = some (i, some k) ∧
      g.ins[k]? = some write ∧ writeFactor c g = some f ∧
      (Protocol.parseMono g.depthEntry.depth).toOption = some d ∧
      T g.out ≤ T write + f + d.get c.axis / 2)

/-- The upper tree bounds a depth sum under the local upper laws alone. In particular
    this does not use a lower bound for any of the stream's averages. -/
theorem DepthUpper.covers {needed : List String} {T : String → ℚ}
    (h : DepthUpper c rs needed t q) (law : DepthLaws c rs needed T) : T t ≤ q := by
  induction h with
  | op j g ups terms q hg hu _ ht _ inputs bound transport ih =>
    rcases law j g terms hg hu ht with ⟨p, hp, hle⟩ | ⟨s, i, k, write, f, d, hs, hf, hw, hfac, hd, hle⟩
    · have arm : ∀ r : Row, (∀ e ∈ r.form, e ∈ p.1.form ++ p.2.form) →
          residual r (depthPoint c T) ≤ residual r (upperPoint c [] ups) := by
        intro r hr
        refine sub_le_sub ?_ le_rfl
        unfold Solver.eval
        apply List.sum_le_sum
        intro e he
        unfold depthPoint
        split
        · next x hx =>
          obtain ⟨pos, hb⟩ := inputs p hp e (hr e he) x hx
          exact mul_le_mul_of_nonneg_left (ih x _ hb) pos
        · next hn =>
          exact le_of_eq (by rw [(known_other (c := c) (ss := []) (ups := ups) hn).2])
      exact hle.trans ((min_le_min (arm _ fun _ he => List.mem_append_left _ he)
        (arm _ fun _ he => List.mem_append_right _ he)).trans (bound _ hp))
    · obtain ⟨_, _, _, hfold, _, _, hwrite⟩ := transport s hs
      rw [hf] at hfold
      cases hfold
      obtain ⟨_, w, _, _, ha, hb, hc, _, he, hsum⟩ := hwrite
      rw [hw] at ha
      rw [hfac] at hc
      rw [hd] at he
      cases ha
      cases hc
      cases he
      exact hle.trans ((add_le_add_left (add_le_add_left (ih write w hb) _) _).trans hsum)

/-- Every divisor-active lead is a shared root with a lookup reaching its replayed scale,
    independently of ancestry. At a terminal carry that scale covers the depth-summed upper. -/
theorem ledFault_sound {c : Cert} {rs : List Replay} {ss : Scales} (h : ledFault c rs ss = none) {j : Nat}
    {x : String} {los : List String} (hl : c.leads.getD j none = some (x, los)) (ha : c.divisorAverage j = some true) :
    x ∈ ledSums c.leadTable ∧ ∃ q, ss.lookup x = some (.ok q) ∧
      (∀ carry ∈ c.streams, carry.output = x → ∃ u, DepthUpper c rs (c.needed (ledSums c.leadTable)) x u ∧ u ≤ q) ∧
      ∃ o ∈ los, ∃ s, (c.ops.find? (·.out == o)).bind c.lookupScale = some s ∧ q ≤ s := by
  have hm : leadAt c j ∈ c.leadTable := by
    rw [leadTable_eq]
    exact List.mem_map_of_mem (lead_index hl)
  have he : (leadAt c j).active = true := by simp [leadAt, ha]
  refine ⟨List.mem_map.mpr ⟨_, List.mem_filter.mpr ⟨hm, he⟩, ?_⟩, ?_⟩
  · simp only [leadAt, hl, Option.getD_some]
  have := List.findSome?_eq_none_iff.mp h _ hm
  simp only [Bool.not_true, Bool.false_eq_true, ite_false, leadAt, hl, Option.getD_some,
    ha, beq_self_eq_true, nameIndex_eq] at this
  rcases hs : ss.lookup x with _ | (e | q)
  · simp [hs] at this
  · simp [hs] at this
  · simp only [hs] at this
    generalize hb : (if c.streams.isEmpty then [] else depthBounds c rs (c.needed (ledSums c.leadTable))) = bs at this
    split at this <;> try contradiction
    rename_i hd
    refine ⟨q, rfl, ?_, ?_⟩
    · intro carry hc hout
      have hm : c.streams.any (·.output == x) = true :=
        List.any_eq_true.mpr ⟨_, hc, by simp [hout]⟩
      have hne : c.streams.isEmpty = false := List.isEmpty_eq_false_iff.mpr (List.ne_nil_of_mem hc)
      rw [← hb] at hd
      simp [hm, hne, Option.any_eq_true] at hd
      obtain ⟨u, hu, hle⟩ := hd
      exact ⟨_, depthBounds_sound hu, hle⟩
    · split at this
      · next hany =>
        obtain ⟨_, hm, hs'⟩ := List.any_eq_true.mp hany
        obtain ⟨o, ho, rfl⟩ := List.mem_map.mp hm
        cases hsc : (c.ops.find? (·.out == o)).bind c.lookupScale with
        | none => simp [hsc] at hs'
        | some s => exact ⟨o, ho, s, hsc, by simpa [hsc] using hs'⟩
      · simp at this

end TensorEngine.Core.Cert
