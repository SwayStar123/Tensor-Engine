/- A recipe demand bounds a minimum, with negative forward reads at exact scales. Its relaxation is
   necessary at every choice of capped scales; its entry checks exactly that minimum at the solved point. -/
import TensorEngine.Core.Divisor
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

/-- Only calls read by a recipe slot constrain a competing point; `desired` holds of each lazy of an op whose lazies are all covered. -/
structure Satisfies (lower : Lower) (lazyRead : LazyRead) (c : Cert) (rs : List Replay) (s y : ℕ → ℝ) : Prop where
  caps : CappedPoint c y
  calls : ∀ i kind o, c.vars[i]? = some (kind, o) → capped kind = true →
    ∀ j g, c.ops[j]? = some g → ownedBy c g i = true →
    ∀ ch ∈ callChannels kind, ∀ k ∈ recipeCalls c kind j ch,
    ∀ d, .ok d ∈ demands lower c rs i kind k → Meets c s y d
  desired : "non_lazy" ∈ (Protocol.str c.assume "ds" "-").splitOn "|" →
    ∀ j g ls, c.ops[j]? = some g → g.stream.isNone = true →
    lazyRead () j g = .ok ls → (∀ l ∈ ls, uncovered c rs g l = none) → ∀ l ∈ ls,
    ∀ alts, some alts ∈ lazyRows c g l → alts ≠ [] →
      ∃ choice ∈ alts, ∀ t ∈ choice, evalR t.form y ≤ t.bound

variable {lower : Lower} {lazyRead : LazyRead} {read : Read}

theorem candidate_meets (hy : Satisfies lower lazyRead c rs s y) {k : Nat}
    (h : .ok d ∈ candidates lower c rs own k) : Meets c s y d := by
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
        (List.mem_filter.mpr ⟨List.mem_range.mpr (Array.getElem?_eq_some_iff.mp hk).1, hr⟩) d hi
    · cases hu
  · simp at hi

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
    exact matches_implied hs hy.caps (candidate_meets hy ho) hm.2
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
  · simp only []
    congr 1
    funext j
    cases hg : c.ops[j]? with
    | none => rfl
    | some g => simp only [hab j g hg]

theorem splits_congr : splits a c rs = splits b c rs := by
  simp only [splits, matched, unions_congr hab]

end Congr

/-! ### Forward values -/

/-- The greatest of the recipe forward terms. Every forward variable used has the corresponding
    derivation for its owner; all other coefficients come from the solved point. Terms read without the divisor
    premise (`decided`) peak at the op's exact scale in `ex` (`exactScale`). -/
inductive ScaleAt (c : Cert) (rs : List Replay) (ex : List (String × Exact)) : String → ℚ → Prop where
  | op (j : ℕ) (g : GOp) (decided : Bool) (terms : List (Row × Row)) (x : ℕ → ℚ) (q : ℚ)
      (hg : c.ops[j]? = some g) (ht : forwardTerms c rs j g decided = .ok terms)
      (inputs : ∀ p ∈ terms, ∀ e ∈ p.1.form ++ p.2.form, ∀ t,
        c.vars[e.1]? = some ("F", t) → ScaleAt c rs ex t (x e.1))
      (others : ∀ i, (∀ t, c.vars[i]? ≠ some ("F", t)) → x i = c.lp.at i)
      (attains : ∃ p ∈ terms, valueAt x p = q) (bounds : ∀ p ∈ terms, valueAt x p ≤ q)
      (exact : decided = true → ∃ forms ps, ex.lookup g.out = some (.ok (some (forms, ps))) ∧
        formsValue c forms = some q) :
      ScaleAt c rs ex g.out q

variable {ex : List (String × Exact)} {ss : Scales} {q : ℚ} {t : String}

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

private theorem termsValue_max {j : ℕ} {g : GOp} {b : Bool} (h : termsValue c rs ss j g b = .ok q) :
    ∃ terms, forwardTerms c rs j g b = .ok terms ∧
      checkReads c ss (terms.flatMap fun p => p.1.form ++ p.2.form) = .ok () ∧
      (terms.map (valueAt (scalePoint c ss))).max? = some q := by
  simp only [termsValue, bind, Except.bind] at h
  split at h
  · cases h
  rename_i terms ht
  split at h
  · cases h
  rename_i u hu
  cases u
  cases hm : (terms.map (valueAt (scalePoint c ss))).max? with
  | none =>
    rw [hm] at h
    cases h
  | some a =>
    rw [hm] at h
    cases h
    exact ⟨terms, ht, hu, hm⟩

/-- The core decides a divisor attained only at its exact scale: the forward terms, read without the divisor premise,
    peak at the largest of the op's exact forms at `x*`. That the forms are attained is `Cert.exactOf`'s trust (its average
    law; `passes_spec` for `passes`), not proved here. -/
theorem exactScale_attained {j : ℕ} {g : GOp} {ps : List String} (h : exactScale c rs ex ss j g = some (q, ps)) :
    (∃ forms, ex.lookup g.out = some (.ok (some (forms, ps))) ∧ formsValue c forms = some q) ∧
      termsValue c rs ss j g true = .ok q := by
  simp only [exactScale, bind, Option.bind] at h
  split at h
  · rename_i forms ps' hl
    cases hf : formsValue c forms with
    | none => simp [hf] at h
    | some e =>
      cases ht : termsValue c rs ss j g true with
      | error => simp [hf, ht, Except.toOption] at h
      | ok q' =>
        by_cases hq : q' = e
        · subst hq
          simp [hf, ht, Except.toOption, guard, pure] at h
          obtain ⟨rfl, rfl⟩ := h
          exact ⟨⟨forms, hl, hf⟩, rfl⟩
        · simp [hf, ht, Except.toOption, hq, guard] at h
  · cases h

private theorem scaleOf_max {j : ℕ} {g : GOp} (h : scaleOf c rs ex ss j g = .ok q) :
    ∃ b terms, forwardTerms c rs j g b = .ok terms ∧
      checkReads c ss (terms.flatMap fun p => p.1.form ++ p.2.form) = .ok () ∧
      (terms.map (valueAt (scalePoint c ss))).max? = some q ∧
      (b = true → ∃ forms ps, ex.lookup g.out = some (.ok (some (forms, ps))) ∧ formsValue c forms = some q) := by
  simp only [scaleOf, bind, Except.bind] at h
  split at h
  · cases h
  split at h
  · rename_i q' ps he
    cases h
    obtain ⟨⟨forms, hl, hf⟩, ht⟩ := exactScale_attained he
    obtain ⟨terms, h1, h2, h3⟩ := termsValue_max ht
    exact ⟨true, terms, h1, h2, h3, fun _ => ⟨forms, ps, hl, hf⟩⟩
  · obtain ⟨terms, h1, h2, h3⟩ := termsValue_max h
    exact ⟨false, terms, h1, h2, h3, by simp⟩

theorem scaleOf_sound {j : ℕ} {g : GOp} (hg : c.ops[j]? = some g)
    (ih : ∀ t q, ss.lookup t = some (.ok q) → ScaleAt c rs ex t q)
    (h : scaleOf c rs ex ss j g = .ok q) : ScaleAt c rs ex g.out q := by
  obtain ⟨b, terms, ht, hu, hm, hx⟩ := scaleOf_max h
  obtain ⟨ha, hb⟩ := List.max?_eq_some_iff.mp hm
  refine .op j g b terms (scalePoint c ss) q hg ht ?_ ?_ (List.mem_map.mp ha) ?_ hx
  · intro p hp e he t hv
    exact ih _ _ (checked_scale hu (List.mem_flatMap.mpr ⟨p, hp, he⟩) hv)
  · intro i hi
    unfold scalePoint scaleRead
    split
    · rename_i t hv
      simp [hv] at hi
    · rfl
  · exact fun p hp => hb _ (List.mem_map.mpr ⟨p, hp, rfl⟩)

theorem scales_sound (h : (scales c rs ex).lookup t = some (.ok q)) : ScaleAt c rs ex t q := by
  suffices ∀ t q, (scales c rs ex).lookup t = some (.ok q) → ScaleAt c rs ex t q from this t q h
  unfold scales
  refine List.foldlRecOn (motive := fun ss : Scales => ∀ t q, ss.lookup t = some (.ok q) → ScaleAt c rs ex t q)
    _ _ (by simp) ?_
  intro ss hs j _ t q h
  cases hg : c.ops[j]? with
  | none => exact hs t q (by simpa [hg] using h)
  | some g =>
    simp only [hg, List.lookup_append] at h
    cases hl : ss.lookup t with
    | some a => exact hs t q (by simpa [hl] using h)
    | none =>
      simp only [hl, Option.none_or, List.lookup_cons, List.lookup_nil] at h
      split at h
      · rename_i eq
        rw [beq_iff_eq] at eq
        subst t
        exact scaleOf_sound hg hs (Option.some.inj h)
      · cases h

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
      .ok ⟨what, rp, some i, .forward, deduct p.1 i, deduct p.2 i, []⟩ ∈ demands lower c rs i "F" k := by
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
  simp only [demands, hn, Option.isNone_some, Bool.and_false, Bool.false_eq_true,
    ite_false, hr]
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
    (h : scaleOf c rs ex ss j g = .ok q) : (q : ℝ) ≤ solved c i := by
  obtain ⟨_, terms, ht, hu, hm, -⟩ := scaleOf_max h
  obtain ⟨p, hp, rfl⟩ := List.mem_map.mp (List.max?_mem hm)
  obtain ⟨k, hk, _, _, hd⟩ := forward_demand (lower := lower) (i := i) ht hp
  have hb := hy.calls i "F" g.out hv rfl j g hg (by simp [ownedBy, hv]) "forward" (by simp [callChannels]) k hk _ hd
  have hx : ∀ e ∈ p.1.form ++ p.2.form,
      InputAt c (exactPoint c (ss ++ more)) (solved c) (scalePoint c ss) i e.1 := by
    intro e he
    have read := fun t (ht : c.vars[e.1]? = some ("F", t)) =>
      checked_scale hu (List.mem_flatMap.mpr ⟨p, hp, he⟩) ht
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
    unfold scales
    refine List.foldlRecOn (motive := fun ss : Scales => ∀ more : Scales,
      Satisfies lower lazyRead c rs (exactPoint c (ss ++ more)) (solved c) → Bounded c ss) _ _ (by simp [Bounded]) ?_
    intro ss ih j _
    cases hg : c.ops[j]? with
    | none => exact ih
    | some g =>
      intro more h i t q hv hq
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

end TensorEngine.Core.Cert
