/- Soundness of the uniform-onset law (`Core/ScalarOnset`, the core's `scalar.onset`): each transfer rule maps entries
   its operands' values describe to an entry its result describes, an entry read in the reals with `none` the mask's
   -∞; a reduction's rules hold for every group of entries its premises allow. The witness premise of the mixed rules
   is discharged in the index model of the groups the core grants it to (`witnessed_sum_sound`,
   `witnessed_max_sound`: entries i < n at a right coordinate j, true where i <= j); `witnessed_spec` and
   `predicate_witness` say the core grants it only there. Not proved: `transfer`, `evaluate` and `verdict` end to end over a
   tensor semantics (the class split through entrywise ops, the axes test, `where`, `patch`). -/
import TensorEngine.Core.ScalarOnset
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.Linarith

namespace TensorEngine.Core.Scalar.Onset

/-- An entry value `v` describes: `none` is the mask's -∞. -/
def Holds : V → Option ℝ → Prop
  | .exact q, x => x = some (q : ℝ)
  | .ninf, x => x = none
  | .signed n, x => ∃ y : ℝ, x = some y ∧ y ≠ 0 ∧ (y < 0 ↔ n = true)

/-- Addition, the mask's -∞ absorbing finite values. -/
def eadd : Option ℝ → Option ℝ → Option ℝ
  | some a, some b => some (a + b)
  | _, _ => none

/-- Maximum, -∞ its unit. -/
def emax : Option ℝ → Option ℝ → Option ℝ
  | some a, some b => some (max a b)
  | none, y => y
  | x, none => x

def esum (xs : List (Option ℝ)) : Option ℝ := xs.foldr eadd (some 0)

def emaxl (xs : List (Option ℝ)) : Option ℝ := xs.foldr emax none

private theorem signed_of (y : ℝ) (h : y ≠ 0) : Holds (.signed (decide (y < 0))) (some y) :=
  ⟨y, rfl, h, by simp⟩

private theorem holds_signed_iff {n : Bool} {x : Option ℝ} :
    Holds (.signed n) x ↔ ∃ y : ℝ, x = some y ∧ y ≠ 0 ∧ (y < 0 ↔ n = true) := Iff.rfl

private theorem sign_cases (y : ℝ) (n : Bool) (h0 : y ≠ 0) (hs : y < 0 ↔ n = true) :
    (n = true ∧ y < 0) ∨ (n = false ∧ 0 < y) := by
  cases n
  · exact Or.inr ⟨rfl, lt_of_le_of_ne (not_lt.mp (fun h => by simpa using hs.mp h)) (Ne.symm h0)⟩
  · exact Or.inl ⟨rfl, hs.mpr rfl⟩

private theorem holds_signed_mk (y : ℝ) (n : Bool) (h : (n = true ∧ y < 0) ∨ (n = false ∧ 0 < y)) :
    Holds (.signed n) (some y) := by
  rcases h with ⟨rfl, hy⟩ | ⟨rfl, hy⟩
  · exact ⟨y, rfl, hy.ne, by simp [hy]⟩
  · exact ⟨y, rfl, hy.ne', by simp [hy.le]⟩

theorem neg_sound {a c : V} {x : Option ℝ} (ha : Holds a x) (h : a.neg = some c) : Holds c (x.map (- ·)) := by
  cases a with
  | exact q => cases h; simp [Holds] at ha ⊢; simp [ha]
  | ninf => cases h
  | signed n =>
    cases h
    obtain ⟨y, rfl, h0, hs⟩ := ha
    apply holds_signed_mk
    rcases sign_cases y n h0 hs with ⟨rfl, hy⟩ | ⟨rfl, hy⟩
    · exact Or.inr ⟨rfl, by linarith⟩
    · exact Or.inl ⟨rfl, by linarith⟩

theorem add_sound {a b c : V} {x y : Option ℝ} (ha : Holds a x) (hb : Holds b y) (h : add a b = some c) :
    Holds c (eadd x y) := by
  cases a <;> cases b <;> simp only [add] at h
  case exact.exact q r => cases h; simp only [Holds] at ha hb ⊢; subst ha; subst hb; simp [eadd]
  case exact.ninf => cases h; simp only [Holds] at ha hb ⊢; subst hb; cases x <;> rfl
  case ninf.exact => cases h; simp only [Holds] at ha hb ⊢; subst ha; rfl
  case ninf.ninf => cases h; simp only [Holds] at ha hb ⊢; subst ha; rfl
  case ninf.signed => cases h; simp only [Holds] at ha ⊢; subst ha; rfl
  case signed.ninf => cases h; simp only [Holds] at hb ⊢; subst hb; cases x <;> rfl
  case exact.signed q n =>
    split at h
    · cases h
      rename_i hq
      simp only [Holds] at ha
      subst ha
      obtain ⟨v, rfl, h0, hs⟩ := hb
      apply holds_signed_mk
      rcases sign_cases v n h0 hs with ⟨rfl, hv⟩ | ⟨rfl, hv⟩
      · left; refine ⟨rfl, ?_⟩
        rcases Bool.or_eq_true _ _ ▸ hq with hq | hq
        · have : q = 0 := by simpa using hq
          simp [this, hv]
        · have : q < 0 := by simpa using hq
          have : (q : ℝ) < 0 := by exact_mod_cast this
          linarith
      · right; refine ⟨rfl, ?_⟩
        rcases Bool.or_eq_true _ _ ▸ hq with hq | hq
        · have : q = 0 := by simpa using hq
          simp [this, hv]
        · have : ¬ q < 0 := by simpa using hq
          have : (0 : ℝ) ≤ q := by exact_mod_cast not_lt.mp this
          linarith
    · cases h
  case signed.exact n q =>
    split at h
    · cases h
      rename_i hq
      simp only [Holds] at hb
      subst hb
      obtain ⟨v, rfl, h0, hs⟩ := ha
      apply holds_signed_mk
      rcases sign_cases v n h0 hs with ⟨rfl, hv⟩ | ⟨rfl, hv⟩
      · left; refine ⟨rfl, ?_⟩
        rcases Bool.or_eq_true _ _ ▸ hq with hq | hq
        · have : q = 0 := by simpa using hq
          simp [this, hv]
        · have : q < 0 := by simpa using hq
          have : (q : ℝ) < 0 := by exact_mod_cast this
          linarith
      · right; refine ⟨rfl, ?_⟩
        rcases Bool.or_eq_true _ _ ▸ hq with hq | hq
        · have : q = 0 := by simpa using hq
          simp [this, hv]
        · have : ¬ q < 0 := by simpa using hq
          have : (0 : ℝ) ≤ q := by exact_mod_cast not_lt.mp this
          linarith
    · cases h
  case signed.signed m n =>
    split at h
    · cases h
      rename_i hmn
      have hmn : m = n := by simpa using hmn
      subst hmn
      obtain ⟨u, rfl, hu0, hus⟩ := ha
      obtain ⟨v, rfl, hv0, hvs⟩ := hb
      apply holds_signed_mk
      rcases sign_cases u m hu0 hus with ⟨rfl, hu⟩ | ⟨rfl, hu⟩ <;>
        rcases sign_cases v _ hv0 hvs with ⟨h1, hv⟩ | ⟨h1, hv⟩ <;> simp_all <;> linarith
    · cases h

theorem mul_sound {a b c : V} {x y : Option ℝ} (ha : Holds a x) (hb : Holds b y) (h : mul a b = some c) :
    ∃ u v, x = some u ∧ y = some v ∧ Holds c (some (u * v)) := by
  have prod : ∀ (q : ℚ) (n : Bool) (v : ℝ), v ≠ 0 → (v < 0 ↔ n = true) →
      Holds (if q == 0 then .exact 0 else .signed (n != decide (q < 0))) (some ((q : ℝ) * v)) := by
    intro q n v h0 hs
    by_cases hq : q = 0
    · simp [hq, Holds]
    · simp only [hq, beq_iff_eq, ite_false]
      apply holds_signed_mk
      have hq' : (q : ℝ) ≠ 0 := by exact_mod_cast hq
      rcases lt_or_gt_of_ne hq with hq0 | hq0 <;>
        rcases sign_cases v n h0 hs with ⟨rfl, hv⟩ | ⟨rfl, hv⟩
      · right; exact ⟨by simp [hq0], mul_pos_of_neg_of_neg (by exact_mod_cast hq0) hv⟩
      · left; exact ⟨by simp [hq0], mul_neg_of_neg_of_pos (by exact_mod_cast hq0) hv⟩
      · left; exact ⟨by simp [not_lt.mpr hq0.le], mul_neg_of_pos_of_neg (by exact_mod_cast hq0) hv⟩
      · right; exact ⟨by simp [not_lt.mpr hq0.le], mul_pos (by exact_mod_cast hq0) hv⟩
  cases a <;> cases b <;> simp only [mul] at h <;> cases h
  case exact.exact q r =>
    simp only [Holds] at ha hb; subst ha; subst hb
    exact ⟨q, r, rfl, rfl, by simp [Holds]⟩
  case exact.signed q n =>
    simp only [Holds] at ha; subst ha
    obtain ⟨v, rfl, h0, hs⟩ := hb
    exact ⟨q, v, rfl, rfl, prod q n v h0 hs⟩
  case signed.exact n q =>
    simp only [Holds] at hb; subst hb
    obtain ⟨v, rfl, h0, hs⟩ := ha
    exact ⟨v, q, rfl, rfl, by rw [mul_comm]; exact prod q n v h0 hs⟩
  case signed.signed m n =>
    obtain ⟨u, rfl, hu0, hus⟩ := ha
    obtain ⟨v, rfl, hv0, hvs⟩ := hb
    refine ⟨u, v, rfl, rfl, holds_signed_mk _ _ ?_⟩
    rcases sign_cases u m hu0 hus with ⟨rfl, hu⟩ | ⟨rfl, hu⟩ <;>
      rcases sign_cases v n hv0 hvs with ⟨rfl, hv⟩ | ⟨rfl, hv⟩
    · right; exact ⟨rfl, mul_pos_of_neg_of_neg hu hv⟩
    · left; exact ⟨rfl, mul_neg_of_neg_of_pos hu hv⟩
    · left; exact ⟨rfl, mul_neg_of_pos_of_neg hu hv⟩
    · right; exact ⟨rfl, mul_pos hu hv⟩

theorem inv_sound {a c : V} {x : Option ℝ} (ha : Holds a x) (h : inv a = some c) :
    ∃ u, x = some u ∧ Holds c (some u⁻¹) := by
  cases a with
  | exact q =>
    simp only [inv] at h
    split at h
    · cases h
    · cases h; simp only [Holds] at ha; subst ha; exact ⟨q, rfl, by simp [Holds]⟩
  | ninf => cases h
  | signed n =>
    cases h
    obtain ⟨y, rfl, h0, hs⟩ := ha
    refine ⟨y, rfl, holds_signed_mk _ _ ?_⟩
    rcases sign_cases y n h0 hs with ⟨rfl, hy⟩ | ⟨rfl, hy⟩
    · exact Or.inl ⟨rfl, inv_lt_zero.mpr hy⟩
    · exact Or.inr ⟨rfl, inv_pos.mpr hy⟩

/-- exp at a finite entry, 0 at the mask's -∞. -/
theorem exp_sound {a : V} {x : Option ℝ} (ha : Holds a x) : Holds (exp a) (some (x.elim 0 Real.exp)) := by
  cases a with
  | exact q =>
    simp only [Holds] at ha; subst ha
    by_cases hq : q = 0
    · subst hq; simp [exp, Holds]
    · simp only [exp, beq_iff_eq, hq, ite_false]
      exact holds_signed_mk _ _ (Or.inr ⟨rfl, Real.exp_pos _⟩)
  | ninf => simp only [Holds] at ha; subst ha; simp [exp, Holds]
  | signed n =>
    obtain ⟨y, rfl, -, -⟩ := ha
    exact holds_signed_mk _ _ (Or.inr ⟨rfl, Real.exp_pos _⟩)

theorem max2_sound {a b c : V} {x y : Option ℝ} (ha : Holds a x) (hb : Holds b y) (h : max2 a b = some c) :
    Holds c (emax x y) := by
  cases a <;> cases b <;> simp only [max2] at h
  case exact.exact q r =>
    cases h; simp only [Holds] at ha hb ⊢; subst ha; subst hb
    split <;> rename_i hqr <;> simp [emax]
    · exact_mod_cast hqr
    · exact_mod_cast (le_of_lt (not_le.mp hqr))
  case exact.ninf => cases h; simp only [Holds] at ha hb; subst ha; subst hb; simp [emax, Holds]
  case ninf.exact => cases h; simp only [Holds] at ha hb; subst ha; subst hb; simp [emax, Holds]
  case ninf.ninf => cases h; simp only [Holds] at ha hb ⊢; subst ha; subst hb; rfl
  case ninf.signed => cases h; simp only [Holds] at ha; subst ha; obtain ⟨v, rfl, hv⟩ := hb; exact ⟨v, rfl, hv⟩
  case signed.ninf => cases h; simp only [Holds] at hb; subst hb; obtain ⟨v, rfl, hv⟩ := ha; exact ⟨v, rfl, hv⟩
  case signed.signed m n =>
    cases h
    obtain ⟨u, rfl, hu0, hus⟩ := ha
    obtain ⟨v, rfl, hv0, hvs⟩ := hb
    apply holds_signed_mk
    rcases sign_cases u m hu0 hus with ⟨rfl, hu⟩ | ⟨rfl, hu⟩ <;>
      rcases sign_cases v n hv0 hvs with ⟨rfl, hv⟩ | ⟨rfl, hv⟩
    · left; exact ⟨rfl, max_lt hu hv⟩
    · right; exact ⟨rfl, lt_max_of_lt_right hv⟩
    · right; exact ⟨rfl, lt_max_of_lt_left hu⟩
    · right; exact ⟨rfl, lt_max_of_lt_left hu⟩
  case exact.signed q n =>
    cases n <;> simp only at h <;> split at h <;> cases h <;> rename_i hq <;>
      simp only [Holds] at ha <;> subst ha <;> obtain ⟨v, rfl, h0, hs⟩ := hb
    · have hv : 0 < v := by rcases sign_cases v false h0 hs with ⟨h, _⟩ | ⟨_, h⟩ <;> simp_all
      exact holds_signed_mk _ _ (Or.inr ⟨rfl, lt_max_of_lt_right hv⟩)
    · have hv : v < 0 := hs.mpr rfl
      have : (0 : ℝ) ≤ q := by exact_mod_cast hq
      simp [emax, Holds, max_eq_left (by linarith : v ≤ (q : ℝ))]
  case signed.exact n q =>
    cases n <;> simp only at h <;> split at h <;> cases h <;> rename_i hq <;>
      simp only [Holds] at hb <;> subst hb <;> obtain ⟨v, rfl, h0, hs⟩ := ha
    · have hv : 0 < v := by rcases sign_cases v false h0 hs with ⟨h, _⟩ | ⟨_, h⟩ <;> simp_all
      exact holds_signed_mk _ _ (Or.inr ⟨rfl, lt_max_of_lt_left hv⟩)
    · have hv : v < 0 := hs.mpr rfl
      have : (0 : ℝ) ≤ q := by exact_mod_cast hq
      simp [emax, Holds, max_eq_right (by linarith : v ≤ (q : ℝ))]

private theorem esum_append (xs ys : List (Option ℝ)) : esum (xs ++ ys) = eadd (esum xs) (esum ys) := by
  induction xs with
  | nil =>
    show esum ys = eadd (some 0) (esum ys)
    cases esum ys <;> simp [eadd]
  | cons x xs ih =>
    simp only [List.cons_append, esum, List.foldr_cons] at ih ⊢
    rw [ih]
    cases x <;> cases List.foldr eadd (some 0) xs <;> cases List.foldr eadd (some 0) ys <;> simp [eadd, add_assoc]

private theorem emaxl_append (xs ys : List (Option ℝ)) : emaxl (xs ++ ys) = emax (emaxl xs) (emaxl ys) := by
  induction xs with
  | nil =>
    show emaxl ys = emax none (emaxl ys)
    cases emaxl ys <;> rfl
  | cons x xs ih =>
    simp only [List.cons_append, emaxl, List.foldr_cons] at ih ⊢
    rw [ih]
    cases x <;> cases List.foldr emax none xs <;> cases List.foldr emax none ys <;> simp [emax, max_assoc]

private theorem esum_exact (q : ℝ) (xs : List (Option ℝ)) (h : ∀ x ∈ xs, x = some q) :
    esum xs = some (xs.length * q) := by
  induction xs with
  | nil => simp [esum]
  | cons x xs ih =>
    rw [h x (by simp)]
    have := ih fun y hy => h y (by simp [hy])
    simp only [esum, List.foldr_cons] at this ⊢
    rw [this]
    simp only [eadd, List.length_cons, Nat.cast_add, Nat.cast_one]
    ring_nf

private theorem esum_none (xs : List (Option ℝ)) (h : none ∈ xs) : esum xs = none := by
  induction xs with
  | nil => simp at h
  | cons x xs ih =>
    simp only [esum, List.foldr_cons]
    rcases List.mem_cons.mp h with rfl | h
    · rfl
    · have := ih h
      simp only [esum] at this
      rw [this]; cases x <;> rfl

private theorem esum_signed (n : Bool) (xs : List (Option ℝ)) (hne : xs ≠ [])
    (h : ∀ x ∈ xs, Holds (.signed n) x) : Holds (.signed n) (esum xs) := by
  induction xs with
  | nil => exact absurd rfl hne
  | cons x xs ih =>
    obtain ⟨u, rfl, hu0, hus⟩ := h x (by simp)
    by_cases hxs : xs = []
    · subst hxs; exact ⟨u, by simp [esum, eadd], hu0, hus⟩
    obtain ⟨w, hw, hw0, hws⟩ := ih hxs fun y hy => h y (by simp [hy])
    simp only [esum, List.foldr_cons] at hw ⊢
    rw [hw]
    apply holds_signed_mk
    rcases sign_cases u n hu0 hus with ⟨rfl, hu⟩ | ⟨rfl, hu⟩ <;>
      rcases sign_cases w _ hw0 hws with ⟨h1, hw⟩ | ⟨h1, hw⟩ <;> simp_all <;> linarith

/-- A sum of one or more entries of one value: `count`, when not 0, is their number. -/
theorem repeated_sound (v : V) (xs : List (Option ℝ)) (hne : xs ≠ []) (hall : ∀ x ∈ xs, Holds v x)
    (count : Nat) (hc : count = 0 ∨ count = xs.length) : Holds (v.repeated count) (esum xs) := by
  obtain ⟨x, hx⟩ := List.exists_mem_of_ne_nil xs hne
  cases v with
  | ninf =>
    have : none ∈ xs := by have := hall x hx; simp only [Holds] at this; exact this ▸ hx
    simp [V.repeated, Holds, esum_none xs this]
  | signed n => exact esum_signed n xs hne hall
  | exact q =>
    rw [esum_exact q xs hall]
    have hk : (0 : ℝ) < xs.length := by exact_mod_cast List.length_pos_iff.mpr hne
    rcases hc with rfl | rfl
    · by_cases hq : q = 0
      · simp [V.repeated, hq, Holds]
      · simp only [V.repeated, bne_self_eq_false, Bool.false_eq_true, ite_false, hq, beq_iff_eq]
        apply holds_signed_mk
        rcases lt_or_gt_of_ne hq with hq0 | hq0
        · left; exact ⟨by simp [hq0], mul_neg_of_pos_of_neg hk (by exact_mod_cast hq0)⟩
        · right; exact ⟨by simp [not_lt.mpr hq0.le], mul_pos hk (by exact_mod_cast hq0)⟩
    · have : xs.length ≠ 0 := List.length_pos_iff.mpr hne |>.ne'
      simp [V.repeated, Holds, this]

/-- The largest of one or more entries of one value. -/
theorem max_sound (v : V) (xs : List (Option ℝ)) (hne : xs ≠ []) (hall : ∀ x ∈ xs, Holds v x) :
    Holds v (emaxl xs) := by
  induction xs with
  | nil => exact absurd rfl hne
  | cons x xs ih =>
    have hx := hall x (by simp)
    by_cases hxs : xs = []
    · subst hxs
      cases v with
      | exact q => simp only [Holds] at hx ⊢; subst hx; rfl
      | ninf => simp only [Holds] at hx ⊢; subst hx; rfl
      | signed n => obtain ⟨u, rfl, hu⟩ := hx; exact ⟨u, rfl, hu⟩
    have hr := ih hxs fun y hy => hall y (by simp [hy])
    simp only [emaxl, List.foldr_cons] at hr ⊢
    cases v with
    | exact q => simp only [Holds] at hx hr ⊢; rw [hx, hr]; simp [emax]
    | ninf => simp only [Holds] at hx hr ⊢; rw [hx, hr]; rfl
    | signed n =>
      obtain ⟨u, rfl, hu0, hus⟩ := hx
      obtain ⟨w, hw, hw0, hws⟩ := hr
      rw [hw]
      apply holds_signed_mk
      rcases sign_cases u n hu0 hus with ⟨rfl, hu⟩ | ⟨rfl, hu⟩ <;>
        rcases sign_cases w _ hw0 hws with ⟨h1, hw⟩ | ⟨h1, hw⟩ <;> simp_all

/-- The mean of one or more entries of one value. -/
theorem mean_sound (v : V) (xs : List (Option ℝ)) (hne : xs ≠ []) (hall : ∀ x ∈ xs, Holds v x) :
    Holds v ((esum xs).map (· / xs.length)) := by
  have hk : (0 : ℝ) < xs.length := by exact_mod_cast List.length_pos_iff.mpr hne
  obtain ⟨x, hx⟩ := List.exists_mem_of_ne_nil xs hne
  cases v with
  | exact q =>
    rw [esum_exact q xs hall]
    simp only [Holds, Option.map_some, Option.some.injEq]
    field_simp
  | ninf =>
    have : none ∈ xs := by have := hall x hx; simp only [Holds] at this; exact this ▸ hx
    simp [Holds, esum_none xs this]
  | signed n =>
    obtain ⟨y, hy, h0, hsg⟩ := esum_signed n xs hne hall
    rw [hy]
    apply holds_signed_mk
    rcases sign_cases y n h0 hsg with ⟨rfl, h⟩ | ⟨rfl, h⟩
    · exact Or.inl ⟨rfl, div_neg_of_neg_of_pos h hk⟩
    · exact Or.inr ⟨rfl, div_pos h hk⟩

theorem mixedReduce_spec {how : String} {x : C} {w : Bool} {b : V} (h : mixedReduce how x w = some b) :
    combine how x.t x.f = some b ∧ one how 0 x.t = some b ∧ (w = false → one how 0 x.f = some b) := by
  simp only [mixedReduce, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
  obtain ⟨both, hb, t, ht, f, hf, h⟩ := h
  split at h
  · rename_i hc
    cases h
    simp only [Bool.and_eq_true, beq_iff_eq, Bool.or_eq_true] at hc
    refine ⟨hb, hc.1 ▸ ht, fun hw => ?_⟩
    rcases hc.2 with hw' | hf'
    · simp_all
    · exact hf' ▸ hf
  · cases h

/-- A sum over groups mixing the predicate's classes: true entries `ts`, false `fs`, one or more, with a true one
    under a witness. Every composition the rule allows agrees, so it holds of the group. -/
theorem mixed_sum_sound (x : C) (w : Bool) (b : V) (ts fs : List (Option ℝ))
    (ht : ∀ v ∈ ts, Holds x.t v) (hf : ∀ v ∈ fs, Holds x.f v) (hw : w = true → ts ≠ [])
    (hne : ts ++ fs ≠ []) (h : mixedReduce "sum" x w = some b) : Holds b (esum (ts ++ fs)) := by
  obtain ⟨hc, h1, h2⟩ := mixedReduce_spec h
  simp only [one, Option.some.injEq] at h1 h2
  simp only [combine] at hc
  rw [esum_append]
  by_cases hts : ts = []
  · subst hts
    have hfs : fs ≠ [] := by simpa using hne
    have hwf : w = false := by cases w <;> simp_all
    rw [← h2 hwf]
    have := repeated_sound x.f fs hfs hf 0 (Or.inl rfl)
    show Holds _ (eadd (some 0) _)
    cases hz : esum fs <;> rw [hz] at this <;> simpa [eadd] using this
  by_cases hfs : fs = []
  · subst hfs
    rw [← h1]
    have := repeated_sound x.t ts hts ht 0 (Or.inl rfl)
    show Holds _ (eadd _ (some 0))
    cases hz : esum ts <;> rw [hz] at this <;> simpa [eadd] using this
  · exact add_sound (repeated_sound x.t ts hts ht 0 (Or.inl rfl)) (repeated_sound x.f fs hfs hf 0 (Or.inl rfl)) hc

/-- A max over groups mixing the predicate's classes, as `mixed_sum_sound`. -/
theorem mixed_max_sound (x : C) (w : Bool) (b : V) (ts fs : List (Option ℝ))
    (ht : ∀ v ∈ ts, Holds x.t v) (hf : ∀ v ∈ fs, Holds x.f v) (hw : w = true → ts ≠ [])
    (hne : ts ++ fs ≠ []) (h : mixedReduce "max" x w = some b) : Holds b (emaxl (ts ++ fs)) := by
  obtain ⟨hc, h1, h2⟩ := mixedReduce_spec h
  simp only [one, Option.some.injEq] at h1 h2
  simp only [combine] at hc
  rw [emaxl_append]
  by_cases hts : ts = []
  · subst hts
    have hfs : fs ≠ [] := by simpa using hne
    have hwf : w = false := by cases w <;> simp_all
    rw [← h2 hwf]
    exact max_sound x.f fs hfs hf
  by_cases hfs : fs = []
  · subst hfs
    rw [← h1]
    have := max_sound x.t ts hts ht
    show Holds _ (emax _ none)
    cases hz : emaxl ts <;> rw [hz] at this <;> simpa [emax] using this
  · exact max2_sound (max_sound x.t ts hts ht) (max_sound x.f fs hfs hf) hc

/-- The witness is granted only to `i <= j` on bare coordinates, the one relation of the program. -/
theorem predicate_witness {p : Program} {fixed : List (Nat × Fixed)} {r : Pred}
    (h : predicate p fixed = some (some r)) (hw : r.witness = true) :
    ∃ i j, r.axes = some (i, j) ∧
      p.nodes.filterMap (fun n => match n.op with | .relation o i j l r => some (o, i, j, l, r) | _ => none) =
        [("<=", i, j, 0, 0)] := by
  unfold predicate at h
  dsimp only at h
  split at h
  · cases h
  · rename_i o i j l r' hrel _
    cases h
    simp only [Bool.and_eq_true, beq_iff_eq] at hw
    obtain ⟨⟨rfl, rfl⟩, rfl⟩ := hw
    exact ⟨i, j, rfl, hrel⟩
  · cases h
    cases hw
  · cases h

theorem witnessed_spec {r : Pred} {axes : List Nat} {groups left right : Nat}
    (h : witnessed r axes groups left right = true) :
    r.witness = true ∧ groups = 1 ∧ left ∈ axes ∧ right ∉ axes := by
  simpa [witnessed, and_assoc] using h

/-- The whole left axis (extent n > 0) at right coordinate j, in order: its true entries `i <= j`, then its false. -/
private theorem group_split (n j : Nat) (e : Nat → Option ℝ) :
    (List.range n).map e =
      (List.range' 0 (min n (j + 1))).map e ++ (List.range' (min n (j + 1)) (n - min n (j + 1))).map e := by
  rw [← List.map_append, List.range_eq_range']
  congr 1
  have := List.range'_append (s := 0) (m := min n (j + 1)) (n := n - min n (j + 1)) (step := 1)
  simp only [Nat.one_mul, Nat.zero_add] at this
  rw [this]
  congr 1
  omega

private theorem group_holds {x : C} {n j : Nat} {e : Nat → Option ℝ}
    (ht : ∀ i < n, i ≤ j → Holds x.t (e i)) (hf : ∀ i < n, ¬i ≤ j → Holds x.f (e i)) :
    (∀ v ∈ (List.range' 0 (min n (j + 1))).map e, Holds x.t v) ∧
      (∀ v ∈ (List.range' (min n (j + 1)) (n - min n (j + 1))).map e, Holds x.f v) := by
  constructor
  · intro v hv
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hv
    have := List.mem_range'_1.mp hi
    exact ht i (by omega) (by omega)
  · intro v hv
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hv
    have := List.mem_range'_1.mp hi
    exact hf i (by omega) (by omega)

private theorem group_true (n j : Nat) (hn : 0 < n) (e : Nat → Option ℝ) :
    (List.range' 0 (min n (j + 1))).map e ≠ [] := by
  have : 0 < min n (j + 1) := by omega
  intro h
  have := congrArg List.length h
  simp at this
  omega

/-- A witnessed sum (`witnessed`: one group, the whole left axis of `i <= j`, extent n > 0, at right coordinate j):
    `mixed_sum_sound` with its witness premise discharged by the entry i = 0. -/
theorem witnessed_sum_sound (x : C) (b : V) (n j : Nat) (hn : 0 < n) (e : Nat → Option ℝ)
    (ht : ∀ i < n, i ≤ j → Holds x.t (e i)) (hf : ∀ i < n, ¬i ≤ j → Holds x.f (e i))
    (h : mixedReduce "sum" x true = some b) : Holds b (esum ((List.range n).map e)) := by
  rw [group_split n j e]
  have hne := group_true n j hn e
  exact mixed_sum_sound x true b _ _ (group_holds ht hf).1 (group_holds ht hf).2 (fun _ => hne)
    (by simp [hne]) h

/-- A witnessed max, as `witnessed_sum_sound`. -/
theorem witnessed_max_sound (x : C) (b : V) (n j : Nat) (hn : 0 < n) (e : Nat → Option ℝ)
    (ht : ∀ i < n, i ≤ j → Holds x.t (e i)) (hf : ∀ i < n, ¬i ≤ j → Holds x.f (e i))
    (h : mixedReduce "max" x true = some b) : Holds b (emaxl ((List.range n).map e)) := by
  rw [group_split n j e]
  have hne := group_true n j hn e
  exact mixed_max_sound x true b _ _ (group_holds ht hf).1 (group_holds ht hf).2 (fun _ => hne)
    (by simp [hne]) h

end TensorEngine.Core.Scalar.Onset
