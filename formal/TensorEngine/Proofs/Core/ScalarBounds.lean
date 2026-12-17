import Mathlib.Tactic.Ring
import TensorEngine.Core.ScalarBounds
import TensorEngine.Proofs.Core.Scalar

namespace TensorEngine.Core.Scalar

variable {m : Multiplier} {t : ℝ}

noncomputable def Multiplier.coeff (m : Multiplier) (t : ℝ) : ℝ :=
  m.base * (if m.divides then t⁻¹ else t)

theorem known_sound (h : m.minAbs ≤ |t|) (ok : m.known) : m.coeff t ≠ 0 := by
  obtain ⟨hb, ha⟩ := of_decide_eq_true ok
  have ht := abs_pos.mp (lt_of_lt_of_le (by exact_mod_cast ha : (0 : ℝ) < m.minAbs) h)
  apply mul_ne_zero (by exact_mod_cast hb : (m.base : ℝ) ≠ 0)
  split
  · exact inv_ne_zero ht
  · exact ht

theorem coeff_sound (lo : m.lo ≤ t) (hi : t ≤ m.hi) : Holds m.sign (m.coeff t) := by
  have a : Holds (rowSign m.base m.base) (m.base : ℝ) := rowSign_sound le_rfl le_rfl
  have b : Holds (rowSign m.lo m.hi) (if m.divides then t⁻¹ else t) := by
    have h := rowSign_sound lo hi
    split
    · exact ⟨fun p => inv_nonneg.mpr (h.nn p), fun p => inv_nonpos.mpr (h.np p),
        fun p => inv_pos.mpr (h.pos p), fun p => inv_neg''.mpr (h.neg p)⟩
    · exact h
  have weak : Holds ((rowSign m.base m.base).mul (rowSign m.lo m.hi)) (m.coeff t) :=
    a.mul b ⟨id, id⟩
  unfold Multiplier.sign
  split
  · constructor <;> simp
  refine ⟨weak.nn, weak.np, ?_, ?_⟩
  · simp only [Bool.or_eq_true, Bool.and_eq_true]
    rintro (p | p)
    · exact mul_pos (a.pos p.1) (b.pos p.2)
    · exact mul_pos_of_neg_of_neg (a.neg p.1) (b.neg p.2)
  · simp only [Bool.or_eq_true, Bool.and_eq_true]
    rintro (p | p)
    · exact mul_neg_of_neg_of_pos (a.neg p.1) (b.pos p.2)
    · exact mul_neg_of_pos_of_neg (a.pos p.1) (b.neg p.2)

/-- A single strict sign for the entire table (including selections) at every
    positive scale. The sign need not agree with the producer's. -/
theorem carriesStrict_sound (m : Multiplier) (ok : carriesStrict m) :
    ∃ s : ℝ, (s = 1 ∨ s = -1) ∧ ∀ t : ℝ, m.lo ≤ t → t ≤ m.hi →
      ∀ r x : ℝ, 0 < r → 0 < x → 0 < s * (x * (m.coeff t * r)) := by
  rcases Bool.or_eq_true_iff.mp (Bool.and_eq_true_iff.mp ok).2 with p | n
  · refine ⟨1, Or.inl rfl, fun t l h r x hr hx => ?_⟩
    exact mul_pos one_pos (mul_pos hx (mul_pos ((coeff_sound l h).pos p) hr))
  · refine ⟨-1, Or.inr rfl, fun t l h r x hr hx => ?_⟩
    exact mul_pos_of_neg_of_neg neg_one_lt_zero
      (mul_neg_of_pos_of_neg hx (mul_neg_of_neg_of_pos ((coeff_sound l h).neg n) hr))

/-- The factor on a sum includes any count correction. A positive floor needs a
    lower bound on count times that factor; a pointwise product has count one. -/
theorem scaled_sound {s : Sign} {growth : Bool} (lo : m.lo ≤ t) (hi : t ≤ m.hi)
    (xs : List ℝ) (ne : xs ≠ []) (hs : ∀ x ∈ xs, Holds s x)
    {r : ℝ} (hr : 0 < r) :
    Holds (scaled m s growth) (xs.sum * (m.coeff t * r)) ∧
    ((scaled m s growth).pos → ∀ a b : ℝ, 0 < a → 0 < b →
      (∀ x ∈ xs, a ≤ x) → (growth → b ≤ xs.length * r) →
      0 < a * b * m.coeff t ∧ a * b * m.coeff t ≤ xs.sum * (m.coeff t * r)) := by
  have x := sum_sound xs ne hs
  have c := coeff_sound lo hi
  have d : Holds m.sign (m.coeff t * r) :=
    ⟨fun p => mul_nonneg (c.nn p) hr.le, fun p => mul_nonpos_of_nonpos_of_nonneg (c.np p) hr.le,
     fun p => mul_pos (c.pos p) hr, fun p => mul_neg_of_neg_of_pos (c.neg p) hr⟩
  have weak : Holds (s.mul m.sign) (xs.sum * (m.coeff t * r)) := x.mul d ⟨id, id⟩
  constructor
  · refine ⟨weak.nn, weak.np, ?_, weak.neg⟩
    simp only [scaled, Bool.and_eq_true]
    exact fun p => mul_pos (x.pos p.1.1) (d.pos p.1.2)
  simp only [scaled, Bool.and_eq_true]
  intro p a b ha hb lower grow
  have hc := c.pos p.1.2
  have aux : ∀ ys : List ℝ, (∀ y ∈ ys, a ≤ y) → a * ys.length ≤ ys.sum := by
    intro ys
    induction ys with
    | nil => simp
    | cons y ys ih =>
      simp only [List.forall_mem_cons, List.length_cons, Nat.cast_add, Nat.cast_one, List.sum_cons]
      intro h
      rw [mul_add, mul_one, add_comm]
      exact add_le_add h.1 (ih h.2)
  refine ⟨mul_pos (mul_pos ha hb) hc, ?_⟩
  calc
    _ ≤ a * (xs.length * r) * m.coeff t :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (grow p.2) ha.le) hc.le
    _ = a * xs.length * (m.coeff t * r) := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_right (aux xs lower) (mul_pos hc hr).le

theorem strictImage_sound {p f : Bool} {x : ℝ} (act : p → 0 < x)
    (floor : f → ∃ a : ℝ, 0 < a ∧ a ≤ x) (ok : strictImage p f) : 0 < x := by
  rcases Bool.or_eq_true_iff.mp ok with h | h
  · exact act h
  obtain ⟨_, ha, hx⟩ := floor h
  exact ha.trans_le hx

theorem evenPart_sound {a b : ℚ} (ok : evenPart a b) : (a : ℝ) + b ≠ 0 := by
  exact_mod_cast (of_decide_eq_true ok : a + b ≠ 0)

/-- Negative answers exclude every registered flat piece / break and every competitive
    winner, even if an eligibility mask admits fewer than its supplied upper bound. -/
theorem hazards_sound (xs : List Hazard) (h : Hazard) (mem : h ∈ xs) :
    (¬(hazards xs).1 → match h with
      | .image n _ => n = 0
      | .clamp => True
      | .selection all => all = true
      | .maximum cap => ∀ n : Nat, (∀ c ∈ cap, n ≤ c) → n ≤ 1) ∧
    (¬(hazards xs).2 → match h with
      | .image _ n => n = 0
      | .clamp => False
      | .selection all => all = true
      | .maximum cap => ∀ n : Nat, (∀ c ∈ cap, n ≤ c) → n ≤ 1) := by
  have miss (f : Hazard → Bool) (no : ¬xs.any f) : ¬f h :=
    fun p => no (List.any_eq_true.mpr ⟨h, mem, p⟩)
  unfold hazards
  apply And.intro <;> intro no <;> have hh := miss _ no <;> cases h <;>
    simp_all [Hazard.kink, Hazard.dead]
  all_goals
    rename_i cap
    cases cap <;> simp_all
    omega

end TensorEngine.Core.Scalar
