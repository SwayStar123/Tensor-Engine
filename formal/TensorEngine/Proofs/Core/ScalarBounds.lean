import Mathlib.Tactic.Ring
import TensorEngine.Core.ScalarBounds
import TensorEngine.Proofs.Core.Scalar

namespace TensorEngine.Core.Scalar

variable {m : Multiplier} {t : ℝ}

noncomputable def Multiplier.coeff (m : Multiplier) (t : ℝ) : ℝ :=
  m.base * (if m.divides then t⁻¹ else t)

/-- The same positive lower and finite upper constants work at every size and
    coordinate, even for signed tables or division by a selected entry. -/
theorem known_sound (m : Multiplier) (ok : m.known) :
    ∃ a b : ℝ, 0 < a ∧ ∀ t : ℝ, m.lo ≤ t → t ≤ m.hi → m.minAbs ≤ |t| →
      t ≠ 0 ∧ a ≤ |m.coeff t| ∧ |m.coeff t| ≤ b := by
  obtain ⟨hb, ha⟩ := of_decide_eq_true ok
  have hc : 0 < |(m.base : ℝ)| := abs_pos.mpr (by exact_mod_cast hb)
  have hl : (0 : ℝ) < m.minAbs := by exact_mod_cast ha
  let u := max (m.minAbs : ℝ) (max (-(m.lo : ℝ)) (m.hi : ℝ))
  have hu : 0 < u := hl.trans_le (le_max_left _ _)
  have upper (t : ℝ) (l : m.lo ≤ t) (h : t ≤ m.hi) : |t| ≤ u := by
    apply le_trans _ (le_max_right _ _)
    exact abs_le.mpr ⟨neg_le.mp (le_max_of_le_left (neg_le_neg l)), le_max_of_le_right h⟩
  by_cases div : m.divides
  · refine ⟨_, |(m.base : ℝ)| * (m.minAbs : ℝ)⁻¹, mul_pos hc (inv_pos.mpr hu), fun t l h ht => ⟨abs_pos.mp (hl.trans_le ht), ?_, ?_⟩⟩
    · simp only [Multiplier.coeff, div, ↓reduceIte, abs_mul, abs_inv]
      exact mul_le_mul_of_nonneg_left ((inv_le_inv₀ hu (hl.trans_le ht)).mpr (upper t l h)) hc.le
    · simp only [Multiplier.coeff, div, ↓reduceIte, abs_mul, abs_inv]
      exact mul_le_mul_of_nonneg_left ((inv_le_inv₀ (hl.trans_le ht) hl).mpr ht) hc.le
  · refine ⟨_, |(m.base : ℝ)| * u, mul_pos hc hl, fun t l h ht => ⟨abs_pos.mp (hl.trans_le ht), ?_⟩⟩
    simp only [Multiplier.coeff, div, abs_mul]
    exact ⟨mul_le_mul_of_nonneg_left ht hc.le, mul_le_mul_of_nonneg_left (upper t l h) hc.le⟩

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
      ∀ r x p : ℝ, 0 < r → 0 < p * x → 0 < (s * p) * (x * (m.coeff t * r)) := by
  rcases Bool.or_eq_true_iff.mp (Bool.and_eq_true_iff.mp ok).2 with p | n
  · refine ⟨1, Or.inl rfl, fun t l h r x w hr hx => ?_⟩
    rw [mul_assoc, ← mul_assoc w]
    exact mul_pos one_pos (mul_pos hx (mul_pos ((coeff_sound l h).pos p) hr))
  · refine ⟨-1, Or.inr rfl, fun t l h r x w hr hx => ?_⟩
    rw [mul_assoc, ← mul_assoc w]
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

/-- The conditional expectation at an arbitrary value of the conditioning variables.
    Only linearity, constants and equality of the two reflected expectations are needed. -/
theorem shiftedMean_sound {Ω : Type} (E : (Ω → ℝ) → ℝ)
    (add : ∀ f g, E (fun w => f w + g w) = E f + E g)
    (const : ∀ c, E (fun _ => c) = c) (f : Ω → ℝ) (reflection : Bool) (x c : ℚ)
    (source : if reflection then ∃ g, E g = E f ∧ ∀ w, f w + g w = (x : ℝ)
              else E f = (x : ℝ)) :
    E (fun w => f w + (c : ℝ)) = (shiftedMean reflection x c : ℝ) := by
  rw [add f (fun _ => _), const]
  unfold shiftedMean
  split
  · next h =>
      simp only [h, ↓reduceIte] at source
      obtain ⟨g, hg, pair⟩ := source
      have eq := add f g
      simp only [pair, const, hg] at eq
      push_cast
      linarith
  · next h =>
      simp only [h, Bool.false_eq_true, ↓reduceIte] at source
      rw [source, Rat.cast_add]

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
