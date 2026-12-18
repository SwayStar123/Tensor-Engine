import Mathlib.Basic.Real.Basic
import TensorEngine.Core.InitMoment

namespace TensorEngine.Core.InitMoment

/-- Energies of the state (or its mean), transport and write. The cross moment vanishes
    by the supplied conditional flip; the premised transport inequality comes from
    STREAM_MEAN_RETENTION, with its spread and logit hypotheses, not from column sums. -/
theorem retain_sound {c e b n : Bool} (ok : retain c e b n ≠ .unknown)
    {x y t w cross ρ : ℝ} (energy : y = t + w + cross) (pos : 0 ≤ w)
    (flip : c → cross = 0) (whole : e → t = x) (share : b → n → ρ * x ≤ t) :
    (if retain c e b n = .whole then x else ρ * x) ≤ y ∧
    (retain c e b n = .share → b ∧ n) := by
  have hc : c := by cases c <;> simp_all [retain]
  have ht : t ≤ y := by rw [energy, flip hc, add_zero]; exact le_add_of_nonneg_right pos
  by_cases he : e
  · rw [whole he] at ht
    simp [retain, hc, he, ht]
  · have hbn : b ∧ n := by simpa [retain, hc, he] using ok
    simp [retain, hc, he, hbn.1, hbn.2, (share hbn.1 hbn.2).trans ht]

/-- Slice witnesses separate every pair of distinct entries in the row, not
    merely adjacent entries. Independence is conditional on the input. -/
theorem projected_sound {row slices : List Nat} {fresh lookup padded : Bool}
    (h : projected row slices fresh lookup padded)
    {α : Type} (draw : (Nat → Nat) → α)
    (slice : ∀ k ∈ slices, ∀ i j, i k ≠ j k → draw i ≠ draw j) :
    fresh ∧ (lookup → padded = false) ∧
    ∀ i j, (∃ k ∈ row, i k ≠ j k) → draw i ≠ draw j := by
  simp [projected, List.all_eq_true] at h
  refine ⟨h.1.1, by grind, ?_⟩
  rintro i j ⟨k, hk, ne⟩
  exact slice k (h.2 k hk) i j ne

/-- A carried coordinate with a shared or too-small fan must alias. -/
theorem apart_sound (a : Axis) (h : apart a) (shared : a.carried) :
    a.fits ∧ a.correlated = false := by
  simpa [apart, shared] using h

/-- The selected support determines the squared norm in the projection law.
    Concentration is an external hypothesis conditional on the nested scales. -/
theorem normRead_sound {α β γ : Type} {lookup grows : Bool}
    (nested : α → β) (energy : α → γ)
    (unit : lookup → ∀ i j, energy i = energy j)
    (lln : grows → ∀ i j, nested i = nested j → energy i = energy j)
    (i j : α) (h : match normRead lookup grows with
      | .none => True
      | .nested => nested i = nested j
      | .all => i = j) : energy i = energy j := by
  cases lookup <;> cases grows <;> simp [normRead] at h
  · rw [h]
  · exact lln rfl i j h
  all_goals exact unit rfl i j

/-- Compare two realisations differing in an input norm only. The fresh
    projection law supplies a common positive ratio on the group; an unfloored
    denominator scales by that same ratio, including after centring. -/
theorem coupling_sound (features fixed grows centred common homogeneous : Bool)
    {x y d e c : ℝ} (image : common → c ≠ 0 ∧ y = c * x)
    (divisor : common → homogeneous → e = c * d) :
    (coupling features fixed grows centred common homogeneous = .cancel →
      features ∧ grows ∧ y / e = x / d) ∧
    (features → fixed → coupling features fixed grows centred common homogeneous =
      if centred then .centre else .scale) := by
  constructor
  · intro h
    have facts : features ∧ grows ∧ common ∧ homogeneous := by
      unfold coupling at h
      grind
    obtain ⟨hf, hg, hc, hh⟩ := facts
    refine ⟨hf, hg, ?_⟩
    rw [(image hc).2, divisor hc hh, mul_div_mul_left _ _ (image hc).1]
  · intro hf hs
    simp [coupling, hf, hs]

/-- Lower bounds on the limiting probability of a row floor. -/
def Holds : Level → ℝ → Prop
  | .unknown, _ => True
  | .positive, p => 0 < p
  | .certain, p => 1 ≤ p

/-- Each fold step preserves the lower probability guarantee, under the chain rule
    for conditional readings or the union bound on the two failures otherwise. -/
theorem combine_sound {a b : Level} {p q r : ℝ} {conditional : Bool}
    (ha : Holds a p) (hb : Holds b q) (h : (if conditional then p * q else p + q - 1) ≤ r) :
    Holds (combine conditional a b) r := by
  cases conditional <;> cases a <;> cases b <;> simp [Holds, combine] at *
  · grind
  · grind
  · grind
  · exact (mul_pos ha hb).trans_le h
  · exact (mul_pos ha (lt_of_lt_of_le zero_lt_one hb)).trans_le h
  · exact (mul_pos (lt_of_lt_of_le zero_lt_one ha) hb).trans_le h
  · exact (one_le_mul_of_one_le_of_one_le ha hb).trans h

end TensorEngine.Core.InitMoment
