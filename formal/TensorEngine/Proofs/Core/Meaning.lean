/- What the verified core's scale operations mean for functions of the axis sizes: a positive function is at most
   (at least) a scale when, on every ray along which axis `a` has size `t ^ r a` (rates `r ≥ 0`), it is `O` of
   (`Ω` of) `t ^ sval`. `le`, `max` and `add` preserve those statements. The constants may differ between rays (power
   rays only, not paths such as depth = log width), and `φ` is read along rays whose rates off `A` may be nonzero,
   which `sval A` ignores: a statement over `A` constrains `φ` there too. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import TensorEngine.Proofs.Core.Scale

namespace TensorEngine.Core.Scale

open Filter Asymptotics TensorEngine.Rules

/-- `φ` along the ray of rates `r`. -/
noncomputable def along (r : String → ℝ) (φ : (String → ℝ) → ℝ) (t : ℝ) : ℝ := φ fun a => t ^ r a

/-- `φ` is at most `s` on every nonnegative ray. -/
def AtMost (A : Finset String) (φ : (String → ℝ) → ℝ) (s : Scale) : Prop :=
  ∀ r : String → ℝ, (∀ a, 0 ≤ r a) → along r φ =O[atTop] fun t => t ^ sval A r s

/-- `φ` is at least `s` on every nonnegative ray. -/
def AtLeast (A : Finset String) (φ : (String → ℝ) → ℝ) (s : Scale) : Prop :=
  ∀ r : String → ℝ, (∀ a, 0 ≤ r a) → (fun t => t ^ sval A r s) =O[atTop] along r φ

private theorem rpow_isBigO_of_le {a b : ℝ} (h : a ≤ b) :
    (fun t : ℝ => t ^ a) =O[atTop] fun t => t ^ b := by
  apply IsBigO.of_norm_eventuallyLE
  filter_upwards [eventually_ge_atTop (1 : ℝ)] with t ht
  rw [Real.norm_of_nonneg (Real.rpow_nonneg (zero_le_one.trans ht) a)]
  exact Real.rpow_le_rpow_of_exponent_le ht h

theorem rpow_isLittleO_of_lt {a b : ℝ} (h : a < b) : (fun t : ℝ => t ^ a) =o[atTop] fun t => t ^ b := by
  have hpos : ∀ᶠ t : ℝ in atTop, 0 < t := eventually_gt_atTop 0
  have hb : ∀ᶠ t : ℝ in atTop, t ^ b ≠ 0 := hpos.mono fun _ ht => (Real.rpow_pos_of_pos ht b).ne'
  refine isLittleO_of_tendsto' (hb.mono fun _ ht hz => (ht hz).elim) ?_
  refine (tendsto_rpow_neg_atTop (sub_pos.mpr h)).congr' ?_
  filter_upwards [hpos] with t ht
  rw [neg_sub, Real.rpow_sub ht]

private theorem rpow_not_isBigO_of_lt {a b : ℝ} (h : a < b) :
    ¬ (fun t : ℝ => t ^ b) =O[atTop] fun t => t ^ a :=
  (rpow_isLittleO_of_lt h).not_isBigO
    ((eventually_gt_atTop 0).mono fun _ ht => (Real.rpow_pos_of_pos ht a).ne').frequently

private theorem rpow_max_isBigO_add (a b : ℝ) :
    (fun t : ℝ => t ^ (Max.max a b)) =O[atTop] fun t => t ^ a + t ^ b := by
  apply IsBigO.of_norm_eventuallyLE
  filter_upwards [eventually_ge_atTop (0 : ℝ)] with t ht
  rw [Real.norm_of_nonneg (Real.rpow_nonneg ht _)]
  rcases le_total a b with hab | hba
  · rw [max_eq_right hab]
    exact le_add_of_nonneg_left (Real.rpow_nonneg ht a)
  · rw [max_eq_left hba]
    exact le_add_of_nonneg_right (Real.rpow_nonneg ht b)

private theorem rpow_add_eventuallyEq (a b : ℝ) :
    (fun t : ℝ => t ^ (a + b)) =ᶠ[atTop] fun t => t ^ a * t ^ b :=
  (eventually_gt_atTop (0 : ℝ)).mono fun _ ht => Real.rpow_add ht a b

variable {A : Finset String} {f g : Scale} {φ ψ : (String → ℝ) → ℝ}

theorem AtMost.of_le (h : le f g = .ok true) (hφ : AtMost A φ f) : AtMost A φ g := by
  intro r hr
  exact (hφ r hr).trans (rpow_isBigO_of_le (le_true h hr))

theorem AtLeast.of_le (h : le f g = .ok true) (hφ : AtLeast A φ g) : AtLeast A φ f := by
  intro r hr
  exact (rpow_isBigO_of_le (le_true h hr)).trans (hφ r hr)

/-- `le f g = false`: on some nonnegative ray `t ^ f` is not `O(t ^ g)`. -/
theorem exceeds_of_le_false (h : le f g = .ok false) (hA : ∀ a ∈ f.axes ++ g.axes, a ∈ A) :
    ∃ r : String → ℝ, (∀ a, 0 ≤ r a) ∧ ¬ (fun t : ℝ => t ^ sval A r f) =O[atTop] fun t => t ^ sval A r g := by
  obtain ⟨w, hw, hlt⟩ := le_false h hA
  exact ⟨fun a => (w.get a : ℝ), hw, rpow_not_isBigO_of_lt hlt⟩

/-- `le f g = false`: no function at least `f` is at most `g` (the engine's refutation of a bound). -/
theorem not_atMost_of_le_false (h : le f g = .ok false) (hA : ∀ a ∈ f.axes ++ g.axes, a ∈ A)
    (hφ : AtLeast A φ f) : ¬ AtMost A φ g := by
  intro hupper
  obtain ⟨r, hr, hnot⟩ := exceeds_of_le_false h hA
  exact hnot ((hφ r hr).trans (hupper r hr))

/-- A sum is at most the max of its terms' scales. -/
theorem AtMost.add (hf : f.wf = true) (hg : g.wf = true) (hφ : AtMost A φ f) (hψ : AtMost A ψ g) :
    AtMost A (φ + ψ) (Scale.max f g) := by
  intro r hr
  rw [sval_max hf hg]
  exact ((hφ r hr).trans (rpow_isBigO_of_le (le_max_left _ _))).add
    ((hψ r hr).trans (rpow_isBigO_of_le (le_max_right _ _)))

/-- A sum of functions nonnegative far along every ray is at least the max of its terms' scales. -/
theorem AtLeast.add (hf : f.wf = true) (hg : g.wf = true)
    (hφ0 : ∀ r : String → ℝ, (∀ a, 0 ≤ r a) → ∀ᶠ t in atTop, 0 ≤ along r φ t)
    (hψ0 : ∀ r : String → ℝ, (∀ a, 0 ≤ r a) → ∀ᶠ t in atTop, 0 ≤ along r ψ t)
    (hφ : AtLeast A φ f) (hψ : AtLeast A ψ g) : AtLeast A (φ + ψ) (Scale.max f g) := by
  intro r hr
  rw [sval_max hf hg]
  have hleft : along r φ =O[atTop] along r (φ + ψ) := by
    apply IsBigO.of_norm_eventuallyLE
    filter_upwards [hφ0 r hr, hψ0 r hr] with t htφ htψ
    rw [Real.norm_of_nonneg htφ]
    exact le_add_of_nonneg_right htψ
  have hright : along r ψ =O[atTop] along r (φ + ψ) := by
    apply IsBigO.of_norm_eventuallyLE
    filter_upwards [hφ0 r hr, hψ0 r hr] with t htφ htψ
    rw [Real.norm_of_nonneg htψ]
    exact le_add_of_nonneg_left htφ
  exact (rpow_max_isBigO_add _ _).trans (((hφ r hr).trans hleft).add ((hψ r hr).trans hright))

/-- A product is at most the sum of its factors' scales. -/
theorem AtMost.mul (hf : f.wf = true) (hg : g.wf = true) (hφ : AtMost A φ f) (hψ : AtMost A ψ g) :
    AtMost A (φ * ψ) (Scale.add f g) := by
  intro r hr
  rw [sval_add hf hg]
  exact ((hφ r hr).mul (hψ r hr)).congr' EventuallyEq.rfl (rpow_add_eventuallyEq _ _).symm

/-- A product is at least the sum of its factors' scales. -/
theorem AtLeast.mul (hf : f.wf = true) (hg : g.wf = true) (hφ : AtLeast A φ f) (hψ : AtLeast A ψ g) :
    AtLeast A (φ * ψ) (Scale.add f g) := by
  intro r hr
  rw [sval_add hf hg]
  exact ((hφ r hr).mul (hψ r hr)).congr' (rpow_add_eventuallyEq _ _).symm EventuallyEq.rfl

end TensorEngine.Core.Scale
