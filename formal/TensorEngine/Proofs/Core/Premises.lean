/- The compiler supplies occurrence bindings and external facts. These results prove
   the complete conditions for using those facts, not a probabilistic assertion about
   arbitrary tensors. Independence of distinct source draws remains the data law. -/
import TensorEngine.Core.Premises
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith

namespace TensorEngine.Core.Premises

def DisjointSources (a b : List Nat) := ∀ x ∈ a, x ∉ b

theorem apart_sound {a b} (h : apart a b) : DisjointSources a b := by
  simpa [apart, DisjointSources] using h

/-- A change to any subset of the second support cannot change a function
    of the first. Used for selector/value separation and scan slot pairs. -/
theorem disjoint_reads {a b} (h : DisjointSources a b) {X Y : Type}
    (f : (Nat → X) → Y)
    (reads : ∀ u v, (∀ i ∈ a, u i = v i) → f u = f v)
    (u v : Nat → X) (same : ∀ i ∉ b, u i = v i) : f u = f v :=
  reads u v fun i hi => same i (h i hi)

theorem scan_sound {sources fans} (h : scan sources fans) :
    sources.Pairwise DisjointSources ∧
    ∀ fan ∈ fans, fan ≠ [] ∧ ∀ p ∈ fan, 0 < p := by
  simp [scan] at h
  refine ⟨?_, h.2⟩
  have hs := h.1
  clear h
  induction sources with
  | nil => exact .nil
  | cons s ss ih =>
    simp only [separated, Bool.and_eq_true, List.all_eq_true] at hs
    exact .cons (fun t ht => apart_sound (hs.1 t ht)) (ih hs.2)

theorem gate_sound {params grown last others} (h : gate params grown last others) :
    ∀ p ∈ params, p ∈ others → p ∈ grown ∧ p ∉ last := by
  intro p hp ho
  have hn := apart_sound h p
  by_contra bad
  exact hn (List.mem_filter.mpr ⟨hp, by by_cases hx : p ∈ grown <;> simp_all⟩) ho

theorem fresh_sound {w draws atoms grown} (h : fresh w draws atoms grown) :
    grown = false ∧ w ∈ draws ∧ DisjointSources atoms [w] := by
  simp [fresh] at h
  exact ⟨h.1.1, h.1.2, fun i hi hmem => by
    obtain rfl := List.mem_singleton.mp hmem
    exact h.2 hi⟩

def BoundTo (r : Read) (e : Edge) : Prop :=
  r.result = e.coefficient ∧ r.noise = e.value ∧ r.initOnly = true ∧ r.aligned = true ∧
  r.count = r.initCount ∧ r.count = r.alignedCount

private theorem binding {r e} (h : matchesEdge r e) : BoundTo r e := by
  simpa [matchesEdge, BoundTo, and_assoc] using h

/-- For *every* occurrence the operand, result, phase and both counts agree.
    The queried result cannot be the gradient acting on a carried state. -/
theorem covered_sound {edges uses i} (h : covered edges uses i) :
    uses ≠ [] ∧ ∀ u ∈ uses, ∃ r e, u = some r ∧ e ∈ edges ∧ BoundTo r e ∧
      (r.result = i → e.carried = false) := by
  simp only [covered, Bool.and_eq_true, Bool.not_eq_true', List.all_eq_true] at h
  refine ⟨by simpa using h.1, ?_⟩
  intro u hu
  have ok := h.2 u hu
  cases u with
  | none => contradiction
  | some r =>
    obtain ⟨e, he, both⟩ := List.any_eq_true.mp ok
    simp only [Bool.and_eq_true] at both
    obtain ⟨hm, ht⟩ := both
    exact ⟨r, e, rfl, he, binding hm, fun hi => by simpa [hi] using ht⟩

/-- Every distinct summed coordinate pair has a zero-cross-moment witness:
    the one-axis fact in dimension one, a separating slice in higher dimension. -/
theorem discharge_sound {edge uses weights values grown}
    (h : discharge edge uses weights values grown) :
    (∃ r, uses = [some r] ∧ BoundTo r edge) ∧ edge.carried = false ∧ grown = false ∧
    ∀ a ∈ values, (a.feature = true ∨ a.key = true) → a.label ∉ weights →
      a.feature = true ∧ a.key = false ∧
      ((summed weights values = [a] ∧ a.uncorrelated = true) ∨ a.sliced = true) := by
  unfold discharge at h
  split at h
  · simp only [coordinates, Bool.and_eq_true, Bool.not_eq_true'] at h
    refine ⟨⟨_, rfl, binding h.1.1⟩, h.1.2, h.2.1, ?_⟩
    intro a ha kind absent
    have mem : a ∈ summed weights values := by simp [summed, ha, kind, absent]
    have ok := h.2.2
    generalize summed weights values = axes at mem ok ⊢
    cases axes with
    | nil => contradiction
    | cons b bs =>
      cases bs with
      | nil =>
        obtain rfl := List.mem_singleton.mp mem
        simp at ok
        exact ⟨ok.1.1, ok.1.2, .inl ⟨rfl, ok.2⟩⟩
      | cons c cs =>
        have ax := List.all_eq_true.mp ok a mem
        simp only [Bool.and_eq_true, Bool.not_eq_true'] at ax
        exact ⟨ax.1.1, ax.1.2, .inr ax.2⟩
  · contradiction

theorem room_sound {powers entries centred assumed} (h : room powers entries centred assumed) :
    (powers ≠ [] ∧ ∀ p ∈ powers, 0 < p) ∨
    (powers = [] ∧ (assumed = true ∨ 1 + (if centred then 1 else 0) < entries)) := by
  cases powers <;> cases centred <;> simp [room] at h ⊢ <;> exact h

theorem erasure_sound {lo hi beta normSq : Rat} (h : erasure lo hi)
    (l : lo ≤ beta) (u : beta ≤ hi) (z : 0 ≤ normSq) (unit : normSq ≤ 1) :
    0 ≤ beta * normSq ∧ beta * normSq ≤ 2 := by
  simp [erasure] at h
  constructor <;> nlinarith

/-- An exact port RMS, not a propagated estimate. Over the finite support of the
    executed dtype, every positive-probability entry attains the same positive cap. -/
theorem saturated_sound {rms cap k n} (h : saturated rms cap k n)
    {ι : Type} (s : Finset ι) (p x : ι → ℝ)
    (prob : ∀ i ∈ s, 0 < p i) (mass : ∑ i ∈ s, p i = 1)
    (bounds : ∀ i ∈ s, 0 ≤ x i ∧ x i ≤ cap)
    (energy : ∑ i ∈ s, p i * x i ^ 2 = (rms : ℝ) ^ 2) :
    0 < k ∧ k = n ∧ 0 < cap ∧ ∀ i ∈ s, x i = cap := by
  simp [saturated] at h
  obtain ⟨⟨⟨hc, hcap⟩, hk⟩, he⟩ := h
  subst cap
  refine ⟨hk, he, hc, ?_⟩
  have deficit : ∑ i ∈ s, p i * ((rms : ℝ) ^ 2 - x i ^ 2) = 0 := by
    simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, energy, mass, one_mul, sub_self]
  have nn (i) (hi : i ∈ s) : 0 ≤ p i * ((rms : ℝ) ^ 2 - x i ^ 2) :=
    mul_nonneg (prob i hi).le (sub_nonneg.mpr (pow_le_pow_left₀ (bounds i hi).1 (bounds i hi).2 2))
  intro i hi
  have eq := (Finset.sum_eq_zero_iff_of_nonneg nn).mp deficit i hi
  have sq := (mul_eq_zero.mp eq).resolve_left (prob i hi).ne'
  nlinarith [(bounds i hi).1, (bounds i hi).2]

/-- Given the nonnegative executed partial sum under monotone rounding, its floor
    leaves a positive denominator within the machine maximum. -/
theorem massGuard_sound {positive k rms cap eps tiny exactLimit largest}
    (h : massGuard positive k rms cap eps tiny exactLimit largest) {total : Rat}
    (nn : 0 ≤ total) (pos : positive → 0 < total) (upper : total ≤ k * cap) :
    0 < k ∧ rms ≤ cap ∧ k * cap ≤ exactLimit ∧ 0 < total + eps ∧ total + eps ≤ largest := by
  simp [massGuard] at h
  obtain ⟨⟨⟨⟨⟨⟨hk, ht⟩, he⟩, hpos⟩, hr⟩, hi⟩, hu⟩ := h
  refine ⟨hk, hr, hi, ?_, by linarith⟩
  rcases hpos with hp | hp
  · exact add_pos_of_pos_of_nonneg (pos hp) he
  · linarith

theorem privateWrite_sound {member output stored draw flips}
    (h : privateWrite member output stored draw flips) :
    output = [member] ∧ member ∈ stored ∧ flips = [draw] := by
  simp [privateWrite] at h
  exact ⟨h.1.1, h.1.2, h.2⟩

theorem spread_sound {powers biased positive capped} (h : spread powers biased positive capped)
    {lo hi : Rat} (floor : positive → 0 < lo) {scores : Nat → Rat}
    (lower : positive → ∀ i, lo ≤ scores i) (upper : capped → ∀ i, scores i ≤ hi) :
    powers = [] ∧ biased = false ∧ positive = true ∧ capped = true ∧
    ∀ i j, scores i * lo ≤ hi * scores j := by
  simp [spread] at h
  obtain ⟨⟨⟨hp, hb⟩, hl⟩, hu⟩ := h
  refine ⟨hp, hb, hl, hu, fun i j => ?_⟩
  have pos := floor hl
  have hi0 := le_trans (lower hl i) (upper hu i)
  nlinarith [upper hu i, lower hl j]

theorem contracted_sound {ports} (h : contracted ports) :
    ∀ p ∈ ports, 1 ∈ p ∧ 2 ∉ p := by
  simpa [contracted] using h

/-- The measured covariance of this very value, not of another equal-shaped operand. -/
theorem consumed_sound {value receipt explicit} (h : consumed value receipt explicit)
    {A : Type} (covariance : Nat → A) :
    explicit = true ∧ value = receipt ∧ covariance value = covariance receipt := by
  simp [consumed] at h
  exact ⟨h.1, h.2, congrArg covariance h.2⟩

end TensorEngine.Core.Premises
