/- The compiler supplies occurrence bindings and external facts. These results prove
   the complete conditions for using those facts, not a probabilistic assertion about
   arbitrary tensors. Independence of distinct source draws remains the data law. -/
import TensorEngine.Core.Premises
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

/-- An accepted shape expression denotes exactly the required axis occurrences. -/
theorem quantity_sound {q : Count} {axes : List Nat} (h : q.denote == some axes) :
    q.denote = some axes := by simpa using h

def Grounded (b : Instance) : Prop :=
  b.required ≠ [] ∧ b.actual = b.required

theorem conforms_sound {b} (h : conforms b) : Grounded b := by
  simpa [conforms, Grounded] using h

/-- Substitute into every count reference, including all guards and the common-direction
    read. Sum.inl distinguishes count leaves from the ordinary DAG instructions. -/
def ground (nodes : List (List Nat)) (axes : List Nat) : List (Sum (List Nat) (List Nat)) :=
  nodes.map fun row => if row.isEmpty then .inl axes else .inr row

def BoundTo (r : Read) (e : Edge) : Prop :=
  r.result = e.coefficient ∧ r.noise = e.value ∧ Grounded r.program ∧
  [] ∈ r.program.actual ∧
  r.count.denote = some (r.source.filter fun axis => !r.target.contains axis) ∧
  r.count.denote.map (ground r.program.actual) =
    some (ground r.program.required (r.source.filter fun axis => !r.target.contains axis))

private theorem binding {r e} (h : matchesEdge r e) : BoundTo r e := by
  simp only [matchesEdge, Bool.and_eq_true, beq_iff_eq, List.contains_iff_mem] at h
  obtain ⟨⟨⟨⟨hr, hn⟩, hg⟩, hm⟩, hc⟩ := h
  have g := conforms_sound hg
  exact ⟨hr, hn, g, hm, hc, by rw [hc, g.2]; rfl⟩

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
