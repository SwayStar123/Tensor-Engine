/- The copy pass of `Core/ScalarInit.lean`: an output it marks a copy of input `i` equals that input at init, given the
   zeros of the jet's sweep (`Sample.sweep_sound`) and the kernel's value laws (`CopyLaw`); a slot `liveSlots` calls
   dead has a zero tangent. Tensors are padded into
   one additive group, as in `Proofs/Core/ScalarSweep.lean`. -/
import TensorEngine.Core.ScalarInit
import TensorEngine.Proofs.Core.ScalarSweep

namespace TensorEngine.Core.Scalar

variable {A : Type} [AddCommGroup A]

/-- Kernel laws at init: an input node is that input; a `copyRule` operand at the node's labels whose companions are
    zero is the node's value (x + 0 = 0 + x = x - 0 = x, and an identity, alias or stop returns its operand). -/
def CopyLaw (labels : Array (List Nat)) (inp v : Nat → A) (k : Nat) (n : Node) : Prop :=
  (∀ i r, n.op = .input i r → v k = inp i) ∧
  ∀ a zs, (a, zs) ∈ copyRule n → labels[a]? = labels[k]? → (∀ z ∈ zs, v z = 0) → v k = v a

theorem copyOf_sound {labels : Array (List Nat)} {zero : Nat → Bool} {inp v : Nat → A}
    {st : Array (Option Nat)} {n : Node} (zeros : ∀ k, zero k = true → v k = 0)
    (ih : ∀ k i, st[k]? = some (some i) → v k = inp i) (law : CopyLaw labels inp v st.size n)
    {i : Nat} (h : copyOf labels zero st n = some i) : v st.size = inp i := by
  unfold copyOf at h
  split at h
  · rename_i j r e
    cases h
    exact law.1 _ _ e
  · obtain ⟨⟨a, zs⟩, mem, eq⟩ := List.exists_of_findSome?_eq_some h
    simp only at eq
    split at eq
    · rename_i c
      simp only [Bool.and_eq_true, List.all_eq_true, beq_iff_eq] at c
      obtain ⟨zz, lab⟩ := c
      have hv : v a = inp i := by
        apply ih a i
        cases e : st[a]? with
        | none => simp [e] at eq
        | some o => simp only [e, Option.getD_some] at eq; rw [eq]
      rw [law.2 a zs mem lab (fun z m => zeros z (zz z m)), hv]
    · cases eq

theorem copies_sound {labels : Array (List Nat)} {zero : Nat → Bool} {inp v : Nat → A} {ns : List Node}
    (zeros : ∀ k, zero k = true → v k = 0)
    (law : ∀ left n right, ns = left ++ n :: right → CopyLaw labels inp v left.length n) :
    (copies labels zero ns).size = ns.length ∧
      ∀ k i, (copies labels zero ns)[k]? = some (some i) → v k = inp i := by
  induction ns using List.reverseRecOn with
  | nil => exact ⟨rfl, fun k i h => by simp [copies] at h⟩
  | append_singleton pre n ih =>
    obtain ⟨size, ok⟩ := ih (fun l a r eq => law l a (r ++ [n]) (by simp [eq]))
    have eq : copies labels zero (pre ++ [n]) =
        (copies labels zero pre).push (copyOf labels zero (copies labels zero pre) n) := by
      simp [copies, List.foldl_append]
    rw [eq]
    refine ⟨by simp [size], ?_⟩
    intro k i h
    rw [Array.getElem?_push] at h
    split at h
    · rename_i e
      subst e
      exact copyOf_sound zeros ok (by rw [size]; exact law pre n [] rfl) (Option.some.inj h)
    · exact ok k i h

namespace Sample

/-- `atInit`'s `passes`: on an execution without recurrence at the step `atInit` builds (each slot zero where `start`
    says, unmoved), the output is input `i` wherever the kernel keeps `CopyLaw`. Its `zero` is `jet_sound`'s `now`; the
    divisor guard is the premise `Equation` puts on division. -/
theorem atInit_passes {p : Program} {start : List Bool} {masked empty : Bool} {slot i : Nat}
    {w : Nat → Sample A} {inp : Nat → A} (valid : slot < start.length)
    (run : Run ⟨start, start, start.map fun _ => false⟩ slot zero w p.nodes)
    (law : ∀ left n right, p.nodes = left ++ n :: right →
      CopyLaw p.labels inp (fun k => (w k).x) left.length n)
    (h : (atInit p start masked empty).passes = some i) :
    (w (p.nodes.length - 1)).x = inp i := by
  let s : Step := ⟨start, start, start.map fun _ => false⟩
  have good := sweep_sound (s := s) valid run (nil_good (x := (zero : Sample A)) ⟨rfl, rfl, rfl⟩)
  have zeros : ∀ k, (sweep s p.nodes nilJet).zeroAt k = true → (w k).x = 0 := by
    intro k hk
    apply Sound.now (good k)
    unfold Tape.zeroAt at hk
    unfold read
    cases e : (sweep s p.nodes nilJet)[k]? with
    | none => simp [e] at hk
    | some q => simpa [e] using hk
  obtain ⟨size, ok⟩ := copies_sound zeros law
  simp only [atInit] at h
  split at h
  · apply ok _ i
    rw [Array.back?_eq_getElem?, size] at h
    exact Option.join_eq_some_iff.mp h
  · cases h

/-- A slot `liveSlots` calls dead: on an execution at the step it builds (no slot assumed zero, none moved) in that
    slot's direction, the output's tangent is zero (`jet_sound`'s `dead`). -/
theorem liveSlots_dead {p : Program} {slots : Nat} {masked empty : Bool} {i : Nat} {o : Sample A}
    (run : Execution ⟨List.replicate slots false, List.replicate slots false, List.replicate slots false⟩ i p.nodes o)
    (h : (liveSlots p slots masked empty)[i]? = some false) : o.d = 0 := by
  unfold liveSlots at h
  rw [List.getElem?_map] at h
  cases e : (List.range slots)[i]? with
  | none => rw [e] at h; cases h
  | some k =>
    rw [e] at h
    obtain ⟨hi, rfl⟩ := List.getElem?_eq_some_iff.mp e
    simp only [List.getElem_range, Option.map_some, Option.some.injEq, Bool.or_eq_false_iff] at h
    simp only [List.length_range] at hi
    refine (jet_sound (by simpa using hi) run).dead ?_
    simpa using h.2

end Sample
end TensorEngine.Core.Scalar
