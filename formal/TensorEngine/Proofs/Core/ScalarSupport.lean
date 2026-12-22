/- Soundness of the uniform path obligations consumed by defn.scalar.uniform. -/
import TensorEngine.Core.ScalarSupport
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith

namespace TensorEngine.Core.Scalar.Support

/-- Chart debt follows every non-reset edge; a direct chart retains it even at an exact zero. -/
theorem chart_sound (f : Frame) (a : Port) (ha : a ∈ f.ports)
    (hc : a.chart = true) (hr : a.reset = false ∨ a.direct = true) :
    (decideFrame f).chart = true := by
  have crossed : f.ports.any Port.crosses = true :=
    List.any_eq_true.mpr ⟨a, ha, by simp [Port.crosses, hc, hr]⟩
  simp [decideFrame, crossed]

/-- A live chart path cannot silently terminate at an unresolved sensitive reader. -/
theorem boundary_sound (f : Frame) (a : Port) (ha : a ∈ f.ports)
    (hc : a.chart = true) (hr : a.reset = false ∨ a.direct = true)
    (hs : f.sensitive = true) (ok : (decideFrame f).boundary = false) :
    ∀ p ∈ f.ports, p.known = true := by
  have crossed : f.ports.any Port.crosses = true :=
    List.any_eq_true.mpr ⟨a, ha, by simp [Port.crosses, hc, hr]⟩
  simpa [decideFrame, crossed, hs, List.all_eq_true] using ok

/-- A join with no fresh source, whose operands have uniform ancestry, retains that
    obligation. An application cannot consume it without knowing every input value. -/
theorem join_sound (f : Frame) (hne : f.ports ≠ [])
    (hn : ∀ i n, f.program.nodes[i]? = some n →
      fresh f.zeroParam f.zeroStart (f.drawStart.getD i true) n.op = false)
    (hp : ∀ p ∈ f.ports, p.known = true ∨ p.pending = true) :
    (decideFrame f).pending = true ∧
    (∀ n, f.program.nodes.getLast? = some n → application n.op = true →
      (decideFrame f).needImage = false → ∀ p ∈ f.ports, p.known = true) := by
  have hclosed : f.program.nodes.zipIdx.all (fun (n,i) =>
      !fresh f.zeroParam f.zeroStart (f.drawStart.getD i true) n.op) = true := by
    refine List.all_eq_true.mpr ?_
    rintro ⟨n,i⟩ he
    change (!fresh f.zeroParam f.zeroStart (f.drawStart.getD i true) n.op) = true
    rw [hn i n (List.mem_zipIdx_iff_getElem?.mp he)]
    rfl
  have pending : f.ports.all (fun p => p.known || p.pending) = true := by
    simpa [List.all_eq_true] using hp
  have marked : (decideFrame f).pending = true := by
    simp only [decideFrame, hclosed, pending]
    simp [hne]
  refine ⟨marked, ?_⟩
  intro n hn' ha ok
  change ((decideFrame f).pending && (f.program.nodes.any (fun n => needsKernel n.op) ||
          (f.program.nodes.getLast?.any (fun n => application n.op) && !f.ports.all (·.known)))) = false at ok
  simp [marked, hn', ha, List.all_eq_true] at ok
  exact ok.2

/-- Neither a deterministic mask nor a constant parameter releases a pending image. -/
theorem kernel_sound (f : Frame) (pending : (decideFrame f).pending = true)
    (n : Node) (hn : n ∈ f.program.nodes) (hk : needsKernel n.op = true) :
    (decideFrame f).needImage = true := by
  have found : f.program.nodes.any (fun n => needsKernel n.op) = true :=
    List.any_eq_true.mpr ⟨n, hn, hk⟩
  change ((decideFrame f).pending && (f.program.nodes.any (fun n => needsKernel n.op) ||
          (f.program.nodes.getLast?.any (fun n => application n.op) && !f.ports.all (·.known)))) = true
  simp only [pending, found, Bool.true_or, Bool.true_and]

/-- No mixed zero verdict can be consumed as a nonzero update. -/
theorem consistent_sound (xs : List Rat) (ok : consistent xs = true) :
    (∀ x ∈ xs, x = 0) ∨ (∀ x ∈ xs, x ≠ 0) := by
  rcases Bool.or_eq_true_iff.mp ok with z | nz
  · left
    simpa [List.all_eq_true] using z
  · right
    intro x hx eq
    subst x
    have := List.all_eq_true.mp nz 0 hx
    norm_num [Precision.halfUlp] at this

/-- Conditional on the model/executor correspondence and error budget stated to the
    user, an enclosed square stays strictly between zero and the overflow threshold. -/
theorem margin_sound {lo hi : Rat} {realSquare executedSquare : ℝ}
    (ok : margin lo hi = true) (lower : lo ≤ realSquare) (upper : realSquare ≤ hi)
    (down : realSquare - (1 + hi) / 256 ≤ executedSquare)
    (up : executedSquare ≤ realSquare + (1 + hi) / 256) :
    0 < executedSquare ∧ executedSquare < 65504 ^ 2 := by
  simp only [margin, decide_eq_true_eq] at ok
  have realBounds : (0 : ℝ) < (lo : ℝ) - (1 + (hi : ℝ)) / 256 ∧
      (hi : ℝ) + (1 + (hi : ℝ)) / 256 < 65504 ^ 2 := by exact_mod_cast ok
  constructor <;> linarith [realBounds.1, realBounds.2]

end TensorEngine.Core.Scalar.Support
