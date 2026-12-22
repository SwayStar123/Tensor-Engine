/- Soundness of the uniform path obligations consumed by defn.scalar.uniform. -/
import TensorEngine.Core.ScalarSupport
import Mathlib.Tactic.Linarith

namespace TensorEngine.Core.Scalar.Support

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
      fresh f.zeroParam (f.drawStart.getD i true) n.op = false)
    (hp : ∀ p ∈ f.ports, p.known = true ∨ p.pending = true) :
    (decideFrame f).pending = true ∧
    (∀ n, f.program.nodes.getLast? = some n → application n.op = true →
      (decideFrame f).needImage = false → ∀ p ∈ f.ports, p.known = true) := by
  have hclosed : f.program.nodes.zipIdx.all (fun (n,i) =>
      !fresh f.zeroParam (f.drawStart.getD i true) n.op) = true := by
    refine List.all_eq_true.mpr ?_
    rintro ⟨n,i⟩ he
    change (!fresh f.zeroParam (f.drawStart.getD i true) n.op) = true
    rw [hn i n (List.mem_zipIdx_iff_getElem?.mp he)]
    rfl
  have pending : f.ports.all (fun p => p.known || p.pending) = true := by
    simpa [List.all_eq_true] using hp
  have marked : (decideFrame f).pending = true := by
    simp only [decideFrame, hclosed, pending]
    simp [hne]
  refine ⟨marked, ?_⟩
  intro n hn' ha ok
  change ((decideFrame f).pending && f.program.nodes.getLast?.any (fun n => application n.op)
          && !f.ports.all (·.known)) = false at ok
  simpa [marked, hn', ha, List.all_eq_true] using ok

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
theorem margin_sound {lo hi realSquare executedSquare : Rat}
    (ok : margin lo hi = true) (lower : lo ≤ realSquare) (upper : realSquare ≤ hi)
    (down : realSquare - (1 + hi) / 256 ≤ executedSquare)
    (up : executedSquare ≤ realSquare + (1 + hi) / 256) :
    0 < executedSquare ∧ executedSquare < 65504 ^ 2 := by
  simp [margin] at ok
  constructor <;> linarith

end TensorEngine.Core.Scalar.Support
