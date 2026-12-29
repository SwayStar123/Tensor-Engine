/- The depth bit read by `Cert.flipShows` in a parsed certificate. -/
import TensorEngine.Core.CertData
import TensorEngine.Proofs.Core.DepthFlips

namespace TensorEngine.Core.Cert

open DepthTie MeasureTheory

variable {text : String} {r : Cert}

private theorem parsed_decision (hp : parse text = .ok r) :
    r.meanZero = DepthTie.decide (r.ops.map (·.node r)) r.streams := by
  simp only [parse, bind, Except.bind] at hp
  repeat' first | contradiction | split at hp
  all_goals cases hp
  all_goals rfl

/-- On the parsed graph, a successful discharge supplies the flip hypothesis of the residual claims.
    The parser binds the decision, not the execution: `Bound` is still required. -/
theorem flipShows_flips {j : Nat} {n : Dependence.Node} {c : Dependence.Carry}
    {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {X : Ω → Sample} {L : Nat}
    {claim premise : String} (hp : parse text = .ok r) (h : r.flipShows j claim premise = true)
    (B : Block (r.ops.map (·.node r)) r.streams j n c) (bound : ∀ ω, Bound (r.ops.map (·.node r)) (X ω).f)
    (fresh : Fresh (r.ops.map (·.node r)) c μ X L) (a : List Nat) (l : Fin L) :
    Flips μ (fun m ω => branch B a (X ω) m) l := by
  refine decide_flips B ?_ bound fresh a l
  have bit := (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp h).1).1
  rw [← parsed_decision hp]
  rw [List.getD_eq_getElem?_getD] at bit
  cases he : r.meanZero[j]? <;> simp_all

end TensorEngine.Core.Cert
