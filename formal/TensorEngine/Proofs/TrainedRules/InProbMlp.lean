/- The in-probability corollary for the network's OWN output change: given the exponent bounds on the truncated network
   T (the conclusion of the trained theorems), T's change tensors agreeing with M's on E, and the integrability of T's
   output change, each channel of the logit change of M has ms at most t C N^(2e) except with probability at most
   1/t + P(E^c) (e the engine's exponent of that channel, when the channel is present). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.RuleCheck.Concrete
import TensorEngine.Proofs.TrainedRules.InProb
import TensorEngine.Proofs.TrainedRules.Trunc

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

open Exp TensorEngine.Rules

variable {A : Finset String} {r : String → ℝ}
variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {d0 n1 n2 n3 : ℝ → ℕ}

theorem mlp2_output_change_inProb (E : ∀ N, Set (Ω N)) (M T : Mlp2Net Ω d0 n1 n2 n3)
    (hag : ∀ N (ω : Ω N), ω ∈ E N → Mlp2Agree M T N ω) (hMs : ∀ c, MsInt Ω n3 (T.dz3 c))
    (hT : ∀ i (hi : i < Mlp2.vals.length), ChangeR A r (T.q i) Mlp2.vals[i]) :
    let v := Mlp2.vals[8]'(by decide)
    (∀ e, v.2.1 = some e → ∃ C : ℝ, 0 < C ∧ ∀ t : ℝ, 0 < t → ∀ N : ℝ, 1 ≤ N →
      volume.real {ω : Ω N | t * (C * N ^ (2 * val A r e)) ≤ Ops.meanSquare (n3 N) (M.dz3 0 N ω)}
        ≤ 1 / t + volume.real (E N)ᶜ) ∧
    (∀ e, v.2.2.1 = some e → ∃ C : ℝ, 0 < C ∧ ∀ t : ℝ, 0 < t → ∀ N : ℝ, 1 ≤ N →
      volume.real {ω : Ω N | t * (C * N ^ (2 * val A r e)) ≤ Ops.meanSquare (n3 N) (M.dz3 1 N ω)}
        ≤ 1 / t + volume.real (E N)ᶜ) ∧
    (∀ e, v.2.2.2.1 = some e → ∃ C : ℝ, 0 < C ∧ ∀ t : ℝ, 0 < t → ∀ N : ℝ, 1 ≤ N →
      volume.real {ω : Ω N | t * (C * N ^ (2 * val A r e)) ≤ Ops.meanSquare (n3 N) (M.dz3 2 N ω)}
        ≤ 1 / t + volume.real (E N)ᶜ) ∧
    (∀ e, v.2.2.2.2 = some e → ∃ C : ℝ, 0 < C ∧ ∀ t : ℝ, 0 < t → ∀ N : ℝ, 1 ≤ N →
      volume.real {ω : Ω N | t * (C * N ^ (2 * val A r e)) ≤ Ops.meanSquare (n3 N) (M.dz3 3 N ω)}
        ≤ 1 / t + volume.real (E N)ᶜ) := by
  intro v
  have h8 := hT 8 (by decide)
  obtain ⟨-, h1, h2, h3, h4⟩ := h8
  refine ⟨fun e he => ?_, fun e he => ?_, fun e he => ?_, fun e he => ?_⟩
  · rw [he] at h1
    exact inProb_of_upper (A := A) (r := r) (M.dz3 0) (T.dz3 0) E (fun N ω hω => ((hag N ω hω) 0).2.2.2.2.2.2.2.symm)
      (hMs 0) h1
  · rw [he] at h2
    exact inProb_of_upper (A := A) (r := r) (M.dz3 1) (T.dz3 1) E (fun N ω hω => ((hag N ω hω) 1).2.2.2.2.2.2.2.symm)
      (hMs 1) h2
  · rw [he] at h3
    exact inProb_of_upper (A := A) (r := r) (M.dz3 2) (T.dz3 2) E (fun N ω hω => ((hag N ω hω) 2).2.2.2.2.2.2.2.symm)
      (hMs 2) h3
  · rw [he] at h4
    exact inProb_of_upper (A := A) (r := r) (M.dz3 3) (T.dz3 3) E (fun N ω hω => ((hag N ω hω) 3).2.2.2.2.2.2.2.symm)
      (hMs 3) h4

end TensorEngine.Rules.Trained
