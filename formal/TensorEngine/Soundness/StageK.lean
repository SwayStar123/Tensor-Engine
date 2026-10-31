/- Stage 1 at every depth. The init-level facts hold for every k (`deepInit_all`, `backpropInit_all`,
   `backpropDeloc_all`, `nonDeg_all`), so `Coherence k` alone gives x* maximal, the lexicographic maximum of the stable
   set and the engine's gradient rates (`stage1Stable_of_coherence`); the desiderata add the output change and the
   changes of the hidden layers strictly between the first and the last (`stage1At_of_step`). -/
import TensorEngine.Soundness.AtXstar
import TensorEngine.Soundness.Backprop
import TensorEngine.Soundness.NonDegK
import TensorEngine.Soundness.Reject

namespace TensorEngine.Soundness

/-- The stability half of Stage 1, at every depth, from the readout coherence. -/
theorem stage1Stable_of_coherence (k : ℕ) (hC : Coherence k) :
    ∀ (d : ℕ) (S : Setup k d), Hyp S → S.Maximal (xstar k) ∧ LexMax {p | S.Stable p} (order k) (xstar k) ∧
      ∀ l, ThetaP (law k d) (S.gradRms (xstar k) l) (gradExp k l) := by
  intro d S hS
  have hDI := deepInit_all k
  have hBD := backpropDeloc_all k
  have hND := nonDeg_all k
  exact ⟨maximal_xstar S hS hDI hBD hND,
    (lexMax_of_reject (A := {p | S.Stable p}) (B := {p | S.Stable p}) (fun _ hp => hp) (stable_xstar S hS)
      (reject S hS hDI hBD hND hC)).1,
    gradRms_xstar S hS hDI (backpropInit_all k)⟩

/-- Stage 1 at depth `k` from the one-step facts at x*. -/
theorem stage1At_of_step (k : ℕ) (hC : Coherence k) (hL : ChangeLower k) (hO : OutChange k) : Stage1At k := by
  intro d S hS
  obtain ⟨hM, hLex, hG⟩ := stage1Stable_of_coherence k hC d S hS
  have hmem : xstar k ∈ S.SemS := ⟨stable_xstar S hS, desired_xstar S hS (deepInit_all k) (backpropDeloc_all k)
    (nonDeg_all k) hC hL hO⟩
  exact ⟨⟨hM, (lexMax_of_reject (A := S.SemS) (B := {p | S.Stable p}) (fun _ hp => hp.1) hmem hLex.2).1⟩,
    hLex, hG⟩

end TensorEngine.Soundness
