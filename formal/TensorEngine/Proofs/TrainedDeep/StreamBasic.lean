/- The part of `Proofs/TrainedDeep/Stream.lean` with the lemmas that use neither the proven claims nor the rule
   model. -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedDeep.BoundsBasic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules

namespace PNNet

variable {Ω : ℝ → Type} {d0 n m d3 : ℝ → ℕ} (M : PNNet Ω d0 n m d3)

/-- Block l's gains at the draw ω of width N. -/
def BlockGains (N : ℝ) (ω : Ω N) (l : ℕ) (gA sA tA gB sB tB : ℝ) : Prop :=
  Gains ((M.Wa l).kf N) ((M.Wa l).W0' N ω) ((M.Wa l).G N ω) ((M.Wa l).ΔW N ω) gA sA tA ∧
  Gains ((M.Wb l).kf N) ((M.Wb l).W0' N ω) ((M.Wb l).G N ω) ((M.Wb l).ΔW N ω) gB sB tB

/-- One step of the change recursion: ms s_j ≤ 4 ms s_0 + 4 k² (ms Σ db_S + ms Σ db_L + ms Σ db_P). -/
theorem ss_split (N : ℝ) (ω : Ω N) (j : ℕ) :
    ms (n N) (M.ss N ω j) ≤ 4 * ms (n N) (M.ss N ω 0)
      + 4 * (M.kres N ^ 2 * ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 0 i))
      + 4 * (M.kres N ^ 2 * ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 1 i))
      + 4 * (M.kres N ^ 2 * ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 2 i)) := by
  rw [M.ss_eq N ω j]
  have h := ms_add4 (n N) (M.ss N ω 0) (fun i => M.kres N * ∑ l ∈ range j, M.db N ω l 0 i)
    (fun i => M.kres N * ∑ l ∈ range j, M.db N ω l 1 i) (fun i => M.kres N * ∑ l ∈ range j, M.db N ω l 2 i)
  rw [ms_smul, ms_smul, ms_smul] at h
  have e : (fun i => M.ss N ω 0 i + (M.kres N * ∑ l ∈ range j, M.db N ω l 0 i
      + M.kres N * ∑ l ∈ range j, M.db N ω l 1 i + M.kres N * ∑ l ∈ range j, M.db N ω l 2 i))
      = fun i => M.ss N ω 0 i + M.kres N * ∑ l ∈ range j, M.db N ω l 0 i
      + M.kres N * ∑ l ∈ range j, M.db N ω l 1 i + M.kres N * ∑ l ∈ range j, M.db N ω l 2 i := by
    funext i; ring
  rw [e]; exact h

end PNNet

end TensorEngine.Rules.TrainedDeep
