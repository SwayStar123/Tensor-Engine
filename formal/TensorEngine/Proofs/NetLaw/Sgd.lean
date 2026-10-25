/- The iid network law for T executed μP SGD steps (`sgdRun`, any measurable act, act', ℓ'; relu with relu' = 1[· > 0]
   included): an output limit of the program-array state `tState` holds for iid N(0, 1) network weights. -/
import TensorEngine.Proofs.NetLaw.Transport

open MeasureTheory Filter Topology

namespace TensorEngine.Programs.GenX

/-- **An SGD output limit from the program's arrays holds under the iid network law.** -/
theorem sgd_out_limit_netLaw (act dact dl : ℝ → ℝ) (ha : Measurable act) (hd : Measurable dact)
    (hl : Measurable dl) (η : ℝ) (T t : ℕ) {L : ℝ}
    (hlim : ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ε ≤ |netOut act
      (tState act dact dl η T Ws t).2.1 (tState act dact dl η T Ws t).1 (tState act dact dl η T Ws t).2.2 ![1, 0]
        - L|}) atTop (𝓝 0)) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLaw n {θ | ε ≤ |netOut act (sgdRun act dact dl η θ t).2.1
      (sgdRun act dact dl η θ t).1 (sgdRun act dact dl η θ t).2.2 ![1, 0] - L|}) atTop (𝓝 0) := by
  refine netLaw_tendsto (0 : Fin (tK T + 1)) ⟨1, by have := three_lt_tK T; omega⟩
    ⟨2, by have := three_lt_tK T; omega⟩ ⟨3, three_lt_tK T⟩
    (by simp [Fin.ext_iff]) (by simp [Fin.ext_iff]) (by simp [Fin.ext_iff]) (by simp [Fin.ext_iff])
    (by simp [Fin.ext_iff]) (by simp [Fin.ext_iff])
    (fun n θ => netOut act (sgdRun act dact dl η θ t).2.1 (sgdRun act dact dl η θ t).1
      (sgdRun act dact dl η θ t).2.2 ![1, 0]) (fun n => measurable_sgdRun_out act dact dl ha hd hl η t) ?_
  refine fun ε hε => (hlim ε hε).congr fun n => congrArg _ (Set.ext fun Ws => ?_)
  change (_ ≤ |netOut act _ _ _ _ - _|) ↔ (_ ≤ |netOut act _ _ _ _ - _|)
  rw [programNetworkWeights_run_out_eq_tState]

end TensorEngine.Programs.GenX
