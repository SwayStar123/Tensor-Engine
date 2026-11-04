/- The network law for T executed μP SGD steps (`sgdRun`, any measurable act, act', ℓ'; relu with relu' = 1[· > 0]
   included): an output limit of the program-array state `tState` under an array law that reads the network law μ
   (`ReadsNet`) holds for that network law; for the Gaussian array it is the iid N(0, 1) network. -/
import TensorEngine.Proofs.NetLaw.Transport

open MeasureTheory Filter Topology

namespace TensorEngine.Programs.GenX

/-- **An SGD output limit from the program's arrays holds under the network law.** -/
theorem sgd_out_limit_netLaw (act dact dl : ℝ → ℝ) (ha : Measurable act) (hd : Measurable dact)
    (hl : Measurable dl) (η : ℝ) (T t : ℕ) {P : (n : ℕ) → Measure (Idx (tK T + 1) n → ℝ)} {μ : Measure ℝ}
    (hP : ReadsNet (three_lt_tK T) P μ) {L : ℝ}
    (hlim : ∀ ε : ℝ, 0 < ε → Tendsto (fun n => P n {Ws | ε ≤ |netOut act
      (tState act dact dl η T Ws t).2.1 (tState act dact dl η T Ws t).1 (tState act dact dl η T Ws t).2.2 ![1, 0]
        - L|}) atTop (𝓝 0)) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLawMu μ 2 n {θ | ε ≤ |netOut act (sgdRun act dact dl η θ t).2.1
      (sgdRun act dact dl η θ t).1 (sgdRun act dact dl η θ t).2.2 ![1, 0] - L|}) atTop (𝓝 0) := by
  refine netLaw_tendsto_cols (three_lt_tK T) hP (fun n θ => netOut act (sgdRun act dact dl η θ t).2.1
      (sgdRun act dact dl η θ t).1 (sgdRun act dact dl η θ t).2.2 ![1, 0])
    (fun n => measurable_sgdRun_out act dact dl ha hd hl η t)
    (fun n θ z => sgdRun_out_replace_second act dact dl η θ.2.1 θ.1 θ.2.2 z t)
    (fun n Ws i k => tRw act dact dl η T Ws i k) (fun n Ws => tG_zero_eq_gaussianColumn act dact dl η T n Ws)
    (fun n Ws => tG_one_eq_gaussianColumn act dact dl η T n Ws) ?_
  refine fun ε hε => (hlim ε hε).congr fun n => ?_
  simp only [tState_eq_sgdRun]
  rfl

end TensorEngine.Programs.GenX
