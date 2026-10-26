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
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLawD 2 n {θ | ε ≤ |netOut act (sgdRun act dact dl η θ t).2.1
      (sgdRun act dact dl η θ t).1 (sgdRun act dact dl η θ t).2.2 ![1, 0] - L|}) atTop (𝓝 0) := by
  have h3 := three_lt_tK T
  refine netLaw_tendsto_unused h3 (fun n θ => netOut act (sgdRun act dact dl η θ t).2.1 (sgdRun act dact dl η θ t).1
      (sgdRun act dact dl η θ t).2.2 ![1, 0]) (fun n => measurable_sgdRun_out act dact dl ha hd hl η t)
    (fun n θ z => sgdRun_out_replace_second act dact dl η θ.2.1 θ.1 θ.2.2 z t) ?_
  refine fun ε hε => (hlim ε hε).congr fun n => congrArg _ (Set.ext fun Ws => ?_)
  have h1 : gaussianColumn Ws (blkI h3 1) = fun i => tRw act dact dl η T Ws i 0 :=
    (tG_zero_eq_gaussianColumn act dact dl η T n Ws).symm
  have h2 : gaussianColumn Ws (blkI h3 2) = fun i => tRw act dact dl η T Ws i 1 :=
    (tG_one_eq_gaussianColumn act dact dl η T n Ws).symm
  simp only [Set.mem_setOf_eq, tState_eq_sgdRun, h1, h2]
  rfl

end TensorEngine.Programs.GenX
