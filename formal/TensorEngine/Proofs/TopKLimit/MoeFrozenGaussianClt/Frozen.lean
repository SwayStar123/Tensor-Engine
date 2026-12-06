import TensorEngine.Proofs.CLT.EmpiricalGaussian
import TensorEngine.Proofs.TopKLimit.MoeFrozenGaussianClt.Chart

/-! Joint Gaussian fluctuation law for the clamped tape. -/
open MeasureTheory ProbabilityTheory Filter Topology
noncomputable section

namespace TensorEngine.TopKLimit.FrozenClt
open CLT.Empirical hiding Vec

/-- Joint Gaussian CLT for the tape clamped at its population moments. -/
theorem fixed_clt (p : Tape) : ∃ R, InLawTo p.law (p.fine p.fixed) (gaussLaw R) := by
  obtain ⟨R, hR⟩ := linearized_clt (Clamp.stored_expansion p
    (Clamp.coeff_expansion p p.K le_rfl) (Clamp.fixed_center p))
  let factor : Fin p.K → Fin p.K → ℝ := fun i j => R i j
  have hlimit := CLT.tendstoInDistribution_id_of_map_eq hR (L := gaussLaw factor) rfl
  exact ⟨factor, Clamp.transport_fixed p (Clamp.fixed_law p) (inLawTo_iff_tendstoInDistribution.mpr hlimit)⟩

end TensorEngine.TopKLimit.FrozenClt
