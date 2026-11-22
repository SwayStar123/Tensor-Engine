import TensorEngine.Generated.BPLikePlus
import TensorEngine.Proofs.Programs.BPLikePlus.SquareMaster

namespace TensorEngine

theorem netsor_bplike_plus_master_as_identity_holds : netsor_bplike_plus_master_as_identity := by
  intro M d mat tr σ φ ψ μ S K ro hS hμ hro hφ hψ hBP
  exact ProgramsAS.netsor_bplike_plus_master_as mat tr σ φ ψ μ S K ro hS hμ hro hφ hψ hBP

end TensorEngine
