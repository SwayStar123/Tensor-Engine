/- The readout claim's proof; the supporting lemmas toward random-readout composition in law (`EXTRA_THEOREMS`) are
   imported for their axiom check. -/
import TensorEngine.Generated.Readouts
import TensorEngine.Proofs.Readouts.Certificate
import TensorEngine.Proofs.Readouts.CompositionLaw
import TensorEngine.Proofs.Readouts.GaussianAlignment
import TensorEngine.Proofs.Readouts.GeometricChaining
import TensorEngine.Proofs.Readouts.Transfer

namespace TensorEngine

theorem aligned_readout_exponent_identity_holds : aligned_readout_exponent_identity :=
  ⟨Readouts.aligned_readout_identity, Readouts.aligned_change_vanishes, Readouts.aligned_change_not_tight,
    Readouts.aligned_change_diverges, Readouts.selfAlignment_witness⟩

end TensorEngine
