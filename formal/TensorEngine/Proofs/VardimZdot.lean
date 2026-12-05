import TensorEngine.Generated.VardimZdot
import TensorEngine.Proofs.VardimEpsFree.Identified
import TensorEngine.Proofs.Programs.BPLikePlus.ClassZdot

namespace TensorEngine

theorem local_feedback_zdot_identification_identity_holds : local_feedback_zdot_identification_identity := by
  intro C _ S ρ T r L p P hT hρ
  exact VardimReal.local_feedback_zdot_identification S ρ P hT hρ

theorem class_zdot_identification_identity_holds : class_zdot_identification_identity := by
  intro C _ _ S D T E ρ L p P hT hρ
  exact VardimReal.ClassSeeds.class_zdot_identification E ρ P hT hρ

end TensorEngine
