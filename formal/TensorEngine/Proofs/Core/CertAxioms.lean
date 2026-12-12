/- Axiom checks of the certificate checker's soundness (`Proofs/Core/Cert.lean`), apart from `Proofs/Core/Axioms.lean`
   so that one does not rebuild with the rule model (`tests/test_core.py` reads both). -/
import TensorEngine.Proofs.Core.Cert
import TensorEngine.Proofs.Core.Change

namespace TensorEngine.Core.Cert

#print axioms errors_none
#print axioms certified
#print axioms nondegenerate_met
#print axioms changesAt_sound
#print axioms inheritedMet_sound
#print axioms relax_implied
#print axioms justified_holds
#print axioms scales_sound
#print axioms scales_capped
#print axioms entry_scales
#print axioms entry_spec
#print axioms certified_maximal
#print axioms accepts_strict

end TensorEngine.Core.Cert
