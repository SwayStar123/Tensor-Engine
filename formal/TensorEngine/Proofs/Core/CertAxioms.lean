/- Axiom checks of the certificate checker's soundness (`Proofs/Core/Cert.lean`), apart from `Proofs/Core/Axioms.lean`
   so that one does not rebuild with the rule model (`tests/test_core.py` reads both). -/
import TensorEngine.Proofs.Core.Cert

namespace TensorEngine.Core.Cert

#print axioms errors_none
#print axioms certified
#print axioms accepts_strict

end TensorEngine.Core.Cert
