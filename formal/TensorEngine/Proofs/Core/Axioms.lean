/- Axiom checks of the verified core's soundness (`tests/test_core.py` reads them: only `propext`,
   `Classical.choice`, `Quot.sound`). -/
import TensorEngine.Proofs.Core.Cert
import TensorEngine.Proofs.Core.Meaning

namespace TensorEngine.Core.Scale

#print axioms violation_none
#print axioms violation_some
#print axioms le_true
#print axioms le_false
#print axioms le_error
#print axioms le_wf
#print axioms sval_max
#print axioms sval_add
#print axioms wf_max
#print axioms wf_add
#print axioms AtMost.of_le
#print axioms AtLeast.of_le
#print axioms exceeds_of_le_false
#print axioms not_atMost_of_le_false
#print axioms AtMost.add
#print axioms AtLeast.add
#print axioms AtMost.mul
#print axioms AtLeast.mul

end TensorEngine.Core.Scale

namespace TensorEngine.Core.Cert

#print axioms verdict_none_lexMax
#print axioms masked_row
#print axioms errors_none

end TensorEngine.Core.Cert
