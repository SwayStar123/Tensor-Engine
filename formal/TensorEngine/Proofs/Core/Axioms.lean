/- Axiom checks of the verified core's soundness (`tests/test_core.py` reads them: only `propext`,
   `Classical.choice`, `Quot.sound`). -/
import TensorEngine.Proofs.Core.Meaning
import TensorEngine.Proofs.Core.ReadsPull
import TensorEngine.Proofs.Core.Draws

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

namespace TensorEngine.Core.Reads

#print axioms eval_of_inClass
#print axioms valueWith_mono
#print axioms lower_mono
#print axioms lower_le_extent
#print axioms valueWith_le_limit
#print axioms floorCmp_atLeast
#print axioms floorCmp_values
#print axioms atLeastAt_sound
#print axioms join_sound
#print axioms combine_sound
#print axioms seedAt_sound
#print axioms pullAt_length
#print axioms pullAt_sound
#print axioms pullEventually_sound
#print axioms seedEventually_sound

end TensorEngine.Core.Reads

namespace TensorEngine.Core.Draws

#print axioms distinct_sound
#print axioms copies_sound
#print axioms disjoint_sound
#print axioms disjoint_exact
#print axioms integral_mul_eq_zero_of_oddProduct
#print axioms fresh_sound
#print axioms indepFun_of_disjoint

end TensorEngine.Core.Draws
