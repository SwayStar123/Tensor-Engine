/- Axiom checks of the certificate checker's soundness (`Proofs/Core/Cert.lean`), apart from `Proofs/Core/Axioms.lean`
   so that one does not rebuild with the rule model (`tests/test_core.py` reads both). -/
import TensorEngine.Proofs.Core.Carries
import TensorEngine.Proofs.Core.Chain
import TensorEngine.Proofs.Core.Credit
import TensorEngine.Proofs.Core.DepthRead
import TensorEngine.Proofs.Core.LedClosure
import TensorEngine.Proofs.Core.LedGaussian
import TensorEngine.Proofs.Core.LedWitness
import TensorEngine.Proofs.Core.ScalarParity
import TensorEngine.Proofs.Core.ScalarSums
import TensorEngine.Proofs.Core.SliceParity
import TensorEngine.Proofs.Core.StepClear

namespace TensorEngine.Core.Cert

#print axioms errors_none
#print axioms TensorEngine.Core.DepthRead.decide_spec
#print axioms fieldsOf_depth
#print axioms certified
#print axioms nondegenerate_met
#print axioms named_reported
#print axioms named_reported_ub
#print axioms chain_sound
#print axioms relax_implied
#print axioms justified_holds
#print axioms justify_fault
#print axioms justify_ok
#print axioms scales_sound
#print axioms scalesUppers_shown
#print axioms upperOf_sound
#print axioms replays_clear
#print axioms exacts_clear
#print axioms grad_clear
#print axioms stepLines_uncleared
#print axioms exactScale_attained
#print axioms parse_leadTables
#print axioms coreAverage_closed
#print axioms ScaleAt.realizes
#print axioms rowLaws_witness
#print axioms nameIndex_eq
#print axioms op_index
#print axioms lead_index
#print axioms indexed_var
#print axioms indexed_mem
#print axioms leadTable_eq
#print axioms lookupScale_reads
#print axioms led_scale
#print axioms quad_gram
#print axioms led_gram_positions
#print axioms led_gram_scale
#print axioms gaussian_value_gram
#print axioms led_gaussian_lower
#print axioms scales_capped
#print axioms entry_scales
#print axioms entry_spec
#print axioms certified_maximal
#print axioms verdict_prefix
#print axioms certified_unique
#print axioms certified_ub
#print axioms checkP_sound
#print axioms splits_disjOk
#print axioms splitsOf_eq
#print axioms checkRow_eq
#print axioms checkRow_ok
#print axioms accepts_strict
#print axioms exactOf_average
#print axioms passes_spec
#print axioms decideZero_spec
#print axioms zeroSweep_spec
#print axioms decideZeros_spec
#print axioms decideLive_spec
#print axioms liveSlots_dead_input
#print axioms liveSlots_dead_param
#print axioms decideLives_spec
#print axioms decideSums_spec
#print axioms Scalar.summedSlots_spec
#print axioms Scalar.mem_slotsOf
#print axioms decideOdd_spec
#print axioms Scalar.mem_oddSlots_some
#print axioms Scalar.mem_oddSlots_none
#print axioms Term.Valued.sliceParity_sound
#print axioms Term.Valued.sliceParity_odd
#print axioms Term.Valued.mem_found
#print axioms Term.Valued.mem_carries
#print axioms Term.Valued.mem_joint
#print axioms exactOf_passes
#print axioms exists_peak
#print axioms carries_dominates
#print axioms carries_kept
#print axioms carries_peak
#print axioms masked_credited

end TensorEngine.Core.Cert
