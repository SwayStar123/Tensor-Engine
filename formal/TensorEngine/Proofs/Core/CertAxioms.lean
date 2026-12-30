/- Axiom checks of the certificate checker's soundness (`Proofs/Core/Cert.lean`), apart from `Proofs/Core/Axioms.lean`
   so that one does not rebuild with the rule model (`tests/test_core.py` reads both). -/
import TensorEngine.Proofs.Core.Carries
import TensorEngine.Proofs.Core.Chain
import TensorEngine.Proofs.Core.Credit
import TensorEngine.Proofs.Core.DepthRead
import TensorEngine.Proofs.Core.LedClosure
import TensorEngine.Proofs.Core.LedGaussian
import TensorEngine.Proofs.Core.LedWitness
import TensorEngine.Proofs.Core.PairScore
import TensorEngine.Proofs.Core.ScalarParity
import TensorEngine.Proofs.Core.ScalarSums
import TensorEngine.Proofs.Core.SliceParity
import TensorEngine.Proofs.Core.StepClear
import TensorEngine.Proofs.Core.TokenLimit
import TensorEngine.Proofs.TrainedSupport.Example
import TensorEngine.Proofs.TrainedSupport.Rule

namespace TensorEngine.Core.Cert

#print axioms projectedTerms_sound
#print axioms errors_none
#print axioms scopeKeys_sound
#print axioms singleMode_iff
#print axioms scopedRecord_iff
#print axioms validRecords_sound
#print axioms memberStatus_iff
#print axioms conditionalRow_sound
#print axioms imposed
#print axioms dropped_named
#print axioms column_guard
#print axioms viewed_order
#print axioms divisorAverage_extra
#print axioms blocksWitness_sound
#print axioms pair_rms
#print axioms rotated_projection
#print axioms TensorEngine.Core.DepthRead.decide_spec
#print axioms fieldsOf_depth
#print axioms certified
#print axioms nondegenerate_met
#print axioms named_reported
#print axioms named_reported_ub
#print axioms checkedChain_records
#print axioms settle_point
#print axioms chain_sound
#print axioms relax_implied
#print axioms justified_holds
#print axioms relaxedRows_holds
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
#print axioms TensorEngine.TransposeBounds.chi_sq_small
#print axioms TensorEngine.TransposeBounds.tall_band
#print axioms TensorEngine.Core.Token.flags_sound
#print axioms TensorEngine.Core.Token.layout_sound
#print axioms TensorEngine.Core.Token.apply_here
#print axioms TensorEngine.Core.Token.run_here
#print axioms TensorEngine.Core.Token.signal_local
#print axioms TensorEngine.Core.Token.linearT_scale
#print axioms TensorEngine.Core.Token.signal_band
#print axioms Spectral.window_of_ratio
#print axioms Spectral.margin_sound
#print axioms Spectral.Tokens.enclosure
#print axioms Spectral.Tokens.valid
#print axioms Spectral.Tokens.Valid.ray
#print axioms Spectral.tokenReply_sound
#print axioms Spectral.log_ratio
#print axioms Spectral.Tokens.Valid.finite
#print axioms Spectral.token_witness
#print axioms Spectral.site_of_true
#print axioms Spectral.token_table
#print axioms Spectral.tokenReading_sound
#print axioms Spectral.Site.input_eq
#print axioms Spectral.Site.band
#print axioms Spectral.Site.limit
#print axioms Spectral.Fans.sound
#print axioms Spectral.Fans.grows_sound
#print axioms Spectral.scale_witness
#print axioms Spectral.Realizes.product
#print axioms Spectral.Family.sound
#print axioms Spectral.Family.covers_sound
#print axioms Spectral.coverage_witness
#print axioms Spectral.classify_sound
#print axioms Spectral.checkedReading_sound
#print axioms Spectral.training_guard
#print axioms Spectral.backward_fan
#print axioms Spectral.reading_table
#print axioms Spectral.reading_sound

end TensorEngine.Core.Cert

-- Trained alternative to the GIA premise. No checker credit yet.
namespace TensorEngine.Programs

#print axioms GenX.probe_classes
#print axioms AdamNet.Net.probe
#print axioms AdamNet.Net.joint_projections
#print axioms AdamNet.Net.gain_pair
#print axioms AdamNet.Net.Sites.branch
#print axioms AdamNet.Net.Sites.Head.live
#print axioms AdamNet.Net.Sites.Head.ce_column
#print axioms AdamNet.Net.Gated.first_point
#print axioms AdamNet.Net.Gated.norm_live
#print axioms AdamNet.Net.Gated.support
#print axioms AdamNet.Net.Gated.mass
#print axioms AdamNet.Net.Gated.trained
#print axioms AdamNet.Net.Gated.rule
#print axioms AdamNet.Net.Gated.movement
#print axioms AdamNet.Residual.trained_both
#print axioms AdamNet.Residual.moving

end TensorEngine.Programs
