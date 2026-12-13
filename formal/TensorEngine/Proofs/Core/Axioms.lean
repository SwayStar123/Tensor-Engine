/- Axiom checks of the verified core's soundness (`tests/test_core.py` reads them: only `propext`,
   `Classical.choice`, `Quot.sound`). -/
import TensorEngine.Proofs.Core.Coherence
import TensorEngine.Proofs.Core.Equiv
import TensorEngine.Proofs.Core.Gradient
import TensorEngine.Proofs.Core.Lookup
import TensorEngine.Proofs.Core.Meaning
import TensorEngine.Proofs.Core.Member
import TensorEngine.Proofs.Core.MomentActs
import TensorEngine.Proofs.Core.Parity
import TensorEngine.Proofs.Core.Prune
import TensorEngine.Proofs.Core.ReadsPull
import TensorEngine.Proofs.Core.ScalarFlat
import TensorEngine.Proofs.Core.ScalarSweep
import TensorEngine.Proofs.Core.ScalarReply
import TensorEngine.Proofs.Core.Separable
import TensorEngine.Proofs.Core.Share
import TensorEngine.Proofs.Core.Support
import TensorEngine.Proofs.Core.Term
import TensorEngine.Proofs.Core.Ties
import TensorEngine.Proofs.Core.TimeProgramPremises
import TensorEngine.Proofs.Core.TimeStep
import TensorEngine.Proofs.Core.TimeUnits
import TensorEngine.Proofs.Core.Vanish
import TensorEngine.Proofs.Core.Verdict

namespace TensorEngine.Core

#print axioms signLog_sound
#print axioms Scalar.denominator_sound
#print axioms Scalar.statistic_sound
#print axioms Scalar.Sound.bilinear
#print axioms Scalar.Sound.join
#print axioms Scalar.Sound.map
#print axioms Scalar.affine_sound
#print axioms Scalar.feedback_sound
#print axioms Scalar.rowSign_sound
#print axioms Scalar.divide_sound
#print axioms Scalar.rsqrt_sound
#print axioms Scalar.difference_sound
#print axioms Scalar.row_witness
#print axioms Scalar.window_cap
#print axioms Scalar.released_sound
#print axioms Scalar.softmax_safe
#print axioms Scalar.facts_sound
#print axioms Scalar.Sample.jet_sound
#print axioms Scalar.cells_sound
#print axioms Scalar.scaledFloor_sound
#print axioms Scalar.taps_sound
#print axioms Scalar.bin_witness
#print axioms Scalar.multiplicities_sound
#print axioms Scalar.uniform_sound
#print axioms Scalar.resolve_sound
#print axioms Scalar.keyReply_sound
#print axioms Scalar.signals_sound
#print axioms Scalar.analyze_sound
#print axioms Scalar.keeps_sound

end TensorEngine.Core

namespace TensorEngine.Core.Scale

#print axioms violation_none
#print axioms violation_some
#print axioms le_true
#print axioms le_false
#print axioms le_error
#print axioms le_wf
#print axioms sval_max
#print axioms sval_add
#print axioms sval_min
#print axioms sval_neg
#print axioms sval_smul
#print axioms sval_sub
#print axioms wf_max
#print axioms wf_add
#print axioms wf_min
#print axioms wf_neg
#print axioms wf_smul
#print axioms wf_sub
#print axioms add_one_of_canonical
#print axioms AtMost.of_le
#print axioms AtLeast.of_le
#print axioms exceeds_of_le_false
#print axioms not_atMost_of_le_false
#print axioms AtMost.add
#print axioms AtLeast.add
#print axioms AtMost.mul
#print axioms AtLeast.mul

end TensorEngine.Core.Scale

namespace TensorEngine.Core.Time

#print axioms sval_unitShift
#print axioms wf_unitShift
#print axioms unitShift_ops
#print axioms unitShift_fixed
#print axioms unitShift_horizon
#print axioms unitShift_mono
#print axioms Program.rows_iff
#print axioms Program.eps_least
#print axioms Program.class_is_pattern
#print axioms Program.dominant_sound
#print axioms Program.offset_sound
#print axioms Program.CheckedFilter.weights
#print axioms Program.prepare_spec
#print axioms Program.schedule_trace
#print axioms Program.clock_bound_spec
#print axioms Program.law_of_gaussian
#print axioms Program.varies_depends
#print axioms Program.follows_live
#print axioms Program.schedule_follows
#print axioms Program.schedule_class
#print axioms Program.schedule_guards
#print axioms Program.schedule_certified
#print axioms Program.schedule_units
#print axioms Program.schedule_weights
#print axioms Program.schedule_lr
#print axioms Program.schedule_regime
#print axioms Program.schedule_unasserted
#print axioms Program.schedule_rows
#print axioms Program.schedule_gain
#print axioms Program.schedule_size
#print axioms Program.schedule_readout
#print axioms Program.schedule_decay
#print axioms Program.schedule_per_step
#print axioms Program.schedule_coupled
#print axioms Program.schedule_update
#print axioms Program.schedule_diffusion
#print axioms Program.schedule_eps
#print axioms Program.schedule_damping
#print axioms Program.schedule_premises
#print axioms Program.schedule_offset
#print axioms staircase_collapse
#print axioms staircase_feedback
#print axioms Witness.inClass
#print axioms Witness.collapses
#print axioms Order.le_val
#print axioms Order.below_val
#print axioms Lead.sum_reads
#print axioms Lead.mul_reads
#print axioms Lead.square_reads
#print axioms Lead.div_reads
#print axioms Poly.signOnBox_pos
#print axioms Poly.signOnBox_neg
#print axioms Clocks.polyLead_reads
#print axioms Clocks.polyLead_zero
#print axioms Clocks.lead_reads
#print axioms Clocks.den_ne
#print axioms clock_average
#print axioms clock_class
#print axioms clock_growing
#print axioms clock_batch
#print axioms clock_crossing
#print axioms clock_crossing_moves
#print axioms clock_no_average
#print axioms geometric_fixed
#print axioms Memory.exponential
#print axioms Memory.residual
#print axioms Filter.report_defined
#print axioms Filter.report_total
#print axioms Filter.report_ratio
#print axioms Filter.report_nonneg
#print axioms Filter.report_negative
#print axioms Filter.report_moves
#print axioms Filter.report_carried
#print axioms Filter.ema_ratio

end TensorEngine.Core.Time

namespace TensorEngine.Core.Cert

#print axioms restsOn_iff
#print axioms verdict_none_lexMax
#print axioms masked_row
#print axioms feasible_masked
#print axioms violated_none
#print axioms callFields_selects
#print axioms fieldsOf_selects
#print axioms structureOf_withStructures
#print axioms fieldsOf_xf
#print axioms decided_structure_xf
#print axioms rankOf_withRanks
#print axioms fieldsOf_rank
#print axioms decided_rank_core
#print axioms shareOf_replay
#print axioms decided_whole_share
#print axioms whole_share_bound
#print axioms propagationGain_le_whole
#print axioms lower_share_le
#print axioms propagationGainPart_share_free
#print axioms floorPremised_stated

end TensorEngine.Core.Cert

namespace TensorEngine.Core.Dependence

#print axioms independent_own
#print axioms independent_shared
#print axioms independent_draw

end TensorEngine.Core.Dependence

namespace TensorEngine.Core.Coherence

#print axioms decide_sound
#print axioms initCoherent_decided

end TensorEngine.Core.Coherence

namespace TensorEngine.Rules

#print axioms pruneKept_terms

end TensorEngine.Rules

namespace TensorEngine.Core.Gradient

#print axioms attained_sound
#print axioms updateAttained_sound

end TensorEngine.Core.Gradient

namespace TensorEngine.Core.Lookup

#print axioms selects_iff

end TensorEngine.Core.Lookup

namespace TensorEngine.Core.Structure

#print axioms signOuter_iff
#print axioms Desc.decide_sound
#print axioms Spec.deterministic
#print axioms rank_unread
#print axioms Desc.rank_sound
#print axioms RankSpec.deterministic

end TensorEngine.Core.Structure

namespace TensorEngine.Rules

#print axioms eval_floor_read
#print axioms floorExact_below
#print axioms floor_read_decided
#print axioms floor_read_overstated
#print axioms floor_premised_read
#print axioms eval_saturate_operand
#print axioms saturate_decided

#print axioms Exp.subst_add
#print axioms Exp.subst_sub
#print axioms Exp.subst_smul
#print axioms Exp.subst_one
#print axioms Exp.subst_plain
#print axioms Exp.eq_of_canon
#print axioms eval_subst
#print axioms projectMin_eval
#print axioms projectMin_map
#print axioms pairedTerms_min
#print axioms eval_min_iff

end TensorEngine.Rules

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

namespace TensorEngine.Core.Support

#print axioms sgn_xor
#print axioms sgn_flipOf
#print axioms has_bil
#print axioms has_depends
#print axioms Has.parity
#print axioms step_sound
#print axioms run_sound
#print axioms check_sound
#print axioms check_average
#print axioms values_flip
#print axioms check_expectation

end TensorEngine.Core.Support

namespace TensorEngine.Core.Ties

#print axioms eval_equivariant
#print axioms tie_invariant
#print axioms fixed_gradient
#print axioms no_copy_difference_component
#print axioms trajectory_fixed
#print axioms tied_trajectory
#print axioms gain_witness
#print axioms gain_trajectory
#print axioms swap_witness

end TensorEngine.Core.Ties

namespace TensorEngine.Core.Separable

#print axioms of_certifies
#print axioms step_agrees
#print axioms run_agrees
#print axioms chain_witness
#print axioms mixing_witness

end TensorEngine.Core.Separable

namespace TensorEngine.Core.Interval

#print axioms cellsInt_mem
#print axioms expectMany_sound
#print axioms expectRat_sound
#print axioms parity_sound
#print axioms parity_odd_expectation
#print axioms vanish_none
#print axioms vanish_simple

end TensorEngine.Core.Interval

namespace TensorEngine.Core.Term

#print axioms le_join_left
#print axioms le_join_right
#print axioms join_le
#print axioms up_mono
#print axioms then_up
#print axioms then_lo
#print axioms reach_upper
#print axioms reach_realized
#print axioms reach_live
#print axioms settle_sound
#print axioms passes_shared
#print axioms localAlong_true
#print axioms TensorEngine.Core.Term.Member.covers_all
#print axioms Test.coversPair_sound
#print axioms analyse_upper
#print axioms readings_sound
#print axioms tiled_sound
#print axioms wholeCut_sound
#print axioms aligned_sound
#print axioms analyse_certain
#print axioms analyse_position
#print axioms certain_projection
#print axioms time_upper
#print axioms time_certain
#print axioms normalizer_spec
#print axioms selection_whole
#print axioms rows_unknown
#print axioms kept_key
#print axioms covered_interval
#print axioms stride_not_covered
#print axioms other_position

end TensorEngine.Core.Term

namespace TensorEngine.Core.Moment

#print axioms sound
#print axioms sem_eq
#print axioms integral_denote
#print axioms relu_second
#print axioms abs_second
#print axioms leaky_second

end TensorEngine.Core.Moment

namespace TensorEngine.Core.Equiv

#print axioms Sign.sign_sound
#print axioms Sign.result_sound
#print axioms Sign.corrected_sound
#print axioms Sign.initial_constant_sound
#print axioms Sign.oddSlots_sound
#print axioms Sign.feedback_sound
#print axioms Sign.spread_sound
#print axioms Sign.scan_sound
#print axioms Weight.input_sound
#print axioms Weight.prod_sound
#print axioms Weight.add_sound
#print axioms Weight.equations_sound
#print axioms Weight.recurrence_sound
#print axioms Weight.power_sound
#print axioms Weight.pin_sound
#print axioms Weight.quotient_invariant
#print axioms Weight.slot_sound
#print axioms Weight.inherit_scale_sound
#print axioms Shift.plus_sound
#print axioms Shift.centered
#print axioms Shift.transport
#print axioms Shift.pull_sound
#print axioms Shift.normalized
#print axioms fixed_of_equivariant
#print axioms singleton_features
#print axioms Shift.reduce_sound
#print axioms degree_add
#print axioms degree_mul
#print axioms degree_sum
#print axioms degree_div
#print axioms coordinate_order
#print axioms fixed_sum
#print axioms contract_permutation
#print axioms constant_digit
#print axioms crop_inside
#print axioms packed_copy
#print axioms contract_translation
#print axioms copied_contraction
#print axioms copied_scale
#print axioms normalized_copy
#print axioms single_selection
#print axioms selected_scale
#print axioms slice_statistic
#print axioms local_pull
#print axioms joint

end TensorEngine.Core.Equiv
