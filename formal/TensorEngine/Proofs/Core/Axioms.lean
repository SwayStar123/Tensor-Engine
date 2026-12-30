/- Axiom checks of the verified core's soundness (`tests/test_core.py` reads them: only `propext`,
   `Classical.choice`, `Quot.sound`). -/
import TensorEngine.Proofs.Core.AdamCompileMoving
import TensorEngine.Proofs.Core.AdamCompileSound
import TensorEngine.Proofs.Core.AdamLinkExample
import TensorEngine.Proofs.AdamTile.Witness
import TensorEngine.Proofs.AdamNet.GaugeWitness
import TensorEngine.Proofs.Core.Alternating
import TensorEngine.Proofs.Core.Alternative
import TensorEngine.Proofs.Core.AxisImage
import TensorEngine.Proofs.Core.Box
import TensorEngine.Proofs.Core.Broadcast
import TensorEngine.Proofs.Core.Canonical
import TensorEngine.Proofs.Core.Chart
import TensorEngine.Proofs.Core.Coherence
import TensorEngine.Proofs.Core.Consumer
import TensorEngine.Proofs.Core.ContextReads
import TensorEngine.Proofs.Core.Copy
import TensorEngine.Proofs.Core.Degree
import TensorEngine.Proofs.Core.DepthCert
import TensorEngine.Proofs.Core.DepthWitness
import TensorEngine.Proofs.Core.Dobrushin
import TensorEngine.Proofs.Core.Fresh
import TensorEngine.Proofs.Core.Gradient
import TensorEngine.Proofs.Core.InitMoment
import TensorEngine.Proofs.Core.Lookup
import TensorEngine.Proofs.Core.MehlerFits
import TensorEngine.Proofs.Core.Member
import TensorEngine.Proofs.Core.Moments
import TensorEngine.Proofs.Core.NetsorGrad
import TensorEngine.Proofs.Core.NetsorStream
import TensorEngine.Proofs.Core.NetsorTie
import TensorEngine.Proofs.Core.NetsorTrainKink
import TensorEngine.Proofs.Core.NormEntries
import TensorEngine.Proofs.Core.NormGroup
import TensorEngine.Proofs.Core.ParamUse
import TensorEngine.Proofs.Core.Parity
import TensorEngine.Proofs.Core.Premised
import TensorEngine.Proofs.Core.Projection
import TensorEngine.Proofs.Core.Prune
import TensorEngine.Proofs.Core.ReadPremises
import TensorEngine.Proofs.Core.ReadsLevels
import TensorEngine.Proofs.Core.ScalarAffine
import TensorEngine.Proofs.Core.ScalarBounds
import TensorEngine.Proofs.Core.ScalarDirection
import TensorEngine.Proofs.Core.ScalarFlat
import TensorEngine.Proofs.Core.ScalarReply
import TensorEngine.Proofs.Core.ScalarRows
import TensorEngine.Proofs.Core.ScalarSeries
import TensorEngine.Proofs.Core.Selection
import TensorEngine.Proofs.Core.Separable
import TensorEngine.Proofs.Core.Share
import TensorEngine.Proofs.Core.Shift
import TensorEngine.Proofs.Core.SignedReads
import TensorEngine.Proofs.Core.SlotPolynomial
import TensorEngine.Proofs.Core.Slots
import TensorEngine.Proofs.Core.Solver
import TensorEngine.Proofs.Core.StepBound
import TensorEngine.Proofs.Core.StepCoef
import TensorEngine.Proofs.Core.Support
import TensorEngine.Proofs.Core.Ties
import TensorEngine.Proofs.Core.TimeProgramMean
import TensorEngine.Proofs.Core.TimeStep
import TensorEngine.Proofs.Core.TimeUnits
import TensorEngine.Proofs.Core.Transport
import TensorEngine.Proofs.Core.ValueRows
import TensorEngine.Proofs.Core.ValueView
import TensorEngine.Proofs.Core.Vanish
import TensorEngine.Proofs.Core.Witness
import TensorEngine.Proofs.LocalHead.Gradient
import TensorEngine.Proofs.LocalHead.Layout
import TensorEngine.Proofs.LocalHead.Signals
import TensorEngine.Proofs.LocalHead.Smooth
import TensorEngine.Proofs.LocalHead.Witness

namespace TensorEngine.Programs.AdamTile

#print axioms width_ray
#print axioms fan_gauge
#print axioms ray_gauge
#print axioms step_tile
#print axioms Rect.compile_wf
#print axioms Rect.compile_regPW
#print axioms Rect.compile_poly
#print axioms Rect.instr_eq
#print axioms Rect.pass_eq
#print axioms Rect.grad_eq
#print axioms Rect.run_eq
#print axioms Rect.rows_eq
#print axioms split_iid
#print axioms Grid.seed_law
#print axioms Padded.initial
#print axioms Padded.forward
#print axioms Padded.transpose
#print axioms Padded.step
#print axioms Rect.seed_law
#print axioms Rect.exec_eq
#print axioms Rect.mul_backward_limit
#print axioms Rect.flat_limit
#print axioms Witness.admissible
#print axioms Witness.history

end TensorEngine.Programs.AdamTile

namespace TensorEngine.Core

#print axioms AdamCompile.Product.vjp
#print axioms AdamCompile.Plan.consumers_eq
#print axioms AdamCompile.Plan.cot_collect
#print axioms AdamCompile.Moving.step_moves
#print axioms AdamCompile.graph_participates
#print axioms AdamCompile.bindSite_lookup
#print axioms AdamCompile.checkFloorPolicy_sound
#print axioms AdamCompile.compileOpen_sound
#print axioms AdamCompile.compileFixed_sound
#print axioms AdamCompile.bindOrder_lookup
#print axioms AdamCompile.compileOrderOpen_sound
#print axioms AdamCompile.compileOrder_panels
#print axioms AdamCompile.compile_sound
#print axioms AdamCompile.Plan.floor_pos
#print axioms AdamCompile.Plan.gauge_fits
#print axioms AdamCompile.Plan.rendered
#print axioms AdamCompile.Plan.realizes_execution
#print axioms AdamCompile.Plan.Realizes.simulate
#print axioms AdamCompile.Plan.Realizes.trained
#print axioms AdamCompile.Plan.Realizes.stored
#print axioms AdamCompile.Plan.Realizes.raw_vjp
#print axioms AdamCompile.Plan.Realizes.decoded
#print axioms AdamCompile.Closed.regular
#print axioms AdamCompile.Plan.wf
#print axioms AdamCompile.Plan.poly
#print axioms AdamCompile.Plan.pass_eq
#print axioms AdamCompile.Plan.grad_eq
#print axioms AdamCompile.Plan.update_eq
#print axioms AdamCompile.Plan.train_eq
#print axioms AdamCompile.Plan.raw_eq
#print axioms AdamCompile.Plan.trained_eq
#print axioms AdamCompile.Plan.Gate.edge_eq
#print axioms AdamCompile.Plan.Gate.vjp
#print axioms AdamCompile.Plan.Gate.readings
#print axioms AdamCompile.Plan.Gate.edge_limit
#print axioms AdamCompile.Plan.Gate.edge_bounds
#print axioms AdamCompile.Stream.Libraries.floor_eq
#print axioms AdamCompile.Stream.Closed.regular
#print axioms AdamCompile.Stream.Closed.train_prefix
#print axioms AdamCompile.Stream.sample_index
#print axioms AdamCompile.Stream.examples
#print axioms AdamCompile.Stream.lookup_scatter
#print axioms AdamCompile.Stream.train_eq
#print axioms AdamCompile.Stream.raw_eq
#print axioms AdamCompile.Stream.trained_eq
#print axioms AdamCompile.Stream.decoded
#print axioms AdamCompile.Stream.edge_eq
#print axioms AdamCompile.Stream.raw_edge
#print axioms AdamCompile.Stream.edge_limit
#print axioms AdamCompile.Stream.readings
#print axioms AdamCompile.Changing.two_steps
#print axioms AdamCompile.Closed.floor_readings
#print axioms TensorEngine.Programs.AdamNet.RowStats.entry_bounds

#print axioms Overlap.inputOf_sound
#print axioms ValueRows.covered_sound
#print axioms ValueRows.view_sound
#print axioms ValueRows.column_sound
#print axioms ValueRows.order_injective
#print axioms ValueRows.value_energy
#print axioms ValueRows.value_lower
#print axioms ValueRows.rows_sound
#print axioms ValueRows.lead_sound
#print axioms ValueRows.supplement_at

#print axioms Consumer.dominates_sound
#print axioms SignedReads.cancelled_sound
#print axioms SignedReads.value_sound
#print axioms SignedReads.accepts_sound
#print axioms SignedReads.Binding.direct_sound
#print axioms Projection.place_sound
#print axioms Projection.paired_sound
#print axioms AxisImage.coverage
#print axioms AxisImage.crop_sound
#print axioms AxisImage.slots_sound
#print axioms AxisImage.regroup_sound
#print axioms Transport.analyse_sound
#print axioms Transport.separate_sound
#print axioms Transport.fixes_sound
#print axioms InitMoment.opposite_sound
#print axioms InitMoment.uncorrelated_sound
#print axioms InitMoment.combine_sound
#print axioms InitMoment.events_sound
#print axioms InitMoment.fresh_sound
#print axioms InitMoment.projected_sound
#print axioms InitMoment.shift_sound
#print axioms InitMoment.apart_sound
#print axioms InitMoment.normRead_sound
#print axioms InitMoment.projection_sound
#print axioms InitMoment.coupling_sound
#print axioms InitMoment.transfer_sound
#print axioms InitMoment.leaf_sound
#print axioms InitMoment.conditioned_sound
#print axioms InitMoment.addWrite_sound
#print axioms InitMoment.pass_sound
#print axioms InitMoment.retain_sound
#print axioms InitMoment.spread_sound
#print axioms InitMoment.budget_sound
#print axioms Alternating.check_sound
#print axioms Term.Canonical.equivalent_sound
#print axioms Dobrushin.check_sound
#print axioms Dobrushin.checkExp_sound
#print axioms Dobrushin.chain_memory
#print axioms Dobrushin.sinkhorn_floor
#print axioms Degree.ray_sound
#print axioms Degree.exact_sound
#print axioms Degree.floor_sound
#print axioms Degree.eval_agrees
#print axioms Memory.memory_sound
#print axioms Premises.apart_sound
#print axioms Premises.disjoint_reads
#print axioms Premises.scan_sound
#print axioms Premises.gate_sound
#print axioms Premises.fresh_sound
#print axioms Premises.covered_sound
#print axioms Premises.discharge_sound
#print axioms Premises.room_sound
#print axioms Cert.normRoom_sound
#print axioms Premises.erasure_sound
#print axioms Premises.spread_sound
#print axioms Premises.contracted_sound
#print axioms Premises.consumed_sound
#print axioms Copy.support_sound
#print axioms Copy.covered_sound
#print axioms Copy.literal_sound
#print axioms Copy.inheritPaths_sound
#print axioms Copy.source_sound
#print axioms Copy.scalar_sound
#print axioms Copy.negate_sound
#print axioms Copy.total_scale
#print axioms Copy.total_join
#print axioms Copy.multiply_sound
#print axioms Copy.inside_sound
#print axioms Copy.move_sound
#print axioms Copy.joined_sound
#print axioms Copy.reduce_sound
#print axioms Copy.contract_sound
#print axioms Copy.variesApart_sound
#print axioms Copy.route_sound
#print axioms Copy.meets_marked
#print axioms Copy.checked_sound
#print axioms Copy.misses_sound
#print axioms Copy.pulse_source
#print axioms Copy.pulse_literal
#print axioms Copy.pulse_crop
#print axioms Copy.pulse_move
#print axioms Copy.pulse_joined
#print axioms Copy.pulse_reduce
#print axioms Copy.pulse_negate
#print axioms Copy.pulse_route
#print axioms Copy.pulse_contract
#print axioms Copy.product_meeting
#print axioms Copy.contract_meeting
#print axioms Copy.scalar_meeting
#print axioms Copy.join_meeting
#print axioms Copy.normalized_sound
#print axioms Copy.covered_scalar
#print axioms Copy.exclusive_sound
#print axioms Copy.permute_sound
#print axioms Copy.jointlySymmetric_sound
#print axioms Copy.anchor_sound
#print axioms Copy.contrast_zero
#print axioms Fold.decide_sound
#print axioms DepthTie.decide_sound
#print axioms DepthTie.policy_tie_free
#print axioms DepthTie.tieDecided_none
#print axioms DepthTie.flip_mean_zero
#print axioms DepthTie.depth_sum_second_moment
#print axioms DepthTie.flipsOver_cross
#print axioms DepthTie.readings_premised
#print axioms DepthTie.residual_forward_of_flips
#print axioms DepthTie.residual_depth_bound_of_flips
#print axioms DepthTie.flipShown_bridged
#print axioms DepthTie.Kernel.carry
#print axioms DepthTie.Kernel.joint
#print axioms DepthTie.together
#print axioms DepthTie.sliced_neg
#print axioms DepthTie.fresh_of_symmetric
#print axioms DepthTie.decide_involution
#print axioms DepthTie.decide_flips
#print axioms DepthTie.Witness.graph_flips
#print axioms Cert.flipShows_flips
#print axioms Fold.history_sound
#print axioms ParamUse.coverage
#print axioms ParamUse.orientation
#print axioms ParamUse.outer
#print axioms ParamUse.features_sound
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
#print axioms Scalar.rowReply_sound
#print axioms Scalar.direction_sound
#print axioms Scalar.windowGuard_sound
#print axioms Scalar.facts_sound
#print axioms Scalar.step_activation_sound
#print axioms Scalar.Sample.jet_sound
#print axioms Scalar.Sample.still_sound
#print axioms Slots.Diagram.shift_sound
#print axioms Slots.Diagram.absorbs_sound
#print axioms Slots.Poly.output_sound
#print axioms Slots.Poly.moves_sound
#print axioms Slots.Poly.pairs_iff
#print axioms Slots.Poly.gates_iff
#print axioms Slots.Poly.affine_value
#print axioms Slots.Poly.collect_distinct
#print axioms Slots.individual_sound
#print axioms Slots.joint_sound
#print axioms Slots.D.flip
#print axioms Slots.Diagram.gates_complete
#print axioms Slots.Diagram.pairs_complete
#print axioms Slots.Diagram.score_sound
#print axioms Slots.Diagram.adds_sound
#print axioms Slots.Diagram.plain_sound
#print axioms Slots.Diagram.gates_sound
#print axioms Slots.Diagram.pairs_sound
#print axioms Slots.Diagram.carries_sound
#print axioms Slots.Diagram.normalized_sound
#print axioms Slots.Diagram.unitWeight_sound
#print axioms Slots.Diagram.radial_sound
#print axioms Slots.Diagram.exchange_sound
#print axioms Slots.Diagram.keepsSign_sound
#print axioms Scalar.affinity_sound
#print axioms Scalar.plain_sound
#print axioms Scalar.Sample.atInit_passes
#print axioms Scalar.Sample.liveSlots_dead
#print axioms Scalar.multiplicities_sound
#print axioms Scalar.uniform_sound
#print axioms ScalarMap.degree_sound
#print axioms ScalarMap.scalar_sound
#print axioms ScalarMap.Series.compute_sound
#print axioms Chart.compute_sound
#print axioms Chart.action_sound
#print axioms ContextReads.run_sound
#print axioms Chart.profile_sound
#print axioms Chart.localSlope_sound
#print axioms Chart.reflection
#print axioms ScalarMap.multiple_sound
#print axioms Scalar.known_sound
#print axioms Scalar.scaled_sound
#print axioms Scalar.carriesStrict_sound
#print axioms Scalar.strictImage_sound
#print axioms Scalar.evenPart_sound
#print axioms Scalar.shiftedMean_sound
#print axioms Scalar.hazards_sound
#print axioms Scalar.resolve_sound
#print axioms Scalar.keyReply_sound
#print axioms Scalar.diagonal_sound
#print axioms Scalar.samples_sound
#print axioms Scalar.Gain.Valid.compose
#print axioms Scalar.Gain.Valid.divisor
#print axioms Scalar.gain_action_sound
#print axioms Scalar.shift_action_sound
#print axioms Scalar.addition_sound
#print axioms Scalar.unionEmpty_sound
#print axioms Scalar.masked_gain_sound
#print axioms Scalar.masked_product_sound
#print axioms Scalar.union_support
#print axioms Scalar.signals_sound
#print axioms Scalar.analyze_sound
#print axioms Scalar.keeps_sound

end TensorEngine.Core

namespace TensorEngine.Orthogonal

#print axioms cross_moment
#print axioms sum_second_moment
#print axioms blocks_orthogonal
#print axioms block_second_moment
#print axioms convex_upper
#print axioms convex_gram_lower
#print axioms led_gram_lower

end TensorEngine.Orthogonal
namespace TensorEngine.Core.Box

#print axioms corner_sound
#print axioms corner_init

end TensorEngine.Core.Box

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

#print axioms sval_stepOrder
#print axioms sval_compact
#print axioms sval_merge
#print axioms round_roundTrip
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
#print axioms Program.certified_clock_bound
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
#print axioms Program.schedule_bounded
#print axioms Program.schedule_mean_state
#print axioms Program.fixed_match
#print axioms Program.fixed_rows
#print axioms Program.fixed_covariance
#print axioms Program.mean_filter
#print axioms Program.susceptible_sound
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
#print axioms stepBound_bounded
#print axioms stepBound_unsupported
#print axioms stepBound_growing
#print axioms stepBound_growing_unbounded
#print axioms stepBound_unsupported_unbounded
#print axioms stepBound_adam_unbounded

end TensorEngine.Core.Time

namespace TensorEngine.Core.Cert

#print axioms alternative_eq_some_iff
#print axioms mem_reread_iff
#print axioms momentAlternatives_eq
#print axioms add_forward_alternative
#print axioms mul_forward_alternative
#print axioms restsOn_iff
#print axioms flipShows_iff
#print axioms discharged_iff
#print axioms moment_sound_mul
#print axioms moment_sound_add
#print axioms moment_sound_norm
#print axioms fresh_sound
#print axioms withLimit_limit
#print axioms restsOn_route
#print axioms relabel_iff
#print axioms lifts_iff
#print axioms lifts_nil
#print axioms relabel_empty
#print axioms bwdLift_mask_nil
#print axioms lifted_site
#print axioms Solved.route_ok
#print axioms liftMask_spec
#print axioms settle_ub
#print axioms report_relabel_sound
#print axioms relabelled_spec
#print axioms named_relabelled
#print axioms credit_bwdPremise
#print axioms relabel_credit
#print axioms verdict_none_lexMax
#print axioms ubVerdict_none_bound
#print axioms reach_isSome
#print axioms masked_row
#print axioms feasible_masked
#print axioms masked_holds
#print axioms violated_none
#print axioms callFields_selects
#print axioms fieldsOf_selects
#print axioms readShare_spec
#print axioms fieldsOf_readShare
#print axioms restsOn_law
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
#print axioms decidedHere_iff
#print axioms premised_iff
#print axioms premised_unscoped
#print axioms premised_undecided
#print axioms coreAverage_true

end TensorEngine.Core.Cert

namespace TensorEngine.Core.Dependence

#print axioms independent_own
#print axioms independent_shared
#print axioms independent_draw

end TensorEngine.Core.Dependence

namespace TensorEngine.Core.Product

#print axioms producers_iff
#print axioms isolated_sound
#print axioms common_reads_no_one_sided
#print axioms decide_sound

end TensorEngine.Core.Product
namespace TensorEngine.Core.Netsor

#print axioms compile_sound
#print axioms compile_width
#print axioms CompileSound.conditioned
#print axioms compile_realized
#print axioms Projection.rows_law
#print axioms Projection.pack_law
#print axioms limitOps_atInputs
#print axioms Inputs.compile_factor
#print axioms Inputs.compile_stationary
#print axioms Inputs.Data.factor_leaf
#print axioms Inputs.Data.param_leaf
#print axioms CutScales.ofCert_eq_indexed
#print axioms indexedVariables_eq
#print axioms compile_wf
#print axioms compile_good
#print axioms nodes_inv
#print axioms sweep_inv
#print axioms input_vjp
#print axioms Prog.wf_sound
#print axioms Prog.rows_converge
#print axioms train_sound
#print axioms train_out_sound
#print axioms compile_steps
#print axioms Prog.delta_spec
#print axioms Prog.delta_bias
#print axioms Prog.biasAt_sgd
#print axioms Prog.biasAt_start
#print axioms Prog.net_seed
#print axioms Prog.logit_below
#print axioms train_converge
#print axioms Prog.pivots
#print axioms Prog.noKink
#print axioms Prog.lower_gain
#print axioms Prog.ev_gain
#print axioms limitOps_sound
#print axioms limitOps_gauge
#print axioms Stream.address_eq
#print axioms Stream.view_preserving
#print axioms Stream.mark_eq
#print axioms Stream.mark_gauge
#print axioms Stream.mark_sound
#print axioms FreshRow.gaussian
#print axioms withLimit_forward
#print axioms Prog.bwd_pivot
#print axioms Prog.step1_gram_pos
#print axioms Prog.gateOpen_of
#print axioms Prog.step1_sq_pos
#print axioms Prog.fwd1_pivot
#print axioms Prog.train_pivots
#print axioms Prog.rateNondeg_of_sign
#print axioms Prog.rateNondeg_of_single
#print axioms Prog.rateOk_of_sign
#print axioms Prog.pre1_lead
#print axioms Prog.Env.cot_cv
#print axioms Prog.HomGrad.cv
#print axioms bwdLimitOps_sound
#print axioms Prog.bwd_linear
#print axioms Prog.val_seed_linear
#print axioms Prog.HomGrad.gram
#print axioms Prog.ev_gainK
#print axioms Prog.bwd_gainK
#print axioms Prog.val_gainK
#print axioms Prog.HomGrad.lift
#print axioms Prog.HomGrad.lift_logits
#print axioms Prog.HomGrad.lift_value
#print axioms Prog.out_cv
#print axioms Prog.out_gainK
#print axioms Prog.HomGrad.lift_bounded
#print axioms bwdLimitOps_lift_bounded
#print axioms gradLimitOps_sound
#print axioms gradLimitOps_lift_bounded
#print axioms withLimit_grad
#print axioms gradNode_route_sound
#print axioms Expr.facK_atoms
#print axioms Prog.gainK_atoms
#print axioms Prog.logit_atoms
#print axioms gainForm_eval
#print axioms prepare_sound
#print axioms sameForm_eval
#print axioms ub_lift
#print axioms gaugeForm_gauge
#print axioms gaugeGain_bwdClass
#print axioms ruleGrad_linear
#print axioms bwdOk_chain
#print axioms RuleGraph.extend
#print axioms TieContext.valid_eq
#print axioms TieContext.alignments_eq
#print axioms preparedInfo_eq
#print axioms MoveScan.check_eq
#print axioms Prog.tie_eq_indexed
#print axioms Expr.keySet_gauss
#print axioms CotScan.batch_eq
#print axioms Prog.cotTable_eq_indexed
#print axioms tie_sound
#print axioms Tie.live
#print axioms readsFrom_sound
#print axioms chainRow_sound
#print axioms bwdForm_eval
#print axioms row_tie
#print axioms row_tie_gain
#print axioms row_tie_marked
#print axioms bwdRoute_spec
#print axioms bwdRoute_sound
#print axioms bwdLift_sound
#print axioms lossLaw_proved
#print axioms compile_lossLaw
#print axioms Model.Proved.loss
#print axioms Model.CrossEntropy.continuous
#print axioms Model.CrossEntropy.ne_zero
#print axioms Model.TracedValue.continuous
#print axioms Model.TracedValue.ne_zero
#print axioms compile_shaped
#print axioms Prog.shaped_sound
#print axioms compile_gauge
#print axioms Prog.delta_gauge
#print axioms Prog.biasAt_gauge
#print axioms Prog.net_gauge
#print axioms Prog.logitAt_gauge
#print axioms Prog.sgd_gauge
#print axioms Prog.sgd_val
#print axioms Prog.sgd_out

#print axioms cellLead_null
#print axioms cellLead_pos
#print axioms lin_null_iff
#print axioms cells_null
#print axioms cells_noAtom
#print axioms cells_pos
#print axioms cells_ne_pos
#print axioms cells_equiv
#print axioms cellLead_ne
#print axioms Prog.lower_omits
#print axioms Prog.fwd0_omits
#print axioms Prog.fwdFree_ro
#print axioms Prog.ro_omits
#print axioms Prog.lin0
#print axioms Prog.pre0_noAtom
#print axioms Prog.pre0_gate
#print axioms Prog.train0_noKink
#print axioms Prog.fwd1_repeat
#print axioms Prog.gateOpen
#print axioms Prog.gateFresh_refuses
#print axioms Expr.leaves_mono
#print axioms Expr.gauss_mono
#print axioms Expr.reluAll_of_vjpFree
#print axioms Prog.reluAll_iff
#print axioms Prog.kinkFree_iff
#print axioms Term.not_kinked_of_noVjp
#print axioms Term.noVjp_addAll
#print axioms Term.kinked_addAll
#print axioms Prog.lower_noVjp
#print axioms Prog.logit_noVjp
#print axioms Prog.seed1_noVjp
#print axioms Prog.pre1_noAtom
#print axioms Prog.ae_not_kinked1
#print axioms Prog.instr2_terms
#print axioms Prog.train2_term
#print axioms Prog.train_noKink
#print axioms Prog.trainNoKink
#print axioms Prog.unshared_refuses
#print axioms Prog.kinkFree_refuses
#print axioms Prog.trainKinkFresh_refuses
#print axioms Prog.noKink_stage
#print axioms Prog.exec_zero
#print axioms Prog.ev_init
#print axioms Prog.lower_init
#print axioms Expr.init_id
#print axioms Prog.pivotStar_zero
#print axioms Prog.zero_phi
#print axioms Tape.empPivot_zero
#print axioms Spec.rows_zeroed
#print axioms Prog.Good.mat_lt
#print axioms Prog.train_live
#print axioms Prog.train_zero
#print axioms Prog.train_start
#print axioms Prog.trained_zero
#print axioms Prog.fwd_scale
#print axioms Prog.ae_not_kinked0
#print axioms Prog.atInit_nil
#print axioms Prog.atInit_instr
#print axioms Prog.atInit_find
#print axioms Expr.zfree_init
#print axioms Expr.leaves_zfree
#print axioms Expr.vjpFree_init
#print axioms Prog.not_kinked_init
#print axioms Prog.rowMap_init
#print axioms Tape.pivot_null
end TensorEngine.Core.Netsor

namespace TensorEngine.Programs.GenX.NonSmooth

#print axioms zG_repeat
#print axioms zG_repeat_sq_pos
#print axioms pivot_ne_of_indep
#print axioms stdPi_aff_zero_null

end TensorEngine.Programs.GenX.NonSmooth

namespace TensorEngine.Core.Coherence

#print axioms decide_sound
#print axioms exact_sound
#print axioms initCoherent_decided

end TensorEngine.Core.Coherence

namespace TensorEngine.Core.Overlap

#print axioms producerOf_sound
#print axioms behind_sound
#print axioms lookupGram_spec
#print axioms source_sound
#print axioms lookupAt_sound
#print axioms mapM_some
#print axioms lookupsAt_sound
#print axioms maxCollision_spec
#print axioms gram_sound
#print axioms tied_spec
#print axioms shared_sound
#print axioms decide_sound
#print axioms pairShared_sound
#print axioms grams_sound
#print axioms lookupBuilt_sound
#print axioms bothSides_sound
#print axioms averageAt_sound
#print axioms summands_spec
#print axioms ledBy_sound
#print axioms additive_sound
#print axioms previous_sound
#print axioms states_sound
#print axioms streamLead_sound
#print axioms index_sound
#print axioms members_iff
#print axioms draws_sound
#print axioms tables_sound
#print axioms normSource_sound
#print axioms carried_sound
#print axioms keepsPosition_sound
#print axioms keySlot_sound
#print axioms fixedSupport_sound
#print axioms valueMap_sound
#print axioms valueInput_sound
#print axioms id_gram_lower
#print axioms id_average_upper
#print axioms prefix_energy_le
#print axioms stream_cross_bound
#print axioms stream_gram_lower
#print axioms leads_sound
#print axioms averages_sound

end TensorEngine.Core.Overlap

namespace TensorEngine.Core.Slices

#print axioms facts_sound
#print axioms slicedSum_sound
#print axioms uncorrelated_sound

end TensorEngine.Core.Slices

namespace TensorEngine.Rules

#print axioms pruneKept_terms

end TensorEngine.Rules

namespace TensorEngine.Core.Selection

#print axioms once_injective

end TensorEngine.Core.Selection

namespace TensorEngine.Core.Gradient

#print axioms grows_iff
#print axioms attained_sound
#print axioms updateAttained_sound

end TensorEngine.Core.Gradient

namespace TensorEngine.Core.Lookup

#print axioms selects_iff
#print axioms sign_update_onehot
#print axioms sign_update_onehot_abs
#print axioms readShare_sound
#print axioms readShare_sound_witness

end TensorEngine.Core.Lookup

namespace TensorEngine.Core.Cert

#print axioms termMomentRests_ok
#print axioms momentChecks_sound
#print axioms norm_passthrough_premises

end TensorEngine.Core.Cert

namespace TensorEngine.Core.NormEntries

#print axioms unitEntries_iff
#print axioms unit_iff
#print axioms uncentred_iff
#print axioms rmsnormGain_own_update
#print axioms flat_step_ms
#print axioms rmsnorm_ms
#print axioms rmsnormGain_own_update_ms
#print axioms rmsnormGain_own_update_unit
#print axioms layernormGain_own_update_unit
#print axioms rmsnormGain_own_update_floor
#print axioms perp_sq
#print axioms perp_sq_le
#print axioms perp_affine
#print axioms rmsnorm_change_perp
#print axioms rmsnorm_change_share
#print axioms rmsnormGain_change
#print axioms layernorm_change
#print axioms flat_change_share

end TensorEngine.Core.NormEntries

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
#print axioms maskLag_sound
#print axioms flow_sound
#print axioms demand_sound
#print axioms weights_sound
#print axioms join_holds
#print axioms combine_holds
#print axioms seedAt_holds
#print axioms pullAt_length
#print axioms pullAt_holds
#print axioms pullEventually_holds
#print axioms seedEventually_holds
#print axioms mask_shows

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
#print axioms ownInputs_iff
#print axioms batch_certifies
#print axioms batch_agrees
#print axioms step_agrees
#print axioms run_agrees
#print axioms chain_witness
#print axioms mixing_witness

end TensorEngine.Core.Separable

namespace TensorEngine.Core.Interval

#print axioms cellsInt_mem
#print axioms expectMany_sound
#print axioms expectRat_sound
#print axioms Nest.integrate_sound
#print axioms Nest.translated_sound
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

#print axioms Valued.held_hasDerivAt
#print axioms Valued.vjp_hasDerivAt_nodes
#print axioms Valued.vjp_hasDerivAt
#print axioms Valued.vjp_hasDerivAt_eval
#print axioms Valued.vjpInput_hasDerivAt
#print axioms Valued.vjpLeaf_hasDerivAt
#print axioms pair_pull
#print axioms boxMax_eq
#print axioms Fn.hasDerivAt
#print axioms Valued.held_fixed
#print axioms boxSum_filter
#print axioms Valued.send_moved
end TensorEngine.Core.Term

namespace TensorEngine.Core.Mehler

#print axioms TensorEngine.Core.Mehler.sound

end TensorEngine.Core.Mehler

namespace TensorEngine.Core.HermiteGauss

#print axioms correlation_mem_enclosure

end TensorEngine.Core.HermiteGauss

namespace TensorEngine.Core.Moment

#print axioms sound
#print axioms sem_eq
#print axioms integral_denote
#print axioms relu_second
#print axioms abs_second
#print axioms leaky_second

end TensorEngine.Core.Moment

namespace TensorEngine.Rules

#print axioms branchesAgree_eval
#print axioms branchesAgree_pure
#print axioms averaged_read
#print axioms meanFree_terms
#print axioms broadcast_eval
#print axioms broadcastValue_mono
#print axioms trainingMeanGap_sound
#print axioms meanFree_every
#print axioms meanFree_pick
#print axioms meanFree_eval
#print axioms agreeingReads_sound
#print axioms agreeingReads_subst
#print axioms agreeingReads_subst_witness
#print axioms meanFree_witness
#print axioms averagedPremised_entry

end TensorEngine.Rules

namespace TensorEngine.Core.Cert

#print axioms averagePremised_stated
#print axioms choices_complete
#print axioms rowCheck_implied
#print axioms lazyEntries_covered
#print axioms imposed
#print axioms imposed_holds
#print axioms certified_maximal

end TensorEngine.Core.Cert
namespace TensorEngine.Core.SolverData

#print axioms accepts_sound
#print axioms answer_sound

end TensorEngine.Core.SolverData

namespace TensorEngine.Core.MaxPlus

#print axioms solve_holds
#print axioms solve_least

end TensorEngine.Core.MaxPlus

namespace TensorEngine.Core.Cert

#print axioms gain_coordinates
#print axioms coefVerdict_sound
#print axioms Derived.uncredited_sound
#print axioms coefLines_rejected
#print axioms sweep_least
#print axioms offMinima_atPoint
#print axioms stepLines_minima
#print axioms lookupScale_offMinima
#print axioms coreAverage_offMinima
#print axioms readUnion_mem
#print axioms ledVars_read
#print axioms gradOf_led
#print axioms stepLines_grad
#print axioms depthRequires_sound
#print axioms depthBounds_sound
#print axioms DepthUpper.covers
#print axioms writeFactor_reads
#print axioms gradOf_stream_bound
#print axioms ledFault_sound
#print axioms unmet_led
#print axioms stepRule_reads
#print axioms otherScale_gs
#print axioms fieldsOf_shape
#print axioms fieldsOf_otherScale_gs
#print axioms otherGrad_seeds
#print axioms epsOf_sized

end TensorEngine.Core.Cert

namespace TensorEngine.Core.Witness

#print axioms accepted_sound
#print axioms ray_sound
#print axioms depth_sound
#print axioms given_sound
#print axioms targets_sound
#print axioms live_sound
#print axioms plain_sound
#print axioms bwdAll_sound
#print axioms fwdAll_sound
#print axioms all_sound

end TensorEngine.Core.Witness

namespace TensorEngine.Core.Step
#print axioms leaf_sound
#print axioms change_sound
#print axioms value_sound
end TensorEngine.Core.Step

namespace TensorEngine.Programs.AdamNet.LocalHead

#print axioms Code.pl
#print axioms Template.link
#print axioms lower_spec
#print axioms poly_slope
#print axioms val_smooth
#print axioms exp_not_pl
#print axioms layout
#print axioms repeat_pair
#print axioms dense_sizes
#print axioms val_softmax
#print axioms val_softBack
#print axioms val_ce
#print axioms val_rms
#print axioms val_rmsBack
#print axioms val_rotate
#print axioms val_compile
#print axioms group_pl
#print axioms group_gradient
#print axioms stream
#print axioms gain_gradient
#print axioms readout
#print axioms ce_gradient
#print axioms gate
#print axioms trained_group
#print axioms Witness.admissible
#print axioms Witness.moves
#print axioms Witness.positive

end TensorEngine.Programs.AdamNet.LocalHead
namespace TensorEngine.Programs.AdamNet

#print axioms Batch.union_wf
#print axioms Batch.union_poly
#print axioms Batch.pass_copy
#print axioms Batch.read_copy
#print axioms Batch.gather_eq
#print axioms Batch.register
#print axioms Batch.run_eq
#print axioms Batch.gauge_transport
#print axioms Batch.raw_eq
#print axioms Batch.trained_eq
#print axioms Batch.decodeW_exec
#print axioms Batch.avg_limitW
#print axioms Batch.mom_limitW
#print axioms Batch.own_limitW
#print axioms Batch.vown_avgW
#print axioms Batch.mul_backward_limitW
#print axioms Batch.rawRow_eq
#print axioms Batch.raw_mul_backward_rule

#print axioms Net.runW_plain
#print axioms Net.runW_mat
#print axioms Net.runW_vec
#print axioms Group.coeffs
#print axioms Powers.fits_iff
#print axioms rendered_fits
#print axioms Gauge.matrix_reads
#print axioms Gauge.vector_read
#print axioms Net.raw_gradient
#print axioms Net.gauge_transport
#print axioms Net.gauge_row
#print axioms Net.decodeW_exec
#print axioms Net.Poly.kernelW
#print axioms Net.avg_limitW
#print axioms Net.own_limitW
#print axioms Net.mom_limitW
#print axioms Net.vown_avgW
#print axioms Net.mul_backward_limitW
#print axioms Net.raw_mul_backward_rule
#print axioms Net.unit_productW
#print axioms SwiGLU.stored_gradient
#print axioms SwiGLU.scheduled
#print axioms SquareHead.vector_change

end TensorEngine.Programs.AdamNet

namespace TensorEngine.Core.AdamCompile

#print axioms Link.Jet.column
#print axioms Link.literal_floor
#print axioms Link.Program.floor_source
#print axioms Link.ix_fixed
#print axioms Link.pull_local
#print axioms Link.normalized
#print axioms Link.Program.local
#print axioms Link.Program.template
#print axioms Link.Match.sound
#print axioms Link.Example.copies
#print axioms Link.Example.wrong_column
#print axioms Link.Example.reversed
#print axioms Plan.head_width
#print axioms Plan.one_head
#print axioms Plan.dense_seed
#print axioms Plan.dense_forward
#print axioms Plan.dense_transpose
#print axioms Plan.dense_step
#print axioms Linked.value_eq
#print axioms Linked.pass_eq
#print axioms Linked.trained
#print axioms compileLinked_sound
#print axioms Bound.factor
#print axioms Bound.decoded
#print axioms compileBound_sound

end TensorEngine.Core.AdamCompile
