/- Axiom checks of the verified core's soundness (`tests/test_core.py` reads them: only `propext`,
   `Classical.choice`, `Quot.sound`). -/
import TensorEngine.Proofs.Core.AxesEval
import TensorEngine.Proofs.Core.Coherence
import TensorEngine.Proofs.Core.Gradient
import TensorEngine.Proofs.Core.Lookup
import TensorEngine.Proofs.Core.Meaning
import TensorEngine.Proofs.Core.MomentActs
import TensorEngine.Proofs.Core.Parity
import TensorEngine.Proofs.Core.ReadsPull
import TensorEngine.Proofs.Core.Replay
import TensorEngine.Proofs.Core.Separable
import TensorEngine.Proofs.Core.Share
import TensorEngine.Proofs.Core.Support
import TensorEngine.Proofs.Core.Ties
import TensorEngine.Proofs.Core.Vanish
import TensorEngine.Proofs.Core.Verdict

namespace TensorEngine.Core.Axes

#print axioms tag_join_u_left
#print axioms tag_join_u_right
#print axioms tag_labelJoin_u_left
#print axioms tag_labelJoin_u_right
#print axioms tag_labelJoin_self
#print axioms tag_labelJoin_k
#print axioms joinTags_u
#print axioms joinSort_nil
#print axioms joinSort_single
#print axioms take1_append
#print axioms segments_spec
#print axioms eval_extProd
#print axioms eval_slotExt
#print axioms slotExt_single
#print axioms freshSlots_sort
#print axioms freshSlots_ext
#print axioms eqP_at
#print axioms segSlots_sorts
#print axioms segSlots_ext
#print axioms segTys_sorts
#print axioms segTys_ext
#print axioms mkOuts_exts
#print axioms reshape_sorts
#print axioms reshape_ext
#print axioms prodO_filter
#print axioms filter_length_le
#print axioms inferredOut_val
#print axioms inferredOut_builds
#print axioms mkOuts_val
#print axioms litProd_spec
#print axioms outExt_eval
#print axioms mapM_outExt
#print axioms sublist_flatMap_snd
#print axioms reshapePremises_holds
#print axioms premises_hold
#print axioms map_insertIdx
#print axioms map_eraseIdx
#print axioms slotExt_nil
#print axioms map_slotExt_getD
#print axioms type_perm
#print axioms type_bc
#print axioms type_drop
#print axioms unifyAtom_ext
#print axioms unify_ext
#print axioms unifyTy_ext
#print axioms unifyTys_ext
#print axioms type_aff
#print axioms set_case
#print axioms type_mod
#print axioms type_gat
#print axioms getD_map_slotExt
#print axioms slotExt_congr
#print axioms map_slotExt
#print axioms bestSlot_mem
#print axioms slotExt_setSort
#print axioms unifyLabel_sound
#print axioms type_cat
#print axioms type_outExts
#print axioms radix_sorts
#print axioms joinSort_u
#print axioms lprod_append
#print axioms lprod_reverse
#print axioms refines_iff
#print axioms refines_reverse
#print axioms Refines.prefix_prod
#print axioms lprod_take_dvd
#print axioms refines_chain
#print axioms Refines.inv_cons
#print axioms refines_ones
#print axioms refines_of_peel
#print axioms peel_step
#print axioms chain_refines
#print axioms radix_digits

end TensorEngine.Core.Axes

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

end TensorEngine.Core.Cert

namespace TensorEngine.Core.Coherence

#print axioms decide_sound
#print axioms initCoherent_decided

end TensorEngine.Core.Coherence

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

#print axioms Exp.subst_add
#print axioms Exp.subst_sub
#print axioms Exp.subst_smul
#print axioms Exp.subst_one
#print axioms Exp.subst_plain
#print axioms Exp.eq_of_canon
#print axioms eval_subst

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

#print axioms expectMany_sound
#print axioms parity_sound
#print axioms parity_odd_expectation
#print axioms vanish_none
#print axioms vanish_simple

end TensorEngine.Core.Interval

namespace TensorEngine.Core.Ext

#print axioms Mono.eval_perm
#print axioms Mono.eval_append
#print axioms Mono.eval_mul
#print axioms Poly.eval_append
#print axioms Poly.eval_perm
#print axioms Poly.eval_scale
#print axioms Poly.eval_mul
#print axioms Poly.eval_addTerm
#print axioms Poly.eval_foldr_addTerm
#print axioms Poly.eval_filter
#print axioms Poly.canon_eval
#print axioms Poly.eval_split
#print axioms Poly.eval_div
#print axioms fdiv_nat
#print axioms fmod_nat
#print axioms Poly.eval_fdiv
#print axioms Poly.eval_fmod
#print axioms Top.unique
#print axioms leaves_top
#print axioms fold_top
#print axioms arg_top
#print axioms lower_sound
#print axioms Dom.lbT
#print axioms Mono.eval_lb
#print axioms Poly.eval_lb
#print axioms nonneg_sound
#print axioms geq_sound
#print axioms boundPoly_sound
#print axioms norm_sound
#print axioms subst_vars
#print axioms refuted_sound
#print axioms subst_eval
#print axioms lookup_assign
#print axioms eqv_sound

end TensorEngine.Core.Ext

namespace TensorEngine.Core.Ix

#print axioms Window.ext_eval
#print axioms window_count
#print axioms window_ext_nonneg
#print axioms window_ncard
#print axioms window_tap_in_frame
#print axioms Box.length_eq
#print axioms Box.append
#print axioms Box.split
#print axioms box_cons
#print axioms flatten_lt
#print axioms unflatten_box
#print axioms flatten_unflatten
#print axioms unflatten_flatten
#print axioms radix_bijective
#print axioms catPick_spec
#print axioms catPick_of_lt
#print axioms take_sum_add_lt
#print axioms catPick_total
#print axioms set_at
#print axioms getD_at
#print axioms eval_cat
#print axioms cat_bijective
#print axioms eval_aff
#print axioms aff_reads
#print axioms gat_reads
#print axioms eval_mod
#print axioms mod_reads
#print axioms mod_inj
#print axioms mod_onto
#print axioms roll_bijective
#print axioms erase_at
#print axioms insert_at
#print axioms bc_reads
#print axioms drop_bijective
#print axioms box_iff
#print axioms getD_map_lt
#print axioms isPerm_perm
#print axioms perm_bijective
#print axioms dom_getD
#print axioms split_axis
#print axioms dom_set
#print axioms outExts_perm
#print axioms outExts_set
#print axioms outExts_aff
#print axioms outExts_bc
#print axioms outExts_drop
#print axioms sum_eval
#print axioms sum_nonneg'
#print axioms toNat_sum
#print axioms set_eq_split
#print axioms outExts_cat

#print axioms ix_reads
#print axioms chain_reads
#print axioms chainStages_chain
#print axioms typeStages_fold
#print axioms typeStages_chain
#print axioms typed_reads

end TensorEngine.Core.Ix

namespace TensorEngine.Core.Moment

#print axioms sound
#print axioms sem_eq
#print axioms integral_denote
#print axioms relu_second
#print axioms abs_second
#print axioms leaky_second

end TensorEngine.Core.Moment
