// Lean compiler output
// Module: TensorEngine.Rules.Lang
// Imports: public import Init public meta import Init public import TensorEngine.Rules.Read
#include <lean/lean.h>
#if defined(__clang__)
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wunused-label"
#elif defined(__GNUC__) && !defined(__CLANG__)
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wunused-label"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#endif
#ifdef __cplusplus
extern "C" {
#endif
lean_object* l_List_reverse___redArg(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_add(lean_object*, lean_object*);
lean_object* lean_array_to_list(lean_object*);
lean_object* lean_mk_empty_array_with_capacity(lean_object*);
lean_object* l_List_foldl___at___00Array_appendList_spec__0___redArg(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_structureOf(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_opDepthCoherencePolicy(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_nth___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_need___redArg(lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_rankOf(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_shareOf(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_broadcastMeanOf(lean_object*, lean_object*, lean_object*);
lean_object* l_List_lengthTR___redArg(lean_object*);
lean_object* l_Nat_reprFast(lean_object*);
lean_object* lean_string_append(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_sub(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Claim_value(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_smul(lean_object*, lean_object*);
lean_object* l_List_appendTR___redArg(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_maxList(lean_object*);
uint8_t lp_TensorEngine_TensorEngine_Rules_Exp_le(lean_object*, lean_object*);
uint8_t l_List_isEmpty___redArg(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Claim_exponent(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Claim_present(lean_object*, lean_object*, lean_object*);
uint8_t lp_TensorEngine_List_elem___at___00TensorEngine_Rules_opDepthCoherencePolicy_spec__0(lean_object*, lean_object*);
uint8_t lean_string_dec_eq(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_requireLe(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_emit(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_updateGains(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_sumGains(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_propagationGain(lean_object*, lean_object*, lean_object*, lean_object*);
uint8_t lp_TensorEngine_TensorEngine_Rules_initCoherent(lean_object*, lean_object*);
uint8_t lp_TensorEngine_TensorEngine_Rules_copyCommonAt(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_ctorIdx(uint8_t);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_ctorIdx___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_ctorElim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_ctorElim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_ctorElim(lean_object*, lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_ctorElim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_sigma_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_sigma_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_sigma_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_sigma_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_mu_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_mu_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_mu_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_mu_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_grown_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_grown_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_grown_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_grown_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_grad_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_grad_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_grad_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_grad_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_factor_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_factor_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_factor_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_factor_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_paramFanIn_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_paramFanIn_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_paramFanIn_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_paramFanIn_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_paramFanOut_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_paramFanOut_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_paramFanOut_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_paramFanOut_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_outputSize_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_outputSize_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_outputSize_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_outputSize_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_inputSize_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_inputSize_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_inputSize_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_inputSize_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_overSize_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_overSize_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_overSize_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_overSize_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_routedOutput_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_routedOutput_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_routedOutput_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_routedOutput_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_supportOverSize_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_supportOverSize_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_supportOverSize_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_supportOverSize_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_group_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_group_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_group_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_group_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_activeMembers_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_activeMembers_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_activeMembers_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_activeMembers_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_rank_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_rank_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_rank_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_rank_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_share_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_share_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_share_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_share_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_broadcastMean_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_broadcastMean_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_broadcastMean_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_broadcastMean_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_ctorIdx(uint8_t);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_ctorIdx___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_ctorElim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_ctorElim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_ctorElim(lean_object*, lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_ctorElim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_positions_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_positions_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_positions_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_positions_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_actionPositions_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_actionPositions_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_actionPositions_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_actionPositions_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_backwardActionPositions_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_backwardActionPositions_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_backwardActionPositions_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_backwardActionPositions_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_depth_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_depth_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_depth_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_depth_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_support_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_support_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_support_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_support_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_keys_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_keys_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_keys_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_keys_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_size_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_size_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_size_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_size_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_ctorIdx(uint8_t);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_ctorIdx___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_ctorElim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_ctorElim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_ctorElim(lean_object*, lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_ctorElim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_structure_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_structure_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_structure_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_structure_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_depthHow_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_depthHow_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_depthHow_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_depthHow_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_gradientScale_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_gradientScale_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_gradientScale_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_gradientScale_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_channel_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_channel_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_channel_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_channel_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_fn_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_fn_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_fn_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_fn_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_normKind_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_normKind_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_normKind_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_normKind_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_ctorIdx(uint8_t);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_ctorIdx___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_ctorElim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_ctorElim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_ctorElim(lean_object*, lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_ctorElim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_hasParam_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_hasParam_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_hasParam_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_hasParam_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_initCoherent_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_initCoherent_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_initCoherent_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_initCoherent_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_depthTied_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_depthTied_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_depthTied_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_depthTied_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_selects_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_selects_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_selects_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_selects_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_transpose_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_transpose_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_transpose_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_transpose_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_normalized_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_normalized_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_normalized_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_normalized_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_batched_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_batched_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_batched_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_batched_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_copyCommon_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_copyCommon_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_copyCommon_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_copyCommon_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_insertsConstant_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_insertsConstant_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_insertsConstant_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_insertsConstant_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Str_ctorIdx(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Str_ctorIdx___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Str_ctorElim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Str_ctorElim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Str_ctorElim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Str_var_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Str_var_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Str_lit_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Str_lit_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_ctorIdx(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_ctorIdx___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_input_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_input_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_change_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_change_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_var_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_var_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_attr_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_attr_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_unit_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_unit_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_none_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_none_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_sum_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_sum_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_sub_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_sub_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_scale_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_scale_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_cat_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_cat_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_maxOf_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_maxOf_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_saturate_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_saturate_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_orElse_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_orElse_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_claim_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_claim_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_term_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_term_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_ite_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_ite_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_case_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_case_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_need_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_need_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_letE_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_letE_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_ref_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_ref_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_require_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_require_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_fail_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_fail_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_regime_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_regime_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_emit_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_emit_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_seq_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_seq_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_updateGains_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_updateGains_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_sumGains_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_sumGains_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_propagationGain_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_propagationGain_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Args_ctorIdx(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Args_ctorIdx___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Args_ctorElim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Args_ctorElim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Args_ctorElim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Args_nil_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Args_nil_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Args_cons_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Args_cons_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cases_ctorIdx(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cases_ctorIdx___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cases_ctorElim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cases_ctorElim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cases_ctorElim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cases_nil_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cases_nil_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cases_cons_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cases_cons_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_ctorIdx(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_ctorIdx___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_ctorElim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_ctorElim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_ctorElim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_absent_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_absent_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_flag_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_flag_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_strIn_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_strIn_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_le_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_le_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_not_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_not_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_and_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_and_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_or_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_or_elim(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_oneTerm___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 24, .m_capacity = 24, .m_length = 23, .m_data = "expected one term, got "};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_oneTerm___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_oneTerm___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_oneTerm(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_optTerm(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Env_var___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "op.param"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Env_var___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Env_var___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Env_var___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "grad"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Env_var___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Env_var___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Env_var___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "factor"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Env_var___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Env_var___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Env_var___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "inputs[0]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Env_var___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Env_var___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Env_var___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "attrs[over]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Env_var___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Env_var___closed__4_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Env_var___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 24, .m_capacity = 24, .m_length = 23, .m_data = "invalid grouped routing"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Env_var___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Env_var___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Env_var___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Env_var___closed__5_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Env_var___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Env_var___closed__6_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Env_var(lean_object*, uint8_t, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Env_var___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Env_attr(lean_object*, uint8_t);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Env_attr___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Env_str(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_Env_flag(lean_object*, uint8_t);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Env_flag___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_combinations_spec__0(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_combinations___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_combinations___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_combinations___closed__0_value;
static const lean_array_object lp_TensorEngine_TensorEngine_Rules_combinations___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_array_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 246}, .m_size = 0, .m_capacity = 0, .m_data = {}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_combinations___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_combinations___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_combinations(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00__private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Rules_combinations_spec__1_spec__1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Rules_combinations_spec__1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_claimTerms_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldlM___at___00TensorEngine_Rules_claimTerms_spec__1(uint8_t, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldlM___at___00TensorEngine_Rules_claimTerms_spec__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_claimTerms(lean_object*, lean_object*, uint8_t, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_claimTerms___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_requireAll(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_emitAll(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Env_atExact(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_eval_spec__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_eval_spec__3(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_eval_spec__4(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_eval_spec__4___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_eval_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Rules_eval_spec__1(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_evalCase___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "no rule for '"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_evalCase___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_evalCase___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_evalCase___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "'"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_evalCase___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_evalCase___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_eval___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "xs[i]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_eval___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_eval___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_eval___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "dxs[i]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_eval___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_eval___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_eval___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_eval___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_eval___closed__2_value;
static const lean_array_object lp_TensorEngine_TensorEngine_Rules_eval___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_array_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 246}, .m_size = 0, .m_capacity = 0, .m_data = {}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_eval___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_eval___closed__3_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_evalArgs(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_eval___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "term "};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_eval___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_eval___closed__4_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_eval___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = ": "};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_eval___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_eval___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_eval___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 18, .m_capacity = 18, .m_length = 17, .m_data = " terms, expected "};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_eval___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_eval___closed__6_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_holds(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_eval___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "missing "};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_eval___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_eval___closed__7_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_eval___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "bound "};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_eval___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_eval___closed__8_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_eval(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_evalCase(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_evalCase___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_RuleSet_runForward(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_RuleSet_runDelta(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_RuleSet_runBackward_spec__0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "shared"};
static const lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_RuleSet_runBackward_spec__0___closed__0 = (const lean_object*)&lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_RuleSet_runBackward_spec__0___closed__0_value;
static const lean_string_object lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_RuleSet_runBackward_spec__0___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 1, .m_capacity = 1, .m_length = 0, .m_data = ""};
static const lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_RuleSet_runBackward_spec__0___closed__1 = (const lean_object*)&lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_RuleSet_runBackward_spec__0___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_RuleSet_runBackward_spec__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_RuleSet_runBackward(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_RuleSet_runParamActivation___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 17, .m_capacity = 17, .m_length = 16, .m_data = "a parameter rule"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_RuleSet_runParamActivation___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_RuleSet_runParamActivation___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_RuleSet_runParamActivation(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_ctorIdx(uint8_t v_x_1_){
_start:
{
switch(v_x_1_)
{
case 0:
{
lean_object* v___x_2_; 
v___x_2_ = lean_unsigned_to_nat(0u);
return v___x_2_;
}
case 1:
{
lean_object* v___x_3_; 
v___x_3_ = lean_unsigned_to_nat(1u);
return v___x_3_;
}
case 2:
{
lean_object* v___x_4_; 
v___x_4_ = lean_unsigned_to_nat(2u);
return v___x_4_;
}
case 3:
{
lean_object* v___x_5_; 
v___x_5_ = lean_unsigned_to_nat(3u);
return v___x_5_;
}
case 4:
{
lean_object* v___x_6_; 
v___x_6_ = lean_unsigned_to_nat(4u);
return v___x_6_;
}
case 5:
{
lean_object* v___x_7_; 
v___x_7_ = lean_unsigned_to_nat(5u);
return v___x_7_;
}
case 6:
{
lean_object* v___x_8_; 
v___x_8_ = lean_unsigned_to_nat(6u);
return v___x_8_;
}
case 7:
{
lean_object* v___x_9_; 
v___x_9_ = lean_unsigned_to_nat(7u);
return v___x_9_;
}
case 8:
{
lean_object* v___x_10_; 
v___x_10_ = lean_unsigned_to_nat(8u);
return v___x_10_;
}
case 9:
{
lean_object* v___x_11_; 
v___x_11_ = lean_unsigned_to_nat(9u);
return v___x_11_;
}
case 10:
{
lean_object* v___x_12_; 
v___x_12_ = lean_unsigned_to_nat(10u);
return v___x_12_;
}
case 11:
{
lean_object* v___x_13_; 
v___x_13_ = lean_unsigned_to_nat(11u);
return v___x_13_;
}
case 12:
{
lean_object* v___x_14_; 
v___x_14_ = lean_unsigned_to_nat(12u);
return v___x_14_;
}
case 13:
{
lean_object* v___x_15_; 
v___x_15_ = lean_unsigned_to_nat(13u);
return v___x_15_;
}
case 14:
{
lean_object* v___x_16_; 
v___x_16_ = lean_unsigned_to_nat(14u);
return v___x_16_;
}
case 15:
{
lean_object* v___x_17_; 
v___x_17_ = lean_unsigned_to_nat(15u);
return v___x_17_;
}
default: 
{
lean_object* v___x_18_; 
v___x_18_ = lean_unsigned_to_nat(16u);
return v___x_18_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_ctorIdx___boxed(lean_object* v_x_19_){
_start:
{
uint8_t v_x_boxed_20_; lean_object* v_res_21_; 
v_x_boxed_20_ = lean_unbox(v_x_19_);
v_res_21_ = lp_TensorEngine_TensorEngine_Rules_Var_ctorIdx(v_x_boxed_20_);
return v_res_21_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_ctorElim___redArg(lean_object* v_k_22_){
_start:
{
lean_inc(v_k_22_);
return v_k_22_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_ctorElim___redArg___boxed(lean_object* v_k_23_){
_start:
{
lean_object* v_res_24_; 
v_res_24_ = lp_TensorEngine_TensorEngine_Rules_Var_ctorElim___redArg(v_k_23_);
lean_dec(v_k_23_);
return v_res_24_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_ctorElim(lean_object* v_motive_25_, lean_object* v_ctorIdx_26_, uint8_t v_t_27_, lean_object* v_h_28_, lean_object* v_k_29_){
_start:
{
lean_inc(v_k_29_);
return v_k_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_ctorElim___boxed(lean_object* v_motive_30_, lean_object* v_ctorIdx_31_, lean_object* v_t_32_, lean_object* v_h_33_, lean_object* v_k_34_){
_start:
{
uint8_t v_t_boxed_35_; lean_object* v_res_36_; 
v_t_boxed_35_ = lean_unbox(v_t_32_);
v_res_36_ = lp_TensorEngine_TensorEngine_Rules_Var_ctorElim(v_motive_30_, v_ctorIdx_31_, v_t_boxed_35_, v_h_33_, v_k_34_);
lean_dec(v_k_34_);
lean_dec(v_ctorIdx_31_);
return v_res_36_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_sigma_elim___redArg(lean_object* v_sigma_37_){
_start:
{
lean_inc(v_sigma_37_);
return v_sigma_37_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_sigma_elim___redArg___boxed(lean_object* v_sigma_38_){
_start:
{
lean_object* v_res_39_; 
v_res_39_ = lp_TensorEngine_TensorEngine_Rules_Var_sigma_elim___redArg(v_sigma_38_);
lean_dec(v_sigma_38_);
return v_res_39_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_sigma_elim(lean_object* v_motive_40_, uint8_t v_t_41_, lean_object* v_h_42_, lean_object* v_sigma_43_){
_start:
{
lean_inc(v_sigma_43_);
return v_sigma_43_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_sigma_elim___boxed(lean_object* v_motive_44_, lean_object* v_t_45_, lean_object* v_h_46_, lean_object* v_sigma_47_){
_start:
{
uint8_t v_t_boxed_48_; lean_object* v_res_49_; 
v_t_boxed_48_ = lean_unbox(v_t_45_);
v_res_49_ = lp_TensorEngine_TensorEngine_Rules_Var_sigma_elim(v_motive_44_, v_t_boxed_48_, v_h_46_, v_sigma_47_);
lean_dec(v_sigma_47_);
return v_res_49_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_mu_elim___redArg(lean_object* v_mu_50_){
_start:
{
lean_inc(v_mu_50_);
return v_mu_50_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_mu_elim___redArg___boxed(lean_object* v_mu_51_){
_start:
{
lean_object* v_res_52_; 
v_res_52_ = lp_TensorEngine_TensorEngine_Rules_Var_mu_elim___redArg(v_mu_51_);
lean_dec(v_mu_51_);
return v_res_52_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_mu_elim(lean_object* v_motive_53_, uint8_t v_t_54_, lean_object* v_h_55_, lean_object* v_mu_56_){
_start:
{
lean_inc(v_mu_56_);
return v_mu_56_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_mu_elim___boxed(lean_object* v_motive_57_, lean_object* v_t_58_, lean_object* v_h_59_, lean_object* v_mu_60_){
_start:
{
uint8_t v_t_boxed_61_; lean_object* v_res_62_; 
v_t_boxed_61_ = lean_unbox(v_t_58_);
v_res_62_ = lp_TensorEngine_TensorEngine_Rules_Var_mu_elim(v_motive_57_, v_t_boxed_61_, v_h_59_, v_mu_60_);
lean_dec(v_mu_60_);
return v_res_62_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_grown_elim___redArg(lean_object* v_grown_63_){
_start:
{
lean_inc(v_grown_63_);
return v_grown_63_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_grown_elim___redArg___boxed(lean_object* v_grown_64_){
_start:
{
lean_object* v_res_65_; 
v_res_65_ = lp_TensorEngine_TensorEngine_Rules_Var_grown_elim___redArg(v_grown_64_);
lean_dec(v_grown_64_);
return v_res_65_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_grown_elim(lean_object* v_motive_66_, uint8_t v_t_67_, lean_object* v_h_68_, lean_object* v_grown_69_){
_start:
{
lean_inc(v_grown_69_);
return v_grown_69_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_grown_elim___boxed(lean_object* v_motive_70_, lean_object* v_t_71_, lean_object* v_h_72_, lean_object* v_grown_73_){
_start:
{
uint8_t v_t_boxed_74_; lean_object* v_res_75_; 
v_t_boxed_74_ = lean_unbox(v_t_71_);
v_res_75_ = lp_TensorEngine_TensorEngine_Rules_Var_grown_elim(v_motive_70_, v_t_boxed_74_, v_h_72_, v_grown_73_);
lean_dec(v_grown_73_);
return v_res_75_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_grad_elim___redArg(lean_object* v_grad_76_){
_start:
{
lean_inc(v_grad_76_);
return v_grad_76_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_grad_elim___redArg___boxed(lean_object* v_grad_77_){
_start:
{
lean_object* v_res_78_; 
v_res_78_ = lp_TensorEngine_TensorEngine_Rules_Var_grad_elim___redArg(v_grad_77_);
lean_dec(v_grad_77_);
return v_res_78_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_grad_elim(lean_object* v_motive_79_, uint8_t v_t_80_, lean_object* v_h_81_, lean_object* v_grad_82_){
_start:
{
lean_inc(v_grad_82_);
return v_grad_82_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_grad_elim___boxed(lean_object* v_motive_83_, lean_object* v_t_84_, lean_object* v_h_85_, lean_object* v_grad_86_){
_start:
{
uint8_t v_t_boxed_87_; lean_object* v_res_88_; 
v_t_boxed_87_ = lean_unbox(v_t_84_);
v_res_88_ = lp_TensorEngine_TensorEngine_Rules_Var_grad_elim(v_motive_83_, v_t_boxed_87_, v_h_85_, v_grad_86_);
lean_dec(v_grad_86_);
return v_res_88_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_factor_elim___redArg(lean_object* v_factor_89_){
_start:
{
lean_inc(v_factor_89_);
return v_factor_89_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_factor_elim___redArg___boxed(lean_object* v_factor_90_){
_start:
{
lean_object* v_res_91_; 
v_res_91_ = lp_TensorEngine_TensorEngine_Rules_Var_factor_elim___redArg(v_factor_90_);
lean_dec(v_factor_90_);
return v_res_91_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_factor_elim(lean_object* v_motive_92_, uint8_t v_t_93_, lean_object* v_h_94_, lean_object* v_factor_95_){
_start:
{
lean_inc(v_factor_95_);
return v_factor_95_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_factor_elim___boxed(lean_object* v_motive_96_, lean_object* v_t_97_, lean_object* v_h_98_, lean_object* v_factor_99_){
_start:
{
uint8_t v_t_boxed_100_; lean_object* v_res_101_; 
v_t_boxed_100_ = lean_unbox(v_t_97_);
v_res_101_ = lp_TensorEngine_TensorEngine_Rules_Var_factor_elim(v_motive_96_, v_t_boxed_100_, v_h_98_, v_factor_99_);
lean_dec(v_factor_99_);
return v_res_101_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_paramFanIn_elim___redArg(lean_object* v_paramFanIn_102_){
_start:
{
lean_inc(v_paramFanIn_102_);
return v_paramFanIn_102_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_paramFanIn_elim___redArg___boxed(lean_object* v_paramFanIn_103_){
_start:
{
lean_object* v_res_104_; 
v_res_104_ = lp_TensorEngine_TensorEngine_Rules_Var_paramFanIn_elim___redArg(v_paramFanIn_103_);
lean_dec(v_paramFanIn_103_);
return v_res_104_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_paramFanIn_elim(lean_object* v_motive_105_, uint8_t v_t_106_, lean_object* v_h_107_, lean_object* v_paramFanIn_108_){
_start:
{
lean_inc(v_paramFanIn_108_);
return v_paramFanIn_108_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_paramFanIn_elim___boxed(lean_object* v_motive_109_, lean_object* v_t_110_, lean_object* v_h_111_, lean_object* v_paramFanIn_112_){
_start:
{
uint8_t v_t_boxed_113_; lean_object* v_res_114_; 
v_t_boxed_113_ = lean_unbox(v_t_110_);
v_res_114_ = lp_TensorEngine_TensorEngine_Rules_Var_paramFanIn_elim(v_motive_109_, v_t_boxed_113_, v_h_111_, v_paramFanIn_112_);
lean_dec(v_paramFanIn_112_);
return v_res_114_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_paramFanOut_elim___redArg(lean_object* v_paramFanOut_115_){
_start:
{
lean_inc(v_paramFanOut_115_);
return v_paramFanOut_115_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_paramFanOut_elim___redArg___boxed(lean_object* v_paramFanOut_116_){
_start:
{
lean_object* v_res_117_; 
v_res_117_ = lp_TensorEngine_TensorEngine_Rules_Var_paramFanOut_elim___redArg(v_paramFanOut_116_);
lean_dec(v_paramFanOut_116_);
return v_res_117_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_paramFanOut_elim(lean_object* v_motive_118_, uint8_t v_t_119_, lean_object* v_h_120_, lean_object* v_paramFanOut_121_){
_start:
{
lean_inc(v_paramFanOut_121_);
return v_paramFanOut_121_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_paramFanOut_elim___boxed(lean_object* v_motive_122_, lean_object* v_t_123_, lean_object* v_h_124_, lean_object* v_paramFanOut_125_){
_start:
{
uint8_t v_t_boxed_126_; lean_object* v_res_127_; 
v_t_boxed_126_ = lean_unbox(v_t_123_);
v_res_127_ = lp_TensorEngine_TensorEngine_Rules_Var_paramFanOut_elim(v_motive_122_, v_t_boxed_126_, v_h_124_, v_paramFanOut_125_);
lean_dec(v_paramFanOut_125_);
return v_res_127_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_outputSize_elim___redArg(lean_object* v_outputSize_128_){
_start:
{
lean_inc(v_outputSize_128_);
return v_outputSize_128_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_outputSize_elim___redArg___boxed(lean_object* v_outputSize_129_){
_start:
{
lean_object* v_res_130_; 
v_res_130_ = lp_TensorEngine_TensorEngine_Rules_Var_outputSize_elim___redArg(v_outputSize_129_);
lean_dec(v_outputSize_129_);
return v_res_130_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_outputSize_elim(lean_object* v_motive_131_, uint8_t v_t_132_, lean_object* v_h_133_, lean_object* v_outputSize_134_){
_start:
{
lean_inc(v_outputSize_134_);
return v_outputSize_134_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_outputSize_elim___boxed(lean_object* v_motive_135_, lean_object* v_t_136_, lean_object* v_h_137_, lean_object* v_outputSize_138_){
_start:
{
uint8_t v_t_boxed_139_; lean_object* v_res_140_; 
v_t_boxed_139_ = lean_unbox(v_t_136_);
v_res_140_ = lp_TensorEngine_TensorEngine_Rules_Var_outputSize_elim(v_motive_135_, v_t_boxed_139_, v_h_137_, v_outputSize_138_);
lean_dec(v_outputSize_138_);
return v_res_140_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_inputSize_elim___redArg(lean_object* v_inputSize_141_){
_start:
{
lean_inc(v_inputSize_141_);
return v_inputSize_141_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_inputSize_elim___redArg___boxed(lean_object* v_inputSize_142_){
_start:
{
lean_object* v_res_143_; 
v_res_143_ = lp_TensorEngine_TensorEngine_Rules_Var_inputSize_elim___redArg(v_inputSize_142_);
lean_dec(v_inputSize_142_);
return v_res_143_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_inputSize_elim(lean_object* v_motive_144_, uint8_t v_t_145_, lean_object* v_h_146_, lean_object* v_inputSize_147_){
_start:
{
lean_inc(v_inputSize_147_);
return v_inputSize_147_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_inputSize_elim___boxed(lean_object* v_motive_148_, lean_object* v_t_149_, lean_object* v_h_150_, lean_object* v_inputSize_151_){
_start:
{
uint8_t v_t_boxed_152_; lean_object* v_res_153_; 
v_t_boxed_152_ = lean_unbox(v_t_149_);
v_res_153_ = lp_TensorEngine_TensorEngine_Rules_Var_inputSize_elim(v_motive_148_, v_t_boxed_152_, v_h_150_, v_inputSize_151_);
lean_dec(v_inputSize_151_);
return v_res_153_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_overSize_elim___redArg(lean_object* v_overSize_154_){
_start:
{
lean_inc(v_overSize_154_);
return v_overSize_154_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_overSize_elim___redArg___boxed(lean_object* v_overSize_155_){
_start:
{
lean_object* v_res_156_; 
v_res_156_ = lp_TensorEngine_TensorEngine_Rules_Var_overSize_elim___redArg(v_overSize_155_);
lean_dec(v_overSize_155_);
return v_res_156_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_overSize_elim(lean_object* v_motive_157_, uint8_t v_t_158_, lean_object* v_h_159_, lean_object* v_overSize_160_){
_start:
{
lean_inc(v_overSize_160_);
return v_overSize_160_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_overSize_elim___boxed(lean_object* v_motive_161_, lean_object* v_t_162_, lean_object* v_h_163_, lean_object* v_overSize_164_){
_start:
{
uint8_t v_t_boxed_165_; lean_object* v_res_166_; 
v_t_boxed_165_ = lean_unbox(v_t_162_);
v_res_166_ = lp_TensorEngine_TensorEngine_Rules_Var_overSize_elim(v_motive_161_, v_t_boxed_165_, v_h_163_, v_overSize_164_);
lean_dec(v_overSize_164_);
return v_res_166_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_routedOutput_elim___redArg(lean_object* v_routedOutput_167_){
_start:
{
lean_inc(v_routedOutput_167_);
return v_routedOutput_167_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_routedOutput_elim___redArg___boxed(lean_object* v_routedOutput_168_){
_start:
{
lean_object* v_res_169_; 
v_res_169_ = lp_TensorEngine_TensorEngine_Rules_Var_routedOutput_elim___redArg(v_routedOutput_168_);
lean_dec(v_routedOutput_168_);
return v_res_169_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_routedOutput_elim(lean_object* v_motive_170_, uint8_t v_t_171_, lean_object* v_h_172_, lean_object* v_routedOutput_173_){
_start:
{
lean_inc(v_routedOutput_173_);
return v_routedOutput_173_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_routedOutput_elim___boxed(lean_object* v_motive_174_, lean_object* v_t_175_, lean_object* v_h_176_, lean_object* v_routedOutput_177_){
_start:
{
uint8_t v_t_boxed_178_; lean_object* v_res_179_; 
v_t_boxed_178_ = lean_unbox(v_t_175_);
v_res_179_ = lp_TensorEngine_TensorEngine_Rules_Var_routedOutput_elim(v_motive_174_, v_t_boxed_178_, v_h_176_, v_routedOutput_177_);
lean_dec(v_routedOutput_177_);
return v_res_179_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_supportOverSize_elim___redArg(lean_object* v_supportOverSize_180_){
_start:
{
lean_inc(v_supportOverSize_180_);
return v_supportOverSize_180_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_supportOverSize_elim___redArg___boxed(lean_object* v_supportOverSize_181_){
_start:
{
lean_object* v_res_182_; 
v_res_182_ = lp_TensorEngine_TensorEngine_Rules_Var_supportOverSize_elim___redArg(v_supportOverSize_181_);
lean_dec(v_supportOverSize_181_);
return v_res_182_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_supportOverSize_elim(lean_object* v_motive_183_, uint8_t v_t_184_, lean_object* v_h_185_, lean_object* v_supportOverSize_186_){
_start:
{
lean_inc(v_supportOverSize_186_);
return v_supportOverSize_186_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_supportOverSize_elim___boxed(lean_object* v_motive_187_, lean_object* v_t_188_, lean_object* v_h_189_, lean_object* v_supportOverSize_190_){
_start:
{
uint8_t v_t_boxed_191_; lean_object* v_res_192_; 
v_t_boxed_191_ = lean_unbox(v_t_188_);
v_res_192_ = lp_TensorEngine_TensorEngine_Rules_Var_supportOverSize_elim(v_motive_187_, v_t_boxed_191_, v_h_189_, v_supportOverSize_190_);
lean_dec(v_supportOverSize_190_);
return v_res_192_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_group_elim___redArg(lean_object* v_group_193_){
_start:
{
lean_inc(v_group_193_);
return v_group_193_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_group_elim___redArg___boxed(lean_object* v_group_194_){
_start:
{
lean_object* v_res_195_; 
v_res_195_ = lp_TensorEngine_TensorEngine_Rules_Var_group_elim___redArg(v_group_194_);
lean_dec(v_group_194_);
return v_res_195_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_group_elim(lean_object* v_motive_196_, uint8_t v_t_197_, lean_object* v_h_198_, lean_object* v_group_199_){
_start:
{
lean_inc(v_group_199_);
return v_group_199_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_group_elim___boxed(lean_object* v_motive_200_, lean_object* v_t_201_, lean_object* v_h_202_, lean_object* v_group_203_){
_start:
{
uint8_t v_t_boxed_204_; lean_object* v_res_205_; 
v_t_boxed_204_ = lean_unbox(v_t_201_);
v_res_205_ = lp_TensorEngine_TensorEngine_Rules_Var_group_elim(v_motive_200_, v_t_boxed_204_, v_h_202_, v_group_203_);
lean_dec(v_group_203_);
return v_res_205_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_activeMembers_elim___redArg(lean_object* v_activeMembers_206_){
_start:
{
lean_inc(v_activeMembers_206_);
return v_activeMembers_206_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_activeMembers_elim___redArg___boxed(lean_object* v_activeMembers_207_){
_start:
{
lean_object* v_res_208_; 
v_res_208_ = lp_TensorEngine_TensorEngine_Rules_Var_activeMembers_elim___redArg(v_activeMembers_207_);
lean_dec(v_activeMembers_207_);
return v_res_208_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_activeMembers_elim(lean_object* v_motive_209_, uint8_t v_t_210_, lean_object* v_h_211_, lean_object* v_activeMembers_212_){
_start:
{
lean_inc(v_activeMembers_212_);
return v_activeMembers_212_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_activeMembers_elim___boxed(lean_object* v_motive_213_, lean_object* v_t_214_, lean_object* v_h_215_, lean_object* v_activeMembers_216_){
_start:
{
uint8_t v_t_boxed_217_; lean_object* v_res_218_; 
v_t_boxed_217_ = lean_unbox(v_t_214_);
v_res_218_ = lp_TensorEngine_TensorEngine_Rules_Var_activeMembers_elim(v_motive_213_, v_t_boxed_217_, v_h_215_, v_activeMembers_216_);
lean_dec(v_activeMembers_216_);
return v_res_218_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_rank_elim___redArg(lean_object* v_rank_219_){
_start:
{
lean_inc(v_rank_219_);
return v_rank_219_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_rank_elim___redArg___boxed(lean_object* v_rank_220_){
_start:
{
lean_object* v_res_221_; 
v_res_221_ = lp_TensorEngine_TensorEngine_Rules_Var_rank_elim___redArg(v_rank_220_);
lean_dec(v_rank_220_);
return v_res_221_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_rank_elim(lean_object* v_motive_222_, uint8_t v_t_223_, lean_object* v_h_224_, lean_object* v_rank_225_){
_start:
{
lean_inc(v_rank_225_);
return v_rank_225_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_rank_elim___boxed(lean_object* v_motive_226_, lean_object* v_t_227_, lean_object* v_h_228_, lean_object* v_rank_229_){
_start:
{
uint8_t v_t_boxed_230_; lean_object* v_res_231_; 
v_t_boxed_230_ = lean_unbox(v_t_227_);
v_res_231_ = lp_TensorEngine_TensorEngine_Rules_Var_rank_elim(v_motive_226_, v_t_boxed_230_, v_h_228_, v_rank_229_);
lean_dec(v_rank_229_);
return v_res_231_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_share_elim___redArg(lean_object* v_share_232_){
_start:
{
lean_inc(v_share_232_);
return v_share_232_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_share_elim___redArg___boxed(lean_object* v_share_233_){
_start:
{
lean_object* v_res_234_; 
v_res_234_ = lp_TensorEngine_TensorEngine_Rules_Var_share_elim___redArg(v_share_233_);
lean_dec(v_share_233_);
return v_res_234_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_share_elim(lean_object* v_motive_235_, uint8_t v_t_236_, lean_object* v_h_237_, lean_object* v_share_238_){
_start:
{
lean_inc(v_share_238_);
return v_share_238_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_share_elim___boxed(lean_object* v_motive_239_, lean_object* v_t_240_, lean_object* v_h_241_, lean_object* v_share_242_){
_start:
{
uint8_t v_t_boxed_243_; lean_object* v_res_244_; 
v_t_boxed_243_ = lean_unbox(v_t_240_);
v_res_244_ = lp_TensorEngine_TensorEngine_Rules_Var_share_elim(v_motive_239_, v_t_boxed_243_, v_h_241_, v_share_242_);
lean_dec(v_share_242_);
return v_res_244_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_broadcastMean_elim___redArg(lean_object* v_broadcastMean_245_){
_start:
{
lean_inc(v_broadcastMean_245_);
return v_broadcastMean_245_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_broadcastMean_elim___redArg___boxed(lean_object* v_broadcastMean_246_){
_start:
{
lean_object* v_res_247_; 
v_res_247_ = lp_TensorEngine_TensorEngine_Rules_Var_broadcastMean_elim___redArg(v_broadcastMean_246_);
lean_dec(v_broadcastMean_246_);
return v_res_247_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_broadcastMean_elim(lean_object* v_motive_248_, uint8_t v_t_249_, lean_object* v_h_250_, lean_object* v_broadcastMean_251_){
_start:
{
lean_inc(v_broadcastMean_251_);
return v_broadcastMean_251_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Var_broadcastMean_elim___boxed(lean_object* v_motive_252_, lean_object* v_t_253_, lean_object* v_h_254_, lean_object* v_broadcastMean_255_){
_start:
{
uint8_t v_t_boxed_256_; lean_object* v_res_257_; 
v_t_boxed_256_ = lean_unbox(v_t_253_);
v_res_257_ = lp_TensorEngine_TensorEngine_Rules_Var_broadcastMean_elim(v_motive_252_, v_t_boxed_256_, v_h_254_, v_broadcastMean_255_);
lean_dec(v_broadcastMean_255_);
return v_res_257_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_ctorIdx(uint8_t v_x_258_){
_start:
{
switch(v_x_258_)
{
case 0:
{
lean_object* v___x_259_; 
v___x_259_ = lean_unsigned_to_nat(0u);
return v___x_259_;
}
case 1:
{
lean_object* v___x_260_; 
v___x_260_ = lean_unsigned_to_nat(1u);
return v___x_260_;
}
case 2:
{
lean_object* v___x_261_; 
v___x_261_ = lean_unsigned_to_nat(2u);
return v___x_261_;
}
case 3:
{
lean_object* v___x_262_; 
v___x_262_ = lean_unsigned_to_nat(3u);
return v___x_262_;
}
case 4:
{
lean_object* v___x_263_; 
v___x_263_ = lean_unsigned_to_nat(4u);
return v___x_263_;
}
case 5:
{
lean_object* v___x_264_; 
v___x_264_ = lean_unsigned_to_nat(5u);
return v___x_264_;
}
default: 
{
lean_object* v___x_265_; 
v___x_265_ = lean_unsigned_to_nat(6u);
return v___x_265_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_ctorIdx___boxed(lean_object* v_x_266_){
_start:
{
uint8_t v_x_boxed_267_; lean_object* v_res_268_; 
v_x_boxed_267_ = lean_unbox(v_x_266_);
v_res_268_ = lp_TensorEngine_TensorEngine_Rules_Attr_ctorIdx(v_x_boxed_267_);
return v_res_268_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_ctorElim___redArg(lean_object* v_k_269_){
_start:
{
lean_inc(v_k_269_);
return v_k_269_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_ctorElim___redArg___boxed(lean_object* v_k_270_){
_start:
{
lean_object* v_res_271_; 
v_res_271_ = lp_TensorEngine_TensorEngine_Rules_Attr_ctorElim___redArg(v_k_270_);
lean_dec(v_k_270_);
return v_res_271_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_ctorElim(lean_object* v_motive_272_, lean_object* v_ctorIdx_273_, uint8_t v_t_274_, lean_object* v_h_275_, lean_object* v_k_276_){
_start:
{
lean_inc(v_k_276_);
return v_k_276_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_ctorElim___boxed(lean_object* v_motive_277_, lean_object* v_ctorIdx_278_, lean_object* v_t_279_, lean_object* v_h_280_, lean_object* v_k_281_){
_start:
{
uint8_t v_t_boxed_282_; lean_object* v_res_283_; 
v_t_boxed_282_ = lean_unbox(v_t_279_);
v_res_283_ = lp_TensorEngine_TensorEngine_Rules_Attr_ctorElim(v_motive_277_, v_ctorIdx_278_, v_t_boxed_282_, v_h_280_, v_k_281_);
lean_dec(v_k_281_);
lean_dec(v_ctorIdx_278_);
return v_res_283_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_positions_elim___redArg(lean_object* v_positions_284_){
_start:
{
lean_inc(v_positions_284_);
return v_positions_284_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_positions_elim___redArg___boxed(lean_object* v_positions_285_){
_start:
{
lean_object* v_res_286_; 
v_res_286_ = lp_TensorEngine_TensorEngine_Rules_Attr_positions_elim___redArg(v_positions_285_);
lean_dec(v_positions_285_);
return v_res_286_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_positions_elim(lean_object* v_motive_287_, uint8_t v_t_288_, lean_object* v_h_289_, lean_object* v_positions_290_){
_start:
{
lean_inc(v_positions_290_);
return v_positions_290_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_positions_elim___boxed(lean_object* v_motive_291_, lean_object* v_t_292_, lean_object* v_h_293_, lean_object* v_positions_294_){
_start:
{
uint8_t v_t_boxed_295_; lean_object* v_res_296_; 
v_t_boxed_295_ = lean_unbox(v_t_292_);
v_res_296_ = lp_TensorEngine_TensorEngine_Rules_Attr_positions_elim(v_motive_291_, v_t_boxed_295_, v_h_293_, v_positions_294_);
lean_dec(v_positions_294_);
return v_res_296_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_actionPositions_elim___redArg(lean_object* v_actionPositions_297_){
_start:
{
lean_inc(v_actionPositions_297_);
return v_actionPositions_297_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_actionPositions_elim___redArg___boxed(lean_object* v_actionPositions_298_){
_start:
{
lean_object* v_res_299_; 
v_res_299_ = lp_TensorEngine_TensorEngine_Rules_Attr_actionPositions_elim___redArg(v_actionPositions_298_);
lean_dec(v_actionPositions_298_);
return v_res_299_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_actionPositions_elim(lean_object* v_motive_300_, uint8_t v_t_301_, lean_object* v_h_302_, lean_object* v_actionPositions_303_){
_start:
{
lean_inc(v_actionPositions_303_);
return v_actionPositions_303_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_actionPositions_elim___boxed(lean_object* v_motive_304_, lean_object* v_t_305_, lean_object* v_h_306_, lean_object* v_actionPositions_307_){
_start:
{
uint8_t v_t_boxed_308_; lean_object* v_res_309_; 
v_t_boxed_308_ = lean_unbox(v_t_305_);
v_res_309_ = lp_TensorEngine_TensorEngine_Rules_Attr_actionPositions_elim(v_motive_304_, v_t_boxed_308_, v_h_306_, v_actionPositions_307_);
lean_dec(v_actionPositions_307_);
return v_res_309_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_backwardActionPositions_elim___redArg(lean_object* v_backwardActionPositions_310_){
_start:
{
lean_inc(v_backwardActionPositions_310_);
return v_backwardActionPositions_310_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_backwardActionPositions_elim___redArg___boxed(lean_object* v_backwardActionPositions_311_){
_start:
{
lean_object* v_res_312_; 
v_res_312_ = lp_TensorEngine_TensorEngine_Rules_Attr_backwardActionPositions_elim___redArg(v_backwardActionPositions_311_);
lean_dec(v_backwardActionPositions_311_);
return v_res_312_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_backwardActionPositions_elim(lean_object* v_motive_313_, uint8_t v_t_314_, lean_object* v_h_315_, lean_object* v_backwardActionPositions_316_){
_start:
{
lean_inc(v_backwardActionPositions_316_);
return v_backwardActionPositions_316_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_backwardActionPositions_elim___boxed(lean_object* v_motive_317_, lean_object* v_t_318_, lean_object* v_h_319_, lean_object* v_backwardActionPositions_320_){
_start:
{
uint8_t v_t_boxed_321_; lean_object* v_res_322_; 
v_t_boxed_321_ = lean_unbox(v_t_318_);
v_res_322_ = lp_TensorEngine_TensorEngine_Rules_Attr_backwardActionPositions_elim(v_motive_317_, v_t_boxed_321_, v_h_319_, v_backwardActionPositions_320_);
lean_dec(v_backwardActionPositions_320_);
return v_res_322_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_depth_elim___redArg(lean_object* v_depth_323_){
_start:
{
lean_inc(v_depth_323_);
return v_depth_323_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_depth_elim___redArg___boxed(lean_object* v_depth_324_){
_start:
{
lean_object* v_res_325_; 
v_res_325_ = lp_TensorEngine_TensorEngine_Rules_Attr_depth_elim___redArg(v_depth_324_);
lean_dec(v_depth_324_);
return v_res_325_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_depth_elim(lean_object* v_motive_326_, uint8_t v_t_327_, lean_object* v_h_328_, lean_object* v_depth_329_){
_start:
{
lean_inc(v_depth_329_);
return v_depth_329_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_depth_elim___boxed(lean_object* v_motive_330_, lean_object* v_t_331_, lean_object* v_h_332_, lean_object* v_depth_333_){
_start:
{
uint8_t v_t_boxed_334_; lean_object* v_res_335_; 
v_t_boxed_334_ = lean_unbox(v_t_331_);
v_res_335_ = lp_TensorEngine_TensorEngine_Rules_Attr_depth_elim(v_motive_330_, v_t_boxed_334_, v_h_332_, v_depth_333_);
lean_dec(v_depth_333_);
return v_res_335_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_support_elim___redArg(lean_object* v_support_336_){
_start:
{
lean_inc(v_support_336_);
return v_support_336_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_support_elim___redArg___boxed(lean_object* v_support_337_){
_start:
{
lean_object* v_res_338_; 
v_res_338_ = lp_TensorEngine_TensorEngine_Rules_Attr_support_elim___redArg(v_support_337_);
lean_dec(v_support_337_);
return v_res_338_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_support_elim(lean_object* v_motive_339_, uint8_t v_t_340_, lean_object* v_h_341_, lean_object* v_support_342_){
_start:
{
lean_inc(v_support_342_);
return v_support_342_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_support_elim___boxed(lean_object* v_motive_343_, lean_object* v_t_344_, lean_object* v_h_345_, lean_object* v_support_346_){
_start:
{
uint8_t v_t_boxed_347_; lean_object* v_res_348_; 
v_t_boxed_347_ = lean_unbox(v_t_344_);
v_res_348_ = lp_TensorEngine_TensorEngine_Rules_Attr_support_elim(v_motive_343_, v_t_boxed_347_, v_h_345_, v_support_346_);
lean_dec(v_support_346_);
return v_res_348_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_keys_elim___redArg(lean_object* v_keys_349_){
_start:
{
lean_inc(v_keys_349_);
return v_keys_349_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_keys_elim___redArg___boxed(lean_object* v_keys_350_){
_start:
{
lean_object* v_res_351_; 
v_res_351_ = lp_TensorEngine_TensorEngine_Rules_Attr_keys_elim___redArg(v_keys_350_);
lean_dec(v_keys_350_);
return v_res_351_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_keys_elim(lean_object* v_motive_352_, uint8_t v_t_353_, lean_object* v_h_354_, lean_object* v_keys_355_){
_start:
{
lean_inc(v_keys_355_);
return v_keys_355_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_keys_elim___boxed(lean_object* v_motive_356_, lean_object* v_t_357_, lean_object* v_h_358_, lean_object* v_keys_359_){
_start:
{
uint8_t v_t_boxed_360_; lean_object* v_res_361_; 
v_t_boxed_360_ = lean_unbox(v_t_357_);
v_res_361_ = lp_TensorEngine_TensorEngine_Rules_Attr_keys_elim(v_motive_356_, v_t_boxed_360_, v_h_358_, v_keys_359_);
lean_dec(v_keys_359_);
return v_res_361_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_size_elim___redArg(lean_object* v_size_362_){
_start:
{
lean_inc(v_size_362_);
return v_size_362_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_size_elim___redArg___boxed(lean_object* v_size_363_){
_start:
{
lean_object* v_res_364_; 
v_res_364_ = lp_TensorEngine_TensorEngine_Rules_Attr_size_elim___redArg(v_size_363_);
lean_dec(v_size_363_);
return v_res_364_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_size_elim(lean_object* v_motive_365_, uint8_t v_t_366_, lean_object* v_h_367_, lean_object* v_size_368_){
_start:
{
lean_inc(v_size_368_);
return v_size_368_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attr_size_elim___boxed(lean_object* v_motive_369_, lean_object* v_t_370_, lean_object* v_h_371_, lean_object* v_size_372_){
_start:
{
uint8_t v_t_boxed_373_; lean_object* v_res_374_; 
v_t_boxed_373_ = lean_unbox(v_t_370_);
v_res_374_ = lp_TensorEngine_TensorEngine_Rules_Attr_size_elim(v_motive_369_, v_t_boxed_373_, v_h_371_, v_size_372_);
lean_dec(v_size_372_);
return v_res_374_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_ctorIdx(uint8_t v_x_375_){
_start:
{
switch(v_x_375_)
{
case 0:
{
lean_object* v___x_376_; 
v___x_376_ = lean_unsigned_to_nat(0u);
return v___x_376_;
}
case 1:
{
lean_object* v___x_377_; 
v___x_377_ = lean_unsigned_to_nat(1u);
return v___x_377_;
}
case 2:
{
lean_object* v___x_378_; 
v___x_378_ = lean_unsigned_to_nat(2u);
return v___x_378_;
}
case 3:
{
lean_object* v___x_379_; 
v___x_379_ = lean_unsigned_to_nat(3u);
return v___x_379_;
}
case 4:
{
lean_object* v___x_380_; 
v___x_380_ = lean_unsigned_to_nat(4u);
return v___x_380_;
}
default: 
{
lean_object* v___x_381_; 
v___x_381_ = lean_unsigned_to_nat(5u);
return v___x_381_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_ctorIdx___boxed(lean_object* v_x_382_){
_start:
{
uint8_t v_x_boxed_383_; lean_object* v_res_384_; 
v_x_boxed_383_ = lean_unbox(v_x_382_);
v_res_384_ = lp_TensorEngine_TensorEngine_Rules_StrVar_ctorIdx(v_x_boxed_383_);
return v_res_384_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_ctorElim___redArg(lean_object* v_k_385_){
_start:
{
lean_inc(v_k_385_);
return v_k_385_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_ctorElim___redArg___boxed(lean_object* v_k_386_){
_start:
{
lean_object* v_res_387_; 
v_res_387_ = lp_TensorEngine_TensorEngine_Rules_StrVar_ctorElim___redArg(v_k_386_);
lean_dec(v_k_386_);
return v_res_387_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_ctorElim(lean_object* v_motive_388_, lean_object* v_ctorIdx_389_, uint8_t v_t_390_, lean_object* v_h_391_, lean_object* v_k_392_){
_start:
{
lean_inc(v_k_392_);
return v_k_392_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_ctorElim___boxed(lean_object* v_motive_393_, lean_object* v_ctorIdx_394_, lean_object* v_t_395_, lean_object* v_h_396_, lean_object* v_k_397_){
_start:
{
uint8_t v_t_boxed_398_; lean_object* v_res_399_; 
v_t_boxed_398_ = lean_unbox(v_t_395_);
v_res_399_ = lp_TensorEngine_TensorEngine_Rules_StrVar_ctorElim(v_motive_393_, v_ctorIdx_394_, v_t_boxed_398_, v_h_396_, v_k_397_);
lean_dec(v_k_397_);
lean_dec(v_ctorIdx_394_);
return v_res_399_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_structure_elim___redArg(lean_object* v_structure_400_){
_start:
{
lean_inc(v_structure_400_);
return v_structure_400_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_structure_elim___redArg___boxed(lean_object* v_structure_401_){
_start:
{
lean_object* v_res_402_; 
v_res_402_ = lp_TensorEngine_TensorEngine_Rules_StrVar_structure_elim___redArg(v_structure_401_);
lean_dec(v_structure_401_);
return v_res_402_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_structure_elim(lean_object* v_motive_403_, uint8_t v_t_404_, lean_object* v_h_405_, lean_object* v_structure_406_){
_start:
{
lean_inc(v_structure_406_);
return v_structure_406_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_structure_elim___boxed(lean_object* v_motive_407_, lean_object* v_t_408_, lean_object* v_h_409_, lean_object* v_structure_410_){
_start:
{
uint8_t v_t_boxed_411_; lean_object* v_res_412_; 
v_t_boxed_411_ = lean_unbox(v_t_408_);
v_res_412_ = lp_TensorEngine_TensorEngine_Rules_StrVar_structure_elim(v_motive_407_, v_t_boxed_411_, v_h_409_, v_structure_410_);
lean_dec(v_structure_410_);
return v_res_412_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_depthHow_elim___redArg(lean_object* v_depthHow_413_){
_start:
{
lean_inc(v_depthHow_413_);
return v_depthHow_413_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_depthHow_elim___redArg___boxed(lean_object* v_depthHow_414_){
_start:
{
lean_object* v_res_415_; 
v_res_415_ = lp_TensorEngine_TensorEngine_Rules_StrVar_depthHow_elim___redArg(v_depthHow_414_);
lean_dec(v_depthHow_414_);
return v_res_415_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_depthHow_elim(lean_object* v_motive_416_, uint8_t v_t_417_, lean_object* v_h_418_, lean_object* v_depthHow_419_){
_start:
{
lean_inc(v_depthHow_419_);
return v_depthHow_419_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_depthHow_elim___boxed(lean_object* v_motive_420_, lean_object* v_t_421_, lean_object* v_h_422_, lean_object* v_depthHow_423_){
_start:
{
uint8_t v_t_boxed_424_; lean_object* v_res_425_; 
v_t_boxed_424_ = lean_unbox(v_t_421_);
v_res_425_ = lp_TensorEngine_TensorEngine_Rules_StrVar_depthHow_elim(v_motive_420_, v_t_boxed_424_, v_h_422_, v_depthHow_423_);
lean_dec(v_depthHow_423_);
return v_res_425_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_gradientScale_elim___redArg(lean_object* v_gradientScale_426_){
_start:
{
lean_inc(v_gradientScale_426_);
return v_gradientScale_426_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_gradientScale_elim___redArg___boxed(lean_object* v_gradientScale_427_){
_start:
{
lean_object* v_res_428_; 
v_res_428_ = lp_TensorEngine_TensorEngine_Rules_StrVar_gradientScale_elim___redArg(v_gradientScale_427_);
lean_dec(v_gradientScale_427_);
return v_res_428_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_gradientScale_elim(lean_object* v_motive_429_, uint8_t v_t_430_, lean_object* v_h_431_, lean_object* v_gradientScale_432_){
_start:
{
lean_inc(v_gradientScale_432_);
return v_gradientScale_432_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_gradientScale_elim___boxed(lean_object* v_motive_433_, lean_object* v_t_434_, lean_object* v_h_435_, lean_object* v_gradientScale_436_){
_start:
{
uint8_t v_t_boxed_437_; lean_object* v_res_438_; 
v_t_boxed_437_ = lean_unbox(v_t_434_);
v_res_438_ = lp_TensorEngine_TensorEngine_Rules_StrVar_gradientScale_elim(v_motive_433_, v_t_boxed_437_, v_h_435_, v_gradientScale_436_);
lean_dec(v_gradientScale_436_);
return v_res_438_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_channel_elim___redArg(lean_object* v_channel_439_){
_start:
{
lean_inc(v_channel_439_);
return v_channel_439_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_channel_elim___redArg___boxed(lean_object* v_channel_440_){
_start:
{
lean_object* v_res_441_; 
v_res_441_ = lp_TensorEngine_TensorEngine_Rules_StrVar_channel_elim___redArg(v_channel_440_);
lean_dec(v_channel_440_);
return v_res_441_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_channel_elim(lean_object* v_motive_442_, uint8_t v_t_443_, lean_object* v_h_444_, lean_object* v_channel_445_){
_start:
{
lean_inc(v_channel_445_);
return v_channel_445_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_channel_elim___boxed(lean_object* v_motive_446_, lean_object* v_t_447_, lean_object* v_h_448_, lean_object* v_channel_449_){
_start:
{
uint8_t v_t_boxed_450_; lean_object* v_res_451_; 
v_t_boxed_450_ = lean_unbox(v_t_447_);
v_res_451_ = lp_TensorEngine_TensorEngine_Rules_StrVar_channel_elim(v_motive_446_, v_t_boxed_450_, v_h_448_, v_channel_449_);
lean_dec(v_channel_449_);
return v_res_451_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_fn_elim___redArg(lean_object* v_fn_452_){
_start:
{
lean_inc(v_fn_452_);
return v_fn_452_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_fn_elim___redArg___boxed(lean_object* v_fn_453_){
_start:
{
lean_object* v_res_454_; 
v_res_454_ = lp_TensorEngine_TensorEngine_Rules_StrVar_fn_elim___redArg(v_fn_453_);
lean_dec(v_fn_453_);
return v_res_454_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_fn_elim(lean_object* v_motive_455_, uint8_t v_t_456_, lean_object* v_h_457_, lean_object* v_fn_458_){
_start:
{
lean_inc(v_fn_458_);
return v_fn_458_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_fn_elim___boxed(lean_object* v_motive_459_, lean_object* v_t_460_, lean_object* v_h_461_, lean_object* v_fn_462_){
_start:
{
uint8_t v_t_boxed_463_; lean_object* v_res_464_; 
v_t_boxed_463_ = lean_unbox(v_t_460_);
v_res_464_ = lp_TensorEngine_TensorEngine_Rules_StrVar_fn_elim(v_motive_459_, v_t_boxed_463_, v_h_461_, v_fn_462_);
lean_dec(v_fn_462_);
return v_res_464_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_normKind_elim___redArg(lean_object* v_normKind_465_){
_start:
{
lean_inc(v_normKind_465_);
return v_normKind_465_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_normKind_elim___redArg___boxed(lean_object* v_normKind_466_){
_start:
{
lean_object* v_res_467_; 
v_res_467_ = lp_TensorEngine_TensorEngine_Rules_StrVar_normKind_elim___redArg(v_normKind_466_);
lean_dec(v_normKind_466_);
return v_res_467_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_normKind_elim(lean_object* v_motive_468_, uint8_t v_t_469_, lean_object* v_h_470_, lean_object* v_normKind_471_){
_start:
{
lean_inc(v_normKind_471_);
return v_normKind_471_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_StrVar_normKind_elim___boxed(lean_object* v_motive_472_, lean_object* v_t_473_, lean_object* v_h_474_, lean_object* v_normKind_475_){
_start:
{
uint8_t v_t_boxed_476_; lean_object* v_res_477_; 
v_t_boxed_476_ = lean_unbox(v_t_473_);
v_res_477_ = lp_TensorEngine_TensorEngine_Rules_StrVar_normKind_elim(v_motive_472_, v_t_boxed_476_, v_h_474_, v_normKind_475_);
lean_dec(v_normKind_475_);
return v_res_477_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_ctorIdx(uint8_t v_x_478_){
_start:
{
switch(v_x_478_)
{
case 0:
{
lean_object* v___x_479_; 
v___x_479_ = lean_unsigned_to_nat(0u);
return v___x_479_;
}
case 1:
{
lean_object* v___x_480_; 
v___x_480_ = lean_unsigned_to_nat(1u);
return v___x_480_;
}
case 2:
{
lean_object* v___x_481_; 
v___x_481_ = lean_unsigned_to_nat(2u);
return v___x_481_;
}
case 3:
{
lean_object* v___x_482_; 
v___x_482_ = lean_unsigned_to_nat(3u);
return v___x_482_;
}
case 4:
{
lean_object* v___x_483_; 
v___x_483_ = lean_unsigned_to_nat(4u);
return v___x_483_;
}
case 5:
{
lean_object* v___x_484_; 
v___x_484_ = lean_unsigned_to_nat(5u);
return v___x_484_;
}
case 6:
{
lean_object* v___x_485_; 
v___x_485_ = lean_unsigned_to_nat(6u);
return v___x_485_;
}
case 7:
{
lean_object* v___x_486_; 
v___x_486_ = lean_unsigned_to_nat(7u);
return v___x_486_;
}
default: 
{
lean_object* v___x_487_; 
v___x_487_ = lean_unsigned_to_nat(8u);
return v___x_487_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_ctorIdx___boxed(lean_object* v_x_488_){
_start:
{
uint8_t v_x_boxed_489_; lean_object* v_res_490_; 
v_x_boxed_489_ = lean_unbox(v_x_488_);
v_res_490_ = lp_TensorEngine_TensorEngine_Rules_Flag_ctorIdx(v_x_boxed_489_);
return v_res_490_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_ctorElim___redArg(lean_object* v_k_491_){
_start:
{
lean_inc(v_k_491_);
return v_k_491_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_ctorElim___redArg___boxed(lean_object* v_k_492_){
_start:
{
lean_object* v_res_493_; 
v_res_493_ = lp_TensorEngine_TensorEngine_Rules_Flag_ctorElim___redArg(v_k_492_);
lean_dec(v_k_492_);
return v_res_493_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_ctorElim(lean_object* v_motive_494_, lean_object* v_ctorIdx_495_, uint8_t v_t_496_, lean_object* v_h_497_, lean_object* v_k_498_){
_start:
{
lean_inc(v_k_498_);
return v_k_498_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_ctorElim___boxed(lean_object* v_motive_499_, lean_object* v_ctorIdx_500_, lean_object* v_t_501_, lean_object* v_h_502_, lean_object* v_k_503_){
_start:
{
uint8_t v_t_boxed_504_; lean_object* v_res_505_; 
v_t_boxed_504_ = lean_unbox(v_t_501_);
v_res_505_ = lp_TensorEngine_TensorEngine_Rules_Flag_ctorElim(v_motive_499_, v_ctorIdx_500_, v_t_boxed_504_, v_h_502_, v_k_503_);
lean_dec(v_k_503_);
lean_dec(v_ctorIdx_500_);
return v_res_505_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_hasParam_elim___redArg(lean_object* v_hasParam_506_){
_start:
{
lean_inc(v_hasParam_506_);
return v_hasParam_506_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_hasParam_elim___redArg___boxed(lean_object* v_hasParam_507_){
_start:
{
lean_object* v_res_508_; 
v_res_508_ = lp_TensorEngine_TensorEngine_Rules_Flag_hasParam_elim___redArg(v_hasParam_507_);
lean_dec(v_hasParam_507_);
return v_res_508_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_hasParam_elim(lean_object* v_motive_509_, uint8_t v_t_510_, lean_object* v_h_511_, lean_object* v_hasParam_512_){
_start:
{
lean_inc(v_hasParam_512_);
return v_hasParam_512_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_hasParam_elim___boxed(lean_object* v_motive_513_, lean_object* v_t_514_, lean_object* v_h_515_, lean_object* v_hasParam_516_){
_start:
{
uint8_t v_t_boxed_517_; lean_object* v_res_518_; 
v_t_boxed_517_ = lean_unbox(v_t_514_);
v_res_518_ = lp_TensorEngine_TensorEngine_Rules_Flag_hasParam_elim(v_motive_513_, v_t_boxed_517_, v_h_515_, v_hasParam_516_);
lean_dec(v_hasParam_516_);
return v_res_518_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_initCoherent_elim___redArg(lean_object* v_initCoherent_519_){
_start:
{
lean_inc(v_initCoherent_519_);
return v_initCoherent_519_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_initCoherent_elim___redArg___boxed(lean_object* v_initCoherent_520_){
_start:
{
lean_object* v_res_521_; 
v_res_521_ = lp_TensorEngine_TensorEngine_Rules_Flag_initCoherent_elim___redArg(v_initCoherent_520_);
lean_dec(v_initCoherent_520_);
return v_res_521_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_initCoherent_elim(lean_object* v_motive_522_, uint8_t v_t_523_, lean_object* v_h_524_, lean_object* v_initCoherent_525_){
_start:
{
lean_inc(v_initCoherent_525_);
return v_initCoherent_525_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_initCoherent_elim___boxed(lean_object* v_motive_526_, lean_object* v_t_527_, lean_object* v_h_528_, lean_object* v_initCoherent_529_){
_start:
{
uint8_t v_t_boxed_530_; lean_object* v_res_531_; 
v_t_boxed_530_ = lean_unbox(v_t_527_);
v_res_531_ = lp_TensorEngine_TensorEngine_Rules_Flag_initCoherent_elim(v_motive_526_, v_t_boxed_530_, v_h_528_, v_initCoherent_529_);
lean_dec(v_initCoherent_529_);
return v_res_531_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_depthTied_elim___redArg(lean_object* v_depthTied_532_){
_start:
{
lean_inc(v_depthTied_532_);
return v_depthTied_532_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_depthTied_elim___redArg___boxed(lean_object* v_depthTied_533_){
_start:
{
lean_object* v_res_534_; 
v_res_534_ = lp_TensorEngine_TensorEngine_Rules_Flag_depthTied_elim___redArg(v_depthTied_533_);
lean_dec(v_depthTied_533_);
return v_res_534_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_depthTied_elim(lean_object* v_motive_535_, uint8_t v_t_536_, lean_object* v_h_537_, lean_object* v_depthTied_538_){
_start:
{
lean_inc(v_depthTied_538_);
return v_depthTied_538_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_depthTied_elim___boxed(lean_object* v_motive_539_, lean_object* v_t_540_, lean_object* v_h_541_, lean_object* v_depthTied_542_){
_start:
{
uint8_t v_t_boxed_543_; lean_object* v_res_544_; 
v_t_boxed_543_ = lean_unbox(v_t_540_);
v_res_544_ = lp_TensorEngine_TensorEngine_Rules_Flag_depthTied_elim(v_motive_539_, v_t_boxed_543_, v_h_541_, v_depthTied_542_);
lean_dec(v_depthTied_542_);
return v_res_544_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_selects_elim___redArg(lean_object* v_selects_545_){
_start:
{
lean_inc(v_selects_545_);
return v_selects_545_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_selects_elim___redArg___boxed(lean_object* v_selects_546_){
_start:
{
lean_object* v_res_547_; 
v_res_547_ = lp_TensorEngine_TensorEngine_Rules_Flag_selects_elim___redArg(v_selects_546_);
lean_dec(v_selects_546_);
return v_res_547_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_selects_elim(lean_object* v_motive_548_, uint8_t v_t_549_, lean_object* v_h_550_, lean_object* v_selects_551_){
_start:
{
lean_inc(v_selects_551_);
return v_selects_551_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_selects_elim___boxed(lean_object* v_motive_552_, lean_object* v_t_553_, lean_object* v_h_554_, lean_object* v_selects_555_){
_start:
{
uint8_t v_t_boxed_556_; lean_object* v_res_557_; 
v_t_boxed_556_ = lean_unbox(v_t_553_);
v_res_557_ = lp_TensorEngine_TensorEngine_Rules_Flag_selects_elim(v_motive_552_, v_t_boxed_556_, v_h_554_, v_selects_555_);
lean_dec(v_selects_555_);
return v_res_557_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_transpose_elim___redArg(lean_object* v_transpose_558_){
_start:
{
lean_inc(v_transpose_558_);
return v_transpose_558_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_transpose_elim___redArg___boxed(lean_object* v_transpose_559_){
_start:
{
lean_object* v_res_560_; 
v_res_560_ = lp_TensorEngine_TensorEngine_Rules_Flag_transpose_elim___redArg(v_transpose_559_);
lean_dec(v_transpose_559_);
return v_res_560_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_transpose_elim(lean_object* v_motive_561_, uint8_t v_t_562_, lean_object* v_h_563_, lean_object* v_transpose_564_){
_start:
{
lean_inc(v_transpose_564_);
return v_transpose_564_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_transpose_elim___boxed(lean_object* v_motive_565_, lean_object* v_t_566_, lean_object* v_h_567_, lean_object* v_transpose_568_){
_start:
{
uint8_t v_t_boxed_569_; lean_object* v_res_570_; 
v_t_boxed_569_ = lean_unbox(v_t_566_);
v_res_570_ = lp_TensorEngine_TensorEngine_Rules_Flag_transpose_elim(v_motive_565_, v_t_boxed_569_, v_h_567_, v_transpose_568_);
lean_dec(v_transpose_568_);
return v_res_570_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_normalized_elim___redArg(lean_object* v_normalized_571_){
_start:
{
lean_inc(v_normalized_571_);
return v_normalized_571_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_normalized_elim___redArg___boxed(lean_object* v_normalized_572_){
_start:
{
lean_object* v_res_573_; 
v_res_573_ = lp_TensorEngine_TensorEngine_Rules_Flag_normalized_elim___redArg(v_normalized_572_);
lean_dec(v_normalized_572_);
return v_res_573_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_normalized_elim(lean_object* v_motive_574_, uint8_t v_t_575_, lean_object* v_h_576_, lean_object* v_normalized_577_){
_start:
{
lean_inc(v_normalized_577_);
return v_normalized_577_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_normalized_elim___boxed(lean_object* v_motive_578_, lean_object* v_t_579_, lean_object* v_h_580_, lean_object* v_normalized_581_){
_start:
{
uint8_t v_t_boxed_582_; lean_object* v_res_583_; 
v_t_boxed_582_ = lean_unbox(v_t_579_);
v_res_583_ = lp_TensorEngine_TensorEngine_Rules_Flag_normalized_elim(v_motive_578_, v_t_boxed_582_, v_h_580_, v_normalized_581_);
lean_dec(v_normalized_581_);
return v_res_583_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_batched_elim___redArg(lean_object* v_batched_584_){
_start:
{
lean_inc(v_batched_584_);
return v_batched_584_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_batched_elim___redArg___boxed(lean_object* v_batched_585_){
_start:
{
lean_object* v_res_586_; 
v_res_586_ = lp_TensorEngine_TensorEngine_Rules_Flag_batched_elim___redArg(v_batched_585_);
lean_dec(v_batched_585_);
return v_res_586_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_batched_elim(lean_object* v_motive_587_, uint8_t v_t_588_, lean_object* v_h_589_, lean_object* v_batched_590_){
_start:
{
lean_inc(v_batched_590_);
return v_batched_590_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_batched_elim___boxed(lean_object* v_motive_591_, lean_object* v_t_592_, lean_object* v_h_593_, lean_object* v_batched_594_){
_start:
{
uint8_t v_t_boxed_595_; lean_object* v_res_596_; 
v_t_boxed_595_ = lean_unbox(v_t_592_);
v_res_596_ = lp_TensorEngine_TensorEngine_Rules_Flag_batched_elim(v_motive_591_, v_t_boxed_595_, v_h_593_, v_batched_594_);
lean_dec(v_batched_594_);
return v_res_596_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_copyCommon_elim___redArg(lean_object* v_copyCommon_597_){
_start:
{
lean_inc(v_copyCommon_597_);
return v_copyCommon_597_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_copyCommon_elim___redArg___boxed(lean_object* v_copyCommon_598_){
_start:
{
lean_object* v_res_599_; 
v_res_599_ = lp_TensorEngine_TensorEngine_Rules_Flag_copyCommon_elim___redArg(v_copyCommon_598_);
lean_dec(v_copyCommon_598_);
return v_res_599_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_copyCommon_elim(lean_object* v_motive_600_, uint8_t v_t_601_, lean_object* v_h_602_, lean_object* v_copyCommon_603_){
_start:
{
lean_inc(v_copyCommon_603_);
return v_copyCommon_603_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_copyCommon_elim___boxed(lean_object* v_motive_604_, lean_object* v_t_605_, lean_object* v_h_606_, lean_object* v_copyCommon_607_){
_start:
{
uint8_t v_t_boxed_608_; lean_object* v_res_609_; 
v_t_boxed_608_ = lean_unbox(v_t_605_);
v_res_609_ = lp_TensorEngine_TensorEngine_Rules_Flag_copyCommon_elim(v_motive_604_, v_t_boxed_608_, v_h_606_, v_copyCommon_607_);
lean_dec(v_copyCommon_607_);
return v_res_609_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_insertsConstant_elim___redArg(lean_object* v_insertsConstant_610_){
_start:
{
lean_inc(v_insertsConstant_610_);
return v_insertsConstant_610_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_insertsConstant_elim___redArg___boxed(lean_object* v_insertsConstant_611_){
_start:
{
lean_object* v_res_612_; 
v_res_612_ = lp_TensorEngine_TensorEngine_Rules_Flag_insertsConstant_elim___redArg(v_insertsConstant_611_);
lean_dec(v_insertsConstant_611_);
return v_res_612_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_insertsConstant_elim(lean_object* v_motive_613_, uint8_t v_t_614_, lean_object* v_h_615_, lean_object* v_insertsConstant_616_){
_start:
{
lean_inc(v_insertsConstant_616_);
return v_insertsConstant_616_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Flag_insertsConstant_elim___boxed(lean_object* v_motive_617_, lean_object* v_t_618_, lean_object* v_h_619_, lean_object* v_insertsConstant_620_){
_start:
{
uint8_t v_t_boxed_621_; lean_object* v_res_622_; 
v_t_boxed_621_ = lean_unbox(v_t_618_);
v_res_622_ = lp_TensorEngine_TensorEngine_Rules_Flag_insertsConstant_elim(v_motive_617_, v_t_boxed_621_, v_h_619_, v_insertsConstant_620_);
lean_dec(v_insertsConstant_620_);
return v_res_622_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Str_ctorIdx(lean_object* v_x_623_){
_start:
{
if (lean_obj_tag(v_x_623_) == 0)
{
lean_object* v___x_624_; 
v___x_624_ = lean_unsigned_to_nat(0u);
return v___x_624_;
}
else
{
lean_object* v___x_625_; 
v___x_625_ = lean_unsigned_to_nat(1u);
return v___x_625_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Str_ctorIdx___boxed(lean_object* v_x_626_){
_start:
{
lean_object* v_res_627_; 
v_res_627_ = lp_TensorEngine_TensorEngine_Rules_Str_ctorIdx(v_x_626_);
lean_dec_ref(v_x_626_);
return v_res_627_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Str_ctorElim___redArg(lean_object* v_t_628_, lean_object* v_k_629_){
_start:
{
if (lean_obj_tag(v_t_628_) == 0)
{
uint8_t v_v_630_; lean_object* v___x_631_; lean_object* v___x_632_; 
v_v_630_ = lean_ctor_get_uint8(v_t_628_, 0);
lean_dec_ref_known(v_t_628_, 0);
v___x_631_ = lean_box(v_v_630_);
v___x_632_ = lean_apply_1(v_k_629_, v___x_631_);
return v___x_632_;
}
else
{
lean_object* v_s_633_; lean_object* v___x_634_; 
v_s_633_ = lean_ctor_get(v_t_628_, 0);
lean_inc_ref(v_s_633_);
lean_dec_ref_known(v_t_628_, 1);
v___x_634_ = lean_apply_1(v_k_629_, v_s_633_);
return v___x_634_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Str_ctorElim(lean_object* v_motive_635_, lean_object* v_ctorIdx_636_, lean_object* v_t_637_, lean_object* v_h_638_, lean_object* v_k_639_){
_start:
{
lean_object* v___x_640_; 
v___x_640_ = lp_TensorEngine_TensorEngine_Rules_Str_ctorElim___redArg(v_t_637_, v_k_639_);
return v___x_640_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Str_ctorElim___boxed(lean_object* v_motive_641_, lean_object* v_ctorIdx_642_, lean_object* v_t_643_, lean_object* v_h_644_, lean_object* v_k_645_){
_start:
{
lean_object* v_res_646_; 
v_res_646_ = lp_TensorEngine_TensorEngine_Rules_Str_ctorElim(v_motive_641_, v_ctorIdx_642_, v_t_643_, v_h_644_, v_k_645_);
lean_dec(v_ctorIdx_642_);
return v_res_646_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Str_var_elim___redArg(lean_object* v_t_647_, lean_object* v_var_648_){
_start:
{
lean_object* v___x_649_; 
v___x_649_ = lp_TensorEngine_TensorEngine_Rules_Str_ctorElim___redArg(v_t_647_, v_var_648_);
return v___x_649_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Str_var_elim(lean_object* v_motive_650_, lean_object* v_t_651_, lean_object* v_h_652_, lean_object* v_var_653_){
_start:
{
lean_object* v___x_654_; 
v___x_654_ = lp_TensorEngine_TensorEngine_Rules_Str_ctorElim___redArg(v_t_651_, v_var_653_);
return v___x_654_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Str_lit_elim___redArg(lean_object* v_t_655_, lean_object* v_lit_656_){
_start:
{
lean_object* v___x_657_; 
v___x_657_ = lp_TensorEngine_TensorEngine_Rules_Str_ctorElim___redArg(v_t_655_, v_lit_656_);
return v___x_657_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Str_lit_elim(lean_object* v_motive_658_, lean_object* v_t_659_, lean_object* v_h_660_, lean_object* v_lit_661_){
_start:
{
lean_object* v___x_662_; 
v___x_662_ = lp_TensorEngine_TensorEngine_Rules_Str_ctorElim___redArg(v_t_659_, v_lit_661_);
return v___x_662_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_ctorIdx(lean_object* v_x_663_){
_start:
{
switch(lean_obj_tag(v_x_663_))
{
case 0:
{
lean_object* v___x_664_; 
v___x_664_ = lean_unsigned_to_nat(0u);
return v___x_664_;
}
case 1:
{
lean_object* v___x_665_; 
v___x_665_ = lean_unsigned_to_nat(1u);
return v___x_665_;
}
case 2:
{
lean_object* v___x_666_; 
v___x_666_ = lean_unsigned_to_nat(2u);
return v___x_666_;
}
case 3:
{
lean_object* v___x_667_; 
v___x_667_ = lean_unsigned_to_nat(3u);
return v___x_667_;
}
case 4:
{
lean_object* v___x_668_; 
v___x_668_ = lean_unsigned_to_nat(4u);
return v___x_668_;
}
case 5:
{
lean_object* v___x_669_; 
v___x_669_ = lean_unsigned_to_nat(5u);
return v___x_669_;
}
case 6:
{
lean_object* v___x_670_; 
v___x_670_ = lean_unsigned_to_nat(6u);
return v___x_670_;
}
case 7:
{
lean_object* v___x_671_; 
v___x_671_ = lean_unsigned_to_nat(7u);
return v___x_671_;
}
case 8:
{
lean_object* v___x_672_; 
v___x_672_ = lean_unsigned_to_nat(8u);
return v___x_672_;
}
case 9:
{
lean_object* v___x_673_; 
v___x_673_ = lean_unsigned_to_nat(9u);
return v___x_673_;
}
case 10:
{
lean_object* v___x_674_; 
v___x_674_ = lean_unsigned_to_nat(10u);
return v___x_674_;
}
case 11:
{
lean_object* v___x_675_; 
v___x_675_ = lean_unsigned_to_nat(11u);
return v___x_675_;
}
case 12:
{
lean_object* v___x_676_; 
v___x_676_ = lean_unsigned_to_nat(12u);
return v___x_676_;
}
case 13:
{
lean_object* v___x_677_; 
v___x_677_ = lean_unsigned_to_nat(13u);
return v___x_677_;
}
case 14:
{
lean_object* v___x_678_; 
v___x_678_ = lean_unsigned_to_nat(14u);
return v___x_678_;
}
case 15:
{
lean_object* v___x_679_; 
v___x_679_ = lean_unsigned_to_nat(15u);
return v___x_679_;
}
case 16:
{
lean_object* v___x_680_; 
v___x_680_ = lean_unsigned_to_nat(16u);
return v___x_680_;
}
case 17:
{
lean_object* v___x_681_; 
v___x_681_ = lean_unsigned_to_nat(17u);
return v___x_681_;
}
case 18:
{
lean_object* v___x_682_; 
v___x_682_ = lean_unsigned_to_nat(18u);
return v___x_682_;
}
case 19:
{
lean_object* v___x_683_; 
v___x_683_ = lean_unsigned_to_nat(19u);
return v___x_683_;
}
case 20:
{
lean_object* v___x_684_; 
v___x_684_ = lean_unsigned_to_nat(20u);
return v___x_684_;
}
case 21:
{
lean_object* v___x_685_; 
v___x_685_ = lean_unsigned_to_nat(21u);
return v___x_685_;
}
case 22:
{
lean_object* v___x_686_; 
v___x_686_ = lean_unsigned_to_nat(22u);
return v___x_686_;
}
case 23:
{
lean_object* v___x_687_; 
v___x_687_ = lean_unsigned_to_nat(23u);
return v___x_687_;
}
case 24:
{
lean_object* v___x_688_; 
v___x_688_ = lean_unsigned_to_nat(24u);
return v___x_688_;
}
case 25:
{
lean_object* v___x_689_; 
v___x_689_ = lean_unsigned_to_nat(25u);
return v___x_689_;
}
case 26:
{
lean_object* v___x_690_; 
v___x_690_ = lean_unsigned_to_nat(26u);
return v___x_690_;
}
default: 
{
lean_object* v___x_691_; 
v___x_691_ = lean_unsigned_to_nat(27u);
return v___x_691_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_ctorIdx___boxed(lean_object* v_x_692_){
_start:
{
lean_object* v_res_693_; 
v_res_693_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorIdx(v_x_692_);
lean_dec(v_x_692_);
return v_res_693_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(lean_object* v_t_694_, lean_object* v_k_695_){
_start:
{
switch(lean_obj_tag(v_t_694_))
{
case 0:
{
lean_object* v_i_696_; lean_object* v___x_697_; 
v_i_696_ = lean_ctor_get(v_t_694_, 0);
lean_inc(v_i_696_);
lean_dec_ref_known(v_t_694_, 1);
v___x_697_ = lean_apply_1(v_k_695_, v_i_696_);
return v___x_697_;
}
case 1:
{
lean_object* v_i_698_; lean_object* v___x_699_; 
v_i_698_ = lean_ctor_get(v_t_694_, 0);
lean_inc(v_i_698_);
lean_dec_ref_known(v_t_694_, 1);
v___x_699_ = lean_apply_1(v_k_695_, v_i_698_);
return v___x_699_;
}
case 2:
{
uint8_t v_v_700_; lean_object* v___x_701_; lean_object* v___x_702_; 
v_v_700_ = lean_ctor_get_uint8(v_t_694_, 0);
lean_dec_ref_known(v_t_694_, 0);
v___x_701_ = lean_box(v_v_700_);
v___x_702_ = lean_apply_1(v_k_695_, v___x_701_);
return v___x_702_;
}
case 3:
{
uint8_t v_a_703_; lean_object* v___x_704_; lean_object* v___x_705_; 
v_a_703_ = lean_ctor_get_uint8(v_t_694_, 0);
lean_dec_ref_known(v_t_694_, 0);
v___x_704_ = lean_box(v_a_703_);
v___x_705_ = lean_apply_1(v_k_695_, v___x_704_);
return v___x_705_;
}
case 6:
{
lean_object* v_a_706_; lean_object* v_b_707_; lean_object* v___x_708_; 
v_a_706_ = lean_ctor_get(v_t_694_, 0);
lean_inc(v_a_706_);
v_b_707_ = lean_ctor_get(v_t_694_, 1);
lean_inc(v_b_707_);
lean_dec_ref_known(v_t_694_, 2);
v___x_708_ = lean_apply_2(v_k_695_, v_a_706_, v_b_707_);
return v___x_708_;
}
case 7:
{
lean_object* v_a_709_; lean_object* v_b_710_; lean_object* v___x_711_; 
v_a_709_ = lean_ctor_get(v_t_694_, 0);
lean_inc(v_a_709_);
v_b_710_ = lean_ctor_get(v_t_694_, 1);
lean_inc(v_b_710_);
lean_dec_ref_known(v_t_694_, 2);
v___x_711_ = lean_apply_2(v_k_695_, v_a_709_, v_b_710_);
return v___x_711_;
}
case 8:
{
lean_object* v_c_712_; lean_object* v_name_713_; lean_object* v_e_714_; lean_object* v___x_715_; 
v_c_712_ = lean_ctor_get(v_t_694_, 0);
lean_inc_ref(v_c_712_);
v_name_713_ = lean_ctor_get(v_t_694_, 1);
lean_inc_ref(v_name_713_);
v_e_714_ = lean_ctor_get(v_t_694_, 2);
lean_inc(v_e_714_);
lean_dec_ref_known(v_t_694_, 3);
v___x_715_ = lean_apply_3(v_k_695_, v_c_712_, v_name_713_, v_e_714_);
return v___x_715_;
}
case 9:
{
lean_object* v_a_716_; lean_object* v_b_717_; lean_object* v___x_718_; 
v_a_716_ = lean_ctor_get(v_t_694_, 0);
lean_inc(v_a_716_);
v_b_717_ = lean_ctor_get(v_t_694_, 1);
lean_inc(v_b_717_);
lean_dec_ref_known(v_t_694_, 2);
v___x_718_ = lean_apply_2(v_k_695_, v_a_716_, v_b_717_);
return v___x_718_;
}
case 10:
{
lean_object* v_e_719_; lean_object* v___x_720_; 
v_e_719_ = lean_ctor_get(v_t_694_, 0);
lean_inc(v_e_719_);
lean_dec_ref_known(v_t_694_, 1);
v___x_720_ = lean_apply_1(v_k_695_, v_e_719_);
return v___x_720_;
}
case 11:
{
lean_object* v_a_721_; lean_object* v_b_722_; lean_object* v___x_723_; 
v_a_721_ = lean_ctor_get(v_t_694_, 0);
lean_inc(v_a_721_);
v_b_722_ = lean_ctor_get(v_t_694_, 1);
lean_inc(v_b_722_);
lean_dec_ref_known(v_t_694_, 2);
v___x_723_ = lean_apply_2(v_k_695_, v_a_721_, v_b_722_);
return v___x_723_;
}
case 12:
{
lean_object* v_a_724_; lean_object* v_b_725_; lean_object* v___x_726_; 
v_a_724_ = lean_ctor_get(v_t_694_, 0);
lean_inc(v_a_724_);
v_b_725_ = lean_ctor_get(v_t_694_, 1);
lean_inc(v_b_725_);
lean_dec_ref_known(v_t_694_, 2);
v___x_726_ = lean_apply_2(v_k_695_, v_a_724_, v_b_725_);
return v___x_726_;
}
case 13:
{
lean_object* v_c_727_; lean_object* v_args_728_; uint8_t v_present_729_; lean_object* v___x_730_; lean_object* v___x_731_; 
v_c_727_ = lean_ctor_get(v_t_694_, 0);
lean_inc_ref(v_c_727_);
v_args_728_ = lean_ctor_get(v_t_694_, 1);
lean_inc(v_args_728_);
v_present_729_ = lean_ctor_get_uint8(v_t_694_, sizeof(void*)*2);
lean_dec_ref_known(v_t_694_, 2);
v___x_730_ = lean_box(v_present_729_);
v___x_731_ = lean_apply_3(v_k_695_, v_c_727_, v_args_728_, v___x_730_);
return v___x_731_;
}
case 14:
{
lean_object* v_e_732_; lean_object* v_i_733_; lean_object* v_count_734_; lean_object* v___x_735_; 
v_e_732_ = lean_ctor_get(v_t_694_, 0);
lean_inc(v_e_732_);
v_i_733_ = lean_ctor_get(v_t_694_, 1);
lean_inc(v_i_733_);
v_count_734_ = lean_ctor_get(v_t_694_, 2);
lean_inc(v_count_734_);
lean_dec_ref_known(v_t_694_, 3);
v___x_735_ = lean_apply_3(v_k_695_, v_e_732_, v_i_733_, v_count_734_);
return v___x_735_;
}
case 15:
{
lean_object* v_c_736_; lean_object* v_a_737_; lean_object* v_b_738_; lean_object* v___x_739_; 
v_c_736_ = lean_ctor_get(v_t_694_, 0);
lean_inc_ref(v_c_736_);
v_a_737_ = lean_ctor_get(v_t_694_, 1);
lean_inc(v_a_737_);
v_b_738_ = lean_ctor_get(v_t_694_, 2);
lean_inc(v_b_738_);
lean_dec_ref_known(v_t_694_, 3);
v___x_739_ = lean_apply_3(v_k_695_, v_c_736_, v_a_737_, v_b_738_);
return v___x_739_;
}
case 16:
{
lean_object* v_s_740_; lean_object* v_cases_741_; lean_object* v___x_742_; 
v_s_740_ = lean_ctor_get(v_t_694_, 0);
lean_inc_ref(v_s_740_);
v_cases_741_ = lean_ctor_get(v_t_694_, 1);
lean_inc(v_cases_741_);
lean_dec_ref_known(v_t_694_, 2);
v___x_742_ = lean_apply_2(v_k_695_, v_s_740_, v_cases_741_);
return v___x_742_;
}
case 17:
{
lean_object* v_e_743_; lean_object* v_what_744_; lean_object* v___x_745_; 
v_e_743_ = lean_ctor_get(v_t_694_, 0);
lean_inc(v_e_743_);
v_what_744_ = lean_ctor_get(v_t_694_, 1);
lean_inc_ref(v_what_744_);
lean_dec_ref_known(v_t_694_, 2);
v___x_745_ = lean_apply_2(v_k_695_, v_e_743_, v_what_744_);
return v___x_745_;
}
case 18:
{
lean_object* v_name_746_; lean_object* v_value_747_; lean_object* v_body_748_; lean_object* v___x_749_; 
v_name_746_ = lean_ctor_get(v_t_694_, 0);
lean_inc_ref(v_name_746_);
v_value_747_ = lean_ctor_get(v_t_694_, 1);
lean_inc(v_value_747_);
v_body_748_ = lean_ctor_get(v_t_694_, 2);
lean_inc(v_body_748_);
lean_dec_ref_known(v_t_694_, 3);
v___x_749_ = lean_apply_3(v_k_695_, v_name_746_, v_value_747_, v_body_748_);
return v___x_749_;
}
case 19:
{
lean_object* v_name_750_; lean_object* v___x_751_; 
v_name_750_ = lean_ctor_get(v_t_694_, 0);
lean_inc_ref(v_name_750_);
lean_dec_ref_known(v_t_694_, 1);
v___x_751_ = lean_apply_1(v_k_695_, v_name_750_);
return v___x_751_;
}
case 20:
{
lean_object* v_e_752_; lean_object* v___x_753_; 
v_e_752_ = lean_ctor_get(v_t_694_, 0);
lean_inc(v_e_752_);
lean_dec_ref_known(v_t_694_, 1);
v___x_753_ = lean_apply_1(v_k_695_, v_e_752_);
return v___x_753_;
}
case 21:
{
lean_object* v_what_754_; lean_object* v___x_755_; 
v_what_754_ = lean_ctor_get(v_t_694_, 0);
lean_inc_ref(v_what_754_);
lean_dec_ref_known(v_t_694_, 1);
v___x_755_ = lean_apply_1(v_k_695_, v_what_754_);
return v___x_755_;
}
case 22:
{
lean_object* v_operand_756_; lean_object* v_gain_757_; uint8_t v_saturates_758_; lean_object* v___x_759_; lean_object* v___x_760_; 
v_operand_756_ = lean_ctor_get(v_t_694_, 0);
lean_inc(v_operand_756_);
v_gain_757_ = lean_ctor_get(v_t_694_, 1);
lean_inc(v_gain_757_);
v_saturates_758_ = lean_ctor_get_uint8(v_t_694_, sizeof(void*)*2);
lean_dec_ref_known(v_t_694_, 2);
v___x_759_ = lean_box(v_saturates_758_);
v___x_760_ = lean_apply_3(v_k_695_, v_operand_756_, v_gain_757_, v___x_759_);
return v___x_760_;
}
case 23:
{
lean_object* v_channel_761_; lean_object* v_e_762_; lean_object* v___x_763_; 
v_channel_761_ = lean_ctor_get(v_t_694_, 0);
lean_inc_ref(v_channel_761_);
v_e_762_ = lean_ctor_get(v_t_694_, 1);
lean_inc(v_e_762_);
lean_dec_ref_known(v_t_694_, 2);
v___x_763_ = lean_apply_2(v_k_695_, v_channel_761_, v_e_762_);
return v___x_763_;
}
case 24:
{
lean_object* v_effect_764_; lean_object* v_next_765_; lean_object* v___x_766_; 
v_effect_764_ = lean_ctor_get(v_t_694_, 0);
lean_inc(v_effect_764_);
v_next_765_ = lean_ctor_get(v_t_694_, 1);
lean_inc(v_next_765_);
lean_dec_ref_known(v_t_694_, 2);
v___x_766_ = lean_apply_2(v_k_695_, v_effect_764_, v_next_765_);
return v___x_766_;
}
case 25:
{
lean_object* v_fanIn_767_; lean_object* v_fanOut_768_; lean_object* v_how_769_; lean_object* v_positions_770_; lean_object* v_rank_771_; lean_object* v___x_772_; 
v_fanIn_767_ = lean_ctor_get(v_t_694_, 0);
lean_inc(v_fanIn_767_);
v_fanOut_768_ = lean_ctor_get(v_t_694_, 1);
lean_inc(v_fanOut_768_);
v_how_769_ = lean_ctor_get(v_t_694_, 2);
lean_inc_ref(v_how_769_);
v_positions_770_ = lean_ctor_get(v_t_694_, 3);
lean_inc(v_positions_770_);
v_rank_771_ = lean_ctor_get(v_t_694_, 4);
lean_inc(v_rank_771_);
lean_dec_ref_known(v_t_694_, 5);
v___x_772_ = lean_apply_5(v_k_695_, v_fanIn_767_, v_fanOut_768_, v_how_769_, v_positions_770_, v_rank_771_);
return v___x_772_;
}
case 26:
{
lean_object* v_size_773_; lean_object* v_how_774_; lean_object* v___x_775_; 
v_size_773_ = lean_ctor_get(v_t_694_, 0);
lean_inc(v_size_773_);
v_how_774_ = lean_ctor_get(v_t_694_, 1);
lean_inc_ref(v_how_774_);
lean_dec_ref_known(v_t_694_, 2);
v___x_775_ = lean_apply_2(v_k_695_, v_size_773_, v_how_774_);
return v___x_775_;
}
case 27:
{
lean_object* v_fanIn_776_; lean_object* v_fanOut_777_; lean_object* v_share_778_; lean_object* v___x_779_; 
v_fanIn_776_ = lean_ctor_get(v_t_694_, 0);
lean_inc(v_fanIn_776_);
v_fanOut_777_ = lean_ctor_get(v_t_694_, 1);
lean_inc(v_fanOut_777_);
v_share_778_ = lean_ctor_get(v_t_694_, 2);
lean_inc(v_share_778_);
lean_dec_ref_known(v_t_694_, 3);
v___x_779_ = lean_apply_3(v_k_695_, v_fanIn_776_, v_fanOut_777_, v_share_778_);
return v___x_779_;
}
default: 
{
lean_dec(v_t_694_);
return v_k_695_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim(lean_object* v_motive__1_780_, lean_object* v_ctorIdx_781_, lean_object* v_t_782_, lean_object* v_h_783_, lean_object* v_k_784_){
_start:
{
lean_object* v___x_785_; 
v___x_785_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_782_, v_k_784_);
return v___x_785_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___boxed(lean_object* v_motive__1_786_, lean_object* v_ctorIdx_787_, lean_object* v_t_788_, lean_object* v_h_789_, lean_object* v_k_790_){
_start:
{
lean_object* v_res_791_; 
v_res_791_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim(v_motive__1_786_, v_ctorIdx_787_, v_t_788_, v_h_789_, v_k_790_);
lean_dec(v_ctorIdx_787_);
return v_res_791_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_input_elim___redArg(lean_object* v_t_792_, lean_object* v_input_793_){
_start:
{
lean_object* v___x_794_; 
v___x_794_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_792_, v_input_793_);
return v___x_794_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_input_elim(lean_object* v_motive__1_795_, lean_object* v_t_796_, lean_object* v_h_797_, lean_object* v_input_798_){
_start:
{
lean_object* v___x_799_; 
v___x_799_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_796_, v_input_798_);
return v___x_799_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_change_elim___redArg(lean_object* v_t_800_, lean_object* v_change_801_){
_start:
{
lean_object* v___x_802_; 
v___x_802_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_800_, v_change_801_);
return v___x_802_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_change_elim(lean_object* v_motive__1_803_, lean_object* v_t_804_, lean_object* v_h_805_, lean_object* v_change_806_){
_start:
{
lean_object* v___x_807_; 
v___x_807_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_804_, v_change_806_);
return v___x_807_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_var_elim___redArg(lean_object* v_t_808_, lean_object* v_var_809_){
_start:
{
lean_object* v___x_810_; 
v___x_810_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_808_, v_var_809_);
return v___x_810_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_var_elim(lean_object* v_motive__1_811_, lean_object* v_t_812_, lean_object* v_h_813_, lean_object* v_var_814_){
_start:
{
lean_object* v___x_815_; 
v___x_815_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_812_, v_var_814_);
return v___x_815_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_attr_elim___redArg(lean_object* v_t_816_, lean_object* v_attr_817_){
_start:
{
lean_object* v___x_818_; 
v___x_818_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_816_, v_attr_817_);
return v___x_818_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_attr_elim(lean_object* v_motive__1_819_, lean_object* v_t_820_, lean_object* v_h_821_, lean_object* v_attr_822_){
_start:
{
lean_object* v___x_823_; 
v___x_823_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_820_, v_attr_822_);
return v___x_823_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_unit_elim___redArg(lean_object* v_t_824_, lean_object* v_unit_825_){
_start:
{
lean_object* v___x_826_; 
v___x_826_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_824_, v_unit_825_);
return v___x_826_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_unit_elim(lean_object* v_motive__1_827_, lean_object* v_t_828_, lean_object* v_h_829_, lean_object* v_unit_830_){
_start:
{
lean_object* v___x_831_; 
v___x_831_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_828_, v_unit_830_);
return v___x_831_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_none_elim___redArg(lean_object* v_t_832_, lean_object* v_none_833_){
_start:
{
lean_object* v___x_834_; 
v___x_834_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_832_, v_none_833_);
return v___x_834_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_none_elim(lean_object* v_motive__1_835_, lean_object* v_t_836_, lean_object* v_h_837_, lean_object* v_none_838_){
_start:
{
lean_object* v___x_839_; 
v___x_839_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_836_, v_none_838_);
return v___x_839_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_sum_elim___redArg(lean_object* v_t_840_, lean_object* v_sum_841_){
_start:
{
lean_object* v___x_842_; 
v___x_842_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_840_, v_sum_841_);
return v___x_842_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_sum_elim(lean_object* v_motive__1_843_, lean_object* v_t_844_, lean_object* v_h_845_, lean_object* v_sum_846_){
_start:
{
lean_object* v___x_847_; 
v___x_847_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_844_, v_sum_846_);
return v___x_847_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_sub_elim___redArg(lean_object* v_t_848_, lean_object* v_sub_849_){
_start:
{
lean_object* v___x_850_; 
v___x_850_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_848_, v_sub_849_);
return v___x_850_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_sub_elim(lean_object* v_motive__1_851_, lean_object* v_t_852_, lean_object* v_h_853_, lean_object* v_sub_854_){
_start:
{
lean_object* v___x_855_; 
v___x_855_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_852_, v_sub_854_);
return v___x_855_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_scale_elim___redArg(lean_object* v_t_856_, lean_object* v_scale_857_){
_start:
{
lean_object* v___x_858_; 
v___x_858_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_856_, v_scale_857_);
return v___x_858_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_scale_elim(lean_object* v_motive__1_859_, lean_object* v_t_860_, lean_object* v_h_861_, lean_object* v_scale_862_){
_start:
{
lean_object* v___x_863_; 
v___x_863_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_860_, v_scale_862_);
return v___x_863_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_cat_elim___redArg(lean_object* v_t_864_, lean_object* v_cat_865_){
_start:
{
lean_object* v___x_866_; 
v___x_866_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_864_, v_cat_865_);
return v___x_866_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_cat_elim(lean_object* v_motive__1_867_, lean_object* v_t_868_, lean_object* v_h_869_, lean_object* v_cat_870_){
_start:
{
lean_object* v___x_871_; 
v___x_871_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_868_, v_cat_870_);
return v___x_871_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_maxOf_elim___redArg(lean_object* v_t_872_, lean_object* v_maxOf_873_){
_start:
{
lean_object* v___x_874_; 
v___x_874_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_872_, v_maxOf_873_);
return v___x_874_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_maxOf_elim(lean_object* v_motive__1_875_, lean_object* v_t_876_, lean_object* v_h_877_, lean_object* v_maxOf_878_){
_start:
{
lean_object* v___x_879_; 
v___x_879_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_876_, v_maxOf_878_);
return v___x_879_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_saturate_elim___redArg(lean_object* v_t_880_, lean_object* v_saturate_881_){
_start:
{
lean_object* v___x_882_; 
v___x_882_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_880_, v_saturate_881_);
return v___x_882_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_saturate_elim(lean_object* v_motive__1_883_, lean_object* v_t_884_, lean_object* v_h_885_, lean_object* v_saturate_886_){
_start:
{
lean_object* v___x_887_; 
v___x_887_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_884_, v_saturate_886_);
return v___x_887_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_orElse_elim___redArg(lean_object* v_t_888_, lean_object* v_orElse_889_){
_start:
{
lean_object* v___x_890_; 
v___x_890_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_888_, v_orElse_889_);
return v___x_890_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_orElse_elim(lean_object* v_motive__1_891_, lean_object* v_t_892_, lean_object* v_h_893_, lean_object* v_orElse_894_){
_start:
{
lean_object* v___x_895_; 
v___x_895_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_892_, v_orElse_894_);
return v___x_895_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_claim_elim___redArg(lean_object* v_t_896_, lean_object* v_claim_897_){
_start:
{
lean_object* v___x_898_; 
v___x_898_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_896_, v_claim_897_);
return v___x_898_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_claim_elim(lean_object* v_motive__1_899_, lean_object* v_t_900_, lean_object* v_h_901_, lean_object* v_claim_902_){
_start:
{
lean_object* v___x_903_; 
v___x_903_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_900_, v_claim_902_);
return v___x_903_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_term_elim___redArg(lean_object* v_t_904_, lean_object* v_term_905_){
_start:
{
lean_object* v___x_906_; 
v___x_906_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_904_, v_term_905_);
return v___x_906_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_term_elim(lean_object* v_motive__1_907_, lean_object* v_t_908_, lean_object* v_h_909_, lean_object* v_term_910_){
_start:
{
lean_object* v___x_911_; 
v___x_911_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_908_, v_term_910_);
return v___x_911_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_ite_elim___redArg(lean_object* v_t_912_, lean_object* v_ite_913_){
_start:
{
lean_object* v___x_914_; 
v___x_914_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_912_, v_ite_913_);
return v___x_914_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_ite_elim(lean_object* v_motive__1_915_, lean_object* v_t_916_, lean_object* v_h_917_, lean_object* v_ite_918_){
_start:
{
lean_object* v___x_919_; 
v___x_919_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_916_, v_ite_918_);
return v___x_919_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_case_elim___redArg(lean_object* v_t_920_, lean_object* v_case_921_){
_start:
{
lean_object* v___x_922_; 
v___x_922_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_920_, v_case_921_);
return v___x_922_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_case_elim(lean_object* v_motive__1_923_, lean_object* v_t_924_, lean_object* v_h_925_, lean_object* v_case_926_){
_start:
{
lean_object* v___x_927_; 
v___x_927_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_924_, v_case_926_);
return v___x_927_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_need_elim___redArg(lean_object* v_t_928_, lean_object* v_need_929_){
_start:
{
lean_object* v___x_930_; 
v___x_930_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_928_, v_need_929_);
return v___x_930_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_need_elim(lean_object* v_motive__1_931_, lean_object* v_t_932_, lean_object* v_h_933_, lean_object* v_need_934_){
_start:
{
lean_object* v___x_935_; 
v___x_935_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_932_, v_need_934_);
return v___x_935_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_letE_elim___redArg(lean_object* v_t_936_, lean_object* v_letE_937_){
_start:
{
lean_object* v___x_938_; 
v___x_938_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_936_, v_letE_937_);
return v___x_938_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_letE_elim(lean_object* v_motive__1_939_, lean_object* v_t_940_, lean_object* v_h_941_, lean_object* v_letE_942_){
_start:
{
lean_object* v___x_943_; 
v___x_943_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_940_, v_letE_942_);
return v___x_943_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_ref_elim___redArg(lean_object* v_t_944_, lean_object* v_ref_945_){
_start:
{
lean_object* v___x_946_; 
v___x_946_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_944_, v_ref_945_);
return v___x_946_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_ref_elim(lean_object* v_motive__1_947_, lean_object* v_t_948_, lean_object* v_h_949_, lean_object* v_ref_950_){
_start:
{
lean_object* v___x_951_; 
v___x_951_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_948_, v_ref_950_);
return v___x_951_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_require_elim___redArg(lean_object* v_t_952_, lean_object* v_require_953_){
_start:
{
lean_object* v___x_954_; 
v___x_954_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_952_, v_require_953_);
return v___x_954_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_require_elim(lean_object* v_motive__1_955_, lean_object* v_t_956_, lean_object* v_h_957_, lean_object* v_require_958_){
_start:
{
lean_object* v___x_959_; 
v___x_959_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_956_, v_require_958_);
return v___x_959_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_fail_elim___redArg(lean_object* v_t_960_, lean_object* v_fail_961_){
_start:
{
lean_object* v___x_962_; 
v___x_962_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_960_, v_fail_961_);
return v___x_962_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_fail_elim(lean_object* v_motive__1_963_, lean_object* v_t_964_, lean_object* v_h_965_, lean_object* v_fail_966_){
_start:
{
lean_object* v___x_967_; 
v___x_967_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_964_, v_fail_966_);
return v___x_967_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_regime_elim___redArg(lean_object* v_t_968_, lean_object* v_regime_969_){
_start:
{
lean_object* v___x_970_; 
v___x_970_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_968_, v_regime_969_);
return v___x_970_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_regime_elim(lean_object* v_motive__1_971_, lean_object* v_t_972_, lean_object* v_h_973_, lean_object* v_regime_974_){
_start:
{
lean_object* v___x_975_; 
v___x_975_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_972_, v_regime_974_);
return v___x_975_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_emit_elim___redArg(lean_object* v_t_976_, lean_object* v_emit_977_){
_start:
{
lean_object* v___x_978_; 
v___x_978_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_976_, v_emit_977_);
return v___x_978_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_emit_elim(lean_object* v_motive__1_979_, lean_object* v_t_980_, lean_object* v_h_981_, lean_object* v_emit_982_){
_start:
{
lean_object* v___x_983_; 
v___x_983_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_980_, v_emit_982_);
return v___x_983_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_seq_elim___redArg(lean_object* v_t_984_, lean_object* v_seq_985_){
_start:
{
lean_object* v___x_986_; 
v___x_986_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_984_, v_seq_985_);
return v___x_986_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_seq_elim(lean_object* v_motive__1_987_, lean_object* v_t_988_, lean_object* v_h_989_, lean_object* v_seq_990_){
_start:
{
lean_object* v___x_991_; 
v___x_991_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_988_, v_seq_990_);
return v___x_991_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_updateGains_elim___redArg(lean_object* v_t_992_, lean_object* v_updateGains_993_){
_start:
{
lean_object* v___x_994_; 
v___x_994_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_992_, v_updateGains_993_);
return v___x_994_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_updateGains_elim(lean_object* v_motive__1_995_, lean_object* v_t_996_, lean_object* v_h_997_, lean_object* v_updateGains_998_){
_start:
{
lean_object* v___x_999_; 
v___x_999_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_996_, v_updateGains_998_);
return v___x_999_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_sumGains_elim___redArg(lean_object* v_t_1000_, lean_object* v_sumGains_1001_){
_start:
{
lean_object* v___x_1002_; 
v___x_1002_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_1000_, v_sumGains_1001_);
return v___x_1002_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_sumGains_elim(lean_object* v_motive__1_1003_, lean_object* v_t_1004_, lean_object* v_h_1005_, lean_object* v_sumGains_1006_){
_start:
{
lean_object* v___x_1007_; 
v___x_1007_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_1004_, v_sumGains_1006_);
return v___x_1007_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_propagationGain_elim___redArg(lean_object* v_t_1008_, lean_object* v_propagationGain_1009_){
_start:
{
lean_object* v___x_1010_; 
v___x_1010_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_1008_, v_propagationGain_1009_);
return v___x_1010_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Expr_propagationGain_elim(lean_object* v_motive__1_1011_, lean_object* v_t_1012_, lean_object* v_h_1013_, lean_object* v_propagationGain_1014_){
_start:
{
lean_object* v___x_1015_; 
v___x_1015_ = lp_TensorEngine_TensorEngine_Rules_Expr_ctorElim___redArg(v_t_1012_, v_propagationGain_1014_);
return v___x_1015_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Args_ctorIdx(lean_object* v_x_1016_){
_start:
{
if (lean_obj_tag(v_x_1016_) == 0)
{
lean_object* v___x_1017_; 
v___x_1017_ = lean_unsigned_to_nat(0u);
return v___x_1017_;
}
else
{
lean_object* v___x_1018_; 
v___x_1018_ = lean_unsigned_to_nat(1u);
return v___x_1018_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Args_ctorIdx___boxed(lean_object* v_x_1019_){
_start:
{
lean_object* v_res_1020_; 
v_res_1020_ = lp_TensorEngine_TensorEngine_Rules_Args_ctorIdx(v_x_1019_);
lean_dec(v_x_1019_);
return v_res_1020_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Args_ctorElim___redArg(lean_object* v_t_1021_, lean_object* v_k_1022_){
_start:
{
if (lean_obj_tag(v_t_1021_) == 0)
{
return v_k_1022_;
}
else
{
lean_object* v_name_1023_; lean_object* v_e_1024_; lean_object* v_rest_1025_; lean_object* v___x_1026_; 
v_name_1023_ = lean_ctor_get(v_t_1021_, 0);
lean_inc_ref(v_name_1023_);
v_e_1024_ = lean_ctor_get(v_t_1021_, 1);
lean_inc(v_e_1024_);
v_rest_1025_ = lean_ctor_get(v_t_1021_, 2);
lean_inc(v_rest_1025_);
lean_dec_ref_known(v_t_1021_, 3);
v___x_1026_ = lean_apply_3(v_k_1022_, v_name_1023_, v_e_1024_, v_rest_1025_);
return v___x_1026_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Args_ctorElim(lean_object* v_motive__2_1027_, lean_object* v_ctorIdx_1028_, lean_object* v_t_1029_, lean_object* v_h_1030_, lean_object* v_k_1031_){
_start:
{
lean_object* v___x_1032_; 
v___x_1032_ = lp_TensorEngine_TensorEngine_Rules_Args_ctorElim___redArg(v_t_1029_, v_k_1031_);
return v___x_1032_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Args_ctorElim___boxed(lean_object* v_motive__2_1033_, lean_object* v_ctorIdx_1034_, lean_object* v_t_1035_, lean_object* v_h_1036_, lean_object* v_k_1037_){
_start:
{
lean_object* v_res_1038_; 
v_res_1038_ = lp_TensorEngine_TensorEngine_Rules_Args_ctorElim(v_motive__2_1033_, v_ctorIdx_1034_, v_t_1035_, v_h_1036_, v_k_1037_);
lean_dec(v_ctorIdx_1034_);
return v_res_1038_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Args_nil_elim___redArg(lean_object* v_t_1039_, lean_object* v_nil_1040_){
_start:
{
lean_object* v___x_1041_; 
v___x_1041_ = lp_TensorEngine_TensorEngine_Rules_Args_ctorElim___redArg(v_t_1039_, v_nil_1040_);
return v___x_1041_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Args_nil_elim(lean_object* v_motive__2_1042_, lean_object* v_t_1043_, lean_object* v_h_1044_, lean_object* v_nil_1045_){
_start:
{
lean_object* v___x_1046_; 
v___x_1046_ = lp_TensorEngine_TensorEngine_Rules_Args_ctorElim___redArg(v_t_1043_, v_nil_1045_);
return v___x_1046_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Args_cons_elim___redArg(lean_object* v_t_1047_, lean_object* v_cons_1048_){
_start:
{
lean_object* v___x_1049_; 
v___x_1049_ = lp_TensorEngine_TensorEngine_Rules_Args_ctorElim___redArg(v_t_1047_, v_cons_1048_);
return v___x_1049_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Args_cons_elim(lean_object* v_motive__2_1050_, lean_object* v_t_1051_, lean_object* v_h_1052_, lean_object* v_cons_1053_){
_start:
{
lean_object* v___x_1054_; 
v___x_1054_ = lp_TensorEngine_TensorEngine_Rules_Args_ctorElim___redArg(v_t_1051_, v_cons_1053_);
return v___x_1054_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cases_ctorIdx(lean_object* v_x_1055_){
_start:
{
if (lean_obj_tag(v_x_1055_) == 0)
{
lean_object* v___x_1056_; 
v___x_1056_ = lean_unsigned_to_nat(0u);
return v___x_1056_;
}
else
{
lean_object* v___x_1057_; 
v___x_1057_ = lean_unsigned_to_nat(1u);
return v___x_1057_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cases_ctorIdx___boxed(lean_object* v_x_1058_){
_start:
{
lean_object* v_res_1059_; 
v_res_1059_ = lp_TensorEngine_TensorEngine_Rules_Cases_ctorIdx(v_x_1058_);
lean_dec(v_x_1058_);
return v_res_1059_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cases_ctorElim___redArg(lean_object* v_t_1060_, lean_object* v_k_1061_){
_start:
{
if (lean_obj_tag(v_t_1060_) == 0)
{
return v_k_1061_;
}
else
{
lean_object* v_values_1062_; lean_object* v_e_1063_; lean_object* v_rest_1064_; lean_object* v___x_1065_; 
v_values_1062_ = lean_ctor_get(v_t_1060_, 0);
lean_inc(v_values_1062_);
v_e_1063_ = lean_ctor_get(v_t_1060_, 1);
lean_inc(v_e_1063_);
v_rest_1064_ = lean_ctor_get(v_t_1060_, 2);
lean_inc(v_rest_1064_);
lean_dec_ref_known(v_t_1060_, 3);
v___x_1065_ = lean_apply_3(v_k_1061_, v_values_1062_, v_e_1063_, v_rest_1064_);
return v___x_1065_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cases_ctorElim(lean_object* v_motive__3_1066_, lean_object* v_ctorIdx_1067_, lean_object* v_t_1068_, lean_object* v_h_1069_, lean_object* v_k_1070_){
_start:
{
lean_object* v___x_1071_; 
v___x_1071_ = lp_TensorEngine_TensorEngine_Rules_Cases_ctorElim___redArg(v_t_1068_, v_k_1070_);
return v___x_1071_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cases_ctorElim___boxed(lean_object* v_motive__3_1072_, lean_object* v_ctorIdx_1073_, lean_object* v_t_1074_, lean_object* v_h_1075_, lean_object* v_k_1076_){
_start:
{
lean_object* v_res_1077_; 
v_res_1077_ = lp_TensorEngine_TensorEngine_Rules_Cases_ctorElim(v_motive__3_1072_, v_ctorIdx_1073_, v_t_1074_, v_h_1075_, v_k_1076_);
lean_dec(v_ctorIdx_1073_);
return v_res_1077_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cases_nil_elim___redArg(lean_object* v_t_1078_, lean_object* v_nil_1079_){
_start:
{
lean_object* v___x_1080_; 
v___x_1080_ = lp_TensorEngine_TensorEngine_Rules_Cases_ctorElim___redArg(v_t_1078_, v_nil_1079_);
return v___x_1080_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cases_nil_elim(lean_object* v_motive__3_1081_, lean_object* v_t_1082_, lean_object* v_h_1083_, lean_object* v_nil_1084_){
_start:
{
lean_object* v___x_1085_; 
v___x_1085_ = lp_TensorEngine_TensorEngine_Rules_Cases_ctorElim___redArg(v_t_1082_, v_nil_1084_);
return v___x_1085_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cases_cons_elim___redArg(lean_object* v_t_1086_, lean_object* v_cons_1087_){
_start:
{
lean_object* v___x_1088_; 
v___x_1088_ = lp_TensorEngine_TensorEngine_Rules_Cases_ctorElim___redArg(v_t_1086_, v_cons_1087_);
return v___x_1088_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cases_cons_elim(lean_object* v_motive__3_1089_, lean_object* v_t_1090_, lean_object* v_h_1091_, lean_object* v_cons_1092_){
_start:
{
lean_object* v___x_1093_; 
v___x_1093_ = lp_TensorEngine_TensorEngine_Rules_Cases_ctorElim___redArg(v_t_1090_, v_cons_1092_);
return v___x_1093_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_ctorIdx(lean_object* v_x_1094_){
_start:
{
switch(lean_obj_tag(v_x_1094_))
{
case 0:
{
lean_object* v___x_1095_; 
v___x_1095_ = lean_unsigned_to_nat(0u);
return v___x_1095_;
}
case 1:
{
lean_object* v___x_1096_; 
v___x_1096_ = lean_unsigned_to_nat(1u);
return v___x_1096_;
}
case 2:
{
lean_object* v___x_1097_; 
v___x_1097_ = lean_unsigned_to_nat(2u);
return v___x_1097_;
}
case 3:
{
lean_object* v___x_1098_; 
v___x_1098_ = lean_unsigned_to_nat(3u);
return v___x_1098_;
}
case 4:
{
lean_object* v___x_1099_; 
v___x_1099_ = lean_unsigned_to_nat(4u);
return v___x_1099_;
}
case 5:
{
lean_object* v___x_1100_; 
v___x_1100_ = lean_unsigned_to_nat(5u);
return v___x_1100_;
}
default: 
{
lean_object* v___x_1101_; 
v___x_1101_ = lean_unsigned_to_nat(6u);
return v___x_1101_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_ctorIdx___boxed(lean_object* v_x_1102_){
_start:
{
lean_object* v_res_1103_; 
v_res_1103_ = lp_TensorEngine_TensorEngine_Rules_Cond_ctorIdx(v_x_1102_);
lean_dec_ref(v_x_1102_);
return v_res_1103_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_ctorElim___redArg(lean_object* v_t_1104_, lean_object* v_k_1105_){
_start:
{
switch(lean_obj_tag(v_t_1104_))
{
case 0:
{
lean_object* v_e_1106_; lean_object* v___x_1107_; 
v_e_1106_ = lean_ctor_get(v_t_1104_, 0);
lean_inc(v_e_1106_);
lean_dec_ref_known(v_t_1104_, 1);
v___x_1107_ = lean_apply_1(v_k_1105_, v_e_1106_);
return v___x_1107_;
}
case 1:
{
uint8_t v_f_1108_; lean_object* v___x_1109_; lean_object* v___x_1110_; 
v_f_1108_ = lean_ctor_get_uint8(v_t_1104_, 0);
lean_dec_ref_known(v_t_1104_, 0);
v___x_1109_ = lean_box(v_f_1108_);
v___x_1110_ = lean_apply_1(v_k_1105_, v___x_1109_);
return v___x_1110_;
}
case 2:
{
lean_object* v_s_1111_; lean_object* v_values_1112_; lean_object* v___x_1113_; 
v_s_1111_ = lean_ctor_get(v_t_1104_, 0);
lean_inc_ref(v_s_1111_);
v_values_1112_ = lean_ctor_get(v_t_1104_, 1);
lean_inc(v_values_1112_);
lean_dec_ref_known(v_t_1104_, 2);
v___x_1113_ = lean_apply_2(v_k_1105_, v_s_1111_, v_values_1112_);
return v___x_1113_;
}
case 3:
{
lean_object* v_a_1114_; lean_object* v_b_1115_; lean_object* v___x_1116_; 
v_a_1114_ = lean_ctor_get(v_t_1104_, 0);
lean_inc(v_a_1114_);
v_b_1115_ = lean_ctor_get(v_t_1104_, 1);
lean_inc(v_b_1115_);
lean_dec_ref_known(v_t_1104_, 2);
v___x_1116_ = lean_apply_2(v_k_1105_, v_a_1114_, v_b_1115_);
return v___x_1116_;
}
case 4:
{
lean_object* v_c_1117_; lean_object* v___x_1118_; 
v_c_1117_ = lean_ctor_get(v_t_1104_, 0);
lean_inc_ref(v_c_1117_);
lean_dec_ref_known(v_t_1104_, 1);
v___x_1118_ = lean_apply_1(v_k_1105_, v_c_1117_);
return v___x_1118_;
}
default: 
{
lean_object* v_a_1119_; lean_object* v_b_1120_; lean_object* v___x_1121_; 
v_a_1119_ = lean_ctor_get(v_t_1104_, 0);
lean_inc_ref(v_a_1119_);
v_b_1120_ = lean_ctor_get(v_t_1104_, 1);
lean_inc_ref(v_b_1120_);
lean_dec_ref(v_t_1104_);
v___x_1121_ = lean_apply_2(v_k_1105_, v_a_1119_, v_b_1120_);
return v___x_1121_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_ctorElim(lean_object* v_motive__4_1122_, lean_object* v_ctorIdx_1123_, lean_object* v_t_1124_, lean_object* v_h_1125_, lean_object* v_k_1126_){
_start:
{
lean_object* v___x_1127_; 
v___x_1127_ = lp_TensorEngine_TensorEngine_Rules_Cond_ctorElim___redArg(v_t_1124_, v_k_1126_);
return v___x_1127_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_ctorElim___boxed(lean_object* v_motive__4_1128_, lean_object* v_ctorIdx_1129_, lean_object* v_t_1130_, lean_object* v_h_1131_, lean_object* v_k_1132_){
_start:
{
lean_object* v_res_1133_; 
v_res_1133_ = lp_TensorEngine_TensorEngine_Rules_Cond_ctorElim(v_motive__4_1128_, v_ctorIdx_1129_, v_t_1130_, v_h_1131_, v_k_1132_);
lean_dec(v_ctorIdx_1129_);
return v_res_1133_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_absent_elim___redArg(lean_object* v_t_1134_, lean_object* v_absent_1135_){
_start:
{
lean_object* v___x_1136_; 
v___x_1136_ = lp_TensorEngine_TensorEngine_Rules_Cond_ctorElim___redArg(v_t_1134_, v_absent_1135_);
return v___x_1136_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_absent_elim(lean_object* v_motive__4_1137_, lean_object* v_t_1138_, lean_object* v_h_1139_, lean_object* v_absent_1140_){
_start:
{
lean_object* v___x_1141_; 
v___x_1141_ = lp_TensorEngine_TensorEngine_Rules_Cond_ctorElim___redArg(v_t_1138_, v_absent_1140_);
return v___x_1141_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_flag_elim___redArg(lean_object* v_t_1142_, lean_object* v_flag_1143_){
_start:
{
lean_object* v___x_1144_; 
v___x_1144_ = lp_TensorEngine_TensorEngine_Rules_Cond_ctorElim___redArg(v_t_1142_, v_flag_1143_);
return v___x_1144_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_flag_elim(lean_object* v_motive__4_1145_, lean_object* v_t_1146_, lean_object* v_h_1147_, lean_object* v_flag_1148_){
_start:
{
lean_object* v___x_1149_; 
v___x_1149_ = lp_TensorEngine_TensorEngine_Rules_Cond_ctorElim___redArg(v_t_1146_, v_flag_1148_);
return v___x_1149_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_strIn_elim___redArg(lean_object* v_t_1150_, lean_object* v_strIn_1151_){
_start:
{
lean_object* v___x_1152_; 
v___x_1152_ = lp_TensorEngine_TensorEngine_Rules_Cond_ctorElim___redArg(v_t_1150_, v_strIn_1151_);
return v___x_1152_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_strIn_elim(lean_object* v_motive__4_1153_, lean_object* v_t_1154_, lean_object* v_h_1155_, lean_object* v_strIn_1156_){
_start:
{
lean_object* v___x_1157_; 
v___x_1157_ = lp_TensorEngine_TensorEngine_Rules_Cond_ctorElim___redArg(v_t_1154_, v_strIn_1156_);
return v___x_1157_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_le_elim___redArg(lean_object* v_t_1158_, lean_object* v_le_1159_){
_start:
{
lean_object* v___x_1160_; 
v___x_1160_ = lp_TensorEngine_TensorEngine_Rules_Cond_ctorElim___redArg(v_t_1158_, v_le_1159_);
return v___x_1160_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_le_elim(lean_object* v_motive__4_1161_, lean_object* v_t_1162_, lean_object* v_h_1163_, lean_object* v_le_1164_){
_start:
{
lean_object* v___x_1165_; 
v___x_1165_ = lp_TensorEngine_TensorEngine_Rules_Cond_ctorElim___redArg(v_t_1162_, v_le_1164_);
return v___x_1165_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_not_elim___redArg(lean_object* v_t_1166_, lean_object* v_not_1167_){
_start:
{
lean_object* v___x_1168_; 
v___x_1168_ = lp_TensorEngine_TensorEngine_Rules_Cond_ctorElim___redArg(v_t_1166_, v_not_1167_);
return v___x_1168_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_not_elim(lean_object* v_motive__4_1169_, lean_object* v_t_1170_, lean_object* v_h_1171_, lean_object* v_not_1172_){
_start:
{
lean_object* v___x_1173_; 
v___x_1173_ = lp_TensorEngine_TensorEngine_Rules_Cond_ctorElim___redArg(v_t_1170_, v_not_1172_);
return v___x_1173_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_and_elim___redArg(lean_object* v_t_1174_, lean_object* v_and_1175_){
_start:
{
lean_object* v___x_1176_; 
v___x_1176_ = lp_TensorEngine_TensorEngine_Rules_Cond_ctorElim___redArg(v_t_1174_, v_and_1175_);
return v___x_1176_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_and_elim(lean_object* v_motive__4_1177_, lean_object* v_t_1178_, lean_object* v_h_1179_, lean_object* v_and_1180_){
_start:
{
lean_object* v___x_1181_; 
v___x_1181_ = lp_TensorEngine_TensorEngine_Rules_Cond_ctorElim___redArg(v_t_1178_, v_and_1180_);
return v___x_1181_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_or_elim___redArg(lean_object* v_t_1182_, lean_object* v_or_1183_){
_start:
{
lean_object* v___x_1184_; 
v___x_1184_ = lp_TensorEngine_TensorEngine_Rules_Cond_ctorElim___redArg(v_t_1182_, v_or_1183_);
return v___x_1184_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Cond_or_elim(lean_object* v_motive__4_1185_, lean_object* v_t_1186_, lean_object* v_h_1187_, lean_object* v_or_1188_){
_start:
{
lean_object* v___x_1189_; 
v___x_1189_ = lp_TensorEngine_TensorEngine_Rules_Cond_ctorElim___redArg(v_t_1186_, v_or_1188_);
return v___x_1189_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_oneTerm(lean_object* v_terms_1191_, lean_object* v_a_1192_){
_start:
{
if (lean_obj_tag(v_terms_1191_) == 1)
{
lean_object* v_tail_1199_; 
v_tail_1199_ = lean_ctor_get(v_terms_1191_, 1);
if (lean_obj_tag(v_tail_1199_) == 0)
{
lean_object* v_head_1200_; lean_object* v___x_1202_; uint8_t v_isShared_1203_; uint8_t v_isSharedCheck_1208_; 
v_head_1200_ = lean_ctor_get(v_terms_1191_, 0);
v_isSharedCheck_1208_ = !lean_is_exclusive(v_terms_1191_);
if (v_isSharedCheck_1208_ == 0)
{
lean_object* v_unused_1209_; 
v_unused_1209_ = lean_ctor_get(v_terms_1191_, 1);
lean_dec(v_unused_1209_);
v___x_1202_ = v_terms_1191_;
v_isShared_1203_ = v_isSharedCheck_1208_;
goto v_resetjp_1201_;
}
else
{
lean_inc(v_head_1200_);
lean_dec(v_terms_1191_);
v___x_1202_ = lean_box(0);
v_isShared_1203_ = v_isSharedCheck_1208_;
goto v_resetjp_1201_;
}
v_resetjp_1201_:
{
lean_object* v___x_1205_; 
if (v_isShared_1203_ == 0)
{
lean_ctor_set_tag(v___x_1202_, 0);
lean_ctor_set(v___x_1202_, 1, v_a_1192_);
v___x_1205_ = v___x_1202_;
goto v_reusejp_1204_;
}
else
{
lean_object* v_reuseFailAlloc_1207_; 
v_reuseFailAlloc_1207_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1207_, 0, v_head_1200_);
lean_ctor_set(v_reuseFailAlloc_1207_, 1, v_a_1192_);
v___x_1205_ = v_reuseFailAlloc_1207_;
goto v_reusejp_1204_;
}
v_reusejp_1204_:
{
lean_object* v___x_1206_; 
v___x_1206_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1206_, 0, v___x_1205_);
return v___x_1206_;
}
}
}
else
{
lean_dec_ref(v_a_1192_);
goto v___jp_1193_;
}
}
else
{
lean_dec_ref(v_a_1192_);
goto v___jp_1193_;
}
v___jp_1193_:
{
lean_object* v___x_1194_; lean_object* v___x_1195_; lean_object* v___x_1196_; lean_object* v___x_1197_; lean_object* v___x_1198_; 
v___x_1194_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_oneTerm___closed__0));
v___x_1195_ = l_List_lengthTR___redArg(v_terms_1191_);
lean_dec(v_terms_1191_);
v___x_1196_ = l_Nat_reprFast(v___x_1195_);
v___x_1197_ = lean_string_append(v___x_1194_, v___x_1196_);
lean_dec_ref(v___x_1196_);
v___x_1198_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_1198_, 0, v___x_1197_);
return v___x_1198_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_optTerm(lean_object* v_terms_1210_, lean_object* v_a_1211_){
_start:
{
if (lean_obj_tag(v_terms_1210_) == 0)
{
lean_object* v___x_1212_; lean_object* v___x_1213_; lean_object* v___x_1214_; 
v___x_1212_ = lean_box(0);
v___x_1213_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1213_, 0, v___x_1212_);
lean_ctor_set(v___x_1213_, 1, v_a_1211_);
v___x_1214_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1214_, 0, v___x_1213_);
return v___x_1214_;
}
else
{
lean_object* v___x_1215_; 
v___x_1215_ = lp_TensorEngine_TensorEngine_Rules_oneTerm(v_terms_1210_, v_a_1211_);
if (lean_obj_tag(v___x_1215_) == 0)
{
lean_object* v_a_1216_; lean_object* v___x_1218_; uint8_t v_isShared_1219_; uint8_t v_isSharedCheck_1223_; 
v_a_1216_ = lean_ctor_get(v___x_1215_, 0);
v_isSharedCheck_1223_ = !lean_is_exclusive(v___x_1215_);
if (v_isSharedCheck_1223_ == 0)
{
v___x_1218_ = v___x_1215_;
v_isShared_1219_ = v_isSharedCheck_1223_;
goto v_resetjp_1217_;
}
else
{
lean_inc(v_a_1216_);
lean_dec(v___x_1215_);
v___x_1218_ = lean_box(0);
v_isShared_1219_ = v_isSharedCheck_1223_;
goto v_resetjp_1217_;
}
v_resetjp_1217_:
{
lean_object* v___x_1221_; 
if (v_isShared_1219_ == 0)
{
v___x_1221_ = v___x_1218_;
goto v_reusejp_1220_;
}
else
{
lean_object* v_reuseFailAlloc_1222_; 
v_reuseFailAlloc_1222_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1222_, 0, v_a_1216_);
v___x_1221_ = v_reuseFailAlloc_1222_;
goto v_reusejp_1220_;
}
v_reusejp_1220_:
{
return v___x_1221_;
}
}
}
else
{
lean_object* v_a_1224_; lean_object* v___x_1226_; uint8_t v_isShared_1227_; uint8_t v_isSharedCheck_1241_; 
v_a_1224_ = lean_ctor_get(v___x_1215_, 0);
v_isSharedCheck_1241_ = !lean_is_exclusive(v___x_1215_);
if (v_isSharedCheck_1241_ == 0)
{
v___x_1226_ = v___x_1215_;
v_isShared_1227_ = v_isSharedCheck_1241_;
goto v_resetjp_1225_;
}
else
{
lean_inc(v_a_1224_);
lean_dec(v___x_1215_);
v___x_1226_ = lean_box(0);
v_isShared_1227_ = v_isSharedCheck_1241_;
goto v_resetjp_1225_;
}
v_resetjp_1225_:
{
lean_object* v_fst_1228_; lean_object* v_snd_1229_; lean_object* v___x_1231_; uint8_t v_isShared_1232_; uint8_t v_isSharedCheck_1240_; 
v_fst_1228_ = lean_ctor_get(v_a_1224_, 0);
v_snd_1229_ = lean_ctor_get(v_a_1224_, 1);
v_isSharedCheck_1240_ = !lean_is_exclusive(v_a_1224_);
if (v_isSharedCheck_1240_ == 0)
{
v___x_1231_ = v_a_1224_;
v_isShared_1232_ = v_isSharedCheck_1240_;
goto v_resetjp_1230_;
}
else
{
lean_inc(v_snd_1229_);
lean_inc(v_fst_1228_);
lean_dec(v_a_1224_);
v___x_1231_ = lean_box(0);
v_isShared_1232_ = v_isSharedCheck_1240_;
goto v_resetjp_1230_;
}
v_resetjp_1230_:
{
lean_object* v___x_1233_; lean_object* v___x_1235_; 
v___x_1233_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1233_, 0, v_fst_1228_);
if (v_isShared_1232_ == 0)
{
lean_ctor_set(v___x_1231_, 0, v___x_1233_);
v___x_1235_ = v___x_1231_;
goto v_reusejp_1234_;
}
else
{
lean_object* v_reuseFailAlloc_1239_; 
v_reuseFailAlloc_1239_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1239_, 0, v___x_1233_);
lean_ctor_set(v_reuseFailAlloc_1239_, 1, v_snd_1229_);
v___x_1235_ = v_reuseFailAlloc_1239_;
goto v_reusejp_1234_;
}
v_reusejp_1234_:
{
lean_object* v___x_1237_; 
if (v_isShared_1227_ == 0)
{
lean_ctor_set(v___x_1226_, 0, v___x_1235_);
v___x_1237_ = v___x_1226_;
goto v_reusejp_1236_;
}
else
{
lean_object* v_reuseFailAlloc_1238_; 
v_reuseFailAlloc_1238_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1238_, 0, v___x_1235_);
v___x_1237_ = v_reuseFailAlloc_1238_;
goto v_reusejp_1236_;
}
v_reusejp_1236_:
{
return v___x_1237_;
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Env_var(lean_object* v_env_1250_, uint8_t v_x_1251_, lean_object* v_a_1252_){
_start:
{
lean_object* v___y_1254_; lean_object* v___y_1258_; lean_object* v___y_1262_; lean_object* v___y_1266_; lean_object* v___y_1270_; lean_object* v___y_1274_; 
switch(v_x_1251_)
{
case 0:
{
lean_object* v_p_1277_; lean_object* v___x_1278_; lean_object* v___x_1279_; 
v_p_1277_ = lean_ctor_get(v_env_1250_, 4);
lean_inc(v_p_1277_);
lean_dec_ref(v_env_1250_);
v___x_1278_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Env_var___closed__0));
v___x_1279_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_p_1277_, v___x_1278_, v_a_1252_);
if (lean_obj_tag(v___x_1279_) == 0)
{
lean_object* v_a_1280_; lean_object* v___x_1282_; uint8_t v_isShared_1283_; uint8_t v_isSharedCheck_1287_; 
v_a_1280_ = lean_ctor_get(v___x_1279_, 0);
v_isSharedCheck_1287_ = !lean_is_exclusive(v___x_1279_);
if (v_isSharedCheck_1287_ == 0)
{
v___x_1282_ = v___x_1279_;
v_isShared_1283_ = v_isSharedCheck_1287_;
goto v_resetjp_1281_;
}
else
{
lean_inc(v_a_1280_);
lean_dec(v___x_1279_);
v___x_1282_ = lean_box(0);
v_isShared_1283_ = v_isSharedCheck_1287_;
goto v_resetjp_1281_;
}
v_resetjp_1281_:
{
lean_object* v___x_1285_; 
if (v_isShared_1283_ == 0)
{
v___x_1285_ = v___x_1282_;
goto v_reusejp_1284_;
}
else
{
lean_object* v_reuseFailAlloc_1286_; 
v_reuseFailAlloc_1286_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1286_, 0, v_a_1280_);
v___x_1285_ = v_reuseFailAlloc_1286_;
goto v_reusejp_1284_;
}
v_reusejp_1284_:
{
return v___x_1285_;
}
}
}
else
{
lean_object* v_a_1288_; lean_object* v___x_1290_; uint8_t v_isShared_1291_; uint8_t v_isSharedCheck_1311_; 
v_a_1288_ = lean_ctor_get(v___x_1279_, 0);
v_isSharedCheck_1311_ = !lean_is_exclusive(v___x_1279_);
if (v_isSharedCheck_1311_ == 0)
{
v___x_1290_ = v___x_1279_;
v_isShared_1291_ = v_isSharedCheck_1311_;
goto v_resetjp_1289_;
}
else
{
lean_inc(v_a_1288_);
lean_dec(v___x_1279_);
v___x_1290_ = lean_box(0);
v_isShared_1291_ = v_isSharedCheck_1311_;
goto v_resetjp_1289_;
}
v_resetjp_1289_:
{
lean_object* v_fst_1292_; lean_object* v_snd_1293_; lean_object* v___x_1295_; uint8_t v_isShared_1296_; uint8_t v_isSharedCheck_1310_; 
v_fst_1292_ = lean_ctor_get(v_a_1288_, 0);
v_snd_1293_ = lean_ctor_get(v_a_1288_, 1);
v_isSharedCheck_1310_ = !lean_is_exclusive(v_a_1288_);
if (v_isSharedCheck_1310_ == 0)
{
v___x_1295_ = v_a_1288_;
v_isShared_1296_ = v_isSharedCheck_1310_;
goto v_resetjp_1294_;
}
else
{
lean_inc(v_snd_1293_);
lean_inc(v_fst_1292_);
lean_dec(v_a_1288_);
v___x_1295_ = lean_box(0);
v_isShared_1296_ = v_isSharedCheck_1310_;
goto v_resetjp_1294_;
}
v_resetjp_1294_:
{
lean_object* v___y_1298_; lean_object* v_sigma_1305_; 
v_sigma_1305_ = lean_ctor_get(v_fst_1292_, 0);
lean_inc(v_sigma_1305_);
lean_dec(v_fst_1292_);
if (lean_obj_tag(v_sigma_1305_) == 0)
{
lean_object* v___x_1306_; 
v___x_1306_ = lean_box(0);
v___y_1298_ = v___x_1306_;
goto v___jp_1297_;
}
else
{
lean_object* v_val_1307_; lean_object* v___x_1308_; lean_object* v___x_1309_; 
v_val_1307_ = lean_ctor_get(v_sigma_1305_, 0);
lean_inc(v_val_1307_);
lean_dec_ref_known(v_sigma_1305_, 1);
v___x_1308_ = lean_box(0);
v___x_1309_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1309_, 0, v_val_1307_);
lean_ctor_set(v___x_1309_, 1, v___x_1308_);
v___y_1298_ = v___x_1309_;
goto v___jp_1297_;
}
v___jp_1297_:
{
lean_object* v___x_1300_; 
if (v_isShared_1296_ == 0)
{
lean_ctor_set(v___x_1295_, 0, v___y_1298_);
v___x_1300_ = v___x_1295_;
goto v_reusejp_1299_;
}
else
{
lean_object* v_reuseFailAlloc_1304_; 
v_reuseFailAlloc_1304_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1304_, 0, v___y_1298_);
lean_ctor_set(v_reuseFailAlloc_1304_, 1, v_snd_1293_);
v___x_1300_ = v_reuseFailAlloc_1304_;
goto v_reusejp_1299_;
}
v_reusejp_1299_:
{
lean_object* v___x_1302_; 
if (v_isShared_1291_ == 0)
{
lean_ctor_set(v___x_1290_, 0, v___x_1300_);
v___x_1302_ = v___x_1290_;
goto v_reusejp_1301_;
}
else
{
lean_object* v_reuseFailAlloc_1303_; 
v_reuseFailAlloc_1303_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1303_, 0, v___x_1300_);
v___x_1302_ = v_reuseFailAlloc_1303_;
goto v_reusejp_1301_;
}
v_reusejp_1301_:
{
return v___x_1302_;
}
}
}
}
}
}
}
case 1:
{
lean_object* v_p_1312_; lean_object* v___x_1313_; lean_object* v___x_1314_; 
v_p_1312_ = lean_ctor_get(v_env_1250_, 4);
lean_inc(v_p_1312_);
lean_dec_ref(v_env_1250_);
v___x_1313_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Env_var___closed__0));
v___x_1314_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_p_1312_, v___x_1313_, v_a_1252_);
if (lean_obj_tag(v___x_1314_) == 0)
{
lean_object* v_a_1315_; lean_object* v___x_1317_; uint8_t v_isShared_1318_; uint8_t v_isSharedCheck_1322_; 
v_a_1315_ = lean_ctor_get(v___x_1314_, 0);
v_isSharedCheck_1322_ = !lean_is_exclusive(v___x_1314_);
if (v_isSharedCheck_1322_ == 0)
{
v___x_1317_ = v___x_1314_;
v_isShared_1318_ = v_isSharedCheck_1322_;
goto v_resetjp_1316_;
}
else
{
lean_inc(v_a_1315_);
lean_dec(v___x_1314_);
v___x_1317_ = lean_box(0);
v_isShared_1318_ = v_isSharedCheck_1322_;
goto v_resetjp_1316_;
}
v_resetjp_1316_:
{
lean_object* v___x_1320_; 
if (v_isShared_1318_ == 0)
{
v___x_1320_ = v___x_1317_;
goto v_reusejp_1319_;
}
else
{
lean_object* v_reuseFailAlloc_1321_; 
v_reuseFailAlloc_1321_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1321_, 0, v_a_1315_);
v___x_1320_ = v_reuseFailAlloc_1321_;
goto v_reusejp_1319_;
}
v_reusejp_1319_:
{
return v___x_1320_;
}
}
}
else
{
lean_object* v_a_1323_; lean_object* v___x_1325_; uint8_t v_isShared_1326_; uint8_t v_isSharedCheck_1346_; 
v_a_1323_ = lean_ctor_get(v___x_1314_, 0);
v_isSharedCheck_1346_ = !lean_is_exclusive(v___x_1314_);
if (v_isSharedCheck_1346_ == 0)
{
v___x_1325_ = v___x_1314_;
v_isShared_1326_ = v_isSharedCheck_1346_;
goto v_resetjp_1324_;
}
else
{
lean_inc(v_a_1323_);
lean_dec(v___x_1314_);
v___x_1325_ = lean_box(0);
v_isShared_1326_ = v_isSharedCheck_1346_;
goto v_resetjp_1324_;
}
v_resetjp_1324_:
{
lean_object* v_fst_1327_; lean_object* v_snd_1328_; lean_object* v___x_1330_; uint8_t v_isShared_1331_; uint8_t v_isSharedCheck_1345_; 
v_fst_1327_ = lean_ctor_get(v_a_1323_, 0);
v_snd_1328_ = lean_ctor_get(v_a_1323_, 1);
v_isSharedCheck_1345_ = !lean_is_exclusive(v_a_1323_);
if (v_isSharedCheck_1345_ == 0)
{
v___x_1330_ = v_a_1323_;
v_isShared_1331_ = v_isSharedCheck_1345_;
goto v_resetjp_1329_;
}
else
{
lean_inc(v_snd_1328_);
lean_inc(v_fst_1327_);
lean_dec(v_a_1323_);
v___x_1330_ = lean_box(0);
v_isShared_1331_ = v_isSharedCheck_1345_;
goto v_resetjp_1329_;
}
v_resetjp_1329_:
{
lean_object* v___y_1333_; lean_object* v_mu_1340_; 
v_mu_1340_ = lean_ctor_get(v_fst_1327_, 1);
lean_inc(v_mu_1340_);
lean_dec(v_fst_1327_);
if (lean_obj_tag(v_mu_1340_) == 0)
{
lean_object* v___x_1341_; 
v___x_1341_ = lean_box(0);
v___y_1333_ = v___x_1341_;
goto v___jp_1332_;
}
else
{
lean_object* v_val_1342_; lean_object* v___x_1343_; lean_object* v___x_1344_; 
v_val_1342_ = lean_ctor_get(v_mu_1340_, 0);
lean_inc(v_val_1342_);
lean_dec_ref_known(v_mu_1340_, 1);
v___x_1343_ = lean_box(0);
v___x_1344_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1344_, 0, v_val_1342_);
lean_ctor_set(v___x_1344_, 1, v___x_1343_);
v___y_1333_ = v___x_1344_;
goto v___jp_1332_;
}
v___jp_1332_:
{
lean_object* v___x_1335_; 
if (v_isShared_1331_ == 0)
{
lean_ctor_set(v___x_1330_, 0, v___y_1333_);
v___x_1335_ = v___x_1330_;
goto v_reusejp_1334_;
}
else
{
lean_object* v_reuseFailAlloc_1339_; 
v_reuseFailAlloc_1339_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1339_, 0, v___y_1333_);
lean_ctor_set(v_reuseFailAlloc_1339_, 1, v_snd_1328_);
v___x_1335_ = v_reuseFailAlloc_1339_;
goto v_reusejp_1334_;
}
v_reusejp_1334_:
{
lean_object* v___x_1337_; 
if (v_isShared_1326_ == 0)
{
lean_ctor_set(v___x_1325_, 0, v___x_1335_);
v___x_1337_ = v___x_1325_;
goto v_reusejp_1336_;
}
else
{
lean_object* v_reuseFailAlloc_1338_; 
v_reuseFailAlloc_1338_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1338_, 0, v___x_1335_);
v___x_1337_ = v_reuseFailAlloc_1338_;
goto v_reusejp_1336_;
}
v_reusejp_1336_:
{
return v___x_1337_;
}
}
}
}
}
}
}
case 2:
{
lean_object* v_p_1347_; lean_object* v___x_1348_; lean_object* v___x_1349_; 
v_p_1347_ = lean_ctor_get(v_env_1250_, 4);
lean_inc(v_p_1347_);
lean_dec_ref(v_env_1250_);
v___x_1348_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Env_var___closed__0));
v___x_1349_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_p_1347_, v___x_1348_, v_a_1252_);
if (lean_obj_tag(v___x_1349_) == 0)
{
lean_object* v_a_1350_; lean_object* v___x_1352_; uint8_t v_isShared_1353_; uint8_t v_isSharedCheck_1357_; 
v_a_1350_ = lean_ctor_get(v___x_1349_, 0);
v_isSharedCheck_1357_ = !lean_is_exclusive(v___x_1349_);
if (v_isSharedCheck_1357_ == 0)
{
v___x_1352_ = v___x_1349_;
v_isShared_1353_ = v_isSharedCheck_1357_;
goto v_resetjp_1351_;
}
else
{
lean_inc(v_a_1350_);
lean_dec(v___x_1349_);
v___x_1352_ = lean_box(0);
v_isShared_1353_ = v_isSharedCheck_1357_;
goto v_resetjp_1351_;
}
v_resetjp_1351_:
{
lean_object* v___x_1355_; 
if (v_isShared_1353_ == 0)
{
v___x_1355_ = v___x_1352_;
goto v_reusejp_1354_;
}
else
{
lean_object* v_reuseFailAlloc_1356_; 
v_reuseFailAlloc_1356_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1356_, 0, v_a_1350_);
v___x_1355_ = v_reuseFailAlloc_1356_;
goto v_reusejp_1354_;
}
v_reusejp_1354_:
{
return v___x_1355_;
}
}
}
else
{
lean_object* v_a_1358_; lean_object* v___x_1360_; uint8_t v_isShared_1361_; uint8_t v_isSharedCheck_1381_; 
v_a_1358_ = lean_ctor_get(v___x_1349_, 0);
v_isSharedCheck_1381_ = !lean_is_exclusive(v___x_1349_);
if (v_isSharedCheck_1381_ == 0)
{
v___x_1360_ = v___x_1349_;
v_isShared_1361_ = v_isSharedCheck_1381_;
goto v_resetjp_1359_;
}
else
{
lean_inc(v_a_1358_);
lean_dec(v___x_1349_);
v___x_1360_ = lean_box(0);
v_isShared_1361_ = v_isSharedCheck_1381_;
goto v_resetjp_1359_;
}
v_resetjp_1359_:
{
lean_object* v_fst_1362_; lean_object* v_snd_1363_; lean_object* v___x_1365_; uint8_t v_isShared_1366_; uint8_t v_isSharedCheck_1380_; 
v_fst_1362_ = lean_ctor_get(v_a_1358_, 0);
v_snd_1363_ = lean_ctor_get(v_a_1358_, 1);
v_isSharedCheck_1380_ = !lean_is_exclusive(v_a_1358_);
if (v_isSharedCheck_1380_ == 0)
{
v___x_1365_ = v_a_1358_;
v_isShared_1366_ = v_isSharedCheck_1380_;
goto v_resetjp_1364_;
}
else
{
lean_inc(v_snd_1363_);
lean_inc(v_fst_1362_);
lean_dec(v_a_1358_);
v___x_1365_ = lean_box(0);
v_isShared_1366_ = v_isSharedCheck_1380_;
goto v_resetjp_1364_;
}
v_resetjp_1364_:
{
lean_object* v___y_1368_; lean_object* v_grown_1375_; 
v_grown_1375_ = lean_ctor_get(v_fst_1362_, 2);
lean_inc(v_grown_1375_);
lean_dec(v_fst_1362_);
if (lean_obj_tag(v_grown_1375_) == 0)
{
lean_object* v___x_1376_; 
v___x_1376_ = lean_box(0);
v___y_1368_ = v___x_1376_;
goto v___jp_1367_;
}
else
{
lean_object* v_val_1377_; lean_object* v___x_1378_; lean_object* v___x_1379_; 
v_val_1377_ = lean_ctor_get(v_grown_1375_, 0);
lean_inc(v_val_1377_);
lean_dec_ref_known(v_grown_1375_, 1);
v___x_1378_ = lean_box(0);
v___x_1379_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1379_, 0, v_val_1377_);
lean_ctor_set(v___x_1379_, 1, v___x_1378_);
v___y_1368_ = v___x_1379_;
goto v___jp_1367_;
}
v___jp_1367_:
{
lean_object* v___x_1370_; 
if (v_isShared_1366_ == 0)
{
lean_ctor_set(v___x_1365_, 0, v___y_1368_);
v___x_1370_ = v___x_1365_;
goto v_reusejp_1369_;
}
else
{
lean_object* v_reuseFailAlloc_1374_; 
v_reuseFailAlloc_1374_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1374_, 0, v___y_1368_);
lean_ctor_set(v_reuseFailAlloc_1374_, 1, v_snd_1363_);
v___x_1370_ = v_reuseFailAlloc_1374_;
goto v_reusejp_1369_;
}
v_reusejp_1369_:
{
lean_object* v___x_1372_; 
if (v_isShared_1361_ == 0)
{
lean_ctor_set(v___x_1360_, 0, v___x_1370_);
v___x_1372_ = v___x_1360_;
goto v_reusejp_1371_;
}
else
{
lean_object* v_reuseFailAlloc_1373_; 
v_reuseFailAlloc_1373_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1373_, 0, v___x_1370_);
v___x_1372_ = v_reuseFailAlloc_1373_;
goto v_reusejp_1371_;
}
v_reusejp_1371_:
{
return v___x_1372_;
}
}
}
}
}
}
}
case 3:
{
lean_object* v_g_1382_; lean_object* v___x_1383_; lean_object* v___x_1384_; 
v_g_1382_ = lean_ctor_get(v_env_1250_, 3);
lean_inc(v_g_1382_);
lean_dec_ref(v_env_1250_);
v___x_1383_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Env_var___closed__1));
v___x_1384_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_g_1382_, v___x_1383_, v_a_1252_);
if (lean_obj_tag(v___x_1384_) == 0)
{
lean_object* v_a_1385_; lean_object* v___x_1387_; uint8_t v_isShared_1388_; uint8_t v_isSharedCheck_1392_; 
v_a_1385_ = lean_ctor_get(v___x_1384_, 0);
v_isSharedCheck_1392_ = !lean_is_exclusive(v___x_1384_);
if (v_isSharedCheck_1392_ == 0)
{
v___x_1387_ = v___x_1384_;
v_isShared_1388_ = v_isSharedCheck_1392_;
goto v_resetjp_1386_;
}
else
{
lean_inc(v_a_1385_);
lean_dec(v___x_1384_);
v___x_1387_ = lean_box(0);
v_isShared_1388_ = v_isSharedCheck_1392_;
goto v_resetjp_1386_;
}
v_resetjp_1386_:
{
lean_object* v___x_1390_; 
if (v_isShared_1388_ == 0)
{
v___x_1390_ = v___x_1387_;
goto v_reusejp_1389_;
}
else
{
lean_object* v_reuseFailAlloc_1391_; 
v_reuseFailAlloc_1391_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1391_, 0, v_a_1385_);
v___x_1390_ = v_reuseFailAlloc_1391_;
goto v_reusejp_1389_;
}
v_reusejp_1389_:
{
return v___x_1390_;
}
}
}
else
{
lean_object* v_a_1393_; lean_object* v___x_1395_; uint8_t v_isShared_1396_; uint8_t v_isSharedCheck_1411_; 
v_a_1393_ = lean_ctor_get(v___x_1384_, 0);
v_isSharedCheck_1411_ = !lean_is_exclusive(v___x_1384_);
if (v_isSharedCheck_1411_ == 0)
{
v___x_1395_ = v___x_1384_;
v_isShared_1396_ = v_isSharedCheck_1411_;
goto v_resetjp_1394_;
}
else
{
lean_inc(v_a_1393_);
lean_dec(v___x_1384_);
v___x_1395_ = lean_box(0);
v_isShared_1396_ = v_isSharedCheck_1411_;
goto v_resetjp_1394_;
}
v_resetjp_1394_:
{
lean_object* v_fst_1397_; lean_object* v_snd_1398_; lean_object* v___x_1400_; uint8_t v_isShared_1401_; uint8_t v_isSharedCheck_1410_; 
v_fst_1397_ = lean_ctor_get(v_a_1393_, 0);
v_snd_1398_ = lean_ctor_get(v_a_1393_, 1);
v_isSharedCheck_1410_ = !lean_is_exclusive(v_a_1393_);
if (v_isSharedCheck_1410_ == 0)
{
v___x_1400_ = v_a_1393_;
v_isShared_1401_ = v_isSharedCheck_1410_;
goto v_resetjp_1399_;
}
else
{
lean_inc(v_snd_1398_);
lean_inc(v_fst_1397_);
lean_dec(v_a_1393_);
v___x_1400_ = lean_box(0);
v_isShared_1401_ = v_isSharedCheck_1410_;
goto v_resetjp_1399_;
}
v_resetjp_1399_:
{
lean_object* v___x_1402_; lean_object* v___x_1403_; lean_object* v___x_1405_; 
v___x_1402_ = lean_box(0);
v___x_1403_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1403_, 0, v_fst_1397_);
lean_ctor_set(v___x_1403_, 1, v___x_1402_);
if (v_isShared_1401_ == 0)
{
lean_ctor_set(v___x_1400_, 0, v___x_1403_);
v___x_1405_ = v___x_1400_;
goto v_reusejp_1404_;
}
else
{
lean_object* v_reuseFailAlloc_1409_; 
v_reuseFailAlloc_1409_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1409_, 0, v___x_1403_);
lean_ctor_set(v_reuseFailAlloc_1409_, 1, v_snd_1398_);
v___x_1405_ = v_reuseFailAlloc_1409_;
goto v_reusejp_1404_;
}
v_reusejp_1404_:
{
lean_object* v___x_1407_; 
if (v_isShared_1396_ == 0)
{
lean_ctor_set(v___x_1395_, 0, v___x_1405_);
v___x_1407_ = v___x_1395_;
goto v_reusejp_1406_;
}
else
{
lean_object* v_reuseFailAlloc_1408_; 
v_reuseFailAlloc_1408_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1408_, 0, v___x_1405_);
v___x_1407_ = v_reuseFailAlloc_1408_;
goto v_reusejp_1406_;
}
v_reusejp_1406_:
{
return v___x_1407_;
}
}
}
}
}
}
case 4:
{
lean_object* v_ctx_1412_; lean_object* v_factor_1413_; lean_object* v___x_1414_; lean_object* v___x_1415_; 
v_ctx_1412_ = lean_ctor_get(v_env_1250_, 5);
lean_inc_ref(v_ctx_1412_);
lean_dec_ref(v_env_1250_);
v_factor_1413_ = lean_ctor_get(v_ctx_1412_, 2);
lean_inc(v_factor_1413_);
lean_dec_ref(v_ctx_1412_);
v___x_1414_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Env_var___closed__2));
v___x_1415_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_factor_1413_, v___x_1414_, v_a_1252_);
if (lean_obj_tag(v___x_1415_) == 0)
{
lean_object* v_a_1416_; lean_object* v___x_1418_; uint8_t v_isShared_1419_; uint8_t v_isSharedCheck_1423_; 
v_a_1416_ = lean_ctor_get(v___x_1415_, 0);
v_isSharedCheck_1423_ = !lean_is_exclusive(v___x_1415_);
if (v_isSharedCheck_1423_ == 0)
{
v___x_1418_ = v___x_1415_;
v_isShared_1419_ = v_isSharedCheck_1423_;
goto v_resetjp_1417_;
}
else
{
lean_inc(v_a_1416_);
lean_dec(v___x_1415_);
v___x_1418_ = lean_box(0);
v_isShared_1419_ = v_isSharedCheck_1423_;
goto v_resetjp_1417_;
}
v_resetjp_1417_:
{
lean_object* v___x_1421_; 
if (v_isShared_1419_ == 0)
{
v___x_1421_ = v___x_1418_;
goto v_reusejp_1420_;
}
else
{
lean_object* v_reuseFailAlloc_1422_; 
v_reuseFailAlloc_1422_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1422_, 0, v_a_1416_);
v___x_1421_ = v_reuseFailAlloc_1422_;
goto v_reusejp_1420_;
}
v_reusejp_1420_:
{
return v___x_1421_;
}
}
}
else
{
lean_object* v_a_1424_; lean_object* v___x_1426_; uint8_t v_isShared_1427_; uint8_t v_isSharedCheck_1442_; 
v_a_1424_ = lean_ctor_get(v___x_1415_, 0);
v_isSharedCheck_1442_ = !lean_is_exclusive(v___x_1415_);
if (v_isSharedCheck_1442_ == 0)
{
v___x_1426_ = v___x_1415_;
v_isShared_1427_ = v_isSharedCheck_1442_;
goto v_resetjp_1425_;
}
else
{
lean_inc(v_a_1424_);
lean_dec(v___x_1415_);
v___x_1426_ = lean_box(0);
v_isShared_1427_ = v_isSharedCheck_1442_;
goto v_resetjp_1425_;
}
v_resetjp_1425_:
{
lean_object* v_fst_1428_; lean_object* v_snd_1429_; lean_object* v___x_1431_; uint8_t v_isShared_1432_; uint8_t v_isSharedCheck_1441_; 
v_fst_1428_ = lean_ctor_get(v_a_1424_, 0);
v_snd_1429_ = lean_ctor_get(v_a_1424_, 1);
v_isSharedCheck_1441_ = !lean_is_exclusive(v_a_1424_);
if (v_isSharedCheck_1441_ == 0)
{
v___x_1431_ = v_a_1424_;
v_isShared_1432_ = v_isSharedCheck_1441_;
goto v_resetjp_1430_;
}
else
{
lean_inc(v_snd_1429_);
lean_inc(v_fst_1428_);
lean_dec(v_a_1424_);
v___x_1431_ = lean_box(0);
v_isShared_1432_ = v_isSharedCheck_1441_;
goto v_resetjp_1430_;
}
v_resetjp_1430_:
{
lean_object* v___x_1433_; lean_object* v___x_1434_; lean_object* v___x_1436_; 
v___x_1433_ = lean_box(0);
v___x_1434_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1434_, 0, v_fst_1428_);
lean_ctor_set(v___x_1434_, 1, v___x_1433_);
if (v_isShared_1432_ == 0)
{
lean_ctor_set(v___x_1431_, 0, v___x_1434_);
v___x_1436_ = v___x_1431_;
goto v_reusejp_1435_;
}
else
{
lean_object* v_reuseFailAlloc_1440_; 
v_reuseFailAlloc_1440_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1440_, 0, v___x_1434_);
lean_ctor_set(v_reuseFailAlloc_1440_, 1, v_snd_1429_);
v___x_1436_ = v_reuseFailAlloc_1440_;
goto v_reusejp_1435_;
}
v_reusejp_1435_:
{
lean_object* v___x_1438_; 
if (v_isShared_1427_ == 0)
{
lean_ctor_set(v___x_1426_, 0, v___x_1436_);
v___x_1438_ = v___x_1426_;
goto v_reusejp_1437_;
}
else
{
lean_object* v_reuseFailAlloc_1439_; 
v_reuseFailAlloc_1439_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1439_, 0, v___x_1436_);
v___x_1438_ = v_reuseFailAlloc_1439_;
goto v_reusejp_1437_;
}
v_reusejp_1437_:
{
return v___x_1438_;
}
}
}
}
}
}
case 5:
{
lean_object* v_op_1443_; lean_object* v_paramFanIn_1444_; lean_object* v___x_1445_; lean_object* v___x_1446_; lean_object* v___x_1447_; lean_object* v___x_1448_; 
v_op_1443_ = lean_ctor_get(v_env_1250_, 0);
lean_inc_ref(v_op_1443_);
lean_dec_ref(v_env_1250_);
v_paramFanIn_1444_ = lean_ctor_get(v_op_1443_, 3);
lean_inc(v_paramFanIn_1444_);
lean_dec_ref(v_op_1443_);
v___x_1445_ = lean_box(0);
v___x_1446_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1446_, 0, v_paramFanIn_1444_);
lean_ctor_set(v___x_1446_, 1, v___x_1445_);
v___x_1447_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1447_, 0, v___x_1446_);
lean_ctor_set(v___x_1447_, 1, v_a_1252_);
v___x_1448_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1448_, 0, v___x_1447_);
return v___x_1448_;
}
case 6:
{
lean_object* v_op_1449_; lean_object* v_paramFanOut_1450_; lean_object* v___x_1451_; lean_object* v___x_1452_; lean_object* v___x_1453_; lean_object* v___x_1454_; 
v_op_1449_ = lean_ctor_get(v_env_1250_, 0);
lean_inc_ref(v_op_1449_);
lean_dec_ref(v_env_1250_);
v_paramFanOut_1450_ = lean_ctor_get(v_op_1449_, 4);
lean_inc(v_paramFanOut_1450_);
lean_dec_ref(v_op_1449_);
v___x_1451_ = lean_box(0);
v___x_1452_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1452_, 0, v_paramFanOut_1450_);
lean_ctor_set(v___x_1452_, 1, v___x_1451_);
v___x_1453_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1453_, 0, v___x_1452_);
lean_ctor_set(v___x_1453_, 1, v_a_1252_);
v___x_1454_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1454_, 0, v___x_1453_);
return v___x_1454_;
}
case 7:
{
lean_object* v_op_1455_; lean_object* v_outputSize_1456_; lean_object* v___x_1457_; lean_object* v___x_1458_; lean_object* v___x_1459_; lean_object* v___x_1460_; 
v_op_1455_ = lean_ctor_get(v_env_1250_, 0);
lean_inc_ref(v_op_1455_);
lean_dec_ref(v_env_1250_);
v_outputSize_1456_ = lean_ctor_get(v_op_1455_, 26);
lean_inc(v_outputSize_1456_);
lean_dec_ref(v_op_1455_);
v___x_1457_ = lean_box(0);
v___x_1458_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1458_, 0, v_outputSize_1456_);
lean_ctor_set(v___x_1458_, 1, v___x_1457_);
v___x_1459_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1459_, 0, v___x_1458_);
lean_ctor_set(v___x_1459_, 1, v_a_1252_);
v___x_1460_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1460_, 0, v___x_1459_);
return v___x_1460_;
}
case 8:
{
lean_object* v_op_1461_; lean_object* v_inputSizes_1462_; lean_object* v___x_1463_; lean_object* v___x_1464_; lean_object* v___x_1465_; 
v_op_1461_ = lean_ctor_get(v_env_1250_, 0);
lean_inc_ref(v_op_1461_);
lean_dec_ref(v_env_1250_);
v_inputSizes_1462_ = lean_ctor_get(v_op_1461_, 25);
lean_inc(v_inputSizes_1462_);
lean_dec_ref(v_op_1461_);
v___x_1463_ = lean_unsigned_to_nat(0u);
v___x_1464_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Env_var___closed__3));
v___x_1465_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_inputSizes_1462_, v___x_1463_, v___x_1464_, v_a_1252_);
lean_dec(v_inputSizes_1462_);
if (lean_obj_tag(v___x_1465_) == 0)
{
lean_object* v_a_1466_; lean_object* v___x_1468_; uint8_t v_isShared_1469_; uint8_t v_isSharedCheck_1473_; 
v_a_1466_ = lean_ctor_get(v___x_1465_, 0);
v_isSharedCheck_1473_ = !lean_is_exclusive(v___x_1465_);
if (v_isSharedCheck_1473_ == 0)
{
v___x_1468_ = v___x_1465_;
v_isShared_1469_ = v_isSharedCheck_1473_;
goto v_resetjp_1467_;
}
else
{
lean_inc(v_a_1466_);
lean_dec(v___x_1465_);
v___x_1468_ = lean_box(0);
v_isShared_1469_ = v_isSharedCheck_1473_;
goto v_resetjp_1467_;
}
v_resetjp_1467_:
{
lean_object* v___x_1471_; 
if (v_isShared_1469_ == 0)
{
v___x_1471_ = v___x_1468_;
goto v_reusejp_1470_;
}
else
{
lean_object* v_reuseFailAlloc_1472_; 
v_reuseFailAlloc_1472_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1472_, 0, v_a_1466_);
v___x_1471_ = v_reuseFailAlloc_1472_;
goto v_reusejp_1470_;
}
v_reusejp_1470_:
{
return v___x_1471_;
}
}
}
else
{
lean_object* v_a_1474_; lean_object* v___x_1476_; uint8_t v_isShared_1477_; uint8_t v_isSharedCheck_1492_; 
v_a_1474_ = lean_ctor_get(v___x_1465_, 0);
v_isSharedCheck_1492_ = !lean_is_exclusive(v___x_1465_);
if (v_isSharedCheck_1492_ == 0)
{
v___x_1476_ = v___x_1465_;
v_isShared_1477_ = v_isSharedCheck_1492_;
goto v_resetjp_1475_;
}
else
{
lean_inc(v_a_1474_);
lean_dec(v___x_1465_);
v___x_1476_ = lean_box(0);
v_isShared_1477_ = v_isSharedCheck_1492_;
goto v_resetjp_1475_;
}
v_resetjp_1475_:
{
lean_object* v_fst_1478_; lean_object* v_snd_1479_; lean_object* v___x_1481_; uint8_t v_isShared_1482_; uint8_t v_isSharedCheck_1491_; 
v_fst_1478_ = lean_ctor_get(v_a_1474_, 0);
v_snd_1479_ = lean_ctor_get(v_a_1474_, 1);
v_isSharedCheck_1491_ = !lean_is_exclusive(v_a_1474_);
if (v_isSharedCheck_1491_ == 0)
{
v___x_1481_ = v_a_1474_;
v_isShared_1482_ = v_isSharedCheck_1491_;
goto v_resetjp_1480_;
}
else
{
lean_inc(v_snd_1479_);
lean_inc(v_fst_1478_);
lean_dec(v_a_1474_);
v___x_1481_ = lean_box(0);
v_isShared_1482_ = v_isSharedCheck_1491_;
goto v_resetjp_1480_;
}
v_resetjp_1480_:
{
lean_object* v___x_1483_; lean_object* v___x_1484_; lean_object* v___x_1486_; 
v___x_1483_ = lean_box(0);
v___x_1484_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1484_, 0, v_fst_1478_);
lean_ctor_set(v___x_1484_, 1, v___x_1483_);
if (v_isShared_1482_ == 0)
{
lean_ctor_set(v___x_1481_, 0, v___x_1484_);
v___x_1486_ = v___x_1481_;
goto v_reusejp_1485_;
}
else
{
lean_object* v_reuseFailAlloc_1490_; 
v_reuseFailAlloc_1490_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1490_, 0, v___x_1484_);
lean_ctor_set(v_reuseFailAlloc_1490_, 1, v_snd_1479_);
v___x_1486_ = v_reuseFailAlloc_1490_;
goto v_reusejp_1485_;
}
v_reusejp_1485_:
{
lean_object* v___x_1488_; 
if (v_isShared_1477_ == 0)
{
lean_ctor_set(v___x_1476_, 0, v___x_1486_);
v___x_1488_ = v___x_1476_;
goto v_reusejp_1487_;
}
else
{
lean_object* v_reuseFailAlloc_1489_; 
v_reuseFailAlloc_1489_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1489_, 0, v___x_1486_);
v___x_1488_ = v_reuseFailAlloc_1489_;
goto v_reusejp_1487_;
}
v_reusejp_1487_:
{
return v___x_1488_;
}
}
}
}
}
}
case 9:
{
lean_object* v_op_1493_; lean_object* v_over_1494_; lean_object* v___x_1495_; lean_object* v___x_1496_; 
v_op_1493_ = lean_ctor_get(v_env_1250_, 0);
lean_inc_ref(v_op_1493_);
lean_dec_ref(v_env_1250_);
v_over_1494_ = lean_ctor_get(v_op_1493_, 10);
lean_inc(v_over_1494_);
lean_dec_ref(v_op_1493_);
v___x_1495_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Env_var___closed__4));
v___x_1496_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_over_1494_, v___x_1495_, v_a_1252_);
if (lean_obj_tag(v___x_1496_) == 0)
{
lean_object* v_a_1497_; lean_object* v___x_1499_; uint8_t v_isShared_1500_; uint8_t v_isSharedCheck_1504_; 
v_a_1497_ = lean_ctor_get(v___x_1496_, 0);
v_isSharedCheck_1504_ = !lean_is_exclusive(v___x_1496_);
if (v_isSharedCheck_1504_ == 0)
{
v___x_1499_ = v___x_1496_;
v_isShared_1500_ = v_isSharedCheck_1504_;
goto v_resetjp_1498_;
}
else
{
lean_inc(v_a_1497_);
lean_dec(v___x_1496_);
v___x_1499_ = lean_box(0);
v_isShared_1500_ = v_isSharedCheck_1504_;
goto v_resetjp_1498_;
}
v_resetjp_1498_:
{
lean_object* v___x_1502_; 
if (v_isShared_1500_ == 0)
{
v___x_1502_ = v___x_1499_;
goto v_reusejp_1501_;
}
else
{
lean_object* v_reuseFailAlloc_1503_; 
v_reuseFailAlloc_1503_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1503_, 0, v_a_1497_);
v___x_1502_ = v_reuseFailAlloc_1503_;
goto v_reusejp_1501_;
}
v_reusejp_1501_:
{
return v___x_1502_;
}
}
}
else
{
lean_object* v_a_1505_; lean_object* v___x_1507_; uint8_t v_isShared_1508_; uint8_t v_isSharedCheck_1523_; 
v_a_1505_ = lean_ctor_get(v___x_1496_, 0);
v_isSharedCheck_1523_ = !lean_is_exclusive(v___x_1496_);
if (v_isSharedCheck_1523_ == 0)
{
v___x_1507_ = v___x_1496_;
v_isShared_1508_ = v_isSharedCheck_1523_;
goto v_resetjp_1506_;
}
else
{
lean_inc(v_a_1505_);
lean_dec(v___x_1496_);
v___x_1507_ = lean_box(0);
v_isShared_1508_ = v_isSharedCheck_1523_;
goto v_resetjp_1506_;
}
v_resetjp_1506_:
{
lean_object* v_fst_1509_; lean_object* v_snd_1510_; lean_object* v___x_1512_; uint8_t v_isShared_1513_; uint8_t v_isSharedCheck_1522_; 
v_fst_1509_ = lean_ctor_get(v_a_1505_, 0);
v_snd_1510_ = lean_ctor_get(v_a_1505_, 1);
v_isSharedCheck_1522_ = !lean_is_exclusive(v_a_1505_);
if (v_isSharedCheck_1522_ == 0)
{
v___x_1512_ = v_a_1505_;
v_isShared_1513_ = v_isSharedCheck_1522_;
goto v_resetjp_1511_;
}
else
{
lean_inc(v_snd_1510_);
lean_inc(v_fst_1509_);
lean_dec(v_a_1505_);
v___x_1512_ = lean_box(0);
v_isShared_1513_ = v_isSharedCheck_1522_;
goto v_resetjp_1511_;
}
v_resetjp_1511_:
{
lean_object* v___x_1514_; lean_object* v___x_1515_; lean_object* v___x_1517_; 
v___x_1514_ = lean_box(0);
v___x_1515_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1515_, 0, v_fst_1509_);
lean_ctor_set(v___x_1515_, 1, v___x_1514_);
if (v_isShared_1513_ == 0)
{
lean_ctor_set(v___x_1512_, 0, v___x_1515_);
v___x_1517_ = v___x_1512_;
goto v_reusejp_1516_;
}
else
{
lean_object* v_reuseFailAlloc_1521_; 
v_reuseFailAlloc_1521_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1521_, 0, v___x_1515_);
lean_ctor_set(v_reuseFailAlloc_1521_, 1, v_snd_1510_);
v___x_1517_ = v_reuseFailAlloc_1521_;
goto v_reusejp_1516_;
}
v_reusejp_1516_:
{
lean_object* v___x_1519_; 
if (v_isShared_1508_ == 0)
{
lean_ctor_set(v___x_1507_, 0, v___x_1517_);
v___x_1519_ = v___x_1507_;
goto v_reusejp_1518_;
}
else
{
lean_object* v_reuseFailAlloc_1520_; 
v_reuseFailAlloc_1520_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1520_, 0, v___x_1517_);
v___x_1519_ = v_reuseFailAlloc_1520_;
goto v_reusejp_1518_;
}
v_reusejp_1518_:
{
return v___x_1519_;
}
}
}
}
}
}
case 10:
{
lean_object* v_op_1524_; lean_object* v_routedOutput_1525_; 
v_op_1524_ = lean_ctor_get(v_env_1250_, 0);
lean_inc_ref(v_op_1524_);
lean_dec_ref(v_env_1250_);
v_routedOutput_1525_ = lean_ctor_get(v_op_1524_, 24);
lean_inc(v_routedOutput_1525_);
lean_dec_ref(v_op_1524_);
if (lean_obj_tag(v_routedOutput_1525_) == 0)
{
lean_object* v___x_1526_; 
v___x_1526_ = lean_box(0);
v___y_1258_ = v___x_1526_;
goto v___jp_1257_;
}
else
{
lean_object* v_val_1527_; lean_object* v___x_1528_; lean_object* v___x_1529_; 
v_val_1527_ = lean_ctor_get(v_routedOutput_1525_, 0);
lean_inc(v_val_1527_);
lean_dec_ref_known(v_routedOutput_1525_, 1);
v___x_1528_ = lean_box(0);
v___x_1529_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1529_, 0, v_val_1527_);
lean_ctor_set(v___x_1529_, 1, v___x_1528_);
v___y_1258_ = v___x_1529_;
goto v___jp_1257_;
}
}
case 11:
{
lean_object* v_op_1530_; lean_object* v_supportOver_1531_; 
v_op_1530_ = lean_ctor_get(v_env_1250_, 0);
lean_inc_ref(v_op_1530_);
lean_dec_ref(v_env_1250_);
v_supportOver_1531_ = lean_ctor_get(v_op_1530_, 22);
lean_inc(v_supportOver_1531_);
lean_dec_ref(v_op_1530_);
if (lean_obj_tag(v_supportOver_1531_) == 0)
{
lean_object* v___x_1532_; 
v___x_1532_ = lean_box(0);
v___y_1262_ = v___x_1532_;
goto v___jp_1261_;
}
else
{
lean_object* v_val_1533_; lean_object* v___x_1534_; lean_object* v___x_1535_; 
v_val_1533_ = lean_ctor_get(v_supportOver_1531_, 0);
lean_inc(v_val_1533_);
lean_dec_ref_known(v_supportOver_1531_, 1);
v___x_1534_ = lean_box(0);
v___x_1535_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1535_, 0, v_val_1533_);
lean_ctor_set(v___x_1535_, 1, v___x_1534_);
v___y_1262_ = v___x_1535_;
goto v___jp_1261_;
}
}
case 12:
{
lean_object* v_op_1536_; lean_object* v_group_1537_; 
v_op_1536_ = lean_ctor_get(v_env_1250_, 0);
lean_inc_ref(v_op_1536_);
lean_dec_ref(v_env_1250_);
v_group_1537_ = lean_ctor_get(v_op_1536_, 20);
lean_inc(v_group_1537_);
lean_dec_ref(v_op_1536_);
if (lean_obj_tag(v_group_1537_) == 0)
{
lean_object* v___x_1538_; 
v___x_1538_ = lean_box(0);
v___y_1266_ = v___x_1538_;
goto v___jp_1265_;
}
else
{
lean_object* v_val_1539_; lean_object* v___x_1540_; lean_object* v___x_1541_; 
v_val_1539_ = lean_ctor_get(v_group_1537_, 0);
lean_inc(v_val_1539_);
lean_dec_ref_known(v_group_1537_, 1);
v___x_1540_ = lean_box(0);
v___x_1541_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1541_, 0, v_val_1539_);
lean_ctor_set(v___x_1541_, 1, v___x_1540_);
v___y_1266_ = v___x_1541_;
goto v___jp_1265_;
}
}
case 13:
{
lean_object* v_op_1542_; lean_object* v_group_1543_; lean_object* v_support_1544_; lean_object* v_routedGroup_1545_; lean_object* v___x_1546_; uint8_t v___x_1547_; 
v_op_1542_ = lean_ctor_get(v_env_1250_, 0);
lean_inc_ref(v_op_1542_);
lean_dec_ref(v_env_1250_);
v_group_1543_ = lean_ctor_get(v_op_1542_, 20);
lean_inc(v_group_1543_);
v_support_1544_ = lean_ctor_get(v_op_1542_, 21);
lean_inc(v_support_1544_);
v_routedGroup_1545_ = lean_ctor_get(v_op_1542_, 23);
lean_inc(v_routedGroup_1545_);
lean_dec_ref(v_op_1542_);
v___x_1546_ = lean_unsigned_to_nat(0u);
v___x_1547_ = lean_nat_dec_eq(v_routedGroup_1545_, v___x_1546_);
if (v___x_1547_ == 0)
{
lean_object* v___x_1548_; uint8_t v___x_1549_; 
lean_dec(v_group_1543_);
v___x_1548_ = lean_unsigned_to_nat(1u);
v___x_1549_ = lean_nat_dec_eq(v_routedGroup_1545_, v___x_1548_);
lean_dec(v_routedGroup_1545_);
if (v___x_1549_ == 0)
{
lean_object* v___x_1550_; 
lean_dec(v_support_1544_);
lean_dec_ref(v_a_1252_);
v___x_1550_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Env_var___closed__6));
return v___x_1550_;
}
else
{
if (lean_obj_tag(v_support_1544_) == 0)
{
lean_object* v___x_1551_; 
v___x_1551_ = lean_box(0);
v___y_1270_ = v___x_1551_;
goto v___jp_1269_;
}
else
{
lean_object* v_val_1552_; lean_object* v___x_1553_; lean_object* v___x_1554_; 
v_val_1552_ = lean_ctor_get(v_support_1544_, 0);
lean_inc(v_val_1552_);
lean_dec_ref_known(v_support_1544_, 1);
v___x_1553_ = lean_box(0);
v___x_1554_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1554_, 0, v_val_1552_);
lean_ctor_set(v___x_1554_, 1, v___x_1553_);
v___y_1270_ = v___x_1554_;
goto v___jp_1269_;
}
}
}
else
{
lean_dec(v_routedGroup_1545_);
lean_dec(v_support_1544_);
if (lean_obj_tag(v_group_1543_) == 0)
{
lean_object* v___x_1555_; 
v___x_1555_ = lean_box(0);
v___y_1274_ = v___x_1555_;
goto v___jp_1273_;
}
else
{
lean_object* v_val_1556_; lean_object* v___x_1557_; lean_object* v___x_1558_; 
v_val_1556_ = lean_ctor_get(v_group_1543_, 0);
lean_inc(v_val_1556_);
lean_dec_ref_known(v_group_1543_, 1);
v___x_1557_ = lean_box(0);
v___x_1558_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1558_, 0, v_val_1556_);
lean_ctor_set(v___x_1558_, 1, v___x_1557_);
v___y_1274_ = v___x_1558_;
goto v___jp_1273_;
}
}
}
case 14:
{
lean_object* v_ctx_1559_; lean_object* v_op_1560_; lean_object* v_assumptions_1561_; lean_object* v___x_1562_; 
v_ctx_1559_ = lean_ctor_get(v_env_1250_, 5);
lean_inc_ref(v_ctx_1559_);
v_op_1560_ = lean_ctor_get(v_env_1250_, 0);
lean_inc_ref(v_op_1560_);
lean_dec_ref(v_env_1250_);
v_assumptions_1561_ = lean_ctor_get(v_ctx_1559_, 0);
lean_inc_ref(v_assumptions_1561_);
lean_dec_ref(v_ctx_1559_);
v___x_1562_ = lp_TensorEngine_TensorEngine_Rules_rankOf(v_op_1560_, v_assumptions_1561_, v_a_1252_);
if (lean_obj_tag(v___x_1562_) == 0)
{
lean_object* v_a_1563_; lean_object* v___x_1565_; uint8_t v_isShared_1566_; uint8_t v_isSharedCheck_1570_; 
v_a_1563_ = lean_ctor_get(v___x_1562_, 0);
v_isSharedCheck_1570_ = !lean_is_exclusive(v___x_1562_);
if (v_isSharedCheck_1570_ == 0)
{
v___x_1565_ = v___x_1562_;
v_isShared_1566_ = v_isSharedCheck_1570_;
goto v_resetjp_1564_;
}
else
{
lean_inc(v_a_1563_);
lean_dec(v___x_1562_);
v___x_1565_ = lean_box(0);
v_isShared_1566_ = v_isSharedCheck_1570_;
goto v_resetjp_1564_;
}
v_resetjp_1564_:
{
lean_object* v___x_1568_; 
if (v_isShared_1566_ == 0)
{
v___x_1568_ = v___x_1565_;
goto v_reusejp_1567_;
}
else
{
lean_object* v_reuseFailAlloc_1569_; 
v_reuseFailAlloc_1569_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1569_, 0, v_a_1563_);
v___x_1568_ = v_reuseFailAlloc_1569_;
goto v_reusejp_1567_;
}
v_reusejp_1567_:
{
return v___x_1568_;
}
}
}
else
{
lean_object* v_a_1571_; lean_object* v___x_1573_; uint8_t v_isShared_1574_; uint8_t v_isSharedCheck_1593_; 
v_a_1571_ = lean_ctor_get(v___x_1562_, 0);
v_isSharedCheck_1593_ = !lean_is_exclusive(v___x_1562_);
if (v_isSharedCheck_1593_ == 0)
{
v___x_1573_ = v___x_1562_;
v_isShared_1574_ = v_isSharedCheck_1593_;
goto v_resetjp_1572_;
}
else
{
lean_inc(v_a_1571_);
lean_dec(v___x_1562_);
v___x_1573_ = lean_box(0);
v_isShared_1574_ = v_isSharedCheck_1593_;
goto v_resetjp_1572_;
}
v_resetjp_1572_:
{
lean_object* v_fst_1575_; lean_object* v_snd_1576_; lean_object* v___x_1578_; uint8_t v_isShared_1579_; uint8_t v_isSharedCheck_1592_; 
v_fst_1575_ = lean_ctor_get(v_a_1571_, 0);
v_snd_1576_ = lean_ctor_get(v_a_1571_, 1);
v_isSharedCheck_1592_ = !lean_is_exclusive(v_a_1571_);
if (v_isSharedCheck_1592_ == 0)
{
v___x_1578_ = v_a_1571_;
v_isShared_1579_ = v_isSharedCheck_1592_;
goto v_resetjp_1577_;
}
else
{
lean_inc(v_snd_1576_);
lean_inc(v_fst_1575_);
lean_dec(v_a_1571_);
v___x_1578_ = lean_box(0);
v_isShared_1579_ = v_isSharedCheck_1592_;
goto v_resetjp_1577_;
}
v_resetjp_1577_:
{
lean_object* v___y_1581_; 
if (lean_obj_tag(v_fst_1575_) == 0)
{
lean_object* v___x_1588_; 
v___x_1588_ = lean_box(0);
v___y_1581_ = v___x_1588_;
goto v___jp_1580_;
}
else
{
lean_object* v_val_1589_; lean_object* v___x_1590_; lean_object* v___x_1591_; 
v_val_1589_ = lean_ctor_get(v_fst_1575_, 0);
lean_inc(v_val_1589_);
lean_dec_ref_known(v_fst_1575_, 1);
v___x_1590_ = lean_box(0);
v___x_1591_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1591_, 0, v_val_1589_);
lean_ctor_set(v___x_1591_, 1, v___x_1590_);
v___y_1581_ = v___x_1591_;
goto v___jp_1580_;
}
v___jp_1580_:
{
lean_object* v___x_1583_; 
if (v_isShared_1579_ == 0)
{
lean_ctor_set(v___x_1578_, 0, v___y_1581_);
v___x_1583_ = v___x_1578_;
goto v_reusejp_1582_;
}
else
{
lean_object* v_reuseFailAlloc_1587_; 
v_reuseFailAlloc_1587_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1587_, 0, v___y_1581_);
lean_ctor_set(v_reuseFailAlloc_1587_, 1, v_snd_1576_);
v___x_1583_ = v_reuseFailAlloc_1587_;
goto v_reusejp_1582_;
}
v_reusejp_1582_:
{
lean_object* v___x_1585_; 
if (v_isShared_1574_ == 0)
{
lean_ctor_set(v___x_1573_, 0, v___x_1583_);
v___x_1585_ = v___x_1573_;
goto v_reusejp_1584_;
}
else
{
lean_object* v_reuseFailAlloc_1586_; 
v_reuseFailAlloc_1586_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1586_, 0, v___x_1583_);
v___x_1585_ = v_reuseFailAlloc_1586_;
goto v_reusejp_1584_;
}
v_reusejp_1584_:
{
return v___x_1585_;
}
}
}
}
}
}
}
case 15:
{
lean_object* v_ctx_1594_; lean_object* v_op_1595_; lean_object* v_assumptions_1596_; lean_object* v___x_1597_; 
v_ctx_1594_ = lean_ctor_get(v_env_1250_, 5);
lean_inc_ref(v_ctx_1594_);
v_op_1595_ = lean_ctor_get(v_env_1250_, 0);
lean_inc_ref(v_op_1595_);
lean_dec_ref(v_env_1250_);
v_assumptions_1596_ = lean_ctor_get(v_ctx_1594_, 0);
lean_inc_ref(v_assumptions_1596_);
lean_dec_ref(v_ctx_1594_);
v___x_1597_ = lp_TensorEngine_TensorEngine_Rules_shareOf(v_op_1595_, v_assumptions_1596_);
lean_dec_ref(v_assumptions_1596_);
lean_dec_ref(v_op_1595_);
if (lean_obj_tag(v___x_1597_) == 0)
{
lean_object* v___x_1598_; 
v___x_1598_ = lean_box(0);
v___y_1254_ = v___x_1598_;
goto v___jp_1253_;
}
else
{
lean_object* v_val_1599_; lean_object* v___x_1600_; lean_object* v___x_1601_; 
v_val_1599_ = lean_ctor_get(v___x_1597_, 0);
lean_inc(v_val_1599_);
lean_dec_ref_known(v___x_1597_, 1);
v___x_1600_ = lean_box(0);
v___x_1601_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1601_, 0, v_val_1599_);
lean_ctor_set(v___x_1601_, 1, v___x_1600_);
v___y_1254_ = v___x_1601_;
goto v___jp_1253_;
}
}
default: 
{
lean_object* v_ctx_1602_; lean_object* v_op_1603_; lean_object* v_assumptions_1604_; lean_object* v___x_1605_; 
v_ctx_1602_ = lean_ctor_get(v_env_1250_, 5);
lean_inc_ref(v_ctx_1602_);
v_op_1603_ = lean_ctor_get(v_env_1250_, 0);
lean_inc_ref(v_op_1603_);
lean_dec_ref(v_env_1250_);
v_assumptions_1604_ = lean_ctor_get(v_ctx_1602_, 0);
lean_inc_ref(v_assumptions_1604_);
lean_dec_ref(v_ctx_1602_);
v___x_1605_ = lp_TensorEngine_TensorEngine_Rules_broadcastMeanOf(v_op_1603_, v_assumptions_1604_, v_a_1252_);
lean_dec_ref(v_assumptions_1604_);
lean_dec_ref(v_op_1603_);
if (lean_obj_tag(v___x_1605_) == 0)
{
lean_object* v_a_1606_; lean_object* v___x_1608_; uint8_t v_isShared_1609_; uint8_t v_isSharedCheck_1613_; 
v_a_1606_ = lean_ctor_get(v___x_1605_, 0);
v_isSharedCheck_1613_ = !lean_is_exclusive(v___x_1605_);
if (v_isSharedCheck_1613_ == 0)
{
v___x_1608_ = v___x_1605_;
v_isShared_1609_ = v_isSharedCheck_1613_;
goto v_resetjp_1607_;
}
else
{
lean_inc(v_a_1606_);
lean_dec(v___x_1605_);
v___x_1608_ = lean_box(0);
v_isShared_1609_ = v_isSharedCheck_1613_;
goto v_resetjp_1607_;
}
v_resetjp_1607_:
{
lean_object* v___x_1611_; 
if (v_isShared_1609_ == 0)
{
v___x_1611_ = v___x_1608_;
goto v_reusejp_1610_;
}
else
{
lean_object* v_reuseFailAlloc_1612_; 
v_reuseFailAlloc_1612_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1612_, 0, v_a_1606_);
v___x_1611_ = v_reuseFailAlloc_1612_;
goto v_reusejp_1610_;
}
v_reusejp_1610_:
{
return v___x_1611_;
}
}
}
else
{
lean_object* v_a_1614_; lean_object* v___x_1616_; uint8_t v_isShared_1617_; uint8_t v_isSharedCheck_1636_; 
v_a_1614_ = lean_ctor_get(v___x_1605_, 0);
v_isSharedCheck_1636_ = !lean_is_exclusive(v___x_1605_);
if (v_isSharedCheck_1636_ == 0)
{
v___x_1616_ = v___x_1605_;
v_isShared_1617_ = v_isSharedCheck_1636_;
goto v_resetjp_1615_;
}
else
{
lean_inc(v_a_1614_);
lean_dec(v___x_1605_);
v___x_1616_ = lean_box(0);
v_isShared_1617_ = v_isSharedCheck_1636_;
goto v_resetjp_1615_;
}
v_resetjp_1615_:
{
lean_object* v_fst_1618_; lean_object* v_snd_1619_; lean_object* v___x_1621_; uint8_t v_isShared_1622_; uint8_t v_isSharedCheck_1635_; 
v_fst_1618_ = lean_ctor_get(v_a_1614_, 0);
v_snd_1619_ = lean_ctor_get(v_a_1614_, 1);
v_isSharedCheck_1635_ = !lean_is_exclusive(v_a_1614_);
if (v_isSharedCheck_1635_ == 0)
{
v___x_1621_ = v_a_1614_;
v_isShared_1622_ = v_isSharedCheck_1635_;
goto v_resetjp_1620_;
}
else
{
lean_inc(v_snd_1619_);
lean_inc(v_fst_1618_);
lean_dec(v_a_1614_);
v___x_1621_ = lean_box(0);
v_isShared_1622_ = v_isSharedCheck_1635_;
goto v_resetjp_1620_;
}
v_resetjp_1620_:
{
lean_object* v___y_1624_; 
if (lean_obj_tag(v_fst_1618_) == 0)
{
lean_object* v___x_1631_; 
v___x_1631_ = lean_box(0);
v___y_1624_ = v___x_1631_;
goto v___jp_1623_;
}
else
{
lean_object* v_val_1632_; lean_object* v___x_1633_; lean_object* v___x_1634_; 
v_val_1632_ = lean_ctor_get(v_fst_1618_, 0);
lean_inc(v_val_1632_);
lean_dec_ref_known(v_fst_1618_, 1);
v___x_1633_ = lean_box(0);
v___x_1634_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1634_, 0, v_val_1632_);
lean_ctor_set(v___x_1634_, 1, v___x_1633_);
v___y_1624_ = v___x_1634_;
goto v___jp_1623_;
}
v___jp_1623_:
{
lean_object* v___x_1626_; 
if (v_isShared_1622_ == 0)
{
lean_ctor_set(v___x_1621_, 0, v___y_1624_);
v___x_1626_ = v___x_1621_;
goto v_reusejp_1625_;
}
else
{
lean_object* v_reuseFailAlloc_1630_; 
v_reuseFailAlloc_1630_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1630_, 0, v___y_1624_);
lean_ctor_set(v_reuseFailAlloc_1630_, 1, v_snd_1619_);
v___x_1626_ = v_reuseFailAlloc_1630_;
goto v_reusejp_1625_;
}
v_reusejp_1625_:
{
lean_object* v___x_1628_; 
if (v_isShared_1617_ == 0)
{
lean_ctor_set(v___x_1616_, 0, v___x_1626_);
v___x_1628_ = v___x_1616_;
goto v_reusejp_1627_;
}
else
{
lean_object* v_reuseFailAlloc_1629_; 
v_reuseFailAlloc_1629_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1629_, 0, v___x_1626_);
v___x_1628_ = v_reuseFailAlloc_1629_;
goto v_reusejp_1627_;
}
v_reusejp_1627_:
{
return v___x_1628_;
}
}
}
}
}
}
}
}
v___jp_1253_:
{
lean_object* v___x_1255_; lean_object* v___x_1256_; 
v___x_1255_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1255_, 0, v___y_1254_);
lean_ctor_set(v___x_1255_, 1, v_a_1252_);
v___x_1256_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1256_, 0, v___x_1255_);
return v___x_1256_;
}
v___jp_1257_:
{
lean_object* v___x_1259_; lean_object* v___x_1260_; 
v___x_1259_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1259_, 0, v___y_1258_);
lean_ctor_set(v___x_1259_, 1, v_a_1252_);
v___x_1260_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1260_, 0, v___x_1259_);
return v___x_1260_;
}
v___jp_1261_:
{
lean_object* v___x_1263_; lean_object* v___x_1264_; 
v___x_1263_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1263_, 0, v___y_1262_);
lean_ctor_set(v___x_1263_, 1, v_a_1252_);
v___x_1264_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1264_, 0, v___x_1263_);
return v___x_1264_;
}
v___jp_1265_:
{
lean_object* v___x_1267_; lean_object* v___x_1268_; 
v___x_1267_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1267_, 0, v___y_1266_);
lean_ctor_set(v___x_1267_, 1, v_a_1252_);
v___x_1268_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1268_, 0, v___x_1267_);
return v___x_1268_;
}
v___jp_1269_:
{
lean_object* v___x_1271_; lean_object* v___x_1272_; 
v___x_1271_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1271_, 0, v___y_1270_);
lean_ctor_set(v___x_1271_, 1, v_a_1252_);
v___x_1272_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1272_, 0, v___x_1271_);
return v___x_1272_;
}
v___jp_1273_:
{
lean_object* v___x_1275_; lean_object* v___x_1276_; 
v___x_1275_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1275_, 0, v___y_1274_);
lean_ctor_set(v___x_1275_, 1, v_a_1252_);
v___x_1276_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1276_, 0, v___x_1275_);
return v___x_1276_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Env_var___boxed(lean_object* v_env_1637_, lean_object* v_x_1638_, lean_object* v_a_1639_){
_start:
{
uint8_t v_x_5622__boxed_1640_; lean_object* v_res_1641_; 
v_x_5622__boxed_1640_ = lean_unbox(v_x_1638_);
v_res_1641_ = lp_TensorEngine_TensorEngine_Rules_Env_var(v_env_1637_, v_x_5622__boxed_1640_, v_a_1639_);
return v_res_1641_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Env_attr(lean_object* v_env_1642_, uint8_t v_x_1643_){
_start:
{
switch(v_x_1643_)
{
case 0:
{
lean_object* v_op_1644_; lean_object* v_positions_1645_; 
v_op_1644_ = lean_ctor_get(v_env_1642_, 0);
v_positions_1645_ = lean_ctor_get(v_op_1644_, 5);
if (lean_obj_tag(v_positions_1645_) == 0)
{
lean_object* v___x_1646_; 
v___x_1646_ = lean_box(0);
return v___x_1646_;
}
else
{
lean_object* v_val_1647_; lean_object* v___x_1648_; lean_object* v___x_1649_; 
v_val_1647_ = lean_ctor_get(v_positions_1645_, 0);
v___x_1648_ = lean_box(0);
lean_inc(v_val_1647_);
v___x_1649_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1649_, 0, v_val_1647_);
lean_ctor_set(v___x_1649_, 1, v___x_1648_);
return v___x_1649_;
}
}
case 1:
{
lean_object* v_op_1650_; lean_object* v_actionPositions_1651_; 
v_op_1650_ = lean_ctor_get(v_env_1642_, 0);
v_actionPositions_1651_ = lean_ctor_get(v_op_1650_, 7);
if (lean_obj_tag(v_actionPositions_1651_) == 0)
{
lean_object* v___x_1652_; 
v___x_1652_ = lean_box(0);
return v___x_1652_;
}
else
{
lean_object* v_val_1653_; lean_object* v___x_1654_; lean_object* v___x_1655_; 
v_val_1653_ = lean_ctor_get(v_actionPositions_1651_, 0);
v___x_1654_ = lean_box(0);
lean_inc(v_val_1653_);
v___x_1655_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1655_, 0, v_val_1653_);
lean_ctor_set(v___x_1655_, 1, v___x_1654_);
return v___x_1655_;
}
}
case 2:
{
lean_object* v_op_1656_; lean_object* v_backwardActionPositions_1657_; 
v_op_1656_ = lean_ctor_get(v_env_1642_, 0);
v_backwardActionPositions_1657_ = lean_ctor_get(v_op_1656_, 8);
if (lean_obj_tag(v_backwardActionPositions_1657_) == 0)
{
lean_object* v___x_1658_; 
v___x_1658_ = lean_box(0);
return v___x_1658_;
}
else
{
lean_object* v_val_1659_; lean_object* v___x_1660_; lean_object* v___x_1661_; 
v_val_1659_ = lean_ctor_get(v_backwardActionPositions_1657_, 0);
v___x_1660_ = lean_box(0);
lean_inc(v_val_1659_);
v___x_1661_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1661_, 0, v_val_1659_);
lean_ctor_set(v___x_1661_, 1, v___x_1660_);
return v___x_1661_;
}
}
case 3:
{
lean_object* v_op_1662_; lean_object* v_depth_1663_; 
v_op_1662_ = lean_ctor_get(v_env_1642_, 0);
v_depth_1663_ = lean_ctor_get(v_op_1662_, 15);
if (lean_obj_tag(v_depth_1663_) == 0)
{
lean_object* v___x_1664_; 
v___x_1664_ = lean_box(0);
return v___x_1664_;
}
else
{
lean_object* v_val_1665_; lean_object* v___x_1666_; lean_object* v___x_1667_; 
v_val_1665_ = lean_ctor_get(v_depth_1663_, 0);
v___x_1666_ = lean_box(0);
lean_inc(v_val_1665_);
v___x_1667_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1667_, 0, v_val_1665_);
lean_ctor_set(v___x_1667_, 1, v___x_1666_);
return v___x_1667_;
}
}
case 4:
{
lean_object* v_op_1668_; lean_object* v_support_1669_; 
v_op_1668_ = lean_ctor_get(v_env_1642_, 0);
v_support_1669_ = lean_ctor_get(v_op_1668_, 21);
if (lean_obj_tag(v_support_1669_) == 0)
{
lean_object* v___x_1670_; 
v___x_1670_ = lean_box(0);
return v___x_1670_;
}
else
{
lean_object* v_val_1671_; lean_object* v___x_1672_; lean_object* v___x_1673_; 
v_val_1671_ = lean_ctor_get(v_support_1669_, 0);
v___x_1672_ = lean_box(0);
lean_inc(v_val_1671_);
v___x_1673_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1673_, 0, v_val_1671_);
lean_ctor_set(v___x_1673_, 1, v___x_1672_);
return v___x_1673_;
}
}
case 5:
{
lean_object* v_op_1674_; lean_object* v_keys_1675_; 
v_op_1674_ = lean_ctor_get(v_env_1642_, 0);
v_keys_1675_ = lean_ctor_get(v_op_1674_, 11);
if (lean_obj_tag(v_keys_1675_) == 0)
{
lean_object* v___x_1676_; 
v___x_1676_ = lean_box(0);
return v___x_1676_;
}
else
{
lean_object* v_val_1677_; lean_object* v___x_1678_; lean_object* v___x_1679_; 
v_val_1677_ = lean_ctor_get(v_keys_1675_, 0);
v___x_1678_ = lean_box(0);
lean_inc(v_val_1677_);
v___x_1679_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1679_, 0, v_val_1677_);
lean_ctor_set(v___x_1679_, 1, v___x_1678_);
return v___x_1679_;
}
}
default: 
{
lean_object* v_op_1680_; lean_object* v_size_1681_; 
v_op_1680_ = lean_ctor_get(v_env_1642_, 0);
v_size_1681_ = lean_ctor_get(v_op_1680_, 12);
if (lean_obj_tag(v_size_1681_) == 0)
{
lean_object* v___x_1682_; 
v___x_1682_ = lean_box(0);
return v___x_1682_;
}
else
{
lean_object* v_val_1683_; lean_object* v___x_1684_; lean_object* v___x_1685_; 
v_val_1683_ = lean_ctor_get(v_size_1681_, 0);
v___x_1684_ = lean_box(0);
lean_inc(v_val_1683_);
v___x_1685_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1685_, 0, v_val_1683_);
lean_ctor_set(v___x_1685_, 1, v___x_1684_);
return v___x_1685_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Env_attr___boxed(lean_object* v_env_1686_, lean_object* v_x_1687_){
_start:
{
uint8_t v_x_130__boxed_1688_; lean_object* v_res_1689_; 
v_x_130__boxed_1688_ = lean_unbox(v_x_1687_);
v_res_1689_ = lp_TensorEngine_TensorEngine_Rules_Env_attr(v_env_1686_, v_x_130__boxed_1688_);
lean_dec_ref(v_env_1686_);
return v_res_1689_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Env_str(lean_object* v_env_1690_, lean_object* v_x_1691_, lean_object* v_a_1692_){
_start:
{
if (lean_obj_tag(v_x_1691_) == 0)
{
uint8_t v_v_1693_; 
v_v_1693_ = lean_ctor_get_uint8(v_x_1691_, 0);
lean_dec_ref_known(v_x_1691_, 0);
switch(v_v_1693_)
{
case 0:
{
lean_object* v_ctx_1694_; lean_object* v_op_1695_; lean_object* v_assumptions_1696_; lean_object* v___x_1697_; 
v_ctx_1694_ = lean_ctor_get(v_env_1690_, 5);
lean_inc_ref(v_ctx_1694_);
v_op_1695_ = lean_ctor_get(v_env_1690_, 0);
lean_inc_ref(v_op_1695_);
lean_dec_ref(v_env_1690_);
v_assumptions_1696_ = lean_ctor_get(v_ctx_1694_, 0);
lean_inc_ref(v_assumptions_1696_);
lean_dec_ref(v_ctx_1694_);
v___x_1697_ = lp_TensorEngine_TensorEngine_Rules_structureOf(v_op_1695_, v_assumptions_1696_, v_a_1692_);
return v___x_1697_;
}
case 1:
{
lean_object* v_ctx_1698_; lean_object* v_op_1699_; lean_object* v_assumptions_1700_; lean_object* v_channel_1701_; lean_object* v___x_1702_; lean_object* v___x_1703_; lean_object* v___x_1704_; 
v_ctx_1698_ = lean_ctor_get(v_env_1690_, 5);
lean_inc_ref(v_ctx_1698_);
v_op_1699_ = lean_ctor_get(v_env_1690_, 0);
lean_inc_ref(v_op_1699_);
lean_dec_ref(v_env_1690_);
v_assumptions_1700_ = lean_ctor_get(v_ctx_1698_, 0);
lean_inc_ref(v_assumptions_1700_);
v_channel_1701_ = lean_ctor_get(v_ctx_1698_, 1);
lean_inc_ref(v_channel_1701_);
lean_dec_ref(v_ctx_1698_);
v___x_1702_ = lp_TensorEngine_TensorEngine_Rules_opDepthCoherencePolicy(v_op_1699_, v_assumptions_1700_, v_channel_1701_);
lean_dec_ref(v_channel_1701_);
lean_dec_ref(v_assumptions_1700_);
lean_dec_ref(v_op_1699_);
v___x_1703_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1703_, 0, v___x_1702_);
lean_ctor_set(v___x_1703_, 1, v_a_1692_);
v___x_1704_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1704_, 0, v___x_1703_);
return v___x_1704_;
}
case 2:
{
lean_object* v_ctx_1705_; lean_object* v_assumptions_1706_; lean_object* v_gradientScale_1707_; lean_object* v___x_1708_; lean_object* v___x_1709_; 
v_ctx_1705_ = lean_ctor_get(v_env_1690_, 5);
lean_inc_ref(v_ctx_1705_);
lean_dec_ref(v_env_1690_);
v_assumptions_1706_ = lean_ctor_get(v_ctx_1705_, 0);
lean_inc_ref(v_assumptions_1706_);
lean_dec_ref(v_ctx_1705_);
v_gradientScale_1707_ = lean_ctor_get(v_assumptions_1706_, 4);
lean_inc_ref(v_gradientScale_1707_);
lean_dec_ref(v_assumptions_1706_);
v___x_1708_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1708_, 0, v_gradientScale_1707_);
lean_ctor_set(v___x_1708_, 1, v_a_1692_);
v___x_1709_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1709_, 0, v___x_1708_);
return v___x_1709_;
}
case 3:
{
lean_object* v_ctx_1710_; lean_object* v_channel_1711_; lean_object* v___x_1712_; lean_object* v___x_1713_; 
v_ctx_1710_ = lean_ctor_get(v_env_1690_, 5);
lean_inc_ref(v_ctx_1710_);
lean_dec_ref(v_env_1690_);
v_channel_1711_ = lean_ctor_get(v_ctx_1710_, 1);
lean_inc_ref(v_channel_1711_);
lean_dec_ref(v_ctx_1710_);
v___x_1712_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1712_, 0, v_channel_1711_);
lean_ctor_set(v___x_1712_, 1, v_a_1692_);
v___x_1713_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1713_, 0, v___x_1712_);
return v___x_1713_;
}
case 4:
{
lean_object* v_op_1714_; lean_object* v_fn_1715_; lean_object* v___x_1716_; lean_object* v___x_1717_; 
v_op_1714_ = lean_ctor_get(v_env_1690_, 0);
lean_inc_ref(v_op_1714_);
lean_dec_ref(v_env_1690_);
v_fn_1715_ = lean_ctor_get(v_op_1714_, 1);
lean_inc_ref(v_fn_1715_);
lean_dec_ref(v_op_1714_);
v___x_1716_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1716_, 0, v_fn_1715_);
lean_ctor_set(v___x_1716_, 1, v_a_1692_);
v___x_1717_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1717_, 0, v___x_1716_);
return v___x_1717_;
}
default: 
{
lean_object* v_op_1718_; lean_object* v_normKind_1719_; lean_object* v___x_1720_; lean_object* v___x_1721_; 
v_op_1718_ = lean_ctor_get(v_env_1690_, 0);
lean_inc_ref(v_op_1718_);
lean_dec_ref(v_env_1690_);
v_normKind_1719_ = lean_ctor_get(v_op_1718_, 9);
lean_inc_ref(v_normKind_1719_);
lean_dec_ref(v_op_1718_);
v___x_1720_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1720_, 0, v_normKind_1719_);
lean_ctor_set(v___x_1720_, 1, v_a_1692_);
v___x_1721_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1721_, 0, v___x_1720_);
return v___x_1721_;
}
}
}
else
{
lean_object* v_s_1722_; lean_object* v___x_1724_; uint8_t v_isShared_1725_; uint8_t v_isSharedCheck_1730_; 
lean_dec_ref(v_env_1690_);
v_s_1722_ = lean_ctor_get(v_x_1691_, 0);
v_isSharedCheck_1730_ = !lean_is_exclusive(v_x_1691_);
if (v_isSharedCheck_1730_ == 0)
{
v___x_1724_ = v_x_1691_;
v_isShared_1725_ = v_isSharedCheck_1730_;
goto v_resetjp_1723_;
}
else
{
lean_inc(v_s_1722_);
lean_dec(v_x_1691_);
v___x_1724_ = lean_box(0);
v_isShared_1725_ = v_isSharedCheck_1730_;
goto v_resetjp_1723_;
}
v_resetjp_1723_:
{
lean_object* v___x_1726_; lean_object* v___x_1728_; 
v___x_1726_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1726_, 0, v_s_1722_);
lean_ctor_set(v___x_1726_, 1, v_a_1692_);
if (v_isShared_1725_ == 0)
{
lean_ctor_set(v___x_1724_, 0, v___x_1726_);
v___x_1728_ = v___x_1724_;
goto v_reusejp_1727_;
}
else
{
lean_object* v_reuseFailAlloc_1729_; 
v_reuseFailAlloc_1729_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1729_, 0, v___x_1726_);
v___x_1728_ = v_reuseFailAlloc_1729_;
goto v_reusejp_1727_;
}
v_reusejp_1727_:
{
return v___x_1728_;
}
}
}
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_Env_flag(lean_object* v_env_1731_, uint8_t v_x_1732_){
_start:
{
switch(v_x_1732_)
{
case 0:
{
lean_object* v_p_1733_; 
v_p_1733_ = lean_ctor_get(v_env_1731_, 4);
if (lean_obj_tag(v_p_1733_) == 0)
{
uint8_t v___x_1734_; 
v___x_1734_ = 0;
return v___x_1734_;
}
else
{
uint8_t v___x_1735_; 
v___x_1735_ = 1;
return v___x_1735_;
}
}
case 1:
{
lean_object* v_ctx_1736_; lean_object* v_op_1737_; lean_object* v_assumptions_1738_; uint8_t v___x_1739_; 
v_ctx_1736_ = lean_ctor_get(v_env_1731_, 5);
v_op_1737_ = lean_ctor_get(v_env_1731_, 0);
v_assumptions_1738_ = lean_ctor_get(v_ctx_1736_, 0);
v___x_1739_ = lp_TensorEngine_TensorEngine_Rules_initCoherent(v_op_1737_, v_assumptions_1738_);
return v___x_1739_;
}
case 2:
{
lean_object* v_ctx_1740_; lean_object* v_assumptions_1741_; lean_object* v_op_1742_; lean_object* v_depthTied_1743_; lean_object* v_outputName_1744_; uint8_t v___x_1745_; 
v_ctx_1740_ = lean_ctor_get(v_env_1731_, 5);
v_assumptions_1741_ = lean_ctor_get(v_ctx_1740_, 0);
v_op_1742_ = lean_ctor_get(v_env_1731_, 0);
v_depthTied_1743_ = lean_ctor_get(v_assumptions_1741_, 9);
v_outputName_1744_ = lean_ctor_get(v_op_1742_, 27);
v___x_1745_ = lp_TensorEngine_List_elem___at___00TensorEngine_Rules_opDepthCoherencePolicy_spec__0(v_outputName_1744_, v_depthTied_1743_);
return v___x_1745_;
}
case 3:
{
lean_object* v_op_1746_; uint8_t v_selects_1747_; 
v_op_1746_ = lean_ctor_get(v_env_1731_, 0);
v_selects_1747_ = lean_ctor_get_uint8(v_op_1746_, sizeof(void*)*37 + 5);
return v_selects_1747_;
}
case 4:
{
lean_object* v_op_1748_; uint8_t v_transpose_1749_; 
v_op_1748_ = lean_ctor_get(v_env_1731_, 0);
v_transpose_1749_ = lean_ctor_get_uint8(v_op_1748_, sizeof(void*)*37);
return v_transpose_1749_;
}
case 5:
{
lean_object* v_op_1750_; uint8_t v_normalized_1751_; 
v_op_1750_ = lean_ctor_get(v_env_1731_, 0);
v_normalized_1751_ = lean_ctor_get_uint8(v_op_1750_, sizeof(void*)*37 + 2);
return v_normalized_1751_;
}
case 6:
{
lean_object* v_op_1752_; uint8_t v_batched_1753_; 
v_op_1752_ = lean_ctor_get(v_env_1731_, 0);
v_batched_1753_ = lean_ctor_get_uint8(v_op_1752_, sizeof(void*)*37 + 1);
return v_batched_1753_;
}
case 7:
{
lean_object* v_ctx_1754_; lean_object* v_op_1755_; lean_object* v_assumptions_1756_; lean_object* v_outputName_1757_; uint8_t v___x_1758_; 
v_ctx_1754_ = lean_ctor_get(v_env_1731_, 5);
v_op_1755_ = lean_ctor_get(v_env_1731_, 0);
v_assumptions_1756_ = lean_ctor_get(v_ctx_1754_, 0);
v_outputName_1757_ = lean_ctor_get(v_op_1755_, 27);
v___x_1758_ = lp_TensorEngine_TensorEngine_Rules_copyCommonAt(v_assumptions_1756_, v_outputName_1757_);
return v___x_1758_;
}
default: 
{
lean_object* v_op_1759_; uint8_t v_insertsConstant_1760_; 
v_op_1759_ = lean_ctor_get(v_env_1731_, 0);
v_insertsConstant_1760_ = lean_ctor_get_uint8(v_op_1759_, sizeof(void*)*37 + 8);
return v_insertsConstant_1760_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Env_flag___boxed(lean_object* v_env_1761_, lean_object* v_x_1762_){
_start:
{
uint8_t v_x_113__boxed_1763_; uint8_t v_res_1764_; lean_object* v_r_1765_; 
v_x_113__boxed_1763_ = lean_unbox(v_x_1762_);
v_res_1764_ = lp_TensorEngine_TensorEngine_Rules_Env_flag(v_env_1761_, v_x_113__boxed_1763_);
lean_dec_ref(v_env_1761_);
v_r_1765_ = lean_box(v_res_1764_);
return v_r_1765_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_combinations_spec__0(lean_object* v_fst_1766_, lean_object* v_t_1767_, lean_object* v_a_1768_, lean_object* v_a_1769_){
_start:
{
if (lean_obj_tag(v_a_1768_) == 0)
{
lean_object* v___x_1770_; 
lean_dec(v_t_1767_);
lean_dec_ref(v_fst_1766_);
v___x_1770_ = l_List_reverse___redArg(v_a_1769_);
return v___x_1770_;
}
else
{
lean_object* v_head_1771_; lean_object* v_tail_1772_; lean_object* v___x_1774_; uint8_t v_isShared_1775_; uint8_t v_isSharedCheck_1782_; 
v_head_1771_ = lean_ctor_get(v_a_1768_, 0);
v_tail_1772_ = lean_ctor_get(v_a_1768_, 1);
v_isSharedCheck_1782_ = !lean_is_exclusive(v_a_1768_);
if (v_isSharedCheck_1782_ == 0)
{
v___x_1774_ = v_a_1768_;
v_isShared_1775_ = v_isSharedCheck_1782_;
goto v_resetjp_1773_;
}
else
{
lean_inc(v_tail_1772_);
lean_inc(v_head_1771_);
lean_dec(v_a_1768_);
v___x_1774_ = lean_box(0);
v_isShared_1775_ = v_isSharedCheck_1782_;
goto v_resetjp_1773_;
}
v_resetjp_1773_:
{
lean_object* v___x_1776_; lean_object* v___x_1778_; 
lean_inc(v_t_1767_);
lean_inc_ref(v_fst_1766_);
v___x_1776_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1776_, 0, v_fst_1766_);
lean_ctor_set(v___x_1776_, 1, v_t_1767_);
if (v_isShared_1775_ == 0)
{
lean_ctor_set(v___x_1774_, 1, v_head_1771_);
lean_ctor_set(v___x_1774_, 0, v___x_1776_);
v___x_1778_ = v___x_1774_;
goto v_reusejp_1777_;
}
else
{
lean_object* v_reuseFailAlloc_1781_; 
v_reuseFailAlloc_1781_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1781_, 0, v___x_1776_);
lean_ctor_set(v_reuseFailAlloc_1781_, 1, v_head_1771_);
v___x_1778_ = v_reuseFailAlloc_1781_;
goto v_reusejp_1777_;
}
v_reusejp_1777_:
{
lean_object* v___x_1779_; 
v___x_1779_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1779_, 0, v___x_1778_);
lean_ctor_set(v___x_1779_, 1, v_a_1769_);
v_a_1768_ = v_tail_1772_;
v_a_1769_ = v___x_1779_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_combinations(lean_object* v_x_1787_){
_start:
{
if (lean_obj_tag(v_x_1787_) == 0)
{
lean_object* v___x_1788_; 
v___x_1788_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_combinations___closed__0));
return v___x_1788_;
}
else
{
lean_object* v_head_1789_; lean_object* v_snd_1790_; 
v_head_1789_ = lean_ctor_get(v_x_1787_, 0);
v_snd_1790_ = lean_ctor_get(v_head_1789_, 1);
if (lean_obj_tag(v_snd_1790_) == 0)
{
lean_object* v_tail_1791_; 
v_tail_1791_ = lean_ctor_get(v_x_1787_, 1);
lean_inc(v_tail_1791_);
lean_dec_ref_known(v_x_1787_, 2);
v_x_1787_ = v_tail_1791_;
goto _start;
}
else
{
lean_object* v_tail_1793_; lean_object* v_fst_1794_; lean_object* v___x_1795_; lean_object* v___x_1796_; 
lean_inc(v_snd_1790_);
lean_inc(v_head_1789_);
v_tail_1793_ = lean_ctor_get(v_x_1787_, 1);
lean_inc(v_tail_1793_);
lean_dec_ref_known(v_x_1787_, 2);
v_fst_1794_ = lean_ctor_get(v_head_1789_, 0);
lean_inc(v_fst_1794_);
lean_dec(v_head_1789_);
v___x_1795_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_combinations___closed__1));
v___x_1796_ = lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Rules_combinations_spec__1(v_fst_1794_, v_tail_1793_, v_snd_1790_, v___x_1795_);
return v___x_1796_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00__private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Rules_combinations_spec__1_spec__1(lean_object* v_tail_1797_, lean_object* v_fst_1798_, lean_object* v_a_1799_, lean_object* v_a_1800_){
_start:
{
if (lean_obj_tag(v_a_1799_) == 0)
{
lean_object* v___x_1801_; 
lean_dec_ref(v_fst_1798_);
lean_dec(v_tail_1797_);
v___x_1801_ = lean_array_to_list(v_a_1800_);
return v___x_1801_;
}
else
{
lean_object* v_head_1802_; lean_object* v_tail_1803_; lean_object* v___x_1804_; lean_object* v___x_1805_; lean_object* v___x_1806_; lean_object* v___x_1807_; 
v_head_1802_ = lean_ctor_get(v_a_1799_, 0);
lean_inc(v_head_1802_);
v_tail_1803_ = lean_ctor_get(v_a_1799_, 1);
lean_inc(v_tail_1803_);
lean_dec_ref_known(v_a_1799_, 2);
lean_inc(v_tail_1797_);
v___x_1804_ = lp_TensorEngine_TensorEngine_Rules_combinations(v_tail_1797_);
v___x_1805_ = lean_box(0);
lean_inc_ref(v_fst_1798_);
v___x_1806_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_combinations_spec__0(v_fst_1798_, v_head_1802_, v___x_1804_, v___x_1805_);
v___x_1807_ = l_List_foldl___at___00Array_appendList_spec__0___redArg(v_a_1800_, v___x_1806_);
v_a_1799_ = v_tail_1803_;
v_a_1800_ = v___x_1807_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Rules_combinations_spec__1(lean_object* v_fst_1809_, lean_object* v_tail_1810_, lean_object* v_a_1811_, lean_object* v_a_1812_){
_start:
{
if (lean_obj_tag(v_a_1811_) == 0)
{
lean_object* v___x_1813_; 
lean_dec(v_tail_1810_);
lean_dec_ref(v_fst_1809_);
v___x_1813_ = lean_array_to_list(v_a_1812_);
return v___x_1813_;
}
else
{
lean_object* v_head_1814_; lean_object* v_tail_1815_; lean_object* v___x_1816_; lean_object* v___x_1817_; lean_object* v___x_1818_; lean_object* v___x_1819_; lean_object* v___x_1820_; 
v_head_1814_ = lean_ctor_get(v_a_1811_, 0);
lean_inc(v_head_1814_);
v_tail_1815_ = lean_ctor_get(v_a_1811_, 1);
lean_inc(v_tail_1815_);
lean_dec_ref_known(v_a_1811_, 2);
lean_inc(v_tail_1810_);
v___x_1816_ = lp_TensorEngine_TensorEngine_Rules_combinations(v_tail_1810_);
v___x_1817_ = lean_box(0);
lean_inc_ref(v_fst_1809_);
v___x_1818_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_combinations_spec__0(v_fst_1809_, v_head_1814_, v___x_1816_, v___x_1817_);
v___x_1819_ = l_List_foldl___at___00Array_appendList_spec__0___redArg(v_a_1812_, v___x_1818_);
v___x_1820_ = lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00__private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Rules_combinations_spec__1_spec__1(v_tail_1810_, v_fst_1809_, v_tail_1815_, v___x_1819_);
return v___x_1820_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_claimTerms_spec__0(lean_object* v_a_1821_, lean_object* v_a_1822_){
_start:
{
if (lean_obj_tag(v_a_1821_) == 0)
{
lean_object* v___x_1823_; 
v___x_1823_ = l_List_reverse___redArg(v_a_1822_);
return v___x_1823_;
}
else
{
lean_object* v_head_1824_; lean_object* v_tail_1825_; lean_object* v___x_1827_; uint8_t v_isShared_1828_; uint8_t v_isSharedCheck_1843_; 
v_head_1824_ = lean_ctor_get(v_a_1821_, 0);
v_tail_1825_ = lean_ctor_get(v_a_1821_, 1);
v_isSharedCheck_1843_ = !lean_is_exclusive(v_a_1821_);
if (v_isSharedCheck_1843_ == 0)
{
v___x_1827_ = v_a_1821_;
v_isShared_1828_ = v_isSharedCheck_1843_;
goto v_resetjp_1826_;
}
else
{
lean_inc(v_tail_1825_);
lean_inc(v_head_1824_);
lean_dec(v_a_1821_);
v___x_1827_ = lean_box(0);
v_isShared_1828_ = v_isSharedCheck_1843_;
goto v_resetjp_1826_;
}
v_resetjp_1826_:
{
lean_object* v_fst_1829_; lean_object* v_snd_1830_; lean_object* v___x_1832_; uint8_t v_isShared_1833_; uint8_t v_isSharedCheck_1842_; 
v_fst_1829_ = lean_ctor_get(v_head_1824_, 0);
v_snd_1830_ = lean_ctor_get(v_head_1824_, 1);
v_isSharedCheck_1842_ = !lean_is_exclusive(v_head_1824_);
if (v_isSharedCheck_1842_ == 0)
{
v___x_1832_ = v_head_1824_;
v_isShared_1833_ = v_isSharedCheck_1842_;
goto v_resetjp_1831_;
}
else
{
lean_inc(v_snd_1830_);
lean_inc(v_fst_1829_);
lean_dec(v_head_1824_);
v___x_1832_ = lean_box(0);
v_isShared_1833_ = v_isSharedCheck_1842_;
goto v_resetjp_1831_;
}
v_resetjp_1831_:
{
lean_object* v___x_1834_; lean_object* v___x_1836_; 
v___x_1834_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1834_, 0, v_snd_1830_);
if (v_isShared_1833_ == 0)
{
lean_ctor_set(v___x_1832_, 1, v___x_1834_);
v___x_1836_ = v___x_1832_;
goto v_reusejp_1835_;
}
else
{
lean_object* v_reuseFailAlloc_1841_; 
v_reuseFailAlloc_1841_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1841_, 0, v_fst_1829_);
lean_ctor_set(v_reuseFailAlloc_1841_, 1, v___x_1834_);
v___x_1836_ = v_reuseFailAlloc_1841_;
goto v_reusejp_1835_;
}
v_reusejp_1835_:
{
lean_object* v___x_1838_; 
if (v_isShared_1828_ == 0)
{
lean_ctor_set(v___x_1827_, 1, v_a_1822_);
lean_ctor_set(v___x_1827_, 0, v___x_1836_);
v___x_1838_ = v___x_1827_;
goto v_reusejp_1837_;
}
else
{
lean_object* v_reuseFailAlloc_1840_; 
v_reuseFailAlloc_1840_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1840_, 0, v___x_1836_);
lean_ctor_set(v_reuseFailAlloc_1840_, 1, v_a_1822_);
v___x_1838_ = v_reuseFailAlloc_1840_;
goto v_reusejp_1837_;
}
v_reusejp_1837_:
{
v_a_1821_ = v_tail_1825_;
v_a_1822_ = v___x_1838_;
goto _start;
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldlM___at___00TensorEngine_Rules_claimTerms_spec__1(uint8_t v_present_1844_, lean_object* v_c_1845_, lean_object* v_x_1846_, lean_object* v_x_1847_, lean_object* v___y_1848_){
_start:
{
if (lean_obj_tag(v_x_1847_) == 0)
{
lean_object* v___x_1849_; lean_object* v___x_1850_; 
lean_dec_ref(v_c_1845_);
v___x_1849_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1849_, 0, v_x_1846_);
lean_ctor_set(v___x_1849_, 1, v___y_1848_);
v___x_1850_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1850_, 0, v___x_1849_);
return v___x_1850_;
}
else
{
lean_object* v_head_1851_; lean_object* v_tail_1852_; lean_object* v___y_1854_; lean_object* v_ts_1860_; lean_object* v___y_1861_; 
v_head_1851_ = lean_ctor_get(v_x_1847_, 0);
lean_inc(v_head_1851_);
v_tail_1852_ = lean_ctor_get(v_x_1847_, 1);
lean_inc(v_tail_1852_);
lean_dec_ref_known(v_x_1847_, 2);
if (v_present_1844_ == 0)
{
lean_object* v___x_1864_; 
lean_inc_ref(v_c_1845_);
v___x_1864_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v_c_1845_, v_head_1851_, v___y_1848_);
lean_dec(v_head_1851_);
if (lean_obj_tag(v___x_1864_) == 0)
{
lean_dec(v_x_1846_);
v___y_1854_ = v___x_1864_;
goto v___jp_1853_;
}
else
{
lean_object* v_a_1865_; lean_object* v_fst_1866_; lean_object* v_snd_1867_; 
v_a_1865_ = lean_ctor_get(v___x_1864_, 0);
lean_inc(v_a_1865_);
lean_dec_ref_known(v___x_1864_, 1);
v_fst_1866_ = lean_ctor_get(v_a_1865_, 0);
lean_inc(v_fst_1866_);
v_snd_1867_ = lean_ctor_get(v_a_1865_, 1);
lean_inc(v_snd_1867_);
lean_dec(v_a_1865_);
v_ts_1860_ = v_fst_1866_;
v___y_1861_ = v_snd_1867_;
goto v___jp_1859_;
}
}
else
{
lean_object* v___x_1868_; lean_object* v___x_1869_; lean_object* v___x_1870_; 
v___x_1868_ = lean_box(0);
v___x_1869_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_claimTerms_spec__0(v_head_1851_, v___x_1868_);
lean_inc_ref(v_c_1845_);
v___x_1870_ = lp_TensorEngine_TensorEngine_Rules_Claim_present(v_c_1845_, v___x_1869_, v___y_1848_);
if (lean_obj_tag(v___x_1870_) == 0)
{
lean_dec(v_x_1846_);
v___y_1854_ = v___x_1870_;
goto v___jp_1853_;
}
else
{
lean_object* v_a_1871_; lean_object* v_fst_1872_; lean_object* v_snd_1873_; 
v_a_1871_ = lean_ctor_get(v___x_1870_, 0);
lean_inc(v_a_1871_);
lean_dec_ref_known(v___x_1870_, 1);
v_fst_1872_ = lean_ctor_get(v_a_1871_, 0);
lean_inc(v_fst_1872_);
v_snd_1873_ = lean_ctor_get(v_a_1871_, 1);
lean_inc(v_snd_1873_);
lean_dec(v_a_1871_);
v_ts_1860_ = v_fst_1872_;
v___y_1861_ = v_snd_1873_;
goto v___jp_1859_;
}
}
v___jp_1853_:
{
if (lean_obj_tag(v___y_1854_) == 0)
{
lean_dec(v_tail_1852_);
lean_dec_ref(v_c_1845_);
return v___y_1854_;
}
else
{
lean_object* v_a_1855_; lean_object* v_fst_1856_; lean_object* v_snd_1857_; 
v_a_1855_ = lean_ctor_get(v___y_1854_, 0);
lean_inc(v_a_1855_);
lean_dec_ref_known(v___y_1854_, 1);
v_fst_1856_ = lean_ctor_get(v_a_1855_, 0);
lean_inc(v_fst_1856_);
v_snd_1857_ = lean_ctor_get(v_a_1855_, 1);
lean_inc(v_snd_1857_);
lean_dec(v_a_1855_);
v_x_1846_ = v_fst_1856_;
v_x_1847_ = v_tail_1852_;
v___y_1848_ = v_snd_1857_;
goto _start;
}
}
v___jp_1859_:
{
lean_object* v___x_1862_; 
v___x_1862_ = l_List_appendTR___redArg(v_x_1846_, v_ts_1860_);
v_x_1846_ = v___x_1862_;
v_x_1847_ = v_tail_1852_;
v___y_1848_ = v___y_1861_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldlM___at___00TensorEngine_Rules_claimTerms_spec__1___boxed(lean_object* v_present_1874_, lean_object* v_c_1875_, lean_object* v_x_1876_, lean_object* v_x_1877_, lean_object* v___y_1878_){
_start:
{
uint8_t v_present_boxed_1879_; lean_object* v_res_1880_; 
v_present_boxed_1879_ = lean_unbox(v_present_1874_);
v_res_1880_ = lp_TensorEngine_List_foldlM___at___00TensorEngine_Rules_claimTerms_spec__1(v_present_boxed_1879_, v_c_1875_, v_x_1876_, v_x_1877_, v___y_1878_);
return v_res_1880_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_claimTerms(lean_object* v_c_1881_, lean_object* v_args_1882_, uint8_t v_present_1883_, lean_object* v_a_1884_){
_start:
{
lean_object* v___x_1885_; lean_object* v___x_1886_; lean_object* v___x_1887_; 
v___x_1885_ = lean_box(0);
v___x_1886_ = lp_TensorEngine_TensorEngine_Rules_combinations(v_args_1882_);
v___x_1887_ = lp_TensorEngine_List_foldlM___at___00TensorEngine_Rules_claimTerms_spec__1(v_present_1883_, v_c_1881_, v___x_1885_, v___x_1886_, v_a_1884_);
return v___x_1887_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_claimTerms___boxed(lean_object* v_c_1888_, lean_object* v_args_1889_, lean_object* v_present_1890_, lean_object* v_a_1891_){
_start:
{
uint8_t v_present_boxed_1892_; lean_object* v_res_1893_; 
v_present_boxed_1892_ = lean_unbox(v_present_1890_);
v_res_1893_ = lp_TensorEngine_TensorEngine_Rules_claimTerms(v_c_1888_, v_args_1889_, v_present_boxed_1892_, v_a_1891_);
return v_res_1893_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_requireAll(lean_object* v_x_1894_, lean_object* v_a_1895_){
_start:
{
if (lean_obj_tag(v_x_1894_) == 0)
{
lean_object* v___x_1896_; lean_object* v___x_1897_; lean_object* v___x_1898_; 
v___x_1896_ = lean_box(0);
v___x_1897_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1897_, 0, v___x_1896_);
lean_ctor_set(v___x_1897_, 1, v_a_1895_);
v___x_1898_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1898_, 0, v___x_1897_);
return v___x_1898_;
}
else
{
lean_object* v_head_1899_; lean_object* v_tail_1900_; lean_object* v___x_1901_; lean_object* v___x_1902_; lean_object* v_a_1903_; lean_object* v_snd_1904_; 
v_head_1899_ = lean_ctor_get(v_x_1894_, 0);
lean_inc(v_head_1899_);
v_tail_1900_ = lean_ctor_get(v_x_1894_, 1);
lean_inc(v_tail_1900_);
lean_dec_ref_known(v_x_1894_, 2);
v___x_1901_ = lean_box(0);
v___x_1902_ = lp_TensorEngine_TensorEngine_Rules_requireLe(v_head_1899_, v___x_1901_, v_a_1895_);
v_a_1903_ = lean_ctor_get(v___x_1902_, 0);
lean_inc(v_a_1903_);
lean_dec_ref(v___x_1902_);
v_snd_1904_ = lean_ctor_get(v_a_1903_, 1);
lean_inc(v_snd_1904_);
lean_dec(v_a_1903_);
v_x_1894_ = v_tail_1900_;
v_a_1895_ = v_snd_1904_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_emitAll(lean_object* v_channel_1906_, lean_object* v_x_1907_, lean_object* v_a_1908_){
_start:
{
if (lean_obj_tag(v_x_1907_) == 0)
{
lean_object* v___x_1909_; lean_object* v___x_1910_; lean_object* v___x_1911_; 
lean_dec_ref(v_channel_1906_);
v___x_1909_ = lean_box(0);
v___x_1910_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1910_, 0, v___x_1909_);
lean_ctor_set(v___x_1910_, 1, v_a_1908_);
v___x_1911_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1911_, 0, v___x_1910_);
return v___x_1911_;
}
else
{
lean_object* v_head_1912_; lean_object* v_tail_1913_; lean_object* v___x_1914_; lean_object* v_a_1915_; lean_object* v_snd_1916_; 
v_head_1912_ = lean_ctor_get(v_x_1907_, 0);
lean_inc(v_head_1912_);
v_tail_1913_ = lean_ctor_get(v_x_1907_, 1);
lean_inc(v_tail_1913_);
lean_dec_ref_known(v_x_1907_, 2);
lean_inc_ref(v_channel_1906_);
v___x_1914_ = lp_TensorEngine_TensorEngine_Rules_emit(v_channel_1906_, v_head_1912_, v_a_1908_);
v_a_1915_ = lean_ctor_get(v___x_1914_, 0);
lean_inc(v_a_1915_);
lean_dec_ref(v___x_1914_);
v_snd_1916_ = lean_ctor_get(v_a_1915_, 1);
lean_inc(v_snd_1916_);
lean_dec(v_a_1915_);
v_x_1907_ = v_tail_1913_;
v_a_1908_ = v_snd_1916_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Env_atExact(lean_object* v_env_1918_){
_start:
{
lean_object* v_ctx_1919_; lean_object* v_exact_1920_; 
v_ctx_1919_ = lean_ctor_get(v_env_1918_, 5);
v_exact_1920_ = lean_ctor_get(v_ctx_1919_, 3);
if (lean_obj_tag(v_exact_1920_) == 1)
{
lean_object* v_xs_1921_; 
v_xs_1921_ = lean_ctor_get(v_env_1918_, 1);
lean_inc(v_xs_1921_);
if (lean_obj_tag(v_xs_1921_) == 1)
{
lean_object* v_op_1922_; lean_object* v_dxs_1923_; lean_object* v_g_1924_; lean_object* v_p_1925_; lean_object* v_bound_1926_; lean_object* v___x_1928_; uint8_t v_isShared_1929_; uint8_t v_isSharedCheck_1943_; 
lean_inc_ref(v_ctx_1919_);
v_op_1922_ = lean_ctor_get(v_env_1918_, 0);
v_dxs_1923_ = lean_ctor_get(v_env_1918_, 2);
v_g_1924_ = lean_ctor_get(v_env_1918_, 3);
v_p_1925_ = lean_ctor_get(v_env_1918_, 4);
v_bound_1926_ = lean_ctor_get(v_env_1918_, 6);
v_isSharedCheck_1943_ = !lean_is_exclusive(v_env_1918_);
if (v_isSharedCheck_1943_ == 0)
{
lean_object* v_unused_1944_; lean_object* v_unused_1945_; 
v_unused_1944_ = lean_ctor_get(v_env_1918_, 5);
lean_dec(v_unused_1944_);
v_unused_1945_ = lean_ctor_get(v_env_1918_, 1);
lean_dec(v_unused_1945_);
v___x_1928_ = v_env_1918_;
v_isShared_1929_ = v_isSharedCheck_1943_;
goto v_resetjp_1927_;
}
else
{
lean_inc(v_bound_1926_);
lean_inc(v_p_1925_);
lean_inc(v_g_1924_);
lean_inc(v_dxs_1923_);
lean_inc(v_op_1922_);
lean_dec(v_env_1918_);
v___x_1928_ = lean_box(0);
v_isShared_1929_ = v_isSharedCheck_1943_;
goto v_resetjp_1927_;
}
v_resetjp_1927_:
{
lean_object* v_val_1930_; lean_object* v_tail_1931_; lean_object* v___x_1933_; uint8_t v_isShared_1934_; uint8_t v_isSharedCheck_1941_; 
v_val_1930_ = lean_ctor_get(v_exact_1920_, 0);
v_tail_1931_ = lean_ctor_get(v_xs_1921_, 1);
v_isSharedCheck_1941_ = !lean_is_exclusive(v_xs_1921_);
if (v_isSharedCheck_1941_ == 0)
{
lean_object* v_unused_1942_; 
v_unused_1942_ = lean_ctor_get(v_xs_1921_, 0);
lean_dec(v_unused_1942_);
v___x_1933_ = v_xs_1921_;
v_isShared_1934_ = v_isSharedCheck_1941_;
goto v_resetjp_1932_;
}
else
{
lean_inc(v_tail_1931_);
lean_dec(v_xs_1921_);
v___x_1933_ = lean_box(0);
v_isShared_1934_ = v_isSharedCheck_1941_;
goto v_resetjp_1932_;
}
v_resetjp_1932_:
{
lean_object* v___x_1936_; 
lean_inc(v_val_1930_);
if (v_isShared_1934_ == 0)
{
lean_ctor_set(v___x_1933_, 0, v_val_1930_);
v___x_1936_ = v___x_1933_;
goto v_reusejp_1935_;
}
else
{
lean_object* v_reuseFailAlloc_1940_; 
v_reuseFailAlloc_1940_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1940_, 0, v_val_1930_);
lean_ctor_set(v_reuseFailAlloc_1940_, 1, v_tail_1931_);
v___x_1936_ = v_reuseFailAlloc_1940_;
goto v_reusejp_1935_;
}
v_reusejp_1935_:
{
lean_object* v___x_1938_; 
if (v_isShared_1929_ == 0)
{
lean_ctor_set(v___x_1928_, 1, v___x_1936_);
v___x_1938_ = v___x_1928_;
goto v_reusejp_1937_;
}
else
{
lean_object* v_reuseFailAlloc_1939_; 
v_reuseFailAlloc_1939_ = lean_alloc_ctor(0, 7, 0);
lean_ctor_set(v_reuseFailAlloc_1939_, 0, v_op_1922_);
lean_ctor_set(v_reuseFailAlloc_1939_, 1, v___x_1936_);
lean_ctor_set(v_reuseFailAlloc_1939_, 2, v_dxs_1923_);
lean_ctor_set(v_reuseFailAlloc_1939_, 3, v_g_1924_);
lean_ctor_set(v_reuseFailAlloc_1939_, 4, v_p_1925_);
lean_ctor_set(v_reuseFailAlloc_1939_, 5, v_ctx_1919_);
lean_ctor_set(v_reuseFailAlloc_1939_, 6, v_bound_1926_);
v___x_1938_ = v_reuseFailAlloc_1939_;
goto v_reusejp_1937_;
}
v_reusejp_1937_:
{
return v___x_1938_;
}
}
}
}
}
else
{
lean_dec(v_xs_1921_);
return v_env_1918_;
}
}
else
{
return v_env_1918_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_eval_spec__2(lean_object* v_fst_1946_, lean_object* v_a_1947_, lean_object* v_a_1948_){
_start:
{
if (lean_obj_tag(v_a_1947_) == 0)
{
lean_object* v___x_1949_; 
lean_dec(v_fst_1946_);
v___x_1949_ = l_List_reverse___redArg(v_a_1948_);
return v___x_1949_;
}
else
{
lean_object* v_head_1950_; lean_object* v_tail_1951_; lean_object* v___x_1953_; uint8_t v_isShared_1954_; uint8_t v_isSharedCheck_1960_; 
v_head_1950_ = lean_ctor_get(v_a_1947_, 0);
v_tail_1951_ = lean_ctor_get(v_a_1947_, 1);
v_isSharedCheck_1960_ = !lean_is_exclusive(v_a_1947_);
if (v_isSharedCheck_1960_ == 0)
{
v___x_1953_ = v_a_1947_;
v_isShared_1954_ = v_isSharedCheck_1960_;
goto v_resetjp_1952_;
}
else
{
lean_inc(v_tail_1951_);
lean_inc(v_head_1950_);
lean_dec(v_a_1947_);
v___x_1953_ = lean_box(0);
v_isShared_1954_ = v_isSharedCheck_1960_;
goto v_resetjp_1952_;
}
v_resetjp_1952_:
{
lean_object* v___x_1955_; lean_object* v___x_1957_; 
lean_inc(v_fst_1946_);
v___x_1955_ = lp_TensorEngine_TensorEngine_Rules_Exp_sub(v_head_1950_, v_fst_1946_);
if (v_isShared_1954_ == 0)
{
lean_ctor_set(v___x_1953_, 1, v_a_1948_);
lean_ctor_set(v___x_1953_, 0, v___x_1955_);
v___x_1957_ = v___x_1953_;
goto v_reusejp_1956_;
}
else
{
lean_object* v_reuseFailAlloc_1959_; 
v_reuseFailAlloc_1959_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1959_, 0, v___x_1955_);
lean_ctor_set(v_reuseFailAlloc_1959_, 1, v_a_1948_);
v___x_1957_ = v_reuseFailAlloc_1959_;
goto v_reusejp_1956_;
}
v_reusejp_1956_:
{
v_a_1947_ = v_tail_1951_;
v_a_1948_ = v___x_1957_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_eval_spec__3(lean_object* v_fst_1961_, lean_object* v_a_1962_, lean_object* v_a_1963_){
_start:
{
if (lean_obj_tag(v_a_1962_) == 0)
{
lean_object* v___x_1964_; 
lean_dec_ref(v_fst_1961_);
v___x_1964_ = l_List_reverse___redArg(v_a_1963_);
return v___x_1964_;
}
else
{
lean_object* v_head_1965_; lean_object* v_tail_1966_; lean_object* v___x_1968_; uint8_t v_isShared_1969_; uint8_t v_isSharedCheck_1975_; 
v_head_1965_ = lean_ctor_get(v_a_1962_, 0);
v_tail_1966_ = lean_ctor_get(v_a_1962_, 1);
v_isSharedCheck_1975_ = !lean_is_exclusive(v_a_1962_);
if (v_isSharedCheck_1975_ == 0)
{
v___x_1968_ = v_a_1962_;
v_isShared_1969_ = v_isSharedCheck_1975_;
goto v_resetjp_1967_;
}
else
{
lean_inc(v_tail_1966_);
lean_inc(v_head_1965_);
lean_dec(v_a_1962_);
v___x_1968_ = lean_box(0);
v_isShared_1969_ = v_isSharedCheck_1975_;
goto v_resetjp_1967_;
}
v_resetjp_1967_:
{
lean_object* v___x_1970_; lean_object* v___x_1972_; 
lean_inc_ref(v_fst_1961_);
v___x_1970_ = lp_TensorEngine_TensorEngine_Rules_Exp_smul(v_fst_1961_, v_head_1965_);
if (v_isShared_1969_ == 0)
{
lean_ctor_set(v___x_1968_, 1, v_a_1963_);
lean_ctor_set(v___x_1968_, 0, v___x_1970_);
v___x_1972_ = v___x_1968_;
goto v_reusejp_1971_;
}
else
{
lean_object* v_reuseFailAlloc_1974_; 
v_reuseFailAlloc_1974_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1974_, 0, v___x_1970_);
lean_ctor_set(v_reuseFailAlloc_1974_, 1, v_a_1963_);
v___x_1972_ = v_reuseFailAlloc_1974_;
goto v_reusejp_1971_;
}
v_reusejp_1971_:
{
v_a_1962_ = v_tail_1966_;
v_a_1963_ = v___x_1972_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_eval_spec__4(lean_object* v_name_1976_, lean_object* v_x_1977_){
_start:
{
if (lean_obj_tag(v_x_1977_) == 0)
{
lean_object* v___x_1978_; 
v___x_1978_ = lean_box(0);
return v___x_1978_;
}
else
{
lean_object* v_head_1979_; lean_object* v_tail_1980_; lean_object* v_fst_1981_; uint8_t v___x_1982_; 
v_head_1979_ = lean_ctor_get(v_x_1977_, 0);
v_tail_1980_ = lean_ctor_get(v_x_1977_, 1);
v_fst_1981_ = lean_ctor_get(v_head_1979_, 0);
v___x_1982_ = lean_string_dec_eq(v_fst_1981_, v_name_1976_);
if (v___x_1982_ == 0)
{
v_x_1977_ = v_tail_1980_;
goto _start;
}
else
{
lean_object* v___x_1984_; 
lean_inc(v_head_1979_);
v___x_1984_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1984_, 0, v_head_1979_);
return v___x_1984_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_eval_spec__4___boxed(lean_object* v_name_1985_, lean_object* v_x_1986_){
_start:
{
lean_object* v_res_1987_; 
v_res_1987_ = lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_eval_spec__4(v_name_1985_, v_x_1986_);
lean_dec(v_x_1986_);
lean_dec_ref(v_name_1985_);
return v_res_1987_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_eval_spec__0(lean_object* v_x_1988_, lean_object* v_a_1989_, lean_object* v_a_1990_){
_start:
{
if (lean_obj_tag(v_a_1989_) == 0)
{
lean_object* v___x_1991_; 
lean_dec(v_x_1988_);
v___x_1991_ = l_List_reverse___redArg(v_a_1990_);
return v___x_1991_;
}
else
{
lean_object* v_head_1992_; lean_object* v_tail_1993_; lean_object* v___x_1995_; uint8_t v_isShared_1996_; uint8_t v_isSharedCheck_2002_; 
v_head_1992_ = lean_ctor_get(v_a_1989_, 0);
v_tail_1993_ = lean_ctor_get(v_a_1989_, 1);
v_isSharedCheck_2002_ = !lean_is_exclusive(v_a_1989_);
if (v_isSharedCheck_2002_ == 0)
{
v___x_1995_ = v_a_1989_;
v_isShared_1996_ = v_isSharedCheck_2002_;
goto v_resetjp_1994_;
}
else
{
lean_inc(v_tail_1993_);
lean_inc(v_head_1992_);
lean_dec(v_a_1989_);
v___x_1995_ = lean_box(0);
v_isShared_1996_ = v_isSharedCheck_2002_;
goto v_resetjp_1994_;
}
v_resetjp_1994_:
{
lean_object* v___x_1997_; lean_object* v___x_1999_; 
lean_inc(v_x_1988_);
v___x_1997_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_x_1988_, v_head_1992_);
if (v_isShared_1996_ == 0)
{
lean_ctor_set(v___x_1995_, 1, v_a_1990_);
lean_ctor_set(v___x_1995_, 0, v___x_1997_);
v___x_1999_ = v___x_1995_;
goto v_reusejp_1998_;
}
else
{
lean_object* v_reuseFailAlloc_2001_; 
v_reuseFailAlloc_2001_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2001_, 0, v___x_1997_);
lean_ctor_set(v_reuseFailAlloc_2001_, 1, v_a_1990_);
v___x_1999_ = v_reuseFailAlloc_2001_;
goto v_reusejp_1998_;
}
v_reusejp_1998_:
{
v_a_1989_ = v_tail_1993_;
v_a_1990_ = v___x_1999_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Rules_eval_spec__1(lean_object* v_fst_2003_, lean_object* v_a_2004_, lean_object* v_a_2005_){
_start:
{
if (lean_obj_tag(v_a_2004_) == 0)
{
lean_object* v___x_2006_; 
lean_dec(v_fst_2003_);
v___x_2006_ = lean_array_to_list(v_a_2005_);
return v___x_2006_;
}
else
{
lean_object* v_head_2007_; lean_object* v_tail_2008_; lean_object* v___x_2009_; lean_object* v___x_2010_; lean_object* v___x_2011_; 
v_head_2007_ = lean_ctor_get(v_a_2004_, 0);
lean_inc(v_head_2007_);
v_tail_2008_ = lean_ctor_get(v_a_2004_, 1);
lean_inc(v_tail_2008_);
lean_dec_ref_known(v_a_2004_, 2);
v___x_2009_ = lean_box(0);
lean_inc(v_fst_2003_);
v___x_2010_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_eval_spec__0(v_head_2007_, v_fst_2003_, v___x_2009_);
v___x_2011_ = l_List_foldl___at___00Array_appendList_spec__0___redArg(v_a_2005_, v___x_2010_);
v_a_2004_ = v_tail_2008_;
v_a_2005_ = v___x_2011_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_evalArgs(lean_object* v_env_2021_, lean_object* v_x_2022_, lean_object* v_a_2023_){
_start:
{
if (lean_obj_tag(v_x_2022_) == 0)
{
lean_object* v___x_2024_; lean_object* v___x_2025_; lean_object* v___x_2026_; 
lean_dec_ref(v_env_2021_);
v___x_2024_ = lean_box(0);
v___x_2025_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2025_, 0, v___x_2024_);
lean_ctor_set(v___x_2025_, 1, v_a_2023_);
v___x_2026_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_2026_, 0, v___x_2025_);
return v___x_2026_;
}
else
{
lean_object* v_name_2027_; lean_object* v_e_2028_; lean_object* v_rest_2029_; lean_object* v___x_2030_; 
v_name_2027_ = lean_ctor_get(v_x_2022_, 0);
lean_inc_ref(v_name_2027_);
v_e_2028_ = lean_ctor_get(v_x_2022_, 1);
lean_inc(v_e_2028_);
v_rest_2029_ = lean_ctor_get(v_x_2022_, 2);
lean_inc(v_rest_2029_);
lean_dec_ref_known(v_x_2022_, 3);
lean_inc_ref(v_env_2021_);
v___x_2030_ = lp_TensorEngine_TensorEngine_Rules_eval(v_env_2021_, v_e_2028_, v_a_2023_);
if (lean_obj_tag(v___x_2030_) == 0)
{
lean_object* v_a_2031_; lean_object* v___x_2033_; uint8_t v_isShared_2034_; uint8_t v_isSharedCheck_2038_; 
lean_dec(v_rest_2029_);
lean_dec_ref(v_name_2027_);
lean_dec_ref(v_env_2021_);
v_a_2031_ = lean_ctor_get(v___x_2030_, 0);
v_isSharedCheck_2038_ = !lean_is_exclusive(v___x_2030_);
if (v_isSharedCheck_2038_ == 0)
{
v___x_2033_ = v___x_2030_;
v_isShared_2034_ = v_isSharedCheck_2038_;
goto v_resetjp_2032_;
}
else
{
lean_inc(v_a_2031_);
lean_dec(v___x_2030_);
v___x_2033_ = lean_box(0);
v_isShared_2034_ = v_isSharedCheck_2038_;
goto v_resetjp_2032_;
}
v_resetjp_2032_:
{
lean_object* v___x_2036_; 
if (v_isShared_2034_ == 0)
{
v___x_2036_ = v___x_2033_;
goto v_reusejp_2035_;
}
else
{
lean_object* v_reuseFailAlloc_2037_; 
v_reuseFailAlloc_2037_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2037_, 0, v_a_2031_);
v___x_2036_ = v_reuseFailAlloc_2037_;
goto v_reusejp_2035_;
}
v_reusejp_2035_:
{
return v___x_2036_;
}
}
}
else
{
lean_object* v_a_2039_; lean_object* v_fst_2040_; lean_object* v_snd_2041_; lean_object* v___x_2043_; uint8_t v_isShared_2044_; uint8_t v_isSharedCheck_2067_; 
v_a_2039_ = lean_ctor_get(v___x_2030_, 0);
lean_inc(v_a_2039_);
lean_dec_ref_known(v___x_2030_, 1);
v_fst_2040_ = lean_ctor_get(v_a_2039_, 0);
v_snd_2041_ = lean_ctor_get(v_a_2039_, 1);
v_isSharedCheck_2067_ = !lean_is_exclusive(v_a_2039_);
if (v_isSharedCheck_2067_ == 0)
{
v___x_2043_ = v_a_2039_;
v_isShared_2044_ = v_isSharedCheck_2067_;
goto v_resetjp_2042_;
}
else
{
lean_inc(v_snd_2041_);
lean_inc(v_fst_2040_);
lean_dec(v_a_2039_);
v___x_2043_ = lean_box(0);
v_isShared_2044_ = v_isSharedCheck_2067_;
goto v_resetjp_2042_;
}
v_resetjp_2042_:
{
lean_object* v___x_2045_; 
v___x_2045_ = lp_TensorEngine_TensorEngine_Rules_evalArgs(v_env_2021_, v_rest_2029_, v_snd_2041_);
if (lean_obj_tag(v___x_2045_) == 0)
{
lean_del_object(v___x_2043_);
lean_dec(v_fst_2040_);
lean_dec_ref(v_name_2027_);
return v___x_2045_;
}
else
{
lean_object* v_a_2046_; lean_object* v___x_2048_; uint8_t v_isShared_2049_; uint8_t v_isSharedCheck_2066_; 
v_a_2046_ = lean_ctor_get(v___x_2045_, 0);
v_isSharedCheck_2066_ = !lean_is_exclusive(v___x_2045_);
if (v_isSharedCheck_2066_ == 0)
{
v___x_2048_ = v___x_2045_;
v_isShared_2049_ = v_isSharedCheck_2066_;
goto v_resetjp_2047_;
}
else
{
lean_inc(v_a_2046_);
lean_dec(v___x_2045_);
v___x_2048_ = lean_box(0);
v_isShared_2049_ = v_isSharedCheck_2066_;
goto v_resetjp_2047_;
}
v_resetjp_2047_:
{
lean_object* v_fst_2050_; lean_object* v_snd_2051_; lean_object* v___x_2053_; uint8_t v_isShared_2054_; uint8_t v_isSharedCheck_2065_; 
v_fst_2050_ = lean_ctor_get(v_a_2046_, 0);
v_snd_2051_ = lean_ctor_get(v_a_2046_, 1);
v_isSharedCheck_2065_ = !lean_is_exclusive(v_a_2046_);
if (v_isSharedCheck_2065_ == 0)
{
v___x_2053_ = v_a_2046_;
v_isShared_2054_ = v_isSharedCheck_2065_;
goto v_resetjp_2052_;
}
else
{
lean_inc(v_snd_2051_);
lean_inc(v_fst_2050_);
lean_dec(v_a_2046_);
v___x_2053_ = lean_box(0);
v_isShared_2054_ = v_isSharedCheck_2065_;
goto v_resetjp_2052_;
}
v_resetjp_2052_:
{
lean_object* v___x_2056_; 
if (v_isShared_2054_ == 0)
{
lean_ctor_set(v___x_2053_, 1, v_fst_2040_);
lean_ctor_set(v___x_2053_, 0, v_name_2027_);
v___x_2056_ = v___x_2053_;
goto v_reusejp_2055_;
}
else
{
lean_object* v_reuseFailAlloc_2064_; 
v_reuseFailAlloc_2064_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2064_, 0, v_name_2027_);
lean_ctor_set(v_reuseFailAlloc_2064_, 1, v_fst_2040_);
v___x_2056_ = v_reuseFailAlloc_2064_;
goto v_reusejp_2055_;
}
v_reusejp_2055_:
{
lean_object* v___x_2057_; lean_object* v___x_2059_; 
v___x_2057_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2057_, 0, v___x_2056_);
lean_ctor_set(v___x_2057_, 1, v_fst_2050_);
if (v_isShared_2044_ == 0)
{
lean_ctor_set(v___x_2043_, 1, v_snd_2051_);
lean_ctor_set(v___x_2043_, 0, v___x_2057_);
v___x_2059_ = v___x_2043_;
goto v_reusejp_2058_;
}
else
{
lean_object* v_reuseFailAlloc_2063_; 
v_reuseFailAlloc_2063_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2063_, 0, v___x_2057_);
lean_ctor_set(v_reuseFailAlloc_2063_, 1, v_snd_2051_);
v___x_2059_ = v_reuseFailAlloc_2063_;
goto v_reusejp_2058_;
}
v_reusejp_2058_:
{
lean_object* v___x_2061_; 
if (v_isShared_2049_ == 0)
{
lean_ctor_set(v___x_2048_, 0, v___x_2059_);
v___x_2061_ = v___x_2048_;
goto v_reusejp_2060_;
}
else
{
lean_object* v_reuseFailAlloc_2062_; 
v_reuseFailAlloc_2062_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2062_, 0, v___x_2059_);
v___x_2061_ = v_reuseFailAlloc_2062_;
goto v_reusejp_2060_;
}
v_reusejp_2060_:
{
return v___x_2061_;
}
}
}
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_holds(lean_object* v_env_2071_, lean_object* v_x_2072_, lean_object* v_a_2073_){
_start:
{
switch(lean_obj_tag(v_x_2072_))
{
case 0:
{
lean_object* v_e_2074_; lean_object* v___x_2075_; 
v_e_2074_ = lean_ctor_get(v_x_2072_, 0);
lean_inc(v_e_2074_);
lean_dec_ref_known(v_x_2072_, 1);
v___x_2075_ = lp_TensorEngine_TensorEngine_Rules_eval(v_env_2071_, v_e_2074_, v_a_2073_);
if (lean_obj_tag(v___x_2075_) == 0)
{
lean_object* v_a_2076_; lean_object* v___x_2078_; uint8_t v_isShared_2079_; uint8_t v_isSharedCheck_2083_; 
v_a_2076_ = lean_ctor_get(v___x_2075_, 0);
v_isSharedCheck_2083_ = !lean_is_exclusive(v___x_2075_);
if (v_isSharedCheck_2083_ == 0)
{
v___x_2078_ = v___x_2075_;
v_isShared_2079_ = v_isSharedCheck_2083_;
goto v_resetjp_2077_;
}
else
{
lean_inc(v_a_2076_);
lean_dec(v___x_2075_);
v___x_2078_ = lean_box(0);
v_isShared_2079_ = v_isSharedCheck_2083_;
goto v_resetjp_2077_;
}
v_resetjp_2077_:
{
lean_object* v___x_2081_; 
if (v_isShared_2079_ == 0)
{
v___x_2081_ = v___x_2078_;
goto v_reusejp_2080_;
}
else
{
lean_object* v_reuseFailAlloc_2082_; 
v_reuseFailAlloc_2082_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2082_, 0, v_a_2076_);
v___x_2081_ = v_reuseFailAlloc_2082_;
goto v_reusejp_2080_;
}
v_reusejp_2080_:
{
return v___x_2081_;
}
}
}
else
{
lean_object* v_a_2084_; lean_object* v___x_2086_; uint8_t v_isShared_2087_; uint8_t v_isSharedCheck_2102_; 
v_a_2084_ = lean_ctor_get(v___x_2075_, 0);
v_isSharedCheck_2102_ = !lean_is_exclusive(v___x_2075_);
if (v_isSharedCheck_2102_ == 0)
{
v___x_2086_ = v___x_2075_;
v_isShared_2087_ = v_isSharedCheck_2102_;
goto v_resetjp_2085_;
}
else
{
lean_inc(v_a_2084_);
lean_dec(v___x_2075_);
v___x_2086_ = lean_box(0);
v_isShared_2087_ = v_isSharedCheck_2102_;
goto v_resetjp_2085_;
}
v_resetjp_2085_:
{
lean_object* v_fst_2088_; lean_object* v_snd_2089_; lean_object* v___x_2091_; uint8_t v_isShared_2092_; uint8_t v_isSharedCheck_2101_; 
v_fst_2088_ = lean_ctor_get(v_a_2084_, 0);
v_snd_2089_ = lean_ctor_get(v_a_2084_, 1);
v_isSharedCheck_2101_ = !lean_is_exclusive(v_a_2084_);
if (v_isSharedCheck_2101_ == 0)
{
v___x_2091_ = v_a_2084_;
v_isShared_2092_ = v_isSharedCheck_2101_;
goto v_resetjp_2090_;
}
else
{
lean_inc(v_snd_2089_);
lean_inc(v_fst_2088_);
lean_dec(v_a_2084_);
v___x_2091_ = lean_box(0);
v_isShared_2092_ = v_isSharedCheck_2101_;
goto v_resetjp_2090_;
}
v_resetjp_2090_:
{
uint8_t v___x_2093_; lean_object* v___x_2094_; lean_object* v___x_2096_; 
v___x_2093_ = l_List_isEmpty___redArg(v_fst_2088_);
lean_dec(v_fst_2088_);
v___x_2094_ = lean_box(v___x_2093_);
if (v_isShared_2092_ == 0)
{
lean_ctor_set(v___x_2091_, 0, v___x_2094_);
v___x_2096_ = v___x_2091_;
goto v_reusejp_2095_;
}
else
{
lean_object* v_reuseFailAlloc_2100_; 
v_reuseFailAlloc_2100_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2100_, 0, v___x_2094_);
lean_ctor_set(v_reuseFailAlloc_2100_, 1, v_snd_2089_);
v___x_2096_ = v_reuseFailAlloc_2100_;
goto v_reusejp_2095_;
}
v_reusejp_2095_:
{
lean_object* v___x_2098_; 
if (v_isShared_2087_ == 0)
{
lean_ctor_set(v___x_2086_, 0, v___x_2096_);
v___x_2098_ = v___x_2086_;
goto v_reusejp_2097_;
}
else
{
lean_object* v_reuseFailAlloc_2099_; 
v_reuseFailAlloc_2099_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2099_, 0, v___x_2096_);
v___x_2098_ = v_reuseFailAlloc_2099_;
goto v_reusejp_2097_;
}
v_reusejp_2097_:
{
return v___x_2098_;
}
}
}
}
}
}
case 1:
{
uint8_t v_f_2103_; uint8_t v___x_2104_; lean_object* v___x_2105_; lean_object* v___x_2106_; lean_object* v___x_2107_; 
v_f_2103_ = lean_ctor_get_uint8(v_x_2072_, 0);
lean_dec_ref_known(v_x_2072_, 0);
v___x_2104_ = lp_TensorEngine_TensorEngine_Rules_Env_flag(v_env_2071_, v_f_2103_);
lean_dec_ref(v_env_2071_);
v___x_2105_ = lean_box(v___x_2104_);
v___x_2106_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2106_, 0, v___x_2105_);
lean_ctor_set(v___x_2106_, 1, v_a_2073_);
v___x_2107_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_2107_, 0, v___x_2106_);
return v___x_2107_;
}
case 2:
{
lean_object* v_s_2108_; lean_object* v_values_2109_; lean_object* v___x_2110_; 
v_s_2108_ = lean_ctor_get(v_x_2072_, 0);
lean_inc_ref(v_s_2108_);
v_values_2109_ = lean_ctor_get(v_x_2072_, 1);
lean_inc(v_values_2109_);
lean_dec_ref_known(v_x_2072_, 2);
v___x_2110_ = lp_TensorEngine_TensorEngine_Rules_Env_str(v_env_2071_, v_s_2108_, v_a_2073_);
if (lean_obj_tag(v___x_2110_) == 0)
{
lean_object* v_a_2111_; lean_object* v___x_2113_; uint8_t v_isShared_2114_; uint8_t v_isSharedCheck_2118_; 
lean_dec(v_values_2109_);
v_a_2111_ = lean_ctor_get(v___x_2110_, 0);
v_isSharedCheck_2118_ = !lean_is_exclusive(v___x_2110_);
if (v_isSharedCheck_2118_ == 0)
{
v___x_2113_ = v___x_2110_;
v_isShared_2114_ = v_isSharedCheck_2118_;
goto v_resetjp_2112_;
}
else
{
lean_inc(v_a_2111_);
lean_dec(v___x_2110_);
v___x_2113_ = lean_box(0);
v_isShared_2114_ = v_isSharedCheck_2118_;
goto v_resetjp_2112_;
}
v_resetjp_2112_:
{
lean_object* v___x_2116_; 
if (v_isShared_2114_ == 0)
{
v___x_2116_ = v___x_2113_;
goto v_reusejp_2115_;
}
else
{
lean_object* v_reuseFailAlloc_2117_; 
v_reuseFailAlloc_2117_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2117_, 0, v_a_2111_);
v___x_2116_ = v_reuseFailAlloc_2117_;
goto v_reusejp_2115_;
}
v_reusejp_2115_:
{
return v___x_2116_;
}
}
}
else
{
lean_object* v_a_2119_; lean_object* v___x_2121_; uint8_t v_isShared_2122_; uint8_t v_isSharedCheck_2137_; 
v_a_2119_ = lean_ctor_get(v___x_2110_, 0);
v_isSharedCheck_2137_ = !lean_is_exclusive(v___x_2110_);
if (v_isSharedCheck_2137_ == 0)
{
v___x_2121_ = v___x_2110_;
v_isShared_2122_ = v_isSharedCheck_2137_;
goto v_resetjp_2120_;
}
else
{
lean_inc(v_a_2119_);
lean_dec(v___x_2110_);
v___x_2121_ = lean_box(0);
v_isShared_2122_ = v_isSharedCheck_2137_;
goto v_resetjp_2120_;
}
v_resetjp_2120_:
{
lean_object* v_fst_2123_; lean_object* v_snd_2124_; lean_object* v___x_2126_; uint8_t v_isShared_2127_; uint8_t v_isSharedCheck_2136_; 
v_fst_2123_ = lean_ctor_get(v_a_2119_, 0);
v_snd_2124_ = lean_ctor_get(v_a_2119_, 1);
v_isSharedCheck_2136_ = !lean_is_exclusive(v_a_2119_);
if (v_isSharedCheck_2136_ == 0)
{
v___x_2126_ = v_a_2119_;
v_isShared_2127_ = v_isSharedCheck_2136_;
goto v_resetjp_2125_;
}
else
{
lean_inc(v_snd_2124_);
lean_inc(v_fst_2123_);
lean_dec(v_a_2119_);
v___x_2126_ = lean_box(0);
v_isShared_2127_ = v_isSharedCheck_2136_;
goto v_resetjp_2125_;
}
v_resetjp_2125_:
{
uint8_t v___x_2128_; lean_object* v___x_2129_; lean_object* v___x_2131_; 
v___x_2128_ = lp_TensorEngine_List_elem___at___00TensorEngine_Rules_opDepthCoherencePolicy_spec__0(v_fst_2123_, v_values_2109_);
lean_dec(v_values_2109_);
lean_dec(v_fst_2123_);
v___x_2129_ = lean_box(v___x_2128_);
if (v_isShared_2127_ == 0)
{
lean_ctor_set(v___x_2126_, 0, v___x_2129_);
v___x_2131_ = v___x_2126_;
goto v_reusejp_2130_;
}
else
{
lean_object* v_reuseFailAlloc_2135_; 
v_reuseFailAlloc_2135_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2135_, 0, v___x_2129_);
lean_ctor_set(v_reuseFailAlloc_2135_, 1, v_snd_2124_);
v___x_2131_ = v_reuseFailAlloc_2135_;
goto v_reusejp_2130_;
}
v_reusejp_2130_:
{
lean_object* v___x_2133_; 
if (v_isShared_2122_ == 0)
{
lean_ctor_set(v___x_2121_, 0, v___x_2131_);
v___x_2133_ = v___x_2121_;
goto v_reusejp_2132_;
}
else
{
lean_object* v_reuseFailAlloc_2134_; 
v_reuseFailAlloc_2134_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2134_, 0, v___x_2131_);
v___x_2133_ = v_reuseFailAlloc_2134_;
goto v_reusejp_2132_;
}
v_reusejp_2132_:
{
return v___x_2133_;
}
}
}
}
}
}
case 3:
{
lean_object* v_a_2138_; lean_object* v_b_2139_; lean_object* v___x_2140_; 
v_a_2138_ = lean_ctor_get(v_x_2072_, 0);
lean_inc(v_a_2138_);
v_b_2139_ = lean_ctor_get(v_x_2072_, 1);
lean_inc(v_b_2139_);
lean_dec_ref_known(v_x_2072_, 2);
lean_inc_ref(v_env_2071_);
v___x_2140_ = lp_TensorEngine_TensorEngine_Rules_eval(v_env_2071_, v_a_2138_, v_a_2073_);
if (lean_obj_tag(v___x_2140_) == 0)
{
lean_object* v_a_2141_; lean_object* v___x_2143_; uint8_t v_isShared_2144_; uint8_t v_isSharedCheck_2148_; 
lean_dec(v_b_2139_);
lean_dec_ref(v_env_2071_);
v_a_2141_ = lean_ctor_get(v___x_2140_, 0);
v_isSharedCheck_2148_ = !lean_is_exclusive(v___x_2140_);
if (v_isSharedCheck_2148_ == 0)
{
v___x_2143_ = v___x_2140_;
v_isShared_2144_ = v_isSharedCheck_2148_;
goto v_resetjp_2142_;
}
else
{
lean_inc(v_a_2141_);
lean_dec(v___x_2140_);
v___x_2143_ = lean_box(0);
v_isShared_2144_ = v_isSharedCheck_2148_;
goto v_resetjp_2142_;
}
v_resetjp_2142_:
{
lean_object* v___x_2146_; 
if (v_isShared_2144_ == 0)
{
v___x_2146_ = v___x_2143_;
goto v_reusejp_2145_;
}
else
{
lean_object* v_reuseFailAlloc_2147_; 
v_reuseFailAlloc_2147_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2147_, 0, v_a_2141_);
v___x_2146_ = v_reuseFailAlloc_2147_;
goto v_reusejp_2145_;
}
v_reusejp_2145_:
{
return v___x_2146_;
}
}
}
else
{
lean_object* v_a_2149_; lean_object* v_fst_2150_; lean_object* v_snd_2151_; lean_object* v___x_2152_; 
v_a_2149_ = lean_ctor_get(v___x_2140_, 0);
lean_inc(v_a_2149_);
lean_dec_ref_known(v___x_2140_, 1);
v_fst_2150_ = lean_ctor_get(v_a_2149_, 0);
lean_inc(v_fst_2150_);
v_snd_2151_ = lean_ctor_get(v_a_2149_, 1);
lean_inc(v_snd_2151_);
lean_dec(v_a_2149_);
v___x_2152_ = lp_TensorEngine_TensorEngine_Rules_oneTerm(v_fst_2150_, v_snd_2151_);
if (lean_obj_tag(v___x_2152_) == 0)
{
lean_object* v_a_2153_; lean_object* v___x_2155_; uint8_t v_isShared_2156_; uint8_t v_isSharedCheck_2160_; 
lean_dec(v_b_2139_);
lean_dec_ref(v_env_2071_);
v_a_2153_ = lean_ctor_get(v___x_2152_, 0);
v_isSharedCheck_2160_ = !lean_is_exclusive(v___x_2152_);
if (v_isSharedCheck_2160_ == 0)
{
v___x_2155_ = v___x_2152_;
v_isShared_2156_ = v_isSharedCheck_2160_;
goto v_resetjp_2154_;
}
else
{
lean_inc(v_a_2153_);
lean_dec(v___x_2152_);
v___x_2155_ = lean_box(0);
v_isShared_2156_ = v_isSharedCheck_2160_;
goto v_resetjp_2154_;
}
v_resetjp_2154_:
{
lean_object* v___x_2158_; 
if (v_isShared_2156_ == 0)
{
v___x_2158_ = v___x_2155_;
goto v_reusejp_2157_;
}
else
{
lean_object* v_reuseFailAlloc_2159_; 
v_reuseFailAlloc_2159_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2159_, 0, v_a_2153_);
v___x_2158_ = v_reuseFailAlloc_2159_;
goto v_reusejp_2157_;
}
v_reusejp_2157_:
{
return v___x_2158_;
}
}
}
else
{
lean_object* v_a_2161_; lean_object* v_fst_2162_; lean_object* v_snd_2163_; lean_object* v___x_2164_; 
v_a_2161_ = lean_ctor_get(v___x_2152_, 0);
lean_inc(v_a_2161_);
lean_dec_ref_known(v___x_2152_, 1);
v_fst_2162_ = lean_ctor_get(v_a_2161_, 0);
lean_inc(v_fst_2162_);
v_snd_2163_ = lean_ctor_get(v_a_2161_, 1);
lean_inc(v_snd_2163_);
lean_dec(v_a_2161_);
v___x_2164_ = lp_TensorEngine_TensorEngine_Rules_eval(v_env_2071_, v_b_2139_, v_snd_2163_);
if (lean_obj_tag(v___x_2164_) == 0)
{
lean_object* v_a_2165_; lean_object* v___x_2167_; uint8_t v_isShared_2168_; uint8_t v_isSharedCheck_2172_; 
lean_dec(v_fst_2162_);
v_a_2165_ = lean_ctor_get(v___x_2164_, 0);
v_isSharedCheck_2172_ = !lean_is_exclusive(v___x_2164_);
if (v_isSharedCheck_2172_ == 0)
{
v___x_2167_ = v___x_2164_;
v_isShared_2168_ = v_isSharedCheck_2172_;
goto v_resetjp_2166_;
}
else
{
lean_inc(v_a_2165_);
lean_dec(v___x_2164_);
v___x_2167_ = lean_box(0);
v_isShared_2168_ = v_isSharedCheck_2172_;
goto v_resetjp_2166_;
}
v_resetjp_2166_:
{
lean_object* v___x_2170_; 
if (v_isShared_2168_ == 0)
{
v___x_2170_ = v___x_2167_;
goto v_reusejp_2169_;
}
else
{
lean_object* v_reuseFailAlloc_2171_; 
v_reuseFailAlloc_2171_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2171_, 0, v_a_2165_);
v___x_2170_ = v_reuseFailAlloc_2171_;
goto v_reusejp_2169_;
}
v_reusejp_2169_:
{
return v___x_2170_;
}
}
}
else
{
lean_object* v_a_2173_; lean_object* v_fst_2174_; lean_object* v_snd_2175_; lean_object* v___x_2176_; 
v_a_2173_ = lean_ctor_get(v___x_2164_, 0);
lean_inc(v_a_2173_);
lean_dec_ref_known(v___x_2164_, 1);
v_fst_2174_ = lean_ctor_get(v_a_2173_, 0);
lean_inc(v_fst_2174_);
v_snd_2175_ = lean_ctor_get(v_a_2173_, 1);
lean_inc(v_snd_2175_);
lean_dec(v_a_2173_);
v___x_2176_ = lp_TensorEngine_TensorEngine_Rules_oneTerm(v_fst_2174_, v_snd_2175_);
if (lean_obj_tag(v___x_2176_) == 0)
{
lean_object* v_a_2177_; lean_object* v___x_2179_; uint8_t v_isShared_2180_; uint8_t v_isSharedCheck_2184_; 
lean_dec(v_fst_2162_);
v_a_2177_ = lean_ctor_get(v___x_2176_, 0);
v_isSharedCheck_2184_ = !lean_is_exclusive(v___x_2176_);
if (v_isSharedCheck_2184_ == 0)
{
v___x_2179_ = v___x_2176_;
v_isShared_2180_ = v_isSharedCheck_2184_;
goto v_resetjp_2178_;
}
else
{
lean_inc(v_a_2177_);
lean_dec(v___x_2176_);
v___x_2179_ = lean_box(0);
v_isShared_2180_ = v_isSharedCheck_2184_;
goto v_resetjp_2178_;
}
v_resetjp_2178_:
{
lean_object* v___x_2182_; 
if (v_isShared_2180_ == 0)
{
v___x_2182_ = v___x_2179_;
goto v_reusejp_2181_;
}
else
{
lean_object* v_reuseFailAlloc_2183_; 
v_reuseFailAlloc_2183_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2183_, 0, v_a_2177_);
v___x_2182_ = v_reuseFailAlloc_2183_;
goto v_reusejp_2181_;
}
v_reusejp_2181_:
{
return v___x_2182_;
}
}
}
else
{
lean_object* v_a_2185_; lean_object* v___x_2187_; uint8_t v_isShared_2188_; uint8_t v_isSharedCheck_2203_; 
v_a_2185_ = lean_ctor_get(v___x_2176_, 0);
v_isSharedCheck_2203_ = !lean_is_exclusive(v___x_2176_);
if (v_isSharedCheck_2203_ == 0)
{
v___x_2187_ = v___x_2176_;
v_isShared_2188_ = v_isSharedCheck_2203_;
goto v_resetjp_2186_;
}
else
{
lean_inc(v_a_2185_);
lean_dec(v___x_2176_);
v___x_2187_ = lean_box(0);
v_isShared_2188_ = v_isSharedCheck_2203_;
goto v_resetjp_2186_;
}
v_resetjp_2186_:
{
lean_object* v_fst_2189_; lean_object* v_snd_2190_; lean_object* v___x_2192_; uint8_t v_isShared_2193_; uint8_t v_isSharedCheck_2202_; 
v_fst_2189_ = lean_ctor_get(v_a_2185_, 0);
v_snd_2190_ = lean_ctor_get(v_a_2185_, 1);
v_isSharedCheck_2202_ = !lean_is_exclusive(v_a_2185_);
if (v_isSharedCheck_2202_ == 0)
{
v___x_2192_ = v_a_2185_;
v_isShared_2193_ = v_isSharedCheck_2202_;
goto v_resetjp_2191_;
}
else
{
lean_inc(v_snd_2190_);
lean_inc(v_fst_2189_);
lean_dec(v_a_2185_);
v___x_2192_ = lean_box(0);
v_isShared_2193_ = v_isSharedCheck_2202_;
goto v_resetjp_2191_;
}
v_resetjp_2191_:
{
uint8_t v___x_2194_; lean_object* v___x_2195_; lean_object* v___x_2197_; 
v___x_2194_ = lp_TensorEngine_TensorEngine_Rules_Exp_le(v_fst_2162_, v_fst_2189_);
v___x_2195_ = lean_box(v___x_2194_);
if (v_isShared_2193_ == 0)
{
lean_ctor_set(v___x_2192_, 0, v___x_2195_);
v___x_2197_ = v___x_2192_;
goto v_reusejp_2196_;
}
else
{
lean_object* v_reuseFailAlloc_2201_; 
v_reuseFailAlloc_2201_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2201_, 0, v___x_2195_);
lean_ctor_set(v_reuseFailAlloc_2201_, 1, v_snd_2190_);
v___x_2197_ = v_reuseFailAlloc_2201_;
goto v_reusejp_2196_;
}
v_reusejp_2196_:
{
lean_object* v___x_2199_; 
if (v_isShared_2188_ == 0)
{
lean_ctor_set(v___x_2187_, 0, v___x_2197_);
v___x_2199_ = v___x_2187_;
goto v_reusejp_2198_;
}
else
{
lean_object* v_reuseFailAlloc_2200_; 
v_reuseFailAlloc_2200_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2200_, 0, v___x_2197_);
v___x_2199_ = v_reuseFailAlloc_2200_;
goto v_reusejp_2198_;
}
v_reusejp_2198_:
{
return v___x_2199_;
}
}
}
}
}
}
}
}
}
case 4:
{
lean_object* v_c_2204_; lean_object* v___x_2205_; 
v_c_2204_ = lean_ctor_get(v_x_2072_, 0);
lean_inc_ref(v_c_2204_);
lean_dec_ref_known(v_x_2072_, 1);
v___x_2205_ = lp_TensorEngine_TensorEngine_Rules_holds(v_env_2071_, v_c_2204_, v_a_2073_);
if (lean_obj_tag(v___x_2205_) == 0)
{
return v___x_2205_;
}
else
{
lean_object* v_a_2206_; lean_object* v___x_2208_; uint8_t v_isShared_2209_; uint8_t v_isSharedCheck_2228_; 
v_a_2206_ = lean_ctor_get(v___x_2205_, 0);
v_isSharedCheck_2228_ = !lean_is_exclusive(v___x_2205_);
if (v_isSharedCheck_2228_ == 0)
{
v___x_2208_ = v___x_2205_;
v_isShared_2209_ = v_isSharedCheck_2228_;
goto v_resetjp_2207_;
}
else
{
lean_inc(v_a_2206_);
lean_dec(v___x_2205_);
v___x_2208_ = lean_box(0);
v_isShared_2209_ = v_isSharedCheck_2228_;
goto v_resetjp_2207_;
}
v_resetjp_2207_:
{
lean_object* v_fst_2210_; lean_object* v_snd_2211_; lean_object* v___x_2213_; uint8_t v_isShared_2214_; uint8_t v_isSharedCheck_2227_; 
v_fst_2210_ = lean_ctor_get(v_a_2206_, 0);
v_snd_2211_ = lean_ctor_get(v_a_2206_, 1);
v_isSharedCheck_2227_ = !lean_is_exclusive(v_a_2206_);
if (v_isSharedCheck_2227_ == 0)
{
v___x_2213_ = v_a_2206_;
v_isShared_2214_ = v_isSharedCheck_2227_;
goto v_resetjp_2212_;
}
else
{
lean_inc(v_snd_2211_);
lean_inc(v_fst_2210_);
lean_dec(v_a_2206_);
v___x_2213_ = lean_box(0);
v_isShared_2214_ = v_isSharedCheck_2227_;
goto v_resetjp_2212_;
}
v_resetjp_2212_:
{
uint8_t v___y_2216_; uint8_t v___x_2224_; 
v___x_2224_ = lean_unbox(v_fst_2210_);
lean_dec(v_fst_2210_);
if (v___x_2224_ == 0)
{
uint8_t v___x_2225_; 
v___x_2225_ = 1;
v___y_2216_ = v___x_2225_;
goto v___jp_2215_;
}
else
{
uint8_t v___x_2226_; 
v___x_2226_ = 0;
v___y_2216_ = v___x_2226_;
goto v___jp_2215_;
}
v___jp_2215_:
{
lean_object* v___x_2217_; lean_object* v___x_2219_; 
v___x_2217_ = lean_box(v___y_2216_);
if (v_isShared_2214_ == 0)
{
lean_ctor_set(v___x_2213_, 0, v___x_2217_);
v___x_2219_ = v___x_2213_;
goto v_reusejp_2218_;
}
else
{
lean_object* v_reuseFailAlloc_2223_; 
v_reuseFailAlloc_2223_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2223_, 0, v___x_2217_);
lean_ctor_set(v_reuseFailAlloc_2223_, 1, v_snd_2211_);
v___x_2219_ = v_reuseFailAlloc_2223_;
goto v_reusejp_2218_;
}
v_reusejp_2218_:
{
lean_object* v___x_2221_; 
if (v_isShared_2209_ == 0)
{
lean_ctor_set(v___x_2208_, 0, v___x_2219_);
v___x_2221_ = v___x_2208_;
goto v_reusejp_2220_;
}
else
{
lean_object* v_reuseFailAlloc_2222_; 
v_reuseFailAlloc_2222_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2222_, 0, v___x_2219_);
v___x_2221_ = v_reuseFailAlloc_2222_;
goto v_reusejp_2220_;
}
v_reusejp_2220_:
{
return v___x_2221_;
}
}
}
}
}
}
}
case 5:
{
lean_object* v_a_2229_; lean_object* v_b_2230_; lean_object* v___x_2231_; 
v_a_2229_ = lean_ctor_get(v_x_2072_, 0);
lean_inc_ref(v_a_2229_);
v_b_2230_ = lean_ctor_get(v_x_2072_, 1);
lean_inc_ref(v_b_2230_);
lean_dec_ref_known(v_x_2072_, 2);
lean_inc_ref(v_env_2071_);
v___x_2231_ = lp_TensorEngine_TensorEngine_Rules_holds(v_env_2071_, v_a_2229_, v_a_2073_);
if (lean_obj_tag(v___x_2231_) == 0)
{
lean_dec_ref(v_b_2230_);
lean_dec_ref(v_env_2071_);
return v___x_2231_;
}
else
{
lean_object* v_a_2232_; lean_object* v_fst_2233_; uint8_t v___x_2234_; 
v_a_2232_ = lean_ctor_get(v___x_2231_, 0);
lean_inc(v_a_2232_);
v_fst_2233_ = lean_ctor_get(v_a_2232_, 0);
v___x_2234_ = lean_unbox(v_fst_2233_);
if (v___x_2234_ == 0)
{
lean_dec(v_a_2232_);
lean_dec_ref(v_b_2230_);
lean_dec_ref(v_env_2071_);
return v___x_2231_;
}
else
{
lean_object* v_snd_2235_; 
lean_dec_ref_known(v___x_2231_, 1);
v_snd_2235_ = lean_ctor_get(v_a_2232_, 1);
lean_inc(v_snd_2235_);
lean_dec(v_a_2232_);
v_x_2072_ = v_b_2230_;
v_a_2073_ = v_snd_2235_;
goto _start;
}
}
}
default: 
{
lean_object* v_a_2237_; lean_object* v_b_2238_; lean_object* v___x_2239_; 
v_a_2237_ = lean_ctor_get(v_x_2072_, 0);
lean_inc_ref(v_a_2237_);
v_b_2238_ = lean_ctor_get(v_x_2072_, 1);
lean_inc_ref(v_b_2238_);
lean_dec_ref_known(v_x_2072_, 2);
lean_inc_ref(v_env_2071_);
v___x_2239_ = lp_TensorEngine_TensorEngine_Rules_holds(v_env_2071_, v_a_2237_, v_a_2073_);
if (lean_obj_tag(v___x_2239_) == 0)
{
lean_dec_ref(v_b_2238_);
lean_dec_ref(v_env_2071_);
return v___x_2239_;
}
else
{
lean_object* v_a_2240_; lean_object* v_fst_2241_; uint8_t v___x_2242_; 
v_a_2240_ = lean_ctor_get(v___x_2239_, 0);
lean_inc(v_a_2240_);
v_fst_2241_ = lean_ctor_get(v_a_2240_, 0);
v___x_2242_ = lean_unbox(v_fst_2241_);
if (v___x_2242_ == 0)
{
lean_object* v_snd_2243_; 
lean_dec_ref_known(v___x_2239_, 1);
v_snd_2243_ = lean_ctor_get(v_a_2240_, 1);
lean_inc(v_snd_2243_);
lean_dec(v_a_2240_);
v_x_2072_ = v_b_2238_;
v_a_2073_ = v_snd_2243_;
goto _start;
}
else
{
lean_dec(v_a_2240_);
lean_dec_ref(v_b_2238_);
lean_dec_ref(v_env_2071_);
return v___x_2239_;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_eval(lean_object* v_env_2247_, lean_object* v_x_2248_, lean_object* v_a_2249_){
_start:
{
lean_object* v___y_2251_; lean_object* v___y_2256_; 
switch(lean_obj_tag(v_x_2248_))
{
case 0:
{
lean_object* v_i_2260_; lean_object* v_xs_2261_; lean_object* v___x_2262_; lean_object* v___x_2263_; 
v_i_2260_ = lean_ctor_get(v_x_2248_, 0);
lean_inc(v_i_2260_);
lean_dec_ref_known(v_x_2248_, 1);
v_xs_2261_ = lean_ctor_get(v_env_2247_, 1);
lean_inc(v_xs_2261_);
lean_dec_ref(v_env_2247_);
v___x_2262_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_eval___closed__0));
v___x_2263_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_2261_, v_i_2260_, v___x_2262_, v_a_2249_);
lean_dec(v_xs_2261_);
if (lean_obj_tag(v___x_2263_) == 0)
{
lean_object* v_a_2264_; lean_object* v___x_2266_; uint8_t v_isShared_2267_; uint8_t v_isSharedCheck_2271_; 
v_a_2264_ = lean_ctor_get(v___x_2263_, 0);
v_isSharedCheck_2271_ = !lean_is_exclusive(v___x_2263_);
if (v_isSharedCheck_2271_ == 0)
{
v___x_2266_ = v___x_2263_;
v_isShared_2267_ = v_isSharedCheck_2271_;
goto v_resetjp_2265_;
}
else
{
lean_inc(v_a_2264_);
lean_dec(v___x_2263_);
v___x_2266_ = lean_box(0);
v_isShared_2267_ = v_isSharedCheck_2271_;
goto v_resetjp_2265_;
}
v_resetjp_2265_:
{
lean_object* v___x_2269_; 
if (v_isShared_2267_ == 0)
{
v___x_2269_ = v___x_2266_;
goto v_reusejp_2268_;
}
else
{
lean_object* v_reuseFailAlloc_2270_; 
v_reuseFailAlloc_2270_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2270_, 0, v_a_2264_);
v___x_2269_ = v_reuseFailAlloc_2270_;
goto v_reusejp_2268_;
}
v_reusejp_2268_:
{
return v___x_2269_;
}
}
}
else
{
lean_object* v_a_2272_; lean_object* v___x_2274_; uint8_t v_isShared_2275_; uint8_t v_isSharedCheck_2290_; 
v_a_2272_ = lean_ctor_get(v___x_2263_, 0);
v_isSharedCheck_2290_ = !lean_is_exclusive(v___x_2263_);
if (v_isSharedCheck_2290_ == 0)
{
v___x_2274_ = v___x_2263_;
v_isShared_2275_ = v_isSharedCheck_2290_;
goto v_resetjp_2273_;
}
else
{
lean_inc(v_a_2272_);
lean_dec(v___x_2263_);
v___x_2274_ = lean_box(0);
v_isShared_2275_ = v_isSharedCheck_2290_;
goto v_resetjp_2273_;
}
v_resetjp_2273_:
{
lean_object* v_fst_2276_; lean_object* v_snd_2277_; lean_object* v___x_2279_; uint8_t v_isShared_2280_; uint8_t v_isSharedCheck_2289_; 
v_fst_2276_ = lean_ctor_get(v_a_2272_, 0);
v_snd_2277_ = lean_ctor_get(v_a_2272_, 1);
v_isSharedCheck_2289_ = !lean_is_exclusive(v_a_2272_);
if (v_isSharedCheck_2289_ == 0)
{
v___x_2279_ = v_a_2272_;
v_isShared_2280_ = v_isSharedCheck_2289_;
goto v_resetjp_2278_;
}
else
{
lean_inc(v_snd_2277_);
lean_inc(v_fst_2276_);
lean_dec(v_a_2272_);
v___x_2279_ = lean_box(0);
v_isShared_2280_ = v_isSharedCheck_2289_;
goto v_resetjp_2278_;
}
v_resetjp_2278_:
{
lean_object* v___x_2281_; lean_object* v___x_2282_; lean_object* v___x_2284_; 
v___x_2281_ = lean_box(0);
v___x_2282_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2282_, 0, v_fst_2276_);
lean_ctor_set(v___x_2282_, 1, v___x_2281_);
if (v_isShared_2280_ == 0)
{
lean_ctor_set(v___x_2279_, 0, v___x_2282_);
v___x_2284_ = v___x_2279_;
goto v_reusejp_2283_;
}
else
{
lean_object* v_reuseFailAlloc_2288_; 
v_reuseFailAlloc_2288_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2288_, 0, v___x_2282_);
lean_ctor_set(v_reuseFailAlloc_2288_, 1, v_snd_2277_);
v___x_2284_ = v_reuseFailAlloc_2288_;
goto v_reusejp_2283_;
}
v_reusejp_2283_:
{
lean_object* v___x_2286_; 
if (v_isShared_2275_ == 0)
{
lean_ctor_set(v___x_2274_, 0, v___x_2284_);
v___x_2286_ = v___x_2274_;
goto v_reusejp_2285_;
}
else
{
lean_object* v_reuseFailAlloc_2287_; 
v_reuseFailAlloc_2287_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2287_, 0, v___x_2284_);
v___x_2286_ = v_reuseFailAlloc_2287_;
goto v_reusejp_2285_;
}
v_reusejp_2285_:
{
return v___x_2286_;
}
}
}
}
}
}
case 1:
{
lean_object* v_i_2291_; lean_object* v_dxs_2292_; lean_object* v___x_2293_; lean_object* v___x_2294_; 
v_i_2291_ = lean_ctor_get(v_x_2248_, 0);
lean_inc(v_i_2291_);
lean_dec_ref_known(v_x_2248_, 1);
v_dxs_2292_ = lean_ctor_get(v_env_2247_, 2);
lean_inc(v_dxs_2292_);
lean_dec_ref(v_env_2247_);
v___x_2293_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_eval___closed__1));
v___x_2294_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_dxs_2292_, v_i_2291_, v___x_2293_, v_a_2249_);
lean_dec(v_dxs_2292_);
if (lean_obj_tag(v___x_2294_) == 0)
{
lean_object* v_a_2295_; lean_object* v___x_2297_; uint8_t v_isShared_2298_; uint8_t v_isSharedCheck_2302_; 
v_a_2295_ = lean_ctor_get(v___x_2294_, 0);
v_isSharedCheck_2302_ = !lean_is_exclusive(v___x_2294_);
if (v_isSharedCheck_2302_ == 0)
{
v___x_2297_ = v___x_2294_;
v_isShared_2298_ = v_isSharedCheck_2302_;
goto v_resetjp_2296_;
}
else
{
lean_inc(v_a_2295_);
lean_dec(v___x_2294_);
v___x_2297_ = lean_box(0);
v_isShared_2298_ = v_isSharedCheck_2302_;
goto v_resetjp_2296_;
}
v_resetjp_2296_:
{
lean_object* v___x_2300_; 
if (v_isShared_2298_ == 0)
{
v___x_2300_ = v___x_2297_;
goto v_reusejp_2299_;
}
else
{
lean_object* v_reuseFailAlloc_2301_; 
v_reuseFailAlloc_2301_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2301_, 0, v_a_2295_);
v___x_2300_ = v_reuseFailAlloc_2301_;
goto v_reusejp_2299_;
}
v_reusejp_2299_:
{
return v___x_2300_;
}
}
}
else
{
lean_object* v_a_2303_; lean_object* v___x_2305_; uint8_t v_isShared_2306_; uint8_t v_isSharedCheck_2325_; 
v_a_2303_ = lean_ctor_get(v___x_2294_, 0);
v_isSharedCheck_2325_ = !lean_is_exclusive(v___x_2294_);
if (v_isSharedCheck_2325_ == 0)
{
v___x_2305_ = v___x_2294_;
v_isShared_2306_ = v_isSharedCheck_2325_;
goto v_resetjp_2304_;
}
else
{
lean_inc(v_a_2303_);
lean_dec(v___x_2294_);
v___x_2305_ = lean_box(0);
v_isShared_2306_ = v_isSharedCheck_2325_;
goto v_resetjp_2304_;
}
v_resetjp_2304_:
{
lean_object* v_fst_2307_; lean_object* v_snd_2308_; lean_object* v___x_2310_; uint8_t v_isShared_2311_; uint8_t v_isSharedCheck_2324_; 
v_fst_2307_ = lean_ctor_get(v_a_2303_, 0);
v_snd_2308_ = lean_ctor_get(v_a_2303_, 1);
v_isSharedCheck_2324_ = !lean_is_exclusive(v_a_2303_);
if (v_isSharedCheck_2324_ == 0)
{
v___x_2310_ = v_a_2303_;
v_isShared_2311_ = v_isSharedCheck_2324_;
goto v_resetjp_2309_;
}
else
{
lean_inc(v_snd_2308_);
lean_inc(v_fst_2307_);
lean_dec(v_a_2303_);
v___x_2310_ = lean_box(0);
v_isShared_2311_ = v_isSharedCheck_2324_;
goto v_resetjp_2309_;
}
v_resetjp_2309_:
{
lean_object* v___y_2313_; 
if (lean_obj_tag(v_fst_2307_) == 0)
{
lean_object* v___x_2320_; 
v___x_2320_ = lean_box(0);
v___y_2313_ = v___x_2320_;
goto v___jp_2312_;
}
else
{
lean_object* v_val_2321_; lean_object* v___x_2322_; lean_object* v___x_2323_; 
v_val_2321_ = lean_ctor_get(v_fst_2307_, 0);
lean_inc(v_val_2321_);
lean_dec_ref_known(v_fst_2307_, 1);
v___x_2322_ = lean_box(0);
v___x_2323_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2323_, 0, v_val_2321_);
lean_ctor_set(v___x_2323_, 1, v___x_2322_);
v___y_2313_ = v___x_2323_;
goto v___jp_2312_;
}
v___jp_2312_:
{
lean_object* v___x_2315_; 
if (v_isShared_2311_ == 0)
{
lean_ctor_set(v___x_2310_, 0, v___y_2313_);
v___x_2315_ = v___x_2310_;
goto v_reusejp_2314_;
}
else
{
lean_object* v_reuseFailAlloc_2319_; 
v_reuseFailAlloc_2319_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2319_, 0, v___y_2313_);
lean_ctor_set(v_reuseFailAlloc_2319_, 1, v_snd_2308_);
v___x_2315_ = v_reuseFailAlloc_2319_;
goto v_reusejp_2314_;
}
v_reusejp_2314_:
{
lean_object* v___x_2317_; 
if (v_isShared_2306_ == 0)
{
lean_ctor_set(v___x_2305_, 0, v___x_2315_);
v___x_2317_ = v___x_2305_;
goto v_reusejp_2316_;
}
else
{
lean_object* v_reuseFailAlloc_2318_; 
v_reuseFailAlloc_2318_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2318_, 0, v___x_2315_);
v___x_2317_ = v_reuseFailAlloc_2318_;
goto v_reusejp_2316_;
}
v_reusejp_2316_:
{
return v___x_2317_;
}
}
}
}
}
}
}
case 2:
{
uint8_t v_v_2326_; lean_object* v___x_2327_; 
v_v_2326_ = lean_ctor_get_uint8(v_x_2248_, 0);
lean_dec_ref_known(v_x_2248_, 0);
v___x_2327_ = lp_TensorEngine_TensorEngine_Rules_Env_var(v_env_2247_, v_v_2326_, v_a_2249_);
return v___x_2327_;
}
case 3:
{
uint8_t v_a_2328_; lean_object* v___x_2329_; lean_object* v___x_2330_; lean_object* v___x_2331_; 
v_a_2328_ = lean_ctor_get_uint8(v_x_2248_, 0);
lean_dec_ref_known(v_x_2248_, 0);
v___x_2329_ = lp_TensorEngine_TensorEngine_Rules_Env_attr(v_env_2247_, v_a_2328_);
lean_dec_ref(v_env_2247_);
v___x_2330_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2330_, 0, v___x_2329_);
lean_ctor_set(v___x_2330_, 1, v_a_2249_);
v___x_2331_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_2331_, 0, v___x_2330_);
return v___x_2331_;
}
case 4:
{
lean_object* v___x_2332_; lean_object* v___x_2333_; lean_object* v___x_2334_; 
lean_dec_ref(v_env_2247_);
v___x_2332_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_eval___closed__2));
v___x_2333_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2333_, 0, v___x_2332_);
lean_ctor_set(v___x_2333_, 1, v_a_2249_);
v___x_2334_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_2334_, 0, v___x_2333_);
return v___x_2334_;
}
case 5:
{
lean_dec_ref(v_env_2247_);
v___y_2251_ = v_a_2249_;
goto v___jp_2250_;
}
case 6:
{
lean_object* v_a_2335_; lean_object* v_b_2336_; lean_object* v___x_2337_; 
v_a_2335_ = lean_ctor_get(v_x_2248_, 0);
lean_inc(v_a_2335_);
v_b_2336_ = lean_ctor_get(v_x_2248_, 1);
lean_inc(v_b_2336_);
lean_dec_ref_known(v_x_2248_, 2);
lean_inc_ref(v_env_2247_);
v___x_2337_ = lp_TensorEngine_TensorEngine_Rules_eval(v_env_2247_, v_a_2335_, v_a_2249_);
if (lean_obj_tag(v___x_2337_) == 0)
{
lean_dec(v_b_2336_);
lean_dec_ref(v_env_2247_);
return v___x_2337_;
}
else
{
lean_object* v_a_2338_; lean_object* v_fst_2339_; lean_object* v_snd_2340_; lean_object* v___x_2341_; 
v_a_2338_ = lean_ctor_get(v___x_2337_, 0);
lean_inc(v_a_2338_);
lean_dec_ref_known(v___x_2337_, 1);
v_fst_2339_ = lean_ctor_get(v_a_2338_, 0);
lean_inc(v_fst_2339_);
v_snd_2340_ = lean_ctor_get(v_a_2338_, 1);
lean_inc(v_snd_2340_);
lean_dec(v_a_2338_);
v___x_2341_ = lp_TensorEngine_TensorEngine_Rules_eval(v_env_2247_, v_b_2336_, v_snd_2340_);
if (lean_obj_tag(v___x_2341_) == 0)
{
lean_dec(v_fst_2339_);
return v___x_2341_;
}
else
{
lean_object* v_a_2342_; lean_object* v___x_2344_; uint8_t v_isShared_2345_; uint8_t v_isSharedCheck_2360_; 
v_a_2342_ = lean_ctor_get(v___x_2341_, 0);
v_isSharedCheck_2360_ = !lean_is_exclusive(v___x_2341_);
if (v_isSharedCheck_2360_ == 0)
{
v___x_2344_ = v___x_2341_;
v_isShared_2345_ = v_isSharedCheck_2360_;
goto v_resetjp_2343_;
}
else
{
lean_inc(v_a_2342_);
lean_dec(v___x_2341_);
v___x_2344_ = lean_box(0);
v_isShared_2345_ = v_isSharedCheck_2360_;
goto v_resetjp_2343_;
}
v_resetjp_2343_:
{
lean_object* v_fst_2346_; lean_object* v_snd_2347_; lean_object* v___x_2349_; uint8_t v_isShared_2350_; uint8_t v_isSharedCheck_2359_; 
v_fst_2346_ = lean_ctor_get(v_a_2342_, 0);
v_snd_2347_ = lean_ctor_get(v_a_2342_, 1);
v_isSharedCheck_2359_ = !lean_is_exclusive(v_a_2342_);
if (v_isSharedCheck_2359_ == 0)
{
v___x_2349_ = v_a_2342_;
v_isShared_2350_ = v_isSharedCheck_2359_;
goto v_resetjp_2348_;
}
else
{
lean_inc(v_snd_2347_);
lean_inc(v_fst_2346_);
lean_dec(v_a_2342_);
v___x_2349_ = lean_box(0);
v_isShared_2350_ = v_isSharedCheck_2359_;
goto v_resetjp_2348_;
}
v_resetjp_2348_:
{
lean_object* v___x_2351_; lean_object* v___x_2352_; lean_object* v___x_2354_; 
v___x_2351_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_eval___closed__3));
v___x_2352_ = lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Rules_eval_spec__1(v_fst_2346_, v_fst_2339_, v___x_2351_);
if (v_isShared_2350_ == 0)
{
lean_ctor_set(v___x_2349_, 0, v___x_2352_);
v___x_2354_ = v___x_2349_;
goto v_reusejp_2353_;
}
else
{
lean_object* v_reuseFailAlloc_2358_; 
v_reuseFailAlloc_2358_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2358_, 0, v___x_2352_);
lean_ctor_set(v_reuseFailAlloc_2358_, 1, v_snd_2347_);
v___x_2354_ = v_reuseFailAlloc_2358_;
goto v_reusejp_2353_;
}
v_reusejp_2353_:
{
lean_object* v___x_2356_; 
if (v_isShared_2345_ == 0)
{
lean_ctor_set(v___x_2344_, 0, v___x_2354_);
v___x_2356_ = v___x_2344_;
goto v_reusejp_2355_;
}
else
{
lean_object* v_reuseFailAlloc_2357_; 
v_reuseFailAlloc_2357_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2357_, 0, v___x_2354_);
v___x_2356_ = v_reuseFailAlloc_2357_;
goto v_reusejp_2355_;
}
v_reusejp_2355_:
{
return v___x_2356_;
}
}
}
}
}
}
}
case 7:
{
lean_object* v_a_2361_; lean_object* v_b_2362_; lean_object* v___x_2363_; 
v_a_2361_ = lean_ctor_get(v_x_2248_, 0);
lean_inc(v_a_2361_);
v_b_2362_ = lean_ctor_get(v_x_2248_, 1);
lean_inc(v_b_2362_);
lean_dec_ref_known(v_x_2248_, 2);
lean_inc_ref(v_env_2247_);
v___x_2363_ = lp_TensorEngine_TensorEngine_Rules_eval(v_env_2247_, v_a_2361_, v_a_2249_);
if (lean_obj_tag(v___x_2363_) == 0)
{
lean_dec(v_b_2362_);
lean_dec_ref(v_env_2247_);
return v___x_2363_;
}
else
{
lean_object* v_a_2364_; lean_object* v_fst_2365_; lean_object* v_snd_2366_; lean_object* v___x_2367_; 
v_a_2364_ = lean_ctor_get(v___x_2363_, 0);
lean_inc(v_a_2364_);
lean_dec_ref_known(v___x_2363_, 1);
v_fst_2365_ = lean_ctor_get(v_a_2364_, 0);
lean_inc(v_fst_2365_);
v_snd_2366_ = lean_ctor_get(v_a_2364_, 1);
lean_inc(v_snd_2366_);
lean_dec(v_a_2364_);
v___x_2367_ = lp_TensorEngine_TensorEngine_Rules_eval(v_env_2247_, v_b_2362_, v_snd_2366_);
if (lean_obj_tag(v___x_2367_) == 0)
{
lean_dec(v_fst_2365_);
return v___x_2367_;
}
else
{
lean_object* v_a_2368_; lean_object* v_fst_2369_; lean_object* v_snd_2370_; lean_object* v___x_2371_; 
v_a_2368_ = lean_ctor_get(v___x_2367_, 0);
lean_inc(v_a_2368_);
lean_dec_ref_known(v___x_2367_, 1);
v_fst_2369_ = lean_ctor_get(v_a_2368_, 0);
lean_inc(v_fst_2369_);
v_snd_2370_ = lean_ctor_get(v_a_2368_, 1);
lean_inc(v_snd_2370_);
lean_dec(v_a_2368_);
v___x_2371_ = lp_TensorEngine_TensorEngine_Rules_oneTerm(v_fst_2369_, v_snd_2370_);
if (lean_obj_tag(v___x_2371_) == 0)
{
lean_object* v_a_2372_; lean_object* v___x_2374_; uint8_t v_isShared_2375_; uint8_t v_isSharedCheck_2379_; 
lean_dec(v_fst_2365_);
v_a_2372_ = lean_ctor_get(v___x_2371_, 0);
v_isSharedCheck_2379_ = !lean_is_exclusive(v___x_2371_);
if (v_isSharedCheck_2379_ == 0)
{
v___x_2374_ = v___x_2371_;
v_isShared_2375_ = v_isSharedCheck_2379_;
goto v_resetjp_2373_;
}
else
{
lean_inc(v_a_2372_);
lean_dec(v___x_2371_);
v___x_2374_ = lean_box(0);
v_isShared_2375_ = v_isSharedCheck_2379_;
goto v_resetjp_2373_;
}
v_resetjp_2373_:
{
lean_object* v___x_2377_; 
if (v_isShared_2375_ == 0)
{
v___x_2377_ = v___x_2374_;
goto v_reusejp_2376_;
}
else
{
lean_object* v_reuseFailAlloc_2378_; 
v_reuseFailAlloc_2378_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2378_, 0, v_a_2372_);
v___x_2377_ = v_reuseFailAlloc_2378_;
goto v_reusejp_2376_;
}
v_reusejp_2376_:
{
return v___x_2377_;
}
}
}
else
{
lean_object* v_a_2380_; lean_object* v___x_2382_; uint8_t v_isShared_2383_; uint8_t v_isSharedCheck_2398_; 
v_a_2380_ = lean_ctor_get(v___x_2371_, 0);
v_isSharedCheck_2398_ = !lean_is_exclusive(v___x_2371_);
if (v_isSharedCheck_2398_ == 0)
{
v___x_2382_ = v___x_2371_;
v_isShared_2383_ = v_isSharedCheck_2398_;
goto v_resetjp_2381_;
}
else
{
lean_inc(v_a_2380_);
lean_dec(v___x_2371_);
v___x_2382_ = lean_box(0);
v_isShared_2383_ = v_isSharedCheck_2398_;
goto v_resetjp_2381_;
}
v_resetjp_2381_:
{
lean_object* v_fst_2384_; lean_object* v_snd_2385_; lean_object* v___x_2387_; uint8_t v_isShared_2388_; uint8_t v_isSharedCheck_2397_; 
v_fst_2384_ = lean_ctor_get(v_a_2380_, 0);
v_snd_2385_ = lean_ctor_get(v_a_2380_, 1);
v_isSharedCheck_2397_ = !lean_is_exclusive(v_a_2380_);
if (v_isSharedCheck_2397_ == 0)
{
v___x_2387_ = v_a_2380_;
v_isShared_2388_ = v_isSharedCheck_2397_;
goto v_resetjp_2386_;
}
else
{
lean_inc(v_snd_2385_);
lean_inc(v_fst_2384_);
lean_dec(v_a_2380_);
v___x_2387_ = lean_box(0);
v_isShared_2388_ = v_isSharedCheck_2397_;
goto v_resetjp_2386_;
}
v_resetjp_2386_:
{
lean_object* v___x_2389_; lean_object* v___x_2390_; lean_object* v___x_2392_; 
v___x_2389_ = lean_box(0);
v___x_2390_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_eval_spec__2(v_fst_2384_, v_fst_2365_, v___x_2389_);
if (v_isShared_2388_ == 0)
{
lean_ctor_set(v___x_2387_, 0, v___x_2390_);
v___x_2392_ = v___x_2387_;
goto v_reusejp_2391_;
}
else
{
lean_object* v_reuseFailAlloc_2396_; 
v_reuseFailAlloc_2396_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2396_, 0, v___x_2390_);
lean_ctor_set(v_reuseFailAlloc_2396_, 1, v_snd_2385_);
v___x_2392_ = v_reuseFailAlloc_2396_;
goto v_reusejp_2391_;
}
v_reusejp_2391_:
{
lean_object* v___x_2394_; 
if (v_isShared_2383_ == 0)
{
lean_ctor_set(v___x_2382_, 0, v___x_2392_);
v___x_2394_ = v___x_2382_;
goto v_reusejp_2393_;
}
else
{
lean_object* v_reuseFailAlloc_2395_; 
v_reuseFailAlloc_2395_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2395_, 0, v___x_2392_);
v___x_2394_ = v_reuseFailAlloc_2395_;
goto v_reusejp_2393_;
}
v_reusejp_2393_:
{
return v___x_2394_;
}
}
}
}
}
}
}
}
case 8:
{
lean_object* v_c_2399_; lean_object* v_name_2400_; lean_object* v_e_2401_; lean_object* v___x_2402_; 
v_c_2399_ = lean_ctor_get(v_x_2248_, 0);
lean_inc_ref(v_c_2399_);
v_name_2400_ = lean_ctor_get(v_x_2248_, 1);
lean_inc_ref(v_name_2400_);
v_e_2401_ = lean_ctor_get(v_x_2248_, 2);
lean_inc(v_e_2401_);
lean_dec_ref_known(v_x_2248_, 3);
v___x_2402_ = lp_TensorEngine_TensorEngine_Rules_eval(v_env_2247_, v_e_2401_, v_a_2249_);
if (lean_obj_tag(v___x_2402_) == 0)
{
lean_dec_ref(v_name_2400_);
lean_dec_ref(v_c_2399_);
return v___x_2402_;
}
else
{
lean_object* v_a_2403_; lean_object* v_fst_2404_; lean_object* v_snd_2405_; lean_object* v___x_2406_; 
v_a_2403_ = lean_ctor_get(v___x_2402_, 0);
lean_inc(v_a_2403_);
lean_dec_ref_known(v___x_2402_, 1);
v_fst_2404_ = lean_ctor_get(v_a_2403_, 0);
lean_inc(v_fst_2404_);
v_snd_2405_ = lean_ctor_get(v_a_2403_, 1);
lean_inc(v_snd_2405_);
lean_dec(v_a_2403_);
v___x_2406_ = lp_TensorEngine_TensorEngine_Rules_Claim_value(v_c_2399_, v_name_2400_, v_snd_2405_);
lean_dec_ref(v_name_2400_);
lean_dec_ref(v_c_2399_);
if (lean_obj_tag(v___x_2406_) == 0)
{
lean_object* v_a_2407_; lean_object* v___x_2409_; uint8_t v_isShared_2410_; uint8_t v_isSharedCheck_2414_; 
lean_dec(v_fst_2404_);
v_a_2407_ = lean_ctor_get(v___x_2406_, 0);
v_isSharedCheck_2414_ = !lean_is_exclusive(v___x_2406_);
if (v_isSharedCheck_2414_ == 0)
{
v___x_2409_ = v___x_2406_;
v_isShared_2410_ = v_isSharedCheck_2414_;
goto v_resetjp_2408_;
}
else
{
lean_inc(v_a_2407_);
lean_dec(v___x_2406_);
v___x_2409_ = lean_box(0);
v_isShared_2410_ = v_isSharedCheck_2414_;
goto v_resetjp_2408_;
}
v_resetjp_2408_:
{
lean_object* v___x_2412_; 
if (v_isShared_2410_ == 0)
{
v___x_2412_ = v___x_2409_;
goto v_reusejp_2411_;
}
else
{
lean_object* v_reuseFailAlloc_2413_; 
v_reuseFailAlloc_2413_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2413_, 0, v_a_2407_);
v___x_2412_ = v_reuseFailAlloc_2413_;
goto v_reusejp_2411_;
}
v_reusejp_2411_:
{
return v___x_2412_;
}
}
}
else
{
lean_object* v_a_2415_; lean_object* v___x_2417_; uint8_t v_isShared_2418_; uint8_t v_isSharedCheck_2433_; 
v_a_2415_ = lean_ctor_get(v___x_2406_, 0);
v_isSharedCheck_2433_ = !lean_is_exclusive(v___x_2406_);
if (v_isSharedCheck_2433_ == 0)
{
v___x_2417_ = v___x_2406_;
v_isShared_2418_ = v_isSharedCheck_2433_;
goto v_resetjp_2416_;
}
else
{
lean_inc(v_a_2415_);
lean_dec(v___x_2406_);
v___x_2417_ = lean_box(0);
v_isShared_2418_ = v_isSharedCheck_2433_;
goto v_resetjp_2416_;
}
v_resetjp_2416_:
{
lean_object* v_fst_2419_; lean_object* v_snd_2420_; lean_object* v___x_2422_; uint8_t v_isShared_2423_; uint8_t v_isSharedCheck_2432_; 
v_fst_2419_ = lean_ctor_get(v_a_2415_, 0);
v_snd_2420_ = lean_ctor_get(v_a_2415_, 1);
v_isSharedCheck_2432_ = !lean_is_exclusive(v_a_2415_);
if (v_isSharedCheck_2432_ == 0)
{
v___x_2422_ = v_a_2415_;
v_isShared_2423_ = v_isSharedCheck_2432_;
goto v_resetjp_2421_;
}
else
{
lean_inc(v_snd_2420_);
lean_inc(v_fst_2419_);
lean_dec(v_a_2415_);
v___x_2422_ = lean_box(0);
v_isShared_2423_ = v_isSharedCheck_2432_;
goto v_resetjp_2421_;
}
v_resetjp_2421_:
{
lean_object* v___x_2424_; lean_object* v___x_2425_; lean_object* v___x_2427_; 
v___x_2424_ = lean_box(0);
v___x_2425_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_eval_spec__3(v_fst_2419_, v_fst_2404_, v___x_2424_);
if (v_isShared_2423_ == 0)
{
lean_ctor_set(v___x_2422_, 0, v___x_2425_);
v___x_2427_ = v___x_2422_;
goto v_reusejp_2426_;
}
else
{
lean_object* v_reuseFailAlloc_2431_; 
v_reuseFailAlloc_2431_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2431_, 0, v___x_2425_);
lean_ctor_set(v_reuseFailAlloc_2431_, 1, v_snd_2420_);
v___x_2427_ = v_reuseFailAlloc_2431_;
goto v_reusejp_2426_;
}
v_reusejp_2426_:
{
lean_object* v___x_2429_; 
if (v_isShared_2418_ == 0)
{
lean_ctor_set(v___x_2417_, 0, v___x_2427_);
v___x_2429_ = v___x_2417_;
goto v_reusejp_2428_;
}
else
{
lean_object* v_reuseFailAlloc_2430_; 
v_reuseFailAlloc_2430_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2430_, 0, v___x_2427_);
v___x_2429_ = v_reuseFailAlloc_2430_;
goto v_reusejp_2428_;
}
v_reusejp_2428_:
{
return v___x_2429_;
}
}
}
}
}
}
}
case 9:
{
lean_object* v_a_2434_; lean_object* v_b_2435_; lean_object* v___x_2436_; 
v_a_2434_ = lean_ctor_get(v_x_2248_, 0);
lean_inc(v_a_2434_);
v_b_2435_ = lean_ctor_get(v_x_2248_, 1);
lean_inc(v_b_2435_);
lean_dec_ref_known(v_x_2248_, 2);
lean_inc_ref(v_env_2247_);
v___x_2436_ = lp_TensorEngine_TensorEngine_Rules_eval(v_env_2247_, v_a_2434_, v_a_2249_);
if (lean_obj_tag(v___x_2436_) == 0)
{
lean_dec(v_b_2435_);
lean_dec_ref(v_env_2247_);
return v___x_2436_;
}
else
{
lean_object* v_a_2437_; lean_object* v_fst_2438_; lean_object* v_snd_2439_; lean_object* v___x_2440_; 
v_a_2437_ = lean_ctor_get(v___x_2436_, 0);
lean_inc(v_a_2437_);
lean_dec_ref_known(v___x_2436_, 1);
v_fst_2438_ = lean_ctor_get(v_a_2437_, 0);
lean_inc(v_fst_2438_);
v_snd_2439_ = lean_ctor_get(v_a_2437_, 1);
lean_inc(v_snd_2439_);
lean_dec(v_a_2437_);
v___x_2440_ = lp_TensorEngine_TensorEngine_Rules_eval(v_env_2247_, v_b_2435_, v_snd_2439_);
if (lean_obj_tag(v___x_2440_) == 0)
{
lean_dec(v_fst_2438_);
return v___x_2440_;
}
else
{
lean_object* v_a_2441_; lean_object* v___x_2443_; uint8_t v_isShared_2444_; uint8_t v_isSharedCheck_2458_; 
v_a_2441_ = lean_ctor_get(v___x_2440_, 0);
v_isSharedCheck_2458_ = !lean_is_exclusive(v___x_2440_);
if (v_isSharedCheck_2458_ == 0)
{
v___x_2443_ = v___x_2440_;
v_isShared_2444_ = v_isSharedCheck_2458_;
goto v_resetjp_2442_;
}
else
{
lean_inc(v_a_2441_);
lean_dec(v___x_2440_);
v___x_2443_ = lean_box(0);
v_isShared_2444_ = v_isSharedCheck_2458_;
goto v_resetjp_2442_;
}
v_resetjp_2442_:
{
lean_object* v_fst_2445_; lean_object* v_snd_2446_; lean_object* v___x_2448_; uint8_t v_isShared_2449_; uint8_t v_isSharedCheck_2457_; 
v_fst_2445_ = lean_ctor_get(v_a_2441_, 0);
v_snd_2446_ = lean_ctor_get(v_a_2441_, 1);
v_isSharedCheck_2457_ = !lean_is_exclusive(v_a_2441_);
if (v_isSharedCheck_2457_ == 0)
{
v___x_2448_ = v_a_2441_;
v_isShared_2449_ = v_isSharedCheck_2457_;
goto v_resetjp_2447_;
}
else
{
lean_inc(v_snd_2446_);
lean_inc(v_fst_2445_);
lean_dec(v_a_2441_);
v___x_2448_ = lean_box(0);
v_isShared_2449_ = v_isSharedCheck_2457_;
goto v_resetjp_2447_;
}
v_resetjp_2447_:
{
lean_object* v___x_2450_; lean_object* v___x_2452_; 
v___x_2450_ = l_List_appendTR___redArg(v_fst_2438_, v_fst_2445_);
if (v_isShared_2449_ == 0)
{
lean_ctor_set(v___x_2448_, 0, v___x_2450_);
v___x_2452_ = v___x_2448_;
goto v_reusejp_2451_;
}
else
{
lean_object* v_reuseFailAlloc_2456_; 
v_reuseFailAlloc_2456_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2456_, 0, v___x_2450_);
lean_ctor_set(v_reuseFailAlloc_2456_, 1, v_snd_2446_);
v___x_2452_ = v_reuseFailAlloc_2456_;
goto v_reusejp_2451_;
}
v_reusejp_2451_:
{
lean_object* v___x_2454_; 
if (v_isShared_2444_ == 0)
{
lean_ctor_set(v___x_2443_, 0, v___x_2452_);
v___x_2454_ = v___x_2443_;
goto v_reusejp_2453_;
}
else
{
lean_object* v_reuseFailAlloc_2455_; 
v_reuseFailAlloc_2455_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2455_, 0, v___x_2452_);
v___x_2454_ = v_reuseFailAlloc_2455_;
goto v_reusejp_2453_;
}
v_reusejp_2453_:
{
return v___x_2454_;
}
}
}
}
}
}
}
case 10:
{
lean_object* v_e_2459_; lean_object* v___x_2460_; 
v_e_2459_ = lean_ctor_get(v_x_2248_, 0);
lean_inc(v_e_2459_);
lean_dec_ref_known(v_x_2248_, 1);
v___x_2460_ = lp_TensorEngine_TensorEngine_Rules_eval(v_env_2247_, v_e_2459_, v_a_2249_);
if (lean_obj_tag(v___x_2460_) == 0)
{
return v___x_2460_;
}
else
{
lean_object* v_a_2461_; lean_object* v___x_2463_; uint8_t v_isShared_2464_; uint8_t v_isSharedCheck_2484_; 
v_a_2461_ = lean_ctor_get(v___x_2460_, 0);
v_isSharedCheck_2484_ = !lean_is_exclusive(v___x_2460_);
if (v_isSharedCheck_2484_ == 0)
{
v___x_2463_ = v___x_2460_;
v_isShared_2464_ = v_isSharedCheck_2484_;
goto v_resetjp_2462_;
}
else
{
lean_inc(v_a_2461_);
lean_dec(v___x_2460_);
v___x_2463_ = lean_box(0);
v_isShared_2464_ = v_isSharedCheck_2484_;
goto v_resetjp_2462_;
}
v_resetjp_2462_:
{
lean_object* v_fst_2465_; lean_object* v_snd_2466_; lean_object* v___x_2468_; uint8_t v_isShared_2469_; uint8_t v_isSharedCheck_2483_; 
v_fst_2465_ = lean_ctor_get(v_a_2461_, 0);
v_snd_2466_ = lean_ctor_get(v_a_2461_, 1);
v_isSharedCheck_2483_ = !lean_is_exclusive(v_a_2461_);
if (v_isSharedCheck_2483_ == 0)
{
v___x_2468_ = v_a_2461_;
v_isShared_2469_ = v_isSharedCheck_2483_;
goto v_resetjp_2467_;
}
else
{
lean_inc(v_snd_2466_);
lean_inc(v_fst_2465_);
lean_dec(v_a_2461_);
v___x_2468_ = lean_box(0);
v_isShared_2469_ = v_isSharedCheck_2483_;
goto v_resetjp_2467_;
}
v_resetjp_2467_:
{
lean_object* v___y_2471_; lean_object* v___x_2478_; 
v___x_2478_ = lp_TensorEngine_TensorEngine_Rules_Exp_maxList(v_fst_2465_);
if (lean_obj_tag(v___x_2478_) == 0)
{
lean_object* v___x_2479_; 
v___x_2479_ = lean_box(0);
v___y_2471_ = v___x_2479_;
goto v___jp_2470_;
}
else
{
lean_object* v_val_2480_; lean_object* v___x_2481_; lean_object* v___x_2482_; 
v_val_2480_ = lean_ctor_get(v___x_2478_, 0);
lean_inc(v_val_2480_);
lean_dec_ref_known(v___x_2478_, 1);
v___x_2481_ = lean_box(0);
v___x_2482_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2482_, 0, v_val_2480_);
lean_ctor_set(v___x_2482_, 1, v___x_2481_);
v___y_2471_ = v___x_2482_;
goto v___jp_2470_;
}
v___jp_2470_:
{
lean_object* v___x_2473_; 
if (v_isShared_2469_ == 0)
{
lean_ctor_set(v___x_2468_, 0, v___y_2471_);
v___x_2473_ = v___x_2468_;
goto v_reusejp_2472_;
}
else
{
lean_object* v_reuseFailAlloc_2477_; 
v_reuseFailAlloc_2477_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2477_, 0, v___y_2471_);
lean_ctor_set(v_reuseFailAlloc_2477_, 1, v_snd_2466_);
v___x_2473_ = v_reuseFailAlloc_2477_;
goto v_reusejp_2472_;
}
v_reusejp_2472_:
{
lean_object* v___x_2475_; 
if (v_isShared_2464_ == 0)
{
lean_ctor_set(v___x_2463_, 0, v___x_2473_);
v___x_2475_ = v___x_2463_;
goto v_reusejp_2474_;
}
else
{
lean_object* v_reuseFailAlloc_2476_; 
v_reuseFailAlloc_2476_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2476_, 0, v___x_2473_);
v___x_2475_ = v_reuseFailAlloc_2476_;
goto v_reusejp_2474_;
}
v_reusejp_2474_:
{
return v___x_2475_;
}
}
}
}
}
}
}
case 11:
{
lean_object* v_a_2485_; lean_object* v_b_2486_; lean_object* v___x_2487_; lean_object* v___x_2488_; 
v_a_2485_ = lean_ctor_get(v_x_2248_, 0);
lean_inc(v_a_2485_);
v_b_2486_ = lean_ctor_get(v_x_2248_, 1);
lean_inc(v_b_2486_);
lean_dec_ref_known(v_x_2248_, 2);
lean_inc_ref(v_env_2247_);
v___x_2487_ = lp_TensorEngine_TensorEngine_Rules_Env_atExact(v_env_2247_);
v___x_2488_ = lp_TensorEngine_TensorEngine_Rules_eval(v___x_2487_, v_a_2485_, v_a_2249_);
if (lean_obj_tag(v___x_2488_) == 0)
{
lean_dec(v_b_2486_);
lean_dec_ref(v_env_2247_);
return v___x_2488_;
}
else
{
lean_object* v_a_2489_; lean_object* v_fst_2490_; lean_object* v_snd_2491_; lean_object* v___x_2492_; 
v_a_2489_ = lean_ctor_get(v___x_2488_, 0);
lean_inc(v_a_2489_);
lean_dec_ref_known(v___x_2488_, 1);
v_fst_2490_ = lean_ctor_get(v_a_2489_, 0);
lean_inc(v_fst_2490_);
v_snd_2491_ = lean_ctor_get(v_a_2489_, 1);
lean_inc(v_snd_2491_);
lean_dec(v_a_2489_);
v___x_2492_ = lp_TensorEngine_TensorEngine_Rules_oneTerm(v_fst_2490_, v_snd_2491_);
if (lean_obj_tag(v___x_2492_) == 0)
{
lean_object* v_a_2493_; lean_object* v___x_2495_; uint8_t v_isShared_2496_; uint8_t v_isSharedCheck_2500_; 
lean_dec(v_b_2486_);
lean_dec_ref(v_env_2247_);
v_a_2493_ = lean_ctor_get(v___x_2492_, 0);
v_isSharedCheck_2500_ = !lean_is_exclusive(v___x_2492_);
if (v_isSharedCheck_2500_ == 0)
{
v___x_2495_ = v___x_2492_;
v_isShared_2496_ = v_isSharedCheck_2500_;
goto v_resetjp_2494_;
}
else
{
lean_inc(v_a_2493_);
lean_dec(v___x_2492_);
v___x_2495_ = lean_box(0);
v_isShared_2496_ = v_isSharedCheck_2500_;
goto v_resetjp_2494_;
}
v_resetjp_2494_:
{
lean_object* v___x_2498_; 
if (v_isShared_2496_ == 0)
{
v___x_2498_ = v___x_2495_;
goto v_reusejp_2497_;
}
else
{
lean_object* v_reuseFailAlloc_2499_; 
v_reuseFailAlloc_2499_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2499_, 0, v_a_2493_);
v___x_2498_ = v_reuseFailAlloc_2499_;
goto v_reusejp_2497_;
}
v_reusejp_2497_:
{
return v___x_2498_;
}
}
}
else
{
lean_object* v_a_2501_; lean_object* v_fst_2502_; lean_object* v_snd_2503_; lean_object* v___x_2504_; 
v_a_2501_ = lean_ctor_get(v___x_2492_, 0);
lean_inc(v_a_2501_);
lean_dec_ref_known(v___x_2492_, 1);
v_fst_2502_ = lean_ctor_get(v_a_2501_, 0);
lean_inc(v_fst_2502_);
v_snd_2503_ = lean_ctor_get(v_a_2501_, 1);
lean_inc(v_snd_2503_);
lean_dec(v_a_2501_);
v___x_2504_ = lp_TensorEngine_TensorEngine_Rules_eval(v_env_2247_, v_b_2486_, v_snd_2503_);
if (lean_obj_tag(v___x_2504_) == 0)
{
lean_dec(v_fst_2502_);
return v___x_2504_;
}
else
{
lean_object* v_a_2505_; lean_object* v_fst_2506_; lean_object* v_snd_2507_; lean_object* v___x_2509_; uint8_t v_isShared_2510_; uint8_t v_isSharedCheck_2544_; 
v_a_2505_ = lean_ctor_get(v___x_2504_, 0);
lean_inc(v_a_2505_);
lean_dec_ref_known(v___x_2504_, 1);
v_fst_2506_ = lean_ctor_get(v_a_2505_, 0);
v_snd_2507_ = lean_ctor_get(v_a_2505_, 1);
v_isSharedCheck_2544_ = !lean_is_exclusive(v_a_2505_);
if (v_isSharedCheck_2544_ == 0)
{
v___x_2509_ = v_a_2505_;
v_isShared_2510_ = v_isSharedCheck_2544_;
goto v_resetjp_2508_;
}
else
{
lean_inc(v_snd_2507_);
lean_inc(v_fst_2506_);
lean_dec(v_a_2505_);
v___x_2509_ = lean_box(0);
v_isShared_2510_ = v_isSharedCheck_2544_;
goto v_resetjp_2508_;
}
v_resetjp_2508_:
{
lean_object* v___x_2511_; 
v___x_2511_ = lp_TensorEngine_TensorEngine_Rules_oneTerm(v_fst_2506_, v_snd_2507_);
if (lean_obj_tag(v___x_2511_) == 0)
{
lean_object* v_a_2512_; lean_object* v___x_2514_; uint8_t v_isShared_2515_; uint8_t v_isSharedCheck_2519_; 
lean_del_object(v___x_2509_);
lean_dec(v_fst_2502_);
v_a_2512_ = lean_ctor_get(v___x_2511_, 0);
v_isSharedCheck_2519_ = !lean_is_exclusive(v___x_2511_);
if (v_isSharedCheck_2519_ == 0)
{
v___x_2514_ = v___x_2511_;
v_isShared_2515_ = v_isSharedCheck_2519_;
goto v_resetjp_2513_;
}
else
{
lean_inc(v_a_2512_);
lean_dec(v___x_2511_);
v___x_2514_ = lean_box(0);
v_isShared_2515_ = v_isSharedCheck_2519_;
goto v_resetjp_2513_;
}
v_resetjp_2513_:
{
lean_object* v___x_2517_; 
if (v_isShared_2515_ == 0)
{
v___x_2517_ = v___x_2514_;
goto v_reusejp_2516_;
}
else
{
lean_object* v_reuseFailAlloc_2518_; 
v_reuseFailAlloc_2518_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2518_, 0, v_a_2512_);
v___x_2517_ = v_reuseFailAlloc_2518_;
goto v_reusejp_2516_;
}
v_reusejp_2516_:
{
return v___x_2517_;
}
}
}
else
{
lean_object* v_a_2520_; lean_object* v___x_2522_; uint8_t v_isShared_2523_; uint8_t v_isSharedCheck_2543_; 
v_a_2520_ = lean_ctor_get(v___x_2511_, 0);
v_isSharedCheck_2543_ = !lean_is_exclusive(v___x_2511_);
if (v_isSharedCheck_2543_ == 0)
{
v___x_2522_ = v___x_2511_;
v_isShared_2523_ = v_isSharedCheck_2543_;
goto v_resetjp_2521_;
}
else
{
lean_inc(v_a_2520_);
lean_dec(v___x_2511_);
v___x_2522_ = lean_box(0);
v_isShared_2523_ = v_isSharedCheck_2543_;
goto v_resetjp_2521_;
}
v_resetjp_2521_:
{
lean_object* v_fst_2524_; lean_object* v_snd_2525_; lean_object* v___x_2527_; uint8_t v_isShared_2528_; uint8_t v_isSharedCheck_2542_; 
v_fst_2524_ = lean_ctor_get(v_a_2520_, 0);
v_snd_2525_ = lean_ctor_get(v_a_2520_, 1);
v_isSharedCheck_2542_ = !lean_is_exclusive(v_a_2520_);
if (v_isSharedCheck_2542_ == 0)
{
v___x_2527_ = v_a_2520_;
v_isShared_2528_ = v_isSharedCheck_2542_;
goto v_resetjp_2526_;
}
else
{
lean_inc(v_snd_2525_);
lean_inc(v_fst_2524_);
lean_dec(v_a_2520_);
v___x_2527_ = lean_box(0);
v_isShared_2528_ = v_isSharedCheck_2542_;
goto v_resetjp_2526_;
}
v_resetjp_2526_:
{
lean_object* v___y_2530_; uint8_t v___x_2541_; 
lean_inc(v_fst_2524_);
lean_inc(v_fst_2502_);
v___x_2541_ = lp_TensorEngine_TensorEngine_Rules_Exp_le(v_fst_2502_, v_fst_2524_);
if (v___x_2541_ == 0)
{
lean_dec(v_fst_2502_);
v___y_2530_ = v_fst_2524_;
goto v___jp_2529_;
}
else
{
lean_dec(v_fst_2524_);
v___y_2530_ = v_fst_2502_;
goto v___jp_2529_;
}
v___jp_2529_:
{
lean_object* v___x_2531_; lean_object* v___x_2533_; 
v___x_2531_ = lean_box(0);
if (v_isShared_2510_ == 0)
{
lean_ctor_set_tag(v___x_2509_, 1);
lean_ctor_set(v___x_2509_, 1, v___x_2531_);
lean_ctor_set(v___x_2509_, 0, v___y_2530_);
v___x_2533_ = v___x_2509_;
goto v_reusejp_2532_;
}
else
{
lean_object* v_reuseFailAlloc_2540_; 
v_reuseFailAlloc_2540_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2540_, 0, v___y_2530_);
lean_ctor_set(v_reuseFailAlloc_2540_, 1, v___x_2531_);
v___x_2533_ = v_reuseFailAlloc_2540_;
goto v_reusejp_2532_;
}
v_reusejp_2532_:
{
lean_object* v___x_2535_; 
if (v_isShared_2528_ == 0)
{
lean_ctor_set(v___x_2527_, 0, v___x_2533_);
v___x_2535_ = v___x_2527_;
goto v_reusejp_2534_;
}
else
{
lean_object* v_reuseFailAlloc_2539_; 
v_reuseFailAlloc_2539_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2539_, 0, v___x_2533_);
lean_ctor_set(v_reuseFailAlloc_2539_, 1, v_snd_2525_);
v___x_2535_ = v_reuseFailAlloc_2539_;
goto v_reusejp_2534_;
}
v_reusejp_2534_:
{
lean_object* v___x_2537_; 
if (v_isShared_2523_ == 0)
{
lean_ctor_set(v___x_2522_, 0, v___x_2535_);
v___x_2537_ = v___x_2522_;
goto v_reusejp_2536_;
}
else
{
lean_object* v_reuseFailAlloc_2538_; 
v_reuseFailAlloc_2538_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2538_, 0, v___x_2535_);
v___x_2537_ = v_reuseFailAlloc_2538_;
goto v_reusejp_2536_;
}
v_reusejp_2536_:
{
return v___x_2537_;
}
}
}
}
}
}
}
}
}
}
}
}
case 12:
{
lean_object* v_a_2545_; lean_object* v_b_2546_; lean_object* v___x_2547_; 
v_a_2545_ = lean_ctor_get(v_x_2248_, 0);
lean_inc(v_a_2545_);
v_b_2546_ = lean_ctor_get(v_x_2248_, 1);
lean_inc(v_b_2546_);
lean_dec_ref_known(v_x_2248_, 2);
lean_inc_ref(v_env_2247_);
v___x_2547_ = lp_TensorEngine_TensorEngine_Rules_eval(v_env_2247_, v_a_2545_, v_a_2249_);
if (lean_obj_tag(v___x_2547_) == 0)
{
lean_dec(v_b_2546_);
lean_dec_ref(v_env_2247_);
return v___x_2547_;
}
else
{
lean_object* v_a_2548_; lean_object* v_fst_2549_; lean_object* v_snd_2550_; uint8_t v___x_2551_; 
v_a_2548_ = lean_ctor_get(v___x_2547_, 0);
lean_inc(v_a_2548_);
v_fst_2549_ = lean_ctor_get(v_a_2548_, 0);
lean_inc(v_fst_2549_);
v_snd_2550_ = lean_ctor_get(v_a_2548_, 1);
lean_inc(v_snd_2550_);
lean_dec(v_a_2548_);
v___x_2551_ = l_List_isEmpty___redArg(v_fst_2549_);
lean_dec(v_fst_2549_);
if (v___x_2551_ == 0)
{
lean_dec(v_snd_2550_);
lean_dec(v_b_2546_);
lean_dec_ref(v_env_2247_);
return v___x_2547_;
}
else
{
lean_dec_ref_known(v___x_2547_, 1);
v_x_2248_ = v_b_2546_;
v_a_2249_ = v_snd_2550_;
goto _start;
}
}
}
case 13:
{
lean_object* v_c_2553_; lean_object* v_args_2554_; uint8_t v_present_2555_; lean_object* v___x_2556_; 
v_c_2553_ = lean_ctor_get(v_x_2248_, 0);
lean_inc_ref(v_c_2553_);
v_args_2554_ = lean_ctor_get(v_x_2248_, 1);
lean_inc(v_args_2554_);
v_present_2555_ = lean_ctor_get_uint8(v_x_2248_, sizeof(void*)*2);
lean_dec_ref_known(v_x_2248_, 2);
v___x_2556_ = lp_TensorEngine_TensorEngine_Rules_evalArgs(v_env_2247_, v_args_2554_, v_a_2249_);
if (lean_obj_tag(v___x_2556_) == 0)
{
lean_object* v_a_2557_; lean_object* v___x_2559_; uint8_t v_isShared_2560_; uint8_t v_isSharedCheck_2564_; 
lean_dec_ref(v_c_2553_);
v_a_2557_ = lean_ctor_get(v___x_2556_, 0);
v_isSharedCheck_2564_ = !lean_is_exclusive(v___x_2556_);
if (v_isSharedCheck_2564_ == 0)
{
v___x_2559_ = v___x_2556_;
v_isShared_2560_ = v_isSharedCheck_2564_;
goto v_resetjp_2558_;
}
else
{
lean_inc(v_a_2557_);
lean_dec(v___x_2556_);
v___x_2559_ = lean_box(0);
v_isShared_2560_ = v_isSharedCheck_2564_;
goto v_resetjp_2558_;
}
v_resetjp_2558_:
{
lean_object* v___x_2562_; 
if (v_isShared_2560_ == 0)
{
v___x_2562_ = v___x_2559_;
goto v_reusejp_2561_;
}
else
{
lean_object* v_reuseFailAlloc_2563_; 
v_reuseFailAlloc_2563_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2563_, 0, v_a_2557_);
v___x_2562_ = v_reuseFailAlloc_2563_;
goto v_reusejp_2561_;
}
v_reusejp_2561_:
{
return v___x_2562_;
}
}
}
else
{
lean_object* v_a_2565_; lean_object* v_fst_2566_; lean_object* v_snd_2567_; lean_object* v___x_2568_; 
v_a_2565_ = lean_ctor_get(v___x_2556_, 0);
lean_inc(v_a_2565_);
lean_dec_ref_known(v___x_2556_, 1);
v_fst_2566_ = lean_ctor_get(v_a_2565_, 0);
lean_inc(v_fst_2566_);
v_snd_2567_ = lean_ctor_get(v_a_2565_, 1);
lean_inc(v_snd_2567_);
lean_dec(v_a_2565_);
v___x_2568_ = lp_TensorEngine_TensorEngine_Rules_claimTerms(v_c_2553_, v_fst_2566_, v_present_2555_, v_snd_2567_);
return v___x_2568_;
}
}
case 14:
{
lean_object* v_e_2569_; lean_object* v_i_2570_; lean_object* v_count_2571_; lean_object* v___x_2572_; 
v_e_2569_ = lean_ctor_get(v_x_2248_, 0);
lean_inc(v_e_2569_);
v_i_2570_ = lean_ctor_get(v_x_2248_, 1);
lean_inc(v_i_2570_);
v_count_2571_ = lean_ctor_get(v_x_2248_, 2);
lean_inc(v_count_2571_);
lean_dec_ref_known(v_x_2248_, 3);
v___x_2572_ = lp_TensorEngine_TensorEngine_Rules_eval(v_env_2247_, v_e_2569_, v_a_2249_);
if (lean_obj_tag(v___x_2572_) == 0)
{
lean_dec(v_count_2571_);
lean_dec(v_i_2570_);
return v___x_2572_;
}
else
{
lean_object* v_a_2573_; lean_object* v___x_2575_; uint8_t v_isShared_2576_; uint8_t v_isSharedCheck_2634_; 
v_a_2573_ = lean_ctor_get(v___x_2572_, 0);
v_isSharedCheck_2634_ = !lean_is_exclusive(v___x_2572_);
if (v_isSharedCheck_2634_ == 0)
{
v___x_2575_ = v___x_2572_;
v_isShared_2576_ = v_isSharedCheck_2634_;
goto v_resetjp_2574_;
}
else
{
lean_inc(v_a_2573_);
lean_dec(v___x_2572_);
v___x_2575_ = lean_box(0);
v_isShared_2576_ = v_isSharedCheck_2634_;
goto v_resetjp_2574_;
}
v_resetjp_2574_:
{
lean_object* v_fst_2577_; lean_object* v_snd_2578_; lean_object* v___x_2580_; uint8_t v_isShared_2581_; uint8_t v_isSharedCheck_2633_; 
v_fst_2577_ = lean_ctor_get(v_a_2573_, 0);
v_snd_2578_ = lean_ctor_get(v_a_2573_, 1);
v_isSharedCheck_2633_ = !lean_is_exclusive(v_a_2573_);
if (v_isSharedCheck_2633_ == 0)
{
v___x_2580_ = v_a_2573_;
v_isShared_2581_ = v_isSharedCheck_2633_;
goto v_resetjp_2579_;
}
else
{
lean_inc(v_snd_2578_);
lean_inc(v_fst_2577_);
lean_dec(v_a_2573_);
v___x_2580_ = lean_box(0);
v_isShared_2581_ = v_isSharedCheck_2633_;
goto v_resetjp_2579_;
}
v_resetjp_2579_:
{
if (lean_obj_tag(v_count_2571_) == 1)
{
lean_object* v_val_2616_; lean_object* v___x_2617_; uint8_t v___x_2618_; 
v_val_2616_ = lean_ctor_get(v_count_2571_, 0);
lean_inc(v_val_2616_);
lean_dec_ref_known(v_count_2571_, 1);
v___x_2617_ = l_List_lengthTR___redArg(v_fst_2577_);
v___x_2618_ = lean_nat_dec_eq(v___x_2617_, v_val_2616_);
if (v___x_2618_ == 0)
{
lean_object* v___x_2619_; lean_object* v___x_2620_; lean_object* v___x_2621_; lean_object* v___x_2622_; lean_object* v___x_2623_; lean_object* v___x_2624_; lean_object* v___x_2625_; lean_object* v___x_2626_; lean_object* v___x_2627_; lean_object* v___x_2628_; lean_object* v___x_2629_; lean_object* v___x_2631_; 
lean_del_object(v___x_2580_);
lean_dec(v_snd_2578_);
lean_dec(v_fst_2577_);
v___x_2619_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_eval___closed__4));
v___x_2620_ = l_Nat_reprFast(v_i_2570_);
v___x_2621_ = lean_string_append(v___x_2619_, v___x_2620_);
lean_dec_ref(v___x_2620_);
v___x_2622_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_eval___closed__5));
v___x_2623_ = lean_string_append(v___x_2621_, v___x_2622_);
v___x_2624_ = l_Nat_reprFast(v___x_2617_);
v___x_2625_ = lean_string_append(v___x_2623_, v___x_2624_);
lean_dec_ref(v___x_2624_);
v___x_2626_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_eval___closed__6));
v___x_2627_ = lean_string_append(v___x_2625_, v___x_2626_);
v___x_2628_ = l_Nat_reprFast(v_val_2616_);
v___x_2629_ = lean_string_append(v___x_2627_, v___x_2628_);
lean_dec_ref(v___x_2628_);
if (v_isShared_2576_ == 0)
{
lean_ctor_set_tag(v___x_2575_, 0);
lean_ctor_set(v___x_2575_, 0, v___x_2629_);
v___x_2631_ = v___x_2575_;
goto v_reusejp_2630_;
}
else
{
lean_object* v_reuseFailAlloc_2632_; 
v_reuseFailAlloc_2632_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2632_, 0, v___x_2629_);
v___x_2631_ = v_reuseFailAlloc_2632_;
goto v_reusejp_2630_;
}
v_reusejp_2630_:
{
return v___x_2631_;
}
}
else
{
lean_dec(v___x_2617_);
lean_dec(v_val_2616_);
lean_del_object(v___x_2575_);
goto v___jp_2582_;
}
}
else
{
lean_del_object(v___x_2575_);
lean_dec(v_count_2571_);
goto v___jp_2582_;
}
v___jp_2582_:
{
lean_object* v___x_2583_; lean_object* v___x_2584_; lean_object* v___x_2585_; lean_object* v___x_2586_; 
v___x_2583_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_eval___closed__4));
lean_inc(v_i_2570_);
v___x_2584_ = l_Nat_reprFast(v_i_2570_);
v___x_2585_ = lean_string_append(v___x_2583_, v___x_2584_);
lean_dec_ref(v___x_2584_);
v___x_2586_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_fst_2577_, v_i_2570_, v___x_2585_, v_snd_2578_);
lean_dec_ref(v___x_2585_);
lean_dec(v_fst_2577_);
if (lean_obj_tag(v___x_2586_) == 0)
{
lean_object* v_a_2587_; lean_object* v___x_2589_; uint8_t v_isShared_2590_; uint8_t v_isSharedCheck_2594_; 
lean_del_object(v___x_2580_);
v_a_2587_ = lean_ctor_get(v___x_2586_, 0);
v_isSharedCheck_2594_ = !lean_is_exclusive(v___x_2586_);
if (v_isSharedCheck_2594_ == 0)
{
v___x_2589_ = v___x_2586_;
v_isShared_2590_ = v_isSharedCheck_2594_;
goto v_resetjp_2588_;
}
else
{
lean_inc(v_a_2587_);
lean_dec(v___x_2586_);
v___x_2589_ = lean_box(0);
v_isShared_2590_ = v_isSharedCheck_2594_;
goto v_resetjp_2588_;
}
v_resetjp_2588_:
{
lean_object* v___x_2592_; 
if (v_isShared_2590_ == 0)
{
v___x_2592_ = v___x_2589_;
goto v_reusejp_2591_;
}
else
{
lean_object* v_reuseFailAlloc_2593_; 
v_reuseFailAlloc_2593_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2593_, 0, v_a_2587_);
v___x_2592_ = v_reuseFailAlloc_2593_;
goto v_reusejp_2591_;
}
v_reusejp_2591_:
{
return v___x_2592_;
}
}
}
else
{
lean_object* v_a_2595_; lean_object* v___x_2597_; uint8_t v_isShared_2598_; uint8_t v_isSharedCheck_2615_; 
v_a_2595_ = lean_ctor_get(v___x_2586_, 0);
v_isSharedCheck_2615_ = !lean_is_exclusive(v___x_2586_);
if (v_isSharedCheck_2615_ == 0)
{
v___x_2597_ = v___x_2586_;
v_isShared_2598_ = v_isSharedCheck_2615_;
goto v_resetjp_2596_;
}
else
{
lean_inc(v_a_2595_);
lean_dec(v___x_2586_);
v___x_2597_ = lean_box(0);
v_isShared_2598_ = v_isSharedCheck_2615_;
goto v_resetjp_2596_;
}
v_resetjp_2596_:
{
lean_object* v_fst_2599_; lean_object* v_snd_2600_; lean_object* v___x_2602_; uint8_t v_isShared_2603_; uint8_t v_isSharedCheck_2614_; 
v_fst_2599_ = lean_ctor_get(v_a_2595_, 0);
v_snd_2600_ = lean_ctor_get(v_a_2595_, 1);
v_isSharedCheck_2614_ = !lean_is_exclusive(v_a_2595_);
if (v_isSharedCheck_2614_ == 0)
{
v___x_2602_ = v_a_2595_;
v_isShared_2603_ = v_isSharedCheck_2614_;
goto v_resetjp_2601_;
}
else
{
lean_inc(v_snd_2600_);
lean_inc(v_fst_2599_);
lean_dec(v_a_2595_);
v___x_2602_ = lean_box(0);
v_isShared_2603_ = v_isSharedCheck_2614_;
goto v_resetjp_2601_;
}
v_resetjp_2601_:
{
lean_object* v___x_2604_; lean_object* v___x_2606_; 
v___x_2604_ = lean_box(0);
if (v_isShared_2581_ == 0)
{
lean_ctor_set_tag(v___x_2580_, 1);
lean_ctor_set(v___x_2580_, 1, v___x_2604_);
lean_ctor_set(v___x_2580_, 0, v_fst_2599_);
v___x_2606_ = v___x_2580_;
goto v_reusejp_2605_;
}
else
{
lean_object* v_reuseFailAlloc_2613_; 
v_reuseFailAlloc_2613_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2613_, 0, v_fst_2599_);
lean_ctor_set(v_reuseFailAlloc_2613_, 1, v___x_2604_);
v___x_2606_ = v_reuseFailAlloc_2613_;
goto v_reusejp_2605_;
}
v_reusejp_2605_:
{
lean_object* v___x_2608_; 
if (v_isShared_2603_ == 0)
{
lean_ctor_set(v___x_2602_, 0, v___x_2606_);
v___x_2608_ = v___x_2602_;
goto v_reusejp_2607_;
}
else
{
lean_object* v_reuseFailAlloc_2612_; 
v_reuseFailAlloc_2612_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2612_, 0, v___x_2606_);
lean_ctor_set(v_reuseFailAlloc_2612_, 1, v_snd_2600_);
v___x_2608_ = v_reuseFailAlloc_2612_;
goto v_reusejp_2607_;
}
v_reusejp_2607_:
{
lean_object* v___x_2610_; 
if (v_isShared_2598_ == 0)
{
lean_ctor_set(v___x_2597_, 0, v___x_2608_);
v___x_2610_ = v___x_2597_;
goto v_reusejp_2609_;
}
else
{
lean_object* v_reuseFailAlloc_2611_; 
v_reuseFailAlloc_2611_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2611_, 0, v___x_2608_);
v___x_2610_ = v_reuseFailAlloc_2611_;
goto v_reusejp_2609_;
}
v_reusejp_2609_:
{
return v___x_2610_;
}
}
}
}
}
}
}
}
}
}
}
case 15:
{
lean_object* v_c_2635_; lean_object* v_a_2636_; lean_object* v_b_2637_; lean_object* v___x_2638_; 
v_c_2635_ = lean_ctor_get(v_x_2248_, 0);
lean_inc_ref(v_c_2635_);
v_a_2636_ = lean_ctor_get(v_x_2248_, 1);
lean_inc(v_a_2636_);
v_b_2637_ = lean_ctor_get(v_x_2248_, 2);
lean_inc(v_b_2637_);
lean_dec_ref_known(v_x_2248_, 3);
lean_inc_ref(v_env_2247_);
v___x_2638_ = lp_TensorEngine_TensorEngine_Rules_holds(v_env_2247_, v_c_2635_, v_a_2249_);
if (lean_obj_tag(v___x_2638_) == 0)
{
lean_object* v_a_2639_; lean_object* v___x_2641_; uint8_t v_isShared_2642_; uint8_t v_isSharedCheck_2646_; 
lean_dec(v_b_2637_);
lean_dec(v_a_2636_);
lean_dec_ref(v_env_2247_);
v_a_2639_ = lean_ctor_get(v___x_2638_, 0);
v_isSharedCheck_2646_ = !lean_is_exclusive(v___x_2638_);
if (v_isSharedCheck_2646_ == 0)
{
v___x_2641_ = v___x_2638_;
v_isShared_2642_ = v_isSharedCheck_2646_;
goto v_resetjp_2640_;
}
else
{
lean_inc(v_a_2639_);
lean_dec(v___x_2638_);
v___x_2641_ = lean_box(0);
v_isShared_2642_ = v_isSharedCheck_2646_;
goto v_resetjp_2640_;
}
v_resetjp_2640_:
{
lean_object* v___x_2644_; 
if (v_isShared_2642_ == 0)
{
v___x_2644_ = v___x_2641_;
goto v_reusejp_2643_;
}
else
{
lean_object* v_reuseFailAlloc_2645_; 
v_reuseFailAlloc_2645_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2645_, 0, v_a_2639_);
v___x_2644_ = v_reuseFailAlloc_2645_;
goto v_reusejp_2643_;
}
v_reusejp_2643_:
{
return v___x_2644_;
}
}
}
else
{
lean_object* v_a_2647_; lean_object* v_fst_2648_; uint8_t v___x_2649_; 
v_a_2647_ = lean_ctor_get(v___x_2638_, 0);
lean_inc(v_a_2647_);
lean_dec_ref_known(v___x_2638_, 1);
v_fst_2648_ = lean_ctor_get(v_a_2647_, 0);
v___x_2649_ = lean_unbox(v_fst_2648_);
if (v___x_2649_ == 0)
{
lean_object* v_snd_2650_; 
lean_dec(v_a_2636_);
v_snd_2650_ = lean_ctor_get(v_a_2647_, 1);
lean_inc(v_snd_2650_);
lean_dec(v_a_2647_);
v_x_2248_ = v_b_2637_;
v_a_2249_ = v_snd_2650_;
goto _start;
}
else
{
lean_object* v_snd_2652_; 
lean_dec(v_b_2637_);
v_snd_2652_ = lean_ctor_get(v_a_2647_, 1);
lean_inc(v_snd_2652_);
lean_dec(v_a_2647_);
v_x_2248_ = v_a_2636_;
v_a_2249_ = v_snd_2652_;
goto _start;
}
}
}
case 16:
{
lean_object* v_s_2654_; lean_object* v_cases_2655_; lean_object* v___x_2656_; 
v_s_2654_ = lean_ctor_get(v_x_2248_, 0);
lean_inc_ref(v_s_2654_);
v_cases_2655_ = lean_ctor_get(v_x_2248_, 1);
lean_inc(v_cases_2655_);
lean_dec_ref_known(v_x_2248_, 2);
lean_inc_ref(v_env_2247_);
v___x_2656_ = lp_TensorEngine_TensorEngine_Rules_Env_str(v_env_2247_, v_s_2654_, v_a_2249_);
if (lean_obj_tag(v___x_2656_) == 0)
{
lean_object* v_a_2657_; lean_object* v___x_2659_; uint8_t v_isShared_2660_; uint8_t v_isSharedCheck_2664_; 
lean_dec(v_cases_2655_);
lean_dec_ref(v_env_2247_);
v_a_2657_ = lean_ctor_get(v___x_2656_, 0);
v_isSharedCheck_2664_ = !lean_is_exclusive(v___x_2656_);
if (v_isSharedCheck_2664_ == 0)
{
v___x_2659_ = v___x_2656_;
v_isShared_2660_ = v_isSharedCheck_2664_;
goto v_resetjp_2658_;
}
else
{
lean_inc(v_a_2657_);
lean_dec(v___x_2656_);
v___x_2659_ = lean_box(0);
v_isShared_2660_ = v_isSharedCheck_2664_;
goto v_resetjp_2658_;
}
v_resetjp_2658_:
{
lean_object* v___x_2662_; 
if (v_isShared_2660_ == 0)
{
v___x_2662_ = v___x_2659_;
goto v_reusejp_2661_;
}
else
{
lean_object* v_reuseFailAlloc_2663_; 
v_reuseFailAlloc_2663_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2663_, 0, v_a_2657_);
v___x_2662_ = v_reuseFailAlloc_2663_;
goto v_reusejp_2661_;
}
v_reusejp_2661_:
{
return v___x_2662_;
}
}
}
else
{
lean_object* v_a_2665_; lean_object* v_fst_2666_; lean_object* v_snd_2667_; lean_object* v___x_2668_; 
v_a_2665_ = lean_ctor_get(v___x_2656_, 0);
lean_inc(v_a_2665_);
lean_dec_ref_known(v___x_2656_, 1);
v_fst_2666_ = lean_ctor_get(v_a_2665_, 0);
lean_inc(v_fst_2666_);
v_snd_2667_ = lean_ctor_get(v_a_2665_, 1);
lean_inc(v_snd_2667_);
lean_dec(v_a_2665_);
v___x_2668_ = lp_TensorEngine_TensorEngine_Rules_evalCase(v_env_2247_, v_fst_2666_, v_cases_2655_, v_snd_2667_);
lean_dec(v_fst_2666_);
return v___x_2668_;
}
}
case 17:
{
lean_object* v_e_2669_; lean_object* v_what_2670_; lean_object* v___x_2671_; 
v_e_2669_ = lean_ctor_get(v_x_2248_, 0);
lean_inc(v_e_2669_);
v_what_2670_ = lean_ctor_get(v_x_2248_, 1);
lean_inc_ref(v_what_2670_);
lean_dec_ref_known(v_x_2248_, 2);
v___x_2671_ = lp_TensorEngine_TensorEngine_Rules_eval(v_env_2247_, v_e_2669_, v_a_2249_);
if (lean_obj_tag(v___x_2671_) == 0)
{
lean_dec_ref(v_what_2670_);
return v___x_2671_;
}
else
{
lean_object* v_a_2672_; lean_object* v_fst_2673_; uint8_t v___x_2674_; 
v_a_2672_ = lean_ctor_get(v___x_2671_, 0);
lean_inc(v_a_2672_);
v_fst_2673_ = lean_ctor_get(v_a_2672_, 0);
lean_inc(v_fst_2673_);
lean_dec(v_a_2672_);
v___x_2674_ = l_List_isEmpty___redArg(v_fst_2673_);
lean_dec(v_fst_2673_);
if (v___x_2674_ == 0)
{
lean_dec_ref(v_what_2670_);
return v___x_2671_;
}
else
{
lean_object* v___x_2676_; uint8_t v_isShared_2677_; uint8_t v_isSharedCheck_2683_; 
v_isSharedCheck_2683_ = !lean_is_exclusive(v___x_2671_);
if (v_isSharedCheck_2683_ == 0)
{
lean_object* v_unused_2684_; 
v_unused_2684_ = lean_ctor_get(v___x_2671_, 0);
lean_dec(v_unused_2684_);
v___x_2676_ = v___x_2671_;
v_isShared_2677_ = v_isSharedCheck_2683_;
goto v_resetjp_2675_;
}
else
{
lean_dec(v___x_2671_);
v___x_2676_ = lean_box(0);
v_isShared_2677_ = v_isSharedCheck_2683_;
goto v_resetjp_2675_;
}
v_resetjp_2675_:
{
lean_object* v___x_2678_; lean_object* v___x_2679_; lean_object* v___x_2681_; 
v___x_2678_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_eval___closed__7));
v___x_2679_ = lean_string_append(v___x_2678_, v_what_2670_);
lean_dec_ref(v_what_2670_);
if (v_isShared_2677_ == 0)
{
lean_ctor_set_tag(v___x_2676_, 0);
lean_ctor_set(v___x_2676_, 0, v___x_2679_);
v___x_2681_ = v___x_2676_;
goto v_reusejp_2680_;
}
else
{
lean_object* v_reuseFailAlloc_2682_; 
v_reuseFailAlloc_2682_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2682_, 0, v___x_2679_);
v___x_2681_ = v_reuseFailAlloc_2682_;
goto v_reusejp_2680_;
}
v_reusejp_2680_:
{
return v___x_2681_;
}
}
}
}
}
case 18:
{
lean_object* v_name_2685_; lean_object* v_value_2686_; lean_object* v_body_2687_; lean_object* v___x_2688_; 
v_name_2685_ = lean_ctor_get(v_x_2248_, 0);
lean_inc_ref(v_name_2685_);
v_value_2686_ = lean_ctor_get(v_x_2248_, 1);
lean_inc(v_value_2686_);
v_body_2687_ = lean_ctor_get(v_x_2248_, 2);
lean_inc(v_body_2687_);
lean_dec_ref_known(v_x_2248_, 3);
lean_inc_ref(v_env_2247_);
v___x_2688_ = lp_TensorEngine_TensorEngine_Rules_eval(v_env_2247_, v_value_2686_, v_a_2249_);
if (lean_obj_tag(v___x_2688_) == 0)
{
lean_dec(v_body_2687_);
lean_dec_ref(v_name_2685_);
lean_dec_ref(v_env_2247_);
return v___x_2688_;
}
else
{
lean_object* v_a_2689_; lean_object* v_fst_2690_; lean_object* v_snd_2691_; lean_object* v___x_2693_; uint8_t v_isShared_2694_; uint8_t v_isSharedCheck_2714_; 
v_a_2689_ = lean_ctor_get(v___x_2688_, 0);
lean_inc(v_a_2689_);
lean_dec_ref_known(v___x_2688_, 1);
v_fst_2690_ = lean_ctor_get(v_a_2689_, 0);
v_snd_2691_ = lean_ctor_get(v_a_2689_, 1);
v_isSharedCheck_2714_ = !lean_is_exclusive(v_a_2689_);
if (v_isSharedCheck_2714_ == 0)
{
v___x_2693_ = v_a_2689_;
v_isShared_2694_ = v_isSharedCheck_2714_;
goto v_resetjp_2692_;
}
else
{
lean_inc(v_snd_2691_);
lean_inc(v_fst_2690_);
lean_dec(v_a_2689_);
v___x_2693_ = lean_box(0);
v_isShared_2694_ = v_isSharedCheck_2714_;
goto v_resetjp_2692_;
}
v_resetjp_2692_:
{
lean_object* v_op_2695_; lean_object* v_xs_2696_; lean_object* v_dxs_2697_; lean_object* v_g_2698_; lean_object* v_p_2699_; lean_object* v_ctx_2700_; lean_object* v_bound_2701_; lean_object* v___x_2703_; uint8_t v_isShared_2704_; uint8_t v_isSharedCheck_2713_; 
v_op_2695_ = lean_ctor_get(v_env_2247_, 0);
v_xs_2696_ = lean_ctor_get(v_env_2247_, 1);
v_dxs_2697_ = lean_ctor_get(v_env_2247_, 2);
v_g_2698_ = lean_ctor_get(v_env_2247_, 3);
v_p_2699_ = lean_ctor_get(v_env_2247_, 4);
v_ctx_2700_ = lean_ctor_get(v_env_2247_, 5);
v_bound_2701_ = lean_ctor_get(v_env_2247_, 6);
v_isSharedCheck_2713_ = !lean_is_exclusive(v_env_2247_);
if (v_isSharedCheck_2713_ == 0)
{
v___x_2703_ = v_env_2247_;
v_isShared_2704_ = v_isSharedCheck_2713_;
goto v_resetjp_2702_;
}
else
{
lean_inc(v_bound_2701_);
lean_inc(v_ctx_2700_);
lean_inc(v_p_2699_);
lean_inc(v_g_2698_);
lean_inc(v_dxs_2697_);
lean_inc(v_xs_2696_);
lean_inc(v_op_2695_);
lean_dec(v_env_2247_);
v___x_2703_ = lean_box(0);
v_isShared_2704_ = v_isSharedCheck_2713_;
goto v_resetjp_2702_;
}
v_resetjp_2702_:
{
lean_object* v___x_2706_; 
if (v_isShared_2694_ == 0)
{
lean_ctor_set(v___x_2693_, 1, v_fst_2690_);
lean_ctor_set(v___x_2693_, 0, v_name_2685_);
v___x_2706_ = v___x_2693_;
goto v_reusejp_2705_;
}
else
{
lean_object* v_reuseFailAlloc_2712_; 
v_reuseFailAlloc_2712_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2712_, 0, v_name_2685_);
lean_ctor_set(v_reuseFailAlloc_2712_, 1, v_fst_2690_);
v___x_2706_ = v_reuseFailAlloc_2712_;
goto v_reusejp_2705_;
}
v_reusejp_2705_:
{
lean_object* v___x_2707_; lean_object* v___x_2709_; 
v___x_2707_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2707_, 0, v___x_2706_);
lean_ctor_set(v___x_2707_, 1, v_bound_2701_);
if (v_isShared_2704_ == 0)
{
lean_ctor_set(v___x_2703_, 6, v___x_2707_);
v___x_2709_ = v___x_2703_;
goto v_reusejp_2708_;
}
else
{
lean_object* v_reuseFailAlloc_2711_; 
v_reuseFailAlloc_2711_ = lean_alloc_ctor(0, 7, 0);
lean_ctor_set(v_reuseFailAlloc_2711_, 0, v_op_2695_);
lean_ctor_set(v_reuseFailAlloc_2711_, 1, v_xs_2696_);
lean_ctor_set(v_reuseFailAlloc_2711_, 2, v_dxs_2697_);
lean_ctor_set(v_reuseFailAlloc_2711_, 3, v_g_2698_);
lean_ctor_set(v_reuseFailAlloc_2711_, 4, v_p_2699_);
lean_ctor_set(v_reuseFailAlloc_2711_, 5, v_ctx_2700_);
lean_ctor_set(v_reuseFailAlloc_2711_, 6, v___x_2707_);
v___x_2709_ = v_reuseFailAlloc_2711_;
goto v_reusejp_2708_;
}
v_reusejp_2708_:
{
v_env_2247_ = v___x_2709_;
v_x_2248_ = v_body_2687_;
v_a_2249_ = v_snd_2691_;
goto _start;
}
}
}
}
}
}
case 19:
{
lean_object* v_name_2715_; lean_object* v___y_2717_; lean_object* v_bound_2721_; lean_object* v___x_2722_; 
v_name_2715_ = lean_ctor_get(v_x_2248_, 0);
lean_inc_ref(v_name_2715_);
lean_dec_ref_known(v_x_2248_, 1);
v_bound_2721_ = lean_ctor_get(v_env_2247_, 6);
lean_inc(v_bound_2721_);
lean_dec_ref(v_env_2247_);
v___x_2722_ = lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_eval_spec__4(v_name_2715_, v_bound_2721_);
lean_dec(v_bound_2721_);
if (lean_obj_tag(v___x_2722_) == 0)
{
lean_object* v___x_2723_; 
v___x_2723_ = lean_box(0);
v___y_2717_ = v___x_2723_;
goto v___jp_2716_;
}
else
{
lean_object* v_val_2724_; lean_object* v___x_2726_; uint8_t v_isShared_2727_; uint8_t v_isSharedCheck_2732_; 
v_val_2724_ = lean_ctor_get(v___x_2722_, 0);
v_isSharedCheck_2732_ = !lean_is_exclusive(v___x_2722_);
if (v_isSharedCheck_2732_ == 0)
{
v___x_2726_ = v___x_2722_;
v_isShared_2727_ = v_isSharedCheck_2732_;
goto v_resetjp_2725_;
}
else
{
lean_inc(v_val_2724_);
lean_dec(v___x_2722_);
v___x_2726_ = lean_box(0);
v_isShared_2727_ = v_isSharedCheck_2732_;
goto v_resetjp_2725_;
}
v_resetjp_2725_:
{
lean_object* v_snd_2728_; lean_object* v___x_2730_; 
v_snd_2728_ = lean_ctor_get(v_val_2724_, 1);
lean_inc(v_snd_2728_);
lean_dec(v_val_2724_);
if (v_isShared_2727_ == 0)
{
lean_ctor_set(v___x_2726_, 0, v_snd_2728_);
v___x_2730_ = v___x_2726_;
goto v_reusejp_2729_;
}
else
{
lean_object* v_reuseFailAlloc_2731_; 
v_reuseFailAlloc_2731_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2731_, 0, v_snd_2728_);
v___x_2730_ = v_reuseFailAlloc_2731_;
goto v_reusejp_2729_;
}
v_reusejp_2729_:
{
v___y_2717_ = v___x_2730_;
goto v___jp_2716_;
}
}
}
v___jp_2716_:
{
lean_object* v___x_2718_; lean_object* v___x_2719_; lean_object* v___x_2720_; 
v___x_2718_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_eval___closed__8));
v___x_2719_ = lean_string_append(v___x_2718_, v_name_2715_);
lean_dec_ref(v_name_2715_);
v___x_2720_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v___y_2717_, v___x_2719_, v_a_2249_);
lean_dec_ref(v___x_2719_);
return v___x_2720_;
}
}
case 20:
{
lean_object* v_e_2733_; lean_object* v___x_2734_; 
v_e_2733_ = lean_ctor_get(v_x_2248_, 0);
lean_inc(v_e_2733_);
lean_dec_ref_known(v_x_2248_, 1);
v___x_2734_ = lp_TensorEngine_TensorEngine_Rules_eval(v_env_2247_, v_e_2733_, v_a_2249_);
if (lean_obj_tag(v___x_2734_) == 0)
{
return v___x_2734_;
}
else
{
lean_object* v_a_2735_; lean_object* v_fst_2736_; lean_object* v_snd_2737_; lean_object* v___x_2738_; lean_object* v_a_2739_; lean_object* v_snd_2740_; 
v_a_2735_ = lean_ctor_get(v___x_2734_, 0);
lean_inc(v_a_2735_);
lean_dec_ref_known(v___x_2734_, 1);
v_fst_2736_ = lean_ctor_get(v_a_2735_, 0);
lean_inc(v_fst_2736_);
v_snd_2737_ = lean_ctor_get(v_a_2735_, 1);
lean_inc(v_snd_2737_);
lean_dec(v_a_2735_);
v___x_2738_ = lp_TensorEngine_TensorEngine_Rules_requireAll(v_fst_2736_, v_snd_2737_);
v_a_2739_ = lean_ctor_get(v___x_2738_, 0);
lean_inc(v_a_2739_);
lean_dec_ref(v___x_2738_);
v_snd_2740_ = lean_ctor_get(v_a_2739_, 1);
lean_inc(v_snd_2740_);
lean_dec(v_a_2739_);
v___y_2251_ = v_snd_2740_;
goto v___jp_2250_;
}
}
case 21:
{
lean_object* v_what_2741_; lean_object* v___x_2743_; uint8_t v_isShared_2744_; uint8_t v_isSharedCheck_2748_; 
lean_dec_ref(v_a_2249_);
lean_dec_ref(v_env_2247_);
v_what_2741_ = lean_ctor_get(v_x_2248_, 0);
v_isSharedCheck_2748_ = !lean_is_exclusive(v_x_2248_);
if (v_isSharedCheck_2748_ == 0)
{
v___x_2743_ = v_x_2248_;
v_isShared_2744_ = v_isSharedCheck_2748_;
goto v_resetjp_2742_;
}
else
{
lean_inc(v_what_2741_);
lean_dec(v_x_2248_);
v___x_2743_ = lean_box(0);
v_isShared_2744_ = v_isSharedCheck_2748_;
goto v_resetjp_2742_;
}
v_resetjp_2742_:
{
lean_object* v___x_2746_; 
if (v_isShared_2744_ == 0)
{
lean_ctor_set_tag(v___x_2743_, 0);
v___x_2746_ = v___x_2743_;
goto v_reusejp_2745_;
}
else
{
lean_object* v_reuseFailAlloc_2747_; 
v_reuseFailAlloc_2747_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2747_, 0, v_what_2741_);
v___x_2746_ = v_reuseFailAlloc_2747_;
goto v_reusejp_2745_;
}
v_reusejp_2745_:
{
return v___x_2746_;
}
}
}
case 22:
{
lean_object* v_operand_2749_; lean_object* v_gain_2750_; uint8_t v_saturates_2751_; lean_object* v___x_2752_; 
v_operand_2749_ = lean_ctor_get(v_x_2248_, 0);
lean_inc(v_operand_2749_);
v_gain_2750_ = lean_ctor_get(v_x_2248_, 1);
lean_inc(v_gain_2750_);
v_saturates_2751_ = lean_ctor_get_uint8(v_x_2248_, sizeof(void*)*2);
lean_dec_ref_known(v_x_2248_, 2);
lean_inc_ref(v_env_2247_);
v___x_2752_ = lp_TensorEngine_TensorEngine_Rules_eval(v_env_2247_, v_operand_2749_, v_a_2249_);
if (lean_obj_tag(v___x_2752_) == 0)
{
lean_dec(v_gain_2750_);
lean_dec_ref(v_env_2247_);
return v___x_2752_;
}
else
{
lean_object* v_a_2753_; lean_object* v_fst_2754_; lean_object* v_snd_2755_; lean_object* v___x_2756_; 
v_a_2753_ = lean_ctor_get(v___x_2752_, 0);
lean_inc(v_a_2753_);
lean_dec_ref_known(v___x_2752_, 1);
v_fst_2754_ = lean_ctor_get(v_a_2753_, 0);
lean_inc(v_fst_2754_);
v_snd_2755_ = lean_ctor_get(v_a_2753_, 1);
lean_inc(v_snd_2755_);
lean_dec(v_a_2753_);
v___x_2756_ = lp_TensorEngine_TensorEngine_Rules_oneTerm(v_fst_2754_, v_snd_2755_);
if (lean_obj_tag(v___x_2756_) == 0)
{
lean_object* v_a_2757_; lean_object* v___x_2759_; uint8_t v_isShared_2760_; uint8_t v_isSharedCheck_2764_; 
lean_dec(v_gain_2750_);
lean_dec_ref(v_env_2247_);
v_a_2757_ = lean_ctor_get(v___x_2756_, 0);
v_isSharedCheck_2764_ = !lean_is_exclusive(v___x_2756_);
if (v_isSharedCheck_2764_ == 0)
{
v___x_2759_ = v___x_2756_;
v_isShared_2760_ = v_isSharedCheck_2764_;
goto v_resetjp_2758_;
}
else
{
lean_inc(v_a_2757_);
lean_dec(v___x_2756_);
v___x_2759_ = lean_box(0);
v_isShared_2760_ = v_isSharedCheck_2764_;
goto v_resetjp_2758_;
}
v_resetjp_2758_:
{
lean_object* v___x_2762_; 
if (v_isShared_2760_ == 0)
{
v___x_2762_ = v___x_2759_;
goto v_reusejp_2761_;
}
else
{
lean_object* v_reuseFailAlloc_2763_; 
v_reuseFailAlloc_2763_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2763_, 0, v_a_2757_);
v___x_2762_ = v_reuseFailAlloc_2763_;
goto v_reusejp_2761_;
}
v_reusejp_2761_:
{
return v___x_2762_;
}
}
}
else
{
lean_object* v_a_2765_; lean_object* v_fst_2766_; lean_object* v_snd_2767_; lean_object* v___x_2768_; 
v_a_2765_ = lean_ctor_get(v___x_2756_, 0);
lean_inc(v_a_2765_);
lean_dec_ref_known(v___x_2756_, 1);
v_fst_2766_ = lean_ctor_get(v_a_2765_, 0);
lean_inc(v_fst_2766_);
v_snd_2767_ = lean_ctor_get(v_a_2765_, 1);
lean_inc(v_snd_2767_);
lean_dec(v_a_2765_);
v___x_2768_ = lp_TensorEngine_TensorEngine_Rules_eval(v_env_2247_, v_gain_2750_, v_snd_2767_);
if (lean_obj_tag(v___x_2768_) == 0)
{
lean_dec(v_fst_2766_);
return v___x_2768_;
}
else
{
lean_object* v_a_2769_; lean_object* v_fst_2770_; lean_object* v_snd_2771_; lean_object* v___x_2772_; 
v_a_2769_ = lean_ctor_get(v___x_2768_, 0);
lean_inc(v_a_2769_);
lean_dec_ref_known(v___x_2768_, 1);
v_fst_2770_ = lean_ctor_get(v_a_2769_, 0);
lean_inc(v_fst_2770_);
v_snd_2771_ = lean_ctor_get(v_a_2769_, 1);
lean_inc(v_snd_2771_);
lean_dec(v_a_2769_);
v___x_2772_ = lp_TensorEngine_TensorEngine_Rules_oneTerm(v_fst_2770_, v_snd_2771_);
if (lean_obj_tag(v___x_2772_) == 0)
{
lean_object* v_a_2773_; lean_object* v___x_2775_; uint8_t v_isShared_2776_; uint8_t v_isSharedCheck_2780_; 
lean_dec(v_fst_2766_);
v_a_2773_ = lean_ctor_get(v___x_2772_, 0);
v_isSharedCheck_2780_ = !lean_is_exclusive(v___x_2772_);
if (v_isSharedCheck_2780_ == 0)
{
v___x_2775_ = v___x_2772_;
v_isShared_2776_ = v_isSharedCheck_2780_;
goto v_resetjp_2774_;
}
else
{
lean_inc(v_a_2773_);
lean_dec(v___x_2772_);
v___x_2775_ = lean_box(0);
v_isShared_2776_ = v_isSharedCheck_2780_;
goto v_resetjp_2774_;
}
v_resetjp_2774_:
{
lean_object* v___x_2778_; 
if (v_isShared_2776_ == 0)
{
v___x_2778_ = v___x_2775_;
goto v_reusejp_2777_;
}
else
{
lean_object* v_reuseFailAlloc_2779_; 
v_reuseFailAlloc_2779_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2779_, 0, v_a_2773_);
v___x_2778_ = v_reuseFailAlloc_2779_;
goto v_reusejp_2777_;
}
v_reusejp_2777_:
{
return v___x_2778_;
}
}
}
else
{
lean_object* v_a_2781_; 
v_a_2781_ = lean_ctor_get(v___x_2772_, 0);
lean_inc(v_a_2781_);
lean_dec_ref_known(v___x_2772_, 1);
if (v_saturates_2751_ == 0)
{
lean_object* v_snd_2782_; 
lean_dec(v_fst_2766_);
v_snd_2782_ = lean_ctor_get(v_a_2781_, 1);
lean_inc(v_snd_2782_);
lean_dec(v_a_2781_);
v___y_2256_ = v_snd_2782_;
goto v___jp_2255_;
}
else
{
lean_object* v_fst_2783_; lean_object* v_snd_2784_; lean_object* v___x_2785_; lean_object* v___x_2786_; lean_object* v___x_2787_; lean_object* v_a_2788_; lean_object* v_snd_2789_; 
v_fst_2783_ = lean_ctor_get(v_a_2781_, 0);
lean_inc(v_fst_2783_);
v_snd_2784_ = lean_ctor_get(v_a_2781_, 1);
lean_inc(v_snd_2784_);
lean_dec(v_a_2781_);
v___x_2785_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_fst_2766_, v_fst_2783_);
v___x_2786_ = lean_box(0);
v___x_2787_ = lp_TensorEngine_TensorEngine_Rules_requireLe(v___x_2785_, v___x_2786_, v_snd_2784_);
v_a_2788_ = lean_ctor_get(v___x_2787_, 0);
lean_inc(v_a_2788_);
lean_dec_ref(v___x_2787_);
v_snd_2789_ = lean_ctor_get(v_a_2788_, 1);
lean_inc(v_snd_2789_);
lean_dec(v_a_2788_);
v___y_2256_ = v_snd_2789_;
goto v___jp_2255_;
}
}
}
}
}
}
case 23:
{
lean_object* v_channel_2790_; lean_object* v_e_2791_; lean_object* v___x_2792_; 
v_channel_2790_ = lean_ctor_get(v_x_2248_, 0);
lean_inc_ref(v_channel_2790_);
v_e_2791_ = lean_ctor_get(v_x_2248_, 1);
lean_inc(v_e_2791_);
lean_dec_ref_known(v_x_2248_, 2);
v___x_2792_ = lp_TensorEngine_TensorEngine_Rules_eval(v_env_2247_, v_e_2791_, v_a_2249_);
if (lean_obj_tag(v___x_2792_) == 0)
{
lean_dec_ref(v_channel_2790_);
return v___x_2792_;
}
else
{
lean_object* v_a_2793_; lean_object* v_fst_2794_; lean_object* v_snd_2795_; lean_object* v___x_2796_; lean_object* v_a_2797_; lean_object* v_snd_2798_; 
v_a_2793_ = lean_ctor_get(v___x_2792_, 0);
lean_inc(v_a_2793_);
lean_dec_ref_known(v___x_2792_, 1);
v_fst_2794_ = lean_ctor_get(v_a_2793_, 0);
lean_inc(v_fst_2794_);
v_snd_2795_ = lean_ctor_get(v_a_2793_, 1);
lean_inc(v_snd_2795_);
lean_dec(v_a_2793_);
v___x_2796_ = lp_TensorEngine_TensorEngine_Rules_emitAll(v_channel_2790_, v_fst_2794_, v_snd_2795_);
v_a_2797_ = lean_ctor_get(v___x_2796_, 0);
lean_inc(v_a_2797_);
lean_dec_ref(v___x_2796_);
v_snd_2798_ = lean_ctor_get(v_a_2797_, 1);
lean_inc(v_snd_2798_);
lean_dec(v_a_2797_);
v___y_2251_ = v_snd_2798_;
goto v___jp_2250_;
}
}
case 24:
{
lean_object* v_effect_2799_; lean_object* v_next_2800_; lean_object* v___x_2801_; 
v_effect_2799_ = lean_ctor_get(v_x_2248_, 0);
lean_inc(v_effect_2799_);
v_next_2800_ = lean_ctor_get(v_x_2248_, 1);
lean_inc(v_next_2800_);
lean_dec_ref_known(v_x_2248_, 2);
lean_inc_ref(v_env_2247_);
v___x_2801_ = lp_TensorEngine_TensorEngine_Rules_eval(v_env_2247_, v_effect_2799_, v_a_2249_);
if (lean_obj_tag(v___x_2801_) == 0)
{
lean_dec(v_next_2800_);
lean_dec_ref(v_env_2247_);
return v___x_2801_;
}
else
{
lean_object* v_a_2802_; lean_object* v_snd_2803_; 
v_a_2802_ = lean_ctor_get(v___x_2801_, 0);
lean_inc(v_a_2802_);
lean_dec_ref_known(v___x_2801_, 1);
v_snd_2803_ = lean_ctor_get(v_a_2802_, 1);
lean_inc(v_snd_2803_);
lean_dec(v_a_2802_);
v_x_2248_ = v_next_2800_;
v_a_2249_ = v_snd_2803_;
goto _start;
}
}
case 25:
{
lean_object* v_fanIn_2805_; lean_object* v_fanOut_2806_; lean_object* v_how_2807_; lean_object* v_positions_2808_; lean_object* v_rank_2809_; lean_object* v___x_2810_; 
v_fanIn_2805_ = lean_ctor_get(v_x_2248_, 0);
lean_inc(v_fanIn_2805_);
v_fanOut_2806_ = lean_ctor_get(v_x_2248_, 1);
lean_inc(v_fanOut_2806_);
v_how_2807_ = lean_ctor_get(v_x_2248_, 2);
lean_inc_ref(v_how_2807_);
v_positions_2808_ = lean_ctor_get(v_x_2248_, 3);
lean_inc(v_positions_2808_);
v_rank_2809_ = lean_ctor_get(v_x_2248_, 4);
lean_inc(v_rank_2809_);
lean_dec_ref_known(v_x_2248_, 5);
lean_inc_ref(v_env_2247_);
v___x_2810_ = lp_TensorEngine_TensorEngine_Rules_eval(v_env_2247_, v_fanIn_2805_, v_a_2249_);
if (lean_obj_tag(v___x_2810_) == 0)
{
lean_dec(v_rank_2809_);
lean_dec(v_positions_2808_);
lean_dec_ref(v_how_2807_);
lean_dec(v_fanOut_2806_);
lean_dec_ref(v_env_2247_);
return v___x_2810_;
}
else
{
lean_object* v_a_2811_; lean_object* v_fst_2812_; lean_object* v_snd_2813_; lean_object* v___x_2814_; 
v_a_2811_ = lean_ctor_get(v___x_2810_, 0);
lean_inc(v_a_2811_);
lean_dec_ref_known(v___x_2810_, 1);
v_fst_2812_ = lean_ctor_get(v_a_2811_, 0);
lean_inc(v_fst_2812_);
v_snd_2813_ = lean_ctor_get(v_a_2811_, 1);
lean_inc(v_snd_2813_);
lean_dec(v_a_2811_);
v___x_2814_ = lp_TensorEngine_TensorEngine_Rules_oneTerm(v_fst_2812_, v_snd_2813_);
if (lean_obj_tag(v___x_2814_) == 0)
{
lean_object* v_a_2815_; lean_object* v___x_2817_; uint8_t v_isShared_2818_; uint8_t v_isSharedCheck_2822_; 
lean_dec(v_rank_2809_);
lean_dec(v_positions_2808_);
lean_dec_ref(v_how_2807_);
lean_dec(v_fanOut_2806_);
lean_dec_ref(v_env_2247_);
v_a_2815_ = lean_ctor_get(v___x_2814_, 0);
v_isSharedCheck_2822_ = !lean_is_exclusive(v___x_2814_);
if (v_isSharedCheck_2822_ == 0)
{
v___x_2817_ = v___x_2814_;
v_isShared_2818_ = v_isSharedCheck_2822_;
goto v_resetjp_2816_;
}
else
{
lean_inc(v_a_2815_);
lean_dec(v___x_2814_);
v___x_2817_ = lean_box(0);
v_isShared_2818_ = v_isSharedCheck_2822_;
goto v_resetjp_2816_;
}
v_resetjp_2816_:
{
lean_object* v___x_2820_; 
if (v_isShared_2818_ == 0)
{
v___x_2820_ = v___x_2817_;
goto v_reusejp_2819_;
}
else
{
lean_object* v_reuseFailAlloc_2821_; 
v_reuseFailAlloc_2821_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2821_, 0, v_a_2815_);
v___x_2820_ = v_reuseFailAlloc_2821_;
goto v_reusejp_2819_;
}
v_reusejp_2819_:
{
return v___x_2820_;
}
}
}
else
{
lean_object* v_a_2823_; lean_object* v_fst_2824_; lean_object* v_snd_2825_; lean_object* v___x_2826_; 
v_a_2823_ = lean_ctor_get(v___x_2814_, 0);
lean_inc(v_a_2823_);
lean_dec_ref_known(v___x_2814_, 1);
v_fst_2824_ = lean_ctor_get(v_a_2823_, 0);
lean_inc(v_fst_2824_);
v_snd_2825_ = lean_ctor_get(v_a_2823_, 1);
lean_inc(v_snd_2825_);
lean_dec(v_a_2823_);
lean_inc_ref(v_env_2247_);
v___x_2826_ = lp_TensorEngine_TensorEngine_Rules_eval(v_env_2247_, v_fanOut_2806_, v_snd_2825_);
if (lean_obj_tag(v___x_2826_) == 0)
{
lean_dec(v_fst_2824_);
lean_dec(v_rank_2809_);
lean_dec(v_positions_2808_);
lean_dec_ref(v_how_2807_);
lean_dec_ref(v_env_2247_);
return v___x_2826_;
}
else
{
lean_object* v_a_2827_; lean_object* v_fst_2828_; lean_object* v_snd_2829_; lean_object* v___x_2830_; 
v_a_2827_ = lean_ctor_get(v___x_2826_, 0);
lean_inc(v_a_2827_);
lean_dec_ref_known(v___x_2826_, 1);
v_fst_2828_ = lean_ctor_get(v_a_2827_, 0);
lean_inc(v_fst_2828_);
v_snd_2829_ = lean_ctor_get(v_a_2827_, 1);
lean_inc(v_snd_2829_);
lean_dec(v_a_2827_);
v___x_2830_ = lp_TensorEngine_TensorEngine_Rules_oneTerm(v_fst_2828_, v_snd_2829_);
if (lean_obj_tag(v___x_2830_) == 0)
{
lean_object* v_a_2831_; lean_object* v___x_2833_; uint8_t v_isShared_2834_; uint8_t v_isSharedCheck_2838_; 
lean_dec(v_fst_2824_);
lean_dec(v_rank_2809_);
lean_dec(v_positions_2808_);
lean_dec_ref(v_how_2807_);
lean_dec_ref(v_env_2247_);
v_a_2831_ = lean_ctor_get(v___x_2830_, 0);
v_isSharedCheck_2838_ = !lean_is_exclusive(v___x_2830_);
if (v_isSharedCheck_2838_ == 0)
{
v___x_2833_ = v___x_2830_;
v_isShared_2834_ = v_isSharedCheck_2838_;
goto v_resetjp_2832_;
}
else
{
lean_inc(v_a_2831_);
lean_dec(v___x_2830_);
v___x_2833_ = lean_box(0);
v_isShared_2834_ = v_isSharedCheck_2838_;
goto v_resetjp_2832_;
}
v_resetjp_2832_:
{
lean_object* v___x_2836_; 
if (v_isShared_2834_ == 0)
{
v___x_2836_ = v___x_2833_;
goto v_reusejp_2835_;
}
else
{
lean_object* v_reuseFailAlloc_2837_; 
v_reuseFailAlloc_2837_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2837_, 0, v_a_2831_);
v___x_2836_ = v_reuseFailAlloc_2837_;
goto v_reusejp_2835_;
}
v_reusejp_2835_:
{
return v___x_2836_;
}
}
}
else
{
lean_object* v_a_2839_; lean_object* v_fst_2840_; lean_object* v_snd_2841_; lean_object* v___x_2842_; 
v_a_2839_ = lean_ctor_get(v___x_2830_, 0);
lean_inc(v_a_2839_);
lean_dec_ref_known(v___x_2830_, 1);
v_fst_2840_ = lean_ctor_get(v_a_2839_, 0);
lean_inc(v_fst_2840_);
v_snd_2841_ = lean_ctor_get(v_a_2839_, 1);
lean_inc(v_snd_2841_);
lean_dec(v_a_2839_);
lean_inc_ref(v_env_2247_);
v___x_2842_ = lp_TensorEngine_TensorEngine_Rules_Env_str(v_env_2247_, v_how_2807_, v_snd_2841_);
if (lean_obj_tag(v___x_2842_) == 0)
{
lean_object* v_a_2843_; lean_object* v___x_2845_; uint8_t v_isShared_2846_; uint8_t v_isSharedCheck_2850_; 
lean_dec(v_fst_2840_);
lean_dec(v_fst_2824_);
lean_dec(v_rank_2809_);
lean_dec(v_positions_2808_);
lean_dec_ref(v_env_2247_);
v_a_2843_ = lean_ctor_get(v___x_2842_, 0);
v_isSharedCheck_2850_ = !lean_is_exclusive(v___x_2842_);
if (v_isSharedCheck_2850_ == 0)
{
v___x_2845_ = v___x_2842_;
v_isShared_2846_ = v_isSharedCheck_2850_;
goto v_resetjp_2844_;
}
else
{
lean_inc(v_a_2843_);
lean_dec(v___x_2842_);
v___x_2845_ = lean_box(0);
v_isShared_2846_ = v_isSharedCheck_2850_;
goto v_resetjp_2844_;
}
v_resetjp_2844_:
{
lean_object* v___x_2848_; 
if (v_isShared_2846_ == 0)
{
v___x_2848_ = v___x_2845_;
goto v_reusejp_2847_;
}
else
{
lean_object* v_reuseFailAlloc_2849_; 
v_reuseFailAlloc_2849_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2849_, 0, v_a_2843_);
v___x_2848_ = v_reuseFailAlloc_2849_;
goto v_reusejp_2847_;
}
v_reusejp_2847_:
{
return v___x_2848_;
}
}
}
else
{
lean_object* v_a_2851_; lean_object* v_fst_2852_; lean_object* v_snd_2853_; lean_object* v___x_2854_; 
v_a_2851_ = lean_ctor_get(v___x_2842_, 0);
lean_inc(v_a_2851_);
lean_dec_ref_known(v___x_2842_, 1);
v_fst_2852_ = lean_ctor_get(v_a_2851_, 0);
lean_inc(v_fst_2852_);
v_snd_2853_ = lean_ctor_get(v_a_2851_, 1);
lean_inc(v_snd_2853_);
lean_dec(v_a_2851_);
lean_inc_ref(v_env_2247_);
v___x_2854_ = lp_TensorEngine_TensorEngine_Rules_eval(v_env_2247_, v_positions_2808_, v_snd_2853_);
if (lean_obj_tag(v___x_2854_) == 0)
{
lean_dec(v_fst_2852_);
lean_dec(v_fst_2840_);
lean_dec(v_fst_2824_);
lean_dec(v_rank_2809_);
lean_dec_ref(v_env_2247_);
return v___x_2854_;
}
else
{
lean_object* v_a_2855_; lean_object* v_fst_2856_; lean_object* v_snd_2857_; lean_object* v___x_2858_; 
v_a_2855_ = lean_ctor_get(v___x_2854_, 0);
lean_inc(v_a_2855_);
lean_dec_ref_known(v___x_2854_, 1);
v_fst_2856_ = lean_ctor_get(v_a_2855_, 0);
lean_inc(v_fst_2856_);
v_snd_2857_ = lean_ctor_get(v_a_2855_, 1);
lean_inc(v_snd_2857_);
lean_dec(v_a_2855_);
v___x_2858_ = lp_TensorEngine_TensorEngine_Rules_oneTerm(v_fst_2856_, v_snd_2857_);
if (lean_obj_tag(v___x_2858_) == 0)
{
lean_object* v_a_2859_; lean_object* v___x_2861_; uint8_t v_isShared_2862_; uint8_t v_isSharedCheck_2866_; 
lean_dec(v_fst_2852_);
lean_dec(v_fst_2840_);
lean_dec(v_fst_2824_);
lean_dec(v_rank_2809_);
lean_dec_ref(v_env_2247_);
v_a_2859_ = lean_ctor_get(v___x_2858_, 0);
v_isSharedCheck_2866_ = !lean_is_exclusive(v___x_2858_);
if (v_isSharedCheck_2866_ == 0)
{
v___x_2861_ = v___x_2858_;
v_isShared_2862_ = v_isSharedCheck_2866_;
goto v_resetjp_2860_;
}
else
{
lean_inc(v_a_2859_);
lean_dec(v___x_2858_);
v___x_2861_ = lean_box(0);
v_isShared_2862_ = v_isSharedCheck_2866_;
goto v_resetjp_2860_;
}
v_resetjp_2860_:
{
lean_object* v___x_2864_; 
if (v_isShared_2862_ == 0)
{
v___x_2864_ = v___x_2861_;
goto v_reusejp_2863_;
}
else
{
lean_object* v_reuseFailAlloc_2865_; 
v_reuseFailAlloc_2865_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2865_, 0, v_a_2859_);
v___x_2864_ = v_reuseFailAlloc_2865_;
goto v_reusejp_2863_;
}
v_reusejp_2863_:
{
return v___x_2864_;
}
}
}
else
{
lean_object* v_a_2867_; lean_object* v_fst_2868_; lean_object* v_snd_2869_; lean_object* v___x_2870_; 
v_a_2867_ = lean_ctor_get(v___x_2858_, 0);
lean_inc(v_a_2867_);
lean_dec_ref_known(v___x_2858_, 1);
v_fst_2868_ = lean_ctor_get(v_a_2867_, 0);
lean_inc(v_fst_2868_);
v_snd_2869_ = lean_ctor_get(v_a_2867_, 1);
lean_inc(v_snd_2869_);
lean_dec(v_a_2867_);
v___x_2870_ = lp_TensorEngine_TensorEngine_Rules_eval(v_env_2247_, v_rank_2809_, v_snd_2869_);
if (lean_obj_tag(v___x_2870_) == 0)
{
lean_dec(v_fst_2868_);
lean_dec(v_fst_2852_);
lean_dec(v_fst_2840_);
lean_dec(v_fst_2824_);
return v___x_2870_;
}
else
{
lean_object* v_a_2871_; lean_object* v_fst_2872_; lean_object* v_snd_2873_; lean_object* v___x_2874_; 
v_a_2871_ = lean_ctor_get(v___x_2870_, 0);
lean_inc(v_a_2871_);
lean_dec_ref_known(v___x_2870_, 1);
v_fst_2872_ = lean_ctor_get(v_a_2871_, 0);
lean_inc(v_fst_2872_);
v_snd_2873_ = lean_ctor_get(v_a_2871_, 1);
lean_inc(v_snd_2873_);
lean_dec(v_a_2871_);
v___x_2874_ = lp_TensorEngine_TensorEngine_Rules_optTerm(v_fst_2872_, v_snd_2873_);
if (lean_obj_tag(v___x_2874_) == 0)
{
lean_object* v_a_2875_; lean_object* v___x_2877_; uint8_t v_isShared_2878_; uint8_t v_isSharedCheck_2882_; 
lean_dec(v_fst_2868_);
lean_dec(v_fst_2852_);
lean_dec(v_fst_2840_);
lean_dec(v_fst_2824_);
v_a_2875_ = lean_ctor_get(v___x_2874_, 0);
v_isSharedCheck_2882_ = !lean_is_exclusive(v___x_2874_);
if (v_isSharedCheck_2882_ == 0)
{
v___x_2877_ = v___x_2874_;
v_isShared_2878_ = v_isSharedCheck_2882_;
goto v_resetjp_2876_;
}
else
{
lean_inc(v_a_2875_);
lean_dec(v___x_2874_);
v___x_2877_ = lean_box(0);
v_isShared_2878_ = v_isSharedCheck_2882_;
goto v_resetjp_2876_;
}
v_resetjp_2876_:
{
lean_object* v___x_2880_; 
if (v_isShared_2878_ == 0)
{
v___x_2880_ = v___x_2877_;
goto v_reusejp_2879_;
}
else
{
lean_object* v_reuseFailAlloc_2881_; 
v_reuseFailAlloc_2881_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2881_, 0, v_a_2875_);
v___x_2880_ = v_reuseFailAlloc_2881_;
goto v_reusejp_2879_;
}
v_reusejp_2879_:
{
return v___x_2880_;
}
}
}
else
{
lean_object* v_a_2883_; lean_object* v_fst_2884_; lean_object* v_snd_2885_; lean_object* v___x_2886_; 
v_a_2883_ = lean_ctor_get(v___x_2874_, 0);
lean_inc(v_a_2883_);
lean_dec_ref_known(v___x_2874_, 1);
v_fst_2884_ = lean_ctor_get(v_a_2883_, 0);
lean_inc(v_fst_2884_);
v_snd_2885_ = lean_ctor_get(v_a_2883_, 1);
lean_inc(v_snd_2885_);
lean_dec(v_a_2883_);
v___x_2886_ = lp_TensorEngine_TensorEngine_Rules_updateGains(v_fst_2824_, v_fst_2840_, v_fst_2852_, v_fst_2868_, v_fst_2884_, v_snd_2885_);
return v___x_2886_;
}
}
}
}
}
}
}
}
}
}
case 26:
{
lean_object* v_size_2887_; lean_object* v_how_2888_; lean_object* v___x_2889_; 
v_size_2887_ = lean_ctor_get(v_x_2248_, 0);
lean_inc(v_size_2887_);
v_how_2888_ = lean_ctor_get(v_x_2248_, 1);
lean_inc_ref(v_how_2888_);
lean_dec_ref_known(v_x_2248_, 2);
lean_inc_ref(v_env_2247_);
v___x_2889_ = lp_TensorEngine_TensorEngine_Rules_eval(v_env_2247_, v_size_2887_, v_a_2249_);
if (lean_obj_tag(v___x_2889_) == 0)
{
lean_dec_ref(v_how_2888_);
lean_dec_ref(v_env_2247_);
return v___x_2889_;
}
else
{
lean_object* v_a_2890_; lean_object* v_fst_2891_; lean_object* v_snd_2892_; lean_object* v___x_2893_; 
v_a_2890_ = lean_ctor_get(v___x_2889_, 0);
lean_inc(v_a_2890_);
lean_dec_ref_known(v___x_2889_, 1);
v_fst_2891_ = lean_ctor_get(v_a_2890_, 0);
lean_inc(v_fst_2891_);
v_snd_2892_ = lean_ctor_get(v_a_2890_, 1);
lean_inc(v_snd_2892_);
lean_dec(v_a_2890_);
v___x_2893_ = lp_TensorEngine_TensorEngine_Rules_oneTerm(v_fst_2891_, v_snd_2892_);
if (lean_obj_tag(v___x_2893_) == 0)
{
lean_object* v_a_2894_; lean_object* v___x_2896_; uint8_t v_isShared_2897_; uint8_t v_isSharedCheck_2901_; 
lean_dec_ref(v_how_2888_);
lean_dec_ref(v_env_2247_);
v_a_2894_ = lean_ctor_get(v___x_2893_, 0);
v_isSharedCheck_2901_ = !lean_is_exclusive(v___x_2893_);
if (v_isSharedCheck_2901_ == 0)
{
v___x_2896_ = v___x_2893_;
v_isShared_2897_ = v_isSharedCheck_2901_;
goto v_resetjp_2895_;
}
else
{
lean_inc(v_a_2894_);
lean_dec(v___x_2893_);
v___x_2896_ = lean_box(0);
v_isShared_2897_ = v_isSharedCheck_2901_;
goto v_resetjp_2895_;
}
v_resetjp_2895_:
{
lean_object* v___x_2899_; 
if (v_isShared_2897_ == 0)
{
v___x_2899_ = v___x_2896_;
goto v_reusejp_2898_;
}
else
{
lean_object* v_reuseFailAlloc_2900_; 
v_reuseFailAlloc_2900_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2900_, 0, v_a_2894_);
v___x_2899_ = v_reuseFailAlloc_2900_;
goto v_reusejp_2898_;
}
v_reusejp_2898_:
{
return v___x_2899_;
}
}
}
else
{
lean_object* v_a_2902_; lean_object* v_fst_2903_; lean_object* v_snd_2904_; lean_object* v___x_2905_; 
v_a_2902_ = lean_ctor_get(v___x_2893_, 0);
lean_inc(v_a_2902_);
lean_dec_ref_known(v___x_2893_, 1);
v_fst_2903_ = lean_ctor_get(v_a_2902_, 0);
lean_inc(v_fst_2903_);
v_snd_2904_ = lean_ctor_get(v_a_2902_, 1);
lean_inc(v_snd_2904_);
lean_dec(v_a_2902_);
v___x_2905_ = lp_TensorEngine_TensorEngine_Rules_Env_str(v_env_2247_, v_how_2888_, v_snd_2904_);
if (lean_obj_tag(v___x_2905_) == 0)
{
lean_object* v_a_2906_; lean_object* v___x_2908_; uint8_t v_isShared_2909_; uint8_t v_isSharedCheck_2913_; 
lean_dec(v_fst_2903_);
v_a_2906_ = lean_ctor_get(v___x_2905_, 0);
v_isSharedCheck_2913_ = !lean_is_exclusive(v___x_2905_);
if (v_isSharedCheck_2913_ == 0)
{
v___x_2908_ = v___x_2905_;
v_isShared_2909_ = v_isSharedCheck_2913_;
goto v_resetjp_2907_;
}
else
{
lean_inc(v_a_2906_);
lean_dec(v___x_2905_);
v___x_2908_ = lean_box(0);
v_isShared_2909_ = v_isSharedCheck_2913_;
goto v_resetjp_2907_;
}
v_resetjp_2907_:
{
lean_object* v___x_2911_; 
if (v_isShared_2909_ == 0)
{
v___x_2911_ = v___x_2908_;
goto v_reusejp_2910_;
}
else
{
lean_object* v_reuseFailAlloc_2912_; 
v_reuseFailAlloc_2912_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2912_, 0, v_a_2906_);
v___x_2911_ = v_reuseFailAlloc_2912_;
goto v_reusejp_2910_;
}
v_reusejp_2910_:
{
return v___x_2911_;
}
}
}
else
{
lean_object* v_a_2914_; lean_object* v_fst_2915_; lean_object* v_snd_2916_; lean_object* v___x_2917_; lean_object* v___x_2918_; 
v_a_2914_ = lean_ctor_get(v___x_2905_, 0);
lean_inc(v_a_2914_);
lean_dec_ref_known(v___x_2905_, 1);
v_fst_2915_ = lean_ctor_get(v_a_2914_, 0);
lean_inc(v_fst_2915_);
v_snd_2916_ = lean_ctor_get(v_a_2914_, 1);
lean_inc(v_snd_2916_);
lean_dec(v_a_2914_);
v___x_2917_ = lean_box(0);
v___x_2918_ = lp_TensorEngine_TensorEngine_Rules_sumGains(v_fst_2903_, v_fst_2915_, v___x_2917_, v_snd_2916_);
return v___x_2918_;
}
}
}
}
default: 
{
lean_object* v_fanIn_2919_; lean_object* v_fanOut_2920_; lean_object* v_share_2921_; lean_object* v___x_2922_; 
v_fanIn_2919_ = lean_ctor_get(v_x_2248_, 0);
lean_inc(v_fanIn_2919_);
v_fanOut_2920_ = lean_ctor_get(v_x_2248_, 1);
lean_inc(v_fanOut_2920_);
v_share_2921_ = lean_ctor_get(v_x_2248_, 2);
lean_inc(v_share_2921_);
lean_dec_ref_known(v_x_2248_, 3);
lean_inc_ref(v_env_2247_);
v___x_2922_ = lp_TensorEngine_TensorEngine_Rules_eval(v_env_2247_, v_fanIn_2919_, v_a_2249_);
if (lean_obj_tag(v___x_2922_) == 0)
{
lean_dec(v_share_2921_);
lean_dec(v_fanOut_2920_);
lean_dec_ref(v_env_2247_);
return v___x_2922_;
}
else
{
lean_object* v_a_2923_; lean_object* v_fst_2924_; lean_object* v_snd_2925_; lean_object* v___x_2926_; 
v_a_2923_ = lean_ctor_get(v___x_2922_, 0);
lean_inc(v_a_2923_);
lean_dec_ref_known(v___x_2922_, 1);
v_fst_2924_ = lean_ctor_get(v_a_2923_, 0);
lean_inc(v_fst_2924_);
v_snd_2925_ = lean_ctor_get(v_a_2923_, 1);
lean_inc(v_snd_2925_);
lean_dec(v_a_2923_);
v___x_2926_ = lp_TensorEngine_TensorEngine_Rules_oneTerm(v_fst_2924_, v_snd_2925_);
if (lean_obj_tag(v___x_2926_) == 0)
{
lean_object* v_a_2927_; lean_object* v___x_2929_; uint8_t v_isShared_2930_; uint8_t v_isSharedCheck_2934_; 
lean_dec(v_share_2921_);
lean_dec(v_fanOut_2920_);
lean_dec_ref(v_env_2247_);
v_a_2927_ = lean_ctor_get(v___x_2926_, 0);
v_isSharedCheck_2934_ = !lean_is_exclusive(v___x_2926_);
if (v_isSharedCheck_2934_ == 0)
{
v___x_2929_ = v___x_2926_;
v_isShared_2930_ = v_isSharedCheck_2934_;
goto v_resetjp_2928_;
}
else
{
lean_inc(v_a_2927_);
lean_dec(v___x_2926_);
v___x_2929_ = lean_box(0);
v_isShared_2930_ = v_isSharedCheck_2934_;
goto v_resetjp_2928_;
}
v_resetjp_2928_:
{
lean_object* v___x_2932_; 
if (v_isShared_2930_ == 0)
{
v___x_2932_ = v___x_2929_;
goto v_reusejp_2931_;
}
else
{
lean_object* v_reuseFailAlloc_2933_; 
v_reuseFailAlloc_2933_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2933_, 0, v_a_2927_);
v___x_2932_ = v_reuseFailAlloc_2933_;
goto v_reusejp_2931_;
}
v_reusejp_2931_:
{
return v___x_2932_;
}
}
}
else
{
lean_object* v_a_2935_; lean_object* v_fst_2936_; lean_object* v_snd_2937_; lean_object* v___x_2938_; 
v_a_2935_ = lean_ctor_get(v___x_2926_, 0);
lean_inc(v_a_2935_);
lean_dec_ref_known(v___x_2926_, 1);
v_fst_2936_ = lean_ctor_get(v_a_2935_, 0);
lean_inc(v_fst_2936_);
v_snd_2937_ = lean_ctor_get(v_a_2935_, 1);
lean_inc(v_snd_2937_);
lean_dec(v_a_2935_);
lean_inc_ref(v_env_2247_);
v___x_2938_ = lp_TensorEngine_TensorEngine_Rules_eval(v_env_2247_, v_fanOut_2920_, v_snd_2937_);
if (lean_obj_tag(v___x_2938_) == 0)
{
lean_dec(v_fst_2936_);
lean_dec(v_share_2921_);
lean_dec_ref(v_env_2247_);
return v___x_2938_;
}
else
{
lean_object* v_a_2939_; lean_object* v_fst_2940_; lean_object* v_snd_2941_; lean_object* v___x_2942_; 
v_a_2939_ = lean_ctor_get(v___x_2938_, 0);
lean_inc(v_a_2939_);
lean_dec_ref_known(v___x_2938_, 1);
v_fst_2940_ = lean_ctor_get(v_a_2939_, 0);
lean_inc(v_fst_2940_);
v_snd_2941_ = lean_ctor_get(v_a_2939_, 1);
lean_inc(v_snd_2941_);
lean_dec(v_a_2939_);
v___x_2942_ = lp_TensorEngine_TensorEngine_Rules_oneTerm(v_fst_2940_, v_snd_2941_);
if (lean_obj_tag(v___x_2942_) == 0)
{
lean_object* v_a_2943_; lean_object* v___x_2945_; uint8_t v_isShared_2946_; uint8_t v_isSharedCheck_2950_; 
lean_dec(v_fst_2936_);
lean_dec(v_share_2921_);
lean_dec_ref(v_env_2247_);
v_a_2943_ = lean_ctor_get(v___x_2942_, 0);
v_isSharedCheck_2950_ = !lean_is_exclusive(v___x_2942_);
if (v_isSharedCheck_2950_ == 0)
{
v___x_2945_ = v___x_2942_;
v_isShared_2946_ = v_isSharedCheck_2950_;
goto v_resetjp_2944_;
}
else
{
lean_inc(v_a_2943_);
lean_dec(v___x_2942_);
v___x_2945_ = lean_box(0);
v_isShared_2946_ = v_isSharedCheck_2950_;
goto v_resetjp_2944_;
}
v_resetjp_2944_:
{
lean_object* v___x_2948_; 
if (v_isShared_2946_ == 0)
{
v___x_2948_ = v___x_2945_;
goto v_reusejp_2947_;
}
else
{
lean_object* v_reuseFailAlloc_2949_; 
v_reuseFailAlloc_2949_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2949_, 0, v_a_2943_);
v___x_2948_ = v_reuseFailAlloc_2949_;
goto v_reusejp_2947_;
}
v_reusejp_2947_:
{
return v___x_2948_;
}
}
}
else
{
lean_object* v_a_2951_; lean_object* v_fst_2952_; lean_object* v_snd_2953_; lean_object* v___x_2954_; 
v_a_2951_ = lean_ctor_get(v___x_2942_, 0);
lean_inc(v_a_2951_);
lean_dec_ref_known(v___x_2942_, 1);
v_fst_2952_ = lean_ctor_get(v_a_2951_, 0);
lean_inc(v_fst_2952_);
v_snd_2953_ = lean_ctor_get(v_a_2951_, 1);
lean_inc(v_snd_2953_);
lean_dec(v_a_2951_);
v___x_2954_ = lp_TensorEngine_TensorEngine_Rules_eval(v_env_2247_, v_share_2921_, v_snd_2953_);
if (lean_obj_tag(v___x_2954_) == 0)
{
lean_dec(v_fst_2952_);
lean_dec(v_fst_2936_);
return v___x_2954_;
}
else
{
lean_object* v_a_2955_; lean_object* v_fst_2956_; lean_object* v_snd_2957_; lean_object* v___x_2958_; 
v_a_2955_ = lean_ctor_get(v___x_2954_, 0);
lean_inc(v_a_2955_);
lean_dec_ref_known(v___x_2954_, 1);
v_fst_2956_ = lean_ctor_get(v_a_2955_, 0);
lean_inc(v_fst_2956_);
v_snd_2957_ = lean_ctor_get(v_a_2955_, 1);
lean_inc(v_snd_2957_);
lean_dec(v_a_2955_);
v___x_2958_ = lp_TensorEngine_TensorEngine_Rules_optTerm(v_fst_2956_, v_snd_2957_);
if (lean_obj_tag(v___x_2958_) == 0)
{
lean_object* v_a_2959_; lean_object* v___x_2961_; uint8_t v_isShared_2962_; uint8_t v_isSharedCheck_2966_; 
lean_dec(v_fst_2952_);
lean_dec(v_fst_2936_);
v_a_2959_ = lean_ctor_get(v___x_2958_, 0);
v_isSharedCheck_2966_ = !lean_is_exclusive(v___x_2958_);
if (v_isSharedCheck_2966_ == 0)
{
v___x_2961_ = v___x_2958_;
v_isShared_2962_ = v_isSharedCheck_2966_;
goto v_resetjp_2960_;
}
else
{
lean_inc(v_a_2959_);
lean_dec(v___x_2958_);
v___x_2961_ = lean_box(0);
v_isShared_2962_ = v_isSharedCheck_2966_;
goto v_resetjp_2960_;
}
v_resetjp_2960_:
{
lean_object* v___x_2964_; 
if (v_isShared_2962_ == 0)
{
v___x_2964_ = v___x_2961_;
goto v_reusejp_2963_;
}
else
{
lean_object* v_reuseFailAlloc_2965_; 
v_reuseFailAlloc_2965_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2965_, 0, v_a_2959_);
v___x_2964_ = v_reuseFailAlloc_2965_;
goto v_reusejp_2963_;
}
v_reusejp_2963_:
{
return v___x_2964_;
}
}
}
else
{
lean_object* v_a_2967_; lean_object* v_fst_2968_; lean_object* v_snd_2969_; lean_object* v___x_2971_; uint8_t v_isShared_2972_; uint8_t v_isSharedCheck_3003_; 
v_a_2967_ = lean_ctor_get(v___x_2958_, 0);
lean_inc(v_a_2967_);
lean_dec_ref_known(v___x_2958_, 1);
v_fst_2968_ = lean_ctor_get(v_a_2967_, 0);
v_snd_2969_ = lean_ctor_get(v_a_2967_, 1);
v_isSharedCheck_3003_ = !lean_is_exclusive(v_a_2967_);
if (v_isSharedCheck_3003_ == 0)
{
v___x_2971_ = v_a_2967_;
v_isShared_2972_ = v_isSharedCheck_3003_;
goto v_resetjp_2970_;
}
else
{
lean_inc(v_snd_2969_);
lean_inc(v_fst_2968_);
lean_dec(v_a_2967_);
v___x_2971_ = lean_box(0);
v_isShared_2972_ = v_isSharedCheck_3003_;
goto v_resetjp_2970_;
}
v_resetjp_2970_:
{
lean_object* v___x_2973_; 
v___x_2973_ = lp_TensorEngine_TensorEngine_Rules_propagationGain(v_fst_2936_, v_fst_2952_, v_fst_2968_, v_snd_2969_);
lean_dec(v_fst_2968_);
if (lean_obj_tag(v___x_2973_) == 0)
{
lean_object* v_a_2974_; lean_object* v___x_2976_; uint8_t v_isShared_2977_; uint8_t v_isSharedCheck_2981_; 
lean_del_object(v___x_2971_);
v_a_2974_ = lean_ctor_get(v___x_2973_, 0);
v_isSharedCheck_2981_ = !lean_is_exclusive(v___x_2973_);
if (v_isSharedCheck_2981_ == 0)
{
v___x_2976_ = v___x_2973_;
v_isShared_2977_ = v_isSharedCheck_2981_;
goto v_resetjp_2975_;
}
else
{
lean_inc(v_a_2974_);
lean_dec(v___x_2973_);
v___x_2976_ = lean_box(0);
v_isShared_2977_ = v_isSharedCheck_2981_;
goto v_resetjp_2975_;
}
v_resetjp_2975_:
{
lean_object* v___x_2979_; 
if (v_isShared_2977_ == 0)
{
v___x_2979_ = v___x_2976_;
goto v_reusejp_2978_;
}
else
{
lean_object* v_reuseFailAlloc_2980_; 
v_reuseFailAlloc_2980_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2980_, 0, v_a_2974_);
v___x_2979_ = v_reuseFailAlloc_2980_;
goto v_reusejp_2978_;
}
v_reusejp_2978_:
{
return v___x_2979_;
}
}
}
else
{
lean_object* v_a_2982_; lean_object* v___x_2984_; uint8_t v_isShared_2985_; uint8_t v_isSharedCheck_3002_; 
v_a_2982_ = lean_ctor_get(v___x_2973_, 0);
v_isSharedCheck_3002_ = !lean_is_exclusive(v___x_2973_);
if (v_isSharedCheck_3002_ == 0)
{
v___x_2984_ = v___x_2973_;
v_isShared_2985_ = v_isSharedCheck_3002_;
goto v_resetjp_2983_;
}
else
{
lean_inc(v_a_2982_);
lean_dec(v___x_2973_);
v___x_2984_ = lean_box(0);
v_isShared_2985_ = v_isSharedCheck_3002_;
goto v_resetjp_2983_;
}
v_resetjp_2983_:
{
lean_object* v_fst_2986_; lean_object* v_snd_2987_; lean_object* v___x_2989_; uint8_t v_isShared_2990_; uint8_t v_isSharedCheck_3001_; 
v_fst_2986_ = lean_ctor_get(v_a_2982_, 0);
v_snd_2987_ = lean_ctor_get(v_a_2982_, 1);
v_isSharedCheck_3001_ = !lean_is_exclusive(v_a_2982_);
if (v_isSharedCheck_3001_ == 0)
{
v___x_2989_ = v_a_2982_;
v_isShared_2990_ = v_isSharedCheck_3001_;
goto v_resetjp_2988_;
}
else
{
lean_inc(v_snd_2987_);
lean_inc(v_fst_2986_);
lean_dec(v_a_2982_);
v___x_2989_ = lean_box(0);
v_isShared_2990_ = v_isSharedCheck_3001_;
goto v_resetjp_2988_;
}
v_resetjp_2988_:
{
lean_object* v___x_2991_; lean_object* v___x_2993_; 
v___x_2991_ = lean_box(0);
if (v_isShared_2972_ == 0)
{
lean_ctor_set_tag(v___x_2971_, 1);
lean_ctor_set(v___x_2971_, 1, v___x_2991_);
lean_ctor_set(v___x_2971_, 0, v_fst_2986_);
v___x_2993_ = v___x_2971_;
goto v_reusejp_2992_;
}
else
{
lean_object* v_reuseFailAlloc_3000_; 
v_reuseFailAlloc_3000_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_3000_, 0, v_fst_2986_);
lean_ctor_set(v_reuseFailAlloc_3000_, 1, v___x_2991_);
v___x_2993_ = v_reuseFailAlloc_3000_;
goto v_reusejp_2992_;
}
v_reusejp_2992_:
{
lean_object* v___x_2995_; 
if (v_isShared_2990_ == 0)
{
lean_ctor_set(v___x_2989_, 0, v___x_2993_);
v___x_2995_ = v___x_2989_;
goto v_reusejp_2994_;
}
else
{
lean_object* v_reuseFailAlloc_2999_; 
v_reuseFailAlloc_2999_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2999_, 0, v___x_2993_);
lean_ctor_set(v_reuseFailAlloc_2999_, 1, v_snd_2987_);
v___x_2995_ = v_reuseFailAlloc_2999_;
goto v_reusejp_2994_;
}
v_reusejp_2994_:
{
lean_object* v___x_2997_; 
if (v_isShared_2985_ == 0)
{
lean_ctor_set(v___x_2984_, 0, v___x_2995_);
v___x_2997_ = v___x_2984_;
goto v_reusejp_2996_;
}
else
{
lean_object* v_reuseFailAlloc_2998_; 
v_reuseFailAlloc_2998_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2998_, 0, v___x_2995_);
v___x_2997_ = v_reuseFailAlloc_2998_;
goto v_reusejp_2996_;
}
v_reusejp_2996_:
{
return v___x_2997_;
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
v___jp_2250_:
{
lean_object* v___x_2252_; lean_object* v___x_2253_; lean_object* v___x_2254_; 
v___x_2252_ = lean_box(0);
v___x_2253_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2253_, 0, v___x_2252_);
lean_ctor_set(v___x_2253_, 1, v___y_2251_);
v___x_2254_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_2254_, 0, v___x_2253_);
return v___x_2254_;
}
v___jp_2255_:
{
lean_object* v___x_2257_; lean_object* v___x_2258_; lean_object* v___x_2259_; 
v___x_2257_ = lean_box(0);
v___x_2258_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2258_, 0, v___x_2257_);
lean_ctor_set(v___x_2258_, 1, v___y_2256_);
v___x_2259_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_2259_, 0, v___x_2258_);
return v___x_2259_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_evalCase(lean_object* v_env_3004_, lean_object* v_v_3005_, lean_object* v_x_3006_, lean_object* v_a_3007_){
_start:
{
if (lean_obj_tag(v_x_3006_) == 0)
{
lean_object* v___x_3008_; lean_object* v___x_3009_; lean_object* v___x_3010_; lean_object* v___x_3011_; lean_object* v___x_3012_; 
lean_dec_ref(v_a_3007_);
lean_dec_ref(v_env_3004_);
v___x_3008_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_evalCase___closed__0));
v___x_3009_ = lean_string_append(v___x_3008_, v_v_3005_);
v___x_3010_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_evalCase___closed__1));
v___x_3011_ = lean_string_append(v___x_3009_, v___x_3010_);
v___x_3012_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_3012_, 0, v___x_3011_);
return v___x_3012_;
}
else
{
lean_object* v_values_3013_; lean_object* v_e_3014_; lean_object* v_rest_3015_; uint8_t v___x_3016_; 
v_values_3013_ = lean_ctor_get(v_x_3006_, 0);
lean_inc(v_values_3013_);
v_e_3014_ = lean_ctor_get(v_x_3006_, 1);
lean_inc(v_e_3014_);
v_rest_3015_ = lean_ctor_get(v_x_3006_, 2);
lean_inc(v_rest_3015_);
lean_dec_ref_known(v_x_3006_, 3);
v___x_3016_ = lp_TensorEngine_List_elem___at___00TensorEngine_Rules_opDepthCoherencePolicy_spec__0(v_v_3005_, v_values_3013_);
lean_dec(v_values_3013_);
if (v___x_3016_ == 0)
{
lean_dec(v_e_3014_);
v_x_3006_ = v_rest_3015_;
goto _start;
}
else
{
lean_object* v___x_3018_; 
lean_dec(v_rest_3015_);
v___x_3018_ = lp_TensorEngine_TensorEngine_Rules_eval(v_env_3004_, v_e_3014_, v_a_3007_);
return v___x_3018_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_evalCase___boxed(lean_object* v_env_3019_, lean_object* v_v_3020_, lean_object* v_x_3021_, lean_object* v_a_3022_){
_start:
{
lean_object* v_res_3023_; 
v_res_3023_ = lp_TensorEngine_TensorEngine_Rules_evalCase(v_env_3019_, v_v_3020_, v_x_3021_, v_a_3022_);
lean_dec_ref(v_v_3020_);
return v_res_3023_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_RuleSet_runForward(lean_object* v_rs_3024_, lean_object* v_op_3025_, lean_object* v_xs_3026_, lean_object* v_p_3027_, lean_object* v_ctx_3028_, lean_object* v_a_3029_){
_start:
{
lean_object* v_forward_3030_; lean_object* v___x_3031_; lean_object* v___x_3032_; lean_object* v___x_3033_; lean_object* v___x_3034_; 
v_forward_3030_ = lean_ctor_get(v_rs_3024_, 0);
lean_inc(v_forward_3030_);
lean_dec_ref(v_rs_3024_);
v___x_3031_ = lean_box(0);
v___x_3032_ = lean_box(0);
v___x_3033_ = lean_alloc_ctor(0, 7, 0);
lean_ctor_set(v___x_3033_, 0, v_op_3025_);
lean_ctor_set(v___x_3033_, 1, v_xs_3026_);
lean_ctor_set(v___x_3033_, 2, v___x_3031_);
lean_ctor_set(v___x_3033_, 3, v___x_3032_);
lean_ctor_set(v___x_3033_, 4, v_p_3027_);
lean_ctor_set(v___x_3033_, 5, v_ctx_3028_);
lean_ctor_set(v___x_3033_, 6, v___x_3031_);
v___x_3034_ = lp_TensorEngine_TensorEngine_Rules_eval(v___x_3033_, v_forward_3030_, v_a_3029_);
return v___x_3034_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_RuleSet_runDelta(lean_object* v_rs_3035_, lean_object* v_op_3036_, lean_object* v_xs_3037_, lean_object* v_dxs_3038_, lean_object* v_p_3039_, lean_object* v_ctx_3040_, lean_object* v_a_3041_){
_start:
{
lean_object* v_delta_3042_; lean_object* v___x_3043_; lean_object* v___x_3044_; lean_object* v___x_3045_; lean_object* v___x_3046_; 
v_delta_3042_ = lean_ctor_get(v_rs_3035_, 1);
lean_inc(v_delta_3042_);
lean_dec_ref(v_rs_3035_);
v___x_3043_ = lean_box(0);
v___x_3044_ = lean_box(0);
v___x_3045_ = lean_alloc_ctor(0, 7, 0);
lean_ctor_set(v___x_3045_, 0, v_op_3036_);
lean_ctor_set(v___x_3045_, 1, v_xs_3037_);
lean_ctor_set(v___x_3045_, 2, v_dxs_3038_);
lean_ctor_set(v___x_3045_, 3, v___x_3043_);
lean_ctor_set(v___x_3045_, 4, v_p_3039_);
lean_ctor_set(v___x_3045_, 5, v_ctx_3040_);
lean_ctor_set(v___x_3045_, 6, v___x_3044_);
v___x_3046_ = lp_TensorEngine_TensorEngine_Rules_eval(v___x_3045_, v_delta_3042_, v_a_3041_);
return v___x_3046_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_RuleSet_runBackward_spec__0(lean_object* v_g_3049_, lean_object* v_a_3050_, lean_object* v_factor_3051_, lean_object* v_op_3052_, lean_object* v_xs_3053_, lean_object* v_p_3054_, lean_object* v_x_3055_, lean_object* v_x_3056_, lean_object* v___y_3057_){
_start:
{
if (lean_obj_tag(v_x_3055_) == 0)
{
lean_object* v___x_3058_; lean_object* v___x_3059_; lean_object* v___x_3060_; 
lean_dec(v_p_3054_);
lean_dec(v_xs_3053_);
lean_dec_ref(v_op_3052_);
lean_dec(v_factor_3051_);
lean_dec_ref(v_a_3050_);
lean_dec(v_g_3049_);
v___x_3058_ = l_List_reverse___redArg(v_x_3056_);
v___x_3059_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_3059_, 0, v___x_3058_);
lean_ctor_set(v___x_3059_, 1, v___y_3057_);
v___x_3060_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_3060_, 0, v___x_3059_);
return v___x_3060_;
}
else
{
lean_object* v_head_3061_; lean_object* v_tail_3062_; lean_object* v___x_3064_; uint8_t v_isShared_3065_; uint8_t v_isSharedCheck_3090_; 
v_head_3061_ = lean_ctor_get(v_x_3055_, 0);
v_tail_3062_ = lean_ctor_get(v_x_3055_, 1);
v_isSharedCheck_3090_ = !lean_is_exclusive(v_x_3055_);
if (v_isSharedCheck_3090_ == 0)
{
v___x_3064_ = v_x_3055_;
v_isShared_3065_ = v_isSharedCheck_3090_;
goto v_resetjp_3063_;
}
else
{
lean_inc(v_tail_3062_);
lean_inc(v_head_3061_);
lean_dec(v_x_3055_);
v___x_3064_ = lean_box(0);
v_isShared_3065_ = v_isSharedCheck_3090_;
goto v_resetjp_3063_;
}
v_resetjp_3063_:
{
lean_object* v___x_3066_; lean_object* v___x_3067_; lean_object* v___x_3068_; lean_object* v___x_3069_; lean_object* v___x_3070_; lean_object* v___x_3071_; lean_object* v___x_3072_; lean_object* v___x_3073_; 
v___x_3066_ = lean_box(0);
lean_inc(v_g_3049_);
v___x_3067_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_3067_, 0, v_g_3049_);
v___x_3068_ = ((lean_object*)(lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_RuleSet_runBackward_spec__0___closed__0));
v___x_3069_ = lean_box(0);
v___x_3070_ = ((lean_object*)(lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_RuleSet_runBackward_spec__0___closed__1));
lean_inc(v_factor_3051_);
lean_inc_ref(v_a_3050_);
v___x_3071_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_3071_, 0, v_a_3050_);
lean_ctor_set(v___x_3071_, 1, v___x_3068_);
lean_ctor_set(v___x_3071_, 2, v_factor_3051_);
lean_ctor_set(v___x_3071_, 3, v___x_3069_);
lean_ctor_set(v___x_3071_, 4, v___x_3070_);
lean_ctor_set(v___x_3071_, 5, v___x_3069_);
lean_inc(v_p_3054_);
lean_inc(v_xs_3053_);
lean_inc_ref(v_op_3052_);
v___x_3072_ = lean_alloc_ctor(0, 7, 0);
lean_ctor_set(v___x_3072_, 0, v_op_3052_);
lean_ctor_set(v___x_3072_, 1, v_xs_3053_);
lean_ctor_set(v___x_3072_, 2, v___x_3066_);
lean_ctor_set(v___x_3072_, 3, v___x_3067_);
lean_ctor_set(v___x_3072_, 4, v_p_3054_);
lean_ctor_set(v___x_3072_, 5, v___x_3071_);
lean_ctor_set(v___x_3072_, 6, v___x_3066_);
v___x_3073_ = lp_TensorEngine_TensorEngine_Rules_eval(v___x_3072_, v_head_3061_, v___y_3057_);
if (lean_obj_tag(v___x_3073_) == 0)
{
lean_object* v_a_3074_; lean_object* v___x_3076_; uint8_t v_isShared_3077_; uint8_t v_isSharedCheck_3081_; 
lean_del_object(v___x_3064_);
lean_dec(v_tail_3062_);
lean_dec(v_x_3056_);
lean_dec(v_p_3054_);
lean_dec(v_xs_3053_);
lean_dec_ref(v_op_3052_);
lean_dec(v_factor_3051_);
lean_dec_ref(v_a_3050_);
lean_dec(v_g_3049_);
v_a_3074_ = lean_ctor_get(v___x_3073_, 0);
v_isSharedCheck_3081_ = !lean_is_exclusive(v___x_3073_);
if (v_isSharedCheck_3081_ == 0)
{
v___x_3076_ = v___x_3073_;
v_isShared_3077_ = v_isSharedCheck_3081_;
goto v_resetjp_3075_;
}
else
{
lean_inc(v_a_3074_);
lean_dec(v___x_3073_);
v___x_3076_ = lean_box(0);
v_isShared_3077_ = v_isSharedCheck_3081_;
goto v_resetjp_3075_;
}
v_resetjp_3075_:
{
lean_object* v___x_3079_; 
if (v_isShared_3077_ == 0)
{
v___x_3079_ = v___x_3076_;
goto v_reusejp_3078_;
}
else
{
lean_object* v_reuseFailAlloc_3080_; 
v_reuseFailAlloc_3080_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_3080_, 0, v_a_3074_);
v___x_3079_ = v_reuseFailAlloc_3080_;
goto v_reusejp_3078_;
}
v_reusejp_3078_:
{
return v___x_3079_;
}
}
}
else
{
lean_object* v_a_3082_; lean_object* v_fst_3083_; lean_object* v_snd_3084_; lean_object* v___x_3085_; lean_object* v___x_3087_; 
v_a_3082_ = lean_ctor_get(v___x_3073_, 0);
lean_inc(v_a_3082_);
lean_dec_ref_known(v___x_3073_, 1);
v_fst_3083_ = lean_ctor_get(v_a_3082_, 0);
lean_inc(v_fst_3083_);
v_snd_3084_ = lean_ctor_get(v_a_3082_, 1);
lean_inc(v_snd_3084_);
lean_dec(v_a_3082_);
v___x_3085_ = lp_TensorEngine_TensorEngine_Rules_Exp_maxList(v_fst_3083_);
if (v_isShared_3065_ == 0)
{
lean_ctor_set(v___x_3064_, 1, v_x_3056_);
lean_ctor_set(v___x_3064_, 0, v___x_3085_);
v___x_3087_ = v___x_3064_;
goto v_reusejp_3086_;
}
else
{
lean_object* v_reuseFailAlloc_3089_; 
v_reuseFailAlloc_3089_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_3089_, 0, v___x_3085_);
lean_ctor_set(v_reuseFailAlloc_3089_, 1, v_x_3056_);
v___x_3087_ = v_reuseFailAlloc_3089_;
goto v_reusejp_3086_;
}
v_reusejp_3086_:
{
v_x_3055_ = v_tail_3062_;
v_x_3056_ = v___x_3087_;
v___y_3057_ = v_snd_3084_;
goto _start;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_RuleSet_runBackward(lean_object* v_rs_3091_, lean_object* v_op_3092_, lean_object* v_xs_3093_, lean_object* v_g_3094_, lean_object* v_p_3095_, lean_object* v_factor_3096_, lean_object* v_a_3097_, lean_object* v_a_3098_){
_start:
{
lean_object* v_backward_3099_; lean_object* v___x_3100_; lean_object* v___x_3101_; 
v_backward_3099_ = lean_ctor_get(v_rs_3091_, 2);
lean_inc(v_backward_3099_);
lean_dec_ref(v_rs_3091_);
v___x_3100_ = lean_box(0);
v___x_3101_ = lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_RuleSet_runBackward_spec__0(v_g_3094_, v_a_3097_, v_factor_3096_, v_op_3092_, v_xs_3093_, v_p_3095_, v_backward_3099_, v___x_3100_, v_a_3098_);
return v___x_3101_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_RuleSet_runParamActivation(lean_object* v_rs_3103_, lean_object* v_op_3104_, lean_object* v_xs_3105_, lean_object* v_a_3106_, lean_object* v_factor_3107_, lean_object* v_a_3108_){
_start:
{
lean_object* v_paramActivation_3109_; lean_object* v___x_3110_; lean_object* v___x_3111_; 
v_paramActivation_3109_ = lean_ctor_get(v_rs_3103_, 3);
lean_inc(v_paramActivation_3109_);
lean_dec_ref(v_rs_3103_);
v___x_3110_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_RuleSet_runParamActivation___closed__0));
v___x_3111_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_paramActivation_3109_, v___x_3110_, v_a_3108_);
if (lean_obj_tag(v___x_3111_) == 0)
{
lean_object* v_a_3112_; lean_object* v___x_3114_; uint8_t v_isShared_3115_; uint8_t v_isSharedCheck_3119_; 
lean_dec(v_factor_3107_);
lean_dec_ref(v_a_3106_);
lean_dec(v_xs_3105_);
lean_dec_ref(v_op_3104_);
v_a_3112_ = lean_ctor_get(v___x_3111_, 0);
v_isSharedCheck_3119_ = !lean_is_exclusive(v___x_3111_);
if (v_isSharedCheck_3119_ == 0)
{
v___x_3114_ = v___x_3111_;
v_isShared_3115_ = v_isSharedCheck_3119_;
goto v_resetjp_3113_;
}
else
{
lean_inc(v_a_3112_);
lean_dec(v___x_3111_);
v___x_3114_ = lean_box(0);
v_isShared_3115_ = v_isSharedCheck_3119_;
goto v_resetjp_3113_;
}
v_resetjp_3113_:
{
lean_object* v___x_3117_; 
if (v_isShared_3115_ == 0)
{
v___x_3117_ = v___x_3114_;
goto v_reusejp_3116_;
}
else
{
lean_object* v_reuseFailAlloc_3118_; 
v_reuseFailAlloc_3118_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_3118_, 0, v_a_3112_);
v___x_3117_ = v_reuseFailAlloc_3118_;
goto v_reusejp_3116_;
}
v_reusejp_3116_:
{
return v___x_3117_;
}
}
}
else
{
lean_object* v_a_3120_; lean_object* v_fst_3121_; lean_object* v_snd_3122_; lean_object* v___x_3123_; lean_object* v___x_3124_; lean_object* v___x_3125_; lean_object* v___x_3126_; lean_object* v___x_3127_; lean_object* v___x_3128_; lean_object* v___x_3129_; lean_object* v___x_3130_; 
v_a_3120_ = lean_ctor_get(v___x_3111_, 0);
lean_inc(v_a_3120_);
lean_dec_ref_known(v___x_3111_, 1);
v_fst_3121_ = lean_ctor_get(v_a_3120_, 0);
lean_inc(v_fst_3121_);
v_snd_3122_ = lean_ctor_get(v_a_3120_, 1);
lean_inc(v_snd_3122_);
lean_dec(v_a_3120_);
v___x_3123_ = lean_box(0);
v___x_3124_ = lean_box(0);
v___x_3125_ = ((lean_object*)(lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_RuleSet_runBackward_spec__0___closed__0));
v___x_3126_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_3126_, 0, v_factor_3107_);
v___x_3127_ = ((lean_object*)(lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_RuleSet_runBackward_spec__0___closed__1));
v___x_3128_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_3128_, 0, v_a_3106_);
lean_ctor_set(v___x_3128_, 1, v___x_3125_);
lean_ctor_set(v___x_3128_, 2, v___x_3126_);
lean_ctor_set(v___x_3128_, 3, v___x_3124_);
lean_ctor_set(v___x_3128_, 4, v___x_3127_);
lean_ctor_set(v___x_3128_, 5, v___x_3124_);
v___x_3129_ = lean_alloc_ctor(0, 7, 0);
lean_ctor_set(v___x_3129_, 0, v_op_3104_);
lean_ctor_set(v___x_3129_, 1, v_xs_3105_);
lean_ctor_set(v___x_3129_, 2, v___x_3123_);
lean_ctor_set(v___x_3129_, 3, v___x_3124_);
lean_ctor_set(v___x_3129_, 4, v___x_3124_);
lean_ctor_set(v___x_3129_, 5, v___x_3128_);
lean_ctor_set(v___x_3129_, 6, v___x_3123_);
v___x_3130_ = lp_TensorEngine_TensorEngine_Rules_eval(v___x_3129_, v_fst_3121_, v_snd_3122_);
if (lean_obj_tag(v___x_3130_) == 0)
{
lean_object* v_a_3131_; lean_object* v___x_3133_; uint8_t v_isShared_3134_; uint8_t v_isSharedCheck_3138_; 
v_a_3131_ = lean_ctor_get(v___x_3130_, 0);
v_isSharedCheck_3138_ = !lean_is_exclusive(v___x_3130_);
if (v_isSharedCheck_3138_ == 0)
{
v___x_3133_ = v___x_3130_;
v_isShared_3134_ = v_isSharedCheck_3138_;
goto v_resetjp_3132_;
}
else
{
lean_inc(v_a_3131_);
lean_dec(v___x_3130_);
v___x_3133_ = lean_box(0);
v_isShared_3134_ = v_isSharedCheck_3138_;
goto v_resetjp_3132_;
}
v_resetjp_3132_:
{
lean_object* v___x_3136_; 
if (v_isShared_3134_ == 0)
{
v___x_3136_ = v___x_3133_;
goto v_reusejp_3135_;
}
else
{
lean_object* v_reuseFailAlloc_3137_; 
v_reuseFailAlloc_3137_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_3137_, 0, v_a_3131_);
v___x_3136_ = v_reuseFailAlloc_3137_;
goto v_reusejp_3135_;
}
v_reusejp_3135_:
{
return v___x_3136_;
}
}
}
else
{
lean_object* v_a_3139_; lean_object* v_fst_3140_; lean_object* v_snd_3141_; lean_object* v___x_3142_; 
v_a_3139_ = lean_ctor_get(v___x_3130_, 0);
lean_inc(v_a_3139_);
lean_dec_ref_known(v___x_3130_, 1);
v_fst_3140_ = lean_ctor_get(v_a_3139_, 0);
lean_inc(v_fst_3140_);
v_snd_3141_ = lean_ctor_get(v_a_3139_, 1);
lean_inc(v_snd_3141_);
lean_dec(v_a_3139_);
v___x_3142_ = lp_TensorEngine_TensorEngine_Rules_oneTerm(v_fst_3140_, v_snd_3141_);
return v___x_3142_;
}
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Read(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Rules_Lang(uint8_t builtin) {
lean_object * res;
if (_G_initialized) return lean_io_result_mk_ok(lean_box(0));
_G_initialized = true;
lean_initialize_runtime_module();
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Read(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
