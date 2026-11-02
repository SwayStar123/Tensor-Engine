// Lean compiler output
// Module: TensorEngine.Rules.Read
// Imports: public import Init public meta import Init public import TensorEngine.Rules.Claims.ConcatForward public import TensorEngine.Rules.Claims.MulDelta public import TensorEngine.Rules.Claims.RouteNormalizer public import TensorEngine.Rules.Gains public import TensorEngine.Rules.Op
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
lean_object* lp_TensorEngine_TensorEngine_Rules_need___redArg(lean_object*, lean_object*, lean_object*);
lean_object* l_List_reverse___redArg(lean_object*);
uint8_t lean_string_dec_eq(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_add(lean_object*, lean_object*);
lean_object* l_Nat_cast___at___00Dyadic_toRat_spec__0(lean_object*);
lean_object* l_Rat_neg(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_smul(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_max(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_updateGains(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_propagationGain(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_List_appendTR___redArg(lean_object*, lean_object*);
lean_object* lean_array_to_list(lean_object*);
lean_object* lean_array_push(lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD;
lean_object* lp_TensorEngine_TensorEngine_Rules_Claim_present(lean_object*, lean_object*, lean_object*);
lean_object* lean_mk_empty_array_with_capacity(lean_object*);
lean_object* l_List_foldl___at___00Array_appendList_spec__0___redArg(lean_object*, lean_object*);
uint8_t l_instDecidableEqRat_decEq(lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_MUL__DELTA;
lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_Claim_termValue_spec__0(lean_object*, lean_object*);
lean_object* l_List_zipWith___at___00List_zip_spec__0___redArg(lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ROUTE__NORMALIZER;
lean_object* lp_TensorEngine_TensorEngine_Rules_Claim_exponent(lean_object*, lean_object*, lean_object*);
lean_object* l_List_get_x3fInternal___redArg(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_sub(lean_object*, lean_object*);
lean_object* lean_string_append(lean_object*, lean_object*);
uint8_t l_List_isEmpty___redArg(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_maxOf(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_alignedGain(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_sumGains(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_prune(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_requireLe(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "deviation"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "independent"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "prop"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "aligned"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "shared"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy___closed__4_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "local"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy___closed__5_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy(lean_object*, uint8_t);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_elem___at___00TensorEngine_Rules_opDepthCoherencePolicy_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_elem___at___00TensorEngine_Rules_opDepthCoherencePolicy_spec__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_opDepthCoherencePolicy(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_opDepthCoherencePolicy___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_structureOf_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_structureOf_spec__0___boxed(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_structureOf___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "op.param"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_structureOf___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_structureOf___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_structureOf(lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_positionsOf___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_positionsOf___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_positionsOf___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_positionsOf___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_positionsOf(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_backwardPositionsOf(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_rankOf(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_initCoherent(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_initCoherent___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_shareOf_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_shareOf_spec__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_shareOf(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_shareOf___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_any___at___00TensorEngine_Rules_depthReadLogitChanges_spec__0(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_any___at___00TensorEngine_Rules_depthReadLogitChanges_spec__0___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_depthReadLogitChanges_spec__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_depthReadLogitChanges(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_depthReadLogitChanges___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_broadcastMeanOf_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_broadcastMeanOf_spec__0___boxed(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_broadcastMeanOf___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 28, .m_capacity = 28, .m_length = 27, .m_data = "broadcast gradient mean of "};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_broadcastMeanOf___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_broadcastMeanOf___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_broadcastMeanOf___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 18, .m_capacity = 18, .m_length = 17, .m_data = " was not resolved"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_broadcastMeanOf___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_broadcastMeanOf___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_broadcastMeanOf___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "init"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_broadcastMeanOf___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_broadcastMeanOf___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_broadcastMeanOf(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_broadcastMeanOf___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_beq___at___00List_elem___at___00TensorEngine_Rules_concatTotal_spec__0_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_beq___at___00List_elem___at___00TensorEngine_Rules_concatTotal_spec__0_spec__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_elem___at___00TensorEngine_Rules_concatTotal_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_elem___at___00TensorEngine_Rules_concatTotal_spec__0___boxed(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_concatTotal___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 35, .m_capacity = 35, .m_length = 34, .m_data = "concat: no part dominates the size"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_concatTotal___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_concatTotal___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_concatTotal___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_concatTotal___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_concatTotal___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_concatTotal___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_concatTotal(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_concat_spec__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "a"};
static const lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_concat_spec__1___closed__0 = (const lean_object*)&lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_concat_spec__1___closed__0_value;
static const lean_string_object lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_concat_spec__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "size_a"};
static const lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_concat_spec__1___closed__1 = (const lean_object*)&lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_concat_spec__1___closed__1_value;
static const lean_string_object lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_concat_spec__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "total"};
static const lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_concat_spec__1___closed__2 = (const lean_object*)&lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_concat_spec__1___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_concat_spec__1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_filterMapTR_go___at___00TensorEngine_Rules_concat_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Rules_concat_spec__2(lean_object*, lean_object*);
static const lean_array_object lp_TensorEngine_TensorEngine_Rules_concat___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_array_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 246}, .m_size = 0, .m_capacity = 0, .m_data = {}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_concat___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_concat___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_concat(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Rules_sumOpt_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_sumOpt(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_filterMapTR_go___at___00TensorEngine_Rules_keep_spec__0(lean_object*, lean_object*);
static const lean_array_object lp_TensorEngine_TensorEngine_Rules_keep___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_array_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 246}, .m_size = 0, .m_capacity = 0, .m_data = {}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_keep___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_keep___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_keep(lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_pick___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "a picked term"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_pick___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_pick___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_pick___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "training"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_pick___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_pick___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_pick(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_pick___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_copyCommonAt(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_copyCommonAt___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_productDelta_spec__0(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_productDelta___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "da"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_productDelta___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_productDelta___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_productDelta___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "b"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_productDelta___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_productDelta___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_productDelta___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "db"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_productDelta___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_productDelta___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_productDelta(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_valueChangeGains(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_averagedProductDelta_spec__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Rules_averagedProductDelta_spec__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_averagedProductDelta_spec__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_averagedProductDelta___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_productDelta___closed__0_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_averagedProductDelta___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_averagedProductDelta___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_averagedProductDelta(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_routeWeights___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "attrs[top]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_routeWeights___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_routeWeights___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_routeWeights___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "top"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_routeWeights___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_routeWeights___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_routeWeights___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "score"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_routeWeights___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_routeWeights___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_routeWeights___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "normalizer"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_routeWeights___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_routeWeights___closed__3_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_routeWeights(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_nth___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_nth___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_nth(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_nth___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_ctxFactor___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "attrs[factor]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_ctxFactor___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_ctxFactor___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_ctxFactor(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_bounded(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_slotParts___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_slotParts(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_slot_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_slot_spec__0___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_slot___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_slot___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_slot(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_slot___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_slot_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_slot_spec__0___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_noiseChannels___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "noise"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_noiseChannels___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_noiseChannels___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_noiseChannels___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "example_noise"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_noiseChannels___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_noiseChannels___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_noiseChannels___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_noiseChannels___closed__1_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_noiseChannels___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_noiseChannels___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_noiseChannels___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_noiseChannels___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_noiseChannels___closed__2_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_noiseChannels___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_noiseChannels___closed__3_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_noiseChannels = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_noiseChannels___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_dropoutNoiseChannel___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "coordinate"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_dropoutNoiseChannel___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_dropoutNoiseChannel___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_dropoutNoiseChannel(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_dropoutNoiseChannel___boxed(lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_pretrainedShape(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_pretrainedShape___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy(lean_object* v_channel_7_, uint8_t v_tied_8_){
_start:
{
uint8_t v___y_10_; lean_object* v___x_20_; uint8_t v___x_21_; 
v___x_20_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy___closed__4));
v___x_21_ = lean_string_dec_eq(v_channel_7_, v___x_20_);
if (v___x_21_ == 0)
{
lean_object* v___x_22_; uint8_t v___x_23_; 
v___x_22_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy___closed__5));
v___x_23_ = lean_string_dec_eq(v_channel_7_, v___x_22_);
v___y_10_ = v___x_23_;
goto v___jp_9_;
}
else
{
v___y_10_ = v___x_21_;
goto v___jp_9_;
}
v___jp_9_:
{
if (v___y_10_ == 0)
{
lean_object* v___x_11_; uint8_t v___x_12_; 
v___x_11_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy___closed__0));
v___x_12_ = lean_string_dec_eq(v_channel_7_, v___x_11_);
if (v___x_12_ == 0)
{
if (v_tied_8_ == 0)
{
lean_object* v___x_13_; 
v___x_13_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy___closed__1));
return v___x_13_;
}
else
{
lean_object* v___x_14_; uint8_t v___x_15_; 
v___x_14_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy___closed__2));
v___x_15_ = lean_string_dec_eq(v_channel_7_, v___x_14_);
if (v___x_15_ == 0)
{
lean_object* v___x_16_; 
v___x_16_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy___closed__1));
return v___x_16_;
}
else
{
lean_object* v___x_17_; 
v___x_17_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy___closed__3));
return v___x_17_;
}
}
}
else
{
lean_object* v___x_18_; 
v___x_18_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy___closed__3));
return v___x_18_;
}
}
else
{
lean_object* v___x_19_; 
v___x_19_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy___closed__3));
return v___x_19_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy___boxed(lean_object* v_channel_24_, lean_object* v_tied_25_){
_start:
{
uint8_t v_tied_boxed_26_; lean_object* v_res_27_; 
v_tied_boxed_26_ = lean_unbox(v_tied_25_);
v_res_27_ = lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy(v_channel_24_, v_tied_boxed_26_);
lean_dec_ref(v_channel_24_);
return v_res_27_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_elem___at___00TensorEngine_Rules_opDepthCoherencePolicy_spec__0(lean_object* v_a_28_, lean_object* v_x_29_){
_start:
{
if (lean_obj_tag(v_x_29_) == 0)
{
uint8_t v___x_30_; 
v___x_30_ = 0;
return v___x_30_;
}
else
{
lean_object* v_head_31_; lean_object* v_tail_32_; uint8_t v___x_33_; 
v_head_31_ = lean_ctor_get(v_x_29_, 0);
v_tail_32_ = lean_ctor_get(v_x_29_, 1);
v___x_33_ = lean_string_dec_eq(v_a_28_, v_head_31_);
if (v___x_33_ == 0)
{
v_x_29_ = v_tail_32_;
goto _start;
}
else
{
return v___x_33_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_elem___at___00TensorEngine_Rules_opDepthCoherencePolicy_spec__0___boxed(lean_object* v_a_35_, lean_object* v_x_36_){
_start:
{
uint8_t v_res_37_; lean_object* v_r_38_; 
v_res_37_ = lp_TensorEngine_List_elem___at___00TensorEngine_Rules_opDepthCoherencePolicy_spec__0(v_a_35_, v_x_36_);
lean_dec(v_x_36_);
lean_dec_ref(v_a_35_);
v_r_38_ = lean_box(v_res_37_);
return v_r_38_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_opDepthCoherencePolicy(lean_object* v_op_39_, lean_object* v_a_40_, lean_object* v_channel_41_){
_start:
{
lean_object* v_depthTied_42_; lean_object* v_outputName_43_; uint8_t v___x_44_; lean_object* v___x_45_; 
v_depthTied_42_ = lean_ctor_get(v_a_40_, 9);
v_outputName_43_ = lean_ctor_get(v_op_39_, 27);
v___x_44_ = lp_TensorEngine_List_elem___at___00TensorEngine_Rules_opDepthCoherencePolicy_spec__0(v_outputName_43_, v_depthTied_42_);
v___x_45_ = lp_TensorEngine_TensorEngine_Rules_depthCoherencePolicy(v_channel_41_, v___x_44_);
return v___x_45_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_opDepthCoherencePolicy___boxed(lean_object* v_op_46_, lean_object* v_a_47_, lean_object* v_channel_48_){
_start:
{
lean_object* v_res_49_; 
v_res_49_ = lp_TensorEngine_TensorEngine_Rules_opDepthCoherencePolicy(v_op_46_, v_a_47_, v_channel_48_);
lean_dec_ref(v_channel_48_);
lean_dec_ref(v_a_47_);
lean_dec_ref(v_op_46_);
return v_res_49_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_structureOf_spec__0(lean_object* v_fst_50_, lean_object* v_x_51_){
_start:
{
if (lean_obj_tag(v_x_51_) == 0)
{
lean_object* v___x_52_; 
v___x_52_ = lean_box(0);
return v___x_52_;
}
else
{
lean_object* v_head_53_; lean_object* v_tail_54_; lean_object* v_fst_55_; uint8_t v___x_56_; 
v_head_53_ = lean_ctor_get(v_x_51_, 0);
v_tail_54_ = lean_ctor_get(v_x_51_, 1);
v_fst_55_ = lean_ctor_get(v_head_53_, 0);
v___x_56_ = lean_string_dec_eq(v_fst_55_, v_fst_50_);
if (v___x_56_ == 0)
{
v_x_51_ = v_tail_54_;
goto _start;
}
else
{
lean_object* v___x_58_; 
lean_inc(v_head_53_);
v___x_58_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_58_, 0, v_head_53_);
return v___x_58_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_structureOf_spec__0___boxed(lean_object* v_fst_59_, lean_object* v_x_60_){
_start:
{
lean_object* v_res_61_; 
v_res_61_ = lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_structureOf_spec__0(v_fst_59_, v_x_60_);
lean_dec(v_x_60_);
lean_dec_ref(v_fst_59_);
return v_res_61_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_structureOf(lean_object* v_op_63_, lean_object* v_a_64_, lean_object* v_a_65_){
_start:
{
lean_object* v_paramName_66_; lean_object* v___x_67_; lean_object* v___x_68_; 
v_paramName_66_ = lean_ctor_get(v_op_63_, 2);
lean_inc(v_paramName_66_);
lean_dec_ref(v_op_63_);
v___x_67_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_structureOf___closed__0));
v___x_68_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_paramName_66_, v___x_67_, v_a_65_);
if (lean_obj_tag(v___x_68_) == 0)
{
lean_dec_ref(v_a_64_);
return v___x_68_;
}
else
{
lean_object* v_a_69_; lean_object* v___x_71_; uint8_t v_isShared_72_; uint8_t v_isSharedCheck_93_; 
v_a_69_ = lean_ctor_get(v___x_68_, 0);
v_isSharedCheck_93_ = !lean_is_exclusive(v___x_68_);
if (v_isSharedCheck_93_ == 0)
{
v___x_71_ = v___x_68_;
v_isShared_72_ = v_isSharedCheck_93_;
goto v_resetjp_70_;
}
else
{
lean_inc(v_a_69_);
lean_dec(v___x_68_);
v___x_71_ = lean_box(0);
v_isShared_72_ = v_isSharedCheck_93_;
goto v_resetjp_70_;
}
v_resetjp_70_:
{
lean_object* v_fst_73_; lean_object* v_snd_74_; lean_object* v___x_76_; uint8_t v_isShared_77_; uint8_t v_isSharedCheck_92_; 
v_fst_73_ = lean_ctor_get(v_a_69_, 0);
v_snd_74_ = lean_ctor_get(v_a_69_, 1);
v_isSharedCheck_92_ = !lean_is_exclusive(v_a_69_);
if (v_isSharedCheck_92_ == 0)
{
v___x_76_ = v_a_69_;
v_isShared_77_ = v_isSharedCheck_92_;
goto v_resetjp_75_;
}
else
{
lean_inc(v_snd_74_);
lean_inc(v_fst_73_);
lean_dec(v_a_69_);
v___x_76_ = lean_box(0);
v_isShared_77_ = v_isSharedCheck_92_;
goto v_resetjp_75_;
}
v_resetjp_75_:
{
lean_object* v___y_79_; lean_object* v_updateAlignment_86_; lean_object* v_structures_87_; lean_object* v___x_88_; lean_object* v___x_89_; 
v_updateAlignment_86_ = lean_ctor_get(v_a_64_, 0);
lean_inc_ref(v_updateAlignment_86_);
v_structures_87_ = lean_ctor_get(v_a_64_, 1);
lean_inc(v_structures_87_);
lean_dec_ref(v_a_64_);
v___x_88_ = l_List_reverse___redArg(v_structures_87_);
v___x_89_ = lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_structureOf_spec__0(v_fst_73_, v___x_88_);
lean_dec(v___x_88_);
lean_dec(v_fst_73_);
if (lean_obj_tag(v___x_89_) == 0)
{
v___y_79_ = v_updateAlignment_86_;
goto v___jp_78_;
}
else
{
lean_object* v_val_90_; lean_object* v_snd_91_; 
lean_dec_ref(v_updateAlignment_86_);
v_val_90_ = lean_ctor_get(v___x_89_, 0);
lean_inc(v_val_90_);
lean_dec_ref_known(v___x_89_, 1);
v_snd_91_ = lean_ctor_get(v_val_90_, 1);
lean_inc(v_snd_91_);
lean_dec(v_val_90_);
v___y_79_ = v_snd_91_;
goto v___jp_78_;
}
v___jp_78_:
{
lean_object* v___x_81_; 
if (v_isShared_77_ == 0)
{
lean_ctor_set(v___x_76_, 0, v___y_79_);
v___x_81_ = v___x_76_;
goto v_reusejp_80_;
}
else
{
lean_object* v_reuseFailAlloc_85_; 
v_reuseFailAlloc_85_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_85_, 0, v___y_79_);
lean_ctor_set(v_reuseFailAlloc_85_, 1, v_snd_74_);
v___x_81_ = v_reuseFailAlloc_85_;
goto v_reusejp_80_;
}
v_reusejp_80_:
{
lean_object* v___x_83_; 
if (v_isShared_72_ == 0)
{
lean_ctor_set(v___x_71_, 0, v___x_81_);
v___x_83_ = v___x_71_;
goto v_reusejp_82_;
}
else
{
lean_object* v_reuseFailAlloc_84_; 
v_reuseFailAlloc_84_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_84_, 0, v___x_81_);
v___x_83_ = v_reuseFailAlloc_84_;
goto v_reusejp_82_;
}
v_reusejp_82_:
{
return v___x_83_;
}
}
}
}
}
}
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_positionsOf___closed__0(void){
_start:
{
lean_object* v___x_94_; lean_object* v___x_95_; 
v___x_94_ = lean_unsigned_to_nat(1u);
v___x_95_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_94_);
return v___x_95_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_positionsOf___closed__1(void){
_start:
{
lean_object* v___x_96_; lean_object* v___x_97_; 
v___x_96_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_positionsOf___closed__0, &lp_TensorEngine_TensorEngine_Rules_positionsOf___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_positionsOf___closed__0);
v___x_97_ = l_Rat_neg(v___x_96_);
return v___x_97_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_positionsOf(lean_object* v_op_98_){
_start:
{
lean_object* v_positions_99_; lean_object* v_actionPositions_100_; lean_object* v_support_101_; lean_object* v_supportOver_102_; 
v_positions_99_ = lean_ctor_get(v_op_98_, 5);
lean_inc(v_positions_99_);
v_actionPositions_100_ = lean_ctor_get(v_op_98_, 7);
lean_inc(v_actionPositions_100_);
v_support_101_ = lean_ctor_get(v_op_98_, 21);
lean_inc(v_support_101_);
v_supportOver_102_ = lean_ctor_get(v_op_98_, 22);
lean_inc(v_supportOver_102_);
lean_dec_ref(v_op_98_);
if (lean_obj_tag(v_actionPositions_100_) == 0)
{
if (lean_obj_tag(v_support_101_) == 1)
{
if (lean_obj_tag(v_supportOver_102_) == 1)
{
lean_object* v_val_106_; lean_object* v_val_107_; lean_object* v___x_108_; lean_object* v___y_110_; 
v_val_106_ = lean_ctor_get(v_support_101_, 0);
lean_inc(v_val_106_);
lean_dec_ref_known(v_support_101_, 1);
v_val_107_ = lean_ctor_get(v_supportOver_102_, 0);
lean_inc(v_val_107_);
lean_dec_ref_known(v_supportOver_102_, 1);
v___x_108_ = lean_box(0);
if (lean_obj_tag(v_positions_99_) == 0)
{
v___y_110_ = v___x_108_;
goto v___jp_109_;
}
else
{
lean_object* v_val_117_; 
v_val_117_ = lean_ctor_get(v_positions_99_, 0);
lean_inc(v_val_117_);
lean_dec_ref_known(v_positions_99_, 1);
v___y_110_ = v_val_117_;
goto v___jp_109_;
}
v___jp_109_:
{
lean_object* v___x_111_; lean_object* v___x_112_; lean_object* v___x_113_; lean_object* v___x_114_; lean_object* v___x_115_; lean_object* v___x_116_; 
v___x_111_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v___x_108_, v___y_110_);
v___x_112_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v___x_111_, v_val_106_);
v___x_113_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_positionsOf___closed__1, &lp_TensorEngine_TensorEngine_Rules_positionsOf___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_positionsOf___closed__1);
v___x_114_ = lp_TensorEngine_TensorEngine_Rules_Exp_smul(v___x_113_, v_val_107_);
v___x_115_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v___x_112_, v___x_114_);
v___x_116_ = lp_TensorEngine_TensorEngine_Rules_Exp_max(v___x_108_, v___x_115_);
return v___x_116_;
}
}
else
{
lean_dec_ref_known(v_support_101_, 1);
lean_dec(v_supportOver_102_);
goto v___jp_103_;
}
}
else
{
lean_dec(v_supportOver_102_);
lean_dec(v_support_101_);
goto v___jp_103_;
}
}
else
{
lean_object* v_val_118_; 
lean_dec(v_supportOver_102_);
lean_dec(v_support_101_);
lean_dec(v_positions_99_);
v_val_118_ = lean_ctor_get(v_actionPositions_100_, 0);
lean_inc(v_val_118_);
lean_dec_ref_known(v_actionPositions_100_, 1);
return v_val_118_;
}
v___jp_103_:
{
if (lean_obj_tag(v_positions_99_) == 0)
{
lean_object* v___x_104_; 
v___x_104_ = lean_box(0);
return v___x_104_;
}
else
{
lean_object* v_val_105_; 
v_val_105_ = lean_ctor_get(v_positions_99_, 0);
lean_inc(v_val_105_);
lean_dec_ref_known(v_positions_99_, 1);
return v_val_105_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_backwardPositionsOf(lean_object* v_op_119_){
_start:
{
lean_object* v_backwardActionPositions_120_; 
v_backwardActionPositions_120_ = lean_ctor_get(v_op_119_, 8);
if (lean_obj_tag(v_backwardActionPositions_120_) == 0)
{
lean_object* v___x_121_; 
v___x_121_ = lp_TensorEngine_TensorEngine_Rules_positionsOf(v_op_119_);
return v___x_121_;
}
else
{
lean_object* v_val_122_; 
lean_inc_ref(v_backwardActionPositions_120_);
lean_dec_ref(v_op_119_);
v_val_122_ = lean_ctor_get(v_backwardActionPositions_120_, 0);
lean_inc(v_val_122_);
lean_dec_ref_known(v_backwardActionPositions_120_, 1);
return v_val_122_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_rankOf(lean_object* v_op_123_, lean_object* v_a_124_, lean_object* v_a_125_){
_start:
{
lean_object* v_paramName_126_; lean_object* v_uses_127_; lean_object* v___x_128_; lean_object* v___x_129_; 
v_paramName_126_ = lean_ctor_get(v_op_123_, 2);
lean_inc(v_paramName_126_);
v_uses_127_ = lean_ctor_get(v_op_123_, 6);
lean_inc(v_uses_127_);
lean_dec_ref(v_op_123_);
v___x_128_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_structureOf___closed__0));
v___x_129_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_paramName_126_, v___x_128_, v_a_125_);
if (lean_obj_tag(v___x_129_) == 0)
{
lean_object* v_a_130_; lean_object* v___x_132_; uint8_t v_isShared_133_; uint8_t v_isSharedCheck_137_; 
lean_dec(v_uses_127_);
lean_dec_ref(v_a_124_);
v_a_130_ = lean_ctor_get(v___x_129_, 0);
v_isSharedCheck_137_ = !lean_is_exclusive(v___x_129_);
if (v_isSharedCheck_137_ == 0)
{
v___x_132_ = v___x_129_;
v_isShared_133_ = v_isSharedCheck_137_;
goto v_resetjp_131_;
}
else
{
lean_inc(v_a_130_);
lean_dec(v___x_129_);
v___x_132_ = lean_box(0);
v_isShared_133_ = v_isSharedCheck_137_;
goto v_resetjp_131_;
}
v_resetjp_131_:
{
lean_object* v___x_135_; 
if (v_isShared_133_ == 0)
{
v___x_135_ = v___x_132_;
goto v_reusejp_134_;
}
else
{
lean_object* v_reuseFailAlloc_136_; 
v_reuseFailAlloc_136_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_136_, 0, v_a_130_);
v___x_135_ = v_reuseFailAlloc_136_;
goto v_reusejp_134_;
}
v_reusejp_134_:
{
return v___x_135_;
}
}
}
else
{
lean_object* v_a_138_; lean_object* v___x_140_; uint8_t v_isShared_141_; uint8_t v_isSharedCheck_178_; 
v_a_138_ = lean_ctor_get(v___x_129_, 0);
v_isSharedCheck_178_ = !lean_is_exclusive(v___x_129_);
if (v_isSharedCheck_178_ == 0)
{
v___x_140_ = v___x_129_;
v_isShared_141_ = v_isSharedCheck_178_;
goto v_resetjp_139_;
}
else
{
lean_inc(v_a_138_);
lean_dec(v___x_129_);
v___x_140_ = lean_box(0);
v_isShared_141_ = v_isSharedCheck_178_;
goto v_resetjp_139_;
}
v_resetjp_139_:
{
lean_object* v_fst_142_; lean_object* v_snd_143_; lean_object* v___x_145_; uint8_t v_isShared_146_; uint8_t v_isSharedCheck_177_; 
v_fst_142_ = lean_ctor_get(v_a_138_, 0);
v_snd_143_ = lean_ctor_get(v_a_138_, 1);
v_isSharedCheck_177_ = !lean_is_exclusive(v_a_138_);
if (v_isSharedCheck_177_ == 0)
{
v___x_145_ = v_a_138_;
v_isShared_146_ = v_isSharedCheck_177_;
goto v_resetjp_144_;
}
else
{
lean_inc(v_snd_143_);
lean_inc(v_fst_142_);
lean_dec(v_a_138_);
v___x_145_ = lean_box(0);
v_isShared_146_ = v_isSharedCheck_177_;
goto v_resetjp_144_;
}
v_resetjp_144_:
{
lean_object* v___y_148_; lean_object* v___y_157_; lean_object* v_updateRanks_160_; lean_object* v_usesRank_161_; uint8_t v___x_162_; 
v_updateRanks_160_ = lean_ctor_get(v_a_124_, 6);
lean_inc(v_updateRanks_160_);
v_usesRank_161_ = lean_ctor_get(v_a_124_, 7);
lean_inc(v_usesRank_161_);
lean_dec_ref(v_a_124_);
v___x_162_ = lp_TensorEngine_List_elem___at___00TensorEngine_Rules_opDepthCoherencePolicy_spec__0(v_fst_142_, v_usesRank_161_);
lean_dec(v_usesRank_161_);
if (v___x_162_ == 0)
{
lean_object* v___x_163_; lean_object* v___x_164_; 
lean_del_object(v___x_145_);
lean_del_object(v___x_140_);
lean_dec(v_uses_127_);
v___x_163_ = l_List_reverse___redArg(v_updateRanks_160_);
v___x_164_ = lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_Claim_termValue_spec__0(v_fst_142_, v___x_163_);
lean_dec(v___x_163_);
lean_dec(v_fst_142_);
if (lean_obj_tag(v___x_164_) == 0)
{
lean_object* v___x_165_; 
v___x_165_ = lean_box(0);
v___y_157_ = v___x_165_;
goto v___jp_156_;
}
else
{
lean_object* v_val_166_; lean_object* v___x_168_; uint8_t v_isShared_169_; uint8_t v_isSharedCheck_174_; 
v_val_166_ = lean_ctor_get(v___x_164_, 0);
v_isSharedCheck_174_ = !lean_is_exclusive(v___x_164_);
if (v_isSharedCheck_174_ == 0)
{
v___x_168_ = v___x_164_;
v_isShared_169_ = v_isSharedCheck_174_;
goto v_resetjp_167_;
}
else
{
lean_inc(v_val_166_);
lean_dec(v___x_164_);
v___x_168_ = lean_box(0);
v_isShared_169_ = v_isSharedCheck_174_;
goto v_resetjp_167_;
}
v_resetjp_167_:
{
lean_object* v_snd_170_; lean_object* v___x_172_; 
v_snd_170_ = lean_ctor_get(v_val_166_, 1);
lean_inc(v_snd_170_);
lean_dec(v_val_166_);
if (v_isShared_169_ == 0)
{
lean_ctor_set(v___x_168_, 0, v_snd_170_);
v___x_172_ = v___x_168_;
goto v_reusejp_171_;
}
else
{
lean_object* v_reuseFailAlloc_173_; 
v_reuseFailAlloc_173_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_173_, 0, v_snd_170_);
v___x_172_ = v_reuseFailAlloc_173_;
goto v_reusejp_171_;
}
v_reusejp_171_:
{
v___y_157_ = v___x_172_;
goto v___jp_156_;
}
}
}
}
else
{
lean_dec(v_updateRanks_160_);
lean_dec(v_fst_142_);
if (lean_obj_tag(v_uses_127_) == 0)
{
lean_object* v___x_175_; 
v___x_175_ = lean_box(0);
v___y_148_ = v___x_175_;
goto v___jp_147_;
}
else
{
lean_object* v_val_176_; 
v_val_176_ = lean_ctor_get(v_uses_127_, 0);
lean_inc(v_val_176_);
lean_dec_ref_known(v_uses_127_, 1);
v___y_148_ = v_val_176_;
goto v___jp_147_;
}
}
v___jp_147_:
{
lean_object* v___x_149_; lean_object* v___x_151_; 
v___x_149_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_149_, 0, v___y_148_);
if (v_isShared_146_ == 0)
{
lean_ctor_set(v___x_145_, 0, v___x_149_);
v___x_151_ = v___x_145_;
goto v_reusejp_150_;
}
else
{
lean_object* v_reuseFailAlloc_155_; 
v_reuseFailAlloc_155_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_155_, 0, v___x_149_);
lean_ctor_set(v_reuseFailAlloc_155_, 1, v_snd_143_);
v___x_151_ = v_reuseFailAlloc_155_;
goto v_reusejp_150_;
}
v_reusejp_150_:
{
lean_object* v___x_153_; 
if (v_isShared_141_ == 0)
{
lean_ctor_set(v___x_140_, 0, v___x_151_);
v___x_153_ = v___x_140_;
goto v_reusejp_152_;
}
else
{
lean_object* v_reuseFailAlloc_154_; 
v_reuseFailAlloc_154_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_154_, 0, v___x_151_);
v___x_153_ = v_reuseFailAlloc_154_;
goto v_reusejp_152_;
}
v_reusejp_152_:
{
return v___x_153_;
}
}
}
v___jp_156_:
{
lean_object* v___x_158_; lean_object* v___x_159_; 
v___x_158_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_158_, 0, v___y_157_);
lean_ctor_set(v___x_158_, 1, v_snd_143_);
v___x_159_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_159_, 0, v___x_158_);
return v___x_159_;
}
}
}
}
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_initCoherent(lean_object* v_op_179_, lean_object* v_a_180_){
_start:
{
lean_object* v___y_182_; lean_object* v_initCoherent_185_; 
v_initCoherent_185_ = lean_ctor_get(v_a_180_, 8);
if (lean_obj_tag(v_initCoherent_185_) == 0)
{
lean_object* v___x_186_; 
v___x_186_ = lean_box(0);
v___y_182_ = v___x_186_;
goto v___jp_181_;
}
else
{
lean_object* v_val_187_; 
v_val_187_ = lean_ctor_get(v_initCoherent_185_, 0);
v___y_182_ = v_val_187_;
goto v___jp_181_;
}
v___jp_181_:
{
lean_object* v_outputName_183_; uint8_t v___x_184_; 
v_outputName_183_ = lean_ctor_get(v_op_179_, 27);
v___x_184_ = lp_TensorEngine_List_elem___at___00TensorEngine_Rules_opDepthCoherencePolicy_spec__0(v_outputName_183_, v___y_182_);
return v___x_184_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_initCoherent___boxed(lean_object* v_op_188_, lean_object* v_a_189_){
_start:
{
uint8_t v_res_190_; lean_object* v_r_191_; 
v_res_190_ = lp_TensorEngine_TensorEngine_Rules_initCoherent(v_op_188_, v_a_189_);
lean_dec_ref(v_a_189_);
lean_dec_ref(v_op_188_);
v_r_191_ = lean_box(v_res_190_);
return v_r_191_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_shareOf_spec__0(lean_object* v_op_192_, lean_object* v_x_193_){
_start:
{
if (lean_obj_tag(v_x_193_) == 0)
{
lean_object* v___x_194_; 
v___x_194_ = lean_box(0);
return v___x_194_;
}
else
{
lean_object* v_head_195_; lean_object* v_tail_196_; lean_object* v_fst_197_; lean_object* v_outputName_198_; uint8_t v___x_199_; 
v_head_195_ = lean_ctor_get(v_x_193_, 0);
v_tail_196_ = lean_ctor_get(v_x_193_, 1);
v_fst_197_ = lean_ctor_get(v_head_195_, 0);
v_outputName_198_ = lean_ctor_get(v_op_192_, 27);
v___x_199_ = lean_string_dec_eq(v_fst_197_, v_outputName_198_);
if (v___x_199_ == 0)
{
v_x_193_ = v_tail_196_;
goto _start;
}
else
{
lean_object* v___x_201_; 
lean_inc(v_head_195_);
v___x_201_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_201_, 0, v_head_195_);
return v___x_201_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_shareOf_spec__0___boxed(lean_object* v_op_202_, lean_object* v_x_203_){
_start:
{
lean_object* v_res_204_; 
v_res_204_ = lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_shareOf_spec__0(v_op_202_, v_x_203_);
lean_dec(v_x_203_);
lean_dec_ref(v_op_202_);
return v_res_204_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_shareOf(lean_object* v_op_205_, lean_object* v_a_206_){
_start:
{
lean_object* v_propagation_207_; lean_object* v_shares_208_; lean_object* v_default_209_; lean_object* v___x_210_; 
v_propagation_207_ = lean_ctor_get(v_a_206_, 2);
v_shares_208_ = lean_ctor_get(v_propagation_207_, 0);
v_default_209_ = lean_ctor_get(v_propagation_207_, 1);
v___x_210_ = lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_shareOf_spec__0(v_op_205_, v_shares_208_);
if (lean_obj_tag(v___x_210_) == 0)
{
lean_inc(v_default_209_);
return v_default_209_;
}
else
{
lean_object* v_val_211_; lean_object* v_snd_212_; 
v_val_211_ = lean_ctor_get(v___x_210_, 0);
lean_inc(v_val_211_);
lean_dec_ref_known(v___x_210_, 1);
v_snd_212_ = lean_ctor_get(v_val_211_, 1);
lean_inc(v_snd_212_);
lean_dec(v_val_211_);
return v_snd_212_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_shareOf___boxed(lean_object* v_op_213_, lean_object* v_a_214_){
_start:
{
lean_object* v_res_215_; 
v_res_215_ = lp_TensorEngine_TensorEngine_Rules_shareOf(v_op_213_, v_a_214_);
lean_dec_ref(v_a_214_);
lean_dec_ref(v_op_213_);
return v_res_215_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_any___at___00TensorEngine_Rules_depthReadLogitChanges_spec__0(lean_object* v_x_216_){
_start:
{
if (lean_obj_tag(v_x_216_) == 0)
{
uint8_t v___x_217_; 
v___x_217_ = 0;
return v___x_217_;
}
else
{
lean_object* v_head_218_; 
v_head_218_ = lean_ctor_get(v_x_216_, 0);
if (lean_obj_tag(v_head_218_) == 0)
{
lean_object* v_tail_219_; 
v_tail_219_ = lean_ctor_get(v_x_216_, 1);
v_x_216_ = v_tail_219_;
goto _start;
}
else
{
uint8_t v___x_221_; 
v___x_221_ = 1;
return v___x_221_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_any___at___00TensorEngine_Rules_depthReadLogitChanges_spec__0___boxed(lean_object* v_x_222_){
_start:
{
uint8_t v_res_223_; lean_object* v_r_224_; 
v_res_223_ = lp_TensorEngine_List_any___at___00TensorEngine_Rules_depthReadLogitChanges_spec__0(v_x_222_);
lean_dec(v_x_222_);
v_r_224_ = lean_box(v_res_223_);
return v_r_224_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_depthReadLogitChanges_spec__1(lean_object* v_val_225_, lean_object* v_a_226_, lean_object* v_a_227_){
_start:
{
if (lean_obj_tag(v_a_226_) == 0)
{
lean_object* v___x_228_; 
lean_dec(v_val_225_);
v___x_228_ = l_List_reverse___redArg(v_a_227_);
return v___x_228_;
}
else
{
lean_object* v_head_229_; lean_object* v_tail_230_; lean_object* v___x_232_; uint8_t v_isShared_233_; uint8_t v_isSharedCheck_239_; 
v_head_229_ = lean_ctor_get(v_a_226_, 0);
v_tail_230_ = lean_ctor_get(v_a_226_, 1);
v_isSharedCheck_239_ = !lean_is_exclusive(v_a_226_);
if (v_isSharedCheck_239_ == 0)
{
v___x_232_ = v_a_226_;
v_isShared_233_ = v_isSharedCheck_239_;
goto v_resetjp_231_;
}
else
{
lean_inc(v_tail_230_);
lean_inc(v_head_229_);
lean_dec(v_a_226_);
v___x_232_ = lean_box(0);
v_isShared_233_ = v_isSharedCheck_239_;
goto v_resetjp_231_;
}
v_resetjp_231_:
{
lean_object* v___x_234_; lean_object* v___x_236_; 
lean_inc(v_val_225_);
v___x_234_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_val_225_, v_head_229_);
if (v_isShared_233_ == 0)
{
lean_ctor_set(v___x_232_, 1, v_a_227_);
lean_ctor_set(v___x_232_, 0, v___x_234_);
v___x_236_ = v___x_232_;
goto v_reusejp_235_;
}
else
{
lean_object* v_reuseFailAlloc_238_; 
v_reuseFailAlloc_238_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_238_, 0, v___x_234_);
lean_ctor_set(v_reuseFailAlloc_238_, 1, v_a_227_);
v___x_236_ = v_reuseFailAlloc_238_;
goto v_reusejp_235_;
}
v_reusejp_235_:
{
v_a_226_ = v_tail_230_;
v_a_227_ = v___x_236_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_depthReadLogitChanges(lean_object* v_op_240_, lean_object* v_dxs_241_, lean_object* v_p_242_, lean_object* v_a_243_, lean_object* v_a_244_){
_start:
{
lean_object* v___x_245_; 
lean_inc_ref(v_a_243_);
lean_inc_ref(v_op_240_);
v___x_245_ = lp_TensorEngine_TensorEngine_Rules_structureOf(v_op_240_, v_a_243_, v_a_244_);
if (lean_obj_tag(v___x_245_) == 0)
{
lean_object* v_a_246_; lean_object* v___x_248_; uint8_t v_isShared_249_; uint8_t v_isSharedCheck_253_; 
lean_dec_ref(v_a_243_);
lean_dec(v_p_242_);
lean_dec_ref(v_op_240_);
v_a_246_ = lean_ctor_get(v___x_245_, 0);
v_isSharedCheck_253_ = !lean_is_exclusive(v___x_245_);
if (v_isSharedCheck_253_ == 0)
{
v___x_248_ = v___x_245_;
v_isShared_249_ = v_isSharedCheck_253_;
goto v_resetjp_247_;
}
else
{
lean_inc(v_a_246_);
lean_dec(v___x_245_);
v___x_248_ = lean_box(0);
v_isShared_249_ = v_isSharedCheck_253_;
goto v_resetjp_247_;
}
v_resetjp_247_:
{
lean_object* v___x_251_; 
if (v_isShared_249_ == 0)
{
v___x_251_ = v___x_248_;
goto v_reusejp_250_;
}
else
{
lean_object* v_reuseFailAlloc_252_; 
v_reuseFailAlloc_252_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_252_, 0, v_a_246_);
v___x_251_ = v_reuseFailAlloc_252_;
goto v_reusejp_250_;
}
v_reusejp_250_:
{
return v___x_251_;
}
}
}
else
{
lean_object* v_a_254_; lean_object* v_fst_255_; lean_object* v_snd_256_; lean_object* v_outputSize_257_; lean_object* v___x_258_; lean_object* v___x_259_; lean_object* v___x_260_; lean_object* v___x_261_; 
v_a_254_ = lean_ctor_get(v___x_245_, 0);
lean_inc(v_a_254_);
lean_dec_ref_known(v___x_245_, 1);
v_fst_255_ = lean_ctor_get(v_a_254_, 0);
lean_inc(v_fst_255_);
v_snd_256_ = lean_ctor_get(v_a_254_, 1);
lean_inc(v_snd_256_);
lean_dec(v_a_254_);
v_outputSize_257_ = lean_ctor_get(v_op_240_, 26);
lean_inc_n(v_outputSize_257_, 2);
v___x_258_ = lean_box(0);
lean_inc_ref(v_op_240_);
v___x_259_ = lp_TensorEngine_TensorEngine_Rules_positionsOf(v_op_240_);
v___x_260_ = lean_box(0);
v___x_261_ = lp_TensorEngine_TensorEngine_Rules_updateGains(v_outputSize_257_, v___x_258_, v_fst_255_, v___x_259_, v___x_260_, v_snd_256_);
if (lean_obj_tag(v___x_261_) == 0)
{
lean_dec(v_outputSize_257_);
lean_dec_ref(v_a_243_);
lean_dec(v_p_242_);
lean_dec_ref(v_op_240_);
return v___x_261_;
}
else
{
lean_object* v_a_262_; lean_object* v_fst_263_; lean_object* v_snd_264_; lean_object* v___x_266_; uint8_t v_isShared_267_; uint8_t v_isSharedCheck_328_; 
v_a_262_ = lean_ctor_get(v___x_261_, 0);
lean_inc(v_a_262_);
lean_dec_ref_known(v___x_261_, 1);
v_fst_263_ = lean_ctor_get(v_a_262_, 0);
v_snd_264_ = lean_ctor_get(v_a_262_, 1);
v_isSharedCheck_328_ = !lean_is_exclusive(v_a_262_);
if (v_isSharedCheck_328_ == 0)
{
v___x_266_ = v_a_262_;
v_isShared_267_ = v_isSharedCheck_328_;
goto v_resetjp_265_;
}
else
{
lean_inc(v_snd_264_);
lean_inc(v_fst_263_);
lean_dec(v_a_262_);
v___x_266_ = lean_box(0);
v_isShared_267_ = v_isSharedCheck_328_;
goto v_resetjp_265_;
}
v_resetjp_265_:
{
lean_object* v___x_268_; lean_object* v___x_269_; 
v___x_268_ = lp_TensorEngine_TensorEngine_Rules_shareOf(v_op_240_, v_a_243_);
lean_dec_ref(v_a_243_);
lean_dec_ref(v_op_240_);
v___x_269_ = lp_TensorEngine_TensorEngine_Rules_propagationGain(v_outputSize_257_, v___x_258_, v___x_268_, v_snd_264_);
lean_dec(v___x_268_);
if (lean_obj_tag(v___x_269_) == 0)
{
lean_object* v_a_270_; lean_object* v___x_272_; uint8_t v_isShared_273_; uint8_t v_isSharedCheck_277_; 
lean_del_object(v___x_266_);
lean_dec(v_fst_263_);
lean_dec(v_p_242_);
v_a_270_ = lean_ctor_get(v___x_269_, 0);
v_isSharedCheck_277_ = !lean_is_exclusive(v___x_269_);
if (v_isSharedCheck_277_ == 0)
{
v___x_272_ = v___x_269_;
v_isShared_273_ = v_isSharedCheck_277_;
goto v_resetjp_271_;
}
else
{
lean_inc(v_a_270_);
lean_dec(v___x_269_);
v___x_272_ = lean_box(0);
v_isShared_273_ = v_isSharedCheck_277_;
goto v_resetjp_271_;
}
v_resetjp_271_:
{
lean_object* v___x_275_; 
if (v_isShared_273_ == 0)
{
v___x_275_ = v___x_272_;
goto v_reusejp_274_;
}
else
{
lean_object* v_reuseFailAlloc_276_; 
v_reuseFailAlloc_276_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_276_, 0, v_a_270_);
v___x_275_ = v_reuseFailAlloc_276_;
goto v_reusejp_274_;
}
v_reusejp_274_:
{
return v___x_275_;
}
}
}
else
{
lean_object* v_a_278_; lean_object* v___x_280_; uint8_t v_isShared_281_; uint8_t v_isSharedCheck_327_; 
v_a_278_ = lean_ctor_get(v___x_269_, 0);
v_isSharedCheck_327_ = !lean_is_exclusive(v___x_269_);
if (v_isSharedCheck_327_ == 0)
{
v___x_280_ = v___x_269_;
v_isShared_281_ = v_isSharedCheck_327_;
goto v_resetjp_279_;
}
else
{
lean_inc(v_a_278_);
lean_dec(v___x_269_);
v___x_280_ = lean_box(0);
v_isShared_281_ = v_isSharedCheck_327_;
goto v_resetjp_279_;
}
v_resetjp_279_:
{
lean_object* v_fst_282_; lean_object* v_snd_283_; lean_object* v___x_285_; uint8_t v_isShared_286_; uint8_t v_isSharedCheck_326_; 
v_fst_282_ = lean_ctor_get(v_a_278_, 0);
v_snd_283_ = lean_ctor_get(v_a_278_, 1);
v_isSharedCheck_326_ = !lean_is_exclusive(v_a_278_);
if (v_isSharedCheck_326_ == 0)
{
v___x_285_ = v_a_278_;
v_isShared_286_ = v_isSharedCheck_326_;
goto v_resetjp_284_;
}
else
{
lean_inc(v_snd_283_);
lean_inc(v_fst_282_);
lean_dec(v_a_278_);
v___x_285_ = lean_box(0);
v_isShared_286_ = v_isSharedCheck_326_;
goto v_resetjp_284_;
}
v_resetjp_284_:
{
lean_object* v___y_288_; lean_object* v___y_289_; lean_object* v___y_290_; lean_object* v___y_300_; lean_object* v___y_301_; uint8_t v___x_302_; lean_object* v___y_304_; lean_object* v___y_305_; lean_object* v___y_311_; lean_object* v___y_313_; 
v___x_302_ = lp_TensorEngine_List_any___at___00TensorEngine_Rules_depthReadLogitChanges_spec__0(v_dxs_241_);
if (lean_obj_tag(v_p_242_) == 0)
{
goto v___jp_321_;
}
else
{
lean_object* v_val_322_; lean_object* v_mu_323_; 
v_val_322_ = lean_ctor_get(v_p_242_, 0);
v_mu_323_ = lean_ctor_get(v_val_322_, 1);
if (lean_obj_tag(v_mu_323_) == 0)
{
goto v___jp_321_;
}
else
{
lean_object* v_val_324_; lean_object* v___x_325_; 
v_val_324_ = lean_ctor_get(v_mu_323_, 0);
lean_inc(v_fst_263_);
lean_inc(v_val_324_);
v___x_325_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_depthReadLogitChanges_spec__1(v_val_324_, v_fst_263_, v___x_258_);
v___y_313_ = v___x_325_;
goto v___jp_312_;
}
}
v___jp_287_:
{
lean_object* v___x_291_; lean_object* v___x_292_; lean_object* v___x_294_; 
v___x_291_ = l_List_appendTR___redArg(v___y_289_, v___y_288_);
v___x_292_ = l_List_appendTR___redArg(v___x_291_, v___y_290_);
if (v_isShared_286_ == 0)
{
lean_ctor_set(v___x_285_, 0, v___x_292_);
v___x_294_ = v___x_285_;
goto v_reusejp_293_;
}
else
{
lean_object* v_reuseFailAlloc_298_; 
v_reuseFailAlloc_298_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_298_, 0, v___x_292_);
lean_ctor_set(v_reuseFailAlloc_298_, 1, v_snd_283_);
v___x_294_ = v_reuseFailAlloc_298_;
goto v_reusejp_293_;
}
v_reusejp_293_:
{
lean_object* v___x_296_; 
if (v_isShared_281_ == 0)
{
lean_ctor_set(v___x_280_, 0, v___x_294_);
v___x_296_ = v___x_280_;
goto v_reusejp_295_;
}
else
{
lean_object* v_reuseFailAlloc_297_; 
v_reuseFailAlloc_297_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_297_, 0, v___x_294_);
v___x_296_ = v_reuseFailAlloc_297_;
goto v_reusejp_295_;
}
v_reusejp_295_:
{
return v___x_296_;
}
}
}
v___jp_299_:
{
v___y_288_ = v___y_300_;
v___y_289_ = v___y_301_;
v___y_290_ = v___x_258_;
goto v___jp_287_;
}
v___jp_303_:
{
if (lean_obj_tag(v_p_242_) == 0)
{
lean_dec(v_fst_263_);
v___y_300_ = v___y_305_;
v___y_301_ = v___y_304_;
goto v___jp_299_;
}
else
{
lean_object* v_val_306_; lean_object* v_grown_307_; 
v_val_306_ = lean_ctor_get(v_p_242_, 0);
lean_inc(v_val_306_);
lean_dec_ref_known(v_p_242_, 1);
v_grown_307_ = lean_ctor_get(v_val_306_, 2);
lean_inc(v_grown_307_);
lean_dec(v_val_306_);
if (lean_obj_tag(v_grown_307_) == 0)
{
lean_dec(v_fst_263_);
v___y_300_ = v___y_305_;
v___y_301_ = v___y_304_;
goto v___jp_299_;
}
else
{
if (v___x_302_ == 0)
{
lean_dec_ref_known(v_grown_307_, 1);
lean_dec(v_fst_263_);
v___y_288_ = v___y_305_;
v___y_289_ = v___y_304_;
v___y_290_ = v___x_258_;
goto v___jp_287_;
}
else
{
lean_object* v_val_308_; lean_object* v___x_309_; 
v_val_308_ = lean_ctor_get(v_grown_307_, 0);
lean_inc(v_val_308_);
lean_dec_ref_known(v_grown_307_, 1);
v___x_309_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_depthReadLogitChanges_spec__1(v_val_308_, v_fst_263_, v___x_258_);
v___y_288_ = v___y_305_;
v___y_289_ = v___y_304_;
v___y_290_ = v___x_309_;
goto v___jp_287_;
}
}
}
}
v___jp_310_:
{
v___y_304_ = v___y_311_;
v___y_305_ = v___x_258_;
goto v___jp_303_;
}
v___jp_312_:
{
if (lean_obj_tag(v_p_242_) == 0)
{
lean_dec(v_fst_282_);
lean_del_object(v___x_266_);
v___y_311_ = v___y_313_;
goto v___jp_310_;
}
else
{
lean_object* v_val_314_; lean_object* v_sigma_315_; 
v_val_314_ = lean_ctor_get(v_p_242_, 0);
v_sigma_315_ = lean_ctor_get(v_val_314_, 0);
if (lean_obj_tag(v_sigma_315_) == 0)
{
lean_dec(v_fst_282_);
lean_del_object(v___x_266_);
v___y_311_ = v___y_313_;
goto v___jp_310_;
}
else
{
if (v___x_302_ == 0)
{
lean_dec(v_fst_282_);
lean_del_object(v___x_266_);
v___y_304_ = v___y_313_;
v___y_305_ = v___x_258_;
goto v___jp_303_;
}
else
{
lean_object* v_val_316_; lean_object* v___x_317_; lean_object* v___x_319_; 
v_val_316_ = lean_ctor_get(v_sigma_315_, 0);
lean_inc(v_val_316_);
v___x_317_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_val_316_, v_fst_282_);
if (v_isShared_267_ == 0)
{
lean_ctor_set_tag(v___x_266_, 1);
lean_ctor_set(v___x_266_, 1, v___x_258_);
lean_ctor_set(v___x_266_, 0, v___x_317_);
v___x_319_ = v___x_266_;
goto v_reusejp_318_;
}
else
{
lean_object* v_reuseFailAlloc_320_; 
v_reuseFailAlloc_320_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_320_, 0, v___x_317_);
lean_ctor_set(v_reuseFailAlloc_320_, 1, v___x_258_);
v___x_319_ = v_reuseFailAlloc_320_;
goto v_reusejp_318_;
}
v_reusejp_318_:
{
v___y_304_ = v___y_313_;
v___y_305_ = v___x_319_;
goto v___jp_303_;
}
}
}
}
}
v___jp_321_:
{
v___y_313_ = v___x_258_;
goto v___jp_312_;
}
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_depthReadLogitChanges___boxed(lean_object* v_op_329_, lean_object* v_dxs_330_, lean_object* v_p_331_, lean_object* v_a_332_, lean_object* v_a_333_){
_start:
{
lean_object* v_res_334_; 
v_res_334_ = lp_TensorEngine_TensorEngine_Rules_depthReadLogitChanges(v_op_329_, v_dxs_330_, v_p_331_, v_a_332_, v_a_333_);
lean_dec(v_dxs_330_);
return v_res_334_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_broadcastMeanOf_spec__0(lean_object* v_op_335_, lean_object* v_x_336_){
_start:
{
if (lean_obj_tag(v_x_336_) == 0)
{
lean_object* v___x_337_; 
v___x_337_ = lean_box(0);
return v___x_337_;
}
else
{
lean_object* v_head_338_; lean_object* v_tail_339_; lean_object* v_fst_340_; lean_object* v_outputName_341_; uint8_t v___x_342_; 
v_head_338_ = lean_ctor_get(v_x_336_, 0);
v_tail_339_ = lean_ctor_get(v_x_336_, 1);
v_fst_340_ = lean_ctor_get(v_head_338_, 0);
v_outputName_341_ = lean_ctor_get(v_op_335_, 27);
v___x_342_ = lean_string_dec_eq(v_fst_340_, v_outputName_341_);
if (v___x_342_ == 0)
{
v_x_336_ = v_tail_339_;
goto _start;
}
else
{
lean_object* v___x_344_; 
lean_inc(v_head_338_);
v___x_344_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_344_, 0, v_head_338_);
return v___x_344_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_broadcastMeanOf_spec__0___boxed(lean_object* v_op_345_, lean_object* v_x_346_){
_start:
{
lean_object* v_res_347_; 
v_res_347_ = lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_broadcastMeanOf_spec__0(v_op_345_, v_x_346_);
lean_dec(v_x_346_);
lean_dec_ref(v_op_345_);
return v_res_347_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_broadcastMeanOf(lean_object* v_op_351_, lean_object* v_a_352_, lean_object* v_a_353_){
_start:
{
lean_object* v___y_355_; lean_object* v_gradientScale_358_; lean_object* v_broadcastMeans_359_; lean_object* v___x_360_; 
v_gradientScale_358_ = lean_ctor_get(v_a_352_, 4);
v_broadcastMeans_359_ = lean_ctor_get(v_a_352_, 11);
v___x_360_ = lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_broadcastMeanOf_spec__0(v_op_351_, v_broadcastMeans_359_);
if (lean_obj_tag(v___x_360_) == 0)
{
lean_object* v_outputName_361_; lean_object* v___x_362_; lean_object* v___x_363_; lean_object* v___x_364_; lean_object* v___x_365_; lean_object* v___x_366_; 
lean_dec_ref(v_a_353_);
v_outputName_361_ = lean_ctor_get(v_op_351_, 27);
v___x_362_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_broadcastMeanOf___closed__0));
v___x_363_ = lean_string_append(v___x_362_, v_outputName_361_);
v___x_364_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_broadcastMeanOf___closed__1));
v___x_365_ = lean_string_append(v___x_363_, v___x_364_);
v___x_366_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_366_, 0, v___x_365_);
return v___x_366_;
}
else
{
lean_object* v_val_367_; lean_object* v_snd_368_; lean_object* v_snd_369_; uint8_t v___x_370_; 
v_val_367_ = lean_ctor_get(v___x_360_, 0);
lean_inc(v_val_367_);
lean_dec_ref_known(v___x_360_, 1);
v_snd_368_ = lean_ctor_get(v_val_367_, 1);
lean_inc(v_snd_368_);
lean_dec(v_val_367_);
v_snd_369_ = lean_ctor_get(v_snd_368_, 1);
v___x_370_ = lean_unbox(v_snd_369_);
if (v___x_370_ == 0)
{
lean_object* v_fst_371_; 
v_fst_371_ = lean_ctor_get(v_snd_368_, 0);
lean_inc(v_fst_371_);
lean_dec(v_snd_368_);
v___y_355_ = v_fst_371_;
goto v___jp_354_;
}
else
{
lean_object* v_fst_372_; lean_object* v___x_373_; uint8_t v___x_374_; 
v_fst_372_ = lean_ctor_get(v_snd_368_, 0);
lean_inc(v_fst_372_);
lean_dec(v_snd_368_);
v___x_373_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_broadcastMeanOf___closed__2));
v___x_374_ = lean_string_dec_eq(v_gradientScale_358_, v___x_373_);
if (v___x_374_ == 0)
{
v___y_355_ = v_fst_372_;
goto v___jp_354_;
}
else
{
lean_object* v___x_375_; 
lean_dec(v_fst_372_);
v___x_375_ = lean_box(0);
v___y_355_ = v___x_375_;
goto v___jp_354_;
}
}
}
v___jp_354_:
{
lean_object* v___x_356_; lean_object* v___x_357_; 
v___x_356_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_356_, 0, v___y_355_);
lean_ctor_set(v___x_356_, 1, v_a_353_);
v___x_357_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_357_, 0, v___x_356_);
return v___x_357_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_broadcastMeanOf___boxed(lean_object* v_op_376_, lean_object* v_a_377_, lean_object* v_a_378_){
_start:
{
lean_object* v_res_379_; 
v_res_379_ = lp_TensorEngine_TensorEngine_Rules_broadcastMeanOf(v_op_376_, v_a_377_, v_a_378_);
lean_dec_ref(v_a_377_);
lean_dec_ref(v_op_376_);
return v_res_379_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_beq___at___00List_elem___at___00TensorEngine_Rules_concatTotal_spec__0_spec__0(lean_object* v_x_380_, lean_object* v_x_381_){
_start:
{
if (lean_obj_tag(v_x_380_) == 0)
{
if (lean_obj_tag(v_x_381_) == 0)
{
uint8_t v___x_382_; 
v___x_382_ = 1;
return v___x_382_;
}
else
{
uint8_t v___x_383_; 
v___x_383_ = 0;
return v___x_383_;
}
}
else
{
if (lean_obj_tag(v_x_381_) == 0)
{
uint8_t v___x_384_; 
v___x_384_ = 0;
return v___x_384_;
}
else
{
lean_object* v_head_385_; lean_object* v_tail_386_; lean_object* v_head_387_; lean_object* v_tail_388_; uint8_t v___y_390_; lean_object* v_fst_392_; lean_object* v_snd_393_; lean_object* v_fst_394_; lean_object* v_snd_395_; uint8_t v___x_396_; 
v_head_385_ = lean_ctor_get(v_x_380_, 0);
v_tail_386_ = lean_ctor_get(v_x_380_, 1);
v_head_387_ = lean_ctor_get(v_x_381_, 0);
v_tail_388_ = lean_ctor_get(v_x_381_, 1);
v_fst_392_ = lean_ctor_get(v_head_385_, 0);
v_snd_393_ = lean_ctor_get(v_head_385_, 1);
v_fst_394_ = lean_ctor_get(v_head_387_, 0);
v_snd_395_ = lean_ctor_get(v_head_387_, 1);
v___x_396_ = lean_string_dec_eq(v_fst_392_, v_fst_394_);
if (v___x_396_ == 0)
{
v___y_390_ = v___x_396_;
goto v___jp_389_;
}
else
{
uint8_t v___x_397_; 
v___x_397_ = l_instDecidableEqRat_decEq(v_snd_393_, v_snd_395_);
v___y_390_ = v___x_397_;
goto v___jp_389_;
}
v___jp_389_:
{
if (v___y_390_ == 0)
{
return v___y_390_;
}
else
{
v_x_380_ = v_tail_386_;
v_x_381_ = v_tail_388_;
goto _start;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_beq___at___00List_elem___at___00TensorEngine_Rules_concatTotal_spec__0_spec__0___boxed(lean_object* v_x_398_, lean_object* v_x_399_){
_start:
{
uint8_t v_res_400_; lean_object* v_r_401_; 
v_res_400_ = lp_TensorEngine_List_beq___at___00List_elem___at___00TensorEngine_Rules_concatTotal_spec__0_spec__0(v_x_398_, v_x_399_);
lean_dec(v_x_399_);
lean_dec(v_x_398_);
v_r_401_ = lean_box(v_res_400_);
return v_r_401_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_elem___at___00TensorEngine_Rules_concatTotal_spec__0(lean_object* v_a_402_, lean_object* v_x_403_){
_start:
{
if (lean_obj_tag(v_x_403_) == 0)
{
uint8_t v___x_404_; 
v___x_404_ = 0;
return v___x_404_;
}
else
{
lean_object* v_head_405_; lean_object* v_tail_406_; uint8_t v___x_407_; 
v_head_405_ = lean_ctor_get(v_x_403_, 0);
v_tail_406_ = lean_ctor_get(v_x_403_, 1);
v___x_407_ = lp_TensorEngine_List_beq___at___00List_elem___at___00TensorEngine_Rules_concatTotal_spec__0_spec__0(v_a_402_, v_head_405_);
if (v___x_407_ == 0)
{
v_x_403_ = v_tail_406_;
goto _start;
}
else
{
return v___x_407_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_elem___at___00TensorEngine_Rules_concatTotal_spec__0___boxed(lean_object* v_a_409_, lean_object* v_x_410_){
_start:
{
uint8_t v_res_411_; lean_object* v_r_412_; 
v_res_411_ = lp_TensorEngine_List_elem___at___00TensorEngine_Rules_concatTotal_spec__0(v_a_409_, v_x_410_);
lean_dec(v_x_410_);
lean_dec(v_a_409_);
v_r_412_ = lean_box(v_res_411_);
return v_r_412_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_concatTotal(lean_object* v_op_416_, lean_object* v_a_417_){
_start:
{
lean_object* v_inputSizes_418_; lean_object* v___x_419_; 
v_inputSizes_418_ = lean_ctor_get(v_op_416_, 25);
lean_inc_n(v_inputSizes_418_, 2);
lean_dec_ref(v_op_416_);
v___x_419_ = lp_TensorEngine_TensorEngine_Rules_maxOf(v_inputSizes_418_, v_a_417_);
if (lean_obj_tag(v___x_419_) == 0)
{
lean_dec(v_inputSizes_418_);
return v___x_419_;
}
else
{
lean_object* v_a_420_; lean_object* v_fst_421_; uint8_t v___x_422_; 
v_a_420_ = lean_ctor_get(v___x_419_, 0);
lean_inc(v_a_420_);
v_fst_421_ = lean_ctor_get(v_a_420_, 0);
lean_inc(v_fst_421_);
lean_dec(v_a_420_);
v___x_422_ = lp_TensorEngine_List_elem___at___00TensorEngine_Rules_concatTotal_spec__0(v_fst_421_, v_inputSizes_418_);
lean_dec(v_inputSizes_418_);
lean_dec(v_fst_421_);
if (v___x_422_ == 0)
{
lean_object* v___x_423_; 
lean_dec_ref_known(v___x_419_, 1);
v___x_423_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_concatTotal___closed__1));
return v___x_423_;
}
else
{
return v___x_419_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_concat_spec__1(lean_object* v_fst_427_, lean_object* v_x_428_, lean_object* v_x_429_, lean_object* v___y_430_){
_start:
{
if (lean_obj_tag(v_x_428_) == 0)
{
lean_object* v___x_431_; lean_object* v___x_432_; lean_object* v___x_433_; 
lean_dec(v_fst_427_);
v___x_431_ = l_List_reverse___redArg(v_x_429_);
v___x_432_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_432_, 0, v___x_431_);
lean_ctor_set(v___x_432_, 1, v___y_430_);
v___x_433_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_433_, 0, v___x_432_);
return v___x_433_;
}
else
{
lean_object* v_head_434_; lean_object* v_tail_435_; lean_object* v___x_437_; uint8_t v_isShared_438_; uint8_t v_isSharedCheck_483_; 
v_head_434_ = lean_ctor_get(v_x_428_, 0);
v_tail_435_ = lean_ctor_get(v_x_428_, 1);
v_isSharedCheck_483_ = !lean_is_exclusive(v_x_428_);
if (v_isSharedCheck_483_ == 0)
{
v___x_437_ = v_x_428_;
v_isShared_438_ = v_isSharedCheck_483_;
goto v_resetjp_436_;
}
else
{
lean_inc(v_tail_435_);
lean_inc(v_head_434_);
lean_dec(v_x_428_);
v___x_437_ = lean_box(0);
v_isShared_438_ = v_isSharedCheck_483_;
goto v_resetjp_436_;
}
v_resetjp_436_:
{
lean_object* v_fst_439_; lean_object* v_snd_440_; lean_object* v___x_442_; uint8_t v_isShared_443_; uint8_t v_isSharedCheck_482_; 
v_fst_439_ = lean_ctor_get(v_head_434_, 0);
v_snd_440_ = lean_ctor_get(v_head_434_, 1);
v_isSharedCheck_482_ = !lean_is_exclusive(v_head_434_);
if (v_isSharedCheck_482_ == 0)
{
v___x_442_ = v_head_434_;
v_isShared_443_ = v_isSharedCheck_482_;
goto v_resetjp_441_;
}
else
{
lean_inc(v_snd_440_);
lean_inc(v_fst_439_);
lean_dec(v_head_434_);
v___x_442_ = lean_box(0);
v_isShared_443_ = v_isSharedCheck_482_;
goto v_resetjp_441_;
}
v_resetjp_441_:
{
lean_object* v___x_444_; lean_object* v___x_445_; lean_object* v___x_446_; lean_object* v___x_448_; 
v___x_444_ = lp_TensorEngine_TensorEngine_Rules_Claims_CONCAT__FORWARD;
v___x_445_ = ((lean_object*)(lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_concat_spec__1___closed__0));
v___x_446_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_446_, 0, v_fst_439_);
if (v_isShared_443_ == 0)
{
lean_ctor_set(v___x_442_, 1, v___x_446_);
lean_ctor_set(v___x_442_, 0, v___x_445_);
v___x_448_ = v___x_442_;
goto v_reusejp_447_;
}
else
{
lean_object* v_reuseFailAlloc_481_; 
v_reuseFailAlloc_481_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_481_, 0, v___x_445_);
lean_ctor_set(v_reuseFailAlloc_481_, 1, v___x_446_);
v___x_448_ = v_reuseFailAlloc_481_;
goto v_reusejp_447_;
}
v_reusejp_447_:
{
lean_object* v___x_449_; lean_object* v___x_450_; lean_object* v___x_451_; lean_object* v___x_452_; lean_object* v___x_453_; lean_object* v___x_454_; lean_object* v___x_455_; lean_object* v___x_457_; 
v___x_449_ = ((lean_object*)(lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_concat_spec__1___closed__1));
v___x_450_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_450_, 0, v_snd_440_);
v___x_451_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_451_, 0, v___x_449_);
lean_ctor_set(v___x_451_, 1, v___x_450_);
v___x_452_ = ((lean_object*)(lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_concat_spec__1___closed__2));
lean_inc(v_fst_427_);
v___x_453_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_453_, 0, v_fst_427_);
v___x_454_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_454_, 0, v___x_452_);
lean_ctor_set(v___x_454_, 1, v___x_453_);
v___x_455_ = lean_box(0);
if (v_isShared_438_ == 0)
{
lean_ctor_set(v___x_437_, 1, v___x_455_);
lean_ctor_set(v___x_437_, 0, v___x_454_);
v___x_457_ = v___x_437_;
goto v_reusejp_456_;
}
else
{
lean_object* v_reuseFailAlloc_480_; 
v_reuseFailAlloc_480_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_480_, 0, v___x_454_);
lean_ctor_set(v_reuseFailAlloc_480_, 1, v___x_455_);
v___x_457_ = v_reuseFailAlloc_480_;
goto v_reusejp_456_;
}
v_reusejp_456_:
{
lean_object* v___x_458_; lean_object* v___x_459_; lean_object* v___x_460_; 
v___x_458_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_458_, 0, v___x_451_);
lean_ctor_set(v___x_458_, 1, v___x_457_);
v___x_459_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_459_, 0, v___x_448_);
lean_ctor_set(v___x_459_, 1, v___x_458_);
v___x_460_ = lp_TensorEngine_TensorEngine_Rules_Claim_present(v___x_444_, v___x_459_, v___y_430_);
if (lean_obj_tag(v___x_460_) == 0)
{
lean_object* v_a_461_; lean_object* v___x_463_; uint8_t v_isShared_464_; uint8_t v_isSharedCheck_468_; 
lean_dec(v_tail_435_);
lean_dec(v_x_429_);
lean_dec(v_fst_427_);
v_a_461_ = lean_ctor_get(v___x_460_, 0);
v_isSharedCheck_468_ = !lean_is_exclusive(v___x_460_);
if (v_isSharedCheck_468_ == 0)
{
v___x_463_ = v___x_460_;
v_isShared_464_ = v_isSharedCheck_468_;
goto v_resetjp_462_;
}
else
{
lean_inc(v_a_461_);
lean_dec(v___x_460_);
v___x_463_ = lean_box(0);
v_isShared_464_ = v_isSharedCheck_468_;
goto v_resetjp_462_;
}
v_resetjp_462_:
{
lean_object* v___x_466_; 
if (v_isShared_464_ == 0)
{
v___x_466_ = v___x_463_;
goto v_reusejp_465_;
}
else
{
lean_object* v_reuseFailAlloc_467_; 
v_reuseFailAlloc_467_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_467_, 0, v_a_461_);
v___x_466_ = v_reuseFailAlloc_467_;
goto v_reusejp_465_;
}
v_reusejp_465_:
{
return v___x_466_;
}
}
}
else
{
lean_object* v_a_469_; lean_object* v_fst_470_; lean_object* v_snd_471_; lean_object* v___x_473_; uint8_t v_isShared_474_; uint8_t v_isSharedCheck_479_; 
v_a_469_ = lean_ctor_get(v___x_460_, 0);
lean_inc(v_a_469_);
lean_dec_ref_known(v___x_460_, 1);
v_fst_470_ = lean_ctor_get(v_a_469_, 0);
v_snd_471_ = lean_ctor_get(v_a_469_, 1);
v_isSharedCheck_479_ = !lean_is_exclusive(v_a_469_);
if (v_isSharedCheck_479_ == 0)
{
v___x_473_ = v_a_469_;
v_isShared_474_ = v_isSharedCheck_479_;
goto v_resetjp_472_;
}
else
{
lean_inc(v_snd_471_);
lean_inc(v_fst_470_);
lean_dec(v_a_469_);
v___x_473_ = lean_box(0);
v_isShared_474_ = v_isSharedCheck_479_;
goto v_resetjp_472_;
}
v_resetjp_472_:
{
lean_object* v___x_476_; 
if (v_isShared_474_ == 0)
{
lean_ctor_set_tag(v___x_473_, 1);
lean_ctor_set(v___x_473_, 1, v_x_429_);
v___x_476_ = v___x_473_;
goto v_reusejp_475_;
}
else
{
lean_object* v_reuseFailAlloc_478_; 
v_reuseFailAlloc_478_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_478_, 0, v_fst_470_);
lean_ctor_set(v_reuseFailAlloc_478_, 1, v_x_429_);
v___x_476_ = v_reuseFailAlloc_478_;
goto v_reusejp_475_;
}
v_reusejp_475_:
{
v_x_428_ = v_tail_435_;
v_x_429_ = v___x_476_;
v___y_430_ = v_snd_471_;
goto _start;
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
LEAN_EXPORT lean_object* lp_TensorEngine_List_filterMapTR_go___at___00TensorEngine_Rules_concat_spec__0(lean_object* v_a_484_, lean_object* v_a_485_){
_start:
{
if (lean_obj_tag(v_a_484_) == 0)
{
lean_object* v___x_486_; 
v___x_486_ = lean_array_to_list(v_a_485_);
return v___x_486_;
}
else
{
lean_object* v_head_487_; lean_object* v_fst_488_; 
v_head_487_ = lean_ctor_get(v_a_484_, 0);
lean_inc(v_head_487_);
v_fst_488_ = lean_ctor_get(v_head_487_, 0);
lean_inc(v_fst_488_);
if (lean_obj_tag(v_fst_488_) == 0)
{
lean_object* v_tail_489_; 
lean_dec(v_head_487_);
v_tail_489_ = lean_ctor_get(v_a_484_, 1);
lean_inc(v_tail_489_);
lean_dec_ref_known(v_a_484_, 2);
v_a_484_ = v_tail_489_;
goto _start;
}
else
{
lean_object* v_tail_491_; lean_object* v_snd_492_; lean_object* v___x_494_; uint8_t v_isShared_495_; uint8_t v_isSharedCheck_502_; 
v_tail_491_ = lean_ctor_get(v_a_484_, 1);
lean_inc(v_tail_491_);
lean_dec_ref_known(v_a_484_, 2);
v_snd_492_ = lean_ctor_get(v_head_487_, 1);
v_isSharedCheck_502_ = !lean_is_exclusive(v_head_487_);
if (v_isSharedCheck_502_ == 0)
{
lean_object* v_unused_503_; 
v_unused_503_ = lean_ctor_get(v_head_487_, 0);
lean_dec(v_unused_503_);
v___x_494_ = v_head_487_;
v_isShared_495_ = v_isSharedCheck_502_;
goto v_resetjp_493_;
}
else
{
lean_inc(v_snd_492_);
lean_dec(v_head_487_);
v___x_494_ = lean_box(0);
v_isShared_495_ = v_isSharedCheck_502_;
goto v_resetjp_493_;
}
v_resetjp_493_:
{
lean_object* v_val_496_; lean_object* v___x_498_; 
v_val_496_ = lean_ctor_get(v_fst_488_, 0);
lean_inc(v_val_496_);
lean_dec_ref_known(v_fst_488_, 1);
if (v_isShared_495_ == 0)
{
lean_ctor_set(v___x_494_, 0, v_val_496_);
v___x_498_ = v___x_494_;
goto v_reusejp_497_;
}
else
{
lean_object* v_reuseFailAlloc_501_; 
v_reuseFailAlloc_501_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_501_, 0, v_val_496_);
lean_ctor_set(v_reuseFailAlloc_501_, 1, v_snd_492_);
v___x_498_ = v_reuseFailAlloc_501_;
goto v_reusejp_497_;
}
v_reusejp_497_:
{
lean_object* v___x_499_; 
v___x_499_ = lean_array_push(v_a_485_, v___x_498_);
v_a_484_ = v_tail_491_;
v_a_485_ = v___x_499_;
goto _start;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Rules_concat_spec__2(lean_object* v_a_504_, lean_object* v_a_505_){
_start:
{
if (lean_obj_tag(v_a_504_) == 0)
{
lean_object* v___x_506_; 
v___x_506_ = lean_array_to_list(v_a_505_);
return v___x_506_;
}
else
{
lean_object* v_head_507_; lean_object* v_tail_508_; lean_object* v___x_509_; 
v_head_507_ = lean_ctor_get(v_a_504_, 0);
lean_inc(v_head_507_);
v_tail_508_ = lean_ctor_get(v_a_504_, 1);
lean_inc(v_tail_508_);
lean_dec_ref_known(v_a_504_, 2);
v___x_509_ = l_List_foldl___at___00Array_appendList_spec__0___redArg(v_a_505_, v_head_507_);
v_a_504_ = v_tail_508_;
v_a_505_ = v___x_509_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_concat(lean_object* v_op_513_, lean_object* v_parts_514_, lean_object* v_a_515_){
_start:
{
lean_object* v_inputSizes_516_; lean_object* v___x_517_; lean_object* v___x_518_; lean_object* v_present_519_; uint8_t v___x_520_; 
v_inputSizes_516_ = lean_ctor_get(v_op_513_, 25);
lean_inc(v_inputSizes_516_);
v___x_517_ = l_List_zipWith___at___00List_zip_spec__0___redArg(v_parts_514_, v_inputSizes_516_);
v___x_518_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_concat___closed__0));
v_present_519_ = lp_TensorEngine_List_filterMapTR_go___at___00TensorEngine_Rules_concat_spec__0(v___x_517_, v___x_518_);
v___x_520_ = l_List_isEmpty___redArg(v_present_519_);
if (v___x_520_ == 0)
{
lean_object* v___x_521_; 
v___x_521_ = lp_TensorEngine_TensorEngine_Rules_concatTotal(v_op_513_, v_a_515_);
if (lean_obj_tag(v___x_521_) == 0)
{
lean_object* v_a_522_; lean_object* v___x_524_; uint8_t v_isShared_525_; uint8_t v_isSharedCheck_529_; 
lean_dec(v_present_519_);
v_a_522_ = lean_ctor_get(v___x_521_, 0);
v_isSharedCheck_529_ = !lean_is_exclusive(v___x_521_);
if (v_isSharedCheck_529_ == 0)
{
v___x_524_ = v___x_521_;
v_isShared_525_ = v_isSharedCheck_529_;
goto v_resetjp_523_;
}
else
{
lean_inc(v_a_522_);
lean_dec(v___x_521_);
v___x_524_ = lean_box(0);
v_isShared_525_ = v_isSharedCheck_529_;
goto v_resetjp_523_;
}
v_resetjp_523_:
{
lean_object* v___x_527_; 
if (v_isShared_525_ == 0)
{
v___x_527_ = v___x_524_;
goto v_reusejp_526_;
}
else
{
lean_object* v_reuseFailAlloc_528_; 
v_reuseFailAlloc_528_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_528_, 0, v_a_522_);
v___x_527_ = v_reuseFailAlloc_528_;
goto v_reusejp_526_;
}
v_reusejp_526_:
{
return v___x_527_;
}
}
}
else
{
lean_object* v_a_530_; lean_object* v_fst_531_; lean_object* v_snd_532_; lean_object* v___x_533_; lean_object* v___x_534_; 
v_a_530_ = lean_ctor_get(v___x_521_, 0);
lean_inc(v_a_530_);
lean_dec_ref_known(v___x_521_, 1);
v_fst_531_ = lean_ctor_get(v_a_530_, 0);
lean_inc(v_fst_531_);
v_snd_532_ = lean_ctor_get(v_a_530_, 1);
lean_inc(v_snd_532_);
lean_dec(v_a_530_);
v___x_533_ = lean_box(0);
v___x_534_ = lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_concat_spec__1(v_fst_531_, v_present_519_, v___x_533_, v_snd_532_);
if (lean_obj_tag(v___x_534_) == 0)
{
lean_object* v_a_535_; lean_object* v___x_537_; uint8_t v_isShared_538_; uint8_t v_isSharedCheck_542_; 
v_a_535_ = lean_ctor_get(v___x_534_, 0);
v_isSharedCheck_542_ = !lean_is_exclusive(v___x_534_);
if (v_isSharedCheck_542_ == 0)
{
v___x_537_ = v___x_534_;
v_isShared_538_ = v_isSharedCheck_542_;
goto v_resetjp_536_;
}
else
{
lean_inc(v_a_535_);
lean_dec(v___x_534_);
v___x_537_ = lean_box(0);
v_isShared_538_ = v_isSharedCheck_542_;
goto v_resetjp_536_;
}
v_resetjp_536_:
{
lean_object* v___x_540_; 
if (v_isShared_538_ == 0)
{
v___x_540_ = v___x_537_;
goto v_reusejp_539_;
}
else
{
lean_object* v_reuseFailAlloc_541_; 
v_reuseFailAlloc_541_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_541_, 0, v_a_535_);
v___x_540_ = v_reuseFailAlloc_541_;
goto v_reusejp_539_;
}
v_reusejp_539_:
{
return v___x_540_;
}
}
}
else
{
lean_object* v_a_543_; lean_object* v___x_545_; uint8_t v_isShared_546_; uint8_t v_isSharedCheck_560_; 
v_a_543_ = lean_ctor_get(v___x_534_, 0);
v_isSharedCheck_560_ = !lean_is_exclusive(v___x_534_);
if (v_isSharedCheck_560_ == 0)
{
v___x_545_ = v___x_534_;
v_isShared_546_ = v_isSharedCheck_560_;
goto v_resetjp_544_;
}
else
{
lean_inc(v_a_543_);
lean_dec(v___x_534_);
v___x_545_ = lean_box(0);
v_isShared_546_ = v_isSharedCheck_560_;
goto v_resetjp_544_;
}
v_resetjp_544_:
{
lean_object* v_fst_547_; lean_object* v_snd_548_; lean_object* v___x_550_; uint8_t v_isShared_551_; uint8_t v_isSharedCheck_559_; 
v_fst_547_ = lean_ctor_get(v_a_543_, 0);
v_snd_548_ = lean_ctor_get(v_a_543_, 1);
v_isSharedCheck_559_ = !lean_is_exclusive(v_a_543_);
if (v_isSharedCheck_559_ == 0)
{
v___x_550_ = v_a_543_;
v_isShared_551_ = v_isSharedCheck_559_;
goto v_resetjp_549_;
}
else
{
lean_inc(v_snd_548_);
lean_inc(v_fst_547_);
lean_dec(v_a_543_);
v___x_550_ = lean_box(0);
v_isShared_551_ = v_isSharedCheck_559_;
goto v_resetjp_549_;
}
v_resetjp_549_:
{
lean_object* v___x_552_; lean_object* v___x_554_; 
v___x_552_ = lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Rules_concat_spec__2(v_fst_547_, v___x_518_);
if (v_isShared_551_ == 0)
{
lean_ctor_set(v___x_550_, 0, v___x_552_);
v___x_554_ = v___x_550_;
goto v_reusejp_553_;
}
else
{
lean_object* v_reuseFailAlloc_558_; 
v_reuseFailAlloc_558_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_558_, 0, v___x_552_);
lean_ctor_set(v_reuseFailAlloc_558_, 1, v_snd_548_);
v___x_554_ = v_reuseFailAlloc_558_;
goto v_reusejp_553_;
}
v_reusejp_553_:
{
lean_object* v___x_556_; 
if (v_isShared_546_ == 0)
{
lean_ctor_set(v___x_545_, 0, v___x_554_);
v___x_556_ = v___x_545_;
goto v_reusejp_555_;
}
else
{
lean_object* v_reuseFailAlloc_557_; 
v_reuseFailAlloc_557_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_557_, 0, v___x_554_);
v___x_556_ = v_reuseFailAlloc_557_;
goto v_reusejp_555_;
}
v_reusejp_555_:
{
return v___x_556_;
}
}
}
}
}
}
}
else
{
lean_object* v___x_561_; lean_object* v___x_562_; lean_object* v___x_563_; 
lean_dec(v_present_519_);
lean_dec_ref(v_op_513_);
v___x_561_ = lean_box(0);
v___x_562_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_562_, 0, v___x_561_);
lean_ctor_set(v___x_562_, 1, v_a_515_);
v___x_563_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_563_, 0, v___x_562_);
return v___x_563_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_foldl___at___00TensorEngine_Rules_sumOpt_spec__0(lean_object* v_x_564_, lean_object* v_x_565_){
_start:
{
if (lean_obj_tag(v_x_565_) == 0)
{
return v_x_564_;
}
else
{
if (lean_obj_tag(v_x_564_) == 1)
{
lean_object* v_head_566_; 
v_head_566_ = lean_ctor_get(v_x_565_, 0);
lean_inc(v_head_566_);
if (lean_obj_tag(v_head_566_) == 1)
{
lean_object* v_tail_567_; lean_object* v_val_568_; lean_object* v_val_569_; lean_object* v___x_571_; uint8_t v_isShared_572_; uint8_t v_isSharedCheck_578_; 
v_tail_567_ = lean_ctor_get(v_x_565_, 1);
lean_inc(v_tail_567_);
lean_dec_ref_known(v_x_565_, 2);
v_val_568_ = lean_ctor_get(v_x_564_, 0);
lean_inc(v_val_568_);
lean_dec_ref_known(v_x_564_, 1);
v_val_569_ = lean_ctor_get(v_head_566_, 0);
v_isSharedCheck_578_ = !lean_is_exclusive(v_head_566_);
if (v_isSharedCheck_578_ == 0)
{
v___x_571_ = v_head_566_;
v_isShared_572_ = v_isSharedCheck_578_;
goto v_resetjp_570_;
}
else
{
lean_inc(v_val_569_);
lean_dec(v_head_566_);
v___x_571_ = lean_box(0);
v_isShared_572_ = v_isSharedCheck_578_;
goto v_resetjp_570_;
}
v_resetjp_570_:
{
lean_object* v___x_573_; lean_object* v___x_575_; 
v___x_573_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_val_568_, v_val_569_);
if (v_isShared_572_ == 0)
{
lean_ctor_set(v___x_571_, 0, v___x_573_);
v___x_575_ = v___x_571_;
goto v_reusejp_574_;
}
else
{
lean_object* v_reuseFailAlloc_577_; 
v_reuseFailAlloc_577_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_577_, 0, v___x_573_);
v___x_575_ = v_reuseFailAlloc_577_;
goto v_reusejp_574_;
}
v_reusejp_574_:
{
v_x_564_ = v___x_575_;
v_x_565_ = v_tail_567_;
goto _start;
}
}
}
else
{
lean_object* v_tail_579_; lean_object* v___x_580_; 
lean_dec(v_head_566_);
lean_dec_ref_known(v_x_564_, 1);
v_tail_579_ = lean_ctor_get(v_x_565_, 1);
lean_inc(v_tail_579_);
lean_dec_ref_known(v_x_565_, 2);
v___x_580_ = lean_box(0);
v_x_564_ = v___x_580_;
v_x_565_ = v_tail_579_;
goto _start;
}
}
else
{
lean_object* v_tail_582_; lean_object* v___x_583_; 
lean_dec(v_x_564_);
v_tail_582_ = lean_ctor_get(v_x_565_, 1);
lean_inc(v_tail_582_);
lean_dec_ref_known(v_x_565_, 2);
v___x_583_ = lean_box(0);
v_x_564_ = v___x_583_;
v_x_565_ = v_tail_582_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_sumOpt(lean_object* v_parts_585_){
_start:
{
if (lean_obj_tag(v_parts_585_) == 0)
{
lean_object* v___x_586_; 
v___x_586_ = lean_box(0);
return v___x_586_;
}
else
{
lean_object* v_head_587_; lean_object* v_tail_588_; lean_object* v___x_589_; 
v_head_587_ = lean_ctor_get(v_parts_585_, 0);
lean_inc(v_head_587_);
v_tail_588_ = lean_ctor_get(v_parts_585_, 1);
lean_inc(v_tail_588_);
lean_dec_ref_known(v_parts_585_, 2);
v___x_589_ = lp_TensorEngine_List_foldl___at___00TensorEngine_Rules_sumOpt_spec__0(v_head_587_, v_tail_588_);
return v___x_589_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_filterMapTR_go___at___00TensorEngine_Rules_keep_spec__0(lean_object* v_a_590_, lean_object* v_a_591_){
_start:
{
if (lean_obj_tag(v_a_590_) == 0)
{
lean_object* v___x_592_; 
v___x_592_ = lean_array_to_list(v_a_591_);
return v___x_592_;
}
else
{
lean_object* v_head_593_; 
v_head_593_ = lean_ctor_get(v_a_590_, 0);
if (lean_obj_tag(v_head_593_) == 0)
{
lean_object* v_tail_594_; 
v_tail_594_ = lean_ctor_get(v_a_590_, 1);
lean_inc(v_tail_594_);
lean_dec_ref_known(v_a_590_, 2);
v_a_590_ = v_tail_594_;
goto _start;
}
else
{
lean_object* v_tail_596_; lean_object* v_val_597_; lean_object* v___x_598_; 
lean_inc_ref(v_head_593_);
v_tail_596_ = lean_ctor_get(v_a_590_, 1);
lean_inc(v_tail_596_);
lean_dec_ref_known(v_a_590_, 2);
v_val_597_ = lean_ctor_get(v_head_593_, 0);
lean_inc(v_val_597_);
lean_dec_ref_known(v_head_593_, 1);
v___x_598_ = lean_array_push(v_a_591_, v_val_597_);
v_a_590_ = v_tail_596_;
v_a_591_ = v___x_598_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_keep(lean_object* v_terms_602_){
_start:
{
lean_object* v___x_603_; lean_object* v___x_604_; 
v___x_603_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_keep___closed__0));
v___x_604_ = lp_TensorEngine_List_filterMapTR_go___at___00TensorEngine_Rules_keep_spec__0(v_terms_602_, v___x_603_);
return v___x_604_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_pick(lean_object* v_terms_607_, lean_object* v_a_608_, lean_object* v_a_609_){
_start:
{
lean_object* v___y_611_; lean_object* v_gradientScale_614_; lean_object* v___x_615_; uint8_t v___x_616_; 
v_gradientScale_614_ = lean_ctor_get(v_a_608_, 4);
v___x_615_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_pick___closed__1));
v___x_616_ = lean_string_dec_eq(v_gradientScale_614_, v___x_615_);
if (v___x_616_ == 0)
{
lean_object* v___x_617_; lean_object* v___x_618_; 
v___x_617_ = lean_unsigned_to_nat(1u);
v___x_618_ = l_List_get_x3fInternal___redArg(v_terms_607_, v___x_617_);
v___y_611_ = v___x_618_;
goto v___jp_610_;
}
else
{
lean_object* v___x_619_; lean_object* v___x_620_; 
v___x_619_ = lean_unsigned_to_nat(0u);
v___x_620_ = l_List_get_x3fInternal___redArg(v_terms_607_, v___x_619_);
v___y_611_ = v___x_620_;
goto v___jp_610_;
}
v___jp_610_:
{
lean_object* v___x_612_; lean_object* v___x_613_; 
v___x_612_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_pick___closed__0));
v___x_613_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v___y_611_, v___x_612_, v_a_609_);
return v___x_613_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_pick___boxed(lean_object* v_terms_621_, lean_object* v_a_622_, lean_object* v_a_623_){
_start:
{
lean_object* v_res_624_; 
v_res_624_ = lp_TensorEngine_TensorEngine_Rules_pick(v_terms_621_, v_a_622_, v_a_623_);
lean_dec_ref(v_a_622_);
lean_dec(v_terms_621_);
return v_res_624_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_copyCommonAt(lean_object* v_a_625_, lean_object* v_name_626_){
_start:
{
lean_object* v_copyCommon_627_; 
v_copyCommon_627_ = lean_ctor_get(v_a_625_, 10);
if (lean_obj_tag(v_copyCommon_627_) == 0)
{
uint8_t v___x_628_; 
v___x_628_ = 1;
return v___x_628_;
}
else
{
lean_object* v_val_629_; uint8_t v___x_630_; 
v_val_629_ = lean_ctor_get(v_copyCommon_627_, 0);
v___x_630_ = lp_TensorEngine_List_elem___at___00TensorEngine_Rules_opDepthCoherencePolicy_spec__0(v_name_626_, v_val_629_);
return v___x_630_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_copyCommonAt___boxed(lean_object* v_a_631_, lean_object* v_name_632_){
_start:
{
uint8_t v_res_633_; lean_object* v_r_634_; 
v_res_633_ = lp_TensorEngine_TensorEngine_Rules_copyCommonAt(v_a_631_, v_name_632_);
lean_dec_ref(v_name_632_);
lean_dec_ref(v_a_631_);
v_r_634_ = lean_box(v_res_633_);
return v_r_634_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_productDelta_spec__0(lean_object* v_gain_635_, lean_object* v_a_636_, lean_object* v_a_637_){
_start:
{
if (lean_obj_tag(v_a_636_) == 0)
{
lean_object* v___x_638_; 
lean_dec(v_gain_635_);
v___x_638_ = l_List_reverse___redArg(v_a_637_);
return v___x_638_;
}
else
{
lean_object* v_head_639_; lean_object* v_tail_640_; lean_object* v___x_642_; uint8_t v_isShared_643_; uint8_t v_isSharedCheck_649_; 
v_head_639_ = lean_ctor_get(v_a_636_, 0);
v_tail_640_ = lean_ctor_get(v_a_636_, 1);
v_isSharedCheck_649_ = !lean_is_exclusive(v_a_636_);
if (v_isSharedCheck_649_ == 0)
{
v___x_642_ = v_a_636_;
v_isShared_643_ = v_isSharedCheck_649_;
goto v_resetjp_641_;
}
else
{
lean_inc(v_tail_640_);
lean_inc(v_head_639_);
lean_dec(v_a_636_);
v___x_642_ = lean_box(0);
v_isShared_643_ = v_isSharedCheck_649_;
goto v_resetjp_641_;
}
v_resetjp_641_:
{
lean_object* v___x_644_; lean_object* v___x_646_; 
lean_inc(v_gain_635_);
v___x_644_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_head_639_, v_gain_635_);
if (v_isShared_643_ == 0)
{
lean_ctor_set(v___x_642_, 1, v_a_637_);
lean_ctor_set(v___x_642_, 0, v___x_644_);
v___x_646_ = v___x_642_;
goto v_reusejp_645_;
}
else
{
lean_object* v_reuseFailAlloc_648_; 
v_reuseFailAlloc_648_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_648_, 0, v___x_644_);
lean_ctor_set(v_reuseFailAlloc_648_, 1, v_a_637_);
v___x_646_ = v_reuseFailAlloc_648_;
goto v_reusejp_645_;
}
v_reusejp_645_:
{
v_a_636_ = v_tail_640_;
v_a_637_ = v___x_646_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_productDelta(lean_object* v_a_653_, lean_object* v_da_654_, lean_object* v_b_655_, lean_object* v_db_656_, lean_object* v_gain_657_, lean_object* v_a_658_){
_start:
{
lean_object* v___x_659_; lean_object* v___x_660_; lean_object* v___x_661_; lean_object* v___x_662_; lean_object* v___x_663_; lean_object* v___x_664_; lean_object* v___x_665_; lean_object* v___x_666_; lean_object* v___x_667_; lean_object* v___x_668_; lean_object* v___x_669_; lean_object* v___x_670_; lean_object* v___x_671_; lean_object* v___x_672_; lean_object* v___x_673_; 
v___x_659_ = lp_TensorEngine_TensorEngine_Rules_Claims_MUL__DELTA;
v___x_660_ = ((lean_object*)(lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_concat_spec__1___closed__0));
v___x_661_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_661_, 0, v___x_660_);
lean_ctor_set(v___x_661_, 1, v_a_653_);
v___x_662_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_productDelta___closed__0));
v___x_663_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_663_, 0, v___x_662_);
lean_ctor_set(v___x_663_, 1, v_da_654_);
v___x_664_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_productDelta___closed__1));
v___x_665_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_665_, 0, v___x_664_);
lean_ctor_set(v___x_665_, 1, v_b_655_);
v___x_666_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_productDelta___closed__2));
v___x_667_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_667_, 0, v___x_666_);
lean_ctor_set(v___x_667_, 1, v_db_656_);
v___x_668_ = lean_box(0);
v___x_669_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_669_, 0, v___x_667_);
lean_ctor_set(v___x_669_, 1, v___x_668_);
v___x_670_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_670_, 0, v___x_665_);
lean_ctor_set(v___x_670_, 1, v___x_669_);
v___x_671_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_671_, 0, v___x_663_);
lean_ctor_set(v___x_671_, 1, v___x_670_);
v___x_672_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_672_, 0, v___x_661_);
lean_ctor_set(v___x_672_, 1, v___x_671_);
v___x_673_ = lp_TensorEngine_TensorEngine_Rules_Claim_present(v___x_659_, v___x_672_, v_a_658_);
if (lean_obj_tag(v___x_673_) == 0)
{
lean_dec(v_gain_657_);
return v___x_673_;
}
else
{
lean_object* v_a_674_; lean_object* v___x_676_; uint8_t v_isShared_677_; uint8_t v_isSharedCheck_691_; 
v_a_674_ = lean_ctor_get(v___x_673_, 0);
v_isSharedCheck_691_ = !lean_is_exclusive(v___x_673_);
if (v_isSharedCheck_691_ == 0)
{
v___x_676_ = v___x_673_;
v_isShared_677_ = v_isSharedCheck_691_;
goto v_resetjp_675_;
}
else
{
lean_inc(v_a_674_);
lean_dec(v___x_673_);
v___x_676_ = lean_box(0);
v_isShared_677_ = v_isSharedCheck_691_;
goto v_resetjp_675_;
}
v_resetjp_675_:
{
lean_object* v_fst_678_; lean_object* v_snd_679_; lean_object* v___x_681_; uint8_t v_isShared_682_; uint8_t v_isSharedCheck_690_; 
v_fst_678_ = lean_ctor_get(v_a_674_, 0);
v_snd_679_ = lean_ctor_get(v_a_674_, 1);
v_isSharedCheck_690_ = !lean_is_exclusive(v_a_674_);
if (v_isSharedCheck_690_ == 0)
{
v___x_681_ = v_a_674_;
v_isShared_682_ = v_isSharedCheck_690_;
goto v_resetjp_680_;
}
else
{
lean_inc(v_snd_679_);
lean_inc(v_fst_678_);
lean_dec(v_a_674_);
v___x_681_ = lean_box(0);
v_isShared_682_ = v_isSharedCheck_690_;
goto v_resetjp_680_;
}
v_resetjp_680_:
{
lean_object* v___x_683_; lean_object* v___x_685_; 
v___x_683_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_productDelta_spec__0(v_gain_657_, v_fst_678_, v___x_668_);
if (v_isShared_682_ == 0)
{
lean_ctor_set(v___x_681_, 0, v___x_683_);
v___x_685_ = v___x_681_;
goto v_reusejp_684_;
}
else
{
lean_object* v_reuseFailAlloc_689_; 
v_reuseFailAlloc_689_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_689_, 0, v___x_683_);
lean_ctor_set(v_reuseFailAlloc_689_, 1, v_snd_679_);
v___x_685_ = v_reuseFailAlloc_689_;
goto v_reusejp_684_;
}
v_reusejp_684_:
{
lean_object* v___x_687_; 
if (v_isShared_677_ == 0)
{
lean_ctor_set(v___x_676_, 0, v___x_685_);
v___x_687_ = v___x_676_;
goto v_reusejp_686_;
}
else
{
lean_object* v_reuseFailAlloc_688_; 
v_reuseFailAlloc_688_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_688_, 0, v___x_685_);
v___x_687_ = v_reuseFailAlloc_688_;
goto v_reusejp_686_;
}
v_reusejp_686_:
{
return v___x_687_;
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_valueChangeGains(lean_object* v_size_692_, lean_object* v_a_693_, lean_object* v_a_694_){
_start:
{
lean_object* v_activationAlignment_695_; lean_object* v_valueIndependence_696_; lean_object* v___x_697_; lean_object* v___x_698_; 
v_activationAlignment_695_ = lean_ctor_get(v_a_693_, 3);
lean_inc_ref(v_activationAlignment_695_);
v_valueIndependence_696_ = lean_ctor_get(v_a_693_, 5);
lean_inc_ref(v_valueIndependence_696_);
lean_dec_ref(v_a_693_);
v___x_697_ = lean_box(0);
lean_inc(v_size_692_);
v___x_698_ = lp_TensorEngine_TensorEngine_Rules_sumGains(v_size_692_, v_activationAlignment_695_, v___x_697_, v_a_694_);
if (lean_obj_tag(v___x_698_) == 0)
{
lean_dec_ref(v_valueIndependence_696_);
lean_dec(v_size_692_);
return v___x_698_;
}
else
{
lean_object* v_a_699_; lean_object* v_fst_700_; lean_object* v_snd_701_; lean_object* v___x_702_; 
v_a_699_ = lean_ctor_get(v___x_698_, 0);
lean_inc(v_a_699_);
lean_dec_ref_known(v___x_698_, 1);
v_fst_700_ = lean_ctor_get(v_a_699_, 0);
lean_inc(v_fst_700_);
v_snd_701_ = lean_ctor_get(v_a_699_, 1);
lean_inc(v_snd_701_);
lean_dec(v_a_699_);
v___x_702_ = lp_TensorEngine_TensorEngine_Rules_sumGains(v_size_692_, v_valueIndependence_696_, v___x_697_, v_snd_701_);
if (lean_obj_tag(v___x_702_) == 0)
{
lean_dec(v_fst_700_);
return v___x_702_;
}
else
{
lean_object* v_a_703_; lean_object* v___x_705_; uint8_t v_isShared_706_; uint8_t v_isSharedCheck_721_; 
v_a_703_ = lean_ctor_get(v___x_702_, 0);
v_isSharedCheck_721_ = !lean_is_exclusive(v___x_702_);
if (v_isSharedCheck_721_ == 0)
{
v___x_705_ = v___x_702_;
v_isShared_706_ = v_isSharedCheck_721_;
goto v_resetjp_704_;
}
else
{
lean_inc(v_a_703_);
lean_dec(v___x_702_);
v___x_705_ = lean_box(0);
v_isShared_706_ = v_isSharedCheck_721_;
goto v_resetjp_704_;
}
v_resetjp_704_:
{
lean_object* v_fst_707_; lean_object* v_snd_708_; lean_object* v___x_710_; uint8_t v_isShared_711_; uint8_t v_isSharedCheck_720_; 
v_fst_707_ = lean_ctor_get(v_a_703_, 0);
v_snd_708_ = lean_ctor_get(v_a_703_, 1);
v_isSharedCheck_720_ = !lean_is_exclusive(v_a_703_);
if (v_isSharedCheck_720_ == 0)
{
v___x_710_ = v_a_703_;
v_isShared_711_ = v_isSharedCheck_720_;
goto v_resetjp_709_;
}
else
{
lean_inc(v_snd_708_);
lean_inc(v_fst_707_);
lean_dec(v_a_703_);
v___x_710_ = lean_box(0);
v_isShared_711_ = v_isSharedCheck_720_;
goto v_resetjp_709_;
}
v_resetjp_709_:
{
lean_object* v___x_712_; lean_object* v___x_713_; lean_object* v___x_715_; 
v___x_712_ = l_List_appendTR___redArg(v_fst_700_, v_fst_707_);
v___x_713_ = lp_TensorEngine_TensorEngine_Rules_prune(v___x_712_);
if (v_isShared_711_ == 0)
{
lean_ctor_set(v___x_710_, 0, v___x_713_);
v___x_715_ = v___x_710_;
goto v_reusejp_714_;
}
else
{
lean_object* v_reuseFailAlloc_719_; 
v_reuseFailAlloc_719_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_719_, 0, v___x_713_);
lean_ctor_set(v_reuseFailAlloc_719_, 1, v_snd_708_);
v___x_715_ = v_reuseFailAlloc_719_;
goto v_reusejp_714_;
}
v_reusejp_714_:
{
lean_object* v___x_717_; 
if (v_isShared_706_ == 0)
{
lean_ctor_set(v___x_705_, 0, v___x_715_);
v___x_717_ = v___x_705_;
goto v_reusejp_716_;
}
else
{
lean_object* v_reuseFailAlloc_718_; 
v_reuseFailAlloc_718_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_718_, 0, v___x_715_);
v___x_717_ = v_reuseFailAlloc_718_;
goto v_reusejp_716_;
}
v_reusejp_716_:
{
return v___x_717_;
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_averagedProductDelta_spec__1(lean_object* v_dv_722_, lean_object* v_fst_723_, lean_object* v_x_724_, lean_object* v_x_725_, lean_object* v___y_726_){
_start:
{
if (lean_obj_tag(v_x_724_) == 0)
{
lean_object* v___x_727_; lean_object* v___x_728_; lean_object* v___x_729_; 
lean_dec(v_fst_723_);
lean_dec(v_dv_722_);
v___x_727_ = l_List_reverse___redArg(v_x_725_);
v___x_728_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_728_, 0, v___x_727_);
lean_ctor_set(v___x_728_, 1, v___y_726_);
v___x_729_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_729_, 0, v___x_728_);
return v___x_729_;
}
else
{
lean_object* v_head_730_; lean_object* v_tail_731_; lean_object* v___x_733_; uint8_t v_isShared_734_; uint8_t v_isSharedCheck_752_; 
v_head_730_ = lean_ctor_get(v_x_724_, 0);
v_tail_731_ = lean_ctor_get(v_x_724_, 1);
v_isSharedCheck_752_ = !lean_is_exclusive(v_x_724_);
if (v_isSharedCheck_752_ == 0)
{
v___x_733_ = v_x_724_;
v_isShared_734_ = v_isSharedCheck_752_;
goto v_resetjp_732_;
}
else
{
lean_inc(v_tail_731_);
lean_inc(v_head_730_);
lean_dec(v_x_724_);
v___x_733_ = lean_box(0);
v_isShared_734_ = v_isSharedCheck_752_;
goto v_resetjp_732_;
}
v_resetjp_732_:
{
lean_object* v___x_735_; lean_object* v___x_736_; 
v___x_735_ = lean_box(0);
lean_inc(v_fst_723_);
lean_inc(v_dv_722_);
v___x_736_ = lp_TensorEngine_TensorEngine_Rules_productDelta(v___x_735_, v_head_730_, v___x_735_, v_dv_722_, v_fst_723_, v___y_726_);
if (lean_obj_tag(v___x_736_) == 0)
{
lean_object* v_a_737_; lean_object* v___x_739_; uint8_t v_isShared_740_; uint8_t v_isSharedCheck_744_; 
lean_del_object(v___x_733_);
lean_dec(v_tail_731_);
lean_dec(v_x_725_);
lean_dec(v_fst_723_);
lean_dec(v_dv_722_);
v_a_737_ = lean_ctor_get(v___x_736_, 0);
v_isSharedCheck_744_ = !lean_is_exclusive(v___x_736_);
if (v_isSharedCheck_744_ == 0)
{
v___x_739_ = v___x_736_;
v_isShared_740_ = v_isSharedCheck_744_;
goto v_resetjp_738_;
}
else
{
lean_inc(v_a_737_);
lean_dec(v___x_736_);
v___x_739_ = lean_box(0);
v_isShared_740_ = v_isSharedCheck_744_;
goto v_resetjp_738_;
}
v_resetjp_738_:
{
lean_object* v___x_742_; 
if (v_isShared_740_ == 0)
{
v___x_742_ = v___x_739_;
goto v_reusejp_741_;
}
else
{
lean_object* v_reuseFailAlloc_743_; 
v_reuseFailAlloc_743_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_743_, 0, v_a_737_);
v___x_742_ = v_reuseFailAlloc_743_;
goto v_reusejp_741_;
}
v_reusejp_741_:
{
return v___x_742_;
}
}
}
else
{
lean_object* v_a_745_; lean_object* v_fst_746_; lean_object* v_snd_747_; lean_object* v___x_749_; 
v_a_745_ = lean_ctor_get(v___x_736_, 0);
lean_inc(v_a_745_);
lean_dec_ref_known(v___x_736_, 1);
v_fst_746_ = lean_ctor_get(v_a_745_, 0);
lean_inc(v_fst_746_);
v_snd_747_ = lean_ctor_get(v_a_745_, 1);
lean_inc(v_snd_747_);
lean_dec(v_a_745_);
if (v_isShared_734_ == 0)
{
lean_ctor_set(v___x_733_, 1, v_x_725_);
lean_ctor_set(v___x_733_, 0, v_fst_746_);
v___x_749_ = v___x_733_;
goto v_reusejp_748_;
}
else
{
lean_object* v_reuseFailAlloc_751_; 
v_reuseFailAlloc_751_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_751_, 0, v_fst_746_);
lean_ctor_set(v_reuseFailAlloc_751_, 1, v_x_725_);
v___x_749_ = v_reuseFailAlloc_751_;
goto v_reusejp_748_;
}
v_reusejp_748_:
{
v_x_724_ = v_tail_731_;
v_x_725_ = v___x_749_;
v___y_726_ = v_snd_747_;
goto _start;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Rules_averagedProductDelta_spec__2(lean_object* v_fst_753_, lean_object* v_a_754_, lean_object* v_a_755_){
_start:
{
if (lean_obj_tag(v_a_754_) == 0)
{
lean_object* v___x_756_; 
lean_dec(v_fst_753_);
v___x_756_ = lean_array_to_list(v_a_755_);
return v___x_756_;
}
else
{
lean_object* v_head_757_; lean_object* v_tail_758_; lean_object* v___x_759_; lean_object* v___x_760_; lean_object* v___x_761_; 
v_head_757_ = lean_ctor_get(v_a_754_, 0);
lean_inc(v_head_757_);
v_tail_758_ = lean_ctor_get(v_a_754_, 1);
lean_inc(v_tail_758_);
lean_dec_ref_known(v_a_754_, 2);
v___x_759_ = lean_box(0);
lean_inc(v_fst_753_);
v___x_760_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_productDelta_spec__0(v_head_757_, v_fst_753_, v___x_759_);
v___x_761_ = l_List_foldl___at___00Array_appendList_spec__0___redArg(v_a_755_, v___x_760_);
v_a_754_ = v_tail_758_;
v_a_755_ = v___x_761_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_averagedProductDelta_spec__0(lean_object* v_v_763_, lean_object* v_fst_764_, lean_object* v_x_765_, lean_object* v_x_766_, lean_object* v___y_767_){
_start:
{
if (lean_obj_tag(v_x_765_) == 0)
{
lean_object* v___x_768_; lean_object* v___x_769_; lean_object* v___x_770_; 
lean_dec(v_fst_764_);
lean_dec(v_v_763_);
v___x_768_ = l_List_reverse___redArg(v_x_766_);
v___x_769_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_769_, 0, v___x_768_);
lean_ctor_set(v___x_769_, 1, v___y_767_);
v___x_770_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_770_, 0, v___x_769_);
return v___x_770_;
}
else
{
lean_object* v_head_771_; lean_object* v_tail_772_; lean_object* v___x_774_; uint8_t v_isShared_775_; uint8_t v_isSharedCheck_794_; 
v_head_771_ = lean_ctor_get(v_x_765_, 0);
v_tail_772_ = lean_ctor_get(v_x_765_, 1);
v_isSharedCheck_794_ = !lean_is_exclusive(v_x_765_);
if (v_isSharedCheck_794_ == 0)
{
v___x_774_ = v_x_765_;
v_isShared_775_ = v_isSharedCheck_794_;
goto v_resetjp_773_;
}
else
{
lean_inc(v_tail_772_);
lean_inc(v_head_771_);
lean_dec(v_x_765_);
v___x_774_ = lean_box(0);
v_isShared_775_ = v_isSharedCheck_794_;
goto v_resetjp_773_;
}
v_resetjp_773_:
{
lean_object* v___x_776_; lean_object* v___x_777_; lean_object* v___x_778_; 
v___x_776_ = lean_box(0);
lean_inc(v_v_763_);
v___x_777_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_777_, 0, v_v_763_);
lean_inc(v_fst_764_);
v___x_778_ = lp_TensorEngine_TensorEngine_Rules_productDelta(v___x_776_, v_head_771_, v___x_777_, v___x_776_, v_fst_764_, v___y_767_);
if (lean_obj_tag(v___x_778_) == 0)
{
lean_object* v_a_779_; lean_object* v___x_781_; uint8_t v_isShared_782_; uint8_t v_isSharedCheck_786_; 
lean_del_object(v___x_774_);
lean_dec(v_tail_772_);
lean_dec(v_x_766_);
lean_dec(v_fst_764_);
lean_dec(v_v_763_);
v_a_779_ = lean_ctor_get(v___x_778_, 0);
v_isSharedCheck_786_ = !lean_is_exclusive(v___x_778_);
if (v_isSharedCheck_786_ == 0)
{
v___x_781_ = v___x_778_;
v_isShared_782_ = v_isSharedCheck_786_;
goto v_resetjp_780_;
}
else
{
lean_inc(v_a_779_);
lean_dec(v___x_778_);
v___x_781_ = lean_box(0);
v_isShared_782_ = v_isSharedCheck_786_;
goto v_resetjp_780_;
}
v_resetjp_780_:
{
lean_object* v___x_784_; 
if (v_isShared_782_ == 0)
{
v___x_784_ = v___x_781_;
goto v_reusejp_783_;
}
else
{
lean_object* v_reuseFailAlloc_785_; 
v_reuseFailAlloc_785_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_785_, 0, v_a_779_);
v___x_784_ = v_reuseFailAlloc_785_;
goto v_reusejp_783_;
}
v_reusejp_783_:
{
return v___x_784_;
}
}
}
else
{
lean_object* v_a_787_; lean_object* v_fst_788_; lean_object* v_snd_789_; lean_object* v___x_791_; 
v_a_787_ = lean_ctor_get(v___x_778_, 0);
lean_inc(v_a_787_);
lean_dec_ref_known(v___x_778_, 1);
v_fst_788_ = lean_ctor_get(v_a_787_, 0);
lean_inc(v_fst_788_);
v_snd_789_ = lean_ctor_get(v_a_787_, 1);
lean_inc(v_snd_789_);
lean_dec(v_a_787_);
if (v_isShared_775_ == 0)
{
lean_ctor_set(v___x_774_, 1, v_x_766_);
lean_ctor_set(v___x_774_, 0, v_fst_788_);
v___x_791_ = v___x_774_;
goto v_reusejp_790_;
}
else
{
lean_object* v_reuseFailAlloc_793_; 
v_reuseFailAlloc_793_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_793_, 0, v_fst_788_);
lean_ctor_set(v_reuseFailAlloc_793_, 1, v_x_766_);
v___x_791_ = v_reuseFailAlloc_793_;
goto v_reusejp_790_;
}
v_reusejp_790_:
{
v_x_765_ = v_tail_772_;
v_x_766_ = v___x_791_;
v___y_767_ = v_snd_789_;
goto _start;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_averagedProductDelta(lean_object* v_w_798_, lean_object* v_dws_799_, lean_object* v_v_800_, lean_object* v_dv_801_, lean_object* v_size_802_, lean_object* v_a_803_, lean_object* v_a_804_){
_start:
{
lean_object* v_activationAlignment_805_; lean_object* v___x_806_; 
v_activationAlignment_805_ = lean_ctor_get(v_a_803_, 3);
lean_inc_ref(v_activationAlignment_805_);
lean_inc(v_size_802_);
v___x_806_ = lp_TensorEngine_TensorEngine_Rules_alignedGain(v_size_802_, v_activationAlignment_805_, v_a_804_);
if (lean_obj_tag(v___x_806_) == 0)
{
lean_object* v_a_807_; lean_object* v___x_809_; uint8_t v_isShared_810_; uint8_t v_isSharedCheck_814_; 
lean_dec_ref(v_a_803_);
lean_dec(v_size_802_);
lean_dec(v_dv_801_);
lean_dec(v_v_800_);
lean_dec(v_dws_799_);
lean_dec(v_w_798_);
v_a_807_ = lean_ctor_get(v___x_806_, 0);
v_isSharedCheck_814_ = !lean_is_exclusive(v___x_806_);
if (v_isSharedCheck_814_ == 0)
{
v___x_809_ = v___x_806_;
v_isShared_810_ = v_isSharedCheck_814_;
goto v_resetjp_808_;
}
else
{
lean_inc(v_a_807_);
lean_dec(v___x_806_);
v___x_809_ = lean_box(0);
v_isShared_810_ = v_isSharedCheck_814_;
goto v_resetjp_808_;
}
v_resetjp_808_:
{
lean_object* v___x_812_; 
if (v_isShared_810_ == 0)
{
v___x_812_ = v___x_809_;
goto v_reusejp_811_;
}
else
{
lean_object* v_reuseFailAlloc_813_; 
v_reuseFailAlloc_813_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_813_, 0, v_a_807_);
v___x_812_ = v_reuseFailAlloc_813_;
goto v_reusejp_811_;
}
v_reusejp_811_:
{
return v___x_812_;
}
}
}
else
{
lean_object* v_a_815_; lean_object* v_fst_816_; lean_object* v_snd_817_; lean_object* v___x_819_; uint8_t v_isShared_820_; uint8_t v_isSharedCheck_908_; 
v_a_815_ = lean_ctor_get(v___x_806_, 0);
lean_inc(v_a_815_);
lean_dec_ref_known(v___x_806_, 1);
v_fst_816_ = lean_ctor_get(v_a_815_, 0);
v_snd_817_ = lean_ctor_get(v_a_815_, 1);
v_isSharedCheck_908_ = !lean_is_exclusive(v_a_815_);
if (v_isSharedCheck_908_ == 0)
{
v___x_819_ = v_a_815_;
v_isShared_820_ = v_isSharedCheck_908_;
goto v_resetjp_818_;
}
else
{
lean_inc(v_snd_817_);
lean_inc(v_fst_816_);
lean_dec(v_a_815_);
v___x_819_ = lean_box(0);
v_isShared_820_ = v_isSharedCheck_908_;
goto v_resetjp_818_;
}
v_resetjp_818_:
{
lean_object* v___x_821_; 
v___x_821_ = lp_TensorEngine_TensorEngine_Rules_valueChangeGains(v_size_802_, v_a_803_, v_snd_817_);
if (lean_obj_tag(v___x_821_) == 0)
{
lean_del_object(v___x_819_);
lean_dec(v_fst_816_);
lean_dec(v_dv_801_);
lean_dec(v_v_800_);
lean_dec(v_dws_799_);
lean_dec(v_w_798_);
return v___x_821_;
}
else
{
lean_object* v_a_822_; lean_object* v___x_824_; uint8_t v_isShared_825_; uint8_t v_isSharedCheck_907_; 
v_a_822_ = lean_ctor_get(v___x_821_, 0);
v_isSharedCheck_907_ = !lean_is_exclusive(v___x_821_);
if (v_isSharedCheck_907_ == 0)
{
v___x_824_ = v___x_821_;
v_isShared_825_ = v_isSharedCheck_907_;
goto v_resetjp_823_;
}
else
{
lean_inc(v_a_822_);
lean_dec(v___x_821_);
v___x_824_ = lean_box(0);
v_isShared_825_ = v_isSharedCheck_907_;
goto v_resetjp_823_;
}
v_resetjp_823_:
{
lean_object* v_fst_826_; lean_object* v_snd_827_; lean_object* v___x_829_; uint8_t v_isShared_830_; uint8_t v_isSharedCheck_906_; 
v_fst_826_ = lean_ctor_get(v_a_822_, 0);
v_snd_827_ = lean_ctor_get(v_a_822_, 1);
v_isSharedCheck_906_ = !lean_is_exclusive(v_a_822_);
if (v_isSharedCheck_906_ == 0)
{
v___x_829_ = v_a_822_;
v_isShared_830_ = v_isSharedCheck_906_;
goto v_resetjp_828_;
}
else
{
lean_inc(v_snd_827_);
lean_inc(v_fst_826_);
lean_dec(v_a_822_);
v___x_829_ = lean_box(0);
v_isShared_830_ = v_isSharedCheck_906_;
goto v_resetjp_828_;
}
v_resetjp_828_:
{
lean_object* v___x_831_; lean_object* v___x_832_; 
v___x_831_ = lean_box(0);
lean_inc(v_dws_799_);
lean_inc(v_fst_816_);
lean_inc(v_v_800_);
v___x_832_ = lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_averagedProductDelta_spec__0(v_v_800_, v_fst_816_, v_dws_799_, v___x_831_, v_snd_827_);
if (lean_obj_tag(v___x_832_) == 0)
{
lean_object* v_a_833_; lean_object* v___x_835_; uint8_t v_isShared_836_; uint8_t v_isSharedCheck_840_; 
lean_del_object(v___x_829_);
lean_dec(v_fst_826_);
lean_del_object(v___x_824_);
lean_del_object(v___x_819_);
lean_dec(v_fst_816_);
lean_dec(v_dv_801_);
lean_dec(v_v_800_);
lean_dec(v_dws_799_);
lean_dec(v_w_798_);
v_a_833_ = lean_ctor_get(v___x_832_, 0);
v_isSharedCheck_840_ = !lean_is_exclusive(v___x_832_);
if (v_isSharedCheck_840_ == 0)
{
v___x_835_ = v___x_832_;
v_isShared_836_ = v_isSharedCheck_840_;
goto v_resetjp_834_;
}
else
{
lean_inc(v_a_833_);
lean_dec(v___x_832_);
v___x_835_ = lean_box(0);
v_isShared_836_ = v_isSharedCheck_840_;
goto v_resetjp_834_;
}
v_resetjp_834_:
{
lean_object* v___x_838_; 
if (v_isShared_836_ == 0)
{
v___x_838_ = v___x_835_;
goto v_reusejp_837_;
}
else
{
lean_object* v_reuseFailAlloc_839_; 
v_reuseFailAlloc_839_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_839_, 0, v_a_833_);
v___x_838_ = v_reuseFailAlloc_839_;
goto v_reusejp_837_;
}
v_reusejp_837_:
{
return v___x_838_;
}
}
}
else
{
lean_object* v_a_841_; lean_object* v_fst_842_; lean_object* v_snd_843_; lean_object* v___x_845_; uint8_t v_isShared_846_; uint8_t v_isSharedCheck_905_; 
v_a_841_ = lean_ctor_get(v___x_832_, 0);
lean_inc(v_a_841_);
lean_dec_ref_known(v___x_832_, 1);
v_fst_842_ = lean_ctor_get(v_a_841_, 0);
v_snd_843_ = lean_ctor_get(v_a_841_, 1);
v_isSharedCheck_905_ = !lean_is_exclusive(v_a_841_);
if (v_isSharedCheck_905_ == 0)
{
v___x_845_ = v_a_841_;
v_isShared_846_ = v_isSharedCheck_905_;
goto v_resetjp_844_;
}
else
{
lean_inc(v_snd_843_);
lean_inc(v_fst_842_);
lean_dec(v_a_841_);
v___x_845_ = lean_box(0);
v_isShared_846_ = v_isSharedCheck_905_;
goto v_resetjp_844_;
}
v_resetjp_844_:
{
lean_object* v___x_847_; lean_object* v___x_848_; lean_object* v___x_850_; 
v___x_847_ = lp_TensorEngine_TensorEngine_Rules_Claims_MUL__DELTA;
v___x_848_ = ((lean_object*)(lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_concat_spec__1___closed__0));
if (v_isShared_825_ == 0)
{
lean_ctor_set(v___x_824_, 0, v_w_798_);
v___x_850_ = v___x_824_;
goto v_reusejp_849_;
}
else
{
lean_object* v_reuseFailAlloc_904_; 
v_reuseFailAlloc_904_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_904_, 0, v_w_798_);
v___x_850_ = v_reuseFailAlloc_904_;
goto v_reusejp_849_;
}
v_reusejp_849_:
{
lean_object* v___x_852_; 
if (v_isShared_846_ == 0)
{
lean_ctor_set(v___x_845_, 1, v___x_850_);
lean_ctor_set(v___x_845_, 0, v___x_848_);
v___x_852_ = v___x_845_;
goto v_reusejp_851_;
}
else
{
lean_object* v_reuseFailAlloc_903_; 
v_reuseFailAlloc_903_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_903_, 0, v___x_848_);
lean_ctor_set(v_reuseFailAlloc_903_, 1, v___x_850_);
v___x_852_ = v_reuseFailAlloc_903_;
goto v_reusejp_851_;
}
v_reusejp_851_:
{
lean_object* v___x_853_; lean_object* v___x_854_; lean_object* v___x_855_; lean_object* v___x_857_; 
v___x_853_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_averagedProductDelta___closed__0));
v___x_854_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_productDelta___closed__1));
v___x_855_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_855_, 0, v_v_800_);
if (v_isShared_830_ == 0)
{
lean_ctor_set(v___x_829_, 1, v___x_855_);
lean_ctor_set(v___x_829_, 0, v___x_854_);
v___x_857_ = v___x_829_;
goto v_reusejp_856_;
}
else
{
lean_object* v_reuseFailAlloc_902_; 
v_reuseFailAlloc_902_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_902_, 0, v___x_854_);
lean_ctor_set(v_reuseFailAlloc_902_, 1, v___x_855_);
v___x_857_ = v_reuseFailAlloc_902_;
goto v_reusejp_856_;
}
v_reusejp_856_:
{
lean_object* v___x_858_; lean_object* v___x_860_; 
v___x_858_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_productDelta___closed__2));
lean_inc(v_dv_801_);
if (v_isShared_820_ == 0)
{
lean_ctor_set(v___x_819_, 1, v_dv_801_);
lean_ctor_set(v___x_819_, 0, v___x_858_);
v___x_860_ = v___x_819_;
goto v_reusejp_859_;
}
else
{
lean_object* v_reuseFailAlloc_901_; 
v_reuseFailAlloc_901_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_901_, 0, v___x_858_);
lean_ctor_set(v_reuseFailAlloc_901_, 1, v_dv_801_);
v___x_860_ = v_reuseFailAlloc_901_;
goto v_reusejp_859_;
}
v_reusejp_859_:
{
lean_object* v___x_861_; lean_object* v___x_862_; lean_object* v___x_863_; lean_object* v___x_864_; lean_object* v___x_865_; 
v___x_861_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_861_, 0, v___x_860_);
lean_ctor_set(v___x_861_, 1, v___x_831_);
v___x_862_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_862_, 0, v___x_857_);
lean_ctor_set(v___x_862_, 1, v___x_861_);
v___x_863_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_863_, 0, v___x_853_);
lean_ctor_set(v___x_863_, 1, v___x_862_);
v___x_864_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_864_, 0, v___x_852_);
lean_ctor_set(v___x_864_, 1, v___x_863_);
v___x_865_ = lp_TensorEngine_TensorEngine_Rules_Claim_present(v___x_847_, v___x_864_, v_snd_843_);
if (lean_obj_tag(v___x_865_) == 0)
{
lean_dec(v_fst_842_);
lean_dec(v_fst_826_);
lean_dec(v_fst_816_);
lean_dec(v_dv_801_);
lean_dec(v_dws_799_);
return v___x_865_;
}
else
{
lean_object* v_a_866_; lean_object* v_fst_867_; lean_object* v_snd_868_; lean_object* v___x_869_; 
v_a_866_ = lean_ctor_get(v___x_865_, 0);
lean_inc(v_a_866_);
lean_dec_ref_known(v___x_865_, 1);
v_fst_867_ = lean_ctor_get(v_a_866_, 0);
lean_inc(v_fst_867_);
v_snd_868_ = lean_ctor_get(v_a_866_, 1);
lean_inc(v_snd_868_);
lean_dec(v_a_866_);
v___x_869_ = lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_averagedProductDelta_spec__1(v_dv_801_, v_fst_816_, v_dws_799_, v___x_831_, v_snd_868_);
if (lean_obj_tag(v___x_869_) == 0)
{
lean_object* v_a_870_; lean_object* v___x_872_; uint8_t v_isShared_873_; uint8_t v_isSharedCheck_877_; 
lean_dec(v_fst_867_);
lean_dec(v_fst_842_);
lean_dec(v_fst_826_);
v_a_870_ = lean_ctor_get(v___x_869_, 0);
v_isSharedCheck_877_ = !lean_is_exclusive(v___x_869_);
if (v_isSharedCheck_877_ == 0)
{
v___x_872_ = v___x_869_;
v_isShared_873_ = v_isSharedCheck_877_;
goto v_resetjp_871_;
}
else
{
lean_inc(v_a_870_);
lean_dec(v___x_869_);
v___x_872_ = lean_box(0);
v_isShared_873_ = v_isSharedCheck_877_;
goto v_resetjp_871_;
}
v_resetjp_871_:
{
lean_object* v___x_875_; 
if (v_isShared_873_ == 0)
{
v___x_875_ = v___x_872_;
goto v_reusejp_874_;
}
else
{
lean_object* v_reuseFailAlloc_876_; 
v_reuseFailAlloc_876_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_876_, 0, v_a_870_);
v___x_875_ = v_reuseFailAlloc_876_;
goto v_reusejp_874_;
}
v_reusejp_874_:
{
return v___x_875_;
}
}
}
else
{
lean_object* v_a_878_; lean_object* v___x_880_; uint8_t v_isShared_881_; uint8_t v_isSharedCheck_900_; 
v_a_878_ = lean_ctor_get(v___x_869_, 0);
v_isSharedCheck_900_ = !lean_is_exclusive(v___x_869_);
if (v_isSharedCheck_900_ == 0)
{
v___x_880_ = v___x_869_;
v_isShared_881_ = v_isSharedCheck_900_;
goto v_resetjp_879_;
}
else
{
lean_inc(v_a_878_);
lean_dec(v___x_869_);
v___x_880_ = lean_box(0);
v_isShared_881_ = v_isSharedCheck_900_;
goto v_resetjp_879_;
}
v_resetjp_879_:
{
lean_object* v_fst_882_; lean_object* v_snd_883_; lean_object* v___x_885_; uint8_t v_isShared_886_; uint8_t v_isSharedCheck_899_; 
v_fst_882_ = lean_ctor_get(v_a_878_, 0);
v_snd_883_ = lean_ctor_get(v_a_878_, 1);
v_isSharedCheck_899_ = !lean_is_exclusive(v_a_878_);
if (v_isSharedCheck_899_ == 0)
{
v___x_885_ = v_a_878_;
v_isShared_886_ = v_isSharedCheck_899_;
goto v_resetjp_884_;
}
else
{
lean_inc(v_snd_883_);
lean_inc(v_fst_882_);
lean_dec(v_a_878_);
v___x_885_ = lean_box(0);
v_isShared_886_ = v_isSharedCheck_899_;
goto v_resetjp_884_;
}
v_resetjp_884_:
{
lean_object* v___x_887_; lean_object* v___x_888_; lean_object* v___x_889_; lean_object* v___x_890_; lean_object* v___x_891_; lean_object* v___x_892_; lean_object* v___x_894_; 
v___x_887_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_keep___closed__0));
v___x_888_ = lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Rules_concat_spec__2(v_fst_842_, v___x_887_);
v___x_889_ = lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Rules_averagedProductDelta_spec__2(v_fst_867_, v_fst_826_, v___x_887_);
v___x_890_ = l_List_appendTR___redArg(v___x_888_, v___x_889_);
v___x_891_ = lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Rules_concat_spec__2(v_fst_882_, v___x_887_);
v___x_892_ = l_List_appendTR___redArg(v___x_890_, v___x_891_);
if (v_isShared_886_ == 0)
{
lean_ctor_set(v___x_885_, 0, v___x_892_);
v___x_894_ = v___x_885_;
goto v_reusejp_893_;
}
else
{
lean_object* v_reuseFailAlloc_898_; 
v_reuseFailAlloc_898_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_898_, 0, v___x_892_);
lean_ctor_set(v_reuseFailAlloc_898_, 1, v_snd_883_);
v___x_894_ = v_reuseFailAlloc_898_;
goto v_reusejp_893_;
}
v_reusejp_893_:
{
lean_object* v___x_896_; 
if (v_isShared_881_ == 0)
{
lean_ctor_set(v___x_880_, 0, v___x_894_);
v___x_896_ = v___x_880_;
goto v_reusejp_895_;
}
else
{
lean_object* v_reuseFailAlloc_897_; 
v_reuseFailAlloc_897_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_897_, 0, v___x_894_);
v___x_896_ = v_reuseFailAlloc_897_;
goto v_reusejp_895_;
}
v_reusejp_895_:
{
return v___x_896_;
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
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_routeWeights(lean_object* v_op_913_, lean_object* v_score_914_, lean_object* v_a_915_){
_start:
{
uint8_t v_normalize_916_; 
v_normalize_916_ = lean_ctor_get_uint8(v_op_913_, sizeof(void*)*37 + 3);
if (v_normalize_916_ == 0)
{
lean_object* v___x_917_; lean_object* v___x_918_; lean_object* v___x_919_; lean_object* v___x_920_; 
lean_dec_ref(v_op_913_);
v___x_917_ = lean_box(0);
v___x_918_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_918_, 0, v_score_914_);
lean_ctor_set(v___x_918_, 1, v___x_917_);
v___x_919_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_919_, 0, v___x_918_);
lean_ctor_set(v___x_919_, 1, v_a_915_);
v___x_920_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_920_, 0, v___x_919_);
return v___x_920_;
}
else
{
lean_object* v_top_921_; lean_object* v___x_922_; lean_object* v___x_923_; 
v_top_921_ = lean_ctor_get(v_op_913_, 13);
lean_inc(v_top_921_);
lean_dec_ref(v_op_913_);
v___x_922_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_routeWeights___closed__0));
v___x_923_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_top_921_, v___x_922_, v_a_915_);
if (lean_obj_tag(v___x_923_) == 0)
{
lean_object* v_a_924_; lean_object* v___x_926_; uint8_t v_isShared_927_; uint8_t v_isSharedCheck_931_; 
lean_dec(v_score_914_);
v_a_924_ = lean_ctor_get(v___x_923_, 0);
v_isSharedCheck_931_ = !lean_is_exclusive(v___x_923_);
if (v_isSharedCheck_931_ == 0)
{
v___x_926_ = v___x_923_;
v_isShared_927_ = v_isSharedCheck_931_;
goto v_resetjp_925_;
}
else
{
lean_inc(v_a_924_);
lean_dec(v___x_923_);
v___x_926_ = lean_box(0);
v_isShared_927_ = v_isSharedCheck_931_;
goto v_resetjp_925_;
}
v_resetjp_925_:
{
lean_object* v___x_929_; 
if (v_isShared_927_ == 0)
{
v___x_929_ = v___x_926_;
goto v_reusejp_928_;
}
else
{
lean_object* v_reuseFailAlloc_930_; 
v_reuseFailAlloc_930_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_930_, 0, v_a_924_);
v___x_929_ = v_reuseFailAlloc_930_;
goto v_reusejp_928_;
}
v_reusejp_928_:
{
return v___x_929_;
}
}
}
else
{
lean_object* v_a_932_; lean_object* v_fst_933_; lean_object* v_snd_934_; lean_object* v___x_936_; uint8_t v_isShared_937_; uint8_t v_isSharedCheck_998_; 
v_a_932_ = lean_ctor_get(v___x_923_, 0);
lean_inc(v_a_932_);
lean_dec_ref_known(v___x_923_, 1);
v_fst_933_ = lean_ctor_get(v_a_932_, 0);
v_snd_934_ = lean_ctor_get(v_a_932_, 1);
v_isSharedCheck_998_ = !lean_is_exclusive(v_a_932_);
if (v_isSharedCheck_998_ == 0)
{
v___x_936_ = v_a_932_;
v_isShared_937_ = v_isSharedCheck_998_;
goto v_resetjp_935_;
}
else
{
lean_inc(v_snd_934_);
lean_inc(v_fst_933_);
lean_dec(v_a_932_);
v___x_936_ = lean_box(0);
v_isShared_937_ = v_isSharedCheck_998_;
goto v_resetjp_935_;
}
v_resetjp_935_:
{
lean_object* v___x_938_; lean_object* v___x_939_; lean_object* v___x_941_; 
v___x_938_ = lp_TensorEngine_TensorEngine_Rules_Claims_ROUTE__NORMALIZER;
v___x_939_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_routeWeights___closed__1));
if (v_isShared_937_ == 0)
{
lean_ctor_set(v___x_936_, 1, v_fst_933_);
lean_ctor_set(v___x_936_, 0, v___x_939_);
v___x_941_ = v___x_936_;
goto v_reusejp_940_;
}
else
{
lean_object* v_reuseFailAlloc_997_; 
v_reuseFailAlloc_997_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_997_, 0, v___x_939_);
lean_ctor_set(v_reuseFailAlloc_997_, 1, v_fst_933_);
v___x_941_ = v_reuseFailAlloc_997_;
goto v_reusejp_940_;
}
v_reusejp_940_:
{
lean_object* v___x_942_; lean_object* v___x_943_; lean_object* v___x_944_; lean_object* v___x_945_; lean_object* v___x_946_; lean_object* v___x_947_; 
v___x_942_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_routeWeights___closed__2));
lean_inc(v_score_914_);
v___x_943_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_943_, 0, v___x_942_);
lean_ctor_set(v___x_943_, 1, v_score_914_);
v___x_944_ = lean_box(0);
v___x_945_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_945_, 0, v___x_943_);
lean_ctor_set(v___x_945_, 1, v___x_944_);
v___x_946_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_946_, 0, v___x_941_);
lean_ctor_set(v___x_946_, 1, v___x_945_);
v___x_947_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_938_, v___x_946_, v_snd_934_);
lean_dec_ref_known(v___x_946_, 2);
if (lean_obj_tag(v___x_947_) == 0)
{
lean_object* v_a_948_; lean_object* v___x_950_; uint8_t v_isShared_951_; uint8_t v_isSharedCheck_955_; 
lean_dec(v_score_914_);
v_a_948_ = lean_ctor_get(v___x_947_, 0);
v_isSharedCheck_955_ = !lean_is_exclusive(v___x_947_);
if (v_isSharedCheck_955_ == 0)
{
v___x_950_ = v___x_947_;
v_isShared_951_ = v_isSharedCheck_955_;
goto v_resetjp_949_;
}
else
{
lean_inc(v_a_948_);
lean_dec(v___x_947_);
v___x_950_ = lean_box(0);
v_isShared_951_ = v_isSharedCheck_955_;
goto v_resetjp_949_;
}
v_resetjp_949_:
{
lean_object* v___x_953_; 
if (v_isShared_951_ == 0)
{
v___x_953_ = v___x_950_;
goto v_reusejp_952_;
}
else
{
lean_object* v_reuseFailAlloc_954_; 
v_reuseFailAlloc_954_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_954_, 0, v_a_948_);
v___x_953_ = v_reuseFailAlloc_954_;
goto v_reusejp_952_;
}
v_reusejp_952_:
{
return v___x_953_;
}
}
}
else
{
lean_object* v_a_956_; lean_object* v_fst_957_; lean_object* v_snd_958_; lean_object* v___x_960_; uint8_t v_isShared_961_; uint8_t v_isSharedCheck_996_; 
v_a_956_ = lean_ctor_get(v___x_947_, 0);
lean_inc(v_a_956_);
lean_dec_ref_known(v___x_947_, 1);
v_fst_957_ = lean_ctor_get(v_a_956_, 0);
v_snd_958_ = lean_ctor_get(v_a_956_, 1);
v_isSharedCheck_996_ = !lean_is_exclusive(v_a_956_);
if (v_isSharedCheck_996_ == 0)
{
v___x_960_ = v_a_956_;
v_isShared_961_ = v_isSharedCheck_996_;
goto v_resetjp_959_;
}
else
{
lean_inc(v_snd_958_);
lean_inc(v_fst_957_);
lean_dec(v_a_956_);
v___x_960_ = lean_box(0);
v_isShared_961_ = v_isSharedCheck_996_;
goto v_resetjp_959_;
}
v_resetjp_959_:
{
lean_object* v___x_962_; lean_object* v___x_963_; lean_object* v___x_964_; lean_object* v___x_965_; 
v___x_962_ = lean_unsigned_to_nat(0u);
v___x_963_ = l_List_get_x3fInternal___redArg(v_fst_957_, v___x_962_);
lean_dec(v_fst_957_);
v___x_964_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_routeWeights___closed__3));
v___x_965_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v___x_963_, v___x_964_, v_snd_958_);
if (lean_obj_tag(v___x_965_) == 0)
{
lean_object* v_a_966_; lean_object* v___x_968_; uint8_t v_isShared_969_; uint8_t v_isSharedCheck_973_; 
lean_del_object(v___x_960_);
lean_dec(v_score_914_);
v_a_966_ = lean_ctor_get(v___x_965_, 0);
v_isSharedCheck_973_ = !lean_is_exclusive(v___x_965_);
if (v_isSharedCheck_973_ == 0)
{
v___x_968_ = v___x_965_;
v_isShared_969_ = v_isSharedCheck_973_;
goto v_resetjp_967_;
}
else
{
lean_inc(v_a_966_);
lean_dec(v___x_965_);
v___x_968_ = lean_box(0);
v_isShared_969_ = v_isSharedCheck_973_;
goto v_resetjp_967_;
}
v_resetjp_967_:
{
lean_object* v___x_971_; 
if (v_isShared_969_ == 0)
{
v___x_971_ = v___x_968_;
goto v_reusejp_970_;
}
else
{
lean_object* v_reuseFailAlloc_972_; 
v_reuseFailAlloc_972_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_972_, 0, v_a_966_);
v___x_971_ = v_reuseFailAlloc_972_;
goto v_reusejp_970_;
}
v_reusejp_970_:
{
return v___x_971_;
}
}
}
else
{
lean_object* v_a_974_; lean_object* v___x_976_; uint8_t v_isShared_977_; uint8_t v_isSharedCheck_995_; 
v_a_974_ = lean_ctor_get(v___x_965_, 0);
v_isSharedCheck_995_ = !lean_is_exclusive(v___x_965_);
if (v_isSharedCheck_995_ == 0)
{
v___x_976_ = v___x_965_;
v_isShared_977_ = v_isSharedCheck_995_;
goto v_resetjp_975_;
}
else
{
lean_inc(v_a_974_);
lean_dec(v___x_965_);
v___x_976_ = lean_box(0);
v_isShared_977_ = v_isSharedCheck_995_;
goto v_resetjp_975_;
}
v_resetjp_975_:
{
lean_object* v_fst_978_; lean_object* v_snd_979_; lean_object* v___x_981_; uint8_t v_isShared_982_; uint8_t v_isSharedCheck_994_; 
v_fst_978_ = lean_ctor_get(v_a_974_, 0);
v_snd_979_ = lean_ctor_get(v_a_974_, 1);
v_isSharedCheck_994_ = !lean_is_exclusive(v_a_974_);
if (v_isSharedCheck_994_ == 0)
{
v___x_981_ = v_a_974_;
v_isShared_982_ = v_isSharedCheck_994_;
goto v_resetjp_980_;
}
else
{
lean_inc(v_snd_979_);
lean_inc(v_fst_978_);
lean_dec(v_a_974_);
v___x_981_ = lean_box(0);
v_isShared_982_ = v_isSharedCheck_994_;
goto v_resetjp_980_;
}
v_resetjp_980_:
{
lean_object* v___x_983_; lean_object* v___x_984_; lean_object* v___x_986_; 
lean_inc(v_fst_978_);
v___x_983_ = lp_TensorEngine_TensorEngine_Rules_Exp_sub(v_score_914_, v_fst_978_);
v___x_984_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_984_, 0, v_fst_978_);
if (v_isShared_982_ == 0)
{
lean_ctor_set(v___x_981_, 1, v___x_984_);
lean_ctor_set(v___x_981_, 0, v___x_983_);
v___x_986_ = v___x_981_;
goto v_reusejp_985_;
}
else
{
lean_object* v_reuseFailAlloc_993_; 
v_reuseFailAlloc_993_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_993_, 0, v___x_983_);
lean_ctor_set(v_reuseFailAlloc_993_, 1, v___x_984_);
v___x_986_ = v_reuseFailAlloc_993_;
goto v_reusejp_985_;
}
v_reusejp_985_:
{
lean_object* v___x_988_; 
if (v_isShared_961_ == 0)
{
lean_ctor_set(v___x_960_, 1, v_snd_979_);
lean_ctor_set(v___x_960_, 0, v___x_986_);
v___x_988_ = v___x_960_;
goto v_reusejp_987_;
}
else
{
lean_object* v_reuseFailAlloc_992_; 
v_reuseFailAlloc_992_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_992_, 0, v___x_986_);
lean_ctor_set(v_reuseFailAlloc_992_, 1, v_snd_979_);
v___x_988_ = v_reuseFailAlloc_992_;
goto v_reusejp_987_;
}
v_reusejp_987_:
{
lean_object* v___x_990_; 
if (v_isShared_977_ == 0)
{
lean_ctor_set(v___x_976_, 0, v___x_988_);
v___x_990_ = v___x_976_;
goto v_reusejp_989_;
}
else
{
lean_object* v_reuseFailAlloc_991_; 
v_reuseFailAlloc_991_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_991_, 0, v___x_988_);
v___x_990_ = v_reuseFailAlloc_991_;
goto v_reusejp_989_;
}
v_reusejp_989_:
{
return v___x_990_;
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_nth___redArg(lean_object* v_xs_999_, lean_object* v_i_1000_, lean_object* v_what_1001_, lean_object* v_a_1002_){
_start:
{
lean_object* v___x_1003_; lean_object* v___x_1004_; 
v___x_1003_ = l_List_get_x3fInternal___redArg(v_xs_999_, v_i_1000_);
v___x_1004_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v___x_1003_, v_what_1001_, v_a_1002_);
return v___x_1004_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_nth___redArg___boxed(lean_object* v_xs_1005_, lean_object* v_i_1006_, lean_object* v_what_1007_, lean_object* v_a_1008_){
_start:
{
lean_object* v_res_1009_; 
v_res_1009_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_1005_, v_i_1006_, v_what_1007_, v_a_1008_);
lean_dec_ref(v_what_1007_);
lean_dec(v_xs_1005_);
return v_res_1009_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_nth(lean_object* v_00_u03b1_1010_, lean_object* v_xs_1011_, lean_object* v_i_1012_, lean_object* v_what_1013_, lean_object* v_a_1014_){
_start:
{
lean_object* v___x_1015_; 
v___x_1015_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_1011_, v_i_1012_, v_what_1013_, v_a_1014_);
return v___x_1015_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_nth___boxed(lean_object* v_00_u03b1_1016_, lean_object* v_xs_1017_, lean_object* v_i_1018_, lean_object* v_what_1019_, lean_object* v_a_1020_){
_start:
{
lean_object* v_res_1021_; 
v_res_1021_ = lp_TensorEngine_TensorEngine_Rules_nth(v_00_u03b1_1016_, v_xs_1017_, v_i_1018_, v_what_1019_, v_a_1020_);
lean_dec_ref(v_what_1019_);
lean_dec(v_xs_1017_);
return v_res_1021_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_ctxFactor(lean_object* v_ctx_1023_, lean_object* v_a_1024_){
_start:
{
lean_object* v_factor_1025_; lean_object* v___x_1026_; lean_object* v___x_1027_; 
v_factor_1025_ = lean_ctor_get(v_ctx_1023_, 2);
lean_inc(v_factor_1025_);
lean_dec_ref(v_ctx_1023_);
v___x_1026_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_ctxFactor___closed__0));
v___x_1027_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_factor_1025_, v___x_1026_, v_a_1024_);
return v___x_1027_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_bounded(lean_object* v_x_1028_, lean_object* v_a_1029_){
_start:
{
lean_object* v___x_1030_; lean_object* v___x_1031_; 
v___x_1030_ = lean_box(0);
v___x_1031_ = lp_TensorEngine_TensorEngine_Rules_requireLe(v_x_1028_, v___x_1030_, v_a_1029_);
return v___x_1031_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_slotParts___redArg(lean_object* v_op_1032_, lean_object* v_values_1033_){
_start:
{
lean_object* v_slots_1034_; lean_object* v___x_1035_; 
v_slots_1034_ = lean_ctor_get(v_op_1032_, 29);
lean_inc(v_slots_1034_);
lean_dec_ref(v_op_1032_);
v___x_1035_ = l_List_zipWith___at___00List_zip_spec__0___redArg(v_slots_1034_, v_values_1033_);
return v___x_1035_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_slotParts(lean_object* v_00_u03b1_1036_, lean_object* v_op_1037_, lean_object* v_values_1038_){
_start:
{
lean_object* v___x_1039_; 
v___x_1039_ = lp_TensorEngine_TensorEngine_Rules_slotParts___redArg(v_op_1037_, v_values_1038_);
return v___x_1039_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_slot_spec__0___redArg(lean_object* v_name_1040_, lean_object* v_x_1041_){
_start:
{
if (lean_obj_tag(v_x_1041_) == 0)
{
lean_object* v___x_1042_; 
v___x_1042_ = lean_box(0);
return v___x_1042_;
}
else
{
lean_object* v_head_1043_; lean_object* v_tail_1044_; lean_object* v_fst_1045_; uint8_t v___x_1046_; 
v_head_1043_ = lean_ctor_get(v_x_1041_, 0);
v_tail_1044_ = lean_ctor_get(v_x_1041_, 1);
v_fst_1045_ = lean_ctor_get(v_head_1043_, 0);
v___x_1046_ = lean_string_dec_eq(v_fst_1045_, v_name_1040_);
if (v___x_1046_ == 0)
{
v_x_1041_ = v_tail_1044_;
goto _start;
}
else
{
lean_object* v___x_1048_; 
lean_inc(v_head_1043_);
v___x_1048_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1048_, 0, v_head_1043_);
return v___x_1048_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_slot_spec__0___redArg___boxed(lean_object* v_name_1049_, lean_object* v_x_1050_){
_start:
{
lean_object* v_res_1051_; 
v_res_1051_ = lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_slot_spec__0___redArg(v_name_1049_, v_x_1050_);
lean_dec(v_x_1050_);
lean_dec_ref(v_name_1049_);
return v_res_1051_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_slot___redArg(lean_object* v_op_1052_, lean_object* v_values_1053_, lean_object* v_name_1054_){
_start:
{
lean_object* v___x_1055_; lean_object* v___x_1056_; 
v___x_1055_ = lp_TensorEngine_TensorEngine_Rules_slotParts___redArg(v_op_1052_, v_values_1053_);
v___x_1056_ = lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_slot_spec__0___redArg(v_name_1054_, v___x_1055_);
lean_dec(v___x_1055_);
if (lean_obj_tag(v___x_1056_) == 0)
{
lean_object* v___x_1057_; 
v___x_1057_ = lean_box(0);
return v___x_1057_;
}
else
{
lean_object* v_val_1058_; lean_object* v___x_1060_; uint8_t v_isShared_1061_; uint8_t v_isSharedCheck_1066_; 
v_val_1058_ = lean_ctor_get(v___x_1056_, 0);
v_isSharedCheck_1066_ = !lean_is_exclusive(v___x_1056_);
if (v_isSharedCheck_1066_ == 0)
{
v___x_1060_ = v___x_1056_;
v_isShared_1061_ = v_isSharedCheck_1066_;
goto v_resetjp_1059_;
}
else
{
lean_inc(v_val_1058_);
lean_dec(v___x_1056_);
v___x_1060_ = lean_box(0);
v_isShared_1061_ = v_isSharedCheck_1066_;
goto v_resetjp_1059_;
}
v_resetjp_1059_:
{
lean_object* v_snd_1062_; lean_object* v___x_1064_; 
v_snd_1062_ = lean_ctor_get(v_val_1058_, 1);
lean_inc(v_snd_1062_);
lean_dec(v_val_1058_);
if (v_isShared_1061_ == 0)
{
lean_ctor_set(v___x_1060_, 0, v_snd_1062_);
v___x_1064_ = v___x_1060_;
goto v_reusejp_1063_;
}
else
{
lean_object* v_reuseFailAlloc_1065_; 
v_reuseFailAlloc_1065_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1065_, 0, v_snd_1062_);
v___x_1064_ = v_reuseFailAlloc_1065_;
goto v_reusejp_1063_;
}
v_reusejp_1063_:
{
return v___x_1064_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_slot___redArg___boxed(lean_object* v_op_1067_, lean_object* v_values_1068_, lean_object* v_name_1069_){
_start:
{
lean_object* v_res_1070_; 
v_res_1070_ = lp_TensorEngine_TensorEngine_Rules_slot___redArg(v_op_1067_, v_values_1068_, v_name_1069_);
lean_dec_ref(v_name_1069_);
return v_res_1070_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_slot(lean_object* v_00_u03b1_1071_, lean_object* v_op_1072_, lean_object* v_values_1073_, lean_object* v_name_1074_){
_start:
{
lean_object* v___x_1075_; 
v___x_1075_ = lp_TensorEngine_TensorEngine_Rules_slot___redArg(v_op_1072_, v_values_1073_, v_name_1074_);
return v___x_1075_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_slot___boxed(lean_object* v_00_u03b1_1076_, lean_object* v_op_1077_, lean_object* v_values_1078_, lean_object* v_name_1079_){
_start:
{
lean_object* v_res_1080_; 
v_res_1080_ = lp_TensorEngine_TensorEngine_Rules_slot(v_00_u03b1_1076_, v_op_1077_, v_values_1078_, v_name_1079_);
lean_dec_ref(v_name_1079_);
return v_res_1080_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_slot_spec__0(lean_object* v_00_u03b1_1081_, lean_object* v_name_1082_, lean_object* v_x_1083_){
_start:
{
lean_object* v___x_1084_; 
v___x_1084_ = lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_slot_spec__0___redArg(v_name_1082_, v_x_1083_);
return v___x_1084_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_slot_spec__0___boxed(lean_object* v_00_u03b1_1085_, lean_object* v_name_1086_, lean_object* v_x_1087_){
_start:
{
lean_object* v_res_1088_; 
v_res_1088_ = lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_slot_spec__0(v_00_u03b1_1085_, v_name_1086_, v_x_1087_);
lean_dec(v_x_1087_);
lean_dec_ref(v_name_1086_);
return v_res_1088_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_dropoutNoiseChannel(lean_object* v_op_1099_){
_start:
{
lean_object* v_per_1100_; lean_object* v___x_1101_; uint8_t v___x_1102_; 
v_per_1100_ = lean_ctor_get(v_op_1099_, 28);
v___x_1101_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_dropoutNoiseChannel___closed__0));
v___x_1102_ = lean_string_dec_eq(v_per_1100_, v___x_1101_);
if (v___x_1102_ == 0)
{
lean_object* v___x_1103_; 
v___x_1103_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_noiseChannels___closed__1));
return v___x_1103_;
}
else
{
lean_object* v___x_1104_; 
v___x_1104_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_noiseChannels___closed__0));
return v___x_1104_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_dropoutNoiseChannel___boxed(lean_object* v_op_1105_){
_start:
{
lean_object* v_res_1106_; 
v_res_1106_ = lp_TensorEngine_TensorEngine_Rules_dropoutNoiseChannel(v_op_1105_);
lean_dec_ref(v_op_1105_);
return v_res_1106_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_pretrainedShape(lean_object* v_x_1107_){
_start:
{
if (lean_obj_tag(v_x_1107_) == 1)
{
lean_object* v_val_1108_; lean_object* v_sigma_1109_; 
v_val_1108_ = lean_ctor_get(v_x_1107_, 0);
v_sigma_1109_ = lean_ctor_get(v_val_1108_, 0);
if (lean_obj_tag(v_sigma_1109_) == 1)
{
lean_object* v_mu_1110_; 
v_mu_1110_ = lean_ctor_get(v_val_1108_, 1);
if (lean_obj_tag(v_mu_1110_) == 0)
{
lean_object* v_grown_1111_; 
v_grown_1111_ = lean_ctor_get(v_val_1108_, 2);
if (lean_obj_tag(v_grown_1111_) == 1)
{
uint8_t v___x_1112_; 
v___x_1112_ = 1;
return v___x_1112_;
}
else
{
uint8_t v___x_1113_; 
v___x_1113_ = 0;
return v___x_1113_;
}
}
else
{
uint8_t v___x_1114_; 
v___x_1114_ = 0;
return v___x_1114_;
}
}
else
{
uint8_t v___x_1115_; 
v___x_1115_ = 0;
return v___x_1115_;
}
}
else
{
uint8_t v___x_1116_; 
v___x_1116_ = 0;
return v___x_1116_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_pretrainedShape___boxed(lean_object* v_x_1117_){
_start:
{
uint8_t v_res_1118_; lean_object* v_r_1119_; 
v_res_1118_ = lp_TensorEngine_TensorEngine_Rules_pretrainedShape(v_x_1117_);
lean_dec(v_x_1117_);
v_r_1119_ = lean_box(v_res_1118_);
return v_r_1119_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_ConcatForward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_MulDelta(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_RouteNormalizer(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Gains(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Op(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Rules_Read(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Rules_Claims_ConcatForward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_MulDelta(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_RouteNormalizer(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Gains(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Op(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
