// Lean compiler output
// Module: TensorEngine.Rules.Gains
// Imports: public import Init public meta import Init public import TensorEngine.Rules.Claims.AlignedUpdateAction public import TensorEngine.Rules.Claims.DeltaRuleReadoutMoment public import TensorEngine.Rules.Claims.EquicorrelatedSum public import TensorEngine.Rules.Claims.FlatUpdateAction public import TensorEngine.Rules.Claims.IndependentUpdateAction public import TensorEngine.Rules.Claims.LinearInitForward public import TensorEngine.Rules.Claims.PropagationSplit public import TensorEngine.Rules.Claims.SignUpdateCoherence public import TensorEngine.Rules.Claims.SumOfMeanPlusNoise public import TensorEngine.Rules.Parse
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
uint8_t lean_string_dec_eq(lean_object*, lean_object*);
lean_object* lean_string_append(lean_object*, lean_object*);
uint8_t lp_TensorEngine_TensorEngine_Rules_Exp_le(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_parseRat(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_need___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_smul(lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_EQUICORRELATED__SUM;
lean_object* lp_TensorEngine_TensorEngine_Rules_Claim_value(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Claim_exponent(lean_object*, lean_object*, lean_object*);
lean_object* l_List_lengthTR___redArg(lean_object*);
lean_object* l_List_range(lean_object*);
lean_object* l_List_zipWith___at___00List_zip_spec__0___redArg(lean_object*, lean_object*);
lean_object* lean_mk_empty_array_with_capacity(lean_object*);
lean_object* lean_array_to_list(lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_sub(lean_object*, lean_object*);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
lean_object* lean_array_push(lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_INDEPENDENT__UPDATE__ACTION;
lean_object* lp_TensorEngine_TensorEngine_Rules_Claim_coef(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_SIGN__UPDATE__COHERENCE;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ALIGNED__UPDATE__ACTION;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_FLAT__UPDATE__ACTION;
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_min(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Claim_present(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_SUM__OF__MEAN__PLUS__NOISE;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LINEAR__INIT__FORWARD;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_PROPAGATION__SPLIT;
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_maxList(lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__READOUT__MOMENT;
lean_object* l_Nat_reprFast(lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_maxOf___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 30, .m_capacity = 30, .m_length = 29, .m_data = "a term (max of an empty list)"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_maxOf___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_maxOf___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_maxOf(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_any___at___00TensorEngine_Rules_prune_spec__0___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_any___at___00TensorEngine_Rules_prune_spec__0___lam__0___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_TensorEngine_List_any___at___00TensorEngine_Rules_prune_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_any___at___00TensorEngine_Rules_prune_spec__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_filterMapTR_go___at___00TensorEngine_Rules_prune_spec__1(lean_object*, lean_object*, lean_object*);
static const lean_array_object lp_TensorEngine_TensorEngine_Rules_prune___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_array_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 246}, .m_size = 0, .m_capacity = 0, .m_data = {}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_prune___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_prune___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_prune(lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_initGain___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "size"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_initGain___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_initGain___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_initGain___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_initGain___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_initGain(lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 28, .m_capacity = 28, .m_length = 27, .m_data = "effective count K_eff < 1 ("};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = ")"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "aligned"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "independent"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "diluted"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__4_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 28, .m_capacity = 28, .m_length = 27, .m_data = "a rational coherence, got '"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "'"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__6_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 21, .m_capacity = 21, .m_length = 20, .m_data = "independent_fraction"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__7_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 17, .m_capacity = 17, .m_length = 16, .m_data = "aligned_fraction"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__8_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_effectiveCount(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_sumGains___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "effective"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_sumGains___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_sumGains___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_sumGains(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_alignedGain___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "aligned_gain: "};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_alignedGain___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_alignedGain___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_alignedGain___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = " terms"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_alignedGain___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_alignedGain___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_alignedGain(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_updateGains___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "flat"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_updateGains___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_updateGains___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_updateGains___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "sign"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_updateGains___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_updateGains___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_updateGains___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "fan_in"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_updateGains___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_updateGains___closed__2_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_updateGains___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_updateGains___closed__3;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_updateGains___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "positions"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_updateGains___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_updateGains___closed__4_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_updateGains___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_updateGains___closed__5;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_updateGains___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "update"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_updateGains___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_updateGains___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_updateGains___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_updateGains___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_updateGains___closed__7_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_updateGains___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_updateGains___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_updateGains___closed__7_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_updateGains___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_updateGains___closed__8_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_updateGains___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "rank"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_updateGains___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_updateGains___closed__9_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_updateGains___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "cap"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_updateGains___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_updateGains___closed__10_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_updateGains___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "x"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_updateGains___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_updateGains___closed__11_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_updateGains___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_updateGains___closed__11_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_updateGains___closed__7_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_updateGains___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_updateGains___closed__12_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_updateGains___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_updateGains___closed__12_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_updateGains___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_updateGains___closed__13_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_updateGains(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__0;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "sigma"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__1_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "fan_out"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "dx"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "factor"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__6_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__7_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "share"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__8_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_propagationGain(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_propagationGain___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_memoryGain(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_memoryGain___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_maxOf(lean_object* v_terms_2_, lean_object* v_a_3_){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; lean_object* v___x_6_; 
v___x_4_ = lp_TensorEngine_TensorEngine_Rules_Exp_maxList(v_terms_2_);
v___x_5_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_maxOf___closed__0));
v___x_6_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v___x_4_, v___x_5_, v_a_3_);
return v___x_6_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_any___at___00TensorEngine_Rules_prune_spec__0___lam__0(lean_object* v_a_7_, lean_object* v_b_8_){
_start:
{
lean_object* v___x_9_; lean_object* v___x_10_; uint8_t v___x_11_; 
v___x_9_ = lean_box(0);
v___x_10_ = lp_TensorEngine_TensorEngine_Rules_Exp_sub(v_b_8_, v_a_7_);
v___x_11_ = lp_TensorEngine_TensorEngine_Rules_Exp_le(v___x_9_, v___x_10_);
return v___x_11_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_any___at___00TensorEngine_Rules_prune_spec__0___lam__0___boxed(lean_object* v_a_12_, lean_object* v_b_13_){
_start:
{
uint8_t v_res_14_; lean_object* v_r_15_; 
v_res_14_ = lp_TensorEngine_List_any___at___00TensorEngine_Rules_prune_spec__0___lam__0(v_a_12_, v_b_13_);
v_r_15_ = lean_box(v_res_14_);
return v_r_15_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_List_any___at___00TensorEngine_Rules_prune_spec__0(lean_object* v_fst_16_, lean_object* v_snd_17_, lean_object* v_x_18_){
_start:
{
if (lean_obj_tag(v_x_18_) == 0)
{
uint8_t v___x_19_; 
lean_dec(v_snd_17_);
v___x_19_ = 0;
return v___x_19_;
}
else
{
lean_object* v_head_20_; lean_object* v_tail_21_; uint8_t v___y_23_; lean_object* v_fst_25_; lean_object* v_snd_26_; uint8_t v___x_27_; 
v_head_20_ = lean_ctor_get(v_x_18_, 0);
lean_inc(v_head_20_);
v_tail_21_ = lean_ctor_get(v_x_18_, 1);
lean_inc(v_tail_21_);
lean_dec_ref_known(v_x_18_, 2);
v_fst_25_ = lean_ctor_get(v_head_20_, 0);
lean_inc(v_fst_25_);
v_snd_26_ = lean_ctor_get(v_head_20_, 1);
lean_inc(v_snd_26_);
lean_dec(v_head_20_);
v___x_27_ = lean_nat_dec_eq(v_fst_25_, v_fst_16_);
if (v___x_27_ == 0)
{
uint8_t v___x_28_; 
lean_inc(v_snd_26_);
lean_inc(v_snd_17_);
v___x_28_ = lp_TensorEngine_List_any___at___00TensorEngine_Rules_prune_spec__0___lam__0(v_snd_17_, v_snd_26_);
if (v___x_28_ == 0)
{
lean_dec(v_snd_26_);
lean_dec(v_fst_25_);
v_x_18_ = v_tail_21_;
goto _start;
}
else
{
uint8_t v___x_30_; 
v___x_30_ = lean_nat_dec_lt(v_fst_25_, v_fst_16_);
lean_dec(v_fst_25_);
if (v___x_30_ == 0)
{
uint8_t v___x_31_; 
lean_inc(v_snd_17_);
v___x_31_ = lp_TensorEngine_List_any___at___00TensorEngine_Rules_prune_spec__0___lam__0(v_snd_26_, v_snd_17_);
if (v___x_31_ == 0)
{
lean_dec(v_tail_21_);
lean_dec(v_snd_17_);
return v___x_28_;
}
else
{
v___y_23_ = v___x_30_;
goto v___jp_22_;
}
}
else
{
lean_dec(v_snd_26_);
v___y_23_ = v___x_30_;
goto v___jp_22_;
}
}
}
else
{
lean_dec(v_snd_26_);
lean_dec(v_fst_25_);
v_x_18_ = v_tail_21_;
goto _start;
}
v___jp_22_:
{
if (v___y_23_ == 0)
{
v_x_18_ = v_tail_21_;
goto _start;
}
else
{
lean_dec(v_tail_21_);
lean_dec(v_snd_17_);
return v___y_23_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_any___at___00TensorEngine_Rules_prune_spec__0___boxed(lean_object* v_fst_33_, lean_object* v_snd_34_, lean_object* v_x_35_){
_start:
{
uint8_t v_res_36_; lean_object* v_r_37_; 
v_res_36_ = lp_TensorEngine_List_any___at___00TensorEngine_Rules_prune_spec__0(v_fst_33_, v_snd_34_, v_x_35_);
lean_dec(v_fst_33_);
v_r_37_ = lean_box(v_res_36_);
return v_r_37_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_filterMapTR_go___at___00TensorEngine_Rules_prune_spec__1(lean_object* v_idx_38_, lean_object* v_a_39_, lean_object* v_a_40_){
_start:
{
if (lean_obj_tag(v_a_39_) == 0)
{
lean_object* v___x_41_; 
lean_dec(v_idx_38_);
v___x_41_ = lean_array_to_list(v_a_40_);
return v___x_41_;
}
else
{
lean_object* v_head_42_; lean_object* v_tail_43_; lean_object* v_fst_44_; lean_object* v_snd_45_; uint8_t v___x_46_; 
v_head_42_ = lean_ctor_get(v_a_39_, 0);
lean_inc(v_head_42_);
v_tail_43_ = lean_ctor_get(v_a_39_, 1);
lean_inc(v_tail_43_);
lean_dec_ref_known(v_a_39_, 2);
v_fst_44_ = lean_ctor_get(v_head_42_, 0);
lean_inc(v_fst_44_);
v_snd_45_ = lean_ctor_get(v_head_42_, 1);
lean_inc_n(v_snd_45_, 2);
lean_dec(v_head_42_);
lean_inc(v_idx_38_);
v___x_46_ = lp_TensorEngine_List_any___at___00TensorEngine_Rules_prune_spec__0(v_fst_44_, v_snd_45_, v_idx_38_);
lean_dec(v_fst_44_);
if (v___x_46_ == 0)
{
lean_object* v___x_47_; 
v___x_47_ = lean_array_push(v_a_40_, v_snd_45_);
v_a_39_ = v_tail_43_;
v_a_40_ = v___x_47_;
goto _start;
}
else
{
lean_dec(v_snd_45_);
v_a_39_ = v_tail_43_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_prune(lean_object* v_terms_52_){
_start:
{
lean_object* v___x_53_; lean_object* v___x_54_; lean_object* v_idx_55_; lean_object* v___x_56_; lean_object* v___x_57_; 
v___x_53_ = l_List_lengthTR___redArg(v_terms_52_);
v___x_54_ = l_List_range(v___x_53_);
v_idx_55_ = l_List_zipWith___at___00List_zip_spec__0___redArg(v___x_54_, v_terms_52_);
v___x_56_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_prune___closed__0));
lean_inc(v_idx_55_);
v___x_57_ = lp_TensorEngine_List_filterMapTR_go___at___00TensorEngine_Rules_prune_spec__1(v_idx_55_, v_idx_55_, v___x_56_);
return v___x_57_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_initGain___closed__1(void){
_start:
{
lean_object* v___x_59_; lean_object* v___x_60_; lean_object* v___x_61_; lean_object* v___x_62_; 
v___x_59_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_initGain___closed__0));
v___x_60_ = lean_unsigned_to_nat(1u);
v___x_61_ = lp_TensorEngine_TensorEngine_Rules_Claims_SUM__OF__MEAN__PLUS__NOISE;
v___x_62_ = lp_TensorEngine_TensorEngine_Rules_Claim_coef(v___x_61_, v___x_60_, v___x_59_);
return v___x_62_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_initGain(lean_object* v_size_63_){
_start:
{
lean_object* v___x_64_; lean_object* v___x_65_; 
v___x_64_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_initGain___closed__1, &lp_TensorEngine_TensorEngine_Rules_initGain___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_initGain___closed__1);
v___x_65_ = lp_TensorEngine_TensorEngine_Rules_Exp_smul(v___x_64_, v_size_63_);
return v___x_65_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_effectiveCount(lean_object* v_size_75_, lean_object* v_how_76_, lean_object* v_dilutedBy_77_, lean_object* v_a_78_){
_start:
{
lean_object* v___x_85_; uint8_t v___x_86_; 
v___x_85_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__2));
v___x_86_ = lean_string_dec_eq(v_how_76_, v___x_85_);
if (v___x_86_ == 0)
{
lean_object* v___x_87_; uint8_t v___x_88_; lean_object* v_effective_90_; lean_object* v___y_91_; 
v___x_87_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__3));
v___x_88_ = lean_string_dec_eq(v_how_76_, v___x_87_);
if (v___x_88_ == 0)
{
lean_object* v___x_96_; uint8_t v___x_97_; 
v___x_96_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__4));
v___x_97_ = lean_string_dec_eq(v_how_76_, v___x_96_);
if (v___x_97_ == 0)
{
lean_object* v___x_98_; lean_object* v___x_99_; lean_object* v___x_100_; lean_object* v___x_101_; lean_object* v___x_102_; lean_object* v___x_103_; 
lean_dec(v_dilutedBy_77_);
lean_inc_ref(v_how_76_);
v___x_98_ = lp_TensorEngine_TensorEngine_Rules_parseRat(v_how_76_);
v___x_99_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__5));
v___x_100_ = lean_string_append(v___x_99_, v_how_76_);
v___x_101_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__6));
v___x_102_ = lean_string_append(v___x_100_, v___x_101_);
v___x_103_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v___x_98_, v___x_102_, v_a_78_);
lean_dec_ref(v___x_102_);
if (lean_obj_tag(v___x_103_) == 0)
{
lean_object* v_a_104_; lean_object* v___x_106_; uint8_t v_isShared_107_; uint8_t v_isSharedCheck_111_; 
lean_dec_ref(v_how_76_);
lean_dec(v_size_75_);
v_a_104_ = lean_ctor_get(v___x_103_, 0);
v_isSharedCheck_111_ = !lean_is_exclusive(v___x_103_);
if (v_isSharedCheck_111_ == 0)
{
v___x_106_ = v___x_103_;
v_isShared_107_ = v_isSharedCheck_111_;
goto v_resetjp_105_;
}
else
{
lean_inc(v_a_104_);
lean_dec(v___x_103_);
v___x_106_ = lean_box(0);
v_isShared_107_ = v_isSharedCheck_111_;
goto v_resetjp_105_;
}
v_resetjp_105_:
{
lean_object* v___x_109_; 
if (v_isShared_107_ == 0)
{
v___x_109_ = v___x_106_;
goto v_reusejp_108_;
}
else
{
lean_object* v_reuseFailAlloc_110_; 
v_reuseFailAlloc_110_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_110_, 0, v_a_104_);
v___x_109_ = v_reuseFailAlloc_110_;
goto v_reusejp_108_;
}
v_reusejp_108_:
{
return v___x_109_;
}
}
}
else
{
lean_object* v_a_112_; lean_object* v_fst_113_; lean_object* v_snd_114_; lean_object* v___x_115_; 
v_a_112_ = lean_ctor_get(v___x_103_, 0);
lean_inc(v_a_112_);
lean_dec_ref_known(v___x_103_, 1);
v_fst_113_ = lean_ctor_get(v_a_112_, 0);
lean_inc(v_fst_113_);
v_snd_114_ = lean_ctor_get(v_a_112_, 1);
lean_inc(v_snd_114_);
lean_dec(v_a_112_);
v___x_115_ = lp_TensorEngine_TensorEngine_Rules_Exp_smul(v_fst_113_, v_size_75_);
v_effective_90_ = v___x_115_;
v___y_91_ = v_snd_114_;
goto v___jp_89_;
}
}
else
{
lean_dec(v_size_75_);
v_effective_90_ = v_dilutedBy_77_;
v___y_91_ = v_a_78_;
goto v___jp_89_;
}
}
else
{
lean_object* v___x_116_; lean_object* v___x_117_; lean_object* v___x_118_; 
lean_dec(v_dilutedBy_77_);
lean_dec_ref(v_how_76_);
v___x_116_ = lp_TensorEngine_TensorEngine_Rules_Claims_EQUICORRELATED__SUM;
v___x_117_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__7));
v___x_118_ = lp_TensorEngine_TensorEngine_Rules_Claim_value(v___x_116_, v___x_117_, v_a_78_);
if (lean_obj_tag(v___x_118_) == 0)
{
lean_object* v_a_119_; lean_object* v___x_121_; uint8_t v_isShared_122_; uint8_t v_isSharedCheck_126_; 
lean_dec(v_size_75_);
v_a_119_ = lean_ctor_get(v___x_118_, 0);
v_isSharedCheck_126_ = !lean_is_exclusive(v___x_118_);
if (v_isSharedCheck_126_ == 0)
{
v___x_121_ = v___x_118_;
v_isShared_122_ = v_isSharedCheck_126_;
goto v_resetjp_120_;
}
else
{
lean_inc(v_a_119_);
lean_dec(v___x_118_);
v___x_121_ = lean_box(0);
v_isShared_122_ = v_isSharedCheck_126_;
goto v_resetjp_120_;
}
v_resetjp_120_:
{
lean_object* v___x_124_; 
if (v_isShared_122_ == 0)
{
v___x_124_ = v___x_121_;
goto v_reusejp_123_;
}
else
{
lean_object* v_reuseFailAlloc_125_; 
v_reuseFailAlloc_125_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_125_, 0, v_a_119_);
v___x_124_ = v_reuseFailAlloc_125_;
goto v_reusejp_123_;
}
v_reusejp_123_:
{
return v___x_124_;
}
}
}
else
{
lean_object* v_a_127_; lean_object* v___x_129_; uint8_t v_isShared_130_; uint8_t v_isSharedCheck_144_; 
v_a_127_ = lean_ctor_get(v___x_118_, 0);
v_isSharedCheck_144_ = !lean_is_exclusive(v___x_118_);
if (v_isSharedCheck_144_ == 0)
{
v___x_129_ = v___x_118_;
v_isShared_130_ = v_isSharedCheck_144_;
goto v_resetjp_128_;
}
else
{
lean_inc(v_a_127_);
lean_dec(v___x_118_);
v___x_129_ = lean_box(0);
v_isShared_130_ = v_isSharedCheck_144_;
goto v_resetjp_128_;
}
v_resetjp_128_:
{
lean_object* v_fst_131_; lean_object* v_snd_132_; lean_object* v___x_134_; uint8_t v_isShared_135_; uint8_t v_isSharedCheck_143_; 
v_fst_131_ = lean_ctor_get(v_a_127_, 0);
v_snd_132_ = lean_ctor_get(v_a_127_, 1);
v_isSharedCheck_143_ = !lean_is_exclusive(v_a_127_);
if (v_isSharedCheck_143_ == 0)
{
v___x_134_ = v_a_127_;
v_isShared_135_ = v_isSharedCheck_143_;
goto v_resetjp_133_;
}
else
{
lean_inc(v_snd_132_);
lean_inc(v_fst_131_);
lean_dec(v_a_127_);
v___x_134_ = lean_box(0);
v_isShared_135_ = v_isSharedCheck_143_;
goto v_resetjp_133_;
}
v_resetjp_133_:
{
lean_object* v___x_136_; lean_object* v___x_138_; 
v___x_136_ = lp_TensorEngine_TensorEngine_Rules_Exp_smul(v_fst_131_, v_size_75_);
if (v_isShared_135_ == 0)
{
lean_ctor_set(v___x_134_, 0, v___x_136_);
v___x_138_ = v___x_134_;
goto v_reusejp_137_;
}
else
{
lean_object* v_reuseFailAlloc_142_; 
v_reuseFailAlloc_142_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_142_, 0, v___x_136_);
lean_ctor_set(v_reuseFailAlloc_142_, 1, v_snd_132_);
v___x_138_ = v_reuseFailAlloc_142_;
goto v_reusejp_137_;
}
v_reusejp_137_:
{
lean_object* v___x_140_; 
if (v_isShared_130_ == 0)
{
lean_ctor_set(v___x_129_, 0, v___x_138_);
v___x_140_ = v___x_129_;
goto v_reusejp_139_;
}
else
{
lean_object* v_reuseFailAlloc_141_; 
v_reuseFailAlloc_141_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_141_, 0, v___x_138_);
v___x_140_ = v_reuseFailAlloc_141_;
goto v_reusejp_139_;
}
v_reusejp_139_:
{
return v___x_140_;
}
}
}
}
}
}
v___jp_89_:
{
lean_object* v___x_92_; uint8_t v___x_93_; 
v___x_92_ = lean_box(0);
lean_inc(v_effective_90_);
v___x_93_ = lp_TensorEngine_TensorEngine_Rules_Exp_le(v___x_92_, v_effective_90_);
if (v___x_93_ == 0)
{
lean_dec_ref(v___y_91_);
lean_dec(v_effective_90_);
goto v___jp_79_;
}
else
{
if (v___x_88_ == 0)
{
lean_object* v___x_94_; lean_object* v___x_95_; 
lean_dec_ref(v_how_76_);
v___x_94_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_94_, 0, v_effective_90_);
lean_ctor_set(v___x_94_, 1, v___y_91_);
v___x_95_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_95_, 0, v___x_94_);
return v___x_95_;
}
else
{
lean_dec_ref(v___y_91_);
lean_dec(v_effective_90_);
goto v___jp_79_;
}
}
}
}
else
{
lean_object* v___x_145_; lean_object* v___x_146_; lean_object* v___x_147_; 
lean_dec(v_dilutedBy_77_);
lean_dec_ref(v_how_76_);
v___x_145_ = lp_TensorEngine_TensorEngine_Rules_Claims_EQUICORRELATED__SUM;
v___x_146_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__8));
v___x_147_ = lp_TensorEngine_TensorEngine_Rules_Claim_value(v___x_145_, v___x_146_, v_a_78_);
if (lean_obj_tag(v___x_147_) == 0)
{
lean_object* v_a_148_; lean_object* v___x_150_; uint8_t v_isShared_151_; uint8_t v_isSharedCheck_155_; 
lean_dec(v_size_75_);
v_a_148_ = lean_ctor_get(v___x_147_, 0);
v_isSharedCheck_155_ = !lean_is_exclusive(v___x_147_);
if (v_isSharedCheck_155_ == 0)
{
v___x_150_ = v___x_147_;
v_isShared_151_ = v_isSharedCheck_155_;
goto v_resetjp_149_;
}
else
{
lean_inc(v_a_148_);
lean_dec(v___x_147_);
v___x_150_ = lean_box(0);
v_isShared_151_ = v_isSharedCheck_155_;
goto v_resetjp_149_;
}
v_resetjp_149_:
{
lean_object* v___x_153_; 
if (v_isShared_151_ == 0)
{
v___x_153_ = v___x_150_;
goto v_reusejp_152_;
}
else
{
lean_object* v_reuseFailAlloc_154_; 
v_reuseFailAlloc_154_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_154_, 0, v_a_148_);
v___x_153_ = v_reuseFailAlloc_154_;
goto v_reusejp_152_;
}
v_reusejp_152_:
{
return v___x_153_;
}
}
}
else
{
lean_object* v_a_156_; lean_object* v___x_158_; uint8_t v_isShared_159_; uint8_t v_isSharedCheck_173_; 
v_a_156_ = lean_ctor_get(v___x_147_, 0);
v_isSharedCheck_173_ = !lean_is_exclusive(v___x_147_);
if (v_isSharedCheck_173_ == 0)
{
v___x_158_ = v___x_147_;
v_isShared_159_ = v_isSharedCheck_173_;
goto v_resetjp_157_;
}
else
{
lean_inc(v_a_156_);
lean_dec(v___x_147_);
v___x_158_ = lean_box(0);
v_isShared_159_ = v_isSharedCheck_173_;
goto v_resetjp_157_;
}
v_resetjp_157_:
{
lean_object* v_fst_160_; lean_object* v_snd_161_; lean_object* v___x_163_; uint8_t v_isShared_164_; uint8_t v_isSharedCheck_172_; 
v_fst_160_ = lean_ctor_get(v_a_156_, 0);
v_snd_161_ = lean_ctor_get(v_a_156_, 1);
v_isSharedCheck_172_ = !lean_is_exclusive(v_a_156_);
if (v_isSharedCheck_172_ == 0)
{
v___x_163_ = v_a_156_;
v_isShared_164_ = v_isSharedCheck_172_;
goto v_resetjp_162_;
}
else
{
lean_inc(v_snd_161_);
lean_inc(v_fst_160_);
lean_dec(v_a_156_);
v___x_163_ = lean_box(0);
v_isShared_164_ = v_isSharedCheck_172_;
goto v_resetjp_162_;
}
v_resetjp_162_:
{
lean_object* v___x_165_; lean_object* v___x_167_; 
v___x_165_ = lp_TensorEngine_TensorEngine_Rules_Exp_smul(v_fst_160_, v_size_75_);
if (v_isShared_164_ == 0)
{
lean_ctor_set(v___x_163_, 0, v___x_165_);
v___x_167_ = v___x_163_;
goto v_reusejp_166_;
}
else
{
lean_object* v_reuseFailAlloc_171_; 
v_reuseFailAlloc_171_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_171_, 0, v___x_165_);
lean_ctor_set(v_reuseFailAlloc_171_, 1, v_snd_161_);
v___x_167_ = v_reuseFailAlloc_171_;
goto v_reusejp_166_;
}
v_reusejp_166_:
{
lean_object* v___x_169_; 
if (v_isShared_159_ == 0)
{
lean_ctor_set(v___x_158_, 0, v___x_167_);
v___x_169_ = v___x_158_;
goto v_reusejp_168_;
}
else
{
lean_object* v_reuseFailAlloc_170_; 
v_reuseFailAlloc_170_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_170_, 0, v___x_167_);
v___x_169_ = v_reuseFailAlloc_170_;
goto v_reusejp_168_;
}
v_reusejp_168_:
{
return v___x_169_;
}
}
}
}
}
}
v___jp_79_:
{
lean_object* v___x_80_; lean_object* v___x_81_; lean_object* v___x_82_; lean_object* v___x_83_; lean_object* v___x_84_; 
v___x_80_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__0));
v___x_81_ = lean_string_append(v___x_80_, v_how_76_);
lean_dec_ref(v_how_76_);
v___x_82_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__1));
v___x_83_ = lean_string_append(v___x_81_, v___x_82_);
v___x_84_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_84_, 0, v___x_83_);
return v___x_84_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_sumGains(lean_object* v_size_175_, lean_object* v_how_176_, lean_object* v_dilutedBy_177_, lean_object* v_a_178_){
_start:
{
lean_object* v___x_179_; 
lean_inc(v_size_175_);
v___x_179_ = lp_TensorEngine_TensorEngine_Rules_effectiveCount(v_size_175_, v_how_176_, v_dilutedBy_177_, v_a_178_);
if (lean_obj_tag(v___x_179_) == 0)
{
lean_object* v_a_180_; lean_object* v___x_182_; uint8_t v_isShared_183_; uint8_t v_isSharedCheck_187_; 
lean_dec(v_size_175_);
v_a_180_ = lean_ctor_get(v___x_179_, 0);
v_isSharedCheck_187_ = !lean_is_exclusive(v___x_179_);
if (v_isSharedCheck_187_ == 0)
{
v___x_182_ = v___x_179_;
v_isShared_183_ = v_isSharedCheck_187_;
goto v_resetjp_181_;
}
else
{
lean_inc(v_a_180_);
lean_dec(v___x_179_);
v___x_182_ = lean_box(0);
v_isShared_183_ = v_isSharedCheck_187_;
goto v_resetjp_181_;
}
v_resetjp_181_:
{
lean_object* v___x_185_; 
if (v_isShared_183_ == 0)
{
v___x_185_ = v___x_182_;
goto v_reusejp_184_;
}
else
{
lean_object* v_reuseFailAlloc_186_; 
v_reuseFailAlloc_186_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_186_, 0, v_a_180_);
v___x_185_ = v_reuseFailAlloc_186_;
goto v_reusejp_184_;
}
v_reusejp_184_:
{
return v___x_185_;
}
}
}
else
{
lean_object* v_a_188_; lean_object* v_fst_189_; lean_object* v_snd_190_; lean_object* v___x_192_; uint8_t v_isShared_193_; uint8_t v_isSharedCheck_223_; 
v_a_188_ = lean_ctor_get(v___x_179_, 0);
lean_inc(v_a_188_);
lean_dec_ref_known(v___x_179_, 1);
v_fst_189_ = lean_ctor_get(v_a_188_, 0);
v_snd_190_ = lean_ctor_get(v_a_188_, 1);
v_isSharedCheck_223_ = !lean_is_exclusive(v_a_188_);
if (v_isSharedCheck_223_ == 0)
{
v___x_192_ = v_a_188_;
v_isShared_193_ = v_isSharedCheck_223_;
goto v_resetjp_191_;
}
else
{
lean_inc(v_snd_190_);
lean_inc(v_fst_189_);
lean_dec(v_a_188_);
v___x_192_ = lean_box(0);
v_isShared_193_ = v_isSharedCheck_223_;
goto v_resetjp_191_;
}
v_resetjp_191_:
{
lean_object* v___x_194_; lean_object* v___x_195_; lean_object* v___x_197_; 
v___x_194_ = lp_TensorEngine_TensorEngine_Rules_Claims_EQUICORRELATED__SUM;
v___x_195_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_initGain___closed__0));
if (v_isShared_193_ == 0)
{
lean_ctor_set(v___x_192_, 1, v_size_175_);
lean_ctor_set(v___x_192_, 0, v___x_195_);
v___x_197_ = v___x_192_;
goto v_reusejp_196_;
}
else
{
lean_object* v_reuseFailAlloc_222_; 
v_reuseFailAlloc_222_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_222_, 0, v___x_195_);
lean_ctor_set(v_reuseFailAlloc_222_, 1, v_size_175_);
v___x_197_ = v_reuseFailAlloc_222_;
goto v_reusejp_196_;
}
v_reusejp_196_:
{
lean_object* v___x_198_; lean_object* v___x_199_; lean_object* v___x_200_; lean_object* v___x_201_; lean_object* v___x_202_; lean_object* v___x_203_; 
v___x_198_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_sumGains___closed__0));
v___x_199_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_199_, 0, v___x_198_);
lean_ctor_set(v___x_199_, 1, v_fst_189_);
v___x_200_ = lean_box(0);
v___x_201_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_201_, 0, v___x_199_);
lean_ctor_set(v___x_201_, 1, v___x_200_);
v___x_202_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_202_, 0, v___x_197_);
lean_ctor_set(v___x_202_, 1, v___x_201_);
v___x_203_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_194_, v___x_202_, v_snd_190_);
lean_dec_ref_known(v___x_202_, 2);
if (lean_obj_tag(v___x_203_) == 0)
{
return v___x_203_;
}
else
{
lean_object* v_a_204_; lean_object* v___x_206_; uint8_t v_isShared_207_; uint8_t v_isSharedCheck_221_; 
v_a_204_ = lean_ctor_get(v___x_203_, 0);
v_isSharedCheck_221_ = !lean_is_exclusive(v___x_203_);
if (v_isSharedCheck_221_ == 0)
{
v___x_206_ = v___x_203_;
v_isShared_207_ = v_isSharedCheck_221_;
goto v_resetjp_205_;
}
else
{
lean_inc(v_a_204_);
lean_dec(v___x_203_);
v___x_206_ = lean_box(0);
v_isShared_207_ = v_isSharedCheck_221_;
goto v_resetjp_205_;
}
v_resetjp_205_:
{
lean_object* v_fst_208_; lean_object* v_snd_209_; lean_object* v___x_211_; uint8_t v_isShared_212_; uint8_t v_isSharedCheck_220_; 
v_fst_208_ = lean_ctor_get(v_a_204_, 0);
v_snd_209_ = lean_ctor_get(v_a_204_, 1);
v_isSharedCheck_220_ = !lean_is_exclusive(v_a_204_);
if (v_isSharedCheck_220_ == 0)
{
v___x_211_ = v_a_204_;
v_isShared_212_ = v_isSharedCheck_220_;
goto v_resetjp_210_;
}
else
{
lean_inc(v_snd_209_);
lean_inc(v_fst_208_);
lean_dec(v_a_204_);
v___x_211_ = lean_box(0);
v_isShared_212_ = v_isSharedCheck_220_;
goto v_resetjp_210_;
}
v_resetjp_210_:
{
lean_object* v___x_213_; lean_object* v___x_215_; 
v___x_213_ = lp_TensorEngine_TensorEngine_Rules_prune(v_fst_208_);
if (v_isShared_212_ == 0)
{
lean_ctor_set(v___x_211_, 0, v___x_213_);
v___x_215_ = v___x_211_;
goto v_reusejp_214_;
}
else
{
lean_object* v_reuseFailAlloc_219_; 
v_reuseFailAlloc_219_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_219_, 0, v___x_213_);
lean_ctor_set(v_reuseFailAlloc_219_, 1, v_snd_209_);
v___x_215_ = v_reuseFailAlloc_219_;
goto v_reusejp_214_;
}
v_reusejp_214_:
{
lean_object* v___x_217_; 
if (v_isShared_207_ == 0)
{
lean_ctor_set(v___x_206_, 0, v___x_215_);
v___x_217_ = v___x_206_;
goto v_reusejp_216_;
}
else
{
lean_object* v_reuseFailAlloc_218_; 
v_reuseFailAlloc_218_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_218_, 0, v___x_215_);
v___x_217_ = v_reuseFailAlloc_218_;
goto v_reusejp_216_;
}
v_reusejp_216_:
{
return v___x_217_;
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_alignedGain(lean_object* v_size_226_, lean_object* v_how_227_, lean_object* v_a_228_){
_start:
{
lean_object* v___x_229_; lean_object* v___x_230_; 
v___x_229_ = lean_box(0);
v___x_230_ = lp_TensorEngine_TensorEngine_Rules_sumGains(v_size_226_, v_how_227_, v___x_229_, v_a_228_);
if (lean_obj_tag(v___x_230_) == 0)
{
lean_object* v_a_231_; lean_object* v___x_233_; uint8_t v_isShared_234_; uint8_t v_isSharedCheck_238_; 
v_a_231_ = lean_ctor_get(v___x_230_, 0);
v_isSharedCheck_238_ = !lean_is_exclusive(v___x_230_);
if (v_isSharedCheck_238_ == 0)
{
v___x_233_ = v___x_230_;
v_isShared_234_ = v_isSharedCheck_238_;
goto v_resetjp_232_;
}
else
{
lean_inc(v_a_231_);
lean_dec(v___x_230_);
v___x_233_ = lean_box(0);
v_isShared_234_ = v_isSharedCheck_238_;
goto v_resetjp_232_;
}
v_resetjp_232_:
{
lean_object* v___x_236_; 
if (v_isShared_234_ == 0)
{
v___x_236_ = v___x_233_;
goto v_reusejp_235_;
}
else
{
lean_object* v_reuseFailAlloc_237_; 
v_reuseFailAlloc_237_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_237_, 0, v_a_231_);
v___x_236_ = v_reuseFailAlloc_237_;
goto v_reusejp_235_;
}
v_reusejp_235_:
{
return v___x_236_;
}
}
}
else
{
lean_object* v_a_239_; lean_object* v___x_241_; uint8_t v_isShared_242_; uint8_t v_isSharedCheck_265_; 
v_a_239_ = lean_ctor_get(v___x_230_, 0);
v_isSharedCheck_265_ = !lean_is_exclusive(v___x_230_);
if (v_isSharedCheck_265_ == 0)
{
v___x_241_ = v___x_230_;
v_isShared_242_ = v_isSharedCheck_265_;
goto v_resetjp_240_;
}
else
{
lean_inc(v_a_239_);
lean_dec(v___x_230_);
v___x_241_ = lean_box(0);
v_isShared_242_ = v_isSharedCheck_265_;
goto v_resetjp_240_;
}
v_resetjp_240_:
{
lean_object* v_fst_243_; lean_object* v_snd_244_; lean_object* v___x_246_; uint8_t v_isShared_247_; uint8_t v_isSharedCheck_264_; 
v_fst_243_ = lean_ctor_get(v_a_239_, 0);
v_snd_244_ = lean_ctor_get(v_a_239_, 1);
v_isSharedCheck_264_ = !lean_is_exclusive(v_a_239_);
if (v_isSharedCheck_264_ == 0)
{
v___x_246_ = v_a_239_;
v_isShared_247_ = v_isSharedCheck_264_;
goto v_resetjp_245_;
}
else
{
lean_inc(v_snd_244_);
lean_inc(v_fst_243_);
lean_dec(v_a_239_);
v___x_246_ = lean_box(0);
v_isShared_247_ = v_isSharedCheck_264_;
goto v_resetjp_245_;
}
v_resetjp_245_:
{
if (lean_obj_tag(v_fst_243_) == 1)
{
lean_object* v_tail_258_; 
v_tail_258_ = lean_ctor_get(v_fst_243_, 1);
if (lean_obj_tag(v_tail_258_) == 0)
{
lean_object* v_head_259_; lean_object* v___x_261_; 
lean_del_object(v___x_241_);
v_head_259_ = lean_ctor_get(v_fst_243_, 0);
lean_inc(v_head_259_);
lean_dec_ref_known(v_fst_243_, 2);
if (v_isShared_247_ == 0)
{
lean_ctor_set(v___x_246_, 0, v_head_259_);
v___x_261_ = v___x_246_;
goto v_reusejp_260_;
}
else
{
lean_object* v_reuseFailAlloc_263_; 
v_reuseFailAlloc_263_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_263_, 0, v_head_259_);
lean_ctor_set(v_reuseFailAlloc_263_, 1, v_snd_244_);
v___x_261_ = v_reuseFailAlloc_263_;
goto v_reusejp_260_;
}
v_reusejp_260_:
{
lean_object* v___x_262_; 
v___x_262_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_262_, 0, v___x_261_);
return v___x_262_;
}
}
else
{
lean_del_object(v___x_246_);
lean_dec(v_snd_244_);
goto v___jp_248_;
}
}
else
{
lean_del_object(v___x_246_);
lean_dec(v_snd_244_);
goto v___jp_248_;
}
v___jp_248_:
{
lean_object* v___x_249_; lean_object* v___x_250_; lean_object* v___x_251_; lean_object* v___x_252_; lean_object* v___x_253_; lean_object* v___x_254_; lean_object* v___x_256_; 
v___x_249_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_alignedGain___closed__0));
v___x_250_ = l_List_lengthTR___redArg(v_fst_243_);
lean_dec(v_fst_243_);
v___x_251_ = l_Nat_reprFast(v___x_250_);
v___x_252_ = lean_string_append(v___x_249_, v___x_251_);
lean_dec_ref(v___x_251_);
v___x_253_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_alignedGain___closed__1));
v___x_254_ = lean_string_append(v___x_252_, v___x_253_);
if (v_isShared_242_ == 0)
{
lean_ctor_set_tag(v___x_241_, 0);
lean_ctor_set(v___x_241_, 0, v___x_254_);
v___x_256_ = v___x_241_;
goto v_reusejp_255_;
}
else
{
lean_object* v_reuseFailAlloc_257_; 
v_reuseFailAlloc_257_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_257_, 0, v___x_254_);
v___x_256_ = v_reuseFailAlloc_257_;
goto v_reusejp_255_;
}
v_reusejp_255_:
{
return v___x_256_;
}
}
}
}
}
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_updateGains___closed__3(void){
_start:
{
lean_object* v___x_269_; lean_object* v___x_270_; lean_object* v___x_271_; lean_object* v___x_272_; 
v___x_269_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_updateGains___closed__2));
v___x_270_ = lean_unsigned_to_nat(0u);
v___x_271_ = lp_TensorEngine_TensorEngine_Rules_Claims_INDEPENDENT__UPDATE__ACTION;
v___x_272_ = lp_TensorEngine_TensorEngine_Rules_Claim_coef(v___x_271_, v___x_270_, v___x_269_);
return v___x_272_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_updateGains___closed__5(void){
_start:
{
lean_object* v___x_274_; lean_object* v___x_275_; lean_object* v___x_276_; lean_object* v___x_277_; 
v___x_274_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_updateGains___closed__2));
v___x_275_ = lean_unsigned_to_nat(0u);
v___x_276_ = lp_TensorEngine_TensorEngine_Rules_Claims_ALIGNED__UPDATE__ACTION;
v___x_277_ = lp_TensorEngine_TensorEngine_Rules_Claim_coef(v___x_276_, v___x_275_, v___x_274_);
return v___x_277_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_updateGains(lean_object* v_fi_293_, lean_object* v_fo_294_, lean_object* v_how_295_, lean_object* v_positions_296_, lean_object* v_rank_297_, lean_object* v_a_298_){
_start:
{
lean_object* v___x_299_; uint8_t v___x_300_; 
v___x_299_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_updateGains___closed__0));
v___x_300_ = lean_string_dec_eq(v_how_295_, v___x_299_);
if (v___x_300_ == 0)
{
lean_object* v___x_301_; uint8_t v___x_302_; 
lean_dec(v_rank_297_);
lean_dec(v_fo_294_);
v___x_301_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__2));
v___x_302_ = lean_string_dec_eq(v_how_295_, v___x_301_);
if (v___x_302_ == 0)
{
lean_object* v___x_303_; uint8_t v___x_304_; 
v___x_303_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_updateGains___closed__1));
v___x_304_ = lean_string_dec_eq(v_how_295_, v___x_303_);
if (v___x_304_ == 0)
{
lean_object* v___x_305_; uint8_t v___x_306_; 
v___x_305_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__3));
v___x_306_ = lean_string_dec_eq(v_how_295_, v___x_305_);
if (v___x_306_ == 0)
{
lean_object* v___x_307_; 
v___x_307_ = lp_TensorEngine_TensorEngine_Rules_sumGains(v_fi_293_, v_how_295_, v_positions_296_, v_a_298_);
return v___x_307_;
}
else
{
lean_object* v___x_308_; lean_object* v___x_309_; lean_object* v___x_310_; lean_object* v___x_311_; lean_object* v___x_312_; lean_object* v___x_313_; 
lean_dec(v_positions_296_);
lean_dec_ref(v_how_295_);
v___x_308_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_updateGains___closed__3, &lp_TensorEngine_TensorEngine_Rules_updateGains___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_updateGains___closed__3);
v___x_309_ = lp_TensorEngine_TensorEngine_Rules_Exp_smul(v___x_308_, v_fi_293_);
v___x_310_ = lean_box(0);
v___x_311_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_311_, 0, v___x_309_);
lean_ctor_set(v___x_311_, 1, v___x_310_);
v___x_312_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_312_, 0, v___x_311_);
lean_ctor_set(v___x_312_, 1, v_a_298_);
v___x_313_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_313_, 0, v___x_312_);
return v___x_313_;
}
}
else
{
lean_object* v___x_314_; lean_object* v___x_315_; lean_object* v___x_316_; lean_object* v___x_317_; lean_object* v___x_318_; lean_object* v___x_319_; lean_object* v___x_320_; lean_object* v___x_321_; lean_object* v___x_322_; 
lean_dec_ref(v_how_295_);
v___x_314_ = lp_TensorEngine_TensorEngine_Rules_Claims_SIGN__UPDATE__COHERENCE;
v___x_315_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_updateGains___closed__2));
v___x_316_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_316_, 0, v___x_315_);
lean_ctor_set(v___x_316_, 1, v_fi_293_);
v___x_317_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_updateGains___closed__4));
v___x_318_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_318_, 0, v___x_317_);
lean_ctor_set(v___x_318_, 1, v_positions_296_);
v___x_319_ = lean_box(0);
v___x_320_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_320_, 0, v___x_318_);
lean_ctor_set(v___x_320_, 1, v___x_319_);
v___x_321_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_321_, 0, v___x_316_);
lean_ctor_set(v___x_321_, 1, v___x_320_);
v___x_322_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_314_, v___x_321_, v_a_298_);
lean_dec_ref_known(v___x_321_, 2);
if (lean_obj_tag(v___x_322_) == 0)
{
return v___x_322_;
}
else
{
lean_object* v_a_323_; lean_object* v___x_325_; uint8_t v_isShared_326_; uint8_t v_isSharedCheck_340_; 
v_a_323_ = lean_ctor_get(v___x_322_, 0);
v_isSharedCheck_340_ = !lean_is_exclusive(v___x_322_);
if (v_isSharedCheck_340_ == 0)
{
v___x_325_ = v___x_322_;
v_isShared_326_ = v_isSharedCheck_340_;
goto v_resetjp_324_;
}
else
{
lean_inc(v_a_323_);
lean_dec(v___x_322_);
v___x_325_ = lean_box(0);
v_isShared_326_ = v_isSharedCheck_340_;
goto v_resetjp_324_;
}
v_resetjp_324_:
{
lean_object* v_fst_327_; lean_object* v_snd_328_; lean_object* v___x_330_; uint8_t v_isShared_331_; uint8_t v_isSharedCheck_339_; 
v_fst_327_ = lean_ctor_get(v_a_323_, 0);
v_snd_328_ = lean_ctor_get(v_a_323_, 1);
v_isSharedCheck_339_ = !lean_is_exclusive(v_a_323_);
if (v_isSharedCheck_339_ == 0)
{
v___x_330_ = v_a_323_;
v_isShared_331_ = v_isSharedCheck_339_;
goto v_resetjp_329_;
}
else
{
lean_inc(v_snd_328_);
lean_inc(v_fst_327_);
lean_dec(v_a_323_);
v___x_330_ = lean_box(0);
v_isShared_331_ = v_isSharedCheck_339_;
goto v_resetjp_329_;
}
v_resetjp_329_:
{
lean_object* v___x_332_; lean_object* v___x_334_; 
v___x_332_ = lp_TensorEngine_TensorEngine_Rules_prune(v_fst_327_);
if (v_isShared_331_ == 0)
{
lean_ctor_set(v___x_330_, 0, v___x_332_);
v___x_334_ = v___x_330_;
goto v_reusejp_333_;
}
else
{
lean_object* v_reuseFailAlloc_338_; 
v_reuseFailAlloc_338_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_338_, 0, v___x_332_);
lean_ctor_set(v_reuseFailAlloc_338_, 1, v_snd_328_);
v___x_334_ = v_reuseFailAlloc_338_;
goto v_reusejp_333_;
}
v_reusejp_333_:
{
lean_object* v___x_336_; 
if (v_isShared_326_ == 0)
{
lean_ctor_set(v___x_325_, 0, v___x_334_);
v___x_336_ = v___x_325_;
goto v_reusejp_335_;
}
else
{
lean_object* v_reuseFailAlloc_337_; 
v_reuseFailAlloc_337_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_337_, 0, v___x_334_);
v___x_336_ = v_reuseFailAlloc_337_;
goto v_reusejp_335_;
}
v_reusejp_335_:
{
return v___x_336_;
}
}
}
}
}
}
}
else
{
lean_object* v___x_341_; lean_object* v___x_342_; lean_object* v___x_343_; lean_object* v___x_344_; lean_object* v___x_345_; lean_object* v___x_346_; 
lean_dec(v_positions_296_);
lean_dec_ref(v_how_295_);
v___x_341_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_updateGains___closed__5, &lp_TensorEngine_TensorEngine_Rules_updateGains___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_updateGains___closed__5);
v___x_342_ = lp_TensorEngine_TensorEngine_Rules_Exp_smul(v___x_341_, v_fi_293_);
v___x_343_ = lean_box(0);
v___x_344_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_344_, 0, v___x_342_);
lean_ctor_set(v___x_344_, 1, v___x_343_);
v___x_345_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_345_, 0, v___x_344_);
lean_ctor_set(v___x_345_, 1, v_a_298_);
v___x_346_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_346_, 0, v___x_345_);
return v___x_346_;
}
}
else
{
lean_object* v___x_347_; lean_object* v___x_348_; lean_object* v___x_349_; lean_object* v___x_350_; lean_object* v___x_351_; lean_object* v___x_352_; lean_object* v___x_353_; lean_object* v___x_354_; lean_object* v___x_355_; lean_object* v___x_356_; lean_object* v___x_357_; lean_object* v___x_358_; lean_object* v___x_359_; lean_object* v___x_360_; lean_object* v___x_361_; lean_object* v___x_362_; lean_object* v___x_363_; 
lean_dec(v_positions_296_);
lean_dec_ref(v_how_295_);
v___x_347_ = lp_TensorEngine_TensorEngine_Rules_Claims_FLAT__UPDATE__ACTION;
v___x_348_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_updateGains___closed__8));
v___x_349_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_updateGains___closed__2));
lean_inc(v_fi_293_);
v___x_350_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_350_, 0, v_fi_293_);
v___x_351_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_351_, 0, v___x_349_);
lean_ctor_set(v___x_351_, 1, v___x_350_);
v___x_352_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_updateGains___closed__9));
v___x_353_ = lp_TensorEngine_TensorEngine_Rules_Exp_min(v_fi_293_, v_fo_294_);
v___x_354_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_354_, 0, v___x_353_);
v___x_355_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_355_, 0, v___x_352_);
lean_ctor_set(v___x_355_, 1, v___x_354_);
v___x_356_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_updateGains___closed__10));
v___x_357_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_357_, 0, v___x_356_);
lean_ctor_set(v___x_357_, 1, v_rank_297_);
v___x_358_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_updateGains___closed__13));
v___x_359_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_359_, 0, v___x_357_);
lean_ctor_set(v___x_359_, 1, v___x_358_);
v___x_360_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_360_, 0, v___x_355_);
lean_ctor_set(v___x_360_, 1, v___x_359_);
v___x_361_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_361_, 0, v___x_351_);
lean_ctor_set(v___x_361_, 1, v___x_360_);
v___x_362_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_362_, 0, v___x_348_);
lean_ctor_set(v___x_362_, 1, v___x_361_);
v___x_363_ = lp_TensorEngine_TensorEngine_Rules_Claim_present(v___x_347_, v___x_362_, v_a_298_);
if (lean_obj_tag(v___x_363_) == 0)
{
return v___x_363_;
}
else
{
lean_object* v_a_364_; lean_object* v___x_366_; uint8_t v_isShared_367_; uint8_t v_isSharedCheck_381_; 
v_a_364_ = lean_ctor_get(v___x_363_, 0);
v_isSharedCheck_381_ = !lean_is_exclusive(v___x_363_);
if (v_isSharedCheck_381_ == 0)
{
v___x_366_ = v___x_363_;
v_isShared_367_ = v_isSharedCheck_381_;
goto v_resetjp_365_;
}
else
{
lean_inc(v_a_364_);
lean_dec(v___x_363_);
v___x_366_ = lean_box(0);
v_isShared_367_ = v_isSharedCheck_381_;
goto v_resetjp_365_;
}
v_resetjp_365_:
{
lean_object* v_fst_368_; lean_object* v_snd_369_; lean_object* v___x_371_; uint8_t v_isShared_372_; uint8_t v_isSharedCheck_380_; 
v_fst_368_ = lean_ctor_get(v_a_364_, 0);
v_snd_369_ = lean_ctor_get(v_a_364_, 1);
v_isSharedCheck_380_ = !lean_is_exclusive(v_a_364_);
if (v_isSharedCheck_380_ == 0)
{
v___x_371_ = v_a_364_;
v_isShared_372_ = v_isSharedCheck_380_;
goto v_resetjp_370_;
}
else
{
lean_inc(v_snd_369_);
lean_inc(v_fst_368_);
lean_dec(v_a_364_);
v___x_371_ = lean_box(0);
v_isShared_372_ = v_isSharedCheck_380_;
goto v_resetjp_370_;
}
v_resetjp_370_:
{
lean_object* v___x_373_; lean_object* v___x_375_; 
v___x_373_ = lp_TensorEngine_TensorEngine_Rules_prune(v_fst_368_);
if (v_isShared_372_ == 0)
{
lean_ctor_set(v___x_371_, 0, v___x_373_);
v___x_375_ = v___x_371_;
goto v_reusejp_374_;
}
else
{
lean_object* v_reuseFailAlloc_379_; 
v_reuseFailAlloc_379_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_379_, 0, v___x_373_);
lean_ctor_set(v_reuseFailAlloc_379_, 1, v_snd_369_);
v___x_375_ = v_reuseFailAlloc_379_;
goto v_reusejp_374_;
}
v_reusejp_374_:
{
lean_object* v___x_377_; 
if (v_isShared_367_ == 0)
{
lean_ctor_set(v___x_366_, 0, v___x_375_);
v___x_377_ = v___x_366_;
goto v_reusejp_376_;
}
else
{
lean_object* v_reuseFailAlloc_378_; 
v_reuseFailAlloc_378_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_378_, 0, v___x_375_);
v___x_377_ = v_reuseFailAlloc_378_;
goto v_reusejp_376_;
}
v_reusejp_376_:
{
return v___x_377_;
}
}
}
}
}
}
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__0(void){
_start:
{
lean_object* v___x_382_; lean_object* v___x_383_; lean_object* v___x_384_; lean_object* v___x_385_; 
v___x_382_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_updateGains___closed__2));
v___x_383_ = lean_unsigned_to_nat(0u);
v___x_384_ = lp_TensorEngine_TensorEngine_Rules_Claims_LINEAR__INIT__FORWARD;
v___x_385_ = lp_TensorEngine_TensorEngine_Rules_Claim_coef(v___x_384_, v___x_383_, v___x_382_);
return v___x_385_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_propagationGain(lean_object* v_fi_400_, lean_object* v_fo_401_, lean_object* v_share_402_, lean_object* v_a_403_){
_start:
{
if (lean_obj_tag(v_share_402_) == 0)
{
lean_object* v___x_404_; lean_object* v___x_405_; lean_object* v___x_406_; lean_object* v___x_407_; 
lean_dec(v_fo_401_);
v___x_404_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__0, &lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__0);
v___x_405_ = lp_TensorEngine_TensorEngine_Rules_Exp_smul(v___x_404_, v_fi_400_);
v___x_406_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_406_, 0, v___x_405_);
lean_ctor_set(v___x_406_, 1, v_a_403_);
v___x_407_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_407_, 0, v___x_406_);
return v___x_407_;
}
else
{
lean_object* v_val_408_; lean_object* v___x_409_; lean_object* v___x_410_; lean_object* v___x_411_; lean_object* v___x_412_; lean_object* v___x_413_; lean_object* v___x_414_; lean_object* v___x_415_; lean_object* v___x_416_; lean_object* v___x_417_; lean_object* v___x_418_; lean_object* v___x_419_; lean_object* v___x_420_; lean_object* v___x_421_; lean_object* v___x_422_; lean_object* v___x_423_; lean_object* v___x_424_; lean_object* v___x_425_; lean_object* v___x_426_; 
v_val_408_ = lean_ctor_get(v_share_402_, 0);
v___x_409_ = lp_TensorEngine_TensorEngine_Rules_Claims_PROPAGATION__SPLIT;
v___x_410_ = lean_box(0);
v___x_411_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__2));
v___x_412_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_updateGains___closed__2));
v___x_413_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_413_, 0, v___x_412_);
lean_ctor_set(v___x_413_, 1, v_fi_400_);
v___x_414_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__3));
v___x_415_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_415_, 0, v___x_414_);
lean_ctor_set(v___x_415_, 1, v_fo_401_);
v___x_416_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__5));
v___x_417_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__7));
v___x_418_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_propagationGain___closed__8));
lean_inc(v_val_408_);
v___x_419_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_419_, 0, v___x_418_);
lean_ctor_set(v___x_419_, 1, v_val_408_);
v___x_420_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_420_, 0, v___x_419_);
lean_ctor_set(v___x_420_, 1, v___x_410_);
v___x_421_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_421_, 0, v___x_417_);
lean_ctor_set(v___x_421_, 1, v___x_420_);
v___x_422_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_422_, 0, v___x_416_);
lean_ctor_set(v___x_422_, 1, v___x_421_);
v___x_423_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_423_, 0, v___x_415_);
lean_ctor_set(v___x_423_, 1, v___x_422_);
v___x_424_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_424_, 0, v___x_413_);
lean_ctor_set(v___x_424_, 1, v___x_423_);
v___x_425_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_425_, 0, v___x_411_);
lean_ctor_set(v___x_425_, 1, v___x_424_);
v___x_426_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_409_, v___x_425_, v_a_403_);
lean_dec_ref_known(v___x_425_, 2);
if (lean_obj_tag(v___x_426_) == 0)
{
lean_object* v_a_427_; lean_object* v___x_429_; uint8_t v_isShared_430_; uint8_t v_isSharedCheck_434_; 
v_a_427_ = lean_ctor_get(v___x_426_, 0);
v_isSharedCheck_434_ = !lean_is_exclusive(v___x_426_);
if (v_isSharedCheck_434_ == 0)
{
v___x_429_ = v___x_426_;
v_isShared_430_ = v_isSharedCheck_434_;
goto v_resetjp_428_;
}
else
{
lean_inc(v_a_427_);
lean_dec(v___x_426_);
v___x_429_ = lean_box(0);
v_isShared_430_ = v_isSharedCheck_434_;
goto v_resetjp_428_;
}
v_resetjp_428_:
{
lean_object* v___x_432_; 
if (v_isShared_430_ == 0)
{
v___x_432_ = v___x_429_;
goto v_reusejp_431_;
}
else
{
lean_object* v_reuseFailAlloc_433_; 
v_reuseFailAlloc_433_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_433_, 0, v_a_427_);
v___x_432_ = v_reuseFailAlloc_433_;
goto v_reusejp_431_;
}
v_reusejp_431_:
{
return v___x_432_;
}
}
}
else
{
lean_object* v_a_435_; lean_object* v_fst_436_; lean_object* v_snd_437_; lean_object* v___x_438_; 
v_a_435_ = lean_ctor_get(v___x_426_, 0);
lean_inc(v_a_435_);
lean_dec_ref_known(v___x_426_, 1);
v_fst_436_ = lean_ctor_get(v_a_435_, 0);
lean_inc(v_fst_436_);
v_snd_437_ = lean_ctor_get(v_a_435_, 1);
lean_inc(v_snd_437_);
lean_dec(v_a_435_);
v___x_438_ = lp_TensorEngine_TensorEngine_Rules_maxOf(v_fst_436_, v_snd_437_);
return v___x_438_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_propagationGain___boxed(lean_object* v_fi_439_, lean_object* v_fo_440_, lean_object* v_share_441_, lean_object* v_a_442_){
_start:
{
lean_object* v_res_443_; 
v_res_443_ = lp_TensorEngine_TensorEngine_Rules_propagationGain(v_fi_439_, v_fo_440_, v_share_441_, v_a_442_);
lean_dec(v_share_441_);
return v_res_443_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_memoryGain(lean_object* v_memory_444_, lean_object* v_how_445_){
_start:
{
lean_object* v___x_446_; lean_object* v___y_448_; lean_object* v___x_452_; uint8_t v___x_453_; 
v___x_446_ = lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__READOUT__MOMENT;
v___x_452_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_effectiveCount___closed__2));
v___x_453_ = lean_string_dec_eq(v_how_445_, v___x_452_);
if (v___x_453_ == 0)
{
lean_object* v___x_454_; 
v___x_454_ = lean_unsigned_to_nat(1u);
v___y_448_ = v___x_454_;
goto v___jp_447_;
}
else
{
lean_object* v___x_455_; 
v___x_455_ = lean_unsigned_to_nat(0u);
v___y_448_ = v___x_455_;
goto v___jp_447_;
}
v___jp_447_:
{
lean_object* v___x_449_; lean_object* v___x_450_; lean_object* v___x_451_; 
v___x_449_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_initGain___closed__0));
v___x_450_ = lp_TensorEngine_TensorEngine_Rules_Claim_coef(v___x_446_, v___y_448_, v___x_449_);
v___x_451_ = lp_TensorEngine_TensorEngine_Rules_Exp_smul(v___x_450_, v_memory_444_);
return v___x_451_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_memoryGain___boxed(lean_object* v_memory_456_, lean_object* v_how_457_){
_start:
{
lean_object* v_res_458_; 
v_res_458_ = lp_TensorEngine_TensorEngine_Rules_memoryGain(v_memory_456_, v_how_457_);
lean_dec_ref(v_how_457_);
return v_res_458_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_AlignedUpdateAction(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_DeltaRuleReadoutMoment(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_EquicorrelatedSum(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_FlatUpdateAction(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_IndependentUpdateAction(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_LinearInitForward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_PropagationSplit(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_SignUpdateCoherence(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_SumOfMeanPlusNoise(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Parse(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Rules_Gains(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Rules_Claims_AlignedUpdateAction(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_DeltaRuleReadoutMoment(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_EquicorrelatedSum(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_FlatUpdateAction(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_IndependentUpdateAction(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_LinearInitForward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_PropagationSplit(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_SignUpdateCoherence(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_SumOfMeanPlusNoise(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Parse(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
