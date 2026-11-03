// Lean compiler output
// Module: TensorEngine.Rules.Protocol
// Imports: public import Init public meta import Init public import TensorEngine.Rules.AttnHeadDim public import TensorEngine.Rules.Backward public import TensorEngine.Rules.ExamplesMore public import TensorEngine.Rules.PreNormStack public import TensorEngine.Rules.Sweep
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
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_toStr(lean_object*);
lean_object* lean_string_append(lean_object*, lean_object*);
lean_object* lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_structureOf_spec__0(lean_object*, lean_object*);
uint8_t lean_string_dec_eq(lean_object*, lean_object*);
lean_object* l_String_splitOnAux(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_parseRat(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_normalize(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_prune(lean_object*);
lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_forwardPrim_spec__1(lean_object*, lean_object*);
uint8_t l_List_isEmpty___redArg(lean_object*);
lean_object* l_String_intercalate(lean_object*, lean_object*);
lean_object* l_Nat_reprFast(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_inputVals(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_evaluateStreams(uint8_t, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lean_string_utf8_byte_size(lean_object*);
lean_object* l_String_Slice_toNat_x3f(lean_object*);
lean_object* lean_string_data(lean_object*);
lean_object* lean_string_push(lean_object*, uint32_t);
lean_object* lean_string_to_utf8(lean_object*);
lean_object* l_ByteArray_toList(lean_object*);
lean_object* l_List_appendTR___redArg(lean_object*, lean_object*);
uint8_t lean_uint32_dec_eq(uint32_t, uint32_t);
lean_object* lean_uint32_to_nat(uint32_t);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
uint8_t lean_uint32_dec_le(uint32_t, uint32_t);
lean_object* lean_nat_mul(lean_object*, lean_object*);
uint8_t lean_uint8_of_nat(lean_object*);
lean_object* lean_array_mk(lean_object*);
lean_object* lean_byte_array_mk(lean_object*);
uint8_t lean_string_validate_utf8(lean_object*);
lean_object* lean_string_from_utf8_unchecked(lean_object*);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsHalf(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_ops(lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_ops;
lean_object* l_Nat_cast___at___00Dyadic_toRat_spec__0(lean_object*);
lean_object* l_Rat_neg(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops(lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_opsRank;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_ops;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_ops;
lean_object* lp_TensorEngine_TensorEngine_Rules_eval(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_initGain(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_effectiveCount(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_valueChangeGains(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_propagationGain(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_updateGains(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_sumGains(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_paramActivation(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_backward(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_deltaChannels(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_delta(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_forward(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_parseRatTok___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "bad rational '"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseRatTok___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_parseRatTok___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_parseRatTok___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "'"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseRatTok___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_parseRatTok___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseRatTok(lean_object*);
static const lean_string_object lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_parseMono_spec__0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 20, .m_capacity = 20, .m_length = 19, .m_data = "bad monomial item '"};
static const lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_parseMono_spec__0___closed__0 = (const lean_object*)&lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_parseMono_spec__0___closed__0_value;
static const lean_string_object lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_parseMono_spec__0___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "' in '"};
static const lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_parseMono_spec__0___closed__1 = (const lean_object*)&lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_parseMono_spec__0___closed__1_value;
static const lean_string_object lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_parseMono_spec__0___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = ":"};
static const lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_parseMono_spec__0___closed__2 = (const lean_object*)&lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_parseMono_spec__0___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_parseMono_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_parseMono_spec__0___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_parseMono___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "1"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseMono___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_parseMono___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_parseMono___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = ","};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseMono___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_parseMono___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Protocol_parseMono___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseMono___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_parseMono___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseMono(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseMono___boxed(lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_parseOpt___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "_"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseOpt___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_parseOpt___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Protocol_parseOpt___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseOpt___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_parseOpt___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseOpt(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseOpt___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_parseList_spec__0(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_parseList___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "-"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseList___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_parseList___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_parseList___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = ";"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseList___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_parseList___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Protocol_parseList___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseList___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_parseList___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseList(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseList___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_parseOptList_spec__0(lean_object*, lean_object*);
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Protocol_parseOptList___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseOptList___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_parseOptList___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseOptList(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseOptList___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_lookupField(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_lookupField___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_str(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_str___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_bool___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "0"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_bool___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_bool___closed__0_value;
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_Protocol_bool(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_bool___boxed(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_nat___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "bad natural '"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_nat___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_nat___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_nat___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 1, .m_capacity = 1, .m_length = 0, .m_data = ""};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_nat___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_nat___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_nat(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_nat___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_mono(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_mono___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opt(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opt___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_list(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_list___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_optList(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_optList___boxed(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_parseStructure___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 16, .m_capacity = 16, .m_length = 15, .m_data = "bad structure '"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseStructure___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_parseStructure___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_parseStructure___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = ">"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseStructure___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_parseStructure___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseStructure(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseStructure___boxed(lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_parseRank___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 18, .m_capacity = 18, .m_length = 17, .m_data = "bad update rank '"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseRank___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_parseRank___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseRank(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseRank___boxed(lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_parseBroadcastMean___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 21, .m_capacity = 21, .m_length = 20, .m_data = "bad broadcast mean '"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseBroadcastMean___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_parseBroadcastMean___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseBroadcastMean(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseBroadcastMean___boxed(lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_parseShare___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 24, .m_capacity = 24, .m_length = 23, .m_data = "bad propagation share '"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseShare___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_parseShare___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseShare(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseShare___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_assumptions_spec__3(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_assumptions_spec__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_assumptions_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_assumptions_spec__2(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "ua"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "aligned"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "aa"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "gs"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "training"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__4_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "vi"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "prd"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__7_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "st"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__8_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "pr"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__9_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "|"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__10_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "bm"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__11_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "cc"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__12_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__13_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "dt"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__14_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "ic"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__15_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "uru"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__16 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__16_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "ur"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__17_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___boxed(lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "routed_group"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "pin"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "pout"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "positions"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "uses"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__4_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 17, .m_capacity = 17, .m_length = 16, .m_data = "action_positions"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 26, .m_capacity = 26, .m_length = 25, .m_data = "backward_action_positions"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__6_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "over"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__7_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "keys"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__8_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "size"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__9_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "top"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__10_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "rows"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__11_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "depth"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__12_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "block"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__13_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "summed"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__14_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "targets"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__15_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "kernel"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__16 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__16_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "group"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__17_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "support"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__18_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "support_over"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__19 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__19_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "routed_output"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__20 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__20_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "insizes"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__21 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__21_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "outsize"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__22 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__22_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "key_size"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__23 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__23_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "value_size"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__24 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__24_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "memory"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__25 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__25_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "stream_size"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__26 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__26_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "feature_size"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__27 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__27_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__28_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "defect"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__28 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__28_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "pname"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__29 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__29_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__30_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "kind"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__30 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__30_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__31_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "fn"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__31 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__31_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__32_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "erase"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__32 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__32_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__33_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "scalar_decay"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__33 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__33_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__34_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "stream_axis"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__34 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__34_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__35_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 17, .m_capacity = 17, .m_length = 16, .m_data = "inserts_constant"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__35 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__35_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "transpose"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__36 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__36_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__37_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "norm_kind"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__37 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__37_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__38_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "batched"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__38 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__38_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__39_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "normalized"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__39 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__39_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__40_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "normalize"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__40 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__40_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__41_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "same"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__41 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__41_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__42_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "oname"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__42 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__42_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__43_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "per"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__43 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__43_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__44_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "coordinate"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__44 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__44_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__45_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "selects"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__45 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__45_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__46_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "slots"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__46 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__46_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__47_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 22, .m_capacity = 22, .m_length = 21, .m_data = "bad grouped routing '"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__47 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__47_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___boxed(lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_params___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "p"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_params___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_params___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Protocol_params___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_params___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_params___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_params___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "sigma"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_params___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_params___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_params___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "mu"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_params___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_params___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_params___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "grown"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_params___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_params___closed__4_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_params(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_params___boxed(lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_context___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "deviation_axis"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_context___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_context___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_context___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "factor"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_context___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_context___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_context___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "exact"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_context___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_context___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_context___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "channel"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_context___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_context___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_context___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "shared"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_context___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_context___closed__4_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_context___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "deviation"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_context___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_context___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Protocol_context___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_context___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_context___closed__6_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_context(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_context___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_showOpt(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Protocol_showOptList_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_showOptList(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Protocol_showEffects_spec__0(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Protocol_showEffects_spec__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "<="};
static const lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Protocol_showEffects_spec__1___closed__0 = (const lean_object*)&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Protocol_showEffects_spec__1___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Protocol_showEffects_spec__1(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_showEffects___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "req="};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_showEffects___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_showEffects___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_showEffects___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = " emit="};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_showEffects___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_showEffects___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_showEffects(lean_object*);
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Protocol_runRule___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_runRule___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_runRule___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_runRule___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "error "};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_runRule___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_runRule___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_runRule___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "ok terms="};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_runRule___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_runRule___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_runRule___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = " "};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_runRule___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_runRule___closed__3_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_runRule(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_some_x27(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_hexDigit(uint32_t);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_hexDigit___boxed(lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_pctDecode_go___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 16, .m_capacity = 16, .m_length = 15, .m_data = "bad escape in '"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_pctDecode_go___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_pctDecode_go___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_pctDecode_go(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_pctDecode_go___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_pctDecode___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "bad UTF-8 in '"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_pctDecode___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_pctDecode___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_pctDecode(lean_object*);
static const lean_string_object lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Protocol_parseFields_spec__0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "="};
static const lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Protocol_parseFields_spec__0___closed__0 = (const lean_object*)&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Protocol_parseFields_spec__0___closed__0_value;
static const lean_ctor_object lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Protocol_parseFields_spec__0___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_nat___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_nat___closed__1_value)}};
static const lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Protocol_parseFields_spec__0___closed__1 = (const lean_object*)&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Protocol_parseFields_spec__0___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Protocol_parseFields_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseFields(lean_object*);
static const lean_string_object lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_parseGOp_spec__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 18, .m_capacity = 18, .m_length = 17, .m_data = "bad input index '"};
static const lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_parseGOp_spec__1___closed__0 = (const lean_object*)&lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_parseGOp_spec__1___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_parseGOp_spec__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_filterTR_loop___at___00TensorEngine_Rules_Protocol_parseGOp_spec__0(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_parseGOp___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "stream"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseGOp___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_parseGOp___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_parseGOp___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "in"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseGOp___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_parseGOp___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_parseGOp___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "."};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseGOp___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_parseGOp___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseGOp(lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_showVal___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "~"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_showVal___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_showVal___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_showVal(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Protocol_showStreams_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_showStreams(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_answerSweep_spec__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Protocol_answerSweep_spec__0(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = " vals="};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = " streams="};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "ok iters="};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = " conv="};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "name"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__4_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "strict"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "a rule failed"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__6_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__7_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "cap"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__8_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "bad cap"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__9_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__9_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__10_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "n_in"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__11_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "bad n_in"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__12_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__12_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__13_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "mlp2_relu_adam"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__14_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 16, .m_capacity = 16, .m_length = 15, .m_data = "attn_plain_adam"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__15_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "deep_adam"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__16 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__16_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "mlp2_relu_muon"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__17_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 20, .m_capacity = 20, .m_length = 19, .m_data = "mlp2_relu_muon_rank"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__18_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "ngpt_sphere"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__19 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__19_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "slow_stream"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__20 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__20_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "cat_norm_adam"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__21 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__21_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 19, .m_capacity = 19, .m_length = 18, .m_data = "attn_head_dim_adam"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__22 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__22_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 19, .m_capacity = 19, .m_length = 18, .m_data = "prenorm_stack_adam"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__23 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__23_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 24, .m_capacity = 24, .m_length = 23, .m_data = "prenorm_stack_half_adam"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__24 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__24_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "ops"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__25 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__25_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "independent"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__26 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__26_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__27_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__27;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__28_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__28;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__29_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__29;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__30_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__30;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__31_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__31;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___lam__2(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___lam__1(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___lam__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___lam__3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "forward"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "delta"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "delta_terms"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "backward"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 17, .m_capacity = 17, .m_length = 16, .m_data = "param_activation"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__4_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "sum_gains"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "update_gains"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__6_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 17, .m_capacity = 17, .m_length = 16, .m_data = "propagation_gain"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__7_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 19, .m_capacity = 19, .m_length = 18, .m_data = "value_change_gains"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__8_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 16, .m_capacity = 16, .m_length = 15, .m_data = "effective_count"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__9_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "init_gain"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__10_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "eval_regime"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__11_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "sweep"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__12_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "sweep_builtin"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__13_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "prune"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__14_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 19, .m_capacity = 19, .m_length = 18, .m_data = "unknown function '"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__15_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "terms"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__16 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__16_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "xs"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__17_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__18_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__19 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__19_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "saturates"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__20 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__20_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "diluted"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__21 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__21_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "how"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__22 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__22_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "fi"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__23 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__23_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "fo"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__24 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__24_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "share"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__25 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__25_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "rank"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__26 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__26_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "g"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__27 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__27_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__28_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "dxs_s"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__28 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__28_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "dxs_l"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__29 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__29_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__30_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "dxs_p"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__30 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__30_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__31_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__31 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__31_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__32_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = " req=- emit=-"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__32 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__32_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__33_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "dxs"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__33 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__33_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___boxed(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Protocol_evalLine___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 18, .m_capacity = 18, .m_length = 17, .m_data = "error empty query"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_evalLine___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Protocol_evalLine___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_evalLine(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_evalLine___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseRatTok(lean_object* v_s_3_){
_start:
{
lean_object* v___x_4_; 
lean_inc_ref(v_s_3_);
v___x_4_ = lp_TensorEngine_TensorEngine_Rules_parseRat(v_s_3_);
if (lean_obj_tag(v___x_4_) == 0)
{
lean_object* v___x_5_; lean_object* v___x_6_; lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___x_9_; 
v___x_5_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseRatTok___closed__0));
v___x_6_ = lean_string_append(v___x_5_, v_s_3_);
lean_dec_ref(v_s_3_);
v___x_7_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseRatTok___closed__1));
v___x_8_ = lean_string_append(v___x_6_, v___x_7_);
v___x_9_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_9_, 0, v___x_8_);
return v___x_9_;
}
else
{
lean_object* v_val_10_; lean_object* v___x_12_; uint8_t v_isShared_13_; uint8_t v_isSharedCheck_17_; 
lean_dec_ref(v_s_3_);
v_val_10_ = lean_ctor_get(v___x_4_, 0);
v_isSharedCheck_17_ = !lean_is_exclusive(v___x_4_);
if (v_isSharedCheck_17_ == 0)
{
v___x_12_ = v___x_4_;
v_isShared_13_ = v_isSharedCheck_17_;
goto v_resetjp_11_;
}
else
{
lean_inc(v_val_10_);
lean_dec(v___x_4_);
v___x_12_ = lean_box(0);
v_isShared_13_ = v_isSharedCheck_17_;
goto v_resetjp_11_;
}
v_resetjp_11_:
{
lean_object* v___x_15_; 
if (v_isShared_13_ == 0)
{
v___x_15_ = v___x_12_;
goto v_reusejp_14_;
}
else
{
lean_object* v_reuseFailAlloc_16_; 
v_reuseFailAlloc_16_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_16_, 0, v_val_10_);
v___x_15_ = v_reuseFailAlloc_16_;
goto v_reusejp_14_;
}
v_reusejp_14_:
{
return v___x_15_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_parseMono_spec__0(lean_object* v_s_21_, lean_object* v_x_22_, lean_object* v_x_23_){
_start:
{
if (lean_obj_tag(v_x_22_) == 0)
{
lean_object* v___x_24_; lean_object* v___x_25_; 
v___x_24_ = l_List_reverse___redArg(v_x_23_);
v___x_25_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_25_, 0, v___x_24_);
return v___x_25_;
}
else
{
lean_object* v_head_26_; lean_object* v_tail_27_; lean_object* v___x_37_; lean_object* v___x_38_; lean_object* v___x_39_; lean_object* v___x_40_; 
v_head_26_ = lean_ctor_get(v_x_22_, 0);
v_tail_27_ = lean_ctor_get(v_x_22_, 1);
v___x_37_ = ((lean_object*)(lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_parseMono_spec__0___closed__2));
v___x_38_ = lean_unsigned_to_nat(0u);
v___x_39_ = lean_box(0);
v___x_40_ = l_String_splitOnAux(v_head_26_, v___x_37_, v___x_38_, v___x_38_, v___x_38_, v___x_39_);
if (lean_obj_tag(v___x_40_) == 1)
{
lean_object* v_tail_41_; 
v_tail_41_ = lean_ctor_get(v___x_40_, 1);
lean_inc(v_tail_41_);
if (lean_obj_tag(v_tail_41_) == 1)
{
lean_object* v_tail_42_; 
v_tail_42_ = lean_ctor_get(v_tail_41_, 1);
if (lean_obj_tag(v_tail_42_) == 0)
{
lean_object* v_head_43_; lean_object* v___x_45_; uint8_t v_isShared_46_; uint8_t v_isSharedCheck_70_; 
v_head_43_ = lean_ctor_get(v___x_40_, 0);
v_isSharedCheck_70_ = !lean_is_exclusive(v___x_40_);
if (v_isSharedCheck_70_ == 0)
{
lean_object* v_unused_71_; 
v_unused_71_ = lean_ctor_get(v___x_40_, 1);
lean_dec(v_unused_71_);
v___x_45_ = v___x_40_;
v_isShared_46_ = v_isSharedCheck_70_;
goto v_resetjp_44_;
}
else
{
lean_inc(v_head_43_);
lean_dec(v___x_40_);
v___x_45_ = lean_box(0);
v_isShared_46_ = v_isSharedCheck_70_;
goto v_resetjp_44_;
}
v_resetjp_44_:
{
lean_object* v_head_47_; lean_object* v___x_49_; uint8_t v_isShared_50_; uint8_t v_isSharedCheck_68_; 
v_head_47_ = lean_ctor_get(v_tail_41_, 0);
v_isSharedCheck_68_ = !lean_is_exclusive(v_tail_41_);
if (v_isSharedCheck_68_ == 0)
{
lean_object* v_unused_69_; 
v_unused_69_ = lean_ctor_get(v_tail_41_, 1);
lean_dec(v_unused_69_);
v___x_49_ = v_tail_41_;
v_isShared_50_ = v_isSharedCheck_68_;
goto v_resetjp_48_;
}
else
{
lean_inc(v_head_47_);
lean_dec(v_tail_41_);
v___x_49_ = lean_box(0);
v_isShared_50_ = v_isSharedCheck_68_;
goto v_resetjp_48_;
}
v_resetjp_48_:
{
lean_object* v___x_51_; 
v___x_51_ = lp_TensorEngine_TensorEngine_Rules_Protocol_parseRatTok(v_head_47_);
if (lean_obj_tag(v___x_51_) == 0)
{
lean_object* v_a_52_; lean_object* v___x_54_; uint8_t v_isShared_55_; uint8_t v_isSharedCheck_59_; 
lean_del_object(v___x_49_);
lean_del_object(v___x_45_);
lean_dec(v_head_43_);
lean_dec(v_x_23_);
v_a_52_ = lean_ctor_get(v___x_51_, 0);
v_isSharedCheck_59_ = !lean_is_exclusive(v___x_51_);
if (v_isSharedCheck_59_ == 0)
{
v___x_54_ = v___x_51_;
v_isShared_55_ = v_isSharedCheck_59_;
goto v_resetjp_53_;
}
else
{
lean_inc(v_a_52_);
lean_dec(v___x_51_);
v___x_54_ = lean_box(0);
v_isShared_55_ = v_isSharedCheck_59_;
goto v_resetjp_53_;
}
v_resetjp_53_:
{
lean_object* v___x_57_; 
if (v_isShared_55_ == 0)
{
v___x_57_ = v___x_54_;
goto v_reusejp_56_;
}
else
{
lean_object* v_reuseFailAlloc_58_; 
v_reuseFailAlloc_58_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_58_, 0, v_a_52_);
v___x_57_ = v_reuseFailAlloc_58_;
goto v_reusejp_56_;
}
v_reusejp_56_:
{
return v___x_57_;
}
}
}
else
{
lean_object* v_a_60_; lean_object* v___x_62_; 
v_a_60_ = lean_ctor_get(v___x_51_, 0);
lean_inc(v_a_60_);
lean_dec_ref_known(v___x_51_, 1);
if (v_isShared_46_ == 0)
{
lean_ctor_set_tag(v___x_45_, 0);
lean_ctor_set(v___x_45_, 1, v_a_60_);
v___x_62_ = v___x_45_;
goto v_reusejp_61_;
}
else
{
lean_object* v_reuseFailAlloc_67_; 
v_reuseFailAlloc_67_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_67_, 0, v_head_43_);
lean_ctor_set(v_reuseFailAlloc_67_, 1, v_a_60_);
v___x_62_ = v_reuseFailAlloc_67_;
goto v_reusejp_61_;
}
v_reusejp_61_:
{
lean_object* v___x_64_; 
if (v_isShared_50_ == 0)
{
lean_ctor_set(v___x_49_, 1, v_x_23_);
lean_ctor_set(v___x_49_, 0, v___x_62_);
v___x_64_ = v___x_49_;
goto v_reusejp_63_;
}
else
{
lean_object* v_reuseFailAlloc_66_; 
v_reuseFailAlloc_66_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_66_, 0, v___x_62_);
lean_ctor_set(v_reuseFailAlloc_66_, 1, v_x_23_);
v___x_64_ = v_reuseFailAlloc_66_;
goto v_reusejp_63_;
}
v_reusejp_63_:
{
v_x_22_ = v_tail_27_;
v_x_23_ = v___x_64_;
goto _start;
}
}
}
}
}
}
else
{
lean_dec_ref_known(v_tail_41_, 2);
lean_dec_ref_known(v___x_40_, 2);
lean_dec(v_x_23_);
goto v___jp_28_;
}
}
else
{
lean_dec_ref_known(v___x_40_, 2);
lean_dec(v_tail_41_);
lean_dec(v_x_23_);
goto v___jp_28_;
}
}
else
{
lean_dec(v___x_40_);
lean_dec(v_x_23_);
goto v___jp_28_;
}
v___jp_28_:
{
lean_object* v___x_29_; lean_object* v___x_30_; lean_object* v___x_31_; lean_object* v___x_32_; lean_object* v___x_33_; lean_object* v___x_34_; lean_object* v___x_35_; lean_object* v___x_36_; 
v___x_29_ = ((lean_object*)(lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_parseMono_spec__0___closed__0));
v___x_30_ = lean_string_append(v___x_29_, v_head_26_);
v___x_31_ = ((lean_object*)(lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_parseMono_spec__0___closed__1));
v___x_32_ = lean_string_append(v___x_30_, v___x_31_);
v___x_33_ = lean_string_append(v___x_32_, v_s_21_);
v___x_34_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseRatTok___closed__1));
v___x_35_ = lean_string_append(v___x_33_, v___x_34_);
v___x_36_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_36_, 0, v___x_35_);
return v___x_36_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_parseMono_spec__0___boxed(lean_object* v_s_72_, lean_object* v_x_73_, lean_object* v_x_74_){
_start:
{
lean_object* v_res_75_; 
v_res_75_ = lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_parseMono_spec__0(v_s_72_, v_x_73_, v_x_74_);
lean_dec(v_x_73_);
lean_dec_ref(v_s_72_);
return v_res_75_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseMono(lean_object* v_s_80_){
_start:
{
lean_object* v___x_81_; uint8_t v___x_82_; 
v___x_81_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseMono___closed__0));
v___x_82_ = lean_string_dec_eq(v_s_80_, v___x_81_);
if (v___x_82_ == 0)
{
lean_object* v___x_83_; lean_object* v___x_84_; lean_object* v___x_85_; lean_object* v___x_86_; lean_object* v___x_87_; 
v___x_83_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseMono___closed__1));
v___x_84_ = lean_unsigned_to_nat(0u);
v___x_85_ = lean_box(0);
v___x_86_ = l_String_splitOnAux(v_s_80_, v___x_83_, v___x_84_, v___x_84_, v___x_84_, v___x_85_);
v___x_87_ = lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_parseMono_spec__0(v_s_80_, v___x_86_, v___x_85_);
lean_dec(v___x_86_);
if (lean_obj_tag(v___x_87_) == 0)
{
return v___x_87_;
}
else
{
lean_object* v_a_88_; lean_object* v___x_90_; uint8_t v_isShared_91_; uint8_t v_isSharedCheck_96_; 
v_a_88_ = lean_ctor_get(v___x_87_, 0);
v_isSharedCheck_96_ = !lean_is_exclusive(v___x_87_);
if (v_isSharedCheck_96_ == 0)
{
v___x_90_ = v___x_87_;
v_isShared_91_ = v_isSharedCheck_96_;
goto v_resetjp_89_;
}
else
{
lean_inc(v_a_88_);
lean_dec(v___x_87_);
v___x_90_ = lean_box(0);
v_isShared_91_ = v_isSharedCheck_96_;
goto v_resetjp_89_;
}
v_resetjp_89_:
{
lean_object* v___x_92_; lean_object* v___x_94_; 
v___x_92_ = lp_TensorEngine_TensorEngine_Rules_Exp_normalize(v_a_88_);
if (v_isShared_91_ == 0)
{
lean_ctor_set(v___x_90_, 0, v___x_92_);
v___x_94_ = v___x_90_;
goto v_reusejp_93_;
}
else
{
lean_object* v_reuseFailAlloc_95_; 
v_reuseFailAlloc_95_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_95_, 0, v___x_92_);
v___x_94_ = v_reuseFailAlloc_95_;
goto v_reusejp_93_;
}
v_reusejp_93_:
{
return v___x_94_;
}
}
}
}
else
{
lean_object* v___x_97_; 
v___x_97_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseMono___closed__2));
return v___x_97_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseMono___boxed(lean_object* v_s_98_){
_start:
{
lean_object* v_res_99_; 
v_res_99_ = lp_TensorEngine_TensorEngine_Rules_Protocol_parseMono(v_s_98_);
lean_dec_ref(v_s_98_);
return v_res_99_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseOpt(lean_object* v_s_103_){
_start:
{
lean_object* v___x_104_; uint8_t v___x_105_; 
v___x_104_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseOpt___closed__0));
v___x_105_ = lean_string_dec_eq(v_s_103_, v___x_104_);
if (v___x_105_ == 0)
{
lean_object* v___x_106_; 
v___x_106_ = lp_TensorEngine_TensorEngine_Rules_Protocol_parseMono(v_s_103_);
if (lean_obj_tag(v___x_106_) == 0)
{
lean_object* v_a_107_; lean_object* v___x_109_; uint8_t v_isShared_110_; uint8_t v_isSharedCheck_114_; 
v_a_107_ = lean_ctor_get(v___x_106_, 0);
v_isSharedCheck_114_ = !lean_is_exclusive(v___x_106_);
if (v_isSharedCheck_114_ == 0)
{
v___x_109_ = v___x_106_;
v_isShared_110_ = v_isSharedCheck_114_;
goto v_resetjp_108_;
}
else
{
lean_inc(v_a_107_);
lean_dec(v___x_106_);
v___x_109_ = lean_box(0);
v_isShared_110_ = v_isSharedCheck_114_;
goto v_resetjp_108_;
}
v_resetjp_108_:
{
lean_object* v___x_112_; 
if (v_isShared_110_ == 0)
{
v___x_112_ = v___x_109_;
goto v_reusejp_111_;
}
else
{
lean_object* v_reuseFailAlloc_113_; 
v_reuseFailAlloc_113_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_113_, 0, v_a_107_);
v___x_112_ = v_reuseFailAlloc_113_;
goto v_reusejp_111_;
}
v_reusejp_111_:
{
return v___x_112_;
}
}
}
else
{
lean_object* v_a_115_; lean_object* v___x_117_; uint8_t v_isShared_118_; uint8_t v_isSharedCheck_123_; 
v_a_115_ = lean_ctor_get(v___x_106_, 0);
v_isSharedCheck_123_ = !lean_is_exclusive(v___x_106_);
if (v_isSharedCheck_123_ == 0)
{
v___x_117_ = v___x_106_;
v_isShared_118_ = v_isSharedCheck_123_;
goto v_resetjp_116_;
}
else
{
lean_inc(v_a_115_);
lean_dec(v___x_106_);
v___x_117_ = lean_box(0);
v_isShared_118_ = v_isSharedCheck_123_;
goto v_resetjp_116_;
}
v_resetjp_116_:
{
lean_object* v___x_119_; lean_object* v___x_121_; 
v___x_119_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_119_, 0, v_a_115_);
if (v_isShared_118_ == 0)
{
lean_ctor_set(v___x_117_, 0, v___x_119_);
v___x_121_ = v___x_117_;
goto v_reusejp_120_;
}
else
{
lean_object* v_reuseFailAlloc_122_; 
v_reuseFailAlloc_122_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_122_, 0, v___x_119_);
v___x_121_ = v_reuseFailAlloc_122_;
goto v_reusejp_120_;
}
v_reusejp_120_:
{
return v___x_121_;
}
}
}
}
else
{
lean_object* v___x_124_; 
v___x_124_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseOpt___closed__1));
return v___x_124_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseOpt___boxed(lean_object* v_s_125_){
_start:
{
lean_object* v_res_126_; 
v_res_126_ = lp_TensorEngine_TensorEngine_Rules_Protocol_parseOpt(v_s_125_);
lean_dec_ref(v_s_125_);
return v_res_126_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_parseList_spec__0(lean_object* v_x_127_, lean_object* v_x_128_){
_start:
{
if (lean_obj_tag(v_x_127_) == 0)
{
lean_object* v___x_129_; lean_object* v___x_130_; 
v___x_129_ = l_List_reverse___redArg(v_x_128_);
v___x_130_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_130_, 0, v___x_129_);
return v___x_130_;
}
else
{
lean_object* v_head_131_; lean_object* v_tail_132_; lean_object* v___x_134_; uint8_t v_isShared_135_; uint8_t v_isSharedCheck_150_; 
v_head_131_ = lean_ctor_get(v_x_127_, 0);
v_tail_132_ = lean_ctor_get(v_x_127_, 1);
v_isSharedCheck_150_ = !lean_is_exclusive(v_x_127_);
if (v_isSharedCheck_150_ == 0)
{
v___x_134_ = v_x_127_;
v_isShared_135_ = v_isSharedCheck_150_;
goto v_resetjp_133_;
}
else
{
lean_inc(v_tail_132_);
lean_inc(v_head_131_);
lean_dec(v_x_127_);
v___x_134_ = lean_box(0);
v_isShared_135_ = v_isSharedCheck_150_;
goto v_resetjp_133_;
}
v_resetjp_133_:
{
lean_object* v___x_136_; 
v___x_136_ = lp_TensorEngine_TensorEngine_Rules_Protocol_parseMono(v_head_131_);
lean_dec(v_head_131_);
if (lean_obj_tag(v___x_136_) == 0)
{
lean_object* v_a_137_; lean_object* v___x_139_; uint8_t v_isShared_140_; uint8_t v_isSharedCheck_144_; 
lean_del_object(v___x_134_);
lean_dec(v_tail_132_);
lean_dec(v_x_128_);
v_a_137_ = lean_ctor_get(v___x_136_, 0);
v_isSharedCheck_144_ = !lean_is_exclusive(v___x_136_);
if (v_isSharedCheck_144_ == 0)
{
v___x_139_ = v___x_136_;
v_isShared_140_ = v_isSharedCheck_144_;
goto v_resetjp_138_;
}
else
{
lean_inc(v_a_137_);
lean_dec(v___x_136_);
v___x_139_ = lean_box(0);
v_isShared_140_ = v_isSharedCheck_144_;
goto v_resetjp_138_;
}
v_resetjp_138_:
{
lean_object* v___x_142_; 
if (v_isShared_140_ == 0)
{
v___x_142_ = v___x_139_;
goto v_reusejp_141_;
}
else
{
lean_object* v_reuseFailAlloc_143_; 
v_reuseFailAlloc_143_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_143_, 0, v_a_137_);
v___x_142_ = v_reuseFailAlloc_143_;
goto v_reusejp_141_;
}
v_reusejp_141_:
{
return v___x_142_;
}
}
}
else
{
lean_object* v_a_145_; lean_object* v___x_147_; 
v_a_145_ = lean_ctor_get(v___x_136_, 0);
lean_inc(v_a_145_);
lean_dec_ref_known(v___x_136_, 1);
if (v_isShared_135_ == 0)
{
lean_ctor_set(v___x_134_, 1, v_x_128_);
lean_ctor_set(v___x_134_, 0, v_a_145_);
v___x_147_ = v___x_134_;
goto v_reusejp_146_;
}
else
{
lean_object* v_reuseFailAlloc_149_; 
v_reuseFailAlloc_149_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_149_, 0, v_a_145_);
lean_ctor_set(v_reuseFailAlloc_149_, 1, v_x_128_);
v___x_147_ = v_reuseFailAlloc_149_;
goto v_reusejp_146_;
}
v_reusejp_146_:
{
v_x_127_ = v_tail_132_;
v_x_128_ = v___x_147_;
goto _start;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseList(lean_object* v_s_155_){
_start:
{
lean_object* v___x_156_; uint8_t v___x_157_; 
v___x_156_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseList___closed__0));
v___x_157_ = lean_string_dec_eq(v_s_155_, v___x_156_);
if (v___x_157_ == 0)
{
lean_object* v___x_158_; lean_object* v___x_159_; lean_object* v___x_160_; lean_object* v___x_161_; lean_object* v___x_162_; 
v___x_158_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseList___closed__1));
v___x_159_ = lean_unsigned_to_nat(0u);
v___x_160_ = lean_box(0);
v___x_161_ = l_String_splitOnAux(v_s_155_, v___x_158_, v___x_159_, v___x_159_, v___x_159_, v___x_160_);
v___x_162_ = lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_parseList_spec__0(v___x_161_, v___x_160_);
return v___x_162_;
}
else
{
lean_object* v___x_163_; 
v___x_163_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseList___closed__2));
return v___x_163_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseList___boxed(lean_object* v_s_164_){
_start:
{
lean_object* v_res_165_; 
v_res_165_ = lp_TensorEngine_TensorEngine_Rules_Protocol_parseList(v_s_164_);
lean_dec_ref(v_s_164_);
return v_res_165_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_parseOptList_spec__0(lean_object* v_x_166_, lean_object* v_x_167_){
_start:
{
if (lean_obj_tag(v_x_166_) == 0)
{
lean_object* v___x_168_; lean_object* v___x_169_; 
v___x_168_ = l_List_reverse___redArg(v_x_167_);
v___x_169_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_169_, 0, v___x_168_);
return v___x_169_;
}
else
{
lean_object* v_head_170_; lean_object* v_tail_171_; lean_object* v___x_173_; uint8_t v_isShared_174_; uint8_t v_isSharedCheck_189_; 
v_head_170_ = lean_ctor_get(v_x_166_, 0);
v_tail_171_ = lean_ctor_get(v_x_166_, 1);
v_isSharedCheck_189_ = !lean_is_exclusive(v_x_166_);
if (v_isSharedCheck_189_ == 0)
{
v___x_173_ = v_x_166_;
v_isShared_174_ = v_isSharedCheck_189_;
goto v_resetjp_172_;
}
else
{
lean_inc(v_tail_171_);
lean_inc(v_head_170_);
lean_dec(v_x_166_);
v___x_173_ = lean_box(0);
v_isShared_174_ = v_isSharedCheck_189_;
goto v_resetjp_172_;
}
v_resetjp_172_:
{
lean_object* v___x_175_; 
v___x_175_ = lp_TensorEngine_TensorEngine_Rules_Protocol_parseOpt(v_head_170_);
lean_dec(v_head_170_);
if (lean_obj_tag(v___x_175_) == 0)
{
lean_object* v_a_176_; lean_object* v___x_178_; uint8_t v_isShared_179_; uint8_t v_isSharedCheck_183_; 
lean_del_object(v___x_173_);
lean_dec(v_tail_171_);
lean_dec(v_x_167_);
v_a_176_ = lean_ctor_get(v___x_175_, 0);
v_isSharedCheck_183_ = !lean_is_exclusive(v___x_175_);
if (v_isSharedCheck_183_ == 0)
{
v___x_178_ = v___x_175_;
v_isShared_179_ = v_isSharedCheck_183_;
goto v_resetjp_177_;
}
else
{
lean_inc(v_a_176_);
lean_dec(v___x_175_);
v___x_178_ = lean_box(0);
v_isShared_179_ = v_isSharedCheck_183_;
goto v_resetjp_177_;
}
v_resetjp_177_:
{
lean_object* v___x_181_; 
if (v_isShared_179_ == 0)
{
v___x_181_ = v___x_178_;
goto v_reusejp_180_;
}
else
{
lean_object* v_reuseFailAlloc_182_; 
v_reuseFailAlloc_182_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_182_, 0, v_a_176_);
v___x_181_ = v_reuseFailAlloc_182_;
goto v_reusejp_180_;
}
v_reusejp_180_:
{
return v___x_181_;
}
}
}
else
{
lean_object* v_a_184_; lean_object* v___x_186_; 
v_a_184_ = lean_ctor_get(v___x_175_, 0);
lean_inc(v_a_184_);
lean_dec_ref_known(v___x_175_, 1);
if (v_isShared_174_ == 0)
{
lean_ctor_set(v___x_173_, 1, v_x_167_);
lean_ctor_set(v___x_173_, 0, v_a_184_);
v___x_186_ = v___x_173_;
goto v_reusejp_185_;
}
else
{
lean_object* v_reuseFailAlloc_188_; 
v_reuseFailAlloc_188_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_188_, 0, v_a_184_);
lean_ctor_set(v_reuseFailAlloc_188_, 1, v_x_167_);
v___x_186_ = v_reuseFailAlloc_188_;
goto v_reusejp_185_;
}
v_reusejp_185_:
{
v_x_166_ = v_tail_171_;
v_x_167_ = v___x_186_;
goto _start;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseOptList(lean_object* v_s_192_){
_start:
{
lean_object* v___x_193_; uint8_t v___x_194_; 
v___x_193_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseList___closed__0));
v___x_194_ = lean_string_dec_eq(v_s_192_, v___x_193_);
if (v___x_194_ == 0)
{
lean_object* v___x_195_; lean_object* v___x_196_; lean_object* v___x_197_; lean_object* v___x_198_; lean_object* v___x_199_; 
v___x_195_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseList___closed__1));
v___x_196_ = lean_unsigned_to_nat(0u);
v___x_197_ = lean_box(0);
v___x_198_ = l_String_splitOnAux(v_s_192_, v___x_195_, v___x_196_, v___x_196_, v___x_196_, v___x_197_);
v___x_199_ = lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_parseOptList_spec__0(v___x_198_, v___x_197_);
return v___x_199_;
}
else
{
lean_object* v___x_200_; 
v___x_200_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseOptList___closed__0));
return v___x_200_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseOptList___boxed(lean_object* v_s_201_){
_start:
{
lean_object* v_res_202_; 
v_res_202_ = lp_TensorEngine_TensorEngine_Rules_Protocol_parseOptList(v_s_201_);
lean_dec_ref(v_s_201_);
return v_res_202_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_lookupField(lean_object* v_f_203_, lean_object* v_k_204_){
_start:
{
lean_object* v___x_205_; 
v___x_205_ = lp_TensorEngine_List_find_x3f___at___00TensorEngine_Rules_structureOf_spec__0(v_k_204_, v_f_203_);
if (lean_obj_tag(v___x_205_) == 0)
{
lean_object* v___x_206_; 
v___x_206_ = lean_box(0);
return v___x_206_;
}
else
{
lean_object* v_val_207_; lean_object* v___x_209_; uint8_t v_isShared_210_; uint8_t v_isSharedCheck_215_; 
v_val_207_ = lean_ctor_get(v___x_205_, 0);
v_isSharedCheck_215_ = !lean_is_exclusive(v___x_205_);
if (v_isSharedCheck_215_ == 0)
{
v___x_209_ = v___x_205_;
v_isShared_210_ = v_isSharedCheck_215_;
goto v_resetjp_208_;
}
else
{
lean_inc(v_val_207_);
lean_dec(v___x_205_);
v___x_209_ = lean_box(0);
v_isShared_210_ = v_isSharedCheck_215_;
goto v_resetjp_208_;
}
v_resetjp_208_:
{
lean_object* v_snd_211_; lean_object* v___x_213_; 
v_snd_211_ = lean_ctor_get(v_val_207_, 1);
lean_inc(v_snd_211_);
lean_dec(v_val_207_);
if (v_isShared_210_ == 0)
{
lean_ctor_set(v___x_209_, 0, v_snd_211_);
v___x_213_ = v___x_209_;
goto v_reusejp_212_;
}
else
{
lean_object* v_reuseFailAlloc_214_; 
v_reuseFailAlloc_214_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_214_, 0, v_snd_211_);
v___x_213_ = v_reuseFailAlloc_214_;
goto v_reusejp_212_;
}
v_reusejp_212_:
{
return v___x_213_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_lookupField___boxed(lean_object* v_f_216_, lean_object* v_k_217_){
_start:
{
lean_object* v_res_218_; 
v_res_218_ = lp_TensorEngine_TensorEngine_Rules_Protocol_lookupField(v_f_216_, v_k_217_);
lean_dec_ref(v_k_217_);
lean_dec(v_f_216_);
return v_res_218_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_str(lean_object* v_f_219_, lean_object* v_k_220_, lean_object* v_d_221_){
_start:
{
lean_object* v___x_222_; 
v___x_222_ = lp_TensorEngine_TensorEngine_Rules_Protocol_lookupField(v_f_219_, v_k_220_);
if (lean_obj_tag(v___x_222_) == 0)
{
lean_inc_ref(v_d_221_);
return v_d_221_;
}
else
{
lean_object* v_val_223_; 
v_val_223_ = lean_ctor_get(v___x_222_, 0);
lean_inc(v_val_223_);
lean_dec_ref_known(v___x_222_, 1);
return v_val_223_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_str___boxed(lean_object* v_f_224_, lean_object* v_k_225_, lean_object* v_d_226_){
_start:
{
lean_object* v_res_227_; 
v_res_227_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_224_, v_k_225_, v_d_226_);
lean_dec_ref(v_d_226_);
lean_dec_ref(v_k_225_);
lean_dec(v_f_224_);
return v_res_227_;
}
}
LEAN_EXPORT uint8_t lp_TensorEngine_TensorEngine_Rules_Protocol_bool(lean_object* v_f_229_, lean_object* v_k_230_){
_start:
{
lean_object* v___x_231_; lean_object* v___x_232_; lean_object* v___x_233_; uint8_t v___x_234_; 
v___x_231_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_bool___closed__0));
v___x_232_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_229_, v_k_230_, v___x_231_);
v___x_233_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseMono___closed__0));
v___x_234_ = lean_string_dec_eq(v___x_232_, v___x_233_);
lean_dec_ref(v___x_232_);
return v___x_234_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_bool___boxed(lean_object* v_f_235_, lean_object* v_k_236_){
_start:
{
uint8_t v_res_237_; lean_object* v_r_238_; 
v_res_237_ = lp_TensorEngine_TensorEngine_Rules_Protocol_bool(v_f_235_, v_k_236_);
lean_dec_ref(v_k_236_);
lean_dec(v_f_235_);
v_r_238_ = lean_box(v_res_237_);
return v_r_238_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_nat(lean_object* v_f_241_, lean_object* v_k_242_){
_start:
{
lean_object* v___x_243_; lean_object* v___x_244_; lean_object* v___x_245_; lean_object* v___x_246_; lean_object* v___x_247_; lean_object* v___x_248_; 
v___x_243_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_bool___closed__0));
v___x_244_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_241_, v_k_242_, v___x_243_);
v___x_245_ = lean_unsigned_to_nat(0u);
v___x_246_ = lean_string_utf8_byte_size(v___x_244_);
v___x_247_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_247_, 0, v___x_244_);
lean_ctor_set(v___x_247_, 1, v___x_245_);
lean_ctor_set(v___x_247_, 2, v___x_246_);
v___x_248_ = l_String_Slice_toNat_x3f(v___x_247_);
lean_dec_ref_known(v___x_247_, 3);
if (lean_obj_tag(v___x_248_) == 0)
{
lean_object* v___x_249_; lean_object* v___x_250_; lean_object* v___x_251_; lean_object* v___x_252_; lean_object* v___x_253_; lean_object* v___x_254_; lean_object* v___x_255_; 
v___x_249_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_nat___closed__0));
v___x_250_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_nat___closed__1));
v___x_251_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_241_, v_k_242_, v___x_250_);
v___x_252_ = lean_string_append(v___x_249_, v___x_251_);
lean_dec_ref(v___x_251_);
v___x_253_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseRatTok___closed__1));
v___x_254_ = lean_string_append(v___x_252_, v___x_253_);
v___x_255_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_255_, 0, v___x_254_);
return v___x_255_;
}
else
{
lean_object* v_val_256_; lean_object* v___x_258_; uint8_t v_isShared_259_; uint8_t v_isSharedCheck_263_; 
v_val_256_ = lean_ctor_get(v___x_248_, 0);
v_isSharedCheck_263_ = !lean_is_exclusive(v___x_248_);
if (v_isSharedCheck_263_ == 0)
{
v___x_258_ = v___x_248_;
v_isShared_259_ = v_isSharedCheck_263_;
goto v_resetjp_257_;
}
else
{
lean_inc(v_val_256_);
lean_dec(v___x_248_);
v___x_258_ = lean_box(0);
v_isShared_259_ = v_isSharedCheck_263_;
goto v_resetjp_257_;
}
v_resetjp_257_:
{
lean_object* v___x_261_; 
if (v_isShared_259_ == 0)
{
v___x_261_ = v___x_258_;
goto v_reusejp_260_;
}
else
{
lean_object* v_reuseFailAlloc_262_; 
v_reuseFailAlloc_262_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_262_, 0, v_val_256_);
v___x_261_ = v_reuseFailAlloc_262_;
goto v_reusejp_260_;
}
v_reusejp_260_:
{
return v___x_261_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_nat___boxed(lean_object* v_f_264_, lean_object* v_k_265_){
_start:
{
lean_object* v_res_266_; 
v_res_266_ = lp_TensorEngine_TensorEngine_Rules_Protocol_nat(v_f_264_, v_k_265_);
lean_dec_ref(v_k_265_);
lean_dec(v_f_264_);
return v_res_266_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_mono(lean_object* v_f_267_, lean_object* v_k_268_){
_start:
{
lean_object* v___x_269_; 
v___x_269_ = lp_TensorEngine_TensorEngine_Rules_Protocol_lookupField(v_f_267_, v_k_268_);
if (lean_obj_tag(v___x_269_) == 0)
{
lean_object* v___x_270_; 
v___x_270_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseMono___closed__2));
return v___x_270_;
}
else
{
lean_object* v_val_271_; lean_object* v___x_272_; 
v_val_271_ = lean_ctor_get(v___x_269_, 0);
lean_inc(v_val_271_);
lean_dec_ref_known(v___x_269_, 1);
v___x_272_ = lp_TensorEngine_TensorEngine_Rules_Protocol_parseMono(v_val_271_);
lean_dec(v_val_271_);
return v___x_272_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_mono___boxed(lean_object* v_f_273_, lean_object* v_k_274_){
_start:
{
lean_object* v_res_275_; 
v_res_275_ = lp_TensorEngine_TensorEngine_Rules_Protocol_mono(v_f_273_, v_k_274_);
lean_dec_ref(v_k_274_);
lean_dec(v_f_273_);
return v_res_275_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opt(lean_object* v_f_276_, lean_object* v_k_277_){
_start:
{
lean_object* v___x_278_; 
v___x_278_ = lp_TensorEngine_TensorEngine_Rules_Protocol_lookupField(v_f_276_, v_k_277_);
if (lean_obj_tag(v___x_278_) == 0)
{
lean_object* v___x_279_; 
v___x_279_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseOpt___closed__1));
return v___x_279_;
}
else
{
lean_object* v_val_280_; lean_object* v___x_281_; 
v_val_280_ = lean_ctor_get(v___x_278_, 0);
lean_inc(v_val_280_);
lean_dec_ref_known(v___x_278_, 1);
v___x_281_ = lp_TensorEngine_TensorEngine_Rules_Protocol_parseOpt(v_val_280_);
lean_dec(v_val_280_);
return v___x_281_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opt___boxed(lean_object* v_f_282_, lean_object* v_k_283_){
_start:
{
lean_object* v_res_284_; 
v_res_284_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_282_, v_k_283_);
lean_dec_ref(v_k_283_);
lean_dec(v_f_282_);
return v_res_284_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_list(lean_object* v_f_285_, lean_object* v_k_286_){
_start:
{
lean_object* v___x_287_; 
v___x_287_ = lp_TensorEngine_TensorEngine_Rules_Protocol_lookupField(v_f_285_, v_k_286_);
if (lean_obj_tag(v___x_287_) == 0)
{
lean_object* v___x_288_; 
v___x_288_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseList___closed__2));
return v___x_288_;
}
else
{
lean_object* v_val_289_; lean_object* v___x_290_; 
v_val_289_ = lean_ctor_get(v___x_287_, 0);
lean_inc(v_val_289_);
lean_dec_ref_known(v___x_287_, 1);
v___x_290_ = lp_TensorEngine_TensorEngine_Rules_Protocol_parseList(v_val_289_);
lean_dec(v_val_289_);
return v___x_290_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_list___boxed(lean_object* v_f_291_, lean_object* v_k_292_){
_start:
{
lean_object* v_res_293_; 
v_res_293_ = lp_TensorEngine_TensorEngine_Rules_Protocol_list(v_f_291_, v_k_292_);
lean_dec_ref(v_k_292_);
lean_dec(v_f_291_);
return v_res_293_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_optList(lean_object* v_f_294_, lean_object* v_k_295_){
_start:
{
lean_object* v___x_296_; 
v___x_296_ = lp_TensorEngine_TensorEngine_Rules_Protocol_lookupField(v_f_294_, v_k_295_);
if (lean_obj_tag(v___x_296_) == 0)
{
lean_object* v___x_297_; 
v___x_297_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseOptList___closed__0));
return v___x_297_;
}
else
{
lean_object* v_val_298_; lean_object* v___x_299_; 
v_val_298_ = lean_ctor_get(v___x_296_, 0);
lean_inc(v_val_298_);
lean_dec_ref_known(v___x_296_, 1);
v___x_299_ = lp_TensorEngine_TensorEngine_Rules_Protocol_parseOptList(v_val_298_);
lean_dec(v_val_298_);
return v___x_299_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_optList___boxed(lean_object* v_f_300_, lean_object* v_k_301_){
_start:
{
lean_object* v_res_302_; 
v_res_302_ = lp_TensorEngine_TensorEngine_Rules_Protocol_optList(v_f_300_, v_k_301_);
lean_dec_ref(v_k_301_);
lean_dec(v_f_300_);
return v_res_302_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseStructure(lean_object* v_item_305_){
_start:
{
lean_object* v___x_312_; lean_object* v___x_313_; lean_object* v___x_314_; lean_object* v___x_315_; 
v___x_312_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseStructure___closed__1));
v___x_313_ = lean_unsigned_to_nat(0u);
v___x_314_ = lean_box(0);
v___x_315_ = l_String_splitOnAux(v_item_305_, v___x_312_, v___x_313_, v___x_313_, v___x_313_, v___x_314_);
if (lean_obj_tag(v___x_315_) == 1)
{
lean_object* v_tail_316_; 
v_tail_316_ = lean_ctor_get(v___x_315_, 1);
lean_inc(v_tail_316_);
if (lean_obj_tag(v_tail_316_) == 1)
{
lean_object* v_tail_317_; 
v_tail_317_ = lean_ctor_get(v_tail_316_, 1);
if (lean_obj_tag(v_tail_317_) == 0)
{
lean_object* v_head_318_; lean_object* v_head_319_; lean_object* v___x_321_; uint8_t v_isShared_322_; uint8_t v_isSharedCheck_327_; 
v_head_318_ = lean_ctor_get(v___x_315_, 0);
lean_inc(v_head_318_);
lean_dec_ref_known(v___x_315_, 2);
v_head_319_ = lean_ctor_get(v_tail_316_, 0);
v_isSharedCheck_327_ = !lean_is_exclusive(v_tail_316_);
if (v_isSharedCheck_327_ == 0)
{
lean_object* v_unused_328_; 
v_unused_328_ = lean_ctor_get(v_tail_316_, 1);
lean_dec(v_unused_328_);
v___x_321_ = v_tail_316_;
v_isShared_322_ = v_isSharedCheck_327_;
goto v_resetjp_320_;
}
else
{
lean_inc(v_head_319_);
lean_dec(v_tail_316_);
v___x_321_ = lean_box(0);
v_isShared_322_ = v_isSharedCheck_327_;
goto v_resetjp_320_;
}
v_resetjp_320_:
{
lean_object* v___x_324_; 
if (v_isShared_322_ == 0)
{
lean_ctor_set_tag(v___x_321_, 0);
lean_ctor_set(v___x_321_, 1, v_head_319_);
lean_ctor_set(v___x_321_, 0, v_head_318_);
v___x_324_ = v___x_321_;
goto v_reusejp_323_;
}
else
{
lean_object* v_reuseFailAlloc_326_; 
v_reuseFailAlloc_326_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_326_, 0, v_head_318_);
lean_ctor_set(v_reuseFailAlloc_326_, 1, v_head_319_);
v___x_324_ = v_reuseFailAlloc_326_;
goto v_reusejp_323_;
}
v_reusejp_323_:
{
lean_object* v___x_325_; 
v___x_325_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_325_, 0, v___x_324_);
return v___x_325_;
}
}
}
else
{
lean_dec_ref_known(v_tail_316_, 2);
lean_dec_ref_known(v___x_315_, 2);
goto v___jp_306_;
}
}
else
{
lean_dec(v_tail_316_);
lean_dec_ref_known(v___x_315_, 2);
goto v___jp_306_;
}
}
else
{
lean_dec(v___x_315_);
goto v___jp_306_;
}
v___jp_306_:
{
lean_object* v___x_307_; lean_object* v___x_308_; lean_object* v___x_309_; lean_object* v___x_310_; lean_object* v___x_311_; 
v___x_307_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseStructure___closed__0));
v___x_308_ = lean_string_append(v___x_307_, v_item_305_);
v___x_309_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseRatTok___closed__1));
v___x_310_ = lean_string_append(v___x_308_, v___x_309_);
v___x_311_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_311_, 0, v___x_310_);
return v___x_311_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseStructure___boxed(lean_object* v_item_329_){
_start:
{
lean_object* v_res_330_; 
v_res_330_ = lp_TensorEngine_TensorEngine_Rules_Protocol_parseStructure(v_item_329_);
lean_dec_ref(v_item_329_);
return v_res_330_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseRank(lean_object* v_item_332_){
_start:
{
lean_object* v___x_339_; lean_object* v___x_340_; lean_object* v___x_341_; lean_object* v___x_342_; 
v___x_339_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseStructure___closed__1));
v___x_340_ = lean_unsigned_to_nat(0u);
v___x_341_ = lean_box(0);
v___x_342_ = l_String_splitOnAux(v_item_332_, v___x_339_, v___x_340_, v___x_340_, v___x_340_, v___x_341_);
if (lean_obj_tag(v___x_342_) == 1)
{
lean_object* v_tail_343_; 
v_tail_343_ = lean_ctor_get(v___x_342_, 1);
lean_inc(v_tail_343_);
if (lean_obj_tag(v_tail_343_) == 1)
{
lean_object* v_tail_344_; 
v_tail_344_ = lean_ctor_get(v_tail_343_, 1);
if (lean_obj_tag(v_tail_344_) == 0)
{
lean_object* v_head_345_; lean_object* v_head_346_; lean_object* v___x_348_; uint8_t v_isShared_349_; uint8_t v_isSharedCheck_370_; 
v_head_345_ = lean_ctor_get(v___x_342_, 0);
lean_inc(v_head_345_);
lean_dec_ref_known(v___x_342_, 2);
v_head_346_ = lean_ctor_get(v_tail_343_, 0);
v_isSharedCheck_370_ = !lean_is_exclusive(v_tail_343_);
if (v_isSharedCheck_370_ == 0)
{
lean_object* v_unused_371_; 
v_unused_371_ = lean_ctor_get(v_tail_343_, 1);
lean_dec(v_unused_371_);
v___x_348_ = v_tail_343_;
v_isShared_349_ = v_isSharedCheck_370_;
goto v_resetjp_347_;
}
else
{
lean_inc(v_head_346_);
lean_dec(v_tail_343_);
v___x_348_ = lean_box(0);
v_isShared_349_ = v_isSharedCheck_370_;
goto v_resetjp_347_;
}
v_resetjp_347_:
{
lean_object* v___x_350_; 
v___x_350_ = lp_TensorEngine_TensorEngine_Rules_Protocol_parseMono(v_head_346_);
lean_dec(v_head_346_);
if (lean_obj_tag(v___x_350_) == 0)
{
lean_object* v_a_351_; lean_object* v___x_353_; uint8_t v_isShared_354_; uint8_t v_isSharedCheck_358_; 
lean_del_object(v___x_348_);
lean_dec(v_head_345_);
v_a_351_ = lean_ctor_get(v___x_350_, 0);
v_isSharedCheck_358_ = !lean_is_exclusive(v___x_350_);
if (v_isSharedCheck_358_ == 0)
{
v___x_353_ = v___x_350_;
v_isShared_354_ = v_isSharedCheck_358_;
goto v_resetjp_352_;
}
else
{
lean_inc(v_a_351_);
lean_dec(v___x_350_);
v___x_353_ = lean_box(0);
v_isShared_354_ = v_isSharedCheck_358_;
goto v_resetjp_352_;
}
v_resetjp_352_:
{
lean_object* v___x_356_; 
if (v_isShared_354_ == 0)
{
v___x_356_ = v___x_353_;
goto v_reusejp_355_;
}
else
{
lean_object* v_reuseFailAlloc_357_; 
v_reuseFailAlloc_357_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_357_, 0, v_a_351_);
v___x_356_ = v_reuseFailAlloc_357_;
goto v_reusejp_355_;
}
v_reusejp_355_:
{
return v___x_356_;
}
}
}
else
{
lean_object* v_a_359_; lean_object* v___x_361_; uint8_t v_isShared_362_; uint8_t v_isSharedCheck_369_; 
v_a_359_ = lean_ctor_get(v___x_350_, 0);
v_isSharedCheck_369_ = !lean_is_exclusive(v___x_350_);
if (v_isSharedCheck_369_ == 0)
{
v___x_361_ = v___x_350_;
v_isShared_362_ = v_isSharedCheck_369_;
goto v_resetjp_360_;
}
else
{
lean_inc(v_a_359_);
lean_dec(v___x_350_);
v___x_361_ = lean_box(0);
v_isShared_362_ = v_isSharedCheck_369_;
goto v_resetjp_360_;
}
v_resetjp_360_:
{
lean_object* v___x_364_; 
if (v_isShared_349_ == 0)
{
lean_ctor_set_tag(v___x_348_, 0);
lean_ctor_set(v___x_348_, 1, v_a_359_);
lean_ctor_set(v___x_348_, 0, v_head_345_);
v___x_364_ = v___x_348_;
goto v_reusejp_363_;
}
else
{
lean_object* v_reuseFailAlloc_368_; 
v_reuseFailAlloc_368_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_368_, 0, v_head_345_);
lean_ctor_set(v_reuseFailAlloc_368_, 1, v_a_359_);
v___x_364_ = v_reuseFailAlloc_368_;
goto v_reusejp_363_;
}
v_reusejp_363_:
{
lean_object* v___x_366_; 
if (v_isShared_362_ == 0)
{
lean_ctor_set(v___x_361_, 0, v___x_364_);
v___x_366_ = v___x_361_;
goto v_reusejp_365_;
}
else
{
lean_object* v_reuseFailAlloc_367_; 
v_reuseFailAlloc_367_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_367_, 0, v___x_364_);
v___x_366_ = v_reuseFailAlloc_367_;
goto v_reusejp_365_;
}
v_reusejp_365_:
{
return v___x_366_;
}
}
}
}
}
}
else
{
lean_dec_ref_known(v_tail_343_, 2);
lean_dec_ref_known(v___x_342_, 2);
goto v___jp_333_;
}
}
else
{
lean_dec(v_tail_343_);
lean_dec_ref_known(v___x_342_, 2);
goto v___jp_333_;
}
}
else
{
lean_dec(v___x_342_);
goto v___jp_333_;
}
v___jp_333_:
{
lean_object* v___x_334_; lean_object* v___x_335_; lean_object* v___x_336_; lean_object* v___x_337_; lean_object* v___x_338_; 
v___x_334_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseRank___closed__0));
v___x_335_ = lean_string_append(v___x_334_, v_item_332_);
v___x_336_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseRatTok___closed__1));
v___x_337_ = lean_string_append(v___x_335_, v___x_336_);
v___x_338_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_338_, 0, v___x_337_);
return v___x_338_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseRank___boxed(lean_object* v_item_372_){
_start:
{
lean_object* v_res_373_; 
v_res_373_ = lp_TensorEngine_TensorEngine_Rules_Protocol_parseRank(v_item_372_);
lean_dec_ref(v_item_372_);
return v_res_373_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseBroadcastMean(lean_object* v_item_375_){
_start:
{
lean_object* v___x_382_; lean_object* v___x_383_; lean_object* v___x_384_; lean_object* v___x_385_; 
v___x_382_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseStructure___closed__1));
v___x_383_ = lean_unsigned_to_nat(0u);
v___x_384_ = lean_box(0);
v___x_385_ = l_String_splitOnAux(v_item_375_, v___x_382_, v___x_383_, v___x_383_, v___x_383_, v___x_384_);
if (lean_obj_tag(v___x_385_) == 1)
{
lean_object* v_tail_386_; 
v_tail_386_ = lean_ctor_get(v___x_385_, 1);
lean_inc(v_tail_386_);
if (lean_obj_tag(v_tail_386_) == 1)
{
lean_object* v_tail_387_; 
v_tail_387_ = lean_ctor_get(v_tail_386_, 1);
lean_inc(v_tail_387_);
if (lean_obj_tag(v_tail_387_) == 1)
{
lean_object* v_tail_388_; 
v_tail_388_ = lean_ctor_get(v_tail_387_, 1);
if (lean_obj_tag(v_tail_388_) == 0)
{
lean_object* v_head_389_; lean_object* v_head_390_; lean_object* v___x_392_; uint8_t v_isShared_393_; uint8_t v_isSharedCheck_426_; 
v_head_389_ = lean_ctor_get(v___x_385_, 0);
lean_inc(v_head_389_);
lean_dec_ref_known(v___x_385_, 2);
v_head_390_ = lean_ctor_get(v_tail_386_, 0);
v_isSharedCheck_426_ = !lean_is_exclusive(v_tail_386_);
if (v_isSharedCheck_426_ == 0)
{
lean_object* v_unused_427_; 
v_unused_427_ = lean_ctor_get(v_tail_386_, 1);
lean_dec(v_unused_427_);
v___x_392_ = v_tail_386_;
v_isShared_393_ = v_isSharedCheck_426_;
goto v_resetjp_391_;
}
else
{
lean_inc(v_head_390_);
lean_dec(v_tail_386_);
v___x_392_ = lean_box(0);
v_isShared_393_ = v_isSharedCheck_426_;
goto v_resetjp_391_;
}
v_resetjp_391_:
{
lean_object* v_head_394_; lean_object* v___x_396_; uint8_t v_isShared_397_; uint8_t v_isSharedCheck_424_; 
v_head_394_ = lean_ctor_get(v_tail_387_, 0);
v_isSharedCheck_424_ = !lean_is_exclusive(v_tail_387_);
if (v_isSharedCheck_424_ == 0)
{
lean_object* v_unused_425_; 
v_unused_425_ = lean_ctor_get(v_tail_387_, 1);
lean_dec(v_unused_425_);
v___x_396_ = v_tail_387_;
v_isShared_397_ = v_isSharedCheck_424_;
goto v_resetjp_395_;
}
else
{
lean_inc(v_head_394_);
lean_dec(v_tail_387_);
v___x_396_ = lean_box(0);
v_isShared_397_ = v_isSharedCheck_424_;
goto v_resetjp_395_;
}
v_resetjp_395_:
{
lean_object* v___x_398_; 
v___x_398_ = lp_TensorEngine_TensorEngine_Rules_Protocol_parseOpt(v_head_390_);
lean_dec(v_head_390_);
if (lean_obj_tag(v___x_398_) == 0)
{
lean_object* v_a_399_; lean_object* v___x_401_; uint8_t v_isShared_402_; uint8_t v_isSharedCheck_406_; 
lean_del_object(v___x_396_);
lean_dec(v_head_394_);
lean_del_object(v___x_392_);
lean_dec(v_head_389_);
v_a_399_ = lean_ctor_get(v___x_398_, 0);
v_isSharedCheck_406_ = !lean_is_exclusive(v___x_398_);
if (v_isSharedCheck_406_ == 0)
{
v___x_401_ = v___x_398_;
v_isShared_402_ = v_isSharedCheck_406_;
goto v_resetjp_400_;
}
else
{
lean_inc(v_a_399_);
lean_dec(v___x_398_);
v___x_401_ = lean_box(0);
v_isShared_402_ = v_isSharedCheck_406_;
goto v_resetjp_400_;
}
v_resetjp_400_:
{
lean_object* v___x_404_; 
if (v_isShared_402_ == 0)
{
v___x_404_ = v___x_401_;
goto v_reusejp_403_;
}
else
{
lean_object* v_reuseFailAlloc_405_; 
v_reuseFailAlloc_405_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_405_, 0, v_a_399_);
v___x_404_ = v_reuseFailAlloc_405_;
goto v_reusejp_403_;
}
v_reusejp_403_:
{
return v___x_404_;
}
}
}
else
{
lean_object* v_a_407_; lean_object* v___x_409_; uint8_t v_isShared_410_; uint8_t v_isSharedCheck_423_; 
v_a_407_ = lean_ctor_get(v___x_398_, 0);
v_isSharedCheck_423_ = !lean_is_exclusive(v___x_398_);
if (v_isSharedCheck_423_ == 0)
{
v___x_409_ = v___x_398_;
v_isShared_410_ = v_isSharedCheck_423_;
goto v_resetjp_408_;
}
else
{
lean_inc(v_a_407_);
lean_dec(v___x_398_);
v___x_409_ = lean_box(0);
v_isShared_410_ = v_isSharedCheck_423_;
goto v_resetjp_408_;
}
v_resetjp_408_:
{
lean_object* v___x_411_; uint8_t v___x_412_; lean_object* v___x_413_; lean_object* v___x_415_; 
v___x_411_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseMono___closed__0));
v___x_412_ = lean_string_dec_eq(v_head_394_, v___x_411_);
lean_dec(v_head_394_);
v___x_413_ = lean_box(v___x_412_);
if (v_isShared_397_ == 0)
{
lean_ctor_set_tag(v___x_396_, 0);
lean_ctor_set(v___x_396_, 1, v___x_413_);
lean_ctor_set(v___x_396_, 0, v_a_407_);
v___x_415_ = v___x_396_;
goto v_reusejp_414_;
}
else
{
lean_object* v_reuseFailAlloc_422_; 
v_reuseFailAlloc_422_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_422_, 0, v_a_407_);
lean_ctor_set(v_reuseFailAlloc_422_, 1, v___x_413_);
v___x_415_ = v_reuseFailAlloc_422_;
goto v_reusejp_414_;
}
v_reusejp_414_:
{
lean_object* v___x_417_; 
if (v_isShared_393_ == 0)
{
lean_ctor_set_tag(v___x_392_, 0);
lean_ctor_set(v___x_392_, 1, v___x_415_);
lean_ctor_set(v___x_392_, 0, v_head_389_);
v___x_417_ = v___x_392_;
goto v_reusejp_416_;
}
else
{
lean_object* v_reuseFailAlloc_421_; 
v_reuseFailAlloc_421_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_421_, 0, v_head_389_);
lean_ctor_set(v_reuseFailAlloc_421_, 1, v___x_415_);
v___x_417_ = v_reuseFailAlloc_421_;
goto v_reusejp_416_;
}
v_reusejp_416_:
{
lean_object* v___x_419_; 
if (v_isShared_410_ == 0)
{
lean_ctor_set(v___x_409_, 0, v___x_417_);
v___x_419_ = v___x_409_;
goto v_reusejp_418_;
}
else
{
lean_object* v_reuseFailAlloc_420_; 
v_reuseFailAlloc_420_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_420_, 0, v___x_417_);
v___x_419_ = v_reuseFailAlloc_420_;
goto v_reusejp_418_;
}
v_reusejp_418_:
{
return v___x_419_;
}
}
}
}
}
}
}
}
else
{
lean_dec_ref_known(v_tail_387_, 2);
lean_dec_ref_known(v_tail_386_, 2);
lean_dec_ref_known(v___x_385_, 2);
goto v___jp_376_;
}
}
else
{
lean_dec(v_tail_387_);
lean_dec_ref_known(v_tail_386_, 2);
lean_dec_ref_known(v___x_385_, 2);
goto v___jp_376_;
}
}
else
{
lean_dec_ref_known(v___x_385_, 2);
lean_dec(v_tail_386_);
goto v___jp_376_;
}
}
else
{
lean_dec(v___x_385_);
goto v___jp_376_;
}
v___jp_376_:
{
lean_object* v___x_377_; lean_object* v___x_378_; lean_object* v___x_379_; lean_object* v___x_380_; lean_object* v___x_381_; 
v___x_377_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseBroadcastMean___closed__0));
v___x_378_ = lean_string_append(v___x_377_, v_item_375_);
v___x_379_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseRatTok___closed__1));
v___x_380_ = lean_string_append(v___x_378_, v___x_379_);
v___x_381_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_381_, 0, v___x_380_);
return v___x_381_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseBroadcastMean___boxed(lean_object* v_item_428_){
_start:
{
lean_object* v_res_429_; 
v_res_429_ = lp_TensorEngine_TensorEngine_Rules_Protocol_parseBroadcastMean(v_item_428_);
lean_dec_ref(v_item_428_);
return v_res_429_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseShare(lean_object* v_item_431_){
_start:
{
lean_object* v___x_438_; lean_object* v___x_439_; lean_object* v___x_440_; lean_object* v___x_441_; 
v___x_438_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseStructure___closed__1));
v___x_439_ = lean_unsigned_to_nat(0u);
v___x_440_ = lean_box(0);
v___x_441_ = l_String_splitOnAux(v_item_431_, v___x_438_, v___x_439_, v___x_439_, v___x_439_, v___x_440_);
if (lean_obj_tag(v___x_441_) == 1)
{
lean_object* v_tail_442_; 
v_tail_442_ = lean_ctor_get(v___x_441_, 1);
lean_inc(v_tail_442_);
if (lean_obj_tag(v_tail_442_) == 1)
{
lean_object* v_tail_443_; 
v_tail_443_ = lean_ctor_get(v_tail_442_, 1);
if (lean_obj_tag(v_tail_443_) == 0)
{
lean_object* v_head_444_; lean_object* v_head_445_; lean_object* v___x_447_; uint8_t v_isShared_448_; uint8_t v_isSharedCheck_469_; 
v_head_444_ = lean_ctor_get(v___x_441_, 0);
lean_inc(v_head_444_);
lean_dec_ref_known(v___x_441_, 2);
v_head_445_ = lean_ctor_get(v_tail_442_, 0);
v_isSharedCheck_469_ = !lean_is_exclusive(v_tail_442_);
if (v_isSharedCheck_469_ == 0)
{
lean_object* v_unused_470_; 
v_unused_470_ = lean_ctor_get(v_tail_442_, 1);
lean_dec(v_unused_470_);
v___x_447_ = v_tail_442_;
v_isShared_448_ = v_isSharedCheck_469_;
goto v_resetjp_446_;
}
else
{
lean_inc(v_head_445_);
lean_dec(v_tail_442_);
v___x_447_ = lean_box(0);
v_isShared_448_ = v_isSharedCheck_469_;
goto v_resetjp_446_;
}
v_resetjp_446_:
{
lean_object* v___x_449_; 
v___x_449_ = lp_TensorEngine_TensorEngine_Rules_Protocol_parseOpt(v_head_445_);
lean_dec(v_head_445_);
if (lean_obj_tag(v___x_449_) == 0)
{
lean_object* v_a_450_; lean_object* v___x_452_; uint8_t v_isShared_453_; uint8_t v_isSharedCheck_457_; 
lean_del_object(v___x_447_);
lean_dec(v_head_444_);
v_a_450_ = lean_ctor_get(v___x_449_, 0);
v_isSharedCheck_457_ = !lean_is_exclusive(v___x_449_);
if (v_isSharedCheck_457_ == 0)
{
v___x_452_ = v___x_449_;
v_isShared_453_ = v_isSharedCheck_457_;
goto v_resetjp_451_;
}
else
{
lean_inc(v_a_450_);
lean_dec(v___x_449_);
v___x_452_ = lean_box(0);
v_isShared_453_ = v_isSharedCheck_457_;
goto v_resetjp_451_;
}
v_resetjp_451_:
{
lean_object* v___x_455_; 
if (v_isShared_453_ == 0)
{
v___x_455_ = v___x_452_;
goto v_reusejp_454_;
}
else
{
lean_object* v_reuseFailAlloc_456_; 
v_reuseFailAlloc_456_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_456_, 0, v_a_450_);
v___x_455_ = v_reuseFailAlloc_456_;
goto v_reusejp_454_;
}
v_reusejp_454_:
{
return v___x_455_;
}
}
}
else
{
lean_object* v_a_458_; lean_object* v___x_460_; uint8_t v_isShared_461_; uint8_t v_isSharedCheck_468_; 
v_a_458_ = lean_ctor_get(v___x_449_, 0);
v_isSharedCheck_468_ = !lean_is_exclusive(v___x_449_);
if (v_isSharedCheck_468_ == 0)
{
v___x_460_ = v___x_449_;
v_isShared_461_ = v_isSharedCheck_468_;
goto v_resetjp_459_;
}
else
{
lean_inc(v_a_458_);
lean_dec(v___x_449_);
v___x_460_ = lean_box(0);
v_isShared_461_ = v_isSharedCheck_468_;
goto v_resetjp_459_;
}
v_resetjp_459_:
{
lean_object* v___x_463_; 
if (v_isShared_448_ == 0)
{
lean_ctor_set_tag(v___x_447_, 0);
lean_ctor_set(v___x_447_, 1, v_a_458_);
lean_ctor_set(v___x_447_, 0, v_head_444_);
v___x_463_ = v___x_447_;
goto v_reusejp_462_;
}
else
{
lean_object* v_reuseFailAlloc_467_; 
v_reuseFailAlloc_467_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_467_, 0, v_head_444_);
lean_ctor_set(v_reuseFailAlloc_467_, 1, v_a_458_);
v___x_463_ = v_reuseFailAlloc_467_;
goto v_reusejp_462_;
}
v_reusejp_462_:
{
lean_object* v___x_465_; 
if (v_isShared_461_ == 0)
{
lean_ctor_set(v___x_460_, 0, v___x_463_);
v___x_465_ = v___x_460_;
goto v_reusejp_464_;
}
else
{
lean_object* v_reuseFailAlloc_466_; 
v_reuseFailAlloc_466_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_466_, 0, v___x_463_);
v___x_465_ = v_reuseFailAlloc_466_;
goto v_reusejp_464_;
}
v_reusejp_464_:
{
return v___x_465_;
}
}
}
}
}
}
else
{
lean_dec_ref_known(v_tail_442_, 2);
lean_dec_ref_known(v___x_441_, 2);
goto v___jp_432_;
}
}
else
{
lean_dec(v_tail_442_);
lean_dec_ref_known(v___x_441_, 2);
goto v___jp_432_;
}
}
else
{
lean_dec(v___x_441_);
goto v___jp_432_;
}
v___jp_432_:
{
lean_object* v___x_433_; lean_object* v___x_434_; lean_object* v___x_435_; lean_object* v___x_436_; lean_object* v___x_437_; 
v___x_433_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseShare___closed__0));
v___x_434_ = lean_string_append(v___x_433_, v_item_431_);
v___x_435_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseRatTok___closed__1));
v___x_436_ = lean_string_append(v___x_434_, v___x_435_);
v___x_437_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_437_, 0, v___x_436_);
return v___x_437_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseShare___boxed(lean_object* v_item_471_){
_start:
{
lean_object* v_res_472_; 
v_res_472_ = lp_TensorEngine_TensorEngine_Rules_Protocol_parseShare(v_item_471_);
lean_dec_ref(v_item_471_);
return v_res_472_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_assumptions_spec__3(lean_object* v_x_473_, lean_object* v_x_474_){
_start:
{
if (lean_obj_tag(v_x_473_) == 0)
{
lean_object* v___x_475_; lean_object* v___x_476_; 
v___x_475_ = l_List_reverse___redArg(v_x_474_);
v___x_476_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_476_, 0, v___x_475_);
return v___x_476_;
}
else
{
lean_object* v_head_477_; lean_object* v_tail_478_; lean_object* v___x_480_; uint8_t v_isShared_481_; uint8_t v_isSharedCheck_496_; 
v_head_477_ = lean_ctor_get(v_x_473_, 0);
v_tail_478_ = lean_ctor_get(v_x_473_, 1);
v_isSharedCheck_496_ = !lean_is_exclusive(v_x_473_);
if (v_isSharedCheck_496_ == 0)
{
v___x_480_ = v_x_473_;
v_isShared_481_ = v_isSharedCheck_496_;
goto v_resetjp_479_;
}
else
{
lean_inc(v_tail_478_);
lean_inc(v_head_477_);
lean_dec(v_x_473_);
v___x_480_ = lean_box(0);
v_isShared_481_ = v_isSharedCheck_496_;
goto v_resetjp_479_;
}
v_resetjp_479_:
{
lean_object* v___x_482_; 
v___x_482_ = lp_TensorEngine_TensorEngine_Rules_Protocol_parseStructure(v_head_477_);
lean_dec(v_head_477_);
if (lean_obj_tag(v___x_482_) == 0)
{
lean_object* v_a_483_; lean_object* v___x_485_; uint8_t v_isShared_486_; uint8_t v_isSharedCheck_490_; 
lean_del_object(v___x_480_);
lean_dec(v_tail_478_);
lean_dec(v_x_474_);
v_a_483_ = lean_ctor_get(v___x_482_, 0);
v_isSharedCheck_490_ = !lean_is_exclusive(v___x_482_);
if (v_isSharedCheck_490_ == 0)
{
v___x_485_ = v___x_482_;
v_isShared_486_ = v_isSharedCheck_490_;
goto v_resetjp_484_;
}
else
{
lean_inc(v_a_483_);
lean_dec(v___x_482_);
v___x_485_ = lean_box(0);
v_isShared_486_ = v_isSharedCheck_490_;
goto v_resetjp_484_;
}
v_resetjp_484_:
{
lean_object* v___x_488_; 
if (v_isShared_486_ == 0)
{
v___x_488_ = v___x_485_;
goto v_reusejp_487_;
}
else
{
lean_object* v_reuseFailAlloc_489_; 
v_reuseFailAlloc_489_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_489_, 0, v_a_483_);
v___x_488_ = v_reuseFailAlloc_489_;
goto v_reusejp_487_;
}
v_reusejp_487_:
{
return v___x_488_;
}
}
}
else
{
lean_object* v_a_491_; lean_object* v___x_493_; 
v_a_491_ = lean_ctor_get(v___x_482_, 0);
lean_inc(v_a_491_);
lean_dec_ref_known(v___x_482_, 1);
if (v_isShared_481_ == 0)
{
lean_ctor_set(v___x_480_, 1, v_x_474_);
lean_ctor_set(v___x_480_, 0, v_a_491_);
v___x_493_ = v___x_480_;
goto v_reusejp_492_;
}
else
{
lean_object* v_reuseFailAlloc_495_; 
v_reuseFailAlloc_495_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_495_, 0, v_a_491_);
lean_ctor_set(v_reuseFailAlloc_495_, 1, v_x_474_);
v___x_493_ = v_reuseFailAlloc_495_;
goto v_reusejp_492_;
}
v_reusejp_492_:
{
v_x_473_ = v_tail_478_;
v_x_474_ = v___x_493_;
goto _start;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_assumptions_spec__1(lean_object* v_x_497_, lean_object* v_x_498_){
_start:
{
if (lean_obj_tag(v_x_497_) == 0)
{
lean_object* v___x_499_; lean_object* v___x_500_; 
v___x_499_ = l_List_reverse___redArg(v_x_498_);
v___x_500_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_500_, 0, v___x_499_);
return v___x_500_;
}
else
{
lean_object* v_head_501_; lean_object* v_tail_502_; lean_object* v___x_504_; uint8_t v_isShared_505_; uint8_t v_isSharedCheck_520_; 
v_head_501_ = lean_ctor_get(v_x_497_, 0);
v_tail_502_ = lean_ctor_get(v_x_497_, 1);
v_isSharedCheck_520_ = !lean_is_exclusive(v_x_497_);
if (v_isSharedCheck_520_ == 0)
{
v___x_504_ = v_x_497_;
v_isShared_505_ = v_isSharedCheck_520_;
goto v_resetjp_503_;
}
else
{
lean_inc(v_tail_502_);
lean_inc(v_head_501_);
lean_dec(v_x_497_);
v___x_504_ = lean_box(0);
v_isShared_505_ = v_isSharedCheck_520_;
goto v_resetjp_503_;
}
v_resetjp_503_:
{
lean_object* v___x_506_; 
v___x_506_ = lp_TensorEngine_TensorEngine_Rules_Protocol_parseBroadcastMean(v_head_501_);
lean_dec(v_head_501_);
if (lean_obj_tag(v___x_506_) == 0)
{
lean_object* v_a_507_; lean_object* v___x_509_; uint8_t v_isShared_510_; uint8_t v_isSharedCheck_514_; 
lean_del_object(v___x_504_);
lean_dec(v_tail_502_);
lean_dec(v_x_498_);
v_a_507_ = lean_ctor_get(v___x_506_, 0);
v_isSharedCheck_514_ = !lean_is_exclusive(v___x_506_);
if (v_isSharedCheck_514_ == 0)
{
v___x_509_ = v___x_506_;
v_isShared_510_ = v_isSharedCheck_514_;
goto v_resetjp_508_;
}
else
{
lean_inc(v_a_507_);
lean_dec(v___x_506_);
v___x_509_ = lean_box(0);
v_isShared_510_ = v_isSharedCheck_514_;
goto v_resetjp_508_;
}
v_resetjp_508_:
{
lean_object* v___x_512_; 
if (v_isShared_510_ == 0)
{
v___x_512_ = v___x_509_;
goto v_reusejp_511_;
}
else
{
lean_object* v_reuseFailAlloc_513_; 
v_reuseFailAlloc_513_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_513_, 0, v_a_507_);
v___x_512_ = v_reuseFailAlloc_513_;
goto v_reusejp_511_;
}
v_reusejp_511_:
{
return v___x_512_;
}
}
}
else
{
lean_object* v_a_515_; lean_object* v___x_517_; 
v_a_515_ = lean_ctor_get(v___x_506_, 0);
lean_inc(v_a_515_);
lean_dec_ref_known(v___x_506_, 1);
if (v_isShared_505_ == 0)
{
lean_ctor_set(v___x_504_, 1, v_x_498_);
lean_ctor_set(v___x_504_, 0, v_a_515_);
v___x_517_ = v___x_504_;
goto v_reusejp_516_;
}
else
{
lean_object* v_reuseFailAlloc_519_; 
v_reuseFailAlloc_519_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_519_, 0, v_a_515_);
lean_ctor_set(v_reuseFailAlloc_519_, 1, v_x_498_);
v___x_517_ = v_reuseFailAlloc_519_;
goto v_reusejp_516_;
}
v_reusejp_516_:
{
v_x_497_ = v_tail_502_;
v_x_498_ = v___x_517_;
goto _start;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_assumptions_spec__0(lean_object* v_x_521_, lean_object* v_x_522_){
_start:
{
if (lean_obj_tag(v_x_521_) == 0)
{
lean_object* v___x_523_; lean_object* v___x_524_; 
v___x_523_ = l_List_reverse___redArg(v_x_522_);
v___x_524_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_524_, 0, v___x_523_);
return v___x_524_;
}
else
{
lean_object* v_head_525_; lean_object* v_tail_526_; lean_object* v___x_528_; uint8_t v_isShared_529_; uint8_t v_isSharedCheck_544_; 
v_head_525_ = lean_ctor_get(v_x_521_, 0);
v_tail_526_ = lean_ctor_get(v_x_521_, 1);
v_isSharedCheck_544_ = !lean_is_exclusive(v_x_521_);
if (v_isSharedCheck_544_ == 0)
{
v___x_528_ = v_x_521_;
v_isShared_529_ = v_isSharedCheck_544_;
goto v_resetjp_527_;
}
else
{
lean_inc(v_tail_526_);
lean_inc(v_head_525_);
lean_dec(v_x_521_);
v___x_528_ = lean_box(0);
v_isShared_529_ = v_isSharedCheck_544_;
goto v_resetjp_527_;
}
v_resetjp_527_:
{
lean_object* v___x_530_; 
v___x_530_ = lp_TensorEngine_TensorEngine_Rules_Protocol_parseShare(v_head_525_);
lean_dec(v_head_525_);
if (lean_obj_tag(v___x_530_) == 0)
{
lean_object* v_a_531_; lean_object* v___x_533_; uint8_t v_isShared_534_; uint8_t v_isSharedCheck_538_; 
lean_del_object(v___x_528_);
lean_dec(v_tail_526_);
lean_dec(v_x_522_);
v_a_531_ = lean_ctor_get(v___x_530_, 0);
v_isSharedCheck_538_ = !lean_is_exclusive(v___x_530_);
if (v_isSharedCheck_538_ == 0)
{
v___x_533_ = v___x_530_;
v_isShared_534_ = v_isSharedCheck_538_;
goto v_resetjp_532_;
}
else
{
lean_inc(v_a_531_);
lean_dec(v___x_530_);
v___x_533_ = lean_box(0);
v_isShared_534_ = v_isSharedCheck_538_;
goto v_resetjp_532_;
}
v_resetjp_532_:
{
lean_object* v___x_536_; 
if (v_isShared_534_ == 0)
{
v___x_536_ = v___x_533_;
goto v_reusejp_535_;
}
else
{
lean_object* v_reuseFailAlloc_537_; 
v_reuseFailAlloc_537_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_537_, 0, v_a_531_);
v___x_536_ = v_reuseFailAlloc_537_;
goto v_reusejp_535_;
}
v_reusejp_535_:
{
return v___x_536_;
}
}
}
else
{
lean_object* v_a_539_; lean_object* v___x_541_; 
v_a_539_ = lean_ctor_get(v___x_530_, 0);
lean_inc(v_a_539_);
lean_dec_ref_known(v___x_530_, 1);
if (v_isShared_529_ == 0)
{
lean_ctor_set(v___x_528_, 1, v_x_522_);
lean_ctor_set(v___x_528_, 0, v_a_539_);
v___x_541_ = v___x_528_;
goto v_reusejp_540_;
}
else
{
lean_object* v_reuseFailAlloc_543_; 
v_reuseFailAlloc_543_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_543_, 0, v_a_539_);
lean_ctor_set(v_reuseFailAlloc_543_, 1, v_x_522_);
v___x_541_ = v_reuseFailAlloc_543_;
goto v_reusejp_540_;
}
v_reusejp_540_:
{
v_x_521_ = v_tail_526_;
v_x_522_ = v___x_541_;
goto _start;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_assumptions_spec__2(lean_object* v_x_545_, lean_object* v_x_546_){
_start:
{
if (lean_obj_tag(v_x_545_) == 0)
{
lean_object* v___x_547_; lean_object* v___x_548_; 
v___x_547_ = l_List_reverse___redArg(v_x_546_);
v___x_548_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_548_, 0, v___x_547_);
return v___x_548_;
}
else
{
lean_object* v_head_549_; lean_object* v_tail_550_; lean_object* v___x_552_; uint8_t v_isShared_553_; uint8_t v_isSharedCheck_568_; 
v_head_549_ = lean_ctor_get(v_x_545_, 0);
v_tail_550_ = lean_ctor_get(v_x_545_, 1);
v_isSharedCheck_568_ = !lean_is_exclusive(v_x_545_);
if (v_isSharedCheck_568_ == 0)
{
v___x_552_ = v_x_545_;
v_isShared_553_ = v_isSharedCheck_568_;
goto v_resetjp_551_;
}
else
{
lean_inc(v_tail_550_);
lean_inc(v_head_549_);
lean_dec(v_x_545_);
v___x_552_ = lean_box(0);
v_isShared_553_ = v_isSharedCheck_568_;
goto v_resetjp_551_;
}
v_resetjp_551_:
{
lean_object* v___x_554_; 
v___x_554_ = lp_TensorEngine_TensorEngine_Rules_Protocol_parseRank(v_head_549_);
lean_dec(v_head_549_);
if (lean_obj_tag(v___x_554_) == 0)
{
lean_object* v_a_555_; lean_object* v___x_557_; uint8_t v_isShared_558_; uint8_t v_isSharedCheck_562_; 
lean_del_object(v___x_552_);
lean_dec(v_tail_550_);
lean_dec(v_x_546_);
v_a_555_ = lean_ctor_get(v___x_554_, 0);
v_isSharedCheck_562_ = !lean_is_exclusive(v___x_554_);
if (v_isSharedCheck_562_ == 0)
{
v___x_557_ = v___x_554_;
v_isShared_558_ = v_isSharedCheck_562_;
goto v_resetjp_556_;
}
else
{
lean_inc(v_a_555_);
lean_dec(v___x_554_);
v___x_557_ = lean_box(0);
v_isShared_558_ = v_isSharedCheck_562_;
goto v_resetjp_556_;
}
v_resetjp_556_:
{
lean_object* v___x_560_; 
if (v_isShared_558_ == 0)
{
v___x_560_ = v___x_557_;
goto v_reusejp_559_;
}
else
{
lean_object* v_reuseFailAlloc_561_; 
v_reuseFailAlloc_561_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_561_, 0, v_a_555_);
v___x_560_ = v_reuseFailAlloc_561_;
goto v_reusejp_559_;
}
v_reusejp_559_:
{
return v___x_560_;
}
}
}
else
{
lean_object* v_a_563_; lean_object* v___x_565_; 
v_a_563_ = lean_ctor_get(v___x_554_, 0);
lean_inc(v_a_563_);
lean_dec_ref_known(v___x_554_, 1);
if (v_isShared_553_ == 0)
{
lean_ctor_set(v___x_552_, 1, v_x_546_);
lean_ctor_set(v___x_552_, 0, v_a_563_);
v___x_565_ = v___x_552_;
goto v_reusejp_564_;
}
else
{
lean_object* v_reuseFailAlloc_567_; 
v_reuseFailAlloc_567_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_567_, 0, v_a_563_);
lean_ctor_set(v_reuseFailAlloc_567_, 1, v_x_546_);
v___x_565_ = v_reuseFailAlloc_567_;
goto v_reusejp_564_;
}
v_reusejp_564_:
{
v_x_545_ = v_tail_550_;
v_x_546_ = v___x_565_;
goto _start;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions(lean_object* v_f_589_){
_start:
{
lean_object* v___y_591_; lean_object* v___y_592_; lean_object* v___y_593_; lean_object* v___y_594_; lean_object* v___y_595_; lean_object* v___y_596_; lean_object* v___y_597_; lean_object* v___y_598_; lean_object* v_default_599_; lean_object* v___y_615_; lean_object* v___y_616_; lean_object* v___y_617_; lean_object* v___y_618_; lean_object* v___y_619_; lean_object* v___y_620_; lean_object* v___y_621_; lean_object* v_shares_622_; lean_object* v___x_637_; lean_object* v___x_638_; lean_object* v___y_640_; lean_object* v___y_641_; lean_object* v___y_642_; lean_object* v___y_643_; lean_object* v___y_644_; lean_object* v___y_645_; lean_object* v_broadcastMeans_646_; lean_object* v___y_666_; lean_object* v___y_667_; lean_object* v___y_668_; lean_object* v___y_669_; lean_object* v___y_670_; lean_object* v___y_671_; lean_object* v___y_691_; lean_object* v___y_692_; lean_object* v___y_693_; lean_object* v___y_694_; lean_object* v___y_695_; lean_object* v___y_696_; lean_object* v___y_709_; lean_object* v___y_710_; lean_object* v___y_711_; lean_object* v___y_712_; lean_object* v___y_713_; lean_object* v___y_723_; lean_object* v___y_724_; lean_object* v___y_725_; lean_object* v___y_739_; lean_object* v_updateRanks_740_; lean_object* v_structures_750_; lean_object* v_st_769_; uint8_t v___x_770_; 
v___x_637_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__8));
v___x_638_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseList___closed__0));
v_st_769_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_589_, v___x_637_, v___x_638_);
v___x_770_ = lean_string_dec_eq(v_st_769_, v___x_638_);
if (v___x_770_ == 0)
{
lean_object* v___x_771_; lean_object* v___x_772_; lean_object* v___x_773_; lean_object* v___x_774_; lean_object* v___x_775_; 
v___x_771_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__10));
v___x_772_ = lean_unsigned_to_nat(0u);
v___x_773_ = lean_box(0);
v___x_774_ = l_String_splitOnAux(v_st_769_, v___x_771_, v___x_772_, v___x_772_, v___x_772_, v___x_773_);
lean_dec_ref(v_st_769_);
v___x_775_ = lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_assumptions_spec__3(v___x_774_, v___x_773_);
if (lean_obj_tag(v___x_775_) == 0)
{
lean_object* v_a_776_; lean_object* v___x_778_; uint8_t v_isShared_779_; uint8_t v_isSharedCheck_783_; 
v_a_776_ = lean_ctor_get(v___x_775_, 0);
v_isSharedCheck_783_ = !lean_is_exclusive(v___x_775_);
if (v_isSharedCheck_783_ == 0)
{
v___x_778_ = v___x_775_;
v_isShared_779_ = v_isSharedCheck_783_;
goto v_resetjp_777_;
}
else
{
lean_inc(v_a_776_);
lean_dec(v___x_775_);
v___x_778_ = lean_box(0);
v_isShared_779_ = v_isSharedCheck_783_;
goto v_resetjp_777_;
}
v_resetjp_777_:
{
lean_object* v___x_781_; 
if (v_isShared_779_ == 0)
{
v___x_781_ = v___x_778_;
goto v_reusejp_780_;
}
else
{
lean_object* v_reuseFailAlloc_782_; 
v_reuseFailAlloc_782_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_782_, 0, v_a_776_);
v___x_781_ = v_reuseFailAlloc_782_;
goto v_reusejp_780_;
}
v_reusejp_780_:
{
return v___x_781_;
}
}
}
else
{
lean_object* v_a_784_; 
v_a_784_ = lean_ctor_get(v___x_775_, 0);
lean_inc(v_a_784_);
lean_dec_ref_known(v___x_775_, 1);
v_structures_750_ = v_a_784_;
goto v___jp_749_;
}
}
else
{
lean_object* v___x_785_; 
lean_dec_ref(v_st_769_);
v___x_785_ = lean_box(0);
v_structures_750_ = v___x_785_;
goto v___jp_749_;
}
v___jp_590_:
{
lean_object* v___x_600_; lean_object* v___x_601_; lean_object* v___x_602_; lean_object* v___x_603_; lean_object* v___x_604_; lean_object* v___x_605_; lean_object* v___x_606_; lean_object* v___x_607_; lean_object* v___x_608_; lean_object* v___x_609_; lean_object* v___x_610_; lean_object* v___x_611_; lean_object* v___x_612_; lean_object* v___x_613_; 
v___x_600_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__0));
v___x_601_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__1));
v___x_602_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_589_, v___x_600_, v___x_601_);
v___x_603_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_603_, 0, v___y_592_);
lean_ctor_set(v___x_603_, 1, v_default_599_);
v___x_604_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__2));
v___x_605_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_589_, v___x_604_, v___x_601_);
v___x_606_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__3));
v___x_607_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__4));
v___x_608_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_589_, v___x_606_, v___x_607_);
v___x_609_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__5));
v___x_610_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseMono___closed__0));
v___x_611_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_589_, v___x_609_, v___x_610_);
v___x_612_ = lean_alloc_ctor(0, 12, 0);
lean_ctor_set(v___x_612_, 0, v___x_602_);
lean_ctor_set(v___x_612_, 1, v___y_596_);
lean_ctor_set(v___x_612_, 2, v___x_603_);
lean_ctor_set(v___x_612_, 3, v___x_605_);
lean_ctor_set(v___x_612_, 4, v___x_608_);
lean_ctor_set(v___x_612_, 5, v___x_611_);
lean_ctor_set(v___x_612_, 6, v___y_593_);
lean_ctor_set(v___x_612_, 7, v___y_594_);
lean_ctor_set(v___x_612_, 8, v___y_598_);
lean_ctor_set(v___x_612_, 9, v___y_591_);
lean_ctor_set(v___x_612_, 10, v___y_597_);
lean_ctor_set(v___x_612_, 11, v___y_595_);
v___x_613_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_613_, 0, v___x_612_);
return v___x_613_;
}
v___jp_614_:
{
lean_object* v___x_623_; lean_object* v___x_624_; 
v___x_623_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__6));
v___x_624_ = lp_TensorEngine_TensorEngine_Rules_Protocol_lookupField(v_f_589_, v___x_623_);
if (lean_obj_tag(v___x_624_) == 0)
{
lean_object* v___x_625_; 
v___x_625_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__7));
v___y_591_ = v___y_615_;
v___y_592_ = v_shares_622_;
v___y_593_ = v___y_616_;
v___y_594_ = v___y_617_;
v___y_595_ = v___y_619_;
v___y_596_ = v___y_618_;
v___y_597_ = v___y_621_;
v___y_598_ = v___y_620_;
v_default_599_ = v___x_625_;
goto v___jp_590_;
}
else
{
lean_object* v_val_626_; lean_object* v___x_627_; 
v_val_626_ = lean_ctor_get(v___x_624_, 0);
lean_inc(v_val_626_);
lean_dec_ref_known(v___x_624_, 1);
v___x_627_ = lp_TensorEngine_TensorEngine_Rules_Protocol_parseOpt(v_val_626_);
lean_dec(v_val_626_);
if (lean_obj_tag(v___x_627_) == 0)
{
lean_object* v_a_628_; lean_object* v___x_630_; uint8_t v_isShared_631_; uint8_t v_isSharedCheck_635_; 
lean_dec(v_shares_622_);
lean_dec(v___y_621_);
lean_dec(v___y_620_);
lean_dec(v___y_619_);
lean_dec(v___y_618_);
lean_dec(v___y_617_);
lean_dec(v___y_616_);
lean_dec(v___y_615_);
v_a_628_ = lean_ctor_get(v___x_627_, 0);
v_isSharedCheck_635_ = !lean_is_exclusive(v___x_627_);
if (v_isSharedCheck_635_ == 0)
{
v___x_630_ = v___x_627_;
v_isShared_631_ = v_isSharedCheck_635_;
goto v_resetjp_629_;
}
else
{
lean_inc(v_a_628_);
lean_dec(v___x_627_);
v___x_630_ = lean_box(0);
v_isShared_631_ = v_isSharedCheck_635_;
goto v_resetjp_629_;
}
v_resetjp_629_:
{
lean_object* v___x_633_; 
if (v_isShared_631_ == 0)
{
v___x_633_ = v___x_630_;
goto v_reusejp_632_;
}
else
{
lean_object* v_reuseFailAlloc_634_; 
v_reuseFailAlloc_634_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_634_, 0, v_a_628_);
v___x_633_ = v_reuseFailAlloc_634_;
goto v_reusejp_632_;
}
v_reusejp_632_:
{
return v___x_633_;
}
}
}
else
{
lean_object* v_a_636_; 
v_a_636_ = lean_ctor_get(v___x_627_, 0);
lean_inc(v_a_636_);
lean_dec_ref_known(v___x_627_, 1);
v___y_591_ = v___y_615_;
v___y_592_ = v_shares_622_;
v___y_593_ = v___y_616_;
v___y_594_ = v___y_617_;
v___y_595_ = v___y_619_;
v___y_596_ = v___y_618_;
v___y_597_ = v___y_621_;
v___y_598_ = v___y_620_;
v_default_599_ = v_a_636_;
goto v___jp_590_;
}
}
}
v___jp_639_:
{
lean_object* v___x_647_; lean_object* v_pr_648_; uint8_t v___x_649_; 
v___x_647_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__9));
v_pr_648_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_589_, v___x_647_, v___x_638_);
v___x_649_ = lean_string_dec_eq(v_pr_648_, v___x_638_);
if (v___x_649_ == 0)
{
lean_object* v___x_650_; lean_object* v___x_651_; lean_object* v___x_652_; lean_object* v___x_653_; lean_object* v___x_654_; 
v___x_650_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__10));
v___x_651_ = lean_unsigned_to_nat(0u);
v___x_652_ = lean_box(0);
v___x_653_ = l_String_splitOnAux(v_pr_648_, v___x_650_, v___x_651_, v___x_651_, v___x_651_, v___x_652_);
lean_dec_ref(v_pr_648_);
v___x_654_ = lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_assumptions_spec__0(v___x_653_, v___x_652_);
if (lean_obj_tag(v___x_654_) == 0)
{
lean_object* v_a_655_; lean_object* v___x_657_; uint8_t v_isShared_658_; uint8_t v_isSharedCheck_662_; 
lean_dec(v_broadcastMeans_646_);
lean_dec(v___y_645_);
lean_dec(v___y_644_);
lean_dec(v___y_643_);
lean_dec(v___y_642_);
lean_dec(v___y_641_);
lean_dec(v___y_640_);
v_a_655_ = lean_ctor_get(v___x_654_, 0);
v_isSharedCheck_662_ = !lean_is_exclusive(v___x_654_);
if (v_isSharedCheck_662_ == 0)
{
v___x_657_ = v___x_654_;
v_isShared_658_ = v_isSharedCheck_662_;
goto v_resetjp_656_;
}
else
{
lean_inc(v_a_655_);
lean_dec(v___x_654_);
v___x_657_ = lean_box(0);
v_isShared_658_ = v_isSharedCheck_662_;
goto v_resetjp_656_;
}
v_resetjp_656_:
{
lean_object* v___x_660_; 
if (v_isShared_658_ == 0)
{
v___x_660_ = v___x_657_;
goto v_reusejp_659_;
}
else
{
lean_object* v_reuseFailAlloc_661_; 
v_reuseFailAlloc_661_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_661_, 0, v_a_655_);
v___x_660_ = v_reuseFailAlloc_661_;
goto v_reusejp_659_;
}
v_reusejp_659_:
{
return v___x_660_;
}
}
}
else
{
lean_object* v_a_663_; 
v_a_663_ = lean_ctor_get(v___x_654_, 0);
lean_inc(v_a_663_);
lean_dec_ref_known(v___x_654_, 1);
v___y_615_ = v___y_640_;
v___y_616_ = v___y_641_;
v___y_617_ = v___y_642_;
v___y_618_ = v___y_643_;
v___y_619_ = v_broadcastMeans_646_;
v___y_620_ = v___y_645_;
v___y_621_ = v___y_644_;
v_shares_622_ = v_a_663_;
goto v___jp_614_;
}
}
else
{
lean_object* v___x_664_; 
lean_dec_ref(v_pr_648_);
v___x_664_ = lean_box(0);
v___y_615_ = v___y_640_;
v___y_616_ = v___y_641_;
v___y_617_ = v___y_642_;
v___y_618_ = v___y_643_;
v___y_619_ = v_broadcastMeans_646_;
v___y_620_ = v___y_645_;
v___y_621_ = v___y_644_;
v_shares_622_ = v___x_664_;
goto v___jp_614_;
}
}
v___jp_665_:
{
lean_object* v___x_672_; lean_object* v_bm_673_; uint8_t v___x_674_; 
v___x_672_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__11));
v_bm_673_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_589_, v___x_672_, v___x_638_);
v___x_674_ = lean_string_dec_eq(v_bm_673_, v___x_638_);
if (v___x_674_ == 0)
{
lean_object* v___x_675_; lean_object* v___x_676_; lean_object* v___x_677_; lean_object* v___x_678_; lean_object* v___x_679_; 
v___x_675_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__10));
v___x_676_ = lean_unsigned_to_nat(0u);
v___x_677_ = lean_box(0);
v___x_678_ = l_String_splitOnAux(v_bm_673_, v___x_675_, v___x_676_, v___x_676_, v___x_676_, v___x_677_);
lean_dec_ref(v_bm_673_);
v___x_679_ = lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_assumptions_spec__1(v___x_678_, v___x_677_);
if (lean_obj_tag(v___x_679_) == 0)
{
lean_object* v_a_680_; lean_object* v___x_682_; uint8_t v_isShared_683_; uint8_t v_isSharedCheck_687_; 
lean_dec(v___y_671_);
lean_dec(v___y_670_);
lean_dec(v___y_669_);
lean_dec(v___y_668_);
lean_dec(v___y_667_);
lean_dec(v___y_666_);
v_a_680_ = lean_ctor_get(v___x_679_, 0);
v_isSharedCheck_687_ = !lean_is_exclusive(v___x_679_);
if (v_isSharedCheck_687_ == 0)
{
v___x_682_ = v___x_679_;
v_isShared_683_ = v_isSharedCheck_687_;
goto v_resetjp_681_;
}
else
{
lean_inc(v_a_680_);
lean_dec(v___x_679_);
v___x_682_ = lean_box(0);
v_isShared_683_ = v_isSharedCheck_687_;
goto v_resetjp_681_;
}
v_resetjp_681_:
{
lean_object* v___x_685_; 
if (v_isShared_683_ == 0)
{
v___x_685_ = v___x_682_;
goto v_reusejp_684_;
}
else
{
lean_object* v_reuseFailAlloc_686_; 
v_reuseFailAlloc_686_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_686_, 0, v_a_680_);
v___x_685_ = v_reuseFailAlloc_686_;
goto v_reusejp_684_;
}
v_reusejp_684_:
{
return v___x_685_;
}
}
}
else
{
lean_object* v_a_688_; 
v_a_688_ = lean_ctor_get(v___x_679_, 0);
lean_inc(v_a_688_);
lean_dec_ref_known(v___x_679_, 1);
v___y_640_ = v___y_666_;
v___y_641_ = v___y_667_;
v___y_642_ = v___y_668_;
v___y_643_ = v___y_669_;
v___y_644_ = v___y_671_;
v___y_645_ = v___y_670_;
v_broadcastMeans_646_ = v_a_688_;
goto v___jp_639_;
}
}
else
{
lean_object* v___x_689_; 
lean_dec_ref(v_bm_673_);
v___x_689_ = lean_box(0);
v___y_640_ = v___y_666_;
v___y_641_ = v___y_667_;
v___y_642_ = v___y_668_;
v___y_643_ = v___y_669_;
v___y_644_ = v___y_671_;
v___y_645_ = v___y_670_;
v_broadcastMeans_646_ = v___x_689_;
goto v___jp_639_;
}
}
v___jp_690_:
{
lean_object* v___x_697_; lean_object* v_cc_698_; uint8_t v___x_699_; 
v___x_697_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__12));
v_cc_698_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_589_, v___x_697_, v___y_691_);
v___x_699_ = lean_string_dec_eq(v_cc_698_, v___y_691_);
if (v___x_699_ == 0)
{
uint8_t v___x_700_; 
v___x_700_ = lean_string_dec_eq(v_cc_698_, v___x_638_);
if (v___x_700_ == 0)
{
lean_object* v___x_701_; lean_object* v___x_702_; lean_object* v___x_703_; lean_object* v___x_704_; lean_object* v___x_705_; 
v___x_701_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__10));
v___x_702_ = lean_unsigned_to_nat(0u);
v___x_703_ = lean_box(0);
v___x_704_ = l_String_splitOnAux(v_cc_698_, v___x_701_, v___x_702_, v___x_702_, v___x_702_, v___x_703_);
lean_dec_ref(v_cc_698_);
v___x_705_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_705_, 0, v___x_704_);
v___y_666_ = v___y_696_;
v___y_667_ = v___y_692_;
v___y_668_ = v___y_693_;
v___y_669_ = v___y_694_;
v___y_670_ = v___y_695_;
v___y_671_ = v___x_705_;
goto v___jp_665_;
}
else
{
lean_object* v___x_706_; 
lean_dec_ref(v_cc_698_);
v___x_706_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__13));
v___y_666_ = v___y_696_;
v___y_667_ = v___y_692_;
v___y_668_ = v___y_693_;
v___y_669_ = v___y_694_;
v___y_670_ = v___y_695_;
v___y_671_ = v___x_706_;
goto v___jp_665_;
}
}
else
{
lean_object* v___x_707_; 
lean_dec_ref(v_cc_698_);
v___x_707_ = lean_box(0);
v___y_666_ = v___y_696_;
v___y_667_ = v___y_692_;
v___y_668_ = v___y_693_;
v___y_669_ = v___y_694_;
v___y_670_ = v___y_695_;
v___y_671_ = v___x_707_;
goto v___jp_665_;
}
}
v___jp_708_:
{
lean_object* v___x_714_; lean_object* v_dt_715_; uint8_t v___x_716_; 
v___x_714_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__14));
v_dt_715_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_589_, v___x_714_, v___x_638_);
v___x_716_ = lean_string_dec_eq(v_dt_715_, v___x_638_);
if (v___x_716_ == 0)
{
lean_object* v___x_717_; lean_object* v___x_718_; lean_object* v___x_719_; lean_object* v___x_720_; 
v___x_717_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__10));
v___x_718_ = lean_unsigned_to_nat(0u);
v___x_719_ = lean_box(0);
v___x_720_ = l_String_splitOnAux(v_dt_715_, v___x_717_, v___x_718_, v___x_718_, v___x_718_, v___x_719_);
lean_dec_ref(v_dt_715_);
v___y_691_ = v___y_709_;
v___y_692_ = v___y_710_;
v___y_693_ = v___y_711_;
v___y_694_ = v___y_712_;
v___y_695_ = v___y_713_;
v___y_696_ = v___x_720_;
goto v___jp_690_;
}
else
{
lean_object* v___x_721_; 
lean_dec_ref(v_dt_715_);
v___x_721_ = lean_box(0);
v___y_691_ = v___y_709_;
v___y_692_ = v___y_710_;
v___y_693_ = v___y_711_;
v___y_694_ = v___y_712_;
v___y_695_ = v___y_713_;
v___y_696_ = v___x_721_;
goto v___jp_690_;
}
}
v___jp_722_:
{
lean_object* v___x_726_; lean_object* v___x_727_; lean_object* v_ic_728_; uint8_t v___x_729_; 
v___x_726_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__15));
v___x_727_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseOpt___closed__0));
v_ic_728_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_589_, v___x_726_, v___x_727_);
v___x_729_ = lean_string_dec_eq(v_ic_728_, v___x_727_);
if (v___x_729_ == 0)
{
uint8_t v___x_730_; 
v___x_730_ = lean_string_dec_eq(v_ic_728_, v___x_638_);
if (v___x_730_ == 0)
{
lean_object* v___x_731_; lean_object* v___x_732_; lean_object* v___x_733_; lean_object* v___x_734_; lean_object* v___x_735_; 
v___x_731_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__10));
v___x_732_ = lean_unsigned_to_nat(0u);
v___x_733_ = lean_box(0);
v___x_734_ = l_String_splitOnAux(v_ic_728_, v___x_731_, v___x_732_, v___x_732_, v___x_732_, v___x_733_);
lean_dec_ref(v_ic_728_);
v___x_735_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_735_, 0, v___x_734_);
v___y_709_ = v___x_727_;
v___y_710_ = v___y_723_;
v___y_711_ = v___y_725_;
v___y_712_ = v___y_724_;
v___y_713_ = v___x_735_;
goto v___jp_708_;
}
else
{
lean_object* v___x_736_; 
lean_dec_ref(v_ic_728_);
v___x_736_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__13));
v___y_709_ = v___x_727_;
v___y_710_ = v___y_723_;
v___y_711_ = v___y_725_;
v___y_712_ = v___y_724_;
v___y_713_ = v___x_736_;
goto v___jp_708_;
}
}
else
{
lean_object* v___x_737_; 
lean_dec_ref(v_ic_728_);
v___x_737_ = lean_box(0);
v___y_709_ = v___x_727_;
v___y_710_ = v___y_723_;
v___y_711_ = v___y_725_;
v___y_712_ = v___y_724_;
v___y_713_ = v___x_737_;
goto v___jp_708_;
}
}
v___jp_738_:
{
lean_object* v___x_741_; lean_object* v_uru_742_; uint8_t v___x_743_; 
v___x_741_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__16));
v_uru_742_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_589_, v___x_741_, v___x_638_);
v___x_743_ = lean_string_dec_eq(v_uru_742_, v___x_638_);
if (v___x_743_ == 0)
{
lean_object* v___x_744_; lean_object* v___x_745_; lean_object* v___x_746_; lean_object* v___x_747_; 
v___x_744_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__10));
v___x_745_ = lean_unsigned_to_nat(0u);
v___x_746_ = lean_box(0);
v___x_747_ = l_String_splitOnAux(v_uru_742_, v___x_744_, v___x_745_, v___x_745_, v___x_745_, v___x_746_);
lean_dec_ref(v_uru_742_);
v___y_723_ = v_updateRanks_740_;
v___y_724_ = v___y_739_;
v___y_725_ = v___x_747_;
goto v___jp_722_;
}
else
{
lean_object* v___x_748_; 
lean_dec_ref(v_uru_742_);
v___x_748_ = lean_box(0);
v___y_723_ = v_updateRanks_740_;
v___y_724_ = v___y_739_;
v___y_725_ = v___x_748_;
goto v___jp_722_;
}
}
v___jp_749_:
{
lean_object* v___x_751_; lean_object* v_ur_752_; uint8_t v___x_753_; 
v___x_751_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__17));
v_ur_752_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_589_, v___x_751_, v___x_638_);
v___x_753_ = lean_string_dec_eq(v_ur_752_, v___x_638_);
if (v___x_753_ == 0)
{
lean_object* v___x_754_; lean_object* v___x_755_; lean_object* v___x_756_; lean_object* v___x_757_; lean_object* v___x_758_; 
v___x_754_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__10));
v___x_755_ = lean_unsigned_to_nat(0u);
v___x_756_ = lean_box(0);
v___x_757_ = l_String_splitOnAux(v_ur_752_, v___x_754_, v___x_755_, v___x_755_, v___x_755_, v___x_756_);
lean_dec_ref(v_ur_752_);
v___x_758_ = lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_assumptions_spec__2(v___x_757_, v___x_756_);
if (lean_obj_tag(v___x_758_) == 0)
{
lean_object* v_a_759_; lean_object* v___x_761_; uint8_t v_isShared_762_; uint8_t v_isSharedCheck_766_; 
lean_dec(v_structures_750_);
v_a_759_ = lean_ctor_get(v___x_758_, 0);
v_isSharedCheck_766_ = !lean_is_exclusive(v___x_758_);
if (v_isSharedCheck_766_ == 0)
{
v___x_761_ = v___x_758_;
v_isShared_762_ = v_isSharedCheck_766_;
goto v_resetjp_760_;
}
else
{
lean_inc(v_a_759_);
lean_dec(v___x_758_);
v___x_761_ = lean_box(0);
v_isShared_762_ = v_isSharedCheck_766_;
goto v_resetjp_760_;
}
v_resetjp_760_:
{
lean_object* v___x_764_; 
if (v_isShared_762_ == 0)
{
v___x_764_ = v___x_761_;
goto v_reusejp_763_;
}
else
{
lean_object* v_reuseFailAlloc_765_; 
v_reuseFailAlloc_765_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_765_, 0, v_a_759_);
v___x_764_ = v_reuseFailAlloc_765_;
goto v_reusejp_763_;
}
v_reusejp_763_:
{
return v___x_764_;
}
}
}
else
{
lean_object* v_a_767_; 
v_a_767_ = lean_ctor_get(v___x_758_, 0);
lean_inc(v_a_767_);
lean_dec_ref_known(v___x_758_, 1);
v___y_739_ = v_structures_750_;
v_updateRanks_740_ = v_a_767_;
goto v___jp_738_;
}
}
else
{
lean_object* v___x_768_; 
lean_dec_ref(v_ur_752_);
v___x_768_ = lean_box(0);
v___y_739_ = v_structures_750_;
v_updateRanks_740_ = v___x_768_;
goto v___jp_738_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___boxed(lean_object* v_f_786_){
_start:
{
lean_object* v_res_787_; 
v_res_787_ = lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions(v_f_786_);
lean_dec(v_f_786_);
return v_res_787_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo(lean_object* v_f_836_){
_start:
{
lean_object* v___x_837_; lean_object* v___x_838_; 
v___x_837_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__0));
v___x_838_ = lp_TensorEngine_TensorEngine_Rules_Protocol_nat(v_f_836_, v___x_837_);
if (lean_obj_tag(v___x_838_) == 0)
{
lean_object* v_a_839_; lean_object* v___x_841_; uint8_t v_isShared_842_; uint8_t v_isSharedCheck_846_; 
v_a_839_ = lean_ctor_get(v___x_838_, 0);
v_isSharedCheck_846_ = !lean_is_exclusive(v___x_838_);
if (v_isSharedCheck_846_ == 0)
{
v___x_841_ = v___x_838_;
v_isShared_842_ = v_isSharedCheck_846_;
goto v_resetjp_840_;
}
else
{
lean_inc(v_a_839_);
lean_dec(v___x_838_);
v___x_841_ = lean_box(0);
v_isShared_842_ = v_isSharedCheck_846_;
goto v_resetjp_840_;
}
v_resetjp_840_:
{
lean_object* v___x_844_; 
if (v_isShared_842_ == 0)
{
v___x_844_ = v___x_841_;
goto v_reusejp_843_;
}
else
{
lean_object* v_reuseFailAlloc_845_; 
v_reuseFailAlloc_845_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_845_, 0, v_a_839_);
v___x_844_ = v_reuseFailAlloc_845_;
goto v_reusejp_843_;
}
v_reusejp_843_:
{
return v___x_844_;
}
}
}
else
{
lean_object* v_a_847_; lean_object* v___x_849_; uint8_t v_isShared_850_; uint8_t v_isSharedCheck_1238_; 
v_a_847_ = lean_ctor_get(v___x_838_, 0);
v_isSharedCheck_1238_ = !lean_is_exclusive(v___x_838_);
if (v_isSharedCheck_1238_ == 0)
{
v___x_849_ = v___x_838_;
v_isShared_850_ = v_isSharedCheck_1238_;
goto v_resetjp_848_;
}
else
{
lean_inc(v_a_847_);
lean_dec(v___x_838_);
v___x_849_ = lean_box(0);
v_isShared_850_ = v_isSharedCheck_1238_;
goto v_resetjp_848_;
}
v_resetjp_848_:
{
lean_object* v___x_851_; uint8_t v___x_852_; 
v___x_851_ = lean_unsigned_to_nat(2u);
v___x_852_ = lean_nat_dec_lt(v___x_851_, v_a_847_);
if (v___x_852_ == 0)
{
lean_object* v___x_853_; lean_object* v___x_854_; 
lean_del_object(v___x_849_);
v___x_853_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__1));
v___x_854_ = lp_TensorEngine_TensorEngine_Rules_Protocol_mono(v_f_836_, v___x_853_);
if (lean_obj_tag(v___x_854_) == 0)
{
lean_object* v_a_855_; lean_object* v___x_857_; uint8_t v_isShared_858_; uint8_t v_isSharedCheck_862_; 
lean_dec(v_a_847_);
v_a_855_ = lean_ctor_get(v___x_854_, 0);
v_isSharedCheck_862_ = !lean_is_exclusive(v___x_854_);
if (v_isSharedCheck_862_ == 0)
{
v___x_857_ = v___x_854_;
v_isShared_858_ = v_isSharedCheck_862_;
goto v_resetjp_856_;
}
else
{
lean_inc(v_a_855_);
lean_dec(v___x_854_);
v___x_857_ = lean_box(0);
v_isShared_858_ = v_isSharedCheck_862_;
goto v_resetjp_856_;
}
v_resetjp_856_:
{
lean_object* v___x_860_; 
if (v_isShared_858_ == 0)
{
v___x_860_ = v___x_857_;
goto v_reusejp_859_;
}
else
{
lean_object* v_reuseFailAlloc_861_; 
v_reuseFailAlloc_861_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_861_, 0, v_a_855_);
v___x_860_ = v_reuseFailAlloc_861_;
goto v_reusejp_859_;
}
v_reusejp_859_:
{
return v___x_860_;
}
}
}
else
{
lean_object* v_a_863_; lean_object* v___x_864_; lean_object* v___x_865_; 
v_a_863_ = lean_ctor_get(v___x_854_, 0);
lean_inc(v_a_863_);
lean_dec_ref_known(v___x_854_, 1);
v___x_864_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__2));
v___x_865_ = lp_TensorEngine_TensorEngine_Rules_Protocol_mono(v_f_836_, v___x_864_);
if (lean_obj_tag(v___x_865_) == 0)
{
lean_object* v_a_866_; lean_object* v___x_868_; uint8_t v_isShared_869_; uint8_t v_isSharedCheck_873_; 
lean_dec(v_a_863_);
lean_dec(v_a_847_);
v_a_866_ = lean_ctor_get(v___x_865_, 0);
v_isSharedCheck_873_ = !lean_is_exclusive(v___x_865_);
if (v_isSharedCheck_873_ == 0)
{
v___x_868_ = v___x_865_;
v_isShared_869_ = v_isSharedCheck_873_;
goto v_resetjp_867_;
}
else
{
lean_inc(v_a_866_);
lean_dec(v___x_865_);
v___x_868_ = lean_box(0);
v_isShared_869_ = v_isSharedCheck_873_;
goto v_resetjp_867_;
}
v_resetjp_867_:
{
lean_object* v___x_871_; 
if (v_isShared_869_ == 0)
{
v___x_871_ = v___x_868_;
goto v_reusejp_870_;
}
else
{
lean_object* v_reuseFailAlloc_872_; 
v_reuseFailAlloc_872_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_872_, 0, v_a_866_);
v___x_871_ = v_reuseFailAlloc_872_;
goto v_reusejp_870_;
}
v_reusejp_870_:
{
return v___x_871_;
}
}
}
else
{
lean_object* v_a_874_; lean_object* v___x_875_; lean_object* v___x_876_; 
v_a_874_ = lean_ctor_get(v___x_865_, 0);
lean_inc(v_a_874_);
lean_dec_ref_known(v___x_865_, 1);
v___x_875_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__3));
v___x_876_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_836_, v___x_875_);
if (lean_obj_tag(v___x_876_) == 0)
{
lean_object* v_a_877_; lean_object* v___x_879_; uint8_t v_isShared_880_; uint8_t v_isSharedCheck_884_; 
lean_dec(v_a_874_);
lean_dec(v_a_863_);
lean_dec(v_a_847_);
v_a_877_ = lean_ctor_get(v___x_876_, 0);
v_isSharedCheck_884_ = !lean_is_exclusive(v___x_876_);
if (v_isSharedCheck_884_ == 0)
{
v___x_879_ = v___x_876_;
v_isShared_880_ = v_isSharedCheck_884_;
goto v_resetjp_878_;
}
else
{
lean_inc(v_a_877_);
lean_dec(v___x_876_);
v___x_879_ = lean_box(0);
v_isShared_880_ = v_isSharedCheck_884_;
goto v_resetjp_878_;
}
v_resetjp_878_:
{
lean_object* v___x_882_; 
if (v_isShared_880_ == 0)
{
v___x_882_ = v___x_879_;
goto v_reusejp_881_;
}
else
{
lean_object* v_reuseFailAlloc_883_; 
v_reuseFailAlloc_883_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_883_, 0, v_a_877_);
v___x_882_ = v_reuseFailAlloc_883_;
goto v_reusejp_881_;
}
v_reusejp_881_:
{
return v___x_882_;
}
}
}
else
{
lean_object* v_a_885_; lean_object* v___x_886_; lean_object* v___x_887_; 
v_a_885_ = lean_ctor_get(v___x_876_, 0);
lean_inc(v_a_885_);
lean_dec_ref_known(v___x_876_, 1);
v___x_886_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__4));
v___x_887_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_836_, v___x_886_);
if (lean_obj_tag(v___x_887_) == 0)
{
lean_object* v_a_888_; lean_object* v___x_890_; uint8_t v_isShared_891_; uint8_t v_isSharedCheck_895_; 
lean_dec(v_a_885_);
lean_dec(v_a_874_);
lean_dec(v_a_863_);
lean_dec(v_a_847_);
v_a_888_ = lean_ctor_get(v___x_887_, 0);
v_isSharedCheck_895_ = !lean_is_exclusive(v___x_887_);
if (v_isSharedCheck_895_ == 0)
{
v___x_890_ = v___x_887_;
v_isShared_891_ = v_isSharedCheck_895_;
goto v_resetjp_889_;
}
else
{
lean_inc(v_a_888_);
lean_dec(v___x_887_);
v___x_890_ = lean_box(0);
v_isShared_891_ = v_isSharedCheck_895_;
goto v_resetjp_889_;
}
v_resetjp_889_:
{
lean_object* v___x_893_; 
if (v_isShared_891_ == 0)
{
v___x_893_ = v___x_890_;
goto v_reusejp_892_;
}
else
{
lean_object* v_reuseFailAlloc_894_; 
v_reuseFailAlloc_894_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_894_, 0, v_a_888_);
v___x_893_ = v_reuseFailAlloc_894_;
goto v_reusejp_892_;
}
v_reusejp_892_:
{
return v___x_893_;
}
}
}
else
{
lean_object* v_a_896_; lean_object* v___x_897_; lean_object* v___x_898_; 
v_a_896_ = lean_ctor_get(v___x_887_, 0);
lean_inc(v_a_896_);
lean_dec_ref_known(v___x_887_, 1);
v___x_897_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__5));
v___x_898_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_836_, v___x_897_);
if (lean_obj_tag(v___x_898_) == 0)
{
lean_object* v_a_899_; lean_object* v___x_901_; uint8_t v_isShared_902_; uint8_t v_isSharedCheck_906_; 
lean_dec(v_a_896_);
lean_dec(v_a_885_);
lean_dec(v_a_874_);
lean_dec(v_a_863_);
lean_dec(v_a_847_);
v_a_899_ = lean_ctor_get(v___x_898_, 0);
v_isSharedCheck_906_ = !lean_is_exclusive(v___x_898_);
if (v_isSharedCheck_906_ == 0)
{
v___x_901_ = v___x_898_;
v_isShared_902_ = v_isSharedCheck_906_;
goto v_resetjp_900_;
}
else
{
lean_inc(v_a_899_);
lean_dec(v___x_898_);
v___x_901_ = lean_box(0);
v_isShared_902_ = v_isSharedCheck_906_;
goto v_resetjp_900_;
}
v_resetjp_900_:
{
lean_object* v___x_904_; 
if (v_isShared_902_ == 0)
{
v___x_904_ = v___x_901_;
goto v_reusejp_903_;
}
else
{
lean_object* v_reuseFailAlloc_905_; 
v_reuseFailAlloc_905_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_905_, 0, v_a_899_);
v___x_904_ = v_reuseFailAlloc_905_;
goto v_reusejp_903_;
}
v_reusejp_903_:
{
return v___x_904_;
}
}
}
else
{
lean_object* v_a_907_; lean_object* v___x_908_; lean_object* v___x_909_; 
v_a_907_ = lean_ctor_get(v___x_898_, 0);
lean_inc(v_a_907_);
lean_dec_ref_known(v___x_898_, 1);
v___x_908_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__6));
v___x_909_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_836_, v___x_908_);
if (lean_obj_tag(v___x_909_) == 0)
{
lean_object* v_a_910_; lean_object* v___x_912_; uint8_t v_isShared_913_; uint8_t v_isSharedCheck_917_; 
lean_dec(v_a_907_);
lean_dec(v_a_896_);
lean_dec(v_a_885_);
lean_dec(v_a_874_);
lean_dec(v_a_863_);
lean_dec(v_a_847_);
v_a_910_ = lean_ctor_get(v___x_909_, 0);
v_isSharedCheck_917_ = !lean_is_exclusive(v___x_909_);
if (v_isSharedCheck_917_ == 0)
{
v___x_912_ = v___x_909_;
v_isShared_913_ = v_isSharedCheck_917_;
goto v_resetjp_911_;
}
else
{
lean_inc(v_a_910_);
lean_dec(v___x_909_);
v___x_912_ = lean_box(0);
v_isShared_913_ = v_isSharedCheck_917_;
goto v_resetjp_911_;
}
v_resetjp_911_:
{
lean_object* v___x_915_; 
if (v_isShared_913_ == 0)
{
v___x_915_ = v___x_912_;
goto v_reusejp_914_;
}
else
{
lean_object* v_reuseFailAlloc_916_; 
v_reuseFailAlloc_916_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_916_, 0, v_a_910_);
v___x_915_ = v_reuseFailAlloc_916_;
goto v_reusejp_914_;
}
v_reusejp_914_:
{
return v___x_915_;
}
}
}
else
{
lean_object* v_a_918_; lean_object* v___x_919_; lean_object* v___x_920_; 
v_a_918_ = lean_ctor_get(v___x_909_, 0);
lean_inc(v_a_918_);
lean_dec_ref_known(v___x_909_, 1);
v___x_919_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__7));
v___x_920_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_836_, v___x_919_);
if (lean_obj_tag(v___x_920_) == 0)
{
lean_object* v_a_921_; lean_object* v___x_923_; uint8_t v_isShared_924_; uint8_t v_isSharedCheck_928_; 
lean_dec(v_a_918_);
lean_dec(v_a_907_);
lean_dec(v_a_896_);
lean_dec(v_a_885_);
lean_dec(v_a_874_);
lean_dec(v_a_863_);
lean_dec(v_a_847_);
v_a_921_ = lean_ctor_get(v___x_920_, 0);
v_isSharedCheck_928_ = !lean_is_exclusive(v___x_920_);
if (v_isSharedCheck_928_ == 0)
{
v___x_923_ = v___x_920_;
v_isShared_924_ = v_isSharedCheck_928_;
goto v_resetjp_922_;
}
else
{
lean_inc(v_a_921_);
lean_dec(v___x_920_);
v___x_923_ = lean_box(0);
v_isShared_924_ = v_isSharedCheck_928_;
goto v_resetjp_922_;
}
v_resetjp_922_:
{
lean_object* v___x_926_; 
if (v_isShared_924_ == 0)
{
v___x_926_ = v___x_923_;
goto v_reusejp_925_;
}
else
{
lean_object* v_reuseFailAlloc_927_; 
v_reuseFailAlloc_927_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_927_, 0, v_a_921_);
v___x_926_ = v_reuseFailAlloc_927_;
goto v_reusejp_925_;
}
v_reusejp_925_:
{
return v___x_926_;
}
}
}
else
{
lean_object* v_a_929_; lean_object* v___x_930_; lean_object* v___x_931_; 
v_a_929_ = lean_ctor_get(v___x_920_, 0);
lean_inc(v_a_929_);
lean_dec_ref_known(v___x_920_, 1);
v___x_930_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__8));
v___x_931_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_836_, v___x_930_);
if (lean_obj_tag(v___x_931_) == 0)
{
lean_object* v_a_932_; lean_object* v___x_934_; uint8_t v_isShared_935_; uint8_t v_isSharedCheck_939_; 
lean_dec(v_a_929_);
lean_dec(v_a_918_);
lean_dec(v_a_907_);
lean_dec(v_a_896_);
lean_dec(v_a_885_);
lean_dec(v_a_874_);
lean_dec(v_a_863_);
lean_dec(v_a_847_);
v_a_932_ = lean_ctor_get(v___x_931_, 0);
v_isSharedCheck_939_ = !lean_is_exclusive(v___x_931_);
if (v_isSharedCheck_939_ == 0)
{
v___x_934_ = v___x_931_;
v_isShared_935_ = v_isSharedCheck_939_;
goto v_resetjp_933_;
}
else
{
lean_inc(v_a_932_);
lean_dec(v___x_931_);
v___x_934_ = lean_box(0);
v_isShared_935_ = v_isSharedCheck_939_;
goto v_resetjp_933_;
}
v_resetjp_933_:
{
lean_object* v___x_937_; 
if (v_isShared_935_ == 0)
{
v___x_937_ = v___x_934_;
goto v_reusejp_936_;
}
else
{
lean_object* v_reuseFailAlloc_938_; 
v_reuseFailAlloc_938_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_938_, 0, v_a_932_);
v___x_937_ = v_reuseFailAlloc_938_;
goto v_reusejp_936_;
}
v_reusejp_936_:
{
return v___x_937_;
}
}
}
else
{
lean_object* v_a_940_; lean_object* v___x_941_; lean_object* v___x_942_; 
v_a_940_ = lean_ctor_get(v___x_931_, 0);
lean_inc(v_a_940_);
lean_dec_ref_known(v___x_931_, 1);
v___x_941_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__9));
v___x_942_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_836_, v___x_941_);
if (lean_obj_tag(v___x_942_) == 0)
{
lean_object* v_a_943_; lean_object* v___x_945_; uint8_t v_isShared_946_; uint8_t v_isSharedCheck_950_; 
lean_dec(v_a_940_);
lean_dec(v_a_929_);
lean_dec(v_a_918_);
lean_dec(v_a_907_);
lean_dec(v_a_896_);
lean_dec(v_a_885_);
lean_dec(v_a_874_);
lean_dec(v_a_863_);
lean_dec(v_a_847_);
v_a_943_ = lean_ctor_get(v___x_942_, 0);
v_isSharedCheck_950_ = !lean_is_exclusive(v___x_942_);
if (v_isSharedCheck_950_ == 0)
{
v___x_945_ = v___x_942_;
v_isShared_946_ = v_isSharedCheck_950_;
goto v_resetjp_944_;
}
else
{
lean_inc(v_a_943_);
lean_dec(v___x_942_);
v___x_945_ = lean_box(0);
v_isShared_946_ = v_isSharedCheck_950_;
goto v_resetjp_944_;
}
v_resetjp_944_:
{
lean_object* v___x_948_; 
if (v_isShared_946_ == 0)
{
v___x_948_ = v___x_945_;
goto v_reusejp_947_;
}
else
{
lean_object* v_reuseFailAlloc_949_; 
v_reuseFailAlloc_949_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_949_, 0, v_a_943_);
v___x_948_ = v_reuseFailAlloc_949_;
goto v_reusejp_947_;
}
v_reusejp_947_:
{
return v___x_948_;
}
}
}
else
{
lean_object* v_a_951_; lean_object* v___x_952_; lean_object* v___x_953_; 
v_a_951_ = lean_ctor_get(v___x_942_, 0);
lean_inc(v_a_951_);
lean_dec_ref_known(v___x_942_, 1);
v___x_952_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__10));
v___x_953_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_836_, v___x_952_);
if (lean_obj_tag(v___x_953_) == 0)
{
lean_object* v_a_954_; lean_object* v___x_956_; uint8_t v_isShared_957_; uint8_t v_isSharedCheck_961_; 
lean_dec(v_a_951_);
lean_dec(v_a_940_);
lean_dec(v_a_929_);
lean_dec(v_a_918_);
lean_dec(v_a_907_);
lean_dec(v_a_896_);
lean_dec(v_a_885_);
lean_dec(v_a_874_);
lean_dec(v_a_863_);
lean_dec(v_a_847_);
v_a_954_ = lean_ctor_get(v___x_953_, 0);
v_isSharedCheck_961_ = !lean_is_exclusive(v___x_953_);
if (v_isSharedCheck_961_ == 0)
{
v___x_956_ = v___x_953_;
v_isShared_957_ = v_isSharedCheck_961_;
goto v_resetjp_955_;
}
else
{
lean_inc(v_a_954_);
lean_dec(v___x_953_);
v___x_956_ = lean_box(0);
v_isShared_957_ = v_isSharedCheck_961_;
goto v_resetjp_955_;
}
v_resetjp_955_:
{
lean_object* v___x_959_; 
if (v_isShared_957_ == 0)
{
v___x_959_ = v___x_956_;
goto v_reusejp_958_;
}
else
{
lean_object* v_reuseFailAlloc_960_; 
v_reuseFailAlloc_960_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_960_, 0, v_a_954_);
v___x_959_ = v_reuseFailAlloc_960_;
goto v_reusejp_958_;
}
v_reusejp_958_:
{
return v___x_959_;
}
}
}
else
{
lean_object* v_a_962_; lean_object* v___x_963_; lean_object* v___x_964_; 
v_a_962_ = lean_ctor_get(v___x_953_, 0);
lean_inc(v_a_962_);
lean_dec_ref_known(v___x_953_, 1);
v___x_963_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__11));
v___x_964_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_836_, v___x_963_);
if (lean_obj_tag(v___x_964_) == 0)
{
lean_object* v_a_965_; lean_object* v___x_967_; uint8_t v_isShared_968_; uint8_t v_isSharedCheck_972_; 
lean_dec(v_a_962_);
lean_dec(v_a_951_);
lean_dec(v_a_940_);
lean_dec(v_a_929_);
lean_dec(v_a_918_);
lean_dec(v_a_907_);
lean_dec(v_a_896_);
lean_dec(v_a_885_);
lean_dec(v_a_874_);
lean_dec(v_a_863_);
lean_dec(v_a_847_);
v_a_965_ = lean_ctor_get(v___x_964_, 0);
v_isSharedCheck_972_ = !lean_is_exclusive(v___x_964_);
if (v_isSharedCheck_972_ == 0)
{
v___x_967_ = v___x_964_;
v_isShared_968_ = v_isSharedCheck_972_;
goto v_resetjp_966_;
}
else
{
lean_inc(v_a_965_);
lean_dec(v___x_964_);
v___x_967_ = lean_box(0);
v_isShared_968_ = v_isSharedCheck_972_;
goto v_resetjp_966_;
}
v_resetjp_966_:
{
lean_object* v___x_970_; 
if (v_isShared_968_ == 0)
{
v___x_970_ = v___x_967_;
goto v_reusejp_969_;
}
else
{
lean_object* v_reuseFailAlloc_971_; 
v_reuseFailAlloc_971_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_971_, 0, v_a_965_);
v___x_970_ = v_reuseFailAlloc_971_;
goto v_reusejp_969_;
}
v_reusejp_969_:
{
return v___x_970_;
}
}
}
else
{
lean_object* v_a_973_; lean_object* v___x_974_; lean_object* v___x_975_; 
v_a_973_ = lean_ctor_get(v___x_964_, 0);
lean_inc(v_a_973_);
lean_dec_ref_known(v___x_964_, 1);
v___x_974_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__12));
v___x_975_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_836_, v___x_974_);
if (lean_obj_tag(v___x_975_) == 0)
{
lean_object* v_a_976_; lean_object* v___x_978_; uint8_t v_isShared_979_; uint8_t v_isSharedCheck_983_; 
lean_dec(v_a_973_);
lean_dec(v_a_962_);
lean_dec(v_a_951_);
lean_dec(v_a_940_);
lean_dec(v_a_929_);
lean_dec(v_a_918_);
lean_dec(v_a_907_);
lean_dec(v_a_896_);
lean_dec(v_a_885_);
lean_dec(v_a_874_);
lean_dec(v_a_863_);
lean_dec(v_a_847_);
v_a_976_ = lean_ctor_get(v___x_975_, 0);
v_isSharedCheck_983_ = !lean_is_exclusive(v___x_975_);
if (v_isSharedCheck_983_ == 0)
{
v___x_978_ = v___x_975_;
v_isShared_979_ = v_isSharedCheck_983_;
goto v_resetjp_977_;
}
else
{
lean_inc(v_a_976_);
lean_dec(v___x_975_);
v___x_978_ = lean_box(0);
v_isShared_979_ = v_isSharedCheck_983_;
goto v_resetjp_977_;
}
v_resetjp_977_:
{
lean_object* v___x_981_; 
if (v_isShared_979_ == 0)
{
v___x_981_ = v___x_978_;
goto v_reusejp_980_;
}
else
{
lean_object* v_reuseFailAlloc_982_; 
v_reuseFailAlloc_982_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_982_, 0, v_a_976_);
v___x_981_ = v_reuseFailAlloc_982_;
goto v_reusejp_980_;
}
v_reusejp_980_:
{
return v___x_981_;
}
}
}
else
{
lean_object* v_a_984_; lean_object* v___x_985_; lean_object* v___x_986_; 
v_a_984_ = lean_ctor_get(v___x_975_, 0);
lean_inc(v_a_984_);
lean_dec_ref_known(v___x_975_, 1);
v___x_985_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__13));
v___x_986_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_836_, v___x_985_);
if (lean_obj_tag(v___x_986_) == 0)
{
lean_object* v_a_987_; lean_object* v___x_989_; uint8_t v_isShared_990_; uint8_t v_isSharedCheck_994_; 
lean_dec(v_a_984_);
lean_dec(v_a_973_);
lean_dec(v_a_962_);
lean_dec(v_a_951_);
lean_dec(v_a_940_);
lean_dec(v_a_929_);
lean_dec(v_a_918_);
lean_dec(v_a_907_);
lean_dec(v_a_896_);
lean_dec(v_a_885_);
lean_dec(v_a_874_);
lean_dec(v_a_863_);
lean_dec(v_a_847_);
v_a_987_ = lean_ctor_get(v___x_986_, 0);
v_isSharedCheck_994_ = !lean_is_exclusive(v___x_986_);
if (v_isSharedCheck_994_ == 0)
{
v___x_989_ = v___x_986_;
v_isShared_990_ = v_isSharedCheck_994_;
goto v_resetjp_988_;
}
else
{
lean_inc(v_a_987_);
lean_dec(v___x_986_);
v___x_989_ = lean_box(0);
v_isShared_990_ = v_isSharedCheck_994_;
goto v_resetjp_988_;
}
v_resetjp_988_:
{
lean_object* v___x_992_; 
if (v_isShared_990_ == 0)
{
v___x_992_ = v___x_989_;
goto v_reusejp_991_;
}
else
{
lean_object* v_reuseFailAlloc_993_; 
v_reuseFailAlloc_993_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_993_, 0, v_a_987_);
v___x_992_ = v_reuseFailAlloc_993_;
goto v_reusejp_991_;
}
v_reusejp_991_:
{
return v___x_992_;
}
}
}
else
{
lean_object* v_a_995_; lean_object* v___x_996_; lean_object* v___x_997_; 
v_a_995_ = lean_ctor_get(v___x_986_, 0);
lean_inc(v_a_995_);
lean_dec_ref_known(v___x_986_, 1);
v___x_996_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__14));
v___x_997_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_836_, v___x_996_);
if (lean_obj_tag(v___x_997_) == 0)
{
lean_object* v_a_998_; lean_object* v___x_1000_; uint8_t v_isShared_1001_; uint8_t v_isSharedCheck_1005_; 
lean_dec(v_a_995_);
lean_dec(v_a_984_);
lean_dec(v_a_973_);
lean_dec(v_a_962_);
lean_dec(v_a_951_);
lean_dec(v_a_940_);
lean_dec(v_a_929_);
lean_dec(v_a_918_);
lean_dec(v_a_907_);
lean_dec(v_a_896_);
lean_dec(v_a_885_);
lean_dec(v_a_874_);
lean_dec(v_a_863_);
lean_dec(v_a_847_);
v_a_998_ = lean_ctor_get(v___x_997_, 0);
v_isSharedCheck_1005_ = !lean_is_exclusive(v___x_997_);
if (v_isSharedCheck_1005_ == 0)
{
v___x_1000_ = v___x_997_;
v_isShared_1001_ = v_isSharedCheck_1005_;
goto v_resetjp_999_;
}
else
{
lean_inc(v_a_998_);
lean_dec(v___x_997_);
v___x_1000_ = lean_box(0);
v_isShared_1001_ = v_isSharedCheck_1005_;
goto v_resetjp_999_;
}
v_resetjp_999_:
{
lean_object* v___x_1003_; 
if (v_isShared_1001_ == 0)
{
v___x_1003_ = v___x_1000_;
goto v_reusejp_1002_;
}
else
{
lean_object* v_reuseFailAlloc_1004_; 
v_reuseFailAlloc_1004_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1004_, 0, v_a_998_);
v___x_1003_ = v_reuseFailAlloc_1004_;
goto v_reusejp_1002_;
}
v_reusejp_1002_:
{
return v___x_1003_;
}
}
}
else
{
lean_object* v_a_1006_; lean_object* v___x_1007_; lean_object* v___x_1008_; 
v_a_1006_ = lean_ctor_get(v___x_997_, 0);
lean_inc(v_a_1006_);
lean_dec_ref_known(v___x_997_, 1);
v___x_1007_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__15));
v___x_1008_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_836_, v___x_1007_);
if (lean_obj_tag(v___x_1008_) == 0)
{
lean_object* v_a_1009_; lean_object* v___x_1011_; uint8_t v_isShared_1012_; uint8_t v_isSharedCheck_1016_; 
lean_dec(v_a_1006_);
lean_dec(v_a_995_);
lean_dec(v_a_984_);
lean_dec(v_a_973_);
lean_dec(v_a_962_);
lean_dec(v_a_951_);
lean_dec(v_a_940_);
lean_dec(v_a_929_);
lean_dec(v_a_918_);
lean_dec(v_a_907_);
lean_dec(v_a_896_);
lean_dec(v_a_885_);
lean_dec(v_a_874_);
lean_dec(v_a_863_);
lean_dec(v_a_847_);
v_a_1009_ = lean_ctor_get(v___x_1008_, 0);
v_isSharedCheck_1016_ = !lean_is_exclusive(v___x_1008_);
if (v_isSharedCheck_1016_ == 0)
{
v___x_1011_ = v___x_1008_;
v_isShared_1012_ = v_isSharedCheck_1016_;
goto v_resetjp_1010_;
}
else
{
lean_inc(v_a_1009_);
lean_dec(v___x_1008_);
v___x_1011_ = lean_box(0);
v_isShared_1012_ = v_isSharedCheck_1016_;
goto v_resetjp_1010_;
}
v_resetjp_1010_:
{
lean_object* v___x_1014_; 
if (v_isShared_1012_ == 0)
{
v___x_1014_ = v___x_1011_;
goto v_reusejp_1013_;
}
else
{
lean_object* v_reuseFailAlloc_1015_; 
v_reuseFailAlloc_1015_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1015_, 0, v_a_1009_);
v___x_1014_ = v_reuseFailAlloc_1015_;
goto v_reusejp_1013_;
}
v_reusejp_1013_:
{
return v___x_1014_;
}
}
}
else
{
lean_object* v_a_1017_; lean_object* v___x_1018_; lean_object* v___x_1019_; 
v_a_1017_ = lean_ctor_get(v___x_1008_, 0);
lean_inc(v_a_1017_);
lean_dec_ref_known(v___x_1008_, 1);
v___x_1018_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__16));
v___x_1019_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_836_, v___x_1018_);
if (lean_obj_tag(v___x_1019_) == 0)
{
lean_object* v_a_1020_; lean_object* v___x_1022_; uint8_t v_isShared_1023_; uint8_t v_isSharedCheck_1027_; 
lean_dec(v_a_1017_);
lean_dec(v_a_1006_);
lean_dec(v_a_995_);
lean_dec(v_a_984_);
lean_dec(v_a_973_);
lean_dec(v_a_962_);
lean_dec(v_a_951_);
lean_dec(v_a_940_);
lean_dec(v_a_929_);
lean_dec(v_a_918_);
lean_dec(v_a_907_);
lean_dec(v_a_896_);
lean_dec(v_a_885_);
lean_dec(v_a_874_);
lean_dec(v_a_863_);
lean_dec(v_a_847_);
v_a_1020_ = lean_ctor_get(v___x_1019_, 0);
v_isSharedCheck_1027_ = !lean_is_exclusive(v___x_1019_);
if (v_isSharedCheck_1027_ == 0)
{
v___x_1022_ = v___x_1019_;
v_isShared_1023_ = v_isSharedCheck_1027_;
goto v_resetjp_1021_;
}
else
{
lean_inc(v_a_1020_);
lean_dec(v___x_1019_);
v___x_1022_ = lean_box(0);
v_isShared_1023_ = v_isSharedCheck_1027_;
goto v_resetjp_1021_;
}
v_resetjp_1021_:
{
lean_object* v___x_1025_; 
if (v_isShared_1023_ == 0)
{
v___x_1025_ = v___x_1022_;
goto v_reusejp_1024_;
}
else
{
lean_object* v_reuseFailAlloc_1026_; 
v_reuseFailAlloc_1026_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1026_, 0, v_a_1020_);
v___x_1025_ = v_reuseFailAlloc_1026_;
goto v_reusejp_1024_;
}
v_reusejp_1024_:
{
return v___x_1025_;
}
}
}
else
{
lean_object* v_a_1028_; lean_object* v___x_1029_; lean_object* v___x_1030_; 
v_a_1028_ = lean_ctor_get(v___x_1019_, 0);
lean_inc(v_a_1028_);
lean_dec_ref_known(v___x_1019_, 1);
v___x_1029_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__17));
v___x_1030_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_836_, v___x_1029_);
if (lean_obj_tag(v___x_1030_) == 0)
{
lean_object* v_a_1031_; lean_object* v___x_1033_; uint8_t v_isShared_1034_; uint8_t v_isSharedCheck_1038_; 
lean_dec(v_a_1028_);
lean_dec(v_a_1017_);
lean_dec(v_a_1006_);
lean_dec(v_a_995_);
lean_dec(v_a_984_);
lean_dec(v_a_973_);
lean_dec(v_a_962_);
lean_dec(v_a_951_);
lean_dec(v_a_940_);
lean_dec(v_a_929_);
lean_dec(v_a_918_);
lean_dec(v_a_907_);
lean_dec(v_a_896_);
lean_dec(v_a_885_);
lean_dec(v_a_874_);
lean_dec(v_a_863_);
lean_dec(v_a_847_);
v_a_1031_ = lean_ctor_get(v___x_1030_, 0);
v_isSharedCheck_1038_ = !lean_is_exclusive(v___x_1030_);
if (v_isSharedCheck_1038_ == 0)
{
v___x_1033_ = v___x_1030_;
v_isShared_1034_ = v_isSharedCheck_1038_;
goto v_resetjp_1032_;
}
else
{
lean_inc(v_a_1031_);
lean_dec(v___x_1030_);
v___x_1033_ = lean_box(0);
v_isShared_1034_ = v_isSharedCheck_1038_;
goto v_resetjp_1032_;
}
v_resetjp_1032_:
{
lean_object* v___x_1036_; 
if (v_isShared_1034_ == 0)
{
v___x_1036_ = v___x_1033_;
goto v_reusejp_1035_;
}
else
{
lean_object* v_reuseFailAlloc_1037_; 
v_reuseFailAlloc_1037_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1037_, 0, v_a_1031_);
v___x_1036_ = v_reuseFailAlloc_1037_;
goto v_reusejp_1035_;
}
v_reusejp_1035_:
{
return v___x_1036_;
}
}
}
else
{
lean_object* v_a_1039_; lean_object* v___x_1040_; lean_object* v___x_1041_; 
v_a_1039_ = lean_ctor_get(v___x_1030_, 0);
lean_inc(v_a_1039_);
lean_dec_ref_known(v___x_1030_, 1);
v___x_1040_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__18));
v___x_1041_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_836_, v___x_1040_);
if (lean_obj_tag(v___x_1041_) == 0)
{
lean_object* v_a_1042_; lean_object* v___x_1044_; uint8_t v_isShared_1045_; uint8_t v_isSharedCheck_1049_; 
lean_dec(v_a_1039_);
lean_dec(v_a_1028_);
lean_dec(v_a_1017_);
lean_dec(v_a_1006_);
lean_dec(v_a_995_);
lean_dec(v_a_984_);
lean_dec(v_a_973_);
lean_dec(v_a_962_);
lean_dec(v_a_951_);
lean_dec(v_a_940_);
lean_dec(v_a_929_);
lean_dec(v_a_918_);
lean_dec(v_a_907_);
lean_dec(v_a_896_);
lean_dec(v_a_885_);
lean_dec(v_a_874_);
lean_dec(v_a_863_);
lean_dec(v_a_847_);
v_a_1042_ = lean_ctor_get(v___x_1041_, 0);
v_isSharedCheck_1049_ = !lean_is_exclusive(v___x_1041_);
if (v_isSharedCheck_1049_ == 0)
{
v___x_1044_ = v___x_1041_;
v_isShared_1045_ = v_isSharedCheck_1049_;
goto v_resetjp_1043_;
}
else
{
lean_inc(v_a_1042_);
lean_dec(v___x_1041_);
v___x_1044_ = lean_box(0);
v_isShared_1045_ = v_isSharedCheck_1049_;
goto v_resetjp_1043_;
}
v_resetjp_1043_:
{
lean_object* v___x_1047_; 
if (v_isShared_1045_ == 0)
{
v___x_1047_ = v___x_1044_;
goto v_reusejp_1046_;
}
else
{
lean_object* v_reuseFailAlloc_1048_; 
v_reuseFailAlloc_1048_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1048_, 0, v_a_1042_);
v___x_1047_ = v_reuseFailAlloc_1048_;
goto v_reusejp_1046_;
}
v_reusejp_1046_:
{
return v___x_1047_;
}
}
}
else
{
lean_object* v_a_1050_; lean_object* v___x_1051_; lean_object* v___x_1052_; 
v_a_1050_ = lean_ctor_get(v___x_1041_, 0);
lean_inc(v_a_1050_);
lean_dec_ref_known(v___x_1041_, 1);
v___x_1051_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__19));
v___x_1052_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_836_, v___x_1051_);
if (lean_obj_tag(v___x_1052_) == 0)
{
lean_object* v_a_1053_; lean_object* v___x_1055_; uint8_t v_isShared_1056_; uint8_t v_isSharedCheck_1060_; 
lean_dec(v_a_1050_);
lean_dec(v_a_1039_);
lean_dec(v_a_1028_);
lean_dec(v_a_1017_);
lean_dec(v_a_1006_);
lean_dec(v_a_995_);
lean_dec(v_a_984_);
lean_dec(v_a_973_);
lean_dec(v_a_962_);
lean_dec(v_a_951_);
lean_dec(v_a_940_);
lean_dec(v_a_929_);
lean_dec(v_a_918_);
lean_dec(v_a_907_);
lean_dec(v_a_896_);
lean_dec(v_a_885_);
lean_dec(v_a_874_);
lean_dec(v_a_863_);
lean_dec(v_a_847_);
v_a_1053_ = lean_ctor_get(v___x_1052_, 0);
v_isSharedCheck_1060_ = !lean_is_exclusive(v___x_1052_);
if (v_isSharedCheck_1060_ == 0)
{
v___x_1055_ = v___x_1052_;
v_isShared_1056_ = v_isSharedCheck_1060_;
goto v_resetjp_1054_;
}
else
{
lean_inc(v_a_1053_);
lean_dec(v___x_1052_);
v___x_1055_ = lean_box(0);
v_isShared_1056_ = v_isSharedCheck_1060_;
goto v_resetjp_1054_;
}
v_resetjp_1054_:
{
lean_object* v___x_1058_; 
if (v_isShared_1056_ == 0)
{
v___x_1058_ = v___x_1055_;
goto v_reusejp_1057_;
}
else
{
lean_object* v_reuseFailAlloc_1059_; 
v_reuseFailAlloc_1059_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1059_, 0, v_a_1053_);
v___x_1058_ = v_reuseFailAlloc_1059_;
goto v_reusejp_1057_;
}
v_reusejp_1057_:
{
return v___x_1058_;
}
}
}
else
{
lean_object* v_a_1061_; lean_object* v___x_1062_; lean_object* v___x_1063_; 
v_a_1061_ = lean_ctor_get(v___x_1052_, 0);
lean_inc(v_a_1061_);
lean_dec_ref_known(v___x_1052_, 1);
v___x_1062_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__20));
v___x_1063_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_836_, v___x_1062_);
if (lean_obj_tag(v___x_1063_) == 0)
{
lean_object* v_a_1064_; lean_object* v___x_1066_; uint8_t v_isShared_1067_; uint8_t v_isSharedCheck_1071_; 
lean_dec(v_a_1061_);
lean_dec(v_a_1050_);
lean_dec(v_a_1039_);
lean_dec(v_a_1028_);
lean_dec(v_a_1017_);
lean_dec(v_a_1006_);
lean_dec(v_a_995_);
lean_dec(v_a_984_);
lean_dec(v_a_973_);
lean_dec(v_a_962_);
lean_dec(v_a_951_);
lean_dec(v_a_940_);
lean_dec(v_a_929_);
lean_dec(v_a_918_);
lean_dec(v_a_907_);
lean_dec(v_a_896_);
lean_dec(v_a_885_);
lean_dec(v_a_874_);
lean_dec(v_a_863_);
lean_dec(v_a_847_);
v_a_1064_ = lean_ctor_get(v___x_1063_, 0);
v_isSharedCheck_1071_ = !lean_is_exclusive(v___x_1063_);
if (v_isSharedCheck_1071_ == 0)
{
v___x_1066_ = v___x_1063_;
v_isShared_1067_ = v_isSharedCheck_1071_;
goto v_resetjp_1065_;
}
else
{
lean_inc(v_a_1064_);
lean_dec(v___x_1063_);
v___x_1066_ = lean_box(0);
v_isShared_1067_ = v_isSharedCheck_1071_;
goto v_resetjp_1065_;
}
v_resetjp_1065_:
{
lean_object* v___x_1069_; 
if (v_isShared_1067_ == 0)
{
v___x_1069_ = v___x_1066_;
goto v_reusejp_1068_;
}
else
{
lean_object* v_reuseFailAlloc_1070_; 
v_reuseFailAlloc_1070_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1070_, 0, v_a_1064_);
v___x_1069_ = v_reuseFailAlloc_1070_;
goto v_reusejp_1068_;
}
v_reusejp_1068_:
{
return v___x_1069_;
}
}
}
else
{
lean_object* v_a_1072_; lean_object* v___x_1073_; lean_object* v___x_1074_; 
v_a_1072_ = lean_ctor_get(v___x_1063_, 0);
lean_inc(v_a_1072_);
lean_dec_ref_known(v___x_1063_, 1);
v___x_1073_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__21));
v___x_1074_ = lp_TensorEngine_TensorEngine_Rules_Protocol_list(v_f_836_, v___x_1073_);
if (lean_obj_tag(v___x_1074_) == 0)
{
lean_object* v_a_1075_; lean_object* v___x_1077_; uint8_t v_isShared_1078_; uint8_t v_isSharedCheck_1082_; 
lean_dec(v_a_1072_);
lean_dec(v_a_1061_);
lean_dec(v_a_1050_);
lean_dec(v_a_1039_);
lean_dec(v_a_1028_);
lean_dec(v_a_1017_);
lean_dec(v_a_1006_);
lean_dec(v_a_995_);
lean_dec(v_a_984_);
lean_dec(v_a_973_);
lean_dec(v_a_962_);
lean_dec(v_a_951_);
lean_dec(v_a_940_);
lean_dec(v_a_929_);
lean_dec(v_a_918_);
lean_dec(v_a_907_);
lean_dec(v_a_896_);
lean_dec(v_a_885_);
lean_dec(v_a_874_);
lean_dec(v_a_863_);
lean_dec(v_a_847_);
v_a_1075_ = lean_ctor_get(v___x_1074_, 0);
v_isSharedCheck_1082_ = !lean_is_exclusive(v___x_1074_);
if (v_isSharedCheck_1082_ == 0)
{
v___x_1077_ = v___x_1074_;
v_isShared_1078_ = v_isSharedCheck_1082_;
goto v_resetjp_1076_;
}
else
{
lean_inc(v_a_1075_);
lean_dec(v___x_1074_);
v___x_1077_ = lean_box(0);
v_isShared_1078_ = v_isSharedCheck_1082_;
goto v_resetjp_1076_;
}
v_resetjp_1076_:
{
lean_object* v___x_1080_; 
if (v_isShared_1078_ == 0)
{
v___x_1080_ = v___x_1077_;
goto v_reusejp_1079_;
}
else
{
lean_object* v_reuseFailAlloc_1081_; 
v_reuseFailAlloc_1081_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1081_, 0, v_a_1075_);
v___x_1080_ = v_reuseFailAlloc_1081_;
goto v_reusejp_1079_;
}
v_reusejp_1079_:
{
return v___x_1080_;
}
}
}
else
{
lean_object* v_a_1083_; lean_object* v___x_1084_; lean_object* v___x_1085_; 
v_a_1083_ = lean_ctor_get(v___x_1074_, 0);
lean_inc(v_a_1083_);
lean_dec_ref_known(v___x_1074_, 1);
v___x_1084_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__22));
v___x_1085_ = lp_TensorEngine_TensorEngine_Rules_Protocol_mono(v_f_836_, v___x_1084_);
if (lean_obj_tag(v___x_1085_) == 0)
{
lean_object* v_a_1086_; lean_object* v___x_1088_; uint8_t v_isShared_1089_; uint8_t v_isSharedCheck_1093_; 
lean_dec(v_a_1083_);
lean_dec(v_a_1072_);
lean_dec(v_a_1061_);
lean_dec(v_a_1050_);
lean_dec(v_a_1039_);
lean_dec(v_a_1028_);
lean_dec(v_a_1017_);
lean_dec(v_a_1006_);
lean_dec(v_a_995_);
lean_dec(v_a_984_);
lean_dec(v_a_973_);
lean_dec(v_a_962_);
lean_dec(v_a_951_);
lean_dec(v_a_940_);
lean_dec(v_a_929_);
lean_dec(v_a_918_);
lean_dec(v_a_907_);
lean_dec(v_a_896_);
lean_dec(v_a_885_);
lean_dec(v_a_874_);
lean_dec(v_a_863_);
lean_dec(v_a_847_);
v_a_1086_ = lean_ctor_get(v___x_1085_, 0);
v_isSharedCheck_1093_ = !lean_is_exclusive(v___x_1085_);
if (v_isSharedCheck_1093_ == 0)
{
v___x_1088_ = v___x_1085_;
v_isShared_1089_ = v_isSharedCheck_1093_;
goto v_resetjp_1087_;
}
else
{
lean_inc(v_a_1086_);
lean_dec(v___x_1085_);
v___x_1088_ = lean_box(0);
v_isShared_1089_ = v_isSharedCheck_1093_;
goto v_resetjp_1087_;
}
v_resetjp_1087_:
{
lean_object* v___x_1091_; 
if (v_isShared_1089_ == 0)
{
v___x_1091_ = v___x_1088_;
goto v_reusejp_1090_;
}
else
{
lean_object* v_reuseFailAlloc_1092_; 
v_reuseFailAlloc_1092_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1092_, 0, v_a_1086_);
v___x_1091_ = v_reuseFailAlloc_1092_;
goto v_reusejp_1090_;
}
v_reusejp_1090_:
{
return v___x_1091_;
}
}
}
else
{
lean_object* v_a_1094_; lean_object* v___x_1095_; lean_object* v___x_1096_; 
v_a_1094_ = lean_ctor_get(v___x_1085_, 0);
lean_inc(v_a_1094_);
lean_dec_ref_known(v___x_1085_, 1);
v___x_1095_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__23));
v___x_1096_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_836_, v___x_1095_);
if (lean_obj_tag(v___x_1096_) == 0)
{
lean_object* v_a_1097_; lean_object* v___x_1099_; uint8_t v_isShared_1100_; uint8_t v_isSharedCheck_1104_; 
lean_dec(v_a_1094_);
lean_dec(v_a_1083_);
lean_dec(v_a_1072_);
lean_dec(v_a_1061_);
lean_dec(v_a_1050_);
lean_dec(v_a_1039_);
lean_dec(v_a_1028_);
lean_dec(v_a_1017_);
lean_dec(v_a_1006_);
lean_dec(v_a_995_);
lean_dec(v_a_984_);
lean_dec(v_a_973_);
lean_dec(v_a_962_);
lean_dec(v_a_951_);
lean_dec(v_a_940_);
lean_dec(v_a_929_);
lean_dec(v_a_918_);
lean_dec(v_a_907_);
lean_dec(v_a_896_);
lean_dec(v_a_885_);
lean_dec(v_a_874_);
lean_dec(v_a_863_);
lean_dec(v_a_847_);
v_a_1097_ = lean_ctor_get(v___x_1096_, 0);
v_isSharedCheck_1104_ = !lean_is_exclusive(v___x_1096_);
if (v_isSharedCheck_1104_ == 0)
{
v___x_1099_ = v___x_1096_;
v_isShared_1100_ = v_isSharedCheck_1104_;
goto v_resetjp_1098_;
}
else
{
lean_inc(v_a_1097_);
lean_dec(v___x_1096_);
v___x_1099_ = lean_box(0);
v_isShared_1100_ = v_isSharedCheck_1104_;
goto v_resetjp_1098_;
}
v_resetjp_1098_:
{
lean_object* v___x_1102_; 
if (v_isShared_1100_ == 0)
{
v___x_1102_ = v___x_1099_;
goto v_reusejp_1101_;
}
else
{
lean_object* v_reuseFailAlloc_1103_; 
v_reuseFailAlloc_1103_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1103_, 0, v_a_1097_);
v___x_1102_ = v_reuseFailAlloc_1103_;
goto v_reusejp_1101_;
}
v_reusejp_1101_:
{
return v___x_1102_;
}
}
}
else
{
lean_object* v_a_1105_; lean_object* v___x_1106_; lean_object* v___x_1107_; 
v_a_1105_ = lean_ctor_get(v___x_1096_, 0);
lean_inc(v_a_1105_);
lean_dec_ref_known(v___x_1096_, 1);
v___x_1106_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__24));
v___x_1107_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_836_, v___x_1106_);
if (lean_obj_tag(v___x_1107_) == 0)
{
lean_object* v_a_1108_; lean_object* v___x_1110_; uint8_t v_isShared_1111_; uint8_t v_isSharedCheck_1115_; 
lean_dec(v_a_1105_);
lean_dec(v_a_1094_);
lean_dec(v_a_1083_);
lean_dec(v_a_1072_);
lean_dec(v_a_1061_);
lean_dec(v_a_1050_);
lean_dec(v_a_1039_);
lean_dec(v_a_1028_);
lean_dec(v_a_1017_);
lean_dec(v_a_1006_);
lean_dec(v_a_995_);
lean_dec(v_a_984_);
lean_dec(v_a_973_);
lean_dec(v_a_962_);
lean_dec(v_a_951_);
lean_dec(v_a_940_);
lean_dec(v_a_929_);
lean_dec(v_a_918_);
lean_dec(v_a_907_);
lean_dec(v_a_896_);
lean_dec(v_a_885_);
lean_dec(v_a_874_);
lean_dec(v_a_863_);
lean_dec(v_a_847_);
v_a_1108_ = lean_ctor_get(v___x_1107_, 0);
v_isSharedCheck_1115_ = !lean_is_exclusive(v___x_1107_);
if (v_isSharedCheck_1115_ == 0)
{
v___x_1110_ = v___x_1107_;
v_isShared_1111_ = v_isSharedCheck_1115_;
goto v_resetjp_1109_;
}
else
{
lean_inc(v_a_1108_);
lean_dec(v___x_1107_);
v___x_1110_ = lean_box(0);
v_isShared_1111_ = v_isSharedCheck_1115_;
goto v_resetjp_1109_;
}
v_resetjp_1109_:
{
lean_object* v___x_1113_; 
if (v_isShared_1111_ == 0)
{
v___x_1113_ = v___x_1110_;
goto v_reusejp_1112_;
}
else
{
lean_object* v_reuseFailAlloc_1114_; 
v_reuseFailAlloc_1114_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1114_, 0, v_a_1108_);
v___x_1113_ = v_reuseFailAlloc_1114_;
goto v_reusejp_1112_;
}
v_reusejp_1112_:
{
return v___x_1113_;
}
}
}
else
{
lean_object* v_a_1116_; lean_object* v___x_1117_; lean_object* v___x_1118_; 
v_a_1116_ = lean_ctor_get(v___x_1107_, 0);
lean_inc(v_a_1116_);
lean_dec_ref_known(v___x_1107_, 1);
v___x_1117_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__25));
v___x_1118_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_836_, v___x_1117_);
if (lean_obj_tag(v___x_1118_) == 0)
{
lean_object* v_a_1119_; lean_object* v___x_1121_; uint8_t v_isShared_1122_; uint8_t v_isSharedCheck_1126_; 
lean_dec(v_a_1116_);
lean_dec(v_a_1105_);
lean_dec(v_a_1094_);
lean_dec(v_a_1083_);
lean_dec(v_a_1072_);
lean_dec(v_a_1061_);
lean_dec(v_a_1050_);
lean_dec(v_a_1039_);
lean_dec(v_a_1028_);
lean_dec(v_a_1017_);
lean_dec(v_a_1006_);
lean_dec(v_a_995_);
lean_dec(v_a_984_);
lean_dec(v_a_973_);
lean_dec(v_a_962_);
lean_dec(v_a_951_);
lean_dec(v_a_940_);
lean_dec(v_a_929_);
lean_dec(v_a_918_);
lean_dec(v_a_907_);
lean_dec(v_a_896_);
lean_dec(v_a_885_);
lean_dec(v_a_874_);
lean_dec(v_a_863_);
lean_dec(v_a_847_);
v_a_1119_ = lean_ctor_get(v___x_1118_, 0);
v_isSharedCheck_1126_ = !lean_is_exclusive(v___x_1118_);
if (v_isSharedCheck_1126_ == 0)
{
v___x_1121_ = v___x_1118_;
v_isShared_1122_ = v_isSharedCheck_1126_;
goto v_resetjp_1120_;
}
else
{
lean_inc(v_a_1119_);
lean_dec(v___x_1118_);
v___x_1121_ = lean_box(0);
v_isShared_1122_ = v_isSharedCheck_1126_;
goto v_resetjp_1120_;
}
v_resetjp_1120_:
{
lean_object* v___x_1124_; 
if (v_isShared_1122_ == 0)
{
v___x_1124_ = v___x_1121_;
goto v_reusejp_1123_;
}
else
{
lean_object* v_reuseFailAlloc_1125_; 
v_reuseFailAlloc_1125_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1125_, 0, v_a_1119_);
v___x_1124_ = v_reuseFailAlloc_1125_;
goto v_reusejp_1123_;
}
v_reusejp_1123_:
{
return v___x_1124_;
}
}
}
else
{
lean_object* v_a_1127_; lean_object* v___x_1128_; lean_object* v___x_1129_; 
v_a_1127_ = lean_ctor_get(v___x_1118_, 0);
lean_inc(v_a_1127_);
lean_dec_ref_known(v___x_1118_, 1);
v___x_1128_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__26));
v___x_1129_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_836_, v___x_1128_);
if (lean_obj_tag(v___x_1129_) == 0)
{
lean_object* v_a_1130_; lean_object* v___x_1132_; uint8_t v_isShared_1133_; uint8_t v_isSharedCheck_1137_; 
lean_dec(v_a_1127_);
lean_dec(v_a_1116_);
lean_dec(v_a_1105_);
lean_dec(v_a_1094_);
lean_dec(v_a_1083_);
lean_dec(v_a_1072_);
lean_dec(v_a_1061_);
lean_dec(v_a_1050_);
lean_dec(v_a_1039_);
lean_dec(v_a_1028_);
lean_dec(v_a_1017_);
lean_dec(v_a_1006_);
lean_dec(v_a_995_);
lean_dec(v_a_984_);
lean_dec(v_a_973_);
lean_dec(v_a_962_);
lean_dec(v_a_951_);
lean_dec(v_a_940_);
lean_dec(v_a_929_);
lean_dec(v_a_918_);
lean_dec(v_a_907_);
lean_dec(v_a_896_);
lean_dec(v_a_885_);
lean_dec(v_a_874_);
lean_dec(v_a_863_);
lean_dec(v_a_847_);
v_a_1130_ = lean_ctor_get(v___x_1129_, 0);
v_isSharedCheck_1137_ = !lean_is_exclusive(v___x_1129_);
if (v_isSharedCheck_1137_ == 0)
{
v___x_1132_ = v___x_1129_;
v_isShared_1133_ = v_isSharedCheck_1137_;
goto v_resetjp_1131_;
}
else
{
lean_inc(v_a_1130_);
lean_dec(v___x_1129_);
v___x_1132_ = lean_box(0);
v_isShared_1133_ = v_isSharedCheck_1137_;
goto v_resetjp_1131_;
}
v_resetjp_1131_:
{
lean_object* v___x_1135_; 
if (v_isShared_1133_ == 0)
{
v___x_1135_ = v___x_1132_;
goto v_reusejp_1134_;
}
else
{
lean_object* v_reuseFailAlloc_1136_; 
v_reuseFailAlloc_1136_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1136_, 0, v_a_1130_);
v___x_1135_ = v_reuseFailAlloc_1136_;
goto v_reusejp_1134_;
}
v_reusejp_1134_:
{
return v___x_1135_;
}
}
}
else
{
lean_object* v_a_1138_; lean_object* v___x_1139_; lean_object* v___x_1140_; 
v_a_1138_ = lean_ctor_get(v___x_1129_, 0);
lean_inc(v_a_1138_);
lean_dec_ref_known(v___x_1129_, 1);
v___x_1139_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__27));
v___x_1140_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_836_, v___x_1139_);
if (lean_obj_tag(v___x_1140_) == 0)
{
lean_object* v_a_1141_; lean_object* v___x_1143_; uint8_t v_isShared_1144_; uint8_t v_isSharedCheck_1148_; 
lean_dec(v_a_1138_);
lean_dec(v_a_1127_);
lean_dec(v_a_1116_);
lean_dec(v_a_1105_);
lean_dec(v_a_1094_);
lean_dec(v_a_1083_);
lean_dec(v_a_1072_);
lean_dec(v_a_1061_);
lean_dec(v_a_1050_);
lean_dec(v_a_1039_);
lean_dec(v_a_1028_);
lean_dec(v_a_1017_);
lean_dec(v_a_1006_);
lean_dec(v_a_995_);
lean_dec(v_a_984_);
lean_dec(v_a_973_);
lean_dec(v_a_962_);
lean_dec(v_a_951_);
lean_dec(v_a_940_);
lean_dec(v_a_929_);
lean_dec(v_a_918_);
lean_dec(v_a_907_);
lean_dec(v_a_896_);
lean_dec(v_a_885_);
lean_dec(v_a_874_);
lean_dec(v_a_863_);
lean_dec(v_a_847_);
v_a_1141_ = lean_ctor_get(v___x_1140_, 0);
v_isSharedCheck_1148_ = !lean_is_exclusive(v___x_1140_);
if (v_isSharedCheck_1148_ == 0)
{
v___x_1143_ = v___x_1140_;
v_isShared_1144_ = v_isSharedCheck_1148_;
goto v_resetjp_1142_;
}
else
{
lean_inc(v_a_1141_);
lean_dec(v___x_1140_);
v___x_1143_ = lean_box(0);
v_isShared_1144_ = v_isSharedCheck_1148_;
goto v_resetjp_1142_;
}
v_resetjp_1142_:
{
lean_object* v___x_1146_; 
if (v_isShared_1144_ == 0)
{
v___x_1146_ = v___x_1143_;
goto v_reusejp_1145_;
}
else
{
lean_object* v_reuseFailAlloc_1147_; 
v_reuseFailAlloc_1147_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1147_, 0, v_a_1141_);
v___x_1146_ = v_reuseFailAlloc_1147_;
goto v_reusejp_1145_;
}
v_reusejp_1145_:
{
return v___x_1146_;
}
}
}
else
{
lean_object* v_a_1149_; lean_object* v___x_1150_; lean_object* v___x_1151_; 
v_a_1149_ = lean_ctor_get(v___x_1140_, 0);
lean_inc(v_a_1149_);
lean_dec_ref_known(v___x_1140_, 1);
v___x_1150_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__28));
v___x_1151_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_836_, v___x_1150_);
if (lean_obj_tag(v___x_1151_) == 0)
{
lean_object* v_a_1152_; lean_object* v___x_1154_; uint8_t v_isShared_1155_; uint8_t v_isSharedCheck_1159_; 
lean_dec(v_a_1149_);
lean_dec(v_a_1138_);
lean_dec(v_a_1127_);
lean_dec(v_a_1116_);
lean_dec(v_a_1105_);
lean_dec(v_a_1094_);
lean_dec(v_a_1083_);
lean_dec(v_a_1072_);
lean_dec(v_a_1061_);
lean_dec(v_a_1050_);
lean_dec(v_a_1039_);
lean_dec(v_a_1028_);
lean_dec(v_a_1017_);
lean_dec(v_a_1006_);
lean_dec(v_a_995_);
lean_dec(v_a_984_);
lean_dec(v_a_973_);
lean_dec(v_a_962_);
lean_dec(v_a_951_);
lean_dec(v_a_940_);
lean_dec(v_a_929_);
lean_dec(v_a_918_);
lean_dec(v_a_907_);
lean_dec(v_a_896_);
lean_dec(v_a_885_);
lean_dec(v_a_874_);
lean_dec(v_a_863_);
lean_dec(v_a_847_);
v_a_1152_ = lean_ctor_get(v___x_1151_, 0);
v_isSharedCheck_1159_ = !lean_is_exclusive(v___x_1151_);
if (v_isSharedCheck_1159_ == 0)
{
v___x_1154_ = v___x_1151_;
v_isShared_1155_ = v_isSharedCheck_1159_;
goto v_resetjp_1153_;
}
else
{
lean_inc(v_a_1152_);
lean_dec(v___x_1151_);
v___x_1154_ = lean_box(0);
v_isShared_1155_ = v_isSharedCheck_1159_;
goto v_resetjp_1153_;
}
v_resetjp_1153_:
{
lean_object* v___x_1157_; 
if (v_isShared_1155_ == 0)
{
v___x_1157_ = v___x_1154_;
goto v_reusejp_1156_;
}
else
{
lean_object* v_reuseFailAlloc_1158_; 
v_reuseFailAlloc_1158_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1158_, 0, v_a_1152_);
v___x_1157_ = v_reuseFailAlloc_1158_;
goto v_reusejp_1156_;
}
v_reusejp_1156_:
{
return v___x_1157_;
}
}
}
else
{
lean_object* v_a_1160_; lean_object* v___x_1162_; uint8_t v_isShared_1163_; uint8_t v_isSharedCheck_1229_; 
v_a_1160_ = lean_ctor_get(v___x_1151_, 0);
v_isSharedCheck_1229_ = !lean_is_exclusive(v___x_1151_);
if (v_isSharedCheck_1229_ == 0)
{
v___x_1162_ = v___x_1151_;
v_isShared_1163_ = v_isSharedCheck_1229_;
goto v_resetjp_1161_;
}
else
{
lean_inc(v_a_1160_);
lean_dec(v___x_1151_);
v___x_1162_ = lean_box(0);
v_isShared_1163_ = v_isSharedCheck_1229_;
goto v_resetjp_1161_;
}
v_resetjp_1161_:
{
lean_object* v___x_1164_; lean_object* v___x_1165_; lean_object* v_pname_1166_; lean_object* v___x_1167_; lean_object* v___x_1168_; lean_object* v___x_1169_; lean_object* v___x_1170_; lean_object* v___x_1171_; uint8_t v___y_1173_; uint8_t v___y_1174_; lean_object* v___y_1175_; lean_object* v___y_1176_; uint8_t v___y_1177_; uint8_t v___y_1178_; lean_object* v___y_1179_; lean_object* v___y_1180_; uint8_t v___y_1181_; uint8_t v___y_1182_; lean_object* v___y_1183_; lean_object* v___y_1197_; uint8_t v___x_1226_; 
v___x_1164_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__29));
v___x_1165_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseOpt___closed__0));
v_pname_1166_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_836_, v___x_1164_, v___x_1165_);
v___x_1167_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__30));
v___x_1168_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_nat___closed__1));
v___x_1169_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_836_, v___x_1167_, v___x_1168_);
v___x_1170_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__31));
v___x_1171_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_836_, v___x_1170_, v___x_1168_);
v___x_1226_ = lean_string_dec_eq(v_pname_1166_, v___x_1165_);
if (v___x_1226_ == 0)
{
lean_object* v___x_1227_; 
v___x_1227_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1227_, 0, v_pname_1166_);
v___y_1197_ = v___x_1227_;
goto v___jp_1196_;
}
else
{
lean_object* v___x_1228_; 
lean_dec_ref(v_pname_1166_);
v___x_1228_ = lean_box(0);
v___y_1197_ = v___x_1228_;
goto v___jp_1196_;
}
v___jp_1172_:
{
lean_object* v___x_1184_; uint8_t v___x_1185_; lean_object* v___x_1186_; uint8_t v___x_1187_; lean_object* v___x_1188_; lean_object* v___x_1189_; lean_object* v___x_1190_; uint8_t v___x_1191_; lean_object* v___x_1192_; lean_object* v___x_1194_; 
v___x_1184_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__32));
v___x_1185_ = lp_TensorEngine_TensorEngine_Rules_Protocol_bool(v_f_836_, v___x_1184_);
v___x_1186_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__33));
v___x_1187_ = lp_TensorEngine_TensorEngine_Rules_Protocol_bool(v_f_836_, v___x_1186_);
v___x_1188_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__34));
v___x_1189_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_836_, v___x_1188_, v___x_1168_);
v___x_1190_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__35));
v___x_1191_ = lp_TensorEngine_TensorEngine_Rules_Protocol_bool(v_f_836_, v___x_1190_);
v___x_1192_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_1192_, 0, v___x_1169_);
lean_ctor_set(v___x_1192_, 1, v___x_1171_);
lean_ctor_set(v___x_1192_, 2, v___y_1180_);
lean_ctor_set(v___x_1192_, 3, v_a_863_);
lean_ctor_set(v___x_1192_, 4, v_a_874_);
lean_ctor_set(v___x_1192_, 5, v_a_885_);
lean_ctor_set(v___x_1192_, 6, v_a_896_);
lean_ctor_set(v___x_1192_, 7, v_a_907_);
lean_ctor_set(v___x_1192_, 8, v_a_918_);
lean_ctor_set(v___x_1192_, 9, v___y_1179_);
lean_ctor_set(v___x_1192_, 10, v_a_929_);
lean_ctor_set(v___x_1192_, 11, v_a_940_);
lean_ctor_set(v___x_1192_, 12, v_a_951_);
lean_ctor_set(v___x_1192_, 13, v_a_962_);
lean_ctor_set(v___x_1192_, 14, v_a_973_);
lean_ctor_set(v___x_1192_, 15, v_a_984_);
lean_ctor_set(v___x_1192_, 16, v_a_995_);
lean_ctor_set(v___x_1192_, 17, v_a_1006_);
lean_ctor_set(v___x_1192_, 18, v_a_1017_);
lean_ctor_set(v___x_1192_, 19, v_a_1028_);
lean_ctor_set(v___x_1192_, 20, v_a_1039_);
lean_ctor_set(v___x_1192_, 21, v_a_1050_);
lean_ctor_set(v___x_1192_, 22, v_a_1061_);
lean_ctor_set(v___x_1192_, 23, v_a_847_);
lean_ctor_set(v___x_1192_, 24, v_a_1072_);
lean_ctor_set(v___x_1192_, 25, v_a_1083_);
lean_ctor_set(v___x_1192_, 26, v_a_1094_);
lean_ctor_set(v___x_1192_, 27, v___y_1176_);
lean_ctor_set(v___x_1192_, 28, v___y_1175_);
lean_ctor_set(v___x_1192_, 29, v___y_1183_);
lean_ctor_set(v___x_1192_, 30, v_a_1105_);
lean_ctor_set(v___x_1192_, 31, v_a_1116_);
lean_ctor_set(v___x_1192_, 32, v_a_1127_);
lean_ctor_set(v___x_1192_, 33, v_a_1138_);
lean_ctor_set(v___x_1192_, 34, v___x_1189_);
lean_ctor_set(v___x_1192_, 35, v_a_1149_);
lean_ctor_set(v___x_1192_, 36, v_a_1160_);
lean_ctor_set_uint8(v___x_1192_, sizeof(void*)*37, v___y_1178_);
lean_ctor_set_uint8(v___x_1192_, sizeof(void*)*37 + 1, v___y_1174_);
lean_ctor_set_uint8(v___x_1192_, sizeof(void*)*37 + 2, v___y_1182_);
lean_ctor_set_uint8(v___x_1192_, sizeof(void*)*37 + 3, v___y_1177_);
lean_ctor_set_uint8(v___x_1192_, sizeof(void*)*37 + 4, v___y_1173_);
lean_ctor_set_uint8(v___x_1192_, sizeof(void*)*37 + 5, v___y_1181_);
lean_ctor_set_uint8(v___x_1192_, sizeof(void*)*37 + 6, v___x_1185_);
lean_ctor_set_uint8(v___x_1192_, sizeof(void*)*37 + 7, v___x_1187_);
lean_ctor_set_uint8(v___x_1192_, sizeof(void*)*37 + 8, v___x_1191_);
if (v_isShared_1163_ == 0)
{
lean_ctor_set(v___x_1162_, 0, v___x_1192_);
v___x_1194_ = v___x_1162_;
goto v_reusejp_1193_;
}
else
{
lean_object* v_reuseFailAlloc_1195_; 
v_reuseFailAlloc_1195_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1195_, 0, v___x_1192_);
v___x_1194_ = v_reuseFailAlloc_1195_;
goto v_reusejp_1193_;
}
v_reusejp_1193_:
{
return v___x_1194_;
}
}
v___jp_1196_:
{
lean_object* v___x_1198_; uint8_t v___x_1199_; lean_object* v___x_1200_; lean_object* v___x_1201_; lean_object* v___x_1202_; uint8_t v___x_1203_; lean_object* v___x_1204_; uint8_t v___x_1205_; lean_object* v___x_1206_; uint8_t v___x_1207_; lean_object* v___x_1208_; uint8_t v___x_1209_; lean_object* v___x_1210_; lean_object* v___x_1211_; lean_object* v___x_1212_; lean_object* v___x_1213_; lean_object* v___x_1214_; lean_object* v___x_1215_; uint8_t v___x_1216_; lean_object* v___x_1217_; lean_object* v___x_1218_; lean_object* v___x_1219_; uint8_t v___x_1220_; 
v___x_1198_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__36));
v___x_1199_ = lp_TensorEngine_TensorEngine_Rules_Protocol_bool(v_f_836_, v___x_1198_);
v___x_1200_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__37));
v___x_1201_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_836_, v___x_1200_, v___x_1168_);
v___x_1202_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__38));
v___x_1203_ = lp_TensorEngine_TensorEngine_Rules_Protocol_bool(v_f_836_, v___x_1202_);
v___x_1204_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__39));
v___x_1205_ = lp_TensorEngine_TensorEngine_Rules_Protocol_bool(v_f_836_, v___x_1204_);
v___x_1206_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__40));
v___x_1207_ = lp_TensorEngine_TensorEngine_Rules_Protocol_bool(v_f_836_, v___x_1206_);
v___x_1208_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__41));
v___x_1209_ = lp_TensorEngine_TensorEngine_Rules_Protocol_bool(v_f_836_, v___x_1208_);
v___x_1210_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__42));
v___x_1211_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_836_, v___x_1210_, v___x_1168_);
v___x_1212_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__43));
v___x_1213_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__44));
v___x_1214_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_836_, v___x_1212_, v___x_1213_);
v___x_1215_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__45));
v___x_1216_ = lp_TensorEngine_TensorEngine_Rules_Protocol_bool(v_f_836_, v___x_1215_);
v___x_1217_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__46));
v___x_1218_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseList___closed__0));
v___x_1219_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_836_, v___x_1217_, v___x_1218_);
v___x_1220_ = lean_string_dec_eq(v___x_1219_, v___x_1218_);
if (v___x_1220_ == 0)
{
lean_object* v___x_1221_; lean_object* v___x_1222_; lean_object* v___x_1223_; lean_object* v___x_1224_; 
v___x_1221_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__10));
v___x_1222_ = lean_unsigned_to_nat(0u);
v___x_1223_ = lean_box(0);
v___x_1224_ = l_String_splitOnAux(v___x_1219_, v___x_1221_, v___x_1222_, v___x_1222_, v___x_1222_, v___x_1223_);
lean_dec_ref(v___x_1219_);
v___y_1173_ = v___x_1209_;
v___y_1174_ = v___x_1203_;
v___y_1175_ = v___x_1214_;
v___y_1176_ = v___x_1211_;
v___y_1177_ = v___x_1207_;
v___y_1178_ = v___x_1199_;
v___y_1179_ = v___x_1201_;
v___y_1180_ = v___y_1197_;
v___y_1181_ = v___x_1216_;
v___y_1182_ = v___x_1205_;
v___y_1183_ = v___x_1224_;
goto v___jp_1172_;
}
else
{
lean_object* v___x_1225_; 
lean_dec_ref(v___x_1219_);
v___x_1225_ = lean_box(0);
v___y_1173_ = v___x_1209_;
v___y_1174_ = v___x_1203_;
v___y_1175_ = v___x_1214_;
v___y_1176_ = v___x_1211_;
v___y_1177_ = v___x_1207_;
v___y_1178_ = v___x_1199_;
v___y_1179_ = v___x_1201_;
v___y_1180_ = v___y_1197_;
v___y_1181_ = v___x_1216_;
v___y_1182_ = v___x_1205_;
v___y_1183_ = v___x_1225_;
goto v___jp_1172_;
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
else
{
lean_object* v___x_1230_; lean_object* v___x_1231_; lean_object* v___x_1232_; lean_object* v___x_1233_; lean_object* v___x_1234_; lean_object* v___x_1236_; 
v___x_1230_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__47));
v___x_1231_ = l_Nat_reprFast(v_a_847_);
v___x_1232_ = lean_string_append(v___x_1230_, v___x_1231_);
lean_dec_ref(v___x_1231_);
v___x_1233_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseRatTok___closed__1));
v___x_1234_ = lean_string_append(v___x_1232_, v___x_1233_);
if (v_isShared_850_ == 0)
{
lean_ctor_set_tag(v___x_849_, 0);
lean_ctor_set(v___x_849_, 0, v___x_1234_);
v___x_1236_ = v___x_849_;
goto v_reusejp_1235_;
}
else
{
lean_object* v_reuseFailAlloc_1237_; 
v_reuseFailAlloc_1237_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1237_, 0, v___x_1234_);
v___x_1236_ = v_reuseFailAlloc_1237_;
goto v_reusejp_1235_;
}
v_reusejp_1235_:
{
return v___x_1236_;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___boxed(lean_object* v_f_1239_){
_start:
{
lean_object* v_res_1240_; 
v_res_1240_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo(v_f_1239_);
lean_dec(v_f_1239_);
return v_res_1240_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_params(lean_object* v_f_1247_){
_start:
{
lean_object* v___x_1248_; uint8_t v___x_1249_; 
v___x_1248_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_params___closed__0));
v___x_1249_ = lp_TensorEngine_TensorEngine_Rules_Protocol_bool(v_f_1247_, v___x_1248_);
if (v___x_1249_ == 0)
{
lean_object* v___x_1250_; 
v___x_1250_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_params___closed__1));
return v___x_1250_;
}
else
{
lean_object* v___x_1251_; lean_object* v___x_1252_; 
v___x_1251_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_params___closed__2));
v___x_1252_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_1247_, v___x_1251_);
if (lean_obj_tag(v___x_1252_) == 0)
{
lean_object* v_a_1253_; lean_object* v___x_1255_; uint8_t v_isShared_1256_; uint8_t v_isSharedCheck_1260_; 
v_a_1253_ = lean_ctor_get(v___x_1252_, 0);
v_isSharedCheck_1260_ = !lean_is_exclusive(v___x_1252_);
if (v_isSharedCheck_1260_ == 0)
{
v___x_1255_ = v___x_1252_;
v_isShared_1256_ = v_isSharedCheck_1260_;
goto v_resetjp_1254_;
}
else
{
lean_inc(v_a_1253_);
lean_dec(v___x_1252_);
v___x_1255_ = lean_box(0);
v_isShared_1256_ = v_isSharedCheck_1260_;
goto v_resetjp_1254_;
}
v_resetjp_1254_:
{
lean_object* v___x_1258_; 
if (v_isShared_1256_ == 0)
{
v___x_1258_ = v___x_1255_;
goto v_reusejp_1257_;
}
else
{
lean_object* v_reuseFailAlloc_1259_; 
v_reuseFailAlloc_1259_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1259_, 0, v_a_1253_);
v___x_1258_ = v_reuseFailAlloc_1259_;
goto v_reusejp_1257_;
}
v_reusejp_1257_:
{
return v___x_1258_;
}
}
}
else
{
lean_object* v_a_1261_; lean_object* v___x_1262_; lean_object* v___x_1263_; 
v_a_1261_ = lean_ctor_get(v___x_1252_, 0);
lean_inc(v_a_1261_);
lean_dec_ref_known(v___x_1252_, 1);
v___x_1262_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_params___closed__3));
v___x_1263_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_1247_, v___x_1262_);
if (lean_obj_tag(v___x_1263_) == 0)
{
lean_object* v_a_1264_; lean_object* v___x_1266_; uint8_t v_isShared_1267_; uint8_t v_isSharedCheck_1271_; 
lean_dec(v_a_1261_);
v_a_1264_ = lean_ctor_get(v___x_1263_, 0);
v_isSharedCheck_1271_ = !lean_is_exclusive(v___x_1263_);
if (v_isSharedCheck_1271_ == 0)
{
v___x_1266_ = v___x_1263_;
v_isShared_1267_ = v_isSharedCheck_1271_;
goto v_resetjp_1265_;
}
else
{
lean_inc(v_a_1264_);
lean_dec(v___x_1263_);
v___x_1266_ = lean_box(0);
v_isShared_1267_ = v_isSharedCheck_1271_;
goto v_resetjp_1265_;
}
v_resetjp_1265_:
{
lean_object* v___x_1269_; 
if (v_isShared_1267_ == 0)
{
v___x_1269_ = v___x_1266_;
goto v_reusejp_1268_;
}
else
{
lean_object* v_reuseFailAlloc_1270_; 
v_reuseFailAlloc_1270_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1270_, 0, v_a_1264_);
v___x_1269_ = v_reuseFailAlloc_1270_;
goto v_reusejp_1268_;
}
v_reusejp_1268_:
{
return v___x_1269_;
}
}
}
else
{
lean_object* v_a_1272_; lean_object* v___x_1273_; lean_object* v___x_1274_; 
v_a_1272_ = lean_ctor_get(v___x_1263_, 0);
lean_inc(v_a_1272_);
lean_dec_ref_known(v___x_1263_, 1);
v___x_1273_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_params___closed__4));
v___x_1274_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_1247_, v___x_1273_);
if (lean_obj_tag(v___x_1274_) == 0)
{
lean_object* v_a_1275_; lean_object* v___x_1277_; uint8_t v_isShared_1278_; uint8_t v_isSharedCheck_1282_; 
lean_dec(v_a_1272_);
lean_dec(v_a_1261_);
v_a_1275_ = lean_ctor_get(v___x_1274_, 0);
v_isSharedCheck_1282_ = !lean_is_exclusive(v___x_1274_);
if (v_isSharedCheck_1282_ == 0)
{
v___x_1277_ = v___x_1274_;
v_isShared_1278_ = v_isSharedCheck_1282_;
goto v_resetjp_1276_;
}
else
{
lean_inc(v_a_1275_);
lean_dec(v___x_1274_);
v___x_1277_ = lean_box(0);
v_isShared_1278_ = v_isSharedCheck_1282_;
goto v_resetjp_1276_;
}
v_resetjp_1276_:
{
lean_object* v___x_1280_; 
if (v_isShared_1278_ == 0)
{
v___x_1280_ = v___x_1277_;
goto v_reusejp_1279_;
}
else
{
lean_object* v_reuseFailAlloc_1281_; 
v_reuseFailAlloc_1281_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1281_, 0, v_a_1275_);
v___x_1280_ = v_reuseFailAlloc_1281_;
goto v_reusejp_1279_;
}
v_reusejp_1279_:
{
return v___x_1280_;
}
}
}
else
{
lean_object* v_a_1283_; lean_object* v___x_1285_; uint8_t v_isShared_1286_; uint8_t v_isSharedCheck_1292_; 
v_a_1283_ = lean_ctor_get(v___x_1274_, 0);
v_isSharedCheck_1292_ = !lean_is_exclusive(v___x_1274_);
if (v_isSharedCheck_1292_ == 0)
{
v___x_1285_ = v___x_1274_;
v_isShared_1286_ = v_isSharedCheck_1292_;
goto v_resetjp_1284_;
}
else
{
lean_inc(v_a_1283_);
lean_dec(v___x_1274_);
v___x_1285_ = lean_box(0);
v_isShared_1286_ = v_isSharedCheck_1292_;
goto v_resetjp_1284_;
}
v_resetjp_1284_:
{
lean_object* v___x_1287_; lean_object* v___x_1288_; lean_object* v___x_1290_; 
v___x_1287_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_1287_, 0, v_a_1261_);
lean_ctor_set(v___x_1287_, 1, v_a_1272_);
lean_ctor_set(v___x_1287_, 2, v_a_1283_);
v___x_1288_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1288_, 0, v___x_1287_);
if (v_isShared_1286_ == 0)
{
lean_ctor_set(v___x_1285_, 0, v___x_1288_);
v___x_1290_ = v___x_1285_;
goto v_reusejp_1289_;
}
else
{
lean_object* v_reuseFailAlloc_1291_; 
v_reuseFailAlloc_1291_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1291_, 0, v___x_1288_);
v___x_1290_ = v_reuseFailAlloc_1291_;
goto v_reusejp_1289_;
}
v_reusejp_1289_:
{
return v___x_1290_;
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_params___boxed(lean_object* v_f_1293_){
_start:
{
lean_object* v_res_1294_; 
v_res_1294_ = lp_TensorEngine_TensorEngine_Rules_Protocol_params(v_f_1293_);
lean_dec(v_f_1293_);
return v_res_1294_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_context(lean_object* v_f_1303_){
_start:
{
lean_object* v___y_1305_; lean_object* v___y_1306_; lean_object* v___y_1307_; lean_object* v___y_1308_; lean_object* v___y_1309_; lean_object* v___y_1310_; lean_object* v___x_1313_; lean_object* v___x_1314_; lean_object* v_deviationAxis_1315_; lean_object* v_deviation_1317_; lean_object* v___x_1355_; lean_object* v___x_1356_; 
v___x_1313_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_context___closed__0));
v___x_1314_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseList___closed__0));
v_deviationAxis_1315_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_1303_, v___x_1313_, v___x_1314_);
v___x_1355_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_context___closed__5));
v___x_1356_ = lp_TensorEngine_TensorEngine_Rules_Protocol_lookupField(v_f_1303_, v___x_1355_);
if (lean_obj_tag(v___x_1356_) == 0)
{
lean_object* v___x_1357_; 
v___x_1357_ = lean_box(0);
v_deviation_1317_ = v___x_1357_;
goto v___jp_1316_;
}
else
{
lean_object* v_val_1358_; lean_object* v___x_1360_; uint8_t v_isShared_1361_; uint8_t v_isSharedCheck_1379_; 
v_val_1358_ = lean_ctor_get(v___x_1356_, 0);
v_isSharedCheck_1379_ = !lean_is_exclusive(v___x_1356_);
if (v_isSharedCheck_1379_ == 0)
{
v___x_1360_ = v___x_1356_;
v_isShared_1361_ = v_isSharedCheck_1379_;
goto v_resetjp_1359_;
}
else
{
lean_inc(v_val_1358_);
lean_dec(v___x_1356_);
v___x_1360_ = lean_box(0);
v_isShared_1361_ = v_isSharedCheck_1379_;
goto v_resetjp_1359_;
}
v_resetjp_1359_:
{
lean_object* v___x_1362_; uint8_t v___x_1363_; 
v___x_1362_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_context___closed__2));
v___x_1363_ = lean_string_dec_eq(v_val_1358_, v___x_1362_);
if (v___x_1363_ == 0)
{
lean_object* v___x_1364_; 
v___x_1364_ = lp_TensorEngine_TensorEngine_Rules_Protocol_parseOpt(v_val_1358_);
lean_dec(v_val_1358_);
if (lean_obj_tag(v___x_1364_) == 0)
{
lean_object* v_a_1365_; lean_object* v___x_1367_; uint8_t v_isShared_1368_; uint8_t v_isSharedCheck_1372_; 
lean_del_object(v___x_1360_);
lean_dec_ref(v_deviationAxis_1315_);
v_a_1365_ = lean_ctor_get(v___x_1364_, 0);
v_isSharedCheck_1372_ = !lean_is_exclusive(v___x_1364_);
if (v_isSharedCheck_1372_ == 0)
{
v___x_1367_ = v___x_1364_;
v_isShared_1368_ = v_isSharedCheck_1372_;
goto v_resetjp_1366_;
}
else
{
lean_inc(v_a_1365_);
lean_dec(v___x_1364_);
v___x_1367_ = lean_box(0);
v_isShared_1368_ = v_isSharedCheck_1372_;
goto v_resetjp_1366_;
}
v_resetjp_1366_:
{
lean_object* v___x_1370_; 
if (v_isShared_1368_ == 0)
{
v___x_1370_ = v___x_1367_;
goto v_reusejp_1369_;
}
else
{
lean_object* v_reuseFailAlloc_1371_; 
v_reuseFailAlloc_1371_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1371_, 0, v_a_1365_);
v___x_1370_ = v_reuseFailAlloc_1371_;
goto v_reusejp_1369_;
}
v_reusejp_1369_:
{
return v___x_1370_;
}
}
}
else
{
lean_object* v_a_1373_; 
v_a_1373_ = lean_ctor_get(v___x_1364_, 0);
lean_inc(v_a_1373_);
lean_dec_ref_known(v___x_1364_, 1);
if (lean_obj_tag(v_a_1373_) == 0)
{
lean_object* v___x_1374_; 
lean_del_object(v___x_1360_);
v___x_1374_ = lean_box(0);
v_deviation_1317_ = v___x_1374_;
goto v___jp_1316_;
}
else
{
lean_object* v___x_1376_; 
if (v_isShared_1361_ == 0)
{
lean_ctor_set(v___x_1360_, 0, v_a_1373_);
v___x_1376_ = v___x_1360_;
goto v_reusejp_1375_;
}
else
{
lean_object* v_reuseFailAlloc_1377_; 
v_reuseFailAlloc_1377_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1377_, 0, v_a_1373_);
v___x_1376_ = v_reuseFailAlloc_1377_;
goto v_reusejp_1375_;
}
v_reusejp_1375_:
{
v_deviation_1317_ = v___x_1376_;
goto v___jp_1316_;
}
}
}
}
else
{
lean_object* v___x_1378_; 
lean_del_object(v___x_1360_);
lean_dec(v_val_1358_);
v___x_1378_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_context___closed__6));
v_deviation_1317_ = v___x_1378_;
goto v___jp_1316_;
}
}
}
v___jp_1304_:
{
lean_object* v___x_1311_; lean_object* v___x_1312_; 
v___x_1311_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_1311_, 0, v___y_1307_);
lean_ctor_set(v___x_1311_, 1, v___y_1308_);
lean_ctor_set(v___x_1311_, 2, v___y_1305_);
lean_ctor_set(v___x_1311_, 3, v___y_1309_);
lean_ctor_set(v___x_1311_, 4, v___y_1310_);
lean_ctor_set(v___x_1311_, 5, v___y_1306_);
v___x_1312_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1312_, 0, v___x_1311_);
return v___x_1312_;
}
v___jp_1316_:
{
lean_object* v___x_1318_; 
v___x_1318_ = lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions(v_f_1303_);
if (lean_obj_tag(v___x_1318_) == 0)
{
lean_object* v_a_1319_; lean_object* v___x_1321_; uint8_t v_isShared_1322_; uint8_t v_isSharedCheck_1326_; 
lean_dec(v_deviation_1317_);
lean_dec_ref(v_deviationAxis_1315_);
v_a_1319_ = lean_ctor_get(v___x_1318_, 0);
v_isSharedCheck_1326_ = !lean_is_exclusive(v___x_1318_);
if (v_isSharedCheck_1326_ == 0)
{
v___x_1321_ = v___x_1318_;
v_isShared_1322_ = v_isSharedCheck_1326_;
goto v_resetjp_1320_;
}
else
{
lean_inc(v_a_1319_);
lean_dec(v___x_1318_);
v___x_1321_ = lean_box(0);
v_isShared_1322_ = v_isSharedCheck_1326_;
goto v_resetjp_1320_;
}
v_resetjp_1320_:
{
lean_object* v___x_1324_; 
if (v_isShared_1322_ == 0)
{
v___x_1324_ = v___x_1321_;
goto v_reusejp_1323_;
}
else
{
lean_object* v_reuseFailAlloc_1325_; 
v_reuseFailAlloc_1325_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1325_, 0, v_a_1319_);
v___x_1324_ = v_reuseFailAlloc_1325_;
goto v_reusejp_1323_;
}
v_reusejp_1323_:
{
return v___x_1324_;
}
}
}
else
{
lean_object* v_a_1327_; lean_object* v___x_1328_; lean_object* v___x_1329_; 
v_a_1327_ = lean_ctor_get(v___x_1318_, 0);
lean_inc(v_a_1327_);
lean_dec_ref_known(v___x_1318_, 1);
v___x_1328_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_context___closed__1));
v___x_1329_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_1303_, v___x_1328_);
if (lean_obj_tag(v___x_1329_) == 0)
{
lean_object* v_a_1330_; lean_object* v___x_1332_; uint8_t v_isShared_1333_; uint8_t v_isSharedCheck_1337_; 
lean_dec(v_a_1327_);
lean_dec(v_deviation_1317_);
lean_dec_ref(v_deviationAxis_1315_);
v_a_1330_ = lean_ctor_get(v___x_1329_, 0);
v_isSharedCheck_1337_ = !lean_is_exclusive(v___x_1329_);
if (v_isSharedCheck_1337_ == 0)
{
v___x_1332_ = v___x_1329_;
v_isShared_1333_ = v_isSharedCheck_1337_;
goto v_resetjp_1331_;
}
else
{
lean_inc(v_a_1330_);
lean_dec(v___x_1329_);
v___x_1332_ = lean_box(0);
v_isShared_1333_ = v_isSharedCheck_1337_;
goto v_resetjp_1331_;
}
v_resetjp_1331_:
{
lean_object* v___x_1335_; 
if (v_isShared_1333_ == 0)
{
v___x_1335_ = v___x_1332_;
goto v_reusejp_1334_;
}
else
{
lean_object* v_reuseFailAlloc_1336_; 
v_reuseFailAlloc_1336_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1336_, 0, v_a_1330_);
v___x_1335_ = v_reuseFailAlloc_1336_;
goto v_reusejp_1334_;
}
v_reusejp_1334_:
{
return v___x_1335_;
}
}
}
else
{
lean_object* v_a_1338_; lean_object* v___x_1339_; lean_object* v___x_1340_; 
v_a_1338_ = lean_ctor_get(v___x_1329_, 0);
lean_inc(v_a_1338_);
lean_dec_ref_known(v___x_1329_, 1);
v___x_1339_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_context___closed__2));
v___x_1340_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_1303_, v___x_1339_);
if (lean_obj_tag(v___x_1340_) == 0)
{
lean_object* v_a_1341_; lean_object* v___x_1343_; uint8_t v_isShared_1344_; uint8_t v_isSharedCheck_1348_; 
lean_dec(v_a_1338_);
lean_dec(v_a_1327_);
lean_dec(v_deviation_1317_);
lean_dec_ref(v_deviationAxis_1315_);
v_a_1341_ = lean_ctor_get(v___x_1340_, 0);
v_isSharedCheck_1348_ = !lean_is_exclusive(v___x_1340_);
if (v_isSharedCheck_1348_ == 0)
{
v___x_1343_ = v___x_1340_;
v_isShared_1344_ = v_isSharedCheck_1348_;
goto v_resetjp_1342_;
}
else
{
lean_inc(v_a_1341_);
lean_dec(v___x_1340_);
v___x_1343_ = lean_box(0);
v_isShared_1344_ = v_isSharedCheck_1348_;
goto v_resetjp_1342_;
}
v_resetjp_1342_:
{
lean_object* v___x_1346_; 
if (v_isShared_1344_ == 0)
{
v___x_1346_ = v___x_1343_;
goto v_reusejp_1345_;
}
else
{
lean_object* v_reuseFailAlloc_1347_; 
v_reuseFailAlloc_1347_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1347_, 0, v_a_1341_);
v___x_1346_ = v_reuseFailAlloc_1347_;
goto v_reusejp_1345_;
}
v_reusejp_1345_:
{
return v___x_1346_;
}
}
}
else
{
lean_object* v_a_1349_; lean_object* v___x_1350_; lean_object* v___x_1351_; lean_object* v___x_1352_; uint8_t v___x_1353_; 
v_a_1349_ = lean_ctor_get(v___x_1340_, 0);
lean_inc(v_a_1349_);
lean_dec_ref_known(v___x_1340_, 1);
v___x_1350_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_context___closed__3));
v___x_1351_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_context___closed__4));
v___x_1352_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_1303_, v___x_1350_, v___x_1351_);
v___x_1353_ = lean_string_dec_eq(v_deviationAxis_1315_, v___x_1314_);
if (v___x_1353_ == 0)
{
v___y_1305_ = v_a_1338_;
v___y_1306_ = v_deviation_1317_;
v___y_1307_ = v_a_1327_;
v___y_1308_ = v___x_1352_;
v___y_1309_ = v_a_1349_;
v___y_1310_ = v_deviationAxis_1315_;
goto v___jp_1304_;
}
else
{
lean_object* v___x_1354_; 
lean_dec_ref(v_deviationAxis_1315_);
v___x_1354_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_nat___closed__1));
v___y_1305_ = v_a_1338_;
v___y_1306_ = v_deviation_1317_;
v___y_1307_ = v_a_1327_;
v___y_1308_ = v___x_1352_;
v___y_1309_ = v_a_1349_;
v___y_1310_ = v___x_1354_;
goto v___jp_1304_;
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_context___boxed(lean_object* v_f_1380_){
_start:
{
lean_object* v_res_1381_; 
v_res_1381_ = lp_TensorEngine_TensorEngine_Rules_Protocol_context(v_f_1380_);
lean_dec(v_f_1380_);
return v_res_1381_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_showOpt(lean_object* v_x_1382_){
_start:
{
if (lean_obj_tag(v_x_1382_) == 0)
{
lean_object* v___x_1383_; 
v___x_1383_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseOpt___closed__0));
return v___x_1383_;
}
else
{
lean_object* v_val_1384_; lean_object* v___x_1385_; 
v_val_1384_ = lean_ctor_get(v_x_1382_, 0);
lean_inc(v_val_1384_);
lean_dec_ref_known(v_x_1382_, 1);
v___x_1385_ = lp_TensorEngine_TensorEngine_Rules_Exp_toStr(v_val_1384_);
return v___x_1385_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Protocol_showOptList_spec__0(lean_object* v_a_1386_, lean_object* v_a_1387_){
_start:
{
if (lean_obj_tag(v_a_1386_) == 0)
{
lean_object* v___x_1388_; 
v___x_1388_ = l_List_reverse___redArg(v_a_1387_);
return v___x_1388_;
}
else
{
lean_object* v_head_1389_; lean_object* v_tail_1390_; lean_object* v___x_1392_; uint8_t v_isShared_1393_; uint8_t v_isSharedCheck_1399_; 
v_head_1389_ = lean_ctor_get(v_a_1386_, 0);
v_tail_1390_ = lean_ctor_get(v_a_1386_, 1);
v_isSharedCheck_1399_ = !lean_is_exclusive(v_a_1386_);
if (v_isSharedCheck_1399_ == 0)
{
v___x_1392_ = v_a_1386_;
v_isShared_1393_ = v_isSharedCheck_1399_;
goto v_resetjp_1391_;
}
else
{
lean_inc(v_tail_1390_);
lean_inc(v_head_1389_);
lean_dec(v_a_1386_);
v___x_1392_ = lean_box(0);
v_isShared_1393_ = v_isSharedCheck_1399_;
goto v_resetjp_1391_;
}
v_resetjp_1391_:
{
lean_object* v___x_1394_; lean_object* v___x_1396_; 
v___x_1394_ = lp_TensorEngine_TensorEngine_Rules_Protocol_showOpt(v_head_1389_);
if (v_isShared_1393_ == 0)
{
lean_ctor_set(v___x_1392_, 1, v_a_1387_);
lean_ctor_set(v___x_1392_, 0, v___x_1394_);
v___x_1396_ = v___x_1392_;
goto v_reusejp_1395_;
}
else
{
lean_object* v_reuseFailAlloc_1398_; 
v_reuseFailAlloc_1398_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1398_, 0, v___x_1394_);
lean_ctor_set(v_reuseFailAlloc_1398_, 1, v_a_1387_);
v___x_1396_ = v_reuseFailAlloc_1398_;
goto v_reusejp_1395_;
}
v_reusejp_1395_:
{
v_a_1386_ = v_tail_1390_;
v_a_1387_ = v___x_1396_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_showOptList(lean_object* v_xs_1400_){
_start:
{
uint8_t v___x_1401_; 
v___x_1401_ = l_List_isEmpty___redArg(v_xs_1400_);
if (v___x_1401_ == 0)
{
lean_object* v___x_1402_; lean_object* v___x_1403_; lean_object* v___x_1404_; lean_object* v___x_1405_; 
v___x_1402_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseList___closed__1));
v___x_1403_ = lean_box(0);
v___x_1404_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Protocol_showOptList_spec__0(v_xs_1400_, v___x_1403_);
v___x_1405_ = l_String_intercalate(v___x_1402_, v___x_1404_);
return v___x_1405_;
}
else
{
lean_object* v___x_1406_; 
lean_dec(v_xs_1400_);
v___x_1406_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseList___closed__0));
return v___x_1406_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Protocol_showEffects_spec__0(lean_object* v_a_1407_, lean_object* v_a_1408_){
_start:
{
if (lean_obj_tag(v_a_1407_) == 0)
{
lean_object* v___x_1409_; 
v___x_1409_ = l_List_reverse___redArg(v_a_1408_);
return v___x_1409_;
}
else
{
lean_object* v_head_1410_; lean_object* v_tail_1411_; lean_object* v___x_1413_; uint8_t v_isShared_1414_; uint8_t v_isSharedCheck_1425_; 
v_head_1410_ = lean_ctor_get(v_a_1407_, 0);
v_tail_1411_ = lean_ctor_get(v_a_1407_, 1);
v_isSharedCheck_1425_ = !lean_is_exclusive(v_a_1407_);
if (v_isSharedCheck_1425_ == 0)
{
v___x_1413_ = v_a_1407_;
v_isShared_1414_ = v_isSharedCheck_1425_;
goto v_resetjp_1412_;
}
else
{
lean_inc(v_tail_1411_);
lean_inc(v_head_1410_);
lean_dec(v_a_1407_);
v___x_1413_ = lean_box(0);
v_isShared_1414_ = v_isSharedCheck_1425_;
goto v_resetjp_1412_;
}
v_resetjp_1412_:
{
lean_object* v_fst_1415_; lean_object* v_snd_1416_; lean_object* v___x_1417_; lean_object* v___x_1418_; lean_object* v___x_1419_; lean_object* v___x_1420_; lean_object* v___x_1422_; 
v_fst_1415_ = lean_ctor_get(v_head_1410_, 0);
lean_inc(v_fst_1415_);
v_snd_1416_ = lean_ctor_get(v_head_1410_, 1);
lean_inc(v_snd_1416_);
lean_dec(v_head_1410_);
v___x_1417_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseStructure___closed__1));
v___x_1418_ = lean_string_append(v_fst_1415_, v___x_1417_);
v___x_1419_ = lp_TensorEngine_TensorEngine_Rules_Exp_toStr(v_snd_1416_);
v___x_1420_ = lean_string_append(v___x_1418_, v___x_1419_);
lean_dec_ref(v___x_1419_);
if (v_isShared_1414_ == 0)
{
lean_ctor_set(v___x_1413_, 1, v_a_1408_);
lean_ctor_set(v___x_1413_, 0, v___x_1420_);
v___x_1422_ = v___x_1413_;
goto v_reusejp_1421_;
}
else
{
lean_object* v_reuseFailAlloc_1424_; 
v_reuseFailAlloc_1424_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1424_, 0, v___x_1420_);
lean_ctor_set(v_reuseFailAlloc_1424_, 1, v_a_1408_);
v___x_1422_ = v_reuseFailAlloc_1424_;
goto v_reusejp_1421_;
}
v_reusejp_1421_:
{
v_a_1407_ = v_tail_1411_;
v_a_1408_ = v___x_1422_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Protocol_showEffects_spec__1(lean_object* v_a_1427_, lean_object* v_a_1428_){
_start:
{
if (lean_obj_tag(v_a_1427_) == 0)
{
lean_object* v___x_1429_; 
v___x_1429_ = l_List_reverse___redArg(v_a_1428_);
return v___x_1429_;
}
else
{
lean_object* v_head_1430_; lean_object* v_tail_1431_; lean_object* v___x_1433_; uint8_t v_isShared_1434_; uint8_t v_isSharedCheck_1446_; 
v_head_1430_ = lean_ctor_get(v_a_1427_, 0);
v_tail_1431_ = lean_ctor_get(v_a_1427_, 1);
v_isSharedCheck_1446_ = !lean_is_exclusive(v_a_1427_);
if (v_isSharedCheck_1446_ == 0)
{
v___x_1433_ = v_a_1427_;
v_isShared_1434_ = v_isSharedCheck_1446_;
goto v_resetjp_1432_;
}
else
{
lean_inc(v_tail_1431_);
lean_inc(v_head_1430_);
lean_dec(v_a_1427_);
v___x_1433_ = lean_box(0);
v_isShared_1434_ = v_isSharedCheck_1446_;
goto v_resetjp_1432_;
}
v_resetjp_1432_:
{
lean_object* v_fst_1435_; lean_object* v_snd_1436_; lean_object* v___x_1437_; lean_object* v___x_1438_; lean_object* v___x_1439_; lean_object* v___x_1440_; lean_object* v___x_1441_; lean_object* v___x_1443_; 
v_fst_1435_ = lean_ctor_get(v_head_1430_, 0);
lean_inc(v_fst_1435_);
v_snd_1436_ = lean_ctor_get(v_head_1430_, 1);
lean_inc(v_snd_1436_);
lean_dec(v_head_1430_);
v___x_1437_ = lp_TensorEngine_TensorEngine_Rules_Exp_toStr(v_fst_1435_);
v___x_1438_ = ((lean_object*)(lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Protocol_showEffects_spec__1___closed__0));
v___x_1439_ = lean_string_append(v___x_1437_, v___x_1438_);
v___x_1440_ = lp_TensorEngine_TensorEngine_Rules_Exp_toStr(v_snd_1436_);
v___x_1441_ = lean_string_append(v___x_1439_, v___x_1440_);
lean_dec_ref(v___x_1440_);
if (v_isShared_1434_ == 0)
{
lean_ctor_set(v___x_1433_, 1, v_a_1428_);
lean_ctor_set(v___x_1433_, 0, v___x_1441_);
v___x_1443_ = v___x_1433_;
goto v_reusejp_1442_;
}
else
{
lean_object* v_reuseFailAlloc_1445_; 
v_reuseFailAlloc_1445_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1445_, 0, v___x_1441_);
lean_ctor_set(v_reuseFailAlloc_1445_, 1, v_a_1428_);
v___x_1443_ = v_reuseFailAlloc_1445_;
goto v_reusejp_1442_;
}
v_reusejp_1442_:
{
v_a_1427_ = v_tail_1431_;
v_a_1428_ = v___x_1443_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_showEffects(lean_object* v_s_1449_){
_start:
{
lean_object* v___y_1451_; lean_object* v___y_1452_; lean_object* v_requires_1458_; lean_object* v_emits_1459_; lean_object* v___y_1461_; uint8_t v___x_1468_; 
v_requires_1458_ = lean_ctor_get(v_s_1449_, 0);
lean_inc(v_requires_1458_);
v_emits_1459_ = lean_ctor_get(v_s_1449_, 1);
lean_inc(v_emits_1459_);
lean_dec_ref(v_s_1449_);
v___x_1468_ = l_List_isEmpty___redArg(v_requires_1458_);
if (v___x_1468_ == 0)
{
lean_object* v___x_1469_; lean_object* v___x_1470_; lean_object* v___x_1471_; lean_object* v___x_1472_; 
v___x_1469_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseList___closed__1));
v___x_1470_ = lean_box(0);
v___x_1471_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Protocol_showEffects_spec__1(v_requires_1458_, v___x_1470_);
v___x_1472_ = l_String_intercalate(v___x_1469_, v___x_1471_);
v___y_1461_ = v___x_1472_;
goto v___jp_1460_;
}
else
{
lean_object* v___x_1473_; 
lean_dec(v_requires_1458_);
v___x_1473_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseList___closed__0));
v___y_1461_ = v___x_1473_;
goto v___jp_1460_;
}
v___jp_1450_:
{
lean_object* v___x_1453_; lean_object* v___x_1454_; lean_object* v___x_1455_; lean_object* v___x_1456_; lean_object* v___x_1457_; 
v___x_1453_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_showEffects___closed__0));
v___x_1454_ = lean_string_append(v___x_1453_, v___y_1451_);
lean_dec_ref(v___y_1451_);
v___x_1455_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_showEffects___closed__1));
v___x_1456_ = lean_string_append(v___x_1454_, v___x_1455_);
v___x_1457_ = lean_string_append(v___x_1456_, v___y_1452_);
lean_dec_ref(v___y_1452_);
return v___x_1457_;
}
v___jp_1460_:
{
uint8_t v___x_1462_; 
v___x_1462_ = l_List_isEmpty___redArg(v_emits_1459_);
if (v___x_1462_ == 0)
{
lean_object* v___x_1463_; lean_object* v___x_1464_; lean_object* v___x_1465_; lean_object* v___x_1466_; 
v___x_1463_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseList___closed__1));
v___x_1464_ = lean_box(0);
v___x_1465_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Protocol_showEffects_spec__0(v_emits_1459_, v___x_1464_);
v___x_1466_ = l_String_intercalate(v___x_1463_, v___x_1465_);
v___y_1451_ = v___y_1461_;
v___y_1452_ = v___x_1466_;
goto v___jp_1450_;
}
else
{
lean_object* v___x_1467_; 
lean_dec(v_emits_1459_);
v___x_1467_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseList___closed__0));
v___y_1451_ = v___y_1461_;
v___y_1452_ = v___x_1467_;
goto v___jp_1450_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_runRule(lean_object* v_m_1479_){
_start:
{
lean_object* v___x_1480_; lean_object* v___x_1481_; 
v___x_1480_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_runRule___closed__0));
v___x_1481_ = lean_apply_1(v_m_1479_, v___x_1480_);
if (lean_obj_tag(v___x_1481_) == 0)
{
lean_object* v_a_1482_; lean_object* v___x_1483_; lean_object* v___x_1484_; 
v_a_1482_ = lean_ctor_get(v___x_1481_, 0);
lean_inc(v_a_1482_);
lean_dec_ref_known(v___x_1481_, 1);
v___x_1483_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_runRule___closed__1));
v___x_1484_ = lean_string_append(v___x_1483_, v_a_1482_);
lean_dec(v_a_1482_);
return v___x_1484_;
}
else
{
lean_object* v_a_1485_; lean_object* v_fst_1486_; lean_object* v_snd_1487_; lean_object* v___x_1488_; lean_object* v___x_1489_; lean_object* v___x_1490_; lean_object* v___x_1491_; lean_object* v___x_1492_; lean_object* v___x_1493_; lean_object* v___x_1494_; 
v_a_1485_ = lean_ctor_get(v___x_1481_, 0);
lean_inc(v_a_1485_);
lean_dec_ref_known(v___x_1481_, 1);
v_fst_1486_ = lean_ctor_get(v_a_1485_, 0);
lean_inc(v_fst_1486_);
v_snd_1487_ = lean_ctor_get(v_a_1485_, 1);
lean_inc(v_snd_1487_);
lean_dec(v_a_1485_);
v___x_1488_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_runRule___closed__2));
v___x_1489_ = lp_TensorEngine_TensorEngine_Rules_Protocol_showOptList(v_fst_1486_);
v___x_1490_ = lean_string_append(v___x_1488_, v___x_1489_);
lean_dec_ref(v___x_1489_);
v___x_1491_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_runRule___closed__3));
v___x_1492_ = lean_string_append(v___x_1490_, v___x_1491_);
v___x_1493_ = lp_TensorEngine_TensorEngine_Rules_Protocol_showEffects(v_snd_1487_);
v___x_1494_ = lean_string_append(v___x_1492_, v___x_1493_);
lean_dec_ref(v___x_1493_);
return v___x_1494_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_some_x27(lean_object* v_m_1495_, lean_object* v_a_1496_){
_start:
{
lean_object* v___x_1497_; 
v___x_1497_ = lean_apply_1(v_m_1495_, v_a_1496_);
if (lean_obj_tag(v___x_1497_) == 0)
{
lean_object* v_a_1498_; lean_object* v___x_1500_; uint8_t v_isShared_1501_; uint8_t v_isSharedCheck_1505_; 
v_a_1498_ = lean_ctor_get(v___x_1497_, 0);
v_isSharedCheck_1505_ = !lean_is_exclusive(v___x_1497_);
if (v_isSharedCheck_1505_ == 0)
{
v___x_1500_ = v___x_1497_;
v_isShared_1501_ = v_isSharedCheck_1505_;
goto v_resetjp_1499_;
}
else
{
lean_inc(v_a_1498_);
lean_dec(v___x_1497_);
v___x_1500_ = lean_box(0);
v_isShared_1501_ = v_isSharedCheck_1505_;
goto v_resetjp_1499_;
}
v_resetjp_1499_:
{
lean_object* v___x_1503_; 
if (v_isShared_1501_ == 0)
{
v___x_1503_ = v___x_1500_;
goto v_reusejp_1502_;
}
else
{
lean_object* v_reuseFailAlloc_1504_; 
v_reuseFailAlloc_1504_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1504_, 0, v_a_1498_);
v___x_1503_ = v_reuseFailAlloc_1504_;
goto v_reusejp_1502_;
}
v_reusejp_1502_:
{
return v___x_1503_;
}
}
}
else
{
lean_object* v_a_1506_; lean_object* v___x_1508_; uint8_t v_isShared_1509_; uint8_t v_isSharedCheck_1524_; 
v_a_1506_ = lean_ctor_get(v___x_1497_, 0);
v_isSharedCheck_1524_ = !lean_is_exclusive(v___x_1497_);
if (v_isSharedCheck_1524_ == 0)
{
v___x_1508_ = v___x_1497_;
v_isShared_1509_ = v_isSharedCheck_1524_;
goto v_resetjp_1507_;
}
else
{
lean_inc(v_a_1506_);
lean_dec(v___x_1497_);
v___x_1508_ = lean_box(0);
v_isShared_1509_ = v_isSharedCheck_1524_;
goto v_resetjp_1507_;
}
v_resetjp_1507_:
{
lean_object* v_fst_1510_; lean_object* v_snd_1511_; lean_object* v___x_1513_; uint8_t v_isShared_1514_; uint8_t v_isSharedCheck_1523_; 
v_fst_1510_ = lean_ctor_get(v_a_1506_, 0);
v_snd_1511_ = lean_ctor_get(v_a_1506_, 1);
v_isSharedCheck_1523_ = !lean_is_exclusive(v_a_1506_);
if (v_isSharedCheck_1523_ == 0)
{
v___x_1513_ = v_a_1506_;
v_isShared_1514_ = v_isSharedCheck_1523_;
goto v_resetjp_1512_;
}
else
{
lean_inc(v_snd_1511_);
lean_inc(v_fst_1510_);
lean_dec(v_a_1506_);
v___x_1513_ = lean_box(0);
v_isShared_1514_ = v_isSharedCheck_1523_;
goto v_resetjp_1512_;
}
v_resetjp_1512_:
{
lean_object* v___x_1515_; lean_object* v___x_1516_; lean_object* v___x_1518_; 
v___x_1515_ = lean_box(0);
v___x_1516_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_forwardPrim_spec__1(v_fst_1510_, v___x_1515_);
if (v_isShared_1514_ == 0)
{
lean_ctor_set(v___x_1513_, 0, v___x_1516_);
v___x_1518_ = v___x_1513_;
goto v_reusejp_1517_;
}
else
{
lean_object* v_reuseFailAlloc_1522_; 
v_reuseFailAlloc_1522_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1522_, 0, v___x_1516_);
lean_ctor_set(v_reuseFailAlloc_1522_, 1, v_snd_1511_);
v___x_1518_ = v_reuseFailAlloc_1522_;
goto v_reusejp_1517_;
}
v_reusejp_1517_:
{
lean_object* v___x_1520_; 
if (v_isShared_1509_ == 0)
{
lean_ctor_set(v___x_1508_, 0, v___x_1518_);
v___x_1520_ = v___x_1508_;
goto v_reusejp_1519_;
}
else
{
lean_object* v_reuseFailAlloc_1521_; 
v_reuseFailAlloc_1521_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1521_, 0, v___x_1518_);
v___x_1520_ = v_reuseFailAlloc_1521_;
goto v_reusejp_1519_;
}
v_reusejp_1519_:
{
return v___x_1520_;
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_hexDigit(uint32_t v_c_1525_){
_start:
{
uint8_t v___y_1527_; uint8_t v___y_1536_; uint8_t v___y_1548_; uint32_t v___x_1557_; uint8_t v___x_1558_; 
v___x_1557_ = 48;
v___x_1558_ = lean_uint32_dec_le(v___x_1557_, v_c_1525_);
if (v___x_1558_ == 0)
{
v___y_1548_ = v___x_1558_;
goto v___jp_1547_;
}
else
{
uint32_t v___x_1559_; uint8_t v___x_1560_; 
v___x_1559_ = 57;
v___x_1560_ = lean_uint32_dec_le(v_c_1525_, v___x_1559_);
v___y_1548_ = v___x_1560_;
goto v___jp_1547_;
}
v___jp_1526_:
{
if (v___y_1527_ == 0)
{
lean_object* v___x_1528_; 
v___x_1528_ = lean_box(0);
return v___x_1528_;
}
else
{
lean_object* v___x_1529_; lean_object* v___x_1530_; lean_object* v___x_1531_; lean_object* v___x_1532_; lean_object* v___x_1533_; lean_object* v___x_1534_; 
v___x_1529_ = lean_uint32_to_nat(v_c_1525_);
v___x_1530_ = lean_unsigned_to_nat(65u);
v___x_1531_ = lean_nat_sub(v___x_1529_, v___x_1530_);
lean_dec(v___x_1529_);
v___x_1532_ = lean_unsigned_to_nat(10u);
v___x_1533_ = lean_nat_add(v___x_1531_, v___x_1532_);
lean_dec(v___x_1531_);
v___x_1534_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1534_, 0, v___x_1533_);
return v___x_1534_;
}
}
v___jp_1535_:
{
if (v___y_1536_ == 0)
{
uint32_t v___x_1537_; uint8_t v___x_1538_; 
v___x_1537_ = 65;
v___x_1538_ = lean_uint32_dec_le(v___x_1537_, v_c_1525_);
if (v___x_1538_ == 0)
{
v___y_1527_ = v___x_1538_;
goto v___jp_1526_;
}
else
{
uint32_t v___x_1539_; uint8_t v___x_1540_; 
v___x_1539_ = 70;
v___x_1540_ = lean_uint32_dec_le(v_c_1525_, v___x_1539_);
v___y_1527_ = v___x_1540_;
goto v___jp_1526_;
}
}
else
{
lean_object* v___x_1541_; lean_object* v___x_1542_; lean_object* v___x_1543_; lean_object* v___x_1544_; lean_object* v___x_1545_; lean_object* v___x_1546_; 
v___x_1541_ = lean_uint32_to_nat(v_c_1525_);
v___x_1542_ = lean_unsigned_to_nat(97u);
v___x_1543_ = lean_nat_sub(v___x_1541_, v___x_1542_);
lean_dec(v___x_1541_);
v___x_1544_ = lean_unsigned_to_nat(10u);
v___x_1545_ = lean_nat_add(v___x_1543_, v___x_1544_);
lean_dec(v___x_1543_);
v___x_1546_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1546_, 0, v___x_1545_);
return v___x_1546_;
}
}
v___jp_1547_:
{
if (v___y_1548_ == 0)
{
uint32_t v___x_1549_; uint8_t v___x_1550_; 
v___x_1549_ = 97;
v___x_1550_ = lean_uint32_dec_le(v___x_1549_, v_c_1525_);
if (v___x_1550_ == 0)
{
v___y_1536_ = v___x_1550_;
goto v___jp_1535_;
}
else
{
uint32_t v___x_1551_; uint8_t v___x_1552_; 
v___x_1551_ = 102;
v___x_1552_ = lean_uint32_dec_le(v_c_1525_, v___x_1551_);
v___y_1536_ = v___x_1552_;
goto v___jp_1535_;
}
}
else
{
lean_object* v___x_1553_; lean_object* v___x_1554_; lean_object* v___x_1555_; lean_object* v___x_1556_; 
v___x_1553_ = lean_uint32_to_nat(v_c_1525_);
v___x_1554_ = lean_unsigned_to_nat(48u);
v___x_1555_ = lean_nat_sub(v___x_1553_, v___x_1554_);
lean_dec(v___x_1553_);
v___x_1556_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1556_, 0, v___x_1555_);
return v___x_1556_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_hexDigit___boxed(lean_object* v_c_1561_){
_start:
{
uint32_t v_c_boxed_1562_; lean_object* v_res_1563_; 
v_c_boxed_1562_ = lean_unbox_uint32(v_c_1561_);
lean_dec(v_c_1561_);
v_res_1563_ = lp_TensorEngine_TensorEngine_Rules_Protocol_hexDigit(v_c_boxed_1562_);
return v_res_1563_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_pctDecode_go(lean_object* v_s_1565_, lean_object* v_a_1566_, lean_object* v_a_1567_){
_start:
{
if (lean_obj_tag(v_a_1566_) == 0)
{
lean_object* v___x_1574_; lean_object* v___x_1575_; 
v___x_1574_ = l_List_reverse___redArg(v_a_1567_);
v___x_1575_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1575_, 0, v___x_1574_);
return v___x_1575_;
}
else
{
lean_object* v_head_1576_; lean_object* v_tail_1577_; uint32_t v_c_1579_; lean_object* v_acc_1580_; uint32_t v___x_1588_; uint32_t v___x_1589_; uint8_t v___x_1590_; 
v_head_1576_ = lean_ctor_get(v_a_1566_, 0);
lean_inc(v_head_1576_);
v_tail_1577_ = lean_ctor_get(v_a_1566_, 1);
lean_inc(v_tail_1577_);
lean_dec_ref_known(v_a_1566_, 2);
v___x_1588_ = 37;
v___x_1589_ = lean_unbox_uint32(v_head_1576_);
v___x_1590_ = lean_uint32_dec_eq(v___x_1589_, v___x_1588_);
if (v___x_1590_ == 0)
{
uint32_t v___x_1591_; 
v___x_1591_ = lean_unbox_uint32(v_head_1576_);
lean_dec(v_head_1576_);
v_c_1579_ = v___x_1591_;
v_acc_1580_ = v_a_1567_;
goto v___jp_1578_;
}
else
{
lean_dec(v_head_1576_);
if (lean_obj_tag(v_tail_1577_) == 1)
{
lean_object* v_tail_1592_; 
v_tail_1592_ = lean_ctor_get(v_tail_1577_, 1);
lean_inc(v_tail_1592_);
if (lean_obj_tag(v_tail_1592_) == 1)
{
lean_object* v_head_1593_; lean_object* v_head_1594_; lean_object* v_tail_1595_; lean_object* v___x_1597_; uint8_t v_isShared_1598_; uint8_t v_isSharedCheck_1614_; 
v_head_1593_ = lean_ctor_get(v_tail_1577_, 0);
lean_inc(v_head_1593_);
lean_dec_ref_known(v_tail_1577_, 2);
v_head_1594_ = lean_ctor_get(v_tail_1592_, 0);
v_tail_1595_ = lean_ctor_get(v_tail_1592_, 1);
v_isSharedCheck_1614_ = !lean_is_exclusive(v_tail_1592_);
if (v_isSharedCheck_1614_ == 0)
{
v___x_1597_ = v_tail_1592_;
v_isShared_1598_ = v_isSharedCheck_1614_;
goto v_resetjp_1596_;
}
else
{
lean_inc(v_tail_1595_);
lean_inc(v_head_1594_);
lean_dec(v_tail_1592_);
v___x_1597_ = lean_box(0);
v_isShared_1598_ = v_isSharedCheck_1614_;
goto v_resetjp_1596_;
}
v_resetjp_1596_:
{
uint32_t v___x_1599_; lean_object* v___x_1600_; 
v___x_1599_ = lean_unbox_uint32(v_head_1593_);
lean_dec(v_head_1593_);
v___x_1600_ = lp_TensorEngine_TensorEngine_Rules_Protocol_hexDigit(v___x_1599_);
if (lean_obj_tag(v___x_1600_) == 1)
{
lean_object* v_val_1601_; uint32_t v___x_1602_; lean_object* v___x_1603_; 
v_val_1601_ = lean_ctor_get(v___x_1600_, 0);
lean_inc(v_val_1601_);
lean_dec_ref_known(v___x_1600_, 1);
v___x_1602_ = lean_unbox_uint32(v_head_1594_);
lean_dec(v_head_1594_);
v___x_1603_ = lp_TensorEngine_TensorEngine_Rules_Protocol_hexDigit(v___x_1602_);
if (lean_obj_tag(v___x_1603_) == 1)
{
lean_object* v_val_1604_; lean_object* v___x_1605_; lean_object* v___x_1606_; lean_object* v___x_1607_; uint8_t v___x_1608_; lean_object* v___x_1609_; lean_object* v___x_1611_; 
v_val_1604_ = lean_ctor_get(v___x_1603_, 0);
lean_inc(v_val_1604_);
lean_dec_ref_known(v___x_1603_, 1);
v___x_1605_ = lean_unsigned_to_nat(16u);
v___x_1606_ = lean_nat_mul(v___x_1605_, v_val_1601_);
lean_dec(v_val_1601_);
v___x_1607_ = lean_nat_add(v___x_1606_, v_val_1604_);
lean_dec(v_val_1604_);
lean_dec(v___x_1606_);
v___x_1608_ = lean_uint8_of_nat(v___x_1607_);
lean_dec(v___x_1607_);
v___x_1609_ = lean_box(v___x_1608_);
if (v_isShared_1598_ == 0)
{
lean_ctor_set(v___x_1597_, 1, v_a_1567_);
lean_ctor_set(v___x_1597_, 0, v___x_1609_);
v___x_1611_ = v___x_1597_;
goto v_reusejp_1610_;
}
else
{
lean_object* v_reuseFailAlloc_1613_; 
v_reuseFailAlloc_1613_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1613_, 0, v___x_1609_);
lean_ctor_set(v_reuseFailAlloc_1613_, 1, v_a_1567_);
v___x_1611_ = v_reuseFailAlloc_1613_;
goto v_reusejp_1610_;
}
v_reusejp_1610_:
{
v_a_1566_ = v_tail_1595_;
v_a_1567_ = v___x_1611_;
goto _start;
}
}
else
{
lean_dec(v___x_1603_);
lean_dec(v_val_1601_);
lean_del_object(v___x_1597_);
lean_dec(v_tail_1595_);
lean_dec(v_a_1567_);
goto v___jp_1568_;
}
}
else
{
lean_dec(v___x_1600_);
lean_del_object(v___x_1597_);
lean_dec(v_tail_1595_);
lean_dec(v_head_1594_);
lean_dec(v_a_1567_);
goto v___jp_1568_;
}
}
}
else
{
lean_dec(v_tail_1592_);
v_c_1579_ = v___x_1588_;
v_acc_1580_ = v_a_1567_;
goto v___jp_1578_;
}
}
else
{
v_c_1579_ = v___x_1588_;
v_acc_1580_ = v_a_1567_;
goto v___jp_1578_;
}
}
v___jp_1578_:
{
lean_object* v___x_1581_; lean_object* v___x_1582_; lean_object* v___x_1583_; lean_object* v___x_1584_; lean_object* v___x_1585_; lean_object* v___x_1586_; 
v___x_1581_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_nat___closed__1));
v___x_1582_ = lean_string_push(v___x_1581_, v_c_1579_);
v___x_1583_ = lean_string_to_utf8(v___x_1582_);
lean_dec_ref(v___x_1582_);
v___x_1584_ = l_ByteArray_toList(v___x_1583_);
lean_dec_ref(v___x_1583_);
v___x_1585_ = l_List_reverse___redArg(v___x_1584_);
v___x_1586_ = l_List_appendTR___redArg(v___x_1585_, v_acc_1580_);
v_a_1566_ = v_tail_1577_;
v_a_1567_ = v___x_1586_;
goto _start;
}
}
v___jp_1568_:
{
lean_object* v___x_1569_; lean_object* v___x_1570_; lean_object* v___x_1571_; lean_object* v___x_1572_; lean_object* v___x_1573_; 
v___x_1569_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_pctDecode_go___closed__0));
v___x_1570_ = lean_string_append(v___x_1569_, v_s_1565_);
v___x_1571_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseRatTok___closed__1));
v___x_1572_ = lean_string_append(v___x_1570_, v___x_1571_);
v___x_1573_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_1573_, 0, v___x_1572_);
return v___x_1573_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_pctDecode_go___boxed(lean_object* v_s_1615_, lean_object* v_a_1616_, lean_object* v_a_1617_){
_start:
{
lean_object* v_res_1618_; 
v_res_1618_ = lp_TensorEngine_TensorEngine_Rules_Protocol_pctDecode_go(v_s_1615_, v_a_1616_, v_a_1617_);
lean_dec_ref(v_s_1615_);
return v_res_1618_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_pctDecode(lean_object* v_s_1620_){
_start:
{
lean_object* v___x_1621_; lean_object* v___x_1622_; lean_object* v___x_1623_; 
lean_inc_ref(v_s_1620_);
v___x_1621_ = lean_string_data(v_s_1620_);
v___x_1622_ = lean_box(0);
v___x_1623_ = lp_TensorEngine_TensorEngine_Rules_Protocol_pctDecode_go(v_s_1620_, v___x_1621_, v___x_1622_);
if (lean_obj_tag(v___x_1623_) == 0)
{
lean_object* v_a_1624_; lean_object* v___x_1626_; uint8_t v_isShared_1627_; uint8_t v_isSharedCheck_1631_; 
lean_dec_ref(v_s_1620_);
v_a_1624_ = lean_ctor_get(v___x_1623_, 0);
v_isSharedCheck_1631_ = !lean_is_exclusive(v___x_1623_);
if (v_isSharedCheck_1631_ == 0)
{
v___x_1626_ = v___x_1623_;
v_isShared_1627_ = v_isSharedCheck_1631_;
goto v_resetjp_1625_;
}
else
{
lean_inc(v_a_1624_);
lean_dec(v___x_1623_);
v___x_1626_ = lean_box(0);
v_isShared_1627_ = v_isSharedCheck_1631_;
goto v_resetjp_1625_;
}
v_resetjp_1625_:
{
lean_object* v___x_1629_; 
if (v_isShared_1627_ == 0)
{
v___x_1629_ = v___x_1626_;
goto v_reusejp_1628_;
}
else
{
lean_object* v_reuseFailAlloc_1630_; 
v_reuseFailAlloc_1630_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1630_, 0, v_a_1624_);
v___x_1629_ = v_reuseFailAlloc_1630_;
goto v_reusejp_1628_;
}
v_reusejp_1628_:
{
return v___x_1629_;
}
}
}
else
{
lean_object* v_a_1632_; lean_object* v___x_1634_; uint8_t v_isShared_1635_; uint8_t v_isSharedCheck_1650_; 
v_a_1632_ = lean_ctor_get(v___x_1623_, 0);
v_isSharedCheck_1650_ = !lean_is_exclusive(v___x_1623_);
if (v_isSharedCheck_1650_ == 0)
{
v___x_1634_ = v___x_1623_;
v_isShared_1635_ = v_isSharedCheck_1650_;
goto v_resetjp_1633_;
}
else
{
lean_inc(v_a_1632_);
lean_dec(v___x_1623_);
v___x_1634_ = lean_box(0);
v_isShared_1635_ = v_isSharedCheck_1650_;
goto v_resetjp_1633_;
}
v_resetjp_1633_:
{
lean_object* v___x_1636_; lean_object* v___x_1637_; uint8_t v___x_1638_; 
v___x_1636_ = lean_array_mk(v_a_1632_);
v___x_1637_ = lean_byte_array_mk(v___x_1636_);
v___x_1638_ = lean_string_validate_utf8(v___x_1637_);
if (v___x_1638_ == 0)
{
lean_object* v___x_1639_; lean_object* v___x_1640_; lean_object* v___x_1641_; lean_object* v___x_1642_; lean_object* v___x_1644_; 
lean_dec_ref(v___x_1637_);
v___x_1639_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_pctDecode___closed__0));
v___x_1640_ = lean_string_append(v___x_1639_, v_s_1620_);
lean_dec_ref(v_s_1620_);
v___x_1641_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseRatTok___closed__1));
v___x_1642_ = lean_string_append(v___x_1640_, v___x_1641_);
if (v_isShared_1635_ == 0)
{
lean_ctor_set_tag(v___x_1634_, 0);
lean_ctor_set(v___x_1634_, 0, v___x_1642_);
v___x_1644_ = v___x_1634_;
goto v_reusejp_1643_;
}
else
{
lean_object* v_reuseFailAlloc_1645_; 
v_reuseFailAlloc_1645_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1645_, 0, v___x_1642_);
v___x_1644_ = v_reuseFailAlloc_1645_;
goto v_reusejp_1643_;
}
v_reusejp_1643_:
{
return v___x_1644_;
}
}
else
{
lean_object* v___x_1646_; lean_object* v___x_1648_; 
lean_dec_ref(v_s_1620_);
v___x_1646_ = lean_string_from_utf8_unchecked(v___x_1637_);
if (v_isShared_1635_ == 0)
{
lean_ctor_set(v___x_1634_, 0, v___x_1646_);
v___x_1648_ = v___x_1634_;
goto v_reusejp_1647_;
}
else
{
lean_object* v_reuseFailAlloc_1649_; 
v_reuseFailAlloc_1649_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1649_, 0, v___x_1646_);
v___x_1648_ = v_reuseFailAlloc_1649_;
goto v_reusejp_1647_;
}
v_reusejp_1647_:
{
return v___x_1648_;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Protocol_parseFields_spec__0(lean_object* v_a_1654_, lean_object* v_a_1655_){
_start:
{
if (lean_obj_tag(v_a_1654_) == 0)
{
lean_object* v___x_1656_; 
v___x_1656_ = l_List_reverse___redArg(v_a_1655_);
return v___x_1656_;
}
else
{
lean_object* v_head_1657_; lean_object* v_tail_1658_; lean_object* v___x_1660_; uint8_t v_isShared_1661_; uint8_t v_isSharedCheck_1683_; 
v_head_1657_ = lean_ctor_get(v_a_1654_, 0);
v_tail_1658_ = lean_ctor_get(v_a_1654_, 1);
v_isSharedCheck_1683_ = !lean_is_exclusive(v_a_1654_);
if (v_isSharedCheck_1683_ == 0)
{
v___x_1660_ = v_a_1654_;
v_isShared_1661_ = v_isSharedCheck_1683_;
goto v_resetjp_1659_;
}
else
{
lean_inc(v_tail_1658_);
lean_inc(v_head_1657_);
lean_dec(v_a_1654_);
v___x_1660_ = lean_box(0);
v_isShared_1661_ = v_isSharedCheck_1683_;
goto v_resetjp_1659_;
}
v_resetjp_1659_:
{
lean_object* v___y_1663_; lean_object* v___x_1668_; lean_object* v___x_1669_; lean_object* v___x_1670_; lean_object* v___x_1671_; 
v___x_1668_ = ((lean_object*)(lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Protocol_parseFields_spec__0___closed__0));
v___x_1669_ = lean_unsigned_to_nat(0u);
v___x_1670_ = lean_box(0);
v___x_1671_ = l_String_splitOnAux(v_head_1657_, v___x_1668_, v___x_1669_, v___x_1669_, v___x_1669_, v___x_1670_);
lean_dec(v_head_1657_);
if (lean_obj_tag(v___x_1671_) == 0)
{
lean_object* v___x_1672_; 
v___x_1672_ = ((lean_object*)(lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Protocol_parseFields_spec__0___closed__1));
v___y_1663_ = v___x_1672_;
goto v___jp_1662_;
}
else
{
lean_object* v_head_1673_; lean_object* v_tail_1674_; lean_object* v___x_1676_; uint8_t v_isShared_1677_; uint8_t v_isSharedCheck_1682_; 
v_head_1673_ = lean_ctor_get(v___x_1671_, 0);
v_tail_1674_ = lean_ctor_get(v___x_1671_, 1);
v_isSharedCheck_1682_ = !lean_is_exclusive(v___x_1671_);
if (v_isSharedCheck_1682_ == 0)
{
v___x_1676_ = v___x_1671_;
v_isShared_1677_ = v_isSharedCheck_1682_;
goto v_resetjp_1675_;
}
else
{
lean_inc(v_tail_1674_);
lean_inc(v_head_1673_);
lean_dec(v___x_1671_);
v___x_1676_ = lean_box(0);
v_isShared_1677_ = v_isSharedCheck_1682_;
goto v_resetjp_1675_;
}
v_resetjp_1675_:
{
lean_object* v___x_1678_; lean_object* v___x_1680_; 
v___x_1678_ = l_String_intercalate(v___x_1668_, v_tail_1674_);
if (v_isShared_1677_ == 0)
{
lean_ctor_set_tag(v___x_1676_, 0);
lean_ctor_set(v___x_1676_, 1, v___x_1678_);
v___x_1680_ = v___x_1676_;
goto v_reusejp_1679_;
}
else
{
lean_object* v_reuseFailAlloc_1681_; 
v_reuseFailAlloc_1681_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1681_, 0, v_head_1673_);
lean_ctor_set(v_reuseFailAlloc_1681_, 1, v___x_1678_);
v___x_1680_ = v_reuseFailAlloc_1681_;
goto v_reusejp_1679_;
}
v_reusejp_1679_:
{
v___y_1663_ = v___x_1680_;
goto v___jp_1662_;
}
}
}
v___jp_1662_:
{
lean_object* v___x_1665_; 
if (v_isShared_1661_ == 0)
{
lean_ctor_set(v___x_1660_, 1, v_a_1655_);
lean_ctor_set(v___x_1660_, 0, v___y_1663_);
v___x_1665_ = v___x_1660_;
goto v_reusejp_1664_;
}
else
{
lean_object* v_reuseFailAlloc_1667_; 
v_reuseFailAlloc_1667_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1667_, 0, v___y_1663_);
lean_ctor_set(v_reuseFailAlloc_1667_, 1, v_a_1655_);
v___x_1665_ = v_reuseFailAlloc_1667_;
goto v_reusejp_1664_;
}
v_reusejp_1664_:
{
v_a_1654_ = v_tail_1658_;
v_a_1655_ = v___x_1665_;
goto _start;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseFields(lean_object* v_toks_1684_){
_start:
{
lean_object* v___x_1685_; lean_object* v___x_1686_; 
v___x_1685_ = lean_box(0);
v___x_1686_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Protocol_parseFields_spec__0(v_toks_1684_, v___x_1685_);
return v___x_1686_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_parseGOp_spec__1(lean_object* v_x_1688_, lean_object* v_x_1689_){
_start:
{
if (lean_obj_tag(v_x_1688_) == 0)
{
lean_object* v___x_1690_; lean_object* v___x_1691_; 
v___x_1690_ = l_List_reverse___redArg(v_x_1689_);
v___x_1691_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1691_, 0, v___x_1690_);
return v___x_1691_;
}
else
{
lean_object* v_head_1692_; lean_object* v_tail_1693_; lean_object* v___x_1695_; uint8_t v_isShared_1696_; uint8_t v_isSharedCheck_1711_; 
v_head_1692_ = lean_ctor_get(v_x_1688_, 0);
v_tail_1693_ = lean_ctor_get(v_x_1688_, 1);
v_isSharedCheck_1711_ = !lean_is_exclusive(v_x_1688_);
if (v_isSharedCheck_1711_ == 0)
{
v___x_1695_ = v_x_1688_;
v_isShared_1696_ = v_isSharedCheck_1711_;
goto v_resetjp_1694_;
}
else
{
lean_inc(v_tail_1693_);
lean_inc(v_head_1692_);
lean_dec(v_x_1688_);
v___x_1695_ = lean_box(0);
v_isShared_1696_ = v_isSharedCheck_1711_;
goto v_resetjp_1694_;
}
v_resetjp_1694_:
{
lean_object* v___x_1697_; lean_object* v___x_1698_; lean_object* v___x_1699_; lean_object* v___x_1700_; 
v___x_1697_ = lean_unsigned_to_nat(0u);
v___x_1698_ = lean_string_utf8_byte_size(v_head_1692_);
lean_inc(v_head_1692_);
v___x_1699_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_1699_, 0, v_head_1692_);
lean_ctor_set(v___x_1699_, 1, v___x_1697_);
lean_ctor_set(v___x_1699_, 2, v___x_1698_);
v___x_1700_ = l_String_Slice_toNat_x3f(v___x_1699_);
lean_dec_ref_known(v___x_1699_, 3);
if (lean_obj_tag(v___x_1700_) == 0)
{
lean_object* v___x_1701_; lean_object* v___x_1702_; lean_object* v___x_1703_; lean_object* v___x_1704_; lean_object* v___x_1705_; 
lean_del_object(v___x_1695_);
lean_dec(v_tail_1693_);
lean_dec(v_x_1689_);
v___x_1701_ = ((lean_object*)(lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_parseGOp_spec__1___closed__0));
v___x_1702_ = lean_string_append(v___x_1701_, v_head_1692_);
lean_dec(v_head_1692_);
v___x_1703_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseRatTok___closed__1));
v___x_1704_ = lean_string_append(v___x_1702_, v___x_1703_);
v___x_1705_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_1705_, 0, v___x_1704_);
return v___x_1705_;
}
else
{
lean_object* v_val_1706_; lean_object* v___x_1708_; 
lean_dec(v_head_1692_);
v_val_1706_ = lean_ctor_get(v___x_1700_, 0);
lean_inc(v_val_1706_);
lean_dec_ref_known(v___x_1700_, 1);
if (v_isShared_1696_ == 0)
{
lean_ctor_set(v___x_1695_, 1, v_x_1689_);
lean_ctor_set(v___x_1695_, 0, v_val_1706_);
v___x_1708_ = v___x_1695_;
goto v_reusejp_1707_;
}
else
{
lean_object* v_reuseFailAlloc_1710_; 
v_reuseFailAlloc_1710_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1710_, 0, v_val_1706_);
lean_ctor_set(v_reuseFailAlloc_1710_, 1, v_x_1689_);
v___x_1708_ = v_reuseFailAlloc_1710_;
goto v_reusejp_1707_;
}
v_reusejp_1707_:
{
v_x_1688_ = v_tail_1693_;
v_x_1689_ = v___x_1708_;
goto _start;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_filterTR_loop___at___00TensorEngine_Rules_Protocol_parseGOp_spec__0(lean_object* v_a_1712_, lean_object* v_a_1713_){
_start:
{
if (lean_obj_tag(v_a_1712_) == 0)
{
lean_object* v___x_1714_; 
v___x_1714_ = l_List_reverse___redArg(v_a_1713_);
return v___x_1714_;
}
else
{
lean_object* v_head_1715_; lean_object* v_tail_1716_; lean_object* v___x_1718_; uint8_t v_isShared_1719_; uint8_t v_isSharedCheck_1727_; 
v_head_1715_ = lean_ctor_get(v_a_1712_, 0);
v_tail_1716_ = lean_ctor_get(v_a_1712_, 1);
v_isSharedCheck_1727_ = !lean_is_exclusive(v_a_1712_);
if (v_isSharedCheck_1727_ == 0)
{
v___x_1718_ = v_a_1712_;
v_isShared_1719_ = v_isSharedCheck_1727_;
goto v_resetjp_1717_;
}
else
{
lean_inc(v_tail_1716_);
lean_inc(v_head_1715_);
lean_dec(v_a_1712_);
v___x_1718_ = lean_box(0);
v_isShared_1719_ = v_isSharedCheck_1727_;
goto v_resetjp_1717_;
}
v_resetjp_1717_:
{
lean_object* v___x_1720_; uint8_t v___x_1721_; 
v___x_1720_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_nat___closed__1));
v___x_1721_ = lean_string_dec_eq(v_head_1715_, v___x_1720_);
if (v___x_1721_ == 0)
{
lean_object* v___x_1723_; 
if (v_isShared_1719_ == 0)
{
lean_ctor_set(v___x_1718_, 1, v_a_1713_);
v___x_1723_ = v___x_1718_;
goto v_reusejp_1722_;
}
else
{
lean_object* v_reuseFailAlloc_1725_; 
v_reuseFailAlloc_1725_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1725_, 0, v_head_1715_);
lean_ctor_set(v_reuseFailAlloc_1725_, 1, v_a_1713_);
v___x_1723_ = v_reuseFailAlloc_1725_;
goto v_reusejp_1722_;
}
v_reusejp_1722_:
{
v_a_1712_ = v_tail_1716_;
v_a_1713_ = v___x_1723_;
goto _start;
}
}
else
{
lean_del_object(v___x_1718_);
lean_dec(v_head_1715_);
v_a_1712_ = v_tail_1716_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_parseGOp(lean_object* v_enc_1731_){
_start:
{
lean_object* v___y_1733_; lean_object* v___y_1734_; lean_object* v___y_1735_; lean_object* v___y_1736_; lean_object* v___y_1737_; lean_object* v___x_1740_; 
v___x_1740_ = lp_TensorEngine_TensorEngine_Rules_Protocol_pctDecode(v_enc_1731_);
if (lean_obj_tag(v___x_1740_) == 0)
{
lean_object* v_a_1741_; lean_object* v___x_1743_; uint8_t v_isShared_1744_; uint8_t v_isSharedCheck_1748_; 
v_a_1741_ = lean_ctor_get(v___x_1740_, 0);
v_isSharedCheck_1748_ = !lean_is_exclusive(v___x_1740_);
if (v_isSharedCheck_1748_ == 0)
{
v___x_1743_ = v___x_1740_;
v_isShared_1744_ = v_isSharedCheck_1748_;
goto v_resetjp_1742_;
}
else
{
lean_inc(v_a_1741_);
lean_dec(v___x_1740_);
v___x_1743_ = lean_box(0);
v_isShared_1744_ = v_isSharedCheck_1748_;
goto v_resetjp_1742_;
}
v_resetjp_1742_:
{
lean_object* v___x_1746_; 
if (v_isShared_1744_ == 0)
{
v___x_1746_ = v___x_1743_;
goto v_reusejp_1745_;
}
else
{
lean_object* v_reuseFailAlloc_1747_; 
v_reuseFailAlloc_1747_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1747_, 0, v_a_1741_);
v___x_1746_ = v_reuseFailAlloc_1747_;
goto v_reusejp_1745_;
}
v_reusejp_1745_:
{
return v___x_1746_;
}
}
}
else
{
lean_object* v_a_1749_; lean_object* v___x_1750_; lean_object* v___x_1751_; lean_object* v___x_1752_; lean_object* v___x_1753_; lean_object* v___x_1754_; lean_object* v___x_1755_; lean_object* v_inputs_1757_; lean_object* v___x_1794_; lean_object* v___x_1795_; lean_object* v___x_1796_; uint8_t v___x_1797_; 
v_a_1749_ = lean_ctor_get(v___x_1740_, 0);
lean_inc(v_a_1749_);
lean_dec_ref_known(v___x_1740_, 1);
v___x_1750_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_runRule___closed__3));
v___x_1751_ = lean_unsigned_to_nat(0u);
v___x_1752_ = lean_box(0);
v___x_1753_ = l_String_splitOnAux(v_a_1749_, v___x_1750_, v___x_1751_, v___x_1751_, v___x_1751_, v___x_1752_);
lean_dec(v_a_1749_);
v___x_1754_ = lp_TensorEngine_List_filterTR_loop___at___00TensorEngine_Rules_Protocol_parseGOp_spec__0(v___x_1753_, v___x_1752_);
v___x_1755_ = lp_TensorEngine_TensorEngine_Rules_Protocol_parseFields(v___x_1754_);
v___x_1794_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseGOp___closed__1));
v___x_1795_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseList___closed__0));
v___x_1796_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v___x_1755_, v___x_1794_, v___x_1795_);
v___x_1797_ = lean_string_dec_eq(v___x_1796_, v___x_1795_);
if (v___x_1797_ == 0)
{
lean_object* v___x_1798_; lean_object* v___x_1799_; lean_object* v___x_1800_; 
v___x_1798_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseGOp___closed__2));
v___x_1799_ = l_String_splitOnAux(v___x_1796_, v___x_1798_, v___x_1751_, v___x_1751_, v___x_1751_, v___x_1752_);
lean_dec_ref(v___x_1796_);
v___x_1800_ = lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_parseGOp_spec__1(v___x_1799_, v___x_1752_);
if (lean_obj_tag(v___x_1800_) == 0)
{
lean_object* v_a_1801_; lean_object* v___x_1803_; uint8_t v_isShared_1804_; uint8_t v_isSharedCheck_1808_; 
lean_dec(v___x_1755_);
v_a_1801_ = lean_ctor_get(v___x_1800_, 0);
v_isSharedCheck_1808_ = !lean_is_exclusive(v___x_1800_);
if (v_isSharedCheck_1808_ == 0)
{
v___x_1803_ = v___x_1800_;
v_isShared_1804_ = v_isSharedCheck_1808_;
goto v_resetjp_1802_;
}
else
{
lean_inc(v_a_1801_);
lean_dec(v___x_1800_);
v___x_1803_ = lean_box(0);
v_isShared_1804_ = v_isSharedCheck_1808_;
goto v_resetjp_1802_;
}
v_resetjp_1802_:
{
lean_object* v___x_1806_; 
if (v_isShared_1804_ == 0)
{
v___x_1806_ = v___x_1803_;
goto v_reusejp_1805_;
}
else
{
lean_object* v_reuseFailAlloc_1807_; 
v_reuseFailAlloc_1807_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1807_, 0, v_a_1801_);
v___x_1806_ = v_reuseFailAlloc_1807_;
goto v_reusejp_1805_;
}
v_reusejp_1805_:
{
return v___x_1806_;
}
}
}
else
{
lean_object* v_a_1809_; 
v_a_1809_ = lean_ctor_get(v___x_1800_, 0);
lean_inc(v_a_1809_);
lean_dec_ref_known(v___x_1800_, 1);
v_inputs_1757_ = v_a_1809_;
goto v___jp_1756_;
}
}
else
{
lean_dec_ref(v___x_1796_);
v_inputs_1757_ = v___x_1752_;
goto v___jp_1756_;
}
v___jp_1756_:
{
lean_object* v___x_1758_; 
v___x_1758_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo(v___x_1755_);
if (lean_obj_tag(v___x_1758_) == 0)
{
lean_object* v_a_1759_; lean_object* v___x_1761_; uint8_t v_isShared_1762_; uint8_t v_isSharedCheck_1766_; 
lean_dec(v_inputs_1757_);
lean_dec(v___x_1755_);
v_a_1759_ = lean_ctor_get(v___x_1758_, 0);
v_isSharedCheck_1766_ = !lean_is_exclusive(v___x_1758_);
if (v_isSharedCheck_1766_ == 0)
{
v___x_1761_ = v___x_1758_;
v_isShared_1762_ = v_isSharedCheck_1766_;
goto v_resetjp_1760_;
}
else
{
lean_inc(v_a_1759_);
lean_dec(v___x_1758_);
v___x_1761_ = lean_box(0);
v_isShared_1762_ = v_isSharedCheck_1766_;
goto v_resetjp_1760_;
}
v_resetjp_1760_:
{
lean_object* v___x_1764_; 
if (v_isShared_1762_ == 0)
{
v___x_1764_ = v___x_1761_;
goto v_reusejp_1763_;
}
else
{
lean_object* v_reuseFailAlloc_1765_; 
v_reuseFailAlloc_1765_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1765_, 0, v_a_1759_);
v___x_1764_ = v_reuseFailAlloc_1765_;
goto v_reusejp_1763_;
}
v_reusejp_1763_:
{
return v___x_1764_;
}
}
}
else
{
lean_object* v_a_1767_; lean_object* v___x_1768_; 
v_a_1767_ = lean_ctor_get(v___x_1758_, 0);
lean_inc(v_a_1767_);
lean_dec_ref_known(v___x_1758_, 1);
v___x_1768_ = lp_TensorEngine_TensorEngine_Rules_Protocol_params(v___x_1755_);
if (lean_obj_tag(v___x_1768_) == 0)
{
lean_object* v_a_1769_; lean_object* v___x_1771_; uint8_t v_isShared_1772_; uint8_t v_isSharedCheck_1776_; 
lean_dec(v_a_1767_);
lean_dec(v_inputs_1757_);
lean_dec(v___x_1755_);
v_a_1769_ = lean_ctor_get(v___x_1768_, 0);
v_isSharedCheck_1776_ = !lean_is_exclusive(v___x_1768_);
if (v_isSharedCheck_1776_ == 0)
{
v___x_1771_ = v___x_1768_;
v_isShared_1772_ = v_isSharedCheck_1776_;
goto v_resetjp_1770_;
}
else
{
lean_inc(v_a_1769_);
lean_dec(v___x_1768_);
v___x_1771_ = lean_box(0);
v_isShared_1772_ = v_isSharedCheck_1776_;
goto v_resetjp_1770_;
}
v_resetjp_1770_:
{
lean_object* v___x_1774_; 
if (v_isShared_1772_ == 0)
{
v___x_1774_ = v___x_1771_;
goto v_reusejp_1773_;
}
else
{
lean_object* v_reuseFailAlloc_1775_; 
v_reuseFailAlloc_1775_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1775_, 0, v_a_1769_);
v___x_1774_ = v_reuseFailAlloc_1775_;
goto v_reusejp_1773_;
}
v_reusejp_1773_:
{
return v___x_1774_;
}
}
}
else
{
lean_object* v_a_1777_; lean_object* v___x_1778_; 
v_a_1777_ = lean_ctor_get(v___x_1768_, 0);
lean_inc(v_a_1777_);
lean_dec_ref_known(v___x_1768_, 1);
v___x_1778_ = lp_TensorEngine_TensorEngine_Rules_Protocol_context(v___x_1755_);
if (lean_obj_tag(v___x_1778_) == 0)
{
lean_object* v_a_1779_; lean_object* v___x_1781_; uint8_t v_isShared_1782_; uint8_t v_isSharedCheck_1786_; 
lean_dec(v_a_1777_);
lean_dec(v_a_1767_);
lean_dec(v_inputs_1757_);
lean_dec(v___x_1755_);
v_a_1779_ = lean_ctor_get(v___x_1778_, 0);
v_isSharedCheck_1786_ = !lean_is_exclusive(v___x_1778_);
if (v_isSharedCheck_1786_ == 0)
{
v___x_1781_ = v___x_1778_;
v_isShared_1782_ = v_isSharedCheck_1786_;
goto v_resetjp_1780_;
}
else
{
lean_inc(v_a_1779_);
lean_dec(v___x_1778_);
v___x_1781_ = lean_box(0);
v_isShared_1782_ = v_isSharedCheck_1786_;
goto v_resetjp_1780_;
}
v_resetjp_1780_:
{
lean_object* v___x_1784_; 
if (v_isShared_1782_ == 0)
{
v___x_1784_ = v___x_1781_;
goto v_reusejp_1783_;
}
else
{
lean_object* v_reuseFailAlloc_1785_; 
v_reuseFailAlloc_1785_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1785_, 0, v_a_1779_);
v___x_1784_ = v_reuseFailAlloc_1785_;
goto v_reusejp_1783_;
}
v_reusejp_1783_:
{
return v___x_1784_;
}
}
}
else
{
lean_object* v_a_1787_; lean_object* v___x_1788_; lean_object* v___x_1789_; lean_object* v___x_1790_; uint8_t v___x_1791_; 
v_a_1787_ = lean_ctor_get(v___x_1778_, 0);
lean_inc(v_a_1787_);
lean_dec_ref_known(v___x_1778_, 1);
v___x_1788_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseGOp___closed__0));
v___x_1789_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseOpt___closed__0));
v___x_1790_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v___x_1755_, v___x_1788_, v___x_1789_);
lean_dec(v___x_1755_);
v___x_1791_ = lean_string_dec_eq(v___x_1790_, v___x_1789_);
if (v___x_1791_ == 0)
{
lean_object* v___x_1792_; 
v___x_1792_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1792_, 0, v___x_1790_);
v___y_1733_ = v_inputs_1757_;
v___y_1734_ = v_a_1767_;
v___y_1735_ = v_a_1777_;
v___y_1736_ = v_a_1787_;
v___y_1737_ = v___x_1792_;
goto v___jp_1732_;
}
else
{
lean_object* v___x_1793_; 
lean_dec_ref(v___x_1790_);
v___x_1793_ = lean_box(0);
v___y_1733_ = v_inputs_1757_;
v___y_1734_ = v_a_1767_;
v___y_1735_ = v_a_1777_;
v___y_1736_ = v_a_1787_;
v___y_1737_ = v___x_1793_;
goto v___jp_1732_;
}
}
}
}
}
}
v___jp_1732_:
{
lean_object* v___x_1738_; lean_object* v___x_1739_; 
v___x_1738_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_1738_, 0, v___y_1734_);
lean_ctor_set(v___x_1738_, 1, v___y_1733_);
lean_ctor_set(v___x_1738_, 2, v___y_1735_);
lean_ctor_set(v___x_1738_, 3, v___y_1736_);
lean_ctor_set(v___x_1738_, 4, v___y_1737_);
v___x_1739_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1739_, 0, v___x_1738_);
return v___x_1739_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_showVal(lean_object* v_v_1811_){
_start:
{
lean_object* v_snd_1812_; lean_object* v_snd_1813_; lean_object* v_fst_1814_; lean_object* v_fst_1815_; lean_object* v_fst_1816_; lean_object* v_snd_1817_; lean_object* v___x_1818_; lean_object* v___x_1819_; lean_object* v___x_1820_; lean_object* v___x_1821_; lean_object* v___x_1822_; lean_object* v___x_1823_; lean_object* v___x_1824_; lean_object* v___x_1825_; lean_object* v___x_1826_; lean_object* v___x_1827_; lean_object* v___x_1828_; 
v_snd_1812_ = lean_ctor_get(v_v_1811_, 1);
lean_inc(v_snd_1812_);
v_snd_1813_ = lean_ctor_get(v_snd_1812_, 1);
lean_inc(v_snd_1813_);
v_fst_1814_ = lean_ctor_get(v_v_1811_, 0);
lean_inc(v_fst_1814_);
lean_dec_ref(v_v_1811_);
v_fst_1815_ = lean_ctor_get(v_snd_1812_, 0);
lean_inc(v_fst_1815_);
lean_dec(v_snd_1812_);
v_fst_1816_ = lean_ctor_get(v_snd_1813_, 0);
lean_inc(v_fst_1816_);
v_snd_1817_ = lean_ctor_get(v_snd_1813_, 1);
lean_inc(v_snd_1817_);
lean_dec(v_snd_1813_);
v___x_1818_ = lp_TensorEngine_TensorEngine_Rules_Exp_toStr(v_fst_1814_);
v___x_1819_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_showVal___closed__0));
v___x_1820_ = lean_string_append(v___x_1818_, v___x_1819_);
v___x_1821_ = lp_TensorEngine_TensorEngine_Rules_Protocol_showOpt(v_fst_1815_);
v___x_1822_ = lean_string_append(v___x_1820_, v___x_1821_);
lean_dec_ref(v___x_1821_);
v___x_1823_ = lean_string_append(v___x_1822_, v___x_1819_);
v___x_1824_ = lp_TensorEngine_TensorEngine_Rules_Protocol_showOpt(v_fst_1816_);
v___x_1825_ = lean_string_append(v___x_1823_, v___x_1824_);
lean_dec_ref(v___x_1824_);
v___x_1826_ = lean_string_append(v___x_1825_, v___x_1819_);
v___x_1827_ = lp_TensorEngine_TensorEngine_Rules_Protocol_showOpt(v_snd_1817_);
v___x_1828_ = lean_string_append(v___x_1826_, v___x_1827_);
lean_dec_ref(v___x_1827_);
return v___x_1828_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Protocol_showStreams_spec__0(lean_object* v_a_1829_, lean_object* v_a_1830_){
_start:
{
if (lean_obj_tag(v_a_1829_) == 0)
{
lean_object* v___x_1831_; 
v___x_1831_ = l_List_reverse___redArg(v_a_1830_);
return v___x_1831_;
}
else
{
lean_object* v_head_1832_; lean_object* v_tail_1833_; lean_object* v___x_1835_; uint8_t v_isShared_1836_; uint8_t v_isSharedCheck_1847_; 
v_head_1832_ = lean_ctor_get(v_a_1829_, 0);
v_tail_1833_ = lean_ctor_get(v_a_1829_, 1);
v_isSharedCheck_1847_ = !lean_is_exclusive(v_a_1829_);
if (v_isSharedCheck_1847_ == 0)
{
v___x_1835_ = v_a_1829_;
v_isShared_1836_ = v_isSharedCheck_1847_;
goto v_resetjp_1834_;
}
else
{
lean_inc(v_tail_1833_);
lean_inc(v_head_1832_);
lean_dec(v_a_1829_);
v___x_1835_ = lean_box(0);
v_isShared_1836_ = v_isSharedCheck_1847_;
goto v_resetjp_1834_;
}
v_resetjp_1834_:
{
lean_object* v_fst_1837_; lean_object* v_snd_1838_; lean_object* v___x_1839_; lean_object* v___x_1840_; lean_object* v___x_1841_; lean_object* v___x_1842_; lean_object* v___x_1844_; 
v_fst_1837_ = lean_ctor_get(v_head_1832_, 0);
lean_inc(v_fst_1837_);
v_snd_1838_ = lean_ctor_get(v_head_1832_, 1);
lean_inc(v_snd_1838_);
lean_dec(v_head_1832_);
v___x_1839_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseStructure___closed__1));
v___x_1840_ = lean_string_append(v_fst_1837_, v___x_1839_);
v___x_1841_ = lp_TensorEngine_TensorEngine_Rules_Protocol_showOpt(v_snd_1838_);
v___x_1842_ = lean_string_append(v___x_1840_, v___x_1841_);
lean_dec_ref(v___x_1841_);
if (v_isShared_1836_ == 0)
{
lean_ctor_set(v___x_1835_, 1, v_a_1830_);
lean_ctor_set(v___x_1835_, 0, v___x_1842_);
v___x_1844_ = v___x_1835_;
goto v_reusejp_1843_;
}
else
{
lean_object* v_reuseFailAlloc_1846_; 
v_reuseFailAlloc_1846_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1846_, 0, v___x_1842_);
lean_ctor_set(v_reuseFailAlloc_1846_, 1, v_a_1830_);
v___x_1844_ = v_reuseFailAlloc_1846_;
goto v_reusejp_1843_;
}
v_reusejp_1843_:
{
v_a_1829_ = v_tail_1833_;
v_a_1830_ = v___x_1844_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_showStreams(lean_object* v_S_1848_){
_start:
{
uint8_t v___x_1849_; 
v___x_1849_ = l_List_isEmpty___redArg(v_S_1848_);
if (v___x_1849_ == 0)
{
lean_object* v___x_1850_; lean_object* v___x_1851_; lean_object* v___x_1852_; lean_object* v___x_1853_; 
v___x_1850_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_assumptions___closed__10));
v___x_1851_ = lean_box(0);
v___x_1852_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Protocol_showStreams_spec__0(v_S_1848_, v___x_1851_);
v___x_1853_ = l_String_intercalate(v___x_1850_, v___x_1852_);
return v___x_1853_;
}
else
{
lean_object* v___x_1854_; 
lean_dec(v_S_1848_);
v___x_1854_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseList___closed__0));
return v___x_1854_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_answerSweep_spec__1(lean_object* v_x_1855_, lean_object* v_x_1856_){
_start:
{
if (lean_obj_tag(v_x_1855_) == 0)
{
lean_object* v___x_1857_; lean_object* v___x_1858_; 
v___x_1857_ = l_List_reverse___redArg(v_x_1856_);
v___x_1858_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1858_, 0, v___x_1857_);
return v___x_1858_;
}
else
{
lean_object* v_head_1859_; lean_object* v_tail_1860_; lean_object* v___x_1862_; uint8_t v_isShared_1863_; uint8_t v_isSharedCheck_1878_; 
v_head_1859_ = lean_ctor_get(v_x_1855_, 0);
v_tail_1860_ = lean_ctor_get(v_x_1855_, 1);
v_isSharedCheck_1878_ = !lean_is_exclusive(v_x_1855_);
if (v_isSharedCheck_1878_ == 0)
{
v___x_1862_ = v_x_1855_;
v_isShared_1863_ = v_isSharedCheck_1878_;
goto v_resetjp_1861_;
}
else
{
lean_inc(v_tail_1860_);
lean_inc(v_head_1859_);
lean_dec(v_x_1855_);
v___x_1862_ = lean_box(0);
v_isShared_1863_ = v_isSharedCheck_1878_;
goto v_resetjp_1861_;
}
v_resetjp_1861_:
{
lean_object* v___x_1864_; 
v___x_1864_ = lp_TensorEngine_TensorEngine_Rules_Protocol_parseGOp(v_head_1859_);
if (lean_obj_tag(v___x_1864_) == 0)
{
lean_object* v_a_1865_; lean_object* v___x_1867_; uint8_t v_isShared_1868_; uint8_t v_isSharedCheck_1872_; 
lean_del_object(v___x_1862_);
lean_dec(v_tail_1860_);
lean_dec(v_x_1856_);
v_a_1865_ = lean_ctor_get(v___x_1864_, 0);
v_isSharedCheck_1872_ = !lean_is_exclusive(v___x_1864_);
if (v_isSharedCheck_1872_ == 0)
{
v___x_1867_ = v___x_1864_;
v_isShared_1868_ = v_isSharedCheck_1872_;
goto v_resetjp_1866_;
}
else
{
lean_inc(v_a_1865_);
lean_dec(v___x_1864_);
v___x_1867_ = lean_box(0);
v_isShared_1868_ = v_isSharedCheck_1872_;
goto v_resetjp_1866_;
}
v_resetjp_1866_:
{
lean_object* v___x_1870_; 
if (v_isShared_1868_ == 0)
{
v___x_1870_ = v___x_1867_;
goto v_reusejp_1869_;
}
else
{
lean_object* v_reuseFailAlloc_1871_; 
v_reuseFailAlloc_1871_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1871_, 0, v_a_1865_);
v___x_1870_ = v_reuseFailAlloc_1871_;
goto v_reusejp_1869_;
}
v_reusejp_1869_:
{
return v___x_1870_;
}
}
}
else
{
lean_object* v_a_1873_; lean_object* v___x_1875_; 
v_a_1873_ = lean_ctor_get(v___x_1864_, 0);
lean_inc(v_a_1873_);
lean_dec_ref_known(v___x_1864_, 1);
if (v_isShared_1863_ == 0)
{
lean_ctor_set(v___x_1862_, 1, v_x_1856_);
lean_ctor_set(v___x_1862_, 0, v_a_1873_);
v___x_1875_ = v___x_1862_;
goto v_reusejp_1874_;
}
else
{
lean_object* v_reuseFailAlloc_1877_; 
v_reuseFailAlloc_1877_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1877_, 0, v_a_1873_);
lean_ctor_set(v_reuseFailAlloc_1877_, 1, v_x_1856_);
v___x_1875_ = v_reuseFailAlloc_1877_;
goto v_reusejp_1874_;
}
v_reusejp_1874_:
{
v_x_1855_ = v_tail_1860_;
v_x_1856_ = v___x_1875_;
goto _start;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Protocol_answerSweep_spec__0(lean_object* v_a_1879_, lean_object* v_a_1880_){
_start:
{
if (lean_obj_tag(v_a_1879_) == 0)
{
lean_object* v___x_1881_; 
v___x_1881_ = l_List_reverse___redArg(v_a_1880_);
return v___x_1881_;
}
else
{
lean_object* v_head_1882_; lean_object* v_tail_1883_; lean_object* v___x_1885_; uint8_t v_isShared_1886_; uint8_t v_isSharedCheck_1892_; 
v_head_1882_ = lean_ctor_get(v_a_1879_, 0);
v_tail_1883_ = lean_ctor_get(v_a_1879_, 1);
v_isSharedCheck_1892_ = !lean_is_exclusive(v_a_1879_);
if (v_isSharedCheck_1892_ == 0)
{
v___x_1885_ = v_a_1879_;
v_isShared_1886_ = v_isSharedCheck_1892_;
goto v_resetjp_1884_;
}
else
{
lean_inc(v_tail_1883_);
lean_inc(v_head_1882_);
lean_dec(v_a_1879_);
v___x_1885_ = lean_box(0);
v_isShared_1886_ = v_isSharedCheck_1892_;
goto v_resetjp_1884_;
}
v_resetjp_1884_:
{
lean_object* v___x_1887_; lean_object* v___x_1889_; 
v___x_1887_ = lp_TensorEngine_TensorEngine_Rules_Protocol_showVal(v_head_1882_);
if (v_isShared_1886_ == 0)
{
lean_ctor_set(v___x_1885_, 1, v_a_1880_);
lean_ctor_set(v___x_1885_, 0, v___x_1887_);
v___x_1889_ = v___x_1885_;
goto v_reusejp_1888_;
}
else
{
lean_object* v_reuseFailAlloc_1891_; 
v_reuseFailAlloc_1891_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1891_, 0, v___x_1887_);
lean_ctor_set(v_reuseFailAlloc_1891_, 1, v_a_1880_);
v___x_1889_ = v_reuseFailAlloc_1891_;
goto v_reusejp_1888_;
}
v_reusejp_1888_:
{
v_a_1879_ = v_tail_1883_;
v_a_1880_ = v___x_1889_;
goto _start;
}
}
}
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__27(void){
_start:
{
lean_object* v___x_1923_; lean_object* v___x_1924_; 
v___x_1923_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__26));
v___x_1924_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_opsHalf(v___x_1923_);
return v___x_1924_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__28(void){
_start:
{
lean_object* v___x_1925_; lean_object* v___x_1926_; 
v___x_1925_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__26));
v___x_1926_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_ops(v___x_1925_);
return v___x_1926_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__29(void){
_start:
{
lean_object* v___x_1927_; lean_object* v___x_1928_; 
v___x_1927_ = lean_unsigned_to_nat(5u);
v___x_1928_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_1927_);
return v___x_1928_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__30(void){
_start:
{
lean_object* v___x_1929_; lean_object* v___x_1930_; 
v___x_1929_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__29, &lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__29_once, _init_lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__29);
v___x_1930_ = l_Rat_neg(v___x_1929_);
return v___x_1930_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__31(void){
_start:
{
lean_object* v___x_1931_; lean_object* v___x_1932_; 
v___x_1931_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__30, &lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__30_once, _init_lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__30);
v___x_1932_ = lp_TensorEngine_TensorEngine_Rules_SlowStream_ops(v___x_1931_);
return v___x_1932_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep(lean_object* v_f_1933_){
_start:
{
lean_object* v___y_1935_; lean_object* v___y_1936_; lean_object* v___y_1937_; lean_object* v___y_1938_; lean_object* v___y_1950_; lean_object* v___y_1951_; uint8_t v___y_1952_; lean_object* v___y_1953_; lean_object* v___y_1954_; lean_object* v___x_1961_; lean_object* v___x_1962_; lean_object* v___y_1964_; lean_object* v___y_1965_; lean_object* v_cap_1966_; lean_object* v_fst_1988_; lean_object* v_snd_1989_; lean_object* v_ops_2001_; lean_object* v_name_2011_; lean_object* v___x_2012_; uint8_t v___x_2013_; 
v___x_1961_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__4));
v___x_1962_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseList___closed__0));
v_name_2011_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_1933_, v___x_1961_, v___x_1962_);
v___x_2012_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__14));
v___x_2013_ = lean_string_dec_eq(v_name_2011_, v___x_2012_);
if (v___x_2013_ == 0)
{
lean_object* v___x_2014_; uint8_t v___x_2015_; 
v___x_2014_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__15));
v___x_2015_ = lean_string_dec_eq(v_name_2011_, v___x_2014_);
if (v___x_2015_ == 0)
{
lean_object* v___x_2016_; uint8_t v___x_2017_; 
v___x_2016_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__16));
v___x_2017_ = lean_string_dec_eq(v_name_2011_, v___x_2016_);
if (v___x_2017_ == 0)
{
lean_object* v___x_2018_; uint8_t v___x_2019_; 
v___x_2018_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__17));
v___x_2019_ = lean_string_dec_eq(v_name_2011_, v___x_2018_);
if (v___x_2019_ == 0)
{
lean_object* v___x_2020_; uint8_t v___x_2021_; 
v___x_2020_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__18));
v___x_2021_ = lean_string_dec_eq(v_name_2011_, v___x_2020_);
if (v___x_2021_ == 0)
{
lean_object* v___x_2022_; uint8_t v___x_2023_; 
v___x_2022_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__19));
v___x_2023_ = lean_string_dec_eq(v_name_2011_, v___x_2022_);
if (v___x_2023_ == 0)
{
lean_object* v___x_2024_; uint8_t v___x_2025_; 
v___x_2024_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__20));
v___x_2025_ = lean_string_dec_eq(v_name_2011_, v___x_2024_);
if (v___x_2025_ == 0)
{
lean_object* v___x_2026_; uint8_t v___x_2027_; 
v___x_2026_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__21));
v___x_2027_ = lean_string_dec_eq(v_name_2011_, v___x_2026_);
if (v___x_2027_ == 0)
{
lean_object* v___x_2028_; uint8_t v___x_2029_; 
v___x_2028_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__22));
v___x_2029_ = lean_string_dec_eq(v_name_2011_, v___x_2028_);
if (v___x_2029_ == 0)
{
lean_object* v___x_2030_; uint8_t v___x_2031_; 
v___x_2030_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__23));
v___x_2031_ = lean_string_dec_eq(v_name_2011_, v___x_2030_);
if (v___x_2031_ == 0)
{
lean_object* v___x_2032_; uint8_t v___x_2033_; 
v___x_2032_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__24));
v___x_2033_ = lean_string_dec_eq(v_name_2011_, v___x_2032_);
lean_dec_ref(v_name_2011_);
if (v___x_2033_ == 0)
{
lean_object* v___x_2034_; lean_object* v_enc_2035_; uint8_t v___x_2036_; 
v___x_2034_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__25));
v_enc_2035_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_1933_, v___x_2034_, v___x_1962_);
v___x_2036_ = lean_string_dec_eq(v_enc_2035_, v___x_1962_);
if (v___x_2036_ == 0)
{
lean_object* v___x_2037_; lean_object* v___x_2038_; lean_object* v___x_2039_; lean_object* v___x_2040_; lean_object* v___x_2041_; 
v___x_2037_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseMono___closed__1));
v___x_2038_ = lean_unsigned_to_nat(0u);
v___x_2039_ = lean_box(0);
v___x_2040_ = l_String_splitOnAux(v_enc_2035_, v___x_2037_, v___x_2038_, v___x_2038_, v___x_2038_, v___x_2039_);
lean_dec_ref(v_enc_2035_);
v___x_2041_ = lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_Protocol_answerSweep_spec__1(v___x_2040_, v___x_2039_);
if (lean_obj_tag(v___x_2041_) == 0)
{
lean_object* v_a_2042_; lean_object* v___x_2044_; uint8_t v_isShared_2045_; uint8_t v_isSharedCheck_2049_; 
v_a_2042_ = lean_ctor_get(v___x_2041_, 0);
v_isSharedCheck_2049_ = !lean_is_exclusive(v___x_2041_);
if (v_isSharedCheck_2049_ == 0)
{
v___x_2044_ = v___x_2041_;
v_isShared_2045_ = v_isSharedCheck_2049_;
goto v_resetjp_2043_;
}
else
{
lean_inc(v_a_2042_);
lean_dec(v___x_2041_);
v___x_2044_ = lean_box(0);
v_isShared_2045_ = v_isSharedCheck_2049_;
goto v_resetjp_2043_;
}
v_resetjp_2043_:
{
lean_object* v___x_2047_; 
if (v_isShared_2045_ == 0)
{
v___x_2047_ = v___x_2044_;
goto v_reusejp_2046_;
}
else
{
lean_object* v_reuseFailAlloc_2048_; 
v_reuseFailAlloc_2048_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2048_, 0, v_a_2042_);
v___x_2047_ = v_reuseFailAlloc_2048_;
goto v_reusejp_2046_;
}
v_reusejp_2046_:
{
return v___x_2047_;
}
}
}
else
{
lean_object* v_a_2050_; 
v_a_2050_ = lean_ctor_get(v___x_2041_, 0);
lean_inc(v_a_2050_);
lean_dec_ref_known(v___x_2041_, 1);
v_ops_2001_ = v_a_2050_;
goto v___jp_2000_;
}
}
else
{
lean_object* v___x_2051_; 
lean_dec_ref(v_enc_2035_);
v___x_2051_ = lean_box(0);
v_ops_2001_ = v___x_2051_;
goto v___jp_2000_;
}
}
else
{
lean_object* v___x_2052_; lean_object* v___x_2053_; 
v___x_2052_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__27, &lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__27_once, _init_lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__27);
v___x_2053_ = lean_unsigned_to_nat(1u);
v_fst_1988_ = v___x_2052_;
v_snd_1989_ = v___x_2053_;
goto v___jp_1987_;
}
}
else
{
lean_object* v___x_2054_; lean_object* v___x_2055_; 
lean_dec_ref(v_name_2011_);
v___x_2054_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__28, &lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__28_once, _init_lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__28);
v___x_2055_ = lean_unsigned_to_nat(1u);
v_fst_1988_ = v___x_2054_;
v_snd_1989_ = v___x_2055_;
goto v___jp_1987_;
}
}
else
{
lean_object* v___x_2056_; lean_object* v___x_2057_; 
lean_dec_ref(v_name_2011_);
v___x_2056_ = lp_TensorEngine_TensorEngine_Rules_AttnHd_ops;
v___x_2057_ = lean_unsigned_to_nat(1u);
v_fst_1988_ = v___x_2056_;
v_snd_1989_ = v___x_2057_;
goto v___jp_1987_;
}
}
else
{
lean_object* v___x_2058_; lean_object* v___x_2059_; 
lean_dec_ref(v_name_2011_);
v___x_2058_ = lp_TensorEngine_TensorEngine_Rules_CatNorm_ops;
v___x_2059_ = lean_unsigned_to_nat(1u);
v_fst_1988_ = v___x_2058_;
v_snd_1989_ = v___x_2059_;
goto v___jp_1987_;
}
}
else
{
lean_object* v___x_2060_; lean_object* v___x_2061_; 
lean_dec_ref(v_name_2011_);
v___x_2060_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__31, &lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__31_once, _init_lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__31);
v___x_2061_ = lean_unsigned_to_nat(1u);
v_fst_1988_ = v___x_2060_;
v_snd_1989_ = v___x_2061_;
goto v___jp_1987_;
}
}
else
{
lean_object* v___x_2062_; lean_object* v___x_2063_; 
lean_dec_ref(v_name_2011_);
v___x_2062_ = lp_TensorEngine_TensorEngine_Rules_Ngpt_ops;
v___x_2063_ = lean_unsigned_to_nat(1u);
v_fst_1988_ = v___x_2062_;
v_snd_1989_ = v___x_2063_;
goto v___jp_1987_;
}
}
else
{
lean_object* v___x_2064_; lean_object* v___x_2065_; 
lean_dec_ref(v_name_2011_);
v___x_2064_ = lp_TensorEngine_TensorEngine_Rules_MlpMuon_opsRank;
v___x_2065_ = lean_unsigned_to_nat(1u);
v_fst_1988_ = v___x_2064_;
v_snd_1989_ = v___x_2065_;
goto v___jp_1987_;
}
}
else
{
lean_object* v___x_2066_; lean_object* v___x_2067_; 
lean_dec_ref(v_name_2011_);
v___x_2066_ = lp_TensorEngine_TensorEngine_Rules_MlpMuon_ops;
v___x_2067_ = lean_unsigned_to_nat(1u);
v_fst_1988_ = v___x_2066_;
v_snd_1989_ = v___x_2067_;
goto v___jp_1987_;
}
}
else
{
lean_object* v___x_2068_; lean_object* v___x_2069_; 
lean_dec_ref(v_name_2011_);
v___x_2068_ = lp_TensorEngine_TensorEngine_Rules_Deep_ops;
v___x_2069_ = lean_unsigned_to_nat(1u);
v_fst_1988_ = v___x_2068_;
v_snd_1989_ = v___x_2069_;
goto v___jp_1987_;
}
}
else
{
lean_object* v___x_2070_; lean_object* v___x_2071_; 
lean_dec_ref(v_name_2011_);
v___x_2070_ = lp_TensorEngine_TensorEngine_Rules_Attn_ops;
v___x_2071_ = lean_unsigned_to_nat(1u);
v_fst_1988_ = v___x_2070_;
v_snd_1989_ = v___x_2071_;
goto v___jp_1987_;
}
}
else
{
lean_object* v___x_2072_; lean_object* v___x_2073_; 
lean_dec_ref(v_name_2011_);
v___x_2072_ = lp_TensorEngine_TensorEngine_Rules_Mlp2_ops;
v___x_2073_ = lean_unsigned_to_nat(1u);
v_fst_1988_ = v___x_2072_;
v_snd_1989_ = v___x_2073_;
goto v___jp_1987_;
}
v___jp_1934_:
{
lean_object* v___x_1939_; lean_object* v___x_1940_; lean_object* v___x_1941_; lean_object* v___x_1942_; lean_object* v___x_1943_; lean_object* v___x_1944_; lean_object* v___x_1945_; lean_object* v___x_1946_; lean_object* v___x_1947_; lean_object* v___x_1948_; 
v___x_1939_ = l_Nat_reprFast(v___y_1938_);
v___x_1940_ = lean_string_append(v___y_1936_, v___x_1939_);
lean_dec_ref(v___x_1939_);
v___x_1941_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__0));
v___x_1942_ = lean_string_append(v___x_1940_, v___x_1941_);
v___x_1943_ = lean_string_append(v___x_1942_, v___y_1935_);
lean_dec_ref(v___y_1935_);
v___x_1944_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__1));
v___x_1945_ = lean_string_append(v___x_1943_, v___x_1944_);
v___x_1946_ = lp_TensorEngine_TensorEngine_Rules_Protocol_showStreams(v___y_1937_);
v___x_1947_ = lean_string_append(v___x_1945_, v___x_1946_);
lean_dec_ref(v___x_1946_);
v___x_1948_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1948_, 0, v___x_1947_);
return v___x_1948_;
}
v___jp_1949_:
{
lean_object* v___x_1955_; lean_object* v___x_1956_; lean_object* v___x_1957_; lean_object* v___x_1958_; lean_object* v___x_1959_; 
v___x_1955_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__2));
v___x_1956_ = l_Nat_reprFast(v___y_1950_);
v___x_1957_ = lean_string_append(v___x_1955_, v___x_1956_);
lean_dec_ref(v___x_1956_);
v___x_1958_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__3));
v___x_1959_ = lean_string_append(v___x_1957_, v___x_1958_);
if (v___y_1952_ == 0)
{
v___y_1935_ = v___y_1954_;
v___y_1936_ = v___x_1959_;
v___y_1937_ = v___y_1953_;
v___y_1938_ = v___y_1951_;
goto v___jp_1934_;
}
else
{
lean_object* v___x_1960_; 
lean_dec(v___y_1951_);
v___x_1960_ = lean_unsigned_to_nat(1u);
v___y_1935_ = v___y_1954_;
v___y_1936_ = v___x_1959_;
v___y_1937_ = v___y_1953_;
v___y_1938_ = v___x_1960_;
goto v___jp_1934_;
}
}
v___jp_1963_:
{
lean_object* v___x_1967_; uint8_t v___x_1968_; lean_object* v___x_1969_; lean_object* v___x_1970_; lean_object* v___x_1971_; lean_object* v___x_1972_; 
v___x_1967_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__5));
v___x_1968_ = lp_TensorEngine_TensorEngine_Rules_Protocol_bool(v_f_1933_, v___x_1967_);
v___x_1969_ = lp_TensorEngine_TensorEngine_Rules_inputVals(v___y_1965_);
v___x_1970_ = lean_box(0);
v___x_1971_ = lean_unsigned_to_nat(0u);
v___x_1972_ = lp_TensorEngine_TensorEngine_Rules_evaluateStreams(v___x_1968_, v___y_1964_, v___x_1969_, v_cap_1966_, v___x_1970_, v___x_1971_);
if (lean_obj_tag(v___x_1972_) == 0)
{
lean_object* v___x_1973_; 
v___x_1973_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__7));
return v___x_1973_;
}
else
{
lean_object* v_val_1974_; lean_object* v_snd_1975_; lean_object* v_snd_1976_; lean_object* v_fst_1977_; lean_object* v_fst_1978_; lean_object* v_fst_1979_; lean_object* v_snd_1980_; uint8_t v___x_1981_; 
v_val_1974_ = lean_ctor_get(v___x_1972_, 0);
lean_inc(v_val_1974_);
lean_dec_ref_known(v___x_1972_, 1);
v_snd_1975_ = lean_ctor_get(v_val_1974_, 1);
lean_inc(v_snd_1975_);
v_snd_1976_ = lean_ctor_get(v_snd_1975_, 1);
lean_inc(v_snd_1976_);
v_fst_1977_ = lean_ctor_get(v_val_1974_, 0);
lean_inc(v_fst_1977_);
lean_dec(v_val_1974_);
v_fst_1978_ = lean_ctor_get(v_snd_1975_, 0);
lean_inc(v_fst_1978_);
lean_dec(v_snd_1975_);
v_fst_1979_ = lean_ctor_get(v_snd_1976_, 0);
lean_inc(v_fst_1979_);
v_snd_1980_ = lean_ctor_get(v_snd_1976_, 1);
lean_inc(v_snd_1980_);
lean_dec(v_snd_1976_);
v___x_1981_ = l_List_isEmpty___redArg(v_fst_1977_);
if (v___x_1981_ == 0)
{
lean_object* v___x_1982_; lean_object* v___x_1983_; lean_object* v___x_1984_; uint8_t v___x_1985_; 
v___x_1982_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseList___closed__1));
v___x_1983_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Protocol_answerSweep_spec__0(v_fst_1977_, v___x_1970_);
v___x_1984_ = l_String_intercalate(v___x_1982_, v___x_1983_);
v___x_1985_ = lean_unbox(v_fst_1979_);
lean_dec(v_fst_1979_);
v___y_1950_ = v_snd_1980_;
v___y_1951_ = v___x_1971_;
v___y_1952_ = v___x_1985_;
v___y_1953_ = v_fst_1978_;
v___y_1954_ = v___x_1984_;
goto v___jp_1949_;
}
else
{
uint8_t v___x_1986_; 
lean_dec(v_fst_1977_);
v___x_1986_ = lean_unbox(v_fst_1979_);
lean_dec(v_fst_1979_);
v___y_1950_ = v_snd_1980_;
v___y_1951_ = v___x_1971_;
v___y_1952_ = v___x_1986_;
v___y_1953_ = v_fst_1978_;
v___y_1954_ = v___x_1962_;
goto v___jp_1949_;
}
}
}
v___jp_1987_:
{
lean_object* v___x_1990_; lean_object* v___x_1991_; 
v___x_1990_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__8));
v___x_1991_ = lp_TensorEngine_TensorEngine_Rules_Protocol_lookupField(v_f_1933_, v___x_1990_);
if (lean_obj_tag(v___x_1991_) == 0)
{
lean_object* v___x_1992_; 
v___x_1992_ = lean_unsigned_to_nat(20u);
v___y_1964_ = v_fst_1988_;
v___y_1965_ = v_snd_1989_;
v_cap_1966_ = v___x_1992_;
goto v___jp_1963_;
}
else
{
lean_object* v_val_1993_; lean_object* v___x_1994_; lean_object* v___x_1995_; lean_object* v___x_1996_; lean_object* v___x_1997_; 
v_val_1993_ = lean_ctor_get(v___x_1991_, 0);
lean_inc(v_val_1993_);
lean_dec_ref_known(v___x_1991_, 1);
v___x_1994_ = lean_unsigned_to_nat(0u);
v___x_1995_ = lean_string_utf8_byte_size(v_val_1993_);
v___x_1996_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_1996_, 0, v_val_1993_);
lean_ctor_set(v___x_1996_, 1, v___x_1994_);
lean_ctor_set(v___x_1996_, 2, v___x_1995_);
v___x_1997_ = l_String_Slice_toNat_x3f(v___x_1996_);
lean_dec_ref_known(v___x_1996_, 3);
if (lean_obj_tag(v___x_1997_) == 0)
{
lean_object* v___x_1998_; 
lean_dec(v_snd_1989_);
lean_dec(v_fst_1988_);
v___x_1998_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__10));
return v___x_1998_;
}
else
{
lean_object* v_val_1999_; 
v_val_1999_ = lean_ctor_get(v___x_1997_, 0);
lean_inc(v_val_1999_);
lean_dec_ref_known(v___x_1997_, 1);
v___y_1964_ = v_fst_1988_;
v___y_1965_ = v_snd_1989_;
v_cap_1966_ = v_val_1999_;
goto v___jp_1963_;
}
}
}
v___jp_2000_:
{
lean_object* v___x_2002_; lean_object* v___x_2003_; lean_object* v___x_2004_; lean_object* v___x_2005_; lean_object* v___x_2006_; lean_object* v___x_2007_; lean_object* v___x_2008_; 
v___x_2002_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__11));
v___x_2003_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_bool___closed__0));
v___x_2004_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_1933_, v___x_2002_, v___x_2003_);
v___x_2005_ = lean_unsigned_to_nat(0u);
v___x_2006_ = lean_string_utf8_byte_size(v___x_2004_);
v___x_2007_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_2007_, 0, v___x_2004_);
lean_ctor_set(v___x_2007_, 1, v___x_2005_);
lean_ctor_set(v___x_2007_, 2, v___x_2006_);
v___x_2008_ = l_String_Slice_toNat_x3f(v___x_2007_);
lean_dec_ref_known(v___x_2007_, 3);
if (lean_obj_tag(v___x_2008_) == 0)
{
lean_object* v___x_2009_; 
lean_dec(v_ops_2001_);
v___x_2009_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___closed__13));
return v___x_2009_;
}
else
{
lean_object* v_val_2010_; 
v_val_2010_ = lean_ctor_get(v___x_2008_, 0);
lean_inc(v_val_2010_);
lean_dec_ref_known(v___x_2008_, 1);
v_fst_1988_ = v_ops_2001_;
v_snd_1989_ = v_val_2010_;
goto v___jp_1987_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep___boxed(lean_object* v_f_2074_){
_start:
{
lean_object* v_res_2075_; 
v_res_2075_ = lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep(v_f_2074_);
lean_dec(v_f_2074_);
return v_res_2075_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___lam__0(lean_object* v___x_2076_, lean_object* v___y_2077_){
_start:
{
lean_object* v___x_2078_; lean_object* v___x_2079_; 
v___x_2078_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2078_, 0, v___x_2076_);
lean_ctor_set(v___x_2078_, 1, v___y_2077_);
v___x_2079_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_2079_, 0, v___x_2078_);
return v___x_2079_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___lam__2(lean_object* v_a_2080_, lean_object* v___x_2081_, lean_object* v_a_2082_, lean_object* v___y_2083_){
_start:
{
lean_object* v___x_2084_; 
v___x_2084_ = lp_TensorEngine_TensorEngine_Rules_effectiveCount(v_a_2080_, v___x_2081_, v_a_2082_, v___y_2083_);
if (lean_obj_tag(v___x_2084_) == 0)
{
lean_object* v_a_2085_; lean_object* v___x_2087_; uint8_t v_isShared_2088_; uint8_t v_isSharedCheck_2092_; 
v_a_2085_ = lean_ctor_get(v___x_2084_, 0);
v_isSharedCheck_2092_ = !lean_is_exclusive(v___x_2084_);
if (v_isSharedCheck_2092_ == 0)
{
v___x_2087_ = v___x_2084_;
v_isShared_2088_ = v_isSharedCheck_2092_;
goto v_resetjp_2086_;
}
else
{
lean_inc(v_a_2085_);
lean_dec(v___x_2084_);
v___x_2087_ = lean_box(0);
v_isShared_2088_ = v_isSharedCheck_2092_;
goto v_resetjp_2086_;
}
v_resetjp_2086_:
{
lean_object* v___x_2090_; 
if (v_isShared_2088_ == 0)
{
v___x_2090_ = v___x_2087_;
goto v_reusejp_2089_;
}
else
{
lean_object* v_reuseFailAlloc_2091_; 
v_reuseFailAlloc_2091_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2091_, 0, v_a_2085_);
v___x_2090_ = v_reuseFailAlloc_2091_;
goto v_reusejp_2089_;
}
v_reusejp_2089_:
{
return v___x_2090_;
}
}
}
else
{
lean_object* v_a_2093_; lean_object* v___x_2095_; uint8_t v_isShared_2096_; uint8_t v_isSharedCheck_2112_; 
v_a_2093_ = lean_ctor_get(v___x_2084_, 0);
v_isSharedCheck_2112_ = !lean_is_exclusive(v___x_2084_);
if (v_isSharedCheck_2112_ == 0)
{
v___x_2095_ = v___x_2084_;
v_isShared_2096_ = v_isSharedCheck_2112_;
goto v_resetjp_2094_;
}
else
{
lean_inc(v_a_2093_);
lean_dec(v___x_2084_);
v___x_2095_ = lean_box(0);
v_isShared_2096_ = v_isSharedCheck_2112_;
goto v_resetjp_2094_;
}
v_resetjp_2094_:
{
lean_object* v_fst_2097_; lean_object* v_snd_2098_; lean_object* v___x_2100_; uint8_t v_isShared_2101_; uint8_t v_isSharedCheck_2111_; 
v_fst_2097_ = lean_ctor_get(v_a_2093_, 0);
v_snd_2098_ = lean_ctor_get(v_a_2093_, 1);
v_isSharedCheck_2111_ = !lean_is_exclusive(v_a_2093_);
if (v_isSharedCheck_2111_ == 0)
{
v___x_2100_ = v_a_2093_;
v_isShared_2101_ = v_isSharedCheck_2111_;
goto v_resetjp_2099_;
}
else
{
lean_inc(v_snd_2098_);
lean_inc(v_fst_2097_);
lean_dec(v_a_2093_);
v___x_2100_ = lean_box(0);
v_isShared_2101_ = v_isSharedCheck_2111_;
goto v_resetjp_2099_;
}
v_resetjp_2099_:
{
lean_object* v___x_2102_; lean_object* v___x_2103_; lean_object* v___x_2104_; lean_object* v___x_2106_; 
v___x_2102_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_2102_, 0, v_fst_2097_);
v___x_2103_ = lean_box(0);
v___x_2104_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2104_, 0, v___x_2102_);
lean_ctor_set(v___x_2104_, 1, v___x_2103_);
if (v_isShared_2101_ == 0)
{
lean_ctor_set(v___x_2100_, 0, v___x_2104_);
v___x_2106_ = v___x_2100_;
goto v_reusejp_2105_;
}
else
{
lean_object* v_reuseFailAlloc_2110_; 
v_reuseFailAlloc_2110_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2110_, 0, v___x_2104_);
lean_ctor_set(v_reuseFailAlloc_2110_, 1, v_snd_2098_);
v___x_2106_ = v_reuseFailAlloc_2110_;
goto v_reusejp_2105_;
}
v_reusejp_2105_:
{
lean_object* v___x_2108_; 
if (v_isShared_2096_ == 0)
{
lean_ctor_set(v___x_2095_, 0, v___x_2106_);
v___x_2108_ = v___x_2095_;
goto v_reusejp_2107_;
}
else
{
lean_object* v_reuseFailAlloc_2109_; 
v_reuseFailAlloc_2109_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2109_, 0, v___x_2106_);
v___x_2108_ = v_reuseFailAlloc_2109_;
goto v_reusejp_2107_;
}
v_reusejp_2107_:
{
return v___x_2108_;
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___lam__1(lean_object* v_a_2113_, lean_object* v_a_2114_, lean_object* v_a_2115_, lean_object* v___y_2116_){
_start:
{
lean_object* v___x_2117_; 
v___x_2117_ = lp_TensorEngine_TensorEngine_Rules_propagationGain(v_a_2113_, v_a_2114_, v_a_2115_, v___y_2116_);
if (lean_obj_tag(v___x_2117_) == 0)
{
lean_object* v_a_2118_; lean_object* v___x_2120_; uint8_t v_isShared_2121_; uint8_t v_isSharedCheck_2125_; 
v_a_2118_ = lean_ctor_get(v___x_2117_, 0);
v_isSharedCheck_2125_ = !lean_is_exclusive(v___x_2117_);
if (v_isSharedCheck_2125_ == 0)
{
v___x_2120_ = v___x_2117_;
v_isShared_2121_ = v_isSharedCheck_2125_;
goto v_resetjp_2119_;
}
else
{
lean_inc(v_a_2118_);
lean_dec(v___x_2117_);
v___x_2120_ = lean_box(0);
v_isShared_2121_ = v_isSharedCheck_2125_;
goto v_resetjp_2119_;
}
v_resetjp_2119_:
{
lean_object* v___x_2123_; 
if (v_isShared_2121_ == 0)
{
v___x_2123_ = v___x_2120_;
goto v_reusejp_2122_;
}
else
{
lean_object* v_reuseFailAlloc_2124_; 
v_reuseFailAlloc_2124_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2124_, 0, v_a_2118_);
v___x_2123_ = v_reuseFailAlloc_2124_;
goto v_reusejp_2122_;
}
v_reusejp_2122_:
{
return v___x_2123_;
}
}
}
else
{
lean_object* v_a_2126_; lean_object* v___x_2128_; uint8_t v_isShared_2129_; uint8_t v_isSharedCheck_2145_; 
v_a_2126_ = lean_ctor_get(v___x_2117_, 0);
v_isSharedCheck_2145_ = !lean_is_exclusive(v___x_2117_);
if (v_isSharedCheck_2145_ == 0)
{
v___x_2128_ = v___x_2117_;
v_isShared_2129_ = v_isSharedCheck_2145_;
goto v_resetjp_2127_;
}
else
{
lean_inc(v_a_2126_);
lean_dec(v___x_2117_);
v___x_2128_ = lean_box(0);
v_isShared_2129_ = v_isSharedCheck_2145_;
goto v_resetjp_2127_;
}
v_resetjp_2127_:
{
lean_object* v_fst_2130_; lean_object* v_snd_2131_; lean_object* v___x_2133_; uint8_t v_isShared_2134_; uint8_t v_isSharedCheck_2144_; 
v_fst_2130_ = lean_ctor_get(v_a_2126_, 0);
v_snd_2131_ = lean_ctor_get(v_a_2126_, 1);
v_isSharedCheck_2144_ = !lean_is_exclusive(v_a_2126_);
if (v_isSharedCheck_2144_ == 0)
{
v___x_2133_ = v_a_2126_;
v_isShared_2134_ = v_isSharedCheck_2144_;
goto v_resetjp_2132_;
}
else
{
lean_inc(v_snd_2131_);
lean_inc(v_fst_2130_);
lean_dec(v_a_2126_);
v___x_2133_ = lean_box(0);
v_isShared_2134_ = v_isSharedCheck_2144_;
goto v_resetjp_2132_;
}
v_resetjp_2132_:
{
lean_object* v___x_2135_; lean_object* v___x_2136_; lean_object* v___x_2137_; lean_object* v___x_2139_; 
v___x_2135_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_2135_, 0, v_fst_2130_);
v___x_2136_ = lean_box(0);
v___x_2137_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2137_, 0, v___x_2135_);
lean_ctor_set(v___x_2137_, 1, v___x_2136_);
if (v_isShared_2134_ == 0)
{
lean_ctor_set(v___x_2133_, 0, v___x_2137_);
v___x_2139_ = v___x_2133_;
goto v_reusejp_2138_;
}
else
{
lean_object* v_reuseFailAlloc_2143_; 
v_reuseFailAlloc_2143_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2143_, 0, v___x_2137_);
lean_ctor_set(v_reuseFailAlloc_2143_, 1, v_snd_2131_);
v___x_2139_ = v_reuseFailAlloc_2143_;
goto v_reusejp_2138_;
}
v_reusejp_2138_:
{
lean_object* v___x_2141_; 
if (v_isShared_2129_ == 0)
{
lean_ctor_set(v___x_2128_, 0, v___x_2139_);
v___x_2141_ = v___x_2128_;
goto v_reusejp_2140_;
}
else
{
lean_object* v_reuseFailAlloc_2142_; 
v_reuseFailAlloc_2142_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2142_, 0, v___x_2139_);
v___x_2141_ = v_reuseFailAlloc_2142_;
goto v_reusejp_2140_;
}
v_reusejp_2140_:
{
return v___x_2141_;
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___lam__1___boxed(lean_object* v_a_2146_, lean_object* v_a_2147_, lean_object* v_a_2148_, lean_object* v___y_2149_){
_start:
{
lean_object* v_res_2150_; 
v_res_2150_ = lp_TensorEngine_TensorEngine_Rules_Protocol_answer___lam__1(v_a_2146_, v_a_2147_, v_a_2148_, v___y_2149_);
lean_dec(v_a_2148_);
return v_res_2150_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___lam__3(lean_object* v_a_2151_, lean_object* v_a_2152_, lean_object* v_assumptions_2153_, lean_object* v___y_2154_, lean_object* v___y_2155_){
_start:
{
lean_object* v___x_2156_; 
v___x_2156_ = lp_TensorEngine_TensorEngine_Rules_paramActivation(v_a_2151_, v_a_2152_, v_assumptions_2153_, v___y_2154_, v___y_2155_);
if (lean_obj_tag(v___x_2156_) == 0)
{
lean_object* v_a_2157_; lean_object* v___x_2159_; uint8_t v_isShared_2160_; uint8_t v_isSharedCheck_2164_; 
v_a_2157_ = lean_ctor_get(v___x_2156_, 0);
v_isSharedCheck_2164_ = !lean_is_exclusive(v___x_2156_);
if (v_isSharedCheck_2164_ == 0)
{
v___x_2159_ = v___x_2156_;
v_isShared_2160_ = v_isSharedCheck_2164_;
goto v_resetjp_2158_;
}
else
{
lean_inc(v_a_2157_);
lean_dec(v___x_2156_);
v___x_2159_ = lean_box(0);
v_isShared_2160_ = v_isSharedCheck_2164_;
goto v_resetjp_2158_;
}
v_resetjp_2158_:
{
lean_object* v___x_2162_; 
if (v_isShared_2160_ == 0)
{
v___x_2162_ = v___x_2159_;
goto v_reusejp_2161_;
}
else
{
lean_object* v_reuseFailAlloc_2163_; 
v_reuseFailAlloc_2163_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2163_, 0, v_a_2157_);
v___x_2162_ = v_reuseFailAlloc_2163_;
goto v_reusejp_2161_;
}
v_reusejp_2161_:
{
return v___x_2162_;
}
}
}
else
{
lean_object* v_a_2165_; lean_object* v___x_2167_; uint8_t v_isShared_2168_; uint8_t v_isSharedCheck_2184_; 
v_a_2165_ = lean_ctor_get(v___x_2156_, 0);
v_isSharedCheck_2184_ = !lean_is_exclusive(v___x_2156_);
if (v_isSharedCheck_2184_ == 0)
{
v___x_2167_ = v___x_2156_;
v_isShared_2168_ = v_isSharedCheck_2184_;
goto v_resetjp_2166_;
}
else
{
lean_inc(v_a_2165_);
lean_dec(v___x_2156_);
v___x_2167_ = lean_box(0);
v_isShared_2168_ = v_isSharedCheck_2184_;
goto v_resetjp_2166_;
}
v_resetjp_2166_:
{
lean_object* v_fst_2169_; lean_object* v_snd_2170_; lean_object* v___x_2172_; uint8_t v_isShared_2173_; uint8_t v_isSharedCheck_2183_; 
v_fst_2169_ = lean_ctor_get(v_a_2165_, 0);
v_snd_2170_ = lean_ctor_get(v_a_2165_, 1);
v_isSharedCheck_2183_ = !lean_is_exclusive(v_a_2165_);
if (v_isSharedCheck_2183_ == 0)
{
v___x_2172_ = v_a_2165_;
v_isShared_2173_ = v_isSharedCheck_2183_;
goto v_resetjp_2171_;
}
else
{
lean_inc(v_snd_2170_);
lean_inc(v_fst_2169_);
lean_dec(v_a_2165_);
v___x_2172_ = lean_box(0);
v_isShared_2173_ = v_isSharedCheck_2183_;
goto v_resetjp_2171_;
}
v_resetjp_2171_:
{
lean_object* v___x_2174_; lean_object* v___x_2175_; lean_object* v___x_2176_; lean_object* v___x_2178_; 
v___x_2174_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_2174_, 0, v_fst_2169_);
v___x_2175_ = lean_box(0);
v___x_2176_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2176_, 0, v___x_2174_);
lean_ctor_set(v___x_2176_, 1, v___x_2175_);
if (v_isShared_2173_ == 0)
{
lean_ctor_set(v___x_2172_, 0, v___x_2176_);
v___x_2178_ = v___x_2172_;
goto v_reusejp_2177_;
}
else
{
lean_object* v_reuseFailAlloc_2182_; 
v_reuseFailAlloc_2182_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2182_, 0, v___x_2176_);
lean_ctor_set(v_reuseFailAlloc_2182_, 1, v_snd_2170_);
v___x_2178_ = v_reuseFailAlloc_2182_;
goto v_reusejp_2177_;
}
v_reusejp_2177_:
{
lean_object* v___x_2180_; 
if (v_isShared_2168_ == 0)
{
lean_ctor_set(v___x_2167_, 0, v___x_2178_);
v___x_2180_ = v___x_2167_;
goto v_reusejp_2179_;
}
else
{
lean_object* v_reuseFailAlloc_2181_; 
v_reuseFailAlloc_2181_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2181_, 0, v___x_2178_);
v___x_2180_ = v_reuseFailAlloc_2181_;
goto v_reusejp_2179_;
}
v_reusejp_2179_:
{
return v___x_2180_;
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer(lean_object* v_fn_2223_, lean_object* v_f_2224_){
_start:
{
lean_object* v___x_2225_; 
v___x_2225_ = lp_TensorEngine_TensorEngine_Rules_Protocol_context(v_f_2224_);
if (lean_obj_tag(v___x_2225_) == 0)
{
lean_object* v_a_2226_; lean_object* v___x_2228_; uint8_t v_isShared_2229_; uint8_t v_isSharedCheck_2233_; 
v_a_2226_ = lean_ctor_get(v___x_2225_, 0);
v_isSharedCheck_2233_ = !lean_is_exclusive(v___x_2225_);
if (v_isSharedCheck_2233_ == 0)
{
v___x_2228_ = v___x_2225_;
v_isShared_2229_ = v_isSharedCheck_2233_;
goto v_resetjp_2227_;
}
else
{
lean_inc(v_a_2226_);
lean_dec(v___x_2225_);
v___x_2228_ = lean_box(0);
v_isShared_2229_ = v_isSharedCheck_2233_;
goto v_resetjp_2227_;
}
v_resetjp_2227_:
{
lean_object* v___x_2231_; 
if (v_isShared_2229_ == 0)
{
v___x_2231_ = v___x_2228_;
goto v_reusejp_2230_;
}
else
{
lean_object* v_reuseFailAlloc_2232_; 
v_reuseFailAlloc_2232_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2232_, 0, v_a_2226_);
v___x_2231_ = v_reuseFailAlloc_2232_;
goto v_reusejp_2230_;
}
v_reusejp_2230_:
{
return v___x_2231_;
}
}
}
else
{
lean_object* v_a_2234_; lean_object* v___x_2235_; uint8_t v___x_2236_; 
v_a_2234_ = lean_ctor_get(v___x_2225_, 0);
lean_inc(v_a_2234_);
v___x_2235_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__0));
v___x_2236_ = lean_string_dec_eq(v_fn_2223_, v___x_2235_);
if (v___x_2236_ == 0)
{
lean_object* v___x_2237_; uint8_t v___x_2238_; 
v___x_2237_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__1));
v___x_2238_ = lean_string_dec_eq(v_fn_2223_, v___x_2237_);
if (v___x_2238_ == 0)
{
lean_object* v___x_2239_; uint8_t v___x_2240_; 
v___x_2239_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__2));
v___x_2240_ = lean_string_dec_eq(v_fn_2223_, v___x_2239_);
if (v___x_2240_ == 0)
{
lean_object* v_assumptions_2241_; lean_object* v_factor_2242_; lean_object* v___x_2243_; uint8_t v___x_2244_; 
v_assumptions_2241_ = lean_ctor_get(v_a_2234_, 0);
lean_inc_ref(v_assumptions_2241_);
v_factor_2242_ = lean_ctor_get(v_a_2234_, 2);
lean_inc(v_factor_2242_);
lean_dec(v_a_2234_);
v___x_2243_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__3));
v___x_2244_ = lean_string_dec_eq(v_fn_2223_, v___x_2243_);
if (v___x_2244_ == 0)
{
lean_object* v___x_2245_; uint8_t v___x_2246_; 
v___x_2245_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__4));
v___x_2246_ = lean_string_dec_eq(v_fn_2223_, v___x_2245_);
if (v___x_2246_ == 0)
{
lean_object* v___x_2247_; uint8_t v___x_2248_; 
lean_dec(v_factor_2242_);
v___x_2247_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__5));
v___x_2248_ = lean_string_dec_eq(v_fn_2223_, v___x_2247_);
if (v___x_2248_ == 0)
{
lean_object* v___x_2249_; uint8_t v___x_2250_; 
v___x_2249_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__6));
v___x_2250_ = lean_string_dec_eq(v_fn_2223_, v___x_2249_);
if (v___x_2250_ == 0)
{
lean_object* v___x_2251_; uint8_t v___x_2252_; 
v___x_2251_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__7));
v___x_2252_ = lean_string_dec_eq(v_fn_2223_, v___x_2251_);
if (v___x_2252_ == 0)
{
lean_object* v___x_2253_; uint8_t v___x_2254_; 
v___x_2253_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__8));
v___x_2254_ = lean_string_dec_eq(v_fn_2223_, v___x_2253_);
if (v___x_2254_ == 0)
{
lean_object* v___x_2255_; uint8_t v___x_2256_; 
lean_dec_ref(v_assumptions_2241_);
v___x_2255_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__9));
v___x_2256_ = lean_string_dec_eq(v_fn_2223_, v___x_2255_);
if (v___x_2256_ == 0)
{
lean_object* v___x_2257_; uint8_t v___x_2258_; 
v___x_2257_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__10));
v___x_2258_ = lean_string_dec_eq(v_fn_2223_, v___x_2257_);
if (v___x_2258_ == 0)
{
lean_object* v___x_2259_; uint8_t v___x_2260_; 
v___x_2259_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__11));
v___x_2260_ = lean_string_dec_eq(v_fn_2223_, v___x_2259_);
if (v___x_2260_ == 0)
{
lean_object* v___x_2262_; uint8_t v_isShared_2263_; uint8_t v_isSharedCheck_2302_; 
v_isSharedCheck_2302_ = !lean_is_exclusive(v___x_2225_);
if (v_isSharedCheck_2302_ == 0)
{
lean_object* v_unused_2303_; 
v_unused_2303_ = lean_ctor_get(v___x_2225_, 0);
lean_dec(v_unused_2303_);
v___x_2262_ = v___x_2225_;
v_isShared_2263_ = v_isSharedCheck_2302_;
goto v_resetjp_2261_;
}
else
{
lean_dec(v___x_2225_);
v___x_2262_ = lean_box(0);
v_isShared_2263_ = v_isSharedCheck_2302_;
goto v_resetjp_2261_;
}
v_resetjp_2261_:
{
lean_object* v___x_2264_; uint8_t v___x_2265_; 
v___x_2264_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__12));
v___x_2265_ = lean_string_dec_eq(v_fn_2223_, v___x_2264_);
if (v___x_2265_ == 0)
{
lean_object* v___x_2266_; uint8_t v___x_2267_; 
v___x_2266_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__13));
v___x_2267_ = lean_string_dec_eq(v_fn_2223_, v___x_2266_);
if (v___x_2267_ == 0)
{
lean_object* v___x_2268_; uint8_t v___x_2269_; 
v___x_2268_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__14));
v___x_2269_ = lean_string_dec_eq(v_fn_2223_, v___x_2268_);
if (v___x_2269_ == 0)
{
lean_object* v___x_2270_; lean_object* v___x_2271_; lean_object* v___x_2272_; lean_object* v___x_2273_; lean_object* v___x_2275_; 
v___x_2270_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__15));
v___x_2271_ = lean_string_append(v___x_2270_, v_fn_2223_);
v___x_2272_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_parseRatTok___closed__1));
v___x_2273_ = lean_string_append(v___x_2271_, v___x_2272_);
if (v_isShared_2263_ == 0)
{
lean_ctor_set_tag(v___x_2262_, 0);
lean_ctor_set(v___x_2262_, 0, v___x_2273_);
v___x_2275_ = v___x_2262_;
goto v_reusejp_2274_;
}
else
{
lean_object* v_reuseFailAlloc_2276_; 
v_reuseFailAlloc_2276_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2276_, 0, v___x_2273_);
v___x_2275_ = v_reuseFailAlloc_2276_;
goto v_reusejp_2274_;
}
v_reusejp_2274_:
{
return v___x_2275_;
}
}
else
{
lean_object* v___x_2277_; lean_object* v___x_2278_; 
lean_del_object(v___x_2262_);
v___x_2277_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__16));
v___x_2278_ = lp_TensorEngine_TensorEngine_Rules_Protocol_list(v_f_2224_, v___x_2277_);
if (lean_obj_tag(v___x_2278_) == 0)
{
lean_object* v_a_2279_; lean_object* v___x_2281_; uint8_t v_isShared_2282_; uint8_t v_isSharedCheck_2286_; 
v_a_2279_ = lean_ctor_get(v___x_2278_, 0);
v_isSharedCheck_2286_ = !lean_is_exclusive(v___x_2278_);
if (v_isSharedCheck_2286_ == 0)
{
v___x_2281_ = v___x_2278_;
v_isShared_2282_ = v_isSharedCheck_2286_;
goto v_resetjp_2280_;
}
else
{
lean_inc(v_a_2279_);
lean_dec(v___x_2278_);
v___x_2281_ = lean_box(0);
v_isShared_2282_ = v_isSharedCheck_2286_;
goto v_resetjp_2280_;
}
v_resetjp_2280_:
{
lean_object* v___x_2284_; 
if (v_isShared_2282_ == 0)
{
v___x_2284_ = v___x_2281_;
goto v_reusejp_2283_;
}
else
{
lean_object* v_reuseFailAlloc_2285_; 
v_reuseFailAlloc_2285_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2285_, 0, v_a_2279_);
v___x_2284_ = v_reuseFailAlloc_2285_;
goto v_reusejp_2283_;
}
v_reusejp_2283_:
{
return v___x_2284_;
}
}
}
else
{
lean_object* v_a_2287_; lean_object* v___x_2289_; uint8_t v_isShared_2290_; uint8_t v_isSharedCheck_2299_; 
v_a_2287_ = lean_ctor_get(v___x_2278_, 0);
v_isSharedCheck_2299_ = !lean_is_exclusive(v___x_2278_);
if (v_isSharedCheck_2299_ == 0)
{
v___x_2289_ = v___x_2278_;
v_isShared_2290_ = v_isSharedCheck_2299_;
goto v_resetjp_2288_;
}
else
{
lean_inc(v_a_2287_);
lean_dec(v___x_2278_);
v___x_2289_ = lean_box(0);
v_isShared_2290_ = v_isSharedCheck_2299_;
goto v_resetjp_2288_;
}
v_resetjp_2288_:
{
lean_object* v___x_2291_; lean_object* v___x_2292_; lean_object* v___x_2293_; lean_object* v___f_2294_; lean_object* v___x_2295_; lean_object* v___x_2297_; 
v___x_2291_ = lp_TensorEngine_TensorEngine_Rules_prune(v_a_2287_);
v___x_2292_ = lean_box(0);
v___x_2293_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_forwardPrim_spec__1(v___x_2291_, v___x_2292_);
v___f_2294_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___lam__0), 2, 1);
lean_closure_set(v___f_2294_, 0, v___x_2293_);
v___x_2295_ = lp_TensorEngine_TensorEngine_Rules_Protocol_runRule(v___f_2294_);
if (v_isShared_2290_ == 0)
{
lean_ctor_set(v___x_2289_, 0, v___x_2295_);
v___x_2297_ = v___x_2289_;
goto v_reusejp_2296_;
}
else
{
lean_object* v_reuseFailAlloc_2298_; 
v_reuseFailAlloc_2298_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2298_, 0, v___x_2295_);
v___x_2297_ = v_reuseFailAlloc_2298_;
goto v_reusejp_2296_;
}
v_reusejp_2296_:
{
return v___x_2297_;
}
}
}
}
}
else
{
lean_object* v___x_2300_; 
lean_del_object(v___x_2262_);
v___x_2300_ = lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep(v_f_2224_);
return v___x_2300_;
}
}
else
{
lean_object* v___x_2301_; 
lean_del_object(v___x_2262_);
v___x_2301_ = lp_TensorEngine_TensorEngine_Rules_Protocol_answerSweep(v_f_2224_);
return v___x_2301_;
}
}
}
else
{
lean_object* v___x_2304_; 
v___x_2304_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo(v_f_2224_);
if (lean_obj_tag(v___x_2304_) == 0)
{
lean_object* v_a_2305_; lean_object* v___x_2307_; uint8_t v_isShared_2308_; uint8_t v_isSharedCheck_2312_; 
lean_dec_ref_known(v___x_2225_, 1);
v_a_2305_ = lean_ctor_get(v___x_2304_, 0);
v_isSharedCheck_2312_ = !lean_is_exclusive(v___x_2304_);
if (v_isSharedCheck_2312_ == 0)
{
v___x_2307_ = v___x_2304_;
v_isShared_2308_ = v_isSharedCheck_2312_;
goto v_resetjp_2306_;
}
else
{
lean_inc(v_a_2305_);
lean_dec(v___x_2304_);
v___x_2307_ = lean_box(0);
v_isShared_2308_ = v_isSharedCheck_2312_;
goto v_resetjp_2306_;
}
v_resetjp_2306_:
{
lean_object* v___x_2310_; 
if (v_isShared_2308_ == 0)
{
v___x_2310_ = v___x_2307_;
goto v_reusejp_2309_;
}
else
{
lean_object* v_reuseFailAlloc_2311_; 
v_reuseFailAlloc_2311_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2311_, 0, v_a_2305_);
v___x_2310_ = v_reuseFailAlloc_2311_;
goto v_reusejp_2309_;
}
v_reusejp_2309_:
{
return v___x_2310_;
}
}
}
else
{
lean_object* v_a_2313_; lean_object* v___x_2314_; lean_object* v___x_2315_; 
v_a_2313_ = lean_ctor_get(v___x_2304_, 0);
lean_inc(v_a_2313_);
lean_dec_ref_known(v___x_2304_, 1);
v___x_2314_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__17));
v___x_2315_ = lp_TensorEngine_TensorEngine_Rules_Protocol_list(v_f_2224_, v___x_2314_);
if (lean_obj_tag(v___x_2315_) == 0)
{
lean_object* v_a_2316_; lean_object* v___x_2318_; uint8_t v_isShared_2319_; uint8_t v_isSharedCheck_2323_; 
lean_dec(v_a_2313_);
lean_dec_ref_known(v___x_2225_, 1);
v_a_2316_ = lean_ctor_get(v___x_2315_, 0);
v_isSharedCheck_2323_ = !lean_is_exclusive(v___x_2315_);
if (v_isSharedCheck_2323_ == 0)
{
v___x_2318_ = v___x_2315_;
v_isShared_2319_ = v_isSharedCheck_2323_;
goto v_resetjp_2317_;
}
else
{
lean_inc(v_a_2316_);
lean_dec(v___x_2315_);
v___x_2318_ = lean_box(0);
v_isShared_2319_ = v_isSharedCheck_2323_;
goto v_resetjp_2317_;
}
v_resetjp_2317_:
{
lean_object* v___x_2321_; 
if (v_isShared_2319_ == 0)
{
v___x_2321_ = v___x_2318_;
goto v_reusejp_2320_;
}
else
{
lean_object* v_reuseFailAlloc_2322_; 
v_reuseFailAlloc_2322_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2322_, 0, v_a_2316_);
v___x_2321_ = v_reuseFailAlloc_2322_;
goto v_reusejp_2320_;
}
v_reusejp_2320_:
{
return v___x_2321_;
}
}
}
else
{
if (lean_obj_tag(v___x_2225_) == 0)
{
lean_object* v___x_2325_; uint8_t v_isShared_2326_; uint8_t v_isSharedCheck_2331_; 
lean_dec(v_a_2313_);
v_isSharedCheck_2331_ = !lean_is_exclusive(v___x_2315_);
if (v_isSharedCheck_2331_ == 0)
{
lean_object* v_unused_2332_; 
v_unused_2332_ = lean_ctor_get(v___x_2315_, 0);
lean_dec(v_unused_2332_);
v___x_2325_ = v___x_2315_;
v_isShared_2326_ = v_isSharedCheck_2331_;
goto v_resetjp_2324_;
}
else
{
lean_dec(v___x_2315_);
v___x_2325_ = lean_box(0);
v_isShared_2326_ = v_isSharedCheck_2331_;
goto v_resetjp_2324_;
}
v_resetjp_2324_:
{
lean_object* v_a_2327_; lean_object* v___x_2329_; 
v_a_2327_ = lean_ctor_get(v___x_2225_, 0);
lean_inc(v_a_2327_);
lean_dec_ref_known(v___x_2225_, 1);
if (v_isShared_2326_ == 0)
{
lean_ctor_set_tag(v___x_2325_, 0);
lean_ctor_set(v___x_2325_, 0, v_a_2327_);
v___x_2329_ = v___x_2325_;
goto v_reusejp_2328_;
}
else
{
lean_object* v_reuseFailAlloc_2330_; 
v_reuseFailAlloc_2330_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2330_, 0, v_a_2327_);
v___x_2329_ = v_reuseFailAlloc_2330_;
goto v_reusejp_2328_;
}
v_reusejp_2328_:
{
return v___x_2329_;
}
}
}
else
{
lean_object* v_a_2333_; lean_object* v___x_2335_; uint8_t v_isShared_2336_; uint8_t v_isSharedCheck_2352_; 
v_a_2333_ = lean_ctor_get(v___x_2315_, 0);
v_isSharedCheck_2352_ = !lean_is_exclusive(v___x_2315_);
if (v_isSharedCheck_2352_ == 0)
{
v___x_2335_ = v___x_2315_;
v_isShared_2336_ = v_isSharedCheck_2352_;
goto v_resetjp_2334_;
}
else
{
lean_inc(v_a_2333_);
lean_dec(v___x_2315_);
v___x_2335_ = lean_box(0);
v_isShared_2336_ = v_isSharedCheck_2352_;
goto v_resetjp_2334_;
}
v_resetjp_2334_:
{
lean_object* v_a_2337_; lean_object* v___x_2338_; lean_object* v___x_2339_; lean_object* v___x_2340_; lean_object* v___x_2341_; lean_object* v___x_2342_; lean_object* v___x_2343_; uint8_t v___x_2344_; lean_object* v___x_2345_; lean_object* v___x_2346_; lean_object* v___x_2347_; lean_object* v___x_2348_; lean_object* v___x_2350_; 
v_a_2337_ = lean_ctor_get(v___x_2225_, 0);
lean_inc(v_a_2337_);
lean_dec_ref_known(v___x_2225_, 1);
v___x_2338_ = lean_box(0);
v___x_2339_ = lean_box(0);
v___x_2340_ = lean_alloc_ctor(0, 7, 0);
lean_ctor_set(v___x_2340_, 0, v_a_2313_);
lean_ctor_set(v___x_2340_, 1, v_a_2333_);
lean_ctor_set(v___x_2340_, 2, v___x_2338_);
lean_ctor_set(v___x_2340_, 3, v___x_2339_);
lean_ctor_set(v___x_2340_, 4, v___x_2339_);
lean_ctor_set(v___x_2340_, 5, v_a_2337_);
lean_ctor_set(v___x_2340_, 6, v___x_2338_);
v___x_2341_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__18));
v___x_2342_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__19));
v___x_2343_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__20));
v___x_2344_ = lp_TensorEngine_TensorEngine_Rules_Protocol_bool(v_f_2224_, v___x_2343_);
v___x_2345_ = lean_alloc_ctor(22, 2, 1);
lean_ctor_set(v___x_2345_, 0, v___x_2341_);
lean_ctor_set(v___x_2345_, 1, v___x_2342_);
lean_ctor_set_uint8(v___x_2345_, sizeof(void*)*2, v___x_2344_);
v___x_2346_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_eval), 3, 2);
lean_closure_set(v___x_2346_, 0, v___x_2340_);
lean_closure_set(v___x_2346_, 1, v___x_2345_);
v___x_2347_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_Protocol_some_x27), 2, 1);
lean_closure_set(v___x_2347_, 0, v___x_2346_);
v___x_2348_ = lp_TensorEngine_TensorEngine_Rules_Protocol_runRule(v___x_2347_);
if (v_isShared_2336_ == 0)
{
lean_ctor_set(v___x_2335_, 0, v___x_2348_);
v___x_2350_ = v___x_2335_;
goto v_reusejp_2349_;
}
else
{
lean_object* v_reuseFailAlloc_2351_; 
v_reuseFailAlloc_2351_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2351_, 0, v___x_2348_);
v___x_2350_ = v_reuseFailAlloc_2351_;
goto v_reusejp_2349_;
}
v_reusejp_2349_:
{
return v___x_2350_;
}
}
}
}
}
}
}
else
{
lean_object* v___x_2353_; lean_object* v___x_2354_; 
lean_dec_ref_known(v___x_2225_, 1);
v___x_2353_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__9));
v___x_2354_ = lp_TensorEngine_TensorEngine_Rules_Protocol_mono(v_f_2224_, v___x_2353_);
if (lean_obj_tag(v___x_2354_) == 0)
{
lean_object* v_a_2355_; lean_object* v___x_2357_; uint8_t v_isShared_2358_; uint8_t v_isSharedCheck_2362_; 
v_a_2355_ = lean_ctor_get(v___x_2354_, 0);
v_isSharedCheck_2362_ = !lean_is_exclusive(v___x_2354_);
if (v_isSharedCheck_2362_ == 0)
{
v___x_2357_ = v___x_2354_;
v_isShared_2358_ = v_isSharedCheck_2362_;
goto v_resetjp_2356_;
}
else
{
lean_inc(v_a_2355_);
lean_dec(v___x_2354_);
v___x_2357_ = lean_box(0);
v_isShared_2358_ = v_isSharedCheck_2362_;
goto v_resetjp_2356_;
}
v_resetjp_2356_:
{
lean_object* v___x_2360_; 
if (v_isShared_2358_ == 0)
{
v___x_2360_ = v___x_2357_;
goto v_reusejp_2359_;
}
else
{
lean_object* v_reuseFailAlloc_2361_; 
v_reuseFailAlloc_2361_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2361_, 0, v_a_2355_);
v___x_2360_ = v_reuseFailAlloc_2361_;
goto v_reusejp_2359_;
}
v_reusejp_2359_:
{
return v___x_2360_;
}
}
}
else
{
lean_object* v_a_2363_; lean_object* v___x_2365_; uint8_t v_isShared_2366_; uint8_t v_isSharedCheck_2376_; 
v_a_2363_ = lean_ctor_get(v___x_2354_, 0);
v_isSharedCheck_2376_ = !lean_is_exclusive(v___x_2354_);
if (v_isSharedCheck_2376_ == 0)
{
v___x_2365_ = v___x_2354_;
v_isShared_2366_ = v_isSharedCheck_2376_;
goto v_resetjp_2364_;
}
else
{
lean_inc(v_a_2363_);
lean_dec(v___x_2354_);
v___x_2365_ = lean_box(0);
v_isShared_2366_ = v_isSharedCheck_2376_;
goto v_resetjp_2364_;
}
v_resetjp_2364_:
{
lean_object* v___x_2367_; lean_object* v___x_2368_; lean_object* v___x_2369_; lean_object* v___x_2370_; lean_object* v___f_2371_; lean_object* v___x_2372_; lean_object* v___x_2374_; 
v___x_2367_ = lp_TensorEngine_TensorEngine_Rules_initGain(v_a_2363_);
v___x_2368_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_2368_, 0, v___x_2367_);
v___x_2369_ = lean_box(0);
v___x_2370_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2370_, 0, v___x_2368_);
lean_ctor_set(v___x_2370_, 1, v___x_2369_);
v___f_2371_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___lam__0), 2, 1);
lean_closure_set(v___f_2371_, 0, v___x_2370_);
v___x_2372_ = lp_TensorEngine_TensorEngine_Rules_Protocol_runRule(v___f_2371_);
if (v_isShared_2366_ == 0)
{
lean_ctor_set(v___x_2365_, 0, v___x_2372_);
v___x_2374_ = v___x_2365_;
goto v_reusejp_2373_;
}
else
{
lean_object* v_reuseFailAlloc_2375_; 
v_reuseFailAlloc_2375_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2375_, 0, v___x_2372_);
v___x_2374_ = v_reuseFailAlloc_2375_;
goto v_reusejp_2373_;
}
v_reusejp_2373_:
{
return v___x_2374_;
}
}
}
}
}
else
{
lean_object* v___x_2377_; lean_object* v___x_2378_; 
lean_dec_ref_known(v___x_2225_, 1);
v___x_2377_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__9));
v___x_2378_ = lp_TensorEngine_TensorEngine_Rules_Protocol_mono(v_f_2224_, v___x_2377_);
if (lean_obj_tag(v___x_2378_) == 0)
{
lean_object* v_a_2379_; lean_object* v___x_2381_; uint8_t v_isShared_2382_; uint8_t v_isSharedCheck_2386_; 
v_a_2379_ = lean_ctor_get(v___x_2378_, 0);
v_isSharedCheck_2386_ = !lean_is_exclusive(v___x_2378_);
if (v_isSharedCheck_2386_ == 0)
{
v___x_2381_ = v___x_2378_;
v_isShared_2382_ = v_isSharedCheck_2386_;
goto v_resetjp_2380_;
}
else
{
lean_inc(v_a_2379_);
lean_dec(v___x_2378_);
v___x_2381_ = lean_box(0);
v_isShared_2382_ = v_isSharedCheck_2386_;
goto v_resetjp_2380_;
}
v_resetjp_2380_:
{
lean_object* v___x_2384_; 
if (v_isShared_2382_ == 0)
{
v___x_2384_ = v___x_2381_;
goto v_reusejp_2383_;
}
else
{
lean_object* v_reuseFailAlloc_2385_; 
v_reuseFailAlloc_2385_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2385_, 0, v_a_2379_);
v___x_2384_ = v_reuseFailAlloc_2385_;
goto v_reusejp_2383_;
}
v_reusejp_2383_:
{
return v___x_2384_;
}
}
}
else
{
lean_object* v_a_2387_; lean_object* v___x_2388_; lean_object* v___x_2389_; 
v_a_2387_ = lean_ctor_get(v___x_2378_, 0);
lean_inc(v_a_2387_);
lean_dec_ref_known(v___x_2378_, 1);
v___x_2388_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__21));
v___x_2389_ = lp_TensorEngine_TensorEngine_Rules_Protocol_mono(v_f_2224_, v___x_2388_);
if (lean_obj_tag(v___x_2389_) == 0)
{
lean_object* v_a_2390_; lean_object* v___x_2392_; uint8_t v_isShared_2393_; uint8_t v_isSharedCheck_2397_; 
lean_dec(v_a_2387_);
v_a_2390_ = lean_ctor_get(v___x_2389_, 0);
v_isSharedCheck_2397_ = !lean_is_exclusive(v___x_2389_);
if (v_isSharedCheck_2397_ == 0)
{
v___x_2392_ = v___x_2389_;
v_isShared_2393_ = v_isSharedCheck_2397_;
goto v_resetjp_2391_;
}
else
{
lean_inc(v_a_2390_);
lean_dec(v___x_2389_);
v___x_2392_ = lean_box(0);
v_isShared_2393_ = v_isSharedCheck_2397_;
goto v_resetjp_2391_;
}
v_resetjp_2391_:
{
lean_object* v___x_2395_; 
if (v_isShared_2393_ == 0)
{
v___x_2395_ = v___x_2392_;
goto v_reusejp_2394_;
}
else
{
lean_object* v_reuseFailAlloc_2396_; 
v_reuseFailAlloc_2396_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2396_, 0, v_a_2390_);
v___x_2395_ = v_reuseFailAlloc_2396_;
goto v_reusejp_2394_;
}
v_reusejp_2394_:
{
return v___x_2395_;
}
}
}
else
{
lean_object* v_a_2398_; lean_object* v___x_2400_; uint8_t v_isShared_2401_; uint8_t v_isSharedCheck_2410_; 
v_a_2398_ = lean_ctor_get(v___x_2389_, 0);
v_isSharedCheck_2410_ = !lean_is_exclusive(v___x_2389_);
if (v_isSharedCheck_2410_ == 0)
{
v___x_2400_ = v___x_2389_;
v_isShared_2401_ = v_isSharedCheck_2410_;
goto v_resetjp_2399_;
}
else
{
lean_inc(v_a_2398_);
lean_dec(v___x_2389_);
v___x_2400_ = lean_box(0);
v_isShared_2401_ = v_isSharedCheck_2410_;
goto v_resetjp_2399_;
}
v_resetjp_2399_:
{
lean_object* v___x_2402_; lean_object* v___x_2403_; lean_object* v___x_2404_; lean_object* v___f_2405_; lean_object* v___x_2406_; lean_object* v___x_2408_; 
v___x_2402_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__22));
v___x_2403_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_nat___closed__1));
v___x_2404_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_2224_, v___x_2402_, v___x_2403_);
v___f_2405_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___lam__2), 4, 3);
lean_closure_set(v___f_2405_, 0, v_a_2387_);
lean_closure_set(v___f_2405_, 1, v___x_2404_);
lean_closure_set(v___f_2405_, 2, v_a_2398_);
v___x_2406_ = lp_TensorEngine_TensorEngine_Rules_Protocol_runRule(v___f_2405_);
if (v_isShared_2401_ == 0)
{
lean_ctor_set(v___x_2400_, 0, v___x_2406_);
v___x_2408_ = v___x_2400_;
goto v_reusejp_2407_;
}
else
{
lean_object* v_reuseFailAlloc_2409_; 
v_reuseFailAlloc_2409_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2409_, 0, v___x_2406_);
v___x_2408_ = v_reuseFailAlloc_2409_;
goto v_reusejp_2407_;
}
v_reusejp_2407_:
{
return v___x_2408_;
}
}
}
}
}
}
else
{
lean_object* v___x_2411_; lean_object* v___x_2412_; 
lean_dec_ref_known(v___x_2225_, 1);
v___x_2411_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__9));
v___x_2412_ = lp_TensorEngine_TensorEngine_Rules_Protocol_mono(v_f_2224_, v___x_2411_);
if (lean_obj_tag(v___x_2412_) == 0)
{
lean_object* v_a_2413_; lean_object* v___x_2415_; uint8_t v_isShared_2416_; uint8_t v_isSharedCheck_2420_; 
lean_dec_ref(v_assumptions_2241_);
v_a_2413_ = lean_ctor_get(v___x_2412_, 0);
v_isSharedCheck_2420_ = !lean_is_exclusive(v___x_2412_);
if (v_isSharedCheck_2420_ == 0)
{
v___x_2415_ = v___x_2412_;
v_isShared_2416_ = v_isSharedCheck_2420_;
goto v_resetjp_2414_;
}
else
{
lean_inc(v_a_2413_);
lean_dec(v___x_2412_);
v___x_2415_ = lean_box(0);
v_isShared_2416_ = v_isSharedCheck_2420_;
goto v_resetjp_2414_;
}
v_resetjp_2414_:
{
lean_object* v___x_2418_; 
if (v_isShared_2416_ == 0)
{
v___x_2418_ = v___x_2415_;
goto v_reusejp_2417_;
}
else
{
lean_object* v_reuseFailAlloc_2419_; 
v_reuseFailAlloc_2419_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2419_, 0, v_a_2413_);
v___x_2418_ = v_reuseFailAlloc_2419_;
goto v_reusejp_2417_;
}
v_reusejp_2417_:
{
return v___x_2418_;
}
}
}
else
{
lean_object* v_a_2421_; lean_object* v___x_2423_; uint8_t v_isShared_2424_; uint8_t v_isSharedCheck_2431_; 
v_a_2421_ = lean_ctor_get(v___x_2412_, 0);
v_isSharedCheck_2431_ = !lean_is_exclusive(v___x_2412_);
if (v_isSharedCheck_2431_ == 0)
{
v___x_2423_ = v___x_2412_;
v_isShared_2424_ = v_isSharedCheck_2431_;
goto v_resetjp_2422_;
}
else
{
lean_inc(v_a_2421_);
lean_dec(v___x_2412_);
v___x_2423_ = lean_box(0);
v_isShared_2424_ = v_isSharedCheck_2431_;
goto v_resetjp_2422_;
}
v_resetjp_2422_:
{
lean_object* v___x_2425_; lean_object* v___x_2426_; lean_object* v___x_2427_; lean_object* v___x_2429_; 
v___x_2425_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_valueChangeGains), 3, 2);
lean_closure_set(v___x_2425_, 0, v_a_2421_);
lean_closure_set(v___x_2425_, 1, v_assumptions_2241_);
v___x_2426_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_Protocol_some_x27), 2, 1);
lean_closure_set(v___x_2426_, 0, v___x_2425_);
v___x_2427_ = lp_TensorEngine_TensorEngine_Rules_Protocol_runRule(v___x_2426_);
if (v_isShared_2424_ == 0)
{
lean_ctor_set(v___x_2423_, 0, v___x_2427_);
v___x_2429_ = v___x_2423_;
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
else
{
lean_object* v___x_2432_; lean_object* v___x_2433_; 
lean_dec_ref(v_assumptions_2241_);
lean_dec_ref_known(v___x_2225_, 1);
v___x_2432_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__23));
v___x_2433_ = lp_TensorEngine_TensorEngine_Rules_Protocol_mono(v_f_2224_, v___x_2432_);
if (lean_obj_tag(v___x_2433_) == 0)
{
lean_object* v_a_2434_; lean_object* v___x_2436_; uint8_t v_isShared_2437_; uint8_t v_isSharedCheck_2441_; 
v_a_2434_ = lean_ctor_get(v___x_2433_, 0);
v_isSharedCheck_2441_ = !lean_is_exclusive(v___x_2433_);
if (v_isSharedCheck_2441_ == 0)
{
v___x_2436_ = v___x_2433_;
v_isShared_2437_ = v_isSharedCheck_2441_;
goto v_resetjp_2435_;
}
else
{
lean_inc(v_a_2434_);
lean_dec(v___x_2433_);
v___x_2436_ = lean_box(0);
v_isShared_2437_ = v_isSharedCheck_2441_;
goto v_resetjp_2435_;
}
v_resetjp_2435_:
{
lean_object* v___x_2439_; 
if (v_isShared_2437_ == 0)
{
v___x_2439_ = v___x_2436_;
goto v_reusejp_2438_;
}
else
{
lean_object* v_reuseFailAlloc_2440_; 
v_reuseFailAlloc_2440_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2440_, 0, v_a_2434_);
v___x_2439_ = v_reuseFailAlloc_2440_;
goto v_reusejp_2438_;
}
v_reusejp_2438_:
{
return v___x_2439_;
}
}
}
else
{
lean_object* v_a_2442_; lean_object* v___x_2443_; lean_object* v___x_2444_; 
v_a_2442_ = lean_ctor_get(v___x_2433_, 0);
lean_inc(v_a_2442_);
lean_dec_ref_known(v___x_2433_, 1);
v___x_2443_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__24));
v___x_2444_ = lp_TensorEngine_TensorEngine_Rules_Protocol_mono(v_f_2224_, v___x_2443_);
if (lean_obj_tag(v___x_2444_) == 0)
{
lean_object* v_a_2445_; lean_object* v___x_2447_; uint8_t v_isShared_2448_; uint8_t v_isSharedCheck_2452_; 
lean_dec(v_a_2442_);
v_a_2445_ = lean_ctor_get(v___x_2444_, 0);
v_isSharedCheck_2452_ = !lean_is_exclusive(v___x_2444_);
if (v_isSharedCheck_2452_ == 0)
{
v___x_2447_ = v___x_2444_;
v_isShared_2448_ = v_isSharedCheck_2452_;
goto v_resetjp_2446_;
}
else
{
lean_inc(v_a_2445_);
lean_dec(v___x_2444_);
v___x_2447_ = lean_box(0);
v_isShared_2448_ = v_isSharedCheck_2452_;
goto v_resetjp_2446_;
}
v_resetjp_2446_:
{
lean_object* v___x_2450_; 
if (v_isShared_2448_ == 0)
{
v___x_2450_ = v___x_2447_;
goto v_reusejp_2449_;
}
else
{
lean_object* v_reuseFailAlloc_2451_; 
v_reuseFailAlloc_2451_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2451_, 0, v_a_2445_);
v___x_2450_ = v_reuseFailAlloc_2451_;
goto v_reusejp_2449_;
}
v_reusejp_2449_:
{
return v___x_2450_;
}
}
}
else
{
lean_object* v_a_2453_; lean_object* v___x_2454_; lean_object* v___x_2455_; 
v_a_2453_ = lean_ctor_get(v___x_2444_, 0);
lean_inc(v_a_2453_);
lean_dec_ref_known(v___x_2444_, 1);
v___x_2454_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__25));
v___x_2455_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_2224_, v___x_2454_);
if (lean_obj_tag(v___x_2455_) == 0)
{
lean_object* v_a_2456_; lean_object* v___x_2458_; uint8_t v_isShared_2459_; uint8_t v_isSharedCheck_2463_; 
lean_dec(v_a_2453_);
lean_dec(v_a_2442_);
v_a_2456_ = lean_ctor_get(v___x_2455_, 0);
v_isSharedCheck_2463_ = !lean_is_exclusive(v___x_2455_);
if (v_isSharedCheck_2463_ == 0)
{
v___x_2458_ = v___x_2455_;
v_isShared_2459_ = v_isSharedCheck_2463_;
goto v_resetjp_2457_;
}
else
{
lean_inc(v_a_2456_);
lean_dec(v___x_2455_);
v___x_2458_ = lean_box(0);
v_isShared_2459_ = v_isSharedCheck_2463_;
goto v_resetjp_2457_;
}
v_resetjp_2457_:
{
lean_object* v___x_2461_; 
if (v_isShared_2459_ == 0)
{
v___x_2461_ = v___x_2458_;
goto v_reusejp_2460_;
}
else
{
lean_object* v_reuseFailAlloc_2462_; 
v_reuseFailAlloc_2462_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2462_, 0, v_a_2456_);
v___x_2461_ = v_reuseFailAlloc_2462_;
goto v_reusejp_2460_;
}
v_reusejp_2460_:
{
return v___x_2461_;
}
}
}
else
{
lean_object* v_a_2464_; lean_object* v___x_2466_; uint8_t v_isShared_2467_; uint8_t v_isSharedCheck_2473_; 
v_a_2464_ = lean_ctor_get(v___x_2455_, 0);
v_isSharedCheck_2473_ = !lean_is_exclusive(v___x_2455_);
if (v_isSharedCheck_2473_ == 0)
{
v___x_2466_ = v___x_2455_;
v_isShared_2467_ = v_isSharedCheck_2473_;
goto v_resetjp_2465_;
}
else
{
lean_inc(v_a_2464_);
lean_dec(v___x_2455_);
v___x_2466_ = lean_box(0);
v_isShared_2467_ = v_isSharedCheck_2473_;
goto v_resetjp_2465_;
}
v_resetjp_2465_:
{
lean_object* v___f_2468_; lean_object* v___x_2469_; lean_object* v___x_2471_; 
v___f_2468_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___lam__1___boxed), 4, 3);
lean_closure_set(v___f_2468_, 0, v_a_2442_);
lean_closure_set(v___f_2468_, 1, v_a_2453_);
lean_closure_set(v___f_2468_, 2, v_a_2464_);
v___x_2469_ = lp_TensorEngine_TensorEngine_Rules_Protocol_runRule(v___f_2468_);
if (v_isShared_2467_ == 0)
{
lean_ctor_set(v___x_2466_, 0, v___x_2469_);
v___x_2471_ = v___x_2466_;
goto v_reusejp_2470_;
}
else
{
lean_object* v_reuseFailAlloc_2472_; 
v_reuseFailAlloc_2472_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2472_, 0, v___x_2469_);
v___x_2471_ = v_reuseFailAlloc_2472_;
goto v_reusejp_2470_;
}
v_reusejp_2470_:
{
return v___x_2471_;
}
}
}
}
}
}
}
else
{
lean_object* v___x_2474_; lean_object* v___x_2475_; 
lean_dec_ref(v_assumptions_2241_);
lean_dec_ref_known(v___x_2225_, 1);
v___x_2474_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__23));
v___x_2475_ = lp_TensorEngine_TensorEngine_Rules_Protocol_mono(v_f_2224_, v___x_2474_);
if (lean_obj_tag(v___x_2475_) == 0)
{
lean_object* v_a_2476_; lean_object* v___x_2478_; uint8_t v_isShared_2479_; uint8_t v_isSharedCheck_2483_; 
v_a_2476_ = lean_ctor_get(v___x_2475_, 0);
v_isSharedCheck_2483_ = !lean_is_exclusive(v___x_2475_);
if (v_isSharedCheck_2483_ == 0)
{
v___x_2478_ = v___x_2475_;
v_isShared_2479_ = v_isSharedCheck_2483_;
goto v_resetjp_2477_;
}
else
{
lean_inc(v_a_2476_);
lean_dec(v___x_2475_);
v___x_2478_ = lean_box(0);
v_isShared_2479_ = v_isSharedCheck_2483_;
goto v_resetjp_2477_;
}
v_resetjp_2477_:
{
lean_object* v___x_2481_; 
if (v_isShared_2479_ == 0)
{
v___x_2481_ = v___x_2478_;
goto v_reusejp_2480_;
}
else
{
lean_object* v_reuseFailAlloc_2482_; 
v_reuseFailAlloc_2482_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2482_, 0, v_a_2476_);
v___x_2481_ = v_reuseFailAlloc_2482_;
goto v_reusejp_2480_;
}
v_reusejp_2480_:
{
return v___x_2481_;
}
}
}
else
{
lean_object* v_a_2484_; lean_object* v___x_2485_; lean_object* v___x_2486_; 
v_a_2484_ = lean_ctor_get(v___x_2475_, 0);
lean_inc(v_a_2484_);
lean_dec_ref_known(v___x_2475_, 1);
v___x_2485_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__24));
v___x_2486_ = lp_TensorEngine_TensorEngine_Rules_Protocol_mono(v_f_2224_, v___x_2485_);
if (lean_obj_tag(v___x_2486_) == 0)
{
lean_object* v_a_2487_; lean_object* v___x_2489_; uint8_t v_isShared_2490_; uint8_t v_isSharedCheck_2494_; 
lean_dec(v_a_2484_);
v_a_2487_ = lean_ctor_get(v___x_2486_, 0);
v_isSharedCheck_2494_ = !lean_is_exclusive(v___x_2486_);
if (v_isSharedCheck_2494_ == 0)
{
v___x_2489_ = v___x_2486_;
v_isShared_2490_ = v_isSharedCheck_2494_;
goto v_resetjp_2488_;
}
else
{
lean_inc(v_a_2487_);
lean_dec(v___x_2486_);
v___x_2489_ = lean_box(0);
v_isShared_2490_ = v_isSharedCheck_2494_;
goto v_resetjp_2488_;
}
v_resetjp_2488_:
{
lean_object* v___x_2492_; 
if (v_isShared_2490_ == 0)
{
v___x_2492_ = v___x_2489_;
goto v_reusejp_2491_;
}
else
{
lean_object* v_reuseFailAlloc_2493_; 
v_reuseFailAlloc_2493_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2493_, 0, v_a_2487_);
v___x_2492_ = v_reuseFailAlloc_2493_;
goto v_reusejp_2491_;
}
v_reusejp_2491_:
{
return v___x_2492_;
}
}
}
else
{
lean_object* v_a_2495_; lean_object* v___x_2496_; lean_object* v___x_2497_; 
v_a_2495_ = lean_ctor_get(v___x_2486_, 0);
lean_inc(v_a_2495_);
lean_dec_ref_known(v___x_2486_, 1);
v___x_2496_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__3));
v___x_2497_ = lp_TensorEngine_TensorEngine_Rules_Protocol_mono(v_f_2224_, v___x_2496_);
if (lean_obj_tag(v___x_2497_) == 0)
{
lean_object* v_a_2498_; lean_object* v___x_2500_; uint8_t v_isShared_2501_; uint8_t v_isSharedCheck_2505_; 
lean_dec(v_a_2495_);
lean_dec(v_a_2484_);
v_a_2498_ = lean_ctor_get(v___x_2497_, 0);
v_isSharedCheck_2505_ = !lean_is_exclusive(v___x_2497_);
if (v_isSharedCheck_2505_ == 0)
{
v___x_2500_ = v___x_2497_;
v_isShared_2501_ = v_isSharedCheck_2505_;
goto v_resetjp_2499_;
}
else
{
lean_inc(v_a_2498_);
lean_dec(v___x_2497_);
v___x_2500_ = lean_box(0);
v_isShared_2501_ = v_isSharedCheck_2505_;
goto v_resetjp_2499_;
}
v_resetjp_2499_:
{
lean_object* v___x_2503_; 
if (v_isShared_2501_ == 0)
{
v___x_2503_ = v___x_2500_;
goto v_reusejp_2502_;
}
else
{
lean_object* v_reuseFailAlloc_2504_; 
v_reuseFailAlloc_2504_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2504_, 0, v_a_2498_);
v___x_2503_ = v_reuseFailAlloc_2504_;
goto v_reusejp_2502_;
}
v_reusejp_2502_:
{
return v___x_2503_;
}
}
}
else
{
lean_object* v_a_2506_; lean_object* v___x_2507_; lean_object* v___x_2508_; 
v_a_2506_ = lean_ctor_get(v___x_2497_, 0);
lean_inc(v_a_2506_);
lean_dec_ref_known(v___x_2497_, 1);
v___x_2507_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__26));
v___x_2508_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opt(v_f_2224_, v___x_2507_);
if (lean_obj_tag(v___x_2508_) == 0)
{
lean_object* v_a_2509_; lean_object* v___x_2511_; uint8_t v_isShared_2512_; uint8_t v_isSharedCheck_2516_; 
lean_dec(v_a_2506_);
lean_dec(v_a_2495_);
lean_dec(v_a_2484_);
v_a_2509_ = lean_ctor_get(v___x_2508_, 0);
v_isSharedCheck_2516_ = !lean_is_exclusive(v___x_2508_);
if (v_isSharedCheck_2516_ == 0)
{
v___x_2511_ = v___x_2508_;
v_isShared_2512_ = v_isSharedCheck_2516_;
goto v_resetjp_2510_;
}
else
{
lean_inc(v_a_2509_);
lean_dec(v___x_2508_);
v___x_2511_ = lean_box(0);
v_isShared_2512_ = v_isSharedCheck_2516_;
goto v_resetjp_2510_;
}
v_resetjp_2510_:
{
lean_object* v___x_2514_; 
if (v_isShared_2512_ == 0)
{
v___x_2514_ = v___x_2511_;
goto v_reusejp_2513_;
}
else
{
lean_object* v_reuseFailAlloc_2515_; 
v_reuseFailAlloc_2515_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2515_, 0, v_a_2509_);
v___x_2514_ = v_reuseFailAlloc_2515_;
goto v_reusejp_2513_;
}
v_reusejp_2513_:
{
return v___x_2514_;
}
}
}
else
{
lean_object* v_a_2517_; lean_object* v___x_2519_; uint8_t v_isShared_2520_; uint8_t v_isSharedCheck_2530_; 
v_a_2517_ = lean_ctor_get(v___x_2508_, 0);
v_isSharedCheck_2530_ = !lean_is_exclusive(v___x_2508_);
if (v_isSharedCheck_2530_ == 0)
{
v___x_2519_ = v___x_2508_;
v_isShared_2520_ = v_isSharedCheck_2530_;
goto v_resetjp_2518_;
}
else
{
lean_inc(v_a_2517_);
lean_dec(v___x_2508_);
v___x_2519_ = lean_box(0);
v_isShared_2520_ = v_isSharedCheck_2530_;
goto v_resetjp_2518_;
}
v_resetjp_2518_:
{
lean_object* v___x_2521_; lean_object* v___x_2522_; lean_object* v___x_2523_; lean_object* v___x_2524_; lean_object* v___x_2525_; lean_object* v___x_2526_; lean_object* v___x_2528_; 
v___x_2521_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__22));
v___x_2522_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_nat___closed__1));
v___x_2523_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_2224_, v___x_2521_, v___x_2522_);
v___x_2524_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_updateGains), 6, 5);
lean_closure_set(v___x_2524_, 0, v_a_2484_);
lean_closure_set(v___x_2524_, 1, v_a_2495_);
lean_closure_set(v___x_2524_, 2, v___x_2523_);
lean_closure_set(v___x_2524_, 3, v_a_2506_);
lean_closure_set(v___x_2524_, 4, v_a_2517_);
v___x_2525_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_Protocol_some_x27), 2, 1);
lean_closure_set(v___x_2525_, 0, v___x_2524_);
v___x_2526_ = lp_TensorEngine_TensorEngine_Rules_Protocol_runRule(v___x_2525_);
if (v_isShared_2520_ == 0)
{
lean_ctor_set(v___x_2519_, 0, v___x_2526_);
v___x_2528_ = v___x_2519_;
goto v_reusejp_2527_;
}
else
{
lean_object* v_reuseFailAlloc_2529_; 
v_reuseFailAlloc_2529_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2529_, 0, v___x_2526_);
v___x_2528_ = v_reuseFailAlloc_2529_;
goto v_reusejp_2527_;
}
v_reusejp_2527_:
{
return v___x_2528_;
}
}
}
}
}
}
}
}
else
{
lean_object* v___x_2531_; lean_object* v___x_2532_; 
lean_dec_ref(v_assumptions_2241_);
lean_dec_ref_known(v___x_2225_, 1);
v___x_2531_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo___closed__9));
v___x_2532_ = lp_TensorEngine_TensorEngine_Rules_Protocol_mono(v_f_2224_, v___x_2531_);
if (lean_obj_tag(v___x_2532_) == 0)
{
lean_object* v_a_2533_; lean_object* v___x_2535_; uint8_t v_isShared_2536_; uint8_t v_isSharedCheck_2540_; 
v_a_2533_ = lean_ctor_get(v___x_2532_, 0);
v_isSharedCheck_2540_ = !lean_is_exclusive(v___x_2532_);
if (v_isSharedCheck_2540_ == 0)
{
v___x_2535_ = v___x_2532_;
v_isShared_2536_ = v_isSharedCheck_2540_;
goto v_resetjp_2534_;
}
else
{
lean_inc(v_a_2533_);
lean_dec(v___x_2532_);
v___x_2535_ = lean_box(0);
v_isShared_2536_ = v_isSharedCheck_2540_;
goto v_resetjp_2534_;
}
v_resetjp_2534_:
{
lean_object* v___x_2538_; 
if (v_isShared_2536_ == 0)
{
v___x_2538_ = v___x_2535_;
goto v_reusejp_2537_;
}
else
{
lean_object* v_reuseFailAlloc_2539_; 
v_reuseFailAlloc_2539_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2539_, 0, v_a_2533_);
v___x_2538_ = v_reuseFailAlloc_2539_;
goto v_reusejp_2537_;
}
v_reusejp_2537_:
{
return v___x_2538_;
}
}
}
else
{
lean_object* v_a_2541_; lean_object* v___x_2542_; lean_object* v___x_2543_; 
v_a_2541_ = lean_ctor_get(v___x_2532_, 0);
lean_inc(v_a_2541_);
lean_dec_ref_known(v___x_2532_, 1);
v___x_2542_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__21));
v___x_2543_ = lp_TensorEngine_TensorEngine_Rules_Protocol_mono(v_f_2224_, v___x_2542_);
if (lean_obj_tag(v___x_2543_) == 0)
{
lean_object* v_a_2544_; lean_object* v___x_2546_; uint8_t v_isShared_2547_; uint8_t v_isSharedCheck_2551_; 
lean_dec(v_a_2541_);
v_a_2544_ = lean_ctor_get(v___x_2543_, 0);
v_isSharedCheck_2551_ = !lean_is_exclusive(v___x_2543_);
if (v_isSharedCheck_2551_ == 0)
{
v___x_2546_ = v___x_2543_;
v_isShared_2547_ = v_isSharedCheck_2551_;
goto v_resetjp_2545_;
}
else
{
lean_inc(v_a_2544_);
lean_dec(v___x_2543_);
v___x_2546_ = lean_box(0);
v_isShared_2547_ = v_isSharedCheck_2551_;
goto v_resetjp_2545_;
}
v_resetjp_2545_:
{
lean_object* v___x_2549_; 
if (v_isShared_2547_ == 0)
{
v___x_2549_ = v___x_2546_;
goto v_reusejp_2548_;
}
else
{
lean_object* v_reuseFailAlloc_2550_; 
v_reuseFailAlloc_2550_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2550_, 0, v_a_2544_);
v___x_2549_ = v_reuseFailAlloc_2550_;
goto v_reusejp_2548_;
}
v_reusejp_2548_:
{
return v___x_2549_;
}
}
}
else
{
lean_object* v_a_2552_; lean_object* v___x_2554_; uint8_t v_isShared_2555_; uint8_t v_isSharedCheck_2565_; 
v_a_2552_ = lean_ctor_get(v___x_2543_, 0);
v_isSharedCheck_2565_ = !lean_is_exclusive(v___x_2543_);
if (v_isSharedCheck_2565_ == 0)
{
v___x_2554_ = v___x_2543_;
v_isShared_2555_ = v_isSharedCheck_2565_;
goto v_resetjp_2553_;
}
else
{
lean_inc(v_a_2552_);
lean_dec(v___x_2543_);
v___x_2554_ = lean_box(0);
v_isShared_2555_ = v_isSharedCheck_2565_;
goto v_resetjp_2553_;
}
v_resetjp_2553_:
{
lean_object* v___x_2556_; lean_object* v___x_2557_; lean_object* v___x_2558_; lean_object* v___x_2559_; lean_object* v___x_2560_; lean_object* v___x_2561_; lean_object* v___x_2563_; 
v___x_2556_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__22));
v___x_2557_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_nat___closed__1));
v___x_2558_ = lp_TensorEngine_TensorEngine_Rules_Protocol_str(v_f_2224_, v___x_2556_, v___x_2557_);
v___x_2559_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_sumGains), 4, 3);
lean_closure_set(v___x_2559_, 0, v_a_2541_);
lean_closure_set(v___x_2559_, 1, v___x_2558_);
lean_closure_set(v___x_2559_, 2, v_a_2552_);
v___x_2560_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_Protocol_some_x27), 2, 1);
lean_closure_set(v___x_2560_, 0, v___x_2559_);
v___x_2561_ = lp_TensorEngine_TensorEngine_Rules_Protocol_runRule(v___x_2560_);
if (v_isShared_2555_ == 0)
{
lean_ctor_set(v___x_2554_, 0, v___x_2561_);
v___x_2563_ = v___x_2554_;
goto v_reusejp_2562_;
}
else
{
lean_object* v_reuseFailAlloc_2564_; 
v_reuseFailAlloc_2564_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2564_, 0, v___x_2561_);
v___x_2563_ = v_reuseFailAlloc_2564_;
goto v_reusejp_2562_;
}
v_reusejp_2562_:
{
return v___x_2563_;
}
}
}
}
}
}
else
{
lean_object* v___x_2566_; 
lean_dec_ref_known(v___x_2225_, 1);
v___x_2566_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo(v_f_2224_);
if (lean_obj_tag(v___x_2566_) == 0)
{
lean_object* v_a_2567_; lean_object* v___x_2569_; uint8_t v_isShared_2570_; uint8_t v_isSharedCheck_2574_; 
lean_dec(v_factor_2242_);
lean_dec_ref(v_assumptions_2241_);
v_a_2567_ = lean_ctor_get(v___x_2566_, 0);
v_isSharedCheck_2574_ = !lean_is_exclusive(v___x_2566_);
if (v_isSharedCheck_2574_ == 0)
{
v___x_2569_ = v___x_2566_;
v_isShared_2570_ = v_isSharedCheck_2574_;
goto v_resetjp_2568_;
}
else
{
lean_inc(v_a_2567_);
lean_dec(v___x_2566_);
v___x_2569_ = lean_box(0);
v_isShared_2570_ = v_isSharedCheck_2574_;
goto v_resetjp_2568_;
}
v_resetjp_2568_:
{
lean_object* v___x_2572_; 
if (v_isShared_2570_ == 0)
{
v___x_2572_ = v___x_2569_;
goto v_reusejp_2571_;
}
else
{
lean_object* v_reuseFailAlloc_2573_; 
v_reuseFailAlloc_2573_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2573_, 0, v_a_2567_);
v___x_2572_ = v_reuseFailAlloc_2573_;
goto v_reusejp_2571_;
}
v_reusejp_2571_:
{
return v___x_2572_;
}
}
}
else
{
lean_object* v_a_2575_; lean_object* v___x_2576_; lean_object* v___x_2577_; 
v_a_2575_ = lean_ctor_get(v___x_2566_, 0);
lean_inc(v_a_2575_);
lean_dec_ref_known(v___x_2566_, 1);
v___x_2576_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__17));
v___x_2577_ = lp_TensorEngine_TensorEngine_Rules_Protocol_list(v_f_2224_, v___x_2576_);
if (lean_obj_tag(v___x_2577_) == 0)
{
lean_object* v_a_2578_; lean_object* v___x_2580_; uint8_t v_isShared_2581_; uint8_t v_isSharedCheck_2585_; 
lean_dec(v_a_2575_);
lean_dec(v_factor_2242_);
lean_dec_ref(v_assumptions_2241_);
v_a_2578_ = lean_ctor_get(v___x_2577_, 0);
v_isSharedCheck_2585_ = !lean_is_exclusive(v___x_2577_);
if (v_isSharedCheck_2585_ == 0)
{
v___x_2580_ = v___x_2577_;
v_isShared_2581_ = v_isSharedCheck_2585_;
goto v_resetjp_2579_;
}
else
{
lean_inc(v_a_2578_);
lean_dec(v___x_2577_);
v___x_2580_ = lean_box(0);
v_isShared_2581_ = v_isSharedCheck_2585_;
goto v_resetjp_2579_;
}
v_resetjp_2579_:
{
lean_object* v___x_2583_; 
if (v_isShared_2581_ == 0)
{
v___x_2583_ = v___x_2580_;
goto v_reusejp_2582_;
}
else
{
lean_object* v_reuseFailAlloc_2584_; 
v_reuseFailAlloc_2584_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2584_, 0, v_a_2578_);
v___x_2583_ = v_reuseFailAlloc_2584_;
goto v_reusejp_2582_;
}
v_reusejp_2582_:
{
return v___x_2583_;
}
}
}
else
{
lean_object* v_a_2586_; lean_object* v___x_2588_; uint8_t v_isShared_2589_; uint8_t v_isSharedCheck_2599_; 
v_a_2586_ = lean_ctor_get(v___x_2577_, 0);
v_isSharedCheck_2599_ = !lean_is_exclusive(v___x_2577_);
if (v_isSharedCheck_2599_ == 0)
{
v___x_2588_ = v___x_2577_;
v_isShared_2589_ = v_isSharedCheck_2599_;
goto v_resetjp_2587_;
}
else
{
lean_inc(v_a_2586_);
lean_dec(v___x_2577_);
v___x_2588_ = lean_box(0);
v_isShared_2589_ = v_isSharedCheck_2599_;
goto v_resetjp_2587_;
}
v_resetjp_2587_:
{
lean_object* v___y_2591_; 
if (lean_obj_tag(v_factor_2242_) == 0)
{
lean_object* v___x_2597_; 
v___x_2597_ = lean_box(0);
v___y_2591_ = v___x_2597_;
goto v___jp_2590_;
}
else
{
lean_object* v_val_2598_; 
v_val_2598_ = lean_ctor_get(v_factor_2242_, 0);
lean_inc(v_val_2598_);
lean_dec_ref_known(v_factor_2242_, 1);
v___y_2591_ = v_val_2598_;
goto v___jp_2590_;
}
v___jp_2590_:
{
lean_object* v___f_2592_; lean_object* v___x_2593_; lean_object* v___x_2595_; 
v___f_2592_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___lam__3), 5, 4);
lean_closure_set(v___f_2592_, 0, v_a_2575_);
lean_closure_set(v___f_2592_, 1, v_a_2586_);
lean_closure_set(v___f_2592_, 2, v_assumptions_2241_);
lean_closure_set(v___f_2592_, 3, v___y_2591_);
v___x_2593_ = lp_TensorEngine_TensorEngine_Rules_Protocol_runRule(v___f_2592_);
if (v_isShared_2589_ == 0)
{
lean_ctor_set(v___x_2588_, 0, v___x_2593_);
v___x_2595_ = v___x_2588_;
goto v_reusejp_2594_;
}
else
{
lean_object* v_reuseFailAlloc_2596_; 
v_reuseFailAlloc_2596_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2596_, 0, v___x_2593_);
v___x_2595_ = v_reuseFailAlloc_2596_;
goto v_reusejp_2594_;
}
v_reusejp_2594_:
{
return v___x_2595_;
}
}
}
}
}
}
}
else
{
lean_object* v___x_2600_; 
lean_dec_ref_known(v___x_2225_, 1);
v___x_2600_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo(v_f_2224_);
if (lean_obj_tag(v___x_2600_) == 0)
{
lean_object* v_a_2601_; lean_object* v___x_2603_; uint8_t v_isShared_2604_; uint8_t v_isSharedCheck_2608_; 
lean_dec(v_factor_2242_);
lean_dec_ref(v_assumptions_2241_);
v_a_2601_ = lean_ctor_get(v___x_2600_, 0);
v_isSharedCheck_2608_ = !lean_is_exclusive(v___x_2600_);
if (v_isSharedCheck_2608_ == 0)
{
v___x_2603_ = v___x_2600_;
v_isShared_2604_ = v_isSharedCheck_2608_;
goto v_resetjp_2602_;
}
else
{
lean_inc(v_a_2601_);
lean_dec(v___x_2600_);
v___x_2603_ = lean_box(0);
v_isShared_2604_ = v_isSharedCheck_2608_;
goto v_resetjp_2602_;
}
v_resetjp_2602_:
{
lean_object* v___x_2606_; 
if (v_isShared_2604_ == 0)
{
v___x_2606_ = v___x_2603_;
goto v_reusejp_2605_;
}
else
{
lean_object* v_reuseFailAlloc_2607_; 
v_reuseFailAlloc_2607_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2607_, 0, v_a_2601_);
v___x_2606_ = v_reuseFailAlloc_2607_;
goto v_reusejp_2605_;
}
v_reusejp_2605_:
{
return v___x_2606_;
}
}
}
else
{
lean_object* v_a_2609_; lean_object* v___x_2610_; lean_object* v___x_2611_; 
v_a_2609_ = lean_ctor_get(v___x_2600_, 0);
lean_inc(v_a_2609_);
lean_dec_ref_known(v___x_2600_, 1);
v___x_2610_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__17));
v___x_2611_ = lp_TensorEngine_TensorEngine_Rules_Protocol_list(v_f_2224_, v___x_2610_);
if (lean_obj_tag(v___x_2611_) == 0)
{
lean_object* v_a_2612_; lean_object* v___x_2614_; uint8_t v_isShared_2615_; uint8_t v_isSharedCheck_2619_; 
lean_dec(v_a_2609_);
lean_dec(v_factor_2242_);
lean_dec_ref(v_assumptions_2241_);
v_a_2612_ = lean_ctor_get(v___x_2611_, 0);
v_isSharedCheck_2619_ = !lean_is_exclusive(v___x_2611_);
if (v_isSharedCheck_2619_ == 0)
{
v___x_2614_ = v___x_2611_;
v_isShared_2615_ = v_isSharedCheck_2619_;
goto v_resetjp_2613_;
}
else
{
lean_inc(v_a_2612_);
lean_dec(v___x_2611_);
v___x_2614_ = lean_box(0);
v_isShared_2615_ = v_isSharedCheck_2619_;
goto v_resetjp_2613_;
}
v_resetjp_2613_:
{
lean_object* v___x_2617_; 
if (v_isShared_2615_ == 0)
{
v___x_2617_ = v___x_2614_;
goto v_reusejp_2616_;
}
else
{
lean_object* v_reuseFailAlloc_2618_; 
v_reuseFailAlloc_2618_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2618_, 0, v_a_2612_);
v___x_2617_ = v_reuseFailAlloc_2618_;
goto v_reusejp_2616_;
}
v_reusejp_2616_:
{
return v___x_2617_;
}
}
}
else
{
lean_object* v_a_2620_; lean_object* v___x_2621_; lean_object* v___x_2622_; 
v_a_2620_ = lean_ctor_get(v___x_2611_, 0);
lean_inc(v_a_2620_);
lean_dec_ref_known(v___x_2611_, 1);
v___x_2621_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__27));
v___x_2622_ = lp_TensorEngine_TensorEngine_Rules_Protocol_mono(v_f_2224_, v___x_2621_);
if (lean_obj_tag(v___x_2622_) == 0)
{
lean_object* v_a_2623_; lean_object* v___x_2625_; uint8_t v_isShared_2626_; uint8_t v_isSharedCheck_2630_; 
lean_dec(v_a_2620_);
lean_dec(v_a_2609_);
lean_dec(v_factor_2242_);
lean_dec_ref(v_assumptions_2241_);
v_a_2623_ = lean_ctor_get(v___x_2622_, 0);
v_isSharedCheck_2630_ = !lean_is_exclusive(v___x_2622_);
if (v_isSharedCheck_2630_ == 0)
{
v___x_2625_ = v___x_2622_;
v_isShared_2626_ = v_isSharedCheck_2630_;
goto v_resetjp_2624_;
}
else
{
lean_inc(v_a_2623_);
lean_dec(v___x_2622_);
v___x_2625_ = lean_box(0);
v_isShared_2626_ = v_isSharedCheck_2630_;
goto v_resetjp_2624_;
}
v_resetjp_2624_:
{
lean_object* v___x_2628_; 
if (v_isShared_2626_ == 0)
{
v___x_2628_ = v___x_2625_;
goto v_reusejp_2627_;
}
else
{
lean_object* v_reuseFailAlloc_2629_; 
v_reuseFailAlloc_2629_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2629_, 0, v_a_2623_);
v___x_2628_ = v_reuseFailAlloc_2629_;
goto v_reusejp_2627_;
}
v_reusejp_2627_:
{
return v___x_2628_;
}
}
}
else
{
lean_object* v_a_2631_; lean_object* v___x_2632_; 
v_a_2631_ = lean_ctor_get(v___x_2622_, 0);
lean_inc(v_a_2631_);
lean_dec_ref_known(v___x_2622_, 1);
v___x_2632_ = lp_TensorEngine_TensorEngine_Rules_Protocol_params(v_f_2224_);
if (lean_obj_tag(v___x_2632_) == 0)
{
lean_object* v_a_2633_; lean_object* v___x_2635_; uint8_t v_isShared_2636_; uint8_t v_isSharedCheck_2640_; 
lean_dec(v_a_2631_);
lean_dec(v_a_2620_);
lean_dec(v_a_2609_);
lean_dec(v_factor_2242_);
lean_dec_ref(v_assumptions_2241_);
v_a_2633_ = lean_ctor_get(v___x_2632_, 0);
v_isSharedCheck_2640_ = !lean_is_exclusive(v___x_2632_);
if (v_isSharedCheck_2640_ == 0)
{
v___x_2635_ = v___x_2632_;
v_isShared_2636_ = v_isSharedCheck_2640_;
goto v_resetjp_2634_;
}
else
{
lean_inc(v_a_2633_);
lean_dec(v___x_2632_);
v___x_2635_ = lean_box(0);
v_isShared_2636_ = v_isSharedCheck_2640_;
goto v_resetjp_2634_;
}
v_resetjp_2634_:
{
lean_object* v___x_2638_; 
if (v_isShared_2636_ == 0)
{
v___x_2638_ = v___x_2635_;
goto v_reusejp_2637_;
}
else
{
lean_object* v_reuseFailAlloc_2639_; 
v_reuseFailAlloc_2639_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2639_, 0, v_a_2633_);
v___x_2638_ = v_reuseFailAlloc_2639_;
goto v_reusejp_2637_;
}
v_reusejp_2637_:
{
return v___x_2638_;
}
}
}
else
{
lean_object* v_a_2641_; lean_object* v___x_2643_; uint8_t v_isShared_2644_; uint8_t v_isSharedCheck_2650_; 
v_a_2641_ = lean_ctor_get(v___x_2632_, 0);
v_isSharedCheck_2650_ = !lean_is_exclusive(v___x_2632_);
if (v_isSharedCheck_2650_ == 0)
{
v___x_2643_ = v___x_2632_;
v_isShared_2644_ = v_isSharedCheck_2650_;
goto v_resetjp_2642_;
}
else
{
lean_inc(v_a_2641_);
lean_dec(v___x_2632_);
v___x_2643_ = lean_box(0);
v_isShared_2644_ = v_isSharedCheck_2650_;
goto v_resetjp_2642_;
}
v_resetjp_2642_:
{
lean_object* v___x_2645_; lean_object* v___x_2646_; lean_object* v___x_2648_; 
v___x_2645_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_backward), 7, 6);
lean_closure_set(v___x_2645_, 0, v_a_2609_);
lean_closure_set(v___x_2645_, 1, v_a_2620_);
lean_closure_set(v___x_2645_, 2, v_a_2631_);
lean_closure_set(v___x_2645_, 3, v_a_2641_);
lean_closure_set(v___x_2645_, 4, v_factor_2242_);
lean_closure_set(v___x_2645_, 5, v_assumptions_2241_);
v___x_2646_ = lp_TensorEngine_TensorEngine_Rules_Protocol_runRule(v___x_2645_);
if (v_isShared_2644_ == 0)
{
lean_ctor_set(v___x_2643_, 0, v___x_2646_);
v___x_2648_ = v___x_2643_;
goto v_reusejp_2647_;
}
else
{
lean_object* v_reuseFailAlloc_2649_; 
v_reuseFailAlloc_2649_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2649_, 0, v___x_2646_);
v___x_2648_ = v_reuseFailAlloc_2649_;
goto v_reusejp_2647_;
}
v_reusejp_2647_:
{
return v___x_2648_;
}
}
}
}
}
}
}
}
else
{
lean_object* v___x_2651_; 
lean_dec_ref_known(v___x_2225_, 1);
v___x_2651_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo(v_f_2224_);
if (lean_obj_tag(v___x_2651_) == 0)
{
lean_object* v_a_2652_; lean_object* v___x_2654_; uint8_t v_isShared_2655_; uint8_t v_isSharedCheck_2659_; 
lean_dec(v_a_2234_);
v_a_2652_ = lean_ctor_get(v___x_2651_, 0);
v_isSharedCheck_2659_ = !lean_is_exclusive(v___x_2651_);
if (v_isSharedCheck_2659_ == 0)
{
v___x_2654_ = v___x_2651_;
v_isShared_2655_ = v_isSharedCheck_2659_;
goto v_resetjp_2653_;
}
else
{
lean_inc(v_a_2652_);
lean_dec(v___x_2651_);
v___x_2654_ = lean_box(0);
v_isShared_2655_ = v_isSharedCheck_2659_;
goto v_resetjp_2653_;
}
v_resetjp_2653_:
{
lean_object* v___x_2657_; 
if (v_isShared_2655_ == 0)
{
v___x_2657_ = v___x_2654_;
goto v_reusejp_2656_;
}
else
{
lean_object* v_reuseFailAlloc_2658_; 
v_reuseFailAlloc_2658_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2658_, 0, v_a_2652_);
v___x_2657_ = v_reuseFailAlloc_2658_;
goto v_reusejp_2656_;
}
v_reusejp_2656_:
{
return v___x_2657_;
}
}
}
else
{
lean_object* v_a_2660_; lean_object* v___x_2661_; lean_object* v___x_2662_; 
v_a_2660_ = lean_ctor_get(v___x_2651_, 0);
lean_inc(v_a_2660_);
lean_dec_ref_known(v___x_2651_, 1);
v___x_2661_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__17));
v___x_2662_ = lp_TensorEngine_TensorEngine_Rules_Protocol_list(v_f_2224_, v___x_2661_);
if (lean_obj_tag(v___x_2662_) == 0)
{
lean_object* v_a_2663_; lean_object* v___x_2665_; uint8_t v_isShared_2666_; uint8_t v_isSharedCheck_2670_; 
lean_dec(v_a_2660_);
lean_dec(v_a_2234_);
v_a_2663_ = lean_ctor_get(v___x_2662_, 0);
v_isSharedCheck_2670_ = !lean_is_exclusive(v___x_2662_);
if (v_isSharedCheck_2670_ == 0)
{
v___x_2665_ = v___x_2662_;
v_isShared_2666_ = v_isSharedCheck_2670_;
goto v_resetjp_2664_;
}
else
{
lean_inc(v_a_2663_);
lean_dec(v___x_2662_);
v___x_2665_ = lean_box(0);
v_isShared_2666_ = v_isSharedCheck_2670_;
goto v_resetjp_2664_;
}
v_resetjp_2664_:
{
lean_object* v___x_2668_; 
if (v_isShared_2666_ == 0)
{
v___x_2668_ = v___x_2665_;
goto v_reusejp_2667_;
}
else
{
lean_object* v_reuseFailAlloc_2669_; 
v_reuseFailAlloc_2669_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2669_, 0, v_a_2663_);
v___x_2668_ = v_reuseFailAlloc_2669_;
goto v_reusejp_2667_;
}
v_reusejp_2667_:
{
return v___x_2668_;
}
}
}
else
{
lean_object* v_a_2671_; lean_object* v___x_2672_; lean_object* v___x_2673_; 
v_a_2671_ = lean_ctor_get(v___x_2662_, 0);
lean_inc(v_a_2671_);
lean_dec_ref_known(v___x_2662_, 1);
v___x_2672_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__28));
v___x_2673_ = lp_TensorEngine_TensorEngine_Rules_Protocol_optList(v_f_2224_, v___x_2672_);
if (lean_obj_tag(v___x_2673_) == 0)
{
lean_object* v_a_2674_; lean_object* v___x_2676_; uint8_t v_isShared_2677_; uint8_t v_isSharedCheck_2681_; 
lean_dec(v_a_2671_);
lean_dec(v_a_2660_);
lean_dec(v_a_2234_);
v_a_2674_ = lean_ctor_get(v___x_2673_, 0);
v_isSharedCheck_2681_ = !lean_is_exclusive(v___x_2673_);
if (v_isSharedCheck_2681_ == 0)
{
v___x_2676_ = v___x_2673_;
v_isShared_2677_ = v_isSharedCheck_2681_;
goto v_resetjp_2675_;
}
else
{
lean_inc(v_a_2674_);
lean_dec(v___x_2673_);
v___x_2676_ = lean_box(0);
v_isShared_2677_ = v_isSharedCheck_2681_;
goto v_resetjp_2675_;
}
v_resetjp_2675_:
{
lean_object* v___x_2679_; 
if (v_isShared_2677_ == 0)
{
v___x_2679_ = v___x_2676_;
goto v_reusejp_2678_;
}
else
{
lean_object* v_reuseFailAlloc_2680_; 
v_reuseFailAlloc_2680_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2680_, 0, v_a_2674_);
v___x_2679_ = v_reuseFailAlloc_2680_;
goto v_reusejp_2678_;
}
v_reusejp_2678_:
{
return v___x_2679_;
}
}
}
else
{
lean_object* v_a_2682_; lean_object* v___x_2683_; lean_object* v___x_2684_; 
v_a_2682_ = lean_ctor_get(v___x_2673_, 0);
lean_inc(v_a_2682_);
lean_dec_ref_known(v___x_2673_, 1);
v___x_2683_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__29));
v___x_2684_ = lp_TensorEngine_TensorEngine_Rules_Protocol_optList(v_f_2224_, v___x_2683_);
if (lean_obj_tag(v___x_2684_) == 0)
{
lean_object* v_a_2685_; lean_object* v___x_2687_; uint8_t v_isShared_2688_; uint8_t v_isSharedCheck_2692_; 
lean_dec(v_a_2682_);
lean_dec(v_a_2671_);
lean_dec(v_a_2660_);
lean_dec(v_a_2234_);
v_a_2685_ = lean_ctor_get(v___x_2684_, 0);
v_isSharedCheck_2692_ = !lean_is_exclusive(v___x_2684_);
if (v_isSharedCheck_2692_ == 0)
{
v___x_2687_ = v___x_2684_;
v_isShared_2688_ = v_isSharedCheck_2692_;
goto v_resetjp_2686_;
}
else
{
lean_inc(v_a_2685_);
lean_dec(v___x_2684_);
v___x_2687_ = lean_box(0);
v_isShared_2688_ = v_isSharedCheck_2692_;
goto v_resetjp_2686_;
}
v_resetjp_2686_:
{
lean_object* v___x_2690_; 
if (v_isShared_2688_ == 0)
{
v___x_2690_ = v___x_2687_;
goto v_reusejp_2689_;
}
else
{
lean_object* v_reuseFailAlloc_2691_; 
v_reuseFailAlloc_2691_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2691_, 0, v_a_2685_);
v___x_2690_ = v_reuseFailAlloc_2691_;
goto v_reusejp_2689_;
}
v_reusejp_2689_:
{
return v___x_2690_;
}
}
}
else
{
lean_object* v_a_2693_; lean_object* v___x_2694_; lean_object* v___x_2695_; 
v_a_2693_ = lean_ctor_get(v___x_2684_, 0);
lean_inc(v_a_2693_);
lean_dec_ref_known(v___x_2684_, 1);
v___x_2694_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__30));
v___x_2695_ = lp_TensorEngine_TensorEngine_Rules_Protocol_optList(v_f_2224_, v___x_2694_);
if (lean_obj_tag(v___x_2695_) == 0)
{
lean_object* v_a_2696_; lean_object* v___x_2698_; uint8_t v_isShared_2699_; uint8_t v_isSharedCheck_2703_; 
lean_dec(v_a_2693_);
lean_dec(v_a_2682_);
lean_dec(v_a_2671_);
lean_dec(v_a_2660_);
lean_dec(v_a_2234_);
v_a_2696_ = lean_ctor_get(v___x_2695_, 0);
v_isSharedCheck_2703_ = !lean_is_exclusive(v___x_2695_);
if (v_isSharedCheck_2703_ == 0)
{
v___x_2698_ = v___x_2695_;
v_isShared_2699_ = v_isSharedCheck_2703_;
goto v_resetjp_2697_;
}
else
{
lean_inc(v_a_2696_);
lean_dec(v___x_2695_);
v___x_2698_ = lean_box(0);
v_isShared_2699_ = v_isSharedCheck_2703_;
goto v_resetjp_2697_;
}
v_resetjp_2697_:
{
lean_object* v___x_2701_; 
if (v_isShared_2699_ == 0)
{
v___x_2701_ = v___x_2698_;
goto v_reusejp_2700_;
}
else
{
lean_object* v_reuseFailAlloc_2702_; 
v_reuseFailAlloc_2702_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2702_, 0, v_a_2696_);
v___x_2701_ = v_reuseFailAlloc_2702_;
goto v_reusejp_2700_;
}
v_reusejp_2700_:
{
return v___x_2701_;
}
}
}
else
{
lean_object* v_a_2704_; lean_object* v___x_2705_; 
v_a_2704_ = lean_ctor_get(v___x_2695_, 0);
lean_inc(v_a_2704_);
lean_dec_ref_known(v___x_2695_, 1);
v___x_2705_ = lp_TensorEngine_TensorEngine_Rules_Protocol_params(v_f_2224_);
if (lean_obj_tag(v___x_2705_) == 0)
{
lean_object* v_a_2706_; lean_object* v___x_2708_; uint8_t v_isShared_2709_; uint8_t v_isSharedCheck_2713_; 
lean_dec(v_a_2704_);
lean_dec(v_a_2693_);
lean_dec(v_a_2682_);
lean_dec(v_a_2671_);
lean_dec(v_a_2660_);
lean_dec(v_a_2234_);
v_a_2706_ = lean_ctor_get(v___x_2705_, 0);
v_isSharedCheck_2713_ = !lean_is_exclusive(v___x_2705_);
if (v_isSharedCheck_2713_ == 0)
{
v___x_2708_ = v___x_2705_;
v_isShared_2709_ = v_isSharedCheck_2713_;
goto v_resetjp_2707_;
}
else
{
lean_inc(v_a_2706_);
lean_dec(v___x_2705_);
v___x_2708_ = lean_box(0);
v_isShared_2709_ = v_isSharedCheck_2713_;
goto v_resetjp_2707_;
}
v_resetjp_2707_:
{
lean_object* v___x_2711_; 
if (v_isShared_2709_ == 0)
{
v___x_2711_ = v___x_2708_;
goto v_reusejp_2710_;
}
else
{
lean_object* v_reuseFailAlloc_2712_; 
v_reuseFailAlloc_2712_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2712_, 0, v_a_2706_);
v___x_2711_ = v_reuseFailAlloc_2712_;
goto v_reusejp_2710_;
}
v_reusejp_2710_:
{
return v___x_2711_;
}
}
}
else
{
lean_object* v_a_2714_; lean_object* v___x_2715_; lean_object* v___x_2716_; lean_object* v___x_2717_; 
v_a_2714_ = lean_ctor_get(v___x_2705_, 0);
lean_inc(v_a_2714_);
lean_dec_ref_known(v___x_2705_, 1);
v___x_2715_ = lean_box(0);
v___x_2716_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_runRule___closed__0));
v___x_2717_ = lp_TensorEngine_TensorEngine_Rules_deltaChannels(v_a_2660_, v_a_2671_, v_a_2682_, v_a_2693_, v_a_2704_, v_a_2714_, v_a_2234_, v___x_2716_);
if (lean_obj_tag(v___x_2717_) == 0)
{
lean_object* v_a_2718_; lean_object* v___x_2720_; uint8_t v_isShared_2721_; uint8_t v_isSharedCheck_2727_; 
v_a_2718_ = lean_ctor_get(v___x_2717_, 0);
v_isSharedCheck_2727_ = !lean_is_exclusive(v___x_2717_);
if (v_isSharedCheck_2727_ == 0)
{
v___x_2720_ = v___x_2717_;
v_isShared_2721_ = v_isSharedCheck_2727_;
goto v_resetjp_2719_;
}
else
{
lean_inc(v_a_2718_);
lean_dec(v___x_2717_);
v___x_2720_ = lean_box(0);
v_isShared_2721_ = v_isSharedCheck_2727_;
goto v_resetjp_2719_;
}
v_resetjp_2719_:
{
lean_object* v___x_2722_; lean_object* v___x_2723_; lean_object* v___x_2725_; 
v___x_2722_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_runRule___closed__1));
v___x_2723_ = lean_string_append(v___x_2722_, v_a_2718_);
lean_dec(v_a_2718_);
if (v_isShared_2721_ == 0)
{
lean_ctor_set_tag(v___x_2720_, 1);
lean_ctor_set(v___x_2720_, 0, v___x_2723_);
v___x_2725_ = v___x_2720_;
goto v_reusejp_2724_;
}
else
{
lean_object* v_reuseFailAlloc_2726_; 
v_reuseFailAlloc_2726_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2726_, 0, v___x_2723_);
v___x_2725_ = v_reuseFailAlloc_2726_;
goto v_reusejp_2724_;
}
v_reusejp_2724_:
{
return v___x_2725_;
}
}
}
else
{
lean_object* v_a_2728_; lean_object* v___x_2730_; uint8_t v_isShared_2731_; uint8_t v_isSharedCheck_2753_; 
v_a_2728_ = lean_ctor_get(v___x_2717_, 0);
v_isSharedCheck_2753_ = !lean_is_exclusive(v___x_2717_);
if (v_isSharedCheck_2753_ == 0)
{
v___x_2730_ = v___x_2717_;
v_isShared_2731_ = v_isSharedCheck_2753_;
goto v_resetjp_2729_;
}
else
{
lean_inc(v_a_2728_);
lean_dec(v___x_2717_);
v___x_2730_ = lean_box(0);
v_isShared_2731_ = v_isSharedCheck_2753_;
goto v_resetjp_2729_;
}
v_resetjp_2729_:
{
lean_object* v_fst_2732_; lean_object* v_snd_2733_; lean_object* v_fst_2734_; lean_object* v_fst_2735_; lean_object* v_snd_2736_; lean_object* v___x_2737_; lean_object* v___x_2738_; lean_object* v___x_2739_; lean_object* v___x_2740_; lean_object* v___x_2741_; lean_object* v___x_2742_; lean_object* v___x_2743_; lean_object* v___x_2744_; lean_object* v___x_2745_; lean_object* v___x_2746_; lean_object* v___x_2747_; lean_object* v___x_2748_; lean_object* v___x_2749_; lean_object* v___x_2751_; 
v_fst_2732_ = lean_ctor_get(v_a_2728_, 0);
lean_inc(v_fst_2732_);
lean_dec(v_a_2728_);
v_snd_2733_ = lean_ctor_get(v_fst_2732_, 1);
lean_inc(v_snd_2733_);
v_fst_2734_ = lean_ctor_get(v_fst_2732_, 0);
lean_inc(v_fst_2734_);
lean_dec(v_fst_2732_);
v_fst_2735_ = lean_ctor_get(v_snd_2733_, 0);
lean_inc(v_fst_2735_);
v_snd_2736_ = lean_ctor_get(v_snd_2733_, 1);
lean_inc(v_snd_2736_);
lean_dec(v_snd_2733_);
v___x_2737_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_runRule___closed__2));
v___x_2738_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_forwardPrim_spec__1(v_fst_2734_, v___x_2715_);
v___x_2739_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__31));
v___x_2740_ = l_List_appendTR___redArg(v___x_2738_, v___x_2739_);
v___x_2741_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_forwardPrim_spec__1(v_fst_2735_, v___x_2715_);
v___x_2742_ = l_List_appendTR___redArg(v___x_2740_, v___x_2741_);
v___x_2743_ = l_List_appendTR___redArg(v___x_2742_, v___x_2739_);
v___x_2744_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_forwardPrim_spec__1(v_snd_2736_, v___x_2715_);
v___x_2745_ = l_List_appendTR___redArg(v___x_2743_, v___x_2744_);
v___x_2746_ = lp_TensorEngine_TensorEngine_Rules_Protocol_showOptList(v___x_2745_);
v___x_2747_ = lean_string_append(v___x_2737_, v___x_2746_);
lean_dec_ref(v___x_2746_);
v___x_2748_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__32));
v___x_2749_ = lean_string_append(v___x_2747_, v___x_2748_);
if (v_isShared_2731_ == 0)
{
lean_ctor_set(v___x_2730_, 0, v___x_2749_);
v___x_2751_ = v___x_2730_;
goto v_reusejp_2750_;
}
else
{
lean_object* v_reuseFailAlloc_2752_; 
v_reuseFailAlloc_2752_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2752_, 0, v___x_2749_);
v___x_2751_ = v_reuseFailAlloc_2752_;
goto v_reusejp_2750_;
}
v_reusejp_2750_:
{
return v___x_2751_;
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
else
{
lean_object* v___x_2754_; 
lean_dec_ref_known(v___x_2225_, 1);
v___x_2754_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo(v_f_2224_);
if (lean_obj_tag(v___x_2754_) == 0)
{
lean_object* v_a_2755_; lean_object* v___x_2757_; uint8_t v_isShared_2758_; uint8_t v_isSharedCheck_2762_; 
lean_dec(v_a_2234_);
v_a_2755_ = lean_ctor_get(v___x_2754_, 0);
v_isSharedCheck_2762_ = !lean_is_exclusive(v___x_2754_);
if (v_isSharedCheck_2762_ == 0)
{
v___x_2757_ = v___x_2754_;
v_isShared_2758_ = v_isSharedCheck_2762_;
goto v_resetjp_2756_;
}
else
{
lean_inc(v_a_2755_);
lean_dec(v___x_2754_);
v___x_2757_ = lean_box(0);
v_isShared_2758_ = v_isSharedCheck_2762_;
goto v_resetjp_2756_;
}
v_resetjp_2756_:
{
lean_object* v___x_2760_; 
if (v_isShared_2758_ == 0)
{
v___x_2760_ = v___x_2757_;
goto v_reusejp_2759_;
}
else
{
lean_object* v_reuseFailAlloc_2761_; 
v_reuseFailAlloc_2761_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2761_, 0, v_a_2755_);
v___x_2760_ = v_reuseFailAlloc_2761_;
goto v_reusejp_2759_;
}
v_reusejp_2759_:
{
return v___x_2760_;
}
}
}
else
{
lean_object* v_a_2763_; lean_object* v___x_2764_; lean_object* v___x_2765_; 
v_a_2763_ = lean_ctor_get(v___x_2754_, 0);
lean_inc(v_a_2763_);
lean_dec_ref_known(v___x_2754_, 1);
v___x_2764_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__17));
v___x_2765_ = lp_TensorEngine_TensorEngine_Rules_Protocol_list(v_f_2224_, v___x_2764_);
if (lean_obj_tag(v___x_2765_) == 0)
{
lean_object* v_a_2766_; lean_object* v___x_2768_; uint8_t v_isShared_2769_; uint8_t v_isSharedCheck_2773_; 
lean_dec(v_a_2763_);
lean_dec(v_a_2234_);
v_a_2766_ = lean_ctor_get(v___x_2765_, 0);
v_isSharedCheck_2773_ = !lean_is_exclusive(v___x_2765_);
if (v_isSharedCheck_2773_ == 0)
{
v___x_2768_ = v___x_2765_;
v_isShared_2769_ = v_isSharedCheck_2773_;
goto v_resetjp_2767_;
}
else
{
lean_inc(v_a_2766_);
lean_dec(v___x_2765_);
v___x_2768_ = lean_box(0);
v_isShared_2769_ = v_isSharedCheck_2773_;
goto v_resetjp_2767_;
}
v_resetjp_2767_:
{
lean_object* v___x_2771_; 
if (v_isShared_2769_ == 0)
{
v___x_2771_ = v___x_2768_;
goto v_reusejp_2770_;
}
else
{
lean_object* v_reuseFailAlloc_2772_; 
v_reuseFailAlloc_2772_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2772_, 0, v_a_2766_);
v___x_2771_ = v_reuseFailAlloc_2772_;
goto v_reusejp_2770_;
}
v_reusejp_2770_:
{
return v___x_2771_;
}
}
}
else
{
lean_object* v_a_2774_; lean_object* v___x_2775_; lean_object* v___x_2776_; 
v_a_2774_ = lean_ctor_get(v___x_2765_, 0);
lean_inc(v_a_2774_);
lean_dec_ref_known(v___x_2765_, 1);
v___x_2775_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__33));
v___x_2776_ = lp_TensorEngine_TensorEngine_Rules_Protocol_optList(v_f_2224_, v___x_2775_);
if (lean_obj_tag(v___x_2776_) == 0)
{
lean_object* v_a_2777_; lean_object* v___x_2779_; uint8_t v_isShared_2780_; uint8_t v_isSharedCheck_2784_; 
lean_dec(v_a_2774_);
lean_dec(v_a_2763_);
lean_dec(v_a_2234_);
v_a_2777_ = lean_ctor_get(v___x_2776_, 0);
v_isSharedCheck_2784_ = !lean_is_exclusive(v___x_2776_);
if (v_isSharedCheck_2784_ == 0)
{
v___x_2779_ = v___x_2776_;
v_isShared_2780_ = v_isSharedCheck_2784_;
goto v_resetjp_2778_;
}
else
{
lean_inc(v_a_2777_);
lean_dec(v___x_2776_);
v___x_2779_ = lean_box(0);
v_isShared_2780_ = v_isSharedCheck_2784_;
goto v_resetjp_2778_;
}
v_resetjp_2778_:
{
lean_object* v___x_2782_; 
if (v_isShared_2780_ == 0)
{
v___x_2782_ = v___x_2779_;
goto v_reusejp_2781_;
}
else
{
lean_object* v_reuseFailAlloc_2783_; 
v_reuseFailAlloc_2783_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2783_, 0, v_a_2777_);
v___x_2782_ = v_reuseFailAlloc_2783_;
goto v_reusejp_2781_;
}
v_reusejp_2781_:
{
return v___x_2782_;
}
}
}
else
{
lean_object* v_a_2785_; lean_object* v___x_2786_; 
v_a_2785_ = lean_ctor_get(v___x_2776_, 0);
lean_inc(v_a_2785_);
lean_dec_ref_known(v___x_2776_, 1);
v___x_2786_ = lp_TensorEngine_TensorEngine_Rules_Protocol_params(v_f_2224_);
if (lean_obj_tag(v___x_2786_) == 0)
{
lean_object* v_a_2787_; lean_object* v___x_2789_; uint8_t v_isShared_2790_; uint8_t v_isSharedCheck_2794_; 
lean_dec(v_a_2785_);
lean_dec(v_a_2774_);
lean_dec(v_a_2763_);
lean_dec(v_a_2234_);
v_a_2787_ = lean_ctor_get(v___x_2786_, 0);
v_isSharedCheck_2794_ = !lean_is_exclusive(v___x_2786_);
if (v_isSharedCheck_2794_ == 0)
{
v___x_2789_ = v___x_2786_;
v_isShared_2790_ = v_isSharedCheck_2794_;
goto v_resetjp_2788_;
}
else
{
lean_inc(v_a_2787_);
lean_dec(v___x_2786_);
v___x_2789_ = lean_box(0);
v_isShared_2790_ = v_isSharedCheck_2794_;
goto v_resetjp_2788_;
}
v_resetjp_2788_:
{
lean_object* v___x_2792_; 
if (v_isShared_2790_ == 0)
{
v___x_2792_ = v___x_2789_;
goto v_reusejp_2791_;
}
else
{
lean_object* v_reuseFailAlloc_2793_; 
v_reuseFailAlloc_2793_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2793_, 0, v_a_2787_);
v___x_2792_ = v_reuseFailAlloc_2793_;
goto v_reusejp_2791_;
}
v_reusejp_2791_:
{
return v___x_2792_;
}
}
}
else
{
lean_object* v_a_2795_; lean_object* v___x_2797_; uint8_t v_isShared_2798_; uint8_t v_isSharedCheck_2805_; 
v_a_2795_ = lean_ctor_get(v___x_2786_, 0);
v_isSharedCheck_2805_ = !lean_is_exclusive(v___x_2786_);
if (v_isSharedCheck_2805_ == 0)
{
v___x_2797_ = v___x_2786_;
v_isShared_2798_ = v_isSharedCheck_2805_;
goto v_resetjp_2796_;
}
else
{
lean_inc(v_a_2795_);
lean_dec(v___x_2786_);
v___x_2797_ = lean_box(0);
v_isShared_2798_ = v_isSharedCheck_2805_;
goto v_resetjp_2796_;
}
v_resetjp_2796_:
{
lean_object* v___x_2799_; lean_object* v___x_2800_; lean_object* v___x_2801_; lean_object* v___x_2803_; 
v___x_2799_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_delta), 6, 5);
lean_closure_set(v___x_2799_, 0, v_a_2763_);
lean_closure_set(v___x_2799_, 1, v_a_2774_);
lean_closure_set(v___x_2799_, 2, v_a_2785_);
lean_closure_set(v___x_2799_, 3, v_a_2795_);
lean_closure_set(v___x_2799_, 4, v_a_2234_);
v___x_2800_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_Protocol_some_x27), 2, 1);
lean_closure_set(v___x_2800_, 0, v___x_2799_);
v___x_2801_ = lp_TensorEngine_TensorEngine_Rules_Protocol_runRule(v___x_2800_);
if (v_isShared_2798_ == 0)
{
lean_ctor_set(v___x_2797_, 0, v___x_2801_);
v___x_2803_ = v___x_2797_;
goto v_reusejp_2802_;
}
else
{
lean_object* v_reuseFailAlloc_2804_; 
v_reuseFailAlloc_2804_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2804_, 0, v___x_2801_);
v___x_2803_ = v_reuseFailAlloc_2804_;
goto v_reusejp_2802_;
}
v_reusejp_2802_:
{
return v___x_2803_;
}
}
}
}
}
}
}
}
else
{
lean_object* v___x_2806_; 
lean_dec_ref_known(v___x_2225_, 1);
v___x_2806_ = lp_TensorEngine_TensorEngine_Rules_Protocol_opInfo(v_f_2224_);
if (lean_obj_tag(v___x_2806_) == 0)
{
lean_object* v_a_2807_; lean_object* v___x_2809_; uint8_t v_isShared_2810_; uint8_t v_isSharedCheck_2814_; 
lean_dec(v_a_2234_);
v_a_2807_ = lean_ctor_get(v___x_2806_, 0);
v_isSharedCheck_2814_ = !lean_is_exclusive(v___x_2806_);
if (v_isSharedCheck_2814_ == 0)
{
v___x_2809_ = v___x_2806_;
v_isShared_2810_ = v_isSharedCheck_2814_;
goto v_resetjp_2808_;
}
else
{
lean_inc(v_a_2807_);
lean_dec(v___x_2806_);
v___x_2809_ = lean_box(0);
v_isShared_2810_ = v_isSharedCheck_2814_;
goto v_resetjp_2808_;
}
v_resetjp_2808_:
{
lean_object* v___x_2812_; 
if (v_isShared_2810_ == 0)
{
v___x_2812_ = v___x_2809_;
goto v_reusejp_2811_;
}
else
{
lean_object* v_reuseFailAlloc_2813_; 
v_reuseFailAlloc_2813_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2813_, 0, v_a_2807_);
v___x_2812_ = v_reuseFailAlloc_2813_;
goto v_reusejp_2811_;
}
v_reusejp_2811_:
{
return v___x_2812_;
}
}
}
else
{
lean_object* v_a_2815_; lean_object* v___x_2816_; lean_object* v___x_2817_; 
v_a_2815_ = lean_ctor_get(v___x_2806_, 0);
lean_inc(v_a_2815_);
lean_dec_ref_known(v___x_2806_, 1);
v___x_2816_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_answer___closed__17));
v___x_2817_ = lp_TensorEngine_TensorEngine_Rules_Protocol_list(v_f_2224_, v___x_2816_);
if (lean_obj_tag(v___x_2817_) == 0)
{
lean_object* v_a_2818_; lean_object* v___x_2820_; uint8_t v_isShared_2821_; uint8_t v_isSharedCheck_2825_; 
lean_dec(v_a_2815_);
lean_dec(v_a_2234_);
v_a_2818_ = lean_ctor_get(v___x_2817_, 0);
v_isSharedCheck_2825_ = !lean_is_exclusive(v___x_2817_);
if (v_isSharedCheck_2825_ == 0)
{
v___x_2820_ = v___x_2817_;
v_isShared_2821_ = v_isSharedCheck_2825_;
goto v_resetjp_2819_;
}
else
{
lean_inc(v_a_2818_);
lean_dec(v___x_2817_);
v___x_2820_ = lean_box(0);
v_isShared_2821_ = v_isSharedCheck_2825_;
goto v_resetjp_2819_;
}
v_resetjp_2819_:
{
lean_object* v___x_2823_; 
if (v_isShared_2821_ == 0)
{
v___x_2823_ = v___x_2820_;
goto v_reusejp_2822_;
}
else
{
lean_object* v_reuseFailAlloc_2824_; 
v_reuseFailAlloc_2824_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2824_, 0, v_a_2818_);
v___x_2823_ = v_reuseFailAlloc_2824_;
goto v_reusejp_2822_;
}
v_reusejp_2822_:
{
return v___x_2823_;
}
}
}
else
{
lean_object* v_a_2826_; lean_object* v___x_2827_; 
v_a_2826_ = lean_ctor_get(v___x_2817_, 0);
lean_inc(v_a_2826_);
lean_dec_ref_known(v___x_2817_, 1);
v___x_2827_ = lp_TensorEngine_TensorEngine_Rules_Protocol_params(v_f_2224_);
if (lean_obj_tag(v___x_2827_) == 0)
{
lean_object* v_a_2828_; lean_object* v___x_2830_; uint8_t v_isShared_2831_; uint8_t v_isSharedCheck_2835_; 
lean_dec(v_a_2826_);
lean_dec(v_a_2815_);
lean_dec(v_a_2234_);
v_a_2828_ = lean_ctor_get(v___x_2827_, 0);
v_isSharedCheck_2835_ = !lean_is_exclusive(v___x_2827_);
if (v_isSharedCheck_2835_ == 0)
{
v___x_2830_ = v___x_2827_;
v_isShared_2831_ = v_isSharedCheck_2835_;
goto v_resetjp_2829_;
}
else
{
lean_inc(v_a_2828_);
lean_dec(v___x_2827_);
v___x_2830_ = lean_box(0);
v_isShared_2831_ = v_isSharedCheck_2835_;
goto v_resetjp_2829_;
}
v_resetjp_2829_:
{
lean_object* v___x_2833_; 
if (v_isShared_2831_ == 0)
{
v___x_2833_ = v___x_2830_;
goto v_reusejp_2832_;
}
else
{
lean_object* v_reuseFailAlloc_2834_; 
v_reuseFailAlloc_2834_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2834_, 0, v_a_2828_);
v___x_2833_ = v_reuseFailAlloc_2834_;
goto v_reusejp_2832_;
}
v_reusejp_2832_:
{
return v___x_2833_;
}
}
}
else
{
lean_object* v_a_2836_; lean_object* v___x_2838_; uint8_t v_isShared_2839_; uint8_t v_isSharedCheck_2846_; 
v_a_2836_ = lean_ctor_get(v___x_2827_, 0);
v_isSharedCheck_2846_ = !lean_is_exclusive(v___x_2827_);
if (v_isSharedCheck_2846_ == 0)
{
v___x_2838_ = v___x_2827_;
v_isShared_2839_ = v_isSharedCheck_2846_;
goto v_resetjp_2837_;
}
else
{
lean_inc(v_a_2836_);
lean_dec(v___x_2827_);
v___x_2838_ = lean_box(0);
v_isShared_2839_ = v_isSharedCheck_2846_;
goto v_resetjp_2837_;
}
v_resetjp_2837_:
{
lean_object* v___x_2840_; lean_object* v___x_2841_; lean_object* v___x_2842_; lean_object* v___x_2844_; 
v___x_2840_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_forward), 5, 4);
lean_closure_set(v___x_2840_, 0, v_a_2815_);
lean_closure_set(v___x_2840_, 1, v_a_2826_);
lean_closure_set(v___x_2840_, 2, v_a_2836_);
lean_closure_set(v___x_2840_, 3, v_a_2234_);
v___x_2841_ = lean_alloc_closure((void*)(lp_TensorEngine_TensorEngine_Rules_Protocol_some_x27), 2, 1);
lean_closure_set(v___x_2841_, 0, v___x_2840_);
v___x_2842_ = lp_TensorEngine_TensorEngine_Rules_Protocol_runRule(v___x_2841_);
if (v_isShared_2839_ == 0)
{
lean_ctor_set(v___x_2838_, 0, v___x_2842_);
v___x_2844_ = v___x_2838_;
goto v_reusejp_2843_;
}
else
{
lean_object* v_reuseFailAlloc_2845_; 
v_reuseFailAlloc_2845_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2845_, 0, v___x_2842_);
v___x_2844_ = v_reuseFailAlloc_2845_;
goto v_reusejp_2843_;
}
v_reusejp_2843_:
{
return v___x_2844_;
}
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_answer___boxed(lean_object* v_fn_2847_, lean_object* v_f_2848_){
_start:
{
lean_object* v_res_2849_; 
v_res_2849_ = lp_TensorEngine_TensorEngine_Rules_Protocol_answer(v_fn_2847_, v_f_2848_);
lean_dec(v_f_2848_);
lean_dec_ref(v_fn_2847_);
return v_res_2849_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_evalLine(lean_object* v_line_2851_){
_start:
{
lean_object* v___x_2852_; lean_object* v___x_2853_; lean_object* v___x_2854_; lean_object* v___x_2855_; lean_object* v___x_2856_; 
v___x_2852_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_runRule___closed__3));
v___x_2853_ = lean_unsigned_to_nat(0u);
v___x_2854_ = lean_box(0);
v___x_2855_ = l_String_splitOnAux(v_line_2851_, v___x_2852_, v___x_2853_, v___x_2853_, v___x_2853_, v___x_2854_);
v___x_2856_ = lp_TensorEngine_List_filterTR_loop___at___00TensorEngine_Rules_Protocol_parseGOp_spec__0(v___x_2855_, v___x_2854_);
if (lean_obj_tag(v___x_2856_) == 0)
{
lean_object* v___x_2857_; 
v___x_2857_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_evalLine___closed__0));
return v___x_2857_;
}
else
{
lean_object* v_head_2858_; lean_object* v_tail_2859_; lean_object* v_fields_2860_; lean_object* v___x_2861_; 
v_head_2858_ = lean_ctor_get(v___x_2856_, 0);
lean_inc(v_head_2858_);
v_tail_2859_ = lean_ctor_get(v___x_2856_, 1);
lean_inc(v_tail_2859_);
lean_dec_ref_known(v___x_2856_, 2);
v_fields_2860_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Protocol_parseFields_spec__0(v_tail_2859_, v___x_2854_);
v___x_2861_ = lp_TensorEngine_TensorEngine_Rules_Protocol_answer(v_head_2858_, v_fields_2860_);
lean_dec(v_fields_2860_);
lean_dec(v_head_2858_);
if (lean_obj_tag(v___x_2861_) == 0)
{
lean_object* v_a_2862_; lean_object* v___x_2863_; lean_object* v___x_2864_; 
v_a_2862_ = lean_ctor_get(v___x_2861_, 0);
lean_inc(v_a_2862_);
lean_dec_ref_known(v___x_2861_, 1);
v___x_2863_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Protocol_runRule___closed__1));
v___x_2864_ = lean_string_append(v___x_2863_, v_a_2862_);
lean_dec(v_a_2862_);
return v___x_2864_;
}
else
{
lean_object* v_a_2865_; 
v_a_2865_ = lean_ctor_get(v___x_2861_, 0);
lean_inc(v_a_2865_);
lean_dec_ref_known(v___x_2861_, 1);
return v_a_2865_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Protocol_evalLine___boxed(lean_object* v_line_2866_){
_start:
{
lean_object* v_res_2867_; 
v_res_2867_ = lp_TensorEngine_TensorEngine_Rules_Protocol_evalLine(v_line_2866_);
lean_dec_ref(v_line_2866_);
return v_res_2867_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_AttnHeadDim(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Backward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_ExamplesMore(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_PreNormStack(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Sweep(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Rules_Protocol(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Rules_AttnHeadDim(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Backward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_ExamplesMore(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_PreNormStack(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Sweep(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
