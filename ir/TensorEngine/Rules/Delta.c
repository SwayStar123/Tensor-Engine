// Lean compiler output
// Module: TensorEngine.Rules.Delta
// Imports: public import Init public meta import Init public import TensorEngine.Rules.Claims.BlockSoftmaxDerivative public import TensorEngine.Rules.Claims.BlockSoftmaxWeights public import TensorEngine.Rules.Claims.DeltaRuleStateBound public import TensorEngine.Rules.Claims.DeltaRuleUnroll public import TensorEngine.Rules.Claims.DepthmixSpreadWeights public import TensorEngine.Rules.Claims.DepthmixUniformWeights public import TensorEngine.Rules.Claims.ColumnSubstochasticTransport public import TensorEngine.Rules.Claims.DropoutForward public import TensorEngine.Rules.Claims.DropoutNoise public import TensorEngine.Rules.Claims.FixedSumAnnihilation public import TensorEngine.Rules.Claims.HyperStreamDeviation public import TensorEngine.Rules.Claims.RouteWeightChange public import TensorEngine.Rules.Claims.ShortconvWindow public import TensorEngine.Rules.Claims.SinkSoftmaxNormalisation public import TensorEngine.Rules.Claims.SinkhornStepDerivative public import TensorEngine.Rules.Gen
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
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_HYPER__STREAM__DEVIATION;
lean_object* lp_TensorEngine_TensorEngine_Rules_Claim_exponent(lean_object*, lean_object*, lean_object*);
lean_object* l_List_appendTR___redArg(lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_FIXED__SUM__ANNIHILATION;
lean_object* l_List_reverse___redArg(lean_object*);
uint8_t lean_string_dec_eq(lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_BLOCK__SOFTMAX__DERIVATIVE;
lean_object* lp_TensorEngine_TensorEngine_Rules_slot___redArg(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__UNROLL;
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_add(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_productDelta(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_productDelta_spec__0(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_sumOpt(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_keep(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_deltaRules(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_RuleSet_runDelta(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_bounded(lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_SINK__SOFTMAX__NORMALISATION;
lean_object* lp_TensorEngine_TensorEngine_Rules_nth___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_SHORTCONV__WINDOW;
lean_object* lean_mk_empty_array_with_capacity(lean_object*);
lean_object* lp_TensorEngine_List_filterMapTR_go___at___00TensorEngine_Rules_keep_spec__0(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_dropoutNoiseChannel(lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DROPOUT__NOISE;
lean_object* lp_TensorEngine_TensorEngine_Rules_need___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_opDepthCoherencePolicy(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_sumGains(lean_object*, lean_object*, lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_COLUMN__SUBSTOCHASTIC__TRANSPORT;
lean_object* lp_TensorEngine_TensorEngine_Rules_alignedGain(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_memoryGain(lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__STATE__BOUND;
lean_object* lp_TensorEngine_TensorEngine_Rules_ctxFactor(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_shareOf(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_depthReadLogitChanges(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_requireLe(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DEPTHMIX__SPREAD__WEIGHTS;
lean_object* l_List_get_x3fInternal___redArg(lean_object*, lean_object*);
lean_object* lean_string_append(lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_SINKHORN__STEP__DERIVATIVE;
lean_object* lp_TensorEngine_TensorEngine_Rules_routeWeights(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ROUTE__WEIGHT__CHANGE;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DEPTHMIX__UNIFORM__WEIGHTS;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_BLOCK__SOFTMAX__WEIGHTS;
lean_object* lp_TensorEngine_TensorEngine_Rules_averagedProductDelta(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_noiseChannels;
uint8_t lp_TensorEngine_List_elem___at___00TensorEngine_Rules_opDepthCoherencePolicy_spec__0(lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DROPOUT__FORWARD;
lean_object* lp_TensorEngine_TensorEngine_Rules_concat(lean_object*, lean_object*, lean_object*);
lean_object* l_List_lengthTR___redArg(lean_object*);
lean_object* l_List_drop___redArg(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__0___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "change"};
static const lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__0___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__0___redArg___closed__0_value;
static const lean_string_object lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__0___redArg___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "deviation"};
static const lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__0___redArg___closed__1 = (const lean_object*)&lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__0___redArg___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__0___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__0___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__1___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "eps"};
static const lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__1___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__1___redArg___closed__0_value;
static const lean_string_object lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__1___redArg___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "mean"};
static const lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__1___redArg___closed__1 = (const lean_object*)&lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__1___redArg___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__1___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__1___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_hyperMixed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_hyperMixed___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__5___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "dl"};
static const lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__5___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__5___redArg___closed__0_value;
static const lean_string_object lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__5___redArg___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "weight"};
static const lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__5___redArg___closed__1 = (const lean_object*)&lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__5___redArg___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__5___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__5___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__1___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__1___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__0___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__0___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_delta_spec__9(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_List_filterTR_loop___at___00TensorEngine_Rules_delta_spec__2___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "delta_rule"};
static const lean_object* lp_TensorEngine_List_filterTR_loop___at___00TensorEngine_Rules_delta_spec__2___closed__0 = (const lean_object*)&lp_TensorEngine_List_filterTR_loop___at___00TensorEngine_Rules_delta_spec__2___closed__0_value;
static const lean_string_object lp_TensorEngine_List_filterTR_loop___at___00TensorEngine_Rules_delta_spec__2___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "sinkhorn"};
static const lean_object* lp_TensorEngine_List_filterTR_loop___at___00TensorEngine_Rules_delta_spec__2___closed__1 = (const lean_object*)&lp_TensorEngine_List_filterTR_loop___at___00TensorEngine_Rules_delta_spec__2___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_List_filterTR_loop___at___00TensorEngine_Rules_delta_spec__2(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_filterTR_loop___at___00TensorEngine_Rules_delta_spec__2___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__3_spec__3___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__3_spec__3___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__3___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__3___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__4___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__4___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__8___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "v"};
static const lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__8___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__8___redArg___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__8___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__8___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_delta_spec__6(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__7___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__7___redArg___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "keys"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "xs[0]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "dxs[0]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "sigma"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "taps"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__4_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "x"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "grown taps"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__6_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "tap update"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__7_value;
static const lean_array_object lp_TensorEngine_TensorEngine_Rules_delta___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_array_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 246}, .m_size = 0, .m_capacity = 0, .m_data = {}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__8_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "ratio"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__9_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "attrs[depth]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__10_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 16, .m_capacity = 16, .m_length = 15, .m_data = "attrs[key_size]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__11_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "attrs[memory]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__12_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "key_sum"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__13_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "memory_sum"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__14_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "memory"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__15_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "write"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__16 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__16_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "state"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__17_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "decay"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__18_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "attrs[top]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__19 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__19_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "xs[1]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__20 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__20_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "random taps"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__21 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__21_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "built change"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__22 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__22_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "concat"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__23 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__23_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "contract"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__24 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__24_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "attend"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__25 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__25_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "dropout"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__26 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__26_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "depth_stack"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__27 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__27_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__28_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "pool"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__28 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__28_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "depth_push"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__29 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__29_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__30_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "depth_read"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__30 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__30_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__31_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "mix"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__31 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__31_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__32_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "shortconv"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__32 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__32_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__33_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "sink_softmax"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__33 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__33_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__34_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "route"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__34 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__34_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__35_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "hyper_residual"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__35 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__35_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 21, .m_capacity = 21, .m_length = 20, .m_data = "NotImplementedError "};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__36 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__36_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__37_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "stream"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__37 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__37_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__38_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "branch"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__38 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__38_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__39_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "d_stream"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__39 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__39_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__40_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "d_mixing"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__40 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__40_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__41_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "d_write"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__41 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__41_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__42_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "d_branch"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__42 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__42_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__43_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 19, .m_capacity = 19, .m_length = 18, .m_data = "attrs[stream_size]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__43 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__43_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__44_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "q"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__44 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__44_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__45_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "k"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__45 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__45_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__46_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "beta"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__46 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__46_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__47_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 17, .m_capacity = 17, .m_length = 16, .m_data = "attrs[rows].size"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__47 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__47_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__48_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "size"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__48 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__48_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__49_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "dxs[1]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__49 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__49_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__50_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "dscore"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__50 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__50_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__51_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "normalizer"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__51 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__51_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__52_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "dweight"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__52 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__52_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__53_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "attrs[keys]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__53 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__53_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__54_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "op.param"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__54 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__54_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__55_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 19, .m_capacity = 19, .m_length = 18, .m_data = "attrs[kernel].size"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__55 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__55_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__56_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "aligned"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__56 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__56_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__57_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "attrs[over]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__57 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__57_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__58_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 26, .m_capacity = 26, .m_length = 25, .m_data = "the depth stack's sources"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__58 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__58_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__59_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "sources"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__59 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__59_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_delta___closed__60_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 18, .m_capacity = 18, .m_length = 17, .m_data = "attrs[block].size"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_delta___closed__60 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_delta___closed__60_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_delta(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__0(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__0___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__3___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__4(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__4___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__5(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__5___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__7(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__7___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__8(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__8___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__3_spec__3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__3_spec__3___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_deltaChannels_spec__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_filterTR_loop___at___00TensorEngine_Rules_deltaChannels_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_filterTR_loop___at___00TensorEngine_Rules_deltaChannels_spec__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_deltaChannels___lam__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_deltaChannels___lam__0___boxed(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_deltaChannels___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "shared"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_deltaChannels___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_deltaChannels___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_deltaChannels___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "local"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_deltaChannels___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_deltaChannels___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_deltaChannels___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "prop"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_deltaChannels___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_deltaChannels___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_deltaChannels(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__0___redArg(lean_object* v_val_3_, lean_object* v_as_x27_4_, lean_object* v_b_5_, lean_object* v___y_6_){
_start:
{
if (lean_obj_tag(v_as_x27_4_) == 0)
{
lean_object* v___x_7_; lean_object* v___x_8_; 
lean_dec(v_val_3_);
v___x_7_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_7_, 0, v_b_5_);
lean_ctor_set(v___x_7_, 1, v___y_6_);
v___x_8_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_8_, 0, v___x_7_);
return v___x_8_;
}
else
{
lean_object* v_head_9_; lean_object* v_tail_10_; lean_object* v___x_11_; lean_object* v___x_12_; lean_object* v___x_13_; lean_object* v___x_14_; lean_object* v___x_15_; lean_object* v___x_16_; lean_object* v___x_17_; lean_object* v___x_18_; lean_object* v___x_19_; 
v_head_9_ = lean_ctor_get(v_as_x27_4_, 0);
v_tail_10_ = lean_ctor_get(v_as_x27_4_, 1);
v___x_11_ = lp_TensorEngine_TensorEngine_Rules_Claims_FIXED__SUM__ANNIHILATION;
v___x_12_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__0___redArg___closed__0));
lean_inc(v_val_3_);
v___x_13_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_13_, 0, v___x_12_);
lean_ctor_set(v___x_13_, 1, v_val_3_);
v___x_14_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__0___redArg___closed__1));
lean_inc(v_head_9_);
v___x_15_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_15_, 0, v___x_14_);
lean_ctor_set(v___x_15_, 1, v_head_9_);
v___x_16_ = lean_box(0);
v___x_17_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_17_, 0, v___x_15_);
lean_ctor_set(v___x_17_, 1, v___x_16_);
v___x_18_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_18_, 0, v___x_13_);
lean_ctor_set(v___x_18_, 1, v___x_17_);
v___x_19_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_11_, v___x_18_, v___y_6_);
lean_dec_ref_known(v___x_18_, 2);
if (lean_obj_tag(v___x_19_) == 0)
{
lean_dec(v_b_5_);
lean_dec(v_val_3_);
return v___x_19_;
}
else
{
lean_object* v_a_20_; lean_object* v_fst_21_; lean_object* v_snd_22_; lean_object* v___x_23_; 
v_a_20_ = lean_ctor_get(v___x_19_, 0);
lean_inc(v_a_20_);
lean_dec_ref_known(v___x_19_, 1);
v_fst_21_ = lean_ctor_get(v_a_20_, 0);
lean_inc(v_fst_21_);
v_snd_22_ = lean_ctor_get(v_a_20_, 1);
lean_inc(v_snd_22_);
lean_dec(v_a_20_);
v___x_23_ = l_List_appendTR___redArg(v_b_5_, v_fst_21_);
v_as_x27_4_ = v_tail_10_;
v_b_5_ = v___x_23_;
v___y_6_ = v_snd_22_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__0___redArg___boxed(lean_object* v_val_25_, lean_object* v_as_x27_26_, lean_object* v_b_27_, lean_object* v___y_28_){
_start:
{
lean_object* v_res_29_; 
v_res_29_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__0___redArg(v_val_25_, v_as_x27_26_, v_b_27_, v___y_28_);
lean_dec(v_as_x27_26_);
return v_res_29_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__1___redArg(lean_object* v_val_32_, lean_object* v_val_33_, lean_object* v_as_x27_34_, lean_object* v_b_35_, lean_object* v___y_36_){
_start:
{
if (lean_obj_tag(v_as_x27_34_) == 0)
{
lean_object* v___x_37_; lean_object* v___x_38_; 
lean_dec(v_val_33_);
lean_dec(v_val_32_);
v___x_37_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_37_, 0, v_b_35_);
lean_ctor_set(v___x_37_, 1, v___y_36_);
v___x_38_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_38_, 0, v___x_37_);
return v___x_38_;
}
else
{
lean_object* v_head_39_; lean_object* v_tail_40_; lean_object* v___x_41_; lean_object* v___x_42_; lean_object* v___x_43_; lean_object* v___x_44_; lean_object* v___x_45_; lean_object* v___x_46_; lean_object* v___x_47_; lean_object* v___x_48_; lean_object* v___x_49_; lean_object* v___x_50_; lean_object* v___x_51_; lean_object* v___x_52_; 
v_head_39_ = lean_ctor_get(v_as_x27_34_, 0);
v_tail_40_ = lean_ctor_get(v_as_x27_34_, 1);
v___x_41_ = lp_TensorEngine_TensorEngine_Rules_Claims_HYPER__STREAM__DEVIATION;
v___x_42_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__1___redArg___closed__0));
lean_inc(v_val_32_);
v___x_43_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_43_, 0, v___x_42_);
lean_ctor_set(v___x_43_, 1, v_val_32_);
v___x_44_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__0___redArg___closed__0));
lean_inc(v_val_33_);
v___x_45_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_45_, 0, v___x_44_);
lean_ctor_set(v___x_45_, 1, v_val_33_);
v___x_46_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__1___redArg___closed__1));
lean_inc(v_head_39_);
v___x_47_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_47_, 0, v___x_46_);
lean_ctor_set(v___x_47_, 1, v_head_39_);
v___x_48_ = lean_box(0);
v___x_49_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_49_, 0, v___x_47_);
lean_ctor_set(v___x_49_, 1, v___x_48_);
v___x_50_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_50_, 0, v___x_45_);
lean_ctor_set(v___x_50_, 1, v___x_49_);
v___x_51_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_51_, 0, v___x_43_);
lean_ctor_set(v___x_51_, 1, v___x_50_);
v___x_52_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_41_, v___x_51_, v___y_36_);
lean_dec_ref_known(v___x_51_, 2);
if (lean_obj_tag(v___x_52_) == 0)
{
lean_dec(v_b_35_);
lean_dec(v_val_33_);
lean_dec(v_val_32_);
return v___x_52_;
}
else
{
lean_object* v_a_53_; lean_object* v_fst_54_; lean_object* v_snd_55_; lean_object* v___x_56_; 
v_a_53_ = lean_ctor_get(v___x_52_, 0);
lean_inc(v_a_53_);
lean_dec_ref_known(v___x_52_, 1);
v_fst_54_ = lean_ctor_get(v_a_53_, 0);
lean_inc(v_fst_54_);
v_snd_55_ = lean_ctor_get(v_a_53_, 1);
lean_inc(v_snd_55_);
lean_dec(v_a_53_);
v___x_56_ = l_List_appendTR___redArg(v_b_35_, v_fst_54_);
v_as_x27_34_ = v_tail_40_;
v_b_35_ = v___x_56_;
v___y_36_ = v_snd_55_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__1___redArg___boxed(lean_object* v_val_58_, lean_object* v_val_59_, lean_object* v_as_x27_60_, lean_object* v_b_61_, lean_object* v___y_62_){
_start:
{
lean_object* v_res_63_; 
v_res_63_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__1___redArg(v_val_58_, v_val_59_, v_as_x27_60_, v_b_61_, v___y_62_);
lean_dec(v_as_x27_60_);
return v_res_63_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_hyperMixed(lean_object* v_op_64_, lean_object* v_dMixing_65_, lean_object* v_deviations_66_, lean_object* v_means_67_, lean_object* v_sources_68_, lean_object* v_a_69_){
_start:
{
lean_object* v_out_71_; lean_object* v___y_72_; 
if (lean_obj_tag(v_dMixing_65_) == 1)
{
lean_object* v_val_77_; lean_object* v_out_78_; lean_object* v___x_79_; 
v_val_77_ = lean_ctor_get(v_dMixing_65_, 0);
lean_inc_n(v_val_77_, 2);
lean_dec_ref_known(v_dMixing_65_, 1);
v_out_78_ = lean_box(0);
v___x_79_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__0___redArg(v_val_77_, v_deviations_66_, v_out_78_, v_a_69_);
if (lean_obj_tag(v___x_79_) == 0)
{
lean_dec(v_val_77_);
lean_dec(v_sources_68_);
lean_dec_ref(v_op_64_);
return v___x_79_;
}
else
{
lean_object* v_a_80_; lean_object* v_defect_81_; 
v_a_80_ = lean_ctor_get(v___x_79_, 0);
lean_inc(v_a_80_);
lean_dec_ref_known(v___x_79_, 1);
v_defect_81_ = lean_ctor_get(v_op_64_, 36);
lean_inc(v_defect_81_);
lean_dec_ref(v_op_64_);
if (lean_obj_tag(v_defect_81_) == 1)
{
lean_object* v_fst_82_; lean_object* v_snd_83_; lean_object* v_val_84_; lean_object* v___x_85_; 
v_fst_82_ = lean_ctor_get(v_a_80_, 0);
lean_inc(v_fst_82_);
v_snd_83_ = lean_ctor_get(v_a_80_, 1);
lean_inc(v_snd_83_);
lean_dec(v_a_80_);
v_val_84_ = lean_ctor_get(v_defect_81_, 0);
lean_inc(v_val_84_);
lean_dec_ref_known(v_defect_81_, 1);
v___x_85_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__1___redArg(v_val_84_, v_val_77_, v_means_67_, v_fst_82_, v_snd_83_);
if (lean_obj_tag(v___x_85_) == 0)
{
lean_dec(v_sources_68_);
return v___x_85_;
}
else
{
lean_object* v_a_86_; lean_object* v_fst_87_; lean_object* v_snd_88_; 
v_a_86_ = lean_ctor_get(v___x_85_, 0);
lean_inc(v_a_86_);
lean_dec_ref_known(v___x_85_, 1);
v_fst_87_ = lean_ctor_get(v_a_86_, 0);
lean_inc(v_fst_87_);
v_snd_88_ = lean_ctor_get(v_a_86_, 1);
lean_inc(v_snd_88_);
lean_dec(v_a_86_);
v_out_71_ = v_fst_87_;
v___y_72_ = v_snd_88_;
goto v___jp_70_;
}
}
else
{
lean_object* v_fst_89_; lean_object* v_snd_90_; 
lean_dec(v_defect_81_);
lean_dec(v_val_77_);
v_fst_89_ = lean_ctor_get(v_a_80_, 0);
lean_inc(v_fst_89_);
v_snd_90_ = lean_ctor_get(v_a_80_, 1);
lean_inc(v_snd_90_);
lean_dec(v_a_80_);
v_out_71_ = v_fst_89_;
v___y_72_ = v_snd_90_;
goto v___jp_70_;
}
}
}
else
{
lean_object* v___x_91_; lean_object* v___x_92_; lean_object* v___x_93_; 
lean_dec(v_sources_68_);
lean_dec(v_dMixing_65_);
lean_dec_ref(v_op_64_);
v___x_91_ = lean_box(0);
v___x_92_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_92_, 0, v___x_91_);
lean_ctor_set(v___x_92_, 1, v_a_69_);
v___x_93_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_93_, 0, v___x_92_);
return v___x_93_;
}
v___jp_70_:
{
lean_object* v___x_73_; lean_object* v___x_74_; lean_object* v___x_75_; lean_object* v___x_76_; 
v___x_73_ = lean_box(0);
v___x_74_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_productDelta_spec__0(v_sources_68_, v_out_71_, v___x_73_);
v___x_75_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_75_, 0, v___x_74_);
lean_ctor_set(v___x_75_, 1, v___y_72_);
v___x_76_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_76_, 0, v___x_75_);
return v___x_76_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_hyperMixed___boxed(lean_object* v_op_94_, lean_object* v_dMixing_95_, lean_object* v_deviations_96_, lean_object* v_means_97_, lean_object* v_sources_98_, lean_object* v_a_99_){
_start:
{
lean_object* v_res_100_; 
v_res_100_ = lp_TensorEngine_TensorEngine_Rules_hyperMixed(v_op_94_, v_dMixing_95_, v_deviations_96_, v_means_97_, v_sources_98_, v_a_99_);
lean_dec(v_means_97_);
lean_dec(v_deviations_96_);
return v_res_100_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__0(lean_object* v_val_101_, lean_object* v_as_102_, lean_object* v_as_x27_103_, lean_object* v_b_104_, lean_object* v_a_105_, lean_object* v___y_106_){
_start:
{
lean_object* v___x_107_; 
v___x_107_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__0___redArg(v_val_101_, v_as_x27_103_, v_b_104_, v___y_106_);
return v___x_107_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__0___boxed(lean_object* v_val_108_, lean_object* v_as_109_, lean_object* v_as_x27_110_, lean_object* v_b_111_, lean_object* v_a_112_, lean_object* v___y_113_){
_start:
{
lean_object* v_res_114_; 
v_res_114_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__0(v_val_108_, v_as_109_, v_as_x27_110_, v_b_111_, v_a_112_, v___y_113_);
lean_dec(v_as_x27_110_);
lean_dec(v_as_109_);
return v_res_114_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__1(lean_object* v_val_115_, lean_object* v_val_116_, lean_object* v_as_117_, lean_object* v_as_x27_118_, lean_object* v_b_119_, lean_object* v_a_120_, lean_object* v___y_121_){
_start:
{
lean_object* v___x_122_; 
v___x_122_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__1___redArg(v_val_115_, v_val_116_, v_as_x27_118_, v_b_119_, v___y_121_);
return v___x_122_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__1___boxed(lean_object* v_val_123_, lean_object* v_val_124_, lean_object* v_as_125_, lean_object* v_as_x27_126_, lean_object* v_b_127_, lean_object* v_a_128_, lean_object* v___y_129_){
_start:
{
lean_object* v_res_130_; 
v_res_130_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__1(v_val_123_, v_val_124_, v_as_125_, v_as_x27_126_, v_b_127_, v_a_128_, v___y_129_);
lean_dec(v_as_x27_126_);
lean_dec(v_as_125_);
return v_res_130_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__5___redArg(lean_object* v___x_133_, lean_object* v_a_134_, lean_object* v_fst_135_, lean_object* v_fst_136_, lean_object* v_xs_137_, lean_object* v_as_x27_138_, lean_object* v_b_139_, lean_object* v___y_140_){
_start:
{
if (lean_obj_tag(v_as_x27_138_) == 0)
{
lean_object* v___x_141_; lean_object* v___x_142_; 
lean_dec(v_fst_136_);
lean_dec(v_fst_135_);
lean_dec_ref(v_a_134_);
lean_dec(v___x_133_);
v___x_141_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_141_, 0, v_b_139_);
lean_ctor_set(v___x_141_, 1, v___y_140_);
v___x_142_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_142_, 0, v___x_141_);
return v___x_142_;
}
else
{
lean_object* v_head_143_; lean_object* v_tail_144_; lean_object* v___x_145_; lean_object* v___x_146_; lean_object* v_a_147_; lean_object* v_snd_148_; lean_object* v___x_150_; uint8_t v_isShared_151_; uint8_t v_isSharedCheck_213_; 
v_head_143_ = lean_ctor_get(v_as_x27_138_, 0);
v_tail_144_ = lean_ctor_get(v_as_x27_138_, 1);
v___x_145_ = lean_box(0);
lean_inc(v_head_143_);
v___x_146_ = lp_TensorEngine_TensorEngine_Rules_requireLe(v_head_143_, v___x_145_, v___y_140_);
v_a_147_ = lean_ctor_get(v___x_146_, 0);
lean_inc(v_a_147_);
lean_dec_ref(v___x_146_);
v_snd_148_ = lean_ctor_get(v_a_147_, 1);
v_isSharedCheck_213_ = !lean_is_exclusive(v_a_147_);
if (v_isSharedCheck_213_ == 0)
{
lean_object* v_unused_214_; 
v_unused_214_ = lean_ctor_get(v_a_147_, 0);
lean_dec(v_unused_214_);
v___x_150_ = v_a_147_;
v_isShared_151_ = v_isSharedCheck_213_;
goto v_resetjp_149_;
}
else
{
lean_inc(v_snd_148_);
lean_dec(v_a_147_);
v___x_150_ = lean_box(0);
v_isShared_151_ = v_isSharedCheck_213_;
goto v_resetjp_149_;
}
v_resetjp_149_:
{
lean_object* v___x_152_; lean_object* v___x_153_; lean_object* v___x_155_; 
v___x_152_ = lp_TensorEngine_TensorEngine_Rules_Claims_DEPTHMIX__SPREAD__WEIGHTS;
v___x_153_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__5___redArg___closed__0));
lean_inc(v_head_143_);
if (v_isShared_151_ == 0)
{
lean_ctor_set(v___x_150_, 1, v_head_143_);
lean_ctor_set(v___x_150_, 0, v___x_153_);
v___x_155_ = v___x_150_;
goto v_reusejp_154_;
}
else
{
lean_object* v_reuseFailAlloc_212_; 
v_reuseFailAlloc_212_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_212_, 0, v___x_153_);
lean_ctor_set(v_reuseFailAlloc_212_, 1, v_head_143_);
v___x_155_ = v_reuseFailAlloc_212_;
goto v_reusejp_154_;
}
v_reusejp_154_:
{
lean_object* v___x_156_; lean_object* v___x_157_; 
lean_inc(v___x_133_);
v___x_156_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_156_, 0, v___x_155_);
lean_ctor_set(v___x_156_, 1, v___x_133_);
v___x_157_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_152_, v___x_156_, v_snd_148_);
lean_dec_ref_known(v___x_156_, 2);
if (lean_obj_tag(v___x_157_) == 0)
{
lean_dec(v_b_139_);
lean_dec(v_fst_136_);
lean_dec(v_fst_135_);
lean_dec_ref(v_a_134_);
lean_dec(v___x_133_);
return v___x_157_;
}
else
{
lean_object* v_a_158_; lean_object* v_fst_159_; lean_object* v_snd_160_; lean_object* v___x_161_; lean_object* v___x_162_; lean_object* v___x_163_; 
v_a_158_ = lean_ctor_get(v___x_157_, 0);
lean_inc(v_a_158_);
lean_dec_ref_known(v___x_157_, 1);
v_fst_159_ = lean_ctor_get(v_a_158_, 0);
lean_inc(v_fst_159_);
v_snd_160_ = lean_ctor_get(v_a_158_, 1);
lean_inc(v_snd_160_);
lean_dec(v_a_158_);
v___x_161_ = lean_unsigned_to_nat(0u);
v___x_162_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__5___redArg___closed__1));
v___x_163_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_fst_159_, v___x_161_, v___x_162_, v_snd_160_);
lean_dec(v_fst_159_);
if (lean_obj_tag(v___x_163_) == 0)
{
lean_object* v_a_164_; lean_object* v___x_166_; uint8_t v_isShared_167_; uint8_t v_isSharedCheck_171_; 
lean_dec(v_b_139_);
lean_dec(v_fst_136_);
lean_dec(v_fst_135_);
lean_dec_ref(v_a_134_);
lean_dec(v___x_133_);
v_a_164_ = lean_ctor_get(v___x_163_, 0);
v_isSharedCheck_171_ = !lean_is_exclusive(v___x_163_);
if (v_isSharedCheck_171_ == 0)
{
v___x_166_ = v___x_163_;
v_isShared_167_ = v_isSharedCheck_171_;
goto v_resetjp_165_;
}
else
{
lean_inc(v_a_164_);
lean_dec(v___x_163_);
v___x_166_ = lean_box(0);
v_isShared_167_ = v_isSharedCheck_171_;
goto v_resetjp_165_;
}
v_resetjp_165_:
{
lean_object* v___x_169_; 
if (v_isShared_167_ == 0)
{
v___x_169_ = v___x_166_;
goto v_reusejp_168_;
}
else
{
lean_object* v_reuseFailAlloc_170_; 
v_reuseFailAlloc_170_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_170_, 0, v_a_164_);
v___x_169_ = v_reuseFailAlloc_170_;
goto v_reusejp_168_;
}
v_reusejp_168_:
{
return v___x_169_;
}
}
}
else
{
lean_object* v_a_172_; lean_object* v_fst_173_; lean_object* v_snd_174_; lean_object* v___x_176_; uint8_t v_isShared_177_; uint8_t v_isSharedCheck_211_; 
v_a_172_ = lean_ctor_get(v___x_163_, 0);
lean_inc(v_a_172_);
lean_dec_ref_known(v___x_163_, 1);
v_fst_173_ = lean_ctor_get(v_a_172_, 0);
v_snd_174_ = lean_ctor_get(v_a_172_, 1);
v_isSharedCheck_211_ = !lean_is_exclusive(v_a_172_);
if (v_isSharedCheck_211_ == 0)
{
v___x_176_ = v_a_172_;
v_isShared_177_ = v_isSharedCheck_211_;
goto v_resetjp_175_;
}
else
{
lean_inc(v_snd_174_);
lean_inc(v_fst_173_);
lean_dec(v_a_172_);
v___x_176_ = lean_box(0);
v_isShared_177_ = v_isSharedCheck_211_;
goto v_resetjp_175_;
}
v_resetjp_175_:
{
lean_object* v_activationAlignment_178_; lean_object* v___x_179_; 
v_activationAlignment_178_ = lean_ctor_get(v_a_134_, 3);
lean_inc_ref(v_activationAlignment_178_);
lean_inc(v_fst_135_);
v___x_179_ = lp_TensorEngine_TensorEngine_Rules_alignedGain(v_fst_135_, v_activationAlignment_178_, v_snd_174_);
if (lean_obj_tag(v___x_179_) == 0)
{
lean_object* v_a_180_; lean_object* v___x_182_; uint8_t v_isShared_183_; uint8_t v_isSharedCheck_187_; 
lean_del_object(v___x_176_);
lean_dec(v_fst_173_);
lean_dec(v_b_139_);
lean_dec(v_fst_136_);
lean_dec(v_fst_135_);
lean_dec_ref(v_a_134_);
lean_dec(v___x_133_);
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
lean_object* v_a_188_; lean_object* v_fst_189_; lean_object* v_snd_190_; lean_object* v___x_192_; uint8_t v_isShared_193_; uint8_t v_isSharedCheck_210_; 
v_a_188_ = lean_ctor_get(v___x_179_, 0);
lean_inc(v_a_188_);
lean_dec_ref_known(v___x_179_, 1);
v_fst_189_ = lean_ctor_get(v_a_188_, 0);
v_snd_190_ = lean_ctor_get(v_a_188_, 1);
v_isSharedCheck_210_ = !lean_is_exclusive(v_a_188_);
if (v_isSharedCheck_210_ == 0)
{
v___x_192_ = v_a_188_;
v_isShared_193_ = v_isSharedCheck_210_;
goto v_resetjp_191_;
}
else
{
lean_inc(v_snd_190_);
lean_inc(v_fst_189_);
lean_dec(v_a_188_);
v___x_192_ = lean_box(0);
v_isShared_193_ = v_isSharedCheck_210_;
goto v_resetjp_191_;
}
v_resetjp_191_:
{
lean_object* v___x_194_; lean_object* v___x_195_; lean_object* v___x_196_; lean_object* v___x_198_; 
v___x_194_ = lean_unsigned_to_nat(1u);
lean_inc(v_fst_136_);
lean_inc(v_fst_173_);
v___x_195_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_fst_173_, v_fst_136_);
v___x_196_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v___x_195_, v_fst_189_);
if (v_isShared_193_ == 0)
{
lean_ctor_set_tag(v___x_192_, 1);
lean_ctor_set(v___x_192_, 1, v___x_145_);
lean_ctor_set(v___x_192_, 0, v___x_196_);
v___x_198_ = v___x_192_;
goto v_reusejp_197_;
}
else
{
lean_object* v_reuseFailAlloc_209_; 
v_reuseFailAlloc_209_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_209_, 0, v___x_196_);
lean_ctor_set(v_reuseFailAlloc_209_, 1, v___x_145_);
v___x_198_ = v_reuseFailAlloc_209_;
goto v_reusejp_197_;
}
v_reusejp_197_:
{
lean_object* v___x_199_; lean_object* v___x_200_; 
v___x_199_ = l_List_appendTR___redArg(v_b_139_, v___x_198_);
v___x_200_ = l_List_get_x3fInternal___redArg(v_xs_137_, v___x_194_);
if (lean_obj_tag(v___x_200_) == 1)
{
lean_object* v_val_201_; lean_object* v___x_202_; lean_object* v___x_204_; 
v_val_201_ = lean_ctor_get(v___x_200_, 0);
lean_inc(v_val_201_);
lean_dec_ref_known(v___x_200_, 1);
v___x_202_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_fst_173_, v_val_201_);
if (v_isShared_177_ == 0)
{
lean_ctor_set_tag(v___x_176_, 1);
lean_ctor_set(v___x_176_, 1, v___x_145_);
lean_ctor_set(v___x_176_, 0, v___x_202_);
v___x_204_ = v___x_176_;
goto v_reusejp_203_;
}
else
{
lean_object* v_reuseFailAlloc_207_; 
v_reuseFailAlloc_207_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_207_, 0, v___x_202_);
lean_ctor_set(v_reuseFailAlloc_207_, 1, v___x_145_);
v___x_204_ = v_reuseFailAlloc_207_;
goto v_reusejp_203_;
}
v_reusejp_203_:
{
lean_object* v___x_205_; 
v___x_205_ = l_List_appendTR___redArg(v___x_199_, v___x_204_);
v_as_x27_138_ = v_tail_144_;
v_b_139_ = v___x_205_;
v___y_140_ = v_snd_190_;
goto _start;
}
}
else
{
lean_dec(v___x_200_);
lean_del_object(v___x_176_);
lean_dec(v_fst_173_);
v_as_x27_138_ = v_tail_144_;
v_b_139_ = v___x_199_;
v___y_140_ = v_snd_190_;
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
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__5___redArg___boxed(lean_object* v___x_215_, lean_object* v_a_216_, lean_object* v_fst_217_, lean_object* v_fst_218_, lean_object* v_xs_219_, lean_object* v_as_x27_220_, lean_object* v_b_221_, lean_object* v___y_222_){
_start:
{
lean_object* v_res_223_; 
v_res_223_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__5___redArg(v___x_215_, v_a_216_, v_fst_217_, v_fst_218_, v_xs_219_, v_as_x27_220_, v_b_221_, v___y_222_);
lean_dec(v_as_x27_220_);
lean_dec(v_xs_219_);
return v_res_223_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__1___redArg(lean_object* v_fst_224_, lean_object* v_as_x27_225_, lean_object* v_b_226_, lean_object* v___y_227_){
_start:
{
if (lean_obj_tag(v_as_x27_225_) == 0)
{
lean_object* v___x_228_; lean_object* v___x_229_; 
lean_dec(v_fst_224_);
v___x_228_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_228_, 0, v_b_226_);
lean_ctor_set(v___x_228_, 1, v___y_227_);
v___x_229_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_229_, 0, v___x_228_);
return v___x_229_;
}
else
{
lean_object* v_head_230_; lean_object* v_tail_231_; lean_object* v___x_232_; lean_object* v___x_233_; lean_object* v___x_234_; 
v_head_230_ = lean_ctor_get(v_as_x27_225_, 0);
v_tail_231_ = lean_ctor_get(v_as_x27_225_, 1);
v___x_232_ = lean_box(0);
lean_inc(v_fst_224_);
lean_inc(v_head_230_);
v___x_233_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_productDelta_spec__0(v_head_230_, v_fst_224_, v___x_232_);
v___x_234_ = l_List_appendTR___redArg(v_b_226_, v___x_233_);
v_as_x27_225_ = v_tail_231_;
v_b_226_ = v___x_234_;
goto _start;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__1___redArg___boxed(lean_object* v_fst_236_, lean_object* v_as_x27_237_, lean_object* v_b_238_, lean_object* v___y_239_){
_start:
{
lean_object* v_res_240_; 
v_res_240_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__1___redArg(v_fst_236_, v_as_x27_237_, v_b_238_, v___y_239_);
lean_dec(v_as_x27_237_);
return v_res_240_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__0___redArg(lean_object* v_fst_241_, lean_object* v_fst_242_, lean_object* v_fst_243_, lean_object* v_fst_244_, lean_object* v_fst_245_, lean_object* v_as_x27_246_, lean_object* v_b_247_, lean_object* v___y_248_){
_start:
{
if (lean_obj_tag(v_as_x27_246_) == 0)
{
lean_object* v___x_249_; lean_object* v___x_250_; 
lean_dec(v_fst_245_);
lean_dec(v_fst_244_);
lean_dec(v_fst_243_);
lean_dec(v_fst_242_);
lean_dec(v_fst_241_);
v___x_249_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_249_, 0, v_b_247_);
lean_ctor_set(v___x_249_, 1, v___y_248_);
v___x_250_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_250_, 0, v___x_249_);
return v___x_250_;
}
else
{
lean_object* v_head_251_; lean_object* v_tail_252_; lean_object* v___x_253_; lean_object* v___x_254_; lean_object* v___x_255_; lean_object* v___x_256_; 
v_head_251_ = lean_ctor_get(v_as_x27_246_, 0);
v_tail_252_ = lean_ctor_get(v_as_x27_246_, 1);
lean_inc(v_fst_241_);
v___x_253_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_253_, 0, v_fst_241_);
lean_inc(v_fst_242_);
v___x_254_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_254_, 0, v_fst_242_);
lean_inc(v_head_251_);
lean_inc(v_fst_243_);
v___x_255_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_fst_243_, v_head_251_);
lean_inc(v_fst_245_);
lean_inc(v_fst_244_);
v___x_256_ = lp_TensorEngine_TensorEngine_Rules_productDelta(v___x_253_, v_fst_244_, v___x_254_, v_fst_245_, v___x_255_, v___y_248_);
if (lean_obj_tag(v___x_256_) == 0)
{
lean_dec(v_b_247_);
lean_dec(v_fst_245_);
lean_dec(v_fst_244_);
lean_dec(v_fst_243_);
lean_dec(v_fst_242_);
lean_dec(v_fst_241_);
return v___x_256_;
}
else
{
lean_object* v_a_257_; lean_object* v_fst_258_; lean_object* v_snd_259_; lean_object* v___x_260_; 
v_a_257_ = lean_ctor_get(v___x_256_, 0);
lean_inc(v_a_257_);
lean_dec_ref_known(v___x_256_, 1);
v_fst_258_ = lean_ctor_get(v_a_257_, 0);
lean_inc(v_fst_258_);
v_snd_259_ = lean_ctor_get(v_a_257_, 1);
lean_inc(v_snd_259_);
lean_dec(v_a_257_);
v___x_260_ = l_List_appendTR___redArg(v_b_247_, v_fst_258_);
v_as_x27_246_ = v_tail_252_;
v_b_247_ = v___x_260_;
v___y_248_ = v_snd_259_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__0___redArg___boxed(lean_object* v_fst_262_, lean_object* v_fst_263_, lean_object* v_fst_264_, lean_object* v_fst_265_, lean_object* v_fst_266_, lean_object* v_as_x27_267_, lean_object* v_b_268_, lean_object* v___y_269_){
_start:
{
lean_object* v_res_270_; 
v_res_270_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__0___redArg(v_fst_262_, v_fst_263_, v_fst_264_, v_fst_265_, v_fst_266_, v_as_x27_267_, v_b_268_, v___y_269_);
lean_dec(v_as_x27_267_);
return v_res_270_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_delta_spec__9(lean_object* v_a_271_, lean_object* v_a_272_){
_start:
{
if (lean_obj_tag(v_a_271_) == 0)
{
lean_object* v___x_273_; 
v___x_273_ = l_List_reverse___redArg(v_a_272_);
return v___x_273_;
}
else
{
lean_object* v_head_274_; lean_object* v_tail_275_; lean_object* v___x_277_; uint8_t v_isShared_278_; uint8_t v_isSharedCheck_284_; 
v_head_274_ = lean_ctor_get(v_a_271_, 0);
v_tail_275_ = lean_ctor_get(v_a_271_, 1);
v_isSharedCheck_284_ = !lean_is_exclusive(v_a_271_);
if (v_isSharedCheck_284_ == 0)
{
v___x_277_ = v_a_271_;
v_isShared_278_ = v_isSharedCheck_284_;
goto v_resetjp_276_;
}
else
{
lean_inc(v_tail_275_);
lean_inc(v_head_274_);
lean_dec(v_a_271_);
v___x_277_ = lean_box(0);
v_isShared_278_ = v_isSharedCheck_284_;
goto v_resetjp_276_;
}
v_resetjp_276_:
{
lean_object* v___x_279_; lean_object* v___x_281_; 
v___x_279_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_279_, 0, v_head_274_);
if (v_isShared_278_ == 0)
{
lean_ctor_set(v___x_277_, 1, v_a_272_);
lean_ctor_set(v___x_277_, 0, v___x_279_);
v___x_281_ = v___x_277_;
goto v_reusejp_280_;
}
else
{
lean_object* v_reuseFailAlloc_283_; 
v_reuseFailAlloc_283_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_283_, 0, v___x_279_);
lean_ctor_set(v_reuseFailAlloc_283_, 1, v_a_272_);
v___x_281_ = v_reuseFailAlloc_283_;
goto v_reusejp_280_;
}
v_reusejp_280_:
{
v_a_271_ = v_tail_275_;
v_a_272_ = v___x_281_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_filterTR_loop___at___00TensorEngine_Rules_delta_spec__2(lean_object* v_a_287_, lean_object* v_kind_288_, lean_object* v_a_289_, lean_object* v_a_290_){
_start:
{
if (lean_obj_tag(v_a_289_) == 0)
{
lean_object* v___x_291_; 
v___x_291_ = l_List_reverse___redArg(v_a_290_);
return v___x_291_;
}
else
{
lean_object* v_head_292_; lean_object* v_tail_293_; lean_object* v___x_295_; uint8_t v_isShared_296_; uint8_t v_isSharedCheck_310_; 
v_head_292_ = lean_ctor_get(v_a_289_, 0);
v_tail_293_ = lean_ctor_get(v_a_289_, 1);
v_isSharedCheck_310_ = !lean_is_exclusive(v_a_289_);
if (v_isSharedCheck_310_ == 0)
{
v___x_295_ = v_a_289_;
v_isShared_296_ = v_isSharedCheck_310_;
goto v_resetjp_294_;
}
else
{
lean_inc(v_tail_293_);
lean_inc(v_head_292_);
lean_dec(v_a_289_);
v___x_295_ = lean_box(0);
v_isShared_296_ = v_isSharedCheck_310_;
goto v_resetjp_294_;
}
v_resetjp_294_:
{
uint8_t v___y_298_; lean_object* v_fst_304_; uint8_t v___x_305_; 
v_fst_304_ = lean_ctor_get(v_head_292_, 0);
v___x_305_ = lean_string_dec_eq(v_fst_304_, v_a_287_);
if (v___x_305_ == 0)
{
lean_object* v___x_306_; uint8_t v___x_307_; 
v___x_306_ = ((lean_object*)(lp_TensorEngine_List_filterTR_loop___at___00TensorEngine_Rules_delta_spec__2___closed__0));
v___x_307_ = lean_string_dec_eq(v_kind_288_, v___x_306_);
v___y_298_ = v___x_307_;
goto v___jp_297_;
}
else
{
lean_object* v___x_308_; uint8_t v___x_309_; 
v___x_308_ = ((lean_object*)(lp_TensorEngine_List_filterTR_loop___at___00TensorEngine_Rules_delta_spec__2___closed__1));
v___x_309_ = lean_string_dec_eq(v_kind_288_, v___x_308_);
v___y_298_ = v___x_309_;
goto v___jp_297_;
}
v___jp_297_:
{
if (v___y_298_ == 0)
{
lean_del_object(v___x_295_);
lean_dec(v_head_292_);
v_a_289_ = v_tail_293_;
goto _start;
}
else
{
lean_object* v___x_301_; 
if (v_isShared_296_ == 0)
{
lean_ctor_set(v___x_295_, 1, v_a_290_);
v___x_301_ = v___x_295_;
goto v_reusejp_300_;
}
else
{
lean_object* v_reuseFailAlloc_303_; 
v_reuseFailAlloc_303_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_303_, 0, v_head_292_);
lean_ctor_set(v_reuseFailAlloc_303_, 1, v_a_290_);
v___x_301_ = v_reuseFailAlloc_303_;
goto v_reusejp_300_;
}
v_reusejp_300_:
{
v_a_289_ = v_tail_293_;
v_a_290_ = v___x_301_;
goto _start;
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_filterTR_loop___at___00TensorEngine_Rules_delta_spec__2___boxed(lean_object* v_a_311_, lean_object* v_kind_312_, lean_object* v_a_313_, lean_object* v_a_314_){
_start:
{
lean_object* v_res_315_; 
v_res_315_ = lp_TensorEngine_List_filterTR_loop___at___00TensorEngine_Rules_delta_spec__2(v_a_311_, v_kind_312_, v_a_313_, v_a_314_);
lean_dec_ref(v_kind_312_);
lean_dec_ref(v_a_311_);
return v_res_315_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__3_spec__3___redArg(lean_object* v_op_316_, lean_object* v_dxs_317_, lean_object* v_kind_318_, lean_object* v___x_319_, lean_object* v_as_x27_320_, lean_object* v_b_321_, lean_object* v___y_322_){
_start:
{
if (lean_obj_tag(v_as_x27_320_) == 0)
{
lean_object* v___x_323_; lean_object* v___x_324_; 
lean_dec(v___x_319_);
lean_dec(v_dxs_317_);
lean_dec_ref(v_op_316_);
v___x_323_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_323_, 0, v_b_321_);
lean_ctor_set(v___x_323_, 1, v___y_322_);
v___x_324_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_324_, 0, v___x_323_);
return v___x_324_;
}
else
{
lean_object* v_head_325_; lean_object* v_tail_326_; lean_object* v___x_327_; 
v_head_325_ = lean_ctor_get(v_as_x27_320_, 0);
v_tail_326_ = lean_ctor_get(v_as_x27_320_, 1);
lean_inc(v_dxs_317_);
lean_inc_ref(v_op_316_);
v___x_327_ = lp_TensorEngine_TensorEngine_Rules_slot___redArg(v_op_316_, v_dxs_317_, v_head_325_);
if (lean_obj_tag(v___x_327_) == 0)
{
v_as_x27_320_ = v_tail_326_;
goto _start;
}
else
{
lean_object* v_val_329_; 
v_val_329_ = lean_ctor_get(v___x_327_, 0);
lean_inc(v_val_329_);
lean_dec_ref_known(v___x_327_, 1);
if (lean_obj_tag(v_val_329_) == 1)
{
lean_object* v_val_330_; lean_object* v___x_331_; lean_object* v___x_332_; lean_object* v___x_333_; lean_object* v___x_334_; lean_object* v___x_335_; lean_object* v___x_336_; 
v_val_330_ = lean_ctor_get(v_val_329_, 0);
lean_inc(v_val_330_);
lean_dec_ref_known(v_val_329_, 1);
v___x_331_ = lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__UNROLL;
lean_inc(v_head_325_);
v___x_332_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_332_, 0, v_head_325_);
lean_ctor_set(v___x_332_, 1, v_val_330_);
v___x_333_ = lean_box(0);
lean_inc(v___x_319_);
v___x_334_ = lp_TensorEngine_List_filterTR_loop___at___00TensorEngine_Rules_delta_spec__2(v_head_325_, v_kind_318_, v___x_319_, v___x_333_);
v___x_335_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_335_, 0, v___x_332_);
lean_ctor_set(v___x_335_, 1, v___x_334_);
v___x_336_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_331_, v___x_335_, v___y_322_);
lean_dec_ref_known(v___x_335_, 2);
if (lean_obj_tag(v___x_336_) == 0)
{
lean_dec(v_b_321_);
lean_dec(v___x_319_);
lean_dec(v_dxs_317_);
lean_dec_ref(v_op_316_);
return v___x_336_;
}
else
{
lean_object* v_a_337_; lean_object* v_fst_338_; lean_object* v_snd_339_; lean_object* v___x_340_; 
v_a_337_ = lean_ctor_get(v___x_336_, 0);
lean_inc(v_a_337_);
lean_dec_ref_known(v___x_336_, 1);
v_fst_338_ = lean_ctor_get(v_a_337_, 0);
lean_inc(v_fst_338_);
v_snd_339_ = lean_ctor_get(v_a_337_, 1);
lean_inc(v_snd_339_);
lean_dec(v_a_337_);
v___x_340_ = l_List_appendTR___redArg(v_b_321_, v_fst_338_);
v_as_x27_320_ = v_tail_326_;
v_b_321_ = v___x_340_;
v___y_322_ = v_snd_339_;
goto _start;
}
}
else
{
lean_dec(v_val_329_);
v_as_x27_320_ = v_tail_326_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__3_spec__3___redArg___boxed(lean_object* v_op_343_, lean_object* v_dxs_344_, lean_object* v_kind_345_, lean_object* v___x_346_, lean_object* v_as_x27_347_, lean_object* v_b_348_, lean_object* v___y_349_){
_start:
{
lean_object* v_res_350_; 
v_res_350_ = lp_TensorEngine_List_forIn_x27_loop___at___00List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__3_spec__3___redArg(v_op_343_, v_dxs_344_, v_kind_345_, v___x_346_, v_as_x27_347_, v_b_348_, v___y_349_);
lean_dec(v_as_x27_347_);
lean_dec_ref(v_kind_345_);
return v_res_350_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__3___redArg(lean_object* v_kind_351_, lean_object* v_op_352_, lean_object* v_dxs_353_, lean_object* v___x_354_, lean_object* v_as_355_, lean_object* v_as_x27_356_, lean_object* v_b_357_, lean_object* v___y_358_){
_start:
{
if (lean_obj_tag(v_as_x27_356_) == 0)
{
lean_object* v___x_359_; lean_object* v___x_360_; 
lean_dec(v___x_354_);
lean_dec(v_dxs_353_);
lean_dec_ref(v_op_352_);
v___x_359_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_359_, 0, v_b_357_);
lean_ctor_set(v___x_359_, 1, v___y_358_);
v___x_360_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_360_, 0, v___x_359_);
return v___x_360_;
}
else
{
lean_object* v_head_361_; lean_object* v_tail_362_; lean_object* v___x_363_; 
v_head_361_ = lean_ctor_get(v_as_x27_356_, 0);
v_tail_362_ = lean_ctor_get(v_as_x27_356_, 1);
lean_inc(v_dxs_353_);
lean_inc_ref(v_op_352_);
v___x_363_ = lp_TensorEngine_TensorEngine_Rules_slot___redArg(v_op_352_, v_dxs_353_, v_head_361_);
if (lean_obj_tag(v___x_363_) == 0)
{
lean_object* v___x_364_; 
v___x_364_ = lp_TensorEngine_List_forIn_x27_loop___at___00List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__3_spec__3___redArg(v_op_352_, v_dxs_353_, v_kind_351_, v___x_354_, v_tail_362_, v_b_357_, v___y_358_);
return v___x_364_;
}
else
{
lean_object* v_val_365_; 
v_val_365_ = lean_ctor_get(v___x_363_, 0);
lean_inc(v_val_365_);
lean_dec_ref_known(v___x_363_, 1);
if (lean_obj_tag(v_val_365_) == 1)
{
lean_object* v_val_366_; lean_object* v___x_367_; lean_object* v___x_368_; lean_object* v___x_369_; lean_object* v___x_370_; lean_object* v___x_371_; lean_object* v___x_372_; 
v_val_366_ = lean_ctor_get(v_val_365_, 0);
lean_inc(v_val_366_);
lean_dec_ref_known(v_val_365_, 1);
v___x_367_ = lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__UNROLL;
lean_inc(v_head_361_);
v___x_368_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_368_, 0, v_head_361_);
lean_ctor_set(v___x_368_, 1, v_val_366_);
v___x_369_ = lean_box(0);
lean_inc(v___x_354_);
v___x_370_ = lp_TensorEngine_List_filterTR_loop___at___00TensorEngine_Rules_delta_spec__2(v_head_361_, v_kind_351_, v___x_354_, v___x_369_);
v___x_371_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_371_, 0, v___x_368_);
lean_ctor_set(v___x_371_, 1, v___x_370_);
v___x_372_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_367_, v___x_371_, v___y_358_);
lean_dec_ref_known(v___x_371_, 2);
if (lean_obj_tag(v___x_372_) == 0)
{
lean_dec(v_b_357_);
lean_dec(v___x_354_);
lean_dec(v_dxs_353_);
lean_dec_ref(v_op_352_);
return v___x_372_;
}
else
{
lean_object* v_a_373_; lean_object* v_fst_374_; lean_object* v_snd_375_; lean_object* v___x_376_; lean_object* v___x_377_; 
v_a_373_ = lean_ctor_get(v___x_372_, 0);
lean_inc(v_a_373_);
lean_dec_ref_known(v___x_372_, 1);
v_fst_374_ = lean_ctor_get(v_a_373_, 0);
lean_inc(v_fst_374_);
v_snd_375_ = lean_ctor_get(v_a_373_, 1);
lean_inc(v_snd_375_);
lean_dec(v_a_373_);
v___x_376_ = l_List_appendTR___redArg(v_b_357_, v_fst_374_);
v___x_377_ = lp_TensorEngine_List_forIn_x27_loop___at___00List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__3_spec__3___redArg(v_op_352_, v_dxs_353_, v_kind_351_, v___x_354_, v_tail_362_, v___x_376_, v_snd_375_);
return v___x_377_;
}
}
else
{
lean_object* v___x_378_; 
lean_dec(v_val_365_);
v___x_378_ = lp_TensorEngine_List_forIn_x27_loop___at___00List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__3_spec__3___redArg(v_op_352_, v_dxs_353_, v_kind_351_, v___x_354_, v_tail_362_, v_b_357_, v___y_358_);
return v___x_378_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__3___redArg___boxed(lean_object* v_kind_379_, lean_object* v_op_380_, lean_object* v_dxs_381_, lean_object* v___x_382_, lean_object* v_as_383_, lean_object* v_as_x27_384_, lean_object* v_b_385_, lean_object* v___y_386_){
_start:
{
lean_object* v_res_387_; 
v_res_387_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__3___redArg(v_kind_379_, v_op_380_, v_dxs_381_, v___x_382_, v_as_383_, v_as_x27_384_, v_b_385_, v___y_386_);
lean_dec(v_as_x27_384_);
lean_dec(v_as_383_);
lean_dec_ref(v_kind_379_);
return v_res_387_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__4___redArg(lean_object* v_op_388_, lean_object* v_dxs_389_, lean_object* v_fst_390_, lean_object* v_fst_391_, lean_object* v___x_392_, lean_object* v_fst_393_, lean_object* v_fst_394_, lean_object* v_as_x27_395_, lean_object* v_b_396_, lean_object* v___y_397_){
_start:
{
if (lean_obj_tag(v_as_x27_395_) == 0)
{
lean_object* v___x_398_; lean_object* v___x_399_; 
lean_dec(v_fst_394_);
lean_dec(v_fst_393_);
lean_dec(v___x_392_);
lean_dec(v_fst_391_);
lean_dec(v_fst_390_);
lean_dec(v_dxs_389_);
lean_dec_ref(v_op_388_);
v___x_398_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_398_, 0, v_b_396_);
lean_ctor_set(v___x_398_, 1, v___y_397_);
v___x_399_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_399_, 0, v___x_398_);
return v___x_399_;
}
else
{
lean_object* v_head_400_; lean_object* v_tail_401_; lean_object* v_fst_402_; lean_object* v_snd_403_; lean_object* v___x_404_; 
v_head_400_ = lean_ctor_get(v_as_x27_395_, 0);
v_tail_401_ = lean_ctor_get(v_as_x27_395_, 1);
v_fst_402_ = lean_ctor_get(v_head_400_, 0);
v_snd_403_ = lean_ctor_get(v_head_400_, 1);
lean_inc(v_dxs_389_);
lean_inc_ref(v_op_388_);
v___x_404_ = lp_TensorEngine_TensorEngine_Rules_slot___redArg(v_op_388_, v_dxs_389_, v_fst_402_);
if (lean_obj_tag(v___x_404_) == 0)
{
v_as_x27_395_ = v_tail_401_;
goto _start;
}
else
{
lean_object* v_val_406_; 
v_val_406_ = lean_ctor_get(v___x_404_, 0);
lean_inc(v_val_406_);
lean_dec_ref_known(v___x_404_, 1);
if (lean_obj_tag(v_val_406_) == 1)
{
lean_object* v_val_407_; lean_object* v___x_408_; lean_object* v___x_409_; lean_object* v___x_410_; lean_object* v___x_411_; lean_object* v___x_412_; lean_object* v___x_413_; lean_object* v___x_414_; lean_object* v___x_415_; lean_object* v___x_416_; lean_object* v___x_417_; 
v_val_407_ = lean_ctor_get(v_val_406_, 0);
lean_inc(v_val_407_);
lean_dec_ref_known(v_val_406_, 1);
v___x_408_ = lean_box(0);
lean_inc_n(v_fst_391_, 2);
lean_inc(v_fst_390_);
v___x_409_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_fst_390_, v_fst_391_);
lean_inc(v___x_392_);
v___x_410_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v___x_409_, v___x_392_);
v___x_411_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v___x_410_, v_val_407_);
lean_inc(v_snd_403_);
v___x_412_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v___x_411_, v_snd_403_);
lean_inc(v_fst_393_);
v___x_413_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v___x_412_, v_fst_393_);
v___x_414_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v___x_413_, v_fst_391_);
lean_inc(v_fst_394_);
v___x_415_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v___x_414_, v_fst_394_);
v___x_416_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_416_, 0, v___x_415_);
lean_ctor_set(v___x_416_, 1, v___x_408_);
v___x_417_ = l_List_appendTR___redArg(v_b_396_, v___x_416_);
v_as_x27_395_ = v_tail_401_;
v_b_396_ = v___x_417_;
goto _start;
}
else
{
lean_dec(v_val_406_);
v_as_x27_395_ = v_tail_401_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__4___redArg___boxed(lean_object* v_op_420_, lean_object* v_dxs_421_, lean_object* v_fst_422_, lean_object* v_fst_423_, lean_object* v___x_424_, lean_object* v_fst_425_, lean_object* v_fst_426_, lean_object* v_as_x27_427_, lean_object* v_b_428_, lean_object* v___y_429_){
_start:
{
lean_object* v_res_430_; 
v_res_430_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__4___redArg(v_op_420_, v_dxs_421_, v_fst_422_, v_fst_423_, v___x_424_, v_fst_425_, v_fst_426_, v_as_x27_427_, v_b_428_, v___y_429_);
lean_dec(v_as_x27_427_);
return v_res_430_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__8___redArg(lean_object* v___x_432_, lean_object* v_as_x27_433_, lean_object* v_b_434_, lean_object* v___y_435_){
_start:
{
if (lean_obj_tag(v_as_x27_433_) == 0)
{
lean_object* v___x_436_; lean_object* v___x_437_; 
lean_dec(v___x_432_);
v___x_436_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_436_, 0, v_b_434_);
lean_ctor_set(v___x_436_, 1, v___y_435_);
v___x_437_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_437_, 0, v___x_436_);
return v___x_437_;
}
else
{
lean_object* v_head_438_; 
v_head_438_ = lean_ctor_get(v_as_x27_433_, 0);
if (lean_obj_tag(v_head_438_) == 1)
{
lean_object* v_tail_439_; lean_object* v_val_440_; lean_object* v___x_441_; lean_object* v___x_442_; lean_object* v___x_443_; lean_object* v___x_444_; lean_object* v___x_445_; 
v_tail_439_ = lean_ctor_get(v_as_x27_433_, 1);
v_val_440_ = lean_ctor_get(v_head_438_, 0);
v___x_441_ = lp_TensorEngine_TensorEngine_Rules_Claims_BLOCK__SOFTMAX__DERIVATIVE;
v___x_442_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__8___redArg___closed__0));
lean_inc(v_val_440_);
v___x_443_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_443_, 0, v___x_442_);
lean_ctor_set(v___x_443_, 1, v_val_440_);
lean_inc(v___x_432_);
v___x_444_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_444_, 0, v___x_443_);
lean_ctor_set(v___x_444_, 1, v___x_432_);
v___x_445_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_441_, v___x_444_, v___y_435_);
lean_dec_ref_known(v___x_444_, 2);
if (lean_obj_tag(v___x_445_) == 0)
{
lean_dec(v_b_434_);
lean_dec(v___x_432_);
return v___x_445_;
}
else
{
lean_object* v_a_446_; lean_object* v_fst_447_; lean_object* v_snd_448_; lean_object* v___x_449_; 
v_a_446_ = lean_ctor_get(v___x_445_, 0);
lean_inc(v_a_446_);
lean_dec_ref_known(v___x_445_, 1);
v_fst_447_ = lean_ctor_get(v_a_446_, 0);
lean_inc(v_fst_447_);
v_snd_448_ = lean_ctor_get(v_a_446_, 1);
lean_inc(v_snd_448_);
lean_dec(v_a_446_);
v___x_449_ = l_List_appendTR___redArg(v_b_434_, v_fst_447_);
v_as_x27_433_ = v_tail_439_;
v_b_434_ = v___x_449_;
v___y_435_ = v_snd_448_;
goto _start;
}
}
else
{
lean_object* v_tail_451_; 
v_tail_451_ = lean_ctor_get(v_as_x27_433_, 1);
v_as_x27_433_ = v_tail_451_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__8___redArg___boxed(lean_object* v___x_453_, lean_object* v_as_x27_454_, lean_object* v_b_455_, lean_object* v___y_456_){
_start:
{
lean_object* v_res_457_; 
v_res_457_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__8___redArg(v___x_453_, v_as_x27_454_, v_b_455_, v___y_456_);
lean_dec(v_as_x27_454_);
return v_res_457_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_delta_spec__6(lean_object* v_fst_458_, lean_object* v_fst_459_, lean_object* v_a_460_, lean_object* v_a_461_){
_start:
{
if (lean_obj_tag(v_a_460_) == 0)
{
lean_object* v___x_462_; 
lean_dec(v_fst_459_);
lean_dec(v_fst_458_);
v___x_462_ = l_List_reverse___redArg(v_a_461_);
return v___x_462_;
}
else
{
lean_object* v_head_463_; lean_object* v_tail_464_; lean_object* v___x_466_; uint8_t v_isShared_467_; uint8_t v_isSharedCheck_479_; 
v_head_463_ = lean_ctor_get(v_a_460_, 0);
v_tail_464_ = lean_ctor_get(v_a_460_, 1);
v_isSharedCheck_479_ = !lean_is_exclusive(v_a_460_);
if (v_isSharedCheck_479_ == 0)
{
v___x_466_ = v_a_460_;
v_isShared_467_ = v_isSharedCheck_479_;
goto v_resetjp_465_;
}
else
{
lean_inc(v_tail_464_);
lean_inc(v_head_463_);
lean_dec(v_a_460_);
v___x_466_ = lean_box(0);
v_isShared_467_ = v_isSharedCheck_479_;
goto v_resetjp_465_;
}
v_resetjp_465_:
{
lean_object* v___x_468_; lean_object* v___x_469_; lean_object* v___x_470_; lean_object* v___x_472_; 
v___x_468_ = lean_box(0);
v___x_469_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_469_, 0, v_head_463_);
lean_inc(v_fst_458_);
v___x_470_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_470_, 0, v_fst_458_);
if (v_isShared_467_ == 0)
{
lean_ctor_set(v___x_466_, 1, v___x_468_);
lean_ctor_set(v___x_466_, 0, v___x_470_);
v___x_472_ = v___x_466_;
goto v_reusejp_471_;
}
else
{
lean_object* v_reuseFailAlloc_478_; 
v_reuseFailAlloc_478_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_478_, 0, v___x_470_);
lean_ctor_set(v_reuseFailAlloc_478_, 1, v___x_468_);
v___x_472_ = v_reuseFailAlloc_478_;
goto v_reusejp_471_;
}
v_reusejp_471_:
{
lean_object* v___x_473_; lean_object* v___x_474_; lean_object* v___x_475_; lean_object* v___x_476_; 
v___x_473_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_473_, 0, v___x_469_);
lean_ctor_set(v___x_473_, 1, v___x_472_);
lean_inc(v_fst_459_);
v___x_474_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_474_, 0, v_fst_459_);
lean_ctor_set(v___x_474_, 1, v___x_473_);
v___x_475_ = lp_TensorEngine_TensorEngine_Rules_sumOpt(v___x_474_);
v___x_476_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_476_, 0, v___x_475_);
lean_ctor_set(v___x_476_, 1, v_a_461_);
v_a_460_ = v_tail_464_;
v_a_461_ = v___x_476_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__7___redArg(lean_object* v_as_x27_480_, lean_object* v_b_481_, lean_object* v___y_482_){
_start:
{
if (lean_obj_tag(v_as_x27_480_) == 0)
{
lean_object* v___x_483_; lean_object* v___x_484_; 
v___x_483_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_483_, 0, v_b_481_);
lean_ctor_set(v___x_483_, 1, v___y_482_);
v___x_484_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_484_, 0, v___x_483_);
return v___x_484_;
}
else
{
lean_object* v_head_485_; lean_object* v_tail_486_; lean_object* v___x_487_; 
v_head_485_ = lean_ctor_get(v_as_x27_480_, 0);
v_tail_486_ = lean_ctor_get(v_as_x27_480_, 1);
v___x_487_ = lean_box(0);
if (lean_obj_tag(v_head_485_) == 1)
{
lean_object* v_val_488_; lean_object* v___x_489_; lean_object* v_a_490_; lean_object* v_snd_491_; 
v_val_488_ = lean_ctor_get(v_head_485_, 0);
lean_inc(v_val_488_);
v___x_489_ = lp_TensorEngine_TensorEngine_Rules_bounded(v_val_488_, v___y_482_);
v_a_490_ = lean_ctor_get(v___x_489_, 0);
lean_inc(v_a_490_);
lean_dec_ref(v___x_489_);
v_snd_491_ = lean_ctor_get(v_a_490_, 1);
lean_inc(v_snd_491_);
lean_dec(v_a_490_);
v_as_x27_480_ = v_tail_486_;
v_b_481_ = v___x_487_;
v___y_482_ = v_snd_491_;
goto _start;
}
else
{
v_as_x27_480_ = v_tail_486_;
v_b_481_ = v___x_487_;
goto _start;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__7___redArg___boxed(lean_object* v_as_x27_494_, lean_object* v_b_495_, lean_object* v___y_496_){
_start:
{
lean_object* v_res_497_; 
v_res_497_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__7___redArg(v_as_x27_494_, v_b_495_, v___y_496_);
lean_dec(v_as_x27_494_);
return v_res_497_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_delta(lean_object* v_op_560_, lean_object* v_xs_561_, lean_object* v_dxs_562_, lean_object* v_p_563_, lean_object* v_ctx_564_, lean_object* v_a_565_){
_start:
{
lean_object* v_terms_567_; lean_object* v___y_568_; lean_object* v_terms_572_; lean_object* v___y_573_; lean_object* v___y_577_; lean_object* v___y_578_; lean_object* v___y_579_; lean_object* v___y_580_; lean_object* v___y_581_; lean_object* v___y_582_; lean_object* v___y_583_; lean_object* v___y_607_; lean_object* v___y_608_; lean_object* v___y_609_; lean_object* v___y_610_; lean_object* v___y_611_; lean_object* v___y_612_; lean_object* v___y_613_; lean_object* v___y_614_; lean_object* v___y_615_; lean_object* v_terms_616_; lean_object* v___y_617_; lean_object* v___y_637_; lean_object* v___y_638_; lean_object* v___y_639_; lean_object* v___y_640_; lean_object* v___y_641_; lean_object* v___y_642_; lean_object* v___y_643_; lean_object* v___y_644_; lean_object* v___y_645_; lean_object* v___y_671_; lean_object* v___y_672_; lean_object* v_grown_673_; lean_object* v___y_674_; lean_object* v___y_680_; lean_object* v___y_681_; lean_object* v___y_688_; lean_object* v_own_689_; lean_object* v___y_690_; lean_object* v_kind_694_; lean_object* v_over_695_; lean_object* v_keys_696_; lean_object* v_top_697_; lean_object* v_rows_698_; lean_object* v_depth_699_; lean_object* v_block_700_; lean_object* v_kernel_701_; lean_object* v_keySize_702_; lean_object* v_memory_703_; uint8_t v_erase_704_; lean_object* v_streamSize_705_; lean_object* v_streamAxis_706_; lean_object* v___y_708_; lean_object* v___y_709_; lean_object* v___y_710_; lean_object* v___y_711_; lean_object* v___y_712_; lean_object* v___y_713_; lean_object* v___y_714_; lean_object* v___y_715_; lean_object* v___y_716_; lean_object* v_terms_717_; lean_object* v___y_718_; lean_object* v___x_727_; 
v_kind_694_ = lean_ctor_get(v_op_560_, 0);
v_over_695_ = lean_ctor_get(v_op_560_, 10);
v_keys_696_ = lean_ctor_get(v_op_560_, 11);
v_top_697_ = lean_ctor_get(v_op_560_, 13);
v_rows_698_ = lean_ctor_get(v_op_560_, 14);
v_depth_699_ = lean_ctor_get(v_op_560_, 15);
v_block_700_ = lean_ctor_get(v_op_560_, 16);
v_kernel_701_ = lean_ctor_get(v_op_560_, 19);
v_keySize_702_ = lean_ctor_get(v_op_560_, 30);
v_memory_703_ = lean_ctor_get(v_op_560_, 32);
v_erase_704_ = lean_ctor_get_uint8(v_op_560_, sizeof(void*)*37 + 6);
v_streamSize_705_ = lean_ctor_get(v_op_560_, 33);
v_streamAxis_706_ = lean_ctor_get(v_op_560_, 34);
v___x_727_ = lp_TensorEngine_TensorEngine_Rules_Gen_deltaRules(v_kind_694_);
if (lean_obj_tag(v___x_727_) == 1)
{
lean_object* v_val_728_; lean_object* v___x_729_; 
v_val_728_ = lean_ctor_get(v___x_727_, 0);
lean_inc(v_val_728_);
lean_dec_ref_known(v___x_727_, 1);
v___x_729_ = lp_TensorEngine_TensorEngine_Rules_RuleSet_runDelta(v_val_728_, v_op_560_, v_xs_561_, v_dxs_562_, v_p_563_, v_ctx_564_, v_a_565_);
return v___x_729_;
}
else
{
lean_object* v___x_730_; lean_object* v___y_732_; lean_object* v___y_733_; lean_object* v___y_734_; lean_object* v_terms_735_; lean_object* v___y_736_; lean_object* v___x_780_; lean_object* v___x_781_; 
lean_dec(v___x_727_);
v___x_730_ = lean_unsigned_to_nat(0u);
v___x_780_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__1));
v___x_781_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_561_, v___x_730_, v___x_780_, v_a_565_);
if (lean_obj_tag(v___x_781_) == 0)
{
lean_object* v_a_782_; lean_object* v___x_784_; uint8_t v_isShared_785_; uint8_t v_isSharedCheck_789_; 
lean_dec_ref(v_ctx_564_);
lean_dec(v_p_563_);
lean_dec(v_dxs_562_);
lean_dec(v_xs_561_);
lean_dec_ref(v_op_560_);
v_a_782_ = lean_ctor_get(v___x_781_, 0);
v_isSharedCheck_789_ = !lean_is_exclusive(v___x_781_);
if (v_isSharedCheck_789_ == 0)
{
v___x_784_ = v___x_781_;
v_isShared_785_ = v_isSharedCheck_789_;
goto v_resetjp_783_;
}
else
{
lean_inc(v_a_782_);
lean_dec(v___x_781_);
v___x_784_ = lean_box(0);
v_isShared_785_ = v_isSharedCheck_789_;
goto v_resetjp_783_;
}
v_resetjp_783_:
{
lean_object* v___x_787_; 
if (v_isShared_785_ == 0)
{
v___x_787_ = v___x_784_;
goto v_reusejp_786_;
}
else
{
lean_object* v_reuseFailAlloc_788_; 
v_reuseFailAlloc_788_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_788_, 0, v_a_782_);
v___x_787_ = v_reuseFailAlloc_788_;
goto v_reusejp_786_;
}
v_reusejp_786_:
{
return v___x_787_;
}
}
}
else
{
lean_object* v_a_790_; lean_object* v_fst_791_; lean_object* v_snd_792_; lean_object* v___x_794_; uint8_t v_isShared_795_; uint8_t v_isSharedCheck_2292_; 
v_a_790_ = lean_ctor_get(v___x_781_, 0);
lean_inc(v_a_790_);
lean_dec_ref_known(v___x_781_, 1);
v_fst_791_ = lean_ctor_get(v_a_790_, 0);
v_snd_792_ = lean_ctor_get(v_a_790_, 1);
v_isSharedCheck_2292_ = !lean_is_exclusive(v_a_790_);
if (v_isSharedCheck_2292_ == 0)
{
v___x_794_ = v_a_790_;
v_isShared_795_ = v_isSharedCheck_2292_;
goto v_resetjp_793_;
}
else
{
lean_inc(v_snd_792_);
lean_inc(v_fst_791_);
lean_dec(v_a_790_);
v___x_794_ = lean_box(0);
v_isShared_795_ = v_isSharedCheck_2292_;
goto v_resetjp_793_;
}
v_resetjp_793_:
{
lean_object* v___x_796_; lean_object* v___x_797_; 
v___x_796_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__2));
v___x_797_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_dxs_562_, v___x_730_, v___x_796_, v_snd_792_);
if (lean_obj_tag(v___x_797_) == 0)
{
lean_object* v_a_798_; lean_object* v___x_800_; uint8_t v_isShared_801_; uint8_t v_isSharedCheck_805_; 
lean_del_object(v___x_794_);
lean_dec(v_fst_791_);
lean_dec_ref(v_ctx_564_);
lean_dec(v_p_563_);
lean_dec(v_dxs_562_);
lean_dec(v_xs_561_);
lean_dec_ref(v_op_560_);
v_a_798_ = lean_ctor_get(v___x_797_, 0);
v_isSharedCheck_805_ = !lean_is_exclusive(v___x_797_);
if (v_isSharedCheck_805_ == 0)
{
v___x_800_ = v___x_797_;
v_isShared_801_ = v_isSharedCheck_805_;
goto v_resetjp_799_;
}
else
{
lean_inc(v_a_798_);
lean_dec(v___x_797_);
v___x_800_ = lean_box(0);
v_isShared_801_ = v_isSharedCheck_805_;
goto v_resetjp_799_;
}
v_resetjp_799_:
{
lean_object* v___x_803_; 
if (v_isShared_801_ == 0)
{
v___x_803_ = v___x_800_;
goto v_reusejp_802_;
}
else
{
lean_object* v_reuseFailAlloc_804_; 
v_reuseFailAlloc_804_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_804_, 0, v_a_798_);
v___x_803_ = v_reuseFailAlloc_804_;
goto v_reusejp_802_;
}
v_reusejp_802_:
{
return v___x_803_;
}
}
}
else
{
lean_object* v_a_806_; lean_object* v___x_808_; uint8_t v_isShared_809_; uint8_t v_isSharedCheck_2291_; 
v_a_806_ = lean_ctor_get(v___x_797_, 0);
v_isSharedCheck_2291_ = !lean_is_exclusive(v___x_797_);
if (v_isSharedCheck_2291_ == 0)
{
v___x_808_ = v___x_797_;
v_isShared_809_ = v_isSharedCheck_2291_;
goto v_resetjp_807_;
}
else
{
lean_inc(v_a_806_);
lean_dec(v___x_797_);
v___x_808_ = lean_box(0);
v_isShared_809_ = v_isSharedCheck_2291_;
goto v_resetjp_807_;
}
v_resetjp_807_:
{
lean_object* v_fst_810_; lean_object* v_snd_811_; lean_object* v___x_813_; uint8_t v_isShared_814_; uint8_t v_isSharedCheck_2290_; 
v_fst_810_ = lean_ctor_get(v_a_806_, 0);
v_snd_811_ = lean_ctor_get(v_a_806_, 1);
v_isSharedCheck_2290_ = !lean_is_exclusive(v_a_806_);
if (v_isSharedCheck_2290_ == 0)
{
v___x_813_ = v_a_806_;
v_isShared_814_ = v_isSharedCheck_2290_;
goto v_resetjp_812_;
}
else
{
lean_inc(v_snd_811_);
lean_inc(v_fst_810_);
lean_dec(v_a_806_);
v___x_813_ = lean_box(0);
v_isShared_814_ = v_isSharedCheck_2290_;
goto v_resetjp_812_;
}
v_resetjp_812_:
{
lean_object* v___y_816_; lean_object* v___y_817_; lean_object* v___y_818_; lean_object* v___y_819_; lean_object* v___y_820_; lean_object* v_update_821_; lean_object* v___y_822_; lean_object* v___y_867_; lean_object* v___y_868_; lean_object* v___y_869_; lean_object* v___y_870_; lean_object* v_mu_871_; lean_object* v_init_872_; lean_object* v___y_873_; lean_object* v_assumptions_911_; lean_object* v_channel_912_; lean_object* v_deviationAxis_913_; lean_object* v_deviation_914_; lean_object* v___y_916_; uint8_t v___y_917_; lean_object* v___y_918_; lean_object* v___y_919_; lean_object* v___y_920_; lean_object* v___y_921_; lean_object* v___y_922_; lean_object* v___y_923_; lean_object* v___y_924_; lean_object* v___y_925_; lean_object* v___y_926_; lean_object* v_through_927_; lean_object* v___y_928_; lean_object* v___y_956_; lean_object* v_passed_957_; lean_object* v___y_958_; lean_object* v___y_975_; lean_object* v___y_976_; lean_object* v___y_977_; uint8_t v___y_978_; lean_object* v___y_979_; lean_object* v___y_980_; lean_object* v___y_981_; lean_object* v___y_982_; lean_object* v___y_983_; lean_object* v___y_984_; lean_object* v___y_985_; uint8_t v___y_986_; lean_object* v___y_1041_; lean_object* v___y_1042_; lean_object* v___y_1043_; lean_object* v___y_1044_; lean_object* v___y_1045_; lean_object* v___y_1046_; lean_object* v___y_1047_; lean_object* v___y_1048_; lean_object* v___y_1049_; lean_object* v___y_1180_; lean_object* v___y_1181_; lean_object* v___y_1182_; lean_object* v_dweight_1183_; lean_object* v___y_1184_; lean_object* v___y_1259_; lean_object* v___y_1260_; lean_object* v___y_1261_; lean_object* v___y_1262_; lean_object* v___y_1345_; lean_object* v___y_1346_; lean_object* v___y_1347_; lean_object* v___y_1348_; lean_object* v___y_1365_; 
v_assumptions_911_ = lean_ctor_get(v_ctx_564_, 0);
v_channel_912_ = lean_ctor_get(v_ctx_564_, 1);
v_deviationAxis_913_ = lean_ctor_get(v_ctx_564_, 4);
v_deviation_914_ = lean_ctor_get(v_ctx_564_, 5);
if (lean_obj_tag(v_p_563_) == 0)
{
lean_object* v___x_2287_; 
v___x_2287_ = lean_box(0);
v___y_1365_ = v___x_2287_;
goto v___jp_1364_;
}
else
{
lean_object* v_val_2288_; lean_object* v_mu_2289_; 
v_val_2288_ = lean_ctor_get(v_p_563_, 0);
v_mu_2289_ = lean_ctor_get(v_val_2288_, 1);
lean_inc(v_mu_2289_);
v___y_1365_ = v_mu_2289_;
goto v___jp_1364_;
}
v___jp_815_:
{
if (lean_obj_tag(v_fst_810_) == 1)
{
lean_object* v_grown_823_; 
v_grown_823_ = lean_ctor_get(v___y_820_, 2);
lean_inc(v_grown_823_);
lean_dec_ref(v___y_820_);
if (lean_obj_tag(v_grown_823_) == 1)
{
lean_object* v_val_824_; lean_object* v_val_825_; lean_object* v___x_826_; lean_object* v___x_827_; lean_object* v___x_829_; 
v_val_824_ = lean_ctor_get(v_fst_810_, 0);
lean_inc(v_val_824_);
lean_dec_ref_known(v_fst_810_, 1);
v_val_825_ = lean_ctor_get(v_grown_823_, 0);
lean_inc(v_val_825_);
lean_dec_ref_known(v_grown_823_, 1);
v___x_826_ = lp_TensorEngine_TensorEngine_Rules_Claims_SHORTCONV__WINDOW;
v___x_827_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__3));
if (v_isShared_814_ == 0)
{
lean_ctor_set(v___x_813_, 1, v_val_825_);
lean_ctor_set(v___x_813_, 0, v___x_827_);
v___x_829_ = v___x_813_;
goto v_reusejp_828_;
}
else
{
lean_object* v_reuseFailAlloc_865_; 
v_reuseFailAlloc_865_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_865_, 0, v___x_827_);
lean_ctor_set(v_reuseFailAlloc_865_, 1, v_val_825_);
v___x_829_ = v_reuseFailAlloc_865_;
goto v_reusejp_828_;
}
v_reusejp_828_:
{
lean_object* v___x_830_; lean_object* v___x_832_; 
v___x_830_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__4));
if (v_isShared_795_ == 0)
{
lean_ctor_set(v___x_794_, 1, v___y_819_);
lean_ctor_set(v___x_794_, 0, v___x_830_);
v___x_832_ = v___x_794_;
goto v_reusejp_831_;
}
else
{
lean_object* v_reuseFailAlloc_864_; 
v_reuseFailAlloc_864_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_864_, 0, v___x_830_);
lean_ctor_set(v_reuseFailAlloc_864_, 1, v___y_819_);
v___x_832_ = v_reuseFailAlloc_864_;
goto v_reusejp_831_;
}
v_reusejp_831_:
{
lean_object* v___x_833_; lean_object* v___x_834_; lean_object* v___x_835_; lean_object* v___x_836_; lean_object* v___x_837_; lean_object* v___x_838_; lean_object* v___x_839_; 
v___x_833_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__5));
v___x_834_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_834_, 0, v___x_833_);
lean_ctor_set(v___x_834_, 1, v_val_824_);
v___x_835_ = lean_box(0);
v___x_836_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_836_, 0, v___x_834_);
lean_ctor_set(v___x_836_, 1, v___x_835_);
v___x_837_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_837_, 0, v___x_832_);
lean_ctor_set(v___x_837_, 1, v___x_836_);
v___x_838_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_838_, 0, v___x_829_);
lean_ctor_set(v___x_838_, 1, v___x_837_);
v___x_839_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_826_, v___x_838_, v___y_822_);
lean_dec_ref_known(v___x_838_, 2);
if (lean_obj_tag(v___x_839_) == 0)
{
lean_dec(v_update_821_);
lean_dec(v___y_818_);
lean_dec(v___y_817_);
lean_dec(v___y_816_);
return v___x_839_;
}
else
{
lean_object* v_a_840_; lean_object* v_fst_841_; lean_object* v_snd_842_; lean_object* v___x_843_; lean_object* v___x_844_; 
v_a_840_ = lean_ctor_get(v___x_839_, 0);
lean_inc(v_a_840_);
lean_dec_ref_known(v___x_839_, 1);
v_fst_841_ = lean_ctor_get(v_a_840_, 0);
lean_inc(v_fst_841_);
v_snd_842_ = lean_ctor_get(v_a_840_, 1);
lean_inc(v_snd_842_);
lean_dec(v_a_840_);
v___x_843_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__6));
v___x_844_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_fst_841_, v___y_816_, v___x_843_, v_snd_842_);
lean_dec(v_fst_841_);
if (lean_obj_tag(v___x_844_) == 0)
{
lean_object* v_a_845_; lean_object* v___x_847_; uint8_t v_isShared_848_; uint8_t v_isSharedCheck_852_; 
lean_dec(v_update_821_);
lean_dec(v___y_818_);
lean_dec(v___y_817_);
v_a_845_ = lean_ctor_get(v___x_844_, 0);
v_isSharedCheck_852_ = !lean_is_exclusive(v___x_844_);
if (v_isSharedCheck_852_ == 0)
{
v___x_847_ = v___x_844_;
v_isShared_848_ = v_isSharedCheck_852_;
goto v_resetjp_846_;
}
else
{
lean_inc(v_a_845_);
lean_dec(v___x_844_);
v___x_847_ = lean_box(0);
v_isShared_848_ = v_isSharedCheck_852_;
goto v_resetjp_846_;
}
v_resetjp_846_:
{
lean_object* v___x_850_; 
if (v_isShared_848_ == 0)
{
v___x_850_ = v___x_847_;
goto v_reusejp_849_;
}
else
{
lean_object* v_reuseFailAlloc_851_; 
v_reuseFailAlloc_851_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_851_, 0, v_a_845_);
v___x_850_ = v_reuseFailAlloc_851_;
goto v_reusejp_849_;
}
v_reusejp_849_:
{
return v___x_850_;
}
}
}
else
{
lean_object* v_a_853_; lean_object* v_fst_854_; lean_object* v_snd_855_; lean_object* v___x_857_; uint8_t v_isShared_858_; uint8_t v_isSharedCheck_863_; 
v_a_853_ = lean_ctor_get(v___x_844_, 0);
lean_inc(v_a_853_);
lean_dec_ref_known(v___x_844_, 1);
v_fst_854_ = lean_ctor_get(v_a_853_, 0);
v_snd_855_ = lean_ctor_get(v_a_853_, 1);
v_isSharedCheck_863_ = !lean_is_exclusive(v_a_853_);
if (v_isSharedCheck_863_ == 0)
{
v___x_857_ = v_a_853_;
v_isShared_858_ = v_isSharedCheck_863_;
goto v_resetjp_856_;
}
else
{
lean_inc(v_snd_855_);
lean_inc(v_fst_854_);
lean_dec(v_a_853_);
v___x_857_ = lean_box(0);
v_isShared_858_ = v_isSharedCheck_863_;
goto v_resetjp_856_;
}
v_resetjp_856_:
{
lean_object* v___x_860_; 
lean_inc(v___y_818_);
if (v_isShared_858_ == 0)
{
lean_ctor_set_tag(v___x_857_, 1);
lean_ctor_set(v___x_857_, 1, v___y_818_);
v___x_860_ = v___x_857_;
goto v_reusejp_859_;
}
else
{
lean_object* v_reuseFailAlloc_862_; 
v_reuseFailAlloc_862_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_862_, 0, v_fst_854_);
lean_ctor_set(v_reuseFailAlloc_862_, 1, v___y_818_);
v___x_860_ = v_reuseFailAlloc_862_;
goto v_reusejp_859_;
}
v_reusejp_859_:
{
lean_object* v___x_861_; 
v___x_861_ = l_List_appendTR___redArg(v___y_818_, v___x_860_);
v___y_671_ = v_update_821_;
v___y_672_ = v___y_817_;
v_grown_673_ = v___x_861_;
v___y_674_ = v_snd_855_;
goto v___jp_670_;
}
}
}
}
}
}
}
else
{
lean_dec_ref_known(v_fst_810_, 1);
lean_dec(v_grown_823_);
lean_dec(v___y_819_);
lean_dec(v___y_816_);
lean_del_object(v___x_813_);
lean_del_object(v___x_794_);
v___y_671_ = v_update_821_;
v___y_672_ = v___y_817_;
v_grown_673_ = v___y_818_;
v___y_674_ = v___y_822_;
goto v___jp_670_;
}
}
else
{
lean_dec_ref(v___y_820_);
lean_dec(v___y_819_);
lean_dec(v___y_816_);
lean_del_object(v___x_813_);
lean_dec(v_fst_810_);
lean_del_object(v___x_794_);
v___y_671_ = v_update_821_;
v___y_672_ = v___y_817_;
v_grown_673_ = v___y_818_;
v___y_674_ = v___y_822_;
goto v___jp_670_;
}
}
v___jp_866_:
{
if (lean_obj_tag(v_mu_871_) == 1)
{
lean_object* v_val_874_; lean_object* v___x_875_; lean_object* v___x_876_; lean_object* v___x_877_; lean_object* v___x_878_; lean_object* v___x_879_; lean_object* v___x_880_; lean_object* v___x_881_; lean_object* v___x_882_; lean_object* v___x_883_; lean_object* v___x_884_; lean_object* v___x_885_; lean_object* v___x_886_; 
v_val_874_ = lean_ctor_get(v_mu_871_, 0);
lean_inc(v_val_874_);
lean_dec_ref_known(v_mu_871_, 1);
v___x_875_ = lp_TensorEngine_TensorEngine_Rules_Claims_SHORTCONV__WINDOW;
v___x_876_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__3));
v___x_877_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_877_, 0, v___x_876_);
lean_ctor_set(v___x_877_, 1, v_val_874_);
v___x_878_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__4));
lean_inc(v___y_869_);
v___x_879_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_879_, 0, v___x_878_);
lean_ctor_set(v___x_879_, 1, v___y_869_);
v___x_880_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__5));
v___x_881_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_881_, 0, v___x_880_);
lean_ctor_set(v___x_881_, 1, v_fst_791_);
v___x_882_ = lean_box(0);
v___x_883_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_883_, 0, v___x_881_);
lean_ctor_set(v___x_883_, 1, v___x_882_);
v___x_884_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_884_, 0, v___x_879_);
lean_ctor_set(v___x_884_, 1, v___x_883_);
v___x_885_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_885_, 0, v___x_877_);
lean_ctor_set(v___x_885_, 1, v___x_884_);
v___x_886_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_875_, v___x_885_, v___y_873_);
lean_dec_ref_known(v___x_885_, 2);
if (lean_obj_tag(v___x_886_) == 0)
{
lean_dec(v_init_872_);
lean_dec_ref(v___y_870_);
lean_dec(v___y_869_);
lean_dec(v___y_868_);
lean_dec(v___y_867_);
lean_del_object(v___x_813_);
lean_dec(v_fst_810_);
lean_del_object(v___x_794_);
return v___x_886_;
}
else
{
lean_object* v_a_887_; lean_object* v_fst_888_; lean_object* v_snd_889_; lean_object* v___x_890_; lean_object* v___x_891_; 
v_a_887_ = lean_ctor_get(v___x_886_, 0);
lean_inc(v_a_887_);
lean_dec_ref_known(v___x_886_, 1);
v_fst_888_ = lean_ctor_get(v_a_887_, 0);
lean_inc(v_fst_888_);
v_snd_889_ = lean_ctor_get(v_a_887_, 1);
lean_inc(v_snd_889_);
lean_dec(v_a_887_);
v___x_890_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__7));
lean_inc(v___y_867_);
v___x_891_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_fst_888_, v___y_867_, v___x_890_, v_snd_889_);
lean_dec(v_fst_888_);
if (lean_obj_tag(v___x_891_) == 0)
{
lean_object* v_a_892_; lean_object* v___x_894_; uint8_t v_isShared_895_; uint8_t v_isSharedCheck_899_; 
lean_dec(v_init_872_);
lean_dec_ref(v___y_870_);
lean_dec(v___y_869_);
lean_dec(v___y_868_);
lean_dec(v___y_867_);
lean_del_object(v___x_813_);
lean_dec(v_fst_810_);
lean_del_object(v___x_794_);
v_a_892_ = lean_ctor_get(v___x_891_, 0);
v_isSharedCheck_899_ = !lean_is_exclusive(v___x_891_);
if (v_isSharedCheck_899_ == 0)
{
v___x_894_ = v___x_891_;
v_isShared_895_ = v_isSharedCheck_899_;
goto v_resetjp_893_;
}
else
{
lean_inc(v_a_892_);
lean_dec(v___x_891_);
v___x_894_ = lean_box(0);
v_isShared_895_ = v_isSharedCheck_899_;
goto v_resetjp_893_;
}
v_resetjp_893_:
{
lean_object* v___x_897_; 
if (v_isShared_895_ == 0)
{
v___x_897_ = v___x_894_;
goto v_reusejp_896_;
}
else
{
lean_object* v_reuseFailAlloc_898_; 
v_reuseFailAlloc_898_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_898_, 0, v_a_892_);
v___x_897_ = v_reuseFailAlloc_898_;
goto v_reusejp_896_;
}
v_reusejp_896_:
{
return v___x_897_;
}
}
}
else
{
lean_object* v_a_900_; lean_object* v_fst_901_; lean_object* v_snd_902_; lean_object* v___x_904_; uint8_t v_isShared_905_; uint8_t v_isSharedCheck_910_; 
v_a_900_ = lean_ctor_get(v___x_891_, 0);
lean_inc(v_a_900_);
lean_dec_ref_known(v___x_891_, 1);
v_fst_901_ = lean_ctor_get(v_a_900_, 0);
v_snd_902_ = lean_ctor_get(v_a_900_, 1);
v_isSharedCheck_910_ = !lean_is_exclusive(v_a_900_);
if (v_isSharedCheck_910_ == 0)
{
v___x_904_ = v_a_900_;
v_isShared_905_ = v_isSharedCheck_910_;
goto v_resetjp_903_;
}
else
{
lean_inc(v_snd_902_);
lean_inc(v_fst_901_);
lean_dec(v_a_900_);
v___x_904_ = lean_box(0);
v_isShared_905_ = v_isSharedCheck_910_;
goto v_resetjp_903_;
}
v_resetjp_903_:
{
lean_object* v___x_907_; 
lean_inc(v___y_868_);
if (v_isShared_905_ == 0)
{
lean_ctor_set_tag(v___x_904_, 1);
lean_ctor_set(v___x_904_, 1, v___y_868_);
v___x_907_ = v___x_904_;
goto v_reusejp_906_;
}
else
{
lean_object* v_reuseFailAlloc_909_; 
v_reuseFailAlloc_909_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_909_, 0, v_fst_901_);
lean_ctor_set(v_reuseFailAlloc_909_, 1, v___y_868_);
v___x_907_ = v_reuseFailAlloc_909_;
goto v_reusejp_906_;
}
v_reusejp_906_:
{
lean_object* v___x_908_; 
lean_inc(v___y_868_);
v___x_908_ = l_List_appendTR___redArg(v___y_868_, v___x_907_);
v___y_816_ = v___y_867_;
v___y_817_ = v_init_872_;
v___y_818_ = v___y_868_;
v___y_819_ = v___y_869_;
v___y_820_ = v___y_870_;
v_update_821_ = v___x_908_;
v___y_822_ = v_snd_902_;
goto v___jp_815_;
}
}
}
}
}
else
{
lean_dec(v_mu_871_);
lean_dec(v_fst_791_);
lean_inc(v___y_868_);
v___y_816_ = v___y_867_;
v___y_817_ = v_init_872_;
v___y_818_ = v___y_868_;
v___y_819_ = v___y_869_;
v___y_820_ = v___y_870_;
v_update_821_ = v___y_868_;
v___y_822_ = v___y_873_;
goto v___jp_815_;
}
}
v___jp_915_:
{
lean_object* v___x_929_; lean_object* v___x_930_; 
v___x_929_ = lean_box(0);
v___x_930_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__0___redArg(v___y_923_, v___y_925_, v___y_924_, v___y_926_, v___y_916_, v___y_920_, v___x_929_, v___y_928_);
if (lean_obj_tag(v___x_930_) == 0)
{
lean_dec(v_through_927_);
lean_dec(v___y_922_);
lean_dec(v___y_921_);
lean_dec(v___y_920_);
lean_dec(v___y_919_);
lean_dec(v___y_918_);
lean_dec(v_deviation_914_);
lean_dec_ref(v_deviationAxis_913_);
lean_dec_ref(v_op_560_);
return v___x_930_;
}
else
{
lean_object* v_a_931_; lean_object* v___x_933_; uint8_t v_isShared_934_; uint8_t v_isSharedCheck_954_; 
v_a_931_ = lean_ctor_get(v___x_930_, 0);
v_isSharedCheck_954_ = !lean_is_exclusive(v___x_930_);
if (v_isSharedCheck_954_ == 0)
{
v___x_933_ = v___x_930_;
v_isShared_934_ = v_isSharedCheck_954_;
goto v_resetjp_932_;
}
else
{
lean_inc(v_a_931_);
lean_dec(v___x_930_);
v___x_933_ = lean_box(0);
v_isShared_934_ = v_isSharedCheck_954_;
goto v_resetjp_932_;
}
v_resetjp_932_:
{
lean_object* v_fst_935_; lean_object* v_snd_936_; lean_object* v___x_938_; uint8_t v_isShared_939_; uint8_t v_isSharedCheck_953_; 
v_fst_935_ = lean_ctor_get(v_a_931_, 0);
v_snd_936_ = lean_ctor_get(v_a_931_, 1);
v_isSharedCheck_953_ = !lean_is_exclusive(v_a_931_);
if (v_isSharedCheck_953_ == 0)
{
v___x_938_ = v_a_931_;
v_isShared_939_ = v_isSharedCheck_953_;
goto v_resetjp_937_;
}
else
{
lean_inc(v_snd_936_);
lean_inc(v_fst_935_);
lean_dec(v_a_931_);
v___x_938_ = lean_box(0);
v_isShared_939_ = v_isSharedCheck_953_;
goto v_resetjp_937_;
}
v_resetjp_937_:
{
lean_object* v___x_941_; 
if (v_isShared_934_ == 0)
{
lean_ctor_set(v___x_933_, 0, v___y_922_);
v___x_941_ = v___x_933_;
goto v_reusejp_940_;
}
else
{
lean_object* v_reuseFailAlloc_952_; 
v_reuseFailAlloc_952_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_952_, 0, v___y_922_);
v___x_941_ = v_reuseFailAlloc_952_;
goto v_reusejp_940_;
}
v_reusejp_940_:
{
lean_object* v___x_943_; 
if (v_isShared_939_ == 0)
{
lean_ctor_set_tag(v___x_938_, 1);
lean_ctor_set(v___x_938_, 1, v___x_929_);
lean_ctor_set(v___x_938_, 0, v___y_921_);
v___x_943_ = v___x_938_;
goto v_reusejp_942_;
}
else
{
lean_object* v_reuseFailAlloc_951_; 
v_reuseFailAlloc_951_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_951_, 0, v___y_921_);
lean_ctor_set(v_reuseFailAlloc_951_, 1, v___x_929_);
v___x_943_ = v_reuseFailAlloc_951_;
goto v_reusejp_942_;
}
v_reusejp_942_:
{
lean_object* v___x_944_; lean_object* v___x_945_; lean_object* v___x_946_; 
v___x_944_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_944_, 0, v___x_941_);
lean_ctor_set(v___x_944_, 1, v___x_943_);
v___x_945_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__8));
v___x_946_ = lp_TensorEngine_List_filterMapTR_go___at___00TensorEngine_Rules_keep_spec__0(v___x_944_, v___x_945_);
if (lean_obj_tag(v___y_918_) == 0)
{
lean_dec(v_deviation_914_);
lean_dec_ref(v_deviationAxis_913_);
lean_inc(v___x_946_);
v___y_637_ = v___y_919_;
v___y_638_ = v___y_918_;
v___y_639_ = v___y_920_;
v___y_640_ = v_through_927_;
v___y_641_ = v_fst_935_;
v___y_642_ = v_snd_936_;
v___y_643_ = v___x_946_;
v___y_644_ = v___x_929_;
v___y_645_ = v___x_946_;
goto v___jp_636_;
}
else
{
if (v___y_917_ == 0)
{
lean_dec(v_deviation_914_);
lean_dec_ref(v_deviationAxis_913_);
lean_inc(v___x_946_);
v___y_637_ = v___y_919_;
v___y_638_ = v___y_918_;
v___y_639_ = v___y_920_;
v___y_640_ = v_through_927_;
v___y_641_ = v_fst_935_;
v___y_642_ = v_snd_936_;
v___y_643_ = v___x_946_;
v___y_644_ = v___x_929_;
v___y_645_ = v___x_946_;
goto v___jp_636_;
}
else
{
uint8_t v___x_947_; 
v___x_947_ = lean_string_dec_eq(v_deviationAxis_913_, v_streamAxis_706_);
lean_dec_ref(v_deviationAxis_913_);
if (v___x_947_ == 0)
{
lean_dec(v_deviation_914_);
lean_inc(v___x_946_);
v___y_637_ = v___y_919_;
v___y_638_ = v___y_918_;
v___y_639_ = v___y_920_;
v___y_640_ = v_through_927_;
v___y_641_ = v_fst_935_;
v___y_642_ = v_snd_936_;
v___y_643_ = v___x_946_;
v___y_644_ = v___x_929_;
v___y_645_ = v___x_946_;
goto v___jp_636_;
}
else
{
if (lean_obj_tag(v_deviation_914_) == 0)
{
lean_inc(v___x_946_);
v___y_637_ = v___y_919_;
v___y_638_ = v___y_918_;
v___y_639_ = v___y_920_;
v___y_640_ = v_through_927_;
v___y_641_ = v_fst_935_;
v___y_642_ = v_snd_936_;
v___y_643_ = v___x_946_;
v___y_644_ = v___x_929_;
v___y_645_ = v___x_946_;
goto v___jp_636_;
}
else
{
lean_object* v_val_948_; 
v_val_948_ = lean_ctor_get(v_deviation_914_, 0);
lean_inc(v_val_948_);
lean_dec_ref_known(v_deviation_914_, 1);
if (lean_obj_tag(v_val_948_) == 0)
{
v___y_637_ = v___y_919_;
v___y_638_ = v___y_918_;
v___y_639_ = v___y_920_;
v___y_640_ = v_through_927_;
v___y_641_ = v_fst_935_;
v___y_642_ = v_snd_936_;
v___y_643_ = v___x_946_;
v___y_644_ = v___x_929_;
v___y_645_ = v___x_929_;
goto v___jp_636_;
}
else
{
lean_object* v_val_949_; lean_object* v___x_950_; 
v_val_949_ = lean_ctor_get(v_val_948_, 0);
lean_inc(v_val_949_);
lean_dec_ref_known(v_val_948_, 1);
v___x_950_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_950_, 0, v_val_949_);
lean_ctor_set(v___x_950_, 1, v___x_929_);
v___y_637_ = v___y_919_;
v___y_638_ = v___y_918_;
v___y_639_ = v___y_920_;
v___y_640_ = v_through_927_;
v___y_641_ = v_fst_935_;
v___y_642_ = v_snd_936_;
v___y_643_ = v___x_946_;
v___y_644_ = v___x_929_;
v___y_645_ = v___x_950_;
goto v___jp_636_;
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
v___jp_955_:
{
lean_object* v___x_959_; uint8_t v___x_960_; 
v___x_959_ = lp_TensorEngine_TensorEngine_Rules_dropoutNoiseChannel(v_op_560_);
lean_dec_ref(v_op_560_);
v___x_960_ = lean_string_dec_eq(v_channel_912_, v___x_959_);
lean_dec_ref(v___x_959_);
lean_dec_ref(v_channel_912_);
if (v___x_960_ == 0)
{
lean_object* v___x_961_; 
lean_dec(v___y_956_);
lean_dec(v_fst_791_);
v___x_961_ = lean_box(0);
v___y_688_ = v_passed_957_;
v_own_689_ = v___x_961_;
v___y_690_ = v___y_958_;
goto v___jp_687_;
}
else
{
lean_object* v___x_962_; lean_object* v___x_963_; lean_object* v___x_964_; lean_object* v___x_965_; lean_object* v___x_966_; lean_object* v___x_967_; lean_object* v___x_968_; lean_object* v___x_969_; lean_object* v___x_970_; 
v___x_962_ = lp_TensorEngine_TensorEngine_Rules_Claims_DROPOUT__NOISE;
v___x_963_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__5));
v___x_964_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_964_, 0, v___x_963_);
lean_ctor_set(v___x_964_, 1, v_fst_791_);
v___x_965_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__9));
v___x_966_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_966_, 0, v___x_965_);
lean_ctor_set(v___x_966_, 1, v___y_956_);
v___x_967_ = lean_box(0);
v___x_968_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_968_, 0, v___x_966_);
lean_ctor_set(v___x_968_, 1, v___x_967_);
v___x_969_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_969_, 0, v___x_964_);
lean_ctor_set(v___x_969_, 1, v___x_968_);
v___x_970_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_962_, v___x_969_, v___y_958_);
lean_dec_ref_known(v___x_969_, 2);
if (lean_obj_tag(v___x_970_) == 0)
{
lean_dec(v_passed_957_);
return v___x_970_;
}
else
{
lean_object* v_a_971_; lean_object* v_fst_972_; lean_object* v_snd_973_; 
v_a_971_ = lean_ctor_get(v___x_970_, 0);
lean_inc(v_a_971_);
lean_dec_ref_known(v___x_970_, 1);
v_fst_972_ = lean_ctor_get(v_a_971_, 0);
lean_inc(v_fst_972_);
v_snd_973_ = lean_ctor_get(v_a_971_, 1);
lean_inc(v_snd_973_);
lean_dec(v_a_971_);
v___y_688_ = v_passed_957_;
v_own_689_ = v_fst_972_;
v___y_690_ = v_snd_973_;
goto v___jp_687_;
}
}
}
v___jp_974_:
{
if (v___y_986_ == 0)
{
lean_object* v___x_987_; lean_object* v___x_988_; 
v___x_987_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__10));
lean_inc(v_depth_699_);
v___x_988_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_depth_699_, v___x_987_, v___y_979_);
if (lean_obj_tag(v___x_988_) == 0)
{
lean_object* v_a_989_; lean_object* v___x_991_; uint8_t v_isShared_992_; uint8_t v_isSharedCheck_996_; 
lean_dec(v___y_985_);
lean_dec(v___y_984_);
lean_dec(v___y_983_);
lean_dec(v___y_982_);
lean_dec(v___y_981_);
lean_dec(v___y_980_);
lean_dec(v___y_977_);
lean_dec(v___y_976_);
lean_dec(v___y_975_);
lean_dec(v_deviation_914_);
lean_dec_ref(v_deviationAxis_913_);
lean_dec_ref(v_channel_912_);
lean_dec_ref(v_assumptions_911_);
lean_dec_ref(v_op_560_);
v_a_989_ = lean_ctor_get(v___x_988_, 0);
v_isSharedCheck_996_ = !lean_is_exclusive(v___x_988_);
if (v_isSharedCheck_996_ == 0)
{
v___x_991_ = v___x_988_;
v_isShared_992_ = v_isSharedCheck_996_;
goto v_resetjp_990_;
}
else
{
lean_inc(v_a_989_);
lean_dec(v___x_988_);
v___x_991_ = lean_box(0);
v_isShared_992_ = v_isSharedCheck_996_;
goto v_resetjp_990_;
}
v_resetjp_990_:
{
lean_object* v___x_994_; 
if (v_isShared_992_ == 0)
{
v___x_994_ = v___x_991_;
goto v_reusejp_993_;
}
else
{
lean_object* v_reuseFailAlloc_995_; 
v_reuseFailAlloc_995_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_995_, 0, v_a_989_);
v___x_994_ = v_reuseFailAlloc_995_;
goto v_reusejp_993_;
}
v_reusejp_993_:
{
return v___x_994_;
}
}
}
else
{
lean_object* v_a_997_; lean_object* v_fst_998_; lean_object* v_snd_999_; lean_object* v___x_1001_; uint8_t v_isShared_1002_; uint8_t v_isSharedCheck_1028_; 
v_a_997_ = lean_ctor_get(v___x_988_, 0);
lean_inc(v_a_997_);
lean_dec_ref_known(v___x_988_, 1);
v_fst_998_ = lean_ctor_get(v_a_997_, 0);
v_snd_999_ = lean_ctor_get(v_a_997_, 1);
v_isSharedCheck_1028_ = !lean_is_exclusive(v_a_997_);
if (v_isSharedCheck_1028_ == 0)
{
v___x_1001_ = v_a_997_;
v_isShared_1002_ = v_isSharedCheck_1028_;
goto v_resetjp_1000_;
}
else
{
lean_inc(v_snd_999_);
lean_inc(v_fst_998_);
lean_dec(v_a_997_);
v___x_1001_ = lean_box(0);
v_isShared_1002_ = v_isSharedCheck_1028_;
goto v_resetjp_1000_;
}
v_resetjp_1000_:
{
lean_object* v___x_1003_; lean_object* v___x_1004_; lean_object* v___x_1005_; 
v___x_1003_ = lp_TensorEngine_TensorEngine_Rules_opDepthCoherencePolicy(v_op_560_, v_assumptions_911_, v_channel_912_);
lean_dec_ref(v_channel_912_);
lean_dec_ref(v_assumptions_911_);
v___x_1004_ = lean_box(0);
v___x_1005_ = lp_TensorEngine_TensorEngine_Rules_sumGains(v_fst_998_, v___x_1003_, v___x_1004_, v_snd_999_);
if (lean_obj_tag(v___x_1005_) == 0)
{
lean_del_object(v___x_1001_);
lean_dec(v___y_985_);
lean_dec(v___y_984_);
lean_dec(v___y_983_);
lean_dec(v___y_982_);
lean_dec(v___y_981_);
lean_dec(v___y_980_);
lean_dec(v___y_977_);
lean_dec(v___y_976_);
lean_dec(v___y_975_);
lean_dec(v_deviation_914_);
lean_dec_ref(v_deviationAxis_913_);
lean_dec_ref(v_op_560_);
return v___x_1005_;
}
else
{
lean_object* v_a_1006_; 
v_a_1006_ = lean_ctor_get(v___x_1005_, 0);
lean_inc(v_a_1006_);
lean_dec_ref_known(v___x_1005_, 1);
if (lean_obj_tag(v___y_981_) == 0)
{
lean_object* v_fst_1007_; lean_object* v_snd_1008_; 
lean_del_object(v___x_1001_);
v_fst_1007_ = lean_ctor_get(v_a_1006_, 0);
lean_inc(v_fst_1007_);
v_snd_1008_ = lean_ctor_get(v_a_1006_, 1);
lean_inc(v_snd_1008_);
lean_dec(v_a_1006_);
v___y_916_ = v___y_975_;
v___y_917_ = v___y_978_;
v___y_918_ = v___y_977_;
v___y_919_ = v___y_976_;
v___y_920_ = v_fst_1007_;
v___y_921_ = v___y_981_;
v___y_922_ = v___y_980_;
v___y_923_ = v___y_982_;
v___y_924_ = v___y_984_;
v___y_925_ = v___y_983_;
v___y_926_ = v___y_985_;
v_through_927_ = v___x_1004_;
v___y_928_ = v_snd_1008_;
goto v___jp_915_;
}
else
{
lean_object* v_fst_1009_; lean_object* v_snd_1010_; lean_object* v___x_1012_; uint8_t v_isShared_1013_; uint8_t v_isSharedCheck_1027_; 
v_fst_1009_ = lean_ctor_get(v_a_1006_, 0);
v_snd_1010_ = lean_ctor_get(v_a_1006_, 1);
v_isSharedCheck_1027_ = !lean_is_exclusive(v_a_1006_);
if (v_isSharedCheck_1027_ == 0)
{
v___x_1012_ = v_a_1006_;
v_isShared_1013_ = v_isSharedCheck_1027_;
goto v_resetjp_1011_;
}
else
{
lean_inc(v_snd_1010_);
lean_inc(v_fst_1009_);
lean_dec(v_a_1006_);
v___x_1012_ = lean_box(0);
v_isShared_1013_ = v_isSharedCheck_1027_;
goto v_resetjp_1011_;
}
v_resetjp_1011_:
{
lean_object* v_val_1014_; lean_object* v___x_1015_; lean_object* v___x_1016_; lean_object* v___x_1018_; 
v_val_1014_ = lean_ctor_get(v___y_981_, 0);
v___x_1015_ = lp_TensorEngine_TensorEngine_Rules_Claims_COLUMN__SUBSTOCHASTIC__TRANSPORT;
v___x_1016_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__5));
lean_inc(v_val_1014_);
if (v_isShared_1013_ == 0)
{
lean_ctor_set(v___x_1012_, 1, v_val_1014_);
lean_ctor_set(v___x_1012_, 0, v___x_1016_);
v___x_1018_ = v___x_1012_;
goto v_reusejp_1017_;
}
else
{
lean_object* v_reuseFailAlloc_1026_; 
v_reuseFailAlloc_1026_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1026_, 0, v___x_1016_);
lean_ctor_set(v_reuseFailAlloc_1026_, 1, v_val_1014_);
v___x_1018_ = v_reuseFailAlloc_1026_;
goto v_reusejp_1017_;
}
v_reusejp_1017_:
{
lean_object* v___x_1020_; 
if (v_isShared_1002_ == 0)
{
lean_ctor_set_tag(v___x_1001_, 1);
lean_ctor_set(v___x_1001_, 1, v___x_1004_);
lean_ctor_set(v___x_1001_, 0, v___x_1018_);
v___x_1020_ = v___x_1001_;
goto v_reusejp_1019_;
}
else
{
lean_object* v_reuseFailAlloc_1025_; 
v_reuseFailAlloc_1025_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1025_, 0, v___x_1018_);
lean_ctor_set(v_reuseFailAlloc_1025_, 1, v___x_1004_);
v___x_1020_ = v_reuseFailAlloc_1025_;
goto v_reusejp_1019_;
}
v_reusejp_1019_:
{
lean_object* v___x_1021_; 
v___x_1021_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_1015_, v___x_1020_, v_snd_1010_);
lean_dec_ref(v___x_1020_);
if (lean_obj_tag(v___x_1021_) == 0)
{
lean_dec(v_fst_1009_);
lean_dec_ref_known(v___y_981_, 1);
lean_dec(v___y_985_);
lean_dec(v___y_984_);
lean_dec(v___y_983_);
lean_dec(v___y_982_);
lean_dec(v___y_980_);
lean_dec(v___y_977_);
lean_dec(v___y_976_);
lean_dec(v___y_975_);
lean_dec(v_deviation_914_);
lean_dec_ref(v_deviationAxis_913_);
lean_dec_ref(v_op_560_);
return v___x_1021_;
}
else
{
lean_object* v_a_1022_; lean_object* v_fst_1023_; lean_object* v_snd_1024_; 
v_a_1022_ = lean_ctor_get(v___x_1021_, 0);
lean_inc(v_a_1022_);
lean_dec_ref_known(v___x_1021_, 1);
v_fst_1023_ = lean_ctor_get(v_a_1022_, 0);
lean_inc(v_fst_1023_);
v_snd_1024_ = lean_ctor_get(v_a_1022_, 1);
lean_inc(v_snd_1024_);
lean_dec(v_a_1022_);
v___y_916_ = v___y_975_;
v___y_917_ = v___y_978_;
v___y_918_ = v___y_977_;
v___y_919_ = v___y_976_;
v___y_920_ = v_fst_1009_;
v___y_921_ = v___y_981_;
v___y_922_ = v___y_980_;
v___y_923_ = v___y_982_;
v___y_924_ = v___y_984_;
v___y_925_ = v___y_983_;
v___y_926_ = v___y_985_;
v_through_927_ = v_fst_1023_;
v___y_928_ = v_snd_1024_;
goto v___jp_915_;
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
lean_dec(v_deviation_914_);
lean_dec_ref(v_deviationAxis_913_);
lean_dec_ref(v_channel_912_);
lean_dec_ref(v_assumptions_911_);
if (lean_obj_tag(v___y_981_) == 0)
{
lean_object* v___x_1029_; 
v___x_1029_ = lean_box(0);
v___y_607_ = v___y_975_;
v___y_608_ = v___y_977_;
v___y_609_ = v___y_976_;
v___y_610_ = v___y_981_;
v___y_611_ = v___y_980_;
v___y_612_ = v___y_982_;
v___y_613_ = v___y_984_;
v___y_614_ = v___y_983_;
v___y_615_ = v___y_985_;
v_terms_616_ = v___x_1029_;
v___y_617_ = v___y_979_;
goto v___jp_606_;
}
else
{
lean_object* v_val_1030_; lean_object* v___x_1031_; lean_object* v___x_1032_; lean_object* v___x_1033_; lean_object* v___x_1034_; lean_object* v___x_1035_; lean_object* v___x_1036_; 
v_val_1030_ = lean_ctor_get(v___y_981_, 0);
v___x_1031_ = lp_TensorEngine_TensorEngine_Rules_Claims_COLUMN__SUBSTOCHASTIC__TRANSPORT;
v___x_1032_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__5));
lean_inc(v_val_1030_);
v___x_1033_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1033_, 0, v___x_1032_);
lean_ctor_set(v___x_1033_, 1, v_val_1030_);
v___x_1034_ = lean_box(0);
v___x_1035_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1035_, 0, v___x_1033_);
lean_ctor_set(v___x_1035_, 1, v___x_1034_);
v___x_1036_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_1031_, v___x_1035_, v___y_979_);
lean_dec_ref_known(v___x_1035_, 2);
if (lean_obj_tag(v___x_1036_) == 0)
{
lean_dec_ref_known(v___y_981_, 1);
lean_dec(v___y_985_);
lean_dec(v___y_984_);
lean_dec(v___y_983_);
lean_dec(v___y_982_);
lean_dec(v___y_980_);
lean_dec(v___y_977_);
lean_dec(v___y_976_);
lean_dec(v___y_975_);
lean_dec_ref(v_op_560_);
return v___x_1036_;
}
else
{
lean_object* v_a_1037_; lean_object* v_fst_1038_; lean_object* v_snd_1039_; 
v_a_1037_ = lean_ctor_get(v___x_1036_, 0);
lean_inc(v_a_1037_);
lean_dec_ref_known(v___x_1036_, 1);
v_fst_1038_ = lean_ctor_get(v_a_1037_, 0);
lean_inc(v_fst_1038_);
v_snd_1039_ = lean_ctor_get(v_a_1037_, 1);
lean_inc(v_snd_1039_);
lean_dec(v_a_1037_);
v___y_607_ = v___y_975_;
v___y_608_ = v___y_977_;
v___y_609_ = v___y_976_;
v___y_610_ = v___y_981_;
v___y_611_ = v___y_980_;
v___y_612_ = v___y_982_;
v___y_613_ = v___y_984_;
v___y_614_ = v___y_983_;
v___y_615_ = v___y_985_;
v_terms_616_ = v_fst_1038_;
v___y_617_ = v_snd_1039_;
goto v___jp_606_;
}
}
}
}
v___jp_1040_:
{
lean_object* v___x_1050_; lean_object* v___x_1051_; 
v___x_1050_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__11));
lean_inc(v_keySize_702_);
v___x_1051_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_keySize_702_, v___x_1050_, v___y_1042_);
if (lean_obj_tag(v___x_1051_) == 0)
{
lean_object* v_a_1052_; lean_object* v___x_1054_; uint8_t v_isShared_1055_; uint8_t v_isSharedCheck_1059_; 
lean_dec(v___y_1049_);
lean_dec(v___y_1045_);
lean_dec(v___y_1044_);
lean_dec(v___y_1043_);
lean_dec_ref(v_assumptions_911_);
lean_dec(v_dxs_562_);
lean_dec_ref(v_op_560_);
v_a_1052_ = lean_ctor_get(v___x_1051_, 0);
v_isSharedCheck_1059_ = !lean_is_exclusive(v___x_1051_);
if (v_isSharedCheck_1059_ == 0)
{
v___x_1054_ = v___x_1051_;
v_isShared_1055_ = v_isSharedCheck_1059_;
goto v_resetjp_1053_;
}
else
{
lean_inc(v_a_1052_);
lean_dec(v___x_1051_);
v___x_1054_ = lean_box(0);
v_isShared_1055_ = v_isSharedCheck_1059_;
goto v_resetjp_1053_;
}
v_resetjp_1053_:
{
lean_object* v___x_1057_; 
if (v_isShared_1055_ == 0)
{
v___x_1057_ = v___x_1054_;
goto v_reusejp_1056_;
}
else
{
lean_object* v_reuseFailAlloc_1058_; 
v_reuseFailAlloc_1058_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1058_, 0, v_a_1052_);
v___x_1057_ = v_reuseFailAlloc_1058_;
goto v_reusejp_1056_;
}
v_reusejp_1056_:
{
return v___x_1057_;
}
}
}
else
{
lean_object* v_a_1060_; lean_object* v_fst_1061_; lean_object* v_snd_1062_; lean_object* v___x_1064_; uint8_t v_isShared_1065_; uint8_t v_isSharedCheck_1178_; 
v_a_1060_ = lean_ctor_get(v___x_1051_, 0);
lean_inc(v_a_1060_);
lean_dec_ref_known(v___x_1051_, 1);
v_fst_1061_ = lean_ctor_get(v_a_1060_, 0);
v_snd_1062_ = lean_ctor_get(v_a_1060_, 1);
v_isSharedCheck_1178_ = !lean_is_exclusive(v_a_1060_);
if (v_isSharedCheck_1178_ == 0)
{
v___x_1064_ = v_a_1060_;
v_isShared_1065_ = v_isSharedCheck_1178_;
goto v_resetjp_1063_;
}
else
{
lean_inc(v_snd_1062_);
lean_inc(v_fst_1061_);
lean_dec(v_a_1060_);
v___x_1064_ = lean_box(0);
v_isShared_1065_ = v_isSharedCheck_1178_;
goto v_resetjp_1063_;
}
v_resetjp_1063_:
{
lean_object* v___x_1066_; lean_object* v___x_1067_; 
v___x_1066_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__12));
lean_inc(v_memory_703_);
v___x_1067_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_memory_703_, v___x_1066_, v_snd_1062_);
if (lean_obj_tag(v___x_1067_) == 0)
{
lean_object* v_a_1068_; lean_object* v___x_1070_; uint8_t v_isShared_1071_; uint8_t v_isSharedCheck_1075_; 
lean_del_object(v___x_1064_);
lean_dec(v_fst_1061_);
lean_dec(v___y_1049_);
lean_dec(v___y_1045_);
lean_dec(v___y_1044_);
lean_dec(v___y_1043_);
lean_dec_ref(v_assumptions_911_);
lean_dec(v_dxs_562_);
lean_dec_ref(v_op_560_);
v_a_1068_ = lean_ctor_get(v___x_1067_, 0);
v_isSharedCheck_1075_ = !lean_is_exclusive(v___x_1067_);
if (v_isSharedCheck_1075_ == 0)
{
v___x_1070_ = v___x_1067_;
v_isShared_1071_ = v_isSharedCheck_1075_;
goto v_resetjp_1069_;
}
else
{
lean_inc(v_a_1068_);
lean_dec(v___x_1067_);
v___x_1070_ = lean_box(0);
v_isShared_1071_ = v_isSharedCheck_1075_;
goto v_resetjp_1069_;
}
v_resetjp_1069_:
{
lean_object* v___x_1073_; 
if (v_isShared_1071_ == 0)
{
v___x_1073_ = v___x_1070_;
goto v_reusejp_1072_;
}
else
{
lean_object* v_reuseFailAlloc_1074_; 
v_reuseFailAlloc_1074_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1074_, 0, v_a_1068_);
v___x_1073_ = v_reuseFailAlloc_1074_;
goto v_reusejp_1072_;
}
v_reusejp_1072_:
{
return v___x_1073_;
}
}
}
else
{
lean_object* v_a_1076_; lean_object* v_fst_1077_; lean_object* v_snd_1078_; lean_object* v___x_1080_; uint8_t v_isShared_1081_; uint8_t v_isSharedCheck_1177_; 
v_a_1076_ = lean_ctor_get(v___x_1067_, 0);
lean_inc(v_a_1076_);
lean_dec_ref_known(v___x_1067_, 1);
v_fst_1077_ = lean_ctor_get(v_a_1076_, 0);
v_snd_1078_ = lean_ctor_get(v_a_1076_, 1);
v_isSharedCheck_1177_ = !lean_is_exclusive(v_a_1076_);
if (v_isSharedCheck_1177_ == 0)
{
v___x_1080_ = v_a_1076_;
v_isShared_1081_ = v_isSharedCheck_1177_;
goto v_resetjp_1079_;
}
else
{
lean_inc(v_snd_1078_);
lean_inc(v_fst_1077_);
lean_dec(v_a_1076_);
v___x_1080_ = lean_box(0);
v_isShared_1081_ = v_isSharedCheck_1177_;
goto v_resetjp_1079_;
}
v_resetjp_1079_:
{
lean_object* v_activationAlignment_1082_; lean_object* v___x_1083_; 
v_activationAlignment_1082_ = lean_ctor_get(v_assumptions_911_, 3);
lean_inc_ref_n(v_activationAlignment_1082_, 2);
lean_dec_ref(v_assumptions_911_);
v___x_1083_ = lp_TensorEngine_TensorEngine_Rules_alignedGain(v_fst_1061_, v_activationAlignment_1082_, v_snd_1078_);
if (lean_obj_tag(v___x_1083_) == 0)
{
lean_object* v_a_1084_; lean_object* v___x_1086_; uint8_t v_isShared_1087_; uint8_t v_isSharedCheck_1091_; 
lean_dec_ref(v_activationAlignment_1082_);
lean_del_object(v___x_1080_);
lean_dec(v_fst_1077_);
lean_del_object(v___x_1064_);
lean_dec(v___y_1049_);
lean_dec(v___y_1045_);
lean_dec(v___y_1044_);
lean_dec(v___y_1043_);
lean_dec(v_dxs_562_);
lean_dec_ref(v_op_560_);
v_a_1084_ = lean_ctor_get(v___x_1083_, 0);
v_isSharedCheck_1091_ = !lean_is_exclusive(v___x_1083_);
if (v_isSharedCheck_1091_ == 0)
{
v___x_1086_ = v___x_1083_;
v_isShared_1087_ = v_isSharedCheck_1091_;
goto v_resetjp_1085_;
}
else
{
lean_inc(v_a_1084_);
lean_dec(v___x_1083_);
v___x_1086_ = lean_box(0);
v_isShared_1087_ = v_isSharedCheck_1091_;
goto v_resetjp_1085_;
}
v_resetjp_1085_:
{
lean_object* v___x_1089_; 
if (v_isShared_1087_ == 0)
{
v___x_1089_ = v___x_1086_;
goto v_reusejp_1088_;
}
else
{
lean_object* v_reuseFailAlloc_1090_; 
v_reuseFailAlloc_1090_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1090_, 0, v_a_1084_);
v___x_1089_ = v_reuseFailAlloc_1090_;
goto v_reusejp_1088_;
}
v_reusejp_1088_:
{
return v___x_1089_;
}
}
}
else
{
lean_object* v_a_1092_; lean_object* v_fst_1093_; lean_object* v_snd_1094_; lean_object* v___x_1096_; uint8_t v_isShared_1097_; uint8_t v_isSharedCheck_1176_; 
v_a_1092_ = lean_ctor_get(v___x_1083_, 0);
lean_inc(v_a_1092_);
lean_dec_ref_known(v___x_1083_, 1);
v_fst_1093_ = lean_ctor_get(v_a_1092_, 0);
v_snd_1094_ = lean_ctor_get(v_a_1092_, 1);
v_isSharedCheck_1176_ = !lean_is_exclusive(v_a_1092_);
if (v_isSharedCheck_1176_ == 0)
{
v___x_1096_ = v_a_1092_;
v_isShared_1097_ = v_isSharedCheck_1176_;
goto v_resetjp_1095_;
}
else
{
lean_inc(v_snd_1094_);
lean_inc(v_fst_1093_);
lean_dec(v_a_1092_);
v___x_1096_ = lean_box(0);
v_isShared_1097_ = v_isSharedCheck_1176_;
goto v_resetjp_1095_;
}
v_resetjp_1095_:
{
lean_object* v___x_1098_; lean_object* v___x_1100_; 
v___x_1098_ = lp_TensorEngine_TensorEngine_Rules_memoryGain(v_fst_1077_, v_activationAlignment_1082_);
lean_dec_ref(v_activationAlignment_1082_);
lean_inc(v___y_1049_);
lean_inc_ref(v___y_1041_);
if (v_isShared_1097_ == 0)
{
lean_ctor_set(v___x_1096_, 1, v___y_1049_);
lean_ctor_set(v___x_1096_, 0, v___y_1041_);
v___x_1100_ = v___x_1096_;
goto v_reusejp_1099_;
}
else
{
lean_object* v_reuseFailAlloc_1175_; 
v_reuseFailAlloc_1175_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1175_, 0, v___y_1041_);
lean_ctor_set(v_reuseFailAlloc_1175_, 1, v___y_1049_);
v___x_1100_ = v_reuseFailAlloc_1175_;
goto v_reusejp_1099_;
}
v_reusejp_1099_:
{
lean_object* v___x_1102_; 
lean_inc(v___y_1044_);
lean_inc_ref(v___y_1047_);
if (v_isShared_1081_ == 0)
{
lean_ctor_set(v___x_1080_, 1, v___y_1044_);
lean_ctor_set(v___x_1080_, 0, v___y_1047_);
v___x_1102_ = v___x_1080_;
goto v_reusejp_1101_;
}
else
{
lean_object* v_reuseFailAlloc_1174_; 
v_reuseFailAlloc_1174_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1174_, 0, v___y_1047_);
lean_ctor_set(v_reuseFailAlloc_1174_, 1, v___y_1044_);
v___x_1102_ = v_reuseFailAlloc_1174_;
goto v_reusejp_1101_;
}
v_reusejp_1101_:
{
lean_object* v___x_1104_; 
lean_inc(v___y_1043_);
lean_inc_ref(v___y_1046_);
if (v_isShared_1065_ == 0)
{
lean_ctor_set(v___x_1064_, 1, v___y_1043_);
lean_ctor_set(v___x_1064_, 0, v___y_1046_);
v___x_1104_ = v___x_1064_;
goto v_reusejp_1103_;
}
else
{
lean_object* v_reuseFailAlloc_1173_; 
v_reuseFailAlloc_1173_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1173_, 0, v___y_1046_);
lean_ctor_set(v_reuseFailAlloc_1173_, 1, v___y_1043_);
v___x_1104_ = v_reuseFailAlloc_1173_;
goto v_reusejp_1103_;
}
v_reusejp_1103_:
{
lean_object* v___x_1105_; lean_object* v___x_1106_; lean_object* v___x_1107_; lean_object* v___x_1108_; lean_object* v___x_1109_; lean_object* v___x_1110_; lean_object* v___x_1111_; lean_object* v___x_1112_; lean_object* v___x_1113_; lean_object* v___x_1114_; lean_object* v___x_1115_; lean_object* v___x_1116_; lean_object* v___x_1117_; lean_object* v___x_1118_; lean_object* v___x_1119_; lean_object* v___x_1120_; lean_object* v___x_1121_; 
lean_inc(v___y_1045_);
lean_inc_ref_n(v___y_1048_, 2);
v___x_1105_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1105_, 0, v___y_1048_);
lean_ctor_set(v___x_1105_, 1, v___y_1045_);
v___x_1106_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__13));
lean_inc(v_fst_1093_);
v___x_1107_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1107_, 0, v___x_1106_);
lean_ctor_set(v___x_1107_, 1, v_fst_1093_);
v___x_1108_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__14));
lean_inc(v___x_1098_);
v___x_1109_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1109_, 0, v___x_1108_);
lean_ctor_set(v___x_1109_, 1, v___x_1098_);
v___x_1110_ = lean_box(0);
v___x_1111_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1111_, 0, v___x_1109_);
lean_ctor_set(v___x_1111_, 1, v___x_1110_);
v___x_1112_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1112_, 0, v___x_1107_);
lean_ctor_set(v___x_1112_, 1, v___x_1111_);
v___x_1113_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1113_, 0, v___x_1105_);
lean_ctor_set(v___x_1113_, 1, v___x_1112_);
v___x_1114_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1114_, 0, v___x_1104_);
lean_ctor_set(v___x_1114_, 1, v___x_1113_);
v___x_1115_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1115_, 0, v___x_1102_);
lean_ctor_set(v___x_1115_, 1, v___x_1114_);
v___x_1116_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1116_, 0, v___x_1100_);
lean_ctor_set(v___x_1116_, 1, v___x_1115_);
lean_inc_ref(v___y_1041_);
v___x_1117_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1117_, 0, v___y_1041_);
lean_ctor_set(v___x_1117_, 1, v___x_1110_);
v___x_1118_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1118_, 0, v___y_1048_);
lean_ctor_set(v___x_1118_, 1, v___x_1117_);
lean_inc_ref(v___y_1046_);
v___x_1119_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1119_, 0, v___y_1046_);
lean_ctor_set(v___x_1119_, 1, v___x_1118_);
lean_inc_ref(v___y_1047_);
v___x_1120_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1120_, 0, v___y_1047_);
lean_ctor_set(v___x_1120_, 1, v___x_1119_);
lean_inc(v_dxs_562_);
lean_inc_ref(v_op_560_);
v___x_1121_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__3___redArg(v_kind_694_, v_op_560_, v_dxs_562_, v___x_1116_, v___x_1120_, v___x_1120_, v___x_1110_, v_snd_1094_);
lean_dec_ref_known(v___x_1120_, 2);
if (lean_obj_tag(v___x_1121_) == 0)
{
lean_dec(v___x_1098_);
lean_dec(v_fst_1093_);
lean_dec(v___y_1049_);
lean_dec(v___y_1045_);
lean_dec(v___y_1044_);
lean_dec(v___y_1043_);
lean_dec(v_dxs_562_);
lean_dec_ref(v_op_560_);
return v___x_1121_;
}
else
{
lean_object* v_a_1122_; lean_object* v_fst_1123_; lean_object* v_snd_1124_; lean_object* v___x_1126_; uint8_t v_isShared_1127_; uint8_t v_isSharedCheck_1172_; 
v_a_1122_ = lean_ctor_get(v___x_1121_, 0);
lean_inc(v_a_1122_);
lean_dec_ref_known(v___x_1121_, 1);
v_fst_1123_ = lean_ctor_get(v_a_1122_, 0);
v_snd_1124_ = lean_ctor_get(v_a_1122_, 1);
v_isSharedCheck_1172_ = !lean_is_exclusive(v_a_1122_);
if (v_isSharedCheck_1172_ == 0)
{
v___x_1126_ = v_a_1122_;
v_isShared_1127_ = v_isSharedCheck_1172_;
goto v_resetjp_1125_;
}
else
{
lean_inc(v_snd_1124_);
lean_inc(v_fst_1123_);
lean_dec(v_a_1122_);
v___x_1126_ = lean_box(0);
v_isShared_1127_ = v_isSharedCheck_1172_;
goto v_resetjp_1125_;
}
v_resetjp_1125_:
{
lean_object* v___x_1128_; lean_object* v___x_1129_; lean_object* v___x_1131_; 
v___x_1128_ = lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__STATE__BOUND;
v___x_1129_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__15));
lean_inc(v___x_1098_);
if (v_isShared_1127_ == 0)
{
lean_ctor_set(v___x_1126_, 1, v___x_1098_);
lean_ctor_set(v___x_1126_, 0, v___x_1129_);
v___x_1131_ = v___x_1126_;
goto v_reusejp_1130_;
}
else
{
lean_object* v_reuseFailAlloc_1171_; 
v_reuseFailAlloc_1171_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1171_, 0, v___x_1129_);
lean_ctor_set(v_reuseFailAlloc_1171_, 1, v___x_1098_);
v___x_1131_ = v_reuseFailAlloc_1171_;
goto v_reusejp_1130_;
}
v_reusejp_1130_:
{
lean_object* v___x_1132_; lean_object* v___x_1133_; lean_object* v___x_1134_; lean_object* v___x_1135_; lean_object* v___x_1136_; lean_object* v___x_1137_; lean_object* v___x_1138_; 
v___x_1132_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__16));
lean_inc(v___y_1043_);
lean_inc(v___y_1049_);
v___x_1133_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v___y_1049_, v___y_1043_);
v___x_1134_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v___x_1133_, v___y_1045_);
v___x_1135_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1135_, 0, v___x_1132_);
lean_ctor_set(v___x_1135_, 1, v___x_1134_);
v___x_1136_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1136_, 0, v___x_1135_);
lean_ctor_set(v___x_1136_, 1, v___x_1110_);
v___x_1137_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1137_, 0, v___x_1131_);
lean_ctor_set(v___x_1137_, 1, v___x_1136_);
v___x_1138_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_1128_, v___x_1137_, v_snd_1124_);
lean_dec_ref_known(v___x_1137_, 2);
if (lean_obj_tag(v___x_1138_) == 0)
{
lean_dec(v_fst_1123_);
lean_dec(v___x_1098_);
lean_dec(v_fst_1093_);
lean_dec(v___y_1049_);
lean_dec(v___y_1044_);
lean_dec(v___y_1043_);
lean_dec(v_dxs_562_);
lean_dec_ref(v_op_560_);
return v___x_1138_;
}
else
{
lean_object* v_a_1139_; lean_object* v_fst_1140_; lean_object* v_snd_1141_; lean_object* v___x_1142_; lean_object* v___x_1143_; 
v_a_1139_ = lean_ctor_get(v___x_1138_, 0);
lean_inc(v_a_1139_);
lean_dec_ref_known(v___x_1138_, 1);
v_fst_1140_ = lean_ctor_get(v_a_1139_, 0);
lean_inc(v_fst_1140_);
v_snd_1141_ = lean_ctor_get(v_a_1139_, 1);
lean_inc(v_snd_1141_);
lean_dec(v_a_1139_);
v___x_1142_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__17));
v___x_1143_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_fst_1140_, v___x_730_, v___x_1142_, v_snd_1141_);
lean_dec(v_fst_1140_);
if (lean_obj_tag(v___x_1143_) == 0)
{
lean_object* v_a_1144_; lean_object* v___x_1146_; uint8_t v_isShared_1147_; uint8_t v_isSharedCheck_1151_; 
lean_dec(v_fst_1123_);
lean_dec(v___x_1098_);
lean_dec(v_fst_1093_);
lean_dec(v___y_1049_);
lean_dec(v___y_1044_);
lean_dec(v___y_1043_);
lean_dec(v_dxs_562_);
lean_dec_ref(v_op_560_);
v_a_1144_ = lean_ctor_get(v___x_1143_, 0);
v_isSharedCheck_1151_ = !lean_is_exclusive(v___x_1143_);
if (v_isSharedCheck_1151_ == 0)
{
v___x_1146_ = v___x_1143_;
v_isShared_1147_ = v_isSharedCheck_1151_;
goto v_resetjp_1145_;
}
else
{
lean_inc(v_a_1144_);
lean_dec(v___x_1143_);
v___x_1146_ = lean_box(0);
v_isShared_1147_ = v_isSharedCheck_1151_;
goto v_resetjp_1145_;
}
v_resetjp_1145_:
{
lean_object* v___x_1149_; 
if (v_isShared_1147_ == 0)
{
v___x_1149_ = v___x_1146_;
goto v_reusejp_1148_;
}
else
{
lean_object* v_reuseFailAlloc_1150_; 
v_reuseFailAlloc_1150_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1150_, 0, v_a_1144_);
v___x_1149_ = v_reuseFailAlloc_1150_;
goto v_reusejp_1148_;
}
v_reusejp_1148_:
{
return v___x_1149_;
}
}
}
else
{
lean_object* v_a_1152_; lean_object* v_fst_1153_; lean_object* v_snd_1154_; lean_object* v___x_1156_; uint8_t v_isShared_1157_; uint8_t v_isSharedCheck_1170_; 
v_a_1152_ = lean_ctor_get(v___x_1143_, 0);
lean_inc(v_a_1152_);
lean_dec_ref_known(v___x_1143_, 1);
v_fst_1153_ = lean_ctor_get(v_a_1152_, 0);
v_snd_1154_ = lean_ctor_get(v_a_1152_, 1);
v_isSharedCheck_1170_ = !lean_is_exclusive(v_a_1152_);
if (v_isSharedCheck_1170_ == 0)
{
v___x_1156_ = v_a_1152_;
v_isShared_1157_ = v_isSharedCheck_1170_;
goto v_resetjp_1155_;
}
else
{
lean_inc(v_snd_1154_);
lean_inc(v_fst_1153_);
lean_dec(v_a_1152_);
v___x_1156_ = lean_box(0);
v_isShared_1157_ = v_isSharedCheck_1170_;
goto v_resetjp_1155_;
}
v_resetjp_1155_:
{
lean_object* v___x_1158_; lean_object* v___x_1159_; 
v___x_1158_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__18));
lean_inc(v_dxs_562_);
lean_inc_ref(v_op_560_);
v___x_1159_ = lp_TensorEngine_TensorEngine_Rules_slot___redArg(v_op_560_, v_dxs_562_, v___x_1158_);
if (lean_obj_tag(v___x_1159_) == 0)
{
lean_del_object(v___x_1156_);
v___y_708_ = v_fst_1093_;
v___y_709_ = v___y_1041_;
v___y_710_ = v___y_1043_;
v___y_711_ = v___y_1044_;
v___y_712_ = v_fst_1153_;
v___y_713_ = v___y_1049_;
v___y_714_ = v___y_1046_;
v___y_715_ = v___x_1098_;
v___y_716_ = v___x_1110_;
v_terms_717_ = v_fst_1123_;
v___y_718_ = v_snd_1154_;
goto v___jp_707_;
}
else
{
lean_object* v_val_1160_; 
v_val_1160_ = lean_ctor_get(v___x_1159_, 0);
lean_inc(v_val_1160_);
lean_dec_ref_known(v___x_1159_, 1);
if (lean_obj_tag(v_val_1160_) == 1)
{
lean_object* v_val_1161_; lean_object* v___x_1162_; lean_object* v___x_1163_; lean_object* v___x_1164_; lean_object* v___x_1165_; lean_object* v___x_1167_; 
v_val_1161_ = lean_ctor_get(v_val_1160_, 0);
lean_inc(v_val_1161_);
lean_dec_ref_known(v_val_1160_, 1);
lean_inc(v_fst_1093_);
lean_inc(v___y_1044_);
v___x_1162_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v___y_1044_, v_fst_1093_);
lean_inc(v___x_1098_);
v___x_1163_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v___x_1162_, v___x_1098_);
v___x_1164_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v___x_1163_, v_val_1161_);
lean_inc(v_fst_1153_);
v___x_1165_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v___x_1164_, v_fst_1153_);
if (v_isShared_1157_ == 0)
{
lean_ctor_set_tag(v___x_1156_, 1);
lean_ctor_set(v___x_1156_, 1, v___x_1110_);
lean_ctor_set(v___x_1156_, 0, v___x_1165_);
v___x_1167_ = v___x_1156_;
goto v_reusejp_1166_;
}
else
{
lean_object* v_reuseFailAlloc_1169_; 
v_reuseFailAlloc_1169_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1169_, 0, v___x_1165_);
lean_ctor_set(v_reuseFailAlloc_1169_, 1, v___x_1110_);
v___x_1167_ = v_reuseFailAlloc_1169_;
goto v_reusejp_1166_;
}
v_reusejp_1166_:
{
lean_object* v___x_1168_; 
v___x_1168_ = l_List_appendTR___redArg(v_fst_1123_, v___x_1167_);
v___y_708_ = v_fst_1093_;
v___y_709_ = v___y_1041_;
v___y_710_ = v___y_1043_;
v___y_711_ = v___y_1044_;
v___y_712_ = v_fst_1153_;
v___y_713_ = v___y_1049_;
v___y_714_ = v___y_1046_;
v___y_715_ = v___x_1098_;
v___y_716_ = v___x_1110_;
v_terms_717_ = v___x_1168_;
v___y_718_ = v_snd_1154_;
goto v___jp_707_;
}
}
else
{
lean_dec(v_val_1160_);
lean_del_object(v___x_1156_);
v___y_708_ = v_fst_1093_;
v___y_709_ = v___y_1041_;
v___y_710_ = v___y_1043_;
v___y_711_ = v___y_1044_;
v___y_712_ = v_fst_1153_;
v___y_713_ = v___y_1049_;
v___y_714_ = v___y_1046_;
v___y_715_ = v___x_1098_;
v___y_716_ = v___x_1110_;
v_terms_717_ = v_fst_1123_;
v___y_718_ = v_snd_1154_;
goto v___jp_707_;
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
v___jp_1179_:
{
lean_object* v___x_1185_; lean_object* v___x_1186_; 
v___x_1185_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__19));
v___x_1186_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_top_697_, v___x_1185_, v___y_1184_);
if (lean_obj_tag(v___x_1186_) == 0)
{
lean_object* v_a_1187_; lean_object* v___x_1189_; uint8_t v_isShared_1190_; uint8_t v_isSharedCheck_1194_; 
lean_dec(v_dweight_1183_);
lean_dec(v___y_1182_);
lean_dec(v___y_1181_);
lean_dec(v___y_1180_);
lean_dec_ref(v_ctx_564_);
lean_dec(v_xs_561_);
v_a_1187_ = lean_ctor_get(v___x_1186_, 0);
v_isSharedCheck_1194_ = !lean_is_exclusive(v___x_1186_);
if (v_isSharedCheck_1194_ == 0)
{
v___x_1189_ = v___x_1186_;
v_isShared_1190_ = v_isSharedCheck_1194_;
goto v_resetjp_1188_;
}
else
{
lean_inc(v_a_1187_);
lean_dec(v___x_1186_);
v___x_1189_ = lean_box(0);
v_isShared_1190_ = v_isSharedCheck_1194_;
goto v_resetjp_1188_;
}
v_resetjp_1188_:
{
lean_object* v___x_1192_; 
if (v_isShared_1190_ == 0)
{
v___x_1192_ = v___x_1189_;
goto v_reusejp_1191_;
}
else
{
lean_object* v_reuseFailAlloc_1193_; 
v_reuseFailAlloc_1193_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1193_, 0, v_a_1187_);
v___x_1192_ = v_reuseFailAlloc_1193_;
goto v_reusejp_1191_;
}
v_reusejp_1191_:
{
return v___x_1192_;
}
}
}
else
{
lean_object* v_a_1195_; lean_object* v_fst_1196_; lean_object* v_snd_1197_; lean_object* v_activationAlignment_1198_; lean_object* v___x_1199_; 
v_a_1195_ = lean_ctor_get(v___x_1186_, 0);
lean_inc(v_a_1195_);
lean_dec_ref_known(v___x_1186_, 1);
v_fst_1196_ = lean_ctor_get(v_a_1195_, 0);
lean_inc(v_fst_1196_);
v_snd_1197_ = lean_ctor_get(v_a_1195_, 1);
lean_inc(v_snd_1197_);
lean_dec(v_a_1195_);
v_activationAlignment_1198_ = lean_ctor_get(v_assumptions_911_, 3);
lean_inc_ref(v_activationAlignment_1198_);
v___x_1199_ = lp_TensorEngine_TensorEngine_Rules_alignedGain(v_fst_1196_, v_activationAlignment_1198_, v_snd_1197_);
if (lean_obj_tag(v___x_1199_) == 0)
{
lean_object* v_a_1200_; lean_object* v___x_1202_; uint8_t v_isShared_1203_; uint8_t v_isSharedCheck_1207_; 
lean_dec(v_dweight_1183_);
lean_dec(v___y_1182_);
lean_dec(v___y_1181_);
lean_dec(v___y_1180_);
lean_dec_ref(v_ctx_564_);
lean_dec(v_xs_561_);
v_a_1200_ = lean_ctor_get(v___x_1199_, 0);
v_isSharedCheck_1207_ = !lean_is_exclusive(v___x_1199_);
if (v_isSharedCheck_1207_ == 0)
{
v___x_1202_ = v___x_1199_;
v_isShared_1203_ = v_isSharedCheck_1207_;
goto v_resetjp_1201_;
}
else
{
lean_inc(v_a_1200_);
lean_dec(v___x_1199_);
v___x_1202_ = lean_box(0);
v_isShared_1203_ = v_isSharedCheck_1207_;
goto v_resetjp_1201_;
}
v_resetjp_1201_:
{
lean_object* v___x_1205_; 
if (v_isShared_1203_ == 0)
{
v___x_1205_ = v___x_1202_;
goto v_reusejp_1204_;
}
else
{
lean_object* v_reuseFailAlloc_1206_; 
v_reuseFailAlloc_1206_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1206_, 0, v_a_1200_);
v___x_1205_ = v_reuseFailAlloc_1206_;
goto v_reusejp_1204_;
}
v_reusejp_1204_:
{
return v___x_1205_;
}
}
}
else
{
lean_object* v_a_1208_; lean_object* v_fst_1209_; lean_object* v_snd_1210_; lean_object* v___x_1211_; lean_object* v___x_1212_; 
v_a_1208_ = lean_ctor_get(v___x_1199_, 0);
lean_inc(v_a_1208_);
lean_dec_ref_known(v___x_1199_, 1);
v_fst_1209_ = lean_ctor_get(v_a_1208_, 0);
lean_inc(v_fst_1209_);
v_snd_1210_ = lean_ctor_get(v_a_1208_, 1);
lean_inc(v_snd_1210_);
lean_dec(v_a_1208_);
v___x_1211_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__20));
v___x_1212_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_561_, v___y_1180_, v___x_1211_, v_snd_1210_);
lean_dec(v_xs_561_);
if (lean_obj_tag(v___x_1212_) == 0)
{
lean_object* v_a_1213_; lean_object* v___x_1215_; uint8_t v_isShared_1216_; uint8_t v_isSharedCheck_1220_; 
lean_dec(v_fst_1209_);
lean_dec(v_dweight_1183_);
lean_dec(v___y_1182_);
lean_dec(v___y_1181_);
lean_dec_ref(v_ctx_564_);
v_a_1213_ = lean_ctor_get(v___x_1212_, 0);
v_isSharedCheck_1220_ = !lean_is_exclusive(v___x_1212_);
if (v_isSharedCheck_1220_ == 0)
{
v___x_1215_ = v___x_1212_;
v_isShared_1216_ = v_isSharedCheck_1220_;
goto v_resetjp_1214_;
}
else
{
lean_inc(v_a_1213_);
lean_dec(v___x_1212_);
v___x_1215_ = lean_box(0);
v_isShared_1216_ = v_isSharedCheck_1220_;
goto v_resetjp_1214_;
}
v_resetjp_1214_:
{
lean_object* v___x_1218_; 
if (v_isShared_1216_ == 0)
{
v___x_1218_ = v___x_1215_;
goto v_reusejp_1217_;
}
else
{
lean_object* v_reuseFailAlloc_1219_; 
v_reuseFailAlloc_1219_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1219_, 0, v_a_1213_);
v___x_1218_ = v_reuseFailAlloc_1219_;
goto v_reusejp_1217_;
}
v_reusejp_1217_:
{
return v___x_1218_;
}
}
}
else
{
lean_object* v_a_1221_; lean_object* v_fst_1222_; lean_object* v_snd_1223_; lean_object* v___x_1224_; 
v_a_1221_ = lean_ctor_get(v___x_1212_, 0);
lean_inc(v_a_1221_);
lean_dec_ref_known(v___x_1212_, 1);
v_fst_1222_ = lean_ctor_get(v_a_1221_, 0);
lean_inc(v_fst_1222_);
v_snd_1223_ = lean_ctor_get(v_a_1221_, 1);
lean_inc(v_snd_1223_);
lean_dec(v_a_1221_);
v___x_1224_ = lp_TensorEngine_TensorEngine_Rules_ctxFactor(v_ctx_564_, v_snd_1223_);
if (lean_obj_tag(v___x_1224_) == 0)
{
lean_object* v_a_1225_; lean_object* v___x_1227_; uint8_t v_isShared_1228_; uint8_t v_isSharedCheck_1232_; 
lean_dec(v_fst_1222_);
lean_dec(v_fst_1209_);
lean_dec(v_dweight_1183_);
lean_dec(v___y_1182_);
lean_dec(v___y_1181_);
v_a_1225_ = lean_ctor_get(v___x_1224_, 0);
v_isSharedCheck_1232_ = !lean_is_exclusive(v___x_1224_);
if (v_isSharedCheck_1232_ == 0)
{
v___x_1227_ = v___x_1224_;
v_isShared_1228_ = v_isSharedCheck_1232_;
goto v_resetjp_1226_;
}
else
{
lean_inc(v_a_1225_);
lean_dec(v___x_1224_);
v___x_1227_ = lean_box(0);
v_isShared_1228_ = v_isSharedCheck_1232_;
goto v_resetjp_1226_;
}
v_resetjp_1226_:
{
lean_object* v___x_1230_; 
if (v_isShared_1228_ == 0)
{
v___x_1230_ = v___x_1227_;
goto v_reusejp_1229_;
}
else
{
lean_object* v_reuseFailAlloc_1231_; 
v_reuseFailAlloc_1231_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1231_, 0, v_a_1225_);
v___x_1230_ = v_reuseFailAlloc_1231_;
goto v_reusejp_1229_;
}
v_reusejp_1229_:
{
return v___x_1230_;
}
}
}
else
{
lean_object* v_a_1233_; lean_object* v_fst_1234_; lean_object* v_snd_1235_; lean_object* v___x_1236_; lean_object* v___x_1237_; lean_object* v___x_1238_; 
v_a_1233_ = lean_ctor_get(v___x_1224_, 0);
lean_inc(v_a_1233_);
lean_dec_ref_known(v___x_1224_, 1);
v_fst_1234_ = lean_ctor_get(v_a_1233_, 0);
lean_inc(v_fst_1234_);
v_snd_1235_ = lean_ctor_get(v_a_1233_, 1);
lean_inc(v_snd_1235_);
lean_dec(v_a_1233_);
v___x_1236_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1236_, 0, v___y_1181_);
v___x_1237_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1237_, 0, v_fst_1222_);
v___x_1238_ = lp_TensorEngine_TensorEngine_Rules_productDelta(v___x_1236_, v_dweight_1183_, v___x_1237_, v___y_1182_, v_fst_1209_, v_snd_1235_);
if (lean_obj_tag(v___x_1238_) == 0)
{
lean_dec(v_fst_1234_);
return v___x_1238_;
}
else
{
lean_object* v_a_1239_; lean_object* v___x_1241_; uint8_t v_isShared_1242_; uint8_t v_isSharedCheck_1257_; 
v_a_1239_ = lean_ctor_get(v___x_1238_, 0);
v_isSharedCheck_1257_ = !lean_is_exclusive(v___x_1238_);
if (v_isSharedCheck_1257_ == 0)
{
v___x_1241_ = v___x_1238_;
v_isShared_1242_ = v_isSharedCheck_1257_;
goto v_resetjp_1240_;
}
else
{
lean_inc(v_a_1239_);
lean_dec(v___x_1238_);
v___x_1241_ = lean_box(0);
v_isShared_1242_ = v_isSharedCheck_1257_;
goto v_resetjp_1240_;
}
v_resetjp_1240_:
{
lean_object* v_fst_1243_; lean_object* v_snd_1244_; lean_object* v___x_1246_; uint8_t v_isShared_1247_; uint8_t v_isSharedCheck_1256_; 
v_fst_1243_ = lean_ctor_get(v_a_1239_, 0);
v_snd_1244_ = lean_ctor_get(v_a_1239_, 1);
v_isSharedCheck_1256_ = !lean_is_exclusive(v_a_1239_);
if (v_isSharedCheck_1256_ == 0)
{
v___x_1246_ = v_a_1239_;
v_isShared_1247_ = v_isSharedCheck_1256_;
goto v_resetjp_1245_;
}
else
{
lean_inc(v_snd_1244_);
lean_inc(v_fst_1243_);
lean_dec(v_a_1239_);
v___x_1246_ = lean_box(0);
v_isShared_1247_ = v_isSharedCheck_1256_;
goto v_resetjp_1245_;
}
v_resetjp_1245_:
{
lean_object* v___x_1248_; lean_object* v___x_1249_; lean_object* v___x_1251_; 
v___x_1248_ = lean_box(0);
v___x_1249_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_productDelta_spec__0(v_fst_1234_, v_fst_1243_, v___x_1248_);
if (v_isShared_1247_ == 0)
{
lean_ctor_set(v___x_1246_, 0, v___x_1249_);
v___x_1251_ = v___x_1246_;
goto v_reusejp_1250_;
}
else
{
lean_object* v_reuseFailAlloc_1255_; 
v_reuseFailAlloc_1255_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1255_, 0, v___x_1249_);
lean_ctor_set(v_reuseFailAlloc_1255_, 1, v_snd_1244_);
v___x_1251_ = v_reuseFailAlloc_1255_;
goto v_reusejp_1250_;
}
v_reusejp_1250_:
{
lean_object* v___x_1253_; 
if (v_isShared_1242_ == 0)
{
lean_ctor_set(v___x_1241_, 0, v___x_1251_);
v___x_1253_ = v___x_1241_;
goto v_reusejp_1252_;
}
else
{
lean_object* v_reuseFailAlloc_1254_; 
v_reuseFailAlloc_1254_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1254_, 0, v___x_1251_);
v___x_1253_ = v_reuseFailAlloc_1254_;
goto v_reusejp_1252_;
}
v_reusejp_1252_:
{
return v___x_1253_;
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
v___jp_1258_:
{
lean_object* v___x_1263_; 
v___x_1263_ = lean_box(0);
if (lean_obj_tag(v_fst_810_) == 1)
{
lean_object* v_sigma_1264_; 
v_sigma_1264_ = lean_ctor_get(v___y_1261_, 0);
if (lean_obj_tag(v_sigma_1264_) == 1)
{
lean_object* v_val_1265_; lean_object* v_mu_1266_; lean_object* v_val_1267_; lean_object* v___x_1268_; lean_object* v___x_1269_; lean_object* v___x_1270_; lean_object* v___x_1271_; lean_object* v___x_1272_; lean_object* v___x_1273_; lean_object* v___x_1274_; lean_object* v___x_1275_; lean_object* v___x_1276_; lean_object* v___x_1277_; lean_object* v___x_1278_; 
v_val_1265_ = lean_ctor_get(v_fst_810_, 0);
v_mu_1266_ = lean_ctor_get(v___y_1261_, 1);
lean_inc(v_mu_1266_);
v_val_1267_ = lean_ctor_get(v_sigma_1264_, 0);
v___x_1268_ = lp_TensorEngine_TensorEngine_Rules_Claims_SHORTCONV__WINDOW;
v___x_1269_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__3));
lean_inc(v_val_1267_);
v___x_1270_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1270_, 0, v___x_1269_);
lean_ctor_set(v___x_1270_, 1, v_val_1267_);
v___x_1271_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__4));
lean_inc(v___y_1260_);
v___x_1272_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1272_, 0, v___x_1271_);
lean_ctor_set(v___x_1272_, 1, v___y_1260_);
v___x_1273_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__5));
lean_inc(v_val_1265_);
v___x_1274_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1274_, 0, v___x_1273_);
lean_ctor_set(v___x_1274_, 1, v_val_1265_);
v___x_1275_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1275_, 0, v___x_1274_);
lean_ctor_set(v___x_1275_, 1, v___x_1263_);
lean_inc_ref(v___x_1272_);
v___x_1276_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1276_, 0, v___x_1272_);
lean_ctor_set(v___x_1276_, 1, v___x_1275_);
lean_inc_ref(v___x_1270_);
v___x_1277_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1277_, 0, v___x_1270_);
lean_ctor_set(v___x_1277_, 1, v___x_1276_);
v___x_1278_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_1268_, v___x_1277_, v___y_1259_);
lean_dec_ref_known(v___x_1277_, 2);
if (lean_obj_tag(v___x_1278_) == 0)
{
lean_dec_ref_known(v___x_1272_, 2);
lean_dec_ref_known(v___x_1270_, 2);
lean_dec(v_mu_1266_);
lean_dec_ref_known(v_fst_810_, 1);
lean_dec(v___y_1262_);
lean_dec_ref(v___y_1261_);
lean_dec(v___y_1260_);
lean_dec_ref(v_assumptions_911_);
lean_del_object(v___x_813_);
lean_del_object(v___x_794_);
lean_dec(v_fst_791_);
lean_dec_ref(v_op_560_);
return v___x_1278_;
}
else
{
lean_object* v_a_1279_; lean_object* v_fst_1280_; lean_object* v_snd_1281_; lean_object* v___x_1283_; uint8_t v_isShared_1284_; uint8_t v_isSharedCheck_1341_; 
v_a_1279_ = lean_ctor_get(v___x_1278_, 0);
lean_inc(v_a_1279_);
lean_dec_ref_known(v___x_1278_, 1);
v_fst_1280_ = lean_ctor_get(v_a_1279_, 0);
v_snd_1281_ = lean_ctor_get(v_a_1279_, 1);
v_isSharedCheck_1341_ = !lean_is_exclusive(v_a_1279_);
if (v_isSharedCheck_1341_ == 0)
{
v___x_1283_ = v_a_1279_;
v_isShared_1284_ = v_isSharedCheck_1341_;
goto v_resetjp_1282_;
}
else
{
lean_inc(v_snd_1281_);
lean_inc(v_fst_1280_);
lean_dec(v_a_1279_);
v___x_1283_ = lean_box(0);
v_isShared_1284_ = v_isSharedCheck_1341_;
goto v_resetjp_1282_;
}
v_resetjp_1282_:
{
lean_object* v___x_1285_; lean_object* v___x_1286_; lean_object* v___x_1287_; 
v___x_1285_ = lean_unsigned_to_nat(1u);
v___x_1286_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__21));
v___x_1287_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_fst_1280_, v___x_1285_, v___x_1286_, v_snd_1281_);
lean_dec(v_fst_1280_);
if (lean_obj_tag(v___x_1287_) == 0)
{
lean_object* v_a_1288_; lean_object* v___x_1290_; uint8_t v_isShared_1291_; uint8_t v_isSharedCheck_1295_; 
lean_del_object(v___x_1283_);
lean_dec_ref_known(v___x_1272_, 2);
lean_dec_ref_known(v___x_1270_, 2);
lean_dec(v_mu_1266_);
lean_dec_ref_known(v_fst_810_, 1);
lean_dec(v___y_1262_);
lean_dec_ref(v___y_1261_);
lean_dec(v___y_1260_);
lean_dec_ref(v_assumptions_911_);
lean_del_object(v___x_813_);
lean_del_object(v___x_794_);
lean_dec(v_fst_791_);
lean_dec_ref(v_op_560_);
v_a_1288_ = lean_ctor_get(v___x_1287_, 0);
v_isSharedCheck_1295_ = !lean_is_exclusive(v___x_1287_);
if (v_isSharedCheck_1295_ == 0)
{
v___x_1290_ = v___x_1287_;
v_isShared_1291_ = v_isSharedCheck_1295_;
goto v_resetjp_1289_;
}
else
{
lean_inc(v_a_1288_);
lean_dec(v___x_1287_);
v___x_1290_ = lean_box(0);
v_isShared_1291_ = v_isSharedCheck_1295_;
goto v_resetjp_1289_;
}
v_resetjp_1289_:
{
lean_object* v___x_1293_; 
if (v_isShared_1291_ == 0)
{
v___x_1293_ = v___x_1290_;
goto v_reusejp_1292_;
}
else
{
lean_object* v_reuseFailAlloc_1294_; 
v_reuseFailAlloc_1294_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1294_, 0, v_a_1288_);
v___x_1293_ = v_reuseFailAlloc_1294_;
goto v_reusejp_1292_;
}
v_reusejp_1292_:
{
return v___x_1293_;
}
}
}
else
{
lean_object* v_a_1296_; lean_object* v_fst_1297_; lean_object* v_snd_1298_; lean_object* v___x_1300_; uint8_t v_isShared_1301_; uint8_t v_isSharedCheck_1340_; 
v_a_1296_ = lean_ctor_get(v___x_1287_, 0);
lean_inc(v_a_1296_);
lean_dec_ref_known(v___x_1287_, 1);
v_fst_1297_ = lean_ctor_get(v_a_1296_, 0);
v_snd_1298_ = lean_ctor_get(v_a_1296_, 1);
v_isSharedCheck_1340_ = !lean_is_exclusive(v_a_1296_);
if (v_isSharedCheck_1340_ == 0)
{
v___x_1300_ = v_a_1296_;
v_isShared_1301_ = v_isSharedCheck_1340_;
goto v_resetjp_1299_;
}
else
{
lean_inc(v_snd_1298_);
lean_inc(v_fst_1297_);
lean_dec(v_a_1296_);
v___x_1300_ = lean_box(0);
v_isShared_1301_ = v_isSharedCheck_1340_;
goto v_resetjp_1299_;
}
v_resetjp_1299_:
{
lean_object* v___x_1303_; 
if (v_isShared_1284_ == 0)
{
lean_ctor_set_tag(v___x_1283_, 1);
lean_ctor_set(v___x_1283_, 1, v___x_1263_);
lean_ctor_set(v___x_1283_, 0, v_fst_1297_);
v___x_1303_ = v___x_1283_;
goto v_reusejp_1302_;
}
else
{
lean_object* v_reuseFailAlloc_1339_; 
v_reuseFailAlloc_1339_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1339_, 0, v_fst_1297_);
lean_ctor_set(v_reuseFailAlloc_1339_, 1, v___x_1263_);
v___x_1303_ = v_reuseFailAlloc_1339_;
goto v_reusejp_1302_;
}
v_reusejp_1302_:
{
lean_object* v___x_1304_; lean_object* v___x_1305_; 
v___x_1304_ = l_List_appendTR___redArg(v___x_1263_, v___x_1303_);
v___x_1305_ = lp_TensorEngine_TensorEngine_Rules_shareOf(v_op_560_, v_assumptions_911_);
lean_dec_ref(v_assumptions_911_);
lean_dec_ref(v_op_560_);
if (lean_obj_tag(v___x_1305_) == 1)
{
lean_object* v_val_1306_; lean_object* v___x_1307_; lean_object* v___x_1309_; 
v_val_1306_ = lean_ctor_get(v___x_1305_, 0);
lean_inc(v_val_1306_);
lean_dec_ref_known(v___x_1305_, 1);
lean_inc(v_val_1265_);
v___x_1307_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_val_1265_, v_val_1306_);
if (v_isShared_1301_ == 0)
{
lean_ctor_set(v___x_1300_, 1, v___x_1307_);
lean_ctor_set(v___x_1300_, 0, v___x_1273_);
v___x_1309_ = v___x_1300_;
goto v_reusejp_1308_;
}
else
{
lean_object* v_reuseFailAlloc_1338_; 
v_reuseFailAlloc_1338_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1338_, 0, v___x_1273_);
lean_ctor_set(v_reuseFailAlloc_1338_, 1, v___x_1307_);
v___x_1309_ = v_reuseFailAlloc_1338_;
goto v_reusejp_1308_;
}
v_reusejp_1308_:
{
lean_object* v___x_1310_; lean_object* v___x_1311_; lean_object* v___x_1312_; lean_object* v___x_1313_; 
v___x_1310_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1310_, 0, v___x_1309_);
lean_ctor_set(v___x_1310_, 1, v___x_1263_);
v___x_1311_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1311_, 0, v___x_1272_);
lean_ctor_set(v___x_1311_, 1, v___x_1310_);
v___x_1312_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1312_, 0, v___x_1270_);
lean_ctor_set(v___x_1312_, 1, v___x_1311_);
v___x_1313_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_1268_, v___x_1312_, v_snd_1298_);
lean_dec_ref_known(v___x_1312_, 2);
if (lean_obj_tag(v___x_1313_) == 0)
{
lean_dec(v___x_1304_);
lean_dec(v_mu_1266_);
lean_dec_ref_known(v_fst_810_, 1);
lean_dec(v___y_1262_);
lean_dec_ref(v___y_1261_);
lean_dec(v___y_1260_);
lean_del_object(v___x_813_);
lean_del_object(v___x_794_);
lean_dec(v_fst_791_);
return v___x_1313_;
}
else
{
lean_object* v_a_1314_; lean_object* v_fst_1315_; lean_object* v_snd_1316_; lean_object* v___x_1317_; lean_object* v___x_1318_; 
v_a_1314_ = lean_ctor_get(v___x_1313_, 0);
lean_inc(v_a_1314_);
lean_dec_ref_known(v___x_1313_, 1);
v_fst_1315_ = lean_ctor_get(v_a_1314_, 0);
lean_inc(v_fst_1315_);
v_snd_1316_ = lean_ctor_get(v_a_1314_, 1);
lean_inc(v_snd_1316_);
lean_dec(v_a_1314_);
v___x_1317_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__22));
v___x_1318_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_fst_1315_, v___x_730_, v___x_1317_, v_snd_1316_);
lean_dec(v_fst_1315_);
if (lean_obj_tag(v___x_1318_) == 0)
{
lean_object* v_a_1319_; lean_object* v___x_1321_; uint8_t v_isShared_1322_; uint8_t v_isSharedCheck_1326_; 
lean_dec(v___x_1304_);
lean_dec(v_mu_1266_);
lean_dec_ref_known(v_fst_810_, 1);
lean_dec(v___y_1262_);
lean_dec_ref(v___y_1261_);
lean_dec(v___y_1260_);
lean_del_object(v___x_813_);
lean_del_object(v___x_794_);
lean_dec(v_fst_791_);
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
lean_object* v_a_1327_; lean_object* v_fst_1328_; lean_object* v_snd_1329_; lean_object* v___x_1331_; uint8_t v_isShared_1332_; uint8_t v_isSharedCheck_1337_; 
v_a_1327_ = lean_ctor_get(v___x_1318_, 0);
lean_inc(v_a_1327_);
lean_dec_ref_known(v___x_1318_, 1);
v_fst_1328_ = lean_ctor_get(v_a_1327_, 0);
v_snd_1329_ = lean_ctor_get(v_a_1327_, 1);
v_isSharedCheck_1337_ = !lean_is_exclusive(v_a_1327_);
if (v_isSharedCheck_1337_ == 0)
{
v___x_1331_ = v_a_1327_;
v_isShared_1332_ = v_isSharedCheck_1337_;
goto v_resetjp_1330_;
}
else
{
lean_inc(v_snd_1329_);
lean_inc(v_fst_1328_);
lean_dec(v_a_1327_);
v___x_1331_ = lean_box(0);
v_isShared_1332_ = v_isSharedCheck_1337_;
goto v_resetjp_1330_;
}
v_resetjp_1330_:
{
lean_object* v___x_1334_; 
if (v_isShared_1332_ == 0)
{
lean_ctor_set_tag(v___x_1331_, 1);
lean_ctor_set(v___x_1331_, 1, v___x_1263_);
v___x_1334_ = v___x_1331_;
goto v_reusejp_1333_;
}
else
{
lean_object* v_reuseFailAlloc_1336_; 
v_reuseFailAlloc_1336_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1336_, 0, v_fst_1328_);
lean_ctor_set(v_reuseFailAlloc_1336_, 1, v___x_1263_);
v___x_1334_ = v_reuseFailAlloc_1336_;
goto v_reusejp_1333_;
}
v_reusejp_1333_:
{
lean_object* v___x_1335_; 
v___x_1335_ = l_List_appendTR___redArg(v___x_1304_, v___x_1334_);
v___y_867_ = v___y_1262_;
v___y_868_ = v___x_1263_;
v___y_869_ = v___y_1260_;
v___y_870_ = v___y_1261_;
v_mu_871_ = v_mu_1266_;
v_init_872_ = v___x_1335_;
v___y_873_ = v_snd_1329_;
goto v___jp_866_;
}
}
}
}
}
}
else
{
lean_dec(v___x_1305_);
lean_del_object(v___x_1300_);
lean_dec_ref_known(v___x_1272_, 2);
lean_dec_ref_known(v___x_1270_, 2);
v___y_867_ = v___y_1262_;
v___y_868_ = v___x_1263_;
v___y_869_ = v___y_1260_;
v___y_870_ = v___y_1261_;
v_mu_871_ = v_mu_1266_;
v_init_872_ = v___x_1304_;
v___y_873_ = v_snd_1298_;
goto v___jp_866_;
}
}
}
}
}
}
}
else
{
lean_object* v_mu_1342_; 
lean_dec_ref(v_assumptions_911_);
lean_dec_ref(v_op_560_);
v_mu_1342_ = lean_ctor_get(v___y_1261_, 1);
lean_inc(v_mu_1342_);
v___y_867_ = v___y_1262_;
v___y_868_ = v___x_1263_;
v___y_869_ = v___y_1260_;
v___y_870_ = v___y_1261_;
v_mu_871_ = v_mu_1342_;
v_init_872_ = v___x_1263_;
v___y_873_ = v___y_1259_;
goto v___jp_866_;
}
}
else
{
lean_object* v_mu_1343_; 
lean_dec_ref(v_assumptions_911_);
lean_dec_ref(v_op_560_);
v_mu_1343_ = lean_ctor_get(v___y_1261_, 1);
lean_inc(v_mu_1343_);
v___y_867_ = v___y_1262_;
v___y_868_ = v___x_1263_;
v___y_869_ = v___y_1260_;
v___y_870_ = v___y_1261_;
v_mu_871_ = v_mu_1343_;
v_init_872_ = v___x_1263_;
v___y_873_ = v___y_1259_;
goto v___jp_866_;
}
}
v___jp_1344_:
{
lean_object* v___x_1349_; 
lean_inc_ref(v_assumptions_911_);
v___x_1349_ = lp_TensorEngine_TensorEngine_Rules_depthReadLogitChanges(v_op_560_, v_dxs_562_, v_p_563_, v_assumptions_911_, v___y_1347_);
lean_dec(v_dxs_562_);
if (lean_obj_tag(v___x_1349_) == 0)
{
lean_dec(v___y_1348_);
lean_dec(v___y_1346_);
lean_dec(v___y_1345_);
lean_dec_ref(v_assumptions_911_);
lean_dec(v_fst_810_);
lean_dec(v_fst_791_);
lean_dec(v_xs_561_);
return v___x_1349_;
}
else
{
lean_object* v_a_1350_; lean_object* v_fst_1351_; lean_object* v_snd_1352_; lean_object* v___x_1354_; uint8_t v_isShared_1355_; uint8_t v_isSharedCheck_1363_; 
v_a_1350_ = lean_ctor_get(v___x_1349_, 0);
lean_inc(v_a_1350_);
lean_dec_ref_known(v___x_1349_, 1);
v_fst_1351_ = lean_ctor_get(v_a_1350_, 0);
v_snd_1352_ = lean_ctor_get(v_a_1350_, 1);
v_isSharedCheck_1363_ = !lean_is_exclusive(v_a_1350_);
if (v_isSharedCheck_1363_ == 0)
{
v___x_1354_ = v_a_1350_;
v_isShared_1355_ = v_isSharedCheck_1363_;
goto v_resetjp_1353_;
}
else
{
lean_inc(v_snd_1352_);
lean_inc(v_fst_1351_);
lean_dec(v_a_1350_);
v___x_1354_ = lean_box(0);
v_isShared_1355_ = v_isSharedCheck_1363_;
goto v_resetjp_1353_;
}
v_resetjp_1353_:
{
lean_object* v___x_1356_; lean_object* v___x_1358_; 
v___x_1356_ = lean_box(0);
if (v_isShared_1355_ == 0)
{
lean_ctor_set_tag(v___x_1354_, 1);
lean_ctor_set(v___x_1354_, 1, v___x_1356_);
lean_ctor_set(v___x_1354_, 0, v___y_1348_);
v___x_1358_ = v___x_1354_;
goto v_reusejp_1357_;
}
else
{
lean_object* v_reuseFailAlloc_1362_; 
v_reuseFailAlloc_1362_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1362_, 0, v___y_1348_);
lean_ctor_set(v_reuseFailAlloc_1362_, 1, v___x_1356_);
v___x_1358_ = v_reuseFailAlloc_1362_;
goto v_reusejp_1357_;
}
v_reusejp_1357_:
{
lean_object* v___x_1359_; lean_object* v___x_1360_; lean_object* v___x_1361_; 
v___x_1359_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1359_, 0, v_fst_810_);
lean_ctor_set(v___x_1359_, 1, v___x_1358_);
v___x_1360_ = lp_TensorEngine_TensorEngine_Rules_keep(v___x_1359_);
v___x_1361_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__5___redArg(v___y_1345_, v_assumptions_911_, v___y_1346_, v_fst_791_, v_xs_561_, v_fst_1351_, v___x_1360_, v_snd_1352_);
lean_dec(v_fst_1351_);
lean_dec(v_xs_561_);
return v___x_1361_;
}
}
}
}
v___jp_1364_:
{
lean_object* v___x_1366_; uint8_t v___x_1367_; 
v___x_1366_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__23));
v___x_1367_ = lean_string_dec_eq(v_kind_694_, v___x_1366_);
if (v___x_1367_ == 0)
{
lean_object* v___x_1368_; uint8_t v___x_1369_; 
v___x_1368_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__24));
v___x_1369_ = lean_string_dec_eq(v_kind_694_, v___x_1368_);
if (v___x_1369_ == 0)
{
lean_object* v___x_1370_; uint8_t v___x_1371_; 
v___x_1370_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__25));
v___x_1371_ = lean_string_dec_eq(v_kind_694_, v___x_1370_);
if (v___x_1371_ == 0)
{
lean_object* v___x_1372_; uint8_t v___x_1373_; 
v___x_1372_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__26));
v___x_1373_ = lean_string_dec_eq(v_kind_694_, v___x_1372_);
if (v___x_1373_ == 0)
{
lean_object* v___x_1374_; uint8_t v___x_1375_; 
v___x_1374_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__27));
v___x_1375_ = lean_string_dec_eq(v_kind_694_, v___x_1374_);
if (v___x_1375_ == 0)
{
lean_object* v___x_1376_; uint8_t v___x_1377_; 
v___x_1376_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__28));
v___x_1377_ = lean_string_dec_eq(v_kind_694_, v___x_1376_);
if (v___x_1377_ == 0)
{
lean_object* v___x_1378_; uint8_t v___x_1379_; 
v___x_1378_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__29));
v___x_1379_ = lean_string_dec_eq(v_kind_694_, v___x_1378_);
if (v___x_1379_ == 0)
{
lean_object* v___x_1380_; uint8_t v___x_1381_; 
v___x_1380_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__30));
v___x_1381_ = lean_string_dec_eq(v_kind_694_, v___x_1380_);
if (v___x_1381_ == 0)
{
lean_object* v___x_1382_; uint8_t v___x_1383_; 
v___x_1382_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__31));
v___x_1383_ = lean_string_dec_eq(v_kind_694_, v___x_1382_);
if (v___x_1383_ == 0)
{
lean_object* v___x_1384_; uint8_t v___x_1385_; 
v___x_1384_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__32));
v___x_1385_ = lean_string_dec_eq(v_kind_694_, v___x_1384_);
if (v___x_1385_ == 0)
{
lean_object* v___x_1386_; uint8_t v___x_1387_; 
lean_del_object(v___x_813_);
lean_del_object(v___x_794_);
lean_dec(v_p_563_);
v___x_1386_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__33));
v___x_1387_ = lean_string_dec_eq(v_kind_694_, v___x_1386_);
if (v___x_1387_ == 0)
{
lean_object* v___x_1388_; uint8_t v___x_1389_; 
lean_dec(v___y_1365_);
v___x_1388_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__34));
v___x_1389_ = lean_string_dec_eq(v_kind_694_, v___x_1388_);
if (v___x_1389_ == 0)
{
lean_object* v___x_1390_; uint8_t v___x_1391_; 
lean_inc(v_deviation_914_);
lean_inc_ref(v_deviationAxis_913_);
lean_inc_ref(v_channel_912_);
lean_inc_ref(v_assumptions_911_);
lean_dec(v_fst_791_);
v___x_1390_ = ((lean_object*)(lp_TensorEngine_List_filterTR_loop___at___00TensorEngine_Rules_delta_spec__2___closed__1));
v___x_1391_ = lean_string_dec_eq(v_kind_694_, v___x_1390_);
if (v___x_1391_ == 0)
{
lean_object* v___x_1392_; uint8_t v___x_1393_; 
lean_dec(v_fst_810_);
v___x_1392_ = ((lean_object*)(lp_TensorEngine_List_filterTR_loop___at___00TensorEngine_Rules_delta_spec__2___closed__0));
v___x_1393_ = lean_string_dec_eq(v_kind_694_, v___x_1392_);
if (v___x_1393_ == 0)
{
lean_object* v___x_1394_; uint8_t v___x_1395_; 
v___x_1394_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__35));
v___x_1395_ = lean_string_dec_eq(v_kind_694_, v___x_1394_);
if (v___x_1395_ == 0)
{
lean_object* v___x_1396_; lean_object* v___x_1397_; lean_object* v___x_1399_; 
lean_inc_ref(v_kind_694_);
lean_dec(v_deviation_914_);
lean_dec_ref(v_deviationAxis_913_);
lean_dec_ref(v_channel_912_);
lean_dec_ref(v_assumptions_911_);
lean_dec(v_snd_811_);
lean_dec_ref(v_ctx_564_);
lean_dec(v_dxs_562_);
lean_dec(v_xs_561_);
lean_dec_ref(v_op_560_);
v___x_1396_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__36));
v___x_1397_ = lean_string_append(v___x_1396_, v_kind_694_);
lean_dec_ref(v_kind_694_);
if (v_isShared_809_ == 0)
{
lean_ctor_set_tag(v___x_808_, 0);
lean_ctor_set(v___x_808_, 0, v___x_1397_);
v___x_1399_ = v___x_808_;
goto v_reusejp_1398_;
}
else
{
lean_object* v_reuseFailAlloc_1400_; 
v_reuseFailAlloc_1400_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1400_, 0, v___x_1397_);
v___x_1399_ = v_reuseFailAlloc_1400_;
goto v_reusejp_1398_;
}
v_reusejp_1398_:
{
return v___x_1399_;
}
}
else
{
lean_object* v___x_1401_; lean_object* v___x_1402_; 
lean_del_object(v___x_808_);
v___x_1401_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__37));
v___x_1402_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_561_, v___x_730_, v___x_1401_, v_snd_811_);
if (lean_obj_tag(v___x_1402_) == 0)
{
lean_object* v_a_1403_; lean_object* v___x_1405_; uint8_t v_isShared_1406_; uint8_t v_isSharedCheck_1410_; 
lean_dec(v_deviation_914_);
lean_dec_ref(v_deviationAxis_913_);
lean_dec_ref(v_channel_912_);
lean_dec_ref(v_assumptions_911_);
lean_dec_ref(v_ctx_564_);
lean_dec(v_dxs_562_);
lean_dec(v_xs_561_);
lean_dec_ref(v_op_560_);
v_a_1403_ = lean_ctor_get(v___x_1402_, 0);
v_isSharedCheck_1410_ = !lean_is_exclusive(v___x_1402_);
if (v_isSharedCheck_1410_ == 0)
{
v___x_1405_ = v___x_1402_;
v_isShared_1406_ = v_isSharedCheck_1410_;
goto v_resetjp_1404_;
}
else
{
lean_inc(v_a_1403_);
lean_dec(v___x_1402_);
v___x_1405_ = lean_box(0);
v_isShared_1406_ = v_isSharedCheck_1410_;
goto v_resetjp_1404_;
}
v_resetjp_1404_:
{
lean_object* v___x_1408_; 
if (v_isShared_1406_ == 0)
{
v___x_1408_ = v___x_1405_;
goto v_reusejp_1407_;
}
else
{
lean_object* v_reuseFailAlloc_1409_; 
v_reuseFailAlloc_1409_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1409_, 0, v_a_1403_);
v___x_1408_ = v_reuseFailAlloc_1409_;
goto v_reusejp_1407_;
}
v_reusejp_1407_:
{
return v___x_1408_;
}
}
}
else
{
lean_object* v_a_1411_; lean_object* v_fst_1412_; lean_object* v_snd_1413_; lean_object* v___x_1414_; lean_object* v___x_1415_; lean_object* v___x_1416_; 
v_a_1411_ = lean_ctor_get(v___x_1402_, 0);
lean_inc(v_a_1411_);
lean_dec_ref_known(v___x_1402_, 1);
v_fst_1412_ = lean_ctor_get(v_a_1411_, 0);
lean_inc(v_fst_1412_);
v_snd_1413_ = lean_ctor_get(v_a_1411_, 1);
lean_inc(v_snd_1413_);
lean_dec(v_a_1411_);
v___x_1414_ = lean_unsigned_to_nat(2u);
v___x_1415_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__16));
v___x_1416_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_561_, v___x_1414_, v___x_1415_, v_snd_1413_);
if (lean_obj_tag(v___x_1416_) == 0)
{
lean_object* v_a_1417_; lean_object* v___x_1419_; uint8_t v_isShared_1420_; uint8_t v_isSharedCheck_1424_; 
lean_dec(v_fst_1412_);
lean_dec(v_deviation_914_);
lean_dec_ref(v_deviationAxis_913_);
lean_dec_ref(v_channel_912_);
lean_dec_ref(v_assumptions_911_);
lean_dec_ref(v_ctx_564_);
lean_dec(v_dxs_562_);
lean_dec(v_xs_561_);
lean_dec_ref(v_op_560_);
v_a_1417_ = lean_ctor_get(v___x_1416_, 0);
v_isSharedCheck_1424_ = !lean_is_exclusive(v___x_1416_);
if (v_isSharedCheck_1424_ == 0)
{
v___x_1419_ = v___x_1416_;
v_isShared_1420_ = v_isSharedCheck_1424_;
goto v_resetjp_1418_;
}
else
{
lean_inc(v_a_1417_);
lean_dec(v___x_1416_);
v___x_1419_ = lean_box(0);
v_isShared_1420_ = v_isSharedCheck_1424_;
goto v_resetjp_1418_;
}
v_resetjp_1418_:
{
lean_object* v___x_1422_; 
if (v_isShared_1420_ == 0)
{
v___x_1422_ = v___x_1419_;
goto v_reusejp_1421_;
}
else
{
lean_object* v_reuseFailAlloc_1423_; 
v_reuseFailAlloc_1423_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1423_, 0, v_a_1417_);
v___x_1422_ = v_reuseFailAlloc_1423_;
goto v_reusejp_1421_;
}
v_reusejp_1421_:
{
return v___x_1422_;
}
}
}
else
{
lean_object* v_a_1425_; lean_object* v_fst_1426_; lean_object* v_snd_1427_; lean_object* v___x_1428_; lean_object* v___x_1429_; lean_object* v___x_1430_; 
v_a_1425_ = lean_ctor_get(v___x_1416_, 0);
lean_inc(v_a_1425_);
lean_dec_ref_known(v___x_1416_, 1);
v_fst_1426_ = lean_ctor_get(v_a_1425_, 0);
lean_inc(v_fst_1426_);
v_snd_1427_ = lean_ctor_get(v_a_1425_, 1);
lean_inc(v_snd_1427_);
lean_dec(v_a_1425_);
v___x_1428_ = lean_unsigned_to_nat(3u);
v___x_1429_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__38));
v___x_1430_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_561_, v___x_1428_, v___x_1429_, v_snd_1427_);
lean_dec(v_xs_561_);
if (lean_obj_tag(v___x_1430_) == 0)
{
lean_object* v_a_1431_; lean_object* v___x_1433_; uint8_t v_isShared_1434_; uint8_t v_isSharedCheck_1438_; 
lean_dec(v_fst_1426_);
lean_dec(v_fst_1412_);
lean_dec(v_deviation_914_);
lean_dec_ref(v_deviationAxis_913_);
lean_dec_ref(v_channel_912_);
lean_dec_ref(v_assumptions_911_);
lean_dec_ref(v_ctx_564_);
lean_dec(v_dxs_562_);
lean_dec_ref(v_op_560_);
v_a_1431_ = lean_ctor_get(v___x_1430_, 0);
v_isSharedCheck_1438_ = !lean_is_exclusive(v___x_1430_);
if (v_isSharedCheck_1438_ == 0)
{
v___x_1433_ = v___x_1430_;
v_isShared_1434_ = v_isSharedCheck_1438_;
goto v_resetjp_1432_;
}
else
{
lean_inc(v_a_1431_);
lean_dec(v___x_1430_);
v___x_1433_ = lean_box(0);
v_isShared_1434_ = v_isSharedCheck_1438_;
goto v_resetjp_1432_;
}
v_resetjp_1432_:
{
lean_object* v___x_1436_; 
if (v_isShared_1434_ == 0)
{
v___x_1436_ = v___x_1433_;
goto v_reusejp_1435_;
}
else
{
lean_object* v_reuseFailAlloc_1437_; 
v_reuseFailAlloc_1437_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1437_, 0, v_a_1431_);
v___x_1436_ = v_reuseFailAlloc_1437_;
goto v_reusejp_1435_;
}
v_reusejp_1435_:
{
return v___x_1436_;
}
}
}
else
{
lean_object* v_a_1439_; lean_object* v_fst_1440_; lean_object* v_snd_1441_; lean_object* v___x_1442_; lean_object* v___x_1443_; 
v_a_1439_ = lean_ctor_get(v___x_1430_, 0);
lean_inc(v_a_1439_);
lean_dec_ref_known(v___x_1430_, 1);
v_fst_1440_ = lean_ctor_get(v_a_1439_, 0);
lean_inc(v_fst_1440_);
v_snd_1441_ = lean_ctor_get(v_a_1439_, 1);
lean_inc(v_snd_1441_);
lean_dec(v_a_1439_);
v___x_1442_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__39));
v___x_1443_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_dxs_562_, v___x_730_, v___x_1442_, v_snd_1441_);
if (lean_obj_tag(v___x_1443_) == 0)
{
lean_object* v_a_1444_; lean_object* v___x_1446_; uint8_t v_isShared_1447_; uint8_t v_isSharedCheck_1451_; 
lean_dec(v_fst_1440_);
lean_dec(v_fst_1426_);
lean_dec(v_fst_1412_);
lean_dec(v_deviation_914_);
lean_dec_ref(v_deviationAxis_913_);
lean_dec_ref(v_channel_912_);
lean_dec_ref(v_assumptions_911_);
lean_dec_ref(v_ctx_564_);
lean_dec(v_dxs_562_);
lean_dec_ref(v_op_560_);
v_a_1444_ = lean_ctor_get(v___x_1443_, 0);
v_isSharedCheck_1451_ = !lean_is_exclusive(v___x_1443_);
if (v_isSharedCheck_1451_ == 0)
{
v___x_1446_ = v___x_1443_;
v_isShared_1447_ = v_isSharedCheck_1451_;
goto v_resetjp_1445_;
}
else
{
lean_inc(v_a_1444_);
lean_dec(v___x_1443_);
v___x_1446_ = lean_box(0);
v_isShared_1447_ = v_isSharedCheck_1451_;
goto v_resetjp_1445_;
}
v_resetjp_1445_:
{
lean_object* v___x_1449_; 
if (v_isShared_1447_ == 0)
{
v___x_1449_ = v___x_1446_;
goto v_reusejp_1448_;
}
else
{
lean_object* v_reuseFailAlloc_1450_; 
v_reuseFailAlloc_1450_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1450_, 0, v_a_1444_);
v___x_1449_ = v_reuseFailAlloc_1450_;
goto v_reusejp_1448_;
}
v_reusejp_1448_:
{
return v___x_1449_;
}
}
}
else
{
lean_object* v_a_1452_; lean_object* v_fst_1453_; lean_object* v_snd_1454_; lean_object* v___x_1455_; lean_object* v___x_1456_; lean_object* v___x_1457_; 
v_a_1452_ = lean_ctor_get(v___x_1443_, 0);
lean_inc(v_a_1452_);
lean_dec_ref_known(v___x_1443_, 1);
v_fst_1453_ = lean_ctor_get(v_a_1452_, 0);
lean_inc(v_fst_1453_);
v_snd_1454_ = lean_ctor_get(v_a_1452_, 1);
lean_inc(v_snd_1454_);
lean_dec(v_a_1452_);
v___x_1455_ = lean_unsigned_to_nat(1u);
v___x_1456_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__40));
v___x_1457_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_dxs_562_, v___x_1455_, v___x_1456_, v_snd_1454_);
if (lean_obj_tag(v___x_1457_) == 0)
{
lean_object* v_a_1458_; lean_object* v___x_1460_; uint8_t v_isShared_1461_; uint8_t v_isSharedCheck_1465_; 
lean_dec(v_fst_1453_);
lean_dec(v_fst_1440_);
lean_dec(v_fst_1426_);
lean_dec(v_fst_1412_);
lean_dec(v_deviation_914_);
lean_dec_ref(v_deviationAxis_913_);
lean_dec_ref(v_channel_912_);
lean_dec_ref(v_assumptions_911_);
lean_dec_ref(v_ctx_564_);
lean_dec(v_dxs_562_);
lean_dec_ref(v_op_560_);
v_a_1458_ = lean_ctor_get(v___x_1457_, 0);
v_isSharedCheck_1465_ = !lean_is_exclusive(v___x_1457_);
if (v_isSharedCheck_1465_ == 0)
{
v___x_1460_ = v___x_1457_;
v_isShared_1461_ = v_isSharedCheck_1465_;
goto v_resetjp_1459_;
}
else
{
lean_inc(v_a_1458_);
lean_dec(v___x_1457_);
v___x_1460_ = lean_box(0);
v_isShared_1461_ = v_isSharedCheck_1465_;
goto v_resetjp_1459_;
}
v_resetjp_1459_:
{
lean_object* v___x_1463_; 
if (v_isShared_1461_ == 0)
{
v___x_1463_ = v___x_1460_;
goto v_reusejp_1462_;
}
else
{
lean_object* v_reuseFailAlloc_1464_; 
v_reuseFailAlloc_1464_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1464_, 0, v_a_1458_);
v___x_1463_ = v_reuseFailAlloc_1464_;
goto v_reusejp_1462_;
}
v_reusejp_1462_:
{
return v___x_1463_;
}
}
}
else
{
lean_object* v_a_1466_; lean_object* v_fst_1467_; lean_object* v_snd_1468_; lean_object* v___x_1469_; lean_object* v___x_1470_; 
v_a_1466_ = lean_ctor_get(v___x_1457_, 0);
lean_inc(v_a_1466_);
lean_dec_ref_known(v___x_1457_, 1);
v_fst_1467_ = lean_ctor_get(v_a_1466_, 0);
lean_inc(v_fst_1467_);
v_snd_1468_ = lean_ctor_get(v_a_1466_, 1);
lean_inc(v_snd_1468_);
lean_dec(v_a_1466_);
v___x_1469_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__41));
v___x_1470_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_dxs_562_, v___x_1414_, v___x_1469_, v_snd_1468_);
if (lean_obj_tag(v___x_1470_) == 0)
{
lean_object* v_a_1471_; lean_object* v___x_1473_; uint8_t v_isShared_1474_; uint8_t v_isSharedCheck_1478_; 
lean_dec(v_fst_1467_);
lean_dec(v_fst_1453_);
lean_dec(v_fst_1440_);
lean_dec(v_fst_1426_);
lean_dec(v_fst_1412_);
lean_dec(v_deviation_914_);
lean_dec_ref(v_deviationAxis_913_);
lean_dec_ref(v_channel_912_);
lean_dec_ref(v_assumptions_911_);
lean_dec_ref(v_ctx_564_);
lean_dec(v_dxs_562_);
lean_dec_ref(v_op_560_);
v_a_1471_ = lean_ctor_get(v___x_1470_, 0);
v_isSharedCheck_1478_ = !lean_is_exclusive(v___x_1470_);
if (v_isSharedCheck_1478_ == 0)
{
v___x_1473_ = v___x_1470_;
v_isShared_1474_ = v_isSharedCheck_1478_;
goto v_resetjp_1472_;
}
else
{
lean_inc(v_a_1471_);
lean_dec(v___x_1470_);
v___x_1473_ = lean_box(0);
v_isShared_1474_ = v_isSharedCheck_1478_;
goto v_resetjp_1472_;
}
v_resetjp_1472_:
{
lean_object* v___x_1476_; 
if (v_isShared_1474_ == 0)
{
v___x_1476_ = v___x_1473_;
goto v_reusejp_1475_;
}
else
{
lean_object* v_reuseFailAlloc_1477_; 
v_reuseFailAlloc_1477_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1477_, 0, v_a_1471_);
v___x_1476_ = v_reuseFailAlloc_1477_;
goto v_reusejp_1475_;
}
v_reusejp_1475_:
{
return v___x_1476_;
}
}
}
else
{
lean_object* v_a_1479_; lean_object* v_fst_1480_; lean_object* v_snd_1481_; lean_object* v___x_1482_; lean_object* v___x_1483_; 
v_a_1479_ = lean_ctor_get(v___x_1470_, 0);
lean_inc(v_a_1479_);
lean_dec_ref_known(v___x_1470_, 1);
v_fst_1480_ = lean_ctor_get(v_a_1479_, 0);
lean_inc(v_fst_1480_);
v_snd_1481_ = lean_ctor_get(v_a_1479_, 1);
lean_inc(v_snd_1481_);
lean_dec(v_a_1479_);
v___x_1482_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__42));
v___x_1483_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_dxs_562_, v___x_1428_, v___x_1482_, v_snd_1481_);
lean_dec(v_dxs_562_);
if (lean_obj_tag(v___x_1483_) == 0)
{
lean_object* v_a_1484_; lean_object* v___x_1486_; uint8_t v_isShared_1487_; uint8_t v_isSharedCheck_1491_; 
lean_dec(v_fst_1480_);
lean_dec(v_fst_1467_);
lean_dec(v_fst_1453_);
lean_dec(v_fst_1440_);
lean_dec(v_fst_1426_);
lean_dec(v_fst_1412_);
lean_dec(v_deviation_914_);
lean_dec_ref(v_deviationAxis_913_);
lean_dec_ref(v_channel_912_);
lean_dec_ref(v_assumptions_911_);
lean_dec_ref(v_ctx_564_);
lean_dec_ref(v_op_560_);
v_a_1484_ = lean_ctor_get(v___x_1483_, 0);
v_isSharedCheck_1491_ = !lean_is_exclusive(v___x_1483_);
if (v_isSharedCheck_1491_ == 0)
{
v___x_1486_ = v___x_1483_;
v_isShared_1487_ = v_isSharedCheck_1491_;
goto v_resetjp_1485_;
}
else
{
lean_inc(v_a_1484_);
lean_dec(v___x_1483_);
v___x_1486_ = lean_box(0);
v_isShared_1487_ = v_isSharedCheck_1491_;
goto v_resetjp_1485_;
}
v_resetjp_1485_:
{
lean_object* v___x_1489_; 
if (v_isShared_1487_ == 0)
{
v___x_1489_ = v___x_1486_;
goto v_reusejp_1488_;
}
else
{
lean_object* v_reuseFailAlloc_1490_; 
v_reuseFailAlloc_1490_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1490_, 0, v_a_1484_);
v___x_1489_ = v_reuseFailAlloc_1490_;
goto v_reusejp_1488_;
}
v_reusejp_1488_:
{
return v___x_1489_;
}
}
}
else
{
lean_object* v_a_1492_; lean_object* v_fst_1493_; lean_object* v_snd_1494_; lean_object* v___x_1495_; 
v_a_1492_ = lean_ctor_get(v___x_1483_, 0);
lean_inc(v_a_1492_);
lean_dec_ref_known(v___x_1483_, 1);
v_fst_1493_ = lean_ctor_get(v_a_1492_, 0);
lean_inc(v_fst_1493_);
v_snd_1494_ = lean_ctor_get(v_a_1492_, 1);
lean_inc(v_snd_1494_);
lean_dec(v_a_1492_);
v___x_1495_ = lp_TensorEngine_TensorEngine_Rules_ctxFactor(v_ctx_564_, v_snd_1494_);
if (lean_obj_tag(v___x_1495_) == 0)
{
lean_object* v_a_1496_; lean_object* v___x_1498_; uint8_t v_isShared_1499_; uint8_t v_isSharedCheck_1503_; 
lean_dec(v_fst_1493_);
lean_dec(v_fst_1480_);
lean_dec(v_fst_1467_);
lean_dec(v_fst_1453_);
lean_dec(v_fst_1440_);
lean_dec(v_fst_1426_);
lean_dec(v_fst_1412_);
lean_dec(v_deviation_914_);
lean_dec_ref(v_deviationAxis_913_);
lean_dec_ref(v_channel_912_);
lean_dec_ref(v_assumptions_911_);
lean_dec_ref(v_op_560_);
v_a_1496_ = lean_ctor_get(v___x_1495_, 0);
v_isSharedCheck_1503_ = !lean_is_exclusive(v___x_1495_);
if (v_isSharedCheck_1503_ == 0)
{
v___x_1498_ = v___x_1495_;
v_isShared_1499_ = v_isSharedCheck_1503_;
goto v_resetjp_1497_;
}
else
{
lean_inc(v_a_1496_);
lean_dec(v___x_1495_);
v___x_1498_ = lean_box(0);
v_isShared_1499_ = v_isSharedCheck_1503_;
goto v_resetjp_1497_;
}
v_resetjp_1497_:
{
lean_object* v___x_1501_; 
if (v_isShared_1499_ == 0)
{
v___x_1501_ = v___x_1498_;
goto v_reusejp_1500_;
}
else
{
lean_object* v_reuseFailAlloc_1502_; 
v_reuseFailAlloc_1502_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1502_, 0, v_a_1496_);
v___x_1501_ = v_reuseFailAlloc_1502_;
goto v_reusejp_1500_;
}
v_reusejp_1500_:
{
return v___x_1501_;
}
}
}
else
{
lean_object* v_a_1504_; lean_object* v_fst_1505_; lean_object* v_snd_1506_; lean_object* v___x_1507_; lean_object* v___x_1508_; 
v_a_1504_ = lean_ctor_get(v___x_1495_, 0);
lean_inc(v_a_1504_);
lean_dec_ref_known(v___x_1495_, 1);
v_fst_1505_ = lean_ctor_get(v_a_1504_, 0);
lean_inc(v_fst_1505_);
v_snd_1506_ = lean_ctor_get(v_a_1504_, 1);
lean_inc(v_snd_1506_);
lean_dec(v_a_1504_);
v___x_1507_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__43));
lean_inc(v_streamSize_705_);
v___x_1508_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_streamSize_705_, v___x_1507_, v_snd_1506_);
if (lean_obj_tag(v___x_1508_) == 0)
{
lean_object* v_a_1509_; lean_object* v___x_1511_; uint8_t v_isShared_1512_; uint8_t v_isSharedCheck_1516_; 
lean_dec(v_fst_1505_);
lean_dec(v_fst_1493_);
lean_dec(v_fst_1480_);
lean_dec(v_fst_1467_);
lean_dec(v_fst_1453_);
lean_dec(v_fst_1440_);
lean_dec(v_fst_1426_);
lean_dec(v_fst_1412_);
lean_dec(v_deviation_914_);
lean_dec_ref(v_deviationAxis_913_);
lean_dec_ref(v_channel_912_);
lean_dec_ref(v_assumptions_911_);
lean_dec_ref(v_op_560_);
v_a_1509_ = lean_ctor_get(v___x_1508_, 0);
v_isSharedCheck_1516_ = !lean_is_exclusive(v___x_1508_);
if (v_isSharedCheck_1516_ == 0)
{
v___x_1511_ = v___x_1508_;
v_isShared_1512_ = v_isSharedCheck_1516_;
goto v_resetjp_1510_;
}
else
{
lean_inc(v_a_1509_);
lean_dec(v___x_1508_);
v___x_1511_ = lean_box(0);
v_isShared_1512_ = v_isSharedCheck_1516_;
goto v_resetjp_1510_;
}
v_resetjp_1510_:
{
lean_object* v___x_1514_; 
if (v_isShared_1512_ == 0)
{
v___x_1514_ = v___x_1511_;
goto v_reusejp_1513_;
}
else
{
lean_object* v_reuseFailAlloc_1515_; 
v_reuseFailAlloc_1515_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1515_, 0, v_a_1509_);
v___x_1514_ = v_reuseFailAlloc_1515_;
goto v_reusejp_1513_;
}
v_reusejp_1513_:
{
return v___x_1514_;
}
}
}
else
{
lean_object* v_a_1517_; lean_object* v_fst_1518_; lean_object* v_snd_1519_; lean_object* v_activationAlignment_1520_; lean_object* v___x_1521_; 
v_a_1517_ = lean_ctor_get(v___x_1508_, 0);
lean_inc(v_a_1517_);
lean_dec_ref_known(v___x_1508_, 1);
v_fst_1518_ = lean_ctor_get(v_a_1517_, 0);
lean_inc(v_fst_1518_);
v_snd_1519_ = lean_ctor_get(v_a_1517_, 1);
lean_inc(v_snd_1519_);
lean_dec(v_a_1517_);
v_activationAlignment_1520_ = lean_ctor_get(v_assumptions_911_, 3);
lean_inc_ref(v_activationAlignment_1520_);
v___x_1521_ = lp_TensorEngine_TensorEngine_Rules_alignedGain(v_fst_1518_, v_activationAlignment_1520_, v_snd_1519_);
if (lean_obj_tag(v___x_1521_) == 0)
{
lean_object* v_a_1522_; lean_object* v___x_1524_; uint8_t v_isShared_1525_; uint8_t v_isSharedCheck_1529_; 
lean_dec(v_fst_1505_);
lean_dec(v_fst_1493_);
lean_dec(v_fst_1480_);
lean_dec(v_fst_1467_);
lean_dec(v_fst_1453_);
lean_dec(v_fst_1440_);
lean_dec(v_fst_1426_);
lean_dec(v_fst_1412_);
lean_dec(v_deviation_914_);
lean_dec_ref(v_deviationAxis_913_);
lean_dec_ref(v_channel_912_);
lean_dec_ref(v_assumptions_911_);
lean_dec_ref(v_op_560_);
v_a_1522_ = lean_ctor_get(v___x_1521_, 0);
v_isSharedCheck_1529_ = !lean_is_exclusive(v___x_1521_);
if (v_isSharedCheck_1529_ == 0)
{
v___x_1524_ = v___x_1521_;
v_isShared_1525_ = v_isSharedCheck_1529_;
goto v_resetjp_1523_;
}
else
{
lean_inc(v_a_1522_);
lean_dec(v___x_1521_);
v___x_1524_ = lean_box(0);
v_isShared_1525_ = v_isSharedCheck_1529_;
goto v_resetjp_1523_;
}
v_resetjp_1523_:
{
lean_object* v___x_1527_; 
if (v_isShared_1525_ == 0)
{
v___x_1527_ = v___x_1524_;
goto v_reusejp_1526_;
}
else
{
lean_object* v_reuseFailAlloc_1528_; 
v_reuseFailAlloc_1528_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1528_, 0, v_a_1522_);
v___x_1527_ = v_reuseFailAlloc_1528_;
goto v_reusejp_1526_;
}
v_reusejp_1526_:
{
return v___x_1527_;
}
}
}
else
{
lean_object* v_a_1530_; lean_object* v_fst_1531_; lean_object* v_snd_1532_; lean_object* v___x_1533_; uint8_t v___x_1534_; 
v_a_1530_ = lean_ctor_get(v___x_1521_, 0);
lean_inc(v_a_1530_);
lean_dec_ref_known(v___x_1521_, 1);
v_fst_1531_ = lean_ctor_get(v_a_1530_, 0);
lean_inc(v_fst_1531_);
v_snd_1532_ = lean_ctor_get(v_a_1530_, 1);
lean_inc(v_snd_1532_);
lean_dec(v_a_1530_);
v___x_1533_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_hyperMixed_spec__0___redArg___closed__1));
v___x_1534_ = lean_string_dec_eq(v_channel_912_, v___x_1533_);
if (v___x_1534_ == 0)
{
v___y_975_ = v_fst_1493_;
v___y_976_ = v_fst_1531_;
v___y_977_ = v_fst_1467_;
v___y_978_ = v___x_1395_;
v___y_979_ = v_snd_1532_;
v___y_980_ = v_fst_1412_;
v___y_981_ = v_fst_1453_;
v___y_982_ = v_fst_1426_;
v___y_983_ = v_fst_1440_;
v___y_984_ = v_fst_1505_;
v___y_985_ = v_fst_1480_;
v___y_986_ = v___x_1534_;
goto v___jp_974_;
}
else
{
uint8_t v___x_1535_; 
v___x_1535_ = lean_string_dec_eq(v_deviationAxis_913_, v_streamAxis_706_);
v___y_975_ = v_fst_1493_;
v___y_976_ = v_fst_1531_;
v___y_977_ = v_fst_1467_;
v___y_978_ = v___x_1395_;
v___y_979_ = v_snd_1532_;
v___y_980_ = v_fst_1412_;
v___y_981_ = v_fst_1453_;
v___y_982_ = v_fst_1426_;
v___y_983_ = v_fst_1440_;
v___y_984_ = v_fst_1505_;
v___y_985_ = v_fst_1480_;
v___y_986_ = v___x_1535_;
goto v___jp_974_;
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
lean_object* v___x_1536_; lean_object* v___x_1537_; lean_object* v___x_1538_; 
lean_dec(v_deviation_914_);
lean_dec_ref(v_deviationAxis_913_);
lean_dec_ref(v_channel_912_);
lean_del_object(v___x_808_);
lean_dec_ref(v_ctx_564_);
v___x_1536_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__44));
lean_inc(v_xs_561_);
lean_inc_ref(v_op_560_);
v___x_1537_ = lp_TensorEngine_TensorEngine_Rules_slot___redArg(v_op_560_, v_xs_561_, v___x_1536_);
v___x_1538_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v___x_1537_, v___x_1536_, v_snd_811_);
if (lean_obj_tag(v___x_1538_) == 0)
{
lean_object* v_a_1539_; lean_object* v___x_1541_; uint8_t v_isShared_1542_; uint8_t v_isSharedCheck_1546_; 
lean_dec_ref(v_assumptions_911_);
lean_dec(v_dxs_562_);
lean_dec(v_xs_561_);
lean_dec_ref(v_op_560_);
v_a_1539_ = lean_ctor_get(v___x_1538_, 0);
v_isSharedCheck_1546_ = !lean_is_exclusive(v___x_1538_);
if (v_isSharedCheck_1546_ == 0)
{
v___x_1541_ = v___x_1538_;
v_isShared_1542_ = v_isSharedCheck_1546_;
goto v_resetjp_1540_;
}
else
{
lean_inc(v_a_1539_);
lean_dec(v___x_1538_);
v___x_1541_ = lean_box(0);
v_isShared_1542_ = v_isSharedCheck_1546_;
goto v_resetjp_1540_;
}
v_resetjp_1540_:
{
lean_object* v___x_1544_; 
if (v_isShared_1542_ == 0)
{
v___x_1544_ = v___x_1541_;
goto v_reusejp_1543_;
}
else
{
lean_object* v_reuseFailAlloc_1545_; 
v_reuseFailAlloc_1545_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1545_, 0, v_a_1539_);
v___x_1544_ = v_reuseFailAlloc_1545_;
goto v_reusejp_1543_;
}
v_reusejp_1543_:
{
return v___x_1544_;
}
}
}
else
{
lean_object* v_a_1547_; lean_object* v_fst_1548_; lean_object* v_snd_1549_; lean_object* v___x_1550_; lean_object* v___x_1551_; lean_object* v___x_1552_; 
v_a_1547_ = lean_ctor_get(v___x_1538_, 0);
lean_inc(v_a_1547_);
lean_dec_ref_known(v___x_1538_, 1);
v_fst_1548_ = lean_ctor_get(v_a_1547_, 0);
lean_inc(v_fst_1548_);
v_snd_1549_ = lean_ctor_get(v_a_1547_, 1);
lean_inc(v_snd_1549_);
lean_dec(v_a_1547_);
v___x_1550_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__45));
lean_inc(v_xs_561_);
lean_inc_ref(v_op_560_);
v___x_1551_ = lp_TensorEngine_TensorEngine_Rules_slot___redArg(v_op_560_, v_xs_561_, v___x_1550_);
v___x_1552_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v___x_1551_, v___x_1550_, v_snd_1549_);
if (lean_obj_tag(v___x_1552_) == 0)
{
lean_object* v_a_1553_; lean_object* v___x_1555_; uint8_t v_isShared_1556_; uint8_t v_isSharedCheck_1560_; 
lean_dec(v_fst_1548_);
lean_dec_ref(v_assumptions_911_);
lean_dec(v_dxs_562_);
lean_dec(v_xs_561_);
lean_dec_ref(v_op_560_);
v_a_1553_ = lean_ctor_get(v___x_1552_, 0);
v_isSharedCheck_1560_ = !lean_is_exclusive(v___x_1552_);
if (v_isSharedCheck_1560_ == 0)
{
v___x_1555_ = v___x_1552_;
v_isShared_1556_ = v_isSharedCheck_1560_;
goto v_resetjp_1554_;
}
else
{
lean_inc(v_a_1553_);
lean_dec(v___x_1552_);
v___x_1555_ = lean_box(0);
v_isShared_1556_ = v_isSharedCheck_1560_;
goto v_resetjp_1554_;
}
v_resetjp_1554_:
{
lean_object* v___x_1558_; 
if (v_isShared_1556_ == 0)
{
v___x_1558_ = v___x_1555_;
goto v_reusejp_1557_;
}
else
{
lean_object* v_reuseFailAlloc_1559_; 
v_reuseFailAlloc_1559_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1559_, 0, v_a_1553_);
v___x_1558_ = v_reuseFailAlloc_1559_;
goto v_reusejp_1557_;
}
v_reusejp_1557_:
{
return v___x_1558_;
}
}
}
else
{
lean_object* v_a_1561_; lean_object* v_fst_1562_; lean_object* v_snd_1563_; lean_object* v___x_1564_; lean_object* v___x_1565_; lean_object* v___x_1566_; 
v_a_1561_ = lean_ctor_get(v___x_1552_, 0);
lean_inc(v_a_1561_);
lean_dec_ref_known(v___x_1552_, 1);
v_fst_1562_ = lean_ctor_get(v_a_1561_, 0);
lean_inc(v_fst_1562_);
v_snd_1563_ = lean_ctor_get(v_a_1561_, 1);
lean_inc(v_snd_1563_);
lean_dec(v_a_1561_);
v___x_1564_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__8___redArg___closed__0));
lean_inc(v_xs_561_);
lean_inc_ref(v_op_560_);
v___x_1565_ = lp_TensorEngine_TensorEngine_Rules_slot___redArg(v_op_560_, v_xs_561_, v___x_1564_);
v___x_1566_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v___x_1565_, v___x_1564_, v_snd_1563_);
if (lean_obj_tag(v___x_1566_) == 0)
{
lean_object* v_a_1567_; lean_object* v___x_1569_; uint8_t v_isShared_1570_; uint8_t v_isSharedCheck_1574_; 
lean_dec(v_fst_1562_);
lean_dec(v_fst_1548_);
lean_dec_ref(v_assumptions_911_);
lean_dec(v_dxs_562_);
lean_dec(v_xs_561_);
lean_dec_ref(v_op_560_);
v_a_1567_ = lean_ctor_get(v___x_1566_, 0);
v_isSharedCheck_1574_ = !lean_is_exclusive(v___x_1566_);
if (v_isSharedCheck_1574_ == 0)
{
v___x_1569_ = v___x_1566_;
v_isShared_1570_ = v_isSharedCheck_1574_;
goto v_resetjp_1568_;
}
else
{
lean_inc(v_a_1567_);
lean_dec(v___x_1566_);
v___x_1569_ = lean_box(0);
v_isShared_1570_ = v_isSharedCheck_1574_;
goto v_resetjp_1568_;
}
v_resetjp_1568_:
{
lean_object* v___x_1572_; 
if (v_isShared_1570_ == 0)
{
v___x_1572_ = v___x_1569_;
goto v_reusejp_1571_;
}
else
{
lean_object* v_reuseFailAlloc_1573_; 
v_reuseFailAlloc_1573_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1573_, 0, v_a_1567_);
v___x_1572_ = v_reuseFailAlloc_1573_;
goto v_reusejp_1571_;
}
v_reusejp_1571_:
{
return v___x_1572_;
}
}
}
else
{
lean_object* v_a_1575_; lean_object* v_fst_1576_; lean_object* v_snd_1577_; lean_object* v___x_1578_; lean_object* v___x_1579_; 
v_a_1575_ = lean_ctor_get(v___x_1566_, 0);
lean_inc(v_a_1575_);
lean_dec_ref_known(v___x_1566_, 1);
v_fst_1576_ = lean_ctor_get(v_a_1575_, 0);
lean_inc(v_fst_1576_);
v_snd_1577_ = lean_ctor_get(v_a_1575_, 1);
lean_inc(v_snd_1577_);
lean_dec(v_a_1575_);
v___x_1578_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__46));
lean_inc_ref(v_op_560_);
v___x_1579_ = lp_TensorEngine_TensorEngine_Rules_slot___redArg(v_op_560_, v_xs_561_, v___x_1578_);
if (lean_obj_tag(v___x_1579_) == 0)
{
lean_object* v___x_1580_; 
v___x_1580_ = lean_box(0);
v___y_1041_ = v___x_1578_;
v___y_1042_ = v_snd_1577_;
v___y_1043_ = v_fst_1562_;
v___y_1044_ = v_fst_1548_;
v___y_1045_ = v_fst_1576_;
v___y_1046_ = v___x_1550_;
v___y_1047_ = v___x_1536_;
v___y_1048_ = v___x_1564_;
v___y_1049_ = v___x_1580_;
goto v___jp_1040_;
}
else
{
lean_object* v_val_1581_; 
v_val_1581_ = lean_ctor_get(v___x_1579_, 0);
lean_inc(v_val_1581_);
lean_dec_ref_known(v___x_1579_, 1);
v___y_1041_ = v___x_1578_;
v___y_1042_ = v_snd_1577_;
v___y_1043_ = v_fst_1562_;
v___y_1044_ = v_fst_1548_;
v___y_1045_ = v_fst_1576_;
v___y_1046_ = v___x_1550_;
v___y_1047_ = v___x_1536_;
v___y_1048_ = v___x_1564_;
v___y_1049_ = v_val_1581_;
goto v___jp_1040_;
}
}
}
}
}
}
else
{
lean_inc(v_rows_698_);
lean_dec(v_deviation_914_);
lean_dec_ref(v_deviationAxis_913_);
lean_dec_ref(v_channel_912_);
lean_dec_ref(v_assumptions_911_);
lean_dec_ref(v_ctx_564_);
lean_dec(v_dxs_562_);
lean_dec(v_xs_561_);
lean_dec_ref(v_op_560_);
if (lean_obj_tag(v_fst_810_) == 0)
{
lean_object* v___x_1582_; lean_object* v___x_1583_; lean_object* v___x_1585_; 
lean_dec(v_rows_698_);
v___x_1582_ = lean_box(0);
v___x_1583_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1583_, 0, v___x_1582_);
lean_ctor_set(v___x_1583_, 1, v_snd_811_);
if (v_isShared_809_ == 0)
{
lean_ctor_set(v___x_808_, 0, v___x_1583_);
v___x_1585_ = v___x_808_;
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
else
{
lean_object* v_val_1587_; lean_object* v___x_1588_; lean_object* v_a_1589_; lean_object* v_snd_1590_; lean_object* v___x_1592_; uint8_t v_isShared_1593_; uint8_t v_isSharedCheck_1624_; 
lean_del_object(v___x_808_);
v_val_1587_ = lean_ctor_get(v_fst_810_, 0);
lean_inc_n(v_val_1587_, 2);
lean_dec_ref_known(v_fst_810_, 1);
v___x_1588_ = lp_TensorEngine_TensorEngine_Rules_bounded(v_val_1587_, v_snd_811_);
v_a_1589_ = lean_ctor_get(v___x_1588_, 0);
lean_inc(v_a_1589_);
lean_dec_ref(v___x_1588_);
v_snd_1590_ = lean_ctor_get(v_a_1589_, 1);
v_isSharedCheck_1624_ = !lean_is_exclusive(v_a_1589_);
if (v_isSharedCheck_1624_ == 0)
{
lean_object* v_unused_1625_; 
v_unused_1625_ = lean_ctor_get(v_a_1589_, 0);
lean_dec(v_unused_1625_);
v___x_1592_ = v_a_1589_;
v_isShared_1593_ = v_isSharedCheck_1624_;
goto v_resetjp_1591_;
}
else
{
lean_inc(v_snd_1590_);
lean_dec(v_a_1589_);
v___x_1592_ = lean_box(0);
v_isShared_1593_ = v_isSharedCheck_1624_;
goto v_resetjp_1591_;
}
v_resetjp_1591_:
{
lean_object* v___x_1594_; lean_object* v___x_1595_; 
v___x_1594_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__47));
v___x_1595_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_rows_698_, v___x_1594_, v_snd_1590_);
if (lean_obj_tag(v___x_1595_) == 0)
{
lean_object* v_a_1596_; lean_object* v___x_1598_; uint8_t v_isShared_1599_; uint8_t v_isSharedCheck_1603_; 
lean_del_object(v___x_1592_);
lean_dec(v_val_1587_);
v_a_1596_ = lean_ctor_get(v___x_1595_, 0);
v_isSharedCheck_1603_ = !lean_is_exclusive(v___x_1595_);
if (v_isSharedCheck_1603_ == 0)
{
v___x_1598_ = v___x_1595_;
v_isShared_1599_ = v_isSharedCheck_1603_;
goto v_resetjp_1597_;
}
else
{
lean_inc(v_a_1596_);
lean_dec(v___x_1595_);
v___x_1598_ = lean_box(0);
v_isShared_1599_ = v_isSharedCheck_1603_;
goto v_resetjp_1597_;
}
v_resetjp_1597_:
{
lean_object* v___x_1601_; 
if (v_isShared_1599_ == 0)
{
v___x_1601_ = v___x_1598_;
goto v_reusejp_1600_;
}
else
{
lean_object* v_reuseFailAlloc_1602_; 
v_reuseFailAlloc_1602_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1602_, 0, v_a_1596_);
v___x_1601_ = v_reuseFailAlloc_1602_;
goto v_reusejp_1600_;
}
v_reusejp_1600_:
{
return v___x_1601_;
}
}
}
else
{
lean_object* v_a_1604_; lean_object* v_fst_1605_; lean_object* v_snd_1606_; lean_object* v___x_1608_; uint8_t v_isShared_1609_; uint8_t v_isSharedCheck_1623_; 
v_a_1604_ = lean_ctor_get(v___x_1595_, 0);
lean_inc(v_a_1604_);
lean_dec_ref_known(v___x_1595_, 1);
v_fst_1605_ = lean_ctor_get(v_a_1604_, 0);
v_snd_1606_ = lean_ctor_get(v_a_1604_, 1);
v_isSharedCheck_1623_ = !lean_is_exclusive(v_a_1604_);
if (v_isSharedCheck_1623_ == 0)
{
v___x_1608_ = v_a_1604_;
v_isShared_1609_ = v_isSharedCheck_1623_;
goto v_resetjp_1607_;
}
else
{
lean_inc(v_snd_1606_);
lean_inc(v_fst_1605_);
lean_dec(v_a_1604_);
v___x_1608_ = lean_box(0);
v_isShared_1609_ = v_isSharedCheck_1623_;
goto v_resetjp_1607_;
}
v_resetjp_1607_:
{
lean_object* v___x_1610_; lean_object* v___x_1611_; lean_object* v___x_1613_; 
v___x_1610_ = lp_TensorEngine_TensorEngine_Rules_Claims_SINKHORN__STEP__DERIVATIVE;
v___x_1611_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__8___redArg___closed__0));
if (v_isShared_1609_ == 0)
{
lean_ctor_set(v___x_1608_, 1, v_val_1587_);
lean_ctor_set(v___x_1608_, 0, v___x_1611_);
v___x_1613_ = v___x_1608_;
goto v_reusejp_1612_;
}
else
{
lean_object* v_reuseFailAlloc_1622_; 
v_reuseFailAlloc_1622_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1622_, 0, v___x_1611_);
lean_ctor_set(v_reuseFailAlloc_1622_, 1, v_val_1587_);
v___x_1613_ = v_reuseFailAlloc_1622_;
goto v_reusejp_1612_;
}
v_reusejp_1612_:
{
lean_object* v___x_1614_; lean_object* v___x_1616_; 
v___x_1614_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__48));
if (v_isShared_1593_ == 0)
{
lean_ctor_set(v___x_1592_, 1, v_fst_1605_);
lean_ctor_set(v___x_1592_, 0, v___x_1614_);
v___x_1616_ = v___x_1592_;
goto v_reusejp_1615_;
}
else
{
lean_object* v_reuseFailAlloc_1621_; 
v_reuseFailAlloc_1621_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1621_, 0, v___x_1614_);
lean_ctor_set(v_reuseFailAlloc_1621_, 1, v_fst_1605_);
v___x_1616_ = v_reuseFailAlloc_1621_;
goto v_reusejp_1615_;
}
v_reusejp_1615_:
{
lean_object* v___x_1617_; lean_object* v___x_1618_; lean_object* v___x_1619_; lean_object* v___x_1620_; 
v___x_1617_ = lean_box(0);
v___x_1618_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1618_, 0, v___x_1616_);
lean_ctor_set(v___x_1618_, 1, v___x_1617_);
v___x_1619_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1619_, 0, v___x_1613_);
lean_ctor_set(v___x_1619_, 1, v___x_1618_);
v___x_1620_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_1610_, v___x_1619_, v_snd_1606_);
lean_dec_ref_known(v___x_1619_, 2);
return v___x_1620_;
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
lean_object* v___x_1626_; 
lean_inc(v_top_697_);
lean_del_object(v___x_808_);
v___x_1626_ = lp_TensorEngine_TensorEngine_Rules_routeWeights(v_op_560_, v_fst_791_, v_snd_811_);
if (lean_obj_tag(v___x_1626_) == 0)
{
lean_object* v_a_1627_; lean_object* v___x_1629_; uint8_t v_isShared_1630_; uint8_t v_isSharedCheck_1634_; 
lean_dec(v_fst_810_);
lean_dec(v_top_697_);
lean_dec_ref(v_ctx_564_);
lean_dec(v_dxs_562_);
lean_dec(v_xs_561_);
v_a_1627_ = lean_ctor_get(v___x_1626_, 0);
v_isSharedCheck_1634_ = !lean_is_exclusive(v___x_1626_);
if (v_isSharedCheck_1634_ == 0)
{
v___x_1629_ = v___x_1626_;
v_isShared_1630_ = v_isSharedCheck_1634_;
goto v_resetjp_1628_;
}
else
{
lean_inc(v_a_1627_);
lean_dec(v___x_1626_);
v___x_1629_ = lean_box(0);
v_isShared_1630_ = v_isSharedCheck_1634_;
goto v_resetjp_1628_;
}
v_resetjp_1628_:
{
lean_object* v___x_1632_; 
if (v_isShared_1630_ == 0)
{
v___x_1632_ = v___x_1629_;
goto v_reusejp_1631_;
}
else
{
lean_object* v_reuseFailAlloc_1633_; 
v_reuseFailAlloc_1633_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1633_, 0, v_a_1627_);
v___x_1632_ = v_reuseFailAlloc_1633_;
goto v_reusejp_1631_;
}
v_reusejp_1631_:
{
return v___x_1632_;
}
}
}
else
{
lean_object* v_a_1635_; lean_object* v_fst_1636_; lean_object* v_snd_1637_; lean_object* v___x_1639_; uint8_t v_isShared_1640_; uint8_t v_isSharedCheck_1709_; 
v_a_1635_ = lean_ctor_get(v___x_1626_, 0);
lean_inc(v_a_1635_);
lean_dec_ref_known(v___x_1626_, 1);
v_fst_1636_ = lean_ctor_get(v_a_1635_, 0);
v_snd_1637_ = lean_ctor_get(v_a_1635_, 1);
v_isSharedCheck_1709_ = !lean_is_exclusive(v_a_1635_);
if (v_isSharedCheck_1709_ == 0)
{
v___x_1639_ = v_a_1635_;
v_isShared_1640_ = v_isSharedCheck_1709_;
goto v_resetjp_1638_;
}
else
{
lean_inc(v_snd_1637_);
lean_inc(v_fst_1636_);
lean_dec(v_a_1635_);
v___x_1639_ = lean_box(0);
v_isShared_1640_ = v_isSharedCheck_1709_;
goto v_resetjp_1638_;
}
v_resetjp_1638_:
{
lean_object* v_fst_1641_; lean_object* v_snd_1642_; lean_object* v___x_1644_; uint8_t v_isShared_1645_; uint8_t v_isSharedCheck_1708_; 
v_fst_1641_ = lean_ctor_get(v_fst_1636_, 0);
v_snd_1642_ = lean_ctor_get(v_fst_1636_, 1);
v_isSharedCheck_1708_ = !lean_is_exclusive(v_fst_1636_);
if (v_isSharedCheck_1708_ == 0)
{
v___x_1644_ = v_fst_1636_;
v_isShared_1645_ = v_isSharedCheck_1708_;
goto v_resetjp_1643_;
}
else
{
lean_inc(v_snd_1642_);
lean_inc(v_fst_1641_);
lean_dec(v_fst_1636_);
v___x_1644_ = lean_box(0);
v_isShared_1645_ = v_isSharedCheck_1708_;
goto v_resetjp_1643_;
}
v_resetjp_1643_:
{
lean_object* v___x_1646_; lean_object* v___x_1647_; lean_object* v___x_1648_; 
v___x_1646_ = lean_unsigned_to_nat(1u);
v___x_1647_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__49));
v___x_1648_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_dxs_562_, v___x_1646_, v___x_1647_, v_snd_1637_);
lean_dec(v_dxs_562_);
if (lean_obj_tag(v___x_1648_) == 0)
{
lean_object* v_a_1649_; lean_object* v___x_1651_; uint8_t v_isShared_1652_; uint8_t v_isSharedCheck_1656_; 
lean_del_object(v___x_1644_);
lean_dec(v_snd_1642_);
lean_dec(v_fst_1641_);
lean_del_object(v___x_1639_);
lean_dec(v_fst_810_);
lean_dec(v_top_697_);
lean_dec_ref(v_ctx_564_);
lean_dec(v_xs_561_);
v_a_1649_ = lean_ctor_get(v___x_1648_, 0);
v_isSharedCheck_1656_ = !lean_is_exclusive(v___x_1648_);
if (v_isSharedCheck_1656_ == 0)
{
v___x_1651_ = v___x_1648_;
v_isShared_1652_ = v_isSharedCheck_1656_;
goto v_resetjp_1650_;
}
else
{
lean_inc(v_a_1649_);
lean_dec(v___x_1648_);
v___x_1651_ = lean_box(0);
v_isShared_1652_ = v_isSharedCheck_1656_;
goto v_resetjp_1650_;
}
v_resetjp_1650_:
{
lean_object* v___x_1654_; 
if (v_isShared_1652_ == 0)
{
v___x_1654_ = v___x_1651_;
goto v_reusejp_1653_;
}
else
{
lean_object* v_reuseFailAlloc_1655_; 
v_reuseFailAlloc_1655_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1655_, 0, v_a_1649_);
v___x_1654_ = v_reuseFailAlloc_1655_;
goto v_reusejp_1653_;
}
v_reusejp_1653_:
{
return v___x_1654_;
}
}
}
else
{
lean_object* v_a_1657_; 
v_a_1657_ = lean_ctor_get(v___x_1648_, 0);
lean_inc(v_a_1657_);
lean_dec_ref_known(v___x_1648_, 1);
if (lean_obj_tag(v_fst_810_) == 1)
{
if (lean_obj_tag(v_snd_1642_) == 1)
{
lean_object* v_fst_1658_; lean_object* v_snd_1659_; lean_object* v___x_1661_; uint8_t v_isShared_1662_; uint8_t v_isSharedCheck_1703_; 
v_fst_1658_ = lean_ctor_get(v_a_1657_, 0);
v_snd_1659_ = lean_ctor_get(v_a_1657_, 1);
v_isSharedCheck_1703_ = !lean_is_exclusive(v_a_1657_);
if (v_isSharedCheck_1703_ == 0)
{
v___x_1661_ = v_a_1657_;
v_isShared_1662_ = v_isSharedCheck_1703_;
goto v_resetjp_1660_;
}
else
{
lean_inc(v_snd_1659_);
lean_inc(v_fst_1658_);
lean_dec(v_a_1657_);
v___x_1661_ = lean_box(0);
v_isShared_1662_ = v_isSharedCheck_1703_;
goto v_resetjp_1660_;
}
v_resetjp_1660_:
{
lean_object* v_val_1663_; lean_object* v_val_1664_; lean_object* v___x_1666_; uint8_t v_isShared_1667_; uint8_t v_isSharedCheck_1702_; 
v_val_1663_ = lean_ctor_get(v_fst_810_, 0);
lean_inc(v_val_1663_);
lean_dec_ref_known(v_fst_810_, 1);
v_val_1664_ = lean_ctor_get(v_snd_1642_, 0);
v_isSharedCheck_1702_ = !lean_is_exclusive(v_snd_1642_);
if (v_isSharedCheck_1702_ == 0)
{
v___x_1666_ = v_snd_1642_;
v_isShared_1667_ = v_isSharedCheck_1702_;
goto v_resetjp_1665_;
}
else
{
lean_inc(v_val_1664_);
lean_dec(v_snd_1642_);
v___x_1666_ = lean_box(0);
v_isShared_1667_ = v_isSharedCheck_1702_;
goto v_resetjp_1665_;
}
v_resetjp_1665_:
{
lean_object* v___x_1668_; lean_object* v___x_1669_; lean_object* v___x_1671_; 
v___x_1668_ = lp_TensorEngine_TensorEngine_Rules_Claims_ROUTE__WEIGHT__CHANGE;
v___x_1669_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__50));
if (v_isShared_1662_ == 0)
{
lean_ctor_set(v___x_1661_, 1, v_val_1663_);
lean_ctor_set(v___x_1661_, 0, v___x_1669_);
v___x_1671_ = v___x_1661_;
goto v_reusejp_1670_;
}
else
{
lean_object* v_reuseFailAlloc_1701_; 
v_reuseFailAlloc_1701_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1701_, 0, v___x_1669_);
lean_ctor_set(v_reuseFailAlloc_1701_, 1, v_val_1663_);
v___x_1671_ = v_reuseFailAlloc_1701_;
goto v_reusejp_1670_;
}
v_reusejp_1670_:
{
lean_object* v___x_1672_; lean_object* v___x_1674_; 
v___x_1672_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__51));
if (v_isShared_1645_ == 0)
{
lean_ctor_set(v___x_1644_, 1, v_val_1664_);
lean_ctor_set(v___x_1644_, 0, v___x_1672_);
v___x_1674_ = v___x_1644_;
goto v_reusejp_1673_;
}
else
{
lean_object* v_reuseFailAlloc_1700_; 
v_reuseFailAlloc_1700_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1700_, 0, v___x_1672_);
lean_ctor_set(v_reuseFailAlloc_1700_, 1, v_val_1664_);
v___x_1674_ = v_reuseFailAlloc_1700_;
goto v_reusejp_1673_;
}
v_reusejp_1673_:
{
lean_object* v___x_1675_; lean_object* v___x_1677_; 
v___x_1675_ = lean_box(0);
if (v_isShared_1640_ == 0)
{
lean_ctor_set_tag(v___x_1639_, 1);
lean_ctor_set(v___x_1639_, 1, v___x_1675_);
lean_ctor_set(v___x_1639_, 0, v___x_1674_);
v___x_1677_ = v___x_1639_;
goto v_reusejp_1676_;
}
else
{
lean_object* v_reuseFailAlloc_1699_; 
v_reuseFailAlloc_1699_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1699_, 0, v___x_1674_);
lean_ctor_set(v_reuseFailAlloc_1699_, 1, v___x_1675_);
v___x_1677_ = v_reuseFailAlloc_1699_;
goto v_reusejp_1676_;
}
v_reusejp_1676_:
{
lean_object* v___x_1678_; lean_object* v___x_1679_; 
v___x_1678_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1678_, 0, v___x_1671_);
lean_ctor_set(v___x_1678_, 1, v___x_1677_);
v___x_1679_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_1668_, v___x_1678_, v_snd_1659_);
lean_dec_ref_known(v___x_1678_, 2);
if (lean_obj_tag(v___x_1679_) == 0)
{
lean_del_object(v___x_1666_);
lean_dec(v_fst_1658_);
lean_dec(v_fst_1641_);
lean_dec(v_top_697_);
lean_dec_ref(v_ctx_564_);
lean_dec(v_xs_561_);
return v___x_1679_;
}
else
{
lean_object* v_a_1680_; lean_object* v_fst_1681_; lean_object* v_snd_1682_; lean_object* v___x_1683_; lean_object* v___x_1684_; 
v_a_1680_ = lean_ctor_get(v___x_1679_, 0);
lean_inc(v_a_1680_);
lean_dec_ref_known(v___x_1679_, 1);
v_fst_1681_ = lean_ctor_get(v_a_1680_, 0);
lean_inc(v_fst_1681_);
v_snd_1682_ = lean_ctor_get(v_a_1680_, 1);
lean_inc(v_snd_1682_);
lean_dec(v_a_1680_);
v___x_1683_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__52));
v___x_1684_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_fst_1681_, v___x_730_, v___x_1683_, v_snd_1682_);
lean_dec(v_fst_1681_);
if (lean_obj_tag(v___x_1684_) == 0)
{
lean_object* v_a_1685_; lean_object* v___x_1687_; uint8_t v_isShared_1688_; uint8_t v_isSharedCheck_1692_; 
lean_del_object(v___x_1666_);
lean_dec(v_fst_1658_);
lean_dec(v_fst_1641_);
lean_dec(v_top_697_);
lean_dec_ref(v_ctx_564_);
lean_dec(v_xs_561_);
v_a_1685_ = lean_ctor_get(v___x_1684_, 0);
v_isSharedCheck_1692_ = !lean_is_exclusive(v___x_1684_);
if (v_isSharedCheck_1692_ == 0)
{
v___x_1687_ = v___x_1684_;
v_isShared_1688_ = v_isSharedCheck_1692_;
goto v_resetjp_1686_;
}
else
{
lean_inc(v_a_1685_);
lean_dec(v___x_1684_);
v___x_1687_ = lean_box(0);
v_isShared_1688_ = v_isSharedCheck_1692_;
goto v_resetjp_1686_;
}
v_resetjp_1686_:
{
lean_object* v___x_1690_; 
if (v_isShared_1688_ == 0)
{
v___x_1690_ = v___x_1687_;
goto v_reusejp_1689_;
}
else
{
lean_object* v_reuseFailAlloc_1691_; 
v_reuseFailAlloc_1691_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1691_, 0, v_a_1685_);
v___x_1690_ = v_reuseFailAlloc_1691_;
goto v_reusejp_1689_;
}
v_reusejp_1689_:
{
return v___x_1690_;
}
}
}
else
{
lean_object* v_a_1693_; lean_object* v_fst_1694_; lean_object* v_snd_1695_; lean_object* v___x_1697_; 
v_a_1693_ = lean_ctor_get(v___x_1684_, 0);
lean_inc(v_a_1693_);
lean_dec_ref_known(v___x_1684_, 1);
v_fst_1694_ = lean_ctor_get(v_a_1693_, 0);
lean_inc(v_fst_1694_);
v_snd_1695_ = lean_ctor_get(v_a_1693_, 1);
lean_inc(v_snd_1695_);
lean_dec(v_a_1693_);
if (v_isShared_1667_ == 0)
{
lean_ctor_set(v___x_1666_, 0, v_fst_1694_);
v___x_1697_ = v___x_1666_;
goto v_reusejp_1696_;
}
else
{
lean_object* v_reuseFailAlloc_1698_; 
v_reuseFailAlloc_1698_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1698_, 0, v_fst_1694_);
v___x_1697_ = v_reuseFailAlloc_1698_;
goto v_reusejp_1696_;
}
v_reusejp_1696_:
{
v___y_1180_ = v___x_1646_;
v___y_1181_ = v_fst_1641_;
v___y_1182_ = v_fst_1658_;
v_dweight_1183_ = v___x_1697_;
v___y_1184_ = v_snd_1695_;
goto v___jp_1179_;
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
lean_object* v_fst_1704_; lean_object* v_snd_1705_; 
lean_del_object(v___x_1644_);
lean_dec(v_snd_1642_);
lean_del_object(v___x_1639_);
v_fst_1704_ = lean_ctor_get(v_a_1657_, 0);
lean_inc(v_fst_1704_);
v_snd_1705_ = lean_ctor_get(v_a_1657_, 1);
lean_inc(v_snd_1705_);
lean_dec(v_a_1657_);
v___y_1180_ = v___x_1646_;
v___y_1181_ = v_fst_1641_;
v___y_1182_ = v_fst_1704_;
v_dweight_1183_ = v_fst_810_;
v___y_1184_ = v_snd_1705_;
goto v___jp_1179_;
}
}
else
{
lean_object* v_fst_1706_; lean_object* v_snd_1707_; 
lean_del_object(v___x_1644_);
lean_dec(v_snd_1642_);
lean_del_object(v___x_1639_);
v_fst_1706_ = lean_ctor_get(v_a_1657_, 0);
lean_inc(v_fst_1706_);
v_snd_1707_ = lean_ctor_get(v_a_1657_, 1);
lean_inc(v_snd_1707_);
lean_dec(v_a_1657_);
v___y_1180_ = v___x_1646_;
v___y_1181_ = v_fst_1641_;
v___y_1182_ = v_fst_1706_;
v_dweight_1183_ = v_fst_810_;
v___y_1184_ = v_snd_1707_;
goto v___jp_1179_;
}
}
}
}
}
}
}
else
{
lean_object* v___x_1710_; lean_object* v___x_1711_; 
lean_inc(v_keys_696_);
lean_del_object(v___x_808_);
lean_dec(v_fst_791_);
lean_dec_ref(v_ctx_564_);
lean_dec(v_dxs_562_);
lean_dec(v_xs_561_);
lean_dec_ref(v_op_560_);
v___x_1710_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__53));
v___x_1711_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_keys_696_, v___x_1710_, v_snd_811_);
if (lean_obj_tag(v___x_1711_) == 0)
{
lean_object* v_a_1712_; lean_object* v___x_1714_; uint8_t v_isShared_1715_; uint8_t v_isSharedCheck_1719_; 
lean_dec(v___y_1365_);
lean_dec(v_fst_810_);
v_a_1712_ = lean_ctor_get(v___x_1711_, 0);
v_isSharedCheck_1719_ = !lean_is_exclusive(v___x_1711_);
if (v_isSharedCheck_1719_ == 0)
{
v___x_1714_ = v___x_1711_;
v_isShared_1715_ = v_isSharedCheck_1719_;
goto v_resetjp_1713_;
}
else
{
lean_inc(v_a_1712_);
lean_dec(v___x_1711_);
v___x_1714_ = lean_box(0);
v_isShared_1715_ = v_isSharedCheck_1719_;
goto v_resetjp_1713_;
}
v_resetjp_1713_:
{
lean_object* v___x_1717_; 
if (v_isShared_1715_ == 0)
{
v___x_1717_ = v___x_1714_;
goto v_reusejp_1716_;
}
else
{
lean_object* v_reuseFailAlloc_1718_; 
v_reuseFailAlloc_1718_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1718_, 0, v_a_1712_);
v___x_1717_ = v_reuseFailAlloc_1718_;
goto v_reusejp_1716_;
}
v_reusejp_1716_:
{
return v___x_1717_;
}
}
}
else
{
lean_object* v_a_1720_; lean_object* v_fst_1721_; lean_object* v_snd_1722_; lean_object* v___x_1724_; uint8_t v_isShared_1725_; uint8_t v_isSharedCheck_1752_; 
v_a_1720_ = lean_ctor_get(v___x_1711_, 0);
lean_inc(v_a_1720_);
lean_dec_ref_known(v___x_1711_, 1);
v_fst_1721_ = lean_ctor_get(v_a_1720_, 0);
v_snd_1722_ = lean_ctor_get(v_a_1720_, 1);
v_isSharedCheck_1752_ = !lean_is_exclusive(v_a_1720_);
if (v_isSharedCheck_1752_ == 0)
{
v___x_1724_ = v_a_1720_;
v_isShared_1725_ = v_isSharedCheck_1752_;
goto v_resetjp_1723_;
}
else
{
lean_inc(v_snd_1722_);
lean_inc(v_fst_1721_);
lean_dec(v_a_1720_);
v___x_1724_ = lean_box(0);
v_isShared_1725_ = v_isSharedCheck_1752_;
goto v_resetjp_1723_;
}
v_resetjp_1723_:
{
lean_object* v___x_1726_; 
v___x_1726_ = lean_box(0);
if (lean_obj_tag(v_fst_810_) == 1)
{
lean_object* v_val_1727_; lean_object* v___x_1728_; lean_object* v_a_1729_; lean_object* v_snd_1730_; lean_object* v___x_1732_; uint8_t v_isShared_1733_; uint8_t v_isSharedCheck_1750_; 
v_val_1727_ = lean_ctor_get(v_fst_810_, 0);
lean_inc_n(v_val_1727_, 2);
lean_dec_ref_known(v_fst_810_, 1);
v___x_1728_ = lp_TensorEngine_TensorEngine_Rules_bounded(v_val_1727_, v_snd_1722_);
v_a_1729_ = lean_ctor_get(v___x_1728_, 0);
lean_inc(v_a_1729_);
lean_dec_ref(v___x_1728_);
v_snd_1730_ = lean_ctor_get(v_a_1729_, 1);
v_isSharedCheck_1750_ = !lean_is_exclusive(v_a_1729_);
if (v_isSharedCheck_1750_ == 0)
{
lean_object* v_unused_1751_; 
v_unused_1751_ = lean_ctor_get(v_a_1729_, 0);
lean_dec(v_unused_1751_);
v___x_1732_ = v_a_1729_;
v_isShared_1733_ = v_isSharedCheck_1750_;
goto v_resetjp_1731_;
}
else
{
lean_inc(v_snd_1730_);
lean_dec(v_a_1729_);
v___x_1732_ = lean_box(0);
v_isShared_1733_ = v_isSharedCheck_1750_;
goto v_resetjp_1731_;
}
v_resetjp_1731_:
{
lean_object* v___x_1734_; lean_object* v___x_1735_; lean_object* v___x_1737_; 
v___x_1734_ = lp_TensorEngine_TensorEngine_Rules_Claims_BLOCK__SOFTMAX__DERIVATIVE;
v___x_1735_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__8___redArg___closed__0));
if (v_isShared_1733_ == 0)
{
lean_ctor_set(v___x_1732_, 1, v_val_1727_);
lean_ctor_set(v___x_1732_, 0, v___x_1735_);
v___x_1737_ = v___x_1732_;
goto v_reusejp_1736_;
}
else
{
lean_object* v_reuseFailAlloc_1749_; 
v_reuseFailAlloc_1749_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1749_, 0, v___x_1735_);
lean_ctor_set(v_reuseFailAlloc_1749_, 1, v_val_1727_);
v___x_1737_ = v_reuseFailAlloc_1749_;
goto v_reusejp_1736_;
}
v_reusejp_1736_:
{
lean_object* v___x_1738_; lean_object* v___x_1740_; 
v___x_1738_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__48));
lean_inc(v_fst_1721_);
if (v_isShared_1725_ == 0)
{
lean_ctor_set(v___x_1724_, 1, v_fst_1721_);
lean_ctor_set(v___x_1724_, 0, v___x_1738_);
v___x_1740_ = v___x_1724_;
goto v_reusejp_1739_;
}
else
{
lean_object* v_reuseFailAlloc_1748_; 
v_reuseFailAlloc_1748_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1748_, 0, v___x_1738_);
lean_ctor_set(v_reuseFailAlloc_1748_, 1, v_fst_1721_);
v___x_1740_ = v_reuseFailAlloc_1748_;
goto v_reusejp_1739_;
}
v_reusejp_1739_:
{
lean_object* v___x_1741_; lean_object* v___x_1742_; lean_object* v___x_1743_; 
v___x_1741_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1741_, 0, v___x_1740_);
lean_ctor_set(v___x_1741_, 1, v___x_1726_);
v___x_1742_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1742_, 0, v___x_1737_);
lean_ctor_set(v___x_1742_, 1, v___x_1741_);
v___x_1743_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_1734_, v___x_1742_, v_snd_1730_);
lean_dec_ref_known(v___x_1742_, 2);
if (lean_obj_tag(v___x_1743_) == 0)
{
lean_dec(v_fst_1721_);
lean_dec(v___y_1365_);
return v___x_1743_;
}
else
{
lean_object* v_a_1744_; lean_object* v_fst_1745_; lean_object* v_snd_1746_; lean_object* v___x_1747_; 
v_a_1744_ = lean_ctor_get(v___x_1743_, 0);
lean_inc(v_a_1744_);
lean_dec_ref_known(v___x_1743_, 1);
v_fst_1745_ = lean_ctor_get(v_a_1744_, 0);
lean_inc(v_fst_1745_);
v_snd_1746_ = lean_ctor_get(v_a_1744_, 1);
lean_inc(v_snd_1746_);
lean_dec(v_a_1744_);
v___x_1747_ = l_List_appendTR___redArg(v___x_1726_, v_fst_1745_);
v___y_732_ = v___x_1726_;
v___y_733_ = v___y_1365_;
v___y_734_ = v_fst_1721_;
v_terms_735_ = v___x_1747_;
v___y_736_ = v_snd_1746_;
goto v___jp_731_;
}
}
}
}
}
else
{
lean_del_object(v___x_1724_);
lean_dec(v_fst_810_);
v___y_732_ = v___x_1726_;
v___y_733_ = v___y_1365_;
v___y_734_ = v_fst_1721_;
v_terms_735_ = v___x_1726_;
v___y_736_ = v_snd_1722_;
goto v___jp_731_;
}
}
}
}
}
else
{
lean_object* v___x_1753_; lean_object* v___x_1754_; 
lean_inc_ref(v_assumptions_911_);
lean_dec(v___y_1365_);
lean_del_object(v___x_808_);
lean_dec_ref(v_ctx_564_);
lean_dec(v_dxs_562_);
lean_dec(v_xs_561_);
v___x_1753_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__54));
v___x_1754_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_p_563_, v___x_1753_, v_snd_811_);
if (lean_obj_tag(v___x_1754_) == 0)
{
lean_object* v_a_1755_; lean_object* v___x_1757_; uint8_t v_isShared_1758_; uint8_t v_isSharedCheck_1762_; 
lean_dec_ref(v_assumptions_911_);
lean_del_object(v___x_813_);
lean_dec(v_fst_810_);
lean_del_object(v___x_794_);
lean_dec(v_fst_791_);
lean_dec_ref(v_op_560_);
v_a_1755_ = lean_ctor_get(v___x_1754_, 0);
v_isSharedCheck_1762_ = !lean_is_exclusive(v___x_1754_);
if (v_isSharedCheck_1762_ == 0)
{
v___x_1757_ = v___x_1754_;
v_isShared_1758_ = v_isSharedCheck_1762_;
goto v_resetjp_1756_;
}
else
{
lean_inc(v_a_1755_);
lean_dec(v___x_1754_);
v___x_1757_ = lean_box(0);
v_isShared_1758_ = v_isSharedCheck_1762_;
goto v_resetjp_1756_;
}
v_resetjp_1756_:
{
lean_object* v___x_1760_; 
if (v_isShared_1758_ == 0)
{
v___x_1760_ = v___x_1757_;
goto v_reusejp_1759_;
}
else
{
lean_object* v_reuseFailAlloc_1761_; 
v_reuseFailAlloc_1761_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1761_, 0, v_a_1755_);
v___x_1760_ = v_reuseFailAlloc_1761_;
goto v_reusejp_1759_;
}
v_reusejp_1759_:
{
return v___x_1760_;
}
}
}
else
{
lean_object* v_a_1763_; lean_object* v_fst_1764_; lean_object* v_snd_1765_; lean_object* v___x_1766_; lean_object* v___x_1767_; 
v_a_1763_ = lean_ctor_get(v___x_1754_, 0);
lean_inc(v_a_1763_);
lean_dec_ref_known(v___x_1754_, 1);
v_fst_1764_ = lean_ctor_get(v_a_1763_, 0);
lean_inc(v_fst_1764_);
v_snd_1765_ = lean_ctor_get(v_a_1763_, 1);
lean_inc(v_snd_1765_);
lean_dec(v_a_1763_);
v___x_1766_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__55));
lean_inc(v_kernel_701_);
v___x_1767_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_kernel_701_, v___x_1766_, v_snd_1765_);
if (lean_obj_tag(v___x_1767_) == 0)
{
lean_object* v_a_1768_; lean_object* v___x_1770_; uint8_t v_isShared_1771_; uint8_t v_isSharedCheck_1775_; 
lean_dec(v_fst_1764_);
lean_dec_ref(v_assumptions_911_);
lean_del_object(v___x_813_);
lean_dec(v_fst_810_);
lean_del_object(v___x_794_);
lean_dec(v_fst_791_);
lean_dec_ref(v_op_560_);
v_a_1768_ = lean_ctor_get(v___x_1767_, 0);
v_isSharedCheck_1775_ = !lean_is_exclusive(v___x_1767_);
if (v_isSharedCheck_1775_ == 0)
{
v___x_1770_ = v___x_1767_;
v_isShared_1771_ = v_isSharedCheck_1775_;
goto v_resetjp_1769_;
}
else
{
lean_inc(v_a_1768_);
lean_dec(v___x_1767_);
v___x_1770_ = lean_box(0);
v_isShared_1771_ = v_isSharedCheck_1775_;
goto v_resetjp_1769_;
}
v_resetjp_1769_:
{
lean_object* v___x_1773_; 
if (v_isShared_1771_ == 0)
{
v___x_1773_ = v___x_1770_;
goto v_reusejp_1772_;
}
else
{
lean_object* v_reuseFailAlloc_1774_; 
v_reuseFailAlloc_1774_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1774_, 0, v_a_1768_);
v___x_1773_ = v_reuseFailAlloc_1774_;
goto v_reusejp_1772_;
}
v_reusejp_1772_:
{
return v___x_1773_;
}
}
}
else
{
lean_object* v_a_1776_; lean_object* v_fst_1777_; lean_object* v_snd_1778_; lean_object* v_activationAlignment_1779_; lean_object* v___x_1780_; uint8_t v___x_1781_; 
v_a_1776_ = lean_ctor_get(v___x_1767_, 0);
lean_inc(v_a_1776_);
lean_dec_ref_known(v___x_1767_, 1);
v_fst_1777_ = lean_ctor_get(v_a_1776_, 0);
lean_inc(v_fst_1777_);
v_snd_1778_ = lean_ctor_get(v_a_1776_, 1);
lean_inc(v_snd_1778_);
lean_dec(v_a_1776_);
v_activationAlignment_1779_ = lean_ctor_get(v_assumptions_911_, 3);
v___x_1780_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__56));
v___x_1781_ = lean_string_dec_eq(v_activationAlignment_1779_, v___x_1780_);
if (v___x_1781_ == 0)
{
lean_object* v___x_1782_; 
v___x_1782_ = lean_unsigned_to_nat(1u);
v___y_1259_ = v_snd_1778_;
v___y_1260_ = v_fst_1777_;
v___y_1261_ = v_fst_1764_;
v___y_1262_ = v___x_1782_;
goto v___jp_1258_;
}
else
{
v___y_1259_ = v_snd_1778_;
v___y_1260_ = v_fst_1777_;
v___y_1261_ = v_fst_1764_;
v___y_1262_ = v___x_730_;
goto v___jp_1258_;
}
}
}
}
}
else
{
lean_object* v___x_1783_; lean_object* v___x_1784_; 
lean_inc(v_over_695_);
lean_dec(v___y_1365_);
lean_del_object(v___x_813_);
lean_del_object(v___x_808_);
lean_del_object(v___x_794_);
lean_dec(v_p_563_);
lean_dec_ref(v_op_560_);
v___x_1783_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__57));
v___x_1784_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_over_695_, v___x_1783_, v_snd_811_);
if (lean_obj_tag(v___x_1784_) == 0)
{
lean_object* v_a_1785_; lean_object* v___x_1787_; uint8_t v_isShared_1788_; uint8_t v_isSharedCheck_1792_; 
lean_dec(v_fst_810_);
lean_dec(v_fst_791_);
lean_dec_ref(v_ctx_564_);
lean_dec(v_dxs_562_);
lean_dec(v_xs_561_);
v_a_1785_ = lean_ctor_get(v___x_1784_, 0);
v_isSharedCheck_1792_ = !lean_is_exclusive(v___x_1784_);
if (v_isSharedCheck_1792_ == 0)
{
v___x_1787_ = v___x_1784_;
v_isShared_1788_ = v_isSharedCheck_1792_;
goto v_resetjp_1786_;
}
else
{
lean_inc(v_a_1785_);
lean_dec(v___x_1784_);
v___x_1787_ = lean_box(0);
v_isShared_1788_ = v_isSharedCheck_1792_;
goto v_resetjp_1786_;
}
v_resetjp_1786_:
{
lean_object* v___x_1790_; 
if (v_isShared_1788_ == 0)
{
v___x_1790_ = v___x_1787_;
goto v_reusejp_1789_;
}
else
{
lean_object* v_reuseFailAlloc_1791_; 
v_reuseFailAlloc_1791_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1791_, 0, v_a_1785_);
v___x_1790_ = v_reuseFailAlloc_1791_;
goto v_reusejp_1789_;
}
v_reusejp_1789_:
{
return v___x_1790_;
}
}
}
else
{
lean_object* v_a_1793_; lean_object* v_fst_1794_; lean_object* v_snd_1795_; lean_object* v_activationAlignment_1796_; lean_object* v___x_1797_; 
v_a_1793_ = lean_ctor_get(v___x_1784_, 0);
lean_inc(v_a_1793_);
lean_dec_ref_known(v___x_1784_, 1);
v_fst_1794_ = lean_ctor_get(v_a_1793_, 0);
lean_inc(v_fst_1794_);
v_snd_1795_ = lean_ctor_get(v_a_1793_, 1);
lean_inc(v_snd_1795_);
lean_dec(v_a_1793_);
v_activationAlignment_1796_ = lean_ctor_get(v_assumptions_911_, 3);
lean_inc_ref(v_activationAlignment_1796_);
v___x_1797_ = lp_TensorEngine_TensorEngine_Rules_alignedGain(v_fst_1794_, v_activationAlignment_1796_, v_snd_1795_);
if (lean_obj_tag(v___x_1797_) == 0)
{
lean_object* v_a_1798_; lean_object* v___x_1800_; uint8_t v_isShared_1801_; uint8_t v_isSharedCheck_1805_; 
lean_dec(v_fst_810_);
lean_dec(v_fst_791_);
lean_dec_ref(v_ctx_564_);
lean_dec(v_dxs_562_);
lean_dec(v_xs_561_);
v_a_1798_ = lean_ctor_get(v___x_1797_, 0);
v_isSharedCheck_1805_ = !lean_is_exclusive(v___x_1797_);
if (v_isSharedCheck_1805_ == 0)
{
v___x_1800_ = v___x_1797_;
v_isShared_1801_ = v_isSharedCheck_1805_;
goto v_resetjp_1799_;
}
else
{
lean_inc(v_a_1798_);
lean_dec(v___x_1797_);
v___x_1800_ = lean_box(0);
v_isShared_1801_ = v_isSharedCheck_1805_;
goto v_resetjp_1799_;
}
v_resetjp_1799_:
{
lean_object* v___x_1803_; 
if (v_isShared_1801_ == 0)
{
v___x_1803_ = v___x_1800_;
goto v_reusejp_1802_;
}
else
{
lean_object* v_reuseFailAlloc_1804_; 
v_reuseFailAlloc_1804_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1804_, 0, v_a_1798_);
v___x_1803_ = v_reuseFailAlloc_1804_;
goto v_reusejp_1802_;
}
v_reusejp_1802_:
{
return v___x_1803_;
}
}
}
else
{
lean_object* v_a_1806_; lean_object* v_fst_1807_; lean_object* v_snd_1808_; lean_object* v___x_1809_; 
v_a_1806_ = lean_ctor_get(v___x_1797_, 0);
lean_inc(v_a_1806_);
lean_dec_ref_known(v___x_1797_, 1);
v_fst_1807_ = lean_ctor_get(v_a_1806_, 0);
lean_inc(v_fst_1807_);
v_snd_1808_ = lean_ctor_get(v_a_1806_, 1);
lean_inc(v_snd_1808_);
lean_dec(v_a_1806_);
v___x_1809_ = lp_TensorEngine_TensorEngine_Rules_ctxFactor(v_ctx_564_, v_snd_1808_);
if (lean_obj_tag(v___x_1809_) == 0)
{
lean_object* v_a_1810_; lean_object* v___x_1812_; uint8_t v_isShared_1813_; uint8_t v_isSharedCheck_1817_; 
lean_dec(v_fst_1807_);
lean_dec(v_fst_810_);
lean_dec(v_fst_791_);
lean_dec(v_dxs_562_);
lean_dec(v_xs_561_);
v_a_1810_ = lean_ctor_get(v___x_1809_, 0);
v_isSharedCheck_1817_ = !lean_is_exclusive(v___x_1809_);
if (v_isSharedCheck_1817_ == 0)
{
v___x_1812_ = v___x_1809_;
v_isShared_1813_ = v_isSharedCheck_1817_;
goto v_resetjp_1811_;
}
else
{
lean_inc(v_a_1810_);
lean_dec(v___x_1809_);
v___x_1812_ = lean_box(0);
v_isShared_1813_ = v_isSharedCheck_1817_;
goto v_resetjp_1811_;
}
v_resetjp_1811_:
{
lean_object* v___x_1815_; 
if (v_isShared_1813_ == 0)
{
v___x_1815_ = v___x_1812_;
goto v_reusejp_1814_;
}
else
{
lean_object* v_reuseFailAlloc_1816_; 
v_reuseFailAlloc_1816_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1816_, 0, v_a_1810_);
v___x_1815_ = v_reuseFailAlloc_1816_;
goto v_reusejp_1814_;
}
v_reusejp_1814_:
{
return v___x_1815_;
}
}
}
else
{
lean_object* v_a_1818_; lean_object* v_fst_1819_; lean_object* v_snd_1820_; lean_object* v___x_1821_; lean_object* v___x_1822_; lean_object* v___x_1823_; 
v_a_1818_ = lean_ctor_get(v___x_1809_, 0);
lean_inc(v_a_1818_);
lean_dec_ref_known(v___x_1809_, 1);
v_fst_1819_ = lean_ctor_get(v_a_1818_, 0);
lean_inc(v_fst_1819_);
v_snd_1820_ = lean_ctor_get(v_a_1818_, 1);
lean_inc(v_snd_1820_);
lean_dec(v_a_1818_);
v___x_1821_ = lean_unsigned_to_nat(1u);
v___x_1822_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__20));
v___x_1823_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_561_, v___x_1821_, v___x_1822_, v_snd_1820_);
lean_dec(v_xs_561_);
if (lean_obj_tag(v___x_1823_) == 0)
{
lean_object* v_a_1824_; lean_object* v___x_1826_; uint8_t v_isShared_1827_; uint8_t v_isSharedCheck_1831_; 
lean_dec(v_fst_1819_);
lean_dec(v_fst_1807_);
lean_dec(v_fst_810_);
lean_dec(v_fst_791_);
lean_dec(v_dxs_562_);
v_a_1824_ = lean_ctor_get(v___x_1823_, 0);
v_isSharedCheck_1831_ = !lean_is_exclusive(v___x_1823_);
if (v_isSharedCheck_1831_ == 0)
{
v___x_1826_ = v___x_1823_;
v_isShared_1827_ = v_isSharedCheck_1831_;
goto v_resetjp_1825_;
}
else
{
lean_inc(v_a_1824_);
lean_dec(v___x_1823_);
v___x_1826_ = lean_box(0);
v_isShared_1827_ = v_isSharedCheck_1831_;
goto v_resetjp_1825_;
}
v_resetjp_1825_:
{
lean_object* v___x_1829_; 
if (v_isShared_1827_ == 0)
{
v___x_1829_ = v___x_1826_;
goto v_reusejp_1828_;
}
else
{
lean_object* v_reuseFailAlloc_1830_; 
v_reuseFailAlloc_1830_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1830_, 0, v_a_1824_);
v___x_1829_ = v_reuseFailAlloc_1830_;
goto v_reusejp_1828_;
}
v_reusejp_1828_:
{
return v___x_1829_;
}
}
}
else
{
lean_object* v_a_1832_; lean_object* v_fst_1833_; lean_object* v_snd_1834_; lean_object* v___x_1835_; lean_object* v___x_1836_; 
v_a_1832_ = lean_ctor_get(v___x_1823_, 0);
lean_inc(v_a_1832_);
lean_dec_ref_known(v___x_1823_, 1);
v_fst_1833_ = lean_ctor_get(v_a_1832_, 0);
lean_inc(v_fst_1833_);
v_snd_1834_ = lean_ctor_get(v_a_1832_, 1);
lean_inc(v_snd_1834_);
lean_dec(v_a_1832_);
v___x_1835_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__49));
v___x_1836_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_dxs_562_, v___x_1821_, v___x_1835_, v_snd_1834_);
lean_dec(v_dxs_562_);
if (lean_obj_tag(v___x_1836_) == 0)
{
lean_object* v_a_1837_; lean_object* v___x_1839_; uint8_t v_isShared_1840_; uint8_t v_isSharedCheck_1844_; 
lean_dec(v_fst_1833_);
lean_dec(v_fst_1819_);
lean_dec(v_fst_1807_);
lean_dec(v_fst_810_);
lean_dec(v_fst_791_);
v_a_1837_ = lean_ctor_get(v___x_1836_, 0);
v_isSharedCheck_1844_ = !lean_is_exclusive(v___x_1836_);
if (v_isSharedCheck_1844_ == 0)
{
v___x_1839_ = v___x_1836_;
v_isShared_1840_ = v_isSharedCheck_1844_;
goto v_resetjp_1838_;
}
else
{
lean_inc(v_a_1837_);
lean_dec(v___x_1836_);
v___x_1839_ = lean_box(0);
v_isShared_1840_ = v_isSharedCheck_1844_;
goto v_resetjp_1838_;
}
v_resetjp_1838_:
{
lean_object* v___x_1842_; 
if (v_isShared_1840_ == 0)
{
v___x_1842_ = v___x_1839_;
goto v_reusejp_1841_;
}
else
{
lean_object* v_reuseFailAlloc_1843_; 
v_reuseFailAlloc_1843_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1843_, 0, v_a_1837_);
v___x_1842_ = v_reuseFailAlloc_1843_;
goto v_reusejp_1841_;
}
v_reusejp_1841_:
{
return v___x_1842_;
}
}
}
else
{
lean_object* v_a_1845_; lean_object* v_fst_1846_; lean_object* v_snd_1847_; lean_object* v___x_1848_; lean_object* v___x_1849_; lean_object* v___x_1850_; lean_object* v___x_1851_; 
v_a_1845_ = lean_ctor_get(v___x_1836_, 0);
lean_inc(v_a_1845_);
lean_dec_ref_known(v___x_1836_, 1);
v_fst_1846_ = lean_ctor_get(v_a_1845_, 0);
lean_inc(v_fst_1846_);
v_snd_1847_ = lean_ctor_get(v_a_1845_, 1);
lean_inc(v_snd_1847_);
lean_dec(v_a_1845_);
v___x_1848_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_fst_1807_, v_fst_1819_);
v___x_1849_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1849_, 0, v_fst_791_);
v___x_1850_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1850_, 0, v_fst_1833_);
v___x_1851_ = lp_TensorEngine_TensorEngine_Rules_productDelta(v___x_1849_, v_fst_810_, v___x_1850_, v_fst_1846_, v___x_1848_, v_snd_1847_);
return v___x_1851_;
}
}
}
}
}
}
}
else
{
lean_object* v___x_1852_; lean_object* v___x_1853_; 
lean_inc_ref(v_assumptions_911_);
lean_dec(v___y_1365_);
lean_del_object(v___x_813_);
lean_del_object(v___x_808_);
lean_del_object(v___x_794_);
lean_dec_ref(v_ctx_564_);
v___x_1852_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__58));
lean_inc(v_depth_699_);
v___x_1853_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_depth_699_, v___x_1852_, v_snd_811_);
if (lean_obj_tag(v___x_1853_) == 0)
{
lean_object* v_a_1854_; lean_object* v___x_1856_; uint8_t v_isShared_1857_; uint8_t v_isSharedCheck_1861_; 
lean_dec_ref(v_assumptions_911_);
lean_dec(v_fst_810_);
lean_dec(v_fst_791_);
lean_dec(v_p_563_);
lean_dec(v_dxs_562_);
lean_dec(v_xs_561_);
lean_dec_ref(v_op_560_);
v_a_1854_ = lean_ctor_get(v___x_1853_, 0);
v_isSharedCheck_1861_ = !lean_is_exclusive(v___x_1853_);
if (v_isSharedCheck_1861_ == 0)
{
v___x_1856_ = v___x_1853_;
v_isShared_1857_ = v_isSharedCheck_1861_;
goto v_resetjp_1855_;
}
else
{
lean_inc(v_a_1854_);
lean_dec(v___x_1853_);
v___x_1856_ = lean_box(0);
v_isShared_1857_ = v_isSharedCheck_1861_;
goto v_resetjp_1855_;
}
v_resetjp_1855_:
{
lean_object* v___x_1859_; 
if (v_isShared_1857_ == 0)
{
v___x_1859_ = v___x_1856_;
goto v_reusejp_1858_;
}
else
{
lean_object* v_reuseFailAlloc_1860_; 
v_reuseFailAlloc_1860_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1860_, 0, v_a_1854_);
v___x_1859_ = v_reuseFailAlloc_1860_;
goto v_reusejp_1858_;
}
v_reusejp_1858_:
{
return v___x_1859_;
}
}
}
else
{
lean_object* v_a_1862_; lean_object* v_fst_1863_; lean_object* v_snd_1864_; lean_object* v___x_1866_; uint8_t v_isShared_1867_; uint8_t v_isSharedCheck_1905_; 
v_a_1862_ = lean_ctor_get(v___x_1853_, 0);
lean_inc(v_a_1862_);
lean_dec_ref_known(v___x_1853_, 1);
v_fst_1863_ = lean_ctor_get(v_a_1862_, 0);
v_snd_1864_ = lean_ctor_get(v_a_1862_, 1);
v_isSharedCheck_1905_ = !lean_is_exclusive(v_a_1862_);
if (v_isSharedCheck_1905_ == 0)
{
v___x_1866_ = v_a_1862_;
v_isShared_1867_ = v_isSharedCheck_1905_;
goto v_resetjp_1865_;
}
else
{
lean_inc(v_snd_1864_);
lean_inc(v_fst_1863_);
lean_dec(v_a_1862_);
v___x_1866_ = lean_box(0);
v_isShared_1867_ = v_isSharedCheck_1905_;
goto v_resetjp_1865_;
}
v_resetjp_1865_:
{
lean_object* v___x_1868_; lean_object* v___x_1869_; lean_object* v___x_1871_; 
v___x_1868_ = lp_TensorEngine_TensorEngine_Rules_Claims_DEPTHMIX__UNIFORM__WEIGHTS;
v___x_1869_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__59));
lean_inc(v_fst_1863_);
if (v_isShared_1867_ == 0)
{
lean_ctor_set(v___x_1866_, 1, v_fst_1863_);
lean_ctor_set(v___x_1866_, 0, v___x_1869_);
v___x_1871_ = v___x_1866_;
goto v_reusejp_1870_;
}
else
{
lean_object* v_reuseFailAlloc_1904_; 
v_reuseFailAlloc_1904_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1904_, 0, v___x_1869_);
lean_ctor_set(v_reuseFailAlloc_1904_, 1, v_fst_1863_);
v___x_1871_ = v_reuseFailAlloc_1904_;
goto v_reusejp_1870_;
}
v_reusejp_1870_:
{
lean_object* v___x_1872_; lean_object* v___x_1873_; lean_object* v___x_1874_; 
v___x_1872_ = lean_box(0);
v___x_1873_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1873_, 0, v___x_1871_);
lean_ctor_set(v___x_1873_, 1, v___x_1872_);
v___x_1874_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_1868_, v___x_1873_, v_snd_1864_);
if (lean_obj_tag(v___x_1874_) == 0)
{
lean_dec_ref_known(v___x_1873_, 2);
lean_dec(v_fst_1863_);
lean_dec_ref(v_assumptions_911_);
lean_dec(v_fst_810_);
lean_dec(v_fst_791_);
lean_dec(v_p_563_);
lean_dec(v_dxs_562_);
lean_dec(v_xs_561_);
lean_dec_ref(v_op_560_);
return v___x_1874_;
}
else
{
lean_object* v_a_1875_; lean_object* v_fst_1876_; lean_object* v_snd_1877_; lean_object* v___x_1878_; lean_object* v___x_1879_; 
v_a_1875_ = lean_ctor_get(v___x_1874_, 0);
lean_inc(v_a_1875_);
lean_dec_ref_known(v___x_1874_, 1);
v_fst_1876_ = lean_ctor_get(v_a_1875_, 0);
lean_inc(v_fst_1876_);
v_snd_1877_ = lean_ctor_get(v_a_1875_, 1);
lean_inc(v_snd_1877_);
lean_dec(v_a_1875_);
v___x_1878_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__5___redArg___closed__1));
v___x_1879_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_fst_1876_, v___x_730_, v___x_1878_, v_snd_1877_);
lean_dec(v_fst_1876_);
if (lean_obj_tag(v___x_1879_) == 0)
{
lean_object* v_a_1880_; lean_object* v___x_1882_; uint8_t v_isShared_1883_; uint8_t v_isSharedCheck_1887_; 
lean_dec_ref_known(v___x_1873_, 2);
lean_dec(v_fst_1863_);
lean_dec_ref(v_assumptions_911_);
lean_dec(v_fst_810_);
lean_dec(v_fst_791_);
lean_dec(v_p_563_);
lean_dec(v_dxs_562_);
lean_dec(v_xs_561_);
lean_dec_ref(v_op_560_);
v_a_1880_ = lean_ctor_get(v___x_1879_, 0);
v_isSharedCheck_1887_ = !lean_is_exclusive(v___x_1879_);
if (v_isSharedCheck_1887_ == 0)
{
v___x_1882_ = v___x_1879_;
v_isShared_1883_ = v_isSharedCheck_1887_;
goto v_resetjp_1881_;
}
else
{
lean_inc(v_a_1880_);
lean_dec(v___x_1879_);
v___x_1882_ = lean_box(0);
v_isShared_1883_ = v_isSharedCheck_1887_;
goto v_resetjp_1881_;
}
v_resetjp_1881_:
{
lean_object* v___x_1885_; 
if (v_isShared_1883_ == 0)
{
v___x_1885_ = v___x_1882_;
goto v_reusejp_1884_;
}
else
{
lean_object* v_reuseFailAlloc_1886_; 
v_reuseFailAlloc_1886_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1886_, 0, v_a_1880_);
v___x_1885_ = v_reuseFailAlloc_1886_;
goto v_reusejp_1884_;
}
v_reusejp_1884_:
{
return v___x_1885_;
}
}
}
else
{
lean_object* v_a_1888_; lean_object* v_fst_1889_; lean_object* v_snd_1890_; lean_object* v___x_1891_; lean_object* v___x_1892_; 
v_a_1888_ = lean_ctor_get(v___x_1879_, 0);
lean_inc(v_a_1888_);
lean_dec_ref_known(v___x_1879_, 1);
v_fst_1889_ = lean_ctor_get(v_a_1888_, 0);
lean_inc(v_fst_1889_);
v_snd_1890_ = lean_ctor_get(v_a_1888_, 1);
lean_inc(v_snd_1890_);
lean_dec(v_a_1888_);
v___x_1891_ = lean_unsigned_to_nat(1u);
v___x_1892_ = l_List_get_x3fInternal___redArg(v_dxs_562_, v___x_1891_);
if (lean_obj_tag(v___x_1892_) == 0)
{
lean_object* v___x_1893_; 
lean_dec(v_fst_1889_);
v___x_1893_ = lean_box(0);
v___y_1345_ = v___x_1873_;
v___y_1346_ = v_fst_1863_;
v___y_1347_ = v_snd_1890_;
v___y_1348_ = v___x_1893_;
goto v___jp_1344_;
}
else
{
lean_object* v_val_1894_; 
v_val_1894_ = lean_ctor_get(v___x_1892_, 0);
lean_inc(v_val_1894_);
lean_dec_ref_known(v___x_1892_, 1);
if (lean_obj_tag(v_val_1894_) == 0)
{
lean_dec(v_fst_1889_);
v___y_1345_ = v___x_1873_;
v___y_1346_ = v_fst_1863_;
v___y_1347_ = v_snd_1890_;
v___y_1348_ = v_val_1894_;
goto v___jp_1344_;
}
else
{
lean_object* v_val_1895_; lean_object* v___x_1897_; uint8_t v_isShared_1898_; uint8_t v_isSharedCheck_1903_; 
v_val_1895_ = lean_ctor_get(v_val_1894_, 0);
v_isSharedCheck_1903_ = !lean_is_exclusive(v_val_1894_);
if (v_isSharedCheck_1903_ == 0)
{
v___x_1897_ = v_val_1894_;
v_isShared_1898_ = v_isSharedCheck_1903_;
goto v_resetjp_1896_;
}
else
{
lean_inc(v_val_1895_);
lean_dec(v_val_1894_);
v___x_1897_ = lean_box(0);
v_isShared_1898_ = v_isSharedCheck_1903_;
goto v_resetjp_1896_;
}
v_resetjp_1896_:
{
lean_object* v___x_1899_; lean_object* v___x_1901_; 
v___x_1899_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_val_1895_, v_fst_1889_);
if (v_isShared_1898_ == 0)
{
lean_ctor_set(v___x_1897_, 0, v___x_1899_);
v___x_1901_ = v___x_1897_;
goto v_reusejp_1900_;
}
else
{
lean_object* v_reuseFailAlloc_1902_; 
v_reuseFailAlloc_1902_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1902_, 0, v___x_1899_);
v___x_1901_ = v_reuseFailAlloc_1902_;
goto v_reusejp_1900_;
}
v_reusejp_1900_:
{
v___y_1345_ = v___x_1873_;
v___y_1346_ = v_fst_1863_;
v___y_1347_ = v_snd_1890_;
v___y_1348_ = v___x_1901_;
goto v___jp_1344_;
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
lean_object* v___x_1906_; lean_object* v___x_1907_; 
lean_inc_ref(v_channel_912_);
lean_inc_ref(v_assumptions_911_);
lean_dec(v___y_1365_);
lean_del_object(v___x_813_);
lean_del_object(v___x_808_);
lean_del_object(v___x_794_);
lean_dec(v_fst_791_);
lean_dec_ref(v_ctx_564_);
lean_dec(v_p_563_);
lean_dec(v_xs_561_);
v___x_1906_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__58));
lean_inc(v_depth_699_);
v___x_1907_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_depth_699_, v___x_1906_, v_snd_811_);
if (lean_obj_tag(v___x_1907_) == 0)
{
lean_object* v_a_1908_; lean_object* v___x_1910_; uint8_t v_isShared_1911_; uint8_t v_isSharedCheck_1915_; 
lean_dec_ref(v_channel_912_);
lean_dec_ref(v_assumptions_911_);
lean_dec(v_fst_810_);
lean_dec(v_dxs_562_);
lean_dec_ref(v_op_560_);
v_a_1908_ = lean_ctor_get(v___x_1907_, 0);
v_isSharedCheck_1915_ = !lean_is_exclusive(v___x_1907_);
if (v_isSharedCheck_1915_ == 0)
{
v___x_1910_ = v___x_1907_;
v_isShared_1911_ = v_isSharedCheck_1915_;
goto v_resetjp_1909_;
}
else
{
lean_inc(v_a_1908_);
lean_dec(v___x_1907_);
v___x_1910_ = lean_box(0);
v_isShared_1911_ = v_isSharedCheck_1915_;
goto v_resetjp_1909_;
}
v_resetjp_1909_:
{
lean_object* v___x_1913_; 
if (v_isShared_1911_ == 0)
{
v___x_1913_ = v___x_1910_;
goto v_reusejp_1912_;
}
else
{
lean_object* v_reuseFailAlloc_1914_; 
v_reuseFailAlloc_1914_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1914_, 0, v_a_1908_);
v___x_1913_ = v_reuseFailAlloc_1914_;
goto v_reusejp_1912_;
}
v_reusejp_1912_:
{
return v___x_1913_;
}
}
}
else
{
lean_object* v_a_1916_; lean_object* v_fst_1917_; lean_object* v_snd_1918_; lean_object* v___x_1920_; uint8_t v_isShared_1921_; uint8_t v_isSharedCheck_1989_; 
v_a_1916_ = lean_ctor_get(v___x_1907_, 0);
lean_inc(v_a_1916_);
lean_dec_ref_known(v___x_1907_, 1);
v_fst_1917_ = lean_ctor_get(v_a_1916_, 0);
v_snd_1918_ = lean_ctor_get(v_a_1916_, 1);
v_isSharedCheck_1989_ = !lean_is_exclusive(v_a_1916_);
if (v_isSharedCheck_1989_ == 0)
{
v___x_1920_ = v_a_1916_;
v_isShared_1921_ = v_isSharedCheck_1989_;
goto v_resetjp_1919_;
}
else
{
lean_inc(v_snd_1918_);
lean_inc(v_fst_1917_);
lean_dec(v_a_1916_);
v___x_1920_ = lean_box(0);
v_isShared_1921_ = v_isSharedCheck_1989_;
goto v_resetjp_1919_;
}
v_resetjp_1919_:
{
lean_object* v___x_1922_; lean_object* v___x_1923_; lean_object* v___x_1925_; 
v___x_1922_ = lp_TensorEngine_TensorEngine_Rules_Claims_DEPTHMIX__UNIFORM__WEIGHTS;
v___x_1923_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__59));
lean_inc(v_fst_1917_);
if (v_isShared_1921_ == 0)
{
lean_ctor_set(v___x_1920_, 1, v_fst_1917_);
lean_ctor_set(v___x_1920_, 0, v___x_1923_);
v___x_1925_ = v___x_1920_;
goto v_reusejp_1924_;
}
else
{
lean_object* v_reuseFailAlloc_1988_; 
v_reuseFailAlloc_1988_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1988_, 0, v___x_1923_);
lean_ctor_set(v_reuseFailAlloc_1988_, 1, v_fst_1917_);
v___x_1925_ = v_reuseFailAlloc_1988_;
goto v_reusejp_1924_;
}
v_reusejp_1924_:
{
lean_object* v___x_1926_; lean_object* v___x_1927_; lean_object* v___x_1928_; 
v___x_1926_ = lean_box(0);
v___x_1927_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1927_, 0, v___x_1925_);
lean_ctor_set(v___x_1927_, 1, v___x_1926_);
v___x_1928_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_1922_, v___x_1927_, v_snd_1918_);
lean_dec_ref_known(v___x_1927_, 2);
if (lean_obj_tag(v___x_1928_) == 0)
{
lean_dec(v_fst_1917_);
lean_dec_ref(v_channel_912_);
lean_dec_ref(v_assumptions_911_);
lean_dec(v_fst_810_);
lean_dec(v_dxs_562_);
lean_dec_ref(v_op_560_);
return v___x_1928_;
}
else
{
lean_object* v_a_1929_; lean_object* v_fst_1930_; lean_object* v_snd_1931_; lean_object* v___x_1932_; lean_object* v___x_1933_; 
v_a_1929_ = lean_ctor_get(v___x_1928_, 0);
lean_inc(v_a_1929_);
lean_dec_ref_known(v___x_1928_, 1);
v_fst_1930_ = lean_ctor_get(v_a_1929_, 0);
lean_inc(v_fst_1930_);
v_snd_1931_ = lean_ctor_get(v_a_1929_, 1);
lean_inc(v_snd_1931_);
lean_dec(v_a_1929_);
v___x_1932_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__5___redArg___closed__1));
v___x_1933_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_fst_1930_, v___x_730_, v___x_1932_, v_snd_1931_);
lean_dec(v_fst_1930_);
if (lean_obj_tag(v___x_1933_) == 0)
{
lean_object* v_a_1934_; lean_object* v___x_1936_; uint8_t v_isShared_1937_; uint8_t v_isSharedCheck_1941_; 
lean_dec(v_fst_1917_);
lean_dec_ref(v_channel_912_);
lean_dec_ref(v_assumptions_911_);
lean_dec(v_fst_810_);
lean_dec(v_dxs_562_);
lean_dec_ref(v_op_560_);
v_a_1934_ = lean_ctor_get(v___x_1933_, 0);
v_isSharedCheck_1941_ = !lean_is_exclusive(v___x_1933_);
if (v_isSharedCheck_1941_ == 0)
{
v___x_1936_ = v___x_1933_;
v_isShared_1937_ = v_isSharedCheck_1941_;
goto v_resetjp_1935_;
}
else
{
lean_inc(v_a_1934_);
lean_dec(v___x_1933_);
v___x_1936_ = lean_box(0);
v_isShared_1937_ = v_isSharedCheck_1941_;
goto v_resetjp_1935_;
}
v_resetjp_1935_:
{
lean_object* v___x_1939_; 
if (v_isShared_1937_ == 0)
{
v___x_1939_ = v___x_1936_;
goto v_reusejp_1938_;
}
else
{
lean_object* v_reuseFailAlloc_1940_; 
v_reuseFailAlloc_1940_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1940_, 0, v_a_1934_);
v___x_1939_ = v_reuseFailAlloc_1940_;
goto v_reusejp_1938_;
}
v_reusejp_1938_:
{
return v___x_1939_;
}
}
}
else
{
lean_object* v_a_1942_; lean_object* v_fst_1943_; lean_object* v_snd_1944_; lean_object* v___x_1945_; lean_object* v___x_1946_; 
v_a_1942_ = lean_ctor_get(v___x_1933_, 0);
lean_inc(v_a_1942_);
lean_dec_ref_known(v___x_1933_, 1);
v_fst_1943_ = lean_ctor_get(v_a_1942_, 0);
lean_inc(v_fst_1943_);
v_snd_1944_ = lean_ctor_get(v_a_1942_, 1);
lean_inc(v_snd_1944_);
lean_dec(v_a_1942_);
v___x_1945_ = lp_TensorEngine_TensorEngine_Rules_opDepthCoherencePolicy(v_op_560_, v_assumptions_911_, v_channel_912_);
lean_dec_ref(v_channel_912_);
lean_dec_ref(v_assumptions_911_);
lean_dec_ref(v_op_560_);
v___x_1946_ = lp_TensorEngine_TensorEngine_Rules_sumGains(v_fst_1917_, v___x_1945_, v___x_1926_, v_snd_1944_);
if (lean_obj_tag(v___x_1946_) == 0)
{
lean_dec(v_fst_1943_);
lean_dec(v_fst_810_);
lean_dec(v_dxs_562_);
return v___x_1946_;
}
else
{
lean_object* v_a_1947_; lean_object* v_fst_1948_; lean_object* v_snd_1949_; lean_object* v___x_1951_; uint8_t v_isShared_1952_; uint8_t v_isSharedCheck_1987_; 
v_a_1947_ = lean_ctor_get(v___x_1946_, 0);
lean_inc(v_a_1947_);
lean_dec_ref_known(v___x_1946_, 1);
v_fst_1948_ = lean_ctor_get(v_a_1947_, 0);
v_snd_1949_ = lean_ctor_get(v_a_1947_, 1);
v_isSharedCheck_1987_ = !lean_is_exclusive(v_a_1947_);
if (v_isSharedCheck_1987_ == 0)
{
v___x_1951_ = v_a_1947_;
v_isShared_1952_ = v_isSharedCheck_1987_;
goto v_resetjp_1950_;
}
else
{
lean_inc(v_snd_1949_);
lean_inc(v_fst_1948_);
lean_dec(v_a_1947_);
v___x_1951_ = lean_box(0);
v_isShared_1952_ = v_isSharedCheck_1987_;
goto v_resetjp_1950_;
}
v_resetjp_1950_:
{
lean_object* v___x_1953_; lean_object* v___x_1954_; lean_object* v___x_1955_; 
v___x_1953_ = lean_unsigned_to_nat(1u);
v___x_1954_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__49));
v___x_1955_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_dxs_562_, v___x_1953_, v___x_1954_, v_snd_1949_);
lean_dec(v_dxs_562_);
if (lean_obj_tag(v___x_1955_) == 0)
{
lean_object* v_a_1956_; lean_object* v___x_1958_; uint8_t v_isShared_1959_; uint8_t v_isSharedCheck_1963_; 
lean_del_object(v___x_1951_);
lean_dec(v_fst_1948_);
lean_dec(v_fst_1943_);
lean_dec(v_fst_810_);
v_a_1956_ = lean_ctor_get(v___x_1955_, 0);
v_isSharedCheck_1963_ = !lean_is_exclusive(v___x_1955_);
if (v_isSharedCheck_1963_ == 0)
{
v___x_1958_ = v___x_1955_;
v_isShared_1959_ = v_isSharedCheck_1963_;
goto v_resetjp_1957_;
}
else
{
lean_inc(v_a_1956_);
lean_dec(v___x_1955_);
v___x_1958_ = lean_box(0);
v_isShared_1959_ = v_isSharedCheck_1963_;
goto v_resetjp_1957_;
}
v_resetjp_1957_:
{
lean_object* v___x_1961_; 
if (v_isShared_1959_ == 0)
{
v___x_1961_ = v___x_1958_;
goto v_reusejp_1960_;
}
else
{
lean_object* v_reuseFailAlloc_1962_; 
v_reuseFailAlloc_1962_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1962_, 0, v_a_1956_);
v___x_1961_ = v_reuseFailAlloc_1962_;
goto v_reusejp_1960_;
}
v_reusejp_1960_:
{
return v___x_1961_;
}
}
}
else
{
lean_object* v_a_1964_; lean_object* v___x_1966_; uint8_t v_isShared_1967_; uint8_t v_isSharedCheck_1986_; 
v_a_1964_ = lean_ctor_get(v___x_1955_, 0);
v_isSharedCheck_1986_ = !lean_is_exclusive(v___x_1955_);
if (v_isSharedCheck_1986_ == 0)
{
v___x_1966_ = v___x_1955_;
v_isShared_1967_ = v_isSharedCheck_1986_;
goto v_resetjp_1965_;
}
else
{
lean_inc(v_a_1964_);
lean_dec(v___x_1955_);
v___x_1966_ = lean_box(0);
v_isShared_1967_ = v_isSharedCheck_1986_;
goto v_resetjp_1965_;
}
v_resetjp_1965_:
{
lean_object* v_fst_1968_; lean_object* v_snd_1969_; lean_object* v___x_1971_; uint8_t v_isShared_1972_; uint8_t v_isSharedCheck_1985_; 
v_fst_1968_ = lean_ctor_get(v_a_1964_, 0);
v_snd_1969_ = lean_ctor_get(v_a_1964_, 1);
v_isSharedCheck_1985_ = !lean_is_exclusive(v_a_1964_);
if (v_isSharedCheck_1985_ == 0)
{
v___x_1971_ = v_a_1964_;
v_isShared_1972_ = v_isSharedCheck_1985_;
goto v_resetjp_1970_;
}
else
{
lean_inc(v_snd_1969_);
lean_inc(v_fst_1968_);
lean_dec(v_a_1964_);
v___x_1971_ = lean_box(0);
v_isShared_1972_ = v_isSharedCheck_1985_;
goto v_resetjp_1970_;
}
v_resetjp_1970_:
{
lean_object* v___x_1974_; 
if (v_isShared_1952_ == 0)
{
lean_ctor_set_tag(v___x_1951_, 1);
lean_ctor_set(v___x_1951_, 1, v___x_1926_);
lean_ctor_set(v___x_1951_, 0, v_fst_810_);
v___x_1974_ = v___x_1951_;
goto v_reusejp_1973_;
}
else
{
lean_object* v_reuseFailAlloc_1984_; 
v_reuseFailAlloc_1984_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1984_, 0, v_fst_810_);
lean_ctor_set(v_reuseFailAlloc_1984_, 1, v___x_1926_);
v___x_1974_ = v_reuseFailAlloc_1984_;
goto v_reusejp_1973_;
}
v_reusejp_1973_:
{
lean_object* v___x_1975_; lean_object* v___x_1976_; lean_object* v___x_1977_; lean_object* v___x_1979_; 
v___x_1975_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_delta_spec__6(v_fst_1943_, v_fst_1968_, v_fst_1948_, v___x_1926_);
v___x_1976_ = l_List_appendTR___redArg(v___x_1974_, v___x_1975_);
v___x_1977_ = lp_TensorEngine_TensorEngine_Rules_keep(v___x_1976_);
if (v_isShared_1972_ == 0)
{
lean_ctor_set(v___x_1971_, 0, v___x_1977_);
v___x_1979_ = v___x_1971_;
goto v_reusejp_1978_;
}
else
{
lean_object* v_reuseFailAlloc_1983_; 
v_reuseFailAlloc_1983_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1983_, 0, v___x_1977_);
lean_ctor_set(v_reuseFailAlloc_1983_, 1, v_snd_1969_);
v___x_1979_ = v_reuseFailAlloc_1983_;
goto v_reusejp_1978_;
}
v_reusejp_1978_:
{
lean_object* v___x_1981_; 
if (v_isShared_1967_ == 0)
{
lean_ctor_set(v___x_1966_, 0, v___x_1979_);
v___x_1981_ = v___x_1966_;
goto v_reusejp_1980_;
}
else
{
lean_object* v_reuseFailAlloc_1982_; 
v_reuseFailAlloc_1982_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1982_, 0, v___x_1979_);
v___x_1981_ = v_reuseFailAlloc_1982_;
goto v_reusejp_1980_;
}
v_reusejp_1980_:
{
return v___x_1981_;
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
lean_object* v___x_1990_; lean_object* v___x_1991_; lean_object* v___x_1992_; 
lean_inc_ref(v_assumptions_911_);
lean_inc(v_block_700_);
lean_del_object(v___x_813_);
lean_del_object(v___x_808_);
lean_del_object(v___x_794_);
lean_dec_ref(v_ctx_564_);
lean_dec(v_p_563_);
lean_dec(v_xs_561_);
lean_dec_ref(v_op_560_);
v___x_1990_ = lean_unsigned_to_nat(1u);
v___x_1991_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__49));
v___x_1992_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_dxs_562_, v___x_1990_, v___x_1991_, v_snd_811_);
lean_dec(v_dxs_562_);
if (lean_obj_tag(v___x_1992_) == 0)
{
lean_object* v_a_1993_; lean_object* v___x_1995_; uint8_t v_isShared_1996_; uint8_t v_isSharedCheck_2000_; 
lean_dec(v___y_1365_);
lean_dec_ref(v_assumptions_911_);
lean_dec(v_fst_810_);
lean_dec(v_fst_791_);
lean_dec(v_block_700_);
v_a_1993_ = lean_ctor_get(v___x_1992_, 0);
v_isSharedCheck_2000_ = !lean_is_exclusive(v___x_1992_);
if (v_isSharedCheck_2000_ == 0)
{
v___x_1995_ = v___x_1992_;
v_isShared_1996_ = v_isSharedCheck_2000_;
goto v_resetjp_1994_;
}
else
{
lean_inc(v_a_1993_);
lean_dec(v___x_1992_);
v___x_1995_ = lean_box(0);
v_isShared_1996_ = v_isSharedCheck_2000_;
goto v_resetjp_1994_;
}
v_resetjp_1994_:
{
lean_object* v___x_1998_; 
if (v_isShared_1996_ == 0)
{
v___x_1998_ = v___x_1995_;
goto v_reusejp_1997_;
}
else
{
lean_object* v_reuseFailAlloc_1999_; 
v_reuseFailAlloc_1999_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1999_, 0, v_a_1993_);
v___x_1998_ = v_reuseFailAlloc_1999_;
goto v_reusejp_1997_;
}
v_reusejp_1997_:
{
return v___x_1998_;
}
}
}
else
{
lean_object* v_a_2001_; lean_object* v_fst_2002_; lean_object* v_snd_2003_; lean_object* v___x_2005_; uint8_t v_isShared_2006_; uint8_t v_isSharedCheck_2069_; 
v_a_2001_ = lean_ctor_get(v___x_1992_, 0);
lean_inc(v_a_2001_);
lean_dec_ref_known(v___x_1992_, 1);
v_fst_2002_ = lean_ctor_get(v_a_2001_, 0);
v_snd_2003_ = lean_ctor_get(v_a_2001_, 1);
v_isSharedCheck_2069_ = !lean_is_exclusive(v_a_2001_);
if (v_isSharedCheck_2069_ == 0)
{
v___x_2005_ = v_a_2001_;
v_isShared_2006_ = v_isSharedCheck_2069_;
goto v_resetjp_2004_;
}
else
{
lean_inc(v_snd_2003_);
lean_inc(v_fst_2002_);
lean_dec(v_a_2001_);
v___x_2005_ = lean_box(0);
v_isShared_2006_ = v_isSharedCheck_2069_;
goto v_resetjp_2004_;
}
v_resetjp_2004_:
{
lean_object* v___x_2007_; lean_object* v___x_2009_; 
v___x_2007_ = lean_box(0);
if (v_isShared_2006_ == 0)
{
lean_ctor_set_tag(v___x_2005_, 1);
lean_ctor_set(v___x_2005_, 1, v___x_2007_);
lean_ctor_set(v___x_2005_, 0, v___y_1365_);
v___x_2009_ = v___x_2005_;
goto v_reusejp_2008_;
}
else
{
lean_object* v_reuseFailAlloc_2068_; 
v_reuseFailAlloc_2068_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2068_, 0, v___y_1365_);
lean_ctor_set(v_reuseFailAlloc_2068_, 1, v___x_2007_);
v___x_2009_ = v_reuseFailAlloc_2068_;
goto v_reusejp_2008_;
}
v_reusejp_2008_:
{
lean_object* v___x_2010_; lean_object* v___x_2011_; lean_object* v___x_2012_; lean_object* v_a_2013_; lean_object* v_snd_2014_; lean_object* v___x_2016_; uint8_t v_isShared_2017_; uint8_t v_isSharedCheck_2066_; 
v___x_2010_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2010_, 0, v_fst_2002_);
lean_ctor_set(v___x_2010_, 1, v___x_2009_);
v___x_2011_ = lean_box(0);
v___x_2012_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__7___redArg(v___x_2010_, v___x_2011_, v_snd_2003_);
v_a_2013_ = lean_ctor_get(v___x_2012_, 0);
lean_inc(v_a_2013_);
lean_dec_ref(v___x_2012_);
v_snd_2014_ = lean_ctor_get(v_a_2013_, 1);
v_isSharedCheck_2066_ = !lean_is_exclusive(v_a_2013_);
if (v_isSharedCheck_2066_ == 0)
{
lean_object* v_unused_2067_; 
v_unused_2067_ = lean_ctor_get(v_a_2013_, 0);
lean_dec(v_unused_2067_);
v___x_2016_ = v_a_2013_;
v_isShared_2017_ = v_isSharedCheck_2066_;
goto v_resetjp_2015_;
}
else
{
lean_inc(v_snd_2014_);
lean_dec(v_a_2013_);
v___x_2016_ = lean_box(0);
v_isShared_2017_ = v_isSharedCheck_2066_;
goto v_resetjp_2015_;
}
v_resetjp_2015_:
{
lean_object* v___x_2018_; lean_object* v___x_2019_; 
v___x_2018_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__60));
v___x_2019_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_block_700_, v___x_2018_, v_snd_2014_);
if (lean_obj_tag(v___x_2019_) == 0)
{
lean_object* v_a_2020_; lean_object* v___x_2022_; uint8_t v_isShared_2023_; uint8_t v_isSharedCheck_2027_; 
lean_del_object(v___x_2016_);
lean_dec_ref_known(v___x_2010_, 2);
lean_dec_ref(v_assumptions_911_);
lean_dec(v_fst_810_);
lean_dec(v_fst_791_);
v_a_2020_ = lean_ctor_get(v___x_2019_, 0);
v_isSharedCheck_2027_ = !lean_is_exclusive(v___x_2019_);
if (v_isSharedCheck_2027_ == 0)
{
v___x_2022_ = v___x_2019_;
v_isShared_2023_ = v_isSharedCheck_2027_;
goto v_resetjp_2021_;
}
else
{
lean_inc(v_a_2020_);
lean_dec(v___x_2019_);
v___x_2022_ = lean_box(0);
v_isShared_2023_ = v_isSharedCheck_2027_;
goto v_resetjp_2021_;
}
v_resetjp_2021_:
{
lean_object* v___x_2025_; 
if (v_isShared_2023_ == 0)
{
v___x_2025_ = v___x_2022_;
goto v_reusejp_2024_;
}
else
{
lean_object* v_reuseFailAlloc_2026_; 
v_reuseFailAlloc_2026_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2026_, 0, v_a_2020_);
v___x_2025_ = v_reuseFailAlloc_2026_;
goto v_reusejp_2024_;
}
v_reusejp_2024_:
{
return v___x_2025_;
}
}
}
else
{
lean_object* v_a_2028_; lean_object* v_fst_2029_; lean_object* v_snd_2030_; lean_object* v___x_2032_; uint8_t v_isShared_2033_; uint8_t v_isSharedCheck_2065_; 
v_a_2028_ = lean_ctor_get(v___x_2019_, 0);
lean_inc(v_a_2028_);
lean_dec_ref_known(v___x_2019_, 1);
v_fst_2029_ = lean_ctor_get(v_a_2028_, 0);
v_snd_2030_ = lean_ctor_get(v_a_2028_, 1);
v_isSharedCheck_2065_ = !lean_is_exclusive(v_a_2028_);
if (v_isSharedCheck_2065_ == 0)
{
v___x_2032_ = v_a_2028_;
v_isShared_2033_ = v_isSharedCheck_2065_;
goto v_resetjp_2031_;
}
else
{
lean_inc(v_snd_2030_);
lean_inc(v_fst_2029_);
lean_dec(v_a_2028_);
v___x_2032_ = lean_box(0);
v_isShared_2033_ = v_isSharedCheck_2065_;
goto v_resetjp_2031_;
}
v_resetjp_2031_:
{
lean_object* v___x_2034_; lean_object* v___x_2035_; lean_object* v___x_2037_; 
v___x_2034_ = lp_TensorEngine_TensorEngine_Rules_Claims_BLOCK__SOFTMAX__WEIGHTS;
v___x_2035_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__48));
lean_inc(v_fst_2029_);
if (v_isShared_2033_ == 0)
{
lean_ctor_set(v___x_2032_, 1, v_fst_2029_);
lean_ctor_set(v___x_2032_, 0, v___x_2035_);
v___x_2037_ = v___x_2032_;
goto v_reusejp_2036_;
}
else
{
lean_object* v_reuseFailAlloc_2064_; 
v_reuseFailAlloc_2064_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2064_, 0, v___x_2035_);
lean_ctor_set(v_reuseFailAlloc_2064_, 1, v_fst_2029_);
v___x_2037_ = v_reuseFailAlloc_2064_;
goto v_reusejp_2036_;
}
v_reusejp_2036_:
{
lean_object* v___x_2039_; 
if (v_isShared_2017_ == 0)
{
lean_ctor_set_tag(v___x_2016_, 1);
lean_ctor_set(v___x_2016_, 1, v___x_2007_);
lean_ctor_set(v___x_2016_, 0, v___x_2037_);
v___x_2039_ = v___x_2016_;
goto v_reusejp_2038_;
}
else
{
lean_object* v_reuseFailAlloc_2063_; 
v_reuseFailAlloc_2063_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2063_, 0, v___x_2037_);
lean_ctor_set(v_reuseFailAlloc_2063_, 1, v___x_2007_);
v___x_2039_ = v_reuseFailAlloc_2063_;
goto v_reusejp_2038_;
}
v_reusejp_2038_:
{
lean_object* v___x_2040_; 
v___x_2040_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_2034_, v___x_2039_, v_snd_2030_);
if (lean_obj_tag(v___x_2040_) == 0)
{
lean_dec_ref(v___x_2039_);
lean_dec(v_fst_2029_);
lean_dec_ref_known(v___x_2010_, 2);
lean_dec_ref(v_assumptions_911_);
lean_dec(v_fst_810_);
lean_dec(v_fst_791_);
return v___x_2040_;
}
else
{
lean_object* v_a_2041_; lean_object* v_fst_2042_; lean_object* v_snd_2043_; lean_object* v___x_2044_; lean_object* v___x_2045_; 
v_a_2041_ = lean_ctor_get(v___x_2040_, 0);
lean_inc(v_a_2041_);
lean_dec_ref_known(v___x_2040_, 1);
v_fst_2042_ = lean_ctor_get(v_a_2041_, 0);
lean_inc(v_fst_2042_);
v_snd_2043_ = lean_ctor_get(v_a_2041_, 1);
lean_inc(v_snd_2043_);
lean_dec(v_a_2041_);
v___x_2044_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__5___redArg___closed__1));
v___x_2045_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_fst_2042_, v___x_730_, v___x_2044_, v_snd_2043_);
lean_dec(v_fst_2042_);
if (lean_obj_tag(v___x_2045_) == 0)
{
lean_object* v_a_2046_; lean_object* v___x_2048_; uint8_t v_isShared_2049_; uint8_t v_isSharedCheck_2053_; 
lean_dec_ref(v___x_2039_);
lean_dec(v_fst_2029_);
lean_dec_ref_known(v___x_2010_, 2);
lean_dec_ref(v_assumptions_911_);
lean_dec(v_fst_810_);
lean_dec(v_fst_791_);
v_a_2046_ = lean_ctor_get(v___x_2045_, 0);
v_isSharedCheck_2053_ = !lean_is_exclusive(v___x_2045_);
if (v_isSharedCheck_2053_ == 0)
{
v___x_2048_ = v___x_2045_;
v_isShared_2049_ = v_isSharedCheck_2053_;
goto v_resetjp_2047_;
}
else
{
lean_inc(v_a_2046_);
lean_dec(v___x_2045_);
v___x_2048_ = lean_box(0);
v_isShared_2049_ = v_isSharedCheck_2053_;
goto v_resetjp_2047_;
}
v_resetjp_2047_:
{
lean_object* v___x_2051_; 
if (v_isShared_2049_ == 0)
{
v___x_2051_ = v___x_2048_;
goto v_reusejp_2050_;
}
else
{
lean_object* v_reuseFailAlloc_2052_; 
v_reuseFailAlloc_2052_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2052_, 0, v_a_2046_);
v___x_2051_ = v_reuseFailAlloc_2052_;
goto v_reusejp_2050_;
}
v_reusejp_2050_:
{
return v___x_2051_;
}
}
}
else
{
lean_object* v_a_2054_; lean_object* v_fst_2055_; lean_object* v_snd_2056_; lean_object* v___x_2057_; 
v_a_2054_ = lean_ctor_get(v___x_2045_, 0);
lean_inc(v_a_2054_);
lean_dec_ref_known(v___x_2045_, 1);
v_fst_2055_ = lean_ctor_get(v_a_2054_, 0);
lean_inc(v_fst_2055_);
v_snd_2056_ = lean_ctor_get(v_a_2054_, 1);
lean_inc(v_snd_2056_);
lean_dec(v_a_2054_);
v___x_2057_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__8___redArg(v___x_2039_, v___x_2010_, v___x_2007_, v_snd_2056_);
lean_dec_ref_known(v___x_2010_, 2);
if (lean_obj_tag(v___x_2057_) == 0)
{
lean_dec(v_fst_2055_);
lean_dec(v_fst_2029_);
lean_dec_ref(v_assumptions_911_);
lean_dec(v_fst_810_);
lean_dec(v_fst_791_);
return v___x_2057_;
}
else
{
lean_object* v_a_2058_; lean_object* v_fst_2059_; lean_object* v_snd_2060_; lean_object* v___x_2061_; lean_object* v___x_2062_; 
v_a_2058_ = lean_ctor_get(v___x_2057_, 0);
lean_inc(v_a_2058_);
lean_dec_ref_known(v___x_2057_, 1);
v_fst_2059_ = lean_ctor_get(v_a_2058_, 0);
lean_inc(v_fst_2059_);
v_snd_2060_ = lean_ctor_get(v_a_2058_, 1);
lean_inc(v_snd_2060_);
lean_dec(v_a_2058_);
v___x_2061_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_delta_spec__9(v_fst_2059_, v___x_2007_);
v___x_2062_ = lp_TensorEngine_TensorEngine_Rules_averagedProductDelta(v_fst_2055_, v___x_2061_, v_fst_791_, v_fst_810_, v_fst_2029_, v_assumptions_911_, v_snd_2060_);
return v___x_2062_;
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
lean_object* v___x_2070_; lean_object* v___x_2071_; 
lean_inc(v_depth_699_);
lean_dec(v___y_1365_);
lean_del_object(v___x_813_);
lean_del_object(v___x_808_);
lean_del_object(v___x_794_);
lean_dec(v_fst_791_);
lean_dec_ref(v_ctx_564_);
lean_dec(v_p_563_);
lean_dec(v_dxs_562_);
lean_dec(v_xs_561_);
lean_dec_ref(v_op_560_);
v___x_2070_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__10));
v___x_2071_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_depth_699_, v___x_2070_, v_snd_811_);
if (lean_obj_tag(v___x_2071_) == 0)
{
lean_object* v_a_2072_; lean_object* v___x_2074_; uint8_t v_isShared_2075_; uint8_t v_isSharedCheck_2079_; 
lean_dec(v_fst_810_);
v_a_2072_ = lean_ctor_get(v___x_2071_, 0);
v_isSharedCheck_2079_ = !lean_is_exclusive(v___x_2071_);
if (v_isSharedCheck_2079_ == 0)
{
v___x_2074_ = v___x_2071_;
v_isShared_2075_ = v_isSharedCheck_2079_;
goto v_resetjp_2073_;
}
else
{
lean_inc(v_a_2072_);
lean_dec(v___x_2071_);
v___x_2074_ = lean_box(0);
v_isShared_2075_ = v_isSharedCheck_2079_;
goto v_resetjp_2073_;
}
v_resetjp_2073_:
{
lean_object* v___x_2077_; 
if (v_isShared_2075_ == 0)
{
v___x_2077_ = v___x_2074_;
goto v_reusejp_2076_;
}
else
{
lean_object* v_reuseFailAlloc_2078_; 
v_reuseFailAlloc_2078_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2078_, 0, v_a_2072_);
v___x_2077_ = v_reuseFailAlloc_2078_;
goto v_reusejp_2076_;
}
v_reusejp_2076_:
{
return v___x_2077_;
}
}
}
else
{
lean_object* v_a_2080_; lean_object* v_fst_2081_; lean_object* v_snd_2082_; lean_object* v___x_2084_; uint8_t v_isShared_2085_; uint8_t v_isSharedCheck_2120_; 
v_a_2080_ = lean_ctor_get(v___x_2071_, 0);
lean_inc(v_a_2080_);
lean_dec_ref_known(v___x_2071_, 1);
v_fst_2081_ = lean_ctor_get(v_a_2080_, 0);
v_snd_2082_ = lean_ctor_get(v_a_2080_, 1);
v_isSharedCheck_2120_ = !lean_is_exclusive(v_a_2080_);
if (v_isSharedCheck_2120_ == 0)
{
v___x_2084_ = v_a_2080_;
v_isShared_2085_ = v_isSharedCheck_2120_;
goto v_resetjp_2083_;
}
else
{
lean_inc(v_snd_2082_);
lean_inc(v_fst_2081_);
lean_dec(v_a_2080_);
v___x_2084_ = lean_box(0);
v_isShared_2085_ = v_isSharedCheck_2120_;
goto v_resetjp_2083_;
}
v_resetjp_2083_:
{
lean_object* v___x_2086_; lean_object* v___x_2087_; lean_object* v___x_2089_; 
v___x_2086_ = lp_TensorEngine_TensorEngine_Rules_Claims_DEPTHMIX__UNIFORM__WEIGHTS;
v___x_2087_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__59));
if (v_isShared_2085_ == 0)
{
lean_ctor_set(v___x_2084_, 1, v_fst_2081_);
lean_ctor_set(v___x_2084_, 0, v___x_2087_);
v___x_2089_ = v___x_2084_;
goto v_reusejp_2088_;
}
else
{
lean_object* v_reuseFailAlloc_2119_; 
v_reuseFailAlloc_2119_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2119_, 0, v___x_2087_);
lean_ctor_set(v_reuseFailAlloc_2119_, 1, v_fst_2081_);
v___x_2089_ = v_reuseFailAlloc_2119_;
goto v_reusejp_2088_;
}
v_reusejp_2088_:
{
lean_object* v___x_2090_; lean_object* v___x_2091_; lean_object* v___x_2092_; 
v___x_2090_ = lean_box(0);
v___x_2091_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2091_, 0, v___x_2089_);
lean_ctor_set(v___x_2091_, 1, v___x_2090_);
v___x_2092_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_2086_, v___x_2091_, v_snd_2082_);
lean_dec_ref_known(v___x_2091_, 2);
if (lean_obj_tag(v___x_2092_) == 0)
{
lean_dec(v_fst_810_);
return v___x_2092_;
}
else
{
lean_object* v_a_2093_; lean_object* v_fst_2094_; lean_object* v_snd_2095_; lean_object* v___x_2096_; lean_object* v___x_2097_; 
v_a_2093_ = lean_ctor_get(v___x_2092_, 0);
lean_inc(v_a_2093_);
lean_dec_ref_known(v___x_2092_, 1);
v_fst_2094_ = lean_ctor_get(v_a_2093_, 0);
lean_inc(v_fst_2094_);
v_snd_2095_ = lean_ctor_get(v_a_2093_, 1);
lean_inc(v_snd_2095_);
lean_dec(v_a_2093_);
v___x_2096_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__5___redArg___closed__1));
v___x_2097_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_fst_2094_, v___x_730_, v___x_2096_, v_snd_2095_);
lean_dec(v_fst_2094_);
if (lean_obj_tag(v___x_2097_) == 0)
{
lean_object* v_a_2098_; lean_object* v___x_2100_; uint8_t v_isShared_2101_; uint8_t v_isSharedCheck_2105_; 
lean_dec(v_fst_810_);
v_a_2098_ = lean_ctor_get(v___x_2097_, 0);
v_isSharedCheck_2105_ = !lean_is_exclusive(v___x_2097_);
if (v_isSharedCheck_2105_ == 0)
{
v___x_2100_ = v___x_2097_;
v_isShared_2101_ = v_isSharedCheck_2105_;
goto v_resetjp_2099_;
}
else
{
lean_inc(v_a_2098_);
lean_dec(v___x_2097_);
v___x_2100_ = lean_box(0);
v_isShared_2101_ = v_isSharedCheck_2105_;
goto v_resetjp_2099_;
}
v_resetjp_2099_:
{
lean_object* v___x_2103_; 
if (v_isShared_2101_ == 0)
{
v___x_2103_ = v___x_2100_;
goto v_reusejp_2102_;
}
else
{
lean_object* v_reuseFailAlloc_2104_; 
v_reuseFailAlloc_2104_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2104_, 0, v_a_2098_);
v___x_2103_ = v_reuseFailAlloc_2104_;
goto v_reusejp_2102_;
}
v_reusejp_2102_:
{
return v___x_2103_;
}
}
}
else
{
lean_object* v_a_2106_; 
v_a_2106_ = lean_ctor_get(v___x_2097_, 0);
lean_inc(v_a_2106_);
lean_dec_ref_known(v___x_2097_, 1);
if (lean_obj_tag(v_fst_810_) == 0)
{
lean_object* v_snd_2107_; 
v_snd_2107_ = lean_ctor_get(v_a_2106_, 1);
lean_inc(v_snd_2107_);
lean_dec(v_a_2106_);
v___y_680_ = v_snd_2107_;
v___y_681_ = v_fst_810_;
goto v___jp_679_;
}
else
{
lean_object* v_fst_2108_; lean_object* v_snd_2109_; lean_object* v_val_2110_; lean_object* v___x_2112_; uint8_t v_isShared_2113_; uint8_t v_isSharedCheck_2118_; 
v_fst_2108_ = lean_ctor_get(v_a_2106_, 0);
lean_inc(v_fst_2108_);
v_snd_2109_ = lean_ctor_get(v_a_2106_, 1);
lean_inc(v_snd_2109_);
lean_dec(v_a_2106_);
v_val_2110_ = lean_ctor_get(v_fst_810_, 0);
v_isSharedCheck_2118_ = !lean_is_exclusive(v_fst_810_);
if (v_isSharedCheck_2118_ == 0)
{
v___x_2112_ = v_fst_810_;
v_isShared_2113_ = v_isSharedCheck_2118_;
goto v_resetjp_2111_;
}
else
{
lean_inc(v_val_2110_);
lean_dec(v_fst_810_);
v___x_2112_ = lean_box(0);
v_isShared_2113_ = v_isSharedCheck_2118_;
goto v_resetjp_2111_;
}
v_resetjp_2111_:
{
lean_object* v___x_2114_; lean_object* v___x_2116_; 
v___x_2114_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_val_2110_, v_fst_2108_);
if (v_isShared_2113_ == 0)
{
lean_ctor_set(v___x_2112_, 0, v___x_2114_);
v___x_2116_ = v___x_2112_;
goto v_reusejp_2115_;
}
else
{
lean_object* v_reuseFailAlloc_2117_; 
v_reuseFailAlloc_2117_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2117_, 0, v___x_2114_);
v___x_2116_ = v_reuseFailAlloc_2117_;
goto v_reusejp_2115_;
}
v_reusejp_2115_:
{
v___y_680_ = v_snd_2109_;
v___y_681_ = v___x_2116_;
goto v___jp_679_;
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
lean_object* v___x_2121_; 
lean_inc_ref(v_channel_912_);
lean_dec(v___y_1365_);
lean_del_object(v___x_813_);
lean_del_object(v___x_808_);
lean_del_object(v___x_794_);
lean_dec(v_p_563_);
lean_dec(v_dxs_562_);
lean_dec(v_xs_561_);
v___x_2121_ = lp_TensorEngine_TensorEngine_Rules_ctxFactor(v_ctx_564_, v_snd_811_);
if (lean_obj_tag(v___x_2121_) == 0)
{
lean_object* v_a_2122_; lean_object* v___x_2124_; uint8_t v_isShared_2125_; uint8_t v_isSharedCheck_2129_; 
lean_dec_ref(v_channel_912_);
lean_dec(v_fst_810_);
lean_dec(v_fst_791_);
lean_dec_ref(v_op_560_);
v_a_2122_ = lean_ctor_get(v___x_2121_, 0);
v_isSharedCheck_2129_ = !lean_is_exclusive(v___x_2121_);
if (v_isSharedCheck_2129_ == 0)
{
v___x_2124_ = v___x_2121_;
v_isShared_2125_ = v_isSharedCheck_2129_;
goto v_resetjp_2123_;
}
else
{
lean_inc(v_a_2122_);
lean_dec(v___x_2121_);
v___x_2124_ = lean_box(0);
v_isShared_2125_ = v_isSharedCheck_2129_;
goto v_resetjp_2123_;
}
v_resetjp_2123_:
{
lean_object* v___x_2127_; 
if (v_isShared_2125_ == 0)
{
v___x_2127_ = v___x_2124_;
goto v_reusejp_2126_;
}
else
{
lean_object* v_reuseFailAlloc_2128_; 
v_reuseFailAlloc_2128_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2128_, 0, v_a_2122_);
v___x_2127_ = v_reuseFailAlloc_2128_;
goto v_reusejp_2126_;
}
v_reusejp_2126_:
{
return v___x_2127_;
}
}
}
else
{
lean_object* v_a_2130_; lean_object* v___x_2132_; uint8_t v_isShared_2133_; uint8_t v_isSharedCheck_2167_; 
v_a_2130_ = lean_ctor_get(v___x_2121_, 0);
v_isSharedCheck_2167_ = !lean_is_exclusive(v___x_2121_);
if (v_isSharedCheck_2167_ == 0)
{
v___x_2132_ = v___x_2121_;
v_isShared_2133_ = v_isSharedCheck_2167_;
goto v_resetjp_2131_;
}
else
{
lean_inc(v_a_2130_);
lean_dec(v___x_2121_);
v___x_2132_ = lean_box(0);
v_isShared_2133_ = v_isSharedCheck_2167_;
goto v_resetjp_2131_;
}
v_resetjp_2131_:
{
lean_object* v_fst_2134_; lean_object* v_snd_2135_; lean_object* v___x_2137_; uint8_t v_isShared_2138_; uint8_t v_isSharedCheck_2166_; 
v_fst_2134_ = lean_ctor_get(v_a_2130_, 0);
v_snd_2135_ = lean_ctor_get(v_a_2130_, 1);
v_isSharedCheck_2166_ = !lean_is_exclusive(v_a_2130_);
if (v_isSharedCheck_2166_ == 0)
{
v___x_2137_ = v_a_2130_;
v_isShared_2138_ = v_isSharedCheck_2166_;
goto v_resetjp_2136_;
}
else
{
lean_inc(v_snd_2135_);
lean_inc(v_fst_2134_);
lean_dec(v_a_2130_);
v___x_2137_ = lean_box(0);
v_isShared_2138_ = v_isSharedCheck_2166_;
goto v_resetjp_2136_;
}
v_resetjp_2136_:
{
lean_object* v___x_2139_; uint8_t v___x_2140_; 
v___x_2139_ = lp_TensorEngine_TensorEngine_Rules_noiseChannels;
v___x_2140_ = lp_TensorEngine_List_elem___at___00TensorEngine_Rules_opDepthCoherencePolicy_spec__0(v_channel_912_, v___x_2139_);
if (v___x_2140_ == 0)
{
lean_object* v___x_2141_; lean_object* v___x_2142_; lean_object* v___x_2143_; lean_object* v___x_2145_; 
lean_dec(v_fst_2134_);
lean_dec_ref(v_channel_912_);
lean_dec(v_fst_791_);
lean_dec_ref(v_op_560_);
v___x_2141_ = lean_box(0);
v___x_2142_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2142_, 0, v_fst_810_);
lean_ctor_set(v___x_2142_, 1, v___x_2141_);
v___x_2143_ = lp_TensorEngine_TensorEngine_Rules_keep(v___x_2142_);
if (v_isShared_2138_ == 0)
{
lean_ctor_set(v___x_2137_, 0, v___x_2143_);
v___x_2145_ = v___x_2137_;
goto v_reusejp_2144_;
}
else
{
lean_object* v_reuseFailAlloc_2149_; 
v_reuseFailAlloc_2149_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2149_, 0, v___x_2143_);
lean_ctor_set(v_reuseFailAlloc_2149_, 1, v_snd_2135_);
v___x_2145_ = v_reuseFailAlloc_2149_;
goto v_reusejp_2144_;
}
v_reusejp_2144_:
{
lean_object* v___x_2147_; 
if (v_isShared_2133_ == 0)
{
lean_ctor_set(v___x_2132_, 0, v___x_2145_);
v___x_2147_ = v___x_2132_;
goto v_reusejp_2146_;
}
else
{
lean_object* v_reuseFailAlloc_2148_; 
v_reuseFailAlloc_2148_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2148_, 0, v___x_2145_);
v___x_2147_ = v_reuseFailAlloc_2148_;
goto v_reusejp_2146_;
}
v_reusejp_2146_:
{
return v___x_2147_;
}
}
}
else
{
lean_del_object(v___x_2132_);
if (lean_obj_tag(v_fst_810_) == 0)
{
lean_object* v___x_2150_; 
lean_del_object(v___x_2137_);
v___x_2150_ = lean_box(0);
v___y_956_ = v_fst_2134_;
v_passed_957_ = v___x_2150_;
v___y_958_ = v_snd_2135_;
goto v___jp_955_;
}
else
{
lean_object* v_val_2151_; lean_object* v___x_2152_; lean_object* v___x_2153_; lean_object* v___x_2155_; 
v_val_2151_ = lean_ctor_get(v_fst_810_, 0);
lean_inc(v_val_2151_);
lean_dec_ref_known(v_fst_810_, 1);
v___x_2152_ = lp_TensorEngine_TensorEngine_Rules_Claims_DROPOUT__FORWARD;
v___x_2153_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__5));
if (v_isShared_2138_ == 0)
{
lean_ctor_set(v___x_2137_, 1, v_val_2151_);
lean_ctor_set(v___x_2137_, 0, v___x_2153_);
v___x_2155_ = v___x_2137_;
goto v_reusejp_2154_;
}
else
{
lean_object* v_reuseFailAlloc_2165_; 
v_reuseFailAlloc_2165_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2165_, 0, v___x_2153_);
lean_ctor_set(v_reuseFailAlloc_2165_, 1, v_val_2151_);
v___x_2155_ = v_reuseFailAlloc_2165_;
goto v_reusejp_2154_;
}
v_reusejp_2154_:
{
lean_object* v___x_2156_; lean_object* v___x_2157_; lean_object* v___x_2158_; lean_object* v___x_2159_; lean_object* v___x_2160_; lean_object* v___x_2161_; 
v___x_2156_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__9));
lean_inc(v_fst_2134_);
v___x_2157_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2157_, 0, v___x_2156_);
lean_ctor_set(v___x_2157_, 1, v_fst_2134_);
v___x_2158_ = lean_box(0);
v___x_2159_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2159_, 0, v___x_2157_);
lean_ctor_set(v___x_2159_, 1, v___x_2158_);
v___x_2160_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2160_, 0, v___x_2155_);
lean_ctor_set(v___x_2160_, 1, v___x_2159_);
v___x_2161_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_2152_, v___x_2160_, v_snd_2135_);
lean_dec_ref_known(v___x_2160_, 2);
if (lean_obj_tag(v___x_2161_) == 0)
{
lean_dec(v_fst_2134_);
lean_dec_ref(v_channel_912_);
lean_dec(v_fst_791_);
lean_dec_ref(v_op_560_);
return v___x_2161_;
}
else
{
lean_object* v_a_2162_; lean_object* v_fst_2163_; lean_object* v_snd_2164_; 
v_a_2162_ = lean_ctor_get(v___x_2161_, 0);
lean_inc(v_a_2162_);
lean_dec_ref_known(v___x_2161_, 1);
v_fst_2163_ = lean_ctor_get(v_a_2162_, 0);
lean_inc(v_fst_2163_);
v_snd_2164_ = lean_ctor_get(v_a_2162_, 1);
lean_inc(v_snd_2164_);
lean_dec(v_a_2162_);
v___y_956_ = v_fst_2134_;
v_passed_957_ = v_fst_2163_;
v___y_958_ = v_snd_2164_;
goto v___jp_955_;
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
lean_object* v___x_2168_; lean_object* v___x_2169_; 
lean_inc_ref(v_assumptions_911_);
lean_inc(v_keys_696_);
lean_dec(v___y_1365_);
lean_del_object(v___x_813_);
lean_del_object(v___x_808_);
lean_del_object(v___x_794_);
lean_dec_ref(v_ctx_564_);
lean_dec(v_p_563_);
lean_dec_ref(v_op_560_);
v___x_2168_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__53));
v___x_2169_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_keys_696_, v___x_2168_, v_snd_811_);
if (lean_obj_tag(v___x_2169_) == 0)
{
lean_object* v_a_2170_; lean_object* v___x_2172_; uint8_t v_isShared_2173_; uint8_t v_isSharedCheck_2177_; 
lean_dec_ref(v_assumptions_911_);
lean_dec(v_fst_810_);
lean_dec(v_fst_791_);
lean_dec(v_dxs_562_);
lean_dec(v_xs_561_);
v_a_2170_ = lean_ctor_get(v___x_2169_, 0);
v_isSharedCheck_2177_ = !lean_is_exclusive(v___x_2169_);
if (v_isSharedCheck_2177_ == 0)
{
v___x_2172_ = v___x_2169_;
v_isShared_2173_ = v_isSharedCheck_2177_;
goto v_resetjp_2171_;
}
else
{
lean_inc(v_a_2170_);
lean_dec(v___x_2169_);
v___x_2172_ = lean_box(0);
v_isShared_2173_ = v_isSharedCheck_2177_;
goto v_resetjp_2171_;
}
v_resetjp_2171_:
{
lean_object* v___x_2175_; 
if (v_isShared_2173_ == 0)
{
v___x_2175_ = v___x_2172_;
goto v_reusejp_2174_;
}
else
{
lean_object* v_reuseFailAlloc_2176_; 
v_reuseFailAlloc_2176_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2176_, 0, v_a_2170_);
v___x_2175_ = v_reuseFailAlloc_2176_;
goto v_reusejp_2174_;
}
v_reusejp_2174_:
{
return v___x_2175_;
}
}
}
else
{
lean_object* v_a_2178_; lean_object* v_fst_2179_; lean_object* v_snd_2180_; lean_object* v___x_2181_; lean_object* v___x_2182_; lean_object* v___x_2183_; 
v_a_2178_ = lean_ctor_get(v___x_2169_, 0);
lean_inc(v_a_2178_);
lean_dec_ref_known(v___x_2169_, 1);
v_fst_2179_ = lean_ctor_get(v_a_2178_, 0);
lean_inc(v_fst_2179_);
v_snd_2180_ = lean_ctor_get(v_a_2178_, 1);
lean_inc(v_snd_2180_);
lean_dec(v_a_2178_);
v___x_2181_ = lean_unsigned_to_nat(1u);
v___x_2182_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__20));
v___x_2183_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_561_, v___x_2181_, v___x_2182_, v_snd_2180_);
lean_dec(v_xs_561_);
if (lean_obj_tag(v___x_2183_) == 0)
{
lean_object* v_a_2184_; lean_object* v___x_2186_; uint8_t v_isShared_2187_; uint8_t v_isSharedCheck_2191_; 
lean_dec(v_fst_2179_);
lean_dec_ref(v_assumptions_911_);
lean_dec(v_fst_810_);
lean_dec(v_fst_791_);
lean_dec(v_dxs_562_);
v_a_2184_ = lean_ctor_get(v___x_2183_, 0);
v_isSharedCheck_2191_ = !lean_is_exclusive(v___x_2183_);
if (v_isSharedCheck_2191_ == 0)
{
v___x_2186_ = v___x_2183_;
v_isShared_2187_ = v_isSharedCheck_2191_;
goto v_resetjp_2185_;
}
else
{
lean_inc(v_a_2184_);
lean_dec(v___x_2183_);
v___x_2186_ = lean_box(0);
v_isShared_2187_ = v_isSharedCheck_2191_;
goto v_resetjp_2185_;
}
v_resetjp_2185_:
{
lean_object* v___x_2189_; 
if (v_isShared_2187_ == 0)
{
v___x_2189_ = v___x_2186_;
goto v_reusejp_2188_;
}
else
{
lean_object* v_reuseFailAlloc_2190_; 
v_reuseFailAlloc_2190_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2190_, 0, v_a_2184_);
v___x_2189_ = v_reuseFailAlloc_2190_;
goto v_reusejp_2188_;
}
v_reusejp_2188_:
{
return v___x_2189_;
}
}
}
else
{
lean_object* v_a_2192_; lean_object* v_fst_2193_; lean_object* v_snd_2194_; lean_object* v___x_2195_; lean_object* v___x_2196_; 
v_a_2192_ = lean_ctor_get(v___x_2183_, 0);
lean_inc(v_a_2192_);
lean_dec_ref_known(v___x_2183_, 1);
v_fst_2193_ = lean_ctor_get(v_a_2192_, 0);
lean_inc(v_fst_2193_);
v_snd_2194_ = lean_ctor_get(v_a_2192_, 1);
lean_inc(v_snd_2194_);
lean_dec(v_a_2192_);
v___x_2195_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__49));
v___x_2196_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_dxs_562_, v___x_2181_, v___x_2195_, v_snd_2194_);
lean_dec(v_dxs_562_);
if (lean_obj_tag(v___x_2196_) == 0)
{
lean_object* v_a_2197_; lean_object* v___x_2199_; uint8_t v_isShared_2200_; uint8_t v_isSharedCheck_2204_; 
lean_dec(v_fst_2193_);
lean_dec(v_fst_2179_);
lean_dec_ref(v_assumptions_911_);
lean_dec(v_fst_810_);
lean_dec(v_fst_791_);
v_a_2197_ = lean_ctor_get(v___x_2196_, 0);
v_isSharedCheck_2204_ = !lean_is_exclusive(v___x_2196_);
if (v_isSharedCheck_2204_ == 0)
{
v___x_2199_ = v___x_2196_;
v_isShared_2200_ = v_isSharedCheck_2204_;
goto v_resetjp_2198_;
}
else
{
lean_inc(v_a_2197_);
lean_dec(v___x_2196_);
v___x_2199_ = lean_box(0);
v_isShared_2200_ = v_isSharedCheck_2204_;
goto v_resetjp_2198_;
}
v_resetjp_2198_:
{
lean_object* v___x_2202_; 
if (v_isShared_2200_ == 0)
{
v___x_2202_ = v___x_2199_;
goto v_reusejp_2201_;
}
else
{
lean_object* v_reuseFailAlloc_2203_; 
v_reuseFailAlloc_2203_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2203_, 0, v_a_2197_);
v___x_2202_ = v_reuseFailAlloc_2203_;
goto v_reusejp_2201_;
}
v_reusejp_2201_:
{
return v___x_2202_;
}
}
}
else
{
lean_object* v_a_2205_; lean_object* v_fst_2206_; lean_object* v_snd_2207_; lean_object* v___x_2209_; uint8_t v_isShared_2210_; uint8_t v_isSharedCheck_2216_; 
v_a_2205_ = lean_ctor_get(v___x_2196_, 0);
lean_inc(v_a_2205_);
lean_dec_ref_known(v___x_2196_, 1);
v_fst_2206_ = lean_ctor_get(v_a_2205_, 0);
v_snd_2207_ = lean_ctor_get(v_a_2205_, 1);
v_isSharedCheck_2216_ = !lean_is_exclusive(v_a_2205_);
if (v_isSharedCheck_2216_ == 0)
{
v___x_2209_ = v_a_2205_;
v_isShared_2210_ = v_isSharedCheck_2216_;
goto v_resetjp_2208_;
}
else
{
lean_inc(v_snd_2207_);
lean_inc(v_fst_2206_);
lean_dec(v_a_2205_);
v___x_2209_ = lean_box(0);
v_isShared_2210_ = v_isSharedCheck_2216_;
goto v_resetjp_2208_;
}
v_resetjp_2208_:
{
lean_object* v___x_2211_; lean_object* v___x_2213_; 
v___x_2211_ = lean_box(0);
if (v_isShared_2210_ == 0)
{
lean_ctor_set_tag(v___x_2209_, 1);
lean_ctor_set(v___x_2209_, 1, v___x_2211_);
lean_ctor_set(v___x_2209_, 0, v_fst_810_);
v___x_2213_ = v___x_2209_;
goto v_reusejp_2212_;
}
else
{
lean_object* v_reuseFailAlloc_2215_; 
v_reuseFailAlloc_2215_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2215_, 0, v_fst_810_);
lean_ctor_set(v_reuseFailAlloc_2215_, 1, v___x_2211_);
v___x_2213_ = v_reuseFailAlloc_2215_;
goto v_reusejp_2212_;
}
v_reusejp_2212_:
{
lean_object* v___x_2214_; 
v___x_2214_ = lp_TensorEngine_TensorEngine_Rules_averagedProductDelta(v_fst_791_, v___x_2213_, v_fst_2193_, v_fst_2206_, v_fst_2179_, v_assumptions_911_, v_snd_2207_);
return v___x_2214_;
}
}
}
}
}
}
}
else
{
lean_object* v___x_2217_; lean_object* v___x_2218_; 
lean_inc(v_over_695_);
lean_dec(v___y_1365_);
lean_del_object(v___x_813_);
lean_del_object(v___x_808_);
lean_del_object(v___x_794_);
lean_dec(v_p_563_);
lean_dec_ref(v_op_560_);
v___x_2217_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__57));
v___x_2218_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_over_695_, v___x_2217_, v_snd_811_);
if (lean_obj_tag(v___x_2218_) == 0)
{
lean_object* v_a_2219_; lean_object* v___x_2221_; uint8_t v_isShared_2222_; uint8_t v_isSharedCheck_2226_; 
lean_dec(v_fst_810_);
lean_dec(v_fst_791_);
lean_dec_ref(v_ctx_564_);
lean_dec(v_dxs_562_);
lean_dec(v_xs_561_);
v_a_2219_ = lean_ctor_get(v___x_2218_, 0);
v_isSharedCheck_2226_ = !lean_is_exclusive(v___x_2218_);
if (v_isSharedCheck_2226_ == 0)
{
v___x_2221_ = v___x_2218_;
v_isShared_2222_ = v_isSharedCheck_2226_;
goto v_resetjp_2220_;
}
else
{
lean_inc(v_a_2219_);
lean_dec(v___x_2218_);
v___x_2221_ = lean_box(0);
v_isShared_2222_ = v_isSharedCheck_2226_;
goto v_resetjp_2220_;
}
v_resetjp_2220_:
{
lean_object* v___x_2224_; 
if (v_isShared_2222_ == 0)
{
v___x_2224_ = v___x_2221_;
goto v_reusejp_2223_;
}
else
{
lean_object* v_reuseFailAlloc_2225_; 
v_reuseFailAlloc_2225_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2225_, 0, v_a_2219_);
v___x_2224_ = v_reuseFailAlloc_2225_;
goto v_reusejp_2223_;
}
v_reusejp_2223_:
{
return v___x_2224_;
}
}
}
else
{
lean_object* v_a_2227_; lean_object* v_fst_2228_; lean_object* v_snd_2229_; lean_object* v_activationAlignment_2230_; lean_object* v___x_2231_; 
v_a_2227_ = lean_ctor_get(v___x_2218_, 0);
lean_inc(v_a_2227_);
lean_dec_ref_known(v___x_2218_, 1);
v_fst_2228_ = lean_ctor_get(v_a_2227_, 0);
lean_inc(v_fst_2228_);
v_snd_2229_ = lean_ctor_get(v_a_2227_, 1);
lean_inc(v_snd_2229_);
lean_dec(v_a_2227_);
v_activationAlignment_2230_ = lean_ctor_get(v_assumptions_911_, 3);
lean_inc_ref(v_activationAlignment_2230_);
v___x_2231_ = lp_TensorEngine_TensorEngine_Rules_alignedGain(v_fst_2228_, v_activationAlignment_2230_, v_snd_2229_);
if (lean_obj_tag(v___x_2231_) == 0)
{
lean_object* v_a_2232_; lean_object* v___x_2234_; uint8_t v_isShared_2235_; uint8_t v_isSharedCheck_2239_; 
lean_dec(v_fst_810_);
lean_dec(v_fst_791_);
lean_dec_ref(v_ctx_564_);
lean_dec(v_dxs_562_);
lean_dec(v_xs_561_);
v_a_2232_ = lean_ctor_get(v___x_2231_, 0);
v_isSharedCheck_2239_ = !lean_is_exclusive(v___x_2231_);
if (v_isSharedCheck_2239_ == 0)
{
v___x_2234_ = v___x_2231_;
v_isShared_2235_ = v_isSharedCheck_2239_;
goto v_resetjp_2233_;
}
else
{
lean_inc(v_a_2232_);
lean_dec(v___x_2231_);
v___x_2234_ = lean_box(0);
v_isShared_2235_ = v_isSharedCheck_2239_;
goto v_resetjp_2233_;
}
v_resetjp_2233_:
{
lean_object* v___x_2237_; 
if (v_isShared_2235_ == 0)
{
v___x_2237_ = v___x_2234_;
goto v_reusejp_2236_;
}
else
{
lean_object* v_reuseFailAlloc_2238_; 
v_reuseFailAlloc_2238_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2238_, 0, v_a_2232_);
v___x_2237_ = v_reuseFailAlloc_2238_;
goto v_reusejp_2236_;
}
v_reusejp_2236_:
{
return v___x_2237_;
}
}
}
else
{
lean_object* v_a_2240_; lean_object* v_fst_2241_; lean_object* v_snd_2242_; lean_object* v___x_2243_; 
v_a_2240_ = lean_ctor_get(v___x_2231_, 0);
lean_inc(v_a_2240_);
lean_dec_ref_known(v___x_2231_, 1);
v_fst_2241_ = lean_ctor_get(v_a_2240_, 0);
lean_inc(v_fst_2241_);
v_snd_2242_ = lean_ctor_get(v_a_2240_, 1);
lean_inc(v_snd_2242_);
lean_dec(v_a_2240_);
v___x_2243_ = lp_TensorEngine_TensorEngine_Rules_ctxFactor(v_ctx_564_, v_snd_2242_);
if (lean_obj_tag(v___x_2243_) == 0)
{
lean_object* v_a_2244_; lean_object* v___x_2246_; uint8_t v_isShared_2247_; uint8_t v_isSharedCheck_2251_; 
lean_dec(v_fst_2241_);
lean_dec(v_fst_810_);
lean_dec(v_fst_791_);
lean_dec(v_dxs_562_);
lean_dec(v_xs_561_);
v_a_2244_ = lean_ctor_get(v___x_2243_, 0);
v_isSharedCheck_2251_ = !lean_is_exclusive(v___x_2243_);
if (v_isSharedCheck_2251_ == 0)
{
v___x_2246_ = v___x_2243_;
v_isShared_2247_ = v_isSharedCheck_2251_;
goto v_resetjp_2245_;
}
else
{
lean_inc(v_a_2244_);
lean_dec(v___x_2243_);
v___x_2246_ = lean_box(0);
v_isShared_2247_ = v_isSharedCheck_2251_;
goto v_resetjp_2245_;
}
v_resetjp_2245_:
{
lean_object* v___x_2249_; 
if (v_isShared_2247_ == 0)
{
v___x_2249_ = v___x_2246_;
goto v_reusejp_2248_;
}
else
{
lean_object* v_reuseFailAlloc_2250_; 
v_reuseFailAlloc_2250_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2250_, 0, v_a_2244_);
v___x_2249_ = v_reuseFailAlloc_2250_;
goto v_reusejp_2248_;
}
v_reusejp_2248_:
{
return v___x_2249_;
}
}
}
else
{
lean_object* v_a_2252_; lean_object* v_fst_2253_; lean_object* v_snd_2254_; lean_object* v___x_2255_; lean_object* v___x_2256_; lean_object* v___x_2257_; 
v_a_2252_ = lean_ctor_get(v___x_2243_, 0);
lean_inc(v_a_2252_);
lean_dec_ref_known(v___x_2243_, 1);
v_fst_2253_ = lean_ctor_get(v_a_2252_, 0);
lean_inc(v_fst_2253_);
v_snd_2254_ = lean_ctor_get(v_a_2252_, 1);
lean_inc(v_snd_2254_);
lean_dec(v_a_2252_);
v___x_2255_ = lean_unsigned_to_nat(1u);
v___x_2256_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__20));
v___x_2257_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_561_, v___x_2255_, v___x_2256_, v_snd_2254_);
lean_dec(v_xs_561_);
if (lean_obj_tag(v___x_2257_) == 0)
{
lean_object* v_a_2258_; lean_object* v___x_2260_; uint8_t v_isShared_2261_; uint8_t v_isSharedCheck_2265_; 
lean_dec(v_fst_2253_);
lean_dec(v_fst_2241_);
lean_dec(v_fst_810_);
lean_dec(v_fst_791_);
lean_dec(v_dxs_562_);
v_a_2258_ = lean_ctor_get(v___x_2257_, 0);
v_isSharedCheck_2265_ = !lean_is_exclusive(v___x_2257_);
if (v_isSharedCheck_2265_ == 0)
{
v___x_2260_ = v___x_2257_;
v_isShared_2261_ = v_isSharedCheck_2265_;
goto v_resetjp_2259_;
}
else
{
lean_inc(v_a_2258_);
lean_dec(v___x_2257_);
v___x_2260_ = lean_box(0);
v_isShared_2261_ = v_isSharedCheck_2265_;
goto v_resetjp_2259_;
}
v_resetjp_2259_:
{
lean_object* v___x_2263_; 
if (v_isShared_2261_ == 0)
{
v___x_2263_ = v___x_2260_;
goto v_reusejp_2262_;
}
else
{
lean_object* v_reuseFailAlloc_2264_; 
v_reuseFailAlloc_2264_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2264_, 0, v_a_2258_);
v___x_2263_ = v_reuseFailAlloc_2264_;
goto v_reusejp_2262_;
}
v_reusejp_2262_:
{
return v___x_2263_;
}
}
}
else
{
lean_object* v_a_2266_; lean_object* v_fst_2267_; lean_object* v_snd_2268_; lean_object* v___x_2269_; lean_object* v___x_2270_; 
v_a_2266_ = lean_ctor_get(v___x_2257_, 0);
lean_inc(v_a_2266_);
lean_dec_ref_known(v___x_2257_, 1);
v_fst_2267_ = lean_ctor_get(v_a_2266_, 0);
lean_inc(v_fst_2267_);
v_snd_2268_ = lean_ctor_get(v_a_2266_, 1);
lean_inc(v_snd_2268_);
lean_dec(v_a_2266_);
v___x_2269_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__49));
v___x_2270_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_dxs_562_, v___x_2255_, v___x_2269_, v_snd_2268_);
lean_dec(v_dxs_562_);
if (lean_obj_tag(v___x_2270_) == 0)
{
lean_object* v_a_2271_; lean_object* v___x_2273_; uint8_t v_isShared_2274_; uint8_t v_isSharedCheck_2278_; 
lean_dec(v_fst_2267_);
lean_dec(v_fst_2253_);
lean_dec(v_fst_2241_);
lean_dec(v_fst_810_);
lean_dec(v_fst_791_);
v_a_2271_ = lean_ctor_get(v___x_2270_, 0);
v_isSharedCheck_2278_ = !lean_is_exclusive(v___x_2270_);
if (v_isSharedCheck_2278_ == 0)
{
v___x_2273_ = v___x_2270_;
v_isShared_2274_ = v_isSharedCheck_2278_;
goto v_resetjp_2272_;
}
else
{
lean_inc(v_a_2271_);
lean_dec(v___x_2270_);
v___x_2273_ = lean_box(0);
v_isShared_2274_ = v_isSharedCheck_2278_;
goto v_resetjp_2272_;
}
v_resetjp_2272_:
{
lean_object* v___x_2276_; 
if (v_isShared_2274_ == 0)
{
v___x_2276_ = v___x_2273_;
goto v_reusejp_2275_;
}
else
{
lean_object* v_reuseFailAlloc_2277_; 
v_reuseFailAlloc_2277_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2277_, 0, v_a_2271_);
v___x_2276_ = v_reuseFailAlloc_2277_;
goto v_reusejp_2275_;
}
v_reusejp_2275_:
{
return v___x_2276_;
}
}
}
else
{
lean_object* v_a_2279_; lean_object* v_fst_2280_; lean_object* v_snd_2281_; lean_object* v___x_2282_; lean_object* v___x_2283_; lean_object* v___x_2284_; lean_object* v___x_2285_; 
v_a_2279_ = lean_ctor_get(v___x_2270_, 0);
lean_inc(v_a_2279_);
lean_dec_ref_known(v___x_2270_, 1);
v_fst_2280_ = lean_ctor_get(v_a_2279_, 0);
lean_inc(v_fst_2280_);
v_snd_2281_ = lean_ctor_get(v_a_2279_, 1);
lean_inc(v_snd_2281_);
lean_dec(v_a_2279_);
v___x_2282_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_fst_2241_, v_fst_2253_);
v___x_2283_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_2283_, 0, v_fst_791_);
v___x_2284_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_2284_, 0, v_fst_2267_);
v___x_2285_ = lp_TensorEngine_TensorEngine_Rules_productDelta(v___x_2283_, v_fst_810_, v___x_2284_, v_fst_2280_, v___x_2282_, v_snd_2281_);
return v___x_2285_;
}
}
}
}
}
}
}
else
{
lean_object* v___x_2286_; 
lean_dec(v___y_1365_);
lean_del_object(v___x_813_);
lean_dec(v_fst_810_);
lean_del_object(v___x_808_);
lean_del_object(v___x_794_);
lean_dec(v_fst_791_);
lean_dec_ref(v_ctx_564_);
lean_dec(v_p_563_);
lean_dec(v_xs_561_);
v___x_2286_ = lp_TensorEngine_TensorEngine_Rules_concat(v_op_560_, v_dxs_562_, v_snd_811_);
return v___x_2286_;
}
}
}
}
}
}
}
v___jp_731_:
{
if (lean_obj_tag(v___y_733_) == 1)
{
lean_object* v_val_737_; lean_object* v___x_738_; lean_object* v_a_739_; lean_object* v_snd_740_; lean_object* v___x_742_; uint8_t v_isShared_743_; uint8_t v_isSharedCheck_778_; 
v_val_737_ = lean_ctor_get(v___y_733_, 0);
lean_inc_n(v_val_737_, 2);
lean_dec_ref_known(v___y_733_, 1);
v___x_738_ = lp_TensorEngine_TensorEngine_Rules_bounded(v_val_737_, v___y_736_);
v_a_739_ = lean_ctor_get(v___x_738_, 0);
lean_inc(v_a_739_);
lean_dec_ref(v___x_738_);
v_snd_740_ = lean_ctor_get(v_a_739_, 1);
v_isSharedCheck_778_ = !lean_is_exclusive(v_a_739_);
if (v_isSharedCheck_778_ == 0)
{
lean_object* v_unused_779_; 
v_unused_779_ = lean_ctor_get(v_a_739_, 0);
lean_dec(v_unused_779_);
v___x_742_ = v_a_739_;
v_isShared_743_ = v_isSharedCheck_778_;
goto v_resetjp_741_;
}
else
{
lean_inc(v_snd_740_);
lean_dec(v_a_739_);
v___x_742_ = lean_box(0);
v_isShared_743_ = v_isSharedCheck_778_;
goto v_resetjp_741_;
}
v_resetjp_741_:
{
lean_object* v___x_744_; lean_object* v___x_745_; lean_object* v___x_747_; 
v___x_744_ = lp_TensorEngine_TensorEngine_Rules_Claims_SINK__SOFTMAX__NORMALISATION;
v___x_745_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_delta___closed__0));
if (v_isShared_743_ == 0)
{
lean_ctor_set(v___x_742_, 1, v___y_734_);
lean_ctor_set(v___x_742_, 0, v___x_745_);
v___x_747_ = v___x_742_;
goto v_reusejp_746_;
}
else
{
lean_object* v_reuseFailAlloc_777_; 
v_reuseFailAlloc_777_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_777_, 0, v___x_745_);
lean_ctor_set(v_reuseFailAlloc_777_, 1, v___y_734_);
v___x_747_ = v_reuseFailAlloc_777_;
goto v_reusejp_746_;
}
v_reusejp_746_:
{
lean_object* v___x_748_; lean_object* v___x_749_; lean_object* v___x_750_; 
v___x_748_ = lean_box(0);
v___x_749_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_749_, 0, v___x_747_);
lean_ctor_set(v___x_749_, 1, v___x_748_);
v___x_750_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_744_, v___x_749_, v_snd_740_);
lean_dec_ref_known(v___x_749_, 2);
if (lean_obj_tag(v___x_750_) == 0)
{
lean_dec(v_val_737_);
lean_dec(v_terms_735_);
lean_dec(v___y_732_);
return v___x_750_;
}
else
{
lean_object* v_a_751_; lean_object* v_fst_752_; lean_object* v_snd_753_; lean_object* v___x_754_; lean_object* v___x_755_; 
v_a_751_ = lean_ctor_get(v___x_750_, 0);
lean_inc(v_a_751_);
lean_dec_ref_known(v___x_750_, 1);
v_fst_752_ = lean_ctor_get(v_a_751_, 0);
lean_inc(v_fst_752_);
v_snd_753_ = lean_ctor_get(v_a_751_, 1);
lean_inc(v_snd_753_);
lean_dec(v_a_751_);
v___x_754_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__5___redArg___closed__1));
v___x_755_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_fst_752_, v___x_730_, v___x_754_, v_snd_753_);
lean_dec(v_fst_752_);
if (lean_obj_tag(v___x_755_) == 0)
{
lean_object* v_a_756_; lean_object* v___x_758_; uint8_t v_isShared_759_; uint8_t v_isSharedCheck_763_; 
lean_dec(v_val_737_);
lean_dec(v_terms_735_);
lean_dec(v___y_732_);
v_a_756_ = lean_ctor_get(v___x_755_, 0);
v_isSharedCheck_763_ = !lean_is_exclusive(v___x_755_);
if (v_isSharedCheck_763_ == 0)
{
v___x_758_ = v___x_755_;
v_isShared_759_ = v_isSharedCheck_763_;
goto v_resetjp_757_;
}
else
{
lean_inc(v_a_756_);
lean_dec(v___x_755_);
v___x_758_ = lean_box(0);
v_isShared_759_ = v_isSharedCheck_763_;
goto v_resetjp_757_;
}
v_resetjp_757_:
{
lean_object* v___x_761_; 
if (v_isShared_759_ == 0)
{
v___x_761_ = v___x_758_;
goto v_reusejp_760_;
}
else
{
lean_object* v_reuseFailAlloc_762_; 
v_reuseFailAlloc_762_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_762_, 0, v_a_756_);
v___x_761_ = v_reuseFailAlloc_762_;
goto v_reusejp_760_;
}
v_reusejp_760_:
{
return v___x_761_;
}
}
}
else
{
lean_object* v_a_764_; lean_object* v_fst_765_; lean_object* v_snd_766_; lean_object* v___x_768_; uint8_t v_isShared_769_; uint8_t v_isSharedCheck_776_; 
v_a_764_ = lean_ctor_get(v___x_755_, 0);
lean_inc(v_a_764_);
lean_dec_ref_known(v___x_755_, 1);
v_fst_765_ = lean_ctor_get(v_a_764_, 0);
v_snd_766_ = lean_ctor_get(v_a_764_, 1);
v_isSharedCheck_776_ = !lean_is_exclusive(v_a_764_);
if (v_isSharedCheck_776_ == 0)
{
v___x_768_ = v_a_764_;
v_isShared_769_ = v_isSharedCheck_776_;
goto v_resetjp_767_;
}
else
{
lean_inc(v_snd_766_);
lean_inc(v_fst_765_);
lean_dec(v_a_764_);
v___x_768_ = lean_box(0);
v_isShared_769_ = v_isSharedCheck_776_;
goto v_resetjp_767_;
}
v_resetjp_767_:
{
lean_object* v___x_770_; lean_object* v___x_771_; lean_object* v___x_773_; 
lean_inc(v_fst_765_);
v___x_770_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_val_737_, v_fst_765_);
v___x_771_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v___x_770_, v_fst_765_);
if (v_isShared_769_ == 0)
{
lean_ctor_set_tag(v___x_768_, 1);
lean_ctor_set(v___x_768_, 1, v___y_732_);
lean_ctor_set(v___x_768_, 0, v___x_771_);
v___x_773_ = v___x_768_;
goto v_reusejp_772_;
}
else
{
lean_object* v_reuseFailAlloc_775_; 
v_reuseFailAlloc_775_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_775_, 0, v___x_771_);
lean_ctor_set(v_reuseFailAlloc_775_, 1, v___y_732_);
v___x_773_ = v_reuseFailAlloc_775_;
goto v_reusejp_772_;
}
v_reusejp_772_:
{
lean_object* v___x_774_; 
v___x_774_ = l_List_appendTR___redArg(v_terms_735_, v___x_773_);
v_terms_572_ = v___x_774_;
v___y_573_ = v_snd_766_;
goto v___jp_571_;
}
}
}
}
}
}
}
else
{
lean_dec(v___y_734_);
lean_dec(v___y_733_);
lean_dec(v___y_732_);
v_terms_572_ = v_terms_735_;
v___y_573_ = v___y_736_;
goto v___jp_571_;
}
}
}
v___jp_566_:
{
lean_object* v___x_569_; lean_object* v___x_570_; 
v___x_569_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_569_, 0, v_terms_567_);
lean_ctor_set(v___x_569_, 1, v___y_568_);
v___x_570_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_570_, 0, v___x_569_);
return v___x_570_;
}
v___jp_571_:
{
lean_object* v___x_574_; lean_object* v___x_575_; 
v___x_574_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_574_, 0, v_terms_572_);
lean_ctor_set(v___x_574_, 1, v___y_573_);
v___x_575_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_575_, 0, v___x_574_);
return v___x_575_;
}
v___jp_576_:
{
lean_object* v___x_584_; lean_object* v___x_585_; lean_object* v___x_586_; 
v___x_584_ = lean_box(0);
v___x_585_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_585_, 0, v___y_581_);
lean_ctor_set(v___x_585_, 1, v___x_584_);
v___x_586_ = lp_TensorEngine_TensorEngine_Rules_hyperMixed(v_op_560_, v___y_578_, v___y_583_, v___x_585_, v___y_577_, v___y_579_);
lean_dec_ref_known(v___x_585_, 2);
lean_dec(v___y_583_);
if (lean_obj_tag(v___x_586_) == 0)
{
lean_dec(v___y_582_);
lean_dec(v___y_580_);
return v___x_586_;
}
else
{
lean_object* v_a_587_; lean_object* v___x_589_; uint8_t v_isShared_590_; uint8_t v_isSharedCheck_605_; 
v_a_587_ = lean_ctor_get(v___x_586_, 0);
v_isSharedCheck_605_ = !lean_is_exclusive(v___x_586_);
if (v_isSharedCheck_605_ == 0)
{
v___x_589_ = v___x_586_;
v_isShared_590_ = v_isSharedCheck_605_;
goto v_resetjp_588_;
}
else
{
lean_inc(v_a_587_);
lean_dec(v___x_586_);
v___x_589_ = lean_box(0);
v_isShared_590_ = v_isSharedCheck_605_;
goto v_resetjp_588_;
}
v_resetjp_588_:
{
lean_object* v_fst_591_; lean_object* v_snd_592_; lean_object* v___x_594_; uint8_t v_isShared_595_; uint8_t v_isSharedCheck_604_; 
v_fst_591_ = lean_ctor_get(v_a_587_, 0);
v_snd_592_ = lean_ctor_get(v_a_587_, 1);
v_isSharedCheck_604_ = !lean_is_exclusive(v_a_587_);
if (v_isSharedCheck_604_ == 0)
{
v___x_594_ = v_a_587_;
v_isShared_595_ = v_isSharedCheck_604_;
goto v_resetjp_593_;
}
else
{
lean_inc(v_snd_592_);
lean_inc(v_fst_591_);
lean_dec(v_a_587_);
v___x_594_ = lean_box(0);
v_isShared_595_ = v_isSharedCheck_604_;
goto v_resetjp_593_;
}
v_resetjp_593_:
{
lean_object* v___x_596_; lean_object* v___x_597_; lean_object* v___x_599_; 
v___x_596_ = l_List_appendTR___redArg(v___y_582_, v___y_580_);
v___x_597_ = l_List_appendTR___redArg(v___x_596_, v_fst_591_);
if (v_isShared_595_ == 0)
{
lean_ctor_set(v___x_594_, 0, v___x_597_);
v___x_599_ = v___x_594_;
goto v_reusejp_598_;
}
else
{
lean_object* v_reuseFailAlloc_603_; 
v_reuseFailAlloc_603_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_603_, 0, v___x_597_);
lean_ctor_set(v_reuseFailAlloc_603_, 1, v_snd_592_);
v___x_599_ = v_reuseFailAlloc_603_;
goto v_reusejp_598_;
}
v_reusejp_598_:
{
lean_object* v___x_601_; 
if (v_isShared_590_ == 0)
{
lean_ctor_set(v___x_589_, 0, v___x_599_);
v___x_601_ = v___x_589_;
goto v_reusejp_600_;
}
else
{
lean_object* v_reuseFailAlloc_602_; 
v_reuseFailAlloc_602_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_602_, 0, v___x_599_);
v___x_601_ = v_reuseFailAlloc_602_;
goto v_reusejp_600_;
}
v_reusejp_600_:
{
return v___x_601_;
}
}
}
}
}
}
v___jp_606_:
{
lean_object* v___x_618_; lean_object* v___x_619_; lean_object* v___x_620_; 
v___x_618_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_618_, 0, v___y_612_);
v___x_619_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_619_, 0, v___y_614_);
v___x_620_ = lp_TensorEngine_TensorEngine_Rules_productDelta(v___x_618_, v___y_615_, v___x_619_, v___y_607_, v___y_613_, v___y_617_);
if (lean_obj_tag(v___x_620_) == 0)
{
lean_dec(v_terms_616_);
lean_dec(v___y_611_);
lean_dec(v___y_610_);
lean_dec(v___y_609_);
lean_dec(v___y_608_);
lean_dec_ref(v_op_560_);
return v___x_620_;
}
else
{
lean_object* v_a_621_; 
v_a_621_ = lean_ctor_get(v___x_620_, 0);
lean_inc(v_a_621_);
lean_dec_ref_known(v___x_620_, 1);
if (lean_obj_tag(v___y_610_) == 0)
{
lean_object* v_fst_622_; lean_object* v_snd_623_; lean_object* v___x_624_; 
v_fst_622_ = lean_ctor_get(v_a_621_, 0);
lean_inc(v_fst_622_);
v_snd_623_ = lean_ctor_get(v_a_621_, 1);
lean_inc(v_snd_623_);
lean_dec(v_a_621_);
v___x_624_ = lean_box(0);
v___y_577_ = v___y_609_;
v___y_578_ = v___y_608_;
v___y_579_ = v_snd_623_;
v___y_580_ = v_fst_622_;
v___y_581_ = v___y_611_;
v___y_582_ = v_terms_616_;
v___y_583_ = v___x_624_;
goto v___jp_576_;
}
else
{
lean_object* v_fst_625_; lean_object* v_snd_626_; lean_object* v___x_628_; uint8_t v_isShared_629_; uint8_t v_isSharedCheck_635_; 
v_fst_625_ = lean_ctor_get(v_a_621_, 0);
v_snd_626_ = lean_ctor_get(v_a_621_, 1);
v_isSharedCheck_635_ = !lean_is_exclusive(v_a_621_);
if (v_isSharedCheck_635_ == 0)
{
v___x_628_ = v_a_621_;
v_isShared_629_ = v_isSharedCheck_635_;
goto v_resetjp_627_;
}
else
{
lean_inc(v_snd_626_);
lean_inc(v_fst_625_);
lean_dec(v_a_621_);
v___x_628_ = lean_box(0);
v_isShared_629_ = v_isSharedCheck_635_;
goto v_resetjp_627_;
}
v_resetjp_627_:
{
lean_object* v_val_630_; lean_object* v___x_631_; lean_object* v___x_633_; 
v_val_630_ = lean_ctor_get(v___y_610_, 0);
lean_inc(v_val_630_);
lean_dec_ref_known(v___y_610_, 1);
v___x_631_ = lean_box(0);
if (v_isShared_629_ == 0)
{
lean_ctor_set_tag(v___x_628_, 1);
lean_ctor_set(v___x_628_, 1, v___x_631_);
lean_ctor_set(v___x_628_, 0, v_val_630_);
v___x_633_ = v___x_628_;
goto v_reusejp_632_;
}
else
{
lean_object* v_reuseFailAlloc_634_; 
v_reuseFailAlloc_634_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_634_, 0, v_val_630_);
lean_ctor_set(v_reuseFailAlloc_634_, 1, v___x_631_);
v___x_633_ = v_reuseFailAlloc_634_;
goto v_reusejp_632_;
}
v_reusejp_632_:
{
v___y_577_ = v___y_609_;
v___y_578_ = v___y_608_;
v___y_579_ = v_snd_626_;
v___y_580_ = v_fst_625_;
v___y_581_ = v___y_611_;
v___y_582_ = v_terms_616_;
v___y_583_ = v___x_633_;
goto v___jp_576_;
}
}
}
}
}
v___jp_636_:
{
lean_object* v___x_646_; 
v___x_646_ = lp_TensorEngine_TensorEngine_Rules_hyperMixed(v_op_560_, v___y_638_, v___y_645_, v___y_643_, v___y_637_, v___y_642_);
lean_dec(v___y_643_);
lean_dec(v___y_645_);
if (lean_obj_tag(v___x_646_) == 0)
{
lean_dec(v___y_644_);
lean_dec(v___y_641_);
lean_dec(v___y_640_);
lean_dec(v___y_639_);
return v___x_646_;
}
else
{
lean_object* v_a_647_; lean_object* v_fst_648_; lean_object* v_snd_649_; lean_object* v___x_650_; lean_object* v_a_651_; lean_object* v___x_653_; uint8_t v_isShared_654_; uint8_t v_isSharedCheck_669_; 
v_a_647_ = lean_ctor_get(v___x_646_, 0);
lean_inc(v_a_647_);
lean_dec_ref_known(v___x_646_, 1);
v_fst_648_ = lean_ctor_get(v_a_647_, 0);
lean_inc(v_fst_648_);
v_snd_649_ = lean_ctor_get(v_a_647_, 1);
lean_inc(v_snd_649_);
lean_dec(v_a_647_);
v___x_650_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__1___redArg(v_fst_648_, v___y_639_, v___y_644_, v_snd_649_);
lean_dec(v___y_639_);
v_a_651_ = lean_ctor_get(v___x_650_, 0);
v_isSharedCheck_669_ = !lean_is_exclusive(v___x_650_);
if (v_isSharedCheck_669_ == 0)
{
v___x_653_ = v___x_650_;
v_isShared_654_ = v_isSharedCheck_669_;
goto v_resetjp_652_;
}
else
{
lean_inc(v_a_651_);
lean_dec(v___x_650_);
v___x_653_ = lean_box(0);
v_isShared_654_ = v_isSharedCheck_669_;
goto v_resetjp_652_;
}
v_resetjp_652_:
{
lean_object* v_fst_655_; lean_object* v_snd_656_; lean_object* v___x_658_; uint8_t v_isShared_659_; uint8_t v_isSharedCheck_668_; 
v_fst_655_ = lean_ctor_get(v_a_651_, 0);
v_snd_656_ = lean_ctor_get(v_a_651_, 1);
v_isSharedCheck_668_ = !lean_is_exclusive(v_a_651_);
if (v_isSharedCheck_668_ == 0)
{
v___x_658_ = v_a_651_;
v_isShared_659_ = v_isSharedCheck_668_;
goto v_resetjp_657_;
}
else
{
lean_inc(v_snd_656_);
lean_inc(v_fst_655_);
lean_dec(v_a_651_);
v___x_658_ = lean_box(0);
v_isShared_659_ = v_isSharedCheck_668_;
goto v_resetjp_657_;
}
v_resetjp_657_:
{
lean_object* v___x_660_; lean_object* v___x_661_; lean_object* v___x_663_; 
v___x_660_ = l_List_appendTR___redArg(v___y_641_, v___y_640_);
v___x_661_ = l_List_appendTR___redArg(v___x_660_, v_fst_655_);
if (v_isShared_659_ == 0)
{
lean_ctor_set(v___x_658_, 0, v___x_661_);
v___x_663_ = v___x_658_;
goto v_reusejp_662_;
}
else
{
lean_object* v_reuseFailAlloc_667_; 
v_reuseFailAlloc_667_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_667_, 0, v___x_661_);
lean_ctor_set(v_reuseFailAlloc_667_, 1, v_snd_656_);
v___x_663_ = v_reuseFailAlloc_667_;
goto v_reusejp_662_;
}
v_reusejp_662_:
{
lean_object* v___x_665_; 
if (v_isShared_654_ == 0)
{
lean_ctor_set(v___x_653_, 0, v___x_663_);
v___x_665_ = v___x_653_;
goto v_reusejp_664_;
}
else
{
lean_object* v_reuseFailAlloc_666_; 
v_reuseFailAlloc_666_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_666_, 0, v___x_663_);
v___x_665_ = v_reuseFailAlloc_666_;
goto v_reusejp_664_;
}
v_reusejp_664_:
{
return v___x_665_;
}
}
}
}
}
}
v___jp_670_:
{
lean_object* v___x_675_; lean_object* v___x_676_; lean_object* v___x_677_; lean_object* v___x_678_; 
v___x_675_ = l_List_appendTR___redArg(v___y_671_, v___y_672_);
v___x_676_ = l_List_appendTR___redArg(v___x_675_, v_grown_673_);
v___x_677_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_677_, 0, v___x_676_);
lean_ctor_set(v___x_677_, 1, v___y_674_);
v___x_678_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_678_, 0, v___x_677_);
return v___x_678_;
}
v___jp_679_:
{
lean_object* v___x_682_; lean_object* v___x_683_; lean_object* v___x_684_; lean_object* v___x_685_; lean_object* v___x_686_; 
v___x_682_ = lean_box(0);
v___x_683_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_683_, 0, v___y_681_);
lean_ctor_set(v___x_683_, 1, v___x_682_);
v___x_684_ = lp_TensorEngine_TensorEngine_Rules_keep(v___x_683_);
v___x_685_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_685_, 0, v___x_684_);
lean_ctor_set(v___x_685_, 1, v___y_680_);
v___x_686_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_686_, 0, v___x_685_);
return v___x_686_;
}
v___jp_687_:
{
lean_object* v___x_691_; lean_object* v___x_692_; lean_object* v___x_693_; 
v___x_691_ = l_List_appendTR___redArg(v___y_688_, v_own_689_);
v___x_692_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_692_, 0, v___x_691_);
lean_ctor_set(v___x_692_, 1, v___y_690_);
v___x_693_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_693_, 0, v___x_692_);
return v___x_693_;
}
v___jp_707_:
{
if (v_erase_704_ == 0)
{
lean_dec(v___y_716_);
lean_dec(v___y_715_);
lean_dec(v___y_713_);
lean_dec(v___y_712_);
lean_dec(v___y_711_);
lean_dec(v___y_710_);
lean_dec(v___y_708_);
lean_dec(v_dxs_562_);
lean_dec_ref(v_op_560_);
v_terms_567_ = v_terms_717_;
v___y_568_ = v___y_718_;
goto v___jp_566_;
}
else
{
lean_object* v___x_719_; lean_object* v___x_720_; lean_object* v___x_721_; lean_object* v___x_722_; lean_object* v___x_723_; lean_object* v_a_724_; lean_object* v_fst_725_; lean_object* v_snd_726_; 
lean_inc_ref(v___y_714_);
v___x_719_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_719_, 0, v___y_714_);
lean_ctor_set(v___x_719_, 1, v___y_713_);
lean_inc(v___y_710_);
lean_inc_ref(v___y_709_);
v___x_720_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_720_, 0, v___y_709_);
lean_ctor_set(v___x_720_, 1, v___y_710_);
v___x_721_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_721_, 0, v___x_720_);
lean_ctor_set(v___x_721_, 1, v___y_716_);
v___x_722_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_722_, 0, v___x_719_);
lean_ctor_set(v___x_722_, 1, v___x_721_);
v___x_723_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__4___redArg(v_op_560_, v_dxs_562_, v___y_711_, v___y_708_, v___y_715_, v___y_710_, v___y_712_, v___x_722_, v_terms_717_, v___y_718_);
lean_dec_ref_known(v___x_722_, 2);
v_a_724_ = lean_ctor_get(v___x_723_, 0);
lean_inc(v_a_724_);
lean_dec_ref(v___x_723_);
v_fst_725_ = lean_ctor_get(v_a_724_, 0);
lean_inc(v_fst_725_);
v_snd_726_ = lean_ctor_get(v_a_724_, 1);
lean_inc(v_snd_726_);
lean_dec(v_a_724_);
v_terms_567_ = v_fst_725_;
v___y_568_ = v_snd_726_;
goto v___jp_566_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__0(lean_object* v_fst_2293_, lean_object* v_fst_2294_, lean_object* v_fst_2295_, lean_object* v_fst_2296_, lean_object* v_fst_2297_, lean_object* v_as_2298_, lean_object* v_as_x27_2299_, lean_object* v_b_2300_, lean_object* v_a_2301_, lean_object* v___y_2302_){
_start:
{
lean_object* v___x_2303_; 
v___x_2303_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__0___redArg(v_fst_2293_, v_fst_2294_, v_fst_2295_, v_fst_2296_, v_fst_2297_, v_as_x27_2299_, v_b_2300_, v___y_2302_);
return v___x_2303_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__0___boxed(lean_object* v_fst_2304_, lean_object* v_fst_2305_, lean_object* v_fst_2306_, lean_object* v_fst_2307_, lean_object* v_fst_2308_, lean_object* v_as_2309_, lean_object* v_as_x27_2310_, lean_object* v_b_2311_, lean_object* v_a_2312_, lean_object* v___y_2313_){
_start:
{
lean_object* v_res_2314_; 
v_res_2314_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__0(v_fst_2304_, v_fst_2305_, v_fst_2306_, v_fst_2307_, v_fst_2308_, v_as_2309_, v_as_x27_2310_, v_b_2311_, v_a_2312_, v___y_2313_);
lean_dec(v_as_x27_2310_);
lean_dec(v_as_2309_);
return v_res_2314_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__1(lean_object* v_fst_2315_, lean_object* v_as_2316_, lean_object* v_as_x27_2317_, lean_object* v_b_2318_, lean_object* v_a_2319_, lean_object* v___y_2320_){
_start:
{
lean_object* v___x_2321_; 
v___x_2321_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__1___redArg(v_fst_2315_, v_as_x27_2317_, v_b_2318_, v___y_2320_);
return v___x_2321_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__1___boxed(lean_object* v_fst_2322_, lean_object* v_as_2323_, lean_object* v_as_x27_2324_, lean_object* v_b_2325_, lean_object* v_a_2326_, lean_object* v___y_2327_){
_start:
{
lean_object* v_res_2328_; 
v_res_2328_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__1(v_fst_2322_, v_as_2323_, v_as_x27_2324_, v_b_2325_, v_a_2326_, v___y_2327_);
lean_dec(v_as_x27_2324_);
lean_dec(v_as_2323_);
return v_res_2328_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__3(lean_object* v_kind_2329_, lean_object* v_op_2330_, lean_object* v_dxs_2331_, lean_object* v___x_2332_, lean_object* v_as_2333_, lean_object* v_as_x27_2334_, lean_object* v_b_2335_, lean_object* v_a_2336_, lean_object* v___y_2337_){
_start:
{
lean_object* v___x_2338_; 
v___x_2338_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__3___redArg(v_kind_2329_, v_op_2330_, v_dxs_2331_, v___x_2332_, v_as_2333_, v_as_x27_2334_, v_b_2335_, v___y_2337_);
return v___x_2338_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__3___boxed(lean_object* v_kind_2339_, lean_object* v_op_2340_, lean_object* v_dxs_2341_, lean_object* v___x_2342_, lean_object* v_as_2343_, lean_object* v_as_x27_2344_, lean_object* v_b_2345_, lean_object* v_a_2346_, lean_object* v___y_2347_){
_start:
{
lean_object* v_res_2348_; 
v_res_2348_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__3(v_kind_2339_, v_op_2340_, v_dxs_2341_, v___x_2342_, v_as_2343_, v_as_x27_2344_, v_b_2345_, v_a_2346_, v___y_2347_);
lean_dec(v_as_x27_2344_);
lean_dec(v_as_2343_);
lean_dec_ref(v_kind_2339_);
return v_res_2348_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__4(lean_object* v_op_2349_, lean_object* v_dxs_2350_, lean_object* v_fst_2351_, lean_object* v_fst_2352_, lean_object* v___x_2353_, lean_object* v_fst_2354_, lean_object* v_fst_2355_, lean_object* v_as_2356_, lean_object* v_as_x27_2357_, lean_object* v_b_2358_, lean_object* v_a_2359_, lean_object* v___y_2360_){
_start:
{
lean_object* v___x_2361_; 
v___x_2361_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__4___redArg(v_op_2349_, v_dxs_2350_, v_fst_2351_, v_fst_2352_, v___x_2353_, v_fst_2354_, v_fst_2355_, v_as_x27_2357_, v_b_2358_, v___y_2360_);
return v___x_2361_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__4___boxed(lean_object* v_op_2362_, lean_object* v_dxs_2363_, lean_object* v_fst_2364_, lean_object* v_fst_2365_, lean_object* v___x_2366_, lean_object* v_fst_2367_, lean_object* v_fst_2368_, lean_object* v_as_2369_, lean_object* v_as_x27_2370_, lean_object* v_b_2371_, lean_object* v_a_2372_, lean_object* v___y_2373_){
_start:
{
lean_object* v_res_2374_; 
v_res_2374_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__4(v_op_2362_, v_dxs_2363_, v_fst_2364_, v_fst_2365_, v___x_2366_, v_fst_2367_, v_fst_2368_, v_as_2369_, v_as_x27_2370_, v_b_2371_, v_a_2372_, v___y_2373_);
lean_dec(v_as_x27_2370_);
lean_dec(v_as_2369_);
return v_res_2374_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__5(lean_object* v___x_2375_, lean_object* v_a_2376_, lean_object* v_fst_2377_, lean_object* v_fst_2378_, lean_object* v_xs_2379_, lean_object* v_as_2380_, lean_object* v_as_x27_2381_, lean_object* v_b_2382_, lean_object* v_a_2383_, lean_object* v___y_2384_){
_start:
{
lean_object* v___x_2385_; 
v___x_2385_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__5___redArg(v___x_2375_, v_a_2376_, v_fst_2377_, v_fst_2378_, v_xs_2379_, v_as_x27_2381_, v_b_2382_, v___y_2384_);
return v___x_2385_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__5___boxed(lean_object* v___x_2386_, lean_object* v_a_2387_, lean_object* v_fst_2388_, lean_object* v_fst_2389_, lean_object* v_xs_2390_, lean_object* v_as_2391_, lean_object* v_as_x27_2392_, lean_object* v_b_2393_, lean_object* v_a_2394_, lean_object* v___y_2395_){
_start:
{
lean_object* v_res_2396_; 
v_res_2396_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__5(v___x_2386_, v_a_2387_, v_fst_2388_, v_fst_2389_, v_xs_2390_, v_as_2391_, v_as_x27_2392_, v_b_2393_, v_a_2394_, v___y_2395_);
lean_dec(v_as_x27_2392_);
lean_dec(v_as_2391_);
lean_dec(v_xs_2390_);
return v_res_2396_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__7(lean_object* v_as_2397_, lean_object* v_as_x27_2398_, lean_object* v_b_2399_, lean_object* v_a_2400_, lean_object* v___y_2401_){
_start:
{
lean_object* v___x_2402_; 
v___x_2402_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__7___redArg(v_as_x27_2398_, v_b_2399_, v___y_2401_);
return v___x_2402_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__7___boxed(lean_object* v_as_2403_, lean_object* v_as_x27_2404_, lean_object* v_b_2405_, lean_object* v_a_2406_, lean_object* v___y_2407_){
_start:
{
lean_object* v_res_2408_; 
v_res_2408_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__7(v_as_2403_, v_as_x27_2404_, v_b_2405_, v_a_2406_, v___y_2407_);
lean_dec(v_as_x27_2404_);
lean_dec(v_as_2403_);
return v_res_2408_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__8(lean_object* v___x_2409_, lean_object* v_as_2410_, lean_object* v_as_x27_2411_, lean_object* v_b_2412_, lean_object* v_a_2413_, lean_object* v___y_2414_){
_start:
{
lean_object* v___x_2415_; 
v___x_2415_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__8___redArg(v___x_2409_, v_as_x27_2411_, v_b_2412_, v___y_2414_);
return v___x_2415_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__8___boxed(lean_object* v___x_2416_, lean_object* v_as_2417_, lean_object* v_as_x27_2418_, lean_object* v_b_2419_, lean_object* v_a_2420_, lean_object* v___y_2421_){
_start:
{
lean_object* v_res_2422_; 
v_res_2422_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__8(v___x_2416_, v_as_2417_, v_as_x27_2418_, v_b_2419_, v_a_2420_, v___y_2421_);
lean_dec(v_as_x27_2418_);
lean_dec(v_as_2417_);
return v_res_2422_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__3_spec__3(lean_object* v_op_2423_, lean_object* v_dxs_2424_, lean_object* v_kind_2425_, lean_object* v___x_2426_, lean_object* v_as_2427_, lean_object* v_as_x27_2428_, lean_object* v_b_2429_, lean_object* v_a_2430_, lean_object* v___y_2431_){
_start:
{
lean_object* v___x_2432_; 
v___x_2432_ = lp_TensorEngine_List_forIn_x27_loop___at___00List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__3_spec__3___redArg(v_op_2423_, v_dxs_2424_, v_kind_2425_, v___x_2426_, v_as_x27_2428_, v_b_2429_, v___y_2431_);
return v___x_2432_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__3_spec__3___boxed(lean_object* v_op_2433_, lean_object* v_dxs_2434_, lean_object* v_kind_2435_, lean_object* v___x_2436_, lean_object* v_as_2437_, lean_object* v_as_x27_2438_, lean_object* v_b_2439_, lean_object* v_a_2440_, lean_object* v___y_2441_){
_start:
{
lean_object* v_res_2442_; 
v_res_2442_ = lp_TensorEngine_List_forIn_x27_loop___at___00List_forIn_x27_loop___at___00TensorEngine_Rules_delta_spec__3_spec__3(v_op_2433_, v_dxs_2434_, v_kind_2435_, v___x_2436_, v_as_2437_, v_as_x27_2438_, v_b_2439_, v_a_2440_, v___y_2441_);
lean_dec(v_as_x27_2438_);
lean_dec(v_as_2437_);
lean_dec_ref(v_kind_2435_);
return v_res_2442_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_deltaChannels_spec__1(lean_object* v_a_2443_, lean_object* v_a_2444_){
_start:
{
if (lean_obj_tag(v_a_2443_) == 0)
{
lean_object* v___x_2445_; 
v___x_2445_ = l_List_reverse___redArg(v_a_2444_);
return v___x_2445_;
}
else
{
lean_object* v_head_2446_; lean_object* v_tail_2447_; lean_object* v___x_2449_; uint8_t v_isShared_2450_; uint8_t v_isSharedCheck_2456_; 
v_head_2446_ = lean_ctor_get(v_a_2443_, 0);
v_tail_2447_ = lean_ctor_get(v_a_2443_, 1);
v_isSharedCheck_2456_ = !lean_is_exclusive(v_a_2443_);
if (v_isSharedCheck_2456_ == 0)
{
v___x_2449_ = v_a_2443_;
v_isShared_2450_ = v_isSharedCheck_2456_;
goto v_resetjp_2448_;
}
else
{
lean_inc(v_tail_2447_);
lean_inc(v_head_2446_);
lean_dec(v_a_2443_);
v___x_2449_ = lean_box(0);
v_isShared_2450_ = v_isSharedCheck_2456_;
goto v_resetjp_2448_;
}
v_resetjp_2448_:
{
lean_object* v_snd_2451_; lean_object* v___x_2453_; 
v_snd_2451_ = lean_ctor_get(v_head_2446_, 1);
lean_inc(v_snd_2451_);
lean_dec(v_head_2446_);
if (v_isShared_2450_ == 0)
{
lean_ctor_set(v___x_2449_, 1, v_a_2444_);
lean_ctor_set(v___x_2449_, 0, v_snd_2451_);
v___x_2453_ = v___x_2449_;
goto v_reusejp_2452_;
}
else
{
lean_object* v_reuseFailAlloc_2455_; 
v_reuseFailAlloc_2455_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2455_, 0, v_snd_2451_);
lean_ctor_set(v_reuseFailAlloc_2455_, 1, v_a_2444_);
v___x_2453_ = v_reuseFailAlloc_2455_;
goto v_reusejp_2452_;
}
v_reusejp_2452_:
{
v_a_2443_ = v_tail_2447_;
v_a_2444_ = v___x_2453_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_filterTR_loop___at___00TensorEngine_Rules_deltaChannels_spec__0(lean_object* v_c_2457_, lean_object* v_a_2458_, lean_object* v_a_2459_){
_start:
{
if (lean_obj_tag(v_a_2458_) == 0)
{
lean_object* v___x_2460_; 
v___x_2460_ = l_List_reverse___redArg(v_a_2459_);
return v___x_2460_;
}
else
{
lean_object* v_head_2461_; lean_object* v_tail_2462_; lean_object* v___x_2464_; uint8_t v_isShared_2465_; uint8_t v_isSharedCheck_2473_; 
v_head_2461_ = lean_ctor_get(v_a_2458_, 0);
v_tail_2462_ = lean_ctor_get(v_a_2458_, 1);
v_isSharedCheck_2473_ = !lean_is_exclusive(v_a_2458_);
if (v_isSharedCheck_2473_ == 0)
{
v___x_2464_ = v_a_2458_;
v_isShared_2465_ = v_isSharedCheck_2473_;
goto v_resetjp_2463_;
}
else
{
lean_inc(v_tail_2462_);
lean_inc(v_head_2461_);
lean_dec(v_a_2458_);
v___x_2464_ = lean_box(0);
v_isShared_2465_ = v_isSharedCheck_2473_;
goto v_resetjp_2463_;
}
v_resetjp_2463_:
{
lean_object* v_fst_2466_; uint8_t v___x_2467_; 
v_fst_2466_ = lean_ctor_get(v_head_2461_, 0);
v___x_2467_ = lean_string_dec_eq(v_fst_2466_, v_c_2457_);
if (v___x_2467_ == 0)
{
lean_del_object(v___x_2464_);
lean_dec(v_head_2461_);
v_a_2458_ = v_tail_2462_;
goto _start;
}
else
{
lean_object* v___x_2470_; 
if (v_isShared_2465_ == 0)
{
lean_ctor_set(v___x_2464_, 1, v_a_2459_);
v___x_2470_ = v___x_2464_;
goto v_reusejp_2469_;
}
else
{
lean_object* v_reuseFailAlloc_2472_; 
v_reuseFailAlloc_2472_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2472_, 0, v_head_2461_);
lean_ctor_set(v_reuseFailAlloc_2472_, 1, v_a_2459_);
v___x_2470_ = v_reuseFailAlloc_2472_;
goto v_reusejp_2469_;
}
v_reusejp_2469_:
{
v_a_2458_ = v_tail_2462_;
v_a_2459_ = v___x_2470_;
goto _start;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_filterTR_loop___at___00TensorEngine_Rules_deltaChannels_spec__0___boxed(lean_object* v_c_2474_, lean_object* v_a_2475_, lean_object* v_a_2476_){
_start:
{
lean_object* v_res_2477_; 
v_res_2477_ = lp_TensorEngine_List_filterTR_loop___at___00TensorEngine_Rules_deltaChannels_spec__0(v_c_2474_, v_a_2475_, v_a_2476_);
lean_dec_ref(v_c_2474_);
return v_res_2477_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_deltaChannels___lam__0(lean_object* v___x_2478_, lean_object* v_c_2479_){
_start:
{
lean_object* v___x_2480_; lean_object* v___x_2481_; lean_object* v___x_2482_; 
v___x_2480_ = lean_box(0);
v___x_2481_ = lp_TensorEngine_List_filterTR_loop___at___00TensorEngine_Rules_deltaChannels_spec__0(v_c_2479_, v___x_2478_, v___x_2480_);
v___x_2482_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_deltaChannels_spec__1(v___x_2481_, v___x_2480_);
return v___x_2482_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_deltaChannels___lam__0___boxed(lean_object* v___x_2483_, lean_object* v_c_2484_){
_start:
{
lean_object* v_res_2485_; 
v_res_2485_ = lp_TensorEngine_TensorEngine_Rules_deltaChannels___lam__0(v___x_2483_, v_c_2484_);
lean_dec_ref(v_c_2484_);
return v_res_2485_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_deltaChannels(lean_object* v_op_2489_, lean_object* v_xs_2490_, lean_object* v_dS_2491_, lean_object* v_dL_2492_, lean_object* v_dP_2493_, lean_object* v_p_2494_, lean_object* v_ctx_2495_, lean_object* v_a_2496_){
_start:
{
lean_object* v_emits_2497_; lean_object* v___x_2498_; lean_object* v___y_2500_; 
v_emits_2497_ = lean_ctor_get(v_a_2496_, 1);
v___x_2498_ = l_List_lengthTR___redArg(v_emits_2497_);
if (lean_obj_tag(v_p_2494_) == 0)
{
v___y_2500_ = v_p_2494_;
goto v___jp_2499_;
}
else
{
lean_object* v_val_2591_; lean_object* v_sigma_2592_; lean_object* v_grown_2593_; lean_object* v___x_2595_; uint8_t v_isShared_2596_; uint8_t v_isSharedCheck_2602_; 
v_val_2591_ = lean_ctor_get(v_p_2494_, 0);
lean_inc(v_val_2591_);
v_sigma_2592_ = lean_ctor_get(v_val_2591_, 0);
v_grown_2593_ = lean_ctor_get(v_val_2591_, 2);
v_isSharedCheck_2602_ = !lean_is_exclusive(v_val_2591_);
if (v_isSharedCheck_2602_ == 0)
{
lean_object* v_unused_2603_; 
v_unused_2603_ = lean_ctor_get(v_val_2591_, 1);
lean_dec(v_unused_2603_);
v___x_2595_ = v_val_2591_;
v_isShared_2596_ = v_isSharedCheck_2602_;
goto v_resetjp_2594_;
}
else
{
lean_inc(v_grown_2593_);
lean_inc(v_sigma_2592_);
lean_dec(v_val_2591_);
v___x_2595_ = lean_box(0);
v_isShared_2596_ = v_isSharedCheck_2602_;
goto v_resetjp_2594_;
}
v_resetjp_2594_:
{
lean_object* v___x_2597_; lean_object* v___x_2599_; 
v___x_2597_ = lean_box(0);
if (v_isShared_2596_ == 0)
{
lean_ctor_set(v___x_2595_, 1, v___x_2597_);
v___x_2599_ = v___x_2595_;
goto v_reusejp_2598_;
}
else
{
lean_object* v_reuseFailAlloc_2601_; 
v_reuseFailAlloc_2601_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v_reuseFailAlloc_2601_, 0, v_sigma_2592_);
lean_ctor_set(v_reuseFailAlloc_2601_, 1, v___x_2597_);
lean_ctor_set(v_reuseFailAlloc_2601_, 2, v_grown_2593_);
v___x_2599_ = v_reuseFailAlloc_2601_;
goto v_reusejp_2598_;
}
v_reusejp_2598_:
{
lean_object* v___x_2600_; 
v___x_2600_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_2600_, 0, v___x_2599_);
v___y_2500_ = v___x_2600_;
goto v___jp_2499_;
}
}
}
v___jp_2499_:
{
lean_object* v_assumptions_2501_; lean_object* v_factor_2502_; lean_object* v_exact_2503_; lean_object* v_deviationAxis_2504_; lean_object* v_deviation_2505_; lean_object* v___x_2507_; uint8_t v_isShared_2508_; uint8_t v_isSharedCheck_2589_; 
v_assumptions_2501_ = lean_ctor_get(v_ctx_2495_, 0);
v_factor_2502_ = lean_ctor_get(v_ctx_2495_, 2);
v_exact_2503_ = lean_ctor_get(v_ctx_2495_, 3);
v_deviationAxis_2504_ = lean_ctor_get(v_ctx_2495_, 4);
v_deviation_2505_ = lean_ctor_get(v_ctx_2495_, 5);
v_isSharedCheck_2589_ = !lean_is_exclusive(v_ctx_2495_);
if (v_isSharedCheck_2589_ == 0)
{
lean_object* v_unused_2590_; 
v_unused_2590_ = lean_ctor_get(v_ctx_2495_, 1);
lean_dec(v_unused_2590_);
v___x_2507_ = v_ctx_2495_;
v_isShared_2508_ = v_isSharedCheck_2589_;
goto v_resetjp_2506_;
}
else
{
lean_inc(v_deviation_2505_);
lean_inc(v_deviationAxis_2504_);
lean_inc(v_exact_2503_);
lean_inc(v_factor_2502_);
lean_inc(v_assumptions_2501_);
lean_dec(v_ctx_2495_);
v___x_2507_ = lean_box(0);
v_isShared_2508_ = v_isSharedCheck_2589_;
goto v_resetjp_2506_;
}
v_resetjp_2506_:
{
lean_object* v___x_2509_; lean_object* v___x_2511_; 
v___x_2509_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_deltaChannels___closed__0));
lean_inc(v_deviation_2505_);
lean_inc_ref(v_deviationAxis_2504_);
lean_inc(v_exact_2503_);
lean_inc(v_factor_2502_);
lean_inc_ref(v_assumptions_2501_);
if (v_isShared_2508_ == 0)
{
lean_ctor_set(v___x_2507_, 1, v___x_2509_);
v___x_2511_ = v___x_2507_;
goto v_reusejp_2510_;
}
else
{
lean_object* v_reuseFailAlloc_2588_; 
v_reuseFailAlloc_2588_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v_reuseFailAlloc_2588_, 0, v_assumptions_2501_);
lean_ctor_set(v_reuseFailAlloc_2588_, 1, v___x_2509_);
lean_ctor_set(v_reuseFailAlloc_2588_, 2, v_factor_2502_);
lean_ctor_set(v_reuseFailAlloc_2588_, 3, v_exact_2503_);
lean_ctor_set(v_reuseFailAlloc_2588_, 4, v_deviationAxis_2504_);
lean_ctor_set(v_reuseFailAlloc_2588_, 5, v_deviation_2505_);
v___x_2511_ = v_reuseFailAlloc_2588_;
goto v_reusejp_2510_;
}
v_reusejp_2510_:
{
lean_object* v___x_2512_; 
lean_inc(v_xs_2490_);
lean_inc_ref(v_op_2489_);
v___x_2512_ = lp_TensorEngine_TensorEngine_Rules_delta(v_op_2489_, v_xs_2490_, v_dS_2491_, v_p_2494_, v___x_2511_, v_a_2496_);
if (lean_obj_tag(v___x_2512_) == 0)
{
lean_object* v_a_2513_; lean_object* v___x_2515_; uint8_t v_isShared_2516_; uint8_t v_isSharedCheck_2520_; 
lean_dec(v_deviation_2505_);
lean_dec_ref(v_deviationAxis_2504_);
lean_dec(v_exact_2503_);
lean_dec(v_factor_2502_);
lean_dec_ref(v_assumptions_2501_);
lean_dec(v___y_2500_);
lean_dec(v___x_2498_);
lean_dec(v_dP_2493_);
lean_dec(v_dL_2492_);
lean_dec(v_xs_2490_);
lean_dec_ref(v_op_2489_);
v_a_2513_ = lean_ctor_get(v___x_2512_, 0);
v_isSharedCheck_2520_ = !lean_is_exclusive(v___x_2512_);
if (v_isSharedCheck_2520_ == 0)
{
v___x_2515_ = v___x_2512_;
v_isShared_2516_ = v_isSharedCheck_2520_;
goto v_resetjp_2514_;
}
else
{
lean_inc(v_a_2513_);
lean_dec(v___x_2512_);
v___x_2515_ = lean_box(0);
v_isShared_2516_ = v_isSharedCheck_2520_;
goto v_resetjp_2514_;
}
v_resetjp_2514_:
{
lean_object* v___x_2518_; 
if (v_isShared_2516_ == 0)
{
v___x_2518_ = v___x_2515_;
goto v_reusejp_2517_;
}
else
{
lean_object* v_reuseFailAlloc_2519_; 
v_reuseFailAlloc_2519_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2519_, 0, v_a_2513_);
v___x_2518_ = v_reuseFailAlloc_2519_;
goto v_reusejp_2517_;
}
v_reusejp_2517_:
{
return v___x_2518_;
}
}
}
else
{
lean_object* v_a_2521_; lean_object* v_fst_2522_; lean_object* v_snd_2523_; lean_object* v___x_2525_; uint8_t v_isShared_2526_; uint8_t v_isSharedCheck_2587_; 
v_a_2521_ = lean_ctor_get(v___x_2512_, 0);
lean_inc(v_a_2521_);
lean_dec_ref_known(v___x_2512_, 1);
v_fst_2522_ = lean_ctor_get(v_a_2521_, 0);
v_snd_2523_ = lean_ctor_get(v_a_2521_, 1);
v_isSharedCheck_2587_ = !lean_is_exclusive(v_a_2521_);
if (v_isSharedCheck_2587_ == 0)
{
v___x_2525_ = v_a_2521_;
v_isShared_2526_ = v_isSharedCheck_2587_;
goto v_resetjp_2524_;
}
else
{
lean_inc(v_snd_2523_);
lean_inc(v_fst_2522_);
lean_dec(v_a_2521_);
v___x_2525_ = lean_box(0);
v_isShared_2526_ = v_isSharedCheck_2587_;
goto v_resetjp_2524_;
}
v_resetjp_2524_:
{
lean_object* v___x_2527_; lean_object* v___x_2528_; lean_object* v___x_2529_; 
v___x_2527_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_deltaChannels___closed__1));
lean_inc(v_deviation_2505_);
lean_inc_ref(v_deviationAxis_2504_);
lean_inc(v_exact_2503_);
lean_inc(v_factor_2502_);
lean_inc_ref(v_assumptions_2501_);
v___x_2528_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_2528_, 0, v_assumptions_2501_);
lean_ctor_set(v___x_2528_, 1, v___x_2527_);
lean_ctor_set(v___x_2528_, 2, v_factor_2502_);
lean_ctor_set(v___x_2528_, 3, v_exact_2503_);
lean_ctor_set(v___x_2528_, 4, v_deviationAxis_2504_);
lean_ctor_set(v___x_2528_, 5, v_deviation_2505_);
lean_inc(v___y_2500_);
lean_inc(v_xs_2490_);
lean_inc_ref(v_op_2489_);
v___x_2529_ = lp_TensorEngine_TensorEngine_Rules_delta(v_op_2489_, v_xs_2490_, v_dL_2492_, v___y_2500_, v___x_2528_, v_snd_2523_);
if (lean_obj_tag(v___x_2529_) == 0)
{
lean_object* v_a_2530_; lean_object* v___x_2532_; uint8_t v_isShared_2533_; uint8_t v_isSharedCheck_2537_; 
lean_del_object(v___x_2525_);
lean_dec(v_fst_2522_);
lean_dec(v_deviation_2505_);
lean_dec_ref(v_deviationAxis_2504_);
lean_dec(v_exact_2503_);
lean_dec(v_factor_2502_);
lean_dec_ref(v_assumptions_2501_);
lean_dec(v___y_2500_);
lean_dec(v___x_2498_);
lean_dec(v_dP_2493_);
lean_dec(v_xs_2490_);
lean_dec_ref(v_op_2489_);
v_a_2530_ = lean_ctor_get(v___x_2529_, 0);
v_isSharedCheck_2537_ = !lean_is_exclusive(v___x_2529_);
if (v_isSharedCheck_2537_ == 0)
{
v___x_2532_ = v___x_2529_;
v_isShared_2533_ = v_isSharedCheck_2537_;
goto v_resetjp_2531_;
}
else
{
lean_inc(v_a_2530_);
lean_dec(v___x_2529_);
v___x_2532_ = lean_box(0);
v_isShared_2533_ = v_isSharedCheck_2537_;
goto v_resetjp_2531_;
}
v_resetjp_2531_:
{
lean_object* v___x_2535_; 
if (v_isShared_2533_ == 0)
{
v___x_2535_ = v___x_2532_;
goto v_reusejp_2534_;
}
else
{
lean_object* v_reuseFailAlloc_2536_; 
v_reuseFailAlloc_2536_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2536_, 0, v_a_2530_);
v___x_2535_ = v_reuseFailAlloc_2536_;
goto v_reusejp_2534_;
}
v_reusejp_2534_:
{
return v___x_2535_;
}
}
}
else
{
lean_object* v_a_2538_; lean_object* v_fst_2539_; lean_object* v_snd_2540_; lean_object* v___x_2542_; uint8_t v_isShared_2543_; uint8_t v_isSharedCheck_2586_; 
v_a_2538_ = lean_ctor_get(v___x_2529_, 0);
lean_inc(v_a_2538_);
lean_dec_ref_known(v___x_2529_, 1);
v_fst_2539_ = lean_ctor_get(v_a_2538_, 0);
v_snd_2540_ = lean_ctor_get(v_a_2538_, 1);
v_isSharedCheck_2586_ = !lean_is_exclusive(v_a_2538_);
if (v_isSharedCheck_2586_ == 0)
{
v___x_2542_ = v_a_2538_;
v_isShared_2543_ = v_isSharedCheck_2586_;
goto v_resetjp_2541_;
}
else
{
lean_inc(v_snd_2540_);
lean_inc(v_fst_2539_);
lean_dec(v_a_2538_);
v___x_2542_ = lean_box(0);
v_isShared_2543_ = v_isSharedCheck_2586_;
goto v_resetjp_2541_;
}
v_resetjp_2541_:
{
lean_object* v___x_2544_; lean_object* v___x_2545_; lean_object* v___x_2546_; 
v___x_2544_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_deltaChannels___closed__2));
v___x_2545_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_2545_, 0, v_assumptions_2501_);
lean_ctor_set(v___x_2545_, 1, v___x_2544_);
lean_ctor_set(v___x_2545_, 2, v_factor_2502_);
lean_ctor_set(v___x_2545_, 3, v_exact_2503_);
lean_ctor_set(v___x_2545_, 4, v_deviationAxis_2504_);
lean_ctor_set(v___x_2545_, 5, v_deviation_2505_);
v___x_2546_ = lp_TensorEngine_TensorEngine_Rules_delta(v_op_2489_, v_xs_2490_, v_dP_2493_, v___y_2500_, v___x_2545_, v_snd_2540_);
if (lean_obj_tag(v___x_2546_) == 0)
{
lean_object* v_a_2547_; lean_object* v___x_2549_; uint8_t v_isShared_2550_; uint8_t v_isSharedCheck_2554_; 
lean_del_object(v___x_2542_);
lean_dec(v_fst_2539_);
lean_del_object(v___x_2525_);
lean_dec(v_fst_2522_);
lean_dec(v___x_2498_);
v_a_2547_ = lean_ctor_get(v___x_2546_, 0);
v_isSharedCheck_2554_ = !lean_is_exclusive(v___x_2546_);
if (v_isSharedCheck_2554_ == 0)
{
v___x_2549_ = v___x_2546_;
v_isShared_2550_ = v_isSharedCheck_2554_;
goto v_resetjp_2548_;
}
else
{
lean_inc(v_a_2547_);
lean_dec(v___x_2546_);
v___x_2549_ = lean_box(0);
v_isShared_2550_ = v_isSharedCheck_2554_;
goto v_resetjp_2548_;
}
v_resetjp_2548_:
{
lean_object* v___x_2552_; 
if (v_isShared_2550_ == 0)
{
v___x_2552_ = v___x_2549_;
goto v_reusejp_2551_;
}
else
{
lean_object* v_reuseFailAlloc_2553_; 
v_reuseFailAlloc_2553_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2553_, 0, v_a_2547_);
v___x_2552_ = v_reuseFailAlloc_2553_;
goto v_reusejp_2551_;
}
v_reusejp_2551_:
{
return v___x_2552_;
}
}
}
else
{
lean_object* v_a_2555_; lean_object* v___x_2557_; uint8_t v_isShared_2558_; uint8_t v_isSharedCheck_2585_; 
v_a_2555_ = lean_ctor_get(v___x_2546_, 0);
v_isSharedCheck_2585_ = !lean_is_exclusive(v___x_2546_);
if (v_isSharedCheck_2585_ == 0)
{
v___x_2557_ = v___x_2546_;
v_isShared_2558_ = v_isSharedCheck_2585_;
goto v_resetjp_2556_;
}
else
{
lean_inc(v_a_2555_);
lean_dec(v___x_2546_);
v___x_2557_ = lean_box(0);
v_isShared_2558_ = v_isSharedCheck_2585_;
goto v_resetjp_2556_;
}
v_resetjp_2556_:
{
lean_object* v_snd_2559_; lean_object* v_fst_2560_; lean_object* v___x_2562_; uint8_t v_isShared_2563_; uint8_t v_isSharedCheck_2584_; 
v_snd_2559_ = lean_ctor_get(v_a_2555_, 1);
v_fst_2560_ = lean_ctor_get(v_a_2555_, 0);
v_isSharedCheck_2584_ = !lean_is_exclusive(v_a_2555_);
if (v_isSharedCheck_2584_ == 0)
{
v___x_2562_ = v_a_2555_;
v_isShared_2563_ = v_isSharedCheck_2584_;
goto v_resetjp_2561_;
}
else
{
lean_inc(v_snd_2559_);
lean_inc(v_fst_2560_);
lean_dec(v_a_2555_);
v___x_2562_ = lean_box(0);
v_isShared_2563_ = v_isSharedCheck_2584_;
goto v_resetjp_2561_;
}
v_resetjp_2561_:
{
lean_object* v_emits_2564_; lean_object* v___x_2565_; lean_object* v___x_2566_; lean_object* v___x_2567_; lean_object* v___x_2568_; lean_object* v___x_2569_; lean_object* v___x_2570_; lean_object* v___x_2571_; lean_object* v___x_2573_; 
v_emits_2564_ = lean_ctor_get(v_snd_2559_, 1);
v___x_2565_ = l_List_drop___redArg(v___x_2498_, v_emits_2564_);
lean_inc_n(v___x_2565_, 2);
v___x_2566_ = lp_TensorEngine_TensorEngine_Rules_deltaChannels___lam__0(v___x_2565_, v___x_2509_);
v___x_2567_ = l_List_appendTR___redArg(v_fst_2522_, v___x_2566_);
v___x_2568_ = lp_TensorEngine_TensorEngine_Rules_deltaChannels___lam__0(v___x_2565_, v___x_2527_);
v___x_2569_ = l_List_appendTR___redArg(v_fst_2539_, v___x_2568_);
v___x_2570_ = lp_TensorEngine_TensorEngine_Rules_deltaChannels___lam__0(v___x_2565_, v___x_2544_);
v___x_2571_ = l_List_appendTR___redArg(v_fst_2560_, v___x_2570_);
if (v_isShared_2563_ == 0)
{
lean_ctor_set(v___x_2562_, 1, v___x_2571_);
lean_ctor_set(v___x_2562_, 0, v___x_2569_);
v___x_2573_ = v___x_2562_;
goto v_reusejp_2572_;
}
else
{
lean_object* v_reuseFailAlloc_2583_; 
v_reuseFailAlloc_2583_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2583_, 0, v___x_2569_);
lean_ctor_set(v_reuseFailAlloc_2583_, 1, v___x_2571_);
v___x_2573_ = v_reuseFailAlloc_2583_;
goto v_reusejp_2572_;
}
v_reusejp_2572_:
{
lean_object* v___x_2575_; 
if (v_isShared_2543_ == 0)
{
lean_ctor_set(v___x_2542_, 1, v___x_2573_);
lean_ctor_set(v___x_2542_, 0, v___x_2567_);
v___x_2575_ = v___x_2542_;
goto v_reusejp_2574_;
}
else
{
lean_object* v_reuseFailAlloc_2582_; 
v_reuseFailAlloc_2582_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2582_, 0, v___x_2567_);
lean_ctor_set(v_reuseFailAlloc_2582_, 1, v___x_2573_);
v___x_2575_ = v_reuseFailAlloc_2582_;
goto v_reusejp_2574_;
}
v_reusejp_2574_:
{
lean_object* v___x_2577_; 
if (v_isShared_2526_ == 0)
{
lean_ctor_set(v___x_2525_, 1, v_snd_2559_);
lean_ctor_set(v___x_2525_, 0, v___x_2575_);
v___x_2577_ = v___x_2525_;
goto v_reusejp_2576_;
}
else
{
lean_object* v_reuseFailAlloc_2581_; 
v_reuseFailAlloc_2581_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2581_, 0, v___x_2575_);
lean_ctor_set(v_reuseFailAlloc_2581_, 1, v_snd_2559_);
v___x_2577_ = v_reuseFailAlloc_2581_;
goto v_reusejp_2576_;
}
v_reusejp_2576_:
{
lean_object* v___x_2579_; 
if (v_isShared_2558_ == 0)
{
lean_ctor_set(v___x_2557_, 0, v___x_2577_);
v___x_2579_ = v___x_2557_;
goto v_reusejp_2578_;
}
else
{
lean_object* v_reuseFailAlloc_2580_; 
v_reuseFailAlloc_2580_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2580_, 0, v___x_2577_);
v___x_2579_ = v_reuseFailAlloc_2580_;
goto v_reusejp_2578_;
}
v_reusejp_2578_:
{
return v___x_2579_;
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
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_BlockSoftmaxDerivative(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_BlockSoftmaxWeights(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_DeltaRuleStateBound(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_DeltaRuleUnroll(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_DepthmixSpreadWeights(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_DepthmixUniformWeights(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_ColumnSubstochasticTransport(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_DropoutForward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_DropoutNoise(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_FixedSumAnnihilation(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_HyperStreamDeviation(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_RouteWeightChange(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_ShortconvWindow(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_SinkSoftmaxNormalisation(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_SinkhornStepDerivative(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Gen(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Rules_Delta(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Rules_Claims_BlockSoftmaxDerivative(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_BlockSoftmaxWeights(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_DeltaRuleStateBound(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_DeltaRuleUnroll(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_DepthmixSpreadWeights(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_DepthmixUniformWeights(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_ColumnSubstochasticTransport(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_DropoutForward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_DropoutNoise(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_FixedSumAnnihilation(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_HyperStreamDeviation(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_RouteWeightChange(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_ShortconvWindow(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_SinkSoftmaxNormalisation(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_SinkhornStepDerivative(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Gen(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
