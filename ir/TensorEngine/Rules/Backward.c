// Lean compiler output
// Module: TensorEngine.Rules.Backward
// Imports: public import Init public meta import Init public import TensorEngine.Rules.Claims.AttendBackwardProbs public import TensorEngine.Rules.Claims.AttendBackwardValues public import TensorEngine.Rules.Claims.BlockSoftmaxDerivative public import TensorEngine.Rules.Claims.BlockSoftmaxWeights public import TensorEngine.Rules.Claims.CoefficientGradient public import TensorEngine.Rules.Claims.ContractBackwardKeys public import TensorEngine.Rules.Claims.ContractBackwardQueries public import TensorEngine.Rules.Claims.DeltaRuleBackwardBeta public import TensorEngine.Rules.Claims.DeltaRuleBackwardDecay public import TensorEngine.Rules.Claims.DeltaRuleBackwardKey public import TensorEngine.Rules.Claims.DeltaRuleBackwardQuery public import TensorEngine.Rules.Claims.DeltaRuleBackwardValue public import TensorEngine.Rules.Claims.DepthmixUniformWeights public import TensorEngine.Rules.Claims.ColumnSubstochasticTransport public import TensorEngine.Rules.Claims.DropoutForward public import TensorEngine.Rules.Claims.RouteBackwardValues public import TensorEngine.Rules.Claims.RouteWeightChange public import TensorEngine.Rules.Claims.ShortconvWindow public import TensorEngine.Rules.Claims.SinkhornStepDerivative public import TensorEngine.Rules.Claims.SparseRms public import TensorEngine.Rules.Claims.WeightedSumCoherent public import TensorEngine.Rules.Claims.WeightedSumOrthogonal public import TensorEngine.Rules.Claims.WeightedSumVjp public import TensorEngine.Rules.Gen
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
lean_object* lp_TensorEngine_TensorEngine_Rules_Claim_exponent(lean_object*, lean_object*, lean_object*);
lean_object* lean_mk_empty_array_with_capacity(lean_object*);
lean_object* l___private_Init_Data_List_Impl_0__List_takeTR_go___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_maxList(lean_object*);
lean_object* l_List_appendTR___redArg(lean_object*, lean_object*);
uint8_t lean_string_dec_eq(lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__DECAY;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__VALUE;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__QUERY;
lean_object* l_Nat_cast___at___00Dyadic_toRat_spec__0(lean_object*);
lean_object* l_Rat_div(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_add(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_maxOf(lean_object*, lean_object*);
lean_object* l_List_reverse___redArg(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_sub(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_max(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_effectiveCount(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_need___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_nth___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_neg(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_smul(lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONTRACT__BACKWARD__KEYS;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONTRACT__BACKWARD__QUERIES;
lean_object* lp_TensorEngine_TensorEngine_Rules_alignedGain(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__VJP;
lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_productDelta_spec__0(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_backwardRules(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_RuleSet_runBackward(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lean_string_append(lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_COLUMN__SUBSTOCHASTIC__TRANSPORT;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_COEFFICIENT__GRADIENT;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__COHERENT;
lean_object* lp_TensorEngine_TensorEngine_Rules_slot___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_memoryGain(lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_SINKHORN__STEP__DERIVATIVE;
lean_object* lp_TensorEngine_TensorEngine_Rules_routeWeights(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ROUTE__BACKWARD__VALUES;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_SPARSE__RMS;
lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Rules_concat_spec__2(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_sumGains(lean_object*, lean_object*, lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ROUTE__WEIGHT__CHANGE;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_BLOCK__SOFTMAX__DERIVATIVE;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_SHORTCONV__WINDOW;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DEPTHMIX__UNIFORM__WEIGHTS;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_BLOCK__SOFTMAX__WEIGHTS;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DROPOUT__FORWARD;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ATTEND__BACKWARD__VALUES;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ATTEND__BACKWARD__PROBS;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_RESHAPE__FORWARD;
lean_object* lp_TensorEngine_TensorEngine_Rules_concat(lean_object*, lean_object*, lean_object*);
lean_object* l_List_zipWith___at___00List_zip_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_backward_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_backward___lam__0(lean_object*);
static const lean_string_object lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__3___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "x"};
static const lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__3___closed__0 = (const lean_object*)&lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__3___closed__0_value;
static const lean_string_object lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__3___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "active"};
static const lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__3___closed__1 = (const lean_object*)&lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__3___closed__1_value;
static const lean_string_object lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__3___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "total"};
static const lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__3___closed__2 = (const lean_object*)&lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__3___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_backward_spec__4(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_array_object lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_array_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 246}, .m_size = 0, .m_capacity = 0, .m_data = {}};
static const lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg___closed__0_value;
static const lean_string_object lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "q"};
static const lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg___closed__1 = (const lean_object*)&lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg___closed__1_value;
static const lean_string_object lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "k"};
static const lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg___closed__2 = (const lean_object*)&lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg___closed__2_value;
static const lean_string_object lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "v"};
static const lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg___closed__3 = (const lean_object*)&lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg___closed__3_value;
static const lean_string_object lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "beta"};
static const lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg___closed__4 = (const lean_object*)&lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg___closed__4_value;
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_backward_spec__8(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "factor"};
static const lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__0 = (const lean_object*)&lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__0_value;
static const lean_string_object lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "grad"};
static const lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__1 = (const lean_object*)&lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__1_value;
static const lean_string_object lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "count"};
static const lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__2 = (const lean_object*)&lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__2_value;
static const lean_string_object lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "mean"};
static const lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__3 = (const lean_object*)&lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__3_value;
static const lean_string_object lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "noise"};
static const lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__4 = (const lean_object*)&lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__4_value;
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__7(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_backward_spec__6(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__5___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "dscore"};
static const lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__5___closed__0 = (const lean_object*)&lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__5___closed__0_value;
static const lean_string_object lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__5___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "normalizer"};
static const lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__5___closed__1 = (const lean_object*)&lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__5___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__5(lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_backward___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__0;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "xs[1]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "xs[0]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__2_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_backward___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_backward___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__4;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "weight"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "training"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__6_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "aligned"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__7_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "concat"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__8_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "contract"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__9_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "attend"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__10_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "dropout"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__11_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "depth_stack"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__12_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "pool"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__13_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "depth_push"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__14_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "depth_read"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__15_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "mix"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__16 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__16_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "shortconv"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__17_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "sink_softmax"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__18_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "route"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__19 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__19_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "sinkhorn"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__20 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__20_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "delta_rule"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__21 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__21_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "hyper_residual"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__22 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__22_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 21, .m_capacity = 21, .m_length = 20, .m_data = "NotImplementedError "};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__23 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__23_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "stream"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__24 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__24_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "write"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__25 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__25_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "branch"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__26 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__26_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 19, .m_capacity = 19, .m_length = 18, .m_data = "attrs[stream_size]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__27 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__27_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__28_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "size"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__28 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__28_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 20, .m_capacity = 20, .m_length = 19, .m_data = "attrs[feature_size]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__29 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__29_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_backward___closed__30_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__0_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__30 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__30_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_backward___closed__31_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__30_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__31 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__31_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__32_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "independent"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__32 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__32_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__33_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "g"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__33 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__33_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__34_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "key_sum"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__34 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__34_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__35_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "value_sum"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__35 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__35_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "memory_sum"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__36 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__36_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__37_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "channel_sum"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__37 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__37_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__38_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 16, .m_capacity = 16, .m_length = 15, .m_data = "attrs[key_size]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__38 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__38_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__39_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 18, .m_capacity = 18, .m_length = 17, .m_data = "attrs[value_size]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__39 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__39_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__40_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "attrs[memory]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__40 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__40_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__41_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 17, .m_capacity = 17, .m_length = 16, .m_data = "attrs[rows].size"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__41 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__41_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__42_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "attrs[top]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__42 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__42_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__43_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "inputs[0].size"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__43 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__43_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__44_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "scale"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__44 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__44_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__45_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "top"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__45 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__45_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__46_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "over"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__46 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__46_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__47_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "attrs[keys]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__47 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__47_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__48_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "op.param"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__48 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__48_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__49_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 19, .m_capacity = 19, .m_length = 18, .m_data = "attrs[kernel].size"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__49 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__49_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__50_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "sigma"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__50 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__50_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__51_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "taps"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__51 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__51_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__52_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "grown taps"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__52 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__52_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__53_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "random taps"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__53 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__53_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__54_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 38, .m_capacity = 38, .m_length = 37, .m_data = "the mix gradient's summed coordinates"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__54 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__54_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__55_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 26, .m_capacity = 26, .m_length = 25, .m_data = "the depth stack's sources"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__55 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__55_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__56_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "sources"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__56 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__56_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__57_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 18, .m_capacity = 18, .m_length = 17, .m_data = "attrs[block].size"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__57 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__57_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__58_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "d_logits"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__58 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__58_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__59_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "ratio"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__59 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__59_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__60_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "inputs[1]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__60 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__60_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_backward___closed__61_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "inputs[0]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_backward___closed__61 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_backward___closed__61_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_backward(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_backward_spec__0(lean_object* v_a_1_, lean_object* v_a_2_){
_start:
{
if (lean_obj_tag(v_a_1_) == 0)
{
lean_object* v___x_3_; 
v___x_3_ = l_List_reverse___redArg(v_a_2_);
return v___x_3_;
}
else
{
lean_object* v_head_4_; lean_object* v_tail_5_; lean_object* v___x_7_; uint8_t v_isShared_8_; uint8_t v_isSharedCheck_14_; 
v_head_4_ = lean_ctor_get(v_a_1_, 0);
v_tail_5_ = lean_ctor_get(v_a_1_, 1);
v_isSharedCheck_14_ = !lean_is_exclusive(v_a_1_);
if (v_isSharedCheck_14_ == 0)
{
v___x_7_ = v_a_1_;
v_isShared_8_ = v_isSharedCheck_14_;
goto v_resetjp_6_;
}
else
{
lean_inc(v_tail_5_);
lean_inc(v_head_4_);
lean_dec(v_a_1_);
v___x_7_ = lean_box(0);
v_isShared_8_ = v_isSharedCheck_14_;
goto v_resetjp_6_;
}
v_resetjp_6_:
{
lean_object* v___x_9_; lean_object* v___x_11_; 
v___x_9_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_9_, 0, v_head_4_);
if (v_isShared_8_ == 0)
{
lean_ctor_set(v___x_7_, 1, v_a_2_);
lean_ctor_set(v___x_7_, 0, v___x_9_);
v___x_11_ = v___x_7_;
goto v_reusejp_10_;
}
else
{
lean_object* v_reuseFailAlloc_13_; 
v_reuseFailAlloc_13_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_13_, 0, v___x_9_);
lean_ctor_set(v_reuseFailAlloc_13_, 1, v_a_2_);
v___x_11_ = v_reuseFailAlloc_13_;
goto v_reusejp_10_;
}
v_reusejp_10_:
{
v_a_1_ = v_tail_5_;
v_a_2_ = v___x_11_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_backward___lam__0(lean_object* v_ts_15_){
_start:
{
lean_object* v___x_16_; lean_object* v___x_17_; 
v___x_16_ = lean_box(0);
v___x_17_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_backward_spec__0(v_ts_15_, v___x_16_);
return v___x_17_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__3(lean_object* v_fst_21_, lean_object* v_fst_22_, lean_object* v_x_23_, lean_object* v_x_24_, lean_object* v___y_25_){
_start:
{
if (lean_obj_tag(v_x_23_) == 0)
{
lean_object* v___x_26_; lean_object* v___x_27_; lean_object* v___x_28_; 
lean_dec(v_fst_22_);
lean_dec(v_fst_21_);
v___x_26_ = l_List_reverse___redArg(v_x_24_);
v___x_27_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_27_, 0, v___x_26_);
lean_ctor_set(v___x_27_, 1, v___y_25_);
v___x_28_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_28_, 0, v___x_27_);
return v___x_28_;
}
else
{
lean_object* v_head_29_; lean_object* v_tail_30_; lean_object* v___x_32_; uint8_t v_isShared_33_; uint8_t v_isSharedCheck_67_; 
v_head_29_ = lean_ctor_get(v_x_23_, 0);
v_tail_30_ = lean_ctor_get(v_x_23_, 1);
v_isSharedCheck_67_ = !lean_is_exclusive(v_x_23_);
if (v_isSharedCheck_67_ == 0)
{
v___x_32_ = v_x_23_;
v_isShared_33_ = v_isSharedCheck_67_;
goto v_resetjp_31_;
}
else
{
lean_inc(v_tail_30_);
lean_inc(v_head_29_);
lean_dec(v_x_23_);
v___x_32_ = lean_box(0);
v_isShared_33_ = v_isSharedCheck_67_;
goto v_resetjp_31_;
}
v_resetjp_31_:
{
lean_object* v___x_34_; lean_object* v___x_35_; lean_object* v___x_36_; lean_object* v___x_37_; lean_object* v___x_38_; lean_object* v___x_39_; lean_object* v___x_40_; lean_object* v___x_41_; lean_object* v___x_43_; 
v___x_34_ = lean_box(0);
v___x_35_ = lp_TensorEngine_TensorEngine_Rules_Claims_SPARSE__RMS;
v___x_36_ = ((lean_object*)(lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__3___closed__0));
v___x_37_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_37_, 0, v___x_36_);
lean_ctor_set(v___x_37_, 1, v_head_29_);
v___x_38_ = ((lean_object*)(lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__3___closed__1));
lean_inc(v_fst_21_);
v___x_39_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_39_, 0, v___x_38_);
lean_ctor_set(v___x_39_, 1, v_fst_21_);
v___x_40_ = ((lean_object*)(lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__3___closed__2));
lean_inc(v_fst_22_);
v___x_41_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_41_, 0, v___x_40_);
lean_ctor_set(v___x_41_, 1, v_fst_22_);
if (v_isShared_33_ == 0)
{
lean_ctor_set(v___x_32_, 1, v___x_34_);
lean_ctor_set(v___x_32_, 0, v___x_41_);
v___x_43_ = v___x_32_;
goto v_reusejp_42_;
}
else
{
lean_object* v_reuseFailAlloc_66_; 
v_reuseFailAlloc_66_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_66_, 0, v___x_41_);
lean_ctor_set(v_reuseFailAlloc_66_, 1, v___x_34_);
v___x_43_ = v_reuseFailAlloc_66_;
goto v_reusejp_42_;
}
v_reusejp_42_:
{
lean_object* v___x_44_; lean_object* v___x_45_; lean_object* v___x_46_; 
v___x_44_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_44_, 0, v___x_39_);
lean_ctor_set(v___x_44_, 1, v___x_43_);
v___x_45_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_45_, 0, v___x_37_);
lean_ctor_set(v___x_45_, 1, v___x_44_);
v___x_46_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_35_, v___x_45_, v___y_25_);
lean_dec_ref_known(v___x_45_, 2);
if (lean_obj_tag(v___x_46_) == 0)
{
lean_object* v_a_47_; lean_object* v___x_49_; uint8_t v_isShared_50_; uint8_t v_isSharedCheck_54_; 
lean_dec(v_tail_30_);
lean_dec(v_x_24_);
lean_dec(v_fst_22_);
lean_dec(v_fst_21_);
v_a_47_ = lean_ctor_get(v___x_46_, 0);
v_isSharedCheck_54_ = !lean_is_exclusive(v___x_46_);
if (v_isSharedCheck_54_ == 0)
{
v___x_49_ = v___x_46_;
v_isShared_50_ = v_isSharedCheck_54_;
goto v_resetjp_48_;
}
else
{
lean_inc(v_a_47_);
lean_dec(v___x_46_);
v___x_49_ = lean_box(0);
v_isShared_50_ = v_isSharedCheck_54_;
goto v_resetjp_48_;
}
v_resetjp_48_:
{
lean_object* v___x_52_; 
if (v_isShared_50_ == 0)
{
v___x_52_ = v___x_49_;
goto v_reusejp_51_;
}
else
{
lean_object* v_reuseFailAlloc_53_; 
v_reuseFailAlloc_53_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_53_, 0, v_a_47_);
v___x_52_ = v_reuseFailAlloc_53_;
goto v_reusejp_51_;
}
v_reusejp_51_:
{
return v___x_52_;
}
}
}
else
{
lean_object* v_a_55_; lean_object* v_fst_56_; lean_object* v_snd_57_; lean_object* v___x_59_; uint8_t v_isShared_60_; uint8_t v_isSharedCheck_65_; 
v_a_55_ = lean_ctor_get(v___x_46_, 0);
lean_inc(v_a_55_);
lean_dec_ref_known(v___x_46_, 1);
v_fst_56_ = lean_ctor_get(v_a_55_, 0);
v_snd_57_ = lean_ctor_get(v_a_55_, 1);
v_isSharedCheck_65_ = !lean_is_exclusive(v_a_55_);
if (v_isSharedCheck_65_ == 0)
{
v___x_59_ = v_a_55_;
v_isShared_60_ = v_isSharedCheck_65_;
goto v_resetjp_58_;
}
else
{
lean_inc(v_snd_57_);
lean_inc(v_fst_56_);
lean_dec(v_a_55_);
v___x_59_ = lean_box(0);
v_isShared_60_ = v_isSharedCheck_65_;
goto v_resetjp_58_;
}
v_resetjp_58_:
{
lean_object* v___x_62_; 
if (v_isShared_60_ == 0)
{
lean_ctor_set_tag(v___x_59_, 1);
lean_ctor_set(v___x_59_, 1, v_x_24_);
v___x_62_ = v___x_59_;
goto v_reusejp_61_;
}
else
{
lean_object* v_reuseFailAlloc_64_; 
v_reuseFailAlloc_64_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_64_, 0, v_fst_56_);
lean_ctor_set(v_reuseFailAlloc_64_, 1, v_x_24_);
v___x_62_ = v_reuseFailAlloc_64_;
goto v_reusejp_61_;
}
v_reusejp_61_:
{
v_x_23_ = v_tail_30_;
v_x_24_ = v___x_62_;
v___y_25_ = v_snd_57_;
goto _start;
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_backward_spec__4(lean_object* v_fst_68_, lean_object* v_g_69_, lean_object* v_fst_70_, lean_object* v_a_71_, lean_object* v_a_72_){
_start:
{
if (lean_obj_tag(v_a_71_) == 0)
{
lean_object* v___x_73_; 
lean_dec(v_fst_70_);
lean_dec(v_g_69_);
lean_dec(v_fst_68_);
v___x_73_ = l_List_reverse___redArg(v_a_72_);
return v___x_73_;
}
else
{
lean_object* v_head_74_; lean_object* v_tail_75_; lean_object* v___x_77_; uint8_t v_isShared_78_; uint8_t v_isSharedCheck_86_; 
v_head_74_ = lean_ctor_get(v_a_71_, 0);
v_tail_75_ = lean_ctor_get(v_a_71_, 1);
v_isSharedCheck_86_ = !lean_is_exclusive(v_a_71_);
if (v_isSharedCheck_86_ == 0)
{
v___x_77_ = v_a_71_;
v_isShared_78_ = v_isSharedCheck_86_;
goto v_resetjp_76_;
}
else
{
lean_inc(v_tail_75_);
lean_inc(v_head_74_);
lean_dec(v_a_71_);
v___x_77_ = lean_box(0);
v_isShared_78_ = v_isSharedCheck_86_;
goto v_resetjp_76_;
}
v_resetjp_76_:
{
lean_object* v___x_79_; lean_object* v___x_80_; lean_object* v___x_81_; lean_object* v___x_83_; 
lean_inc(v_g_69_);
lean_inc(v_fst_68_);
v___x_79_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_fst_68_, v_g_69_);
lean_inc(v_fst_70_);
v___x_80_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v___x_79_, v_fst_70_);
v___x_81_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v___x_80_, v_head_74_);
if (v_isShared_78_ == 0)
{
lean_ctor_set(v___x_77_, 1, v_a_72_);
lean_ctor_set(v___x_77_, 0, v___x_81_);
v___x_83_ = v___x_77_;
goto v_reusejp_82_;
}
else
{
lean_object* v_reuseFailAlloc_85_; 
v_reuseFailAlloc_85_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_85_, 0, v___x_81_);
lean_ctor_set(v_reuseFailAlloc_85_, 1, v_a_72_);
v___x_83_ = v_reuseFailAlloc_85_;
goto v_reusejp_82_;
}
v_reusejp_82_:
{
v_a_71_ = v_tail_75_;
v_a_72_ = v___x_83_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg(lean_object* v___x_93_, lean_object* v___y_94_, lean_object* v_as_x27_95_, lean_object* v_b_96_, lean_object* v___y_97_){
_start:
{
if (lean_obj_tag(v_as_x27_95_) == 0)
{
lean_object* v___x_98_; lean_object* v___x_99_; 
lean_dec(v___y_94_);
v___x_98_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_98_, 0, v_b_96_);
lean_ctor_set(v___x_98_, 1, v___y_97_);
v___x_99_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_99_, 0, v___x_98_);
return v___x_99_;
}
else
{
lean_object* v_head_100_; lean_object* v_tail_101_; lean_object* v___x_102_; lean_object* v___y_104_; lean_object* v___x_129_; uint8_t v___x_130_; 
v_head_100_ = lean_ctor_get(v_as_x27_95_, 0);
v_tail_101_ = lean_ctor_get(v_as_x27_95_, 1);
v___x_102_ = lean_box(0);
v___x_129_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg___closed__1));
v___x_130_ = lean_string_dec_eq(v_head_100_, v___x_129_);
if (v___x_130_ == 0)
{
lean_object* v___x_131_; uint8_t v___x_132_; 
v___x_131_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg___closed__2));
v___x_132_ = lean_string_dec_eq(v_head_100_, v___x_131_);
if (v___x_132_ == 0)
{
lean_object* v___x_133_; uint8_t v___x_134_; 
v___x_133_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg___closed__3));
v___x_134_ = lean_string_dec_eq(v_head_100_, v___x_133_);
if (v___x_134_ == 0)
{
lean_object* v___x_135_; uint8_t v___x_136_; 
v___x_135_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg___closed__4));
v___x_136_ = lean_string_dec_eq(v_head_100_, v___x_135_);
if (v___x_136_ == 0)
{
lean_object* v___x_137_; 
v___x_137_ = lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__DECAY;
v___y_104_ = v___x_137_;
goto v___jp_103_;
}
else
{
lean_object* v___x_138_; 
v___x_138_ = lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__BETA;
v___y_104_ = v___x_138_;
goto v___jp_103_;
}
}
else
{
lean_object* v___x_139_; 
v___x_139_ = lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__VALUE;
v___y_104_ = v___x_139_;
goto v___jp_103_;
}
}
else
{
lean_object* v___x_140_; 
v___x_140_ = lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__KEY;
v___y_104_ = v___x_140_;
goto v___jp_103_;
}
}
else
{
lean_object* v___x_141_; 
v___x_141_ = lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__BACKWARD__QUERY;
v___y_104_ = v___x_141_;
goto v___jp_103_;
}
v___jp_103_:
{
lean_object* v___x_105_; 
lean_inc_ref(v___y_104_);
v___x_105_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___y_104_, v___x_93_, v___y_97_);
if (lean_obj_tag(v___x_105_) == 0)
{
lean_object* v_a_106_; lean_object* v___x_108_; uint8_t v_isShared_109_; uint8_t v_isSharedCheck_113_; 
lean_dec(v_b_96_);
lean_dec(v___y_94_);
v_a_106_ = lean_ctor_get(v___x_105_, 0);
v_isSharedCheck_113_ = !lean_is_exclusive(v___x_105_);
if (v_isSharedCheck_113_ == 0)
{
v___x_108_ = v___x_105_;
v_isShared_109_ = v_isSharedCheck_113_;
goto v_resetjp_107_;
}
else
{
lean_inc(v_a_106_);
lean_dec(v___x_105_);
v___x_108_ = lean_box(0);
v_isShared_109_ = v_isSharedCheck_113_;
goto v_resetjp_107_;
}
v_resetjp_107_:
{
lean_object* v___x_111_; 
if (v_isShared_109_ == 0)
{
v___x_111_ = v___x_108_;
goto v_reusejp_110_;
}
else
{
lean_object* v_reuseFailAlloc_112_; 
v_reuseFailAlloc_112_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_112_, 0, v_a_106_);
v___x_111_ = v_reuseFailAlloc_112_;
goto v_reusejp_110_;
}
v_reusejp_110_:
{
return v___x_111_;
}
}
}
else
{
lean_object* v_a_114_; lean_object* v_fst_115_; lean_object* v_snd_116_; lean_object* v___x_118_; uint8_t v_isShared_119_; uint8_t v_isSharedCheck_128_; 
v_a_114_ = lean_ctor_get(v___x_105_, 0);
lean_inc(v_a_114_);
lean_dec_ref_known(v___x_105_, 1);
v_fst_115_ = lean_ctor_get(v_a_114_, 0);
v_snd_116_ = lean_ctor_get(v_a_114_, 1);
v_isSharedCheck_128_ = !lean_is_exclusive(v_a_114_);
if (v_isSharedCheck_128_ == 0)
{
v___x_118_ = v_a_114_;
v_isShared_119_ = v_isSharedCheck_128_;
goto v_resetjp_117_;
}
else
{
lean_inc(v_snd_116_);
lean_inc(v_fst_115_);
lean_dec(v_a_114_);
v___x_118_ = lean_box(0);
v_isShared_119_ = v_isSharedCheck_128_;
goto v_resetjp_117_;
}
v_resetjp_117_:
{
lean_object* v___x_120_; lean_object* v___x_121_; lean_object* v___x_122_; lean_object* v___x_124_; 
v___x_120_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg___closed__0));
lean_inc(v___y_94_);
lean_inc(v_fst_115_);
v___x_121_ = l___private_Init_Data_List_Impl_0__List_takeTR_go___redArg(v_fst_115_, v_fst_115_, v___y_94_, v___x_120_);
lean_dec(v_fst_115_);
v___x_122_ = lp_TensorEngine_TensorEngine_Rules_Exp_maxList(v___x_121_);
if (v_isShared_119_ == 0)
{
lean_ctor_set_tag(v___x_118_, 1);
lean_ctor_set(v___x_118_, 1, v___x_102_);
lean_ctor_set(v___x_118_, 0, v___x_122_);
v___x_124_ = v___x_118_;
goto v_reusejp_123_;
}
else
{
lean_object* v_reuseFailAlloc_127_; 
v_reuseFailAlloc_127_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_127_, 0, v___x_122_);
lean_ctor_set(v_reuseFailAlloc_127_, 1, v___x_102_);
v___x_124_ = v_reuseFailAlloc_127_;
goto v_reusejp_123_;
}
v_reusejp_123_:
{
lean_object* v___x_125_; 
v___x_125_ = l_List_appendTR___redArg(v_b_96_, v___x_124_);
v_as_x27_95_ = v_tail_101_;
v_b_96_ = v___x_125_;
v___y_97_ = v_snd_116_;
goto _start;
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg___boxed(lean_object* v___x_142_, lean_object* v___y_143_, lean_object* v_as_x27_144_, lean_object* v_b_145_, lean_object* v___y_146_){
_start:
{
lean_object* v_res_147_; 
v_res_147_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg(v___x_142_, v___y_143_, v_as_x27_144_, v_b_145_, v___y_146_);
lean_dec(v_as_x27_144_);
lean_dec(v___x_142_);
return v_res_147_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_backward_spec__8(lean_object* v_fst_148_, lean_object* v_a_149_, lean_object* v_a_150_){
_start:
{
if (lean_obj_tag(v_a_149_) == 0)
{
lean_object* v___x_151_; 
lean_dec(v_fst_148_);
v___x_151_ = l_List_reverse___redArg(v_a_150_);
return v___x_151_;
}
else
{
lean_object* v_head_152_; lean_object* v_tail_153_; lean_object* v___x_155_; uint8_t v_isShared_156_; uint8_t v_isSharedCheck_166_; 
v_head_152_ = lean_ctor_get(v_a_149_, 0);
v_tail_153_ = lean_ctor_get(v_a_149_, 1);
v_isSharedCheck_166_ = !lean_is_exclusive(v_a_149_);
if (v_isSharedCheck_166_ == 0)
{
v___x_155_ = v_a_149_;
v_isShared_156_ = v_isSharedCheck_166_;
goto v_resetjp_154_;
}
else
{
lean_inc(v_tail_153_);
lean_inc(v_head_152_);
lean_dec(v_a_149_);
v___x_155_ = lean_box(0);
v_isShared_156_ = v_isSharedCheck_166_;
goto v_resetjp_154_;
}
v_resetjp_154_:
{
lean_object* v_fst_157_; lean_object* v_snd_158_; lean_object* v___x_159_; lean_object* v___x_160_; lean_object* v___x_161_; lean_object* v___x_163_; 
v_fst_157_ = lean_ctor_get(v_head_152_, 0);
lean_inc_n(v_fst_157_, 2);
v_snd_158_ = lean_ctor_get(v_head_152_, 1);
lean_inc(v_snd_158_);
lean_dec(v_head_152_);
v___x_159_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_fst_157_, v_snd_158_);
lean_inc(v_fst_148_);
v___x_160_ = lp_TensorEngine_TensorEngine_Rules_Exp_sub(v___x_159_, v_fst_148_);
v___x_161_ = lp_TensorEngine_TensorEngine_Rules_Exp_max(v_fst_157_, v___x_160_);
if (v_isShared_156_ == 0)
{
lean_ctor_set(v___x_155_, 1, v_a_150_);
lean_ctor_set(v___x_155_, 0, v___x_161_);
v___x_163_ = v___x_155_;
goto v_reusejp_162_;
}
else
{
lean_object* v_reuseFailAlloc_165_; 
v_reuseFailAlloc_165_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_165_, 0, v___x_161_);
lean_ctor_set(v_reuseFailAlloc_165_, 1, v_a_150_);
v___x_163_ = v_reuseFailAlloc_165_;
goto v_reusejp_162_;
}
v_reusejp_162_:
{
v_a_149_ = v_tail_153_;
v_a_150_ = v___x_163_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg(lean_object* v_g_172_, lean_object* v_fst_173_, lean_object* v___y_174_, lean_object* v___x_175_, lean_object* v_as_x27_176_, lean_object* v_b_177_, lean_object* v___y_178_){
_start:
{
if (lean_obj_tag(v_as_x27_176_) == 0)
{
lean_object* v___x_179_; lean_object* v___x_180_; 
lean_dec(v___x_175_);
lean_dec(v___y_174_);
lean_dec(v_fst_173_);
lean_dec(v_g_172_);
v___x_179_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_179_, 0, v_b_177_);
lean_ctor_set(v___x_179_, 1, v___y_178_);
v___x_180_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_180_, 0, v___x_179_);
return v___x_180_;
}
else
{
lean_object* v_head_181_; lean_object* v_tail_182_; lean_object* v_fst_183_; lean_object* v_snd_184_; lean_object* v___x_185_; lean_object* v___x_186_; lean_object* v___x_187_; lean_object* v___x_188_; lean_object* v___x_189_; lean_object* v___x_190_; lean_object* v___x_191_; lean_object* v___x_192_; lean_object* v___x_193_; lean_object* v___x_194_; lean_object* v___x_195_; lean_object* v___x_196_; lean_object* v___x_197_; lean_object* v___x_198_; lean_object* v___x_199_; lean_object* v___x_200_; lean_object* v___x_201_; lean_object* v___x_202_; 
v_head_181_ = lean_ctor_get(v_as_x27_176_, 0);
v_tail_182_ = lean_ctor_get(v_as_x27_176_, 1);
v_fst_183_ = lean_ctor_get(v_head_181_, 0);
v_snd_184_ = lean_ctor_get(v_head_181_, 1);
v___x_185_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__0));
v___x_186_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__1));
lean_inc(v_g_172_);
v___x_187_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_187_, 0, v___x_186_);
lean_ctor_set(v___x_187_, 1, v_g_172_);
lean_inc(v_fst_173_);
v___x_188_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_188_, 0, v___x_185_);
lean_ctor_set(v___x_188_, 1, v_fst_173_);
v___x_189_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__2));
lean_inc(v___y_174_);
v___x_190_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_190_, 0, v___x_189_);
lean_ctor_set(v___x_190_, 1, v___y_174_);
v___x_191_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__3));
lean_inc(v___x_175_);
lean_inc_n(v_snd_184_, 2);
v___x_192_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_snd_184_, v___x_175_);
v___x_193_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_193_, 0, v___x_191_);
lean_ctor_set(v___x_193_, 1, v___x_192_);
v___x_194_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__4));
v___x_195_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_195_, 0, v___x_194_);
lean_ctor_set(v___x_195_, 1, v_snd_184_);
v___x_196_ = lean_box(0);
v___x_197_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_197_, 0, v___x_195_);
lean_ctor_set(v___x_197_, 1, v___x_196_);
v___x_198_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_198_, 0, v___x_193_);
lean_ctor_set(v___x_198_, 1, v___x_197_);
v___x_199_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_199_, 0, v___x_190_);
lean_ctor_set(v___x_199_, 1, v___x_198_);
v___x_200_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_200_, 0, v___x_188_);
lean_ctor_set(v___x_200_, 1, v___x_199_);
v___x_201_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_201_, 0, v___x_187_);
lean_ctor_set(v___x_201_, 1, v___x_200_);
lean_inc(v_fst_183_);
v___x_202_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v_fst_183_, v___x_201_, v___y_178_);
lean_dec_ref_known(v___x_201_, 2);
if (lean_obj_tag(v___x_202_) == 0)
{
lean_object* v_a_203_; lean_object* v___x_205_; uint8_t v_isShared_206_; uint8_t v_isSharedCheck_210_; 
lean_dec(v_b_177_);
lean_dec(v___x_175_);
lean_dec(v___y_174_);
lean_dec(v_fst_173_);
lean_dec(v_g_172_);
v_a_203_ = lean_ctor_get(v___x_202_, 0);
v_isSharedCheck_210_ = !lean_is_exclusive(v___x_202_);
if (v_isSharedCheck_210_ == 0)
{
v___x_205_ = v___x_202_;
v_isShared_206_ = v_isSharedCheck_210_;
goto v_resetjp_204_;
}
else
{
lean_inc(v_a_203_);
lean_dec(v___x_202_);
v___x_205_ = lean_box(0);
v_isShared_206_ = v_isSharedCheck_210_;
goto v_resetjp_204_;
}
v_resetjp_204_:
{
lean_object* v___x_208_; 
if (v_isShared_206_ == 0)
{
v___x_208_ = v___x_205_;
goto v_reusejp_207_;
}
else
{
lean_object* v_reuseFailAlloc_209_; 
v_reuseFailAlloc_209_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_209_, 0, v_a_203_);
v___x_208_ = v_reuseFailAlloc_209_;
goto v_reusejp_207_;
}
v_reusejp_207_:
{
return v___x_208_;
}
}
}
else
{
lean_object* v_a_211_; lean_object* v_fst_212_; lean_object* v_snd_213_; lean_object* v___x_214_; 
v_a_211_ = lean_ctor_get(v___x_202_, 0);
lean_inc(v_a_211_);
lean_dec_ref_known(v___x_202_, 1);
v_fst_212_ = lean_ctor_get(v_a_211_, 0);
lean_inc(v_fst_212_);
v_snd_213_ = lean_ctor_get(v_a_211_, 1);
lean_inc(v_snd_213_);
lean_dec(v_a_211_);
v___x_214_ = lp_TensorEngine_TensorEngine_Rules_maxOf(v_fst_212_, v_snd_213_);
if (lean_obj_tag(v___x_214_) == 0)
{
lean_object* v_a_215_; lean_object* v___x_217_; uint8_t v_isShared_218_; uint8_t v_isSharedCheck_222_; 
lean_dec(v_b_177_);
lean_dec(v___x_175_);
lean_dec(v___y_174_);
lean_dec(v_fst_173_);
lean_dec(v_g_172_);
v_a_215_ = lean_ctor_get(v___x_214_, 0);
v_isSharedCheck_222_ = !lean_is_exclusive(v___x_214_);
if (v_isSharedCheck_222_ == 0)
{
v___x_217_ = v___x_214_;
v_isShared_218_ = v_isSharedCheck_222_;
goto v_resetjp_216_;
}
else
{
lean_inc(v_a_215_);
lean_dec(v___x_214_);
v___x_217_ = lean_box(0);
v_isShared_218_ = v_isSharedCheck_222_;
goto v_resetjp_216_;
}
v_resetjp_216_:
{
lean_object* v___x_220_; 
if (v_isShared_218_ == 0)
{
v___x_220_ = v___x_217_;
goto v_reusejp_219_;
}
else
{
lean_object* v_reuseFailAlloc_221_; 
v_reuseFailAlloc_221_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_221_, 0, v_a_215_);
v___x_220_ = v_reuseFailAlloc_221_;
goto v_reusejp_219_;
}
v_reusejp_219_:
{
return v___x_220_;
}
}
}
else
{
lean_object* v_a_223_; lean_object* v_fst_224_; lean_object* v_snd_225_; lean_object* v___x_227_; uint8_t v_isShared_228_; uint8_t v_isSharedCheck_235_; 
v_a_223_ = lean_ctor_get(v___x_214_, 0);
lean_inc(v_a_223_);
lean_dec_ref_known(v___x_214_, 1);
v_fst_224_ = lean_ctor_get(v_a_223_, 0);
v_snd_225_ = lean_ctor_get(v_a_223_, 1);
v_isSharedCheck_235_ = !lean_is_exclusive(v_a_223_);
if (v_isSharedCheck_235_ == 0)
{
v___x_227_ = v_a_223_;
v_isShared_228_ = v_isSharedCheck_235_;
goto v_resetjp_226_;
}
else
{
lean_inc(v_snd_225_);
lean_inc(v_fst_224_);
lean_dec(v_a_223_);
v___x_227_ = lean_box(0);
v_isShared_228_ = v_isSharedCheck_235_;
goto v_resetjp_226_;
}
v_resetjp_226_:
{
lean_object* v___x_229_; lean_object* v___x_231_; 
v___x_229_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_229_, 0, v_fst_224_);
if (v_isShared_228_ == 0)
{
lean_ctor_set_tag(v___x_227_, 1);
lean_ctor_set(v___x_227_, 1, v___x_196_);
lean_ctor_set(v___x_227_, 0, v___x_229_);
v___x_231_ = v___x_227_;
goto v_reusejp_230_;
}
else
{
lean_object* v_reuseFailAlloc_234_; 
v_reuseFailAlloc_234_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_234_, 0, v___x_229_);
lean_ctor_set(v_reuseFailAlloc_234_, 1, v___x_196_);
v___x_231_ = v_reuseFailAlloc_234_;
goto v_reusejp_230_;
}
v_reusejp_230_:
{
lean_object* v___x_232_; 
v___x_232_ = l_List_appendTR___redArg(v_b_177_, v___x_231_);
v_as_x27_176_ = v_tail_182_;
v_b_177_ = v___x_232_;
v___y_178_ = v_snd_225_;
goto _start;
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___boxed(lean_object* v_g_236_, lean_object* v_fst_237_, lean_object* v___y_238_, lean_object* v___x_239_, lean_object* v_as_x27_240_, lean_object* v_b_241_, lean_object* v___y_242_){
_start:
{
lean_object* v_res_243_; 
v_res_243_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg(v_g_236_, v_fst_237_, v___y_238_, v___x_239_, v_as_x27_240_, v_b_241_, v___y_242_);
lean_dec(v_as_x27_240_);
return v_res_243_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__7(lean_object* v_g_244_, lean_object* v_x_245_, lean_object* v_x_246_, lean_object* v___y_247_){
_start:
{
if (lean_obj_tag(v_x_245_) == 0)
{
lean_object* v___x_248_; lean_object* v___x_249_; lean_object* v___x_250_; 
lean_dec(v_g_244_);
v___x_248_ = l_List_reverse___redArg(v_x_246_);
v___x_249_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_249_, 0, v___x_248_);
lean_ctor_set(v___x_249_, 1, v___y_247_);
v___x_250_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_250_, 0, v___x_249_);
return v___x_250_;
}
else
{
lean_object* v_tail_251_; lean_object* v___x_253_; uint8_t v_isShared_254_; uint8_t v_isSharedCheck_286_; 
v_tail_251_ = lean_ctor_get(v_x_245_, 1);
v_isSharedCheck_286_ = !lean_is_exclusive(v_x_245_);
if (v_isSharedCheck_286_ == 0)
{
lean_object* v_unused_287_; 
v_unused_287_ = lean_ctor_get(v_x_245_, 0);
lean_dec(v_unused_287_);
v___x_253_ = v_x_245_;
v_isShared_254_ = v_isSharedCheck_286_;
goto v_resetjp_252_;
}
else
{
lean_inc(v_tail_251_);
lean_dec(v_x_245_);
v___x_253_ = lean_box(0);
v_isShared_254_ = v_isSharedCheck_286_;
goto v_resetjp_252_;
}
v_resetjp_252_:
{
lean_object* v___x_255_; lean_object* v___x_256_; lean_object* v___x_257_; lean_object* v___x_258_; lean_object* v___x_260_; 
v___x_255_ = lp_TensorEngine_TensorEngine_Rules_Claims_RESHAPE__FORWARD;
v___x_256_ = ((lean_object*)(lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__3___closed__0));
lean_inc(v_g_244_);
v___x_257_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_257_, 0, v___x_256_);
lean_ctor_set(v___x_257_, 1, v_g_244_);
v___x_258_ = lean_box(0);
if (v_isShared_254_ == 0)
{
lean_ctor_set(v___x_253_, 1, v___x_258_);
lean_ctor_set(v___x_253_, 0, v___x_257_);
v___x_260_ = v___x_253_;
goto v_reusejp_259_;
}
else
{
lean_object* v_reuseFailAlloc_285_; 
v_reuseFailAlloc_285_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_285_, 0, v___x_257_);
lean_ctor_set(v_reuseFailAlloc_285_, 1, v___x_258_);
v___x_260_ = v_reuseFailAlloc_285_;
goto v_reusejp_259_;
}
v_reusejp_259_:
{
lean_object* v___x_261_; 
v___x_261_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_255_, v___x_260_, v___y_247_);
lean_dec_ref(v___x_260_);
if (lean_obj_tag(v___x_261_) == 0)
{
lean_dec(v_tail_251_);
lean_dec(v_x_246_);
lean_dec(v_g_244_);
return v___x_261_;
}
else
{
lean_object* v_a_262_; lean_object* v_fst_263_; lean_object* v_snd_264_; lean_object* v___x_265_; 
v_a_262_ = lean_ctor_get(v___x_261_, 0);
lean_inc(v_a_262_);
lean_dec_ref_known(v___x_261_, 1);
v_fst_263_ = lean_ctor_get(v_a_262_, 0);
lean_inc(v_fst_263_);
v_snd_264_ = lean_ctor_get(v_a_262_, 1);
lean_inc(v_snd_264_);
lean_dec(v_a_262_);
v___x_265_ = lp_TensorEngine_TensorEngine_Rules_maxOf(v_fst_263_, v_snd_264_);
if (lean_obj_tag(v___x_265_) == 0)
{
lean_object* v_a_266_; lean_object* v___x_268_; uint8_t v_isShared_269_; uint8_t v_isSharedCheck_273_; 
lean_dec(v_tail_251_);
lean_dec(v_x_246_);
lean_dec(v_g_244_);
v_a_266_ = lean_ctor_get(v___x_265_, 0);
v_isSharedCheck_273_ = !lean_is_exclusive(v___x_265_);
if (v_isSharedCheck_273_ == 0)
{
v___x_268_ = v___x_265_;
v_isShared_269_ = v_isSharedCheck_273_;
goto v_resetjp_267_;
}
else
{
lean_inc(v_a_266_);
lean_dec(v___x_265_);
v___x_268_ = lean_box(0);
v_isShared_269_ = v_isSharedCheck_273_;
goto v_resetjp_267_;
}
v_resetjp_267_:
{
lean_object* v___x_271_; 
if (v_isShared_269_ == 0)
{
v___x_271_ = v___x_268_;
goto v_reusejp_270_;
}
else
{
lean_object* v_reuseFailAlloc_272_; 
v_reuseFailAlloc_272_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_272_, 0, v_a_266_);
v___x_271_ = v_reuseFailAlloc_272_;
goto v_reusejp_270_;
}
v_reusejp_270_:
{
return v___x_271_;
}
}
}
else
{
lean_object* v_a_274_; lean_object* v_fst_275_; lean_object* v_snd_276_; lean_object* v___x_278_; uint8_t v_isShared_279_; uint8_t v_isSharedCheck_284_; 
v_a_274_ = lean_ctor_get(v___x_265_, 0);
lean_inc(v_a_274_);
lean_dec_ref_known(v___x_265_, 1);
v_fst_275_ = lean_ctor_get(v_a_274_, 0);
v_snd_276_ = lean_ctor_get(v_a_274_, 1);
v_isSharedCheck_284_ = !lean_is_exclusive(v_a_274_);
if (v_isSharedCheck_284_ == 0)
{
v___x_278_ = v_a_274_;
v_isShared_279_ = v_isSharedCheck_284_;
goto v_resetjp_277_;
}
else
{
lean_inc(v_snd_276_);
lean_inc(v_fst_275_);
lean_dec(v_a_274_);
v___x_278_ = lean_box(0);
v_isShared_279_ = v_isSharedCheck_284_;
goto v_resetjp_277_;
}
v_resetjp_277_:
{
lean_object* v___x_281_; 
if (v_isShared_279_ == 0)
{
lean_ctor_set_tag(v___x_278_, 1);
lean_ctor_set(v___x_278_, 1, v_x_246_);
v___x_281_ = v___x_278_;
goto v_reusejp_280_;
}
else
{
lean_object* v_reuseFailAlloc_283_; 
v_reuseFailAlloc_283_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_283_, 0, v_fst_275_);
lean_ctor_set(v_reuseFailAlloc_283_, 1, v_x_246_);
v___x_281_ = v_reuseFailAlloc_283_;
goto v_reusejp_280_;
}
v_reusejp_280_:
{
v_x_245_ = v_tail_251_;
v_x_246_ = v___x_281_;
v___y_247_ = v_snd_276_;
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
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_backward_spec__6(lean_object* v_g_288_, lean_object* v_fst_289_, lean_object* v_a_290_, lean_object* v_a_291_){
_start:
{
if (lean_obj_tag(v_a_290_) == 0)
{
lean_object* v___x_292_; 
lean_dec(v_fst_289_);
lean_dec(v_g_288_);
v___x_292_ = l_List_reverse___redArg(v_a_291_);
return v___x_292_;
}
else
{
lean_object* v_tail_293_; lean_object* v___x_295_; uint8_t v_isShared_296_; uint8_t v_isSharedCheck_303_; 
v_tail_293_ = lean_ctor_get(v_a_290_, 1);
v_isSharedCheck_303_ = !lean_is_exclusive(v_a_290_);
if (v_isSharedCheck_303_ == 0)
{
lean_object* v_unused_304_; 
v_unused_304_ = lean_ctor_get(v_a_290_, 0);
lean_dec(v_unused_304_);
v___x_295_ = v_a_290_;
v_isShared_296_ = v_isSharedCheck_303_;
goto v_resetjp_294_;
}
else
{
lean_inc(v_tail_293_);
lean_dec(v_a_290_);
v___x_295_ = lean_box(0);
v_isShared_296_ = v_isSharedCheck_303_;
goto v_resetjp_294_;
}
v_resetjp_294_:
{
lean_object* v___x_297_; lean_object* v___x_298_; lean_object* v___x_300_; 
lean_inc(v_fst_289_);
lean_inc(v_g_288_);
v___x_297_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_g_288_, v_fst_289_);
v___x_298_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_298_, 0, v___x_297_);
if (v_isShared_296_ == 0)
{
lean_ctor_set(v___x_295_, 1, v_a_291_);
lean_ctor_set(v___x_295_, 0, v___x_298_);
v___x_300_ = v___x_295_;
goto v_reusejp_299_;
}
else
{
lean_object* v_reuseFailAlloc_302_; 
v_reuseFailAlloc_302_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_302_, 0, v___x_298_);
lean_ctor_set(v_reuseFailAlloc_302_, 1, v_a_291_);
v___x_300_ = v_reuseFailAlloc_302_;
goto v_reusejp_299_;
}
v_reusejp_299_:
{
v_a_290_ = v_tail_293_;
v_a_291_ = v___x_300_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__5(lean_object* v_val_307_, lean_object* v_x_308_, lean_object* v_x_309_, lean_object* v___y_310_){
_start:
{
if (lean_obj_tag(v_x_308_) == 0)
{
lean_object* v___x_311_; lean_object* v___x_312_; lean_object* v___x_313_; 
lean_dec(v_val_307_);
v___x_311_ = l_List_reverse___redArg(v_x_309_);
v___x_312_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_312_, 0, v___x_311_);
lean_ctor_set(v___x_312_, 1, v___y_310_);
v___x_313_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_313_, 0, v___x_312_);
return v___x_313_;
}
else
{
lean_object* v_head_314_; lean_object* v_tail_315_; lean_object* v___x_317_; uint8_t v_isShared_318_; uint8_t v_isSharedCheck_349_; 
v_head_314_ = lean_ctor_get(v_x_308_, 0);
v_tail_315_ = lean_ctor_get(v_x_308_, 1);
v_isSharedCheck_349_ = !lean_is_exclusive(v_x_308_);
if (v_isSharedCheck_349_ == 0)
{
v___x_317_ = v_x_308_;
v_isShared_318_ = v_isSharedCheck_349_;
goto v_resetjp_316_;
}
else
{
lean_inc(v_tail_315_);
lean_inc(v_head_314_);
lean_dec(v_x_308_);
v___x_317_ = lean_box(0);
v_isShared_318_ = v_isSharedCheck_349_;
goto v_resetjp_316_;
}
v_resetjp_316_:
{
lean_object* v___x_319_; lean_object* v___x_320_; lean_object* v___x_321_; lean_object* v___x_322_; lean_object* v___x_323_; lean_object* v___x_324_; lean_object* v___x_326_; 
v___x_319_ = lean_box(0);
v___x_320_ = lp_TensorEngine_TensorEngine_Rules_Claims_ROUTE__WEIGHT__CHANGE;
v___x_321_ = ((lean_object*)(lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__5___closed__0));
v___x_322_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_322_, 0, v___x_321_);
lean_ctor_set(v___x_322_, 1, v_head_314_);
v___x_323_ = ((lean_object*)(lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__5___closed__1));
lean_inc(v_val_307_);
v___x_324_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_324_, 0, v___x_323_);
lean_ctor_set(v___x_324_, 1, v_val_307_);
if (v_isShared_318_ == 0)
{
lean_ctor_set(v___x_317_, 1, v___x_319_);
lean_ctor_set(v___x_317_, 0, v___x_324_);
v___x_326_ = v___x_317_;
goto v_reusejp_325_;
}
else
{
lean_object* v_reuseFailAlloc_348_; 
v_reuseFailAlloc_348_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_348_, 0, v___x_324_);
lean_ctor_set(v_reuseFailAlloc_348_, 1, v___x_319_);
v___x_326_ = v_reuseFailAlloc_348_;
goto v_reusejp_325_;
}
v_reusejp_325_:
{
lean_object* v___x_327_; lean_object* v___x_328_; 
v___x_327_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_327_, 0, v___x_322_);
lean_ctor_set(v___x_327_, 1, v___x_326_);
v___x_328_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_320_, v___x_327_, v___y_310_);
lean_dec_ref_known(v___x_327_, 2);
if (lean_obj_tag(v___x_328_) == 0)
{
lean_object* v_a_329_; lean_object* v___x_331_; uint8_t v_isShared_332_; uint8_t v_isSharedCheck_336_; 
lean_dec(v_tail_315_);
lean_dec(v_x_309_);
lean_dec(v_val_307_);
v_a_329_ = lean_ctor_get(v___x_328_, 0);
v_isSharedCheck_336_ = !lean_is_exclusive(v___x_328_);
if (v_isSharedCheck_336_ == 0)
{
v___x_331_ = v___x_328_;
v_isShared_332_ = v_isSharedCheck_336_;
goto v_resetjp_330_;
}
else
{
lean_inc(v_a_329_);
lean_dec(v___x_328_);
v___x_331_ = lean_box(0);
v_isShared_332_ = v_isSharedCheck_336_;
goto v_resetjp_330_;
}
v_resetjp_330_:
{
lean_object* v___x_334_; 
if (v_isShared_332_ == 0)
{
v___x_334_ = v___x_331_;
goto v_reusejp_333_;
}
else
{
lean_object* v_reuseFailAlloc_335_; 
v_reuseFailAlloc_335_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_335_, 0, v_a_329_);
v___x_334_ = v_reuseFailAlloc_335_;
goto v_reusejp_333_;
}
v_reusejp_333_:
{
return v___x_334_;
}
}
}
else
{
lean_object* v_a_337_; lean_object* v_fst_338_; lean_object* v_snd_339_; lean_object* v___x_341_; uint8_t v_isShared_342_; uint8_t v_isSharedCheck_347_; 
v_a_337_ = lean_ctor_get(v___x_328_, 0);
lean_inc(v_a_337_);
lean_dec_ref_known(v___x_328_, 1);
v_fst_338_ = lean_ctor_get(v_a_337_, 0);
v_snd_339_ = lean_ctor_get(v_a_337_, 1);
v_isSharedCheck_347_ = !lean_is_exclusive(v_a_337_);
if (v_isSharedCheck_347_ == 0)
{
v___x_341_ = v_a_337_;
v_isShared_342_ = v_isSharedCheck_347_;
goto v_resetjp_340_;
}
else
{
lean_inc(v_snd_339_);
lean_inc(v_fst_338_);
lean_dec(v_a_337_);
v___x_341_ = lean_box(0);
v_isShared_342_ = v_isSharedCheck_347_;
goto v_resetjp_340_;
}
v_resetjp_340_:
{
lean_object* v___x_344_; 
if (v_isShared_342_ == 0)
{
lean_ctor_set_tag(v___x_341_, 1);
lean_ctor_set(v___x_341_, 1, v_x_309_);
v___x_344_ = v___x_341_;
goto v_reusejp_343_;
}
else
{
lean_object* v_reuseFailAlloc_346_; 
v_reuseFailAlloc_346_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_346_, 0, v_fst_338_);
lean_ctor_set(v_reuseFailAlloc_346_, 1, v_x_309_);
v___x_344_ = v_reuseFailAlloc_346_;
goto v_reusejp_343_;
}
v_reusejp_343_:
{
v_x_308_ = v_tail_315_;
v_x_309_ = v___x_344_;
v___y_310_ = v_snd_339_;
goto _start;
}
}
}
}
}
}
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_backward___closed__0(void){
_start:
{
lean_object* v___x_350_; lean_object* v___x_351_; 
v___x_350_ = lean_unsigned_to_nat(1u);
v___x_351_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_350_);
return v___x_351_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_backward___closed__3(void){
_start:
{
lean_object* v___x_354_; lean_object* v___x_355_; 
v___x_354_ = lean_unsigned_to_nat(2u);
v___x_355_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_354_);
return v___x_355_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_backward___closed__4(void){
_start:
{
lean_object* v___x_356_; lean_object* v___x_357_; lean_object* v___x_358_; 
v___x_356_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_backward___closed__3, &lp_TensorEngine_TensorEngine_Rules_backward___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_backward___closed__3);
v___x_357_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_backward___closed__0, &lp_TensorEngine_TensorEngine_Rules_backward___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_backward___closed__0);
v___x_358_ = l_Rat_div(v___x_357_, v___x_356_);
return v___x_358_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_backward(lean_object* v_op_420_, lean_object* v_xs_421_, lean_object* v_g_422_, lean_object* v_p_423_, lean_object* v_factor_424_, lean_object* v_a_425_, lean_object* v_a_426_){
_start:
{
lean_object* v___y_428_; lean_object* v___y_429_; lean_object* v_terms_519_; lean_object* v___y_520_; lean_object* v___y_527_; lean_object* v___y_528_; lean_object* v___y_529_; lean_object* v___y_530_; lean_object* v___y_531_; lean_object* v___y_532_; lean_object* v___y_533_; lean_object* v_kind_629_; lean_object* v_keys_630_; lean_object* v_top_631_; lean_object* v_rows_632_; lean_object* v_depth_633_; lean_object* v_block_634_; lean_object* v_summed_635_; lean_object* v_targets_636_; lean_object* v_kernel_637_; lean_object* v_inputSizes_638_; lean_object* v_outputSize_639_; lean_object* v_slots_640_; lean_object* v_keySize_641_; lean_object* v_valueSize_642_; lean_object* v_memory_643_; uint8_t v_erase_644_; uint8_t v_scalarDecay_645_; lean_object* v_streamSize_646_; lean_object* v_featureSize_647_; lean_object* v___y_649_; lean_object* v___y_650_; lean_object* v___y_651_; lean_object* v_gradientScale_654_; lean_object* v_valueIndependence_655_; lean_object* v___x_656_; 
v_kind_629_ = lean_ctor_get(v_op_420_, 0);
v_keys_630_ = lean_ctor_get(v_op_420_, 11);
v_top_631_ = lean_ctor_get(v_op_420_, 13);
v_rows_632_ = lean_ctor_get(v_op_420_, 14);
v_depth_633_ = lean_ctor_get(v_op_420_, 15);
v_block_634_ = lean_ctor_get(v_op_420_, 16);
v_summed_635_ = lean_ctor_get(v_op_420_, 17);
v_targets_636_ = lean_ctor_get(v_op_420_, 18);
v_kernel_637_ = lean_ctor_get(v_op_420_, 19);
v_inputSizes_638_ = lean_ctor_get(v_op_420_, 25);
v_outputSize_639_ = lean_ctor_get(v_op_420_, 26);
v_slots_640_ = lean_ctor_get(v_op_420_, 29);
v_keySize_641_ = lean_ctor_get(v_op_420_, 30);
v_valueSize_642_ = lean_ctor_get(v_op_420_, 31);
v_memory_643_ = lean_ctor_get(v_op_420_, 32);
v_erase_644_ = lean_ctor_get_uint8(v_op_420_, sizeof(void*)*37 + 6);
v_scalarDecay_645_ = lean_ctor_get_uint8(v_op_420_, sizeof(void*)*37 + 7);
v_streamSize_646_ = lean_ctor_get(v_op_420_, 33);
v_featureSize_647_ = lean_ctor_get(v_op_420_, 35);
v_gradientScale_654_ = lean_ctor_get(v_a_425_, 4);
v_valueIndependence_655_ = lean_ctor_get(v_a_425_, 5);
v___x_656_ = lp_TensorEngine_TensorEngine_Rules_Gen_backwardRules(v_kind_629_);
if (lean_obj_tag(v___x_656_) == 1)
{
lean_object* v_val_657_; lean_object* v___x_658_; 
v_val_657_ = lean_ctor_get(v___x_656_, 0);
lean_inc(v_val_657_);
lean_dec_ref_known(v___x_656_, 1);
v___x_658_ = lp_TensorEngine_TensorEngine_Rules_RuleSet_runBackward(v_val_657_, v_op_420_, v_xs_421_, v_g_422_, v_p_423_, v_factor_424_, v_a_425_, v_a_426_);
return v___x_658_;
}
else
{
lean_object* v___x_659_; uint8_t v_training_660_; lean_object* v___y_662_; lean_object* v___x_664_; uint8_t v___x_665_; 
lean_inc_ref(v_valueIndependence_655_);
lean_inc_ref(v_gradientScale_654_);
lean_dec(v___x_656_);
lean_dec_ref(v_a_425_);
v___x_659_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__6));
v_training_660_ = lean_string_dec_eq(v_gradientScale_654_, v___x_659_);
lean_dec_ref(v_gradientScale_654_);
v___x_664_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__8));
v___x_665_ = lean_string_dec_eq(v_kind_629_, v___x_664_);
if (v___x_665_ == 0)
{
lean_object* v___x_666_; uint8_t v___x_667_; 
v___x_666_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__9));
v___x_667_ = lean_string_dec_eq(v_kind_629_, v___x_666_);
if (v___x_667_ == 0)
{
lean_object* v___x_668_; uint8_t v___x_669_; 
v___x_668_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__10));
v___x_669_ = lean_string_dec_eq(v_kind_629_, v___x_668_);
if (v___x_669_ == 0)
{
lean_object* v___x_670_; uint8_t v___x_671_; 
lean_dec_ref(v_valueIndependence_655_);
v___x_670_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__11));
v___x_671_ = lean_string_dec_eq(v_kind_629_, v___x_670_);
if (v___x_671_ == 0)
{
lean_object* v___x_672_; uint8_t v___x_673_; 
v___x_672_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__12));
v___x_673_ = lean_string_dec_eq(v_kind_629_, v___x_672_);
if (v___x_673_ == 0)
{
lean_object* v___x_674_; uint8_t v___x_675_; 
v___x_674_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__13));
v___x_675_ = lean_string_dec_eq(v_kind_629_, v___x_674_);
if (v___x_675_ == 0)
{
lean_object* v___x_676_; uint8_t v___x_677_; 
v___x_676_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__14));
v___x_677_ = lean_string_dec_eq(v_kind_629_, v___x_676_);
if (v___x_677_ == 0)
{
lean_object* v___x_678_; uint8_t v___x_679_; 
v___x_678_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__15));
v___x_679_ = lean_string_dec_eq(v_kind_629_, v___x_678_);
if (v___x_679_ == 0)
{
lean_object* v___x_680_; uint8_t v___x_681_; 
v___x_680_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__16));
v___x_681_ = lean_string_dec_eq(v_kind_629_, v___x_680_);
if (v___x_681_ == 0)
{
lean_object* v___x_682_; uint8_t v___x_683_; 
v___x_682_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__17));
v___x_683_ = lean_string_dec_eq(v_kind_629_, v___x_682_);
if (v___x_683_ == 0)
{
lean_object* v___x_684_; uint8_t v___x_685_; 
lean_dec(v_p_423_);
v___x_684_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__18));
v___x_685_ = lean_string_dec_eq(v_kind_629_, v___x_684_);
if (v___x_685_ == 0)
{
lean_object* v___x_686_; uint8_t v___x_687_; 
v___x_686_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__19));
v___x_687_ = lean_string_dec_eq(v_kind_629_, v___x_686_);
if (v___x_687_ == 0)
{
lean_object* v___x_688_; uint8_t v___x_689_; 
lean_inc(v_memory_643_);
lean_inc(v_valueSize_642_);
lean_inc(v_keySize_641_);
lean_inc(v_slots_640_);
v___x_688_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__20));
v___x_689_ = lean_string_dec_eq(v_kind_629_, v___x_688_);
if (v___x_689_ == 0)
{
lean_object* v___x_690_; uint8_t v___x_691_; 
v___x_690_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__21));
v___x_691_ = lean_string_dec_eq(v_kind_629_, v___x_690_);
if (v___x_691_ == 0)
{
lean_object* v___x_692_; uint8_t v___x_693_; 
lean_inc(v_featureSize_647_);
lean_inc(v_streamSize_646_);
lean_inc_ref(v_kind_629_);
lean_dec(v_memory_643_);
lean_dec(v_valueSize_642_);
lean_dec(v_keySize_641_);
lean_dec(v_slots_640_);
lean_dec_ref(v_op_420_);
v___x_692_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__22));
v___x_693_ = lean_string_dec_eq(v_kind_629_, v___x_692_);
if (v___x_693_ == 0)
{
lean_object* v___x_694_; lean_object* v___x_695_; lean_object* v___x_696_; 
lean_dec(v_featureSize_647_);
lean_dec(v_streamSize_646_);
lean_dec_ref(v_a_426_);
lean_dec(v_factor_424_);
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
v___x_694_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__23));
v___x_695_ = lean_string_append(v___x_694_, v_kind_629_);
lean_dec_ref(v_kind_629_);
v___x_696_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_696_, 0, v___x_695_);
return v___x_696_;
}
else
{
lean_object* v___x_697_; lean_object* v___x_698_; lean_object* v___x_699_; 
lean_dec_ref(v_kind_629_);
v___x_697_ = lean_unsigned_to_nat(0u);
v___x_698_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__24));
v___x_699_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_421_, v___x_697_, v___x_698_, v_a_426_);
if (lean_obj_tag(v___x_699_) == 0)
{
lean_object* v_a_700_; lean_object* v___x_702_; uint8_t v_isShared_703_; uint8_t v_isSharedCheck_707_; 
lean_dec(v_featureSize_647_);
lean_dec(v_streamSize_646_);
lean_dec(v_factor_424_);
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
v_a_700_ = lean_ctor_get(v___x_699_, 0);
v_isSharedCheck_707_ = !lean_is_exclusive(v___x_699_);
if (v_isSharedCheck_707_ == 0)
{
v___x_702_ = v___x_699_;
v_isShared_703_ = v_isSharedCheck_707_;
goto v_resetjp_701_;
}
else
{
lean_inc(v_a_700_);
lean_dec(v___x_699_);
v___x_702_ = lean_box(0);
v_isShared_703_ = v_isSharedCheck_707_;
goto v_resetjp_701_;
}
v_resetjp_701_:
{
lean_object* v___x_705_; 
if (v_isShared_703_ == 0)
{
v___x_705_ = v___x_702_;
goto v_reusejp_704_;
}
else
{
lean_object* v_reuseFailAlloc_706_; 
v_reuseFailAlloc_706_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_706_, 0, v_a_700_);
v___x_705_ = v_reuseFailAlloc_706_;
goto v_reusejp_704_;
}
v_reusejp_704_:
{
return v___x_705_;
}
}
}
else
{
lean_object* v_a_708_; lean_object* v_fst_709_; lean_object* v_snd_710_; lean_object* v___x_712_; uint8_t v_isShared_713_; uint8_t v_isSharedCheck_982_; 
v_a_708_ = lean_ctor_get(v___x_699_, 0);
lean_inc(v_a_708_);
lean_dec_ref_known(v___x_699_, 1);
v_fst_709_ = lean_ctor_get(v_a_708_, 0);
v_snd_710_ = lean_ctor_get(v_a_708_, 1);
v_isSharedCheck_982_ = !lean_is_exclusive(v_a_708_);
if (v_isSharedCheck_982_ == 0)
{
v___x_712_ = v_a_708_;
v_isShared_713_ = v_isSharedCheck_982_;
goto v_resetjp_711_;
}
else
{
lean_inc(v_snd_710_);
lean_inc(v_fst_709_);
lean_dec(v_a_708_);
v___x_712_ = lean_box(0);
v_isShared_713_ = v_isSharedCheck_982_;
goto v_resetjp_711_;
}
v_resetjp_711_:
{
lean_object* v___x_714_; lean_object* v___x_715_; lean_object* v___x_716_; 
v___x_714_ = lean_unsigned_to_nat(2u);
v___x_715_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__25));
v___x_716_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_421_, v___x_714_, v___x_715_, v_snd_710_);
if (lean_obj_tag(v___x_716_) == 0)
{
lean_object* v_a_717_; lean_object* v___x_719_; uint8_t v_isShared_720_; uint8_t v_isSharedCheck_724_; 
lean_del_object(v___x_712_);
lean_dec(v_fst_709_);
lean_dec(v_featureSize_647_);
lean_dec(v_streamSize_646_);
lean_dec(v_factor_424_);
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
v_a_717_ = lean_ctor_get(v___x_716_, 0);
v_isSharedCheck_724_ = !lean_is_exclusive(v___x_716_);
if (v_isSharedCheck_724_ == 0)
{
v___x_719_ = v___x_716_;
v_isShared_720_ = v_isSharedCheck_724_;
goto v_resetjp_718_;
}
else
{
lean_inc(v_a_717_);
lean_dec(v___x_716_);
v___x_719_ = lean_box(0);
v_isShared_720_ = v_isSharedCheck_724_;
goto v_resetjp_718_;
}
v_resetjp_718_:
{
lean_object* v___x_722_; 
if (v_isShared_720_ == 0)
{
v___x_722_ = v___x_719_;
goto v_reusejp_721_;
}
else
{
lean_object* v_reuseFailAlloc_723_; 
v_reuseFailAlloc_723_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_723_, 0, v_a_717_);
v___x_722_ = v_reuseFailAlloc_723_;
goto v_reusejp_721_;
}
v_reusejp_721_:
{
return v___x_722_;
}
}
}
else
{
lean_object* v_a_725_; lean_object* v_fst_726_; lean_object* v_snd_727_; lean_object* v___x_729_; uint8_t v_isShared_730_; uint8_t v_isSharedCheck_981_; 
v_a_725_ = lean_ctor_get(v___x_716_, 0);
lean_inc(v_a_725_);
lean_dec_ref_known(v___x_716_, 1);
v_fst_726_ = lean_ctor_get(v_a_725_, 0);
v_snd_727_ = lean_ctor_get(v_a_725_, 1);
v_isSharedCheck_981_ = !lean_is_exclusive(v_a_725_);
if (v_isSharedCheck_981_ == 0)
{
v___x_729_ = v_a_725_;
v_isShared_730_ = v_isSharedCheck_981_;
goto v_resetjp_728_;
}
else
{
lean_inc(v_snd_727_);
lean_inc(v_fst_726_);
lean_dec(v_a_725_);
v___x_729_ = lean_box(0);
v_isShared_730_ = v_isSharedCheck_981_;
goto v_resetjp_728_;
}
v_resetjp_728_:
{
lean_object* v___x_731_; lean_object* v___x_732_; lean_object* v___x_733_; 
v___x_731_ = lean_unsigned_to_nat(3u);
v___x_732_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__26));
v___x_733_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_421_, v___x_731_, v___x_732_, v_snd_727_);
lean_dec(v_xs_421_);
if (lean_obj_tag(v___x_733_) == 0)
{
lean_object* v_a_734_; lean_object* v___x_736_; uint8_t v_isShared_737_; uint8_t v_isSharedCheck_741_; 
lean_del_object(v___x_729_);
lean_dec(v_fst_726_);
lean_del_object(v___x_712_);
lean_dec(v_fst_709_);
lean_dec(v_featureSize_647_);
lean_dec(v_streamSize_646_);
lean_dec(v_factor_424_);
lean_dec(v_g_422_);
v_a_734_ = lean_ctor_get(v___x_733_, 0);
v_isSharedCheck_741_ = !lean_is_exclusive(v___x_733_);
if (v_isSharedCheck_741_ == 0)
{
v___x_736_ = v___x_733_;
v_isShared_737_ = v_isSharedCheck_741_;
goto v_resetjp_735_;
}
else
{
lean_inc(v_a_734_);
lean_dec(v___x_733_);
v___x_736_ = lean_box(0);
v_isShared_737_ = v_isSharedCheck_741_;
goto v_resetjp_735_;
}
v_resetjp_735_:
{
lean_object* v___x_739_; 
if (v_isShared_737_ == 0)
{
v___x_739_ = v___x_736_;
goto v_reusejp_738_;
}
else
{
lean_object* v_reuseFailAlloc_740_; 
v_reuseFailAlloc_740_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_740_, 0, v_a_734_);
v___x_739_ = v_reuseFailAlloc_740_;
goto v_reusejp_738_;
}
v_reusejp_738_:
{
return v___x_739_;
}
}
}
else
{
lean_object* v_a_742_; lean_object* v_fst_743_; lean_object* v_snd_744_; lean_object* v___x_746_; uint8_t v_isShared_747_; uint8_t v_isSharedCheck_980_; 
v_a_742_ = lean_ctor_get(v___x_733_, 0);
lean_inc(v_a_742_);
lean_dec_ref_known(v___x_733_, 1);
v_fst_743_ = lean_ctor_get(v_a_742_, 0);
v_snd_744_ = lean_ctor_get(v_a_742_, 1);
v_isSharedCheck_980_ = !lean_is_exclusive(v_a_742_);
if (v_isSharedCheck_980_ == 0)
{
v___x_746_ = v_a_742_;
v_isShared_747_ = v_isSharedCheck_980_;
goto v_resetjp_745_;
}
else
{
lean_inc(v_snd_744_);
lean_inc(v_fst_743_);
lean_dec(v_a_742_);
v___x_746_ = lean_box(0);
v_isShared_747_ = v_isSharedCheck_980_;
goto v_resetjp_745_;
}
v_resetjp_745_:
{
lean_object* v___x_748_; lean_object* v___x_749_; lean_object* v___x_751_; 
v___x_748_ = lp_TensorEngine_TensorEngine_Rules_Claims_COLUMN__SUBSTOCHASTIC__TRANSPORT;
v___x_749_ = ((lean_object*)(lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__3___closed__0));
lean_inc(v_g_422_);
if (v_isShared_747_ == 0)
{
lean_ctor_set(v___x_746_, 1, v_g_422_);
lean_ctor_set(v___x_746_, 0, v___x_749_);
v___x_751_ = v___x_746_;
goto v_reusejp_750_;
}
else
{
lean_object* v_reuseFailAlloc_979_; 
v_reuseFailAlloc_979_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_979_, 0, v___x_749_);
lean_ctor_set(v_reuseFailAlloc_979_, 1, v_g_422_);
v___x_751_ = v_reuseFailAlloc_979_;
goto v_reusejp_750_;
}
v_reusejp_750_:
{
lean_object* v___x_752_; lean_object* v___x_753_; lean_object* v___x_754_; 
v___x_752_ = lean_box(0);
lean_inc_ref(v___x_751_);
v___x_753_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_753_, 0, v___x_751_);
lean_ctor_set(v___x_753_, 1, v___x_752_);
v___x_754_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_748_, v___x_753_, v_snd_744_);
lean_dec_ref_known(v___x_753_, 2);
if (lean_obj_tag(v___x_754_) == 0)
{
lean_object* v_a_755_; lean_object* v___x_757_; uint8_t v_isShared_758_; uint8_t v_isSharedCheck_762_; 
lean_dec_ref(v___x_751_);
lean_dec(v_fst_743_);
lean_del_object(v___x_729_);
lean_dec(v_fst_726_);
lean_del_object(v___x_712_);
lean_dec(v_fst_709_);
lean_dec(v_featureSize_647_);
lean_dec(v_streamSize_646_);
lean_dec(v_factor_424_);
lean_dec(v_g_422_);
v_a_755_ = lean_ctor_get(v___x_754_, 0);
v_isSharedCheck_762_ = !lean_is_exclusive(v___x_754_);
if (v_isSharedCheck_762_ == 0)
{
v___x_757_ = v___x_754_;
v_isShared_758_ = v_isSharedCheck_762_;
goto v_resetjp_756_;
}
else
{
lean_inc(v_a_755_);
lean_dec(v___x_754_);
v___x_757_ = lean_box(0);
v_isShared_758_ = v_isSharedCheck_762_;
goto v_resetjp_756_;
}
v_resetjp_756_:
{
lean_object* v___x_760_; 
if (v_isShared_758_ == 0)
{
v___x_760_ = v___x_757_;
goto v_reusejp_759_;
}
else
{
lean_object* v_reuseFailAlloc_761_; 
v_reuseFailAlloc_761_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_761_, 0, v_a_755_);
v___x_760_ = v_reuseFailAlloc_761_;
goto v_reusejp_759_;
}
v_reusejp_759_:
{
return v___x_760_;
}
}
}
else
{
lean_object* v_a_763_; lean_object* v_fst_764_; lean_object* v_snd_765_; lean_object* v___x_767_; uint8_t v_isShared_768_; uint8_t v_isSharedCheck_978_; 
v_a_763_ = lean_ctor_get(v___x_754_, 0);
lean_inc(v_a_763_);
lean_dec_ref_known(v___x_754_, 1);
v_fst_764_ = lean_ctor_get(v_a_763_, 0);
v_snd_765_ = lean_ctor_get(v_a_763_, 1);
v_isSharedCheck_978_ = !lean_is_exclusive(v_a_763_);
if (v_isSharedCheck_978_ == 0)
{
v___x_767_ = v_a_763_;
v_isShared_768_ = v_isSharedCheck_978_;
goto v_resetjp_766_;
}
else
{
lean_inc(v_snd_765_);
lean_inc(v_fst_764_);
lean_dec(v_a_763_);
v___x_767_ = lean_box(0);
v_isShared_768_ = v_isSharedCheck_978_;
goto v_resetjp_766_;
}
v_resetjp_766_:
{
lean_object* v___x_769_; 
v___x_769_ = lp_TensorEngine_TensorEngine_Rules_maxOf(v_fst_764_, v_snd_765_);
if (lean_obj_tag(v___x_769_) == 0)
{
lean_object* v_a_770_; lean_object* v___x_772_; uint8_t v_isShared_773_; uint8_t v_isSharedCheck_777_; 
lean_del_object(v___x_767_);
lean_dec_ref(v___x_751_);
lean_dec(v_fst_743_);
lean_del_object(v___x_729_);
lean_dec(v_fst_726_);
lean_del_object(v___x_712_);
lean_dec(v_fst_709_);
lean_dec(v_featureSize_647_);
lean_dec(v_streamSize_646_);
lean_dec(v_factor_424_);
lean_dec(v_g_422_);
v_a_770_ = lean_ctor_get(v___x_769_, 0);
v_isSharedCheck_777_ = !lean_is_exclusive(v___x_769_);
if (v_isSharedCheck_777_ == 0)
{
v___x_772_ = v___x_769_;
v_isShared_773_ = v_isSharedCheck_777_;
goto v_resetjp_771_;
}
else
{
lean_inc(v_a_770_);
lean_dec(v___x_769_);
v___x_772_ = lean_box(0);
v_isShared_773_ = v_isSharedCheck_777_;
goto v_resetjp_771_;
}
v_resetjp_771_:
{
lean_object* v___x_775_; 
if (v_isShared_773_ == 0)
{
v___x_775_ = v___x_772_;
goto v_reusejp_774_;
}
else
{
lean_object* v_reuseFailAlloc_776_; 
v_reuseFailAlloc_776_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_776_, 0, v_a_770_);
v___x_775_ = v_reuseFailAlloc_776_;
goto v_reusejp_774_;
}
v_reusejp_774_:
{
return v___x_775_;
}
}
}
else
{
lean_object* v_a_778_; lean_object* v_fst_779_; lean_object* v_snd_780_; lean_object* v___x_782_; uint8_t v_isShared_783_; uint8_t v_isSharedCheck_977_; 
v_a_778_ = lean_ctor_get(v___x_769_, 0);
lean_inc(v_a_778_);
lean_dec_ref_known(v___x_769_, 1);
v_fst_779_ = lean_ctor_get(v_a_778_, 0);
v_snd_780_ = lean_ctor_get(v_a_778_, 1);
v_isSharedCheck_977_ = !lean_is_exclusive(v_a_778_);
if (v_isSharedCheck_977_ == 0)
{
v___x_782_ = v_a_778_;
v_isShared_783_ = v_isSharedCheck_977_;
goto v_resetjp_781_;
}
else
{
lean_inc(v_snd_780_);
lean_inc(v_fst_779_);
lean_dec(v_a_778_);
v___x_782_ = lean_box(0);
v_isShared_783_ = v_isSharedCheck_977_;
goto v_resetjp_781_;
}
v_resetjp_781_:
{
lean_object* v___y_785_; lean_object* v___y_786_; lean_object* v___y_787_; lean_object* v___y_788_; lean_object* v___y_789_; lean_object* v___x_850_; lean_object* v___x_851_; 
v___x_850_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__29));
v___x_851_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_featureSize_647_, v___x_850_, v_snd_780_);
if (lean_obj_tag(v___x_851_) == 0)
{
lean_object* v_a_852_; lean_object* v___x_854_; uint8_t v_isShared_855_; uint8_t v_isSharedCheck_859_; 
lean_del_object(v___x_782_);
lean_dec(v_fst_779_);
lean_del_object(v___x_767_);
lean_dec_ref(v___x_751_);
lean_dec(v_fst_743_);
lean_del_object(v___x_729_);
lean_dec(v_fst_726_);
lean_del_object(v___x_712_);
lean_dec(v_fst_709_);
lean_dec(v_streamSize_646_);
lean_dec(v_factor_424_);
lean_dec(v_g_422_);
v_a_852_ = lean_ctor_get(v___x_851_, 0);
v_isSharedCheck_859_ = !lean_is_exclusive(v___x_851_);
if (v_isSharedCheck_859_ == 0)
{
v___x_854_ = v___x_851_;
v_isShared_855_ = v_isSharedCheck_859_;
goto v_resetjp_853_;
}
else
{
lean_inc(v_a_852_);
lean_dec(v___x_851_);
v___x_854_ = lean_box(0);
v_isShared_855_ = v_isSharedCheck_859_;
goto v_resetjp_853_;
}
v_resetjp_853_:
{
lean_object* v___x_857_; 
if (v_isShared_855_ == 0)
{
v___x_857_ = v___x_854_;
goto v_reusejp_856_;
}
else
{
lean_object* v_reuseFailAlloc_858_; 
v_reuseFailAlloc_858_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_858_, 0, v_a_852_);
v___x_857_ = v_reuseFailAlloc_858_;
goto v_reusejp_856_;
}
v_reusejp_856_:
{
return v___x_857_;
}
}
}
else
{
lean_object* v_a_860_; lean_object* v_fst_861_; lean_object* v_snd_862_; lean_object* v___x_864_; uint8_t v_isShared_865_; uint8_t v_isSharedCheck_976_; 
v_a_860_ = lean_ctor_get(v___x_851_, 0);
lean_inc(v_a_860_);
lean_dec_ref_known(v___x_851_, 1);
v_fst_861_ = lean_ctor_get(v_a_860_, 0);
v_snd_862_ = lean_ctor_get(v_a_860_, 1);
v_isSharedCheck_976_ = !lean_is_exclusive(v_a_860_);
if (v_isSharedCheck_976_ == 0)
{
v___x_864_ = v_a_860_;
v_isShared_865_ = v_isSharedCheck_976_;
goto v_resetjp_863_;
}
else
{
lean_inc(v_snd_862_);
lean_inc(v_fst_861_);
lean_dec(v_a_860_);
v___x_864_ = lean_box(0);
v_isShared_865_ = v_isSharedCheck_976_;
goto v_resetjp_863_;
}
v_resetjp_863_:
{
lean_object* v___y_867_; 
if (v_training_660_ == 0)
{
lean_object* v___x_974_; 
v___x_974_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__32));
v___y_867_ = v___x_974_;
goto v___jp_866_;
}
else
{
lean_object* v___x_975_; 
v___x_975_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__7));
v___y_867_ = v___x_975_;
goto v___jp_866_;
}
v___jp_866_:
{
lean_object* v___x_868_; 
lean_inc_ref(v___y_867_);
lean_inc(v_fst_861_);
v___x_868_ = lp_TensorEngine_TensorEngine_Rules_effectiveCount(v_fst_861_, v___y_867_, v___x_752_, v_snd_862_);
if (lean_obj_tag(v___x_868_) == 0)
{
lean_object* v_a_869_; lean_object* v___x_871_; uint8_t v_isShared_872_; uint8_t v_isSharedCheck_876_; 
lean_del_object(v___x_864_);
lean_dec(v_fst_861_);
lean_del_object(v___x_782_);
lean_dec(v_fst_779_);
lean_del_object(v___x_767_);
lean_dec_ref(v___x_751_);
lean_dec(v_fst_743_);
lean_del_object(v___x_729_);
lean_dec(v_fst_726_);
lean_del_object(v___x_712_);
lean_dec(v_fst_709_);
lean_dec(v_streamSize_646_);
lean_dec(v_factor_424_);
lean_dec(v_g_422_);
v_a_869_ = lean_ctor_get(v___x_868_, 0);
v_isSharedCheck_876_ = !lean_is_exclusive(v___x_868_);
if (v_isSharedCheck_876_ == 0)
{
v___x_871_ = v___x_868_;
v_isShared_872_ = v_isSharedCheck_876_;
goto v_resetjp_870_;
}
else
{
lean_inc(v_a_869_);
lean_dec(v___x_868_);
v___x_871_ = lean_box(0);
v_isShared_872_ = v_isSharedCheck_876_;
goto v_resetjp_870_;
}
v_resetjp_870_:
{
lean_object* v___x_874_; 
if (v_isShared_872_ == 0)
{
v___x_874_ = v___x_871_;
goto v_reusejp_873_;
}
else
{
lean_object* v_reuseFailAlloc_875_; 
v_reuseFailAlloc_875_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_875_, 0, v_a_869_);
v___x_874_ = v_reuseFailAlloc_875_;
goto v_reusejp_873_;
}
v_reusejp_873_:
{
return v___x_874_;
}
}
}
else
{
lean_object* v_a_877_; lean_object* v_fst_878_; lean_object* v_snd_879_; lean_object* v___x_881_; uint8_t v_isShared_882_; uint8_t v_isSharedCheck_973_; 
v_a_877_ = lean_ctor_get(v___x_868_, 0);
lean_inc(v_a_877_);
lean_dec_ref_known(v___x_868_, 1);
v_fst_878_ = lean_ctor_get(v_a_877_, 0);
v_snd_879_ = lean_ctor_get(v_a_877_, 1);
v_isSharedCheck_973_ = !lean_is_exclusive(v_a_877_);
if (v_isSharedCheck_973_ == 0)
{
v___x_881_ = v_a_877_;
v_isShared_882_ = v_isSharedCheck_973_;
goto v_resetjp_880_;
}
else
{
lean_inc(v_snd_879_);
lean_inc(v_fst_878_);
lean_dec(v_a_877_);
v___x_881_ = lean_box(0);
v_isShared_882_ = v_isSharedCheck_973_;
goto v_resetjp_880_;
}
v_resetjp_880_:
{
lean_object* v___x_883_; lean_object* v___x_884_; lean_object* v___x_885_; lean_object* v___x_886_; lean_object* v___x_887_; lean_object* v___x_889_; 
v___x_883_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_backward___closed__4, &lp_TensorEngine_TensorEngine_Rules_backward___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_backward___closed__4);
v___x_884_ = lp_TensorEngine_TensorEngine_Rules_Exp_neg(v_fst_878_);
v___x_885_ = lp_TensorEngine_TensorEngine_Rules_Exp_smul(v___x_883_, v___x_884_);
v___x_886_ = lp_TensorEngine_TensorEngine_Rules_Claims_COEFFICIENT__GRADIENT;
v___x_887_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__1));
if (v_isShared_882_ == 0)
{
lean_ctor_set(v___x_881_, 1, v_g_422_);
lean_ctor_set(v___x_881_, 0, v___x_887_);
v___x_889_ = v___x_881_;
goto v_reusejp_888_;
}
else
{
lean_object* v_reuseFailAlloc_972_; 
v_reuseFailAlloc_972_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_972_, 0, v___x_887_);
lean_ctor_set(v_reuseFailAlloc_972_, 1, v_g_422_);
v___x_889_ = v_reuseFailAlloc_972_;
goto v_reusejp_888_;
}
v_reusejp_888_:
{
lean_object* v___x_890_; lean_object* v___x_892_; 
v___x_890_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__2));
if (v_isShared_865_ == 0)
{
lean_ctor_set(v___x_864_, 1, v_fst_861_);
lean_ctor_set(v___x_864_, 0, v___x_890_);
v___x_892_ = v___x_864_;
goto v_reusejp_891_;
}
else
{
lean_object* v_reuseFailAlloc_971_; 
v_reuseFailAlloc_971_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_971_, 0, v___x_890_);
lean_ctor_set(v_reuseFailAlloc_971_, 1, v_fst_861_);
v___x_892_ = v_reuseFailAlloc_971_;
goto v_reusejp_891_;
}
v_reusejp_891_:
{
lean_object* v___x_893_; lean_object* v___x_894_; lean_object* v___x_896_; 
v___x_893_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__3));
lean_inc(v___x_885_);
lean_inc(v_fst_709_);
v___x_894_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_fst_709_, v___x_885_);
if (v_isShared_768_ == 0)
{
lean_ctor_set(v___x_767_, 1, v___x_894_);
lean_ctor_set(v___x_767_, 0, v___x_893_);
v___x_896_ = v___x_767_;
goto v_reusejp_895_;
}
else
{
lean_object* v_reuseFailAlloc_970_; 
v_reuseFailAlloc_970_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_970_, 0, v___x_893_);
lean_ctor_set(v_reuseFailAlloc_970_, 1, v___x_894_);
v___x_896_ = v_reuseFailAlloc_970_;
goto v_reusejp_895_;
}
v_reusejp_895_:
{
lean_object* v___x_897_; lean_object* v___x_899_; 
v___x_897_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__4));
if (v_isShared_730_ == 0)
{
lean_ctor_set(v___x_729_, 1, v_fst_709_);
lean_ctor_set(v___x_729_, 0, v___x_897_);
v___x_899_ = v___x_729_;
goto v_reusejp_898_;
}
else
{
lean_object* v_reuseFailAlloc_969_; 
v_reuseFailAlloc_969_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_969_, 0, v___x_897_);
lean_ctor_set(v_reuseFailAlloc_969_, 1, v_fst_709_);
v___x_899_ = v_reuseFailAlloc_969_;
goto v_reusejp_898_;
}
v_reusejp_898_:
{
lean_object* v___x_900_; lean_object* v___x_901_; lean_object* v___x_902_; lean_object* v___x_903_; lean_object* v___x_904_; lean_object* v___x_905_; lean_object* v___x_906_; 
v___x_900_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__0));
v___x_901_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__31));
v___x_902_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_902_, 0, v___x_899_);
lean_ctor_set(v___x_902_, 1, v___x_901_);
v___x_903_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_903_, 0, v___x_896_);
lean_ctor_set(v___x_903_, 1, v___x_902_);
lean_inc_ref(v___x_892_);
v___x_904_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_904_, 0, v___x_892_);
lean_ctor_set(v___x_904_, 1, v___x_903_);
lean_inc_ref(v___x_889_);
v___x_905_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_905_, 0, v___x_889_);
lean_ctor_set(v___x_905_, 1, v___x_904_);
v___x_906_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_886_, v___x_905_, v_snd_879_);
lean_dec_ref_known(v___x_905_, 2);
if (lean_obj_tag(v___x_906_) == 0)
{
lean_object* v_a_907_; lean_object* v___x_909_; uint8_t v_isShared_910_; uint8_t v_isSharedCheck_914_; 
lean_dec_ref(v___x_892_);
lean_dec_ref(v___x_889_);
lean_dec(v___x_885_);
lean_del_object(v___x_782_);
lean_dec(v_fst_779_);
lean_dec_ref(v___x_751_);
lean_dec(v_fst_743_);
lean_dec(v_fst_726_);
lean_del_object(v___x_712_);
lean_dec(v_streamSize_646_);
lean_dec(v_factor_424_);
v_a_907_ = lean_ctor_get(v___x_906_, 0);
v_isSharedCheck_914_ = !lean_is_exclusive(v___x_906_);
if (v_isSharedCheck_914_ == 0)
{
v___x_909_ = v___x_906_;
v_isShared_910_ = v_isSharedCheck_914_;
goto v_resetjp_908_;
}
else
{
lean_inc(v_a_907_);
lean_dec(v___x_906_);
v___x_909_ = lean_box(0);
v_isShared_910_ = v_isSharedCheck_914_;
goto v_resetjp_908_;
}
v_resetjp_908_:
{
lean_object* v___x_912_; 
if (v_isShared_910_ == 0)
{
v___x_912_ = v___x_909_;
goto v_reusejp_911_;
}
else
{
lean_object* v_reuseFailAlloc_913_; 
v_reuseFailAlloc_913_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_913_, 0, v_a_907_);
v___x_912_ = v_reuseFailAlloc_913_;
goto v_reusejp_911_;
}
v_reusejp_911_:
{
return v___x_912_;
}
}
}
else
{
lean_object* v_a_915_; lean_object* v_fst_916_; lean_object* v_snd_917_; lean_object* v___x_919_; uint8_t v_isShared_920_; uint8_t v_isSharedCheck_968_; 
v_a_915_ = lean_ctor_get(v___x_906_, 0);
lean_inc(v_a_915_);
lean_dec_ref_known(v___x_906_, 1);
v_fst_916_ = lean_ctor_get(v_a_915_, 0);
v_snd_917_ = lean_ctor_get(v_a_915_, 1);
v_isSharedCheck_968_ = !lean_is_exclusive(v_a_915_);
if (v_isSharedCheck_968_ == 0)
{
v___x_919_ = v_a_915_;
v_isShared_920_ = v_isSharedCheck_968_;
goto v_resetjp_918_;
}
else
{
lean_inc(v_snd_917_);
lean_inc(v_fst_916_);
lean_dec(v_a_915_);
v___x_919_ = lean_box(0);
v_isShared_920_ = v_isSharedCheck_968_;
goto v_resetjp_918_;
}
v_resetjp_918_:
{
lean_object* v___x_921_; 
v___x_921_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_factor_424_, v___x_900_, v_snd_917_);
if (lean_obj_tag(v___x_921_) == 0)
{
lean_object* v_a_922_; lean_object* v___x_924_; uint8_t v_isShared_925_; uint8_t v_isSharedCheck_929_; 
lean_del_object(v___x_919_);
lean_dec(v_fst_916_);
lean_dec_ref(v___x_892_);
lean_dec_ref(v___x_889_);
lean_dec(v___x_885_);
lean_del_object(v___x_782_);
lean_dec(v_fst_779_);
lean_dec_ref(v___x_751_);
lean_dec(v_fst_743_);
lean_dec(v_fst_726_);
lean_del_object(v___x_712_);
lean_dec(v_streamSize_646_);
v_a_922_ = lean_ctor_get(v___x_921_, 0);
v_isSharedCheck_929_ = !lean_is_exclusive(v___x_921_);
if (v_isSharedCheck_929_ == 0)
{
v___x_924_ = v___x_921_;
v_isShared_925_ = v_isSharedCheck_929_;
goto v_resetjp_923_;
}
else
{
lean_inc(v_a_922_);
lean_dec(v___x_921_);
v___x_924_ = lean_box(0);
v_isShared_925_ = v_isSharedCheck_929_;
goto v_resetjp_923_;
}
v_resetjp_923_:
{
lean_object* v___x_927_; 
if (v_isShared_925_ == 0)
{
v___x_927_ = v___x_924_;
goto v_reusejp_926_;
}
else
{
lean_object* v_reuseFailAlloc_928_; 
v_reuseFailAlloc_928_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_928_, 0, v_a_922_);
v___x_927_ = v_reuseFailAlloc_928_;
goto v_reusejp_926_;
}
v_reusejp_926_:
{
return v___x_927_;
}
}
}
else
{
lean_object* v_a_930_; lean_object* v_fst_931_; lean_object* v_snd_932_; lean_object* v___x_934_; uint8_t v_isShared_935_; uint8_t v_isSharedCheck_967_; 
v_a_930_ = lean_ctor_get(v___x_921_, 0);
lean_inc(v_a_930_);
lean_dec_ref_known(v___x_921_, 1);
v_fst_931_ = lean_ctor_get(v_a_930_, 0);
v_snd_932_ = lean_ctor_get(v_a_930_, 1);
v_isSharedCheck_967_ = !lean_is_exclusive(v_a_930_);
if (v_isSharedCheck_967_ == 0)
{
v___x_934_ = v_a_930_;
v_isShared_935_ = v_isSharedCheck_967_;
goto v_resetjp_933_;
}
else
{
lean_inc(v_snd_932_);
lean_inc(v_fst_931_);
lean_dec(v_a_930_);
v___x_934_ = lean_box(0);
v_isShared_935_ = v_isSharedCheck_967_;
goto v_resetjp_933_;
}
v_resetjp_933_:
{
lean_object* v___x_936_; lean_object* v___x_938_; 
lean_inc(v_fst_743_);
v___x_936_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_fst_743_, v___x_885_);
if (v_isShared_935_ == 0)
{
lean_ctor_set(v___x_934_, 1, v___x_936_);
lean_ctor_set(v___x_934_, 0, v___x_893_);
v___x_938_ = v___x_934_;
goto v_reusejp_937_;
}
else
{
lean_object* v_reuseFailAlloc_966_; 
v_reuseFailAlloc_966_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_966_, 0, v___x_893_);
lean_ctor_set(v_reuseFailAlloc_966_, 1, v___x_936_);
v___x_938_ = v_reuseFailAlloc_966_;
goto v_reusejp_937_;
}
v_reusejp_937_:
{
lean_object* v___x_940_; 
if (v_isShared_920_ == 0)
{
lean_ctor_set(v___x_919_, 1, v_fst_743_);
lean_ctor_set(v___x_919_, 0, v___x_897_);
v___x_940_ = v___x_919_;
goto v_reusejp_939_;
}
else
{
lean_object* v_reuseFailAlloc_965_; 
v_reuseFailAlloc_965_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_965_, 0, v___x_897_);
lean_ctor_set(v_reuseFailAlloc_965_, 1, v_fst_743_);
v___x_940_ = v_reuseFailAlloc_965_;
goto v_reusejp_939_;
}
v_reusejp_939_:
{
lean_object* v___x_942_; 
if (v_isShared_713_ == 0)
{
lean_ctor_set(v___x_712_, 1, v_fst_931_);
lean_ctor_set(v___x_712_, 0, v___x_900_);
v___x_942_ = v___x_712_;
goto v_reusejp_941_;
}
else
{
lean_object* v_reuseFailAlloc_964_; 
v_reuseFailAlloc_964_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_964_, 0, v___x_900_);
lean_ctor_set(v_reuseFailAlloc_964_, 1, v_fst_931_);
v___x_942_ = v_reuseFailAlloc_964_;
goto v_reusejp_941_;
}
v_reusejp_941_:
{
lean_object* v___x_943_; lean_object* v___x_944_; lean_object* v___x_945_; lean_object* v___x_946_; lean_object* v___x_947_; lean_object* v___x_948_; 
v___x_943_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_943_, 0, v___x_942_);
lean_ctor_set(v___x_943_, 1, v___x_752_);
lean_inc_ref(v___x_943_);
v___x_944_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_944_, 0, v___x_940_);
lean_ctor_set(v___x_944_, 1, v___x_943_);
v___x_945_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_945_, 0, v___x_938_);
lean_ctor_set(v___x_945_, 1, v___x_944_);
v___x_946_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_946_, 0, v___x_892_);
lean_ctor_set(v___x_946_, 1, v___x_945_);
v___x_947_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_947_, 0, v___x_889_);
lean_ctor_set(v___x_947_, 1, v___x_946_);
v___x_948_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_886_, v___x_947_, v_snd_932_);
lean_dec_ref_known(v___x_947_, 2);
if (lean_obj_tag(v___x_948_) == 0)
{
lean_object* v_a_949_; lean_object* v___x_951_; uint8_t v_isShared_952_; uint8_t v_isSharedCheck_956_; 
lean_dec_ref_known(v___x_943_, 2);
lean_dec(v_fst_916_);
lean_del_object(v___x_782_);
lean_dec(v_fst_779_);
lean_dec_ref(v___x_751_);
lean_dec(v_fst_726_);
lean_dec(v_streamSize_646_);
v_a_949_ = lean_ctor_get(v___x_948_, 0);
v_isSharedCheck_956_ = !lean_is_exclusive(v___x_948_);
if (v_isSharedCheck_956_ == 0)
{
v___x_951_ = v___x_948_;
v_isShared_952_ = v_isSharedCheck_956_;
goto v_resetjp_950_;
}
else
{
lean_inc(v_a_949_);
lean_dec(v___x_948_);
v___x_951_ = lean_box(0);
v_isShared_952_ = v_isSharedCheck_956_;
goto v_resetjp_950_;
}
v_resetjp_950_:
{
lean_object* v___x_954_; 
if (v_isShared_952_ == 0)
{
v___x_954_ = v___x_951_;
goto v_reusejp_953_;
}
else
{
lean_object* v_reuseFailAlloc_955_; 
v_reuseFailAlloc_955_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_955_, 0, v_a_949_);
v___x_954_ = v_reuseFailAlloc_955_;
goto v_reusejp_953_;
}
v_reusejp_953_:
{
return v___x_954_;
}
}
}
else
{
lean_object* v_a_957_; lean_object* v_fst_958_; lean_object* v_snd_959_; lean_object* v___x_960_; lean_object* v___x_961_; 
v_a_957_ = lean_ctor_get(v___x_948_, 0);
lean_inc(v_a_957_);
lean_dec_ref_known(v___x_948_, 1);
v_fst_958_ = lean_ctor_get(v_a_957_, 0);
lean_inc(v_fst_958_);
v_snd_959_ = lean_ctor_get(v_a_957_, 1);
lean_inc(v_snd_959_);
lean_dec(v_a_957_);
v___x_960_ = lp_TensorEngine_TensorEngine_Rules_Exp_maxList(v_fst_916_);
v___x_961_ = lp_TensorEngine_TensorEngine_Rules_Exp_maxList(v_fst_958_);
if (v_training_660_ == 0)
{
lean_object* v___x_962_; 
v___x_962_ = lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL;
v___y_785_ = v___x_960_;
v___y_786_ = v_snd_959_;
v___y_787_ = v___x_943_;
v___y_788_ = v___x_961_;
v___y_789_ = v___x_962_;
goto v___jp_784_;
}
else
{
lean_object* v___x_963_; 
v___x_963_ = lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__COHERENT;
v___y_785_ = v___x_960_;
v___y_786_ = v_snd_959_;
v___y_787_ = v___x_943_;
v___y_788_ = v___x_961_;
v___y_789_ = v___x_963_;
goto v___jp_784_;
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
v___jp_784_:
{
lean_object* v___x_790_; lean_object* v___x_791_; 
v___x_790_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__27));
v___x_791_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_streamSize_646_, v___x_790_, v___y_786_);
if (lean_obj_tag(v___x_791_) == 0)
{
lean_object* v_a_792_; lean_object* v___x_794_; uint8_t v_isShared_795_; uint8_t v_isSharedCheck_799_; 
lean_dec(v___y_788_);
lean_dec(v___y_787_);
lean_dec(v___y_785_);
lean_del_object(v___x_782_);
lean_dec(v_fst_779_);
lean_dec_ref(v___x_751_);
lean_dec(v_fst_726_);
v_a_792_ = lean_ctor_get(v___x_791_, 0);
v_isSharedCheck_799_ = !lean_is_exclusive(v___x_791_);
if (v_isSharedCheck_799_ == 0)
{
v___x_794_ = v___x_791_;
v_isShared_795_ = v_isSharedCheck_799_;
goto v_resetjp_793_;
}
else
{
lean_inc(v_a_792_);
lean_dec(v___x_791_);
v___x_794_ = lean_box(0);
v_isShared_795_ = v_isSharedCheck_799_;
goto v_resetjp_793_;
}
v_resetjp_793_:
{
lean_object* v___x_797_; 
if (v_isShared_795_ == 0)
{
v___x_797_ = v___x_794_;
goto v_reusejp_796_;
}
else
{
lean_object* v_reuseFailAlloc_798_; 
v_reuseFailAlloc_798_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_798_, 0, v_a_792_);
v___x_797_ = v_reuseFailAlloc_798_;
goto v_reusejp_796_;
}
v_reusejp_796_:
{
return v___x_797_;
}
}
}
else
{
lean_object* v_a_800_; lean_object* v_fst_801_; lean_object* v_snd_802_; lean_object* v___x_804_; uint8_t v_isShared_805_; uint8_t v_isSharedCheck_849_; 
v_a_800_ = lean_ctor_get(v___x_791_, 0);
lean_inc(v_a_800_);
lean_dec_ref_known(v___x_791_, 1);
v_fst_801_ = lean_ctor_get(v_a_800_, 0);
v_snd_802_ = lean_ctor_get(v_a_800_, 1);
v_isSharedCheck_849_ = !lean_is_exclusive(v_a_800_);
if (v_isSharedCheck_849_ == 0)
{
v___x_804_ = v_a_800_;
v_isShared_805_ = v_isSharedCheck_849_;
goto v_resetjp_803_;
}
else
{
lean_inc(v_snd_802_);
lean_inc(v_fst_801_);
lean_dec(v_a_800_);
v___x_804_ = lean_box(0);
v_isShared_805_ = v_isSharedCheck_849_;
goto v_resetjp_803_;
}
v_resetjp_803_:
{
lean_object* v___x_806_; lean_object* v___x_808_; 
v___x_806_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__28));
if (v_isShared_805_ == 0)
{
lean_ctor_set(v___x_804_, 1, v_fst_801_);
lean_ctor_set(v___x_804_, 0, v___x_806_);
v___x_808_ = v___x_804_;
goto v_reusejp_807_;
}
else
{
lean_object* v_reuseFailAlloc_848_; 
v_reuseFailAlloc_848_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_848_, 0, v___x_806_);
lean_ctor_set(v_reuseFailAlloc_848_, 1, v_fst_801_);
v___x_808_ = v_reuseFailAlloc_848_;
goto v_reusejp_807_;
}
v_reusejp_807_:
{
lean_object* v___x_809_; lean_object* v___x_811_; 
v___x_809_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__5));
if (v_isShared_783_ == 0)
{
lean_ctor_set(v___x_782_, 1, v_fst_726_);
lean_ctor_set(v___x_782_, 0, v___x_809_);
v___x_811_ = v___x_782_;
goto v_reusejp_810_;
}
else
{
lean_object* v_reuseFailAlloc_847_; 
v_reuseFailAlloc_847_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_847_, 0, v___x_809_);
lean_ctor_set(v_reuseFailAlloc_847_, 1, v_fst_726_);
v___x_811_ = v_reuseFailAlloc_847_;
goto v_reusejp_810_;
}
v_reusejp_810_:
{
lean_object* v___x_812_; lean_object* v___x_813_; lean_object* v___x_814_; lean_object* v___x_815_; 
v___x_812_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_812_, 0, v___x_751_);
lean_ctor_set(v___x_812_, 1, v___y_787_);
v___x_813_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_813_, 0, v___x_811_);
lean_ctor_set(v___x_813_, 1, v___x_812_);
v___x_814_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_814_, 0, v___x_808_);
lean_ctor_set(v___x_814_, 1, v___x_813_);
lean_inc_ref(v___y_789_);
v___x_815_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___y_789_, v___x_814_, v_snd_802_);
lean_dec_ref_known(v___x_814_, 2);
if (lean_obj_tag(v___x_815_) == 0)
{
lean_object* v_a_816_; lean_object* v___x_818_; uint8_t v_isShared_819_; uint8_t v_isSharedCheck_823_; 
lean_dec(v___y_788_);
lean_dec(v___y_785_);
lean_dec(v_fst_779_);
v_a_816_ = lean_ctor_get(v___x_815_, 0);
v_isSharedCheck_823_ = !lean_is_exclusive(v___x_815_);
if (v_isSharedCheck_823_ == 0)
{
v___x_818_ = v___x_815_;
v_isShared_819_ = v_isSharedCheck_823_;
goto v_resetjp_817_;
}
else
{
lean_inc(v_a_816_);
lean_dec(v___x_815_);
v___x_818_ = lean_box(0);
v_isShared_819_ = v_isSharedCheck_823_;
goto v_resetjp_817_;
}
v_resetjp_817_:
{
lean_object* v___x_821_; 
if (v_isShared_819_ == 0)
{
v___x_821_ = v___x_818_;
goto v_reusejp_820_;
}
else
{
lean_object* v_reuseFailAlloc_822_; 
v_reuseFailAlloc_822_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_822_, 0, v_a_816_);
v___x_821_ = v_reuseFailAlloc_822_;
goto v_reusejp_820_;
}
v_reusejp_820_:
{
return v___x_821_;
}
}
}
else
{
lean_object* v_a_824_; lean_object* v___x_826_; uint8_t v_isShared_827_; uint8_t v_isSharedCheck_846_; 
v_a_824_ = lean_ctor_get(v___x_815_, 0);
v_isSharedCheck_846_ = !lean_is_exclusive(v___x_815_);
if (v_isSharedCheck_846_ == 0)
{
v___x_826_ = v___x_815_;
v_isShared_827_ = v_isSharedCheck_846_;
goto v_resetjp_825_;
}
else
{
lean_inc(v_a_824_);
lean_dec(v___x_815_);
v___x_826_ = lean_box(0);
v_isShared_827_ = v_isSharedCheck_846_;
goto v_resetjp_825_;
}
v_resetjp_825_:
{
lean_object* v_fst_828_; lean_object* v_snd_829_; lean_object* v___x_831_; uint8_t v_isShared_832_; uint8_t v_isSharedCheck_845_; 
v_fst_828_ = lean_ctor_get(v_a_824_, 0);
v_snd_829_ = lean_ctor_get(v_a_824_, 1);
v_isSharedCheck_845_ = !lean_is_exclusive(v_a_824_);
if (v_isSharedCheck_845_ == 0)
{
v___x_831_ = v_a_824_;
v_isShared_832_ = v_isSharedCheck_845_;
goto v_resetjp_830_;
}
else
{
lean_inc(v_snd_829_);
lean_inc(v_fst_828_);
lean_dec(v_a_824_);
v___x_831_ = lean_box(0);
v_isShared_832_ = v_isSharedCheck_845_;
goto v_resetjp_830_;
}
v_resetjp_830_:
{
lean_object* v___x_833_; lean_object* v___x_834_; lean_object* v___x_835_; lean_object* v___x_836_; lean_object* v___x_837_; lean_object* v___x_838_; lean_object* v___x_840_; 
v___x_833_ = lp_TensorEngine_TensorEngine_Rules_Exp_maxList(v_fst_828_);
v___x_834_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_834_, 0, v_fst_779_);
v___x_835_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_835_, 0, v___x_833_);
lean_ctor_set(v___x_835_, 1, v___x_752_);
v___x_836_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_836_, 0, v___y_788_);
lean_ctor_set(v___x_836_, 1, v___x_835_);
v___x_837_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_837_, 0, v___y_785_);
lean_ctor_set(v___x_837_, 1, v___x_836_);
v___x_838_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_838_, 0, v___x_834_);
lean_ctor_set(v___x_838_, 1, v___x_837_);
if (v_isShared_832_ == 0)
{
lean_ctor_set(v___x_831_, 0, v___x_838_);
v___x_840_ = v___x_831_;
goto v_reusejp_839_;
}
else
{
lean_object* v_reuseFailAlloc_844_; 
v_reuseFailAlloc_844_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_844_, 0, v___x_838_);
lean_ctor_set(v_reuseFailAlloc_844_, 1, v_snd_829_);
v___x_840_ = v_reuseFailAlloc_844_;
goto v_reusejp_839_;
}
v_reusejp_839_:
{
lean_object* v___x_842_; 
if (v_isShared_827_ == 0)
{
lean_ctor_set(v___x_826_, 0, v___x_840_);
v___x_842_ = v___x_826_;
goto v_reusejp_841_;
}
else
{
lean_object* v_reuseFailAlloc_843_; 
v_reuseFailAlloc_843_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_843_, 0, v___x_840_);
v___x_842_ = v_reuseFailAlloc_843_;
goto v_reusejp_841_;
}
v_reusejp_841_:
{
return v___x_842_;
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
lean_object* v___x_983_; lean_object* v___x_984_; lean_object* v___x_985_; 
lean_dec(v_factor_424_);
v___x_983_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg___closed__1));
lean_inc(v_xs_421_);
lean_inc_ref(v_op_420_);
v___x_984_ = lp_TensorEngine_TensorEngine_Rules_slot___redArg(v_op_420_, v_xs_421_, v___x_983_);
v___x_985_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v___x_984_, v___x_983_, v_a_426_);
if (lean_obj_tag(v___x_985_) == 0)
{
lean_object* v_a_986_; lean_object* v___x_988_; uint8_t v_isShared_989_; uint8_t v_isSharedCheck_993_; 
lean_dec(v_memory_643_);
lean_dec(v_valueSize_642_);
lean_dec(v_keySize_641_);
lean_dec(v_slots_640_);
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
lean_dec_ref(v_op_420_);
v_a_986_ = lean_ctor_get(v___x_985_, 0);
v_isSharedCheck_993_ = !lean_is_exclusive(v___x_985_);
if (v_isSharedCheck_993_ == 0)
{
v___x_988_ = v___x_985_;
v_isShared_989_ = v_isSharedCheck_993_;
goto v_resetjp_987_;
}
else
{
lean_inc(v_a_986_);
lean_dec(v___x_985_);
v___x_988_ = lean_box(0);
v_isShared_989_ = v_isSharedCheck_993_;
goto v_resetjp_987_;
}
v_resetjp_987_:
{
lean_object* v___x_991_; 
if (v_isShared_989_ == 0)
{
v___x_991_ = v___x_988_;
goto v_reusejp_990_;
}
else
{
lean_object* v_reuseFailAlloc_992_; 
v_reuseFailAlloc_992_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_992_, 0, v_a_986_);
v___x_991_ = v_reuseFailAlloc_992_;
goto v_reusejp_990_;
}
v_reusejp_990_:
{
return v___x_991_;
}
}
}
else
{
lean_object* v_a_994_; lean_object* v_fst_995_; lean_object* v_snd_996_; lean_object* v___x_998_; uint8_t v_isShared_999_; uint8_t v_isSharedCheck_1151_; 
v_a_994_ = lean_ctor_get(v___x_985_, 0);
lean_inc(v_a_994_);
lean_dec_ref_known(v___x_985_, 1);
v_fst_995_ = lean_ctor_get(v_a_994_, 0);
v_snd_996_ = lean_ctor_get(v_a_994_, 1);
v_isSharedCheck_1151_ = !lean_is_exclusive(v_a_994_);
if (v_isSharedCheck_1151_ == 0)
{
v___x_998_ = v_a_994_;
v_isShared_999_ = v_isSharedCheck_1151_;
goto v_resetjp_997_;
}
else
{
lean_inc(v_snd_996_);
lean_inc(v_fst_995_);
lean_dec(v_a_994_);
v___x_998_ = lean_box(0);
v_isShared_999_ = v_isSharedCheck_1151_;
goto v_resetjp_997_;
}
v_resetjp_997_:
{
lean_object* v___x_1000_; lean_object* v___x_1001_; lean_object* v___x_1002_; 
v___x_1000_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg___closed__2));
lean_inc(v_xs_421_);
lean_inc_ref(v_op_420_);
v___x_1001_ = lp_TensorEngine_TensorEngine_Rules_slot___redArg(v_op_420_, v_xs_421_, v___x_1000_);
v___x_1002_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v___x_1001_, v___x_1000_, v_snd_996_);
if (lean_obj_tag(v___x_1002_) == 0)
{
lean_object* v_a_1003_; lean_object* v___x_1005_; uint8_t v_isShared_1006_; uint8_t v_isSharedCheck_1010_; 
lean_del_object(v___x_998_);
lean_dec(v_fst_995_);
lean_dec(v_memory_643_);
lean_dec(v_valueSize_642_);
lean_dec(v_keySize_641_);
lean_dec(v_slots_640_);
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
lean_dec_ref(v_op_420_);
v_a_1003_ = lean_ctor_get(v___x_1002_, 0);
v_isSharedCheck_1010_ = !lean_is_exclusive(v___x_1002_);
if (v_isSharedCheck_1010_ == 0)
{
v___x_1005_ = v___x_1002_;
v_isShared_1006_ = v_isSharedCheck_1010_;
goto v_resetjp_1004_;
}
else
{
lean_inc(v_a_1003_);
lean_dec(v___x_1002_);
v___x_1005_ = lean_box(0);
v_isShared_1006_ = v_isSharedCheck_1010_;
goto v_resetjp_1004_;
}
v_resetjp_1004_:
{
lean_object* v___x_1008_; 
if (v_isShared_1006_ == 0)
{
v___x_1008_ = v___x_1005_;
goto v_reusejp_1007_;
}
else
{
lean_object* v_reuseFailAlloc_1009_; 
v_reuseFailAlloc_1009_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1009_, 0, v_a_1003_);
v___x_1008_ = v_reuseFailAlloc_1009_;
goto v_reusejp_1007_;
}
v_reusejp_1007_:
{
return v___x_1008_;
}
}
}
else
{
lean_object* v_a_1011_; lean_object* v_fst_1012_; lean_object* v_snd_1013_; lean_object* v___x_1015_; uint8_t v_isShared_1016_; uint8_t v_isSharedCheck_1150_; 
v_a_1011_ = lean_ctor_get(v___x_1002_, 0);
lean_inc(v_a_1011_);
lean_dec_ref_known(v___x_1002_, 1);
v_fst_1012_ = lean_ctor_get(v_a_1011_, 0);
v_snd_1013_ = lean_ctor_get(v_a_1011_, 1);
v_isSharedCheck_1150_ = !lean_is_exclusive(v_a_1011_);
if (v_isSharedCheck_1150_ == 0)
{
v___x_1015_ = v_a_1011_;
v_isShared_1016_ = v_isSharedCheck_1150_;
goto v_resetjp_1014_;
}
else
{
lean_inc(v_snd_1013_);
lean_inc(v_fst_1012_);
lean_dec(v_a_1011_);
v___x_1015_ = lean_box(0);
v_isShared_1016_ = v_isSharedCheck_1150_;
goto v_resetjp_1014_;
}
v_resetjp_1014_:
{
lean_object* v___x_1017_; lean_object* v___x_1018_; lean_object* v___x_1019_; 
v___x_1017_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg___closed__3));
lean_inc(v_xs_421_);
lean_inc_ref(v_op_420_);
v___x_1018_ = lp_TensorEngine_TensorEngine_Rules_slot___redArg(v_op_420_, v_xs_421_, v___x_1017_);
v___x_1019_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v___x_1018_, v___x_1017_, v_snd_1013_);
if (lean_obj_tag(v___x_1019_) == 0)
{
lean_object* v_a_1020_; lean_object* v___x_1022_; uint8_t v_isShared_1023_; uint8_t v_isSharedCheck_1027_; 
lean_del_object(v___x_1015_);
lean_dec(v_fst_1012_);
lean_del_object(v___x_998_);
lean_dec(v_fst_995_);
lean_dec(v_memory_643_);
lean_dec(v_valueSize_642_);
lean_dec(v_keySize_641_);
lean_dec(v_slots_640_);
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
lean_dec_ref(v_op_420_);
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
lean_object* v_a_1028_; lean_object* v_fst_1029_; lean_object* v_snd_1030_; lean_object* v___x_1032_; uint8_t v_isShared_1033_; uint8_t v_isSharedCheck_1149_; 
v_a_1028_ = lean_ctor_get(v___x_1019_, 0);
lean_inc(v_a_1028_);
lean_dec_ref_known(v___x_1019_, 1);
v_fst_1029_ = lean_ctor_get(v_a_1028_, 0);
v_snd_1030_ = lean_ctor_get(v_a_1028_, 1);
v_isSharedCheck_1149_ = !lean_is_exclusive(v_a_1028_);
if (v_isSharedCheck_1149_ == 0)
{
v___x_1032_ = v_a_1028_;
v_isShared_1033_ = v_isSharedCheck_1149_;
goto v_resetjp_1031_;
}
else
{
lean_inc(v_snd_1030_);
lean_inc(v_fst_1029_);
lean_dec(v_a_1028_);
v___x_1032_ = lean_box(0);
v_isShared_1033_ = v_isSharedCheck_1149_;
goto v_resetjp_1031_;
}
v_resetjp_1031_:
{
lean_object* v___x_1034_; lean_object* v___y_1036_; lean_object* v___y_1037_; lean_object* v___y_1038_; lean_object* v___y_1039_; lean_object* v___y_1040_; lean_object* v___y_1041_; lean_object* v___y_1075_; lean_object* v___y_1076_; lean_object* v___y_1143_; lean_object* v___x_1146_; 
v___x_1034_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg___closed__4));
v___x_1146_ = lp_TensorEngine_TensorEngine_Rules_slot___redArg(v_op_420_, v_xs_421_, v___x_1034_);
if (lean_obj_tag(v___x_1146_) == 0)
{
lean_object* v___x_1147_; 
v___x_1147_ = lean_box(0);
v___y_1143_ = v___x_1147_;
goto v___jp_1142_;
}
else
{
lean_object* v_val_1148_; 
v_val_1148_ = lean_ctor_get(v___x_1146_, 0);
lean_inc(v_val_1148_);
lean_dec_ref_known(v___x_1146_, 1);
v___y_1143_ = v_val_1148_;
goto v___jp_1142_;
}
v___jp_1035_:
{
lean_object* v___x_1043_; 
if (v_isShared_1033_ == 0)
{
lean_ctor_set(v___x_1032_, 1, v___y_1040_);
lean_ctor_set(v___x_1032_, 0, v___x_1034_);
v___x_1043_ = v___x_1032_;
goto v_reusejp_1042_;
}
else
{
lean_object* v_reuseFailAlloc_1073_; 
v_reuseFailAlloc_1073_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1073_, 0, v___x_1034_);
lean_ctor_set(v_reuseFailAlloc_1073_, 1, v___y_1040_);
v___x_1043_ = v_reuseFailAlloc_1073_;
goto v_reusejp_1042_;
}
v_reusejp_1042_:
{
lean_object* v___x_1045_; 
if (v_isShared_1016_ == 0)
{
lean_ctor_set(v___x_1015_, 1, v_fst_995_);
lean_ctor_set(v___x_1015_, 0, v___x_983_);
v___x_1045_ = v___x_1015_;
goto v_reusejp_1044_;
}
else
{
lean_object* v_reuseFailAlloc_1072_; 
v_reuseFailAlloc_1072_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1072_, 0, v___x_983_);
lean_ctor_set(v_reuseFailAlloc_1072_, 1, v_fst_995_);
v___x_1045_ = v_reuseFailAlloc_1072_;
goto v_reusejp_1044_;
}
v_reusejp_1044_:
{
lean_object* v___x_1047_; 
if (v_isShared_999_ == 0)
{
lean_ctor_set(v___x_998_, 1, v_fst_1012_);
lean_ctor_set(v___x_998_, 0, v___x_1000_);
v___x_1047_ = v___x_998_;
goto v_reusejp_1046_;
}
else
{
lean_object* v_reuseFailAlloc_1071_; 
v_reuseFailAlloc_1071_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1071_, 0, v___x_1000_);
lean_ctor_set(v_reuseFailAlloc_1071_, 1, v_fst_1012_);
v___x_1047_ = v_reuseFailAlloc_1071_;
goto v_reusejp_1046_;
}
v_reusejp_1046_:
{
lean_object* v___x_1048_; lean_object* v___x_1049_; lean_object* v___x_1050_; lean_object* v___x_1051_; lean_object* v___x_1052_; lean_object* v___x_1053_; lean_object* v___x_1054_; lean_object* v___x_1055_; lean_object* v___x_1056_; lean_object* v___x_1057_; lean_object* v___x_1058_; lean_object* v___x_1059_; lean_object* v___x_1060_; lean_object* v___x_1061_; lean_object* v___x_1062_; lean_object* v___x_1063_; lean_object* v___x_1064_; lean_object* v___x_1065_; lean_object* v___x_1066_; lean_object* v___x_1067_; lean_object* v___x_1068_; 
v___x_1048_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1048_, 0, v___x_1017_);
lean_ctor_set(v___x_1048_, 1, v_fst_1029_);
v___x_1049_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__33));
v___x_1050_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1050_, 0, v___x_1049_);
lean_ctor_set(v___x_1050_, 1, v_g_422_);
v___x_1051_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__34));
v___x_1052_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1052_, 0, v___x_1051_);
lean_ctor_set(v___x_1052_, 1, v___y_1038_);
v___x_1053_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__35));
v___x_1054_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1054_, 0, v___x_1053_);
lean_ctor_set(v___x_1054_, 1, v___y_1039_);
v___x_1055_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__36));
v___x_1056_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1056_, 0, v___x_1055_);
lean_ctor_set(v___x_1056_, 1, v___y_1037_);
v___x_1057_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__37));
v___x_1058_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1058_, 0, v___x_1057_);
lean_ctor_set(v___x_1058_, 1, v___y_1041_);
v___x_1059_ = lean_box(0);
v___x_1060_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1060_, 0, v___x_1058_);
lean_ctor_set(v___x_1060_, 1, v___x_1059_);
v___x_1061_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1061_, 0, v___x_1056_);
lean_ctor_set(v___x_1061_, 1, v___x_1060_);
v___x_1062_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1062_, 0, v___x_1054_);
lean_ctor_set(v___x_1062_, 1, v___x_1061_);
v___x_1063_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1063_, 0, v___x_1052_);
lean_ctor_set(v___x_1063_, 1, v___x_1062_);
v___x_1064_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1064_, 0, v___x_1050_);
lean_ctor_set(v___x_1064_, 1, v___x_1063_);
v___x_1065_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1065_, 0, v___x_1048_);
lean_ctor_set(v___x_1065_, 1, v___x_1064_);
v___x_1066_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1066_, 0, v___x_1047_);
lean_ctor_set(v___x_1066_, 1, v___x_1065_);
v___x_1067_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1067_, 0, v___x_1045_);
lean_ctor_set(v___x_1067_, 1, v___x_1066_);
v___x_1068_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1068_, 0, v___x_1043_);
lean_ctor_set(v___x_1068_, 1, v___x_1067_);
if (v_erase_644_ == 0)
{
lean_object* v___x_1069_; 
v___x_1069_ = lean_unsigned_to_nat(1u);
v___y_649_ = v___y_1036_;
v___y_650_ = v___x_1068_;
v___y_651_ = v___x_1069_;
goto v___jp_648_;
}
else
{
lean_object* v___x_1070_; 
v___x_1070_ = lean_unsigned_to_nat(2u);
v___y_649_ = v___y_1036_;
v___y_650_ = v___x_1068_;
v___y_651_ = v___x_1070_;
goto v___jp_648_;
}
}
}
}
}
v___jp_1074_:
{
lean_object* v___x_1077_; lean_object* v___x_1078_; 
v___x_1077_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__38));
v___x_1078_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_keySize_641_, v___x_1077_, v_snd_1030_);
if (lean_obj_tag(v___x_1078_) == 0)
{
lean_object* v_a_1079_; lean_object* v___x_1081_; uint8_t v_isShared_1082_; uint8_t v_isSharedCheck_1086_; 
lean_dec(v___y_1075_);
lean_del_object(v___x_1032_);
lean_dec(v_fst_1029_);
lean_del_object(v___x_1015_);
lean_dec(v_fst_1012_);
lean_del_object(v___x_998_);
lean_dec(v_fst_995_);
lean_dec(v_memory_643_);
lean_dec(v_valueSize_642_);
lean_dec(v_slots_640_);
lean_dec(v_g_422_);
v_a_1079_ = lean_ctor_get(v___x_1078_, 0);
v_isSharedCheck_1086_ = !lean_is_exclusive(v___x_1078_);
if (v_isSharedCheck_1086_ == 0)
{
v___x_1081_ = v___x_1078_;
v_isShared_1082_ = v_isSharedCheck_1086_;
goto v_resetjp_1080_;
}
else
{
lean_inc(v_a_1079_);
lean_dec(v___x_1078_);
v___x_1081_ = lean_box(0);
v_isShared_1082_ = v_isSharedCheck_1086_;
goto v_resetjp_1080_;
}
v_resetjp_1080_:
{
lean_object* v___x_1084_; 
if (v_isShared_1082_ == 0)
{
v___x_1084_ = v___x_1081_;
goto v_reusejp_1083_;
}
else
{
lean_object* v_reuseFailAlloc_1085_; 
v_reuseFailAlloc_1085_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1085_, 0, v_a_1079_);
v___x_1084_ = v_reuseFailAlloc_1085_;
goto v_reusejp_1083_;
}
v_reusejp_1083_:
{
return v___x_1084_;
}
}
}
else
{
lean_object* v_a_1087_; lean_object* v_fst_1088_; lean_object* v_snd_1089_; lean_object* v___x_1090_; 
v_a_1087_ = lean_ctor_get(v___x_1078_, 0);
lean_inc(v_a_1087_);
lean_dec_ref_known(v___x_1078_, 1);
v_fst_1088_ = lean_ctor_get(v_a_1087_, 0);
lean_inc(v_fst_1088_);
v_snd_1089_ = lean_ctor_get(v_a_1087_, 1);
lean_inc(v_snd_1089_);
lean_dec(v_a_1087_);
lean_inc_ref(v___y_1076_);
v___x_1090_ = lp_TensorEngine_TensorEngine_Rules_alignedGain(v_fst_1088_, v___y_1076_, v_snd_1089_);
if (lean_obj_tag(v___x_1090_) == 0)
{
lean_object* v_a_1091_; lean_object* v___x_1093_; uint8_t v_isShared_1094_; uint8_t v_isSharedCheck_1098_; 
lean_dec(v___y_1075_);
lean_del_object(v___x_1032_);
lean_dec(v_fst_1029_);
lean_del_object(v___x_1015_);
lean_dec(v_fst_1012_);
lean_del_object(v___x_998_);
lean_dec(v_fst_995_);
lean_dec(v_memory_643_);
lean_dec(v_valueSize_642_);
lean_dec(v_slots_640_);
lean_dec(v_g_422_);
v_a_1091_ = lean_ctor_get(v___x_1090_, 0);
v_isSharedCheck_1098_ = !lean_is_exclusive(v___x_1090_);
if (v_isSharedCheck_1098_ == 0)
{
v___x_1093_ = v___x_1090_;
v_isShared_1094_ = v_isSharedCheck_1098_;
goto v_resetjp_1092_;
}
else
{
lean_inc(v_a_1091_);
lean_dec(v___x_1090_);
v___x_1093_ = lean_box(0);
v_isShared_1094_ = v_isSharedCheck_1098_;
goto v_resetjp_1092_;
}
v_resetjp_1092_:
{
lean_object* v___x_1096_; 
if (v_isShared_1094_ == 0)
{
v___x_1096_ = v___x_1093_;
goto v_reusejp_1095_;
}
else
{
lean_object* v_reuseFailAlloc_1097_; 
v_reuseFailAlloc_1097_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1097_, 0, v_a_1091_);
v___x_1096_ = v_reuseFailAlloc_1097_;
goto v_reusejp_1095_;
}
v_reusejp_1095_:
{
return v___x_1096_;
}
}
}
else
{
lean_object* v_a_1099_; lean_object* v_fst_1100_; lean_object* v_snd_1101_; lean_object* v___x_1102_; lean_object* v___x_1103_; 
v_a_1099_ = lean_ctor_get(v___x_1090_, 0);
lean_inc(v_a_1099_);
lean_dec_ref_known(v___x_1090_, 1);
v_fst_1100_ = lean_ctor_get(v_a_1099_, 0);
lean_inc(v_fst_1100_);
v_snd_1101_ = lean_ctor_get(v_a_1099_, 1);
lean_inc(v_snd_1101_);
lean_dec(v_a_1099_);
v___x_1102_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__39));
v___x_1103_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_valueSize_642_, v___x_1102_, v_snd_1101_);
if (lean_obj_tag(v___x_1103_) == 0)
{
lean_object* v_a_1104_; lean_object* v___x_1106_; uint8_t v_isShared_1107_; uint8_t v_isSharedCheck_1111_; 
lean_dec(v_fst_1100_);
lean_dec(v___y_1075_);
lean_del_object(v___x_1032_);
lean_dec(v_fst_1029_);
lean_del_object(v___x_1015_);
lean_dec(v_fst_1012_);
lean_del_object(v___x_998_);
lean_dec(v_fst_995_);
lean_dec(v_memory_643_);
lean_dec(v_slots_640_);
lean_dec(v_g_422_);
v_a_1104_ = lean_ctor_get(v___x_1103_, 0);
v_isSharedCheck_1111_ = !lean_is_exclusive(v___x_1103_);
if (v_isSharedCheck_1111_ == 0)
{
v___x_1106_ = v___x_1103_;
v_isShared_1107_ = v_isSharedCheck_1111_;
goto v_resetjp_1105_;
}
else
{
lean_inc(v_a_1104_);
lean_dec(v___x_1103_);
v___x_1106_ = lean_box(0);
v_isShared_1107_ = v_isSharedCheck_1111_;
goto v_resetjp_1105_;
}
v_resetjp_1105_:
{
lean_object* v___x_1109_; 
if (v_isShared_1107_ == 0)
{
v___x_1109_ = v___x_1106_;
goto v_reusejp_1108_;
}
else
{
lean_object* v_reuseFailAlloc_1110_; 
v_reuseFailAlloc_1110_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1110_, 0, v_a_1104_);
v___x_1109_ = v_reuseFailAlloc_1110_;
goto v_reusejp_1108_;
}
v_reusejp_1108_:
{
return v___x_1109_;
}
}
}
else
{
lean_object* v_a_1112_; lean_object* v_fst_1113_; lean_object* v_snd_1114_; lean_object* v___x_1115_; 
v_a_1112_ = lean_ctor_get(v___x_1103_, 0);
lean_inc(v_a_1112_);
lean_dec_ref_known(v___x_1103_, 1);
v_fst_1113_ = lean_ctor_get(v_a_1112_, 0);
lean_inc(v_fst_1113_);
v_snd_1114_ = lean_ctor_get(v_a_1112_, 1);
lean_inc(v_snd_1114_);
lean_dec(v_a_1112_);
lean_inc_ref(v___y_1076_);
v___x_1115_ = lp_TensorEngine_TensorEngine_Rules_alignedGain(v_fst_1113_, v___y_1076_, v_snd_1114_);
if (lean_obj_tag(v___x_1115_) == 0)
{
lean_object* v_a_1116_; lean_object* v___x_1118_; uint8_t v_isShared_1119_; uint8_t v_isSharedCheck_1123_; 
lean_dec(v_fst_1100_);
lean_dec(v___y_1075_);
lean_del_object(v___x_1032_);
lean_dec(v_fst_1029_);
lean_del_object(v___x_1015_);
lean_dec(v_fst_1012_);
lean_del_object(v___x_998_);
lean_dec(v_fst_995_);
lean_dec(v_memory_643_);
lean_dec(v_slots_640_);
lean_dec(v_g_422_);
v_a_1116_ = lean_ctor_get(v___x_1115_, 0);
v_isSharedCheck_1123_ = !lean_is_exclusive(v___x_1115_);
if (v_isSharedCheck_1123_ == 0)
{
v___x_1118_ = v___x_1115_;
v_isShared_1119_ = v_isSharedCheck_1123_;
goto v_resetjp_1117_;
}
else
{
lean_inc(v_a_1116_);
lean_dec(v___x_1115_);
v___x_1118_ = lean_box(0);
v_isShared_1119_ = v_isSharedCheck_1123_;
goto v_resetjp_1117_;
}
v_resetjp_1117_:
{
lean_object* v___x_1121_; 
if (v_isShared_1119_ == 0)
{
v___x_1121_ = v___x_1118_;
goto v_reusejp_1120_;
}
else
{
lean_object* v_reuseFailAlloc_1122_; 
v_reuseFailAlloc_1122_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1122_, 0, v_a_1116_);
v___x_1121_ = v_reuseFailAlloc_1122_;
goto v_reusejp_1120_;
}
v_reusejp_1120_:
{
return v___x_1121_;
}
}
}
else
{
lean_object* v_a_1124_; lean_object* v_fst_1125_; lean_object* v_snd_1126_; lean_object* v___x_1127_; lean_object* v___x_1128_; 
v_a_1124_ = lean_ctor_get(v___x_1115_, 0);
lean_inc(v_a_1124_);
lean_dec_ref_known(v___x_1115_, 1);
v_fst_1125_ = lean_ctor_get(v_a_1124_, 0);
lean_inc(v_fst_1125_);
v_snd_1126_ = lean_ctor_get(v_a_1124_, 1);
lean_inc(v_snd_1126_);
lean_dec(v_a_1124_);
v___x_1127_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__40));
v___x_1128_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_memory_643_, v___x_1127_, v_snd_1126_);
if (lean_obj_tag(v___x_1128_) == 0)
{
lean_object* v_a_1129_; lean_object* v___x_1131_; uint8_t v_isShared_1132_; uint8_t v_isSharedCheck_1136_; 
lean_dec(v_fst_1125_);
lean_dec(v_fst_1100_);
lean_dec(v___y_1075_);
lean_del_object(v___x_1032_);
lean_dec(v_fst_1029_);
lean_del_object(v___x_1015_);
lean_dec(v_fst_1012_);
lean_del_object(v___x_998_);
lean_dec(v_fst_995_);
lean_dec(v_slots_640_);
lean_dec(v_g_422_);
v_a_1129_ = lean_ctor_get(v___x_1128_, 0);
v_isSharedCheck_1136_ = !lean_is_exclusive(v___x_1128_);
if (v_isSharedCheck_1136_ == 0)
{
v___x_1131_ = v___x_1128_;
v_isShared_1132_ = v_isSharedCheck_1136_;
goto v_resetjp_1130_;
}
else
{
lean_inc(v_a_1129_);
lean_dec(v___x_1128_);
v___x_1131_ = lean_box(0);
v_isShared_1132_ = v_isSharedCheck_1136_;
goto v_resetjp_1130_;
}
v_resetjp_1130_:
{
lean_object* v___x_1134_; 
if (v_isShared_1132_ == 0)
{
v___x_1134_ = v___x_1131_;
goto v_reusejp_1133_;
}
else
{
lean_object* v_reuseFailAlloc_1135_; 
v_reuseFailAlloc_1135_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1135_, 0, v_a_1129_);
v___x_1134_ = v_reuseFailAlloc_1135_;
goto v_reusejp_1133_;
}
v_reusejp_1133_:
{
return v___x_1134_;
}
}
}
else
{
lean_object* v_a_1137_; lean_object* v_fst_1138_; lean_object* v_snd_1139_; lean_object* v___x_1140_; 
v_a_1137_ = lean_ctor_get(v___x_1128_, 0);
lean_inc(v_a_1137_);
lean_dec_ref_known(v___x_1128_, 1);
v_fst_1138_ = lean_ctor_get(v_a_1137_, 0);
lean_inc(v_fst_1138_);
v_snd_1139_ = lean_ctor_get(v_a_1137_, 1);
lean_inc(v_snd_1139_);
lean_dec(v_a_1137_);
v___x_1140_ = lp_TensorEngine_TensorEngine_Rules_memoryGain(v_fst_1138_, v___y_1076_);
if (v_scalarDecay_645_ == 0)
{
lean_object* v___x_1141_; 
v___x_1141_ = lean_box(0);
v___y_1036_ = v_snd_1139_;
v___y_1037_ = v___x_1140_;
v___y_1038_ = v_fst_1100_;
v___y_1039_ = v_fst_1125_;
v___y_1040_ = v___y_1075_;
v___y_1041_ = v___x_1141_;
goto v___jp_1035_;
}
else
{
lean_inc(v_fst_1100_);
v___y_1036_ = v_snd_1139_;
v___y_1037_ = v___x_1140_;
v___y_1038_ = v_fst_1100_;
v___y_1039_ = v_fst_1125_;
v___y_1040_ = v___y_1075_;
v___y_1041_ = v_fst_1100_;
goto v___jp_1035_;
}
}
}
}
}
}
}
v___jp_1142_:
{
if (v_training_660_ == 0)
{
lean_object* v___x_1144_; 
v___x_1144_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__32));
v___y_1075_ = v___y_1143_;
v___y_1076_ = v___x_1144_;
goto v___jp_1074_;
}
else
{
lean_object* v___x_1145_; 
v___x_1145_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__7));
v___y_1075_ = v___y_1143_;
v___y_1076_ = v___x_1145_;
goto v___jp_1074_;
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
lean_object* v___x_1152_; lean_object* v___x_1153_; 
lean_inc(v_rows_632_);
lean_dec(v_memory_643_);
lean_dec(v_valueSize_642_);
lean_dec(v_keySize_641_);
lean_dec(v_slots_640_);
lean_dec(v_factor_424_);
lean_dec(v_xs_421_);
lean_dec_ref(v_op_420_);
v___x_1152_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__41));
v___x_1153_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_rows_632_, v___x_1152_, v_a_426_);
if (lean_obj_tag(v___x_1153_) == 0)
{
lean_object* v_a_1154_; lean_object* v___x_1156_; uint8_t v_isShared_1157_; uint8_t v_isSharedCheck_1161_; 
lean_dec(v_g_422_);
v_a_1154_ = lean_ctor_get(v___x_1153_, 0);
v_isSharedCheck_1161_ = !lean_is_exclusive(v___x_1153_);
if (v_isSharedCheck_1161_ == 0)
{
v___x_1156_ = v___x_1153_;
v_isShared_1157_ = v_isSharedCheck_1161_;
goto v_resetjp_1155_;
}
else
{
lean_inc(v_a_1154_);
lean_dec(v___x_1153_);
v___x_1156_ = lean_box(0);
v_isShared_1157_ = v_isSharedCheck_1161_;
goto v_resetjp_1155_;
}
v_resetjp_1155_:
{
lean_object* v___x_1159_; 
if (v_isShared_1157_ == 0)
{
v___x_1159_ = v___x_1156_;
goto v_reusejp_1158_;
}
else
{
lean_object* v_reuseFailAlloc_1160_; 
v_reuseFailAlloc_1160_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1160_, 0, v_a_1154_);
v___x_1159_ = v_reuseFailAlloc_1160_;
goto v_reusejp_1158_;
}
v_reusejp_1158_:
{
return v___x_1159_;
}
}
}
else
{
lean_object* v_a_1162_; lean_object* v_fst_1163_; lean_object* v_snd_1164_; lean_object* v___x_1166_; uint8_t v_isShared_1167_; uint8_t v_isSharedCheck_1205_; 
v_a_1162_ = lean_ctor_get(v___x_1153_, 0);
lean_inc(v_a_1162_);
lean_dec_ref_known(v___x_1153_, 1);
v_fst_1163_ = lean_ctor_get(v_a_1162_, 0);
v_snd_1164_ = lean_ctor_get(v_a_1162_, 1);
v_isSharedCheck_1205_ = !lean_is_exclusive(v_a_1162_);
if (v_isSharedCheck_1205_ == 0)
{
v___x_1166_ = v_a_1162_;
v_isShared_1167_ = v_isSharedCheck_1205_;
goto v_resetjp_1165_;
}
else
{
lean_inc(v_snd_1164_);
lean_inc(v_fst_1163_);
lean_dec(v_a_1162_);
v___x_1166_ = lean_box(0);
v_isShared_1167_ = v_isSharedCheck_1205_;
goto v_resetjp_1165_;
}
v_resetjp_1165_:
{
lean_object* v___x_1168_; lean_object* v___x_1169_; lean_object* v___x_1171_; 
v___x_1168_ = lp_TensorEngine_TensorEngine_Rules_Claims_SINKHORN__STEP__DERIVATIVE;
v___x_1169_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg___closed__3));
if (v_isShared_1167_ == 0)
{
lean_ctor_set(v___x_1166_, 1, v_g_422_);
lean_ctor_set(v___x_1166_, 0, v___x_1169_);
v___x_1171_ = v___x_1166_;
goto v_reusejp_1170_;
}
else
{
lean_object* v_reuseFailAlloc_1204_; 
v_reuseFailAlloc_1204_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1204_, 0, v___x_1169_);
lean_ctor_set(v_reuseFailAlloc_1204_, 1, v_g_422_);
v___x_1171_ = v_reuseFailAlloc_1204_;
goto v_reusejp_1170_;
}
v_reusejp_1170_:
{
lean_object* v___x_1172_; lean_object* v___x_1173_; lean_object* v___x_1174_; lean_object* v___x_1175_; lean_object* v___x_1176_; lean_object* v___x_1177_; 
v___x_1172_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__28));
v___x_1173_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1173_, 0, v___x_1172_);
lean_ctor_set(v___x_1173_, 1, v_fst_1163_);
v___x_1174_ = lean_box(0);
v___x_1175_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1175_, 0, v___x_1173_);
lean_ctor_set(v___x_1175_, 1, v___x_1174_);
v___x_1176_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1176_, 0, v___x_1171_);
lean_ctor_set(v___x_1176_, 1, v___x_1175_);
v___x_1177_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_1168_, v___x_1176_, v_snd_1164_);
lean_dec_ref_known(v___x_1176_, 2);
if (lean_obj_tag(v___x_1177_) == 0)
{
lean_object* v_a_1178_; lean_object* v___x_1180_; uint8_t v_isShared_1181_; uint8_t v_isSharedCheck_1185_; 
v_a_1178_ = lean_ctor_get(v___x_1177_, 0);
v_isSharedCheck_1185_ = !lean_is_exclusive(v___x_1177_);
if (v_isSharedCheck_1185_ == 0)
{
v___x_1180_ = v___x_1177_;
v_isShared_1181_ = v_isSharedCheck_1185_;
goto v_resetjp_1179_;
}
else
{
lean_inc(v_a_1178_);
lean_dec(v___x_1177_);
v___x_1180_ = lean_box(0);
v_isShared_1181_ = v_isSharedCheck_1185_;
goto v_resetjp_1179_;
}
v_resetjp_1179_:
{
lean_object* v___x_1183_; 
if (v_isShared_1181_ == 0)
{
v___x_1183_ = v___x_1180_;
goto v_reusejp_1182_;
}
else
{
lean_object* v_reuseFailAlloc_1184_; 
v_reuseFailAlloc_1184_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1184_, 0, v_a_1178_);
v___x_1183_ = v_reuseFailAlloc_1184_;
goto v_reusejp_1182_;
}
v_reusejp_1182_:
{
return v___x_1183_;
}
}
}
else
{
lean_object* v_a_1186_; lean_object* v___x_1188_; uint8_t v_isShared_1189_; uint8_t v_isSharedCheck_1203_; 
v_a_1186_ = lean_ctor_get(v___x_1177_, 0);
v_isSharedCheck_1203_ = !lean_is_exclusive(v___x_1177_);
if (v_isSharedCheck_1203_ == 0)
{
v___x_1188_ = v___x_1177_;
v_isShared_1189_ = v_isSharedCheck_1203_;
goto v_resetjp_1187_;
}
else
{
lean_inc(v_a_1186_);
lean_dec(v___x_1177_);
v___x_1188_ = lean_box(0);
v_isShared_1189_ = v_isSharedCheck_1203_;
goto v_resetjp_1187_;
}
v_resetjp_1187_:
{
lean_object* v_fst_1190_; lean_object* v_snd_1191_; lean_object* v___x_1193_; uint8_t v_isShared_1194_; uint8_t v_isSharedCheck_1202_; 
v_fst_1190_ = lean_ctor_get(v_a_1186_, 0);
v_snd_1191_ = lean_ctor_get(v_a_1186_, 1);
v_isSharedCheck_1202_ = !lean_is_exclusive(v_a_1186_);
if (v_isSharedCheck_1202_ == 0)
{
v___x_1193_ = v_a_1186_;
v_isShared_1194_ = v_isSharedCheck_1202_;
goto v_resetjp_1192_;
}
else
{
lean_inc(v_snd_1191_);
lean_inc(v_fst_1190_);
lean_dec(v_a_1186_);
v___x_1193_ = lean_box(0);
v_isShared_1194_ = v_isSharedCheck_1202_;
goto v_resetjp_1192_;
}
v_resetjp_1192_:
{
lean_object* v___x_1195_; lean_object* v___x_1197_; 
v___x_1195_ = lp_TensorEngine_TensorEngine_Rules_backward___lam__0(v_fst_1190_);
if (v_isShared_1194_ == 0)
{
lean_ctor_set(v___x_1193_, 0, v___x_1195_);
v___x_1197_ = v___x_1193_;
goto v_reusejp_1196_;
}
else
{
lean_object* v_reuseFailAlloc_1201_; 
v_reuseFailAlloc_1201_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1201_, 0, v___x_1195_);
lean_ctor_set(v_reuseFailAlloc_1201_, 1, v_snd_1191_);
v___x_1197_ = v_reuseFailAlloc_1201_;
goto v_reusejp_1196_;
}
v_reusejp_1196_:
{
lean_object* v___x_1199_; 
if (v_isShared_1189_ == 0)
{
lean_ctor_set(v___x_1188_, 0, v___x_1197_);
v___x_1199_ = v___x_1188_;
goto v_reusejp_1198_;
}
else
{
lean_object* v_reuseFailAlloc_1200_; 
v_reuseFailAlloc_1200_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1200_, 0, v___x_1197_);
v___x_1199_ = v_reuseFailAlloc_1200_;
goto v_reusejp_1198_;
}
v_reusejp_1198_:
{
return v___x_1199_;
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
lean_object* v___x_1206_; lean_object* v___x_1207_; 
lean_inc(v_outputSize_639_);
v___x_1206_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__42));
lean_inc(v_top_631_);
v___x_1207_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_top_631_, v___x_1206_, v_a_426_);
if (lean_obj_tag(v___x_1207_) == 0)
{
lean_object* v_a_1208_; lean_object* v___x_1210_; uint8_t v_isShared_1211_; uint8_t v_isSharedCheck_1215_; 
lean_dec(v_outputSize_639_);
lean_dec(v_factor_424_);
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
lean_dec_ref(v_op_420_);
v_a_1208_ = lean_ctor_get(v___x_1207_, 0);
v_isSharedCheck_1215_ = !lean_is_exclusive(v___x_1207_);
if (v_isSharedCheck_1215_ == 0)
{
v___x_1210_ = v___x_1207_;
v_isShared_1211_ = v_isSharedCheck_1215_;
goto v_resetjp_1209_;
}
else
{
lean_inc(v_a_1208_);
lean_dec(v___x_1207_);
v___x_1210_ = lean_box(0);
v_isShared_1211_ = v_isSharedCheck_1215_;
goto v_resetjp_1209_;
}
v_resetjp_1209_:
{
lean_object* v___x_1213_; 
if (v_isShared_1211_ == 0)
{
v___x_1213_ = v___x_1210_;
goto v_reusejp_1212_;
}
else
{
lean_object* v_reuseFailAlloc_1214_; 
v_reuseFailAlloc_1214_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1214_, 0, v_a_1208_);
v___x_1213_ = v_reuseFailAlloc_1214_;
goto v_reusejp_1212_;
}
v_reusejp_1212_:
{
return v___x_1213_;
}
}
}
else
{
lean_object* v_a_1216_; lean_object* v_fst_1217_; lean_object* v_snd_1218_; lean_object* v___x_1220_; uint8_t v_isShared_1221_; uint8_t v_isSharedCheck_1436_; 
v_a_1216_ = lean_ctor_get(v___x_1207_, 0);
lean_inc(v_a_1216_);
lean_dec_ref_known(v___x_1207_, 1);
v_fst_1217_ = lean_ctor_get(v_a_1216_, 0);
v_snd_1218_ = lean_ctor_get(v_a_1216_, 1);
v_isSharedCheck_1436_ = !lean_is_exclusive(v_a_1216_);
if (v_isSharedCheck_1436_ == 0)
{
v___x_1220_ = v_a_1216_;
v_isShared_1221_ = v_isSharedCheck_1436_;
goto v_resetjp_1219_;
}
else
{
lean_inc(v_snd_1218_);
lean_inc(v_fst_1217_);
lean_dec(v_a_1216_);
v___x_1220_ = lean_box(0);
v_isShared_1221_ = v_isSharedCheck_1436_;
goto v_resetjp_1219_;
}
v_resetjp_1219_:
{
lean_object* v___x_1222_; lean_object* v___x_1223_; lean_object* v___x_1224_; 
v___x_1222_ = lean_unsigned_to_nat(0u);
v___x_1223_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__43));
v___x_1224_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_inputSizes_638_, v___x_1222_, v___x_1223_, v_snd_1218_);
if (lean_obj_tag(v___x_1224_) == 0)
{
lean_object* v_a_1225_; lean_object* v___x_1227_; uint8_t v_isShared_1228_; uint8_t v_isSharedCheck_1232_; 
lean_del_object(v___x_1220_);
lean_dec(v_fst_1217_);
lean_dec(v_outputSize_639_);
lean_dec(v_factor_424_);
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
lean_dec_ref(v_op_420_);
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
lean_object* v_a_1233_; lean_object* v_fst_1234_; lean_object* v_snd_1235_; lean_object* v___x_1237_; uint8_t v_isShared_1238_; uint8_t v_isSharedCheck_1435_; 
v_a_1233_ = lean_ctor_get(v___x_1224_, 0);
lean_inc(v_a_1233_);
lean_dec_ref_known(v___x_1224_, 1);
v_fst_1234_ = lean_ctor_get(v_a_1233_, 0);
v_snd_1235_ = lean_ctor_get(v_a_1233_, 1);
v_isSharedCheck_1435_ = !lean_is_exclusive(v_a_1233_);
if (v_isSharedCheck_1435_ == 0)
{
v___x_1237_ = v_a_1233_;
v_isShared_1238_ = v_isSharedCheck_1435_;
goto v_resetjp_1236_;
}
else
{
lean_inc(v_snd_1235_);
lean_inc(v_fst_1234_);
lean_dec(v_a_1233_);
v___x_1237_ = lean_box(0);
v_isShared_1238_ = v_isSharedCheck_1435_;
goto v_resetjp_1236_;
}
v_resetjp_1236_:
{
lean_object* v___x_1239_; lean_object* v___x_1240_; 
v___x_1239_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__2));
v___x_1240_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_421_, v___x_1222_, v___x_1239_, v_snd_1235_);
if (lean_obj_tag(v___x_1240_) == 0)
{
lean_object* v_a_1241_; lean_object* v___x_1243_; uint8_t v_isShared_1244_; uint8_t v_isSharedCheck_1248_; 
lean_del_object(v___x_1237_);
lean_dec(v_fst_1234_);
lean_del_object(v___x_1220_);
lean_dec(v_fst_1217_);
lean_dec(v_outputSize_639_);
lean_dec(v_factor_424_);
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
lean_dec_ref(v_op_420_);
v_a_1241_ = lean_ctor_get(v___x_1240_, 0);
v_isSharedCheck_1248_ = !lean_is_exclusive(v___x_1240_);
if (v_isSharedCheck_1248_ == 0)
{
v___x_1243_ = v___x_1240_;
v_isShared_1244_ = v_isSharedCheck_1248_;
goto v_resetjp_1242_;
}
else
{
lean_inc(v_a_1241_);
lean_dec(v___x_1240_);
v___x_1243_ = lean_box(0);
v_isShared_1244_ = v_isSharedCheck_1248_;
goto v_resetjp_1242_;
}
v_resetjp_1242_:
{
lean_object* v___x_1246_; 
if (v_isShared_1244_ == 0)
{
v___x_1246_ = v___x_1243_;
goto v_reusejp_1245_;
}
else
{
lean_object* v_reuseFailAlloc_1247_; 
v_reuseFailAlloc_1247_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1247_, 0, v_a_1241_);
v___x_1246_ = v_reuseFailAlloc_1247_;
goto v_reusejp_1245_;
}
v_reusejp_1245_:
{
return v___x_1246_;
}
}
}
else
{
lean_object* v_a_1249_; lean_object* v_fst_1250_; lean_object* v_snd_1251_; lean_object* v___x_1253_; uint8_t v_isShared_1254_; uint8_t v_isSharedCheck_1434_; 
v_a_1249_ = lean_ctor_get(v___x_1240_, 0);
lean_inc(v_a_1249_);
lean_dec_ref_known(v___x_1240_, 1);
v_fst_1250_ = lean_ctor_get(v_a_1249_, 0);
v_snd_1251_ = lean_ctor_get(v_a_1249_, 1);
v_isSharedCheck_1434_ = !lean_is_exclusive(v_a_1249_);
if (v_isSharedCheck_1434_ == 0)
{
v___x_1253_ = v_a_1249_;
v_isShared_1254_ = v_isSharedCheck_1434_;
goto v_resetjp_1252_;
}
else
{
lean_inc(v_snd_1251_);
lean_inc(v_fst_1250_);
lean_dec(v_a_1249_);
v___x_1253_ = lean_box(0);
v_isShared_1254_ = v_isSharedCheck_1434_;
goto v_resetjp_1252_;
}
v_resetjp_1252_:
{
lean_object* v___x_1255_; 
v___x_1255_ = lp_TensorEngine_TensorEngine_Rules_routeWeights(v_op_420_, v_fst_1250_, v_snd_1251_);
if (lean_obj_tag(v___x_1255_) == 0)
{
lean_object* v_a_1256_; lean_object* v___x_1258_; uint8_t v_isShared_1259_; uint8_t v_isSharedCheck_1263_; 
lean_del_object(v___x_1253_);
lean_del_object(v___x_1237_);
lean_dec(v_fst_1234_);
lean_del_object(v___x_1220_);
lean_dec(v_fst_1217_);
lean_dec(v_outputSize_639_);
lean_dec(v_factor_424_);
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
v_a_1256_ = lean_ctor_get(v___x_1255_, 0);
v_isSharedCheck_1263_ = !lean_is_exclusive(v___x_1255_);
if (v_isSharedCheck_1263_ == 0)
{
v___x_1258_ = v___x_1255_;
v_isShared_1259_ = v_isSharedCheck_1263_;
goto v_resetjp_1257_;
}
else
{
lean_inc(v_a_1256_);
lean_dec(v___x_1255_);
v___x_1258_ = lean_box(0);
v_isShared_1259_ = v_isSharedCheck_1263_;
goto v_resetjp_1257_;
}
v_resetjp_1257_:
{
lean_object* v___x_1261_; 
if (v_isShared_1259_ == 0)
{
v___x_1261_ = v___x_1258_;
goto v_reusejp_1260_;
}
else
{
lean_object* v_reuseFailAlloc_1262_; 
v_reuseFailAlloc_1262_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1262_, 0, v_a_1256_);
v___x_1261_ = v_reuseFailAlloc_1262_;
goto v_reusejp_1260_;
}
v_reusejp_1260_:
{
return v___x_1261_;
}
}
}
else
{
lean_object* v_a_1264_; lean_object* v_fst_1265_; lean_object* v_snd_1266_; lean_object* v___x_1268_; uint8_t v_isShared_1269_; uint8_t v_isSharedCheck_1433_; 
v_a_1264_ = lean_ctor_get(v___x_1255_, 0);
lean_inc(v_a_1264_);
lean_dec_ref_known(v___x_1255_, 1);
v_fst_1265_ = lean_ctor_get(v_a_1264_, 0);
v_snd_1266_ = lean_ctor_get(v_a_1264_, 1);
v_isSharedCheck_1433_ = !lean_is_exclusive(v_a_1264_);
if (v_isSharedCheck_1433_ == 0)
{
v___x_1268_ = v_a_1264_;
v_isShared_1269_ = v_isSharedCheck_1433_;
goto v_resetjp_1267_;
}
else
{
lean_inc(v_snd_1266_);
lean_inc(v_fst_1265_);
lean_dec(v_a_1264_);
v___x_1268_ = lean_box(0);
v_isShared_1269_ = v_isSharedCheck_1433_;
goto v_resetjp_1267_;
}
v_resetjp_1267_:
{
lean_object* v_fst_1270_; lean_object* v_snd_1271_; lean_object* v___x_1273_; uint8_t v_isShared_1274_; uint8_t v_isSharedCheck_1432_; 
v_fst_1270_ = lean_ctor_get(v_fst_1265_, 0);
v_snd_1271_ = lean_ctor_get(v_fst_1265_, 1);
v_isSharedCheck_1432_ = !lean_is_exclusive(v_fst_1265_);
if (v_isSharedCheck_1432_ == 0)
{
v___x_1273_ = v_fst_1265_;
v_isShared_1274_ = v_isSharedCheck_1432_;
goto v_resetjp_1272_;
}
else
{
lean_inc(v_snd_1271_);
lean_inc(v_fst_1270_);
lean_dec(v_fst_1265_);
v___x_1273_ = lean_box(0);
v_isShared_1274_ = v_isSharedCheck_1432_;
goto v_resetjp_1272_;
}
v_resetjp_1272_:
{
lean_object* v___x_1275_; lean_object* v___x_1276_; 
v___x_1275_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__0));
lean_inc(v_factor_424_);
v___x_1276_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_factor_424_, v___x_1275_, v_snd_1266_);
if (lean_obj_tag(v___x_1276_) == 0)
{
lean_object* v_a_1277_; lean_object* v___x_1279_; uint8_t v_isShared_1280_; uint8_t v_isSharedCheck_1284_; 
lean_del_object(v___x_1273_);
lean_dec(v_snd_1271_);
lean_dec(v_fst_1270_);
lean_del_object(v___x_1268_);
lean_del_object(v___x_1253_);
lean_del_object(v___x_1237_);
lean_dec(v_fst_1234_);
lean_del_object(v___x_1220_);
lean_dec(v_fst_1217_);
lean_dec(v_outputSize_639_);
lean_dec(v_factor_424_);
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
v_a_1277_ = lean_ctor_get(v___x_1276_, 0);
v_isSharedCheck_1284_ = !lean_is_exclusive(v___x_1276_);
if (v_isSharedCheck_1284_ == 0)
{
v___x_1279_ = v___x_1276_;
v_isShared_1280_ = v_isSharedCheck_1284_;
goto v_resetjp_1278_;
}
else
{
lean_inc(v_a_1277_);
lean_dec(v___x_1276_);
v___x_1279_ = lean_box(0);
v_isShared_1280_ = v_isSharedCheck_1284_;
goto v_resetjp_1278_;
}
v_resetjp_1278_:
{
lean_object* v___x_1282_; 
if (v_isShared_1280_ == 0)
{
v___x_1282_ = v___x_1279_;
goto v_reusejp_1281_;
}
else
{
lean_object* v_reuseFailAlloc_1283_; 
v_reuseFailAlloc_1283_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1283_, 0, v_a_1277_);
v___x_1282_ = v_reuseFailAlloc_1283_;
goto v_reusejp_1281_;
}
v_reusejp_1281_:
{
return v___x_1282_;
}
}
}
else
{
lean_object* v_a_1285_; lean_object* v_fst_1286_; lean_object* v_snd_1287_; lean_object* v___x_1289_; uint8_t v_isShared_1290_; uint8_t v_isSharedCheck_1431_; 
v_a_1285_ = lean_ctor_get(v___x_1276_, 0);
lean_inc(v_a_1285_);
lean_dec_ref_known(v___x_1276_, 1);
v_fst_1286_ = lean_ctor_get(v_a_1285_, 0);
v_snd_1287_ = lean_ctor_get(v_a_1285_, 1);
v_isSharedCheck_1431_ = !lean_is_exclusive(v_a_1285_);
if (v_isSharedCheck_1431_ == 0)
{
v___x_1289_ = v_a_1285_;
v_isShared_1290_ = v_isSharedCheck_1431_;
goto v_resetjp_1288_;
}
else
{
lean_inc(v_snd_1287_);
lean_inc(v_fst_1286_);
lean_dec(v_a_1285_);
v___x_1289_ = lean_box(0);
v_isShared_1290_ = v_isSharedCheck_1431_;
goto v_resetjp_1288_;
}
v_resetjp_1288_:
{
lean_object* v___x_1291_; lean_object* v___x_1292_; lean_object* v___x_1294_; 
v___x_1291_ = lp_TensorEngine_TensorEngine_Rules_Claims_ROUTE__BACKWARD__VALUES;
v___x_1292_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__44));
if (v_isShared_1290_ == 0)
{
lean_ctor_set(v___x_1289_, 1, v_fst_1286_);
lean_ctor_set(v___x_1289_, 0, v___x_1292_);
v___x_1294_ = v___x_1289_;
goto v_reusejp_1293_;
}
else
{
lean_object* v_reuseFailAlloc_1430_; 
v_reuseFailAlloc_1430_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1430_, 0, v___x_1292_);
lean_ctor_set(v_reuseFailAlloc_1430_, 1, v_fst_1286_);
v___x_1294_ = v_reuseFailAlloc_1430_;
goto v_reusejp_1293_;
}
v_reusejp_1293_:
{
lean_object* v___x_1295_; lean_object* v___x_1297_; 
v___x_1295_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__5));
if (v_isShared_1274_ == 0)
{
lean_ctor_set(v___x_1273_, 1, v_fst_1270_);
lean_ctor_set(v___x_1273_, 0, v___x_1295_);
v___x_1297_ = v___x_1273_;
goto v_reusejp_1296_;
}
else
{
lean_object* v_reuseFailAlloc_1429_; 
v_reuseFailAlloc_1429_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1429_, 0, v___x_1295_);
lean_ctor_set(v_reuseFailAlloc_1429_, 1, v_fst_1270_);
v___x_1297_ = v_reuseFailAlloc_1429_;
goto v_reusejp_1296_;
}
v_reusejp_1296_:
{
lean_object* v___x_1298_; lean_object* v___x_1300_; 
v___x_1298_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__33));
lean_inc(v_g_422_);
if (v_isShared_1269_ == 0)
{
lean_ctor_set(v___x_1268_, 1, v_g_422_);
lean_ctor_set(v___x_1268_, 0, v___x_1298_);
v___x_1300_ = v___x_1268_;
goto v_reusejp_1299_;
}
else
{
lean_object* v_reuseFailAlloc_1428_; 
v_reuseFailAlloc_1428_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1428_, 0, v___x_1298_);
lean_ctor_set(v_reuseFailAlloc_1428_, 1, v_g_422_);
v___x_1300_ = v_reuseFailAlloc_1428_;
goto v_reusejp_1299_;
}
v_reusejp_1299_:
{
lean_object* v___x_1301_; lean_object* v___x_1303_; 
v___x_1301_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__45));
lean_inc(v_fst_1217_);
if (v_isShared_1254_ == 0)
{
lean_ctor_set(v___x_1253_, 1, v_fst_1217_);
lean_ctor_set(v___x_1253_, 0, v___x_1301_);
v___x_1303_ = v___x_1253_;
goto v_reusejp_1302_;
}
else
{
lean_object* v_reuseFailAlloc_1427_; 
v_reuseFailAlloc_1427_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1427_, 0, v___x_1301_);
lean_ctor_set(v_reuseFailAlloc_1427_, 1, v_fst_1217_);
v___x_1303_ = v_reuseFailAlloc_1427_;
goto v_reusejp_1302_;
}
v_reusejp_1302_:
{
lean_object* v___x_1304_; lean_object* v___x_1306_; 
v___x_1304_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__46));
lean_inc(v_fst_1234_);
if (v_isShared_1238_ == 0)
{
lean_ctor_set(v___x_1237_, 1, v_fst_1234_);
lean_ctor_set(v___x_1237_, 0, v___x_1304_);
v___x_1306_ = v___x_1237_;
goto v_reusejp_1305_;
}
else
{
lean_object* v_reuseFailAlloc_1426_; 
v_reuseFailAlloc_1426_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1426_, 0, v___x_1304_);
lean_ctor_set(v_reuseFailAlloc_1426_, 1, v_fst_1234_);
v___x_1306_ = v_reuseFailAlloc_1426_;
goto v_reusejp_1305_;
}
v_reusejp_1305_:
{
lean_object* v___x_1307_; lean_object* v___x_1309_; 
v___x_1307_ = lean_box(0);
if (v_isShared_1221_ == 0)
{
lean_ctor_set_tag(v___x_1220_, 1);
lean_ctor_set(v___x_1220_, 1, v___x_1307_);
lean_ctor_set(v___x_1220_, 0, v___x_1306_);
v___x_1309_ = v___x_1220_;
goto v_reusejp_1308_;
}
else
{
lean_object* v_reuseFailAlloc_1425_; 
v_reuseFailAlloc_1425_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1425_, 0, v___x_1306_);
lean_ctor_set(v_reuseFailAlloc_1425_, 1, v___x_1307_);
v___x_1309_ = v_reuseFailAlloc_1425_;
goto v_reusejp_1308_;
}
v_reusejp_1308_:
{
lean_object* v___x_1310_; lean_object* v___x_1311_; lean_object* v___x_1312_; lean_object* v___x_1313_; lean_object* v___x_1314_; 
v___x_1310_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1310_, 0, v___x_1303_);
lean_ctor_set(v___x_1310_, 1, v___x_1309_);
v___x_1311_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1311_, 0, v___x_1300_);
lean_ctor_set(v___x_1311_, 1, v___x_1310_);
v___x_1312_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1312_, 0, v___x_1297_);
lean_ctor_set(v___x_1312_, 1, v___x_1311_);
v___x_1313_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1313_, 0, v___x_1294_);
lean_ctor_set(v___x_1313_, 1, v___x_1312_);
v___x_1314_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_1291_, v___x_1313_, v_snd_1287_);
lean_dec_ref_known(v___x_1313_, 2);
if (lean_obj_tag(v___x_1314_) == 0)
{
lean_object* v_a_1315_; lean_object* v___x_1317_; uint8_t v_isShared_1318_; uint8_t v_isSharedCheck_1322_; 
lean_dec(v_snd_1271_);
lean_dec(v_fst_1234_);
lean_dec(v_fst_1217_);
lean_dec(v_outputSize_639_);
lean_dec(v_factor_424_);
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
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
lean_object* v_a_1323_; lean_object* v_fst_1324_; lean_object* v_snd_1325_; lean_object* v___x_1327_; uint8_t v_isShared_1328_; uint8_t v_isSharedCheck_1424_; 
v_a_1323_ = lean_ctor_get(v___x_1314_, 0);
lean_inc(v_a_1323_);
lean_dec_ref_known(v___x_1314_, 1);
v_fst_1324_ = lean_ctor_get(v_a_1323_, 0);
v_snd_1325_ = lean_ctor_get(v_a_1323_, 1);
v_isSharedCheck_1424_ = !lean_is_exclusive(v_a_1323_);
if (v_isSharedCheck_1424_ == 0)
{
v___x_1327_ = v_a_1323_;
v_isShared_1328_ = v_isSharedCheck_1424_;
goto v_resetjp_1326_;
}
else
{
lean_inc(v_snd_1325_);
lean_inc(v_fst_1324_);
lean_dec(v_a_1323_);
v___x_1327_ = lean_box(0);
v_isShared_1328_ = v_isSharedCheck_1424_;
goto v_resetjp_1326_;
}
v_resetjp_1326_:
{
lean_object* v_perMember_1330_; lean_object* v___y_1331_; lean_object* v___y_1367_; 
if (v_training_660_ == 0)
{
lean_object* v___x_1422_; 
v___x_1422_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__32));
v___y_1367_ = v___x_1422_;
goto v___jp_1366_;
}
else
{
lean_object* v___x_1423_; 
v___x_1423_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__7));
v___y_1367_ = v___x_1423_;
goto v___jp_1366_;
}
v___jp_1329_:
{
lean_object* v___x_1332_; 
v___x_1332_ = lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__3(v_fst_1217_, v_fst_1234_, v_perMember_1330_, v___x_1307_, v___y_1331_);
if (lean_obj_tag(v___x_1332_) == 0)
{
lean_object* v_a_1333_; lean_object* v___x_1335_; uint8_t v_isShared_1336_; uint8_t v_isSharedCheck_1340_; 
lean_del_object(v___x_1327_);
lean_dec(v_fst_1324_);
v_a_1333_ = lean_ctor_get(v___x_1332_, 0);
v_isSharedCheck_1340_ = !lean_is_exclusive(v___x_1332_);
if (v_isSharedCheck_1340_ == 0)
{
v___x_1335_ = v___x_1332_;
v_isShared_1336_ = v_isSharedCheck_1340_;
goto v_resetjp_1334_;
}
else
{
lean_inc(v_a_1333_);
lean_dec(v___x_1332_);
v___x_1335_ = lean_box(0);
v_isShared_1336_ = v_isSharedCheck_1340_;
goto v_resetjp_1334_;
}
v_resetjp_1334_:
{
lean_object* v___x_1338_; 
if (v_isShared_1336_ == 0)
{
v___x_1338_ = v___x_1335_;
goto v_reusejp_1337_;
}
else
{
lean_object* v_reuseFailAlloc_1339_; 
v_reuseFailAlloc_1339_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1339_, 0, v_a_1333_);
v___x_1338_ = v_reuseFailAlloc_1339_;
goto v_reusejp_1337_;
}
v_reusejp_1337_:
{
return v___x_1338_;
}
}
}
else
{
lean_object* v_a_1341_; lean_object* v___x_1343_; uint8_t v_isShared_1344_; uint8_t v_isSharedCheck_1365_; 
v_a_1341_ = lean_ctor_get(v___x_1332_, 0);
v_isSharedCheck_1365_ = !lean_is_exclusive(v___x_1332_);
if (v_isSharedCheck_1365_ == 0)
{
v___x_1343_ = v___x_1332_;
v_isShared_1344_ = v_isSharedCheck_1365_;
goto v_resetjp_1342_;
}
else
{
lean_inc(v_a_1341_);
lean_dec(v___x_1332_);
v___x_1343_ = lean_box(0);
v_isShared_1344_ = v_isSharedCheck_1365_;
goto v_resetjp_1342_;
}
v_resetjp_1342_:
{
lean_object* v_fst_1345_; lean_object* v_snd_1346_; lean_object* v___x_1348_; uint8_t v_isShared_1349_; uint8_t v_isSharedCheck_1364_; 
v_fst_1345_ = lean_ctor_get(v_a_1341_, 0);
v_snd_1346_ = lean_ctor_get(v_a_1341_, 1);
v_isSharedCheck_1364_ = !lean_is_exclusive(v_a_1341_);
if (v_isSharedCheck_1364_ == 0)
{
v___x_1348_ = v_a_1341_;
v_isShared_1349_ = v_isSharedCheck_1364_;
goto v_resetjp_1347_;
}
else
{
lean_inc(v_snd_1346_);
lean_inc(v_fst_1345_);
lean_dec(v_a_1341_);
v___x_1348_ = lean_box(0);
v_isShared_1349_ = v_isSharedCheck_1364_;
goto v_resetjp_1347_;
}
v_resetjp_1347_:
{
lean_object* v___x_1350_; lean_object* v___x_1351_; lean_object* v___x_1352_; lean_object* v___x_1353_; lean_object* v___x_1355_; 
v___x_1350_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg___closed__0));
v___x_1351_ = lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Rules_concat_spec__2(v_fst_1345_, v___x_1350_);
v___x_1352_ = lp_TensorEngine_TensorEngine_Rules_Exp_maxList(v___x_1351_);
v___x_1353_ = lp_TensorEngine_TensorEngine_Rules_Exp_maxList(v_fst_1324_);
if (v_isShared_1328_ == 0)
{
lean_ctor_set_tag(v___x_1327_, 1);
lean_ctor_set(v___x_1327_, 1, v___x_1307_);
lean_ctor_set(v___x_1327_, 0, v___x_1353_);
v___x_1355_ = v___x_1327_;
goto v_reusejp_1354_;
}
else
{
lean_object* v_reuseFailAlloc_1363_; 
v_reuseFailAlloc_1363_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1363_, 0, v___x_1353_);
lean_ctor_set(v_reuseFailAlloc_1363_, 1, v___x_1307_);
v___x_1355_ = v_reuseFailAlloc_1363_;
goto v_reusejp_1354_;
}
v_reusejp_1354_:
{
lean_object* v___x_1356_; lean_object* v___x_1358_; 
v___x_1356_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1356_, 0, v___x_1352_);
lean_ctor_set(v___x_1356_, 1, v___x_1355_);
if (v_isShared_1349_ == 0)
{
lean_ctor_set(v___x_1348_, 0, v___x_1356_);
v___x_1358_ = v___x_1348_;
goto v_reusejp_1357_;
}
else
{
lean_object* v_reuseFailAlloc_1362_; 
v_reuseFailAlloc_1362_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1362_, 0, v___x_1356_);
lean_ctor_set(v_reuseFailAlloc_1362_, 1, v_snd_1346_);
v___x_1358_ = v_reuseFailAlloc_1362_;
goto v_reusejp_1357_;
}
v_reusejp_1357_:
{
lean_object* v___x_1360_; 
if (v_isShared_1344_ == 0)
{
lean_ctor_set(v___x_1343_, 0, v___x_1358_);
v___x_1360_ = v___x_1343_;
goto v_reusejp_1359_;
}
else
{
lean_object* v_reuseFailAlloc_1361_; 
v_reuseFailAlloc_1361_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1361_, 0, v___x_1358_);
v___x_1360_ = v_reuseFailAlloc_1361_;
goto v_reusejp_1359_;
}
v_reusejp_1359_:
{
return v___x_1360_;
}
}
}
}
}
}
}
v___jp_1366_:
{
lean_object* v___x_1368_; 
lean_inc_ref(v___y_1367_);
v___x_1368_ = lp_TensorEngine_TensorEngine_Rules_sumGains(v_outputSize_639_, v___y_1367_, v___x_1307_, v_snd_1325_);
if (lean_obj_tag(v___x_1368_) == 0)
{
lean_object* v_a_1369_; lean_object* v___x_1371_; uint8_t v_isShared_1372_; uint8_t v_isSharedCheck_1376_; 
lean_del_object(v___x_1327_);
lean_dec(v_fst_1324_);
lean_dec(v_snd_1271_);
lean_dec(v_fst_1234_);
lean_dec(v_fst_1217_);
lean_dec(v_factor_424_);
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
v_a_1369_ = lean_ctor_get(v___x_1368_, 0);
v_isSharedCheck_1376_ = !lean_is_exclusive(v___x_1368_);
if (v_isSharedCheck_1376_ == 0)
{
v___x_1371_ = v___x_1368_;
v_isShared_1372_ = v_isSharedCheck_1376_;
goto v_resetjp_1370_;
}
else
{
lean_inc(v_a_1369_);
lean_dec(v___x_1368_);
v___x_1371_ = lean_box(0);
v_isShared_1372_ = v_isSharedCheck_1376_;
goto v_resetjp_1370_;
}
v_resetjp_1370_:
{
lean_object* v___x_1374_; 
if (v_isShared_1372_ == 0)
{
v___x_1374_ = v___x_1371_;
goto v_reusejp_1373_;
}
else
{
lean_object* v_reuseFailAlloc_1375_; 
v_reuseFailAlloc_1375_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1375_, 0, v_a_1369_);
v___x_1374_ = v_reuseFailAlloc_1375_;
goto v_reusejp_1373_;
}
v_reusejp_1373_:
{
return v___x_1374_;
}
}
}
else
{
lean_object* v_a_1377_; lean_object* v_fst_1378_; lean_object* v_snd_1379_; lean_object* v___x_1380_; 
v_a_1377_ = lean_ctor_get(v___x_1368_, 0);
lean_inc(v_a_1377_);
lean_dec_ref_known(v___x_1368_, 1);
v_fst_1378_ = lean_ctor_get(v_a_1377_, 0);
lean_inc(v_fst_1378_);
v_snd_1379_ = lean_ctor_get(v_a_1377_, 1);
lean_inc(v_snd_1379_);
lean_dec(v_a_1377_);
v___x_1380_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_factor_424_, v___x_1275_, v_snd_1379_);
if (lean_obj_tag(v___x_1380_) == 0)
{
lean_object* v_a_1381_; lean_object* v___x_1383_; uint8_t v_isShared_1384_; uint8_t v_isSharedCheck_1388_; 
lean_dec(v_fst_1378_);
lean_del_object(v___x_1327_);
lean_dec(v_fst_1324_);
lean_dec(v_snd_1271_);
lean_dec(v_fst_1234_);
lean_dec(v_fst_1217_);
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
v_a_1381_ = lean_ctor_get(v___x_1380_, 0);
v_isSharedCheck_1388_ = !lean_is_exclusive(v___x_1380_);
if (v_isSharedCheck_1388_ == 0)
{
v___x_1383_ = v___x_1380_;
v_isShared_1384_ = v_isSharedCheck_1388_;
goto v_resetjp_1382_;
}
else
{
lean_inc(v_a_1381_);
lean_dec(v___x_1380_);
v___x_1383_ = lean_box(0);
v_isShared_1384_ = v_isSharedCheck_1388_;
goto v_resetjp_1382_;
}
v_resetjp_1382_:
{
lean_object* v___x_1386_; 
if (v_isShared_1384_ == 0)
{
v___x_1386_ = v___x_1383_;
goto v_reusejp_1385_;
}
else
{
lean_object* v_reuseFailAlloc_1387_; 
v_reuseFailAlloc_1387_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1387_, 0, v_a_1381_);
v___x_1386_ = v_reuseFailAlloc_1387_;
goto v_reusejp_1385_;
}
v_reusejp_1385_:
{
return v___x_1386_;
}
}
}
else
{
lean_object* v_a_1389_; lean_object* v_fst_1390_; lean_object* v_snd_1391_; lean_object* v___x_1392_; lean_object* v___x_1393_; lean_object* v___x_1394_; 
v_a_1389_ = lean_ctor_get(v___x_1380_, 0);
lean_inc(v_a_1389_);
lean_dec_ref_known(v___x_1380_, 1);
v_fst_1390_ = lean_ctor_get(v_a_1389_, 0);
lean_inc(v_fst_1390_);
v_snd_1391_ = lean_ctor_get(v_a_1389_, 1);
lean_inc(v_snd_1391_);
lean_dec(v_a_1389_);
v___x_1392_ = lean_unsigned_to_nat(1u);
v___x_1393_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__1));
v___x_1394_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_421_, v___x_1392_, v___x_1393_, v_snd_1391_);
lean_dec(v_xs_421_);
if (lean_obj_tag(v___x_1394_) == 0)
{
lean_object* v_a_1395_; lean_object* v___x_1397_; uint8_t v_isShared_1398_; uint8_t v_isSharedCheck_1402_; 
lean_dec(v_fst_1390_);
lean_dec(v_fst_1378_);
lean_del_object(v___x_1327_);
lean_dec(v_fst_1324_);
lean_dec(v_snd_1271_);
lean_dec(v_fst_1234_);
lean_dec(v_fst_1217_);
lean_dec(v_g_422_);
v_a_1395_ = lean_ctor_get(v___x_1394_, 0);
v_isSharedCheck_1402_ = !lean_is_exclusive(v___x_1394_);
if (v_isSharedCheck_1402_ == 0)
{
v___x_1397_ = v___x_1394_;
v_isShared_1398_ = v_isSharedCheck_1402_;
goto v_resetjp_1396_;
}
else
{
lean_inc(v_a_1395_);
lean_dec(v___x_1394_);
v___x_1397_ = lean_box(0);
v_isShared_1398_ = v_isSharedCheck_1402_;
goto v_resetjp_1396_;
}
v_resetjp_1396_:
{
lean_object* v___x_1400_; 
if (v_isShared_1398_ == 0)
{
v___x_1400_ = v___x_1397_;
goto v_reusejp_1399_;
}
else
{
lean_object* v_reuseFailAlloc_1401_; 
v_reuseFailAlloc_1401_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1401_, 0, v_a_1395_);
v___x_1400_ = v_reuseFailAlloc_1401_;
goto v_reusejp_1399_;
}
v_reusejp_1399_:
{
return v___x_1400_;
}
}
}
else
{
lean_object* v_a_1403_; lean_object* v_fst_1404_; lean_object* v_snd_1405_; lean_object* v___x_1406_; 
v_a_1403_ = lean_ctor_get(v___x_1394_, 0);
lean_inc(v_a_1403_);
lean_dec_ref_known(v___x_1394_, 1);
v_fst_1404_ = lean_ctor_get(v_a_1403_, 0);
lean_inc(v_fst_1404_);
v_snd_1405_ = lean_ctor_get(v_a_1403_, 1);
lean_inc(v_snd_1405_);
lean_dec(v_a_1403_);
v___x_1406_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_backward_spec__4(v_fst_1390_, v_g_422_, v_fst_1404_, v_fst_1378_, v___x_1307_);
if (lean_obj_tag(v_snd_1271_) == 1)
{
lean_object* v_val_1407_; lean_object* v___x_1408_; 
v_val_1407_ = lean_ctor_get(v_snd_1271_, 0);
lean_inc(v_val_1407_);
lean_dec_ref_known(v_snd_1271_, 1);
v___x_1408_ = lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__5(v_val_1407_, v___x_1406_, v___x_1307_, v_snd_1405_);
if (lean_obj_tag(v___x_1408_) == 0)
{
lean_object* v_a_1409_; lean_object* v___x_1411_; uint8_t v_isShared_1412_; uint8_t v_isSharedCheck_1416_; 
lean_del_object(v___x_1327_);
lean_dec(v_fst_1324_);
lean_dec(v_fst_1234_);
lean_dec(v_fst_1217_);
v_a_1409_ = lean_ctor_get(v___x_1408_, 0);
v_isSharedCheck_1416_ = !lean_is_exclusive(v___x_1408_);
if (v_isSharedCheck_1416_ == 0)
{
v___x_1411_ = v___x_1408_;
v_isShared_1412_ = v_isSharedCheck_1416_;
goto v_resetjp_1410_;
}
else
{
lean_inc(v_a_1409_);
lean_dec(v___x_1408_);
v___x_1411_ = lean_box(0);
v_isShared_1412_ = v_isSharedCheck_1416_;
goto v_resetjp_1410_;
}
v_resetjp_1410_:
{
lean_object* v___x_1414_; 
if (v_isShared_1412_ == 0)
{
v___x_1414_ = v___x_1411_;
goto v_reusejp_1413_;
}
else
{
lean_object* v_reuseFailAlloc_1415_; 
v_reuseFailAlloc_1415_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1415_, 0, v_a_1409_);
v___x_1414_ = v_reuseFailAlloc_1415_;
goto v_reusejp_1413_;
}
v_reusejp_1413_:
{
return v___x_1414_;
}
}
}
else
{
lean_object* v_a_1417_; lean_object* v_fst_1418_; lean_object* v_snd_1419_; lean_object* v___x_1420_; lean_object* v___x_1421_; 
v_a_1417_ = lean_ctor_get(v___x_1408_, 0);
lean_inc(v_a_1417_);
lean_dec_ref_known(v___x_1408_, 1);
v_fst_1418_ = lean_ctor_get(v_a_1417_, 0);
lean_inc(v_fst_1418_);
v_snd_1419_ = lean_ctor_get(v_a_1417_, 1);
lean_inc(v_snd_1419_);
lean_dec(v_a_1417_);
v___x_1420_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg___closed__0));
v___x_1421_ = lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Rules_concat_spec__2(v_fst_1418_, v___x_1420_);
v_perMember_1330_ = v___x_1421_;
v___y_1331_ = v_snd_1419_;
goto v___jp_1329_;
}
}
else
{
lean_dec(v_snd_1271_);
v_perMember_1330_ = v___x_1406_;
v___y_1331_ = v_snd_1405_;
goto v___jp_1329_;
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
lean_object* v___x_1437_; lean_object* v___x_1438_; 
lean_inc(v_keys_630_);
lean_dec(v_factor_424_);
lean_dec(v_xs_421_);
lean_dec_ref(v_op_420_);
v___x_1437_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__47));
v___x_1438_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_keys_630_, v___x_1437_, v_a_426_);
if (lean_obj_tag(v___x_1438_) == 0)
{
lean_object* v_a_1439_; lean_object* v___x_1441_; uint8_t v_isShared_1442_; uint8_t v_isSharedCheck_1446_; 
lean_dec(v_g_422_);
v_a_1439_ = lean_ctor_get(v___x_1438_, 0);
v_isSharedCheck_1446_ = !lean_is_exclusive(v___x_1438_);
if (v_isSharedCheck_1446_ == 0)
{
v___x_1441_ = v___x_1438_;
v_isShared_1442_ = v_isSharedCheck_1446_;
goto v_resetjp_1440_;
}
else
{
lean_inc(v_a_1439_);
lean_dec(v___x_1438_);
v___x_1441_ = lean_box(0);
v_isShared_1442_ = v_isSharedCheck_1446_;
goto v_resetjp_1440_;
}
v_resetjp_1440_:
{
lean_object* v___x_1444_; 
if (v_isShared_1442_ == 0)
{
v___x_1444_ = v___x_1441_;
goto v_reusejp_1443_;
}
else
{
lean_object* v_reuseFailAlloc_1445_; 
v_reuseFailAlloc_1445_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1445_, 0, v_a_1439_);
v___x_1444_ = v_reuseFailAlloc_1445_;
goto v_reusejp_1443_;
}
v_reusejp_1443_:
{
return v___x_1444_;
}
}
}
else
{
lean_object* v_a_1447_; lean_object* v_fst_1448_; lean_object* v_snd_1449_; lean_object* v___x_1451_; uint8_t v_isShared_1452_; uint8_t v_isSharedCheck_1491_; 
v_a_1447_ = lean_ctor_get(v___x_1438_, 0);
lean_inc(v_a_1447_);
lean_dec_ref_known(v___x_1438_, 1);
v_fst_1448_ = lean_ctor_get(v_a_1447_, 0);
v_snd_1449_ = lean_ctor_get(v_a_1447_, 1);
v_isSharedCheck_1491_ = !lean_is_exclusive(v_a_1447_);
if (v_isSharedCheck_1491_ == 0)
{
v___x_1451_ = v_a_1447_;
v_isShared_1452_ = v_isSharedCheck_1491_;
goto v_resetjp_1450_;
}
else
{
lean_inc(v_snd_1449_);
lean_inc(v_fst_1448_);
lean_dec(v_a_1447_);
v___x_1451_ = lean_box(0);
v_isShared_1452_ = v_isSharedCheck_1491_;
goto v_resetjp_1450_;
}
v_resetjp_1450_:
{
lean_object* v___x_1453_; lean_object* v___x_1454_; lean_object* v___x_1456_; 
v___x_1453_ = lp_TensorEngine_TensorEngine_Rules_Claims_BLOCK__SOFTMAX__DERIVATIVE;
v___x_1454_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg___closed__3));
if (v_isShared_1452_ == 0)
{
lean_ctor_set(v___x_1451_, 1, v_g_422_);
lean_ctor_set(v___x_1451_, 0, v___x_1454_);
v___x_1456_ = v___x_1451_;
goto v_reusejp_1455_;
}
else
{
lean_object* v_reuseFailAlloc_1490_; 
v_reuseFailAlloc_1490_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1490_, 0, v___x_1454_);
lean_ctor_set(v_reuseFailAlloc_1490_, 1, v_g_422_);
v___x_1456_ = v_reuseFailAlloc_1490_;
goto v_reusejp_1455_;
}
v_reusejp_1455_:
{
lean_object* v___x_1457_; lean_object* v___x_1458_; lean_object* v___x_1459_; lean_object* v___x_1460_; lean_object* v___x_1461_; lean_object* v___x_1462_; 
v___x_1457_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__28));
v___x_1458_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1458_, 0, v___x_1457_);
lean_ctor_set(v___x_1458_, 1, v_fst_1448_);
v___x_1459_ = lean_box(0);
v___x_1460_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1460_, 0, v___x_1458_);
lean_ctor_set(v___x_1460_, 1, v___x_1459_);
v___x_1461_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1461_, 0, v___x_1456_);
lean_ctor_set(v___x_1461_, 1, v___x_1460_);
v___x_1462_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_1453_, v___x_1461_, v_snd_1449_);
lean_dec_ref_known(v___x_1461_, 2);
if (lean_obj_tag(v___x_1462_) == 0)
{
lean_object* v_a_1463_; lean_object* v___x_1465_; uint8_t v_isShared_1466_; uint8_t v_isSharedCheck_1470_; 
v_a_1463_ = lean_ctor_get(v___x_1462_, 0);
v_isSharedCheck_1470_ = !lean_is_exclusive(v___x_1462_);
if (v_isSharedCheck_1470_ == 0)
{
v___x_1465_ = v___x_1462_;
v_isShared_1466_ = v_isSharedCheck_1470_;
goto v_resetjp_1464_;
}
else
{
lean_inc(v_a_1463_);
lean_dec(v___x_1462_);
v___x_1465_ = lean_box(0);
v_isShared_1466_ = v_isSharedCheck_1470_;
goto v_resetjp_1464_;
}
v_resetjp_1464_:
{
lean_object* v___x_1468_; 
if (v_isShared_1466_ == 0)
{
v___x_1468_ = v___x_1465_;
goto v_reusejp_1467_;
}
else
{
lean_object* v_reuseFailAlloc_1469_; 
v_reuseFailAlloc_1469_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1469_, 0, v_a_1463_);
v___x_1468_ = v_reuseFailAlloc_1469_;
goto v_reusejp_1467_;
}
v_reusejp_1467_:
{
return v___x_1468_;
}
}
}
else
{
lean_object* v_a_1471_; lean_object* v___x_1473_; uint8_t v_isShared_1474_; uint8_t v_isSharedCheck_1489_; 
v_a_1471_ = lean_ctor_get(v___x_1462_, 0);
v_isSharedCheck_1489_ = !lean_is_exclusive(v___x_1462_);
if (v_isSharedCheck_1489_ == 0)
{
v___x_1473_ = v___x_1462_;
v_isShared_1474_ = v_isSharedCheck_1489_;
goto v_resetjp_1472_;
}
else
{
lean_inc(v_a_1471_);
lean_dec(v___x_1462_);
v___x_1473_ = lean_box(0);
v_isShared_1474_ = v_isSharedCheck_1489_;
goto v_resetjp_1472_;
}
v_resetjp_1472_:
{
lean_object* v_fst_1475_; lean_object* v_snd_1476_; lean_object* v___x_1478_; uint8_t v_isShared_1479_; uint8_t v_isSharedCheck_1488_; 
v_fst_1475_ = lean_ctor_get(v_a_1471_, 0);
v_snd_1476_ = lean_ctor_get(v_a_1471_, 1);
v_isSharedCheck_1488_ = !lean_is_exclusive(v_a_1471_);
if (v_isSharedCheck_1488_ == 0)
{
v___x_1478_ = v_a_1471_;
v_isShared_1479_ = v_isSharedCheck_1488_;
goto v_resetjp_1477_;
}
else
{
lean_inc(v_snd_1476_);
lean_inc(v_fst_1475_);
lean_dec(v_a_1471_);
v___x_1478_ = lean_box(0);
v_isShared_1479_ = v_isSharedCheck_1488_;
goto v_resetjp_1477_;
}
v_resetjp_1477_:
{
lean_object* v___x_1480_; lean_object* v___x_1481_; lean_object* v___x_1483_; 
v___x_1480_ = lp_TensorEngine_TensorEngine_Rules_Exp_maxList(v_fst_1475_);
v___x_1481_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1481_, 0, v___x_1480_);
lean_ctor_set(v___x_1481_, 1, v___x_1459_);
if (v_isShared_1479_ == 0)
{
lean_ctor_set(v___x_1478_, 0, v___x_1481_);
v___x_1483_ = v___x_1478_;
goto v_reusejp_1482_;
}
else
{
lean_object* v_reuseFailAlloc_1487_; 
v_reuseFailAlloc_1487_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1487_, 0, v___x_1481_);
lean_ctor_set(v_reuseFailAlloc_1487_, 1, v_snd_1476_);
v___x_1483_ = v_reuseFailAlloc_1487_;
goto v_reusejp_1482_;
}
v_reusejp_1482_:
{
lean_object* v___x_1485_; 
if (v_isShared_1474_ == 0)
{
lean_ctor_set(v___x_1473_, 0, v___x_1483_);
v___x_1485_ = v___x_1473_;
goto v_reusejp_1484_;
}
else
{
lean_object* v_reuseFailAlloc_1486_; 
v_reuseFailAlloc_1486_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1486_, 0, v___x_1483_);
v___x_1485_ = v_reuseFailAlloc_1486_;
goto v_reusejp_1484_;
}
v_reusejp_1484_:
{
return v___x_1485_;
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
lean_object* v___x_1492_; lean_object* v___x_1493_; 
lean_inc(v_kernel_637_);
lean_dec(v_factor_424_);
lean_dec(v_xs_421_);
lean_dec_ref(v_op_420_);
v___x_1492_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__48));
v___x_1493_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_p_423_, v___x_1492_, v_a_426_);
if (lean_obj_tag(v___x_1493_) == 0)
{
lean_object* v_a_1494_; lean_object* v___x_1496_; uint8_t v_isShared_1497_; uint8_t v_isSharedCheck_1501_; 
lean_dec(v_kernel_637_);
lean_dec(v_g_422_);
v_a_1494_ = lean_ctor_get(v___x_1493_, 0);
v_isSharedCheck_1501_ = !lean_is_exclusive(v___x_1493_);
if (v_isSharedCheck_1501_ == 0)
{
v___x_1496_ = v___x_1493_;
v_isShared_1497_ = v_isSharedCheck_1501_;
goto v_resetjp_1495_;
}
else
{
lean_inc(v_a_1494_);
lean_dec(v___x_1493_);
v___x_1496_ = lean_box(0);
v_isShared_1497_ = v_isSharedCheck_1501_;
goto v_resetjp_1495_;
}
v_resetjp_1495_:
{
lean_object* v___x_1499_; 
if (v_isShared_1497_ == 0)
{
v___x_1499_ = v___x_1496_;
goto v_reusejp_1498_;
}
else
{
lean_object* v_reuseFailAlloc_1500_; 
v_reuseFailAlloc_1500_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1500_, 0, v_a_1494_);
v___x_1499_ = v_reuseFailAlloc_1500_;
goto v_reusejp_1498_;
}
v_reusejp_1498_:
{
return v___x_1499_;
}
}
}
else
{
lean_object* v_a_1502_; lean_object* v_fst_1503_; lean_object* v_snd_1504_; lean_object* v___x_1506_; uint8_t v_isShared_1507_; uint8_t v_isSharedCheck_1636_; 
v_a_1502_ = lean_ctor_get(v___x_1493_, 0);
lean_inc(v_a_1502_);
lean_dec_ref_known(v___x_1493_, 1);
v_fst_1503_ = lean_ctor_get(v_a_1502_, 0);
v_snd_1504_ = lean_ctor_get(v_a_1502_, 1);
v_isSharedCheck_1636_ = !lean_is_exclusive(v_a_1502_);
if (v_isSharedCheck_1636_ == 0)
{
v___x_1506_ = v_a_1502_;
v_isShared_1507_ = v_isSharedCheck_1636_;
goto v_resetjp_1505_;
}
else
{
lean_inc(v_snd_1504_);
lean_inc(v_fst_1503_);
lean_dec(v_a_1502_);
v___x_1506_ = lean_box(0);
v_isShared_1507_ = v_isSharedCheck_1636_;
goto v_resetjp_1505_;
}
v_resetjp_1505_:
{
lean_object* v___x_1508_; lean_object* v___x_1509_; 
v___x_1508_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__49));
v___x_1509_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_kernel_637_, v___x_1508_, v_snd_1504_);
if (lean_obj_tag(v___x_1509_) == 0)
{
lean_object* v_a_1510_; lean_object* v___x_1512_; uint8_t v_isShared_1513_; uint8_t v_isSharedCheck_1517_; 
lean_del_object(v___x_1506_);
lean_dec(v_fst_1503_);
lean_dec(v_g_422_);
v_a_1510_ = lean_ctor_get(v___x_1509_, 0);
v_isSharedCheck_1517_ = !lean_is_exclusive(v___x_1509_);
if (v_isSharedCheck_1517_ == 0)
{
v___x_1512_ = v___x_1509_;
v_isShared_1513_ = v_isSharedCheck_1517_;
goto v_resetjp_1511_;
}
else
{
lean_inc(v_a_1510_);
lean_dec(v___x_1509_);
v___x_1512_ = lean_box(0);
v_isShared_1513_ = v_isSharedCheck_1517_;
goto v_resetjp_1511_;
}
v_resetjp_1511_:
{
lean_object* v___x_1515_; 
if (v_isShared_1513_ == 0)
{
v___x_1515_ = v___x_1512_;
goto v_reusejp_1514_;
}
else
{
lean_object* v_reuseFailAlloc_1516_; 
v_reuseFailAlloc_1516_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1516_, 0, v_a_1510_);
v___x_1515_ = v_reuseFailAlloc_1516_;
goto v_reusejp_1514_;
}
v_reusejp_1514_:
{
return v___x_1515_;
}
}
}
else
{
lean_object* v_a_1518_; lean_object* v_fst_1519_; lean_object* v_snd_1520_; lean_object* v___x_1522_; uint8_t v_isShared_1523_; uint8_t v_isSharedCheck_1635_; 
v_a_1518_ = lean_ctor_get(v___x_1509_, 0);
lean_inc(v_a_1518_);
lean_dec_ref_known(v___x_1509_, 1);
v_fst_1519_ = lean_ctor_get(v_a_1518_, 0);
v_snd_1520_ = lean_ctor_get(v_a_1518_, 1);
v_isSharedCheck_1635_ = !lean_is_exclusive(v_a_1518_);
if (v_isSharedCheck_1635_ == 0)
{
v___x_1522_ = v_a_1518_;
v_isShared_1523_ = v_isSharedCheck_1635_;
goto v_resetjp_1521_;
}
else
{
lean_inc(v_snd_1520_);
lean_inc(v_fst_1519_);
lean_dec(v_a_1518_);
v___x_1522_ = lean_box(0);
v_isShared_1523_ = v_isSharedCheck_1635_;
goto v_resetjp_1521_;
}
v_resetjp_1521_:
{
lean_object* v_sigma_1524_; lean_object* v_grown_1525_; lean_object* v___x_1526_; lean_object* v___y_1528_; lean_object* v___y_1529_; lean_object* v___y_1530_; lean_object* v___y_1580_; lean_object* v___y_1581_; lean_object* v___y_1582_; uint8_t v___y_1583_; lean_object* v_terms_1585_; lean_object* v___y_1586_; 
v_sigma_1524_ = lean_ctor_get(v_fst_1503_, 0);
lean_inc(v_sigma_1524_);
v_grown_1525_ = lean_ctor_get(v_fst_1503_, 2);
lean_inc(v_grown_1525_);
lean_dec(v_fst_1503_);
v___x_1526_ = lean_box(0);
if (lean_obj_tag(v_sigma_1524_) == 1)
{
lean_object* v_val_1590_; lean_object* v___x_1591_; lean_object* v___x_1592_; lean_object* v___x_1593_; lean_object* v___x_1594_; lean_object* v___x_1595_; lean_object* v___x_1596_; lean_object* v___x_1597_; lean_object* v___x_1598_; lean_object* v___x_1599_; lean_object* v___x_1600_; lean_object* v___x_1601_; 
v_val_1590_ = lean_ctor_get(v_sigma_1524_, 0);
v___x_1591_ = lp_TensorEngine_TensorEngine_Rules_Claims_SHORTCONV__WINDOW;
v___x_1592_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__50));
lean_inc(v_val_1590_);
v___x_1593_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1593_, 0, v___x_1592_);
lean_ctor_set(v___x_1593_, 1, v_val_1590_);
v___x_1594_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__51));
lean_inc(v_fst_1519_);
v___x_1595_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1595_, 0, v___x_1594_);
lean_ctor_set(v___x_1595_, 1, v_fst_1519_);
v___x_1596_ = ((lean_object*)(lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__3___closed__0));
lean_inc(v_g_422_);
v___x_1597_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1597_, 0, v___x_1596_);
lean_ctor_set(v___x_1597_, 1, v_g_422_);
v___x_1598_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1598_, 0, v___x_1597_);
lean_ctor_set(v___x_1598_, 1, v___x_1526_);
v___x_1599_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1599_, 0, v___x_1595_);
lean_ctor_set(v___x_1599_, 1, v___x_1598_);
v___x_1600_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1600_, 0, v___x_1593_);
lean_ctor_set(v___x_1600_, 1, v___x_1599_);
v___x_1601_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_1591_, v___x_1600_, v_snd_1520_);
lean_dec_ref_known(v___x_1600_, 2);
if (lean_obj_tag(v___x_1601_) == 0)
{
lean_object* v_a_1602_; lean_object* v___x_1604_; uint8_t v_isShared_1605_; uint8_t v_isSharedCheck_1609_; 
lean_dec_ref_known(v_sigma_1524_, 1);
lean_dec(v_grown_1525_);
lean_del_object(v___x_1522_);
lean_dec(v_fst_1519_);
lean_del_object(v___x_1506_);
lean_dec(v_g_422_);
v_a_1602_ = lean_ctor_get(v___x_1601_, 0);
v_isSharedCheck_1609_ = !lean_is_exclusive(v___x_1601_);
if (v_isSharedCheck_1609_ == 0)
{
v___x_1604_ = v___x_1601_;
v_isShared_1605_ = v_isSharedCheck_1609_;
goto v_resetjp_1603_;
}
else
{
lean_inc(v_a_1602_);
lean_dec(v___x_1601_);
v___x_1604_ = lean_box(0);
v_isShared_1605_ = v_isSharedCheck_1609_;
goto v_resetjp_1603_;
}
v_resetjp_1603_:
{
lean_object* v___x_1607_; 
if (v_isShared_1605_ == 0)
{
v___x_1607_ = v___x_1604_;
goto v_reusejp_1606_;
}
else
{
lean_object* v_reuseFailAlloc_1608_; 
v_reuseFailAlloc_1608_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1608_, 0, v_a_1602_);
v___x_1607_ = v_reuseFailAlloc_1608_;
goto v_reusejp_1606_;
}
v_reusejp_1606_:
{
return v___x_1607_;
}
}
}
else
{
lean_object* v_a_1610_; lean_object* v_fst_1611_; lean_object* v_snd_1612_; lean_object* v___x_1613_; lean_object* v___x_1614_; lean_object* v___x_1615_; 
v_a_1610_ = lean_ctor_get(v___x_1601_, 0);
lean_inc(v_a_1610_);
lean_dec_ref_known(v___x_1601_, 1);
v_fst_1611_ = lean_ctor_get(v_a_1610_, 0);
lean_inc(v_fst_1611_);
v_snd_1612_ = lean_ctor_get(v_a_1610_, 1);
lean_inc(v_snd_1612_);
lean_dec(v_a_1610_);
v___x_1613_ = lean_unsigned_to_nat(1u);
v___x_1614_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__53));
v___x_1615_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_fst_1611_, v___x_1613_, v___x_1614_, v_snd_1612_);
lean_dec(v_fst_1611_);
if (lean_obj_tag(v___x_1615_) == 0)
{
lean_object* v_a_1616_; lean_object* v___x_1618_; uint8_t v_isShared_1619_; uint8_t v_isSharedCheck_1623_; 
lean_dec_ref_known(v_sigma_1524_, 1);
lean_dec(v_grown_1525_);
lean_del_object(v___x_1522_);
lean_dec(v_fst_1519_);
lean_del_object(v___x_1506_);
lean_dec(v_g_422_);
v_a_1616_ = lean_ctor_get(v___x_1615_, 0);
v_isSharedCheck_1623_ = !lean_is_exclusive(v___x_1615_);
if (v_isSharedCheck_1623_ == 0)
{
v___x_1618_ = v___x_1615_;
v_isShared_1619_ = v_isSharedCheck_1623_;
goto v_resetjp_1617_;
}
else
{
lean_inc(v_a_1616_);
lean_dec(v___x_1615_);
v___x_1618_ = lean_box(0);
v_isShared_1619_ = v_isSharedCheck_1623_;
goto v_resetjp_1617_;
}
v_resetjp_1617_:
{
lean_object* v___x_1621_; 
if (v_isShared_1619_ == 0)
{
v___x_1621_ = v___x_1618_;
goto v_reusejp_1620_;
}
else
{
lean_object* v_reuseFailAlloc_1622_; 
v_reuseFailAlloc_1622_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1622_, 0, v_a_1616_);
v___x_1621_ = v_reuseFailAlloc_1622_;
goto v_reusejp_1620_;
}
v_reusejp_1620_:
{
return v___x_1621_;
}
}
}
else
{
lean_object* v_a_1624_; lean_object* v_fst_1625_; lean_object* v_snd_1626_; lean_object* v___x_1628_; uint8_t v_isShared_1629_; uint8_t v_isSharedCheck_1634_; 
v_a_1624_ = lean_ctor_get(v___x_1615_, 0);
lean_inc(v_a_1624_);
lean_dec_ref_known(v___x_1615_, 1);
v_fst_1625_ = lean_ctor_get(v_a_1624_, 0);
v_snd_1626_ = lean_ctor_get(v_a_1624_, 1);
v_isSharedCheck_1634_ = !lean_is_exclusive(v_a_1624_);
if (v_isSharedCheck_1634_ == 0)
{
v___x_1628_ = v_a_1624_;
v_isShared_1629_ = v_isSharedCheck_1634_;
goto v_resetjp_1627_;
}
else
{
lean_inc(v_snd_1626_);
lean_inc(v_fst_1625_);
lean_dec(v_a_1624_);
v___x_1628_ = lean_box(0);
v_isShared_1629_ = v_isSharedCheck_1634_;
goto v_resetjp_1627_;
}
v_resetjp_1627_:
{
lean_object* v___x_1631_; 
if (v_isShared_1629_ == 0)
{
lean_ctor_set_tag(v___x_1628_, 1);
lean_ctor_set(v___x_1628_, 1, v___x_1526_);
v___x_1631_ = v___x_1628_;
goto v_reusejp_1630_;
}
else
{
lean_object* v_reuseFailAlloc_1633_; 
v_reuseFailAlloc_1633_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1633_, 0, v_fst_1625_);
lean_ctor_set(v_reuseFailAlloc_1633_, 1, v___x_1526_);
v___x_1631_ = v_reuseFailAlloc_1633_;
goto v_reusejp_1630_;
}
v_reusejp_1630_:
{
lean_object* v___x_1632_; 
v___x_1632_ = l_List_appendTR___redArg(v___x_1526_, v___x_1631_);
v_terms_1585_ = v___x_1632_;
v___y_1586_ = v_snd_1626_;
goto v___jp_1584_;
}
}
}
}
}
else
{
v_terms_1585_ = v___x_1526_;
v___y_1586_ = v_snd_1520_;
goto v___jp_1584_;
}
v___jp_1527_:
{
lean_object* v___x_1531_; lean_object* v___x_1532_; lean_object* v___x_1534_; 
v___x_1531_ = lp_TensorEngine_TensorEngine_Rules_Claims_SHORTCONV__WINDOW;
v___x_1532_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__50));
if (v_isShared_1523_ == 0)
{
lean_ctor_set(v___x_1522_, 1, v___y_1529_);
lean_ctor_set(v___x_1522_, 0, v___x_1532_);
v___x_1534_ = v___x_1522_;
goto v_reusejp_1533_;
}
else
{
lean_object* v_reuseFailAlloc_1578_; 
v_reuseFailAlloc_1578_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1578_, 0, v___x_1532_);
lean_ctor_set(v_reuseFailAlloc_1578_, 1, v___y_1529_);
v___x_1534_ = v_reuseFailAlloc_1578_;
goto v_reusejp_1533_;
}
v_reusejp_1533_:
{
lean_object* v___x_1535_; lean_object* v___x_1537_; 
v___x_1535_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__51));
if (v_isShared_1507_ == 0)
{
lean_ctor_set(v___x_1506_, 1, v_fst_1519_);
lean_ctor_set(v___x_1506_, 0, v___x_1535_);
v___x_1537_ = v___x_1506_;
goto v_reusejp_1536_;
}
else
{
lean_object* v_reuseFailAlloc_1577_; 
v_reuseFailAlloc_1577_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1577_, 0, v___x_1535_);
lean_ctor_set(v_reuseFailAlloc_1577_, 1, v_fst_1519_);
v___x_1537_ = v_reuseFailAlloc_1577_;
goto v_reusejp_1536_;
}
v_reusejp_1536_:
{
lean_object* v___x_1538_; lean_object* v___x_1539_; lean_object* v___x_1540_; lean_object* v___x_1541_; lean_object* v___x_1542_; lean_object* v___x_1543_; 
v___x_1538_ = ((lean_object*)(lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__3___closed__0));
v___x_1539_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1539_, 0, v___x_1538_);
lean_ctor_set(v___x_1539_, 1, v_g_422_);
v___x_1540_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1540_, 0, v___x_1539_);
lean_ctor_set(v___x_1540_, 1, v___x_1526_);
v___x_1541_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1541_, 0, v___x_1537_);
lean_ctor_set(v___x_1541_, 1, v___x_1540_);
v___x_1542_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1542_, 0, v___x_1534_);
lean_ctor_set(v___x_1542_, 1, v___x_1541_);
v___x_1543_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_1531_, v___x_1542_, v___y_1528_);
lean_dec_ref_known(v___x_1542_, 2);
if (lean_obj_tag(v___x_1543_) == 0)
{
lean_object* v_a_1544_; lean_object* v___x_1546_; uint8_t v_isShared_1547_; uint8_t v_isSharedCheck_1551_; 
lean_dec(v___y_1530_);
v_a_1544_ = lean_ctor_get(v___x_1543_, 0);
v_isSharedCheck_1551_ = !lean_is_exclusive(v___x_1543_);
if (v_isSharedCheck_1551_ == 0)
{
v___x_1546_ = v___x_1543_;
v_isShared_1547_ = v_isSharedCheck_1551_;
goto v_resetjp_1545_;
}
else
{
lean_inc(v_a_1544_);
lean_dec(v___x_1543_);
v___x_1546_ = lean_box(0);
v_isShared_1547_ = v_isSharedCheck_1551_;
goto v_resetjp_1545_;
}
v_resetjp_1545_:
{
lean_object* v___x_1549_; 
if (v_isShared_1547_ == 0)
{
v___x_1549_ = v___x_1546_;
goto v_reusejp_1548_;
}
else
{
lean_object* v_reuseFailAlloc_1550_; 
v_reuseFailAlloc_1550_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1550_, 0, v_a_1544_);
v___x_1549_ = v_reuseFailAlloc_1550_;
goto v_reusejp_1548_;
}
v_reusejp_1548_:
{
return v___x_1549_;
}
}
}
else
{
lean_object* v_a_1552_; lean_object* v_fst_1553_; lean_object* v_snd_1554_; lean_object* v___x_1555_; lean_object* v___x_1556_; lean_object* v___x_1557_; 
v_a_1552_ = lean_ctor_get(v___x_1543_, 0);
lean_inc(v_a_1552_);
lean_dec_ref_known(v___x_1543_, 1);
v_fst_1553_ = lean_ctor_get(v_a_1552_, 0);
lean_inc(v_fst_1553_);
v_snd_1554_ = lean_ctor_get(v_a_1552_, 1);
lean_inc(v_snd_1554_);
lean_dec(v_a_1552_);
v___x_1555_ = lean_unsigned_to_nat(0u);
v___x_1556_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__52));
v___x_1557_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_fst_1553_, v___x_1555_, v___x_1556_, v_snd_1554_);
lean_dec(v_fst_1553_);
if (lean_obj_tag(v___x_1557_) == 0)
{
lean_object* v_a_1558_; lean_object* v___x_1560_; uint8_t v_isShared_1561_; uint8_t v_isSharedCheck_1565_; 
lean_dec(v___y_1530_);
v_a_1558_ = lean_ctor_get(v___x_1557_, 0);
v_isSharedCheck_1565_ = !lean_is_exclusive(v___x_1557_);
if (v_isSharedCheck_1565_ == 0)
{
v___x_1560_ = v___x_1557_;
v_isShared_1561_ = v_isSharedCheck_1565_;
goto v_resetjp_1559_;
}
else
{
lean_inc(v_a_1558_);
lean_dec(v___x_1557_);
v___x_1560_ = lean_box(0);
v_isShared_1561_ = v_isSharedCheck_1565_;
goto v_resetjp_1559_;
}
v_resetjp_1559_:
{
lean_object* v___x_1563_; 
if (v_isShared_1561_ == 0)
{
v___x_1563_ = v___x_1560_;
goto v_reusejp_1562_;
}
else
{
lean_object* v_reuseFailAlloc_1564_; 
v_reuseFailAlloc_1564_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1564_, 0, v_a_1558_);
v___x_1563_ = v_reuseFailAlloc_1564_;
goto v_reusejp_1562_;
}
v_reusejp_1562_:
{
return v___x_1563_;
}
}
}
else
{
lean_object* v_a_1566_; lean_object* v_fst_1567_; lean_object* v_snd_1568_; lean_object* v___x_1570_; uint8_t v_isShared_1571_; uint8_t v_isSharedCheck_1576_; 
v_a_1566_ = lean_ctor_get(v___x_1557_, 0);
lean_inc(v_a_1566_);
lean_dec_ref_known(v___x_1557_, 1);
v_fst_1567_ = lean_ctor_get(v_a_1566_, 0);
v_snd_1568_ = lean_ctor_get(v_a_1566_, 1);
v_isSharedCheck_1576_ = !lean_is_exclusive(v_a_1566_);
if (v_isSharedCheck_1576_ == 0)
{
v___x_1570_ = v_a_1566_;
v_isShared_1571_ = v_isSharedCheck_1576_;
goto v_resetjp_1569_;
}
else
{
lean_inc(v_snd_1568_);
lean_inc(v_fst_1567_);
lean_dec(v_a_1566_);
v___x_1570_ = lean_box(0);
v_isShared_1571_ = v_isSharedCheck_1576_;
goto v_resetjp_1569_;
}
v_resetjp_1569_:
{
lean_object* v___x_1573_; 
if (v_isShared_1571_ == 0)
{
lean_ctor_set_tag(v___x_1570_, 1);
lean_ctor_set(v___x_1570_, 1, v___x_1526_);
v___x_1573_ = v___x_1570_;
goto v_reusejp_1572_;
}
else
{
lean_object* v_reuseFailAlloc_1575_; 
v_reuseFailAlloc_1575_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1575_, 0, v_fst_1567_);
lean_ctor_set(v_reuseFailAlloc_1575_, 1, v___x_1526_);
v___x_1573_ = v_reuseFailAlloc_1575_;
goto v_reusejp_1572_;
}
v_reusejp_1572_:
{
lean_object* v___x_1574_; 
v___x_1574_ = l_List_appendTR___redArg(v___y_1530_, v___x_1573_);
v_terms_519_ = v___x_1574_;
v___y_520_ = v_snd_1568_;
goto v___jp_518_;
}
}
}
}
}
}
}
v___jp_1579_:
{
if (v___y_1583_ == 0)
{
lean_dec(v___y_1581_);
lean_del_object(v___x_1522_);
lean_dec(v_fst_1519_);
lean_del_object(v___x_1506_);
lean_dec(v_g_422_);
v_terms_519_ = v___y_1582_;
v___y_520_ = v___y_1580_;
goto v___jp_518_;
}
else
{
v___y_1528_ = v___y_1580_;
v___y_1529_ = v___y_1581_;
v___y_1530_ = v___y_1582_;
goto v___jp_1527_;
}
}
v___jp_1584_:
{
if (lean_obj_tag(v_grown_1525_) == 1)
{
if (v_training_660_ == 0)
{
if (lean_obj_tag(v_sigma_1524_) == 0)
{
lean_object* v_val_1587_; 
v_val_1587_ = lean_ctor_get(v_grown_1525_, 0);
lean_inc(v_val_1587_);
lean_dec_ref_known(v_grown_1525_, 1);
v___y_1580_ = v___y_1586_;
v___y_1581_ = v_val_1587_;
v___y_1582_ = v_terms_1585_;
v___y_1583_ = v___x_683_;
goto v___jp_1579_;
}
else
{
lean_object* v_val_1588_; 
lean_dec_ref_known(v_sigma_1524_, 1);
v_val_1588_ = lean_ctor_get(v_grown_1525_, 0);
lean_inc(v_val_1588_);
lean_dec_ref_known(v_grown_1525_, 1);
v___y_1580_ = v___y_1586_;
v___y_1581_ = v_val_1588_;
v___y_1582_ = v_terms_1585_;
v___y_1583_ = v_training_660_;
goto v___jp_1579_;
}
}
else
{
lean_object* v_val_1589_; 
lean_dec(v_sigma_1524_);
v_val_1589_ = lean_ctor_get(v_grown_1525_, 0);
lean_inc(v_val_1589_);
lean_dec_ref_known(v_grown_1525_, 1);
v___y_1528_ = v___y_1586_;
v___y_1529_ = v_val_1589_;
v___y_1530_ = v_terms_1585_;
goto v___jp_1527_;
}
}
else
{
lean_dec(v_grown_1525_);
lean_dec(v_sigma_1524_);
lean_del_object(v___x_1522_);
lean_dec(v_fst_1519_);
lean_del_object(v___x_1506_);
lean_dec(v_g_422_);
v_terms_519_ = v_terms_1585_;
v___y_520_ = v___y_1586_;
goto v___jp_518_;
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
lean_object* v___x_1637_; lean_object* v___x_1638_; 
lean_inc(v_targets_636_);
lean_inc(v_summed_635_);
lean_dec(v_p_423_);
lean_dec_ref(v_op_420_);
v___x_1637_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__54));
v___x_1638_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_summed_635_, v___x_1637_, v_a_426_);
if (lean_obj_tag(v___x_1638_) == 0)
{
lean_object* v_a_1639_; lean_object* v___x_1641_; uint8_t v_isShared_1642_; uint8_t v_isSharedCheck_1646_; 
lean_dec(v_targets_636_);
lean_dec(v_factor_424_);
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
v_a_1639_ = lean_ctor_get(v___x_1638_, 0);
v_isSharedCheck_1646_ = !lean_is_exclusive(v___x_1638_);
if (v_isSharedCheck_1646_ == 0)
{
v___x_1641_ = v___x_1638_;
v_isShared_1642_ = v_isSharedCheck_1646_;
goto v_resetjp_1640_;
}
else
{
lean_inc(v_a_1639_);
lean_dec(v___x_1638_);
v___x_1641_ = lean_box(0);
v_isShared_1642_ = v_isSharedCheck_1646_;
goto v_resetjp_1640_;
}
v_resetjp_1640_:
{
lean_object* v___x_1644_; 
if (v_isShared_1642_ == 0)
{
v___x_1644_ = v___x_1641_;
goto v_reusejp_1643_;
}
else
{
lean_object* v_reuseFailAlloc_1645_; 
v_reuseFailAlloc_1645_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1645_, 0, v_a_1639_);
v___x_1644_ = v_reuseFailAlloc_1645_;
goto v_reusejp_1643_;
}
v_reusejp_1643_:
{
return v___x_1644_;
}
}
}
else
{
lean_object* v_a_1647_; lean_object* v_fst_1648_; lean_object* v_snd_1649_; lean_object* v___x_1651_; uint8_t v_isShared_1652_; uint8_t v_isSharedCheck_1769_; 
v_a_1647_ = lean_ctor_get(v___x_1638_, 0);
lean_inc(v_a_1647_);
lean_dec_ref_known(v___x_1638_, 1);
v_fst_1648_ = lean_ctor_get(v_a_1647_, 0);
v_snd_1649_ = lean_ctor_get(v_a_1647_, 1);
v_isSharedCheck_1769_ = !lean_is_exclusive(v_a_1647_);
if (v_isSharedCheck_1769_ == 0)
{
v___x_1651_ = v_a_1647_;
v_isShared_1652_ = v_isSharedCheck_1769_;
goto v_resetjp_1650_;
}
else
{
lean_inc(v_snd_1649_);
lean_inc(v_fst_1648_);
lean_dec(v_a_1647_);
v___x_1651_ = lean_box(0);
v_isShared_1652_ = v_isSharedCheck_1769_;
goto v_resetjp_1650_;
}
v_resetjp_1650_:
{
lean_object* v___y_1654_; 
if (v_training_660_ == 0)
{
lean_object* v___x_1767_; 
v___x_1767_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__32));
v___y_1654_ = v___x_1767_;
goto v___jp_1653_;
}
else
{
lean_object* v___x_1768_; 
v___x_1768_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__7));
v___y_1654_ = v___x_1768_;
goto v___jp_1653_;
}
v___jp_1653_:
{
lean_object* v___x_1655_; lean_object* v___x_1656_; 
v___x_1655_ = lean_box(0);
lean_inc_ref(v___y_1654_);
lean_inc(v_fst_1648_);
v___x_1656_ = lp_TensorEngine_TensorEngine_Rules_effectiveCount(v_fst_1648_, v___y_1654_, v___x_1655_, v_snd_1649_);
if (lean_obj_tag(v___x_1656_) == 0)
{
lean_object* v_a_1657_; lean_object* v___x_1659_; uint8_t v_isShared_1660_; uint8_t v_isSharedCheck_1664_; 
lean_del_object(v___x_1651_);
lean_dec(v_fst_1648_);
lean_dec(v_targets_636_);
lean_dec(v_factor_424_);
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
v_a_1657_ = lean_ctor_get(v___x_1656_, 0);
v_isSharedCheck_1664_ = !lean_is_exclusive(v___x_1656_);
if (v_isSharedCheck_1664_ == 0)
{
v___x_1659_ = v___x_1656_;
v_isShared_1660_ = v_isSharedCheck_1664_;
goto v_resetjp_1658_;
}
else
{
lean_inc(v_a_1657_);
lean_dec(v___x_1656_);
v___x_1659_ = lean_box(0);
v_isShared_1660_ = v_isSharedCheck_1664_;
goto v_resetjp_1658_;
}
v_resetjp_1658_:
{
lean_object* v___x_1662_; 
if (v_isShared_1660_ == 0)
{
v___x_1662_ = v___x_1659_;
goto v_reusejp_1661_;
}
else
{
lean_object* v_reuseFailAlloc_1663_; 
v_reuseFailAlloc_1663_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1663_, 0, v_a_1657_);
v___x_1662_ = v_reuseFailAlloc_1663_;
goto v_reusejp_1661_;
}
v_reusejp_1661_:
{
return v___x_1662_;
}
}
}
else
{
lean_object* v_a_1665_; lean_object* v_fst_1666_; lean_object* v_snd_1667_; lean_object* v___x_1669_; uint8_t v_isShared_1670_; uint8_t v_isSharedCheck_1766_; 
v_a_1665_ = lean_ctor_get(v___x_1656_, 0);
lean_inc(v_a_1665_);
lean_dec_ref_known(v___x_1656_, 1);
v_fst_1666_ = lean_ctor_get(v_a_1665_, 0);
v_snd_1667_ = lean_ctor_get(v_a_1665_, 1);
v_isSharedCheck_1766_ = !lean_is_exclusive(v_a_1665_);
if (v_isSharedCheck_1766_ == 0)
{
v___x_1669_ = v_a_1665_;
v_isShared_1670_ = v_isSharedCheck_1766_;
goto v_resetjp_1668_;
}
else
{
lean_inc(v_snd_1667_);
lean_inc(v_fst_1666_);
lean_dec(v_a_1665_);
v___x_1669_ = lean_box(0);
v_isShared_1670_ = v_isSharedCheck_1766_;
goto v_resetjp_1668_;
}
v_resetjp_1668_:
{
lean_object* v___x_1671_; lean_object* v___x_1672_; lean_object* v___x_1673_; 
v___x_1671_ = lean_unsigned_to_nat(1u);
v___x_1672_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__1));
v___x_1673_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_421_, v___x_1671_, v___x_1672_, v_snd_1667_);
if (lean_obj_tag(v___x_1673_) == 0)
{
lean_object* v_a_1674_; lean_object* v___x_1676_; uint8_t v_isShared_1677_; uint8_t v_isSharedCheck_1681_; 
lean_del_object(v___x_1669_);
lean_dec(v_fst_1666_);
lean_del_object(v___x_1651_);
lean_dec(v_fst_1648_);
lean_dec(v_targets_636_);
lean_dec(v_factor_424_);
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
v_a_1674_ = lean_ctor_get(v___x_1673_, 0);
v_isSharedCheck_1681_ = !lean_is_exclusive(v___x_1673_);
if (v_isSharedCheck_1681_ == 0)
{
v___x_1676_ = v___x_1673_;
v_isShared_1677_ = v_isSharedCheck_1681_;
goto v_resetjp_1675_;
}
else
{
lean_inc(v_a_1674_);
lean_dec(v___x_1673_);
v___x_1676_ = lean_box(0);
v_isShared_1677_ = v_isSharedCheck_1681_;
goto v_resetjp_1675_;
}
v_resetjp_1675_:
{
lean_object* v___x_1679_; 
if (v_isShared_1677_ == 0)
{
v___x_1679_ = v___x_1676_;
goto v_reusejp_1678_;
}
else
{
lean_object* v_reuseFailAlloc_1680_; 
v_reuseFailAlloc_1680_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1680_, 0, v_a_1674_);
v___x_1679_ = v_reuseFailAlloc_1680_;
goto v_reusejp_1678_;
}
v_reusejp_1678_:
{
return v___x_1679_;
}
}
}
else
{
lean_object* v_a_1682_; lean_object* v_fst_1683_; lean_object* v_snd_1684_; lean_object* v___x_1686_; uint8_t v_isShared_1687_; uint8_t v_isSharedCheck_1765_; 
v_a_1682_ = lean_ctor_get(v___x_1673_, 0);
lean_inc(v_a_1682_);
lean_dec_ref_known(v___x_1673_, 1);
v_fst_1683_ = lean_ctor_get(v_a_1682_, 0);
v_snd_1684_ = lean_ctor_get(v_a_1682_, 1);
v_isSharedCheck_1765_ = !lean_is_exclusive(v_a_1682_);
if (v_isSharedCheck_1765_ == 0)
{
v___x_1686_ = v_a_1682_;
v_isShared_1687_ = v_isSharedCheck_1765_;
goto v_resetjp_1685_;
}
else
{
lean_inc(v_snd_1684_);
lean_inc(v_fst_1683_);
lean_dec(v_a_1682_);
v___x_1686_ = lean_box(0);
v_isShared_1687_ = v_isSharedCheck_1765_;
goto v_resetjp_1685_;
}
v_resetjp_1685_:
{
lean_object* v___x_1688_; 
v___x_1688_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_421_, v___x_1671_, v___x_1672_, v_snd_1684_);
if (lean_obj_tag(v___x_1688_) == 0)
{
lean_object* v_a_1689_; lean_object* v___x_1691_; uint8_t v_isShared_1692_; uint8_t v_isSharedCheck_1696_; 
lean_del_object(v___x_1686_);
lean_dec(v_fst_1683_);
lean_del_object(v___x_1669_);
lean_dec(v_fst_1666_);
lean_del_object(v___x_1651_);
lean_dec(v_fst_1648_);
lean_dec(v_targets_636_);
lean_dec(v_factor_424_);
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
v_a_1689_ = lean_ctor_get(v___x_1688_, 0);
v_isSharedCheck_1696_ = !lean_is_exclusive(v___x_1688_);
if (v_isSharedCheck_1696_ == 0)
{
v___x_1691_ = v___x_1688_;
v_isShared_1692_ = v_isSharedCheck_1696_;
goto v_resetjp_1690_;
}
else
{
lean_inc(v_a_1689_);
lean_dec(v___x_1688_);
v___x_1691_ = lean_box(0);
v_isShared_1692_ = v_isSharedCheck_1696_;
goto v_resetjp_1690_;
}
v_resetjp_1690_:
{
lean_object* v___x_1694_; 
if (v_isShared_1692_ == 0)
{
v___x_1694_ = v___x_1691_;
goto v_reusejp_1693_;
}
else
{
lean_object* v_reuseFailAlloc_1695_; 
v_reuseFailAlloc_1695_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1695_, 0, v_a_1689_);
v___x_1694_ = v_reuseFailAlloc_1695_;
goto v_reusejp_1693_;
}
v_reusejp_1693_:
{
return v___x_1694_;
}
}
}
else
{
lean_object* v_a_1697_; lean_object* v_fst_1698_; lean_object* v_snd_1699_; lean_object* v___x_1701_; uint8_t v_isShared_1702_; uint8_t v_isSharedCheck_1764_; 
v_a_1697_ = lean_ctor_get(v___x_1688_, 0);
lean_inc(v_a_1697_);
lean_dec_ref_known(v___x_1688_, 1);
v_fst_1698_ = lean_ctor_get(v_a_1697_, 0);
v_snd_1699_ = lean_ctor_get(v_a_1697_, 1);
v_isSharedCheck_1764_ = !lean_is_exclusive(v_a_1697_);
if (v_isSharedCheck_1764_ == 0)
{
v___x_1701_ = v_a_1697_;
v_isShared_1702_ = v_isSharedCheck_1764_;
goto v_resetjp_1700_;
}
else
{
lean_inc(v_snd_1699_);
lean_inc(v_fst_1698_);
lean_dec(v_a_1697_);
v___x_1701_ = lean_box(0);
v_isShared_1702_ = v_isSharedCheck_1764_;
goto v_resetjp_1700_;
}
v_resetjp_1700_:
{
lean_object* v___x_1703_; lean_object* v___x_1704_; 
v___x_1703_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__0));
lean_inc(v_factor_424_);
v___x_1704_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_factor_424_, v___x_1703_, v_snd_1699_);
if (lean_obj_tag(v___x_1704_) == 0)
{
lean_object* v_a_1705_; lean_object* v___x_1707_; uint8_t v_isShared_1708_; uint8_t v_isSharedCheck_1712_; 
lean_del_object(v___x_1701_);
lean_dec(v_fst_1698_);
lean_del_object(v___x_1686_);
lean_dec(v_fst_1683_);
lean_del_object(v___x_1669_);
lean_dec(v_fst_1666_);
lean_del_object(v___x_1651_);
lean_dec(v_fst_1648_);
lean_dec(v_targets_636_);
lean_dec(v_factor_424_);
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
v_a_1705_ = lean_ctor_get(v___x_1704_, 0);
v_isSharedCheck_1712_ = !lean_is_exclusive(v___x_1704_);
if (v_isSharedCheck_1712_ == 0)
{
v___x_1707_ = v___x_1704_;
v_isShared_1708_ = v_isSharedCheck_1712_;
goto v_resetjp_1706_;
}
else
{
lean_inc(v_a_1705_);
lean_dec(v___x_1704_);
v___x_1707_ = lean_box(0);
v_isShared_1708_ = v_isSharedCheck_1712_;
goto v_resetjp_1706_;
}
v_resetjp_1706_:
{
lean_object* v___x_1710_; 
if (v_isShared_1708_ == 0)
{
v___x_1710_ = v___x_1707_;
goto v_reusejp_1709_;
}
else
{
lean_object* v_reuseFailAlloc_1711_; 
v_reuseFailAlloc_1711_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1711_, 0, v_a_1705_);
v___x_1710_ = v_reuseFailAlloc_1711_;
goto v_reusejp_1709_;
}
v_reusejp_1709_:
{
return v___x_1710_;
}
}
}
else
{
lean_object* v_a_1713_; lean_object* v_fst_1714_; lean_object* v_snd_1715_; lean_object* v___x_1717_; uint8_t v_isShared_1718_; uint8_t v_isSharedCheck_1763_; 
v_a_1713_ = lean_ctor_get(v___x_1704_, 0);
lean_inc(v_a_1713_);
lean_dec_ref_known(v___x_1704_, 1);
v_fst_1714_ = lean_ctor_get(v_a_1713_, 0);
v_snd_1715_ = lean_ctor_get(v_a_1713_, 1);
v_isSharedCheck_1763_ = !lean_is_exclusive(v_a_1713_);
if (v_isSharedCheck_1763_ == 0)
{
v___x_1717_ = v_a_1713_;
v_isShared_1718_ = v_isSharedCheck_1763_;
goto v_resetjp_1716_;
}
else
{
lean_inc(v_snd_1715_);
lean_inc(v_fst_1714_);
lean_dec(v_a_1713_);
v___x_1717_ = lean_box(0);
v_isShared_1718_ = v_isSharedCheck_1763_;
goto v_resetjp_1716_;
}
v_resetjp_1716_:
{
lean_object* v___x_1719_; lean_object* v___x_1720_; lean_object* v___x_1721_; lean_object* v___x_1722_; lean_object* v___x_1723_; lean_object* v___x_1725_; 
v___x_1719_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_backward___closed__4, &lp_TensorEngine_TensorEngine_Rules_backward___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_backward___closed__4);
v___x_1720_ = lp_TensorEngine_TensorEngine_Rules_Exp_neg(v_fst_1666_);
v___x_1721_ = lp_TensorEngine_TensorEngine_Rules_Exp_smul(v___x_1719_, v___x_1720_);
v___x_1722_ = lp_TensorEngine_TensorEngine_Rules_Claims_COEFFICIENT__GRADIENT;
v___x_1723_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__1));
if (v_isShared_1718_ == 0)
{
lean_ctor_set(v___x_1717_, 1, v_g_422_);
lean_ctor_set(v___x_1717_, 0, v___x_1723_);
v___x_1725_ = v___x_1717_;
goto v_reusejp_1724_;
}
else
{
lean_object* v_reuseFailAlloc_1762_; 
v_reuseFailAlloc_1762_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1762_, 0, v___x_1723_);
lean_ctor_set(v_reuseFailAlloc_1762_, 1, v_g_422_);
v___x_1725_ = v_reuseFailAlloc_1762_;
goto v_reusejp_1724_;
}
v_reusejp_1724_:
{
lean_object* v___x_1726_; lean_object* v___x_1728_; 
v___x_1726_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__2));
if (v_isShared_1702_ == 0)
{
lean_ctor_set(v___x_1701_, 1, v_fst_1648_);
lean_ctor_set(v___x_1701_, 0, v___x_1726_);
v___x_1728_ = v___x_1701_;
goto v_reusejp_1727_;
}
else
{
lean_object* v_reuseFailAlloc_1761_; 
v_reuseFailAlloc_1761_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1761_, 0, v___x_1726_);
lean_ctor_set(v_reuseFailAlloc_1761_, 1, v_fst_1648_);
v___x_1728_ = v_reuseFailAlloc_1761_;
goto v_reusejp_1727_;
}
v_reusejp_1727_:
{
lean_object* v___x_1729_; lean_object* v___x_1730_; lean_object* v___x_1732_; 
v___x_1729_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__3));
v___x_1730_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_fst_1683_, v___x_1721_);
if (v_isShared_1687_ == 0)
{
lean_ctor_set(v___x_1686_, 1, v___x_1730_);
lean_ctor_set(v___x_1686_, 0, v___x_1729_);
v___x_1732_ = v___x_1686_;
goto v_reusejp_1731_;
}
else
{
lean_object* v_reuseFailAlloc_1760_; 
v_reuseFailAlloc_1760_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1760_, 0, v___x_1729_);
lean_ctor_set(v_reuseFailAlloc_1760_, 1, v___x_1730_);
v___x_1732_ = v_reuseFailAlloc_1760_;
goto v_reusejp_1731_;
}
v_reusejp_1731_:
{
lean_object* v___x_1733_; lean_object* v___x_1735_; 
v___x_1733_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__4));
if (v_isShared_1670_ == 0)
{
lean_ctor_set(v___x_1669_, 1, v_fst_1698_);
lean_ctor_set(v___x_1669_, 0, v___x_1733_);
v___x_1735_ = v___x_1669_;
goto v_reusejp_1734_;
}
else
{
lean_object* v_reuseFailAlloc_1759_; 
v_reuseFailAlloc_1759_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1759_, 0, v___x_1733_);
lean_ctor_set(v_reuseFailAlloc_1759_, 1, v_fst_1698_);
v___x_1735_ = v_reuseFailAlloc_1759_;
goto v_reusejp_1734_;
}
v_reusejp_1734_:
{
lean_object* v___x_1737_; 
if (v_isShared_1652_ == 0)
{
lean_ctor_set(v___x_1651_, 1, v_fst_1714_);
lean_ctor_set(v___x_1651_, 0, v___x_1703_);
v___x_1737_ = v___x_1651_;
goto v_reusejp_1736_;
}
else
{
lean_object* v_reuseFailAlloc_1758_; 
v_reuseFailAlloc_1758_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1758_, 0, v___x_1703_);
lean_ctor_set(v_reuseFailAlloc_1758_, 1, v_fst_1714_);
v___x_1737_ = v_reuseFailAlloc_1758_;
goto v_reusejp_1736_;
}
v_reusejp_1736_:
{
lean_object* v___x_1738_; lean_object* v___x_1739_; lean_object* v___x_1740_; lean_object* v___x_1741_; lean_object* v___x_1742_; lean_object* v___x_1743_; 
v___x_1738_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1738_, 0, v___x_1737_);
lean_ctor_set(v___x_1738_, 1, v___x_1655_);
v___x_1739_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1739_, 0, v___x_1735_);
lean_ctor_set(v___x_1739_, 1, v___x_1738_);
v___x_1740_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1740_, 0, v___x_1732_);
lean_ctor_set(v___x_1740_, 1, v___x_1739_);
v___x_1741_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1741_, 0, v___x_1728_);
lean_ctor_set(v___x_1741_, 1, v___x_1740_);
lean_inc_ref(v___x_1725_);
v___x_1742_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1742_, 0, v___x_1725_);
lean_ctor_set(v___x_1742_, 1, v___x_1741_);
v___x_1743_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_1722_, v___x_1742_, v_snd_1715_);
lean_dec_ref_known(v___x_1742_, 2);
if (lean_obj_tag(v___x_1743_) == 0)
{
lean_object* v_a_1744_; lean_object* v___x_1746_; uint8_t v_isShared_1747_; uint8_t v_isSharedCheck_1751_; 
lean_dec_ref(v___x_1725_);
lean_dec(v_targets_636_);
lean_dec(v_factor_424_);
lean_dec(v_xs_421_);
v_a_1744_ = lean_ctor_get(v___x_1743_, 0);
v_isSharedCheck_1751_ = !lean_is_exclusive(v___x_1743_);
if (v_isSharedCheck_1751_ == 0)
{
v___x_1746_ = v___x_1743_;
v_isShared_1747_ = v_isSharedCheck_1751_;
goto v_resetjp_1745_;
}
else
{
lean_inc(v_a_1744_);
lean_dec(v___x_1743_);
v___x_1746_ = lean_box(0);
v_isShared_1747_ = v_isSharedCheck_1751_;
goto v_resetjp_1745_;
}
v_resetjp_1745_:
{
lean_object* v___x_1749_; 
if (v_isShared_1747_ == 0)
{
v___x_1749_ = v___x_1746_;
goto v_reusejp_1748_;
}
else
{
lean_object* v_reuseFailAlloc_1750_; 
v_reuseFailAlloc_1750_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1750_, 0, v_a_1744_);
v___x_1749_ = v_reuseFailAlloc_1750_;
goto v_reusejp_1748_;
}
v_reusejp_1748_:
{
return v___x_1749_;
}
}
}
else
{
lean_object* v_a_1752_; 
v_a_1752_ = lean_ctor_get(v___x_1743_, 0);
lean_inc(v_a_1752_);
lean_dec_ref_known(v___x_1743_, 1);
if (lean_obj_tag(v_targets_636_) == 0)
{
lean_object* v_fst_1753_; lean_object* v_snd_1754_; 
v_fst_1753_ = lean_ctor_get(v_a_1752_, 0);
lean_inc(v_fst_1753_);
v_snd_1754_ = lean_ctor_get(v_a_1752_, 1);
lean_inc(v_snd_1754_);
lean_dec(v_a_1752_);
v___y_527_ = v___x_1725_;
v___y_528_ = v___x_1703_;
v___y_529_ = v_snd_1754_;
v___y_530_ = v_fst_1753_;
v___y_531_ = v___y_1654_;
v___y_532_ = v___x_1655_;
v___y_533_ = v___x_1655_;
goto v___jp_526_;
}
else
{
lean_object* v_fst_1755_; lean_object* v_snd_1756_; lean_object* v_val_1757_; 
v_fst_1755_ = lean_ctor_get(v_a_1752_, 0);
lean_inc(v_fst_1755_);
v_snd_1756_ = lean_ctor_get(v_a_1752_, 1);
lean_inc(v_snd_1756_);
lean_dec(v_a_1752_);
v_val_1757_ = lean_ctor_get(v_targets_636_, 0);
lean_inc(v_val_1757_);
lean_dec_ref_known(v_targets_636_, 1);
v___y_527_ = v___x_1725_;
v___y_528_ = v___x_1703_;
v___y_529_ = v_snd_1756_;
v___y_530_ = v_fst_1755_;
v___y_531_ = v___y_1654_;
v___y_532_ = v___x_1655_;
v___y_533_ = v_val_1757_;
goto v___jp_526_;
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
lean_object* v___x_1770_; lean_object* v___x_1771_; 
lean_inc(v_depth_633_);
lean_dec(v_factor_424_);
lean_dec(v_p_423_);
lean_dec_ref(v_op_420_);
v___x_1770_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__55));
v___x_1771_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_depth_633_, v___x_1770_, v_a_426_);
if (lean_obj_tag(v___x_1771_) == 0)
{
lean_object* v_a_1772_; lean_object* v___x_1774_; uint8_t v_isShared_1775_; uint8_t v_isSharedCheck_1779_; 
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
v_a_1772_ = lean_ctor_get(v___x_1771_, 0);
v_isSharedCheck_1779_ = !lean_is_exclusive(v___x_1771_);
if (v_isSharedCheck_1779_ == 0)
{
v___x_1774_ = v___x_1771_;
v_isShared_1775_ = v_isSharedCheck_1779_;
goto v_resetjp_1773_;
}
else
{
lean_inc(v_a_1772_);
lean_dec(v___x_1771_);
v___x_1774_ = lean_box(0);
v_isShared_1775_ = v_isSharedCheck_1779_;
goto v_resetjp_1773_;
}
v_resetjp_1773_:
{
lean_object* v___x_1777_; 
if (v_isShared_1775_ == 0)
{
v___x_1777_ = v___x_1774_;
goto v_reusejp_1776_;
}
else
{
lean_object* v_reuseFailAlloc_1778_; 
v_reuseFailAlloc_1778_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1778_, 0, v_a_1772_);
v___x_1777_ = v_reuseFailAlloc_1778_;
goto v_reusejp_1776_;
}
v_reusejp_1776_:
{
return v___x_1777_;
}
}
}
else
{
lean_object* v_a_1780_; lean_object* v_fst_1781_; lean_object* v_snd_1782_; lean_object* v___x_1784_; uint8_t v_isShared_1785_; uint8_t v_isSharedCheck_1834_; 
v_a_1780_ = lean_ctor_get(v___x_1771_, 0);
lean_inc(v_a_1780_);
lean_dec_ref_known(v___x_1771_, 1);
v_fst_1781_ = lean_ctor_get(v_a_1780_, 0);
v_snd_1782_ = lean_ctor_get(v_a_1780_, 1);
v_isSharedCheck_1834_ = !lean_is_exclusive(v_a_1780_);
if (v_isSharedCheck_1834_ == 0)
{
v___x_1784_ = v_a_1780_;
v_isShared_1785_ = v_isSharedCheck_1834_;
goto v_resetjp_1783_;
}
else
{
lean_inc(v_snd_1782_);
lean_inc(v_fst_1781_);
lean_dec(v_a_1780_);
v___x_1784_ = lean_box(0);
v_isShared_1785_ = v_isSharedCheck_1834_;
goto v_resetjp_1783_;
}
v_resetjp_1783_:
{
lean_object* v___x_1786_; lean_object* v___x_1787_; lean_object* v___x_1789_; 
v___x_1786_ = lp_TensorEngine_TensorEngine_Rules_Claims_DEPTHMIX__UNIFORM__WEIGHTS;
v___x_1787_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__56));
if (v_isShared_1785_ == 0)
{
lean_ctor_set(v___x_1784_, 1, v_fst_1781_);
lean_ctor_set(v___x_1784_, 0, v___x_1787_);
v___x_1789_ = v___x_1784_;
goto v_reusejp_1788_;
}
else
{
lean_object* v_reuseFailAlloc_1833_; 
v_reuseFailAlloc_1833_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1833_, 0, v___x_1787_);
lean_ctor_set(v_reuseFailAlloc_1833_, 1, v_fst_1781_);
v___x_1789_ = v_reuseFailAlloc_1833_;
goto v_reusejp_1788_;
}
v_reusejp_1788_:
{
lean_object* v___x_1790_; lean_object* v___x_1791_; lean_object* v___x_1792_; 
v___x_1790_ = lean_box(0);
v___x_1791_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1791_, 0, v___x_1789_);
lean_ctor_set(v___x_1791_, 1, v___x_1790_);
v___x_1792_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_1786_, v___x_1791_, v_snd_1782_);
lean_dec_ref_known(v___x_1791_, 2);
if (lean_obj_tag(v___x_1792_) == 0)
{
lean_object* v_a_1793_; lean_object* v___x_1795_; uint8_t v_isShared_1796_; uint8_t v_isSharedCheck_1800_; 
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
v_a_1793_ = lean_ctor_get(v___x_1792_, 0);
v_isSharedCheck_1800_ = !lean_is_exclusive(v___x_1792_);
if (v_isSharedCheck_1800_ == 0)
{
v___x_1795_ = v___x_1792_;
v_isShared_1796_ = v_isSharedCheck_1800_;
goto v_resetjp_1794_;
}
else
{
lean_inc(v_a_1793_);
lean_dec(v___x_1792_);
v___x_1795_ = lean_box(0);
v_isShared_1796_ = v_isSharedCheck_1800_;
goto v_resetjp_1794_;
}
v_resetjp_1794_:
{
lean_object* v___x_1798_; 
if (v_isShared_1796_ == 0)
{
v___x_1798_ = v___x_1795_;
goto v_reusejp_1797_;
}
else
{
lean_object* v_reuseFailAlloc_1799_; 
v_reuseFailAlloc_1799_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1799_, 0, v_a_1793_);
v___x_1798_ = v_reuseFailAlloc_1799_;
goto v_reusejp_1797_;
}
v_reusejp_1797_:
{
return v___x_1798_;
}
}
}
else
{
lean_object* v_a_1801_; lean_object* v_fst_1802_; lean_object* v_snd_1803_; lean_object* v___x_1804_; lean_object* v___x_1805_; lean_object* v___x_1806_; 
v_a_1801_ = lean_ctor_get(v___x_1792_, 0);
lean_inc(v_a_1801_);
lean_dec_ref_known(v___x_1792_, 1);
v_fst_1802_ = lean_ctor_get(v_a_1801_, 0);
lean_inc(v_fst_1802_);
v_snd_1803_ = lean_ctor_get(v_a_1801_, 1);
lean_inc(v_snd_1803_);
lean_dec(v_a_1801_);
v___x_1804_ = lean_unsigned_to_nat(0u);
v___x_1805_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__5));
v___x_1806_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_fst_1802_, v___x_1804_, v___x_1805_, v_snd_1803_);
lean_dec(v_fst_1802_);
if (lean_obj_tag(v___x_1806_) == 0)
{
lean_object* v_a_1807_; lean_object* v___x_1809_; uint8_t v_isShared_1810_; uint8_t v_isSharedCheck_1814_; 
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
v_a_1807_ = lean_ctor_get(v___x_1806_, 0);
v_isSharedCheck_1814_ = !lean_is_exclusive(v___x_1806_);
if (v_isSharedCheck_1814_ == 0)
{
v___x_1809_ = v___x_1806_;
v_isShared_1810_ = v_isSharedCheck_1814_;
goto v_resetjp_1808_;
}
else
{
lean_inc(v_a_1807_);
lean_dec(v___x_1806_);
v___x_1809_ = lean_box(0);
v_isShared_1810_ = v_isSharedCheck_1814_;
goto v_resetjp_1808_;
}
v_resetjp_1808_:
{
lean_object* v___x_1812_; 
if (v_isShared_1810_ == 0)
{
v___x_1812_ = v___x_1809_;
goto v_reusejp_1811_;
}
else
{
lean_object* v_reuseFailAlloc_1813_; 
v_reuseFailAlloc_1813_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1813_, 0, v_a_1807_);
v___x_1812_ = v_reuseFailAlloc_1813_;
goto v_reusejp_1811_;
}
v_reusejp_1811_:
{
return v___x_1812_;
}
}
}
else
{
lean_object* v_a_1815_; lean_object* v___x_1817_; uint8_t v_isShared_1818_; uint8_t v_isSharedCheck_1832_; 
v_a_1815_ = lean_ctor_get(v___x_1806_, 0);
v_isSharedCheck_1832_ = !lean_is_exclusive(v___x_1806_);
if (v_isSharedCheck_1832_ == 0)
{
v___x_1817_ = v___x_1806_;
v_isShared_1818_ = v_isSharedCheck_1832_;
goto v_resetjp_1816_;
}
else
{
lean_inc(v_a_1815_);
lean_dec(v___x_1806_);
v___x_1817_ = lean_box(0);
v_isShared_1818_ = v_isSharedCheck_1832_;
goto v_resetjp_1816_;
}
v_resetjp_1816_:
{
lean_object* v_fst_1819_; lean_object* v_snd_1820_; lean_object* v___x_1822_; uint8_t v_isShared_1823_; uint8_t v_isSharedCheck_1831_; 
v_fst_1819_ = lean_ctor_get(v_a_1815_, 0);
v_snd_1820_ = lean_ctor_get(v_a_1815_, 1);
v_isSharedCheck_1831_ = !lean_is_exclusive(v_a_1815_);
if (v_isSharedCheck_1831_ == 0)
{
v___x_1822_ = v_a_1815_;
v_isShared_1823_ = v_isSharedCheck_1831_;
goto v_resetjp_1821_;
}
else
{
lean_inc(v_snd_1820_);
lean_inc(v_fst_1819_);
lean_dec(v_a_1815_);
v___x_1822_ = lean_box(0);
v_isShared_1823_ = v_isSharedCheck_1831_;
goto v_resetjp_1821_;
}
v_resetjp_1821_:
{
lean_object* v___x_1824_; lean_object* v___x_1826_; 
v___x_1824_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_backward_spec__6(v_g_422_, v_fst_1819_, v_xs_421_, v___x_1790_);
if (v_isShared_1823_ == 0)
{
lean_ctor_set(v___x_1822_, 0, v___x_1824_);
v___x_1826_ = v___x_1822_;
goto v_reusejp_1825_;
}
else
{
lean_object* v_reuseFailAlloc_1830_; 
v_reuseFailAlloc_1830_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1830_, 0, v___x_1824_);
lean_ctor_set(v_reuseFailAlloc_1830_, 1, v_snd_1820_);
v___x_1826_ = v_reuseFailAlloc_1830_;
goto v_reusejp_1825_;
}
v_reusejp_1825_:
{
lean_object* v___x_1828_; 
if (v_isShared_1818_ == 0)
{
lean_ctor_set(v___x_1817_, 0, v___x_1826_);
v___x_1828_ = v___x_1817_;
goto v_reusejp_1827_;
}
else
{
lean_object* v_reuseFailAlloc_1829_; 
v_reuseFailAlloc_1829_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1829_, 0, v___x_1826_);
v___x_1828_ = v_reuseFailAlloc_1829_;
goto v_reusejp_1827_;
}
v_reusejp_1827_:
{
return v___x_1828_;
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
lean_object* v___x_1835_; lean_object* v___x_1836_; lean_object* v___x_1837_; lean_object* v___x_1838_; lean_object* v___x_1839_; lean_object* v___x_1840_; 
lean_dec(v_factor_424_);
lean_dec(v_p_423_);
lean_dec(v_xs_421_);
lean_dec_ref(v_op_420_);
v___x_1835_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1835_, 0, v_g_422_);
v___x_1836_ = lean_box(0);
lean_inc_ref(v___x_1835_);
v___x_1837_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1837_, 0, v___x_1835_);
lean_ctor_set(v___x_1837_, 1, v___x_1836_);
v___x_1838_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1838_, 0, v___x_1835_);
lean_ctor_set(v___x_1838_, 1, v___x_1837_);
v___x_1839_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1839_, 0, v___x_1838_);
lean_ctor_set(v___x_1839_, 1, v_a_426_);
v___x_1840_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1840_, 0, v___x_1839_);
return v___x_1840_;
}
}
else
{
lean_object* v___x_1841_; lean_object* v___x_1842_; 
lean_inc(v_block_634_);
lean_dec(v_factor_424_);
lean_dec(v_p_423_);
lean_dec_ref(v_op_420_);
v___x_1841_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__57));
v___x_1842_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_block_634_, v___x_1841_, v_a_426_);
if (lean_obj_tag(v___x_1842_) == 0)
{
lean_object* v_a_1843_; lean_object* v___x_1845_; uint8_t v_isShared_1846_; uint8_t v_isSharedCheck_1850_; 
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
v_a_1843_ = lean_ctor_get(v___x_1842_, 0);
v_isSharedCheck_1850_ = !lean_is_exclusive(v___x_1842_);
if (v_isSharedCheck_1850_ == 0)
{
v___x_1845_ = v___x_1842_;
v_isShared_1846_ = v_isSharedCheck_1850_;
goto v_resetjp_1844_;
}
else
{
lean_inc(v_a_1843_);
lean_dec(v___x_1842_);
v___x_1845_ = lean_box(0);
v_isShared_1846_ = v_isSharedCheck_1850_;
goto v_resetjp_1844_;
}
v_resetjp_1844_:
{
lean_object* v___x_1848_; 
if (v_isShared_1846_ == 0)
{
v___x_1848_ = v___x_1845_;
goto v_reusejp_1847_;
}
else
{
lean_object* v_reuseFailAlloc_1849_; 
v_reuseFailAlloc_1849_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1849_, 0, v_a_1843_);
v___x_1848_ = v_reuseFailAlloc_1849_;
goto v_reusejp_1847_;
}
v_reusejp_1847_:
{
return v___x_1848_;
}
}
}
else
{
lean_object* v_a_1851_; lean_object* v_fst_1852_; lean_object* v_snd_1853_; lean_object* v___x_1855_; uint8_t v_isShared_1856_; uint8_t v_isSharedCheck_1976_; 
v_a_1851_ = lean_ctor_get(v___x_1842_, 0);
lean_inc(v_a_1851_);
lean_dec_ref_known(v___x_1842_, 1);
v_fst_1852_ = lean_ctor_get(v_a_1851_, 0);
v_snd_1853_ = lean_ctor_get(v_a_1851_, 1);
v_isSharedCheck_1976_ = !lean_is_exclusive(v_a_1851_);
if (v_isSharedCheck_1976_ == 0)
{
v___x_1855_ = v_a_1851_;
v_isShared_1856_ = v_isSharedCheck_1976_;
goto v_resetjp_1854_;
}
else
{
lean_inc(v_snd_1853_);
lean_inc(v_fst_1852_);
lean_dec(v_a_1851_);
v___x_1855_ = lean_box(0);
v_isShared_1856_ = v_isSharedCheck_1976_;
goto v_resetjp_1854_;
}
v_resetjp_1854_:
{
lean_object* v___x_1857_; lean_object* v___x_1858_; lean_object* v___x_1860_; 
v___x_1857_ = lp_TensorEngine_TensorEngine_Rules_Claims_BLOCK__SOFTMAX__WEIGHTS;
v___x_1858_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__28));
if (v_isShared_1856_ == 0)
{
lean_ctor_set(v___x_1855_, 1, v_fst_1852_);
lean_ctor_set(v___x_1855_, 0, v___x_1858_);
v___x_1860_ = v___x_1855_;
goto v_reusejp_1859_;
}
else
{
lean_object* v_reuseFailAlloc_1975_; 
v_reuseFailAlloc_1975_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1975_, 0, v___x_1858_);
lean_ctor_set(v_reuseFailAlloc_1975_, 1, v_fst_1852_);
v___x_1860_ = v_reuseFailAlloc_1975_;
goto v_reusejp_1859_;
}
v_reusejp_1859_:
{
lean_object* v___x_1861_; lean_object* v___x_1862_; lean_object* v___x_1863_; 
v___x_1861_ = lean_box(0);
v___x_1862_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1862_, 0, v___x_1860_);
lean_ctor_set(v___x_1862_, 1, v___x_1861_);
v___x_1863_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_1857_, v___x_1862_, v_snd_1853_);
if (lean_obj_tag(v___x_1863_) == 0)
{
lean_object* v_a_1864_; lean_object* v___x_1866_; uint8_t v_isShared_1867_; uint8_t v_isSharedCheck_1871_; 
lean_dec_ref_known(v___x_1862_, 2);
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
v_a_1864_ = lean_ctor_get(v___x_1863_, 0);
v_isSharedCheck_1871_ = !lean_is_exclusive(v___x_1863_);
if (v_isSharedCheck_1871_ == 0)
{
v___x_1866_ = v___x_1863_;
v_isShared_1867_ = v_isSharedCheck_1871_;
goto v_resetjp_1865_;
}
else
{
lean_inc(v_a_1864_);
lean_dec(v___x_1863_);
v___x_1866_ = lean_box(0);
v_isShared_1867_ = v_isSharedCheck_1871_;
goto v_resetjp_1865_;
}
v_resetjp_1865_:
{
lean_object* v___x_1869_; 
if (v_isShared_1867_ == 0)
{
v___x_1869_ = v___x_1866_;
goto v_reusejp_1868_;
}
else
{
lean_object* v_reuseFailAlloc_1870_; 
v_reuseFailAlloc_1870_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1870_, 0, v_a_1864_);
v___x_1869_ = v_reuseFailAlloc_1870_;
goto v_reusejp_1868_;
}
v_reusejp_1868_:
{
return v___x_1869_;
}
}
}
else
{
lean_object* v_a_1872_; lean_object* v_fst_1873_; lean_object* v_snd_1874_; lean_object* v___x_1876_; uint8_t v_isShared_1877_; uint8_t v_isSharedCheck_1974_; 
v_a_1872_ = lean_ctor_get(v___x_1863_, 0);
lean_inc(v_a_1872_);
lean_dec_ref_known(v___x_1863_, 1);
v_fst_1873_ = lean_ctor_get(v_a_1872_, 0);
v_snd_1874_ = lean_ctor_get(v_a_1872_, 1);
v_isSharedCheck_1974_ = !lean_is_exclusive(v_a_1872_);
if (v_isSharedCheck_1974_ == 0)
{
v___x_1876_ = v_a_1872_;
v_isShared_1877_ = v_isSharedCheck_1974_;
goto v_resetjp_1875_;
}
else
{
lean_inc(v_snd_1874_);
lean_inc(v_fst_1873_);
lean_dec(v_a_1872_);
v___x_1876_ = lean_box(0);
v_isShared_1877_ = v_isSharedCheck_1974_;
goto v_resetjp_1875_;
}
v_resetjp_1875_:
{
lean_object* v___x_1878_; lean_object* v___x_1879_; lean_object* v___x_1880_; 
v___x_1878_ = lean_unsigned_to_nat(0u);
v___x_1879_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__5));
v___x_1880_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_fst_1873_, v___x_1878_, v___x_1879_, v_snd_1874_);
lean_dec(v_fst_1873_);
if (lean_obj_tag(v___x_1880_) == 0)
{
lean_object* v_a_1881_; lean_object* v___x_1883_; uint8_t v_isShared_1884_; uint8_t v_isSharedCheck_1888_; 
lean_del_object(v___x_1876_);
lean_dec_ref_known(v___x_1862_, 2);
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
v_a_1881_ = lean_ctor_get(v___x_1880_, 0);
v_isSharedCheck_1888_ = !lean_is_exclusive(v___x_1880_);
if (v_isSharedCheck_1888_ == 0)
{
v___x_1883_ = v___x_1880_;
v_isShared_1884_ = v_isSharedCheck_1888_;
goto v_resetjp_1882_;
}
else
{
lean_inc(v_a_1881_);
lean_dec(v___x_1880_);
v___x_1883_ = lean_box(0);
v_isShared_1884_ = v_isSharedCheck_1888_;
goto v_resetjp_1882_;
}
v_resetjp_1882_:
{
lean_object* v___x_1886_; 
if (v_isShared_1884_ == 0)
{
v___x_1886_ = v___x_1883_;
goto v_reusejp_1885_;
}
else
{
lean_object* v_reuseFailAlloc_1887_; 
v_reuseFailAlloc_1887_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1887_, 0, v_a_1881_);
v___x_1886_ = v_reuseFailAlloc_1887_;
goto v_reusejp_1885_;
}
v_reusejp_1885_:
{
return v___x_1886_;
}
}
}
else
{
lean_object* v_a_1889_; lean_object* v_fst_1890_; lean_object* v_snd_1891_; lean_object* v___x_1893_; uint8_t v_isShared_1894_; uint8_t v_isSharedCheck_1973_; 
v_a_1889_ = lean_ctor_get(v___x_1880_, 0);
lean_inc(v_a_1889_);
lean_dec_ref_known(v___x_1880_, 1);
v_fst_1890_ = lean_ctor_get(v_a_1889_, 0);
v_snd_1891_ = lean_ctor_get(v_a_1889_, 1);
v_isSharedCheck_1973_ = !lean_is_exclusive(v_a_1889_);
if (v_isSharedCheck_1973_ == 0)
{
v___x_1893_ = v_a_1889_;
v_isShared_1894_ = v_isSharedCheck_1973_;
goto v_resetjp_1892_;
}
else
{
lean_inc(v_snd_1891_);
lean_inc(v_fst_1890_);
lean_dec(v_a_1889_);
v___x_1893_ = lean_box(0);
v_isShared_1894_ = v_isSharedCheck_1973_;
goto v_resetjp_1892_;
}
v_resetjp_1892_:
{
lean_object* v___x_1895_; lean_object* v___x_1896_; 
v___x_1895_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__2));
v___x_1896_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_421_, v___x_1878_, v___x_1895_, v_snd_1891_);
lean_dec(v_xs_421_);
if (lean_obj_tag(v___x_1896_) == 0)
{
lean_object* v_a_1897_; lean_object* v___x_1899_; uint8_t v_isShared_1900_; uint8_t v_isSharedCheck_1904_; 
lean_del_object(v___x_1893_);
lean_dec(v_fst_1890_);
lean_del_object(v___x_1876_);
lean_dec_ref_known(v___x_1862_, 2);
lean_dec(v_g_422_);
v_a_1897_ = lean_ctor_get(v___x_1896_, 0);
v_isSharedCheck_1904_ = !lean_is_exclusive(v___x_1896_);
if (v_isSharedCheck_1904_ == 0)
{
v___x_1899_ = v___x_1896_;
v_isShared_1900_ = v_isSharedCheck_1904_;
goto v_resetjp_1898_;
}
else
{
lean_inc(v_a_1897_);
lean_dec(v___x_1896_);
v___x_1899_ = lean_box(0);
v_isShared_1900_ = v_isSharedCheck_1904_;
goto v_resetjp_1898_;
}
v_resetjp_1898_:
{
lean_object* v___x_1902_; 
if (v_isShared_1900_ == 0)
{
v___x_1902_ = v___x_1899_;
goto v_reusejp_1901_;
}
else
{
lean_object* v_reuseFailAlloc_1903_; 
v_reuseFailAlloc_1903_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1903_, 0, v_a_1897_);
v___x_1902_ = v_reuseFailAlloc_1903_;
goto v_reusejp_1901_;
}
v_reusejp_1901_:
{
return v___x_1902_;
}
}
}
else
{
lean_object* v_a_1905_; lean_object* v_fst_1906_; lean_object* v_snd_1907_; lean_object* v___x_1909_; uint8_t v_isShared_1910_; uint8_t v_isSharedCheck_1972_; 
v_a_1905_ = lean_ctor_get(v___x_1896_, 0);
lean_inc(v_a_1905_);
lean_dec_ref_known(v___x_1896_, 1);
v_fst_1906_ = lean_ctor_get(v_a_1905_, 0);
v_snd_1907_ = lean_ctor_get(v_a_1905_, 1);
v_isSharedCheck_1972_ = !lean_is_exclusive(v_a_1905_);
if (v_isSharedCheck_1972_ == 0)
{
v___x_1909_ = v_a_1905_;
v_isShared_1910_ = v_isSharedCheck_1972_;
goto v_resetjp_1908_;
}
else
{
lean_inc(v_snd_1907_);
lean_inc(v_fst_1906_);
lean_dec(v_a_1905_);
v___x_1909_ = lean_box(0);
v_isShared_1910_ = v_isSharedCheck_1972_;
goto v_resetjp_1908_;
}
v_resetjp_1908_:
{
lean_object* v___x_1911_; lean_object* v___x_1912_; lean_object* v___x_1913_; lean_object* v___x_1915_; 
v___x_1911_ = lp_TensorEngine_TensorEngine_Rules_Claims_BLOCK__SOFTMAX__DERIVATIVE;
v___x_1912_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg___closed__3));
lean_inc(v_g_422_);
v___x_1913_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_g_422_, v_fst_1906_);
if (v_isShared_1910_ == 0)
{
lean_ctor_set(v___x_1909_, 1, v___x_1913_);
lean_ctor_set(v___x_1909_, 0, v___x_1912_);
v___x_1915_ = v___x_1909_;
goto v_reusejp_1914_;
}
else
{
lean_object* v_reuseFailAlloc_1971_; 
v_reuseFailAlloc_1971_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1971_, 0, v___x_1912_);
lean_ctor_set(v_reuseFailAlloc_1971_, 1, v___x_1913_);
v___x_1915_ = v_reuseFailAlloc_1971_;
goto v_reusejp_1914_;
}
v_reusejp_1914_:
{
lean_object* v___x_1917_; 
if (v_isShared_1894_ == 0)
{
lean_ctor_set_tag(v___x_1893_, 1);
lean_ctor_set(v___x_1893_, 1, v___x_1862_);
lean_ctor_set(v___x_1893_, 0, v___x_1915_);
v___x_1917_ = v___x_1893_;
goto v_reusejp_1916_;
}
else
{
lean_object* v_reuseFailAlloc_1970_; 
v_reuseFailAlloc_1970_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1970_, 0, v___x_1915_);
lean_ctor_set(v_reuseFailAlloc_1970_, 1, v___x_1862_);
v___x_1917_ = v_reuseFailAlloc_1970_;
goto v_reusejp_1916_;
}
v_reusejp_1916_:
{
lean_object* v___x_1918_; 
v___x_1918_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_1911_, v___x_1917_, v_snd_1907_);
lean_dec_ref(v___x_1917_);
if (lean_obj_tag(v___x_1918_) == 0)
{
lean_object* v_a_1919_; lean_object* v___x_1921_; uint8_t v_isShared_1922_; uint8_t v_isSharedCheck_1926_; 
lean_dec(v_fst_1890_);
lean_del_object(v___x_1876_);
lean_dec(v_g_422_);
v_a_1919_ = lean_ctor_get(v___x_1918_, 0);
v_isSharedCheck_1926_ = !lean_is_exclusive(v___x_1918_);
if (v_isSharedCheck_1926_ == 0)
{
v___x_1921_ = v___x_1918_;
v_isShared_1922_ = v_isSharedCheck_1926_;
goto v_resetjp_1920_;
}
else
{
lean_inc(v_a_1919_);
lean_dec(v___x_1918_);
v___x_1921_ = lean_box(0);
v_isShared_1922_ = v_isSharedCheck_1926_;
goto v_resetjp_1920_;
}
v_resetjp_1920_:
{
lean_object* v___x_1924_; 
if (v_isShared_1922_ == 0)
{
v___x_1924_ = v___x_1921_;
goto v_reusejp_1923_;
}
else
{
lean_object* v_reuseFailAlloc_1925_; 
v_reuseFailAlloc_1925_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1925_, 0, v_a_1919_);
v___x_1924_ = v_reuseFailAlloc_1925_;
goto v_reusejp_1923_;
}
v_reusejp_1923_:
{
return v___x_1924_;
}
}
}
else
{
lean_object* v_a_1927_; lean_object* v_fst_1928_; lean_object* v_snd_1929_; lean_object* v___x_1931_; uint8_t v_isShared_1932_; uint8_t v_isSharedCheck_1969_; 
v_a_1927_ = lean_ctor_get(v___x_1918_, 0);
lean_inc(v_a_1927_);
lean_dec_ref_known(v___x_1918_, 1);
v_fst_1928_ = lean_ctor_get(v_a_1927_, 0);
v_snd_1929_ = lean_ctor_get(v_a_1927_, 1);
v_isSharedCheck_1969_ = !lean_is_exclusive(v_a_1927_);
if (v_isSharedCheck_1969_ == 0)
{
v___x_1931_ = v_a_1927_;
v_isShared_1932_ = v_isSharedCheck_1969_;
goto v_resetjp_1930_;
}
else
{
lean_inc(v_snd_1929_);
lean_inc(v_fst_1928_);
lean_dec(v_a_1927_);
v___x_1931_ = lean_box(0);
v_isShared_1932_ = v_isSharedCheck_1969_;
goto v_resetjp_1930_;
}
v_resetjp_1930_:
{
lean_object* v___x_1933_; lean_object* v___x_1934_; 
v___x_1933_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__58));
v___x_1934_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_fst_1928_, v___x_1878_, v___x_1933_, v_snd_1929_);
lean_dec(v_fst_1928_);
if (lean_obj_tag(v___x_1934_) == 0)
{
lean_object* v_a_1935_; lean_object* v___x_1937_; uint8_t v_isShared_1938_; uint8_t v_isSharedCheck_1942_; 
lean_del_object(v___x_1931_);
lean_dec(v_fst_1890_);
lean_del_object(v___x_1876_);
lean_dec(v_g_422_);
v_a_1935_ = lean_ctor_get(v___x_1934_, 0);
v_isSharedCheck_1942_ = !lean_is_exclusive(v___x_1934_);
if (v_isSharedCheck_1942_ == 0)
{
v___x_1937_ = v___x_1934_;
v_isShared_1938_ = v_isSharedCheck_1942_;
goto v_resetjp_1936_;
}
else
{
lean_inc(v_a_1935_);
lean_dec(v___x_1934_);
v___x_1937_ = lean_box(0);
v_isShared_1938_ = v_isSharedCheck_1942_;
goto v_resetjp_1936_;
}
v_resetjp_1936_:
{
lean_object* v___x_1940_; 
if (v_isShared_1938_ == 0)
{
v___x_1940_ = v___x_1937_;
goto v_reusejp_1939_;
}
else
{
lean_object* v_reuseFailAlloc_1941_; 
v_reuseFailAlloc_1941_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1941_, 0, v_a_1935_);
v___x_1940_ = v_reuseFailAlloc_1941_;
goto v_reusejp_1939_;
}
v_reusejp_1939_:
{
return v___x_1940_;
}
}
}
else
{
lean_object* v_a_1943_; lean_object* v___x_1945_; uint8_t v_isShared_1946_; uint8_t v_isSharedCheck_1968_; 
v_a_1943_ = lean_ctor_get(v___x_1934_, 0);
v_isSharedCheck_1968_ = !lean_is_exclusive(v___x_1934_);
if (v_isSharedCheck_1968_ == 0)
{
v___x_1945_ = v___x_1934_;
v_isShared_1946_ = v_isSharedCheck_1968_;
goto v_resetjp_1944_;
}
else
{
lean_inc(v_a_1943_);
lean_dec(v___x_1934_);
v___x_1945_ = lean_box(0);
v_isShared_1946_ = v_isSharedCheck_1968_;
goto v_resetjp_1944_;
}
v_resetjp_1944_:
{
lean_object* v_fst_1947_; lean_object* v_snd_1948_; lean_object* v___x_1950_; uint8_t v_isShared_1951_; uint8_t v_isSharedCheck_1967_; 
v_fst_1947_ = lean_ctor_get(v_a_1943_, 0);
v_snd_1948_ = lean_ctor_get(v_a_1943_, 1);
v_isSharedCheck_1967_ = !lean_is_exclusive(v_a_1943_);
if (v_isSharedCheck_1967_ == 0)
{
v___x_1950_ = v_a_1943_;
v_isShared_1951_ = v_isSharedCheck_1967_;
goto v_resetjp_1949_;
}
else
{
lean_inc(v_snd_1948_);
lean_inc(v_fst_1947_);
lean_dec(v_a_1943_);
v___x_1950_ = lean_box(0);
v_isShared_1951_ = v_isSharedCheck_1967_;
goto v_resetjp_1949_;
}
v_resetjp_1949_:
{
lean_object* v___x_1952_; lean_object* v___x_1953_; lean_object* v___x_1954_; lean_object* v___x_1956_; 
v___x_1952_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_g_422_, v_fst_1890_);
v___x_1953_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1953_, 0, v___x_1952_);
v___x_1954_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1954_, 0, v_fst_1947_);
if (v_isShared_1932_ == 0)
{
lean_ctor_set_tag(v___x_1931_, 1);
lean_ctor_set(v___x_1931_, 1, v___x_1861_);
lean_ctor_set(v___x_1931_, 0, v___x_1954_);
v___x_1956_ = v___x_1931_;
goto v_reusejp_1955_;
}
else
{
lean_object* v_reuseFailAlloc_1966_; 
v_reuseFailAlloc_1966_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1966_, 0, v___x_1954_);
lean_ctor_set(v_reuseFailAlloc_1966_, 1, v___x_1861_);
v___x_1956_ = v_reuseFailAlloc_1966_;
goto v_reusejp_1955_;
}
v_reusejp_1955_:
{
lean_object* v___x_1958_; 
if (v_isShared_1877_ == 0)
{
lean_ctor_set_tag(v___x_1876_, 1);
lean_ctor_set(v___x_1876_, 1, v___x_1956_);
lean_ctor_set(v___x_1876_, 0, v___x_1953_);
v___x_1958_ = v___x_1876_;
goto v_reusejp_1957_;
}
else
{
lean_object* v_reuseFailAlloc_1965_; 
v_reuseFailAlloc_1965_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1965_, 0, v___x_1953_);
lean_ctor_set(v_reuseFailAlloc_1965_, 1, v___x_1956_);
v___x_1958_ = v_reuseFailAlloc_1965_;
goto v_reusejp_1957_;
}
v_reusejp_1957_:
{
lean_object* v___x_1960_; 
if (v_isShared_1951_ == 0)
{
lean_ctor_set(v___x_1950_, 0, v___x_1958_);
v___x_1960_ = v___x_1950_;
goto v_reusejp_1959_;
}
else
{
lean_object* v_reuseFailAlloc_1964_; 
v_reuseFailAlloc_1964_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1964_, 0, v___x_1958_);
lean_ctor_set(v_reuseFailAlloc_1964_, 1, v_snd_1948_);
v___x_1960_ = v_reuseFailAlloc_1964_;
goto v_reusejp_1959_;
}
v_reusejp_1959_:
{
lean_object* v___x_1962_; 
if (v_isShared_1946_ == 0)
{
lean_ctor_set(v___x_1945_, 0, v___x_1960_);
v___x_1962_ = v___x_1945_;
goto v_reusejp_1961_;
}
else
{
lean_object* v_reuseFailAlloc_1963_; 
v_reuseFailAlloc_1963_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1963_, 0, v___x_1960_);
v___x_1962_ = v_reuseFailAlloc_1963_;
goto v_reusejp_1961_;
}
v_reusejp_1961_:
{
return v___x_1962_;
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
lean_object* v___x_1977_; lean_object* v___x_1978_; lean_object* v___x_1979_; lean_object* v___x_1980_; lean_object* v___x_1981_; 
lean_dec(v_factor_424_);
lean_dec(v_p_423_);
lean_dec(v_xs_421_);
lean_dec_ref(v_op_420_);
v___x_1977_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1977_, 0, v_g_422_);
v___x_1978_ = lean_box(0);
v___x_1979_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1979_, 0, v___x_1977_);
lean_ctor_set(v___x_1979_, 1, v___x_1978_);
v___x_1980_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1980_, 0, v___x_1979_);
lean_ctor_set(v___x_1980_, 1, v_a_426_);
v___x_1981_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1981_, 0, v___x_1980_);
return v___x_1981_;
}
}
else
{
lean_object* v___x_1982_; lean_object* v___x_1983_; 
lean_dec(v_p_423_);
lean_dec(v_xs_421_);
lean_dec_ref(v_op_420_);
v___x_1982_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__0));
v___x_1983_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_factor_424_, v___x_1982_, v_a_426_);
if (lean_obj_tag(v___x_1983_) == 0)
{
lean_object* v_a_1984_; lean_object* v___x_1986_; uint8_t v_isShared_1987_; uint8_t v_isSharedCheck_1991_; 
lean_dec(v_g_422_);
v_a_1984_ = lean_ctor_get(v___x_1983_, 0);
v_isSharedCheck_1991_ = !lean_is_exclusive(v___x_1983_);
if (v_isSharedCheck_1991_ == 0)
{
v___x_1986_ = v___x_1983_;
v_isShared_1987_ = v_isSharedCheck_1991_;
goto v_resetjp_1985_;
}
else
{
lean_inc(v_a_1984_);
lean_dec(v___x_1983_);
v___x_1986_ = lean_box(0);
v_isShared_1987_ = v_isSharedCheck_1991_;
goto v_resetjp_1985_;
}
v_resetjp_1985_:
{
lean_object* v___x_1989_; 
if (v_isShared_1987_ == 0)
{
v___x_1989_ = v___x_1986_;
goto v_reusejp_1988_;
}
else
{
lean_object* v_reuseFailAlloc_1990_; 
v_reuseFailAlloc_1990_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1990_, 0, v_a_1984_);
v___x_1989_ = v_reuseFailAlloc_1990_;
goto v_reusejp_1988_;
}
v_reusejp_1988_:
{
return v___x_1989_;
}
}
}
else
{
lean_object* v_a_1992_; lean_object* v_fst_1993_; lean_object* v_snd_1994_; lean_object* v___x_1996_; uint8_t v_isShared_1997_; uint8_t v_isSharedCheck_2054_; 
v_a_1992_ = lean_ctor_get(v___x_1983_, 0);
lean_inc(v_a_1992_);
lean_dec_ref_known(v___x_1983_, 1);
v_fst_1993_ = lean_ctor_get(v_a_1992_, 0);
v_snd_1994_ = lean_ctor_get(v_a_1992_, 1);
v_isSharedCheck_2054_ = !lean_is_exclusive(v_a_1992_);
if (v_isSharedCheck_2054_ == 0)
{
v___x_1996_ = v_a_1992_;
v_isShared_1997_ = v_isSharedCheck_2054_;
goto v_resetjp_1995_;
}
else
{
lean_inc(v_snd_1994_);
lean_inc(v_fst_1993_);
lean_dec(v_a_1992_);
v___x_1996_ = lean_box(0);
v_isShared_1997_ = v_isSharedCheck_2054_;
goto v_resetjp_1995_;
}
v_resetjp_1995_:
{
lean_object* v___x_1998_; lean_object* v___x_1999_; lean_object* v___x_2001_; 
v___x_1998_ = lp_TensorEngine_TensorEngine_Rules_Claims_DROPOUT__FORWARD;
v___x_1999_ = ((lean_object*)(lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__3___closed__0));
if (v_isShared_1997_ == 0)
{
lean_ctor_set(v___x_1996_, 1, v_g_422_);
lean_ctor_set(v___x_1996_, 0, v___x_1999_);
v___x_2001_ = v___x_1996_;
goto v_reusejp_2000_;
}
else
{
lean_object* v_reuseFailAlloc_2053_; 
v_reuseFailAlloc_2053_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2053_, 0, v___x_1999_);
lean_ctor_set(v_reuseFailAlloc_2053_, 1, v_g_422_);
v___x_2001_ = v_reuseFailAlloc_2053_;
goto v_reusejp_2000_;
}
v_reusejp_2000_:
{
lean_object* v___x_2002_; lean_object* v___x_2003_; lean_object* v___x_2004_; lean_object* v___x_2005_; lean_object* v___x_2006_; lean_object* v___x_2007_; 
v___x_2002_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__59));
v___x_2003_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2003_, 0, v___x_2002_);
lean_ctor_set(v___x_2003_, 1, v_fst_1993_);
v___x_2004_ = lean_box(0);
v___x_2005_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2005_, 0, v___x_2003_);
lean_ctor_set(v___x_2005_, 1, v___x_2004_);
v___x_2006_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2006_, 0, v___x_2001_);
lean_ctor_set(v___x_2006_, 1, v___x_2005_);
v___x_2007_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_1998_, v___x_2006_, v_snd_1994_);
lean_dec_ref_known(v___x_2006_, 2);
if (lean_obj_tag(v___x_2007_) == 0)
{
lean_object* v_a_2008_; lean_object* v___x_2010_; uint8_t v_isShared_2011_; uint8_t v_isSharedCheck_2015_; 
v_a_2008_ = lean_ctor_get(v___x_2007_, 0);
v_isSharedCheck_2015_ = !lean_is_exclusive(v___x_2007_);
if (v_isSharedCheck_2015_ == 0)
{
v___x_2010_ = v___x_2007_;
v_isShared_2011_ = v_isSharedCheck_2015_;
goto v_resetjp_2009_;
}
else
{
lean_inc(v_a_2008_);
lean_dec(v___x_2007_);
v___x_2010_ = lean_box(0);
v_isShared_2011_ = v_isSharedCheck_2015_;
goto v_resetjp_2009_;
}
v_resetjp_2009_:
{
lean_object* v___x_2013_; 
if (v_isShared_2011_ == 0)
{
v___x_2013_ = v___x_2010_;
goto v_reusejp_2012_;
}
else
{
lean_object* v_reuseFailAlloc_2014_; 
v_reuseFailAlloc_2014_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2014_, 0, v_a_2008_);
v___x_2013_ = v_reuseFailAlloc_2014_;
goto v_reusejp_2012_;
}
v_reusejp_2012_:
{
return v___x_2013_;
}
}
}
else
{
lean_object* v_a_2016_; lean_object* v_fst_2017_; lean_object* v_snd_2018_; lean_object* v___x_2020_; uint8_t v_isShared_2021_; uint8_t v_isSharedCheck_2052_; 
v_a_2016_ = lean_ctor_get(v___x_2007_, 0);
lean_inc(v_a_2016_);
lean_dec_ref_known(v___x_2007_, 1);
v_fst_2017_ = lean_ctor_get(v_a_2016_, 0);
v_snd_2018_ = lean_ctor_get(v_a_2016_, 1);
v_isSharedCheck_2052_ = !lean_is_exclusive(v_a_2016_);
if (v_isSharedCheck_2052_ == 0)
{
v___x_2020_ = v_a_2016_;
v_isShared_2021_ = v_isSharedCheck_2052_;
goto v_resetjp_2019_;
}
else
{
lean_inc(v_snd_2018_);
lean_inc(v_fst_2017_);
lean_dec(v_a_2016_);
v___x_2020_ = lean_box(0);
v_isShared_2021_ = v_isSharedCheck_2052_;
goto v_resetjp_2019_;
}
v_resetjp_2019_:
{
lean_object* v___x_2022_; 
v___x_2022_ = lp_TensorEngine_TensorEngine_Rules_maxOf(v_fst_2017_, v_snd_2018_);
if (lean_obj_tag(v___x_2022_) == 0)
{
lean_object* v_a_2023_; lean_object* v___x_2025_; uint8_t v_isShared_2026_; uint8_t v_isSharedCheck_2030_; 
lean_del_object(v___x_2020_);
v_a_2023_ = lean_ctor_get(v___x_2022_, 0);
v_isSharedCheck_2030_ = !lean_is_exclusive(v___x_2022_);
if (v_isSharedCheck_2030_ == 0)
{
v___x_2025_ = v___x_2022_;
v_isShared_2026_ = v_isSharedCheck_2030_;
goto v_resetjp_2024_;
}
else
{
lean_inc(v_a_2023_);
lean_dec(v___x_2022_);
v___x_2025_ = lean_box(0);
v_isShared_2026_ = v_isSharedCheck_2030_;
goto v_resetjp_2024_;
}
v_resetjp_2024_:
{
lean_object* v___x_2028_; 
if (v_isShared_2026_ == 0)
{
v___x_2028_ = v___x_2025_;
goto v_reusejp_2027_;
}
else
{
lean_object* v_reuseFailAlloc_2029_; 
v_reuseFailAlloc_2029_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2029_, 0, v_a_2023_);
v___x_2028_ = v_reuseFailAlloc_2029_;
goto v_reusejp_2027_;
}
v_reusejp_2027_:
{
return v___x_2028_;
}
}
}
else
{
lean_object* v_a_2031_; lean_object* v___x_2033_; uint8_t v_isShared_2034_; uint8_t v_isSharedCheck_2051_; 
v_a_2031_ = lean_ctor_get(v___x_2022_, 0);
v_isSharedCheck_2051_ = !lean_is_exclusive(v___x_2022_);
if (v_isSharedCheck_2051_ == 0)
{
v___x_2033_ = v___x_2022_;
v_isShared_2034_ = v_isSharedCheck_2051_;
goto v_resetjp_2032_;
}
else
{
lean_inc(v_a_2031_);
lean_dec(v___x_2022_);
v___x_2033_ = lean_box(0);
v_isShared_2034_ = v_isSharedCheck_2051_;
goto v_resetjp_2032_;
}
v_resetjp_2032_:
{
lean_object* v_fst_2035_; lean_object* v_snd_2036_; lean_object* v___x_2038_; uint8_t v_isShared_2039_; uint8_t v_isSharedCheck_2050_; 
v_fst_2035_ = lean_ctor_get(v_a_2031_, 0);
v_snd_2036_ = lean_ctor_get(v_a_2031_, 1);
v_isSharedCheck_2050_ = !lean_is_exclusive(v_a_2031_);
if (v_isSharedCheck_2050_ == 0)
{
v___x_2038_ = v_a_2031_;
v_isShared_2039_ = v_isSharedCheck_2050_;
goto v_resetjp_2037_;
}
else
{
lean_inc(v_snd_2036_);
lean_inc(v_fst_2035_);
lean_dec(v_a_2031_);
v___x_2038_ = lean_box(0);
v_isShared_2039_ = v_isSharedCheck_2050_;
goto v_resetjp_2037_;
}
v_resetjp_2037_:
{
lean_object* v___x_2040_; lean_object* v___x_2042_; 
v___x_2040_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_2040_, 0, v_fst_2035_);
if (v_isShared_2021_ == 0)
{
lean_ctor_set_tag(v___x_2020_, 1);
lean_ctor_set(v___x_2020_, 1, v___x_2004_);
lean_ctor_set(v___x_2020_, 0, v___x_2040_);
v___x_2042_ = v___x_2020_;
goto v_reusejp_2041_;
}
else
{
lean_object* v_reuseFailAlloc_2049_; 
v_reuseFailAlloc_2049_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2049_, 0, v___x_2040_);
lean_ctor_set(v_reuseFailAlloc_2049_, 1, v___x_2004_);
v___x_2042_ = v_reuseFailAlloc_2049_;
goto v_reusejp_2041_;
}
v_reusejp_2041_:
{
lean_object* v___x_2044_; 
if (v_isShared_2039_ == 0)
{
lean_ctor_set(v___x_2038_, 0, v___x_2042_);
v___x_2044_ = v___x_2038_;
goto v_reusejp_2043_;
}
else
{
lean_object* v_reuseFailAlloc_2048_; 
v_reuseFailAlloc_2048_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2048_, 0, v___x_2042_);
lean_ctor_set(v_reuseFailAlloc_2048_, 1, v_snd_2036_);
v___x_2044_ = v_reuseFailAlloc_2048_;
goto v_reusejp_2043_;
}
v_reusejp_2043_:
{
lean_object* v___x_2046_; 
if (v_isShared_2034_ == 0)
{
lean_ctor_set(v___x_2033_, 0, v___x_2044_);
v___x_2046_ = v___x_2033_;
goto v_reusejp_2045_;
}
else
{
lean_object* v_reuseFailAlloc_2047_; 
v_reuseFailAlloc_2047_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2047_, 0, v___x_2044_);
v___x_2046_ = v_reuseFailAlloc_2047_;
goto v_reusejp_2045_;
}
v_reusejp_2045_:
{
return v___x_2046_;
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
lean_object* v___x_2055_; lean_object* v___x_2056_; lean_object* v___x_2057_; 
lean_inc(v_inputSizes_638_);
lean_inc(v_keys_630_);
lean_dec(v_factor_424_);
lean_dec(v_p_423_);
lean_dec_ref(v_op_420_);
v___x_2055_ = lean_unsigned_to_nat(1u);
v___x_2056_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__60));
v___x_2057_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_inputSizes_638_, v___x_2055_, v___x_2056_, v_a_426_);
if (lean_obj_tag(v___x_2057_) == 0)
{
lean_object* v_a_2058_; lean_object* v___x_2060_; uint8_t v_isShared_2061_; uint8_t v_isSharedCheck_2065_; 
lean_dec_ref(v_valueIndependence_655_);
lean_dec(v_inputSizes_638_);
lean_dec(v_keys_630_);
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
v_a_2058_ = lean_ctor_get(v___x_2057_, 0);
v_isSharedCheck_2065_ = !lean_is_exclusive(v___x_2057_);
if (v_isSharedCheck_2065_ == 0)
{
v___x_2060_ = v___x_2057_;
v_isShared_2061_ = v_isSharedCheck_2065_;
goto v_resetjp_2059_;
}
else
{
lean_inc(v_a_2058_);
lean_dec(v___x_2057_);
v___x_2060_ = lean_box(0);
v_isShared_2061_ = v_isSharedCheck_2065_;
goto v_resetjp_2059_;
}
v_resetjp_2059_:
{
lean_object* v___x_2063_; 
if (v_isShared_2061_ == 0)
{
v___x_2063_ = v___x_2060_;
goto v_reusejp_2062_;
}
else
{
lean_object* v_reuseFailAlloc_2064_; 
v_reuseFailAlloc_2064_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2064_, 0, v_a_2058_);
v___x_2063_ = v_reuseFailAlloc_2064_;
goto v_reusejp_2062_;
}
v_reusejp_2062_:
{
return v___x_2063_;
}
}
}
else
{
lean_object* v_a_2066_; lean_object* v_fst_2067_; lean_object* v_snd_2068_; lean_object* v___x_2070_; uint8_t v_isShared_2071_; uint8_t v_isSharedCheck_2310_; 
v_a_2066_ = lean_ctor_get(v___x_2057_, 0);
lean_inc(v_a_2066_);
lean_dec_ref_known(v___x_2057_, 1);
v_fst_2067_ = lean_ctor_get(v_a_2066_, 0);
v_snd_2068_ = lean_ctor_get(v_a_2066_, 1);
v_isSharedCheck_2310_ = !lean_is_exclusive(v_a_2066_);
if (v_isSharedCheck_2310_ == 0)
{
v___x_2070_ = v_a_2066_;
v_isShared_2071_ = v_isSharedCheck_2310_;
goto v_resetjp_2069_;
}
else
{
lean_inc(v_snd_2068_);
lean_inc(v_fst_2067_);
lean_dec(v_a_2066_);
v___x_2070_ = lean_box(0);
v_isShared_2071_ = v_isSharedCheck_2310_;
goto v_resetjp_2069_;
}
v_resetjp_2069_:
{
lean_object* v___x_2072_; lean_object* v___y_2074_; lean_object* v___y_2075_; lean_object* v___y_2076_; lean_object* v___y_2077_; lean_object* v___y_2078_; lean_object* v___y_2079_; lean_object* v___y_2080_; lean_object* v___y_2081_; lean_object* v___y_2082_; lean_object* v___y_2083_; lean_object* v___x_2203_; lean_object* v___x_2204_; 
v___x_2072_ = lean_unsigned_to_nat(0u);
v___x_2203_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__61));
v___x_2204_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_inputSizes_638_, v___x_2072_, v___x_2203_, v_snd_2068_);
lean_dec(v_inputSizes_638_);
if (lean_obj_tag(v___x_2204_) == 0)
{
lean_object* v_a_2205_; lean_object* v___x_2207_; uint8_t v_isShared_2208_; uint8_t v_isSharedCheck_2212_; 
lean_del_object(v___x_2070_);
lean_dec(v_fst_2067_);
lean_dec_ref(v_valueIndependence_655_);
lean_dec(v_keys_630_);
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
v_a_2205_ = lean_ctor_get(v___x_2204_, 0);
v_isSharedCheck_2212_ = !lean_is_exclusive(v___x_2204_);
if (v_isSharedCheck_2212_ == 0)
{
v___x_2207_ = v___x_2204_;
v_isShared_2208_ = v_isSharedCheck_2212_;
goto v_resetjp_2206_;
}
else
{
lean_inc(v_a_2205_);
lean_dec(v___x_2204_);
v___x_2207_ = lean_box(0);
v_isShared_2208_ = v_isSharedCheck_2212_;
goto v_resetjp_2206_;
}
v_resetjp_2206_:
{
lean_object* v___x_2210_; 
if (v_isShared_2208_ == 0)
{
v___x_2210_ = v___x_2207_;
goto v_reusejp_2209_;
}
else
{
lean_object* v_reuseFailAlloc_2211_; 
v_reuseFailAlloc_2211_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2211_, 0, v_a_2205_);
v___x_2210_ = v_reuseFailAlloc_2211_;
goto v_reusejp_2209_;
}
v_reusejp_2209_:
{
return v___x_2210_;
}
}
}
else
{
lean_object* v_a_2213_; lean_object* v_fst_2214_; lean_object* v_snd_2215_; lean_object* v___x_2217_; uint8_t v_isShared_2218_; uint8_t v_isSharedCheck_2309_; 
v_a_2213_ = lean_ctor_get(v___x_2204_, 0);
lean_inc(v_a_2213_);
lean_dec_ref_known(v___x_2204_, 1);
v_fst_2214_ = lean_ctor_get(v_a_2213_, 0);
v_snd_2215_ = lean_ctor_get(v_a_2213_, 1);
v_isSharedCheck_2309_ = !lean_is_exclusive(v_a_2213_);
if (v_isSharedCheck_2309_ == 0)
{
v___x_2217_ = v_a_2213_;
v_isShared_2218_ = v_isSharedCheck_2309_;
goto v_resetjp_2216_;
}
else
{
lean_inc(v_snd_2215_);
lean_inc(v_fst_2214_);
lean_dec(v_a_2213_);
v___x_2217_ = lean_box(0);
v_isShared_2218_ = v_isSharedCheck_2309_;
goto v_resetjp_2216_;
}
v_resetjp_2216_:
{
lean_object* v___x_2219_; lean_object* v___y_2221_; 
v___x_2219_ = lp_TensorEngine_TensorEngine_Rules_Exp_sub(v_fst_2067_, v_fst_2214_);
if (v_training_660_ == 0)
{
lean_object* v___x_2307_; 
v___x_2307_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__32));
v___y_2221_ = v___x_2307_;
goto v___jp_2220_;
}
else
{
lean_object* v___x_2308_; 
v___x_2308_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__7));
v___y_2221_ = v___x_2308_;
goto v___jp_2220_;
}
v___jp_2220_:
{
lean_object* v___x_2222_; lean_object* v___x_2223_; 
v___x_2222_ = lean_box(0);
lean_inc_ref(v___y_2221_);
lean_inc(v___x_2219_);
v___x_2223_ = lp_TensorEngine_TensorEngine_Rules_effectiveCount(v___x_2219_, v___y_2221_, v___x_2222_, v_snd_2215_);
if (lean_obj_tag(v___x_2223_) == 0)
{
lean_object* v_a_2224_; lean_object* v___x_2226_; uint8_t v_isShared_2227_; uint8_t v_isSharedCheck_2231_; 
lean_dec(v___x_2219_);
lean_del_object(v___x_2217_);
lean_del_object(v___x_2070_);
lean_dec_ref(v_valueIndependence_655_);
lean_dec(v_keys_630_);
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
v_a_2224_ = lean_ctor_get(v___x_2223_, 0);
v_isSharedCheck_2231_ = !lean_is_exclusive(v___x_2223_);
if (v_isSharedCheck_2231_ == 0)
{
v___x_2226_ = v___x_2223_;
v_isShared_2227_ = v_isSharedCheck_2231_;
goto v_resetjp_2225_;
}
else
{
lean_inc(v_a_2224_);
lean_dec(v___x_2223_);
v___x_2226_ = lean_box(0);
v_isShared_2227_ = v_isSharedCheck_2231_;
goto v_resetjp_2225_;
}
v_resetjp_2225_:
{
lean_object* v___x_2229_; 
if (v_isShared_2227_ == 0)
{
v___x_2229_ = v___x_2226_;
goto v_reusejp_2228_;
}
else
{
lean_object* v_reuseFailAlloc_2230_; 
v_reuseFailAlloc_2230_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2230_, 0, v_a_2224_);
v___x_2229_ = v_reuseFailAlloc_2230_;
goto v_reusejp_2228_;
}
v_reusejp_2228_:
{
return v___x_2229_;
}
}
}
else
{
lean_object* v_a_2232_; lean_object* v_fst_2233_; lean_object* v_snd_2234_; lean_object* v___x_2236_; uint8_t v_isShared_2237_; uint8_t v_isSharedCheck_2306_; 
v_a_2232_ = lean_ctor_get(v___x_2223_, 0);
lean_inc(v_a_2232_);
lean_dec_ref_known(v___x_2223_, 1);
v_fst_2233_ = lean_ctor_get(v_a_2232_, 0);
v_snd_2234_ = lean_ctor_get(v_a_2232_, 1);
v_isSharedCheck_2306_ = !lean_is_exclusive(v_a_2232_);
if (v_isSharedCheck_2306_ == 0)
{
v___x_2236_ = v_a_2232_;
v_isShared_2237_ = v_isSharedCheck_2306_;
goto v_resetjp_2235_;
}
else
{
lean_inc(v_snd_2234_);
lean_inc(v_fst_2233_);
lean_dec(v_a_2232_);
v___x_2236_ = lean_box(0);
v_isShared_2237_ = v_isSharedCheck_2306_;
goto v_resetjp_2235_;
}
v_resetjp_2235_:
{
lean_object* v___x_2238_; lean_object* v___x_2239_; 
v___x_2238_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__1));
v___x_2239_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_421_, v___x_2055_, v___x_2238_, v_snd_2234_);
if (lean_obj_tag(v___x_2239_) == 0)
{
lean_object* v_a_2240_; lean_object* v___x_2242_; uint8_t v_isShared_2243_; uint8_t v_isSharedCheck_2247_; 
lean_del_object(v___x_2236_);
lean_dec(v_fst_2233_);
lean_dec(v___x_2219_);
lean_del_object(v___x_2217_);
lean_del_object(v___x_2070_);
lean_dec_ref(v_valueIndependence_655_);
lean_dec(v_keys_630_);
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
v_a_2240_ = lean_ctor_get(v___x_2239_, 0);
v_isSharedCheck_2247_ = !lean_is_exclusive(v___x_2239_);
if (v_isSharedCheck_2247_ == 0)
{
v___x_2242_ = v___x_2239_;
v_isShared_2243_ = v_isSharedCheck_2247_;
goto v_resetjp_2241_;
}
else
{
lean_inc(v_a_2240_);
lean_dec(v___x_2239_);
v___x_2242_ = lean_box(0);
v_isShared_2243_ = v_isSharedCheck_2247_;
goto v_resetjp_2241_;
}
v_resetjp_2241_:
{
lean_object* v___x_2245_; 
if (v_isShared_2243_ == 0)
{
v___x_2245_ = v___x_2242_;
goto v_reusejp_2244_;
}
else
{
lean_object* v_reuseFailAlloc_2246_; 
v_reuseFailAlloc_2246_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2246_, 0, v_a_2240_);
v___x_2245_ = v_reuseFailAlloc_2246_;
goto v_reusejp_2244_;
}
v_reusejp_2244_:
{
return v___x_2245_;
}
}
}
else
{
lean_object* v_a_2248_; lean_object* v_fst_2249_; lean_object* v_snd_2250_; lean_object* v___x_2252_; uint8_t v_isShared_2253_; uint8_t v_isSharedCheck_2305_; 
v_a_2248_ = lean_ctor_get(v___x_2239_, 0);
lean_inc(v_a_2248_);
lean_dec_ref_known(v___x_2239_, 1);
v_fst_2249_ = lean_ctor_get(v_a_2248_, 0);
v_snd_2250_ = lean_ctor_get(v_a_2248_, 1);
v_isSharedCheck_2305_ = !lean_is_exclusive(v_a_2248_);
if (v_isSharedCheck_2305_ == 0)
{
v___x_2252_ = v_a_2248_;
v_isShared_2253_ = v_isSharedCheck_2305_;
goto v_resetjp_2251_;
}
else
{
lean_inc(v_snd_2250_);
lean_inc(v_fst_2249_);
lean_dec(v_a_2248_);
v___x_2252_ = lean_box(0);
v_isShared_2253_ = v_isSharedCheck_2305_;
goto v_resetjp_2251_;
}
v_resetjp_2251_:
{
lean_object* v___x_2254_; lean_object* v___x_2255_; lean_object* v___x_2256_; lean_object* v___x_2257_; lean_object* v___x_2258_; lean_object* v___x_2260_; 
v___x_2254_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_backward___closed__4, &lp_TensorEngine_TensorEngine_Rules_backward___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_backward___closed__4);
v___x_2255_ = lp_TensorEngine_TensorEngine_Rules_Exp_neg(v_fst_2233_);
v___x_2256_ = lp_TensorEngine_TensorEngine_Rules_Exp_smul(v___x_2254_, v___x_2255_);
v___x_2257_ = lp_TensorEngine_TensorEngine_Rules_Claims_ATTEND__BACKWARD__PROBS;
v___x_2258_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__1));
lean_inc(v_g_422_);
if (v_isShared_2253_ == 0)
{
lean_ctor_set(v___x_2252_, 1, v_g_422_);
lean_ctor_set(v___x_2252_, 0, v___x_2258_);
v___x_2260_ = v___x_2252_;
goto v_reusejp_2259_;
}
else
{
lean_object* v_reuseFailAlloc_2304_; 
v_reuseFailAlloc_2304_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2304_, 0, v___x_2258_);
lean_ctor_set(v_reuseFailAlloc_2304_, 1, v_g_422_);
v___x_2260_ = v_reuseFailAlloc_2304_;
goto v_reusejp_2259_;
}
v_reusejp_2259_:
{
lean_object* v___x_2261_; lean_object* v___x_2263_; 
v___x_2261_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__2));
if (v_isShared_2237_ == 0)
{
lean_ctor_set(v___x_2236_, 1, v___x_2219_);
lean_ctor_set(v___x_2236_, 0, v___x_2261_);
v___x_2263_ = v___x_2236_;
goto v_reusejp_2262_;
}
else
{
lean_object* v_reuseFailAlloc_2303_; 
v_reuseFailAlloc_2303_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2303_, 0, v___x_2261_);
lean_ctor_set(v_reuseFailAlloc_2303_, 1, v___x_2219_);
v___x_2263_ = v_reuseFailAlloc_2303_;
goto v_reusejp_2262_;
}
v_reusejp_2262_:
{
lean_object* v___x_2264_; lean_object* v___x_2265_; lean_object* v___x_2267_; 
v___x_2264_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__3));
lean_inc(v_fst_2249_);
v___x_2265_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_fst_2249_, v___x_2256_);
if (v_isShared_2218_ == 0)
{
lean_ctor_set(v___x_2217_, 1, v___x_2265_);
lean_ctor_set(v___x_2217_, 0, v___x_2264_);
v___x_2267_ = v___x_2217_;
goto v_reusejp_2266_;
}
else
{
lean_object* v_reuseFailAlloc_2302_; 
v_reuseFailAlloc_2302_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2302_, 0, v___x_2264_);
lean_ctor_set(v_reuseFailAlloc_2302_, 1, v___x_2265_);
v___x_2267_ = v_reuseFailAlloc_2302_;
goto v_reusejp_2266_;
}
v_reusejp_2266_:
{
lean_object* v___x_2268_; lean_object* v___x_2269_; lean_object* v___x_2270_; lean_object* v___x_2271_; lean_object* v___x_2272_; lean_object* v___x_2273_; lean_object* v___x_2274_; 
v___x_2268_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__4));
v___x_2269_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2269_, 0, v___x_2268_);
lean_ctor_set(v___x_2269_, 1, v_fst_2249_);
v___x_2270_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2270_, 0, v___x_2269_);
lean_ctor_set(v___x_2270_, 1, v___x_2222_);
v___x_2271_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2271_, 0, v___x_2267_);
lean_ctor_set(v___x_2271_, 1, v___x_2270_);
v___x_2272_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2272_, 0, v___x_2263_);
lean_ctor_set(v___x_2272_, 1, v___x_2271_);
v___x_2273_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2273_, 0, v___x_2260_);
lean_ctor_set(v___x_2273_, 1, v___x_2272_);
v___x_2274_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_2257_, v___x_2273_, v_snd_2250_);
lean_dec_ref_known(v___x_2273_, 2);
if (lean_obj_tag(v___x_2274_) == 0)
{
lean_object* v_a_2275_; lean_object* v___x_2277_; uint8_t v_isShared_2278_; uint8_t v_isSharedCheck_2282_; 
lean_del_object(v___x_2070_);
lean_dec_ref(v_valueIndependence_655_);
lean_dec(v_keys_630_);
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
v_a_2275_ = lean_ctor_get(v___x_2274_, 0);
v_isSharedCheck_2282_ = !lean_is_exclusive(v___x_2274_);
if (v_isSharedCheck_2282_ == 0)
{
v___x_2277_ = v___x_2274_;
v_isShared_2278_ = v_isSharedCheck_2282_;
goto v_resetjp_2276_;
}
else
{
lean_inc(v_a_2275_);
lean_dec(v___x_2274_);
v___x_2277_ = lean_box(0);
v_isShared_2278_ = v_isSharedCheck_2282_;
goto v_resetjp_2276_;
}
v_resetjp_2276_:
{
lean_object* v___x_2280_; 
if (v_isShared_2278_ == 0)
{
v___x_2280_ = v___x_2277_;
goto v_reusejp_2279_;
}
else
{
lean_object* v_reuseFailAlloc_2281_; 
v_reuseFailAlloc_2281_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2281_, 0, v_a_2275_);
v___x_2280_ = v_reuseFailAlloc_2281_;
goto v_reusejp_2279_;
}
v_reusejp_2279_:
{
return v___x_2280_;
}
}
}
else
{
lean_object* v_a_2283_; lean_object* v_fst_2284_; lean_object* v_snd_2285_; lean_object* v___x_2286_; lean_object* v___x_2287_; 
v_a_2283_ = lean_ctor_get(v___x_2274_, 0);
lean_inc(v_a_2283_);
lean_dec_ref_known(v___x_2274_, 1);
v_fst_2284_ = lean_ctor_get(v_a_2283_, 0);
lean_inc(v_fst_2284_);
v_snd_2285_ = lean_ctor_get(v_a_2283_, 1);
lean_inc(v_snd_2285_);
lean_dec(v_a_2283_);
v___x_2286_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__47));
v___x_2287_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_keys_630_, v___x_2286_, v_snd_2285_);
if (lean_obj_tag(v___x_2287_) == 0)
{
lean_object* v_a_2288_; lean_object* v___x_2290_; uint8_t v_isShared_2291_; uint8_t v_isSharedCheck_2295_; 
lean_dec(v_fst_2284_);
lean_del_object(v___x_2070_);
lean_dec_ref(v_valueIndependence_655_);
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
v_a_2288_ = lean_ctor_get(v___x_2287_, 0);
v_isSharedCheck_2295_ = !lean_is_exclusive(v___x_2287_);
if (v_isSharedCheck_2295_ == 0)
{
v___x_2290_ = v___x_2287_;
v_isShared_2291_ = v_isSharedCheck_2295_;
goto v_resetjp_2289_;
}
else
{
lean_inc(v_a_2288_);
lean_dec(v___x_2287_);
v___x_2290_ = lean_box(0);
v_isShared_2291_ = v_isSharedCheck_2295_;
goto v_resetjp_2289_;
}
v_resetjp_2289_:
{
lean_object* v___x_2293_; 
if (v_isShared_2291_ == 0)
{
v___x_2293_ = v___x_2290_;
goto v_reusejp_2292_;
}
else
{
lean_object* v_reuseFailAlloc_2294_; 
v_reuseFailAlloc_2294_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2294_, 0, v_a_2288_);
v___x_2293_ = v_reuseFailAlloc_2294_;
goto v_reusejp_2292_;
}
v_reusejp_2292_:
{
return v___x_2293_;
}
}
}
else
{
lean_object* v_a_2296_; 
v_a_2296_ = lean_ctor_get(v___x_2287_, 0);
lean_inc(v_a_2296_);
lean_dec_ref_known(v___x_2287_, 1);
if (v_training_660_ == 0)
{
lean_object* v_fst_2297_; lean_object* v_snd_2298_; 
v_fst_2297_ = lean_ctor_get(v_a_2296_, 0);
lean_inc(v_fst_2297_);
v_snd_2298_ = lean_ctor_get(v_a_2296_, 1);
lean_inc(v_snd_2298_);
lean_dec(v_a_2296_);
v___y_2074_ = v___x_2222_;
v___y_2075_ = v___x_2268_;
v___y_2076_ = v_fst_2297_;
v___y_2077_ = v___x_2261_;
v___y_2078_ = v___x_2222_;
v___y_2079_ = v_fst_2284_;
v___y_2080_ = v___x_2254_;
v___y_2081_ = v_snd_2298_;
v___y_2082_ = v___x_2264_;
v___y_2083_ = v_valueIndependence_655_;
goto v___jp_2073_;
}
else
{
lean_object* v_fst_2299_; lean_object* v_snd_2300_; lean_object* v___x_2301_; 
lean_dec_ref(v_valueIndependence_655_);
v_fst_2299_ = lean_ctor_get(v_a_2296_, 0);
lean_inc(v_fst_2299_);
v_snd_2300_ = lean_ctor_get(v_a_2296_, 1);
lean_inc(v_snd_2300_);
lean_dec(v_a_2296_);
v___x_2301_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__7));
v___y_2074_ = v___x_2222_;
v___y_2075_ = v___x_2268_;
v___y_2076_ = v_fst_2299_;
v___y_2077_ = v___x_2261_;
v___y_2078_ = v___x_2222_;
v___y_2079_ = v_fst_2284_;
v___y_2080_ = v___x_2254_;
v___y_2081_ = v_snd_2300_;
v___y_2082_ = v___x_2264_;
v___y_2083_ = v___x_2301_;
goto v___jp_2073_;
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
v___jp_2073_:
{
lean_object* v___x_2084_; 
lean_inc(v___y_2076_);
v___x_2084_ = lp_TensorEngine_TensorEngine_Rules_effectiveCount(v___y_2076_, v___y_2083_, v___y_2078_, v___y_2081_);
if (lean_obj_tag(v___x_2084_) == 0)
{
lean_object* v_a_2085_; lean_object* v___x_2087_; uint8_t v_isShared_2088_; uint8_t v_isSharedCheck_2092_; 
lean_dec_ref(v___y_2080_);
lean_dec(v___y_2079_);
lean_dec(v___y_2076_);
lean_dec(v___y_2074_);
lean_del_object(v___x_2070_);
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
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
lean_object* v_a_2093_; lean_object* v_fst_2094_; lean_object* v_snd_2095_; lean_object* v___x_2097_; uint8_t v_isShared_2098_; uint8_t v_isSharedCheck_2202_; 
v_a_2093_ = lean_ctor_get(v___x_2084_, 0);
lean_inc(v_a_2093_);
lean_dec_ref_known(v___x_2084_, 1);
v_fst_2094_ = lean_ctor_get(v_a_2093_, 0);
v_snd_2095_ = lean_ctor_get(v_a_2093_, 1);
v_isSharedCheck_2202_ = !lean_is_exclusive(v_a_2093_);
if (v_isSharedCheck_2202_ == 0)
{
v___x_2097_ = v_a_2093_;
v_isShared_2098_ = v_isSharedCheck_2202_;
goto v_resetjp_2096_;
}
else
{
lean_inc(v_snd_2095_);
lean_inc(v_fst_2094_);
lean_dec(v_a_2093_);
v___x_2097_ = lean_box(0);
v_isShared_2098_ = v_isSharedCheck_2202_;
goto v_resetjp_2096_;
}
v_resetjp_2096_:
{
lean_object* v___x_2099_; lean_object* v___x_2100_; 
v___x_2099_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__2));
v___x_2100_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_421_, v___x_2072_, v___x_2099_, v_snd_2095_);
lean_dec(v_xs_421_);
if (lean_obj_tag(v___x_2100_) == 0)
{
lean_object* v_a_2101_; lean_object* v___x_2103_; uint8_t v_isShared_2104_; uint8_t v_isSharedCheck_2108_; 
lean_del_object(v___x_2097_);
lean_dec(v_fst_2094_);
lean_dec_ref(v___y_2080_);
lean_dec(v___y_2079_);
lean_dec(v___y_2076_);
lean_dec(v___y_2074_);
lean_del_object(v___x_2070_);
lean_dec(v_g_422_);
v_a_2101_ = lean_ctor_get(v___x_2100_, 0);
v_isSharedCheck_2108_ = !lean_is_exclusive(v___x_2100_);
if (v_isSharedCheck_2108_ == 0)
{
v___x_2103_ = v___x_2100_;
v_isShared_2104_ = v_isSharedCheck_2108_;
goto v_resetjp_2102_;
}
else
{
lean_inc(v_a_2101_);
lean_dec(v___x_2100_);
v___x_2103_ = lean_box(0);
v_isShared_2104_ = v_isSharedCheck_2108_;
goto v_resetjp_2102_;
}
v_resetjp_2102_:
{
lean_object* v___x_2106_; 
if (v_isShared_2104_ == 0)
{
v___x_2106_ = v___x_2103_;
goto v_reusejp_2105_;
}
else
{
lean_object* v_reuseFailAlloc_2107_; 
v_reuseFailAlloc_2107_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2107_, 0, v_a_2101_);
v___x_2106_ = v_reuseFailAlloc_2107_;
goto v_reusejp_2105_;
}
v_reusejp_2105_:
{
return v___x_2106_;
}
}
}
else
{
lean_object* v_a_2109_; lean_object* v_fst_2110_; lean_object* v_snd_2111_; lean_object* v___x_2113_; uint8_t v_isShared_2114_; uint8_t v_isSharedCheck_2201_; 
v_a_2109_ = lean_ctor_get(v___x_2100_, 0);
lean_inc(v_a_2109_);
lean_dec_ref_known(v___x_2100_, 1);
v_fst_2110_ = lean_ctor_get(v_a_2109_, 0);
v_snd_2111_ = lean_ctor_get(v_a_2109_, 1);
v_isSharedCheck_2201_ = !lean_is_exclusive(v_a_2109_);
if (v_isSharedCheck_2201_ == 0)
{
v___x_2113_ = v_a_2109_;
v_isShared_2114_ = v_isSharedCheck_2201_;
goto v_resetjp_2112_;
}
else
{
lean_inc(v_snd_2111_);
lean_inc(v_fst_2110_);
lean_dec(v_a_2109_);
v___x_2113_ = lean_box(0);
v_isShared_2114_ = v_isSharedCheck_2201_;
goto v_resetjp_2112_;
}
v_resetjp_2112_:
{
lean_object* v___x_2115_; lean_object* v___x_2116_; lean_object* v___x_2117_; lean_object* v___x_2118_; lean_object* v___x_2120_; 
v___x_2115_ = lp_TensorEngine_TensorEngine_Rules_Exp_neg(v_fst_2094_);
v___x_2116_ = lp_TensorEngine_TensorEngine_Rules_Exp_smul(v___y_2080_, v___x_2115_);
v___x_2117_ = lp_TensorEngine_TensorEngine_Rules_Claims_ATTEND__BACKWARD__VALUES;
v___x_2118_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__5));
if (v_isShared_2114_ == 0)
{
lean_ctor_set(v___x_2113_, 1, v_fst_2110_);
lean_ctor_set(v___x_2113_, 0, v___x_2118_);
v___x_2120_ = v___x_2113_;
goto v_reusejp_2119_;
}
else
{
lean_object* v_reuseFailAlloc_2200_; 
v_reuseFailAlloc_2200_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2200_, 0, v___x_2118_);
lean_ctor_set(v_reuseFailAlloc_2200_, 1, v_fst_2110_);
v___x_2120_ = v_reuseFailAlloc_2200_;
goto v_reusejp_2119_;
}
v_reusejp_2119_:
{
lean_object* v___x_2122_; 
lean_inc_ref(v___y_2077_);
if (v_isShared_2098_ == 0)
{
lean_ctor_set(v___x_2097_, 1, v___y_2076_);
lean_ctor_set(v___x_2097_, 0, v___y_2077_);
v___x_2122_ = v___x_2097_;
goto v_reusejp_2121_;
}
else
{
lean_object* v_reuseFailAlloc_2199_; 
v_reuseFailAlloc_2199_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2199_, 0, v___y_2077_);
lean_ctor_set(v_reuseFailAlloc_2199_, 1, v___y_2076_);
v___x_2122_ = v_reuseFailAlloc_2199_;
goto v_reusejp_2121_;
}
v_reusejp_2121_:
{
lean_object* v___x_2123_; lean_object* v___x_2125_; 
lean_inc(v_g_422_);
v___x_2123_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_g_422_, v___x_2116_);
lean_inc_ref(v___y_2082_);
if (v_isShared_2071_ == 0)
{
lean_ctor_set(v___x_2070_, 1, v___x_2123_);
lean_ctor_set(v___x_2070_, 0, v___y_2082_);
v___x_2125_ = v___x_2070_;
goto v_reusejp_2124_;
}
else
{
lean_object* v_reuseFailAlloc_2198_; 
v_reuseFailAlloc_2198_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2198_, 0, v___y_2082_);
lean_ctor_set(v_reuseFailAlloc_2198_, 1, v___x_2123_);
v___x_2125_ = v_reuseFailAlloc_2198_;
goto v_reusejp_2124_;
}
v_reusejp_2124_:
{
lean_object* v___x_2126_; lean_object* v___x_2127_; lean_object* v___x_2128_; lean_object* v___x_2129_; lean_object* v___x_2130_; lean_object* v___x_2131_; 
lean_inc_ref(v___y_2075_);
v___x_2126_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2126_, 0, v___y_2075_);
lean_ctor_set(v___x_2126_, 1, v_g_422_);
v___x_2127_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2127_, 0, v___x_2126_);
lean_ctor_set(v___x_2127_, 1, v___y_2074_);
v___x_2128_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2128_, 0, v___x_2125_);
lean_ctor_set(v___x_2128_, 1, v___x_2127_);
v___x_2129_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2129_, 0, v___x_2122_);
lean_ctor_set(v___x_2129_, 1, v___x_2128_);
v___x_2130_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2130_, 0, v___x_2120_);
lean_ctor_set(v___x_2130_, 1, v___x_2129_);
v___x_2131_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_2117_, v___x_2130_, v_snd_2111_);
lean_dec_ref_known(v___x_2130_, 2);
if (lean_obj_tag(v___x_2131_) == 0)
{
lean_object* v_a_2132_; lean_object* v___x_2134_; uint8_t v_isShared_2135_; uint8_t v_isSharedCheck_2139_; 
lean_dec(v___y_2079_);
v_a_2132_ = lean_ctor_get(v___x_2131_, 0);
v_isSharedCheck_2139_ = !lean_is_exclusive(v___x_2131_);
if (v_isSharedCheck_2139_ == 0)
{
v___x_2134_ = v___x_2131_;
v_isShared_2135_ = v_isSharedCheck_2139_;
goto v_resetjp_2133_;
}
else
{
lean_inc(v_a_2132_);
lean_dec(v___x_2131_);
v___x_2134_ = lean_box(0);
v_isShared_2135_ = v_isSharedCheck_2139_;
goto v_resetjp_2133_;
}
v_resetjp_2133_:
{
lean_object* v___x_2137_; 
if (v_isShared_2135_ == 0)
{
v___x_2137_ = v___x_2134_;
goto v_reusejp_2136_;
}
else
{
lean_object* v_reuseFailAlloc_2138_; 
v_reuseFailAlloc_2138_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2138_, 0, v_a_2132_);
v___x_2137_ = v_reuseFailAlloc_2138_;
goto v_reusejp_2136_;
}
v_reusejp_2136_:
{
return v___x_2137_;
}
}
}
else
{
lean_object* v_a_2140_; lean_object* v_fst_2141_; lean_object* v_snd_2142_; lean_object* v___x_2144_; uint8_t v_isShared_2145_; uint8_t v_isSharedCheck_2197_; 
v_a_2140_ = lean_ctor_get(v___x_2131_, 0);
lean_inc(v_a_2140_);
lean_dec_ref_known(v___x_2131_, 1);
v_fst_2141_ = lean_ctor_get(v_a_2140_, 0);
v_snd_2142_ = lean_ctor_get(v_a_2140_, 1);
v_isSharedCheck_2197_ = !lean_is_exclusive(v_a_2140_);
if (v_isSharedCheck_2197_ == 0)
{
v___x_2144_ = v_a_2140_;
v_isShared_2145_ = v_isSharedCheck_2197_;
goto v_resetjp_2143_;
}
else
{
lean_inc(v_snd_2142_);
lean_inc(v_fst_2141_);
lean_dec(v_a_2140_);
v___x_2144_ = lean_box(0);
v_isShared_2145_ = v_isSharedCheck_2197_;
goto v_resetjp_2143_;
}
v_resetjp_2143_:
{
lean_object* v___x_2146_; 
v___x_2146_ = lp_TensorEngine_TensorEngine_Rules_maxOf(v___y_2079_, v_snd_2142_);
if (lean_obj_tag(v___x_2146_) == 0)
{
lean_object* v_a_2147_; lean_object* v___x_2149_; uint8_t v_isShared_2150_; uint8_t v_isSharedCheck_2154_; 
lean_del_object(v___x_2144_);
lean_dec(v_fst_2141_);
v_a_2147_ = lean_ctor_get(v___x_2146_, 0);
v_isSharedCheck_2154_ = !lean_is_exclusive(v___x_2146_);
if (v_isSharedCheck_2154_ == 0)
{
v___x_2149_ = v___x_2146_;
v_isShared_2150_ = v_isSharedCheck_2154_;
goto v_resetjp_2148_;
}
else
{
lean_inc(v_a_2147_);
lean_dec(v___x_2146_);
v___x_2149_ = lean_box(0);
v_isShared_2150_ = v_isSharedCheck_2154_;
goto v_resetjp_2148_;
}
v_resetjp_2148_:
{
lean_object* v___x_2152_; 
if (v_isShared_2150_ == 0)
{
v___x_2152_ = v___x_2149_;
goto v_reusejp_2151_;
}
else
{
lean_object* v_reuseFailAlloc_2153_; 
v_reuseFailAlloc_2153_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2153_, 0, v_a_2147_);
v___x_2152_ = v_reuseFailAlloc_2153_;
goto v_reusejp_2151_;
}
v_reusejp_2151_:
{
return v___x_2152_;
}
}
}
else
{
lean_object* v_a_2155_; lean_object* v_fst_2156_; lean_object* v_snd_2157_; lean_object* v___x_2159_; uint8_t v_isShared_2160_; uint8_t v_isSharedCheck_2196_; 
v_a_2155_ = lean_ctor_get(v___x_2146_, 0);
lean_inc(v_a_2155_);
lean_dec_ref_known(v___x_2146_, 1);
v_fst_2156_ = lean_ctor_get(v_a_2155_, 0);
v_snd_2157_ = lean_ctor_get(v_a_2155_, 1);
v_isSharedCheck_2196_ = !lean_is_exclusive(v_a_2155_);
if (v_isSharedCheck_2196_ == 0)
{
v___x_2159_ = v_a_2155_;
v_isShared_2160_ = v_isSharedCheck_2196_;
goto v_resetjp_2158_;
}
else
{
lean_inc(v_snd_2157_);
lean_inc(v_fst_2156_);
lean_dec(v_a_2155_);
v___x_2159_ = lean_box(0);
v_isShared_2160_ = v_isSharedCheck_2196_;
goto v_resetjp_2158_;
}
v_resetjp_2158_:
{
lean_object* v___x_2161_; 
v___x_2161_ = lp_TensorEngine_TensorEngine_Rules_maxOf(v_fst_2141_, v_snd_2157_);
if (lean_obj_tag(v___x_2161_) == 0)
{
lean_object* v_a_2162_; lean_object* v___x_2164_; uint8_t v_isShared_2165_; uint8_t v_isSharedCheck_2169_; 
lean_del_object(v___x_2159_);
lean_dec(v_fst_2156_);
lean_del_object(v___x_2144_);
v_a_2162_ = lean_ctor_get(v___x_2161_, 0);
v_isSharedCheck_2169_ = !lean_is_exclusive(v___x_2161_);
if (v_isSharedCheck_2169_ == 0)
{
v___x_2164_ = v___x_2161_;
v_isShared_2165_ = v_isSharedCheck_2169_;
goto v_resetjp_2163_;
}
else
{
lean_inc(v_a_2162_);
lean_dec(v___x_2161_);
v___x_2164_ = lean_box(0);
v_isShared_2165_ = v_isSharedCheck_2169_;
goto v_resetjp_2163_;
}
v_resetjp_2163_:
{
lean_object* v___x_2167_; 
if (v_isShared_2165_ == 0)
{
v___x_2167_ = v___x_2164_;
goto v_reusejp_2166_;
}
else
{
lean_object* v_reuseFailAlloc_2168_; 
v_reuseFailAlloc_2168_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2168_, 0, v_a_2162_);
v___x_2167_ = v_reuseFailAlloc_2168_;
goto v_reusejp_2166_;
}
v_reusejp_2166_:
{
return v___x_2167_;
}
}
}
else
{
lean_object* v_a_2170_; lean_object* v___x_2172_; uint8_t v_isShared_2173_; uint8_t v_isSharedCheck_2195_; 
v_a_2170_ = lean_ctor_get(v___x_2161_, 0);
v_isSharedCheck_2195_ = !lean_is_exclusive(v___x_2161_);
if (v_isSharedCheck_2195_ == 0)
{
v___x_2172_ = v___x_2161_;
v_isShared_2173_ = v_isSharedCheck_2195_;
goto v_resetjp_2171_;
}
else
{
lean_inc(v_a_2170_);
lean_dec(v___x_2161_);
v___x_2172_ = lean_box(0);
v_isShared_2173_ = v_isSharedCheck_2195_;
goto v_resetjp_2171_;
}
v_resetjp_2171_:
{
lean_object* v_fst_2174_; lean_object* v_snd_2175_; lean_object* v___x_2177_; uint8_t v_isShared_2178_; uint8_t v_isSharedCheck_2194_; 
v_fst_2174_ = lean_ctor_get(v_a_2170_, 0);
v_snd_2175_ = lean_ctor_get(v_a_2170_, 1);
v_isSharedCheck_2194_ = !lean_is_exclusive(v_a_2170_);
if (v_isSharedCheck_2194_ == 0)
{
v___x_2177_ = v_a_2170_;
v_isShared_2178_ = v_isSharedCheck_2194_;
goto v_resetjp_2176_;
}
else
{
lean_inc(v_snd_2175_);
lean_inc(v_fst_2174_);
lean_dec(v_a_2170_);
v___x_2177_ = lean_box(0);
v_isShared_2178_ = v_isSharedCheck_2194_;
goto v_resetjp_2176_;
}
v_resetjp_2176_:
{
lean_object* v___x_2179_; lean_object* v___x_2180_; lean_object* v___x_2181_; lean_object* v___x_2183_; 
v___x_2179_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_2179_, 0, v_fst_2156_);
v___x_2180_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_2180_, 0, v_fst_2174_);
v___x_2181_ = lean_box(0);
if (v_isShared_2160_ == 0)
{
lean_ctor_set_tag(v___x_2159_, 1);
lean_ctor_set(v___x_2159_, 1, v___x_2181_);
lean_ctor_set(v___x_2159_, 0, v___x_2180_);
v___x_2183_ = v___x_2159_;
goto v_reusejp_2182_;
}
else
{
lean_object* v_reuseFailAlloc_2193_; 
v_reuseFailAlloc_2193_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2193_, 0, v___x_2180_);
lean_ctor_set(v_reuseFailAlloc_2193_, 1, v___x_2181_);
v___x_2183_ = v_reuseFailAlloc_2193_;
goto v_reusejp_2182_;
}
v_reusejp_2182_:
{
lean_object* v___x_2185_; 
if (v_isShared_2145_ == 0)
{
lean_ctor_set_tag(v___x_2144_, 1);
lean_ctor_set(v___x_2144_, 1, v___x_2183_);
lean_ctor_set(v___x_2144_, 0, v___x_2179_);
v___x_2185_ = v___x_2144_;
goto v_reusejp_2184_;
}
else
{
lean_object* v_reuseFailAlloc_2192_; 
v_reuseFailAlloc_2192_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2192_, 0, v___x_2179_);
lean_ctor_set(v_reuseFailAlloc_2192_, 1, v___x_2183_);
v___x_2185_ = v_reuseFailAlloc_2192_;
goto v_reusejp_2184_;
}
v_reusejp_2184_:
{
lean_object* v___x_2187_; 
if (v_isShared_2178_ == 0)
{
lean_ctor_set(v___x_2177_, 0, v___x_2185_);
v___x_2187_ = v___x_2177_;
goto v_reusejp_2186_;
}
else
{
lean_object* v_reuseFailAlloc_2191_; 
v_reuseFailAlloc_2191_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2191_, 0, v___x_2185_);
lean_ctor_set(v_reuseFailAlloc_2191_, 1, v_snd_2175_);
v___x_2187_ = v_reuseFailAlloc_2191_;
goto v_reusejp_2186_;
}
v_reusejp_2186_:
{
lean_object* v___x_2189_; 
if (v_isShared_2173_ == 0)
{
lean_ctor_set(v___x_2172_, 0, v___x_2187_);
v___x_2189_ = v___x_2172_;
goto v_reusejp_2188_;
}
else
{
lean_object* v_reuseFailAlloc_2190_; 
v_reuseFailAlloc_2190_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2190_, 0, v___x_2187_);
v___x_2189_ = v_reuseFailAlloc_2190_;
goto v_reusejp_2188_;
}
v_reusejp_2188_:
{
return v___x_2189_;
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
lean_inc(v_keys_630_);
lean_dec(v_p_423_);
lean_dec_ref(v_op_420_);
if (lean_obj_tag(v_keys_630_) == 0)
{
lean_object* v___x_2311_; 
v___x_2311_ = lean_box(0);
v___y_662_ = v___x_2311_;
goto v___jp_661_;
}
else
{
lean_object* v_val_2312_; 
v_val_2312_ = lean_ctor_get(v_keys_630_, 0);
lean_inc(v_val_2312_);
lean_dec_ref_known(v_keys_630_, 1);
v___y_662_ = v_val_2312_;
goto v___jp_661_;
}
}
}
else
{
lean_object* v___x_2313_; lean_object* v___x_2314_; 
lean_dec_ref(v_valueIndependence_655_);
lean_dec(v_factor_424_);
lean_dec(v_p_423_);
v___x_2313_ = lean_box(0);
lean_inc(v_inputSizes_638_);
v___x_2314_ = lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_backward_spec__7(v_g_422_, v_inputSizes_638_, v___x_2313_, v_a_426_);
if (lean_obj_tag(v___x_2314_) == 0)
{
lean_object* v_a_2315_; lean_object* v___x_2317_; uint8_t v_isShared_2318_; uint8_t v_isSharedCheck_2322_; 
lean_dec(v_xs_421_);
lean_dec_ref(v_op_420_);
v_a_2315_ = lean_ctor_get(v___x_2314_, 0);
v_isSharedCheck_2322_ = !lean_is_exclusive(v___x_2314_);
if (v_isSharedCheck_2322_ == 0)
{
v___x_2317_ = v___x_2314_;
v_isShared_2318_ = v_isSharedCheck_2322_;
goto v_resetjp_2316_;
}
else
{
lean_inc(v_a_2315_);
lean_dec(v___x_2314_);
v___x_2317_ = lean_box(0);
v_isShared_2318_ = v_isSharedCheck_2322_;
goto v_resetjp_2316_;
}
v_resetjp_2316_:
{
lean_object* v___x_2320_; 
if (v_isShared_2318_ == 0)
{
v___x_2320_ = v___x_2317_;
goto v_reusejp_2319_;
}
else
{
lean_object* v_reuseFailAlloc_2321_; 
v_reuseFailAlloc_2321_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2321_, 0, v_a_2315_);
v___x_2320_ = v_reuseFailAlloc_2321_;
goto v_reusejp_2319_;
}
v_reusejp_2319_:
{
return v___x_2320_;
}
}
}
else
{
lean_object* v_a_2323_; lean_object* v___x_2325_; uint8_t v_isShared_2326_; uint8_t v_isSharedCheck_2383_; 
v_a_2323_ = lean_ctor_get(v___x_2314_, 0);
v_isSharedCheck_2383_ = !lean_is_exclusive(v___x_2314_);
if (v_isSharedCheck_2383_ == 0)
{
v___x_2325_ = v___x_2314_;
v_isShared_2326_ = v_isSharedCheck_2383_;
goto v_resetjp_2324_;
}
else
{
lean_inc(v_a_2323_);
lean_dec(v___x_2314_);
v___x_2325_ = lean_box(0);
v_isShared_2326_ = v_isSharedCheck_2383_;
goto v_resetjp_2324_;
}
v_resetjp_2324_:
{
lean_object* v_fst_2327_; lean_object* v_snd_2328_; lean_object* v___x_2330_; uint8_t v_isShared_2331_; uint8_t v_isSharedCheck_2382_; 
v_fst_2327_ = lean_ctor_get(v_a_2323_, 0);
v_snd_2328_ = lean_ctor_get(v_a_2323_, 1);
v_isSharedCheck_2382_ = !lean_is_exclusive(v_a_2323_);
if (v_isSharedCheck_2382_ == 0)
{
v___x_2330_ = v_a_2323_;
v_isShared_2331_ = v_isSharedCheck_2382_;
goto v_resetjp_2329_;
}
else
{
lean_inc(v_snd_2328_);
lean_inc(v_fst_2327_);
lean_dec(v_a_2323_);
v___x_2330_ = lean_box(0);
v_isShared_2331_ = v_isSharedCheck_2382_;
goto v_resetjp_2329_;
}
v_resetjp_2329_:
{
if (v_training_660_ == 0)
{
if (v___x_665_ == 0)
{
lean_del_object(v___x_2330_);
lean_del_object(v___x_2325_);
goto v___jp_2332_;
}
else
{
lean_object* v___x_2375_; lean_object* v___x_2377_; 
lean_dec(v_xs_421_);
lean_dec_ref(v_op_420_);
v___x_2375_ = lp_TensorEngine_TensorEngine_Rules_backward___lam__0(v_fst_2327_);
if (v_isShared_2331_ == 0)
{
lean_ctor_set(v___x_2330_, 0, v___x_2375_);
v___x_2377_ = v___x_2330_;
goto v_reusejp_2376_;
}
else
{
lean_object* v_reuseFailAlloc_2381_; 
v_reuseFailAlloc_2381_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2381_, 0, v___x_2375_);
lean_ctor_set(v_reuseFailAlloc_2381_, 1, v_snd_2328_);
v___x_2377_ = v_reuseFailAlloc_2381_;
goto v_reusejp_2376_;
}
v_reusejp_2376_:
{
lean_object* v___x_2379_; 
if (v_isShared_2326_ == 0)
{
lean_ctor_set(v___x_2325_, 0, v___x_2377_);
v___x_2379_ = v___x_2325_;
goto v_reusejp_2378_;
}
else
{
lean_object* v_reuseFailAlloc_2380_; 
v_reuseFailAlloc_2380_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2380_, 0, v___x_2377_);
v___x_2379_ = v_reuseFailAlloc_2380_;
goto v_reusejp_2378_;
}
v_reusejp_2378_:
{
return v___x_2379_;
}
}
}
}
else
{
lean_del_object(v___x_2330_);
lean_del_object(v___x_2325_);
goto v___jp_2332_;
}
v___jp_2332_:
{
lean_object* v___x_2333_; lean_object* v___x_2334_; 
lean_inc(v_xs_421_);
v___x_2333_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_backward_spec__0(v_xs_421_, v___x_2313_);
v___x_2334_ = lp_TensorEngine_TensorEngine_Rules_concat(v_op_420_, v___x_2333_, v_snd_2328_);
if (lean_obj_tag(v___x_2334_) == 0)
{
lean_object* v_a_2335_; lean_object* v___x_2337_; uint8_t v_isShared_2338_; uint8_t v_isSharedCheck_2342_; 
lean_dec(v_fst_2327_);
lean_dec(v_xs_421_);
v_a_2335_ = lean_ctor_get(v___x_2334_, 0);
v_isSharedCheck_2342_ = !lean_is_exclusive(v___x_2334_);
if (v_isSharedCheck_2342_ == 0)
{
v___x_2337_ = v___x_2334_;
v_isShared_2338_ = v_isSharedCheck_2342_;
goto v_resetjp_2336_;
}
else
{
lean_inc(v_a_2335_);
lean_dec(v___x_2334_);
v___x_2337_ = lean_box(0);
v_isShared_2338_ = v_isSharedCheck_2342_;
goto v_resetjp_2336_;
}
v_resetjp_2336_:
{
lean_object* v___x_2340_; 
if (v_isShared_2338_ == 0)
{
v___x_2340_ = v___x_2337_;
goto v_reusejp_2339_;
}
else
{
lean_object* v_reuseFailAlloc_2341_; 
v_reuseFailAlloc_2341_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2341_, 0, v_a_2335_);
v___x_2340_ = v_reuseFailAlloc_2341_;
goto v_reusejp_2339_;
}
v_reusejp_2339_:
{
return v___x_2340_;
}
}
}
else
{
lean_object* v_a_2343_; lean_object* v_fst_2344_; lean_object* v_snd_2345_; lean_object* v___x_2346_; 
v_a_2343_ = lean_ctor_get(v___x_2334_, 0);
lean_inc(v_a_2343_);
lean_dec_ref_known(v___x_2334_, 1);
v_fst_2344_ = lean_ctor_get(v_a_2343_, 0);
lean_inc(v_fst_2344_);
v_snd_2345_ = lean_ctor_get(v_a_2343_, 1);
lean_inc(v_snd_2345_);
lean_dec(v_a_2343_);
v___x_2346_ = lp_TensorEngine_TensorEngine_Rules_maxOf(v_fst_2344_, v_snd_2345_);
if (lean_obj_tag(v___x_2346_) == 0)
{
lean_object* v_a_2347_; lean_object* v___x_2349_; uint8_t v_isShared_2350_; uint8_t v_isSharedCheck_2354_; 
lean_dec(v_fst_2327_);
lean_dec(v_xs_421_);
v_a_2347_ = lean_ctor_get(v___x_2346_, 0);
v_isSharedCheck_2354_ = !lean_is_exclusive(v___x_2346_);
if (v_isSharedCheck_2354_ == 0)
{
v___x_2349_ = v___x_2346_;
v_isShared_2350_ = v_isSharedCheck_2354_;
goto v_resetjp_2348_;
}
else
{
lean_inc(v_a_2347_);
lean_dec(v___x_2346_);
v___x_2349_ = lean_box(0);
v_isShared_2350_ = v_isSharedCheck_2354_;
goto v_resetjp_2348_;
}
v_resetjp_2348_:
{
lean_object* v___x_2352_; 
if (v_isShared_2350_ == 0)
{
v___x_2352_ = v___x_2349_;
goto v_reusejp_2351_;
}
else
{
lean_object* v_reuseFailAlloc_2353_; 
v_reuseFailAlloc_2353_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2353_, 0, v_a_2347_);
v___x_2352_ = v_reuseFailAlloc_2353_;
goto v_reusejp_2351_;
}
v_reusejp_2351_:
{
return v___x_2352_;
}
}
}
else
{
lean_object* v_a_2355_; lean_object* v___x_2357_; uint8_t v_isShared_2358_; uint8_t v_isSharedCheck_2374_; 
v_a_2355_ = lean_ctor_get(v___x_2346_, 0);
v_isSharedCheck_2374_ = !lean_is_exclusive(v___x_2346_);
if (v_isSharedCheck_2374_ == 0)
{
v___x_2357_ = v___x_2346_;
v_isShared_2358_ = v_isSharedCheck_2374_;
goto v_resetjp_2356_;
}
else
{
lean_inc(v_a_2355_);
lean_dec(v___x_2346_);
v___x_2357_ = lean_box(0);
v_isShared_2358_ = v_isSharedCheck_2374_;
goto v_resetjp_2356_;
}
v_resetjp_2356_:
{
lean_object* v_fst_2359_; lean_object* v_snd_2360_; lean_object* v___x_2362_; uint8_t v_isShared_2363_; uint8_t v_isSharedCheck_2373_; 
v_fst_2359_ = lean_ctor_get(v_a_2355_, 0);
v_snd_2360_ = lean_ctor_get(v_a_2355_, 1);
v_isSharedCheck_2373_ = !lean_is_exclusive(v_a_2355_);
if (v_isSharedCheck_2373_ == 0)
{
v___x_2362_ = v_a_2355_;
v_isShared_2363_ = v_isSharedCheck_2373_;
goto v_resetjp_2361_;
}
else
{
lean_inc(v_snd_2360_);
lean_inc(v_fst_2359_);
lean_dec(v_a_2355_);
v___x_2362_ = lean_box(0);
v_isShared_2363_ = v_isSharedCheck_2373_;
goto v_resetjp_2361_;
}
v_resetjp_2361_:
{
lean_object* v___x_2364_; lean_object* v___x_2365_; lean_object* v___x_2366_; lean_object* v___x_2368_; 
v___x_2364_ = l_List_zipWith___at___00List_zip_spec__0___redArg(v_fst_2327_, v_xs_421_);
v___x_2365_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_backward_spec__8(v_fst_2359_, v___x_2364_, v___x_2313_);
v___x_2366_ = lp_TensorEngine_TensorEngine_Rules_backward___lam__0(v___x_2365_);
if (v_isShared_2363_ == 0)
{
lean_ctor_set(v___x_2362_, 0, v___x_2366_);
v___x_2368_ = v___x_2362_;
goto v_reusejp_2367_;
}
else
{
lean_object* v_reuseFailAlloc_2372_; 
v_reuseFailAlloc_2372_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_2372_, 0, v___x_2366_);
lean_ctor_set(v_reuseFailAlloc_2372_, 1, v_snd_2360_);
v___x_2368_ = v_reuseFailAlloc_2372_;
goto v_reusejp_2367_;
}
v_reusejp_2367_:
{
lean_object* v___x_2370_; 
if (v_isShared_2358_ == 0)
{
lean_ctor_set(v___x_2357_, 0, v___x_2368_);
v___x_2370_ = v___x_2357_;
goto v_reusejp_2369_;
}
else
{
lean_object* v_reuseFailAlloc_2371_; 
v_reuseFailAlloc_2371_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_2371_, 0, v___x_2368_);
v___x_2370_ = v_reuseFailAlloc_2371_;
goto v_reusejp_2369_;
}
v_reusejp_2369_:
{
return v___x_2370_;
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
v___jp_661_:
{
if (v_training_660_ == 0)
{
v___y_428_ = v___y_662_;
v___y_429_ = v_valueIndependence_655_;
goto v___jp_427_;
}
else
{
lean_object* v___x_663_; 
lean_dec_ref(v_valueIndependence_655_);
v___x_663_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__7));
v___y_428_ = v___y_662_;
v___y_429_ = v___x_663_;
goto v___jp_427_;
}
}
}
v___jp_427_:
{
lean_object* v___x_430_; lean_object* v___x_431_; 
v___x_430_ = lean_box(0);
lean_inc(v___y_428_);
v___x_431_ = lp_TensorEngine_TensorEngine_Rules_effectiveCount(v___y_428_, v___y_429_, v___x_430_, v_a_426_);
if (lean_obj_tag(v___x_431_) == 0)
{
lean_object* v_a_432_; lean_object* v___x_434_; uint8_t v_isShared_435_; uint8_t v_isSharedCheck_439_; 
lean_dec(v___y_428_);
lean_dec(v_factor_424_);
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
v_a_432_ = lean_ctor_get(v___x_431_, 0);
v_isSharedCheck_439_ = !lean_is_exclusive(v___x_431_);
if (v_isSharedCheck_439_ == 0)
{
v___x_434_ = v___x_431_;
v_isShared_435_ = v_isSharedCheck_439_;
goto v_resetjp_433_;
}
else
{
lean_inc(v_a_432_);
lean_dec(v___x_431_);
v___x_434_ = lean_box(0);
v_isShared_435_ = v_isSharedCheck_439_;
goto v_resetjp_433_;
}
v_resetjp_433_:
{
lean_object* v___x_437_; 
if (v_isShared_435_ == 0)
{
v___x_437_ = v___x_434_;
goto v_reusejp_436_;
}
else
{
lean_object* v_reuseFailAlloc_438_; 
v_reuseFailAlloc_438_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_438_, 0, v_a_432_);
v___x_437_ = v_reuseFailAlloc_438_;
goto v_reusejp_436_;
}
v_reusejp_436_:
{
return v___x_437_;
}
}
}
else
{
lean_object* v_a_440_; lean_object* v_fst_441_; lean_object* v_snd_442_; lean_object* v___x_444_; uint8_t v_isShared_445_; uint8_t v_isSharedCheck_517_; 
v_a_440_ = lean_ctor_get(v___x_431_, 0);
lean_inc(v_a_440_);
lean_dec_ref_known(v___x_431_, 1);
v_fst_441_ = lean_ctor_get(v_a_440_, 0);
v_snd_442_ = lean_ctor_get(v_a_440_, 1);
v_isSharedCheck_517_ = !lean_is_exclusive(v_a_440_);
if (v_isSharedCheck_517_ == 0)
{
v___x_444_ = v_a_440_;
v_isShared_445_ = v_isSharedCheck_517_;
goto v_resetjp_443_;
}
else
{
lean_inc(v_snd_442_);
lean_inc(v_fst_441_);
lean_dec(v_a_440_);
v___x_444_ = lean_box(0);
v_isShared_445_ = v_isSharedCheck_517_;
goto v_resetjp_443_;
}
v_resetjp_443_:
{
lean_object* v___x_446_; lean_object* v___x_447_; 
v___x_446_ = ((lean_object*)(lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg___closed__0));
v___x_447_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_factor_424_, v___x_446_, v_snd_442_);
if (lean_obj_tag(v___x_447_) == 0)
{
lean_object* v_a_448_; lean_object* v___x_450_; uint8_t v_isShared_451_; uint8_t v_isSharedCheck_455_; 
lean_del_object(v___x_444_);
lean_dec(v_fst_441_);
lean_dec(v___y_428_);
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
v_a_448_ = lean_ctor_get(v___x_447_, 0);
v_isSharedCheck_455_ = !lean_is_exclusive(v___x_447_);
if (v_isSharedCheck_455_ == 0)
{
v___x_450_ = v___x_447_;
v_isShared_451_ = v_isSharedCheck_455_;
goto v_resetjp_449_;
}
else
{
lean_inc(v_a_448_);
lean_dec(v___x_447_);
v___x_450_ = lean_box(0);
v_isShared_451_ = v_isSharedCheck_455_;
goto v_resetjp_449_;
}
v_resetjp_449_:
{
lean_object* v___x_453_; 
if (v_isShared_451_ == 0)
{
v___x_453_ = v___x_450_;
goto v_reusejp_452_;
}
else
{
lean_object* v_reuseFailAlloc_454_; 
v_reuseFailAlloc_454_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_454_, 0, v_a_448_);
v___x_453_ = v_reuseFailAlloc_454_;
goto v_reusejp_452_;
}
v_reusejp_452_:
{
return v___x_453_;
}
}
}
else
{
lean_object* v_a_456_; lean_object* v_fst_457_; lean_object* v_snd_458_; lean_object* v___x_460_; uint8_t v_isShared_461_; uint8_t v_isSharedCheck_516_; 
v_a_456_ = lean_ctor_get(v___x_447_, 0);
lean_inc(v_a_456_);
lean_dec_ref_known(v___x_447_, 1);
v_fst_457_ = lean_ctor_get(v_a_456_, 0);
v_snd_458_ = lean_ctor_get(v_a_456_, 1);
v_isSharedCheck_516_ = !lean_is_exclusive(v_a_456_);
if (v_isSharedCheck_516_ == 0)
{
v___x_460_ = v_a_456_;
v_isShared_461_ = v_isSharedCheck_516_;
goto v_resetjp_459_;
}
else
{
lean_inc(v_snd_458_);
lean_inc(v_fst_457_);
lean_dec(v_a_456_);
v___x_460_ = lean_box(0);
v_isShared_461_ = v_isSharedCheck_516_;
goto v_resetjp_459_;
}
v_resetjp_459_:
{
lean_object* v___x_462_; lean_object* v___x_463_; lean_object* v___x_464_; 
v___x_462_ = lean_unsigned_to_nat(1u);
v___x_463_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__1));
v___x_464_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_421_, v___x_462_, v___x_463_, v_snd_458_);
if (lean_obj_tag(v___x_464_) == 0)
{
lean_object* v_a_465_; lean_object* v___x_467_; uint8_t v_isShared_468_; uint8_t v_isSharedCheck_472_; 
lean_del_object(v___x_460_);
lean_dec(v_fst_457_);
lean_del_object(v___x_444_);
lean_dec(v_fst_441_);
lean_dec(v___y_428_);
lean_dec(v_g_422_);
lean_dec(v_xs_421_);
v_a_465_ = lean_ctor_get(v___x_464_, 0);
v_isSharedCheck_472_ = !lean_is_exclusive(v___x_464_);
if (v_isSharedCheck_472_ == 0)
{
v___x_467_ = v___x_464_;
v_isShared_468_ = v_isSharedCheck_472_;
goto v_resetjp_466_;
}
else
{
lean_inc(v_a_465_);
lean_dec(v___x_464_);
v___x_467_ = lean_box(0);
v_isShared_468_ = v_isSharedCheck_472_;
goto v_resetjp_466_;
}
v_resetjp_466_:
{
lean_object* v___x_470_; 
if (v_isShared_468_ == 0)
{
v___x_470_ = v___x_467_;
goto v_reusejp_469_;
}
else
{
lean_object* v_reuseFailAlloc_471_; 
v_reuseFailAlloc_471_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_471_, 0, v_a_465_);
v___x_470_ = v_reuseFailAlloc_471_;
goto v_reusejp_469_;
}
v_reusejp_469_:
{
return v___x_470_;
}
}
}
else
{
lean_object* v_a_473_; lean_object* v_fst_474_; lean_object* v_snd_475_; lean_object* v___x_477_; uint8_t v_isShared_478_; uint8_t v_isSharedCheck_515_; 
v_a_473_ = lean_ctor_get(v___x_464_, 0);
lean_inc(v_a_473_);
lean_dec_ref_known(v___x_464_, 1);
v_fst_474_ = lean_ctor_get(v_a_473_, 0);
v_snd_475_ = lean_ctor_get(v_a_473_, 1);
v_isSharedCheck_515_ = !lean_is_exclusive(v_a_473_);
if (v_isSharedCheck_515_ == 0)
{
v___x_477_ = v_a_473_;
v_isShared_478_ = v_isSharedCheck_515_;
goto v_resetjp_476_;
}
else
{
lean_inc(v_snd_475_);
lean_inc(v_fst_474_);
lean_dec(v_a_473_);
v___x_477_ = lean_box(0);
v_isShared_478_ = v_isSharedCheck_515_;
goto v_resetjp_476_;
}
v_resetjp_476_:
{
lean_object* v___x_479_; lean_object* v___x_480_; lean_object* v___x_481_; 
v___x_479_ = lean_unsigned_to_nat(0u);
v___x_480_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__2));
v___x_481_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_421_, v___x_479_, v___x_480_, v_snd_475_);
lean_dec(v_xs_421_);
if (lean_obj_tag(v___x_481_) == 0)
{
lean_object* v_a_482_; lean_object* v___x_484_; uint8_t v_isShared_485_; uint8_t v_isSharedCheck_489_; 
lean_del_object(v___x_477_);
lean_dec(v_fst_474_);
lean_del_object(v___x_460_);
lean_dec(v_fst_457_);
lean_del_object(v___x_444_);
lean_dec(v_fst_441_);
lean_dec(v___y_428_);
lean_dec(v_g_422_);
v_a_482_ = lean_ctor_get(v___x_481_, 0);
v_isSharedCheck_489_ = !lean_is_exclusive(v___x_481_);
if (v_isSharedCheck_489_ == 0)
{
v___x_484_ = v___x_481_;
v_isShared_485_ = v_isSharedCheck_489_;
goto v_resetjp_483_;
}
else
{
lean_inc(v_a_482_);
lean_dec(v___x_481_);
v___x_484_ = lean_box(0);
v_isShared_485_ = v_isSharedCheck_489_;
goto v_resetjp_483_;
}
v_resetjp_483_:
{
lean_object* v___x_487_; 
if (v_isShared_485_ == 0)
{
v___x_487_ = v___x_484_;
goto v_reusejp_486_;
}
else
{
lean_object* v_reuseFailAlloc_488_; 
v_reuseFailAlloc_488_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_488_, 0, v_a_482_);
v___x_487_ = v_reuseFailAlloc_488_;
goto v_reusejp_486_;
}
v_reusejp_486_:
{
return v___x_487_;
}
}
}
else
{
lean_object* v_a_490_; lean_object* v_fst_491_; lean_object* v_snd_492_; lean_object* v___x_494_; uint8_t v_isShared_495_; uint8_t v_isSharedCheck_514_; 
v_a_490_ = lean_ctor_get(v___x_481_, 0);
lean_inc(v_a_490_);
lean_dec_ref_known(v___x_481_, 1);
v_fst_491_ = lean_ctor_get(v_a_490_, 0);
v_snd_492_ = lean_ctor_get(v_a_490_, 1);
v_isSharedCheck_514_ = !lean_is_exclusive(v_a_490_);
if (v_isSharedCheck_514_ == 0)
{
v___x_494_ = v_a_490_;
v_isShared_495_ = v_isSharedCheck_514_;
goto v_resetjp_493_;
}
else
{
lean_inc(v_snd_492_);
lean_inc(v_fst_491_);
lean_dec(v_a_490_);
v___x_494_ = lean_box(0);
v_isShared_495_ = v_isSharedCheck_514_;
goto v_resetjp_493_;
}
v_resetjp_493_:
{
lean_object* v___x_496_; lean_object* v___x_497_; lean_object* v___x_498_; lean_object* v___x_499_; lean_object* v___x_501_; 
v___x_496_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_backward___closed__4, &lp_TensorEngine_TensorEngine_Rules_backward___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_backward___closed__4);
v___x_497_ = lp_TensorEngine_TensorEngine_Rules_Exp_neg(v_fst_441_);
v___x_498_ = lp_TensorEngine_TensorEngine_Rules_Exp_smul(v___x_496_, v___x_497_);
v___x_499_ = lp_TensorEngine_TensorEngine_Rules_Claims_CONTRACT__BACKWARD__KEYS;
if (v_isShared_495_ == 0)
{
lean_ctor_set(v___x_494_, 1, v_fst_474_);
lean_ctor_set(v___x_494_, 0, v___x_499_);
v___x_501_ = v___x_494_;
goto v_reusejp_500_;
}
else
{
lean_object* v_reuseFailAlloc_513_; 
v_reuseFailAlloc_513_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_513_, 0, v___x_499_);
lean_ctor_set(v_reuseFailAlloc_513_, 1, v_fst_474_);
v___x_501_ = v_reuseFailAlloc_513_;
goto v_reusejp_500_;
}
v_reusejp_500_:
{
lean_object* v___x_502_; lean_object* v___x_504_; 
v___x_502_ = lp_TensorEngine_TensorEngine_Rules_Claims_CONTRACT__BACKWARD__QUERIES;
if (v_isShared_478_ == 0)
{
lean_ctor_set(v___x_477_, 1, v_fst_491_);
lean_ctor_set(v___x_477_, 0, v___x_502_);
v___x_504_ = v___x_477_;
goto v_reusejp_503_;
}
else
{
lean_object* v_reuseFailAlloc_512_; 
v_reuseFailAlloc_512_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_512_, 0, v___x_502_);
lean_ctor_set(v_reuseFailAlloc_512_, 1, v_fst_491_);
v___x_504_ = v_reuseFailAlloc_512_;
goto v_reusejp_503_;
}
v_reusejp_503_:
{
lean_object* v___x_506_; 
if (v_isShared_461_ == 0)
{
lean_ctor_set_tag(v___x_460_, 1);
lean_ctor_set(v___x_460_, 1, v___x_430_);
lean_ctor_set(v___x_460_, 0, v___x_504_);
v___x_506_ = v___x_460_;
goto v_reusejp_505_;
}
else
{
lean_object* v_reuseFailAlloc_511_; 
v_reuseFailAlloc_511_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_511_, 0, v___x_504_);
lean_ctor_set(v_reuseFailAlloc_511_, 1, v___x_430_);
v___x_506_ = v_reuseFailAlloc_511_;
goto v_reusejp_505_;
}
v_reusejp_505_:
{
lean_object* v___x_508_; 
if (v_isShared_445_ == 0)
{
lean_ctor_set_tag(v___x_444_, 1);
lean_ctor_set(v___x_444_, 1, v___x_506_);
lean_ctor_set(v___x_444_, 0, v___x_501_);
v___x_508_ = v___x_444_;
goto v_reusejp_507_;
}
else
{
lean_object* v_reuseFailAlloc_510_; 
v_reuseFailAlloc_510_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_510_, 0, v___x_501_);
lean_ctor_set(v_reuseFailAlloc_510_, 1, v___x_506_);
v___x_508_ = v_reuseFailAlloc_510_;
goto v_reusejp_507_;
}
v_reusejp_507_:
{
lean_object* v___x_509_; 
v___x_509_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg(v_g_422_, v_fst_457_, v___y_428_, v___x_498_, v___x_508_, v___x_430_, v_snd_492_);
lean_dec_ref(v___x_508_);
return v___x_509_;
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
v___jp_518_:
{
lean_object* v___x_521_; lean_object* v___x_522_; lean_object* v___x_523_; lean_object* v___x_524_; lean_object* v___x_525_; 
v___x_521_ = lp_TensorEngine_TensorEngine_Rules_Exp_maxList(v_terms_519_);
v___x_522_ = lean_box(0);
v___x_523_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_523_, 0, v___x_521_);
lean_ctor_set(v___x_523_, 1, v___x_522_);
v___x_524_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_524_, 0, v___x_523_);
lean_ctor_set(v___x_524_, 1, v___y_520_);
v___x_525_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_525_, 0, v___x_524_);
return v___x_525_;
}
v___jp_526_:
{
lean_object* v___x_534_; 
lean_inc_ref(v___y_531_);
v___x_534_ = lp_TensorEngine_TensorEngine_Rules_alignedGain(v___y_533_, v___y_531_, v___y_529_);
if (lean_obj_tag(v___x_534_) == 0)
{
lean_object* v_a_535_; lean_object* v___x_537_; uint8_t v_isShared_538_; uint8_t v_isSharedCheck_542_; 
lean_dec(v___y_532_);
lean_dec(v___y_530_);
lean_dec_ref(v___y_527_);
lean_dec(v_factor_424_);
lean_dec(v_xs_421_);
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
lean_object* v_a_543_; lean_object* v_fst_544_; lean_object* v_snd_545_; lean_object* v___x_547_; uint8_t v_isShared_548_; uint8_t v_isSharedCheck_628_; 
v_a_543_ = lean_ctor_get(v___x_534_, 0);
lean_inc(v_a_543_);
lean_dec_ref_known(v___x_534_, 1);
v_fst_544_ = lean_ctor_get(v_a_543_, 0);
v_snd_545_ = lean_ctor_get(v_a_543_, 1);
v_isSharedCheck_628_ = !lean_is_exclusive(v_a_543_);
if (v_isSharedCheck_628_ == 0)
{
v___x_547_ = v_a_543_;
v_isShared_548_ = v_isSharedCheck_628_;
goto v_resetjp_546_;
}
else
{
lean_inc(v_snd_545_);
lean_inc(v_fst_544_);
lean_dec(v_a_543_);
v___x_547_ = lean_box(0);
v_isShared_548_ = v_isSharedCheck_628_;
goto v_resetjp_546_;
}
v_resetjp_546_:
{
lean_object* v___x_549_; lean_object* v___x_550_; lean_object* v___x_551_; 
v___x_549_ = lean_unsigned_to_nat(0u);
v___x_550_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__2));
v___x_551_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_421_, v___x_549_, v___x_550_, v_snd_545_);
lean_dec(v_xs_421_);
if (lean_obj_tag(v___x_551_) == 0)
{
lean_object* v_a_552_; lean_object* v___x_554_; uint8_t v_isShared_555_; uint8_t v_isSharedCheck_559_; 
lean_del_object(v___x_547_);
lean_dec(v_fst_544_);
lean_dec(v___y_532_);
lean_dec(v___y_530_);
lean_dec_ref(v___y_527_);
lean_dec(v_factor_424_);
v_a_552_ = lean_ctor_get(v___x_551_, 0);
v_isSharedCheck_559_ = !lean_is_exclusive(v___x_551_);
if (v_isSharedCheck_559_ == 0)
{
v___x_554_ = v___x_551_;
v_isShared_555_ = v_isSharedCheck_559_;
goto v_resetjp_553_;
}
else
{
lean_inc(v_a_552_);
lean_dec(v___x_551_);
v___x_554_ = lean_box(0);
v_isShared_555_ = v_isSharedCheck_559_;
goto v_resetjp_553_;
}
v_resetjp_553_:
{
lean_object* v___x_557_; 
if (v_isShared_555_ == 0)
{
v___x_557_ = v___x_554_;
goto v_reusejp_556_;
}
else
{
lean_object* v_reuseFailAlloc_558_; 
v_reuseFailAlloc_558_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_558_, 0, v_a_552_);
v___x_557_ = v_reuseFailAlloc_558_;
goto v_reusejp_556_;
}
v_reusejp_556_:
{
return v___x_557_;
}
}
}
else
{
lean_object* v_a_560_; lean_object* v_fst_561_; lean_object* v_snd_562_; lean_object* v___x_564_; uint8_t v_isShared_565_; uint8_t v_isSharedCheck_627_; 
v_a_560_ = lean_ctor_get(v___x_551_, 0);
lean_inc(v_a_560_);
lean_dec_ref_known(v___x_551_, 1);
v_fst_561_ = lean_ctor_get(v_a_560_, 0);
v_snd_562_ = lean_ctor_get(v_a_560_, 1);
v_isSharedCheck_627_ = !lean_is_exclusive(v_a_560_);
if (v_isSharedCheck_627_ == 0)
{
v___x_564_ = v_a_560_;
v_isShared_565_ = v_isSharedCheck_627_;
goto v_resetjp_563_;
}
else
{
lean_inc(v_snd_562_);
lean_inc(v_fst_561_);
lean_dec(v_a_560_);
v___x_564_ = lean_box(0);
v_isShared_565_ = v_isSharedCheck_627_;
goto v_resetjp_563_;
}
v_resetjp_563_:
{
lean_object* v___x_566_; 
v___x_566_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_factor_424_, v___y_528_, v_snd_562_);
if (lean_obj_tag(v___x_566_) == 0)
{
lean_object* v_a_567_; lean_object* v___x_569_; uint8_t v_isShared_570_; uint8_t v_isSharedCheck_574_; 
lean_del_object(v___x_564_);
lean_dec(v_fst_561_);
lean_del_object(v___x_547_);
lean_dec(v_fst_544_);
lean_dec(v___y_532_);
lean_dec(v___y_530_);
lean_dec_ref(v___y_527_);
v_a_567_ = lean_ctor_get(v___x_566_, 0);
v_isSharedCheck_574_ = !lean_is_exclusive(v___x_566_);
if (v_isSharedCheck_574_ == 0)
{
v___x_569_ = v___x_566_;
v_isShared_570_ = v_isSharedCheck_574_;
goto v_resetjp_568_;
}
else
{
lean_inc(v_a_567_);
lean_dec(v___x_566_);
v___x_569_ = lean_box(0);
v_isShared_570_ = v_isSharedCheck_574_;
goto v_resetjp_568_;
}
v_resetjp_568_:
{
lean_object* v___x_572_; 
if (v_isShared_570_ == 0)
{
v___x_572_ = v___x_569_;
goto v_reusejp_571_;
}
else
{
lean_object* v_reuseFailAlloc_573_; 
v_reuseFailAlloc_573_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_573_, 0, v_a_567_);
v___x_572_ = v_reuseFailAlloc_573_;
goto v_reusejp_571_;
}
v_reusejp_571_:
{
return v___x_572_;
}
}
}
else
{
lean_object* v_a_575_; lean_object* v_fst_576_; lean_object* v_snd_577_; lean_object* v___x_579_; uint8_t v_isShared_580_; uint8_t v_isSharedCheck_626_; 
v_a_575_ = lean_ctor_get(v___x_566_, 0);
lean_inc(v_a_575_);
lean_dec_ref_known(v___x_566_, 1);
v_fst_576_ = lean_ctor_get(v_a_575_, 0);
v_snd_577_ = lean_ctor_get(v_a_575_, 1);
v_isSharedCheck_626_ = !lean_is_exclusive(v_a_575_);
if (v_isSharedCheck_626_ == 0)
{
v___x_579_ = v_a_575_;
v_isShared_580_ = v_isSharedCheck_626_;
goto v_resetjp_578_;
}
else
{
lean_inc(v_snd_577_);
lean_inc(v_fst_576_);
lean_dec(v_a_575_);
v___x_579_ = lean_box(0);
v_isShared_580_ = v_isSharedCheck_626_;
goto v_resetjp_578_;
}
v_resetjp_578_:
{
lean_object* v___x_581_; lean_object* v___x_582_; lean_object* v___x_584_; 
v___x_581_ = lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__VJP;
v___x_582_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_backward___closed__5));
if (v_isShared_580_ == 0)
{
lean_ctor_set(v___x_579_, 1, v_fst_561_);
lean_ctor_set(v___x_579_, 0, v___x_582_);
v___x_584_ = v___x_579_;
goto v_reusejp_583_;
}
else
{
lean_object* v_reuseFailAlloc_625_; 
v_reuseFailAlloc_625_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_625_, 0, v___x_582_);
lean_ctor_set(v_reuseFailAlloc_625_, 1, v_fst_561_);
v___x_584_ = v_reuseFailAlloc_625_;
goto v_reusejp_583_;
}
v_reusejp_583_:
{
lean_object* v___x_586_; 
lean_inc_ref(v___y_528_);
if (v_isShared_565_ == 0)
{
lean_ctor_set(v___x_564_, 1, v_fst_576_);
lean_ctor_set(v___x_564_, 0, v___y_528_);
v___x_586_ = v___x_564_;
goto v_reusejp_585_;
}
else
{
lean_object* v_reuseFailAlloc_624_; 
v_reuseFailAlloc_624_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_624_, 0, v___y_528_);
lean_ctor_set(v_reuseFailAlloc_624_, 1, v_fst_576_);
v___x_586_ = v_reuseFailAlloc_624_;
goto v_reusejp_585_;
}
v_reusejp_585_:
{
lean_object* v___x_588_; 
if (v_isShared_548_ == 0)
{
lean_ctor_set_tag(v___x_547_, 1);
lean_ctor_set(v___x_547_, 1, v___y_532_);
lean_ctor_set(v___x_547_, 0, v___x_586_);
v___x_588_ = v___x_547_;
goto v_reusejp_587_;
}
else
{
lean_object* v_reuseFailAlloc_623_; 
v_reuseFailAlloc_623_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_623_, 0, v___x_586_);
lean_ctor_set(v_reuseFailAlloc_623_, 1, v___y_532_);
v___x_588_ = v_reuseFailAlloc_623_;
goto v_reusejp_587_;
}
v_reusejp_587_:
{
lean_object* v___x_589_; lean_object* v___x_590_; lean_object* v___x_591_; 
v___x_589_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_589_, 0, v___x_584_);
lean_ctor_set(v___x_589_, 1, v___x_588_);
v___x_590_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_590_, 0, v___y_527_);
lean_ctor_set(v___x_590_, 1, v___x_589_);
v___x_591_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_581_, v___x_590_, v_snd_577_);
lean_dec_ref_known(v___x_590_, 2);
if (lean_obj_tag(v___x_591_) == 0)
{
lean_object* v_a_592_; lean_object* v___x_594_; uint8_t v_isShared_595_; uint8_t v_isSharedCheck_599_; 
lean_dec(v_fst_544_);
lean_dec(v___y_530_);
v_a_592_ = lean_ctor_get(v___x_591_, 0);
v_isSharedCheck_599_ = !lean_is_exclusive(v___x_591_);
if (v_isSharedCheck_599_ == 0)
{
v___x_594_ = v___x_591_;
v_isShared_595_ = v_isSharedCheck_599_;
goto v_resetjp_593_;
}
else
{
lean_inc(v_a_592_);
lean_dec(v___x_591_);
v___x_594_ = lean_box(0);
v_isShared_595_ = v_isSharedCheck_599_;
goto v_resetjp_593_;
}
v_resetjp_593_:
{
lean_object* v___x_597_; 
if (v_isShared_595_ == 0)
{
v___x_597_ = v___x_594_;
goto v_reusejp_596_;
}
else
{
lean_object* v_reuseFailAlloc_598_; 
v_reuseFailAlloc_598_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_598_, 0, v_a_592_);
v___x_597_ = v_reuseFailAlloc_598_;
goto v_reusejp_596_;
}
v_reusejp_596_:
{
return v___x_597_;
}
}
}
else
{
lean_object* v_a_600_; lean_object* v___x_602_; uint8_t v_isShared_603_; uint8_t v_isSharedCheck_622_; 
v_a_600_ = lean_ctor_get(v___x_591_, 0);
v_isSharedCheck_622_ = !lean_is_exclusive(v___x_591_);
if (v_isSharedCheck_622_ == 0)
{
v___x_602_ = v___x_591_;
v_isShared_603_ = v_isSharedCheck_622_;
goto v_resetjp_601_;
}
else
{
lean_inc(v_a_600_);
lean_dec(v___x_591_);
v___x_602_ = lean_box(0);
v_isShared_603_ = v_isSharedCheck_622_;
goto v_resetjp_601_;
}
v_resetjp_601_:
{
lean_object* v_fst_604_; lean_object* v_snd_605_; lean_object* v___x_607_; uint8_t v_isShared_608_; uint8_t v_isSharedCheck_621_; 
v_fst_604_ = lean_ctor_get(v_a_600_, 0);
v_snd_605_ = lean_ctor_get(v_a_600_, 1);
v_isSharedCheck_621_ = !lean_is_exclusive(v_a_600_);
if (v_isSharedCheck_621_ == 0)
{
v___x_607_ = v_a_600_;
v_isShared_608_ = v_isSharedCheck_621_;
goto v_resetjp_606_;
}
else
{
lean_inc(v_snd_605_);
lean_inc(v_fst_604_);
lean_dec(v_a_600_);
v___x_607_ = lean_box(0);
v_isShared_608_ = v_isSharedCheck_621_;
goto v_resetjp_606_;
}
v_resetjp_606_:
{
lean_object* v___x_609_; lean_object* v___x_610_; lean_object* v___x_611_; lean_object* v___x_612_; lean_object* v___x_613_; lean_object* v___x_614_; lean_object* v___x_616_; 
v___x_609_ = lp_TensorEngine_TensorEngine_Rules_Exp_maxList(v___y_530_);
v___x_610_ = lean_box(0);
v___x_611_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_productDelta_spec__0(v_fst_544_, v_fst_604_, v___x_610_);
v___x_612_ = lp_TensorEngine_TensorEngine_Rules_Exp_maxList(v___x_611_);
v___x_613_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_613_, 0, v___x_612_);
lean_ctor_set(v___x_613_, 1, v___x_610_);
v___x_614_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_614_, 0, v___x_609_);
lean_ctor_set(v___x_614_, 1, v___x_613_);
if (v_isShared_608_ == 0)
{
lean_ctor_set(v___x_607_, 0, v___x_614_);
v___x_616_ = v___x_607_;
goto v_reusejp_615_;
}
else
{
lean_object* v_reuseFailAlloc_620_; 
v_reuseFailAlloc_620_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_620_, 0, v___x_614_);
lean_ctor_set(v_reuseFailAlloc_620_, 1, v_snd_605_);
v___x_616_ = v_reuseFailAlloc_620_;
goto v_reusejp_615_;
}
v_reusejp_615_:
{
lean_object* v___x_618_; 
if (v_isShared_603_ == 0)
{
lean_ctor_set(v___x_602_, 0, v___x_616_);
v___x_618_ = v___x_602_;
goto v_reusejp_617_;
}
else
{
lean_object* v_reuseFailAlloc_619_; 
v_reuseFailAlloc_619_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_619_, 0, v___x_616_);
v___x_618_ = v_reuseFailAlloc_619_;
goto v_reusejp_617_;
}
v_reusejp_617_:
{
return v___x_618_;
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
v___jp_648_:
{
lean_object* v___x_652_; lean_object* v___x_653_; 
v___x_652_ = lean_box(0);
v___x_653_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg(v___y_650_, v___y_651_, v_slots_640_, v___x_652_, v___y_649_);
lean_dec(v_slots_640_);
lean_dec(v___y_650_);
return v___x_653_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1(lean_object* v_g_2384_, lean_object* v_fst_2385_, lean_object* v___y_2386_, lean_object* v___x_2387_, lean_object* v_as_2388_, lean_object* v_as_x27_2389_, lean_object* v_b_2390_, lean_object* v_a_2391_, lean_object* v___y_2392_){
_start:
{
lean_object* v___x_2393_; 
v___x_2393_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___redArg(v_g_2384_, v_fst_2385_, v___y_2386_, v___x_2387_, v_as_x27_2389_, v_b_2390_, v___y_2392_);
return v___x_2393_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1___boxed(lean_object* v_g_2394_, lean_object* v_fst_2395_, lean_object* v___y_2396_, lean_object* v___x_2397_, lean_object* v_as_2398_, lean_object* v_as_x27_2399_, lean_object* v_b_2400_, lean_object* v_a_2401_, lean_object* v___y_2402_){
_start:
{
lean_object* v_res_2403_; 
v_res_2403_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__1(v_g_2394_, v_fst_2395_, v___y_2396_, v___x_2397_, v_as_2398_, v_as_x27_2399_, v_b_2400_, v_a_2401_, v___y_2402_);
lean_dec(v_as_x27_2399_);
lean_dec(v_as_2398_);
return v_res_2403_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2(lean_object* v___x_2404_, lean_object* v___y_2405_, lean_object* v_as_2406_, lean_object* v_as_x27_2407_, lean_object* v_b_2408_, lean_object* v_a_2409_, lean_object* v___y_2410_){
_start:
{
lean_object* v___x_2411_; 
v___x_2411_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___redArg(v___x_2404_, v___y_2405_, v_as_x27_2407_, v_b_2408_, v___y_2410_);
return v___x_2411_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2___boxed(lean_object* v___x_2412_, lean_object* v___y_2413_, lean_object* v_as_2414_, lean_object* v_as_x27_2415_, lean_object* v_b_2416_, lean_object* v_a_2417_, lean_object* v___y_2418_){
_start:
{
lean_object* v_res_2419_; 
v_res_2419_ = lp_TensorEngine_List_forIn_x27_loop___at___00TensorEngine_Rules_backward_spec__2(v___x_2412_, v___y_2413_, v_as_2414_, v_as_x27_2415_, v_b_2416_, v_a_2417_, v___y_2418_);
lean_dec(v_as_x27_2415_);
lean_dec(v_as_2414_);
lean_dec(v___x_2412_);
return v_res_2419_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_AttendBackwardProbs(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_AttendBackwardValues(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_BlockSoftmaxDerivative(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_BlockSoftmaxWeights(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_CoefficientGradient(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_ContractBackwardKeys(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_ContractBackwardQueries(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_DeltaRuleBackwardBeta(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_DeltaRuleBackwardDecay(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_DeltaRuleBackwardKey(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_DeltaRuleBackwardQuery(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_DeltaRuleBackwardValue(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_DepthmixUniformWeights(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_ColumnSubstochasticTransport(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_DropoutForward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_RouteBackwardValues(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_RouteWeightChange(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_ShortconvWindow(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_SinkhornStepDerivative(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_SparseRms(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_WeightedSumCoherent(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_WeightedSumOrthogonal(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_WeightedSumVjp(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Gen(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Rules_Backward(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Rules_Claims_AttendBackwardProbs(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_AttendBackwardValues(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_BlockSoftmaxDerivative(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_BlockSoftmaxWeights(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_CoefficientGradient(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_ContractBackwardKeys(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_ContractBackwardQueries(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_DeltaRuleBackwardBeta(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_DeltaRuleBackwardDecay(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_DeltaRuleBackwardKey(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_DeltaRuleBackwardQuery(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_DeltaRuleBackwardValue(builtin);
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
res = initialize_TensorEngine_TensorEngine_Rules_Claims_RouteBackwardValues(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_RouteWeightChange(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_ShortconvWindow(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_SinkhornStepDerivative(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_SparseRms(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_WeightedSumCoherent(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_WeightedSumOrthogonal(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_WeightedSumVjp(builtin);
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
