// Lean compiler output
// Module: TensorEngine.Rules.Forward
// Imports: public import Init public meta import Init public import TensorEngine.Rules.Claims.AttendMeanPlusNoise public import TensorEngine.Rules.Claims.ContractInitForward public import TensorEngine.Rules.Claims.ContractSelfDiagonal public import TensorEngine.Rules.Claims.ConvexMeanPlusNoise public import TensorEngine.Rules.Claims.DeltaRuleContraction public import TensorEngine.Rules.Claims.DeltaRuleUnroll public import TensorEngine.Rules.Claims.DepthmixConvexBound public import TensorEngine.Rules.Claims.DepthmixMean public import TensorEngine.Rules.Claims.DropoutForward public import TensorEngine.Rules.Claims.HyperDepthBound public import TensorEngine.Rules.Claims.RouteForward public import TensorEngine.Rules.Claims.ShortconvWindow public import TensorEngine.Rules.Claims.SinkSoftmaxNormalisation public import TensorEngine.Rules.Claims.SinkhornExecuted public import TensorEngine.Rules.Claims.WeightedSumCoherent public import TensorEngine.Rules.Claims.WeightedSumOrthogonal public import TensorEngine.Rules.Gen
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
lean_object* lp_TensorEngine_TensorEngine_Rules_bounded(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_need___redArg(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_SINK__SOFTMAX__NORMALISATION;
lean_object* lp_TensorEngine_TensorEngine_Rules_Claim_exponent(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardRules(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_RuleSet_runForward(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_nth___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_ctxFactor(lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONTRACT__SELF__DIAGONAL;
uint8_t lean_string_dec_eq(lean_object*, lean_object*);
lean_object* lean_string_append(lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_HYPER__DEPTH__BOUND;
lean_object* lp_TensorEngine_TensorEngine_Rules_requireLe(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_add(lean_object*, lean_object*);
uint8_t lp_TensorEngine_TensorEngine_Rules_Exp_le(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_slot___redArg(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_alignedGain(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__UNROLL;
lean_object* lp_TensorEngine_TensorEngine_Rules_memoryGain(lean_object*, lean_object*);
uint8_t lp_TensorEngine_TensorEngine_Rules_initCoherent(lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__CONTRACTION;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_SINKHORN__EXECUTED;
lean_object* lp_TensorEngine_TensorEngine_Rules_Claim_present(lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_routeWeights(lean_object*, lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ROUTE__FORWARD;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_SHORTCONV__WINDOW;
lean_object* lean_mk_empty_array_with_capacity(lean_object*);
lean_object* l___private_Init_Data_List_Impl_0__List_takeTR_go___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_List_drop___redArg(lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__COHERENT;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DEPTHMIX__MEAN;
lean_object* l_List_get_x3fInternal___redArg(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_initGain(lean_object*);
lean_object* l_List_reverse___redArg(lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DEPTHMIX__CONVEX__BOUND;
lean_object* lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Rules_concat_spec__2(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_sub(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_effectiveCount(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Nat_cast___at___00Dyadic_toRat_spec__0(lean_object*);
lean_object* l_Rat_div(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_neg(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Exp_smul(lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONVEX__MEAN__PLUS__NOISE;
lean_object* lp_TensorEngine_TensorEngine_Rules_prune(lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_DROPOUT__FORWARD;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ATTEND__MEAN__PLUS__NOISE;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_CONTRACT__INIT__FORWARD;
lean_object* lp_TensorEngine_TensorEngine_Rules_concat(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_forwardPrim_spec__1(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_forwardPrim_spec__0___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "x"};
static const lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_forwardPrim_spec__0___closed__0 = (const lean_object*)&lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_forwardPrim_spec__0___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_forwardPrim_spec__0(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "attrs[keys]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "keys"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "xs[0]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "xs[1]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "attrs[over]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__4_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "a"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "b"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__6_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "size"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__7_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "factor"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__8_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "weight"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__9_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "concat"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__10_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "contract"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__11_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "attend"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__12_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "dropout"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__13_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "depth_stack"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__14_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "pool"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__15_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "depth_push"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__16 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__16_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "depth_read"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__17_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "mix"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__18_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "shortconv"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__19 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__19_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "sink_softmax"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__20 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__20_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "route"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__21 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__21_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "sinkhorn"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__22 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__22_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "delta_rule"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__23 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__23_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "hyper_residual"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__24 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__24_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 21, .m_capacity = 21, .m_length = 20, .m_data = "NotImplementedError "};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__25 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__25_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "stream"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__26 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__26_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "write"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__27 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__27_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__28_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "branch"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__28 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__28_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "attrs[depth]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__29 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__29_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__30_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "depth"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__30 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__30_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__31_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "depth bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__31 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__31_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__32_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 66, .m_capacity = 66, .m_length = 65, .m_data = "ValueError column sums fall short; depth transfer is undetermined"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__32 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__32_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__33_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__32_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__33 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__33_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__34_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "q"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__34 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__34_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__35_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "k"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__35 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__35_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "v"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__36 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__36_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__37_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "beta"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__37 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__37_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__38_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "key_sum"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__38 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__38_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__39_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "memory_sum"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__39 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__39_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__40_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "independent"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__40 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__40_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__41_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "aligned"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__41 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__41_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__42_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "stability"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__42 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__42_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__43_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 16, .m_capacity = 16, .m_length = 15, .m_data = "attrs[key_size]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__43 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__43_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__44_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "attrs[memory]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__44 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__44_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__45_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "decay"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__45 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__45_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__46_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 17, .m_capacity = 17, .m_length = 16, .m_data = "attrs[rows].size"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__46 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__46_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__47_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "attrs[top]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__47 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__47_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__48_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "scale"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__48 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__48_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__49_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "top"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__49 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__49_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__50_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "value"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__50 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__50_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__51_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "op.param"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__51 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__51_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__52_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "grown"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__52 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__52_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__53_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 19, .m_capacity = 19, .m_length = 18, .m_data = "attrs[kernel].size"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__53 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__53_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__54_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "sigma"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__54 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__54_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__55_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "taps"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__55 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__55_value;
static const lean_array_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__56_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_array_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 246}, .m_size = 0, .m_capacity = 0, .m_data = {}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__56 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__56_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__57_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 26, .m_capacity = 26, .m_length = 25, .m_data = "the depth stack's sources"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__57 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__57_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__58_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "sources"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__58 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__58_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__59_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "p"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__59 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__59_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__60_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 18, .m_capacity = 18, .m_length = 17, .m_data = "attrs[block].size"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__60 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__60_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__61_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__61;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__62_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__62;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__63_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__63;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__64_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "mean"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__64 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__64_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__65_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "noise"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__65 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__65_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__66_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 28, .m_capacity = 28, .m_length = 27, .m_data = "the pool bias's grown scale"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__66 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__66_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__67_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "ratio"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__67 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__67_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_forwardPrim_spec__1(lean_object* v_a_1_, lean_object* v_a_2_){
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
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_forwardPrim_spec__0(lean_object* v_x_16_, lean_object* v_x_17_, lean_object* v___y_18_){
_start:
{
if (lean_obj_tag(v_x_16_) == 0)
{
lean_object* v___x_19_; lean_object* v___x_20_; lean_object* v___x_21_; 
v___x_19_ = l_List_reverse___redArg(v_x_17_);
v___x_20_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_20_, 0, v___x_19_);
lean_ctor_set(v___x_20_, 1, v___y_18_);
v___x_21_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_21_, 0, v___x_20_);
return v___x_21_;
}
else
{
lean_object* v_head_22_; lean_object* v_tail_23_; lean_object* v___x_25_; uint8_t v_isShared_26_; uint8_t v_isSharedCheck_54_; 
v_head_22_ = lean_ctor_get(v_x_16_, 0);
v_tail_23_ = lean_ctor_get(v_x_16_, 1);
v_isSharedCheck_54_ = !lean_is_exclusive(v_x_16_);
if (v_isSharedCheck_54_ == 0)
{
v___x_25_ = v_x_16_;
v_isShared_26_ = v_isSharedCheck_54_;
goto v_resetjp_24_;
}
else
{
lean_inc(v_tail_23_);
lean_inc(v_head_22_);
lean_dec(v_x_16_);
v___x_25_ = lean_box(0);
v_isShared_26_ = v_isSharedCheck_54_;
goto v_resetjp_24_;
}
v_resetjp_24_:
{
lean_object* v___x_27_; lean_object* v___x_28_; lean_object* v___x_29_; lean_object* v___x_30_; lean_object* v___x_32_; 
v___x_27_ = lp_TensorEngine_TensorEngine_Rules_Claims_DEPTHMIX__CONVEX__BOUND;
v___x_28_ = ((lean_object*)(lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_forwardPrim_spec__0___closed__0));
v___x_29_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_29_, 0, v___x_28_);
lean_ctor_set(v___x_29_, 1, v_head_22_);
v___x_30_ = lean_box(0);
if (v_isShared_26_ == 0)
{
lean_ctor_set(v___x_25_, 1, v___x_30_);
lean_ctor_set(v___x_25_, 0, v___x_29_);
v___x_32_ = v___x_25_;
goto v_reusejp_31_;
}
else
{
lean_object* v_reuseFailAlloc_53_; 
v_reuseFailAlloc_53_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_53_, 0, v___x_29_);
lean_ctor_set(v_reuseFailAlloc_53_, 1, v___x_30_);
v___x_32_ = v_reuseFailAlloc_53_;
goto v_reusejp_31_;
}
v_reusejp_31_:
{
lean_object* v___x_33_; 
v___x_33_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_27_, v___x_32_, v___y_18_);
lean_dec_ref(v___x_32_);
if (lean_obj_tag(v___x_33_) == 0)
{
lean_object* v_a_34_; lean_object* v___x_36_; uint8_t v_isShared_37_; uint8_t v_isSharedCheck_41_; 
lean_dec(v_tail_23_);
lean_dec(v_x_17_);
v_a_34_ = lean_ctor_get(v___x_33_, 0);
v_isSharedCheck_41_ = !lean_is_exclusive(v___x_33_);
if (v_isSharedCheck_41_ == 0)
{
v___x_36_ = v___x_33_;
v_isShared_37_ = v_isSharedCheck_41_;
goto v_resetjp_35_;
}
else
{
lean_inc(v_a_34_);
lean_dec(v___x_33_);
v___x_36_ = lean_box(0);
v_isShared_37_ = v_isSharedCheck_41_;
goto v_resetjp_35_;
}
v_resetjp_35_:
{
lean_object* v___x_39_; 
if (v_isShared_37_ == 0)
{
v___x_39_ = v___x_36_;
goto v_reusejp_38_;
}
else
{
lean_object* v_reuseFailAlloc_40_; 
v_reuseFailAlloc_40_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_40_, 0, v_a_34_);
v___x_39_ = v_reuseFailAlloc_40_;
goto v_reusejp_38_;
}
v_reusejp_38_:
{
return v___x_39_;
}
}
}
else
{
lean_object* v_a_42_; lean_object* v_fst_43_; lean_object* v_snd_44_; lean_object* v___x_46_; uint8_t v_isShared_47_; uint8_t v_isSharedCheck_52_; 
v_a_42_ = lean_ctor_get(v___x_33_, 0);
lean_inc(v_a_42_);
lean_dec_ref_known(v___x_33_, 1);
v_fst_43_ = lean_ctor_get(v_a_42_, 0);
v_snd_44_ = lean_ctor_get(v_a_42_, 1);
v_isSharedCheck_52_ = !lean_is_exclusive(v_a_42_);
if (v_isSharedCheck_52_ == 0)
{
v___x_46_ = v_a_42_;
v_isShared_47_ = v_isSharedCheck_52_;
goto v_resetjp_45_;
}
else
{
lean_inc(v_snd_44_);
lean_inc(v_fst_43_);
lean_dec(v_a_42_);
v___x_46_ = lean_box(0);
v_isShared_47_ = v_isSharedCheck_52_;
goto v_resetjp_45_;
}
v_resetjp_45_:
{
lean_object* v___x_49_; 
if (v_isShared_47_ == 0)
{
lean_ctor_set_tag(v___x_46_, 1);
lean_ctor_set(v___x_46_, 1, v_x_17_);
v___x_49_ = v___x_46_;
goto v_reusejp_48_;
}
else
{
lean_object* v_reuseFailAlloc_51_; 
v_reuseFailAlloc_51_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_51_, 0, v_fst_43_);
lean_ctor_set(v_reuseFailAlloc_51_, 1, v_x_17_);
v___x_49_ = v_reuseFailAlloc_51_;
goto v_reusejp_48_;
}
v_reusejp_48_:
{
v_x_16_ = v_tail_23_;
v_x_17_ = v___x_49_;
v___y_18_ = v_snd_44_;
goto _start;
}
}
}
}
}
}
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__61(void){
_start:
{
lean_object* v___x_118_; lean_object* v___x_119_; 
v___x_118_ = lean_unsigned_to_nat(1u);
v___x_119_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_118_);
return v___x_119_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__62(void){
_start:
{
lean_object* v___x_120_; lean_object* v___x_121_; 
v___x_120_ = lean_unsigned_to_nat(2u);
v___x_121_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_120_);
return v___x_121_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__63(void){
_start:
{
lean_object* v___x_122_; lean_object* v___x_123_; lean_object* v___x_124_; 
v___x_122_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__62, &lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__62_once, _init_lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__62);
v___x_123_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__61, &lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__61_once, _init_lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__61);
v___x_124_ = l_Rat_div(v___x_123_, v___x_122_);
return v___x_124_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_forwardPrim(lean_object* v_op_129_, lean_object* v_xs_130_, lean_object* v_p_131_, lean_object* v_ctx_132_, lean_object* v_a_133_){
_start:
{
lean_object* v_kind_134_; lean_object* v_over_135_; lean_object* v_keys_136_; lean_object* v_top_137_; lean_object* v_rows_138_; lean_object* v_depth_139_; lean_object* v_block_140_; lean_object* v_kernel_141_; uint8_t v_sameInputs_142_; lean_object* v_outputSize_143_; lean_object* v_keySize_144_; lean_object* v_memory_145_; uint8_t v_erase_146_; lean_object* v_defect_147_; lean_object* v_____do__lift_149_; lean_object* v___y_150_; lean_object* v___x_186_; 
v_kind_134_ = lean_ctor_get(v_op_129_, 0);
v_over_135_ = lean_ctor_get(v_op_129_, 10);
v_keys_136_ = lean_ctor_get(v_op_129_, 11);
v_top_137_ = lean_ctor_get(v_op_129_, 13);
v_rows_138_ = lean_ctor_get(v_op_129_, 14);
v_depth_139_ = lean_ctor_get(v_op_129_, 15);
v_block_140_ = lean_ctor_get(v_op_129_, 16);
v_kernel_141_ = lean_ctor_get(v_op_129_, 19);
v_sameInputs_142_ = lean_ctor_get_uint8(v_op_129_, sizeof(void*)*37 + 4);
v_outputSize_143_ = lean_ctor_get(v_op_129_, 26);
v_keySize_144_ = lean_ctor_get(v_op_129_, 30);
v_memory_145_ = lean_ctor_get(v_op_129_, 32);
v_erase_146_ = lean_ctor_get_uint8(v_op_129_, sizeof(void*)*37 + 6);
v_defect_147_ = lean_ctor_get(v_op_129_, 36);
v___x_186_ = lp_TensorEngine_TensorEngine_Rules_Gen_forwardRules(v_kind_134_);
if (lean_obj_tag(v___x_186_) == 1)
{
lean_object* v_val_187_; lean_object* v___x_188_; 
v_val_187_ = lean_ctor_get(v___x_186_, 0);
lean_inc(v_val_187_);
lean_dec_ref_known(v___x_186_, 1);
v___x_188_ = lp_TensorEngine_TensorEngine_Rules_RuleSet_runForward(v_val_187_, v_op_129_, v_xs_130_, v_p_131_, v_ctx_132_, v_a_133_);
return v___x_188_;
}
else
{
lean_object* v___x_189_; lean_object* v___x_190_; lean_object* v___x_191_; 
lean_dec(v___x_186_);
v___x_189_ = lean_unsigned_to_nat(0u);
v___x_190_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__2));
v___x_191_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_130_, v___x_189_, v___x_190_, v_a_133_);
if (lean_obj_tag(v___x_191_) == 0)
{
lean_object* v_a_192_; lean_object* v___x_194_; uint8_t v_isShared_195_; uint8_t v_isSharedCheck_199_; 
lean_dec_ref(v_ctx_132_);
lean_dec(v_p_131_);
lean_dec(v_xs_130_);
lean_dec_ref(v_op_129_);
v_a_192_ = lean_ctor_get(v___x_191_, 0);
v_isSharedCheck_199_ = !lean_is_exclusive(v___x_191_);
if (v_isSharedCheck_199_ == 0)
{
v___x_194_ = v___x_191_;
v_isShared_195_ = v_isSharedCheck_199_;
goto v_resetjp_193_;
}
else
{
lean_inc(v_a_192_);
lean_dec(v___x_191_);
v___x_194_ = lean_box(0);
v_isShared_195_ = v_isSharedCheck_199_;
goto v_resetjp_193_;
}
v_resetjp_193_:
{
lean_object* v___x_197_; 
if (v_isShared_195_ == 0)
{
v___x_197_ = v___x_194_;
goto v_reusejp_196_;
}
else
{
lean_object* v_reuseFailAlloc_198_; 
v_reuseFailAlloc_198_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_198_, 0, v_a_192_);
v___x_197_ = v_reuseFailAlloc_198_;
goto v_reusejp_196_;
}
v_reusejp_196_:
{
return v___x_197_;
}
}
}
else
{
lean_object* v_a_200_; lean_object* v___x_202_; uint8_t v_isShared_203_; uint8_t v_isSharedCheck_1439_; 
v_a_200_ = lean_ctor_get(v___x_191_, 0);
v_isSharedCheck_1439_ = !lean_is_exclusive(v___x_191_);
if (v_isSharedCheck_1439_ == 0)
{
v___x_202_ = v___x_191_;
v_isShared_203_ = v_isSharedCheck_1439_;
goto v_resetjp_201_;
}
else
{
lean_inc(v_a_200_);
lean_dec(v___x_191_);
v___x_202_ = lean_box(0);
v_isShared_203_ = v_isSharedCheck_1439_;
goto v_resetjp_201_;
}
v_resetjp_201_:
{
lean_object* v_fst_204_; lean_object* v_snd_205_; lean_object* v___x_207_; uint8_t v_isShared_208_; uint8_t v_isSharedCheck_1438_; 
v_fst_204_ = lean_ctor_get(v_a_200_, 0);
v_snd_205_ = lean_ctor_get(v_a_200_, 1);
v_isSharedCheck_1438_ = !lean_is_exclusive(v_a_200_);
if (v_isSharedCheck_1438_ == 0)
{
v___x_207_ = v_a_200_;
v_isShared_208_ = v_isSharedCheck_1438_;
goto v_resetjp_206_;
}
else
{
lean_inc(v_snd_205_);
lean_inc(v_fst_204_);
lean_dec(v_a_200_);
v___x_207_ = lean_box(0);
v_isShared_208_ = v_isSharedCheck_1438_;
goto v_resetjp_206_;
}
v_resetjp_206_:
{
lean_object* v___y_210_; lean_object* v___y_287_; lean_object* v___x_359_; uint8_t v___x_360_; 
v___x_359_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__10));
v___x_360_ = lean_string_dec_eq(v_kind_134_, v___x_359_);
if (v___x_360_ == 0)
{
lean_object* v___x_361_; uint8_t v___x_362_; 
v___x_361_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__11));
v___x_362_ = lean_string_dec_eq(v_kind_134_, v___x_361_);
if (v___x_362_ == 0)
{
lean_object* v___x_363_; uint8_t v___x_364_; 
lean_del_object(v___x_207_);
v___x_363_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__12));
v___x_364_ = lean_string_dec_eq(v_kind_134_, v___x_363_);
if (v___x_364_ == 0)
{
lean_object* v___x_365_; uint8_t v___x_366_; 
v___x_365_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__13));
v___x_366_ = lean_string_dec_eq(v_kind_134_, v___x_365_);
if (v___x_366_ == 0)
{
lean_object* v___x_367_; uint8_t v___x_368_; 
v___x_367_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__14));
v___x_368_ = lean_string_dec_eq(v_kind_134_, v___x_367_);
if (v___x_368_ == 0)
{
lean_object* v___x_369_; uint8_t v___x_370_; 
v___x_369_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__15));
v___x_370_ = lean_string_dec_eq(v_kind_134_, v___x_369_);
if (v___x_370_ == 0)
{
lean_object* v___x_371_; uint8_t v___x_372_; 
v___x_371_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__16));
v___x_372_ = lean_string_dec_eq(v_kind_134_, v___x_371_);
if (v___x_372_ == 0)
{
lean_object* v___x_373_; uint8_t v___x_374_; 
v___x_373_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__17));
v___x_374_ = lean_string_dec_eq(v_kind_134_, v___x_373_);
if (v___x_374_ == 0)
{
lean_object* v___x_375_; uint8_t v___x_376_; 
v___x_375_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__18));
v___x_376_ = lean_string_dec_eq(v_kind_134_, v___x_375_);
if (v___x_376_ == 0)
{
lean_object* v___x_377_; uint8_t v___x_378_; 
v___x_377_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__19));
v___x_378_ = lean_string_dec_eq(v_kind_134_, v___x_377_);
if (v___x_378_ == 0)
{
lean_object* v___x_379_; uint8_t v___x_380_; 
v___x_379_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__20));
v___x_380_ = lean_string_dec_eq(v_kind_134_, v___x_379_);
if (v___x_380_ == 0)
{
lean_object* v___x_381_; uint8_t v___x_382_; 
lean_dec(v_p_131_);
v___x_381_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__21));
v___x_382_ = lean_string_dec_eq(v_kind_134_, v___x_381_);
if (v___x_382_ == 0)
{
lean_object* v___x_383_; uint8_t v___x_384_; 
v___x_383_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__22));
v___x_384_ = lean_string_dec_eq(v_kind_134_, v___x_383_);
if (v___x_384_ == 0)
{
lean_object* v___x_385_; uint8_t v___x_386_; 
lean_dec(v_fst_204_);
v___x_385_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__23));
v___x_386_ = lean_string_dec_eq(v_kind_134_, v___x_385_);
if (v___x_386_ == 0)
{
lean_object* v___x_387_; uint8_t v___x_388_; 
lean_inc(v_defect_147_);
lean_inc(v_depth_139_);
lean_inc_ref(v_kind_134_);
lean_dec_ref(v_op_129_);
v___x_387_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__24));
v___x_388_ = lean_string_dec_eq(v_kind_134_, v___x_387_);
if (v___x_388_ == 0)
{
lean_object* v___x_389_; lean_object* v___x_390_; lean_object* v___x_392_; 
lean_dec(v_snd_205_);
lean_dec(v_defect_147_);
lean_dec(v_depth_139_);
lean_dec_ref(v_ctx_132_);
lean_dec(v_xs_130_);
v___x_389_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__25));
v___x_390_ = lean_string_append(v___x_389_, v_kind_134_);
lean_dec_ref(v_kind_134_);
if (v_isShared_203_ == 0)
{
lean_ctor_set_tag(v___x_202_, 0);
lean_ctor_set(v___x_202_, 0, v___x_390_);
v___x_392_ = v___x_202_;
goto v_reusejp_391_;
}
else
{
lean_object* v_reuseFailAlloc_393_; 
v_reuseFailAlloc_393_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_393_, 0, v___x_390_);
v___x_392_ = v_reuseFailAlloc_393_;
goto v_reusejp_391_;
}
v_reusejp_391_:
{
return v___x_392_;
}
}
else
{
lean_object* v___x_394_; lean_object* v___x_395_; 
lean_del_object(v___x_202_);
lean_dec_ref(v_kind_134_);
v___x_394_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__26));
v___x_395_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_130_, v___x_189_, v___x_394_, v_snd_205_);
if (lean_obj_tag(v___x_395_) == 0)
{
lean_object* v_a_396_; lean_object* v___x_398_; uint8_t v_isShared_399_; uint8_t v_isSharedCheck_403_; 
lean_dec(v_defect_147_);
lean_dec(v_depth_139_);
lean_dec_ref(v_ctx_132_);
lean_dec(v_xs_130_);
v_a_396_ = lean_ctor_get(v___x_395_, 0);
v_isSharedCheck_403_ = !lean_is_exclusive(v___x_395_);
if (v_isSharedCheck_403_ == 0)
{
v___x_398_ = v___x_395_;
v_isShared_399_ = v_isSharedCheck_403_;
goto v_resetjp_397_;
}
else
{
lean_inc(v_a_396_);
lean_dec(v___x_395_);
v___x_398_ = lean_box(0);
v_isShared_399_ = v_isSharedCheck_403_;
goto v_resetjp_397_;
}
v_resetjp_397_:
{
lean_object* v___x_401_; 
if (v_isShared_399_ == 0)
{
v___x_401_ = v___x_398_;
goto v_reusejp_400_;
}
else
{
lean_object* v_reuseFailAlloc_402_; 
v_reuseFailAlloc_402_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_402_, 0, v_a_396_);
v___x_401_ = v_reuseFailAlloc_402_;
goto v_reusejp_400_;
}
v_reusejp_400_:
{
return v___x_401_;
}
}
}
else
{
lean_object* v_a_404_; lean_object* v_fst_405_; lean_object* v_snd_406_; lean_object* v___x_408_; uint8_t v_isShared_409_; uint8_t v_isSharedCheck_553_; 
v_a_404_ = lean_ctor_get(v___x_395_, 0);
lean_inc(v_a_404_);
lean_dec_ref_known(v___x_395_, 1);
v_fst_405_ = lean_ctor_get(v_a_404_, 0);
v_snd_406_ = lean_ctor_get(v_a_404_, 1);
v_isSharedCheck_553_ = !lean_is_exclusive(v_a_404_);
if (v_isSharedCheck_553_ == 0)
{
v___x_408_ = v_a_404_;
v_isShared_409_ = v_isSharedCheck_553_;
goto v_resetjp_407_;
}
else
{
lean_inc(v_snd_406_);
lean_inc(v_fst_405_);
lean_dec(v_a_404_);
v___x_408_ = lean_box(0);
v_isShared_409_ = v_isSharedCheck_553_;
goto v_resetjp_407_;
}
v_resetjp_407_:
{
lean_object* v___x_410_; lean_object* v___x_411_; lean_object* v___x_412_; 
v___x_410_ = lean_unsigned_to_nat(2u);
v___x_411_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__27));
v___x_412_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_130_, v___x_410_, v___x_411_, v_snd_406_);
if (lean_obj_tag(v___x_412_) == 0)
{
lean_object* v_a_413_; lean_object* v___x_415_; uint8_t v_isShared_416_; uint8_t v_isSharedCheck_420_; 
lean_del_object(v___x_408_);
lean_dec(v_fst_405_);
lean_dec(v_defect_147_);
lean_dec(v_depth_139_);
lean_dec_ref(v_ctx_132_);
lean_dec(v_xs_130_);
v_a_413_ = lean_ctor_get(v___x_412_, 0);
v_isSharedCheck_420_ = !lean_is_exclusive(v___x_412_);
if (v_isSharedCheck_420_ == 0)
{
v___x_415_ = v___x_412_;
v_isShared_416_ = v_isSharedCheck_420_;
goto v_resetjp_414_;
}
else
{
lean_inc(v_a_413_);
lean_dec(v___x_412_);
v___x_415_ = lean_box(0);
v_isShared_416_ = v_isSharedCheck_420_;
goto v_resetjp_414_;
}
v_resetjp_414_:
{
lean_object* v___x_418_; 
if (v_isShared_416_ == 0)
{
v___x_418_ = v___x_415_;
goto v_reusejp_417_;
}
else
{
lean_object* v_reuseFailAlloc_419_; 
v_reuseFailAlloc_419_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_419_, 0, v_a_413_);
v___x_418_ = v_reuseFailAlloc_419_;
goto v_reusejp_417_;
}
v_reusejp_417_:
{
return v___x_418_;
}
}
}
else
{
lean_object* v_a_421_; lean_object* v_fst_422_; lean_object* v_snd_423_; lean_object* v___x_425_; uint8_t v_isShared_426_; uint8_t v_isSharedCheck_552_; 
v_a_421_ = lean_ctor_get(v___x_412_, 0);
lean_inc(v_a_421_);
lean_dec_ref_known(v___x_412_, 1);
v_fst_422_ = lean_ctor_get(v_a_421_, 0);
v_snd_423_ = lean_ctor_get(v_a_421_, 1);
v_isSharedCheck_552_ = !lean_is_exclusive(v_a_421_);
if (v_isSharedCheck_552_ == 0)
{
v___x_425_ = v_a_421_;
v_isShared_426_ = v_isSharedCheck_552_;
goto v_resetjp_424_;
}
else
{
lean_inc(v_snd_423_);
lean_inc(v_fst_422_);
lean_dec(v_a_421_);
v___x_425_ = lean_box(0);
v_isShared_426_ = v_isSharedCheck_552_;
goto v_resetjp_424_;
}
v_resetjp_424_:
{
lean_object* v___x_427_; lean_object* v___x_428_; lean_object* v___x_429_; 
v___x_427_ = lean_unsigned_to_nat(3u);
v___x_428_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__28));
v___x_429_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_130_, v___x_427_, v___x_428_, v_snd_423_);
lean_dec(v_xs_130_);
if (lean_obj_tag(v___x_429_) == 0)
{
lean_object* v_a_430_; lean_object* v___x_432_; uint8_t v_isShared_433_; uint8_t v_isSharedCheck_437_; 
lean_del_object(v___x_425_);
lean_dec(v_fst_422_);
lean_del_object(v___x_408_);
lean_dec(v_fst_405_);
lean_dec(v_defect_147_);
lean_dec(v_depth_139_);
lean_dec_ref(v_ctx_132_);
v_a_430_ = lean_ctor_get(v___x_429_, 0);
v_isSharedCheck_437_ = !lean_is_exclusive(v___x_429_);
if (v_isSharedCheck_437_ == 0)
{
v___x_432_ = v___x_429_;
v_isShared_433_ = v_isSharedCheck_437_;
goto v_resetjp_431_;
}
else
{
lean_inc(v_a_430_);
lean_dec(v___x_429_);
v___x_432_ = lean_box(0);
v_isShared_433_ = v_isSharedCheck_437_;
goto v_resetjp_431_;
}
v_resetjp_431_:
{
lean_object* v___x_435_; 
if (v_isShared_433_ == 0)
{
v___x_435_ = v___x_432_;
goto v_reusejp_434_;
}
else
{
lean_object* v_reuseFailAlloc_436_; 
v_reuseFailAlloc_436_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_436_, 0, v_a_430_);
v___x_435_ = v_reuseFailAlloc_436_;
goto v_reusejp_434_;
}
v_reusejp_434_:
{
return v___x_435_;
}
}
}
else
{
lean_object* v_a_438_; lean_object* v_fst_439_; lean_object* v_snd_440_; lean_object* v___x_442_; uint8_t v_isShared_443_; uint8_t v_isSharedCheck_551_; 
v_a_438_ = lean_ctor_get(v___x_429_, 0);
lean_inc(v_a_438_);
lean_dec_ref_known(v___x_429_, 1);
v_fst_439_ = lean_ctor_get(v_a_438_, 0);
v_snd_440_ = lean_ctor_get(v_a_438_, 1);
v_isSharedCheck_551_ = !lean_is_exclusive(v_a_438_);
if (v_isSharedCheck_551_ == 0)
{
v___x_442_ = v_a_438_;
v_isShared_443_ = v_isSharedCheck_551_;
goto v_resetjp_441_;
}
else
{
lean_inc(v_snd_440_);
lean_inc(v_fst_439_);
lean_dec(v_a_438_);
v___x_442_ = lean_box(0);
v_isShared_443_ = v_isSharedCheck_551_;
goto v_resetjp_441_;
}
v_resetjp_441_:
{
lean_object* v___x_444_; 
v___x_444_ = lp_TensorEngine_TensorEngine_Rules_ctxFactor(v_ctx_132_, v_snd_440_);
if (lean_obj_tag(v___x_444_) == 0)
{
lean_object* v_a_445_; lean_object* v___x_447_; uint8_t v_isShared_448_; uint8_t v_isSharedCheck_452_; 
lean_del_object(v___x_442_);
lean_dec(v_fst_439_);
lean_del_object(v___x_425_);
lean_dec(v_fst_422_);
lean_del_object(v___x_408_);
lean_dec(v_fst_405_);
lean_dec(v_defect_147_);
lean_dec(v_depth_139_);
v_a_445_ = lean_ctor_get(v___x_444_, 0);
v_isSharedCheck_452_ = !lean_is_exclusive(v___x_444_);
if (v_isSharedCheck_452_ == 0)
{
v___x_447_ = v___x_444_;
v_isShared_448_ = v_isSharedCheck_452_;
goto v_resetjp_446_;
}
else
{
lean_inc(v_a_445_);
lean_dec(v___x_444_);
v___x_447_ = lean_box(0);
v_isShared_448_ = v_isSharedCheck_452_;
goto v_resetjp_446_;
}
v_resetjp_446_:
{
lean_object* v___x_450_; 
if (v_isShared_448_ == 0)
{
v___x_450_ = v___x_447_;
goto v_reusejp_449_;
}
else
{
lean_object* v_reuseFailAlloc_451_; 
v_reuseFailAlloc_451_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_451_, 0, v_a_445_);
v___x_450_ = v_reuseFailAlloc_451_;
goto v_reusejp_449_;
}
v_reusejp_449_:
{
return v___x_450_;
}
}
}
else
{
lean_object* v_a_453_; lean_object* v_fst_454_; lean_object* v_snd_455_; lean_object* v___x_457_; uint8_t v_isShared_458_; uint8_t v_isSharedCheck_550_; 
v_a_453_ = lean_ctor_get(v___x_444_, 0);
lean_inc(v_a_453_);
lean_dec_ref_known(v___x_444_, 1);
v_fst_454_ = lean_ctor_get(v_a_453_, 0);
v_snd_455_ = lean_ctor_get(v_a_453_, 1);
v_isSharedCheck_550_ = !lean_is_exclusive(v_a_453_);
if (v_isSharedCheck_550_ == 0)
{
v___x_457_ = v_a_453_;
v_isShared_458_ = v_isSharedCheck_550_;
goto v_resetjp_456_;
}
else
{
lean_inc(v_snd_455_);
lean_inc(v_fst_454_);
lean_dec(v_a_453_);
v___x_457_ = lean_box(0);
v_isShared_458_ = v_isSharedCheck_550_;
goto v_resetjp_456_;
}
v_resetjp_456_:
{
lean_object* v___x_459_; lean_object* v___x_460_; 
v___x_459_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__29));
v___x_460_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_depth_139_, v___x_459_, v_snd_455_);
if (lean_obj_tag(v___x_460_) == 0)
{
lean_object* v_a_461_; lean_object* v___x_463_; uint8_t v_isShared_464_; uint8_t v_isSharedCheck_468_; 
lean_del_object(v___x_457_);
lean_dec(v_fst_454_);
lean_del_object(v___x_442_);
lean_dec(v_fst_439_);
lean_del_object(v___x_425_);
lean_dec(v_fst_422_);
lean_del_object(v___x_408_);
lean_dec(v_fst_405_);
lean_dec(v_defect_147_);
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
lean_object* v_a_469_; lean_object* v_fst_470_; lean_object* v_snd_471_; lean_object* v___x_473_; uint8_t v_isShared_474_; uint8_t v_isSharedCheck_549_; 
v_a_469_ = lean_ctor_get(v___x_460_, 0);
lean_inc(v_a_469_);
lean_dec_ref_known(v___x_460_, 1);
v_fst_470_ = lean_ctor_get(v_a_469_, 0);
v_snd_471_ = lean_ctor_get(v_a_469_, 1);
v_isSharedCheck_549_ = !lean_is_exclusive(v_a_469_);
if (v_isSharedCheck_549_ == 0)
{
v___x_473_ = v_a_469_;
v_isShared_474_ = v_isSharedCheck_549_;
goto v_resetjp_472_;
}
else
{
lean_inc(v_snd_471_);
lean_inc(v_fst_470_);
lean_dec(v_a_469_);
v___x_473_ = lean_box(0);
v_isShared_474_ = v_isSharedCheck_549_;
goto v_resetjp_472_;
}
v_resetjp_472_:
{
uint8_t v___y_543_; 
if (lean_obj_tag(v_defect_147_) == 1)
{
lean_object* v_val_545_; lean_object* v___x_546_; lean_object* v___x_547_; uint8_t v___x_548_; 
v_val_545_ = lean_ctor_get(v_defect_147_, 0);
lean_inc(v_val_545_);
lean_dec_ref_known(v_defect_147_, 1);
lean_inc(v_fst_470_);
v___x_546_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_val_545_, v_fst_470_);
v___x_547_ = lean_box(0);
v___x_548_ = lp_TensorEngine_TensorEngine_Rules_Exp_le(v___x_546_, v___x_547_);
if (v___x_548_ == 0)
{
v___y_543_ = v___x_388_;
goto v___jp_542_;
}
else
{
v___y_543_ = v___x_386_;
goto v___jp_542_;
}
}
else
{
lean_dec(v_defect_147_);
goto v___jp_475_;
}
v___jp_475_:
{
lean_object* v___x_476_; lean_object* v___x_477_; lean_object* v___x_479_; 
v___x_476_ = lp_TensorEngine_TensorEngine_Rules_Claims_HYPER__DEPTH__BOUND;
v___x_477_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__8));
if (v_isShared_474_ == 0)
{
lean_ctor_set(v___x_473_, 1, v_fst_454_);
lean_ctor_set(v___x_473_, 0, v___x_477_);
v___x_479_ = v___x_473_;
goto v_reusejp_478_;
}
else
{
lean_object* v_reuseFailAlloc_541_; 
v_reuseFailAlloc_541_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_541_, 0, v___x_477_);
lean_ctor_set(v_reuseFailAlloc_541_, 1, v_fst_454_);
v___x_479_ = v_reuseFailAlloc_541_;
goto v_reusejp_478_;
}
v_reusejp_478_:
{
lean_object* v___x_480_; lean_object* v___x_482_; 
v___x_480_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__30));
if (v_isShared_458_ == 0)
{
lean_ctor_set(v___x_457_, 1, v_fst_470_);
lean_ctor_set(v___x_457_, 0, v___x_480_);
v___x_482_ = v___x_457_;
goto v_reusejp_481_;
}
else
{
lean_object* v_reuseFailAlloc_540_; 
v_reuseFailAlloc_540_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_540_, 0, v___x_480_);
lean_ctor_set(v_reuseFailAlloc_540_, 1, v_fst_470_);
v___x_482_ = v_reuseFailAlloc_540_;
goto v_reusejp_481_;
}
v_reusejp_481_:
{
lean_object* v___x_484_; 
if (v_isShared_443_ == 0)
{
lean_ctor_set(v___x_442_, 1, v_fst_422_);
lean_ctor_set(v___x_442_, 0, v___x_411_);
v___x_484_ = v___x_442_;
goto v_reusejp_483_;
}
else
{
lean_object* v_reuseFailAlloc_539_; 
v_reuseFailAlloc_539_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_539_, 0, v___x_411_);
lean_ctor_set(v_reuseFailAlloc_539_, 1, v_fst_422_);
v___x_484_ = v_reuseFailAlloc_539_;
goto v_reusejp_483_;
}
v_reusejp_483_:
{
lean_object* v___x_486_; 
if (v_isShared_426_ == 0)
{
lean_ctor_set(v___x_425_, 1, v_fst_439_);
lean_ctor_set(v___x_425_, 0, v___x_428_);
v___x_486_ = v___x_425_;
goto v_reusejp_485_;
}
else
{
lean_object* v_reuseFailAlloc_538_; 
v_reuseFailAlloc_538_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_538_, 0, v___x_428_);
lean_ctor_set(v_reuseFailAlloc_538_, 1, v_fst_439_);
v___x_486_ = v_reuseFailAlloc_538_;
goto v_reusejp_485_;
}
v_reusejp_485_:
{
lean_object* v___x_488_; 
lean_inc(v_fst_405_);
if (v_isShared_409_ == 0)
{
lean_ctor_set(v___x_408_, 1, v_fst_405_);
lean_ctor_set(v___x_408_, 0, v___x_394_);
v___x_488_ = v___x_408_;
goto v_reusejp_487_;
}
else
{
lean_object* v_reuseFailAlloc_537_; 
v_reuseFailAlloc_537_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_537_, 0, v___x_394_);
lean_ctor_set(v_reuseFailAlloc_537_, 1, v_fst_405_);
v___x_488_ = v_reuseFailAlloc_537_;
goto v_reusejp_487_;
}
v_reusejp_487_:
{
lean_object* v___x_489_; lean_object* v___x_490_; lean_object* v___x_491_; lean_object* v___x_492_; lean_object* v___x_493_; lean_object* v___x_494_; lean_object* v___x_495_; 
v___x_489_ = lean_box(0);
v___x_490_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_490_, 0, v___x_488_);
lean_ctor_set(v___x_490_, 1, v___x_489_);
v___x_491_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_491_, 0, v___x_486_);
lean_ctor_set(v___x_491_, 1, v___x_490_);
v___x_492_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_492_, 0, v___x_484_);
lean_ctor_set(v___x_492_, 1, v___x_491_);
v___x_493_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_493_, 0, v___x_482_);
lean_ctor_set(v___x_493_, 1, v___x_492_);
v___x_494_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_494_, 0, v___x_479_);
lean_ctor_set(v___x_494_, 1, v___x_493_);
v___x_495_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_476_, v___x_494_, v_snd_471_);
lean_dec_ref_known(v___x_494_, 2);
if (lean_obj_tag(v___x_495_) == 0)
{
lean_dec(v_fst_405_);
return v___x_495_;
}
else
{
lean_object* v_a_496_; lean_object* v_fst_497_; lean_object* v_snd_498_; lean_object* v___x_499_; lean_object* v___x_500_; 
v_a_496_ = lean_ctor_get(v___x_495_, 0);
lean_inc(v_a_496_);
lean_dec_ref_known(v___x_495_, 1);
v_fst_497_ = lean_ctor_get(v_a_496_, 0);
lean_inc(v_fst_497_);
v_snd_498_ = lean_ctor_get(v_a_496_, 1);
lean_inc(v_snd_498_);
lean_dec(v_a_496_);
v___x_499_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__31));
v___x_500_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_fst_497_, v___x_189_, v___x_499_, v_snd_498_);
lean_dec(v_fst_497_);
if (lean_obj_tag(v___x_500_) == 0)
{
lean_object* v_a_501_; lean_object* v___x_503_; uint8_t v_isShared_504_; uint8_t v_isSharedCheck_508_; 
lean_dec(v_fst_405_);
v_a_501_ = lean_ctor_get(v___x_500_, 0);
v_isSharedCheck_508_ = !lean_is_exclusive(v___x_500_);
if (v_isSharedCheck_508_ == 0)
{
v___x_503_ = v___x_500_;
v_isShared_504_ = v_isSharedCheck_508_;
goto v_resetjp_502_;
}
else
{
lean_inc(v_a_501_);
lean_dec(v___x_500_);
v___x_503_ = lean_box(0);
v_isShared_504_ = v_isSharedCheck_508_;
goto v_resetjp_502_;
}
v_resetjp_502_:
{
lean_object* v___x_506_; 
if (v_isShared_504_ == 0)
{
v___x_506_ = v___x_503_;
goto v_reusejp_505_;
}
else
{
lean_object* v_reuseFailAlloc_507_; 
v_reuseFailAlloc_507_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_507_, 0, v_a_501_);
v___x_506_ = v_reuseFailAlloc_507_;
goto v_reusejp_505_;
}
v_reusejp_505_:
{
return v___x_506_;
}
}
}
else
{
lean_object* v_a_509_; lean_object* v_fst_510_; lean_object* v_snd_511_; lean_object* v___x_513_; uint8_t v_isShared_514_; uint8_t v_isSharedCheck_536_; 
v_a_509_ = lean_ctor_get(v___x_500_, 0);
lean_inc(v_a_509_);
lean_dec_ref_known(v___x_500_, 1);
v_fst_510_ = lean_ctor_get(v_a_509_, 0);
v_snd_511_ = lean_ctor_get(v_a_509_, 1);
v_isSharedCheck_536_ = !lean_is_exclusive(v_a_509_);
if (v_isSharedCheck_536_ == 0)
{
v___x_513_ = v_a_509_;
v_isShared_514_ = v_isSharedCheck_536_;
goto v_resetjp_512_;
}
else
{
lean_inc(v_snd_511_);
lean_inc(v_fst_510_);
lean_dec(v_a_509_);
v___x_513_ = lean_box(0);
v_isShared_514_ = v_isSharedCheck_536_;
goto v_resetjp_512_;
}
v_resetjp_512_:
{
lean_object* v___x_515_; lean_object* v_a_516_; lean_object* v___x_518_; uint8_t v_isShared_519_; uint8_t v_isSharedCheck_535_; 
v___x_515_ = lp_TensorEngine_TensorEngine_Rules_requireLe(v_fst_510_, v___x_489_, v_snd_511_);
v_a_516_ = lean_ctor_get(v___x_515_, 0);
v_isSharedCheck_535_ = !lean_is_exclusive(v___x_515_);
if (v_isSharedCheck_535_ == 0)
{
v___x_518_ = v___x_515_;
v_isShared_519_ = v_isSharedCheck_535_;
goto v_resetjp_517_;
}
else
{
lean_inc(v_a_516_);
lean_dec(v___x_515_);
v___x_518_ = lean_box(0);
v_isShared_519_ = v_isSharedCheck_535_;
goto v_resetjp_517_;
}
v_resetjp_517_:
{
lean_object* v_snd_520_; lean_object* v___x_522_; uint8_t v_isShared_523_; uint8_t v_isSharedCheck_533_; 
v_snd_520_ = lean_ctor_get(v_a_516_, 1);
v_isSharedCheck_533_ = !lean_is_exclusive(v_a_516_);
if (v_isSharedCheck_533_ == 0)
{
lean_object* v_unused_534_; 
v_unused_534_ = lean_ctor_get(v_a_516_, 0);
lean_dec(v_unused_534_);
v___x_522_ = v_a_516_;
v_isShared_523_ = v_isSharedCheck_533_;
goto v_resetjp_521_;
}
else
{
lean_inc(v_snd_520_);
lean_dec(v_a_516_);
v___x_522_ = lean_box(0);
v_isShared_523_ = v_isSharedCheck_533_;
goto v_resetjp_521_;
}
v_resetjp_521_:
{
lean_object* v___x_525_; 
if (v_isShared_514_ == 0)
{
lean_ctor_set_tag(v___x_513_, 1);
lean_ctor_set(v___x_513_, 1, v___x_489_);
lean_ctor_set(v___x_513_, 0, v_fst_405_);
v___x_525_ = v___x_513_;
goto v_reusejp_524_;
}
else
{
lean_object* v_reuseFailAlloc_532_; 
v_reuseFailAlloc_532_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_532_, 0, v_fst_405_);
lean_ctor_set(v_reuseFailAlloc_532_, 1, v___x_489_);
v___x_525_ = v_reuseFailAlloc_532_;
goto v_reusejp_524_;
}
v_reusejp_524_:
{
lean_object* v___x_527_; 
if (v_isShared_523_ == 0)
{
lean_ctor_set(v___x_522_, 0, v___x_525_);
v___x_527_ = v___x_522_;
goto v_reusejp_526_;
}
else
{
lean_object* v_reuseFailAlloc_531_; 
v_reuseFailAlloc_531_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_531_, 0, v___x_525_);
lean_ctor_set(v_reuseFailAlloc_531_, 1, v_snd_520_);
v___x_527_ = v_reuseFailAlloc_531_;
goto v_reusejp_526_;
}
v_reusejp_526_:
{
lean_object* v___x_529_; 
if (v_isShared_519_ == 0)
{
lean_ctor_set(v___x_518_, 0, v___x_527_);
v___x_529_ = v___x_518_;
goto v_reusejp_528_;
}
else
{
lean_object* v_reuseFailAlloc_530_; 
v_reuseFailAlloc_530_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_530_, 0, v___x_527_);
v___x_529_ = v_reuseFailAlloc_530_;
goto v_reusejp_528_;
}
v_reusejp_528_:
{
return v___x_529_;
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
v___jp_542_:
{
if (v___y_543_ == 0)
{
goto v___jp_475_;
}
else
{
lean_object* v___x_544_; 
lean_del_object(v___x_473_);
lean_dec(v_snd_471_);
lean_dec(v_fst_470_);
lean_del_object(v___x_457_);
lean_dec(v_fst_454_);
lean_del_object(v___x_442_);
lean_dec(v_fst_439_);
lean_del_object(v___x_425_);
lean_dec(v_fst_422_);
lean_del_object(v___x_408_);
lean_dec(v_fst_405_);
v___x_544_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__33));
return v___x_544_;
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
lean_object* v___x_554_; lean_object* v___x_555_; lean_object* v___x_556_; 
lean_del_object(v___x_202_);
v___x_554_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__34));
lean_inc(v_xs_130_);
lean_inc_ref(v_op_129_);
v___x_555_ = lp_TensorEngine_TensorEngine_Rules_slot___redArg(v_op_129_, v_xs_130_, v___x_554_);
v___x_556_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v___x_555_, v___x_554_, v_snd_205_);
if (lean_obj_tag(v___x_556_) == 0)
{
lean_object* v_a_557_; lean_object* v___x_559_; uint8_t v_isShared_560_; uint8_t v_isSharedCheck_564_; 
lean_dec_ref(v_ctx_132_);
lean_dec(v_xs_130_);
lean_dec_ref(v_op_129_);
v_a_557_ = lean_ctor_get(v___x_556_, 0);
v_isSharedCheck_564_ = !lean_is_exclusive(v___x_556_);
if (v_isSharedCheck_564_ == 0)
{
v___x_559_ = v___x_556_;
v_isShared_560_ = v_isSharedCheck_564_;
goto v_resetjp_558_;
}
else
{
lean_inc(v_a_557_);
lean_dec(v___x_556_);
v___x_559_ = lean_box(0);
v_isShared_560_ = v_isSharedCheck_564_;
goto v_resetjp_558_;
}
v_resetjp_558_:
{
lean_object* v___x_562_; 
if (v_isShared_560_ == 0)
{
v___x_562_ = v___x_559_;
goto v_reusejp_561_;
}
else
{
lean_object* v_reuseFailAlloc_563_; 
v_reuseFailAlloc_563_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_563_, 0, v_a_557_);
v___x_562_ = v_reuseFailAlloc_563_;
goto v_reusejp_561_;
}
v_reusejp_561_:
{
return v___x_562_;
}
}
}
else
{
lean_object* v_a_565_; lean_object* v_fst_566_; lean_object* v_snd_567_; lean_object* v___x_569_; uint8_t v_isShared_570_; uint8_t v_isSharedCheck_742_; 
v_a_565_ = lean_ctor_get(v___x_556_, 0);
lean_inc(v_a_565_);
lean_dec_ref_known(v___x_556_, 1);
v_fst_566_ = lean_ctor_get(v_a_565_, 0);
v_snd_567_ = lean_ctor_get(v_a_565_, 1);
v_isSharedCheck_742_ = !lean_is_exclusive(v_a_565_);
if (v_isSharedCheck_742_ == 0)
{
v___x_569_ = v_a_565_;
v_isShared_570_ = v_isSharedCheck_742_;
goto v_resetjp_568_;
}
else
{
lean_inc(v_snd_567_);
lean_inc(v_fst_566_);
lean_dec(v_a_565_);
v___x_569_ = lean_box(0);
v_isShared_570_ = v_isSharedCheck_742_;
goto v_resetjp_568_;
}
v_resetjp_568_:
{
lean_object* v___x_571_; lean_object* v___x_572_; lean_object* v___x_573_; 
v___x_571_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__35));
lean_inc(v_xs_130_);
lean_inc_ref(v_op_129_);
v___x_572_ = lp_TensorEngine_TensorEngine_Rules_slot___redArg(v_op_129_, v_xs_130_, v___x_571_);
v___x_573_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v___x_572_, v___x_571_, v_snd_567_);
if (lean_obj_tag(v___x_573_) == 0)
{
lean_object* v_a_574_; lean_object* v___x_576_; uint8_t v_isShared_577_; uint8_t v_isSharedCheck_581_; 
lean_del_object(v___x_569_);
lean_dec(v_fst_566_);
lean_dec_ref(v_ctx_132_);
lean_dec(v_xs_130_);
lean_dec_ref(v_op_129_);
v_a_574_ = lean_ctor_get(v___x_573_, 0);
v_isSharedCheck_581_ = !lean_is_exclusive(v___x_573_);
if (v_isSharedCheck_581_ == 0)
{
v___x_576_ = v___x_573_;
v_isShared_577_ = v_isSharedCheck_581_;
goto v_resetjp_575_;
}
else
{
lean_inc(v_a_574_);
lean_dec(v___x_573_);
v___x_576_ = lean_box(0);
v_isShared_577_ = v_isSharedCheck_581_;
goto v_resetjp_575_;
}
v_resetjp_575_:
{
lean_object* v___x_579_; 
if (v_isShared_577_ == 0)
{
v___x_579_ = v___x_576_;
goto v_reusejp_578_;
}
else
{
lean_object* v_reuseFailAlloc_580_; 
v_reuseFailAlloc_580_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_580_, 0, v_a_574_);
v___x_579_ = v_reuseFailAlloc_580_;
goto v_reusejp_578_;
}
v_reusejp_578_:
{
return v___x_579_;
}
}
}
else
{
lean_object* v_a_582_; lean_object* v_fst_583_; lean_object* v_snd_584_; lean_object* v___x_586_; uint8_t v_isShared_587_; uint8_t v_isSharedCheck_741_; 
v_a_582_ = lean_ctor_get(v___x_573_, 0);
lean_inc(v_a_582_);
lean_dec_ref_known(v___x_573_, 1);
v_fst_583_ = lean_ctor_get(v_a_582_, 0);
v_snd_584_ = lean_ctor_get(v_a_582_, 1);
v_isSharedCheck_741_ = !lean_is_exclusive(v_a_582_);
if (v_isSharedCheck_741_ == 0)
{
v___x_586_ = v_a_582_;
v_isShared_587_ = v_isSharedCheck_741_;
goto v_resetjp_585_;
}
else
{
lean_inc(v_snd_584_);
lean_inc(v_fst_583_);
lean_dec(v_a_582_);
v___x_586_ = lean_box(0);
v_isShared_587_ = v_isSharedCheck_741_;
goto v_resetjp_585_;
}
v_resetjp_585_:
{
lean_object* v___x_588_; lean_object* v___x_589_; lean_object* v___x_590_; 
v___x_588_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__36));
lean_inc(v_xs_130_);
lean_inc_ref(v_op_129_);
v___x_589_ = lp_TensorEngine_TensorEngine_Rules_slot___redArg(v_op_129_, v_xs_130_, v___x_588_);
v___x_590_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v___x_589_, v___x_588_, v_snd_584_);
if (lean_obj_tag(v___x_590_) == 0)
{
lean_object* v_a_591_; lean_object* v___x_593_; uint8_t v_isShared_594_; uint8_t v_isSharedCheck_598_; 
lean_del_object(v___x_586_);
lean_dec(v_fst_583_);
lean_del_object(v___x_569_);
lean_dec(v_fst_566_);
lean_dec_ref(v_ctx_132_);
lean_dec(v_xs_130_);
lean_dec_ref(v_op_129_);
v_a_591_ = lean_ctor_get(v___x_590_, 0);
v_isSharedCheck_598_ = !lean_is_exclusive(v___x_590_);
if (v_isSharedCheck_598_ == 0)
{
v___x_593_ = v___x_590_;
v_isShared_594_ = v_isSharedCheck_598_;
goto v_resetjp_592_;
}
else
{
lean_inc(v_a_591_);
lean_dec(v___x_590_);
v___x_593_ = lean_box(0);
v_isShared_594_ = v_isSharedCheck_598_;
goto v_resetjp_592_;
}
v_resetjp_592_:
{
lean_object* v___x_596_; 
if (v_isShared_594_ == 0)
{
v___x_596_ = v___x_593_;
goto v_reusejp_595_;
}
else
{
lean_object* v_reuseFailAlloc_597_; 
v_reuseFailAlloc_597_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_597_, 0, v_a_591_);
v___x_596_ = v_reuseFailAlloc_597_;
goto v_reusejp_595_;
}
v_reusejp_595_:
{
return v___x_596_;
}
}
}
else
{
lean_object* v_a_599_; lean_object* v_fst_600_; lean_object* v_snd_601_; lean_object* v___x_603_; uint8_t v_isShared_604_; uint8_t v_isSharedCheck_740_; 
v_a_599_ = lean_ctor_get(v___x_590_, 0);
lean_inc(v_a_599_);
lean_dec_ref_known(v___x_590_, 1);
v_fst_600_ = lean_ctor_get(v_a_599_, 0);
v_snd_601_ = lean_ctor_get(v_a_599_, 1);
v_isSharedCheck_740_ = !lean_is_exclusive(v_a_599_);
if (v_isSharedCheck_740_ == 0)
{
v___x_603_ = v_a_599_;
v_isShared_604_ = v_isSharedCheck_740_;
goto v_resetjp_602_;
}
else
{
lean_inc(v_snd_601_);
lean_inc(v_fst_600_);
lean_dec(v_a_599_);
v___x_603_ = lean_box(0);
v_isShared_604_ = v_isSharedCheck_740_;
goto v_resetjp_602_;
}
v_resetjp_602_:
{
lean_object* v___x_605_; lean_object* v___y_607_; lean_object* v___y_608_; lean_object* v___y_609_; lean_object* v___y_610_; lean_object* v___y_611_; lean_object* v___y_656_; lean_object* v___y_657_; lean_object* v___y_658_; lean_object* v___y_659_; lean_object* v___y_662_; lean_object* v___y_663_; lean_object* v___y_664_; lean_object* v___y_665_; lean_object* v___y_670_; lean_object* v___y_671_; lean_object* v___y_672_; lean_object* v___y_673_; lean_object* v___y_704_; lean_object* v___x_737_; 
v___x_605_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__37));
lean_inc(v_xs_130_);
lean_inc_ref(v_op_129_);
v___x_737_ = lp_TensorEngine_TensorEngine_Rules_slot___redArg(v_op_129_, v_xs_130_, v___x_605_);
if (lean_obj_tag(v___x_737_) == 0)
{
lean_object* v___x_738_; 
v___x_738_ = lean_box(0);
v___y_704_ = v___x_738_;
goto v___jp_703_;
}
else
{
lean_object* v_val_739_; 
v_val_739_ = lean_ctor_get(v___x_737_, 0);
lean_inc(v_val_739_);
lean_dec_ref_known(v___x_737_, 1);
v___y_704_ = v_val_739_;
goto v___jp_703_;
}
v___jp_606_:
{
lean_object* v___x_612_; 
lean_inc_ref(v___y_611_);
v___x_612_ = lp_TensorEngine_TensorEngine_Rules_alignedGain(v___y_609_, v___y_611_, v___y_610_);
if (lean_obj_tag(v___x_612_) == 0)
{
lean_object* v_a_613_; lean_object* v___x_615_; uint8_t v_isShared_616_; uint8_t v_isSharedCheck_620_; 
lean_dec(v___y_608_);
lean_dec(v___y_607_);
lean_del_object(v___x_603_);
lean_dec(v_fst_600_);
lean_del_object(v___x_586_);
lean_dec(v_fst_583_);
lean_del_object(v___x_569_);
lean_dec(v_fst_566_);
v_a_613_ = lean_ctor_get(v___x_612_, 0);
v_isSharedCheck_620_ = !lean_is_exclusive(v___x_612_);
if (v_isSharedCheck_620_ == 0)
{
v___x_615_ = v___x_612_;
v_isShared_616_ = v_isSharedCheck_620_;
goto v_resetjp_614_;
}
else
{
lean_inc(v_a_613_);
lean_dec(v___x_612_);
v___x_615_ = lean_box(0);
v_isShared_616_ = v_isSharedCheck_620_;
goto v_resetjp_614_;
}
v_resetjp_614_:
{
lean_object* v___x_618_; 
if (v_isShared_616_ == 0)
{
v___x_618_ = v___x_615_;
goto v_reusejp_617_;
}
else
{
lean_object* v_reuseFailAlloc_619_; 
v_reuseFailAlloc_619_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_619_, 0, v_a_613_);
v___x_618_ = v_reuseFailAlloc_619_;
goto v_reusejp_617_;
}
v_reusejp_617_:
{
return v___x_618_;
}
}
}
else
{
lean_object* v_a_621_; lean_object* v_fst_622_; lean_object* v_snd_623_; lean_object* v___x_625_; uint8_t v_isShared_626_; uint8_t v_isSharedCheck_654_; 
v_a_621_ = lean_ctor_get(v___x_612_, 0);
lean_inc(v_a_621_);
lean_dec_ref_known(v___x_612_, 1);
v_fst_622_ = lean_ctor_get(v_a_621_, 0);
v_snd_623_ = lean_ctor_get(v_a_621_, 1);
v_isSharedCheck_654_ = !lean_is_exclusive(v_a_621_);
if (v_isSharedCheck_654_ == 0)
{
v___x_625_ = v_a_621_;
v_isShared_626_ = v_isSharedCheck_654_;
goto v_resetjp_624_;
}
else
{
lean_inc(v_snd_623_);
lean_inc(v_fst_622_);
lean_dec(v_a_621_);
v___x_625_ = lean_box(0);
v_isShared_626_ = v_isSharedCheck_654_;
goto v_resetjp_624_;
}
v_resetjp_624_:
{
lean_object* v___x_627_; lean_object* v___x_629_; 
v___x_627_ = lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__UNROLL;
if (v_isShared_626_ == 0)
{
lean_ctor_set(v___x_625_, 1, v___y_607_);
lean_ctor_set(v___x_625_, 0, v___x_605_);
v___x_629_ = v___x_625_;
goto v_reusejp_628_;
}
else
{
lean_object* v_reuseFailAlloc_653_; 
v_reuseFailAlloc_653_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_653_, 0, v___x_605_);
lean_ctor_set(v_reuseFailAlloc_653_, 1, v___y_607_);
v___x_629_ = v_reuseFailAlloc_653_;
goto v_reusejp_628_;
}
v_reusejp_628_:
{
lean_object* v___x_631_; 
if (v_isShared_604_ == 0)
{
lean_ctor_set(v___x_603_, 1, v_fst_566_);
lean_ctor_set(v___x_603_, 0, v___x_554_);
v___x_631_ = v___x_603_;
goto v_reusejp_630_;
}
else
{
lean_object* v_reuseFailAlloc_652_; 
v_reuseFailAlloc_652_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_652_, 0, v___x_554_);
lean_ctor_set(v_reuseFailAlloc_652_, 1, v_fst_566_);
v___x_631_ = v_reuseFailAlloc_652_;
goto v_reusejp_630_;
}
v_reusejp_630_:
{
lean_object* v___x_633_; 
if (v_isShared_587_ == 0)
{
lean_ctor_set(v___x_586_, 1, v_fst_583_);
lean_ctor_set(v___x_586_, 0, v___x_571_);
v___x_633_ = v___x_586_;
goto v_reusejp_632_;
}
else
{
lean_object* v_reuseFailAlloc_651_; 
v_reuseFailAlloc_651_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_651_, 0, v___x_571_);
lean_ctor_set(v_reuseFailAlloc_651_, 1, v_fst_583_);
v___x_633_ = v_reuseFailAlloc_651_;
goto v_reusejp_632_;
}
v_reusejp_632_:
{
lean_object* v___x_635_; 
if (v_isShared_570_ == 0)
{
lean_ctor_set(v___x_569_, 1, v_fst_600_);
lean_ctor_set(v___x_569_, 0, v___x_588_);
v___x_635_ = v___x_569_;
goto v_reusejp_634_;
}
else
{
lean_object* v_reuseFailAlloc_650_; 
v_reuseFailAlloc_650_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_650_, 0, v___x_588_);
lean_ctor_set(v_reuseFailAlloc_650_, 1, v_fst_600_);
v___x_635_ = v_reuseFailAlloc_650_;
goto v_reusejp_634_;
}
v_reusejp_634_:
{
lean_object* v___x_636_; lean_object* v___x_637_; lean_object* v___x_638_; lean_object* v___x_639_; lean_object* v___x_640_; lean_object* v___x_641_; lean_object* v___x_642_; lean_object* v___x_643_; lean_object* v___x_644_; lean_object* v___x_645_; lean_object* v___x_646_; lean_object* v___x_647_; lean_object* v___x_648_; lean_object* v___x_649_; 
v___x_636_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__38));
v___x_637_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_637_, 0, v___x_636_);
lean_ctor_set(v___x_637_, 1, v_fst_622_);
v___x_638_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__39));
v___x_639_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__40));
v___x_640_ = lp_TensorEngine_TensorEngine_Rules_memoryGain(v___y_608_, v___x_639_);
v___x_641_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_641_, 0, v___x_638_);
lean_ctor_set(v___x_641_, 1, v___x_640_);
v___x_642_ = lean_box(0);
v___x_643_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_643_, 0, v___x_641_);
lean_ctor_set(v___x_643_, 1, v___x_642_);
v___x_644_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_644_, 0, v___x_637_);
lean_ctor_set(v___x_644_, 1, v___x_643_);
v___x_645_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_645_, 0, v___x_635_);
lean_ctor_set(v___x_645_, 1, v___x_644_);
v___x_646_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_646_, 0, v___x_633_);
lean_ctor_set(v___x_646_, 1, v___x_645_);
v___x_647_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_647_, 0, v___x_631_);
lean_ctor_set(v___x_647_, 1, v___x_646_);
v___x_648_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_648_, 0, v___x_629_);
lean_ctor_set(v___x_648_, 1, v___x_647_);
v___x_649_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_627_, v___x_648_, v_snd_623_);
lean_dec_ref_known(v___x_648_, 2);
return v___x_649_;
}
}
}
}
}
}
}
v___jp_655_:
{
lean_object* v___x_660_; 
v___x_660_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__41));
v___y_607_ = v___y_656_;
v___y_608_ = v___y_657_;
v___y_609_ = v___y_658_;
v___y_610_ = v___y_659_;
v___y_611_ = v___x_660_;
goto v___jp_606_;
}
v___jp_661_:
{
if (v_sameInputs_142_ == 0)
{
lean_object* v_assumptions_666_; uint8_t v___x_667_; 
v_assumptions_666_ = lean_ctor_get(v_ctx_132_, 0);
lean_inc_ref(v_assumptions_666_);
lean_dec_ref(v_ctx_132_);
v___x_667_ = lp_TensorEngine_TensorEngine_Rules_initCoherent(v_op_129_, v_assumptions_666_);
lean_dec_ref(v_assumptions_666_);
lean_dec_ref(v_op_129_);
if (v___x_667_ == 0)
{
lean_object* v___x_668_; 
v___x_668_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__40));
v___y_607_ = v___y_662_;
v___y_608_ = v___y_663_;
v___y_609_ = v___y_664_;
v___y_610_ = v___y_665_;
v___y_611_ = v___x_668_;
goto v___jp_606_;
}
else
{
v___y_656_ = v___y_662_;
v___y_657_ = v___y_663_;
v___y_658_ = v___y_664_;
v___y_659_ = v___y_665_;
goto v___jp_655_;
}
}
else
{
lean_dec_ref(v_ctx_132_);
lean_dec_ref(v_op_129_);
v___y_656_ = v___y_662_;
v___y_657_ = v___y_663_;
v___y_658_ = v___y_664_;
v___y_659_ = v___y_665_;
goto v___jp_655_;
}
}
v___jp_669_:
{
if (v_erase_146_ == 0)
{
v___y_662_ = v___y_670_;
v___y_663_ = v___y_671_;
v___y_664_ = v___y_672_;
v___y_665_ = v___y_673_;
goto v___jp_661_;
}
else
{
lean_object* v___x_674_; lean_object* v___x_675_; lean_object* v___x_676_; lean_object* v___x_677_; lean_object* v___x_678_; lean_object* v___x_679_; lean_object* v___x_680_; lean_object* v___x_681_; lean_object* v___x_682_; lean_object* v___x_683_; 
v___x_674_ = lp_TensorEngine_TensorEngine_Rules_Claims_DELTA__RULE__CONTRACTION;
lean_inc(v___y_670_);
v___x_675_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_675_, 0, v___x_605_);
lean_ctor_set(v___x_675_, 1, v___y_670_);
lean_inc(v_fst_583_);
v___x_676_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_676_, 0, v___x_571_);
lean_ctor_set(v___x_676_, 1, v_fst_583_);
v___x_677_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__7));
lean_inc(v___y_672_);
v___x_678_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_678_, 0, v___x_677_);
lean_ctor_set(v___x_678_, 1, v___y_672_);
v___x_679_ = lean_box(0);
v___x_680_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_680_, 0, v___x_678_);
lean_ctor_set(v___x_680_, 1, v___x_679_);
v___x_681_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_681_, 0, v___x_676_);
lean_ctor_set(v___x_681_, 1, v___x_680_);
v___x_682_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_682_, 0, v___x_675_);
lean_ctor_set(v___x_682_, 1, v___x_681_);
v___x_683_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_674_, v___x_682_, v___y_673_);
lean_dec_ref_known(v___x_682_, 2);
if (lean_obj_tag(v___x_683_) == 0)
{
lean_dec(v___y_672_);
lean_dec(v___y_671_);
lean_dec(v___y_670_);
lean_del_object(v___x_603_);
lean_dec(v_fst_600_);
lean_del_object(v___x_586_);
lean_dec(v_fst_583_);
lean_del_object(v___x_569_);
lean_dec(v_fst_566_);
lean_dec_ref(v_ctx_132_);
lean_dec_ref(v_op_129_);
return v___x_683_;
}
else
{
lean_object* v_a_684_; lean_object* v_fst_685_; lean_object* v_snd_686_; lean_object* v___x_687_; lean_object* v___x_688_; 
v_a_684_ = lean_ctor_get(v___x_683_, 0);
lean_inc(v_a_684_);
lean_dec_ref_known(v___x_683_, 1);
v_fst_685_ = lean_ctor_get(v_a_684_, 0);
lean_inc(v_fst_685_);
v_snd_686_ = lean_ctor_get(v_a_684_, 1);
lean_inc(v_snd_686_);
lean_dec(v_a_684_);
v___x_687_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__42));
v___x_688_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_fst_685_, v___x_189_, v___x_687_, v_snd_686_);
lean_dec(v_fst_685_);
if (lean_obj_tag(v___x_688_) == 0)
{
lean_object* v_a_689_; lean_object* v___x_691_; uint8_t v_isShared_692_; uint8_t v_isSharedCheck_696_; 
lean_dec(v___y_672_);
lean_dec(v___y_671_);
lean_dec(v___y_670_);
lean_del_object(v___x_603_);
lean_dec(v_fst_600_);
lean_del_object(v___x_586_);
lean_dec(v_fst_583_);
lean_del_object(v___x_569_);
lean_dec(v_fst_566_);
lean_dec_ref(v_ctx_132_);
lean_dec_ref(v_op_129_);
v_a_689_ = lean_ctor_get(v___x_688_, 0);
v_isSharedCheck_696_ = !lean_is_exclusive(v___x_688_);
if (v_isSharedCheck_696_ == 0)
{
v___x_691_ = v___x_688_;
v_isShared_692_ = v_isSharedCheck_696_;
goto v_resetjp_690_;
}
else
{
lean_inc(v_a_689_);
lean_dec(v___x_688_);
v___x_691_ = lean_box(0);
v_isShared_692_ = v_isSharedCheck_696_;
goto v_resetjp_690_;
}
v_resetjp_690_:
{
lean_object* v___x_694_; 
if (v_isShared_692_ == 0)
{
v___x_694_ = v___x_691_;
goto v_reusejp_693_;
}
else
{
lean_object* v_reuseFailAlloc_695_; 
v_reuseFailAlloc_695_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_695_, 0, v_a_689_);
v___x_694_ = v_reuseFailAlloc_695_;
goto v_reusejp_693_;
}
v_reusejp_693_:
{
return v___x_694_;
}
}
}
else
{
lean_object* v_a_697_; lean_object* v_fst_698_; lean_object* v_snd_699_; lean_object* v___x_700_; lean_object* v_a_701_; lean_object* v_snd_702_; 
v_a_697_ = lean_ctor_get(v___x_688_, 0);
lean_inc(v_a_697_);
lean_dec_ref_known(v___x_688_, 1);
v_fst_698_ = lean_ctor_get(v_a_697_, 0);
lean_inc(v_fst_698_);
v_snd_699_ = lean_ctor_get(v_a_697_, 1);
lean_inc(v_snd_699_);
lean_dec(v_a_697_);
v___x_700_ = lp_TensorEngine_TensorEngine_Rules_requireLe(v_fst_698_, v___x_679_, v_snd_699_);
v_a_701_ = lean_ctor_get(v___x_700_, 0);
lean_inc(v_a_701_);
lean_dec_ref(v___x_700_);
v_snd_702_ = lean_ctor_get(v_a_701_, 1);
lean_inc(v_snd_702_);
lean_dec(v_a_701_);
v___y_662_ = v___y_670_;
v___y_663_ = v___y_671_;
v___y_664_ = v___y_672_;
v___y_665_ = v_snd_702_;
goto v___jp_661_;
}
}
}
}
v___jp_703_:
{
lean_object* v___x_705_; lean_object* v___x_706_; 
v___x_705_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__43));
lean_inc(v_keySize_144_);
v___x_706_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_keySize_144_, v___x_705_, v_snd_601_);
if (lean_obj_tag(v___x_706_) == 0)
{
lean_object* v_a_707_; lean_object* v___x_709_; uint8_t v_isShared_710_; uint8_t v_isSharedCheck_714_; 
lean_dec(v___y_704_);
lean_del_object(v___x_603_);
lean_dec(v_fst_600_);
lean_del_object(v___x_586_);
lean_dec(v_fst_583_);
lean_del_object(v___x_569_);
lean_dec(v_fst_566_);
lean_dec_ref(v_ctx_132_);
lean_dec(v_xs_130_);
lean_dec_ref(v_op_129_);
v_a_707_ = lean_ctor_get(v___x_706_, 0);
v_isSharedCheck_714_ = !lean_is_exclusive(v___x_706_);
if (v_isSharedCheck_714_ == 0)
{
v___x_709_ = v___x_706_;
v_isShared_710_ = v_isSharedCheck_714_;
goto v_resetjp_708_;
}
else
{
lean_inc(v_a_707_);
lean_dec(v___x_706_);
v___x_709_ = lean_box(0);
v_isShared_710_ = v_isSharedCheck_714_;
goto v_resetjp_708_;
}
v_resetjp_708_:
{
lean_object* v___x_712_; 
if (v_isShared_710_ == 0)
{
v___x_712_ = v___x_709_;
goto v_reusejp_711_;
}
else
{
lean_object* v_reuseFailAlloc_713_; 
v_reuseFailAlloc_713_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_713_, 0, v_a_707_);
v___x_712_ = v_reuseFailAlloc_713_;
goto v_reusejp_711_;
}
v_reusejp_711_:
{
return v___x_712_;
}
}
}
else
{
lean_object* v_a_715_; lean_object* v_fst_716_; lean_object* v_snd_717_; lean_object* v___x_718_; lean_object* v___x_719_; 
v_a_715_ = lean_ctor_get(v___x_706_, 0);
lean_inc(v_a_715_);
lean_dec_ref_known(v___x_706_, 1);
v_fst_716_ = lean_ctor_get(v_a_715_, 0);
lean_inc(v_fst_716_);
v_snd_717_ = lean_ctor_get(v_a_715_, 1);
lean_inc(v_snd_717_);
lean_dec(v_a_715_);
v___x_718_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__44));
lean_inc(v_memory_145_);
v___x_719_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_memory_145_, v___x_718_, v_snd_717_);
if (lean_obj_tag(v___x_719_) == 0)
{
lean_object* v_a_720_; lean_object* v___x_722_; uint8_t v_isShared_723_; uint8_t v_isSharedCheck_727_; 
lean_dec(v_fst_716_);
lean_dec(v___y_704_);
lean_del_object(v___x_603_);
lean_dec(v_fst_600_);
lean_del_object(v___x_586_);
lean_dec(v_fst_583_);
lean_del_object(v___x_569_);
lean_dec(v_fst_566_);
lean_dec_ref(v_ctx_132_);
lean_dec(v_xs_130_);
lean_dec_ref(v_op_129_);
v_a_720_ = lean_ctor_get(v___x_719_, 0);
v_isSharedCheck_727_ = !lean_is_exclusive(v___x_719_);
if (v_isSharedCheck_727_ == 0)
{
v___x_722_ = v___x_719_;
v_isShared_723_ = v_isSharedCheck_727_;
goto v_resetjp_721_;
}
else
{
lean_inc(v_a_720_);
lean_dec(v___x_719_);
v___x_722_ = lean_box(0);
v_isShared_723_ = v_isSharedCheck_727_;
goto v_resetjp_721_;
}
v_resetjp_721_:
{
lean_object* v___x_725_; 
if (v_isShared_723_ == 0)
{
v___x_725_ = v___x_722_;
goto v_reusejp_724_;
}
else
{
lean_object* v_reuseFailAlloc_726_; 
v_reuseFailAlloc_726_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_726_, 0, v_a_720_);
v___x_725_ = v_reuseFailAlloc_726_;
goto v_reusejp_724_;
}
v_reusejp_724_:
{
return v___x_725_;
}
}
}
else
{
lean_object* v_a_728_; lean_object* v_fst_729_; lean_object* v_snd_730_; lean_object* v___x_731_; lean_object* v___x_732_; 
v_a_728_ = lean_ctor_get(v___x_719_, 0);
lean_inc(v_a_728_);
lean_dec_ref_known(v___x_719_, 1);
v_fst_729_ = lean_ctor_get(v_a_728_, 0);
lean_inc(v_fst_729_);
v_snd_730_ = lean_ctor_get(v_a_728_, 1);
lean_inc(v_snd_730_);
lean_dec(v_a_728_);
v___x_731_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__45));
lean_inc_ref(v_op_129_);
v___x_732_ = lp_TensorEngine_TensorEngine_Rules_slot___redArg(v_op_129_, v_xs_130_, v___x_731_);
if (lean_obj_tag(v___x_732_) == 1)
{
lean_object* v_val_733_; lean_object* v___x_734_; lean_object* v_a_735_; lean_object* v_snd_736_; 
v_val_733_ = lean_ctor_get(v___x_732_, 0);
lean_inc(v_val_733_);
lean_dec_ref_known(v___x_732_, 1);
v___x_734_ = lp_TensorEngine_TensorEngine_Rules_bounded(v_val_733_, v_snd_730_);
v_a_735_ = lean_ctor_get(v___x_734_, 0);
lean_inc(v_a_735_);
lean_dec_ref(v___x_734_);
v_snd_736_ = lean_ctor_get(v_a_735_, 1);
lean_inc(v_snd_736_);
lean_dec(v_a_735_);
v___y_670_ = v___y_704_;
v___y_671_ = v_fst_729_;
v___y_672_ = v_fst_716_;
v___y_673_ = v_snd_736_;
goto v___jp_669_;
}
else
{
lean_dec(v___x_732_);
v___y_670_ = v___y_704_;
v___y_671_ = v_fst_729_;
v___y_672_ = v_fst_716_;
v___y_673_ = v_snd_730_;
goto v___jp_669_;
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
lean_object* v___x_743_; lean_object* v_a_744_; lean_object* v___x_746_; uint8_t v_isShared_747_; uint8_t v_isSharedCheck_784_; 
lean_inc(v_rows_138_);
lean_del_object(v___x_202_);
lean_dec_ref(v_ctx_132_);
lean_dec(v_xs_130_);
lean_dec_ref(v_op_129_);
v___x_743_ = lp_TensorEngine_TensorEngine_Rules_bounded(v_fst_204_, v_snd_205_);
v_a_744_ = lean_ctor_get(v___x_743_, 0);
v_isSharedCheck_784_ = !lean_is_exclusive(v___x_743_);
if (v_isSharedCheck_784_ == 0)
{
v___x_746_ = v___x_743_;
v_isShared_747_ = v_isSharedCheck_784_;
goto v_resetjp_745_;
}
else
{
lean_inc(v_a_744_);
lean_dec(v___x_743_);
v___x_746_ = lean_box(0);
v_isShared_747_ = v_isSharedCheck_784_;
goto v_resetjp_745_;
}
v_resetjp_745_:
{
lean_object* v_snd_748_; lean_object* v___x_750_; uint8_t v_isShared_751_; uint8_t v_isSharedCheck_782_; 
v_snd_748_ = lean_ctor_get(v_a_744_, 1);
v_isSharedCheck_782_ = !lean_is_exclusive(v_a_744_);
if (v_isSharedCheck_782_ == 0)
{
lean_object* v_unused_783_; 
v_unused_783_ = lean_ctor_get(v_a_744_, 0);
lean_dec(v_unused_783_);
v___x_750_ = v_a_744_;
v_isShared_751_ = v_isSharedCheck_782_;
goto v_resetjp_749_;
}
else
{
lean_inc(v_snd_748_);
lean_dec(v_a_744_);
v___x_750_ = lean_box(0);
v_isShared_751_ = v_isSharedCheck_782_;
goto v_resetjp_749_;
}
v_resetjp_749_:
{
lean_object* v___x_752_; lean_object* v___x_753_; 
v___x_752_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__46));
v___x_753_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_rows_138_, v___x_752_, v_snd_748_);
if (lean_obj_tag(v___x_753_) == 0)
{
lean_object* v_a_754_; lean_object* v___x_756_; uint8_t v_isShared_757_; uint8_t v_isSharedCheck_761_; 
lean_del_object(v___x_750_);
lean_del_object(v___x_746_);
v_a_754_ = lean_ctor_get(v___x_753_, 0);
v_isSharedCheck_761_ = !lean_is_exclusive(v___x_753_);
if (v_isSharedCheck_761_ == 0)
{
v___x_756_ = v___x_753_;
v_isShared_757_ = v_isSharedCheck_761_;
goto v_resetjp_755_;
}
else
{
lean_inc(v_a_754_);
lean_dec(v___x_753_);
v___x_756_ = lean_box(0);
v_isShared_757_ = v_isSharedCheck_761_;
goto v_resetjp_755_;
}
v_resetjp_755_:
{
lean_object* v___x_759_; 
if (v_isShared_757_ == 0)
{
v___x_759_ = v___x_756_;
goto v_reusejp_758_;
}
else
{
lean_object* v_reuseFailAlloc_760_; 
v_reuseFailAlloc_760_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_760_, 0, v_a_754_);
v___x_759_ = v_reuseFailAlloc_760_;
goto v_reusejp_758_;
}
v_reusejp_758_:
{
return v___x_759_;
}
}
}
else
{
lean_object* v_a_762_; lean_object* v_fst_763_; lean_object* v_snd_764_; lean_object* v___x_766_; uint8_t v_isShared_767_; uint8_t v_isSharedCheck_781_; 
v_a_762_ = lean_ctor_get(v___x_753_, 0);
lean_inc(v_a_762_);
lean_dec_ref_known(v___x_753_, 1);
v_fst_763_ = lean_ctor_get(v_a_762_, 0);
v_snd_764_ = lean_ctor_get(v_a_762_, 1);
v_isSharedCheck_781_ = !lean_is_exclusive(v_a_762_);
if (v_isSharedCheck_781_ == 0)
{
v___x_766_ = v_a_762_;
v_isShared_767_ = v_isSharedCheck_781_;
goto v_resetjp_765_;
}
else
{
lean_inc(v_snd_764_);
lean_inc(v_fst_763_);
lean_dec(v_a_762_);
v___x_766_ = lean_box(0);
v_isShared_767_ = v_isSharedCheck_781_;
goto v_resetjp_765_;
}
v_resetjp_765_:
{
lean_object* v___x_768_; lean_object* v___x_769_; lean_object* v___x_771_; 
v___x_768_ = lp_TensorEngine_TensorEngine_Rules_Claims_SINKHORN__EXECUTED;
v___x_769_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__7));
if (v_isShared_747_ == 0)
{
lean_ctor_set(v___x_746_, 0, v_fst_763_);
v___x_771_ = v___x_746_;
goto v_reusejp_770_;
}
else
{
lean_object* v_reuseFailAlloc_780_; 
v_reuseFailAlloc_780_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_780_, 0, v_fst_763_);
v___x_771_ = v_reuseFailAlloc_780_;
goto v_reusejp_770_;
}
v_reusejp_770_:
{
lean_object* v___x_773_; 
if (v_isShared_767_ == 0)
{
lean_ctor_set(v___x_766_, 1, v___x_771_);
lean_ctor_set(v___x_766_, 0, v___x_769_);
v___x_773_ = v___x_766_;
goto v_reusejp_772_;
}
else
{
lean_object* v_reuseFailAlloc_779_; 
v_reuseFailAlloc_779_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_779_, 0, v___x_769_);
lean_ctor_set(v_reuseFailAlloc_779_, 1, v___x_771_);
v___x_773_ = v_reuseFailAlloc_779_;
goto v_reusejp_772_;
}
v_reusejp_772_:
{
lean_object* v___x_774_; lean_object* v___x_776_; 
v___x_774_ = lean_box(0);
if (v_isShared_751_ == 0)
{
lean_ctor_set_tag(v___x_750_, 1);
lean_ctor_set(v___x_750_, 1, v___x_774_);
lean_ctor_set(v___x_750_, 0, v___x_773_);
v___x_776_ = v___x_750_;
goto v_reusejp_775_;
}
else
{
lean_object* v_reuseFailAlloc_778_; 
v_reuseFailAlloc_778_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_778_, 0, v___x_773_);
lean_ctor_set(v_reuseFailAlloc_778_, 1, v___x_774_);
v___x_776_ = v_reuseFailAlloc_778_;
goto v_reusejp_775_;
}
v_reusejp_775_:
{
lean_object* v___x_777_; 
v___x_777_ = lp_TensorEngine_TensorEngine_Rules_Claim_present(v___x_768_, v___x_776_, v_snd_764_);
return v___x_777_;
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
lean_object* v___x_785_; 
lean_inc(v_top_137_);
lean_del_object(v___x_202_);
v___x_785_ = lp_TensorEngine_TensorEngine_Rules_routeWeights(v_op_129_, v_fst_204_, v_snd_205_);
if (lean_obj_tag(v___x_785_) == 0)
{
lean_object* v_a_786_; lean_object* v___x_788_; uint8_t v_isShared_789_; uint8_t v_isSharedCheck_793_; 
lean_dec(v_top_137_);
lean_dec_ref(v_ctx_132_);
lean_dec(v_xs_130_);
v_a_786_ = lean_ctor_get(v___x_785_, 0);
v_isSharedCheck_793_ = !lean_is_exclusive(v___x_785_);
if (v_isSharedCheck_793_ == 0)
{
v___x_788_ = v___x_785_;
v_isShared_789_ = v_isSharedCheck_793_;
goto v_resetjp_787_;
}
else
{
lean_inc(v_a_786_);
lean_dec(v___x_785_);
v___x_788_ = lean_box(0);
v_isShared_789_ = v_isSharedCheck_793_;
goto v_resetjp_787_;
}
v_resetjp_787_:
{
lean_object* v___x_791_; 
if (v_isShared_789_ == 0)
{
v___x_791_ = v___x_788_;
goto v_reusejp_790_;
}
else
{
lean_object* v_reuseFailAlloc_792_; 
v_reuseFailAlloc_792_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_792_, 0, v_a_786_);
v___x_791_ = v_reuseFailAlloc_792_;
goto v_reusejp_790_;
}
v_reusejp_790_:
{
return v___x_791_;
}
}
}
else
{
lean_object* v_a_794_; lean_object* v_fst_795_; lean_object* v_snd_796_; lean_object* v___x_798_; uint8_t v_isShared_799_; uint8_t v_isSharedCheck_882_; 
v_a_794_ = lean_ctor_get(v___x_785_, 0);
lean_inc(v_a_794_);
lean_dec_ref_known(v___x_785_, 1);
v_fst_795_ = lean_ctor_get(v_a_794_, 0);
v_snd_796_ = lean_ctor_get(v_a_794_, 1);
v_isSharedCheck_882_ = !lean_is_exclusive(v_a_794_);
if (v_isSharedCheck_882_ == 0)
{
v___x_798_ = v_a_794_;
v_isShared_799_ = v_isSharedCheck_882_;
goto v_resetjp_797_;
}
else
{
lean_inc(v_snd_796_);
lean_inc(v_fst_795_);
lean_dec(v_a_794_);
v___x_798_ = lean_box(0);
v_isShared_799_ = v_isSharedCheck_882_;
goto v_resetjp_797_;
}
v_resetjp_797_:
{
lean_object* v_fst_800_; lean_object* v___x_802_; uint8_t v_isShared_803_; uint8_t v_isSharedCheck_880_; 
v_fst_800_ = lean_ctor_get(v_fst_795_, 0);
v_isSharedCheck_880_ = !lean_is_exclusive(v_fst_795_);
if (v_isSharedCheck_880_ == 0)
{
lean_object* v_unused_881_; 
v_unused_881_ = lean_ctor_get(v_fst_795_, 1);
lean_dec(v_unused_881_);
v___x_802_ = v_fst_795_;
v_isShared_803_ = v_isSharedCheck_880_;
goto v_resetjp_801_;
}
else
{
lean_inc(v_fst_800_);
lean_dec(v_fst_795_);
v___x_802_ = lean_box(0);
v_isShared_803_ = v_isSharedCheck_880_;
goto v_resetjp_801_;
}
v_resetjp_801_:
{
lean_object* v___x_804_; 
v___x_804_ = lp_TensorEngine_TensorEngine_Rules_ctxFactor(v_ctx_132_, v_snd_796_);
if (lean_obj_tag(v___x_804_) == 0)
{
lean_object* v_a_805_; lean_object* v___x_807_; uint8_t v_isShared_808_; uint8_t v_isSharedCheck_812_; 
lean_del_object(v___x_802_);
lean_dec(v_fst_800_);
lean_del_object(v___x_798_);
lean_dec(v_top_137_);
lean_dec(v_xs_130_);
v_a_805_ = lean_ctor_get(v___x_804_, 0);
v_isSharedCheck_812_ = !lean_is_exclusive(v___x_804_);
if (v_isSharedCheck_812_ == 0)
{
v___x_807_ = v___x_804_;
v_isShared_808_ = v_isSharedCheck_812_;
goto v_resetjp_806_;
}
else
{
lean_inc(v_a_805_);
lean_dec(v___x_804_);
v___x_807_ = lean_box(0);
v_isShared_808_ = v_isSharedCheck_812_;
goto v_resetjp_806_;
}
v_resetjp_806_:
{
lean_object* v___x_810_; 
if (v_isShared_808_ == 0)
{
v___x_810_ = v___x_807_;
goto v_reusejp_809_;
}
else
{
lean_object* v_reuseFailAlloc_811_; 
v_reuseFailAlloc_811_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_811_, 0, v_a_805_);
v___x_810_ = v_reuseFailAlloc_811_;
goto v_reusejp_809_;
}
v_reusejp_809_:
{
return v___x_810_;
}
}
}
else
{
lean_object* v_a_813_; lean_object* v_fst_814_; lean_object* v_snd_815_; lean_object* v___x_817_; uint8_t v_isShared_818_; uint8_t v_isSharedCheck_879_; 
v_a_813_ = lean_ctor_get(v___x_804_, 0);
lean_inc(v_a_813_);
lean_dec_ref_known(v___x_804_, 1);
v_fst_814_ = lean_ctor_get(v_a_813_, 0);
v_snd_815_ = lean_ctor_get(v_a_813_, 1);
v_isSharedCheck_879_ = !lean_is_exclusive(v_a_813_);
if (v_isSharedCheck_879_ == 0)
{
v___x_817_ = v_a_813_;
v_isShared_818_ = v_isSharedCheck_879_;
goto v_resetjp_816_;
}
else
{
lean_inc(v_snd_815_);
lean_inc(v_fst_814_);
lean_dec(v_a_813_);
v___x_817_ = lean_box(0);
v_isShared_818_ = v_isSharedCheck_879_;
goto v_resetjp_816_;
}
v_resetjp_816_:
{
lean_object* v___x_819_; lean_object* v___x_820_; 
v___x_819_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__47));
v___x_820_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_top_137_, v___x_819_, v_snd_815_);
if (lean_obj_tag(v___x_820_) == 0)
{
lean_object* v_a_821_; lean_object* v___x_823_; uint8_t v_isShared_824_; uint8_t v_isSharedCheck_828_; 
lean_del_object(v___x_817_);
lean_dec(v_fst_814_);
lean_del_object(v___x_802_);
lean_dec(v_fst_800_);
lean_del_object(v___x_798_);
lean_dec(v_xs_130_);
v_a_821_ = lean_ctor_get(v___x_820_, 0);
v_isSharedCheck_828_ = !lean_is_exclusive(v___x_820_);
if (v_isSharedCheck_828_ == 0)
{
v___x_823_ = v___x_820_;
v_isShared_824_ = v_isSharedCheck_828_;
goto v_resetjp_822_;
}
else
{
lean_inc(v_a_821_);
lean_dec(v___x_820_);
v___x_823_ = lean_box(0);
v_isShared_824_ = v_isSharedCheck_828_;
goto v_resetjp_822_;
}
v_resetjp_822_:
{
lean_object* v___x_826_; 
if (v_isShared_824_ == 0)
{
v___x_826_ = v___x_823_;
goto v_reusejp_825_;
}
else
{
lean_object* v_reuseFailAlloc_827_; 
v_reuseFailAlloc_827_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_827_, 0, v_a_821_);
v___x_826_ = v_reuseFailAlloc_827_;
goto v_reusejp_825_;
}
v_reusejp_825_:
{
return v___x_826_;
}
}
}
else
{
lean_object* v_a_829_; lean_object* v_fst_830_; lean_object* v_snd_831_; lean_object* v___x_833_; uint8_t v_isShared_834_; uint8_t v_isSharedCheck_878_; 
v_a_829_ = lean_ctor_get(v___x_820_, 0);
lean_inc(v_a_829_);
lean_dec_ref_known(v___x_820_, 1);
v_fst_830_ = lean_ctor_get(v_a_829_, 0);
v_snd_831_ = lean_ctor_get(v_a_829_, 1);
v_isSharedCheck_878_ = !lean_is_exclusive(v_a_829_);
if (v_isSharedCheck_878_ == 0)
{
v___x_833_ = v_a_829_;
v_isShared_834_ = v_isSharedCheck_878_;
goto v_resetjp_832_;
}
else
{
lean_inc(v_snd_831_);
lean_inc(v_fst_830_);
lean_dec(v_a_829_);
v___x_833_ = lean_box(0);
v_isShared_834_ = v_isSharedCheck_878_;
goto v_resetjp_832_;
}
v_resetjp_832_:
{
lean_object* v___x_835_; lean_object* v___x_836_; lean_object* v___x_837_; 
v___x_835_ = lean_unsigned_to_nat(1u);
v___x_836_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__3));
v___x_837_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_130_, v___x_835_, v___x_836_, v_snd_831_);
lean_dec(v_xs_130_);
if (lean_obj_tag(v___x_837_) == 0)
{
lean_object* v_a_838_; lean_object* v___x_840_; uint8_t v_isShared_841_; uint8_t v_isSharedCheck_845_; 
lean_del_object(v___x_833_);
lean_dec(v_fst_830_);
lean_del_object(v___x_817_);
lean_dec(v_fst_814_);
lean_del_object(v___x_802_);
lean_dec(v_fst_800_);
lean_del_object(v___x_798_);
v_a_838_ = lean_ctor_get(v___x_837_, 0);
v_isSharedCheck_845_ = !lean_is_exclusive(v___x_837_);
if (v_isSharedCheck_845_ == 0)
{
v___x_840_ = v___x_837_;
v_isShared_841_ = v_isSharedCheck_845_;
goto v_resetjp_839_;
}
else
{
lean_inc(v_a_838_);
lean_dec(v___x_837_);
v___x_840_ = lean_box(0);
v_isShared_841_ = v_isSharedCheck_845_;
goto v_resetjp_839_;
}
v_resetjp_839_:
{
lean_object* v___x_843_; 
if (v_isShared_841_ == 0)
{
v___x_843_ = v___x_840_;
goto v_reusejp_842_;
}
else
{
lean_object* v_reuseFailAlloc_844_; 
v_reuseFailAlloc_844_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_844_, 0, v_a_838_);
v___x_843_ = v_reuseFailAlloc_844_;
goto v_reusejp_842_;
}
v_reusejp_842_:
{
return v___x_843_;
}
}
}
else
{
lean_object* v_a_846_; lean_object* v_fst_847_; lean_object* v_snd_848_; lean_object* v___x_850_; uint8_t v_isShared_851_; uint8_t v_isSharedCheck_877_; 
v_a_846_ = lean_ctor_get(v___x_837_, 0);
lean_inc(v_a_846_);
lean_dec_ref_known(v___x_837_, 1);
v_fst_847_ = lean_ctor_get(v_a_846_, 0);
v_snd_848_ = lean_ctor_get(v_a_846_, 1);
v_isSharedCheck_877_ = !lean_is_exclusive(v_a_846_);
if (v_isSharedCheck_877_ == 0)
{
v___x_850_ = v_a_846_;
v_isShared_851_ = v_isSharedCheck_877_;
goto v_resetjp_849_;
}
else
{
lean_inc(v_snd_848_);
lean_inc(v_fst_847_);
lean_dec(v_a_846_);
v___x_850_ = lean_box(0);
v_isShared_851_ = v_isSharedCheck_877_;
goto v_resetjp_849_;
}
v_resetjp_849_:
{
lean_object* v___x_852_; lean_object* v___x_853_; lean_object* v___x_855_; 
v___x_852_ = lp_TensorEngine_TensorEngine_Rules_Claims_ROUTE__FORWARD;
v___x_853_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__48));
if (v_isShared_851_ == 0)
{
lean_ctor_set(v___x_850_, 1, v_fst_814_);
lean_ctor_set(v___x_850_, 0, v___x_853_);
v___x_855_ = v___x_850_;
goto v_reusejp_854_;
}
else
{
lean_object* v_reuseFailAlloc_876_; 
v_reuseFailAlloc_876_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_876_, 0, v___x_853_);
lean_ctor_set(v_reuseFailAlloc_876_, 1, v_fst_814_);
v___x_855_ = v_reuseFailAlloc_876_;
goto v_reusejp_854_;
}
v_reusejp_854_:
{
lean_object* v___x_856_; lean_object* v___x_858_; 
v___x_856_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__9));
if (v_isShared_834_ == 0)
{
lean_ctor_set(v___x_833_, 1, v_fst_800_);
lean_ctor_set(v___x_833_, 0, v___x_856_);
v___x_858_ = v___x_833_;
goto v_reusejp_857_;
}
else
{
lean_object* v_reuseFailAlloc_875_; 
v_reuseFailAlloc_875_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_875_, 0, v___x_856_);
lean_ctor_set(v_reuseFailAlloc_875_, 1, v_fst_800_);
v___x_858_ = v_reuseFailAlloc_875_;
goto v_reusejp_857_;
}
v_reusejp_857_:
{
lean_object* v___x_859_; lean_object* v___x_861_; 
v___x_859_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__49));
if (v_isShared_818_ == 0)
{
lean_ctor_set(v___x_817_, 1, v_fst_830_);
lean_ctor_set(v___x_817_, 0, v___x_859_);
v___x_861_ = v___x_817_;
goto v_reusejp_860_;
}
else
{
lean_object* v_reuseFailAlloc_874_; 
v_reuseFailAlloc_874_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_874_, 0, v___x_859_);
lean_ctor_set(v_reuseFailAlloc_874_, 1, v_fst_830_);
v___x_861_ = v_reuseFailAlloc_874_;
goto v_reusejp_860_;
}
v_reusejp_860_:
{
lean_object* v___x_862_; lean_object* v___x_864_; 
v___x_862_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__50));
if (v_isShared_803_ == 0)
{
lean_ctor_set(v___x_802_, 1, v_fst_847_);
lean_ctor_set(v___x_802_, 0, v___x_862_);
v___x_864_ = v___x_802_;
goto v_reusejp_863_;
}
else
{
lean_object* v_reuseFailAlloc_873_; 
v_reuseFailAlloc_873_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_873_, 0, v___x_862_);
lean_ctor_set(v_reuseFailAlloc_873_, 1, v_fst_847_);
v___x_864_ = v_reuseFailAlloc_873_;
goto v_reusejp_863_;
}
v_reusejp_863_:
{
lean_object* v___x_865_; lean_object* v___x_867_; 
v___x_865_ = lean_box(0);
if (v_isShared_799_ == 0)
{
lean_ctor_set_tag(v___x_798_, 1);
lean_ctor_set(v___x_798_, 1, v___x_865_);
lean_ctor_set(v___x_798_, 0, v___x_864_);
v___x_867_ = v___x_798_;
goto v_reusejp_866_;
}
else
{
lean_object* v_reuseFailAlloc_872_; 
v_reuseFailAlloc_872_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_872_, 0, v___x_864_);
lean_ctor_set(v_reuseFailAlloc_872_, 1, v___x_865_);
v___x_867_ = v_reuseFailAlloc_872_;
goto v_reusejp_866_;
}
v_reusejp_866_:
{
lean_object* v___x_868_; lean_object* v___x_869_; lean_object* v___x_870_; lean_object* v___x_871_; 
v___x_868_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_868_, 0, v___x_861_);
lean_ctor_set(v___x_868_, 1, v___x_867_);
v___x_869_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_869_, 0, v___x_858_);
lean_ctor_set(v___x_869_, 1, v___x_868_);
v___x_870_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_870_, 0, v___x_855_);
lean_ctor_set(v___x_870_, 1, v___x_869_);
v___x_871_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_852_, v___x_870_, v_snd_848_);
lean_dec_ref_known(v___x_870_, 2);
return v___x_871_;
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
lean_object* v___x_883_; lean_object* v_a_884_; lean_object* v_snd_885_; lean_object* v___x_886_; lean_object* v___x_887_; 
lean_inc(v_keys_136_);
lean_del_object(v___x_202_);
lean_dec_ref(v_ctx_132_);
lean_dec(v_xs_130_);
lean_dec_ref(v_op_129_);
v___x_883_ = lp_TensorEngine_TensorEngine_Rules_bounded(v_fst_204_, v_snd_205_);
v_a_884_ = lean_ctor_get(v___x_883_, 0);
lean_inc(v_a_884_);
lean_dec_ref(v___x_883_);
v_snd_885_ = lean_ctor_get(v_a_884_, 1);
lean_inc(v_snd_885_);
lean_dec(v_a_884_);
v___x_886_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__51));
v___x_887_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_p_131_, v___x_886_, v_snd_885_);
if (lean_obj_tag(v___x_887_) == 0)
{
lean_object* v_a_888_; lean_object* v___x_890_; uint8_t v_isShared_891_; uint8_t v_isSharedCheck_895_; 
lean_dec(v_keys_136_);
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
lean_object* v_a_896_; lean_object* v_fst_897_; lean_object* v_sigma_898_; 
v_a_896_ = lean_ctor_get(v___x_887_, 0);
lean_inc(v_a_896_);
lean_dec_ref_known(v___x_887_, 1);
v_fst_897_ = lean_ctor_get(v_a_896_, 0);
v_sigma_898_ = lean_ctor_get(v_fst_897_, 0);
if (lean_obj_tag(v_sigma_898_) == 0)
{
lean_object* v_snd_899_; lean_object* v_grown_900_; lean_object* v___x_901_; lean_object* v___x_902_; 
lean_inc(v_fst_897_);
v_snd_899_ = lean_ctor_get(v_a_896_, 1);
lean_inc(v_snd_899_);
lean_dec(v_a_896_);
v_grown_900_ = lean_ctor_get(v_fst_897_, 2);
lean_inc(v_grown_900_);
lean_dec(v_fst_897_);
v___x_901_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__52));
v___x_902_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_grown_900_, v___x_901_, v_snd_899_);
if (lean_obj_tag(v___x_902_) == 0)
{
lean_object* v_a_903_; lean_object* v___x_905_; uint8_t v_isShared_906_; uint8_t v_isSharedCheck_910_; 
lean_dec(v_keys_136_);
v_a_903_ = lean_ctor_get(v___x_902_, 0);
v_isSharedCheck_910_ = !lean_is_exclusive(v___x_902_);
if (v_isSharedCheck_910_ == 0)
{
v___x_905_ = v___x_902_;
v_isShared_906_ = v_isSharedCheck_910_;
goto v_resetjp_904_;
}
else
{
lean_inc(v_a_903_);
lean_dec(v___x_902_);
v___x_905_ = lean_box(0);
v_isShared_906_ = v_isSharedCheck_910_;
goto v_resetjp_904_;
}
v_resetjp_904_:
{
lean_object* v___x_908_; 
if (v_isShared_906_ == 0)
{
v___x_908_ = v___x_905_;
goto v_reusejp_907_;
}
else
{
lean_object* v_reuseFailAlloc_909_; 
v_reuseFailAlloc_909_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_909_, 0, v_a_903_);
v___x_908_ = v_reuseFailAlloc_909_;
goto v_reusejp_907_;
}
v_reusejp_907_:
{
return v___x_908_;
}
}
}
else
{
lean_object* v_a_911_; lean_object* v_fst_912_; lean_object* v_snd_913_; 
v_a_911_ = lean_ctor_get(v___x_902_, 0);
lean_inc(v_a_911_);
lean_dec_ref_known(v___x_902_, 1);
v_fst_912_ = lean_ctor_get(v_a_911_, 0);
lean_inc(v_fst_912_);
v_snd_913_ = lean_ctor_get(v_a_911_, 1);
lean_inc(v_snd_913_);
lean_dec(v_a_911_);
v_____do__lift_149_ = v_fst_912_;
v___y_150_ = v_snd_913_;
goto v___jp_148_;
}
}
else
{
lean_object* v_snd_914_; lean_object* v_val_915_; 
lean_inc_ref(v_sigma_898_);
v_snd_914_ = lean_ctor_get(v_a_896_, 1);
lean_inc(v_snd_914_);
lean_dec(v_a_896_);
v_val_915_ = lean_ctor_get(v_sigma_898_, 0);
lean_inc(v_val_915_);
lean_dec_ref_known(v_sigma_898_, 1);
v_____do__lift_149_ = v_val_915_;
v___y_150_ = v_snd_914_;
goto v___jp_148_;
}
}
}
}
else
{
lean_object* v___x_916_; lean_object* v___x_917_; 
lean_inc(v_kernel_141_);
lean_del_object(v___x_202_);
lean_dec_ref(v_ctx_132_);
lean_dec(v_xs_130_);
lean_dec_ref(v_op_129_);
v___x_916_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__51));
v___x_917_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_p_131_, v___x_916_, v_snd_205_);
if (lean_obj_tag(v___x_917_) == 0)
{
lean_object* v_a_918_; lean_object* v___x_920_; uint8_t v_isShared_921_; uint8_t v_isSharedCheck_925_; 
lean_dec(v_fst_204_);
lean_dec(v_kernel_141_);
v_a_918_ = lean_ctor_get(v___x_917_, 0);
v_isSharedCheck_925_ = !lean_is_exclusive(v___x_917_);
if (v_isSharedCheck_925_ == 0)
{
v___x_920_ = v___x_917_;
v_isShared_921_ = v_isSharedCheck_925_;
goto v_resetjp_919_;
}
else
{
lean_inc(v_a_918_);
lean_dec(v___x_917_);
v___x_920_ = lean_box(0);
v_isShared_921_ = v_isSharedCheck_925_;
goto v_resetjp_919_;
}
v_resetjp_919_:
{
lean_object* v___x_923_; 
if (v_isShared_921_ == 0)
{
v___x_923_ = v___x_920_;
goto v_reusejp_922_;
}
else
{
lean_object* v_reuseFailAlloc_924_; 
v_reuseFailAlloc_924_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_924_, 0, v_a_918_);
v___x_923_ = v_reuseFailAlloc_924_;
goto v_reusejp_922_;
}
v_reusejp_922_:
{
return v___x_923_;
}
}
}
else
{
lean_object* v_a_926_; lean_object* v_fst_927_; lean_object* v_snd_928_; lean_object* v___x_930_; uint8_t v_isShared_931_; uint8_t v_isSharedCheck_1048_; 
v_a_926_ = lean_ctor_get(v___x_917_, 0);
lean_inc(v_a_926_);
lean_dec_ref_known(v___x_917_, 1);
v_fst_927_ = lean_ctor_get(v_a_926_, 0);
v_snd_928_ = lean_ctor_get(v_a_926_, 1);
v_isSharedCheck_1048_ = !lean_is_exclusive(v_a_926_);
if (v_isSharedCheck_1048_ == 0)
{
v___x_930_ = v_a_926_;
v_isShared_931_ = v_isSharedCheck_1048_;
goto v_resetjp_929_;
}
else
{
lean_inc(v_snd_928_);
lean_inc(v_fst_927_);
lean_dec(v_a_926_);
v___x_930_ = lean_box(0);
v_isShared_931_ = v_isSharedCheck_1048_;
goto v_resetjp_929_;
}
v_resetjp_929_:
{
lean_object* v___x_932_; lean_object* v___x_933_; 
v___x_932_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__53));
v___x_933_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_kernel_141_, v___x_932_, v_snd_928_);
if (lean_obj_tag(v___x_933_) == 0)
{
lean_object* v_a_934_; lean_object* v___x_936_; uint8_t v_isShared_937_; uint8_t v_isSharedCheck_941_; 
lean_del_object(v___x_930_);
lean_dec(v_fst_927_);
lean_dec(v_fst_204_);
v_a_934_ = lean_ctor_get(v___x_933_, 0);
v_isSharedCheck_941_ = !lean_is_exclusive(v___x_933_);
if (v_isSharedCheck_941_ == 0)
{
v___x_936_ = v___x_933_;
v_isShared_937_ = v_isSharedCheck_941_;
goto v_resetjp_935_;
}
else
{
lean_inc(v_a_934_);
lean_dec(v___x_933_);
v___x_936_ = lean_box(0);
v_isShared_937_ = v_isSharedCheck_941_;
goto v_resetjp_935_;
}
v_resetjp_935_:
{
lean_object* v___x_939_; 
if (v_isShared_937_ == 0)
{
v___x_939_ = v___x_936_;
goto v_reusejp_938_;
}
else
{
lean_object* v_reuseFailAlloc_940_; 
v_reuseFailAlloc_940_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_940_, 0, v_a_934_);
v___x_939_ = v_reuseFailAlloc_940_;
goto v_reusejp_938_;
}
v_reusejp_938_:
{
return v___x_939_;
}
}
}
else
{
lean_object* v_a_942_; lean_object* v_sigma_943_; 
v_a_942_ = lean_ctor_get(v___x_933_, 0);
lean_inc(v_a_942_);
lean_dec_ref_known(v___x_933_, 1);
v_sigma_943_ = lean_ctor_get(v_fst_927_, 0);
if (lean_obj_tag(v_sigma_943_) == 0)
{
lean_object* v_fst_944_; lean_object* v_snd_945_; lean_object* v___x_947_; uint8_t v_isShared_948_; uint8_t v_isSharedCheck_1005_; 
v_fst_944_ = lean_ctor_get(v_a_942_, 0);
v_snd_945_ = lean_ctor_get(v_a_942_, 1);
v_isSharedCheck_1005_ = !lean_is_exclusive(v_a_942_);
if (v_isSharedCheck_1005_ == 0)
{
v___x_947_ = v_a_942_;
v_isShared_948_ = v_isSharedCheck_1005_;
goto v_resetjp_946_;
}
else
{
lean_inc(v_snd_945_);
lean_inc(v_fst_944_);
lean_dec(v_a_942_);
v___x_947_ = lean_box(0);
v_isShared_948_ = v_isSharedCheck_1005_;
goto v_resetjp_946_;
}
v_resetjp_946_:
{
lean_object* v_grown_949_; lean_object* v___x_950_; lean_object* v___x_951_; 
v_grown_949_ = lean_ctor_get(v_fst_927_, 2);
lean_inc(v_grown_949_);
lean_dec(v_fst_927_);
v___x_950_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__52));
v___x_951_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_grown_949_, v___x_950_, v_snd_945_);
if (lean_obj_tag(v___x_951_) == 0)
{
lean_object* v_a_952_; lean_object* v___x_954_; uint8_t v_isShared_955_; uint8_t v_isSharedCheck_959_; 
lean_del_object(v___x_947_);
lean_dec(v_fst_944_);
lean_del_object(v___x_930_);
lean_dec(v_fst_204_);
v_a_952_ = lean_ctor_get(v___x_951_, 0);
v_isSharedCheck_959_ = !lean_is_exclusive(v___x_951_);
if (v_isSharedCheck_959_ == 0)
{
v___x_954_ = v___x_951_;
v_isShared_955_ = v_isSharedCheck_959_;
goto v_resetjp_953_;
}
else
{
lean_inc(v_a_952_);
lean_dec(v___x_951_);
v___x_954_ = lean_box(0);
v_isShared_955_ = v_isSharedCheck_959_;
goto v_resetjp_953_;
}
v_resetjp_953_:
{
lean_object* v___x_957_; 
if (v_isShared_955_ == 0)
{
v___x_957_ = v___x_954_;
goto v_reusejp_956_;
}
else
{
lean_object* v_reuseFailAlloc_958_; 
v_reuseFailAlloc_958_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_958_, 0, v_a_952_);
v___x_957_ = v_reuseFailAlloc_958_;
goto v_reusejp_956_;
}
v_reusejp_956_:
{
return v___x_957_;
}
}
}
else
{
lean_object* v_a_960_; lean_object* v_fst_961_; lean_object* v_snd_962_; lean_object* v___x_964_; uint8_t v_isShared_965_; uint8_t v_isSharedCheck_1004_; 
v_a_960_ = lean_ctor_get(v___x_951_, 0);
lean_inc(v_a_960_);
lean_dec_ref_known(v___x_951_, 1);
v_fst_961_ = lean_ctor_get(v_a_960_, 0);
v_snd_962_ = lean_ctor_get(v_a_960_, 1);
v_isSharedCheck_1004_ = !lean_is_exclusive(v_a_960_);
if (v_isSharedCheck_1004_ == 0)
{
v___x_964_ = v_a_960_;
v_isShared_965_ = v_isSharedCheck_1004_;
goto v_resetjp_963_;
}
else
{
lean_inc(v_snd_962_);
lean_inc(v_fst_961_);
lean_dec(v_a_960_);
v___x_964_ = lean_box(0);
v_isShared_965_ = v_isSharedCheck_1004_;
goto v_resetjp_963_;
}
v_resetjp_963_:
{
lean_object* v___x_966_; lean_object* v___x_967_; lean_object* v___x_969_; 
v___x_966_ = lp_TensorEngine_TensorEngine_Rules_Claims_SHORTCONV__WINDOW;
v___x_967_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__54));
if (v_isShared_965_ == 0)
{
lean_ctor_set(v___x_964_, 1, v_fst_961_);
lean_ctor_set(v___x_964_, 0, v___x_967_);
v___x_969_ = v___x_964_;
goto v_reusejp_968_;
}
else
{
lean_object* v_reuseFailAlloc_1003_; 
v_reuseFailAlloc_1003_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1003_, 0, v___x_967_);
lean_ctor_set(v_reuseFailAlloc_1003_, 1, v_fst_961_);
v___x_969_ = v_reuseFailAlloc_1003_;
goto v_reusejp_968_;
}
v_reusejp_968_:
{
lean_object* v___x_970_; lean_object* v___x_972_; 
v___x_970_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__55));
if (v_isShared_948_ == 0)
{
lean_ctor_set(v___x_947_, 1, v_fst_944_);
lean_ctor_set(v___x_947_, 0, v___x_970_);
v___x_972_ = v___x_947_;
goto v_reusejp_971_;
}
else
{
lean_object* v_reuseFailAlloc_1002_; 
v_reuseFailAlloc_1002_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1002_, 0, v___x_970_);
lean_ctor_set(v_reuseFailAlloc_1002_, 1, v_fst_944_);
v___x_972_ = v_reuseFailAlloc_1002_;
goto v_reusejp_971_;
}
v_reusejp_971_:
{
lean_object* v___x_973_; lean_object* v___x_975_; 
v___x_973_ = ((lean_object*)(lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_forwardPrim_spec__0___closed__0));
if (v_isShared_931_ == 0)
{
lean_ctor_set(v___x_930_, 1, v_fst_204_);
lean_ctor_set(v___x_930_, 0, v___x_973_);
v___x_975_ = v___x_930_;
goto v_reusejp_974_;
}
else
{
lean_object* v_reuseFailAlloc_1001_; 
v_reuseFailAlloc_1001_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1001_, 0, v___x_973_);
lean_ctor_set(v_reuseFailAlloc_1001_, 1, v_fst_204_);
v___x_975_ = v_reuseFailAlloc_1001_;
goto v_reusejp_974_;
}
v_reusejp_974_:
{
lean_object* v___x_976_; lean_object* v___x_977_; lean_object* v___x_978_; lean_object* v___x_979_; lean_object* v___x_980_; 
v___x_976_ = lean_box(0);
v___x_977_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_977_, 0, v___x_975_);
lean_ctor_set(v___x_977_, 1, v___x_976_);
v___x_978_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_978_, 0, v___x_972_);
lean_ctor_set(v___x_978_, 1, v___x_977_);
v___x_979_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_979_, 0, v___x_969_);
lean_ctor_set(v___x_979_, 1, v___x_978_);
v___x_980_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_966_, v___x_979_, v_snd_962_);
lean_dec_ref_known(v___x_979_, 2);
if (lean_obj_tag(v___x_980_) == 0)
{
return v___x_980_;
}
else
{
lean_object* v_a_981_; lean_object* v___x_983_; uint8_t v_isShared_984_; uint8_t v_isSharedCheck_1000_; 
v_a_981_ = lean_ctor_get(v___x_980_, 0);
v_isSharedCheck_1000_ = !lean_is_exclusive(v___x_980_);
if (v_isSharedCheck_1000_ == 0)
{
v___x_983_ = v___x_980_;
v_isShared_984_ = v_isSharedCheck_1000_;
goto v_resetjp_982_;
}
else
{
lean_inc(v_a_981_);
lean_dec(v___x_980_);
v___x_983_ = lean_box(0);
v_isShared_984_ = v_isSharedCheck_1000_;
goto v_resetjp_982_;
}
v_resetjp_982_:
{
lean_object* v_fst_985_; lean_object* v_snd_986_; lean_object* v___x_988_; uint8_t v_isShared_989_; uint8_t v_isSharedCheck_999_; 
v_fst_985_ = lean_ctor_get(v_a_981_, 0);
v_snd_986_ = lean_ctor_get(v_a_981_, 1);
v_isSharedCheck_999_ = !lean_is_exclusive(v_a_981_);
if (v_isSharedCheck_999_ == 0)
{
v___x_988_ = v_a_981_;
v_isShared_989_ = v_isSharedCheck_999_;
goto v_resetjp_987_;
}
else
{
lean_inc(v_snd_986_);
lean_inc(v_fst_985_);
lean_dec(v_a_981_);
v___x_988_ = lean_box(0);
v_isShared_989_ = v_isSharedCheck_999_;
goto v_resetjp_987_;
}
v_resetjp_987_:
{
lean_object* v___x_990_; lean_object* v___x_991_; lean_object* v___x_992_; lean_object* v___x_994_; 
v___x_990_ = lean_unsigned_to_nat(1u);
v___x_991_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__56));
lean_inc(v_fst_985_);
v___x_992_ = l___private_Init_Data_List_Impl_0__List_takeTR_go___redArg(v_fst_985_, v_fst_985_, v___x_990_, v___x_991_);
lean_dec(v_fst_985_);
if (v_isShared_989_ == 0)
{
lean_ctor_set(v___x_988_, 0, v___x_992_);
v___x_994_ = v___x_988_;
goto v_reusejp_993_;
}
else
{
lean_object* v_reuseFailAlloc_998_; 
v_reuseFailAlloc_998_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_998_, 0, v___x_992_);
lean_ctor_set(v_reuseFailAlloc_998_, 1, v_snd_986_);
v___x_994_ = v_reuseFailAlloc_998_;
goto v_reusejp_993_;
}
v_reusejp_993_:
{
lean_object* v___x_996_; 
if (v_isShared_984_ == 0)
{
lean_ctor_set(v___x_983_, 0, v___x_994_);
v___x_996_ = v___x_983_;
goto v_reusejp_995_;
}
else
{
lean_object* v_reuseFailAlloc_997_; 
v_reuseFailAlloc_997_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_997_, 0, v___x_994_);
v___x_996_ = v_reuseFailAlloc_997_;
goto v_reusejp_995_;
}
v_reusejp_995_:
{
return v___x_996_;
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
lean_object* v_fst_1006_; lean_object* v_snd_1007_; lean_object* v___x_1009_; uint8_t v_isShared_1010_; uint8_t v_isSharedCheck_1047_; 
lean_inc_ref(v_sigma_943_);
lean_dec(v_fst_927_);
v_fst_1006_ = lean_ctor_get(v_a_942_, 0);
v_snd_1007_ = lean_ctor_get(v_a_942_, 1);
v_isSharedCheck_1047_ = !lean_is_exclusive(v_a_942_);
if (v_isSharedCheck_1047_ == 0)
{
v___x_1009_ = v_a_942_;
v_isShared_1010_ = v_isSharedCheck_1047_;
goto v_resetjp_1008_;
}
else
{
lean_inc(v_snd_1007_);
lean_inc(v_fst_1006_);
lean_dec(v_a_942_);
v___x_1009_ = lean_box(0);
v_isShared_1010_ = v_isSharedCheck_1047_;
goto v_resetjp_1008_;
}
v_resetjp_1008_:
{
lean_object* v_val_1011_; lean_object* v___x_1012_; lean_object* v___x_1013_; lean_object* v___x_1015_; 
v_val_1011_ = lean_ctor_get(v_sigma_943_, 0);
lean_inc(v_val_1011_);
lean_dec_ref_known(v_sigma_943_, 1);
v___x_1012_ = lp_TensorEngine_TensorEngine_Rules_Claims_SHORTCONV__WINDOW;
v___x_1013_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__54));
if (v_isShared_1010_ == 0)
{
lean_ctor_set(v___x_1009_, 1, v_val_1011_);
lean_ctor_set(v___x_1009_, 0, v___x_1013_);
v___x_1015_ = v___x_1009_;
goto v_reusejp_1014_;
}
else
{
lean_object* v_reuseFailAlloc_1046_; 
v_reuseFailAlloc_1046_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1046_, 0, v___x_1013_);
lean_ctor_set(v_reuseFailAlloc_1046_, 1, v_val_1011_);
v___x_1015_ = v_reuseFailAlloc_1046_;
goto v_reusejp_1014_;
}
v_reusejp_1014_:
{
lean_object* v___x_1016_; lean_object* v___x_1018_; 
v___x_1016_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__55));
if (v_isShared_931_ == 0)
{
lean_ctor_set(v___x_930_, 1, v_fst_1006_);
lean_ctor_set(v___x_930_, 0, v___x_1016_);
v___x_1018_ = v___x_930_;
goto v_reusejp_1017_;
}
else
{
lean_object* v_reuseFailAlloc_1045_; 
v_reuseFailAlloc_1045_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1045_, 0, v___x_1016_);
lean_ctor_set(v_reuseFailAlloc_1045_, 1, v_fst_1006_);
v___x_1018_ = v_reuseFailAlloc_1045_;
goto v_reusejp_1017_;
}
v_reusejp_1017_:
{
lean_object* v___x_1019_; lean_object* v___x_1020_; lean_object* v___x_1021_; lean_object* v___x_1022_; lean_object* v___x_1023_; lean_object* v___x_1024_; lean_object* v___x_1025_; 
v___x_1019_ = ((lean_object*)(lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_forwardPrim_spec__0___closed__0));
v___x_1020_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1020_, 0, v___x_1019_);
lean_ctor_set(v___x_1020_, 1, v_fst_204_);
v___x_1021_ = lean_box(0);
v___x_1022_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1022_, 0, v___x_1020_);
lean_ctor_set(v___x_1022_, 1, v___x_1021_);
v___x_1023_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1023_, 0, v___x_1018_);
lean_ctor_set(v___x_1023_, 1, v___x_1022_);
v___x_1024_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1024_, 0, v___x_1015_);
lean_ctor_set(v___x_1024_, 1, v___x_1023_);
v___x_1025_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_1012_, v___x_1024_, v_snd_1007_);
lean_dec_ref_known(v___x_1024_, 2);
if (lean_obj_tag(v___x_1025_) == 0)
{
return v___x_1025_;
}
else
{
lean_object* v_a_1026_; lean_object* v___x_1028_; uint8_t v_isShared_1029_; uint8_t v_isSharedCheck_1044_; 
v_a_1026_ = lean_ctor_get(v___x_1025_, 0);
v_isSharedCheck_1044_ = !lean_is_exclusive(v___x_1025_);
if (v_isSharedCheck_1044_ == 0)
{
v___x_1028_ = v___x_1025_;
v_isShared_1029_ = v_isSharedCheck_1044_;
goto v_resetjp_1027_;
}
else
{
lean_inc(v_a_1026_);
lean_dec(v___x_1025_);
v___x_1028_ = lean_box(0);
v_isShared_1029_ = v_isSharedCheck_1044_;
goto v_resetjp_1027_;
}
v_resetjp_1027_:
{
lean_object* v_fst_1030_; lean_object* v_snd_1031_; lean_object* v___x_1033_; uint8_t v_isShared_1034_; uint8_t v_isSharedCheck_1043_; 
v_fst_1030_ = lean_ctor_get(v_a_1026_, 0);
v_snd_1031_ = lean_ctor_get(v_a_1026_, 1);
v_isSharedCheck_1043_ = !lean_is_exclusive(v_a_1026_);
if (v_isSharedCheck_1043_ == 0)
{
v___x_1033_ = v_a_1026_;
v_isShared_1034_ = v_isSharedCheck_1043_;
goto v_resetjp_1032_;
}
else
{
lean_inc(v_snd_1031_);
lean_inc(v_fst_1030_);
lean_dec(v_a_1026_);
v___x_1033_ = lean_box(0);
v_isShared_1034_ = v_isSharedCheck_1043_;
goto v_resetjp_1032_;
}
v_resetjp_1032_:
{
lean_object* v___x_1035_; lean_object* v___x_1036_; lean_object* v___x_1038_; 
v___x_1035_ = lean_unsigned_to_nat(1u);
v___x_1036_ = l_List_drop___redArg(v___x_1035_, v_fst_1030_);
lean_dec(v_fst_1030_);
if (v_isShared_1034_ == 0)
{
lean_ctor_set(v___x_1033_, 0, v___x_1036_);
v___x_1038_ = v___x_1033_;
goto v_reusejp_1037_;
}
else
{
lean_object* v_reuseFailAlloc_1042_; 
v_reuseFailAlloc_1042_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1042_, 0, v___x_1036_);
lean_ctor_set(v_reuseFailAlloc_1042_, 1, v_snd_1031_);
v___x_1038_ = v_reuseFailAlloc_1042_;
goto v_reusejp_1037_;
}
v_reusejp_1037_:
{
lean_object* v___x_1040_; 
if (v_isShared_1029_ == 0)
{
lean_ctor_set(v___x_1028_, 0, v___x_1038_);
v___x_1040_ = v___x_1028_;
goto v_reusejp_1039_;
}
else
{
lean_object* v_reuseFailAlloc_1041_; 
v_reuseFailAlloc_1041_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1041_, 0, v___x_1038_);
v___x_1040_ = v_reuseFailAlloc_1041_;
goto v_reusejp_1039_;
}
v_reusejp_1039_:
{
return v___x_1040_;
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
lean_object* v_assumptions_1049_; uint8_t v___x_1050_; 
lean_inc(v_over_135_);
lean_del_object(v___x_202_);
lean_dec(v_p_131_);
v_assumptions_1049_ = lean_ctor_get(v_ctx_132_, 0);
v___x_1050_ = lp_TensorEngine_TensorEngine_Rules_initCoherent(v_op_129_, v_assumptions_1049_);
lean_dec_ref(v_op_129_);
if (v___x_1050_ == 0)
{
lean_object* v___x_1051_; 
v___x_1051_ = lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__ORTHOGONAL;
v___y_287_ = v___x_1051_;
goto v___jp_286_;
}
else
{
lean_object* v___x_1052_; 
v___x_1052_ = lp_TensorEngine_TensorEngine_Rules_Claims_WEIGHTED__SUM__COHERENT;
v___y_287_ = v___x_1052_;
goto v___jp_286_;
}
}
}
else
{
lean_object* v___x_1053_; lean_object* v___x_1054_; 
lean_inc(v_outputSize_143_);
lean_inc(v_depth_139_);
lean_del_object(v___x_202_);
lean_dec_ref(v_ctx_132_);
lean_dec_ref(v_op_129_);
v___x_1053_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__57));
v___x_1054_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_depth_139_, v___x_1053_, v_snd_205_);
if (lean_obj_tag(v___x_1054_) == 0)
{
lean_object* v_a_1055_; lean_object* v___x_1057_; uint8_t v_isShared_1058_; uint8_t v_isSharedCheck_1062_; 
lean_dec(v_fst_204_);
lean_dec(v_outputSize_143_);
lean_dec(v_p_131_);
lean_dec(v_xs_130_);
v_a_1055_ = lean_ctor_get(v___x_1054_, 0);
v_isSharedCheck_1062_ = !lean_is_exclusive(v___x_1054_);
if (v_isSharedCheck_1062_ == 0)
{
v___x_1057_ = v___x_1054_;
v_isShared_1058_ = v_isSharedCheck_1062_;
goto v_resetjp_1056_;
}
else
{
lean_inc(v_a_1055_);
lean_dec(v___x_1054_);
v___x_1057_ = lean_box(0);
v_isShared_1058_ = v_isSharedCheck_1062_;
goto v_resetjp_1056_;
}
v_resetjp_1056_:
{
lean_object* v___x_1060_; 
if (v_isShared_1058_ == 0)
{
v___x_1060_ = v___x_1057_;
goto v_reusejp_1059_;
}
else
{
lean_object* v_reuseFailAlloc_1061_; 
v_reuseFailAlloc_1061_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1061_, 0, v_a_1055_);
v___x_1060_ = v_reuseFailAlloc_1061_;
goto v_reusejp_1059_;
}
v_reusejp_1059_:
{
return v___x_1060_;
}
}
}
else
{
lean_object* v_a_1063_; lean_object* v_fst_1064_; lean_object* v_snd_1065_; lean_object* v___x_1067_; uint8_t v_isShared_1068_; uint8_t v_isSharedCheck_1144_; 
v_a_1063_ = lean_ctor_get(v___x_1054_, 0);
lean_inc(v_a_1063_);
lean_dec_ref_known(v___x_1054_, 1);
v_fst_1064_ = lean_ctor_get(v_a_1063_, 0);
v_snd_1065_ = lean_ctor_get(v_a_1063_, 1);
v_isSharedCheck_1144_ = !lean_is_exclusive(v_a_1063_);
if (v_isSharedCheck_1144_ == 0)
{
v___x_1067_ = v_a_1063_;
v_isShared_1068_ = v_isSharedCheck_1144_;
goto v_resetjp_1066_;
}
else
{
lean_inc(v_snd_1065_);
lean_inc(v_fst_1064_);
lean_dec(v_a_1063_);
v___x_1067_ = lean_box(0);
v_isShared_1068_ = v_isSharedCheck_1144_;
goto v_resetjp_1066_;
}
v_resetjp_1066_:
{
lean_object* v___x_1069_; lean_object* v___x_1070_; 
v___x_1069_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__51));
v___x_1070_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_p_131_, v___x_1069_, v_snd_1065_);
if (lean_obj_tag(v___x_1070_) == 0)
{
lean_object* v_a_1071_; lean_object* v___x_1073_; uint8_t v_isShared_1074_; uint8_t v_isSharedCheck_1078_; 
lean_del_object(v___x_1067_);
lean_dec(v_fst_1064_);
lean_dec(v_fst_204_);
lean_dec(v_outputSize_143_);
lean_dec(v_xs_130_);
v_a_1071_ = lean_ctor_get(v___x_1070_, 0);
v_isSharedCheck_1078_ = !lean_is_exclusive(v___x_1070_);
if (v_isSharedCheck_1078_ == 0)
{
v___x_1073_ = v___x_1070_;
v_isShared_1074_ = v_isSharedCheck_1078_;
goto v_resetjp_1072_;
}
else
{
lean_inc(v_a_1071_);
lean_dec(v___x_1070_);
v___x_1073_ = lean_box(0);
v_isShared_1074_ = v_isSharedCheck_1078_;
goto v_resetjp_1072_;
}
v_resetjp_1072_:
{
lean_object* v___x_1076_; 
if (v_isShared_1074_ == 0)
{
v___x_1076_ = v___x_1073_;
goto v_reusejp_1075_;
}
else
{
lean_object* v_reuseFailAlloc_1077_; 
v_reuseFailAlloc_1077_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1077_, 0, v_a_1071_);
v___x_1076_ = v_reuseFailAlloc_1077_;
goto v_reusejp_1075_;
}
v_reusejp_1075_:
{
return v___x_1076_;
}
}
}
else
{
lean_object* v_a_1079_; lean_object* v_fst_1080_; lean_object* v_sigma_1081_; 
v_a_1079_ = lean_ctor_get(v___x_1070_, 0);
lean_inc(v_a_1079_);
lean_dec_ref_known(v___x_1070_, 1);
v_fst_1080_ = lean_ctor_get(v_a_1079_, 0);
v_sigma_1081_ = lean_ctor_get(v_fst_1080_, 0);
if (lean_obj_tag(v_sigma_1081_) == 0)
{
lean_object* v_snd_1082_; lean_object* v___x_1084_; uint8_t v_isShared_1085_; uint8_t v_isSharedCheck_1106_; 
lean_dec(v_outputSize_143_);
v_snd_1082_ = lean_ctor_get(v_a_1079_, 1);
v_isSharedCheck_1106_ = !lean_is_exclusive(v_a_1079_);
if (v_isSharedCheck_1106_ == 0)
{
lean_object* v_unused_1107_; 
v_unused_1107_ = lean_ctor_get(v_a_1079_, 0);
lean_dec(v_unused_1107_);
v___x_1084_ = v_a_1079_;
v_isShared_1085_ = v_isSharedCheck_1106_;
goto v_resetjp_1083_;
}
else
{
lean_inc(v_snd_1082_);
lean_dec(v_a_1079_);
v___x_1084_ = lean_box(0);
v_isShared_1085_ = v_isSharedCheck_1106_;
goto v_resetjp_1083_;
}
v_resetjp_1083_:
{
lean_object* v___x_1086_; lean_object* v___x_1087_; lean_object* v___x_1088_; lean_object* v___x_1090_; 
v___x_1086_ = lp_TensorEngine_TensorEngine_Rules_Claims_DEPTHMIX__MEAN;
v___x_1087_ = ((lean_object*)(lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_forwardPrim_spec__0___closed__0));
v___x_1088_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1088_, 0, v_fst_204_);
if (v_isShared_1085_ == 0)
{
lean_ctor_set(v___x_1084_, 1, v___x_1088_);
lean_ctor_set(v___x_1084_, 0, v___x_1087_);
v___x_1090_ = v___x_1084_;
goto v_reusejp_1089_;
}
else
{
lean_object* v_reuseFailAlloc_1105_; 
v_reuseFailAlloc_1105_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1105_, 0, v___x_1087_);
lean_ctor_set(v_reuseFailAlloc_1105_, 1, v___x_1088_);
v___x_1090_ = v_reuseFailAlloc_1105_;
goto v_reusejp_1089_;
}
v_reusejp_1089_:
{
lean_object* v___x_1091_; lean_object* v___x_1092_; lean_object* v___x_1094_; 
v___x_1091_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__58));
v___x_1092_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1092_, 0, v_fst_1064_);
if (v_isShared_1068_ == 0)
{
lean_ctor_set(v___x_1067_, 1, v___x_1092_);
lean_ctor_set(v___x_1067_, 0, v___x_1091_);
v___x_1094_ = v___x_1067_;
goto v_reusejp_1093_;
}
else
{
lean_object* v_reuseFailAlloc_1104_; 
v_reuseFailAlloc_1104_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1104_, 0, v___x_1091_);
lean_ctor_set(v_reuseFailAlloc_1104_, 1, v___x_1092_);
v___x_1094_ = v_reuseFailAlloc_1104_;
goto v_reusejp_1093_;
}
v_reusejp_1093_:
{
lean_object* v___x_1095_; lean_object* v___x_1096_; lean_object* v___x_1097_; lean_object* v___x_1098_; lean_object* v___x_1099_; lean_object* v___x_1100_; lean_object* v___x_1101_; lean_object* v___x_1102_; lean_object* v___x_1103_; 
v___x_1095_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__59));
v___x_1096_ = lean_unsigned_to_nat(1u);
v___x_1097_ = l_List_get_x3fInternal___redArg(v_xs_130_, v___x_1096_);
lean_dec(v_xs_130_);
v___x_1098_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1098_, 0, v___x_1095_);
lean_ctor_set(v___x_1098_, 1, v___x_1097_);
v___x_1099_ = lean_box(0);
v___x_1100_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1100_, 0, v___x_1098_);
lean_ctor_set(v___x_1100_, 1, v___x_1099_);
v___x_1101_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1101_, 0, v___x_1094_);
lean_ctor_set(v___x_1101_, 1, v___x_1100_);
v___x_1102_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1102_, 0, v___x_1090_);
lean_ctor_set(v___x_1102_, 1, v___x_1101_);
v___x_1103_ = lp_TensorEngine_TensorEngine_Rules_Claim_present(v___x_1086_, v___x_1102_, v_snd_1082_);
return v___x_1103_;
}
}
}
}
else
{
lean_object* v_snd_1108_; lean_object* v_val_1109_; lean_object* v___x_1110_; lean_object* v___x_1111_; lean_object* v___x_1112_; lean_object* v___x_1113_; lean_object* v_a_1114_; lean_object* v_snd_1115_; lean_object* v___x_1116_; 
lean_inc_ref(v_sigma_1081_);
lean_del_object(v___x_1067_);
lean_dec(v_fst_1064_);
lean_dec(v_fst_204_);
v_snd_1108_ = lean_ctor_get(v_a_1079_, 1);
lean_inc(v_snd_1108_);
lean_dec(v_a_1079_);
v_val_1109_ = lean_ctor_get(v_sigma_1081_, 0);
lean_inc(v_val_1109_);
lean_dec_ref_known(v_sigma_1081_, 1);
v___x_1110_ = lp_TensorEngine_TensorEngine_Rules_initGain(v_outputSize_143_);
v___x_1111_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_val_1109_, v___x_1110_);
v___x_1112_ = lean_box(0);
v___x_1113_ = lp_TensorEngine_TensorEngine_Rules_requireLe(v___x_1111_, v___x_1112_, v_snd_1108_);
v_a_1114_ = lean_ctor_get(v___x_1113_, 0);
lean_inc(v_a_1114_);
lean_dec_ref(v___x_1113_);
v_snd_1115_ = lean_ctor_get(v_a_1114_, 1);
lean_inc(v_snd_1115_);
lean_dec(v_a_1114_);
v___x_1116_ = lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_forwardPrim_spec__0(v_xs_130_, v___x_1112_, v_snd_1115_);
if (lean_obj_tag(v___x_1116_) == 0)
{
lean_object* v_a_1117_; lean_object* v___x_1119_; uint8_t v_isShared_1120_; uint8_t v_isSharedCheck_1124_; 
v_a_1117_ = lean_ctor_get(v___x_1116_, 0);
v_isSharedCheck_1124_ = !lean_is_exclusive(v___x_1116_);
if (v_isSharedCheck_1124_ == 0)
{
v___x_1119_ = v___x_1116_;
v_isShared_1120_ = v_isSharedCheck_1124_;
goto v_resetjp_1118_;
}
else
{
lean_inc(v_a_1117_);
lean_dec(v___x_1116_);
v___x_1119_ = lean_box(0);
v_isShared_1120_ = v_isSharedCheck_1124_;
goto v_resetjp_1118_;
}
v_resetjp_1118_:
{
lean_object* v___x_1122_; 
if (v_isShared_1120_ == 0)
{
v___x_1122_ = v___x_1119_;
goto v_reusejp_1121_;
}
else
{
lean_object* v_reuseFailAlloc_1123_; 
v_reuseFailAlloc_1123_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1123_, 0, v_a_1117_);
v___x_1122_ = v_reuseFailAlloc_1123_;
goto v_reusejp_1121_;
}
v_reusejp_1121_:
{
return v___x_1122_;
}
}
}
else
{
lean_object* v_a_1125_; lean_object* v___x_1127_; uint8_t v_isShared_1128_; uint8_t v_isSharedCheck_1143_; 
v_a_1125_ = lean_ctor_get(v___x_1116_, 0);
v_isSharedCheck_1143_ = !lean_is_exclusive(v___x_1116_);
if (v_isSharedCheck_1143_ == 0)
{
v___x_1127_ = v___x_1116_;
v_isShared_1128_ = v_isSharedCheck_1143_;
goto v_resetjp_1126_;
}
else
{
lean_inc(v_a_1125_);
lean_dec(v___x_1116_);
v___x_1127_ = lean_box(0);
v_isShared_1128_ = v_isSharedCheck_1143_;
goto v_resetjp_1126_;
}
v_resetjp_1126_:
{
lean_object* v_fst_1129_; lean_object* v_snd_1130_; lean_object* v___x_1132_; uint8_t v_isShared_1133_; uint8_t v_isSharedCheck_1142_; 
v_fst_1129_ = lean_ctor_get(v_a_1125_, 0);
v_snd_1130_ = lean_ctor_get(v_a_1125_, 1);
v_isSharedCheck_1142_ = !lean_is_exclusive(v_a_1125_);
if (v_isSharedCheck_1142_ == 0)
{
v___x_1132_ = v_a_1125_;
v_isShared_1133_ = v_isSharedCheck_1142_;
goto v_resetjp_1131_;
}
else
{
lean_inc(v_snd_1130_);
lean_inc(v_fst_1129_);
lean_dec(v_a_1125_);
v___x_1132_ = lean_box(0);
v_isShared_1133_ = v_isSharedCheck_1142_;
goto v_resetjp_1131_;
}
v_resetjp_1131_:
{
lean_object* v___x_1134_; lean_object* v___x_1135_; lean_object* v___x_1137_; 
v___x_1134_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__56));
v___x_1135_ = lp_TensorEngine___private_Init_Data_List_Impl_0__List_flatMapTR_go___at___00TensorEngine_Rules_concat_spec__2(v_fst_1129_, v___x_1134_);
if (v_isShared_1133_ == 0)
{
lean_ctor_set(v___x_1132_, 0, v___x_1135_);
v___x_1137_ = v___x_1132_;
goto v_reusejp_1136_;
}
else
{
lean_object* v_reuseFailAlloc_1141_; 
v_reuseFailAlloc_1141_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1141_, 0, v___x_1135_);
lean_ctor_set(v_reuseFailAlloc_1141_, 1, v_snd_1130_);
v___x_1137_ = v_reuseFailAlloc_1141_;
goto v_reusejp_1136_;
}
v_reusejp_1136_:
{
lean_object* v___x_1139_; 
if (v_isShared_1128_ == 0)
{
lean_ctor_set(v___x_1127_, 0, v___x_1137_);
v___x_1139_ = v___x_1127_;
goto v_reusejp_1138_;
}
else
{
lean_object* v_reuseFailAlloc_1140_; 
v_reuseFailAlloc_1140_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1140_, 0, v___x_1137_);
v___x_1139_ = v_reuseFailAlloc_1140_;
goto v_reusejp_1138_;
}
v_reusejp_1138_:
{
return v___x_1139_;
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
lean_object* v___x_1145_; lean_object* v___x_1146_; lean_object* v___x_1147_; 
lean_del_object(v___x_202_);
lean_dec_ref(v_ctx_132_);
lean_dec(v_p_131_);
lean_dec_ref(v_op_129_);
v___x_1145_ = lean_unsigned_to_nat(1u);
v___x_1146_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__3));
v___x_1147_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_130_, v___x_1145_, v___x_1146_, v_snd_205_);
lean_dec(v_xs_130_);
if (lean_obj_tag(v___x_1147_) == 0)
{
lean_object* v_a_1148_; lean_object* v___x_1150_; uint8_t v_isShared_1151_; uint8_t v_isSharedCheck_1155_; 
lean_dec(v_fst_204_);
v_a_1148_ = lean_ctor_get(v___x_1147_, 0);
v_isSharedCheck_1155_ = !lean_is_exclusive(v___x_1147_);
if (v_isSharedCheck_1155_ == 0)
{
v___x_1150_ = v___x_1147_;
v_isShared_1151_ = v_isSharedCheck_1155_;
goto v_resetjp_1149_;
}
else
{
lean_inc(v_a_1148_);
lean_dec(v___x_1147_);
v___x_1150_ = lean_box(0);
v_isShared_1151_ = v_isSharedCheck_1155_;
goto v_resetjp_1149_;
}
v_resetjp_1149_:
{
lean_object* v___x_1153_; 
if (v_isShared_1151_ == 0)
{
v___x_1153_ = v___x_1150_;
goto v_reusejp_1152_;
}
else
{
lean_object* v_reuseFailAlloc_1154_; 
v_reuseFailAlloc_1154_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1154_, 0, v_a_1148_);
v___x_1153_ = v_reuseFailAlloc_1154_;
goto v_reusejp_1152_;
}
v_reusejp_1152_:
{
return v___x_1153_;
}
}
}
else
{
lean_object* v_a_1156_; lean_object* v_fst_1157_; lean_object* v_snd_1158_; lean_object* v___x_1160_; uint8_t v_isShared_1161_; uint8_t v_isSharedCheck_1185_; 
v_a_1156_ = lean_ctor_get(v___x_1147_, 0);
lean_inc(v_a_1156_);
lean_dec_ref_known(v___x_1147_, 1);
v_fst_1157_ = lean_ctor_get(v_a_1156_, 0);
v_snd_1158_ = lean_ctor_get(v_a_1156_, 1);
v_isSharedCheck_1185_ = !lean_is_exclusive(v_a_1156_);
if (v_isSharedCheck_1185_ == 0)
{
v___x_1160_ = v_a_1156_;
v_isShared_1161_ = v_isSharedCheck_1185_;
goto v_resetjp_1159_;
}
else
{
lean_inc(v_snd_1158_);
lean_inc(v_fst_1157_);
lean_dec(v_a_1156_);
v___x_1160_ = lean_box(0);
v_isShared_1161_ = v_isSharedCheck_1185_;
goto v_resetjp_1159_;
}
v_resetjp_1159_:
{
lean_object* v___x_1162_; lean_object* v___x_1163_; lean_object* v___x_1164_; lean_object* v_a_1165_; lean_object* v___x_1167_; uint8_t v_isShared_1168_; uint8_t v_isSharedCheck_1184_; 
lean_inc(v_fst_204_);
v___x_1162_ = lp_TensorEngine_TensorEngine_Rules_Exp_sub(v_fst_1157_, v_fst_204_);
v___x_1163_ = lean_box(0);
v___x_1164_ = lp_TensorEngine_TensorEngine_Rules_requireLe(v___x_1162_, v___x_1163_, v_snd_1158_);
v_a_1165_ = lean_ctor_get(v___x_1164_, 0);
v_isSharedCheck_1184_ = !lean_is_exclusive(v___x_1164_);
if (v_isSharedCheck_1184_ == 0)
{
v___x_1167_ = v___x_1164_;
v_isShared_1168_ = v_isSharedCheck_1184_;
goto v_resetjp_1166_;
}
else
{
lean_inc(v_a_1165_);
lean_dec(v___x_1164_);
v___x_1167_ = lean_box(0);
v_isShared_1168_ = v_isSharedCheck_1184_;
goto v_resetjp_1166_;
}
v_resetjp_1166_:
{
lean_object* v_snd_1169_; lean_object* v___x_1171_; uint8_t v_isShared_1172_; uint8_t v_isSharedCheck_1182_; 
v_snd_1169_ = lean_ctor_get(v_a_1165_, 1);
v_isSharedCheck_1182_ = !lean_is_exclusive(v_a_1165_);
if (v_isSharedCheck_1182_ == 0)
{
lean_object* v_unused_1183_; 
v_unused_1183_ = lean_ctor_get(v_a_1165_, 0);
lean_dec(v_unused_1183_);
v___x_1171_ = v_a_1165_;
v_isShared_1172_ = v_isSharedCheck_1182_;
goto v_resetjp_1170_;
}
else
{
lean_inc(v_snd_1169_);
lean_dec(v_a_1165_);
v___x_1171_ = lean_box(0);
v_isShared_1172_ = v_isSharedCheck_1182_;
goto v_resetjp_1170_;
}
v_resetjp_1170_:
{
lean_object* v___x_1174_; 
if (v_isShared_1161_ == 0)
{
lean_ctor_set_tag(v___x_1160_, 1);
lean_ctor_set(v___x_1160_, 1, v___x_1163_);
lean_ctor_set(v___x_1160_, 0, v_fst_204_);
v___x_1174_ = v___x_1160_;
goto v_reusejp_1173_;
}
else
{
lean_object* v_reuseFailAlloc_1181_; 
v_reuseFailAlloc_1181_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1181_, 0, v_fst_204_);
lean_ctor_set(v_reuseFailAlloc_1181_, 1, v___x_1163_);
v___x_1174_ = v_reuseFailAlloc_1181_;
goto v_reusejp_1173_;
}
v_reusejp_1173_:
{
lean_object* v___x_1176_; 
if (v_isShared_1172_ == 0)
{
lean_ctor_set(v___x_1171_, 0, v___x_1174_);
v___x_1176_ = v___x_1171_;
goto v_reusejp_1175_;
}
else
{
lean_object* v_reuseFailAlloc_1180_; 
v_reuseFailAlloc_1180_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1180_, 0, v___x_1174_);
lean_ctor_set(v_reuseFailAlloc_1180_, 1, v_snd_1169_);
v___x_1176_ = v_reuseFailAlloc_1180_;
goto v_reusejp_1175_;
}
v_reusejp_1175_:
{
lean_object* v___x_1178_; 
if (v_isShared_1168_ == 0)
{
lean_ctor_set(v___x_1167_, 0, v___x_1176_);
v___x_1178_ = v___x_1167_;
goto v_reusejp_1177_;
}
else
{
lean_object* v_reuseFailAlloc_1179_; 
v_reuseFailAlloc_1179_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1179_, 0, v___x_1176_);
v___x_1178_ = v_reuseFailAlloc_1179_;
goto v_reusejp_1177_;
}
v_reusejp_1177_:
{
return v___x_1178_;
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
lean_object* v___x_1186_; lean_object* v___y_1188_; lean_object* v_bias_1263_; lean_object* v___y_1264_; lean_object* v___x_1268_; lean_object* v___x_1269_; 
lean_inc(v_block_140_);
lean_del_object(v___x_202_);
lean_dec_ref(v_op_129_);
v___x_1186_ = lean_unsigned_to_nat(1u);
v___x_1268_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__3));
v___x_1269_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_130_, v___x_1186_, v___x_1268_, v_snd_205_);
lean_dec(v_xs_130_);
if (lean_obj_tag(v___x_1269_) == 0)
{
lean_object* v_a_1270_; lean_object* v___x_1272_; uint8_t v_isShared_1273_; uint8_t v_isSharedCheck_1277_; 
lean_dec(v_fst_204_);
lean_dec(v_block_140_);
lean_dec_ref(v_ctx_132_);
lean_dec(v_p_131_);
v_a_1270_ = lean_ctor_get(v___x_1269_, 0);
v_isSharedCheck_1277_ = !lean_is_exclusive(v___x_1269_);
if (v_isSharedCheck_1277_ == 0)
{
v___x_1272_ = v___x_1269_;
v_isShared_1273_ = v_isSharedCheck_1277_;
goto v_resetjp_1271_;
}
else
{
lean_inc(v_a_1270_);
lean_dec(v___x_1269_);
v___x_1272_ = lean_box(0);
v_isShared_1273_ = v_isSharedCheck_1277_;
goto v_resetjp_1271_;
}
v_resetjp_1271_:
{
lean_object* v___x_1275_; 
if (v_isShared_1273_ == 0)
{
v___x_1275_ = v___x_1272_;
goto v_reusejp_1274_;
}
else
{
lean_object* v_reuseFailAlloc_1276_; 
v_reuseFailAlloc_1276_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1276_, 0, v_a_1270_);
v___x_1275_ = v_reuseFailAlloc_1276_;
goto v_reusejp_1274_;
}
v_reusejp_1274_:
{
return v___x_1275_;
}
}
}
else
{
lean_object* v_a_1278_; lean_object* v_fst_1279_; lean_object* v_snd_1280_; lean_object* v___x_1281_; lean_object* v_a_1282_; 
v_a_1278_ = lean_ctor_get(v___x_1269_, 0);
lean_inc(v_a_1278_);
lean_dec_ref_known(v___x_1269_, 1);
v_fst_1279_ = lean_ctor_get(v_a_1278_, 0);
lean_inc(v_fst_1279_);
v_snd_1280_ = lean_ctor_get(v_a_1278_, 1);
lean_inc(v_snd_1280_);
lean_dec(v_a_1278_);
v___x_1281_ = lp_TensorEngine_TensorEngine_Rules_bounded(v_fst_1279_, v_snd_1280_);
v_a_1282_ = lean_ctor_get(v___x_1281_, 0);
lean_inc(v_a_1282_);
lean_dec_ref(v___x_1281_);
if (lean_obj_tag(v_p_131_) == 1)
{
lean_object* v_val_1283_; lean_object* v_sigma_1284_; 
v_val_1283_ = lean_ctor_get(v_p_131_, 0);
lean_inc(v_val_1283_);
lean_dec_ref_known(v_p_131_, 1);
v_sigma_1284_ = lean_ctor_get(v_val_1283_, 0);
if (lean_obj_tag(v_sigma_1284_) == 0)
{
lean_object* v_snd_1285_; lean_object* v_grown_1286_; lean_object* v___x_1287_; lean_object* v___x_1288_; 
v_snd_1285_ = lean_ctor_get(v_a_1282_, 1);
lean_inc(v_snd_1285_);
lean_dec(v_a_1282_);
v_grown_1286_ = lean_ctor_get(v_val_1283_, 2);
lean_inc(v_grown_1286_);
lean_dec(v_val_1283_);
v___x_1287_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__66));
v___x_1288_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_grown_1286_, v___x_1287_, v_snd_1285_);
if (lean_obj_tag(v___x_1288_) == 0)
{
lean_object* v_a_1289_; lean_object* v___x_1291_; uint8_t v_isShared_1292_; uint8_t v_isSharedCheck_1296_; 
lean_dec(v_fst_204_);
lean_dec(v_block_140_);
lean_dec_ref(v_ctx_132_);
v_a_1289_ = lean_ctor_get(v___x_1288_, 0);
v_isSharedCheck_1296_ = !lean_is_exclusive(v___x_1288_);
if (v_isSharedCheck_1296_ == 0)
{
v___x_1291_ = v___x_1288_;
v_isShared_1292_ = v_isSharedCheck_1296_;
goto v_resetjp_1290_;
}
else
{
lean_inc(v_a_1289_);
lean_dec(v___x_1288_);
v___x_1291_ = lean_box(0);
v_isShared_1292_ = v_isSharedCheck_1296_;
goto v_resetjp_1290_;
}
v_resetjp_1290_:
{
lean_object* v___x_1294_; 
if (v_isShared_1292_ == 0)
{
v___x_1294_ = v___x_1291_;
goto v_reusejp_1293_;
}
else
{
lean_object* v_reuseFailAlloc_1295_; 
v_reuseFailAlloc_1295_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1295_, 0, v_a_1289_);
v___x_1294_ = v_reuseFailAlloc_1295_;
goto v_reusejp_1293_;
}
v_reusejp_1293_:
{
return v___x_1294_;
}
}
}
else
{
lean_object* v_a_1297_; lean_object* v_fst_1298_; lean_object* v_snd_1299_; 
v_a_1297_ = lean_ctor_get(v___x_1288_, 0);
lean_inc(v_a_1297_);
lean_dec_ref_known(v___x_1288_, 1);
v_fst_1298_ = lean_ctor_get(v_a_1297_, 0);
lean_inc(v_fst_1298_);
v_snd_1299_ = lean_ctor_get(v_a_1297_, 1);
lean_inc(v_snd_1299_);
lean_dec(v_a_1297_);
v_bias_1263_ = v_fst_1298_;
v___y_1264_ = v_snd_1299_;
goto v___jp_1262_;
}
}
else
{
lean_object* v_snd_1300_; lean_object* v_val_1301_; 
lean_inc_ref(v_sigma_1284_);
lean_dec(v_val_1283_);
v_snd_1300_ = lean_ctor_get(v_a_1282_, 1);
lean_inc(v_snd_1300_);
lean_dec(v_a_1282_);
v_val_1301_ = lean_ctor_get(v_sigma_1284_, 0);
lean_inc(v_val_1301_);
lean_dec_ref_known(v_sigma_1284_, 1);
v_bias_1263_ = v_val_1301_;
v___y_1264_ = v_snd_1300_;
goto v___jp_1262_;
}
}
else
{
lean_object* v_snd_1302_; 
lean_dec(v_p_131_);
v_snd_1302_ = lean_ctor_get(v_a_1282_, 1);
lean_inc(v_snd_1302_);
lean_dec(v_a_1282_);
v___y_1188_ = v_snd_1302_;
goto v___jp_1187_;
}
}
v___jp_1187_:
{
lean_object* v___x_1189_; lean_object* v___x_1190_; 
v___x_1189_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__60));
v___x_1190_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_block_140_, v___x_1189_, v___y_1188_);
if (lean_obj_tag(v___x_1190_) == 0)
{
lean_object* v_a_1191_; lean_object* v___x_1193_; uint8_t v_isShared_1194_; uint8_t v_isSharedCheck_1198_; 
lean_dec(v_fst_204_);
lean_dec_ref(v_ctx_132_);
v_a_1191_ = lean_ctor_get(v___x_1190_, 0);
v_isSharedCheck_1198_ = !lean_is_exclusive(v___x_1190_);
if (v_isSharedCheck_1198_ == 0)
{
v___x_1193_ = v___x_1190_;
v_isShared_1194_ = v_isSharedCheck_1198_;
goto v_resetjp_1192_;
}
else
{
lean_inc(v_a_1191_);
lean_dec(v___x_1190_);
v___x_1193_ = lean_box(0);
v_isShared_1194_ = v_isSharedCheck_1198_;
goto v_resetjp_1192_;
}
v_resetjp_1192_:
{
lean_object* v___x_1196_; 
if (v_isShared_1194_ == 0)
{
v___x_1196_ = v___x_1193_;
goto v_reusejp_1195_;
}
else
{
lean_object* v_reuseFailAlloc_1197_; 
v_reuseFailAlloc_1197_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1197_, 0, v_a_1191_);
v___x_1196_ = v_reuseFailAlloc_1197_;
goto v_reusejp_1195_;
}
v_reusejp_1195_:
{
return v___x_1196_;
}
}
}
else
{
lean_object* v_a_1199_; lean_object* v_assumptions_1200_; lean_object* v_fst_1201_; lean_object* v_snd_1202_; lean_object* v___x_1204_; uint8_t v_isShared_1205_; uint8_t v_isSharedCheck_1261_; 
v_a_1199_ = lean_ctor_get(v___x_1190_, 0);
lean_inc(v_a_1199_);
lean_dec_ref_known(v___x_1190_, 1);
v_assumptions_1200_ = lean_ctor_get(v_ctx_132_, 0);
lean_inc_ref(v_assumptions_1200_);
lean_dec_ref(v_ctx_132_);
v_fst_1201_ = lean_ctor_get(v_a_1199_, 0);
v_snd_1202_ = lean_ctor_get(v_a_1199_, 1);
v_isSharedCheck_1261_ = !lean_is_exclusive(v_a_1199_);
if (v_isSharedCheck_1261_ == 0)
{
v___x_1204_ = v_a_1199_;
v_isShared_1205_ = v_isSharedCheck_1261_;
goto v_resetjp_1203_;
}
else
{
lean_inc(v_snd_1202_);
lean_inc(v_fst_1201_);
lean_dec(v_a_1199_);
v___x_1204_ = lean_box(0);
v_isShared_1205_ = v_isSharedCheck_1261_;
goto v_resetjp_1203_;
}
v_resetjp_1203_:
{
lean_object* v_valueIndependence_1206_; lean_object* v___x_1207_; lean_object* v___x_1208_; 
v_valueIndependence_1206_ = lean_ctor_get(v_assumptions_1200_, 5);
lean_inc_ref(v_valueIndependence_1206_);
lean_dec_ref(v_assumptions_1200_);
v___x_1207_ = lean_box(0);
lean_inc(v_fst_1201_);
v___x_1208_ = lp_TensorEngine_TensorEngine_Rules_effectiveCount(v_fst_1201_, v_valueIndependence_1206_, v___x_1207_, v_snd_1202_);
if (lean_obj_tag(v___x_1208_) == 0)
{
lean_object* v_a_1209_; lean_object* v___x_1211_; uint8_t v_isShared_1212_; uint8_t v_isSharedCheck_1216_; 
lean_del_object(v___x_1204_);
lean_dec(v_fst_1201_);
lean_dec(v_fst_204_);
v_a_1209_ = lean_ctor_get(v___x_1208_, 0);
v_isSharedCheck_1216_ = !lean_is_exclusive(v___x_1208_);
if (v_isSharedCheck_1216_ == 0)
{
v___x_1211_ = v___x_1208_;
v_isShared_1212_ = v_isSharedCheck_1216_;
goto v_resetjp_1210_;
}
else
{
lean_inc(v_a_1209_);
lean_dec(v___x_1208_);
v___x_1211_ = lean_box(0);
v_isShared_1212_ = v_isSharedCheck_1216_;
goto v_resetjp_1210_;
}
v_resetjp_1210_:
{
lean_object* v___x_1214_; 
if (v_isShared_1212_ == 0)
{
v___x_1214_ = v___x_1211_;
goto v_reusejp_1213_;
}
else
{
lean_object* v_reuseFailAlloc_1215_; 
v_reuseFailAlloc_1215_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1215_, 0, v_a_1209_);
v___x_1214_ = v_reuseFailAlloc_1215_;
goto v_reusejp_1213_;
}
v_reusejp_1213_:
{
return v___x_1214_;
}
}
}
else
{
lean_object* v_a_1217_; lean_object* v_fst_1218_; lean_object* v_snd_1219_; lean_object* v___x_1221_; uint8_t v_isShared_1222_; uint8_t v_isSharedCheck_1260_; 
v_a_1217_ = lean_ctor_get(v___x_1208_, 0);
lean_inc(v_a_1217_);
lean_dec_ref_known(v___x_1208_, 1);
v_fst_1218_ = lean_ctor_get(v_a_1217_, 0);
v_snd_1219_ = lean_ctor_get(v_a_1217_, 1);
v_isSharedCheck_1260_ = !lean_is_exclusive(v_a_1217_);
if (v_isSharedCheck_1260_ == 0)
{
v___x_1221_ = v_a_1217_;
v_isShared_1222_ = v_isSharedCheck_1260_;
goto v_resetjp_1220_;
}
else
{
lean_inc(v_snd_1219_);
lean_inc(v_fst_1218_);
lean_dec(v_a_1217_);
v___x_1221_ = lean_box(0);
v_isShared_1222_ = v_isSharedCheck_1260_;
goto v_resetjp_1220_;
}
v_resetjp_1220_:
{
lean_object* v___x_1223_; lean_object* v___x_1224_; lean_object* v___x_1225_; lean_object* v___x_1226_; lean_object* v___x_1227_; lean_object* v___x_1229_; 
v___x_1223_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__63, &lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__63_once, _init_lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__63);
v___x_1224_ = lp_TensorEngine_TensorEngine_Rules_Exp_neg(v_fst_1218_);
v___x_1225_ = lp_TensorEngine_TensorEngine_Rules_Exp_smul(v___x_1223_, v___x_1224_);
v___x_1226_ = lp_TensorEngine_TensorEngine_Rules_Claims_CONVEX__MEAN__PLUS__NOISE;
v___x_1227_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__7));
if (v_isShared_1222_ == 0)
{
lean_ctor_set(v___x_1221_, 1, v_fst_1201_);
lean_ctor_set(v___x_1221_, 0, v___x_1227_);
v___x_1229_ = v___x_1221_;
goto v_reusejp_1228_;
}
else
{
lean_object* v_reuseFailAlloc_1259_; 
v_reuseFailAlloc_1259_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1259_, 0, v___x_1227_);
lean_ctor_set(v_reuseFailAlloc_1259_, 1, v_fst_1201_);
v___x_1229_ = v_reuseFailAlloc_1259_;
goto v_reusejp_1228_;
}
v_reusejp_1228_:
{
lean_object* v___x_1230_; lean_object* v___x_1231_; lean_object* v___x_1233_; 
v___x_1230_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__64));
lean_inc(v_fst_204_);
v___x_1231_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_fst_204_, v___x_1225_);
if (v_isShared_1205_ == 0)
{
lean_ctor_set(v___x_1204_, 1, v___x_1231_);
lean_ctor_set(v___x_1204_, 0, v___x_1230_);
v___x_1233_ = v___x_1204_;
goto v_reusejp_1232_;
}
else
{
lean_object* v_reuseFailAlloc_1258_; 
v_reuseFailAlloc_1258_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1258_, 0, v___x_1230_);
lean_ctor_set(v_reuseFailAlloc_1258_, 1, v___x_1231_);
v___x_1233_ = v_reuseFailAlloc_1258_;
goto v_reusejp_1232_;
}
v_reusejp_1232_:
{
lean_object* v___x_1234_; lean_object* v___x_1235_; lean_object* v___x_1236_; lean_object* v___x_1237_; lean_object* v___x_1238_; lean_object* v___x_1239_; 
v___x_1234_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__65));
v___x_1235_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1235_, 0, v___x_1234_);
lean_ctor_set(v___x_1235_, 1, v_fst_204_);
v___x_1236_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1236_, 0, v___x_1235_);
lean_ctor_set(v___x_1236_, 1, v___x_1207_);
v___x_1237_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1237_, 0, v___x_1233_);
lean_ctor_set(v___x_1237_, 1, v___x_1236_);
v___x_1238_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1238_, 0, v___x_1229_);
lean_ctor_set(v___x_1238_, 1, v___x_1237_);
v___x_1239_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_1226_, v___x_1238_, v_snd_1219_);
lean_dec_ref_known(v___x_1238_, 2);
if (lean_obj_tag(v___x_1239_) == 0)
{
return v___x_1239_;
}
else
{
lean_object* v_a_1240_; lean_object* v___x_1242_; uint8_t v_isShared_1243_; uint8_t v_isSharedCheck_1257_; 
v_a_1240_ = lean_ctor_get(v___x_1239_, 0);
v_isSharedCheck_1257_ = !lean_is_exclusive(v___x_1239_);
if (v_isSharedCheck_1257_ == 0)
{
v___x_1242_ = v___x_1239_;
v_isShared_1243_ = v_isSharedCheck_1257_;
goto v_resetjp_1241_;
}
else
{
lean_inc(v_a_1240_);
lean_dec(v___x_1239_);
v___x_1242_ = lean_box(0);
v_isShared_1243_ = v_isSharedCheck_1257_;
goto v_resetjp_1241_;
}
v_resetjp_1241_:
{
lean_object* v_fst_1244_; lean_object* v_snd_1245_; lean_object* v___x_1247_; uint8_t v_isShared_1248_; uint8_t v_isSharedCheck_1256_; 
v_fst_1244_ = lean_ctor_get(v_a_1240_, 0);
v_snd_1245_ = lean_ctor_get(v_a_1240_, 1);
v_isSharedCheck_1256_ = !lean_is_exclusive(v_a_1240_);
if (v_isSharedCheck_1256_ == 0)
{
v___x_1247_ = v_a_1240_;
v_isShared_1248_ = v_isSharedCheck_1256_;
goto v_resetjp_1246_;
}
else
{
lean_inc(v_snd_1245_);
lean_inc(v_fst_1244_);
lean_dec(v_a_1240_);
v___x_1247_ = lean_box(0);
v_isShared_1248_ = v_isSharedCheck_1256_;
goto v_resetjp_1246_;
}
v_resetjp_1246_:
{
lean_object* v___x_1249_; lean_object* v___x_1251_; 
v___x_1249_ = lp_TensorEngine_TensorEngine_Rules_prune(v_fst_1244_);
if (v_isShared_1248_ == 0)
{
lean_ctor_set(v___x_1247_, 0, v___x_1249_);
v___x_1251_ = v___x_1247_;
goto v_reusejp_1250_;
}
else
{
lean_object* v_reuseFailAlloc_1255_; 
v_reuseFailAlloc_1255_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1255_, 0, v___x_1249_);
lean_ctor_set(v_reuseFailAlloc_1255_, 1, v_snd_1245_);
v___x_1251_ = v_reuseFailAlloc_1255_;
goto v_reusejp_1250_;
}
v_reusejp_1250_:
{
lean_object* v___x_1253_; 
if (v_isShared_1243_ == 0)
{
lean_ctor_set(v___x_1242_, 0, v___x_1251_);
v___x_1253_ = v___x_1242_;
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
}
}
v___jp_1262_:
{
lean_object* v___x_1265_; lean_object* v_a_1266_; lean_object* v_snd_1267_; 
v___x_1265_ = lp_TensorEngine_TensorEngine_Rules_bounded(v_bias_1263_, v___y_1264_);
v_a_1266_ = lean_ctor_get(v___x_1265_, 0);
lean_inc(v_a_1266_);
lean_dec_ref(v___x_1265_);
v_snd_1267_ = lean_ctor_get(v_a_1266_, 1);
lean_inc(v_snd_1267_);
lean_dec(v_a_1266_);
v___y_1188_ = v_snd_1267_;
goto v___jp_1187_;
}
}
}
else
{
lean_object* v___x_1303_; lean_object* v___x_1304_; lean_object* v___x_1305_; lean_object* v___x_1307_; 
lean_dec_ref(v_ctx_132_);
lean_dec(v_p_131_);
lean_dec(v_xs_130_);
lean_dec_ref(v_op_129_);
v___x_1303_ = lean_box(0);
v___x_1304_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1304_, 0, v_fst_204_);
lean_ctor_set(v___x_1304_, 1, v___x_1303_);
v___x_1305_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1305_, 0, v___x_1304_);
lean_ctor_set(v___x_1305_, 1, v_snd_205_);
if (v_isShared_203_ == 0)
{
lean_ctor_set(v___x_202_, 0, v___x_1305_);
v___x_1307_ = v___x_202_;
goto v_reusejp_1306_;
}
else
{
lean_object* v_reuseFailAlloc_1308_; 
v_reuseFailAlloc_1308_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1308_, 0, v___x_1305_);
v___x_1307_ = v_reuseFailAlloc_1308_;
goto v_reusejp_1306_;
}
v_reusejp_1306_:
{
return v___x_1307_;
}
}
}
else
{
lean_object* v___x_1309_; 
lean_del_object(v___x_202_);
lean_dec(v_p_131_);
lean_dec(v_xs_130_);
lean_dec_ref(v_op_129_);
v___x_1309_ = lp_TensorEngine_TensorEngine_Rules_ctxFactor(v_ctx_132_, v_snd_205_);
if (lean_obj_tag(v___x_1309_) == 0)
{
lean_object* v_a_1310_; lean_object* v___x_1312_; uint8_t v_isShared_1313_; uint8_t v_isSharedCheck_1317_; 
lean_dec(v_fst_204_);
v_a_1310_ = lean_ctor_get(v___x_1309_, 0);
v_isSharedCheck_1317_ = !lean_is_exclusive(v___x_1309_);
if (v_isSharedCheck_1317_ == 0)
{
v___x_1312_ = v___x_1309_;
v_isShared_1313_ = v_isSharedCheck_1317_;
goto v_resetjp_1311_;
}
else
{
lean_inc(v_a_1310_);
lean_dec(v___x_1309_);
v___x_1312_ = lean_box(0);
v_isShared_1313_ = v_isSharedCheck_1317_;
goto v_resetjp_1311_;
}
v_resetjp_1311_:
{
lean_object* v___x_1315_; 
if (v_isShared_1313_ == 0)
{
v___x_1315_ = v___x_1312_;
goto v_reusejp_1314_;
}
else
{
lean_object* v_reuseFailAlloc_1316_; 
v_reuseFailAlloc_1316_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1316_, 0, v_a_1310_);
v___x_1315_ = v_reuseFailAlloc_1316_;
goto v_reusejp_1314_;
}
v_reusejp_1314_:
{
return v___x_1315_;
}
}
}
else
{
lean_object* v_a_1318_; lean_object* v_fst_1319_; lean_object* v_snd_1320_; lean_object* v___x_1322_; uint8_t v_isShared_1323_; uint8_t v_isSharedCheck_1335_; 
v_a_1318_ = lean_ctor_get(v___x_1309_, 0);
lean_inc(v_a_1318_);
lean_dec_ref_known(v___x_1309_, 1);
v_fst_1319_ = lean_ctor_get(v_a_1318_, 0);
v_snd_1320_ = lean_ctor_get(v_a_1318_, 1);
v_isSharedCheck_1335_ = !lean_is_exclusive(v_a_1318_);
if (v_isSharedCheck_1335_ == 0)
{
v___x_1322_ = v_a_1318_;
v_isShared_1323_ = v_isSharedCheck_1335_;
goto v_resetjp_1321_;
}
else
{
lean_inc(v_snd_1320_);
lean_inc(v_fst_1319_);
lean_dec(v_a_1318_);
v___x_1322_ = lean_box(0);
v_isShared_1323_ = v_isSharedCheck_1335_;
goto v_resetjp_1321_;
}
v_resetjp_1321_:
{
lean_object* v___x_1324_; lean_object* v___x_1325_; lean_object* v___x_1327_; 
v___x_1324_ = lp_TensorEngine_TensorEngine_Rules_Claims_DROPOUT__FORWARD;
v___x_1325_ = ((lean_object*)(lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_forwardPrim_spec__0___closed__0));
if (v_isShared_1323_ == 0)
{
lean_ctor_set(v___x_1322_, 1, v_fst_204_);
lean_ctor_set(v___x_1322_, 0, v___x_1325_);
v___x_1327_ = v___x_1322_;
goto v_reusejp_1326_;
}
else
{
lean_object* v_reuseFailAlloc_1334_; 
v_reuseFailAlloc_1334_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1334_, 0, v___x_1325_);
lean_ctor_set(v_reuseFailAlloc_1334_, 1, v_fst_204_);
v___x_1327_ = v_reuseFailAlloc_1334_;
goto v_reusejp_1326_;
}
v_reusejp_1326_:
{
lean_object* v___x_1328_; lean_object* v___x_1329_; lean_object* v___x_1330_; lean_object* v___x_1331_; lean_object* v___x_1332_; lean_object* v___x_1333_; 
v___x_1328_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__67));
v___x_1329_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1329_, 0, v___x_1328_);
lean_ctor_set(v___x_1329_, 1, v_fst_1319_);
v___x_1330_ = lean_box(0);
v___x_1331_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1331_, 0, v___x_1329_);
lean_ctor_set(v___x_1331_, 1, v___x_1330_);
v___x_1332_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1332_, 0, v___x_1327_);
lean_ctor_set(v___x_1332_, 1, v___x_1331_);
v___x_1333_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_1324_, v___x_1332_, v_snd_1320_);
lean_dec_ref_known(v___x_1332_, 2);
return v___x_1333_;
}
}
}
}
}
else
{
lean_object* v___x_1336_; lean_object* v___x_1337_; 
lean_inc(v_keys_136_);
lean_del_object(v___x_202_);
lean_dec(v_p_131_);
lean_dec_ref(v_op_129_);
v___x_1336_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__0));
v___x_1337_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_keys_136_, v___x_1336_, v_snd_205_);
if (lean_obj_tag(v___x_1337_) == 0)
{
lean_object* v_a_1338_; lean_object* v___x_1340_; uint8_t v_isShared_1341_; uint8_t v_isSharedCheck_1345_; 
lean_dec(v_fst_204_);
lean_dec_ref(v_ctx_132_);
lean_dec(v_xs_130_);
v_a_1338_ = lean_ctor_get(v___x_1337_, 0);
v_isSharedCheck_1345_ = !lean_is_exclusive(v___x_1337_);
if (v_isSharedCheck_1345_ == 0)
{
v___x_1340_ = v___x_1337_;
v_isShared_1341_ = v_isSharedCheck_1345_;
goto v_resetjp_1339_;
}
else
{
lean_inc(v_a_1338_);
lean_dec(v___x_1337_);
v___x_1340_ = lean_box(0);
v_isShared_1341_ = v_isSharedCheck_1345_;
goto v_resetjp_1339_;
}
v_resetjp_1339_:
{
lean_object* v___x_1343_; 
if (v_isShared_1341_ == 0)
{
v___x_1343_ = v___x_1340_;
goto v_reusejp_1342_;
}
else
{
lean_object* v_reuseFailAlloc_1344_; 
v_reuseFailAlloc_1344_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1344_, 0, v_a_1338_);
v___x_1343_ = v_reuseFailAlloc_1344_;
goto v_reusejp_1342_;
}
v_reusejp_1342_:
{
return v___x_1343_;
}
}
}
else
{
lean_object* v_a_1346_; lean_object* v_assumptions_1347_; lean_object* v_fst_1348_; lean_object* v_snd_1349_; lean_object* v___x_1351_; uint8_t v_isShared_1352_; uint8_t v_isSharedCheck_1431_; 
v_a_1346_ = lean_ctor_get(v___x_1337_, 0);
lean_inc(v_a_1346_);
lean_dec_ref_known(v___x_1337_, 1);
v_assumptions_1347_ = lean_ctor_get(v_ctx_132_, 0);
lean_inc_ref(v_assumptions_1347_);
lean_dec_ref(v_ctx_132_);
v_fst_1348_ = lean_ctor_get(v_a_1346_, 0);
v_snd_1349_ = lean_ctor_get(v_a_1346_, 1);
v_isSharedCheck_1431_ = !lean_is_exclusive(v_a_1346_);
if (v_isSharedCheck_1431_ == 0)
{
v___x_1351_ = v_a_1346_;
v_isShared_1352_ = v_isSharedCheck_1431_;
goto v_resetjp_1350_;
}
else
{
lean_inc(v_snd_1349_);
lean_inc(v_fst_1348_);
lean_dec(v_a_1346_);
v___x_1351_ = lean_box(0);
v_isShared_1352_ = v_isSharedCheck_1431_;
goto v_resetjp_1350_;
}
v_resetjp_1350_:
{
lean_object* v_valueIndependence_1353_; lean_object* v___x_1354_; lean_object* v___x_1355_; 
v_valueIndependence_1353_ = lean_ctor_get(v_assumptions_1347_, 5);
lean_inc_ref(v_valueIndependence_1353_);
lean_dec_ref(v_assumptions_1347_);
v___x_1354_ = lean_box(0);
lean_inc(v_fst_1348_);
v___x_1355_ = lp_TensorEngine_TensorEngine_Rules_effectiveCount(v_fst_1348_, v_valueIndependence_1353_, v___x_1354_, v_snd_1349_);
if (lean_obj_tag(v___x_1355_) == 0)
{
lean_object* v_a_1356_; lean_object* v___x_1358_; uint8_t v_isShared_1359_; uint8_t v_isSharedCheck_1363_; 
lean_del_object(v___x_1351_);
lean_dec(v_fst_1348_);
lean_dec(v_fst_204_);
lean_dec(v_xs_130_);
v_a_1356_ = lean_ctor_get(v___x_1355_, 0);
v_isSharedCheck_1363_ = !lean_is_exclusive(v___x_1355_);
if (v_isSharedCheck_1363_ == 0)
{
v___x_1358_ = v___x_1355_;
v_isShared_1359_ = v_isSharedCheck_1363_;
goto v_resetjp_1357_;
}
else
{
lean_inc(v_a_1356_);
lean_dec(v___x_1355_);
v___x_1358_ = lean_box(0);
v_isShared_1359_ = v_isSharedCheck_1363_;
goto v_resetjp_1357_;
}
v_resetjp_1357_:
{
lean_object* v___x_1361_; 
if (v_isShared_1359_ == 0)
{
v___x_1361_ = v___x_1358_;
goto v_reusejp_1360_;
}
else
{
lean_object* v_reuseFailAlloc_1362_; 
v_reuseFailAlloc_1362_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1362_, 0, v_a_1356_);
v___x_1361_ = v_reuseFailAlloc_1362_;
goto v_reusejp_1360_;
}
v_reusejp_1360_:
{
return v___x_1361_;
}
}
}
else
{
lean_object* v_a_1364_; lean_object* v_fst_1365_; lean_object* v_snd_1366_; lean_object* v___x_1368_; uint8_t v_isShared_1369_; uint8_t v_isSharedCheck_1430_; 
v_a_1364_ = lean_ctor_get(v___x_1355_, 0);
lean_inc(v_a_1364_);
lean_dec_ref_known(v___x_1355_, 1);
v_fst_1365_ = lean_ctor_get(v_a_1364_, 0);
v_snd_1366_ = lean_ctor_get(v_a_1364_, 1);
v_isSharedCheck_1430_ = !lean_is_exclusive(v_a_1364_);
if (v_isSharedCheck_1430_ == 0)
{
v___x_1368_ = v_a_1364_;
v_isShared_1369_ = v_isSharedCheck_1430_;
goto v_resetjp_1367_;
}
else
{
lean_inc(v_snd_1366_);
lean_inc(v_fst_1365_);
lean_dec(v_a_1364_);
v___x_1368_ = lean_box(0);
v_isShared_1369_ = v_isSharedCheck_1430_;
goto v_resetjp_1367_;
}
v_resetjp_1367_:
{
lean_object* v___x_1370_; lean_object* v___x_1371_; lean_object* v___x_1372_; 
v___x_1370_ = lean_unsigned_to_nat(1u);
v___x_1371_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__3));
v___x_1372_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_130_, v___x_1370_, v___x_1371_, v_snd_1366_);
lean_dec(v_xs_130_);
if (lean_obj_tag(v___x_1372_) == 0)
{
lean_object* v_a_1373_; lean_object* v___x_1375_; uint8_t v_isShared_1376_; uint8_t v_isSharedCheck_1380_; 
lean_del_object(v___x_1368_);
lean_dec(v_fst_1365_);
lean_del_object(v___x_1351_);
lean_dec(v_fst_1348_);
lean_dec(v_fst_204_);
v_a_1373_ = lean_ctor_get(v___x_1372_, 0);
v_isSharedCheck_1380_ = !lean_is_exclusive(v___x_1372_);
if (v_isSharedCheck_1380_ == 0)
{
v___x_1375_ = v___x_1372_;
v_isShared_1376_ = v_isSharedCheck_1380_;
goto v_resetjp_1374_;
}
else
{
lean_inc(v_a_1373_);
lean_dec(v___x_1372_);
v___x_1375_ = lean_box(0);
v_isShared_1376_ = v_isSharedCheck_1380_;
goto v_resetjp_1374_;
}
v_resetjp_1374_:
{
lean_object* v___x_1378_; 
if (v_isShared_1376_ == 0)
{
v___x_1378_ = v___x_1375_;
goto v_reusejp_1377_;
}
else
{
lean_object* v_reuseFailAlloc_1379_; 
v_reuseFailAlloc_1379_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1379_, 0, v_a_1373_);
v___x_1378_ = v_reuseFailAlloc_1379_;
goto v_reusejp_1377_;
}
v_reusejp_1377_:
{
return v___x_1378_;
}
}
}
else
{
lean_object* v_a_1381_; lean_object* v_fst_1382_; lean_object* v_snd_1383_; lean_object* v___x_1385_; uint8_t v_isShared_1386_; uint8_t v_isSharedCheck_1429_; 
v_a_1381_ = lean_ctor_get(v___x_1372_, 0);
lean_inc(v_a_1381_);
lean_dec_ref_known(v___x_1372_, 1);
v_fst_1382_ = lean_ctor_get(v_a_1381_, 0);
v_snd_1383_ = lean_ctor_get(v_a_1381_, 1);
v_isSharedCheck_1429_ = !lean_is_exclusive(v_a_1381_);
if (v_isSharedCheck_1429_ == 0)
{
v___x_1385_ = v_a_1381_;
v_isShared_1386_ = v_isSharedCheck_1429_;
goto v_resetjp_1384_;
}
else
{
lean_inc(v_snd_1383_);
lean_inc(v_fst_1382_);
lean_dec(v_a_1381_);
v___x_1385_ = lean_box(0);
v_isShared_1386_ = v_isSharedCheck_1429_;
goto v_resetjp_1384_;
}
v_resetjp_1384_:
{
lean_object* v___x_1387_; lean_object* v___x_1388_; lean_object* v___x_1389_; lean_object* v___x_1390_; lean_object* v___x_1391_; lean_object* v___x_1393_; 
v___x_1387_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__63, &lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__63_once, _init_lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__63);
v___x_1388_ = lp_TensorEngine_TensorEngine_Rules_Exp_neg(v_fst_1365_);
v___x_1389_ = lp_TensorEngine_TensorEngine_Rules_Exp_smul(v___x_1387_, v___x_1388_);
v___x_1390_ = lp_TensorEngine_TensorEngine_Rules_Claims_ATTEND__MEAN__PLUS__NOISE;
v___x_1391_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__7));
if (v_isShared_1386_ == 0)
{
lean_ctor_set(v___x_1385_, 1, v_fst_1348_);
lean_ctor_set(v___x_1385_, 0, v___x_1391_);
v___x_1393_ = v___x_1385_;
goto v_reusejp_1392_;
}
else
{
lean_object* v_reuseFailAlloc_1428_; 
v_reuseFailAlloc_1428_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1428_, 0, v___x_1391_);
lean_ctor_set(v_reuseFailAlloc_1428_, 1, v_fst_1348_);
v___x_1393_ = v_reuseFailAlloc_1428_;
goto v_reusejp_1392_;
}
v_reusejp_1392_:
{
lean_object* v___x_1394_; lean_object* v___x_1396_; 
v___x_1394_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__9));
if (v_isShared_1369_ == 0)
{
lean_ctor_set(v___x_1368_, 1, v_fst_204_);
lean_ctor_set(v___x_1368_, 0, v___x_1394_);
v___x_1396_ = v___x_1368_;
goto v_reusejp_1395_;
}
else
{
lean_object* v_reuseFailAlloc_1427_; 
v_reuseFailAlloc_1427_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1427_, 0, v___x_1394_);
lean_ctor_set(v_reuseFailAlloc_1427_, 1, v_fst_204_);
v___x_1396_ = v_reuseFailAlloc_1427_;
goto v_reusejp_1395_;
}
v_reusejp_1395_:
{
lean_object* v___x_1397_; lean_object* v___x_1398_; lean_object* v___x_1400_; 
v___x_1397_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__64));
lean_inc(v_fst_1382_);
v___x_1398_ = lp_TensorEngine_TensorEngine_Rules_Exp_add(v_fst_1382_, v___x_1389_);
if (v_isShared_1352_ == 0)
{
lean_ctor_set(v___x_1351_, 1, v___x_1398_);
lean_ctor_set(v___x_1351_, 0, v___x_1397_);
v___x_1400_ = v___x_1351_;
goto v_reusejp_1399_;
}
else
{
lean_object* v_reuseFailAlloc_1426_; 
v_reuseFailAlloc_1426_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1426_, 0, v___x_1397_);
lean_ctor_set(v_reuseFailAlloc_1426_, 1, v___x_1398_);
v___x_1400_ = v_reuseFailAlloc_1426_;
goto v_reusejp_1399_;
}
v_reusejp_1399_:
{
lean_object* v___x_1401_; lean_object* v___x_1402_; lean_object* v___x_1403_; lean_object* v___x_1404_; lean_object* v___x_1405_; lean_object* v___x_1406_; lean_object* v___x_1407_; 
v___x_1401_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__65));
v___x_1402_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1402_, 0, v___x_1401_);
lean_ctor_set(v___x_1402_, 1, v_fst_1382_);
v___x_1403_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1403_, 0, v___x_1402_);
lean_ctor_set(v___x_1403_, 1, v___x_1354_);
v___x_1404_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1404_, 0, v___x_1400_);
lean_ctor_set(v___x_1404_, 1, v___x_1403_);
v___x_1405_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1405_, 0, v___x_1396_);
lean_ctor_set(v___x_1405_, 1, v___x_1404_);
v___x_1406_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1406_, 0, v___x_1393_);
lean_ctor_set(v___x_1406_, 1, v___x_1405_);
v___x_1407_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_1390_, v___x_1406_, v_snd_1383_);
lean_dec_ref_known(v___x_1406_, 2);
if (lean_obj_tag(v___x_1407_) == 0)
{
return v___x_1407_;
}
else
{
lean_object* v_a_1408_; lean_object* v___x_1410_; uint8_t v_isShared_1411_; uint8_t v_isSharedCheck_1425_; 
v_a_1408_ = lean_ctor_get(v___x_1407_, 0);
v_isSharedCheck_1425_ = !lean_is_exclusive(v___x_1407_);
if (v_isSharedCheck_1425_ == 0)
{
v___x_1410_ = v___x_1407_;
v_isShared_1411_ = v_isSharedCheck_1425_;
goto v_resetjp_1409_;
}
else
{
lean_inc(v_a_1408_);
lean_dec(v___x_1407_);
v___x_1410_ = lean_box(0);
v_isShared_1411_ = v_isSharedCheck_1425_;
goto v_resetjp_1409_;
}
v_resetjp_1409_:
{
lean_object* v_fst_1412_; lean_object* v_snd_1413_; lean_object* v___x_1415_; uint8_t v_isShared_1416_; uint8_t v_isSharedCheck_1424_; 
v_fst_1412_ = lean_ctor_get(v_a_1408_, 0);
v_snd_1413_ = lean_ctor_get(v_a_1408_, 1);
v_isSharedCheck_1424_ = !lean_is_exclusive(v_a_1408_);
if (v_isSharedCheck_1424_ == 0)
{
v___x_1415_ = v_a_1408_;
v_isShared_1416_ = v_isSharedCheck_1424_;
goto v_resetjp_1414_;
}
else
{
lean_inc(v_snd_1413_);
lean_inc(v_fst_1412_);
lean_dec(v_a_1408_);
v___x_1415_ = lean_box(0);
v_isShared_1416_ = v_isSharedCheck_1424_;
goto v_resetjp_1414_;
}
v_resetjp_1414_:
{
lean_object* v___x_1417_; lean_object* v___x_1419_; 
v___x_1417_ = lp_TensorEngine_TensorEngine_Rules_prune(v_fst_1412_);
if (v_isShared_1416_ == 0)
{
lean_ctor_set(v___x_1415_, 0, v___x_1417_);
v___x_1419_ = v___x_1415_;
goto v_reusejp_1418_;
}
else
{
lean_object* v_reuseFailAlloc_1423_; 
v_reuseFailAlloc_1423_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_1423_, 0, v___x_1417_);
lean_ctor_set(v_reuseFailAlloc_1423_, 1, v_snd_1413_);
v___x_1419_ = v_reuseFailAlloc_1423_;
goto v_reusejp_1418_;
}
v_reusejp_1418_:
{
lean_object* v___x_1421_; 
if (v_isShared_1411_ == 0)
{
lean_ctor_set(v___x_1410_, 0, v___x_1419_);
v___x_1421_ = v___x_1410_;
goto v_reusejp_1420_;
}
else
{
lean_object* v_reuseFailAlloc_1422_; 
v_reuseFailAlloc_1422_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v_reuseFailAlloc_1422_, 0, v___x_1419_);
v___x_1421_ = v_reuseFailAlloc_1422_;
goto v_reusejp_1420_;
}
v_reusejp_1420_:
{
return v___x_1421_;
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
lean_inc(v_over_135_);
lean_del_object(v___x_202_);
lean_dec(v_p_131_);
if (v_sameInputs_142_ == 0)
{
lean_object* v_assumptions_1432_; uint8_t v___x_1433_; 
v_assumptions_1432_ = lean_ctor_get(v_ctx_132_, 0);
v___x_1433_ = lp_TensorEngine_TensorEngine_Rules_initCoherent(v_op_129_, v_assumptions_1432_);
lean_dec_ref(v_op_129_);
if (v___x_1433_ == 0)
{
lean_object* v___x_1434_; 
v___x_1434_ = lp_TensorEngine_TensorEngine_Rules_Claims_CONTRACT__INIT__FORWARD;
v___y_210_ = v___x_1434_;
goto v___jp_209_;
}
else
{
goto v___jp_284_;
}
}
else
{
lean_dec_ref(v_op_129_);
goto v___jp_284_;
}
}
}
else
{
lean_object* v___x_1435_; lean_object* v___x_1436_; lean_object* v___x_1437_; 
lean_del_object(v___x_207_);
lean_dec(v_fst_204_);
lean_del_object(v___x_202_);
lean_dec_ref(v_ctx_132_);
lean_dec(v_p_131_);
v___x_1435_ = lean_box(0);
v___x_1436_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_forwardPrim_spec__1(v_xs_130_, v___x_1435_);
v___x_1437_ = lp_TensorEngine_TensorEngine_Rules_concat(v_op_129_, v___x_1436_, v_snd_205_);
return v___x_1437_;
}
v___jp_209_:
{
lean_object* v___x_211_; lean_object* v___x_212_; lean_object* v___x_213_; 
v___x_211_ = lean_unsigned_to_nat(1u);
v___x_212_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__3));
v___x_213_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_130_, v___x_211_, v___x_212_, v_snd_205_);
lean_dec(v_xs_130_);
if (lean_obj_tag(v___x_213_) == 0)
{
lean_object* v_a_214_; lean_object* v___x_216_; uint8_t v_isShared_217_; uint8_t v_isSharedCheck_221_; 
lean_del_object(v___x_207_);
lean_dec(v_fst_204_);
lean_dec(v_over_135_);
lean_dec_ref(v_ctx_132_);
v_a_214_ = lean_ctor_get(v___x_213_, 0);
v_isSharedCheck_221_ = !lean_is_exclusive(v___x_213_);
if (v_isSharedCheck_221_ == 0)
{
v___x_216_ = v___x_213_;
v_isShared_217_ = v_isSharedCheck_221_;
goto v_resetjp_215_;
}
else
{
lean_inc(v_a_214_);
lean_dec(v___x_213_);
v___x_216_ = lean_box(0);
v_isShared_217_ = v_isSharedCheck_221_;
goto v_resetjp_215_;
}
v_resetjp_215_:
{
lean_object* v___x_219_; 
if (v_isShared_217_ == 0)
{
v___x_219_ = v___x_216_;
goto v_reusejp_218_;
}
else
{
lean_object* v_reuseFailAlloc_220_; 
v_reuseFailAlloc_220_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_220_, 0, v_a_214_);
v___x_219_ = v_reuseFailAlloc_220_;
goto v_reusejp_218_;
}
v_reusejp_218_:
{
return v___x_219_;
}
}
}
else
{
lean_object* v_a_222_; lean_object* v_fst_223_; lean_object* v_snd_224_; lean_object* v___x_226_; uint8_t v_isShared_227_; uint8_t v_isSharedCheck_283_; 
v_a_222_ = lean_ctor_get(v___x_213_, 0);
lean_inc(v_a_222_);
lean_dec_ref_known(v___x_213_, 1);
v_fst_223_ = lean_ctor_get(v_a_222_, 0);
v_snd_224_ = lean_ctor_get(v_a_222_, 1);
v_isSharedCheck_283_ = !lean_is_exclusive(v_a_222_);
if (v_isSharedCheck_283_ == 0)
{
v___x_226_ = v_a_222_;
v_isShared_227_ = v_isSharedCheck_283_;
goto v_resetjp_225_;
}
else
{
lean_inc(v_snd_224_);
lean_inc(v_fst_223_);
lean_dec(v_a_222_);
v___x_226_ = lean_box(0);
v_isShared_227_ = v_isSharedCheck_283_;
goto v_resetjp_225_;
}
v_resetjp_225_:
{
lean_object* v___x_228_; lean_object* v___x_229_; 
v___x_228_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__4));
v___x_229_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_over_135_, v___x_228_, v_snd_224_);
if (lean_obj_tag(v___x_229_) == 0)
{
lean_object* v_a_230_; lean_object* v___x_232_; uint8_t v_isShared_233_; uint8_t v_isSharedCheck_237_; 
lean_del_object(v___x_226_);
lean_dec(v_fst_223_);
lean_del_object(v___x_207_);
lean_dec(v_fst_204_);
lean_dec_ref(v_ctx_132_);
v_a_230_ = lean_ctor_get(v___x_229_, 0);
v_isSharedCheck_237_ = !lean_is_exclusive(v___x_229_);
if (v_isSharedCheck_237_ == 0)
{
v___x_232_ = v___x_229_;
v_isShared_233_ = v_isSharedCheck_237_;
goto v_resetjp_231_;
}
else
{
lean_inc(v_a_230_);
lean_dec(v___x_229_);
v___x_232_ = lean_box(0);
v_isShared_233_ = v_isSharedCheck_237_;
goto v_resetjp_231_;
}
v_resetjp_231_:
{
lean_object* v___x_235_; 
if (v_isShared_233_ == 0)
{
v___x_235_ = v___x_232_;
goto v_reusejp_234_;
}
else
{
lean_object* v_reuseFailAlloc_236_; 
v_reuseFailAlloc_236_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_236_, 0, v_a_230_);
v___x_235_ = v_reuseFailAlloc_236_;
goto v_reusejp_234_;
}
v_reusejp_234_:
{
return v___x_235_;
}
}
}
else
{
lean_object* v_a_238_; lean_object* v_fst_239_; lean_object* v_snd_240_; lean_object* v___x_242_; uint8_t v_isShared_243_; uint8_t v_isSharedCheck_282_; 
v_a_238_ = lean_ctor_get(v___x_229_, 0);
lean_inc(v_a_238_);
lean_dec_ref_known(v___x_229_, 1);
v_fst_239_ = lean_ctor_get(v_a_238_, 0);
v_snd_240_ = lean_ctor_get(v_a_238_, 1);
v_isSharedCheck_282_ = !lean_is_exclusive(v_a_238_);
if (v_isSharedCheck_282_ == 0)
{
v___x_242_ = v_a_238_;
v_isShared_243_ = v_isSharedCheck_282_;
goto v_resetjp_241_;
}
else
{
lean_inc(v_snd_240_);
lean_inc(v_fst_239_);
lean_dec(v_a_238_);
v___x_242_ = lean_box(0);
v_isShared_243_ = v_isSharedCheck_282_;
goto v_resetjp_241_;
}
v_resetjp_241_:
{
lean_object* v___x_244_; 
v___x_244_ = lp_TensorEngine_TensorEngine_Rules_ctxFactor(v_ctx_132_, v_snd_240_);
if (lean_obj_tag(v___x_244_) == 0)
{
lean_object* v_a_245_; lean_object* v___x_247_; uint8_t v_isShared_248_; uint8_t v_isSharedCheck_252_; 
lean_del_object(v___x_242_);
lean_dec(v_fst_239_);
lean_del_object(v___x_226_);
lean_dec(v_fst_223_);
lean_del_object(v___x_207_);
lean_dec(v_fst_204_);
v_a_245_ = lean_ctor_get(v___x_244_, 0);
v_isSharedCheck_252_ = !lean_is_exclusive(v___x_244_);
if (v_isSharedCheck_252_ == 0)
{
v___x_247_ = v___x_244_;
v_isShared_248_ = v_isSharedCheck_252_;
goto v_resetjp_246_;
}
else
{
lean_inc(v_a_245_);
lean_dec(v___x_244_);
v___x_247_ = lean_box(0);
v_isShared_248_ = v_isSharedCheck_252_;
goto v_resetjp_246_;
}
v_resetjp_246_:
{
lean_object* v___x_250_; 
if (v_isShared_248_ == 0)
{
v___x_250_ = v___x_247_;
goto v_reusejp_249_;
}
else
{
lean_object* v_reuseFailAlloc_251_; 
v_reuseFailAlloc_251_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_251_, 0, v_a_245_);
v___x_250_ = v_reuseFailAlloc_251_;
goto v_reusejp_249_;
}
v_reusejp_249_:
{
return v___x_250_;
}
}
}
else
{
lean_object* v_a_253_; lean_object* v_fst_254_; lean_object* v_snd_255_; lean_object* v___x_257_; uint8_t v_isShared_258_; uint8_t v_isSharedCheck_281_; 
v_a_253_ = lean_ctor_get(v___x_244_, 0);
lean_inc(v_a_253_);
lean_dec_ref_known(v___x_244_, 1);
v_fst_254_ = lean_ctor_get(v_a_253_, 0);
v_snd_255_ = lean_ctor_get(v_a_253_, 1);
v_isSharedCheck_281_ = !lean_is_exclusive(v_a_253_);
if (v_isSharedCheck_281_ == 0)
{
v___x_257_ = v_a_253_;
v_isShared_258_ = v_isSharedCheck_281_;
goto v_resetjp_256_;
}
else
{
lean_inc(v_snd_255_);
lean_inc(v_fst_254_);
lean_dec(v_a_253_);
v___x_257_ = lean_box(0);
v_isShared_258_ = v_isSharedCheck_281_;
goto v_resetjp_256_;
}
v_resetjp_256_:
{
lean_object* v___x_259_; lean_object* v___x_261_; 
v___x_259_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__5));
if (v_isShared_258_ == 0)
{
lean_ctor_set(v___x_257_, 1, v_fst_204_);
lean_ctor_set(v___x_257_, 0, v___x_259_);
v___x_261_ = v___x_257_;
goto v_reusejp_260_;
}
else
{
lean_object* v_reuseFailAlloc_280_; 
v_reuseFailAlloc_280_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_280_, 0, v___x_259_);
lean_ctor_set(v_reuseFailAlloc_280_, 1, v_fst_204_);
v___x_261_ = v_reuseFailAlloc_280_;
goto v_reusejp_260_;
}
v_reusejp_260_:
{
lean_object* v___x_262_; lean_object* v___x_264_; 
v___x_262_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__6));
if (v_isShared_243_ == 0)
{
lean_ctor_set(v___x_242_, 1, v_fst_223_);
lean_ctor_set(v___x_242_, 0, v___x_262_);
v___x_264_ = v___x_242_;
goto v_reusejp_263_;
}
else
{
lean_object* v_reuseFailAlloc_279_; 
v_reuseFailAlloc_279_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_279_, 0, v___x_262_);
lean_ctor_set(v_reuseFailAlloc_279_, 1, v_fst_223_);
v___x_264_ = v_reuseFailAlloc_279_;
goto v_reusejp_263_;
}
v_reusejp_263_:
{
lean_object* v___x_265_; lean_object* v___x_267_; 
v___x_265_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__7));
if (v_isShared_227_ == 0)
{
lean_ctor_set(v___x_226_, 1, v_fst_239_);
lean_ctor_set(v___x_226_, 0, v___x_265_);
v___x_267_ = v___x_226_;
goto v_reusejp_266_;
}
else
{
lean_object* v_reuseFailAlloc_278_; 
v_reuseFailAlloc_278_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_278_, 0, v___x_265_);
lean_ctor_set(v_reuseFailAlloc_278_, 1, v_fst_239_);
v___x_267_ = v_reuseFailAlloc_278_;
goto v_reusejp_266_;
}
v_reusejp_266_:
{
lean_object* v___x_268_; lean_object* v___x_270_; 
v___x_268_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__8));
if (v_isShared_208_ == 0)
{
lean_ctor_set(v___x_207_, 1, v_fst_254_);
lean_ctor_set(v___x_207_, 0, v___x_268_);
v___x_270_ = v___x_207_;
goto v_reusejp_269_;
}
else
{
lean_object* v_reuseFailAlloc_277_; 
v_reuseFailAlloc_277_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_277_, 0, v___x_268_);
lean_ctor_set(v_reuseFailAlloc_277_, 1, v_fst_254_);
v___x_270_ = v_reuseFailAlloc_277_;
goto v_reusejp_269_;
}
v_reusejp_269_:
{
lean_object* v___x_271_; lean_object* v___x_272_; lean_object* v___x_273_; lean_object* v___x_274_; lean_object* v___x_275_; lean_object* v___x_276_; 
v___x_271_ = lean_box(0);
v___x_272_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_272_, 0, v___x_270_);
lean_ctor_set(v___x_272_, 1, v___x_271_);
v___x_273_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_273_, 0, v___x_267_);
lean_ctor_set(v___x_273_, 1, v___x_272_);
v___x_274_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_274_, 0, v___x_264_);
lean_ctor_set(v___x_274_, 1, v___x_273_);
v___x_275_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_275_, 0, v___x_261_);
lean_ctor_set(v___x_275_, 1, v___x_274_);
lean_inc_ref(v___y_210_);
v___x_276_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___y_210_, v___x_275_, v_snd_255_);
lean_dec_ref_known(v___x_275_, 2);
return v___x_276_;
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
v___jp_284_:
{
lean_object* v___x_285_; 
v___x_285_ = lp_TensorEngine_TensorEngine_Rules_Claims_CONTRACT__SELF__DIAGONAL;
v___y_210_ = v___x_285_;
goto v___jp_209_;
}
v___jp_286_:
{
lean_object* v___x_288_; lean_object* v___x_289_; 
v___x_288_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__4));
v___x_289_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_over_135_, v___x_288_, v_snd_205_);
if (lean_obj_tag(v___x_289_) == 0)
{
lean_object* v_a_290_; lean_object* v___x_292_; uint8_t v_isShared_293_; uint8_t v_isSharedCheck_297_; 
lean_dec(v_fst_204_);
lean_dec_ref(v_ctx_132_);
lean_dec(v_xs_130_);
v_a_290_ = lean_ctor_get(v___x_289_, 0);
v_isSharedCheck_297_ = !lean_is_exclusive(v___x_289_);
if (v_isSharedCheck_297_ == 0)
{
v___x_292_ = v___x_289_;
v_isShared_293_ = v_isSharedCheck_297_;
goto v_resetjp_291_;
}
else
{
lean_inc(v_a_290_);
lean_dec(v___x_289_);
v___x_292_ = lean_box(0);
v_isShared_293_ = v_isSharedCheck_297_;
goto v_resetjp_291_;
}
v_resetjp_291_:
{
lean_object* v___x_295_; 
if (v_isShared_293_ == 0)
{
v___x_295_ = v___x_292_;
goto v_reusejp_294_;
}
else
{
lean_object* v_reuseFailAlloc_296_; 
v_reuseFailAlloc_296_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_296_, 0, v_a_290_);
v___x_295_ = v_reuseFailAlloc_296_;
goto v_reusejp_294_;
}
v_reusejp_294_:
{
return v___x_295_;
}
}
}
else
{
lean_object* v_a_298_; lean_object* v_fst_299_; lean_object* v_snd_300_; lean_object* v___x_302_; uint8_t v_isShared_303_; uint8_t v_isSharedCheck_358_; 
v_a_298_ = lean_ctor_get(v___x_289_, 0);
lean_inc(v_a_298_);
lean_dec_ref_known(v___x_289_, 1);
v_fst_299_ = lean_ctor_get(v_a_298_, 0);
v_snd_300_ = lean_ctor_get(v_a_298_, 1);
v_isSharedCheck_358_ = !lean_is_exclusive(v_a_298_);
if (v_isSharedCheck_358_ == 0)
{
v___x_302_ = v_a_298_;
v_isShared_303_ = v_isSharedCheck_358_;
goto v_resetjp_301_;
}
else
{
lean_inc(v_snd_300_);
lean_inc(v_fst_299_);
lean_dec(v_a_298_);
v___x_302_ = lean_box(0);
v_isShared_303_ = v_isSharedCheck_358_;
goto v_resetjp_301_;
}
v_resetjp_301_:
{
lean_object* v___x_304_; lean_object* v___x_305_; lean_object* v___x_306_; 
v___x_304_ = lean_unsigned_to_nat(1u);
v___x_305_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__3));
v___x_306_ = lp_TensorEngine_TensorEngine_Rules_nth___redArg(v_xs_130_, v___x_304_, v___x_305_, v_snd_300_);
lean_dec(v_xs_130_);
if (lean_obj_tag(v___x_306_) == 0)
{
lean_object* v_a_307_; lean_object* v___x_309_; uint8_t v_isShared_310_; uint8_t v_isSharedCheck_314_; 
lean_del_object(v___x_302_);
lean_dec(v_fst_299_);
lean_dec(v_fst_204_);
lean_dec_ref(v_ctx_132_);
v_a_307_ = lean_ctor_get(v___x_306_, 0);
v_isSharedCheck_314_ = !lean_is_exclusive(v___x_306_);
if (v_isSharedCheck_314_ == 0)
{
v___x_309_ = v___x_306_;
v_isShared_310_ = v_isSharedCheck_314_;
goto v_resetjp_308_;
}
else
{
lean_inc(v_a_307_);
lean_dec(v___x_306_);
v___x_309_ = lean_box(0);
v_isShared_310_ = v_isSharedCheck_314_;
goto v_resetjp_308_;
}
v_resetjp_308_:
{
lean_object* v___x_312_; 
if (v_isShared_310_ == 0)
{
v___x_312_ = v___x_309_;
goto v_reusejp_311_;
}
else
{
lean_object* v_reuseFailAlloc_313_; 
v_reuseFailAlloc_313_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_313_, 0, v_a_307_);
v___x_312_ = v_reuseFailAlloc_313_;
goto v_reusejp_311_;
}
v_reusejp_311_:
{
return v___x_312_;
}
}
}
else
{
lean_object* v_a_315_; lean_object* v_fst_316_; lean_object* v_snd_317_; lean_object* v___x_319_; uint8_t v_isShared_320_; uint8_t v_isSharedCheck_357_; 
v_a_315_ = lean_ctor_get(v___x_306_, 0);
lean_inc(v_a_315_);
lean_dec_ref_known(v___x_306_, 1);
v_fst_316_ = lean_ctor_get(v_a_315_, 0);
v_snd_317_ = lean_ctor_get(v_a_315_, 1);
v_isSharedCheck_357_ = !lean_is_exclusive(v_a_315_);
if (v_isSharedCheck_357_ == 0)
{
v___x_319_ = v_a_315_;
v_isShared_320_ = v_isSharedCheck_357_;
goto v_resetjp_318_;
}
else
{
lean_inc(v_snd_317_);
lean_inc(v_fst_316_);
lean_dec(v_a_315_);
v___x_319_ = lean_box(0);
v_isShared_320_ = v_isSharedCheck_357_;
goto v_resetjp_318_;
}
v_resetjp_318_:
{
lean_object* v___x_321_; 
v___x_321_ = lp_TensorEngine_TensorEngine_Rules_ctxFactor(v_ctx_132_, v_snd_317_);
if (lean_obj_tag(v___x_321_) == 0)
{
lean_object* v_a_322_; lean_object* v___x_324_; uint8_t v_isShared_325_; uint8_t v_isSharedCheck_329_; 
lean_del_object(v___x_319_);
lean_dec(v_fst_316_);
lean_del_object(v___x_302_);
lean_dec(v_fst_299_);
lean_dec(v_fst_204_);
v_a_322_ = lean_ctor_get(v___x_321_, 0);
v_isSharedCheck_329_ = !lean_is_exclusive(v___x_321_);
if (v_isSharedCheck_329_ == 0)
{
v___x_324_ = v___x_321_;
v_isShared_325_ = v_isSharedCheck_329_;
goto v_resetjp_323_;
}
else
{
lean_inc(v_a_322_);
lean_dec(v___x_321_);
v___x_324_ = lean_box(0);
v_isShared_325_ = v_isSharedCheck_329_;
goto v_resetjp_323_;
}
v_resetjp_323_:
{
lean_object* v___x_327_; 
if (v_isShared_325_ == 0)
{
v___x_327_ = v___x_324_;
goto v_reusejp_326_;
}
else
{
lean_object* v_reuseFailAlloc_328_; 
v_reuseFailAlloc_328_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_328_, 0, v_a_322_);
v___x_327_ = v_reuseFailAlloc_328_;
goto v_reusejp_326_;
}
v_reusejp_326_:
{
return v___x_327_;
}
}
}
else
{
lean_object* v_a_330_; lean_object* v_fst_331_; lean_object* v_snd_332_; lean_object* v___x_334_; uint8_t v_isShared_335_; uint8_t v_isSharedCheck_356_; 
v_a_330_ = lean_ctor_get(v___x_321_, 0);
lean_inc(v_a_330_);
lean_dec_ref_known(v___x_321_, 1);
v_fst_331_ = lean_ctor_get(v_a_330_, 0);
v_snd_332_ = lean_ctor_get(v_a_330_, 1);
v_isSharedCheck_356_ = !lean_is_exclusive(v_a_330_);
if (v_isSharedCheck_356_ == 0)
{
v___x_334_ = v_a_330_;
v_isShared_335_ = v_isSharedCheck_356_;
goto v_resetjp_333_;
}
else
{
lean_inc(v_snd_332_);
lean_inc(v_fst_331_);
lean_dec(v_a_330_);
v___x_334_ = lean_box(0);
v_isShared_335_ = v_isSharedCheck_356_;
goto v_resetjp_333_;
}
v_resetjp_333_:
{
lean_object* v___x_336_; lean_object* v___x_338_; 
v___x_336_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__7));
if (v_isShared_335_ == 0)
{
lean_ctor_set(v___x_334_, 1, v_fst_299_);
lean_ctor_set(v___x_334_, 0, v___x_336_);
v___x_338_ = v___x_334_;
goto v_reusejp_337_;
}
else
{
lean_object* v_reuseFailAlloc_355_; 
v_reuseFailAlloc_355_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_355_, 0, v___x_336_);
lean_ctor_set(v_reuseFailAlloc_355_, 1, v_fst_299_);
v___x_338_ = v_reuseFailAlloc_355_;
goto v_reusejp_337_;
}
v_reusejp_337_:
{
lean_object* v___x_339_; lean_object* v___x_341_; 
v___x_339_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__9));
if (v_isShared_320_ == 0)
{
lean_ctor_set(v___x_319_, 1, v_fst_204_);
lean_ctor_set(v___x_319_, 0, v___x_339_);
v___x_341_ = v___x_319_;
goto v_reusejp_340_;
}
else
{
lean_object* v_reuseFailAlloc_354_; 
v_reuseFailAlloc_354_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_354_, 0, v___x_339_);
lean_ctor_set(v_reuseFailAlloc_354_, 1, v_fst_204_);
v___x_341_ = v_reuseFailAlloc_354_;
goto v_reusejp_340_;
}
v_reusejp_340_:
{
lean_object* v___x_342_; lean_object* v___x_344_; 
v___x_342_ = ((lean_object*)(lp_TensorEngine_List_mapM_loop___at___00TensorEngine_Rules_forwardPrim_spec__0___closed__0));
if (v_isShared_303_ == 0)
{
lean_ctor_set(v___x_302_, 1, v_fst_316_);
lean_ctor_set(v___x_302_, 0, v___x_342_);
v___x_344_ = v___x_302_;
goto v_reusejp_343_;
}
else
{
lean_object* v_reuseFailAlloc_353_; 
v_reuseFailAlloc_353_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_353_, 0, v___x_342_);
lean_ctor_set(v_reuseFailAlloc_353_, 1, v_fst_316_);
v___x_344_ = v_reuseFailAlloc_353_;
goto v_reusejp_343_;
}
v_reusejp_343_:
{
lean_object* v___x_345_; lean_object* v___x_346_; lean_object* v___x_347_; lean_object* v___x_348_; lean_object* v___x_349_; lean_object* v___x_350_; lean_object* v___x_351_; lean_object* v___x_352_; 
v___x_345_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__8));
v___x_346_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_346_, 0, v___x_345_);
lean_ctor_set(v___x_346_, 1, v_fst_331_);
v___x_347_ = lean_box(0);
v___x_348_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_348_, 0, v___x_346_);
lean_ctor_set(v___x_348_, 1, v___x_347_);
v___x_349_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_349_, 0, v___x_344_);
lean_ctor_set(v___x_349_, 1, v___x_348_);
v___x_350_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_350_, 0, v___x_341_);
lean_ctor_set(v___x_350_, 1, v___x_349_);
v___x_351_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_351_, 0, v___x_338_);
lean_ctor_set(v___x_351_, 1, v___x_350_);
lean_inc_ref(v___y_287_);
v___x_352_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___y_287_, v___x_351_, v_snd_332_);
lean_dec_ref_known(v___x_351_, 2);
return v___x_352_;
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
v___jp_148_:
{
lean_object* v___x_151_; lean_object* v_a_152_; lean_object* v_snd_153_; lean_object* v___x_155_; uint8_t v_isShared_156_; uint8_t v_isSharedCheck_184_; 
v___x_151_ = lp_TensorEngine_TensorEngine_Rules_bounded(v_____do__lift_149_, v___y_150_);
v_a_152_ = lean_ctor_get(v___x_151_, 0);
lean_inc(v_a_152_);
lean_dec_ref(v___x_151_);
v_snd_153_ = lean_ctor_get(v_a_152_, 1);
v_isSharedCheck_184_ = !lean_is_exclusive(v_a_152_);
if (v_isSharedCheck_184_ == 0)
{
lean_object* v_unused_185_; 
v_unused_185_ = lean_ctor_get(v_a_152_, 0);
lean_dec(v_unused_185_);
v___x_155_ = v_a_152_;
v_isShared_156_ = v_isSharedCheck_184_;
goto v_resetjp_154_;
}
else
{
lean_inc(v_snd_153_);
lean_dec(v_a_152_);
v___x_155_ = lean_box(0);
v_isShared_156_ = v_isSharedCheck_184_;
goto v_resetjp_154_;
}
v_resetjp_154_:
{
lean_object* v___x_157_; lean_object* v___x_158_; 
v___x_157_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__0));
v___x_158_ = lp_TensorEngine_TensorEngine_Rules_need___redArg(v_keys_136_, v___x_157_, v_snd_153_);
if (lean_obj_tag(v___x_158_) == 0)
{
lean_object* v_a_159_; lean_object* v___x_161_; uint8_t v_isShared_162_; uint8_t v_isSharedCheck_166_; 
lean_del_object(v___x_155_);
v_a_159_ = lean_ctor_get(v___x_158_, 0);
v_isSharedCheck_166_ = !lean_is_exclusive(v___x_158_);
if (v_isSharedCheck_166_ == 0)
{
v___x_161_ = v___x_158_;
v_isShared_162_ = v_isSharedCheck_166_;
goto v_resetjp_160_;
}
else
{
lean_inc(v_a_159_);
lean_dec(v___x_158_);
v___x_161_ = lean_box(0);
v_isShared_162_ = v_isSharedCheck_166_;
goto v_resetjp_160_;
}
v_resetjp_160_:
{
lean_object* v___x_164_; 
if (v_isShared_162_ == 0)
{
v___x_164_ = v___x_161_;
goto v_reusejp_163_;
}
else
{
lean_object* v_reuseFailAlloc_165_; 
v_reuseFailAlloc_165_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v_reuseFailAlloc_165_, 0, v_a_159_);
v___x_164_ = v_reuseFailAlloc_165_;
goto v_reusejp_163_;
}
v_reusejp_163_:
{
return v___x_164_;
}
}
}
else
{
lean_object* v_a_167_; lean_object* v_fst_168_; lean_object* v_snd_169_; lean_object* v___x_171_; uint8_t v_isShared_172_; uint8_t v_isSharedCheck_183_; 
v_a_167_ = lean_ctor_get(v___x_158_, 0);
lean_inc(v_a_167_);
lean_dec_ref_known(v___x_158_, 1);
v_fst_168_ = lean_ctor_get(v_a_167_, 0);
v_snd_169_ = lean_ctor_get(v_a_167_, 1);
v_isSharedCheck_183_ = !lean_is_exclusive(v_a_167_);
if (v_isSharedCheck_183_ == 0)
{
v___x_171_ = v_a_167_;
v_isShared_172_ = v_isSharedCheck_183_;
goto v_resetjp_170_;
}
else
{
lean_inc(v_snd_169_);
lean_inc(v_fst_168_);
lean_dec(v_a_167_);
v___x_171_ = lean_box(0);
v_isShared_172_ = v_isSharedCheck_183_;
goto v_resetjp_170_;
}
v_resetjp_170_:
{
lean_object* v___x_173_; lean_object* v___x_174_; lean_object* v___x_176_; 
v___x_173_ = lp_TensorEngine_TensorEngine_Rules_Claims_SINK__SOFTMAX__NORMALISATION;
v___x_174_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_forwardPrim___closed__1));
if (v_isShared_172_ == 0)
{
lean_ctor_set(v___x_171_, 1, v_fst_168_);
lean_ctor_set(v___x_171_, 0, v___x_174_);
v___x_176_ = v___x_171_;
goto v_reusejp_175_;
}
else
{
lean_object* v_reuseFailAlloc_182_; 
v_reuseFailAlloc_182_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_182_, 0, v___x_174_);
lean_ctor_set(v_reuseFailAlloc_182_, 1, v_fst_168_);
v___x_176_ = v_reuseFailAlloc_182_;
goto v_reusejp_175_;
}
v_reusejp_175_:
{
lean_object* v___x_177_; lean_object* v___x_179_; 
v___x_177_ = lean_box(0);
if (v_isShared_156_ == 0)
{
lean_ctor_set_tag(v___x_155_, 1);
lean_ctor_set(v___x_155_, 1, v___x_177_);
lean_ctor_set(v___x_155_, 0, v___x_176_);
v___x_179_ = v___x_155_;
goto v_reusejp_178_;
}
else
{
lean_object* v_reuseFailAlloc_181_; 
v_reuseFailAlloc_181_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_181_, 0, v___x_176_);
lean_ctor_set(v_reuseFailAlloc_181_, 1, v___x_177_);
v___x_179_ = v_reuseFailAlloc_181_;
goto v_reusejp_178_;
}
v_reusejp_178_:
{
lean_object* v___x_180_; 
v___x_180_ = lp_TensorEngine_TensorEngine_Rules_Claim_exponent(v___x_173_, v___x_179_, v_snd_169_);
lean_dec_ref(v___x_179_);
return v___x_180_;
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
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_AttendMeanPlusNoise(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_ContractInitForward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_ContractSelfDiagonal(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_ConvexMeanPlusNoise(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_DeltaRuleContraction(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_DeltaRuleUnroll(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_DepthmixConvexBound(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_DepthmixMean(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_DropoutForward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_HyperDepthBound(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_RouteForward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_ShortconvWindow(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_SinkSoftmaxNormalisation(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_SinkhornExecuted(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_WeightedSumCoherent(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_WeightedSumOrthogonal(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Gen(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Rules_Forward(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Rules_Claims_AttendMeanPlusNoise(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_ContractInitForward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_ContractSelfDiagonal(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_ConvexMeanPlusNoise(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_DeltaRuleContraction(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_DeltaRuleUnroll(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_DepthmixConvexBound(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_DepthmixMean(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_DropoutForward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_HyperDepthBound(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_RouteForward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_ShortconvWindow(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_SinkSoftmaxNormalisation(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_SinkhornExecuted(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_WeightedSumCoherent(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_WeightedSumOrthogonal(builtin);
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
