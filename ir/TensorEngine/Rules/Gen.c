// Lean compiler output
// Module: TensorEngine.Rules.Gen
// Imports: public import Init public meta import Init public import TensorEngine.Rules.Lang public import TensorEngine.Rules.Claims.ActBackward public import TensorEngine.Rules.Claims.ActBoundedForward public import TensorEngine.Rules.Claims.ActHardsigmoidForward public import TensorEngine.Rules.Claims.ActLipschitz public import TensorEngine.Rules.Claims.ActReluForward public import TensorEngine.Rules.Claims.ActSigmoidForward public import TensorEngine.Rules.Claims.ActSoftplusBackward public import TensorEngine.Rules.Claims.ActSoftplusForward public import TensorEngine.Rules.Claims.ActSoftplusLipschitz public import TensorEngine.Rules.Claims.AddBackward public import TensorEngine.Rules.Claims.AddBound public import TensorEngine.Rules.Claims.AddForward public import TensorEngine.Rules.Claims.BoundedDecayForward public import TensorEngine.Rules.Claims.BroadcastBackwardSum public import TensorEngine.Rules.Claims.ExpandForward public import TensorEngine.Rules.Claims.GainBackward public import TensorEngine.Rules.Claims.GainDelta public import TensorEngine.Rules.Claims.GainForward public import TensorEngine.Rules.Claims.GainParamGradient public import TensorEngine.Rules.Claims.KeymaskRestriction public import TensorEngine.Rules.Claims.L2NormBackward public import TensorEngine.Rules.Claims.L2NormOutput public import TensorEngine.Rules.Claims.LerpBackward public import TensorEngine.Rules.Claims.LerpDelta public import TensorEngine.Rules.Claims.LerpForward public import TensorEngine.Rules.Claims.LinearBackwardAligned public import TensorEngine.Rules.Claims.LinearBackwardRandom public import TensorEngine.Rules.Claims.LinearInitCoherent public import TensorEngine.Rules.Claims.LinearLookup public import TensorEngine.Rules.Claims.LinearZeroInitGrown public import TensorEngine.Rules.Claims.MulBackward public import TensorEngine.Rules.Claims.MulForward public import TensorEngine.Rules.Claims.NormalizedResidualBackward public import TensorEngine.Rules.Claims.NormalizedResidualForward public import TensorEngine.Rules.Claims.ReshapeBackwardScatter public import TensorEngine.Rules.Claims.ReshapeForward public import TensorEngine.Rules.Claims.ResidualBackward public import TensorEngine.Rules.Claims.ResidualDepthBound public import TensorEngine.Rules.Claims.ResidualForward public import TensorEngine.Rules.Claims.RmsNormBackward public import TensorEngine.Rules.Claims.RmsNormOutput public import TensorEngine.Rules.Claims.RopeRotation public import TensorEngine.Rules.Claims.RoutedEffectivePositions public import TensorEngine.Rules.Claims.SoftmaxDerivative public import TensorEngine.Rules.Claims.SoftmaxUniformInit public import TensorEngine.Rules.Claims.SparseAlignedSum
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
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_SOFTMAX__DERIVATIVE;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_SOFTMAX__UNIFORM__INIT;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_GAIN__BACKWARD;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_GAIN__FORWARD;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ROUTED__EFFECTIVE__POSITIONS;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_SPARSE__ALIGNED__SUM;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__SOFTPLUS__FORWARD;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__SIGMOID__FORWARD;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__HARDSIGMOID__FORWARD;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_BROADCAST__BACKWARD__SUM;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ADD__BACKWARD;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ADD__BOUND;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ADD__FORWARD;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ROPE__ROTATION;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_L2__NORM__OUTPUT;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__BACKWARD;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_GAIN__PARAM__GRADIENT;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_BOUNDED__DECAY__FORWARD;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_NORMALIZED__RESIDUAL__BACKWARD;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__DEPTH__BOUND;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_NORMALIZED__RESIDUAL__FORWARD;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_RMS__NORM__BACKWARD;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_L2__NORM__BACKWARD;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_RMS__NORM__OUTPUT;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LINEAR__LOOKUP;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LINEAR__BACKWARD__ALIGNED;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LINEAR__BACKWARD__RANDOM;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LINEAR__INIT__FORWARD;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LINEAR__INIT__COHERENT;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LINEAR__ZERO__INIT__GROWN;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__BACKWARD;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_LERP__FORWARD;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_GAIN__DELTA;
uint8_t lean_string_dec_eq(lean_object*, lean_object*);
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_EXPAND__FORWARD;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_RESHAPE__BACKWARD__SCATTER;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_RESHAPE__FORWARD;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__SOFTPLUS__LIPSCHITZ;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_MUL__BACKWARD;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_MUL__DELTA;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_MUL__FORWARD;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_KEYMASK__RESTRICTION;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__SOFTPLUS__BACKWARD;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__BACKWARD;
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Claims_ACT__BOUNDED__FORWARD;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedMembers___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 2}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(12, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedMembers___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedMembers___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedMembers___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 22, .m_capacity = 22, .m_length = 21, .m_data = "the parameter's group"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedMembers___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedMembers___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedMembers___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 17}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedMembers___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedMembers___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedMembers___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedMembers___closed__2_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedMembers = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedMembers___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedActive___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 2}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(13, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedActive___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedActive___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedActive___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 46, .m_capacity = 46, .m_length = 45, .m_data = "the members a routed group's gradient reaches"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedActive___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedActive___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedActive___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 17}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedActive___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedActive___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedActive___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedActive___closed__2_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedActive = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedActive___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearDensePositions___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 3}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(0, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDensePositions___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDensePositions___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearDensePositions___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 12}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDensePositions___closed__0_value),((lean_object*)(((size_t)(4) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDensePositions___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDensePositions___closed__1_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDensePositions = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDensePositions___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 3}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(1, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 2}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(11, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 4}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__2_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 3}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(4, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 4}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__5_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__6_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__7_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "positions"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__8_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "top"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__9_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "members"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__10_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__10_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__1_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__11_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__9_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__4_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__11_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__12_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__8_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDensePositions___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__12_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__13_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__14;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__15;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__16;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__17;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearBackwardPositions___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 3}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(2, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackwardPositions___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackwardPositions___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearBackwardPositions___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackwardPositions___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackwardPositions;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 2}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(0, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "sigma"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "fan_out"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 2}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(6, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 6}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedMembers___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "g"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 2}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(3, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__7_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "factor"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__8_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 2}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(4, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__9_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__8_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__9_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__10_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__7_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__10_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__11_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__5_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__11_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__12_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__12_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__13_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__14;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__15;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 2}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(2, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__16 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__16_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__16_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__17_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 4}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__17_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__18_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 0}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(2, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__19 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__19_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "training"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__20 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__20_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__20_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__21 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__21_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__19_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__21_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__22 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__22_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 6}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__22_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__23 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__23_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__18_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__23_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__24 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__24_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "active"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__25 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__25_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "total"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__26 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__26_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "x"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__27 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__27_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__28_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__27_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__7_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__28 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__28_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__26_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedMembers___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__28_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__29 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__29_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__30_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__25_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedActive___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__29_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__30 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__30_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__31_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__31;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__32_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__32;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__33_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__33;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__34_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 2}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(5, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__34 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__34_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__35_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 0}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(0, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__35 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__35_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 2}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(14, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__36 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__36_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__37_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__37;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__38_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__38;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__39_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__39;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__40_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__40;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__41_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__41;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 17}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__2_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__0_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__7_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__2_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__3;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__4_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__5;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearUsedFanIn___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 1}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(4, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearUsedFanIn___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearUsedFanIn___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearUsedFanIn___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 15}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearUsedFanIn___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__4_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__34_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearUsedFanIn___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearUsedFanIn___closed__1_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearUsedFanIn = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearUsedFanIn___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearFanOut___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 15}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearUsedFanIn___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__34_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearFanOut___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearFanOut___closed__0_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearFanOut = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearFanOut___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearFanIn___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 1}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(3, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearFanIn___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearFanIn___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_linearFanIn___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "fan_in"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearFanIn___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearFanIn___closed__1_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearFanIn___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearFanIn___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearFanIn___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearFanIn___closed__3;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearFanIn;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearGains___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearGains___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearGains;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearFanOut___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__11_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__1_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__3;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 2}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(10, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 4}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__5_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__26_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__4_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__28_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__7_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__25_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__4_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__7_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__8_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__10;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__11;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 7}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearFanOut___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__12_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__13;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__14;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "aligned"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__15_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__15_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__16 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__16_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__35_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__16_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__17_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "grown"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__18_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__18_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__16_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__19 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__19_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__20;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 6}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__7_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__9_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__21 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__21_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 6}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__21_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__16_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__22 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__22_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__23_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__23;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__24_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__24;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__25_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__25;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__26_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__26;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__27_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__27;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__28_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__28;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "gain"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__27_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__10_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__2_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__4;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__5;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 1}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(1, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__6_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__7;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__8;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__10;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__11;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__12;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearForward;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "updates"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__1;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "random"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 2}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(15, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__3_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__4;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__5;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__6_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__7;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__8;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 0}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(3, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__9_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "shared"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__10_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__10_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__11_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__9_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__11_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__12_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "local"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__13_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 19}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__2_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__14_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 23}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__13_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__14_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__15_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 15}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__12_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__15_value),((lean_object*)(((size_t)(5) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__16 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__16_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 2}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(1, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__17_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 19}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__18_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 6}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__17_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__18_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__19 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__19_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 6}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__19_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__20 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__20_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 15}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__12_value),((lean_object*)(((size_t)(5) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__14_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__21 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__21_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 9}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__20_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__21_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__22 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__22_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 6}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__16_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__18_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__23 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__23_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 6}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__23_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__6_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__24 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__24_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 9}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__22_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__24_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__25 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__25_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 24}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__16_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__25_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__26 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__26_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__27_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__27;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__28_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__28;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_linearParamActivation___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 6}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__9_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearParamActivation___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearParamActivation___closed__0_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linearParamActivation = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearParamActivation___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_normGain___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 1}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(0, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_normGain___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_normGain___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_normGain___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 22, .m_capacity = 22, .m_length = 21, .m_data = "the norm gain's sigma"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_normGain___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_normGain___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_normGain___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 17}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_normGain___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_normGain___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_normGain___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_normGain___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 15}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_normGain___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_normGain___closed__2_value),((lean_object*)(((size_t)(4) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_normGain___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_normGain___closed__3_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_normGain = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_normGain___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 0}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(5, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "l2"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__1_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__2_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "size"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 2}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(9, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__4_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__5_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__0_value),((lean_object*)(((size_t)(4) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__6_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__7_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__8;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__10;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_normL2Length___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_normL2Length___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_normL2Length;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_normOutput___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_normGain___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_normOutput___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_normOutput___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_normOutput___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_normOutput___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_normOutput___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_normOutput___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_normOutput___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_normOutput___closed__3;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_normOutput;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_residualBranchFactor___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 1}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(5, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residualBranchFactor___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residualBranchFactor___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_residualBranchFactor___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 17, .m_capacity = 17, .m_length = 16, .m_data = "the step's sigma"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residualBranchFactor___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residualBranchFactor___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_residualBranchFactor___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 17}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residualBranchFactor___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residualBranchFactor___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residualBranchFactor___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_residualBranchFactor___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 6}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__9_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residualBranchFactor___closed__2_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residualBranchFactor___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residualBranchFactor___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_residualBranchFactor___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 15}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residualBranchFactor___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residualBranchFactor___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__9_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residualBranchFactor___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residualBranchFactor___closed__4_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residualBranchFactor = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residualBranchFactor___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_softmaxVisible___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 3}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(5, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_softmaxVisible___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_softmaxVisible___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_softmaxVisible___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "attrs[keys]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_softmaxVisible___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_softmaxVisible___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_softmaxVisible___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 17}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_softmaxVisible___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_softmaxVisible___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_softmaxVisible___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_softmaxVisible___closed__2_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_softmaxVisible = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_softmaxVisible___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 0}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(4, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "bounded_decay"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "gelu"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "gelu_tanh"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "hardsigmoid"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__4_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "hardswish"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "relu6"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__6_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "sigmoid"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__7_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "silu"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__8_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "sin"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__9_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "softplus"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__10_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "sqrt_softplus"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__11_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "tanh"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__12_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__12_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__13_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__11_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__13_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__14_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__10_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__14_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__15_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__9_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__15_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__16 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__16_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__8_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__16_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__17_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__7_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__17_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__18_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__18_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__19 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__19_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__5_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__19_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__20 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__20_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__4_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__20_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__21 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__21_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__21_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__22 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__22_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__22_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__23 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__23_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__23_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__24 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__24_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__24_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__25 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__25_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 22}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__1_value),((lean_object*)(((size_t)(4) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(1, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__26 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__26_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 15}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__25_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__26_value),((lean_object*)(((size_t)(5) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__27 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__27_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__28_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__1_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__28 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__28_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__27_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__1_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__29 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__29_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__30_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__30;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__31_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__8_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__13_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__31 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__31_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__32_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__31_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__32 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__32_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__33_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__5_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__32_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__33 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__33_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__34_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__33_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__34 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__34_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__35_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__35;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "identity"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__36 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__36_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__37_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__9_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__37 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__37_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__38_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__36_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__37_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__38 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__38_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__39_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__38_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__39 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__39_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__40_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__40 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__40_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__41_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__41;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__42_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "relu"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__42 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__42_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__43_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__42_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__43 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__43_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__44_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__44;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__45_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__7_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__45 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__45_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__46_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__46;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__47_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__11_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__47 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__47_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__48_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__10_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__47_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__48 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__48_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__49_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__49;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__50_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__50;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__51_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__51;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__52_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__52;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__53_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__53;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__54_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__54;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__55_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__55;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__56_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__56;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__57_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__57;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__58_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__58;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__59_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__6_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__59 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__59_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__60_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 20}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__6_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__60 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__60_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__61_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 15}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__59_value),((lean_object*)(((size_t)(5) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__60_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__61 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__61_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__62_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 15}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__25_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__61_value),((lean_object*)(((size_t)(5) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__62 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__62_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__63_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__9_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__13_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__63 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__63_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__64_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__8_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__63_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__64 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__64_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__65_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__7_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__64_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__65 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__65_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__66_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__65_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__66 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__66_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__67_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__42_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__66_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__67 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__67_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__68_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__36_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__67_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__68 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__68_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__69_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__5_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__68_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__69 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__69_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__70_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__4_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__69_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__70 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__70_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__71_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__70_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__71 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__71_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__72_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__71_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__72 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__72_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__73_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__72_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__73 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__73_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__74_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "dx"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__74 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__74_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__75_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__74_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__6_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__75 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__75_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__76_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__76;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__77_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__77;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__78_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__78;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__79_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__79;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__80_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__80;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__81_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__81;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__82_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__7_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__82 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__82_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__83_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__83;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__84_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__84;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__85_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__85;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__86_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__86;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__87_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__87;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__88_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__88;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__89_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__89;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_act;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "a"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "b"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__2_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__3_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__4_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__5;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__6_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__7_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__7_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__8_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__10;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__11;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__12;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__13;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_add;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 17}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__16_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__18_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 12}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__1_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__2_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__3_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__4;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 15}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_normGain___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__17_value),((lean_object*)(((size_t)(5) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__5_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__6_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__7_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__8;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 2}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(16, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__9_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__9_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__10_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "copies"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__11_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 2}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(7, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__12_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 7}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__12_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__13_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "mean"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__14_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "noise"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__15_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__15_value),((lean_object*)(((size_t)(4) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__16 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__16_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__14_value),((lean_object*)(((size_t)(4) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__16_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__17_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__11_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__13_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__17_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__18_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__19_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__19;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__20;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__21_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__21;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__22_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__22;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__23_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__23;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__24_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__24;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__25_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__25;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__26_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__26;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__27_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__27;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_bias;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__0;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__27_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__6_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__1_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__2;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 1}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(7, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__22_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 2}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(8, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 7}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__12_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__5_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__15_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__7_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__7_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__14_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__7_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__7_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__8_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__11_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__8_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__9_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__10;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__11;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__12;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__13;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__14;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__15;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_expand;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__29_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__1;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "mu"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__18_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__16_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__27_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__3_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__17_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__74_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__5_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__6_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__7_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__8;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__10;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__27_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__17_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__11_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__11_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__13_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__11_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__12_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__13;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__14;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__15;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__16;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__17;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__18_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__18;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__19_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__19;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__20;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__21_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__21;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_gain;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_grouped___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 1}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(6, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_grouped___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_grouped___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_grouped___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_grouped___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_grouped___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_grouped___closed__2;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_grouped___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearParamActivation___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_grouped___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_grouped___closed__3_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_grouped___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_grouped___closed__4;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_grouped;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_keymask___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_keymask___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_keymask___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_keymask___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_keymask___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_keymask___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_keymask___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_keymask___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_keymask___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_keymask___closed__4;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_keymask;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__1_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__2;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "da"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "db"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__3_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__5_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__17_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__6_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__7_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__7_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__8_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__4_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__8_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__9_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__9_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__10_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__11;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__12;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__13;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__14;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__15;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 9}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__2_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__16 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__16_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 10}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__16_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__17_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__27_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__17_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__17_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__18_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__11_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__13_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__18_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__19 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__19_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__20;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__21_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__21;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__22_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__22;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__23_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__23;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__24_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__24;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__25_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__25;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__26_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__26;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__27_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__27;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__28_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__28;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_lerp;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linear___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linear___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_linear___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linear___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_linear;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__0;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__4_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__6_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__2_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__3_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__4_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__5;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "other"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__2_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__7_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__7_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__7_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__8_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__9;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__1_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__10_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__7_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__10_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__11_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__12;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__13;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__14;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__15;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_mul;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__1;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 19}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 6}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__6_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 7}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 11}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__4_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__2_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 15}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__59_value),((lean_object*)(((size_t)(5) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__5_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 9}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__5_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__7_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__8;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__4_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__5_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__29_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__9_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_normGain___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__9_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__10_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__7_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__10_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__11_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__12;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_normGain___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__29_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__13_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__7_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__13_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__14_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__15;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__16;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__17;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__18_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__18;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__19_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__19;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__20;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__21_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__21;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__22_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__22;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__23_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__23;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__24_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__24;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__25_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__25;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__26_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__26;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__27_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__27;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__28_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__28;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_norm;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_offset___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__1_value),((lean_object*)(((size_t)(4) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_offset___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_offset___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_offset___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_offset___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_offset___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_offset___closed__1_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_offset___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_offset___closed__2;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_offset___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__6_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_offset___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_offset___closed__3_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_offset___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_offset___closed__4;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_offset___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_offset___closed__5;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_offset;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 3}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(6, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "attrs[size]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 17}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "independent"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__3_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 26}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 6}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__5_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 6}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__9_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__7_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__15_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__8_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 26}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__8_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__9_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 6}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__9_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__10_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 6}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__10_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__9_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__11_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 15}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__59_value),((lean_object*)(((size_t)(5) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__11_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__12_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__21_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__13_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*4 + 0, .m_other = 4, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__7_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__12_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__13_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__14_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__14_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__1;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__12_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__5_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "output_size"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "input_size"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__4_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__5_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__12_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__5_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__7_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__6_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__7_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__8;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 93, .m_capacity = 93, .m_length = 92, .m_data = "{name}: the scatter backward needs an injective selection, but the output outgrows the input"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__9_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 21}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__9_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__10_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__11;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__12;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__13;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_reshape;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__0;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "kept"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "stream"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "depth"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 3}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(3, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__4_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "branch"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__5_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__2_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__4_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__6_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__7_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__8_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__9_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__7_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__8_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__8_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__9_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__10;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(2) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__11_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__12;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 1}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(2, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__13_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 26}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__4_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__8_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__14_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 6}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__9_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__14_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__15_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 6}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__15_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__2_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__16 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__16_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 7}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__16_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__17_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__18_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__18;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__19_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__19;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__20;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 19}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__21 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__21_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__22_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__22;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__23_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__23;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__24_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__24;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "over_depth"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__25 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__25_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 0}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(1, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__26 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__26_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 26}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__4_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__26_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__27 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__27_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__28_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 19}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__25_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__28 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__28_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 6}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residualBranchFactor___closed__4_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__28_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__29 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__29_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__30_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 6}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__29_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__6_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__30 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__30_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__31_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 9}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__30_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__31 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__31_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__32_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 6}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__9_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__5_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__32 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__32_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__33_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 6}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__32_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__28_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__33 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__33_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__34_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 6}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__33_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__16_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__34 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__34_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__35_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 9}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__31_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__34_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__35 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__35_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 18}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__25_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__27_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__35_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__36 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__36_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__37_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__8_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residualBranchFactor___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__37 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__37_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__38_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__7_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__37_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__38 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__38_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__39_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__39;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__40_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__40;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__41_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__41;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__42_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__42;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__43_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__43;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__44_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__44;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__45_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__45;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__46_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__46;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_residual;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_rope___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_rope___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_rope___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_rope___closed__1;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_rope___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__7_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_rope___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_rope___closed__2_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_rope___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_rope___closed__3;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_rope;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__9_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__29_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__1;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__9_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__2_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__3;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__9_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__7_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__5_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__6;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__7;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__8;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_scale;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "keys"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_softmaxVisible___closed__2_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__1_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__3;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "v"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__4_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__5_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__6;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__7;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__8;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__4_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__7_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__9_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__10;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__11;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__12;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_softmax;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_spatial__pool___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*4 + 0, .m_other = 4, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_rope___closed__2_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_spatial__pool___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_spatial__pool___closed__0_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_spatial__pool = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_spatial__pool___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_spatial__transform___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 1}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(8, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_spatial__transform___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_spatial__transform___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_spatial__transform___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 15}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_spatial__transform___closed__0_value),((lean_object*)(((size_t)(4) << 1) | 1)),((lean_object*)(((size_t)(5) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_spatial__transform___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_spatial__transform___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_spatial__transform___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 9}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_spatial__transform___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_spatial__transform___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_spatial__transform___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_spatial__transform___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*4 + 0, .m_other = 4, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_spatial__transform___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_rope___closed__2_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_spatial__transform___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_spatial__transform___closed__3_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_spatial__transform = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_spatial__transform___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_stop__gradient___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*4 + 0, .m_other = 4, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__6_value),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_stop__gradient___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_stop__gradient___closed__0_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_stop__gradient = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_stop__gradient___closed__0_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_stream = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_spatial__pool___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "act"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__1;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "add"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__2_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__3;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "bias"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__4_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__5;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "expand"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__6_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__7;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__8;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "grouped"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__9_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__10;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "keymask"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__11_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__12;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "lerp"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__13_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__14;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "linear"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__15_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__16;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "mul"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__17_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__18_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__18;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "norm"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__19 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__19_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__20;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "offset"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__21 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__21_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__22_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__22;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 16, .m_capacity = 16, .m_length = 15, .m_data = "position_reduce"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__23 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__23_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__23_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_position__reduce___closed__14_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__24 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__24_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "reshape"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__25 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__25_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__26_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__26;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "residual"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__27 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__27_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__28_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__28;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "rope"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__29 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__29_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__30_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__30;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__31_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "scale"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__31 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__31_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__32_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__32;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__33_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "softmax"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__33 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__33_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__34_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__34;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__35_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "spatial_pool"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__35 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__35_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__35_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_spatial__pool___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__36 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__36_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__37_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 18, .m_capacity = 18, .m_length = 17, .m_data = "spatial_transform"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__37 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__37_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__38_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__37_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_spatial__transform___closed__3_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__38 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__38_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__39_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "stop_gradient"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__39 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__39_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__40_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__39_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_stop__gradient___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__40 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__40_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__41_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_spatial__pool___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__41 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__41_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__42_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__41_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__42 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__42_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__43_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__40_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__42_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__43 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__43_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__44_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__38_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__43_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__44 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__44_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__45_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__36_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__44_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__45 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__45_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__46_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__46;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__47_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__47;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__48_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__48;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__49_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__49;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__50_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__50;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__51_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__51;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__52_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__52;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__53_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__53;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__54_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__54;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__55_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__55;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__56_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__56;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__57_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__57;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__58_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__58;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__59_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__59;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__60_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__60;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__61_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__61;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__62_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__62;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__63_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__63;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable;
LEAN_EXPORT lean_object* lp_TensorEngine_List_lookup___at___00TensorEngine_Rules_Gen_forwardRules_spec__0___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_lookup___at___00TensorEngine_Rules_Gen_forwardRules_spec__0___redArg___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardRules(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardRules___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_lookup___at___00TensorEngine_Rules_Gen_forwardRules_spec__0(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_lookup___at___00TensorEngine_Rules_Gen_forwardRules_spec__0___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_deltaTable;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_deltaRules(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_deltaRules___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_backwardTable;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_backwardRules(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_backwardRules___boxed(lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__4;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__5;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__6;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationRules(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationRules___boxed(lean_object*);
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__14(void){
_start:
{
uint8_t v___x_53_; lean_object* v___x_54_; lean_object* v___x_55_; lean_object* v___x_56_; 
v___x_53_ = 0;
v___x_54_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__13));
v___x_55_ = lp_TensorEngine_TensorEngine_Rules_Claims_ROUTED__EFFECTIVE__POSITIONS;
v___x_56_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_56_, 0, v___x_55_);
lean_ctor_set(v___x_56_, 1, v___x_54_);
lean_ctor_set_uint8(v___x_56_, sizeof(void*)*2, v___x_53_);
return v___x_56_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__15(void){
_start:
{
lean_object* v___x_57_; lean_object* v___x_58_; 
v___x_57_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__14, &lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__14_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__14);
v___x_58_ = lean_alloc_ctor(10, 1, 0);
lean_ctor_set(v___x_58_, 0, v___x_57_);
return v___x_58_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__16(void){
_start:
{
lean_object* v___x_59_; lean_object* v___x_60_; lean_object* v___x_61_; lean_object* v___x_62_; 
v___x_59_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearDensePositions));
v___x_60_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__15, &lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__15_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__15);
v___x_61_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__7));
v___x_62_ = lean_alloc_ctor(15, 3, 0);
lean_ctor_set(v___x_62_, 0, v___x_61_);
lean_ctor_set(v___x_62_, 1, v___x_60_);
lean_ctor_set(v___x_62_, 2, v___x_59_);
return v___x_62_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__17(void){
_start:
{
lean_object* v___x_63_; lean_object* v___x_64_; lean_object* v___x_65_; 
v___x_63_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__16, &lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__16_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__16);
v___x_64_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__0));
v___x_65_ = lean_alloc_ctor(12, 2, 0);
lean_ctor_set(v___x_65_, 0, v___x_64_);
lean_ctor_set(v___x_65_, 1, v___x_63_);
return v___x_65_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions(void){
_start:
{
lean_object* v___x_66_; 
v___x_66_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__17, &lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__17_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions___closed__17);
return v___x_66_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackwardPositions___closed__1(void){
_start:
{
lean_object* v___x_69_; lean_object* v___x_70_; lean_object* v___x_71_; 
v___x_69_ = lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions;
v___x_70_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearBackwardPositions___closed__0));
v___x_71_ = lean_alloc_ctor(12, 2, 0);
lean_ctor_set(v___x_71_, 0, v___x_70_);
lean_ctor_set(v___x_71_, 1, v___x_69_);
return v___x_71_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackwardPositions(void){
_start:
{
lean_object* v___x_72_; 
v___x_72_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackwardPositions___closed__1, &lp_TensorEngine_TensorEngine_Rules_Gen_linearBackwardPositions___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackwardPositions___closed__1);
return v___x_72_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__14(void){
_start:
{
uint8_t v___x_106_; lean_object* v___x_107_; lean_object* v___x_108_; lean_object* v___x_109_; 
v___x_106_ = 0;
v___x_107_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__13));
v___x_108_ = lp_TensorEngine_TensorEngine_Rules_Claims_LINEAR__BACKWARD__RANDOM;
v___x_109_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_109_, 0, v___x_108_);
lean_ctor_set(v___x_109_, 1, v___x_107_);
lean_ctor_set_uint8(v___x_109_, sizeof(void*)*2, v___x_106_);
return v___x_109_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__15(void){
_start:
{
lean_object* v___x_110_; lean_object* v___x_111_; lean_object* v___x_112_; lean_object* v___x_113_; 
v___x_110_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__14, &lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__14_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__14);
v___x_111_ = lean_box(5);
v___x_112_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__1));
v___x_113_ = lean_alloc_ctor(15, 3, 0);
lean_ctor_set(v___x_113_, 0, v___x_112_);
lean_ctor_set(v___x_113_, 1, v___x_111_);
lean_ctor_set(v___x_113_, 2, v___x_110_);
return v___x_113_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__31(void){
_start:
{
uint8_t v___x_150_; lean_object* v___x_151_; lean_object* v___x_152_; lean_object* v___x_153_; 
v___x_150_ = 0;
v___x_151_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__30));
v___x_152_ = lp_TensorEngine_TensorEngine_Rules_Claims_SPARSE__ALIGNED__SUM;
v___x_153_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_153_, 0, v___x_152_);
lean_ctor_set(v___x_153_, 1, v___x_151_);
lean_ctor_set_uint8(v___x_153_, sizeof(void*)*2, v___x_150_);
return v___x_153_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__32(void){
_start:
{
lean_object* v___x_154_; lean_object* v___x_155_; lean_object* v___x_156_; 
v___x_154_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__16));
v___x_155_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__31, &lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__31_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__31);
v___x_156_ = lean_alloc_ctor(6, 2, 0);
lean_ctor_set(v___x_156_, 0, v___x_155_);
lean_ctor_set(v___x_156_, 1, v___x_154_);
return v___x_156_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__33(void){
_start:
{
lean_object* v___x_157_; lean_object* v___x_158_; lean_object* v___x_159_; 
v___x_157_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__9));
v___x_158_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__32, &lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__32_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__32);
v___x_159_ = lean_alloc_ctor(6, 2, 0);
lean_ctor_set(v___x_159_, 0, v___x_158_);
lean_ctor_set(v___x_159_, 1, v___x_157_);
return v___x_159_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__37(void){
_start:
{
lean_object* v___x_166_; lean_object* v___x_167_; lean_object* v___x_168_; lean_object* v___x_169_; lean_object* v___x_170_; lean_object* v___x_171_; 
v___x_166_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__36));
v___x_167_ = lp_TensorEngine_TensorEngine_Rules_Gen_linearBackwardPositions;
v___x_168_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__35));
v___x_169_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__34));
v___x_170_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__4));
v___x_171_ = lean_alloc_ctor(25, 5, 0);
lean_ctor_set(v___x_171_, 0, v___x_170_);
lean_ctor_set(v___x_171_, 1, v___x_169_);
lean_ctor_set(v___x_171_, 2, v___x_168_);
lean_ctor_set(v___x_171_, 3, v___x_167_);
lean_ctor_set(v___x_171_, 4, v___x_166_);
return v___x_171_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__38(void){
_start:
{
lean_object* v___x_172_; lean_object* v___x_173_; lean_object* v___x_174_; 
v___x_172_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__37, &lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__37_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__37);
v___x_173_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__33, &lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__33_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__33);
v___x_174_ = lean_alloc_ctor(6, 2, 0);
lean_ctor_set(v___x_174_, 0, v___x_173_);
lean_ctor_set(v___x_174_, 1, v___x_172_);
return v___x_174_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__39(void){
_start:
{
lean_object* v___x_175_; lean_object* v___x_176_; lean_object* v___x_177_; lean_object* v___x_178_; 
v___x_175_ = lean_box(5);
v___x_176_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__38, &lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__38_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__38);
v___x_177_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__24));
v___x_178_ = lean_alloc_ctor(15, 3, 0);
lean_ctor_set(v___x_178_, 0, v___x_177_);
lean_ctor_set(v___x_178_, 1, v___x_176_);
lean_ctor_set(v___x_178_, 2, v___x_175_);
return v___x_178_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__40(void){
_start:
{
lean_object* v___x_179_; lean_object* v___x_180_; lean_object* v___x_181_; 
v___x_179_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__39, &lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__39_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__39);
v___x_180_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__15, &lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__15_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__15);
v___x_181_ = lean_alloc_ctor(9, 2, 0);
lean_ctor_set(v___x_181_, 0, v___x_180_);
lean_ctor_set(v___x_181_, 1, v___x_179_);
return v___x_181_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__41(void){
_start:
{
lean_object* v___x_182_; lean_object* v___x_183_; lean_object* v___x_184_; 
v___x_182_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__40, &lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__40_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__40);
v___x_183_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedActive));
v___x_184_ = lean_alloc_ctor(24, 2, 0);
lean_ctor_set(v___x_184_, 0, v___x_183_);
lean_ctor_set(v___x_184_, 1, v___x_182_);
return v___x_184_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward(void){
_start:
{
lean_object* v___x_185_; 
v___x_185_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__41, &lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__41_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__41);
return v___x_185_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__3(void){
_start:
{
uint8_t v___x_197_; lean_object* v___x_198_; lean_object* v___x_199_; lean_object* v___x_200_; 
v___x_197_ = 0;
v___x_198_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__2));
v___x_199_ = lp_TensorEngine_TensorEngine_Rules_Claims_LERP__BACKWARD;
v___x_200_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_200_, 0, v___x_199_);
lean_ctor_set(v___x_200_, 1, v___x_198_);
lean_ctor_set_uint8(v___x_200_, sizeof(void*)*2, v___x_197_);
return v___x_200_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__5(void){
_start:
{
lean_object* v___x_203_; lean_object* v___x_204_; lean_object* v___x_205_; lean_object* v___x_206_; 
v___x_203_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__4));
v___x_204_ = lean_unsigned_to_nat(0u);
v___x_205_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__3, &lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__3);
v___x_206_ = lean_alloc_ctor(14, 3, 0);
lean_ctor_set(v___x_206_, 0, v___x_205_);
lean_ctor_set(v___x_206_, 1, v___x_204_);
lean_ctor_set(v___x_206_, 2, v___x_203_);
return v___x_206_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd(void){
_start:
{
lean_object* v___x_207_; 
v___x_207_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__5, &lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__5);
return v___x_207_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearFanIn___closed__2(void){
_start:
{
lean_object* v___x_223_; lean_object* v___x_224_; lean_object* v___x_225_; lean_object* v___x_226_; 
v___x_223_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearUsedFanIn));
v___x_224_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearFanIn___closed__1));
v___x_225_ = lp_TensorEngine_TensorEngine_Rules_Claims_LINEAR__LOOKUP;
v___x_226_ = lean_alloc_ctor(8, 3, 0);
lean_ctor_set(v___x_226_, 0, v___x_225_);
lean_ctor_set(v___x_226_, 1, v___x_224_);
lean_ctor_set(v___x_226_, 2, v___x_223_);
return v___x_226_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearFanIn___closed__3(void){
_start:
{
lean_object* v___x_227_; lean_object* v___x_228_; lean_object* v___x_229_; lean_object* v___x_230_; 
v___x_227_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearUsedFanIn));
v___x_228_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearFanIn___closed__2, &lp_TensorEngine_TensorEngine_Rules_Gen_linearFanIn___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearFanIn___closed__2);
v___x_229_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearFanIn___closed__0));
v___x_230_ = lean_alloc_ctor(15, 3, 0);
lean_ctor_set(v___x_230_, 0, v___x_229_);
lean_ctor_set(v___x_230_, 1, v___x_228_);
lean_ctor_set(v___x_230_, 2, v___x_227_);
return v___x_230_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearFanIn(void){
_start:
{
lean_object* v___x_231_; 
v___x_231_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearFanIn___closed__3, &lp_TensorEngine_TensorEngine_Rules_Gen_linearFanIn___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearFanIn___closed__3);
return v___x_231_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearGains___closed__0(void){
_start:
{
lean_object* v___x_232_; lean_object* v___x_233_; lean_object* v___x_234_; lean_object* v___x_235_; lean_object* v___x_236_; lean_object* v___x_237_; 
v___x_232_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__36));
v___x_233_ = lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions;
v___x_234_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__35));
v___x_235_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearFanOut));
v___x_236_ = lp_TensorEngine_TensorEngine_Rules_Gen_linearFanIn;
v___x_237_ = lean_alloc_ctor(25, 5, 0);
lean_ctor_set(v___x_237_, 0, v___x_236_);
lean_ctor_set(v___x_237_, 1, v___x_235_);
lean_ctor_set(v___x_237_, 2, v___x_234_);
lean_ctor_set(v___x_237_, 3, v___x_233_);
lean_ctor_set(v___x_237_, 4, v___x_232_);
return v___x_237_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearGains(void){
_start:
{
lean_object* v___x_238_; 
v___x_238_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearGains___closed__0, &lp_TensorEngine_TensorEngine_Rules_Gen_linearGains___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearGains___closed__0);
return v___x_238_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__2(void){
_start:
{
uint8_t v___x_247_; lean_object* v___x_248_; lean_object* v___x_249_; lean_object* v___x_250_; 
v___x_247_ = 0;
v___x_248_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__1));
v___x_249_ = lp_TensorEngine_TensorEngine_Rules_Claims_LINEAR__BACKWARD__RANDOM;
v___x_250_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_250_, 0, v___x_249_);
lean_ctor_set(v___x_250_, 1, v___x_248_);
lean_ctor_set_uint8(v___x_250_, sizeof(void*)*2, v___x_247_);
return v___x_250_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__3(void){
_start:
{
lean_object* v___x_251_; lean_object* v___x_252_; lean_object* v___x_253_; lean_object* v___x_254_; 
v___x_251_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__2, &lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__2);
v___x_252_ = lean_box(5);
v___x_253_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__1));
v___x_254_ = lean_alloc_ctor(15, 3, 0);
lean_ctor_set(v___x_254_, 0, v___x_253_);
lean_ctor_set(v___x_254_, 1, v___x_252_);
lean_ctor_set(v___x_254_, 2, v___x_251_);
return v___x_254_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__9(void){
_start:
{
uint8_t v___x_269_; lean_object* v___x_270_; lean_object* v___x_271_; lean_object* v___x_272_; 
v___x_269_ = 0;
v___x_270_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__8));
v___x_271_ = lp_TensorEngine_TensorEngine_Rules_Claims_SPARSE__ALIGNED__SUM;
v___x_272_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_272_, 0, v___x_271_);
lean_ctor_set(v___x_272_, 1, v___x_270_);
lean_ctor_set_uint8(v___x_272_, sizeof(void*)*2, v___x_269_);
return v___x_272_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__10(void){
_start:
{
lean_object* v___x_273_; lean_object* v___x_274_; lean_object* v___x_275_; 
v___x_273_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__16));
v___x_274_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__9, &lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__9);
v___x_275_ = lean_alloc_ctor(6, 2, 0);
lean_ctor_set(v___x_275_, 0, v___x_274_);
lean_ctor_set(v___x_275_, 1, v___x_273_);
return v___x_275_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__11(void){
_start:
{
lean_object* v___x_276_; lean_object* v___x_277_; lean_object* v___x_278_; 
v___x_276_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__9));
v___x_277_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__10, &lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__10);
v___x_278_ = lean_alloc_ctor(6, 2, 0);
lean_ctor_set(v___x_278_, 0, v___x_277_);
lean_ctor_set(v___x_278_, 1, v___x_276_);
return v___x_278_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__13(void){
_start:
{
lean_object* v___x_282_; lean_object* v___x_283_; lean_object* v___x_284_; lean_object* v___x_285_; lean_object* v___x_286_; lean_object* v___x_287_; 
v___x_282_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__36));
v___x_283_ = lp_TensorEngine_TensorEngine_Rules_Gen_linearBackwardPositions;
v___x_284_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__35));
v___x_285_ = lp_TensorEngine_TensorEngine_Rules_Gen_linearFanIn;
v___x_286_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__12));
v___x_287_ = lean_alloc_ctor(25, 5, 0);
lean_ctor_set(v___x_287_, 0, v___x_286_);
lean_ctor_set(v___x_287_, 1, v___x_285_);
lean_ctor_set(v___x_287_, 2, v___x_284_);
lean_ctor_set(v___x_287_, 3, v___x_283_);
lean_ctor_set(v___x_287_, 4, v___x_282_);
return v___x_287_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__14(void){
_start:
{
lean_object* v___x_288_; lean_object* v___x_289_; lean_object* v___x_290_; 
v___x_288_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__13, &lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__13_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__13);
v___x_289_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__11, &lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__11);
v___x_290_ = lean_alloc_ctor(6, 2, 0);
lean_ctor_set(v___x_290_, 0, v___x_289_);
lean_ctor_set(v___x_290_, 1, v___x_288_);
return v___x_290_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__20(void){
_start:
{
uint8_t v___x_303_; lean_object* v___x_304_; lean_object* v___x_305_; lean_object* v___x_306_; 
v___x_303_ = 0;
v___x_304_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__19));
v___x_305_ = lp_TensorEngine_TensorEngine_Rules_Claims_LINEAR__BACKWARD__ALIGNED;
v___x_306_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_306_, 0, v___x_305_);
lean_ctor_set(v___x_306_, 1, v___x_304_);
lean_ctor_set_uint8(v___x_306_, sizeof(void*)*2, v___x_303_);
return v___x_306_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__23(void){
_start:
{
lean_object* v___x_313_; lean_object* v___x_314_; lean_object* v___x_315_; lean_object* v___x_316_; lean_object* v___x_317_; lean_object* v___x_318_; 
v___x_313_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__36));
v___x_314_ = lp_TensorEngine_TensorEngine_Rules_Gen_linearBackwardPositions;
v___x_315_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__35));
v___x_316_ = lp_TensorEngine_TensorEngine_Rules_Gen_linearFanIn;
v___x_317_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearFanOut));
v___x_318_ = lean_alloc_ctor(25, 5, 0);
lean_ctor_set(v___x_318_, 0, v___x_317_);
lean_ctor_set(v___x_318_, 1, v___x_316_);
lean_ctor_set(v___x_318_, 2, v___x_315_);
lean_ctor_set(v___x_318_, 3, v___x_314_);
lean_ctor_set(v___x_318_, 4, v___x_313_);
return v___x_318_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__24(void){
_start:
{
lean_object* v___x_319_; lean_object* v___x_320_; lean_object* v___x_321_; 
v___x_319_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__23, &lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__23_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__23);
v___x_320_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__22));
v___x_321_ = lean_alloc_ctor(6, 2, 0);
lean_ctor_set(v___x_321_, 0, v___x_320_);
lean_ctor_set(v___x_321_, 1, v___x_319_);
return v___x_321_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__25(void){
_start:
{
lean_object* v___x_322_; lean_object* v___x_323_; lean_object* v___x_324_; lean_object* v___x_325_; 
v___x_322_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__24, &lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__24_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__24);
v___x_323_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__20, &lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__20_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__20);
v___x_324_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__17));
v___x_325_ = lean_alloc_ctor(15, 3, 0);
lean_ctor_set(v___x_325_, 0, v___x_324_);
lean_ctor_set(v___x_325_, 1, v___x_323_);
lean_ctor_set(v___x_325_, 2, v___x_322_);
return v___x_325_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__26(void){
_start:
{
lean_object* v___x_326_; lean_object* v___x_327_; lean_object* v___x_328_; lean_object* v___x_329_; 
v___x_326_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__25, &lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__25_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__25);
v___x_327_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__14, &lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__14_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__14);
v___x_328_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__6));
v___x_329_ = lean_alloc_ctor(15, 3, 0);
lean_ctor_set(v___x_329_, 0, v___x_328_);
lean_ctor_set(v___x_329_, 1, v___x_327_);
lean_ctor_set(v___x_329_, 2, v___x_326_);
return v___x_329_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__27(void){
_start:
{
lean_object* v___x_330_; lean_object* v___x_331_; lean_object* v___x_332_; lean_object* v___x_333_; 
v___x_330_ = lean_box(5);
v___x_331_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__26, &lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__26_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__26);
v___x_332_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__24));
v___x_333_ = lean_alloc_ctor(15, 3, 0);
lean_ctor_set(v___x_333_, 0, v___x_332_);
lean_ctor_set(v___x_333_, 1, v___x_331_);
lean_ctor_set(v___x_333_, 2, v___x_330_);
return v___x_333_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__28(void){
_start:
{
lean_object* v___x_334_; lean_object* v___x_335_; lean_object* v___x_336_; 
v___x_334_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__27, &lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__27_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__27);
v___x_335_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__3, &lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__3);
v___x_336_ = lean_alloc_ctor(9, 2, 0);
lean_ctor_set(v___x_336_, 0, v___x_335_);
lean_ctor_set(v___x_336_, 1, v___x_334_);
return v___x_336_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward(void){
_start:
{
lean_object* v___x_337_; 
v___x_337_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__28, &lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__28_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__28);
return v___x_337_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__3(void){
_start:
{
lean_object* v___x_345_; lean_object* v___x_346_; lean_object* v___x_347_; lean_object* v___x_348_; 
v___x_345_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__2));
v___x_346_ = lp_TensorEngine_TensorEngine_Rules_Gen_linearGains;
v___x_347_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__0));
v___x_348_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_348_, 0, v___x_347_);
lean_ctor_set(v___x_348_, 1, v___x_346_);
lean_ctor_set(v___x_348_, 2, v___x_345_);
return v___x_348_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__4(void){
_start:
{
lean_object* v___x_349_; lean_object* v___x_350_; lean_object* v___x_351_; lean_object* v___x_352_; 
v___x_349_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__3, &lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__3);
v___x_350_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__16));
v___x_351_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward___closed__18));
v___x_352_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_352_, 0, v___x_351_);
lean_ctor_set(v___x_352_, 1, v___x_350_);
lean_ctor_set(v___x_352_, 2, v___x_349_);
return v___x_352_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__5(void){
_start:
{
uint8_t v___x_353_; lean_object* v___x_354_; lean_object* v___x_355_; lean_object* v___x_356_; 
v___x_353_ = 0;
v___x_354_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__4, &lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__4);
v___x_355_ = lp_TensorEngine_TensorEngine_Rules_Claims_LINEAR__ZERO__INIT__GROWN;
v___x_356_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_356_, 0, v___x_355_);
lean_ctor_set(v___x_356_, 1, v___x_354_);
lean_ctor_set_uint8(v___x_356_, sizeof(void*)*2, v___x_353_);
return v___x_356_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__7(void){
_start:
{
lean_object* v___x_359_; lean_object* v___x_360_; lean_object* v___x_361_; lean_object* v___x_362_; 
v___x_359_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__2));
v___x_360_ = lp_TensorEngine_TensorEngine_Rules_Gen_linearFanIn;
v___x_361_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearFanIn___closed__1));
v___x_362_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_362_, 0, v___x_361_);
lean_ctor_set(v___x_362_, 1, v___x_360_);
lean_ctor_set(v___x_362_, 2, v___x_359_);
return v___x_362_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__8(void){
_start:
{
lean_object* v___x_363_; lean_object* v___x_364_; lean_object* v___x_365_; lean_object* v___x_366_; 
v___x_363_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__7, &lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__7);
v___x_364_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__0));
v___x_365_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__2));
v___x_366_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_366_, 0, v___x_365_);
lean_ctor_set(v___x_366_, 1, v___x_364_);
lean_ctor_set(v___x_366_, 2, v___x_363_);
return v___x_366_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__9(void){
_start:
{
uint8_t v___x_367_; lean_object* v___x_368_; lean_object* v___x_369_; lean_object* v___x_370_; 
v___x_367_ = 0;
v___x_368_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__8, &lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__8);
v___x_369_ = lp_TensorEngine_TensorEngine_Rules_Claims_LINEAR__INIT__COHERENT;
v___x_370_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_370_, 0, v___x_369_);
lean_ctor_set(v___x_370_, 1, v___x_368_);
lean_ctor_set_uint8(v___x_370_, sizeof(void*)*2, v___x_367_);
return v___x_370_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__10(void){
_start:
{
uint8_t v___x_371_; lean_object* v___x_372_; lean_object* v___x_373_; lean_object* v___x_374_; 
v___x_371_ = 0;
v___x_372_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__8, &lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__8);
v___x_373_ = lp_TensorEngine_TensorEngine_Rules_Claims_LINEAR__INIT__FORWARD;
v___x_374_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_374_, 0, v___x_373_);
lean_ctor_set(v___x_374_, 1, v___x_372_);
lean_ctor_set_uint8(v___x_374_, sizeof(void*)*2, v___x_371_);
return v___x_374_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__11(void){
_start:
{
lean_object* v___x_375_; lean_object* v___x_376_; lean_object* v___x_377_; lean_object* v___x_378_; 
v___x_375_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__10, &lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__10);
v___x_376_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__9, &lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__9);
v___x_377_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__6));
v___x_378_ = lean_alloc_ctor(15, 3, 0);
lean_ctor_set(v___x_378_, 0, v___x_377_);
lean_ctor_set(v___x_378_, 1, v___x_376_);
lean_ctor_set(v___x_378_, 2, v___x_375_);
return v___x_378_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__12(void){
_start:
{
lean_object* v___x_379_; lean_object* v___x_380_; lean_object* v___x_381_; lean_object* v___x_382_; 
v___x_379_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__11, &lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__11);
v___x_380_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__5, &lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__5);
v___x_381_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__1));
v___x_382_ = lean_alloc_ctor(15, 3, 0);
lean_ctor_set(v___x_382_, 0, v___x_381_);
lean_ctor_set(v___x_382_, 1, v___x_380_);
lean_ctor_set(v___x_382_, 2, v___x_379_);
return v___x_382_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearForward(void){
_start:
{
lean_object* v___x_383_; 
v___x_383_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__12, &lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__12_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__12);
return v___x_383_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__1(void){
_start:
{
lean_object* v___x_385_; lean_object* v___x_386_; lean_object* v___x_387_; 
v___x_385_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__9));
v___x_386_ = lp_TensorEngine_TensorEngine_Rules_Gen_linearGains;
v___x_387_ = lean_alloc_ctor(6, 2, 0);
lean_ctor_set(v___x_387_, 0, v___x_386_);
lean_ctor_set(v___x_387_, 1, v___x_385_);
return v___x_387_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__4(void){
_start:
{
lean_object* v___x_391_; lean_object* v___x_392_; lean_object* v___x_393_; lean_object* v___x_394_; 
v___x_391_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__3));
v___x_392_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearFanOut));
v___x_393_ = lp_TensorEngine_TensorEngine_Rules_Gen_linearFanIn;
v___x_394_ = lean_alloc_ctor(27, 3, 0);
lean_ctor_set(v___x_394_, 0, v___x_393_);
lean_ctor_set(v___x_394_, 1, v___x_392_);
lean_ctor_set(v___x_394_, 2, v___x_391_);
return v___x_394_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__5(void){
_start:
{
lean_object* v___x_395_; lean_object* v___x_396_; lean_object* v___x_397_; 
v___x_395_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__4, &lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__4);
v___x_396_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__0));
v___x_397_ = lean_alloc_ctor(6, 2, 0);
lean_ctor_set(v___x_397_, 0, v___x_396_);
lean_ctor_set(v___x_397_, 1, v___x_395_);
return v___x_397_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__7(void){
_start:
{
lean_object* v___x_400_; lean_object* v___x_401_; lean_object* v___x_402_; 
v___x_400_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__6));
v___x_401_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__5, &lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__5);
v___x_402_ = lean_alloc_ctor(6, 2, 0);
lean_ctor_set(v___x_402_, 0, v___x_401_);
lean_ctor_set(v___x_402_, 1, v___x_400_);
return v___x_402_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__8(void){
_start:
{
lean_object* v___x_403_; lean_object* v___x_404_; lean_object* v___x_405_; 
v___x_403_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__9));
v___x_404_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__7, &lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__7);
v___x_405_ = lean_alloc_ctor(6, 2, 0);
lean_ctor_set(v___x_405_, 0, v___x_404_);
lean_ctor_set(v___x_405_, 1, v___x_403_);
return v___x_405_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__27(void){
_start:
{
lean_object* v___x_454_; lean_object* v___x_455_; lean_object* v___x_456_; lean_object* v___x_457_; 
v___x_454_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__26));
v___x_455_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__8, &lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__8);
v___x_456_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__2));
v___x_457_ = lean_alloc_ctor(18, 3, 0);
lean_ctor_set(v___x_457_, 0, v___x_456_);
lean_ctor_set(v___x_457_, 1, v___x_455_);
lean_ctor_set(v___x_457_, 2, v___x_454_);
return v___x_457_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__28(void){
_start:
{
lean_object* v___x_458_; lean_object* v___x_459_; lean_object* v___x_460_; lean_object* v___x_461_; 
v___x_458_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__27, &lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__27_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__27);
v___x_459_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__1, &lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__1);
v___x_460_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__0));
v___x_461_ = lean_alloc_ctor(18, 3, 0);
lean_ctor_set(v___x_461_, 0, v___x_460_);
lean_ctor_set(v___x_461_, 1, v___x_459_);
lean_ctor_set(v___x_461_, 2, v___x_458_);
return v___x_461_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta(void){
_start:
{
lean_object* v___x_462_; 
v___x_462_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__28, &lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__28_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta___closed__28);
return v___x_462_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__8(void){
_start:
{
uint8_t v___x_498_; lean_object* v___x_499_; lean_object* v___x_500_; lean_object* v___x_501_; 
v___x_498_ = 0;
v___x_499_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__7));
v___x_500_ = lp_TensorEngine_TensorEngine_Rules_Claims_L2__NORM__OUTPUT;
v___x_501_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_501_, 0, v___x_500_);
lean_ctor_set(v___x_501_, 1, v___x_499_);
lean_ctor_set_uint8(v___x_501_, sizeof(void*)*2, v___x_498_);
return v___x_501_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__9(void){
_start:
{
lean_object* v___x_502_; lean_object* v___x_503_; lean_object* v___x_504_; lean_object* v___x_505_; 
v___x_502_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__4));
v___x_503_ = lean_unsigned_to_nat(0u);
v___x_504_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__8, &lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__8);
v___x_505_ = lean_alloc_ctor(14, 3, 0);
lean_ctor_set(v___x_505_, 0, v___x_504_);
lean_ctor_set(v___x_505_, 1, v___x_503_);
lean_ctor_set(v___x_505_, 2, v___x_502_);
return v___x_505_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__10(void){
_start:
{
lean_object* v___x_506_; lean_object* v___x_507_; lean_object* v___x_508_; lean_object* v___x_509_; 
v___x_506_ = lean_box(4);
v___x_507_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__9, &lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__9);
v___x_508_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__3));
v___x_509_ = lean_alloc_ctor(15, 3, 0);
lean_ctor_set(v___x_509_, 0, v___x_508_);
lean_ctor_set(v___x_509_, 1, v___x_507_);
lean_ctor_set(v___x_509_, 2, v___x_506_);
return v___x_509_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift(void){
_start:
{
lean_object* v___x_510_; 
v___x_510_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__10, &lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__10);
return v___x_510_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_normL2Length___closed__0(void){
_start:
{
lean_object* v___x_511_; lean_object* v___x_512_; lean_object* v___x_513_; 
v___x_511_ = lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift;
v___x_512_ = lean_box(4);
v___x_513_ = lean_alloc_ctor(7, 2, 0);
lean_ctor_set(v___x_513_, 0, v___x_512_);
lean_ctor_set(v___x_513_, 1, v___x_511_);
return v___x_513_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_normL2Length(void){
_start:
{
lean_object* v___x_514_; 
v___x_514_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_normL2Length___closed__0, &lp_TensorEngine_TensorEngine_Rules_Gen_normL2Length___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_normL2Length___closed__0);
return v___x_514_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_normOutput___closed__1(void){
_start:
{
uint8_t v___x_519_; lean_object* v___x_520_; lean_object* v___x_521_; lean_object* v___x_522_; 
v___x_519_ = 0;
v___x_520_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_normOutput___closed__0));
v___x_521_ = lp_TensorEngine_TensorEngine_Rules_Claims_RMS__NORM__OUTPUT;
v___x_522_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_522_, 0, v___x_521_);
lean_ctor_set(v___x_522_, 1, v___x_520_);
lean_ctor_set_uint8(v___x_522_, sizeof(void*)*2, v___x_519_);
return v___x_522_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_normOutput___closed__2(void){
_start:
{
lean_object* v___x_523_; lean_object* v___x_524_; lean_object* v___x_525_; lean_object* v___x_526_; 
v___x_523_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__4));
v___x_524_ = lean_unsigned_to_nat(0u);
v___x_525_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_normOutput___closed__1, &lp_TensorEngine_TensorEngine_Rules_Gen_normOutput___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_normOutput___closed__1);
v___x_526_ = lean_alloc_ctor(14, 3, 0);
lean_ctor_set(v___x_526_, 0, v___x_525_);
lean_ctor_set(v___x_526_, 1, v___x_524_);
lean_ctor_set(v___x_526_, 2, v___x_523_);
return v___x_526_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_normOutput___closed__3(void){
_start:
{
lean_object* v___x_527_; lean_object* v___x_528_; lean_object* v___x_529_; 
v___x_527_ = lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift;
v___x_528_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_normOutput___closed__2, &lp_TensorEngine_TensorEngine_Rules_Gen_normOutput___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_normOutput___closed__2);
v___x_529_ = lean_alloc_ctor(6, 2, 0);
lean_ctor_set(v___x_529_, 0, v___x_528_);
lean_ctor_set(v___x_529_, 1, v___x_527_);
return v___x_529_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_normOutput(void){
_start:
{
lean_object* v___x_530_; 
v___x_530_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_normOutput___closed__3, &lp_TensorEngine_TensorEngine_Rules_Gen_normOutput___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_normOutput___closed__3);
return v___x_530_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__30(void){
_start:
{
uint8_t v___x_620_; lean_object* v___x_621_; lean_object* v___x_622_; lean_object* v___x_623_; 
v___x_620_ = 0;
v___x_621_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__29));
v___x_622_ = lp_TensorEngine_TensorEngine_Rules_Claims_BOUNDED__DECAY__FORWARD;
v___x_623_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_623_, 0, v___x_622_);
lean_ctor_set(v___x_623_, 1, v___x_621_);
lean_ctor_set_uint8(v___x_623_, sizeof(void*)*2, v___x_620_);
return v___x_623_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__35(void){
_start:
{
uint8_t v___x_636_; lean_object* v___x_637_; lean_object* v___x_638_; lean_object* v___x_639_; 
v___x_636_ = 0;
v___x_637_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__29));
v___x_638_ = lp_TensorEngine_TensorEngine_Rules_Claims_ACT__BOUNDED__FORWARD;
v___x_639_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_639_, 0, v___x_638_);
lean_ctor_set(v___x_639_, 1, v___x_637_);
lean_ctor_set_uint8(v___x_639_, sizeof(void*)*2, v___x_636_);
return v___x_639_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__41(void){
_start:
{
uint8_t v___x_653_; lean_object* v___x_654_; lean_object* v___x_655_; lean_object* v___x_656_; 
v___x_653_ = 0;
v___x_654_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__29));
v___x_655_ = lp_TensorEngine_TensorEngine_Rules_Claims_ACT__HARDSIGMOID__FORWARD;
v___x_656_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_656_, 0, v___x_655_);
lean_ctor_set(v___x_656_, 1, v___x_654_);
lean_ctor_set_uint8(v___x_656_, sizeof(void*)*2, v___x_653_);
return v___x_656_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__44(void){
_start:
{
uint8_t v___x_661_; lean_object* v___x_662_; lean_object* v___x_663_; lean_object* v___x_664_; 
v___x_661_ = 0;
v___x_662_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__29));
v___x_663_ = lp_TensorEngine_TensorEngine_Rules_Claims_ACT__RELU__FORWARD;
v___x_664_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_664_, 0, v___x_663_);
lean_ctor_set(v___x_664_, 1, v___x_662_);
lean_ctor_set_uint8(v___x_664_, sizeof(void*)*2, v___x_661_);
return v___x_664_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__46(void){
_start:
{
uint8_t v___x_668_; lean_object* v___x_669_; lean_object* v___x_670_; lean_object* v___x_671_; 
v___x_668_ = 0;
v___x_669_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__29));
v___x_670_ = lp_TensorEngine_TensorEngine_Rules_Claims_ACT__SIGMOID__FORWARD;
v___x_671_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_671_, 0, v___x_670_);
lean_ctor_set(v___x_671_, 1, v___x_669_);
lean_ctor_set_uint8(v___x_671_, sizeof(void*)*2, v___x_668_);
return v___x_671_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__49(void){
_start:
{
uint8_t v___x_678_; lean_object* v___x_679_; lean_object* v___x_680_; lean_object* v___x_681_; 
v___x_678_ = 0;
v___x_679_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__29));
v___x_680_ = lp_TensorEngine_TensorEngine_Rules_Claims_ACT__SOFTPLUS__FORWARD;
v___x_681_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_681_, 0, v___x_680_);
lean_ctor_set(v___x_681_, 1, v___x_679_);
lean_ctor_set_uint8(v___x_681_, sizeof(void*)*2, v___x_678_);
return v___x_681_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__50(void){
_start:
{
lean_object* v___x_682_; lean_object* v___x_683_; lean_object* v___x_684_; lean_object* v___x_685_; 
v___x_682_ = lean_box(0);
v___x_683_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__49, &lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__49_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__49);
v___x_684_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__48));
v___x_685_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_685_, 0, v___x_684_);
lean_ctor_set(v___x_685_, 1, v___x_683_);
lean_ctor_set(v___x_685_, 2, v___x_682_);
return v___x_685_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__51(void){
_start:
{
lean_object* v___x_686_; lean_object* v___x_687_; lean_object* v___x_688_; lean_object* v___x_689_; 
v___x_686_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__50, &lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__50_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__50);
v___x_687_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__46, &lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__46_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__46);
v___x_688_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__45));
v___x_689_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_689_, 0, v___x_688_);
lean_ctor_set(v___x_689_, 1, v___x_687_);
lean_ctor_set(v___x_689_, 2, v___x_686_);
return v___x_689_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__52(void){
_start:
{
lean_object* v___x_690_; lean_object* v___x_691_; lean_object* v___x_692_; lean_object* v___x_693_; 
v___x_690_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__51, &lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__51_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__51);
v___x_691_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__44, &lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__44_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__44);
v___x_692_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__43));
v___x_693_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_693_, 0, v___x_692_);
lean_ctor_set(v___x_693_, 1, v___x_691_);
lean_ctor_set(v___x_693_, 2, v___x_690_);
return v___x_693_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__53(void){
_start:
{
lean_object* v___x_694_; lean_object* v___x_695_; lean_object* v___x_696_; lean_object* v___x_697_; 
v___x_694_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__52, &lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__52_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__52);
v___x_695_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__41, &lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__41_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__41);
v___x_696_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__40));
v___x_697_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_697_, 0, v___x_696_);
lean_ctor_set(v___x_697_, 1, v___x_695_);
lean_ctor_set(v___x_697_, 2, v___x_694_);
return v___x_697_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__54(void){
_start:
{
lean_object* v___x_698_; lean_object* v___x_699_; lean_object* v___x_700_; lean_object* v___x_701_; 
v___x_698_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__53, &lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__53_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__53);
v___x_699_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__1));
v___x_700_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__39));
v___x_701_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_701_, 0, v___x_700_);
lean_ctor_set(v___x_701_, 1, v___x_699_);
lean_ctor_set(v___x_701_, 2, v___x_698_);
return v___x_701_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__55(void){
_start:
{
lean_object* v___x_702_; lean_object* v___x_703_; lean_object* v___x_704_; lean_object* v___x_705_; 
v___x_702_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__54, &lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__54_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__54);
v___x_703_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__35, &lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__35_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__35);
v___x_704_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__34));
v___x_705_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_705_, 0, v___x_704_);
lean_ctor_set(v___x_705_, 1, v___x_703_);
lean_ctor_set(v___x_705_, 2, v___x_702_);
return v___x_705_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__56(void){
_start:
{
lean_object* v___x_706_; lean_object* v___x_707_; lean_object* v___x_708_; lean_object* v___x_709_; 
v___x_706_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__55, &lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__55_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__55);
v___x_707_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__30, &lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__30_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__30);
v___x_708_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__28));
v___x_709_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_709_, 0, v___x_708_);
lean_ctor_set(v___x_709_, 1, v___x_707_);
lean_ctor_set(v___x_709_, 2, v___x_706_);
return v___x_709_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__57(void){
_start:
{
lean_object* v___x_710_; lean_object* v___x_711_; lean_object* v___x_712_; 
v___x_710_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__56, &lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__56_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__56);
v___x_711_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__0));
v___x_712_ = lean_alloc_ctor(16, 2, 0);
lean_ctor_set(v___x_712_, 0, v___x_711_);
lean_ctor_set(v___x_712_, 1, v___x_710_);
return v___x_712_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__58(void){
_start:
{
lean_object* v___x_713_; lean_object* v___x_714_; lean_object* v___x_715_; 
v___x_713_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__57, &lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__57_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__57);
v___x_714_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__27));
v___x_715_ = lean_alloc_ctor(24, 2, 0);
lean_ctor_set(v___x_715_, 0, v___x_714_);
lean_ctor_set(v___x_715_, 1, v___x_713_);
return v___x_715_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__76(void){
_start:
{
uint8_t v___x_766_; lean_object* v___x_767_; lean_object* v___x_768_; lean_object* v___x_769_; 
v___x_766_ = 1;
v___x_767_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__75));
v___x_768_ = lp_TensorEngine_TensorEngine_Rules_Claims_ACT__LIPSCHITZ;
v___x_769_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_769_, 0, v___x_768_);
lean_ctor_set(v___x_769_, 1, v___x_767_);
lean_ctor_set_uint8(v___x_769_, sizeof(void*)*2, v___x_766_);
return v___x_769_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__77(void){
_start:
{
uint8_t v___x_770_; lean_object* v___x_771_; lean_object* v___x_772_; lean_object* v___x_773_; 
v___x_770_ = 1;
v___x_771_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__75));
v___x_772_ = lp_TensorEngine_TensorEngine_Rules_Claims_ACT__SOFTPLUS__LIPSCHITZ;
v___x_773_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_773_, 0, v___x_772_);
lean_ctor_set(v___x_773_, 1, v___x_771_);
lean_ctor_set_uint8(v___x_773_, sizeof(void*)*2, v___x_770_);
return v___x_773_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__78(void){
_start:
{
lean_object* v___x_774_; lean_object* v___x_775_; lean_object* v___x_776_; lean_object* v___x_777_; 
v___x_774_ = lean_box(0);
v___x_775_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__77, &lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__77_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__77);
v___x_776_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__48));
v___x_777_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_777_, 0, v___x_776_);
lean_ctor_set(v___x_777_, 1, v___x_775_);
lean_ctor_set(v___x_777_, 2, v___x_774_);
return v___x_777_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__79(void){
_start:
{
lean_object* v___x_778_; lean_object* v___x_779_; lean_object* v___x_780_; lean_object* v___x_781_; 
v___x_778_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__78, &lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__78_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__78);
v___x_779_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__76, &lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__76_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__76);
v___x_780_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__73));
v___x_781_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_781_, 0, v___x_780_);
lean_ctor_set(v___x_781_, 1, v___x_779_);
lean_ctor_set(v___x_781_, 2, v___x_778_);
return v___x_781_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__80(void){
_start:
{
lean_object* v___x_782_; lean_object* v___x_783_; lean_object* v___x_784_; 
v___x_782_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__79, &lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__79_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__79);
v___x_783_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__0));
v___x_784_ = lean_alloc_ctor(16, 2, 0);
lean_ctor_set(v___x_784_, 0, v___x_783_);
lean_ctor_set(v___x_784_, 1, v___x_782_);
return v___x_784_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__81(void){
_start:
{
lean_object* v___x_785_; lean_object* v___x_786_; lean_object* v___x_787_; 
v___x_785_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__80, &lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__80_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__80);
v___x_786_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__62));
v___x_787_ = lean_alloc_ctor(24, 2, 0);
lean_ctor_set(v___x_787_, 0, v___x_786_);
lean_ctor_set(v___x_787_, 1, v___x_785_);
return v___x_787_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__83(void){
_start:
{
uint8_t v___x_792_; lean_object* v___x_793_; lean_object* v___x_794_; lean_object* v___x_795_; 
v___x_792_ = 0;
v___x_793_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__82));
v___x_794_ = lp_TensorEngine_TensorEngine_Rules_Claims_ACT__BACKWARD;
v___x_795_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_795_, 0, v___x_794_);
lean_ctor_set(v___x_795_, 1, v___x_793_);
lean_ctor_set_uint8(v___x_795_, sizeof(void*)*2, v___x_792_);
return v___x_795_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__84(void){
_start:
{
uint8_t v___x_796_; lean_object* v___x_797_; lean_object* v___x_798_; lean_object* v___x_799_; 
v___x_796_ = 0;
v___x_797_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__82));
v___x_798_ = lp_TensorEngine_TensorEngine_Rules_Claims_ACT__SOFTPLUS__BACKWARD;
v___x_799_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_799_, 0, v___x_798_);
lean_ctor_set(v___x_799_, 1, v___x_797_);
lean_ctor_set_uint8(v___x_799_, sizeof(void*)*2, v___x_796_);
return v___x_799_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__85(void){
_start:
{
lean_object* v___x_800_; lean_object* v___x_801_; lean_object* v___x_802_; lean_object* v___x_803_; 
v___x_800_ = lean_box(0);
v___x_801_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__84, &lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__84_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__84);
v___x_802_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__48));
v___x_803_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_803_, 0, v___x_802_);
lean_ctor_set(v___x_803_, 1, v___x_801_);
lean_ctor_set(v___x_803_, 2, v___x_800_);
return v___x_803_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__86(void){
_start:
{
lean_object* v___x_804_; lean_object* v___x_805_; lean_object* v___x_806_; lean_object* v___x_807_; 
v___x_804_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__85, &lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__85_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__85);
v___x_805_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__83, &lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__83_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__83);
v___x_806_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__73));
v___x_807_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_807_, 0, v___x_806_);
lean_ctor_set(v___x_807_, 1, v___x_805_);
lean_ctor_set(v___x_807_, 2, v___x_804_);
return v___x_807_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__87(void){
_start:
{
lean_object* v___x_808_; lean_object* v___x_809_; lean_object* v___x_810_; 
v___x_808_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__86, &lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__86_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__86);
v___x_809_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__0));
v___x_810_ = lean_alloc_ctor(16, 2, 0);
lean_ctor_set(v___x_810_, 0, v___x_809_);
lean_ctor_set(v___x_810_, 1, v___x_808_);
return v___x_810_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__88(void){
_start:
{
lean_object* v___x_811_; lean_object* v___x_812_; lean_object* v___x_813_; 
v___x_811_ = lean_box(0);
v___x_812_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__87, &lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__87_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__87);
v___x_813_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_813_, 0, v___x_812_);
lean_ctor_set(v___x_813_, 1, v___x_811_);
return v___x_813_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__89(void){
_start:
{
lean_object* v___x_814_; lean_object* v___x_815_; lean_object* v___x_816_; lean_object* v___x_817_; lean_object* v___x_818_; 
v___x_814_ = lean_box(0);
v___x_815_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__88, &lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__88_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__88);
v___x_816_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__81, &lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__81_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__81);
v___x_817_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__58, &lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__58_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__58);
v___x_818_ = lean_alloc_ctor(0, 4, 0);
lean_ctor_set(v___x_818_, 0, v___x_817_);
lean_ctor_set(v___x_818_, 1, v___x_816_);
lean_ctor_set(v___x_818_, 2, v___x_815_);
lean_ctor_set(v___x_818_, 3, v___x_814_);
return v___x_818_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_act(void){
_start:
{
lean_object* v___x_819_; 
v___x_819_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__89, &lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__89_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__89);
return v___x_819_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__5(void){
_start:
{
uint8_t v___x_832_; lean_object* v___x_833_; lean_object* v___x_834_; lean_object* v___x_835_; 
v___x_832_ = 0;
v___x_833_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__4));
v___x_834_ = lp_TensorEngine_TensorEngine_Rules_Claims_ADD__FORWARD;
v___x_835_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_835_, 0, v___x_834_);
lean_ctor_set(v___x_835_, 1, v___x_833_);
lean_ctor_set_uint8(v___x_835_, sizeof(void*)*2, v___x_832_);
return v___x_835_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__9(void){
_start:
{
uint8_t v___x_846_; lean_object* v___x_847_; lean_object* v___x_848_; lean_object* v___x_849_; 
v___x_846_ = 1;
v___x_847_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__8));
v___x_848_ = lp_TensorEngine_TensorEngine_Rules_Claims_ADD__BOUND;
v___x_849_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_849_, 0, v___x_848_);
lean_ctor_set(v___x_849_, 1, v___x_847_);
lean_ctor_set_uint8(v___x_849_, sizeof(void*)*2, v___x_846_);
return v___x_849_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__10(void){
_start:
{
uint8_t v___x_850_; lean_object* v___x_851_; lean_object* v___x_852_; lean_object* v___x_853_; 
v___x_850_ = 0;
v___x_851_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__82));
v___x_852_ = lp_TensorEngine_TensorEngine_Rules_Claims_ADD__BACKWARD;
v___x_853_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_853_, 0, v___x_852_);
lean_ctor_set(v___x_853_, 1, v___x_851_);
lean_ctor_set_uint8(v___x_853_, sizeof(void*)*2, v___x_850_);
return v___x_853_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__11(void){
_start:
{
lean_object* v___x_854_; lean_object* v___x_855_; lean_object* v___x_856_; 
v___x_854_ = lean_box(0);
v___x_855_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__10, &lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__10);
v___x_856_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_856_, 0, v___x_855_);
lean_ctor_set(v___x_856_, 1, v___x_854_);
return v___x_856_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__12(void){
_start:
{
lean_object* v___x_857_; lean_object* v___x_858_; lean_object* v___x_859_; 
v___x_857_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__11, &lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__11);
v___x_858_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__10, &lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__10);
v___x_859_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_859_, 0, v___x_858_);
lean_ctor_set(v___x_859_, 1, v___x_857_);
return v___x_859_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__13(void){
_start:
{
lean_object* v___x_860_; lean_object* v___x_861_; lean_object* v___x_862_; lean_object* v___x_863_; lean_object* v___x_864_; 
v___x_860_ = lean_box(0);
v___x_861_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__12, &lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__12_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__12);
v___x_862_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__9, &lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__9);
v___x_863_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__5, &lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__5);
v___x_864_ = lean_alloc_ctor(0, 4, 0);
lean_ctor_set(v___x_864_, 0, v___x_863_);
lean_ctor_set(v___x_864_, 1, v___x_862_);
lean_ctor_set(v___x_864_, 2, v___x_861_);
lean_ctor_set(v___x_864_, 3, v___x_860_);
return v___x_864_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_add(void){
_start:
{
lean_object* v___x_865_; 
v___x_865_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__13, &lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__13_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__13);
return v___x_865_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__4(void){
_start:
{
uint8_t v___x_880_; lean_object* v___x_881_; lean_object* v___x_882_; lean_object* v___x_883_; 
v___x_880_ = 0;
v___x_881_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__3));
v___x_882_ = lp_TensorEngine_TensorEngine_Rules_Claims_ADD__FORWARD;
v___x_883_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_883_, 0, v___x_882_);
lean_ctor_set(v___x_883_, 1, v___x_881_);
lean_ctor_set_uint8(v___x_883_, sizeof(void*)*2, v___x_880_);
return v___x_883_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__8(void){
_start:
{
uint8_t v___x_896_; lean_object* v___x_897_; lean_object* v___x_898_; lean_object* v___x_899_; 
v___x_896_ = 1;
v___x_897_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__7));
v___x_898_ = lp_TensorEngine_TensorEngine_Rules_Claims_ADD__BOUND;
v___x_899_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_899_, 0, v___x_898_);
lean_ctor_set(v___x_899_, 1, v___x_897_);
lean_ctor_set_uint8(v___x_899_, sizeof(void*)*2, v___x_896_);
return v___x_899_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__19(void){
_start:
{
uint8_t v___x_924_; lean_object* v___x_925_; lean_object* v___x_926_; lean_object* v___x_927_; 
v___x_924_ = 0;
v___x_925_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__18));
v___x_926_ = lp_TensorEngine_TensorEngine_Rules_Claims_BROADCAST__BACKWARD__SUM;
v___x_927_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_927_, 0, v___x_926_);
lean_ctor_set(v___x_927_, 1, v___x_925_);
lean_ctor_set_uint8(v___x_927_, sizeof(void*)*2, v___x_924_);
return v___x_927_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__20(void){
_start:
{
lean_object* v___x_928_; lean_object* v___x_929_; lean_object* v___x_930_; lean_object* v___x_931_; 
v___x_928_ = lean_box(0);
v___x_929_ = lean_unsigned_to_nat(1u);
v___x_930_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__19, &lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__19_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__19);
v___x_931_ = lean_alloc_ctor(14, 3, 0);
lean_ctor_set(v___x_931_, 0, v___x_930_);
lean_ctor_set(v___x_931_, 1, v___x_929_);
lean_ctor_set(v___x_931_, 2, v___x_928_);
return v___x_931_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__21(void){
_start:
{
lean_object* v___x_932_; lean_object* v___x_933_; lean_object* v___x_934_; lean_object* v___x_935_; 
v___x_932_ = lean_box(0);
v___x_933_ = lean_unsigned_to_nat(0u);
v___x_934_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__19, &lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__19_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__19);
v___x_935_ = lean_alloc_ctor(14, 3, 0);
lean_ctor_set(v___x_935_, 0, v___x_934_);
lean_ctor_set(v___x_935_, 1, v___x_933_);
lean_ctor_set(v___x_935_, 2, v___x_932_);
return v___x_935_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__22(void){
_start:
{
lean_object* v___x_936_; lean_object* v___x_937_; lean_object* v___x_938_; 
v___x_936_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__9));
v___x_937_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__21, &lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__21_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__21);
v___x_938_ = lean_alloc_ctor(6, 2, 0);
lean_ctor_set(v___x_938_, 0, v___x_937_);
lean_ctor_set(v___x_938_, 1, v___x_936_);
return v___x_938_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__23(void){
_start:
{
lean_object* v___x_939_; lean_object* v___x_940_; lean_object* v___x_941_; 
v___x_939_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__20, &lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__20_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__20);
v___x_940_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__22, &lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__22_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__22);
v___x_941_ = lean_alloc_ctor(9, 2, 0);
lean_ctor_set(v___x_941_, 0, v___x_940_);
lean_ctor_set(v___x_941_, 1, v___x_939_);
return v___x_941_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__24(void){
_start:
{
lean_object* v___x_942_; lean_object* v___x_943_; 
v___x_942_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__23, &lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__23_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__23);
v___x_943_ = lean_alloc_ctor(10, 1, 0);
lean_ctor_set(v___x_943_, 0, v___x_942_);
return v___x_943_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__25(void){
_start:
{
lean_object* v___x_944_; lean_object* v___x_945_; lean_object* v___x_946_; lean_object* v___x_947_; 
v___x_944_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__24, &lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__24_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__24);
v___x_945_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__20, &lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__20_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__20);
v___x_946_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__10));
v___x_947_ = lean_alloc_ctor(15, 3, 0);
lean_ctor_set(v___x_947_, 0, v___x_946_);
lean_ctor_set(v___x_947_, 1, v___x_945_);
lean_ctor_set(v___x_947_, 2, v___x_944_);
return v___x_947_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__26(void){
_start:
{
lean_object* v___x_948_; lean_object* v___x_949_; 
v___x_948_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__25, &lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__25_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__25);
v___x_949_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_949_, 0, v___x_948_);
return v___x_949_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__27(void){
_start:
{
lean_object* v___x_950_; lean_object* v___x_951_; lean_object* v___x_952_; lean_object* v___x_953_; lean_object* v___x_954_; 
v___x_950_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__26, &lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__26_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__26);
v___x_951_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__11, &lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__11);
v___x_952_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__8, &lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__8);
v___x_953_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__4, &lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__4);
v___x_954_ = lean_alloc_ctor(0, 4, 0);
lean_ctor_set(v___x_954_, 0, v___x_953_);
lean_ctor_set(v___x_954_, 1, v___x_952_);
lean_ctor_set(v___x_954_, 2, v___x_951_);
lean_ctor_set(v___x_954_, 3, v___x_950_);
return v___x_954_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_bias(void){
_start:
{
lean_object* v___x_955_; 
v___x_955_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__27, &lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__27_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__27);
return v___x_955_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__0(void){
_start:
{
uint8_t v___x_956_; lean_object* v___x_957_; lean_object* v___x_958_; lean_object* v___x_959_; 
v___x_956_ = 0;
v___x_957_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__29));
v___x_958_ = lp_TensorEngine_TensorEngine_Rules_Claims_EXPAND__FORWARD;
v___x_959_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_959_, 0, v___x_958_);
lean_ctor_set(v___x_959_, 1, v___x_957_);
lean_ctor_set_uint8(v___x_959_, sizeof(void*)*2, v___x_956_);
return v___x_959_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__2(void){
_start:
{
uint8_t v___x_964_; lean_object* v___x_965_; lean_object* v___x_966_; lean_object* v___x_967_; 
v___x_964_ = 1;
v___x_965_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__1));
v___x_966_ = lp_TensorEngine_TensorEngine_Rules_Claims_EXPAND__FORWARD;
v___x_967_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_967_, 0, v___x_966_);
lean_ctor_set(v___x_967_, 1, v___x_965_);
lean_ctor_set_uint8(v___x_967_, sizeof(void*)*2, v___x_964_);
return v___x_967_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__10(void){
_start:
{
uint8_t v___x_990_; lean_object* v___x_991_; lean_object* v___x_992_; lean_object* v___x_993_; 
v___x_990_ = 0;
v___x_991_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__9));
v___x_992_ = lp_TensorEngine_TensorEngine_Rules_Claims_BROADCAST__BACKWARD__SUM;
v___x_993_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_993_, 0, v___x_992_);
lean_ctor_set(v___x_993_, 1, v___x_991_);
lean_ctor_set_uint8(v___x_993_, sizeof(void*)*2, v___x_990_);
return v___x_993_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__11(void){
_start:
{
lean_object* v___x_994_; lean_object* v___x_995_; lean_object* v___x_996_; lean_object* v___x_997_; 
v___x_994_ = lean_box(0);
v___x_995_ = lean_unsigned_to_nat(0u);
v___x_996_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__10, &lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__10);
v___x_997_ = lean_alloc_ctor(14, 3, 0);
lean_ctor_set(v___x_997_, 0, v___x_996_);
lean_ctor_set(v___x_997_, 1, v___x_995_);
lean_ctor_set(v___x_997_, 2, v___x_994_);
return v___x_997_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__12(void){
_start:
{
lean_object* v___x_998_; lean_object* v___x_999_; lean_object* v___x_1000_; lean_object* v___x_1001_; 
v___x_998_ = lean_box(0);
v___x_999_ = lean_unsigned_to_nat(1u);
v___x_1000_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__10, &lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__10);
v___x_1001_ = lean_alloc_ctor(14, 3, 0);
lean_ctor_set(v___x_1001_, 0, v___x_1000_);
lean_ctor_set(v___x_1001_, 1, v___x_999_);
lean_ctor_set(v___x_1001_, 2, v___x_998_);
return v___x_1001_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__13(void){
_start:
{
lean_object* v___x_1002_; lean_object* v___x_1003_; lean_object* v___x_1004_; lean_object* v___x_1005_; 
v___x_1002_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__12, &lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__12_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__12);
v___x_1003_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__11, &lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__11);
v___x_1004_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__4));
v___x_1005_ = lean_alloc_ctor(15, 3, 0);
lean_ctor_set(v___x_1005_, 0, v___x_1004_);
lean_ctor_set(v___x_1005_, 1, v___x_1003_);
lean_ctor_set(v___x_1005_, 2, v___x_1002_);
return v___x_1005_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__14(void){
_start:
{
lean_object* v___x_1006_; lean_object* v___x_1007_; lean_object* v___x_1008_; 
v___x_1006_ = lean_box(0);
v___x_1007_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__13, &lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__13_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__13);
v___x_1008_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1008_, 0, v___x_1007_);
lean_ctor_set(v___x_1008_, 1, v___x_1006_);
return v___x_1008_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__15(void){
_start:
{
lean_object* v___x_1009_; lean_object* v___x_1010_; lean_object* v___x_1011_; lean_object* v___x_1012_; lean_object* v___x_1013_; 
v___x_1009_ = lean_box(0);
v___x_1010_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__14, &lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__14_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__14);
v___x_1011_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__2, &lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__2);
v___x_1012_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__0, &lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__0);
v___x_1013_ = lean_alloc_ctor(0, 4, 0);
lean_ctor_set(v___x_1013_, 0, v___x_1012_);
lean_ctor_set(v___x_1013_, 1, v___x_1011_);
lean_ctor_set(v___x_1013_, 2, v___x_1010_);
lean_ctor_set(v___x_1013_, 3, v___x_1009_);
return v___x_1013_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_expand(void){
_start:
{
lean_object* v___x_1014_; 
v___x_1014_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__15, &lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__15_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__15);
return v___x_1014_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__1(void){
_start:
{
uint8_t v___x_1019_; lean_object* v___x_1020_; lean_object* v___x_1021_; lean_object* v___x_1022_; 
v___x_1019_ = 0;
v___x_1020_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__0));
v___x_1021_ = lp_TensorEngine_TensorEngine_Rules_Claims_GAIN__FORWARD;
v___x_1022_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1022_, 0, v___x_1021_);
lean_ctor_set(v___x_1022_, 1, v___x_1020_);
lean_ctor_set_uint8(v___x_1022_, sizeof(void*)*2, v___x_1019_);
return v___x_1022_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__8(void){
_start:
{
uint8_t v___x_1044_; lean_object* v___x_1045_; lean_object* v___x_1046_; lean_object* v___x_1047_; 
v___x_1044_ = 1;
v___x_1045_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__7));
v___x_1046_ = lp_TensorEngine_TensorEngine_Rules_Claims_GAIN__DELTA;
v___x_1047_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1047_, 0, v___x_1046_);
lean_ctor_set(v___x_1047_, 1, v___x_1045_);
lean_ctor_set_uint8(v___x_1047_, sizeof(void*)*2, v___x_1044_);
return v___x_1047_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__9(void){
_start:
{
uint8_t v___x_1048_; lean_object* v___x_1049_; lean_object* v___x_1050_; lean_object* v___x_1051_; 
v___x_1048_ = 0;
v___x_1049_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd___closed__2));
v___x_1050_ = lp_TensorEngine_TensorEngine_Rules_Claims_GAIN__BACKWARD;
v___x_1051_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1051_, 0, v___x_1050_);
lean_ctor_set(v___x_1051_, 1, v___x_1049_);
lean_ctor_set_uint8(v___x_1051_, sizeof(void*)*2, v___x_1048_);
return v___x_1051_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__10(void){
_start:
{
lean_object* v___x_1052_; lean_object* v___x_1053_; lean_object* v___x_1054_; 
v___x_1052_ = lean_box(0);
v___x_1053_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__9, &lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__9);
v___x_1054_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1054_, 0, v___x_1053_);
lean_ctor_set(v___x_1054_, 1, v___x_1052_);
return v___x_1054_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__13(void){
_start:
{
uint8_t v___x_1063_; lean_object* v___x_1064_; lean_object* v___x_1065_; lean_object* v___x_1066_; 
v___x_1063_ = 0;
v___x_1064_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__12));
v___x_1065_ = lp_TensorEngine_TensorEngine_Rules_Claims_GAIN__PARAM__GRADIENT;
v___x_1066_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1066_, 0, v___x_1065_);
lean_ctor_set(v___x_1066_, 1, v___x_1064_);
lean_ctor_set_uint8(v___x_1066_, sizeof(void*)*2, v___x_1063_);
return v___x_1066_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__14(void){
_start:
{
lean_object* v___x_1067_; lean_object* v___x_1068_; lean_object* v___x_1069_; lean_object* v___x_1070_; 
v___x_1067_ = lean_box(0);
v___x_1068_ = lean_unsigned_to_nat(1u);
v___x_1069_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__13, &lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__13_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__13);
v___x_1070_ = lean_alloc_ctor(14, 3, 0);
lean_ctor_set(v___x_1070_, 0, v___x_1069_);
lean_ctor_set(v___x_1070_, 1, v___x_1068_);
lean_ctor_set(v___x_1070_, 2, v___x_1067_);
return v___x_1070_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__15(void){
_start:
{
lean_object* v___x_1071_; lean_object* v___x_1072_; lean_object* v___x_1073_; lean_object* v___x_1074_; 
v___x_1071_ = lean_box(0);
v___x_1072_ = lean_unsigned_to_nat(0u);
v___x_1073_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__13, &lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__13_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__13);
v___x_1074_ = lean_alloc_ctor(14, 3, 0);
lean_ctor_set(v___x_1074_, 0, v___x_1073_);
lean_ctor_set(v___x_1074_, 1, v___x_1072_);
lean_ctor_set(v___x_1074_, 2, v___x_1071_);
return v___x_1074_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__16(void){
_start:
{
lean_object* v___x_1075_; lean_object* v___x_1076_; lean_object* v___x_1077_; 
v___x_1075_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__9));
v___x_1076_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__15, &lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__15_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__15);
v___x_1077_ = lean_alloc_ctor(6, 2, 0);
lean_ctor_set(v___x_1077_, 0, v___x_1076_);
lean_ctor_set(v___x_1077_, 1, v___x_1075_);
return v___x_1077_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__17(void){
_start:
{
lean_object* v___x_1078_; lean_object* v___x_1079_; lean_object* v___x_1080_; 
v___x_1078_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__14, &lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__14_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__14);
v___x_1079_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__16, &lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__16_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__16);
v___x_1080_ = lean_alloc_ctor(9, 2, 0);
lean_ctor_set(v___x_1080_, 0, v___x_1079_);
lean_ctor_set(v___x_1080_, 1, v___x_1078_);
return v___x_1080_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__18(void){
_start:
{
lean_object* v___x_1081_; lean_object* v___x_1082_; 
v___x_1081_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__17, &lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__17_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__17);
v___x_1082_ = lean_alloc_ctor(10, 1, 0);
lean_ctor_set(v___x_1082_, 0, v___x_1081_);
return v___x_1082_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__19(void){
_start:
{
lean_object* v___x_1083_; lean_object* v___x_1084_; lean_object* v___x_1085_; lean_object* v___x_1086_; 
v___x_1083_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__18, &lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__18_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__18);
v___x_1084_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__14, &lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__14_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__14);
v___x_1085_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__10));
v___x_1086_ = lean_alloc_ctor(15, 3, 0);
lean_ctor_set(v___x_1086_, 0, v___x_1085_);
lean_ctor_set(v___x_1086_, 1, v___x_1084_);
lean_ctor_set(v___x_1086_, 2, v___x_1083_);
return v___x_1086_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__20(void){
_start:
{
lean_object* v___x_1087_; lean_object* v___x_1088_; 
v___x_1087_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__19, &lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__19_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__19);
v___x_1088_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1088_, 0, v___x_1087_);
return v___x_1088_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__21(void){
_start:
{
lean_object* v___x_1089_; lean_object* v___x_1090_; lean_object* v___x_1091_; lean_object* v___x_1092_; lean_object* v___x_1093_; 
v___x_1089_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__20, &lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__20_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__20);
v___x_1090_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__10, &lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__10);
v___x_1091_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__8, &lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__8);
v___x_1092_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__1, &lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__1);
v___x_1093_ = lean_alloc_ctor(0, 4, 0);
lean_ctor_set(v___x_1093_, 0, v___x_1092_);
lean_ctor_set(v___x_1093_, 1, v___x_1091_);
lean_ctor_set(v___x_1093_, 2, v___x_1090_);
lean_ctor_set(v___x_1093_, 3, v___x_1089_);
return v___x_1093_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_gain(void){
_start:
{
lean_object* v___x_1094_; 
v___x_1094_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__21, &lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__21_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_gain___closed__21);
return v___x_1094_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_grouped___closed__1(void){
_start:
{
lean_object* v___x_1097_; lean_object* v___x_1098_; lean_object* v___x_1099_; lean_object* v___x_1100_; 
v___x_1097_ = lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward;
v___x_1098_ = lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward;
v___x_1099_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_grouped___closed__0));
v___x_1100_ = lean_alloc_ctor(15, 3, 0);
lean_ctor_set(v___x_1100_, 0, v___x_1099_);
lean_ctor_set(v___x_1100_, 1, v___x_1098_);
lean_ctor_set(v___x_1100_, 2, v___x_1097_);
return v___x_1100_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_grouped___closed__2(void){
_start:
{
lean_object* v___x_1101_; lean_object* v___x_1102_; lean_object* v___x_1103_; 
v___x_1101_ = lean_box(0);
v___x_1102_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_grouped___closed__1, &lp_TensorEngine_TensorEngine_Rules_Gen_grouped___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_grouped___closed__1);
v___x_1103_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1103_, 0, v___x_1102_);
lean_ctor_set(v___x_1103_, 1, v___x_1101_);
return v___x_1103_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_grouped___closed__4(void){
_start:
{
lean_object* v___x_1106_; lean_object* v___x_1107_; lean_object* v___x_1108_; lean_object* v___x_1109_; lean_object* v___x_1110_; 
v___x_1106_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_grouped___closed__3));
v___x_1107_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_grouped___closed__2, &lp_TensorEngine_TensorEngine_Rules_Gen_grouped___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_grouped___closed__2);
v___x_1108_ = lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta;
v___x_1109_ = lp_TensorEngine_TensorEngine_Rules_Gen_linearForward;
v___x_1110_ = lean_alloc_ctor(0, 4, 0);
lean_ctor_set(v___x_1110_, 0, v___x_1109_);
lean_ctor_set(v___x_1110_, 1, v___x_1108_);
lean_ctor_set(v___x_1110_, 2, v___x_1107_);
lean_ctor_set(v___x_1110_, 3, v___x_1106_);
return v___x_1110_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_grouped(void){
_start:
{
lean_object* v___x_1111_; 
v___x_1111_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_grouped___closed__4, &lp_TensorEngine_TensorEngine_Rules_Gen_grouped___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_grouped___closed__4);
return v___x_1111_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_keymask___closed__0(void){
_start:
{
uint8_t v___x_1112_; lean_object* v___x_1113_; lean_object* v___x_1114_; lean_object* v___x_1115_; 
v___x_1112_ = 0;
v___x_1113_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__29));
v___x_1114_ = lp_TensorEngine_TensorEngine_Rules_Claims_KEYMASK__RESTRICTION;
v___x_1115_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1115_, 0, v___x_1114_);
lean_ctor_set(v___x_1115_, 1, v___x_1113_);
lean_ctor_set_uint8(v___x_1115_, sizeof(void*)*2, v___x_1112_);
return v___x_1115_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_keymask___closed__1(void){
_start:
{
uint8_t v___x_1116_; lean_object* v___x_1117_; lean_object* v___x_1118_; lean_object* v___x_1119_; 
v___x_1116_ = 1;
v___x_1117_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__1));
v___x_1118_ = lp_TensorEngine_TensorEngine_Rules_Claims_KEYMASK__RESTRICTION;
v___x_1119_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1119_, 0, v___x_1118_);
lean_ctor_set(v___x_1119_, 1, v___x_1117_);
lean_ctor_set_uint8(v___x_1119_, sizeof(void*)*2, v___x_1116_);
return v___x_1119_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_keymask___closed__2(void){
_start:
{
uint8_t v___x_1120_; lean_object* v___x_1121_; lean_object* v___x_1122_; lean_object* v___x_1123_; 
v___x_1120_ = 0;
v___x_1121_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__28));
v___x_1122_ = lp_TensorEngine_TensorEngine_Rules_Claims_KEYMASK__RESTRICTION;
v___x_1123_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1123_, 0, v___x_1122_);
lean_ctor_set(v___x_1123_, 1, v___x_1121_);
lean_ctor_set_uint8(v___x_1123_, sizeof(void*)*2, v___x_1120_);
return v___x_1123_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_keymask___closed__3(void){
_start:
{
lean_object* v___x_1124_; lean_object* v___x_1125_; lean_object* v___x_1126_; 
v___x_1124_ = lean_box(0);
v___x_1125_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_keymask___closed__2, &lp_TensorEngine_TensorEngine_Rules_Gen_keymask___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_keymask___closed__2);
v___x_1126_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1126_, 0, v___x_1125_);
lean_ctor_set(v___x_1126_, 1, v___x_1124_);
return v___x_1126_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_keymask___closed__4(void){
_start:
{
lean_object* v___x_1127_; lean_object* v___x_1128_; lean_object* v___x_1129_; lean_object* v___x_1130_; lean_object* v___x_1131_; 
v___x_1127_ = lean_box(0);
v___x_1128_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_keymask___closed__3, &lp_TensorEngine_TensorEngine_Rules_Gen_keymask___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_keymask___closed__3);
v___x_1129_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_keymask___closed__1, &lp_TensorEngine_TensorEngine_Rules_Gen_keymask___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_keymask___closed__1);
v___x_1130_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_keymask___closed__0, &lp_TensorEngine_TensorEngine_Rules_Gen_keymask___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_keymask___closed__0);
v___x_1131_ = lean_alloc_ctor(0, 4, 0);
lean_ctor_set(v___x_1131_, 0, v___x_1130_);
lean_ctor_set(v___x_1131_, 1, v___x_1129_);
lean_ctor_set(v___x_1131_, 2, v___x_1128_);
lean_ctor_set(v___x_1131_, 3, v___x_1127_);
return v___x_1131_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_keymask(void){
_start:
{
lean_object* v___x_1132_; 
v___x_1132_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_keymask___closed__4, &lp_TensorEngine_TensorEngine_Rules_Gen_keymask___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_keymask___closed__4);
return v___x_1132_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__2(void){
_start:
{
uint8_t v___x_1141_; lean_object* v___x_1142_; lean_object* v___x_1143_; lean_object* v___x_1144_; 
v___x_1141_ = 0;
v___x_1142_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__1));
v___x_1143_ = lp_TensorEngine_TensorEngine_Rules_Claims_LERP__FORWARD;
v___x_1144_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1144_, 0, v___x_1143_);
lean_ctor_set(v___x_1144_, 1, v___x_1142_);
lean_ctor_set_uint8(v___x_1144_, sizeof(void*)*2, v___x_1141_);
return v___x_1144_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__11(void){
_start:
{
uint8_t v___x_1171_; lean_object* v___x_1172_; lean_object* v___x_1173_; lean_object* v___x_1174_; 
v___x_1171_ = 1;
v___x_1172_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__10));
v___x_1173_ = lp_TensorEngine_TensorEngine_Rules_Claims_LERP__DELTA;
v___x_1174_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1174_, 0, v___x_1173_);
lean_ctor_set(v___x_1174_, 1, v___x_1172_);
lean_ctor_set_uint8(v___x_1174_, sizeof(void*)*2, v___x_1171_);
return v___x_1174_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__12(void){
_start:
{
lean_object* v___x_1175_; lean_object* v___x_1176_; lean_object* v___x_1177_; 
v___x_1175_ = lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd;
v___x_1176_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__7));
v___x_1177_ = lean_alloc_ctor(9, 2, 0);
lean_ctor_set(v___x_1177_, 0, v___x_1176_);
lean_ctor_set(v___x_1177_, 1, v___x_1175_);
return v___x_1177_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__13(void){
_start:
{
lean_object* v___x_1178_; lean_object* v___x_1179_; 
v___x_1178_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__12, &lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__12_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__12);
v___x_1179_ = lean_alloc_ctor(10, 1, 0);
lean_ctor_set(v___x_1179_, 0, v___x_1178_);
return v___x_1179_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__14(void){
_start:
{
lean_object* v___x_1180_; lean_object* v___x_1181_; lean_object* v___x_1182_; 
v___x_1180_ = lean_box(0);
v___x_1181_ = lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd;
v___x_1182_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1182_, 0, v___x_1181_);
lean_ctor_set(v___x_1182_, 1, v___x_1180_);
return v___x_1182_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__15(void){
_start:
{
lean_object* v___x_1183_; lean_object* v___x_1184_; lean_object* v___x_1185_; 
v___x_1183_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__14, &lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__14_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__14);
v___x_1184_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__13, &lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__13_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__13);
v___x_1185_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1185_, 0, v___x_1184_);
lean_ctor_set(v___x_1185_, 1, v___x_1183_);
return v___x_1185_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__20(void){
_start:
{
uint8_t v___x_1199_; lean_object* v___x_1200_; lean_object* v___x_1201_; lean_object* v___x_1202_; 
v___x_1199_ = 0;
v___x_1200_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__19));
v___x_1201_ = lp_TensorEngine_TensorEngine_Rules_Claims_GAIN__PARAM__GRADIENT;
v___x_1202_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1202_, 0, v___x_1201_);
lean_ctor_set(v___x_1202_, 1, v___x_1200_);
lean_ctor_set_uint8(v___x_1202_, sizeof(void*)*2, v___x_1199_);
return v___x_1202_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__21(void){
_start:
{
lean_object* v___x_1203_; lean_object* v___x_1204_; lean_object* v___x_1205_; lean_object* v___x_1206_; 
v___x_1203_ = lean_box(0);
v___x_1204_ = lean_unsigned_to_nat(1u);
v___x_1205_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__20, &lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__20_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__20);
v___x_1206_ = lean_alloc_ctor(14, 3, 0);
lean_ctor_set(v___x_1206_, 0, v___x_1205_);
lean_ctor_set(v___x_1206_, 1, v___x_1204_);
lean_ctor_set(v___x_1206_, 2, v___x_1203_);
return v___x_1206_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__22(void){
_start:
{
lean_object* v___x_1207_; lean_object* v___x_1208_; lean_object* v___x_1209_; lean_object* v___x_1210_; 
v___x_1207_ = lean_box(0);
v___x_1208_ = lean_unsigned_to_nat(0u);
v___x_1209_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__20, &lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__20_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__20);
v___x_1210_ = lean_alloc_ctor(14, 3, 0);
lean_ctor_set(v___x_1210_, 0, v___x_1209_);
lean_ctor_set(v___x_1210_, 1, v___x_1208_);
lean_ctor_set(v___x_1210_, 2, v___x_1207_);
return v___x_1210_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__23(void){
_start:
{
lean_object* v___x_1211_; lean_object* v___x_1212_; lean_object* v___x_1213_; 
v___x_1211_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__9));
v___x_1212_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__22, &lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__22_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__22);
v___x_1213_ = lean_alloc_ctor(6, 2, 0);
lean_ctor_set(v___x_1213_, 0, v___x_1212_);
lean_ctor_set(v___x_1213_, 1, v___x_1211_);
return v___x_1213_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__24(void){
_start:
{
lean_object* v___x_1214_; lean_object* v___x_1215_; lean_object* v___x_1216_; 
v___x_1214_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__21, &lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__21_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__21);
v___x_1215_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__23, &lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__23_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__23);
v___x_1216_ = lean_alloc_ctor(9, 2, 0);
lean_ctor_set(v___x_1216_, 0, v___x_1215_);
lean_ctor_set(v___x_1216_, 1, v___x_1214_);
return v___x_1216_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__25(void){
_start:
{
lean_object* v___x_1217_; lean_object* v___x_1218_; 
v___x_1217_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__24, &lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__24_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__24);
v___x_1218_ = lean_alloc_ctor(10, 1, 0);
lean_ctor_set(v___x_1218_, 0, v___x_1217_);
return v___x_1218_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__26(void){
_start:
{
lean_object* v___x_1219_; lean_object* v___x_1220_; lean_object* v___x_1221_; lean_object* v___x_1222_; 
v___x_1219_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__25, &lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__25_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__25);
v___x_1220_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__21, &lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__21_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__21);
v___x_1221_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__10));
v___x_1222_ = lean_alloc_ctor(15, 3, 0);
lean_ctor_set(v___x_1222_, 0, v___x_1221_);
lean_ctor_set(v___x_1222_, 1, v___x_1220_);
lean_ctor_set(v___x_1222_, 2, v___x_1219_);
return v___x_1222_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__27(void){
_start:
{
lean_object* v___x_1223_; lean_object* v___x_1224_; 
v___x_1223_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__26, &lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__26_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__26);
v___x_1224_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1224_, 0, v___x_1223_);
return v___x_1224_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__28(void){
_start:
{
lean_object* v___x_1225_; lean_object* v___x_1226_; lean_object* v___x_1227_; lean_object* v___x_1228_; lean_object* v___x_1229_; 
v___x_1225_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__27, &lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__27_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__27);
v___x_1226_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__15, &lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__15_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__15);
v___x_1227_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__11, &lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__11);
v___x_1228_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__2, &lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__2);
v___x_1229_ = lean_alloc_ctor(0, 4, 0);
lean_ctor_set(v___x_1229_, 0, v___x_1228_);
lean_ctor_set(v___x_1229_, 1, v___x_1227_);
lean_ctor_set(v___x_1229_, 2, v___x_1226_);
lean_ctor_set(v___x_1229_, 3, v___x_1225_);
return v___x_1229_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp(void){
_start:
{
lean_object* v___x_1230_; 
v___x_1230_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__28, &lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__28_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__28);
return v___x_1230_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linear___closed__0(void){
_start:
{
lean_object* v___x_1231_; lean_object* v___x_1232_; lean_object* v___x_1233_; 
v___x_1231_ = lean_box(0);
v___x_1232_ = lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward;
v___x_1233_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1233_, 0, v___x_1232_);
lean_ctor_set(v___x_1233_, 1, v___x_1231_);
return v___x_1233_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linear___closed__1(void){
_start:
{
lean_object* v___x_1234_; lean_object* v___x_1235_; lean_object* v___x_1236_; lean_object* v___x_1237_; lean_object* v___x_1238_; 
v___x_1234_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_grouped___closed__3));
v___x_1235_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linear___closed__0, &lp_TensorEngine_TensorEngine_Rules_Gen_linear___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linear___closed__0);
v___x_1236_ = lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta;
v___x_1237_ = lp_TensorEngine_TensorEngine_Rules_Gen_linearForward;
v___x_1238_ = lean_alloc_ctor(0, 4, 0);
lean_ctor_set(v___x_1238_, 0, v___x_1237_);
lean_ctor_set(v___x_1238_, 1, v___x_1236_);
lean_ctor_set(v___x_1238_, 2, v___x_1235_);
lean_ctor_set(v___x_1238_, 3, v___x_1234_);
return v___x_1238_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_linear(void){
_start:
{
lean_object* v___x_1239_; 
v___x_1239_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_linear___closed__1, &lp_TensorEngine_TensorEngine_Rules_Gen_linear___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_linear___closed__1);
return v___x_1239_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__0(void){
_start:
{
uint8_t v___x_1240_; lean_object* v___x_1241_; lean_object* v___x_1242_; lean_object* v___x_1243_; 
v___x_1240_ = 0;
v___x_1241_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__4));
v___x_1242_ = lp_TensorEngine_TensorEngine_Rules_Claims_MUL__FORWARD;
v___x_1243_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1243_, 0, v___x_1242_);
lean_ctor_set(v___x_1243_, 1, v___x_1241_);
lean_ctor_set_uint8(v___x_1243_, sizeof(void*)*2, v___x_1240_);
return v___x_1243_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__5(void){
_start:
{
uint8_t v___x_1260_; lean_object* v___x_1261_; lean_object* v___x_1262_; lean_object* v___x_1263_; 
v___x_1260_ = 1;
v___x_1261_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__4));
v___x_1262_ = lp_TensorEngine_TensorEngine_Rules_Claims_MUL__DELTA;
v___x_1263_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1263_, 0, v___x_1262_);
lean_ctor_set(v___x_1263_, 1, v___x_1261_);
lean_ctor_set_uint8(v___x_1263_, sizeof(void*)*2, v___x_1260_);
return v___x_1263_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__9(void){
_start:
{
uint8_t v___x_1273_; lean_object* v___x_1274_; lean_object* v___x_1275_; lean_object* v___x_1276_; 
v___x_1273_ = 0;
v___x_1274_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__8));
v___x_1275_ = lp_TensorEngine_TensorEngine_Rules_Claims_MUL__BACKWARD;
v___x_1276_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1276_, 0, v___x_1275_);
lean_ctor_set(v___x_1276_, 1, v___x_1274_);
lean_ctor_set_uint8(v___x_1276_, sizeof(void*)*2, v___x_1273_);
return v___x_1276_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__12(void){
_start:
{
uint8_t v___x_1285_; lean_object* v___x_1286_; lean_object* v___x_1287_; lean_object* v___x_1288_; 
v___x_1285_ = 0;
v___x_1286_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__11));
v___x_1287_ = lp_TensorEngine_TensorEngine_Rules_Claims_MUL__BACKWARD;
v___x_1288_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1288_, 0, v___x_1287_);
lean_ctor_set(v___x_1288_, 1, v___x_1286_);
lean_ctor_set_uint8(v___x_1288_, sizeof(void*)*2, v___x_1285_);
return v___x_1288_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__13(void){
_start:
{
lean_object* v___x_1289_; lean_object* v___x_1290_; lean_object* v___x_1291_; 
v___x_1289_ = lean_box(0);
v___x_1290_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__12, &lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__12_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__12);
v___x_1291_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1291_, 0, v___x_1290_);
lean_ctor_set(v___x_1291_, 1, v___x_1289_);
return v___x_1291_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__14(void){
_start:
{
lean_object* v___x_1292_; lean_object* v___x_1293_; lean_object* v___x_1294_; 
v___x_1292_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__13, &lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__13_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__13);
v___x_1293_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__9, &lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__9);
v___x_1294_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1294_, 0, v___x_1293_);
lean_ctor_set(v___x_1294_, 1, v___x_1292_);
return v___x_1294_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__15(void){
_start:
{
lean_object* v___x_1295_; lean_object* v___x_1296_; lean_object* v___x_1297_; lean_object* v___x_1298_; lean_object* v___x_1299_; 
v___x_1295_ = lean_box(0);
v___x_1296_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__14, &lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__14_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__14);
v___x_1297_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__5, &lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__5);
v___x_1298_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__0, &lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__0);
v___x_1299_ = lean_alloc_ctor(0, 4, 0);
lean_ctor_set(v___x_1299_, 0, v___x_1298_);
lean_ctor_set(v___x_1299_, 1, v___x_1297_);
lean_ctor_set(v___x_1299_, 2, v___x_1296_);
lean_ctor_set(v___x_1299_, 3, v___x_1295_);
return v___x_1299_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_mul(void){
_start:
{
lean_object* v___x_1300_; 
v___x_1300_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__15, &lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__15_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_mul___closed__15);
return v___x_1300_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__0(void){
_start:
{
uint8_t v___x_1301_; lean_object* v___x_1302_; lean_object* v___x_1303_; lean_object* v___x_1304_; 
v___x_1301_ = 0;
v___x_1302_ = lp_TensorEngine_TensorEngine_Rules_Gen_normL2Length;
v___x_1303_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__1));
v___x_1304_ = lean_alloc_ctor(22, 2, 1);
lean_ctor_set(v___x_1304_, 0, v___x_1303_);
lean_ctor_set(v___x_1304_, 1, v___x_1302_);
lean_ctor_set_uint8(v___x_1304_, sizeof(void*)*2, v___x_1301_);
return v___x_1304_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__1(void){
_start:
{
lean_object* v___x_1305_; lean_object* v___x_1306_; lean_object* v___x_1307_; 
v___x_1305_ = lp_TensorEngine_TensorEngine_Rules_Gen_normOutput;
v___x_1306_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__0, &lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__0);
v___x_1307_ = lean_alloc_ctor(24, 2, 0);
lean_ctor_set(v___x_1307_, 0, v___x_1306_);
lean_ctor_set(v___x_1307_, 1, v___x_1305_);
return v___x_1307_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__8(void){
_start:
{
lean_object* v___x_1326_; lean_object* v___x_1327_; lean_object* v___x_1328_; lean_object* v___x_1329_; 
v___x_1326_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__7));
v___x_1327_ = lp_TensorEngine_TensorEngine_Rules_Gen_normOutput;
v___x_1328_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__0));
v___x_1329_ = lean_alloc_ctor(18, 3, 0);
lean_ctor_set(v___x_1329_, 0, v___x_1328_);
lean_ctor_set(v___x_1329_, 1, v___x_1327_);
lean_ctor_set(v___x_1329_, 2, v___x_1326_);
return v___x_1329_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__12(void){
_start:
{
uint8_t v___x_1342_; lean_object* v___x_1343_; lean_object* v___x_1344_; lean_object* v___x_1345_; 
v___x_1342_ = 0;
v___x_1343_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__11));
v___x_1344_ = lp_TensorEngine_TensorEngine_Rules_Claims_L2__NORM__BACKWARD;
v___x_1345_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1345_, 0, v___x_1344_);
lean_ctor_set(v___x_1345_, 1, v___x_1343_);
lean_ctor_set_uint8(v___x_1345_, sizeof(void*)*2, v___x_1342_);
return v___x_1345_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__15(void){
_start:
{
uint8_t v___x_1354_; lean_object* v___x_1355_; lean_object* v___x_1356_; lean_object* v___x_1357_; 
v___x_1354_ = 0;
v___x_1355_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__14));
v___x_1356_ = lp_TensorEngine_TensorEngine_Rules_Claims_RMS__NORM__BACKWARD;
v___x_1357_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1357_, 0, v___x_1356_);
lean_ctor_set(v___x_1357_, 1, v___x_1355_);
lean_ctor_set_uint8(v___x_1357_, sizeof(void*)*2, v___x_1354_);
return v___x_1357_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__16(void){
_start:
{
lean_object* v___x_1358_; lean_object* v___x_1359_; lean_object* v___x_1360_; lean_object* v___x_1361_; 
v___x_1358_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__15, &lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__15_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__15);
v___x_1359_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__12, &lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__12_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__12);
v___x_1360_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift___closed__3));
v___x_1361_ = lean_alloc_ctor(15, 3, 0);
lean_ctor_set(v___x_1361_, 0, v___x_1360_);
lean_ctor_set(v___x_1361_, 1, v___x_1359_);
lean_ctor_set(v___x_1361_, 2, v___x_1358_);
return v___x_1361_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__17(void){
_start:
{
lean_object* v___x_1362_; lean_object* v___x_1363_; lean_object* v___x_1364_; 
v___x_1362_ = lean_box(0);
v___x_1363_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__16, &lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__16_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__16);
v___x_1364_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1364_, 0, v___x_1363_);
lean_ctor_set(v___x_1364_, 1, v___x_1362_);
return v___x_1364_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__18(void){
_start:
{
lean_object* v___x_1365_; lean_object* v___x_1366_; lean_object* v___x_1367_; lean_object* v___x_1368_; 
v___x_1365_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__17));
v___x_1366_ = lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift;
v___x_1367_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__27));
v___x_1368_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_1368_, 0, v___x_1367_);
lean_ctor_set(v___x_1368_, 1, v___x_1366_);
lean_ctor_set(v___x_1368_, 2, v___x_1365_);
return v___x_1368_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__19(void){
_start:
{
lean_object* v___x_1369_; lean_object* v___x_1370_; lean_object* v___x_1371_; lean_object* v___x_1372_; 
v___x_1369_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__18, &lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__18_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__18);
v___x_1370_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__13));
v___x_1371_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__11));
v___x_1372_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_1372_, 0, v___x_1371_);
lean_ctor_set(v___x_1372_, 1, v___x_1370_);
lean_ctor_set(v___x_1372_, 2, v___x_1369_);
return v___x_1372_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__20(void){
_start:
{
uint8_t v___x_1373_; lean_object* v___x_1374_; lean_object* v___x_1375_; lean_object* v___x_1376_; 
v___x_1373_ = 0;
v___x_1374_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__19, &lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__19_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__19);
v___x_1375_ = lp_TensorEngine_TensorEngine_Rules_Claims_GAIN__PARAM__GRADIENT;
v___x_1376_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1376_, 0, v___x_1375_);
lean_ctor_set(v___x_1376_, 1, v___x_1374_);
lean_ctor_set_uint8(v___x_1376_, sizeof(void*)*2, v___x_1373_);
return v___x_1376_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__21(void){
_start:
{
lean_object* v___x_1377_; lean_object* v___x_1378_; lean_object* v___x_1379_; lean_object* v___x_1380_; 
v___x_1377_ = lean_box(0);
v___x_1378_ = lean_unsigned_to_nat(1u);
v___x_1379_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__20, &lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__20_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__20);
v___x_1380_ = lean_alloc_ctor(14, 3, 0);
lean_ctor_set(v___x_1380_, 0, v___x_1379_);
lean_ctor_set(v___x_1380_, 1, v___x_1378_);
lean_ctor_set(v___x_1380_, 2, v___x_1377_);
return v___x_1380_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__22(void){
_start:
{
lean_object* v___x_1381_; lean_object* v___x_1382_; lean_object* v___x_1383_; lean_object* v___x_1384_; 
v___x_1381_ = lean_box(0);
v___x_1382_ = lean_unsigned_to_nat(0u);
v___x_1383_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__20, &lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__20_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__20);
v___x_1384_ = lean_alloc_ctor(14, 3, 0);
lean_ctor_set(v___x_1384_, 0, v___x_1383_);
lean_ctor_set(v___x_1384_, 1, v___x_1382_);
lean_ctor_set(v___x_1384_, 2, v___x_1381_);
return v___x_1384_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__23(void){
_start:
{
lean_object* v___x_1385_; lean_object* v___x_1386_; lean_object* v___x_1387_; 
v___x_1385_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__9));
v___x_1386_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__22, &lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__22_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__22);
v___x_1387_ = lean_alloc_ctor(6, 2, 0);
lean_ctor_set(v___x_1387_, 0, v___x_1386_);
lean_ctor_set(v___x_1387_, 1, v___x_1385_);
return v___x_1387_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__24(void){
_start:
{
lean_object* v___x_1388_; lean_object* v___x_1389_; lean_object* v___x_1390_; 
v___x_1388_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__21, &lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__21_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__21);
v___x_1389_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__23, &lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__23_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__23);
v___x_1390_ = lean_alloc_ctor(9, 2, 0);
lean_ctor_set(v___x_1390_, 0, v___x_1389_);
lean_ctor_set(v___x_1390_, 1, v___x_1388_);
return v___x_1390_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__25(void){
_start:
{
lean_object* v___x_1391_; lean_object* v___x_1392_; 
v___x_1391_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__24, &lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__24_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__24);
v___x_1392_ = lean_alloc_ctor(10, 1, 0);
lean_ctor_set(v___x_1392_, 0, v___x_1391_);
return v___x_1392_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__26(void){
_start:
{
lean_object* v___x_1393_; lean_object* v___x_1394_; lean_object* v___x_1395_; lean_object* v___x_1396_; 
v___x_1393_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__25, &lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__25_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__25);
v___x_1394_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__21, &lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__21_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__21);
v___x_1395_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_bias___closed__10));
v___x_1396_ = lean_alloc_ctor(15, 3, 0);
lean_ctor_set(v___x_1396_, 0, v___x_1395_);
lean_ctor_set(v___x_1396_, 1, v___x_1394_);
lean_ctor_set(v___x_1396_, 2, v___x_1393_);
return v___x_1396_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__27(void){
_start:
{
lean_object* v___x_1397_; lean_object* v___x_1398_; 
v___x_1397_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__26, &lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__26_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__26);
v___x_1398_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1398_, 0, v___x_1397_);
return v___x_1398_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__28(void){
_start:
{
lean_object* v___x_1399_; lean_object* v___x_1400_; lean_object* v___x_1401_; lean_object* v___x_1402_; lean_object* v___x_1403_; 
v___x_1399_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__27, &lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__27_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__27);
v___x_1400_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__17, &lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__17_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__17);
v___x_1401_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__8, &lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__8);
v___x_1402_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__1, &lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__1);
v___x_1403_ = lean_alloc_ctor(0, 4, 0);
lean_ctor_set(v___x_1403_, 0, v___x_1402_);
lean_ctor_set(v___x_1403_, 1, v___x_1401_);
lean_ctor_set(v___x_1403_, 2, v___x_1400_);
lean_ctor_set(v___x_1403_, 3, v___x_1399_);
return v___x_1403_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm(void){
_start:
{
lean_object* v___x_1404_; 
v___x_1404_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__28, &lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__28_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm___closed__28);
return v___x_1404_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_offset___closed__2(void){
_start:
{
uint8_t v___x_1413_; lean_object* v___x_1414_; lean_object* v___x_1415_; lean_object* v___x_1416_; 
v___x_1413_ = 0;
v___x_1414_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_offset___closed__1));
v___x_1415_ = lp_TensorEngine_TensorEngine_Rules_Claims_ADD__FORWARD;
v___x_1416_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1416_, 0, v___x_1415_);
lean_ctor_set(v___x_1416_, 1, v___x_1414_);
lean_ctor_set_uint8(v___x_1416_, sizeof(void*)*2, v___x_1413_);
return v___x_1416_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_offset___closed__4(void){
_start:
{
uint8_t v___x_1421_; lean_object* v___x_1422_; lean_object* v___x_1423_; lean_object* v___x_1424_; 
v___x_1421_ = 1;
v___x_1422_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_offset___closed__3));
v___x_1423_ = lp_TensorEngine_TensorEngine_Rules_Claims_ADD__BOUND;
v___x_1424_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1424_, 0, v___x_1423_);
lean_ctor_set(v___x_1424_, 1, v___x_1422_);
lean_ctor_set_uint8(v___x_1424_, sizeof(void*)*2, v___x_1421_);
return v___x_1424_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_offset___closed__5(void){
_start:
{
lean_object* v___x_1425_; lean_object* v___x_1426_; lean_object* v___x_1427_; lean_object* v___x_1428_; lean_object* v___x_1429_; 
v___x_1425_ = lean_box(0);
v___x_1426_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__11, &lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__11);
v___x_1427_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_offset___closed__4, &lp_TensorEngine_TensorEngine_Rules_Gen_offset___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_offset___closed__4);
v___x_1428_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_offset___closed__2, &lp_TensorEngine_TensorEngine_Rules_Gen_offset___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_offset___closed__2);
v___x_1429_ = lean_alloc_ctor(0, 4, 0);
lean_ctor_set(v___x_1429_, 0, v___x_1428_);
lean_ctor_set(v___x_1429_, 1, v___x_1427_);
lean_ctor_set(v___x_1429_, 2, v___x_1426_);
lean_ctor_set(v___x_1429_, 3, v___x_1425_);
return v___x_1429_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_offset(void){
_start:
{
lean_object* v___x_1430_; 
v___x_1430_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_offset___closed__5, &lp_TensorEngine_TensorEngine_Rules_Gen_offset___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_offset___closed__5);
return v___x_1430_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__0(void){
_start:
{
uint8_t v___x_1473_; lean_object* v___x_1474_; lean_object* v___x_1475_; lean_object* v___x_1476_; 
v___x_1473_ = 0;
v___x_1474_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__29));
v___x_1475_ = lp_TensorEngine_TensorEngine_Rules_Claims_RESHAPE__FORWARD;
v___x_1476_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1476_, 0, v___x_1475_);
lean_ctor_set(v___x_1476_, 1, v___x_1474_);
lean_ctor_set_uint8(v___x_1476_, sizeof(void*)*2, v___x_1473_);
return v___x_1476_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__1(void){
_start:
{
uint8_t v___x_1477_; lean_object* v___x_1478_; lean_object* v___x_1479_; lean_object* v___x_1480_; 
v___x_1477_ = 1;
v___x_1478_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__1));
v___x_1479_ = lp_TensorEngine_TensorEngine_Rules_Claims_RESHAPE__FORWARD;
v___x_1480_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1480_, 0, v___x_1479_);
lean_ctor_set(v___x_1480_, 1, v___x_1478_);
lean_ctor_set_uint8(v___x_1480_, sizeof(void*)*2, v___x_1477_);
return v___x_1480_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__8(void){
_start:
{
uint8_t v___x_1498_; lean_object* v___x_1499_; lean_object* v___x_1500_; lean_object* v___x_1501_; 
v___x_1498_ = 0;
v___x_1499_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__7));
v___x_1500_ = lp_TensorEngine_TensorEngine_Rules_Claims_RESHAPE__BACKWARD__SCATTER;
v___x_1501_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1501_, 0, v___x_1500_);
lean_ctor_set(v___x_1501_, 1, v___x_1499_);
lean_ctor_set_uint8(v___x_1501_, sizeof(void*)*2, v___x_1498_);
return v___x_1501_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__11(void){
_start:
{
lean_object* v___x_1505_; lean_object* v___x_1506_; lean_object* v___x_1507_; lean_object* v___x_1508_; 
v___x_1505_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__10));
v___x_1506_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__8, &lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__8);
v___x_1507_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__2));
v___x_1508_ = lean_alloc_ctor(15, 3, 0);
lean_ctor_set(v___x_1508_, 0, v___x_1507_);
lean_ctor_set(v___x_1508_, 1, v___x_1506_);
lean_ctor_set(v___x_1508_, 2, v___x_1505_);
return v___x_1508_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__12(void){
_start:
{
lean_object* v___x_1509_; lean_object* v___x_1510_; lean_object* v___x_1511_; 
v___x_1509_ = lean_box(0);
v___x_1510_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__11, &lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__11);
v___x_1511_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1511_, 0, v___x_1510_);
lean_ctor_set(v___x_1511_, 1, v___x_1509_);
return v___x_1511_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__13(void){
_start:
{
lean_object* v___x_1512_; lean_object* v___x_1513_; lean_object* v___x_1514_; lean_object* v___x_1515_; lean_object* v___x_1516_; 
v___x_1512_ = lean_box(0);
v___x_1513_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__12, &lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__12_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__12);
v___x_1514_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__1, &lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__1);
v___x_1515_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__0, &lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__0);
v___x_1516_ = lean_alloc_ctor(0, 4, 0);
lean_ctor_set(v___x_1516_, 0, v___x_1515_);
lean_ctor_set(v___x_1516_, 1, v___x_1514_);
lean_ctor_set(v___x_1516_, 2, v___x_1513_);
lean_ctor_set(v___x_1516_, 3, v___x_1512_);
return v___x_1516_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_reshape(void){
_start:
{
lean_object* v___x_1517_; 
v___x_1517_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__13, &lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__13_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_reshape___closed__13);
return v___x_1517_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__0(void){
_start:
{
uint8_t v___x_1518_; lean_object* v___x_1519_; lean_object* v___x_1520_; lean_object* v___x_1521_; 
v___x_1518_ = 0;
v___x_1519_ = lean_box(0);
v___x_1520_ = lp_TensorEngine_TensorEngine_Rules_Claims_NORMALIZED__RESIDUAL__FORWARD;
v___x_1521_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1521_, 0, v___x_1520_);
lean_ctor_set(v___x_1521_, 1, v___x_1519_);
lean_ctor_set_uint8(v___x_1521_, sizeof(void*)*2, v___x_1518_);
return v___x_1521_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__10(void){
_start:
{
uint8_t v___x_1544_; lean_object* v___x_1545_; lean_object* v___x_1546_; lean_object* v___x_1547_; 
v___x_1544_ = 0;
v___x_1545_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__9));
v___x_1546_ = lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__FORWARD;
v___x_1547_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1547_, 0, v___x_1546_);
lean_ctor_set(v___x_1547_, 1, v___x_1545_);
lean_ctor_set_uint8(v___x_1547_, sizeof(void*)*2, v___x_1544_);
return v___x_1547_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__12(void){
_start:
{
lean_object* v___x_1550_; lean_object* v___x_1551_; lean_object* v___x_1552_; lean_object* v___x_1553_; 
v___x_1550_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__11));
v___x_1551_ = lean_unsigned_to_nat(0u);
v___x_1552_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__10, &lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__10);
v___x_1553_ = lean_alloc_ctor(14, 3, 0);
lean_ctor_set(v___x_1553_, 0, v___x_1552_);
lean_ctor_set(v___x_1553_, 1, v___x_1551_);
lean_ctor_set(v___x_1553_, 2, v___x_1550_);
return v___x_1553_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__18(void){
_start:
{
uint8_t v___x_1568_; lean_object* v___x_1569_; lean_object* v___x_1570_; lean_object* v___x_1571_; 
v___x_1568_ = 0;
v___x_1569_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__9));
v___x_1570_ = lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__DEPTH__BOUND;
v___x_1571_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1571_, 0, v___x_1570_);
lean_ctor_set(v___x_1571_, 1, v___x_1569_);
lean_ctor_set_uint8(v___x_1571_, sizeof(void*)*2, v___x_1568_);
return v___x_1571_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__19(void){
_start:
{
lean_object* v___x_1572_; lean_object* v___x_1573_; lean_object* v___x_1574_; lean_object* v___x_1575_; 
v___x_1572_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__18, &lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__18_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__18);
v___x_1573_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__17));
v___x_1574_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__13));
v___x_1575_ = lean_alloc_ctor(15, 3, 0);
lean_ctor_set(v___x_1575_, 0, v___x_1574_);
lean_ctor_set(v___x_1575_, 1, v___x_1573_);
lean_ctor_set(v___x_1575_, 2, v___x_1572_);
return v___x_1575_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__20(void){
_start:
{
lean_object* v___x_1576_; lean_object* v___x_1577_; 
v___x_1576_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__19, &lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__19_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__19);
v___x_1577_ = lean_alloc_ctor(20, 1, 0);
lean_ctor_set(v___x_1577_, 0, v___x_1576_);
return v___x_1577_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__22(void){
_start:
{
lean_object* v___x_1580_; lean_object* v___x_1581_; lean_object* v___x_1582_; 
v___x_1580_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__21));
v___x_1581_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__20, &lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__20_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__20);
v___x_1582_ = lean_alloc_ctor(24, 2, 0);
lean_ctor_set(v___x_1582_, 0, v___x_1581_);
lean_ctor_set(v___x_1582_, 1, v___x_1580_);
return v___x_1582_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__23(void){
_start:
{
lean_object* v___x_1583_; lean_object* v___x_1584_; lean_object* v___x_1585_; lean_object* v___x_1586_; 
v___x_1583_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__22, &lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__22_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__22);
v___x_1584_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__12, &lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__12_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__12);
v___x_1585_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__1));
v___x_1586_ = lean_alloc_ctor(18, 3, 0);
lean_ctor_set(v___x_1586_, 0, v___x_1585_);
lean_ctor_set(v___x_1586_, 1, v___x_1584_);
lean_ctor_set(v___x_1586_, 2, v___x_1583_);
return v___x_1586_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__24(void){
_start:
{
lean_object* v___x_1587_; lean_object* v___x_1588_; lean_object* v___x_1589_; lean_object* v___x_1590_; 
v___x_1587_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__23, &lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__23_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__23);
v___x_1588_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__0, &lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__0);
v___x_1589_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_residualBranchFactor___closed__0));
v___x_1590_ = lean_alloc_ctor(15, 3, 0);
lean_ctor_set(v___x_1590_, 0, v___x_1589_);
lean_ctor_set(v___x_1590_, 1, v___x_1588_);
lean_ctor_set(v___x_1590_, 2, v___x_1587_);
return v___x_1590_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__39(void){
_start:
{
uint8_t v___x_1632_; lean_object* v___x_1633_; lean_object* v___x_1634_; lean_object* v___x_1635_; 
v___x_1632_ = 0;
v___x_1633_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__38));
v___x_1634_ = lp_TensorEngine_TensorEngine_Rules_Claims_NORMALIZED__RESIDUAL__BACKWARD;
v___x_1635_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1635_, 0, v___x_1634_);
lean_ctor_set(v___x_1635_, 1, v___x_1633_);
lean_ctor_set_uint8(v___x_1635_, sizeof(void*)*2, v___x_1632_);
return v___x_1635_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__40(void){
_start:
{
uint8_t v___x_1636_; lean_object* v___x_1637_; lean_object* v___x_1638_; lean_object* v___x_1639_; 
v___x_1636_ = 0;
v___x_1637_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__38));
v___x_1638_ = lp_TensorEngine_TensorEngine_Rules_Claims_RESIDUAL__BACKWARD;
v___x_1639_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1639_, 0, v___x_1638_);
lean_ctor_set(v___x_1639_, 1, v___x_1637_);
lean_ctor_set_uint8(v___x_1639_, sizeof(void*)*2, v___x_1636_);
return v___x_1639_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__41(void){
_start:
{
lean_object* v___x_1640_; lean_object* v___x_1641_; lean_object* v___x_1642_; lean_object* v___x_1643_; 
v___x_1640_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__40, &lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__40_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__40);
v___x_1641_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__39, &lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__39_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__39);
v___x_1642_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_residualBranchFactor___closed__0));
v___x_1643_ = lean_alloc_ctor(15, 3, 0);
lean_ctor_set(v___x_1643_, 0, v___x_1642_);
lean_ctor_set(v___x_1643_, 1, v___x_1641_);
lean_ctor_set(v___x_1643_, 2, v___x_1640_);
return v___x_1643_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__42(void){
_start:
{
lean_object* v___x_1644_; lean_object* v___x_1645_; lean_object* v___x_1646_; 
v___x_1644_ = lean_box(0);
v___x_1645_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__41, &lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__41_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__41);
v___x_1646_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1646_, 0, v___x_1645_);
lean_ctor_set(v___x_1646_, 1, v___x_1644_);
return v___x_1646_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__43(void){
_start:
{
lean_object* v___x_1647_; lean_object* v___x_1648_; lean_object* v___x_1649_; 
v___x_1647_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__42, &lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__42_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__42);
v___x_1648_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__10, &lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_add___closed__10);
v___x_1649_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1649_, 0, v___x_1648_);
lean_ctor_set(v___x_1649_, 1, v___x_1647_);
return v___x_1649_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__44(void){
_start:
{
lean_object* v___x_1650_; lean_object* v___x_1651_; lean_object* v___x_1652_; 
v___x_1650_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__26, &lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__26_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp___closed__26);
v___x_1651_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward___closed__9));
v___x_1652_ = lean_alloc_ctor(6, 2, 0);
lean_ctor_set(v___x_1652_, 0, v___x_1651_);
lean_ctor_set(v___x_1652_, 1, v___x_1650_);
return v___x_1652_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__45(void){
_start:
{
lean_object* v___x_1653_; lean_object* v___x_1654_; 
v___x_1653_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__44, &lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__44_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__44);
v___x_1654_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1654_, 0, v___x_1653_);
return v___x_1654_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__46(void){
_start:
{
lean_object* v___x_1655_; lean_object* v___x_1656_; lean_object* v___x_1657_; lean_object* v___x_1658_; lean_object* v___x_1659_; 
v___x_1655_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__45, &lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__45_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__45);
v___x_1656_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__43, &lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__43_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__43);
v___x_1657_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__36));
v___x_1658_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__24, &lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__24_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__24);
v___x_1659_ = lean_alloc_ctor(0, 4, 0);
lean_ctor_set(v___x_1659_, 0, v___x_1658_);
lean_ctor_set(v___x_1659_, 1, v___x_1657_);
lean_ctor_set(v___x_1659_, 2, v___x_1656_);
lean_ctor_set(v___x_1659_, 3, v___x_1655_);
return v___x_1659_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual(void){
_start:
{
lean_object* v___x_1660_; 
v___x_1660_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__46, &lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__46_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual___closed__46);
return v___x_1660_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_rope___closed__0(void){
_start:
{
uint8_t v___x_1661_; lean_object* v___x_1662_; lean_object* v___x_1663_; lean_object* v___x_1664_; 
v___x_1661_ = 0;
v___x_1662_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__29));
v___x_1663_ = lp_TensorEngine_TensorEngine_Rules_Claims_ROPE__ROTATION;
v___x_1664_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1664_, 0, v___x_1663_);
lean_ctor_set(v___x_1664_, 1, v___x_1662_);
lean_ctor_set_uint8(v___x_1664_, sizeof(void*)*2, v___x_1661_);
return v___x_1664_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_rope___closed__1(void){
_start:
{
uint8_t v___x_1665_; lean_object* v___x_1666_; lean_object* v___x_1667_; lean_object* v___x_1668_; 
v___x_1665_ = 1;
v___x_1666_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_expand___closed__1));
v___x_1667_ = lp_TensorEngine_TensorEngine_Rules_Claims_ROPE__ROTATION;
v___x_1668_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1668_, 0, v___x_1667_);
lean_ctor_set(v___x_1668_, 1, v___x_1666_);
lean_ctor_set_uint8(v___x_1668_, sizeof(void*)*2, v___x_1665_);
return v___x_1668_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_rope___closed__3(void){
_start:
{
lean_object* v___x_1672_; lean_object* v___x_1673_; lean_object* v___x_1674_; lean_object* v___x_1675_; lean_object* v___x_1676_; 
v___x_1672_ = lean_box(0);
v___x_1673_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_rope___closed__2));
v___x_1674_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_rope___closed__1, &lp_TensorEngine_TensorEngine_Rules_Gen_rope___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_rope___closed__1);
v___x_1675_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_rope___closed__0, &lp_TensorEngine_TensorEngine_Rules_Gen_rope___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_rope___closed__0);
v___x_1676_ = lean_alloc_ctor(0, 4, 0);
lean_ctor_set(v___x_1676_, 0, v___x_1675_);
lean_ctor_set(v___x_1676_, 1, v___x_1674_);
lean_ctor_set(v___x_1676_, 2, v___x_1673_);
lean_ctor_set(v___x_1676_, 3, v___x_1672_);
return v___x_1676_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_rope(void){
_start:
{
lean_object* v___x_1677_; 
v___x_1677_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_rope___closed__3, &lp_TensorEngine_TensorEngine_Rules_Gen_rope___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_rope___closed__3);
return v___x_1677_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__1(void){
_start:
{
uint8_t v___x_1682_; lean_object* v___x_1683_; lean_object* v___x_1684_; lean_object* v___x_1685_; 
v___x_1682_ = 0;
v___x_1683_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__0));
v___x_1684_ = lp_TensorEngine_TensorEngine_Rules_Claims_GAIN__FORWARD;
v___x_1685_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1685_, 0, v___x_1684_);
lean_ctor_set(v___x_1685_, 1, v___x_1683_);
lean_ctor_set_uint8(v___x_1685_, sizeof(void*)*2, v___x_1682_);
return v___x_1685_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__3(void){
_start:
{
uint8_t v___x_1690_; lean_object* v___x_1691_; lean_object* v___x_1692_; lean_object* v___x_1693_; 
v___x_1690_ = 1;
v___x_1691_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__2));
v___x_1692_ = lp_TensorEngine_TensorEngine_Rules_Claims_GAIN__FORWARD;
v___x_1693_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1693_, 0, v___x_1692_);
lean_ctor_set(v___x_1693_, 1, v___x_1691_);
lean_ctor_set_uint8(v___x_1693_, sizeof(void*)*2, v___x_1690_);
return v___x_1693_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__6(void){
_start:
{
uint8_t v___x_1702_; lean_object* v___x_1703_; lean_object* v___x_1704_; lean_object* v___x_1705_; 
v___x_1702_ = 0;
v___x_1703_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__5));
v___x_1704_ = lp_TensorEngine_TensorEngine_Rules_Claims_GAIN__BACKWARD;
v___x_1705_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1705_, 0, v___x_1704_);
lean_ctor_set(v___x_1705_, 1, v___x_1703_);
lean_ctor_set_uint8(v___x_1705_, sizeof(void*)*2, v___x_1702_);
return v___x_1705_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__7(void){
_start:
{
lean_object* v___x_1706_; lean_object* v___x_1707_; lean_object* v___x_1708_; 
v___x_1706_ = lean_box(0);
v___x_1707_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__6, &lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__6);
v___x_1708_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1708_, 0, v___x_1707_);
lean_ctor_set(v___x_1708_, 1, v___x_1706_);
return v___x_1708_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__8(void){
_start:
{
lean_object* v___x_1709_; lean_object* v___x_1710_; lean_object* v___x_1711_; lean_object* v___x_1712_; lean_object* v___x_1713_; 
v___x_1709_ = lean_box(0);
v___x_1710_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__7, &lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__7);
v___x_1711_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__3, &lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__3);
v___x_1712_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__1, &lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__1);
v___x_1713_ = lean_alloc_ctor(0, 4, 0);
lean_ctor_set(v___x_1713_, 0, v___x_1712_);
lean_ctor_set(v___x_1713_, 1, v___x_1711_);
lean_ctor_set(v___x_1713_, 2, v___x_1710_);
lean_ctor_set(v___x_1713_, 3, v___x_1709_);
return v___x_1713_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_scale(void){
_start:
{
lean_object* v___x_1714_; 
v___x_1714_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__8, &lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_scale___closed__8);
return v___x_1714_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__2(void){
_start:
{
uint8_t v___x_1720_; lean_object* v___x_1721_; lean_object* v___x_1722_; lean_object* v___x_1723_; 
v___x_1720_ = 0;
v___x_1721_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__1));
v___x_1722_ = lp_TensorEngine_TensorEngine_Rules_Claims_SOFTMAX__UNIFORM__INIT;
v___x_1723_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1723_, 0, v___x_1722_);
lean_ctor_set(v___x_1723_, 1, v___x_1721_);
lean_ctor_set_uint8(v___x_1723_, sizeof(void*)*2, v___x_1720_);
return v___x_1723_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__3(void){
_start:
{
lean_object* v___x_1724_; lean_object* v___x_1725_; lean_object* v___x_1726_; 
v___x_1724_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__2, &lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__2);
v___x_1725_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__26));
v___x_1726_ = lean_alloc_ctor(24, 2, 0);
lean_ctor_set(v___x_1726_, 0, v___x_1725_);
lean_ctor_set(v___x_1726_, 1, v___x_1724_);
return v___x_1726_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__6(void){
_start:
{
uint8_t v___x_1732_; lean_object* v___x_1733_; lean_object* v___x_1734_; lean_object* v___x_1735_; 
v___x_1732_ = 0;
v___x_1733_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__5));
v___x_1734_ = lp_TensorEngine_TensorEngine_Rules_Claims_SOFTMAX__DERIVATIVE;
v___x_1735_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1735_, 0, v___x_1734_);
lean_ctor_set(v___x_1735_, 1, v___x_1733_);
lean_ctor_set_uint8(v___x_1735_, sizeof(void*)*2, v___x_1732_);
return v___x_1735_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__7(void){
_start:
{
lean_object* v___x_1736_; lean_object* v___x_1737_; lean_object* v___x_1738_; 
v___x_1736_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__6, &lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__6);
v___x_1737_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__60));
v___x_1738_ = lean_alloc_ctor(24, 2, 0);
lean_ctor_set(v___x_1738_, 0, v___x_1737_);
lean_ctor_set(v___x_1738_, 1, v___x_1736_);
return v___x_1738_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__8(void){
_start:
{
lean_object* v___x_1739_; lean_object* v___x_1740_; lean_object* v___x_1741_; lean_object* v___x_1742_; 
v___x_1739_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__7, &lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__7);
v___x_1740_ = lean_box(5);
v___x_1741_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_act___closed__59));
v___x_1742_ = lean_alloc_ctor(15, 3, 0);
lean_ctor_set(v___x_1742_, 0, v___x_1741_);
lean_ctor_set(v___x_1742_, 1, v___x_1740_);
lean_ctor_set(v___x_1742_, 2, v___x_1739_);
return v___x_1742_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__10(void){
_start:
{
uint8_t v___x_1747_; lean_object* v___x_1748_; lean_object* v___x_1749_; lean_object* v___x_1750_; 
v___x_1747_ = 0;
v___x_1748_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__9));
v___x_1749_ = lp_TensorEngine_TensorEngine_Rules_Claims_SOFTMAX__DERIVATIVE;
v___x_1750_ = lean_alloc_ctor(13, 2, 1);
lean_ctor_set(v___x_1750_, 0, v___x_1749_);
lean_ctor_set(v___x_1750_, 1, v___x_1748_);
lean_ctor_set_uint8(v___x_1750_, sizeof(void*)*2, v___x_1747_);
return v___x_1750_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__11(void){
_start:
{
lean_object* v___x_1751_; lean_object* v___x_1752_; lean_object* v___x_1753_; 
v___x_1751_ = lean_box(0);
v___x_1752_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__10, &lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__10);
v___x_1753_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1753_, 0, v___x_1752_);
lean_ctor_set(v___x_1753_, 1, v___x_1751_);
return v___x_1753_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__12(void){
_start:
{
lean_object* v___x_1754_; lean_object* v___x_1755_; lean_object* v___x_1756_; lean_object* v___x_1757_; lean_object* v___x_1758_; 
v___x_1754_ = lean_box(0);
v___x_1755_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__11, &lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__11);
v___x_1756_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__8, &lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__8);
v___x_1757_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__3, &lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__3);
v___x_1758_ = lean_alloc_ctor(0, 4, 0);
lean_ctor_set(v___x_1758_, 0, v___x_1757_);
lean_ctor_set(v___x_1758_, 1, v___x_1756_);
lean_ctor_set(v___x_1758_, 2, v___x_1755_);
lean_ctor_set(v___x_1758_, 3, v___x_1754_);
return v___x_1758_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_softmax(void){
_start:
{
lean_object* v___x_1759_; 
v___x_1759_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__12, &lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__12_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_softmax___closed__12);
return v___x_1759_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__1(void){
_start:
{
lean_object* v___x_1789_; lean_object* v___x_1790_; lean_object* v___x_1791_; 
v___x_1789_ = lp_TensorEngine_TensorEngine_Rules_Gen_act;
v___x_1790_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__0));
v___x_1791_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1791_, 0, v___x_1790_);
lean_ctor_set(v___x_1791_, 1, v___x_1789_);
return v___x_1791_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__3(void){
_start:
{
lean_object* v___x_1793_; lean_object* v___x_1794_; lean_object* v___x_1795_; 
v___x_1793_ = lp_TensorEngine_TensorEngine_Rules_Gen_add;
v___x_1794_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__2));
v___x_1795_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1795_, 0, v___x_1794_);
lean_ctor_set(v___x_1795_, 1, v___x_1793_);
return v___x_1795_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__5(void){
_start:
{
lean_object* v___x_1797_; lean_object* v___x_1798_; lean_object* v___x_1799_; 
v___x_1797_ = lp_TensorEngine_TensorEngine_Rules_Gen_bias;
v___x_1798_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__4));
v___x_1799_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1799_, 0, v___x_1798_);
lean_ctor_set(v___x_1799_, 1, v___x_1797_);
return v___x_1799_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__7(void){
_start:
{
lean_object* v___x_1801_; lean_object* v___x_1802_; lean_object* v___x_1803_; 
v___x_1801_ = lp_TensorEngine_TensorEngine_Rules_Gen_expand;
v___x_1802_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__6));
v___x_1803_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1803_, 0, v___x_1802_);
lean_ctor_set(v___x_1803_, 1, v___x_1801_);
return v___x_1803_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__8(void){
_start:
{
lean_object* v___x_1804_; lean_object* v___x_1805_; lean_object* v___x_1806_; 
v___x_1804_ = lp_TensorEngine_TensorEngine_Rules_Gen_gain;
v___x_1805_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_linearForward___closed__0));
v___x_1806_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1806_, 0, v___x_1805_);
lean_ctor_set(v___x_1806_, 1, v___x_1804_);
return v___x_1806_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__10(void){
_start:
{
lean_object* v___x_1808_; lean_object* v___x_1809_; lean_object* v___x_1810_; 
v___x_1808_ = lp_TensorEngine_TensorEngine_Rules_Gen_grouped;
v___x_1809_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__9));
v___x_1810_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1810_, 0, v___x_1809_);
lean_ctor_set(v___x_1810_, 1, v___x_1808_);
return v___x_1810_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__12(void){
_start:
{
lean_object* v___x_1812_; lean_object* v___x_1813_; lean_object* v___x_1814_; 
v___x_1812_ = lp_TensorEngine_TensorEngine_Rules_Gen_keymask;
v___x_1813_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__11));
v___x_1814_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1814_, 0, v___x_1813_);
lean_ctor_set(v___x_1814_, 1, v___x_1812_);
return v___x_1814_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__14(void){
_start:
{
lean_object* v___x_1816_; lean_object* v___x_1817_; lean_object* v___x_1818_; 
v___x_1816_ = lp_TensorEngine_TensorEngine_Rules_Gen_lerp;
v___x_1817_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__13));
v___x_1818_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1818_, 0, v___x_1817_);
lean_ctor_set(v___x_1818_, 1, v___x_1816_);
return v___x_1818_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__16(void){
_start:
{
lean_object* v___x_1820_; lean_object* v___x_1821_; lean_object* v___x_1822_; 
v___x_1820_ = lp_TensorEngine_TensorEngine_Rules_Gen_linear;
v___x_1821_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__15));
v___x_1822_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1822_, 0, v___x_1821_);
lean_ctor_set(v___x_1822_, 1, v___x_1820_);
return v___x_1822_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__18(void){
_start:
{
lean_object* v___x_1824_; lean_object* v___x_1825_; lean_object* v___x_1826_; 
v___x_1824_ = lp_TensorEngine_TensorEngine_Rules_Gen_mul;
v___x_1825_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__17));
v___x_1826_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1826_, 0, v___x_1825_);
lean_ctor_set(v___x_1826_, 1, v___x_1824_);
return v___x_1826_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__20(void){
_start:
{
lean_object* v___x_1828_; lean_object* v___x_1829_; lean_object* v___x_1830_; 
v___x_1828_ = lp_TensorEngine_TensorEngine_Rules_Gen_norm;
v___x_1829_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__19));
v___x_1830_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1830_, 0, v___x_1829_);
lean_ctor_set(v___x_1830_, 1, v___x_1828_);
return v___x_1830_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__22(void){
_start:
{
lean_object* v___x_1832_; lean_object* v___x_1833_; lean_object* v___x_1834_; 
v___x_1832_ = lp_TensorEngine_TensorEngine_Rules_Gen_offset;
v___x_1833_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__21));
v___x_1834_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1834_, 0, v___x_1833_);
lean_ctor_set(v___x_1834_, 1, v___x_1832_);
return v___x_1834_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__26(void){
_start:
{
lean_object* v___x_1840_; lean_object* v___x_1841_; lean_object* v___x_1842_; 
v___x_1840_ = lp_TensorEngine_TensorEngine_Rules_Gen_reshape;
v___x_1841_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__25));
v___x_1842_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1842_, 0, v___x_1841_);
lean_ctor_set(v___x_1842_, 1, v___x_1840_);
return v___x_1842_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__28(void){
_start:
{
lean_object* v___x_1844_; lean_object* v___x_1845_; lean_object* v___x_1846_; 
v___x_1844_ = lp_TensorEngine_TensorEngine_Rules_Gen_residual;
v___x_1845_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__27));
v___x_1846_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1846_, 0, v___x_1845_);
lean_ctor_set(v___x_1846_, 1, v___x_1844_);
return v___x_1846_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__30(void){
_start:
{
lean_object* v___x_1848_; lean_object* v___x_1849_; lean_object* v___x_1850_; 
v___x_1848_ = lp_TensorEngine_TensorEngine_Rules_Gen_rope;
v___x_1849_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__29));
v___x_1850_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1850_, 0, v___x_1849_);
lean_ctor_set(v___x_1850_, 1, v___x_1848_);
return v___x_1850_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__32(void){
_start:
{
lean_object* v___x_1852_; lean_object* v___x_1853_; lean_object* v___x_1854_; 
v___x_1852_ = lp_TensorEngine_TensorEngine_Rules_Gen_scale;
v___x_1853_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__31));
v___x_1854_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1854_, 0, v___x_1853_);
lean_ctor_set(v___x_1854_, 1, v___x_1852_);
return v___x_1854_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__34(void){
_start:
{
lean_object* v___x_1856_; lean_object* v___x_1857_; lean_object* v___x_1858_; 
v___x_1856_ = lp_TensorEngine_TensorEngine_Rules_Gen_softmax;
v___x_1857_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__33));
v___x_1858_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1858_, 0, v___x_1857_);
lean_ctor_set(v___x_1858_, 1, v___x_1856_);
return v___x_1858_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__46(void){
_start:
{
lean_object* v___x_1886_; lean_object* v___x_1887_; lean_object* v___x_1888_; 
v___x_1886_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__45));
v___x_1887_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__34, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__34_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__34);
v___x_1888_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1888_, 0, v___x_1887_);
lean_ctor_set(v___x_1888_, 1, v___x_1886_);
return v___x_1888_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__47(void){
_start:
{
lean_object* v___x_1889_; lean_object* v___x_1890_; lean_object* v___x_1891_; 
v___x_1889_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__46, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__46_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__46);
v___x_1890_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__32, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__32_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__32);
v___x_1891_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1891_, 0, v___x_1890_);
lean_ctor_set(v___x_1891_, 1, v___x_1889_);
return v___x_1891_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__48(void){
_start:
{
lean_object* v___x_1892_; lean_object* v___x_1893_; lean_object* v___x_1894_; 
v___x_1892_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__47, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__47_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__47);
v___x_1893_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__30, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__30_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__30);
v___x_1894_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1894_, 0, v___x_1893_);
lean_ctor_set(v___x_1894_, 1, v___x_1892_);
return v___x_1894_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__49(void){
_start:
{
lean_object* v___x_1895_; lean_object* v___x_1896_; lean_object* v___x_1897_; 
v___x_1895_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__48, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__48_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__48);
v___x_1896_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__28, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__28_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__28);
v___x_1897_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1897_, 0, v___x_1896_);
lean_ctor_set(v___x_1897_, 1, v___x_1895_);
return v___x_1897_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__50(void){
_start:
{
lean_object* v___x_1898_; lean_object* v___x_1899_; lean_object* v___x_1900_; 
v___x_1898_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__49, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__49_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__49);
v___x_1899_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__26, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__26_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__26);
v___x_1900_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1900_, 0, v___x_1899_);
lean_ctor_set(v___x_1900_, 1, v___x_1898_);
return v___x_1900_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__51(void){
_start:
{
lean_object* v___x_1901_; lean_object* v___x_1902_; lean_object* v___x_1903_; 
v___x_1901_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__50, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__50_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__50);
v___x_1902_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__24));
v___x_1903_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1903_, 0, v___x_1902_);
lean_ctor_set(v___x_1903_, 1, v___x_1901_);
return v___x_1903_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__52(void){
_start:
{
lean_object* v___x_1904_; lean_object* v___x_1905_; lean_object* v___x_1906_; 
v___x_1904_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__51, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__51_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__51);
v___x_1905_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__22, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__22_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__22);
v___x_1906_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1906_, 0, v___x_1905_);
lean_ctor_set(v___x_1906_, 1, v___x_1904_);
return v___x_1906_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__53(void){
_start:
{
lean_object* v___x_1907_; lean_object* v___x_1908_; lean_object* v___x_1909_; 
v___x_1907_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__52, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__52_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__52);
v___x_1908_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__20, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__20_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__20);
v___x_1909_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1909_, 0, v___x_1908_);
lean_ctor_set(v___x_1909_, 1, v___x_1907_);
return v___x_1909_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__54(void){
_start:
{
lean_object* v___x_1910_; lean_object* v___x_1911_; lean_object* v___x_1912_; 
v___x_1910_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__53, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__53_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__53);
v___x_1911_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__18, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__18_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__18);
v___x_1912_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1912_, 0, v___x_1911_);
lean_ctor_set(v___x_1912_, 1, v___x_1910_);
return v___x_1912_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__55(void){
_start:
{
lean_object* v___x_1913_; lean_object* v___x_1914_; lean_object* v___x_1915_; 
v___x_1913_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__54, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__54_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__54);
v___x_1914_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__16, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__16_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__16);
v___x_1915_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1915_, 0, v___x_1914_);
lean_ctor_set(v___x_1915_, 1, v___x_1913_);
return v___x_1915_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__56(void){
_start:
{
lean_object* v___x_1916_; lean_object* v___x_1917_; lean_object* v___x_1918_; 
v___x_1916_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__55, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__55_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__55);
v___x_1917_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__14, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__14_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__14);
v___x_1918_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1918_, 0, v___x_1917_);
lean_ctor_set(v___x_1918_, 1, v___x_1916_);
return v___x_1918_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__57(void){
_start:
{
lean_object* v___x_1919_; lean_object* v___x_1920_; lean_object* v___x_1921_; 
v___x_1919_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__56, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__56_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__56);
v___x_1920_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__12, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__12_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__12);
v___x_1921_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1921_, 0, v___x_1920_);
lean_ctor_set(v___x_1921_, 1, v___x_1919_);
return v___x_1921_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__58(void){
_start:
{
lean_object* v___x_1922_; lean_object* v___x_1923_; lean_object* v___x_1924_; 
v___x_1922_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__57, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__57_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__57);
v___x_1923_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__10, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__10);
v___x_1924_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1924_, 0, v___x_1923_);
lean_ctor_set(v___x_1924_, 1, v___x_1922_);
return v___x_1924_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__59(void){
_start:
{
lean_object* v___x_1925_; lean_object* v___x_1926_; lean_object* v___x_1927_; 
v___x_1925_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__58, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__58_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__58);
v___x_1926_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__8, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__8);
v___x_1927_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1927_, 0, v___x_1926_);
lean_ctor_set(v___x_1927_, 1, v___x_1925_);
return v___x_1927_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__60(void){
_start:
{
lean_object* v___x_1928_; lean_object* v___x_1929_; lean_object* v___x_1930_; 
v___x_1928_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__59, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__59_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__59);
v___x_1929_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__7, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__7);
v___x_1930_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1930_, 0, v___x_1929_);
lean_ctor_set(v___x_1930_, 1, v___x_1928_);
return v___x_1930_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__61(void){
_start:
{
lean_object* v___x_1931_; lean_object* v___x_1932_; lean_object* v___x_1933_; 
v___x_1931_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__60, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__60_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__60);
v___x_1932_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__5, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__5);
v___x_1933_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1933_, 0, v___x_1932_);
lean_ctor_set(v___x_1933_, 1, v___x_1931_);
return v___x_1933_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__62(void){
_start:
{
lean_object* v___x_1934_; lean_object* v___x_1935_; lean_object* v___x_1936_; 
v___x_1934_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__61, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__61_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__61);
v___x_1935_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__3, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__3);
v___x_1936_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1936_, 0, v___x_1935_);
lean_ctor_set(v___x_1936_, 1, v___x_1934_);
return v___x_1936_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__63(void){
_start:
{
lean_object* v___x_1937_; lean_object* v___x_1938_; lean_object* v___x_1939_; 
v___x_1937_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__62, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__62_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__62);
v___x_1938_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__1, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__1);
v___x_1939_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1939_, 0, v___x_1938_);
lean_ctor_set(v___x_1939_, 1, v___x_1937_);
return v___x_1939_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable(void){
_start:
{
lean_object* v___x_1940_; 
v___x_1940_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__63, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__63_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__63);
return v___x_1940_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_lookup___at___00TensorEngine_Rules_Gen_forwardRules_spec__0___redArg(lean_object* v_x_1941_, lean_object* v_x_1942_){
_start:
{
if (lean_obj_tag(v_x_1942_) == 0)
{
lean_object* v___x_1943_; 
v___x_1943_ = lean_box(0);
return v___x_1943_;
}
else
{
lean_object* v_head_1944_; lean_object* v_tail_1945_; lean_object* v_fst_1946_; lean_object* v_snd_1947_; uint8_t v___x_1948_; 
v_head_1944_ = lean_ctor_get(v_x_1942_, 0);
v_tail_1945_ = lean_ctor_get(v_x_1942_, 1);
v_fst_1946_ = lean_ctor_get(v_head_1944_, 0);
v_snd_1947_ = lean_ctor_get(v_head_1944_, 1);
v___x_1948_ = lean_string_dec_eq(v_x_1941_, v_fst_1946_);
if (v___x_1948_ == 0)
{
v_x_1942_ = v_tail_1945_;
goto _start;
}
else
{
lean_object* v___x_1950_; 
lean_inc(v_snd_1947_);
v___x_1950_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_1950_, 0, v_snd_1947_);
return v___x_1950_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_lookup___at___00TensorEngine_Rules_Gen_forwardRules_spec__0___redArg___boxed(lean_object* v_x_1951_, lean_object* v_x_1952_){
_start:
{
lean_object* v_res_1953_; 
v_res_1953_ = lp_TensorEngine_List_lookup___at___00TensorEngine_Rules_Gen_forwardRules_spec__0___redArg(v_x_1951_, v_x_1952_);
lean_dec(v_x_1952_);
lean_dec_ref(v_x_1951_);
return v_res_1953_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardRules(lean_object* v_kind_1954_){
_start:
{
lean_object* v___x_1955_; lean_object* v___x_1956_; 
v___x_1955_ = lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable;
v___x_1956_ = lp_TensorEngine_List_lookup___at___00TensorEngine_Rules_Gen_forwardRules_spec__0___redArg(v_kind_1954_, v___x_1955_);
return v___x_1956_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_forwardRules___boxed(lean_object* v_kind_1957_){
_start:
{
lean_object* v_res_1958_; 
v_res_1958_ = lp_TensorEngine_TensorEngine_Rules_Gen_forwardRules(v_kind_1957_);
lean_dec_ref(v_kind_1957_);
return v_res_1958_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_lookup___at___00TensorEngine_Rules_Gen_forwardRules_spec__0(lean_object* v_00_u03b2_1959_, lean_object* v_x_1960_, lean_object* v_x_1961_){
_start:
{
lean_object* v___x_1962_; 
v___x_1962_ = lp_TensorEngine_List_lookup___at___00TensorEngine_Rules_Gen_forwardRules_spec__0___redArg(v_x_1960_, v_x_1961_);
return v___x_1962_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_lookup___at___00TensorEngine_Rules_Gen_forwardRules_spec__0___boxed(lean_object* v_00_u03b2_1963_, lean_object* v_x_1964_, lean_object* v_x_1965_){
_start:
{
lean_object* v_res_1966_; 
v_res_1966_ = lp_TensorEngine_List_lookup___at___00TensorEngine_Rules_Gen_forwardRules_spec__0(v_00_u03b2_1963_, v_x_1964_, v_x_1965_);
lean_dec(v_x_1965_);
lean_dec_ref(v_x_1964_);
return v_res_1966_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_deltaTable(void){
_start:
{
lean_object* v___x_1967_; 
v___x_1967_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__63, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__63_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__63);
return v___x_1967_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_deltaRules(lean_object* v_kind_1968_){
_start:
{
lean_object* v___x_1969_; lean_object* v___x_1970_; 
v___x_1969_ = lp_TensorEngine_TensorEngine_Rules_Gen_deltaTable;
v___x_1970_ = lp_TensorEngine_List_lookup___at___00TensorEngine_Rules_Gen_forwardRules_spec__0___redArg(v_kind_1968_, v___x_1969_);
return v___x_1970_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_deltaRules___boxed(lean_object* v_kind_1971_){
_start:
{
lean_object* v_res_1972_; 
v_res_1972_ = lp_TensorEngine_TensorEngine_Rules_Gen_deltaRules(v_kind_1971_);
lean_dec_ref(v_kind_1971_);
return v_res_1972_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_backwardTable(void){
_start:
{
lean_object* v___x_1973_; 
v___x_1973_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__63, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__63_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__63);
return v___x_1973_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_backwardRules(lean_object* v_kind_1974_){
_start:
{
lean_object* v___x_1975_; lean_object* v___x_1976_; 
v___x_1975_ = lp_TensorEngine_TensorEngine_Rules_Gen_backwardTable;
v___x_1976_ = lp_TensorEngine_List_lookup___at___00TensorEngine_Rules_Gen_forwardRules_spec__0___redArg(v_kind_1974_, v___x_1975_);
return v___x_1976_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_backwardRules___boxed(lean_object* v_kind_1977_){
_start:
{
lean_object* v_res_1978_; 
v_res_1978_ = lp_TensorEngine_TensorEngine_Rules_Gen_backwardRules(v_kind_1977_);
lean_dec_ref(v_kind_1977_);
return v_res_1978_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__0(void){
_start:
{
lean_object* v___x_1979_; lean_object* v___x_1980_; lean_object* v___x_1981_; 
v___x_1979_ = lean_box(0);
v___x_1980_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__28, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__28_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__28);
v___x_1981_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1981_, 0, v___x_1980_);
lean_ctor_set(v___x_1981_, 1, v___x_1979_);
return v___x_1981_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__1(void){
_start:
{
lean_object* v___x_1982_; lean_object* v___x_1983_; lean_object* v___x_1984_; 
v___x_1982_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__0, &lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__0);
v___x_1983_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__20, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__20_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__20);
v___x_1984_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1984_, 0, v___x_1983_);
lean_ctor_set(v___x_1984_, 1, v___x_1982_);
return v___x_1984_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__2(void){
_start:
{
lean_object* v___x_1985_; lean_object* v___x_1986_; lean_object* v___x_1987_; 
v___x_1985_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__1, &lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__1);
v___x_1986_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__16, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__16_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__16);
v___x_1987_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1987_, 0, v___x_1986_);
lean_ctor_set(v___x_1987_, 1, v___x_1985_);
return v___x_1987_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__3(void){
_start:
{
lean_object* v___x_1988_; lean_object* v___x_1989_; lean_object* v___x_1990_; 
v___x_1988_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__2, &lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__2);
v___x_1989_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__14, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__14_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__14);
v___x_1990_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1990_, 0, v___x_1989_);
lean_ctor_set(v___x_1990_, 1, v___x_1988_);
return v___x_1990_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__4(void){
_start:
{
lean_object* v___x_1991_; lean_object* v___x_1992_; lean_object* v___x_1993_; 
v___x_1991_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__3, &lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__3);
v___x_1992_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__10, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__10);
v___x_1993_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1993_, 0, v___x_1992_);
lean_ctor_set(v___x_1993_, 1, v___x_1991_);
return v___x_1993_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__5(void){
_start:
{
lean_object* v___x_1994_; lean_object* v___x_1995_; lean_object* v___x_1996_; 
v___x_1994_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__4, &lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__4);
v___x_1995_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__8, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__8);
v___x_1996_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1996_, 0, v___x_1995_);
lean_ctor_set(v___x_1996_, 1, v___x_1994_);
return v___x_1996_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__6(void){
_start:
{
lean_object* v___x_1997_; lean_object* v___x_1998_; lean_object* v___x_1999_; 
v___x_1997_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__5, &lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__5);
v___x_1998_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__5, &lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable___closed__5);
v___x_1999_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1999_, 0, v___x_1998_);
lean_ctor_set(v___x_1999_, 1, v___x_1997_);
return v___x_1999_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable(void){
_start:
{
lean_object* v___x_2000_; 
v___x_2000_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__6, &lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable___closed__6);
return v___x_2000_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationRules(lean_object* v_kind_2001_){
_start:
{
lean_object* v___x_2002_; lean_object* v___x_2003_; 
v___x_2002_ = lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable;
v___x_2003_ = lp_TensorEngine_List_lookup___at___00TensorEngine_Rules_Gen_forwardRules_spec__0___redArg(v_kind_2001_, v___x_2002_);
return v___x_2003_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationRules___boxed(lean_object* v_kind_2004_){
_start:
{
lean_object* v_res_2005_; 
v_res_2005_ = lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationRules(v_kind_2004_);
lean_dec_ref(v_kind_2004_);
return v_res_2005_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Lang(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_ActBackward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_ActBoundedForward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_ActHardsigmoidForward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_ActLipschitz(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_ActReluForward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_ActSigmoidForward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_ActSoftplusBackward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_ActSoftplusForward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_ActSoftplusLipschitz(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_AddBackward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_AddBound(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_AddForward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_BoundedDecayForward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_BroadcastBackwardSum(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_ExpandForward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_GainBackward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_GainDelta(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_GainForward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_GainParamGradient(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_KeymaskRestriction(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_L2NormBackward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_L2NormOutput(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_LerpBackward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_LerpDelta(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_LerpForward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_LinearBackwardAligned(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_LinearBackwardRandom(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_LinearInitCoherent(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_LinearLookup(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_LinearZeroInitGrown(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_MulBackward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_MulForward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_NormalizedResidualBackward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_NormalizedResidualForward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_ReshapeBackwardScatter(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_ReshapeForward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_ResidualBackward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_ResidualDepthBound(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_ResidualForward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_RmsNormBackward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_RmsNormOutput(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_RopeRotation(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_RoutedEffectivePositions(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_SoftmaxDerivative(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_SoftmaxUniformInit(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Claims_SparseAlignedSum(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Rules_Gen(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Rules_Lang(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_ActBackward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_ActBoundedForward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_ActHardsigmoidForward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_ActLipschitz(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_ActReluForward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_ActSigmoidForward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_ActSoftplusBackward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_ActSoftplusForward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_ActSoftplusLipschitz(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_AddBackward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_AddBound(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_AddForward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_BoundedDecayForward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_BroadcastBackwardSum(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_ExpandForward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_GainBackward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_GainDelta(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_GainForward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_GainParamGradient(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_KeymaskRestriction(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_L2NormBackward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_L2NormOutput(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_LerpBackward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_LerpDelta(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_LerpForward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_LinearBackwardAligned(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_LinearBackwardRandom(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_LinearInitCoherent(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_LinearLookup(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_LinearZeroInitGrown(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_MulBackward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_MulForward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_NormalizedResidualBackward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_NormalizedResidualForward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_ReshapeBackwardScatter(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_ReshapeForward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_ResidualBackward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_ResidualDepthBound(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_ResidualForward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_RmsNormBackward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_RmsNormOutput(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_RopeRotation(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_RoutedEffectivePositions(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_SoftmaxDerivative(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_SoftmaxUniformInit(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Claims_SparseAlignedSum(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions = _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_linearPositions);
lp_TensorEngine_TensorEngine_Rules_Gen_linearBackwardPositions = _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackwardPositions();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_linearBackwardPositions);
lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward = _init_lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_groupedBroadcastBackward);
lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd = _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_lerpToEnd);
lp_TensorEngine_TensorEngine_Rules_Gen_linearFanIn = _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearFanIn();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_linearFanIn);
lp_TensorEngine_TensorEngine_Rules_Gen_linearGains = _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearGains();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_linearGains);
lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward = _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_linearBackward);
lp_TensorEngine_TensorEngine_Rules_Gen_linearForward = _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearForward();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_linearForward);
lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta = _init_lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_linearDelta);
lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift = _init_lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_normL2Shift);
lp_TensorEngine_TensorEngine_Rules_Gen_normL2Length = _init_lp_TensorEngine_TensorEngine_Rules_Gen_normL2Length();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_normL2Length);
lp_TensorEngine_TensorEngine_Rules_Gen_normOutput = _init_lp_TensorEngine_TensorEngine_Rules_Gen_normOutput();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_normOutput);
lp_TensorEngine_TensorEngine_Rules_Gen_act = _init_lp_TensorEngine_TensorEngine_Rules_Gen_act();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_act);
lp_TensorEngine_TensorEngine_Rules_Gen_add = _init_lp_TensorEngine_TensorEngine_Rules_Gen_add();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_add);
lp_TensorEngine_TensorEngine_Rules_Gen_bias = _init_lp_TensorEngine_TensorEngine_Rules_Gen_bias();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_bias);
lp_TensorEngine_TensorEngine_Rules_Gen_expand = _init_lp_TensorEngine_TensorEngine_Rules_Gen_expand();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_expand);
lp_TensorEngine_TensorEngine_Rules_Gen_gain = _init_lp_TensorEngine_TensorEngine_Rules_Gen_gain();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_gain);
lp_TensorEngine_TensorEngine_Rules_Gen_grouped = _init_lp_TensorEngine_TensorEngine_Rules_Gen_grouped();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_grouped);
lp_TensorEngine_TensorEngine_Rules_Gen_keymask = _init_lp_TensorEngine_TensorEngine_Rules_Gen_keymask();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_keymask);
lp_TensorEngine_TensorEngine_Rules_Gen_lerp = _init_lp_TensorEngine_TensorEngine_Rules_Gen_lerp();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_lerp);
lp_TensorEngine_TensorEngine_Rules_Gen_linear = _init_lp_TensorEngine_TensorEngine_Rules_Gen_linear();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_linear);
lp_TensorEngine_TensorEngine_Rules_Gen_mul = _init_lp_TensorEngine_TensorEngine_Rules_Gen_mul();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_mul);
lp_TensorEngine_TensorEngine_Rules_Gen_norm = _init_lp_TensorEngine_TensorEngine_Rules_Gen_norm();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_norm);
lp_TensorEngine_TensorEngine_Rules_Gen_offset = _init_lp_TensorEngine_TensorEngine_Rules_Gen_offset();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_offset);
lp_TensorEngine_TensorEngine_Rules_Gen_reshape = _init_lp_TensorEngine_TensorEngine_Rules_Gen_reshape();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_reshape);
lp_TensorEngine_TensorEngine_Rules_Gen_residual = _init_lp_TensorEngine_TensorEngine_Rules_Gen_residual();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_residual);
lp_TensorEngine_TensorEngine_Rules_Gen_rope = _init_lp_TensorEngine_TensorEngine_Rules_Gen_rope();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_rope);
lp_TensorEngine_TensorEngine_Rules_Gen_scale = _init_lp_TensorEngine_TensorEngine_Rules_Gen_scale();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_scale);
lp_TensorEngine_TensorEngine_Rules_Gen_softmax = _init_lp_TensorEngine_TensorEngine_Rules_Gen_softmax();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_softmax);
lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable = _init_lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_forwardTable);
lp_TensorEngine_TensorEngine_Rules_Gen_deltaTable = _init_lp_TensorEngine_TensorEngine_Rules_Gen_deltaTable();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_deltaTable);
lp_TensorEngine_TensorEngine_Rules_Gen_backwardTable = _init_lp_TensorEngine_TensorEngine_Rules_Gen_backwardTable();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_backwardTable);
lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable = _init_lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Gen_paramActivationTable);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
