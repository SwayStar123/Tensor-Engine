// Lean compiler output
// Module: TensorEngine.Generated.RuleCheckHomogeneity
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.Homogeneity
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
static const lean_string_object lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "stream"};
static const lean_object* lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 31, .m_capacity = 31, .m_length = 30, .m_data = "forwardPrim_stream_homogeneous"};
static const lean_object* lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "stop_gradient"};
static const lean_object* lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 37, .m_capacity = 37, .m_length = 36, .m_data = "forwardPrim_stopGradient_homogeneous"};
static const lean_object* lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "depth_stack"};
static const lean_object* lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__6_value;
static const lean_string_object lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 35, .m_capacity = 35, .m_length = 34, .m_data = "forwardPrim_depthStack_homogeneous"};
static const lean_object* lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__7_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__7_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__8_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__8_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__9_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__5_value),((lean_object*)&lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__9_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__10_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__10_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__11_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory = (const lean_object*)&lp_TensorEngine_TensorEngine_ruleCheckForwardHomogeneityInventory___closed__11_value;
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Homogeneity(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Generated_RuleCheckHomogeneity(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Homogeneity(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
