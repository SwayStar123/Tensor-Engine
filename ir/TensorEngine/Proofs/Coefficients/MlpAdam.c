// Lean compiler output
// Module: TensorEngine.Proofs.Coefficients.MlpAdam
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.Coefficients.Check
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
lean_object* lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(lean_object*);
lean_object* l_Rat_div(lean_object*, lean_object*);
lean_object* l_Rat_neg(lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "std[W_in]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "classes[out]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "eps"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "size[hidden]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "std[W_h1]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__4_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "std[W_out]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "eta"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__6_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__7_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__5_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__7_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__8_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__4_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__8_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__9_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__9_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__10_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__10_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__11_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__11_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__12_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__12_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__13_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__15;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__16;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__17;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__18_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__18;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__19_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__19;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__20;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__21_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__21;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__22_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__22;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__23_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__23;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__24_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__24;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__25_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__25;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__26_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__26;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__27_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__27;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__28_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__28;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__29_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__29;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__30_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__30;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__31_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__31;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__32_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__32;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__33_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__33;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__34_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__34;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__35_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__35;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 37, .m_capacity = 37, .m_length = 36, .m_data = "sigma[W_in]: ms(W_in) at init, exact"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__36 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__36_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__37_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__37 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__37_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__38_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__37_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__37_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__38 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__38_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__39_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__39;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__40_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__40;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__41_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__41;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__42_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__42;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__43_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 61, .m_capacity = 61, .m_length = 60, .m_data = "mu[W_in]: ms(change of W_in = k dW x) at step 1, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__43 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__43_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__44_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__44;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__45_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__45;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__46_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__46 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__46_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__47_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__46_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__47 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__47_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__48_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 4}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__47_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__48 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__48_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__49_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__49;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__50_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__50;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__51_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__51;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__52_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__52;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__53_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__53;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__54_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__54;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__55_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__55;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__56_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__56;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__57_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__57;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__58_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__58;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__59_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__59;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__60_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__60;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__61_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__61;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__62_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__62;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__63_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__63;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__64_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__64;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__65_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__65;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__66_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__66;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__67_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__67;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__68_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(2) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__68 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__68_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__69_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__69;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__70_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(3) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__70 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__70_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__71_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__71;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__72_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__72;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__73_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__73;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__74_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__74;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__75_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(4) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__75 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__75_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__76_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__75_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__76 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__76_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__77_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__77;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__78_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(5) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__78 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__78_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__79_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__78_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__79 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__79_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__80_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__80;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__81_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__81;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__82_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__82;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__83_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__83;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__84_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__68_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__68_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__84 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__84_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__85_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__85;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__86_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__86;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__87_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__75_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__75_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__87 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__87_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__88_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__87_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__88 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__88_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__89_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__89;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__90_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__78_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__78_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__90 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__90_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__91_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__90_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__91 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__91_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__92_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__92;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__93_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__93;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__94_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__94;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__95_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)(((size_t)(6) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__95 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__95_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__96_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__96;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__97_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(6) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__97 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__97_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__98_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__97_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__97_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__98 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__98_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__99_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__99;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__100_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__100;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__101_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__101;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__102_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__102;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__103_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__103;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__104_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__104;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__105_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__105;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__106_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__106;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__107_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__107;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__108_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 59, .m_capacity = 59, .m_length = 58, .m_data = "mu[b_in]: ms(change of b_in = k db) at step 1, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__108 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__108_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__109_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__109;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__110_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 37, .m_capacity = 37, .m_length = 36, .m_data = "sigma[W_h1]: ms(W_h1) at init, exact"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__110 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__110_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__111_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__111;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__112_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__112;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__113_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__113;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__114_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__114;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__115_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__115;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__116_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__116;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__117_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__117;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__118_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__118;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__119_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 61, .m_capacity = 61, .m_length = 60, .m_data = "mu[W_h1]: ms(change of W_h1 = k dW x) at step 1, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__119 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__119_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__120_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__120;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__121_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__121;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__122_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__122;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__123_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__123;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__124_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__37_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__124 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__124_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__125_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__125;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__126_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__126;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__127_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__127;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__128_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__128;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__129_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__129;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__130_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)(((size_t)(6) << 1) | 1)),((lean_object*)(((size_t)(6) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__130 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__130_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__131_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__131;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__132_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__132;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__133_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__38_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__133 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__133_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__134_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__134;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__135_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__135;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__136_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__136;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__137_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__137;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__138_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__130_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__138 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__138_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__139_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__139;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__140_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__140;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__141_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__141;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__142_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__142;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__143_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__143;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__144_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__144;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__145_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__145;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__146_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__146;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__147_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__147;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__148_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__148;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__149_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 59, .m_capacity = 59, .m_length = 58, .m_data = "mu[b_h1]: ms(change of b_h1 = k db) at step 1, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__149 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__149_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__150_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__150;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__151_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__151;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__152_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__152;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__153_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__153;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__154_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__154;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__155_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__155;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__156_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__156;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__157_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__157;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__158_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__158;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__159_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__159;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__160_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__160;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__161_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__161;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__162_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__162;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__163_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__163;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__164_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__164;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__165_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__165;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__166_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__166;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__167_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__167;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__168_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__168;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__169_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__169;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__170_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__170;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__171_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__171;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__172_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__172;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__173_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__173;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__174_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__174;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__175_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 109, .m_capacity = 109, .m_length = 108, .m_data = "sigma[W_out]: ms(change of W_out = W (F(s + k ds) - F(s)) through the update of b_h1) at step 1, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__175 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__175_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__176_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__176;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__177_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__177;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__178_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__178;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__179_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__179;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__180_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__180;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__181_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__181;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__182_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__182;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__183_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__183;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__184_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__184;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__185_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__185;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__186_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__186;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__187_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__187;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__188_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__188;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__189_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__189;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__190_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__190;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__191_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__191;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__192_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__192;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__193_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__193;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__194_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__194;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__195_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__195;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__196_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__196;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__197_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__197;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__198_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 2}, .m_objs = {((lean_object*)(((size_t)(30) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__198 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__198_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__199_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__199;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__200_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__200;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__201_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__201;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__202_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__202;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__203_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__203;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__204_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__204;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__205_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__205;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__206_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__206;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__207_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__207;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__208_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__208;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__209_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__209;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__210_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__210;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__211_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__211;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__212_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__212;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__213_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__213;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__214_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__214;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__215_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__215;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__216_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__216;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__217_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__217;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__218_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__218;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__219_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__219;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__220_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__220;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__221_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__221;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__222_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__222;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__223_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__223;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__224_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__224;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__225_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__225;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__226_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__226;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__227_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__227;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__228_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__228;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__229_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 89, .m_capacity = 89, .m_length = 88, .m_data = "sigma[W_out] side: k E|u| E|x| - eps > 0 (Adam step 1 sign-like on the gradient entries)"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__229 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__229_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__230_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__230;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__231_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__231;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__232_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__232;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__233_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__233;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__234_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__234;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__235_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__235;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__236_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__236;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__237_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__237;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__238_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__238;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__239_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__239;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__240_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__240;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__241_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__241;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__242_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__242;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__243_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__243;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__244_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 63, .m_capacity = 63, .m_length = 62, .m_data = "mu[W_out]: ms(change of W_out = k dW x) at step 1, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__244 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__244_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__245_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__245;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__246_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__246;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__247_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__247;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__248_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__248;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__249_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__249;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__250_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__250;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__251_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__251;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__252_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__252;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__253_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__253;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__254_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__254;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__255_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__255;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__256_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__46_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__46_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__256 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__256_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__257_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__257;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__258_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__258;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__259_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__259;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__260_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__260;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__261_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__261;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__262_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__262;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__263_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__263;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__264_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__264;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__265_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__265;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__266_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__266;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__267_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__70_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__70_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__267 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__267_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__268_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__268;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__269_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__269;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__270_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__270;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__271_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__271;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__272_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__272;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__273_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__273;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__274_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__274;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__275_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__275;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__276_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__276;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__277_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__277;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__278_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 61, .m_capacity = 61, .m_length = 60, .m_data = "mu[b_out]: ms(change of b_out = k db) at step 1, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__278 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__278_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__279_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__279;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__280_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__280;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__281_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__281;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__282_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__282;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__283_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__283;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__284_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__284;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__285_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__285;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__286_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__286;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__287_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__287;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__288_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__288;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__289_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__289;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__290_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__290;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__291_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__291;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__292_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__292;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__293_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__293;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__294_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__294;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__295_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__295;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__296_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__296;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__297_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__297;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__298_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__298;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__299_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__299;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__300_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__300;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__301_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__301;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__302_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__302;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__303_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__303;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__304_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__304;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__305_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__305;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__306_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__306;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__307_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__307;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__308_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__308;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__309_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__309;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__310_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__310;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__311_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__311;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate;
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14(void){
_start:
{
lean_object* v___x_29_; lean_object* v___x_30_; 
v___x_29_ = lean_unsigned_to_nat(1u);
v___x_30_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_29_);
return v___x_30_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__15(void){
_start:
{
lean_object* v___x_31_; lean_object* v___x_32_; 
v___x_31_ = lean_unsigned_to_nat(2u);
v___x_32_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_31_);
return v___x_32_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__16(void){
_start:
{
lean_object* v___x_33_; lean_object* v___x_34_; lean_object* v___x_35_; 
v___x_33_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__15, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__15_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__15);
v___x_34_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14);
v___x_35_ = l_Rat_div(v___x_34_, v___x_33_);
return v___x_35_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__17(void){
_start:
{
lean_object* v___x_36_; lean_object* v___x_37_; lean_object* v___x_38_; 
v___x_36_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__15, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__15_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__15);
v___x_37_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__16, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__16_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__16);
v___x_38_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_38_, 0, v___x_37_);
lean_ctor_set(v___x_38_, 1, v___x_36_);
return v___x_38_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__18(void){
_start:
{
lean_object* v___x_39_; lean_object* v___x_40_; 
v___x_39_ = lean_unsigned_to_nat(65536u);
v___x_40_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_39_);
return v___x_40_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__19(void){
_start:
{
lean_object* v___x_41_; lean_object* v___x_42_; lean_object* v___x_43_; 
v___x_41_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__18, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__18_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__18);
v___x_42_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__15, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__15_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__15);
v___x_43_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_43_, 0, v___x_42_);
lean_ctor_set(v___x_43_, 1, v___x_41_);
return v___x_43_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__20(void){
_start:
{
lean_object* v___x_44_; lean_object* v___x_45_; 
v___x_44_ = lean_unsigned_to_nat(0u);
v___x_45_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_44_);
return v___x_45_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__21(void){
_start:
{
lean_object* v___x_46_; lean_object* v___x_47_; 
v___x_46_ = lean_unsigned_to_nat(100000000u);
v___x_47_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_46_);
return v___x_47_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__22(void){
_start:
{
lean_object* v___x_48_; lean_object* v___x_49_; lean_object* v___x_50_; 
v___x_48_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__21, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__21_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__21);
v___x_49_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14);
v___x_50_ = l_Rat_div(v___x_49_, v___x_48_);
return v___x_50_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__23(void){
_start:
{
lean_object* v___x_51_; lean_object* v___x_52_; lean_object* v___x_53_; 
v___x_51_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__22, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__22_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__22);
v___x_52_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__20, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__20_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__20);
v___x_53_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_53_, 0, v___x_52_);
lean_ctor_set(v___x_53_, 1, v___x_51_);
return v___x_53_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__24(void){
_start:
{
lean_object* v___x_54_; lean_object* v___x_55_; lean_object* v___x_56_; 
v___x_54_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__18, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__18_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__18);
v___x_55_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14);
v___x_56_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_56_, 0, v___x_55_);
lean_ctor_set(v___x_56_, 1, v___x_54_);
return v___x_56_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__25(void){
_start:
{
lean_object* v___x_57_; lean_object* v___x_58_; 
v___x_57_ = lean_unsigned_to_nat(10000u);
v___x_58_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_57_);
return v___x_58_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__26(void){
_start:
{
lean_object* v___x_59_; lean_object* v___x_60_; lean_object* v___x_61_; 
v___x_59_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__25, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__25_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__25);
v___x_60_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14);
v___x_61_ = l_Rat_div(v___x_60_, v___x_59_);
return v___x_61_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__27(void){
_start:
{
lean_object* v___x_62_; lean_object* v___x_63_; 
v___x_62_ = lean_unsigned_to_nat(10u);
v___x_63_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_62_);
return v___x_63_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__28(void){
_start:
{
lean_object* v___x_64_; lean_object* v___x_65_; lean_object* v___x_66_; 
v___x_64_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__27, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__27_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__27);
v___x_65_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__26, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__26_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__26);
v___x_66_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_66_, 0, v___x_65_);
lean_ctor_set(v___x_66_, 1, v___x_64_);
return v___x_66_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__29(void){
_start:
{
lean_object* v___x_67_; lean_object* v___x_68_; lean_object* v___x_69_; 
v___x_67_ = lean_box(0);
v___x_68_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__28, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__28_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__28);
v___x_69_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_69_, 0, v___x_68_);
lean_ctor_set(v___x_69_, 1, v___x_67_);
return v___x_69_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__30(void){
_start:
{
lean_object* v___x_70_; lean_object* v___x_71_; lean_object* v___x_72_; 
v___x_70_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__29, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__29_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__29);
v___x_71_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__17, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__17_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__17);
v___x_72_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_72_, 0, v___x_71_);
lean_ctor_set(v___x_72_, 1, v___x_70_);
return v___x_72_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__31(void){
_start:
{
lean_object* v___x_73_; lean_object* v___x_74_; lean_object* v___x_75_; 
v___x_73_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__30, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__30_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__30);
v___x_74_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__17, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__17_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__17);
v___x_75_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_75_, 0, v___x_74_);
lean_ctor_set(v___x_75_, 1, v___x_73_);
return v___x_75_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__32(void){
_start:
{
lean_object* v___x_76_; lean_object* v___x_77_; lean_object* v___x_78_; 
v___x_76_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__31, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__31_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__31);
v___x_77_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__24, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__24_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__24);
v___x_78_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_78_, 0, v___x_77_);
lean_ctor_set(v___x_78_, 1, v___x_76_);
return v___x_78_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__33(void){
_start:
{
lean_object* v___x_79_; lean_object* v___x_80_; lean_object* v___x_81_; 
v___x_79_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__32, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__32_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__32);
v___x_80_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__23, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__23_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__23);
v___x_81_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_81_, 0, v___x_80_);
lean_ctor_set(v___x_81_, 1, v___x_79_);
return v___x_81_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__34(void){
_start:
{
lean_object* v___x_82_; lean_object* v___x_83_; lean_object* v___x_84_; 
v___x_82_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__33, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__33_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__33);
v___x_83_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__19, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__19_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__19);
v___x_84_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_84_, 0, v___x_83_);
lean_ctor_set(v___x_84_, 1, v___x_82_);
return v___x_84_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__35(void){
_start:
{
lean_object* v___x_85_; lean_object* v___x_86_; lean_object* v___x_87_; 
v___x_85_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__34, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__34_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__34);
v___x_86_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__17, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__17_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__17);
v___x_87_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_87_, 0, v___x_86_);
lean_ctor_set(v___x_87_, 1, v___x_85_);
return v___x_87_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__39(void){
_start:
{
lean_object* v___x_93_; lean_object* v___x_94_; 
v___x_93_ = lean_unsigned_to_nat(4u);
v___x_94_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_93_);
return v___x_94_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__40(void){
_start:
{
lean_object* v___x_95_; lean_object* v___x_96_; lean_object* v___x_97_; 
v___x_95_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__39, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__39_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__39);
v___x_96_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14);
v___x_97_ = l_Rat_div(v___x_96_, v___x_95_);
return v___x_97_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__41(void){
_start:
{
lean_object* v___x_98_; lean_object* v___x_99_; lean_object* v___x_100_; 
v___x_98_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__39, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__39_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__39);
v___x_99_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__40, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__40_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__40);
v___x_100_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_100_, 0, v___x_99_);
lean_ctor_set(v___x_100_, 1, v___x_98_);
return v___x_100_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__42(void){
_start:
{
lean_object* v___x_101_; lean_object* v___x_102_; lean_object* v___x_103_; lean_object* v___x_104_; 
v___x_101_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__41, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__41_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__41);
v___x_102_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__38));
v___x_103_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__36));
v___x_104_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_104_, 0, v___x_103_);
lean_ctor_set(v___x_104_, 1, v___x_102_);
lean_ctor_set(v___x_104_, 2, v___x_101_);
return v___x_104_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__44(void){
_start:
{
lean_object* v___x_106_; lean_object* v___x_107_; 
v___x_106_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14);
v___x_107_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_107_, 0, v___x_106_);
return v___x_107_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__45(void){
_start:
{
lean_object* v___x_108_; lean_object* v___x_109_; 
v___x_108_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__15, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__15_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__15);
v___x_109_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_109_, 0, v___x_108_);
return v___x_109_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__49(void){
_start:
{
lean_object* v___x_116_; lean_object* v___x_117_; lean_object* v___x_118_; 
v___x_116_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__48));
v___x_117_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__44, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__44_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__44);
v___x_118_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_118_, 0, v___x_117_);
lean_ctor_set(v___x_118_, 1, v___x_116_);
return v___x_118_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__50(void){
_start:
{
lean_object* v___x_119_; lean_object* v___x_120_; 
v___x_119_ = lean_unsigned_to_nat(707106781u);
v___x_120_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_119_);
return v___x_120_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__51(void){
_start:
{
lean_object* v___x_121_; lean_object* v___x_122_; 
v___x_121_ = lean_unsigned_to_nat(1000000000u);
v___x_122_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_121_);
return v___x_122_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__52(void){
_start:
{
lean_object* v___x_123_; lean_object* v___x_124_; lean_object* v___x_125_; 
v___x_123_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__51, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__51_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__51);
v___x_124_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__50, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__50_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__50);
v___x_125_ = l_Rat_div(v___x_124_, v___x_123_);
return v___x_125_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__53(void){
_start:
{
lean_object* v___x_126_; lean_object* v___x_127_; 
v___x_126_ = lean_unsigned_to_nat(999992371u);
v___x_127_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_126_);
return v___x_127_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__54(void){
_start:
{
lean_object* v___x_128_; lean_object* v___x_129_; lean_object* v___x_130_; 
v___x_128_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__51, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__51_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__51);
v___x_129_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__53, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__53_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__53);
v___x_130_ = l_Rat_div(v___x_129_, v___x_128_);
return v___x_130_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__55(void){
_start:
{
lean_object* v___x_131_; lean_object* v___x_132_; lean_object* v___x_133_; 
v___x_131_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__54, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__54_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__54);
v___x_132_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__52, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__52_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__52);
v___x_133_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_133_, 0, v___x_132_);
lean_ctor_set(v___x_133_, 1, v___x_131_);
return v___x_133_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__56(void){
_start:
{
lean_object* v___x_134_; lean_object* v___x_135_; lean_object* v___x_136_; lean_object* v___x_137_; 
v___x_134_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__55, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__55_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__55);
v___x_135_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__49, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__49_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__49);
v___x_136_ = lean_box(0);
v___x_137_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_137_, 0, v___x_136_);
lean_ctor_set(v___x_137_, 1, v___x_135_);
lean_ctor_set(v___x_137_, 2, v___x_134_);
return v___x_137_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__57(void){
_start:
{
lean_object* v___x_138_; lean_object* v___x_139_; 
v___x_138_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__56, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__56_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__56);
v___x_139_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_139_, 0, v___x_138_);
return v___x_139_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__58(void){
_start:
{
lean_object* v___x_140_; lean_object* v___x_141_; lean_object* v___x_142_; 
v___x_140_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__57, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__57_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__57);
v___x_141_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__45, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__45_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__45);
v___x_142_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_142_, 0, v___x_141_);
lean_ctor_set(v___x_142_, 1, v___x_140_);
return v___x_142_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__59(void){
_start:
{
lean_object* v___x_143_; lean_object* v___x_144_; 
v___x_143_ = lean_unsigned_to_nat(88622683u);
v___x_144_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_143_);
return v___x_144_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__60(void){
_start:
{
lean_object* v___x_145_; lean_object* v___x_146_; 
v___x_145_ = lean_unsigned_to_nat(50000000u);
v___x_146_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_145_);
return v___x_146_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__61(void){
_start:
{
lean_object* v___x_147_; lean_object* v___x_148_; lean_object* v___x_149_; 
v___x_147_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__60, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__60_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__60);
v___x_148_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__59, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__59_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__59);
v___x_149_ = l_Rat_div(v___x_148_, v___x_147_);
return v___x_149_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__62(void){
_start:
{
lean_object* v___x_150_; lean_object* v___x_151_; 
v___x_150_ = lean_unsigned_to_nat(35449079u);
v___x_151_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_150_);
return v___x_151_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__63(void){
_start:
{
lean_object* v___x_152_; lean_object* v___x_153_; 
v___x_152_ = lean_unsigned_to_nat(20000000u);
v___x_153_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_152_);
return v___x_153_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__64(void){
_start:
{
lean_object* v___x_154_; lean_object* v___x_155_; lean_object* v___x_156_; 
v___x_154_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__63, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__63_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__63);
v___x_155_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__62, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__62_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__62);
v___x_156_ = l_Rat_div(v___x_155_, v___x_154_);
return v___x_156_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__65(void){
_start:
{
lean_object* v___x_157_; lean_object* v___x_158_; lean_object* v___x_159_; 
v___x_157_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__64, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__64_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__64);
v___x_158_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__61, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__61_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__61);
v___x_159_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_159_, 0, v___x_158_);
lean_ctor_set(v___x_159_, 1, v___x_157_);
return v___x_159_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__66(void){
_start:
{
lean_object* v___x_160_; lean_object* v___x_161_; lean_object* v___x_162_; lean_object* v___x_163_; 
v___x_160_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__65, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__65_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__65);
v___x_161_ = lean_box(6);
v___x_162_ = lean_box(0);
v___x_163_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_163_, 0, v___x_162_);
lean_ctor_set(v___x_163_, 1, v___x_161_);
lean_ctor_set(v___x_163_, 2, v___x_160_);
return v___x_163_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__67(void){
_start:
{
lean_object* v___x_164_; lean_object* v___x_165_; lean_object* v___x_166_; 
v___x_164_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__66, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__66_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__66);
v___x_165_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__58, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__58_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__58);
v___x_166_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_166_, 0, v___x_165_);
lean_ctor_set(v___x_166_, 1, v___x_164_);
return v___x_166_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__69(void){
_start:
{
lean_object* v___x_169_; lean_object* v___x_170_; lean_object* v___x_171_; 
v___x_169_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__68));
v___x_170_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__67, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__67_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__67);
v___x_171_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_171_, 0, v___x_170_);
lean_ctor_set(v___x_171_, 1, v___x_169_);
return v___x_171_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__71(void){
_start:
{
lean_object* v___x_174_; lean_object* v___x_175_; 
v___x_174_ = lean_unsigned_to_nat(256u);
v___x_175_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_174_);
return v___x_175_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__72(void){
_start:
{
lean_object* v___x_176_; lean_object* v___x_177_; lean_object* v___x_178_; 
v___x_176_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__71, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__71_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__71);
v___x_177_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14);
v___x_178_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_178_, 0, v___x_177_);
lean_ctor_set(v___x_178_, 1, v___x_176_);
return v___x_178_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__73(void){
_start:
{
lean_object* v___x_179_; lean_object* v___x_180_; lean_object* v___x_181_; lean_object* v___x_182_; 
v___x_179_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__72, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__72_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__72);
v___x_180_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__70));
v___x_181_ = lean_box(0);
v___x_182_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_182_, 0, v___x_181_);
lean_ctor_set(v___x_182_, 1, v___x_180_);
lean_ctor_set(v___x_182_, 2, v___x_179_);
return v___x_182_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__74(void){
_start:
{
lean_object* v___x_183_; lean_object* v___x_184_; lean_object* v___x_185_; 
v___x_183_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__73, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__73_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__73);
v___x_184_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__69, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__69_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__69);
v___x_185_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_185_, 0, v___x_184_);
lean_ctor_set(v___x_185_, 1, v___x_183_);
return v___x_185_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__77(void){
_start:
{
lean_object* v___x_190_; lean_object* v___x_191_; lean_object* v___x_192_; 
v___x_190_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__76));
v___x_191_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__74, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__74_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__74);
v___x_192_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_192_, 0, v___x_191_);
lean_ctor_set(v___x_192_, 1, v___x_190_);
return v___x_192_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__80(void){
_start:
{
lean_object* v___x_197_; lean_object* v___x_198_; lean_object* v___x_199_; 
v___x_197_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__79));
v___x_198_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__77, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__77_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__77);
v___x_199_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_199_, 0, v___x_198_);
lean_ctor_set(v___x_199_, 1, v___x_197_);
return v___x_199_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__81(void){
_start:
{
lean_object* v___x_200_; lean_object* v___x_201_; lean_object* v___x_202_; 
v___x_200_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__80, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__80_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__80);
v___x_201_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__44, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__44_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__44);
v___x_202_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_202_, 0, v___x_201_);
lean_ctor_set(v___x_202_, 1, v___x_200_);
return v___x_202_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__82(void){
_start:
{
lean_object* v___x_203_; lean_object* v___x_204_; 
v___x_203_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__49, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__49_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__49);
v___x_204_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_204_, 0, v___x_203_);
return v___x_204_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__83(void){
_start:
{
lean_object* v___x_205_; lean_object* v___x_206_; lean_object* v___x_207_; 
v___x_205_ = lean_box(6);
v___x_206_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__82, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__82_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__82);
v___x_207_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_207_, 0, v___x_206_);
lean_ctor_set(v___x_207_, 1, v___x_205_);
return v___x_207_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__85(void){
_start:
{
lean_object* v___x_210_; lean_object* v___x_211_; lean_object* v___x_212_; 
v___x_210_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__84));
v___x_211_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__83, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__83_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__83);
v___x_212_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_212_, 0, v___x_211_);
lean_ctor_set(v___x_212_, 1, v___x_210_);
return v___x_212_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__86(void){
_start:
{
lean_object* v___x_213_; lean_object* v___x_214_; lean_object* v___x_215_; 
v___x_213_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__70));
v___x_214_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__85, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__85_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__85);
v___x_215_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_215_, 0, v___x_214_);
lean_ctor_set(v___x_215_, 1, v___x_213_);
return v___x_215_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__89(void){
_start:
{
lean_object* v___x_220_; lean_object* v___x_221_; lean_object* v___x_222_; 
v___x_220_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__88));
v___x_221_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__86, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__86_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__86);
v___x_222_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_222_, 0, v___x_221_);
lean_ctor_set(v___x_222_, 1, v___x_220_);
return v___x_222_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__92(void){
_start:
{
lean_object* v___x_227_; lean_object* v___x_228_; lean_object* v___x_229_; 
v___x_227_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__91));
v___x_228_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__89, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__89_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__89);
v___x_229_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_229_, 0, v___x_228_);
lean_ctor_set(v___x_229_, 1, v___x_227_);
return v___x_229_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__93(void){
_start:
{
lean_object* v___x_230_; lean_object* v___x_231_; lean_object* v___x_232_; 
v___x_230_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__92, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__92_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__92);
v___x_231_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__81, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__81_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__81);
v___x_232_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_232_, 0, v___x_231_);
lean_ctor_set(v___x_232_, 1, v___x_230_);
return v___x_232_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__94(void){
_start:
{
lean_object* v___x_233_; lean_object* v___x_234_; 
v___x_233_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__93, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__93_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__93);
v___x_234_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_234_, 0, v___x_233_);
return v___x_234_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__96(void){
_start:
{
lean_object* v___x_237_; lean_object* v___x_238_; lean_object* v___x_239_; 
v___x_237_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__95));
v___x_238_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__94, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__94_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__94);
v___x_239_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_239_, 0, v___x_238_);
lean_ctor_set(v___x_239_, 1, v___x_237_);
return v___x_239_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__99(void){
_start:
{
lean_object* v___x_244_; lean_object* v___x_245_; lean_object* v___x_246_; 
v___x_244_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__98));
v___x_245_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__96, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__96_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__96);
v___x_246_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_246_, 0, v___x_245_);
lean_ctor_set(v___x_246_, 1, v___x_244_);
return v___x_246_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__100(void){
_start:
{
lean_object* v___x_247_; lean_object* v___x_248_; 
v___x_247_ = lean_unsigned_to_nat(318293u);
v___x_248_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_247_);
return v___x_248_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__101(void){
_start:
{
lean_object* v___x_249_; lean_object* v___x_250_; 
v___x_249_ = lean_cstr_to_nat("100000000000000");
v___x_250_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_249_);
return v___x_250_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__102(void){
_start:
{
lean_object* v___x_251_; lean_object* v___x_252_; lean_object* v___x_253_; 
v___x_251_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__101, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__101_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__101);
v___x_252_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__100, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__100_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__100);
v___x_253_ = l_Rat_div(v___x_252_, v___x_251_);
return v___x_253_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__103(void){
_start:
{
lean_object* v___x_254_; lean_object* v___x_255_; 
v___x_254_ = lean_unsigned_to_nat(31831u);
v___x_255_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_254_);
return v___x_255_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__104(void){
_start:
{
lean_object* v___x_256_; lean_object* v___x_257_; 
v___x_256_ = lean_unsigned_to_nat(1000u);
v___x_257_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_256_);
return v___x_257_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__105(void){
_start:
{
lean_object* v___x_258_; lean_object* v___x_259_; lean_object* v___x_260_; 
v___x_258_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__104, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__104_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__104);
v___x_259_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__103, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__103_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__103);
v___x_260_ = l_Rat_div(v___x_259_, v___x_258_);
return v___x_260_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__106(void){
_start:
{
lean_object* v___x_261_; lean_object* v___x_262_; lean_object* v___x_263_; 
v___x_261_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__105, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__105_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__105);
v___x_262_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__102, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__102_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__102);
v___x_263_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_263_, 0, v___x_262_);
lean_ctor_set(v___x_263_, 1, v___x_261_);
return v___x_263_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__107(void){
_start:
{
lean_object* v___x_264_; lean_object* v___x_265_; lean_object* v___x_266_; lean_object* v___x_267_; 
v___x_264_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__106, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__106_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__106);
v___x_265_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__99, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__99_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__99);
v___x_266_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__43));
v___x_267_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_267_, 0, v___x_266_);
lean_ctor_set(v___x_267_, 1, v___x_265_);
lean_ctor_set(v___x_267_, 2, v___x_264_);
return v___x_267_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__109(void){
_start:
{
lean_object* v___x_269_; lean_object* v___x_270_; lean_object* v___x_271_; lean_object* v___x_272_; 
v___x_269_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__106, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__106_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__106);
v___x_270_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__99, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__99_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__99);
v___x_271_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__108));
v___x_272_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_272_, 0, v___x_271_);
lean_ctor_set(v___x_272_, 1, v___x_270_);
lean_ctor_set(v___x_272_, 2, v___x_269_);
return v___x_272_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__111(void){
_start:
{
lean_object* v___x_274_; lean_object* v___x_275_; 
v___x_274_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__16, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__16_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__16);
v___x_275_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_275_, 0, v___x_274_);
return v___x_275_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__112(void){
_start:
{
lean_object* v___x_276_; lean_object* v___x_277_; lean_object* v___x_278_; 
v___x_276_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__87));
v___x_277_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__111, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__111_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__111);
v___x_278_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_278_, 0, v___x_277_);
lean_ctor_set(v___x_278_, 1, v___x_276_);
return v___x_278_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__113(void){
_start:
{
lean_object* v___x_279_; lean_object* v___x_280_; lean_object* v___x_281_; 
v___x_279_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__38));
v___x_280_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__112, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__112_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__112);
v___x_281_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_281_, 0, v___x_280_);
lean_ctor_set(v___x_281_, 1, v___x_279_);
return v___x_281_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__114(void){
_start:
{
lean_object* v___x_282_; lean_object* v___x_283_; 
v___x_282_ = lean_unsigned_to_nat(32u);
v___x_283_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_282_);
return v___x_283_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__115(void){
_start:
{
lean_object* v___x_284_; lean_object* v___x_285_; lean_object* v___x_286_; 
v___x_284_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__114, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__114_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__114);
v___x_285_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14);
v___x_286_ = l_Rat_div(v___x_285_, v___x_284_);
return v___x_286_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__116(void){
_start:
{
lean_object* v___x_287_; lean_object* v___x_288_; 
v___x_287_ = lean_unsigned_to_nat(8u);
v___x_288_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_287_);
return v___x_288_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__117(void){
_start:
{
lean_object* v___x_289_; lean_object* v___x_290_; lean_object* v___x_291_; 
v___x_289_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__116, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__116_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__116);
v___x_290_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__115, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__115_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__115);
v___x_291_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_291_, 0, v___x_290_);
lean_ctor_set(v___x_291_, 1, v___x_289_);
return v___x_291_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__118(void){
_start:
{
lean_object* v___x_292_; lean_object* v___x_293_; lean_object* v___x_294_; lean_object* v___x_295_; 
v___x_292_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__117, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__117_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__117);
v___x_293_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__113, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__113_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__113);
v___x_294_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__110));
v___x_295_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_295_, 0, v___x_294_);
lean_ctor_set(v___x_295_, 1, v___x_293_);
lean_ctor_set(v___x_295_, 2, v___x_292_);
return v___x_295_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__120(void){
_start:
{
lean_object* v___x_297_; lean_object* v___x_298_; 
v___x_297_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__73, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__73_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__73);
v___x_298_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_298_, 0, v___x_297_);
return v___x_298_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__121(void){
_start:
{
lean_object* v___x_299_; lean_object* v___x_300_; lean_object* v___x_301_; 
v___x_299_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__120, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__120_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__120);
v___x_300_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__45, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__45_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__45);
v___x_301_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_301_, 0, v___x_300_);
lean_ctor_set(v___x_301_, 1, v___x_299_);
return v___x_301_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__122(void){
_start:
{
lean_object* v___x_302_; lean_object* v___x_303_; lean_object* v___x_304_; 
v___x_302_ = lean_box(6);
v___x_303_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__58, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__58_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__58);
v___x_304_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_304_, 0, v___x_303_);
lean_ctor_set(v___x_304_, 1, v___x_302_);
return v___x_304_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__123(void){
_start:
{
lean_object* v___x_305_; lean_object* v___x_306_; lean_object* v___x_307_; 
v___x_305_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__68));
v___x_306_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__122, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__122_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__122);
v___x_307_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_307_, 0, v___x_306_);
lean_ctor_set(v___x_307_, 1, v___x_305_);
return v___x_307_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__125(void){
_start:
{
lean_object* v___x_310_; lean_object* v___x_311_; lean_object* v___x_312_; 
v___x_310_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__124));
v___x_311_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__123, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__123_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__123);
v___x_312_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_312_, 0, v___x_311_);
lean_ctor_set(v___x_312_, 1, v___x_310_);
return v___x_312_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__126(void){
_start:
{
lean_object* v___x_313_; lean_object* v___x_314_; lean_object* v___x_315_; 
v___x_313_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__79));
v___x_314_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__125, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__125_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__125);
v___x_315_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_315_, 0, v___x_314_);
lean_ctor_set(v___x_315_, 1, v___x_313_);
return v___x_315_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__127(void){
_start:
{
lean_object* v___x_316_; lean_object* v___x_317_; lean_object* v___x_318_; 
v___x_316_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__126, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__126_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__126);
v___x_317_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__121, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__121_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__121);
v___x_318_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_318_, 0, v___x_317_);
lean_ctor_set(v___x_318_, 1, v___x_316_);
return v___x_318_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__128(void){
_start:
{
lean_object* v___x_319_; lean_object* v___x_320_; lean_object* v___x_321_; 
v___x_319_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__120, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__120_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__120);
v___x_320_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__127, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__127_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__127);
v___x_321_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_321_, 0, v___x_320_);
lean_ctor_set(v___x_321_, 1, v___x_319_);
return v___x_321_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__129(void){
_start:
{
lean_object* v___x_322_; lean_object* v___x_323_; lean_object* v___x_324_; 
v___x_322_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__82, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__82_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__82);
v___x_323_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__111, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__111_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__111);
v___x_324_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_324_, 0, v___x_323_);
lean_ctor_set(v___x_324_, 1, v___x_322_);
return v___x_324_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__131(void){
_start:
{
lean_object* v___x_327_; lean_object* v___x_328_; lean_object* v___x_329_; 
v___x_327_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__130));
v___x_328_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__129, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__129_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__129);
v___x_329_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_329_, 0, v___x_328_);
lean_ctor_set(v___x_329_, 1, v___x_327_);
return v___x_329_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__132(void){
_start:
{
lean_object* v___x_330_; lean_object* v___x_331_; lean_object* v___x_332_; 
v___x_330_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__84));
v___x_331_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__131, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__131_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__131);
v___x_332_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_332_, 0, v___x_331_);
lean_ctor_set(v___x_332_, 1, v___x_330_);
return v___x_332_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__134(void){
_start:
{
lean_object* v___x_335_; lean_object* v___x_336_; lean_object* v___x_337_; 
v___x_335_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__133));
v___x_336_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__132, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__132_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__132);
v___x_337_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_337_, 0, v___x_336_);
lean_ctor_set(v___x_337_, 1, v___x_335_);
return v___x_337_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__135(void){
_start:
{
lean_object* v___x_338_; lean_object* v___x_339_; lean_object* v___x_340_; 
v___x_338_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__91));
v___x_339_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__134, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__134_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__134);
v___x_340_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_340_, 0, v___x_339_);
lean_ctor_set(v___x_340_, 1, v___x_338_);
return v___x_340_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__136(void){
_start:
{
lean_object* v___x_341_; lean_object* v___x_342_; lean_object* v___x_343_; 
v___x_341_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__135, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__135_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__135);
v___x_342_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__128, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__128_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__128);
v___x_343_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_343_, 0, v___x_342_);
lean_ctor_set(v___x_343_, 1, v___x_341_);
return v___x_343_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__137(void){
_start:
{
lean_object* v___x_344_; lean_object* v___x_345_; 
v___x_344_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__136, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__136_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__136);
v___x_345_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_345_, 0, v___x_344_);
return v___x_345_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__139(void){
_start:
{
lean_object* v___x_348_; lean_object* v___x_349_; lean_object* v___x_350_; 
v___x_348_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__138));
v___x_349_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__137, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__137_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__137);
v___x_350_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_350_, 0, v___x_349_);
lean_ctor_set(v___x_350_, 1, v___x_348_);
return v___x_350_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__140(void){
_start:
{
lean_object* v___x_351_; lean_object* v___x_352_; lean_object* v___x_353_; 
v___x_351_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__98));
v___x_352_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__139, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__139_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__139);
v___x_353_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_353_, 0, v___x_352_);
lean_ctor_set(v___x_353_, 1, v___x_351_);
return v___x_353_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__141(void){
_start:
{
lean_object* v___x_354_; lean_object* v___x_355_; lean_object* v___x_356_; 
v___x_354_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__70));
v___x_355_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__140, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__140_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__140);
v___x_356_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_356_, 0, v___x_355_);
lean_ctor_set(v___x_356_, 1, v___x_354_);
return v___x_356_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__142(void){
_start:
{
lean_object* v___x_357_; lean_object* v___x_358_; lean_object* v___x_359_; 
v___x_357_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__38));
v___x_358_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__141, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__141_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__141);
v___x_359_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_359_, 0, v___x_358_);
lean_ctor_set(v___x_359_, 1, v___x_357_);
return v___x_359_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__143(void){
_start:
{
lean_object* v___x_360_; lean_object* v___x_361_; 
v___x_360_ = lean_unsigned_to_nat(126651u);
v___x_361_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_360_);
return v___x_361_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__144(void){
_start:
{
lean_object* v___x_362_; lean_object* v___x_363_; 
v___x_362_ = lean_cstr_to_nat("1000000000000000");
v___x_363_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_362_);
return v___x_363_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__145(void){
_start:
{
lean_object* v___x_364_; lean_object* v___x_365_; lean_object* v___x_366_; 
v___x_364_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__144, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__144_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__144);
v___x_365_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__143, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__143_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__143);
v___x_366_ = l_Rat_div(v___x_365_, v___x_364_);
return v___x_366_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__146(void){
_start:
{
lean_object* v___x_367_; lean_object* v___x_368_; 
v___x_367_ = lean_cstr_to_nat("87034300000");
v___x_368_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_367_);
return v___x_368_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__147(void){
_start:
{
lean_object* v___x_369_; lean_object* v___x_370_; lean_object* v___x_371_; 
v___x_369_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__146, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__146_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__146);
v___x_370_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__145, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__145_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__145);
v___x_371_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_371_, 0, v___x_370_);
lean_ctor_set(v___x_371_, 1, v___x_369_);
return v___x_371_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__148(void){
_start:
{
lean_object* v___x_372_; lean_object* v___x_373_; lean_object* v___x_374_; lean_object* v___x_375_; 
v___x_372_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__147, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__147_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__147);
v___x_373_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__142, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__142_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__142);
v___x_374_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__119));
v___x_375_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_375_, 0, v___x_374_);
lean_ctor_set(v___x_375_, 1, v___x_373_);
lean_ctor_set(v___x_375_, 2, v___x_372_);
return v___x_375_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__150(void){
_start:
{
lean_object* v___x_377_; lean_object* v___x_378_; 
v___x_377_ = lean_unsigned_to_nat(353553391u);
v___x_378_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_377_);
return v___x_378_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__151(void){
_start:
{
lean_object* v___x_379_; lean_object* v___x_380_; 
v___x_379_ = lean_unsigned_to_nat(500000000u);
v___x_380_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_379_);
return v___x_380_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__152(void){
_start:
{
lean_object* v___x_381_; lean_object* v___x_382_; lean_object* v___x_383_; 
v___x_381_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__151, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__151_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__151);
v___x_382_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__150, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__150_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__150);
v___x_383_ = l_Rat_div(v___x_382_, v___x_381_);
return v___x_383_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__153(void){
_start:
{
lean_object* v___x_384_; lean_object* v___x_385_; lean_object* v___x_386_; 
v___x_384_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__152, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__152_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__152);
v___x_385_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__52, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__52_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__52);
v___x_386_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_386_, 0, v___x_385_);
lean_ctor_set(v___x_386_, 1, v___x_384_);
return v___x_386_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__154(void){
_start:
{
lean_object* v___x_387_; lean_object* v___x_388_; lean_object* v___x_389_; lean_object* v___x_390_; 
v___x_387_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__153, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__153_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__153);
v___x_388_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__111, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__111_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__111);
v___x_389_ = lean_box(0);
v___x_390_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_390_, 0, v___x_389_);
lean_ctor_set(v___x_390_, 1, v___x_388_);
lean_ctor_set(v___x_390_, 2, v___x_387_);
return v___x_390_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__155(void){
_start:
{
lean_object* v___x_391_; lean_object* v___x_392_; 
v___x_391_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__154, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__154_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__154);
v___x_392_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_392_, 0, v___x_391_);
return v___x_392_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__156(void){
_start:
{
lean_object* v___x_393_; lean_object* v___x_394_; lean_object* v___x_395_; 
v___x_393_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__155, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__155_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__155);
v___x_394_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__57, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__57_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__57);
v___x_395_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_395_, 0, v___x_394_);
lean_ctor_set(v___x_395_, 1, v___x_393_);
return v___x_395_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__157(void){
_start:
{
lean_object* v___x_396_; lean_object* v___x_397_; lean_object* v___x_398_; 
v___x_396_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__66, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__66_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__66);
v___x_397_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__156, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__156_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__156);
v___x_398_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_398_, 0, v___x_397_);
lean_ctor_set(v___x_398_, 1, v___x_396_);
return v___x_398_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__158(void){
_start:
{
lean_object* v___x_399_; lean_object* v___x_400_; lean_object* v___x_401_; 
v___x_399_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__68));
v___x_400_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__157, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__157_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__157);
v___x_401_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_401_, 0, v___x_400_);
lean_ctor_set(v___x_401_, 1, v___x_399_);
return v___x_401_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__159(void){
_start:
{
lean_object* v___x_402_; lean_object* v___x_403_; lean_object* v___x_404_; 
v___x_402_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__73, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__73_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__73);
v___x_403_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__158, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__158_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__158);
v___x_404_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_404_, 0, v___x_403_);
lean_ctor_set(v___x_404_, 1, v___x_402_);
return v___x_404_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__160(void){
_start:
{
lean_object* v___x_405_; lean_object* v___x_406_; lean_object* v___x_407_; 
v___x_405_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__79));
v___x_406_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__159, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__159_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__159);
v___x_407_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_407_, 0, v___x_406_);
lean_ctor_set(v___x_407_, 1, v___x_405_);
return v___x_407_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__161(void){
_start:
{
lean_object* v___x_408_; lean_object* v___x_409_; lean_object* v___x_410_; 
v___x_408_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__160, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__160_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__160);
v___x_409_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__44, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__44_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__44);
v___x_410_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_410_, 0, v___x_409_);
lean_ctor_set(v___x_410_, 1, v___x_408_);
return v___x_410_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__162(void){
_start:
{
lean_object* v___x_411_; lean_object* v___x_412_; lean_object* v___x_413_; 
v___x_411_ = lean_box(6);
v___x_412_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__129, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__129_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__129);
v___x_413_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_413_, 0, v___x_412_);
lean_ctor_set(v___x_413_, 1, v___x_411_);
return v___x_413_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__163(void){
_start:
{
lean_object* v___x_414_; lean_object* v___x_415_; lean_object* v___x_416_; 
v___x_414_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__84));
v___x_415_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__162, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__162_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__162);
v___x_416_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_416_, 0, v___x_415_);
lean_ctor_set(v___x_416_, 1, v___x_414_);
return v___x_416_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__164(void){
_start:
{
lean_object* v___x_417_; lean_object* v___x_418_; lean_object* v___x_419_; 
v___x_417_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__70));
v___x_418_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__163, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__163_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__163);
v___x_419_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_419_, 0, v___x_418_);
lean_ctor_set(v___x_419_, 1, v___x_417_);
return v___x_419_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__165(void){
_start:
{
lean_object* v___x_420_; lean_object* v___x_421_; lean_object* v___x_422_; 
v___x_420_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__91));
v___x_421_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__164, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__164_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__164);
v___x_422_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_422_, 0, v___x_421_);
lean_ctor_set(v___x_422_, 1, v___x_420_);
return v___x_422_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__166(void){
_start:
{
lean_object* v___x_423_; lean_object* v___x_424_; lean_object* v___x_425_; 
v___x_423_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__165, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__165_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__165);
v___x_424_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__161, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__161_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__161);
v___x_425_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_425_, 0, v___x_424_);
lean_ctor_set(v___x_425_, 1, v___x_423_);
return v___x_425_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__167(void){
_start:
{
lean_object* v___x_426_; lean_object* v___x_427_; 
v___x_426_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__166, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__166_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__166);
v___x_427_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_427_, 0, v___x_426_);
return v___x_427_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__168(void){
_start:
{
lean_object* v___x_428_; lean_object* v___x_429_; lean_object* v___x_430_; 
v___x_428_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__95));
v___x_429_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__167, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__167_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__167);
v___x_430_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_430_, 0, v___x_429_);
lean_ctor_set(v___x_430_, 1, v___x_428_);
return v___x_430_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__169(void){
_start:
{
lean_object* v___x_431_; lean_object* v___x_432_; lean_object* v___x_433_; 
v___x_431_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__98));
v___x_432_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__168, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__168_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__168);
v___x_433_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_433_, 0, v___x_432_);
lean_ctor_set(v___x_433_, 1, v___x_431_);
return v___x_433_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__170(void){
_start:
{
lean_object* v___x_434_; lean_object* v___x_435_; 
v___x_434_ = lean_unsigned_to_nat(9947u);
v___x_435_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_434_);
return v___x_435_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__171(void){
_start:
{
lean_object* v___x_436_; lean_object* v___x_437_; 
v___x_436_ = lean_cstr_to_nat("3125000000000");
v___x_437_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_436_);
return v___x_437_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__172(void){
_start:
{
lean_object* v___x_438_; lean_object* v___x_439_; lean_object* v___x_440_; 
v___x_438_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__171, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__171_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__171);
v___x_439_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__170, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__170_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__170);
v___x_440_ = l_Rat_div(v___x_439_, v___x_438_);
return v___x_440_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__173(void){
_start:
{
lean_object* v___x_441_; lean_object* v___x_442_; lean_object* v___x_443_; 
v___x_441_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__105, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__105_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__105);
v___x_442_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__172, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__172_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__172);
v___x_443_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_443_, 0, v___x_442_);
lean_ctor_set(v___x_443_, 1, v___x_441_);
return v___x_443_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__174(void){
_start:
{
lean_object* v___x_444_; lean_object* v___x_445_; lean_object* v___x_446_; lean_object* v___x_447_; 
v___x_444_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__173, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__173_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__173);
v___x_445_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__169, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__169_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__169);
v___x_446_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__149));
v___x_447_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_447_, 0, v___x_446_);
lean_ctor_set(v___x_447_, 1, v___x_445_);
lean_ctor_set(v___x_447_, 2, v___x_444_);
return v___x_447_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__176(void){
_start:
{
lean_object* v___x_449_; lean_object* v___x_450_; 
v___x_449_ = lean_unsigned_to_nat(200000000u);
v___x_450_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_449_);
return v___x_450_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__177(void){
_start:
{
lean_object* v___x_451_; lean_object* v___x_452_; lean_object* v___x_453_; 
v___x_451_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__176, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__176_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__176);
v___x_452_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14);
v___x_453_ = l_Rat_div(v___x_452_, v___x_451_);
return v___x_453_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__178(void){
_start:
{
lean_object* v___x_454_; lean_object* v___x_455_; 
v___x_454_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__177, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__177_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__177);
v___x_455_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_455_, 0, v___x_454_);
return v___x_455_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__179(void){
_start:
{
lean_object* v___x_456_; lean_object* v___x_457_; 
v___x_456_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14);
v___x_457_ = l_Rat_neg(v___x_456_);
return v___x_457_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__180(void){
_start:
{
lean_object* v___x_458_; lean_object* v___x_459_; 
v___x_458_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__179, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__179_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__179);
v___x_459_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_459_, 0, v___x_458_);
return v___x_459_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__181(void){
_start:
{
lean_object* v___x_460_; lean_object* v___x_461_; lean_object* v___x_462_; 
v___x_460_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__57, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__57_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__57);
v___x_461_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__180, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__180_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__180);
v___x_462_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_462_, 0, v___x_461_);
lean_ctor_set(v___x_462_, 1, v___x_460_);
return v___x_462_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__182(void){
_start:
{
lean_object* v___x_463_; lean_object* v___x_464_; 
v___x_463_ = lean_unsigned_to_nat(35355339u);
v___x_464_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_463_);
return v___x_464_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__183(void){
_start:
{
lean_object* v___x_465_; lean_object* v___x_466_; 
v___x_465_ = lean_unsigned_to_nat(25000000u);
v___x_466_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_465_);
return v___x_466_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__184(void){
_start:
{
lean_object* v___x_467_; lean_object* v___x_468_; lean_object* v___x_469_; 
v___x_467_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__183, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__183_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__183);
v___x_468_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__182, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__182_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__182);
v___x_469_ = l_Rat_div(v___x_468_, v___x_467_);
return v___x_469_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__185(void){
_start:
{
lean_object* v___x_470_; lean_object* v___x_471_; 
v___x_470_ = lean_unsigned_to_nat(141421357u);
v___x_471_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_470_);
return v___x_471_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__186(void){
_start:
{
lean_object* v___x_472_; lean_object* v___x_473_; lean_object* v___x_474_; 
v___x_472_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__21, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__21_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__21);
v___x_473_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__185, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__185_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__185);
v___x_474_ = l_Rat_div(v___x_473_, v___x_472_);
return v___x_474_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__187(void){
_start:
{
lean_object* v___x_475_; lean_object* v___x_476_; lean_object* v___x_477_; 
v___x_475_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__186, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__186_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__186);
v___x_476_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__184, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__184_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__184);
v___x_477_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_477_, 0, v___x_476_);
lean_ctor_set(v___x_477_, 1, v___x_475_);
return v___x_477_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__188(void){
_start:
{
lean_object* v___x_478_; lean_object* v___x_479_; lean_object* v___x_480_; lean_object* v___x_481_; 
v___x_478_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__187, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__187_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__187);
v___x_479_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__45, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__45_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__45);
v___x_480_ = lean_box(0);
v___x_481_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_481_, 0, v___x_480_);
lean_ctor_set(v___x_481_, 1, v___x_479_);
lean_ctor_set(v___x_481_, 2, v___x_478_);
return v___x_481_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__189(void){
_start:
{
lean_object* v___x_482_; lean_object* v___x_483_; 
v___x_482_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__188, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__188_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__188);
v___x_483_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_483_, 0, v___x_482_);
return v___x_483_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__190(void){
_start:
{
lean_object* v___x_484_; lean_object* v___x_485_; lean_object* v___x_486_; 
v___x_484_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__189, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__189_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__189);
v___x_485_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__181, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__181_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__181);
v___x_486_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_486_, 0, v___x_485_);
lean_ctor_set(v___x_486_, 1, v___x_484_);
return v___x_486_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__191(void){
_start:
{
lean_object* v___x_487_; lean_object* v___x_488_; lean_object* v___x_489_; 
v___x_487_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__66, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__66_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__66);
v___x_488_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__190, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__190_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__190);
v___x_489_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_489_, 0, v___x_488_);
lean_ctor_set(v___x_489_, 1, v___x_487_);
return v___x_489_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__192(void){
_start:
{
lean_object* v___x_490_; lean_object* v___x_491_; lean_object* v___x_492_; 
v___x_490_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__68));
v___x_491_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__191, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__191_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__191);
v___x_492_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_492_, 0, v___x_491_);
lean_ctor_set(v___x_492_, 1, v___x_490_);
return v___x_492_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__193(void){
_start:
{
lean_object* v___x_493_; lean_object* v___x_494_; lean_object* v___x_495_; 
v___x_493_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__73, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__73_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__73);
v___x_494_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__192, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__192_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__192);
v___x_495_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_495_, 0, v___x_494_);
lean_ctor_set(v___x_495_, 1, v___x_493_);
return v___x_495_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__194(void){
_start:
{
lean_object* v___x_496_; lean_object* v___x_497_; lean_object* v___x_498_; 
v___x_496_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__79));
v___x_497_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__193, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__193_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__193);
v___x_498_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_498_, 0, v___x_497_);
lean_ctor_set(v___x_498_, 1, v___x_496_);
return v___x_498_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__195(void){
_start:
{
lean_object* v___x_499_; lean_object* v___x_500_; lean_object* v___x_501_; 
v___x_499_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__194, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__194_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__194);
v___x_500_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__44, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__44_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__44);
v___x_501_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_501_, 0, v___x_500_);
lean_ctor_set(v___x_501_, 1, v___x_499_);
return v___x_501_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__196(void){
_start:
{
lean_object* v___x_502_; lean_object* v___x_503_; 
v___x_502_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__195, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__195_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__195);
v___x_503_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_503_, 0, v___x_502_);
lean_ctor_set(v___x_503_, 1, v___x_502_);
return v___x_503_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__197(void){
_start:
{
lean_object* v___x_504_; lean_object* v___x_505_; lean_object* v___x_506_; 
v___x_504_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__196, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__196_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__196);
v___x_505_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__178, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__178_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__178);
v___x_506_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_506_, 0, v___x_505_);
lean_ctor_set(v___x_506_, 1, v___x_504_);
return v___x_506_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__199(void){
_start:
{
lean_object* v___x_509_; lean_object* v___x_510_; 
v___x_509_ = lean_unsigned_to_nat(20000u);
v___x_510_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_509_);
return v___x_510_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__200(void){
_start:
{
lean_object* v___x_511_; lean_object* v___x_512_; lean_object* v___x_513_; 
v___x_511_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__199, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__199_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__199);
v___x_512_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14);
v___x_513_ = l_Rat_div(v___x_512_, v___x_511_);
return v___x_513_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__201(void){
_start:
{
lean_object* v___x_514_; lean_object* v___x_515_; 
v___x_514_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__200, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__200_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__200);
v___x_515_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_515_, 0, v___x_514_);
return v___x_515_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__202(void){
_start:
{
lean_object* v___x_516_; lean_object* v___x_517_; lean_object* v___x_518_; 
v___x_516_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__155, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__155_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__155);
v___x_517_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__201, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__201_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__201);
v___x_518_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_518_, 0, v___x_517_);
lean_ctor_set(v___x_518_, 1, v___x_516_);
return v___x_518_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__203(void){
_start:
{
lean_object* v___x_519_; lean_object* v___x_520_; lean_object* v___x_521_; 
v___x_519_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__76));
v___x_520_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__202, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__202_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__202);
v___x_521_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_521_, 0, v___x_520_);
lean_ctor_set(v___x_521_, 1, v___x_519_);
return v___x_521_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__204(void){
_start:
{
lean_object* v___x_522_; lean_object* v___x_523_; lean_object* v___x_524_; 
v___x_522_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__124));
v___x_523_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__203, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__203_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__203);
v___x_524_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_524_, 0, v___x_523_);
lean_ctor_set(v___x_524_, 1, v___x_522_);
return v___x_524_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__205(void){
_start:
{
lean_object* v___x_525_; lean_object* v___x_526_; 
v___x_525_ = lean_unsigned_to_nat(125001763u);
v___x_526_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_525_);
return v___x_526_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__206(void){
_start:
{
lean_object* v___x_527_; lean_object* v___x_528_; 
v___x_527_ = lean_unsigned_to_nat(250000000u);
v___x_528_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_527_);
return v___x_528_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__207(void){
_start:
{
lean_object* v___x_529_; lean_object* v___x_530_; lean_object* v___x_531_; 
v___x_529_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__206, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__206_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__206);
v___x_530_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__205, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__205_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__205);
v___x_531_ = l_Rat_div(v___x_530_, v___x_529_);
return v___x_531_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__208(void){
_start:
{
lean_object* v___x_532_; lean_object* v___x_533_; 
v___x_532_ = lean_unsigned_to_nat(250056419u);
v___x_533_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_532_);
return v___x_533_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__209(void){
_start:
{
lean_object* v___x_534_; lean_object* v___x_535_; lean_object* v___x_536_; 
v___x_534_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__151, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__151_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__151);
v___x_535_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__208, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__208_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__208);
v___x_536_ = l_Rat_div(v___x_535_, v___x_534_);
return v___x_536_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__210(void){
_start:
{
lean_object* v___x_537_; lean_object* v___x_538_; lean_object* v___x_539_; 
v___x_537_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__209, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__209_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__209);
v___x_538_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__207, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__207_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__207);
v___x_539_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_539_, 0, v___x_538_);
lean_ctor_set(v___x_539_, 1, v___x_537_);
return v___x_539_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__211(void){
_start:
{
lean_object* v___x_540_; lean_object* v___x_541_; lean_object* v___x_542_; lean_object* v___x_543_; 
v___x_540_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__210, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__210_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__210);
v___x_541_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__204, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__204_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__204);
v___x_542_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__198));
v___x_543_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_543_, 0, v___x_542_);
lean_ctor_set(v___x_543_, 1, v___x_541_);
lean_ctor_set(v___x_543_, 2, v___x_540_);
return v___x_543_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__212(void){
_start:
{
lean_object* v___x_544_; lean_object* v___x_545_; 
v___x_544_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__211, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__211_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__211);
v___x_545_ = lean_alloc_ctor(4, 1, 0);
lean_ctor_set(v___x_545_, 0, v___x_544_);
return v___x_545_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__213(void){
_start:
{
lean_object* v___x_546_; lean_object* v___x_547_; lean_object* v___x_548_; 
v___x_546_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__212, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__212_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__212);
v___x_547_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__44, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__44_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__44);
v___x_548_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_548_, 0, v___x_547_);
lean_ctor_set(v___x_548_, 1, v___x_546_);
return v___x_548_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__214(void){
_start:
{
lean_object* v___x_549_; lean_object* v___x_550_; 
v___x_549_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__213, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__213_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__213);
v___x_550_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_550_, 0, v___x_549_);
lean_ctor_set(v___x_550_, 1, v___x_549_);
return v___x_550_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__215(void){
_start:
{
lean_object* v___x_551_; lean_object* v___x_552_; lean_object* v___x_553_; 
v___x_551_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__214, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__214_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__214);
v___x_552_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__197, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__197_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__197);
v___x_553_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_553_, 0, v___x_552_);
lean_ctor_set(v___x_553_, 1, v___x_551_);
return v___x_553_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__216(void){
_start:
{
lean_object* v___x_554_; lean_object* v___x_555_; lean_object* v___x_556_; 
v___x_554_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__95));
v___x_555_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__215, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__215_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__215);
v___x_556_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_556_, 0, v___x_555_);
lean_ctor_set(v___x_556_, 1, v___x_554_);
return v___x_556_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__217(void){
_start:
{
lean_object* v___x_557_; lean_object* v___x_558_; lean_object* v___x_559_; 
v___x_557_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__47));
v___x_558_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__216, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__216_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__216);
v___x_559_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_559_, 0, v___x_558_);
lean_ctor_set(v___x_559_, 1, v___x_557_);
return v___x_559_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__218(void){
_start:
{
lean_object* v___x_560_; lean_object* v___x_561_; lean_object* v___x_562_; 
v___x_560_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__70));
v___x_561_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__217, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__217_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__217);
v___x_562_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_562_, 0, v___x_561_);
lean_ctor_set(v___x_562_, 1, v___x_560_);
return v___x_562_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__219(void){
_start:
{
lean_object* v___x_563_; lean_object* v___x_564_; lean_object* v___x_565_; 
v___x_563_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__90));
v___x_564_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__218, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__218_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__218);
v___x_565_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_565_, 0, v___x_564_);
lean_ctor_set(v___x_565_, 1, v___x_563_);
return v___x_565_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__220(void){
_start:
{
lean_object* v___x_566_; lean_object* v___x_567_; 
v___x_566_ = lean_unsigned_to_nat(15171u);
v___x_567_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_566_);
return v___x_567_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__221(void){
_start:
{
lean_object* v___x_568_; 
v___x_568_ = lean_cstr_to_nat("10000000000000000000");
return v___x_568_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__222(void){
_start:
{
lean_object* v___x_569_; lean_object* v___x_570_; 
v___x_569_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__221, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__221_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__221);
v___x_570_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_569_);
return v___x_570_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__223(void){
_start:
{
lean_object* v___x_571_; lean_object* v___x_572_; lean_object* v___x_573_; 
v___x_571_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__222, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__222_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__222);
v___x_572_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__220, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__220_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__220);
v___x_573_ = l_Rat_div(v___x_572_, v___x_571_);
return v___x_573_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__224(void){
_start:
{
lean_object* v___x_574_; lean_object* v___x_575_; 
v___x_574_ = lean_unsigned_to_nat(104301u);
v___x_575_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_574_);
return v___x_575_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__225(void){
_start:
{
lean_object* v___x_576_; lean_object* v___x_577_; 
v___x_576_ = lean_unsigned_to_nat(2000000000u);
v___x_577_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_576_);
return v___x_577_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__226(void){
_start:
{
lean_object* v___x_578_; lean_object* v___x_579_; lean_object* v___x_580_; 
v___x_578_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__225, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__225_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__225);
v___x_579_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__224, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__224_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__224);
v___x_580_ = l_Rat_div(v___x_579_, v___x_578_);
return v___x_580_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__227(void){
_start:
{
lean_object* v___x_581_; lean_object* v___x_582_; lean_object* v___x_583_; 
v___x_581_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__226, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__226_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__226);
v___x_582_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__223, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__223_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__223);
v___x_583_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_583_, 0, v___x_582_);
lean_ctor_set(v___x_583_, 1, v___x_581_);
return v___x_583_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__228(void){
_start:
{
lean_object* v___x_584_; lean_object* v___x_585_; lean_object* v___x_586_; lean_object* v___x_587_; 
v___x_584_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__227, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__227_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__227);
v___x_585_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__219, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__219_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__219);
v___x_586_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__175));
v___x_587_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_587_, 0, v___x_586_);
lean_ctor_set(v___x_587_, 1, v___x_585_);
lean_ctor_set(v___x_587_, 2, v___x_584_);
return v___x_587_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__230(void){
_start:
{
lean_object* v___x_589_; lean_object* v___x_590_; lean_object* v___x_591_; 
v___x_589_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__56, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__56_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__56);
v___x_590_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__195, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__195_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__195);
v___x_591_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_591_, 0, v___x_590_);
lean_ctor_set(v___x_591_, 1, v___x_589_);
return v___x_591_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__231(void){
_start:
{
lean_object* v___x_592_; lean_object* v___x_593_; lean_object* v___x_594_; 
v___x_592_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__188, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__188_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__188);
v___x_593_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__230, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__230_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__230);
v___x_594_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_594_, 0, v___x_593_);
lean_ctor_set(v___x_594_, 1, v___x_592_);
return v___x_594_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__232(void){
_start:
{
lean_object* v___x_595_; lean_object* v___x_596_; 
v___x_595_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__66, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__66_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__66);
v___x_596_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_596_, 0, v___x_595_);
return v___x_596_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__233(void){
_start:
{
lean_object* v___x_597_; lean_object* v___x_598_; lean_object* v___x_599_; 
v___x_597_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__232, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__232_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__232);
v___x_598_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__231, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__231_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__231);
v___x_599_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_599_, 0, v___x_598_);
lean_ctor_set(v___x_599_, 1, v___x_597_);
return v___x_599_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__234(void){
_start:
{
lean_object* v___x_600_; lean_object* v___x_601_; lean_object* v___x_602_; 
v___x_600_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__120, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__120_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__120);
v___x_601_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__233, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__233_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__233);
v___x_602_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_602_, 0, v___x_601_);
lean_ctor_set(v___x_602_, 1, v___x_600_);
return v___x_602_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__235(void){
_start:
{
lean_object* v___x_603_; lean_object* v___x_604_; lean_object* v___x_605_; 
v___x_603_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__78));
v___x_604_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__234, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__234_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__234);
v___x_605_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_605_, 0, v___x_604_);
lean_ctor_set(v___x_605_, 1, v___x_603_);
return v___x_605_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__236(void){
_start:
{
lean_object* v___x_606_; lean_object* v___x_607_; 
v___x_606_ = lean_unsigned_to_nat(6887u);
v___x_607_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_606_);
return v___x_607_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__237(void){
_start:
{
lean_object* v___x_608_; lean_object* v___x_609_; 
v___x_608_ = lean_unsigned_to_nat(6250000u);
v___x_609_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_608_);
return v___x_609_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__238(void){
_start:
{
lean_object* v___x_610_; lean_object* v___x_611_; lean_object* v___x_612_; 
v___x_610_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__237, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__237_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__237);
v___x_611_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__236, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__236_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__236);
v___x_612_ = l_Rat_div(v___x_611_, v___x_610_);
return v___x_612_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__239(void){
_start:
{
lean_object* v___x_613_; lean_object* v___x_614_; 
v___x_613_ = lean_unsigned_to_nat(19947u);
v___x_614_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_613_);
return v___x_614_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__240(void){
_start:
{
lean_object* v___x_615_; lean_object* v___x_616_; 
v___x_615_ = lean_unsigned_to_nat(12500u);
v___x_616_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_615_);
return v___x_616_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__241(void){
_start:
{
lean_object* v___x_617_; lean_object* v___x_618_; lean_object* v___x_619_; 
v___x_617_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__240, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__240_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__240);
v___x_618_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__239, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__239_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__239);
v___x_619_ = l_Rat_div(v___x_618_, v___x_617_);
return v___x_619_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__242(void){
_start:
{
lean_object* v___x_620_; lean_object* v___x_621_; lean_object* v___x_622_; 
v___x_620_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__241, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__241_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__241);
v___x_621_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__238, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__238_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__238);
v___x_622_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_622_, 0, v___x_621_);
lean_ctor_set(v___x_622_, 1, v___x_620_);
return v___x_622_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__243(void){
_start:
{
lean_object* v___x_623_; lean_object* v___x_624_; lean_object* v___x_625_; lean_object* v___x_626_; 
v___x_623_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__242, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__242_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__242);
v___x_624_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__235, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__235_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__235);
v___x_625_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__229));
v___x_626_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_626_, 0, v___x_625_);
lean_ctor_set(v___x_626_, 1, v___x_624_);
lean_ctor_set(v___x_626_, 2, v___x_623_);
return v___x_626_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__245(void){
_start:
{
lean_object* v___x_628_; lean_object* v___x_629_; lean_object* v___x_630_; 
v___x_628_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__66, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__66_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__66);
v___x_629_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__82, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__82_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__82);
v___x_630_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_630_, 0, v___x_629_);
lean_ctor_set(v___x_630_, 1, v___x_628_);
return v___x_630_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__246(void){
_start:
{
lean_object* v___x_631_; lean_object* v___x_632_; lean_object* v___x_633_; 
v___x_631_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__46));
v___x_632_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__245, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__245_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__245);
v___x_633_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_633_, 0, v___x_632_);
lean_ctor_set(v___x_633_, 1, v___x_631_);
return v___x_633_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__247(void){
_start:
{
lean_object* v___x_634_; lean_object* v___x_635_; lean_object* v___x_636_; 
v___x_634_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__68));
v___x_635_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__246, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__246_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__246);
v___x_636_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_636_, 0, v___x_635_);
lean_ctor_set(v___x_636_, 1, v___x_634_);
return v___x_636_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__248(void){
_start:
{
lean_object* v___x_637_; lean_object* v___x_638_; lean_object* v___x_639_; 
v___x_637_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__76));
v___x_638_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__247, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__247_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__247);
v___x_639_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_639_, 0, v___x_638_);
lean_ctor_set(v___x_639_, 1, v___x_637_);
return v___x_639_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__249(void){
_start:
{
lean_object* v___x_640_; lean_object* v___x_641_; lean_object* v___x_642_; 
v___x_640_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__124));
v___x_641_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__248, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__248_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__248);
v___x_642_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_642_, 0, v___x_641_);
lean_ctor_set(v___x_642_, 1, v___x_640_);
return v___x_642_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__250(void){
_start:
{
lean_object* v___x_643_; lean_object* v___x_644_; lean_object* v___x_645_; 
v___x_643_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__249, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__249_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__249);
v___x_644_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__44, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__44_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__44);
v___x_645_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_645_, 0, v___x_644_);
lean_ctor_set(v___x_645_, 1, v___x_643_);
return v___x_645_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__251(void){
_start:
{
lean_object* v___x_646_; lean_object* v___x_647_; 
v___x_646_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__40, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__40_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__40);
v___x_647_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_647_, 0, v___x_646_);
return v___x_647_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__252(void){
_start:
{
lean_object* v___x_648_; lean_object* v___x_649_; 
v___x_648_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__49, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__49_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__49);
v___x_649_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_649_, 0, v___x_648_);
lean_ctor_set(v___x_649_, 1, v___x_648_);
return v___x_649_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__253(void){
_start:
{
lean_object* v___x_650_; lean_object* v___x_651_; 
v___x_650_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__252, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__252_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__252);
v___x_651_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_651_, 0, v___x_650_);
return v___x_651_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__254(void){
_start:
{
lean_object* v___x_652_; lean_object* v___x_653_; lean_object* v___x_654_; 
v___x_652_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__253, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__253_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__253);
v___x_653_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__251, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__251_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__251);
v___x_654_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_654_, 0, v___x_653_);
lean_ctor_set(v___x_654_, 1, v___x_652_);
return v___x_654_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__255(void){
_start:
{
lean_object* v___x_655_; lean_object* v___x_656_; lean_object* v___x_657_; 
v___x_655_ = lean_box(6);
v___x_656_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__254, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__254_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__254);
v___x_657_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_657_, 0, v___x_656_);
lean_ctor_set(v___x_657_, 1, v___x_655_);
return v___x_657_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__257(void){
_start:
{
lean_object* v___x_660_; lean_object* v___x_661_; lean_object* v___x_662_; 
v___x_660_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__256));
v___x_661_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__255, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__255_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__255);
v___x_662_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_662_, 0, v___x_661_);
lean_ctor_set(v___x_662_, 1, v___x_660_);
return v___x_662_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__258(void){
_start:
{
lean_object* v___x_663_; lean_object* v___x_664_; lean_object* v___x_665_; 
v___x_663_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__84));
v___x_664_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__257, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__257_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__257);
v___x_665_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_665_, 0, v___x_664_);
lean_ctor_set(v___x_665_, 1, v___x_663_);
return v___x_665_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__259(void){
_start:
{
lean_object* v___x_666_; lean_object* v___x_667_; lean_object* v___x_668_; 
v___x_666_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__88));
v___x_667_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__258, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__258_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__258);
v___x_668_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_668_, 0, v___x_667_);
lean_ctor_set(v___x_668_, 1, v___x_666_);
return v___x_668_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__260(void){
_start:
{
lean_object* v___x_669_; lean_object* v___x_670_; lean_object* v___x_671_; 
v___x_669_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__133));
v___x_670_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__259, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__259_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__259);
v___x_671_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_671_, 0, v___x_670_);
lean_ctor_set(v___x_671_, 1, v___x_669_);
return v___x_671_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__261(void){
_start:
{
lean_object* v___x_672_; lean_object* v___x_673_; lean_object* v___x_674_; 
v___x_672_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__260, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__260_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__260);
v___x_673_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__250, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__250_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__250);
v___x_674_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_674_, 0, v___x_673_);
lean_ctor_set(v___x_674_, 1, v___x_672_);
return v___x_674_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__262(void){
_start:
{
lean_object* v___x_675_; lean_object* v___x_676_; 
v___x_675_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__261, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__261_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__261);
v___x_676_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_676_, 0, v___x_675_);
return v___x_676_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__263(void){
_start:
{
lean_object* v___x_677_; lean_object* v___x_678_; lean_object* v___x_679_; 
v___x_677_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__49, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__49_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__49);
v___x_678_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__262, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__262_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__262);
v___x_679_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_679_, 0, v___x_678_);
lean_ctor_set(v___x_679_, 1, v___x_677_);
return v___x_679_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__264(void){
_start:
{
lean_object* v___x_680_; lean_object* v___x_681_; lean_object* v___x_682_; 
v___x_680_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__95));
v___x_681_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__263, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__263_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__263);
v___x_682_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_682_, 0, v___x_681_);
lean_ctor_set(v___x_682_, 1, v___x_680_);
return v___x_682_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__265(void){
_start:
{
lean_object* v___x_683_; lean_object* v___x_684_; lean_object* v___x_685_; 
v___x_683_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__47));
v___x_684_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__264, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__264_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__264);
v___x_685_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_685_, 0, v___x_684_);
lean_ctor_set(v___x_685_, 1, v___x_683_);
return v___x_685_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__266(void){
_start:
{
lean_object* v___x_686_; lean_object* v___x_687_; lean_object* v___x_688_; 
v___x_686_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__98));
v___x_687_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__265, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__265_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__265);
v___x_688_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_688_, 0, v___x_687_);
lean_ctor_set(v___x_688_, 1, v___x_686_);
return v___x_688_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__268(void){
_start:
{
lean_object* v___x_691_; lean_object* v___x_692_; lean_object* v___x_693_; 
v___x_691_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__267));
v___x_692_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__266, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__266_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__266);
v___x_693_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_693_, 0, v___x_692_);
lean_ctor_set(v___x_693_, 1, v___x_691_);
return v___x_693_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__269(void){
_start:
{
lean_object* v___x_694_; lean_object* v___x_695_; lean_object* v___x_696_; 
v___x_694_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__87));
v___x_695_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__268, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__268_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__268);
v___x_696_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_696_, 0, v___x_695_);
lean_ctor_set(v___x_696_, 1, v___x_694_);
return v___x_696_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__270(void){
_start:
{
lean_object* v___x_697_; lean_object* v___x_698_; lean_object* v___x_699_; 
v___x_697_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__38));
v___x_698_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__269, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__269_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__269);
v___x_699_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_699_, 0, v___x_698_);
lean_ctor_set(v___x_699_, 1, v___x_697_);
return v___x_699_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__271(void){
_start:
{
lean_object* v___x_700_; lean_object* v___x_701_; 
v___x_700_ = lean_unsigned_to_nat(150381u);
v___x_701_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_700_);
return v___x_701_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__272(void){
_start:
{
lean_object* v___x_702_; 
v___x_702_ = lean_cstr_to_nat("100000000000000000000");
return v___x_702_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__273(void){
_start:
{
lean_object* v___x_703_; lean_object* v___x_704_; 
v___x_703_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__272, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__272_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__272);
v___x_704_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_703_);
return v___x_704_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__274(void){
_start:
{
lean_object* v___x_705_; lean_object* v___x_706_; lean_object* v___x_707_; 
v___x_705_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__273, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__273_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__273);
v___x_706_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__271, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__271_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__271);
v___x_707_ = l_Rat_div(v___x_706_, v___x_705_);
return v___x_707_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__275(void){
_start:
{
lean_object* v___x_708_; lean_object* v___x_709_; 
v___x_708_ = lean_cstr_to_nat("1093690000000");
v___x_709_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_708_);
return v___x_709_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__276(void){
_start:
{
lean_object* v___x_710_; lean_object* v___x_711_; lean_object* v___x_712_; 
v___x_710_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__275, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__275_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__275);
v___x_711_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__274, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__274_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__274);
v___x_712_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_712_, 0, v___x_711_);
lean_ctor_set(v___x_712_, 1, v___x_710_);
return v___x_712_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__277(void){
_start:
{
lean_object* v___x_713_; lean_object* v___x_714_; lean_object* v___x_715_; lean_object* v___x_716_; 
v___x_713_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__276, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__276_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__276);
v___x_714_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__270, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__270_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__270);
v___x_715_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__244));
v___x_716_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_716_, 0, v___x_715_);
lean_ctor_set(v___x_716_, 1, v___x_714_);
lean_ctor_set(v___x_716_, 2, v___x_713_);
return v___x_716_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__279(void){
_start:
{
lean_object* v___x_718_; lean_object* v___x_719_; lean_object* v___x_720_; 
v___x_718_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__82, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__82_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__82);
v___x_719_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__251, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__251_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__251);
v___x_720_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_720_, 0, v___x_719_);
lean_ctor_set(v___x_720_, 1, v___x_718_);
return v___x_720_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__280(void){
_start:
{
lean_object* v___x_721_; lean_object* v___x_722_; lean_object* v___x_723_; 
v___x_721_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__46));
v___x_722_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__279, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__279_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__279);
v___x_723_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_723_, 0, v___x_722_);
lean_ctor_set(v___x_723_, 1, v___x_721_);
return v___x_723_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__281(void){
_start:
{
lean_object* v___x_724_; lean_object* v___x_725_; lean_object* v___x_726_; 
v___x_724_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__68));
v___x_725_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__280, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__280_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__280);
v___x_726_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_726_, 0, v___x_725_);
lean_ctor_set(v___x_726_, 1, v___x_724_);
return v___x_726_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__282(void){
_start:
{
lean_object* v___x_727_; lean_object* v___x_728_; lean_object* v___x_729_; 
v___x_727_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__281, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__281_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__281);
v___x_728_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__251, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__251_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__251);
v___x_729_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_729_, 0, v___x_728_);
lean_ctor_set(v___x_729_, 1, v___x_727_);
return v___x_729_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__283(void){
_start:
{
lean_object* v___x_730_; lean_object* v___x_731_; 
v___x_730_ = lean_unsigned_to_nat(16u);
v___x_731_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_730_);
return v___x_731_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__284(void){
_start:
{
lean_object* v___x_732_; lean_object* v___x_733_; lean_object* v___x_734_; 
v___x_732_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__283, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__283_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__283);
v___x_733_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__14);
v___x_734_ = l_Rat_div(v___x_733_, v___x_732_);
return v___x_734_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__285(void){
_start:
{
lean_object* v___x_735_; lean_object* v___x_736_; 
v___x_735_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__284, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__284_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__284);
v___x_736_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_736_, 0, v___x_735_);
return v___x_736_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__286(void){
_start:
{
lean_object* v___x_737_; lean_object* v___x_738_; lean_object* v___x_739_; 
v___x_737_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__253, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__253_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__253);
v___x_738_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__285, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__285_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__285);
v___x_739_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_739_, 0, v___x_738_);
lean_ctor_set(v___x_739_, 1, v___x_737_);
return v___x_739_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__287(void){
_start:
{
lean_object* v___x_740_; lean_object* v___x_741_; lean_object* v___x_742_; 
v___x_740_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__256));
v___x_741_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__286, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__286_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__286);
v___x_742_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_742_, 0, v___x_741_);
lean_ctor_set(v___x_742_, 1, v___x_740_);
return v___x_742_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__288(void){
_start:
{
lean_object* v___x_743_; lean_object* v___x_744_; lean_object* v___x_745_; 
v___x_743_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__84));
v___x_744_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__287, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__287_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__287);
v___x_745_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_745_, 0, v___x_744_);
lean_ctor_set(v___x_745_, 1, v___x_743_);
return v___x_745_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__289(void){
_start:
{
lean_object* v___x_746_; lean_object* v___x_747_; lean_object* v___x_748_; 
v___x_746_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__288, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__288_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__288);
v___x_747_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__282, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__282_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__282);
v___x_748_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_748_, 0, v___x_747_);
lean_ctor_set(v___x_748_, 1, v___x_746_);
return v___x_748_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__290(void){
_start:
{
lean_object* v___x_749_; lean_object* v___x_750_; 
v___x_749_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__289, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__289_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__289);
v___x_750_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_750_, 0, v___x_749_);
return v___x_750_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__291(void){
_start:
{
lean_object* v___x_751_; lean_object* v___x_752_; lean_object* v___x_753_; 
v___x_751_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__49, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__49_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__49);
v___x_752_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__290, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__290_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__290);
v___x_753_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_753_, 0, v___x_752_);
lean_ctor_set(v___x_753_, 1, v___x_751_);
return v___x_753_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__292(void){
_start:
{
lean_object* v___x_754_; lean_object* v___x_755_; lean_object* v___x_756_; 
v___x_754_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__47));
v___x_755_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__291, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__291_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__291);
v___x_756_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_756_, 0, v___x_755_);
lean_ctor_set(v___x_756_, 1, v___x_754_);
return v___x_756_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__293(void){
_start:
{
lean_object* v___x_757_; lean_object* v___x_758_; lean_object* v___x_759_; 
v___x_757_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__98));
v___x_758_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__292, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__292_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__292);
v___x_759_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_759_, 0, v___x_758_);
lean_ctor_set(v___x_759_, 1, v___x_757_);
return v___x_759_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__294(void){
_start:
{
lean_object* v___x_760_; lean_object* v___x_761_; 
v___x_760_ = lean_unsigned_to_nat(38097u);
v___x_761_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_760_);
return v___x_761_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__295(void){
_start:
{
lean_object* v___x_762_; lean_object* v___x_763_; 
v___x_762_ = lean_cstr_to_nat("125000000000000000");
v___x_763_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_762_);
return v___x_763_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__296(void){
_start:
{
lean_object* v___x_764_; lean_object* v___x_765_; lean_object* v___x_766_; 
v___x_764_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__295, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__295_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__295);
v___x_765_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__294, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__294_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__294);
v___x_766_ = l_Rat_div(v___x_765_, v___x_764_);
return v___x_766_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__297(void){
_start:
{
lean_object* v___x_767_; lean_object* v___x_768_; 
v___x_767_ = lean_unsigned_to_nat(199997u);
v___x_768_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_767_);
return v___x_768_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__298(void){
_start:
{
lean_object* v___x_769_; lean_object* v___x_770_; lean_object* v___x_771_; 
v___x_769_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__104, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__104_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__104);
v___x_770_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__297, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__297_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__297);
v___x_771_ = l_Rat_div(v___x_770_, v___x_769_);
return v___x_771_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__299(void){
_start:
{
lean_object* v___x_772_; lean_object* v___x_773_; lean_object* v___x_774_; 
v___x_772_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__298, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__298_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__298);
v___x_773_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__296, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__296_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__296);
v___x_774_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_774_, 0, v___x_773_);
lean_ctor_set(v___x_774_, 1, v___x_772_);
return v___x_774_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__300(void){
_start:
{
lean_object* v___x_775_; lean_object* v___x_776_; lean_object* v___x_777_; lean_object* v___x_778_; 
v___x_775_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__299, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__299_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__299);
v___x_776_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__293, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__293_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__293);
v___x_777_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__278));
v___x_778_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_778_, 0, v___x_777_);
lean_ctor_set(v___x_778_, 1, v___x_776_);
lean_ctor_set(v___x_778_, 2, v___x_775_);
return v___x_778_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__301(void){
_start:
{
lean_object* v___x_779_; lean_object* v___x_780_; lean_object* v___x_781_; 
v___x_779_ = lean_box(0);
v___x_780_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__300, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__300_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__300);
v___x_781_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_781_, 0, v___x_780_);
lean_ctor_set(v___x_781_, 1, v___x_779_);
return v___x_781_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__302(void){
_start:
{
lean_object* v___x_782_; lean_object* v___x_783_; lean_object* v___x_784_; 
v___x_782_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__301, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__301_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__301);
v___x_783_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__277, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__277_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__277);
v___x_784_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_784_, 0, v___x_783_);
lean_ctor_set(v___x_784_, 1, v___x_782_);
return v___x_784_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__303(void){
_start:
{
lean_object* v___x_785_; lean_object* v___x_786_; lean_object* v___x_787_; 
v___x_785_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__302, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__302_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__302);
v___x_786_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__243, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__243_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__243);
v___x_787_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_787_, 0, v___x_786_);
lean_ctor_set(v___x_787_, 1, v___x_785_);
return v___x_787_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__304(void){
_start:
{
lean_object* v___x_788_; lean_object* v___x_789_; lean_object* v___x_790_; 
v___x_788_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__303, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__303_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__303);
v___x_789_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__228, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__228_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__228);
v___x_790_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_790_, 0, v___x_789_);
lean_ctor_set(v___x_790_, 1, v___x_788_);
return v___x_790_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__305(void){
_start:
{
lean_object* v___x_791_; lean_object* v___x_792_; lean_object* v___x_793_; 
v___x_791_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__304, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__304_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__304);
v___x_792_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__174, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__174_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__174);
v___x_793_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_793_, 0, v___x_792_);
lean_ctor_set(v___x_793_, 1, v___x_791_);
return v___x_793_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__306(void){
_start:
{
lean_object* v___x_794_; lean_object* v___x_795_; lean_object* v___x_796_; 
v___x_794_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__305, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__305_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__305);
v___x_795_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__148, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__148_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__148);
v___x_796_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_796_, 0, v___x_795_);
lean_ctor_set(v___x_796_, 1, v___x_794_);
return v___x_796_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__307(void){
_start:
{
lean_object* v___x_797_; lean_object* v___x_798_; lean_object* v___x_799_; 
v___x_797_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__306, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__306_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__306);
v___x_798_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__118, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__118_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__118);
v___x_799_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_799_, 0, v___x_798_);
lean_ctor_set(v___x_799_, 1, v___x_797_);
return v___x_799_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__308(void){
_start:
{
lean_object* v___x_800_; lean_object* v___x_801_; lean_object* v___x_802_; 
v___x_800_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__307, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__307_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__307);
v___x_801_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__109, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__109_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__109);
v___x_802_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_802_, 0, v___x_801_);
lean_ctor_set(v___x_802_, 1, v___x_800_);
return v___x_802_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__309(void){
_start:
{
lean_object* v___x_803_; lean_object* v___x_804_; lean_object* v___x_805_; 
v___x_803_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__308, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__308_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__308);
v___x_804_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__107, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__107_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__107);
v___x_805_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_805_, 0, v___x_804_);
lean_ctor_set(v___x_805_, 1, v___x_803_);
return v___x_805_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__310(void){
_start:
{
lean_object* v___x_806_; lean_object* v___x_807_; lean_object* v___x_808_; 
v___x_806_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__309, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__309_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__309);
v___x_807_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__42, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__42_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__42);
v___x_808_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_808_, 0, v___x_807_);
lean_ctor_set(v___x_808_, 1, v___x_806_);
return v___x_808_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__311(void){
_start:
{
lean_object* v___x_809_; lean_object* v___x_810_; lean_object* v___x_811_; lean_object* v___x_812_; 
v___x_809_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__310, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__310_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__310);
v___x_810_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__35, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__35_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__35);
v___x_811_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__13));
v___x_812_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_812_, 0, v___x_811_);
lean_ctor_set(v___x_812_, 1, v___x_810_);
lean_ctor_set(v___x_812_, 2, v___x_809_);
return v___x_812_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate(void){
_start:
{
lean_object* v___x_813_; 
v___x_813_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__311, &lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__311_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate___closed__311);
return v___x_813_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Coefficients_Check(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Coefficients_MlpAdam(uint8_t builtin) {
lean_object * res;
if (_G_initialized) return lean_io_result_mk_ok(lean_box(0));
_G_initialized = true;
lean_initialize();
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Coefficients_Check(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate = _init_lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Coefficients_MlpAdam_certificate);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
