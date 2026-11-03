// Lean compiler output
// Module: TensorEngine.Proofs.Coefficients.MlpSgd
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
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "std[W_in]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "classes[out]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "eta"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "size[hidden]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "std[W_h1]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__4_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "std[W_out]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__5_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__4_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__6_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__7_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__7_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__8_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__8_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__9_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__9_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__10_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__10_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__11_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__12;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__13;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__14;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__15;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__16;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__17;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__18_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__18;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__19_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__19;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__20;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__21_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__21;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__22_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__22;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__23_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__23;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__24_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__24;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__25_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__25;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__26_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__26;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__27_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__27;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__28_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__28;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 37, .m_capacity = 37, .m_length = 36, .m_data = "sigma[W_in]: ms(W_in) at init, exact"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__29 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__29_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__30_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__30 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__30_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__31_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__30_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__30_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__31 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__31_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__32_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__32;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__33_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__33;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__34_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__34;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__35_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__35;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 55, .m_capacity = 55, .m_length = 54, .m_data = "mu[W_in]: ms(change of W_in = k dW x) at step 1, exact"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__36 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__36_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__37_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__37;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__38_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__38;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__39_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__39 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__39_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__40_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__39_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__40 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__40_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__41_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 4}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__40_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__41 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__41_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__42_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__42;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__43_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__43;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__44_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(2) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__44 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__44_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__45_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__44_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__44_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__45 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__45_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__46_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__46;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__47_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(3) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__47 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__47_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__48_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__47_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__48 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__48_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__49_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__49;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__50_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(4) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__50 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__50_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__51_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__50_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__50_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__51 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__51_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__52_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__52;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__53_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(5) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__53 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__53_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__54_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__53_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__53_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__54 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__54_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__55_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__55;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__56_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__56;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__57_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__57;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__58_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__58;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__59_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__59;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__60_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__60;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__61_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__61;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__62_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__62;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__63_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__63;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__64_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__64;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__65_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 53, .m_capacity = 53, .m_length = 52, .m_data = "mu[b_in]: ms(change of b_in = k db) at step 1, exact"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__65 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__65_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__66_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__66;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__67_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 37, .m_capacity = 37, .m_length = 36, .m_data = "sigma[W_h1]: ms(W_h1) at init, exact"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__67 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__67_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__68_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__68;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__69_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__69;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__70_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__70;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__71_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__71;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__72_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__72;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__73_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__73;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__74_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__74;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__75_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__75;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__76_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 55, .m_capacity = 55, .m_length = 54, .m_data = "mu[W_h1]: ms(change of W_h1 = k dW x) at step 1, exact"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__76 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__76_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__77_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__77;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__78_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__78;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__79_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__79;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__80_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__80;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__81_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__81;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__82_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__31_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__30_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__82 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__82_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__83_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__82_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__30_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__83 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__83_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__84_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__84;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__85_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__85;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__86_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__86;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__87_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__87;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__88_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__88;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__89_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__89;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__90_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__90;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__91_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__91;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__92_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 53, .m_capacity = 53, .m_length = 52, .m_data = "mu[b_h1]: ms(change of b_h1 = k db) at step 1, exact"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__92 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__92_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__93_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__93;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__94_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__94;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__95_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__95;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__96_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__96;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__97_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__97;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__98_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__98;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__99_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__99;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__100_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__100;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__101_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__101;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__102_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__102;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__103_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__103;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__104_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__104;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__105_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 103, .m_capacity = 103, .m_length = 102, .m_data = "sigma[W_out]: ms(change of W_out = W (F(s + k ds) - F(s)) through the update of b_h1) at step 1, exact"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__105 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__105_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__106_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__106;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__107_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__107;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__108_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__108;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__109_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__109;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__110_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__110;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__111_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__111;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__112_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__112;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__113_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__113;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__114_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__114;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__115_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__115;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__116_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__116;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__117_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__117;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__118_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__118;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__119_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__119;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__120_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__44_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__120 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__120_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__121_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__121;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__122_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__122;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__123_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__123;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__124_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__124;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__125_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__125;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__126_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__126;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__127_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__127;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__128_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__53_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__128 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__128_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__129_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__129;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__130_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__130;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__131_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__131;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__132_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__132;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__133_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__133;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__134_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__134;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__135_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__135;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__136_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__136;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__137_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__137;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__138_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__138;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__139_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)(((size_t)(6) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__139 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__139_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__140_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__140;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__141_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__141;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__142_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__142;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__143_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__143;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__144_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__144;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__145_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__145;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__146_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__54_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__53_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__146 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__146_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__147_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__146_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__53_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__147 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__147_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__148_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__148;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__149_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__149;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__150_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__150;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__151_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__151;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__152_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__152;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__153_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__153;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__154_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__154;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__155_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__155;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__156_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__156;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__157_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 57, .m_capacity = 57, .m_length = 56, .m_data = "mu[W_out]: ms(change of W_out = k dW x) at step 1, exact"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__157 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__157_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__158_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__158;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__159_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__159;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__160_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__160;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__161_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__161;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__162_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__162;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__163_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__163;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__164_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__47_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__47_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__164 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__164_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__165_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__165;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__166_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__51_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__50_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__166 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__166_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__167_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__166_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__50_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__167 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__167_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__168_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__168;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__169_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__169;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__170_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__170;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__171_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__171;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__172_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__172;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__173_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__173;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__174_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__174;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__175_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__175;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__176_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__176;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__177_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 55, .m_capacity = 55, .m_length = 54, .m_data = "mu[b_out]: ms(change of b_out = k db) at step 1, exact"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__177 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__177_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__178_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__178;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__179_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__179;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__180_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__180;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__181_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__181;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__182_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__182;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__183_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__183;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__184_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__184;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__185_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__185;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__186_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__186;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__187_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__187;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__188_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__188;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__189_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__189;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__190_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__190;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__191_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__191;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__192_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__192;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__193_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__193;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__194_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__194;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__195_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__195;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__196_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__196;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__197_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__197;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate;
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__12(void){
_start:
{
lean_object* v___x_25_; lean_object* v___x_26_; 
v___x_25_ = lean_unsigned_to_nat(1u);
v___x_26_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_25_);
return v___x_26_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__13(void){
_start:
{
lean_object* v___x_27_; lean_object* v___x_28_; 
v___x_27_ = lean_unsigned_to_nat(2u);
v___x_28_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_27_);
return v___x_28_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__14(void){
_start:
{
lean_object* v___x_29_; lean_object* v___x_30_; lean_object* v___x_31_; 
v___x_29_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__13, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__13_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__13);
v___x_30_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__12, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__12_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__12);
v___x_31_ = l_Rat_div(v___x_30_, v___x_29_);
return v___x_31_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__15(void){
_start:
{
lean_object* v___x_32_; lean_object* v___x_33_; lean_object* v___x_34_; 
v___x_32_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__13, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__13_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__13);
v___x_33_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__14, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__14_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__14);
v___x_34_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_34_, 0, v___x_33_);
lean_ctor_set(v___x_34_, 1, v___x_32_);
return v___x_34_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__16(void){
_start:
{
lean_object* v___x_35_; lean_object* v___x_36_; 
v___x_35_ = lean_unsigned_to_nat(65536u);
v___x_36_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_35_);
return v___x_36_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__17(void){
_start:
{
lean_object* v___x_37_; lean_object* v___x_38_; lean_object* v___x_39_; 
v___x_37_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__16, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__16_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__16);
v___x_38_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__13, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__13_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__13);
v___x_39_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_39_, 0, v___x_38_);
lean_ctor_set(v___x_39_, 1, v___x_37_);
return v___x_39_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__18(void){
_start:
{
lean_object* v___x_40_; lean_object* v___x_41_; 
v___x_40_ = lean_unsigned_to_nat(10000u);
v___x_41_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_40_);
return v___x_41_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__19(void){
_start:
{
lean_object* v___x_42_; lean_object* v___x_43_; lean_object* v___x_44_; 
v___x_42_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__18, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__18_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__18);
v___x_43_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__12, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__12_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__12);
v___x_44_ = l_Rat_div(v___x_43_, v___x_42_);
return v___x_44_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__20(void){
_start:
{
lean_object* v___x_45_; lean_object* v___x_46_; 
v___x_45_ = lean_unsigned_to_nat(10u);
v___x_46_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_45_);
return v___x_46_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__21(void){
_start:
{
lean_object* v___x_47_; lean_object* v___x_48_; lean_object* v___x_49_; 
v___x_47_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__20, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__20_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__20);
v___x_48_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__19, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__19_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__19);
v___x_49_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_49_, 0, v___x_48_);
lean_ctor_set(v___x_49_, 1, v___x_47_);
return v___x_49_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__22(void){
_start:
{
lean_object* v___x_50_; lean_object* v___x_51_; lean_object* v___x_52_; 
v___x_50_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__16, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__16_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__16);
v___x_51_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__12, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__12_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__12);
v___x_52_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_52_, 0, v___x_51_);
lean_ctor_set(v___x_52_, 1, v___x_50_);
return v___x_52_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__23(void){
_start:
{
lean_object* v___x_53_; lean_object* v___x_54_; lean_object* v___x_55_; 
v___x_53_ = lean_box(0);
v___x_54_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__15, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__15_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__15);
v___x_55_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_55_, 0, v___x_54_);
lean_ctor_set(v___x_55_, 1, v___x_53_);
return v___x_55_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__24(void){
_start:
{
lean_object* v___x_56_; lean_object* v___x_57_; lean_object* v___x_58_; 
v___x_56_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__23, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__23_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__23);
v___x_57_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__15, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__15_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__15);
v___x_58_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_58_, 0, v___x_57_);
lean_ctor_set(v___x_58_, 1, v___x_56_);
return v___x_58_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__25(void){
_start:
{
lean_object* v___x_59_; lean_object* v___x_60_; lean_object* v___x_61_; 
v___x_59_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__24, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__24_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__24);
v___x_60_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__22, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__22_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__22);
v___x_61_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_61_, 0, v___x_60_);
lean_ctor_set(v___x_61_, 1, v___x_59_);
return v___x_61_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__26(void){
_start:
{
lean_object* v___x_62_; lean_object* v___x_63_; lean_object* v___x_64_; 
v___x_62_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__25, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__25_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__25);
v___x_63_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__21, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__21_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__21);
v___x_64_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_64_, 0, v___x_63_);
lean_ctor_set(v___x_64_, 1, v___x_62_);
return v___x_64_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__27(void){
_start:
{
lean_object* v___x_65_; lean_object* v___x_66_; lean_object* v___x_67_; 
v___x_65_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__26, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__26_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__26);
v___x_66_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__17, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__17_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__17);
v___x_67_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_67_, 0, v___x_66_);
lean_ctor_set(v___x_67_, 1, v___x_65_);
return v___x_67_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__28(void){
_start:
{
lean_object* v___x_68_; lean_object* v___x_69_; lean_object* v___x_70_; 
v___x_68_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__27, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__27_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__27);
v___x_69_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__15, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__15_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__15);
v___x_70_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_70_, 0, v___x_69_);
lean_ctor_set(v___x_70_, 1, v___x_68_);
return v___x_70_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__32(void){
_start:
{
lean_object* v___x_76_; lean_object* v___x_77_; 
v___x_76_ = lean_unsigned_to_nat(4u);
v___x_77_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_76_);
return v___x_77_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__33(void){
_start:
{
lean_object* v___x_78_; lean_object* v___x_79_; lean_object* v___x_80_; 
v___x_78_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__32, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__32_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__32);
v___x_79_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__12, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__12_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__12);
v___x_80_ = l_Rat_div(v___x_79_, v___x_78_);
return v___x_80_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__34(void){
_start:
{
lean_object* v___x_81_; lean_object* v___x_82_; lean_object* v___x_83_; 
v___x_81_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__32, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__32_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__32);
v___x_82_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__33, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__33_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__33);
v___x_83_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_83_, 0, v___x_82_);
lean_ctor_set(v___x_83_, 1, v___x_81_);
return v___x_83_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__35(void){
_start:
{
lean_object* v___x_84_; lean_object* v___x_85_; lean_object* v___x_86_; lean_object* v___x_87_; 
v___x_84_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__34, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__34_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__34);
v___x_85_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__31));
v___x_86_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__29));
v___x_87_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_87_, 0, v___x_86_);
lean_ctor_set(v___x_87_, 1, v___x_85_);
lean_ctor_set(v___x_87_, 2, v___x_84_);
return v___x_87_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__37(void){
_start:
{
lean_object* v___x_89_; lean_object* v___x_90_; 
v___x_89_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__33, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__33_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__33);
v___x_90_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_90_, 0, v___x_89_);
return v___x_90_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__38(void){
_start:
{
lean_object* v___x_91_; lean_object* v___x_92_; 
v___x_91_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__12, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__12_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__12);
v___x_92_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_92_, 0, v___x_91_);
return v___x_92_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__42(void){
_start:
{
lean_object* v___x_99_; lean_object* v___x_100_; lean_object* v___x_101_; 
v___x_99_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__41));
v___x_100_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__38, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__38_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__38);
v___x_101_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_101_, 0, v___x_100_);
lean_ctor_set(v___x_101_, 1, v___x_99_);
return v___x_101_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__43(void){
_start:
{
lean_object* v___x_102_; lean_object* v___x_103_; lean_object* v___x_104_; 
v___x_102_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__42, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__42_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__42);
v___x_103_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__37, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__37_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__37);
v___x_104_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_104_, 0, v___x_103_);
lean_ctor_set(v___x_104_, 1, v___x_102_);
return v___x_104_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__46(void){
_start:
{
lean_object* v___x_109_; lean_object* v___x_110_; lean_object* v___x_111_; 
v___x_109_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__45));
v___x_110_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__43, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__43_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__43);
v___x_111_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_111_, 0, v___x_110_);
lean_ctor_set(v___x_111_, 1, v___x_109_);
return v___x_111_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__49(void){
_start:
{
lean_object* v___x_116_; lean_object* v___x_117_; lean_object* v___x_118_; 
v___x_116_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__48));
v___x_117_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__46, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__46_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__46);
v___x_118_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_118_, 0, v___x_117_);
lean_ctor_set(v___x_118_, 1, v___x_116_);
return v___x_118_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__52(void){
_start:
{
lean_object* v___x_123_; lean_object* v___x_124_; lean_object* v___x_125_; 
v___x_123_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__51));
v___x_124_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__49, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__49_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__49);
v___x_125_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_125_, 0, v___x_124_);
lean_ctor_set(v___x_125_, 1, v___x_123_);
return v___x_125_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__55(void){
_start:
{
lean_object* v___x_130_; lean_object* v___x_131_; lean_object* v___x_132_; 
v___x_130_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__54));
v___x_131_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__52, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__52_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__52);
v___x_132_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_132_, 0, v___x_131_);
lean_ctor_set(v___x_132_, 1, v___x_130_);
return v___x_132_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__56(void){
_start:
{
lean_object* v___x_133_; lean_object* v___x_134_; 
v___x_133_ = lean_unsigned_to_nat(119209u);
v___x_134_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_133_);
return v___x_134_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__57(void){
_start:
{
lean_object* v___x_135_; 
v___x_135_ = lean_cstr_to_nat("100000000000000000000");
return v___x_135_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__58(void){
_start:
{
lean_object* v___x_136_; lean_object* v___x_137_; 
v___x_136_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__57, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__57_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__57);
v___x_137_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_136_);
return v___x_137_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__59(void){
_start:
{
lean_object* v___x_138_; lean_object* v___x_139_; lean_object* v___x_140_; 
v___x_138_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__58, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__58_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__58);
v___x_139_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__56, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__56_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__56);
v___x_140_ = l_Rat_div(v___x_139_, v___x_138_);
return v___x_140_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__60(void){
_start:
{
lean_object* v___x_141_; lean_object* v___x_142_; 
v___x_141_ = lean_unsigned_to_nat(199997u);
v___x_142_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_141_);
return v___x_142_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__61(void){
_start:
{
lean_object* v___x_143_; lean_object* v___x_144_; 
v___x_143_ = lean_unsigned_to_nat(500u);
v___x_144_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_143_);
return v___x_144_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__62(void){
_start:
{
lean_object* v___x_145_; lean_object* v___x_146_; lean_object* v___x_147_; 
v___x_145_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__61, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__61_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__61);
v___x_146_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__60, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__60_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__60);
v___x_147_ = l_Rat_div(v___x_146_, v___x_145_);
return v___x_147_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__63(void){
_start:
{
lean_object* v___x_148_; lean_object* v___x_149_; lean_object* v___x_150_; 
v___x_148_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__62, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__62_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__62);
v___x_149_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__59, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__59_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__59);
v___x_150_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_150_, 0, v___x_149_);
lean_ctor_set(v___x_150_, 1, v___x_148_);
return v___x_150_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__64(void){
_start:
{
lean_object* v___x_151_; lean_object* v___x_152_; lean_object* v___x_153_; lean_object* v___x_154_; 
v___x_151_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__63, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__63_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__63);
v___x_152_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__55, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__55_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__55);
v___x_153_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__36));
v___x_154_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_154_, 0, v___x_153_);
lean_ctor_set(v___x_154_, 1, v___x_152_);
lean_ctor_set(v___x_154_, 2, v___x_151_);
return v___x_154_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__66(void){
_start:
{
lean_object* v___x_156_; lean_object* v___x_157_; lean_object* v___x_158_; lean_object* v___x_159_; 
v___x_156_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__63, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__63_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__63);
v___x_157_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__55, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__55_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__55);
v___x_158_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__65));
v___x_159_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_159_, 0, v___x_158_);
lean_ctor_set(v___x_159_, 1, v___x_157_);
lean_ctor_set(v___x_159_, 2, v___x_156_);
return v___x_159_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__68(void){
_start:
{
lean_object* v___x_161_; lean_object* v___x_162_; 
v___x_161_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__14, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__14_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__14);
v___x_162_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_162_, 0, v___x_161_);
return v___x_162_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__69(void){
_start:
{
lean_object* v___x_163_; lean_object* v___x_164_; lean_object* v___x_165_; 
v___x_163_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__51));
v___x_164_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__68, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__68_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__68);
v___x_165_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_165_, 0, v___x_164_);
lean_ctor_set(v___x_165_, 1, v___x_163_);
return v___x_165_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__70(void){
_start:
{
lean_object* v___x_166_; lean_object* v___x_167_; lean_object* v___x_168_; 
v___x_166_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__31));
v___x_167_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__69, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__69_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__69);
v___x_168_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_168_, 0, v___x_167_);
lean_ctor_set(v___x_168_, 1, v___x_166_);
return v___x_168_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__71(void){
_start:
{
lean_object* v___x_169_; lean_object* v___x_170_; 
v___x_169_ = lean_unsigned_to_nat(32u);
v___x_170_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_169_);
return v___x_170_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__72(void){
_start:
{
lean_object* v___x_171_; lean_object* v___x_172_; lean_object* v___x_173_; 
v___x_171_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__71, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__71_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__71);
v___x_172_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__12, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__12_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__12);
v___x_173_ = l_Rat_div(v___x_172_, v___x_171_);
return v___x_173_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__73(void){
_start:
{
lean_object* v___x_174_; lean_object* v___x_175_; 
v___x_174_ = lean_unsigned_to_nat(8u);
v___x_175_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_174_);
return v___x_175_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__74(void){
_start:
{
lean_object* v___x_176_; lean_object* v___x_177_; lean_object* v___x_178_; 
v___x_176_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__73, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__73_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__73);
v___x_177_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__72, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__72_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__72);
v___x_178_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_178_, 0, v___x_177_);
lean_ctor_set(v___x_178_, 1, v___x_176_);
return v___x_178_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__75(void){
_start:
{
lean_object* v___x_179_; lean_object* v___x_180_; lean_object* v___x_181_; lean_object* v___x_182_; 
v___x_179_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__74, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__74_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__74);
v___x_180_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__70, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__70_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__70);
v___x_181_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__67));
v___x_182_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_182_, 0, v___x_181_);
lean_ctor_set(v___x_182_, 1, v___x_180_);
lean_ctor_set(v___x_182_, 2, v___x_179_);
return v___x_182_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__77(void){
_start:
{
lean_object* v___x_184_; lean_object* v___x_185_; lean_object* v___x_186_; 
v___x_184_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__73, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__73_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__73);
v___x_185_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__12, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__12_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__12);
v___x_186_ = l_Rat_div(v___x_185_, v___x_184_);
return v___x_186_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__78(void){
_start:
{
lean_object* v___x_187_; lean_object* v___x_188_; 
v___x_187_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__77, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__77_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__77);
v___x_188_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_188_, 0, v___x_187_);
return v___x_188_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__79(void){
_start:
{
lean_object* v___x_189_; lean_object* v___x_190_; lean_object* v___x_191_; 
v___x_189_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__42, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__42_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__42);
v___x_190_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__78, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__78_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__78);
v___x_191_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_191_, 0, v___x_190_);
lean_ctor_set(v___x_191_, 1, v___x_189_);
return v___x_191_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__80(void){
_start:
{
lean_object* v___x_192_; lean_object* v___x_193_; lean_object* v___x_194_; 
v___x_192_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__45));
v___x_193_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__79, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__79_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__79);
v___x_194_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_194_, 0, v___x_193_);
lean_ctor_set(v___x_194_, 1, v___x_192_);
return v___x_194_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__81(void){
_start:
{
lean_object* v___x_195_; lean_object* v___x_196_; lean_object* v___x_197_; 
v___x_195_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__47));
v___x_196_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__80, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__80_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__80);
v___x_197_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_197_, 0, v___x_196_);
lean_ctor_set(v___x_197_, 1, v___x_195_);
return v___x_197_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__84(void){
_start:
{
lean_object* v___x_204_; lean_object* v___x_205_; lean_object* v___x_206_; 
v___x_204_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__83));
v___x_205_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__81, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__81_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__81);
v___x_206_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_206_, 0, v___x_205_);
lean_ctor_set(v___x_206_, 1, v___x_204_);
return v___x_206_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__85(void){
_start:
{
lean_object* v___x_207_; lean_object* v___x_208_; lean_object* v___x_209_; 
v___x_207_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__54));
v___x_208_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__84, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__84_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__84);
v___x_209_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_209_, 0, v___x_208_);
lean_ctor_set(v___x_209_, 1, v___x_207_);
return v___x_209_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__86(void){
_start:
{
lean_object* v___x_210_; lean_object* v___x_211_; 
v___x_210_ = lean_unsigned_to_nat(488281u);
v___x_211_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_210_);
return v___x_211_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__87(void){
_start:
{
lean_object* v___x_212_; lean_object* v___x_213_; 
v___x_212_ = lean_cstr_to_nat("50000000000000000");
v___x_213_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_212_);
return v___x_213_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__88(void){
_start:
{
lean_object* v___x_214_; lean_object* v___x_215_; lean_object* v___x_216_; 
v___x_214_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__87, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__87_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__87);
v___x_215_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__86, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__86_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__86);
v___x_216_ = l_Rat_div(v___x_215_, v___x_214_);
return v___x_216_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__89(void){
_start:
{
lean_object* v___x_217_; lean_object* v___x_218_; 
v___x_217_ = lean_unsigned_to_nat(52428000u);
v___x_218_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_217_);
return v___x_218_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__90(void){
_start:
{
lean_object* v___x_219_; lean_object* v___x_220_; lean_object* v___x_221_; 
v___x_219_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__89, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__89_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__89);
v___x_220_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__88, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__88_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__88);
v___x_221_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_221_, 0, v___x_220_);
lean_ctor_set(v___x_221_, 1, v___x_219_);
return v___x_221_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__91(void){
_start:
{
lean_object* v___x_222_; lean_object* v___x_223_; lean_object* v___x_224_; lean_object* v___x_225_; 
v___x_222_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__90, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__90_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__90);
v___x_223_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__85, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__85_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__85);
v___x_224_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__76));
v___x_225_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_225_, 0, v___x_224_);
lean_ctor_set(v___x_225_, 1, v___x_223_);
lean_ctor_set(v___x_225_, 2, v___x_222_);
return v___x_225_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__93(void){
_start:
{
lean_object* v___x_227_; lean_object* v___x_228_; lean_object* v___x_229_; 
v___x_227_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__42, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__42_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__42);
v___x_228_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__68, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__68_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__68);
v___x_229_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_229_, 0, v___x_228_);
lean_ctor_set(v___x_229_, 1, v___x_227_);
return v___x_229_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__94(void){
_start:
{
lean_object* v___x_230_; lean_object* v___x_231_; lean_object* v___x_232_; 
v___x_230_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__45));
v___x_231_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__93, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__93_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__93);
v___x_232_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_232_, 0, v___x_231_);
lean_ctor_set(v___x_232_, 1, v___x_230_);
return v___x_232_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__95(void){
_start:
{
lean_object* v___x_233_; lean_object* v___x_234_; lean_object* v___x_235_; 
v___x_233_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__48));
v___x_234_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__94, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__94_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__94);
v___x_235_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_235_, 0, v___x_234_);
lean_ctor_set(v___x_235_, 1, v___x_233_);
return v___x_235_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__96(void){
_start:
{
lean_object* v___x_236_; lean_object* v___x_237_; lean_object* v___x_238_; 
v___x_236_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__54));
v___x_237_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__95, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__95_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__95);
v___x_238_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_238_, 0, v___x_237_);
lean_ctor_set(v___x_238_, 1, v___x_236_);
return v___x_238_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__97(void){
_start:
{
lean_object* v___x_239_; lean_object* v___x_240_; 
v___x_239_ = lean_unsigned_to_nat(476837u);
v___x_240_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_239_);
return v___x_240_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__98(void){
_start:
{
lean_object* v___x_241_; 
v___x_241_ = lean_cstr_to_nat("50000000000000000000");
return v___x_241_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__99(void){
_start:
{
lean_object* v___x_242_; lean_object* v___x_243_; 
v___x_242_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__98, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__98_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__98);
v___x_243_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_242_);
return v___x_243_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__100(void){
_start:
{
lean_object* v___x_244_; lean_object* v___x_245_; lean_object* v___x_246_; 
v___x_244_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__99, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__99_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__99);
v___x_245_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__97, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__97_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__97);
v___x_246_ = l_Rat_div(v___x_245_, v___x_244_);
return v___x_246_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__101(void){
_start:
{
lean_object* v___x_247_; lean_object* v___x_248_; 
v___x_247_ = lean_unsigned_to_nat(1000u);
v___x_248_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_247_);
return v___x_248_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__102(void){
_start:
{
lean_object* v___x_249_; lean_object* v___x_250_; lean_object* v___x_251_; 
v___x_249_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__101, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__101_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__101);
v___x_250_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__60, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__60_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__60);
v___x_251_ = l_Rat_div(v___x_250_, v___x_249_);
return v___x_251_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__103(void){
_start:
{
lean_object* v___x_252_; lean_object* v___x_253_; lean_object* v___x_254_; 
v___x_252_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__102, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__102_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__102);
v___x_253_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__100, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__100_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__100);
v___x_254_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_254_, 0, v___x_253_);
lean_ctor_set(v___x_254_, 1, v___x_252_);
return v___x_254_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__104(void){
_start:
{
lean_object* v___x_255_; lean_object* v___x_256_; lean_object* v___x_257_; lean_object* v___x_258_; 
v___x_255_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__103, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__103_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__103);
v___x_256_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__96, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__96_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__96);
v___x_257_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__92));
v___x_258_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_258_, 0, v___x_257_);
lean_ctor_set(v___x_258_, 1, v___x_256_);
lean_ctor_set(v___x_258_, 2, v___x_255_);
return v___x_258_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__106(void){
_start:
{
lean_object* v___x_260_; lean_object* v___x_261_; 
v___x_260_ = lean_unsigned_to_nat(707106781u);
v___x_261_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_260_);
return v___x_261_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__107(void){
_start:
{
lean_object* v___x_262_; lean_object* v___x_263_; 
v___x_262_ = lean_unsigned_to_nat(1000000000u);
v___x_263_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_262_);
return v___x_263_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__108(void){
_start:
{
lean_object* v___x_264_; lean_object* v___x_265_; lean_object* v___x_266_; 
v___x_264_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__107, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__107_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__107);
v___x_265_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__106, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__106_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__106);
v___x_266_ = l_Rat_div(v___x_265_, v___x_264_);
return v___x_266_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__109(void){
_start:
{
lean_object* v___x_267_; lean_object* v___x_268_; 
v___x_267_ = lean_unsigned_to_nat(999992371u);
v___x_268_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_267_);
return v___x_268_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__110(void){
_start:
{
lean_object* v___x_269_; lean_object* v___x_270_; lean_object* v___x_271_; 
v___x_269_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__107, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__107_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__107);
v___x_270_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__109, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__109_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__109);
v___x_271_ = l_Rat_div(v___x_270_, v___x_269_);
return v___x_271_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__111(void){
_start:
{
lean_object* v___x_272_; lean_object* v___x_273_; lean_object* v___x_274_; 
v___x_272_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__110, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__110_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__110);
v___x_273_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__108, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__108_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__108);
v___x_274_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_274_, 0, v___x_273_);
lean_ctor_set(v___x_274_, 1, v___x_272_);
return v___x_274_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__112(void){
_start:
{
lean_object* v___x_275_; lean_object* v___x_276_; lean_object* v___x_277_; lean_object* v___x_278_; 
v___x_275_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__111, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__111_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__111);
v___x_276_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__42, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__42_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__42);
v___x_277_ = lean_box(0);
v___x_278_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_278_, 0, v___x_277_);
lean_ctor_set(v___x_278_, 1, v___x_276_);
lean_ctor_set(v___x_278_, 2, v___x_275_);
return v___x_278_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__113(void){
_start:
{
lean_object* v___x_279_; lean_object* v___x_280_; 
v___x_279_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__112, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__112_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__112);
v___x_280_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_280_, 0, v___x_279_);
return v___x_280_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__114(void){
_start:
{
lean_object* v___x_281_; lean_object* v___x_282_; 
v___x_281_ = lean_unsigned_to_nat(353553391u);
v___x_282_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_281_);
return v___x_282_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__115(void){
_start:
{
lean_object* v___x_283_; lean_object* v___x_284_; 
v___x_283_ = lean_unsigned_to_nat(500000000u);
v___x_284_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_283_);
return v___x_284_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__116(void){
_start:
{
lean_object* v___x_285_; lean_object* v___x_286_; lean_object* v___x_287_; 
v___x_285_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__115, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__115_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__115);
v___x_286_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__114, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__114_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__114);
v___x_287_ = l_Rat_div(v___x_286_, v___x_285_);
return v___x_287_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__117(void){
_start:
{
lean_object* v___x_288_; lean_object* v___x_289_; lean_object* v___x_290_; 
v___x_288_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__116, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__116_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__116);
v___x_289_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__108, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__108_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__108);
v___x_290_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_290_, 0, v___x_289_);
lean_ctor_set(v___x_290_, 1, v___x_288_);
return v___x_290_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__118(void){
_start:
{
lean_object* v___x_291_; lean_object* v___x_292_; lean_object* v___x_293_; lean_object* v___x_294_; 
v___x_291_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__117, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__117_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__117);
v___x_292_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__68, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__68_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__68);
v___x_293_ = lean_box(0);
v___x_294_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_294_, 0, v___x_293_);
lean_ctor_set(v___x_294_, 1, v___x_292_);
lean_ctor_set(v___x_294_, 2, v___x_291_);
return v___x_294_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__119(void){
_start:
{
lean_object* v___x_295_; lean_object* v___x_296_; lean_object* v___x_297_; 
v___x_295_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__118, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__118_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__118);
v___x_296_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__113, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__113_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__113);
v___x_297_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_297_, 0, v___x_296_);
lean_ctor_set(v___x_297_, 1, v___x_295_);
return v___x_297_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__121(void){
_start:
{
lean_object* v___x_300_; lean_object* v___x_301_; lean_object* v___x_302_; 
v___x_300_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__120));
v___x_301_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__119, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__119_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__119);
v___x_302_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_302_, 0, v___x_301_);
lean_ctor_set(v___x_302_, 1, v___x_300_);
return v___x_302_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__122(void){
_start:
{
lean_object* v___x_303_; lean_object* v___x_304_; 
v___x_303_ = lean_unsigned_to_nat(256u);
v___x_304_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_303_);
return v___x_304_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__123(void){
_start:
{
lean_object* v___x_305_; lean_object* v___x_306_; lean_object* v___x_307_; 
v___x_305_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__122, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__122_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__122);
v___x_306_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__12, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__12_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__12);
v___x_307_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_307_, 0, v___x_306_);
lean_ctor_set(v___x_307_, 1, v___x_305_);
return v___x_307_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__124(void){
_start:
{
lean_object* v___x_308_; lean_object* v___x_309_; lean_object* v___x_310_; lean_object* v___x_311_; 
v___x_308_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__123, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__123_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__123);
v___x_309_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__47));
v___x_310_ = lean_box(0);
v___x_311_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_311_, 0, v___x_310_);
lean_ctor_set(v___x_311_, 1, v___x_309_);
lean_ctor_set(v___x_311_, 2, v___x_308_);
return v___x_311_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__125(void){
_start:
{
lean_object* v___x_312_; lean_object* v___x_313_; lean_object* v___x_314_; 
v___x_312_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__124, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__124_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__124);
v___x_313_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__121, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__121_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__121);
v___x_314_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_314_, 0, v___x_313_);
lean_ctor_set(v___x_314_, 1, v___x_312_);
return v___x_314_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__126(void){
_start:
{
lean_object* v___x_315_; lean_object* v___x_316_; lean_object* v___x_317_; 
v___x_315_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__50));
v___x_316_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__125, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__125_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__125);
v___x_317_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_317_, 0, v___x_316_);
lean_ctor_set(v___x_317_, 1, v___x_315_);
return v___x_317_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__127(void){
_start:
{
lean_object* v___x_318_; lean_object* v___x_319_; lean_object* v___x_320_; 
v___x_318_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__30));
v___x_319_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__126, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__126_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__126);
v___x_320_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_320_, 0, v___x_319_);
lean_ctor_set(v___x_320_, 1, v___x_318_);
return v___x_320_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__129(void){
_start:
{
lean_object* v___x_323_; lean_object* v___x_324_; lean_object* v___x_325_; 
v___x_323_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__128));
v___x_324_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__127, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__127_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__127);
v___x_325_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_325_, 0, v___x_324_);
lean_ctor_set(v___x_325_, 1, v___x_323_);
return v___x_325_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__130(void){
_start:
{
lean_object* v___x_326_; lean_object* v___x_327_; 
v___x_326_ = lean_unsigned_to_nat(883821u);
v___x_327_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_326_);
return v___x_327_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__131(void){
_start:
{
lean_object* v___x_328_; lean_object* v___x_329_; 
v___x_328_ = lean_unsigned_to_nat(100000000u);
v___x_329_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_328_);
return v___x_329_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__132(void){
_start:
{
lean_object* v___x_330_; lean_object* v___x_331_; lean_object* v___x_332_; 
v___x_330_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__131, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__131_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__131);
v___x_331_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__130, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__130_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__130);
v___x_332_ = l_Rat_div(v___x_331_, v___x_330_);
return v___x_332_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__133(void){
_start:
{
lean_object* v___x_333_; lean_object* v___x_334_; 
v___x_333_ = lean_unsigned_to_nat(3927u);
v___x_334_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_333_);
return v___x_334_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__134(void){
_start:
{
lean_object* v___x_335_; lean_object* v___x_336_; 
v___x_335_ = lean_unsigned_to_nat(2500u);
v___x_336_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_335_);
return v___x_336_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__135(void){
_start:
{
lean_object* v___x_337_; lean_object* v___x_338_; lean_object* v___x_339_; 
v___x_337_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__134, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__134_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__134);
v___x_338_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__133, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__133_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__133);
v___x_339_ = l_Rat_div(v___x_338_, v___x_337_);
return v___x_339_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__136(void){
_start:
{
lean_object* v___x_340_; lean_object* v___x_341_; lean_object* v___x_342_; 
v___x_340_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__135, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__135_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__135);
v___x_341_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__132, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__132_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__132);
v___x_342_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_342_, 0, v___x_341_);
lean_ctor_set(v___x_342_, 1, v___x_340_);
return v___x_342_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__137(void){
_start:
{
lean_object* v___x_343_; lean_object* v___x_344_; lean_object* v___x_345_; lean_object* v___x_346_; 
v___x_343_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__136, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__136_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__136);
v___x_344_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__129, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__129_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__129);
v___x_345_ = lean_box(3);
v___x_346_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_346_, 0, v___x_345_);
lean_ctor_set(v___x_346_, 1, v___x_344_);
lean_ctor_set(v___x_346_, 2, v___x_343_);
return v___x_346_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__138(void){
_start:
{
lean_object* v___x_347_; lean_object* v___x_348_; lean_object* v___x_349_; 
v___x_347_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__137, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__137_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__137);
v___x_348_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__68, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__68_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__68);
v___x_349_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_349_, 0, v___x_348_);
lean_ctor_set(v___x_349_, 1, v___x_347_);
return v___x_349_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__140(void){
_start:
{
lean_object* v___x_352_; lean_object* v___x_353_; lean_object* v___x_354_; 
v___x_352_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__139));
v___x_353_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__138, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__138_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__138);
v___x_354_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_354_, 0, v___x_353_);
lean_ctor_set(v___x_354_, 1, v___x_352_);
return v___x_354_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__141(void){
_start:
{
lean_object* v___x_355_; lean_object* v___x_356_; lean_object* v___x_357_; 
v___x_355_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__140, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__140_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__140);
v___x_356_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__37, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__37_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__37);
v___x_357_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_357_, 0, v___x_356_);
lean_ctor_set(v___x_357_, 1, v___x_355_);
return v___x_357_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__142(void){
_start:
{
lean_object* v___x_358_; lean_object* v___x_359_; 
v___x_358_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__141, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__141_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__141);
v___x_359_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_359_, 0, v___x_358_);
lean_ctor_set(v___x_359_, 1, v___x_358_);
return v___x_359_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__143(void){
_start:
{
lean_object* v___x_360_; lean_object* v___x_361_; lean_object* v___x_362_; 
v___x_360_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__142, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__142_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__142);
v___x_361_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__42, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__42_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__42);
v___x_362_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_362_, 0, v___x_361_);
lean_ctor_set(v___x_362_, 1, v___x_360_);
return v___x_362_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__144(void){
_start:
{
lean_object* v___x_363_; lean_object* v___x_364_; lean_object* v___x_365_; 
v___x_363_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__40));
v___x_364_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__143, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__143_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__143);
v___x_365_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_365_, 0, v___x_364_);
lean_ctor_set(v___x_365_, 1, v___x_363_);
return v___x_365_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__145(void){
_start:
{
lean_object* v___x_366_; lean_object* v___x_367_; lean_object* v___x_368_; 
v___x_366_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__45));
v___x_367_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__144, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__144_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__144);
v___x_368_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_368_, 0, v___x_367_);
lean_ctor_set(v___x_368_, 1, v___x_366_);
return v___x_368_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__148(void){
_start:
{
lean_object* v___x_375_; lean_object* v___x_376_; lean_object* v___x_377_; 
v___x_375_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__147));
v___x_376_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__145, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__145_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__145);
v___x_377_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_377_, 0, v___x_376_);
lean_ctor_set(v___x_377_, 1, v___x_375_);
return v___x_377_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__149(void){
_start:
{
lean_object* v___x_378_; lean_object* v___x_379_; 
v___x_378_ = lean_unsigned_to_nat(150693u);
v___x_379_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_378_);
return v___x_379_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__150(void){
_start:
{
lean_object* v___x_380_; 
v___x_380_ = lean_cstr_to_nat("500000000000000000000");
return v___x_380_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__151(void){
_start:
{
lean_object* v___x_381_; lean_object* v___x_382_; 
v___x_381_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__150, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__150_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__150);
v___x_382_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_381_);
return v___x_382_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__152(void){
_start:
{
lean_object* v___x_383_; lean_object* v___x_384_; lean_object* v___x_385_; 
v___x_383_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__151, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__151_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__151);
v___x_384_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__149, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__149_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__149);
v___x_385_ = l_Rat_div(v___x_384_, v___x_383_);
return v___x_385_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__153(void){
_start:
{
lean_object* v___x_386_; lean_object* v___x_387_; 
v___x_386_ = lean_unsigned_to_nat(99999u);
v___x_387_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_386_);
return v___x_387_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__154(void){
_start:
{
lean_object* v___x_388_; lean_object* v___x_389_; lean_object* v___x_390_; 
v___x_388_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__61, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__61_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__61);
v___x_389_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__153, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__153_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__153);
v___x_390_ = l_Rat_div(v___x_389_, v___x_388_);
return v___x_390_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__155(void){
_start:
{
lean_object* v___x_391_; lean_object* v___x_392_; lean_object* v___x_393_; 
v___x_391_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__154, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__154_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__154);
v___x_392_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__152, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__152_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__152);
v___x_393_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_393_, 0, v___x_392_);
lean_ctor_set(v___x_393_, 1, v___x_391_);
return v___x_393_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__156(void){
_start:
{
lean_object* v___x_394_; lean_object* v___x_395_; lean_object* v___x_396_; lean_object* v___x_397_; 
v___x_394_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__155, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__155_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__155);
v___x_395_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__148, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__148_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__148);
v___x_396_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__105));
v___x_397_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_397_, 0, v___x_396_);
lean_ctor_set(v___x_397_, 1, v___x_395_);
lean_ctor_set(v___x_397_, 2, v___x_394_);
return v___x_397_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__158(void){
_start:
{
lean_object* v___x_399_; lean_object* v___x_400_; 
v___x_399_ = lean_unsigned_to_nat(16u);
v___x_400_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_399_);
return v___x_400_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__159(void){
_start:
{
lean_object* v___x_401_; lean_object* v___x_402_; lean_object* v___x_403_; 
v___x_401_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__158, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__158_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__158);
v___x_402_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__12, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__12_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__12);
v___x_403_ = l_Rat_div(v___x_402_, v___x_401_);
return v___x_403_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__160(void){
_start:
{
lean_object* v___x_404_; lean_object* v___x_405_; 
v___x_404_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__159, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__159_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__159);
v___x_405_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_405_, 0, v___x_404_);
return v___x_405_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__161(void){
_start:
{
lean_object* v___x_406_; lean_object* v___x_407_; lean_object* v___x_408_; 
v___x_406_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__42, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__42_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__42);
v___x_407_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__160, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__160_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__160);
v___x_408_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_408_, 0, v___x_407_);
lean_ctor_set(v___x_408_, 1, v___x_406_);
return v___x_408_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__162(void){
_start:
{
lean_object* v___x_409_; lean_object* v___x_410_; lean_object* v___x_411_; 
v___x_409_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__40));
v___x_410_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__161, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__161_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__161);
v___x_411_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_411_, 0, v___x_410_);
lean_ctor_set(v___x_411_, 1, v___x_409_);
return v___x_411_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__163(void){
_start:
{
lean_object* v___x_412_; lean_object* v___x_413_; lean_object* v___x_414_; 
v___x_412_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__45));
v___x_413_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__162, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__162_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__162);
v___x_414_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_414_, 0, v___x_413_);
lean_ctor_set(v___x_414_, 1, v___x_412_);
return v___x_414_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__165(void){
_start:
{
lean_object* v___x_417_; lean_object* v___x_418_; lean_object* v___x_419_; 
v___x_417_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__164));
v___x_418_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__163, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__163_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__163);
v___x_419_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_419_, 0, v___x_418_);
lean_ctor_set(v___x_419_, 1, v___x_417_);
return v___x_419_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__168(void){
_start:
{
lean_object* v___x_426_; lean_object* v___x_427_; lean_object* v___x_428_; 
v___x_426_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__167));
v___x_427_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__165, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__165_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__165);
v___x_428_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_428_, 0, v___x_427_);
lean_ctor_set(v___x_428_, 1, v___x_426_);
return v___x_428_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__169(void){
_start:
{
lean_object* v___x_429_; lean_object* v___x_430_; lean_object* v___x_431_; 
v___x_429_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__83));
v___x_430_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__168, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__168_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__168);
v___x_431_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_431_, 0, v___x_430_);
lean_ctor_set(v___x_431_, 1, v___x_429_);
return v___x_431_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__170(void){
_start:
{
lean_object* v___x_432_; lean_object* v___x_433_; 
v___x_432_ = lean_unsigned_to_nat(23283u);
v___x_433_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_432_);
return v___x_433_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__171(void){
_start:
{
lean_object* v___x_434_; 
v___x_434_ = lean_cstr_to_nat("1250000000000000000000");
return v___x_434_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__172(void){
_start:
{
lean_object* v___x_435_; lean_object* v___x_436_; 
v___x_435_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__171, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__171_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__171);
v___x_436_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_435_);
return v___x_436_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__173(void){
_start:
{
lean_object* v___x_437_; lean_object* v___x_438_; lean_object* v___x_439_; 
v___x_437_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__172, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__172_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__172);
v___x_438_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__170, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__170_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__170);
v___x_439_ = l_Rat_div(v___x_438_, v___x_437_);
return v___x_439_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__174(void){
_start:
{
lean_object* v___x_440_; lean_object* v___x_441_; 
v___x_440_ = lean_cstr_to_nat("3435930000000");
v___x_441_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_440_);
return v___x_441_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__175(void){
_start:
{
lean_object* v___x_442_; lean_object* v___x_443_; lean_object* v___x_444_; 
v___x_442_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__174, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__174_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__174);
v___x_443_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__173, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__173_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__173);
v___x_444_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_444_, 0, v___x_443_);
lean_ctor_set(v___x_444_, 1, v___x_442_);
return v___x_444_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__176(void){
_start:
{
lean_object* v___x_445_; lean_object* v___x_446_; lean_object* v___x_447_; lean_object* v___x_448_; 
v___x_445_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__175, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__175_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__175);
v___x_446_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__169, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__169_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__169);
v___x_447_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__157));
v___x_448_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_448_, 0, v___x_447_);
lean_ctor_set(v___x_448_, 1, v___x_446_);
lean_ctor_set(v___x_448_, 2, v___x_445_);
return v___x_448_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__178(void){
_start:
{
lean_object* v___x_450_; lean_object* v___x_451_; lean_object* v___x_452_; 
v___x_450_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__40));
v___x_451_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__42, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__42_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__42);
v___x_452_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_452_, 0, v___x_451_);
lean_ctor_set(v___x_452_, 1, v___x_450_);
return v___x_452_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__179(void){
_start:
{
lean_object* v___x_453_; lean_object* v___x_454_; lean_object* v___x_455_; 
v___x_453_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__45));
v___x_454_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__178, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__178_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__178);
v___x_455_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_455_, 0, v___x_454_);
lean_ctor_set(v___x_455_, 1, v___x_453_);
return v___x_455_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__180(void){
_start:
{
lean_object* v___x_456_; lean_object* v___x_457_; 
v___x_456_ = lean_unsigned_to_nat(762939u);
v___x_457_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_456_);
return v___x_457_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__181(void){
_start:
{
lean_object* v___x_458_; 
v___x_458_ = lean_cstr_to_nat("10000000000000000000");
return v___x_458_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__182(void){
_start:
{
lean_object* v___x_459_; lean_object* v___x_460_; 
v___x_459_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__181, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__181_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__181);
v___x_460_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_459_);
return v___x_460_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__183(void){
_start:
{
lean_object* v___x_461_; lean_object* v___x_462_; lean_object* v___x_463_; 
v___x_461_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__182, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__182_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__182);
v___x_462_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__180, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__180_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__180);
v___x_463_ = l_Rat_div(v___x_462_, v___x_461_);
return v___x_463_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__184(void){
_start:
{
lean_object* v___x_464_; lean_object* v___x_465_; 
v___x_464_ = lean_unsigned_to_nat(499993u);
v___x_465_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_464_);
return v___x_465_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__185(void){
_start:
{
lean_object* v___x_466_; lean_object* v___x_467_; lean_object* v___x_468_; 
v___x_466_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__18, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__18_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__18);
v___x_467_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__184, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__184_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__184);
v___x_468_ = l_Rat_div(v___x_467_, v___x_466_);
return v___x_468_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__186(void){
_start:
{
lean_object* v___x_469_; lean_object* v___x_470_; lean_object* v___x_471_; 
v___x_469_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__185, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__185_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__185);
v___x_470_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__183, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__183_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__183);
v___x_471_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_471_, 0, v___x_470_);
lean_ctor_set(v___x_471_, 1, v___x_469_);
return v___x_471_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__187(void){
_start:
{
lean_object* v___x_472_; lean_object* v___x_473_; lean_object* v___x_474_; lean_object* v___x_475_; 
v___x_472_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__186, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__186_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__186);
v___x_473_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__179, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__179_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__179);
v___x_474_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__177));
v___x_475_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_475_, 0, v___x_474_);
lean_ctor_set(v___x_475_, 1, v___x_473_);
lean_ctor_set(v___x_475_, 2, v___x_472_);
return v___x_475_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__188(void){
_start:
{
lean_object* v___x_476_; lean_object* v___x_477_; lean_object* v___x_478_; 
v___x_476_ = lean_box(0);
v___x_477_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__187, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__187_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__187);
v___x_478_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_478_, 0, v___x_477_);
lean_ctor_set(v___x_478_, 1, v___x_476_);
return v___x_478_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__189(void){
_start:
{
lean_object* v___x_479_; lean_object* v___x_480_; lean_object* v___x_481_; 
v___x_479_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__188, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__188_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__188);
v___x_480_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__176, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__176_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__176);
v___x_481_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_481_, 0, v___x_480_);
lean_ctor_set(v___x_481_, 1, v___x_479_);
return v___x_481_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__190(void){
_start:
{
lean_object* v___x_482_; lean_object* v___x_483_; lean_object* v___x_484_; 
v___x_482_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__189, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__189_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__189);
v___x_483_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__156, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__156_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__156);
v___x_484_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_484_, 0, v___x_483_);
lean_ctor_set(v___x_484_, 1, v___x_482_);
return v___x_484_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__191(void){
_start:
{
lean_object* v___x_485_; lean_object* v___x_486_; lean_object* v___x_487_; 
v___x_485_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__190, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__190_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__190);
v___x_486_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__104, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__104_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__104);
v___x_487_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_487_, 0, v___x_486_);
lean_ctor_set(v___x_487_, 1, v___x_485_);
return v___x_487_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__192(void){
_start:
{
lean_object* v___x_488_; lean_object* v___x_489_; lean_object* v___x_490_; 
v___x_488_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__191, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__191_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__191);
v___x_489_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__91, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__91_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__91);
v___x_490_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_490_, 0, v___x_489_);
lean_ctor_set(v___x_490_, 1, v___x_488_);
return v___x_490_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__193(void){
_start:
{
lean_object* v___x_491_; lean_object* v___x_492_; lean_object* v___x_493_; 
v___x_491_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__192, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__192_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__192);
v___x_492_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__75, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__75_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__75);
v___x_493_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_493_, 0, v___x_492_);
lean_ctor_set(v___x_493_, 1, v___x_491_);
return v___x_493_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__194(void){
_start:
{
lean_object* v___x_494_; lean_object* v___x_495_; lean_object* v___x_496_; 
v___x_494_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__193, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__193_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__193);
v___x_495_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__66, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__66_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__66);
v___x_496_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_496_, 0, v___x_495_);
lean_ctor_set(v___x_496_, 1, v___x_494_);
return v___x_496_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__195(void){
_start:
{
lean_object* v___x_497_; lean_object* v___x_498_; lean_object* v___x_499_; 
v___x_497_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__194, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__194_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__194);
v___x_498_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__64, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__64_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__64);
v___x_499_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_499_, 0, v___x_498_);
lean_ctor_set(v___x_499_, 1, v___x_497_);
return v___x_499_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__196(void){
_start:
{
lean_object* v___x_500_; lean_object* v___x_501_; lean_object* v___x_502_; 
v___x_500_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__195, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__195_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__195);
v___x_501_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__35, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__35_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__35);
v___x_502_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_502_, 0, v___x_501_);
lean_ctor_set(v___x_502_, 1, v___x_500_);
return v___x_502_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__197(void){
_start:
{
lean_object* v___x_503_; lean_object* v___x_504_; lean_object* v___x_505_; lean_object* v___x_506_; 
v___x_503_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__196, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__196_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__196);
v___x_504_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__28, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__28_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__28);
v___x_505_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__11));
v___x_506_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_506_, 0, v___x_505_);
lean_ctor_set(v___x_506_, 1, v___x_504_);
lean_ctor_set(v___x_506_, 2, v___x_503_);
return v___x_506_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate(void){
_start:
{
lean_object* v___x_507_; 
v___x_507_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__197, &lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__197_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate___closed__197);
return v___x_507_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Coefficients_Check(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Coefficients_MlpSgd(uint8_t builtin) {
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
lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate = _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Coefficients_MlpSgd_certificate);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
