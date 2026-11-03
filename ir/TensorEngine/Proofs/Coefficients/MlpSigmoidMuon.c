// Lean compiler output
// Module: TensorEngine.Proofs.Coefficients.MlpSigmoidMuon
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
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "std[W_in]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "eta"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "ns_gain"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "size[hidden]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "classes[out]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__4_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "std[W_h1]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "std[W_out]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__6_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "eps"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__7_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__7_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__8_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__8_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__9_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__5_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__9_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__10_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__4_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__10_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__11_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__11_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__12_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__12_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__13_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__13_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__14_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__14_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__15_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__17;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__18_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__18;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__19_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__19;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__20;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__21_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__21;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__22_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__22;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__23_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__23;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__24_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__24;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__25_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__25;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__26_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__26;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__27_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__27;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__28_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__28;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__29_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__29;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__30_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__30;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__31_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__31;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__32_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__32;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__33_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__33;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__34_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__34;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__35_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__35;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__36_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__36;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__37_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__37;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__38_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__38;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__39_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__39;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__40_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__40;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__41_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__41;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__42_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__42;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__43_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__43;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__44_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__44;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__45_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__45;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__46_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 37, .m_capacity = 37, .m_length = 36, .m_data = "sigma[W_in]: ms(W_in) at init, exact"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__46 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__46_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__47_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__47 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__47_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__48_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__47_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__47_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__48 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__48_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__49_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__49;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__50_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__50;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__51_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__51;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__52_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__52;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__53_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 55, .m_capacity = 55, .m_length = 54, .m_data = "mu[W_in]: ms(change of W_in = k dW x) at step 1, exact"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__53 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__53_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__54_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__54 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__54_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__55_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__54_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__54_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__55 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__55_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__56_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(2) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__56 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__56_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__57_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__56_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__56_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__57 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__57_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__58_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__55_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__57_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__58 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__58_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__59_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(3) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__59 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__59_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__60_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__59_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__60 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__60_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__61_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__58_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__60_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__61 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__61_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__62_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__62;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__63_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__63;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__64_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__64;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__65_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__65;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__66_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__66;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__67_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__67;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__68_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__68;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__69_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 83, .m_capacity = 83, .m_length = 82, .m_data = "mu[W_in] side: (1 - 1/500) ||G||_F - 1/500 eps > 0 (Newton-Schulz band hypothesis)"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__69 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__69_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__70_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__70;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__71_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__71;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__72_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__72;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__73_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__73;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__74_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__74;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__75_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(4) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__75 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__75_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__76_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__75_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__76 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__76_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__77_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 4}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__76_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__77 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__77_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__78_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__78;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__79_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__79;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__80_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__80;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__81_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__81;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__82_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__82;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__83_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__83;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__84_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__84;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__85_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__85;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__86_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__86;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__87_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 1}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(5, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__87 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__87_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__88_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*0 + 8, .m_other = 0, .m_tag = 1}, .m_objs = {LEAN_SCALAR_PTR_LITERAL(2, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__88 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__88_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__89_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__89;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__90_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__90;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__91_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__91;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__92_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__92;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__93_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__93;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__94_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__94;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__95_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__95;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__96_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__96;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__97_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(5) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__97 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__97_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__98_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__97_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__97_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__98 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__98_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__99_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__99;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__100_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__100;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__101_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__101;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__102_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__102;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__103_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__103;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__104_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__104;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__105_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__105;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__106_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__106;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__107_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__107;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__108_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__108;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__109_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__109;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__110_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__110;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__111_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__111;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__112_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__112;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__113_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__113;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__114_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__114;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__115_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__115;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__116_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__116;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__117_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__117;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__118_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__118;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__119_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__119;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__120_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__120;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__121_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__121;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__122_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__122;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__123_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__123;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__124_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__124;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__125_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__125;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__126_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__126;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__127_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__127;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__128_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__128;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__129_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__129;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__130_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__130;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__131_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(6) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__131 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__131_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__132_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__132;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__133_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__133;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__134_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__134;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__135_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__135;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__136_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(7) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__136 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__136_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__137_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__137;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__138_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__138;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__139_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__139;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__140_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__140;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__141_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__141;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__142_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__142;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__143_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__143;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__144_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__144;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__145_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__145;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__146_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 59, .m_capacity = 59, .m_length = 58, .m_data = "mu[b_in]: ms(change of b_in = k db) at step 1, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__146 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__146_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__147_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__147;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__148_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__148;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__149_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__149;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__150_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__150;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__151_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__151;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__152_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__152;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__153_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__153;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__154_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__154;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__155_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__155;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__156_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__156;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__157_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__157;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__158_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__158;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__159_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__159;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__160_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__160;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__161_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__161;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__162_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__162;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__163_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__163;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__164_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__164;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__165_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__165;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__166_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__166;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__167_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__167;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__168_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__168;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__169_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__169;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__170_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__170;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__171_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__171;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__172_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__172;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__173_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__173;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__174_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__174;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__175_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__175;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__176_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__176;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__177_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__177;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__178_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__178;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__179_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__179;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__180_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__180;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__181_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__181;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__182_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__182;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__183_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__97_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__183 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__183_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__184_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__184;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__185_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__131_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__185 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__185_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__186_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__186;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__187_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__187;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__188_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__188;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__189_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__189;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__190_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__190;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__191_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__191;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__192_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__192;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__193_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__193;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__194_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__194;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__195_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__195;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__196_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__196;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__197_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__197;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__198_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__198;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__199_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__136_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__136_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__199 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__199_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__200_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__200;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__201_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__201;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__202_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__98_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__202 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__202_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__203_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__203;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__204_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__131_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__131_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__204 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__204_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__205_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__204_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__205 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__205_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__206_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__206;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__207_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__207;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__208_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__208;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__209_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__209;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__210_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)(((size_t)(6) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__210 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__210_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__211_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__211;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__212_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__212;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__213_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__213;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__214_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__214;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__215_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__215;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__216_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__216;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__217_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__217;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__218_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__218;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__219_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__219;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__220_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 37, .m_capacity = 37, .m_length = 36, .m_data = "sigma[W_h1]: ms(W_h1) at init, exact"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__220 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__220_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__221_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__221;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__222_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__222;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__223_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__223;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__224_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__224;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__225_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__225;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__226_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__226;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__227_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 55, .m_capacity = 55, .m_length = 54, .m_data = "mu[W_h1]: ms(change of W_h1 = k dW x) at step 1, exact"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__227 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__227_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__228_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__228;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__229_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__229;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__230_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__230;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__231_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__231;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__232_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__232;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__233_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__233;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__234_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__234;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__235_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__235;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__236_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__236;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__237_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__237;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__238_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 83, .m_capacity = 83, .m_length = 82, .m_data = "mu[W_h1] side: (1 - 1/500) ||G||_F - 1/500 eps > 0 (Newton-Schulz band hypothesis)"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__238 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__238_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__239_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__239;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__240_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__240;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__241_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__241;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__242_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__242;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__243_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__243;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__244_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__244;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__245_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__245;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__246_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__246;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__247_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__247;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__248_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__248;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__249_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__249;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__250_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__250;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__251_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__251;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__252_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__252;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__253_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__253;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__254_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__254;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__255_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 59, .m_capacity = 59, .m_length = 58, .m_data = "mu[b_h1]: ms(change of b_h1 = k db) at step 1, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__255 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__255_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__256_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__256;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__257_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__257;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__258_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__258;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__259_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__259;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__260_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__260;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__261_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__261;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__262_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__262;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__263_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__263;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__264_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__264;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__265_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__265;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__266_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__266;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__267_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__267;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__268_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__268;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__269_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__269;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__270_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__270;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__271_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__271;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__272_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__272;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__273_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__273;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__274_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__274;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__275_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__275;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__276_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__276;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__277_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__277;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__278_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__278;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__279_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__279;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__280_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__280;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__281_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__281;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__282_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 109, .m_capacity = 109, .m_length = 108, .m_data = "sigma[W_out]: ms(change of W_out = W (F(s + k ds) - F(s)) through the update of b_h1) at step 1, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__282 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__282_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__283_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__283;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__284_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__284;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__285_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__285;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__286_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__286;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__287_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__287;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__288_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__288;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__289_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__289;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__290_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__290;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__291_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__291;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__292_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__292;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__293_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__293;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__294_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__294;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__295_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__295;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__296_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__296;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__297_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__297;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__298_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__298;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__299_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__299;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__300_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__300;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__301_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__301;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__302_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__302;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__303_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__303;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__304_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__304;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__305_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__305;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__306_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__306;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__307_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__307;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__308_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__308;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__309_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__309;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__310_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__310;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__311_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__311;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__312_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__312;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__313_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__313;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__314_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__314;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__315_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__315;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__316_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__316;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__317_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__317;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__318_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__318;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__319_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__319;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__320_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__320;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__321_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 118, .m_capacity = 118, .m_length = 117, .m_data = "sigma[W_out] side: k E|u| (E[F'(s)^2] / sup F' - L S2 / 2) - eps > 0 (Adam step 1 sign-like where the entries matter)"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__321 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__321_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__322_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__322;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__323_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__323;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__324_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__324;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__325_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__325;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__326_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__326;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__327_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__327;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__328_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__328;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__329_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__329;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__330_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__330;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__331_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__331;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__332_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__332;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__333_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__333;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__334_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__334;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__335_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__335;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__336_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__336;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__337_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__337;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__338_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__338;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__339_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__339;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__340_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 57, .m_capacity = 57, .m_length = 56, .m_data = "mu[W_out]: ms(change of W_out = k dW x) at step 1, exact"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__340 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__340_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__341_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__341;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__342_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__342;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__343_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__343;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__344_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__344;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__345_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__345;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__346_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__346;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__347_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__347;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__348_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__348;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__349_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__349;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__350_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__350;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__351_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__351;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__352_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__352;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__353_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__353;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__354_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__354;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__355_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__355;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__356_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__356;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__357_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__357;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__358_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 84, .m_capacity = 84, .m_length = 83, .m_data = "mu[W_out] side: (1 - 1/500) ||G||_F - 1/500 eps > 0 (Newton-Schulz band hypothesis)"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__358 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__358_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__359_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__359;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__360_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__360;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__361_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__361;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__362_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__362;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__363_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__363;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__364_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__364;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__365_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__365;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__366_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__366;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__367_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__367;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__368_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__368;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__369_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__369;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__370_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__370;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__371_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__371;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__372_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__372;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__373_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__373;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__374_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__374;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__375_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__375;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__376_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__376;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__377_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 61, .m_capacity = 61, .m_length = 60, .m_data = "mu[b_out]: ms(change of b_out = k db) at step 1, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__377 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__377_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__378_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__378;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__379_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__379;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__380_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__380;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__381_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__381;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__382_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__382;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__383_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__383;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__384_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__384;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__385_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__385;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__386_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__386;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__387_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__387;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__388_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__388;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__389_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__75_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__75_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__389 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__389_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__390_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__390;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__391_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__391;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__392_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__392;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__393_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__393;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__394_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__394;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__395_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__395;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__396_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__396;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__397_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__397;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__398_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__398;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__399_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__399;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__400_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__400;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__401_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__401;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__402_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__402;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__403_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__403;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__404_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__404;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__405_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__405;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__406_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__406;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__407_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__407;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__408_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__408;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__409_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__409;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__410_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__410;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__411_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__411;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__412_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__412;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__413_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__413;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__414_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__414;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__415_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__415;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__416_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__416;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__417_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__417;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__418_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__418;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate;
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16(void){
_start:
{
lean_object* v___x_33_; lean_object* v___x_34_; 
v___x_33_ = lean_unsigned_to_nat(1u);
v___x_34_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_33_);
return v___x_34_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__17(void){
_start:
{
lean_object* v___x_35_; lean_object* v___x_36_; 
v___x_35_ = lean_unsigned_to_nat(2u);
v___x_36_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_35_);
return v___x_36_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__18(void){
_start:
{
lean_object* v___x_37_; lean_object* v___x_38_; lean_object* v___x_39_; 
v___x_37_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__17, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__17_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__17);
v___x_38_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16);
v___x_39_ = l_Rat_div(v___x_38_, v___x_37_);
return v___x_39_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__19(void){
_start:
{
lean_object* v___x_40_; lean_object* v___x_41_; lean_object* v___x_42_; 
v___x_40_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__17, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__17_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__17);
v___x_41_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__18, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__18_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__18);
v___x_42_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_42_, 0, v___x_41_);
lean_ctor_set(v___x_42_, 1, v___x_40_);
return v___x_42_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__20(void){
_start:
{
lean_object* v___x_43_; lean_object* v___x_44_; 
v___x_43_ = lean_unsigned_to_nat(10000u);
v___x_44_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_43_);
return v___x_44_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__21(void){
_start:
{
lean_object* v___x_45_; lean_object* v___x_46_; lean_object* v___x_47_; 
v___x_45_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__20, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__20_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__20);
v___x_46_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16);
v___x_47_ = l_Rat_div(v___x_46_, v___x_45_);
return v___x_47_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__22(void){
_start:
{
lean_object* v___x_48_; lean_object* v___x_49_; 
v___x_48_ = lean_unsigned_to_nat(10u);
v___x_49_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_48_);
return v___x_49_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__23(void){
_start:
{
lean_object* v___x_50_; lean_object* v___x_51_; lean_object* v___x_52_; 
v___x_50_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__22, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__22_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__22);
v___x_51_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__21, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__21_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__21);
v___x_52_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_52_, 0, v___x_51_);
lean_ctor_set(v___x_52_, 1, v___x_50_);
return v___x_52_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__24(void){
_start:
{
lean_object* v___x_53_; lean_object* v___x_54_; 
v___x_53_ = lean_unsigned_to_nat(17u);
v___x_54_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_53_);
return v___x_54_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__25(void){
_start:
{
lean_object* v___x_55_; lean_object* v___x_56_; 
v___x_55_ = lean_unsigned_to_nat(25u);
v___x_56_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_55_);
return v___x_56_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__26(void){
_start:
{
lean_object* v___x_57_; lean_object* v___x_58_; lean_object* v___x_59_; 
v___x_57_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__25, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__25_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__25);
v___x_58_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__24, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__24_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__24);
v___x_59_ = l_Rat_div(v___x_58_, v___x_57_);
return v___x_59_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__27(void){
_start:
{
lean_object* v___x_60_; lean_object* v___x_61_; 
v___x_60_ = lean_unsigned_to_nat(121u);
v___x_61_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_60_);
return v___x_61_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__28(void){
_start:
{
lean_object* v___x_62_; lean_object* v___x_63_; 
v___x_62_ = lean_unsigned_to_nat(100u);
v___x_63_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_62_);
return v___x_63_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__29(void){
_start:
{
lean_object* v___x_64_; lean_object* v___x_65_; lean_object* v___x_66_; 
v___x_64_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__28, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__28_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__28);
v___x_65_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__27, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__27_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__27);
v___x_66_ = l_Rat_div(v___x_65_, v___x_64_);
return v___x_66_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__30(void){
_start:
{
lean_object* v___x_67_; lean_object* v___x_68_; lean_object* v___x_69_; 
v___x_67_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__29, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__29_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__29);
v___x_68_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__26, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__26_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__26);
v___x_69_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_69_, 0, v___x_68_);
lean_ctor_set(v___x_69_, 1, v___x_67_);
return v___x_69_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__31(void){
_start:
{
lean_object* v___x_70_; lean_object* v___x_71_; 
v___x_70_ = lean_unsigned_to_nat(65536u);
v___x_71_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_70_);
return v___x_71_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__32(void){
_start:
{
lean_object* v___x_72_; lean_object* v___x_73_; lean_object* v___x_74_; 
v___x_72_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__31, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__31_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__31);
v___x_73_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16);
v___x_74_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_74_, 0, v___x_73_);
lean_ctor_set(v___x_74_, 1, v___x_72_);
return v___x_74_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__33(void){
_start:
{
lean_object* v___x_75_; lean_object* v___x_76_; lean_object* v___x_77_; 
v___x_75_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__31, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__31_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__31);
v___x_76_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__17, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__17_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__17);
v___x_77_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_77_, 0, v___x_76_);
lean_ctor_set(v___x_77_, 1, v___x_75_);
return v___x_77_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__34(void){
_start:
{
lean_object* v___x_78_; lean_object* v___x_79_; 
v___x_78_ = lean_unsigned_to_nat(0u);
v___x_79_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_78_);
return v___x_79_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__35(void){
_start:
{
lean_object* v___x_80_; lean_object* v___x_81_; 
v___x_80_ = lean_unsigned_to_nat(100000000u);
v___x_81_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_80_);
return v___x_81_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__36(void){
_start:
{
lean_object* v___x_82_; lean_object* v___x_83_; lean_object* v___x_84_; 
v___x_82_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__35, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__35_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__35);
v___x_83_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16);
v___x_84_ = l_Rat_div(v___x_83_, v___x_82_);
return v___x_84_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__37(void){
_start:
{
lean_object* v___x_85_; lean_object* v___x_86_; lean_object* v___x_87_; 
v___x_85_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__36, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__36_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__36);
v___x_86_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__34, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__34_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__34);
v___x_87_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_87_, 0, v___x_86_);
lean_ctor_set(v___x_87_, 1, v___x_85_);
return v___x_87_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__38(void){
_start:
{
lean_object* v___x_88_; lean_object* v___x_89_; lean_object* v___x_90_; 
v___x_88_ = lean_box(0);
v___x_89_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__37, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__37_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__37);
v___x_90_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_90_, 0, v___x_89_);
lean_ctor_set(v___x_90_, 1, v___x_88_);
return v___x_90_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__39(void){
_start:
{
lean_object* v___x_91_; lean_object* v___x_92_; lean_object* v___x_93_; 
v___x_91_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__38, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__38_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__38);
v___x_92_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__19, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__19_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__19);
v___x_93_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_93_, 0, v___x_92_);
lean_ctor_set(v___x_93_, 1, v___x_91_);
return v___x_93_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__40(void){
_start:
{
lean_object* v___x_94_; lean_object* v___x_95_; lean_object* v___x_96_; 
v___x_94_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__39, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__39_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__39);
v___x_95_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__19, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__19_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__19);
v___x_96_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_96_, 0, v___x_95_);
lean_ctor_set(v___x_96_, 1, v___x_94_);
return v___x_96_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__41(void){
_start:
{
lean_object* v___x_97_; lean_object* v___x_98_; lean_object* v___x_99_; 
v___x_97_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__40, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__40_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__40);
v___x_98_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__33, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__33_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__33);
v___x_99_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_99_, 0, v___x_98_);
lean_ctor_set(v___x_99_, 1, v___x_97_);
return v___x_99_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__42(void){
_start:
{
lean_object* v___x_100_; lean_object* v___x_101_; lean_object* v___x_102_; 
v___x_100_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__41, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__41_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__41);
v___x_101_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__32, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__32_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__32);
v___x_102_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_102_, 0, v___x_101_);
lean_ctor_set(v___x_102_, 1, v___x_100_);
return v___x_102_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__43(void){
_start:
{
lean_object* v___x_103_; lean_object* v___x_104_; lean_object* v___x_105_; 
v___x_103_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__42, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__42_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__42);
v___x_104_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__30, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__30_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__30);
v___x_105_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_105_, 0, v___x_104_);
lean_ctor_set(v___x_105_, 1, v___x_103_);
return v___x_105_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__44(void){
_start:
{
lean_object* v___x_106_; lean_object* v___x_107_; lean_object* v___x_108_; 
v___x_106_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__43, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__43_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__43);
v___x_107_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__23, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__23_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__23);
v___x_108_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_108_, 0, v___x_107_);
lean_ctor_set(v___x_108_, 1, v___x_106_);
return v___x_108_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__45(void){
_start:
{
lean_object* v___x_109_; lean_object* v___x_110_; lean_object* v___x_111_; 
v___x_109_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__44, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__44_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__44);
v___x_110_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__19, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__19_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__19);
v___x_111_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_111_, 0, v___x_110_);
lean_ctor_set(v___x_111_, 1, v___x_109_);
return v___x_111_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__49(void){
_start:
{
lean_object* v___x_117_; lean_object* v___x_118_; 
v___x_117_ = lean_unsigned_to_nat(4u);
v___x_118_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_117_);
return v___x_118_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__50(void){
_start:
{
lean_object* v___x_119_; lean_object* v___x_120_; lean_object* v___x_121_; 
v___x_119_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__49, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__49_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__49);
v___x_120_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16);
v___x_121_ = l_Rat_div(v___x_120_, v___x_119_);
return v___x_121_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__51(void){
_start:
{
lean_object* v___x_122_; lean_object* v___x_123_; lean_object* v___x_124_; 
v___x_122_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__49, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__49_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__49);
v___x_123_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__50, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__50_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__50);
v___x_124_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_124_, 0, v___x_123_);
lean_ctor_set(v___x_124_, 1, v___x_122_);
return v___x_124_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__52(void){
_start:
{
lean_object* v___x_125_; lean_object* v___x_126_; lean_object* v___x_127_; lean_object* v___x_128_; 
v___x_125_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__51, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__51_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__51);
v___x_126_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__48));
v___x_127_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__46));
v___x_128_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_128_, 0, v___x_127_);
lean_ctor_set(v___x_128_, 1, v___x_126_);
lean_ctor_set(v___x_128_, 2, v___x_125_);
return v___x_128_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__62(void){
_start:
{
lean_object* v___x_148_; lean_object* v___x_149_; 
v___x_148_ = lean_unsigned_to_nat(352783u);
v___x_149_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_148_);
return v___x_149_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__63(void){
_start:
{
lean_object* v___x_150_; lean_object* v___x_151_; 
v___x_150_ = lean_cstr_to_nat("5000000000000000000");
v___x_151_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_150_);
return v___x_151_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__64(void){
_start:
{
lean_object* v___x_152_; lean_object* v___x_153_; lean_object* v___x_154_; 
v___x_152_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__63, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__63_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__63);
v___x_153_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__62, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__62_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__62);
v___x_154_ = l_Rat_div(v___x_153_, v___x_152_);
return v___x_154_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__65(void){
_start:
{
lean_object* v___x_155_; lean_object* v___x_156_; 
v___x_155_ = lean_unsigned_to_nat(14641u);
v___x_156_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_155_);
return v___x_156_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__66(void){
_start:
{
lean_object* v___x_157_; lean_object* v___x_158_; lean_object* v___x_159_; 
v___x_157_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__28, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__28_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__28);
v___x_158_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__65, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__65_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__65);
v___x_159_ = l_Rat_div(v___x_158_, v___x_157_);
return v___x_159_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__67(void){
_start:
{
lean_object* v___x_160_; lean_object* v___x_161_; lean_object* v___x_162_; 
v___x_160_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__66, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__66_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__66);
v___x_161_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__64, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__64_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__64);
v___x_162_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_162_, 0, v___x_161_);
lean_ctor_set(v___x_162_, 1, v___x_160_);
return v___x_162_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__68(void){
_start:
{
lean_object* v___x_163_; lean_object* v___x_164_; lean_object* v___x_165_; lean_object* v___x_166_; 
v___x_163_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__67, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__67_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__67);
v___x_164_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__61));
v___x_165_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__53));
v___x_166_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_166_, 0, v___x_165_);
lean_ctor_set(v___x_166_, 1, v___x_164_);
lean_ctor_set(v___x_166_, 2, v___x_163_);
return v___x_166_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__70(void){
_start:
{
lean_object* v___x_168_; lean_object* v___x_169_; 
v___x_168_ = lean_unsigned_to_nat(499u);
v___x_169_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_168_);
return v___x_169_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__71(void){
_start:
{
lean_object* v___x_170_; lean_object* v___x_171_; 
v___x_170_ = lean_unsigned_to_nat(500u);
v___x_171_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_170_);
return v___x_171_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__72(void){
_start:
{
lean_object* v___x_172_; lean_object* v___x_173_; lean_object* v___x_174_; 
v___x_172_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__71, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__71_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__71);
v___x_173_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__70, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__70_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__70);
v___x_174_ = l_Rat_div(v___x_173_, v___x_172_);
return v___x_174_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__73(void){
_start:
{
lean_object* v___x_175_; lean_object* v___x_176_; 
v___x_175_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__72, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__72_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__72);
v___x_176_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_176_, 0, v___x_175_);
return v___x_176_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__74(void){
_start:
{
lean_object* v___x_177_; lean_object* v___x_178_; 
v___x_177_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16);
v___x_178_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_178_, 0, v___x_177_);
return v___x_178_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__78(void){
_start:
{
lean_object* v___x_185_; lean_object* v___x_186_; lean_object* v___x_187_; 
v___x_185_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__77));
v___x_186_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__74, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__74_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__74);
v___x_187_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_187_, 0, v___x_186_);
lean_ctor_set(v___x_187_, 1, v___x_185_);
return v___x_187_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__79(void){
_start:
{
lean_object* v___x_188_; lean_object* v___x_189_; 
v___x_188_ = lean_unsigned_to_nat(707106781u);
v___x_189_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_188_);
return v___x_189_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__80(void){
_start:
{
lean_object* v___x_190_; lean_object* v___x_191_; 
v___x_190_ = lean_unsigned_to_nat(1000000000u);
v___x_191_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_190_);
return v___x_191_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__81(void){
_start:
{
lean_object* v___x_192_; lean_object* v___x_193_; lean_object* v___x_194_; 
v___x_192_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__80, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__80_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__80);
v___x_193_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__79, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__79_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__79);
v___x_194_ = l_Rat_div(v___x_193_, v___x_192_);
return v___x_194_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__82(void){
_start:
{
lean_object* v___x_195_; lean_object* v___x_196_; 
v___x_195_ = lean_unsigned_to_nat(999992371u);
v___x_196_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_195_);
return v___x_196_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__83(void){
_start:
{
lean_object* v___x_197_; lean_object* v___x_198_; lean_object* v___x_199_; 
v___x_197_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__80, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__80_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__80);
v___x_198_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__82, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__82_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__82);
v___x_199_ = l_Rat_div(v___x_198_, v___x_197_);
return v___x_199_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__84(void){
_start:
{
lean_object* v___x_200_; lean_object* v___x_201_; lean_object* v___x_202_; 
v___x_200_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__83, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__83_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__83);
v___x_201_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__81, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__81_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__81);
v___x_202_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_202_, 0, v___x_201_);
lean_ctor_set(v___x_202_, 1, v___x_200_);
return v___x_202_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__85(void){
_start:
{
lean_object* v___x_203_; lean_object* v___x_204_; lean_object* v___x_205_; lean_object* v___x_206_; 
v___x_203_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__84, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__84_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__84);
v___x_204_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__78, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__78_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__78);
v___x_205_ = lean_box(0);
v___x_206_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_206_, 0, v___x_205_);
lean_ctor_set(v___x_206_, 1, v___x_204_);
lean_ctor_set(v___x_206_, 2, v___x_203_);
return v___x_206_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__86(void){
_start:
{
lean_object* v___x_207_; lean_object* v___x_208_; lean_object* v___x_209_; 
v___x_207_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__85, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__85_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__85);
v___x_208_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__73, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__73_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__73);
v___x_209_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_209_, 0, v___x_208_);
lean_ctor_set(v___x_209_, 1, v___x_207_);
return v___x_209_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__89(void){
_start:
{
lean_object* v___x_214_; lean_object* v___x_215_; 
v___x_214_ = lean_unsigned_to_nat(263157u);
v___x_215_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_214_);
return v___x_215_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__90(void){
_start:
{
lean_object* v___x_216_; lean_object* v___x_217_; 
v___x_216_ = lean_unsigned_to_nat(1000000u);
v___x_217_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_216_);
return v___x_217_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__91(void){
_start:
{
lean_object* v___x_218_; lean_object* v___x_219_; lean_object* v___x_220_; 
v___x_218_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__90, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__90_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__90);
v___x_219_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__89, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__89_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__89);
v___x_220_ = l_Rat_div(v___x_219_, v___x_218_);
return v___x_220_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__92(void){
_start:
{
lean_object* v___x_221_; lean_object* v___x_222_; 
v___x_221_ = lean_unsigned_to_nat(28453u);
v___x_222_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_221_);
return v___x_222_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__93(void){
_start:
{
lean_object* v___x_223_; lean_object* v___x_224_; 
v___x_223_ = lean_unsigned_to_nat(80000u);
v___x_224_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_223_);
return v___x_224_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__94(void){
_start:
{
lean_object* v___x_225_; lean_object* v___x_226_; lean_object* v___x_227_; 
v___x_225_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__93, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__93_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__93);
v___x_226_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__92, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__92_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__92);
v___x_227_ = l_Rat_div(v___x_226_, v___x_225_);
return v___x_227_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__95(void){
_start:
{
lean_object* v___x_228_; lean_object* v___x_229_; lean_object* v___x_230_; 
v___x_228_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__94, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__94_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__94);
v___x_229_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__91, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__91_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__91);
v___x_230_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_230_, 0, v___x_229_);
lean_ctor_set(v___x_230_, 1, v___x_228_);
return v___x_230_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__96(void){
_start:
{
lean_object* v___x_231_; lean_object* v___x_232_; lean_object* v___x_233_; lean_object* v___x_234_; 
v___x_231_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__95, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__95_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__95);
v___x_232_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__48));
v___x_233_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__88));
v___x_234_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_234_, 0, v___x_233_);
lean_ctor_set(v___x_234_, 1, v___x_232_);
lean_ctor_set(v___x_234_, 2, v___x_231_);
return v___x_234_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__99(void){
_start:
{
lean_object* v___x_239_; lean_object* v___x_240_; lean_object* v___x_241_; 
v___x_239_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__98));
v___x_240_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__96, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__96_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__96);
v___x_241_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_241_, 0, v___x_240_);
lean_ctor_set(v___x_241_, 1, v___x_239_);
return v___x_241_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__100(void){
_start:
{
lean_object* v___x_242_; lean_object* v___x_243_; 
v___x_242_ = lean_unsigned_to_nat(20077u);
v___x_243_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_242_);
return v___x_243_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__101(void){
_start:
{
lean_object* v___x_244_; lean_object* v___x_245_; 
v___x_244_ = lean_unsigned_to_nat(500000u);
v___x_245_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_244_);
return v___x_245_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__102(void){
_start:
{
lean_object* v___x_246_; lean_object* v___x_247_; lean_object* v___x_248_; 
v___x_246_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__101, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__101_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__101);
v___x_247_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__100, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__100_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__100);
v___x_248_ = l_Rat_div(v___x_247_, v___x_246_);
return v___x_248_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__103(void){
_start:
{
lean_object* v___x_249_; lean_object* v___x_250_; 
v___x_249_ = lean_unsigned_to_nat(61521u);
v___x_250_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_249_);
return v___x_250_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__104(void){
_start:
{
lean_object* v___x_251_; lean_object* v___x_252_; lean_object* v___x_253_; 
v___x_251_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__90, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__90_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__90);
v___x_252_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__103, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__103_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__103);
v___x_253_ = l_Rat_div(v___x_252_, v___x_251_);
return v___x_253_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__105(void){
_start:
{
lean_object* v___x_254_; lean_object* v___x_255_; lean_object* v___x_256_; 
v___x_254_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__104, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__104_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__104);
v___x_255_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__102, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__102_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__102);
v___x_256_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_256_, 0, v___x_255_);
lean_ctor_set(v___x_256_, 1, v___x_254_);
return v___x_256_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__106(void){
_start:
{
lean_object* v___x_257_; lean_object* v___x_258_; lean_object* v___x_259_; lean_object* v___x_260_; 
v___x_257_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__105, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__105_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__105);
v___x_258_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__99, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__99_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__99);
v___x_259_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__87));
v___x_260_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_260_, 0, v___x_259_);
lean_ctor_set(v___x_260_, 1, v___x_258_);
lean_ctor_set(v___x_260_, 2, v___x_257_);
return v___x_260_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__107(void){
_start:
{
lean_object* v___x_261_; lean_object* v___x_262_; 
v___x_261_ = lean_unsigned_to_nat(20038463u);
v___x_262_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_261_);
return v___x_262_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__108(void){
_start:
{
lean_object* v___x_263_; lean_object* v___x_264_; lean_object* v___x_265_; 
v___x_263_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__35, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__35_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__35);
v___x_264_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__107, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__107_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__107);
v___x_265_ = l_Rat_div(v___x_264_, v___x_263_);
return v___x_265_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__109(void){
_start:
{
lean_object* v___x_266_; lean_object* v___x_267_; 
v___x_266_ = lean_unsigned_to_nat(7751071u);
v___x_267_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_266_);
return v___x_267_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__110(void){
_start:
{
lean_object* v___x_268_; lean_object* v___x_269_; 
v___x_268_ = lean_unsigned_to_nat(31250000u);
v___x_269_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_268_);
return v___x_269_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__111(void){
_start:
{
lean_object* v___x_270_; lean_object* v___x_271_; lean_object* v___x_272_; 
v___x_270_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__110, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__110_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__110);
v___x_271_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__109, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__109_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__109);
v___x_272_ = l_Rat_div(v___x_271_, v___x_270_);
return v___x_272_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__112(void){
_start:
{
lean_object* v___x_273_; lean_object* v___x_274_; lean_object* v___x_275_; 
v___x_273_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__111, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__111_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__111);
v___x_274_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__108, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__108_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__108);
v___x_275_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_275_, 0, v___x_274_);
lean_ctor_set(v___x_275_, 1, v___x_273_);
return v___x_275_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__113(void){
_start:
{
lean_object* v___x_276_; lean_object* v___x_277_; lean_object* v___x_278_; lean_object* v___x_279_; 
v___x_276_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__112, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__112_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__112);
v___x_277_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__106, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__106_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__106);
v___x_278_ = lean_box(0);
v___x_279_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_279_, 0, v___x_278_);
lean_ctor_set(v___x_279_, 1, v___x_277_);
lean_ctor_set(v___x_279_, 2, v___x_276_);
return v___x_279_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__114(void){
_start:
{
lean_object* v___x_280_; lean_object* v___x_281_; lean_object* v___x_282_; 
v___x_280_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__113, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__113_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__113);
v___x_281_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__86, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__86_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__86);
v___x_282_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_282_, 0, v___x_281_);
lean_ctor_set(v___x_282_, 1, v___x_280_);
return v___x_282_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__115(void){
_start:
{
lean_object* v___x_283_; lean_object* v___x_284_; 
v___x_283_ = lean_unsigned_to_nat(559u);
v___x_284_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_283_);
return v___x_284_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__116(void){
_start:
{
lean_object* v___x_285_; lean_object* v___x_286_; 
v___x_285_ = lean_unsigned_to_nat(20000u);
v___x_286_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_285_);
return v___x_286_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__117(void){
_start:
{
lean_object* v___x_287_; lean_object* v___x_288_; lean_object* v___x_289_; 
v___x_287_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__116, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__116_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__116);
v___x_288_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__115, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__115_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__115);
v___x_289_ = l_Rat_div(v___x_288_, v___x_287_);
return v___x_289_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__118(void){
_start:
{
lean_object* v___x_290_; lean_object* v___x_291_; 
v___x_290_ = lean_unsigned_to_nat(59211u);
v___x_291_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_290_);
return v___x_291_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__119(void){
_start:
{
lean_object* v___x_292_; lean_object* v___x_293_; lean_object* v___x_294_; 
v___x_292_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__90, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__90_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__90);
v___x_293_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__118, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__118_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__118);
v___x_294_ = l_Rat_div(v___x_293_, v___x_292_);
return v___x_294_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__120(void){
_start:
{
lean_object* v___x_295_; lean_object* v___x_296_; lean_object* v___x_297_; 
v___x_295_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__119, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__119_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__119);
v___x_296_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__117, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__117_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__117);
v___x_297_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_297_, 0, v___x_296_);
lean_ctor_set(v___x_297_, 1, v___x_295_);
return v___x_297_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__121(void){
_start:
{
lean_object* v___x_298_; lean_object* v___x_299_; lean_object* v___x_300_; lean_object* v___x_301_; 
v___x_298_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__120, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__120_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__120);
v___x_299_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__48));
v___x_300_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__87));
v___x_301_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_301_, 0, v___x_300_);
lean_ctor_set(v___x_301_, 1, v___x_299_);
lean_ctor_set(v___x_301_, 2, v___x_298_);
return v___x_301_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__122(void){
_start:
{
lean_object* v___x_302_; lean_object* v___x_303_; 
v___x_302_ = lean_unsigned_to_nat(83591267u);
v___x_303_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_302_);
return v___x_303_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__123(void){
_start:
{
lean_object* v___x_304_; lean_object* v___x_305_; 
v___x_304_ = lean_unsigned_to_nat(500000000u);
v___x_305_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_304_);
return v___x_305_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__124(void){
_start:
{
lean_object* v___x_306_; lean_object* v___x_307_; lean_object* v___x_308_; 
v___x_306_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__123, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__123_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__123);
v___x_307_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__122, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__122_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__122);
v___x_308_ = l_Rat_div(v___x_307_, v___x_306_);
return v___x_308_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__125(void){
_start:
{
lean_object* v___x_309_; lean_object* v___x_310_; 
v___x_309_ = lean_unsigned_to_nat(121666553u);
v___x_310_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_309_);
return v___x_310_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__126(void){
_start:
{
lean_object* v___x_311_; lean_object* v___x_312_; lean_object* v___x_313_; 
v___x_311_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__123, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__123_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__123);
v___x_312_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__125, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__125_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__125);
v___x_313_ = l_Rat_div(v___x_312_, v___x_311_);
return v___x_313_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__127(void){
_start:
{
lean_object* v___x_314_; lean_object* v___x_315_; lean_object* v___x_316_; 
v___x_314_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__126, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__126_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__126);
v___x_315_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__124, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__124_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__124);
v___x_316_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_316_, 0, v___x_315_);
lean_ctor_set(v___x_316_, 1, v___x_314_);
return v___x_316_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__128(void){
_start:
{
lean_object* v___x_317_; lean_object* v___x_318_; lean_object* v___x_319_; lean_object* v___x_320_; 
v___x_317_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__127, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__127_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__127);
v___x_318_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__121, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__121_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__121);
v___x_319_ = lean_box(0);
v___x_320_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_320_, 0, v___x_319_);
lean_ctor_set(v___x_320_, 1, v___x_318_);
lean_ctor_set(v___x_320_, 2, v___x_317_);
return v___x_320_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__129(void){
_start:
{
lean_object* v___x_321_; lean_object* v___x_322_; lean_object* v___x_323_; 
v___x_321_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__128, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__128_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__128);
v___x_322_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__114, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__114_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__114);
v___x_323_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_323_, 0, v___x_322_);
lean_ctor_set(v___x_323_, 1, v___x_321_);
return v___x_323_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__130(void){
_start:
{
lean_object* v___x_324_; lean_object* v___x_325_; lean_object* v___x_326_; 
v___x_324_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__97));
v___x_325_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__129, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__129_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__129);
v___x_326_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_326_, 0, v___x_325_);
lean_ctor_set(v___x_326_, 1, v___x_324_);
return v___x_326_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__132(void){
_start:
{
lean_object* v___x_329_; lean_object* v___x_330_; lean_object* v___x_331_; 
v___x_329_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__131));
v___x_330_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__130, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__130_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__130);
v___x_331_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_331_, 0, v___x_330_);
lean_ctor_set(v___x_331_, 1, v___x_329_);
return v___x_331_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__133(void){
_start:
{
lean_object* v___x_332_; lean_object* v___x_333_; 
v___x_332_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16);
v___x_333_ = l_Rat_neg(v___x_332_);
return v___x_333_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__134(void){
_start:
{
lean_object* v___x_334_; lean_object* v___x_335_; lean_object* v___x_336_; 
v___x_334_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__71, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__71_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__71);
v___x_335_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__133, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__133_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__133);
v___x_336_ = l_Rat_div(v___x_335_, v___x_334_);
return v___x_336_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__135(void){
_start:
{
lean_object* v___x_337_; lean_object* v___x_338_; 
v___x_337_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__134, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__134_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__134);
v___x_338_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_338_, 0, v___x_337_);
return v___x_338_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__137(void){
_start:
{
lean_object* v___x_341_; lean_object* v___x_342_; lean_object* v___x_343_; 
v___x_341_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__136));
v___x_342_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__135, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__135_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__135);
v___x_343_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_343_, 0, v___x_342_);
lean_ctor_set(v___x_343_, 1, v___x_341_);
return v___x_343_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__138(void){
_start:
{
lean_object* v___x_344_; lean_object* v___x_345_; lean_object* v___x_346_; 
v___x_344_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__137, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__137_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__137);
v___x_345_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__132, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__132_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__132);
v___x_346_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_346_, 0, v___x_345_);
lean_ctor_set(v___x_346_, 1, v___x_344_);
return v___x_346_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__139(void){
_start:
{
lean_object* v___x_347_; lean_object* v___x_348_; 
v___x_347_ = lean_unsigned_to_nat(591031u);
v___x_348_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_347_);
return v___x_348_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__140(void){
_start:
{
lean_object* v___x_349_; lean_object* v___x_350_; lean_object* v___x_351_; 
v___x_349_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__35, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__35_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__35);
v___x_350_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__139, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__139_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__139);
v___x_351_ = l_Rat_div(v___x_350_, v___x_349_);
return v___x_351_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__141(void){
_start:
{
lean_object* v___x_352_; lean_object* v___x_353_; 
v___x_352_ = lean_unsigned_to_nat(30117u);
v___x_353_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_352_);
return v___x_353_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__142(void){
_start:
{
lean_object* v___x_354_; lean_object* v___x_355_; 
v___x_354_ = lean_unsigned_to_nat(125000u);
v___x_355_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_354_);
return v___x_355_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__143(void){
_start:
{
lean_object* v___x_356_; lean_object* v___x_357_; lean_object* v___x_358_; 
v___x_356_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__142, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__142_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__142);
v___x_357_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__141, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__141_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__141);
v___x_358_ = l_Rat_div(v___x_357_, v___x_356_);
return v___x_358_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__144(void){
_start:
{
lean_object* v___x_359_; lean_object* v___x_360_; lean_object* v___x_361_; 
v___x_359_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__143, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__143_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__143);
v___x_360_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__140, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__140_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__140);
v___x_361_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_361_, 0, v___x_360_);
lean_ctor_set(v___x_361_, 1, v___x_359_);
return v___x_361_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__145(void){
_start:
{
lean_object* v___x_362_; lean_object* v___x_363_; lean_object* v___x_364_; lean_object* v___x_365_; 
v___x_362_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__144, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__144_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__144);
v___x_363_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__138, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__138_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__138);
v___x_364_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__69));
v___x_365_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_365_, 0, v___x_364_);
lean_ctor_set(v___x_365_, 1, v___x_363_);
lean_ctor_set(v___x_365_, 2, v___x_362_);
return v___x_365_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__147(void){
_start:
{
lean_object* v___x_367_; lean_object* v___x_368_; 
v___x_367_ = lean_unsigned_to_nat(32u);
v___x_368_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_367_);
return v___x_368_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__148(void){
_start:
{
lean_object* v___x_369_; lean_object* v___x_370_; lean_object* v___x_371_; 
v___x_369_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__147, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__147_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__147);
v___x_370_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16);
v___x_371_ = l_Rat_div(v___x_370_, v___x_369_);
return v___x_371_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__149(void){
_start:
{
lean_object* v___x_372_; lean_object* v___x_373_; 
v___x_372_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__148, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__148_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__148);
v___x_373_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_373_, 0, v___x_372_);
return v___x_373_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__150(void){
_start:
{
lean_object* v___x_374_; lean_object* v___x_375_; 
v___x_374_ = lean_unsigned_to_nat(64u);
v___x_375_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_374_);
return v___x_375_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__151(void){
_start:
{
lean_object* v___x_376_; lean_object* v___x_377_; lean_object* v___x_378_; 
v___x_376_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__150, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__150_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__150);
v___x_377_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16);
v___x_378_ = l_Rat_div(v___x_377_, v___x_376_);
return v___x_378_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__152(void){
_start:
{
lean_object* v___x_379_; lean_object* v___x_380_; 
v___x_379_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__151, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__151_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__151);
v___x_380_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_380_, 0, v___x_379_);
return v___x_380_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__153(void){
_start:
{
lean_object* v___x_381_; lean_object* v___x_382_; 
v___x_381_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__85, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__85_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__85);
v___x_382_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_382_, 0, v___x_381_);
return v___x_382_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__154(void){
_start:
{
lean_object* v___x_383_; lean_object* v___x_384_; lean_object* v___x_385_; 
v___x_383_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__153, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__153_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__153);
v___x_384_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__152, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__152_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__152);
v___x_385_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_385_, 0, v___x_384_);
lean_ctor_set(v___x_385_, 1, v___x_383_);
return v___x_385_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__155(void){
_start:
{
lean_object* v___x_386_; lean_object* v___x_387_; 
v___x_386_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__113, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__113_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__113);
v___x_387_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_387_, 0, v___x_386_);
return v___x_387_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__156(void){
_start:
{
lean_object* v___x_388_; lean_object* v___x_389_; lean_object* v___x_390_; 
v___x_388_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__155, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__155_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__155);
v___x_389_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__154, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__154_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__154);
v___x_390_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_390_, 0, v___x_389_);
lean_ctor_set(v___x_390_, 1, v___x_388_);
return v___x_390_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__157(void){
_start:
{
lean_object* v___x_391_; lean_object* v___x_392_; 
v___x_391_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__121, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__121_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__121);
v___x_392_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_392_, 0, v___x_391_);
return v___x_392_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__158(void){
_start:
{
lean_object* v___x_393_; lean_object* v___x_394_; lean_object* v___x_395_; 
v___x_393_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__157, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__157_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__157);
v___x_394_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__156, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__156_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__156);
v___x_395_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_395_, 0, v___x_394_);
lean_ctor_set(v___x_395_, 1, v___x_393_);
return v___x_395_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__159(void){
_start:
{
lean_object* v___x_396_; lean_object* v___x_397_; 
v___x_396_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__17, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__17_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__17);
v___x_397_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_397_, 0, v___x_396_);
return v___x_397_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__160(void){
_start:
{
lean_object* v___x_398_; lean_object* v___x_399_; 
v___x_398_ = lean_unsigned_to_nat(35355339u);
v___x_399_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_398_);
return v___x_399_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__161(void){
_start:
{
lean_object* v___x_400_; lean_object* v___x_401_; 
v___x_400_ = lean_unsigned_to_nat(25000000u);
v___x_401_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_400_);
return v___x_401_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__162(void){
_start:
{
lean_object* v___x_402_; lean_object* v___x_403_; lean_object* v___x_404_; 
v___x_402_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__161, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__161_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__161);
v___x_403_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__160, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__160_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__160);
v___x_404_ = l_Rat_div(v___x_403_, v___x_402_);
return v___x_404_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__163(void){
_start:
{
lean_object* v___x_405_; lean_object* v___x_406_; 
v___x_405_ = lean_unsigned_to_nat(141421357u);
v___x_406_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_405_);
return v___x_406_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__164(void){
_start:
{
lean_object* v___x_407_; lean_object* v___x_408_; lean_object* v___x_409_; 
v___x_407_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__35, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__35_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__35);
v___x_408_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__163, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__163_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__163);
v___x_409_ = l_Rat_div(v___x_408_, v___x_407_);
return v___x_409_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__165(void){
_start:
{
lean_object* v___x_410_; lean_object* v___x_411_; lean_object* v___x_412_; 
v___x_410_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__164, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__164_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__164);
v___x_411_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__162, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__162_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__162);
v___x_412_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_412_, 0, v___x_411_);
lean_ctor_set(v___x_412_, 1, v___x_410_);
return v___x_412_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__166(void){
_start:
{
lean_object* v___x_413_; lean_object* v___x_414_; lean_object* v___x_415_; lean_object* v___x_416_; 
v___x_413_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__165, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__165_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__165);
v___x_414_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__159, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__159_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__159);
v___x_415_ = lean_box(0);
v___x_416_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_416_, 0, v___x_415_);
lean_ctor_set(v___x_416_, 1, v___x_414_);
lean_ctor_set(v___x_416_, 2, v___x_413_);
return v___x_416_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__167(void){
_start:
{
lean_object* v___x_417_; lean_object* v___x_418_; 
v___x_417_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__166, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__166_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__166);
v___x_418_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_418_, 0, v___x_417_);
return v___x_418_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__168(void){
_start:
{
lean_object* v___x_419_; lean_object* v___x_420_; lean_object* v___x_421_; 
v___x_419_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__167, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__167_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__167);
v___x_420_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__158, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__158_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__158);
v___x_421_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_421_, 0, v___x_420_);
lean_ctor_set(v___x_421_, 1, v___x_419_);
return v___x_421_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__169(void){
_start:
{
lean_object* v___x_422_; lean_object* v___x_423_; 
v___x_422_ = lean_unsigned_to_nat(88622683u);
v___x_423_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_422_);
return v___x_423_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__170(void){
_start:
{
lean_object* v___x_424_; lean_object* v___x_425_; 
v___x_424_ = lean_unsigned_to_nat(50000000u);
v___x_425_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_424_);
return v___x_425_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__171(void){
_start:
{
lean_object* v___x_426_; lean_object* v___x_427_; lean_object* v___x_428_; 
v___x_426_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__170, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__170_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__170);
v___x_427_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__169, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__169_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__169);
v___x_428_ = l_Rat_div(v___x_427_, v___x_426_);
return v___x_428_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__172(void){
_start:
{
lean_object* v___x_429_; lean_object* v___x_430_; 
v___x_429_ = lean_unsigned_to_nat(35449079u);
v___x_430_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_429_);
return v___x_430_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__173(void){
_start:
{
lean_object* v___x_431_; lean_object* v___x_432_; 
v___x_431_ = lean_unsigned_to_nat(20000000u);
v___x_432_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_431_);
return v___x_432_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__174(void){
_start:
{
lean_object* v___x_433_; lean_object* v___x_434_; lean_object* v___x_435_; 
v___x_433_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__173, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__173_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__173);
v___x_434_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__172, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__172_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__172);
v___x_435_ = l_Rat_div(v___x_434_, v___x_433_);
return v___x_435_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__175(void){
_start:
{
lean_object* v___x_436_; lean_object* v___x_437_; lean_object* v___x_438_; 
v___x_436_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__174, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__174_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__174);
v___x_437_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__171, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__171_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__171);
v___x_438_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_438_, 0, v___x_437_);
lean_ctor_set(v___x_438_, 1, v___x_436_);
return v___x_438_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__176(void){
_start:
{
lean_object* v___x_439_; lean_object* v___x_440_; lean_object* v___x_441_; lean_object* v___x_442_; 
v___x_439_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__175, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__175_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__175);
v___x_440_ = lean_box(6);
v___x_441_ = lean_box(0);
v___x_442_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_442_, 0, v___x_441_);
lean_ctor_set(v___x_442_, 1, v___x_440_);
lean_ctor_set(v___x_442_, 2, v___x_439_);
return v___x_442_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__177(void){
_start:
{
lean_object* v___x_443_; lean_object* v___x_444_; lean_object* v___x_445_; 
v___x_443_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__176, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__176_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__176);
v___x_444_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__168, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__168_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__168);
v___x_445_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_445_, 0, v___x_444_);
lean_ctor_set(v___x_445_, 1, v___x_443_);
return v___x_445_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__178(void){
_start:
{
lean_object* v___x_446_; lean_object* v___x_447_; lean_object* v___x_448_; 
v___x_446_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__136));
v___x_447_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__177, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__177_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__177);
v___x_448_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_448_, 0, v___x_447_);
lean_ctor_set(v___x_448_, 1, v___x_446_);
return v___x_448_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__179(void){
_start:
{
lean_object* v___x_449_; lean_object* v___x_450_; 
v___x_449_ = lean_unsigned_to_nat(256u);
v___x_450_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_449_);
return v___x_450_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__180(void){
_start:
{
lean_object* v___x_451_; lean_object* v___x_452_; lean_object* v___x_453_; 
v___x_451_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__179, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__179_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__179);
v___x_452_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16);
v___x_453_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_453_, 0, v___x_452_);
lean_ctor_set(v___x_453_, 1, v___x_451_);
return v___x_453_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__181(void){
_start:
{
lean_object* v___x_454_; lean_object* v___x_455_; lean_object* v___x_456_; lean_object* v___x_457_; 
v___x_454_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__180, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__180_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__180);
v___x_455_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__59));
v___x_456_ = lean_box(0);
v___x_457_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_457_, 0, v___x_456_);
lean_ctor_set(v___x_457_, 1, v___x_455_);
lean_ctor_set(v___x_457_, 2, v___x_454_);
return v___x_457_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__182(void){
_start:
{
lean_object* v___x_458_; lean_object* v___x_459_; lean_object* v___x_460_; 
v___x_458_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__181, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__181_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__181);
v___x_459_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__178, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__178_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__178);
v___x_460_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_460_, 0, v___x_459_);
lean_ctor_set(v___x_460_, 1, v___x_458_);
return v___x_460_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__184(void){
_start:
{
lean_object* v___x_463_; lean_object* v___x_464_; lean_object* v___x_465_; 
v___x_463_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__183));
v___x_464_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__182, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__182_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__182);
v___x_465_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_465_, 0, v___x_464_);
lean_ctor_set(v___x_465_, 1, v___x_463_);
return v___x_465_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__186(void){
_start:
{
lean_object* v___x_468_; lean_object* v___x_469_; lean_object* v___x_470_; 
v___x_468_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__185));
v___x_469_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__184, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__184_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__184);
v___x_470_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_470_, 0, v___x_469_);
lean_ctor_set(v___x_470_, 1, v___x_468_);
return v___x_470_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__187(void){
_start:
{
lean_object* v___x_471_; lean_object* v___x_472_; lean_object* v___x_473_; 
v___x_471_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__186, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__186_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__186);
v___x_472_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__149, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__149_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__149);
v___x_473_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_473_, 0, v___x_472_);
lean_ctor_set(v___x_473_, 1, v___x_471_);
return v___x_473_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__188(void){
_start:
{
lean_object* v___x_474_; lean_object* v___x_475_; 
v___x_474_ = lean_unsigned_to_nat(1024u);
v___x_475_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_474_);
return v___x_475_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__189(void){
_start:
{
lean_object* v___x_476_; lean_object* v___x_477_; lean_object* v___x_478_; 
v___x_476_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__188, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__188_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__188);
v___x_477_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16);
v___x_478_ = l_Rat_div(v___x_477_, v___x_476_);
return v___x_478_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__190(void){
_start:
{
lean_object* v___x_479_; lean_object* v___x_480_; 
v___x_479_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__189, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__189_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__189);
v___x_480_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_480_, 0, v___x_479_);
return v___x_480_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__191(void){
_start:
{
lean_object* v___x_481_; lean_object* v___x_482_; 
v___x_481_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__78, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__78_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__78);
v___x_482_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_482_, 0, v___x_481_);
return v___x_482_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__192(void){
_start:
{
lean_object* v___x_483_; lean_object* v___x_484_; lean_object* v___x_485_; 
v___x_483_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__191, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__191_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__191);
v___x_484_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__190, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__190_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__190);
v___x_485_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_485_, 0, v___x_484_);
lean_ctor_set(v___x_485_, 1, v___x_483_);
return v___x_485_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__193(void){
_start:
{
lean_object* v___x_486_; lean_object* v___x_487_; 
v___x_486_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__106, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__106_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__106);
v___x_487_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_487_, 0, v___x_486_);
return v___x_487_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__194(void){
_start:
{
lean_object* v___x_488_; lean_object* v___x_489_; lean_object* v___x_490_; 
v___x_488_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__193, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__193_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__193);
v___x_489_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__192, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__192_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__192);
v___x_490_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_490_, 0, v___x_489_);
lean_ctor_set(v___x_490_, 1, v___x_488_);
return v___x_490_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__195(void){
_start:
{
lean_object* v___x_491_; lean_object* v___x_492_; 
v___x_491_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__121, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__121_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__121);
v___x_492_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_492_, 0, v___x_491_);
lean_ctor_set(v___x_492_, 1, v___x_491_);
return v___x_492_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__196(void){
_start:
{
lean_object* v___x_493_; lean_object* v___x_494_; 
v___x_493_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__195, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__195_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__195);
v___x_494_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_494_, 0, v___x_493_);
return v___x_494_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__197(void){
_start:
{
lean_object* v___x_495_; lean_object* v___x_496_; lean_object* v___x_497_; 
v___x_495_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__196, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__196_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__196);
v___x_496_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__194, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__194_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__194);
v___x_497_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_497_, 0, v___x_496_);
lean_ctor_set(v___x_497_, 1, v___x_495_);
return v___x_497_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__198(void){
_start:
{
lean_object* v___x_498_; lean_object* v___x_499_; lean_object* v___x_500_; 
v___x_498_ = lean_box(6);
v___x_499_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__197, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__197_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__197);
v___x_500_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_500_, 0, v___x_499_);
lean_ctor_set(v___x_500_, 1, v___x_498_);
return v___x_500_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__200(void){
_start:
{
lean_object* v___x_503_; lean_object* v___x_504_; lean_object* v___x_505_; 
v___x_503_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__199));
v___x_504_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__198, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__198_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__198);
v___x_505_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_505_, 0, v___x_504_);
lean_ctor_set(v___x_505_, 1, v___x_503_);
return v___x_505_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__201(void){
_start:
{
lean_object* v___x_506_; lean_object* v___x_507_; lean_object* v___x_508_; 
v___x_506_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__59));
v___x_507_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__200, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__200_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__200);
v___x_508_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_508_, 0, v___x_507_);
lean_ctor_set(v___x_508_, 1, v___x_506_);
return v___x_508_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__203(void){
_start:
{
lean_object* v___x_511_; lean_object* v___x_512_; lean_object* v___x_513_; 
v___x_511_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__202));
v___x_512_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__201, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__201_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__201);
v___x_513_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_513_, 0, v___x_512_);
lean_ctor_set(v___x_513_, 1, v___x_511_);
return v___x_513_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__206(void){
_start:
{
lean_object* v___x_518_; lean_object* v___x_519_; lean_object* v___x_520_; 
v___x_518_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__205));
v___x_519_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__203, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__203_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__203);
v___x_520_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_520_, 0, v___x_519_);
lean_ctor_set(v___x_520_, 1, v___x_518_);
return v___x_520_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__207(void){
_start:
{
lean_object* v___x_521_; lean_object* v___x_522_; lean_object* v___x_523_; 
v___x_521_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__206, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__206_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__206);
v___x_522_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__187, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__187_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__187);
v___x_523_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_523_, 0, v___x_522_);
lean_ctor_set(v___x_523_, 1, v___x_521_);
return v___x_523_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__208(void){
_start:
{
lean_object* v___x_524_; lean_object* v___x_525_; 
v___x_524_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__207, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__207_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__207);
v___x_525_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_525_, 0, v___x_524_);
return v___x_525_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__209(void){
_start:
{
lean_object* v___x_526_; lean_object* v___x_527_; lean_object* v___x_528_; 
v___x_526_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__121, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__121_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__121);
v___x_527_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__208, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__208_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__208);
v___x_528_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_528_, 0, v___x_527_);
lean_ctor_set(v___x_528_, 1, v___x_526_);
return v___x_528_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__211(void){
_start:
{
lean_object* v___x_531_; lean_object* v___x_532_; lean_object* v___x_533_; 
v___x_531_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__210));
v___x_532_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__209, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__209_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__209);
v___x_533_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_533_, 0, v___x_532_);
lean_ctor_set(v___x_533_, 1, v___x_531_);
return v___x_533_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__212(void){
_start:
{
lean_object* v___x_534_; lean_object* v___x_535_; lean_object* v___x_536_; 
v___x_534_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__55));
v___x_535_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__211, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__211_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__211);
v___x_536_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_536_, 0, v___x_535_);
lean_ctor_set(v___x_536_, 1, v___x_534_);
return v___x_536_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__213(void){
_start:
{
lean_object* v___x_537_; lean_object* v___x_538_; 
v___x_537_ = lean_unsigned_to_nat(56847u);
v___x_538_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_537_);
return v___x_538_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__214(void){
_start:
{
lean_object* v___x_539_; lean_object* v___x_540_; 
v___x_539_ = lean_cstr_to_nat("20000000000000");
v___x_540_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_539_);
return v___x_540_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__215(void){
_start:
{
lean_object* v___x_541_; lean_object* v___x_542_; lean_object* v___x_543_; 
v___x_541_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__214, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__214_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__214);
v___x_542_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__213, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__213_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__213);
v___x_543_ = l_Rat_div(v___x_542_, v___x_541_);
return v___x_543_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__216(void){
_start:
{
lean_object* v___x_544_; lean_object* v___x_545_; 
v___x_544_ = lean_unsigned_to_nat(603119u);
v___x_545_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_544_);
return v___x_545_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__217(void){
_start:
{
lean_object* v___x_546_; lean_object* v___x_547_; lean_object* v___x_548_; 
v___x_546_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__20, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__20_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__20);
v___x_547_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__216, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__216_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__216);
v___x_548_ = l_Rat_div(v___x_547_, v___x_546_);
return v___x_548_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__218(void){
_start:
{
lean_object* v___x_549_; lean_object* v___x_550_; lean_object* v___x_551_; 
v___x_549_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__217, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__217_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__217);
v___x_550_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__215, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__215_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__215);
v___x_551_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_551_, 0, v___x_550_);
lean_ctor_set(v___x_551_, 1, v___x_549_);
return v___x_551_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__219(void){
_start:
{
lean_object* v___x_552_; lean_object* v___x_553_; lean_object* v___x_554_; lean_object* v___x_555_; 
v___x_552_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__218, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__218_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__218);
v___x_553_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__212, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__212_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__212);
v___x_554_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__146));
v___x_555_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_555_, 0, v___x_554_);
lean_ctor_set(v___x_555_, 1, v___x_553_);
lean_ctor_set(v___x_555_, 2, v___x_552_);
return v___x_555_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__221(void){
_start:
{
lean_object* v___x_557_; lean_object* v___x_558_; 
v___x_557_ = lean_unsigned_to_nat(164473u);
v___x_558_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_557_);
return v___x_558_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__222(void){
_start:
{
lean_object* v___x_559_; lean_object* v___x_560_; 
v___x_559_ = lean_unsigned_to_nat(2500000u);
v___x_560_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_559_);
return v___x_560_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__223(void){
_start:
{
lean_object* v___x_561_; lean_object* v___x_562_; lean_object* v___x_563_; 
v___x_561_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__222, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__222_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__222);
v___x_562_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__221, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__221_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__221);
v___x_563_ = l_Rat_div(v___x_562_, v___x_561_);
return v___x_563_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__224(void){
_start:
{
lean_object* v___x_564_; lean_object* v___x_565_; lean_object* v___x_566_; 
v___x_564_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__116, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__116_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__116);
v___x_565_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__92, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__92_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__92);
v___x_566_ = l_Rat_div(v___x_565_, v___x_564_);
return v___x_566_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__225(void){
_start:
{
lean_object* v___x_567_; lean_object* v___x_568_; lean_object* v___x_569_; 
v___x_567_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__224, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__224_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__224);
v___x_568_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__223, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__223_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__223);
v___x_569_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_569_, 0, v___x_568_);
lean_ctor_set(v___x_569_, 1, v___x_567_);
return v___x_569_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__226(void){
_start:
{
lean_object* v___x_570_; lean_object* v___x_571_; lean_object* v___x_572_; lean_object* v___x_573_; 
v___x_570_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__225, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__225_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__225);
v___x_571_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__99, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__99_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__99);
v___x_572_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__220));
v___x_573_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_573_, 0, v___x_572_);
lean_ctor_set(v___x_573_, 1, v___x_571_);
lean_ctor_set(v___x_573_, 2, v___x_570_);
return v___x_573_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__228(void){
_start:
{
lean_object* v___x_575_; lean_object* v___x_576_; lean_object* v___x_577_; 
v___x_575_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__55));
v___x_576_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__96, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__96_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__96);
v___x_577_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_577_, 0, v___x_576_);
lean_ctor_set(v___x_577_, 1, v___x_575_);
return v___x_577_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__229(void){
_start:
{
lean_object* v___x_578_; lean_object* v___x_579_; lean_object* v___x_580_; 
v___x_578_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__57));
v___x_579_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__228, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__228_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__228);
v___x_580_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_580_, 0, v___x_579_);
lean_ctor_set(v___x_580_, 1, v___x_578_);
return v___x_580_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__230(void){
_start:
{
lean_object* v___x_581_; lean_object* v___x_582_; 
v___x_581_ = lean_unsigned_to_nat(121683u);
v___x_582_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_581_);
return v___x_582_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__231(void){
_start:
{
lean_object* v___x_583_; lean_object* v___x_584_; 
v___x_583_ = lean_cstr_to_nat("100000000000000");
v___x_584_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_583_);
return v___x_584_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__232(void){
_start:
{
lean_object* v___x_585_; lean_object* v___x_586_; lean_object* v___x_587_; 
v___x_585_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__231, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__231_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__231);
v___x_586_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__230, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__230_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__230);
v___x_587_ = l_Rat_div(v___x_586_, v___x_585_);
return v___x_587_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__233(void){
_start:
{
lean_object* v___x_588_; lean_object* v___x_589_; 
v___x_588_ = lean_unsigned_to_nat(260363u);
v___x_589_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_588_);
return v___x_589_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__234(void){
_start:
{
lean_object* v___x_590_; lean_object* v___x_591_; 
v___x_590_ = lean_unsigned_to_nat(5000u);
v___x_591_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_590_);
return v___x_591_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__235(void){
_start:
{
lean_object* v___x_592_; lean_object* v___x_593_; lean_object* v___x_594_; 
v___x_592_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__234, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__234_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__234);
v___x_593_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__233, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__233_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__233);
v___x_594_ = l_Rat_div(v___x_593_, v___x_592_);
return v___x_594_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__236(void){
_start:
{
lean_object* v___x_595_; lean_object* v___x_596_; lean_object* v___x_597_; 
v___x_595_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__235, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__235_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__235);
v___x_596_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__232, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__232_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__232);
v___x_597_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_597_, 0, v___x_596_);
lean_ctor_set(v___x_597_, 1, v___x_595_);
return v___x_597_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__237(void){
_start:
{
lean_object* v___x_598_; lean_object* v___x_599_; lean_object* v___x_600_; lean_object* v___x_601_; 
v___x_598_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__236, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__236_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__236);
v___x_599_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__229, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__229_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__229);
v___x_600_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__227));
v___x_601_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_601_, 0, v___x_600_);
lean_ctor_set(v___x_601_, 1, v___x_599_);
lean_ctor_set(v___x_601_, 2, v___x_598_);
return v___x_601_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__239(void){
_start:
{
lean_object* v___x_603_; lean_object* v___x_604_; 
v___x_603_ = lean_unsigned_to_nat(512988303u);
v___x_604_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_603_);
return v___x_604_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__240(void){
_start:
{
lean_object* v___x_605_; lean_object* v___x_606_; lean_object* v___x_607_; 
v___x_605_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__80, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__80_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__80);
v___x_606_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__239, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__239_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__239);
v___x_607_ = l_Rat_div(v___x_606_, v___x_605_);
return v___x_607_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__241(void){
_start:
{
lean_object* v___x_608_; lean_object* v___x_609_; 
v___x_608_ = lean_unsigned_to_nat(596374463u);
v___x_609_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_608_);
return v___x_609_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__242(void){
_start:
{
lean_object* v___x_610_; lean_object* v___x_611_; lean_object* v___x_612_; 
v___x_610_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__80, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__80_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__80);
v___x_611_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__241, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__241_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__241);
v___x_612_ = l_Rat_div(v___x_611_, v___x_610_);
return v___x_612_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__243(void){
_start:
{
lean_object* v___x_613_; lean_object* v___x_614_; lean_object* v___x_615_; 
v___x_613_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__242, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__242_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__242);
v___x_614_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__240, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__240_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__240);
v___x_615_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_615_, 0, v___x_614_);
lean_ctor_set(v___x_615_, 1, v___x_613_);
return v___x_615_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__244(void){
_start:
{
lean_object* v___x_616_; lean_object* v___x_617_; lean_object* v___x_618_; lean_object* v___x_619_; 
v___x_616_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__243, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__243_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__243);
v___x_617_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__96, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__96_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__96);
v___x_618_ = lean_box(0);
v___x_619_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_619_, 0, v___x_618_);
lean_ctor_set(v___x_619_, 1, v___x_617_);
lean_ctor_set(v___x_619_, 2, v___x_616_);
return v___x_619_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__245(void){
_start:
{
lean_object* v___x_620_; lean_object* v___x_621_; lean_object* v___x_622_; 
v___x_620_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__244, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__244_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__244);
v___x_621_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__114, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__114_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__114);
v___x_622_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_622_, 0, v___x_621_);
lean_ctor_set(v___x_622_, 1, v___x_620_);
return v___x_622_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__246(void){
_start:
{
lean_object* v___x_623_; lean_object* v___x_624_; lean_object* v___x_625_; 
v___x_623_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__181, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__181_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__181);
v___x_624_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__245, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__245_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__245);
v___x_625_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_625_, 0, v___x_624_);
lean_ctor_set(v___x_625_, 1, v___x_623_);
return v___x_625_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__247(void){
_start:
{
lean_object* v___x_626_; lean_object* v___x_627_; lean_object* v___x_628_; 
v___x_626_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__131));
v___x_627_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__246, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__246_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__246);
v___x_628_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_628_, 0, v___x_627_);
lean_ctor_set(v___x_628_, 1, v___x_626_);
return v___x_628_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__248(void){
_start:
{
lean_object* v___x_629_; lean_object* v___x_630_; lean_object* v___x_631_; 
v___x_629_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__137, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__137_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__137);
v___x_630_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__247, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__247_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__247);
v___x_631_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_631_, 0, v___x_630_);
lean_ctor_set(v___x_631_, 1, v___x_629_);
return v___x_631_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__249(void){
_start:
{
lean_object* v___x_632_; lean_object* v___x_633_; 
v___x_632_ = lean_unsigned_to_nat(90677u);
v___x_633_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_632_);
return v___x_633_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__250(void){
_start:
{
lean_object* v___x_634_; lean_object* v___x_635_; lean_object* v___x_636_; 
v___x_634_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__222, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__222_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__222);
v___x_635_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__249, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__249_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__249);
v___x_636_ = l_Rat_div(v___x_635_, v___x_634_);
return v___x_636_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__251(void){
_start:
{
lean_object* v___x_637_; lean_object* v___x_638_; 
v___x_637_ = lean_unsigned_to_nat(755837u);
v___x_638_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_637_);
return v___x_638_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__252(void){
_start:
{
lean_object* v___x_639_; lean_object* v___x_640_; lean_object* v___x_641_; 
v___x_639_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__20, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__20_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__20);
v___x_640_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__251, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__251_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__251);
v___x_641_ = l_Rat_div(v___x_640_, v___x_639_);
return v___x_641_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__253(void){
_start:
{
lean_object* v___x_642_; lean_object* v___x_643_; lean_object* v___x_644_; 
v___x_642_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__252, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__252_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__252);
v___x_643_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__250, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__250_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__250);
v___x_644_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_644_, 0, v___x_643_);
lean_ctor_set(v___x_644_, 1, v___x_642_);
return v___x_644_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__254(void){
_start:
{
lean_object* v___x_645_; lean_object* v___x_646_; lean_object* v___x_647_; lean_object* v___x_648_; 
v___x_645_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__253, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__253_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__253);
v___x_646_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__248, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__248_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__248);
v___x_647_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__238));
v___x_648_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_648_, 0, v___x_647_);
lean_ctor_set(v___x_648_, 1, v___x_646_);
lean_ctor_set(v___x_648_, 2, v___x_645_);
return v___x_648_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__256(void){
_start:
{
lean_object* v___x_650_; lean_object* v___x_651_; lean_object* v___x_652_; 
v___x_650_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__193, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__193_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__193);
v___x_651_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__154, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__154_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__154);
v___x_652_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_652_, 0, v___x_651_);
lean_ctor_set(v___x_652_, 1, v___x_650_);
return v___x_652_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__257(void){
_start:
{
lean_object* v___x_653_; lean_object* v___x_654_; lean_object* v___x_655_; 
v___x_653_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__167, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__167_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__167);
v___x_654_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__256, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__256_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__256);
v___x_655_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_655_, 0, v___x_654_);
lean_ctor_set(v___x_655_, 1, v___x_653_);
return v___x_655_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__258(void){
_start:
{
lean_object* v___x_656_; lean_object* v___x_657_; lean_object* v___x_658_; 
v___x_656_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__176, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__176_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__176);
v___x_657_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__257, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__257_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__257);
v___x_658_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_658_, 0, v___x_657_);
lean_ctor_set(v___x_658_, 1, v___x_656_);
return v___x_658_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__259(void){
_start:
{
lean_object* v___x_659_; lean_object* v___x_660_; lean_object* v___x_661_; 
v___x_659_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__136));
v___x_660_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__258, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__258_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__258);
v___x_661_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_661_, 0, v___x_660_);
lean_ctor_set(v___x_661_, 1, v___x_659_);
return v___x_661_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__260(void){
_start:
{
lean_object* v___x_662_; lean_object* v___x_663_; lean_object* v___x_664_; 
v___x_662_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__181, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__181_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__181);
v___x_663_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__259, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__259_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__259);
v___x_664_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_664_, 0, v___x_663_);
lean_ctor_set(v___x_664_, 1, v___x_662_);
return v___x_664_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__261(void){
_start:
{
lean_object* v___x_665_; lean_object* v___x_666_; lean_object* v___x_667_; 
v___x_665_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__185));
v___x_666_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__260, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__260_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__260);
v___x_667_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_667_, 0, v___x_666_);
lean_ctor_set(v___x_667_, 1, v___x_665_);
return v___x_667_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__262(void){
_start:
{
lean_object* v___x_668_; lean_object* v___x_669_; lean_object* v___x_670_; 
v___x_668_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__261, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__261_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__261);
v___x_669_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__149, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__149_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__149);
v___x_670_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_670_, 0, v___x_669_);
lean_ctor_set(v___x_670_, 1, v___x_668_);
return v___x_670_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__263(void){
_start:
{
lean_object* v___x_671_; lean_object* v___x_672_; 
v___x_671_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__106, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__106_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__106);
v___x_672_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_672_, 0, v___x_671_);
lean_ctor_set(v___x_672_, 1, v___x_671_);
return v___x_672_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__264(void){
_start:
{
lean_object* v___x_673_; lean_object* v___x_674_; 
v___x_673_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__263, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__263_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__263);
v___x_674_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_674_, 0, v___x_673_);
return v___x_674_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__265(void){
_start:
{
lean_object* v___x_675_; lean_object* v___x_676_; lean_object* v___x_677_; 
v___x_675_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__264, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__264_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__264);
v___x_676_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__192, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__192_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__192);
v___x_677_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_677_, 0, v___x_676_);
lean_ctor_set(v___x_677_, 1, v___x_675_);
return v___x_677_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__266(void){
_start:
{
lean_object* v___x_678_; lean_object* v___x_679_; lean_object* v___x_680_; 
v___x_678_ = lean_box(6);
v___x_679_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__265, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__265_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__265);
v___x_680_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_680_, 0, v___x_679_);
lean_ctor_set(v___x_680_, 1, v___x_678_);
return v___x_680_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__267(void){
_start:
{
lean_object* v___x_681_; lean_object* v___x_682_; lean_object* v___x_683_; 
v___x_681_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__199));
v___x_682_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__266, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__266_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__266);
v___x_683_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_683_, 0, v___x_682_);
lean_ctor_set(v___x_683_, 1, v___x_681_);
return v___x_683_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__268(void){
_start:
{
lean_object* v___x_684_; lean_object* v___x_685_; lean_object* v___x_686_; 
v___x_684_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__59));
v___x_685_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__267, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__267_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__267);
v___x_686_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_686_, 0, v___x_685_);
lean_ctor_set(v___x_686_, 1, v___x_684_);
return v___x_686_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__269(void){
_start:
{
lean_object* v___x_687_; lean_object* v___x_688_; lean_object* v___x_689_; 
v___x_687_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__205));
v___x_688_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__268, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__268_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__268);
v___x_689_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_689_, 0, v___x_688_);
lean_ctor_set(v___x_689_, 1, v___x_687_);
return v___x_689_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__270(void){
_start:
{
lean_object* v___x_690_; lean_object* v___x_691_; lean_object* v___x_692_; 
v___x_690_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__269, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__269_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__269);
v___x_691_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__262, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__262_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__262);
v___x_692_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_692_, 0, v___x_691_);
lean_ctor_set(v___x_692_, 1, v___x_690_);
return v___x_692_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__271(void){
_start:
{
lean_object* v___x_693_; lean_object* v___x_694_; 
v___x_693_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__270, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__270_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__270);
v___x_694_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_694_, 0, v___x_693_);
return v___x_694_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__272(void){
_start:
{
lean_object* v___x_695_; lean_object* v___x_696_; lean_object* v___x_697_; 
v___x_695_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__106, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__106_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__106);
v___x_696_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__271, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__271_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__271);
v___x_697_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_697_, 0, v___x_696_);
lean_ctor_set(v___x_697_, 1, v___x_695_);
return v___x_697_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__273(void){
_start:
{
lean_object* v___x_698_; lean_object* v___x_699_; lean_object* v___x_700_; 
v___x_698_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__210));
v___x_699_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__272, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__272_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__272);
v___x_700_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_700_, 0, v___x_699_);
lean_ctor_set(v___x_700_, 1, v___x_698_);
return v___x_700_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__274(void){
_start:
{
lean_object* v___x_701_; lean_object* v___x_702_; lean_object* v___x_703_; 
v___x_701_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__55));
v___x_702_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__273, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__273_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__273);
v___x_703_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_703_, 0, v___x_702_);
lean_ctor_set(v___x_703_, 1, v___x_701_);
return v___x_703_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__275(void){
_start:
{
lean_object* v___x_704_; lean_object* v___x_705_; 
v___x_704_ = lean_unsigned_to_nat(408959u);
v___x_705_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_704_);
return v___x_705_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__276(void){
_start:
{
lean_object* v___x_706_; lean_object* v___x_707_; lean_object* v___x_708_; 
v___x_706_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__231, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__231_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__231);
v___x_707_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__275, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__275_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__275);
v___x_708_ = l_Rat_div(v___x_707_, v___x_706_);
return v___x_708_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__277(void){
_start:
{
lean_object* v___x_709_; lean_object* v___x_710_; 
v___x_709_ = lean_unsigned_to_nat(78331u);
v___x_710_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_709_);
return v___x_710_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__278(void){
_start:
{
lean_object* v___x_711_; lean_object* v___x_712_; 
v___x_711_ = lean_unsigned_to_nat(1250u);
v___x_712_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_711_);
return v___x_712_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__279(void){
_start:
{
lean_object* v___x_713_; lean_object* v___x_714_; lean_object* v___x_715_; 
v___x_713_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__278, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__278_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__278);
v___x_714_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__277, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__277_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__277);
v___x_715_ = l_Rat_div(v___x_714_, v___x_713_);
return v___x_715_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__280(void){
_start:
{
lean_object* v___x_716_; lean_object* v___x_717_; lean_object* v___x_718_; 
v___x_716_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__279, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__279_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__279);
v___x_717_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__276, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__276_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__276);
v___x_718_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_718_, 0, v___x_717_);
lean_ctor_set(v___x_718_, 1, v___x_716_);
return v___x_718_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__281(void){
_start:
{
lean_object* v___x_719_; lean_object* v___x_720_; lean_object* v___x_721_; lean_object* v___x_722_; 
v___x_719_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__280, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__280_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__280);
v___x_720_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__274, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__274_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__274);
v___x_721_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__255));
v___x_722_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_722_, 0, v___x_721_);
lean_ctor_set(v___x_722_, 1, v___x_720_);
lean_ctor_set(v___x_722_, 2, v___x_719_);
return v___x_722_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__283(void){
_start:
{
lean_object* v___x_724_; lean_object* v___x_725_; 
v___x_724_ = lean_unsigned_to_nat(12500000u);
v___x_725_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_724_);
return v___x_725_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__284(void){
_start:
{
lean_object* v___x_726_; lean_object* v___x_727_; lean_object* v___x_728_; 
v___x_726_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__283, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__283_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__283);
v___x_727_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16);
v___x_728_ = l_Rat_div(v___x_727_, v___x_726_);
return v___x_728_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__285(void){
_start:
{
lean_object* v___x_729_; lean_object* v___x_730_; 
v___x_729_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__284, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__284_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__284);
v___x_730_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_730_, 0, v___x_729_);
return v___x_730_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__286(void){
_start:
{
lean_object* v___x_731_; lean_object* v___x_732_; 
v___x_731_ = lean_unsigned_to_nat(1600000u);
v___x_732_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_731_);
return v___x_732_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__287(void){
_start:
{
lean_object* v___x_733_; lean_object* v___x_734_; lean_object* v___x_735_; 
v___x_733_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__286, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__286_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__286);
v___x_734_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__133, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__133_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__133);
v___x_735_ = l_Rat_div(v___x_734_, v___x_733_);
return v___x_735_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__288(void){
_start:
{
lean_object* v___x_736_; lean_object* v___x_737_; 
v___x_736_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__287, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__287_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__287);
v___x_737_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_737_, 0, v___x_736_);
return v___x_737_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__289(void){
_start:
{
lean_object* v___x_738_; lean_object* v___x_739_; lean_object* v___x_740_; 
v___x_738_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__193, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__193_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__193);
v___x_739_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__288, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__288_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__288);
v___x_740_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_740_, 0, v___x_739_);
lean_ctor_set(v___x_740_, 1, v___x_738_);
return v___x_740_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__290(void){
_start:
{
lean_object* v___x_741_; lean_object* v___x_742_; lean_object* v___x_743_; 
v___x_741_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__289, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__289_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__289);
v___x_742_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__74, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__74_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__74);
v___x_743_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_743_, 0, v___x_742_);
lean_ctor_set(v___x_743_, 1, v___x_741_);
return v___x_743_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__291(void){
_start:
{
lean_object* v___x_744_; lean_object* v___x_745_; 
v___x_744_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__290, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__290_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__290);
v___x_745_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_745_, 0, v___x_744_);
lean_ctor_set(v___x_745_, 1, v___x_744_);
return v___x_745_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__292(void){
_start:
{
lean_object* v___x_746_; lean_object* v___x_747_; lean_object* v___x_748_; 
v___x_746_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__291, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__291_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__291);
v___x_747_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__285, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__285_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__285);
v___x_748_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_748_, 0, v___x_747_);
lean_ctor_set(v___x_748_, 1, v___x_746_);
return v___x_748_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__293(void){
_start:
{
lean_object* v___x_749_; lean_object* v___x_750_; lean_object* v___x_751_; 
v___x_749_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__49, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__49_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__49);
v___x_750_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__133, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__133_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__133);
v___x_751_ = l_Rat_div(v___x_750_, v___x_749_);
return v___x_751_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__294(void){
_start:
{
lean_object* v___x_752_; lean_object* v___x_753_; 
v___x_752_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__293, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__293_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__293);
v___x_753_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_753_, 0, v___x_752_);
return v___x_753_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__295(void){
_start:
{
lean_object* v___x_754_; lean_object* v___x_755_; lean_object* v___x_756_; 
v___x_754_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__153, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__153_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__153);
v___x_755_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__294, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__294_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__294);
v___x_756_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_756_, 0, v___x_755_);
lean_ctor_set(v___x_756_, 1, v___x_754_);
return v___x_756_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__296(void){
_start:
{
lean_object* v___x_757_; lean_object* v___x_758_; lean_object* v___x_759_; 
v___x_757_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__193, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__193_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__193);
v___x_758_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__295, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__295_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__295);
v___x_759_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_759_, 0, v___x_758_);
lean_ctor_set(v___x_759_, 1, v___x_757_);
return v___x_759_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__297(void){
_start:
{
lean_object* v___x_760_; lean_object* v___x_761_; 
v___x_760_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__290, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__290_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__290);
v___x_761_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_761_, 0, v___x_760_);
return v___x_761_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__298(void){
_start:
{
lean_object* v___x_762_; lean_object* v___x_763_; lean_object* v___x_764_; 
v___x_762_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__297, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__297_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__297);
v___x_763_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__296, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__296_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__296);
v___x_764_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_764_, 0, v___x_763_);
lean_ctor_set(v___x_764_, 1, v___x_762_);
return v___x_764_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__299(void){
_start:
{
lean_object* v___x_765_; lean_object* v___x_766_; lean_object* v___x_767_; 
v___x_765_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__167, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__167_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__167);
v___x_766_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__298, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__298_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__298);
v___x_767_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_767_, 0, v___x_766_);
lean_ctor_set(v___x_767_, 1, v___x_765_);
return v___x_767_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__300(void){
_start:
{
lean_object* v___x_768_; lean_object* v___x_769_; lean_object* v___x_770_; 
v___x_768_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__176, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__176_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__176);
v___x_769_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__299, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__299_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__299);
v___x_770_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_770_, 0, v___x_769_);
lean_ctor_set(v___x_770_, 1, v___x_768_);
return v___x_770_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__301(void){
_start:
{
lean_object* v___x_771_; lean_object* v___x_772_; lean_object* v___x_773_; 
v___x_771_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__136));
v___x_772_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__300, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__300_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__300);
v___x_773_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_773_, 0, v___x_772_);
lean_ctor_set(v___x_773_, 1, v___x_771_);
return v___x_773_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__302(void){
_start:
{
lean_object* v___x_774_; lean_object* v___x_775_; lean_object* v___x_776_; 
v___x_774_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__181, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__181_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__181);
v___x_775_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__301, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__301_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__301);
v___x_776_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_776_, 0, v___x_775_);
lean_ctor_set(v___x_776_, 1, v___x_774_);
return v___x_776_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__303(void){
_start:
{
lean_object* v___x_777_; lean_object* v___x_778_; lean_object* v___x_779_; 
v___x_777_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__185));
v___x_778_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__302, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__302_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__302);
v___x_779_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_779_, 0, v___x_778_);
lean_ctor_set(v___x_779_, 1, v___x_777_);
return v___x_779_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__304(void){
_start:
{
lean_object* v___x_780_; lean_object* v___x_781_; lean_object* v___x_782_; 
v___x_780_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__303, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__303_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__303);
v___x_781_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__74, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__74_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__74);
v___x_782_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_782_, 0, v___x_781_);
lean_ctor_set(v___x_782_, 1, v___x_780_);
return v___x_782_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__305(void){
_start:
{
lean_object* v___x_783_; lean_object* v___x_784_; 
v___x_783_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__304, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__304_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__304);
v___x_784_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_784_, 0, v___x_783_);
lean_ctor_set(v___x_784_, 1, v___x_783_);
return v___x_784_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__306(void){
_start:
{
lean_object* v___x_785_; lean_object* v___x_786_; lean_object* v___x_787_; 
v___x_785_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__305, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__305_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__305);
v___x_786_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__292, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__292_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__292);
v___x_787_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_787_, 0, v___x_786_);
lean_ctor_set(v___x_787_, 1, v___x_785_);
return v___x_787_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__307(void){
_start:
{
lean_object* v___x_788_; lean_object* v___x_789_; lean_object* v___x_790_; 
v___x_788_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__263, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__263_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__263);
v___x_789_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__306, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__306_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__306);
v___x_790_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_790_, 0, v___x_789_);
lean_ctor_set(v___x_790_, 1, v___x_788_);
return v___x_790_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__308(void){
_start:
{
lean_object* v___x_791_; lean_object* v___x_792_; lean_object* v___x_793_; 
v___x_791_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__210));
v___x_792_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__307, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__307_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__307);
v___x_793_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_793_, 0, v___x_792_);
lean_ctor_set(v___x_793_, 1, v___x_791_);
return v___x_793_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__309(void){
_start:
{
lean_object* v___x_794_; lean_object* v___x_795_; lean_object* v___x_796_; 
v___x_794_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__76));
v___x_795_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__308, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__308_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__308);
v___x_796_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_796_, 0, v___x_795_);
lean_ctor_set(v___x_796_, 1, v___x_794_);
return v___x_796_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__310(void){
_start:
{
lean_object* v___x_797_; lean_object* v___x_798_; lean_object* v___x_799_; 
v___x_797_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__59));
v___x_798_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__309, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__309_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__309);
v___x_799_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_799_, 0, v___x_798_);
lean_ctor_set(v___x_799_, 1, v___x_797_);
return v___x_799_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__311(void){
_start:
{
lean_object* v___x_800_; lean_object* v___x_801_; lean_object* v___x_802_; 
v___x_800_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__204));
v___x_801_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__310, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__310_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__310);
v___x_802_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_802_, 0, v___x_801_);
lean_ctor_set(v___x_802_, 1, v___x_800_);
return v___x_802_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__312(void){
_start:
{
lean_object* v___x_803_; lean_object* v___x_804_; 
v___x_803_ = lean_unsigned_to_nat(156601u);
v___x_804_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_803_);
return v___x_804_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__313(void){
_start:
{
lean_object* v___x_805_; 
v___x_805_ = lean_cstr_to_nat("1000000000000000000000");
return v___x_805_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__314(void){
_start:
{
lean_object* v___x_806_; lean_object* v___x_807_; 
v___x_806_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__313, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__313_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__313);
v___x_807_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_806_);
return v___x_807_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__315(void){
_start:
{
lean_object* v___x_808_; lean_object* v___x_809_; lean_object* v___x_810_; 
v___x_808_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__314, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__314_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__314);
v___x_809_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__312, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__312_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__312);
v___x_810_ = l_Rat_div(v___x_809_, v___x_808_);
return v___x_810_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__316(void){
_start:
{
lean_object* v___x_811_; lean_object* v___x_812_; 
v___x_811_ = lean_unsigned_to_nat(5053u);
v___x_812_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_811_);
return v___x_812_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__317(void){
_start:
{
lean_object* v___x_813_; lean_object* v___x_814_; 
v___x_813_ = lean_unsigned_to_nat(400000000u);
v___x_814_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_813_);
return v___x_814_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__318(void){
_start:
{
lean_object* v___x_815_; lean_object* v___x_816_; lean_object* v___x_817_; 
v___x_815_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__317, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__317_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__317);
v___x_816_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__316, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__316_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__316);
v___x_817_ = l_Rat_div(v___x_816_, v___x_815_);
return v___x_817_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__319(void){
_start:
{
lean_object* v___x_818_; lean_object* v___x_819_; lean_object* v___x_820_; 
v___x_818_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__318, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__318_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__318);
v___x_819_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__315, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__315_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__315);
v___x_820_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_820_, 0, v___x_819_);
lean_ctor_set(v___x_820_, 1, v___x_818_);
return v___x_820_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__320(void){
_start:
{
lean_object* v___x_821_; lean_object* v___x_822_; lean_object* v___x_823_; lean_object* v___x_824_; 
v___x_821_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__319, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__319_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__319);
v___x_822_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__311, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__311_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__311);
v___x_823_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__282));
v___x_824_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_824_, 0, v___x_823_);
lean_ctor_set(v___x_824_, 1, v___x_822_);
lean_ctor_set(v___x_824_, 2, v___x_821_);
return v___x_824_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__322(void){
_start:
{
lean_object* v___x_826_; lean_object* v___x_827_; 
v___x_826_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__49, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__49_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__49);
v___x_827_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_827_, 0, v___x_826_);
return v___x_827_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__323(void){
_start:
{
lean_object* v___x_828_; lean_object* v___x_829_; lean_object* v___x_830_; 
v___x_828_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__290, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__290_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__290);
v___x_829_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__322, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__322_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__322);
v___x_830_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_830_, 0, v___x_829_);
lean_ctor_set(v___x_830_, 1, v___x_828_);
return v___x_830_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__324(void){
_start:
{
lean_object* v___x_831_; lean_object* v___x_832_; lean_object* v___x_833_; 
v___x_831_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__304, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__304_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__304);
v___x_832_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__323, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__323_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__323);
v___x_833_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_833_, 0, v___x_832_);
lean_ctor_set(v___x_833_, 1, v___x_831_);
return v___x_833_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__325(void){
_start:
{
lean_object* v___x_834_; lean_object* v___x_835_; lean_object* v___x_836_; 
v___x_834_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__85, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__85_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__85);
v___x_835_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__324, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__324_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__324);
v___x_836_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_836_, 0, v___x_835_);
lean_ctor_set(v___x_836_, 1, v___x_834_);
return v___x_836_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__326(void){
_start:
{
lean_object* v___x_837_; lean_object* v___x_838_; lean_object* v___x_839_; 
v___x_837_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__106, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__106_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__106);
v___x_838_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__325, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__325_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__325);
v___x_839_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_839_, 0, v___x_838_);
lean_ctor_set(v___x_839_, 1, v___x_837_);
return v___x_839_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__327(void){
_start:
{
lean_object* v___x_840_; lean_object* v___x_841_; lean_object* v___x_842_; 
v___x_840_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__166, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__166_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__166);
v___x_841_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__326, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__326_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__326);
v___x_842_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_842_, 0, v___x_841_);
lean_ctor_set(v___x_842_, 1, v___x_840_);
return v___x_842_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__328(void){
_start:
{
lean_object* v___x_843_; lean_object* v___x_844_; 
v___x_843_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__176, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__176_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__176);
v___x_844_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_844_, 0, v___x_843_);
return v___x_844_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__329(void){
_start:
{
lean_object* v___x_845_; lean_object* v___x_846_; lean_object* v___x_847_; 
v___x_845_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__328, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__328_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__328);
v___x_846_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__327, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__327_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__327);
v___x_847_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_847_, 0, v___x_846_);
lean_ctor_set(v___x_847_, 1, v___x_845_);
return v___x_847_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__330(void){
_start:
{
lean_object* v___x_848_; lean_object* v___x_849_; 
v___x_848_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__181, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__181_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__181);
v___x_849_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_849_, 0, v___x_848_);
return v___x_849_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__331(void){
_start:
{
lean_object* v___x_850_; lean_object* v___x_851_; lean_object* v___x_852_; 
v___x_850_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__330, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__330_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__330);
v___x_851_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__329, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__329_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__329);
v___x_852_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_852_, 0, v___x_851_);
lean_ctor_set(v___x_852_, 1, v___x_850_);
return v___x_852_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__332(void){
_start:
{
lean_object* v___x_853_; lean_object* v___x_854_; lean_object* v___x_855_; 
v___x_853_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__131));
v___x_854_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__331, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__331_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__331);
v___x_855_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_855_, 0, v___x_854_);
lean_ctor_set(v___x_855_, 1, v___x_853_);
return v___x_855_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__333(void){
_start:
{
lean_object* v___x_856_; lean_object* v___x_857_; 
v___x_856_ = lean_unsigned_to_nat(7079u);
v___x_857_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_856_);
return v___x_857_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__334(void){
_start:
{
lean_object* v___x_858_; lean_object* v___x_859_; 
v___x_858_ = lean_unsigned_to_nat(40000000u);
v___x_859_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_858_);
return v___x_859_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__335(void){
_start:
{
lean_object* v___x_860_; lean_object* v___x_861_; lean_object* v___x_862_; 
v___x_860_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__334, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__334_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__334);
v___x_861_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__333, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__333_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__333);
v___x_862_ = l_Rat_div(v___x_861_, v___x_860_);
return v___x_862_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__336(void){
_start:
{
lean_object* v___x_863_; lean_object* v___x_864_; 
v___x_863_ = lean_unsigned_to_nat(392687u);
v___x_864_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_863_);
return v___x_864_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__337(void){
_start:
{
lean_object* v___x_865_; lean_object* v___x_866_; lean_object* v___x_867_; 
v___x_865_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__90, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__90_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__90);
v___x_866_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__336, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__336_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__336);
v___x_867_ = l_Rat_div(v___x_866_, v___x_865_);
return v___x_867_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__338(void){
_start:
{
lean_object* v___x_868_; lean_object* v___x_869_; lean_object* v___x_870_; 
v___x_868_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__337, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__337_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__337);
v___x_869_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__335, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__335_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__335);
v___x_870_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_870_, 0, v___x_869_);
lean_ctor_set(v___x_870_, 1, v___x_868_);
return v___x_870_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__339(void){
_start:
{
lean_object* v___x_871_; lean_object* v___x_872_; lean_object* v___x_873_; lean_object* v___x_874_; 
v___x_871_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__338, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__338_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__338);
v___x_872_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__332, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__332_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__332);
v___x_873_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__321));
v___x_874_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_874_, 0, v___x_873_);
lean_ctor_set(v___x_874_, 1, v___x_872_);
lean_ctor_set(v___x_874_, 2, v___x_871_);
return v___x_874_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__341(void){
_start:
{
lean_object* v___x_876_; lean_object* v___x_877_; 
v___x_876_ = lean_unsigned_to_nat(126959u);
v___x_877_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_876_);
return v___x_877_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__342(void){
_start:
{
lean_object* v___x_878_; lean_object* v___x_879_; lean_object* v___x_880_; 
v___x_878_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__101, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__101_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__101);
v___x_879_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__341, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__341_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__341);
v___x_880_ = l_Rat_div(v___x_879_, v___x_878_);
return v___x_880_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__343(void){
_start:
{
lean_object* v___x_881_; lean_object* v___x_882_; 
v___x_881_ = lean_unsigned_to_nat(617789u);
v___x_882_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_881_);
return v___x_882_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__344(void){
_start:
{
lean_object* v___x_883_; lean_object* v___x_884_; 
v___x_883_ = lean_unsigned_to_nat(2000000u);
v___x_884_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_883_);
return v___x_884_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__345(void){
_start:
{
lean_object* v___x_885_; lean_object* v___x_886_; lean_object* v___x_887_; 
v___x_885_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__344, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__344_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__344);
v___x_886_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__343, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__343_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__343);
v___x_887_ = l_Rat_div(v___x_886_, v___x_885_);
return v___x_887_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__346(void){
_start:
{
lean_object* v___x_888_; lean_object* v___x_889_; lean_object* v___x_890_; 
v___x_888_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__345, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__345_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__345);
v___x_889_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__342, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__342_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__342);
v___x_890_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_890_, 0, v___x_889_);
lean_ctor_set(v___x_890_, 1, v___x_888_);
return v___x_890_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__347(void){
_start:
{
lean_object* v___x_891_; lean_object* v___x_892_; lean_object* v___x_893_; lean_object* v___x_894_; 
v___x_891_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__346, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__346_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__346);
v___x_892_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__99, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__99_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__99);
v___x_893_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__88));
v___x_894_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_894_, 0, v___x_893_);
lean_ctor_set(v___x_894_, 1, v___x_892_);
lean_ctor_set(v___x_894_, 2, v___x_891_);
return v___x_894_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__348(void){
_start:
{
lean_object* v___x_895_; lean_object* v___x_896_; lean_object* v___x_897_; 
v___x_895_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__76));
v___x_896_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__347, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__347_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__347);
v___x_897_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_897_, 0, v___x_896_);
lean_ctor_set(v___x_897_, 1, v___x_895_);
return v___x_897_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__349(void){
_start:
{
lean_object* v___x_898_; lean_object* v___x_899_; lean_object* v___x_900_; 
v___x_898_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__55));
v___x_899_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__348, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__348_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__348);
v___x_900_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_900_, 0, v___x_899_);
lean_ctor_set(v___x_900_, 1, v___x_898_);
return v___x_900_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__350(void){
_start:
{
lean_object* v___x_901_; lean_object* v___x_902_; lean_object* v___x_903_; 
v___x_901_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__57));
v___x_902_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__349, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__349_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__349);
v___x_903_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_903_, 0, v___x_902_);
lean_ctor_set(v___x_903_, 1, v___x_901_);
return v___x_903_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__351(void){
_start:
{
lean_object* v___x_904_; lean_object* v___x_905_; lean_object* v___x_906_; 
v___x_904_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__59));
v___x_905_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__350, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__350_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__350);
v___x_906_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_906_, 0, v___x_905_);
lean_ctor_set(v___x_906_, 1, v___x_904_);
return v___x_906_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__352(void){
_start:
{
lean_object* v___x_907_; lean_object* v___x_908_; 
v___x_907_ = lean_unsigned_to_nat(44789u);
v___x_908_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_907_);
return v___x_908_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__353(void){
_start:
{
lean_object* v___x_909_; lean_object* v___x_910_; 
v___x_909_ = lean_cstr_to_nat("2500000000000000000");
v___x_910_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_909_);
return v___x_910_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__354(void){
_start:
{
lean_object* v___x_911_; lean_object* v___x_912_; lean_object* v___x_913_; 
v___x_911_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__353, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__353_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__353);
v___x_912_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__352, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__352_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__352);
v___x_913_ = l_Rat_div(v___x_912_, v___x_911_);
return v___x_913_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__355(void){
_start:
{
lean_object* v___x_914_; lean_object* v___x_915_; 
v___x_914_ = lean_unsigned_to_nat(1481950u);
v___x_915_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_914_);
return v___x_915_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__356(void){
_start:
{
lean_object* v___x_916_; lean_object* v___x_917_; lean_object* v___x_918_; 
v___x_916_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__355, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__355_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__355);
v___x_917_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__354, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__354_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__354);
v___x_918_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_918_, 0, v___x_917_);
lean_ctor_set(v___x_918_, 1, v___x_916_);
return v___x_918_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__357(void){
_start:
{
lean_object* v___x_919_; lean_object* v___x_920_; lean_object* v___x_921_; lean_object* v___x_922_; 
v___x_919_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__356, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__356_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__356);
v___x_920_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__351, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__351_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__351);
v___x_921_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__340));
v___x_922_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_922_, 0, v___x_921_);
lean_ctor_set(v___x_922_, 1, v___x_920_);
lean_ctor_set(v___x_922_, 2, v___x_919_);
return v___x_922_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__359(void){
_start:
{
lean_object* v___x_924_; lean_object* v___x_925_; 
v___x_924_ = lean_unsigned_to_nat(31493923u);
v___x_925_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_924_);
return v___x_925_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__360(void){
_start:
{
lean_object* v___x_926_; lean_object* v___x_927_; 
v___x_926_ = lean_unsigned_to_nat(62500000u);
v___x_927_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_926_);
return v___x_927_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__361(void){
_start:
{
lean_object* v___x_928_; lean_object* v___x_929_; lean_object* v___x_930_; 
v___x_928_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__360, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__360_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__360);
v___x_929_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__359, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__359_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__359);
v___x_930_ = l_Rat_div(v___x_929_, v___x_928_);
return v___x_930_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__362(void){
_start:
{
lean_object* v___x_931_; lean_object* v___x_932_; 
v___x_931_ = lean_unsigned_to_nat(277891391u);
v___x_932_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_931_);
return v___x_932_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__363(void){
_start:
{
lean_object* v___x_933_; lean_object* v___x_934_; lean_object* v___x_935_; 
v___x_933_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__123, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__123_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__123);
v___x_934_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__362, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__362_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__362);
v___x_935_ = l_Rat_div(v___x_934_, v___x_933_);
return v___x_935_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__364(void){
_start:
{
lean_object* v___x_936_; lean_object* v___x_937_; lean_object* v___x_938_; 
v___x_936_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__363, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__363_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__363);
v___x_937_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__361, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__361_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__361);
v___x_938_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_938_, 0, v___x_937_);
lean_ctor_set(v___x_938_, 1, v___x_936_);
return v___x_938_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__365(void){
_start:
{
lean_object* v___x_939_; lean_object* v___x_940_; lean_object* v___x_941_; lean_object* v___x_942_; 
v___x_939_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__364, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__364_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__364);
v___x_940_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__347, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__347_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__347);
v___x_941_ = lean_box(0);
v___x_942_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_942_, 0, v___x_941_);
lean_ctor_set(v___x_942_, 1, v___x_940_);
lean_ctor_set(v___x_942_, 2, v___x_939_);
return v___x_942_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__366(void){
_start:
{
lean_object* v___x_943_; lean_object* v___x_944_; lean_object* v___x_945_; 
v___x_943_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__365, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__365_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__365);
v___x_944_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__86, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__86_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__86);
v___x_945_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_945_, 0, v___x_944_);
lean_ctor_set(v___x_945_, 1, v___x_943_);
return v___x_945_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__367(void){
_start:
{
lean_object* v___x_946_; lean_object* v___x_947_; lean_object* v___x_948_; 
v___x_946_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__181, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__181_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__181);
v___x_947_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__366, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__366_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__366);
v___x_948_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_948_, 0, v___x_947_);
lean_ctor_set(v___x_948_, 1, v___x_946_);
return v___x_948_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__368(void){
_start:
{
lean_object* v___x_949_; lean_object* v___x_950_; lean_object* v___x_951_; 
v___x_949_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__137, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__137_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__137);
v___x_950_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__367, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__367_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__367);
v___x_951_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_951_, 0, v___x_950_);
lean_ctor_set(v___x_951_, 1, v___x_949_);
return v___x_951_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__369(void){
_start:
{
lean_object* v___x_952_; lean_object* v___x_953_; 
v___x_952_ = lean_unsigned_to_nat(889u);
v___x_953_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_952_);
return v___x_953_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__370(void){
_start:
{
lean_object* v___x_954_; lean_object* v___x_955_; 
v___x_954_ = lean_unsigned_to_nat(2500u);
v___x_955_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_954_);
return v___x_955_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__371(void){
_start:
{
lean_object* v___x_956_; lean_object* v___x_957_; lean_object* v___x_958_; 
v___x_956_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__370, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__370_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__370);
v___x_957_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__369, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__369_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__369);
v___x_958_ = l_Rat_div(v___x_957_, v___x_956_);
return v___x_958_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__372(void){
_start:
{
lean_object* v___x_959_; lean_object* v___x_960_; 
v___x_959_ = lean_unsigned_to_nat(28399u);
v___x_960_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_959_);
return v___x_960_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__373(void){
_start:
{
lean_object* v___x_961_; lean_object* v___x_962_; 
v___x_961_ = lean_unsigned_to_nat(200u);
v___x_962_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_961_);
return v___x_962_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__374(void){
_start:
{
lean_object* v___x_963_; lean_object* v___x_964_; lean_object* v___x_965_; 
v___x_963_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__373, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__373_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__373);
v___x_964_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__372, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__372_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__372);
v___x_965_ = l_Rat_div(v___x_964_, v___x_963_);
return v___x_965_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__375(void){
_start:
{
lean_object* v___x_966_; lean_object* v___x_967_; lean_object* v___x_968_; 
v___x_966_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__374, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__374_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__374);
v___x_967_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__371, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__371_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__371);
v___x_968_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_968_, 0, v___x_967_);
lean_ctor_set(v___x_968_, 1, v___x_966_);
return v___x_968_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__376(void){
_start:
{
lean_object* v___x_969_; lean_object* v___x_970_; lean_object* v___x_971_; lean_object* v___x_972_; 
v___x_969_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__375, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__375_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__375);
v___x_970_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__368, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__368_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__368);
v___x_971_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__358));
v___x_972_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_972_, 0, v___x_971_);
lean_ctor_set(v___x_972_, 1, v___x_970_);
lean_ctor_set(v___x_972_, 2, v___x_969_);
return v___x_972_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__378(void){
_start:
{
lean_object* v___x_974_; lean_object* v___x_975_; 
v___x_974_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__50, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__50_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__50);
v___x_975_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_975_, 0, v___x_974_);
return v___x_975_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__379(void){
_start:
{
lean_object* v___x_976_; lean_object* v___x_977_; lean_object* v___x_978_; 
v___x_976_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__191, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__191_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__191);
v___x_977_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__378, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__378_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__378);
v___x_978_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_978_, 0, v___x_977_);
lean_ctor_set(v___x_978_, 1, v___x_976_);
return v___x_978_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__380(void){
_start:
{
lean_object* v___x_979_; lean_object* v___x_980_; lean_object* v___x_981_; 
v___x_979_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__75));
v___x_980_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__379, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__379_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__379);
v___x_981_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_981_, 0, v___x_980_);
lean_ctor_set(v___x_981_, 1, v___x_979_);
return v___x_981_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__381(void){
_start:
{
lean_object* v___x_982_; lean_object* v___x_983_; lean_object* v___x_984_; 
v___x_982_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__136));
v___x_983_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__380, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__380_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__380);
v___x_984_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_984_, 0, v___x_983_);
lean_ctor_set(v___x_984_, 1, v___x_982_);
return v___x_984_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__382(void){
_start:
{
lean_object* v___x_985_; lean_object* v___x_986_; lean_object* v___x_987_; 
v___x_985_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__381, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__381_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__381);
v___x_986_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__378, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__378_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__378);
v___x_987_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_987_, 0, v___x_986_);
lean_ctor_set(v___x_987_, 1, v___x_985_);
return v___x_987_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__383(void){
_start:
{
lean_object* v___x_988_; lean_object* v___x_989_; 
v___x_988_ = lean_unsigned_to_nat(16u);
v___x_989_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_988_);
return v___x_989_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__384(void){
_start:
{
lean_object* v___x_990_; lean_object* v___x_991_; lean_object* v___x_992_; 
v___x_990_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__383, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__383_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__383);
v___x_991_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__16);
v___x_992_ = l_Rat_div(v___x_991_, v___x_990_);
return v___x_992_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__385(void){
_start:
{
lean_object* v___x_993_; lean_object* v___x_994_; 
v___x_993_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__384, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__384_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__384);
v___x_994_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_994_, 0, v___x_993_);
return v___x_994_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__386(void){
_start:
{
lean_object* v___x_995_; lean_object* v___x_996_; 
v___x_995_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__78, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__78_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__78);
v___x_996_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_996_, 0, v___x_995_);
lean_ctor_set(v___x_996_, 1, v___x_995_);
return v___x_996_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__387(void){
_start:
{
lean_object* v___x_997_; lean_object* v___x_998_; 
v___x_997_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__386, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__386_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__386);
v___x_998_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_998_, 0, v___x_997_);
return v___x_998_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__388(void){
_start:
{
lean_object* v___x_999_; lean_object* v___x_1000_; lean_object* v___x_1001_; 
v___x_999_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__387, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__387_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__387);
v___x_1000_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__385, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__385_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__385);
v___x_1001_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1001_, 0, v___x_1000_);
lean_ctor_set(v___x_1001_, 1, v___x_999_);
return v___x_1001_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__390(void){
_start:
{
lean_object* v___x_1004_; lean_object* v___x_1005_; lean_object* v___x_1006_; 
v___x_1004_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__389));
v___x_1005_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__388, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__388_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__388);
v___x_1006_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1006_, 0, v___x_1005_);
lean_ctor_set(v___x_1006_, 1, v___x_1004_);
return v___x_1006_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__391(void){
_start:
{
lean_object* v___x_1007_; lean_object* v___x_1008_; lean_object* v___x_1009_; 
v___x_1007_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__199));
v___x_1008_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__390, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__390_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__390);
v___x_1009_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1009_, 0, v___x_1008_);
lean_ctor_set(v___x_1009_, 1, v___x_1007_);
return v___x_1009_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__392(void){
_start:
{
lean_object* v___x_1010_; lean_object* v___x_1011_; lean_object* v___x_1012_; 
v___x_1010_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__391, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__391_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__391);
v___x_1011_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__382, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__382_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__382);
v___x_1012_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1012_, 0, v___x_1011_);
lean_ctor_set(v___x_1012_, 1, v___x_1010_);
return v___x_1012_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__393(void){
_start:
{
lean_object* v___x_1013_; lean_object* v___x_1014_; 
v___x_1013_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__392, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__392_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__392);
v___x_1014_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_1014_, 0, v___x_1013_);
return v___x_1014_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__394(void){
_start:
{
lean_object* v___x_1015_; lean_object* v___x_1016_; lean_object* v___x_1017_; 
v___x_1015_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__78, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__78_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__78);
v___x_1016_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__393, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__393_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__393);
v___x_1017_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1017_, 0, v___x_1016_);
lean_ctor_set(v___x_1017_, 1, v___x_1015_);
return v___x_1017_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__395(void){
_start:
{
lean_object* v___x_1018_; lean_object* v___x_1019_; lean_object* v___x_1020_; 
v___x_1018_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__76));
v___x_1019_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__394, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__394_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__394);
v___x_1020_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1020_, 0, v___x_1019_);
lean_ctor_set(v___x_1020_, 1, v___x_1018_);
return v___x_1020_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__396(void){
_start:
{
lean_object* v___x_1021_; lean_object* v___x_1022_; lean_object* v___x_1023_; 
v___x_1021_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__55));
v___x_1022_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__395, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__395_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__395);
v___x_1023_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1023_, 0, v___x_1022_);
lean_ctor_set(v___x_1023_, 1, v___x_1021_);
return v___x_1023_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__397(void){
_start:
{
lean_object* v___x_1024_; lean_object* v___x_1025_; 
v___x_1024_ = lean_unsigned_to_nat(38097u);
v___x_1025_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1024_);
return v___x_1025_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__398(void){
_start:
{
lean_object* v___x_1026_; lean_object* v___x_1027_; 
v___x_1026_ = lean_cstr_to_nat("125000000000000000");
v___x_1027_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1026_);
return v___x_1027_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__399(void){
_start:
{
lean_object* v___x_1028_; lean_object* v___x_1029_; lean_object* v___x_1030_; 
v___x_1028_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__398, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__398_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__398);
v___x_1029_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__397, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__397_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__397);
v___x_1030_ = l_Rat_div(v___x_1029_, v___x_1028_);
return v___x_1030_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__400(void){
_start:
{
lean_object* v___x_1031_; lean_object* v___x_1032_; 
v___x_1031_ = lean_unsigned_to_nat(199997u);
v___x_1032_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1031_);
return v___x_1032_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__401(void){
_start:
{
lean_object* v___x_1033_; lean_object* v___x_1034_; 
v___x_1033_ = lean_unsigned_to_nat(1000u);
v___x_1034_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1033_);
return v___x_1034_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__402(void){
_start:
{
lean_object* v___x_1035_; lean_object* v___x_1036_; lean_object* v___x_1037_; 
v___x_1035_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__401, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__401_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__401);
v___x_1036_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__400, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__400_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__400);
v___x_1037_ = l_Rat_div(v___x_1036_, v___x_1035_);
return v___x_1037_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__403(void){
_start:
{
lean_object* v___x_1038_; lean_object* v___x_1039_; lean_object* v___x_1040_; 
v___x_1038_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__402, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__402_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__402);
v___x_1039_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__399, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__399_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__399);
v___x_1040_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1040_, 0, v___x_1039_);
lean_ctor_set(v___x_1040_, 1, v___x_1038_);
return v___x_1040_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__404(void){
_start:
{
lean_object* v___x_1041_; lean_object* v___x_1042_; lean_object* v___x_1043_; lean_object* v___x_1044_; 
v___x_1041_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__403, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__403_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__403);
v___x_1042_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__396, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__396_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__396);
v___x_1043_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__377));
v___x_1044_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_1044_, 0, v___x_1043_);
lean_ctor_set(v___x_1044_, 1, v___x_1042_);
lean_ctor_set(v___x_1044_, 2, v___x_1041_);
return v___x_1044_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__405(void){
_start:
{
lean_object* v___x_1045_; lean_object* v___x_1046_; lean_object* v___x_1047_; 
v___x_1045_ = lean_box(0);
v___x_1046_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__404, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__404_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__404);
v___x_1047_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1047_, 0, v___x_1046_);
lean_ctor_set(v___x_1047_, 1, v___x_1045_);
return v___x_1047_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__406(void){
_start:
{
lean_object* v___x_1048_; lean_object* v___x_1049_; lean_object* v___x_1050_; 
v___x_1048_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__405, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__405_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__405);
v___x_1049_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__376, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__376_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__376);
v___x_1050_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1050_, 0, v___x_1049_);
lean_ctor_set(v___x_1050_, 1, v___x_1048_);
return v___x_1050_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__407(void){
_start:
{
lean_object* v___x_1051_; lean_object* v___x_1052_; lean_object* v___x_1053_; 
v___x_1051_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__406, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__406_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__406);
v___x_1052_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__357, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__357_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__357);
v___x_1053_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1053_, 0, v___x_1052_);
lean_ctor_set(v___x_1053_, 1, v___x_1051_);
return v___x_1053_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__408(void){
_start:
{
lean_object* v___x_1054_; lean_object* v___x_1055_; lean_object* v___x_1056_; 
v___x_1054_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__407, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__407_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__407);
v___x_1055_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__339, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__339_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__339);
v___x_1056_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1056_, 0, v___x_1055_);
lean_ctor_set(v___x_1056_, 1, v___x_1054_);
return v___x_1056_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__409(void){
_start:
{
lean_object* v___x_1057_; lean_object* v___x_1058_; lean_object* v___x_1059_; 
v___x_1057_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__408, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__408_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__408);
v___x_1058_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__320, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__320_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__320);
v___x_1059_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1059_, 0, v___x_1058_);
lean_ctor_set(v___x_1059_, 1, v___x_1057_);
return v___x_1059_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__410(void){
_start:
{
lean_object* v___x_1060_; lean_object* v___x_1061_; lean_object* v___x_1062_; 
v___x_1060_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__409, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__409_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__409);
v___x_1061_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__281, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__281_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__281);
v___x_1062_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1062_, 0, v___x_1061_);
lean_ctor_set(v___x_1062_, 1, v___x_1060_);
return v___x_1062_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__411(void){
_start:
{
lean_object* v___x_1063_; lean_object* v___x_1064_; lean_object* v___x_1065_; 
v___x_1063_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__410, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__410_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__410);
v___x_1064_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__254, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__254_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__254);
v___x_1065_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1065_, 0, v___x_1064_);
lean_ctor_set(v___x_1065_, 1, v___x_1063_);
return v___x_1065_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__412(void){
_start:
{
lean_object* v___x_1066_; lean_object* v___x_1067_; lean_object* v___x_1068_; 
v___x_1066_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__411, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__411_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__411);
v___x_1067_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__237, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__237_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__237);
v___x_1068_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1068_, 0, v___x_1067_);
lean_ctor_set(v___x_1068_, 1, v___x_1066_);
return v___x_1068_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__413(void){
_start:
{
lean_object* v___x_1069_; lean_object* v___x_1070_; lean_object* v___x_1071_; 
v___x_1069_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__412, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__412_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__412);
v___x_1070_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__226, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__226_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__226);
v___x_1071_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1071_, 0, v___x_1070_);
lean_ctor_set(v___x_1071_, 1, v___x_1069_);
return v___x_1071_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__414(void){
_start:
{
lean_object* v___x_1072_; lean_object* v___x_1073_; lean_object* v___x_1074_; 
v___x_1072_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__413, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__413_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__413);
v___x_1073_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__219, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__219_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__219);
v___x_1074_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1074_, 0, v___x_1073_);
lean_ctor_set(v___x_1074_, 1, v___x_1072_);
return v___x_1074_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__415(void){
_start:
{
lean_object* v___x_1075_; lean_object* v___x_1076_; lean_object* v___x_1077_; 
v___x_1075_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__414, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__414_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__414);
v___x_1076_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__145, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__145_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__145);
v___x_1077_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1077_, 0, v___x_1076_);
lean_ctor_set(v___x_1077_, 1, v___x_1075_);
return v___x_1077_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__416(void){
_start:
{
lean_object* v___x_1078_; lean_object* v___x_1079_; lean_object* v___x_1080_; 
v___x_1078_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__415, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__415_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__415);
v___x_1079_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__68, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__68_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__68);
v___x_1080_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1080_, 0, v___x_1079_);
lean_ctor_set(v___x_1080_, 1, v___x_1078_);
return v___x_1080_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__417(void){
_start:
{
lean_object* v___x_1081_; lean_object* v___x_1082_; lean_object* v___x_1083_; 
v___x_1081_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__416, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__416_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__416);
v___x_1082_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__52, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__52_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__52);
v___x_1083_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1083_, 0, v___x_1082_);
lean_ctor_set(v___x_1083_, 1, v___x_1081_);
return v___x_1083_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__418(void){
_start:
{
lean_object* v___x_1084_; lean_object* v___x_1085_; lean_object* v___x_1086_; lean_object* v___x_1087_; 
v___x_1084_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__417, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__417_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__417);
v___x_1085_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__45, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__45_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__45);
v___x_1086_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__15));
v___x_1087_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_1087_, 0, v___x_1086_);
lean_ctor_set(v___x_1087_, 1, v___x_1085_);
lean_ctor_set(v___x_1087_, 2, v___x_1084_);
return v___x_1087_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate(void){
_start:
{
lean_object* v___x_1088_; 
v___x_1088_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__418, &lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__418_once, _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate___closed__418);
return v___x_1088_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Coefficients_Check(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Coefficients_MlpSigmoidMuon(uint8_t builtin) {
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
lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate = _init_lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Coefficients_MlpSigmoidMuon_certificate);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
